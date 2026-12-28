//! Manifest-driven native 1-thread CPU Stage-2 neural reranker (`neo-ime-charlm-v1`).
//!
//! Directly loads compact `.safetensors` weights (4-bit/3-bit group-quantized dense or
//! Sparse Top-K MoE, or per-row INT8) and runs on `setsuna-engine`'s existing SIMD kernels
//! (`group_q::GroupWeights`, `moe_op::gemm_u8i8_f32`, `lse::row`) with zero external
//! inference runtime dependencies:
//!
//! - Pre-RMSNorm + NeoX Split-Half RoPE (arbitrary per-node `pos_ids`) + GQA + optional QK-Norm + SwiGLU.
//! - Optional Shared + Sparse Top-K MoE FFN layers and optional hash-indexed PLE layers.
//! - Persistent Prefix KV Cache (`[BOS] ctx [SEP]`) + 1-pass Cold-Prefix + Trie fusion.
//! - Local Diff-Window (`diff_win_left`, `diff_win_right`) with adaptive shrink and node cap
//!   (`max_fwd_nodes`) for bounded tail latency.
//! - Optional reverse / Bayesian left-context tier (`w_rev`, `w_rc`) for bidirectional models.

#![cfg_attr(
    not(target_arch = "x86_64"),
    allow(dead_code, unused_imports, unused_mut, unused_variables)
)]

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use setsuna_artifact::{Reranker, RerankerDefaults};
use unicode_normalization::UnicodeNormalization;

use crate::candidate::{Candidate, CandidateSource};
use crate::group_q::{nibbles_from_dense, GroupScratch, GroupWeights};
use crate::moe_op::{detect_isa, dot, gemm_u8i8_f32, quantize_row, Epilogue, Isa, Packed};
use crate::pipeline::ar_native::{map, parse_safetensors, Weights};
use crate::pipeline::lse;

pub const RERANKER_FORMAT: &str = "neo-ime-charlm-v1";

pub const PAD_ID: usize = 0;
pub const UNK_ID: usize = 1;
pub const SEP_ID: usize = 2;
pub const BOS_ID: usize = 3;
pub const EOS_ID: usize = 4;
pub const REV_BOS_ID: usize = 5;

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct PleMeta {
    pub orders: Vec<usize>,
    pub heads_per_order: usize,
    pub base_table_size: usize,
    pub dim: usize,
    pub bits: usize,
    pub seed: u64,
    pub slot_sizes: Vec<usize>,
    pub slot_offsets: Vec<usize>,
    pub total_rows: usize,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct RerankerModelConfig {
    pub direction: String,
    pub vocab_size: usize,
    pub d_model: usize,
    #[serde(default)]
    pub emb_dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub ffn: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub tie_embeddings: bool,
    pub qk_norm: bool,
    pub max_context_chars: usize,
    #[serde(default)]
    pub rev_max_context_chars: usize,
    #[serde(default = "default_true")]
    pub use_sep: bool,
    #[serde(default)]
    pub normalize_nfkc: bool,
    #[serde(default)]
    pub verifier_head: bool,
    #[serde(default)]
    pub rev_bos_id: usize,
    pub quant_mode: String,
    #[serde(default)]
    pub dense: bool,
    #[serde(default)]
    pub bits: usize,
    #[serde(default)]
    pub scale_bits: usize,
    #[serde(default)]
    pub group_sizes: HashMap<String, usize>,
    #[serde(default)]
    pub moe_num_experts: usize,
    #[serde(default)]
    pub moe_top_k: usize,
    #[serde(default)]
    pub moe_expert_ffn: usize,
    #[serde(default)]
    pub moe_shared_ffn: usize,
    #[serde(default)]
    pub moe_layers: Vec<usize>,
    #[serde(default)]
    pub tensor_bits: HashMap<String, usize>,
    #[serde(default)]
    pub ple: Option<PleMeta>,
}

impl RerankerModelConfig {
    #[inline]
    pub fn eff_emb_dim(&self) -> usize {
        if self.emb_dim > 0 && self.emb_dim < self.d_model {
            self.emb_dim
        } else {
            self.d_model
        }
    }

    #[inline]
    pub fn is_unified_bi(&self) -> bool {
        self.direction == "bi"
    }

    #[inline]
    pub fn eff_rev_bos_id(&self) -> usize {
        if self.rev_bos_id > 0 {
            self.rev_bos_id
        } else if self.is_unified_bi() {
            REV_BOS_ID
        } else {
            BOS_ID
        }
    }

    #[inline]
    pub fn eff_rev_max_ctx(&self) -> usize {
        if self.is_unified_bi() && self.rev_max_context_chars > 0 {
            self.rev_max_context_chars
        } else {
            self.max_context_chars
        }
    }
}

#[derive(Debug, Clone, Default)]
struct UnigramTrieNode {
    children: Vec<(char, usize)>,
    piece: Option<(usize, f64)>,
}

const BYTE_FALLBACK_PENALTY_PER_BYTE: f64 = -30.0;

/// Compact character or Unigram-subword + UTF-8 byte-fallback vocabulary.
///
/// Auto-detects format from `id<TAB>utf8_hex[<TAB>score]`:
/// - 2 columns: character-level mode.
/// - 3 columns: Unigram Viterbi DP subword mode.
#[derive(Debug, Clone)]
pub struct RerankerVocab {
    char_to_id: HashMap<char, usize>,
    byte_to_id: [usize; 256],
    unigram_trie: Vec<UnigramTrieNode>,
    pub is_subword: bool,
    pub vocab_size: usize,
}

impl RerankerVocab {
    pub fn from_hex_tsv(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read reranker vocab {}", path.display()))?;
        Self::parse_hex_tsv(&text)
    }

    fn insert_unigram_piece(trie: &mut Vec<UnigramTrieNode>, tok: &str, idx: usize, score: f64) {
        if tok.is_empty() {
            return;
        }
        let mut cur = 0usize;
        for ch in tok.chars() {
            let next = match trie[cur].children.binary_search_by_key(&ch, |&(c, _)| c) {
                Ok(pos) => trie[cur].children[pos].1,
                Err(pos) => {
                    let nid = trie.len();
                    trie.push(UnigramTrieNode::default());
                    trie[cur].children.insert(pos, (ch, nid));
                    nid
                }
            };
            cur = next;
        }
        match trie[cur].piece {
            Some((_, prev_sc)) if prev_sc >= score => {}
            _ => trie[cur].piece = Some((idx, score)),
        }
    }

    pub fn parse_hex_tsv(text: &str) -> Result<Self> {
        let mut char_to_id = HashMap::new();
        let mut byte_to_id = [UNK_ID; 256];
        let mut unigram_trie = vec![UnigramTrieNode::default()];
        let mut has_scores = false;
        let mut max_id = 5usize;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut cols = line.split('\t');
            let Some(i_s) = cols.next() else {
                continue;
            };
            let Some(h_s) = cols.next() else {
                continue;
            };
            let score_s = cols.next();
            let idx: usize = i_s.parse().context("reranker vocab id")?;
            max_id = max_id.max(idx);
            let bytes = decode_hex(h_s)?;
            if let Ok(tok) = std::str::from_utf8(&bytes) {
                if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                    if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                        byte_to_id[b as usize] = idx;
                    }
                    continue;
                }
                if idx <= 5
                    || matches!(
                        tok,
                        "[PAD]" | "[UNK]" | "[SEP]" | "[CLS]" | "[BLANK]" | "[MASK]"
                    )
                {
                    continue;
                }
                if let Some(sc_s) = score_s {
                    let sc: f64 = sc_s.parse().context("reranker vocab unigram score")?;
                    has_scores = true;
                    Self::insert_unigram_piece(&mut unigram_trie, tok, idx, sc);
                }
                let mut cs = tok.chars();
                if let (Some(ch), None) = (cs.next(), cs.next()) {
                    char_to_id.insert(ch, idx);
                }
            }
        }
        let is_subword = has_scores && !unigram_trie[0].children.is_empty();
        if !is_subword {
            unigram_trie.clear();
        }
        Ok(Self {
            char_to_id,
            byte_to_id,
            unigram_trie,
            is_subword,
            vocab_size: max_id + 1,
        })
    }

    fn encode_unigram(&self, s: &str, out: &mut Vec<usize>) {
        if s.is_empty() {
            return;
        }
        let chars: Vec<char> = s.chars().collect();
        let n = chars.len();
        let mut dp = vec![f64::NEG_INFINITY; n + 1];
        let mut back_pos = vec![0usize; n + 1];
        let mut back_tid = vec![usize::MAX; n + 1];
        dp[0] = 0.0;

        for i in 0..n {
            let base = dp[i];
            if !base.is_finite() {
                continue;
            }
            let mut cur = 0usize;
            let mut matched_single = false;
            for l in 1..=(n - i) {
                let ch = chars[i + l - 1];
                let Ok(pos) = self.unigram_trie[cur]
                    .children
                    .binary_search_by_key(&ch, |&(c, _)| c)
                else {
                    break;
                };
                cur = self.unigram_trie[cur].children[pos].1;
                if let Some((tid, sc)) = self.unigram_trie[cur].piece {
                    if l == 1 {
                        matched_single = true;
                    }
                    let cand = base + sc;
                    if cand > dp[i + l] {
                        dp[i + l] = cand;
                        back_pos[i + l] = i;
                        back_tid[i + l] = tid;
                    }
                }
            }
            if !matched_single {
                let nb = chars[i].len_utf8() as f64;
                let cand = base + BYTE_FALLBACK_PENALTY_PER_BYTE * nb;
                if cand > dp[i + 1] {
                    dp[i + 1] = cand;
                    back_pos[i + 1] = i;
                    back_tid[i + 1] = usize::MAX;
                }
            }
        }

        let start_len = out.len();
        let mut buf = [0u8; 4];
        let mut pos = n;
        while pos > 0 {
            let prev = back_pos[pos];
            let tid = back_tid[pos];
            if tid != usize::MAX {
                out.push(tid);
            } else {
                for &ch in chars[prev..pos].iter().rev() {
                    for &b in ch.encode_utf8(&mut buf).as_bytes().iter().rev() {
                        out.push(self.byte_to_id[b as usize]);
                    }
                }
            }
            pos = prev;
        }
        out[start_len..].reverse();
    }

    pub fn encode_str(&self, s: &str, out: &mut Vec<usize>) {
        if self.is_subword {
            self.encode_unigram(s, out);
            return;
        }
        let mut buf = [0u8; 4];
        for ch in s.chars() {
            if let Some(&id) = self.char_to_id.get(&ch) {
                out.push(id);
            } else {
                for &b in ch.encode_utf8(&mut buf).as_bytes() {
                    out.push(self.byte_to_id[b as usize]);
                }
            }
        }
    }

    pub fn encode_rev_str(&self, s: &str, out: &mut Vec<usize>) {
        if self.is_subword {
            let start_len = out.len();
            self.encode_unigram(s, out);
            out[start_len..].reverse();
            return;
        }
        let mut buf = [0u8; 4];
        for ch in s.chars().rev() {
            if let Some(&id) = self.char_to_id.get(&ch) {
                out.push(id);
            } else {
                for &b in ch.encode_utf8(&mut buf).as_bytes() {
                    out.push(self.byte_to_id[b as usize]);
                }
            }
        }
    }
}

fn decode_hex(s: &str) -> Result<Vec<u8>> {
    anyhow::ensure!(s.len() % 2 == 0, "odd hex length");
    let mut out = Vec::with_capacity(s.len() / 2);
    for i in (0..s.len()).step_by(2) {
        out.push(u8::from_str_radix(&s[i..i + 2], 16)?);
    }
    Ok(out)
}

fn tail_chars(s: &str, max_chars: usize) -> &str {
    if max_chars == 0 || s.is_empty() {
        return "";
    }
    match s.char_indices().rev().nth(max_chars - 1) {
        Some((b, _)) => &s[b..],
        None => s,
    }
}

// --- Linear abstraction supporting QG/Q4G (`GroupWeights`) and per-row INT8 (`Packed`) ---

enum Linear {
    Q4g {
        w: GroupWeights,
        out: usize,
    },
    RowI8 {
        w: Packed,
        scales: Vec<f32>,
        out: usize,
        inp: usize,
    },
}

impl Linear {
    fn load_row_i8(weights: &Weights, name: &str, out: usize, inp: usize) -> Result<Self> {
        let q = weights.i8(&format!("{name}.q"), &[out, inp])?;
        let scales = weights.f32(&format!("{name}.scales"), &[out])?.to_vec();
        let blocked = out % 16 == 0 && inp % 4 == 0;
        let packed = Packed::new(q, out, inp, blocked);
        Ok(Linear::RowI8 {
            w: packed,
            scales,
            out,
            inp,
        })
    }

    fn load(
        weights: &Weights,
        name: &str,
        out: usize,
        inp: usize,
        cfg: &RerankerModelConfig,
    ) -> Result<Self> {
        let mode = cfg.quant_mode.as_str();
        if mode == "qg" {
            let g = cfg
                .group_sizes
                .get(name)
                .copied()
                .with_context(|| format!("{name}: missing group_size in metadata for qg mode"))?;
            anyhow::ensure!(
                g > 0 && inp % g == 0,
                "{name}: group_size {g} does not divide inp {inp}"
            );
            let groups = inp / g;
            let bits = cfg
                .tensor_bits
                .get(name)
                .copied()
                .unwrap_or(if cfg.bits > 0 { cfg.bits } else { 4 });
            let (raw, _) = weights.u8_any(&format!("{name}.w"))?;
            let codes = nibbles_from_dense(raw, bits, out * inp)
                .map_err(|m| anyhow::anyhow!("{name}: dense unpack failed: {m}"))?;
            let scales = weights.f32(&format!("{name}.scales"), &[out, groups])?;
            let zeros = weights.zeros_f32(&format!("{name}.zeros"), &[out, groups])?;
            let gw = GroupWeights::in_place(&codes, scales, &zeros, out, inp, g)
                .map_err(|m| anyhow::anyhow!("{name}: {m}"))?;
            Ok(Linear::Q4g { w: gw, out })
        } else if mode == "q4g" {
            let (raw, shape) = weights.u8_any(&format!("{name}.w"))?;
            let [groups, n, half_g] = shape else {
                bail!("{name}.w expected 3D (groups, N, g/2), got {shape:?}");
            };
            let g = half_g * 2;
            anyhow::ensure!(
                *n == out && groups * g == inp,
                "{name}.w shape mismatch: {shape:?} vs ({out}, {inp})"
            );
            let scales = weights.f32(&format!("{name}.scales"), &[*n, *groups])?;
            let zeros = weights.zeros_f32(&format!("{name}.zeros"), &[*n, *groups])?;
            let gw = GroupWeights::in_place(raw, scales, &zeros, *n, inp, g)
                .map_err(|m| anyhow::anyhow!("{name}: {m}"))?;
            Ok(Linear::Q4g { w: gw, out })
        } else {
            Self::load_row_i8(weights, name, out, inp)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        isa: Isa,
        x: &[f32],
        rows: usize,
        y: &mut Vec<f32>,
        gs: &mut GroupScratch,
        qbuf: &mut Vec<u8>,
        xs: &mut Vec<(f32, i32)>,
        acc: &mut Vec<i32>,
    ) {
        match self {
            Linear::Q4g { w, out } => {
                y.resize(rows * *out, 0.0);
                w.forward_bias(x, y, None, gs);
            }
            Linear::RowI8 {
                w,
                scales,
                out,
                inp,
            } => {
                quantize_rows_u8_simd(isa, x, rows, *inp, qbuf, xs);
                y.resize(rows * *out, 0.0);
                let epi = Epilogue {
                    xs,
                    col: Some(scales),
                    scale: 1.0,
                    bias: None,
                    out: *out,
                };
                gemm_u8i8_f32(isa, qbuf, rows, w, &epi, acc, y);
            }
        }
    }

    /// Project shared input `x` through `(wq, wk, wv)` while quantizing `x` once.
    #[allow(clippy::too_many_arguments)]
    fn forward_qkv(
        isa: Isa,
        wq: &Linear,
        wk: &Linear,
        wv: &Linear,
        x: &[f32],
        rows: usize,
        q_out: &mut Vec<f32>,
        k_out: &mut Vec<f32>,
        v_out: &mut Vec<f32>,
        gs: &mut GroupScratch,
        qbuf: &mut Vec<u8>,
        xs: &mut Vec<(f32, i32)>,
        acc: &mut Vec<i32>,
    ) {
        match (wq, wk, wv) {
            (
                Linear::Q4g { w: gq, out: oq },
                Linear::Q4g { w: gk, out: ok },
                Linear::Q4g { w: gv, out: ov },
            ) if gq.g() == gk.g() && gq.g() == gv.g() => {
                gq.quantize_into_scratch(x, gs);
                q_out.resize(rows * *oq, 0.0);
                gq.forward_from_scratch(rows, q_out, None, gs);
                k_out.resize(rows * *ok, 0.0);
                gk.forward_from_scratch(rows, k_out, None, gs);
                v_out.resize(rows * *ov, 0.0);
                gv.forward_from_scratch(rows, v_out, None, gs);
            }
            (
                Linear::RowI8 {
                    w: pq,
                    scales: sq,
                    out: oq,
                    inp: iq,
                },
                Linear::RowI8 {
                    w: pk,
                    scales: sk,
                    out: ok,
                    inp: ik,
                },
                Linear::RowI8 {
                    w: pv,
                    scales: sv,
                    out: ov,
                    inp: iv,
                },
            ) if iq == ik && iq == iv => {
                quantize_rows_u8_simd(isa, x, rows, *iq, qbuf, xs);
                q_out.resize(rows * *oq, 0.0);
                let eq = Epilogue {
                    xs,
                    col: Some(sq),
                    scale: 1.0,
                    bias: None,
                    out: *oq,
                };
                gemm_u8i8_f32(isa, qbuf, rows, pq, &eq, acc, q_out);
                k_out.resize(rows * *ok, 0.0);
                let ek = Epilogue {
                    xs,
                    col: Some(sk),
                    scale: 1.0,
                    bias: None,
                    out: *ok,
                };
                gemm_u8i8_f32(isa, qbuf, rows, pk, &ek, acc, k_out);
                v_out.resize(rows * *ov, 0.0);
                let ev = Epilogue {
                    xs,
                    col: Some(sv),
                    scale: 1.0,
                    bias: None,
                    out: *ov,
                };
                gemm_u8i8_f32(isa, qbuf, rows, pv, &ev, acc, v_out);
            }
            _ => {
                wq.forward(isa, x, rows, q_out, gs, qbuf, xs, acc);
                wk.forward(isa, x, rows, k_out, gs, qbuf, xs, acc);
                wv.forward(isa, x, rows, v_out, gs, qbuf, xs, acc);
            }
        }
    }
}

#[inline(always)]
fn quantize_rows_u8_body(
    x: &[f32],
    rows: usize,
    inp: usize,
    qbuf: &mut Vec<u8>,
    xs: &mut Vec<(f32, i32)>,
) {
    qbuf.resize(rows * inp, 0);
    xs.clear();
    for r in 0..rows {
        xs.push(quantize_row(
            &x[r * inp..(r + 1) * inp],
            &mut qbuf[r * inp..(r + 1) * inp],
        ));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
unsafe fn quantize_rows_u8_avx512(
    x: &[f32],
    rows: usize,
    inp: usize,
    qbuf: &mut Vec<u8>,
    xs: &mut Vec<(f32, i32)>,
) {
    quantize_rows_u8_body(x, rows, inp, qbuf, xs)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_rows_u8_avx2(
    x: &[f32],
    rows: usize,
    inp: usize,
    qbuf: &mut Vec<u8>,
    xs: &mut Vec<(f32, i32)>,
) {
    quantize_rows_u8_body(x, rows, inp, qbuf, xs)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,ssse3,sse4.1")]
unsafe fn quantize_rows_u8_avx1(
    x: &[f32],
    rows: usize,
    inp: usize,
    qbuf: &mut Vec<u8>,
    xs: &mut Vec<(f32, i32)>,
) {
    quantize_rows_u8_body(x, rows, inp, qbuf, xs)
}

fn quantize_rows_u8_simd(
    isa: Isa,
    x: &[f32],
    rows: usize,
    inp: usize,
    qbuf: &mut Vec<u8>,
    xs: &mut Vec<(f32, i32)>,
) {
    #[cfg(target_arch = "x86_64")]
    match isa {
        // SAFETY (each): `isa` was detected from the running CPU's features.
        Isa::Vnni512 => return unsafe { quantize_rows_u8_avx512(x, rows, inp, qbuf, xs) },
        Isa::Vnni256 | Isa::Avx2 => return unsafe { quantize_rows_u8_avx2(x, rows, inp, qbuf, xs) },
        Isa::Avx => return unsafe { quantize_rows_u8_avx1(x, rows, inp, qbuf, xs) },
        _ => {}
    }
    let _ = isa;
    quantize_rows_u8_body(x, rows, inp, qbuf, xs)
}

struct MoeLayerW {
    router: Vec<f32>,
    experts_w13: Vec<Linear>,
    experts_w2: Vec<Linear>,
    num_experts: usize,
    top_k: usize,
    expert_ffn: usize,
}

#[inline]
fn splitmix64_u64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

struct PleW {
    max_order: usize,
    num_slots: usize,
    dim: usize,
    bits: usize,
    scale: f32,
    mults: Vec<Vec<u64>>,
    salts: Vec<u64>,
    slot_sizes: Vec<u64>,
    slot_offsets: Vec<usize>,
    table_q: Vec<u8>,
    table_scales: Vec<f32>,
    table_zeros: Vec<f32>,
    gate_proj: Vec<Linear>,
    out_proj: Vec<Linear>,
}

impl PleW {
    fn build_hash_params(meta: &PleMeta) -> (usize, Vec<Vec<u64>>, Vec<u64>) {
        let mut slot_orders = Vec::new();
        for &o in &meta.orders {
            for _ in 0..meta.heads_per_order {
                slot_orders.push(o);
            }
        }
        let max_order = meta.orders.iter().copied().max().unwrap_or(1);
        let mut st = meta.seed;
        let mut mults = Vec::with_capacity(slot_orders.len());
        let mut salts = Vec::with_capacity(slot_orders.len());
        for (s_idx, &o) in slot_orders.iter().enumerate() {
            let mut row_m = vec![0u64; max_order];
            for j in 0..o {
                st = splitmix64_u64(st.wrapping_add(1 + (s_idx as u64) * 17 + (j as u64) * 31));
                row_m[max_order - o + j] = st | 1;
            }
            mults.push(row_m);
            st = splitmix64_u64(st.wrapping_add(97 + (s_idx as u64) * 13));
            salts.push(st);
        }
        (max_order, mults, salts)
    }

    fn load(weights: &Weights, meta: &PleMeta, d_model: usize, layers: usize) -> Result<Self> {
        let (max_order, mults, salts) = Self::build_hash_params(meta);
        let num_slots = mults.len();
        let (raw_q, _) = weights.u8_any("ple.table.q")?;
        let table_q = raw_q.to_vec();
        let table_scales = weights
            .f32("ple.table.scales", &[meta.total_rows])?
            .to_vec();
        let table_zeros: Vec<f32> = if let Ok(z) = weights.u8("ple.table.zeros", &[meta.total_rows])
        {
            z.iter().map(|&b| b as f32).collect()
        } else {
            weights
                .f32("ple.table.zeros", &[meta.total_rows])?
                .to_vec()
        };
        let mut gate_proj = Vec::with_capacity(layers);
        let mut out_proj = Vec::with_capacity(layers);
        for li in 0..layers {
            gate_proj.push(Linear::load_row_i8(
                weights,
                &format!("ple.l{li}.gate"),
                meta.dim,
                d_model,
            )?);
            out_proj.push(Linear::load_row_i8(
                weights,
                &format!("ple.l{li}.out"),
                d_model,
                meta.dim,
            )?);
        }
        Ok(Self {
            max_order,
            num_slots,
            dim: meta.dim,
            bits: meta.bits,
            scale: 1.0 / (num_slots as f32).sqrt(),
            mults,
            salts,
            slot_sizes: meta.slot_sizes.iter().map(|&x| x as u64).collect(),
            slot_offsets: meta.slot_offsets.clone(),
            table_q,
            table_scales,
            table_zeros,
            gate_proj,
            out_proj,
        })
    }

    fn lookup(&self, ngrams: &[usize], t: usize, out: &mut Vec<f32>) {
        let dim = self.dim;
        let mo = self.max_order;
        let packed4 = self.bits <= 4 && dim % 2 == 0;
        let stride = if packed4 { dim / 2 } else { dim };
        out.resize(t * dim, 0.0);
        out[..t * dim].fill(0.0);
        for r in 0..t {
            let ng = &ngrams[r * mo..(r + 1) * mo];
            let dst = &mut out[r * dim..(r + 1) * dim];
            for s in 0..self.num_slots {
                let mut mixed = 0u64;
                let ms = &self.mults[s];
                for j in 0..mo {
                    mixed ^= (ng[j] as u64).wrapping_mul(ms[j]);
                }
                mixed ^= self.salts[s];
                let h = splitmix64_u64(mixed);
                let row = ((h & 0x7FFF_FFFF_FFFF_FFFF) % self.slot_sizes[s]) as usize
                    + self.slot_offsets[s];
                let sc = self.table_scales[row];
                let zp = self.table_zeros[row];
                let qrow = &self.table_q[row * stride..(row + 1) * stride];
                if packed4 {
                    for j in 0..stride {
                        let b = qrow[j];
                        dst[2 * j] += ((b & 0x0F) as f32 - zp) * sc;
                        dst[2 * j + 1] += ((b >> 4) as f32 - zp) * sc;
                    }
                } else {
                    for j in 0..dim {
                        dst[j] += (qrow[j] as f32 - zp) * sc;
                    }
                }
            }
            for v in dst.iter_mut() {
                *v *= self.scale;
            }
        }
    }
}

struct BlockW {
    ln1: Vec<f32>,
    ln2: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    w13: Option<Linear>,
    w2: Option<Linear>,
    ffn_dim: usize,
    moe: Option<MoeLayerW>,
}

/// Persistent Prefix KV Cache (`[BOS] ctx [SEP]`).
#[derive(Debug, Clone, Default)]
pub struct PrefixKvCache {
    pub prefix_ids: Vec<usize>,
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub last_hidden: Vec<f32>,
}

const KEPT_STATES: usize = 192;
const NO_STATE: usize = usize::MAX;

#[derive(Default)]
struct KeptStates {
    next: HashMap<(usize, usize), usize>,
    toks: Vec<usize>,
    parents: Vec<usize>,
    depths: Vec<usize>,
    used: Vec<u64>,
    answers: Vec<Vec<(usize, f32)>>,
    hidden: Vec<f32>,
    kv: Vec<f32>,
    kv_row: usize,
    computed: usize,
    call: u64,
}

impl KeptStates {
    fn begin(&mut self, d: usize) {
        if self.computed != self.toks.len() || self.hidden.len() != self.computed * d {
            *self = Self::default();
        }
        self.call += 1;
    }

    fn follow(&mut self, at: usize, tok: usize) -> usize {
        let new = self.toks.len();
        let i = *self.next.entry((at, tok)).or_insert(new);
        if i == new {
            self.toks.push(tok);
            self.parents.push(at);
            self.depths.push(if at == NO_STATE { 0 } else { self.depths[at] + 1 });
            self.used.push(self.call);
            self.answers.push(Vec::new());
        } else {
            self.used[i] = self.call;
        }
        i
    }

    fn answer(&self, at: usize, tok: usize) -> Option<f32> {
        self.answers[at]
            .iter()
            .find(|a| a.0 == tok)
            .map(|a| a.1)
    }

    fn ngrams(&self, first: usize, order: usize) -> Vec<usize> {
        let mut out = vec![BOS_ID; (self.toks.len() - first) * order];
        for (row, i) in out.chunks_exact_mut(order).zip(first..) {
            let mut at = i;
            for slot in row.iter_mut().rev() {
                if at == NO_STATE {
                    break;
                }
                *slot = self.toks[at];
                at = self.parents[at];
            }
        }
        out
    }

    fn trim(&mut self, most: usize) {
        let n = self.toks.len();
        if n <= most {
            return;
        }
        let mut used = self.used.clone();
        used.sort_unstable_by(|a, b| b.cmp(a));
        let oldest = used[most / 2];
        let d = self.hidden.len() / n;
        let mut moved = vec![NO_STATE; n];
        let mut to = 0;
        for i in 0..n {
            if self.used[i] <= oldest && self.used[i] != self.call {
                continue;
            }
            moved[i] = to;
            self.toks[to] = self.toks[i];
            self.depths[to] = self.depths[i];
            self.used[to] = self.used[i];
            self.parents[to] = match self.parents[i] {
                NO_STATE => NO_STATE,
                p => moved[p],
            };
            self.answers.swap(to, i);
            self.hidden.copy_within(i * d..(i + 1) * d, to * d);
            self.kv
                .copy_within(i * self.kv_row..(i + 1) * self.kv_row, to * self.kv_row);
            to += 1;
        }
        self.toks.truncate(to);
        self.depths.truncate(to);
        self.used.truncate(to);
        self.parents.truncate(to);
        self.answers.truncate(to);
        self.hidden.truncate(to * d);
        self.kv.truncate(to * self.kv_row);
        self.computed = to;
        self.next.clear();
        for i in 0..to {
            self.next.insert((self.parents[i], self.toks[i]), i);
        }
    }
}

/// Reusable scratch buffers for allocation-free steady-state reranking.
#[derive(Default)]
pub struct RerankerScratch {
    gs: GroupScratch,
    qbuf: Vec<u8>,
    xs: Vec<(f32, i32)>,
    acc: Vec<i32>,
    emb_buf: Vec<f32>,
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    scores: Vec<f32>,
    proj: Vec<f32>,
    ffn13: Vec<f32>,
    ffn_act: Vec<f32>,
    moe_in: Vec<f32>,
    moe_logits: Vec<f32>,
    moe_buckets: Vec<Vec<(usize, f32)>>,
    logits: Vec<f32>,
    ple_ngrams: Vec<usize>,
    ple_vec: Vec<f32>,
    ple_gate: Vec<f32>,
    ple_delta: Vec<f32>,
    active_k: Vec<usize>,
    row_map: Vec<usize>,
    unique_rows: Vec<usize>,
    local_rows: Vec<usize>,
    kept: KeptStates,
    rev_bos_cache: PrefixKvCache,
}

/// Native 1-thread CPU Stage-2 neural LM (`neo-ime-charlm-v1`).
pub struct NativeRerankerModel {
    pub cfg: RerankerModelConfig,
    isa: Isa,
    emb_dim: usize,
    emb_scales: Vec<f32>,
    emb_head: Packed,
    emb_in_proj: Option<Linear>,
    emb_out_proj: Option<Linear>,
    norm: Vec<f32>,
    blocks: Vec<BlockW>,
    ple: Option<PleW>,
    inv_freq: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

impl NativeRerankerModel {
    pub fn load(path: &Path) -> Result<Self> {
        let data = map(path)?;
        Self::from_bytes(&data).with_context(|| format!("load reranker {}", path.display()))
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let (cfg_json, weights) = parse_safetensors(data, RERANKER_FORMAT)?;
        let cfg: RerankerModelConfig =
            serde_json::from_str(&cfg_json).context("reranker config")?;
        let d = cfg.d_model;
        let emb_dim = cfg.eff_emb_dim();
        anyhow::ensure!(
            d > 0 && cfg.heads > 0 && cfg.kv_heads > 0 && d % cfg.heads == 0 && cfg.heads % cfg.kv_heads == 0,
            "invalid reranker dimensions: d={d}, heads={}, kv_heads={}",
            cfg.heads,
            cfg.kv_heads
        );
        let hd = d / cfg.heads;
        let kv_d = cfg.kv_heads * hd;

        let emb_q = weights.i8("tok_emb.q", &[cfg.vocab_size, emb_dim])?;
        let emb_scales = weights
            .f32("tok_emb.scales", &[cfg.vocab_size])?
            .to_vec();
        let head_blocked = cfg.vocab_size % 16 == 0 && emb_dim % 4 == 0;
        let emb_head = Packed::new(emb_q, cfg.vocab_size, emb_dim, head_blocked);
        let (emb_in_proj, emb_out_proj) = if emb_dim != d {
            let in_p = Linear::load_row_i8(&weights, "emb_in_proj", d, emb_dim)?;
            let out_p = Linear::load_row_i8(&weights, "emb_out_proj", emb_dim, d).ok();
            (Some(in_p), out_p)
        } else {
            (None, None)
        };
        let norm = weights.f32("norm.weight", &[d])?.to_vec();

        let mut blocks = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("b{i}");
            let ln1 = weights.f32(&format!("{p}.ln1.weight"), &[d])?.to_vec();
            let ln2 = weights.f32(&format!("{p}.ln2.weight"), &[d])?.to_vec();
            let (q_norm, k_norm) = if cfg.qk_norm {
                (
                    Some(weights.f32(&format!("{p}.q_norm.weight"), &[hd])?.to_vec()),
                    Some(weights.f32(&format!("{p}.k_norm.weight"), &[hd])?.to_vec()),
                )
            } else {
                (None, None)
            };
            let use_moe = cfg.moe_num_experts > 0
                && (cfg.moe_layers.is_empty() || cfg.moe_layers.contains(&i));
            let (w13, w2, ffn_dim, moe) = if use_moe {
                let (sw13, sw2, sdim) = if cfg.moe_shared_ffn > 0 {
                    (
                        Some(Linear::load(
                            &weights,
                            &format!("{p}.w13"),
                            2 * cfg.moe_shared_ffn,
                            d,
                            &cfg,
                        )?),
                        Some(Linear::load(
                            &weights,
                            &format!("{p}.w2"),
                            d,
                            cfg.moe_shared_ffn,
                            &cfg,
                        )?),
                        cfg.moe_shared_ffn,
                    )
                } else {
                    (None, None, 0)
                };
                let ne = cfg.moe_num_experts;
                let ef = cfg.moe_expert_ffn;
                let top_k = cfg.moe_top_k.max(1).min(ne);
                let router = weights
                    .f32(&format!("{p}.moe.router.weight"), &[ne, d])?
                    .to_vec();
                let mut experts_w13 = Vec::with_capacity(ne);
                let mut experts_w2 = Vec::with_capacity(ne);
                for e in 0..ne {
                    experts_w13.push(Linear::load(
                        &weights,
                        &format!("{p}.moe.e{e}.w13"),
                        2 * ef,
                        d,
                        &cfg,
                    )?);
                    experts_w2.push(Linear::load(
                        &weights,
                        &format!("{p}.moe.e{e}.w2"),
                        d,
                        ef,
                        &cfg,
                    )?);
                }
                (
                    sw13,
                    sw2,
                    sdim,
                    Some(MoeLayerW {
                        router,
                        experts_w13,
                        experts_w2,
                        num_experts: ne,
                        top_k,
                        expert_ffn: ef,
                    }),
                )
            } else {
                (
                    Some(Linear::load(
                        &weights,
                        &format!("{p}.w13"),
                        2 * cfg.ffn,
                        d,
                        &cfg,
                    )?),
                    Some(Linear::load(
                        &weights,
                        &format!("{p}.w2"),
                        d,
                        cfg.ffn,
                        &cfg,
                    )?),
                    cfg.ffn,
                    None,
                )
            };
            blocks.push(BlockW {
                ln1,
                ln2,
                q_norm,
                k_norm,
                wq: Linear::load(&weights, &format!("{p}.wq"), d, d, &cfg)?,
                wk: Linear::load(&weights, &format!("{p}.wk"), kv_d, d, &cfg)?,
                wv: Linear::load(&weights, &format!("{p}.wv"), kv_d, d, &cfg)?,
                wo: Linear::load(&weights, &format!("{p}.wo"), d, d, &cfg)?,
                w13,
                w2,
                ffn_dim,
                moe,
            });
        }

        let half = hd / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / cfg.rope_theta.powf((2 * i) as f32 / hd as f32))
            .collect();
        let (rope_cos, rope_sin) = Self::build_rope_tables(&inv_freq, cfg.max_seq_len.max(256));
        let ple = match &cfg.ple {
            Some(pm) => Some(PleW::load(&weights, pm, d, cfg.layers)?),
            None => None,
        };

        Ok(Self {
            cfg,
            isa: detect_isa(),
            emb_dim,
            emb_scales,
            emb_head,
            emb_in_proj,
            emb_out_proj,
            norm,
            blocks,
            ple,
            inv_freq,
            rope_cos,
            rope_sin,
        })
    }

    fn build_rope_tables(inv_freq: &[f32], max_pos: usize) -> (Vec<f32>, Vec<f32>) {
        let half = inv_freq.len();
        let mut cos_tbl = vec![0.0f32; max_pos * half];
        let mut sin_tbl = vec![0.0f32; max_pos * half];
        for p in 0..max_pos {
            let pf = p as f32;
            for j in 0..half {
                let (s, c) = (pf * inv_freq[j]).sin_cos();
                cos_tbl[p * half + j] = c;
                sin_tbl[p * half + j] = s;
            }
        }
        (cos_tbl, sin_tbl)
    }

    #[inline(always)]
    fn rms_norm_rows(x: &[f32], w: &[f32], rows: usize, d: usize, out: &mut Vec<f32>) {
        out.resize(rows * d, 0.0);
        for r in 0..rows {
            let src = &x[r * d..(r + 1) * d];
            let dst = &mut out[r * d..(r + 1) * d];
            let ss: f32 = src.iter().map(|&v| v * v).sum::<f32>() / d as f32;
            let inv = 1.0f32 / (ss + 1e-6).sqrt();
            for j in 0..d {
                dst[j] = src[j] * inv * w[j];
            }
        }
    }

    #[inline(always)]
    fn rms_norm_head_inplace(buf: &mut [f32], w: &[f32], rows: usize, heads: usize, hd: usize) {
        for r in 0..rows {
            for h in 0..heads {
                let s = &mut buf[(r * heads + h) * hd..(r * heads + h + 1) * hd];
                let ss: f32 = s.iter().map(|&v| v * v).sum::<f32>() / hd as f32;
                let inv = 1.0f32 / (ss + 1e-6).sqrt();
                for j in 0..hd {
                    s[j] *= inv * w[j];
                }
            }
        }
    }

    #[inline(always)]
    fn apply_rope_neox_inplace(
        buf: &mut [f32],
        pos: &[usize],
        inv_freq: &[f32],
        rope_cos: &[f32],
        rope_sin: &[f32],
        heads: usize,
        hd: usize,
    ) {
        let half = hd / 2;
        let max_pos = rope_cos.len() / half;
        for (t, &p) in pos.iter().enumerate() {
            if p < max_pos {
                let c_row = &rope_cos[p * half..(p + 1) * half];
                let s_row = &rope_sin[p * half..(p + 1) * half];
                for h in 0..heads {
                    let base = (t * heads + h) * hd;
                    for j in 0..half {
                        let cos = c_row[j];
                        let sin = s_row[j];
                        let x1 = buf[base + j];
                        let x2 = buf[base + half + j];
                        buf[base + j] = x1 * cos - x2 * sin;
                        buf[base + half + j] = x2 * cos + x1 * sin;
                    }
                }
            } else {
                let pf = p as f32;
                for h in 0..heads {
                    let base = (t * heads + h) * hd;
                    for j in 0..half {
                        let (sin, cos) = (pf * inv_freq[j]).sin_cos();
                        let x1 = buf[base + j];
                        let x2 = buf[base + half + j];
                        buf[base + j] = x1 * cos - x2 * sin;
                        buf[base + half + j] = x2 * cos + x1 * sin;
                    }
                }
            }
        }
    }

    #[inline]
    fn build_contiguous_ple_ngrams(toks: &[usize], max_order: usize, out: &mut Vec<usize>) {
        let t = toks.len();
        out.resize(t * max_order, BOS_ID);
        for r in 0..t {
            let dst = &mut out[r * max_order..(r + 1) * max_order];
            for (j, slot) in dst.iter_mut().enumerate() {
                let back = max_order - 1 - j;
                *slot = if r >= back { toks[r - back] } else { BOS_ID };
            }
        }
    }

    #[inline]
    fn build_trie_ple_ngrams(
        prefix_ids: &[usize],
        trie_toks: &[usize],
        trie_parent: &[usize],
        max_order: usize,
    ) -> Vec<usize> {
        let m = trie_toks.len();
        let p_len = prefix_ids.len();
        let mut out = vec![BOS_ID; m * max_order];
        for idx in 0..m {
            let dst = &mut out[idx * max_order..(idx + 1) * max_order];
            dst[max_order - 1] = trie_toks[idx];
            let mut par = trie_parent[idx];
            let mut p_cursor = p_len as isize - 1;
            for slot in (0..max_order.saturating_sub(1)).rev() {
                if par > 0 {
                    dst[slot] = trie_toks[par - 1];
                    par = trie_parent[par - 1];
                } else if p_cursor >= 0 {
                    dst[slot] = prefix_ids[p_cursor as usize];
                    p_cursor -= 1;
                } else {
                    dst[slot] = BOS_ID;
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_hidden(
        &self,
        toks: &[usize],
        pos: &[usize],
        mask: Option<&[f32]>,
        past_k: Option<&[Vec<f32>]>,
        past_v: Option<&[Vec<f32>]>,
        save_kv: Option<(usize, &mut Vec<Vec<f32>>, &mut Vec<Vec<f32>>)>,
        s: &mut RerankerScratch,
    ) -> Vec<f32> {
        self.forward_hidden_with_ple(toks, pos, mask, past_k, past_v, save_kv, None, s)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_hidden_with_ple(
        &self,
        toks: &[usize],
        pos: &[usize],
        mask: Option<&[f32]>,
        past_k: Option<&[Vec<f32>]>,
        past_v: Option<&[Vec<f32>]>,
        save_kv: Option<(usize, &mut Vec<Vec<f32>>, &mut Vec<Vec<f32>>)>,
        ple_ngrams: Option<&[usize]>,
        s: &mut RerankerScratch,
    ) -> Vec<f32> {
        #[cfg(target_arch = "x86_64")]
        match self.isa {
            // SAFETY (each): `self.isa` was detected from the running CPU's features.
            Isa::Vnni512 => {
                return unsafe {
                    self.forward_hidden_avx512(toks, pos, mask, past_k, past_v, save_kv, ple_ngrams, s)
                }
            }
            Isa::Vnni256 | Isa::Avx2 => {
                return unsafe {
                    self.forward_hidden_avx2(toks, pos, mask, past_k, past_v, save_kv, ple_ngrams, s)
                }
            }
            Isa::Avx => {
                return unsafe {
                    self.forward_hidden_avx1(toks, pos, mask, past_k, past_v, save_kv, ple_ngrams, s)
                }
            }
            _ => {}
        }
        self.forward_hidden_body(toks, pos, mask, past_k, past_v, save_kv, ple_ngrams, s)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn forward_hidden_avx512(
        &self,
        toks: &[usize],
        pos: &[usize],
        mask: Option<&[f32]>,
        past_k: Option<&[Vec<f32>]>,
        past_v: Option<&[Vec<f32>]>,
        save_kv: Option<(usize, &mut Vec<Vec<f32>>, &mut Vec<Vec<f32>>)>,
        ple_ngrams: Option<&[usize]>,
        s: &mut RerankerScratch,
    ) -> Vec<f32> {
        self.forward_hidden_body(toks, pos, mask, past_k, past_v, save_kv, ple_ngrams, s)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn forward_hidden_avx2(
        &self,
        toks: &[usize],
        pos: &[usize],
        mask: Option<&[f32]>,
        past_k: Option<&[Vec<f32>]>,
        past_v: Option<&[Vec<f32>]>,
        save_kv: Option<(usize, &mut Vec<Vec<f32>>, &mut Vec<Vec<f32>>)>,
        ple_ngrams: Option<&[usize]>,
        s: &mut RerankerScratch,
    ) -> Vec<f32> {
        self.forward_hidden_body(toks, pos, mask, past_k, past_v, save_kv, ple_ngrams, s)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,ssse3,sse4.1")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn forward_hidden_avx1(
        &self,
        toks: &[usize],
        pos: &[usize],
        mask: Option<&[f32]>,
        past_k: Option<&[Vec<f32>]>,
        past_v: Option<&[Vec<f32>]>,
        save_kv: Option<(usize, &mut Vec<Vec<f32>>, &mut Vec<Vec<f32>>)>,
        ple_ngrams: Option<&[usize]>,
        s: &mut RerankerScratch,
    ) -> Vec<f32> {
        self.forward_hidden_body(toks, pos, mask, past_k, past_v, save_kv, ple_ngrams, s)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn forward_hidden_body(
        &self,
        toks: &[usize],
        pos: &[usize],
        mask: Option<&[f32]>,
        past_k: Option<&[Vec<f32>]>,
        past_v: Option<&[Vec<f32>]>,
        mut save_kv: Option<(usize, &mut Vec<Vec<f32>>, &mut Vec<Vec<f32>>)>,
        ple_ngrams: Option<&[usize]>,
        s: &mut RerankerScratch,
    ) -> Vec<f32> {
        let t = toks.len();
        let d = self.cfg.d_model;
        let heads = self.cfg.heads;
        let kv_heads = self.cfg.kv_heads;
        let hd = d / heads;
        let kv_groups = heads / kv_heads;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let p_len = past_k.map_or(0, |pk| pk[0].len() / (kv_heads * hd));
        let total_kv = p_len + t;

        let ed = self.emb_dim;
        let embeddings = if self.emb_in_proj.is_some() {
            &mut s.emb_buf
        } else {
            &mut s.x
        };
        embeddings.resize(t * ed, 0.0);
        for (&tid, dst) in toks.iter().zip(embeddings.chunks_exact_mut(ed)) {
            let tid = tid.min(self.cfg.vocab_size - 1);
            self.emb_head.scaled_row(tid, self.emb_scales[tid], dst);
        }
        if let Some(in_proj) = &self.emb_in_proj {
            in_proj.forward(
                self.isa,
                &s.emb_buf,
                t,
                &mut s.x,
                &mut s.gs,
                &mut s.qbuf,
                &mut s.xs,
                &mut s.acc,
            );
        }

        if let Some(ple) = &self.ple {
            if let Some(ng) = ple_ngrams {
                ple.lookup(ng, t, &mut s.ple_vec);
            } else {
                Self::build_contiguous_ple_ngrams(toks, ple.max_order, &mut s.ple_ngrams);
                ple.lookup(&s.ple_ngrams, t, &mut s.ple_vec);
            }
        }

        if let Some((_, ko, vo)) = save_kv.as_mut() {
            ko.resize(self.cfg.layers, Vec::new());
            vo.resize(self.cfg.layers, Vec::new());
        }

        for (li, blk) in self.blocks.iter().enumerate() {
            if let Some(ple) = &self.ple {
                ple.gate_proj[li].forward(
                    self.isa,
                    &s.x,
                    t,
                    &mut s.ple_gate,
                    &mut s.gs,
                    &mut s.qbuf,
                    &mut s.xs,
                    &mut s.acc,
                );
                let pd = ple.dim;
                for j in 0..(t * pd) {
                    let g = 1.0f32 / (1.0f32 + lse::exp(-s.ple_gate[j]));
                    s.ple_gate[j] = g * s.ple_vec[j];
                }
                ple.out_proj[li].forward(
                    self.isa,
                    &s.ple_gate,
                    t,
                    &mut s.ple_delta,
                    &mut s.gs,
                    &mut s.qbuf,
                    &mut s.xs,
                    &mut s.acc,
                );
                for j in 0..(t * d) {
                    s.x[j] += s.ple_delta[j];
                }
            }
            Self::rms_norm_rows(&s.x, &blk.ln1, t, d, &mut s.h);
            Linear::forward_qkv(
                self.isa,
                &blk.wq,
                &blk.wk,
                &blk.wv,
                &s.h,
                t,
                &mut s.q,
                &mut s.k,
                &mut s.v,
                &mut s.gs,
                &mut s.qbuf,
                &mut s.xs,
                &mut s.acc,
            );

            if let (Some(qn), Some(kn)) = (&blk.q_norm, &blk.k_norm) {
                Self::rms_norm_head_inplace(&mut s.q, qn, t, heads, hd);
                Self::rms_norm_head_inplace(&mut s.k, kn, t, kv_heads, hd);
            }
            Self::apply_rope_neox_inplace(
                &mut s.q,
                pos,
                &self.inv_freq,
                &self.rope_cos,
                &self.rope_sin,
                heads,
                hd,
            );
            Self::apply_rope_neox_inplace(
                &mut s.k,
                pos,
                &self.inv_freq,
                &self.rope_cos,
                &self.rope_sin,
                kv_heads,
                hd,
            );

            if let Some((save_len, ko, vo)) = save_kv.as_mut() {
                let kv_take = (*save_len).min(t) * kv_heads * hd;
                ko[li].clear();
                ko[li].extend_from_slice(&s.k[..kv_take]);
                vo[li].clear();
                vo[li].extend_from_slice(&s.v[..kv_take]);
            }

            let pk_l = past_k.map(|pk| pk[li].as_slice());
            let pv_l = past_v.map(|pv| pv[li].as_slice());

            s.attn_out.resize(t * d, 0.0);
            s.scores.resize(total_kv, 0.0);

            for qt in 0..t {
                if let Some(m) = mask {
                    let m_row = &m[qt * total_kv..(qt + 1) * total_kv];
                    s.active_k.clear();
                    for (kt, &bias) in m_row.iter().enumerate() {
                        if bias.is_finite() {
                            s.active_k.push(kt);
                        }
                    }
                    let nk = s.active_k.len();
                    for h in 0..heads {
                        let kvh = h / kv_groups;
                        let q_vec = &s.q[(qt * heads + h) * hd..(qt * heads + h + 1) * hd];
                        let mut max_sc = f32::NEG_INFINITY;
                        for idx in 0..nk {
                            let kt = s.active_k[idx];
                            let k_vec = if kt < p_len {
                                let pk = pk_l.unwrap();
                                &pk[(kt * kv_heads + kvh) * hd..(kt * kv_heads + kvh + 1) * hd]
                            } else {
                                let ck = kt - p_len;
                                &s.k[(ck * kv_heads + kvh) * hd..(ck * kv_heads + kvh + 1) * hd]
                            };
                            let sc = dot(q_vec, k_vec) * inv_sqrt_hd + m_row[kt];
                            s.scores[idx] = sc;
                            if sc > max_sc {
                                max_sc = sc;
                            }
                        }
                        let mut sum_w = 0.0f32;
                        for idx in 0..nk {
                            let w = lse::exp(s.scores[idx] - max_sc);
                            s.scores[idx] = w;
                            sum_w += w;
                        }
                        let inv_sum = if sum_w > 0.0 { 1.0 / sum_w } else { 0.0 };
                        let out_h = &mut s.attn_out[(qt * heads + h) * hd..(qt * heads + h + 1) * hd];
                        out_h.fill(0.0);
                        for idx in 0..nk {
                            let w = s.scores[idx] * inv_sum;
                            let kt = s.active_k[idx];
                            let v_vec = if kt < p_len {
                                let pv = pv_l.unwrap();
                                &pv[(kt * kv_heads + kvh) * hd..(kt * kv_heads + kvh + 1) * hd]
                            } else {
                                let ck = kt - p_len;
                                &s.v[(ck * kv_heads + kvh) * hd..(ck * kv_heads + kvh + 1) * hd]
                            };
                            for (o, &vv) in out_h.iter_mut().zip(v_vec) {
                                *o += w * vv;
                            }
                        }
                    }
                } else {
                    let causal_end = p_len + qt + 1;
                    for h in 0..heads {
                        let kvh = h / kv_groups;
                        let q_vec = &s.q[(qt * heads + h) * hd..(qt * heads + h + 1) * hd];
                        let mut max_sc = f32::NEG_INFINITY;
                        for kt in 0..causal_end {
                            let k_vec = if kt < p_len {
                                let pk = pk_l.unwrap();
                                &pk[(kt * kv_heads + kvh) * hd..(kt * kv_heads + kvh + 1) * hd]
                            } else {
                                let ck = kt - p_len;
                                &s.k[(ck * kv_heads + kvh) * hd..(ck * kv_heads + kvh + 1) * hd]
                            };
                            let sc = dot(q_vec, k_vec) * inv_sqrt_hd;
                            s.scores[kt] = sc;
                            if sc > max_sc {
                                max_sc = sc;
                            }
                        }
                        let mut sum_w = 0.0f32;
                        for kt in 0..causal_end {
                            let w = lse::exp(s.scores[kt] - max_sc);
                            s.scores[kt] = w;
                            sum_w += w;
                        }
                        let inv_sum = if sum_w > 0.0 { 1.0 / sum_w } else { 0.0 };
                        let out_h = &mut s.attn_out[(qt * heads + h) * hd..(qt * heads + h + 1) * hd];
                        out_h.fill(0.0);
                        for kt in 0..causal_end {
                            let w = s.scores[kt] * inv_sum;
                            let v_vec = if kt < p_len {
                                let pv = pv_l.unwrap();
                                &pv[(kt * kv_heads + kvh) * hd..(kt * kv_heads + kvh + 1) * hd]
                            } else {
                                let ck = kt - p_len;
                                &s.v[(ck * kv_heads + kvh) * hd..(ck * kv_heads + kvh + 1) * hd]
                            };
                            for (o, &vv) in out_h.iter_mut().zip(v_vec) {
                                *o += w * vv;
                            }
                        }
                    }
                }
            }

            blk.wo.forward(
                self.isa,
                &s.attn_out,
                t,
                &mut s.proj,
                &mut s.gs,
                &mut s.qbuf,
                &mut s.xs,
                &mut s.acc,
            );
            for j in 0..(t * d) {
                s.x[j] += s.proj[j];
            }

            Self::rms_norm_rows(&s.x, &blk.ln2, t, d, &mut s.h);
            if let (Some(w13), Some(w2)) = (&blk.w13, &blk.w2) {
                w13.forward(
                    self.isa,
                    &s.h,
                    t,
                    &mut s.ffn13,
                    &mut s.gs,
                    &mut s.qbuf,
                    &mut s.xs,
                    &mut s.acc,
                );
                let ffn = blk.ffn_dim;
                s.ffn_act.resize(t * ffn, 0.0);
                for r in 0..t {
                    let gate = &s.ffn13[r * 2 * ffn..r * 2 * ffn + ffn];
                    let up = &s.ffn13[r * 2 * ffn + ffn..(r + 1) * 2 * ffn];
                    let act = &mut s.ffn_act[r * ffn..(r + 1) * ffn];
                    let mut g_ch = gate.chunks_exact(16);
                    let mut u_ch = up.chunks_exact(16);
                    let mut a_ch = act.chunks_exact_mut(16);
                    for ((gc, uc), ac) in (&mut g_ch).zip(&mut u_ch).zip(&mut a_ch) {
                        for i in 0..16 {
                            let g = gc[i];
                            ac[i] = (g / (1.0 + lse::exp(-g))) * uc[i];
                        }
                    }
                    for ((&g, &u), a) in g_ch
                        .remainder()
                        .iter()
                        .zip(u_ch.remainder())
                        .zip(a_ch.into_remainder())
                    {
                        *a = (g / (1.0 + lse::exp(-g))) * u;
                    }
                }
                w2.forward(
                    self.isa,
                    &s.ffn_act,
                    t,
                    &mut s.proj,
                    &mut s.gs,
                    &mut s.qbuf,
                    &mut s.xs,
                    &mut s.acc,
                );
                for j in 0..(t * d) {
                    s.x[j] += s.proj[j];
                }
            }
            if let Some(moe) = &blk.moe {
                let ne = moe.num_experts;
                let k = moe.top_k;
                let ef = moe.expert_ffn;
                if s.moe_buckets.len() < ne {
                    s.moe_buckets.resize_with(ne, Vec::new);
                }
                for bkt in s.moe_buckets.iter_mut().take(ne) {
                    bkt.clear();
                }
                s.moe_logits.resize(ne, 0.0);
                for r in 0..t {
                    let hr = &s.h[r * d..(r + 1) * d];
                    let mut max_l = f32::NEG_INFINITY;
                    for e in 0..ne {
                        let lg = dot(hr, &moe.router[e * d..(e + 1) * d]);
                        s.moe_logits[e] = lg;
                        if lg > max_l {
                            max_l = lg;
                        }
                    }
                    let mut sum_p = 0.0f32;
                    for e in 0..ne {
                        let p = (s.moe_logits[e] - max_l).exp();
                        s.moe_logits[e] = p;
                        sum_p += p;
                    }
                    let inv_p = if sum_p > 0.0 {
                        1.0 / sum_p
                    } else {
                        1.0 / ne as f32
                    };
                    for e in 0..ne {
                        s.moe_logits[e] *= inv_p;
                    }
                    let mut chosen: [(usize, f32); 8] = [(0, 0.0); 8];
                    let k_eff = k.min(8).min(ne);
                    let mut w_sum = 0.0f32;
                    for chosen_slot in chosen.iter_mut().take(k_eff) {
                        let mut best_e = 0usize;
                        let mut best_p = f32::NEG_INFINITY;
                        for e in 0..ne {
                            let p = s.moe_logits[e];
                            if p > best_p {
                                best_p = p;
                                best_e = e;
                            }
                        }
                        s.moe_logits[best_e] = f32::NEG_INFINITY;
                        *chosen_slot = (best_e, best_p);
                        w_sum += best_p;
                    }
                    let inv_w = if k_eff == 1 {
                        1.0
                    } else if w_sum > 1e-12 {
                        1.0 / w_sum
                    } else {
                        1.0 / k_eff as f32
                    };
                    for &(e, p) in chosen.iter().take(k_eff) {
                        s.moe_buckets[e].push((r, p * inv_w));
                    }
                }
                for e in 0..ne {
                    let m = s.moe_buckets[e].len();
                    if m == 0 {
                        continue;
                    }
                    s.moe_in.resize(m * d, 0.0);
                    for (bi, &(r, _)) in s.moe_buckets[e].iter().enumerate() {
                        s.moe_in[bi * d..(bi + 1) * d]
                            .copy_from_slice(&s.h[r * d..(r + 1) * d]);
                    }
                    moe.experts_w13[e].forward(
                        self.isa,
                        &s.moe_in,
                        m,
                        &mut s.ffn13,
                        &mut s.gs,
                        &mut s.qbuf,
                        &mut s.xs,
                        &mut s.acc,
                    );
                    s.ffn_act.resize(m * ef, 0.0);
                    for bi in 0..m {
                        let gate = &s.ffn13[bi * 2 * ef..bi * 2 * ef + ef];
                        let up = &s.ffn13[bi * 2 * ef + ef..(bi + 1) * 2 * ef];
                        let act = &mut s.ffn_act[bi * ef..(bi + 1) * ef];
                        for j in 0..ef {
                            let g = gate[j];
                            act[j] = (g / (1.0 + lse::exp(-g))) * up[j];
                        }
                    }
                    moe.experts_w2[e].forward(
                        self.isa,
                        &s.ffn_act,
                        m,
                        &mut s.proj,
                        &mut s.gs,
                        &mut s.qbuf,
                        &mut s.xs,
                        &mut s.acc,
                    );
                    for (bi, &(r, w)) in s.moe_buckets[e].iter().enumerate() {
                        let dst = &mut s.x[r * d..(r + 1) * d];
                        let src = &s.proj[bi * d..(bi + 1) * d];
                        for j in 0..d {
                            dst[j] += w * src[j];
                        }
                    }
                }
            }
        }

        Self::rms_norm_rows(&s.x, &self.norm, t, d, &mut s.h);
        s.h[..t * d].to_vec()
    }

    fn gather_logprobs(
        &self,
        states: &[f32],
        q_rows: &[usize],
        q_toks: &[usize],
        s: &mut RerankerScratch,
    ) -> Vec<f32> {
        if q_rows.is_empty() {
            return Vec::new();
        }
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let n_states = states.len() / d;
        s.row_map.resize(n_states, usize::MAX);
        s.row_map[..n_states].fill(usize::MAX);
        s.unique_rows.clear();
        s.local_rows.clear();
        for &r in q_rows {
            let mut u = s.row_map[r];
            if u == usize::MAX {
                u = s.unique_rows.len();
                s.row_map[r] = u;
                s.unique_rows.push(r);
            }
            s.local_rows.push(u);
        }
        let u_cnt = s.unique_rows.len();
        let ed = self.emb_dim;
        if let Some(out_proj) = &self.emb_out_proj {
            s.h.resize(u_cnt * d, 0.0);
            for (u, &r) in s.unique_rows.iter().enumerate() {
                s.h[u * d..(u + 1) * d].copy_from_slice(&states[r * d..(r + 1) * d]);
            }
            out_proj.forward(
                self.isa,
                &s.h,
                u_cnt,
                &mut s.emb_buf,
                &mut s.gs,
                &mut s.qbuf,
                &mut s.xs,
                &mut s.acc,
            );
            quantize_rows_u8_simd(self.isa, &s.emb_buf, u_cnt, ed, &mut s.qbuf, &mut s.xs);
        } else {
            s.h.resize(u_cnt * d, 0.0);
            for (u, &r) in s.unique_rows.iter().enumerate() {
                s.h[u * d..(u + 1) * d].copy_from_slice(&states[r * d..(r + 1) * d]);
            }
            quantize_rows_u8_simd(self.isa, &s.h, u_cnt, d, &mut s.qbuf, &mut s.xs);
        }
        const TILE: usize = 12;
        let mut result = vec![0.0; q_toks.len()];
        let mut lse_vals = [0.0; TILE];
        let len = u_cnt.min(TILE) * v;
        if len > s.logits.len() {
            s.logits.reserve_exact(len - s.logits.len());
            s.logits.resize(len, 0.0);
        }
        for first in (0..u_cnt).step_by(TILE) {
            let end = (first + TILE).min(u_cnt);
            let epi = Epilogue {
                xs: &s.xs[first..end],
                col: Some(&self.emb_scales),
                scale: 1.0,
                bias: None,
                out: v,
            };
            gemm_u8i8_f32(
                self.isa,
                &s.qbuf[first * ed..],
                end - first,
                &self.emb_head,
                &epi,
                &mut s.acc,
                &mut s.logits,
            );
            for (lse_v, row) in lse_vals[..end - first]
                .iter_mut()
                .zip(s.logits.chunks_exact(v))
            {
                *lse_v = lse::row(row);
            }
            for (i, &tok) in q_toks.iter().enumerate() {
                let u = s.local_rows[i];
                if (first..end).contains(&u) {
                    result[i] = s.logits[(u - first) * v + tok] - lse_vals[u - first];
                }
            }
        }
        result
    }

    fn ensure_rev_bos_cache(&self, prefix_ids: &[usize], s: &mut RerankerScratch) {
        if s.rev_bos_cache.prefix_ids == prefix_ids && !s.rev_bos_cache.last_hidden.is_empty() {
            return;
        }
        let p_len = prefix_ids.len();
        let pos: Vec<usize> = (0..p_len).collect();
        let mut k = Vec::new();
        let mut v = Vec::new();
        let h = self.forward_hidden(
            prefix_ids,
            &pos,
            None,
            None,
            None,
            Some((p_len, &mut k, &mut v)),
            s,
        );
        let d = self.cfg.d_model;
        s.rev_bos_cache = PrefixKvCache {
            prefix_ids: prefix_ids.to_vec(),
            k,
            v,
            last_hidden: h[(p_len - 1) * d..p_len * d].to_vec(),
        };
    }

    fn score_trie_from_prefix_ex(
        &self,
        prefix_ids: &[usize],
        cand_seqs: &[Vec<usize>],
        skip_common_prefix_logits: bool,
        s: &mut RerankerScratch,
    ) -> Vec<f32> {
        if cand_seqs.is_empty() {
            return Vec::new();
        }
        let common_prefix = if skip_common_prefix_logits && cand_seqs.len() >= 2 {
            let min_l = cand_seqs.iter().map(|v| v.len()).min().unwrap_or(0);
            (0..min_l)
                .take_while(|&i| cand_seqs[1..].iter().all(|v| v[i] == cand_seqs[0][i]))
                .count()
        } else {
            0
        };

        let mut kept = std::mem::take(&mut s.kept);
        kept.begin(self.cfg.d_model);
        let start = prefix_ids
            .iter()
            .fold(NO_STATE, |at, &tok| kept.follow(at, tok));
        let mut asks: Vec<(usize, usize)> = Vec::new();
        let mut cand_ranges: Vec<(usize, usize)> = Vec::with_capacity(cand_seqs.len());
        for seq in cand_seqs {
            let from = asks.len();
            let mut at = start;
            for (i, &tok) in seq.iter().enumerate() {
                if i >= common_prefix {
                    asks.push((at, tok));
                }
                if i + 1 < seq.len() {
                    at = kept.follow(at, tok);
                }
            }
            cand_ranges.push((from, asks.len()));
        }
        self.compute_states(&mut kept, s);
        let log_probs = self.kept_logprobs(&mut kept, &asks, s);
        kept.trim(KEPT_STATES);
        s.kept = kept;
        cand_ranges
            .iter()
            .map(|&(a, b)| log_probs[a..b].iter().sum())
            .collect()
    }

    fn compute_states(&self, kept: &mut KeptStates, s: &mut RerankerScratch) {
        let first = kept.computed;
        let new = kept.toks.len() - first;
        if new == 0 {
            return;
        }
        let kv_d = self.cfg.kv_heads * (self.cfg.d_model / self.cfg.heads);
        let mut column = vec![usize::MAX; first];
        let mut past: Vec<usize> = Vec::new();
        for i in first..first + new {
            let mut at = kept.parents[i];
            while at != NO_STATE {
                if at < first {
                    if column[at] != usize::MAX {
                        break;
                    }
                    column[at] = 0;
                    past.push(at);
                }
                at = kept.parents[at];
            }
        }
        past.sort_unstable();
        for (c, &i) in past.iter().enumerate() {
            column[i] = c;
        }
        let width = past.len() + new;
        let mut mask = vec![f32::NEG_INFINITY; new * width];
        for (row, i) in mask.chunks_exact_mut(width).zip(first..) {
            let mut at = i;
            while at != NO_STATE {
                let c = if at < first {
                    column[at]
                } else {
                    past.len() + at - first
                };
                row[c] = 0.0;
                at = kept.parents[at];
            }
        }
        let gather = |part: usize| -> Vec<Vec<f32>> {
            (0..self.cfg.layers)
                .map(|l| {
                    let mut rows = Vec::with_capacity(past.len() * kv_d);
                    for &i in &past {
                        let from = i * kept.kv_row + (2 * l + part) * kv_d;
                        rows.extend_from_slice(&kept.kv[from..from + kv_d]);
                    }
                    rows
                })
                .collect()
        };
        let (past_k, past_v) = (gather(0), gather(1));
        let ngrams = self.ple.as_ref().map(|p| kept.ngrams(first, p.max_order));
        let mut k = Vec::new();
        let mut v = Vec::new();
        let hidden = self.forward_hidden_with_ple(
            &kept.toks[first..],
            &kept.depths[first..],
            Some(&mask),
            Some(&past_k),
            Some(&past_v),
            Some((new, &mut k, &mut v)),
            ngrams.as_deref(),
            s,
        );
        kept.hidden.extend_from_slice(&hidden);
        kept.kv_row = 2 * self.cfg.layers * kv_d;
        for r in 0..new {
            for (kl, vl) in k.iter().zip(&v) {
                kept.kv.extend_from_slice(&kl[r * kv_d..(r + 1) * kv_d]);
                kept.kv.extend_from_slice(&vl[r * kv_d..(r + 1) * kv_d]);
            }
        }
        kept.computed = kept.toks.len();
    }

    fn kept_logprobs(
        &self,
        kept: &mut KeptStates,
        asks: &[(usize, usize)],
        s: &mut RerankerScratch,
    ) -> Vec<f32> {
        let (rows, toks): (Vec<usize>, Vec<usize>) = asks
            .iter()
            .filter(|&&(at, tok)| kept.answer(at, tok).is_none())
            .copied()
            .unzip();
        let log_probs = self.gather_logprobs(&kept.hidden, &rows, &toks, s);
        for ((at, tok), lp) in rows.into_iter().zip(toks).zip(log_probs) {
            kept.answers[at].push((tok, lp));
        }
        asks.iter()
            .map(|&(at, tok)| kept.answer(at, tok).expect("asked above"))
            .collect()
    }

    #[inline]
    fn norm_input<'a>(&self, text: &'a str) -> Cow<'a, str> {
        if self.cfg.normalize_nfkc && !text.is_empty() {
            Cow::Owned(text.nfkc().collect())
        } else {
            Cow::Borrowed(text)
        }
    }

    /// 1-Pass Forward Prefix-Trie: `log P_fwd(cand [EOS] | [BOS] ctx ([SEP]))`.
    pub fn score_forward_prefix_trie(
        &self,
        vocab: &RerankerVocab,
        context: &str,
        candidates: &[&str],
        s: &mut RerankerScratch,
    ) -> Vec<f32> {
        let ctx_s = self.norm_input(context);
        let mut prefix_ids = vec![BOS_ID];
        vocab.encode_str(
            tail_chars(ctx_s.as_ref(), self.cfg.max_context_chars),
            &mut prefix_ids,
        );
        if self.cfg.use_sep {
            prefix_ids.push(SEP_ID);
        }
        let cand_seqs: Vec<Vec<usize>> = candidates
            .iter()
            .map(|c| {
                let cn = self.norm_input(c);
                let mut v = Vec::new();
                vocab.encode_str(cn.as_ref(), &mut v);
                v.push(EOS_ID);
                v
            })
            .collect();
        self.score_trie_from_prefix_ex(&prefix_ids, &cand_seqs, false, s)
    }

    /// Extract Local Diff-Window `(win_left, win_cands, at_end)` around the competing span across `candidates`.
    pub fn extract_diff_window(
        context: &str,
        candidates: &[&str],
        w_left: usize,
        w_right: usize,
        pad_left: usize,
    ) -> (String, Vec<String>, bool) {
        if candidates.len() <= 1 {
            let c0 = candidates.first().copied().unwrap_or("").to_string();
            let lctx = if w_left > 0 {
                tail_chars(context, w_left).to_string()
            } else {
                String::new()
            };
            return (lctx, vec![c0], true);
        }
        let char_vecs: Vec<Vec<char>> = candidates.iter().map(|c| c.chars().collect()).collect();
        let c0 = &char_vecs[0];
        let mut lcp = c0.len();
        for cv in &char_vecs[1..] {
            let m = lcp.min(cv.len());
            let mut i = 0;
            while i < m && c0[i] == cv[i] {
                i += 1;
            }
            lcp = i;
        }
        let mut lcs = char_vecs
            .iter()
            .map(|cv| cv.len() - lcp)
            .min()
            .unwrap_or(0);
        for cv in &char_vecs[1..] {
            let m = lcs.min(cv.len() - lcp);
            let mut i = 0;
            while i < m && c0[c0.len() - 1 - i] == cv[cv.len() - 1 - i] {
                i += 1;
            }
            lcs = i;
        }
        let mut split = lcp.saturating_sub(pad_left);
        while lcs > 0 && char_vecs.iter().any(|cv| cv.len().saturating_sub(lcs) <= split) {
            lcs -= 1;
        }
        while split > 0 && char_vecs.iter().any(|cv| cv.len().saturating_sub(lcs) <= split) {
            split -= 1;
        }

        let mut left_full = String::from(context);
        for &ch in &c0[..split] {
            left_full.push(ch);
        }
        let win_left = if w_left > 0 {
            tail_chars(&left_full, w_left).to_string()
        } else {
            String::new()
        };
        let r_keep = lcs.min(w_right);
        let at_end = lcs <= w_right;
        let win_cands: Vec<String> = char_vecs
            .iter()
            .map(|cv| {
                let end = cv.len() - lcs + r_keep;
                cv[split..end].iter().collect()
            })
            .collect();
        (win_left, win_cands, at_end)
    }

    #[allow(clippy::too_many_arguments)]
    fn score_forward_diff_window_ex(
        &self,
        vocab: &RerankerVocab,
        win_left: &str,
        win_cands: &[&str],
        append_eos: bool,
        max_nodes: usize,
        skip_common_prefix_logits: bool,
        s: &mut RerankerScratch,
    ) -> Option<(Vec<f32>, Vec<usize>)> {
        let ctx_s = self.norm_input(win_left);
        let mut prefix_ids = vec![BOS_ID];
        vocab.encode_str(
            tail_chars(ctx_s.as_ref(), self.cfg.max_context_chars),
            &mut prefix_ids,
        );
        if self.cfg.use_sep {
            prefix_ids.push(SEP_ID);
        }
        let mut cand_seqs: Vec<Vec<usize>> = Vec::with_capacity(win_cands.len());
        let mut ntoks: Vec<usize> = Vec::with_capacity(win_cands.len());
        for &c in win_cands {
            let cn = self.norm_input(c);
            let mut v = Vec::new();
            vocab.encode_str(cn.as_ref(), &mut v);
            ntoks.push(v.len());
            if append_eos {
                v.push(EOS_ID);
            }
            cand_seqs.push(v);
        }
        if max_nodes > 0 {
            let mut children: Vec<HashMap<usize, usize>> = vec![HashMap::new()];
            for seq in &cand_seqs {
                let mut cur = 0usize;
                let last_i = seq.len().saturating_sub(1);
                for (i, &tok) in seq.iter().enumerate() {
                    if i < last_i {
                        let nxt = if let Some(&id) = children[cur].get(&tok) {
                            id
                        } else {
                            let id = children.len();
                            children[cur].insert(tok, id);
                            children.push(HashMap::new());
                            id
                        };
                        cur = nxt;
                    }
                }
            }
            let total_nodes = prefix_ids.len() + (children.len() - 1);
            if total_nodes > max_nodes {
                return None;
            }
        }
        let lps = self.score_trie_from_prefix_ex(
            &prefix_ids,
            &cand_seqs,
            skip_common_prefix_logits,
            s,
        );
        Some((lps, ntoks))
    }

    #[allow(clippy::too_many_arguments)]
    fn score_reverse_exact_with_ctx_cap_ex(
        &self,
        vocab: &RerankerVocab,
        context: &str,
        candidates: &[&str],
        max_ctx_chars: usize,
        skip_common_prefix_logits: bool,
        need_rev_out: bool,
        s: &mut RerankerScratch,
    ) -> (Vec<f32>, Vec<f32>) {
        if candidates.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let rbos = self.cfg.eff_rev_bos_id();
        let rev_max_ctx = if max_ctx_chars > 0 {
            max_ctx_chars.min(self.cfg.eff_rev_max_ctx())
        } else {
            self.cfg.eff_rev_max_ctx()
        };
        let ctx_s = self.norm_input(context);
        let mut ctx_rev = Vec::new();
        vocab.encode_rev_str(tail_chars(ctx_s.as_ref(), rev_max_ctx), &mut ctx_rev);

        let mut cand_seqs: Vec<Vec<usize>> = Vec::with_capacity(candidates.len());
        let mut out_counts: Vec<usize> = Vec::with_capacity(candidates.len());
        for &c in candidates {
            let cn = self.norm_input(c);
            let mut seq = Vec::new();
            vocab.encode_rev_str(cn.as_ref(), &mut seq);
            if self.cfg.use_sep {
                seq.push(SEP_ID);
            }
            out_counts.push(seq.len());
            seq.extend_from_slice(&ctx_rev);
            seq.push(EOS_ID);
            cand_seqs.push(seq);
        }

        let common_out_prefix = if skip_common_prefix_logits && cand_seqs.len() >= 2 {
            let min_out = out_counts.iter().copied().min().unwrap_or(0);
            let mut cp = 0usize;
            while cp < min_out && cand_seqs[1..].iter().all(|v| v[cp] == cand_seqs[0][cp]) {
                cp += 1;
            }
            cp
        } else {
            0
        };

        let prefix_ids = [rbos];
        self.ensure_rev_bos_cache(&prefix_ids, s);
        let p_len = 1usize;
        let d = self.cfg.d_model;

        let mut trie_toks: Vec<usize> = Vec::new();
        let mut trie_parent: Vec<usize> = Vec::new();
        let mut trie_depth: Vec<usize> = Vec::new();
        let mut children: Vec<HashMap<usize, usize>> = vec![HashMap::new()];

        let mut q_rows: Vec<usize> = Vec::new();
        let mut q_toks: Vec<usize> = Vec::new();
        let mut split_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(cand_seqs.len());

        for (seq, &oc) in cand_seqs.iter().zip(&out_counts) {
            let st_ro = q_rows.len();
            let mut cur = 0usize;
            let last_i = seq.len().saturating_sub(1);
            let mut st_rc = st_ro;
            for (i, &tok) in seq.iter().enumerate() {
                if i == oc {
                    st_rc = q_rows.len();
                }
                if i >= oc || (need_rev_out && i >= common_out_prefix) {
                    q_rows.push(cur);
                    q_toks.push(tok);
                }
                if i < last_i {
                    let nxt = if let Some(&id) = children[cur].get(&tok) {
                        id
                    } else {
                        let id = children.len();
                        children[cur].insert(tok, id);
                        children.push(HashMap::new());
                        trie_toks.push(tok);
                        trie_parent.push(cur);
                        trie_depth.push(i);
                        id
                    };
                    cur = nxt;
                }
            }
            if oc >= seq.len() {
                st_rc = q_rows.len();
            }
            split_ranges.push((st_ro, st_rc, q_rows.len()));
        }

        let m = trie_toks.len();
        let mut all_states = Vec::with_capacity((1 + m) * d);
        let rev_bos = std::mem::take(&mut s.rev_bos_cache);
        all_states.extend_from_slice(&rev_bos.last_hidden);

        if m > 0 {
            let total_kv = p_len + m;
            let mut mask = vec![f32::NEG_INFINITY; m * total_kv];
            let mut anc: Vec<Vec<usize>> = Vec::with_capacity(m);
            for idx in 0..m {
                mask[idx * total_kv] = 0.0;
                let par = trie_parent[idx];
                let mut chain = if par == 0 {
                    Vec::with_capacity(1)
                } else {
                    anc[par - 1].clone()
                };
                chain.push(idx);
                for &a in &chain {
                    mask[idx * total_kv + p_len + a] = 0.0;
                }
                anc.push(chain);
            }
            let pos: Vec<usize> = trie_depth.iter().map(|&dp| p_len + dp).collect();
            let trie_ple = self.ple.as_ref().map(|p| {
                Self::build_trie_ple_ngrams(&prefix_ids, &trie_toks, &trie_parent, p.max_order)
            });
            let h_trie = self.forward_hidden_with_ple(
                &trie_toks,
                &pos,
                Some(&mask),
                Some(&rev_bos.k),
                Some(&rev_bos.v),
                None,
                trie_ple.as_deref(),
                s,
            );
            all_states.extend_from_slice(&h_trie);
        }

        s.rev_bos_cache = rev_bos;
        let gathered = self.gather_logprobs(&all_states, &q_rows, &q_toks, s);
        let mut rev_out = Vec::with_capacity(candidates.len());
        let mut rev_ctx = Vec::with_capacity(candidates.len());
        for (a, b, c) in split_ranges {
            rev_out.push(gathered[a..b].iter().sum());
            rev_ctx.push(gathered[b..c].iter().sum());
        }
        (rev_out, rev_ctx)
    }
}

/// Resolved decode configuration for the bundled Stage-2 reranker.
#[derive(Debug, Clone, Copy)]
pub struct RerankerConfig {
    pub early_gate: f32,
    pub verify_gate: f32,
    pub max_fwd_nodes: usize,
    pub max_beam_cands: usize,
    pub max_verify: usize,
    pub cand_margin: f32,
    pub diff_win_left: usize,
    pub diff_win_right: usize,
    pub rev_win_left: usize,
    pub w_fwd: f32,
    pub w_rev: f32,
    pub w_rc: f32,
    pub w_tok: f32,
    pub base_clip: f32,
}

impl Default for RerankerConfig {
    fn default() -> Self {
        Self {
            early_gate: 2.8,
            verify_gate: 0.0,
            max_fwd_nodes: 96,
            max_beam_cands: 10,
            max_verify: 2,
            cand_margin: 0.0,
            diff_win_left: 24,
            diff_win_right: 8,
            rev_win_left: 0,
            w_fwd: 0.35,
            w_rev: 0.0,
            w_rc: 0.0,
            w_tok: 0.0,
            base_clip: 0.0,
        }
    }
}

impl RerankerConfig {
    pub fn from_defaults(d: &RerankerDefaults) -> Self {
        let def = Self::default();
        Self {
            early_gate: d.early_gate.unwrap_or(def.early_gate),
            verify_gate: d.verify_gate.unwrap_or(def.verify_gate),
            max_fwd_nodes: d.max_fwd_nodes.unwrap_or(def.max_fwd_nodes),
            max_beam_cands: d.max_beam_cands.unwrap_or(def.max_beam_cands).max(2),
            max_verify: def.max_verify,
            cand_margin: d.cand_margin.unwrap_or(def.cand_margin),
            diff_win_left: d.diff_win_left.unwrap_or(def.diff_win_left),
            diff_win_right: d.diff_win_right.unwrap_or(def.diff_win_right),
            rev_win_left: d.rev_win_left.unwrap_or(def.rev_win_left),
            w_fwd: d.w_fwd.unwrap_or(def.w_fwd),
            w_rev: d.w_rev.unwrap_or(def.w_rev),
            w_rc: d.w_rc.unwrap_or(def.w_rc),
            w_tok: d.w_tok.unwrap_or(def.w_tok),
            base_clip: d.base_clip.unwrap_or(def.base_clip),
        }
    }
}

/// Which tier the gated reranker exited at for a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RerankTier {
    Tier0EarlyExit,
    Tier1ForwardTrie,
    Tier2ReverseCtx,
}

/// Manifest-driven Stage-2 neural reranker wired into `EngineSession`.
pub struct NativeReranker {
    model: Arc<NativeRerankerModel>,
    vocab: Arc<RerankerVocab>,
    pub cfg: RerankerConfig,
    scratch: RerankerScratch,
}

impl NativeReranker {
    pub fn load(artifact: &Reranker) -> Result<Self> {
        let model = NativeRerankerModel::load(&artifact.native_path)?;
        let vocab = RerankerVocab::from_hex_tsv(&artifact.vocab_path)?;
        anyhow::ensure!(
            vocab.vocab_size <= model.cfg.vocab_size,
            "reranker vocab {} has {} tokens, exceeding model vocab {}",
            artifact.vocab_path.display(),
            vocab.vocab_size,
            model.cfg.vocab_size
        );
        let cfg = RerankerConfig::from_defaults(&artifact.decode_defaults);
        Ok(Self {
            model: Arc::new(model),
            vocab: Arc::new(vocab),
            cfg,
            scratch: RerankerScratch::default(),
        })
    }

    pub fn from_parts(model: NativeRerankerModel, vocab: RerankerVocab, cfg: RerankerConfig) -> Self {
        Self {
            model: Arc::new(model),
            vocab: Arc::new(vocab),
            cfg,
            scratch: RerankerScratch::default(),
        }
    }

    pub fn twin(&self) -> Self {
        Self {
            model: self.model.clone(),
            vocab: self.vocab.clone(),
            cfg: self.cfg,
            scratch: RerankerScratch::default(),
        }
    }

    /// Rescore beam candidates in-place while preserving each candidate's `reading_pos`
    /// and keeping non-beam / tail candidates in monotonic score order.
    pub fn rescore_candidates(
        &mut self,
        context: &str,
        candidates: &mut Vec<Candidate>,
    ) -> RerankTier {
        let mut beam_idx: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| c.source == CandidateSource::Beam)
            .map(|(i, _)| i)
            .collect();
        if beam_idx.len() < 2 {
            return RerankTier::Tier0EarlyExit;
        }
        let all_beam_idx = beam_idx.clone();
        let mut cap = beam_idx.len().min(self.cfg.max_beam_cands);
        if self.cfg.cand_margin > 0.0 && cap > 2 {
            let best_s = candidates[beam_idx[0]].score;
            let mut keep = 2usize;
            while keep < cap && (best_s - candidates[beam_idx[keep]].score) <= self.cfg.cand_margin
            {
                keep += 1;
            }
            cap = keep;
        }
        beam_idx.truncate(cap);

        let orig_scores: Vec<f32> = beam_idx.iter().map(|&i| candidates[i].score).collect();
        if self.cfg.early_gate > 0.0 && (orig_scores[0] - orig_scores[1]) >= self.cfg.early_gate {
            return RerankTier::Tier0EarlyExit;
        }

        let texts: Vec<String> = beam_idx.iter().map(|&i| candidates[i].text.clone()).collect();
        let refs_all: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        let n_all = texts.len();

        let max_base = orig_scores
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let base_rel: Vec<f32> = orig_scores
            .iter()
            .map(|&s| {
                let d = s - max_base;
                if self.cfg.base_clip > 0.0 {
                    d.max(-self.cfg.base_clip)
                } else {
                    d
                }
            })
            .collect();

        let mut order: Vec<usize> = (0..n_all).collect();
        order.sort_by(|&a, &b| base_rel[b].total_cmp(&base_rel[a]).then(a.cmp(&b)));

        let mut diff_win_opt: Option<(String, Vec<String>, bool)> = if self.cfg.diff_win_left > 0 {
            Some(NativeRerankerModel::extract_diff_window(
                context,
                &refs_all,
                self.cfg.diff_win_left,
                self.cfg.diff_win_right,
                2,
            ))
        } else {
            None
        };
        let mut pairwise_top2 = false;
        let mut scores: Vec<f32> = Vec::with_capacity(n_all);

        if let Some((ref w_left, ref w_cands, at_end)) = diff_win_opt {
            let w_refs: Vec<&str> = w_cands.iter().map(|s| s.as_str()).collect();
            if let Some((lps, ntoks)) = self.model.score_forward_diff_window_ex(
                &self.vocab,
                w_left,
                &w_refs,
                at_end,
                self.cfg.max_fwd_nodes,
                true,
                &mut self.scratch,
            ) {
                let nt0 = ntoks.iter().copied().min().unwrap_or(0);
                let f0 = lps.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for i in 0..n_all {
                    let tb = if self.cfg.w_tok != 0.0 {
                        self.cfg.w_tok * ((ntoks[i] - nt0) as f32)
                    } else {
                        0.0
                    };
                    scores.push(max_base + base_rel[i] + self.cfg.w_fwd * (lps[i] - f0) + tb);
                }
                order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            } else {
                let mut rescued = false;
                if self.cfg.diff_win_left > 12 || self.cfg.diff_win_right > 6 {
                    let s_l = self.cfg.diff_win_left.min(12);
                    let s_r = self.cfg.diff_win_right.min(6);
                    let (s_left, s_cands, s_end) =
                        NativeRerankerModel::extract_diff_window(context, &refs_all, s_l, s_r, 2);
                    let s_wrefs: Vec<&str> = s_cands.iter().map(|s| s.as_str()).collect();
                    if let Some((lps_s, ntoks_s)) = self.model.score_forward_diff_window_ex(
                        &self.vocab,
                        &s_left,
                        &s_wrefs,
                        s_end,
                        self.cfg.max_fwd_nodes,
                        true,
                        &mut self.scratch,
                    ) {
                        let nt0 = ntoks_s.iter().copied().min().unwrap_or(0);
                        let f0 = lps_s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        for i in 0..n_all {
                            let tb = if self.cfg.w_tok != 0.0 {
                                self.cfg.w_tok * ((ntoks_s[i] - nt0) as f32)
                            } else {
                                0.0
                            };
                            scores.push(
                                max_base + base_rel[i] + self.cfg.w_fwd * (lps_s[i] - f0) + tb,
                            );
                        }
                        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                        diff_win_opt = Some((s_left, s_cands, s_end));
                        rescued = true;
                    }
                }
                if !rescued && n_all >= 2 {
                    let (i0, i1) = (order[0], order[1]);
                    let pair_refs = [texts[i0].as_str(), texts[i1].as_str()];
                    let win_tries = [
                        (self.cfg.diff_win_left, self.cfg.diff_win_right),
                        (self.cfg.diff_win_left.min(12), self.cfg.diff_win_right.min(6)),
                        (self.cfg.diff_win_left.min(6), self.cfg.diff_win_right.min(4)),
                    ];
                    let mut prev_try = (usize::MAX, usize::MAX);
                    for (wl, wr) in win_tries {
                        if (wl, wr) == prev_try {
                            continue;
                        }
                        prev_try = (wl, wr);
                        let (p_left, p_cands, p_end) = NativeRerankerModel::extract_diff_window(
                            context, &pair_refs, wl, wr, 2,
                        );
                        let p_wrefs = [p_cands[0].as_str(), p_cands[1].as_str()];
                        if let Some((lps2, ntoks2)) = self.model.score_forward_diff_window_ex(
                            &self.vocab,
                            &p_left,
                            &p_wrefs,
                            p_end,
                            self.cfg.max_fwd_nodes,
                            true,
                            &mut self.scratch,
                        ) {
                            let nt0 = ntoks2[0].min(ntoks2[1]);
                            let f0 = lps2[0].max(lps2[1]);
                            scores.extend(base_rel.iter().map(|&v| max_base + v));
                            for (j, &idx) in [i0, i1].iter().enumerate() {
                                let tb = if self.cfg.w_tok != 0.0 {
                                    self.cfg.w_tok * ((ntoks2[j] - nt0) as f32)
                                } else {
                                    0.0
                                };
                                scores[idx] =
                                    max_base + base_rel[idx] + self.cfg.w_fwd * (lps2[j] - f0) + tb;
                            }
                            order[..2]
                                .sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                            let mut floor = scores[order[1]];
                            for &idx in &order[2..] {
                                if scores[idx] > floor {
                                    floor -= 1e-3;
                                    scores[idx] = floor;
                                } else {
                                    floor = scores[idx];
                                }
                            }
                            let mut full_wcands = vec![String::new(); n_all];
                            full_wcands[i0] = p_cands[0].clone();
                            full_wcands[i1] = p_cands[1].clone();
                            diff_win_opt = Some((p_left, full_wcands, p_end));
                            pairwise_top2 = true;
                            rescued = true;
                            break;
                        }
                    }
                }
                if !rescued {
                    return RerankTier::Tier0EarlyExit;
                }
            }
        } else {
            let lps = self.model.score_forward_prefix_trie(
                &self.vocab,
                context,
                &refs_all,
                &mut self.scratch,
            );
            let tb: Vec<f32> = if self.cfg.w_tok != 0.0 {
                let do_nfkc = self.model.cfg.normalize_nfkc;
                let mut tmp = Vec::new();
                refs_all
                    .iter()
                    .map(|c| {
                        tmp.clear();
                        if do_nfkc {
                            let cn: String = c.nfkc().collect();
                            self.vocab.encode_str(&cn, &mut tmp);
                        } else {
                            self.vocab.encode_str(c, &mut tmp);
                        }
                        self.cfg.w_tok * (tmp.len() as f32)
                    })
                    .collect()
            } else {
                vec![0.0; n_all]
            };
            let f0 = lps.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for i in 0..n_all {
                scores.push(max_base + base_rel[i] + self.cfg.w_fwd * (lps[i] - f0) + tb[i]);
            }
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        }

        let mut tier = RerankTier::Tier1ForwardTrie;
        let margin1 = if order.len() >= 2 {
            scores[order[0]] - scores[order[1]]
        } else {
            f32::INFINITY
        };

        if self.model.cfg.is_unified_bi()
            && (self.cfg.w_rev != 0.0 || self.cfg.w_rc != 0.0)
            && (self.cfg.verify_gate <= 0.0 || margin1 < self.cfg.verify_gate)
        {
            tier = RerankTier::Tier2ReverseCtx;
            let k2 = if pairwise_top2 {
                2
            } else {
                order.len().min(self.cfg.max_verify.max(2))
            };
            let ver_idx = &order[..k2];
            let (rev_ctx_str, ver_refs, rc_cap): (&str, Vec<&str>, usize) =
                if let Some((ref w_left, ref w_cands, _)) = diff_win_opt {
                    let rc_cap = if self.cfg.rev_win_left > 0 {
                        self.cfg.rev_win_left
                    } else {
                        self.cfg.diff_win_left
                    };
                    (
                        w_left.as_str(),
                        ver_idx.iter().map(|&i| w_cands[i].as_str()).collect(),
                        rc_cap,
                    )
                } else {
                    (
                        context,
                        ver_idx.iter().map(|&i| texts[i].as_str()).collect(),
                        self.cfg.rev_win_left,
                    )
                };
            let (ro_ex, rc_ex) = self.model.score_reverse_exact_with_ctx_cap_ex(
                &self.vocab,
                rev_ctx_str,
                &ver_refs,
                rc_cap,
                true,
                self.cfg.w_rev != 0.0,
                &mut self.scratch,
            );
            let ro0 = ro_ex.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let rc0 = rc_ex.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for ((&idx, &ro), &rc) in ver_idx.iter().zip(&ro_ex).zip(&rc_ex) {
                scores[idx] += self.cfg.w_rev * (ro - ro0) + self.cfg.w_rc * (rc - rc0);
            }
            order[..k2].sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            if k2 < order.len() {
                let mut floor = scores[order[k2 - 1]];
                for &idx in &order[k2..] {
                    if scores[idx] > floor {
                        floor -= 1e-3;
                        scores[idx] = floor;
                    } else {
                        floor = scores[idx];
                    }
                }
            }
        }

        // Write rescored beam candidates back in-place, preserving `reading_pos` and monotonic tail scores.
        let mut orig_map: Vec<Option<Candidate>> = beam_idx
            .iter()
            .map(|&i| Some(candidates[i].clone()))
            .collect();
        let mut rescored_beams: Vec<Candidate> = Vec::with_capacity(order.len());
        for &idx in &order {
            let mut c = orig_map[idx].take().expect("distinct order index");
            c.score = scores[idx];
            rescored_beams.push(c);
        }
        let mut tail_floor = rescored_beams.last().map_or(0.0, |c| c.score);
        let mut out: Vec<Candidate> = Vec::with_capacity(candidates.len());
        let beam_set: HashSet<usize> = beam_idx.iter().copied().collect();
        let tail_beam_set: HashSet<usize> = all_beam_idx[cap..].iter().copied().collect();
        let mut inserted_beams = false;
        for (i, mut c) in candidates.drain(..).enumerate() {
            if beam_set.contains(&i) {
                if !inserted_beams {
                    out.extend(rescored_beams.drain(..));
                    inserted_beams = true;
                }
            } else {
                if tail_beam_set.contains(&i) && c.score > tail_floor {
                    tail_floor -= 1e-3;
                    c.score = tail_floor;
                }
                out.push(c);
            }
        }
        *candidates = out;
        tier
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> String {
        s.as_bytes().iter().map(|b| format!("{b:02x}")).collect()
    }

    fn synthetic_vocab() -> RerankerVocab {
        let lines = [
            format!("0\t{}", hex("[PAD]")),
            format!("1\t{}", hex("[UNK]")),
            format!("2\t{}", hex("[SEP]")),
            format!("3\t{}", hex("[CLS]")),
            format!("4\t{}", hex("[BLANK]")),
            format!("5\t{}", hex("[MASK]")),
            format!("6\t{}\t-1.0", hex("東京")),
            format!("7\t{}\t-2.0", hex("東")),
            format!("8\t{}\t-2.0", hex("京")),
            format!("9\t{}\t-1.5", hex("に")),
            format!("10\t{}\t-1.2", hex("行く")),
            format!("11\t{}\t-1.8", hex("生く")),
            format!("12\t{}\t-2.5", hex("行")),
            format!("13\t{}\t-2.5", hex("く")),
            format!("14\t{}\t-2.5", hex("生")),
        ];
        RerankerVocab::parse_hex_tsv(&lines.join("\n")).unwrap()
    }

    fn make_synthetic_moe_model(vocab: usize) -> NativeRerankerModel {
        let d = 32usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let hd = d / heads;
        let kv_d = kv_heads * hd;
        let sh_ffn = 16usize;
        let exp_ffn = 16usize;
        let num_experts = 4usize;
        let g = 16usize;

        let emb_q: Vec<i8> = (0..vocab * d)
            .map(|i| ((i * 17 + 3) % 21) as i8 - 10)
            .collect();
        let emb_scales = vec![0.01f32; vocab];
        let emb_head = Packed::new(&emb_q, vocab, d, vocab % 16 == 0 && d % 4 == 0);

        let make_qg = |out: usize, inp: usize, bits: usize, seed: usize| -> Linear {
            let count = out * inp;
            let mask = (1u8 << bits) - 1;
            let mut packed = vec![0u8; (count * bits).div_ceil(8)];
            for i in 0..count {
                let code = (((i + seed) * 11 + 5) as u8) & mask;
                let p = i * bits;
                let (byte, shift) = (p / 8, p % 8);
                packed[byte] |= code << shift;
                if shift + bits > 8 {
                    packed[byte + 1] |= code >> (8 - shift);
                }
            }
            let nibs = nibbles_from_dense(&packed, bits, count).unwrap();
            let groups = inp / g;
            let scales = vec![0.01f32; out * groups];
            let zeros = vec![(mask as f32) * 0.5; out * groups];
            let gw = GroupWeights::in_place(&nibs, &scales, &zeros, out, inp, g).unwrap();
            Linear::Q4g { w: gw, out }
        };

        let mut experts_w13 = Vec::new();
        let mut experts_w2 = Vec::new();
        for e in 0..num_experts {
            experts_w13.push(make_qg(2 * exp_ffn, d, 3, 100 + e * 7));
            experts_w2.push(make_qg(d, exp_ffn, 3, 200 + e * 7));
        }
        let router: Vec<f32> = (0..num_experts * d)
            .map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.05)
            .collect();
        let blk = BlockW {
            ln1: vec![1.0; d],
            ln2: vec![1.0; d],
            q_norm: Some(vec![1.0; hd]),
            k_norm: Some(vec![1.0; hd]),
            wq: make_qg(d, d, 4, 1),
            wk: make_qg(kv_d, d, 4, 2),
            wv: make_qg(kv_d, d, 4, 3),
            wo: make_qg(d, d, 4, 4),
            w13: Some(make_qg(2 * sh_ffn, d, 3, 5)),
            w2: Some(make_qg(d, sh_ffn, 3, 6)),
            ffn_dim: sh_ffn,
            moe: Some(MoeLayerW {
                router,
                experts_w13,
                experts_w2,
                num_experts,
                top_k: 2,
                expert_ffn: exp_ffn,
            }),
        };

        let half = hd / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / hd as f32))
            .collect();
        let (rope_cos, rope_sin) = NativeRerankerModel::build_rope_tables(&inv_freq, 128);

        NativeRerankerModel {
            cfg: RerankerModelConfig {
                direction: "bi".into(),
                vocab_size: vocab,
                d_model: d,
                emb_dim: d,
                layers: 1,
                heads,
                kv_heads,
                ffn: sh_ffn,
                max_seq_len: 128,
                rope_theta: 10000.0,
                tie_embeddings: true,
                qk_norm: true,
                max_context_chars: 64,
                rev_max_context_chars: 32,
                use_sep: true,
                normalize_nfkc: false,
                verifier_head: false,
                rev_bos_id: REV_BOS_ID,
                quant_mode: "qg".into(),
                dense: true,
                bits: 4,
                scale_bits: 16,
                group_sizes: HashMap::new(),
                moe_num_experts: num_experts,
                moe_top_k: 2,
                moe_expert_ffn: exp_ffn,
                moe_shared_ffn: sh_ffn,
                moe_layers: vec![0],
                tensor_bits: HashMap::new(),
                ple: None,
            },
            isa: detect_isa(),
            emb_dim: d,
            emb_scales,
            emb_head,
            emb_in_proj: None,
            emb_out_proj: None,
            norm: vec![1.0; d],
            blocks: vec![blk],
            ple: None,
            inv_freq,
            rope_cos,
            rope_sin,
        }
    }

    #[test]
    fn a_tiled_head_matches_individual_queries_including_repeated_rows() {
        let model = make_synthetic_moe_model(64);
        let states: Vec<_> = (0..35 * model.cfg.d_model)
            .map(|i| (i * 29 % 79) as f32 - 37.0)
            .collect();
        let rows: Vec<_> = (0..80).map(|i| i * 13 % 35).collect();
        let toks: Vec<_> = (0..80).map(|i| i * 17 % 64).collect();
        let mut s = RerankerScratch::default();
        let batch = model.gather_logprobs(&states, &rows, &toks, &mut s);
        assert!(s.logits.len() <= 12 * 64);
        for i in 0..rows.len() {
            let single = model.gather_logprobs(&states, &[rows[i]], &[toks[i]], &mut s);
            assert_eq!(batch[i].to_bits(), single[0].to_bits());
        }
    }

    #[test]
    fn unigram_vocab_prefers_higher_scoring_multi_char_pieces() {
        let vocab = synthetic_vocab();
        assert!(vocab.is_subword);
        let mut ids = Vec::new();
        vocab.encode_str("東京に行く", &mut ids);
        assert_eq!(ids, vec![6, 9, 10]);
        let mut rev_ids = Vec::new();
        vocab.encode_rev_str("東京に行く", &mut rev_ids);
        assert_eq!(rev_ids, vec![10, 9, 6]);
    }

    #[test]
    fn diff_window_isolates_competing_span_with_pad_left() {
        let (left, cands, at_end) = NativeRerankerModel::extract_diff_window(
            "今日は",
            &["東京に行く予定です", "東京に生く予定です"],
            8,
            2,
            2,
        );
        // lcp="東京に" (len 3, split=1 -> "京に"), lcs="く予定です" (len 5, r_keep=2 -> "く予")
        assert_eq!(left, "今日は東");
        assert_eq!(cands, vec!["京に行く予", "京に生く予"]);
        assert!(!at_end);
    }

    #[test]
    fn cold_fused_and_warm_cached_moe_3bit_trie_match() {
        let vocab = synthetic_vocab();
        let model = make_synthetic_moe_model(16);
        let mut scratch = RerankerScratch::default();
        let cands = ["東京に行く", "東京に生く"];
        let cold = model.score_forward_prefix_trie(&vocab, "東京", &cands, &mut scratch);
        let warm = model.score_forward_prefix_trie(&vocab, "東京", &cands, &mut scratch);
        assert_eq!(cold.len(), 2);
        for (a, b) in cold.iter().zip(&warm) {
            assert!(a.is_finite() && b.is_finite());
            assert!((a - b).abs() < 1e-4, "cold={a} warm={b}");
        }
    }

    #[test]
    fn states_kept_give_the_bits_of_a_fresh_model() {
        let model = make_synthetic_moe_model(16);
        let mut s = RerankerScratch::default();
        let mut seed = 7u64;
        let mut pick = |n: u64| {
            seed = splitmix64_u64(seed);
            (seed % n) as usize
        };
        let mut most = 0;
        for _ in 0..400 {
            let mut prefix = vec![BOS_ID];
            prefix.extend((0..pick(4)).map(|_| 6 + pick(3)));
            prefix.push(SEP_ID);
            let cands: Vec<Vec<usize>> = (0..2 + pick(4))
                .map(|_| (0..1 + pick(6)).map(|_| 6 + pick(4)).collect())
                .collect();
            let skip = pick(2) == 1;
            let warm = model.score_trie_from_prefix_ex(&prefix, &cands, skip, &mut s);
            let mut fresh = RerankerScratch::default();
            let cold = model.score_trie_from_prefix_ex(&prefix, &cands, skip, &mut fresh);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&warm), bits(&cold), "{prefix:?} {cands:?}");
            most = most.max(s.kept.toks.len());
        }
        assert!(most > KEPT_STATES / 2 && most <= KEPT_STATES, "{most}");
    }

    #[test]
    fn rescore_preserves_reading_pos_and_honors_early_gate() {
        let vocab = synthetic_vocab();
        let model = make_synthetic_moe_model(16);
        let cfg = RerankerConfig {
            early_gate: 2.0,
            w_fwd: 0.5,
            w_rev: 0.2,
            w_rc: 0.2,
            verify_gate: 10.0,
            diff_win_left: 12,
            diff_win_right: 4,
            ..RerankerConfig::default()
        };
        let mut rr = NativeReranker::from_parts(model, vocab, cfg);

        // Large margin >= early_gate -> Tier0EarlyExit without touching scores
        let mut wide = vec![
            Candidate {
                text: "東京に行く".into(),
                score: -0.5,
                source: CandidateSource::Beam,
                reading_pos: vec![0, 1, 2, 3, 4],
            },
            Candidate {
                text: "東京に生く".into(),
                score: -4.0,
                source: CandidateSource::Beam,
                reading_pos: vec![0, 1, 2, 3, 4],
            },
        ];
        assert_eq!(rr.rescore_candidates("東京", &mut wide), RerankTier::Tier0EarlyExit);
        assert_eq!(wide[0].score, -0.5);

        // Close margin < early_gate -> runs forward + reverse ctx and preserves reading_pos
        let mut close = vec![
            Candidate {
                text: "東京に行く".into(),
                score: -1.0,
                source: CandidateSource::Beam,
                reading_pos: vec![0, 1, 2, 3, 4],
            },
            Candidate {
                text: "東京に生く".into(),
                score: -1.1,
                source: CandidateSource::Beam,
                reading_pos: vec![5, 6, 7, 8, 9],
            },
        ];
        let tier = rr.rescore_candidates("東京", &mut close);
        assert_eq!(tier, RerankTier::Tier2ReverseCtx);
        assert_eq!(close.len(), 2);
        assert!(close[0].score >= close[1].score);
        for c in &close {
            if c.text == "東京に行く" {
                assert_eq!(c.reading_pos, vec![0, 1, 2, 3, 4]);
            } else {
                assert_eq!(c.reading_pos, vec![5, 6, 7, 8, 9]);
            }
        }
    }
}
