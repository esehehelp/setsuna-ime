//! The encoder in Rust (the int8 manifest's `proposal.native`, the research export's native encoder): the int8head
//! graph's computation without ONNX Runtime, for one row of
//! ids (no padding), from a safetensors file of the graph's own weights.
//!
//! - The Linears are the graph's `neo_ime.LinearQ4G` and the experts its `neo_ime.TokenMoEQ4G`: the same kernels
//!   (`group_q`) on the same codes, scales and zero points. The LayerNorms are its `neo_ime.AddLayerNorm` (`norm_op`).
//! - The tables ONNX Runtime's dynamic quantization made 8-bit are dequantized as its DequantizeLinear does,
//!   (q - zero) * scale: the token embedding or the tied CTC head's rows, the position tables, the PLE table.
//! - The PLE rows are hashed as the graph hashes them (the research side's PLE hash, v2): u64 products
//!   xor-ed over the window ending at the frame, the slot's salt, SplitMix64, then modulo the slot's table. Positions
//!   before the row's start read PLE_BOS. The relative position biases are read by the frames' segments (after the
//!   first [SEP]: 1, else 0) and the bucket of their distance.
//! - Attention is com.microsoft.MultiHeadAttention's: softmax(q k^T / sqrt(head_dim) + bias) v. GELU is exact.
//! - The 8-bit products at the end are the graph's DynamicQuantizeLinear + MatMulInteger: the CTC head, or the AR
//!   layers' cross-attention keys and values. The activations become u8 codes over the whole tensor (one scale and
//!   zero point, round half to even), then integer sums, times the two scales.
//!
//! Outputs: "ctc", the NAT decoder's frames through the CTC head, as logits (T, V); "ar_cross", the AR layers'
//! cross-attention keys and values, each (layers, 1, heads, T, head_dim) as the encoder graph gives them.

// the x86 kernels and what only they read are unused elsewhere
#![cfg_attr(
    not(target_arch = "x86_64"),
    allow(dead_code, unused_imports, unused_mut, unused_variables)
)]

use std::path::Path;
use std::sync::{Mutex, PoisonError};

use anyhow::{Context, Result};

use crate::group_q::{
    group_moe_g, nibbles_from_dense, GroupMoe, GroupMoeScratch, GroupScratch, GroupWeights,
};
use crate::moe_op::{
    detect_isa, gelu_slice, gemm_u8i8_f32, gemm_u8i8_reduce_cols_into, merge_partial_reduce_slices,
    Epilogue, FrameReduction, Isa, MoeWeights, Packed, PartialFrameReduce,
};
use crate::norm_op::add_layer_norm_here;
use crate::pipeline::ar_native::{lane_sum, parse_safetensors, row_max, Weight, Weights};
use crate::pipeline::lse::exp;

/// The file's `__metadata__.format`.
pub const ENCODER_FORMAT: &str = "neo-ime-encoder-v1";

/// The id a PLE window reads before the row's start (the research side's PLE_BOS).
const PLE_BOS: u64 = 0xFFFF_FFFE;

/// The encoder's shapes and constants (the file's `__metadata__.config`).
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncoderConfig {
    pub hidden: usize,
    pub heads: usize,
    pub layers: usize,
    pub vocab: usize,
    /// rows of the position tables and of the relative buckets' map: the longest input
    pub max_positions: usize,
    pub norm_eps: f32,
    pub sep_id: u32,
    /// "tied": the input rows are the CTC head's (`head.*`); "own": the file's `embedding.*`
    pub embedding: String,
    /// the position table's rows added to the input rows (`positions.*`), counted from the row's start
    pub absolute_positions: bool,
    /// the relative position biases' buckets (`relative.*`), or none
    #[serde(default)]
    pub relative_buckets: Option<usize>,
    #[serde(default)]
    pub ple: Option<PleConfig>,
    #[serde(default)]
    pub moe: Option<MoeConfig>,
    /// "ctc" (`decoder` and `head.*`) or "ar_cross" (`ar` and `ar.*`)
    pub output: String,
    #[serde(default)]
    pub decoder: Option<DecoderConfig>,
    #[serde(default)]
    pub ar: Option<ArCrossConfig>,
    /// The Linears and the routed experts as ONNX Runtime's dynamic quantization left them (an int8 graph without
    /// LinearQ4G, as a reading corrector trained without QAT): `<name>.q` (out, in) int8 with `.scale` (1) and
    /// `.zero` (1) 0, a row an output; the experts' `w1` (E, f, d) / `w2` (E, d, f) int8 with a scale per row `s1`
    /// (E, f) / `s2` (E, d), as `neo_ime.TokenMoE`'s inputs. Unset: LinearQ4G and TokenMoEQ4G.
    #[serde(default)]
    pub int8_linears: bool,
    /// The CTC head's rows (`head.q` (head_rows, hidden)): the manifest's `proposal.logit_ids` in their order, the
    /// logits that wide (a reading corrector's head cut to the tokens of readings, as the research export cuts it).
    /// Unset: the whole vocabulary. Below it the embedding is "own" (the cut head cannot be the input rows).
    #[serde(default)]
    pub head_rows: Option<usize>,
    /// Dense bit-packed Linear codes (1..=4 bits, LSB-first stream in LinearQ4G block order); unset: legacy nibbles.
    #[serde(default)]
    pub linear_bits: Option<usize>,
    /// CTC output frames: None or `"all"` (every frame), or `"reading"` (from the first `[SEP]` on; earlier frames
    /// fixed to blank, skipping head quantization and GEMM on them).
    #[serde(default)]
    pub ctc_frames: Option<String>,
}

/// Low-bit PLE table encoding: per-row packed codes, per-row scale, per-slot codebook.
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PleLowBitConfig {
    /// Bits per component (1..=4).
    pub bits: usize,
    /// Bits per row scale: 8 (log2 at 1/8 steps, stored as u8 = idx + 192) or 16 (little-endian bfloat16 bytes).
    pub scale_bits: usize,
}

/// The per-layer PLE: the hash of every slot (an n-gram order and a head), the table, and per layer a gate and a
/// projection (`ple.gate.<i>`, `ple.proj.<i>`).
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PleConfig {
    /// the table's width
    pub dim: usize,
    /// the v2 finish (salt and SplitMix64) before the modulo
    pub finalize: bool,
    /// each slot's n-gram order
    pub orders: Vec<usize>,
    /// each slot's table rows and their first row in the table
    pub table_sizes: Vec<u64>,
    pub row_offsets: Vec<u64>,
    /// each slot's multipliers over the window (the longest order wide, the frame last; a slot of a shorter order
    /// reads the window's tail)
    pub multipliers: Vec<Vec<u64>>,
    pub salts: Vec<u64>,
    /// the table's rows
    pub rows: usize,
    /// None or `"all"` (whole input), or `"reading"` (positions strictly after the first `[SEP]`).
    #[serde(default)]
    pub scope: Option<String>,
    /// Low-bit stored PLE table (`ple.table.codes`, `ple.table.scales`, `ple.table.codebooks`); unset: 8-bit table.
    #[serde(default)]
    pub lowbit: Option<PleLowBitConfig>,
    /// How slot rows combine: None or `"sum"` (`dim` wide), or `"concat_orders"` (slots / heads x `dim` wide).
    #[serde(default)]
    pub readout: Option<String>,
    /// Slots summed per order under `"concat_orders"`; unset otherwise.
    #[serde(default)]
    pub heads: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoeConfig {
    /// the encoder layers with routed experts (`layers.<i>.moe.*`)
    pub layers: Vec<usize>,
    pub experts: usize,
    pub top_k: usize,
    /// Dense bit-packed expert codes (1..=4 bits); unset: legacy nibbles `(E, groups, out, g / 2)`.
    #[serde(default)]
    pub bits: Option<usize>,
}

/// The NAT decoder on the encoder's frames (pre-norm; `decoder.*`).
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecoderConfig {
    pub layers: usize,
    pub heads: usize,
    pub absolute_positions: bool,
    /// the self- and cross-attention's relative position biases (`decoder.relative.*`)
    pub relative: bool,
}

/// The AR decoder's cross-attention keys and values (`ar.layers.<l>.{k,v}.*`).
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArCrossConfig {
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
}

/// Raw 8-bit storage for [`Table8`]: keeps the PLE table at 1 byte per value (half the cache footprint).
enum Table8Data {
    U8(Vec<u8>),
    I8(Vec<i8>),
}

/// An 8-bit table as ONNX Runtime's DequantizeLinear reads it: row r is (q[r] - zero) * scale.
struct Table8 {
    q: Table8Data,
    zero: i32,
    scale: f32,
    cols: usize,
}

impl Table8 {
    fn load(w: &Weights, name: &str, rows: usize, cols: usize) -> Result<Self> {
        let scale = w.f32(&format!("{name}.scale"), &[1])?[0];
        let (q, zero): (Table8Data, i32) = match (
            w.0.get(&format!("{name}.q")),
            w.0.get(&format!("{name}.zero")),
        ) {
            (Some(Weight::U8(q, s)), Some(Weight::U8(z, zs)))
                if s[..] == [rows, cols] && zs[..] == [1] =>
            {
                (Table8Data::U8(q.to_vec()), z[0] as i32)
            }
            (Some(Weight::I8(q, s)), Some(Weight::I8(z, zs)))
                if s[..] == [rows, cols] && zs[..] == [1] =>
            {
                (Table8Data::I8(q.to_vec()), z[0] as i32)
            }
            _ => anyhow::bail!(
                "{name}: q ({rows}, {cols}) and zero (1), both uint8 or both int8, expected"
            ),
        };
        Ok(Table8 {
            q,
            zero,
            scale,
            cols,
        })
    }

    /// out = row r.
    fn row(&self, r: usize, out: &mut [f32]) {
        let start = r * self.cols;
        let end = start + self.cols;
        match &self.q {
            Table8Data::U8(q) => {
                for (o, &v) in out.iter_mut().zip(&q[start..end]) {
                    *o = (v as i32 - self.zero) as f32 * self.scale;
                }
            }
            Table8Data::I8(q) => {
                for (o, &v) in out.iter_mut().zip(&q[start..end]) {
                    *o = (v as i32 - self.zero) as f32 * self.scale;
                }
            }
        }
    }

    /// out += row r.
    fn add_row(&self, r: usize, out: &mut [f32]) {
        let start = r * self.cols;
        let end = start + self.cols;
        match &self.q {
            Table8Data::U8(q) => {
                for (o, &v) in out.iter_mut().zip(&q[start..end]) {
                    *o += (v as i32 - self.zero) as f32 * self.scale;
                }
            }
            Table8Data::I8(q) => {
                for (o, &v) in out.iter_mut().zip(&q[start..end]) {
                    *o += (v as i32 - self.zero) as f32 * self.scale;
                }
            }
        }
    }

    /// out = sum_{r in rows} row(r), optimized for 16-wide PLE lookups (accumulates in i32, scales once).
    fn sum_rows(&self, rows: &[usize], out: &mut [f32]) {
        if rows.is_empty() {
            out.fill(0.0);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.cols == 16 && crate::pipeline::lse::avx512f() {
            // SAFETY: CPU has AVX-512F and cols == 16 == out.len().
            unsafe {
                self.sum_rows_16_avx512(rows, out);
            }
            return;
        }
        self.row(rows[0], out);
        for &r in &rows[1..] {
            self.add_row(r, out);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn sum_rows_16_avx512(&self, rows: &[usize], out: &mut [f32]) {
        use std::arch::x86_64::*;
        assert!(out.len() >= 16);
        let vz = _mm512_set1_epi32(self.zero);
        let vscale = _mm512_set1_ps(self.scale);
        let mut acc = _mm512_setzero_ps();
        match &self.q {
            Table8Data::U8(q) => {
                let base = q.as_ptr();
                for &r in rows {
                    assert!((r + 1) * 16 <= q.len());
                    let v = _mm_loadu_si128(base.add(r * 16) as *const __m128i);
                    let d = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(v), vz));
                    acc = _mm512_add_ps(acc, _mm512_mul_ps(d, vscale));
                }
            }
            Table8Data::I8(q) => {
                let base = q.as_ptr();
                for &r in rows {
                    assert!((r + 1) * 16 <= q.len());
                    let v = _mm_loadu_si128(base.add(r * 16) as *const __m128i);
                    let d = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepi8_epi32(v), vz));
                    acc = _mm512_add_ps(acc, _mm512_mul_ps(d, vscale));
                }
            }
        }
        _mm512_storeu_ps(out.as_mut_ptr(), acc);
    }
}

/// A `neo_ime.LinearQ4G` (`<name>.w` (K / g, N, g / 2) codes, `<name>.scales` / `<name>.zeros` (N, K / g)) and the
/// Add of its bias after it (`<name>.bias`, when the graph has one).
struct Q4g {
    w: GroupWeights,
    bias: Option<Vec<f32>>,
    n: usize,
    k: usize,
}

impl Q4g {
    fn load(
        w: &Weights,
        name: &str,
        bias: bool,
        dense_bits: Option<usize>,
        k_expected: Option<usize>,
    ) -> Result<Self> {
        let (raw, shape) = w.u8_any(&format!("{name}.w"))?;
        let unpacked;
        let (codes, n, groups, g): (&[u8], usize, usize, usize) = match shape {
            [groups, n, half_g] => {
                let (groups, n, g) = (*groups, *n, *half_g * 2);
                if let Some(ke) = k_expected {
                    anyhow::ensure!(
                        groups * g == ke,
                        "{name}.w has K {}, expected {ke}",
                        groups * g
                    );
                }
                (raw, n, groups, g)
            }
            [_packed_len] => {
                let bits = dense_bits.with_context(|| {
                    format!("{name}.w is 1-D dense without config linear_bits")
                })?;
                let k = k_expected
                    .with_context(|| format!("{name}.w is 1-D dense without known K"))?;
                let (_, sshape) = w.f32_any(&format!("{name}.scales"))?;
                anyhow::ensure!(
                    sshape.len() == 2,
                    "{name}.scales is {sshape:?}, expected (N, K / g)"
                );
                let (n, groups) = (sshape[0], sshape[1]);
                anyhow::ensure!(
                    groups > 0 && k % groups == 0,
                    "{name}: K {k} not divisible by {groups} groups"
                );
                let g = k / groups;
                unpacked = nibbles_from_dense(raw, bits, n * k)
                    .map_err(|m| anyhow::anyhow!("{name}.w: {m}"))?;
                (&unpacked, n, groups, g)
            }
            _ => anyhow::bail!("{name}.w is {shape:?}, expected (K / g, N, g / 2) or 1-D dense"),
        };
        let scales = w.f32(&format!("{name}.scales"), &[n, groups])?;
        let zeros = w.zeros_f32(&format!("{name}.zeros"), &[n, groups])?;
        // the weights keep their own copy of the codes
        let gw = GroupWeights::in_place(codes, scales, &zeros, n, groups * g, g)
            .map_err(|m| anyhow::anyhow!("{name}: {m}"))?;
        let bias = if bias {
            Some(w.f32(&format!("{name}.bias"), &[n])?.to_vec())
        } else {
            None
        };
        Ok(Q4g {
            w: gw,
            bias,
            n,
            k: groups * g,
        })
    }

    /// y (rows, N) of x (rows, K), the bias added (by the kernel).
    fn forward(&self, x: &[f32], y: &mut Vec<f32>, s: &mut GroupScratch) {
        let rows = x.len() / self.k;
        y.resize(rows * self.n, 0.0);
        self.w.forward_bias(x, y, self.bias.as_deref(), s);
    }

    /// y (rows, N) slice of x (rows, K), the bias added (no Vec resize).
    #[inline(always)]
    fn forward_slice(&self, x: &[f32], y: &mut [f32], s: &mut GroupScratch) {
        self.w.forward_bias(x, y, self.bias.as_deref(), s);
    }

    /// y (rows, N) slice of pre-quantized (q, a, xs), the bias added.
    #[inline(always)]
    fn forward_quantized(
        &self,
        q: &[u8],
        a: &[f32],
        xs: &[(f32, i32)],
        rows: usize,
        y: &mut [f32],
    ) {
        assert!(y.len() >= rows * self.n);
        // SAFETY: `y` exclusively owns `rows * self.n` outputs.
        unsafe {
            self.w.codes_with_cols_ptr(
                q,
                a,
                xs,
                rows,
                y.as_mut_ptr(),
                self.n,
                self.bias.as_deref(),
                0,
                self.w.blocks(),
            );
        }
    }

    /// Apply GELU in-place to `h` (rows, K), quantize, and run this Linear into `y` (rows, N).
    #[inline(always)]
    fn forward_after_gelu(&self, h: &mut [f32], y: &mut [f32], s: &mut GroupScratch) {
        self.w
            .forward_after_gelu_bias(h, y, self.bias.as_deref(), s);
    }
}

/// A LayerNorm's weight and bias.
struct Norm {
    g: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn load(w: &Weights, name: &str, d: usize) -> Result<Self> {
        Ok(Norm {
            g: w.f32(&format!("{name}.weight"), &[d])?.to_vec(),
            b: w.f32(&format!("{name}.bias"), &[d])?.to_vec(),
        })
    }
}

/// An int8 matrix with one scale (ONNX Runtime's dynamically quantized MatMul's weight), its rows the outputs, and
/// the Add of a bias after it or none.
struct Lin8 {
    w: Packed,
    scale: f32,
    bias: Option<Vec<f32>>,
    out: usize,
    inp: usize,
}

impl Lin8 {
    /// `load` of whatever shape `name`.q has.
    fn load_any(isa: Isa, w: &Weights, name: &str, bias: bool) -> Result<Self> {
        let (_, shape) = w.i8_any(&format!("{name}.q"))?;
        anyhow::ensure!(
            shape.len() == 2,
            "{name}.q is {shape:?}, expected (out, in)"
        );
        Self::load(isa, w, name, shape[0], shape[1], bias)
    }

    /// `name`.q (out, inp) int8, `.scale` (1), `.zero` (1) int8 and 0, `.bias` (out) when `bias`.
    fn load(isa: Isa, w: &Weights, name: &str, out: usize, inp: usize, bias: bool) -> Result<Self> {
        anyhow::ensure!(
            out > 0 && inp > 0,
            "{name}: {out} x {inp}, a matrix of no width"
        );
        let q = w.i8(&format!("{name}.q"), &[out, inp])?;
        let zero = w.i8(&format!("{name}.zero"), &[1])?[0];
        anyhow::ensure!(
            zero == 0,
            "{name}: zero point {zero}, the engine takes symmetric int8 weights (0)"
        );
        Ok(Lin8 {
            w: Packed::padded(q, out, inp, isa),
            scale: w.f32(&format!("{name}.scale"), &[1])?[0],
            bias: if bias {
                Some(w.f32(&format!("{name}.bias"), &[out])?.to_vec())
            } else {
                None
            },
            out,
            inp,
        })
    }

    /// y (rows, out) of the activations' codes `q` (rows, inp) with their one scale and zero point: the graph's
    /// MatMulInteger, its Cast and its Mul by the two scales' product, then the bias.
    fn forward(
        &self,
        isa: Isa,
        q: &[u8],
        rows: usize,
        (sx, zx): (f32, i32),
        acc: &mut Vec<i32>,
        y: &mut Vec<f32>,
    ) {
        y.resize(rows * self.out, 0.0);
        // (acc - zx cs) * (sx scale), then the bias: in the GEMM's registers with AVX-512 VNNI (`gemm_u8i8_f32`)
        let e = Epilogue {
            xs: &[(sx, zx)],
            col: None,
            scale: self.scale,
            bias: self.bias.as_deref(),
            out: self.out,
        };
        gemm_u8i8_f32(isa, q, rows, &self.w, &e, acc, y);
    }

    /// Fused head GEMM + online LSE + top-k over all column blocks, reusing scratch buffers.
    #[allow(clippy::too_many_arguments)]
    fn forward_reduce(
        &self,
        isa: Isa,
        q: &[u8],
        rows: usize,
        (sx, zx): (f32, i32),
        blacklist: &[u32],
        blank_id: u32,
        top_k: usize,
        greedy_only: bool,
        partial: &mut Vec<PartialFrameReduce>,
        masks: &mut Vec<u16>,
    ) -> Option<Vec<FrameReduction>> {
        let e = Epilogue {
            xs: &[(sx, zx)],
            col: None,
            scale: self.scale,
            bias: self.bias.as_deref(),
            out: self.out,
        };
        gemm_u8i8_reduce_cols_into(
            isa,
            q,
            rows,
            &self.w,
            &e,
            0,
            self.w.blocks(),
            blacklist,
            blank_id,
            top_k,
            greedy_only,
            None,
            partial,
            masks,
        );
        let slices = [partial.as_slice()];
        merge_partial_reduce_slices(&slices, blacklist, blank_id, top_k, greedy_only)
    }
}

/// ONNX Runtime's DynamicQuantizeLinear: u8 codes of the whole of `x` with one scale and zero point, the range
/// widened to hold 0, (max - min) / 255, the zero point and the codes rounded half to even.
fn quantize_tensor(x: &[f32], q: &mut Vec<u8>) -> (f32, i32) {
    #[cfg(target_arch = "x86_64")]
    if crate::pipeline::lse::avx512f() {
        // SAFETY: CPU has AVX-512F.
        return unsafe { quantize_tensor_avx512(x, q) };
    }
    quantize_tensor_scalar(x, q)
}

fn quantize_tensor_scalar(x: &[f32], q: &mut Vec<u8>) -> (f32, i32) {
    let (mut lo, mut hi) = (0.0f32, 0.0f32);
    for &v in x {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let scale = if hi == lo { 1.0 } else { (hi - lo) / 255.0 };
    let zp = (0.0 - lo / scale).clamp(0.0, 255.0).round_ties_even();
    let (lo_c, hi_c) = (0.0 - zp, 255.0 - zp);
    q.clear();
    q.extend(
        x.iter()
            .map(|&v| ((v / scale).clamp(lo_c, hi_c).round_ties_even() + zp) as u8),
    );
    (scale, zp as i32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn quantize_tensor_avx512(x: &[f32], q: &mut Vec<u8>) -> (f32, i32) {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let mut vlo = _mm512_setzero_ps();
    let mut vhi = _mm512_setzero_ps();
    let whole = n - n % 16;
    for i in (0..whole).step_by(16) {
        let v = _mm512_loadu_ps(xp.add(i));
        // Second operand returned on NaN, matching f32::min/max skipping NaN.
        vlo = _mm512_min_ps(v, vlo);
        vhi = _mm512_max_ps(v, vhi);
    }
    let mut lo = _mm512_reduce_min_ps(vlo);
    let mut hi = _mm512_reduce_max_ps(vhi);
    for &v in &x[whole..] {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let scale = if hi == lo { 1.0 } else { (hi - lo) / 255.0 };
    let zp = (0.0 - lo / scale).clamp(0.0, 255.0).round_ties_even();
    let (lo_c, hi_c) = (0.0 - zp, 255.0 - zp);
    q.resize(n, 0);
    let qp = q.as_mut_ptr();
    let v_scale = _mm512_set1_ps(scale);
    let v_loc = _mm512_set1_ps(lo_c);
    let v_hic = _mm512_set1_ps(hi_c);
    let v_zp = _mm512_set1_ps(zp);
    for i in (0..whole).step_by(16) {
        let v = _mm512_loadu_ps(xp.add(i));
        let mut s = _mm512_div_ps(v, v_scale);
        s = _mm512_max_ps(s, v_loc);
        s = _mm512_min_ps(s, v_hic);
        s = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(s);
        let shifted = _mm512_add_ps(s, v_zp);
        let ints = _mm512_cvttps_epi32(shifted);
        let bytes = _mm512_cvtusepi32_epi8(ints);
        _mm_storeu_si128(qp.add(i) as *mut __m128i, bytes);
    }
    for i in whole..n {
        q[i] = ((x[i] / scale).clamp(lo_c, hi_c).round_ties_even() + zp) as u8;
    }
    (scale, zp as i32)
}

/// A Linear of the encoder or the decoder: the graph's `neo_ime.LinearQ4G`, or (config `int8_linears`) ONNX Runtime's
/// dynamically quantized MatMul, its input quantized as the graph's DynamicQuantizeLinear does (`quantize_tensor`)
/// and the product as its MatMulInteger, Cast and Mul, then the bias's Add (`Lin8`).
enum Linear {
    Q4g(Q4g),
    Int8(Lin8),
}

impl Linear {
    fn load(
        isa: Isa,
        int8: bool,
        dense_bits: Option<usize>,
        k_expected: Option<usize>,
        w: &Weights,
        name: &str,
        bias: bool,
    ) -> Result<Self> {
        Ok(if int8 {
            Linear::Int8(Lin8::load_any(isa, w, name, bias)?)
        } else {
            Linear::Q4g(Q4g::load(w, name, bias, dense_bits, k_expected)?)
        })
    }

    /// The outputs.
    fn n(&self) -> usize {
        match self {
            Linear::Q4g(l) => l.n,
            Linear::Int8(l) => l.out,
        }
    }

    /// The inputs.
    fn k(&self) -> usize {
        match self {
            Linear::Q4g(l) => l.k,
            Linear::Int8(l) => l.inp,
        }
    }

    /// y (rows, N) of x (rows, K), the bias added.
    fn forward(&self, isa: Isa, x: &[f32], y: &mut Vec<f32>, s: &mut LinScratch) {
        match self {
            Linear::Q4g(l) => l.forward(x, y, &mut s.group),
            Linear::Int8(l) => {
                let sx = quantize_tensor(x, &mut s.q8);
                l.forward(isa, &s.q8, x.len() / l.inp, sx, &mut s.acc, y);
            }
        }
    }
}

/// A Linear's buffers.
#[derive(Default)]
struct LinScratch {
    group: GroupScratch,
    q8: Vec<u8>,
    acc: Vec<i32>,
}

/// A layer's routed experts: the graph's `neo_ime.TokenMoEQ4G`, or (config `int8_linears`) its
/// `neo_ime.TokenMoEBlocked` / `TokenMoE`, the int8 experts of `moe_op` on the same weights.
enum Moe {
    Q4g(GroupMoe),
    Int8(MoeWeights),
}

impl Moe {
    /// y (rows, d) of x (rows, d).
    fn forward(
        &self,
        x: &[f32],
        y: &mut [f32],
        g: &mut GroupMoeScratch,
        e: &mut crate::moe_op::Scratch,
    ) {
        match self {
            Moe::Q4g(m) => m.forward(x, y, g),
            Moe::Int8(m) => m.forward(x, y, e),
        }
    }
}

/// The relative position biases of an attention stack: the table (SEGMENTS^2 x buckets, heads) with its heads (the
/// stack's attentions' heads side by side), the bucket of every frame pair (max_positions^2).
struct Relative {
    table: Vec<f32>,
    table_heads: usize,
    buckets: usize,
    bucket: Vec<u8>,
    positions: usize,
}

impl Relative {
    fn load(
        w: &Weights,
        name: &str,
        buckets: usize,
        heads: usize,
        positions: usize,
    ) -> Result<Self> {
        let (bucket, shape) = w.u8_any(&format!("{name}.bucket"))?;
        anyhow::ensure!(
            shape[..] == [positions, positions],
            "{name}.bucket is {shape:?}, expected ({positions}, {positions})"
        );
        anyhow::ensure!(
            bucket.iter().all(|&b| (b as usize) < buckets),
            "{name}.bucket: a bucket past {buckets}"
        );
        Ok(Relative {
            table: w
                .f32(&format!("{name}.table"), &[4 * buckets, heads])?
                .to_vec(),
            table_heads: heads,
            buckets,
            bucket: bucket.to_vec(),
            positions,
        })
    }

    /// The bias (heads, T, T) of the table's heads `first..first + heads` for frames of segments `seg`.
    fn bias(&self, seg: &[usize], first: usize, heads: usize, out: &mut Vec<f32>) {
        let t = seg.len();
        out.resize(heads * t * t, 0.0);
        for q in 0..t {
            for k in 0..t {
                let row = (seg[q] * 2 + seg[k]) * self.buckets
                    + self.bucket[q * self.positions + k] as usize;
                let src = &self.table
                    [row * self.table_heads + first..row * self.table_heads + first + heads];
                for (h, &v) in src.iter().enumerate() {
                    out[(h * t + q) * t + k] = v;
                }
            }
        }
    }
}

/// SplitMix64's output for state `x` (as the research side hashes).
fn splitmix64(x: u64) -> u64 {
    let mut x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Per-row scales for a low-bit PLE table.
enum LowBitScales {
    /// 8-bit log2 scale at 1/8 steps in [-24, 7.875]: byte b encodes exp2((b - 192) * 0.125).
    Log8 { bytes: Vec<u8>, lut: Box<[f32; 256]> },
    /// 16-bit bfloat16 scale stored as little-endian u16.
    Bf16(Vec<u16>),
}

/// Low-bit PLE table (`ple.table.codes`, `ple.table.scales`, `ple.table.codebooks`): decoded on the fly per lookup.
struct LowBitPleTable {
    codes: Vec<u8>,
    scales: LowBitScales,
    codebooks: Vec<f32>,
    bits: usize,
    levels: usize,
    dim: usize,
    row_bytes: usize,
}

impl LowBitPleTable {
    fn load(
        w: &Weights,
        rows: usize,
        dim: usize,
        slots: usize,
        lc: &PleLowBitConfig,
    ) -> Result<Self> {
        anyhow::ensure!(
            (1..=4).contains(&lc.bits),
            "ple.lowbit.bits {} not in 1..=4",
            lc.bits
        );
        anyhow::ensure!(
            matches!(lc.scale_bits, 8 | 16),
            "ple.lowbit.scale_bits {} not 8 or 16",
            lc.scale_bits
        );
        let levels = 1usize << lc.bits;
        let row_bytes = (dim * lc.bits).div_ceil(8);
        let codes = w.u8("ple.table.codes", &[rows, row_bytes])?.to_vec();
        let codebooks = w.f32("ple.table.codebooks", &[slots, levels])?.to_vec();
        let scales = if lc.scale_bits == 8 {
            let bytes = w.u8("ple.table.scales", &[rows])?.to_vec();
            let mut lut = Box::new([0.0f32; 256]);
            for (b, slot) in lut.iter_mut().enumerate() {
                *slot = 2.0f32.powf((b as i32 - 192) as f32 * 0.125);
            }
            LowBitScales::Log8 { bytes, lut }
        } else {
            let raw = w.u8("ple.table.scales", &[rows, 2])?;
            let vals = raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            LowBitScales::Bf16(vals)
        };
        Ok(LowBitPleTable {
            codes,
            scales,
            codebooks,
            bits: lc.bits,
            levels,
            dim,
            row_bytes,
        })
    }

    #[inline(always)]
    fn row_scale(&self, r: usize) -> f32 {
        match &self.scales {
            LowBitScales::Log8 { bytes, lut } => lut[bytes[r] as usize],
            LowBitScales::Bf16(raw) => f32::from_bits((raw[r] as u32) << 16),
        }
    }

    fn row(&self, slot: usize, r: usize, out: &mut [f32]) {
        let cb = &self.codebooks[slot * self.levels..(slot + 1) * self.levels];
        let s = self.row_scale(r);
        let bytes = &self.codes[r * self.row_bytes..(r + 1) * self.row_bytes];
        if self.bits == 4 && self.dim % 2 == 0 {
            for (k, &b) in bytes.iter().enumerate() {
                out[2 * k] = cb[(b & 0x0f) as usize] * s;
                out[2 * k + 1] = cb[(b >> 4) as usize] * s;
            }
            return;
        }
        let mask = (self.levels - 1) as u32;
        for (d, o) in out.iter_mut().enumerate().take(self.dim) {
            let bit = d * self.bits;
            let (byte, shift) = (bit / 8, bit % 8);
            let mut v = (bytes[byte] as u32) >> shift;
            if shift + self.bits > 8 {
                v |= (bytes[byte + 1] as u32) << (8 - shift);
            }
            *o = cb[(v & mask) as usize] * s;
        }
    }

    fn add_row(&self, slot: usize, r: usize, out: &mut [f32]) {
        let cb = &self.codebooks[slot * self.levels..(slot + 1) * self.levels];
        let s = self.row_scale(r);
        let bytes = &self.codes[r * self.row_bytes..(r + 1) * self.row_bytes];
        if self.bits == 4 && self.dim % 2 == 0 {
            for (k, &b) in bytes.iter().enumerate() {
                out[2 * k] += cb[(b & 0x0f) as usize] * s;
                out[2 * k + 1] += cb[(b >> 4) as usize] * s;
            }
            return;
        }
        let mask = (self.levels - 1) as u32;
        for (d, o) in out.iter_mut().enumerate().take(self.dim) {
            let bit = d * self.bits;
            let (byte, shift) = (bit / 8, bit % 8);
            let mut v = (bytes[byte] as u32) >> shift;
            if shift + self.bits > 8 {
                v |= (bytes[byte + 1] as u32) << (8 - shift);
            }
            *o += cb[(v & mask) as usize] * s;
        }
    }
}

enum PleTable {
    Table8(Table8),
    LowBit(LowBitPleTable),
}

impl PleTable {
    fn row(&self, slot: usize, r: usize, out: &mut [f32]) {
        match self {
            PleTable::Table8(t) => t.row(r, out),
            PleTable::LowBit(t) => t.row(slot, r, out),
        }
    }

    fn add_row(&self, slot: usize, r: usize, out: &mut [f32]) {
        match self {
            PleTable::Table8(t) => t.add_row(r, out),
            PleTable::LowBit(t) => t.add_row(slot, r, out),
        }
    }
}

struct Ple {
    c: PleConfig,
    max_order: usize,
    reading_only: bool,
    group: usize,
    width: usize,
    table: PleTable,
    gates: Vec<Linear>,
    projs: Vec<Linear>,
}

impl Ple {
    /// The table rows of every frame and slot (T, slots).
    fn rows(&self, ids: &[u64], out: &mut Vec<usize>) {
        let (m, slots) = (self.max_order, self.c.orders.len());
        out.clear();
        for t in 0..ids.len() {
            for s in 0..slots {
                let mult = &self.c.multipliers[s];
                let mut mixed = 0u64;
                for j in m - self.c.orders[s]..m {
                    let tok = if t + j + 1 < m {
                        PLE_BOS
                    } else {
                        ids[t + j + 1 - m]
                    };
                    mixed ^= tok.wrapping_mul(mult[j]);
                }
                if self.c.finalize {
                    mixed = splitmix64(mixed ^ self.c.salts[s]);
                }
                out.push((mixed % self.c.table_sizes[s] + self.c.row_offsets[s]) as usize);
            }
        }
    }

    /// The lookup (T, width): each frame's slot rows summed per `group` into `dim`-wide parts.
    fn lookup(&self, rows: &[usize], t: usize, out: &mut Vec<f32>) {
        let (slots, dim, group, width) = (self.c.orders.len(), self.c.dim, self.group, self.width);
        out.resize(t * width, 0.0);
        if group == slots {
            if let PleTable::Table8(t8) = &self.table {
                for f in 0..t {
                    let o = &mut out[f * dim..(f + 1) * dim];
                    t8.sum_rows(&rows[f * slots..(f + 1) * slots], o);
                }
                return;
            }
        }
        for f in 0..t {
            let o = &mut out[f * width..(f + 1) * width];
            for s in 0..slots {
                let part = &mut o[s / group * dim..(s / group + 1) * dim];
                if s % group == 0 {
                    self.table.row(s, rows[f * slots + s], part);
                } else {
                    self.table.add_row(s, rows[f * slots + s], part);
                }
            }
        }
    }
}

struct EncoderLayer {
    qkv: Linear,
    out: Linear,
    norm1: Norm,
    ffn1: Linear,
    ffn2: Linear,
    norm2: Norm,
    moe: Option<Moe>,
}

struct DecoderLayer {
    self_norm: Norm,
    self_qkv: Linear,
    self_out: Linear,
    cross_norm: Norm,
    cross_q: Linear,
    cross_out: Linear,
    ffn_norm: Norm,
    ffn1: Linear,
    ffn2: Linear,
}

struct Decoder {
    c: DecoderConfig,
    /// every layer's cross-attention keys and values from the encoder's frames, columns [K_0 | V_0 | K_1 | ...]
    kv: Linear,
    positions: Option<Table8>,
    relative: Option<Relative>,
    layers: Vec<DecoderLayer>,
    final_norm: Norm,
}

enum Output {
    Ctc {
        decoder: Decoder,
        head: Lin8,
    },
    ArCross {
        c: ArCrossConfig,
        kv: Vec<(Lin8, Lin8)>,
    },
}

/// Buffers reused across conversions.
#[derive(Default)]
struct Scratch {
    x: Vec<f32>,
    h: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    f: Vec<f32>,
    qkv: Vec<f32>,
    kv: Vec<f32>,
    skip: Vec<f32>,
    sum: Vec<f32>,
    bias: Vec<f32>,
    bias2: Vec<f32>,
    attn: AttentionScratch,
    seg: Vec<usize>,
    ple_u: Vec<u64>,
    rows: Vec<usize>,
    lookup: Vec<f32>,
    ple_q: Vec<u8>,
    ple_xs: Vec<(f32, i32)>,
    ple_a: Vec<f32>,
    h_q: Vec<u8>,
    h_xs: Vec<(f32, i32)>,
    h_a: Vec<f32>,
    q8: Vec<u8>,
    acc: Vec<i32>,
    lin: LinScratch,
    moe: GroupMoeScratch,
    moe8: crate::moe_op::Scratch,
    head_partial: Vec<PartialFrameReduce>,
    head_masks: Vec<u16>,
}

/// The encoder's weights, prepacked.
pub struct NativeEncoder {
    /// Read only ([`NativeEncoder::config`]): the kernels index the weights
    /// by the sizes checked against them when loaded.
    config: EncoderConfig,
    isa: Isa,
    /// the input rows: the token embedding, or the tied head's rows
    embedding: Option<Table8>,
    positions: Option<Table8>,
    relative: Option<Relative>,
    ple: Option<Ple>,
    layers: Vec<EncoderLayer>,
    final_norm: Norm,
    output: Output,
    scratch: Mutex<Vec<Scratch>>,
}

impl NativeEncoder {
    /// The config the weights were loaded and checked by.
    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    pub fn load(path: &Path) -> Result<Self> {
        let data = crate::pipeline::ar_native::map(path)?;
        let (config, weights) = parse_safetensors(&data, ENCODER_FORMAT)
            .with_context(|| format!("native encoder {}", path.display()))?;
        let config = serde_json::from_str(&config)
            .with_context(|| format!("native encoder {}: config", path.display()))?;
        Self::new(config, &weights).with_context(|| format!("native encoder {}", path.display()))
    }

    pub fn new(config: EncoderConfig, w: &Weights) -> Result<Self> {
        let c = &config;
        let (d, p, v) = (c.hidden, c.max_positions, c.vocab);
        anyhow::ensure!(
            c.layers > 0 && c.heads > 0 && d > 0 && d % c.heads == 0 && v > 0 && p > 0,
            "config {c:?}: sizes must be positive and hidden a multiple of heads"
        );
        let isa = detect_isa();
        let int8 = c.int8_linears;
        let dense_bits = c.linear_bits;
        if let Some(b) = dense_bits {
            anyhow::ensure!((1..=4).contains(&b), "linear_bits {b} not in 1..=4");
        }
        if let Some(cf) = c.ctc_frames.as_deref() {
            anyhow::ensure!(
                matches!(cf, "all" | "reading"),
                "ctc_frames {cf:?}, expected \"all\" or \"reading\""
            );
        }
        let head_rows = c.head_rows.unwrap_or(v);
        anyhow::ensure!(
            head_rows > 0 && head_rows <= v && (head_rows == v || c.output == "ctc"),
            "head_rows {head_rows}: 1 to the vocabulary's {v}, and a CTC head's"
        );
        let head = match (c.output.as_str(), &c.decoder, &c.ar) {
            ("ctc", Some(_), None) => Some(Lin8::load(isa, w, "head", head_rows, d, false)?),
            ("ar_cross", None, Some(_)) => None,
            (o, dec, ar) => anyhow::bail!(
                "output {o:?} with decoder {} and ar {}: \"ctc\" takes a decoder, \"ar_cross\" the AR layers",
                dec.is_some(),
                ar.is_some()
            ),
        };
        let embedding = match c.embedding.as_str() {
            "own" => Some(Table8::load(w, "embedding", v, d)?),
            "tied" => {
                anyhow::ensure!(
                    c.output == "ctc",
                    "a tied embedding reads the CTC head's rows"
                );
                anyhow::ensure!(
                    head_rows == v,
                    "a tied embedding reads the whole head's rows, not {head_rows} of {v}"
                );
                None
            }
            other => anyhow::bail!("embedding {other:?}, expected \"own\" or \"tied\""),
        };
        let positions = if c.absolute_positions {
            Some(Table8::load(w, "positions", p, d)?)
        } else {
            None
        };
        let relative = match c.relative_buckets {
            Some(b) => Some(Relative::load(w, "relative", b, c.heads, p)?),
            None => None,
        };
        let ple = match &c.ple {
            None => None,
            Some(pc) => {
                let slots = pc.orders.len();
                let max_order = pc.orders.iter().copied().max().unwrap_or(0);
                anyhow::ensure!(
                    slots > 0
                        && [pc.table_sizes.len(), pc.row_offsets.len(), pc.multipliers.len(), pc.salts.len()]
                            .iter()
                            .all(|&n| n == slots)
                        && pc.multipliers.iter().all(|m| m.len() == max_order)
                        && pc.orders.iter().all(|&o| o >= 1)
                        && pc.table_sizes.iter().all(|&s| s > 0)
                        // a sum past the integer wrapped and passed
                        && pc.table_sizes.iter().zip(&pc.row_offsets).all(|(&s, &o)| {
                            s.checked_add(o).is_some_and(|end| (end as usize) <= pc.rows)
                        }),
                    "PLE config: one order, size, offset, salt and max-order multipliers a slot, every table in the rows"
                );
                let reading_only = match pc.scope.as_deref() {
                    None | Some("all") => false,
                    Some("reading") => true,
                    Some(other) => {
                        anyhow::bail!("PLE scope {other:?}, expected \"all\" or \"reading\"")
                    }
                };
                let group = match (pc.readout.as_deref(), pc.heads) {
                    (None | Some("sum"), None) => slots,
                    (Some("concat_orders"), Some(h)) if h > 0 && slots % h == 0 => h,
                    (Some("concat_orders"), h) => {
                        anyhow::bail!(
                            "PLE readout \"concat_orders\" needs heads dividing the {slots} slots, got {h:?}"
                        )
                    }
                    (None | Some("sum"), Some(h)) => {
                        anyhow::bail!("PLE heads {h} without the \"concat_orders\" readout")
                    }
                    (Some(other), _) => {
                        anyhow::bail!(
                            "PLE readout {other:?}, expected \"sum\" or \"concat_orders\""
                        )
                    }
                };
                let width = pc.dim * (slots / group);
                let table = match &pc.lowbit {
                    None => PleTable::Table8(Table8::load(w, "ple.table", pc.rows, pc.dim)?),
                    Some(lc) => {
                        PleTable::LowBit(LowBitPleTable::load(w, pc.rows, pc.dim, slots, lc)?)
                    }
                };
                Some(Ple {
                    table,
                    gates: (0..c.layers)
                        .map(|i| {
                            Linear::load(
                                isa,
                                int8,
                                dense_bits,
                                Some(d),
                                w,
                                &format!("ple.gate.{i}"),
                                true,
                            )
                        })
                        .collect::<Result<_>>()?,
                    projs: (0..c.layers)
                        .map(|i| {
                            Linear::load(
                                isa,
                                int8,
                                dense_bits,
                                Some(width),
                                w,
                                &format!("ple.proj.{i}"),
                                false,
                            )
                        })
                        .collect::<Result<_>>()?,
                    max_order,
                    reading_only,
                    group,
                    width,
                    c: pc.clone(),
                })
            }
        };
        let moe_layers = c.moe.as_ref().map_or(&[][..], |m| &m.layers[..]);
        let layers = (0..c.layers)
            .map(|i| {
                let n = format!("layers.{i}");
                let moe = if moe_layers.contains(&i) {
                    let mc = c.moe.as_ref().expect("moe layers");
                    Some(if int8 {
                        Moe::Int8(load_moe8(w, &format!("{n}.moe"), mc, d)?)
                    } else {
                        Moe::Q4g(load_moe(w, &format!("{n}.moe"), mc, d)?)
                    })
                } else {
                    None
                };
                let qkv = Linear::load(isa, int8, dense_bits, Some(d), w, &format!("{n}.qkv"), true)?;
                let out = Linear::load(isa, int8, dense_bits, Some(d), w, &format!("{n}.out"), true)?;
                let ffn1 = Linear::load(isa, int8, dense_bits, Some(d), w, &format!("{n}.ffn1"), true)?;
                let ffn2 = Linear::load(
                    isa,
                    int8,
                    dense_bits,
                    Some(ffn1.n()),
                    w,
                    &format!("{n}.ffn2"),
                    true,
                )?;
                Ok(EncoderLayer {
                    qkv,
                    out,
                    norm1: Norm::load(w, &format!("{n}.norm1"), d)?,
                    ffn1,
                    ffn2,
                    norm2: Norm::load(w, &format!("{n}.norm2"), d)?,
                    moe,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        for l in &layers {
            anyhow::ensure!(
                (
                    l.qkv.k(),
                    l.qkv.n(),
                    l.out.k(),
                    l.out.n(),
                    l.ffn1.k(),
                    l.ffn2.n(),
                    l.ffn2.k()
                ) == (d, 3 * d, d, d, d, d, l.ffn1.n()),
                "an encoder layer's Linears are not shaped for hidden {d}"
            );
        }
        if let Some(ple) = &ple {
            anyhow::ensure!(
                ple.gates.iter().all(|g| (g.k(), g.n()) == (d, d))
                    && ple.projs.iter().all(|p| (p.k(), p.n()) == (ple.width, d)),
                "the PLE gates are not ({d}, {d}) or its projections ({}, {d})",
                ple.width
            );
            // the lookup is quantized once for every projection (`encode_q4g`):
            // in groups of one size
            let groups = |l: &Linear| match l {
                Linear::Q4g(q) => Some(q.w.g()),
                _ => None,
            };
            anyhow::ensure!(
                ple.projs.iter().all(|p| groups(p) == groups(&ple.projs[0])),
                "the PLE projections are not quantized in groups of one size"
            );
        }
        let output = match (&c.decoder, &c.ar) {
            (Some(dc), None) => {
                let relative = if dc.relative {
                    Some(Relative::load(
                        w,
                        "decoder.relative",
                        c.relative_buckets
                            .context("decoder biases need the buckets")?,
                        2 * dc.heads,
                        p,
                    )?)
                } else {
                    None
                };
                let dl = (0..dc.layers)
                    .map(|i| {
                        let n = format!("decoder.layers.{i}");
                        let ffn1 = Linear::load(
                            isa,
                            int8,
                            dense_bits,
                            Some(d),
                            w,
                            &format!("{n}.ffn1"),
                            true,
                        )?;
                        let ffn2 = Linear::load(
                            isa,
                            int8,
                            dense_bits,
                            Some(ffn1.n()),
                            w,
                            &format!("{n}.ffn2"),
                            true,
                        )?;
                        let layer = DecoderLayer {
                            self_norm: Norm::load(w, &format!("{n}.self_norm"), d)?,
                            self_qkv: Linear::load(
                                isa,
                                int8,
                                dense_bits,
                                Some(d),
                                w,
                                &format!("{n}.self_qkv"),
                                true,
                            )?,
                            self_out: Linear::load(
                                isa,
                                int8,
                                dense_bits,
                                Some(d),
                                w,
                                &format!("{n}.self_out"),
                                true,
                            )?,
                            cross_norm: Norm::load(w, &format!("{n}.cross_norm"), d)?,
                            cross_q: Linear::load(
                                isa,
                                int8,
                                dense_bits,
                                Some(d),
                                w,
                                &format!("{n}.cross_q"),
                                true,
                            )?,
                            cross_out: Linear::load(
                                isa,
                                int8,
                                dense_bits,
                                Some(d),
                                w,
                                &format!("{n}.cross_out"),
                                true,
                            )?,
                            ffn_norm: Norm::load(w, &format!("{n}.ffn_norm"), d)?,
                            ffn1,
                            ffn2,
                        };
                        anyhow::ensure!(
                            [&layer.self_out, &layer.cross_q, &layer.cross_out]
                                .iter()
                                .all(|l| (l.k(), l.n()) == (d, d))
                                && (layer.self_qkv.k(), layer.self_qkv.n()) == (d, 3 * d)
                                && (layer.ffn1.k(), layer.ffn2.n(), layer.ffn2.k())
                                    == (d, d, layer.ffn1.n()),
                            "decoder layer {i}'s Linears are not shaped for hidden {d}"
                        );
                        Ok(layer)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let kv = Linear::load(isa, int8, dense_bits, Some(d), w, "decoder.kv", true)?;
                anyhow::ensure!(
                    (kv.k(), kv.n()) == (d, 2 * d * dc.layers) && dc.heads > 0 && d % dc.heads == 0,
                    "decoder.kv is ({}, {}), expected ({d}, {})",
                    kv.k(),
                    kv.n(),
                    2 * d * dc.layers
                );
                Output::Ctc {
                    decoder: Decoder {
                        kv,
                        positions: if dc.absolute_positions {
                            Some(Table8::load(w, "decoder.positions", p, d)?)
                        } else {
                            None
                        },
                        relative,
                        layers: dl,
                        final_norm: Norm::load(w, "decoder.final_norm", d)?,
                        c: dc.clone(),
                    },
                    head: head.expect("ctc"),
                }
            }
            (None, Some(ac)) => {
                anyhow::ensure!(
                    ac.heads * ac.head_dim == d,
                    "ar: heads x head_dim must be hidden {d}"
                );
                let kv = (0..ac.layers)
                    .map(|l| {
                        Ok((
                            Lin8::load(isa, w, &format!("ar.layers.{l}.k"), d, d, true)?,
                            Lin8::load(isa, w, &format!("ar.layers.{l}.v"), d, d, true)?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Output::ArCross { c: ac.clone(), kv }
            }
            _ => unreachable!("checked above"),
        };
        Ok(NativeEncoder {
            isa,
            embedding,
            positions,
            relative,
            ple,
            layers,
            final_norm: Norm::load(w, "final_norm", d)?,
            output,
            scratch: Mutex::default(),
            config,
        })
    }

    /// "ctc" or "ar_cross".
    pub fn output(&self) -> &str {
        &self.config.output
    }

    /// The AR layers' (layers, heads, head_dim), for an "ar_cross" encoder.
    pub fn ar_shape(&self) -> Option<(usize, usize, usize)> {
        match &self.output {
            Output::ArCross { c, .. } => Some((c.layers, c.heads, c.head_dim)),
            Output::Ctc { .. } => None,
        }
    }

    /// The width of the CTC logits (the head's rows: the vocabulary, or `head_rows`), for a "ctc" encoder.
    pub fn logit_width(&self) -> Option<usize> {
        match &self.output {
            Output::Ctc { head, .. } => Some(head.out),
            Output::ArCross { .. } => None,
        }
    }

    /// The first frame whose CTC logits are computed (`0` for `"all"`, or the first `[SEP]` index for `"reading"`).
    pub fn active_frame_start(&self, ids: &[i64]) -> usize {
        if self.config.ctc_frames.as_deref() == Some("reading") {
            ids.iter()
                .position(|&id| id == self.config.sep_id as i64)
                .unwrap_or(0)
        } else {
            0
        }
    }

    /// The CTC logits (T, `logit_width`) of one row of ids.
    pub fn logits(&self, ids: &[i64]) -> Result<Vec<f32>> {
        self.logits_from(ids, 0)
    }

    /// The CTC logits (T - `start`, `logit_width`) of frames `start..T` of one row of ids.
    pub fn logits_from(&self, ids: &[i64], start: usize) -> Result<Vec<f32>> {
        anyhow::ensure!(
            matches!(self.output, Output::Ctc { .. }),
            "this encoder's output is {}, not CTC logits",
            self.config.output
        );
        let t = ids.len();
        anyhow::ensure!(start < t, "active frame start {start} past {t} frames");
        let mut s = self.encode(ids)?;
        let d = self.config.hidden;
        let Output::Ctc { decoder, head } = &self.output else {
            unreachable!()
        };
        decode(self.isa, decoder, d, self.config.norm_eps, &mut s);
        let active = t - start;
        let sx = quantize_tensor(&s.x[start * d..t * d], &mut s.q8);
        let mut logits = Vec::new();
        head.forward(self.isa, &s.q8, active, sx, &mut s.acc, &mut logits);
        self.give_back(s);
        Ok(logits)
    }

    /// Fused CTC encoder + decoder + head GEMM + online LSE + top-k reduction on frames `start..T`.
    /// Returns `Ok(Some(frames))` when the fused path succeeded (all logits finite), or
    /// `Ok(None)` if non-finite logits were seen (caller should fall back to `logits_from()`).
    pub(crate) fn logits_reduced_from(
        &self,
        ids: &[i64],
        start: usize,
        blacklist: &[u32],
        blank_id: u32,
        top_k: usize,
        greedy_only: bool,
    ) -> Result<Option<Vec<FrameReduction>>> {
        anyhow::ensure!(
            matches!(self.output, Output::Ctc { .. }),
            "this encoder's output is {}, not CTC logits",
            self.config.output
        );
        let t = ids.len();
        anyhow::ensure!(start < t, "active frame start {start} past {t} frames");
        let mut s = self.encode(ids)?;
        let d = self.config.hidden;
        let Output::Ctc { decoder, head } = &self.output else {
            unreachable!()
        };
        decode(self.isa, decoder, d, self.config.norm_eps, &mut s);
        let active = t - start;
        let sx = quantize_tensor(&s.x[start * d..t * d], &mut s.q8);
        let reduced = head.forward_reduce(
            self.isa,
            &s.q8,
            active,
            sx,
            blacklist,
            blank_id,
            top_k,
            greedy_only,
            &mut s.head_partial,
            &mut s.head_masks,
        );
        self.give_back(s);
        Ok(reduced)
    }

    /// The AR layers' cross-attention keys and values of one row of ids, each (layers, 1, heads, T, head_dim).
    pub fn cross(&self, ids: &[i64]) -> Result<(Vec<f32>, Vec<f32>)> {
        anyhow::ensure!(
            matches!(self.output, Output::ArCross { .. }),
            "this encoder's output is {}, not the AR layers' keys and values",
            self.config.output
        );
        let mut s = self.encode(ids)?;
        let t = ids.len();
        let Output::ArCross { c, kv } = &self.output else {
            unreachable!()
        };
        let (h, dh) = (c.heads, c.head_dim);
        let d = h * dh;
        let sx = quantize_tensor(&s.x[..t * d], &mut s.q8);
        let mut ks = vec![0f32; c.layers * h * t * dh];
        let mut vs = vec![0f32; c.layers * h * t * dh];
        for (l, (k, v)) in kv.iter().enumerate() {
            for (lin, dst) in [(k, &mut ks), (v, &mut vs)] {
                lin.forward(self.isa, &s.q8, t, sx, &mut s.acc, &mut s.a);
                let dst = &mut dst[l * h * t * dh..(l + 1) * h * t * dh];
                for f in 0..t {
                    for hh in 0..h {
                        dst[(hh * t + f) * dh..(hh * t + f + 1) * dh]
                            .copy_from_slice(&s.a[f * d + hh * dh..f * d + (hh + 1) * dh]);
                    }
                }
            }
        }
        self.give_back(s);
        Ok((ks, vs))
    }

    fn spare_scratch(&self) -> Scratch {
        self.scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or_default()
    }

    fn give_back(&self, s: Scratch) {
        self.scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(s);
    }

    /// The encoder's frames (T, hidden) in `s.x`, and each frame's segment in `s.seg` (1 after the row's first [SEP];
    /// a row without one counts from its first frame).
    fn encode(&self, ids: &[i64]) -> Result<Scratch> {
        let c = &self.config;
        let (t, d) = (ids.len(), c.hidden);
        anyhow::ensure!(
            t > 0 && t <= c.max_positions,
            "{t} frames, the encoder takes 1 to {}",
            c.max_positions
        );
        anyhow::ensure!(
            ids.iter().all(|&id| id >= 0 && (id as usize) < c.vocab),
            "an id out of the vocabulary ({} tokens)",
            c.vocab
        );
        let mut s = self.spare_scratch();
        let isa = self.isa;
        let sep = ids
            .iter()
            .position(|&id| id == c.sep_id as i64)
            .unwrap_or(0);
        s.seg.clear();
        s.seg.extend((0..t).map(|f| usize::from(f > sep)));
        // the input rows
        s.x.resize(t * d, 0.0);
        for (&id, dst) in ids.iter().zip(s.x.chunks_exact_mut(d)) {
            if let Some(table) = &self.embedding {
                table.row(id as usize, dst);
            } else if let Output::Ctc { head, .. } = &self.output {
                head.w.scaled_row(id as usize, head.scale, dst);
            } else {
                unreachable!();
            }
        }
        if let Some(pt) = &self.positions {
            for f in 0..t {
                pt.add_row(f, &mut s.x[f * d..(f + 1) * d]);
            }
        }
        let ple_start = match &self.ple {
            Some(ple) if ple.reading_only => ids
                .iter()
                .position(|&id| id == c.sep_id as i64)
                .map_or(0, |pos| pos + 1),
            _ => 0,
        };
        let ple_len = t.saturating_sub(ple_start);
        if let Some(ple) = &self.ple {
            if ple_len > 0 {
                s.ple_u.clear();
                s.ple_u
                    .extend(ids[ple_start..t].iter().map(|&id| id as u64));
                ple.rows(&s.ple_u, &mut s.rows);
                ple.lookup(&s.rows, ple_len, &mut s.lookup);
            }
        }
        let mut bias = std::mem::take(&mut s.bias);
        if let Some(r) = &self.relative {
            r.bias(&s.seg, 0, c.heads, &mut bias);
        }
        let rel = self.relative.as_ref().map(|_| &bias[..]);

        if !c.int8_linears {
            self.encode_q4g(t, d, ple_start, ple_len, rel, &mut s);
            s.bias = bias;
            return Ok(s);
        }

        // int8_linears path (whole-tensor activation quantization)
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &self.ple {
                if ple_len > 0 {
                    let active_x = &mut s.x[ple_start * d..t * d];
                    ple.gates[i].forward(isa, active_x, &mut s.a, &mut s.lin);
                    ple.projs[i].forward(
                        isa,
                        &s.lookup[..ple_len * ple.width],
                        &mut s.b,
                        &mut s.lin,
                    );
                    add_gated(active_x, &s.a, &s.b);
                }
            }
            layer.qkv.forward(isa, &s.x, &mut s.qkv, &mut s.lin);
            s.a.resize(t * d, 0.0);
            attention(
                &s.qkv,
                3 * d,
                0,
                &s.qkv,
                3 * d,
                d,
                &s.qkv,
                3 * d,
                2 * d,
                t,
                t,
                c.heads,
                d / c.heads,
                rel,
                &mut s.a,
                &mut s.attn,
            );
            layer.out.forward(isa, &s.a, &mut s.b, &mut s.lin);
            s.h.resize(t * d, 0.0);
            add_layer_norm_here(
                &s.x,
                Some(&s.b),
                &layer.norm1.g,
                &layer.norm1.b,
                c.norm_eps,
                &mut s.h,
                None,
            );
            layer.ffn1.forward(isa, &s.h, &mut s.f, &mut s.lin);
            gelu_in_place(&mut s.f);
            layer.ffn2.forward(isa, &s.f, &mut s.b, &mut s.lin);
            if let Some(moe) = &layer.moe {
                s.a.resize(t * d, 0.0);
                moe.forward(&s.h, &mut s.a, &mut s.moe, &mut s.moe8);
                for (bv, &mv) in s.b.iter_mut().zip(&s.a) {
                    *bv += mv;
                }
            }
            add_layer_norm_here(
                &s.h,
                Some(&s.b),
                &layer.norm2.g,
                &layer.norm2.b,
                c.norm_eps,
                &mut s.x,
                None,
            );
        }
        s.h.resize(t * d, 0.0);
        add_layer_norm_here(
            &s.x,
            None,
            &self.final_norm.g,
            &self.final_norm.b,
            c.norm_eps,
            &mut s.h,
            None,
        );
        std::mem::swap(&mut s.x, &mut s.h);
        s.bias = bias;
        Ok(s)
    }

    /// Single-threaded fused Q4G encoder stack: pre-quantizes PLE lookup once across all layers,
    /// shares post-norm1 quantization between shared FFN and MoE experts, and fuses GELU + quantization.
    fn encode_q4g(
        &self,
        t: usize,
        d: usize,
        ple_start: usize,
        ple_len: usize,
        rel: Option<&[f32]>,
        s: &mut Scratch,
    ) {
        let c = &self.config;
        let eps = c.norm_eps;

        // Pre-quantize s.lookup once for all layers' PLE projections.
        if let Some(ple) = &self.ple {
            if ple_len > 0 {
                if let Linear::Q4g(p0) = &ple.projs[0] {
                    p0.w.quantize_rows(
                        &s.lookup[..ple_len * ple.width],
                        &mut s.ple_q,
                        &mut s.ple_xs,
                        &mut s.ple_a,
                    );
                }
            }
        }

        s.qkv.resize(t * 3 * d, 0.0);
        s.a.resize(t * d, 0.0);
        s.b.resize(t * d, 0.0);
        s.h.resize(t * d, 0.0);

        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &self.ple {
                if ple_len > 0 {
                    let Linear::Q4g(gate_q) = &ple.gates[i] else {
                        unreachable!()
                    };
                    let Linear::Q4g(proj_q) = &ple.projs[i] else {
                        unreachable!()
                    };
                    let active_x = &mut s.x[ple_start * d..t * d];
                    gate_q.forward_slice(active_x, &mut s.a[..ple_len * d], &mut s.lin.group);
                    proj_q.forward_quantized(
                        &s.ple_q,
                        &s.ple_a,
                        &s.ple_xs,
                        ple_len,
                        &mut s.b[..ple_len * d],
                    );
                    add_gated(active_x, &s.a[..ple_len * d], &s.b[..ple_len * d]);
                }
            }
            let Linear::Q4g(qkv_q) = &layer.qkv else {
                unreachable!()
            };
            qkv_q.forward_slice(&s.x[..t * d], &mut s.qkv[..t * 3 * d], &mut s.lin.group);

            attention(
                &s.qkv,
                3 * d,
                0,
                &s.qkv,
                3 * d,
                d,
                &s.qkv,
                3 * d,
                2 * d,
                t,
                t,
                c.heads,
                d / c.heads,
                rel,
                &mut s.a,
                &mut s.attn,
            );

            let Linear::Q4g(out_q) = &layer.out else {
                unreachable!()
            };
            let Linear::Q4g(ffn1_q) = &layer.ffn1 else {
                unreachable!()
            };
            let Linear::Q4g(ffn2_q) = &layer.ffn2 else {
                unreachable!()
            };
            out_q.forward_slice(&s.a[..t * d], &mut s.b[..t * d], &mut s.lin.group);
            add_layer_norm_here(
                &s.x[..t * d],
                Some(&s.b[..t * d]),
                &layer.norm1.g,
                &layer.norm1.b,
                eps,
                &mut s.h[..t * d],
                None,
            );

            s.f.resize(t * ffn1_q.n, 0.0);
            if let Some(Moe::Q4g(moe)) = &layer.moe {
                if moe.g() == ffn1_q.w.g() {
                    ffn1_q
                        .w
                        .quantize_rows(&s.h[..t * d], &mut s.h_q, &mut s.h_xs, &mut s.h_a);
                    ffn1_q.forward_quantized(&s.h_q, &s.h_a, &s.h_xs, t, &mut s.f[..t * ffn1_q.n]);
                    ffn2_q.forward_after_gelu(
                        &mut s.f[..t * ffn1_q.n],
                        &mut s.b[..t * d],
                        &mut s.lin.group,
                    );
                    moe.forward_quantized(
                        &s.h[..t * d],
                        &s.h_q,
                        &s.h_xs,
                        &s.h_a,
                        &mut s.a[..t * d],
                        &mut s.moe,
                    );
                } else {
                    ffn1_q.forward_slice(&s.h[..t * d], &mut s.f[..t * ffn1_q.n], &mut s.lin.group);
                    ffn2_q.forward_after_gelu(
                        &mut s.f[..t * ffn1_q.n],
                        &mut s.b[..t * d],
                        &mut s.lin.group,
                    );
                    moe.forward(&s.h[..t * d], &mut s.a[..t * d], &mut s.moe);
                }
                add_row_in_place(&mut s.b[..t * d], &s.a[..t * d]);
            } else {
                ffn1_q.forward_slice(&s.h[..t * d], &mut s.f[..t * ffn1_q.n], &mut s.lin.group);
                ffn2_q.forward_after_gelu(
                    &mut s.f[..t * ffn1_q.n],
                    &mut s.b[..t * d],
                    &mut s.lin.group,
                );
            }
            add_layer_norm_here(
                &s.h[..t * d],
                Some(&s.b[..t * d]),
                &layer.norm2.g,
                &layer.norm2.b,
                eps,
                &mut s.x[..t * d],
                None,
            );
        }
        add_layer_norm_here(
            &s.x[..t * d],
            None,
            &self.final_norm.g,
            &self.final_norm.b,
            eps,
            &mut s.h[..t * d],
            None,
        );
        std::mem::swap(&mut s.x, &mut s.h);
    }
}

/// The routed experts of a layer: `<name>.router` (E, d), `.w1` (E, d / g1, f, g1 / 2) nibbles or 1-D dense codes,
/// `.s1` / `.z1` (E, f, d / g1), `.b1` (E, f), `.w2` (E, f / g2, d, g2 / 2) nibbles or 1-D dense codes, `.s2` / `.z2`
/// (E, d, f / g2), `.b2` (E, d).
fn load_moe(w: &Weights, name: &str, mc: &MoeConfig, d: usize) -> Result<GroupMoe> {
    let e = mc.experts;
    let (s1, s1shape) = w.f32_any(&format!("{name}.s1"))?;
    anyhow::ensure!(
        s1shape.len() == 3 && s1shape[0] == e,
        "{name}.s1 is {s1shape:?}, expected (E {e}, f, d / g1)"
    );
    let (f, groups1) = (s1shape[1], s1shape[2]);
    anyhow::ensure!(
        groups1 > 0 && d % groups1 == 0,
        "{name}: d {d} not divisible by {groups1} groups"
    );
    let g1 = d / groups1;
    let (s2, s2shape) = w.f32_any(&format!("{name}.s2"))?;
    anyhow::ensure!(
        s2shape.len() == 3 && s2shape[0] == e && s2shape[1] == d,
        "{name}.s2 is {s2shape:?}, expected (E {e}, d {d}, f / g2)"
    );
    let groups2 = s2shape[2];
    anyhow::ensure!(
        groups2 > 0 && f % groups2 == 0,
        "{name}: f {f} not divisible by {groups2} groups"
    );
    let g2 = f / groups2;
    let z1 = w.zeros_f32(&format!("{name}.z1"), &[e, f, groups1])?;
    let z2 = w.zeros_f32(&format!("{name}.z2"), &[e, d, groups2])?;
    let (w1_raw, w1_shape) = w.u8_any(&format!("{name}.w1"))?;
    let (w2_raw, w2_shape) = w.u8_any(&format!("{name}.w2"))?;
    let (unpacked1, unpacked2);
    let (w1, w2): (&[u8], &[u8]) = match (w1_shape, w2_shape) {
        ([e1, g1n, f1, h1], [e2, g2n, d2, h2])
            if (*e1, *g1n, *f1, *h1 * 2) == (e, groups1, f, g1)
                && (*e2, *g2n, *d2, *h2 * 2) == (e, groups2, d, g2) =>
        {
            (w1_raw, w2_raw)
        }
        ([_], [_]) => {
            let bits = mc
                .bits
                .with_context(|| format!("{name}.w1/w2 are 1-D dense without moe.bits"))?;
            unpacked1 = nibbles_from_dense(w1_raw, bits, e * f * d)
                .map_err(|m| anyhow::anyhow!("{name}.w1: {m}"))?;
            unpacked2 = nibbles_from_dense(w2_raw, bits, e * d * f)
                .map_err(|m| anyhow::anyhow!("{name}.w2: {m}"))?;
            (&unpacked1, &unpacked2)
        }
        _ => anyhow::bail!(
            "{name}.w1/w2 are {w1_shape:?} / {w2_shape:?}, expected ({e}, {groups1}, {f}, {}) / ({e}, {groups2}, {d}, {}) or 1-D dense",
            g1 / 2,
            g2 / 2
        ),
    };
    let router = w.f32(&format!("{name}.router"), &[e, d])?.to_vec();
    let b1 = w.f32(&format!("{name}.b1"), &[e, f])?.to_vec();
    let b2 = w.f32(&format!("{name}.b2"), &[e, d])?.to_vec();
    // the experts' weights keep their own copies of the codes
    group_moe_g(
        e,
        d,
        f,
        mc.top_k,
        g1,
        g2,
        router,
        (w1, s1, &z1, b1),
        (w2, s2, &z2, b2),
    )
    .map_err(|m| anyhow::anyhow!("{name}: {m}"))
}

/// The int8 routed experts of a layer (config `int8_linears`): `<name>.router` (E, d), `.w1` (E, f, d) int8 a row an
/// output, `.s1` / `.b1` (E, f), `.w2` (E, d, f), `.s2` / `.b2` (E, d), as `neo_ime.TokenMoE`'s inputs (the graph's
/// `TokenMoEBlocked` holds the same rows in the kernel's blocked layout).
fn load_moe8(w: &Weights, name: &str, mc: &MoeConfig, d: usize) -> Result<MoeWeights> {
    let e = mc.experts;
    let (w1, shape) = w.i8_any(&format!("{name}.w1"))?;
    anyhow::ensure!(
        shape.len() == 3 && shape[0] == e && shape[2] == d,
        "{name}.w1 is {shape:?}, expected (E {e}, f, d {d})"
    );
    let f = shape[1];
    let w2 = w.i8(&format!("{name}.w2"), &[e, d, f])?;
    MoeWeights::new(
        e,
        d,
        f,
        mc.top_k,
        w.f32(&format!("{name}.router"), &[e, d])?.to_vec(),
        w1,
        w.f32(&format!("{name}.s1"), &[e, f])?.to_vec(),
        w.f32(&format!("{name}.b1"), &[e, f])?.to_vec(),
        w2,
        w.f32(&format!("{name}.s2"), &[e, d])?.to_vec(),
        w.f32(&format!("{name}.b2"), &[e, d])?.to_vec(),
    )
    .map_err(|m| anyhow::anyhow!("{name}: {m}"))
}

/// The NAT decoder over the encoder's frames `s.x` (T, d), its output in `s.x`.
fn decode(isa: Isa, dec: &Decoder, d: usize, eps: f32, s: &mut Scratch) {
    let t = s.seg.len();
    let heads = dec.c.heads;
    let dh = d / heads;
    let layers = dec.layers.len();
    let (mut self_bias, mut cross_bias) =
        (std::mem::take(&mut s.bias), std::mem::take(&mut s.bias2));
    if let Some(r) = &dec.relative {
        r.bias(&s.seg, 0, heads, &mut self_bias);
        r.bias(&s.seg, heads, heads, &mut cross_bias);
    }
    let (sb, cb) = match &dec.relative {
        Some(_) => (Some(&self_bias[..]), Some(&cross_bias[..])),
        None => (None, None),
    };

    dec.kv.forward(isa, &s.x, &mut s.kv, &mut s.lin);
    let mut x = std::mem::take(&mut s.x);
    let mut skip = std::mem::take(&mut s.skip);
    skip.resize(t * d, 0.0);
    if let Some(pt) = &dec.positions {
        for f in 0..t {
            pt.row(f, &mut skip[f * d..(f + 1) * d]);
        }
    } else {
        skip.fill(0.0);
    }
    let mut sum = std::mem::take(&mut s.sum);
    sum.resize(t * d, 0.0);
    s.h.resize(t * d, 0.0);
    for (i, layer) in dec.layers.iter().enumerate() {
        add_layer_norm_here(
            &x,
            Some(&skip),
            &layer.self_norm.g,
            &layer.self_norm.b,
            eps,
            &mut s.h,
            Some(&mut sum),
        );
        std::mem::swap(&mut x, &mut sum);
        layer.self_qkv.forward(isa, &s.h, &mut s.qkv, &mut s.lin);
        s.a.resize(t * d, 0.0);
        attention(
            &s.qkv,
            3 * d,
            0,
            &s.qkv,
            3 * d,
            d,
            &s.qkv,
            3 * d,
            2 * d,
            t,
            t,
            heads,
            dh,
            sb,
            &mut s.a,
            &mut s.attn,
        );
        layer.self_out.forward(isa, &s.a, &mut skip, &mut s.lin);
        add_layer_norm_here(
            &x,
            Some(&skip),
            &layer.cross_norm.g,
            &layer.cross_norm.b,
            eps,
            &mut s.h,
            Some(&mut sum),
        );
        std::mem::swap(&mut x, &mut sum);
        layer.cross_q.forward(isa, &s.h, &mut s.b, &mut s.lin);
        let kvw = 2 * d * layers;
        attention(
            &s.b,
            d,
            0,
            &s.kv,
            kvw,
            2 * d * i,
            &s.kv,
            kvw,
            2 * d * i + d,
            t,
            t,
            heads,
            dh,
            cb,
            &mut s.a,
            &mut s.attn,
        );
        layer.cross_out.forward(isa, &s.a, &mut skip, &mut s.lin);
        add_layer_norm_here(
            &x,
            Some(&skip),
            &layer.ffn_norm.g,
            &layer.ffn_norm.b,
            eps,
            &mut s.h,
            Some(&mut sum),
        );
        std::mem::swap(&mut x, &mut sum);
        layer.ffn1.forward(isa, &s.h, &mut s.f, &mut s.lin);
        if let Linear::Q4g(ffn2_q) = &layer.ffn2 {
            skip.resize(t * d, 0.0);
            ffn2_q.forward_after_gelu(&mut s.f, &mut skip, &mut s.lin.group);
        } else {
            gelu_in_place(&mut s.f);
            layer.ffn2.forward(isa, &s.f, &mut skip, &mut s.lin);
        }
    }
    s.x.resize(t * d, 0.0);
    add_layer_norm_here(
        &x,
        Some(&skip),
        &dec.final_norm.g,
        &dec.final_norm.b,
        eps,
        &mut s.x,
        None,
    );
    s.skip = skip;
    s.sum = sum;
    s.bias = self_bias;
    s.bias2 = cross_bias;
}

/// Whether the AVX2 and FMA paths run (`crate::cpu`): the attention, the GELU and the sigmoids then run compiled for
/// them (the same code; the engine's build otherwise compiles it for SSE2).
fn avx2() -> bool {
    crate::cpu::avx2()
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// v = GELU(v), element by element.
fn gelu_in_place(v: &mut [f32]) {
    gelu_slice(v);
}

/// x += sigmoid(g) * p, element by element (the PLE's gated injection).
fn add_gated(x: &mut [f32], g: &[f32], p: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::pipeline::lse::avx512f() {
        // SAFETY: the CPU has AVX-512 F
        return unsafe { add_gated_avx512(x, g, p) };
    }
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: the CPU has the features (`avx2`)
        return unsafe { add_gated_avx2(x, g, p) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx() {
        // SAFETY: the CPU has AVX
        return unsafe { add_gated_avx1(x, g, p) };
    }
    add_gated_body(x, g, p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add_gated_avx512(x: &mut [f32], g: &[f32], p: &[f32]) {
    use std::arch::x86_64::*;
    let n = x.len().min(g.len()).min(p.len());
    let whole = n - n % 16;
    let (xp, gp, pp) = (x.as_mut_ptr(), g.as_ptr(), p.as_ptr());
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    for i in (0..whole).step_by(16) {
        let gv = _mm512_loadu_ps(gp.add(i));
        let pv = _mm512_loadu_ps(pp.add(i));
        let xv = _mm512_loadu_ps(xp.add(i));
        let e = crate::pipeline::lse::exp16(_mm512_sub_ps(zero, gv));
        let sig = _mm512_div_ps(one, _mm512_add_ps(one, e));
        _mm512_storeu_ps(xp.add(i), _mm512_add_ps(xv, _mm512_mul_ps(sig, pv)));
    }
    for i in whole..n {
        x[i] += sigmoid(g[i]) * p[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_gated_avx2(x: &mut [f32], g: &[f32], p: &[f32]) {
    add_gated_body(x, g, p)
}

/// The AVX level's build (no AVX2 or FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn add_gated_avx1(x: &mut [f32], g: &[f32], p: &[f32]) {
    add_gated_body(x, g, p)
}

#[inline(always)]
fn add_gated_body(x: &mut [f32], g: &[f32], p: &[f32]) {
    for ((xv, &gv), &pv) in x.iter_mut().zip(g).zip(p) {
        *xv += sigmoid(gv) * pv;
    }
}

/// `dst[i] += src[i]`.
#[inline(always)]
fn add_row_in_place(dst: &mut [f32], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::pipeline::lse::avx512f() {
        // SAFETY: CPU has AVX-512F.
        return unsafe { add_row_in_place_avx512(dst, src) };
    }
    for (o, &v) in dst.iter_mut().zip(src) {
        *o += v;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add_row_in_place_avx512(dst: &mut [f32], src: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let whole = n - n % 16;
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    for i in (0..whole).step_by(16) {
        let d = _mm512_loadu_ps(dp.add(i));
        let s = _mm512_loadu_ps(sp.add(i));
        _mm512_storeu_ps(dp.add(i), _mm512_add_ps(d, s));
    }
    for i in whole..n {
        *dp.add(i) += *sp.add(i);
    }
}

/// One head's keys transposed (head_dim, T) and values (T, head_dim), its scaled queries (T, head_dim), and the
/// scores (a row, or every query's rows padded to 8s).
#[derive(Default)]
struct AttentionScratch {
    kt: Vec<f32>,
    vh: Vec<f32>,
    qh: Vec<f32>,
    scores: Vec<f32>,
}

/// One 32-wide head of AVX-512 attention, writing to `out` at columns `h * 32..(h + 1) * 32` of each row (stride `heads * 32`).
///
/// # Safety
/// The CPU has AVX-512 F, AVX2 and FMA; `out` has `tq * heads * 32` floats and no other thread writes head `h`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention_head_avx512_32(
    q: &[f32],
    q_stride: usize,
    q_off: usize,
    k: &[f32],
    k_stride: usize,
    k_off: usize,
    v: &[f32],
    v_stride: usize,
    v_off: usize,
    tq: usize,
    tk: usize,
    heads: usize,
    h: usize,
    bias: Option<&[f32]>,
    out_ptr: *mut f32,
    s: &mut AttentionScratch,
) {
    use std::arch::x86_64::*;
    const DH: usize = 32;
    let scale = 1.0 / (DH as f32).sqrt();
    let width = heads * DH;
    let tp = tk.div_ceil(16) * 16;
    s.kt.resize(DH * tp, 0.0);
    s.vh.resize(tk * DH, 0.0);
    s.qh.resize(tq * DH, 0.0);
    s.scores.resize(tq * tp, 0.0);
    let tail: __mmask16 = if tk % 16 == 0 {
        0xFFFF
    } else {
        (1u16 << (tk % 16)) - 1
    };
    let kt_ptr = s.kt.as_mut_ptr();
    let vh_ptr = s.vh.as_mut_ptr();
    let k_base = k.as_ptr().add(k_off + h * DH);
    let v_base = v.as_ptr().add(v_off + h * DH);
    for j in 0..tk {
        let kr = k_base.add(j * k_stride);
        for c in 0..DH {
            *kt_ptr.add(c * tp + j) = *kr.add(c);
        }
        let vr = v_base.add(j * v_stride);
        let vd = vh_ptr.add(j * DH);
        _mm512_storeu_ps(vd, _mm512_loadu_ps(vr));
        _mm512_storeu_ps(vd.add(16), _mm512_loadu_ps(vr.add(16)));
    }
    if tk < tp {
        for c in 0..DH {
            for j in tk..tp {
                *kt_ptr.add(c * tp + j) = 0.0;
            }
        }
    }
    let vscale = _mm512_set1_ps(scale);
    let q_base = q.as_ptr().add(q_off + h * DH);
    let qh_ptr = s.qh.as_mut_ptr();
    for i in 0..tq {
        let qr = q_base.add(i * q_stride);
        let qd = qh_ptr.add(i * DH);
        _mm512_storeu_ps(qd, _mm512_mul_ps(_mm512_loadu_ps(qr), vscale));
        _mm512_storeu_ps(
            qd.add(16),
            _mm512_mul_ps(_mm512_loadu_ps(qr.add(16)), vscale),
        );
    }
    let (kt, qh, sc) = (s.kt.as_ptr(), s.qh.as_ptr(), s.scores.as_mut_ptr());
    let mut i = 0;
    while i < tq {
        let rows = (tq - i).min(8);
        match rows {
            8 => scores_block::<8>(kt, qh, sc, i, tp),
            7 => scores_block::<7>(kt, qh, sc, i, tp),
            6 => scores_block::<6>(kt, qh, sc, i, tp),
            5 => scores_block::<5>(kt, qh, sc, i, tp),
            4 => scores_block::<4>(kt, qh, sc, i, tp),
            3 => scores_block::<3>(kt, qh, sc, i, tp),
            2 => scores_block::<2>(kt, qh, sc, i, tp),
            _ => scores_block::<1>(kt, qh, sc, i, tp),
        }
        i += rows;
    }
    for i in 0..tq {
        let b = bias.map_or(std::ptr::null(), |b| b.as_ptr().add((h * tq + i) * tk));
        softmax16(sc.add(i * tp), tp, tk, tail, b);
    }
    let (vh, sc, op) = (s.vh.as_ptr(), s.scores.as_ptr(), out_ptr.add(h * DH));
    let mut i = 0;
    while i < tq {
        let rows = (tq - i).min(8);
        match rows {
            8 => pv_block::<8>(vh, sc, op, i, tk, tp, width),
            7 => pv_block::<7>(vh, sc, op, i, tk, tp, width),
            6 => pv_block::<6>(vh, sc, op, i, tk, tp, width),
            5 => pv_block::<5>(vh, sc, op, i, tk, tp, width),
            4 => pv_block::<4>(vh, sc, op, i, tk, tp, width),
            3 => pv_block::<3>(vh, sc, op, i, tk, tp, width),
            2 => pv_block::<2>(vh, sc, op, i, tk, tp, width),
            _ => pv_block::<1>(vh, sc, op, i, tk, tp, width),
        }
        i += rows;
    }
}

/// The attention of 32-wide heads in AVX-512 (`attention`'s function; 3941823's AVX2 kernel took 109 us a
/// conversion of 30 frames over 6 layers, 3 us a head): per head the keys transposed (32, T in 16s) and the values
/// and scaled queries copied, the scores S as up to 8 queries x 16 keys of sums in registers along the head (the
/// same fused multiply-adds in the same order as the AVX2 kernel), the bias and the softmax 16 keys at a time (the
/// row's tail by masks), then P v as up to 8 queries x 32 values along the keys.
///
/// # Safety
/// The CPU has AVX-512 F, AVX2 and FMA; the slices are shaped as `attention` reads them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention_avx512_32(
    q: &[f32],
    q_stride: usize,
    q_off: usize,
    k: &[f32],
    k_stride: usize,
    k_off: usize,
    v: &[f32],
    v_stride: usize,
    v_off: usize,
    tq: usize,
    tk: usize,
    heads: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    s: &mut AttentionScratch,
) {
    assert!(out.len() >= tq * heads * 32);
    if let Some(b) = bias {
        assert!(b.len() >= heads * tq * tk);
    }
    for h in 0..heads {
        attention_head_avx512_32(
            q,
            q_stride,
            q_off,
            k,
            k_stride,
            k_off,
            v,
            v_stride,
            v_off,
            tq,
            tk,
            heads,
            h,
            bias,
            out.as_mut_ptr(),
            s,
        );
    }
}

/// Register-resident softmax for `B` 16-float vectors (`tp == B * 16`, up to 64 keys): single load + single store.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn softmax16_reg<const B: usize>(row: *mut f32, tail: u16, b: *const f32) {
    use std::arch::x86_64::*;
    let mut xs = [_mm512_setzero_ps(); B];
    let mut m = _mm512_set1_ps(f32::NEG_INFINITY);
    for c in 0..B {
        let mask: __mmask16 = if c + 1 < B { 0xFFFF } else { tail };
        let mut x = _mm512_maskz_loadu_ps(mask, row.add(c * 16));
        if !b.is_null() {
            x = _mm512_add_ps(x, _mm512_maskz_loadu_ps(mask, b.add(c * 16)));
        }
        xs[c] = x;
        m = _mm512_mask_max_ps(m, mask, x, m);
    }
    let vm = _mm512_set1_ps(_mm512_reduce_max_ps(m));
    let mut sum = _mm512_setzero_ps();
    for c in 0..B {
        let mask: __mmask16 = if c + 1 < B { 0xFFFF } else { tail };
        let e = _mm512_maskz_mov_ps(
            mask,
            crate::pipeline::lse::exp16_le0(_mm512_sub_ps(xs[c], vm)),
        );
        xs[c] = e;
        sum = _mm512_add_ps(sum, e);
    }
    let inv = _mm512_set1_ps(1.0 / _mm512_reduce_add_ps(sum));
    for c in 0..B {
        _mm512_storeu_ps(row.add(c * 16), _mm512_mul_ps(xs[c], inv));
    }
}

/// A row of scores (`tp` floats, the first `tk` the keys', `tail` the last 16's lanes among them) plus the bias row
/// `b` (tk floats, or null) turned to its softmax over the keys, the padding zero.
///
/// # Safety
/// As `attention_avx512_32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn softmax16(row: *mut f32, tp: usize, tk: usize, tail: u16, b: *const f32) {
    match tp {
        16 => return softmax16_reg::<1>(row, tail, b),
        32 => return softmax16_reg::<2>(row, tail, b),
        48 => return softmax16_reg::<3>(row, tail, b),
        64 => return softmax16_reg::<4>(row, tail, b),
        _ => {}
    }
    use std::arch::x86_64::*;
    let mut m = _mm512_set1_ps(f32::NEG_INFINITY);
    for jb in (0..tp).step_by(16) {
        let mask = if jb + 16 <= tk { 0xFFFF } else { tail };
        let mut x = _mm512_maskz_loadu_ps(mask, row.add(jb));
        if !b.is_null() {
            x = _mm512_add_ps(x, _mm512_maskz_loadu_ps(mask, b.add(jb)));
        }
        _mm512_storeu_ps(row.add(jb), x);
        m = _mm512_mask_max_ps(m, mask, x, m);
    }
    let vm = _mm512_set1_ps(_mm512_reduce_max_ps(m));
    let mut sum = _mm512_setzero_ps();
    for jb in (0..tp).step_by(16) {
        let mask = if jb + 16 <= tk { 0xFFFF } else { tail };
        let e = _mm512_maskz_mov_ps(
            mask,
            crate::pipeline::lse::exp16_le0(_mm512_sub_ps(_mm512_loadu_ps(row.add(jb)), vm)),
        );
        _mm512_storeu_ps(row.add(jb), e);
        sum = _mm512_add_ps(sum, e);
    }
    let inv = _mm512_set1_ps(1.0 / _mm512_reduce_add_ps(sum));
    for jb in (0..tp).step_by(16) {
        _mm512_storeu_ps(
            row.add(jb),
            _mm512_mul_ps(_mm512_loadu_ps(row.add(jb)), inv),
        );
    }
}

/// The AR step's cross-attention of one 32-wide head (`ar_native`; 3941823: 2 us a hypothesis, the frames' loops 30
/// wide with scalar tails): `rows` queries (q's rows `q_stride` apart from column `q_off`) against the encoder's
/// frames, their keys `kt` transposed (32, `tp` = frames in 16s, zero past the frames) and values `v` (frames, 32), the
/// outputs into `out`'s rows `width` apart; `qh` and `scores` are scratch. The encoder's own blocks: the same sums in
/// the same order as its attention.
///
/// # Safety
/// The CPU has AVX-512 F, AVX2 and FMA; the slices are shaped as said; `out` holds the rows' 32 outputs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn cross_rows_avx512_32(
    q: &[f32],
    q_stride: usize,
    q_off: usize,
    rows: usize,
    kt: &[f32],
    tp: usize,
    v: &[f32],
    tk: usize,
    out: *mut f32,
    width: usize,
    qh: &mut Vec<f32>,
    scores: &mut Vec<f32>,
) {
    const DH: usize = 32;
    assert!(kt.len() >= DH * tp && v.len() >= tk * DH && tp >= tk && tp % 16 == 0 && tk > 0);
    let scale = 1.0 / (DH as f32).sqrt();
    qh.resize(rows * DH, 0.0);
    for i in 0..rows {
        for (o, &qv) in qh[i * DH..(i + 1) * DH]
            .iter_mut()
            .zip(&q[i * q_stride + q_off..i * q_stride + q_off + DH])
        {
            *o = qv * scale;
        }
    }
    scores.resize(rows * tp, 0.0);
    let (ktp, qp, sc) = (kt.as_ptr(), qh.as_ptr(), scores.as_mut_ptr());
    let tail: u16 = if tk % 16 == 0 {
        0xFFFF
    } else {
        (1u16 << (tk % 16)) - 1
    };
    let mut i = 0;
    while i < rows {
        let r = (rows - i).min(8);
        match r {
            8 => scores_block::<8>(ktp, qp, sc, i, tp),
            7 => scores_block::<7>(ktp, qp, sc, i, tp),
            6 => scores_block::<6>(ktp, qp, sc, i, tp),
            5 => scores_block::<5>(ktp, qp, sc, i, tp),
            4 => scores_block::<4>(ktp, qp, sc, i, tp),
            3 => scores_block::<3>(ktp, qp, sc, i, tp),
            2 => scores_block::<2>(ktp, qp, sc, i, tp),
            _ => scores_block::<1>(ktp, qp, sc, i, tp),
        }
        i += r;
    }
    for i in 0..rows {
        softmax16(sc.add(i * tp), tp, tk, tail, std::ptr::null());
    }
    let (vp, sc) = (v.as_ptr(), scores.as_ptr());
    let mut i = 0;
    while i < rows {
        let r = (rows - i).min(8);
        match r {
            8 => pv_block::<8>(vp, sc, out, i, tk, tp, width),
            7 => pv_block::<7>(vp, sc, out, i, tk, tp, width),
            6 => pv_block::<6>(vp, sc, out, i, tk, tp, width),
            5 => pv_block::<5>(vp, sc, out, i, tk, tp, width),
            4 => pv_block::<4>(vp, sc, out, i, tk, tp, width),
            3 => pv_block::<3>(vp, sc, out, i, tk, tp, width),
            2 => pv_block::<2>(vp, sc, out, i, tk, tp, width),
            _ => pv_block::<1>(vp, sc, out, i, tk, tp, width),
        }
        i += r;
    }
}

/// Scores of queries i..i + R against every 16 keys: sums of q[c] k[c] along the head in R x 1 registers.
///
/// # Safety
/// As `attention_avx512_32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn scores_block<const R: usize>(
    kt: *const f32,
    qh: *const f32,
    sc: *mut f32,
    i: usize,
    tp: usize,
) {
    use std::arch::x86_64::*;
    const DH: usize = 32;
    for jb in (0..tp).step_by(16) {
        let mut acc = [_mm512_setzero_ps(); R];
        for c in 0..DH {
            let kv = _mm512_loadu_ps(kt.add(c * tp + jb));
            for (r, a) in acc.iter_mut().enumerate() {
                *a = _mm512_fmadd_ps(_mm512_set1_ps(*qh.add((i + r) * DH + c)), kv, *a);
            }
        }
        for (r, a) in acc.iter().enumerate() {
            _mm512_storeu_ps(sc.add((i + r) * tp + jb), *a);
        }
    }
}

/// Outputs of queries i..i + R (32 values each, `op` at the head's column, rows `width` apart): their weights times
/// the values, summed along the keys in R x 2 registers.
///
/// # Safety
/// As `attention_avx512_32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn pv_block<const R: usize>(
    vh: *const f32,
    sc: *const f32,
    op: *mut f32,
    i: usize,
    tk: usize,
    tp: usize,
    width: usize,
) {
    use std::arch::x86_64::*;
    let mut acc = [[_mm512_setzero_ps(); 2]; R];
    for j in 0..tk {
        let (v0, v1) = (
            _mm512_loadu_ps(vh.add(j * 32)),
            _mm512_loadu_ps(vh.add(j * 32 + 16)),
        );
        for (r, a) in acc.iter_mut().enumerate() {
            let p = _mm512_set1_ps(*sc.add((i + r) * tp + j));
            a[0] = _mm512_fmadd_ps(p, v0, a[0]);
            a[1] = _mm512_fmadd_ps(p, v1, a[1]);
        }
    }
    for (r, a) in acc.iter().enumerate() {
        _mm512_storeu_ps(op.add((i + r) * width), a[0]);
        _mm512_storeu_ps(op.add((i + r) * width + 16), a[1]);
    }
}

/// The attention of 32-wide heads in AVX2 + FMA (`attention`'s function): per head, the scores S = (q / sqrt(32))
/// k^T as 4 queries x 8 keys of sums in registers along the head, the bias and the softmax per query row, then P v as
/// 2 queries x 32 values in registers along the keys.
///
/// # Safety
/// The CPU has AVX2 and FMA; the slices are shaped as `attention` reads them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention_avx2_32(
    q: &[f32],
    q_stride: usize,
    q_off: usize,
    k: &[f32],
    k_stride: usize,
    k_off: usize,
    v: &[f32],
    v_stride: usize,
    v_off: usize,
    tq: usize,
    tk: usize,
    heads: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    s: &mut AttentionScratch,
) {
    use std::arch::x86_64::*;
    const DH: usize = 32;
    let scale = 1.0 / (DH as f32).sqrt();
    let width = heads * DH;
    let tp = tk.div_ceil(8) * 8;
    s.kt.clear();
    s.kt.resize(DH * tp, 0.0);
    s.vh.resize(tk * DH, 0.0);
    s.qh.resize(tq * DH, 0.0);
    s.scores.resize(tq * tp, 0.0);
    assert!(out.len() >= tq * width);
    for h in 0..heads {
        for j in 0..tk {
            let kr = &k[j * k_stride + k_off + h * DH..j * k_stride + k_off + (h + 1) * DH];
            for (c, &kv) in kr.iter().enumerate() {
                s.kt[c * tp + j] = kv;
            }
            s.vh[j * DH..(j + 1) * DH].copy_from_slice(
                &v[j * v_stride + v_off + h * DH..j * v_stride + v_off + (h + 1) * DH],
            );
        }
        for i in 0..tq {
            let qr = &q[i * q_stride + q_off + h * DH..i * q_stride + q_off + (h + 1) * DH];
            for (o, &qv) in s.qh[i * DH..(i + 1) * DH].iter_mut().zip(qr) {
                *o = qv * scale;
            }
        }
        // S: 4 queries x 8 keys a block (the queries' tail one at a time)
        let (kt, qh, sc) = (s.kt.as_ptr(), s.qh.as_ptr(), s.scores.as_mut_ptr());
        let mut i = 0;
        while i < tq {
            let rows = if tq - i >= 4 { 4 } else { 1 };
            for jb in (0..tp).step_by(8) {
                let mut acc = [_mm256_setzero_ps(); 4];
                for c in 0..DH {
                    let kv = _mm256_loadu_ps(kt.add(c * tp + jb));
                    if rows == 4 {
                        acc[0] = _mm256_fmadd_ps(_mm256_set1_ps(*qh.add(i * DH + c)), kv, acc[0]);
                        acc[1] =
                            _mm256_fmadd_ps(_mm256_set1_ps(*qh.add((i + 1) * DH + c)), kv, acc[1]);
                        acc[2] =
                            _mm256_fmadd_ps(_mm256_set1_ps(*qh.add((i + 2) * DH + c)), kv, acc[2]);
                        acc[3] =
                            _mm256_fmadd_ps(_mm256_set1_ps(*qh.add((i + 3) * DH + c)), kv, acc[3]);
                    } else {
                        acc[0] = _mm256_fmadd_ps(_mm256_set1_ps(*qh.add(i * DH + c)), kv, acc[0]);
                    }
                }
                for (r, a) in acc.iter().take(rows).enumerate() {
                    _mm256_storeu_ps(sc.add((i + r) * tp + jb), *a);
                }
            }
            i += rows;
        }
        // the bias and the softmax over each query's tk keys
        for i in 0..tq {
            let row = &mut s.scores[i * tp..i * tp + tk];
            if let Some(b) = bias {
                for (r, &bv) in row
                    .iter_mut()
                    .zip(&b[(h * tq + i) * tk..(h * tq + i + 1) * tk])
                {
                    *r += bv;
                }
            }
            let m = row_max(row);
            for r in row.iter_mut() {
                *r = exp(*r - m);
            }
            let inv = 1.0 / lane_sum(row);
            for r in row.iter_mut() {
                *r *= inv;
            }
        }
        // P v: 2 queries x 32 values a block
        let (vh, sc, op) = (s.vh.as_ptr(), s.scores.as_ptr(), out.as_mut_ptr());
        let mut i = 0;
        while i < tq {
            let rows = if tq - i >= 2 { 2 } else { 1 };
            let mut a0 = [_mm256_setzero_ps(); 4];
            let mut a1 = [_mm256_setzero_ps(); 4];
            for j in 0..tk {
                let vp = vh.add(j * DH);
                let vr = [
                    _mm256_loadu_ps(vp),
                    _mm256_loadu_ps(vp.add(8)),
                    _mm256_loadu_ps(vp.add(16)),
                    _mm256_loadu_ps(vp.add(24)),
                ];
                let p0 = _mm256_set1_ps(*sc.add(i * tp + j));
                for x in 0..4 {
                    a0[x] = _mm256_fmadd_ps(p0, vr[x], a0[x]);
                }
                if rows == 2 {
                    let p1 = _mm256_set1_ps(*sc.add((i + 1) * tp + j));
                    for x in 0..4 {
                        a1[x] = _mm256_fmadd_ps(p1, vr[x], a1[x]);
                    }
                }
            }
            for x in 0..4 {
                _mm256_storeu_ps(op.add(i * width + h * DH + 8 * x), a0[x]);
                if rows == 2 {
                    _mm256_storeu_ps(op.add((i + 1) * width + h * DH + 8 * x), a1[x]);
                }
            }
            i += rows;
        }
    }
}

/// Multi-head attention (com.microsoft.MultiHeadAttention on one row, no padding): for each head h, query frame i
/// and key frame j, softmax_j(q_i . k_j / sqrt(dh) + bias[h][i][j]) and the weighted sum of the v_j, into out (tq, heads
/// x dh). q, k and v are read from rows of `*_stride` floats at column `*_off` (the packed projections in place). Per
/// head the keys are transposed once, so a query's scores are multiply-adds along the key frames, and the values
/// copied together; the softmax's exponentials are `lse::exp`.
#[allow(clippy::too_many_arguments)]
fn attention(
    q: &[f32],
    q_stride: usize,
    q_off: usize,
    k: &[f32],
    k_stride: usize,
    k_off: usize,
    v: &[f32],
    v_stride: usize,
    v_off: usize,
    tq: usize,
    tk: usize,
    heads: usize,
    dh: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    s: &mut AttentionScratch,
) {
    #[cfg(target_arch = "x86_64")]
    if dh == 32 && crate::pipeline::lse::avx512f() && avx2() {
        // SAFETY: the CPU has AVX-512 F, AVX2 and FMA; the slices as the callers shape them
        return unsafe {
            attention_avx512_32(
                q, q_stride, q_off, k, k_stride, k_off, v, v_stride, v_off, tq, tk, heads, bias,
                out, s,
            )
        };
    }
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: the CPU has the features (`avx2`); the slices as the callers shape them
        return unsafe {
            if dh == 32 {
                attention_avx2_32(
                    q, q_stride, q_off, k, k_stride, k_off, v, v_stride, v_off, tq, tk, heads,
                    bias, out, s,
                )
            } else {
                attention_avx2(
                    q, q_stride, q_off, k, k_stride, k_off, v, v_stride, v_off, tq, tk, heads, dh,
                    bias, out, s,
                )
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::avx() {
        // SAFETY: the CPU has AVX; the slices as the callers shape them
        return unsafe {
            attention_avx1(
                q, q_stride, q_off, k, k_stride, k_off, v, v_stride, v_off, tq, tk, heads, dh,
                bias, out, s,
            )
        };
    }
    attention_body(
        q, q_stride, q_off, k, k_stride, k_off, v, v_stride, v_off, tq, tk, heads, dh, bias, out, s,
    )
}

/// The AVX level's build of the plain attention (no AVX2 or FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention_avx1(
    q: &[f32],
    q_stride: usize,
    q_off: usize,
    k: &[f32],
    k_stride: usize,
    k_off: usize,
    v: &[f32],
    v_stride: usize,
    v_off: usize,
    tq: usize,
    tk: usize,
    heads: usize,
    dh: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    s: &mut AttentionScratch,
) {
    attention_body(
        q, q_stride, q_off, k, k_stride, k_off, v, v_stride, v_off, tq, tk, heads, dh, bias, out, s,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention_avx2(
    q: &[f32],
    q_stride: usize,
    q_off: usize,
    k: &[f32],
    k_stride: usize,
    k_off: usize,
    v: &[f32],
    v_stride: usize,
    v_off: usize,
    tq: usize,
    tk: usize,
    heads: usize,
    dh: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    s: &mut AttentionScratch,
) {
    attention_body(
        q, q_stride, q_off, k, k_stride, k_off, v, v_stride, v_off, tq, tk, heads, dh, bias, out, s,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn attention_body(
    q: &[f32],
    q_stride: usize,
    q_off: usize,
    k: &[f32],
    k_stride: usize,
    k_off: usize,
    v: &[f32],
    v_stride: usize,
    v_off: usize,
    tq: usize,
    tk: usize,
    heads: usize,
    dh: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    s: &mut AttentionScratch,
) {
    let scale = 1.0 / (dh as f32).sqrt();
    let width = heads * dh;
    s.kt.resize(dh * tk, 0.0);
    s.vh.resize(tk * dh, 0.0);
    s.scores.resize(tk, 0.0);
    for h in 0..heads {
        for j in 0..tk {
            let kr = &k[j * k_stride + k_off + h * dh..j * k_stride + k_off + (h + 1) * dh];
            for (c, &kv) in kr.iter().enumerate() {
                s.kt[c * tk + j] = kv;
            }
            s.vh[j * dh..(j + 1) * dh].copy_from_slice(
                &v[j * v_stride + v_off + h * dh..j * v_stride + v_off + (h + 1) * dh],
            );
        }
        for i in 0..tq {
            let row = &mut s.scores[..tk];
            match bias {
                Some(b) => row.copy_from_slice(&b[(h * tq + i) * tk..(h * tq + i + 1) * tk]),
                None => row.fill(0.0),
            }
            let qi = &q[i * q_stride + q_off + h * dh..i * q_stride + q_off + (h + 1) * dh];
            for (c, &qv) in qi.iter().enumerate() {
                let qc = qv * scale;
                for (r, &kv) in row.iter_mut().zip(&s.kt[c * tk..(c + 1) * tk]) {
                    *r += qc * kv;
                }
            }
            let m = row_max(row);
            for r in row.iter_mut() {
                *r = exp(*r - m);
            }
            let inv = 1.0 / lane_sum(row);
            let o = &mut out[i * width + h * dh..i * width + (h + 1) * dh];
            o.fill(0.0);
            for (j, &p) in row.iter().enumerate() {
                let p = p * inv;
                for (ov, &vv) in o.iter_mut().zip(&s.vh[j * dh..(j + 1) * dh]) {
                    *ov += p * vv;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_is_the_reference_generator() {
        // SplitMix64's first outputs from seed 0 (state += gamma before each mix)
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(splitmix64(0x9E37_79B9_7F4A_7C15), 0x6E78_9E6A_A1B9_65F4);
    }

    #[test]
    fn quantize_tensor_is_dynamic_quantize_linear() {
        // range [-1, 3]: scale 4 / 255, zero point round(255 / 4) = 64 (63.75)
        let x = [-1.0f32, 0.0, 3.0, 1.0, 0.5];
        let mut q = Vec::new();
        let (s, z) = quantize_tensor(&x, &mut q);
        assert_eq!((s, z), (4.0 / 255.0, 64));
        assert_eq!(q[1], 64);
        assert_eq!(q[2], 255);
        assert_eq!(q[0], 0);
        for (&v, &c) in x.iter().zip(&q) {
            assert!(((c as i32 - z) as f32 * s - v).abs() <= s / 2.0 + 1e-6);
        }
        // all positive: the range widened to 0, zero point 0
        let (s, z) = quantize_tensor(&[2.0, 0.5], &mut q);
        assert_eq!((s, z), (2.0 / 255.0, 0));
        assert_eq!(q, [255, 64]); // 0.5 / (2 / 255) = 63.75
                                  // scale 1: 2.5 and 3.5 tie, to even
        quantize_tensor(&[2.5, 3.5, 255.0], &mut q);
        assert_eq!(q, [2, 4, 255]);
    }

    /// lse::exp (the softmax's and the sigmoid's) within 3e-7 of e^x (relative) over its range, and clamped outside
    /// it; the sigmoid from it.
    #[test]
    fn exp_is_exp() {
        let mut x = -87.0f64;
        while x <= 88.0 {
            let (got, want) = (exp(x as f32) as f64, (x as f32 as f64).exp());
            assert!(
                ((got - want) / want).abs() < 3e-7,
                "e^{x}: {got} against {want}"
            );
            x += 0.0137;
        }
        assert_eq!(exp(-200.0), exp(-87.3));
        assert_eq!(exp(0.0), 1.0);
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7 && (sigmoid(3.0) - 0.952_574_1).abs() < 1e-6);
    }

    /// The attention against a plain f64 one with a bias, on the CPU's path and the plain one.
    #[test]
    fn attention_matches_f64() {
        let (t, heads, dh) = (5usize, 2usize, 4usize);
        let d = heads * dh;
        let mut seed = 7u64;
        let mut rnd = || {
            seed = splitmix64(seed);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let qkv: Vec<f32> = (0..t * 3 * d).map(|_| rnd()).collect();
        let bias: Vec<f32> = (0..heads * t * t).map(|_| rnd()).collect();
        let mut out = vec![0f32; t * d];
        let mut plain = vec![0f32; t * d];
        let mut scratch = AttentionScratch::default();
        attention(
            &qkv,
            3 * d,
            0,
            &qkv,
            3 * d,
            d,
            &qkv,
            3 * d,
            2 * d,
            t,
            t,
            heads,
            dh,
            Some(&bias),
            &mut out,
            &mut scratch,
        );
        attention_body(
            &qkv,
            3 * d,
            0,
            &qkv,
            3 * d,
            d,
            &qkv,
            3 * d,
            2 * d,
            t,
            t,
            heads,
            dh,
            Some(&bias),
            &mut plain,
            &mut scratch,
        );
        for (a, b) in out.iter().zip(&plain) {
            assert!((a - b).abs() < 1e-6);
        }
        for h in 0..heads {
            for i in 0..t {
                let sc: Vec<f64> = (0..t)
                    .map(|j| {
                        (0..dh)
                            .map(|c| {
                                qkv[i * 3 * d + h * dh + c] as f64
                                    * qkv[j * 3 * d + d + h * dh + c] as f64
                            })
                            .sum::<f64>()
                            / (dh as f64).sqrt()
                            + bias[(h * t + i) * t + j] as f64
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = sc.iter().map(|s| (s - m).exp()).sum();
                for c in 0..dh {
                    let want: f64 = (0..t)
                        .map(|j| (sc[j] - m).exp() / z * qkv[j * 3 * d + 2 * d + h * dh + c] as f64)
                        .sum();
                    assert!((out[i * d + h * dh + c] as f64 - want).abs() < 1e-5);
                }
            }
        }
    }

    /// 32-wide heads (the AVX2 kernel when the CPU has it) against the plain path: self-attention on packed q / k / v
    /// with a bias, and cross-attention from other rows without, lengths not in 8s.
    #[test]
    fn attention_32_matches_the_plain_one() {
        let (heads, dh) = (3usize, 32usize);
        let d = heads * dh;
        let mut seed = 11u64;
        let mut rnd = || {
            seed = splitmix64(seed);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for (tq, tk) in [
            (13usize, 13usize),
            (5, 5),
            (1, 1),
            (9, 9),
            (30, 30),
            (33, 33),
            (16, 16),
            (17, 17),
        ] {
            let qkv: Vec<f32> = (0..tk * 3 * d).map(|_| rnd()).collect();
            let bias: Vec<f32> = (0..heads * tq * tk).map(|_| rnd()).collect();
            let (mut a, mut b) = (vec![0f32; tq * d], vec![0f32; tq * d]);
            let mut s = AttentionScratch::default();
            attention(
                &qkv,
                3 * d,
                0,
                &qkv,
                3 * d,
                d,
                &qkv,
                3 * d,
                2 * d,
                tq,
                tk,
                heads,
                dh,
                Some(&bias),
                &mut a,
                &mut s,
            );
            attention_body(
                &qkv,
                3 * d,
                0,
                &qkv,
                3 * d,
                d,
                &qkv,
                3 * d,
                2 * d,
                tq,
                tk,
                heads,
                dh,
                Some(&bias),
                &mut b,
                &mut s,
            );
            assert!(
                a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5),
                "self {tq}"
            );
            // the AVX2 kernel too, where the CPU's path is the AVX-512 one
            #[cfg(target_arch = "x86_64")]
            if avx2() {
                let mut c = vec![0f32; tq * d];
                // SAFETY: the CPU has AVX2 and FMA
                unsafe {
                    attention_avx2_32(
                        &qkv,
                        3 * d,
                        0,
                        &qkv,
                        3 * d,
                        d,
                        &qkv,
                        3 * d,
                        2 * d,
                        tq,
                        tk,
                        heads,
                        Some(&bias),
                        &mut c,
                        &mut s,
                    )
                };
                assert!(
                    c.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5),
                    "self {tq}, AVX2"
                );
            }
            // cross: queries (tq, d), keys and values (tk, 4d) at columns 2d and 3d
            let q: Vec<f32> = (0..tq * d).map(|_| rnd()).collect();
            let kv: Vec<f32> = (0..tk * 4 * d).map(|_| rnd()).collect();
            attention(
                &q,
                d,
                0,
                &kv,
                4 * d,
                2 * d,
                &kv,
                4 * d,
                3 * d,
                tq,
                tk,
                heads,
                dh,
                None,
                &mut a,
                &mut s,
            );
            attention_body(
                &q,
                d,
                0,
                &kv,
                4 * d,
                2 * d,
                &kv,
                4 * d,
                3 * d,
                tq,
                tk,
                heads,
                dh,
                None,
                &mut b,
                &mut s,
            );
            assert!(
                a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5),
                "cross {tq}"
            );
        }
    }

    /// The PLE rows against the hash spelled out (u128 products), with a window reaching before the row's start.
    #[test]
    fn ple_rows_follow_the_hash() {
        let c = PleConfig {
            dim: 2,
            finalize: true,
            orders: vec![2, 3],
            table_sizes: vec![7, 11],
            row_offsets: vec![0, 7],
            multipliers: vec![
                vec![0, 0x9E37_79B9_7F4A_7C15 | 1, 0xD1B5_4A32_D192_ED03],
                vec![3, 0xFFFF_FFFF_FFFF_FFFF, 12345],
            ],
            salts: vec![0xABCD, u64::MAX],
            rows: 18,
            scope: None,
            lowbit: None,
            readout: None,
            heads: None,
        };
        let ple = Ple {
            table: PleTable::Table8(Table8 {
                q: Table8Data::U8(vec![0; 36]),
                zero: 0,
                scale: 1.0,
                cols: 2,
            }),
            gates: Vec::new(),
            projs: Vec::new(),
            max_order: 3,
            reading_only: false,
            group: 2,
            width: 2,
            c: c.clone(),
        };
        let ids = [5u64, 9, 7, 3];
        let mut rows = Vec::new();
        ple.rows(&ids, &mut rows);
        for t in 0..ids.len() {
            for s in 0..2 {
                let order = c.orders[s];
                let mut mixed = 0u64;
                for back in 0..order {
                    // the token `back` frames before t multiplies the window's column 2 - back
                    let tok = if t >= back { ids[t - back] } else { PLE_BOS };
                    let m = c.multipliers[s][2 - back];
                    mixed ^= ((tok as u128 * m as u128) & u64::MAX as u128) as u64;
                }
                let mixed = splitmix64(mixed ^ c.salts[s]);
                assert_eq!(
                    rows[t * 2 + s],
                    (mixed % c.table_sizes[s] + c.row_offsets[s]) as usize,
                    "frame {t} slot {s}"
                );
            }
        }
    }

    #[test]
    fn tables_dequantize_as_dequantize_linear() {
        let mut w = Weights::default();
        w.0.insert(
            "t.q".into(),
            Weight::U8(vec![0, 128, 255, 10].into(), vec![2, 2]),
        );
        w.0.insert("t.zero".into(), Weight::U8(vec![128].into(), vec![1]));
        w.0.insert("t.scale".into(), Weight::F32(vec![0.5], vec![1]));
        let t = Table8::load(&w, "t", 2, 2).unwrap();
        let mut row = [0f32; 2];
        t.row(0, &mut row);
        assert_eq!(row, [-64.0, 0.0]);
        t.add_row(1, &mut row);
        assert_eq!(row, [-64.0 + 63.5, -59.0]);
        assert!(Table8::load(&w, "t", 4, 1).is_err());
    }

    #[test]
    fn lowbit_ple_table_4bit_log8_decodes_rows() {
        let mut w = Weights::default();
        // 2 rows, dim=4, bits=4 -> row_bytes=2; 2 slots, 16 levels
        // row 0: codes [1, 2, 3, 4] -> bytes [0x21, 0x43], scale byte 192 -> 2^0 = 1.0
        // row 1: codes [0, 15, 5, 10] -> bytes [0xf0, 0xa5], scale byte 200 -> 2^1 = 2.0
        w.0.insert(
            "ple.table.codes".into(),
            Weight::U8(vec![0x21, 0x43, 0xf0, 0xa5].into(), vec![2, 2]),
        );
        w.0.insert(
            "ple.table.scales".into(),
            Weight::U8(vec![192, 200].into(), vec![2]),
        );
        let mut cb = vec![0.0f32; 32];
        for i in 0..16 {
            cb[i] = i as f32 * 0.5;
            cb[16 + i] = -(i as f32);
        }
        w.0.insert("ple.table.codebooks".into(), Weight::F32(cb, vec![2, 16]));
        let lc = PleLowBitConfig {
            bits: 4,
            scale_bits: 8,
        };
        let tbl = LowBitPleTable::load(&w, 2, 4, 2, &lc).unwrap();
        let mut out = [0.0f32; 4];
        tbl.row(0, 0, &mut out);
        assert_eq!(out, [0.5, 1.0, 1.5, 2.0]);
        tbl.add_row(1, 1, &mut out);
        assert_eq!(out, [0.5, 1.0 - 30.0, 1.5 - 10.0, 2.0 - 20.0]);
    }
}
