use std::path::Path;
use std::sync::{Mutex, PoisonError};

use anyhow::{ensure, Context, Result};

use super::workers::Workers;
use crate::group_q::{GroupScratch, GroupWeights};
use crate::moe_op::{detect_isa, Isa};
use crate::pipeline::ar_native::{map, parse_safetensors, LinScratch, Linear8, Weights};

pub const FORMAT: &str = "setsuna-ja2en-v1";

#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub vocab: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub enc_layers: usize,
    pub dec_layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub dec_kv_heads: usize,
    pub enc_kv_heads: usize,
    pub cross_kv_heads: usize,
    pub max_src_len: usize,
    pub max_tgt_len: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub logit_softcap: f32,
    pub experts: usize,
    pub top_k: usize,
    pub enc_top_k: usize,
    pub expert_d_ff: usize,
    pub shared_d_ff: usize,
    pub enc_first_dense: usize,
    pub dec_first_dense: usize,
    pub routed_scaling: f32,
    pub ple_dim: usize,
    pub group: usize,
    #[serde(default)]
    pub expert_group: Option<usize>,
    pub pad_id: u32,
    pub bos_id: u32,
    pub eos_id: u32,
}

struct Table {
    offset: usize,
    scale: Vec<f32>,
    zero: Vec<f32>,
    rows: usize,
    dim: usize,
    g: usize,
}

impl Table {
    fn load(
        w: &Weights,
        base: &[u8],
        name: &str,
        rows: usize,
        dim: usize,
        g: usize,
    ) -> Result<Self> {
        let (codes, shape) = w.u8_any(&format!("{name}.q4"))?;
        ensure!(shape == [rows, dim / 2], "{name}.q4 is {shape:?}");
        let offset = codes.as_ptr() as usize - base.as_ptr() as usize;
        let groups = [rows, dim / g];
        Ok(Self {
            offset,
            scale: w.f32(&format!("{name}.scale"), &groups)?.to_vec(),
            zero: w.f32(&format!("{name}.zero"), &groups)?.to_vec(),
            rows,
            dim,
            g,
        })
    }

    fn row(&self, base: &[u8], r: usize, out: &mut [f32]) {
        let r = r.min(self.rows - 1);
        let bytes = &base[self.offset + r * self.dim / 2..self.offset + (r + 1) * self.dim / 2];
        let groups = self.dim / self.g;
        for (i, o) in out.iter_mut().enumerate().take(self.dim) {
            let b = bytes[i / 2];
            let c = if i.is_multiple_of(2) {
                b & 0x0f
            } else {
                b >> 4
            };
            let gi = r * groups + i / self.g;
            *o = self.scale[gi] * (f32::from(c) - self.zero[gi]);
        }
    }
}

struct ProductTable {
    offset: usize,
    books: Vec<f32>,
    rows: usize,
    subs: usize,
    sub: usize,
    pad: usize,
}

impl ProductTable {
    fn load(
        w: &Weights,
        base: &[u8],
        name: &str,
        rows: usize,
        dim: usize,
        pad: usize,
    ) -> Result<Self> {
        let (codes, shape) = w.u8_any(&format!("{name}.pq_codes"))?;
        ensure!(
            shape.len() == 2 && shape[0] == rows && shape[1] > 0 && dim.is_multiple_of(shape[1]),
            "{name}.pq_codes is {shape:?}"
        );
        let (subs, sub) = (shape[1], dim / shape[1]);
        let offset = codes.as_ptr() as usize - base.as_ptr() as usize;
        Ok(Self {
            offset,
            books: w
                .f32(&format!("{name}.pq_codebooks"), &[subs, 256, sub])?
                .to_vec(),
            rows,
            subs,
            sub,
            pad,
        })
    }

    fn row(&self, base: &[u8], r: usize, out: &mut [f32]) {
        let r = r.min(self.rows - 1);
        let out = &mut out[..self.subs * self.sub];
        if r == self.pad {
            out.fill(0.0);
            return;
        }
        let codes = &base[self.offset + r * self.subs..self.offset + (r + 1) * self.subs];
        for ((s, &c), o) in codes.iter().enumerate().zip(out.chunks_exact_mut(self.sub)) {
            let at = (s * 256 + usize::from(c)) * self.sub;
            o.copy_from_slice(&self.books[at..at + self.sub]);
        }
    }
}

enum PleTable {
    Uniform(Table),
    Product(ProductTable),
}

impl PleTable {
    fn load(w: &Weights, base: &[u8], c: &Config, g: usize) -> Result<Self> {
        let (name, dim) = ("enc_ple_bank.table", c.enc_layers * c.ple_dim);
        let rows = c.vocab;
        Ok(if w.0.contains_key(&format!("{name}.pq_codes")) {
            Self::Product(ProductTable::load(
                w,
                base,
                name,
                rows,
                dim,
                c.pad_id as usize,
            )?)
        } else {
            Self::Uniform(Table::load(w, base, name, rows, dim, g)?)
        })
    }

    fn row(&self, base: &[u8], r: usize, out: &mut [f32]) {
        match self {
            Self::Uniform(t) => t.row(base, r, out),
            Self::Product(t) => t.row(base, r, out),
        }
    }
}

fn blocked(packed: &[u8], n: usize, k: usize, g: usize) -> Vec<u8> {
    let mut codes = vec![0u8; n * k];
    for (pair, b) in codes.chunks_exact_mut(2).zip(packed) {
        pair[0] = b & 0x0f;
        pair[1] = b >> 4;
    }
    let mut out = vec![0u8; n * k / 2];
    let mut at = 0;
    let mut block = [0u8; 64];
    for gi in 0..k / g {
        for ob in 0..n / 16 {
            for ig in 0..g / 4 {
                let col = gi * g + ig * 4;
                for j in 0..16 {
                    let row = &codes[(ob * 16 + j) * k + col..(ob * 16 + j) * k + col + 4];
                    block[j * 4..j * 4 + 4].copy_from_slice(row);
                }
                for i in 0..32 {
                    out[at + i] = block[i] | (block[i + 32] << 4);
                }
                at += 32;
            }
        }
    }
    out
}

fn blocked2(packed: &[u8], n: usize, k: usize, g: usize) -> Vec<u8> {
    let mut out = vec![0u8; n * k / 4];
    let mut at = 0;
    let mut block = [0u8; 64];
    let code = |row: usize, col: usize| {
        let i = row * k + col;
        (packed[i / 4] >> (2 * (i % 4))) & 3
    };
    for gi in 0..k / g {
        for ob in 0..n / 16 {
            for ig in 0..g / 4 {
                let col = gi * g + ig * 4;
                for j in 0..16 {
                    for t in 0..4 {
                        block[j * 4 + t] = code(ob * 16 + j, col + t);
                    }
                }
                for j in 0..16 {
                    out[at + j] =
                        block[j] | block[j + 16] << 2 | block[j + 32] << 4 | block[j + 48] << 6;
                }
                at += 16;
            }
        }
    }
    out
}

fn experts_of(
    w: &Weights,
    name: &str,
    e: usize,
    n: usize,
    k: usize,
    g: usize,
) -> Result<Vec<GroupWeights>> {
    let two = w.u8_any(&format!("{name}.q2")).ok();
    let (codes, shape, bits) = match two {
        Some((c, s)) => (c, s, 2),
        None => {
            let (c, s) = w.u8_any(&format!("{name}.q4"))?;
            (c, s, 4)
        }
    };
    let per = n * k * bits / 8;
    ensure!(
        shape == [e, n, k * bits / 8],
        "{name}.q{bits} is {shape:?}, expected [{e}, {n}, {}]",
        k * bits / 8
    );
    let scale = w.f32(&format!("{name}.scale"), &[e, n, k / g])?;
    let zero = w.f32(&format!("{name}.zero"), &[e, n, k / g])?;
    let s = n * k / g;
    (0..e)
        .map(|x| {
            let c = &codes[x * per..(x + 1) * per];
            let (sc, z) = (&scale[x * s..(x + 1) * s], &zero[x * s..(x + 1) * s]);
            let made = if bits == 2 {
                GroupWeights::in_place_q2(&blocked2(c, n, k, g), sc, z, n, k, g)
            } else {
                GroupWeights::in_place(&blocked(c, n, k, g), sc, z, n, k, g)
            };
            made.map_err(anyhow::Error::msg)
                .with_context(|| format!("{name} expert {x}"))
        })
        .collect()
}

enum Lin {
    Q4(GroupWeights),
    F(Vec<f32>, usize, usize),
}

impl Lin {
    fn load(w: &Weights, name: &str, n: usize, k: usize, g: usize) -> Result<Self> {
        if let Ok((codes, shape)) = w.u8_any(&format!("{name}.q4")) {
            ensure!(
                shape == [n, k / 2],
                "{name}.q4 is {shape:?}, expected [{n}, {}]",
                k / 2
            );
            let scale = w.f32(&format!("{name}.scale"), &[n, k / g])?;
            let zero = w.f32(&format!("{name}.zero"), &[n, k / g])?;
            return Self::q4(codes, scale, zero, n, k, g).with_context(|| name.to_string());
        }
        Ok(Lin::F(
            w.f32(&format!("{name}.weight"), &[n, k])?.to_vec(),
            n,
            k,
        ))
    }

    fn q4(codes: &[u8], scale: &[f32], zero: &[f32], n: usize, k: usize, g: usize) -> Result<Self> {
        let w = GroupWeights::in_place(&blocked(codes, n, k, g), scale, zero, n, k, g)
            .map_err(anyhow::Error::msg)?;
        Ok(Lin::Q4(w))
    }

    fn n(&self) -> usize {
        match self {
            Lin::Q4(w) => w.n(),
            Lin::F(_, n, _) => *n,
        }
    }

    fn forward_par(&self, x: &[f32], rows: usize, y: &mut Vec<f32>, w: &Workers) {
        let parts = w.threads().min(rows / 8);
        if parts <= 1 {
            let mut s = GroupScratch::default();
            return self.forward(x, rows, y, &mut s);
        }
        let (n, k) = (self.n(), x.len() / rows);
        let per = rows.div_ceil(parts);
        y.clear();
        y.resize(rows * n, 0.0);
        let chunks: Vec<Mutex<&mut [f32]>> = y.chunks_mut(per * n).map(Mutex::new).collect();
        w.run(chunks.len(), &|i| {
            let (r0, r1) = (i * per, ((i + 1) * per).min(rows));
            let mut out = Vec::new();
            let mut s = GroupScratch::default();
            self.forward(&x[r0 * k..r1 * k], r1 - r0, &mut out, &mut s);
            chunks[i]
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .copy_from_slice(&out);
        });
    }

    fn forward(&self, x: &[f32], rows: usize, y: &mut Vec<f32>, s: &mut GroupScratch) {
        y.clear();
        y.resize(rows * self.n(), 0.0);
        match self {
            Lin::Q4(w) => w.forward_bias(x, y, None, s),
            Lin::F(w, n, k) => {
                for r in 0..rows {
                    let xr = &x[r * k..(r + 1) * k];
                    for o in 0..*n {
                        y[r * n + o] = dot(xr, &w[o * k..(o + 1) * k]);
                    }
                }
            }
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    let d = w.len();
    for row in x.chunks_exact_mut(d) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let r = 1.0 / (ms + eps).sqrt();
        for (v, g) in row.iter_mut().zip(w) {
            *v = *v * r * g;
        }
    }
}

fn normed(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut y = x.to_vec();
    rms_norm(&mut y, w, eps);
    y
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn gelu_tanh(x: f32) -> f32 {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
}

fn add_normed(x: &mut [f32], y: &mut [f32], w: &[f32], eps: f32) {
    rms_norm(y, w, eps);
    for (a, b) in x.iter_mut().zip(y.iter()) {
        *a += b;
    }
}

struct Rope {
    cos: Vec<f32>,
    sin: Vec<f32>,
    half: usize,
}

impl Rope {
    fn new(head_dim: usize, positions: usize, theta: f32) -> Self {
        let half = head_dim / 2;
        let mut cos = Vec::with_capacity(positions * half);
        let mut sin = Vec::with_capacity(positions * half);
        for p in 0..positions {
            for i in 0..half {
                let inv = 1.0 / (theta as f64).powf((2 * i) as f64 / head_dim as f64);
                let a = (p as f64 as f32) * (inv as f32);
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
        Self { cos, sin, half }
    }

    fn apply(&self, x: &mut [f32], pos: usize) {
        let (c, s) = (
            &self.cos[pos * self.half..(pos + 1) * self.half],
            &self.sin[pos * self.half..(pos + 1) * self.half],
        );
        for i in 0..self.half {
            let (e, o) = (x[2 * i], x[2 * i + 1]);
            x[2 * i] = e * c[i] - o * s[i];
            x[2 * i + 1] = e * s[i] + o * c[i];
        }
    }
}

struct Attn {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    gate: Lin,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    v_resid: Option<Vec<f32>>,
    heads: usize,
    kv: usize,
    hd: usize,
}

impl Attn {
    fn load(w: &Weights, p: &str, c: &Config, kv: usize, resid: bool) -> Result<Self> {
        let (d, hd, g) = (c.d_model, c.head_dim, c.group);
        let v_resid = if resid {
            Some(
                w.f32(&format!("{p}.v_resid_gate"), &[kv])?
                    .iter()
                    .map(|a| a.tanh())
                    .collect(),
            )
        } else {
            None
        };
        Ok(Self {
            q: Lin::load(w, &format!("{p}.q_proj"), c.heads * hd, d, g)?,
            k: Lin::load(w, &format!("{p}.k_proj"), kv * hd, d, g)?,
            v: Lin::load(w, &format!("{p}.v_proj"), kv * hd, d, g)?,
            o: Lin::load(w, &format!("{p}.o_proj"), d, c.heads * hd, g)?,
            gate: Lin::load(w, &format!("{p}.attn_gate_proj"), c.heads, d, g)?,
            q_norm: w.f32(&format!("{p}.q_norm.weight"), &[hd])?.to_vec(),
            k_norm: w.f32(&format!("{p}.k_norm.weight"), &[hd])?.to_vec(),
            v_resid,
            heads: c.heads,
            kv,
            hd,
        })
    }

    fn mix_v0(&self, v: &mut [f32], v0: Option<&[f32]>) {
        if let (Some(a), Some(v0)) = (&self.v_resid, v0) {
            for (i, (x, y)) in v.iter_mut().zip(v0).enumerate() {
                let h = (i / self.hd) % self.kv;
                *x += a[h] * (y - *x);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        h: &[f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        tq: usize,
        tk: usize,
        w: &Workers,
    ) -> Vec<f32> {
        let kvs = vec![(k, v); tq];
        self.attend_rows(h, q, &kvs, tk, w)
    }

    fn attend_rows(
        &self,
        h: &[f32],
        q: &[f32],
        kvs: &[(&[f32], &[f32])],
        tk: usize,
        w: &Workers,
    ) -> Vec<f32> {
        let (heads, kv, hd) = (self.heads, self.kv, self.hd);
        let tq = kvs.len();
        let rep = heads / kv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut gate = Vec::new();
        self.gate.forward_par(h, tq, &mut gate, w);
        let mut all = vec![0f32; tq * heads * hd];
        let per = if tq >= 8 {
            tq.div_ceil(w.threads())
        } else {
            tq
        };
        let chunks: Vec<Mutex<&mut [f32]>> =
            all.chunks_mut(per * heads * hd).map(Mutex::new).collect();
        w.run(chunks.len(), &|ci| {
            let mut out = chunks[ci].lock().unwrap_or_else(PoisonError::into_inner);
            let mut p = vec![0f32; tk];
            for (lt, t) in (ci * per..((ci + 1) * per).min(tq)).enumerate() {
                let (k, v) = kvs[t];
                for hh in 0..heads {
                    let kh = hh / rep;
                    let qv = &q[(t * heads + hh) * hd..(t * heads + hh + 1) * hd];
                    let mut m = f32::NEG_INFINITY;
                    for j in 0..tk {
                        let sc = dot(qv, &k[(j * kv + kh) * hd..(j * kv + kh + 1) * hd]) * scale;
                        p[j] = sc;
                        m = m.max(sc);
                    }
                    let mut sum = 0.0;
                    for x in p.iter_mut().take(tk) {
                        *x = (*x - m).exp();
                        sum += *x;
                    }
                    let gt = 2.0 * sigmoid(gate[t * heads + hh]) / sum;
                    let o = &mut out[(lt * heads + hh) * hd..(lt * heads + hh + 1) * hd];
                    for j in 0..tk {
                        let pj = p[j] * gt;
                        let vr = &v[(j * kv + kh) * hd..(j * kv + kh + 1) * hd];
                        for (a, b) in o.iter_mut().zip(vr) {
                            *a += pj * b;
                        }
                    }
                }
            }
        });
        drop(chunks);
        let mut y = Vec::new();
        self.o.forward_par(&all, tq, &mut y, w);
        y
    }
}

struct Expert {
    gate_up: GroupWeights,
    down: GroupWeights,
}

enum Ffn {
    Dense {
        gate: Lin,
        up: Lin,
        down: Lin,
    },
    Moe {
        router: Vec<f32>,
        bias: Vec<f32>,
        experts: Vec<Expert>,
        shared: (Lin, Lin, Lin),
        top_k: usize,
    },
}

fn swiglu(
    gate: &Lin,
    up: &Lin,
    down: &Lin,
    x: &[f32],
    rows: usize,
    s: &mut GroupScratch,
) -> Vec<f32> {
    let (mut a, mut b, mut y) = (Vec::new(), Vec::new(), Vec::new());
    gate.forward(x, rows, &mut a, s);
    up.forward(x, rows, &mut b, s);
    for (p, q) in a.iter_mut().zip(&b) {
        *p = silu(*p) * q;
    }
    down.forward(&a, rows, &mut y, s);
    y
}

fn swiglu_par(gate: &Lin, up: &Lin, down: &Lin, x: &[f32], rows: usize, w: &Workers) -> Vec<f32> {
    let (mut a, mut b, mut y) = (Vec::new(), Vec::new(), Vec::new());
    gate.forward_par(x, rows, &mut a, w);
    up.forward_par(x, rows, &mut b, w);
    for (p, q) in a.iter_mut().zip(&b) {
        *p = silu(*p) * q;
    }
    down.forward_par(&a, rows, &mut y, w);
    y
}

impl Ffn {
    fn load(w: &Weights, p: &str, c: &Config, dense: bool, top_k: usize) -> Result<Self> {
        let (d, g) = (c.d_model, c.group);
        if dense {
            return Ok(Ffn::Dense {
                gate: Lin::load(w, &format!("{p}.gate_proj"), c.d_ff, d, g)?,
                up: Lin::load(w, &format!("{p}.up_proj"), c.d_ff, d, g)?,
                down: Lin::load(w, &format!("{p}.down_proj"), d, c.d_ff, g)?,
            });
        }
        let (e, f) = (c.experts, c.expert_d_ff);
        let eg = c.expert_group.unwrap_or(g);
        let gate_ups = experts_of(w, &format!("{p}.routed_gate_up"), e, 2 * f, d, eg)?;
        let downs = experts_of(w, &format!("{p}.routed_down"), e, d, f, eg)?;
        let experts = gate_ups
            .into_iter()
            .zip(downs)
            .map(|(gate_up, down)| Expert { gate_up, down })
            .collect();
        let sf = c.shared_d_ff;
        Ok(Ffn::Moe {
            router: w.f32(&format!("{p}.router.weight"), &[e, d])?.to_vec(),
            bias: w.f32(&format!("{p}.expert_bias"), &[e])?.to_vec(),
            experts,
            shared: (
                Lin::load(w, &format!("{p}.shared_expert.gate_proj"), sf, d, g)?,
                Lin::load(w, &format!("{p}.shared_expert.up_proj"), sf, d, g)?,
                Lin::load(w, &format!("{p}.shared_expert.down_proj"), d, sf, g)?,
            ),
            top_k,
        })
    }

    fn forward(&self, x: &[f32], rows: usize, d: usize, scaling: f32, w: &Workers) -> Vec<f32> {
        match self {
            Ffn::Dense { gate, up, down } => swiglu_par(gate, up, down, x, rows, w),
            Ffn::Moe {
                router,
                bias,
                experts,
                shared,
                top_k,
            } => {
                let e = experts.len();
                let mut chosen: Vec<Vec<(usize, f32)>> = vec![Vec::new(); e];
                for r in 0..rows {
                    let xr = &x[r * d..(r + 1) * d];
                    let scores: Vec<f32> = (0..e)
                        .map(|j| sigmoid(dot(xr, &router[j * d..(j + 1) * d])))
                        .collect();
                    let mut order: Vec<usize> = (0..e).collect();
                    order.sort_by(|&a, &b| {
                        (scores[b] + bias[b])
                            .partial_cmp(&(scores[a] + bias[a]))
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then(a.cmp(&b))
                    });
                    let top = &order[..*top_k];
                    let sum: f32 = top.iter().map(|&j| scores[j]).sum::<f32>().max(1e-8);
                    for &j in top {
                        chosen[j].push((r, scores[j] / sum * scaling));
                    }
                }
                let f = experts.first().map_or(0, |x| x.down.k());
                let active: Vec<usize> = (0..e).filter(|&j| !chosen[j].is_empty()).collect();
                let outs: Vec<Mutex<Vec<f32>>> =
                    (0..=active.len()).map(|_| Mutex::new(Vec::new())).collect();
                w.run(active.len() + 1, &|task| {
                    let mut s = GroupScratch::default();
                    let result = if task == 0 {
                        swiglu(&shared.0, &shared.1, &shared.2, x, rows, &mut s)
                    } else {
                        let j = active[task - 1];
                        let rows_j = &chosen[j];
                        let n = rows_j.len();
                        let mut xin = Vec::with_capacity(n * d);
                        for &(r, _) in rows_j {
                            xin.extend_from_slice(&x[r * d..(r + 1) * d]);
                        }
                        let mut gu = vec![0f32; n * 2 * f];
                        experts[j].gate_up.forward_bias(&xin, &mut gu, None, &mut s);
                        let mut act = Vec::with_capacity(n * f);
                        for t in 0..n {
                            let row = &gu[t * 2 * f..(t + 1) * 2 * f];
                            for i in 0..f {
                                act.push(silu(row[i]) * row[f + i]);
                            }
                        }
                        let mut out = vec![0f32; n * d];
                        experts[j].down.forward_bias(&act, &mut out, None, &mut s);
                        out
                    };
                    *outs[task].lock().unwrap_or_else(PoisonError::into_inner) = result;
                });
                let mut outs: Vec<Vec<f32>> = outs
                    .into_iter()
                    .map(|m| m.into_inner().unwrap_or_else(PoisonError::into_inner))
                    .collect();
                let mut y = std::mem::take(&mut outs[0]);
                for (task, &j) in active.iter().enumerate() {
                    let out = &outs[task + 1];
                    for (t, &(r, wt)) in chosen[j].iter().enumerate() {
                        for (a, b) in y[r * d..(r + 1) * d]
                            .iter_mut()
                            .zip(&out[t * d..(t + 1) * d])
                        {
                            *a += wt * b;
                        }
                    }
                }
                y
            }
        }
    }
}

struct Ple {
    pre_norm: Vec<f32>,
    inp: Lin,
    out: Lin,
    scale: Vec<f32>,
}

struct EncLayer {
    self_norm: Vec<f32>,
    self_post: Vec<f32>,
    attn: Attn,
    ffn_norm: Vec<f32>,
    ffn_post: Vec<f32>,
    ffn: Ffn,
    ple: Ple,
}

struct DecLayer {
    self_norm: Vec<f32>,
    self_post: Vec<f32>,
    attn: Attn,
    cross_norm: Vec<f32>,
    cross_post: Vec<f32>,
    cross: Attn,
    ffn_norm: Vec<f32>,
    ffn_post: Vec<f32>,
    ffn: Ffn,
}

type HeadParts = Vec<(Linear8, usize, usize)>;

pub struct Model {
    pub config: Config,
    data: memmap2::Mmap,
    net: Net,
}

struct Net {
    isa: Isa,
    embed: Table,
    dec_embed: Table,
    ple_table: PleTable,
    base_proj: Lin,
    base_norm: Vec<f32>,
    enc: Vec<EncLayer>,
    enc_norm: Vec<f32>,
    mem_weights: Vec<f32>,
    mem_gate: Vec<f32>,
    dec: Vec<DecLayer>,
    dec_norm: Vec<f32>,
    heads: HeadParts,
    head_ids: Vec<u32>,
    rope: Rope,
    workers: Workers,
}

pub struct Memory {
    cross: Vec<(Vec<f32>, Vec<f32>)>,
    len: usize,
}

impl Model {
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_for(path, None)
    }

    pub fn load_for(path: &Path, outputs: Option<&[u32]>) -> Result<Self> {
        let data = map(path)?;
        let (config, w) =
            parse_safetensors(&data, FORMAT).with_context(|| format!("{}", path.display()))?;
        let c: Config = serde_json::from_str(&config).context("config")?;
        let net = Net::load(&c, &w, &data, outputs, Workers::for_this_machine())?;
        drop(w);
        Ok(Self {
            config: c,
            data,
            net,
        })
    }

    pub fn encode(&self, ids: &[u32]) -> Result<Memory> {
        self.net.encode(&self.config, &self.data, ids)
    }

    pub fn greedy(&self, memory: &Memory, max_new: usize) -> Vec<u32> {
        self.net
            .greedy(&self.config, &self.data, memory, max_new, &|| false)
            .unwrap_or_default()
    }

    pub fn beam(
        &self,
        memory: &Memory,
        width: usize,
        max_new: usize,
        length_penalty: f32,
    ) -> Vec<u32> {
        self.beam_until(memory, width, max_new, length_penalty, &|| false)
            .unwrap_or_default()
    }

    pub fn beam_until(
        &self,
        memory: &Memory,
        width: usize,
        max_new: usize,
        length_penalty: f32,
        stop: &dyn Fn() -> bool,
    ) -> Option<Vec<u32>> {
        self.net.beam(
            &self.config,
            &self.data,
            memory,
            width,
            max_new,
            length_penalty,
            stop,
        )
    }

    pub fn source_ids(&self, mut ids: Vec<u32>) -> Vec<u32> {
        let limit = self.config.max_src_len.saturating_sub(1);
        ids.truncate(limit);
        ids.push(self.config.eos_id);
        ids
    }
}

impl Net {
    fn load(
        c: &Config,
        w: &Weights,
        base: &[u8],
        outputs: Option<&[u32]>,
        workers: Workers,
    ) -> Result<Self> {
        let parts = workers.threads().max(1);
        let (d, g, v) = (c.d_model, c.group, c.vocab);
        ensure!(
            c.heads.is_multiple_of(c.enc_kv_heads)
                && c.heads.is_multiple_of(c.dec_kv_heads)
                && c.heads.is_multiple_of(c.cross_kv_heads)
        );
        let isa = detect_isa();
        let norm = |name: &str, n: usize| -> Result<Vec<f32>> { Ok(w.f32(name, &[n])?.to_vec()) };
        let enc_layer = |i: usize| -> Result<EncLayer> {
            let p = format!("enc_layers.{i}");
            Ok(EncLayer {
                self_norm: norm(&format!("{p}.self_norm.weight"), d)?,
                self_post: norm(&format!("{p}.self_post_norm.weight"), d)?,
                attn: Attn::load(w, &format!("{p}.self_attn"), c, c.enc_kv_heads, i > 0)?,
                ffn_norm: norm(&format!("{p}.ffn_norm.weight"), d)?,
                ffn_post: norm(&format!("{p}.ffn_post_norm.weight"), d)?,
                ffn: Ffn::load(
                    w,
                    &format!("{p}.ffn"),
                    c,
                    i < c.enc_first_dense,
                    c.enc_top_k,
                )?,
                ple: Ple {
                    pre_norm: norm(&format!("{p}.ple_block.pre_norm.weight"), d)?,
                    inp: Lin::load(w, &format!("{p}.ple_block.in_proj"), c.ple_dim, d, g)?,
                    out: Lin::load(w, &format!("{p}.ple_block.out_proj"), d, c.ple_dim, g)?,
                    scale: norm(&format!("{p}.ple_block.layer_scale"), d)?,
                },
            })
        };
        let dec_layer = |i: usize| -> Result<DecLayer> {
            let p = format!("dec_layers.{i}");
            Ok(DecLayer {
                self_norm: norm(&format!("{p}.self_norm.weight"), d)?,
                self_post: norm(&format!("{p}.self_post_norm.weight"), d)?,
                attn: Attn::load(w, &format!("{p}.self_attn"), c, c.dec_kv_heads, i > 0)?,
                cross_norm: norm(&format!("{p}.cross_norm.weight"), d)?,
                cross_post: norm(&format!("{p}.cross_post_norm.weight"), d)?,
                cross: Attn::load(w, &format!("{p}.cross_attn"), c, c.cross_kv_heads, false)?,
                ffn_norm: norm(&format!("{p}.ffn_norm.weight"), d)?,
                ffn_post: norm(&format!("{p}.ffn_post_norm.weight"), d)?,
                ffn: Ffn::load(w, &format!("{p}.ffn"), c, i < c.dec_first_dense, c.top_k)?,
            })
        };
        let (enc, dec, head) = std::thread::scope(|sc| {
            let enc: Vec<_> = (0..c.enc_layers)
                .map(|i| sc.spawn(move || enc_layer(i)))
                .collect();
            let dec: Vec<_> = (0..c.dec_layers)
                .map(|i| sc.spawn(move || dec_layer(i)))
                .collect();
            let head = sc.spawn(|| -> Result<(HeadParts, Vec<u32>)> {
                let (hq, hshape) = w.i8_any("lm_head.q8")?;
                ensure!(hshape == [v, d], "lm_head.q8 is {hshape:?}");
                let hs = w.f32("lm_head.scale", &[v])?;
                let ids: Vec<u32> = match outputs {
                    Some(ids) => ids.iter().copied().filter(|&i| (i as usize) < v).collect(),
                    None => (0..v as u32).collect(),
                };
                ensure!(
                    ids.contains(&c.eos_id),
                    "the outputs leave out the end of sentence"
                );
                let per = ids.len().div_ceil(parts).div_ceil(16) * 16;
                let mut heads = Vec::new();
                for (pi, part) in ids.chunks(per).enumerate() {
                    let mut q = Vec::with_capacity(part.len() * d);
                    let mut sc = Vec::with_capacity(part.len());
                    for &i in part {
                        q.extend_from_slice(&hq[i as usize * d..(i as usize + 1) * d]);
                        sc.push(hs[i as usize]);
                    }
                    let lin = Linear8::new(isa, &q, &sc, None, part.len(), d, 1.0);
                    heads.push((lin, pi * per, part.len()));
                }
                Ok((heads, ids))
            });
            let join = |h: std::thread::ScopedJoinHandle<'_, Result<EncLayer>>| {
                h.join()
                    .map_err(|_| anyhow::anyhow!("a layer's load panicked"))?
            };
            let enc: Result<Vec<EncLayer>> = enc.into_iter().map(join).collect();
            let dec: Result<Vec<DecLayer>> = dec
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("a layer's load panicked"))?
                })
                .collect();
            let head = head
                .join()
                .map_err(|_| anyhow::anyhow!("the head's load panicked"))?;
            Ok::<_, anyhow::Error>((enc?, dec?, head?))
        })?;
        let (heads, head_ids) = head;
        let logits = w.f32("enc_mem_logits", &[c.dec_layers, c.enc_layers - 1])?;
        let mut mem_weights = Vec::with_capacity(logits.len());
        for row in logits.chunks_exact(c.enc_layers - 1) {
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = row.iter().map(|x| (x - m).exp()).collect();
            let s: f32 = e.iter().sum();
            mem_weights.extend(e.iter().map(|x| x / s));
        }
        let mem_gate = w
            .f32("enc_mem_gate", &[c.dec_layers, 1])?
            .iter()
            .map(|x| x.tanh())
            .collect();
        let positions = c.max_src_len.max(c.max_tgt_len) + 32;
        Ok(Self {
            isa,
            embed: Table::load(w, base, "embed", v, d, g)?,
            dec_embed: Table::load(w, base, "dec_embed", v, d, g)?,
            ple_table: PleTable::load(w, base, c, g)?,
            base_proj: Lin::load(w, "enc_ple_bank.base_proj", c.enc_layers * c.ple_dim, d, g)?,
            base_norm: norm("enc_ple_bank.base_norm.weight", c.ple_dim)?,
            enc,
            enc_norm: norm("enc_norm.weight", d)?,
            mem_weights,
            mem_gate,
            dec,
            dec_norm: norm("dec_norm.weight", d)?,
            heads,
            head_ids,
            rope: Rope::new(c.head_dim, positions, c.rope_theta),
            workers,
        })
    }

    fn encode(&self, c: &Config, data: &[u8], ids: &[u32]) -> Result<Memory> {
        let (d, hd, eps) = (c.d_model, c.head_dim, c.norm_eps);
        let t = ids.len();
        ensure!(t > 0, "no source tokens");
        ensure!(
            t + 32 <= self.rope.cos.len() / self.rope.half,
            "source of {t} tokens too long"
        );
        let wk = &self.workers;
        let mut raw = vec![0f32; t * d];
        let emb_scale = (d as f32).sqrt();
        for (r, &id) in ids.iter().enumerate() {
            self.embed
                .row(data, id as usize, &mut raw[r * d..(r + 1) * d]);
        }
        for v in raw.iter_mut() {
            *v *= emb_scale;
        }
        let pd = c.ple_dim;
        let pw = c.enc_layers * pd;
        let mut ple = Vec::new();
        self.base_proj.forward_par(&raw, t, &mut ple, wk);
        rms_norm(&mut ple, &self.base_norm, eps);
        let mut row = vec![0f32; pw];
        let half = std::f32::consts::FRAC_1_SQRT_2;
        for (r, &id) in ids.iter().enumerate() {
            self.ple_table.row(data, id as usize, &mut row);
            for (a, b) in ple[r * pw..(r + 1) * pw].iter_mut().zip(&row) {
                *a = (*a + b) * half;
            }
        }
        let mut x = raw;
        let mut v0: Option<Vec<f32>> = None;
        let mut prev: Vec<Vec<f32>> = Vec::new();
        for (i, layer) in self.enc.iter().enumerate() {
            let a = &layer.attn;
            let h = normed(&x, &layer.self_norm, eps);
            let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
            a.q.forward_par(&h, t, &mut q, wk);
            a.k.forward_par(&h, t, &mut k, wk);
            a.v.forward_par(&h, t, &mut v, wk);
            rms_norm(&mut q, &a.q_norm, eps);
            rms_norm(&mut k, &a.k_norm, eps);
            if i == 0 {
                v0 = Some(v.clone());
            } else {
                a.mix_v0(&mut v, v0.as_deref());
            }
            for r in 0..t {
                for hh in 0..a.heads {
                    self.rope.apply(
                        &mut q[(r * a.heads + hh) * hd..(r * a.heads + hh + 1) * hd],
                        r,
                    );
                }
                for hh in 0..a.kv {
                    self.rope
                        .apply(&mut k[(r * a.kv + hh) * hd..(r * a.kv + hh + 1) * hd], r);
                }
            }
            let mut o = a.attend(&h, &q, &k, &v, t, t, wk);
            add_normed(&mut x, &mut o, &layer.self_post, eps);
            let h = normed(&x, &layer.ffn_norm, eps);
            let mut f = layer.ffn.forward(&h, t, d, c.routed_scaling, wk);
            add_normed(&mut x, &mut f, &layer.ffn_post, eps);
            let h = normed(&x, &layer.ple.pre_norm, eps);
            let mut g = Vec::new();
            layer.ple.inp.forward_par(&h, t, &mut g, wk);
            for r in 0..t {
                let pl = &ple[r * pw + i * pd..r * pw + (i + 1) * pd];
                for (a, b) in g[r * pd..(r + 1) * pd].iter_mut().zip(pl) {
                    *a = gelu_tanh(*a) * b;
                }
            }
            let mut y = Vec::new();
            layer.ple.out.forward_par(&g, t, &mut y, wk);
            for r in 0..t {
                for ((a, b), sc) in x[r * d..(r + 1) * d]
                    .iter_mut()
                    .zip(&y[r * d..(r + 1) * d])
                    .zip(&layer.ple.scale)
                {
                    *a += b * sc;
                }
            }
            if i + 1 < self.enc.len() {
                prev.push(normed(&x, &self.enc_norm, eps));
            }
        }
        let last = normed(&x, &self.enc_norm, eps);
        let mut cross = Vec::with_capacity(self.dec.len());
        for (j, layer) in self.dec.iter().enumerate() {
            let gate = self.mem_gate[j];
            let wts = &self.mem_weights[j * prev.len()..(j + 1) * prev.len()];
            let mut mem = vec![0f32; t * d];
            for (l, p) in prev.iter().enumerate() {
                for (a, b) in mem.iter_mut().zip(p) {
                    *a += wts[l] * b;
                }
            }
            for (a, b) in mem.iter_mut().zip(&last) {
                *a = b + gate * (*a - b);
            }
            let ca = &layer.cross;
            let (mut k, mut v) = (Vec::new(), Vec::new());
            ca.k.forward_par(&mem, t, &mut k, wk);
            ca.v.forward_par(&mem, t, &mut v, wk);
            rms_norm(&mut k, &ca.k_norm, eps);
            cross.push((k, v));
        }
        Ok(Memory { cross, len: t })
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        c: &Config,
        data: &[u8],
        memory: &Memory,
        toks: &[u32],
        pos: usize,
        caches: &mut [Vec<(Vec<f32>, Vec<f32>)>],
        s: &mut GroupScratch,
    ) -> Vec<f32> {
        let wk = &self.workers;
        let (d, hd, eps) = (c.d_model, c.head_dim, c.norm_eps);
        let rows = toks.len();
        let emb_scale = (d as f32).sqrt();
        let mut x = vec![0f32; rows * d];
        for (r, &tok) in toks.iter().enumerate() {
            self.dec_embed
                .row(data, tok as usize, &mut x[r * d..(r + 1) * d]);
        }
        for v in x.iter_mut() {
            *v *= emb_scale;
        }
        let mut v0: Option<Vec<f32>> = None;
        for (i, layer) in self.dec.iter().enumerate() {
            let a = &layer.attn;
            let h = normed(&x, &layer.self_norm, eps);
            let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
            a.q.forward(&h, rows, &mut q, s);
            a.k.forward(&h, rows, &mut k, s);
            a.v.forward(&h, rows, &mut v, s);
            rms_norm(&mut q, &a.q_norm, eps);
            rms_norm(&mut k, &a.k_norm, eps);
            if i == 0 {
                v0 = Some(v.clone());
            } else {
                a.mix_v0(&mut v, v0.as_deref());
            }
            let width = a.kv * hd;
            for r in 0..rows {
                for hh in 0..a.heads {
                    self.rope.apply(
                        &mut q[(r * a.heads + hh) * hd..(r * a.heads + hh + 1) * hd],
                        pos,
                    );
                }
                for hh in 0..a.kv {
                    self.rope
                        .apply(&mut k[(r * a.kv + hh) * hd..(r * a.kv + hh + 1) * hd], pos);
                }
                let cache = &mut caches[r][i];
                cache.0.extend_from_slice(&k[r * width..(r + 1) * width]);
                cache.1.extend_from_slice(&v[r * width..(r + 1) * width]);
            }
            let kvs: Vec<(&[f32], &[f32])> = caches
                .iter()
                .map(|c| (c[i].0.as_slice(), c[i].1.as_slice()))
                .collect();
            let mut o = a.attend_rows(&h, &q, &kvs, pos + 1, wk);
            add_normed(&mut x, &mut o, &layer.self_post, eps);
            let ca = &layer.cross;
            let h = normed(&x, &layer.cross_norm, eps);
            let mut q = Vec::new();
            ca.q.forward(&h, rows, &mut q, s);
            rms_norm(&mut q, &ca.q_norm, eps);
            let (mk, mv) = &memory.cross[i];
            let mut o = ca.attend(&h, &q, mk, mv, rows, memory.len, wk);
            add_normed(&mut x, &mut o, &layer.cross_post, eps);
            let h = normed(&x, &layer.ffn_norm, eps);
            let mut f = layer.ffn.forward(&h, rows, d, c.routed_scaling, wk);
            add_normed(&mut x, &mut f, &layer.ffn_post, eps);
        }
        rms_norm(&mut x, &self.dec_norm, eps);
        x
    }

    fn head_top(
        &self,
        x: &[f32],
        rows: usize,
        k: usize,
        cap: f32,
        lse: bool,
    ) -> Vec<(Vec<(f32, u32)>, f32)> {
        type Part = Vec<(Vec<(f32, u32)>, f32)>;
        let parts: Vec<Mutex<Part>> = (0..self.heads.len())
            .map(|_| Mutex::new(Vec::new()))
            .collect();
        self.workers.run(self.heads.len(), &|pi| {
            let (lin, start, n) = &self.heads[pi];
            let mut y = Vec::new();
            let mut ls = LinScratch::default();
            lin.forward(self.isa, x, rows, &mut y, &mut ls);
            let mut got = Vec::with_capacity(rows);
            for r in 0..rows {
                let row = &y[r * n..(r + 1) * n];
                let mut top = Vec::new();
                top_of(row, k, &mut top);
                for t in top.iter_mut() {
                    t.1 += *start as u32;
                }
                got.push((top, if lse { capped_lse(row, cap) } else { 0.0 }));
            }
            *parts[pi].lock().unwrap_or_else(PoisonError::into_inner) = got;
        });
        let parts: Vec<Part> = parts
            .into_iter()
            .map(|m| m.into_inner().unwrap_or_else(PoisonError::into_inner))
            .collect();
        (0..rows)
            .map(|r| {
                let mut top: Vec<(f32, u32)> =
                    parts.iter().flat_map(|p| p[r].0.iter().copied()).collect();
                top.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.1.cmp(&b.1))
                });
                top.truncate(k);
                let m = parts
                    .iter()
                    .map(|p| p[r].1)
                    .fold(f32::NEG_INFINITY, f32::max);
                let total = if lse && m.is_finite() {
                    m + parts.iter().map(|p| (p[r].1 - m).exp()).sum::<f32>().ln()
                } else {
                    0.0
                };
                (top, total)
            })
            .collect()
    }

    fn limit(&self, max_new: usize) -> usize {
        max_new.min(self.rope.cos.len() / self.rope.half)
    }

    fn greedy(
        &self,
        c: &Config,
        data: &[u8],
        memory: &Memory,
        max_new: usize,
        stop: &dyn Fn() -> bool,
    ) -> Option<Vec<u32>> {
        let mut s = GroupScratch::default();
        let mut caches = vec![vec![(Vec::new(), Vec::new()); self.dec.len()]];
        let mut tok = c.bos_id;
        let mut out = Vec::new();
        for pos in 0..self.limit(max_new) {
            if stop() {
                return None;
            }
            let x = self.step(c, data, memory, &[tok], pos, &mut caches, &mut s);
            let tops = self.head_top(&x, 1, 1, c.logit_softcap, false);
            let next = self.head_ids[tops[0].0[0].1 as usize];
            if next == c.eos_id {
                break;
            }
            out.push(next);
            tok = next;
        }
        Some(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn beam(
        &self,
        c: &Config,
        data: &[u8],
        memory: &Memory,
        width: usize,
        max_new: usize,
        length_penalty: f32,
        stop: &dyn Fn() -> bool,
    ) -> Option<Vec<u32>> {
        if width <= 1 {
            return self.greedy(c, data, memory, max_new, stop);
        }
        let mut s = GroupScratch::default();
        let mut caches = vec![vec![(Vec::new(), Vec::new()); self.dec.len()]; width];
        let mut toks = vec![c.bos_id; width];
        let mut scores = vec![-1e9f32; width];
        scores[0] = 0.0;
        let mut finished = vec![false; width];
        let mut lengths = vec![0usize; width];
        let mut seqs: Vec<Vec<u32>> = vec![Vec::new(); width];
        let mut cands: Vec<(f32, usize, u32)> = Vec::new();
        for pos in 0..self.limit(max_new) {
            if stop() {
                return None;
            }
            let x = self.step(c, data, memory, &toks, pos, &mut caches, &mut s);
            let tops = self.head_top(&x, width, width, c.logit_softcap, true);
            cands.clear();
            for b in 0..width {
                if pos == 0 && b > 0 {
                    continue;
                }
                if finished[b] {
                    cands.push((scores[b], b, c.pad_id));
                    continue;
                }
                let (top, lse) = &tops[b];
                for &(v, t) in top {
                    let v = capped(v, c.logit_softcap);
                    cands.push((scores[b] + v - lse, b, self.head_ids[t as usize]));
                }
            }
            cands.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
                    .then(a.2.cmp(&b.2))
            });
            cands.truncate(width);
            let mut next_caches = Vec::with_capacity(width);
            let mut next_seqs = Vec::with_capacity(width);
            let (mut next_fin, mut next_len) =
                (Vec::with_capacity(width), Vec::with_capacity(width));
            let mut uses = vec![0usize; width];
            for &(_, parent, _) in &cands {
                uses[parent] += 1;
            }
            for &(score, parent, tok) in &cands {
                uses[parent] -= 1;
                if uses[parent] == 0 {
                    next_caches.push(std::mem::take(&mut caches[parent]));
                } else {
                    next_caches.push(caches[parent].clone());
                }
                let mut seq = seqs[parent].clone();
                seq.push(tok);
                next_seqs.push(seq);
                next_fin.push(finished[parent] || tok == c.eos_id);
                next_len.push(lengths[parent] + usize::from(!finished[parent]));
                scores[next_seqs.len() - 1] = score;
            }
            caches = next_caches;
            seqs = next_seqs;
            finished = next_fin;
            lengths = next_len;
            toks = cands.iter().map(|&(_, _, t)| t).collect();
            if finished.iter().all(|&f| f) {
                break;
            }
        }
        let best = (0..width)
            .map(|b| {
                let lp = ((5.0 + lengths[b] as f32) / 6.0).powf(length_penalty);
                (scores[b] / lp, b)
            })
            .fold((f32::NEG_INFINITY, 0), |a, x| if x.0 > a.0 { x } else { a })
            .1;
        Some(
            seqs[best]
                .iter()
                .copied()
                .take_while(|&t| t != c.eos_id)
                .filter(|&t| t != c.pad_id && t != c.bos_id)
                .collect(),
        )
    }
}

fn capped(v: f32, cap: f32) -> f32 {
    if cap <= 0.0 {
        return v;
    }
    let e = crate::pipeline::lse::exp(v * (2.0 / cap));
    cap * (1.0 - 2.0 / (e + 1.0))
}

fn capped_lse(row: &[f32], cap: f32) -> f32 {
    if cap <= 0.0 {
        return crate::pipeline::lse::row(row);
    }
    let m = capped(crate::pipeline::lse::max(row), cap);
    #[cfg(target_arch = "x86_64")]
    {
        if crate::cpu::avx512() {
            return unsafe { capped_sum_avx512(row, cap, m) }.ln() + m;
        }
        if crate::cpu::avx2() {
            return unsafe { capped_sum_avx2(row, cap, m) }.ln() + m;
        }
    }
    capped_sum(row, cap, m).ln() + m
}

#[inline(always)]
fn capped_sum(row: &[f32], cap: f32, m: f32) -> f32 {
    let inv = 2.0 / cap;
    let term = |x: f32| {
        let e = crate::pipeline::lse::exp(x * inv);
        crate::pipeline::lse::exp(cap * (1.0 - 2.0 / (e + 1.0)) - m)
    };
    let mut acc = [0f32; 16];
    let chunks = row.chunks_exact(16);
    let tail = chunks.remainder();
    for c in chunks {
        for i in 0..16 {
            acc[i] += term(c[i]);
        }
    }
    acc.iter().sum::<f32>() + tail.iter().map(|&x| term(x)).sum::<f32>()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn capped_sum_avx512(row: &[f32], cap: f32, m: f32) -> f32 {
    capped_sum(row, cap, m)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn capped_sum_avx2(row: &[f32], cap: f32, m: f32) -> f32 {
    capped_sum(row, cap, m)
}

fn top_of(row: &[f32], k: usize, out: &mut Vec<(f32, u32)>) {
    out.clear();
    let mut floor = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if out.len() == k && v <= floor {
            continue;
        }
        let at = out.iter().position(|&(x, _)| v > x).unwrap_or(out.len());
        out.insert(at, (v, i as u32));
        out.truncate(k);
        if out.len() == k {
            floor = out[k - 1].0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::ar_native::Weight;
    use std::borrow::Cow;

    #[test]
    fn a_product_coded_row_is_its_codewords_and_the_pad_row_is_zero() {
        let (rows, subs, sub) = (3usize, 2usize, 4usize);
        let base: Vec<u8> = vec![9, 9, 9, 0, 1, 255, 2, 0, 9];
        let codes = &base[3..3 + rows * subs];
        let books: Vec<f32> = (0..subs * 256 * sub).map(|i| i as f32).collect();
        let mut w = Weights::default();
        w.0.insert(
            "t.pq_codes".into(),
            Weight::U8(Cow::Borrowed(codes), vec![rows, subs]),
        );
        w.0.insert(
            "t.pq_codebooks".into(),
            Weight::F32(books, vec![subs, 256, sub]),
        );
        let t = ProductTable::load(&w, &base, "t", rows, subs * sub, 0).unwrap();
        let mut out = vec![7f32; subs * sub];
        t.row(&base, 1, &mut out);
        let want: Vec<f32> = (255 * 4..256 * 4)
            .chain((256 + 2) * 4..(256 + 3) * 4)
            .map(|i| i as f32)
            .collect();
        assert_eq!(out, want);
        t.row(&base, 2, &mut out);
        assert_eq!(out[..4], [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(out[4..], [1060.0, 1061.0, 1062.0, 1063.0]);
        t.row(&base, 0, &mut out);
        assert!(out.iter().all(|&v| v == 0.0));
        assert!(ProductTable::load(&w, &base, "t", rows, 3 * sub, 0).is_err());
    }
}
