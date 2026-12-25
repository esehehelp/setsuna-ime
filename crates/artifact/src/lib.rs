//! Model artifact manifests.
//!
//! Every manifest is a JSON object whose `schema` and `model_family` fields
//! form a thin envelope; the rest of the object is family-specific. The
//! runtime dispatches on `schema` and never infers artifact paths from file
//! names: every file an artifact needs is listed in its manifest, relative to
//! the directory that holds the manifest.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

pub const CTC_NAT_SCHEMA: &str = "neo-ime-ctc-nat-export-v1";
pub const CTC_NAT_FAMILY: &str = "ctc_nat";

/// Fields shared by every manifest schema.
#[derive(Debug, Clone, Deserialize)]
pub struct Envelope {
    pub schema: String,
    pub model_family: String,
}

/// Read a manifest file, returning its envelope and the full JSON value for
/// family-specific parsing.
/// The file `rel` a manifest at `manifest` names, beside it or below: a
/// relative path of plain names (no `..`, no drive, no root, no share:
/// `\\host\share` would send the user's credentials to the host), which
/// stays within the manifest's directory when links are followed too.
/// `what` names it in the errors.
pub fn file_within(manifest: &Path, rel: &Path, what: &str) -> Result<PathBuf> {
    use std::path::Component;
    anyhow::ensure!(
        !rel.as_os_str().is_empty()
            && rel
                .components()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir)),
        "manifest {}: {what} {} is not a path within the manifest's directory",
        manifest.display(),
        rel.display()
    );
    let base = manifest.parent().unwrap_or_else(|| Path::new("."));
    // no part of it a link to a share, looked at before anything opens it:
    // opening one would send the user's credentials to the host before
    // the check below could refuse it
    let mut part = base.to_path_buf();
    for c in rel.components() {
        part.push(c);
        anyhow::ensure!(
            !leads_to_share(&part),
            "manifest {}: {what} {} leads to a network share",
            manifest.display(),
            rel.display()
        );
    }
    let full = base.join(rel);
    anyhow::ensure!(
        full.is_file(),
        "manifest {}: {what} {} not found",
        manifest.display(),
        full.display()
    );
    let canonical = std::fs::canonicalize(&full)
        .with_context(|| format!("manifest {}: {what} {}", manifest.display(), full.display()))?;
    let root = std::fs::canonicalize(if base.as_os_str().is_empty() {
        Path::new(".")
    } else {
        base
    })
    .with_context(|| format!("manifest {}: its directory", manifest.display()))?;
    anyhow::ensure!(
        canonical.starts_with(&root),
        "manifest {}: {what} {} leads out of the manifest's directory",
        manifest.display(),
        rel.display()
    );
    Ok(full)
}

/// Whether `path` is a link that leads, itself or through the links it
/// leads to (a few at most), to a network path (`\\host\share`); read
/// without following any. A link that cannot be read is taken for one.
fn leads_to_share(path: &Path) -> bool {
    use std::path::{Component, Prefix};
    let network = |p: &Path| {
        matches!(p.components().next(),
            Some(Component::Prefix(x)) if matches!(x.kind(), Prefix::UNC(..) | Prefix::VerbatimUNC(..)))
            || p.to_string_lossy().starts_with("//")
    };
    let mut p = path.to_path_buf();
    for _ in 0..8 {
        let Ok(m) = std::fs::symlink_metadata(&p) else {
            return false;
        };
        if !m.file_type().is_symlink() {
            return false;
        }
        let Ok(target) = std::fs::read_link(&p) else {
            return true;
        };
        if network(&target) {
            return true;
        }
        p = if target.is_absolute() {
            target
        } else {
            p.parent().unwrap_or_else(|| Path::new(".")).join(target)
        };
    }
    true
}

pub fn read_manifest(path: &Path) -> Result<(Envelope, serde_json::Value)> {
    let bytes = std::fs::read(path).with_context(|| format!("read manifest {}", path.display()))?;
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("parse manifest {}", path.display()))?;
    let envelope: Envelope = serde_json::from_value(value.clone())
        .with_context(|| format!("manifest {} has no schema/model_family", path.display()))?;
    Ok((envelope, value))
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProposalArtifact {
    /// int8, as its native weights are.
    pub precision: String,
    /// The vocabulary id of each column of the logits (ascending), when the encoder writes only those (the
    /// research export's: a reading corrector's head cut to the tokens a reading has);
    /// absent, a column a vocabulary id.
    #[serde(default)]
    pub logit_ids: Option<Vec<u32>>,
    /// The encoder's weights for the engine's own implementation (the research export's, a safetensors file; the
    /// engine's `pipeline::native_encoder`).
    pub native: NativeEncoderArtifact,
}

/// The encoder's weights for the engine's own implementation.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeEncoderArtifact {
    pub path: PathBuf,
    /// int8
    pub precision: String,
}

/// A CTC-CRF transition table: `a` ((V+1) x rank, the last row the start
/// symbol) then `b` (V x rank), f32 little-endian;
/// psi(c, d) = mean_j exp(a_cj + b_dj).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrfArtifact {
    pub path: PathBuf,
    pub rank: usize,
}

/// Native weights for an optional Stage-2 neural reranker.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeRerankerArtifact {
    pub path: PathBuf,
    /// `"qg"` (group-quantized safetensors) or `"int8"`.
    pub precision: String,
}

/// Optional decode settings recommended for a bundled Stage-2 neural reranker.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerankerDefaults {
    pub early_gate: Option<f32>,
    pub verify_gate: Option<f32>,
    pub max_fwd_nodes: Option<usize>,
    pub max_beam_cands: Option<usize>,
    pub cand_margin: Option<f32>,
    pub diff_win_left: Option<usize>,
    pub diff_win_right: Option<usize>,
    pub rev_win_left: Option<usize>,
    pub w_fwd: Option<f32>,
    pub w_rev: Option<f32>,
    pub w_rc: Option<f32>,
    pub w_tok: Option<f32>,
    pub w_lrel: Option<f32>,
    pub w_loov: Option<f32>,
    pub base_clip: Option<f32>,
    pub exact_swap: Option<bool>,
    pub lex_swap_max: Option<usize>,
    pub lex_swap_pen: Option<f32>,
    pub lex_swap_gain: Option<f32>,
}

impl RerankerDefaults {
    fn validate(&self, path: &Path) -> Result<()> {
        let floats = [
            ("early_gate", self.early_gate),
            ("verify_gate", self.verify_gate),
            ("cand_margin", self.cand_margin),
            ("w_fwd", self.w_fwd),
            ("w_rev", self.w_rev),
            ("w_rc", self.w_rc),
            ("w_tok", self.w_tok),
            ("w_lrel", self.w_lrel),
            ("w_loov", self.w_loov),
            ("base_clip", self.base_clip),
            ("lex_swap_pen", self.lex_swap_pen),
            ("lex_swap_gain", self.lex_swap_gain),
        ];
        for (name, val) in floats {
            if let Some(v) = val {
                anyhow::ensure!(
                    v.is_finite(),
                    "manifest {}: reranker.decode_defaults.{name} is not finite",
                    path.display()
                );
            }
        }
        Ok(())
    }
}

/// An optional Stage-2 neural reranker carried by a CTC-NAT artifact (`reranker`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerankerArtifact {
    pub native: NativeRerankerArtifact,
    pub vocab: PathBuf,
    #[serde(default)]
    pub decode_defaults: RerankerDefaults,
}

/// [`RerankerArtifact`] with its weights and vocabulary paths resolved.
#[derive(Debug, Clone)]
pub struct Reranker {
    pub native_path: PathBuf,
    pub precision: String,
    pub vocab_path: PathBuf,
    pub decode_defaults: RerankerDefaults,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct StandaloneRerankerManifestFile {
    schema: String,
    model_family: String,
    native: NativeRerankerArtifact,
    vocab: PathBuf,
    #[serde(default)]
    decode_defaults: RerankerDefaults,
}

impl Reranker {
    /// Load a standalone Stage-2 neural reranker manifest (`neo-ime-charlm-export-v1`).
    pub fn load(manifest_path: &Path) -> Result<Self> {
        let path = std::fs::canonicalize(manifest_path)
            .with_context(|| format!("resolve reranker manifest {}", manifest_path.display()))?;
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("read reranker manifest {}", path.display()))?;
        let file: StandaloneRerankerManifestFile = serde_json::from_str(&text)
            .with_context(|| format!("parse reranker manifest {}", path.display()))?;
        anyhow::ensure!(
            file.schema == "neo-ime-charlm-export-v1" && file.model_family == "charlm",
            "manifest {}: expected schema \"neo-ime-charlm-export-v1\" and model_family \"charlm\", \
             got ({:?}, {:?})",
            path.display(),
            file.schema,
            file.model_family
        );
        anyhow::ensure!(
            matches!(file.native.precision.as_str(), "qg" | "int8"),
            "manifest {}: reranker precision {:?}, expected \"qg\" or \"int8\"",
            path.display(),
            file.native.precision
        );
        file.decode_defaults.validate(&path)?;
        let resolve = |p: &Path, what: &str| -> Result<PathBuf> {
            let full = file_within(&path, p, what)?;
            std::fs::canonicalize(&full)
                .with_context(|| format!("manifest {}: {what} {}", path.display(), full.display()))
        };
        Ok(Self {
            native_path: resolve(&file.native.path, "reranker weights")?,
            precision: file.native.precision,
            vocab_path: resolve(&file.vocab, "reranker vocab")?,
            decode_defaults: file.decode_defaults,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SymbolRule {
    #[default]
    V2,
    V3,
}

impl std::str::FromStr for SymbolRule {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "v2" => Ok(Self::V2),
            "v3" => Ok(Self::V3),
            _ => Err(format!("symbol rule is v2 or v3, not {s:?}")),
        }
    }
}

impl SymbolRule {
    pub fn name(self) -> &'static str {
        match self {
            Self::V2 => "v2",
            Self::V3 => "v3",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpecialIds {
    pub pad: u32,
    pub unk: u32,
    pub cls: u32,
    pub sep: u32,
    pub blank: u32,
    pub mask: u32,
}

/// Decode settings the artifact recommends (the recipe it was verified
/// with). Every field is optional; a value set by the caller wins, and an
/// unset one falls back to the engine default.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecodeDefaults {
    /// AR only: discard extensions this many nats below the best at each step.
    pub ar_margin: Option<f32>,
    pub beam_width: Option<usize>,
    pub top_k: Option<usize>,
    pub top_k_per_step: Option<usize>,
    pub max_context: Option<usize>,
    pub vocab_blacklist: Option<Vec<u32>>,
    #[serde(default)]
    pub symbol_split: serde::de::IgnoredAny,
    /// Each run of symbols in the reading read as one `◇` token (models
    /// trained on rows with symbol tokens).
    pub symbol_token: Option<bool>,
    pub symbol_rule: Option<SymbolRule>,
    #[serde(default)]
    pub normalize_candidates: serde::de::IgnoredAny,
    /// A reading corrector's own manifest (an engine's corrector named by its
    /// manifest, not bundled): the margin log P(corrected) - log P(as typed)
    /// above which the corrected reading is converted first, as a bundled
    /// corrector's `threshold`. Unset: never first, only offered.
    pub corrector_threshold: Option<f32>,
}

/// Keys of the dictionary / n-gram fusion recipe that engine v1 read and v2
/// dropped. A manifest carrying them was verified with that fusion, so it is
/// refused with a pointer instead of being silently served without it.
const REMOVED_DECODE_KEYS: &[&str] = &[
    "lm_alpha",
    "lm_beta",
    "lm_backoff_penalty",
    "dict_gamma",
    "neural_floor",
    "dict_topk",
    "dict_min_cost",
];

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct CtcNatManifestFile {
    #[allow(dead_code)] // checked through the envelope
    schema: String,
    #[allow(dead_code)] // checked through the envelope
    model_family: String,
    proposal: ProposalArtifact,
    vocab: PathBuf,
    /// The vocabulary the training rows were written in, when the model's
    /// keeps part of it (the shard vocabulary remapped to `[UNK]`): a char of
    /// it the model's vocabulary lacks is one `[UNK]`, a char outside both
    /// one `[UNK]` per UTF-8 byte, as the training rows encode it.
    #[serde(default)]
    input_vocab: Option<PathBuf>,
    special_ids: SpecialIds,
    max_seq_len: usize,
    #[serde(default)]
    decode_defaults: DecodeDefaults,
    /// The model's CTC-CRF transitions, when it has them: the beam search
    /// adds them.
    #[serde(default)]
    crf: Option<CrfArtifact>,
    /// A model decoded by its shallow AR decoder (the research export's AR
    /// form); the proposal is then its encoder.
    #[serde(default)]
    ar_decoder: Option<ArDecoderArtifact>,
    /// A reading corrector the engine runs before each conversion.
    #[serde(default)]
    corrector: Option<CorrectorArtifact>,
    /// An optional native Stage-2 neural reranker.
    #[serde(default)]
    reranker: Option<RerankerArtifact>,
}

/// A reading corrector carried by a CTC-NAT artifact (the research export's; the engine's
/// `pipeline::correct`): its own CTC model over the converter's vocabulary and special ids, read greedily before each
/// conversion with its own decode defaults (its context length, symbol token); `threshold`, the margin log
/// P(corrected) - log P(as typed) above which the corrected reading is converted first.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorrectorArtifact {
    pub proposal: ProposalArtifact,
    pub max_seq_len: usize,
    #[serde(default)]
    pub decode_defaults: DecodeDefaults,
    pub threshold: f32,
}

/// A manifest's reading corrector, resolved: a CTC-NAT manifest of its own (the converter's vocabulary, input
/// vocabulary and special ids; no AR decoder or corrector) and its threshold.
#[derive(Debug, Clone)]
pub struct BundledCorrector {
    pub manifest: CtcNatManifest,
    pub threshold: f32,
}

/// Logit columns (`ProposalArtifact::logit_ids`) ascending, distinct and not empty.
fn check_logit_ids(ids: &[u32], path: &Path, what: &str) -> Result<()> {
    anyhow::ensure!(
        !ids.is_empty() && ids.windows(2).all(|w| w[0] < w[1]),
        "manifest {}: {what}.logit_ids must be ascending, distinct and not empty",
        path.display()
    );
    Ok(())
}

/// The shallow AR decoder of a model (the research export's AR form): the
/// encoder gives its cross-attention keys and values, and each step one
/// output position of N hypotheses. Position 0 reads `bos_id`; `eos_id` ends
/// a hypothesis. `native`: the step's int8 weights for the engine's own
/// implementation of it (the research export's native step, a safetensors
/// file; the engine `pipeline::ar_native`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArDecoderArtifact {
    pub native: NativeStepArtifact,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub max_positions: usize,
    pub bos_id: u32,
    pub eos_id: u32,
    /// The best next tokens the step gives a hypothesis.
    pub top_k: usize,
    /// The script latent at choice points (the research export's script scores).
    #[serde(default)]
    pub script: Option<ScriptLatentArtifact>,
}

/// The longest input a manifest may say its model takes (tokens): past it a
/// manifest is no model's (and the buffers sized by it would not fit).
pub const MAX_SEQ_LEN: usize = 1 << 14;

/// The classes of [`ScriptLatentArtifact`].
pub const SCRIPT_CLASSES: [&str; 4] = ["other", "kanji", "hiragana", "katakana"];

/// A model's script latent (`ar_decoder.script`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScriptLatentArtifact {
    /// "choice": the latent at choice points, class 0 reading every token, 1-3 their own class's
    pub mode: String,
    /// [`SCRIPT_CLASSES`]
    pub classes: Vec<String>,
}

/// The step's weights for the engine's own implementation.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeStepArtifact {
    pub path: PathBuf,
    /// int8
    pub precision: String,
}

/// [`ArDecoderArtifact`] with the native step's path resolved.
#[derive(Debug, Clone)]
pub struct ArDecoder {
    pub native_path: PathBuf,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub max_positions: usize,
    pub bos_id: u32,
    pub eos_id: u32,
    pub top_k: usize,
    /// Whether the model has the script latent at choice points (`ar_decoder.script`, checked).
    pub script: bool,
}

/// A CTC-NAT manifest with every artifact path resolved against the
/// manifest's directory and checked to exist.
#[derive(Debug, Clone)]
pub struct CtcNatManifest {
    pub manifest_path: PathBuf,
    pub precision: String,
    /// See `ProposalArtifact::logit_ids` (checked ascending and distinct).
    pub logit_ids: Option<Vec<u32>>,
    /// See `ProposalArtifact::native` (resolved; int8 only).
    pub proposal_native_path: PathBuf,
    pub vocab_path: PathBuf,
    /// See `CtcNatManifestFile::input_vocab`.
    pub input_vocab_path: Option<PathBuf>,
    pub special_ids: SpecialIds,
    pub max_seq_len: usize,
    pub decode_defaults: DecodeDefaults,
    /// The CTC-CRF transition table (path resolved) and its rank.
    pub crf: Option<(PathBuf, usize)>,
    /// The AR decoder (`ArDecoderArtifact`), its native step resolved.
    pub ar_decoder: Option<ArDecoder>,
    /// The reading corrector (`CorrectorArtifact`), its weights resolved.
    pub corrector: Option<Box<BundledCorrector>>,
    /// The optional Stage-2 neural reranker (`RerankerArtifact`), its paths resolved.
    pub reranker: Option<Reranker>,
}

impl CtcNatManifest {
    pub fn load(path: &Path) -> Result<Self> {
        let (envelope, value) = read_manifest(path)?;
        anyhow::ensure!(
            envelope.schema == CTC_NAT_SCHEMA && envelope.model_family == CTC_NAT_FAMILY,
            "manifest {} is {}/{}, expected {CTC_NAT_SCHEMA}/{CTC_NAT_FAMILY}",
            path.display(),
            envelope.schema,
            envelope.model_family
        );
        let removed: Vec<&str> = REMOVED_DECODE_KEYS
            .iter()
            .copied()
            .filter(|k| value["decode_defaults"].get(k).is_some())
            .chain(value.get("ngram").map(|_| "ngram"))
            .collect();
        anyhow::ensure!(
            removed.is_empty(),
            "manifest {} sets {removed:?}: dictionary / n-gram fusion is not part of the \
             engine any more; re-export the model (or run it with the engine at tag \
             engine-v1-final)",
            path.display()
        );
        let file: CtcNatManifestFile = serde_json::from_value(value)
            .with_context(|| format!("parse CTC-NAT manifest {}", path.display()))?;
        anyhow::ensure!(
            (1..=MAX_SEQ_LEN).contains(&file.max_seq_len),
            "manifest {}: max_seq_len {} out of 1..={MAX_SEQ_LEN}",
            path.display(),
            file.max_seq_len
        );
        let resolve = |p: &Path, what: &str| -> Result<PathBuf> {
            let full = file_within(path, p, what)?;
            std::fs::canonicalize(&full)
                .with_context(|| format!("manifest {}: {what} {}", path.display(), full.display()))
        };
        if let Some(margin) = file.decode_defaults.ar_margin {
            anyhow::ensure!(
                margin.is_finite() && margin >= 0.0,
                "manifest {}: ar_margin must be finite and nonnegative",
                path.display()
            );
        }
        let ar_decoder = match &file.ar_decoder {
            None => None,
            Some(a) => {
                anyhow::ensure!(
                    a.layers > 0
                        && a.heads > 0
                        && a.head_dim > 0
                        && a.max_positions > 1
                        && a.top_k > 0,
                    "manifest {}: ar_decoder sizes must be positive",
                    path.display()
                );
                anyhow::ensure!(
                    a.native.precision == "int8",
                    "manifest {}: native AR step precision {:?}, expected int8",
                    path.display(),
                    a.native.precision
                );
                if let Some(s) = &a.script {
                    anyhow::ensure!(
                        s.mode == "choice" && s.classes == SCRIPT_CLASSES,
                        "manifest {}: ar_decoder.script {s:?}, expected mode \"choice\" and classes {SCRIPT_CLASSES:?}",
                        path.display()
                    );
                }
                Some(ArDecoder {
                    native_path: resolve(&a.native.path, "AR native step")?,
                    layers: a.layers,
                    heads: a.heads,
                    head_dim: a.head_dim,
                    max_positions: a.max_positions,
                    bos_id: a.bos_id,
                    eos_id: a.eos_id,
                    top_k: a.top_k,
                    script: a.script.is_some(),
                })
            }
        };
        if let Some(ids) = &file.proposal.logit_ids {
            check_logit_ids(ids, path, "proposal")?;
            anyhow::ensure!(
                file.ar_decoder.is_none(),
                "manifest {}: proposal.logit_ids is for a CTC model, not an AR model's encoder",
                path.display()
            );
        }
        let native = |p: &ProposalArtifact, what: &str| -> Result<PathBuf> {
            anyhow::ensure!(
                p.native.precision == "int8" && p.precision == "int8",
                "manifest {}: {what} precision {:?} of a {:?} proposal, expected int8 of int8",
                path.display(),
                p.native.precision,
                p.precision
            );
            resolve(&p.native.path, what)
        };
        let proposal_native_path = native(&file.proposal, "native encoder")?;
        let vocab_path = resolve(&file.vocab, "vocab")?;
        let input_vocab_path = file
            .input_vocab
            .as_deref()
            .map(|p| resolve(p, "input vocab"))
            .transpose()?;
        let crf = match &file.crf {
            None => None,
            Some(c) => {
                anyhow::ensure!(
                    c.rank > 0,
                    "manifest {}: crf.rank must be positive",
                    path.display()
                );
                anyhow::ensure!(
                    file.ar_decoder.is_none(),
                    "manifest {}: crf is for a CTC model, not an AR model",
                    path.display()
                );
                Some((resolve(&c.path, "CRF table")?, c.rank))
            }
        };
        let reranker = match &file.reranker {
            None => None,
            Some(r) => {
                anyhow::ensure!(
                    matches!(r.native.precision.as_str(), "qg" | "int8"),
                    "manifest {}: reranker precision {:?}, expected \"qg\" or \"int8\"",
                    path.display(),
                    r.native.precision
                );
                r.decode_defaults.validate(path)?;
                Some(Reranker {
                    native_path: resolve(&r.native.path, "reranker weights")?,
                    precision: r.native.precision.clone(),
                    vocab_path: resolve(&r.vocab, "reranker vocab")?,
                    decode_defaults: r.decode_defaults.clone(),
                })
            }
        };
        let corrector = match &file.corrector {
            None => None,
            Some(c) => {
                anyhow::ensure!(
                    !c.threshold.is_nan(),
                    "manifest {}: corrector.threshold is NaN",
                    path.display()
                );
                anyhow::ensure!(
                    (1..=MAX_SEQ_LEN).contains(&c.max_seq_len),
                    "manifest {}: corrector.max_seq_len {} out of 1..={MAX_SEQ_LEN}",
                    path.display(),
                    c.max_seq_len
                );
                if let Some(ids) = &c.proposal.logit_ids {
                    check_logit_ids(ids, path, "corrector.proposal")?;
                }
                Some(Box::new(BundledCorrector {
                    manifest: CtcNatManifest {
                        manifest_path: path.to_path_buf(),
                        precision: c.proposal.precision.clone(),
                        logit_ids: c.proposal.logit_ids.clone(),
                        proposal_native_path: native(&c.proposal, "corrector's native encoder")?,
                        vocab_path: vocab_path.clone(),
                        input_vocab_path: input_vocab_path.clone(),
                        special_ids: file.special_ids,
                        max_seq_len: c.max_seq_len,
                        decode_defaults: c.decode_defaults.clone(),
                        crf: None,
                        ar_decoder: None,
                        corrector: None,
                        reranker: None,
                    },
                    threshold: c.threshold,
                }))
            }
        };
        Ok(Self {
            manifest_path: path.to_path_buf(),
            precision: file.proposal.precision,
            logit_ids: file.proposal.logit_ids,
            proposal_native_path,
            vocab_path,
            input_vocab_path,
            special_ids: file.special_ids,
            max_seq_len: file.max_seq_len,
            decode_defaults: file.decode_defaults,
            crf,
            ar_decoder,
            corrector,
            reranker,
        })
    }
}

pub const ANALYZER_SCHEMA: &str = "neo-ime-analyzer-export-v1";
pub const ANALYZER_FAMILY: &str = "lattice_crf";

/// The analyzer's compiled dictionary.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalyzerDictionaryArtifact {
    pub path: PathBuf,
    /// [`DICTIONARY_PACKED`].
    pub format: String,
}

/// One in vibrato-packed's layout (`crates/vibrato-packed`), zstd-compressed;
/// its features are codes the manifest's `packed` table reads.
pub const DICTIONARY_PACKED: &str = "vibrato-packed-zstd";

/// What a packed dictionary's codes stand for. A word's features are one
/// code char for its part of speech, then its reading: `=` the surface in
/// hiragana, `*` none, `~` and the reading as it is, else one code char a
/// kana. The code chars are `setsuna_analyzer::packed::CODE_CHARS`, in
/// order: the `n`th stands for `pos[n]`, or for the `n`th char of `kana`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackedCodes {
    /// Each code's (pos1, pos2).
    pub pos: Vec<[String; 2]>,
    pub kana: String,
}

/// Analysis settings the analyzer was verified with. Every field is
/// optional; an unset one falls back to the runtime default.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalyzeDefaults {
    /// Longest unknown word grouped from one character class (0: no limit).
    pub max_grouping_len: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct AnalyzerManifestFile {
    #[allow(dead_code)] // checked through the envelope
    schema: String,
    #[allow(dead_code)] // checked through the envelope
    model_family: String,
    dictionary: AnalyzerDictionaryArtifact,
    /// A `vibrato-packed-zstd` dictionary's codes.
    packed: PackedCodes,
    #[serde(default)]
    analyze_defaults: AnalyzeDefaults,
}

/// A morphological analyzer (a lattice of dictionary words and a CRF's
/// costs), its files resolved against the manifest's directory and checked
/// to exist.
#[derive(Debug, Clone)]
pub struct AnalyzerManifest {
    pub manifest_path: PathBuf,
    pub dictionary_path: PathBuf,
    /// [`DICTIONARY_PACKED`].
    pub dictionary_format: String,
    /// A `vibrato-packed-zstd` dictionary's codes.
    pub packed: PackedCodes,
    pub analyze_defaults: AnalyzeDefaults,
}

impl AnalyzerManifest {
    pub fn load(path: &Path) -> Result<Self> {
        let (envelope, value) = read_manifest(path)?;
        anyhow::ensure!(
            envelope.schema == ANALYZER_SCHEMA && envelope.model_family == ANALYZER_FAMILY,
            "manifest {} is {}/{}, expected {ANALYZER_SCHEMA}/{ANALYZER_FAMILY}",
            path.display(),
            envelope.schema,
            envelope.model_family
        );
        let file: AnalyzerManifestFile = serde_json::from_value(value)
            .with_context(|| format!("parse analyzer manifest {}", path.display()))?;
        anyhow::ensure!(
            file.dictionary.format == DICTIONARY_PACKED,
            "manifest {}: dictionary format {:?}, expected {DICTIONARY_PACKED}",
            path.display(),
            file.dictionary.format
        );
        let resolve = |p: &Path, what: &str| file_within(path, p, what);
        Ok(Self {
            manifest_path: path.to_path_buf(),
            dictionary_path: resolve(&file.dictionary.path, "dictionary")?,
            dictionary_format: file.dictionary.format,
            packed: file.packed,
            analyze_defaults: file.analyze_defaults,
        })
    }
}

pub const TRANSLATOR_SCHEMA: &str = "setsuna-ja2en-v1";
pub const TRANSLATOR_FAMILY: &str = "encdec_ar";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct TranslatorManifestFile {
    #[allow(dead_code)]
    schema: String,
    #[allow(dead_code)]
    model_family: String,
    name: String,
    weights: PathBuf,
    pieces: PathBuf,
    #[serde(default)]
    source: Option<serde_json::Value>,
}

#[derive(Debug, Clone)]
pub struct TranslatorManifest {
    pub manifest_path: PathBuf,
    pub name: String,
    pub weights_path: PathBuf,
    pub pieces_path: PathBuf,
    pub source: Option<serde_json::Value>,
}

impl TranslatorManifest {
    pub fn load(path: &Path) -> Result<Self> {
        let (envelope, value) = read_manifest(path)?;
        anyhow::ensure!(
            envelope.schema == TRANSLATOR_SCHEMA && envelope.model_family == TRANSLATOR_FAMILY,
            "manifest {} is {}/{}, expected {TRANSLATOR_SCHEMA}/{TRANSLATOR_FAMILY}",
            path.display(),
            envelope.schema,
            envelope.model_family
        );
        let file: TranslatorManifestFile = serde_json::from_value(value)
            .with_context(|| format!("parse translator manifest {}", path.display()))?;
        Ok(Self {
            manifest_path: path.to_path_buf(),
            name: file.name,
            weights_path: file_within(path, &file.weights, "weights")?,
            pieces_path: file_within(path, &file.pieces, "pieces")?,
            source: file.source,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        path
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("setsuna-artifact-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn native(file: &str) -> String {
        format!(r#"{{"precision":"int8","native":{{"path":"{file}","precision":"int8"}}}}"#)
    }

    fn manifest_with(proposal: &str, vocab: &str, extra: &str) -> String {
        format!(
            r#"{{"schema":"{CTC_NAT_SCHEMA}","model_family":"ctc_nat",
            "proposal":{proposal},
            "vocab":"{vocab}",
            "special_ids":{{"pad":0,"unk":1,"cls":2,"sep":3,"blank":4,"mask":5}},
            "max_seq_len":128{extra}}}"#
        )
    }

    fn manifest_body(encoder: &str, vocab: &str, extra: &str) -> String {
        manifest_with(&native(encoder), vocab, extra)
    }

    #[test]
    fn loads_and_resolves_relative_paths() {
        let dir = temp_dir("ok");
        write(&dir, "m.encoder.safetensors", "");
        write(&dir, "m.vocab.hex.tsv", "");
        let manifest = write(
            &dir,
            "m.manifest.json",
            &manifest_body(
                "m.encoder.safetensors",
                "m.vocab.hex.tsv",
                r#","decode_defaults":{"beam_width":20,"symbol_token":true}"#,
            ),
        );
        let m = CtcNatManifest::load(&manifest).unwrap();
        let canon = |p: PathBuf| std::fs::canonicalize(p).unwrap();
        assert_eq!(
            m.proposal_native_path,
            canon(dir.join("m.encoder.safetensors"))
        );
        assert!(m.proposal_native_path.is_absolute());
        assert_eq!(m.precision, "int8");
        assert_eq!(m.special_ids.blank, 4);
        assert_eq!(m.decode_defaults.beam_width, Some(20));
        assert_eq!(m.decode_defaults.top_k, None);
        assert_eq!(m.decode_defaults.symbol_token, Some(true));
        assert_eq!(m.logit_ids, None);
        assert!(m.ar_decoder.is_none() && m.corrector.is_none());
    }

    #[test]
    fn loads_the_logit_ids() {
        let dir = temp_dir("cols");
        write(&dir, "m.encoder.safetensors", "");
        write(&dir, "m.vocab.hex.tsv", "");
        let with = |cols: &str| {
            let proposal = format!(
                r#"{{"precision":"int8","logit_ids":{cols},"native":{{"path":"m.encoder.safetensors","precision":"int8"}}}}"#
            );
            let body = manifest_with(&proposal, "m.vocab.hex.tsv", "");
            CtcNatManifest::load(&write(&dir, "m.manifest.json", &body))
        };
        assert_eq!(with("[4, 6, 7]").unwrap().logit_ids, Some(vec![4, 6, 7]));
        assert!(with("[6, 4]").is_err());
        assert!(with("[4, 4]").is_err());
        assert!(with("[]").is_err());
    }

    #[test]
    fn the_encoders_weights_are_int8_and_required() {
        let dir = temp_dir("native-enc");
        write(&dir, "m.vocab.hex.tsv", "");
        write(&dir, "m.encoder.safetensors", "");
        let with = |proposal: &str| {
            CtcNatManifest::load(&write(
                &dir,
                "m.manifest.json",
                &manifest_with(proposal, "m.vocab.hex.tsv", ""),
            ))
        };
        let proposal = |precision: &str, file: &str, native: &str| {
            format!(
                r#"{{"precision":"{precision}","native":{{"path":"{file}","precision":"{native}"}}}}"#
            )
        };
        assert!(with(&proposal("int8", "m.encoder.safetensors", "int8")).is_ok());
        assert!(with(&proposal("fp32", "m.encoder.safetensors", "int8")).is_err());
        assert!(with(&proposal("int8", "m.encoder.safetensors", "fp32")).is_err());
        assert!(with(&proposal("int8", "missing.safetensors", "int8")).is_err());
        assert!(with(r#"{"precision":"int8"}"#).is_err());
        assert!(with(
            r#"{"precision":"int8","path":"m.onnx","native":{"path":"m.encoder.safetensors","precision":"int8"}}"#
        )
        .is_err());
    }

    #[test]
    fn loads_the_corrector_threshold() {
        let dir = temp_dir("corrector-threshold");
        write(&dir, "m.encoder.safetensors", "");
        write(&dir, "m.vocab.hex.tsv", "");
        let with = |defaults: &str| {
            let body = manifest_body(
                "m.encoder.safetensors",
                "m.vocab.hex.tsv",
                &format!(r#","decode_defaults":{defaults}"#),
            );
            CtcNatManifest::load(&write(&dir, "m.manifest.json", &body))
        };
        assert_eq!(
            with(r#"{"max_context":0,"corrector_threshold":11.5}"#)
                .unwrap()
                .decode_defaults
                .corrector_threshold,
            Some(11.5)
        );
        assert_eq!(
            with(r#"{"max_context":0}"#)
                .unwrap()
                .decode_defaults
                .corrector_threshold,
            None
        );
    }

    #[test]
    fn loads_the_corrector_section() {
        let dir = temp_dir("corrector");
        write(&dir, "m.encoder.safetensors", "");
        write(&dir, "m.corrector.safetensors", "");
        write(&dir, "m.vocab.hex.tsv", "");
        let with = |section: &str| {
            let body = manifest_body(
                "m.encoder.safetensors",
                "m.vocab.hex.tsv",
                &format!(r#","corrector":{section}"#),
            );
            CtcNatManifest::load(&write(&dir, "m.manifest.json", &body))
        };
        let section = |proposal: &str, rest: &str| format!(r#"{{"proposal":{proposal}{rest}}}"#);
        let cut = |file: &str, cols: &str| {
            format!(
                r#"{{"precision":"int8","logit_ids":{cols},"native":{{"path":"{file}","precision":"int8"}}}}"#
            )
        };
        let m = with(&section(
            &cut("m.corrector.safetensors", "[4,6]"),
            r#","max_seq_len":128,"decode_defaults":{"max_context":0,"symbol_token":true},"threshold":11.5"#,
        ))
        .unwrap();
        let c = m.corrector.as_ref().unwrap();
        assert_eq!(
            c.manifest.proposal_native_path,
            std::fs::canonicalize(dir.join("m.corrector.safetensors")).unwrap()
        );
        assert_eq!(c.manifest.vocab_path, m.vocab_path);
        assert_eq!(c.manifest.special_ids, m.special_ids);
        assert_eq!(c.manifest.logit_ids, Some(vec![4, 6]));
        assert_eq!(c.manifest.decode_defaults.max_context, Some(0));
        assert!(c.manifest.corrector.is_none() && c.manifest.ar_decoder.is_none());
        assert_eq!(c.threshold, 11.5);
        let rest = r#","max_seq_len":128,"threshold":1"#;
        assert!(with(&section(&cut("none.safetensors", "[4,6]"), rest)).is_err());
        assert!(with(&section(&cut("m.corrector.safetensors", "[6,4]"), rest)).is_err());
        assert!(with(&section(r#"{"precision":"int8","logit_ids":[4,6]}"#, rest)).is_err());
        assert!(with(&section(
            &cut("m.corrector.safetensors", "[4,6]").replacen(
                r#""precision":"int8","#,
                r#""precision":"int8","external_data":["x"],"#,
                1
            ),
            rest
        ))
        .is_err());
        assert!(with(&section(
            &cut("m.corrector.safetensors", "[4,6]"),
            r#","threshold":1"#
        ))
        .is_err());
    }

    #[test]
    fn loads_the_ar_decoder_section() {
        let dir = temp_dir("ar");
        write(&dir, "m.encoder.safetensors", "");
        write(&dir, "m.vocab.hex.tsv", "");
        write(&dir, "m.ar_step.safetensors", "");
        let section = |inner: &str, layers: usize| {
            format!(
                r#","ar_decoder":{{{inner}"layers":{layers},"heads":6,"head_dim":32,"max_positions":128,"bos_id":3,"eos_id":2,"top_k":32}}"#
            )
        };
        let step = |file: &str, precision: &str| {
            format!(r#""native":{{"path":"{file}","precision":"{precision}"}},"#)
        };
        let load = |name: &str, extra: &str| {
            CtcNatManifest::load(&write(
                &dir,
                name,
                &manifest_body("m.encoder.safetensors", "m.vocab.hex.tsv", extra),
            ))
        };
        let ar = load(
            "ok.json",
            &section(&step("m.ar_step.safetensors", "int8"), 2),
        )
        .unwrap()
        .ar_decoder
        .expect("ar_decoder");
        assert_eq!(
            ar.native_path,
            std::fs::canonicalize(dir.join("m.ar_step.safetensors")).unwrap()
        );
        assert_eq!(
            (
                ar.layers,
                ar.heads,
                ar.head_dim,
                ar.max_positions,
                ar.bos_id,
                ar.eos_id,
                ar.top_k
            ),
            (2, 6, 32, 128, 3, 2, 32)
        );
        assert!(!ar.script);
        for (name, inner) in [
            ("fp.json", step("m.ar_step.safetensors", "fp32")),
            ("gone.json", step("none", "int8")),
            ("none.json", String::new()),
            (
                "graph.json",
                format!(
                    r#""step":{{"path":"m.onnx","precision":"int8"}},{}"#,
                    step("m.ar_step.safetensors", "int8")
                ),
            ),
        ] {
            assert!(load(name, &section(&inner, 1)).is_err(), "{name}");
        }
        let script = |mode: &str, classes: &str| {
            format!(
                r#"{}"script":{{"mode":"{mode}","classes":{classes}}},"#,
                step("m.ar_step.safetensors", "int8")
            )
        };
        let order = r#"["other","kanji","hiragana","katakana"]"#;
        assert!(
            load("script.json", &section(&script("choice", order), 1))
                .unwrap()
                .ar_decoder
                .unwrap()
                .script
        );
        for (name, mode, classes) in [
            ("within.json", "within", order),
            (
                "order.json",
                "choice",
                r#"["other","hiragana","kanji","katakana"]"#,
            ),
        ] {
            assert!(
                load(name, &section(&script(mode, classes), 1)).is_err(),
                "{name}"
            );
        }
        assert!(load("plain.json", "").unwrap().ar_decoder.is_none());
        assert!(load(
            "zero.json",
            &section(&step("m.ar_step.safetensors", "int8"), 0)
        )
        .is_err());
    }

    #[test]
    fn loads_shared_fixture() {
        let dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/ctc_nat_manifest");
        let m = CtcNatManifest::load(&dir.join("model.manifest.json")).unwrap();
        let canon = |p: PathBuf| std::fs::canonicalize(p).unwrap();
        assert_eq!(
            m.proposal_native_path,
            canon(dir.join("model.encoder.safetensors"))
        );
        assert_eq!(m.precision, "int8");
        assert_eq!(
            m.vocab_path,
            canon(dir.join("model.fp32.tokenizer.json.vocab.hex.tsv"))
        );
        assert_eq!(
            m.special_ids,
            SpecialIds {
                pad: 0,
                unk: 1,
                cls: 3,
                sep: 2,
                blank: 4,
                mask: 5
            }
        );
        assert_eq!(m.max_seq_len, 128);
        let d = &m.decode_defaults;
        assert_eq!(d.beam_width, Some(20));
        assert_eq!(d.vocab_blacklist, Some(vec![724, 730]));
        assert_eq!(d.symbol_token, None);
        assert_eq!(d.top_k, None);
    }

    #[test]
    fn rejects_other_schema_missing_files_and_unknown_fields() {
        let dir = temp_dir("bad");
        let other = write(
            &dir,
            "other.json",
            r#"{"schema":"neo-ime-ctc-lm-export-v1","model_family":"ctc_lm"}"#,
        );
        assert!(CtcNatManifest::load(&other).is_err());
        let missing = write(
            &dir,
            "missing.json",
            &manifest_body("absent.safetensors", "absent.tsv", ""),
        );
        assert!(CtcNatManifest::load(&missing).is_err());
        write(&dir, "p.safetensors", "");
        write(&dir, "v.tsv", "");
        let unknown = write(
            &dir,
            "unknown.json",
            &manifest_body("p.safetensors", "v.tsv", r#","refine":"x""#),
        );
        assert!(CtcNatManifest::load(&unknown).is_err());
    }

    #[test]
    fn refuses_manifests_verified_with_dictionary_or_ngram_fusion() {
        let dir = temp_dir("removed");
        write(&dir, "p.safetensors", "");
        write(&dir, "v.tsv", "");
        for extra in [
            r#","decode_defaults":{"beam_width":20,"dict_gamma":0.5}"#,
            r#","ngram":"lm.bin""#,
        ] {
            let m = write(
                &dir,
                "m.json",
                &manifest_body("p.safetensors", "v.tsv", extra),
            );
            let err = CtcNatManifest::load(&m).unwrap_err().to_string();
            assert!(err.contains("re-export"), "{err}");
        }
    }

    #[test]
    fn an_analyzer_manifest_is_a_packed_dictionarys() {
        let dir = temp_dir("packed");
        write(&dir, "system.dic.zst", "");
        let body = |extra: &str| {
            format!(
                r#"{{"schema":"{ANALYZER_SCHEMA}","model_family":"lattice_crf",
                "dictionary":{{"path":"system.dic.zst","format":"{DICTIONARY_PACKED}"}}{extra}}}"#
            )
        };
        let codes = r#","packed":{"pos":[["名詞","普通名詞"],["助詞","係助詞"]],"kana":"あい"}"#;
        let m = write(&dir, "ok.json", &body(codes));
        let a = AnalyzerManifest::load(&m).unwrap();
        assert_eq!(a.dictionary_format, DICTIONARY_PACKED);
        assert_eq!(a.dictionary_path, dir.join("system.dic.zst"));
        let p = a.packed;
        assert_eq!(p.pos[1], ["助詞".to_string(), "係助詞".to_string()]);
        assert_eq!(p.kana, "あい");
        for (name, text) in [
            ("nocodes.json", body("")),
            (
                "features.json",
                body(&format!(r#"{codes},"features":["pos1","pos2","reading"]"#)),
            ),
            (
                "alternates.json",
                body(&format!(r#"{codes},"alternates":"alternates.bin""#)),
            ),
            (
                "format.json",
                body(codes).replace(DICTIONARY_PACKED, "vibrato-zstd"),
            ),
            ("unknown.json", body(&format!(r#"{codes},"extra":1"#))),
            ("schema.json", body(codes).replace("lattice_crf", "ctc_nat")),
            (
                "absent.json",
                body(codes).replace("system.dic.zst", "none.zst"),
            ),
        ] {
            let m = write(&dir, name, &text);
            assert!(AnalyzerManifest::load(&m).is_err(), "{name}");
        }
    }

    #[test]
    fn a_translator_manifest_may_say_where_its_weights_came_from() {
        let dir = temp_dir("translator");
        std::fs::write(dir.join("t.safetensors"), b"").unwrap();
        std::fs::write(dir.join("t.pieces.tsv"), b"").unwrap();
        let body = |extra: &str| {
            format!(
                r#"{{"schema":"{TRANSLATOR_SCHEMA}","model_family":"{TRANSLATOR_FAMILY}","name":"t","weights":"t.safetensors","pieces":"t.pieces.tsv"{extra}}}"#
            )
        };
        let plain = TranslatorManifest::load(&write(&dir, "plain.json", &body(""))).unwrap();
        assert_eq!(plain.source, None);
        let m = write(
            &dir,
            "source.json",
            &body(r#","source":{"dev_name":"d","step":6000}"#),
        );
        let t = TranslatorManifest::load(&m).unwrap();
        assert_eq!(t.weights_path, dir.join("t.safetensors"));
        assert_eq!(t.source.unwrap()["step"], 6000);
        let unknown = write(&dir, "unknown.json", &body(r#","extra":1"#));
        assert!(TranslatorManifest::load(&unknown).is_err());
    }

    #[test]
    fn loads_symbol_rule_crf_and_reranker_sections() {
        let dir = temp_dir("crf-reranker");
        write(&dir, "m.encoder.safetensors", "");
        write(&dir, "m.vocab.hex.tsv", "");
        write(&dir, "m.crf.bin", "");
        write(&dir, "m.reranker.safetensors", "");
        write(&dir, "m.reranker.vocab.hex.tsv", "");
        write(&dir, "m.ar_step.safetensors", "");
        let load = |name: &str, extra: &str| {
            CtcNatManifest::load(&write(
                &dir,
                name,
                &manifest_body("m.encoder.safetensors", "m.vocab.hex.tsv", extra),
            ))
        };

        let m = load(
            "full.json",
            r#","decode_defaults":{"symbol_token":true,"symbol_rule":"v3"},"crf":{"path":"m.crf.bin","rank":16},"reranker":{"native":{"path":"m.reranker.safetensors","precision":"qg"},"vocab":"m.reranker.vocab.hex.tsv","decode_defaults":{"early_gate":2.8,"max_beam_cands":10,"diff_win_left":24,"diff_win_right":8,"w_fwd":0.35,"base_clip":0.0}}"#,
        )
        .unwrap();
        assert_eq!(m.decode_defaults.symbol_rule, Some(SymbolRule::V3));
        let (crf_path, rank) = m.crf.as_ref().expect("crf");
        assert_eq!(*crf_path, std::fs::canonicalize(dir.join("m.crf.bin")).unwrap());
        assert_eq!(*rank, 16);
        let r = m.reranker.as_ref().expect("reranker");
        assert_eq!(
            r.native_path,
            std::fs::canonicalize(dir.join("m.reranker.safetensors")).unwrap()
        );
        assert_eq!(
            r.vocab_path,
            std::fs::canonicalize(dir.join("m.reranker.vocab.hex.tsv")).unwrap()
        );
        assert_eq!(r.precision, "qg");
        assert_eq!(r.decode_defaults.early_gate, Some(2.8));
        assert_eq!(r.decode_defaults.max_beam_cands, Some(10));
        assert_eq!(r.decode_defaults.diff_win_left, Some(24));
        assert_eq!(r.decode_defaults.diff_win_right, Some(8));
        assert_eq!(r.decode_defaults.w_fwd, Some(0.35));
        assert_eq!(r.decode_defaults.base_clip, Some(0.0));
        assert_eq!(r.decode_defaults.w_rev, None);

        // Reject zero CRF rank, missing CRF file, CRF+AR combo, bad reranker precision, traversal, unknown key
        assert!(load("crf-zero.json", r#","crf":{"path":"m.crf.bin","rank":0}"#).is_err());
        assert!(load("crf-miss.json", r#","crf":{"path":"none.bin","rank":16}"#).is_err());
        assert!(load(
            "crf-ar.json",
            r#","crf":{"path":"m.crf.bin","rank":16},"ar_decoder":{"native":{"path":"m.ar_step.safetensors","precision":"int8"},"layers":1,"heads":6,"head_dim":32,"max_positions":128,"bos_id":3,"eos_id":2,"top_k":32}"#
        )
        .is_err());
        assert!(load(
            "rr-bad-prec.json",
            r#","reranker":{"native":{"path":"m.reranker.safetensors","precision":"fp16"},"vocab":"m.reranker.vocab.hex.tsv"}"#
        )
        .is_err());
        assert!(load(
            "rr-traversal.json",
            r#","reranker":{"native":{"path":"../m.reranker.safetensors","precision":"qg"},"vocab":"m.reranker.vocab.hex.tsv"}"#
        )
        .is_err());
        assert!(load(
            "rr-unknown.json",
            r#","reranker":{"native":{"path":"m.reranker.safetensors","precision":"qg"},"vocab":"m.reranker.vocab.hex.tsv","decode_defaults":{"bogus":1}}"#
        )
        .is_err());

        // Standalone Stage-2 reranker manifest (`neo-ime-charlm-export-v1`)
        let standalone = write(
            &dir,
            "r.manifest.json",
            r#"{"schema":"neo-ime-charlm-export-v1","model_family":"charlm","native":{"path":"m.reranker.safetensors","precision":"qg"},"vocab":"m.reranker.vocab.hex.tsv","decode_defaults":{"early_gate":3.2,"cand_margin":4.0,"max_beam_cands":10,"diff_win_left":28,"diff_win_right":10,"max_fwd_nodes":64,"w_fwd":0.55}}"#,
        );
        let sr = Reranker::load(&standalone).expect("standalone reranker manifest");
        assert_eq!(sr.precision, "qg");
        assert_eq!(sr.decode_defaults.w_fwd, Some(0.55));
        assert_eq!(
            sr.native_path,
            std::fs::canonicalize(dir.join("m.reranker.safetensors")).unwrap()
        );
        assert!(Reranker::load(&write(
            &dir,
            "r_bad.manifest.json",
            r#"{"schema":"neo-ime-charlm-export-v1","model_family":"charlm","native":{"path":"../m.reranker.safetensors","precision":"qg"},"vocab":"m.reranker.vocab.hex.tsv"}"#
        ))
        .is_err());
    }
}
