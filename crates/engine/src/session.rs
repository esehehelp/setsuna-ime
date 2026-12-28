//! Engine session: a CTC-NAT artifact loaded through its manifest, its
//! resolved decode settings, and the entry point that runs the conversion
//! pipeline (`crate::pipeline`) for one request.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};

use anyhow::{bail, Context, Result};
use setsuna_artifact::{CtcNatManifest, DecodeDefaults, SymbolRule};

use crate::candidate::{Candidate, CandidateSource};
use crate::pipeline::artifact_load::Model;
use crate::pipeline::crf::CrfTables;
use crate::pipeline::reranker::NativeReranker;
use crate::pipeline::{
    ar, artifact_load, chunk, correct, ctc_score, decode, joint, pool, proposal, symtoken,
};
use crate::tokenizer::SharedCharTokenizer;

/// One conversion: a hiragana reading and its left context.
#[derive(Debug, Clone, Copy)]
pub struct ConversionRequest<'a> {
    pub context: &'a str,
    pub reading: &'a str,
    /// 0 for a conversion; n > 0 asks for more candidates of the same
    /// request: the beam and the candidate limit widened by
    /// `CONTINUE_STEP * n`, over the proposal already computed for it.
    pub continue_beam: usize,
}

/// How much each `continue_beam` step widens the beam and the candidates.
pub const CONTINUE_STEP: usize = 10;

/// Candidates after the display limit, best first, with the timings of the
/// conversion that produced them.
#[derive(Debug, Clone)]
pub struct CandidateSet {
    pub candidates: Vec<Candidate>,
    /// What the reading corrector made of the reading, when there is one.
    pub correction: Option<correct::Correction>,
}

/// The AR search's default beam threshold in nats: on the standard sets of 2026-11-12 the AR model's top 1 and
/// top 5 were those of the search without one, in half the time (one thread, AJIMEE, p50 2.7 ms against 5.6); what
/// it drops lies e^8 below the best.
const AR_MARGIN: f32 = 8.0;

const TOP_K_PER_STEP: usize = 16;

/// A reading corrector (`pipeline::correct`): a CTC model over the conversion model's vocabulary, read greedily
/// over the reading and its context before the conversion, with the last reading's correction kept (a request for
/// more candidates of it, or the same request again, does not run it again).
struct Corrector {
    /// The corrector's own session (its manifest's decode settings: context length, blacklist, symbol token).
    session: Box<EngineSession>,
    manifest: PathBuf,
    threshold: f32,
    last: Option<(String, String, correct::Correction)>,
}

/// Resolved decode settings of a session.
#[derive(Debug, Clone)]
pub struct DecodeConfig {
    /// Per-position AR pruning threshold in nats.
    pub ar_margin: f32,
    /// Prefix-beam width; 1 means true CTC greedy collapse.
    pub beam_width: usize,
    pub top_k_per_step: usize,
    /// Maximum returned candidates.
    pub max_candidates: usize,
    /// Maximum left-context characters fed to the model.
    pub max_context: usize,
    /// Token ids whose log-prob is forced to -inf before decoding.
    pub vocab_blacklist: Vec<u32>,
    pub symbol_token: bool,
    pub symbol_rule: SymbolRule,
}

impl DecodeConfig {
    fn of(d: &DecodeDefaults) -> Self {
        Self {
            ar_margin: d.ar_margin.unwrap_or(AR_MARGIN),
            beam_width: d.beam_width.unwrap_or(1).max(1),
            top_k_per_step: d.top_k_per_step.unwrap_or(TOP_K_PER_STEP).max(1),
            max_candidates: d.top_k.unwrap_or(5).max(1),
            max_context: d.max_context.unwrap_or(64),
            vocab_blacklist: d.vocab_blacklist.clone().unwrap_or_default(),
            symbol_token: d.symbol_token.unwrap_or(false),
            symbol_rule: d.symbol_rule.unwrap_or(SymbolRule::V2),
        }
    }

    /// Candidates kept per span before the display cut: the whole beam, so a
    /// chunk's re-splice sees every hypothesis.
    fn pool_limit(&self) -> usize {
        self.beam_width.max(self.max_candidates)
    }
}

const BESIDE_CPUS: usize = 4;

fn converts_beside() -> bool {
    !cfg!(target_os = "android")
        && std::thread::available_parallelism().is_ok_and(|n| n.get() >= BESIDE_CPUS)
}

struct Asked {
    config: DecodeConfig,
    context: String,
    reading: String,
    said: String,
    continue_beam: usize,
}

struct Beside {
    ask: mpsc::Sender<Asked>,
    answers: mpsc::Receiver<Result<CandidateSet>>,
}

impl Beside {
    fn start(
        mut convert: impl FnMut(Asked) -> Result<CandidateSet> + Send + 'static,
    ) -> Option<Self> {
        let (ask, asked) = mpsc::channel::<Asked>();
        let (answer, answers) = mpsc::channel();
        std::thread::Builder::new()
            .name("convert-beside".into())
            .spawn(move || {
                while let Ok(a) = asked.recv() {
                    if answer.send(convert(a)).is_err() {
                        return;
                    }
                }
            })
            .ok()?;
        Some(Self { ask, answers })
    }
}

type SegmentScore = Arc<dyn Fn(&str, &mut [Candidate]) + Send + Sync>;

pub struct EngineSession {
    segment_score: Option<(SegmentScore, bool)>,
    pub tokenizer: Arc<SharedCharTokenizer>,
    /// The proposal graph (CTC) or the AR decoder's graphs.
    model: Arc<Model>,
    /// Optional CTC-CRF transition table loaded from `manifest.crf`.
    crf: Option<Arc<CrfTables>>,
    /// Optional Stage-2 neural reranker loaded from `--reranker` or `manifest.reranker`.
    reranker: Option<NativeReranker>,
    reranker_source: Option<PathBuf>,
    /// Positional-table size of the model (manifest `max_seq_len`).
    pub seq_len: usize,
    pub config: DecodeConfig,
    /// Candidates of the chunks of long readings, by (context, reading,
    /// beam width).
    chunk_cache: HashMap<(String, String, usize), Vec<Candidate>>,
    /// Two-slot LRU cache of recent span proposals: a `continue_beam` request
    /// (or both readings of a reading-corrected conversion) decodes again
    /// without re-running the encoder.
    last_proposals: ProposalCache,
    corrector: Option<Corrector>,
    beside: Option<Beside>,
    alone: bool,
}

/// A proposal with what it was computed for.
struct LastProposal {
    context: String,
    reading: String,
    greedy: bool,
    proposal: proposal::ProposalOutput,
    frame_reading: Vec<u32>,
}

/// Two-slot LRU cache of recent span proposals so a reading corrector's
/// `first` / `other` pair does not evict each other before `continue_beam`.
#[derive(Default)]
struct ProposalCache {
    slots: [Option<LastProposal>; 2],
    /// The settings its proposals were made with.
    settings: ProposalSettings,
}

/// What a proposal depends on besides its key (context, reading, greedy): the session's settings, which a
/// caller of the library may change between conversions (the daemon never does).
#[derive(Default, PartialEq)]
struct ProposalSettings {
    max_context: usize,
    top_k: usize,
    vocab_blacklist: Vec<u32>,
}

impl ProposalCache {
    /// Empty the cache when its proposals were made with other settings.
    fn settings(&mut self, max_context: usize, top_k: usize, vocab_blacklist: &[u32]) {
        let s = &self.settings;
        if s.max_context != max_context || s.top_k != top_k || s.vocab_blacklist != vocab_blacklist
        {
            self.slots = [None, None];
            self.settings = ProposalSettings {
                max_context,
                top_k,
                vocab_blacklist: vocab_blacklist.to_vec(),
            };
        }
    }

    fn get(&mut self, context: &str, reading: &str, greedy: bool) -> Option<&LastProposal> {
        let idx = self.slots.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|p| p.greedy == greedy && p.context == context && p.reading == reading)
        })?;
        if idx == 1 {
            self.slots.swap(0, 1);
        }
        self.slots[0].as_ref()
    }

    fn insert(&mut self, entry: LastProposal) {
        self.slots[1] = self.slots[0].take();
        self.slots[0] = Some(entry);
    }

    fn mru(&self) -> Option<&LastProposal> {
        self.slots[0].as_ref()
    }
}

/// Chunk results [`EngineSession`] keeps before starting over.
const CHUNK_CACHE: usize = 64;

impl EngineSession {
    /// Install a reading prior when starting the session, before its first conversion.
    pub fn with_segment_score(
        mut self,
        score: impl Fn(&str, &mut [Candidate]) + Send + Sync + 'static,
    ) -> Self {
        self.segment_score = Some((Arc::new(score), true));
        self.chunk_cache.clear();
        self.beside = None;
        self
    }

    pub fn enable_segment_score(&mut self, enabled: bool) {
        if let Some((_, active)) = &mut self.segment_score {
            if *active != enabled {
                *active = enabled;
                self.chunk_cache.clear();
                self.beside = None;
            }
        }
    }

    pub fn from_manifest(manifest: &CtcNatManifest) -> Result<Self> {
        Self::from_manifest_with_corrector(manifest, None, None)
    }

    pub fn from_manifest_with_corrector(
        manifest: &CtcNatManifest,
        corrector: Option<&Path>,
        corrector_threshold: Option<f32>,
    ) -> Result<Self> {
        Self::from_manifest_with_options(manifest, corrector, corrector_threshold, None)
    }

    pub fn from_manifest_with_options(
        manifest: &CtcNatManifest,
        corrector: Option<&Path>,
        corrector_threshold: Option<f32>,
        reranker_manifest: Option<&Path>,
    ) -> Result<Self> {
        if corrector_threshold.is_some_and(f32::is_nan) {
            bail!("the reading corrector's threshold is not a number");
        }
        let mut session = Self::build(manifest)?;
        if let Some(path) = reranker_manifest {
            let r = setsuna_artifact::Reranker::load(path)
                .with_context(|| format!("load the reranker's manifest {}", path.display()))?;
            session.reranker = Some(NativeReranker::load(&r)?);
            session.reranker_source = Some(path.to_path_buf());
        }
        session.corrector = if let Some(path) = corrector {
            let m = CtcNatManifest::load(path).with_context(|| {
                format!("load the reading corrector's manifest {}", path.display())
            })?;
            let threshold = corrector_threshold
                .or(m.decode_defaults.corrector_threshold)
                .unwrap_or(f32::INFINITY);
            Some(Self::load_corrector(&m, path, threshold)?)
        } else if let Some(b) = &manifest.corrector {
            Some(Self::load_corrector(
                &b.manifest,
                &b.manifest.proposal_native_path,
                corrector_threshold.unwrap_or(b.threshold),
            )?)
        } else {
            None
        };
        Ok(session)
    }

    /// The Stage-2 reranker's source (its standalone manifest, or bundled weights path), when loaded.
    pub fn reranker(&self) -> Option<&Path> {
        self.reranker_source.as_deref()
    }

    /// The reading corrector's source (its manifest, or the bundled corrector's graph) and threshold, when there is one.
    pub fn corrector(&self) -> Option<(&Path, f32)> {
        self.corrector
            .as_ref()
            .map(|c| (c.manifest.as_path(), c.threshold))
    }

    fn build(manifest: &CtcNatManifest) -> Result<Self> {
        let (tokenizer, model) = artifact_load::load(manifest)?;
        let config = DecodeConfig::of(&manifest.decode_defaults);
        if config.symbol_token {
            let mut buf = [0u8; 4];
            let token: &str = symtoken::SYMBOL_TOKEN.encode_utf8(&mut buf);
            // Without it the token reaches the model as [UNK] (or as bytes it
            // never saw as one); blacklisted, no run of symbols comes back.
            let Some(&id) = tokenizer.token_to_id.get(token) else {
                bail!(
                    "symbol_token is on but the vocabulary of {} has no {token} token",
                    manifest.manifest_path.display()
                );
            };
            if config.vocab_blacklist.contains(&id) {
                bail!(
                    "symbol_token is on but vocab_blacklist forbids the {token} token (id {id}); \
                     drop it from the blacklist"
                );
            }
        }
        let crf = manifest
            .crf
            .as_ref()
            .map(|(path, rank)| CrfTables::load(path, *rank, tokenizer.vocab_size()).map(Arc::new))
            .transpose()?;
        let reranker_source = manifest.reranker.as_ref().map(|r| r.native_path.clone());
        let reranker = manifest
            .reranker
            .as_ref()
            .map(NativeReranker::load)
            .transpose()?;
        Ok(Self {
            tokenizer: Arc::new(tokenizer),
            model: Arc::new(model),
            crf,
            reranker,
            reranker_source,
            segment_score: None,
            seq_len: manifest.max_seq_len,
            config,
            chunk_cache: HashMap::new(),
            last_proposals: ProposalCache::default(),
            corrector: None,
            beside: None,
            alone: !converts_beside(),
        })
    }

    fn twin(&self) -> Self {
        Self {
            tokenizer: self.tokenizer.clone(),
            model: self.model.clone(),
            crf: self.crf.clone(),
            reranker: self.reranker.as_ref().map(NativeReranker::twin),
            reranker_source: self.reranker_source.clone(),
            segment_score: self.segment_score.clone(),
            seq_len: self.seq_len,
            config: self.config.clone(),
            chunk_cache: HashMap::new(),
            last_proposals: ProposalCache::default(),
            corrector: None,
            beside: None,
            alone: true,
        }
    }

    fn ask_beside(&mut self, request: ConversionRequest<'_>, said: &str) -> bool {
        if self.alone {
            return false;
        }
        if self.beside.is_none() {
            let mut twin = self.twin();
            self.beside = Beside::start(move |a| {
                twin.config = a.config;
                twin.convert_with_prefix(
                    ConversionRequest {
                        context: &a.context,
                        reading: &a.reading,
                        continue_beam: a.continue_beam,
                    },
                    Some(&a.said),
                )
            });
        }
        let asked = Asked {
            config: self.config.clone(),
            context: request.context.to_string(),
            reading: request.reading.to_string(),
            said: said.to_string(),
            continue_beam: request.continue_beam,
        };
        let sent = self
            .beside
            .as_ref()
            .is_some_and(|b| b.ask.send(asked).is_ok());
        self.alone = !sent;
        sent
    }

    fn answer_beside(&mut self) -> Option<Result<CandidateSet>> {
        let answer = self.beside.as_ref().and_then(|b| b.answers.recv().ok());
        if answer.is_none() {
            self.beside = None;
            self.alone = true;
        }
        answer
    }

    /// The reading corrector's session from its manifest (its own decode defaults; no corrector of its
    /// own): a CTC model. Its vocabulary need not be the conversion model's: what it gives is a reading. `source`
    /// names it (its manifest, or a bundled corrector's graph).
    fn load_corrector(
        corrector_manifest: &CtcNatManifest,
        source: &Path,
        threshold: f32,
    ) -> Result<Corrector> {
        let path = source;
        let session = Self::build(corrector_manifest)
            .with_context(|| format!("load the reading corrector from {}", path.display()))?;
        if !matches!(*session.model, Model::Ctc(_)) {
            bail!(
                "the reading corrector {} is not a CTC model (it has an AR decoder)",
                path.display()
            );
        }
        Ok(Corrector {
            session: Box::new(session),
            manifest: path.to_path_buf(),
            threshold,
            last: None,
        })
    }

    /// As a reading corrector: the greedy output for `reading` after `context` (each run of symbols one token and
    /// put back, with symbol token on), log P(output) and log P(`reading`) under this model over the same frames
    /// less one constant (`proposal::greedy_scores`, `ctc_score`; -inf where no alignment fits), and the graph's time
    /// in ms. `None` for a reading the model does not take in one pass, or with a token its logits leave out (a head
    /// cut to the tokens of readings, manifest `proposal.logit_ids`: it could not give that reading back).
    fn correct_reading(
        &mut self,
        context: &str,
        reading: &str,
    ) -> Result<Option<(String, f32, f32)>> {
        let cfg = &self.config;
        let tokenized = cfg
            .symbol_token
            .then(|| symtoken::tokenize_by(reading, cfg.symbol_rule));
        let text = tokenized.as_ref().map_or(reading, |t| t.text.as_str());
        let Ok(encoded) = proposal::encode(
            &self.tokenizer,
            self.seq_len,
            cfg.max_context,
            context,
            text,
        ) else {
            return Ok(None);
        };
        // the reading's tokens: what follows [SEP]
        let (ids, actual) = (&encoded.0, encoded.2);
        let sep = ids[1..actual]
            .iter()
            .position(|&id| id == self.tokenizer.sep_id as i64)
            .map_or(actual, |i| i + 2);
        let typed: Vec<u32> = ids[sep..actual].iter().map(|&id| id as u32).collect();
        let Model::Ctc(runner) = &*self.model else {
            bail!("a reading corrector is a CTC model");
        };
        if let Some(columns) = runner.logit_ids() {
            if typed.iter().any(|id| columns.binary_search(id).is_err()) {
                return Ok(None);
            }
        }
        let (path, scores) =
            runner.greedy_log_probs(&self.tokenizer, encoded, &cfg.vocab_blacklist, &typed)?;
        let forward = ctc_score::Forward::new(&scores);
        let (score_fix, score_typed) = (
            forward.log_likelihood(&path),
            forward.log_likelihood(&typed),
        );
        let raw = self.tokenizer.decode(&path);
        let corrected = tokenized.map_or(raw.clone(), |t| t.restore(&raw));
        Ok(Some((corrected, score_fix, score_typed)))
    }

    /// Convert one request: the pipeline's candidates, cut to the display
    /// limit. A reading longer than a chunk (`chunk::MAX_CHUNK`, or what the
    /// model's sequence holds less [CLS] and [SEP]) is converted chunk by
    /// chunk, a sentence after another. With symbol token, every run of
    /// symbols is read as one token. A
    /// `continue_beam` request decodes with a wider beam and returns more
    /// candidates; which of them are new is the caller's to tell.
    ///
    /// With a reading corrector, the reading goes through it first: when it
    /// changes the reading, both readings are converted, the one it picks
    /// first (`pipeline::correct`), and their candidates merged, every
    /// candidate's reading positions on the reading requested.
    pub fn convert(&mut self, request: ConversionRequest<'_>) -> Result<CandidateSet> {
        if self.corrector.is_none() || !correct::reads(request.reading) {
            return self.convert_reading(request);
        }
        let correction = self.correction(request.context, request.reading)?;
        let mut set = if correction.changed {
            let (first, other) = if correction.applied {
                (correction.reading.as_str(), request.reading)
            } else {
                (request.reading, correction.reading.as_str())
            };
            let limit = self.config.max_candidates + CONTINUE_STEP * request.continue_beam;
            let mut set = self.convert_reading(ConversionRequest {
                reading: first,
                ..request
            })?;
            let mut other_set = self.convert_reading(ConversionRequest {
                reading: other,
                ..request
            })?;
            // positions on the reading as requested, the frontend's
            let corrected = if correction.applied {
                &mut set.candidates
            } else {
                &mut other_set.candidates
            };
            correct::to_typed_positions(
                corrected,
                &correct::typed_positions(request.reading, &correction.reading),
            );
            set.candidates = correct::merge(set.candidates, other_set.candidates, limit);
            set
        } else {
            self.convert_reading(request)?
        };
        set.correction = Some(correction);
        Ok(set)
    }

    pub fn convert_after(
        &mut self,
        request: ConversionRequest<'_>,
        said: &str,
        said_reading: &str,
    ) -> Result<CandidateSet> {
        let joined = said_reading.chars().count() + request.reading.chars().count();
        let fits = joined <= chunk::MAX_CHUNK.min(self.seq_len.saturating_sub(2));
        let Some(before) = request.context.strip_suffix(said) else {
            return self.convert(request);
        };
        if said.is_empty() || said_reading.is_empty() || !fits || self.config.beam_width <= 1 {
            return self.convert(request);
        }
        let reading = format!("{said_reading}{}", request.reading);
        let with_said = ConversionRequest {
            context: before,
            reading: &reading,
            continue_beam: request.continue_beam,
        };
        let asked = self.ask_beside(with_said, said);
        let set = self.convert(request);
        let theirs = match asked.then(|| self.answer_beside()).flatten() {
            Some(theirs) => theirs,
            None => self.convert_with_prefix(with_said, Some(said)),
        };
        let (mut set, theirs) = (set?, theirs?);
        let shift = said_reading.chars().count() as u32;
        let rest = theirs
            .candidates
            .into_iter()
            .filter_map(|c| joint::rest_of(c, said, shift))
            .collect();
        let limit = self.config.max_candidates + CONTINUE_STEP * request.continue_beam;
        set.candidates = joint::combine(set.candidates, rest, limit);
        Ok(set)
    }

    /// The reading corrector's verdict on `reading` after `context` (the last one again when asked for once more)
    /// and its graph's time in ms (0 when kept). A session with a corrector only.
    fn correction(&mut self, context: &str, reading: &str) -> Result<correct::Correction> {
        let c = self
            .corrector
            .as_mut()
            .expect("a session with a reading corrector");
        if let Some((ctx, rd, kept)) = &c.last {
            if ctx == context && rd == reading {
                return Ok(kept.clone());
            }
        }
        let correction = match c.session.correct_reading(context, reading)? {
            None => correct::Correction::unchanged(reading),
            Some((corrected, score_fix, score_typed)) => {
                correct::Correction::judged(reading, corrected, score_fix, score_typed, c.threshold)
            }
        };
        c.last = Some((context.to_string(), reading.to_string(), correction.clone()));
        Ok(correction)
    }

    /// [`Self::convert`] of the reading as given.
    fn convert_reading(&mut self, request: ConversionRequest<'_>) -> Result<CandidateSet> {
        self.convert_with_prefix(request, None)
    }

    fn convert_with_prefix(
        &mut self,
        request: ConversionRequest<'_>,
        said: Option<&str>,
    ) -> Result<CandidateSet> {
        if request.continue_beam == 0 {
            return self.convert_at(request, said);
        }
        let saved = self.config.clone();
        let extra = CONTINUE_STEP * request.continue_beam;
        self.config.beam_width += extra;
        self.config.max_candidates += extra;
        let out = self.convert_at(request, said);
        self.config = saved;
        out
    }

    fn convert_at(
        &mut self,
        request: ConversionRequest<'_>,
        said: Option<&str>,
    ) -> Result<CandidateSet> {
        let max_chunk = chunk::MAX_CHUNK.min(self.seq_len.saturating_sub(2));
        let chunks = chunk::split_with_tokens_by(
            request.reading,
            max_chunk,
            self.seq_len.saturating_sub(2),
            self.config.symbol_token,
            self.config.symbol_rule,
            |c| {
                if self.tokenizer.has_char(c) {
                    1
                } else {
                    let mut buf = [0u8; 4];
                    self.tokenizer
                        .encode_with_byte_fallback(c.encode_utf8(&mut buf))
                        .len()
                }
            },
        )?;
        let mut candidates = if chunks.len() > 1 {
            let pool_limit = self.config.pool_limit();
            chunk::convert_chunks(request.context, &chunks, pool_limit, |c, r| {
                self.convert_chunk(c, r)
            })?
        } else {
            self.convert_segment(request.context, request.reading, said)?
        };
        candidates.truncate(self.config.max_candidates);
        Ok(CandidateSet {
            candidates,
            correction: None,
        })
    }

    /// A chunk's candidates. Remembered: while a long reading is typed, the
    /// chunks before the last keep their reading and context.
    fn convert_chunk(&mut self, context: &str, reading: &str) -> Result<Vec<Candidate>> {
        let key = (
            context.to_string(),
            reading.to_string(),
            self.config.beam_width,
        );
        if let Some(hit) = self.chunk_cache.get(&key) {
            return Ok(hit.clone());
        }
        let candidates = self.convert_segment(context, reading, None)?;
        if self.chunk_cache.len() >= CHUNK_CACHE {
            self.chunk_cache.clear();
        }
        self.chunk_cache.insert(key, candidates.clone());
        Ok(candidates)
    }

    /// A reading the model takes in one sequence: with symbol
    /// token, one pass over it with its runs of symbols as tokens; else one
    /// pass of the pipeline. Candidates up to the pool limit.
    fn convert_segment(
        &mut self,
        context: &str,
        reading: &str,
        said: Option<&str>,
    ) -> Result<Vec<Candidate>> {
        let mut candidates = if self.config.symbol_token {
            self.convert_tokenized(context, reading)?
        } else {
            self.convert_span(context, reading)?
        };
        if let Some((score, true)) = &self.segment_score {
            score(reading, &mut candidates);
        }
        if let Some(reranker) = self.reranker.as_mut() {
            if said.is_some_and(|prefix| !joint::can_extend(&candidates, prefix)) {
                return Ok(Vec::new());
            }
            reranker.rescore_candidates(context, &mut candidates);
        }
        Ok(candidates)
    }

    /// Symbol token: one pass of the pipeline over the reading with each run
    /// of symbols as one token (the context as typed), and the runs put back
    /// into every candidate (`symtoken::Tokenized::restore_candidates`: a
    /// token past the runs dropped, the reading positions moved to the
    /// reading, duplicates after restoring dropped). The frames' reading
    /// indices are moved to the reading too; their inputs stay the tokens
    /// the model read. Run even on a reading without symbols, so a stray
    /// token in an output is dropped.
    fn convert_tokenized(&mut self, context: &str, reading: &str) -> Result<Vec<Candidate>> {
        let tokenized = symtoken::tokenize_by(reading, self.config.symbol_rule);
        let candidates = self.convert_span(context, &tokenized.text)?;
        Ok(tokenized.restore_candidates(&candidates))
    }

    /// One pass of the pipeline over a symbol-free reading: proposal, decode,
    /// candidates.
    fn convert_span(&mut self, context: &str, reading: &str) -> Result<Vec<Candidate>> {
        if reading.is_empty() {
            return Ok(Vec::new());
        }
        if matches!(*self.model, Model::Ar(_)) {
            return self.convert_span_ar(context, reading);
        }
        let cfg = &self.config;
        let greedy = cfg.beam_width <= 1;
        self.last_proposals
            .settings(cfg.max_context, cfg.top_k_per_step, &cfg.vocab_blacklist);
        if self.last_proposals.get(context, reading, greedy).is_none() {
            let encoded = proposal::encode(
                &self.tokenizer,
                self.seq_len,
                cfg.max_context,
                context,
                reading,
            )?;
            let frame_reading =
                proposal::frame_reading(&self.tokenizer, &encoded.0, encoded.2, reading);
            let Model::Ctc(runner) = &*self.model else {
                unreachable!("an AR model returned above")
            };
            let proposal = runner.run(
                &self.tokenizer,
                encoded,
                &cfg.vocab_blacklist,
                cfg.top_k_per_step,
                greedy,
            )?;
            self.last_proposals.insert(LastProposal {
                context: context.to_string(),
                reading: reading.to_string(),
                greedy,
                proposal,
                frame_reading,
            });
        }
        let last = self.last_proposals.mru().expect("stored or promoted above");
        let (proposal, frame_reading) = (&last.proposal, &last.frame_reading);
        let hyps = decode::hypotheses_crf(
            proposal,
            self.tokenizer.blank_id,
            cfg.beam_width,
            cfg.top_k_per_step,
            self.crf.as_deref(),
        );
        let mut candidates = pool::candidates(
            hyps,
            greedy,
            proposal,
            reading,
            &self.tokenizer,
            frame_reading,
        );
        candidates.truncate(cfg.pool_limit());
        Ok(candidates)
    }

    /// [`Self::convert_span`] for a model with an AR decoder (`pipeline::ar`): the encoder graph once, then the
    /// beam over the step graph (`beam_width` live hypotheses, `top_k_per_step` next tokens each, until the pool's
    /// worth closed), the hypotheses decoded best first (empty and duplicate texts dropped; the reading and its
    /// katakana when nothing is left). The special ids but the end and the blacklist are never written. No reading
    /// positions.
    fn convert_span_ar(&mut self, context: &str, reading: &str) -> Result<Vec<Candidate>> {
        let cfg = &self.config;
        let tok = &self.tokenizer;
        let encoded = proposal::encode(tok, self.seq_len, cfg.max_context, context, reading)?;
        let input_len = encoded.2;
        let Model::Ar(runner) = &*self.model else {
            unreachable!("called for AR models")
        };
        let mut forbidden: Vec<u32> = vec![
            tok.pad_id,
            tok.unk_id,
            tok.cls_id,
            tok.blank_id,
            tok.mask_id,
        ];
        forbidden.extend(cfg.vocab_blacklist.iter().copied());
        let search = ar::ArSearch {
            bos: runner.spec.bos,
            eos: runner.spec.eos,
            beam: cfg.beam_width,
            top_k: cfg.top_k_per_step,
            // as the model's own greedy decode (ar_generate): at most the input's length
            max_len: input_len,
            want: cfg.pool_limit(),
            forbidden,
            margin: Some(cfg.ar_margin),
        };
        let hyps = runner.run(encoded, &search)?;
        let source = if cfg.beam_width <= 1 {
            CandidateSource::Greedy
        } else {
            CandidateSource::Beam
        };
        let mut seen: HashSet<String> = HashSet::new();
        let mut candidates: Vec<Candidate> = hyps
            .into_iter()
            .filter_map(|h| {
                let text = pool::ar_text(tok, &h.ids);
                (!text.is_empty() && seen.insert(text.clone())).then(|| Candidate {
                    text,
                    score: h.score,
                    source,
                    reading_pos: Vec::new(),
                })
            })
            .collect();
        if candidates.is_empty() {
            candidates = pool::fallback(reading);
        }
        candidates.truncate(cfg.pool_limit());
        Ok(candidates)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_manifest() -> CtcNatManifest {
        CtcNatManifest::load(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/ctc_nat_manifest/model.manifest.json"),
        )
        .unwrap()
    }

    #[test]
    fn what_is_asked_beside_is_answered_until_the_thread_is_gone() {
        let ask = |b: &Beside, reading: &str| {
            b.ask
                .send(Asked {
                    config: DecodeConfig::of(&DecodeDefaults::default()),
                    context: String::new(),
                    reading: reading.into(),
                    said: String::new(),
                    continue_beam: 0,
                })
                .is_ok()
        };
        let beside = Beside::start(|a| {
            assert!(a.reading != "だめ");
            Ok(CandidateSet {
                candidates: pool::fallback(&a.reading),
                correction: None,
            })
        })
        .unwrap();
        for reading in ["あ", "かな"] {
            assert!(ask(&beside, reading));
            let set = beside.answers.recv().unwrap().unwrap();
            assert_eq!(set.candidates[0].text, reading);
        }
        assert!(ask(&beside, "だめ"));
        assert!(beside.answers.recv().is_err());
        assert!(!ask(&beside, "あ"));
    }

    #[test]
    fn a_corrector_threshold_that_is_not_a_number_is_refused() {
        let err =
            EngineSession::from_manifest_with_corrector(&fixture_manifest(), None, Some(f32::NAN))
                .err()
                .expect("refused");
        assert!(err.to_string().contains("threshold"), "{err:#}");
    }

    #[test]
    fn the_manifest_beats_the_engine_default() {
        let manifest = DecodeDefaults {
            ar_margin: Some(2.75),
            beam_width: Some(20),
            top_k: Some(10),
            vocab_blacklist: Some(vec![724]),
            symbol_token: Some(true),
            ..DecodeDefaults::default()
        };
        let cfg = DecodeConfig::of(&manifest);
        assert_eq!((cfg.beam_width, cfg.max_candidates), (20, 10));
        assert_eq!(cfg.vocab_blacklist, [724]);
        assert!(cfg.symbol_token);
        assert_eq!((cfg.max_context, cfg.top_k_per_step), (64, TOP_K_PER_STEP));
        assert_eq!(cfg.pool_limit(), 20);
        assert_eq!(cfg.ar_margin, 2.75);
        let none = DecodeConfig::of(&DecodeDefaults::default());
        assert_eq!(none.ar_margin, 8.0);
        assert_eq!((none.beam_width, none.max_candidates), (1, 5));
        assert!(!none.symbol_token && none.vocab_blacklist.is_empty());
    }

    #[test]
    fn zero_widths_are_clamped() {
        let cfg = DecodeConfig::of(&DecodeDefaults {
            beam_width: Some(0),
            top_k: Some(0),
            top_k_per_step: Some(0),
            ..DecodeDefaults::default()
        });
        assert_eq!(
            (cfg.beam_width, cfg.max_candidates, cfg.top_k_per_step),
            (1, 1, 1)
        );
        assert_eq!(cfg.pool_limit(), 1);
    }

    #[test]
    fn proposal_cache_keeps_two_readings_warm_lru() {
        let entry = |ctx: &str, rd: &str, greedy: bool, len: usize| LastProposal {
            context: ctx.into(),
            reading: rd.into(),
            greedy,
            proposal: proposal::ProposalOutput {
                steps: Vec::new(),
                frames: Vec::new(),
                input_len: len,
            },
            frame_reading: Vec::new(),
        };
        let mut cache = ProposalCache::default();
        cache.insert(entry("ctx", "first", false, 1));
        cache.insert(entry("ctx", "other", false, 2));
        // Alternating between the two readings hits both without eviction (reading corrector + continue_beam)
        assert_eq!(
            cache
                .get("ctx", "first", false)
                .map(|p| p.proposal.input_len),
            Some(1)
        );
        assert_eq!(
            cache
                .get("ctx", "other", false)
                .map(|p| p.proposal.input_len),
            Some(2)
        );
        // Greedy mismatches do not hit
        assert!(cache.get("ctx", "other", true).is_none());
        // Other settings empty it, the same ones keep it
        cache.settings(64, 16, &[]);
        cache.insert(entry("ctx", "other", false, 2));
        cache.settings(64, 16, &[]);
        assert!(cache.get("ctx", "other", false).is_some());
        cache.settings(0, 16, &[]);
        assert!(cache.get("ctx", "other", false).is_none());
        cache.insert(entry("ctx", "other", false, 2));
        cache.settings(0, 16, &[7]);
        assert!(cache.get("ctx", "other", false).is_none());
        cache.insert(entry("ctx", "first", false, 1));
        cache.insert(entry("ctx", "other", false, 2));
        // Inserting a third reading evicts the LRU ("first"), keeping MRU ("other") and the new one ("third")
        cache.insert(entry("ctx", "third", false, 3));
        assert!(cache.get("ctx", "first", false).is_none());
        assert_eq!(
            cache
                .get("ctx", "other", false)
                .map(|p| p.proposal.input_len),
            Some(2)
        );
        assert_eq!(
            cache
                .get("ctx", "third", false)
                .map(|p| p.proposal.input_len),
            Some(3)
        );
    }
}
