//! setsuna-engine: CTC-NAT inference daemon (the engine's own implementation, no ONNX Runtime).
//!
//! Drives a `setsuna_engine::EngineSession` from JSONL stdio (daemon mode)
//! or a named pipe shared by every app of a Windows login (serve mode, the same
//! lines). With `--analyzer`, the daemon also answers `analyze`
//! requests (text -> words with their readings, `setsuna_analyzer`), and with
//! `--translator`, `translate` / `pretranslate` requests (Japanese -> English,
//! `setsuna_engine::translate`), so the one process a login shares holds their
//! weights once.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use setsuna_analyzer::{Analyzer, Token};
use setsuna_artifact::CtcNatManifest;
use setsuna_engine::candidate::identity_pos;
use setsuna_engine::pipeline::symtoken::restore_width;
use setsuna_engine::translate::background::Background;
use setsuna_engine::translate::Translator;
use setsuna_engine::{Candidate, CandidateSource, ConversionRequest, EngineSession};

#[derive(Parser, Debug)]
#[command(
    name = "setsuna-engine",
    version,
    about = "Setsuna CTC-NAT inference engine daemon."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Read JSONL requests from stdin, write JSONL responses to stdout.
    /// Stays alive until stdin closes.
    Daemon {
        #[command(flatten)]
        engine: EngineArgs,
    },
    /// Serve the daemon's protocol to every client of this user on the named
    /// pipe `--pipe`; exit at once when another server has it.
    #[cfg(windows)]
    Serve {
        #[command(flatten)]
        engine: EngineArgs,
        /// The pipe (`\\.\pipe\setsuna-engine-...`), named by the client
        /// from the user, the manifest, this binary and the flags.
        #[arg(long)]
        pipe: String,
        /// Seconds without a connected client before the server exits.
        #[arg(long, default_value_t = 600)]
        exit_after_secs: u64,
        /// File to append the server's messages to. Default: stderr.
        #[arg(long)]
        log: Option<PathBuf>,
        /// A file the IME in the apps reads with every key (the lexicon, the
        /// mixed-input tables), kept in RAM for all of them. Repeatable.
        #[arg(long)]
        resident: Vec<PathBuf>,
    },
}

#[derive(Parser, Debug, Clone)]
struct EngineArgs {
    /// CTC-NAT artifact manifest. The weights and vocab are read from it;
    /// nothing is inferred from file names.
    #[arg(long)]
    manifest: PathBuf,

    #[arg(long = "normalize-candidates", hide = true, num_args = 0..=1, default_missing_value = "true")]
    _normalize_candidates: Option<bool>,

    #[arg(long = "emit-alignment", hide = true)]
    _emit_alignment: bool,

    /// Analyzer manifest: answer `analyze` requests with its analysis.
    /// Loaded after the ready line; a request before it is ready is answered
    /// with an error. Default none.
    #[arg(long)]
    analyzer: Option<PathBuf>,

    #[arg(long)]
    translator: Option<PathBuf>,

    /// Optional standalone Stage-2 neural reranker manifest (`neo-ime-charlm-export-v1`).
    /// Overrides any reranker bundled in `--manifest`.
    #[arg(long)]
    reranker: Option<PathBuf>,

    /// Opt in to the host's reading cost on the final beam. Leave unset if the host scores it.
    #[arg(long)]
    reading_lexicon: Option<PathBuf>,

    /// Penalty per nat of excess reading cost (capped at 20 nats).
    #[arg(long, requires = "reading_lexicon")]
    reading_weight: Option<f32>,

    /// Apply the reading prior to each segment before the LM gate, not to the final list.
    #[arg(long, requires = "reading_lexicon")]
    reading_before_rerank: bool,

    /// Restore the width of matching punctuation after scoring the folded text.
    #[arg(long)]
    preserve_symbol_width: bool,

    /// A reading corrector's manifest, run before each conversion: a reading with a slip is converted as it
    /// reads it, the reading as typed offered too. Default: the model's own
    /// corrector, if its manifest carries one.
    #[arg(long)]
    corrector: Option<PathBuf>,

    /// The margin log P(corrected) - log P(as typed) above which the reading
    /// corrector's reading is converted first: lower, and more slips are converted as
    /// corrected, and more readings typed right are too. Default: the
    /// corrector's own (its manifest's).
    #[arg(long, allow_negative_numbers = true)]
    corrector_threshold: Option<f32>,

    #[arg(long, default_value_t = 32)]
    context_chars: usize,

    #[arg(long, default_value_t = 24)]
    context_reading_max: usize,

    #[arg(long, default_value_t = 120)]
    analyzer_idle_secs: u64,

    #[arg(long, default_value_t = 300)]
    translator_idle_secs: u64,

    #[arg(long)]
    translate_whole: bool,
}

fn build_session(args: &EngineArgs) -> Result<EngineSession> {
    let manifest = CtcNatManifest::load(&args.manifest)
        .with_context(|| format!("load manifest {}", args.manifest.display()))?;
    let session = EngineSession::from_manifest_with_options(
        &manifest,
        args.corrector.as_deref(),
        args.corrector_threshold,
        args.reranker.as_deref(),
    )
    .with_context(|| format!("load engine from {}", args.manifest.display()))?;
    let cfg = &session.config;
    let effective = serde_json::json!({
        "manifest": manifest.manifest_path,
        "encoder": manifest.proposal_native_path,
        "crf": manifest.crf.as_ref().map(|(p, _)| p),
        "ar_step": manifest.ar_decoder.as_ref().map(|a| &a.native_path),
        "reranker": session.reranker(),
        "corrector": session.corrector().map(|c| c.0),
        "corrector_threshold": session.corrector().map(|c| c.1).filter(|t| t.is_finite()),
        "vocab": manifest.vocab_path,
        "beam_width": cfg.beam_width,
        "ar_margin": cfg.ar_margin,
        "max_candidates": cfg.max_candidates,
        "top_k_per_step": cfg.top_k_per_step,
        "max_context": cfg.max_context,
        "vocab_blacklist": cfg.vocab_blacklist,
        "symbol_token": cfg.symbol_token,
        "symbol_rule": cfg.symbol_rule.name(),
    });
    eprintln!("[engine] effective {effective}");
    Ok(session)
}

/// One request's answer (`decode_one`).
struct Decoded {
    cands: Vec<Candidate>,
    /// The reading corrector's reading, when it changed the one requested
    /// (both were converted, their candidates merged).
    corrected_reading: Option<String>,
}

fn decode_one(
    session: &mut EngineSession,
    context: &str,
    reading: &str,
    continue_beam: usize,
    said: Option<(&str, &str)>,
) -> Result<Decoded> {
    if reading.is_empty() {
        let empty = Candidate {
            text: String::new(),
            score: 0.0,
            source: CandidateSource::Fallback,
            reading_pos: Vec::new(),
        };
        return Ok(Decoded {
            cands: vec![empty],
            corrected_reading: None,
        });
    }
    let request = ConversionRequest {
        context,
        reading,
        continue_beam,
    };
    let set = match said {
        Some((text, read)) => session.convert_after(request, text, read)?,
        None => session.convert(request)?,
    };
    let mut cands = set.candidates;
    if cands.is_empty() {
        cands.push(Candidate {
            text: reading.to_string(),
            score: 0.0,
            source: CandidateSource::Fallback,
            reading_pos: identity_pos(reading),
        });
    }
    if session.config.beam_width <= 1 && continue_beam == 0 {
        cands.truncate(greedy_answers(&cands));
    }
    Ok(Decoded {
        cands,
        corrected_reading: set.correction.filter(|c| c.changed).map(|c| c.reading),
    })
}

fn apply_reading_cost(
    cands: &mut [Candidate],
    weight: f32,
    before_rerank: bool,
    cost: impl Fn(&str) -> Option<f32>,
) {
    const CAP: f32 = 20.0;
    if weight == 0.0 || cands.len() < 2 {
        return;
    }
    // Before the LM, include its shortlist margin.
    let extra = if before_rerank { 2.5 } else { 0.0 };
    let floor = cands[0].score - CAP * weight - extra;
    let count = cands
        .iter()
        .take_while(|c| c.source == CandidateSource::Beam && c.score >= floor)
        .count();
    if count < 2 {
        return;
    }
    let (head, tail) = cands.split_at_mut(count);
    let costs: Vec<_> = head.iter().map(|c| cost(&c.text)).collect();
    let Some(best) = costs.iter().flatten().copied().min_by(f32::total_cmp) else {
        return;
    };
    for (c, value) in head.iter_mut().zip(costs) {
        c.score -= weight * value.map_or(CAP, |x| (x - best).min(CAP));
    }
    if before_rerank {
        let beams = cands
            .iter()
            .take_while(|c| c.source == CandidateSource::Beam)
            .count();
        cands[..beams].sort_by(|a, b| b.score.total_cmp(&a.score));
    } else {
        // Scores in the tail lack the penalty and aren't comparable.
        head.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut ceiling = head[count - 1].score;
        for c in tail
            .iter_mut()
            .take_while(|c| c.source == CandidateSource::Beam)
        {
            if c.score > ceiling {
                c.score = ceiling - 1e-3;
            }
            ceiling = c.score;
        }
    }
}

/// Greedy decoding has one answer for each reading converted: the first
/// candidate, and with a reading corrector's two readings the other's too,
/// which `correct::merge` puts second.
fn greedy_answers(cands: &[Candidate]) -> usize {
    let other = |c: &Candidate| c.source == CandidateSource::OtherReading;
    let other_second = cands.first().is_some_and(|c| !other(c)) && cands.get(1).is_some_and(other);
    1 + usize::from(other_second)
}

#[derive(Deserialize, Debug)]
struct Request {
    id: u64,
    #[serde(default)]
    context: String,
    /// Required but for an `analyze` request.
    #[serde(default)]
    reading: Option<String>,
    #[serde(default)]
    continue_beam: usize,
    #[serde(default)]
    host_postprocess: bool,
    #[serde(default)]
    analyze_first: bool,
    /// Texts to analyze instead of a conversion.
    #[serde(default)]
    analyze: Option<Vec<Analyze>>,
    #[serde(default)]
    translate: Option<String>,
    #[serde(default)]
    pretranslate: Option<String>,
}

#[derive(Serialize, Debug)]
struct TranslateResponse<'a> {
    id: u64,
    translation: String,
    engine_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<&'a str>,
}

#[derive(Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(untagged)]
enum Analyze {
    Text(String),
    In {
        text: String,
        #[serde(default)]
        context: String,
        #[serde(default)]
        reading: Option<String>,
    },
}

impl Analyze {
    fn too_large(&self) -> bool {
        let over = |s: &str| s.chars().count() > MAX_ANALYZE_CHARS;
        match self {
            Self::Text(text) => over(text),
            Self::In { text, reading, .. } => over(text) || reading.as_deref().is_some_and(over),
        }
    }
}

/// The response to an `analyze` request: each text's words.
#[derive(Serialize, Debug)]
struct AnalyzeResponse<'a> {
    id: u64,
    analyses: Vec<Vec<Token>>,
    engine_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<&'a str>,
}

#[derive(Serialize, Debug)]
struct Response<'a> {
    id: u64,
    candidates: Vec<String>,
    /// Per-candidate CTC score, aligned with `candidates`; greedy and
    /// fallback candidates score 0.0.
    candidate_scores: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    first_analysis: Option<Vec<Token>>,
    engine_ms: f64,
    /// Per-candidate reading positions, aligned with `candidates` (one per
    /// char; empty when unknown).
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate_reading_pos: Option<Vec<Vec<u32>>>,
    /// The reading corrector's reading, when it changed the one requested:
    /// `candidates` then holds both readings' (`candidate_reading_pos` still
    /// on the reading requested).
    #[serde(skip_serializing_if = "Option::is_none")]
    corrected_reading: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<&'a str>,
}

impl<'a> Response<'a> {
    fn ok(
        id: u64,
        cands: Vec<Candidate>,
        engine_ms: f64,
        corrected_reading: Option<String>,
    ) -> Self {
        let candidate_reading_pos = Some(cands.iter().map(|c| c.reading_pos.clone()).collect());
        let (candidates, candidate_scores) = cands
            .into_iter()
            .map(|c| (c.text, finite_score(c.score)))
            .unzip();
        Self {
            id,
            candidates,
            candidate_scores,
            first_analysis: None,
            engine_ms,
            candidate_reading_pos,
            corrected_reading,
            error: None,
        }
    }

    fn err(id: u64, engine_ms: f64, error: &'a str) -> Self {
        Self {
            id,
            candidates: Vec::new(),
            candidate_scores: Vec::new(),
            first_analysis: None,
            engine_ms,
            candidate_reading_pos: None,
            corrected_reading: None,
            error: Some(error),
        }
    }
}

/// A score as JSON has numbers: JSON has no infinity or NaN, and serde
/// writes them as `null`, which no client takes for an `f32` (the whole
/// response was lost). Minus infinity and NaN (a hypothesis nothing could
/// score) as the lowest finite score, plus infinity as the highest.
fn finite_score(score: f32) -> f32 {
    if score.is_nan() || score == f32::NEG_INFINITY {
        f32::MIN
    } else if score == f32::INFINITY {
        f32::MAX
    } else {
        score
    }
}

#[derive(Serialize, Debug)]
struct Ready {
    ready: bool,
    version: &'static str,
    beam_width: usize,
    top_k: usize,
    /// `analyze` requests are answered (once the analyzer has loaded).
    analyzer: bool,
    translator: bool,
}

const ANALYZER_CHECK: Duration = Duration::from_secs(15);
const TRANSLATOR_WAIT: Duration = Duration::from_secs(10);
const TRANSLATE_TIME: Duration = Duration::from_secs(5);
const MAX_TRANSLATE_CHARS: usize = 1024;

/// The analyzer: loaded on a thread of its own once anything is asked (a
/// conversion: the user types, and segment editing, which asks for
/// analyses, comes after typing; the dictionary loads in a fraction of a
/// second, which no conversion waits for), and let go by a thread of its own
/// once nothing has been asked for `ANALYZER_IDLE`. Its dictionary is 27 MB
/// of the engine's 59, and stays loaded only while the IME is in use.
struct LazySlot<T> {
    what: &'static str,
    manifest: PathBuf,
    load: fn(&std::path::Path) -> Result<T>,
    slot: Arc<Mutex<Slot<T>>>,
}

impl<T> Clone for LazySlot<T> {
    fn clone(&self) -> Self {
        Self {
            what: self.what,
            manifest: self.manifest.clone(),
            load: self.load,
            slot: self.slot.clone(),
        }
    }
}

type AnalyzerSlot = LazySlot<Analyzer>;
type TranslatorSlot = LazySlot<Translator>;

struct Slot<T> {
    state: SlotState<T>,
    last_asked: Instant,
}

enum SlotState<T> {
    Unloaded,
    Loading,
    Ready(Arc<T>),
    Failed(String),
}

impl AnalyzerSlot {
    fn new(manifest: PathBuf, idle: Duration) -> Self {
        LazySlot::with("analyzer", manifest, Analyzer::from_manifest_path, idle)
    }
}

impl TranslatorSlot {
    fn translator(manifest: PathBuf, idle: Duration) -> Self {
        LazySlot::with("translator", manifest, Translator::from_manifest_path, idle)
    }
}

impl<T: Send + Sync + 'static> LazySlot<T> {
    fn with(
        what: &'static str,
        manifest: PathBuf,
        load: fn(&std::path::Path) -> Result<T>,
        idle: Duration,
    ) -> Self {
        let slot = Arc::new(Mutex::new(Slot {
            state: SlotState::Unloaded,
            last_asked: Instant::now(),
        }));
        let watched = Arc::downgrade(&slot);
        std::thread::spawn(move || loop {
            std::thread::sleep(ANALYZER_CHECK);
            let Some(slot) = watched.upgrade() else {
                return;
            };
            if release_if_idle(&slot, idle) {
                #[cfg(all(target_os = "linux", target_env = "gnu"))]
                unsafe {
                    libc::malloc_trim(0);
                }
                eprintln!("[engine] {what} let go: nothing asked for {idle:?}");
            }
        });
        Self {
            what,
            manifest,
            load,
            slot,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Slot<T>> {
        lock_slot(&self.slot)
    }

    /// Something was asked: the analyzer loads unless it is (or is being)
    /// loaded already.
    fn warm(&self) {
        let mut slot = self.lock();
        slot.last_asked = Instant::now();
        if !matches!(slot.state, SlotState::Unloaded) {
            return;
        }
        slot.state = SlotState::Loading;
        let (shared, manifest, load, what) = (
            self.slot.clone(),
            self.manifest.clone(),
            self.load,
            self.what,
        );
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let next = match load(&manifest) {
                Ok(a) => {
                    eprintln!(
                        "[engine] {what} {} loaded in {:.2} s",
                        manifest.display(),
                        t0.elapsed().as_secs_f64()
                    );
                    SlotState::Ready(Arc::new(a))
                }
                Err(e) => {
                    eprintln!("[engine] {what} {}: {e:#}", manifest.display());
                    SlotState::Failed(format!("{e:#}"))
                }
            };
            lock_slot(&shared).state = next;
        });
    }

    /// The analyzer, an analysis asked: loaded now, or not yet (its load
    /// started).
    fn get(&self) -> Result<Arc<T>, String> {
        self.warm();
        match &self.lock().state {
            SlotState::Ready(a) => Ok(a.clone()),
            SlotState::Failed(e) => Err(e.clone()),
            SlotState::Unloaded | SlotState::Loading => Err(format!("{} loading", self.what)),
        }
    }

    fn wait(&self, timeout: Duration) -> Result<Arc<T>, String> {
        let t0 = Instant::now();
        loop {
            match self.get() {
                Err(e) if e.ends_with(" loading") && t0.elapsed() < timeout => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                r => return r,
            }
        }
    }
}

fn translations_of(slot: TranslatorSlot, whole: bool) -> Background {
    Background::new(Box::new(move |text, stop| {
        let translated = |t: &Translator| {
            if whole {
                t.translate_whole_until(text, stop)
            } else {
                t.translate_until(text, stop)
            }
        };
        match slot.wait(TRANSLATOR_WAIT) {
            Ok(t) => translated(&t).map_err(|e| format!("{e:#}")).transpose(),
            Err(e) => Some(Err(e)),
        }
    }))
}

fn lock_slot<T>(slot: &Mutex<Slot<T>>) -> std::sync::MutexGuard<'_, Slot<T>> {
    slot.lock().unwrap_or_else(|p| p.into_inner())
}

/// Let the analyzer go when nothing has been asked for `ANALYZER_IDLE`
/// (one being used goes once its analysis is done); true when it went.
fn release_if_idle<T>(slot: &Mutex<Slot<T>>, idle: Duration) -> bool {
    let mut slot = lock_slot(slot);
    if slot.last_asked.elapsed() < idle || !matches!(slot.state, SlotState::Ready(_)) {
        return false;
    }
    slot.state = SlotState::Unloaded;
    true
}

/// What one request may ask for (any process of the user can reach the
/// shared server): a longer reading, more widening or a larger analysis is
/// answered with an error; a longer context is cut to its end, the part the
/// model reads (its 64 tokens). The IME converts readings of 80 chars at
/// most in one go, and analyzes a conversion at a time.
const MAX_READING_CHARS: usize = 1024;

/// The longest request line the daemon reads from stdin, as the shared
/// engine's pipe takes (`setsuna_pipe::server::MAX_LINE`).
const MAX_REQUEST_LINE: usize = 256 << 10;
const MAX_CONTEXT_CHARS: usize = 4096;
const MAX_CONTINUE_BEAM: usize = 32;
const MAX_ANALYZE_TEXTS: usize = 16;
const MAX_ANALYZE_CHARS: usize = 2048;

/// The last `max` chars of `s`.
fn tail(s: &str, max: usize) -> &str {
    if max == 0 {
        return "";
    }
    match s.char_indices().rev().nth(max - 1) {
        Some((i, _)) => &s[i..],
        None => s,
    }
}

fn said_text(context: &str, chars: usize) -> &str {
    let line = context.rsplit('\n').next().unwrap_or("");
    let window = tail(line, chars);
    if window.len() == line.len() {
        return window;
    }
    let stop = |c: char| matches!(c, '。' | '、' | '！' | '？' | '!' | '?' | '.' | ',');
    let inside = |i: usize, c: char| i + c.len_utf8() < window.len();
    match window
        .char_indices()
        .find(|&(i, c)| stop(c) && inside(i, c))
    {
        Some((i, c)) => &window[i + c.len_utf8()..],
        None => window,
    }
}

fn hiragana(c: char) -> char {
    if ('ァ'..='ヶ').contains(&c) {
        char::from_u32(c as u32 - 0x60).unwrap_or(c)
    } else {
        c
    }
}

fn reading_of(tokens: &[Token]) -> String {
    tokens
        .iter()
        .flat_map(|t| t.reading.as_deref().unwrap_or(&t.surface).chars())
        .map(hiragana)
        .collect()
}

/// A loaded session answering request lines, the daemon's and the server's.
struct Daemon {
    preserve_symbol_width: bool,
    lexical: Option<(setsuna_core::lexicon::Lexicon, f32)>,
    session: EngineSession,
    analyzer: Option<AnalyzerSlot>,
    translations: Option<Translations>,
    said: Option<(String, String)>,
    context_chars: usize,
    context_reading_max: usize,
}

struct Translations {
    manifest: PathBuf,
    idle: Duration,
    whole: bool,
    worker: OnceLock<Background>,
}

impl Translations {
    fn cancel(&self) {
        if let Some(b) = self.worker.get() {
            b.cancel();
        }
    }

    fn request(&self, text: &str, ahead: bool) -> Result<String, String> {
        let b = self.worker.get_or_init(|| {
            let slot = TranslatorSlot::translator(self.manifest.clone(), self.idle);
            translations_of(slot, self.whole)
        });
        if ahead {
            b.ahead(text);
            Ok(String::new())
        } else {
            b.now(text, TRANSLATOR_WAIT + TRANSLATE_TIME)
        }
    }
}

impl Daemon {
    /// Load the session; the ready line hosts wait for before the first request.
    fn load(args: EngineArgs) -> Result<(Self, String)> {
        let session = build_session(&args)?;
        let ready = serde_json::to_string(&Ready {
            ready: true,
            version: env!("CARGO_PKG_VERSION"),
            beam_width: session.config.beam_width,
            top_k: session.config.max_candidates,
            analyzer: args.analyzer.is_some(),
            translator: args.translator.is_some(),
        })?;
        let secs = Duration::from_secs;
        let analyzer = args
            .analyzer
            .clone()
            .map(|m| AnalyzerSlot::new(m, secs(args.analyzer_idle_secs)));
        let translations = args.translator.map(|manifest| Translations {
            manifest,
            idle: secs(args.translator_idle_secs),
            whole: args.translate_whole,
            worker: OnceLock::new(),
        });
        let lexical = match args.reading_lexicon {
            Some(path) => {
                let weight = args.reading_weight.unwrap_or(0.05);
                anyhow::ensure!((0.0..=1.0).contains(&weight), "invalid reading weight");
                eprintln!(
                    "[engine] reading lexicon {} weight {weight}",
                    path.display()
                );
                Some((setsuna_core::lexicon::Lexicon::open(&path)?, weight))
            }
            None => None,
        };
        let (session, lexical) = match lexical {
            Some((lex, weight)) if args.reading_before_rerank => {
                let session = session.with_segment_score(move |reading, cands| {
                    apply_reading_cost(cands, weight, true, |text| lex.cost(text, reading));
                });
                (session, None)
            }
            other => (session, other),
        };
        let daemon = Self {
            preserve_symbol_width: args.preserve_symbol_width,
            lexical,
            session,
            analyzer,
            translations,
            said: None,
            context_chars: args.context_chars,
            context_reading_max: args.context_reading_max,
        };
        Ok((daemon, ready))
    }

    fn said_of(&mut self, context: &str) -> Option<(String, String)> {
        let said = said_text(context, self.context_chars);
        if said.is_empty() {
            return None;
        }
        if let Some((text, reading)) = &self.said {
            if text == said {
                return Some((text.clone(), reading.clone()));
            }
        }
        let analyzer = self.analyzer.as_ref()?.get().ok()?;
        let reading = reading_of(&analyzer.worker().analyze(said));
        self.said = Some((said.to_string(), reading.clone()));
        Some((said.to_string(), reading))
    }

    /// The response line to one request line.
    fn respond(&mut self, line: &str) -> String {
        let req: Request = match serde_json::from_str(line) {
            Ok(r) => r,
            Err(e) => {
                let err = format!("invalid request json: {e}");
                return to_line(&Response::err(0, 0.0, &err));
            }
        };
        let t0 = Instant::now();
        if let Some(text) = &req.translate {
            return self.translate(req.id, text, t0, false);
        }
        if let Some(text) = &req.pretranslate {
            return self.translate(req.id, text, t0, true);
        }
        // the user types: the analyzer segment editing will want comes in
        if let Some(slot) = &self.analyzer {
            slot.warm();
        }
        if let Some(texts) = &req.analyze {
            if texts.len() > MAX_ANALYZE_TEXTS || texts.iter().any(Analyze::too_large) {
                return to_line(&Response::err(req.id, 0.0, "analysis too large"));
            }
            return self.analyze(req.id, texts, t0);
        }
        let Some(reading) = &req.reading else {
            return to_line(&Response::err(req.id, 0.0, "missing field `reading`"));
        };
        if reading.chars().count() > MAX_READING_CHARS || req.continue_beam > MAX_CONTINUE_BEAM {
            return to_line(&Response::err(
                req.id,
                0.0,
                "reading or continue_beam too large",
            ));
        }
        if let Some(b) = &self.translations {
            b.cancel();
        }
        let context = tail(&req.context, MAX_CONTEXT_CHARS);
        let typed = reading.chars().count();
        let said = if typed == 0 || typed > self.context_reading_max || self.context_chars == 0 {
            None
        } else {
            self.said_of(context)
        };
        self.session.enable_segment_score(!req.host_postprocess);
        let mut result = decode_one(
            &mut self.session,
            context,
            reading,
            req.continue_beam,
            said.as_ref().map(|(t, r)| (t.as_str(), r.as_str())),
        );
        if let Some(d) = result.as_mut().ok().filter(|_| !req.host_postprocess) {
            if let (Some((lex, weight)), None) = (&self.lexical, &d.corrected_reading) {
                apply_reading_cost(&mut d.cands, *weight, false, |text| lex.cost(text, reading));
            }
            if self.preserve_symbol_width {
                restore_width(reading, &mut d.cands);
            }
        }
        let elapsed = || t0.elapsed().as_secs_f64() * 1000.0;
        match result {
            Ok(d) => {
                let mut response = Response::ok(req.id, d.cands, elapsed(), d.corrected_reading);
                if req.analyze_first && req.continue_beam == 0 && (1..=80).contains(&typed) {
                    response.first_analysis = response.candidates.first().and_then(|text| {
                        if text.is_empty()
                            || text.chars().count() > 160
                            || context.chars().count() > 80
                        {
                            return None;
                        }
                        let analyzer = self.analyzer.as_ref()?.get().ok()?;
                        Some(analyzer.analyze_in(context, text, Some(reading)))
                    });
                    response.engine_ms = elapsed();
                }
                to_line(&response)
            }
            Err(e) => to_line(&Response::err(req.id, elapsed(), &e.to_string())),
        }
    }
}

impl Daemon {
    fn translate(&self, id: u64, text: &str, t0: Instant, ahead: bool) -> String {
        let respond = |translation: String, error: Option<&str>| {
            let r = TranslateResponse {
                id,
                translation,
                engine_ms: t0.elapsed().as_secs_f64() * 1000.0,
                error,
            };
            serde_json::to_string(&r).unwrap_or_else(|e| {
                serde_json::json!({ "id": id, "error": e.to_string() }).to_string()
            })
        };
        if text.chars().count() > MAX_TRANSLATE_CHARS {
            return respond(String::new(), Some("text too long"));
        }
        let Some(t) = &self.translations else {
            return respond(String::new(), Some("no translator (--translator)"));
        };
        match t.request(text, ahead) {
            Ok(s) => respond(s, None),
            Err(e) => respond(String::new(), Some(&e)),
        }
    }

    /// The response line to an `analyze` request.
    fn analyze(&self, id: u64, texts: &[Analyze], t0: Instant) -> String {
        let analyzer = match &self.analyzer {
            Some(slot) => slot.get(),
            None => Err("no analyzer (--analyzer)".to_string()),
        };
        let (analyses, error) = match &analyzer {
            Ok(a) => {
                let mut worker = a.worker();
                let analyses = texts
                    .iter()
                    .map(|q| match q {
                        Analyze::Text(text) => worker.analyze(text),
                        Analyze::In {
                            text,
                            context,
                            reading,
                        } => worker.analyze_in(
                            tail(context, MAX_CONTEXT_CHARS),
                            text,
                            reading.as_deref(),
                        ),
                    })
                    .collect();
                (analyses, None)
            }
            Err(e) => (Vec::new(), Some(e.as_str())),
        };
        let response = AnalyzeResponse {
            id,
            analyses,
            engine_ms: t0.elapsed().as_secs_f64() * 1000.0,
            error,
        };
        serde_json::to_string(&response)
            .unwrap_or_else(|e| serde_json::json!({ "id": id, "error": e.to_string() }).to_string())
    }
}

fn to_line(response: &Response) -> String {
    serde_json::to_string(response).unwrap_or_else(|e| {
        serde_json::json!({ "id": response.id, "error": e.to_string() }).to_string()
    })
}

fn run_daemon(args: EngineArgs) -> Result<()> {
    #[cfg(windows)]
    if let Err(e) = setsuna_pipe::resident::prefer_this_process() {
        eprintln!("setsuna-engine daemon: priority not raised: {e}");
    }
    let (mut daemon, ready) = Daemon::load(args)?;
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    writeln!(out, "{ready}")?;
    out.flush()?;
    let stdin = std::io::stdin();
    let mut input = BufReader::new(stdin.lock());
    let mut buf = Vec::new();
    loop {
        buf.clear();
        // a line no longer than a request may be (the shared engine's limit):
        // one that goes on is read no further and ends the daemon, whose
        // client starts another
        let n = (&mut input)
            .take(MAX_REQUEST_LINE as u64 + 1)
            .read_until(b'\n', &mut buf)
            .context("read stdin line")?;
        if n == 0 {
            break;
        }
        if buf.len() > MAX_REQUEST_LINE {
            anyhow::bail!("a request line over {MAX_REQUEST_LINE} bytes");
        }
        let line = std::str::from_utf8(&buf).context("read stdin line")?;
        if line.trim().is_empty() {
            continue;
        }
        writeln!(
            out,
            "{}",
            daemon.respond(line.trim_end_matches(['\r', '\n']))
        )?;
        out.flush()?;
    }
    // stdin closed: the client is gone. Leave without running exit's
    // handlers: nothing needs them (they once raced an inference runtime's
    // threads, and bionic aborted on the mutex they destroyed).
    #[cfg(unix)]
    unsafe {
        libc::_exit(0)
    }
    #[cfg(not(unix))]
    Ok(())
}

#[cfg(windows)]
impl setsuna_pipe::server::Service for Daemon {
    fn handle(&mut self, line: &str) -> String {
        self.respond(line)
    }
}

/// Serve the clients of `pipe` (the name the IME's client computed for this
/// user, manifest, binary and these flags) until none has been connected
/// for `exit_after_secs`.
#[cfg(windows)]
fn run_serve(
    args: EngineArgs,
    pipe: String,
    exit_after_secs: u64,
    log: Option<PathBuf>,
    resident: Vec<PathBuf>,
) -> Result<()> {
    let user = setsuna_pipe::win::user_sid().context("this process's user")?;
    let exit_after = std::time::Duration::from_secs(exit_after_secs);
    setsuna_pipe::server::serve(
        setsuna_pipe::server::ServeOptions {
            pipe_name: pipe,
            user_sid: user,
            // the session has nothing to free and make again (the analyzer
            // goes by itself: `AnalyzerSlot`)
            idle_after: exit_after,
            exit_after,
            log,
            label: "setsuna-engine serve",
        },
        move || {
            use setsuna_pipe::server::say;
            if let Err(e) = setsuna_pipe::resident::prefer_this_process() {
                say(format!("priority not raised: {e}"));
            }
            let loaded = Daemon::load(args)?;
            if let Err(e) = setsuna_pipe::resident::keep(resident, say) {
                say(format!("nothing kept in RAM: {e}"));
            }
            Ok(loaded)
        },
    )
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Daemon { engine } => run_daemon(engine),
        #[cfg(windows)]
        Command::Serve {
            engine,
            pipe,
            exit_after_secs,
            log,
            resident,
        } => run_serve(engine, pipe, exit_after_secs, log, resident),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_long_context_is_cut_to_its_end() {
        assert_eq!(super::tail("あいうえお", 3), "うえお");
        assert_eq!(super::tail("あい", 3), "あい");
        assert_eq!(super::tail("あい", 0), "");
    }

    #[test]
    fn what_was_said_is_the_line_before_the_caret_cut_at_a_stop_when_long() {
        assert_eq!(
            super::said_text("淹れたてのお茶を一口飲んでみた。", 32),
            "淹れたてのお茶を一口飲んでみた。"
        );
        assert_eq!(super::said_text("前の行\n市民ホールの", 32), "市民ホールの");
        assert_eq!(super::said_text("前の行\n", 32), "");
        assert_eq!(
            super::said_text("前の文。今日はとても暑い", 8),
            "今日はとても暑い"
        );
        let long = "あ".repeat(40) + "、" + &"い".repeat(10) + "。";
        assert_eq!(super::said_text(&long, 32), "い".repeat(10) + "。");
        let one = "あ".repeat(40) + "。";
        assert_eq!(super::said_text(&one, 32), "あ".repeat(31) + "。");
        let none = "あ".repeat(40);
        assert_eq!(super::said_text(&none, 32), "あ".repeat(32));
    }

    #[test]
    fn what_was_said_reads_as_its_words_in_hiragana() {
        let word = |surface: &str, reading: Option<&str>| Token {
            surface: surface.to_string(),
            start: 0,
            end: 0,
            reading: reading.map(str::to_string),
            pos: String::new(),
            pos2: String::new(),
            cost: 0,
        };
        let tokens = [
            word("お茶", Some("おちゃ")),
            word("を", Some("を")),
            word("セブン", None),
            word("。", None),
        ];
        assert_eq!(super::reading_of(&tokens), "おちゃをせぶん。");
    }

    use super::*;

    /// A score JSON cannot hold goes out as a number all the same (serde
    /// wrote `null`, and the client lost the whole response).
    #[test]
    fn every_score_is_a_json_number() {
        let scores = [f32::NEG_INFINITY, f32::NAN, f32::INFINITY, -1.5];
        let json = serde_json::to_string(&scores.map(finite_score)).unwrap();
        let back: Vec<f32> = serde_json::from_str(&json).unwrap();
        assert_eq!(back, vec![f32::MIN, f32::MIN, f32::MAX, -1.5]);
    }

    #[test]
    fn reading_cost_is_bounded_stable_and_keeps_alignment() {
        let beam = |text: &str, score, pos| Candidate {
            text: text.into(),
            score,
            source: CandidateSource::Beam,
            reading_pos: vec![pos],
        };
        let mut v = [beam("A", 0.0, 1), beam("B", -0.1, 2), beam("C", -1.1, 3)];
        apply_reading_cost(&mut v, 0.05, false, |_| None);
        assert_eq!(v[0].score, 0.0);
        apply_reading_cost(&mut v, 0.05, false, |s| match s {
            "A" => None,
            "B" => Some(10.0),
            _ => panic!("outside the competitive prefix"),
        });
        assert_eq!(v[0].text, "B");
        assert_eq!(v[0].reading_pos, [2]);
        assert_eq!(v[1].score, -1.0);
        assert_eq!(v[2].score, -1.1);
        apply_reading_cost(&mut v, 0.0, false, |_| panic!("disabled"));
        let mut v = [beam("A", 0.0, 1), beam("B", -0.4, 2), beam("C", -1.1, 3)];
        apply_reading_cost(&mut v, 0.05, false, |s| (s == "A").then_some(0.0));
        assert_eq!(v[1].text, "B");
        assert_eq!(v[1].score, -1.4);
        assert!(v[2].score < v[1].score);
        let mut v = [
            beam("A", 0.0, 1),
            beam("B", -0.1, 2),
            beam("C", -1.1, 3),
            beam("D", -1.2, 4),
        ];
        v[3].source = CandidateSource::Fallback;
        apply_reading_cost(&mut v, 0.05, true, |text| match text {
            "A" | "B" => Some(20.0),
            "C" => Some(0.0),
            _ => panic!("non-beam"),
        });
        assert_eq!(v[0].score, -1.0);
        assert_eq!(v[1].text, "B");
        assert_eq!(v[3].text, "D");
    }

    #[test]
    fn unjudged_beams_stay_below_the_rescored_prefix() {
        let mut v: Vec<_> = [0.0, -0.4, -1.1, -1.2, -2.0, 0.0]
            .into_iter()
            .enumerate()
            .map(|(i, score)| Candidate {
                text: i.to_string(),
                score,
                source: CandidateSource::Beam,
                reading_pos: vec![i as u32],
            })
            .collect();
        v[5].source = CandidateSource::Fallback;
        apply_reading_cost(&mut v, 0.05, false, |text| match text {
            "0" => Some(0.0),
            "1" => None,
            _ => panic!("uncompetitive"),
        });
        assert!(v[..5].windows(2).all(|c| c[0].score > c[1].score));
        assert_eq!((v[4].score, v[5].score), (-2.0, 0.0));
        for (i, c) in v.iter().enumerate() {
            assert_eq!(c.text, i.to_string());
            assert_eq!(c.reading_pos, [i as u32]);
        }
    }

    #[test]
    fn every_answer_carries_its_reading_positions() {
        let cands = vec![Candidate {
            text: "天気".into(),
            score: -0.5,
            source: CandidateSource::Beam,
            reading_pos: vec![0, 2],
        }];
        let json = serde_json::to_value(Response::ok(7, cands, 1.0, None)).unwrap();
        assert_eq!(json["candidates"][0], "天気");
        assert_eq!(json["candidate_reading_pos"][0], serde_json::json!([0, 2]));
        assert!(json.get("candidate_meta").is_none());
        assert!(json.get("perf").is_none());
    }

    #[test]
    fn flags_of_cores_before_this_engine_are_still_taken() {
        let cli = Cli::try_parse_from([
            "setsuna-engine",
            "daemon",
            "--manifest",
            "m.json",
            "--emit-alignment",
            "--normalize-candidates",
        ]);
        assert!(cli.is_ok());
        for gone in [
            "--emit-meta",
            "--emit-frames=4",
            "--symbol-split",
            "--beam-width=20",
            "--vocab-blacklist=1",
        ] {
            let cli =
                Cli::try_parse_from(["setsuna-engine", "daemon", "--manifest", "m.json", gone]);
            assert!(cli.is_err(), "{gone}");
        }
        assert!(
            Cli::try_parse_from(["setsuna-engine", "convert", "--manifest", "m.json"]).is_err()
        );
    }

    #[test]
    fn typing_only_cancels_an_existing_translation_worker() {
        for ahead in [false, true] {
            let t = Translations {
                manifest: PathBuf::from("no such translator.json"),
                idle: Duration::from_secs(300),
                whole: false,
                worker: OnceLock::new(),
            };
            t.cancel();
            assert!(t.worker.get().is_none());
            assert_eq!(t.request("今日は", ahead).is_ok(), ahead);
            assert!(t.worker.get().is_some());
            t.cancel();
            assert!(t.request("今日は", false).is_err());
        }
    }

    #[test]
    fn a_translation_ahead_is_answered_at_once_and_needs_a_translator() {
        let r: Request = serde_json::from_str(r#"{"id":2,"pretranslate":"今日は"}"#).unwrap();
        assert_eq!(r.pretranslate.as_deref(), Some("今日は"));
        assert_eq!((r.reading, r.translate), (None, None));
        let b = translations_of(
            TranslatorSlot::translator(PathBuf::from("no such.json"), Duration::from_secs(300)),
            false,
        );
        b.ahead("今日は");
        assert!(b.now("今日は", Duration::from_secs(10)).is_err());
    }

    #[test]
    fn analyze_requests_need_no_reading() {
        let r: Request = serde_json::from_str(r#"{"id":3,"analyze":["今日は"]}"#).unwrap();
        assert_eq!(
            r.analyze.as_deref(),
            Some(&[Analyze::Text("今日は".to_string())][..])
        );
        assert_eq!(r.reading, None);
        let r: Request = serde_json::from_str(
            r#"{"id":5,"analyze":[{"text":"館では","context":"仏像","reading":"かんでは"},{"text":"下"}]}"#,
        )
        .unwrap();
        let items = r.analyze.unwrap();
        assert_eq!(
            items[0],
            Analyze::In {
                text: "館では".into(),
                context: "仏像".into(),
                reading: Some("かんでは".into())
            }
        );
        assert_eq!(
            items[1],
            Analyze::In {
                text: "下".into(),
                context: String::new(),
                reading: None
            }
        );
        let r: Request = serde_json::from_str(r#"{"id":4,"reading":"きょう"}"#).unwrap();
        assert_eq!((r.reading.as_deref(), r.analyze), (Some("きょう"), None));
        // a manifest that is not there: loading, then its error
        let slot = AnalyzerSlot::new(
            PathBuf::from("no such analyzer.json"),
            Duration::from_secs(120),
        );
        // loading, or failed already (the loader may be that quick)
        assert!(slot.get().is_err());
        let t0 = Instant::now();
        while slot.get().err().as_deref() == Some("analyzer loading") {
            assert!(t0.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(slot.get().is_err());
        // what failed is not let go (nor loaded again at each ask)
        slot.lock().last_asked = Instant::now() - Duration::from_secs(120);
        assert!(!release_if_idle(&slot.slot, Duration::from_secs(120)));
        let json = serde_json::to_value(AnalyzeResponse {
            id: 3,
            analyses: vec![vec![Token {
                surface: "今日".into(),
                start: 0,
                end: 2,
                reading: Some("きょう".into()),
                pos: "名詞".into(),
                pos2: "普通名詞".into(),
                cost: 100,
            }]],
            engine_ms: 0.1,
            error: None,
        })
        .unwrap();
        assert_eq!(json["analyses"][0][0]["reading"], "きょう");
        assert_eq!(json["analyses"][0][0]["cost"], 100);
        assert!(json.get("error").is_none());
    }
}
