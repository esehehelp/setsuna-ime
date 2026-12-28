//! Child `setsuna-engine daemon` process client.
//!
//! The frontend spawns the engine as a child process and talks the stdio
//! JSONL protocol (`crates/engine/src/bin/main.rs`): the model load happens
//! in the child, so activating the IME never blocks on it.
//!
//! Threading:
//!   * writer thread — owns the child's stdin; sends one request at a time.
//!   * reader thread — owns the child's stdout; parses responses, paces them,
//!     and calls the frontend's [`Notify`] (which wakes its UI thread).
//!
//! Clobbering: only the latest dispatched request matters. `dispatch`
//! overwrites a single `pending` slot, and the writer holds at most one
//! request in flight, so a burst of keystrokes collapses to one backend run.
//! An analysis (`EngineClient::analyze`) has a slot of its own that goes
//! first, and its caller waits for the answer.
//!
//!   - pipe: the same protocol with the login's shared `setsuna-engine
//!     serve` (Windows), which `spawn_with_config` prefers to a child

use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use crate::daemon_io::{self, lock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use crate::engine_client::{AnalyzeRequest, EngineClient, EngineResult, Notify, Word};

#[cfg(windows)]
mod pipe;
#[cfg(windows)]
pub use pipe::PipeEngineClient;

#[derive(Serialize)]
struct DaemonRequest<'a> {
    id: u64,
    context: &'a str,
    reading: &'a str,
    host_postprocess: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    analyze_first: bool,
    #[serde(skip_serializing_if = "is_zero")]
    continue_beam: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    analyze: Option<&'a [AnalyzeRequest]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    translate: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pretranslate: Option<&'a str>,
}

/// Ids of analyses: above the bridge's conversion ids.
const ANALYZE_IDS: u64 = 1 << 62;

fn is_zero(n: &u32) -> bool {
    *n == 0
}

#[derive(Default, Deserialize)]
struct DaemonResponse {
    #[serde(default)]
    id: u64,
    #[serde(default)]
    candidates: Vec<String>,
    #[serde(default)]
    candidate_reading_pos: Vec<Vec<u32>>,
    #[serde(default)]
    candidate_scores: Vec<f32>,
    #[serde(default)]
    corrected_reading: Option<String>,
    #[serde(default)]
    engine_ms: Option<f64>,
    /// An analysis's words, each text's.
    #[serde(default)]
    analyses: Option<Vec<Vec<Word>>>,
    #[serde(default)]
    first_analysis: Option<Vec<Word>>,
    #[serde(default)]
    translation: Option<String>,
    #[serde(default)]
    error: Option<String>,
}

/// The latest request the UI queued but the writer has not sent yet.
struct Pending {
    req_id: u64,
    context: String,
    reading: String,
    continue_beam: u32,
    analyze_first: bool,
    /// The texts of an analysis; empty for a conversion.
    analyze: Vec<AnalyzeRequest>,
    translate: Option<String>,
    ahead: bool,
    async_translate: bool,
    dispatched_at: Instant,
}

#[derive(Default)]
struct Answer {
    words: Option<Vec<Vec<Word>>>,
    translation: Option<String>,
}

/// A request the writer has sent and is awaiting a response for.
struct InFlight {
    req_id: u64,
    reading: String,
    /// The context as sent (NFKC).
    context: String,
    dispatched_at: Instant,
    analyze: bool,
    async_translate: bool,
}

#[derive(Default)]
struct State {
    pending: Option<Pending>,
    /// An analysis its caller waits for: sent before `pending`.
    analysis: Option<Pending>,
    in_flight: Option<InFlight>,
}

struct Shared {
    state: Mutex<State>,
    cv: Condvar,
    latest: Mutex<Option<EngineResult>>,
    /// Signalled when `latest` is set.
    latest_cv: Condvar,
    ready: AtomicBool,
    alive: AtomicBool,
    /// The engine was started with an analyzer.
    has_analyzer: bool,
    has_translator: bool,
    /// The last analysis answered: its id and words (none on an error).
    analyzed: Mutex<Option<(u64, Answer)>>,
    analyzed_cv: Condvar,
    /// The last async translation answered: its id and text (none on error).
    translation: Mutex<Option<(u64, Option<String>)>>,
    next_analysis: AtomicU64,
    /// Requests answered with no result (an error, a line that did not
    /// parse): a wait for a result ends at a change of it.
    unanswered: AtomicU64,
}

impl Shared {
    fn new(cfg: &crate::config::EngineCfg) -> Self {
        Self {
            state: Mutex::new(State::default()),
            cv: Condvar::new(),
            latest: Mutex::new(None),
            latest_cv: Condvar::new(),
            ready: AtomicBool::new(false),
            alive: AtomicBool::new(true),
            has_analyzer: analyzer_of(cfg).is_some(),
            has_translator: translator_of(cfg).is_some(),
            analyzed: Mutex::new(None),
            analyzed_cv: Condvar::new(),
            translation: Mutex::new(None),
            next_analysis: AtomicU64::new(ANALYZE_IDS),
            unanswered: AtomicU64::new(0),
        }
    }

    fn queue_conversion(
        &self,
        req_id: u64,
        context: &str,
        reading: &str,
        continue_beam: u32,
        preview: bool,
    ) {
        if reading.is_empty() {
            return;
        }
        crate::diagnostics::log(format!(
            "dispatch req_id={req_id} {} {} continue_beam={continue_beam}",
            context_field(context),
            crate::diagnostics::text_field("reading", reading)
        ));
        lock(&self.state).pending = Some(Pending {
            req_id,
            context: context.to_string(),
            reading: reading.to_string(),
            continue_beam,
            analyze_first: preview && self.has_analyzer,
            analyze: Vec::new(),
            translate: None,
            ahead: false,
            async_translate: false,
            dispatched_at: Instant::now(),
        });
        self.cv.notify_all();
    }

    /// The client is gone, or its daemon is: every thread waiting on it
    /// wakes and sees so. The flag is set under each lock its waiters check
    /// it under, so that none misses the wakeup between its check and its
    /// wait (a writer that did slept on, and its join hung the app).
    fn stop(&self) {
        {
            let _st = lock(&self.state);
            self.alive.store(false, Ordering::SeqCst);
        }
        self.cv.notify_all();
        drop(lock(&self.latest));
        self.latest_cv.notify_all();
        drop(lock(&self.analyzed));
        self.analyzed_cv.notify_all();
    }

    /// A request was answered with no result: whoever waits for one stops.
    fn answered_none(&self) {
        self.unanswered.fetch_add(1, Ordering::SeqCst);
        drop(lock(&self.latest));
        self.latest_cv.notify_all();
    }

    /// Wait until a result is in `latest`, at most `timeout`; `false` too
    /// when the daemon answers a request with none or goes.
    fn wait_latest(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let unanswered = self.unanswered.load(Ordering::SeqCst);
        let mut slot = lock(&self.latest);
        while slot.is_none() {
            let now = Instant::now();
            if now >= deadline
                || !self.alive.load(Ordering::SeqCst)
                || self.unanswered.load(Ordering::SeqCst) != unanswered
            {
                return false;
            }
            slot = self
                .latest_cv
                .wait_timeout(slot, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        true
    }

    /// Queue an analysis of `texts` before any conversion and wait for it,
    /// at most `timeout`.
    fn analyze(&self, texts: &[AnalyzeRequest], timeout: Duration) -> Option<Vec<Vec<Word>>> {
        if !self.has_analyzer || texts.is_empty() {
            return None;
        }
        let answer = self.side_request(texts.to_vec(), None, timeout)?;
        answer.words.filter(|w| w.len() == texts.len())
    }

    fn translate(&self, text: &str, timeout: Duration) -> Option<String> {
        if !self.has_translator || text.trim().is_empty() {
            return None;
        }
        let answer = self.side_request(Vec::new(), Some(text.to_string()), timeout)?;
        answer.translation.filter(|t| !t.is_empty())
    }

    fn pretranslate(&self, text: &str) {
        if !self.has_translator
            || text.trim().is_empty()
            || !self.ready.load(Ordering::SeqCst)
            || !self.alive.load(Ordering::SeqCst)
        {
            return;
        }
        let mut st = lock(&self.state);
        if st.analysis.is_some() {
            return;
        }
        st.analysis = Some(Pending {
            req_id: self.next_analysis.fetch_add(1, Ordering::SeqCst),
            context: String::new(),
            reading: String::new(),
            continue_beam: 0,
            analyze_first: false,
            analyze: Vec::new(),
            translate: Some(text.to_string()),
            ahead: true,
            async_translate: false,
            dispatched_at: Instant::now(),
        });
        drop(st);
        self.cv.notify_all();
    }

    fn start_translate(&self, req_id: u64, text: &str) -> bool {
        if !self.has_translator
            || text.trim().is_empty()
            || !self.ready.load(Ordering::SeqCst)
            || !self.alive.load(Ordering::SeqCst)
        {
            return false;
        }
        lock(&self.state).analysis = Some(Pending {
            req_id,
            context: String::new(),
            reading: String::new(),
            continue_beam: 0,
            analyze_first: false,
            analyze: Vec::new(),
            translate: Some(text.to_string()),
            ahead: false,
            async_translate: true,
            dispatched_at: Instant::now(),
        });
        self.cv.notify_all();
        true
    }

    fn take_translation(&self) -> Option<(u64, Option<String>)> {
        lock(&self.translation).take()
    }

    fn side_request(
        &self,
        analyze: Vec<AnalyzeRequest>,
        translate: Option<String>,
        timeout: Duration,
    ) -> Option<Answer> {
        if !self.ready.load(Ordering::SeqCst) || !self.alive.load(Ordering::SeqCst) {
            return None;
        }
        let id = self.next_analysis.fetch_add(1, Ordering::SeqCst);
        let deadline = Instant::now() + timeout;
        let texts = analyze.len();
        lock(&self.state).analysis = Some(Pending {
            req_id: id,
            context: String::new(),
            reading: String::new(),
            continue_beam: 0,
            analyze_first: false,
            analyze,
            translate,
            ahead: false,
            async_translate: false,
            dispatched_at: Instant::now(),
        });
        self.cv.notify_all();
        let mut slot = lock(&self.analyzed);
        loop {
            if let Some((answered, _)) = slot.as_ref() {
                if *answered == id {
                    let answer = slot.take().map(|(_, a)| a).unwrap_or_default();
                    crate::diagnostics::log(format!(
                        "analysis id={id} texts={texts} words={:?} translated={} in {:.1} ms",
                        answer
                            .words
                            .as_ref()
                            .map(|w| w.iter().map(Vec::len).sum::<usize>()),
                        answer.translation.is_some(),
                        (timeout - deadline.saturating_duration_since(Instant::now()))
                            .as_secs_f64()
                            * 1000.0
                    ));
                    return Some(answer);
                }
            }
            let now = Instant::now();
            if now >= deadline || !self.alive.load(Ordering::SeqCst) {
                break;
            }
            slot = self
                .analyzed_cv
                .wait_timeout(slot, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        drop(slot);
        // not sent yet: it goes no more
        let mut st = lock(&self.state);
        if st.analysis.as_ref().is_some_and(|p| p.req_id == id) {
            st.analysis = None;
        }
        crate::diagnostics::log(format!("analysis id={id} unanswered in {timeout:?}"));
        None
    }
}

pub struct ChildDaemonClient {
    shared: Arc<Shared>,
    child: Option<Child>,
    writer: Option<JoinHandle<()>>,
    reader: Option<JoinHandle<()>>,
}

impl ChildDaemonClient {
    /// Spawn `setsuna-engine daemon --manifest <manifest>` and start the I/O
    /// threads. Returns immediately — does NOT wait for the daemon's `Ready`.
    pub fn spawn(
        manifest: &Path,
        engine_exe: &Path,
        notify: Notify,
        engine_cfg: &crate::config::EngineCfg,
    ) -> std::io::Result<Self> {
        let args = daemon_args(manifest, engine_cfg);
        crate::diagnostics::log(format!(
            "spawn engine={} args={:?}",
            engine_exe.display(),
            args
        ));
        let daemon_io::SpawnedChild {
            mut child,
            stdin,
            stdout,
        } = daemon_io::spawn_child(engine_exe, &args, "engine-stderr.log", "engine")?;

        let shared = Arc::new(Shared::new(engine_cfg));

        let writer = {
            let shared = shared.clone();
            let on_exit = shared.clone();
            daemon_io::spawn_guarded(
                "setsuna-writer",
                "writer thread",
                move || {
                    crate::diagnostics::log("writer thread start");
                    writer_loop(shared, stdin);
                },
                move || {
                    on_exit.stop();
                    crate::diagnostics::log("writer thread exit");
                },
            )
        };
        let writer = match writer {
            Ok(w) => w,
            Err(e) => {
                daemon_io::kill_and_wait(&mut child);
                return Err(e);
            }
        };
        let reader = {
            let shared = shared.clone();
            let on_exit = shared.clone();
            daemon_io::spawn_guarded(
                "setsuna-reader",
                "reader thread",
                move || {
                    crate::diagnostics::log("reader thread start");
                    reader_loop(shared, stdout, notify);
                },
                move || {
                    on_exit.stop();
                    crate::diagnostics::log("reader thread exit");
                },
            )
        };
        let reader = match reader {
            Ok(r) => r,
            Err(e) => {
                shared.stop();
                daemon_io::kill_and_wait(&mut child);
                let _ = writer.join();
                return Err(e);
            }
        };

        Ok(Self {
            shared,
            child: Some(child),
            writer: Some(writer),
            reader: Some(reader),
        })
    }
}

impl EngineClient for ChildDaemonClient {
    fn dispatch(&self, req_id: u64, context: &str, reading: &str) {
        self.dispatch_more(req_id, context, reading, 0);
    }

    fn dispatch_preview(&self, req_id: u64, context: &str, reading: &str) {
        self.shared
            .queue_conversion(req_id, context, reading, 0, true);
    }

    fn dispatch_more(&self, req_id: u64, context: &str, reading: &str, continue_beam: u32) {
        self.shared
            .queue_conversion(req_id, context, reading, continue_beam, false);
    }

    fn take_latest(&self) -> Option<EngineResult> {
        lock(&self.shared.latest).take()
    }

    fn wait_latest(&self, timeout: Duration) -> bool {
        self.shared.wait_latest(timeout)
    }

    fn analyze(&self, texts: &[AnalyzeRequest], timeout: Duration) -> Option<Vec<Vec<Word>>> {
        self.shared.analyze(texts, timeout)
    }

    fn translate(&self, text: &str, timeout: Duration) -> Option<String> {
        self.shared.translate(text, timeout)
    }

    fn pretranslate(&self, text: &str) {
        self.shared.pretranslate(text);
    }

    fn has_translator(&self) -> bool {
        self.shared.has_translator
    }

    fn start_translate(&self, req_id: u64, text: &str) -> bool {
        self.shared.start_translate(req_id, text)
    }

    fn take_translation(&self) -> Option<(u64, Option<String>)> {
        self.shared.take_translation()
    }

    fn is_ready(&self) -> bool {
        self.shared.ready.load(Ordering::SeqCst)
    }

    fn is_alive(&self) -> bool {
        self.shared.alive.load(Ordering::SeqCst)
    }
}

impl Drop for ChildDaemonClient {
    fn drop(&mut self) {
        self.shared.stop();
        daemon_io::stop_stdio_child(&mut self.writer, &mut self.child, &mut self.reader);
    }
}

/// The context for the log: its length, and its last 16 chars when what is
/// typed is logged.
fn context_field(context: &str) -> String {
    let n = context.chars().count();
    if crate::diagnostics::log_typed_text() {
        let tail: String = context.chars().skip(n.saturating_sub(16)).collect();
        format!("context_len={n} context_tail={tail:?}")
    } else {
        format!("context_len={n}")
    }
}

/// Wait for a request to send (one queued, none in flight) and put it in
/// flight; `None` once the client is gone.
fn next_request(shared: &Shared) -> Option<Pending> {
    let mut st = lock(&shared.state);
    while shared.alive.load(Ordering::SeqCst)
        && !((st.pending.is_some() || st.analysis.is_some()) && st.in_flight.is_none())
    {
        st = shared.cv.wait(st).unwrap_or_else(PoisonError::into_inner);
    }
    if !shared.alive.load(Ordering::SeqCst) {
        return None;
    }
    let p = st.analysis.take().or_else(|| st.pending.take())?;
    st.in_flight = Some(InFlight {
        req_id: p.req_id,
        reading: p.reading.clone(),
        context: p.context.nfkc().collect(),
        dispatched_at: p.dispatched_at,
        analyze: (!p.analyze.is_empty() || p.translate.is_some()) && !p.async_translate,
        async_translate: p.async_translate,
    });
    Some(p)
}

/// The request's line (no newline); `None`, with nothing left in flight,
/// when it cannot be written.
fn request_line(shared: &Shared, pending: &Pending) -> Option<String> {
    // The model is trained on NFKC text; the typed forms of symbols are
    // restored on the way back (postprocess), keyed on the original
    // reading kept in `in_flight`.
    let context: String = pending.context.nfkc().collect();
    let reading: String = pending.reading.nfkc().collect();
    let req = DaemonRequest {
        id: pending.req_id,
        context: &context,
        reading: &reading,
        host_postprocess: true,
        analyze_first: pending.analyze_first
            && pending.context == context
            && pending.reading == reading,
        continue_beam: pending.continue_beam,
        analyze: (!pending.analyze.is_empty()).then_some(&pending.analyze[..]),
        translate: pending.translate.as_deref().filter(|_| !pending.ahead),
        pretranslate: pending.translate.as_deref().filter(|_| pending.ahead),
    };
    crate::diagnostics::log(format!(
        "writer send req_id={} {}",
        pending.req_id,
        crate::diagnostics::text_field("reading", &pending.reading)
    ));
    match serde_json::to_string(&req) {
        Ok(l) => Some(l),
        Err(_) => {
            // Clear in_flight so the writer doesn't deadlock waiting
            // for a response that will never come.
            lock(&shared.state).in_flight = None;
            None
        }
    }
}

fn writer_loop(shared: Arc<Shared>, mut stdin: ChildStdin) {
    while let Some(pending) = next_request(&shared) {
        let Some(line) = request_line(&shared, &pending) else {
            continue;
        };
        if !daemon_io::write_json_line(&mut stdin, &line) {
            crate::diagnostics::log("writer failed: stdin closed");
            shared.stop();
            return;
        }
    }
}

fn reader_loop(shared: Arc<Shared>, stdout: ChildStdout, notify: Notify) {
    reader_pump(&shared, stdout, &notify);
    // The daemon's stdout has closed — it has exited (crash, model-load
    // failure, or our own kill on Drop). Release the writer thread: if a
    // request was in flight when the daemon died, the writer is parked
    // waiting on a response that will never arrive, and without this it
    // stays stuck (and conversion silently stops) until the client drops.
    if shared.alive.load(Ordering::SeqCst) {
        tracing::warn!("Setsuna engine daemon exited unexpectedly");
    }
    shared.stop();
    crate::diagnostics::log("reader loop marked client dead");
}

fn reader_pump(shared: &Shared, stdout: ChildStdout, notify: &Notify) {
    let mut reader = BufReader::new(stdout);
    daemon_io::read_json_stream(
        &mut reader,
        "reader",
        |_| shared.ready.store(true, Ordering::SeqCst),
        || {
            if let Some((resp, inflight)) = unanswered(shared) {
                deliver(shared, resp, inflight, notify);
            }
        },
        |trimmed| {
            if let Some((resp, inflight)) = take_response(shared, trimmed) {
                deliver(shared, resp, inflight, notify);
            }
        },
    );
}

/// The request in flight is answered with nothing (a line that does not
/// parse, or is too long, in its place): it is out of flight, so that the
/// next one goes, and whoever waits for it stops waiting.
fn unanswered(shared: &Shared) -> Option<(DaemonResponse, Option<InFlight>)> {
    let inflight = lock(&shared.state).in_flight.take();
    shared.cv.notify_all();
    match inflight {
        Some(f) if f.async_translate => Some((
            DaemonResponse {
                id: f.req_id,
                error: Some("unanswered".to_string()),
                ..DaemonResponse::default()
            },
            Some(f),
        )),
        Some(f) if f.analyze => {
            *lock(&shared.analyzed) = Some((f.req_id, Answer::default()));
            shared.analyzed_cv.notify_all();
            None
        }
        _ => {
            shared.answered_none();
            None
        }
    }
}

/// A response line read: the request it answers taken out of flight, so
/// that the next one goes at once. `None` for a blank line, one that does
/// not parse, or an error.
fn take_response(shared: &Shared, line: &str) -> Option<(DaemonResponse, Option<InFlight>)> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let resp: DaemonResponse = match serde_json::from_str(trimmed) {
        Ok(r) => r,
        Err(e) => {
            crate::diagnostics::log(format!(
                "reader parse failed: {e}; {}",
                crate::diagnostics::text_field("line", trimmed)
            ));
            return unanswered(shared);
        }
    };
    crate::diagnostics::log(format!(
        "reader response id={} candidates={} error={:?}",
        resp.id,
        resp.candidates.len(),
        resp.error
    ));
    // the reply to the request in flight only (id 0: the daemon could not
    // read it): one to a request given up on before (a stray line took its
    // reply's place, and the next went) is stale, not the next one's
    let inflight = {
        let mut st = lock(&shared.state);
        if !st
            .in_flight
            .as_ref()
            .is_some_and(|f| resp.id == f.req_id || resp.id == 0)
        {
            drop(st);
            crate::diagnostics::log(format!("reader stale response id={}", resp.id));
            return None;
        }
        st.in_flight.take()
    };
    shared.cv.notify_all();
    if inflight.as_ref().is_some_and(|f| f.analyze) {
        // to its caller, not the frontend
        let ok = resp.error.is_none();
        let answer = Answer {
            words: resp.analyses.filter(|_| ok),
            translation: resp.translation.filter(|_| ok),
        };
        *lock(&shared.analyzed) = Some((resp.id, answer));
        shared.analyzed_cv.notify_all();
        return None;
    }
    if resp.error.is_some() {
        if inflight.as_ref().is_some_and(|f| f.async_translate) {
            return Some((resp, inflight));
        }
        shared.answered_none();
        return None;
    }
    Some((resp, inflight))
}

/// Make a result the latest and tell the frontend, as soon as it arrives.
fn deliver(shared: &Shared, resp: DaemonResponse, inflight: Option<InFlight>, notify: &Notify) {
    if inflight.as_ref().is_some_and(|f| f.async_translate) {
        let text = resp
            .translation
            .filter(|t| resp.error.is_none() && !t.is_empty());
        let elapsed_ms = inflight
            .as_ref()
            .map_or(0.0, |f| f.dispatched_at.elapsed().as_secs_f64() * 1000.0);
        *lock(&shared.translation) = Some((resp.id, text.clone()));
        if shared.alive.load(Ordering::SeqCst) {
            crate::diagnostics::log(format!(
                "notify translate req_id={} translated={} engine_ms={} round_trip_ms={elapsed_ms:.1}",
                resp.id,
                text.is_some(),
                resp.engine_ms
                    .map_or("-".to_string(), |ms| format!("{ms:.1}"))
            ));
            notify(resp.id);
        }
        return;
    }
    let (reading, context, dispatched_at) = match inflight {
        Some(f) => (f.reading, f.context, f.dispatched_at),
        None => (String::new(), String::new(), Instant::now()),
    };
    let round_trip_ms = dispatched_at.elapsed().as_secs_f64() * 1000.0;
    let engine_ms = resp.engine_ms;
    {
        let mut slot = lock(&shared.latest);
        *slot = Some(EngineResult {
            req_id: resp.id,
            reading,
            context,
            candidates: resp.candidates,
            reading_pos: resp.candidate_reading_pos,
            scores: resp.candidate_scores,
            corrected_reading: resp.corrected_reading,
            engine_ms: resp.engine_ms,
            round_trip_ms,
            first_analysis: resp.first_analysis,
        });
    }
    shared.latest_cv.notify_all();
    if shared.alive.load(Ordering::SeqCst) {
        // where a conversion's time went: the engine's own, and from the
        // key's dispatch to here (the pipe, the server, the queue)
        crate::diagnostics::log(format!(
            "notify req_id={} engine_ms={} round_trip_ms={round_trip_ms:.2}",
            resp.id,
            engine_ms.map_or("-".to_string(), |ms| format!("{ms:.2}"))
        ));
        notify(resp.id);
    } else {
        crate::diagnostics::log(format!("notify skipped: client dropped req_id={}", resp.id));
    }
}

/// The engine client for the model and binary `cfg` names. On Windows it
/// connects to the login's shared server (`setsuna-engine serve`, one model
/// in memory for every app), starting it when there is none, in the
/// background: this returns at once; an elevated app has a child of its own
/// (a server it started would run elevated and serve the login's other apps
/// across that boundary), as does every app elsewhere. An app in an
/// AppContainer (a Store app, the Start menu's search) only connects to the
/// server another app started: a server it started would run in the
/// container where the others cannot reach it, and a child would load the
/// model once per sandbox; the installer lets AppContainers read the
/// install directory and `config.toml`, so it computes the same pipe name.
/// Returns `None` (→ raw-hiragana passthrough) when no model is found or
/// the client fails to start. `notify` is called from a client thread for
/// each result.
pub fn spawn_with_config(
    cfg: &crate::config::Config,
    notify: Notify,
) -> Option<Box<dyn EngineClient>> {
    let (manifest, engine_exe) = daemon_files(cfg)?;
    #[cfg(windows)]
    let notify = {
        use setsuna_pipe::win;
        if crate::config::process_is_elevated() {
            crate::diagnostics::log("engine: elevated, a child of this app's own");
            notify
        } else if win::is_app_container().unwrap_or(false) {
            return match pipe::PipeEngineClient::connect_only(
                &manifest,
                &engine_exe,
                notify,
                &cfg.engine,
            ) {
                Ok(c) => {
                    crate::diagnostics::log("engine: in an AppContainer, the shared engine only");
                    Some(Box::new(c))
                }
                Err((e, _)) => {
                    crate::diagnostics::log(format!(
                        "engine disabled: in an AppContainer, the shared engine cannot be named: {e}"
                    ));
                    None
                }
            };
        } else {
            let resident = resident_files(cfg);
            match pipe::PipeEngineClient::start(
                &manifest,
                &engine_exe,
                notify,
                &cfg.engine,
                &resident,
            ) {
                Ok(c) => return Some(Box::new(c)),
                Err((e, notify)) => {
                    crate::diagnostics::log(format!(
                        "engine pipe client failed: {e}; a child of this app's own"
                    ));
                    notify
                }
            }
        }
    };
    spawn_child(&manifest, &engine_exe, notify, &cfg.engine)
        .map(|c| Box::new(c) as Box<dyn EngineClient>)
}

/// A daemon of this process's own for `cfg`, never the shared server: the
/// concrete client, which one thread may start and another use (Android
/// starts it with the service, off the main thread, where the fork of the
/// app's process held the first field's focus). `None` as in
/// [`spawn_with_config`].
pub fn spawn_child_with_config(
    cfg: &crate::config::Config,
    notify: Notify,
) -> Option<ChildDaemonClient> {
    let (manifest, engine_exe) = daemon_files(cfg)?;
    spawn_child(&manifest, &engine_exe, notify, &cfg.engine)
}

fn daemon_files(cfg: &crate::config::Config) -> Option<(PathBuf, PathBuf)> {
    let file =
        |p: &Option<PathBuf>, key: &str| match p.as_deref().filter(|p| !p.as_os_str().is_empty()) {
            Some(p) if p.is_file() => Ok(p.to_path_buf()),
            Some(p) => Err(format!("[engine] {key} {} does not exist", p.display())),
            None => Err(format!("no [engine] {key}")),
        };
    let files = file(&cfg.engine.model_manifest, "model_manifest")
        .and_then(|m| Ok((m, file(&cfg.engine.engine_exe, "engine_exe")?)));
    match files {
        Ok(f) => Some(f),
        Err(e) => {
            tracing::warn!("engine disabled: {e}");
            crate::diagnostics::log(format!("engine disabled: {e}"));
            None
        }
    }
}

fn spawn_child(
    manifest: &Path,
    engine_exe: &Path,
    notify: Notify,
    engine_cfg: &crate::config::EngineCfg,
) -> Option<ChildDaemonClient> {
    match ChildDaemonClient::spawn(manifest, engine_exe, notify, engine_cfg) {
        Ok(c) => {
            tracing::info!(
                "engine daemon spawned: {} (manifest {})",
                engine_exe.display(),
                manifest.display(),
            );
            Some(c)
        }
        Err(e) => {
            tracing::warn!("engine daemon spawn failed: {}", e);
            crate::diagnostics::log(format!("engine daemon spawn failed: {e}"));
            None
        }
    }
}

/// The files the IME reads with every key, on the app's thread: the lexicon
/// and the mixed-input tables. The shared server keeps them in RAM for every
/// app (`setsuna_pipe::resident`).
#[cfg(windows)]
fn resident_files(cfg: &crate::config::Config) -> Vec<PathBuf> {
    let set = |p: &Option<String>| p.clone().filter(|p| !p.is_empty()).map(PathBuf::from);
    let tables =
        set(&cfg.frontend.mixed_model).and_then(|dir| crate::mixed_tables::mapped_file(&dir));
    tables.into_iter().chain(set(&cfg.lexicon.file)).collect()
}

/// Daemon command line derived from the engine config. Only knobs the
/// config sets are passed; the rest come from the manifest's
/// `decode_defaults` and the engine defaults. Values use the `--flag=value`
/// form so clap never reads a negative number as a short flag.
fn daemon_args(manifest: &Path, engine_cfg: &crate::config::EngineCfg) -> Vec<std::ffi::OsString> {
    let mut args: Vec<std::ffi::OsString> = vec![
        "daemon".into(),
        "--manifest".into(),
        manifest.as_os_str().to_owned(),
    ];
    args.extend(decode_flags(engine_cfg).into_iter().map(Into::into));
    args
}

/// The analyzer manifest `cfg` names, when it is set.
fn analyzer_of(cfg: &crate::config::EngineCfg) -> Option<&Path> {
    cfg.analyzer_manifest
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty())
}

fn translator_of(cfg: &crate::config::EngineCfg) -> Option<&Path> {
    cfg.translator_manifest
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty())
}

/// The reading corrector's manifest (`[engine] corrector_manifest`), when one is set.
fn corrector_of(cfg: &crate::config::EngineCfg) -> Option<&Path> {
    cfg.corrector_manifest
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty())
}

/// The Stage-2 neural reranker's manifest (`[engine] reranker_manifest`), when one is set.
fn reranker_of(cfg: &crate::config::EngineCfg) -> Option<&Path> {
    cfg.reranker_manifest
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty())
}

/// The flags after the manifest, `daemon`'s and `serve`'s: what changes the
/// engine's answers, and so what a shared server is named by.
fn decode_flags(engine_cfg: &crate::config::EngineCfg) -> Vec<String> {
    let mut args: Vec<String> = Vec::new();
    let c = engine_cfg;
    let mut flag = |name: &str, value: Option<String>| {
        if let Some(v) = value {
            args.push(format!("--{name}={v}"));
        }
    };
    flag("analyzer", analyzer_of(c).map(|p| p.display().to_string()));
    flag(
        "translator",
        translator_of(c).map(|p| p.display().to_string()),
    );
    flag(
        "corrector",
        corrector_of(c).map(|p| p.display().to_string()),
    );
    flag(
        "reranker",
        reranker_of(c).map(|p| p.display().to_string()),
    );
    // the IME's default where config.toml sets none (or not a number, rather than an engine that
    // does not start), given whenever a corrector is configured
    flag(
        "corrector-threshold",
        c.corrector_threshold
            .filter(|t| !t.is_nan())
            .or_else(|| corrector_of(c).map(|_| crate::config::DEFAULT_CORRECTOR_THRESHOLD))
            .map(|t| t.to_string()),
    );
    use crate::config as d;
    let unless = |v: u64, default: u64| (v != default).then(|| v.to_string());
    let chars = if c.context_reading {
        c.context_chars
    } else {
        0
    };
    flag(
        "context-chars",
        unless(chars as u64, d::DEFAULT_CONTEXT_CHARS as u64),
    );
    flag(
        "context-reading-max",
        unless(
            c.context_reading_max as u64,
            d::DEFAULT_CONTEXT_READING_MAX as u64,
        ),
    );
    flag(
        "analyzer-idle-secs",
        unless(c.analyzer_idle_secs, d::DEFAULT_ANALYZER_IDLE_SECS),
    );
    flag(
        "translator-idle-secs",
        unless(c.translator_idle_secs, d::DEFAULT_TRANSLATOR_IDLE_SECS),
    );
    if !c.translate_by_sentence {
        args.push("--translate-whole".to_string());
    }
    args
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EngineCfg;
    use std::thread;

    fn args_of(cfg: &EngineCfg) -> Vec<String> {
        daemon_args(Path::new("m.manifest.json"), cfg)
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn engine_knobs_go_to_the_engine_only_when_changed() {
        let changed = EngineCfg {
            context_chars: 16,
            context_reading_max: 40,
            analyzer_idle_secs: 30,
            translator_idle_secs: 600,
            translate_by_sentence: false,
            ..EngineCfg::default()
        };
        let args = args_of(&changed);
        for want in [
            "--context-chars=16",
            "--context-reading-max=40",
            "--analyzer-idle-secs=30",
            "--translator-idle-secs=600",
            "--translate-whole",
        ] {
            assert!(args.iter().any(|a| a == want), "{want}: {args:?}");
        }
        let off = EngineCfg {
            context_reading: false,
            ..EngineCfg::default()
        };
        assert!(args_of(&off).iter().any(|a| a == "--context-chars=0"));
    }

    #[test]
    fn daemon_args_pass_only_set_knobs() {
        assert_eq!(
            args_of(&EngineCfg::default()),
            ["daemon", "--manifest", "m.manifest.json",]
        );
        let retired = crate::config::Config::load_from_str(
            "[engine]\nbeam_width = 20\nsymbol_token = true\nvocab_blacklist = [724]\nmodel_dir = \"m\"",
        )
        .unwrap();
        assert_eq!(args_of(&retired.engine), args_of(&EngineCfg::default()));
        let analyzer = EngineCfg {
            analyzer_manifest: Some(PathBuf::from("a/analyzer.manifest.json")),
            ..EngineCfg::default()
        };
        assert_eq!(
            args_of(&analyzer).last().unwrap(),
            &format!(
                "--analyzer={}",
                Path::new("a/analyzer.manifest.json").display()
            )
        );
        // a reading corrector of its own; an empty path none
        let corrector = EngineCfg {
            corrector_manifest: Some(PathBuf::from("c/corrector.manifest.json")),
            ..EngineCfg::default()
        };
        // with it, the IME's default threshold where config.toml sets none
        let args = args_of(&corrector);
        assert_eq!(
            args[args.len() - 2..],
            [
                format!(
                    "--corrector={}",
                    Path::new("c/corrector.manifest.json").display()
                ),
                "--corrector-threshold=4".to_string()
            ]
        );
        let none = EngineCfg {
            corrector_manifest: Some(PathBuf::new()),
            ..EngineCfg::default()
        };
        assert!(!args_of(&none).iter().any(|a| a.starts_with("--corrector")));
        // the corrector's threshold, when config.toml names one
        let threshold = EngineCfg {
            corrector_threshold: Some(4.0),
            ..EngineCfg::default()
        };
        assert_eq!(
            args_of(&threshold).last().unwrap(),
            "--corrector-threshold=4"
        );
        let below = EngineCfg {
            corrector_threshold: Some(-1.5),
            ..EngineCfg::default()
        };
        assert_eq!(
            args_of(&below).last().unwrap(),
            "--corrector-threshold=-1.5"
        );
        let nan = EngineCfg {
            corrector_threshold: Some(f32::NAN),
            ..EngineCfg::default()
        };
        assert!(!args_of(&nan).iter().any(|a| a.starts_with("--corrector")));
        let empty = EngineCfg {
            analyzer_manifest: Some(PathBuf::new()),
            ..EngineCfg::default()
        };
        assert_eq!(args_of(&empty), args_of(&EngineCfg::default()));
    }

    #[test]
    fn only_previews_with_unchanged_text_ask_for_a_first_analysis() {
        for (preview, enabled, ctx, reading, expected) in [
            (true, true, "明日は", "はれ", true),
            (false, true, "明日は", "はれ", false),
            (true, false, "明日は", "はれ", false),
            (true, true, "Ａ", "はれ", false),
            (true, true, "明日は", "ﾊﾚ", false),
        ] {
            let shared = Shared::new(&EngineCfg {
                analyzer_manifest: enabled.then(|| PathBuf::from("a.json")),
                ..EngineCfg::default()
            });
            shared.queue_conversion(9, ctx, reading, 0, preview);
            let pending = next_request(&shared).unwrap();
            let line = request_line(&shared, &pending).unwrap();
            let json: serde_json::Value = serde_json::from_str(&line).unwrap();
            assert_eq!(json.get("analyze_first").is_some(), expected);
            assert!(json.get("analyze").is_none());
            let reply = if expected {
                r#"{"id":9,"candidates":["晴れ"],"first_analysis":[{"surface":"晴れ","start":0,"end":2,"reading":"はれ"}]}"#
            } else {
                r#"{"id":9,"candidates":["晴れ"]}"#
            };
            let (resp, inflight) = take_response(&shared, reply).unwrap();
            let notify: Notify = Box::new(|id| assert_eq!(id, 9));
            deliver(&shared, resp, inflight, &notify);
            let result = lock(&shared.latest).take().unwrap();
            assert_eq!(result.first_analysis.is_some(), expected);
            assert_eq!(result.candidates, ["晴れ"]);
            assert!(lock(&shared.analyzed).is_none());
        }
    }

    #[test]
    fn an_analysis_goes_first_and_returns_to_its_caller() {
        let cfg = EngineCfg {
            analyzer_manifest: Some(PathBuf::from("a.json")),
            ..EngineCfg::default()
        };
        let shared = Arc::new(Shared::new(&cfg));
        shared.ready.store(true, Ordering::SeqCst);
        lock(&shared.state).pending = Some(Pending {
            req_id: 7,
            context: String::new(),
            reading: "きょう".into(),
            continue_beam: 0,
            analyze_first: false,
            analyze: Vec::new(),
            translate: None,
            ahead: false,
            async_translate: false,
            dispatched_at: Instant::now(),
        });
        // the engine's side: the analysis is sent first, then the conversion
        let engine = {
            let shared = shared.clone();
            thread::spawn(move || {
                // once it is queued: a writer free before then sends what
                // is pending (the test raced it under load)
                while lock(&shared.state).analysis.is_none() {
                    thread::sleep(Duration::from_millis(1));
                }
                let first = next_request(&shared).unwrap();
                let line = request_line(&shared, &first).unwrap();
                let v: serde_json::Value = serde_json::from_str(&line).unwrap();
                assert_eq!(v["analyze"][0]["text"], "今日");
                assert!(v["analyze"][0].get("context").is_none());
                let answer = format!(
                    r#"{{"id":{},"analyses":[[{{"surface":"今日","start":0,"end":2,"reading":"きょう","pos":"名詞","pos2":"普通名詞","cost":100}}]],"engine_ms":0.1}}"#,
                    first.req_id
                );
                assert!(take_response(&shared, &answer).is_none());
                let second = next_request(&shared).unwrap();
                assert_eq!((second.req_id, second.analyze.len()), (7, 0));
                let line = request_line(&shared, &second).unwrap();
                let v: serde_json::Value = serde_json::from_str(&line).unwrap();
                assert_eq!(v["host_postprocess"], true);
            })
        };
        let words = shared
            .analyze(&[AnalyzeRequest::of("今日")], Duration::from_secs(5))
            .unwrap();
        engine.join().unwrap();
        assert_eq!(words[0][0].reading.as_deref(), Some("きょう"));
        assert_eq!(words[0][0].pos2, "普通名詞");
        // no analyzer, or not ready: nothing asked
        let none = Shared::new(&EngineCfg::default());
        none.ready.store(true, Ordering::SeqCst);
        assert!(none
            .analyze(&[AnalyzeRequest::of("今日")], Duration::from_secs(1))
            .is_none());
        assert!(lock(&none.state).analysis.is_none());
        // unanswered in time: taken back
        lock(&shared.state).in_flight = Some(InFlight {
            req_id: 0,
            reading: String::new(),
            context: String::new(),
            dispatched_at: Instant::now(),
            analyze: false,
            async_translate: false,
        });
        assert!(shared
            .analyze(&[AnalyzeRequest::of("今日")], Duration::from_millis(20))
            .is_none());
        assert!(lock(&shared.state).analysis.is_none());
    }

    /// A result delivered wakes who waits for one (Enter, for the
    /// conversion of what is typed); none in time is false.
    #[test]
    fn waiting_for_a_result() {
        let shared = Arc::new(Shared::new(&EngineCfg::default()));
        assert!(!shared.wait_latest(Duration::from_millis(20)));
        let engine = {
            let shared = shared.clone();
            thread::spawn(move || {
                thread::sleep(Duration::from_millis(30));
                lock(&shared.state).in_flight = Some(InFlight {
                    req_id: 3,
                    reading: "きょう".into(),
                    context: String::new(),
                    dispatched_at: Instant::now(),
                    analyze: false,
                    async_translate: false,
                });
                let line = r#"{"id":3,"candidates":["今日"],"engine_ms":0.1}"#;
                let (resp, inflight) = take_response(&shared, line).unwrap();
                let notify: Notify = Box::new(|_| {});
                deliver(&shared, resp, inflight, &notify);
            })
        };
        assert!(shared.wait_latest(Duration::from_secs(5)));
        engine.join().unwrap();
        let result = lock(&shared.latest).take().unwrap();
        assert_eq!(
            (result.req_id, result.candidates),
            (3, vec!["今日".to_string()])
        );
    }

    #[test]
    fn a_translation_goes_before_conversions_and_comes_back_to_its_caller() {
        let cfg = EngineCfg {
            translator_manifest: Some(PathBuf::from("t.json")),
            ..EngineCfg::default()
        };
        assert!(decode_flags(&cfg)
            .iter()
            .any(|f| f.starts_with("--translator=")));
        let shared = Arc::new(Shared::new(&cfg));
        shared.ready.store(true, Ordering::SeqCst);
        lock(&shared.state).pending = Some(Pending {
            req_id: 7,
            context: String::new(),
            reading: "きょう".into(),
            continue_beam: 0,
            analyze_first: false,
            analyze: Vec::new(),
            translate: None,
            ahead: false,
            async_translate: false,
            dispatched_at: Instant::now(),
        });
        let engine = {
            let shared = shared.clone();
            thread::spawn(move || {
                while lock(&shared.state).analysis.is_none() {
                    thread::sleep(Duration::from_millis(1));
                }
                let first = next_request(&shared).unwrap();
                let line = request_line(&shared, &first).unwrap();
                let v: serde_json::Value = serde_json::from_str(&line).unwrap();
                assert_eq!(v["translate"], "今日は晴れ");
                assert!(v.get("analyze").is_none());
                let answer = format!(
                    r#"{{"id":{},"translation":"It is sunny today.","engine_ms":0.1}}"#,
                    first.req_id
                );
                assert!(take_response(&shared, &answer).is_none());
                let second = next_request(&shared).unwrap();
                assert_eq!(second.req_id, 7);
            })
        };
        let text = shared.translate("今日は晴れ", Duration::from_secs(5));
        engine.join().unwrap();
        assert_eq!(text.as_deref(), Some("It is sunny today."));
        let none = Shared::new(&EngineCfg::default());
        none.ready.store(true, Ordering::SeqCst);
        assert!(none.translate("今日", Duration::from_secs(1)).is_none());
    }

    #[test]
    fn a_translation_ahead_is_sent_unwaited_and_its_answer_goes_to_no_one() {
        let cfg = EngineCfg {
            translator_manifest: Some(PathBuf::from("t.json")),
            ..EngineCfg::default()
        };
        let shared = Shared::new(&cfg);
        shared.pretranslate("今日は晴れ");
        assert!(lock(&shared.state).analysis.is_none());
        shared.ready.store(true, Ordering::SeqCst);
        shared.pretranslate("今日は晴れ");
        let first = next_request(&shared).unwrap();
        let line = request_line(&shared, &first).unwrap();
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["pretranslate"], "今日は晴れ");
        assert!(v.get("translate").is_none());
        let answer = format!(
            r#"{{"id":{},"translation":"","engine_ms":0.1}}"#,
            first.req_id
        );
        assert!(take_response(&shared, &answer).is_none());
        assert!(lock(&shared.latest).is_none());
        assert!(lock(&shared.state).in_flight.is_none());
        lock(&shared.state).analysis = Some(Pending {
            req_id: 9,
            context: String::new(),
            reading: String::new(),
            continue_beam: 0,
            analyze_first: false,
            analyze: vec![AnalyzeRequest::of("今日")],
            translate: None,
            ahead: false,
            async_translate: false,
            dispatched_at: Instant::now(),
        });
        shared.pretranslate("明日");
        assert_eq!(
            lock(&shared.state).analysis.as_ref().map(|p| p.req_id),
            Some(9)
        );
        let none = Shared::new(&EngineCfg::default());
        none.ready.store(true, Ordering::SeqCst);
        none.pretranslate("今日");
        assert!(lock(&none.state).analysis.is_none());
    }

    #[test]
    fn an_async_translation_notifies_and_returns_through_take_translation() {
        let cfg = EngineCfg {
            translator_manifest: Some(PathBuf::from("t.json")),
            ..EngineCfg::default()
        };
        let shared = Shared::new(&cfg);
        shared.ready.store(true, Ordering::SeqCst);
        assert!(shared.start_translate(42, "今日は晴れ"));
        let req = next_request(&shared).unwrap();
        assert_eq!(req.req_id, 42);
        let line = request_line(&shared, &req).unwrap();
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["translate"], "今日は晴れ");
        let answer = r#"{"id":42,"translation":"It is sunny today.","engine_ms":12.5}"#;
        let (resp, inflight) = take_response(&shared, answer).unwrap();
        let woken = Arc::new(AtomicU64::new(0));
        let woken_cb = woken.clone();
        let notify: Notify = Box::new(move |id| {
            woken_cb.store(id, Ordering::SeqCst);
        });
        deliver(&shared, resp, inflight, &notify);
        assert_eq!(woken.load(Ordering::SeqCst), 42);
        assert_eq!(
            shared.take_translation(),
            Some((42, Some("It is sunny today.".to_string())))
        );
        assert!(lock(&shared.latest).is_none());

        // error answer still wakes the caller with None
        assert!(shared.start_translate(43, "だめ"));
        let _ = next_request(&shared).unwrap();
        let (resp, inflight) =
            take_response(&shared, r#"{"id":43,"translation":"","error":"failed"}"#).unwrap();
        deliver(&shared, resp, inflight, &notify);
        assert_eq!(woken.load(Ordering::SeqCst), 43);
        assert_eq!(shared.take_translation(), Some((43, None)));
    }

    /// A request answered with an error, or with a line that does not
    /// parse, ends the wait for its result at once and lets the next one
    /// go; the client stopped wakes whoever waits.
    #[test]
    fn a_wait_ends_with_an_answer_of_nothing_or_the_client() {
        let in_flight = |shared: &Shared| {
            lock(&shared.state).in_flight = Some(InFlight {
                req_id: 4,
                reading: "きょう".into(),
                context: String::new(),
                dispatched_at: Instant::now(),
                analyze: false,
                async_translate: false,
            });
        };
        for line in [r#"{"id":4,"error":"bad"}"#, "not json"] {
            let shared = Arc::new(Shared::new(&EngineCfg::default()));
            in_flight(&shared);
            let engine = {
                let shared = shared.clone();
                thread::spawn(move || {
                    thread::sleep(Duration::from_millis(30));
                    assert!(take_response(&shared, line).is_none());
                })
            };
            let start = Instant::now();
            assert!(!shared.wait_latest(Duration::from_secs(5)));
            assert!(start.elapsed() < Duration::from_secs(4), "{line}");
            engine.join().unwrap();
            assert!(lock(&shared.state).in_flight.is_none(), "{line}");
        }
        // the late reply to a request given up on is not the next one's
        let shared = Arc::new(Shared::new(&EngineCfg::default()));
        in_flight(&shared);
        lock(&shared.state).in_flight.as_mut().unwrap().req_id = 5;
        let late = r#"{"id":4,"candidates":["今日"],"engine_ms":0.1}"#;
        assert!(take_response(&shared, late).is_none());
        assert_eq!(
            lock(&shared.state).in_flight.as_ref().map(|f| f.req_id),
            Some(5)
        );
        let shared = Arc::new(Shared::new(&EngineCfg::default()));
        let waiter = {
            let shared = shared.clone();
            thread::spawn(move || next_request(&shared))
        };
        thread::sleep(Duration::from_millis(30));
        shared.stop();
        assert!(waiter.join().unwrap().is_none());
        let start = Instant::now();
        assert!(!shared.wait_latest(Duration::from_secs(5)));
        assert!(start.elapsed() < Duration::from_secs(1));
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("setsuna-discovery-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn touch(&self, rel: &str) -> PathBuf {
            let p = self.0.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, "{}").unwrap();
            p
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn the_engine_runs_only_the_files_the_config_names() {
        let t = TempDir::new("files");
        let (m, e) = (t.touch("m.manifest.json"), t.touch("setsuna-engine"));
        t.touch("models/converter/other.manifest.json");
        let cfg = |manifest: Option<PathBuf>, exe: Option<PathBuf>| {
            let mut c = crate::config::Config::default();
            c.engine.model_manifest = manifest;
            c.engine.engine_exe = exe;
            c
        };
        assert_eq!(
            daemon_files(&cfg(Some(m.clone()), Some(e.clone()))),
            Some((m.clone(), e.clone()))
        );
        assert_eq!(daemon_files(&cfg(None, Some(e.clone()))), None);
        assert_eq!(daemon_files(&cfg(Some(m.clone()), None)), None);
        assert_eq!(
            daemon_files(&cfg(Some(t.0.join("absent.json")), Some(e))),
            None
        );
        assert_eq!(daemon_files(&cfg(Some(m), Some(PathBuf::new()))), None);
    }
}
