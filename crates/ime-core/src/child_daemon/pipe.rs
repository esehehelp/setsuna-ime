//! Client of the login's shared `setsuna-engine serve` process (Windows):
//! one conversion model in memory for the IME of every app instead of a
//! child per app.
//!
//! The pipe's name comes from the user, the manifest, the binary and the
//! decode flags (`setsuna_pipe::engine_pipe_name`); the server is started
//! with the same flags and that name. One I/O thread connects at once
//! (starting the server when the pipe does not exist), then sends each
//! request and reads its response on the same synchronous handle, one in
//! flight at most, as the child's writer and reader do; a second thread
//! paces and posts the results, so the next request goes while one waits.
//! A pipe that broke (the server killed or gone) is connected again, the
//! server started again, and the request sent again; when that fails, the
//! client starts a child of this app's own and passes it everything from
//! then on, so conversion never stops for want of the server.
//!
//! In an AppContainer (a Store app's sandbox, the Start menu's search) the
//! client only connects ([`PipeEngineClient::connect_only`]): it never
//! starts a server (it would run in the sandbox, out of the other apps'
//! reach) nor a child (a model loaded per sandbox). With no server to reach
//! it gives up, and the frontend tries again later.

use std::ffi::OsString;
use std::io::{self, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use setsuna_pipe::win::{self, Pipe};
use setsuna_pipe::{engine_pipe_name, exe_identity};

use crate::daemon_io::lock;
use crate::daemon_io::pipe::{self as shared_pipe, PipeTarget};

use super::{
    decode_flags, deliver, next_request, request_line, take_response, ChildDaemonClient,
    DaemonResponse, InFlight, Pending, Shared,
};
use crate::engine_client::{AnalyzeRequest, EngineClient, EngineResult, Notify, Word};

/// What the I/O thread needs to start the child it falls back to.
struct Fallback {
    manifest: PathBuf,
    exe: PathBuf,
    cfg: crate::config::EngineCfg,
    notify: Arc<Mutex<Notify>>,
    /// The child, once started: every call goes to it.
    child: Mutex<Option<ChildDaemonClient>>,
}

pub struct PipeEngineClient {
    shared: Arc<Shared>,
    fallback: Arc<Fallback>,
    /// The server's pid while connected, else 0.
    server: Arc<AtomicU32>,
    io: Option<JoinHandle<()>>,
    poster: Option<JoinHandle<()>>,
}

impl PipeEngineClient {
    /// Start the I/O thread, which connects to the server for `manifest`
    /// (starting `exe serve` when there is none, to keep the files
    /// `resident` in RAM). Returns immediately; on an error before any
    /// thread runs, `notify` comes back with it.
    pub fn start(
        manifest: &Path,
        exe: &Path,
        notify: Notify,
        cfg: &crate::config::EngineCfg,
        resident: &[PathBuf],
    ) -> Result<Self, (io::Error, Notify)> {
        Self::open(manifest, exe, notify, cfg, Some(resident))
    }

    /// The client of a server some other app started: never a server or a
    /// child of its own. It stops being alive when there is none to reach.
    pub fn connect_only(
        manifest: &Path,
        exe: &Path,
        notify: Notify,
        cfg: &crate::config::EngineCfg,
    ) -> Result<Self, (io::Error, Notify)> {
        Self::open(manifest, exe, notify, cfg, None)
    }

    fn open(
        manifest: &Path,
        exe: &Path,
        notify: Notify,
        cfg: &crate::config::EngineCfg,
        start: Option<&[PathBuf]>,
    ) -> Result<Self, (io::Error, Notify)> {
        let target = match target(manifest, exe, cfg, start) {
            Ok(t) => t,
            Err(e) => return Err((e, notify)),
        };
        crate::diagnostics::log(format!("engine pipe={} exe={}", target.name, exe.display()));
        let notify = Arc::new(Mutex::new(notify));
        let shared = Arc::new(Shared::new(cfg));
        let fallback = Arc::new(Fallback {
            manifest: manifest.to_path_buf(),
            exe: exe.to_path_buf(),
            cfg: cfg.clone(),
            notify: notify.clone(),
            child: Mutex::new(None),
        });
        let server = Arc::new(AtomicU32::new(0));
        let (post, posts) = mpsc::channel::<(DaemonResponse, Option<InFlight>)>();
        let spawn = |name: &str, f: Box<dyn FnOnce() + Send>| {
            thread::Builder::new().name(name.into()).spawn(f)
        };
        let poster = {
            let shared = shared.clone();
            let notify: Notify = Box::new(move |id| (lock(&notify))(id));
            spawn(
                "setsuna-engine-post",
                Box::new(move || {
                    for (resp, inflight) in posts {
                        deliver(&shared, resp, inflight, &notify);
                    }
                }),
            )
        };
        let poster = match poster {
            Ok(p) => p,
            Err(e) => {
                let notify = take_notify(fallback);
                return Err((e, notify));
            }
        };
        let io = {
            let (shared, fallback, server) = (shared.clone(), fallback.clone(), server.clone());
            spawn(
                "setsuna-engine-pipe",
                Box::new(move || {
                    io_loop(&shared, &server, &target, &post, &fallback);
                    crate::diagnostics::log("engine pipe thread exit");
                }),
            )
        };
        let io = match io {
            Ok(io) => io,
            Err(e) => {
                // the poster ends with the channel, whose sender the closure held
                let _ = poster.join();
                return Err((e, take_notify(fallback)));
            }
        };
        Ok(Self {
            shared,
            fallback,
            server,
            io: Some(io),
            poster: Some(poster),
        })
    }

    /// The pid of the server connected to, while the connection lasts.
    pub fn server_pid(&self) -> Option<u32> {
        Some(self.server.load(Ordering::SeqCst)).filter(|&pid| pid != 0)
    }
}

/// The frontend's callback back out of a fallback no thread holds any more.
fn take_notify(fallback: Arc<Fallback>) -> Notify {
    let notify = Arc::try_unwrap(fallback)
        .ok()
        .and_then(|f| Arc::try_unwrap(f.notify).ok())
        .and_then(|n| n.into_inner().ok());
    notify.unwrap_or_else(|| Box::new(|_| {}))
}

/// The pipe's name and the server's command line for this config; `start`:
/// the server may be started, with these files to keep in RAM. They are no
/// part of the name: they change no answer, and an app that cannot tell them
/// (an AppContainer) must find the same server.
fn target(
    manifest: &Path,
    exe: &Path,
    cfg: &crate::config::EngineCfg,
    start: Option<&[PathBuf]>,
) -> io::Result<PipeTarget> {
    let user = win::user_sid()?;
    let key = win::login_key(&user, start.is_some())?;
    let flags = decode_flags(cfg);
    let name = engine_pipe_name(
        &user,
        &key,
        &std::fs::canonicalize(manifest)?,
        &exe_identity(exe)?,
        &flags,
    );
    let mut args: Vec<OsString> = vec![
        "serve".into(),
        "--manifest".into(),
        manifest.as_os_str().to_owned(),
    ];
    args.extend(flags.into_iter().map(OsString::from));
    args.push("--pipe".into());
    args.push(name.clone().into());
    for file in start.unwrap_or_default() {
        args.push("--resident".into());
        args.push(file.as_os_str().to_owned());
    }
    if let Some(log) = crate::diagnostics::log_path("engine-stderr.log") {
        args.push("--log".into());
        args.push(log.into_os_string());
    }
    Ok(PipeTarget {
        name,
        user,
        exe: exe.to_path_buf(),
        args,
        start: start.is_some(),
        label: "engine",
    })
}

impl EngineClient for PipeEngineClient {
    fn dispatch(&self, req_id: u64, context: &str, reading: &str) {
        self.dispatch_more(req_id, context, reading, 0);
    }

    fn dispatch_more(&self, req_id: u64, context: &str, reading: &str, continue_beam: u32) {
        if reading.is_empty() {
            return;
        }
        // the fallback's lock first: the I/O thread hands the queued
        // request to the child under it
        let child = lock(&self.fallback.child);
        if let Some(child) = child.as_ref() {
            return child.dispatch_more(req_id, context, reading, continue_beam);
        }
        crate::diagnostics::log(format!(
            "dispatch req_id={req_id} {} {} continue_beam={continue_beam}",
            super::context_field(context),
            crate::diagnostics::text_field("reading", reading)
        ));
        lock(&self.shared.state).pending = Some(Pending {
            req_id,
            context: context.to_string(),
            reading: reading.to_string(),
            continue_beam,
            analyze: Vec::new(),
            translate: None,
            ahead: false,
            async_translate: false,
            dispatched_at: Instant::now(),
        });
        drop(child);
        self.shared.cv.notify_all();
    }

    fn take_latest(&self) -> Option<EngineResult> {
        let ours = lock(&self.shared.latest).take();
        ours.or_else(|| lock(&self.fallback.child).as_ref()?.take_latest())
    }

    fn wait_latest(&self, timeout: Duration) -> bool {
        // not under the fallback's lock, which the I/O thread takes
        let child = lock(&self.fallback.child)
            .as_ref()
            .map(|c| c.shared.clone());
        child
            .as_deref()
            .unwrap_or(&self.shared)
            .wait_latest(timeout)
    }

    fn analyze(&self, texts: &[AnalyzeRequest], timeout: Duration) -> Option<Vec<Vec<Word>>> {
        if let Some(child) = lock(&self.fallback.child).as_ref() {
            return child.analyze(texts, timeout);
        }
        self.shared.analyze(texts, timeout)
    }

    fn translate(&self, text: &str, timeout: Duration) -> Option<String> {
        if let Some(child) = lock(&self.fallback.child).as_ref() {
            return child.translate(text, timeout);
        }
        self.shared.translate(text, timeout)
    }

    fn pretranslate(&self, text: &str) {
        if let Some(child) = lock(&self.fallback.child).as_ref() {
            return child.pretranslate(text);
        }
        self.shared.pretranslate(text);
    }

    fn has_translator(&self) -> bool {
        match lock(&self.fallback.child).as_ref() {
            Some(child) => child.has_translator(),
            None => self.shared.has_translator,
        }
    }

    fn start_translate(&self, req_id: u64, text: &str) -> bool {
        if let Some(child) = lock(&self.fallback.child).as_ref() {
            return child.start_translate(req_id, text);
        }
        self.shared.start_translate(req_id, text)
    }

    fn take_translation(&self) -> Option<(u64, Option<String>)> {
        let ours = self.shared.take_translation();
        ours.or_else(|| lock(&self.fallback.child).as_ref()?.take_translation())
    }

    fn is_ready(&self) -> bool {
        match lock(&self.fallback.child).as_ref() {
            Some(child) => child.is_ready(),
            None => self.shared.ready.load(Ordering::SeqCst),
        }
    }

    fn is_alive(&self) -> bool {
        match lock(&self.fallback.child).as_ref() {
            Some(child) => child.is_alive(),
            None => self.shared.alive.load(Ordering::SeqCst),
        }
    }
}

impl Drop for PipeEngineClient {
    fn drop(&mut self) {
        self.shared.stop();
        let io_done = match self.io.take() {
            Some(io) => shared_pipe::stop_io_thread(
                io,
                || {
                    drop(self.shared.state.lock());
                    self.shared.cv.notify_all();
                },
                "engine",
            ),
            None => true,
        };
        // the I/O thread gone, the channel is closed: the poster ends after
        // the result it is posting, if any
        if let Some(poster) = self.poster.take() {
            if io_done {
                let _ = poster.join();
            }
        }
        // the child, if any, stops with its own Drop
        lock(&self.fallback.child).take();
    }
}

fn io_loop(
    shared: &Shared,
    server: &AtomicU32,
    target: &PipeTarget,
    post: &mpsc::Sender<(DaemonResponse, Option<InFlight>)>,
    fallback: &Fallback,
) {
    // connect at once: the server (and its model) comes up while the user
    // starts typing
    let mut conn = match connect(shared, server, target) {
        Ok(c) => Some(c),
        Err(e) => return give_up(shared, fallback, target, &e),
    };
    while let Some(pending) = next_request(shared) {
        let Some(mut line) = request_line(shared, &pending) else {
            continue;
        };
        line.push('\n');
        // a broken pipe is tried once more on a new connection
        let mut response = None;
        for attempt in 0..2 {
            if conn.is_none() {
                match connect(shared, server, target) {
                    Ok(c) => conn = Some(c),
                    Err(e) => {
                        if pending.analyze.is_empty() && pending.translate.is_none() {
                            // what was queued since goes to the child too
                            lock(&shared.state).pending.get_or_insert(pending);
                        } else if pending.async_translate {
                            let _ = post.send((
                                DaemonResponse {
                                    id: pending.req_id,
                                    error: Some("pipe lost".to_string()),
                                    ..DaemonResponse::default()
                                },
                                lock(&shared.state).in_flight.take(),
                            ));
                        } else {
                            // an analysis is waited for: it gets nothing,
                            // now rather than when its wait ends
                            *lock(&shared.analyzed) =
                                Some((pending.req_id, super::Answer::default()));
                            shared.analyzed_cv.notify_all();
                        }
                        return give_up(shared, fallback, target, &e);
                    }
                }
            }
            let reader = conn.as_mut().expect("connected above");
            match exchange(reader, &line, pending.req_id) {
                Ok(r) => {
                    response = Some(r);
                    break;
                }
                Err(e) => {
                    conn = None;
                    server.store(0, Ordering::SeqCst);
                    if !shared.alive.load(Ordering::SeqCst) {
                        return;
                    }
                    crate::diagnostics::log(format!("engine pipe lost: {e} (attempt {attempt})"));
                }
            }
        }
        match response {
            Some(line) => {
                if let Some(r) = take_response(shared, &line) {
                    if post.send(r).is_err() {
                        return;
                    }
                }
            }
            None => {
                // pipe lost twice: release in_flight and wake whoever waited
                if let Some(r) = super::unanswered(shared) {
                    if post.send(r).is_err() {
                        return;
                    }
                }
            }
        }
    }
}

/// The server cannot be had: start a child of this app's own and pass it
/// the queued request; every call goes to it from then on. Connecting only,
/// the client is no longer alive instead.
fn give_up(shared: &Shared, fallback: &Fallback, target: &PipeTarget, e: &io::Error) {
    if !shared.alive.load(Ordering::SeqCst) {
        return;
    }
    if !target.start {
        crate::diagnostics::log(format!(
            "engine pipe unusable: {e}; no shared engine to reach from here, kana only"
        ));
        shared.stop();
        return;
    }
    // under the fallback's lock, which the client's drop takes the child
    // under after it stopped: a child started once the client is gone
    // would be no one's
    let mut child = lock(&fallback.child);
    if !shared.alive.load(Ordering::SeqCst) {
        return;
    }
    crate::diagnostics::log(format!(
        "engine pipe unusable: {e}; a child of this app's own"
    ));
    let notify = fallback.notify.clone();
    let notify: Notify = Box::new(move |id| (lock(&notify))(id));
    match ChildDaemonClient::spawn(&fallback.manifest, &fallback.exe, notify, &fallback.cfg) {
        Ok(c) => {
            let queued = {
                let mut st = lock(&shared.state);
                st.in_flight = None;
                st.pending.take()
            };
            if let Some(p) = queued {
                c.dispatch_more(p.req_id, &p.context, &p.reading, p.continue_beam);
            }
            *child = Some(c);
            // who waits for a result of the pipe's waits for nothing now
            drop(child);
            shared.answered_none();
        }
        Err(e) => {
            crate::diagnostics::log(format!("engine daemon spawn failed: {e}"));
            // the frontend starts a new client on its next activation
            drop(child);
            shared.stop();
        }
    }
}

/// Open the pipe, starting the server when it does not exist, and read its
/// ready line.
fn connect(
    shared: &Shared,
    server: &AtomicU32,
    target: &PipeTarget,
) -> io::Result<BufReader<Pipe>> {
    let (reader, line) = shared_pipe::connect(&shared.alive, target)?;
    let pid = reader.get_ref().server_pid().unwrap_or(0);
    server.store(pid, Ordering::SeqCst);
    shared.ready.store(true, Ordering::SeqCst);
    crate::diagnostics::log(format!(
        "engine pipe connected: server pid={pid} {}",
        line.trim()
    ));
    Ok(reader)
}

/// Send one request line and read its response line.
fn exchange(reader: &mut BufReader<Pipe>, line: &str, id: u64) -> io::Result<String> {
    shared_pipe::exchange(reader, line, "engine", |text| {
        // id 0: the server could not read the request
        match serde_json::from_str::<serde_json::Value>(text) {
            Ok(v) if v["id"] == id || v["id"] == 0 => Some(text.to_string()),
            Ok(v) => {
                crate::diagnostics::log(format!("engine stale response id={}", v["id"]));
                None
            }
            Err(e) => {
                crate::diagnostics::log(format!(
                    "engine parse failed: {e}; {}",
                    crate::diagnostics::text_field("line", text)
                ));
                None
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn waiting_client(
        start: impl FnOnce(Notify) -> Box<dyn EngineClient>,
    ) -> (Box<dyn EngineClient>, mpsc::Receiver<u64>) {
        let (tx, rx) = mpsc::channel();
        let notify: Notify = Box::new(move |id| {
            let _ = tx.send(id);
        });
        (start(notify), rx)
    }

    fn convert(
        client: &dyn EngineClient,
        done: &mpsc::Receiver<u64>,
        id: u64,
        context: &str,
        reading: &str,
    ) -> (Vec<String>, Vec<f32>) {
        client.dispatch(id, context, reading);
        let got = done
            .recv_timeout(Duration::from_secs(60))
            .expect("a result");
        assert_eq!(got, id);
        let result = client.take_latest().expect("the result");
        assert_eq!(result.req_id, id);
        (result.candidates, result.scores)
    }

    #[test]
    fn the_files_kept_in_ram_go_to_the_server_and_not_into_its_name() {
        let dir = std::env::temp_dir().join(format!("setsuna-target-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (manifest, exe) = (dir.join("m.json"), dir.join("e.exe"));
        std::fs::write(&manifest, "{}").unwrap();
        std::fs::write(&exe, "x").unwrap();
        let cfg = crate::config::EngineCfg::default();
        let files = [PathBuf::from("a b.lexicon"), PathBuf::from("t.bin")];
        let with = target(&manifest, &exe, &cfg, Some(&files)).unwrap();
        let without = target(&manifest, &exe, &cfg, Some(&[])).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(with.name, without.name);
        let given: Vec<&OsString> = with
            .args
            .iter()
            .skip_while(|a| *a != "--resident")
            .take(4)
            .collect();
        assert_eq!(given, ["--resident", "a b.lexicon", "--resident", "t.bin"]);
        assert!(!without.args.iter().any(|a| a == "--resident"));
    }

    /// Two clients of one server convert as a child daemon does, their
    /// requests interleaved; a killed server is started again.
    #[test]
    #[ignore = "needs the engine and a model: SETSUNA_ENGINE_EXE, SETSUNA_MANIFEST"]
    fn two_clients_share_one_server() {
        let env = |k: &str| PathBuf::from(std::env::var_os(k).unwrap_or_else(|| panic!("{k}")));
        let (exe, manifest) = (env("SETSUNA_ENGINE_EXE"), env("SETSUNA_MANIFEST"));
        let cfg = crate::config::EngineCfg::default();
        let pipe = |n: Notify| -> Box<dyn EngineClient> {
            Box::new(
                PipeEngineClient::start(&manifest, &exe, n, &cfg, &[])
                    .map_err(|(e, _)| e)
                    .unwrap(),
            )
        };
        let a = PipeEngineClient::start(&manifest, &exe, Box::new(|_| {}), &cfg, &[])
            .map_err(|(e, _)| e)
            .unwrap();
        let b = PipeEngineClient::start(&manifest, &exe, Box::new(|_| {}), &cfg, &[])
            .map_err(|(e, _)| e)
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        while (a.server_pid().is_none() || b.server_pid().is_none()) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(50));
        }
        assert!(a.server_pid().is_some(), "a connected");
        assert_eq!(a.server_pid(), b.server_pid(), "one server");
        let first = a.server_pid().unwrap();
        drop((a, b));

        let (a, a_done) = waiting_client(pipe);
        let (b, b_done) = waiting_client(pipe);
        let (child, child_done) = waiting_client(|n| {
            Box::new(ChildDaemonClient::spawn(&manifest, &exe, n, &cfg).unwrap())
        });
        let requests = [
            ("", "きょうはいいてんき"),
            ("会議の", "しりょう"),
            ("今日は", "いいてんきですね。あしたは"),
            ("", "とうきょうとっきょきょかきょく"),
        ];
        let mut id = 0;
        for (context, reading) in requests {
            id += 1;
            let want = convert(child.as_ref(), &child_done, id, context, reading);
            for (client, done) in [(&a, &a_done), (&b, &b_done)] {
                id += 1;
                assert_eq!(convert(client.as_ref(), done, id, context, reading), want);
            }
        }
        // the server killed: the next request starts another one
        std::process::Command::new("taskkill")
            .args(["/F", "/PID", &first.to_string()])
            .output()
            .unwrap();
        id += 1;
        let (context, reading) = requests[0];
        let want = convert(child.as_ref(), &child_done, id, context, reading);
        id += 1;
        assert_eq!(convert(a.as_ref(), &a_done, id, context, reading), want);
    }
}
