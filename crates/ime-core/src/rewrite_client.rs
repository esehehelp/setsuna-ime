//! Child `setsuna-rewrite daemon` process client: a model rewriting the
//! conversion into natural Japanese (`crates/rewrite`).
//!
//! As with the reranker, a writer thread sends one request at a time (a
//! newer request replaces one not sent yet) and a reader thread delivers
//! results, failures included, through the frontend's [`Notify`].

use std::io::BufReader;
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

use serde::{Deserialize, Serialize};

use crate::config::RewriterCfg;
use crate::daemon_io::{self, lock};
use crate::engine_client::Notify;

/// File name of the rewriter binary on this platform.
const REWRITE_EXE: &str = if cfg!(windows) {
    "setsuna-rewrite.exe"
} else {
    "setsuna-rewrite"
};

/// A finished rewrite: the text, or why there is none.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RewriteResult {
    pub req_id: u64,
    pub text: Option<String>,
    /// The failure's code (`usage_limit`, `not_signed_in`, ...).
    pub code: Option<String>,
    pub ms: f64,
}

/// Rewriting backend the `EngineBridge` sends conversions to.
pub trait RewriteClient {
    /// Queue a request; it replaces one not sent yet.
    fn dispatch(&self, req_id: u64, context: &str, reading: &str, text: &str);
    /// Drop the request not sent yet, if any.
    fn cancel(&self);
    /// Take the most recent finished rewrite, if any.
    fn take_latest(&self) -> Option<RewriteResult>;
    /// False once the backend has gone; see `EngineClient::is_alive`.
    fn is_alive(&self) -> bool {
        true
    }
}

#[derive(Serialize)]
struct Request<'a> {
    id: u64,
    context: &'a str,
    reading: &'a str,
    text: &'a str,
}

#[derive(Deserialize)]
struct Response {
    #[serde(default)]
    id: u64,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    ms: f64,
}

struct Pending {
    req_id: u64,
    context: String,
    reading: String,
    text: String,
}

#[derive(Default)]
struct State {
    pending: Option<Pending>,
    in_flight: bool,
}

struct Shared {
    state: Mutex<State>,
    cv: Condvar,
    latest: Mutex<Option<RewriteResult>>,
    alive: AtomicBool,
}

impl Shared {
    /// The client is gone, or its daemon is: the writer wakes and sees so
    /// (the flag set under the lock it checks it under, so that it does not
    /// miss the wakeup between its check and its wait, which hung the
    /// drop's join).
    fn stop(&self) {
        {
            let _st = lock(&self.state);
            self.alive.store(false, Ordering::SeqCst);
        }
        self.cv.notify_all();
    }
}

pub struct ChildRewriteClient {
    shared: Arc<Shared>,
    send_context: bool,
    child: Option<Child>,
    writer: Option<JoinHandle<()>>,
    reader: Option<JoinHandle<()>>,
}

/// The daemon's command line for `cfg`, its credentials in `credentials_dir`.
fn daemon_args(cfg: &RewriterCfg, credentials_dir: &Path) -> Vec<std::ffi::OsString> {
    let mut args: Vec<std::ffi::OsString> = vec![
        "daemon".into(),
        format!("--provider={}", cfg.provider.as_str()).into(),
        format!("--model={}", cfg.model).into(),
        "--credentials-dir".into(),
        credentials_dir.as_os_str().to_owned(),
    ];
    if let Some(u) = cfg.base_url.as_deref().filter(|u| !u.is_empty()) {
        args.push(format!("--base-url={u}").into());
    }
    if let Some(a) = cfg.api {
        args.push(format!("--api={}", a.as_str()).into());
    }
    if let Some(i) = cfg.instructions.as_deref().filter(|i| !i.trim().is_empty()) {
        args.push(format!("--instructions={i}").into());
    }
    if let Some(e) = cfg.reasoning_effort.as_deref().filter(|e| !e.is_empty()) {
        args.push(format!("--reasoning-effort={e}").into());
    }
    args
}

impl ChildRewriteClient {
    /// Spawn `setsuna-rewrite daemon` and start the I/O threads.
    pub fn spawn(
        cfg: &RewriterCfg,
        exe: &Path,
        credentials_dir: &Path,
        notify: Notify,
    ) -> std::io::Result<Self> {
        let args = daemon_args(cfg, credentials_dir);
        crate::diagnostics::log(format!(
            "spawn rewrite={} provider={} model={}",
            exe.display(),
            cfg.provider.as_str(),
            cfg.model
        ));
        let daemon_io::SpawnedChild {
            mut child,
            stdin,
            stdout,
        } = daemon_io::spawn_child(exe, &args, "rewrite-stderr.log", "rewrite")?;
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            cv: Condvar::new(),
            latest: Mutex::new(None),
            alive: AtomicBool::new(true),
        });
        let writer = {
            let shared = shared.clone();
            let on_exit = shared.clone();
            daemon_io::spawn_guarded(
                "setsuna-rewrite-writer",
                "rewrite writer",
                move || writer_loop(shared, stdin),
                move || on_exit.stop(),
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
                "setsuna-rewrite-reader",
                "rewrite reader",
                move || reader_loop(&shared, stdout, &notify),
                move || {
                    on_exit.stop();
                    crate::diagnostics::log("rewrite reader exit");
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
            send_context: cfg.send_context,
            child: Some(child),
            writer: Some(writer),
            reader: Some(reader),
        })
    }
}

impl RewriteClient for ChildRewriteClient {
    fn dispatch(&self, req_id: u64, context: &str, reading: &str, text: &str) {
        if text.is_empty() {
            return;
        }
        crate::diagnostics::log(format!("rewrite dispatch req_id={req_id}"));
        lock(&self.shared.state).pending = Some(Pending {
            req_id,
            context: if self.send_context {
                context.to_string()
            } else {
                String::new()
            },
            reading: reading.to_string(),
            text: text.to_string(),
        });
        self.shared.cv.notify_all();
    }

    fn cancel(&self) {
        if lock(&self.shared.state).pending.take().is_some() {
            self.shared.cv.notify_all();
        }
    }

    fn take_latest(&self) -> Option<RewriteResult> {
        lock(&self.shared.latest).take()
    }

    fn is_alive(&self) -> bool {
        self.shared.alive.load(Ordering::SeqCst)
    }
}

impl Drop for ChildRewriteClient {
    fn drop(&mut self) {
        self.shared.stop();
        daemon_io::stop_stdio_child(&mut self.writer, &mut self.child, &mut self.reader);
    }
}

fn writer_loop(shared: Arc<Shared>, mut stdin: ChildStdin) {
    loop {
        let pending = {
            let mut st = lock(&shared.state);
            // wait for a request, and for the one before it to be answered
            while shared.alive.load(Ordering::SeqCst) && (st.pending.is_none() || st.in_flight) {
                st = shared.cv.wait(st).unwrap_or_else(PoisonError::into_inner);
            }
            if !shared.alive.load(Ordering::SeqCst) {
                return;
            }
            let Some(pending) = st.pending.take() else {
                continue;
            };
            st.in_flight = true;
            pending
        };
        let line = serde_json::to_string(&Request {
            id: pending.req_id,
            context: &pending.context,
            reading: &pending.reading,
            text: &pending.text,
        });
        let Ok(line) = line else {
            lock(&shared.state).in_flight = false;
            continue;
        };
        if !daemon_io::write_json_line(&mut stdin, &line) {
            crate::diagnostics::log("rewrite writer failed: stdin closed");
            shared.stop();
            return;
        }
    }
}

fn reader_loop(shared: &Shared, stdout: ChildStdout, notify: &Notify) {
    let mut reader = BufReader::new(stdout);
    // a line that answers nothing: the request in flight is out of it, so
    // that the next one goes
    let release = || {
        lock(&shared.state).in_flight = false;
        shared.cv.notify_all();
    };
    daemon_io::read_json_stream(
        &mut reader,
        "rewrite",
        |_| {},
        release,
        |trimmed| {
            let resp: Response = match serde_json::from_str(trimmed) {
                Ok(r) => r,
                Err(e) => {
                    crate::diagnostics::log(format!("rewrite parse failed: {e}"));
                    release();
                    return;
                }
            };
            release();
            // the text is the user's: only the outcome goes to the log
            crate::diagnostics::log(response_line(&resp, crate::diagnostics::log_typed_text()));
            let code = match (&resp.text, resp.code) {
                (Some(_), _) => None,
                (None, c) => Some(c.unwrap_or_else(|| "error".into())),
            };
            *lock(&shared.latest) = Some(RewriteResult {
                req_id: resp.id,
                text: resp.text,
                code,
                ms: resp.ms,
            });
            if shared.alive.load(Ordering::SeqCst) {
                notify(resp.id);
            }
        },
    );
}

fn response_line(resp: &Response, typed: bool) -> String {
    let error = match &resp.error {
        None => "error=none".to_string(),
        Some(e) if typed => format!("error={e:?}"),
        Some(e) => format!("error_len={}", e.chars().count()),
    };
    format!(
        "rewrite response id={} ms={:.0} code={:?} {error}",
        resp.id, resp.ms, resp.code
    )
}

/// Spawn the rewriter `cfg` describes, or `None` when it is off, the binary
/// is missing or it fails to start.
pub fn spawn_with_config(
    cfg: &crate::config::Config,
    notify: Notify,
) -> Option<ChildRewriteClient> {
    let c = &cfg.rewriter;
    if !c.enabled {
        return None;
    }
    // what is typed in an elevated app goes to no server the user's
    // config.toml names, with no credentials from the user's profile
    if crate::config::process_is_elevated() {
        crate::diagnostics::log("rewrite disabled: elevated");
        return None;
    }
    let Some(dir) = crate::config::config_dir() else {
        crate::diagnostics::log("rewrite disabled: no config directory");
        return None;
    };
    let Some(exe) = c.exe.clone().filter(|p| p.is_file()) else {
        crate::diagnostics::log(format!("rewrite disabled: {REWRITE_EXE} not found"));
        return None;
    };
    match ChildRewriteClient::spawn(c, &exe, &dir, notify) {
        Ok(client) => Some(client),
        Err(e) => {
            crate::diagnostics::log(format!("rewrite spawn failed: {e}"));
            None
        }
    }
}

/// What the IME shows for a failed rewrite's `code`.
pub fn failure_message(code: &str) -> &'static str {
    match code {
        "not_signed_in" | "signed_out" => "書き直し: 設定から ChatGPT にサインインしてください",
        "no_plan_usage" => "書き直し: ChatGPT プランの利用が許可されていません",
        "no_api_key" => "書き直し: API キーが設定されていません",
        "no_model" => "書き直し: 設定でモデルを選択してください",
        "usage_limit" => "書き直し: 利用上限に達しました（ChatGPT 設定 > 使用量）",
        "not_eligible" => "書き直し: このアカウントは対象プランではありません",
        "unavailable" => "書き直し: サービスが一時的に利用できません",
        "unsupported" | "not_found" => "書き直し: 指定されたモデルは利用できません",
        "auth" | "forbidden" => "書き直し: 認証に失敗しました",
        "network" => "書き直し: サーバーに接続できませんでした",
        "incomplete" => "書き直し: 応答が途中で中断されました",
        _ => "書き直しに失敗しました",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{RewriteApi, RewriteProvider};

    #[test]
    fn daemon_args_pass_only_what_is_set() {
        let args = |cfg: &RewriterCfg| -> Vec<String> {
            daemon_args(cfg, Path::new("C:/cfg"))
                .into_iter()
                .map(|a| a.to_string_lossy().into_owned())
                .collect()
        };
        let mut cfg = RewriterCfg {
            model: "gpt-x".into(),
            ..RewriterCfg::default()
        };
        assert_eq!(
            args(&cfg),
            [
                "daemon",
                "--provider=chatgpt",
                "--model=gpt-x",
                "--credentials-dir",
                "C:/cfg"
            ]
        );
        cfg.provider = RewriteProvider::Compatible;
        cfg.base_url = Some("http://127.0.0.1:8080/v1".into());
        cfg.api = Some(RewriteApi::Responses);
        cfg.instructions = Some("  ".into());
        cfg.reasoning_effort = Some("low".into());
        let a = args(&cfg);
        assert!(a.contains(&"--base-url=http://127.0.0.1:8080/v1".to_string()));
        assert!(a.contains(&"--api=responses".to_string()));
        assert!(a.contains(&"--reasoning-effort=low".to_string()));
        assert!(!a.iter().any(|x| x.starts_with("--instructions")));
    }

    #[test]
    fn instructions_go_to_the_daemon_as_given() {
        let cfg = RewriterCfg {
            model: "m".into(),
            instructions: Some("丁寧に".into()),
            base_url: Some(String::new()),
            reasoning_effort: Some(String::new()),
            ..RewriterCfg::default()
        };
        let args: Vec<String> = daemon_args(&cfg, Path::new("d"))
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args.last().map(String::as_str),
            Some("--instructions=丁寧に")
        );
        assert!(!args
            .iter()
            .any(|a| a.starts_with("--base-url") || a.starts_with("--reasoning-effort")));
    }

    #[test]
    fn every_failure_code_has_a_message_and_others_a_general_one() {
        let general = failure_message("anything else");
        assert_eq!(general, "書き直しに失敗しました");
        let codes = [
            "not_signed_in",
            "signed_out",
            "no_plan_usage",
            "no_api_key",
            "no_model",
            "usage_limit",
            "not_eligible",
            "unavailable",
            "unsupported",
            "not_found",
            "auth",
            "forbidden",
            "network",
            "incomplete",
        ];
        for code in codes {
            let m = failure_message(code);
            assert!(m.starts_with("書き直し: "), "{code}: {m}");
            assert_ne!(m, general);
        }
        assert_eq!(
            failure_message("signed_out"),
            failure_message("not_signed_in")
        );
        assert_eq!(failure_message("forbidden"), failure_message("auth"));
        assert_eq!(failure_message("not_found"), failure_message("unsupported"));
        assert_eq!(failure_message(""), general);
    }

    #[test]
    fn no_rewriter_starts_when_it_is_off_or_its_binary_is_missing() {
        let notify = || -> Notify { Box::new(|_| {}) };
        let dir = std::env::temp_dir().join(format!(
            "setsuna-rewrite-client-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = crate::config::Config::default();
        cfg.rewriter.enabled = false;
        cfg.rewriter.exe = Some(std::env::current_exe().unwrap());
        assert!(spawn_with_config(&cfg, notify()).is_none());
        cfg.rewriter.enabled = true;
        cfg.rewriter.exe = Some(dir.join("missing").join(REWRITE_EXE));
        assert!(spawn_with_config(&cfg, notify()).is_none());
        cfg.rewriter.exe = None;
        assert!(spawn_with_config(&cfg, notify()).is_none());
        cfg.rewriter.exe = Some(dir.clone());
        assert!(spawn_with_config(&cfg, notify()).is_none());
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn a_response_logs_its_error_text_only_when_what_is_typed_is_logged() {
        let resp: Response = serde_json::from_str(
            r#"{"id":4,"code":"http","error":"refused: 今日の会議","ms":12.4}"#,
        )
        .unwrap();
        let line = response_line(&resp, false);
        assert_eq!(
            line,
            "rewrite response id=4 ms=12 code=Some(\"http\") error_len=14"
        );
        assert!(!line.contains("会議"));
        assert!(response_line(&resp, true).ends_with("error=\"refused: 今日の会議\""));
        let ok: Response = serde_json::from_str(r#"{"id":5,"text":"今日","ms":3}"#).unwrap();
        assert_eq!(
            response_line(&ok, false),
            "rewrite response id=5 ms=3 code=None error=none"
        );
    }
}
