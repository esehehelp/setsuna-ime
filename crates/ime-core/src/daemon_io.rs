//! Shared transport, process, thread and framing helpers for the helper
//! daemon clients (engine, rewriter).

#[cfg(windows)]
pub(crate) mod pipe;

use std::ffi::OsString;
use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// The longest line read from a daemon: a longer one (a daemon gone wrong)
/// is skipped, not held whole in memory.
pub(crate) const MAX_LINE: usize = 16 << 20;

/// How long a client's drop waits for its writer before killing the child
/// (or leaving a blocked writer behind).
pub(crate) const WRITER_GRACE: Duration = Duration::from_millis(500);

/// A line read from a daemon.
#[derive(Debug, PartialEq)]
pub(crate) enum Line {
    /// The daemon's output ended.
    Eof,
    /// A line, in the buffer given.
    Read,
    /// A line over [`MAX_LINE`] bytes, skipped to its end.
    TooLong,
}

/// Read a line into `line` (cleared first), at most `MAX_LINE` bytes of it.
pub(crate) fn read_line(reader: &mut impl BufRead, line: &mut String) -> io::Result<Line> {
    read_line_max(reader, line, MAX_LINE)
}

fn read_line_max(reader: &mut impl BufRead, line: &mut String, max: usize) -> io::Result<Line> {
    line.clear();
    let mut buf = Vec::new();
    let n = reader
        .by_ref()
        .take(max as u64 + 1)
        .read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(Line::Eof);
    }
    if buf.len() <= max || buf.last() == Some(&b'\n') {
        *line =
            String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        return Ok(Line::Read);
    }
    // the rest of the line, a chunk at a time
    loop {
        buf.clear();
        let n = reader.by_ref().take(64 << 10).read_until(b'\n', &mut buf)?;
        if n == 0 || buf.last() == Some(&b'\n') {
            return Ok(Line::TooLong);
        }
    }
}

/// Whether `line` is a daemon's ready line (`{"ready":true,...}`): anything
/// else it prints first (a library's banner) is not.
pub(crate) fn is_ready(line: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(line.trim())
        .is_ok_and(|v| v.get("ready") == Some(&serde_json::Value::Bool(true)))
}

/// Lock `m`, whatever a thread that panicked holding it left: the state is
/// plain data a panic leaves whole, and the frontend's thread must not
/// panic over another's.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A spawned helper daemon with its piped stdin/stdout extracted.
pub(crate) struct SpawnedChild {
    pub child: Child,
    pub stdin: ChildStdin,
    pub stdout: ChildStdout,
}

/// Spawn a helper daemon with scrubbed environment, piped stdio, appended
/// stderr log, and hidden console window on Windows. Kills and reaps the child
/// if its pipes cannot be acquired.
pub(crate) fn spawn_child(
    exe: &Path,
    args: &[OsString],
    stderr_log: &str,
    label: &str,
) -> io::Result<SpawnedChild> {
    let mut cmd = Command::new(exe);
    crate::config::scrub_env(&mut cmd);
    cmd.args(args);
    let stderr = crate::diagnostics::log_path(stderr_log)
        .and_then(|path| crate::diagnostics::open_log(&path))
        .map(Stdio::from)
        .unwrap_or_else(Stdio::null);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(stderr);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW: keep the daemon console off-screen.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = cmd.spawn()?;
    crate::diagnostics::log(format!("{label} child pid={}", child.id()));
    #[cfg(windows)]
    match setsuna_pipe::win::place_on_largest_l3(child.id()) {
        Ok(Some(mask)) => crate::diagnostics::log(format!(
            "{label} child kept to the processors {mask:#x} (the largest L3)"
        )),
        Ok(None) => {}
        Err(e) => crate::diagnostics::log(format!("{label} child: its processors not set: {e}")),
    }
    let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
        kill_and_wait(&mut child);
        return Err(io::Error::other("child stdio not piped"));
    };
    Ok(SpawnedChild {
        child,
        stdin,
        stdout,
    })
}

/// Kill `child` and wait for it to exit, ignoring already-exited errors.
pub(crate) fn kill_and_wait(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// Spawn a named worker thread wrapped in `catch_unwind` so panics are logged
/// and `on_exit` always runs to unblock waiters.
pub(crate) fn spawn_guarded(
    thread_name: &str,
    label: &'static str,
    body: impl FnOnce() + Send + 'static,
    on_exit: impl FnOnce() + Send + 'static,
) -> io::Result<JoinHandle<()>> {
    thread::Builder::new()
        .name(thread_name.into())
        .spawn(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
            if res.is_err() {
                crate::diagnostics::log(format!("{label} panic"));
            }
            on_exit();
        })
}

/// Wait up to `grace` for `handle` to finish, returning whether it finished.
pub(crate) fn wait_for_thread(handle: &JoinHandle<()>, grace: Duration) -> bool {
    let deadline = Instant::now() + grace;
    while !handle.is_finished() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(2));
    }
    handle.is_finished()
}

/// Gracefully stop a stdio child daemon after signalling its `alive` flag off:
/// wait up to [`WRITER_GRACE`] for the writer to drop stdin, then kill/wait the
/// child and join both I/O threads.
pub(crate) fn stop_stdio_child(
    writer: &mut Option<JoinHandle<()>>,
    child: &mut Option<Child>,
    reader: &mut Option<JoinHandle<()>>,
) {
    if let Some(w) = writer.as_ref() {
        wait_for_thread(w, WRITER_GRACE);
    }
    if let Some(mut c) = child.take() {
        kill_and_wait(&mut c);
    }
    if let Some(w) = writer.take() {
        let _ = w.join();
    }
    if let Some(r) = reader.take() {
        let _ = r.join();
    }
}

/// Write one JSONL request line and flush `stdin`.
pub(crate) fn write_json_line(stdin: &mut ChildStdin, line: &str) -> bool {
    writeln!(stdin, "{line}").is_ok() && stdin.flush().is_ok()
}

/// Read a JSONL daemon stdout stream: wait for the ready line (`is_ready`),
/// then feed each non-empty response line to `on_line`, notifying `on_too_long`
/// when an over-length post-ready line is skipped.
pub(crate) fn read_json_stream<R: BufRead>(
    reader: &mut R,
    label: &str,
    mut on_ready: impl FnMut(&str),
    mut on_too_long: impl FnMut(),
    mut on_line: impl FnMut(&str),
) {
    let mut line = String::new();
    let mut ready = false;
    loop {
        match read_line(reader, &mut line) {
            Ok(Line::Eof) => {
                crate::diagnostics::log(format!(
                    "{label} {}",
                    if ready { "EOF" } else { "handshake EOF" }
                ));
                return;
            }
            Err(e) => {
                crate::diagnostics::log(format!(
                    "{label} {} failed: {e}",
                    if ready { "read" } else { "handshake" }
                ));
                return;
            }
            Ok(Line::TooLong) => {
                crate::diagnostics::log(format!("{label} line too long, skipped"));
                if ready {
                    on_too_long();
                }
                continue;
            }
            Ok(Line::Read) => {}
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !ready {
            if is_ready(trimmed) {
                ready = true;
                // ready before the log line: a waiter must not wait on the log
                on_ready(trimmed);
                crate::diagnostics::log(format!("{label} ready: {trimmed}"));
            } else {
                crate::diagnostics::log(format!("{label} skipped a line before the ready line"));
            }
            continue;
        }
        on_line(trimmed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_too_long_is_skipped_and_the_next_one_read() {
        let text = format!("{}\nnext\n{}", "x".repeat(100), "y".repeat(10));
        let mut r = io::BufReader::new(text.as_bytes());
        let mut line = String::new();
        assert_eq!(read_line_max(&mut r, &mut line, 50).unwrap(), Line::TooLong);
        assert_eq!(read_line_max(&mut r, &mut line, 50).unwrap(), Line::Read);
        assert_eq!(line, "next\n");
        assert_eq!(read_line_max(&mut r, &mut line, 50).unwrap(), Line::Read);
        assert_eq!(line, "y".repeat(10));
        assert_eq!(read_line_max(&mut r, &mut line, 50).unwrap(), Line::Eof);
        // a line of exactly the limit, its newline past it
        let text = format!("{}\n", "z".repeat(50));
        let mut r = io::BufReader::new(text.as_bytes());
        assert_eq!(read_line_max(&mut r, &mut line, 50).unwrap(), Line::Read);
    }

    #[test]
    fn a_line_of_bad_utf8_is_an_error_and_the_reader_goes_on() {
        let mut r = io::BufReader::new(&b"ok\n\xff\xfe\nnext\n"[..]);
        let mut line = String::new();
        assert_eq!(read_line(&mut r, &mut line).unwrap(), Line::Read);
        assert_eq!(line, "ok\n");
        let err = read_line(&mut r, &mut line).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(line, "");
        assert_eq!(read_line(&mut r, &mut line).unwrap(), Line::Read);
        assert_eq!(line, "next\n");
    }

    #[test]
    fn a_line_too_long_without_its_end_is_skipped_to_the_end_of_the_input() {
        let text = "x".repeat(200_000);
        let mut r = io::BufReader::new(text.as_bytes());
        let mut line = String::new();
        assert_eq!(read_line_max(&mut r, &mut line, 10).unwrap(), Line::TooLong);
        assert_eq!(read_line_max(&mut r, &mut line, 10).unwrap(), Line::Eof);
        let text = format!("{}\nafter\n", "x".repeat(200_000));
        let mut r = io::BufReader::new(text.as_bytes());
        assert_eq!(read_line_max(&mut r, &mut line, 10).unwrap(), Line::TooLong);
        assert_eq!(read_line_max(&mut r, &mut line, 10).unwrap(), Line::Read);
        assert_eq!(line, "after\n");
    }

    #[test]
    fn json_stream_tells_of_a_line_too_long_only_once_ready() {
        let long = "x".repeat(MAX_LINE + 1);
        let input = format!("{long}\n{{\"ready\":true}}\n{long}\n{{\"id\":3}}\n");
        let mut reader = io::BufReader::new(input.as_bytes());
        let (mut ready, mut too_long) = (0, 0);
        let mut lines = Vec::new();
        read_json_stream(
            &mut reader,
            "test",
            |_| ready += 1,
            || too_long += 1,
            |l| lines.push(l.to_string()),
        );
        assert_eq!((ready, too_long), (1, 1));
        assert_eq!(lines, ["{\"id\":3}"]);
    }

    #[test]
    fn json_stream_without_a_ready_line_delivers_nothing() {
        let input = "{\"id\":1}\n{\"ready\":\"yes\"}\n";
        let mut reader = io::BufReader::new(input.as_bytes());
        let called = std::cell::Cell::new(false);
        read_json_stream(
            &mut reader,
            "test",
            |_| called.set(true),
            || called.set(true),
            |_| called.set(true),
        );
        assert!(!called.get());
    }

    #[test]
    fn json_stream_stops_at_a_read_error() {
        let input = &b"{\"ready\":true}\n{\"id\":1}\n\xff\n{\"id\":2}\n"[..];
        let mut reader = io::BufReader::new(input);
        let mut lines = Vec::new();
        read_json_stream(
            &mut reader,
            "test",
            |_| {},
            || {},
            |l| lines.push(l.to_string()),
        );
        assert_eq!(lines, ["{\"id\":1}"]);
    }

    #[test]
    fn a_lock_a_panicking_thread_left_is_taken_all_the_same() {
        let m = std::sync::Arc::new(Mutex::new(vec![1]));
        let held = m.clone();
        let _ = thread::spawn(move || {
            let mut g = held.lock().unwrap();
            g.push(2);
            panic!("poisoning the lock");
        })
        .join();
        assert!(m.is_poisoned());
        lock(&m).push(3);
        assert_eq!(*lock(&m), [1, 2, 3]);
    }

    #[test]
    fn a_guarded_thread_runs_its_exit_whether_or_not_it_panics() {
        for panics in [false, true] {
            let (tx, rx) = std::sync::mpsc::channel();
            let name = std::sync::Arc::new(Mutex::new(None));
            let seen = name.clone();
            let h = spawn_guarded(
                "setsuna-guarded-test",
                "test",
                move || {
                    *seen.lock().unwrap() = thread::current().name().map(str::to_string);
                    if panics {
                        panic!("a worker's panic");
                    }
                },
                move || tx.send(()).unwrap(),
            )
            .unwrap();
            rx.recv_timeout(Duration::from_secs(10)).unwrap();
            assert!(h.join().is_ok());
            assert_eq!(
                name.lock().unwrap().as_deref(),
                Some("setsuna-guarded-test")
            );
        }
    }

    #[test]
    fn waiting_for_a_thread_gives_up_after_the_grace() {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let h = thread::spawn(move || {
            let _ = rx.recv();
        });
        assert!(!wait_for_thread(&h, Duration::from_millis(20)));
        drop(tx);
        assert!(wait_for_thread(&h, Duration::from_secs(10)));
        h.join().unwrap();
    }

    #[cfg(windows)]
    fn shell() -> Command {
        let mut cmd = Command::new("findstr.exe");
        cmd.arg("^");
        cmd
    }

    #[cfg(unix)]
    fn shell() -> Command {
        Command::new("cat")
    }

    #[test]
    fn a_stdio_child_answers_the_lines_written_and_stops_with_its_threads() {
        let mut child = shell()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let reader = thread::spawn(move || {
            let mut r = io::BufReader::new(stdout);
            read_json_stream(
                &mut r,
                "test",
                |_| {},
                || {},
                |l| tx.send(l.to_string()).unwrap(),
            );
        });
        let writer = thread::spawn(move || {
            assert!(write_json_line(&mut stdin, "banner"));
            assert!(write_json_line(&mut stdin, "{\"ready\":true}"));
            assert!(write_json_line(&mut stdin, "{\"id\":7}"));
        });
        let got = rx.recv_timeout(Duration::from_secs(20)).unwrap();
        assert_eq!(got, "{\"id\":7}");
        let (mut w, mut c, mut r) = (Some(writer), Some(child), Some(reader));
        stop_stdio_child(&mut w, &mut c, &mut r);
        assert!(w.is_none() && c.is_none() && r.is_none());
        stop_stdio_child(&mut w, &mut c, &mut r);
    }

    #[test]
    fn a_line_written_to_a_child_gone_is_not_written() {
        let mut child = shell()
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        kill_and_wait(&mut child);
        kill_and_wait(&mut child);
        let mut written = true;
        for _ in 0..64 {
            written = write_json_line(&mut stdin, &"x".repeat(4096));
            if !written {
                break;
            }
        }
        assert!(!written);
    }

    #[test]
    fn only_a_ready_line_is_one() {
        assert!(is_ready("{\"ready\":true,\"version\":\"1\"}\n"));
        assert!(!is_ready("OpenMP: 16 threads\n"));
        assert!(!is_ready("{\"ready\":false}"));
        assert!(!is_ready("{\"id\":1}"));
    }

    #[test]
    fn json_stream_skips_banner_until_ready_then_delivers_lines() {
        let input = "OpenMP banner\n\n{\"ready\":true,\"v\":1}\n{\"id\":1}\n{\"id\":2}\n";
        let mut reader = io::BufReader::new(input.as_bytes());
        let mut ready_line = String::new();
        let mut lines = Vec::new();
        read_json_stream(
            &mut reader,
            "test",
            |r| ready_line = r.to_string(),
            || {},
            |l| lines.push(l.to_string()),
        );
        assert_eq!(ready_line, "{\"ready\":true,\"v\":1}");
        assert_eq!(lines, ["{\"id\":1}", "{\"id\":2}"]);
    }
}
