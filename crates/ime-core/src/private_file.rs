//! The files of what the user typed or chose (the learning, the prediction
//! history, the hidden candidates, the user dictionary) are the user's
//! alone: on unix 0600 when made, whatever the umask would let others read
//! (0644 by default), and an older one made so is narrowed when written
//! again. On Windows they stay as the profile directory's ACL makes them
//! (the user, SYSTEM and Administrators).

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::worker::{Refused, Worker};

#[cfg(unix)]
fn narrow(file: &File) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mode = file.metadata()?.permissions().mode();
    if mode & 0o077 != 0 {
        file.set_permissions(std::fs::Permissions::from_mode(mode & 0o700))?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn narrow(_: &File) -> std::io::Result<()> {
    Ok(())
}

#[cfg(unix)]
fn options() -> OpenOptions {
    use std::os::unix::fs::OpenOptionsExt;
    let mut o = OpenOptions::new();
    o.mode(0o600);
    o
}

#[cfg(not(unix))]
fn options() -> OpenOptions {
    OpenOptions::new()
}

/// `path` made as a directory with its parents, those it makes the user's
/// alone (0700 on unix).
pub fn create_dir_all(path: &Path) -> std::io::Result<()> {
    let mut b = std::fs::DirBuilder::new();
    b.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        b.mode(0o700);
    }
    b.create(path)
}

/// `path` opened to append to, made if missing.
pub fn append(path: &Path) -> std::io::Result<File> {
    let file = options().create(true).append(true).open(path)?;
    narrow(&file)?;
    Ok(file)
}

/// The lock of `path` (`<name>.lock` beside it), which every process
/// appending to `path` or replacing it takes.
fn lock_file(path: &Path) -> std::io::Result<File> {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".lock");
    options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path.with_file_name(name))
}

/// `file` locked for this process alone.
#[cfg(not(target_os = "android"))]
fn try_lock(file: &File) -> Result<(), std::fs::TryLockError> {
    file.try_lock()
}

/// The same by flock itself: the standard library's locks are "unsupported"
/// on Android (`unlock` too: the lock goes as the file is closed), so that no
/// log there was ever compacted.
#[cfg(target_os = "android")]
fn try_lock(file: &File) -> Result<(), std::fs::TryLockError> {
    use std::os::fd::AsRawFd;
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
        return Ok(());
    }
    let e = std::io::Error::last_os_error();
    Err(if e.kind() == std::io::ErrorKind::WouldBlock {
        std::fs::TryLockError::WouldBlock
    } else {
        std::fs::TryLockError::Error(e)
    })
}

/// How long an append waits for the lock: it runs on the app's thread as a
/// commit is made, and a process that holds the lock and does not go on
/// (suspended, hung) must not hold the app up.
const APPEND_WAIT: std::time::Duration = std::time::Duration::from_millis(200);

/// `line` appended to `path` (made if missing) under its lock, so that no
/// compaction replaces the file between another's check and its move. The
/// lock not had within `APPEND_WAIT`, the line is appended without it: one
/// append-mode write keeps it whole, and only a compaction that moves its
/// file over it at that very moment would lose it.
pub fn append_locked(path: &Path, line: &[u8]) -> std::io::Result<()> {
    let lock = lock_file(path)?;
    let deadline = std::time::Instant::now() + APPEND_WAIT;
    let locked = loop {
        match try_lock(&lock) {
            Ok(()) => break true,
            Err(std::fs::TryLockError::WouldBlock) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(_) => break false,
        }
    };
    let written = append(path).and_then(|mut f| f.write_all(line));
    if locked {
        let _ = lock.unlock();
    }
    written
}

const SETTLE: Duration = Duration::from_millis(if cfg!(test) { 10_000 } else { 30 });
const SETTLE_ALL: Duration = Duration::from_secs(if cfg!(test) { 10 } else { 1 });

struct Append {
    path: PathBuf,
    line: Vec<u8>,
    written: Arc<Written>,
}

#[derive(Default)]
struct Written {
    lines: Mutex<u64>,
    more: Condvar,
}

impl Append {
    fn run(self) {
        let made = self.path.parent().map_or(Ok(()), create_dir_all);
        if let Err(e) = made.and_then(|()| append_locked(&self.path, &self.line)) {
            tracing::warn!("append failed: {e}");
        }
        *self.written.lines.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        self.written.more.notify_all();
        let _scanned_before_it_is_read_back = std::fs::File::open(&self.path);
    }
}

static WRITER: Worker<Append> = Worker::new(
    "setsuna-history",
    usize::MAX,
    Duration::from_secs(60),
    Append::run,
    || {},
);

#[derive(Default)]
pub struct Appender {
    sent: u64,
    waited: u64,
    written: Arc<Written>,
}

impl Appender {
    pub fn send(&mut self, path: &Path, line: Vec<u8>) {
        self.sent += 1;
        let append = Append {
            path: path.to_path_buf(),
            line,
            written: self.written.clone(),
        };
        if let Err(Refused::Full(append) | Refused::NoThread(append)) = WRITER.send(append) {
            append.run();
        }
    }

    pub fn settle(&mut self) -> bool {
        let sent = self.waited < self.sent;
        if sent {
            self.wait(SETTLE);
        }
        sent
    }

    pub fn settle_all(&mut self) {
        self.wait(SETTLE_ALL);
    }

    fn wait(&mut self, timeout: Duration) {
        self.waited = self.sent;
        let lines = self.written.lines.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self
            .written
            .more
            .wait_timeout_while(lines, timeout, |lines| *lines < self.sent);
    }
}

impl Drop for Appender {
    fn drop(&mut self) {
        self.settle_all();
    }
}

/// `f` run under `path`'s lock when no other process holds it (`None`
/// when one does): a compaction's check that nothing was appended and its
/// replacing the file are then one step to every appender.
pub fn try_locked<T>(
    path: &Path,
    f: impl FnOnce() -> std::io::Result<T>,
) -> std::io::Result<Option<T>> {
    let lock = lock_file(path)?;
    match try_lock(&lock) {
        Ok(()) => {}
        Err(std::fs::TryLockError::WouldBlock) => return Ok(None),
        Err(std::fs::TryLockError::Error(e)) => return Err(e),
    }
    let done = f();
    let _ = lock.unlock();
    done.map(Some)
}

const REPLACE_TRIES: u32 = 12;
const REPLACE_WAIT: Duration = Duration::from_millis(5);

pub(crate) fn replace(from: &Path, to: &Path) -> std::io::Result<()> {
    let in_use = |e: &std::io::Error| {
        cfg!(windows)
            && (e.kind() == std::io::ErrorKind::PermissionDenied
                || matches!(e.raw_os_error(), Some(32 | 33)))
    };
    for _ in 1..REPLACE_TRIES {
        match std::fs::rename(from, to) {
            Err(e) if in_use(&e) => std::thread::sleep(REPLACE_WAIT),
            done => return done,
        }
    }
    std::fs::rename(from, to)
}

/// `bytes` written to `path`, made or replaced at once: written whole to a
/// file of its own next to it, then moved over it, so that a reader (the
/// IME of another app reading the user dictionary as the settings page
/// saves it) never takes a half-written or empty file for it, and a crash
/// while writing loses nothing.
pub fn write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::{AtomicU32, Ordering};
    static WRITES: AtomicU32 = AtomicU32::new(0);
    let n = WRITES.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{}-{n}.tmp", std::process::id()));
    let tmp = path.with_file_name(name);
    let written = (|| {
        // a new file: not one put there to be written through
        let mut file = options().create_new(true).write(true).open(&tmp)?;
        narrow(&file)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        replace(&tmp, path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    #[test]
    fn a_file_another_program_has_open_for_a_moment_is_still_replaced() {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = std::env::temp_dir().join(format!("setsuna-replace-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.txt");
        std::fs::write(&path, "old").unwrap();
        let hold = |ms: u64| {
            let file = std::fs::OpenOptions::new()
                .read(true)
                .share_mode(1)
                .open(&path)
                .unwrap();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(ms));
                drop(file);
            })
        };
        let held = hold(15);
        super::write(&path, b"new").unwrap();
        held.join().unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new");
        let held = hold(1500);
        assert!(super::write(&path, b"newer").is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        held.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn one_holds_the_lock_and_the_next_gets_it_once_it_is_let_go() {
        let dir = std::env::temp_dir().join(format!("setsuna-lock-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.jsonl");
        let inner = super::try_locked(&path, || super::try_locked(&path, || Ok(1))).unwrap();
        assert_eq!(inner, Some(None), "held by the first");
        assert_eq!(super::try_locked(&path, || Ok(2)).unwrap(), Some(2));
        super::append_locked(&path, b"x\n").unwrap();
        assert_eq!(super::try_locked(&path, || Ok(3)).unwrap(), Some(3));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "x\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_line_sent_waits_for_the_lock_off_the_callers_thread() {
        let dir = std::env::temp_dir().join(format!("setsuna-appender-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.jsonl");
        let mut appender = super::Appender::default();
        let sending = super::try_locked(&path, || {
            let start = std::time::Instant::now();
            appender.send(&path, b"1\n".to_vec());
            appender.send(&path, b"2\n".to_vec());
            let took = start.elapsed();
            assert!(!path.exists(), "the lock is held");
            Ok(took)
        })
        .unwrap()
        .unwrap();
        assert!(sending < super::APPEND_WAIT / 2, "{sending:?}");
        appender.settle();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "1\n2\n");
        let deep = dir.join("made").join("b.jsonl");
        appender.send(&deep, b"3\n".to_vec());
        drop(appender);
        assert_eq!(std::fs::read_to_string(&deep).unwrap(), "3\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_files_are_the_users_alone() {
        let dir = std::env::temp_dir().join(format!("setsuna-private-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, w) = (dir.join("a.jsonl"), dir.join("w.txt"));
        super::append(&a).unwrap().write_all(b"x\n").unwrap();
        super::write(&w, b"y").unwrap();
        assert_eq!(std::fs::read_to_string(&w).unwrap(), "y");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for p in [&a, &w] {
                let mode = std::fs::metadata(p).unwrap().permissions().mode();
                assert_eq!(mode & 0o077, 0, "{p:?} {mode:o}");
            }
            // one made readable by others before is narrowed
            std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o644)).unwrap();
            super::append(&a).unwrap();
            let mode = std::fs::metadata(&a).unwrap().permissions().mode();
            assert_eq!(mode & 0o077, 0, "{mode:o}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    use std::io::Write;
}
