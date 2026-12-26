use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use crate::worker::{Refused, Worker};

const WAIT: Duration = Duration::from_millis(if cfg!(test) { 10_000 } else { 20 });
pub(crate) const FIRST_WAIT: Duration =
    Duration::from_millis(if cfg!(test) { 10_000 } else { 300 });
const CHECK_EVERY: Duration = Duration::from_millis(if cfg!(test) { 0 } else { 100 });
const HEAD: usize = 256;

pub(crate) fn is_read<T>(ahead: Option<&std::thread::JoinHandle<T>>, waited: &mut bool) -> bool {
    let Some(ahead) = ahead else {
        return true;
    };
    let until = Instant::now() + if *waited { WAIT } else { FIRST_WAIT };
    while !ahead.is_finished() {
        if Instant::now() >= until {
            *waited = true;
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

type Job = Box<dyn FnOnce() + Send>;

fn run(job: Job) {
    job();
}

static READER: Worker<Job> = Worker::new(
    "setsuna-files",
    usize::MAX,
    Duration::from_secs(60),
    run,
    || {},
);

static LATE: AtomicUsize = AtomicUsize::new(0);

const ASKED: u8 = 0;
const WAITED: u8 = 1;
const DONE: u8 = 2;

pub struct Later<T> {
    asked: Option<Receiver<T>>,
    checked: Option<Instant>,
}

impl<T: Send + 'static> Later<T> {
    pub const fn new() -> Self {
        Self {
            asked: None,
            checked: None,
        }
    }

    pub fn soon(&mut self) {
        self.checked = None;
    }

    pub fn is_out(&self) -> bool {
        self.asked.is_some()
    }

    pub fn is_fresh(&self) -> bool {
        self.checked.is_some_and(|at| at.elapsed() < CHECK_EVERY)
    }

    pub fn arrived(&mut self) -> Option<T> {
        match self.asked.as_ref()?.try_recv() {
            Ok(answer) => {
                self.asked = None;
                Some(answer)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                self.asked = None;
                None
            }
        }
    }

    pub fn ask(&mut self, first: bool, read: impl FnOnce() -> T + Send + 'static) -> Option<T> {
        let (sender, answers) = mpsc::channel();
        let state = Arc::new(AtomicU8::new(ASKED));
        let done = state.clone();
        let job: Job = Box::new(move || {
            let answer = read();
            if done.swap(DONE, Ordering::AcqRel) == WAITED {
                LATE.fetch_sub(1, Ordering::AcqRel);
            }
            let _ = sender.send(answer);
        });
        self.checked = Some(Instant::now());
        if let Err(Refused::Full(job) | Refused::NoThread(job)) = READER.send(job) {
            job();
        }
        let wait = match first {
            _ if LATE.load(Ordering::Acquire) > 0 && !cfg!(test) => Duration::ZERO,
            true => FIRST_WAIT,
            false => WAIT,
        };
        match answers.recv_timeout(wait) {
            Ok(answer) => Some(answer),
            Err(RecvTimeoutError::Disconnected) => None,
            Err(RecvTimeoutError::Timeout) => {
                LATE.fetch_add(1, Ordering::AcqRel);
                if state
                    .compare_exchange(ASKED, WAITED, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    LATE.fetch_sub(1, Ordering::AcqRel);
                }
                self.asked = Some(answers);
                None
            }
        }
    }

    pub fn drop_asked(&mut self) {
        self.asked = None;
    }

    pub fn answer(&mut self, read: impl FnOnce() -> T + Send + 'static) -> Option<T> {
        if self.is_out() {
            self.arrived()
        } else {
            self.ask(false, read)
        }
    }
}

impl<T: Send + 'static> Default for Later<T> {
    fn default() -> Self {
        Self::new()
    }
}

enum Seen {
    Same,
    Gone,
    More {
        anew: bool,
        stamp: Option<SystemTime>,
        bytes: Vec<u8>,
    },
}

fn look(path: &Path, offset: u64, stamp: Option<SystemTime>, head: &[u8]) -> Seen {
    let Ok(m) = std::fs::metadata(path) else {
        return Seen::Gone;
    };
    let (len, now) = (m.len(), m.modified().ok());
    if len == offset && now == stamp {
        return Seen::Same;
    }
    let mut anew = len < offset;
    let lost = |anew: bool| if anew { Seen::Gone } else { Seen::Same };
    let Ok(mut file) = File::open(path) else {
        return lost(anew);
    };
    if !anew && offset > 0 {
        let mut start = vec![0; head.len()];
        anew = file.read_exact(&mut start).is_err() || start != head;
    }
    let mut bytes = Vec::new();
    let from = if anew { 0 } else { offset };
    let read = file
        .seek(SeekFrom::Start(from))
        .and_then(|_| file.read_to_end(&mut bytes));
    match read {
        Ok(_) => Seen::More {
            anew,
            stamp: now,
            bytes,
        },
        Err(_) => lost(anew),
    }
}

#[derive(Default)]
pub(crate) struct News {
    pub(crate) anew: bool,
    lines: Vec<u8>,
}

impl News {
    pub(crate) fn lines(&self) -> impl Iterator<Item = &[u8]> {
        self.lines.split(|&b| b == b'\n').filter(|l| !l.is_empty())
    }

    fn then(self, later: Self) -> Self {
        if later.anew {
            return later;
        }
        let mut lines = self.lines;
        lines.extend(later.lines);
        Self {
            anew: self.anew,
            lines,
        }
    }
}

pub(crate) struct Tail {
    path: PathBuf,
    offset: u64,
    stamp: Option<SystemTime>,
    head: Vec<u8>,
    known: bool,
    reading: Later<Seen>,
}

impl Tail {
    pub(crate) fn of(path: PathBuf) -> Self {
        Self {
            path,
            offset: 0,
            stamp: None,
            head: Vec::new(),
            known: false,
            reading: Later::new(),
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }

    pub(crate) fn known(&self) -> bool {
        self.known
    }

    pub(crate) fn soon(&mut self) {
        self.reading.soon();
    }

    pub(crate) fn restart(&mut self) {
        *self = Self::of(std::mem::take(&mut self.path));
    }

    pub(crate) fn news(&mut self) -> Option<News> {
        let mut news = None;
        if self.reading.is_out() {
            let seen = self.reading.arrived()?;
            news = self.take(seen);
        } else if self.reading.is_fresh() {
            return None;
        }
        let (path, offset, stamp, head) = (
            self.path.clone(),
            self.offset,
            self.stamp,
            self.head.clone(),
        );
        let seen = self
            .reading
            .ask(!self.known, move || look(&path, offset, stamp, &head));
        self.join(news, seen)
    }

    pub(crate) fn all_news(&mut self) -> Option<News> {
        self.reading.drop_asked();
        let seen = look(&self.path, self.offset, self.stamp, &self.head);
        self.join(None, Some(seen))
    }

    fn join(&mut self, before: Option<News>, seen: Option<Seen>) -> Option<News> {
        let after = seen.and_then(|seen| self.take(seen));
        match (before, after) {
            (Some(before), Some(after)) => Some(before.then(after)),
            (before, after) => before.or(after),
        }
    }

    fn take(&mut self, seen: Seen) -> Option<News> {
        self.known = true;
        let (anew, stamp, mut bytes) = match seen {
            Seen::Same => return None,
            Seen::Gone if self.offset == 0 => return None,
            Seen::Gone => (true, None, Vec::new()),
            Seen::More { anew, stamp, bytes } => (anew, stamp, bytes),
        };
        if anew {
            self.offset = 0;
            self.head.clear();
        }
        self.stamp = stamp;
        let end = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |n| n + 1);
        if end == 0 && !anew {
            return None;
        }
        bytes.truncate(end);
        if self.offset == 0 {
            self.head = bytes[..end.min(HEAD)].to_vec();
        }
        self.offset += end as u64;
        Some(News { anew, lines: bytes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(news: Option<News>) -> Option<(bool, String)> {
        news.map(|n| {
            let lines: Vec<_> = n.lines().map(String::from_utf8_lossy).collect();
            (n.anew, lines.join(","))
        })
    }

    #[test]
    fn a_tail_gives_whole_lines_once_and_starts_over_for_another_file() {
        let path = std::env::temp_dir().join(format!("setsuna-tail-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut tail = Tail::of(path.clone());
        assert_eq!(text(tail.news()), None);
        std::fs::write(&path, "a\nb\nhal").unwrap();
        assert_eq!(text(tail.news()), Some((false, "a,b".into())));
        assert_eq!(text(tail.news()), None);
        std::fs::write(&path, "a\nb\nhalf\n").unwrap();
        assert_eq!(text(tail.news()), Some((false, "half".into())));
        std::fs::write(&path, "x\ny\nhalf\nz\n").unwrap();
        assert_eq!(text(tail.news()), Some((true, "x,y,half,z".into())));
        std::fs::write(&path, "q\n").unwrap();
        assert_eq!(text(tail.all_news()), Some((true, "q".into())));
        std::fs::remove_file(&path).unwrap();
        assert_eq!(text(tail.news()), Some((true, String::new())));
        assert_eq!(text(tail.news()), None);
    }

    #[test]
    fn what_was_late_is_not_lost() {
        let path = std::env::temp_dir().join(format!("setsuna-late-{}", std::process::id()));
        std::fs::write(&path, "a\n").unwrap();
        let mut tail = Tail::of(path.clone());
        let (go, held) = mpsc::channel::<()>();
        let (sender, answers) = mpsc::channel();
        let from = path.clone();
        let reader = std::thread::spawn(move || {
            held.recv().unwrap();
            let _ = sender.send(look(&from, 0, None, &[]));
        });
        tail.reading.asked = Some(answers);
        assert_eq!(text(tail.news()), None);
        assert!(!tail.known());
        go.send(()).unwrap();
        reader.join().unwrap();
        std::fs::write(&path, "a\nb\n").unwrap();
        assert_eq!(text(tail.news()), Some((false, "a,b".into())));
        assert_eq!(tail.offset(), 4);
        let _ = std::fs::remove_file(&path);
    }
}
