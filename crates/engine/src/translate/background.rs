use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub type Outcome = Result<String, String>;
pub type Translate = dyn Fn(&str, &dyn Fn() -> bool) -> Option<Outcome> + Send + Sync;

const KEPT: usize = 8;

#[derive(Default)]
struct State {
    want: Option<String>,
    running: Option<String>,
    running_generation: u64,
    done: VecDeque<(String, Outcome)>,
    closed: bool,
}

struct Shared {
    state: Mutex<State>,
    cv: Condvar,
    generation: AtomicU64,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn coming(&self, st: &State, text: &str) -> bool {
        st.want.as_deref() == Some(text)
            || (st.want.is_none()
                && st.running.as_deref() == Some(text)
                && st.running_generation == self.generation.load(Ordering::SeqCst))
    }

    fn ask(&self, st: &mut State, text: &str) {
        let done = st.done.iter().any(|(t, r)| t == text && r.is_ok());
        if done || self.coming(st, text) {
            return;
        }
        st.want = Some(text.to_string());
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.cv.notify_all();
    }
}

pub struct Background {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Background {
    pub fn new(translate: Box<Translate>) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            cv: Condvar::new(),
            generation: AtomicU64::new(0),
        });
        let s = shared.clone();
        let thread = std::thread::Builder::new()
            .name("translate".to_string())
            .spawn(move || run(&s, &*translate))
            .ok();
        Self { shared, thread }
    }

    pub fn ahead(&self, text: &str) {
        let mut st = self.shared.lock();
        self.shared.ask(&mut st, text);
    }

    pub fn now(&self, text: &str, timeout: Duration) -> Outcome {
        if self.thread.is_none() {
            return Err("no translation thread".to_string());
        }
        let deadline = Instant::now() + timeout;
        let mut st = self.shared.lock();
        loop {
            if let Some(r) = take(&mut st.done, text) {
                return r;
            }
            if !self.shared.coming(&st, text) {
                self.shared.ask(&mut st, text);
            }
            let now = Instant::now();
            if now >= deadline {
                return Err("translation timed out".to_string());
            }
            st = self
                .shared
                .cv
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    pub fn cancel(&self) {
        let mut st = self.shared.lock();
        if st.want.take().is_some() || st.running.is_some() {
            self.shared.generation.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        self.shared.lock().closed = true;
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        self.shared.cv.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn take(done: &mut VecDeque<(String, Outcome)>, text: &str) -> Option<Outcome> {
    let i = done.iter().position(|(t, _)| t == text)?;
    if done[i].1.is_ok() {
        return Some(done[i].1.clone());
    }
    done.remove(i).map(|(_, r)| r)
}

fn run(shared: &Shared, translate: &Translate) {
    loop {
        let (text, generation) = {
            let mut st = shared.lock();
            loop {
                if st.closed {
                    return;
                }
                if let Some(t) = st.want.take() {
                    let generation = shared.generation.load(Ordering::SeqCst);
                    st.running = Some(t.clone());
                    st.running_generation = generation;
                    break (t, generation);
                }
                st = shared.cv.wait(st).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let stop = || shared.generation.load(Ordering::Relaxed) != generation;
        let outcome = catch_unwind(AssertUnwindSafe(|| translate(&text, &stop)))
            .unwrap_or_else(|_| Some(Err("translation panicked".to_string())));
        let mut st = shared.lock();
        st.running = None;
        if let Some(outcome) = outcome {
            st.done.retain(|(t, _)| t != &text);
            st.done.push_back((text, outcome));
            while st.done.len() > KEPT {
                st.done.pop_front();
            }
        }
        shared.cv.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn slow(calls: Arc<AtomicUsize>, steps: usize) -> Box<Translate> {
        Box::new(move |text: &str, stop: &dyn Fn() -> bool| {
            calls.fetch_add(1, Ordering::SeqCst);
            for _ in 0..steps {
                if stop() {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            if text == "bad" {
                return Some(Err("bad".to_string()));
            }
            Some(Ok(text.to_uppercase()))
        })
    }

    #[test]
    fn what_was_translated_ahead_is_given_at_once() {
        let calls = Arc::new(AtomicUsize::new(0));
        let b = Background::new(slow(calls.clone(), 5));
        b.ahead("abc");
        started(&calls, 1);
        assert_eq!(b.now("abc", Duration::from_secs(5)), Ok("ABC".to_string()));
        assert_eq!(b.now("abc", Duration::from_secs(5)), Ok("ABC".to_string()));
        b.ahead("abc");
        assert_eq!(b.now("abc", Duration::from_secs(5)), Ok("ABC".to_string()));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    fn long_old(calls: Arc<AtomicUsize>) -> Box<Translate> {
        Box::new(move |text: &str, stop: &dyn Fn() -> bool| {
            calls.fetch_add(1, Ordering::SeqCst);
            let steps = if text == "old" { 5000 } else { 1 };
            for _ in 0..steps {
                if stop() {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Some(Ok(text.to_uppercase()))
        })
    }

    fn started(calls: &AtomicUsize, n: usize) {
        let t0 = Instant::now();
        while calls.load(Ordering::SeqCst) < n {
            assert!(t0.elapsed() < Duration::from_secs(5));
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_newer_text_stops_the_one_running() {
        let calls = Arc::new(AtomicUsize::new(0));
        let b = Background::new(long_old(calls.clone()));
        b.ahead("old");
        started(&calls, 1);
        let t0 = Instant::now();
        assert_eq!(b.now("new", Duration::from_secs(20)), Ok("NEW".to_string()));
        assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn dropping_it_stops_the_one_running() {
        let calls = Arc::new(AtomicUsize::new(0));
        let b = Background::new(long_old(calls.clone()));
        b.ahead("old");
        started(&calls, 1);
        let t0 = Instant::now();
        drop(b);
        assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
    }

    #[test]
    fn a_failure_is_told_once_and_asked_again() {
        let calls = Arc::new(AtomicUsize::new(0));
        let b = Background::new(slow(calls.clone(), 1));
        assert_eq!(b.now("bad", Duration::from_secs(5)), Err("bad".to_string()));
        assert_eq!(b.now("bad", Duration::from_secs(5)), Err("bad".to_string()));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn asked_ahead_again_after_a_cancel_it_is_translated_ahead() {
        let calls = Arc::new(AtomicUsize::new(0));
        let b = Background::new(slow(calls.clone(), 50));
        b.ahead("abc");
        started(&calls, 1);
        b.cancel();
        b.ahead("abc");
        started(&calls, 2);
        assert_eq!(b.now("abc", Duration::from_secs(5)), Ok("ABC".to_string()));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn cancel_stops_the_running_one_and_a_later_ask_translates_it() {
        let calls = Arc::new(AtomicUsize::new(0));
        let b = Background::new(slow(calls.clone(), 50));
        b.ahead("abc");
        started(&calls, 1);
        b.cancel();
        assert_eq!(b.now("abc", Duration::from_secs(5)), Ok("ABC".to_string()));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }
}
