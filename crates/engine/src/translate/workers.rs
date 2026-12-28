use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

const SPIN: u32 = 1 << 16;

type Task = dyn Fn(usize) + Sync;

struct Job {
    f: *const Task,
    n: usize,
    next: AtomicUsize,
    left: AtomicUsize,
    panicked: AtomicBool,
}

unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n {
                return;
            }
            let f = unsafe { &*self.f };
            if catch_unwind(AssertUnwindSafe(|| f(i))).is_err() {
                self.panicked.store(true, Ordering::Relaxed);
            }
            self.left.fetch_sub(1, Ordering::Release);
        }
    }
}

struct Shared {
    job: Mutex<Option<Arc<Job>>>,
    epoch: AtomicU64,
    cv: Condvar,
    stop: AtomicBool,
}

pub struct Workers {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl Workers {
    pub fn new(count: usize) -> Self {
        let shared = Arc::new(Shared {
            job: Mutex::new(None),
            epoch: AtomicU64::new(0),
            cv: Condvar::new(),
            stop: AtomicBool::new(false),
        });
        let threads = (0..count)
            .filter_map(|i| {
                let shared = shared.clone();
                std::thread::Builder::new()
                    .name(format!("translate-{i}"))
                    .spawn(move || worker(&shared))
                    .ok()
            })
            .collect();
        Self { shared, threads }
    }

    pub fn for_this_machine() -> Self {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self::new(n.clamp(1, 8) - 1)
    }

    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    pub fn run<'a>(&self, n: usize, f: &'a (dyn Fn(usize) + Sync + 'a)) {
        if n == 0 {
            return;
        }
        if self.threads.is_empty() || n == 1 {
            (0..n).for_each(f);
            return;
        }
        let f: *const Task =
            unsafe { std::mem::transmute::<&'a (dyn Fn(usize) + Sync + 'a), &'static Task>(f) };
        let job = Arc::new(Job {
            f,
            n,
            next: AtomicUsize::new(0),
            left: AtomicUsize::new(n),
            panicked: AtomicBool::new(false),
        });
        {
            let mut current = self
                .shared
                .job
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *current = Some(job.clone());
            self.shared.epoch.fetch_add(1, Ordering::Release);
        }
        self.shared.cv.notify_all();
        job.work();
        while job.left.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        if job.panicked.load(Ordering::Relaxed) {
            panic!("a translation task panicked");
        }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        {
            let _g = self
                .shared
                .job
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.shared.cv.notify_all();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn worker(shared: &Shared) {
    let mut seen = 0;
    loop {
        let mut spins = 0u32;
        loop {
            if shared.stop.load(Ordering::Acquire) {
                return;
            }
            let e = shared.epoch.load(Ordering::Acquire);
            if e != seen {
                seen = e;
                break;
            }
            if spins < SPIN {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            let g = shared.job.lock().unwrap_or_else(PoisonError::into_inner);
            if shared.epoch.load(Ordering::Acquire) == seen && !shared.stop.load(Ordering::Acquire)
            {
                drop(shared.cv.wait(g).unwrap_or_else(PoisonError::into_inner));
            }
        }
        let job = shared
            .job
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if let Some(job) = job {
            job.work();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn a_worker_wakes_for_the_first_job_and_after_idle() {
        use std::time::Duration;

        let workers = Workers::new(1);
        assert_eq!(workers.threads(), 2);
        let caller = std::thread::current().id();
        for _ in 0..3 {
            let (tx, rx) = std::sync::mpsc::channel();
            let rx = Mutex::new(rx);
            workers.run(2, &|_| {
                if std::thread::current().id() == caller {
                    rx.lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(5))
                        .unwrap();
                } else {
                    tx.send(()).unwrap();
                }
            });
            std::thread::sleep(Duration::from_millis(60));
        }
    }

    #[test]
    fn every_task_runs_once_whatever_the_threads() {
        for threads in [0, 1, 3, 7] {
            let w = Workers::new(threads);
            for n in [0usize, 1, 2, 5, 64, 1000] {
                let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
                w.run(n, &|i| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                });
                assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
            }
        }
    }

    #[test]
    fn a_task_that_panics_is_told_to_the_caller() {
        let w = Workers::new(2);
        let r = catch_unwind(AssertUnwindSafe(|| w.run(8, &|i| assert!(i != 5))));
        assert!(r.is_err());
        let sum = AtomicU64::new(0);
        w.run(4, &|i| {
            sum.fetch_add(i as u64, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 6);
    }
}
