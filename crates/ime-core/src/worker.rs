use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

pub(crate) enum Refused<T> {
    Full(T),
    NoThread(T),
}

pub(crate) struct Worker<T, F = fn(T)> {
    name: &'static str,
    most: usize,
    idle: Duration,
    run: F,
    rest: fn(),
    queue: Mutex<Option<Sender<T>>>,
    waiting: AtomicUsize,
}

impl<T: Send + 'static, F: Fn(T) + Send + Sync + 'static> Worker<T, F> {
    pub(crate) const fn new(
        name: &'static str,
        most: usize,
        idle: Duration,
        run: F,
        rest: fn(),
    ) -> Self {
        Self {
            name,
            most,
            idle,
            run,
            rest,
            queue: Mutex::new(None),
            waiting: AtomicUsize::new(0),
        }
    }

    pub(crate) fn send(&'static self, item: T) -> Result<(), Refused<T>> {
        let mut queue = self.queue();
        let item = match queue.as_ref() {
            Some(_) if self.waiting.load(Ordering::Acquire) >= self.most => {
                return Err(Refused::Full(item));
            }
            Some(sender) => {
                self.waiting.fetch_add(1, Ordering::AcqRel);
                match sender.send(item) {
                    Ok(()) => return Ok(()),
                    Err(e) => e.0,
                }
            }
            None => item,
        };
        *queue = self.start();
        match queue.as_ref() {
            Some(sender) => {
                self.waiting.store(1, Ordering::Release);
                sender.send(item).map_err(|e| Refused::NoThread(e.0))
            }
            None => Err(Refused::NoThread(item)),
        }
    }

    pub(crate) fn run_here(&self, item: T) {
        (self.run)(item);
    }

    pub(crate) fn running(&self) -> bool {
        self.queue().is_some()
    }

    fn queue(&self) -> MutexGuard<'_, Option<Sender<T>>> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn start(&'static self) -> Option<Sender<T>> {
        let (sender, items) = mpsc::channel();
        std::thread::Builder::new()
            .name(self.name.into())
            .spawn(move || self.work(&items))
            .ok()
            .map(|_| sender)
    }

    fn work(&self, items: &Receiver<T>) {
        loop {
            let item = match items.recv_timeout(self.idle) {
                Ok(item) => item,
                Err(_) => {
                    let mut queue = self.queue();
                    match items.try_recv() {
                        Ok(item) => item,
                        Err(_) => {
                            (self.rest)();
                            *queue = None;
                            return;
                        }
                    }
                }
            };
            (self.run)(item);
            self.waiting.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Instant;

    fn until(what: impl Fn() -> bool) {
        let t = Instant::now();
        while !what() {
            assert!(t.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_worker_ends_when_idle_and_starts_again_losing_nothing() {
        let done = Arc::new(Mutex::new(Vec::new()));
        let seen = done.clone();
        let worker: &'static _ = Box::leak(Box::new(Worker::new(
            "test-idle",
            10_000,
            Duration::from_micros(200),
            move |n: usize| seen.lock().unwrap().push(n),
            || {},
        )));
        assert!(!worker.running());
        for n in 0..3_000 {
            assert!(worker.send(n).is_ok());
            if n % 7 == 0 {
                std::thread::sleep(Duration::from_micros(200));
            }
        }
        until(|| done.lock().unwrap().len() == 3_000);
        assert!(done.lock().unwrap().iter().copied().eq(0..3_000));
        until(|| !worker.running());
        assert_eq!(worker.waiting.load(Ordering::Acquire), 0);
    }

    #[test]
    fn a_worker_whose_thread_died_starts_again() {
        let done = Arc::new(Mutex::new(Vec::new()));
        let seen = done.clone();
        let worker: &'static _ = Box::leak(Box::new(Worker::new(
            "test-died",
            10,
            Duration::from_secs(60),
            move |n: usize| {
                assert!(n != 1, "as told");
                seen.lock().unwrap().push(n);
            },
            || {},
        )));
        assert!(worker.send(0).is_ok());
        assert!(worker.send(1).is_ok());
        until(|| {
            let _ = worker.send(2);
            done.lock().unwrap().contains(&2)
        });
    }
}
