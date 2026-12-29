use setsuna_core::{
    child_daemon::spawn_child_with_config, config::Config, engine_client::EngineClient, keysym::Key,
    session::Session,
};
use std::{
    env, fs, io,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

fn stats(pid: &str) -> [u64; 3] {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
    let fields = stat.rsplit_once(") ").unwrap().1.split_whitespace();
    let ticks = fields.skip(11).take(2).map(|n| n.parse::<u64>().unwrap()).sum();
    let maps = fs::read_to_string(format!("/proc/{pid}/smaps_rollup")).unwrap();
    let kb = |key: &str| {
        maps.lines()
            .find(|s| s.starts_with(key))
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap()
    };
    [ticks, kb("Rss:"), kb("Anonymous:")]
}

fn main() {
    let mut args = env::args().skip(1);
    let interval = args.next().unwrap().parse::<u64>().unwrap();
    let mut config = Config::default();
    let engine = &mut config.engine;
    engine.engine_exe = Some(args.next().unwrap().into());
    engine.model_manifest = Some(args.next().unwrap().into());
    engine.corrector_manifest = Some(args.next().unwrap().into());
    engine.reranker_manifest = Some(args.next().unwrap().into());
    engine.analyzer_manifest = Some(args.next().unwrap().into());
    engine.translator_manifest = Some(args.next().unwrap().into());
    config.lexicon.file = Some(args.next().unwrap());
    config.frontend.mixed_model = Some(args.next().unwrap());
    let lines: Vec<_> = io::stdin().lines().map(Result::unwrap).collect();
    assert_eq!(lines.iter().map(|s| s.len() + 1).sum::<usize>(), 1000);
    let (tx, rx) = mpsc::channel();
    let start = Instant::now();
    let client = spawn_child_with_config(&config, Box::new(move |id| { let _ = tx.send(id); })).unwrap();
    while !client.is_ready() {
        assert!(client.is_alive() && start.elapsed().as_secs() < 60);
        thread::sleep(Duration::from_millis(4));
    }
    let mut session = Session::new(&config, Some(Box::new(client)));
    let ready_us = start.elapsed().as_micros();
    let pid = std::process::id();
    let children = fs::read_to_string(format!("/proc/self/task/{pid}/children")).unwrap();
    let daemon = children.split_whitespace().next().unwrap();
    let snapshot = || [stats("self"), stats(daemon)];
    let mut wait = |s: &mut Session, ms| {
        let until = Instant::now() + Duration::from_millis(ms);
        while rx.recv_timeout(until.saturating_duration_since(Instant::now())).is_ok() {
            s.apply_async_result();
            if Instant::now() >= until {
                break;
            }
        }
        s.tick();
    };
    let mut typing = Vec::new();
    let mut enter = Vec::new();
    let mut commits = Vec::new();
    let key = |sym| Key { sym, code: 0, mods: 0 };
    let before = snapshot();
    for phrase in lines {
        for ch in phrase.bytes() {
            let k = key(if ch == b'~' { 0xff08 } else { ch as u32 });
            let t = Instant::now();
            session.key(&k);
            typing.push(t.elapsed().as_nanos() as u64);
            wait(&mut session, interval);
        }
        wait(&mut session, 130);
        let t = Instant::now();
        session.key(&key(0xff0d));
        enter.push(t.elapsed().as_nanos() as u64);
        let text = session.view().commits.concat();
        assert!(!text.is_empty());
        commits.push(text);
        wait(&mut session, interval);
    }
    let after = snapshot();
    println!("{}", serde_json::json!({
        "ready_us": ready_us, "before": before, "after": after,
        "typing_ns": typing, "enter_ns": enter, "commits": commits
    }));
}
