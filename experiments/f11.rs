use setsuna_core::child_daemon::spawn_child_with_config;
use setsuna_core::config::Config;
use setsuna_core::engine_bridge::{Action, EngineBridge};
use setsuna_core::engine_client::EngineClient;
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn main() {
    let mut args = std::env::args().skip(1);
    let mut cfg = Config::default();
    cfg.engine.engine_exe = Some(args.next().unwrap().into());
    cfg.engine.model_manifest = Some(args.next().unwrap().into());
    cfg.engine.corrector_manifest = Some(args.next().unwrap().into());
    cfg.engine.reranker_manifest = Some(args.next().unwrap().into());
    cfg.engine.analyzer_manifest = Some(args.next().unwrap().into());
    cfg.engine.translator_manifest = Some(args.next().unwrap().into());
    cfg.lexicon.file = Some(args.next().unwrap());
    cfg.frontend.mixed_model = Some(args.next().unwrap());
    let input = args.next().unwrap();
    let selection = args.next().unwrap();
    for dictionary in [true, false] {
        for mode in ["edit", "selection", "cancel"] {
            let (tx, rx) = mpsc::channel();
            let client = spawn_child_with_config(&cfg, Box::new(move |_| { let _ = tx.send(()); })).unwrap();
            let start = Instant::now();
            while !client.is_ready() {
                assert!(client.is_alive() && start.elapsed() < Duration::from_secs(30));
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(client.has_translator());
            let mut bridge = EngineBridge::with_frontend(Some(Box::new(client)), &cfg.frontend);
            if dictionary {
                bridge.set_lexicon(&cfg.lexicon);
            }
            if mode != "selection" {
                for ch in input.chars() {
                    bridge.handle_char(ch);
                }
                let start = Instant::now();
                while start.elapsed() < Duration::from_millis(250) {
                    let _ = rx.recv_timeout(Duration::from_millis(5));
                    bridge.apply_async_result();
                    bridge.tick();
                }
            }
            while rx.try_recv().is_ok() {}
            let start = Instant::now();
            let outcome = if mode == "selection" {
                bridge.translate_selection_nonblocking(&selection)
            } else {
                bridge.handle_translate_nonblocking()
            };
            let call_us = start.elapsed().as_micros();
            assert!(outcome.consumed);
            if mode == "cancel" {
                assert!(bridge.cancel_translate().is_some());
            }
            let mut delivered = false;
            let mut notified = false;
            while start.elapsed() < Duration::from_secs(if mode == "cancel" { 5 } else { 12 }) {
                notified |= rx.recv_timeout(Duration::from_millis(15)).is_ok();
                let mut actions = bridge.apply_async_result();
                actions.extend(bridge.tick());
                for action in actions {
                    if let Action::UpdatePreedit { text } = action {
                        if text.chars().any(|c| c.is_ascii_alphabetic()) {
                            assert_eq!(text, "It's sunny today.");
                            delivered = true;
                        }
                    }
                }
                if delivered {
                    break;
                }
            }
            println!("{mode} dictionary={dictionary} call_us={call_us} delivered={delivered} notified={notified}");
            assert!(notified);
            assert_eq!(delivered, mode != "cancel");
            if mode == "selection" {
                assert!(bridge.handle_escape().actions.iter().any(|a| {
                    matches!(a, Action::Commit { text } if *text == selection)
                }));
            }
        }
    }
}
