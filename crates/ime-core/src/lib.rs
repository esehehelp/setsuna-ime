//! Setsuna core — the IME logic every platform frontend shares.
//!
//! Romaji composition, the conversion state machine (`engine_bridge`), the
//! candidate post-processing and learning, the config and the clients of the
//! `setsuna-engine daemon` and `setsuna-rewrite daemon` child processes. A frontend (the Windows TSF DLL in
//! `crates/tsf`) turns its key events into `engine_bridge::KeyKind`s and
//! renders the `Action`s that come back; one that renders a state instead
//! (the fcitx5 addon in `crates/linux`, the Android keyboard in
//! `crates/android`) hands `session` X keysyms (`keysym`) and renders its
//! `View`.

pub mod alignment;
pub mod bunsetsu;
pub mod char_forms;
pub mod child_daemon;
pub mod composing_text;
pub mod config;
mod daemon_io;
mod data_file;
pub mod date_time;
pub mod diagnostics;
pub mod emoji;
pub mod engine_bridge;
pub mod engine_client;
pub mod external_dict;
pub mod file_tail;
pub mod hidden;
pub mod kana_candidates;
mod kanji_readings;
pub mod keysym;
pub mod learning;
pub mod lexicon;
pub mod mixed;
mod mixed_tables;
pub mod numbers;
pub mod pinned;
pub mod postprocess;
pub mod predict;
pub mod privacy;
mod private_file;
mod reading_align;
pub mod rewrite_client;
pub mod romaji_table;
mod segmented;
pub mod segments;
pub mod session;
pub mod symbol_dict;
pub mod typo;
pub mod units;
pub mod user_dict;
mod worker;
