//! The romaji tables through the bridge. The table in effect is the
//! process's, so this runs as its own test binary, one test at a time.

use setsuna_core::config::FrontendCfg;
use setsuna_core::engine_bridge::{Action, EngineBridge};

fn commit(table: &str, keys: &[Key]) -> String {
    commit_with(table, keys, FrontendCfg::default().auto_ascii)
}

fn commit_with(table: &str, keys: &[Key], auto_ascii: bool) -> String {
    let frontend = FrontendCfg {
        romaji_table: table.to_string(),
        auto_ascii,
        ..FrontendCfg::default()
    };
    let mut bridge = EngineBridge::with_frontend(None, &frontend);
    for k in keys {
        match k {
            Key::Char(c) if c.is_ascii_uppercase() => bridge.handle_shifted_alpha(*c),
            Key::Char(c) => bridge.handle_char(*c),
            Key::Punct(p) => bridge.handle_punctuation(p),
        };
    }
    bridge
        .handle_enter()
        .actions
        .into_iter()
        .find_map(|a| match a {
            Action::Commit { text } => Some(text),
            _ => None,
        })
        .unwrap_or_default()
}

enum Key {
    Char(char),
    Punct(&'static str),
}

fn chars(s: &str) -> Vec<Key> {
    s.chars().map(Key::Char).collect()
}

#[test]
fn tables_read_what_is_typed() {
    // AZIK: its shortcuts, and `;` (a punctuation key) as っ
    assert_eq!(commit("azik", &chars("kzsr")), "かんする");
    let mut keys = chars("ka");
    keys.push(Key::Punct("；"));
    keys.extend(chars("ta"));
    assert_eq!(commit("azik", &keys), "かった");
    // kana input: keys as kana, Shift+E ぃ, @ (typed as ＠) a ゛
    let mut keys = chars("t");
    keys.push(Key::Punct("＠"));
    keys.extend(chars("3fE"));
    assert_eq!(commit("kana_jis", &keys), "があはぃ");
    for (table, typed) in [
        ("kana_jis", "E"),
        ("kana_jis", "Eq"),
        ("kana_jis", "Z3"),
        ("kana_jis", "./"),
        ("seoto", "--ka"),
        ("seoto", "~/ka"),
        ("simplified_azik", "./ka"),
        ("azik", "c:/ka"),
    ] {
        assert_eq!(
            commit_with(table, &chars(typed), true),
            commit_with(table, &chars(typed), false),
            "{table}: {typed}"
        );
    }
    assert_eq!(commit("kana_jis", &chars("Eq")), "ぃた");
    assert_eq!(commit_with("standard", &chars("./a"), true), "./a");
    every_key_of_the_kana_layout_types_its_kana();
    // back to the built-in table
    assert_eq!(commit("standard", &chars("kanji")), "かんじ");
    // a table that cannot be read leaves the built-in one
    assert_eq!(commit("Z:/no/such/table.tsv", &chars("ka")), "か");
}

fn every_key_of_the_kana_layout_types_its_kana() {
    use setsuna_core::config::typed_symbol;
    let symbols = FrontendCfg::default().symbols;
    let text = setsuna_core::romaji_table::text_of("kana_jis")
        .unwrap()
        .unwrap();
    let mut wrong = Vec::new();
    for line in text.lines().filter(|l| !l.starts_with("# ")) {
        let mut cols = line.split('\t');
        let (Some(input), Some(kana)) = (cols.next(), cols.next()) else {
            continue;
        };
        let frontend = FrontendCfg {
            romaji_table: "kana_jis".to_string(),
            ..FrontendCfg::default()
        };
        let mut bridge = EngineBridge::with_frontend(None, &frontend);
        let mut shown = String::new();
        for c in input.chars() {
            let outcome = match c {
                'A'..='Z' => bridge.handle_shifted_alpha(c),
                '¥' => bridge.handle_punctuation(&typed_symbol('\\', false, &symbols)),
                '\\' => bridge.handle_punctuation(&typed_symbol('\\', true, &symbols)),
                c if c.is_ascii_punctuation() => {
                    bridge.handle_punctuation(&typed_symbol(c, false, &symbols))
                }
                c => bridge.handle_char(c),
            };
            for action in outcome.actions {
                if let Action::UpdatePreedit { text } = action {
                    shown = text;
                }
            }
        }
        if shown != kana {
            wrong.push(format!("{input}: {shown:?}, not {kana}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    use setsuna_core::engine_bridge::KeyKind;
    use setsuna_core::keysym::{classify, Key as Pressed, MOD_SHIFT};
    let zero = |sym: char, code, mods| {
        classify(
            &Pressed {
                sym: sym as u32,
                code,
                mods,
            },
            &symbols,
        )
    };
    for (sym, code) in [('0', 0), ('0', 19), ('~', 19)] {
        assert_eq!(zero(sym, code, MOD_SHIFT), Some(KeyKind::Char('を')));
    }
    assert_eq!(zero('0', 19, 0), Some(KeyKind::Char('0')));
}
