//! The settings page's messages that are not the rewriter's, apart from the
//! window that shows the page: the desktop app (`src/main.rs`, a webview)
//! and the Android app (crates/android, a WebView) answer them alike.
//!
//! The page (`web/index.html`) posts `{"type": "init" | "save" |
//! "clear_learning" | "show_hidden", ...}` for `config.toml`, the learned
//! choices and the hidden candidates, and the user dictionary's
//! `dict_load` / `dict_save` / `dict_import`; [`Page::handle`] answers each
//! with the JSON the page's `setsuna.receive` takes. Saving keeps the file's
//! comments and every key the page does not show.

use std::path::PathBuf;

use serde_json::{json, Value};
use setsuna_core::config::Config;
use setsuna_core::hidden::Hidden;
use setsuna_core::learning::Learning;
use setsuna_core::pinned::Pinned;
use setsuna_core::user_dict::{self, Entry};

/// The version the page shows: the crate's and the commit built (build.rs).
pub const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), " (", env!("SETSUNA_COMMIT"), ")");

/// The config being edited, as the page last loaded or saved it.
pub struct Page {
    settings: Settings,
}

impl Page {
    pub fn load() -> Self {
        Self {
            settings: Settings::load(),
        }
    }

    /// The reply to `message`, or None when it is none of this page's (the
    /// rewriter's). `init` reads the config again: a page opened anew shows
    /// the file as it is.
    pub fn handle(&mut self, message: &Value) -> Option<Value> {
        let action = message["type"].as_str().unwrap_or_default();
        match action {
            "init" => {
                self.settings = Settings::load();
                Some(self.settings.handle(action, message))
            }
            "save" | "clear_learning" | "show_hidden" | "unpin" => {
                Some(self.settings.handle(action, message))
            }
            "lookup" => Some(self.settings.lookup(message)),
            _ if action.starts_with("dict_") => Some(dictionary(action, message)),
            _ => None,
        }
    }
}

/// The reply to a user dictionary message: its entries, and a status.
fn dictionary(action: &str, message: &Value) -> Value {
    let Some(path) = user_dict::path() else {
        return json!({"type": "dict", "entries": [], "status": "設定ディレクトリが見つかりません。"});
    };
    let as_json = |entries: &[Entry]| -> Vec<Value> {
        entries
            .iter()
            .map(|e| json!({"reading": e.reading, "word": e.word, "pos": e.pos, "comment": e.comment}))
            .collect()
    };
    match action {
        "dict_save" => {
            let mut entries = Vec::new();
            let mut bad = 0;
            for v in message["entries"].as_array().into_iter().flatten() {
                let s = |k: &str| v[k].as_str().unwrap_or_default().trim().to_string();
                let (word, pos) = (s("word"), s("pos"));
                let reading = match user_dict::normalize_reading(&s("reading")) {
                    Some(r) => r,
                    None if s("reading").is_empty()
                        && user_dict::Kind::of(&pos) == user_dict::Kind::Suppress =>
                    {
                        String::new()
                    }
                    None => {
                        bad += 1;
                        continue;
                    }
                };
                if word.is_empty() {
                    bad += 1;
                    continue;
                }
                let pos = if pos.is_empty() {
                    user_dict::DEFAULT_POS.to_string()
                } else {
                    pos
                };
                entries.push(Entry {
                    reading,
                    word,
                    pos,
                    comment: s("comment"),
                });
            }
            let status = match user_dict::save(&path, &entries) {
                Ok(()) if bad > 0 => format!(
                    "{} 件の単語を保存しました（読みまたは単語が不正な {bad} 件は除外しました）。",
                    entries.len()
                ),
                Ok(()) => format!(
                    "{} 件の単語を保存しました。変換にすぐ反映されます。",
                    entries.len()
                ),
                Err(e) => format!("辞書の保存に失敗しました: {e}"),
            };
            json!({"type": "dict", "entries": as_json(&user_dict::load(&path)), "status": status})
        }
        "dict_import" => {
            let (entries, skipped) = user_dict::parse(message["text"].as_str().unwrap_or_default());
            let status = if skipped.is_empty() {
                format!(
                    "{} 件の単語を読み込みました。「辞書を保存」を押すと反映されます。",
                    entries.len()
                )
            } else {
                format!(
                    "{} 件の単語を読み込みました（{} 行はスキップ: {}）。",
                    entries.len(),
                    skipped.len(),
                    skipped
                        .iter()
                        .take(3)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join("、")
                )
            };
            json!({"type": "dict", "imported": as_json(&entries), "status": status})
        }
        _ => {
            json!({"type": "dict", "entries": as_json(&user_dict::load(&path)), "path": path.display().to_string()})
        }
    }
}

/// Each `[frontend.symbols]` key the page lists: its name, the ASCII
/// symbol of its key and what it may type (`config::symbol_forms`); the
/// page's 全角 / 半角 do as `config::symbols_in_width`.
fn symbol_keys() -> Value {
    setsuna_core::config::SYMBOL_CHARS
        .iter()
        .filter_map(|&(name, c)| {
            let f = setsuna_core::config::symbol_forms(name)?;
            Some(json!({
                "name": name,
                "key": c.to_string(),
                "japanese": f.japanese,
                "full": f.full,
                "half": f.half,
            }))
        })
        .collect()
}

struct Settings {
    path: Option<PathBuf>,
    cfg: Config,
    /// Why the config could not be read. Saving is refused then, so a file
    /// the GUI did not understand is never overwritten with defaults.
    load_error: Option<String>,
}

impl Settings {
    fn load() -> Self {
        let path = Config::appdata_config_path();
        let (cfg, load_error) = match &path {
            Some(p) if p.exists() => match Config::load_from_path(p) {
                Ok(c) => (c, None),
                Err(e) => (Config::default(), Some(format!("{e:#}"))),
            },
            Some(_) => (Config::default(), None),
            None => (
                Config::default(),
                Some("設定ディレクトリが見つかりません。".into()),
            ),
        };
        Self {
            path,
            cfg,
            load_error,
        }
    }

    fn learned(&self) -> Option<usize> {
        Config::learning_path().map(|p| Learning::at(p, &self.cfg.learning).len())
    }

    /// The candidates hidden with Ctrl+Delete, as `[reading, surface]`.
    fn hidden(&self) -> Vec<(String, String)> {
        Hidden::open().map(|mut h| h.list()).unwrap_or_default()
    }

    fn lookup(&self, message: &Value) -> Value {
        let typed = message["reading"].as_str().unwrap_or_default();
        let limit = message["limit"].as_u64().unwrap_or(100).clamp(1, 1000) as usize;
        let Some(reading) = user_dict::normalize_reading(typed) else {
            return json!({"type": "lookup", "rows": [], "status": "読みとして読めません。"});
        };
        let mut rows = Vec::new();
        let lexicon = self
            .cfg
            .lexicon
            .file
            .as_deref()
            .filter(|f| !f.is_empty())
            .map(|f| setsuna_core::lexicon::Lexicon::open(std::path::Path::new(f)));
        let mut status = None;
        match lexicon {
            Some(Ok(lex)) => {
                for (surface, cost) in lex.words(&reading, limit) {
                    let entry = lex
                        .get(&surface)
                        .into_iter()
                        .filter(|e| e.reading == reading)
                        .min_by(|a, b| a.cost.total_cmp(&b.cost));
                    rows.push(json!({
                        "source": "読み辞書",
                        "surface": surface,
                        "cost": (cost * 100.0).round() / 100.0,
                        "lid": entry.as_ref().map(|e| e.lid),
                        "rid": entry.as_ref().map(|e| e.rid),
                        "class": entry.as_ref().map(|e| e.class),
                    }));
                }
            }
            Some(Err(e)) => status = Some(format!("読み辞書を開けません: {e:#}")),
            None => status = Some("読み辞書は使われていません。".to_string()),
        }
        if let Some(path) = user_dict::path() {
            for e in user_dict::load(&path)
                .into_iter()
                .filter(|e| e.reading == reading)
            {
                rows.push(json!({"source": "ユーザー辞書", "surface": e.word, "pos": e.pos}));
            }
        }
        for d in &self.cfg.frontend.external_dictionaries {
            if let Ok(entries) = setsuna_core::external_dict::read(d.path.trim()) {
                let name = if d.name.is_empty() {
                    "外部辞書"
                } else {
                    d.name.as_str()
                };
                for (_, word) in entries.into_iter().filter(|(r, _)| *r == reading) {
                    rows.push(json!({"source": name, "surface": word}));
                }
            }
        }
        json!({"type": "lookup", "reading": reading, "rows": rows, "status": status})
    }

    fn pinned(&self) -> Vec<(String, String)> {
        Pinned::open().map(|mut p| p.list()).unwrap_or_default()
    }

    /// The reply to one of the config's messages from the page.
    fn handle(&mut self, action: &str, message: &Value) -> Value {
        let (ok, status) = match action {
            "init" => (true, None),
            "save" => match self.save(&message["config"]) {
                Ok(s) => (true, Some(s)),
                Err(s) => (false, Some(s)),
            },
            "clear_learning" => match self.clear_learning() {
                Ok(s) => (true, Some(s)),
                Err(s) => (false, Some(s)),
            },
            "show_hidden" => {
                let (reading, surface) = (
                    message["reading"].as_str().unwrap_or_default(),
                    message["surface"].as_str().unwrap_or_default(),
                );
                match Hidden::open().map(|mut h| h.show(reading, surface)) {
                    Some(Ok(())) => (true, Some(format!("「{surface}」の非表示を解除しました。"))),
                    _ => (false, Some("非表示を解除できませんでした。".to_string())),
                }
            }
            "unpin" => {
                let (reading, surface) = (
                    message["reading"].as_str().unwrap_or_default(),
                    message["surface"].as_str().unwrap_or_default(),
                );
                match Pinned::open().map(|mut p| p.unpin(reading, surface)) {
                    Some(Ok(())) => (true, Some(format!("「{surface}」の固定を解除しました。"))),
                    _ => (false, Some("固定を解除できませんでした。".to_string())),
                }
            }
            _ => (false, Some(format!("不明な操作です: {action}"))),
        };
        json!({
            "type": "state",
            "action": action,
            "version": VERSION,
            "platform": std::env::consts::OS,
            "ok": ok,
            "status": status,
            "path": self.path.as_ref().map(|p| p.display().to_string()),
            "load_error": self.load_error,
            "config": self.cfg,
            "learned": self.learned(),
            "hidden": self.hidden(),
            "pinned": self.pinned(),
            "symbol_keys": symbol_keys(),
        })
    }

    fn save(&mut self, config: &Value) -> Result<String, String> {
        if self.load_error.is_some() {
            return Err("設定ファイルを読み込めなかったため保存できません。".into());
        }
        let Some(path) = self.path.clone() else {
            return Err("設定ファイルの保存先が見つかりません。".into());
        };
        let mut cfg: Config = serde_json::from_value(config.clone())
            .map_err(|e| format!("設定の保存に失敗しました: {e}"))?;
        // the programs the IME runs are not the page's to name: they stay
        // as the file has them, whatever a page (or a script in it) sends
        cfg.engine.engine_exe = self.cfg.engine.engine_exe.clone();
        cfg.rerank.exe = self.cfg.rerank.exe.clone();
        cfg.rewriter.exe = self.cfg.rewriter.exe.clone();
        // AppContainers may read the new file before it takes the old one's
        // place, so that none finds it unreadable in between
        cfg.save_to_path_then(&path, |_tmp| {
            #[cfg(windows)]
            grant_app_containers(_tmp);
        })
        .map_err(|e| format!("設定の保存に失敗しました: {e:#}"))?;
        self.cfg = cfg;
        Ok("設定を保存しました。次の入力から反映されます。".into())
    }

    /// The learning and the prediction history both: what was committed
    /// (the readings, the text and the commit before it) stays in the
    /// latter, which the user takes for part of the learning. The hidden
    /// candidates stay (`hidden.jsonl`: clearing must not bring them back).
    fn clear_learning(&mut self) -> Result<String, String> {
        let Some(paths) = Config::learning_path().zip(Config::prediction_path()) else {
            return Err("学習履歴の保存先が見つかりません。".into());
        };
        let mut cleared = false;
        for path in [paths.0, paths.1] {
            match std::fs::remove_file(&path) {
                Ok(()) => cleared = true,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("学習履歴の消去に失敗しました: {e}")),
            }
        }
        Ok(if cleared {
            "学習履歴（予測変換の履歴を含む）を消去しました。".into()
        } else {
            "消去対象の学習履歴はありません。".into()
        })
    }
}

/// Let AppContainers read `path` again, as install.ps1 does: the IME in
/// the Start menu's search and in Store apps reads `config.toml` there, and
/// a save replaces the file (written beside it, then renamed), which drops
/// the grant. The file only: its directory holds the learning and the
/// rewriter's credentials.
#[cfg(windows)]
fn grant_app_containers(path: &std::path::Path) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    // the system's, not one an icacls.exe beside the settings or on the
    // path would be
    let windir = std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into());
    let icacls = std::path::Path::new(&windir)
        .join("System32")
        .join("icacls.exe");
    let _ = std::process::Command::new(icacls)
        .arg(path)
        .args(["/grant", "*S-1-15-2-1:(R)", "*S-1-15-2-2:(R)"])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
}

#[cfg(test)]
mod tests {
    use super::*;
    use setsuna_core::config::{
        PunctuationStyle, Replacement, RewriteApi, RewriteProvider, SymbolWidth,
    };

    /// The page edits the config as JSON: the round trip must not change it.
    #[test]
    fn config_survives_the_json_round_trip() {
        let mut cfg = Config::default();
        cfg.frontend.symbol_width = SymbolWidth::Auto;
        cfg.frontend.punctuation = PunctuationStyle::CommaKuten;
        cfg.frontend.replacements.push(Replacement {
            from: "～".into(),
            to: "〜".into(),
            enabled: false,
        });
        cfg.learning.strength = 0.7;
        cfg.learning.similarity_threshold = 0.65;
        cfg.engine.corrector_threshold = Some(4.5);
        cfg.rewriter.enabled = true;
        cfg.rewriter.provider = RewriteProvider::Compatible;
        cfg.rewriter.base_url = Some("http://127.0.0.1:8080/v1".into());
        cfg.rewriter.api = Some(RewriteApi::ChatCompletions);
        cfg.rewriter.model = "local".into();
        let json = serde_json::to_value(&cfg).unwrap();
        let back: Config = serde_json::from_value(json).unwrap();
        assert_eq!(
            toml::to_string(&back).unwrap(),
            toml::to_string(&cfg).unwrap()
        );
    }

    /// The page sends `null` for an unset optional key.
    #[test]
    fn nulls_from_the_page_are_unset_keys() {
        let mut json = serde_json::to_value(Config::default()).unwrap();
        json["rewriter"]["base_url"] = Value::Null;
        json["rewriter"]["instructions"] = Value::Null;
        let back: Config = serde_json::from_value(json).unwrap();
        assert_eq!(back.rewriter.base_url, None);
    }

    /// The rewriter's messages are not the page's: the window hands them on.
    #[test]
    fn only_the_page_s_messages_are_answered() {
        let mut page = Page {
            settings: Settings {
                path: None,
                cfg: Config::default(),
                load_error: None,
            },
        };
        assert!(page.handle(&json!({"type": "sign_in"})).is_none());
        assert!(page.handle(&json!({"type": "list_models"})).is_none());
        let reply = page.handle(&json!({"type": "save", "config": {}})).unwrap();
        assert_eq!(reply["type"], "state");
        assert_eq!(reply["platform"], std::env::consts::OS);
        assert_eq!(reply["ok"], false);
        assert!(reply["version"]
            .as_str()
            .unwrap()
            .starts_with(concat!(env!("CARGO_PKG_VERSION"), " (")));
    }
}
