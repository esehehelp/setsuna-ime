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

const IMPORT_LIMIT: usize = 48 << 20;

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
                self.settings =
                    Settings::load_from(self.settings.files.clone(), self.settings.elevated);
                Some(self.settings.handle(action, message))
            }
            "save" | "clear_learning" | "show_hidden" | "unpin" => {
                Some(self.settings.handle(action, message))
            }
            "lookup" => Some(self.settings.lookup(message)),
            _ if action.starts_with("dict_") => Some(dictionary(
                &self.settings.files,
                self.settings.elevated,
                action,
                message,
            )),
            _ => None,
        }
    }
}

#[derive(Clone, Default)]
struct Files {
    config: Option<PathBuf>,
    learning: Option<PathBuf>,
    prediction: Option<PathBuf>,
    hidden: Option<PathBuf>,
    pinned: Option<PathBuf>,
    dictionary: Option<PathBuf>,
}

impl Files {
    fn user() -> Self {
        Self {
            config: Config::appdata_config_path(),
            learning: Config::learning_path(),
            prediction: Config::prediction_path(),
            hidden: Config::hidden_path(),
            pinned: Config::pinned_path(),
            dictionary: user_dict::path(),
        }
    }
}

/// The reply to a user dictionary message: its entries, and a status.
fn dictionary(files: &Files, elevated: bool, action: &str, message: &Value) -> Value {
    let Some(path) = files.dictionary.clone() else {
        return json!({"type": "dict", "status": "設定ディレクトリが見つかりません。"});
    };
    let as_json = |entries: &[Entry]| -> Vec<Value> {
        entries
            .iter()
            .map(|e| json!({"reading": e.reading, "word": e.word, "pos": e.pos, "comment": e.comment}))
            .collect()
    };
    match action {
        "dict_save" if elevated => json!({
            "type": "dict",
            "status": "管理者として実行中は辞書を保存できません。",
        }),
        "dict_save" if !message["entries"].is_array() => json!({
            "type": "dict",
            "status": "辞書を保存できませんでした: 単語の一覧がありません。",
        }),
        "dict_save" => {
            let mut entries = Vec::new();
            let mut left: Vec<Value> = Vec::new();
            for v in message["entries"].as_array().into_iter().flatten() {
                let s = |k: &str| v[k].as_str().unwrap_or_default().trim().to_string();
                let (word, pos) = (s("word"), s("pos"));
                if word.is_empty() && s("reading").is_empty() {
                    continue;
                }
                let reading = match user_dict::normalize_reading(&s("reading")) {
                    Some(r) => r,
                    None if s("reading").is_empty()
                        && user_dict::Kind::of(&pos) == user_dict::Kind::Suppress =>
                    {
                        String::new()
                    }
                    None => {
                        left.push(v.clone());
                        continue;
                    }
                };
                if word.is_empty() {
                    left.push(v.clone());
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
            let now = match user_dict::read(&path) {
                Ok(now) => now,
                Err(e) => {
                    return json!({
                        "type": "dict",
                        "status": format!("辞書の保存に失敗しました: 今の辞書ファイルを読めません（{e}）。上書きすると登録済みの単語が消えるため、保存していません。ファイル: {}", path.display()),
                    });
                }
            };
            if message["loaded"] == false {
                let new = std::mem::replace(&mut entries, now);
                let same = |a: &Entry, b: &Entry| {
                    (&a.reading, &a.word, &a.pos) == (&b.reading, &b.word, &b.pos)
                };
                for entry in new {
                    if !entries.iter().any(|e| same(e, &entry)) {
                        entries.push(entry);
                    }
                }
            }
            if let Err(e) = user_dict::save(&path, &entries) {
                return json!({"type": "dict", "status": format!("辞書の保存に失敗しました: {e}")});
            }
            let status = if left.is_empty() {
                format!(
                    "{} 件の単語を保存しました。変換にすぐ反映されます。",
                    entries.len()
                )
            } else {
                format!(
                    "{} 件の単語を保存しました。読みまたは単語が不正な {} 件は保存していません（先頭に残しています）。",
                    entries.len(),
                    left.len()
                )
            };
            json!({
                "type": "dict",
                "entries": as_json(&user_dict::load(&path)),
                "left": left,
                "status": status,
            })
        }
        "dict_import" => {
            let text = message["text"].as_str().unwrap_or_default();
            if text.len() > IMPORT_LIMIT {
                return json!({"type": "dict", "status": "辞書ファイルが大きすぎます（16 MB まで）。"});
            }
            let (entries, skipped) = user_dict::parse(text);
            let status = if skipped.is_empty() {
                format!(
                    "{} 件の単語を読み込みました。「辞書を保存」を押すと反映されます。",
                    entries.len()
                )
            } else {
                format!(
                    "{} 件の単語を読み込みました（{} 行はスキップ: {}）。「辞書を保存」を押すと反映されます。",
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
        _ => match user_dict::read(&path) {
            Ok(entries) => {
                json!({"type": "dict", "entries": as_json(&entries), "path": path.display().to_string()})
            }
            Err(e) => json!({
                "type": "dict",
                "status": format!("ユーザー辞書を読めません（{e}）。ファイル: {}", path.display()),
                "path": path.display().to_string(),
            }),
        },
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

fn with_changes(shown: &Config, sent: &Config, now: &Config) -> serde_json::Result<Config> {
    fn change(shown: &Value, sent: &Value, now: &mut Value) {
        if sent == shown {
            return;
        }
        if let (Some(was), Some(new), Some(there)) =
            (shown.as_array(), sent.as_array(), now.as_array())
        {
            if was != there && new.iter().chain(there).any(Value::is_object) {
                let gone = |v: &&Value| was.contains(v) && !there.contains(v);
                let added = |v: &&Value| !was.contains(v) && !new.contains(v);
                let mut out: Vec<Value> = new.iter().filter(|v| !gone(v)).cloned().collect();
                out.extend(there.iter().filter(added).cloned());
                *now = Value::Array(out);
                return;
            }
        }
        let (Some(was), Some(new), true) = (shown.as_object(), sent.as_object(), now.is_object())
        else {
            *now = sent.clone();
            return;
        };
        for (key, value) in new {
            match was.get(key) {
                Some(before) if before == value => {}
                Some(before) => change(before, value, &mut now[key.as_str()]),
                None => now[key.as_str()] = value.clone(),
            }
        }
        if let Some(now) = now.as_object_mut() {
            now.retain(|key, _| new.contains_key(key) || !was.contains_key(key));
        }
    }
    let mut out = serde_json::to_value(now)?;
    change(
        &serde_json::to_value(shown)?,
        &serde_json::to_value(sent)?,
        &mut out,
    );
    serde_json::from_value(out)
}

struct Settings {
    path: Option<PathBuf>,
    cfg: Config,
    /// Why the config could not be read. Saving is refused then, so a file
    /// the GUI did not understand is never overwritten with defaults.
    load_error: Option<String>,
    files: Files,
    elevated: bool,
}

impl Settings {
    fn load() -> Self {
        Self::load_from(Files::user(), setsuna_core::config::process_is_elevated())
    }

    fn load_from(files: Files, elevated: bool) -> Self {
        let path = files.config.clone();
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
            files,
            elevated,
        }
    }

    fn learned(&self) -> Option<usize> {
        self.files
            .learning
            .clone()
            .map(|p| Learning::at(p, &self.cfg.learning).len())
    }

    fn has_history(&self) -> bool {
        [&self.files.learning, &self.files.prediction]
            .into_iter()
            .flatten()
            .any(|p| std::fs::metadata(p).is_ok_and(|m| m.len() > 0))
    }

    /// The candidates hidden with Ctrl+Delete, as `[reading, surface]`.
    fn hidden(&self) -> Vec<(String, String)> {
        self.files
            .hidden
            .clone()
            .map(|p| Hidden::at(p).list())
            .unwrap_or_default()
    }

    fn lookup(&self, message: &Value) -> Value {
        let typed = message["reading"].as_str().unwrap_or_default();
        let limit = message["limit"].as_u64().unwrap_or(100).clamp(1, 1000) as usize;
        if self.elevated {
            return json!({"type": "lookup", "rows": [], "status": "管理者として実行中は辞書を検索できません。"});
        }
        let Some(reading) = user_dict::normalize_reading(typed) else {
            return json!({"type": "lookup", "rows": [], "status": "読みとして読めません。"});
        };
        let mut rows = Vec::new();
        let installed = setsuna_core::config::install_dir()
            .map_or_else(Config::default, |d| Config::installed_in(&d));
        let effective = self.cfg.clone().with_install(&installed);
        let lexicon = effective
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
        if let Some(path) = &self.files.dictionary {
            for e in user_dict::load(path)
                .into_iter()
                .filter(|e| e.reading == reading)
            {
                rows.push(json!({"source": "ユーザー辞書", "surface": e.word, "pos": e.pos}));
            }
        }
        let active = self
            .cfg
            .frontend
            .external_dictionaries
            .iter()
            .filter(|d| d.enabled && !d.path.trim().is_empty())
            .take(setsuna_core::external_dict::MAX_FILES);
        for d in active {
            if rows.len() >= limit {
                break;
            }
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
        rows.truncate(limit);
        json!({"type": "lookup", "reading": reading, "rows": rows, "status": status})
    }

    fn pinned(&self) -> Vec<(String, String)> {
        self.files
            .pinned
            .clone()
            .map(|p| Pinned::at(p).list())
            .unwrap_or_default()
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
            "show_hidden" if self.elevated => (
                false,
                Some("管理者として実行中は非表示を解除できません。".to_string()),
            ),
            "show_hidden" => {
                let (reading, surface) = (
                    message["reading"].as_str().unwrap_or_default(),
                    message["surface"].as_str().unwrap_or_default(),
                );
                match self
                    .files
                    .hidden
                    .clone()
                    .map(|p| Hidden::at(p).show(reading, surface))
                {
                    Some(Ok(())) => (true, Some(format!("「{surface}」の非表示を解除しました。"))),
                    _ => (false, Some("非表示を解除できませんでした。".to_string())),
                }
            }
            "unpin" if self.elevated => (
                false,
                Some("管理者として実行中は固定を解除できません。".to_string()),
            ),
            "unpin" => {
                let (reading, surface) = (
                    message["reading"].as_str().unwrap_or_default(),
                    message["surface"].as_str().unwrap_or_default(),
                );
                match self
                    .files
                    .pinned
                    .clone()
                    .map(|p| Pinned::at(p).unpin(reading, surface))
                {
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
            "history": self.has_history(),
            "hidden": self.hidden(),
            "pinned": self.pinned(),
            "symbol_keys": symbol_keys(),
        })
    }

    fn save(&mut self, config: &Value) -> Result<String, String> {
        if self.elevated {
            return Err("管理者として実行中は設定を保存できません。".into());
        }
        if self.load_error.is_some() {
            return Err("設定ファイルを読み込めなかったため保存できません。".into());
        }
        let Some(path) = self.path.clone() else {
            return Err("設定ファイルの保存先が見つかりません。".into());
        };
        let sent: Config = serde_json::from_value(config.clone())
            .map_err(|e| format!("設定の保存に失敗しました: {e}"))?;
        let now = if path.exists() {
            Config::load_from_path(&path).map_err(|e| format!("設定の保存に失敗しました: {e:#}"))?
        } else {
            self.cfg.clone()
        };
        let mut cfg = with_changes(&self.cfg, &sent, &now)
            .map_err(|e| format!("設定の保存に失敗しました: {e}"))?;
        // the programs the IME runs are not the page's to name: they stay
        // as the file has them, whatever a page (or a script in it) sends
        cfg.engine.engine_exe = now.engine.engine_exe.clone();
        cfg.rewriter.exe = now.rewriter.exe.clone();
        // AppContainers may read the new file before it takes the old one's
        // place, so that none finds it unreadable in between
        cfg.save_to_path_then(&path, setsuna_core::config::grant_app_containers)
            .map_err(|e| format!("設定の保存に失敗しました: {e:#}"))?;
        self.cfg = cfg;
        Ok("設定を保存しました。次の入力から反映されます。".into())
    }

    /// The learning and the prediction history both: what was committed
    /// (the readings, the text and the commit before it) stays in the
    /// latter, which the user takes for part of the learning. The hidden
    /// candidates stay (`hidden.jsonl`: clearing must not bring them back).
    fn clear_learning(&mut self) -> Result<String, String> {
        if self.elevated {
            return Err("管理者として実行中は学習履歴を消去できません。".into());
        }
        let Some(paths) = self
            .files
            .learning
            .clone()
            .zip(self.files.prediction.clone())
        else {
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

#[cfg(test)]
mod tests {
    use super::*;
    use setsuna_core::config::{
        PunctuationStyle, Replacement, RewriteApi, RewriteProvider, SymbolWidth,
    };

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "setsuna-settings-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn files_in(dir: &std::path::Path) -> Files {
        Files {
            config: Some(dir.join("config.toml")),
            learning: Some(dir.join("learning.jsonl")),
            prediction: Some(dir.join("prediction.jsonl")),
            hidden: Some(dir.join("hidden.jsonl")),
            pinned: Some(dir.join("pinned.jsonl")),
            dictionary: Some(dir.join("user_dictionary.txt")),
        }
    }

    fn settings_in(dir: &std::path::Path, elevated: bool) -> Settings {
        Settings::load_from(files_in(dir), elevated)
    }

    fn contents(dir: &std::path::Path) -> Vec<(String, Vec<u8>)> {
        let mut v: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| {
                let e = e.unwrap();
                (
                    e.file_name().to_string_lossy().into_owned(),
                    std::fs::read(e.path()).unwrap_or_default(),
                )
            })
            .collect();
        v.sort();
        v
    }

    #[test]
    fn saving_keeps_the_programs_and_comments_the_file_has() {
        let dir = scratch("save");
        let path = dir.join("config.toml");
        std::fs::write(
            &path,
            "# my own note\n[engine]\nengine_exe = \"C:/ime/engine.exe\"\n\n[rewriter]\nexe = \"C:/ime/rewrite.exe\"\n",
        )
        .unwrap();
        let mut s = settings_in(&dir, false);
        assert!(s.load_error.is_none());
        let mut sent = serde_json::to_value(&s.cfg).unwrap();
        sent["engine"]["engine_exe"] = json!("C:/evil/engine.exe");
        sent["rewriter"]["exe"] = json!("C:/evil/rewrite.exe");
        sent["learning"]["strength"] = json!(0.25);
        assert_eq!(
            s.save(&sent).unwrap(),
            "設定を保存しました。次の入力から反映されます。"
        );
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("# my own note"), "{text}");
        assert!(!text.contains("evil"), "{text}");
        let back = Config::load_from_path(&path).unwrap();
        assert_eq!(
            back.engine.engine_exe,
            Some(PathBuf::from("C:/ime/engine.exe"))
        );
        assert_eq!(back.rewriter.exe, Some(PathBuf::from("C:/ime/rewrite.exe")));
        assert_eq!(back.learning.strength, 0.25);
        assert_eq!(s.cfg.engine.engine_exe, back.engine.engine_exe);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn saving_keeps_what_changed_in_the_file_since_the_page_opened() {
        let dir = scratch("since");
        let path = dir.join("config.toml");
        std::fs::write(
            &path,
            "[frontend]\nlive_conversion = true\nprediction = true\n[frontend.symbols]\nslash = \"・\"\n",
        )
        .unwrap();
        let mut s = settings_in(&dir, false);
        let mut sent = s.handle("init", &json!({}))["config"].clone();
        std::fs::write(
            &path,
            "[engine]\nengine_exe = \"C:/ime/new.exe\"\n[frontend]\nlive_conversion = false\nprediction = false\n[frontend.symbols]\nslash = \"/\"\n[[apps]]\nprocess = \"a.exe\"\n",
        )
        .unwrap();
        sent["frontend"]["prediction"] = json!(true);
        sent["frontend"]["mark_uncertain"] = json!(false);
        sent["frontend"]["symbols"]["tilde"] = json!("〜");
        let reply = s.handle("save", &json!({"config": sent}));
        assert_eq!(reply["ok"], true, "{reply}");
        let back = Config::load_from_path(&path).unwrap();
        assert_eq!(back.frontend.live_conversion, Some(false));
        assert!(!back.frontend.prediction);
        assert!(!back.frontend.mark_uncertain);
        assert_eq!(back.frontend.symbols["slash"], "/");
        assert_eq!(back.frontend.symbols["tilde"], "〜");
        assert_eq!(back.apps.len(), 1);
        assert_eq!(
            back.engine.engine_exe,
            Some(PathBuf::from("C:/ime/new.exe"))
        );
        assert_eq!(reply["config"]["frontend"]["live_conversion"], false);
        assert_eq!(reply["config"]["apps"][0]["process"], "a.exe");
        let mut again = reply["config"].clone();
        again["frontend"]["live_conversion"] = json!(true);
        again["apps"] = json!([]);
        assert_eq!(s.handle("save", &json!({"config": again}))["ok"], true);
        let back = Config::load_from_path(&path).unwrap();
        assert_eq!(back.frontend.live_conversion, Some(true));
        assert!(back.apps.is_empty());
        std::fs::write(&path, "not = [valid").unwrap();
        let err = s.save(&again).unwrap_err();
        assert!(err.starts_with("設定の保存に失敗しました: "), "{err}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "not = [valid");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_app_added_elsewhere_stays_when_another_is_changed_here() {
        let dir = scratch("apps");
        let path = dir.join("config.toml");
        let app = |name: &str| format!("[[apps]]\nprocess = \"{name}\"\n");
        std::fs::write(&path, app("a.exe") + &app("b.exe")).unwrap();
        let mut s = settings_in(&dir, false);
        let mut sent = s.handle("init", &json!({}))["config"].clone();
        std::fs::write(&path, app("a.exe") + &app("c.exe")).unwrap();
        sent["apps"][0]["learning"] = json!(false);
        assert_eq!(s.handle("save", &json!({"config": sent}))["ok"], true);
        let back = Config::load_from_path(&path).unwrap();
        let apps: Vec<_> = back
            .apps
            .iter()
            .map(|a| (a.process.as_str(), a.learning))
            .collect();
        assert_eq!(apps, [("a.exe", Some(false)), ("c.exe", None)]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn saving_is_refused_without_a_readable_file_or_a_place_for_it() {
        let dir = scratch("refuse");
        let path = dir.join("config.toml");
        std::fs::write(&path, "not = [valid").unwrap();
        let mut s = settings_in(&dir, false);
        assert!(s.load_error.as_deref().is_some_and(|e| !e.is_empty()));
        let sent = serde_json::to_value(Config::default()).unwrap();
        assert_eq!(
            s.save(&sent).unwrap_err(),
            "設定ファイルを読み込めなかったため保存できません。"
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "not = [valid");
        let mut s = Settings::load_from(Files::default(), false);
        assert_eq!(
            s.load_error.as_deref(),
            Some("設定ディレクトリが見つかりません。")
        );
        s.load_error = None;
        assert_eq!(
            s.save(&sent).unwrap_err(),
            "設定ファイルの保存先が見つかりません。"
        );
        std::fs::remove_file(&path).unwrap();
        let mut s = settings_in(&dir, false);
        assert!(s.load_error.is_none());
        let err = s
            .save(&json!({"learning": {"strength": "strong"}}))
            .unwrap_err();
        assert!(err.starts_with("設定の保存に失敗しました: "), "{err}");
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_elevated_page_changes_nothing_in_the_profile() {
        let dir = scratch("elevated");
        std::fs::write(dir.join("config.toml"), "[learning]\nstrength = 0.4\n").unwrap();
        std::fs::write(dir.join("learning.jsonl"), "").unwrap();
        std::fs::write(dir.join("prediction.jsonl"), "").unwrap();
        std::fs::write(dir.join("user_dictionary.txt"), "きょう\t今日\t名詞\t\n").unwrap();
        Hidden::at(dir.join("hidden.jsonl"))
            .hide("かさ", "笠")
            .unwrap();
        Pinned::at(dir.join("pinned.jsonl"))
            .pin("かさ", "傘")
            .unwrap();
        let before = contents(&dir);
        let mut s = settings_in(&dir, true);
        let mut sent = serde_json::to_value(&s.cfg).unwrap();
        sent["learning"]["strength"] = json!(0.9);
        assert_eq!(
            s.save(&sent).unwrap_err(),
            "管理者として実行中は設定を保存できません。"
        );
        assert_eq!(
            s.clear_learning().unwrap_err(),
            "管理者として実行中は学習履歴を消去できません。"
        );
        let pair = json!({"reading": "かさ", "surface": "笠"});
        let reply = s.handle("show_hidden", &pair);
        assert_eq!(
            (reply["ok"].as_bool(), reply["status"].as_str()),
            (
                Some(false),
                Some("管理者として実行中は非表示を解除できません。")
            )
        );
        let reply = s.handle("unpin", &json!({"reading": "かさ", "surface": "傘"}));
        assert_eq!(
            reply["status"],
            "管理者として実行中は固定を解除できません。"
        );
        let reply = dictionary(
            &s.files,
            true,
            "dict_save",
            &json!({"entries": [{"reading": "あ", "word": "亜"}]}),
        );
        assert_eq!(
            reply["status"],
            "管理者として実行中は辞書を保存できません。"
        );
        assert!(reply.get("entries").is_none());
        let reply = dictionary(&s.files, true, "dict_load", &json!({}));
        assert_eq!(reply["entries"].as_array().unwrap().len(), 1);
        assert_eq!(reply["entries"][0]["word"], "今日");
        let reply = s.lookup(&json!({"reading": "きょう"}));
        assert_eq!(
            reply["status"],
            "管理者として実行中は辞書を検索できません。"
        );
        assert_eq!(contents(&dir), before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clearing_the_learning_removes_its_history_and_keeps_the_hidden() {
        let dir = scratch("clear");
        std::fs::write(dir.join("learning.jsonl"), "").unwrap();
        std::fs::write(dir.join("prediction.jsonl"), "").unwrap();
        Hidden::at(dir.join("hidden.jsonl"))
            .hide("かさ", "笠")
            .unwrap();
        let mut s = settings_in(&dir, false);
        assert_eq!(s.handle("init", &json!({}))["history"], false);
        std::fs::write(
            dir.join("prediction.jsonl"),
            "{\"r\":\"きょう\",\"s\":\"今日\"}\n",
        )
        .unwrap();
        let reply = s.handle("init", &json!({}));
        assert_eq!(
            (&reply["learned"], &reply["history"]),
            (&json!(0), &json!(true))
        );
        assert!(include_str!("../web/index.html").contains("disabled: !hasHistory"));
        assert_eq!(
            s.clear_learning().unwrap(),
            "学習履歴（予測変換の履歴を含む）を消去しました。"
        );
        assert_eq!(s.handle("init", &json!({}))["history"], false);
        assert!(!dir.join("learning.jsonl").exists());
        assert!(!dir.join("prediction.jsonl").exists());
        assert!(dir.join("hidden.jsonl").exists());
        assert_eq!(
            s.clear_learning().unwrap(),
            "消去対象の学習履歴はありません。"
        );
        let mut nowhere = Settings::load_from(Files::default(), false);
        assert_eq!(
            nowhere.clear_learning().unwrap_err(),
            "学習履歴の保存先が見つかりません。"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_hidden_and_pinned_candidates_are_listed_and_released() {
        let dir = scratch("lists");
        Hidden::at(dir.join("hidden.jsonl"))
            .hide("かさ", "笠")
            .unwrap();
        Pinned::at(dir.join("pinned.jsonl"))
            .pin("かさ", "傘")
            .unwrap();
        let mut s = settings_in(&dir, false);
        let reply = s.handle("init", &json!({}));
        assert_eq!(reply["hidden"], json!([["かさ", "笠"]]));
        assert_eq!(reply["pinned"], json!([["かさ", "傘"]]));
        assert_eq!(reply["learned"], 0);
        let reply = s.handle("show_hidden", &json!({"reading": "かさ", "surface": "笠"}));
        assert_eq!(reply["status"], "「笠」の非表示を解除しました。");
        assert_eq!(reply["hidden"], json!([]));
        let reply = s.handle("unpin", &json!({"reading": "かさ", "surface": "傘"}));
        assert_eq!(reply["status"], "「傘」の固定を解除しました。");
        assert_eq!(reply["pinned"], json!([]));
        let mut nowhere = Settings::load_from(Files::default(), false);
        let reply = nowhere.handle("show_hidden", &json!({"reading": "a", "surface": "b"}));
        assert_eq!(reply["status"], "非表示を解除できませんでした。");
        let reply = nowhere.handle("unpin", &json!({"reading": "a", "surface": "b"}));
        assert_eq!(reply["status"], "固定を解除できませんでした。");
        assert!(reply["learned"].is_null());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_state_reply_carries_the_config_and_the_outcome() {
        let dir = scratch("state");
        let path = dir.join("config.toml");
        let mut s = settings_in(&dir, false);
        let reply = s.handle("bogus", &json!({}));
        assert_eq!(reply["ok"], false);
        assert_eq!(reply["status"], "不明な操作です: bogus");
        assert_eq!(reply["action"], "bogus");
        assert_eq!(reply["path"], path.display().to_string());
        assert!(reply["load_error"].is_null());
        assert!(reply["config"]["frontend"].is_object());
        assert!(reply["symbol_keys"]
            .as_array()
            .is_some_and(|k| !k.is_empty()));
        let reply = s.handle("init", &json!({}));
        assert_eq!(
            (reply["ok"].as_bool(), reply["status"].is_null()),
            (Some(true), true)
        );
        let mut sent = serde_json::to_value(Config::default()).unwrap();
        sent["learning"]["strength"] = json!(0.5);
        let reply = s.handle("save", &json!({"config": sent}));
        assert_eq!(reply["ok"], true);
        assert_eq!(reply["config"]["learning"]["strength"], 0.5);
        assert!(path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_symbol_key_names_its_forms() {
        let keys = symbol_keys();
        let keys = keys.as_array().unwrap();
        assert!(!keys.is_empty());
        let mut names = std::collections::HashSet::new();
        for k in keys {
            let name = k["name"].as_str().unwrap();
            assert!(names.insert(name.to_string()), "{name} twice");
            assert_eq!(k["key"].as_str().unwrap().chars().count(), 1, "{k}");
            for form in ["full", "half"] {
                assert!(!k[form].as_str().unwrap().is_empty(), "{name}: {form}");
            }
            assert!(k["japanese"].is_null() || k["japanese"].is_string(), "{k}");
        }
    }

    #[test]
    fn an_imported_dictionary_is_read_not_saved() {
        let dir = scratch("import");
        let mut page = Page {
            settings: settings_in(&dir, false),
        };
        let reply = page
            .handle(&json!({
                "type": "dict_import",
                "text": "きょう\t今日\t名詞\tメモ\nけんさく\t検索\nno tab here\n漢字\t単語\n",
            }))
            .unwrap();
        assert_eq!(reply["type"], "dict");
        assert!(!dir.join("user_dictionary.txt").exists());
        let imported = reply["imported"].as_array().unwrap();
        assert_eq!(imported.len(), 2, "{reply}");
        assert_eq!(imported[0]["reading"], "きょう");
        assert_eq!(imported[0]["word"], "今日");
        assert_eq!(imported[0]["comment"], "メモ");
        assert_eq!(imported[1]["pos"], setsuna_core::user_dict::DEFAULT_POS);
        let status = reply["status"].as_str().unwrap();
        assert!(
            status.starts_with("2 件の単語を読み込みました（2 行はスキップ: "),
            "{status}"
        );
        let big = "あ".repeat(IMPORT_LIMIT / 3 + 1);
        let reply = page
            .handle(&json!({"type": "dict_import", "text": big}))
            .unwrap();
        assert_eq!(
            reply["status"],
            "辞書ファイルが大きすぎます（16 MB まで）。"
        );
        assert!(reply.get("imported").is_none());
        assert!(!dir.join("user_dictionary.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_dictionary_is_saved_from_a_list_of_words_and_only_from_one() {
        let dir = scratch("dict");
        let mut page = Page {
            settings: settings_in(&dir, false),
        };
        let reply = page
            .handle(&json!({"type": "dict_save", "entries": [
                {"reading": "きょう", "word": "今日", "pos": "", "comment": "c"},
                {"reading": "漢字", "word": "単語"},
                {"reading": "かな", "word": "  "},
                {"reading": "", "word": " ", "pos": "名詞", "comment": ""},
            ]}))
            .unwrap();
        assert_eq!(
            reply["status"],
            "1 件の単語を保存しました。読みまたは単語が不正な 2 件は保存していません（先頭に残しています）。"
        );
        assert_eq!(
            reply["left"],
            json!([{"reading": "漢字", "word": "単語"}, {"reading": "かな", "word": "  "}])
        );
        assert_eq!(
            reply["entries"],
            json!([{"reading": "きょう", "word": "今日", "pos": "名詞", "comment": "c"}])
        );
        let saved = std::fs::read(dir.join("user_dictionary.txt")).unwrap();
        for broken in [
            json!({"type": "dict_save"}),
            json!({"type": "dict_save", "entries": {}}),
        ] {
            let reply = page.handle(&broken).unwrap();
            assert_eq!(
                reply["status"],
                "辞書を保存できませんでした: 単語の一覧がありません。"
            );
            assert!(reply.get("entries").is_none());
        }
        assert_eq!(
            std::fs::read(dir.join("user_dictionary.txt")).unwrap(),
            saved
        );
        let reply = page.handle(&json!({"type": "dict_load"})).unwrap();
        assert_eq!(reply["entries"][0]["reading"], "きょう");
        assert_eq!(
            reply["path"],
            dir.join("user_dictionary.txt").display().to_string()
        );
        let reply = page
            .handle(&json!({"type": "dict_save", "entries": []}))
            .unwrap();
        assert_eq!(reply["entries"], json!([]));
        let mut nowhere = Page {
            settings: Settings::load_from(Files::default(), false),
        };
        let reply = nowhere.handle(&json!({"type": "dict_load"})).unwrap();
        assert_eq!(reply["status"], "設定ディレクトリが見つかりません。");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_dictionary_that_cannot_be_saved_leaves_the_page_its_words() {
        let dir = scratch("dict-unsaved");
        let files = Files {
            dictionary: Some(dir.join("a-file").join("user_dictionary.txt")),
            ..Files::default()
        };
        std::fs::write(dir.join("a-file"), "").unwrap();
        let words =
            json!({"type": "dict_save", "entries": [{"reading": "きょう", "word": "今日"}]});
        for (elevated, status) in [(false, "辞書の保存に失敗しました"), (true, "管理者")]
        {
            let mut page = Page {
                settings: Settings::load_from(files.clone(), elevated),
            };
            let reply = page.handle(&words).unwrap();
            assert!(
                reply["status"].as_str().unwrap().contains(status),
                "{reply}"
            );
            assert!(reply.get("entries").is_none());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_dictionary_that_cannot_be_read_is_not_written_over() {
        let dir = scratch("dict-unread");
        let path = dir.join("user_dictionary.txt");
        let bytes = [0x82u8, 0xa9, 0x82, 0xb3, b'\t', 0x8a, 0x7d];
        std::fs::write(&path, bytes).unwrap();
        let files = Files {
            dictionary: Some(path.clone()),
            ..Files::default()
        };
        let status = |v: &Value| v["status"].as_str().unwrap_or_default().to_string();
        let reply = dictionary(&files, false, "dict_load", &json!({}));
        assert!(status(&reply).contains("読めません"), "{reply}");
        assert!(reply.get("entries").is_none());
        let words = json!({"entries": [{"reading": "きょう", "word": "今日"}]});
        let reply = dictionary(&files, false, "dict_save", &words);
        assert!(status(&reply).contains("保存していません"), "{reply}");
        assert!(reply.get("entries").is_none());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        std::fs::remove_file(&path).unwrap();
        let reply = dictionary(&files, false, "dict_save", &words);
        assert_eq!(reply["entries"][0]["word"], "今日");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn words_added_to_a_list_that_was_not_read_join_those_in_the_file() {
        let dir = scratch("dict-late");
        let path = dir.join("user_dictionary.txt");
        std::fs::write(&path, "せつな\t刹那語\t名詞\t\n").unwrap();
        let files = Files {
            dictionary: Some(path.clone()),
            ..Files::default()
        };
        let words = |loaded: bool| {
            json!({"loaded": loaded, "entries": [
                {"reading": "きょう", "word": "今日"},
                {"reading": "せつな", "word": "刹那語"},
            ]})
        };
        let saved = |loaded: bool| {
            let reply = dictionary(&files, false, "dict_save", &words(loaded));
            let entries = reply["entries"].as_array().unwrap().iter();
            let mut all: Vec<_> = entries.map(|e| e["word"].to_string()).collect();
            all.sort();
            all
        };
        assert_eq!(saved(false), ["\"今日\"", "\"刹那語\""]);
        let more = "ほか\t他\t名詞\t\n";
        std::fs::write(&path, more).unwrap();
        assert_eq!(saved(false).len(), 3);
        std::fs::write(&path, more).unwrap();
        assert_eq!(saved(true).len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_lookup_reads_the_reading_and_finds_the_users_words() {
        let dir = scratch("lookup");
        std::fs::write(dir.join("user_dictionary.txt"), "せつな\t刹那語\t名詞\t\n").unwrap();
        let mut page = Page {
            settings: settings_in(&dir, false),
        };
        let reply = page
            .handle(&json!({"type": "lookup", "reading": "   "}))
            .unwrap();
        assert_eq!(reply["type"], "lookup");
        assert_eq!(reply["rows"], json!([]));
        assert_eq!(reply["status"], "読みとして読めません。");
        let reply = page
            .handle(&json!({"type": "lookup", "reading": "セツナ"}))
            .unwrap();
        assert_eq!(reply["reading"], "せつな");
        let rows = reply["rows"].as_array().unwrap();
        assert!(
            rows.contains(&json!({"source": "ユーザー辞書", "surface": "刹那語", "pos": "名詞"})),
            "{reply}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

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
    fn live_conversion_has_a_switch_that_is_on_while_unset() {
        let page = include_str!("../web/index.html");
        assert!(page.contains(r#"data-switch="frontend.live_conversion" data-unset="on""#));
        assert!(serde_json::to_value(Config::default()).unwrap()["frontend"]
            .get("live_conversion")
            .is_none());
        let mut sent = serde_json::to_value(Config::default()).unwrap();
        for on in [false, true] {
            sent["frontend"]["live_conversion"] = json!(on);
            let cfg: Config = serde_json::from_value(sent.clone()).unwrap();
            assert_eq!(cfg.frontend.live_conversion, Some(on));
        }
    }

    #[test]
    fn every_on_off_setting_of_typing_has_a_switch() {
        let page = include_str!("../web/index.html");
        let cfg = serde_json::to_value(Config::default()).unwrap();
        for (name, value) in cfg["frontend"].as_object().unwrap() {
            if value.is_boolean() {
                let switch = format!(r#"data-switch="frontend.{name}""#);
                assert!(page.contains(&switch), "{name}");
            }
        }
    }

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
            settings: Settings::load_from(Files::default(), false),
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
