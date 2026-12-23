//! Runtime configuration loaded from `<config_dir>/config.toml`
//! (`%APPDATA%\setsuna-ime` on Windows, `~/.config/setsuna-ime` on Linux).

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub engine: EngineCfg,
    pub ui: UiCfg,
    pub frontend: FrontendCfg,
    pub learning: LearningCfg,
    #[serde(default, skip_serializing)]
    pub rerank: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub ngram: serde::de::IgnoredAny,
    pub lexicon: LexiconCfg,
    pub rewriter: RewriterCfg,
    /// `[diagnostics]`, written only when something in it is on.
    #[serde(skip_serializing_if = "DiagnosticsCfg::is_off")]
    pub diagnostics: DiagnosticsCfg,
    /// Settings for one application each (`[[apps]]`), over the others.
    pub apps: Vec<AppCfg>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            engine: EngineCfg::default(),
            ui: UiCfg::default(),
            frontend: FrontendCfg::default(),
            learning: LearningCfg::default(),
            rerank: serde::de::IgnoredAny,
            ngram: serde::de::IgnoredAny,
            lexicon: LexiconCfg::default(),
            rewriter: RewriterCfg::default(),
            diagnostics: DiagnosticsCfg::default(),
            apps: Vec::new(),
        }
    }
}

/// How the IME starts in an application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AppStart {
    /// As the thread's on / off state says.
    #[default]
    Keep,
    /// On (hiragana).
    On,
    /// Off (direct input: a game, a terminal).
    Off,
}

/// One application's settings (`[[apps]]`): its process (the executable's
/// name, `code.exe`; case and `.exe` do not matter) and what it changes.
/// An unset field keeps the setting of the rest of the config.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AppCfg {
    pub process: String,
    pub start: AppStart,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live_conversion: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub learning: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rewrite: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mixed_input: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prediction: Option<bool>,
}

impl AppCfg {
    /// Whether this entry is the application `process` (a path or a name).
    pub fn matches(&self, process: &str) -> bool {
        let stem = |s: &str| {
            let name = s
                .rsplit(['\\', '/'])
                .next()
                .unwrap_or(s)
                .to_ascii_lowercase();
            name.strip_suffix(".exe")
                .map(str::to_string)
                .unwrap_or(name)
        };
        !self.process.trim().is_empty() && stem(self.process.trim()) == stem(process)
    }
}

/// Whether this process runs elevated (Windows: an administrator's full
/// token): it then takes no file the IME runs or loads from what the
/// user's other processes can change (config.toml, the environment), only
/// from the installer's list beside the IME (`Config::with_installed_files`).
pub fn process_is_elevated() -> bool {
    #[cfg(windows)]
    {
        static ELEVATED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ELEVATED.get_or_init(|| setsuna_pipe::win::is_elevated().unwrap_or(true))
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Whether environment variable `key` may name a file a helper loads or
/// writes (`SETSUNA_*`, which the user's environment may set).
fn names_files(key: &std::ffi::OsStr) -> bool {
    key.to_string_lossy()
        .to_ascii_uppercase()
        .starts_with("SETSUNA_")
}

/// The directories an app names for itself (Android: under its files
/// directory), which [`config_dir`] and the log
/// (`diagnostics::log_path`) take over the environment's, and helpers get
/// as theirs ([`scrub_env`]).
#[derive(Debug)]
pub struct AppDirs {
    /// What `XDG_CONFIG_HOME` would be: `setsuna-ime` in it holds config.toml.
    pub config_home: PathBuf,
    /// What `XDG_STATE_HOME` would be: `setsuna-ime` in it holds the logs.
    pub state_home: PathBuf,
    /// `HOME` for a helper when the environment has none.
    pub home: PathBuf,
}

static APP_DIRS: std::sync::OnceLock<AppDirs> = std::sync::OnceLock::new();

/// Name the app's directories, once (a later call, as from another thread
/// of the same app, changes nothing). In place of setting the environment,
/// which another thread may be reading (C code's `getenv` takes no lock).
pub fn set_app_dirs(dirs: AppDirs) {
    let _ = APP_DIRS.set(dirs);
}

/// [`set_app_dirs`]'s.
pub fn app_dirs() -> Option<&'static AppDirs> {
    APP_DIRS.get()
}

/// A helper process's environment: the app's directories where it named
/// them ([`set_app_dirs`]), and in an elevated process without the
/// variables that name files it would load or write ([`names_files`]).
pub fn scrub_env(cmd: &mut std::process::Command) {
    if let Some(dirs) = app_dirs() {
        cmd.env("XDG_CONFIG_HOME", &dirs.config_home);
        cmd.env("XDG_STATE_HOME", &dirs.state_home);
        if std::env::var_os("HOME").is_none_or(|h| h.is_empty()) {
            cmd.env("HOME", &dirs.home);
        }
    }
    if !process_is_elevated() {
        return;
    }
    for (key, _) in std::env::vars_os() {
        if names_files(&key) {
            cmd.env_remove(&key);
        }
    }
}

/// The environment of a helper started on its own (the shared servers):
/// [`scrub_env`]'s, none (this process's) when not elevated.
pub fn helper_env() -> Option<Vec<(std::ffi::OsString, std::ffi::OsString)>> {
    process_is_elevated().then(|| {
        std::env::vars_os()
            .filter(|(key, _)| !names_files(key))
            .collect()
    })
}

impl Config {
    /// This config with the files the IME runs or loads (executables,
    /// libraries, models, dictionaries; not the user's own data) as
    /// `installed` names them: for an elevated process, `installed` being
    /// the installer's list beside the IME, which only administrators can
    /// write. The engine's files are always the installed ones; an optional feature (the analyzer, mixed input, the
    /// dictionaries) stays as this config turns it
    /// on or off, on with the installed file or off when none is installed.
    pub fn with_installed_files(mut self, installed: &Config) -> Config {
        fn on<T: Clone>(mine: &mut Option<T>, theirs: &Option<T>, off: impl Fn(&T) -> bool) {
            if !mine.as_ref().is_some_and(off) {
                *mine = theirs.clone();
            }
        }
        // "" is the feature turned off, which stays off
        let empty = |s: &String| s.is_empty();
        let no_path = |p: &PathBuf| p.as_os_str().is_empty();
        let (e, i) = (&mut self.engine, &installed.engine);
        e.model_manifest = i.model_manifest.clone();
        e.engine_exe = i.engine_exe.clone();
        on(&mut e.analyzer_manifest, &i.analyzer_manifest, no_path);
        on(&mut e.corrector_manifest, &i.corrector_manifest, no_path);
        on(&mut e.reranker_manifest, &i.reranker_manifest, no_path);
        on(&mut e.translator_manifest, &i.translator_manifest, no_path);
        let (f, i) = (&mut self.frontend, &installed.frontend);
        // a built-in romaji table by its name; a file is the installer's
        // (one the user names could be a share's path, a device, a file
        // only an administrator should read)
        if !crate::romaji_table::is_builtin(&f.romaji_table) {
            f.romaji_table = i.romaji_table.clone();
        }
        on(
            &mut f.symbol_dictionary_file,
            &i.symbol_dictionary_file,
            empty,
        );
        // "" is mixed input turned off
        on(&mut f.mixed_model, &i.mixed_model, empty);
        on(&mut f.name_dictionary_file, &i.name_dictionary_file, empty);
        f.external_dictionaries = i.external_dictionaries.clone();
        on(&mut self.lexicon.file, &installed.lexicon.file, empty);
        self.rewriter.exe = installed.rewriter.exe.clone();
        self
    }

    pub fn with_install(mut self, installed: &Config) -> Config {
        fn fill<T: Clone>(mine: &mut Option<T>, theirs: &Option<T>) {
            if mine.is_none() {
                *mine = theirs.clone();
            }
        }
        let (e, i) = (&mut self.engine, &installed.engine);
        fill(&mut e.model_manifest, &i.model_manifest);
        fill(&mut e.engine_exe, &i.engine_exe);
        fill(&mut e.analyzer_manifest, &i.analyzer_manifest);
        fill(&mut e.corrector_manifest, &i.corrector_manifest);
        fill(&mut e.reranker_manifest, &i.reranker_manifest);
        fill(&mut e.translator_manifest, &i.translator_manifest);
        let (f, i) = (&mut self.frontend, &installed.frontend);
        fill(&mut f.mixed_model, &i.mixed_model);
        fill(&mut f.name_dictionary_file, &i.name_dictionary_file);
        fill(&mut self.lexicon.file, &installed.lexicon.file);
        fill(&mut self.rewriter.exe, &installed.rewriter.exe);
        self
    }

    pub fn installed_in(dir: &Path) -> Config {
        Config::load_from_path(&dir.join(INSTALLED_TOML)).unwrap_or_default()
    }

    pub fn load_with_install() -> Config {
        let installed = install_dir().map_or_else(Config::default, |d| Config::installed_in(&d));
        Config::load_default().with_install(&installed)
    }

    pub fn switch_off(&mut self) {
        let (e, f) = (&mut self.engine, &mut self.frontend);
        if !f.mixed_input {
            f.mixed_model = Some(String::new());
        }
        if !e.translator {
            e.translator_manifest = Some(PathBuf::new());
            f.translate_keys.clear();
        }
        if !e.analyzer {
            e.analyzer_manifest = Some(PathBuf::new());
        }
        if !e.corrector {
            e.corrector_manifest = Some(PathBuf::new());
        }
        if !e.reranker {
            e.reranker_manifest = Some(PathBuf::new());
        }
    }

    /// This config as the application `process` uses it: its `[[apps]]`
    /// entry's settings over the rest, and the entry itself.
    pub fn for_app(&self, process: &str) -> (Config, Option<AppCfg>) {
        let mut cfg = self.clone();
        cfg.switch_off();
        let settings = AppCfg {
            process: "setsuna-settings".to_string(),
            ..AppCfg::default()
        };
        if settings.matches(process) {
            cfg.frontend.live_conversion = Some(false);
        }
        let Some(app) = self.apps.iter().find(|a| a.matches(process)).cloned() else {
            return (cfg, None);
        };
        if let Some(v) = app.live_conversion {
            cfg.frontend.live_conversion = Some(v);
        }
        if let Some(v) = app.learning {
            cfg.learning.enabled = v;
        }
        if let Some(v) = app.rewrite {
            cfg.rewriter.enabled = v;
        }
        if app.mixed_input == Some(false) {
            // empty is off
            cfg.frontend.mixed_model = Some(String::new());
        }
        if let Some(v) = app.prediction {
            cfg.frontend.prediction = v;
        }
        (cfg, Some(app))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineCfg {
    pub model_manifest: Option<PathBuf>,
    pub engine_exe: Option<PathBuf>,
    #[serde(default, skip_serializing)]
    pub model_dir: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub ort_dylib: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub beam_width: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub top_k: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub top_k_per_step: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub max_context: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub symbol_split: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub symbol_token: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub digit_split: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub vocab_blacklist: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub emit_frames: serde::de::IgnoredAny,
    /// Analyzer manifest the engine loads (`--analyzer`): segment editing
    /// cuts a conversion by its words (`bunsetsu`). Empty = none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub analyzer_manifest: Option<PathBuf>,
    /// A reading corrector's manifest the engine runs before each
    /// conversion (`--corrector`): a reading with a slip is converted as the
    /// corrector reads it, the reading as typed offered too. Empty = none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corrector_manifest: Option<PathBuf>,
    /// Optional standalone Stage-2 neural reranker manifest (`--reranker`). Empty = none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reranker_manifest: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translator_manifest: Option<PathBuf>,
    /// How much surer of its reading than of the one typed the reading
    /// corrector must be for its reading to be converted first
    /// (`--corrector-threshold`: log P(corrected) - log P(as typed), in
    /// nats). Lower, and more slips come out corrected, and more readings
    /// typed right are rewritten too. Unset: [`DEFAULT_CORRECTOR_THRESHOLD`]
    /// whenever a corrector is configured (not its manifest's own
    /// `decode_defaults.corrector_threshold`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corrector_threshold: Option<f32>,
    pub analyzer: bool,
    pub corrector: bool,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub reranker: bool,
    pub translator: bool,
    pub context_reading: bool,
    pub context_chars: usize,
    pub context_reading_max: usize,
    pub translate_by_sentence: bool,
    pub analyzer_idle_secs: u64,
    pub translator_idle_secs: u64,
}

impl Default for EngineCfg {
    fn default() -> Self {
        Self {
            model_manifest: None,
            engine_exe: None,
            model_dir: Default::default(),
            ort_dylib: Default::default(),
            beam_width: Default::default(),
            top_k: Default::default(),
            top_k_per_step: Default::default(),
            max_context: Default::default(),
            symbol_split: Default::default(),
            symbol_token: Default::default(),
            digit_split: Default::default(),
            vocab_blacklist: Default::default(),
            emit_frames: Default::default(),
            analyzer_manifest: None,
            corrector_manifest: None,
            reranker_manifest: None,
            translator_manifest: None,
            corrector_threshold: None,
            analyzer: true,
            corrector: true,
            reranker: true,
            translator: true,
            context_reading: true,
            context_chars: DEFAULT_CONTEXT_CHARS,
            context_reading_max: DEFAULT_CONTEXT_READING_MAX,
            translate_by_sentence: true,
            analyzer_idle_secs: DEFAULT_ANALYZER_IDLE_SECS,
            translator_idle_secs: DEFAULT_TRANSLATOR_IDLE_SECS,
        }
    }
}

pub const DEFAULT_CONTEXT_CHARS: usize = 32;
pub const DEFAULT_CONTEXT_READING_MAX: usize = 24;
pub const DEFAULT_ANALYZER_IDLE_SECS: u64 = 120;
pub const DEFAULT_TRANSLATOR_IDLE_SECS: u64 = 300;

/// The reading corrector's threshold where config.toml sets none: 4 nats, by
/// a sweep of Cymbidium-v1.2-class models with their corrector (top 1 of
/// typed slips up 9 to 13 points against the corrector's own 11.6, at most 2
/// of a set typed right lost).
pub const DEFAULT_CORRECTOR_THRESHOLD: f32 = 4.0;

pub const PAGE_SIZE: usize = 10;

pub const INSTALLED_TOML: &str = "installed.toml";

pub fn install_dir() -> Option<PathBuf> {
    if cfg!(windows) {
        std::env::var_os("ProgramFiles").map(|p| PathBuf::from(p).join("setsuna-ime"))
    } else if cfg!(target_os = "linux") {
        Some(PathBuf::from("/usr/lib/setsuna-ime"))
    } else {
        None
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UiCfg {
    pub candidate_window: CandidateWindowCfg,
}

impl Default for UiCfg {
    fn default() -> Self {
        Self {
            candidate_window: CandidateWindowCfg::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CandidateWindowCfg {
    /// `auto` (`setsuna` or `setsuna-dark` as Windows' app mode is light or
    /// dark), `setsuna` (light panel, amber-to-violet accent), or
    /// `setsuna-dark`.
    pub theme: String,
    /// The window's size, in percent (80-200).
    pub size_percent: u32,
    /// The panel's corner radius at 96 DPI (0-24).
    pub corner_radius: u32,
    /// The window's opacity, in percent (20-100).
    pub opacity_percent: u32,
    /// The candidates' font weight (100-900: 400 normal, 700 bold).
    pub font_weight: u32,
    /// Candidate text size in pixels at 96 DPI.
    pub font_pt: u32,
    #[serde(default, skip_serializing)]
    pub font_face: serde::de::IgnoredAny,
    pub page_size: usize,
    #[serde(default, skip_serializing)]
    pub highlight_color: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub highlight_text_color: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub bg_color: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub border_color: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub footer_color: serde::de::IgnoredAny,
}

impl CandidateWindowCfg {
    pub fn page(&self) -> usize {
        self.page_size.clamp(1, PAGE_SIZE)
    }
}

impl Default for CandidateWindowCfg {
    fn default() -> Self {
        Self {
            theme: "auto".to_string(),
            size_percent: 100,
            corner_radius: 12,
            opacity_percent: 100,
            font_weight: 400,
            font_pt: 16,
            font_face: Default::default(),
            page_size: PAGE_SIZE,
            highlight_color: Default::default(),
            highlight_text_color: Default::default(),
            bg_color: Default::default(),
            border_color: Default::default(),
            footer_color: Default::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FrontendCfg {
    pub live_min_dispatch_chars: usize,
    #[serde(default, skip_serializing)]
    pub force_convert_on_space: serde::de::IgnoredAny,
    /// Virtual-key symbol outputs keyed by stable names such as
    /// `slash`, `left_bracket`, `shift_8`. Values are inserted into the
    /// composing buffer exactly as written.
    pub symbols: BTreeMap<String, String>,
    /// Width of the symbols typed into a reading, in the candidates: the
    /// engine sees the reading NFKC-normalized, so a typed `（` comes back as
    /// `(`; `as_typed` restores what was typed, `full` / `half` force a width,
    /// `auto` picks the width of digits, letters and symbols from the text
    /// before the caret (`postprocess::auto_width`).
    pub symbol_width: SymbolWidth,
    /// Touten / kuten style of the candidates (`、。` / `，．` / …).
    /// `as_is` leaves them as the engine wrote them.
    pub punctuation: PunctuationStyle,
    /// Write every middle-dot variant (`･` `·` `‧` `⋅` `∙`) as `・`.
    pub normalize_middle_dot: bool,
    /// Literal replacements applied to every candidate, in order, after the
    /// rules above.
    pub replacements: Vec<Replacement>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub external_dictionaries: Vec<ExternalDictCfg>,
    /// Drop candidates with a symbol (punctuation, brackets, …) the reading
    /// does not have (`postprocess::drop_untyped_symbols`).
    pub drop_untyped_symbols: bool,
    /// Offer symbols for readings that name them (やじるし -> →, `symbol_dict`).
    pub symbol_dictionary: bool,
    /// A larger symbol dictionary merged into the built-in one: JSON lines
    /// with `reading` and `symbol` (the distributed symbol dictionary).
    /// Unset: the built-in table only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol_dictionary_file: Option<String>,
    /// Generate dates and times from readings such as きょう / いま /
    /// らいしゅう / すいようび / 1じかんご, using the local clock.
    pub date_time_candidates: bool,
    /// Number candidates (`numbers`): the forms of digits (1,234, 千二百
    /// 三十四, 12:34), numbers read in kana, era years, calculations
    /// (`1+2=`), `U+3042`.
    pub number_candidates: bool,
    /// Emoji and kaomoji candidates (`emoji`): にこにこ -> 😊 …, えもじ /
    /// かおもじ list them all.
    pub emoji_candidates: bool,
    /// Prediction from what was committed (`predict`): ↓ while typing a
    /// reading's start opens the longer conversions committed for it (no
    /// window comes up by itself).
    pub prediction: bool,
    /// The romaji table: "standard" (built in), a preset of `romaji_table`
    /// (azik, shingetsu, kana_jis...) or the path of a Mozc format table.
    pub romaji_table: String,
    /// Typo correction (`typo`): where a letter reads as no kana, the
    /// reading one edit away (a neighbouring key, a key too many, two keys
    /// swapped) is converted too, its candidates after the first ones; ず
    /// and づ as the mixed model's kana model reads them (つずく is
    /// converted as つづく, the reading typed too); with mixed input, a
    /// Shift released a key late after capitals (IMENo) read as romaji, the
    /// reading converted next to the one typed (IMEの).
    pub typo_correction: bool,
    /// `/`, `$` or `@` typed at a line's start or after a space, and the
    /// name after it, go to the app as typed (an AI agent's `/command`,
    /// `$skill`, `@file`, whose completion the app offers). Only where the
    /// text before the caret can be read.
    pub pass_through_commands: bool,
    #[serde(default, skip_serializing)]
    pub full_width_space: serde::de::IgnoredAny,
    /// Space converts the sentence typed and opens the list of its last
    /// segment (文節) only, the segments before it kept as converted: Space
    /// again steps through that segment's candidates, ← / → move to another.
    /// False: the list of the whole sentence.
    pub space_converts_last_segment: bool,
    #[serde(default, skip_serializing)]
    pub live_noun_end_penalty: serde::de::IgnoredAny,
    /// While typing, show the conversion in the text (true) or keep the
    /// typed kana there and list the conversions in a suggestion window
    /// (false, as Mozc does). Unset: true on every frontend.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live_conversion: Option<bool>,
    #[serde(default, skip_serializing)]
    pub backspace_deletes_shown: serde::de::IgnoredAny,
    #[serde(default, skip_serializing)]
    pub escape_to_kana: serde::de::IgnoredAny,
    pub mark_uncertain: bool,
    pub end_hold_ms: u64,
    pub start_hold_ms: u64,
    #[serde(default, skip_serializing)]
    pub preedit_cursor_at_start: serde::de::IgnoredAny,
    /// Directory of the mixed-input model (`setsuna_core::mixed`): English
    /// words typed among the romaji stay as typed, Shift+letter types into
    /// the composition. Empty: every letter is romaji.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mixed_model: Option<String>,
    /// With `mixed_model`: names (`<name>\t<weight>[\tcommon]` lines) over
    /// those Setsuna carries (`data/names.tsv`), a name of this file first.
    /// Their names count as English words, and one typed in lowercase takes
    /// its case as `name_case` says (github -> GitHub). Unset: the carried
    /// names only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name_dictionary_file: Option<String>,
    /// What English typed in lowercase takes its case: the names of the
    /// names dictionary, and acronyms.
    pub name_case: NameCase,
    /// An English sentence (two words or more, with `mixed_model`) starts
    /// with a capital and `i` is `I`; the `.` `,` `!` `?` right after an
    /// English word stay as typed in a sentence with no Japanese
    /// (`mixed::english_after`).
    pub sentence_case: bool,
    /// Keys that turn the IME on or off (Windows): a key name with
    /// `Ctrl+` / `Shift+` / `Alt+` / `Win+` before it, such as `Zenkaku`
    /// (半角/全角), `Alt+\``, `Henkan`, `Muhenkan`, `Ctrl+Space`. Ctrl+Space
    /// is not in by default: it is a shortcut of many apps. On Linux a
    /// bare `` ` `` is in ([`default_toggle_keys`]).
    pub toggle_keys: Vec<String>,
    /// Keys that only turn it on (`ImeOn`: VK_IME_ON, which some keyboards
    /// send).
    pub on_keys: Vec<String>,
    /// Keys that only turn it off (`ImeOff`: VK_IME_OFF).
    pub off_keys: Vec<String>,
    pub translate_keys: Vec<String>,
    pub translate_ahead_ms: u64,
    pub translate_wait_ms: u64,
    pub mixed_input: bool,
    /// Detect URLs (`http://`, `https://`), file paths (`/…`, `./…`, `../…`,
    /// `C:\…`), CLI flags (`--foo`), and leading / consecutive uppercase ASCII
    /// patterns on initial input and keep them in raw ASCII mode.
    pub auto_ascii: bool,
    pub replace_broken_top: bool,
    pub symbol_segments: bool,
    pub symbol_digits: bool,
    pub live_settle_ms: u64,
    pub uncertain_idle_ms: u64,
}

/// How far mixed input cases English typed in lowercase
/// (`mixed::MixedModel::cased`). A name that is an ordinary word too (word,
/// apple: the dictionary marks it `common`) stays as typed at every level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NameCase {
    /// As typed.
    Off,
    /// Proper nouns of the names dictionary (github -> GitHub, iphone ->
    /// iPhone, twitter -> Twitter).
    Proper,
    /// Those, and acronyms by rule (`mixed::acronym`): a word that cannot
    /// be read as English (pc, sns, kpi, usb -> PC, SNS, KPI, USB) and the
    /// few that can but are written so (ok, api, id -> OK, API, ID).
    #[default]
    Acronyms,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolWidth {
    #[default]
    AsTyped,
    Full,
    Half,
    /// Digits, letters and symbols as the text before the caret writes
    /// them; without one, half-width digits and letters, and each symbol as
    /// Japanese text usually writes it (`data/symbol_width.tsv`: ！（）：
    /// full-width, " ' [ ] half-width, 10:30).
    Auto,
}

/// Touten (comma) / kuten (period) pair written into the candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PunctuationStyle {
    /// Leave the candidates' punctuation as the engine wrote it.
    #[default]
    AsIs,
    /// `、` `。` (`touten_kuten` too, as the template once named it)
    #[serde(alias = "touten_kuten")]
    TotenKuten,
    /// `，` `．`
    CommaPeriod,
    /// `，` `。`
    CommaKuten,
    /// `、` `．`
    #[serde(alias = "touten_period")]
    TotenPeriod,
}

impl PunctuationStyle {
    pub const ALL: [PunctuationStyle; 5] = [
        PunctuationStyle::AsIs,
        PunctuationStyle::TotenKuten,
        PunctuationStyle::CommaPeriod,
        PunctuationStyle::CommaKuten,
        PunctuationStyle::TotenPeriod,
    ];

    /// The (comma, period) pair to write, or `None` for `AsIs`.
    pub fn marks(self) -> Option<(char, char)> {
        match self {
            PunctuationStyle::AsIs => None,
            PunctuationStyle::TotenKuten => Some(('、', '。')),
            PunctuationStyle::CommaPeriod => Some(('，', '．')),
            PunctuationStyle::CommaKuten => Some(('，', '。')),
            PunctuationStyle::TotenPeriod => Some(('、', '．')),
        }
    }
}

/// One literal replacement rule (`from` -> `to`) for the candidates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Replacement {
    pub from: String,
    pub to: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalDictCfg {
    pub path: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    #[serde(default)]
    pub prefix: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

fn is_true(v: &bool) -> bool {
    *v
}

/// `[frontend] toggle_keys` where config.toml names none. On Linux a bare
/// `` ` `` is one of them, as it was before the keys could be named: it is
/// the key where 半角/全角 is on a US keyboard, which has no other of these,
/// and `` Alt+` `` is a shortcut of the desktop there (the application's next
/// window on KDE and GNOME), so it may never reach the IME. JIS's backquote
/// (Shift+@) is not the bare key and stays one to type. On Windows
/// `` Alt+` `` is that keyboard's own IME key, and the bare one types, as it
/// does on Android's keyboards.
pub fn default_toggle_keys() -> Vec<String> {
    let keys: &[&str] = if cfg!(target_os = "linux") {
        &["Zenkaku", "Alt+Zenkaku", "`", "Alt+`"]
    } else {
        &["Zenkaku", "Alt+Zenkaku", "Alt+`"]
    };
    keys.iter().map(|k| k.to_string()).collect()
}

/// `[frontend] translate_ahead_ms` where config.toml names none. Off on
/// Android so background translation does not spend battery while typing; on
/// desktop, pretranslate after a 300 ms pause.
pub fn default_translate_ahead_ms() -> u64 {
    if cfg!(target_os = "android") {
        0
    } else {
        300
    }
}

impl Default for FrontendCfg {
    fn default() -> Self {
        Self {
            live_min_dispatch_chars: 3,
            force_convert_on_space: Default::default(),
            symbols: default_symbol_map(),
            symbol_width: SymbolWidth::AsTyped,
            punctuation: PunctuationStyle::AsIs,
            normalize_middle_dot: false,
            replacements: Vec::new(),
            external_dictionaries: Vec::new(),
            drop_untyped_symbols: true,
            symbol_dictionary: true,
            symbol_dictionary_file: None,
            date_time_candidates: true,
            number_candidates: true,
            emoji_candidates: true,
            prediction: true,
            romaji_table: "standard".to_string(),
            typo_correction: true,
            pass_through_commands: false,
            full_width_space: Default::default(),
            space_converts_last_segment: false,
            live_noun_end_penalty: Default::default(),
            live_conversion: None,
            backspace_deletes_shown: Default::default(),
            escape_to_kana: Default::default(),
            mark_uncertain: true,
            end_hold_ms: 400,
            start_hold_ms: 200,
            preedit_cursor_at_start: Default::default(),
            mixed_model: None,
            name_dictionary_file: None,
            name_case: NameCase::Acronyms,
            sentence_case: true,
            toggle_keys: default_toggle_keys(),
            on_keys: vec!["ImeOn".to_string()],
            off_keys: vec!["ImeOff".to_string()],
            translate_keys: vec!["F11".to_string()],
            translate_ahead_ms: default_translate_ahead_ms(),
            translate_wait_ms: default_translate_wait_ms(),
            mixed_input: true,
            auto_ascii: true,
            replace_broken_top: true,
            symbol_segments: true,
            symbol_digits: true,
            live_settle_ms: 4,
            uncertain_idle_ms: 600,
        }
    }
}

pub fn default_translate_wait_ms() -> u64 {
    if cfg!(target_os = "android") {
        15_000
    } else {
        5_000
    }
}

/// Reranking of the candidates by the user's past choices (`learning`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LearningCfg {
    /// Record which candidate the user picks and rerank by it.
    pub enabled: bool,
    /// Weight of a learned choice against the model's order. At 1.0 a choice
    /// learned for the exact same reading moves its candidate to the top; a
    /// word choice in another sentence moves one from the first 60% of the
    /// list until chosen again (`learning`'s SCALE).
    pub strength: f32,
    /// Minimum cosine similarity (reading character bigrams) for a choice
    /// learned on another reading to apply as a whole sentence. 1.0 = exact
    /// reading only.
    pub similarity_threshold: f32,
    /// Also learn the words a choice changed (きしゃ: 記者 -> 貴社) and apply
    /// them wherever their reading recurs next to the same reading chars.
    pub words: bool,
}

impl Default for LearningCfg {
    fn default() -> Self {
        Self {
            enabled: true,
            strength: 1.0,
            similarity_threshold: 0.6,
            words: true,
        }
    }
}

/// The ASCII char of each `[frontend.symbols]` name (the frontends map their
/// keys to these names).
pub const SYMBOL_CHARS: [(&str, char); 31] = [
    ("semicolon", ';'),
    ("colon", ':'),
    ("equals", '='),
    ("plus", '+'),
    ("comma", ','),
    ("less", '<'),
    ("period", '.'),
    ("greater", '>'),
    ("slash", '/'),
    ("question", '?'),
    ("backquote", '`'),
    ("tilde", '~'),
    ("left_bracket", '['),
    ("left_brace", '{'),
    ("yen", '\\'),
    ("pipe", '|'),
    ("right_bracket", ']'),
    ("right_brace", '}'),
    ("quote", '\''),
    ("double_quote", '"'),
    ("shift_1", '!'),
    ("shift_3", '#'),
    ("shift_4", '$'),
    ("shift_5", '%'),
    ("shift_6", '&'),
    ("shift_8", '('),
    ("shift_9", ')'),
    ("underscore", '_'),
    ("at", '@'),
    ("asterisk", '*'),
    ("caret", '^'),
];

/// The `[frontend.symbols]` name of the ASCII symbol `c`, whatever key typed
/// it (the keyboard layout decides: `:` is its own key on JIS, Shift+`;` on
/// US). `\` is `oem102_backslash` on the JIS ろ key (`ro_key`), else `yen`.
pub fn symbol_name(c: char, ro_key: bool) -> Option<&'static str> {
    if c == '\\' {
        return Some(if ro_key { "oem102_backslash" } else { "yen" });
    }
    SYMBOL_CHARS
        .iter()
        .find(|(_, s)| *s == c)
        .map(|(name, _)| *name)
}

/// What typing the ASCII symbol `c` inserts: its `[frontend.symbols]` entry,
/// else its full-width form.
pub fn typed_symbol(c: char, ro_key: bool, symbols: &BTreeMap<String, String>) -> String {
    symbol_name(c, ro_key)
        .and_then(|name| symbols.get(name).cloned())
        .unwrap_or_else(|| crate::postprocess::to_full_ascii(c).to_string())
}

/// What each symbol key types by default: `、。・「」` for `, . / [ ]`, `￥`
/// for the yen key, and every other symbol in the width Japanese text
/// usually writes it in when no digit or letter is beside it
/// (`data/symbol_width.tsv`): `！？（）：％` full-width, `" ' # _ | { }`
/// half-width.
pub fn default_symbol_map() -> BTreeMap<String, String> {
    let mut map: BTreeMap<String, String> = JAPANESE_SYMBOLS
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    for (name, c) in SYMBOL_CHARS {
        if !map.contains_key(name) {
            let c = if crate::postprocess::usually_full(c, 0) {
                crate::postprocess::to_full_ascii(c)
            } else {
                c
            };
            map.insert(name.to_string(), c.to_string());
        }
    }
    map
}

/// The Japanese symbols the comma, period, slash, bracket and yen keys type
/// by default.
const JAPANESE_SYMBOLS: [(&str, &str); 6] = [
    ("comma", "、"),
    ("period", "。"),
    ("slash", "・"),
    ("left_bracket", "「"),
    ("right_bracket", "」"),
    ("yen", "￥"),
];

/// What the symbol key `name` (a `SYMBOL_CHARS` one) may type, as the
/// settings app offers it: its Japanese symbol (、。・「」 for , . / [ ]),
/// its full-width form and its half-width one (the yen key: ￥ and `\`).
pub struct SymbolForms {
    pub japanese: Option<&'static str>,
    pub full: String,
    pub half: String,
}

pub fn symbol_forms(name: &str) -> Option<SymbolForms> {
    let &(_, c) = SYMBOL_CHARS.iter().find(|(k, _)| *k == name)?;
    if name == "yen" {
        return Some(SymbolForms {
            japanese: None,
            full: "￥".into(),
            half: c.to_string(),
        });
    }
    Some(SymbolForms {
        japanese: JAPANESE_SYMBOLS
            .iter()
            .find(|(k, _)| *k == name)
            .map(|&(_, s)| s),
        full: crate::postprocess::to_full_ascii(c).to_string(),
        half: c.to_string(),
    })
}

/// `symbols` with every symbol key typing its full-width form (`full`:
/// ！（）＃) or its half-width one (! ( ) #), but those that type their
/// Japanese symbol (、。・「」), which stay: the settings app's 全角 / 半角
/// for the typed symbols. Other keys are kept.
pub fn symbols_in_width(
    symbols: &BTreeMap<String, String>,
    full: bool,
) -> BTreeMap<String, String> {
    let mut out = symbols.clone();
    for (name, _) in SYMBOL_CHARS {
        let Some(forms) = symbol_forms(name) else {
            continue;
        };
        let now = symbols.get(name).map(String::as_str);
        if now.is_some() && now == forms.japanese {
            continue;
        }
        let to = if full { forms.full } else { forms.half };
        out.insert(name.to_string(), to);
    }
    out
}

/// `[diagnostics]`: what the IME's logs hold (`diagnostics`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct DiagnosticsCfg {
    /// Log what the user types as it is: the readings sent to the engine,
    /// the end of the text before the caret, the preedits and commits
    /// (otherwise their lengths only). For
    /// troubleshooting on one's own machine; character keys stay without
    /// their code, and a password field composes nothing.
    pub log_typed_text: bool,
}

impl DiagnosticsCfg {
    fn is_off(&self) -> bool {
        *self == Self::default()
    }
}

/// `[lexicon]`: the reading lexicon (`lexicon`), which scores the engine's
/// candidates by the words text uses and drops the near-misses.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct LexiconCfg {
    /// The compiled lexicon (`LEXICON1`). Unset or empty: off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
}

/// The rewriter (`setsuna-rewrite daemon`): an OpenAI model, or one behind
/// an OpenAI-compatible API, rewriting the conversion into natural Japanese.
/// While it is on, the conversion key also asks for a rewrite and puts it
/// first among the candidates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RewriterCfg {
    /// Rewrite on the conversion key.
    pub enabled: bool,
    pub provider: RewriteProvider,
    /// The API's base URL (openai / compatible). Empty = OpenAI's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// The API requests go to. Empty = responses for OpenAI,
    /// chat_completions for a compatible server.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api: Option<RewriteApi>,
    pub model: String,
    /// What the model is told. Empty = the built-in instructions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// `reasoning.effort` (Responses API), e.g. "low". Empty = the model's.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Send the text before the caret along as context.
    pub send_context: bool,
    #[serde(default, skip_serializing)]
    pub timeout_ms: serde::de::IgnoredAny,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exe: Option<PathBuf>,
}

impl Default for RewriterCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: RewriteProvider::Chatgpt,
            base_url: None,
            api: None,
            model: String::new(),
            instructions: None,
            reasoning_effort: None,
            send_context: true,
            timeout_ms: Default::default(),
            exe: None,
        }
    }
}

/// Who serves (and pays for) the rewrites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewriteProvider {
    /// The ChatGPT plan, signed in with ChatGPT.
    Chatgpt,
    /// OpenAI with an API key.
    Openai,
    /// An OpenAI-compatible server.
    Compatible,
}

impl RewriteProvider {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Chatgpt => "chatgpt",
            Self::Openai => "openai",
            Self::Compatible => "compatible",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewriteApi {
    Responses,
    ChatCompletions,
}

impl RewriteApi {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Responses => "responses",
            Self::ChatCompletions => "chat_completions",
        }
    }
}

impl Config {
    /// Load from `<config_dir>/config.toml`. On any error (missing file,
    /// parse error, IO error), returns `Default::default()` so the IME
    /// never fails activation because of a config issue.
    pub fn load_default() -> Self {
        match Self::load_from_appdata() {
            Ok(c) => c,
            Err(_) => Self::default(),
        }
    }

    /// Like `load_default` but propagates errors. Use when you want to
    /// log the failure reason via `tracing`.
    pub fn load_from_appdata() -> Result<Self> {
        let path = Self::appdata_config_path()
            .ok_or_else(|| anyhow::anyhow!("no config directory (APPDATA / HOME not set)"))?;
        Self::load_from_path(&path)
    }

    pub fn load_from_path(path: &Path) -> Result<Self> {
        let mut file =
            std::fs::File::open(path).with_context(|| format!("open config {}", path.display()))?;
        let mut s = String::new();
        file.read_to_string(&mut s)
            .with_context(|| format!("read config {}", path.display()))?;
        Self::load_from_str(&s)
    }

    pub fn load_from_str(s: &str) -> Result<Self> {
        let mut cfg: Self = toml::from_str(s).with_context(|| "parse config.toml")?;
        for (k, v) in default_symbol_map() {
            cfg.frontend.symbols.entry(k).or_insert(v);
        }
        Ok(cfg)
    }

    /// Resolve `<config_dir>/config.toml` (`%APPDATA%\setsuna-ime\config.toml`
    /// on Windows).
    pub fn appdata_config_path() -> Option<PathBuf> {
        config_dir().map(|d| d.join("config.toml"))
    }

    /// Resolve `<config_dir>/learning.jsonl`, the log of learned choices.
    pub fn learning_path() -> Option<PathBuf> {
        config_dir().map(|d| d.join("learning.jsonl"))
    }

    /// Where the candidates hidden with Ctrl+Delete are kept.
    pub fn hidden_path() -> Option<PathBuf> {
        config_dir().map(|d| d.join("hidden.jsonl"))
    }

    pub fn pinned_path() -> Option<PathBuf> {
        config_dir().map(|d| d.join("pinned.jsonl"))
    }

    /// What prediction learns from: the conversions committed.
    pub fn prediction_path() -> Option<PathBuf> {
        config_dir().map(|d| d.join("prediction.jsonl"))
    }

    /// The user dictionary (Mozc / Google Japanese Input text format).
    pub fn user_dictionary_path() -> Option<PathBuf> {
        config_dir().map(|d| d.join("user_dictionary.txt"))
    }

    /// Write this config to `path`, keeping the comments and layout of the
    /// file already there.
    /// Every key this config serializes is written, and a key it leaves out
    /// goes from the file: an option cleared (the rewriter's URL, its
    /// instructions), `[diagnostics]` turned off, a key under an old name.
    /// Left in the file, the old value came back on the next read (the
    /// typed text logged on after it was turned off). The tables stay, with
    /// their comments. The engine's knobs are not the settings page's and
    /// stay as the file has them, set or not, but for the corrector's
    /// threshold, which the page takes back to the corrector's own.
    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        self.save_to_path_then(path, |_| {})
    }

    /// [`Self::save_to_path`], with `prepare` run on the new file before it
    /// replaces the old one (the settings GUI grants it to AppContainers).
    pub fn save_to_path_then(&self, path: &Path, prepare: impl FnOnce(&Path)) -> Result<()> {
        let existing = match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(e).with_context(|| format!("read config {}", path.display())),
        };
        let mut doc: toml_edit::DocumentMut = existing
            .parse()
            .with_context(|| format!("parse config {}", path.display()))?;
        let new: toml_edit::DocumentMut = toml::to_string(self)
            .context("serialize config")?
            .parse()
            .context("reparse serialized config")?;
        merge_table(doc.as_table_mut(), new.as_table());
        prune_table(doc.as_table_mut(), new.as_table(), &["engine"]);
        // every application's entry removed
        if self.apps.is_empty() {
            doc.remove("apps");
        }
        doc.remove("rerank");
        doc.remove("ngram");
        if self.frontend.external_dictionaries.is_empty() {
            if let Some(frontend) = doc.get_mut("frontend").and_then(|f| f.as_table_like_mut()) {
                frontend.remove("external_dictionaries");
            }
        }
        if self.engine.corrector_threshold.is_none() {
            if let Some(engine) = doc.get_mut("engine").and_then(|e| e.as_table_like_mut()) {
                engine.remove("corrector_threshold");
            }
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        // Write then rename, so a reader never sees a half-written file; a
        // name of this save's own, so that two saves at once do not write
        // into one file
        static SAVES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = SAVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = path.with_extension(format!("toml.{}-{n}.tmp", std::process::id()));
        if let Err(e) = std::fs::write(&tmp, doc.to_string()) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e).with_context(|| format!("write {}", tmp.display()));
        }
        prepare(&tmp);
        if let Err(e) = crate::private_file::replace(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e).with_context(|| format!("replace {}", path.display()));
        }
        Ok(())
    }
}

pub fn grant_app_containers(path: &Path) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let windir = std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into());
        let icacls = Path::new(&windir).join("System32").join("icacls.exe");
        let _ = std::process::Command::new(icacls)
            .arg(path)
            .args(["/grant", "*S-1-15-2-1:(R)", "*S-1-15-2-2:(R)"])
            .creation_flags(CREATE_NO_WINDOW)
            .output();
    }
    #[cfg(not(windows))]
    let _ = path;
}

pub fn config_dir() -> Option<PathBuf> {
    if let Some(dirs) = app_dirs() {
        return Some(dirs.config_home.join("setsuna-ime"));
    }
    let env = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let base = if cfg!(windows) {
        env("APPDATA")
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|h| h.join("Library").join("Application Support"))
    } else {
        env("XDG_CONFIG_HOME").or_else(|| env("HOME").map(|h| h.join(".config")))
    };
    base.map(|b| b.join("setsuna-ime"))
}

static NO_CACHE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn disable_cache() {
    NO_CACHE.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Where data made from the installed files is kept to be read again (the
/// mixed-input model's tables, `mixed_tables`): `cache` in the app's state
/// directory where it named one ([`set_app_dirs`]: Android), else
/// `%LOCALAPPDATA%\setsuna-ime\cache` on Windows, `$XDG_CACHE_HOME/setsuna-ime`
/// (or `~/.cache/setsuna-ime`) elsewhere; none in an elevated process, which
/// reads nothing the user's other processes can change.
pub fn cache_dir() -> Option<PathBuf> {
    // nor this crate's tests, which would leave their models' tables in the
    // user's cache
    if process_is_elevated() || cfg!(test) || NO_CACHE.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    if let Some(dirs) = app_dirs() {
        return Some(dirs.state_home.join("setsuna-ime").join("cache"));
    }
    let env = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if cfg!(windows) {
        env("LOCALAPPDATA").map(|b| b.join("setsuna-ime").join("cache"))
    } else {
        env("XDG_CACHE_HOME")
            .or_else(|| env("HOME").map(|h| h.join(".cache")))
            .map(|b| b.join("setsuna-ime"))
    }
}

/// Copy every key of `new` into `doc`: tables are merged key by key, any
/// other item replaces the old one. A replaced value keeps its old
/// decoration (its trailing comment); the key keeps the comments above it.
fn merge_table(doc: &mut toml_edit::Table, new: &toml_edit::Table) {
    for (key, item) in new.iter() {
        match (doc.get_mut(key), item) {
            (Some(toml_edit::Item::Table(old)), toml_edit::Item::Table(t)) => merge_table(old, t),
            // a table the file writes inline (`symbols = { ... }`) stays
            // inline, its decoration kept
            (
                Some(toml_edit::Item::Value(toml_edit::Value::InlineTable(old))),
                toml_edit::Item::Table(t),
            ) => {
                let decor = old.decor().clone();
                *old = t.clone().into_inline_table();
                *old.decor_mut() = decor;
            }
            (Some(toml_edit::Item::Value(old)), toml_edit::Item::Value(v)) => {
                let decor = old.decor().clone();
                *old = v.clone();
                *old.decor_mut() = decor;
            }
            _ => {
                doc.insert(key, item.clone());
            }
        }
    }
}

/// Drop from `doc` every value `new` has no key for; a table `new` has
/// none of is emptied, its header and comments kept. The keys `keep` (of
/// this level) are left as they are.
fn prune_table(doc: &mut toml_edit::Table, new: &toml_edit::Table, keep: &[&str]) {
    let empty = toml_edit::Table::new();
    let keys: Vec<String> = doc.iter().map(|(k, _)| k.to_string()).collect();
    for key in keys.into_iter().filter(|k| !keep.contains(&k.as_str())) {
        let theirs = new.get(&key);
        match doc.get_mut(&key) {
            Some(toml_edit::Item::Table(old)) => {
                prune_table(
                    old,
                    theirs.and_then(|t| t.as_table()).unwrap_or(&empty),
                    &[],
                );
            }
            // whole arrays of tables (`[[apps]]`) are the caller's
            Some(toml_edit::Item::ArrayOfTables(_)) => {}
            _ if theirs.is_none() => {
                doc.remove(&key);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_install_fills_what_the_user_left_unset() {
        let installed = Config::load_from_str(
            "[engine]\nmodel_manifest = \"/p/m.json\"\nengine_exe = \"/p/e\"\nanalyzer_manifest = \"/p/a.json\"\n\
             corrector_manifest = \"/p/c.json\"\n[frontend]\nmixed_model = \"/p/mixed\"\n\
             name_dictionary_file = \"/p/names.tsv\"\n[lexicon]\nfile = \"/p/l.lexicon\"\n\
             [rewriter]\nexe = \"/p/r\"\n",
        )
        .unwrap();
        let c = Config::default().with_install(&installed);
        assert_eq!(c.engine.model_manifest, Some(PathBuf::from("/p/m.json")));
        assert_eq!(c.engine.engine_exe, Some(PathBuf::from("/p/e")));
        assert_eq!(c.engine.analyzer_manifest, Some(PathBuf::from("/p/a.json")));
        assert_eq!(
            c.engine.corrector_manifest,
            Some(PathBuf::from("/p/c.json"))
        );
        assert_eq!(c.frontend.mixed_model.as_deref(), Some("/p/mixed"));
        assert_eq!(
            c.frontend.name_dictionary_file.as_deref(),
            Some("/p/names.tsv")
        );
        assert_eq!(c.lexicon.file.as_deref(), Some("/p/l.lexicon"));
        assert_eq!(c.rewriter.exe, Some(PathBuf::from("/p/r")));
        let mine = Config::load_from_str(
            "[engine]\nmodel_manifest = \"/u/m.json\"\nanalyzer_manifest = \"\"\n[frontend]\nmixed_model = \"\"\n",
        )
        .unwrap()
        .with_install(&installed);
        assert_eq!(mine.engine.model_manifest, Some(PathBuf::from("/u/m.json")));
        assert_eq!(mine.engine.analyzer_manifest, Some(PathBuf::new()));
        assert_eq!(mine.frontend.mixed_model.as_deref(), Some(""));
        assert_eq!(mine.engine.engine_exe, Some(PathBuf::from("/p/e")));
    }

    #[test]
    fn an_install_without_its_list_names_nothing() {
        let dir = std::env::temp_dir().join(format!("setsuna-installed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(Config::installed_in(&dir).engine.model_manifest.is_none());
        std::fs::write(
            dir.join(INSTALLED_TOML),
            "[engine]\nmodel_manifest = \"/p/m.json\"\n",
        )
        .unwrap();
        assert_eq!(
            Config::installed_in(&dir).engine.model_manifest,
            Some(PathBuf::from("/p/m.json"))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_elevated_process_takes_the_installed_files() {
        let mine = Config::load_from_str(
            "[engine]
model_manifest = \"C:/u/evil.manifest.json\"
engine_exe = \"C:/u/evil.exe\"
             [frontend]
mixed_model = \"\"
name_dictionary_file = \"C:/u/names.tsv\"
             [lexicon]
file = \"C:/u/lex.lexicon\"
",
        )
        .unwrap();
        let installed = Config::load_from_str(
            "[engine]
model_manifest = \"C:/p/m.manifest.json\"
engine_exe = \"C:/p/e.exe\"
             analyzer_manifest = \"C:/p/a.json\"
[frontend]
mixed_model = \"C:/p/mixed\"
",
        )
        .unwrap();
        let c = mine.with_installed_files(&installed);
        assert_eq!(
            c.engine.model_manifest,
            Some(PathBuf::from("C:/p/m.manifest.json"))
        );
        assert_eq!(c.engine.engine_exe, Some(PathBuf::from("C:/p/e.exe")));
        assert_eq!(
            c.engine.analyzer_manifest,
            Some(PathBuf::from("C:/p/a.json"))
        );
        // mixed input turned off stays off
        assert_eq!(c.frontend.mixed_model.as_deref(), Some(""));
        // on in mine, none installed: off
        assert_eq!(c.frontend.name_dictionary_file, None);
        assert_eq!(c.lexicon.file, None);
        // a feature turned off by "" stays off, though one is installed
        let off = Config::load_from_str(
            "[engine]\nanalyzer_manifest = \"\"\ncorrector_manifest = \"\"\n",
        )
        .unwrap();
        let installed = Config::load_from_str(
            "[engine]\nanalyzer_manifest = \"C:/p/a.json\"\ncorrector_manifest = \"C:/p/c.json\"\n",
        )
        .unwrap();
        let c = off.with_installed_files(&installed);
        assert_eq!(c.engine.analyzer_manifest, Some(PathBuf::new()));
        assert_eq!(c.engine.corrector_manifest, Some(PathBuf::new()));
        // a romaji table is a built-in one, never a file the user names
        for (mine, want) in [
            ("azik", "azik"),
            ("kana_jis", "kana_jis"),
            ("", ""),
            ("\\\\\\\\host\\\\share\\\\t.txt", "standard"),
            ("C:/u/table.txt", "standard"),
        ] {
            let c = Config::load_from_str(&format!("[frontend]\nromaji_table = \"{mine}\"\n"))
                .unwrap()
                .with_installed_files(&Config::default());
            assert_eq!(c.frontend.romaji_table, want, "{mine}");
        }
    }

    /// `[diagnostics]` is read, and written only when something in it is
    /// on: a config saved with it off stays readable by the builds before it.
    #[test]
    fn a_retired_section_is_read_and_left_out_when_saved() {
        let path =
            std::env::temp_dir().join(format!("setsuna-retired-{}.toml", std::process::id()));
        std::fs::write(
            &path,
            "[rerank]\nmanifest = \"C:/m.json\"\nidle_ms = 120\n\n[ngram]\nbigram_weight = 0.7\n\n[frontend]\nprediction = false\n",
        )
        .unwrap();
        let cfg = Config::load_from_path(&path).unwrap();
        assert!(!cfg.frontend.prediction);
        cfg.save_to_path(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(
            !text.contains("rerank") && !text.contains("ngram"),
            "{text}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn diagnostics_are_written_only_when_on() {
        let cfg = Config::load_from_str("[diagnostics]\nlog_typed_text = true\n").unwrap();
        assert!(cfg.diagnostics.log_typed_text);
        assert!(toml::to_string(&cfg).unwrap().contains("[diagnostics]"));
        assert!(!toml::to_string(&Config::default())
            .unwrap()
            .contains("diagnostics"));
    }

    #[test]
    fn a_feature_switched_off_is_off_in_every_application() {
        let cfg = Config::load_from_str(
            "[engine]\nanalyzer = false\ncorrector = false\ntranslator = false\n\
             analyzer_manifest = \"a.json\"\ntranslator_manifest = \"t.json\"\n\
             [frontend]\nmixed_input = false\nmixed_model = \"m\"\n",
        )
        .unwrap();
        let (c, _) = cfg.for_app("notepad.exe");
        assert_eq!(c.frontend.mixed_model.as_deref(), Some(""));
        assert!(c.frontend.translate_keys.is_empty());
        for p in [
            &c.engine.analyzer_manifest,
            &c.engine.corrector_manifest,
            &c.engine.translator_manifest,
        ] {
            assert_eq!(p.as_deref(), Some(Path::new("")));
        }
        let c = c.with_install(
            &Config::load_from_str(
                "[engine]\nanalyzer_manifest = \"i/a.json\"\ntranslator_manifest = \"i/t.json\"\n",
            )
            .unwrap(),
        );
        assert_eq!(c.engine.analyzer_manifest.as_deref(), Some(Path::new("")));
        let (on, _) = Config::default().for_app("notepad.exe");
        assert_eq!(on.frontend.translate_keys, ["F11"]);
        assert_eq!(on.frontend.mixed_model, None);
        let d = Config::default();
        assert_eq!(
            (
                d.ui.candidate_window.page(),
                d.frontend.live_min_dispatch_chars
            ),
            (10, 3)
        );
        let small = Config::load_from_str("[ui.candidate_window]\npage_size = 0\n").unwrap();
        assert_eq!(small.ui.candidate_window.page(), 1);
    }

    #[test]
    fn an_application_takes_its_settings_over_the_rest() {
        let cfg = Config::load_from_str(
            "[frontend]\nprediction = true\n\n[[apps]]\nprocess = \"Code.exe\"\nstart = \"off\"\nprediction = false\nmixed_input = false\n",
        )
        .unwrap();
        let (c, app) = cfg.for_app("C:\\Program Files\\VS Code\\code.EXE");
        assert_eq!(app.unwrap().start, AppStart::Off);
        assert!(!c.frontend.prediction);
        assert_eq!(c.frontend.mixed_model.as_deref(), Some(""));
        let (c, app) = cfg.for_app("notepad.exe");
        assert!(app.is_none() && c.frontend.prediction);
        assert_eq!(c.frontend.live_conversion, None);
        let (c, _) = cfg.for_app("C:\\Program Files\\setsuna-ime\\setsuna-settings.exe");
        assert_eq!(c.frontend.live_conversion, Some(false));
        // saved and read back; none left removes them
        let path = std::env::temp_dir().join(format!("setsuna-apps-{}.toml", std::process::id()));
        cfg.save_to_path(&path).unwrap();
        assert_eq!(Config::load_from_path(&path).unwrap().apps, cfg.apps);
        let mut none = cfg.clone();
        none.apps.clear();
        none.save_to_path(&path).unwrap();
        assert!(Config::load_from_path(&path).unwrap().apps.is_empty());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn save_keeps_comments_and_unset_knobs() {
        let dir = std::env::temp_dir().join(format!("setsuna-config-save-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("config.toml");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            &path,
            "# top comment\n[engine]\n# the model\nmodel_manifest = \"m.json\"\nbeam_width = 30\n\n\
             [frontend]\n# predict\nprediction = true # on\nlive_min_dispatch_chars = 3\n",
        )
        .unwrap();
        let mut cfg = Config::load_from_path(&path).unwrap();
        cfg.frontend.prediction = false;
        cfg.frontend.replacements.push(Replacement {
            from: "～".into(),
            to: "〜".into(),
            enabled: true,
        });
        cfg.frontend.external_dictionaries.push(ExternalDictCfg {
            path: "C:/d/words.tsv".into(),
            name: "製品".into(),
            prefix: true,
            enabled: true,
        });
        cfg.frontend.punctuation = PunctuationStyle::CommaPeriod;
        cfg.learning.strength = 0.5;
        cfg.save_to_path(&path).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("# top comment"), "{text}");
        assert!(
            text.contains("# predict\nprediction = false # on"),
            "{text}"
        );
        assert!(text.contains("beam_width = 30"), "{text}");
        assert!(text.contains("live_min_dispatch_chars = 3"), "{text}");
        let back = Config::load_from_path(&path).unwrap();
        assert_eq!(back.engine.model_manifest, Some(PathBuf::from("m.json")));
        assert_eq!(back.frontend.punctuation, PunctuationStyle::CommaPeriod);
        assert!(!back.frontend.prediction);
        assert_eq!(back.frontend.replacements, cfg.frontend.replacements);
        assert_eq!(
            back.frontend.external_dictionaries,
            cfg.frontend.external_dictionaries
        );
        let mut none = back.clone();
        none.frontend.external_dictionaries.clear();
        none.save_to_path(&path).unwrap();
        assert!(Config::load_from_path(&path)
            .unwrap()
            .frontend
            .external_dictionaries
            .is_empty());
        assert_eq!(back.learning.strength, 0.5);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What the settings page clears goes from the file: an option unset,
    /// `[diagnostics]` turned off; an inline table stays inline.
    #[test]
    fn save_drops_what_was_cleared() {
        let dir = std::env::temp_dir().join(format!("setsuna-config-clear-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("config.toml");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            &path,
            "[rewriter]\n# where it is\nbase_url = \"http://example.invalid/v1\"\n\
             instructions = \"be brief\"\n\n\
             [frontend]\nsymbols = { tilde = \"〜\" }\n\n\
             # what the logs hold\n[diagnostics]\nlog_typed_text = true\n",
        )
        .unwrap();
        let mut cfg = Config::load_from_path(&path).unwrap();
        assert!(cfg.diagnostics.log_typed_text);
        cfg.rewriter.base_url = None;
        cfg.rewriter.instructions = None;
        cfg.diagnostics.log_typed_text = false;
        cfg.save_to_path(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let back = Config::load_from_path(&path).unwrap();
        assert_eq!(back.rewriter.base_url, None, "{text}");
        assert_eq!(back.rewriter.instructions, None, "{text}");
        assert!(!back.diagnostics.log_typed_text, "{text}");
        assert!(
            text.contains("# what the logs hold\n[diagnostics]"),
            "{text}"
        );
        assert!(text.contains("symbols = {"), "{text}");
        assert_eq!(back.frontend.symbols, cfg.frontend.symbols);
        // no temporary file left
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().collect();
        assert_eq!(left.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_punctuation_styles_are_read_by_their_names_old_and_new() {
        for name in [
            "as_is",
            "toten_kuten",
            "comma_period",
            "comma_kuten",
            "toten_period",
            "touten_kuten",
            "touten_period",
        ] {
            Config::load_from_str(&format!("[frontend]\npunctuation = \"{name}\"\n")).unwrap();
        }
    }

    #[test]
    fn save_without_a_file_writes_the_settings_alone() {
        let dir = std::env::temp_dir().join(format!("setsuna-config-new-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("config.toml");
        let mut cfg = Config::default();
        cfg.frontend.prediction = false;
        cfg.save_to_path(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(
            !text.lines().any(|l| l.trim_start().starts_with('#')),
            "{text}"
        );
        assert!(!Config::load_from_path(&path).unwrap().frontend.prediction);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `[engine] corrector_threshold`: unset by default (the corrector's own), read when named, and written under `[engine]`
    /// when the settings page sets it.
    #[test]
    fn the_correctors_threshold_is_read_and_saved() {
        assert_eq!(Config::default().engine.corrector_threshold, None);
        let c = Config::load_from_str("[engine]\ncorrector_threshold = 4.5").unwrap();
        assert_eq!(c.engine.corrector_threshold, Some(4.5));
        let dir =
            std::env::temp_dir().join(format!("setsuna-config-threshold-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("config.toml");
        let mut cfg = Config::default();
        cfg.engine.corrector_threshold = Some(4.0);
        cfg.save_to_path(&path).unwrap();
        let saved = Config::load_from_path(&path).unwrap();
        assert_eq!(saved.engine.corrector_threshold, Some(4.0));
        // unset again (the page's 既定に戻す): the line goes from the file,
        // and a knob the page does not edit stays as the file has it
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, text.replace("[engine]", "[engine]\nbeam_width = 30")).unwrap();
        let mut back = Config::load_from_path(&path).unwrap();
        back.engine.corrector_threshold = None;
        back.save_to_path(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("\ncorrector_threshold"), "{text}");
        assert!(text.contains("beam_width = 30"), "{text}");
        let reset = Config::load_from_path(&path).unwrap();
        assert_eq!(reset.engine.corrector_threshold, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn name_case_parses() {
        let cfg =
            Config::load_from_str("[frontend]\nname_case = \"proper\"\nsentence_case = false")
                .unwrap();
        assert_eq!(cfg.frontend.name_case, NameCase::Proper);
        assert!(!cfg.frontend.sentence_case);
        assert_eq!(Config::default().frontend.name_case, NameCase::Acronyms);
    }

    #[test]
    fn symbol_width_auto_parses() {
        let cfg = Config::load_from_str("[frontend]\nsymbol_width = \"auto\"").unwrap();
        assert_eq!(cfg.frontend.symbol_width, SymbolWidth::Auto);
    }

    #[test]
    fn date_time_candidates_default_on_and_can_be_disabled() {
        let cfg = Config::load_from_str("[frontend]").unwrap();
        assert!(cfg.frontend.date_time_candidates);
        let cfg = Config::load_from_str("[frontend]\ndate_time_candidates = false").unwrap();
        assert!(!cfg.frontend.date_time_candidates);
        let saved = toml::to_string(&cfg).unwrap();
        assert!(
            !Config::load_from_str(&saved)
                .unwrap()
                .frontend
                .date_time_candidates
        );
    }

    #[test]
    fn retired_keys_still_parse_and_are_not_written() {
        let s = r##"
[engine]
model_dir = "m"
beam_width = 20
top_k = 20
top_k_per_step = 16
max_context = 64
symbol_split = true
symbol_token = true
digit_split = true
vocab_blacklist = [724]
emit_frames = 4
ort_dylib = "o.dll"
[ui.candidate_window]
theme = "classic"
font_face = "Meiryo UI"
page_size = 7
highlight_color = "#D77800"
highlight_text_color = "#FFFFFF"
bg_color = "#FFFFFF"
border_color = "#808080"
footer_color = "#707070"
[frontend]
live_min_dispatch_chars = 3
force_convert_on_space = true
full_width_space = true
live_noun_end_penalty = 3.0
backspace_deletes_shown = true
escape_to_kana = true
preedit_cursor_at_start = true
[rewriter]
timeout_ms = 20000
        "##;
        let c = Config::load_from_str(s).expect("parse");
        let saved = toml::to_string(&c).unwrap();
        for key in [
            "model_dir",
            "beam_width",
            "symbol_token",
            "vocab_blacklist",
            "font_face",
            "color",
            "full_width_space",
            "escape_to_kana",
            "preedit_cursor_at_start",
            "timeout_ms",
        ] {
            assert!(!saved.contains(key), "{key}: {saved}");
        }
    }

    #[test]
    fn on_off_keys_default_and_parse() {
        let d = Config::default().frontend;
        assert!(d.toggle_keys.iter().all(|k| !k.contains("Ctrl")));
        assert_eq!(d.on_keys, ["ImeOn"]);
        let c = Config::load_from_str("[frontend]\ntoggle_keys = [\"Ctrl+Space\"]\noff_keys = []")
            .unwrap();
        assert_eq!(c.frontend.toggle_keys, ["Ctrl+Space"]);
        assert!(c.frontend.off_keys.is_empty());
        assert_eq!(c.frontend.on_keys, ["ImeOn"]);
    }

    #[test]
    fn partial_symbol_map_merges_defaults() {
        let s = r#"
[frontend.symbols]
slash = "・"
        "#;
        let c = Config::load_from_str(s).expect("parse");
        assert_eq!(c.frontend.symbols.get("slash"), Some(&"・".to_string()));
        assert_eq!(c.frontend.symbols.get("comma"), Some(&"、".to_string()));
    }

    #[test]
    fn typed_symbols_go_full_or_half_width_but_the_japanese_ones() {
        // as the installer writes them: ／ for the slash key, （ ） ？
        let mut symbols = default_symbol_map();
        for (k, v) in [("slash", "／"), ("shift_8", "（"), ("question", "？")] {
            symbols.insert(k.into(), v.into());
        }
        let half = symbols_in_width(&symbols, false);
        let typed = |m: &BTreeMap<String, String>, c: char| typed_symbol(c, false, m);
        for (c, s) in [
            ('(', "("),
            (')', ")"),
            ('?', "?"),
            ('!', "!"),
            ('/', "/"),
            ('\\', "\\"),
        ] {
            assert_eq!(typed(&half, c), s);
        }
        // 、。「」 stay
        for (c, s) in [(',', "、"), ('.', "。"), ('[', "「"), (']', "」")] {
            assert_eq!(typed(&half, c), s);
        }
        let full = symbols_in_width(&half, true);
        for (c, s) in [
            ('(', "（"),
            ('?', "？"),
            ('#', "＃"),
            ('/', "／"),
            ('\\', "￥"),
            ('[', "「"),
        ] {
            assert_eq!(typed(&full, c), s);
        }
        // the slash key typing ・ keeps it
        let mut dot = symbols.clone();
        dot.insert("slash".into(), "・".into());
        assert_eq!(typed(&symbols_in_width(&dot, false), '/'), "・");
        // every key types a symbol of its own, which mixed input reads back
        for m in [&half, &full] {
            let outs: std::collections::HashSet<&String> =
                SYMBOL_CHARS.iter().map(|(k, _)| &m[*k]).collect();
            assert_eq!(outs.len(), SYMBOL_CHARS.len());
        }
    }

    #[test]
    fn auto_ascii_defaults_to_true_and_preserves_deny_unknown_fields() {
        let cfg = Config::load_from_str("").expect("empty config uses defaults");
        assert!(cfg.frontend.auto_ascii);

        let disabled = Config::load_from_str(
            r#"
[frontend]
auto_ascii = false
"#,
        )
        .expect("explicit auto_ascii = false");
        assert!(!disabled.frontend.auto_ascii);

        let err = Config::load_from_str(
            r#"
[frontend]
unknown_future_knob = true
"#,
        );
        assert!(err.is_err(), "deny_unknown_fields must reject unknown keys");
    }
}
