//! Japanese / English segmentation of typed romaji.
//!
//! The letters of a composition are either romaji (Japanese, shown as kana)
//! or English words (shown as typed). `MixedModel::segment` picks the split
//! with the lowest cost under two language models and a cost for switching
//! between them:
//!
//! - a Japanese span costs −ln P of its kana under a kana trigram model of
//!   corpus readings (Witten–Bell interpolation), plus `leftover` for each
//!   letter that reads as no romaji (`google` → ごおgぇ keeps a `g`) and
//!   `upper` for each letter typed with Shift;
//! - an English span is word pieces joined by symbols (`example.com`,
//!   `e-mail`); a piece costs −ln of a mixture of its frequency among the
//!   Latin words of Japanese and of English web text and, for an unseen
//!   word, a letter trigram model of those words;
//! - starting an English span inside Japanese costs `switch_in`, going back
//!   `switch_out`. The text before the caret sets the language the input
//!   starts in.
//!
//! A word the model knows, typed in lowercase, that reads better as a
//! commoner word and a form of する (`dlsite`: dl + して) is split so: the
//! sentence is preferred by `sentence` over the rarer word or name.
//!
//! `MixedModel::cased` then gives the English its case: a name of the names
//! dictionary typed in lowercase as the name is written (github → GitHub),
//! and an English sentence (two words or more) a capital at its start, `I`
//! as `I` and its `.` `,` `!` `?` as typed.
//!
//! The model files are counts: `kana.tsv` (`<n-gram>\t<count>`, n = 1..3,
//! `^` a reading's start, `0` any digit, `#` any other character) and
//! `latin.tsv` (`<word>\t<count in Japanese text>\t<count in English text>`),
//! with `params.txt` (`name=value` lines) overriding `MixedParams`. The
//! names dictionary (`<name as written>\t<weight>` lines, the weight in
//! (0, 1], 1 for the best known) is a file of its own.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};

use crate::composing_text::{pending_kana, romaji_units, Romaji, RomajiUnit, UnitKind};
use crate::config::NameCase;
use crate::lexicon::Lexicon;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Ja,
    En,
}

/// Chars `start..end` of the typed text, in one language.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub lang: Lang,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct MixedParams {
    pub switch_in: f64,
    pub switch_out: f64,
    /// An English span right after another (no space between).
    pub en_en: f64,
    /// English as the first span with no text before the caret.
    pub start_en: f64,
    pub leftover: f64,
    /// Each letter left over after the first in one Japanese span (ぱyぱy
    /// for paypay): as often several slips as an English word.
    pub leftover_more: f64,
    pub upper: f64,
    /// Weight of the word frequencies against the letter model.
    pub known: f64,
    /// Weight of Japanese-text frequencies against English-text ones.
    pub ja_text: f64,
    pub symbol: f64,
    pub digit: f64,
    /// An English word going from two capitals to lowercase (`SCmo`: an
    /// acronym, then romaji).
    pub case_break: f64,
    /// An English word the model does not know going from lowercase to one
    /// capital and on in lowercase or digits (`kunoTsama`, `karintoG11`:
    /// romaji, then an initial or a model name), each time; a word it knows
    /// (`PayPay`, `iPhone`) or a name written so costs nothing.
    pub camel: f64,
    /// A number with a unit of two letters or more after it (`10cm`,
    /// `53kg`, `1st`: `UNITS`) as a Latin word of this frequency (0: none),
    /// so that the romaji after it starts after the unit (10cm + いじょう,
    /// not 10c + みじょう). One-letter units are left out: `3gatsu` is 3がつ.
    pub unit: f64,
    /// A run of `w` after Japanese that ends the input or comes before a
    /// non-letter (a laugh: `ねw`, `なあwww`) as Japanese, in place of
    /// `leftover` for each (0: no laugh, its letters left over).
    pub laugh: f64,
    /// The frequency of a name of the names dictionary of weight 1 among
    /// Latin words (its weight scales it).
    pub name: f64,
    /// What a sentence is preferred by over a word it overlaps, typed in
    /// lowercase (`dlsite`: dl + して over the name DLsite).
    pub sentence: f64,
    /// An English word typed in lowercase that is no word or name the model
    /// knows (nor the start of one, while it is typed): as often a slip of
    /// romaji (`kagriare` for かげりあれ) as a new word.
    pub oov: f64,
    /// A Latin word the model knows that romaji reads with a letter left
    /// (`bug` ぶg, `zip` じp, `kpi` kぴ) is English inside Japanese when that
    /// costs at most this over the best reading (0: never).
    pub letter_word: f64,
    /// The frequency among Latin words such a word needs: a rarer one
    /// (`furq`, `chk`) is likelier a slip of the romaji around it.
    pub letter_word_floor: f64,
    /// The frequency a two-letter word needs to be such a word (`ok` おk,
    /// `id` いd, `up` うp), well above `letter_word_floor`: a vowel and a
    /// slip's letter make one as easily (0: none).
    pub letter_word_floor2: f64,
    /// With the reading lexicon: a Latin word the model knows that romaji
    /// reads wholly as kana (`issue` いっすえ) is English inside Japanese
    /// when its kana cost as Japanese (the lexicon's cheapest words over
    /// them and `kana_word_window` kana each side, less those of the sides
    /// alone) more than this over the word's cost among Latin words.
    pub kana_word: f64,
    /// The frequency among Latin words such a word needs.
    pub kana_word_floor: f64,
    /// The kana each side of the word the lexicon reads it with (0: the
    /// whole Japanese span).
    pub kana_word_window: f64,
    /// Romaji still being typed that starts only a small kana's own
    /// spelling (`x`, `l`: xa, ltu): how rarely a writer types one so (っ
    /// is a doubled consonant), so that `max` being typed reads as English
    /// while it is typed, as it does once typed (Enter keeps what showed).
    pub pending_small: f64,
}

impl Default for MixedParams {
    fn default() -> Self {
        Self {
            switch_in: 6.0,
            switch_out: 6.0,
            en_en: 6.0,
            start_en: 3.0,
            leftover: 8.0,
            leftover_more: 0.0,
            upper: 8.0,
            known: 0.9,
            ja_text: 0.7,
            symbol: 3.0,
            digit: 1.0,
            case_break: 8.0,
            camel: 0.0,
            unit: 0.0,
            laugh: 0.0,
            name: 1e-4,
            sentence: 1.0,
            oov: 0.0,
            letter_word: 4.0,
            letter_word_floor: 4e-5,
            letter_word_floor2: 0.0,
            kana_word: 7.0,
            kana_word_floor: 4e-5,
            kana_word_window: 4.0,
            pending_small: 0.0,
        }
    }
}

impl MixedParams {
    #[cfg(feature = "tuning")]
    pub const NAMES: [&'static str; 25] = [
        "switch_in",
        "switch_out",
        "en_en",
        "start_en",
        "leftover",
        "leftover_more",
        "upper",
        "known",
        "ja_text",
        "symbol",
        "digit",
        "case_break",
        "camel",
        "unit",
        "laugh",
        "name",
        "sentence",
        "oov",
        "letter_word",
        "letter_word_floor",
        "letter_word_floor2",
        "kana_word",
        "kana_word_floor",
        "kana_word_window",
        "pending_small",
    ];

    pub fn field(&mut self, name: &str) -> Option<&mut f64> {
        Some(match name {
            "switch_in" => &mut self.switch_in,
            "switch_out" => &mut self.switch_out,
            "en_en" => &mut self.en_en,
            "start_en" => &mut self.start_en,
            "leftover" => &mut self.leftover,
            "leftover_more" => &mut self.leftover_more,
            "upper" => &mut self.upper,
            "known" => &mut self.known,
            "ja_text" => &mut self.ja_text,
            "symbol" => &mut self.symbol,
            "digit" => &mut self.digit,
            "case_break" => &mut self.case_break,
            "camel" => &mut self.camel,
            "unit" => &mut self.unit,
            "laugh" => &mut self.laugh,
            "name" => &mut self.name,
            "sentence" => &mut self.sentence,
            "oov" => &mut self.oov,
            "letter_word" => &mut self.letter_word,
            "letter_word_floor" => &mut self.letter_word_floor,
            "letter_word_floor2" => &mut self.letter_word_floor2,
            "kana_word" => &mut self.kana_word,
            "kana_word_floor" => &mut self.kana_word_floor,
            "kana_word_window" => &mut self.kana_word_window,
            "pending_small" => &mut self.pending_small,
            _ => return None,
        })
    }

    /// Set a parameter by name (`switch_in=7`).
    pub fn set(&mut self, assignment: &str) -> Result<()> {
        let (name, value) = assignment
            .split_once('=')
            .with_context(|| format!("{assignment}: expected name=value"))?;
        let value: f64 = value
            .trim()
            .parse()
            .with_context(|| assignment.to_string())?;
        *self
            .field(name.trim())
            .with_context(|| format!("unknown parameter {name}"))? = value;
        Ok(())
    }

    /// `name=value` lines.
    #[cfg(feature = "tuning")]
    pub fn to_text(&self) -> String {
        let mut p = self.clone();
        Self::NAMES
            .iter()
            .map(|name| format!("{name}={}\n", p.field(name).map_or(0.0, |v| *v)))
            .collect()
    }
}

pub struct MixedModel {
    /// The kana and the letter models, and the Latin words with their
    /// counts (Japanese, English text), sorted with the running totals of
    /// the counts: the mass of a prefix, for a word still being typed. A
    /// block of bytes in place (`mixed_tables`), the pages of a file every
    /// process maps.
    tables: crate::mixed_tables::Later,
    /// The names dictionary by lowercase form: the name as written, its
    /// weight and whether it is a common one (an acronym or an ordinary
    /// word too: OK, Word).
    names: FastMap<String, (String, f64, bool)>,
    romaji_names: FastMap<String, (String, f64, bool)>,
    cased_names: Vec<String>,
    pub(crate) params: MixedParams,
    /// The reading lexicon's cost of kana `kana_words` asked for, by the
    /// lexicon's monotonic id and the kana: typing asks again for the same
    /// at each key.
    lexicon_costs: Mutex<LexiconCostCache>,
    english_costs: Mutex<EnglishCosts>,
}

type Ends = Arc<Vec<(usize, f64)>>;

#[derive(Default)]
struct EnglishCosts {
    now: FastMap<Box<[char]>, Ends>,
    before: FastMap<Box<[char]>, Ends>,
}

impl EnglishCosts {
    fn get(&mut self, letters: &[char]) -> Option<Ends> {
        if let Some(ends) = self.now.get(letters) {
            return Some(ends.clone());
        }
        let (letters, ends) = self.before.remove_entry(letters)?;
        self.put(letters, ends.clone());
        Some(ends)
    }

    fn put(&mut self, letters: Box<[char]>, ends: Ends) {
        if self.now.len() >= ENGLISH_COSTS {
            self.before = std::mem::take(&mut self.now);
        }
        self.now.insert(letters, ends);
    }
}

#[derive(Default)]
struct LexiconCostCache {
    by_lexicon: HashMap<u64, HashMap<String, f64>>,
    len: usize,
}

const ENGLISH_COST: f64 = 22.0;
const ENGLISH_SEEN: f64 = 1.3;
const KNOWN_WORD_MAX: usize = 14;
const KNOWN_LETTERS: u64 = 300;
const KNOWN_LETTERS_INSIDE: u64 = 600;
const KNOWN_WORD: u64 = 300;
const KNOWN_WORD_OF_FOUR: u64 = 100;
const KNOWN_LONG_WORD: u64 = 40;
const KNOWN_WORD_GAIN: f64 = 3.0;
const LISTED_NAME: u64 = 1000;
const NO_KANA_LETTERS: u64 = 50;
const NO_KANA_WORD: u64 = 4;
const STRAY_LETTER: f64 = 20.0;
const DOUBLED_D: f64 = 10.0;
const FAR_RARER: u64 = 500;
const WORD_AFTER: &[&str] = &["の", "しい", "を", "は", "が", "で", "に", "と", "も", "な"];
const LEFTOVER_WORD: u32 = 200;
const WORD_BEGUN: usize = 3;
const WORDS_BEGUN: usize = 200;
const LEFTOVER_LONG_WORD: u32 = 20;
const INNER_LONG_WORD: u32 = 60;
const LONG_WORD: usize = 5;
const WORD_GOES_ON: usize = 8;
const ACRONYM: f64 = 12.0;
const LONE_I: f64 = 10.0;
const KANA_KEPT: usize = 12;
const WORD_AFTER_A_LETTER: f32 = 11.5;
const AFTER_AN_A: &[&str] = &["san", "kun", "gata", "an", "sha", "kumi", "gumi", "ten"];
const KNOWN_OVER: f64 = 1.0;
const UNKNOWN_OVER: f64 = 0.5;
const BEFORE_A_NOUN: &[&str] = &["この", "その", "あの", "どの", "しい"];
const NO_WORD: f32 = 13.5;
const DEAR_IN_KANA: f64 = 10.0;
const NONSENSE_IN_KANA: f64 = 15.0;
const AFTER_NONSENSE: &[&str] = &["da", "ka", "tte", "made", "nado", ")"];
const AFTER_A_COMPANY: &[&str] = &["ga", "wo", "no", "ni", "kara", "sei"];
const HASH: &str = "sha";
const AFTER_A_NAME: &[char] = &['_', '(', ')', '=', '&'];
const WELL_KNOWN: u32 = 300;
const RARE_IN_KANA: f64 = 17.0;
const PLURAL_SEEN: u32 = 40;
const PLURAL_RARER: u32 = 60;
const NO_KANA_COST: f64 = 18.0;
const NO_KANA_SEEN: u32 = 40;
const NO_KANA_ENGLISH: u32 = 2;
const ENGLISH_LIKE_ROMAJI: &[&str] = &[
    "animate", "automate", "datetime", "iterate", "memoize", "metadata", "mutate", "rebase",
    "refuse", "rename", "rerun", "resume", "revoke", "rotate", "separate", "tokenize",
];
const BEFORE_OK: &[&str] = &["て", "で", "は", "も", "なら", "まあ", "とりあえず"];
const AFTER_OK: &[&str] = &[
    "ka", "kana", "kanaa", "kane", "kamo", "kamone", "kadouka", "kara", "karane",
];
const RARE_WORD: u32 = 8;
const RARE_LETTERS: u32 = 10;
const COMMON_WORD: u32 = 1000;
const COMMON_LETTERS: u32 = 3000;
const BEFORE_A_WORD: &[&str] = &["の", "しい", "を", "は", "が"];
const BEFORE_A_CUT_WORD: &[&str] = &[
    "の", "しい", "を", "は", "が", "も", "に", "で", "と", "へ", "や", "る",
];
const CUT_WORD_WITHIN: f64 = 10.0;
const SHORT_WORD_BEFORE_A_CUT: f32 = 9.0;
const WORD_BEFORE_A_CUT: f32 = 11.5;
const WORD_OVER_AN_EDGE: f32 = 12.0;
const LETTER_NUMBER_WORD: u32 = 10;
const FILE_ENGLISH: u32 = 20;
const NOUN_WITHIN: f32 = 1.5;
const DOMAINS: &[&str] = &[
    "com", "org", "jp", "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp", "dev",
];
const ENDS_OF_AN_ADDRESS: &[&str] = &[
    "com", "org", "net", "jp", "dev", "ai", "io", "app", "edu", "gov", "info",
];
const FILES: &[&str] = &[
    "txt",
    "md",
    "csv",
    "tsv",
    "pdf",
    "docx",
    "xls",
    "xlsx",
    "ppt",
    "pptx",
    "png",
    "jpg",
    "jpeg",
    "gif",
    "svg",
    "webp",
    "bmp",
    "zip",
    "mp3",
    "mp4",
    "mov",
    "wav",
    "html",
    "htm",
    "css",
    "js",
    "json",
    "xml",
    "yml",
    "yaml",
    "toml",
    "log",
    "lnk",
    "exe",
    "dll",
    "psd",
    "py",
    "rs",
    "ts",
    "tsx",
    "jsx",
    "cpp",
    "hpp",
    "cs",
    "rb",
    "php",
    "sql",
    "vue",
    "sh",
    "cfg",
    "conf",
    "jsonl",
    "ttf",
    "otf",
    "gz",
    "rar",
    "apk",
    "msi",
    "lib",
    "obj",
    "stl",
    "hex",
    "gcode",
    "db",
    "tmp",
    "lock",
    "onnx",
    "gguf",
    "safetensors",
    "pt",
    "pth",
    "ckpt",
    "npy",
    "npz",
    "pkl",
    "parquet",
];
const BEFORE_AN_ENDING: &[&str] = &["wo", "ha", "ga", "no", "ni", "to", "mo"];
const DOT_FILES: &[&str] = &[
    "env",
    "gitignore",
    "gitattributes",
    "gitmodules",
    "gitkeep",
    "dockerignore",
    "bashrc",
    "zshrc",
    "vimrc",
    "npmrc",
    "nvmrc",
    "editorconfig",
    "eslintrc",
    "prettierrc",
    "venv",
];
const ROMAJI_ENGLISH: u32 = 7;
const ROMAJI_COMPOUND: u32 = 20;
const ROMAJI_LOAN: u32 = 100;
const ROMAJI_LOAN_SEEN: u32 = 200;
const ROMAJI_WORD: f32 = 16.0;
const ROMAJI_OWN_WORD: f32 = 17.8;
const ROMAJI_OWN_COMMON: f32 = 14.0;
const ROMAJI_LONG_WORD: f32 = 2.8;
const ROMAJI_BRAND: u32 = 100;
const ROMAJI_FAR_MORE: u32 = 8;
const ROMAJI_LONG_VOWEL: u32 = 40;
const CUT_WORD: f32 = 11.0;
const ROMAJI_PHRASE_SEEN: u32 = 20;
const ROMAJI_PHRASE: f64 = 4.2;
const ROMAJI_INSIDE: f64 = 5.6;
const ENGLISH_ENDINGS: &[&str] = &["tion", "sion", "ian", "ize", "ate"];

/// Kana costs `MixedModel::lexicon_costs` keeps before it starts over.
const LEXICON_COSTS: usize = 4096;
const ENGLISH_COSTS: usize = 512;

impl std::fmt::Debug for MixedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MixedModel")
            .field("words", &self.tables.n_words())
            .field("names", &self.names.len())
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}

/// The model in `dir` with the names dictionary `names`, loaded once per
/// process; `None` (logged) when the model cannot be read (a names
/// dictionary that cannot be read is logged and left out).
pub fn shared(dir: &str, names: Option<&str>) -> Option<Arc<MixedModel>> {
    type Cache = HashMap<(String, Option<String>), Option<Arc<MixedModel>>>;
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    let mut cache = CACHE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    cache
        .entry((dir.to_string(), names.map(str::to_string)))
        .or_insert_with(|| match MixedModel::load(Path::new(dir)) {
            Ok(mut model) => {
                if let Some(path) = names {
                    match std::fs::read_to_string(path) {
                        Ok(tsv) => model.add_names(&tsv),
                        Err(e) => crate::diagnostics::log(format!("names {path}: {e}")),
                    }
                }
                model.add_bundled_names();
                Some(Arc::new(model))
            }
            Err(e) => {
                crate::diagnostics::log(format!("mixed model {dir}: {e:#}"));
                None
            }
        })
        .clone()
}

const BUNDLED_NAMES: &str = include_str!("../data/names.tsv");

/// Longest English span considered, in chars.
const MAX_EN: usize = 40;

/// Particles (and words used like them) that end an English word typed
/// right before them, as romaji: が を で の に は と も へ から より, and ら
/// before one (Judd + らは). 側 (gawa) starts with が, です with で. Not
/// まで: `Ollamade` would split before `ma` (Olla + まで); not ら alone:
/// `Sakura` would.
const PARTICLES: &[&str] = &[
    "ga", "wo", "de", "no", "ni", "ha", "to", "mo", "he", "kara", "yori", "raga", "rawo", "rade",
    "rano", "rani", "raha", "rato", "ramo",
];

const PARTICLES_AFTER_A_KNOWN_WORD: &[&str] = &["ka", "da", "tte", "made"];

const PARTICLES_AFTER_A_LETTER: &[&str] = &[
    "ga", "wo", "de", "no", "ni", "ha", "to", "mo", "he", "ka", "da", "ya", "kara", "yori", "made",
    "tte",
];
const NO_LABEL: &str = "IOU";
const ENGLISH_NOT_A_LABEL: u32 = 50;
const ENGLISH_MAY_FOLLOW: u64 = 120;

/// The forms of する a Latin word goes on with (DLして, OKした, DLする),
/// two kana or more: し, さ, せ alone would read too much as one (these:
/// the + せ).
const SURU: &[&str] = &[
    "して", "した", "しな", "しま", "しよ", "しろ", "する", "すれ", "され", "させ", "せず", "せよ",
];

impl MixedModel {
    /// The model in `dir`: its tables from the cache, made once for its
    /// files (`mixed_tables::load`), so that every process maps the same.
    pub fn load(dir: &Path) -> Result<Self> {
        let params = std::fs::read_to_string(dir.join("params.txt")).ok();
        let tables = crate::mixed_tables::load(dir, Self::tables_of)?;
        Self::with_tables(tables, params.as_deref())
    }

    /// A model from the contents of its files.
    pub fn from_texts(kana_tsv: &str, latin_tsv: &str, params_txt: Option<&str>) -> Result<Self> {
        let tables = crate::mixed_tables::Tables::from_vec(Self::tables_of(kana_tsv, latin_tsv))?;
        Self::with_tables(crate::mixed_tables::ready(tables), params_txt)
    }

    /// The tables' block of the contents of kana.tsv and latin.tsv.
    fn tables_of(kana_tsv: &str, latin_tsv: &str) -> Vec<u8> {
        let mut kana = crate::mixed_tables::Counts::default();
        for line in kana_tsv.lines() {
            if let Some((gram, count)) = line.split_once('\t') {
                kana.add(gram, count.parse().unwrap_or(0));
            }
        }
        let mut words = Vec::new();
        let mut letters = crate::mixed_tables::Counts::default();
        for line in latin_tsv.lines() {
            let mut cols = line.split('\t');
            let (Some(word), Some(ja), Some(en)) = (cols.next(), cols.next(), cols.next()) else {
                continue;
            };
            let (ja, en): (u32, u32) = (ja.parse().unwrap_or(0), en.parse().unwrap_or(0));
            // The letter model counts word types: what unseen words look like.
            let padded: Vec<char> = std::iter::once('^')
                .chain(word.chars().map(letter_class))
                .chain(std::iter::once('$'))
                .collect();
            for n in 1..=3 {
                for gram in padded.windows(n) {
                    letters.add_chars(gram, 1);
                }
            }
            words.push(crate::mixed_tables::Word {
                word: word.to_string(),
                ja,
                en,
            });
        }
        crate::mixed_tables::write(&kana, &letters, words)
    }

    fn with_tables(tables: crate::mixed_tables::Later, params_txt: Option<&str>) -> Result<Self> {
        // Tuned parameters, if any.
        let mut params = MixedParams::default();
        for line in params_txt
            .unwrap_or("")
            .lines()
            .filter(|l| !l.trim().is_empty())
        {
            params.set(line)?;
        }
        Ok(Self {
            tables,
            names: FastMap::default(),
            romaji_names: FastMap::default(),
            cased_names: Vec::new(),
            params,
            lexicon_costs: Mutex::default(),
            english_costs: Mutex::default(),
        })
    }

    /// Add the names of a names dictionary (`<name as written>\t<weight>`
    /// lines, `\tcommon` after a common one, `#` comments; a name of one
    /// word of ASCII letters, digits and joiners). Of two names with one
    /// lowercase form the heavier wins. A
    /// name that reads as romaji all through (`sushi`, `toyota`) is left
    /// out: typed in lowercase it is Japanese.
    pub(crate) fn add_names(&mut self, tsv: &str) {
        self.put_names(tsv, false);
    }

    pub fn add_bundled_names(&mut self) {
        self.put_names(BUNDLED_NAMES, true);
    }

    fn put_names(&mut self, tsv: &str, below: bool) {
        self.english_costs = Mutex::default();
        for line in tsv
            .lines()
            .map(|l| l.trim_end_matches('\r'))
            .filter(|l| !l.starts_with('#'))
        {
            let mut cols = line.split('\t');
            let Some(name) = cols.next().filter(|n| {
                n.chars().any(|c| c.is_ascii_alphabetic())
                    && n.chars().all(|c| c.is_ascii_alphanumeric() || is_joiner(c))
            }) else {
                continue;
            };
            let lower: Vec<char> = name.chars().map(|c| c.to_ascii_lowercase()).collect();
            let romaji = romaji_units(&lower, true)
                .iter()
                .all(|u| matches!(u.kind, UnitKind::Kana(_)));
            let weight: f64 = cols.next().and_then(|w| w.parse().ok()).unwrap_or(1.0);
            let common = cols.next() == Some("common");
            let key = name.to_ascii_lowercase();
            if below && (self.names.contains_key(&key) || self.romaji_names.contains_key(&key)) {
                continue;
            }
            let names = if romaji {
                &mut self.romaji_names
            } else {
                &mut self.names
            };
            let entry = names
                .entry(key)
                .or_insert_with(|| (name.to_string(), 0.0, common));
            if weight > entry.1 {
                *entry = (name.to_string(), weight, common);
            }
        }
        let mut cased: Vec<String> = self
            .names
            .values()
            .chain(self.romaji_names.values())
            .map(|(name, _, _)| name)
            .filter(|n| {
                n.as_bytes()
                    .windows(2)
                    .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase())
            })
            .cloned()
            .collect();
        cased.sort_unstable();
        cased.dedup();
        self.cased_names = cased;
    }

    fn starts_a_cased_name(&self, typed: &str) -> bool {
        let at = self.cased_names.partition_point(|n| n.as_str() < typed);
        self.cased_names
            .get(at)
            .is_some_and(|n| n.starts_with(typed))
    }

    /// The spans of `typed` (a space separates spans and belongs to none).
    /// `before` is the text before the caret; `fin` whether typing is done
    /// (a final `n` is ん).
    ///
    /// The kana model has seen Latin words as `@` in mixed text: what comes
    /// before an English span costs −ln P(@ | the kana before it), and the
    /// kana after one are read on from `@` (`google` + を is common,
    /// `melty` + ぺ is not).
    pub fn segment(&self, typed: &str, before: Option<&str>, fin: bool) -> Vec<Span> {
        self.segment_with(typed, before, fin, None)
    }

    /// `segment` with the reading lexicon, which reads the words romaji
    /// reads wholly as kana (`kana_words`).
    ///
    /// Typing done, a word typed with Shift that typing read up to its
    /// particle (`shifted_word_and_particle`) stays so where read done it is
    /// cut inside, before kana no particle starts (`cut_inside`): read whole
    /// while it might still grow, then split before the particle (Nandina +
    /// は of `Nandinaha`), it was read again as a finished word, dearer than
    /// a cut inside it (Nand + いなは), and Enter and Space converted what
    /// was never shown. Any other reading typing done reads again (`ok`: お
    /// and a pending k while typed, OK when done; `unde` after English, un
    /// + で while typed, うんで when done; a name read whole, or up to a
    /// particle, Jura + は).
    pub fn segment_with(
        &self,
        typed: &str,
        before: Option<&str>,
        fin: bool,
        lexicon: Option<&Lexicon>,
    ) -> Vec<Span> {
        if letters_by_a_slash(typed, fin) {
            return vec![Span {
                lang: Lang::En,
                start: 0,
                end: typed.len(),
            }];
        }
        let done = self.segment_once(typed, before, fin, lexicon);
        if fin && typed.chars().any(|c| c.is_ascii_uppercase()) {
            let typing = self.segment_once(typed, before, false, lexicon);
            if shifted_word_and_particle(typed, &typing)
                .is_some_and(|word| cut_inside(typed, &done, word))
            {
                return self.names_and_endings(typed, fin, typing);
            }
        }
        let done = self.words_shown_whole(typed, before, fin, lexicon, done);
        let done = self.words_after_a_sign(typed, fin, lexicon, done);
        self.names_and_endings(typed, fin, done)
    }

    fn names_and_endings(&self, typed: &str, fin: bool, mut spans: Vec<Span>) -> Vec<Span> {
        let chars: Vec<char> = typed.chars().collect();
        for start in 0..chars.len() {
            if !chars[start].is_ascii_uppercase()
                || start > 0 && chars[start - 1].is_ascii_alphanumeric()
            {
                continue;
            }
            let end = (start + 1..chars.len())
                .find(|&i| !chars[i].is_ascii_lowercase())
                .unwrap_or(chars.len());
            let word: String = chars[start..end]
                .iter()
                .map(char::to_ascii_lowercase)
                .collect();
            let Some(name) = name_before_an_ending(&word) else {
                continue;
            };
            let (ja, en) = self.tables.prefix_counts(&word);
            if self.knows(&word) || !fin && end == chars.len() && ja + en > 0 {
                continue;
            }
            let cut = start + name;
            let swallowed = spans
                .iter()
                .any(|s| s.lang == Lang::En && s.start == start && s.end >= end);
            let of_an_address = || {
                protected_ranges(&chars)
                    .iter()
                    .any(|&(a, b)| a <= start && end <= b)
            };
            if !swallowed || of_an_address() {
                continue;
            }
            spans = protect_ranges(&[(start, cut), (cut, end)], spans);
            for s in spans.iter_mut().filter(|s| s.start == cut) {
                s.lang = Lang::Ja;
            }
            spans.dedup_by(|next, last| {
                let one = last.lang == Lang::Ja && next.lang == Lang::Ja && last.end == next.start;
                if one {
                    last.end = next.end;
                }
                one
            });
        }
        spans
    }

    fn words_after_a_sign(
        &self,
        typed: &str,
        fin: bool,
        lexicon: Option<&Lexicon>,
        spans: Vec<Span>,
    ) -> Vec<Span> {
        let chars: Vec<char> = typed.chars().collect();
        let mut english = Vec::new();
        for start in 1..chars.len() {
            if !opens_a_word(&chars[..start])
                || !chars[start].is_ascii_alphabetic()
                || in_english(&spans, start)
            {
                continue;
            }
            let end = (start..chars.len())
                .find(|&i| !chars[i].is_ascii_alphanumeric() && !".-_".contains(chars[i]))
                .unwrap_or(chars.len());
            let word: String = chars[start..end].iter().collect();
            let done = fin || end < chars.len();
            let alone = self.segment_once(&word, None, done, lexicon);
            let alone = self.words_shown_whole(&word, None, done, lexicon, alone);
            if alone.first().is_some_and(|s| {
                s.lang == Lang::En && s.start == 0 && s.end >= SHORTEST_AFTER_A_SIGN
            }) {
                english.extend(
                    alone
                        .iter()
                        .filter(|s| s.lang == Lang::En)
                        .map(|s| (start + s.start, start + s.end)),
                );
            }
        }
        protect_ranges(&english, spans)
    }

    fn words_shown_whole(
        &self,
        typed: &str,
        before: Option<&str>,
        fin: bool,
        lexicon: Option<&Lexicon>,
        spans: Vec<Span>,
    ) -> Vec<Span> {
        let chars: Vec<char> = typed.chars().collect();
        let mut whole = Vec::new();
        for s in spans.iter().filter(|s| s.lang == Lang::Ja) {
            if !(fin && s.end == chars.len() || chars.get(s.end) == Some(&' ')) {
                continue;
            }
            let words = self.words_taken_apart(&chars[..s.end], s.start, lexicon);
            if words.is_empty() {
                continue;
            }
            let upto: String = chars[..s.end].iter().collect();
            let typing = self.segment_once(&upto, before, false, lexicon);
            whole.extend(typing.last().and_then(|t| {
                let kept = t.lang == Lang::En && t.end == s.end;
                (kept && t.start >= s.start && words.contains(&(t.start - s.start)))
                    .then_some((t.start, t.end))
            }));
        }
        protect_ranges(&whole, spans)
    }

    fn words_taken_apart(
        &self,
        upto: &[char],
        from: usize,
        lexicon: Option<&Lexicon>,
    ) -> Vec<usize> {
        let run = &upto[from..];
        let mut found = Vec::new();
        let mut kana = String::new();
        let mut stray = false;
        for u in romaji_units(run, true).iter().rev() {
            match &u.kind {
                UnitKind::Kana(k) => kana.insert_str(0, k),
                UnitKind::Char(c) if !c.is_ascii_alphabetic() => break,
                _ => stray = true,
            }
            let word: String = run[u.start..].iter().collect();
            if word.len() < SHOWN_WORD
                || !word.bytes().all(|b| b.is_ascii_lowercase())
                || word.bytes().all(|b| b"aiueo".contains(&b))
            {
                continue;
            }
            let seen = self.tables.word(&word).map_or(0, |(ja, en)| ja + en);
            let known =
                seen >= SHOWN_WORD_SEEN && (stray || lexicon.is_some_and(|l| !l.has_word(&kana)));
            let first = &upto[..from + u.start];
            let alone = stray
                && word.len() <= LONGEST_SHOWN_ALONE
                && (first.last().is_none_or(|c| *c == ' ') || opens_a_word(first))
                && !PARTICLES_AFTER_A_LETTER
                    .iter()
                    .chain(ENDINGS_AFTER_A_WORD)
                    .any(|p| {
                        word.strip_suffix(p)
                            .is_some_and(|rest| rest.len() >= SHOWN_WORD)
                    });
            if known || alone {
                found.push(u.start);
            }
        }
        found
    }

    /// `segment_with`, read once as `fin` says.
    fn segment_once(
        &self,
        typed: &str,
        before: Option<&str>,
        fin: bool,
        lexicon: Option<&Lexicon>,
    ) -> Vec<Span> {
        let (spans, cost) = self.segment_masked(typed, before, fin, None);
        let (spans, cost) = self.letter_words(typed, before, fin, spans, cost);
        let spans = self.word_over_a_cut(typed, before, fin, lexicon, spans, cost);
        let spans = self.particle_in_a_word(typed, spans);
        let spans = letter_before_a_digraph(typed, spans);
        let spans = no_before_a_sequel(typed, spans);
        let spans = match lexicon {
            Some(lexicon) => {
                let spans = self.kana_words(lexicon, typed, fin, spans);
                let spans = self.kana_before_capitals(lexicon, typed, spans);
                let spans = self.letter_and_a_word(lexicon, typed, spans);
                let spans = self.japanese_in_romaji(lexicon, typed, before, fin, spans);
                let spans = self.known_word_and_a_particle(lexicon, typed, fin, spans);
                let spans = self.name_cut_by_a_word(typed, spans);
                let spans = self.word_before_a_sign(lexicon, typed, spans);
                self.file_names(lexicon, typed, spans)
            }
            None => spans,
        };
        let spans = self.plural_and_a_particle(typed, spans);
        let spans = if fin {
            spans
        } else {
            self.english_before_a_space(typed, before, lexicon, spans)
        };
        let spans = self.letters_as_typed(typed, before, fin, spans);
        self.letter_and_a_particle(typed, before, fin, spans)
    }

    fn letter_and_a_particle(
        &self,
        typed: &str,
        before: Option<&str>,
        fin: bool,
        mut spans: Vec<Span>,
    ) -> Vec<Span> {
        let Some(&last) = spans.last() else {
            return spans;
        };
        let chars: Vec<char> = typed.chars().collect();
        let end = chars
            .iter()
            .rposition(|c| !is_sentence_punct(*c))
            .map_or(0, |i| i + 1);
        let marks = chars.len() - end;
        let ends = if marks > 0 && last.start >= end {
            spans.iter().rposition(|s| s.end == end)
        } else {
            Some(spans.len() - 1)
        };
        let word = ends.map(|i| i - usize::from(i > 0 && spans[i].lang == Lang::Ja));
        let Some((at, span)) = word.map(|i| (i, spans[i])) else {
            return spans;
        };
        let joined = (span.start + 1..end)
            .rev()
            .find(|&i| matches!(chars[i], '+' | '/'))
            .filter(|_| span.lang == Lang::En);
        let start = joined.map_or(span.start, |i| i + 1);
        let plus_plus = joined.is_some_and(|i| {
            chars[i] == '+' && chars[i - 1] == '+' && chars[span.start].is_ascii_alphabetic()
        });
        let label = if plus_plus { start } else { start + 1 };
        let opens = match (joined, span.start.checked_sub(1)) {
            (Some(i), _) => {
                chars[i] == '+'
                    || chars[i - 1].is_ascii_uppercase()
                        && (i - 1 == span.start || !chars[i - 2].is_ascii_alphanumeric())
            }
            (None, Some(i)) => at > 0 && spans[at - 1].lang == Lang::Ja && chars[i] != ' ',
            (None, None) => before
                .and_then(|b| b.chars().next_back())
                .is_none_or(|c| !c.is_ascii() || c == '\n'),
        };
        if marks > 1
            || span.lang != Lang::En
            || !opens
            || label >= end
            || !plus_plus && !chars[start].is_ascii_uppercase()
            || joined.is_none() && NO_LABEL.contains(chars[start])
        {
            return spans;
        }
        let said: String = chars[label..end].iter().collect();
        if !PARTICLES_AFTER_A_LETTER.contains(&said.as_str()) {
            return spans;
        }
        let word = format!("{}{said}", chars[start].to_ascii_lowercase());
        let (ja, en) = self.tables.word(&word).unwrap_or_default();
        let (ja_from, en_from) = self.tables.prefix_counts(&word);
        let begins = (ja_from + en_from).saturating_sub(u64::from(ja) + u64::from(en));
        if joined.is_none()
            && (en >= ENGLISH_NOT_A_LABEL || !fin && marks == 0 && begins >= ENGLISH_MAY_FOLLOW)
        {
            return spans;
        }
        spans.truncate(at);
        spans.push(Span {
            lang: Lang::En,
            start: span.start,
            end: label,
        });
        spans.push(Span {
            lang: Lang::Ja,
            start: label,
            end: chars.len(),
        });
        spans
    }

    fn english_before_a_space(
        &self,
        typed: &str,
        before: Option<&str>,
        lexicon: Option<&Lexicon>,
        spans: Vec<Span>,
    ) -> Vec<Span> {
        let Some(space) = typed.trim_end().rfind(' ') else {
            return spans;
        };
        let words = typed[..space].trim_end();
        let end = words.chars().count();
        if !words.ends_with(|c: char| c.is_ascii_lowercase())
            || spans
                .iter()
                .all(|s| s.lang == Lang::En || end <= s.start || s.end < end)
        {
            return spans;
        }
        let word = typed.trim_end()[space + 1..].len();
        let read = if word < WORD_BEGUN {
            &typed[..=space]
        } else {
            typed
        };
        let done = self.segment_once(read, before, true, lexicon);
        match done.iter().find(|s| s.end == end) {
            Some(s) if s.lang == Lang::En => protect_ranges(&[(s.start, s.end)], spans),
            _ => spans,
        }
    }

    fn letters_as_typed(
        &self,
        typed: &str,
        before: Option<&str>,
        fin: bool,
        spans: Vec<Span>,
    ) -> Vec<Span> {
        if spans.iter().all(|s| s.lang == Lang::En) {
            return spans;
        }
        let chars: Vec<char> = typed.chars().collect();
        let mut ranges = expressions(&chars, &spans);
        ranges.extend(after_a_space(&chars, before));
        for i in 0..chars.len() {
            if in_english(&spans, i) {
                continue;
            }
            let end = self.letter_and_number(&chars, i).or(dot_file(&chars, i));
            if let Some(end) = end.filter(|&e| !ranges.iter().any(|r| r.0 < e && i < r.1)) {
                ranges.push((i, end));
            }
        }
        for s in spans.iter().filter(|s| s.lang == Lang::Ja) {
            let mut at = s.start;
            while at < s.end {
                let end = (at..s.end)
                    .find(|&i| !chars[i].is_ascii_lowercase())
                    .unwrap_or(s.end);
                let opens = at == 0 || !chars[at - 1].is_ascii_alphanumeric();
                if opens && !ranges.iter().any(|r| r.0 < end && at < r.1) {
                    let done = fin || end < chars.len();
                    let after_english = at > 1
                        && chars[at - 1] == ' '
                        && spans.iter().any(|s| s.lang == Lang::En && s.end == at - 1);
                    if let Some(n) = self.word_with_a_leftover(&chars[at..end], done) {
                        ranges.push((at, at + n));
                    } else if !done
                        && after_english
                        && self.word_with_a_leftover(&chars[at..end], true) == Some(end - at)
                    {
                        ranges.push((at, end));
                    }
                }
                if !ranges.iter().any(|r| r.0 < end && at < r.1) {
                    let done = fin || end < chars.len();
                    let word = self
                        .word_before_a_particle(&chars[at..end], done)
                        .or_else(|| {
                            let ends = chars.get(end).is_none_or(|c| ".,!? ".contains(*c));
                            said_ok(&chars[at..end], done).filter(|_| ends)
                        });
                    if let Some((a, b)) = word {
                        ranges.push((at + a, at + b));
                    }
                }
                at = end + 1;
            }
        }
        ranges.sort_unstable();
        protect_ranges(&ranges, spans)
    }

    fn letter_and_number(&self, chars: &[char], at: usize) -> Option<usize> {
        let digit = |i: usize| chars.get(i).is_some_and(char::is_ascii_digit);
        let opens = at == 0 || !chars[at - 1].is_alphanumeric() && !"-'".contains(chars[at - 1]);
        if !opens || !chars[at].is_ascii_lowercase() || !digit(at + 1) {
            return None;
        }
        let number = (at + 1..chars.len())
            .find(|&i| !digit(i))
            .unwrap_or(chars.len());
        let run = (number..chars.len())
            .find(|&i| !chars[i].is_ascii_lowercase() && !digit(i))
            .unwrap_or(chars.len());
        (number + 1..=run)
            .rev()
            .filter(|_| "aiueo".contains(chars[at]))
            .find(|&end| {
                let word: String = chars[at..end].iter().collect();
                self.tables
                    .word(&word)
                    .is_some_and(|(ja, en)| ja.max(en) >= LETTER_NUMBER_WORD)
            })
            .or(Some(number))
    }

    fn known_word_and_a_particle(
        &self,
        lexicon: &Lexicon,
        typed: &str,
        fin: bool,
        mut spans: Vec<Span>,
    ) -> Vec<Span> {
        let chars: Vec<char> = typed.chars().collect();
        let lower = |i: usize| chars.get(i).is_some_and(char::is_ascii_lowercase);
        let mut at = 0;
        while at < chars.len() {
            let end = (at..chars.len())
                .find(|&i| !lower(i))
                .unwrap_or(chars.len());
            let opens = at == 0
                || !chars[at - 1].is_ascii_alphanumeric()
                    && spans
                        .iter()
                        .any(|s| s.lang == Lang::Ja && (s.start..s.end).contains(&(at - 1)));
            let done = fin || end < chars.len();
            let mut from = if opens { Some(at) } else { None };
            let mut starts: Option<Vec<usize>> = None;
            loop {
                let start = match from.take() {
                    Some(start) => start,
                    None => {
                        let starts =
                            starts.get_or_insert_with(|| words_may_start(&chars, at, end, &spans));
                        match starts.iter().find(|&&start| start >= at) {
                            Some(&start) => start,
                            None => break,
                        }
                    }
                };
                at = start + 1;
                let Some((word, to)) = self.known_word(lexicon, &chars, start, end, done, &spans)
                else {
                    continue;
                };
                let mut read: Vec<Span> = Vec::with_capacity(spans.len() + 2);
                let part = |lang, start, end| Span { lang, start, end };
                for s in spans.iter().filter(|s| s.start < start) {
                    read.push(part(s.lang, s.start, s.end.min(start)));
                }
                read.push(part(Lang::En, start, word));
                read.push(part(Lang::Ja, word, to));
                for s in spans.iter().filter(|s| s.end > to) {
                    read.push(part(s.lang, s.start.max(to), s.end));
                }
                spans = read;
                starts = None;
                at = word;
            }
            at = end + 1;
        }
        spans
    }

    fn is_a_listed_name(&self, word: &[char]) -> bool {
        let word: String = word.iter().collect();
        word.len() >= WORD_BEGUN
            && (self.names.contains_key(&word) || self.romaji_names.contains_key(&word))
    }

    fn name_cut_by_a_word(&self, typed: &str, spans: Vec<Span>) -> Vec<Span> {
        let chars: Vec<char> = typed.chars().collect();
        let mut whole = Vec::new();
        for s in spans.iter().filter(|s| s.lang == Lang::En) {
            let opens = s.start == 0 || !chars[s.start - 1].is_ascii_alphanumeric();
            if !opens || s.end - s.start < 2 {
                continue;
            }
            let end = (s.start..chars.len())
                .find(|&i| !chars[i].is_ascii_lowercase())
                .unwrap_or(chars.len());
            let name = (s.end + 1..=end.min(s.start + KNOWN_WORD_MAX))
                .rev()
                .filter(|&to| {
                    let rest: String = chars[to..end].iter().collect();
                    rest.is_empty()
                        || PARTICLES
                            .iter()
                            .chain(PARTICLES_AFTER_A_KNOWN_WORD)
                            .any(|p| rest.starts_with(p))
                })
                .find(|&to| {
                    let word: String = chars[s.start..to].iter().collect();
                    word.len() > WORD_BEGUN && self.romaji_names.contains_key(&word)
                });
            whole.extend(name.map(|to| (s.start, to)));
        }
        protect_ranges(&whole, spans)
    }

    fn kana_before_capitals(&self, lexicon: &Lexicon, typed: &str, spans: Vec<Span>) -> Vec<Span> {
        if !typed.contains(|c: char| c.is_ascii_uppercase()) {
            return spans;
        }
        let chars: Vec<char> = typed.chars().collect();
        let mut out: Vec<Span> = Vec::with_capacity(spans.len() + 1);
        for (i, &s) in spans.iter().enumerate() {
            let before = out
                .last()
                .copied()
                .filter(|p| p.lang == Lang::Ja && p.end == s.start);
            let after = spans
                .get(i + 1)
                .filter(|n| n.lang == Lang::En && n.start == s.end)
                .map_or(s.end, |n| n.end);
            let Some(cut) = self.kana_up_to_a_capital(lexicon, &chars, before, s, after) else {
                out.push(s);
                continue;
            };
            match out.last_mut() {
                Some(p) if before.is_some() => p.end = cut,
                _ => out.push(Span {
                    lang: Lang::Ja,
                    start: s.start,
                    end: cut,
                }),
            }
            if cut < s.end {
                out.push(Span { start: cut, ..s });
            }
        }
        out
    }

    fn letter_and_a_word(&self, lexicon: &Lexicon, typed: &str, spans: Vec<Span>) -> Vec<Span> {
        if !typed.contains(|c: char| c.is_ascii_uppercase()) {
            return spans;
        }
        let chars: Vec<char> = typed.chars().collect();
        let mut out: Vec<Span> = Vec::with_capacity(spans.len() + 1);
        for (i, &s) in spans.iter().enumerate() {
            let goes_on = spans
                .get(i + 1)
                .is_some_and(|n| n.lang == Lang::En && n.start == s.end);
            let word = &chars[s.start..s.end];
            if s.lang != Lang::En
                || goes_on
                || s.start > 0
                    && chars[s.start - 1].is_ascii_graphic()
                    && out
                        .last()
                        .is_none_or(|p| p.lang != Lang::Ja || p.end != s.start)
                || !self.is_a_letter_and_a_word(lexicon, word)
            {
                out.push(s);
                continue;
            }
            let cut = s.start + 1;
            out.push(Span { end: cut, ..s });
            out.push(Span {
                lang: Lang::Ja,
                start: cut,
                end: s.end,
            });
        }
        let mut read: Vec<Span> = Vec::with_capacity(out.len());
        for s in out {
            match read.last_mut() {
                Some(p) if p.lang == Lang::Ja && s.lang == Lang::Ja && p.end == s.start => {
                    p.end = s.end;
                }
                _ => read.push(s),
            }
        }
        read
    }

    fn is_a_letter_and_a_word(&self, lexicon: &Lexicon, word: &[char]) -> bool {
        let [first, rest @ ..] = word else {
            return false;
        };
        if !first.is_ascii_uppercase()
            || rest.is_empty()
            || !rest.iter().all(char::is_ascii_lowercase)
        {
            return false;
        }
        let whole: String = word.iter().map(|c| c.to_ascii_lowercase()).collect();
        if self.names.contains_key(&whole) {
            return false;
        }
        let seen = self.tables.word(&whole).map_or(0, |(ja, en)| ja + en);
        let said = &whole[1..];
        if *first == 'A' && AFTER_AN_A.contains(&said) || *first == 'O' && said == "gata" {
            return seen < ENGLISH_NOT_A_LABEL;
        }
        let lower: Vec<char> = whole.chars().collect();
        if seen > 0
            || "AIUEO".contains(*first)
            || whole_kana(&lower).is_some_and(|kana| !kana.starts_with(['ん', 'っ']))
        {
            return false;
        }
        whole_kana(rest).is_some_and(|kana| {
            lexicon
                .words(&kana, 1)
                .first()
                .is_some_and(|(_, cost)| *cost <= WORD_AFTER_A_LETTER)
        })
    }

    fn kana_up_to_a_capital(
        &self,
        lexicon: &Lexicon,
        chars: &[char],
        before: Option<Span>,
        s: Span,
        after: usize,
    ) -> Option<usize> {
        if s.lang != Lang::En || s.start > 0 && is_joiner(chars[s.start - 1]) {
            return None;
        }
        let capital = (s.start..after).find(|&c| !chars[c].is_ascii_lowercase())?;
        if capital == s.start || !chars[capital].is_ascii_uppercase() {
            return None;
        }
        let good = capital - s.start > 1 && chars[s.start..capital].iter().all(|&c| c == 'i');
        let cut = if good { s.start + 2 } else { capital };
        if cut > s.end {
            return None;
        }
        let kana = whole_kana(&chars[s.start..cut])?;
        if good {
            return Some(cut);
        }
        let last = if cut == s.end { after } else { s.end };
        let end = (cut..last)
            .find(|&c| !chars[c].is_ascii_alphanumeric())
            .unwrap_or(last);
        let word = |a: usize, b: usize| -> String {
            chars[a..b].iter().map(|c| c.to_ascii_lowercase()).collect()
        };
        let seen = |word: &str| {
            let (ja, en) = self.tables.word(word).unwrap_or_default();
            u64::from(ja) + u64::from(en)
        };
        let english = |n: u64| ENGLISH_COST - ENGLISH_SEEN * ((n + 1) as f64).ln();
        let mut said = String::new();
        if let Some(p) = before {
            for u in romaji_units(&chars[p.start..p.end], true) {
                match u.kind {
                    UnitKind::Kana(k) => said.push_str(&k),
                    _ => said.clear(),
                }
            }
        }
        let skipped = said.chars().count().saturating_sub(KANA_KEPT);
        let said: String = said.chars().skip(skipped).collect();
        let whole = word(s.start, end);
        let times = seen(&whole);
        if (said.is_empty() || cut - s.start > 1) && seen(&word(s.start, cut)) >= KNOWN_LETTERS
            || times == 0 && self.names.contains_key(&whole)
        {
            return None;
        }
        let alone = match said.as_str() {
            "" => 0.0,
            "い" => LONE_I,
            said => self.lexicon_cost(lexicon, said),
        };
        let joined = self.lexicon_cost(lexicon, &format!("{said}{kana}"));
        if kana == "い" && said.ends_with('た') {
            return (joined + UNKNOWN_OVER <= alone).then_some(cut);
        }
        let acronym = end - cut > 1 && !chars[cut..end].iter().any(char::is_ascii_lowercase);
        let rest = english(seen(&word(cut, end))).min(if acronym { ACRONYM } else { f64::MAX });
        let least = if times > 0 { KNOWN_OVER } else { UNKNOWN_OVER };
        (joined + rest + least <= alone + english(times)).then_some(cut)
    }

    fn known_word(
        &self,
        lexicon: &Lexicon,
        chars: &[char],
        at: usize,
        end: usize,
        done: bool,
        spans: &[Span],
    ) -> Option<(usize, usize)> {
        let seen = |a: usize, b: usize| {
            let word: String = chars[a..b].iter().collect();
            let (ja, en) = self.tables.word(&word).unwrap_or_default();
            u64::from(ja) + u64::from(en)
        };
        let english = |n: u64| ENGLISH_COST - ENGLISH_SEEN * ((n + 1) as f64).ln();
        let read = |a: usize, b: usize| {
            let mut kana = String::new();
            let mut stray = 0;
            for u in romaji_units(&chars[a..b], done) {
                match u.kind {
                    UnitKind::Kana(k) => kana.push_str(&k),
                    UnitKind::Pending if !done && a + u.end == end => {}
                    _ => stray += 1,
                }
            }
            (kana, stray)
        };
        let small = |kana: &str| kana.starts_with(['ぁ', 'ぃ', 'ぅ', 'ぇ', 'ぉ']);
        let run = chars[..at]
            .iter()
            .rposition(|c| !c.is_ascii_lowercase())
            .map_or(0, |i| i + 1);
        let before = spans
            .iter()
            .find(|s| s.start < at && s.end > at)
            .map_or(at, |s| s.start.max(run));
        let goes_on = std::cell::OnceCell::new();
        let goes_on = || {
            *goes_on.get_or_init(|| {
                let typed: String = chars[at..end].iter().collect();
                let (ja, en) = self.tables.prefix_counts(&typed);
                ja + en
            })
        };
        let left = std::cell::OnceCell::new();
        let left = || {
            *left.get_or_init(|| {
                let (kana, strays) = read(before, at);
                let cost = self.lexicon_cost(lexicon, &kana) + f64::from(strays) * STRAY_LETTER;
                (cost, strays)
            })
        };
        let mut best: Option<(f64, usize, usize)> = None;
        for word in at + 2..end.min(at + KNOWN_WORD_MAX) {
            let rest: String = chars[word..end].iter().collect();
            let usual = PARTICLES.iter().find(|p| rest.starts_with(*p));
            let more = || {
                PARTICLES_AFTER_A_KNOWN_WORD
                    .iter()
                    .find(|p| at == run && rest.starts_with(*p))
            };
            let Some(particle) = usual.or_else(more) else {
                continue;
            };
            let times = match self.is_a_listed_name(&chars[at..word]) {
                true => seen(at, word).max(LISTED_NAME),
                false => seen(at, word),
            };
            if usual.is_none() && !done && goes_on() * FAR_RARER > times {
                continue;
            }
            let least = match word - at {
                2 if at > 0 && chars[at - 1].is_ascii_lowercase() => KNOWN_LETTERS_INSIDE,
                2 => KNOWN_LETTERS,
                3 => KNOWN_WORD,
                4 => KNOWN_WORD_OF_FOUR,
                _ => KNOWN_LONG_WORD,
            };
            let kana = whole_kana(&chars[at..word]);
            let no_kana = at == 0 && done && kana.is_none();
            let least = match word - at {
                3 if no_kana => NO_KANA_LETTERS,
                4.. if no_kana => NO_KANA_WORD,
                _ => least,
            };
            if times < least || kana.is_some_and(|kana| !small(&kana)) {
                continue;
            }
            let to = spans
                .iter()
                .find(|s| s.lang == Lang::En && s.start >= word + particle.len())
                .map_or(end, |s| s.start.min(end));
            let doubled = chars[word - 1] == 'd' && chars[word] == 'd';
            let mut now = 0.0;
            let mut nonsense = doubled || small(&read(at, end).0);
            let mut japanese = false;
            for s in spans.iter().filter(|s| s.start < to && s.end > at) {
                let (a, b) = (s.start.max(before), s.end.min(to));
                if s.lang == Lang::En {
                    now += english(seen(a, b));
                    nonsense |= b > word;
                } else {
                    let (kana, stray) = read(a, b);
                    japanese = true;
                    nonsense |= stray > left().1;
                    now += if doubled { DOUBLED_D } else { 0.0 };
                    now += self.lexicon_cost(lexicon, &kana) + f64::from(stray) * STRAY_LETTER;
                }
            }
            if !japanese && seen(at, to) * FAR_RARER > times {
                continue;
            }
            let (kana, stray) = read(word, to);
            let after = romaji_units(&chars[word + particle.len()..to], done).len();
            if stray > 0 || !done && !nonsense && after < 2 {
                continue;
            }
            let cost = left().0 + english(times) + self.lexicon_cost(lexicon, &kana);
            if cost + KNOWN_WORD_GAIN < now && best.is_none_or(|b| cost < b.0) {
                best = Some((cost, word, to));
            }
        }
        best.map(|(_, word, to)| (word, to))
    }

    fn word_with_a_leftover(&self, run: &[char], done: bool) -> Option<usize> {
        let first = leftover(run, done)?;
        ((first + 1).max(2)..=run.len()).rev().find(|&n| {
            let word: String = run[..n].iter().collect();
            let least = match n {
                2 if first == 0 || word == "ok" && run.len() > 2 => return false,
                2 | 3 => LEFTOVER_WORD,
                _ => LEFTOVER_LONG_WORD,
            };
            self.tables
                .word(&word)
                .is_some_and(|(ja, en)| ja.max(en) >= least)
                && leftover(&run[n..], done).is_none()
                && !opens_with_a_lone_n(&run[n..])
        })
    }

    fn word_before_a_sign(&self, lexicon: &Lexicon, typed: &str, spans: Vec<Span>) -> Vec<Span> {
        let chars: Vec<char> = typed.chars().collect();
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for end in 2..chars.len() {
            let number = chars[end].is_ascii_digit();
            if !(number || AFTER_A_NAME.contains(&chars[end]))
                || !chars[end - 1].is_ascii_lowercase()
            {
                continue;
            }
            let run = chars[..end]
                .iter()
                .rposition(|c| !c.is_ascii_lowercase())
                .map_or(0, |i| i + 1);
            let english = |a: usize, b: usize| {
                spans
                    .iter()
                    .any(|s| s.lang == Lang::En && s.start <= a && b <= s.end)
            };
            if english(run, end) {
                continue;
            }
            let opens = run == 0
                || match chars[run - 1] {
                    '-' => run > 1 && english(run - 2, run),
                    c => !c.is_ascii_alphanumeric(),
                };
            if opens && self.is_a_word_before_a_sign(lexicon, &chars[run..end], true, number) {
                ranges.push((run, end));
                continue;
            }
            let mut kana = String::new();
            let start = romaji_units(&chars[run..end], true).iter().find_map(|u| {
                let start = run + u.start;
                let after = BEFORE_A_WORD
                    .iter()
                    .chain(BEFORE_A_NOUN)
                    .any(|b| kana.ends_with(b));
                match &u.kind {
                    UnitKind::Kana(k) => kana.push_str(k),
                    _ => kana.clear(),
                }
                (after && self.is_a_word_before_a_sign(lexicon, &chars[start..end], false, number))
                    .then_some(start)
            });
            ranges.extend(start.map(|start| (start, end)));
        }
        protect_ranges(&ranges, spans)
    }

    fn is_a_word_before_a_sign(
        &self,
        lexicon: &Lexicon,
        word: &[char],
        alone: bool,
        number: bool,
    ) -> bool {
        if word.iter().all(|c| *c == word[0]) {
            return false;
        }
        let text: String = word.iter().collect();
        let (ja, en) = self.tables.word(&text).unwrap_or_default();
        let seen = ja + en;
        let known = seen >= if alone { NO_KANA_SEEN } else { LEFTOVER_WORD };
        let Some(kana) = whole_kana(word) else {
            return !PARTICLES.contains(&&text[1..])
                && (alone && word.len() <= WORD_BEGUN || word.len() >= WORD_BEGUN && known);
        };
        if alone && number && text == HASH {
            return true;
        }
        let small = kana.starts_with(|c| "ゃゅょぁぃぅぇぉっゎ".contains(c));
        let named = self.names.contains_key(&text) || self.romaji_names.contains_key(&text);
        if word.len() < if alone { WORD_BEGUN } else { WORD_BEGUN + 1 }
            || !(named || known && en >= NO_KANA_ENGLISH)
            || text.contains("nn")
            || kana.starts_with('ん')
            || small && !alone
        {
            return false;
        }
        let rare = |least: f64| {
            lexicon
                .words(&kana, 1)
                .iter()
                .all(|(_, cost)| f64::from(*cost) >= least)
        };
        small
            || alone && number && seen >= WELL_KNOWN && rare(RARE_IN_KANA)
            || self.lexicon_cost(lexicon, &kana) >= DEAR_IN_KANA
                && (rare(NO_KANA_COST)
                    || alone && self.is_no_word_in_kana(lexicon, &text, &kana, ""))
    }

    fn plural_and_a_particle(&self, typed: &str, mut spans: Vec<Span>) -> Vec<Span> {
        if !typed.contains("sha") {
            return spans;
        }
        let chars: Vec<char> = typed.chars().collect();
        for i in 1..spans.len() {
            let (word, next) = (spans[i - 1], spans[i]);
            if word.lang != Lang::En
                || next.lang != Lang::Ja
                || word.end != next.start
                || word.end - word.start < WORD_BEGUN
                || !chars[next.start..next.end].starts_with(&['s', 'h', 'a'])
                || word.start > 0 && "-_@/:#~\\&+=.".contains(chars[word.start - 1])
            {
                continue;
            }
            let rest: String = chars[next.start + 3..next.end].iter().collect();
            if AFTER_A_COMPANY.iter().any(|p| rest.starts_with(p)) {
                continue;
            }
            let one: String = chars[word.start..word.end].iter().collect();
            let seen = |word: &str| self.tables.word(word).map_or(0, |(ja, en)| ja + en);
            let times = seen(&format!("{one}s"));
            if times >= PLURAL_SEEN
                && seen(&one) <= PLURAL_RARER * times
                && !self.names.contains_key(&one)
            {
                spans[i - 1].end += 1;
                spans[i].start += 1;
            }
        }
        spans
    }

    fn particle_in_a_word(&self, typed: &str, mut spans: Vec<Span>) -> Vec<Span> {
        if spans.iter().all(|s| s.lang == Lang::Ja) {
            return spans;
        }
        let chars: Vec<char> = typed.chars().collect();
        let seen = |word: &[char]| {
            let word: String = word.iter().collect();
            self.tables.word(&word).map_or(0, |(ja, en)| ja + en)
        };
        let mut k = 0;
        while k < spans.len() {
            let s = spans[k];
            k += 1;
            let word = &chars[s.start..s.end];
            let next = spans.get(k).copied();
            let english = |t: Option<Span>| t.is_some_and(|t| t.lang == Lang::En);
            if s.lang == Lang::Ja
                || english(next)
                || english(k.checked_sub(2).map(|j| spans[j]))
                || !word.iter().all(char::is_ascii_lowercase)
                || s.start > 0 && "-_@/:#~\\&+=.".contains(chars[s.start - 1])
                || chars.get(s.end).is_some_and(|c| {
                    c.is_ascii_digit()
                        || c.is_ascii_uppercase()
                        || "-_@/:#~\\&+=(".contains(*c)
                        || *c == '.'
                            && chars
                                .get(s.end + 1)
                                .is_some_and(char::is_ascii_alphanumeric)
                })
            {
                continue;
            }
            let te = word.ends_with(&['t']) && chars[s.end..].starts_with(&['t', 'e']);
            let cut = if te {
                let stem = word.len() - 1;
                (stem >= WORD_BEGUN && seen(&word[..stem]) >= COMMON_WORD).then_some(stem)
            } else {
                let times = seen(word);
                PARTICLES.iter().find_map(|p| {
                    let stem = word.len().checked_sub(p.len())?;
                    let ends = word[stem..].iter().copied().eq(p.chars());
                    let (rare, least) = match stem {
                        0 | 1 => return None,
                        2 if whole_kana(word).is_some() => return None,
                        2 => (RARE_LETTERS, COMMON_LETTERS),
                        _ => (RARE_WORD, COMMON_WORD),
                    };
                    (ends && times <= rare && seen(&word[..stem]) >= least).then_some(stem)
                })
            };
            let Some(cut) = cut.map(|n| s.start + n) else {
                continue;
            };
            spans[k - 1].end = cut;
            match spans.get_mut(k) {
                Some(next) if next.start == s.end => next.start = cut,
                _ => spans.insert(
                    k,
                    Span {
                        lang: Lang::Ja,
                        start: cut,
                        end: s.end,
                    },
                ),
            }
        }
        spans
    }

    fn word_before_a_particle(&self, run: &[char], done: bool) -> Option<(usize, usize)> {
        if self.params.letter_word <= 0.0 {
            return None;
        }
        let to_f = run.windows(3).position(|w| w == ['f', 'w', 'o']);
        let left = leftover(run, done);
        let at = match (left, to_f) {
            (Some(left), Some(f)) => left.min(f),
            (left, f) => left.or(f)?,
        };
        let particle = |rest: &[char]| {
            let rest: String = rest.iter().collect();
            if rest.is_empty() {
                return done;
            }
            PARTICLES
                .iter()
                .any(|p| rest.starts_with(p) || !done && p.starts_with(rest.as_str()))
        };
        let mut starts = Vec::new();
        let mut kana = String::new();
        for u in romaji_units(run, done) {
            if u.start > at {
                break;
            }
            let opens = u.start == 0 && to_f == Some(at);
            if opens || BEFORE_A_WORD.iter().any(|b| kana.ends_with(b)) {
                starts.push(u.start);
            }
            if let UnitKind::Kana(k) = &u.kind {
                kana.push_str(k);
            }
        }
        starts.into_iter().find_map(|a| {
            (at + 1..=run.len())
                .rev()
                .filter(|&b| b - a >= WORD_BEGUN && particle(&run[b..]))
                .find(|&b| {
                    let word: String = run[a..b].iter().collect();
                    let least = if b - a > WORD_BEGUN {
                        INNER_LONG_WORD
                    } else {
                        LEFTOVER_WORD
                    };
                    self.tables
                        .word(&word)
                        .is_some_and(|(ja, en)| ja.max(en) >= least)
                        && leftover(&run[b..], done).is_none()
                })
                .map(|b| (a, b))
        })
    }

    fn file_names(&self, lexicon: &Lexicon, typed: &str, spans: Vec<Span>) -> Vec<Span> {
        if !typed.contains('.') {
            return spans;
        }
        let chars: Vec<char> = typed.chars().collect();
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for dot in (1..chars.len()).filter(|&i| chars[i] == '.') {
            let Some((end, domain)) = name_ending(&chars, dot, &spans) else {
                continue;
            };
            let start = chars[..dot]
                .iter()
                .rposition(|c| !c.is_ascii_lowercase() && *c != '-')
                .map_or(0, |i| i + 1);
            let start = (start..dot)
                .rev()
                .find(|&i| chars[i] == '-' && !chars[i + 1].is_ascii_lowercase())
                .map_or(start, |i| i + 1);
            let start = spans
                .iter()
                .filter(|s| s.lang == Lang::En && s.end < dot)
                .map(|s| s.end)
                .chain(ranges.last().map(|r| r.1))
                .fold(start, usize::max)
                .min(dot);
            let word = &chars[start..dot];
            if spans
                .iter()
                .any(|s| s.lang == Lang::En && s.start <= start && end <= s.end)
            {
                continue;
            }
            let text: String = word.iter().collect();
            let english = self
                .tables
                .word(&text)
                .is_some_and(|(_, en)| domain || en >= FILE_ENGLISH);
            let named = word.is_empty()
                && (chars[dot - 1].is_ascii_digit() || ranges.last().is_some_and(|r| r.1 == dot));
            if !english
                && !named
                && !whole_kana(word).is_some_and(|kana| names_a_file(lexicon, &kana))
            {
                continue;
            }
            let from = if english { start } else { dot };
            let opens = chars[..from]
                .iter()
                .rposition(|c| !(c.is_ascii_lowercase() || c.is_ascii_digit() || "_-".contains(*c)))
                .map_or(0, |i| i + 1)
                .max(ranges.last().map_or(0, |r| r.1));
            ranges.extend(
                (opens..from)
                    .filter(|&i| {
                        chars[i] == '_' || chars[i] == '-' && chars[i + 1].is_ascii_digit()
                    })
                    .map(|i| (i, i + 1)),
            );
            ranges.push((from, end));
        }
        protect_ranges(&ranges, spans)
    }

    fn japanese_in_romaji(
        &self,
        lexicon: &Lexicon,
        typed: &str,
        before: Option<&str>,
        fin: bool,
        spans: Vec<Span>,
    ) -> Vec<Span> {
        if spans.iter().all(|s| s.lang == Lang::Ja) {
            return spans;
        }
        let chars: Vec<char> = typed.chars().collect();
        let english_before = before
            .is_some_and(|b| b.ends_with(char::is_whitespace) && context_lang(b) == Some(Lang::En));
        let joins = |i: usize| {
            chars.get(i).is_some_and(|c| {
                c.is_ascii_digit()
                    || "-_@/:#~\\&+=".contains(*c)
                    || *c == '.' && chars.get(i + 1).is_some_and(|c| c.is_ascii_alphanumeric())
            })
        };
        let begun = |s: Span| {
            let rest = &chars[s.end..];
            let growing = rest.iter().all(char::is_ascii_lowercase);
            let english: String = chars[s.start..s.end].iter().collect();
            if !rest.is_empty()
                && english.len() > WORD_BEGUN
                && self
                    .tables
                    .word(&english)
                    .is_some_and(|(ja, en)| ja + en >= COMMON_WORD)
            {
                return false;
            }
            if fin || !growing || chars.len() - s.start < 4 {
                return false;
            }
            let word: String = chars[s.start..].iter().collect();
            let Some((whole, mostly)) = self.tables.most_used(&word, WORDS_BEGUN) else {
                return false;
            };
            let joined = s.start > 0 && chars[s.start - 1].is_ascii_alphabetic();
            let whole: Vec<char> = whole.chars().collect();
            mostly
                && whole.len() > chars.len() - s.start
                && self.is_japanese_in_romaji(lexicon, &whole, joined)
        };
        let turned = |k: usize| {
            let s = spans[k];
            let english = |t: Option<&Span>| t.is_some_and(|t| t.lang == Lang::En);
            let opens = chars[..s.start].iter().all(|c| *c == ' ');
            s.lang == Lang::En
                && !(opens && english_before)
                && !english(k.checked_sub(1).and_then(|j| spans.get(j)))
                && !english(spans.get(k + 1))
                && s.start.checked_sub(1).is_none_or(|i| !joins(i))
                && !joins(s.end)
                && (self.is_a_long_vowel(&chars[s.start..s.end])
                    || self.is_japanese_in_romaji(
                        lexicon,
                        &chars[s.start..s.end],
                        s.start > 0 && chars[s.start - 1].is_ascii_alphabetic()
                            || chars.get(s.end).is_some_and(char::is_ascii_alphabetic),
                    )
                    || begun(s)
                    || spans.get(k + 1).is_some_and(|next| {
                        next.start == s.end && cuts_a_word(lexicon, &chars[s.start..next.end], s)
                    }))
        };
        let mut out: Vec<Span> = Vec::with_capacity(spans.len());
        let mut after_turned = false;
        for (k, &s) in spans.iter().enumerate() {
            let turns = turned(k);
            let lang = if turns { Lang::Ja } else { s.lang };
            match out.last_mut() {
                Some(last)
                    if (turns || after_turned)
                        && last.lang == Lang::Ja
                        && lang == Lang::Ja
                        && last.end == s.start =>
                {
                    last.end = s.end;
                }
                _ => out.push(Span { lang, ..s }),
            }
            after_turned = turns;
        }
        out
    }

    fn is_a_long_vowel(&self, word: &[char]) -> bool {
        let [vowel, '-', rest @ ..] = word else {
            return false;
        };
        let text: String = word.iter().collect();
        "aiueo".contains(*vowel)
            && rest.len() <= 3
            && whole_kana(rest).is_some()
            && self
                .tables
                .word(&text)
                .is_none_or(|(ja, en)| ja + en <= ROMAJI_LONG_VOWEL)
    }

    fn is_japanese_in_romaji(&self, lexicon: &Lexicon, word: &[char], inside: bool) -> bool {
        if word.len() < 4
            || !word
                .iter()
                .all(|c| c.is_ascii_lowercase() && !"lxqv".contains(*c))
        {
            return false;
        }
        let text: String = word.iter().collect();
        let Some((ja, en)) = self.tables.word(&text) else {
            return false;
        };
        let far_more = en.saturating_mul(ROMAJI_FAR_MORE) <= ja;
        let may_be_a_loan = en <= ROMAJI_LOAN && ja <= ROMAJI_LOAN_SEEN;
        if en > ROMAJI_ENGLISH && !far_more && !may_be_a_loan {
            return false;
        }
        let Some(kana) = whole_kana(word) else {
            return false;
        };
        let n = kana.chars().count();
        if n < 3 {
            return false;
        }
        let words = lexicon.words(&kana, 4);
        let as_typed = |w: &str| w.is_ascii() && w.eq_ignore_ascii_case(&text);
        if words.first().is_some_and(|(w, _)| as_typed(w)) {
            return false;
        }
        if let Some((word, cost)) = words.iter().find(|(w, _)| !w.is_ascii()).or(words.first()) {
            let own = word
                .chars()
                .any(|c| matches!(c, 'ぁ'..='ん') || crate::reading_align::is_kanji(c));
            let loan = may_be_a_loan
                && n >= 4
                && word.chars().all(|c| matches!(c, 'ァ'..='ヺ' | 'ー'))
                && *cost <= ROMAJI_WORD;
            if en > ROMAJI_ENGLISH {
                return loan || far_more && own && *cost <= ROMAJI_OWN_COMMON;
            }
            if *cost <= ROMAJI_WORD
                || own && (en <= 1 || far_more) && ja < ROMAJI_BRAND && *cost <= ROMAJI_OWN_WORD
                || n >= 5 && en <= 1 && *cost <= ROMAJI_LONG_WORD * n as f32
            {
                return true;
            }
        }
        if en > ROMAJI_ENGLISH {
            return false;
        }
        if text.starts_with("auto") || ENGLISH_ENDINGS.iter().any(|e| text.ends_with(e)) {
            return false;
        }
        let each = if inside { ROMAJI_INSIDE } else { ROMAJI_PHRASE };
        let english = |w: &str| {
            self.tables
                .word(w)
                .is_some_and(|(_, en)| en >= ROMAJI_COMPOUND)
        };
        n >= 5
            && en <= 1
            && ja < ROMAJI_PHRASE_SEEN
            && self.lexicon_cost(lexicon, &kana) <= each * n as f64
            && !(3..text.len() - 2).any(|i| english(&text[..i]) && english(&text[i..]))
    }

    /// A Latin word the model knows (as often as `kana_word_floor`) that
    /// romaji reads wholly as kana inside a Japanese span of `spans`
    /// (`issue` いっすえ, `made` まで) is English where its kana cost as
    /// Japanese more than `kana_word` over its cost among Latin words: the
    /// reading lexicon's cheapest words over the kana with
    /// `kana_word_window` kana each side, less those over the sides alone
    /// (まで is a particle, cheap; いっすえ is 一 + 据え, dear). The kana
    /// model reads kana by threes and finds いっすえ about as likely as
    /// Japanese goes; a word over it is what tells. Of words that overlap,
    /// the one by the most.
    fn kana_words(&self, lexicon: &Lexicon, typed: &str, fin: bool, spans: Vec<Span>) -> Vec<Span> {
        let p = &self.params;
        let chars: Vec<char> = typed.chars().collect();
        let mut out = Vec::with_capacity(spans.len());
        for span in spans {
            if span.lang != Lang::Ja || span.end - span.start < 3 {
                out.push(span);
                continue;
            }
            let done = fin || span.end < chars.len();
            let units = romaji_units(&chars[span.start..span.end], done);
            // the kana before each unit, and whether the unit is a kana
            let mut kana: Vec<char> = Vec::new();
            let mut at: Vec<usize> = Vec::with_capacity(units.len() + 1);
            for u in &units {
                at.push(kana.len());
                match &u.kind {
                    UnitKind::Kana(k) => kana.extend(k.chars()),
                    UnitKind::Char(c) => kana.push(*c),
                    UnitKind::Pending => {}
                }
            }
            at.push(kana.len());
            let window = p.kana_word_window as usize;
            let mut flips: Vec<(f64, usize, usize)> = Vec::new();
            for i in 0..units.len() {
                let a = span.start + units[i].start;
                let mut begun = vec![self.tables.all_words()];
                for j in i + 1..=units.len() {
                    let u = &units[j - 1];
                    if !matches!(u.kind, UnitKind::Kana(_)) {
                        break;
                    }
                    let b = span.start + u.end;
                    if b - a > 15 {
                        break;
                    }
                    let own_n = (chars[b - u.end + u.start..b] == ['n', 'n'])
                        .then(|| match chars.get(b).filter(|_| b < span.end) {
                            Some('i') => Some('に'),
                            Some('o') => Some('の'),
                            _ => None,
                        })
                        .flatten();
                    let b = b - usize::from(own_n.is_some());
                    if b - a < 3 || !chars[a..b].iter().all(|c| c.is_ascii_alphabetic()) {
                        continue;
                    }
                    let word: String = chars[a..b].iter().map(|c| c.to_ascii_lowercase()).collect();
                    for k in begun.len()..=word.len() {
                        let words = begun[k - 1];
                        let letter = word.as_bytes()[k - 1];
                        begun.push(self.tables.words_going_on(words, k - 1, letter));
                    }
                    let freq = self
                        .known_among(begun[word.len()], &word)
                        .filter(|&f| f >= p.kana_word_floor);
                    let (ka, kb) = (at[i], at[j]);
                    let before = |b: &&str| ends_in(&kana[..ka], b);
                    let long = b - a >= LONG_WORD;
                    let opens = if ka == 0 {
                        a == 0 || !chars[a - 1].is_ascii_alphanumeric()
                    } else {
                        BEFORE_A_NOUN.iter().any(before) || long && WORD_AFTER.iter().any(before)
                    };
                    let after_a_word = || opens || stands_after_a_word(lexicon, &kana, ka, kb);
                    let stands = |as_ja: f64| {
                        if !opens && (ka == 0 || !long) {
                            return false;
                        }
                        let rest = &chars[b..span.end];
                        let read: String = kana[kb..].iter().take(2).collect();
                        let goes_on = || {
                            (1..=2).any(|n| {
                                let longer: String = kana[ka..].iter().take(kb - ka + n).collect();
                                lexicon.has_word(&longer)
                            })
                        };
                        let particle = PARTICLES.iter().any(|p| starts_in(rest, p))
                            || PARTICLES_AFTER_A_KNOWN_WORD
                                .iter()
                                .any(|p| starts_in(rest, p))
                                && !goes_on()
                            || b - a > WORD_BEGUN
                                && (AFTER_NONSENSE.iter().any(|p| starts_in(rest, p))
                                    || matches!(rest.first(), Some(',' | '.'))
                                        && (ka == 0
                                            || BEFORE_A_WORD
                                                .iter()
                                                .chain(BEFORE_A_NOUN)
                                                .any(before)))
                                && !goes_on();
                        let dear = if particle && freq.is_some() {
                            DEAR_IN_KANA
                        } else {
                            NONSENSE_IN_KANA
                        };
                        as_ja >= dear && (particle || SURU.contains(&read.as_str()))
                    };
                    if freq.is_none()
                        && !(stands(f64::MAX)
                            && (self.is_english_like_romaji(&word)
                                || self.is_dear_in_kana(
                                    lexicon,
                                    &word,
                                    &kana[ka..kb].iter().collect::<String>(),
                                ))
                            && after_a_word())
                    {
                        continue;
                    }
                    // its kana as the word alone spells them: not a doubled
                    // consonant's first letter after it (`bit` of `bitto`)
                    let alone = romaji_units(&chars[a..b], true);
                    let mut spelled = String::new();
                    for u in &alone {
                        match &u.kind {
                            UnitKind::Kana(k) => spelled.push_str(k),
                            _ => spelled.push('#'),
                        }
                    }
                    // nor a word whose kana start inside a Japanese one
                    // (`npo` of でんぽう, んぽ: ん and small kana end the
                    // kana before them)
                    // (nor one of no kana: a table's entry may put none)
                    if !spelled.chars().eq(kana[ka..kb].iter().copied())
                        || kana[ka..kb]
                            .first()
                            .is_none_or(|&c| "んゃゅょぁぃぅぇぉっゎ".contains(c))
                    {
                        continue;
                    }
                    // nor one beside a letter the Japanese leaves: a slip of
                    // the romaji is there, which the word is likelier part
                    // of (げたをぬいdせお: not SEO)
                    let leftover = |u: Option<&crate::composing_text::RomajiUnit>| {
                        u.is_some_and(|u| match u.kind {
                            UnitKind::Char(c) => c.is_ascii_alphabetic(),
                            UnitKind::Pending => done,
                            UnitKind::Kana(_) => false,
                        })
                    };
                    if leftover(i.checked_sub(1).and_then(|k| units.get(k)))
                        || leftover(units.get(j))
                    {
                        continue;
                    }
                    let from = if window == 0 {
                        0
                    } else {
                        ka.saturating_sub(window)
                    };
                    let to = if window == 0 {
                        kana.len()
                    } else {
                        (kb + window).min(kana.len())
                    };
                    let all: String = kana[from..to].iter().collect();
                    let left: String = kana[from..ka].iter().collect();
                    let right: String = match own_n {
                        Some(n) => std::iter::once(&n)
                            .chain(&kana[(kb + 1).min(to)..to])
                            .collect(),
                        None => kana[kb..to].iter().collect(),
                    };
                    let as_ja = self.lexicon_cost(lexicon, &all)
                        - self.lexicon_cost(lexicon, &left)
                        - self.lexicon_cost(lexicon, &right);
                    let mut by = match (own_n, freq) {
                        (None, Some(freq)) => as_ja + freq.ln() - p.kana_word,
                        _ => 0.0,
                    };
                    if by <= 0.0
                        && stands(as_ja)
                        && self.is_no_word_in_kana(lexicon, &word, &spelled, &right)
                        && after_a_word()
                    {
                        by = f64::MIN_POSITIVE;
                    }
                    if by > 0.0 {
                        flips.push((by, a, b));
                    }
                }
            }
            let whole: Vec<(usize, usize)> = flips
                .iter()
                .filter(|&&(by, _, _)| by == f64::MIN_POSITIVE)
                .map(|&(_, a, b)| (a, b))
                .collect();
            flips.retain(|&(_, a, b)| {
                !whole
                    .iter()
                    .any(|&(x, y)| x <= a && b <= y && (x, y) != (a, b))
            });
            // the words by the most first, none over another
            flips.sort_by(|x, y| y.0.total_cmp(&x.0));
            let mut taken: Vec<(usize, usize)> = Vec::new();
            for &(_, a, b) in &flips {
                if taken.iter().all(|&(x, y)| b <= x || y <= a) {
                    taken.push((a, b));
                }
            }
            taken.sort_unstable();
            let mut pos = span.start;
            for (a, b) in taken {
                if pos < a {
                    out.push(Span {
                        lang: Lang::Ja,
                        start: pos,
                        end: a,
                    });
                }
                out.push(Span {
                    lang: Lang::En,
                    start: a,
                    end: b,
                });
                pos = b;
            }
            if pos < span.end {
                out.push(Span {
                    lang: Lang::Ja,
                    start: pos,
                    end: span.end,
                });
            }
        }
        out
    }

    fn is_english_like_romaji(&self, word: &str) -> bool {
        ENGLISH_LIKE_ROMAJI.contains(&word)
            || word.len() >= 4 && self.romaji_names.contains_key(word)
    }

    fn is_dear_in_kana(&self, lexicon: &Lexicon, word: &str, kana: &str) -> bool {
        self.tables
            .word(word)
            .is_some_and(|(ja, en)| ja + en >= NO_KANA_SEEN && en >= NO_KANA_ENGLISH)
            && !word.contains("nn")
            && self.lexicon_cost(lexicon, kana) >= NO_KANA_COST
            && lexicon
                .words(kana, 1)
                .iter()
                .all(|(_, cost)| f64::from(*cost) >= NO_KANA_COST)
    }

    fn is_no_word_in_kana(&self, lexicon: &Lexicon, word: &str, kana: &str, right: &str) -> bool {
        let seen = self.tables.word(word).map_or(0, |(ja, en)| ja + en);
        if seen < LEFTOVER_WORD
            && !self.is_english_like_romaji(word)
            && !self.is_dear_in_kana(lexicon, word, kana)
        {
            return false;
        }
        let words = lexicon.words(kana, 1);
        let kanji = |text: &str| text.starts_with(crate::reading_align::is_kanji);
        let Some((best, cost)) = words.first() else {
            return !lexicon
                .convert(kana, 1)
                .first()
                .is_some_and(|(text, cost)| {
                    kanji(text) && text.ends_with(['て', 'た']) && *cost < NO_WORD
                });
        };
        *cost >= NO_WORD
            && (!kanji(best)
                || word == "token"
                || lexicon
                    .convert(&format!("{kana}{right}"), 1)
                    .first()
                    .is_none_or(|(text, _)| !kanji(text)))
    }

    /// The reading lexicon's cheapest conversion of `kana` (0 for none).
    fn lexicon_cost(&self, lexicon: &Lexicon, kana: &str) -> f64 {
        if kana.is_empty() {
            return 0.0;
        }
        let id = lexicon.id();
        if let Some(&c) = self
            .lexicon_costs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .by_lexicon
            .get(&id)
            .and_then(|m| m.get(kana))
        {
            return c;
        }
        let cost = lexicon.convert(kana, 1).first().map_or(
            f64::from(crate::lexicon::KANA_COST) * kana.chars().count() as f64,
            |c| f64::from(c.1),
        );
        let mut cache = self.lexicon_costs.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len >= LEXICON_COSTS {
            cache.by_lexicon.clear();
            cache.len = 0;
        }
        if cache
            .by_lexicon
            .entry(id)
            .or_default()
            .insert(kana.to_string(), cost)
            .is_none()
        {
            cache.len += 1;
        }
        cost
    }

    /// A letter the Japanese of `spans` (whose cost is `cost`) leaves (ぶg
    /// for `bug`, kぴ for `kpi`) read with the letters around it as a Latin
    /// word the model knows, English, where that costs at most
    /// `letter_word` over the best, the cheapest first, up to three: the
    /// letter model finds such a word about as likely as a slip of romaji,
    /// which leaves a letter too, but a slip rarely makes a word.
    fn letter_words(
        &self,
        typed: &str,
        before: Option<&str>,
        fin: bool,
        mut spans: Vec<Span>,
        mut cost: f64,
    ) -> (Vec<Span>, f64) {
        let limit = self.params.letter_word;
        if limit <= 0.0 {
            return (spans, cost);
        }
        let chars: Vec<char> = typed.chars().collect();
        for _ in 0..3 {
            let mut best: Option<(f64, Vec<Span>, f64)> = None;
            for span in spans.iter().filter(|s| s.lang == Lang::Ja) {
                // the letters the Japanese shown leaves: only a word over one
                // is read again (most spans have none, and cost nothing)
                let done = fin || span.end < chars.len();
                let left: Vec<usize> = romaji_units(&chars[span.start..span.end], done)
                    .iter()
                    .filter(|u| match u.kind {
                        UnitKind::Char(c) => c.is_ascii_alphabetic(),
                        UnitKind::Pending => done,
                        UnitKind::Kana(_) => false,
                    })
                    .map(|u| span.start + u.start)
                    // a laugh after Japanese (`ねw`, `だよww`), not the end
                    // of a word (`new`): no English word ends so after kana
                    .filter(|&l| !trailing_laugh(&chars, span.start, l))
                    .collect();
                let two = self.params.letter_word_floor2 > 0.0;
                for &l in &left {
                    for a in l.saturating_sub(14).max(span.start)..=l {
                        let shortest = if two { 2 } else { 3 };
                        for b in (a + shortest).max(l + 1)..=(a + 15).min(span.end) {
                            if !chars[a..b].iter().all(|c| c.is_ascii_alphabetic()) {
                                break;
                            }
                            let word: String =
                                chars[a..b].iter().map(|c| c.to_ascii_lowercase()).collect();
                            let floor = if b - a == 2 {
                                self.params.letter_word_floor2
                            } else {
                                self.params.letter_word_floor
                            };
                            if !self.known(&word).is_some_and(|f| f >= floor) {
                                continue;
                            }
                            let mut mask = vec![None; chars.len()];
                            mask[span.start..span.end].fill(Some(Lang::Ja));
                            mask[a..b].fill(Some(Lang::En));
                            let (flipped, fcost) =
                                self.segment_masked(typed, before, fin, Some(&mask));
                            let gap = fcost - cost;
                            if gap <= limit && best.as_ref().is_none_or(|(g, _, _)| gap < *g) {
                                best = Some((gap, flipped, fcost));
                            }
                        }
                    }
                }
            }
            let Some((_, flipped, fcost)) = best else {
                break;
            };
            spans = flipped;
            cost = fcost;
        }
        (spans, cost)
    }

    fn word_over_a_cut(
        &self,
        typed: &str,
        before: Option<&str>,
        fin: bool,
        lexicon: Option<&Lexicon>,
        mut spans: Vec<Span>,
        mut cost: f64,
    ) -> Vec<Span> {
        let limit = self.params.letter_word;
        if limit <= 0.0 {
            return spans;
        }
        let chars: Vec<char> = typed.chars().collect();
        for _ in 0..2 {
            let mut best: Option<(f64, Vec<Span>, f64)> = None;
            for (from, a, b) in self.words_cut(&chars, fin, &spans) {
                let mut mask = vec![None; chars.len()];
                mask[a..b].fill(Some(Lang::En));
                let (read, whole) = self.segment_masked(typed, before, fin, Some(&mask));
                let gap = whole - cost;
                let digraph = matches!(chars[b - 1], 'c' | 's') && chars.get(b) == Some(&'h');
                if best.as_ref().is_none_or(|(least, _, _)| gap < *least)
                    && (gap <= limit && !digraph && stands_alone(&chars, fin, &read, (from..=a, b))
                        || gap <= CUT_WORD_WITHIN
                            && stands_between_words(&chars, fin, lexicon, &read, (a, b)))
                {
                    best = Some((gap, read, whole));
                }
            }
            let Some((_, read, whole)) = best else {
                break;
            };
            spans = read;
            cost = whole;
        }
        spans
    }

    fn words_cut(&self, chars: &[char], fin: bool, spans: &[Span]) -> Vec<(usize, usize, usize)> {
        let seen = |a: usize, b: usize| {
            let word: String = chars[a..b].iter().collect();
            self.tables.word(&word).map_or(0, |(ja, en)| ja + en)
        };
        let mut cuts: Vec<(usize, usize, u32, bool)> = Vec::new();
        for (i, s) in spans.iter().enumerate() {
            if s.lang == Lang::En {
                let letter = s.end - s.start == 1;
                let now = if letter { 0 } else { seen(s.start, s.end) };
                cuts.push((s.start, s.end, now, true));
                continue;
            }
            let done = fin || i + 1 < spans.len();
            if let Some(l) = leftover(&chars[s.start..s.end], done) {
                cuts.push((s.start, s.start + l + 1, 0, false));
            }
        }
        let mut found = Vec::new();
        for (from, cut, now, english) in cuts {
            for a in from.max(cut.saturating_sub(14))..cut {
                let inside = english && a > from;
                if inside && now >= LEFTOVER_LONG_WORD {
                    break;
                }
                let (long, known) = match inside {
                    true => (WORD_BEGUN + 1, COMMON_WORD),
                    false => (WORD_BEGUN, LEFTOVER_LONG_WORD.max(now + 1)),
                };
                for b in (a + long).max(cut + usize::from(english))..=(a + 15).min(chars.len()) {
                    if !chars[a..b].iter().all(char::is_ascii_lowercase) {
                        break;
                    }
                    let digraph = matches!(chars[b - 1], 'c' | 's') && chars.get(b) == Some(&'h');
                    if !(digraph && inside)
                        && seen(a, b) >= known
                        && whole_kana(&chars[a..b]).is_none()
                    {
                        found.push((if inside { from } else { a }, a, b));
                    }
                }
            }
        }
        found
    }

    /// `segment` with the language of some chars fixed (`mask`, a language
    /// or `None` for each char), and the cost of the best segmentation so,
    /// before its spans are read again (particles split, words protected):
    /// what the bench's `gap` compares a case's expected reading with.
    pub(crate) fn segment_masked(
        &self,
        typed: &str,
        before: Option<&str>,
        fin: bool,
        mask: Option<&[Option<Lang>]>,
    ) -> (Vec<Span>, f64) {
        // The state after a span: Japanese, English, or Japanese that an
        // English span follows right away (its cost has the odds of `@`).
        const JA: usize = 0;
        const EN: usize = 1;
        const JA_EN: usize = 2;
        const INF: f64 = f64::INFINITY;
        let chars: Vec<char> = typed.chars().collect();
        let n = chars.len();
        let p = &self.params;
        let reaches = |lang: Lang| {
            mask.map(|m| {
                let mut to = vec![n; n + 1];
                for i in (0..n).rev() {
                    to[i] = if m[i].is_none_or(|l| l == lang) {
                        to[i + 1]
                    } else {
                        i
                    };
                }
                to
            })
        };
        let (ja_reaches, en_reaches) = (reaches(Lang::Ja), reaches(Lang::En));
        if n <= MAX_EN {
            let mut kept = self.english_costs.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.now.is_empty() || !kept.before.is_empty() {
                *kept = EnglishCosts::default();
            }
        }
        // whether chars[a..b] may be read as `lang`
        let allowed = |lang: Lang, a: usize, b: usize| {
            let to = match lang {
                Lang::Ja => &ja_reaches,
                Lang::En => &en_reaches,
            };
            to.as_ref().is_none_or(|to| b <= to[a])
        };
        let mut romaji: Option<(usize, usize, RomajiCosts)> = None;
        let context_spaced = before.is_some_and(|b| b.ends_with(char::is_whitespace));
        let context = before
            .and_then(context_lang)
            .map(|l| match l {
                Lang::Ja => JA,
                Lang::En => EN,
            })
            .filter(|&l| l == EN || context_spaced || goes_on_from_a_word(&chars));
        let goes_on_in_japanese = context_spaced
            && opens_with_particle(&chars)
            && before.is_some_and(words_inside_japanese);
        let only_a_particle = goes_on_in_japanese && is_particle_alone(&chars);
        // The context's last two chars as the kana model reads them: the
        // odds of `@` after them, and the kana that go on from them.
        let context_kana: [char; 2] = {
            let tail: Vec<char> = before
                .unwrap_or("")
                .chars()
                .rev()
                .take(2)
                .map(context_class)
                .collect();
            [*tail.get(1).unwrap_or(&'^'), *tail.first().unwrap_or(&'^')]
        };
        // best[pos][state]: cost of chars[..pos] with a span ending at pos;
        // back[pos][state]: (span start, state before it, `None` at the
        // start of the input).
        let mut best = vec![[INF; 3]; n + 1];
        let mut back: Vec<[(usize, Option<usize>); 3]> = vec![[(0, None); 3]; n + 1];
        let upper_before: Vec<usize> = std::iter::once(0)
            .chain(chars.iter().scan(0, |acc, c| {
                *acc += c.is_ascii_uppercase() as usize;
                Some(*acc)
            }))
            .collect();
        let lone_kana = is_one_kana(&chars);
        let voiced_d = lone_kana && context != Some(EN) && matches!(chars[..], ['d', 'i' | 'u']);
        for start in 0..n {
            if chars[start] == ' ' {
                continue;
            }
            // Spaces before `start` are skipped over.
            let mut from = start;
            while from > 0 && chars[from - 1] == ' ' {
                from -= 1;
            }
            let first = from == 0;
            let spaced = if first { context_spaced } else { from < start };
            // The states a span starting here may follow, with their cost;
            // the context's language stands before the input.
            let entry: Vec<(Option<usize>, f64)> = if first {
                vec![(context, 0.0)]
            } else {
                [JA, EN, JA_EN]
                    .into_iter()
                    .filter(|&s| best[from][s].is_finite())
                    .map(|s| (Some(s), best[from][s]))
                    .collect()
            };
            let seg_end = chars[start..]
                .iter()
                .position(|&c| c == ' ')
                .map_or(n, |k| start + k);
            // Romaji before a space is done (`think so`: no kana is coming
            // for the k).
            let seg_fin = fin || seg_end < n;
            // Sentence punctuation right after an English word, up to a
            // space or the end (`a pen.`, `hello,`): English goes on past
            // it. As Japanese it is the kana model's 。, likely after kana,
            // which turned `this is a pen.` into Japanese: here it costs what
            // the kana model gives it after a Latin word (Google。), with no
            // switch. After a sentence's end Japanese may start as freely.
            // Whether it shows as `.` or 。 is the sentence's
            // (`english_punctuation`).
            if !spaced
                && !first
                && is_sentence_punct(chars[start])
                && best[start][EN].is_finite()
                && allowed(Lang::En, start, start + 1)
            {
                let end = (start..n)
                    .find(|&k| !is_sentence_punct(chars[k]))
                    .unwrap_or(n);
                if end == n || chars[end] == ' ' {
                    let mut ctx = ['@', '@'];
                    let mut cost = best[start][EN];
                    for &c in &chars[start..end] {
                        // the corpus readings end and split sentences with
                        // 。、 only
                        let class = match c {
                            '.' | '!' | '?' => '。',
                            _ => '、',
                        };
                        cost += self.tables.kana_cost(ctx[0], ctx[1], class);
                        ctx = [ctx[1], class];
                    }
                    let ends = chars[start..end]
                        .iter()
                        .any(|c| matches!(c, '.' | '!' | '?'));
                    for state in [EN, JA].into_iter().filter(|&s| s == EN || ends) {
                        if cost < best[end][state] {
                            best[end][state] = cost;
                            back[end][state] = (start, Some(EN));
                        }
                    }
                }
            }
            let mut update = |end: usize, state: usize, cost: f64, prev: Option<usize>| {
                if cost < best[end][state] {
                    best[end][state] = cost;
                    back[end][state] = (start, prev);
                }
            };
            // Japanese spans, read from a reading's start or, right after
            // English, from a Latin word.
            let opens = first && context != Some(EN);
            let mut fresh = None;
            let mut after_latin = None;
            let mut after_context = None;
            for &(prev, c0) in &entry {
                // 0: from a reading's start, 1: from a Latin word, 2: on
                // from the context's kana
                let (enter, read) = match prev {
                    None => (0.0, 0),
                    Some(JA) if first && !spaced => (0.0, 2),
                    // after a space Japanese starts over
                    Some(JA) if first || spaced => (0.0, 0),
                    Some(EN) if spaced && chars[start].is_ascii_digit() => (0.0, 0),
                    Some(EN) if first && goes_on_in_japanese => (0.0, 0),
                    Some(EN) if first && context_spaced => {
                        (p.switch_out.min(OUT_OF_ENGLISH_AFTER_A_SPACE), 0)
                    }
                    Some(EN) => (p.switch_out, if spaced { 0 } else { 1 }),
                    // Japanese right after Japanese is one span; JA_EN
                    // is followed by English
                    _ => continue,
                };
                if !allowed(Lang::Ja, start, start + 1) {
                    continue;
                }
                if romaji.as_ref().is_none_or(|(_, end, _)| *end != seg_end) {
                    let costs = RomajiCosts::new(&chars[start..seg_end], seg_fin);
                    romaji = Some((start, seg_end, costs));
                }
                let Some((base, _, part)) = romaji.as_mut() else {
                    continue;
                };
                let at = start - *base;
                let costs: &Vec<(usize, f64, f64)> = match read {
                    1 => after_latin.get_or_insert_with(|| {
                        self.ja_costs(part, at, seg_end == n, ['@', '@'], opens)
                    }),
                    2 => after_context.get_or_insert_with(|| {
                        self.ja_costs(part, at, seg_end == n, context_kana, opens)
                    }),
                    _ => fresh.get_or_insert_with(|| {
                        self.ja_costs(part, at, seg_end == n, ['^', '^'], opens)
                    }),
                };
                for &(len, cost, to_latin) in costs {
                    let end = start + len;
                    if !allowed(Lang::Ja, start, end) {
                        continue;
                    }
                    let cost = c0
                        + enter
                        + cost
                        + p.upper * (upper_before[end] - upper_before[start]) as f64;
                    update(end, JA, cost, prev);
                    if end < seg_end {
                        update(end, JA_EN, cost + to_latin, prev);
                    }
                }
            }
            if first && (only_a_particle || voiced_d) {
                continue;
            }
            // English spans.
            let mut en_costs: Option<Ends> = None;
            for &(prev, c0) in &entry {
                let enter = match prev {
                    None => p.start_en,
                    Some(EN) if spaced => 0.0,
                    Some(EN) => p.en_en,
                    // right after the context's Japanese: the odds of `@`
                    // after its kana
                    Some(JA) if first && !spaced => {
                        p.switch_in + self.tables.kana_cost(context_kana[0], context_kana[1], '@')
                    }
                    Some(JA) if spaced => p.switch_in,
                    Some(JA_EN) if !spaced => p.switch_in,
                    _ => continue,
                };
                let costs = en_costs.get_or_insert_with(|| {
                    let to = seg_end.min(start + MAX_EN);
                    if to < n && to == start + MAX_EN {
                        self.en_costs_again(&chars[start..to])
                    } else {
                        Arc::new(self.en_costs(&chars[start..to], !fin && to == n))
                    }
                });
                for &(len, cost) in costs.iter() {
                    if lone_kana && len < n {
                        continue;
                    }
                    if allowed(Lang::En, start, start + len) {
                        update(start + len, EN, c0 + enter + cost, prev);
                    }
                }
            }
        }
        // Trailing spaces belong to no span.
        let mut end = n;
        while end > 0 && chars[end - 1] == ' ' {
            end -= 1;
        }
        let mut state = if best[end][EN] < best[end][JA] {
            EN
        } else {
            JA
        };
        let total = best[end][state];
        let mut spans = Vec::new();
        while end > 0 {
            if !best[end][state].is_finite() {
                // Unreachable (only spaces): give up on segmenting.
                let all = Span {
                    lang: Lang::Ja,
                    start: 0,
                    end: n,
                };
                return (vec![all], total);
            }
            let (start, prev) = back[end][state];
            let lang = if state == EN { Lang::En } else { Lang::Ja };
            spans.push(Span { lang, start, end });
            let mut from = start;
            while from > 0 && chars[from - 1] == ' ' {
                from -= 1;
            }
            end = from;
            match prev {
                Some(s) if end > 0 => state = s,
                _ => break,
            }
        }
        spans.reverse();
        lone_i(&chars, &mut spans);
        let spans = self.split_particles(&chars, spans, fin);
        let mut spans = protect(&chars, spans);
        // the punctuation English went on past is Japanese's (、。) until
        // `cased` reads its sentence
        for s in &mut spans {
            if chars[s.start..s.end].iter().all(|&c| is_sentence_punct(c)) {
                s.lang = Lang::Ja;
            }
        }
        (spans, total)
    }

    /// An English span the model does not know as a word that ends in a
    /// particle read as romaji (`Ollamade`, `Qwenno`) is English up to it
    /// and Japanese from it (Ollama + で): the letter model alone finds
    /// such a word as likely as the split. Of several splits, the first
    /// (Ollama + のです, not Ollamano + です); a word it knows (`code`,
    /// `piano`) stays whole.
    fn split_particles(&self, chars: &[char], spans: Vec<Span>, fin: bool) -> Vec<Span> {
        let mut out: Vec<Span> = Vec::with_capacity(spans.len() + 1);
        let mut todo: std::collections::VecDeque<Span> = spans.into();
        while let Some(span) = todo.pop_front() {
            if span.lang != Lang::En {
                out.push(span);
                continue;
            }
            // Japanese right after it reads on from the particle.
            let next_ja = todo
                .front()
                .is_some_and(|n| n.lang == Lang::Ja && n.start == span.end);
            let rest_end = if next_ja {
                todo.front().map_or(span.end, |n| n.end)
            } else {
                span.end
            };
            match self.particle_split(chars, span, rest_end, fin) {
                Some((at, None)) => {
                    if next_ja {
                        todo.pop_front();
                    }
                    out.push(Span { end: at, ..span });
                    out.push(Span {
                        lang: Lang::Ja,
                        start: at,
                        end: rest_end,
                    });
                }
                // a capital after the particle starts English again
                // (Tealium + の + CDP), which may split in turn
                Some((at, Some(capital))) => {
                    out.push(Span { end: at, ..span });
                    out.push(Span {
                        lang: Lang::Ja,
                        start: at,
                        end: capital,
                    });
                    todo.push_front(Span {
                        start: capital,
                        ..span
                    });
                }
                None => match self.sentence_split(
                    chars,
                    span,
                    rest_end,
                    fin,
                    before_kana(&out, chars, span),
                ) {
                    Some(at) => {
                        if next_ja {
                            todo.pop_front();
                        }
                        out.push(Span { end: at, ..span });
                        out.push(Span {
                            lang: Lang::Ja,
                            start: at,
                            end: rest_end,
                        });
                    }
                    None => out.push(span),
                },
            }
        }
        out
    }

    /// Where a word the model knows, typed in lowercase, reads better as a
    /// commoner word and romaji (`dlsite`: dl + して, not the name DLsite):
    /// the word's cost against the shorter word's and the kana after a
    /// Latin word, with no switch back to Japanese counted (the sentence
    /// is the commoner text). Typed with Shift it stays (English meant).
    /// `before`: the kana right before the word (`^` none), as the kana
    /// model reads on from it.
    fn sentence_split(
        &self,
        chars: &[char],
        span: Span,
        rest_end: usize,
        fin: bool,
        before: char,
    ) -> Option<usize> {
        let p = &self.params;
        let word: String = chars[span.start..span.end].iter().collect();
        if !word.chars().all(|c| c.is_ascii_lowercase()) {
            return None;
        }
        let rest_fin = fin && rest_end == chars.len();
        // the kana of `chars[from..rest_end]`, but for romaji still being
        // typed; `None` when it does not read as kana
        let kana_from = |from: usize| {
            let units = romaji_units(&chars[from..rest_end], rest_fin);
            let mut kana = String::new();
            for (i, u) in units.iter().enumerate() {
                match &u.kind {
                    UnitKind::Kana(k) => kana.push_str(k),
                    UnitKind::Pending
                        if !rest_fin && i + 1 == units.len() && rest_end == chars.len() => {}
                    _ => return None,
                }
            }
            Some(kana)
        };
        // the kana model's cost of `kana` after the Latin word
        let after_latin = |kana: &str| {
            let mut ctx = [before, '@'];
            let mut cost = 0.0;
            for c in kana.chars() {
                cost += self.tables.kana_cost(ctx[0], ctx[1], c);
                ctx = [ctx[1], c];
            }
            cost
        };
        // what follows counts both ways (DLsite + で, not DL + してで)
        let whole = -(p.known * self.known(&word)?).ln() + after_latin(&kana_from(span.end)?);
        (span.start + 2..span.end.saturating_sub(1))
            .filter_map(|at| {
                let head: String = chars[span.start..at].iter().collect();
                let head = -(p.known * self.known(&head)?).ln();
                let kana = kana_from(at)?;
                // a form of する (DLして, OKした): a Latin word's commonest
                // use in Japanese
                if !SURU.iter().any(|f| kana.starts_with(f)) {
                    return None;
                }
                Some((at, head + after_latin(&kana) - p.sentence))
            })
            .filter(|&(_, cost)| cost < whole)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(at, _)| at)
    }

    /// Where `span` (English) splits before a particle, Japanese running on
    /// to `rest_end` or to a capital in the span (where English starts
    /// again, also returned); see `split_particles`.
    fn particle_split(
        &self,
        chars: &[char],
        span: Span,
        rest_end: usize,
        fin: bool,
    ) -> Option<(usize, Option<usize>)> {
        let word: String = chars[span.start..span.end].iter().collect();
        // the last run of letters: `Wi-Fino` splits in `Fino`
        let run_start = chars[span.start..span.end]
            .iter()
            .rposition(|c| !c.is_ascii_alphabetic())
            .map_or(span.start, |k| span.start + k + 1);
        let run: String = chars[run_start..span.end].iter().collect();
        if self.knows(&word) || self.knows(&run) {
            return None;
        }
        // at least two letters stay English
        (run_start + 2..span.end.saturating_sub(1)).find_map(|at| {
            // a particle typed in lowercase (Shift marks English)
            let typed: String = chars[at..span.end].iter().collect();
            if !PARTICLES.iter().any(|p| typed.starts_with(p)) {
                return None;
            }
            let capital = (at + 1..span.end).find(|&k| chars[k].is_ascii_uppercase());
            let end = capital.unwrap_or(rest_end);
            let rest_fin = capital.is_some() || fin && rest_end == chars.len();
            // the rest reads as kana, but for romaji still being typed
            let units = romaji_units(&chars[at..end], rest_fin);
            let reads = units.iter().enumerate().all(|(i, u)| match u.kind {
                UnitKind::Kana(_) => true,
                UnitKind::Pending => !rest_fin && i + 1 == units.len() && end == chars.len(),
                UnitKind::Char(_) => false,
            });
            // what stays is English (no joiner at its end) and, before a
            // capital, the word up to it is no word as a whole (Photo +
            // Shop is not Pho + と + Shop) and what follows is English
            let stays = self
                .en_costs(&chars[span.start..at], false)
                .last()
                .is_some_and(|(len, _)| span.start + len == at);
            let ok = match capital {
                None => true,
                Some(capital) => {
                    let from = (run_start..at)
                        .rev()
                        .find(|&k| chars[k].is_ascii_uppercase())
                        .unwrap_or(run_start);
                    let whole: String = chars[from..capital].iter().collect();
                    !self.knows(&whole)
                        && self
                            .en_costs(&chars[capital..span.end], !fin && span.end == chars.len())
                            .last()
                            .is_some_and(|(len, _)| capital + len == span.end)
                }
            };
            (reads && stays && ok).then_some((at, capital))
        })
    }

    /// For every `end` (1..=len): the cost of `chars[..end]` as Japanese,
    /// and of a Latin word right after it. The kana are read on from `ctx`
    /// (`^` a reading's start, `@` a Latin word).
    /// `last`: `chars` runs to the end of the input (not to a space).
    fn ja_costs(
        &self,
        part: &mut RomajiCosts,
        from: usize,
        last: bool,
        ctx: [char; 2],
        opens: bool,
    ) -> Vec<(usize, f64, f64)> {
        let p = &self.params;
        let fin = part.fin;
        let RomajiCosts {
            chars, units, seen, ..
        } = part;
        let chars = &chars[from..];
        let mut out = Vec::with_capacity(chars.len());
        let mut ctx = ctx;
        let mut cost = 0.0;
        let mut pos = 0;
        let mut left_over = 0usize;
        // kana read so far: a lone `w` is a laugh after a word or more of
        // them (けどねw), not after one (`how`: ほ + w)
        let mut kana_seen = 0usize;
        let mut to_latin = self.tables.kana_cost(ctx[0], ctx[1], '@');
        while pos < chars.len() {
            let read = &units[from + pos];
            let unit = pos..read.end - from;
            // An end inside this unit leaves its letters unread.
            for end in pos + 1..unit.end {
                out.push((end, cost + p.leftover * (end - unit.start) as f64, to_latin));
            }
            if let Some(step) = seen[from + pos].iter().find(|s| s.ctx == ctx) {
                kana_seen += step.kana;
                cost += step.cost;
                ctx = step.after;
                to_latin = step.to_latin;
                out.push((unit.end, cost, to_latin));
                pos = unit.end;
                continue;
            }
            let before = ctx;
            let mut add = |c: char| {
                let step = self.tables.kana_cost(ctx[0], ctx[1], c);
                ctx = [ctx[1], c];
                step
            };
            let kana_before = kana_seen;
            let step = match read.kind.clone() {
                UnitKind::Kana(kana) => {
                    kana_seen += kana.chars().count();
                    let symbol = if kana.chars().all(|c| kana_class(c) == '#') {
                        p.leftover
                    } else {
                        0.0
                    };
                    symbol + kana.chars().map(|c| add(kana_class(c))).sum::<f64>()
                }
                // a laugh after Japanese (`ねw`, `なあwww`, whose first w
                // reads っ): one cost for the run, as typed
                _ if p.laugh > 0.0
                    && (fin || unit.end < chars.len())
                    && chars[unit.start].eq_ignore_ascii_case(&'w')
                    && trailing_laugh(chars, 0, unit.start)
                    && laugh_ends(chars, unit.start, last)
                    && (kana_seen >= 2 || laugh_run(chars, unit.start) >= 2) =>
                {
                    let first =
                        unit.start == 0 || !chars[unit.start - 1].eq_ignore_ascii_case(&'w');
                    if first {
                        p.laugh
                    } else {
                        0.0
                    }
                }
                UnitKind::Char(c) if c.is_ascii_alphabetic() => {
                    left_over += 1;
                    p.leftover + p.leftover_more * (left_over - 1) as f64
                }
                // Digits are the same in either language; the kana after
                // them starts over (3じ).
                UnitKind::Char(c) if c.is_ascii_digit() || is_decimal_point(chars, unit.start) => {
                    ctx = ['^', '^'];
                    p.digit
                }
                // A sentence ends: the model read one sentence per reading,
                // so the next starts over (。 then こ is no rare pair).
                UnitKind::Char(c @ ('.' | '!' | '?')) => {
                    let end = add(kana_class(c)) + add('$');
                    ctx = ['^', '^'];
                    end
                }
                UnitKind::Char(c @ ('(' | '[' | '{' | '<')) => {
                    let mark = add(kana_class(c));
                    ctx = ['^', '^'];
                    mark
                }
                UnitKind::Char(c) => add(kana_class(c)),
                UnitKind::Pending if fin => p.leftover * (unit.end - unit.start) as f64,
                // Romaji still being typed: the odds of a kana it may become.
                UnitKind::Pending => {
                    let typed: String = chars[unit.start..unit.end].iter().collect();
                    let odds: f64 = pending_kana(&typed)
                        .into_iter()
                        .map(|k| (-self.tables.kana_cost(ctx[0], ctx[1], k)).exp())
                        .sum();
                    let drawn_out = typed == "x" && ctx[0] != '^' && ctx[1] == 'ね';
                    let small = !drawn_out && typed.starts_with(['x', 'l', 'X', 'L']);
                    -odds.max(f64::MIN_POSITIVE).ln() + if small { p.pending_small } else { 0.0 }
                }
            };
            let mark = match read.kind {
                _ if !opens || pos > 0 && is_sentence_punct(chars[pos - 1]) => None,
                _ if !chars[pos..].iter().all(|&c| is_sentence_punct(c)) => None,
                UnitKind::Char('.') if is_decimal_point(chars, pos) => None,
                UnitKind::Char('.' | '!' | '?') => Some('。'),
                UnitKind::Char(c) if is_sentence_punct(c) => Some('、'),
                _ => None,
            };
            let step = mark.map_or(step, |m| step.min(self.tables.kana_cost('@', '@', m)));
            cost += step;
            to_latin = self.tables.kana_cost(ctx[0], ctx[1], '@');
            if opens && from == 0 && pos == 0 && chars[0] == '/' {
                ctx = ['^', '^'];
                to_latin = to_latin.min(p.start_en - p.switch_in);
            }
            let by_ctx_alone = match read.kind {
                UnitKind::Kana(_) => true,
                UnitKind::Pending => !fin,
                UnitKind::Char(_) => false,
            };
            if by_ctx_alone {
                seen[from + pos].push(KanaStep {
                    ctx: before,
                    cost: step,
                    after: ctx,
                    to_latin,
                    kana: kana_seen - kana_before,
                });
            }
            out.push((unit.end, cost, to_latin));
            pos = unit.end;
        }
        out
    }

    /// The cost as English of every prefix `chars[..len]` that can be
    /// English, as `(len, cost)`. Each prefix is word pieces joined by
    /// symbols (`example.com`, `e-mail`), starting and ending with a letter
    /// or digit, with a letter in it. `growing`: the whole of `chars` may
    /// still be being typed (its last piece costs as a word's start).
    fn en_costs(&self, chars: &[char], growing: bool) -> Vec<(usize, f64)> {
        let p = &self.params;
        let mut out = Vec::new();
        if !chars.first().is_some_and(|c| c.is_ascii_alphanumeric()) {
            return out;
        }
        // completed pieces, and joiners so far
        let mut done = 0.0;
        let mut joiners = 0usize;
        let mut has_letter = false;
        let mut whole = String::new();
        let mut piece = Piece::default();
        for (k, &c) in chars.iter().enumerate() {
            if is_decimal_point(chars, k) && chars.get(k + 1).is_some_and(char::is_ascii_digit) {
                whole.push(c);
                continue;
            }
            if is_joiner(c) {
                // Joiners stand alone, but for a URL's `://` and `++`.
                if k > 0 && is_joiner(chars[k - 1]) {
                    let url = matches!(&chars[k - 1..], [':', '/', '/', ..])
                        || chars[k - 1] == '/' && c == '/'
                        || chars[k - 1] == '+' && c == '+';
                    if !url {
                        break;
                    }
                }
                if !piece.is_empty() {
                    done += self.piece_cost(&piece, false, true);
                    piece = Piece::default();
                }
                joiners += 1;
                whole.push(c);
                // `+` may end a word (NAD+, C++)
                if c == '+' && has_letter {
                    let mut cost = done + p.symbol * joiners as f64;
                    if let Some(known) = self.known(&whole) {
                        cost = cost.min(-(p.known * known).ln());
                    }
                    out.push((k + 1, cost));
                }
                continue;
            }
            // and `#` after a letter (C#, F#)
            if c == '#' && !piece.is_empty() && has_letter {
                let cost =
                    done + self.piece_cost(&piece, false, true) + p.symbol * (joiners + 1) as f64;
                out.push((k + 1, cost));
                break;
            }
            if !c.is_ascii_alphanumeric() {
                break;
            }
            has_letter |= c.is_ascii_alphabetic();
            piece.push(c, self);
            whole.push(c.to_ascii_lowercase());
            if !has_letter {
                continue;
            }
            let len = k + 1;
            if len <= 2 && matches!(chars, ['x', 'a' | 'i' | 'u' | 'e' | 'o', ..]) {
                continue;
            }
            if matches!(chars[k..], ['w', 'o', ..]) && number_unit(&piece.typed, false) {
                continue;
            }
            piece.value = letter_unit(&piece.typed, chars.get(len));
            let ends = c.is_ascii_uppercase() && self.may_end(&piece.lower, &chars[len..]);
            let mut cost = done
                + self.piece_cost(&piece, growing && len == chars.len(), ends)
                + p.symbol * joiners as f64;
            // A word with its joiners (e-mail, node.js) may be a word of its own.
            if joiners > 0 {
                if let Some(known) = self.known(&whole) {
                    cost = cost.min(-(p.known * known).ln());
                }
            }
            out.push((len, cost));
        }
        out
    }

    fn en_costs_again(&self, chars: &[char]) -> Ends {
        let kept = || self.english_costs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ends) = kept().get(chars) {
            return ends;
        }
        let ends = Arc::new(self.en_costs(chars, false));
        kept().put(chars.into(), ends.clone());
        ends
    }

    fn may_end(&self, word: &str, rest: &[char]) -> bool {
        if rest
            .first()
            .is_some_and(|c| c.is_ascii_uppercase() || "aiueo".contains(*c))
        {
            return false;
        }
        let Some(seen) = self.known(word) else {
            return false;
        };
        let mut longer = word.to_string();
        !rest
            .iter()
            .take_while(|c| c.is_ascii_lowercase())
            .take(WORD_GOES_ON)
            .any(|&c| {
                longer.push(c);
                self.known(&longer).is_some_and(|known| known > seen)
            })
    }

    /// Cost of a word piece, or with `prefix` of any word it starts; with
    /// its case breaks.
    fn piece_cost(&self, piece: &Piece, prefix: bool, ends: bool) -> f64 {
        let p = &self.params;
        // a name as it is written has no case break (DLsite, as the casing
        // writes dlsite and the composition is read again on Space)
        let written = self
            .names
            .get(&piece.lower)
            .is_some_and(|(name, _, _)| *name == piece.typed);
        if piece.digits {
            let breaks = if written {
                0.0
            } else {
                p.case_break * piece.breaks as f64
            };
            return breaks + p.digit * piece.lower.len() as f64;
        }
        let (known, letters) = if prefix {
            (self.prefix_mass(piece.words), piece.letters)
        } else {
            let end = self.tables.letters_cost(piece.ctx[0], piece.ctx[1], '$');
            let known = self.known_among(piece.words, &piece.lower);
            (known.unwrap_or(0.0), piece.letters + end)
        };
        let is_a_unit = p.unit > 0.0 && (piece.value || number_unit(&piece.typed, prefix));
        let known = if is_a_unit { known.max(p.unit) } else { known };
        let prob = p.known * known + (1.0 - p.known) * (-letters).exp();
        let oov = if known == 0.0 && !piece.typed.chars().any(|c| c.is_ascii_uppercase()) {
            p.oov
        } else {
            0.0
        };
        // A word as it is written (a name of the names dictionary) has no
        // case break: those count against romaji and an acronym run
        // together (`gaDJ`, `kunoTsama`). Nor has a word the model knows
        // written as `iOS`, `eSIM` (an `i` or `e` before capitals: another
        // known word typed so, `toSS` for toss, is romaji and an acronym), or
        // camel-cased (`PayPay`, `iPhone`).
        let typed = piece.typed.as_bytes();
        let ie = typed.len() >= if prefix { 2 } else { 3 }
            && matches!(typed[0], b'i' | b'e')
            && typed[1].is_ascii_uppercase();
        let written = written || is_a_unit || prefix && self.starts_a_cased_name(&piece.typed);
        let breaks = if written || known > 0.0 && ie {
            0.0
        } else {
            p.case_break * piece.breaks as f64
        };
        let capitalized = ends && !prefix && known > 0.0 && typed[0].is_ascii_uppercase();
        let camel = if written || known > 0.0 && ie {
            0.0
        } else {
            let end = !capitalized
                && piece.last[0].is_ascii_lowercase()
                && piece.last[1].is_ascii_uppercase();
            p.camel * piece.camel as f64 + if end { p.upper.max(p.camel) } else { 0.0 }
        };
        breaks + camel + oov - prob.max(f64::MIN_POSITIVE).ln()
    }

    /// The frequency of the words starting with `prefix` (lowercase).
    fn prefix_mass(&self, words: (usize, usize)) -> f64 {
        let p = &self.params;
        let (ja, en) = self.tables.counts_in(words);
        p.ja_text * ja as f64 / self.tables.ja_total()
            + (1.0 - p.ja_text) * en as f64 / self.tables.en_total()
    }

    /// Whether `word` (any case) is a Latin word of the model's text or a
    /// name of its names dictionary.
    pub fn knows(&self, word: &str) -> bool {
        let lower = word.to_ascii_lowercase();
        self.tables.word(&lower).is_some() || self.name_weight(&lower).is_some()
    }

    /// `known` of `word` in any case (for the bench).
    #[cfg(feature = "tuning")]
    pub(crate) fn frequency(&self, word: &str) -> Option<f64> {
        self.known(&word.to_ascii_lowercase())
    }

    /// The frequency of a lowercase word among Latin words, if seen; else
    /// a name's (`name_weight`).
    fn known(&self, word: &str) -> Option<f64> {
        self.known_as(word, self.tables.word(word))
    }

    fn known_among(&self, words: (usize, usize), word: &str) -> Option<f64> {
        self.known_as(word, self.tables.word_first_of(words, word))
    }

    fn known_as(&self, word: &str, seen: Option<(u32, u32)>) -> Option<f64> {
        let p = &self.params;
        match seen {
            Some((ja, en)) => Some(
                p.ja_text * ja as f64 / self.tables.ja_total()
                    + (1.0 - p.ja_text) * en as f64 / self.tables.en_total(),
            ),
            None => self.name_weight(word).map(|weight| p.name * weight),
        }
    }

    /// The weight of a name (lowercase) that tells English from romaji: of
    /// four chars or more and not an acronym (UIC, RAAD, Py would make
    /// English of the romaji around them: かんとUIC); the others only give
    /// their case.
    fn name_weight(&self, word: &str) -> Option<f64> {
        self.name_weight_of(word)
    }

    pub(crate) fn typed_cost(&self, typed: &str) -> f64 {
        self.segment_masked(typed, None, false, None).1
    }

    /// −ln P of `kana` as a reading by the kana model (start and end
    /// included): how Japanese-like it reads (typo correction's judge).
    pub fn kana_cost(&self, kana: &str) -> f64 {
        let chars: Vec<char> = std::iter::once('^')
            .chain(std::iter::once('^'))
            .chain(kana.chars().map(kana_class))
            .chain(std::iter::once('$'))
            .collect();
        chars
            .windows(3)
            .map(|w| self.tables.kana_cost(w[0], w[1], w[2]))
            .sum()
    }

    fn name_weight_of(&self, word: &str) -> Option<f64> {
        self.names
            .get(word)
            .filter(|(name, _, _)| word.len() >= 4 && name.chars().any(|c| c.is_ascii_lowercase()))
            .map(|&(_, weight, _)| weight)
    }

    /// How `word` (lowercase) is written when typed so, as `names` says: as
    /// its name, unless the name is lowercase (the dictionary gives an
    /// ordinary word, apple, its lowercase form when the word is better
    /// known than the name) or a common one (an acronym, a word too: OK,
    /// Word), which no dictionary decides (`acronym` does the acronyms).
    fn name_case(&self, word: &str, names: NameCase) -> Option<&str> {
        let (name, _, common) = self
            .names
            .get(word)
            .or_else(|| self.romaji_names.get(word))?;
        (names != NameCase::Off && !common && name != word).then_some(name.as_str())
    }

    fn slash_list_case(&self, word: &str, names: NameCase) -> Option<String> {
        if names == NameCase::Off || !word.contains('/') {
            return None;
        }
        let parts: Vec<&str> = word.split('/').collect();
        if !(2..=4).contains(&parts.len()) {
            return None;
        }
        let mut proper = false;
        let mut out = Vec::with_capacity(parts.len());
        for part in parts {
            if part.is_empty()
                || !part.starts_with(|c: char| c.is_ascii_alphabetic())
                || !part
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '#'))
            {
                return None;
            }
            let (name, _, common) = self
                .names
                .get(part)
                .or_else(|| self.romaji_names.get(part))?;
            if name == part || name.chars().count() != part.chars().count() {
                return None;
            }
            proper |= !common;
            out.push(name.as_str());
        }
        proper.then(|| out.join("/"))
    }

    /// `typed` segmented (`segment`) and cased as shown, as `casing` says:
    /// the English spans' letters with their case, and an English
    /// sentence's punctuation as English (see the module docs). Char for
    /// char: a position in it is one in `typed`.
    pub fn cased(
        &self,
        typed: &str,
        before: Option<&str>,
        fin: bool,
        casing: Casing,
    ) -> (Vec<char>, Vec<Span>) {
        self.cased_with(typed, before, fin, casing, None)
    }

    /// `cased` segmenting with the reading lexicon (`segment_with`).
    pub fn cased_with(
        &self,
        typed: &str,
        before: Option<&str>,
        fin: bool,
        casing: Casing,
        lexicon: Option<&Lexicon>,
    ) -> (Vec<char>, Vec<Span>) {
        let mut chars: Vec<char> = typed.chars().collect();
        let mut spans = self.segment_with(typed, before, fin, lexicon);
        if after_a_space(&chars, before)
            .any(|(a, b)| chars[a..b].iter().any(char::is_ascii_alphabetic))
        {
            return (chars, spans);
        }
        let sentence = if casing.sentences {
            english_sentence(&chars, &spans, before)
        } else {
            0
        };
        spans = with_short_units(&chars, spans);
        if casing.names != NameCase::Off {
            spans = with_volts(&chars, &spans);
            for span in spans.iter().filter(|s| s.lang == Lang::En) {
                unit_case(&mut chars, &spans, span);
            }
        }
        for (k, span) in spans.iter().enumerate().filter(|(_, s)| s.lang == Lang::En) {
            // a unit after a number stays (100km, 173cm, m2), and so does
            // what follows a dot (sitemap1.xml)
            if span.start > 0 && matches!(chars[span.start - 1], '0'..='9' | '.') {
                continue;
            }
            let after_a_capital = k > 0
                && spans[k - 1].end == span.start
                && typed
                    .chars()
                    .nth(span.start - 1)
                    .is_some_and(|c| c.is_ascii_uppercase());
            let word = &mut chars[span.start..span.end];
            if after_a_capital || word.iter().any(|c| c.is_ascii_uppercase()) {
                continue;
            }
            let lower: String = word.iter().collect();
            // a word with joiners as a whole only: example.com, not
            // Example.com
            if let Some(list) = self.slash_list_case(&lower, casing.names) {
                if k >= sentence {
                    for (c, n) in word.iter_mut().zip(list.chars()) {
                        *c = n;
                    }
                }
            } else if let Some(name) = self.name_case(&lower, casing.names) {
                // in an English sentence only a name with a capital inside
                // (iPhone, GitHub): `the word`, `it works` are words
                let inner = name.chars().skip(1).any(|c| c.is_ascii_uppercase())
                    && name.chars().any(|c| c.is_ascii_lowercase());
                if k >= sentence || inner {
                    for (c, n) in word.iter_mut().zip(name.chars()) {
                        *c = n;
                    }
                }
            } else if casing.names == NameCase::Acronyms
                // a name the dictionary writes in lowercase is one (npm, tmux)
                && self
                    .names
                    .get(&lower)
                    .or_else(|| self.romaji_names.get(&lower))
                    .is_none_or(|(name, _, _)| name != &lower)
                && acronym(word, k < sentence)
            {
                word.iter_mut().for_each(|c| c.make_ascii_uppercase());
            }
        }
        english_case(&mut chars, &mut spans[..sentence], before.unwrap_or(""));
        if casing.sentences {
            english_punctuation(&chars, &mut spans, before.unwrap_or(""));
        }
        (chars, spans)
    }
}

struct RomajiCosts {
    chars: Vec<char>,
    fin: bool,
    units: Vec<RomajiUnit>,
    seen: Vec<Vec<KanaStep>>,
}

struct KanaStep {
    ctx: [char; 2],
    cost: f64,
    after: [char; 2],
    to_latin: f64,
    kana: usize,
}

impl RomajiCosts {
    fn new(chars: &[char], fin: bool) -> Self {
        let romaji = Romaji::new(chars, fin);
        Self {
            chars: chars.to_vec(),
            fin,
            units: (0..chars.len()).map(|i| romaji.unit_at(i)).collect(),
            seen: (0..chars.len()).map(|_| Vec::new()).collect(),
        }
    }
}

/// What `MixedModel::cased` cases (`[frontend] name_case`, `sentence_case`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Casing {
    pub names: NameCase,
    pub sentences: bool,
}

impl Default for Casing {
    fn default() -> Self {
        Self {
            names: NameCase::Acronyms,
            sentences: true,
        }
    }
}

/// Acronyms that read as words but Japanese text writes in capitals (ok,
/// api): no spelling tells them from a word.
const READ_ACRONYMS: &[&str] = &[
    "ok", "api", "ai", "id", "it", "url", "os", "ui", "ux", "iot", "seo", "gif", "diy", "ip",
    "ram", "lan",
];

/// Words of no vowel, or that no rule below reads, that are no acronyms:
/// interjections, placeholders (xx), and units, written in lowercase (or
/// as kW, which the typed letters do not tell).
const NOT_ACRONYMS: &[&str] = &[
    "hmm", "shh", "nth", "brr", "psst", "pst", "tsk", "zzz", "grr", "hm", "mm", "sh", "ok", "xx",
    "xxx", "yy", "km", "cm", "mm", "kg", "mg", "ml", "dl", "kl", "kw", "kwh", "mw", "hz", "khz",
    "mhz", "ghz", "kcal", "kb", "kbps", "mbps", "gbps", "dpi", "fps", "rpm", "ppm", "lx", "db",
];

/// Consonants an English word may start with (bl, str: `pronounceable`).
const ONSETS: &[&str] = &[
    "bl", "br", "ch", "cl", "cr", "dr", "dw", "fl", "fr", "gl", "gn", "gr", "kn", "kr", "ph", "pl",
    "pr", "ps", "sc", "sh", "sk", "sl", "sm", "sn", "sp", "st", "sw", "th", "tr", "tw", "wh", "wr",
    "chr", "sch", "scr", "shr", "sph", "spl", "spr", "squ", "str", "thr",
];

/// Consonants an English word may end with (nd, rst), a plural `s` aside.
const CODAS: &[&str] = &[
    "bb", "ch", "ck", "ct", "dd", "ff", "ft", "gh", "gg", "ld", "lf", "lk", "ll", "lm", "ln", "lp",
    "lt", "lv", "mb", "mn", "mp", "nc", "nd", "ng", "nk", "nn", "nt", "nx", "ph", "pt", "rb", "rc",
    "rd", "rf", "rg", "rk", "rl", "rm", "rn", "rp", "rr", "rt", "rv", "sh", "sk", "sm", "sp", "ss",
    "st", "th", "tt", "wd", "wl", "wn", "xt", "zz", "lch", "nch", "rch", "tch", "nth", "rth",
    "mpt", "rst", "dth", "ght", "nct", "lth",
];

/// Whether a run of lowercase letters can be read as an English word: a
/// vowel (y but at the start), the consonants before the first and after
/// the last a word may start and end with, and no q but before u.
fn pronounceable(w: &[char]) -> bool {
    let vowel = |i: usize| matches!(w[i], 'a' | 'e' | 'i' | 'o' | 'u') || w[i] == 'y' && i > 0;
    let (Some(first), Some(last)) = (
        (0..w.len()).find(|&i| vowel(i)),
        (0..w.len()).rev().find(|&i| vowel(i)),
    ) else {
        return false;
    };
    if w.iter()
        .enumerate()
        .any(|(i, &c)| c == 'q' && w.get(i + 1) != Some(&'u'))
    {
        return false;
    }
    let onset: String = w[..first].iter().collect();
    let mut coda: String = w[last + 1..].iter().collect();
    if coda.len() >= 2 && coda.ends_with('s') {
        coda.pop();
    }
    (onset.len() <= 1 || ONSETS.contains(&onset.as_str()))
        && (coda.len() <= 1 || CODAS.contains(&coda.as_str()))
}

/// Whether `word` (an English span typed in lowercase) is an acronym: two
/// to four letters (five with no vowel: https), a number after them or not
/// (mp3, gpt-4), that cannot be read as an English word (pc, sns, kpi,
/// usb, faq) or are a written one (`READ_ACRONYMS`: ok, api; not in an
/// English sentence, where it, id are words). A longer word that cannot be
/// read is a name more often (ctags, zylqa).
pub fn acronym(word: &[char], in_sentence: bool) -> bool {
    let letters = word.iter().take_while(|c| c.is_ascii_lowercase()).count();
    let rest = &word[letters..];
    let number = rest.strip_prefix(&['-']).unwrap_or(rest);
    let vowelless = || !word[..letters].iter().any(|c| "aeiouy".contains(*c));
    if !(2..=5).contains(&letters)
        || letters == 5 && !vowelless()
        || !number.iter().all(|c| c.is_ascii_digit())
    {
        return false;
    }
    let w: String = word[..letters].iter().collect();
    if NOT_ACRONYMS.contains(&w.as_str()) {
        return !in_sentence && READ_ACRONYMS.contains(&w.as_str());
    }
    !pronounceable(&word[..letters]) || !in_sentence && READ_ACRONYMS.contains(&w.as_str())
}

impl Casing {
    pub fn of(frontend: &crate::config::FrontendCfg) -> Self {
        Self {
            names: frontend.name_case,
            sentences: frontend.sentence_case,
        }
    }
}

/// Whether `candidate` has the Latin words of `reading` as they are, in
/// order, with the English punctuation right after them (`pen.`, `hello,`:
/// the reading has `,` `.` only where they are English, 、。 elsewhere). The
/// engine passes them through; a candidate that changed one is a
/// misconversion.
pub fn keeps_latin(reading: &str, candidate: &str) -> bool {
    // a full-width word is the same word (`symbol_width = "auto"`)
    let candidate: String = candidate.chars().map(crate::postprocess::to_half).collect();
    let mut rest = candidate.as_str();
    for word in reading
        .split(|c: char| !(c.is_ascii_alphanumeric() || is_joiner(c) || is_sentence_punct(c)))
        .filter(|w| w.chars().any(|c| c.is_ascii_alphabetic()))
    {
        // as a word of its own: no letter or digit glued on (Hhello)
        let alone = |i: usize| {
            !rest[..i].ends_with(|c: char| c.is_ascii_alphanumeric())
                && !rest[i + word.len()..].starts_with(|c: char| c.is_ascii_alphanumeric())
        };
        match rest.match_indices(word).map(|(i, _)| i).find(|&i| alone(i)) {
            Some(i) => rest = &rest[i + word.len()..],
            None => return false,
        }
    }
    true
}

/// A word piece of an English span read so far.
#[derive(Default)]
struct Piece {
    lower: String,
    /// As typed, its case kept.
    typed: String,
    /// The letter model's cost of its chars, and its context after them.
    letters: f64,
    ctx: [char; 2],
    digits: bool,
    /// The last two chars, for case breaks: two capitals then lowercase
    /// (`SCmo`, an acronym then romaji), but for a plural `s` at the end
    /// (`PCs`), counted once the piece goes on; lowercase then two capitals
    /// (`gaDJ`, romaji then an acronym).
    last: [char; 2],
    breaks: usize,
    s_break: bool,
    /// Lowercase, a capital, then lowercase or a digit (`oTs`, `oG1`).
    camel: usize,
    value: bool,
    words: (usize, usize),
}

impl Piece {
    fn is_empty(&self) -> bool {
        self.lower.is_empty()
    }

    fn push(&mut self, c: char, model: &MixedModel) {
        if self.lower.is_empty() {
            self.ctx = ['^', '^'];
            self.digits = true;
            self.last = [NONE, NONE];
            self.words = model.tables.all_words();
        }
        if self.s_break {
            self.breaks += 1;
            self.s_break = false;
        }
        if self.last[0].is_ascii_uppercase()
            && self.last[1].is_ascii_uppercase()
            && c.is_ascii_lowercase()
        {
            if c == 's' {
                self.s_break = true;
            } else {
                self.breaks += 1;
            }
        }
        // lowercase, then capitals (`gaDJ`, `sateLEC`: romaji, then an
        // acronym)
        if self.last[0].is_ascii_lowercase()
            && self.last[1].is_ascii_uppercase()
            && c.is_ascii_uppercase()
        {
            self.breaks += 1;
        }
        if self.last[0].is_ascii_lowercase()
            && self.last[1].is_ascii_uppercase()
            && (c.is_ascii_lowercase() || c.is_ascii_digit())
        {
            self.camel += 1;
        }
        self.last = [self.last[1], c];
        self.digits &= c.is_ascii_digit();
        let lower = c.to_ascii_lowercase();
        self.words = model
            .tables
            .words_going_on(self.words, self.lower.len(), lower as u8);
        self.lower.push(lower);
        self.typed.push(c);
        let class = letter_class(lower);
        self.letters += model.tables.letters_cost(self.ctx[0], self.ctx[1], class);
        self.ctx = [self.ctx[1], class];
    }
}

fn opens_with_a_lone_n(run: &[char]) -> bool {
    matches!(run, ['n', next, ..] if !"aiueoyn".contains(*next))
}

/// A lone `i` (at the input's start or after a space) is English when a space
/// and English follow it (`i think so`, `and i love it`): い before an
/// English word is next to never meant. Followed by nothing or by Japanese
/// it stays い.
fn lone_i(chars: &[char], spans: &mut [Span]) {
    for k in 0..spans.len().saturating_sub(1) {
        let (span, next) = (spans[k], spans[k + 1]);
        if span.lang == Lang::Ja
            && chars[span.start..span.end] == ['i']
            && (span.start == 0 || chars[span.start - 1] == ' ')
            && chars.get(span.end) == Some(&' ')
            && next.lang == Lang::En
        {
            spans[k].lang = Lang::En;
        }
    }
}

/// The ranges of `chars` never read as romaji (Meltype's protected spans, as
/// an idea): a URL (`https://…`, `www.…`), an e-mail address, a `@mention`,
/// a path (`C:\…`, `C:/…`, `\\host`, `~/…`, `./…`, `../…`, `/a/b`) with a
/// letter or digit in it (of any script), each from a word's start to the
/// next space.
pub fn protected_ranges(chars: &[char]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == ' ' {
            i += 1;
            continue;
        }
        let end = chars[i..]
            .iter()
            .position(|&c| c == ' ')
            .map_or(chars.len(), |k| i + k);
        let word: String = chars[i..end].iter().collect();
        let lower = word.to_ascii_lowercase();
        // a URL from its scheme on, romaji before it or not (詳細はhttps://…)
        let scheme_at = lower.find("://").and_then(|k| {
            ["https", "http", "ftp", "file", "ssh", "git"]
                .iter()
                .find(|s| lower[..k].ends_with(*s))
                .map(|s| lower[..k - s.len()].chars().count())
        });
        if let Some(at) = scheme_at {
            out.push((i + at, end));
            i = end;
            continue;
        }
        let email = word.split_once('@').is_some_and(|(local, domain)| {
            !local.is_empty() && domain.contains('.') && !domain.ends_with('.')
        });
        let mention = word.len() > 1
            && word.starts_with('@')
            && word[1..]
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
        let b = word.as_bytes();
        let drive = b.len() > 2
            && b[0].is_ascii_alphabetic()
            && b[1] == b':'
            && matches!(b[2], b'\\' | b'/');
        // a path names something: slashes alone (`///`, the slash key
        // typing ・ three times) are Japanese symbols
        let path = drive
            || word.chars().any(char::is_alphanumeric)
                && (word.starts_with("\\\\")
                    || word.starts_with("~/")
                    || word.starts_with("./")
                    || word.starts_with("../")
                    || (word.starts_with('/') && word[1..].contains('/')));
        if lower.starts_with("www.") || email || mention || path {
            out.push((i, end));
        }
        i = end;
    }
    out
}

/// `spans` with each protected range (`protected_ranges`) one English span
/// of its own: never cut, never romaji.
fn protect(chars: &[char], spans: Vec<Span>) -> Vec<Span> {
    let mut ranges = protected_ranges(chars);
    let mut spans = spans;
    for (from, to) in &mut ranges {
        let Some(end) = address_ending(chars, *from, *to) else {
            continue;
        };
        if !spans.iter().any(|s| s.lang == Lang::Ja && s.start == end) {
            if leftover(&chars[end..*to], false).is_some() {
                continue;
            }
            spans = with_a_japanese_span(spans, end, *to);
        }
        *to = end;
    }
    protect_ranges(&ranges, spans)
}

fn address_ending(chars: &[char], from: usize, to: usize) -> Option<usize> {
    let follows = |end: usize| {
        let rest: String = chars[end..to].iter().collect();
        PARTICLES
            .iter()
            .chain(PARTICLES_AFTER_A_LETTER)
            .chain(&["desu"])
            .any(|p| rest.starts_with(p))
            && !rest.contains(['/', '@', ':', '='])
            && !rest
                .rsplit_once('.')
                .is_some_and(|(_, last)| ENDS_OF_AN_ADDRESS.contains(&last))
    };
    (from..to)
        .rev()
        .filter(|&i| chars[i] == '.')
        .find_map(|dot| {
            let after = &chars[dot + 1..to];
            DOMAINS
                .iter()
                .chain(FILES)
                .chain(DOT_FILES)
                .filter(|name| {
                    after.len() > name.len() && name.chars().eq(after[..name.len()].iter().copied())
                })
                .map(|name| dot + 1 + name.len())
                .filter(|&end| follows(end))
                .max()
        })
}

fn with_a_japanese_span(spans: Vec<Span>, start: usize, end: usize) -> Vec<Span> {
    let mut out: Vec<Span> = Vec::with_capacity(spans.len() + 2);
    for s in spans {
        for (a, b) in [(s.start, s.end.min(start)), (s.start.max(end), s.end)] {
            if a < b {
                out.push(Span {
                    lang: s.lang,
                    start: a,
                    end: b,
                });
            }
        }
    }
    out.push(Span {
        lang: Lang::Ja,
        start,
        end,
    });
    out.sort_by_key(|s| s.start);
    out
}

fn stands_alone(
    chars: &[char],
    fin: bool,
    spans: &[Span],
    (starts, b): (RangeInclusive<usize>, usize),
) -> bool {
    let Some(at) = spans
        .iter()
        .position(|s| s.lang == Lang::En && starts.contains(&s.start) && b == s.end)
    else {
        return false;
    };
    let opens = match at.checked_sub(1).map(|i| spans[i]) {
        Some(s) if s.lang == Lang::Ja => whole_kana(&chars[s.start..s.end])
            .is_some_and(|k| BEFORE_A_CUT_WORD.iter().any(|b| k.ends_with(b))),
        _ => true,
    };
    let goes_on = match spans.get(at + 1) {
        Some(s) if s.lang == Lang::Ja => {
            let run = &chars[s.start..s.end];
            let rest: String = run.iter().collect();
            leftover(run, fin || s.end < chars.len()).is_none()
                && PARTICLES.iter().any(|p| rest.starts_with(p))
        }
        Some(_) => false,
        None => true,
    };
    opens && goes_on
}

fn stands_between_words(
    chars: &[char],
    fin: bool,
    lexicon: Option<&Lexicon>,
    spans: &[Span],
    (a, b): (usize, usize),
) -> bool {
    let word = |s: &Span| s.lang == Lang::En && (s.start, s.end) == (a, b);
    let Some(at) = spans.iter().position(word) else {
        return false;
    };
    let kana = |s: &Span| {
        let done = fin || s.end < chars.len();
        let run = &chars[s.start..s.end];
        (s.lang == Lang::Ja && leftover(run, done).is_none())
            .then(|| whole_kana(run))
            .flatten()
    };
    let opens = at == 0 || kana(&spans[at - 1]).is_some_and(|k| ends_a_word(&k, lexicon));
    opens
        && spans.get(at + 1).and_then(kana).is_some_and(|k| {
            let run = &chars[b..];
            let inside = |c: char| "んーゃゅょぁぃぅぇぉ".contains(c);
            PARTICLES
                .iter()
                .chain(PARTICLES_AFTER_A_KNOWN_WORD)
                .any(|p| starts_in(run, p))
                && !k.chars().nth(1).is_some_and(inside)
                || SURU.iter().any(|s| k.starts_with(s))
        })
}

fn ends_a_word(kana: &str, lexicon: Option<&Lexicon>) -> bool {
    BEFORE_A_CUT_WORD.iter().any(|b| kana.ends_with(b))
        || lexicon.is_some_and(|l| {
            let ends = kana.char_indices().rev().zip(1..=6).skip(1);
            ends.into_iter().any(|((at, _), n)| {
                let most = if n == 2 {
                    SHORT_WORD_BEFORE_A_CUT
                } else {
                    WORD_BEFORE_A_CUT
                };
                is_a_word_within(l, &kana[at..], most)
            })
        })
}

fn stands_after_a_word(lexicon: &Lexicon, kana: &[char], from: usize, to: usize) -> bool {
    let text = |a: usize, b: usize| kana[a..b].iter().collect::<String>();
    let crossed = |at: usize| {
        (at.saturating_sub(4)..at).any(|a| {
            (at + 1..=(at + 4).min(kana.len()))
                .any(|b| is_a_word_within(lexicon, &text(a, b), WORD_OVER_AN_EDGE))
        })
    };
    ends_a_word(&text(0, from), Some(lexicon)) && !crossed(from) && !crossed(to)
}

fn is_a_word_within(lexicon: &Lexicon, kana: &str, most: f32) -> bool {
    let words = lexicon.words(kana, 1);
    words.first().is_some_and(|(_, cost)| *cost <= most)
}

fn letter_before_a_digraph(typed: &str, mut spans: Vec<Span>) -> Vec<Span> {
    let chars: Vec<char> = typed.chars().collect();
    for i in 1..spans.len() {
        let (en, ja) = (spans[i - 1], spans[i]);
        let cut = ja.start;
        let digraph = en.lang == Lang::En
            && ja.lang == Lang::Ja
            && en.end == cut
            && cut >= en.start + 2
            && matches!(chars[cut - 1], 's' | 'c')
            && chars[cut] == 'h'
            && chars.get(cut + 1).is_some_and(|c| "aiueo".contains(*c));
        let before = |n: usize| cut.checked_sub(n).map(|at| chars[at]);
        let letter = before(2) == Some('-')
            || before(2).is_some_and(|c| c.is_ascii_uppercase())
                && (cut == en.start + 2 || before(3).is_none_or(|c| !c.is_ascii_alphanumeric()));
        if digraph && letter {
            spans[i - 1].end -= 1;
            spans[i].start -= 1;
        }
    }
    spans
}

fn no_before_a_sequel(typed: &str, mut spans: Vec<Span>) -> Vec<Span> {
    let chars: Vec<char> = typed.chars().collect();
    for i in (1..spans.len()).rev() {
        if i >= spans.len() {
            continue;
        }
        let (en, ja) = (spans[i - 1], spans[i]);
        let cut = ja.start;
        let sequel = en.lang == Lang::En
            && ja.lang == Lang::Ja
            && en.end == cut
            && chars[cut..].starts_with(&['s', 'u', 'z', 'u'])
            && chars[en.start..cut].ends_with(&['n', 'o', 't']);
        if sequel {
            spans[i].start = cut - 3;
            spans[i - 1].end = cut - 3;
            if en.start == cut - 3 {
                spans.remove(i - 1);
                if i >= 2 && spans[i - 2].lang == Lang::Ja && spans[i - 2].end == cut - 3 {
                    spans[i - 1].start = spans[i - 2].start;
                    spans.remove(i - 2);
                }
            }
        }
    }
    spans
}

fn cuts_a_word(lexicon: &Lexicon, typed: &[char], english: Span) -> bool {
    let len = english.end - english.start;
    let run = typed.iter().take_while(|c| c.is_ascii_lowercase()).count();
    if len < 3 || run <= len || typed[len..].starts_with(&['k', 'a', 'r', 'a']) {
        return false;
    }
    let mut kana = String::new();
    let mut within = 0;
    for u in romaji_units(&typed[..run], false) {
        let UnitKind::Kana(k) = &u.kind else {
            break;
        };
        if u.start < len {
            within = kana.len() + k.len();
        }
        kana.push_str(k);
    }
    let mut found = false;
    lexicon.reading_prefixes(&kana, |bytes, surface, entry| {
        found |= bytes > within
            && entry.cost <= CUT_WORD
            && surface.starts_with(crate::reading_align::is_kanji);
    });
    found
}

fn whole_kana(word: &[char]) -> Option<String> {
    let mut kana = String::new();
    for u in romaji_units(word, true) {
        match u.kind {
            UnitKind::Kana(k) => kana.push_str(&k),
            _ => return None,
        }
    }
    (!kana.is_empty()).then_some(kana)
}

fn goes_on_from_a_word(typed: &[char]) -> bool {
    match typed {
        ['d', 'u', ..] => true,
        [a, b, rest @ ..] => {
            a == b
                && a.is_ascii_lowercase()
                && !"aiueon".contains(*a)
                && rest.first().is_none_or(|c| "aiueoyh".contains(*c))
        }
        _ => false,
    }
}

fn is_one_kana(typed: &[char]) -> bool {
    (2..=4).contains(&typed.len())
        && typed.iter().all(char::is_ascii_lowercase)
        && !typed.ends_with(&['w', 'o'])
        && matches!(
            romaji_units(typed, true).as_slice(),
            [RomajiUnit {
                kind: UnitKind::Kana(_),
                ..
            }]
        )
}

fn dot_file(chars: &[char], dot: usize) -> Option<usize> {
    if chars[dot] != '.'
        || dot > 0 && !(chars[dot - 1] == ' ' || chars[dot - 1].is_ascii_lowercase())
    {
        return None;
    }
    if starts_in(&chars[dot + 1..], "NET") {
        return Some(dot + 4);
    }
    let run = (dot + 1..chars.len())
        .find(|&i| !chars[i].is_ascii_lowercase())
        .unwrap_or(chars.len());
    let named = |name: &&&str| {
        let end = dot + 1 + name.len();
        end <= run
            && starts_in(&chars[dot + 1..end], name)
            && leftover(&chars[end..run], run < chars.len()).is_none()
    };
    let opens = dot == 0
        || chars[dot - 1] == ' '
        || BEFORE_AN_ENDING.iter().any(|p| ends_in(&chars[..dot], p));
    let endings = FILES.iter().chain(DOMAINS).filter(|name| {
        let next = chars.get(dot + 1 + name.len());
        opens && next.is_none_or(|c| !"aiueoy".contains(*c))
    });
    let names = DOT_FILES.iter().chain(endings).filter(named);
    names.map(|name| dot + 1 + name.len()).max()
}

fn said_ok(run: &[char], done: bool) -> Option<(usize, usize)> {
    let units = romaji_units(run, done);
    let mut kana = String::new();
    for u in &units {
        let at = u.start;
        if matches!(&u.kind, UnitKind::Kana(k) if k == "お") && run.get(at + 1) == Some(&'k') {
            let rest: String = run[at + 2..].iter().collect();
            if rest.is_empty() {
                return (done && at > 0).then_some((at, at + 2));
            }
            let opens = kana.is_empty() || BEFORE_OK.iter().any(|b| kana.ends_with(b));
            if opens && AFTER_OK.contains(&rest.as_str()) && (done || at > 0) {
                return Some((at, at + 2));
            }
        }
        if let UnitKind::Kana(k) = &u.kind {
            kana.push_str(k);
        }
    }
    None
}

fn leftover(run: &[char], done: bool) -> Option<usize> {
    romaji_units(run, done)
        .iter()
        .find(|u| match u.kind {
            UnitKind::Pending => done || u.end < run.len(),
            UnitKind::Char(c) => c.is_ascii_alphabetic(),
            UnitKind::Kana(_) => false,
        })
        .map(|u| u.start)
}

fn power_of_ten(chars: &[char], at: usize) -> Option<usize> {
    let digits = |from: usize| {
        let n = chars[from.min(chars.len())..]
            .iter()
            .take_while(|c| c.is_ascii_digit())
            .count();
        (n > 0).then_some(from + n)
    };
    let is = |i: usize, marks: &str| chars.get(i).is_some_and(|c| marks.contains(*c));
    if at > 0 && (chars[at - 1].is_ascii_digit() || chars[at - 1] == '.') {
        return None;
    }
    let mut end = digits(at)?;
    if is(end, ".") {
        end = digits(end + 1)?;
    }
    if !is(end, "e") {
        return None;
    }
    digits(end + 1 + usize::from(is(end + 1, "-+")))
}

fn expressions(chars: &[char], spans: &[Span]) -> Vec<(usize, usize)> {
    let operator = |i: usize| {
        chars.get(i).is_some_and(|c| {
            "=<>+*^_|&".contains(*c) || *c == '-' && chars.get(i + 1) == Some(&'>')
        })
    };
    let letter = |i: usize| chars.get(i).is_some_and(char::is_ascii_lowercase);
    let digit = |i: usize| chars.get(i).is_some_and(char::is_ascii_digit);
    let term = |i: usize| {
        if digit(i) {
            (i..chars.len()).find(|&k| !digit(k)).or(Some(chars.len()))
        } else {
            (letter(i)
                && (!letter(i + 1)
                    || leftover(&chars[i..i + 2], false) == Some(0)
                    || spans
                        .iter()
                        .any(|s| s.lang == Lang::En && s.start == i && s.end == i + 1)))
            .then_some(i + 1)
        }
    };
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let opens = i == 0 || !chars[i - 1].is_alphanumeric() && !operator(i - 1);
        if opens && letter(i) && operator(i + 1) {
            let mut end = i;
            let mut at = i + 1;
            loop {
                let next = (at..chars.len())
                    .find(|&k| !operator(k))
                    .unwrap_or(chars.len());
                if next == at {
                    break;
                }
                match term(next) {
                    Some(e) => {
                        end = e;
                        at = e;
                    }
                    None => {
                        if chars[at..next] == ['+', '+'] {
                            end = next;
                        }
                        break;
                    }
                }
            }
            if end > i {
                out.push((i, end));
                i = end;
                continue;
            }
        }
        if let Some(end) = power_of_ten(chars, i) {
            out.push((i, end));
            i = end;
            continue;
        }
        let pair = chars.get(i..i + 2).is_some_and(|two| match two {
            ['=', '>'] | ['<', '='] | ['>', '='] | ['<', '-'] => true,
            ['-', '>'] => i == 0 || !"aiueo".contains(chars[i - 1]) || in_english(spans, i - 1),
            _ => false,
        });
        if pair {
            out.push((i, i + 2));
            i += 2;
            continue;
        }
        i += 1;
    }
    out
}

fn after_a_space<'a>(
    chars: &'a [char],
    before: Option<&'a str>,
) -> impl Iterator<Item = (usize, usize)> + 'a {
    let goes_on = before.is_some_and(|b| {
        b.ends_with(' ') && b.trim_end().ends_with(|c: char| c.is_ascii_alphanumeric())
    });
    (0..chars.len())
        .filter(move |&i| match i {
            0 => goes_on,
            _ => chars[i - 1] == ' ',
        })
        .filter(|&i| match chars[i] {
            '-' => chars.get(i + 1).is_none_or(|&c| c != '>'),
            '/' => chars.get(i + 1) != Some(&'/'),
            _ => false,
        })
        .map(|i| {
            let more = chars[i..]
                .iter()
                .take_while(|c| c.is_ascii_alphanumeric() || "-_=./".contains(**c));
            (i, i + more.count())
        })
}

fn in_english(spans: &[Span], i: usize) -> bool {
    spans
        .iter()
        .any(|s| s.lang == Lang::En && s.start <= i && i < s.end)
}

fn names_a_file(lexicon: &Lexicon, kana: &str) -> bool {
    let hiragana = |c: char| matches!(c, 'ぁ'..='ゖ');
    let noun = |name: &str| {
        !name.is_ascii()
            && (!name.ends_with(hiragana)
                || name.chars().any(crate::reading_align::is_kanji)
                    && name.ends_with(|c| "りみせけきちえめれげじびべぎし".contains(c)))
    };
    let Some((best, cost)) = lexicon.convert(kana, 1).pop() else {
        return false;
    };
    noun(&best)
        || lexicon
            .words(kana, 3)
            .iter()
            .any(|(name, c)| noun(name) && *c <= cost + NOUN_WITHIN)
}

fn name_ending(chars: &[char], dot: usize, spans: &[Span]) -> Option<(usize, bool)> {
    let after = &chars[dot + 1..];
    let ends = |name: &str| {
        let n = name.len();
        let end = dot + 1 + n;
        (after.len() >= n
            && name.chars().eq(after[..n].iter().copied())
            && (chars.get(end).is_none_or(|c| !c.is_ascii_alphanumeric())
                || spans.iter().any(|s| s.lang == Lang::Ja && s.start == end)))
        .then_some(end)
    };
    let longest = |names: &[&str]| names.iter().filter_map(|n| ends(n)).max();
    match (longest(DOMAINS), longest(FILES)) {
        (Some(end), _) => Some((end, true)),
        (None, file) => file.map(|end| (end, false)),
    }
}

fn without_overlaps(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable();
    sorted.dedup_by(|next, last| {
        let overlap = next.0 < last.1;
        if overlap {
            last.1 = last.1.max(next.1);
        }
        overlap
    });
    sorted
}

fn protect_ranges(ranges: &[(usize, usize)], spans: Vec<Span>) -> Vec<Span> {
    if ranges.is_empty() {
        return spans;
    }
    let ranges = &without_overlaps(ranges);
    let mut out: Vec<Span> = Vec::new();
    for s in spans {
        // the parts of `s` outside every range
        let mut start = s.start;
        for &(a, b) in ranges {
            if b <= start || a >= s.end {
                continue;
            }
            if a > start {
                out.push(Span {
                    lang: s.lang,
                    start,
                    end: a,
                });
            }
            start = start.max(b);
        }
        if start < s.end {
            out.push(Span {
                lang: s.lang,
                start,
                end: s.end,
            });
        }
    }
    for &(a, b) in ranges {
        out.push(Span {
            lang: Lang::En,
            start: a,
            end: b,
        });
    }
    out.sort_by_key(|s| s.start);
    out
}

/// Whether `typed` ends in a lone `i` (at its start or after a space): Space
/// there types a space, as after English, for the word after it to tell
/// whether it is I (`lone_i`); Space again converts い.
pub fn ends_in_lone_i(typed: &str) -> bool {
    typed
        .strip_suffix('i')
        .is_some_and(|rest| rest.is_empty() || rest.ends_with(' '))
}

/// The spans of an English sentence at the start of `spans` (0: none): two
/// English words or more at the start of the input, the text before it
/// ending a sentence (or none), with only spaces between them or `.` `,`
/// `!` `?` `;` `:` right after a word, up to the input's end or to a `.`
/// `!` `?` (English followed right away by Japanese, `pull request` + を, is
/// no sentence).
fn english_sentence(chars: &[char], spans: &[Span], before: Option<&str>) -> usize {
    let punct = |s: &Span, chars: &[char]| {
        s.lang == Lang::Ja
            && chars[s.start..s.end]
                .iter()
                .all(|c| matches!(c, '.' | ',' | '!' | '?' | ';' | ':'))
    };
    let ends_sentence = |s: &[char]| s.iter().any(|c| matches!(c, '.' | '!' | '?'));
    let before_ends = before.is_none_or(|b| {
        b.ends_with('\n')
            || b.trim_end()
                .chars()
                .last()
                .is_none_or(|c| matches!(c, '.' | '!' | '?' | '。' | '！' | '？'))
    });
    let Some(first) = spans.first() else {
        return 0;
    };
    if !before_ends || first.lang != Lang::En || chars[..first.start].iter().any(|&c| c != ' ') {
        return 0;
    }
    // the run: English words, and punctuation right after one
    let mut end = 1;
    while end < spans.len() {
        let (prev, next) = (spans[end - 1], spans[end]);
        let gap = &chars[prev.end..next.start];
        let joined = match next.lang {
            // a word after a space (`a.b` is no sentence)
            Lang::En => !gap.is_empty() && gap.iter().all(|&c| c == ' '),
            Lang::Ja => gap.is_empty() && prev.lang == Lang::En && punct(&next, chars),
        };
        if !joined {
            break;
        }
        end += 1;
    }
    let words = spans[..end].iter().filter(|s| s.lang == Lang::En).count();
    let mut sentence = sentence_of(before.unwrap_or(""));
    for s in spans[..end].iter().filter(|s| s.lang == Lang::En) {
        sentence.add(chars[s.start..s.end].iter().copied());
    }
    if !sentence.is_english() {
        return 0;
    }
    let last = spans[end - 1];
    let complete =
        end == spans.len() || last.lang == Lang::Ja && ends_sentence(&chars[last.start..last.end]);
    if words < 2 || !complete {
        return 0;
    }
    end
}

/// An English sentence's case (`english_sentence`): its punctuation becomes
/// English (as typed, not 、。), its words typed in lowercase start with a
/// capital at its start and after `.` `!` `?`, and `i` (`i'm`) is `I`.
fn english_case(chars: &mut [char], sentence: &mut [Span], before: &str) {
    let ends_sentence = |s: &[char]| s.iter().any(|c| matches!(c, '.' | '!' | '?'));
    let mut capital = true;
    for span in sentence {
        if span.lang == Lang::Ja {
            if !japanese_colon(chars, *span, before) {
                span.lang = Lang::En;
            }
            capital |= ends_sentence(&chars[span.start..span.end]);
            continue;
        }
        let word = &mut chars[span.start..span.end];
        if !word.iter().any(|c| c.is_ascii_uppercase()) {
            let i = word[0] == 'i' && (word.len() == 1 || word.get(1) == Some(&'\''));
            if capital || i {
                word[0] = word[0].to_ascii_uppercase();
            }
        }
        capital = false;
    }
}

/// The last kana of the Japanese span right before `span` in `done` (no
/// space between), else `^`.
fn before_kana(done: &[Span], chars: &[char], span: Span) -> char {
    done.last()
        .filter(|s| s.lang == Lang::Ja && s.end == span.start)
        .and_then(|s| {
            romaji_units(&chars[s.start..s.end], true)
                .iter()
                .rev()
                .find_map(|u| match &u.kind {
                    UnitKind::Kana(k) => k.chars().last(),
                    _ => None,
                })
        })
        .unwrap_or('^')
}

/// The English word `spans` of `typed` end in, with a capital (Shift marks
/// English), when Japanese from a particle follows it right away with no
/// romaji still being typed: how `split_particles` reads such a word and
/// its particle (Nandina + は).
fn shifted_word_and_particle(typed: &str, spans: &[Span]) -> Option<Span> {
    let [.., word, ja] = spans else {
        return None;
    };
    let chars: Vec<char> = typed.chars().collect();
    let shifted = word.lang == Lang::En
        && ja.lang == Lang::Ja
        && word.end == ja.start
        && chars[word.start..word.end]
            .iter()
            .any(|c| c.is_ascii_uppercase())
        && starts_with_particle(&chars, *ja)
        && !romaji_units(&chars[ja.start..ja.end], false)
            .last()
            .is_some_and(|u| matches!(u.kind, UnitKind::Pending));
    shifted.then_some(*word)
}

/// Whether `spans` of `typed` end in `word` cut inside, English up to the
/// cut and then Japanese no particle starts (Nand + いなは of Nandina + は).
fn cut_inside(typed: &str, spans: &[Span], word: Span) -> bool {
    let [.., en, ja] = spans else {
        return false;
    };
    let chars: Vec<char> = typed.chars().collect();
    en.lang == Lang::En
        && ja.lang == Lang::Ja
        && en.start == word.start
        && en.end == ja.start
        && en.end < word.end
        && !starts_with_particle(&chars, *ja)
}

/// Whether the romaji of `span` starts with a particle, typed in lowercase.
fn starts_with_particle(chars: &[char], span: Span) -> bool {
    let rest: String = chars[span.start..span.end].iter().collect();
    PARTICLES.iter().any(|p| rest.starts_with(p))
}

const ENDINGS_AFTER_A_NAME: &[&str] = &[
    "nara", "demo", "dato", "datta", "deha", "kamo", "dake", "made", "kara", "nanode", "nanoni",
    "toka", "nado", "tte", "datte", "saemo", "sae", "sika", "shika", "hodo", "gurai", "kurai",
    "mitai", "mitaina", "rasii", "rashii", "desu", "darou", "dana", "dane", "dayo", "zyan", "jan",
    "jann", "zyann", "natte", "nanoha", "nanoka", "nimo", "niha", "deno", "tono",
];

fn name_before_an_ending(word: &str) -> Option<usize> {
    ENDINGS_AFTER_A_NAME
        .iter()
        .filter_map(|e| word.strip_suffix(e))
        .map(str::len)
        .filter(|&name| name >= SHOWN_WORD)
        .min()
}

const SHOWN_WORD: usize = 3;
const LONGEST_SHOWN_ALONE: usize = 5;
const ENDINGS_AFTER_A_WORD: &[&str] = &["na", "ne", "yo"];

const SHOWN_WORD_SEEN: u32 = 20;

/// Punctuation that ends or splits a sentence, typed after a word.
fn is_sentence_punct(c: char) -> bool {
    matches!(c, '.' | ',' | '!' | '?' | ';' | ':')
}

/// Japanese text: kana, kanji and the CJK symbols (、。「」).
fn is_japanese(c: char) -> bool {
    matches!(c, '\u{3000}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}' | '\u{FF61}'..='\u{FF9F}')
}

/// The sentence the text `before` the caret ends in: whether it has
/// Japanese in it, its English words, and whether the sentence before it
/// was Japanese (its end a 。 or kana).
pub(crate) fn sentence_of(before: &str) -> Sentence {
    let chars: Vec<char> = before.chars().collect();
    // the end of the last sentence: 。！？ or a line break, or `.` `!` `?`
    // before a space (not example.com)
    let end = (0..chars.len())
        .rev()
        .find(|&i| match chars[i] {
            '。' | '！' | '？' | '\n' => true,
            '.' | '!' | '?' => chars.get(i + 1).is_some_and(|c| c.is_whitespace()),
            _ => false,
        })
        .map_or(0, |i| i + 1);
    let tail: String = chars[end..].iter().collect();
    let japanese = tail.chars().any(is_japanese);
    let after_japanese = chars[..end]
        .iter()
        .rev()
        .find(|c| !c.is_whitespace())
        .is_some_and(|&c| is_japanese(c));
    let mut sentence = Sentence {
        japanese,
        after_japanese,
        ..Sentence::default()
    };
    for word in tail.split_whitespace() {
        if word.chars().any(|c| c.is_ascii_alphabetic()) {
            sentence.add(word.chars());
        }
    }
    sentence
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Sentence {
    pub(crate) japanese: bool,
    words: usize,
    lowercase: usize,
    pub(crate) after_japanese: bool,
}

impl Sentence {
    fn add(&mut self, mut word: impl Iterator<Item = char>) {
        self.words += 1;
        self.lowercase += usize::from(!word.any(|c| c.is_ascii_uppercase()));
    }

    fn is_name(&self) -> bool {
        self.lowercase == 0 || self.words < 2
    }

    pub(crate) fn is_english(&self) -> bool {
        !self.japanese && !(self.after_japanese && self.is_name())
    }
}

/// Whether the sentence punctuation typed right after `before` is English
/// (`.` `,` `!` `?` as typed, not 、。): `before` ends in an English word
/// and its sentence has no Japanese in it. A sentence of one English word
/// after a Japanese one is taken as Japanese's (ありがとう。OK。).
pub fn english_after(before: &str) -> bool {
    if !before.ends_with(|c: char| c.is_ascii_alphabetic()) {
        return false;
    }
    sentence_of(before).is_english()
}

pub fn english_mark_after(mark: char, before: &str) -> bool {
    english_after(before) && !(mark == ':' && colon_is_japanese(before))
}

pub(crate) fn colon_is_japanese(before: &str) -> bool {
    let last = before.chars().rev().find(|c| matches!(c, ':' | '：'));
    last == Some('：') || last.is_none() && sentence_of(before).after_japanese
}

fn japanese_colon(chars: &[char], mark: Span, before: &str) -> bool {
    chars[mark.start..mark.end] == [':'] && chars.get(mark.end) != Some(&' ') && {
        let typed: String = chars[..mark.start].iter().collect();
        colon_is_japanese(&format!("{before}{typed}"))
    }
}

/// The punctuation right after an English word is English when its
/// sentence is (`english_after`, the text before the caret and the spans
/// before it read as one text): `this is a pen.`, `hello, world.`, `.`
/// after an English text committed; これはgoogle。 stays.
fn english_punctuation(chars: &[char], spans: &mut [Span], before: &str) {
    let mut sentence = sentence_of(before);
    let after_before = before.ends_with(|c: char| c.is_ascii_alphabetic());
    for k in 0..spans.len() {
        let s = spans[k];
        let text = &chars[s.start..s.end];
        let ends = |c: &char| matches!(c, '.' | '!' | '?');
        if text.iter().all(|&c| is_sentence_punct(c)) {
            let after_word = if s.start == 0 {
                after_before
            } else {
                k > 0 && spans[k - 1].end == s.start && spans[k - 1].lang == Lang::En
            };
            let spaced_colon = text == [':'] && chars.get(s.end) == Some(&' ');
            let english = s.lang == Lang::En
                || after_word
                    && (sentence.is_english() && !japanese_colon(chars, s, before)
                        || spaced_colon && !sentence.japanese && sentence.words >= 2);
            if english {
                spans[k].lang = Lang::En;
            }
            if text.iter().any(ends) {
                sentence = Sentence {
                    after_japanese: !english,
                    ..Sentence::default()
                };
            }
        } else if s.lang == Lang::En {
            sentence.add(text.iter().copied());
        } else if let Some(last) = text.iter().rposition(ends) {
            // a Japanese span with a sentence's end in it (けんさく。)
            sentence = Sentence {
                japanese: text[last + 1..].iter().any(|c| c.is_ascii_alphabetic()),
                after_japanese: true,
                ..Sentence::default()
            };
        } else if text
            .iter()
            .any(|&c| c.is_ascii_alphabetic() || is_japanese(c))
        {
            sentence.japanese = true;
        }
    }
}

/// Whether `chars[at]` is a `.` right after a digit (2.8, and 2. before the
/// next digit is typed): a 。 there is next to never meant.
fn is_decimal_point(chars: &[char], at: usize) -> bool {
    chars[at] == '.' && at > 0 && chars[at - 1].is_ascii_digit()
}

/// Symbols an English span may have between its pieces.
fn is_joiner(c: char) -> bool {
    matches!(c, '.' | '-' | '+' | '\'' | '@' | '/' | ':' | '_')
}

/// The language the text before the caret ends in.
fn context_lang(before: &str) -> Option<Lang> {
    let c = before.trim_end().chars().last()?;
    if c.is_ascii_alphabetic() {
        Some(Lang::En)
    } else if c.is_ascii() {
        None
    } else {
        Some(Lang::Ja)
    }
}

const WORDS_INSIDE_JAPANESE: usize = 3;

const OUT_OF_ENGLISH_AFTER_A_SPACE: f64 = 3.0;

fn words_inside_japanese(before: &str) -> bool {
    let line = before.rsplit('\n').next().unwrap_or(before);
    let Some((at, last)) = line.char_indices().rev().find(|(_, c)| !c.is_ascii()) else {
        return false;
    };
    let words = line[at + last.len_utf8()..]
        .split_ascii_whitespace()
        .count();
    let most = if matches!(last, '。' | '！' | '？') {
        1
    } else {
        WORDS_INSIDE_JAPANESE
    };
    (1..=most).contains(&words)
}

const PARTICLES_AFTER_A_SPACE: &[&str] = &["ya", "ne", "ka", "nara", "da", "made", "tte"];

fn particles_after_a_space() -> impl Iterator<Item = &'static str> {
    PARTICLES
        .iter()
        .chain(PARTICLES_AFTER_A_SPACE)
        .copied()
        .filter(|p| !p.starts_with("ra"))
}

fn opens_with_particle(chars: &[char]) -> bool {
    particles_after_a_space().any(|p| {
        let mut typed = chars.iter();
        p.chars().all(|c| typed.next() == Some(&c))
    })
}

fn ends_in(text: &[char], end: &str) -> bool {
    let mut letters = text.iter().rev();
    end.chars().rev().all(|c| letters.next() == Some(&c))
}

const SHORTEST_AFTER_A_SIGN: usize = 3;

fn opens_a_word(upto: &[char]) -> bool {
    match upto {
        [.., before, '\''] => !before.is_ascii_alphabetic(),
        [.., sign] => sign.is_ascii_punctuation() && !".-_@".contains(*sign),
        [] => false,
    }
}

fn starts_in(text: &[char], start: &str) -> bool {
    let mut letters = text.iter();
    start.chars().all(|c| letters.next() == Some(&c))
}

fn words_may_start(chars: &[char], at: usize, end: usize, spans: &[Span]) -> Vec<usize> {
    let mut starts = Vec::new();
    for s in spans
        .iter()
        .filter(|s| s.lang == Lang::Ja && s.end > at && s.start < end)
    {
        let mut kana = String::new();
        for u in romaji_units(&chars[s.start..s.end.min(end)], false) {
            if WORD_AFTER.iter().any(|b| kana.ends_with(b)) {
                starts.push(s.start + u.start);
            }
            match &u.kind {
                UnitKind::Kana(k) => kana.push_str(k),
                _ => kana.clear(),
            }
        }
    }
    starts
}

fn is_particle_alone(chars: &[char]) -> bool {
    let end = chars
        .iter()
        .rposition(|&c| !is_sentence_punct(c))
        .map_or(0, |k| k + 1);
    particles_after_a_space().any(|p| p.chars().eq(chars[..end].iter().copied()))
}

/// A char of the context as the kana model sees it: katakana as hiragana,
/// a Latin word's letter as `@`.
fn context_class(c: char) -> char {
    match c {
        '\u{30A1}'..='\u{30F6}' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
        c if c.is_ascii_alphabetic() => '@',
        c if !c.is_ascii() && !c.is_alphanumeric() && kana_class(c) == '#' => '。',
        c => kana_class(c),
    }
}

/// A non-letter as the kana model sees it.
fn kana_class(c: char) -> char {
    match c {
        // kana already in the composition (frozen by a cursor edit)
        '\u{3041}'..='\u{3096}' | 'ー' | '、' | '。' => c,
        '0'..='9' => '0',
        ',' => '、',
        '.' => '。',
        _ => '#',
    }
}

fn letter_class(c: char) -> char {
    match c {
        'a'..='z' | '\'' => c,
        '0'..='9' => '0',
        _ => '#',
    }
}

/// A hash map with a fast multiply-rotate hash (FxHash): the models look
/// up small keys (char trigrams, short words) many times per keystroke.
type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

#[derive(Default)]
struct FastHasher(u64);

impl FastHasher {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl Hasher for FastHasher {
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.add(u64::from_le_bytes(chunk.try_into().unwrap_or_default()));
        }
        for &b in chunks.remainder() {
            self.add(b as u64);
        }
    }

    fn write_u8(&mut self, n: u8) {
        self.add(n as u64);
    }

    fn write_u32(&mut self, n: u32) {
        self.add(n as u64);
    }

    fn write_u64(&mut self, n: u64) {
        self.add(n);
    }

    fn write_usize(&mut self, n: usize) {
        self.add(n as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

const NONE: char = '\0';

/// What the spans of `chars` show, and the romaji still pending at its end
/// (shown after it, not yet part of the reading): Japanese as kana with its
/// ASCII symbols as `symbols` maps them (else `,` `.` as 、。 and the others
/// full width), English as typed, chars between spans as they are. With
/// `fin`, a final `n` is ん and other pending romaji is text. Romaji is
/// pending at the end of `chars` only: a Japanese span with more after it
/// is done, its `n` ん and a letter no kana took text where it was
/// (`gboard`, `g` and English `board`: not `board` with `g` pending after).
pub fn render_parts(
    chars: &[char],
    spans: &[Span],
    fin: bool,
    symbols: &HashMap<char, String>,
) -> (String, String) {
    let mut text = String::new();
    let mut pending = String::new();
    let mut pos = 0;
    // the text ends in Latin: an English span's letter or digit, or a digit
    // (a letter romaji left over is a slip, not Latin: つよしh。)
    let mut latin_end = false;
    for span in spans {
        if pos < span.start {
            text.extend(&chars[pos..span.start]);
            latin_end = false;
        }
        let part = &chars[span.start..span.end];
        match span.lang {
            Lang::En => {
                text.extend(part);
                latin_end = part.last().is_some_and(|c| c.is_ascii_alphanumeric());
            }
            Lang::Ja => {
                let done = fin || span.end < chars.len();
                let laughs = laughter(part);
                for unit in romaji_units(part, done) {
                    let after_latin = std::mem::replace(&mut latin_end, false);
                    if laughs[unit.start] {
                        text.extend(&part[unit.start..unit.end]);
                        continue;
                    }
                    let digit_next = part.get(unit.end).is_some_and(char::is_ascii_digit);
                    let last = text.chars().next_back();
                    let after_digit = last.is_some_and(|c| c.is_ascii_digit());
                    let in_number = digit_next && after_digit;
                    let ends = span.start + unit.end == chars.len();
                    let opens_command = text.is_empty()
                        && unit.end == part.len()
                        && spans.iter().any(|s| {
                            let word = &chars[s.start..s.end];
                            s.lang == Lang::En
                                && s.start == span.end
                                && word.first().is_some_and(char::is_ascii_lowercase)
                                && !word.iter().any(char::is_ascii_uppercase)
                        });
                    match &unit.kind {
                        UnitKind::Kana(k) if k == "ー" && digit_next && !lengthens(last) => {
                            text.push('-')
                        }
                        UnitKind::Char(',') if in_number => text.push(','),
                        UnitKind::Char('/')
                            if (after_digit && (digit_next || ends) || opens_command)
                                && symbols.get(&'/').is_some_and(|s| s == "・") =>
                        {
                            text.push('/')
                        }
                        // a hyphen after a digit or a Latin letter is one
                        // (3-5-2, NEWS-), not ー (らーめん)
                        UnitKind::Kana(k) if k == "ー" && after_latin => text.push('-'),
                        UnitKind::Kana(kana) => text.push_str(kana),
                        UnitKind::Char(c) if !c.is_ascii_punctuation() => {
                            text.push(*c);
                            latin_end = c.is_ascii_digit();
                        }
                        UnitKind::Char(c) if is_decimal_point(part, unit.start) => text.push(*c),
                        UnitKind::Char(c)
                            if in_number
                                && !crate::postprocess::usually_full(*c, 2)
                                && symbols.get(c).is_some_and(|s| {
                                    s.chars().eq([crate::postprocess::to_full_ascii(*c)])
                                }) =>
                        {
                            text.push(*c)
                        }
                        UnitKind::Char('.')
                            if period_as_typed(part, unit.start, &text, after_latin) =>
                        {
                            text.push('.')
                        }
                        UnitKind::Char(c) => match symbols.get(c) {
                            Some(s) => text.push_str(s),
                            None => text.push(match *c {
                                ',' => '、',
                                '.' => '。',
                                ch => char::from_u32(ch as u32 - 0x21 + 0xff01).unwrap_or(ch),
                            }),
                        },
                        UnitKind::Pending if done => text.extend(&part[unit.start..unit.end]),
                        UnitKind::Pending => pending.extend(&part[unit.start..unit.end]),
                    }
                }
            }
        }
        pos = span.end;
    }
    text.extend(&chars[pos..]);
    (text, pending)
}

fn lengthens(before: Option<char>) -> bool {
    before.is_some_and(|c| crate::reading_align::is_kana(c) && !matches!(c, 'は' | 'を'))
}

/// Units a number is written with, of two letters or more (lowercase).
const UNITS: &[&str] = &[
    "cm", "mm", "km", "nm", "kg", "mg", "ml", "dl", "kb", "mb", "gb", "tb", "kbps", "mbps", "gbps",
    "hz", "khz", "mhz", "ghz", "kw", "kwh", "mah", "px", "pt", "dpi", "fps", "st", "nd", "rd",
    "th", "kcal", "ppm", "db", "lb", "lbs", "oz", "ft", "mph", "ms", "sec", "min", "uf", "ua",
    "uv", "uh", "uw", "us", "um", "ul", "ug", "ohm", "kohm", "mohm", "psi",
];

/// Units written otherwise than in lowercase.
const CASED_UNITS: &[&str] = &[
    "KB", "MB", "GB", "TB", "Hz", "kHz", "MHz", "GHz", "kWh", "mAh", "dB", "uF", "uA", "uV", "uH",
    "uW", "uL", "Ah", "Wh", "Ohm", "kOhm", "MOhm", "Mohm", "mOhm",
];

/// Whether `word` (as typed) is digits and then one of `UNITS` in lowercase
/// or one of `CASED_UNITS` as written (or, being typed, the start of one):
/// `10cm`, `1st`, `16GB`, `53k` on the way to `53kg`; not `11Ms` (an
/// initial, then romaji) nor `2Db`.
fn number_unit(word: &str, prefix: bool) -> bool {
    let letters = word.trim_start_matches(|c: char| c.is_ascii_digit());
    if letters.len() == word.len() || letters.is_empty() {
        return false;
    }
    let prefix = prefix && !matches!(letters, "u" | "o");
    let fits =
        |u: &str| u == letters || prefix && u.len() > letters.len() && u.starts_with(letters);
    UNITS.iter().any(|u| fits(u)) || CASED_UNITS.iter().any(|u| fits(u))
}

const UNIT_CASE: &[&str] = &[
    "V", "kV", "mV", "uV", "uA", "kW", "mW", "uW", "Wh", "kWh", "mAh", "Hz", "kHz", "MHz", "GHz",
    "uF", "nF", "pF", "mH", "uH", "dB", "dBm", "KB", "MB", "GB", "TB", "Mbps", "Gbps", "kPa",
    "MPa", "hPa",
];

const SHORT_UNITS: &[(&str, &str)] = &[
    ("a", "A"),
    ("w", "W"),
    ("k", "K"),
    ("c", "℃"),
    ("f", "F"),
    ("h", "H"),
    ("ma", "mA"),
    ("ah", "Ah"),
];

fn is_in_a_number(c: &char) -> bool {
    c.is_ascii_digit() || matches!(c, '.' | ',')
}

fn ends_in_a_count(chars: &[char], spans: &[Span], at: usize) -> bool {
    let before = &chars[..at];
    let last = before.iter().rposition(|c| !is_in_a_number(c));
    let ends_a_kana = |i: usize| {
        matches!(chars[i], 'a' | 'i' | 'u' | 'e' | 'o' | 'n')
            && spans
                .iter()
                .any(|s| s.lang == Lang::Ja && (s.start..s.end).contains(&i))
    };
    before.last().is_some_and(char::is_ascii_digit)
        && last.is_none_or(|i| !chars[i].is_ascii_alphabetic() || ends_a_kana(i))
}

fn unit_case(chars: &mut [char], spans: &[Span], span: &Span) {
    let digits = chars[span.start..span.end]
        .iter()
        .take_while(|c| is_in_a_number(c))
        .count();
    let start = span.start + digits;
    let typed: String = chars[start..span.end].iter().collect();
    let unit = UNIT_CASE.iter().find(|u| u.to_ascii_lowercase() == typed);
    if let Some(unit) = unit.filter(|_| ends_in_a_count(chars, spans, start)) {
        for (c, u) in chars[start..span.end].iter_mut().zip(unit.chars()) {
            *c = u;
        }
    }
}

pub(crate) fn ends_in_a_unit_after_japanese(chars: &[char], spans: &[Span]) -> bool {
    let Some((last, before)) = spans.split_last().filter(|(s, _)| s.lang == Lang::En) else {
        return false;
    };
    let digits = chars[last.start..last.end]
        .iter()
        .take_while(|c| is_in_a_number(c))
        .count();
    let word: String = chars[last.start + digits..last.end].iter().collect();
    let lower = word.to_ascii_lowercase();
    let is_a_unit = UNITS.contains(&lower.as_str())
        || UNIT_CASE.iter().any(|u| u.to_ascii_lowercase() == lower);
    is_a_unit
        && ends_in_a_count(chars, spans, last.start + digits)
        && before.iter().any(|s| {
            s.lang == Lang::Ja && chars[s.start..s.end].iter().any(char::is_ascii_alphabetic)
        })
}

pub(crate) fn count_in_a_short_unit(typed: &str) -> Option<String> {
    let letters = typed.trim_start_matches(|c| is_in_a_number(&c));
    let number = &typed[..typed.len() - letters.len()];
    let unit = SHORT_UNITS
        .iter()
        .find(|(keys, _)| *keys == letters)
        .map(|(_, unit)| unit)?;
    number
        .ends_with(|c: char| c.is_ascii_digit())
        .then(|| format!("{number}{unit}"))
}

const AFTER_A_SHORT_UNIT: &[(&str, &str)] = &[
    ("ijou", "gmlwvatk"),
    ("izyou", "gmlwvatk"),
    ("ijyou", "gmlwvatk"),
    ("ika", "gmlwva"),
    ("inai", "gmlwva"),
    ("atari", "gmlvt"),
    ("amari", "gmlwv"),
    ("mo", "gm"),
    ("ga", "gmv"),
    ("wo", "t"),
    ("made", "mwk"),
    ("miman", "mk"),
    ("saki", "m"),
    ("mae", "m"),
    ("yori", "gml"),
    ("to", "w"),
    ("ha", "w"),
    ("he", "w"),
    ("kara", "k"),
    ("kurai", "k"),
];

const AFTER_A_LONGER_UNIT: &[&str] = &[
    "ijou", "izyou", "ijyou", "ika", "inai", "atari", "amari", "oki",
];

fn starts_with_letters(chars: &[char], word: &str) -> bool {
    let mut typed = chars.iter();
    word.chars().all(|c| typed.next() == Some(&c))
}

fn word_after_a_short_unit(chars: &[char], at: usize) -> Option<usize> {
    let rest = &chars[at + 1..];
    let longer: String = chars[at..].iter().take(2).collect();
    let a_longer_unit = UNITS.contains(&longer.as_str())
        && AFTER_A_LONGER_UNIT
            .iter()
            .any(|w| starts_with_letters(&rest[1..], w));
    if a_longer_unit {
        return None;
    }
    let goes_with = |word: &str, next: &[char]| match word {
        "ika" => match next {
            [] => true,
            [c] => !matches!(c, 'n' | 'a' | 'i' | 'u' | 'e' | 'o'),
            [a, b, ..] => {
                !a.is_ascii_alphabetic()
                    || ["no", "ni", "na", "de", "da", "ha", "wo", "mo", "to", "ga"]
                        .contains(&String::from_iter([a, b]).as_str())
            }
        },
        "ga" => !matches!(next, ['r', ..] | ['t', 't', ..]),
        "mo" => next.first() != Some(&'o'),
        _ => true,
    };
    AFTER_A_SHORT_UNIT
        .iter()
        .find(|(word, units)| {
            units.contains(chars[at])
                && starts_with_letters(rest, word)
                && goes_with(word, &rest[word.len()..])
        })
        .map(|(word, _)| at + 1 + word.len())
}

fn with_short_units(chars: &[char], mut spans: Vec<Span>) -> Vec<Span> {
    for at in 1..chars.len() {
        if !chars[at - 1].is_ascii_digit() || !chars[at].is_ascii_lowercase() {
            continue;
        }
        let Some(word_end) = word_after_a_short_unit(chars, at) else {
            continue;
        };
        let in_span = |i: usize| spans.iter().position(|s| (s.start..s.end).contains(&i));
        let (Some(first), Some(last)) = (in_span(at), in_span(word_end - 1)) else {
            continue;
        };
        let (unit, word) = (spans[first], spans[last]);
        let already = unit.lang == Lang::En && unit.end == at + 1;
        let whole = word.lang == Lang::Ja || word.end == word_end;
        if already || !whole || !ends_in_a_count(chars, &spans, at) {
            continue;
        }
        let span = |lang, start, end| Span { lang, start, end };
        let mut parts = Vec::with_capacity(3);
        if unit.lang == Lang::Ja && unit.start < at {
            parts.push(span(Lang::Ja, unit.start, at));
            parts.push(span(Lang::En, at, at + 1));
        } else {
            parts.push(span(Lang::En, unit.start, at + 1));
        }
        parts.push(span(Lang::Ja, at + 1, word.end));
        spans.splice(first..=last, parts);
    }
    spans
}

fn with_volts(chars: &[char], spans: &[Span]) -> Vec<Span> {
    let goes_on = |c: &char| matches!(c, 'a' | 'i' | 'u' | 'e' | 'o' | 'y' | 'v' | '0'..='9');
    let is_a_unit = |i: usize| {
        chars[i] == 'v'
            && !chars.get(i + 1).is_some_and(goes_on)
            && ends_in_a_count(chars, spans, i)
    };
    let mut out = Vec::with_capacity(spans.len());
    for mut span in spans.iter().copied() {
        for i in span.start..span.end {
            if span.lang == Lang::Ja && is_a_unit(i) {
                if span.start < i {
                    out.push(Span { end: i, ..span });
                }
                out.push(Span {
                    lang: Lang::En,
                    start: i,
                    end: i + 1,
                });
                span.start = i + 1;
            }
        }
        if span.start < span.end {
            out.push(span);
        }
    }
    out
}

fn letters_by_a_slash(typed: &str, fin: bool) -> bool {
    let consonant = |c: u8| c.is_ascii_lowercase() && !b"aiueo".contains(&c);
    match *typed.as_bytes() {
        [a, b'/', b] => {
            a.is_ascii_lowercase()
                && b.is_ascii_lowercase()
                && (consonant(a) || fin && consonant(b))
        }
        _ => false,
    }
}

fn letter_unit(word: &str, next: Option<&char>) -> bool {
    let unit = word.trim_start_matches(|c: char| c.is_ascii_digit());
    let electric = matches!(unit, "V" | "A" | "W");
    let vowel = matches!(unit, "E" | "I" | "O" | "U");
    unit.len() < word.len()
        && unit.len() == 1
        && unit.as_bytes()[0].is_ascii_uppercase()
        && !vowel
        && match next {
            Some(c) if c.is_ascii_uppercase() => false,
            Some(c) if c.is_ascii_digit() || "aiueo".contains(*c) => electric,
            _ => true,
        }
}

/// Whether the letter at `at` is in a run of `w` that ends the input or comes
/// before a non-letter (a laugh: no romaji goes on from it), after Japanese
/// romaji of the span starting at `start`.
fn trailing_laugh(chars: &[char], start: usize, at: usize) -> bool {
    let is_w = |c: &char| c.eq_ignore_ascii_case(&'w');
    if !is_w(&chars[at]) {
        return false;
    }
    let end = (at..chars.len())
        .find(|&j| !is_w(&chars[j]))
        .unwrap_or(chars.len());
    let first = (start..=at)
        .rev()
        .take_while(|&i| is_w(&chars[i]))
        .last()
        .unwrap_or(at);
    first > start && chars.get(end).is_none_or(|c| !c.is_ascii_alphabetic())
}

/// The length of the run of `w` the letter at `at` is in.
fn laugh_run(chars: &[char], at: usize) -> usize {
    let is_w = |j: &usize| chars[*j].eq_ignore_ascii_case(&'w');
    let end = (at..chars.len()).find(|j| !is_w(j)).unwrap_or(chars.len());
    let start = (0..=at).rev().take_while(is_w).last().unwrap_or(at);
    end - start
}

/// Whether the run of `w` at `at` ends the input (`chars` being its `last`
/// part) or a sentence's part (`,` `.` `!` `?`): a laugh there, where before
/// a space English goes on (`How are you`).
fn laugh_ends(chars: &[char], at: usize, last: bool) -> bool {
    let end = (at..chars.len())
        .find(|&j| !chars[j].eq_ignore_ascii_case(&'w'))
        .unwrap_or(chars.len());
    match chars.get(end) {
        None => last,
        Some(c) => matches!(c, ',' | '.' | '!' | '?'),
    }
}

/// The chars of `part` in a laugh: two `w` or more that no romaji goes on
/// from (the end, a space, a symbol after them), as typed (`ww`, not っw);
/// a vowel typed after makes them romaji again (`wwa`, っわ).
fn laughter(part: &[char]) -> Vec<bool> {
    let mut out = vec![false; part.len()];
    let mut i = 0;
    while i < part.len() {
        if !part[i].eq_ignore_ascii_case(&'w') {
            i += 1;
            continue;
        }
        let j = (i..part.len())
            .find(|&j| !part[j].eq_ignore_ascii_case(&'w'))
            .unwrap_or(part.len());
        let ends = part.get(j).is_none_or(|c| !c.is_ascii_alphabetic());
        if j - i >= 2 && ends {
            out[i..j].fill(true);
        }
        i = j;
    }
    out
}

/// A period of Japanese text that stays one: in a run of periods (`...`,
/// not 。。。) or after an initial (`J.`, `A.R.C.`: a Latin letter
/// `after_latin`, with none before it). After a word it is the sentence's
/// end (Google。).
fn period_as_typed(part: &[char], at: usize, shown: &str, after_latin: bool) -> bool {
    let run = at > 0 && part[at - 1] == '.' || part.get(at + 1) == Some(&'.');
    let mut back = shown.chars().rev();
    let initial = after_latin
        && back.next().is_some_and(|c| c.is_ascii_alphabetic())
        && !back.next().is_some_and(|c| c.is_ascii_alphabetic());
    run || initial
}

/// What the spans of `typed` show (`render_parts`, default symbols, the
/// pending romaji appended).
pub fn render(typed: &str, spans: &[Span], fin: bool) -> String {
    let chars: Vec<char> = typed.chars().collect();
    let (text, pending) = render_parts(&chars, spans, fin, &HashMap::new());
    text + &pending
}

#[cfg(feature = "tuning")]
pub mod tuning {
    use anyhow::Result;

    use super::{Lang, MixedModel, MixedParams, Span};

    pub const PARAMS: [&str; MixedParams::NAMES.len()] = MixedParams::NAMES;

    pub trait Tuning {
        fn param(&mut self, name: &str) -> Option<&mut f64>;
        fn set_param(&mut self, assignment: &str) -> Result<()>;
        fn params_text(&self) -> String;
        fn add_names(&mut self, tsv: &str);
        fn segment_masked(
            &self,
            typed: &str,
            before: Option<&str>,
            fin: bool,
            mask: Option<&[Option<Lang>]>,
        ) -> (Vec<Span>, f64);
        fn frequency(&self, word: &str) -> Option<f64>;
    }

    impl Tuning for MixedModel {
        fn param(&mut self, name: &str) -> Option<&mut f64> {
            self.english_costs = Default::default();
            self.params.field(name)
        }

        fn set_param(&mut self, assignment: &str) -> Result<()> {
            self.english_costs = Default::default();
            self.params.set(assignment)
        }

        fn params_text(&self) -> String {
            self.params.to_text()
        }

        fn add_names(&mut self, tsv: &str) {
            MixedModel::add_names(self, tsv)
        }

        fn segment_masked(
            &self,
            typed: &str,
            before: Option<&str>,
            fin: bool,
            mask: Option<&[Option<Lang>]>,
        ) -> (Vec<Span>, f64) {
            MixedModel::segment_masked(self, typed, before, fin, mask)
        }

        fn frequency(&self, word: &str) -> Option<f64> {
            MixedModel::frequency(self, word)
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A small model: the kana of a few readings, a few Latin words with
    /// their counts in Japanese and English text, tuned-like parameters.
    pub(crate) fn model() -> MixedModel {
        model_with("")
    }

    pub(crate) fn model_with(more: &str) -> MixedModel {
        let readings = [
            "きょうはいいてんきですね",
            "あしたまでにきてください",
            "そのためにべんきょうする",
            "でけんさくした。",
            "とうきょうにすむ",
            "かいぎはさんじからです",
            "これはぺんです。",
            "わたしはがくせいです。",
            "ありがとうございます。",
            "けんさくしてみた",
            "にほんごをはなす",
            "ばいになる",
            // Latin words as `@`, as in mixed text
            "@をつかう",
            "@のせってい",
            "@でけんさくした。",
            "@をひかくした。",
        ];
        let mut grams: HashMap<String, u32> = HashMap::new();
        for r in readings {
            let chars: Vec<char> = format!("^{r}$").chars().collect();
            for n in 1..=3 {
                for g in chars.windows(n) {
                    *grams.entry(g.iter().collect()).or_insert(0) += 1;
                }
            }
        }
        let kana: String = grams.iter().map(|(g, c)| format!("{g}\t{c}\n")).collect();
        let latin = "google\t500\t100\ngithub\t100\t20\nmade\t5\t500\ntokyo\t50\t50\n\
                     hello\t100\t300\nexample\t50\t200\ncom\t300\t500\nexample.com\t20\t50\n\
                     https\t100\t100\ngo\t50\t2000\nk\t300\t300\nmelty\t100\t10\n";
        let params = "switch_in=1\nswitch_out=5.7\nen_en=8.4\nstart_en=3\nleftover=30.7\n\
                      upper=30.7\nknown=0.95\nja_text=0.99\nsymbol=5.9\ndigit=2.7\ncase_break=11.2\n";
        MixedModel::from_texts(&kana, &format!("{latin}{more}"), Some(params)).unwrap()
    }

    #[test]
    fn a_letter_joined_by_a_sign_is_a_letter_and_an_arrow_is_as_typed() {
        let m = model();
        for (typed, want) in [
            ("a>b", "a>b"),
            ("a=1", "a=1"),
            ("i=0kara", "i=0から"),
            ("i++", "i++"),
            ("a+b=c", "a+b=c"),
            ("a*bwotsukau", "a*bをつかう"),
            ("(a>b)", "（a>b）"),
            ("a->b", "a->b"),
            ("1->2", "1->2"),
            ("->", "->"),
            ("ashita=>kita", "あした=>きた"),
            ("ko-hi->kita", "こーひー＞きた"),
            ("kita>ashita", "きた＞あした"),
            ("kita>", "きた＞"),
            ("a-", "あー"),
            ("aa=", "ああ＝"),
        ] {
            assert_eq!(shown(&m, typed, None), want, "{typed}");
        }
    }

    #[test]
    fn a_known_word_is_not_cut_where_kana_can_be_read() {
        let m = model_with(
            "type\t2840\t611\nsurf\t73\t23\ngdo\t30\t0\njk\t40\t0\njkc\t60\t0\nok\t9000\t800\n\
             mook\t90\t5\ncd\t9000\t10\nmacd\t284\t0\nfew\t5\t90\nmelty\t9\t0\n\
             land\t368\t379\ndna\t4750\t81\nfda\t900\t9\nidf\t124\t0\n",
        );
        for (cut, want) in [
            ("E:melty|J:pewotsukau", "E:meltype|J:wotsukau"),
            ("E:g|J:dodekensakushita", "E:gdo|J:dekensakushita"),
            ("J:ha|E:g|J:dode", "J:ha|E:gdo|J:de"),
            ("J:nosurfwotsukau", "J:no|E:surf|J:wotsukau"),
            ("E:jk|J:chande", "E:jk|J:chande"),
            ("J:demo|E:ok", "J:demo|E:ok"),
            ("J:doramacdde", "J:doramacdde"),
            ("E:g|J:dosuru", "E:gdo|J:suru"),
            ("E:land|J:na", "E:land|J:na"),
            ("E:idf|J:da", "E:idf|J:da"),
            ("E:sdf|J:da", "E:sdf|J:da"),
        ] {
            let mut typed = String::new();
            let mut spans = Vec::new();
            for part in cut.split('|') {
                let start = typed.len();
                typed += &part[2..];
                let lang = if part.starts_with('E') {
                    Lang::En
                } else {
                    Lang::Ja
                };
                spans.push(Span {
                    lang,
                    start,
                    end: typed.len(),
                });
            }
            let mask: Vec<Option<Lang>> = spans
                .iter()
                .flat_map(|s| vec![Some(s.lang); s.end - s.start])
                .collect();
            let (_, cost) = m.segment_masked(&typed, None, true, Some(&mask));
            let read: Vec<String> = m
                .word_over_a_cut(&typed, None, true, None, spans, cost)
                .iter()
                .map(|s| {
                    let lang = if s.lang == Lang::En { "E" } else { "J" };
                    format!("{lang}:{}", &typed[s.start..s.end])
                })
                .collect();
            assert_eq!(read.join("|"), want);
        }
    }

    #[test]
    fn a_known_word_and_a_particle_stand_where_japanese_makes_no_word() {
        let m = model_with(
            "pc\t32000\t200\nmac\t12000\t100\nmacd\t284\t0\nline\t10000\t800\n\
             id\t13000\t100\nbit\t3600\t700\nis\t10000\t30000\nzq\t20\t0\n",
        );
        let lexicon = Lexicon::from_table(
            "は\tは\t2.0\tpart\nで\tで\t2.5\tpart\nを\tを\t2.4\tpart\nの\tの\t2.9\tpart\n\
             この\tこの\t6.0\tother\n医者\tいしゃ\t8.0\tnoun\n動く\tうごく\t8.0\tverb\n\
             です\tです\t3.0\taux\nえ\tえ\t9.0\tintj\nと\tと\t3.0\tpart\n\
             担当\tたんとう\t7.0\tnoun\n者\tしゃ\t6.0\tnoun\n",
        );
        let read = |typed: &str, before: Option<&str>, fin: bool| {
            let casing = Casing::default();
            let (chars, spans) = m.cased_with(typed, before, fin, casing, Some(&lexicon));
            let (text, pending) = render_parts(&chars, &spans, fin, &HashMap::new());
            text.to_lowercase() + &pending
        };
        for before in [None, Some("です。")] {
            for (typed, want) in [
                ("pcha", "pcは"),
                ("pchaugoku", "pcはうごく"),
                ("macde", "macで"),
                ("macdeugoku", "macでうごく"),
                ("linewo", "lineを"),
                ("idde", "idで"),
                ("konopcha", "このpcは"),
                ("konomacde", "このmacで"),
                ("isha", "いしゃ"),
                ("konoisha", "このいしゃ"),
                ("tantoushaha", "たんとうしゃは"),
                ("zqha", "zqは"),
            ] {
                assert_eq!(read(typed, before, true), want, "{before:?} {typed}");
            }
        }
        assert_eq!(read("tantoushadek", None, false), "たんとうしゃでk");
        assert_eq!(read("konolinede", Some("です。"), false), "このlineで");
    }

    #[test]
    fn a_plural_before_wa_is_no_company() {
        let mut m = model_with(
            "server\t6000\t600\nservers\t130\t100\napple\t11000\t300\napples\t30\t40\n\
             google\t27000\t500\nkey\t3000\t300\nkeys\t160\t130\nwindows\t2000000\t1000000\n",
        );
        m.add_names("Apple\t5\n");
        for (word, rest, want) in [
            ("server", "sha", "serversは"),
            ("server", "sharyou", "serversはりょう"),
            ("key", "shanai", "keysはない"),
            ("server", "shano", "serverしゃの"),
            ("server", "ga", "serverが"),
            ("google", "sha", "googleしゃ"),
            ("apple", "sha", "appleしゃ"),
        ] {
            let typed = format!("{word}{rest}");
            let part = |lang, start, end| Span { lang, start, end };
            let spans = vec![
                part(Lang::En, 0, word.len()),
                part(Lang::Ja, word.len(), typed.len()),
            ];
            let spans = m.plural_and_a_particle(&typed, spans);
            assert_eq!(render(&typed, &spans, true), want, "{typed}");
        }
    }

    #[test]
    fn a_longer_word_before_a_particle_needs_to_be_known_less_well() {
        let m = model_with("reset\t120\t20\nbind\t90\t20\nwindows\t2000000\t1000000\n");
        let lexicon = Lexicon::from_table(
            "を\tを\t2.4\tpart\nと\tと\t3.0\tpart\nは\tは\t2.0\tpart\n\
             この\tこの\t6.0\tother\nび\tび\t9.0\tnoun\n",
        );
        for (typed, want) in [
            ("resetto", "resetと"),
            ("konoresetto", "このresetと"),
            ("bindha", "bindは"),
        ] {
            let spans = m.segment_with(typed, None, true, Some(&lexicon));
            assert_eq!(render(typed, &spans, true), want, "{typed}");
        }
    }

    #[test]
    fn a_number_with_a_power_of_ten_is_as_typed() {
        let m = model();
        for (typed, want) in [
            ("1e-4", "1e-4"),
            ("korewo1e-4ni", "これを1e-4に"),
            ("1.5e-3kara", "1.5e-3から"),
            ("2e5", "2e5"),
            ("1e+10", "1e+10"),
            ("3en", "3えん"),
            ("1e-", "1えー"),
        ] {
            assert_eq!(cased(&m, typed, None), want, "{typed}");
        }
    }

    #[test]
    fn a_capital_and_a_particle_at_the_end_are_no_word() {
        let m = model_with("the\t500\t800\nanimation\t300\t300\nthema\t5\t5\n");
        let read = |typed: &str, before: Option<&str>, fin: bool| {
            let (chars, spans) = m.cased(typed, before, fin, Casing::default());
            let (text, pending) = render_parts(&chars, &spans, fin, &HashMap::new());
            text + &pending
        };
        for (typed, before, want) in [
            ("Ade", None, "Aで"),
            ("Bga", Some("どちら？"), "Bが"),
            ("kaigiAni", None, "かいぎAに"),
            ("Amade", None, "Aまで"),
            ("Aha?", None, "Aは？"),
            ("The", None, "The"),
            ("Ito", None, "Ito"),
            ("Ade", Some("Hello "), "Ade"),
        ] {
            assert_eq!(read(typed, before, true), want, "{typed}");
        }
        assert_eq!(read("Ani", None, false), "Ani");
        assert_eq!(read("Bni", None, false), "Bに");
    }

    #[test]
    fn a_sequel_spelt_with_zu_does_not_begin_with_not() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for (typed, want) in [
            ("notsuzuki", "のつずき"),
            ("notsuzukiwo", "のつずきを"),
            ("anotsuzuki", "あのつずき"),
            ("pagenotsuzuki", "pageのつずき"),
            ("NOTsuzuki", "NOTすずき"),
            ("petsuzuki", "petすずき"),
            ("not", "not"),
        ] {
            let (chars, spans) = m.cased_with(typed, None, true, Casing::default(), None);
            let read = render_parts(&chars, &spans, true, &HashMap::new());
            assert_eq!(read.0 + &read.1, want, "{typed}");
        }
    }

    #[test]
    fn overlapping_and_cut_spans_neither_repeat_nor_break_what_is_typed() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        let lexicon = Lexicon::from_table("見る\tみる\t5.0\tverb\nから\tから\t3.0\tpart\n");
        let casing = Casing {
            sentences: false,
            ..Casing::default()
        };
        for (typed, want) in [
            ("X -=>", "X -=>"),
            ("X -->", "X -->"),
            ("foo -=>", "foo -=>"),
            ("X -1e3", "X -1e3"),
            ("foo -1e-3", "foo -1e-3"),
            ("user@mail.common.ai", "user@mail.common.ai"),
            ("Kaironara@example.com", "Kaironara@example.com"),
            ("/home/Kaironara/a", "/home/Kaironara/a"),
            ("example.comkara", "example.comから"),
        ] {
            let (chars, spans) = m.cased_with(typed, None, true, casing, Some(&lexicon));
            let read = render_parts(&chars, &spans, true, &HashMap::new());
            assert_eq!(read.0 + &read.1, want, "{typed}");
        }
        for word in ["pc", "css", "web", "server", "chrome", "google"] {
            for more in ["m", "mi", "r", "ra", "s", "d", "p", "pc"] {
                for fin in [false, true] {
                    let typed = format!("{word}kara{more}");
                    let (chars, spans) = m.cased_with(&typed, None, fin, casing, Some(&lexicon));
                    let read: String = chars.iter().collect();
                    assert!(read.eq_ignore_ascii_case(&typed), "{typed}: {read}");
                    let cut = spans.windows(2).all(|w| w[0].end <= w[1].start);
                    assert!(cut, "{typed}: {spans:?}");
                }
            }
        }
    }

    #[test]
    fn a_letter_before_sh_or_ch_leaves_it_whole() {
        let cut_at = |typed: &str, start: usize, cut: usize| {
            let end = typed.chars().count();
            let span = |lang, start, end| Span { lang, start, end };
            let spans = vec![span(Lang::En, start, cut), span(Lang::Ja, cut, end)];
            letter_before_a_digraph(typed, spans)[0].end
        };
        for (typed, start, cut, want) in [
            ("Tshatsu", 0, 2, 1),
            ("Tchi-mu", 0, 2, 1),
            ("kuroiYshatsu", 5, 7, 6),
            ("t-shatsu", 0, 3, 2),
            ("Tsugiha", 0, 2, 2),
            ("Docshairu", 0, 4, 4),
            ("UIsha", 0, 3, 3),
            ("tshatsu", 0, 2, 2),
            ("Tsh", 0, 2, 2),
        ] {
            assert_eq!(cut_at(typed, start, cut), want, "{typed}");
        }
    }

    #[test]
    fn a_hyphen_after_a_space_is_as_typed_and_so_is_its_command() {
        let m = model_with("git\t500\t10\ncommit\t500\t10\nbuild\t500\t10\n");
        for (typed, want) in [
            ("hello -", "Hello -"),
            ("hello - tokyo", "Hello - tokyo"),
            ("git commit -m", "git commit -m"),
            ("git build --release", "git build --release"),
            ("git build --oneline -n", "git build --oneline -n"),
            ("google ->", "Google ->"),
            ("git build /etc", "git build /etc"),
            ("ko-hi-", "こーひー"),
            ("-", "ー"),
        ] {
            assert_eq!(cased(&m, typed, None), want, "{typed}");
        }
        for (before, typed, want) in [
            ("claude ", "/rc", "/rc"),
            ("cd ", "/etc", "/etc"),
            ("cd ", "/etc/nginx", "/etc/nginx"),
            ("ls ", "-la", "-la"),
            ("git commit ", "-m", "-m"),
            ("Google ", "-", "-"),
            ("claude ", "kaigi", "かいぎ"),
            ("コーヒ", "-", "ー"),
            ("これは ", "/kaigi", "・かいぎ"),
            ("", "/kaigi", "・かいぎ"),
        ] {
            let read = cased(&m, typed, Some(before)).replace('／', "・");
            assert_eq!(read, want, "{before}|{typed}");
        }
    }

    #[test]
    fn a_word_with_a_letter_romaji_leaves_over_is_english() {
        let m =
            model_with("ux\t1443\t7\noff\t4195\t1893\nbt\t203\t43\ncron\t190\t0\nok\t900\t90\n");
        for (typed, want) in [
            ("uxkaigi", "uxかいぎ"),
            ("50%off", "50％off"),
            ("50%offdesu", "50％offです"),
            ("(off)", "（off）"),
            ("cronhakita", "cronはきた"),
        ] {
            assert_eq!(shown(&m, typed, None), want, "{typed}");
        }
        for (typed, done, want) in [
            ("oknani", true, None),
            ("ok", true, Some(2)),
            ("ok", false, None),
            ("off", false, None),
            ("offd", false, Some(3)),
            ("btesuto", true, None),
            ("offnkai", true, None),
            ("offnkai", false, None),
            ("offnaka", true, Some(3)),
            ("offnyuu", true, Some(3)),
            ("kita", true, None),
        ] {
            let run: Vec<char> = typed.chars().collect();
            assert_eq!(m.word_with_a_leftover(&run, done), want, "{typed} {done}");
        }
    }

    #[test]
    fn a_word_english_before_a_space_stays_english_as_the_next_is_typed() {
        let m = model_with("use\t900\t9000\nkey\t1670\t691\n");
        let typing = |typed: &str| render(typed, &m.segment_with(typed, None, false, None), true);
        let english = |typed: &str| typing(typed).starts_with("use");
        assert!(english("use "));
        for typed in ["use k", "use ke", "use key", "use key ", "use key k"] {
            assert!(english(typed), "{typed}: {}", typing(typed));
        }
        assert_eq!(typing("use key"), "use key");
    }

    #[test]
    fn the_dot_of_a_file_name_or_a_domain_stays_a_dot() {
        let m = model_with("memo\t409\t22\ntoyota\t229\t71\n");
        let lexicon = Lexicon::from_table(
            "会議\tかいぎ\t8.0\tnoun\nメール\tめーる\t8.0\tnoun\nよさん\tよさん\t7.8\tnoun\n\
             予算\tよさん\t9.1\tnoun\n見積もり\tみつもり\t11.0\tnoun\nはい\tはい\t8.6\tintj\n\
             肺\tはい\t10.9\tnoun\nそう\tそう\t5.0\tadv\nです\tです\t3.0\taux\n\
             の\tの\t3.0\tpart\n",
        );
        for (typed, want) in [
            ("kaigi.docx", "かいぎ.docx"),
            ("kaigi.docxwotsukau", "かいぎ.docxをつかう"),
            ("kaigi_2026.xlsx", "かいぎ_2026.xlsx"),
            ("kaigi-2.docx", "かいぎ-2.docx"),
            ("kaigi_yosan.xlsx", "かいぎ_よさん.xlsx"),
            ("yosannnokaigi.pdf", "よさんのかいぎ.pdf"),
            ("kaigi.docx.zip", "かいぎ.docx.zip"),
            ("kaigi.docxnokaigi.pdf", "かいぎ.docxのかいぎ.pdf"),
            ("me-ru.txt", "めーる.txt"),
            ("mitsumori.pdf", "みつもり.pdf"),
            ("memo.txt", "memo.txt"),
            ("toyota.co.jp", "toyota.co.jp"),
            ("kaigi.jp", "かいぎ.jp"),
            ("soudesu.pdf", "そうです。pdf"),
            ("hai.pdf", "はい。pdf"),
            ("kaigi.", "かいぎ。"),
            ("kaigi.desu", "かいぎ。です"),
            ("kaigi_desu.", "かいぎ＿です。"),
        ] {
            for fin in [true, false] {
                let spans = m.segment_with(typed, None, fin, Some(&lexicon));
                assert_eq!(render(typed, &spans, true), want, "{typed} {fin}");
            }
        }
    }

    #[test]
    fn a_letter_before_a_number_and_a_dot_file_stay_as_typed() {
        let m = model_with("e2e\t18\t0\nenv\t195\t4\ngitignore\t25\t0\n");
        for (typed, want) in [
            ("a4saizu", "a4さいず"),
            ("a1kara", "a1から"),
            ("a4,b5", "a4、b5"),
            ("(a4)", "（a4）"),
            ("n3wo", "n3を"),
            ("e2etesuto", "e2eてすと"),
            ("s3niageru", "s3にあげる"),
            ("kamia4", "かみあ4"),
            ("hai4", "はい4"),
            ("a-4", "あー4"),
            (".env", ".env"),
            (".envwo", ".envを"),
            ("kono.envwo", "この.envを"),
            (".gitignoreni", ".gitignoreに"),
            (".tugini", "。つぎに"),
            (".enwo", "。えんを"),
            (".NET", ".NET"),
            (".NETno", ".NETの"),
            (".txt", ".txt"),
            (".txtno", ".txtの"),
            ("kono.jsonwo", "この.jsonを"),
            (".comno", ".comの"),
            (".gifuno", "。ぎふの"),
            (".pyno", ".pyの"),
            (".rswo", ".rsを"),
            (".ggufwo", ".ggufを"),
            (".datte", "。だって"),
            (".bakkari", "。ばっかり"),
            (".gogo", "。ごご"),
            (".tsugi", "。つぎ"),
            (".sharin", "。しゃりん"),
            (".dbwo", ".dbを"),
            (".kore", "。これ"),
            ("a", "あ"),
        ] {
            for fin in [true, false] {
                let spans = m.segment(typed, None, fin);
                assert_eq!(render(typed, &spans, true), want, "{typed} {fin}");
            }
        }
    }

    #[test]
    fn the_shipped_model_reads_an_english_word_up_to_its_particle() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for (typed, want) in [
            ("konosetupwo", "このsetupを"),
            ("purojekutonosetupdeugoku", "ぷろじぇくとのsetupでうごく"),
            ("konodevha", "このdevは"),
            ("refwohiraku", "refをひらく"),
            ("konogifwo", "このgifを"),
            ("fileno", "fileの"),
            ("filenoshuusei", "fileのしゅうせい"),
            ("pageno,", "pageの、"),
            ("prgakita", "prがきた"),
            ("planttenani", "planってなに"),
            ("fileno.py", "fileno.py"),
            ("techno", "techno"),
            ("waymo", "waymo"),
            ("send fileno", "send fileno"),
            ("ookumonodnakisaigadekinai", "おおくものdなきさいができない"),
            ("nihonnnosho-to", "にほんのしょーと"),
        ] {
            assert_eq!(shown(&m, typed, None), want, "{typed}");
        }
    }

    #[test]
    fn the_shipped_model_reads_ok_after_kana() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for (typed, want) in [
            ("tsukatteok.", "つかってok。"),
            ("shiteok,susunde", "してok、すすんで"),
            ("koredeokkana", "これでokかな"),
            ("korehaokkadouka", "これはokかどうか"),
            ("okka?", "okか？"),
            ("okkanai", "おっかない"),
            ("haokkanai", "はおっかない"),
            ("okkake", "おっかけ"),
            ("shiteoku.", "しておく。"),
            ("kioku.", "きおく。"),
            ("kuwashikuok-do", "くわしくおkーど"),
        ] {
            assert_eq!(shown(&m, typed, None), want, "{typed}");
        }
        let typing = |typed: &str| render(typed, &m.segment(typed, None, false), false);
        assert_eq!(typing("koredeokkana"), "これでokかな");
        assert_eq!(typing("okkana"), "おっかな");
        assert_eq!(typing("shiteok"), "しておk");
    }

    #[test]
    fn an_english_word_that_is_no_word_in_kana_is_english_before_a_particle() {
        let m = model_with(
            "data\t3473\t1586\ntoken\t237\t18\nmain\t971\t589\noda\t393\t0\n\
             todo\t985\t7\ntoto\t306\t4\nsite\t1063\t1183\nmon\t300\t200\n\
             windows\t2000000\t1000000\n",
        );
        let lexicon = Lexicon::from_table(
            "都県\tとけん\t14.3\tnoun\nマイン\tまいん\t13.7\tnoun\n織田\tおだ\t13.6\tname\n\
             整え\tととのえ\t10.0\tverb\nTOTO\tとと\t14.4\tname\n門\tもん\t9.0\tnoun\n\
             トド\tとど\t15.0\tnoun\n届か\tとどか\t9.0\tverb\nだけ\tだけ\t4.0\tpart\n\
             し\tし\t4.0\tverb\nて\tて\t2.0\tpart\nも\tも\t3.0\tpart\n\
             を\tを\t3.4\tpart\nが\tが\t3.6\tpart\nに\tに\t3.2\tpart\nの\tの\t2.9\tpart\n\
             この\tこの\t6.0\tother\nい\tい\t9.0\tverb\n",
        );
        for (typed, want) in [
            ("dataga", "dataが"),
            ("konodatano", "このdataの"),
            ("tokenwo", "tokenを"),
            ("tokenni", "tokenに"),
            ("datadake", "dataだけ"),
            ("mainka", "mainか"),
            ("data)", "data）"),
            ("main,", "main、"),
            ("korehatoken.", "これはtoken。"),
            ("koremotoken,", "これもとけん、"),
            ("token!", "とけん！"),
            ("todokanakute", "とどかなくて"),
            ("tododake", "todoだけ"),
            ("konotokenno", "このtokenの"),
            ("mainni", "mainに"),
            ("odaga", "おだが"),
            ("totonoewo", "ととのえを"),
            ("sitemo", "しても"),
            ("monni", "もんい"),
        ] {
            let spans = m.segment_with(typed, None, true, Some(&lexicon));
            assert_eq!(render(typed, &spans, true), want, "{typed}");
        }
    }

    #[test]
    fn an_english_word_whose_kana_make_no_word_is_english_before_a_particle() {
        let m = model_with(
            "daemon\t127\t3\nmanage\t30\t20\nchain\t40\t60\nannai\t60\t5\n\
             taenu\t60\t0\nrage\t40\t20\nwindows\t2000000\t1000000\n",
        );
        let lexicon = Lexicon::from_table(
            "だ\tだ\t5.0\taux\nえもん\tえもん\t16.0\tname\nま\tま\t9.0\tnoun\n\
             投げ\tなげ\t12.0\tnoun\n\
             案\tあん\t11.0\tnoun\n愛\tあい\t11.0\tnoun\n耐え\tたえ\t12.0\tverb\n\
             ぬ\tぬ\t9.0\taux\nラゲ\tらげ\t12.0\tname\nチャイン\tちゃいん\t18.1\tname\nで\tで\t3.0\tpart\n\
             それ\tそれ\t6.0\tother\nは\tは\t3.0\tpart\nを\tを\t3.4\tpart\n\
             の\tの\t2.9\tpart\nため\tため\t7.0\tnoun\nに\tに\t3.2\tpart\n",
        );
        for (typed, want) in [
            ("daemonha", "daemonは"),
            ("soredemanagewo", "それでmanageを"),
            ("managenotameni", "manageのために"),
            ("chainwo", "chainを"),
            ("annaiha", "あんあいは"),
            ("taenuha", "たえぬは"),
            ("rageha", "らげは"),
        ] {
            let spans = m.segment_with(typed, None, true, Some(&lexicon));
            assert_eq!(render(typed, &spans, true), want, "{typed}");
        }
    }

    #[test]
    fn a_word_that_is_none_in_kana_is_english_before_a_number() {
        let mut m = model_with(
            "theta\t202\t4\nsize\t987\t681\nenv\t195\t4\nmode\t903\t134\nsite\t1063\t1183\n\
             node\t513\t22\n",
        );
        m.add_bundled_names();
        let lexicon = Lexicon::from_table(
            "して\tして\t13.8\tother\nし\tし\t4.0\taux\nて\tて\t3.0\tpart\nので\tので\t2.8\tpart\n\
             モデ\tもで\t17.5\tname\nも\tも\t4.4\tpart\nで\tで\t3.0\tpart\n\
             社\tしゃ\t9.3\tnoun\nこれ\tこれ\t6.0\tother\nは\tは\t3.0\tpart\nを\tを\t3.4\tpart\n\
             大\tだい\t9.0\tnoun\n倍\tばい\t9.0\tnoun\n",
        );
        for (typed, want) in [
            ("theta2wo", "theta2を"),
            ("size2", "size2"),
            ("korehasize10", "これはsize10"),
            ("env2", "env2"),
            ("cu128", "cu128"),
            ("mode2", "mode2"),
            ("qwen3ha", "qwen3は"),
            ("sha256", "sha256"),
            ("site2", "して2"),
            ("node2", "ので2"),
            ("dai2", "だい2"),
            ("xwo2bai", "xを2ばい"),
            ("size(", "size（"),
            ("env=", "env＝"),
            ("(theta)", "（theta）"),
            ("size_max", "size_max"),
            ("mode(", "もで（"),
            ("site(", "して（"),
            ("ooo(", "おおお（"),
        ] {
            let spans = m.segment_with(typed, None, true, Some(&lexicon));
            assert_eq!(render(typed, &spans, true), want, "{typed}");
        }
    }

    #[test]
    fn a_rare_english_word_that_is_nonsense_in_kana_is_english() {
        let mut m = model_with(
            "rename\t30\t10\nname\t3000\t2000\nbase\t2000\t2000\nrebase\t9\t1\n\
             remote\t800\t300\ngemini\t20\t10\nmini\t900\t200\nsonoma\t30\t10\n\
             windows\t2000000\t1000000\n",
        );
        m.add_names("Gemini\t5\nSonoma\t5\n");
        let lexicon = Lexicon::from_table(
            "し\tし\t4.0\tverb\nて\tて\t2.0\tpart\nた\tた\t2.0\taux\n\
             を\tを\t3.4\tpart\nは\tは\t3.0\tpart\nに\tに\t3.2\tpart\n\
             で\tで\t3.0\tpart\nこの\tこの\t6.0\tother\nその\tその\t6.0\tother\n\
             ま\tま\t9.0\tnoun\nまし\tまし\t6.0\taux\nミニ\tみに\t12.0\tnoun\n\
             滑\tなめ\t12.0\tnoun\n下\tげ\t11.0\tnoun\n",
        );
        for (typed, want) in [
            ("renamesite", "renameして"),
            ("konorenamewo", "このrenameを"),
            ("sorewogeminiha", "それをgeminiは"),
            ("rebasesite", "rebaseして"),
            ("geminiha", "geminiは"),
            ("geminisite", "geminiして"),
            ("sonomasite", "そのまして"),
            ("minisite", "みにして"),
        ] {
            let spans = m.segment_with(typed, None, true, Some(&lexicon));
            assert_eq!(render(typed, &spans, true), want, "{typed}");
        }
    }

    #[test]
    fn a_word_with_an_english_ending_is_no_japanese_phrase() {
        let m = model_with("gaussian\t19\t1\nautomaton\t9\t0\ngaussiana\t9\t0\n");
        let lexicon = Lexicon::from_table(
            "が\tが\t3.0\tpart\nうっし\tうっし\t6.0\tnoun\n案\tあん\t6.0\tnoun\n\
             穴\tあな\t6.0\tnoun\n会う\tあう\t4.0\tverb\nと\tと\t3.0\tpart\n\
             窓\tまと\t6.0\tnoun\nん\tん\t4.0\tpart\nを\tを\t3.0\tpart\n",
        );
        for (typed, want) in [
            ("gaussianwo", "gaussianを"),
            ("automatonwo", "automatonを"),
            ("gaussianawo", "がうっしあなを"),
        ] {
            let spans = m.segment_with(typed, None, true, Some(&lexicon));
            assert_eq!(render(typed, &spans, true), want, "{typed}");
        }
    }

    #[test]
    fn a_japanese_word_the_english_table_has_in_romaji_is_japanese() {
        let m = model_with(
            "takahashi\t103\t0\nokumura\t8\t2\nheroku\t289\t0\nsumomomomo\t3\t0\n\
             hayakukaesitai\t3\t0\ntoronto\t75\t76\nfunhouse\t7\t0\nfun\t30\t90\n\
             house\t40\t200\ngaruna\t9\t0\nkeisuke\t23\t0\nmottainai\t38\t0\n\
             samurai\t162\t8\nraison\t15\t3\nmineo\t998\t2\nandante\t37\t1\n\
             opinion\t182\t181\nsafari\t1761\t21\nmap\t900\t900\n",
        );
        let lexicon = Lexicon::from_table(
            "圭介\tけいすけ\t16.6\tname\nモッタイナイ\tもったいない\t16.3\tnoun\n\
             侍\tさむらい\t13.4\tnoun\n来村\tらいそん\t17.0\tname\n峯尾\tみねお\t17.6\tname\n\
             アンダンテ\tあんだんて\t16.2\tnoun\n\
             高橋\tたかはし\t12.3\tname\n奥村\tおくむら\t14.6\tname\nHeroku\tへろく\t15.9\tname\n\
             すもも\tすもも\t15.0\tnoun\nもも\tもも\t11.0\tnoun\n早く\tはやく\t8.0\tadj\n\
             返し\tかえし\t8.0\tverb\nたい\tたい\t4.0\taux\nトロント\tとろんと\t13.8\tname\n\
             オピニオン\tおぴにおん\t14.9\tnoun\nサファリ\tさふぁり\t14.0\tnoun\n\
             分\tふん\t6.0\tnoun\n方\tほう\t5.0\tnoun\nせ\tせ\t5.0\tverb\n\
             ガルナ\tがるな\t19.0\tname\nの\tの\t3.0\tpart\n",
        );
        let read = |typed: &str, before: Option<&str>| {
            render(
                typed,
                &m.segment_with(typed, before, true, Some(&lexicon)),
                true,
            )
        };
        for (typed, want) in [
            ("takahashi", "たかはし"),
            ("okumura", "おくむら"),
            ("takahashi.", "たかはし。"),
            ("hayakukaesitai", "はやくかえしたい"),
            ("sumomomomo", "sumomomomo"),
            ("heroku", "heroku"),
            ("toronto", "とろんと"),
            ("torontoni", "とろんとに"),
            ("toronto map", "toronto map"),
            ("opinion", "opinion"),
            ("safari", "safari"),
            ("funhouse", "funhouse"),
            ("garuna", "garuna"),
            ("keisuke", "けいすけ"),
            ("e-ai", "えーあい"),
            ("e-aiwo", "えーあいを"),
            ("mottainai", "もったいない"),
            ("samurai", "さむらい"),
            ("raison", "raison"),
            ("mineo", "mineo"),
            ("andante", "andante"),
            ("Takahashi", "Takahashi"),
            ("hello takahashi", "hello takahashi"),
            ("takahashi@example.com", "takahashi@example.com"),
        ] {
            assert_eq!(read(typed, None), want, "{typed}");
        }
        assert_eq!(read("takahashi", Some("hello ")), "takahashi");
        assert_eq!(read("takahashi", Some("これは")), "たかはし");
        assert_eq!(read("takahashi", Some("google")), "たかはし");
        assert_eq!(shown(&m, "takahashi", None), "takahashi");
        for (typed, want) in [
            ("takahas", "たかはs"),
            ("takahash", "たかはsh"),
            ("mottaina", "もったいな"),
            ("keisuk", "けいすk"),
            ("minamino", "みなみの"),
            ("toront", "とろんt"),
            ("funhous", "funhous"),
        ] {
            let spans = m.segment_with(typed, None, false, Some(&lexicon));
            assert_eq!(render(typed, &spans, false), want, "{typed}");
        }
        let no = "sumomomomono";
        let spans = m.segment_with(no, None, true, Some(&lexicon));
        assert_eq!(render(no, &spans, true), "すももももの");
        assert_eq!(spans.len(), 1);
    }

    #[test]
    fn an_english_word_does_not_cut_a_common_japanese_one() {
        let m = model_with("midi\t900\t900\nmad\t900\t900\nandoroido\t9\t0\nheroku\t289\t0\n");
        let lexicon = Lexicon::from_table(
            "身近\tみぢか\t8.2\tadjn\n間近\tまぢか\t9.9\tnoun\nミヂカ\tみぢか\t8.0\tnoun\n\
             Android\tあんどろいど\t11.2\tnoun\nアンドロイド\tあんどろいど\t11.9\tnoun\n\
             Heroku\tへろく\t15.9\tname\nヘロク\tへろく\t15.9\tname\n\
             に\tに\t3.0\tpart\nか\tか\t4.0\tpart\nで\tで\t3.0\tpart\nの\tの\t3.0\tpart\n",
        );
        for (typed, want) in [
            ("midika", "みぢか"),
            ("midikani", "みぢかに"),
            ("madikani", "まぢかに"),
            ("midikara", "midiから"),
            ("midide", "midiで"),
            ("midino", "midiの"),
            ("andoroido", "あんどろいど"),
            ("heroku", "heroku"),
        ] {
            let spans = m.segment_with(typed, None, true, Some(&lexicon));
            assert_eq!(render(typed, &spans, true), want, "{typed}");
        }
    }

    #[test]
    fn a_known_word_ends_before_ka_da_tte_and_made() {
        let mut m = model_with(
            "ime\t602\t2\nrpa\t54\t0\ntoml\t4\t0\nata\t900\t10\n\
             open\t9000\t9000\noll\t9000\t9000\nzig\t18\t0\n",
        );
        m.add_bundled_names();
        let lexicon = Lexicon::from_table(
            "か\tか\t4.0\tpart\nだ\tだ\t4.0\taux\nって\tって\t5.0\tpart\nまで\tまで\t5.0\tpart\n\
             に\tに\t3.0\tpart\nで\tで\t3.0\tpart\nは\tは\t3.0\tpart\nも\tも\t3.0\tpart\n\
             安宅\tあたか\t11.0\tname\n間\tあいだ\t8.0\tnoun\n甘\tあま\t9.0\tnoun\n\
             目\tめ\t7.0\tnoun\n",
        );
        for (typed, want) in [
            ("imeka", "imeか"),
            ("imette", "imeって"),
            ("rpaka", "rpaか"),
            ("rpatte", "rpaって"),
            ("rpamade", "rpaまで"),
            ("tomlda", "tomlだ"),
            ("ataka", "あたか"),
            ("atoka", "あとか"),
            ("openaida", "openaiだ"),
            ("openaika", "openaiか"),
            ("ollama", "ollama"),
            ("ollamade", "ollamaで"),
            ("ollamani", "ollamaに"),
            ("ollamaha", "ollamaは"),
            ("zigni", "zigに"),
            ("nimde", "nimで"),
            ("linodedeha", "linodeでは"),
        ] {
            let spans = m.segment_with(typed, None, true, Some(&lexicon));
            assert_eq!(render(typed, &spans, true), want, "{typed}");
        }
    }

    fn shown(model: &MixedModel, typed: &str, before: Option<&str>) -> String {
        render(typed, &model.segment(typed, before, true), true)
    }

    #[test]
    fn a_reading_starts_over_after_a_mark() {
        for c in ['？', '！', '「', '」', '…', '→', '★', '（', '😊'] {
            assert_eq!(context_class(c), '。', "{c}");
        }
        for (c, class) in [
            ('、', '、'),
            ('ー', 'ー'),
            ('カ', 'か'),
            ('東', '#'),
            ('７', '#'),
            ('?', '#'),
            ('a', '@'),
        ] {
            assert_eq!(context_class(c), class, "{c}");
        }
        let m = model();
        let cost = |typed: &str| m.segment_masked(typed, None, true, None).1;
        for word in ["google", "kyou"] {
            let alone = cost(&format!("3{word}")) - cost("3");
            for mark in ['(', '[', '{', '<'] {
                let after = cost(&format!("kore{mark}{word}")) - cost(&format!("kore{mark}"));
                assert!(
                    (after - alone).abs() < 1e-9,
                    "{mark}{word}: {after} {alone}"
                );
            }
        }
    }

    #[test]
    fn a_particle_goes_on_from_an_english_word_and_a_space_inside_japanese() {
        let m = model();
        for before in ["これは Google ", "これは Google Hello ", "それで。Google "] {
            for (typed, want) in [
                ("de", "で"),
                ("de.", "で。"),
                ("wo", "を"),
                ("no", "の"),
                ("made", "まで"),
                ("dekensakushita", "でけんさくした"),
                ("google", "google"),
                ("hello", "hello"),
                ("go", "go"),
            ] {
                assert_eq!(shown(&m, typed, Some(before)), want, "{before}|{typed}");
            }
        }
        for before in [
            "Google ",
            "これは。Google Hello ",
            "これは Google Hello GitHub Go ",
            "これは\nGoogle ",
        ] {
            assert_eq!(shown(&m, "made", Some(before)), "made", "{before}");
        }
    }

    #[test]
    fn english_words_among_romaji_stay_as_typed() {
        let m = model();
        assert_eq!(
            shown(&m, "kyouhagoogledekensakushita", None),
            "きょうはgoogleでけんさくした"
        );
        assert_eq!(shown(&m, "google", None), "google");
        assert_eq!(
            shown(&m, "https://example.com", None),
            "https://example.com"
        );
    }

    #[test]
    fn romaji_spelling_an_english_word_stays_japanese() {
        let m = model();
        assert_eq!(shown(&m, "ashitamadenikite", None), "あしたまでにきて");
    }

    #[test]
    fn an_unknown_word_typed_in_lowercase_costs_oov() {
        // a slip of the fingers among romaji is no word the model knows
        let mut m = model();
        m.params.leftover = 10.0;
        let typed = "kaigihasanjikarakwdsu";
        assert_eq!(shown(&m, typed, None), "かいぎはさんじからkwdsu");
        m.params.oov = 8.0;
        assert_eq!(shown(&m, typed, None), "かいぎはさんじからkwdす");
        // typed with Shift it is English still
        assert_eq!(
            shown(&m, "kaigihasanjikaraKwdsu", None),
            "かいぎはさんじからKwdsu"
        );
    }

    #[test]
    fn shift_marks_english() {
        let m = model();
        assert_eq!(shown(&m, "Tokyonisumu", None), "Tokyoにすむ");
        assert_eq!(shown(&m, "toukyounisumu", None), "とうきょうにすむ");
    }

    #[test]
    fn the_text_before_decides_a_word_of_both() {
        let m = model();
        assert_eq!(shown(&m, "go", Some("日本")), "ご");
        assert_eq!(shown(&m, "go", Some("Let's ")), "go");
    }

    #[test]
    fn a_sentence_after_another_starts_over() {
        let m = model();
        let cost = |s: &str| {
            let chars: Vec<char> = s.chars().collect();
            m.ja_costs(
                &mut RomajiCosts::new(&chars, true),
                0,
                true,
                ['^', '^'],
                false,
            )
            .last()
            .unwrap()
            .1
        };
        // The kana after 。 cost what they cost at a reading's start: the
        // model read one sentence per reading, and 。こ was a rare pair
        // (`desu.kore` read as `です。k` + おれ).
        let after = cost("desu.kore") - cost("desu.");
        assert!(
            (after - cost("kore")).abs() < 1e-9,
            "{after} vs {}",
            cost("kore")
        );
        assert_eq!(
            shown(&m, "korehapendesu.korehapendesu.", None),
            "これはぺんです。これはぺんです。"
        );
        assert_eq!(
            shown(&m, "googledekensakushita.korehapendesu", None),
            "googleでけんさくした。これはぺんです"
        );
    }

    #[test]
    fn kana_after_an_english_word_read_on_from_it() {
        let m = model();
        let cost = |s: &str, ctx: [char; 2]| {
            let chars: Vec<char> = s.chars().collect();
            m.ja_costs(&mut RomajiCosts::new(&chars, true), 0, true, ctx, false)
                .last()
                .unwrap()
                .1
        };
        // を after a Latin word is common, at a sentence start it is not
        assert!(cost("wo", ['@', '@']) < cost("wo", ['^', '^']));
    }

    #[test]
    fn decimals_and_pending_romaji() {
        let m = model();
        assert_eq!(shown(&m, "2.8baininaru", None), "2.8ばいになる");
        // a period after a digit stays one before the next digit is typed
        assert_eq!(shown(&m, "2.", None), "2.");
        assert_eq!(shown(&m, "desu.", None), "です。");
        let chars: Vec<char> = "kyouk".chars().collect();
        let spans = m.segment("kyouk", None, false);
        assert_eq!(
            render_parts(&chars, &spans, false, &HashMap::new()),
            ("きょう".to_string(), "k".to_string())
        );
    }

    /// Romaji is pending at the end of the input only: before an English
    /// word, a letter no kana took stays where it was typed and an n is ん.
    #[test]
    fn romaji_before_english_is_done() {
        let span = |lang, start, end| Span { lang, start, end };
        let parts = |typed: &str, spans: &[Span]| {
            let chars: Vec<char> = typed.chars().collect();
            render_parts(&chars, spans, false, &HashMap::new())
        };
        let shown = |text: &str, pending: &str| (text.to_string(), pending.to_string());
        assert_eq!(
            parts("gboard", &[span(Lang::Ja, 0, 1), span(Lang::En, 1, 6)]),
            shown("gboard", "")
        );
        assert_eq!(
            parts("honBook", &[span(Lang::Ja, 0, 3), span(Lang::En, 3, 7)]),
            shown("ほんBook", "")
        );
        // at the end it is still being typed
        assert_eq!(
            parts("Bookk", &[span(Lang::En, 0, 4), span(Lang::Ja, 4, 5)]),
            shown("Book", "k")
        );
    }

    /// Japanese text's ASCII punctuation as text writes it beside Latin:
    /// a hyphen after a digit or a letter, a run of periods, an initial's
    /// period; ー and 。 elsewhere.
    #[test]
    fn punctuation_beside_latin_stays_ascii() {
        let span = |lang, start, end| Span { lang, start, end };
        let shown = |typed: &str, spans: &[Span]| render(typed, spans, true);
        let ja = |typed: &str| shown(typed, &[span(Lang::Ja, 0, typed.chars().count())]);
        assert_eq!(ja("3-5-2no"), "3-5-2の");
        assert_eq!(ja("ra-men"), "らーめん");
        assert_eq!(ja("chotto..."), "ちょっと...");
        assert_eq!(ja("chotto."), "ちょっと。");
        // after a letter romaji left over (a slip): 。 and ー
        assert_eq!(ja("tsuyosih."), "つよしh。");
        assert_eq!(ja("as-bisu"), "あsーびす");
        // a laugh as typed, a double consonant as っ
        assert_eq!(ja("shinjimasennww"), "しんじませんww");
        assert_eq!(ja("kusawww,hai"), "くさwww、はい");
        assert_eq!(ja("wwwa"), "っっわ");
        assert_eq!(
            shown(
                "NEWS-hyakunen",
                &[span(Lang::En, 0, 4), span(Lang::Ja, 4, 13)]
            ),
            "NEWS-ひゃくねん"
        );
        assert_eq!(
            shown("J.seruko", &[span(Lang::En, 0, 1), span(Lang::Ja, 1, 8)]),
            "J.せるこ"
        );
        assert_eq!(
            shown(
                "Google.kyou",
                &[span(Lang::En, 0, 6), span(Lang::Ja, 6, 11)]
            ),
            "Google。きょう"
        );
    }

    #[test]
    fn a_particle_ends_an_unknown_english_word() {
        let m = model();
        assert_eq!(shown(&m, "Ollamade", None), "Ollamaで");
        assert_eq!(shown(&m, "Qwenwotsukau", None), "Qwenをつかう");
        // the first split: Ollama + のです, not Ollamano + です
        assert_eq!(shown(&m, "Ollamanodesu", None), "Ollamaのです");
        assert_eq!(shown(&m, "Wi-Fino", None), "Wi-Fiの");
        // a known word stays whole
        assert_eq!(shown(&m, "Made", None), "Made");
        // romaji still being typed after it: not yet
        let spans = m.segment("Ollamad", None, false);
        assert_eq!(render("Ollamad", &spans, false), "Ollamad");
        // up to a capital, where English starts again
        assert_eq!(
            shown(&m, "TealiumnoCDPwotsukau", None),
            "TealiumのCDPをつかう"
        );
        assert_eq!(shown(&m, "Juddraha", None), "Juddらは");
        let mut m = m;
        m.add_names("photo\t1\n");
        assert_eq!(shown(&m, "PhotoShop", None), "PhotoShop");
    }

    #[test]
    fn a_version_after_a_word_keeps_the_word_english() {
        let m =
            MixedModel::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed")).unwrap();
        assert_eq!(shown(&m, "Qwen2.5wotsukau", None), "Qwen2.5をつかう");
        assert_eq!(shown(&m, "Qwen 2.5wotsukau", None), "Qwen 2.5をつかう");
        assert_eq!(shown(&m, "Qwen 3wo", None), "Qwen 3を");
        assert_eq!(shown(&m, "Windows 11ni", None), "Windows 11に");
        assert_eq!(shown(&m, "Llama3.1wotsukau", None), "Llama3.1をつかう");
        assert_eq!(shown(&m, "2.5baino", None), "2.5ばいの");
    }

    #[test]
    fn a_mark_after_kana_leaves_them_kana() {
        let m =
            MixedModel::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed")).unwrap();
        for before in [None, Some(""), Some("それで"), Some("よし。")] {
            for (typed, want) in [
                ("de.", "で。"),
                ("ya.", "や。"),
                ("i.", "い。"),
                ("so.", "そ。"),
                ("e?", "え？"),
                ("e,", "え、"),
                ("be,", "べ、"),
                ("ne...", "ね..."),
            ] {
                assert_eq!(shown(&m, typed, before), want, "after {before:?}");
            }
        }
        assert_eq!(shown(&m, "so.", Some("I think ")), "so。");
        assert_eq!(shown(&m, "I think so, demo", None), "I think so、 demo");
        assert_eq!(shown(&m, "test.", None), "test。");
        for name in ["example.com", "main.rs", "node.js", "size.py", "game.json"] {
            assert_eq!(shown(&m, name, None), name);
        }
        assert_eq!(
            shown(&m, "dokonohosutonoE?????", None),
            "どこのほすとのE？？？？？"
        );
    }

    #[test]
    fn signs_and_marks_beside_digits_stay_as_typed() {
        let symbols: HashMap<char, String> = [('/', "・"), ('=', "＝"), ('(', "（"), (')', "）")]
            .map(|(c, s)| (c, s.to_string()))
            .into();
        let ja = |typed: &str| {
            let chars: Vec<char> = typed.chars().collect();
            let span = Span {
                lang: Lang::Ja,
                start: 0,
                end: chars.len(),
            };
            let (text, pending) = render_parts(&chars, &[span], true, &symbols);
            text + &pending
        };
        for (typed, want) in [
            ("-5do", "-5ど"),
            ("kionha-5do", "きおんは-5ど"),
            ("=-1", "＝-1"),
            ("(-5)", "（-5）"),
            ("sa-ba-2dai", "さーばー2だい"),
            ("nanba-1", "なんばー1"),
            ("ra-men", "らーめん"),
            ("-", "ー"),
            ("-ka", "ーか"),
            ("2024/", "2024/"),
            ("2024/10/", "2024/10/"),
            ("2024/10/1", "2024/10/1"),
            ("ringo/", "りんご・"),
            ("dai3/sihanki", "だい3・しはんき"),
            ("ringo/mikann", "りんご・みかん"),
            ("1,000en", "1,000えん"),
            ("3,sore", "3、それ"),
        ] {
            assert_eq!(ja(typed), want);
        }
    }

    #[test]
    fn a_word_after_an_opening_slash_reads_as_alone() {
        let m =
            MixedModel::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed")).unwrap();
        for word in ["loop", "help", "config", "review", "init", "model"] {
            assert_eq!(shown(&m, &format!("/{word}"), None), format!("／{word}"));
        }
        assert_eq!(shown(&m, "/ringo", None), "／りんご");
        assert_eq!(shown(&m, "/shiryouwotukuru", None), "／しりょうをつくる");
        assert_eq!(shown(&m, "/usr/bin", None), "/usr/bin");
    }

    #[test]
    fn a_slash_before_a_lowercase_english_word_is_a_commands() {
        let m =
            MixedModel::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed")).unwrap();
        let symbols: HashMap<char, String> = [('/', "・".to_string())].into();
        let read = |typed: &str, fin: bool| {
            let (chars, spans) = m.cased_with(typed, None, fin, Casing::default(), None);
            let (text, pending) = render_parts(&chars, &spans, fin, &symbols);
            text + &pending
        };
        for (typed, want) in [
            ("/loop", "/loop"),
            ("/loopwotukau", "/loopをつかう"),
            ("/add-dir", "/add-dir"),
            ("/APIno", "・APIの"),
            ("/ringo", "・りんご"),
            ("ringo/mikann", "りんご・みかん"),
            ("y/n", "y/n"),
            ("w/o", "w/o"),
            ("a/b", "a/b"),
            ("a/i", "あ・い"),
            ("a/na", "あ・な"),
        ] {
            assert_eq!(read(typed, true), want, "{typed}");
        }
        assert_eq!(read("n/a", false), "n/a");
        assert_eq!(read("a/n", false), "あ・n");
    }

    #[test]
    fn a_word_may_end_in_plus_or_sharp() {
        let m = model();
        assert_eq!(shown(&m, "NAD+nohokyuu", None), "NAD+のほきゅう");
        assert_eq!(shown(&m, "C++wotsukau", None), "C++をつかう");
        assert_eq!(shown(&m, "C#wotsukau", None), "C#をつかう");
    }

    /// What `typed` shows, cased (`MixedModel::cased`).
    fn cased(model: &MixedModel, typed: &str, before: Option<&str>) -> String {
        let (chars, spans) = model.cased(typed, before, true, Casing::default());
        let (text, pending) = render_parts(&chars, &spans, true, &HashMap::new());
        text + &pending
    }

    #[test]
    fn an_arrow_typed_with_z_is_japanese_but_pinyin_stays_english() {
        let m =
            MixedModel::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed")).unwrap();
        assert_eq!(shown(&m, "toukyouzloosaka", None), "とうきょう→おおさか");
        assert_eq!(shown(&m, "zl", None), "→");
        assert_eq!(shown(&m, "zhou", None), "zhou");
        assert_eq!(shown(&m, "zhaosan", None), "zhaoさん");
    }

    #[test]
    fn the_bundled_names_case_what_reads_as_english_and_a_file_comes_first() {
        let mut m =
            MixedModel::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed")).unwrap();
        m.add_names("Github\t1\r\nLinux\t1\tcommon\r\n");
        m.add_bundled_names();
        assert_eq!(cased(&m, "linuxdeugoku", None), "linuxでうごく");
        assert_eq!(cased(&m, "rust/gonohikaku", None), "Rust/Goのひかく");
        assert_eq!(cased(&m, "chatgptnikiku", None), "ChatGPTにきく");
        assert_eq!(cased(&m, "youtubedemiru", None), "YouTubeでみる");
        assert_eq!(cased(&m, "node.jsdeugokasu", None), "Node.jsでうごかす");
        assert_eq!(cased(&m, "githubnipush", None), "Githubにpush");
        assert_eq!(cased(&m, "sushitabetai", None), "すしたべたい");
        assert_eq!(cased(&m, "a4nokami", None), "A4のかみ");
        assert_eq!(cased(&m, "b5no", None), "B5の");
        assert_eq!(cased(&m, "shellnoscript", None), "shellのscript");
    }

    #[test]
    fn names_listed_with_slashes_take_their_case_together() {
        let mut m = model();
        m.add_names("Rust\t0.9\nGo\t0.5\tcommon\nJava\t1\nC++\t0.8\tcommon\nAnd\t0.2\tcommon\n");
        assert_eq!(cased(&m, "rust/go", None), "Rust/Go");
        assert_eq!(cased(&m, "rust/gonohikaku", None), "Rust/Goのひかく");
        assert_eq!(cased(&m, "java/c++", None), "Java/C++");
        assert_eq!(cased(&m, "go/and", None), "go/and");
        assert_eq!(cased(&m, "rust/foo", None), "rust/foo");
        assert_eq!(cased(&m, "/rust/go", None), "/rust/go");
    }

    #[test]
    fn a_name_typed_in_lowercase_takes_its_case() {
        let mut m = model();
        m.add_names(
            "# names\nGitHub\t1\nGithub\t0.1\nHello\t0.4\nhello\t0.6\nkubectl\t0.2\n\
             Node.js\t0.5\nVisual Studio\t1\nSushi\t1\n",
        );
        assert_eq!(cased(&m, "githubwotsukau", None), "GitHubをつかう");
        // typed with Shift: as typed
        assert_eq!(cased(&m, "Githubwotsukau", None), "Githubをつかう");
        // an ordinary word better known than the name
        assert_eq!(m.name_case("hello", NameCase::Proper), None);
        assert_eq!(m.name_case("github", NameCase::Proper), Some("GitHub"));
        // romaji all through: Japanese
        assert!(!m.knows("sushi"));
        // a name is an English word
        assert_eq!(cased(&m, "kubectlwotsukau", None), "kubectlをつかう");
        assert_eq!(cased(&m, "node.jsnosettei", None), "Node.jsのせってい");
        // the case is shown, the input is as typed
        assert_eq!(m.cased("github", None, true, Casing::default()).0.len(), 6);
        assert!(m.knows("NODE.JS") && !m.knows("visual"));
    }

    #[test]
    fn the_name_case_level_picks_the_names() {
        let mut m = model();
        m.add_names("GitHub\t1\nGOOGLE\t0.5\tcommon\n");
        // a common name stays as typed at every level; acronyms by rule
        let at = |names: NameCase| {
            let casing = Casing {
                names,
                ..Casing::default()
            };
            let (chars, spans) = m.cased("githubtogooglewotsukau", None, true, casing);
            let (text, pending) = render_parts(&chars, &spans, true, &HashMap::new());
            text + &pending
        };
        assert_eq!(at(NameCase::Acronyms), "GitHubとgoogleをつかう");
        assert_eq!(at(NameCase::Proper), "GitHubとgoogleをつかう");
        assert_eq!(at(NameCase::Off), "githubとgoogleをつかう");
        // a name is an English word whatever the level
        assert!(m.knows("github"));
    }

    #[test]
    fn acronyms_by_their_spelling() {
        let a = |w: &str, s: bool| acronym(&w.chars().collect::<Vec<_>>(), s);
        for w in [
            "pc", "sns", "css", "pdf", "kpi", "usb", "etf", "atm", "faq", "gpt-4", "mp3",
        ] {
            assert!(a(w, false) && a(w, true), "{w}");
        }
        for w in ["ok", "api", "id", "it", "url"] {
            assert!(a(w, false) && !a(w, true), "{w}");
        }
        for w in [
            "word", "apple", "hmm", "test", "branch", "strength", "win11", "x", "google", "km",
            "kwh", "ctags",
        ] {
            assert!(!a(w, false), "{w}");
        }
        assert!(a("https", false));
        let mut m = model();
        assert_eq!(cased(&m, "pcwokatta", None), "PCをかった");
        // a name in lowercase stays
        m.add_names("npm\t1\n");
        assert_eq!(cased(&m, "npmwotsukau", None), "npmをつかう");
        let proper = Casing {
            names: NameCase::Proper,
            ..Casing::default()
        };
        let (chars, spans) = m.cased("pcwokatta", None, true, proper);
        assert_eq!(
            render_parts(&chars, &spans, true, &HashMap::new()).0,
            "pcをかった"
        );
    }

    #[test]
    fn an_english_sentence_starts_with_a_capital() {
        let mut m = model();
        m.add_names("World\t1\nnice\t1\nGitHub\t1\n");
        // a name with a capital inside only (`World` is a word here)
        assert_eq!(cased(&m, "hello world", None), "Hello world");
        assert_eq!(cased(&m, "hello github", None), "Hello GitHub");
        assert_eq!(cased(&m, "worldwotsukau", None), "Worldをつかう");
        // off: as typed, punctuation as Japanese
        let off = Casing {
            sentences: false,
            ..Casing::default()
        };
        let (chars, spans) = m.cased("hello nice.", None, true, off);
        assert_eq!(
            render_parts(&chars, &spans, true, &HashMap::new()).0,
            "hello nice。"
        );
        assert_eq!(
            cased(&m, "hello world. nice world", None),
            "Hello world. Nice world"
        );
        assert_eq!(cased(&m, "hello, world!", None), "Hello, world!");
        assert_eq!(cased(&m, "hello world", Some("Fine. ")), "Hello world");
        assert_eq!(cased(&m, "hello.world", None), "hello.world");
        // one word is no sentence, nor English inside Japanese
        assert_eq!(cased(&m, "hello", None), "hello");
        // but its punctuation is English, in a sentence with no Japanese
        assert_eq!(cased(&m, "hello.", None), "hello.");
        assert_eq!(cased(&m, "hello.", Some("ありがとう。")), "hello。");
        assert_eq!(cased(&m, "hello nice", Some("きょうは")), "hello nice");
        assert_eq!(cased(&m, "hello nicewotsukau", None), "hello niceをつかう");
        // a sentence and then Japanese
        assert_eq!(
            cased(&m, "hello world. kyouhaiitenkidesune", None),
            "Hello world. きょうはいいてんきですね"
        );
    }

    #[test]
    fn a_lone_i_before_english_is_i() {
        let m = model();
        assert_eq!(cased(&m, "i hello google", None), "I hello google");
        assert_eq!(cased(&m, "hello i google", None), "Hello I google");
        // before Japanese, or nothing, it is い
        assert_eq!(cased(&m, "i", None), "い");
        assert_eq!(cased(&m, "i kyouha", None), "い きょうは");
        assert!(ends_in_lone_i("i") && ends_in_lone_i("hello i"));
        assert!(!ends_in_lone_i("kai") && !ends_in_lone_i("i ") && !ends_in_lone_i("I"));
    }

    #[test]
    fn the_shipped_model_reads_english_after_i() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        assert_eq!(cased(&m, "i think so", None), "I think so");
        assert_eq!(cased(&m, "i love you", None), "I love you");
        // romaji before a space is done: no kana is coming for its k
        assert_eq!(cased(&m, "they think so", None), "They think so");
        assert_eq!(
            cased(&m, "kyouhaiitenkidesune", None),
            "きょうはいいてんきですね"
        );
    }

    /// Typing done, a word typed with Shift that typing read whole while it
    /// might still grow, then split before its particle, stands (Nandina +
    /// は; read again as a finished word it cost more than Nand + いなは).
    /// The rest is read again: romaji still being typed (`ok`), a lowercase
    /// word split so (`unde` after English: うんで), a name whose prefix
    /// typing does not know.
    #[test]
    fn the_shipped_model_reads_done_what_it_showed() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let mut m = MixedModel::load(&dir).unwrap();
        m.add_names("Sardegna\t1\n");
        let typing = |m: &MixedModel, typed: &str, before: Option<&str>| {
            let (chars, spans) = m.cased(typed, before, false, Casing::default());
            let (text, pending) = render_parts(&chars, &spans, false, &HashMap::new());
            text + &pending
        };
        for (typed, shown) in [("Nandinaha", "Nandinaは"), ("Nandinatoha", "Nandinaとは")] {
            assert_eq!(typing(&m, typed, None), shown);
            assert_eq!(cased(&m, typed, None), shown);
        }
        for (typed, before, shown, done) in [
            ("ok", None, "おk", "OK"),
            ("unde", Some("luck "), "unで", "うんで"),
            ("sardegna", None, "sarでgな", "Sardegna"),
        ] {
            assert_eq!(typing(&m, typed, before), shown);
            assert_eq!(cased(&m, typed, before), done);
        }
    }

    #[test]
    fn the_shipped_model_leaves_a_word_shown_whole_in_one_piece_when_done() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for (typed, before, shown, done) in [
            ("konohex", None, "このhex", "このhex"),
            ("konoutil", None, "このutil", "このutil"),
            ("konosel", None, "このsel", "このsel"),
            ("ski", None, "ski", "ski"),
            ("eee", None, "eee", "えええ"),
            ("uni", None, "uni", "うに"),
            ("tashitexena", None, "たしてxena", "たしてぇな"),
            ("konodesu", None, "このです", "このです"),
            ("konohex ", None, "このhex ", "このhex "),
            ("このhex ", None, "このhex ", "このhex "),
            ("ski toka", None, "ski とか", "ski とか"),
        ] {
            let (chars, spans) = m.cased(typed, before, false, Casing::default());
            let (text, pending) = render_parts(&chars, &spans, false, &HashMap::new());
            assert_eq!(text + &pending, shown, "{typed}");
            assert_eq!(cased(&m, typed, before), done, "{typed}");
        }
    }

    #[test]
    fn the_shipped_model_reads_a_drawn_out_ne_while_it_is_typed() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        let typing = |typed: &str| {
            let (chars, spans) = m.cased(typed, None, false, Casing::default());
            let (text, pending) = render_parts(&chars, &spans, false, &HashMap::new());
            text + &pending
        };
        for (typed, shown) in [
            ("dekitenex", "できてねx"),
            ("dekitenexe", "できてねぇ"),
            ("mounext", "もうnext"),
            ("nex", "nex"),
            ("next", "next"),
        ] {
            assert_eq!(typing(typed), shown);
        }
    }

    #[test]
    fn the_spelling_of_one_kana_typed_alone_is_not_a_letter_and_a_kana() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for (typed, read) in [
            ("du", "づ"),
            ("di", "ぢ"),
            ("pya", "ぴゃ"),
            ("fyo", "ふょ"),
            ("fya", "ふゃ"),
            ("nyi", "にぃ"),
            ("gyi", "ぎぃ"),
            ("dwo", "dを"),
            ("the", "the"),
            ("two", "two"),
            ("disk", "disk"),
            ("Di", "Di"),
        ] {
            assert_eq!(cased(&m, typed, None).to_lowercase(), read.to_lowercase());
        }
    }

    #[test]
    fn a_short_word_shown_in_letters_is_not_committed_as_kana_with_a_letter_left_over() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        let shown = |typed: &str, fin: bool| {
            let (chars, spans) = m.cased_with(typed, None, fin, Casing::default(), None);
            let (text, pending) = render_parts(&chars, &spans, fin, &HashMap::new());
            (text + &pending).to_ascii_lowercase()
        };
        for word in ["venv", "kegg", "runx", "tba", "vre"] {
            assert_eq!(shown(word, false), word);
            assert_eq!(shown(word, true), word);
            assert_eq!(shown(&format!("({word}"), true), format!("（{word}"));
        }
        for (typed, read) in [
            ("kyou", "きょう"),
            ("tabeta", "たべた"),
            ("komattx", "こまっtx"),
            ("bagna", "ばgな"),
        ] {
            assert_eq!(shown(typed, true), read);
        }
    }

    #[test]
    fn an_unknown_name_typed_with_shift_ends_before_the_ending_after_it() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for (typed, read) in [
            ("Kaironara", "Kairoなら"),
            ("Kairodatta", "Kairoだった"),
            ("Ollamade", "Ollamaで"),
            ("sorehaKaironara", "それはKairoなら"),
            ("Hondayo", "Hondaよ"),
            ("Geminiha", "Geminiは"),
            ("Geminitekiniha", "Geminiてきには"),
            ("Kairo", "Kairo"),
            ("Canada", "Canada"),
        ] {
            assert_eq!(cased(&m, typed, None), read, "{typed}");
        }
        let spans = m.segment_with("Kaironara", None, false, None);
        assert_eq!(render("Kaironara", &spans, false), "Kairoなら");
    }

    #[test]
    fn an_english_word_after_a_sign_is_read_as_at_the_start_of_a_line() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for word in ["include", "abstract", "online", "image"] {
            let alone = cased(&m, word, None);
            assert_eq!(alone, word);
            for sign in ["#", "\"", "(", "[", "<", "=", "+", "&", ":", ";", "!", "%"] {
                let shown = cased(&m, &format!("kekka{sign}{word}"), None);
                assert!(shown.ends_with(word), "{shown}");
            }
        }
        for (typed, read) in [
            ("dnd!hand", "DND!hand"),
            ("opera/print", "opera/print"),
            ("kin'youbi", "きんようび"),
            ("sou,abstractwoyomu", "そう、abstractをよむ"),
        ] {
            assert_eq!(cased(&m, typed, None), read, "{typed}");
        }
        for word in ["sakana", "hatake", "onegai", "daijoubu"] {
            let alone = cased(&m, word, None);
            for sign in ["#", "\"", "=", "/", ":", "~"] {
                let shown = cased(&m, &format!("kekka{sign}{word}"), None);
                assert!(shown.ends_with(&alone), "{shown}");
            }
        }
        assert_eq!(cased(&m, "/sakamoto", None), "／sakamoto");
    }

    #[test]
    fn an_english_word_after_japanese_text_is_read_as_at_the_start_of_a_line() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for (typed, want) in [
            ("onlineni", "onlineに"),
            ("npono", "npoの"),
            ("gaussianwo", "gaussianを"),
            ("logoha", "logoは"),
            ("korewo", "これを"),
            ("ssu", "っす"),
            ("ttekotoha", "ってことは"),
        ] {
            for before in [None, Some("文句"), Some("これは"), Some("の")] {
                if before.is_none() && goes_on_from_a_word(&typed.chars().collect::<Vec<_>>()) {
                    continue;
                }
                let spans = m.segment_with(typed, before, true, None);
                assert_eq!(render(typed, &spans, true), want, "{before:?} {typed}");
            }
        }
    }

    #[test]
    fn an_english_word_between_whole_words_is_not_cut_by_a_letter_left() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        let lexicon = Lexicon::from_table(
            "多分\tたぶん\t6.0\tadv\nやっぱり\tやっぱり\t6.0\tadv\nだ\tだ\t3.0\taux\n\
             の\tの\t2.0\tpart\nに\tに\t2.0\tpart\nで\tで\t2.0\tpart\n",
        );
        for (typed, want) in [
            ("tabunjesusdesu", "たぶんjesusです"),
            ("yapparicakenisuru", "やっぱりcakeにする"),
            ("korewopocdekaku", "これをpocでかく"),
            ("tabunlogsita", "たぶんlogした"),
            ("imanorisknosettei", "いまのriskのせってい"),
            ("watasiha", "わたしは"),
            ("bunsyoutmo", "ぶんしょうtも"),
        ] {
            let spans = m.segment_with(typed, None, true, Some(&lexicon));
            assert_eq!(render(typed, &spans, true), want, "{typed}");
        }
    }

    #[test]
    fn an_english_word_kana_can_spell_stands_after_a_whole_word() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        let lexicon = Lexicon::from_table(
            "多分\tたぶん\t11.3\tadv\n最近\tさいきん\t8.7\tnoun\nだ\tだ\t3.0\taux\n\
             の\tの\t2.0\tpart\nに\tに\t2.0\tpart\nを\tを\t2.0\tpart\nは\tは\t2.0\tpart\n\
             これ\tこれ\t6.1\tpron\n後\tあと\t8.4\tnoun\nと\tと\t2.0\tpart\nなんか\tなんか\t9.0\tadv\n\
             から\tから\t3.0\tpart\n今\tいま\t7.7\tnoun\n時\tし\t9.0\tnoun\nドウ\tどう\t7.0\tadv\n",
        );
        for (typed, want) in [
            ("tabunsafariwo", "たぶんsafariを"),
            ("saikinnorangeni", "さいきんorangeに"),
            ("karakoreatonannka", "からこれあとなんか"),
            ("tabunncmoshadou", "たぶんcmosはどう"),
        ] {
            let spans = m.segment_with(typed, None, true, Some(&lexicon));
            assert_eq!(render(typed, &spans, true), want, "{typed}");
        }
    }

    #[test]
    fn japanese_goes_on_after_an_english_word_and_a_space() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for before in ["Claude ", "今日は Claude "] {
            for (typed, want) in [
                ("tte", "って"),
                ("suru", "する"),
                ("nara", "なら"),
                ("wotukau", "をつかう"),
                ("code", "code"),
                ("studio", "studio"),
                ("this", "this"),
                ("you", "you"),
            ] {
                let spans = m.segment_with(typed, Some(before), true, None);
                assert_eq!(render(typed, &spans, true), want, "{before}{typed}");
            }
        }
    }

    #[test]
    fn the_shipped_model_reads_x_and_a_vowel_as_a_small_kana() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for (typed, read) in [
            ("xa", "ぁ"),
            ("xi", "ぃ"),
            ("xo", "ぉ"),
            ("xu", "ぅ"),
            ("maaxa", "まあぁ"),
            ("xiaomi", "xiaomi"),
            ("xenon", "xenon"),
            ("Xi", "Xi"),
            ("la", "la"),
        ] {
            assert_eq!(cased(&m, typed, None).to_lowercase(), read.to_lowercase());
        }
    }

    #[test]
    fn the_shipped_model_reads_a_particle_after_a_word_that_ends_in_a_capital() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for (typed, read) in [
            ("IoTno", "IoTの"),
            ("PoCwo", "PoCを"),
            ("PhDga", "PhDが"),
            ("SaaSka", "SaaSか"),
            ("400MeVkara", "400MeVから"),
            ("ViTtte", "ViTって"),
            ("BtoBde", "BtoBで"),
            ("GoProde", "GoProで"),
            ("GoTo", "GoTo"),
            ("ToDowo", "ToDoを"),
            ("RoPEno", "RoPEの"),
        ] {
            assert_eq!(cased(&m, typed, None), read, "{typed}");
        }
    }

    #[test]
    fn the_shipped_model_reads_a_particle_after_a_key_or_a_letter_joined_by_a_sign() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for (typed, read) in [
            ("Win+Vde", "Win+Vで"),
            ("Alt+Aha", "Alt+Aは"),
            ("Ctrl+Shift+Two", "Ctrl+Shift+Tを"),
            ("Shift+Enterde", "Shift+Enterで"),
            ("I/Oga", "I/Oが"),
            ("A/Bto", "A/Bと"),
            ("Y/Nno", "Y/Nの"),
            ("TCP/IPno", "TCP/IPの"),
            ("C++de", "C++で"),
            ("C++no", "C++の"),
            ("Notepad++ha", "Notepad++は"),
            ("VTuberno", "VTuberの"),
        ] {
            assert_eq!(cased(&m, typed, None), read, "{typed}");
        }
    }

    #[test]
    fn the_shipped_model_reads_a_japanese_word_after_a_capital() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        let lexicon = Lexicon::from_table(
            "言語\tげんご\t9.9\tnoun\n地\tち\t9.6\tnoun\nライン\tらいん\t10.1\tnoun\n\
             枚\tまい\t9.7\tother\nさん\tさん\t7.1\tother\n型\tがた\t8.4\tnoun\n\
             は\tは\t2.0\tpart\nの\tの\t2.0\tpart\nを\tを\t2.0\tpart\n\
             で\tで\t2.0\tpart\n",
        );
        for (typed, read) in [
            ("Rgengode", "Rげんごで"),
            ("Pchi", "Pち"),
            ("Vrainwo", "Vらいんを"),
            ("Nmai", "Nまい"),
            ("Asanha", "Aさんは"),
            ("Ogatano", "Oがたの"),
            ("Kritade", "Kritaで"),
            ("Nvidiano", "Nvidiaの"),
            ("Can", "Can"),
            ("Mbappe", "Mbappe"),
        ] {
            let (chars, spans) = m.cased_with(typed, None, true, Casing::default(), Some(&lexicon));
            let (text, pending) = render_parts(&chars, &spans, true, &HashMap::new());
            assert_eq!(text + &pending, read, "{typed}");
        }
    }

    #[test]
    fn the_shipped_model_gives_the_kana_before_capitals_to_japanese() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        let lexicon = Lexicon::from_table(
            "いい\tいい\t7.3\tadj\n古い\tふるい\t10.2\tadj\n降る\tふる\t12.1\tverb\n\
             この\tこの\t6.0\tother\nい\tい\t5.4\tpart\n名前\tなまえ\t9.3\tnoun\n\
             生\tなま\t12.5\tnoun\nした\tした\t8.4\tverb\n下い\tしたい\t9.3\tadj\n\
             使いた\tつかいた\t13.2\tverb\n使いたい\tつかいたい\t12.4\tverb\n\
             声\tこえ\t9.0\tnoun\nの\tの\t2.0\tpart\n",
        );
        for (typed, read) in [
            ("iiPC", "いいPC"),
            ("iiGPUno", "いいGPUの"),
            ("iiOS", "いいOS"),
            ("iiiPhone", "いいiPhone"),
            ("iiLinux", "いいLinux"),
            ("furuiOS", "ふるいOS"),
            ("namaeDM", "なまえDM"),
            ("koeAPI", "こえAPI"),
            ("tsukaitaiOS", "つかいたいOS"),
            ("shitaiOS", "したiOS"),
            ("konoiOS", "このiOS"),
            ("konoiPhone", "このiPhone"),
            ("furuiiPhone", "ふるいiPhone"),
            ("iPhoneno", "iPhoneの"),
            ("eSIM", "eSIM"),
            ("miniPC", "miniPC"),
        ] {
            let (chars, spans) = m.cased_with(typed, None, true, Casing::default(), Some(&lexicon));
            let (text, pending) = render_parts(&chars, &spans, true, &HashMap::new());
            assert_eq!(text + &pending, read, "{typed}");
        }
    }

    /// A letter the Japanese reading leaves, with the letters around it a
    /// Latin word the model knows, is that word (ぶg was `bug`); a slip that
    /// makes no word it knows well stays a slip; and romaji, then capitals,
    /// is Japanese, then an acronym (gaDJ).
    #[test]
    fn the_shipped_model_reads_a_left_letter_as_its_word() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        assert_eq!(cased(&m, "sorehabugdesu", None), "それはbugです");
        assert_eq!(cased(&m, "kpinomokuhyou", None), "KPIのもくひょう");
        assert_eq!(cased(&m, "furqnoekusupuresu", None), "ふrqのえくすぷれす");
        assert_eq!(cased(&m, "gaDJnanode", None), "がDJなので");
        assert_eq!(cased(&m, "sateLECtakken", None), "さてLECたっけん");
        // off: the slip's letter as typed
        let mut off = MixedModel::load(&dir).unwrap();
        off.params.letter_word = 0.0;
        assert_eq!(cased(&off, "sorehabugdesu", None), "それはぶgです");
        // a laugh after Japanese is no word's last letter (ね + w, not new)
        assert_eq!(
            cased(&m, "hanasenaindesukedonew", None),
            "はなせないんですけどねw"
        );
    }

    #[test]
    fn a_count_in_a_short_unit_is_offered_and_a_unit_after_japanese_converts() {
        let offered = |typed: &str| count_in_a_short_unit(typed);
        assert_eq!(offered("5a").as_deref(), Some("5A"));
        assert_eq!(offered("1.5w").as_deref(), Some("1.5W"));
        assert_eq!(offered("20c").as_deref(), Some("20℃"));
        assert_eq!(offered("100ma").as_deref(), Some("100mA"));
        assert_eq!(offered("a"), None);
        assert_eq!(offered("5ai"), None);
        assert_eq!(offered("v5a"), None);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for (typed, want) in [
            ("memoriha16gb", true),
            ("sensaha3.3v", true),
            ("nagasaha30cm", true),
            ("16gb", false),
            ("use 16gb", false),
            ("korehagoogle", false),
        ] {
            let (chars, spans) = m.cased_with(typed, None, true, Casing::default(), None);
            let ends = ends_in_a_unit_after_japanese(&chars, &spans);
            assert_eq!(ends, want, "{typed}");
        }
    }

    /// The shipped model's weights of 2026-11-24: a two-letter word a slip
    /// would leave a letter of, a number's unit, romaji and an initial run
    /// together, a laugh, a word written `iOS`; and `max` read as English
    /// while it is typed, as Enter reads it.
    #[test]
    fn the_shipped_model_reads_units_short_words_initials_and_laughs() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        for (typed, want) in [
            ("ryouupmoshi", "りょうupもし"),
            ("itametejunbiokdesu", "いためてじゅんびOKです"),
            ("10cmijou", "10cmいじょう"),
            ("53kgattatte", "53kgあったって"),
            ("1starubamu", "1stあるばむ"),
            ("kunoTsama", "くのTさま"),
            ("mangaMee", "まんがMee"),
            ("karintoG11", "かりんとG11"),
            ("appude-tohaiOSbann", "あっぷでーとはiOSばん"),
            ("tanaawww", "たなあwww"),
            // an initial and romaji, not a unit (`ms`)
            ("11Mshiha", "11Mしは"),
            ("10uF", "10uF"),
            ("3.3uFno", "3.3uFの"),
            ("100uAika", "100uAいか"),
            ("4.7kohm", "4.7kohm"),
            ("22ohmde", "22ohmで"),
            ("10umare", "10うまれ"),
            ("3ugokasu", "3うごかす"),
            ("2ushiro", "2うしろ"),
            ("5kotae", "5こたえ"),
            ("10kwo", "10kを"),
            ("4.7kwotukau", "4.7kをつかう"),
            ("5kwijou", "5kWいじょう"),
            ("5kwwotukau", "5kWをつかう"),
            ("5vno12v", "5Vの12V"),
            ("sensaha3.3v", "せんさは3.3V"),
            ("5vododeru", "5ゔぉどでる"),
            ("memoriha16gb", "めもりは16GB"),
            ("50hzde", "50Hzで"),
            ("10uf", "10uF"),
            ("3mm", "3mm"),
            ("ver3v", "ver3v"),
            ("wifi5ghz", "wifi5ghz"),
            ("5Vkara3.3V", "5Vから3.3V"),
            ("5Vno12V", "5Vの12V"),
            ("12Vto5V", "12Vと5V"),
            ("12V5Ade", "12V5Aで"),
            ("12Vijou", "12Vいじょう"),
            ("100gijou", "100gいじょう"),
            ("50minai", "50mいない"),
            ("3mikano", "3mいかの"),
            ("3mikann", "3みかん"),
            ("3gikai", "3ぎかい"),
            ("100gatari298enn", "100gあたり298えん"),
            ("100mga", "100mが"),
            ("5mgaru", "5mgある"),
            ("5mgika", "5mgいか"),
            ("100mmade", "100mまで"),
            ("100msaki", "100mさき"),
            ("5mmoki", "5mmおき"),
            ("5gmoireru", "5gもいれる"),
            ("5kika", "5きか"),
            ("ekikara100mijou200minai", "えきから100mいじょう200mいない"),
            ("60Wsoutou", "60Wそうとう"),
            ("2Ahno", "2Ahの"),
            ("4Kno8K", "4Kの8K"),
            ("2Dto3D", "2Dと3D"),
            ("5Gtuushin", "5Gつうしん"),
            ("10VAno", "10VAの"),
            ("74HC595de", "74HC595で"),
            ("78M05no", "78M05の"),
            ("2LDKno", "2LDKの"),
            ("2Windows", "2Windows"),
        ] {
            assert_eq!(cased(&m, typed, None), want, "{typed}");
        }
        // a lone w after one kana stays a word's (`how`)
        assert_eq!(cased(&m, "how are you", None), "How are you");
        // `max` being typed: English already, as Enter reads it
        let (spans, _) = m.segment_masked("zokudomax", None, false, None);
        assert_eq!(
            spans.last().map(|s| (s.lang, s.start, s.end)),
            Some((Lang::En, 6, 9)),
            "{spans:?}"
        );
    }

    #[test]
    fn a_capital_typed_after_romaji_is_a_letter_of_its_own() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let mut m = MixedModel::load(&dir).unwrap();
        m.add_bundled_names();
        for (typed, want) in [
            ("annA", "あんA"),
            ("kannA", "かんA"),
            ("sennA", "せんA"),
            ("annB", "あんB"),
            ("annAdeikou.", "あんAでいこう。"),
            ("iPhonewokatta", "iPhoneをかった"),
            ("macOSnoupdate", "macOSのupdate"),
            ("appude-tohaiOSbann", "あっぷでーとはiOSばん"),
        ] {
            assert_eq!(cased(&m, typed, None), want, "{typed}");
        }
        for (typed, want) in [
            ("annA", "あんA"),
            ("kannA", "かんA"),
            ("iPh", "iPh"),
            ("macO", "macO"),
        ] {
            let spans = m.segment(typed, None, false);
            assert_eq!(render(typed, &spans, false), want, "{typed} {spans:?}");
        }
    }

    /// A word romaji reads wholly as kana is English where the lexicon
    /// finds its kana dear as Japanese (一 + 据え for いっすえ: "issue立てと
    /// いて" was 一据え立てといて), not where they are a word (まで).
    #[test]
    fn the_lexicon_reads_a_word_spelled_in_kana_as_english_where_no_word_is() {
        let table = "立て\tたて\t5.0\tverb\nと\tと\t3.0\tpart\nいて\tいて\t5.0\tverb\n\
                     ここ\tここ\t4.0\tnoun\nまで\tまで\t3.0\tpart\n来た\tきた\t4.0\tverb\n\
                     一\tいっ\t9.0\tnoun\n据え\tすえ\t11.0\tverb\n";
        let path = std::env::temp_dir().join(format!(
            "setsuna-mixed-kana-words-{}.lexicon",
            std::process::id()
        ));
        std::fs::write(&path, Lexicon::build(table, None).unwrap()).unwrap();
        let lexicon = Lexicon::open(&path).unwrap();
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        let with = |typed: &str| {
            let (chars, spans) = m.cased_with(typed, None, true, Casing::default(), Some(&lexicon));
            let (text, pending) = render_parts(&chars, &spans, true, &HashMap::new());
            text + &pending
        };
        assert_eq!(cased(&m, "issuetatetoite", None), "いっすえたてといて");
        assert_eq!(with("issuetatetoite"), "issueたてといて");
        assert_eq!(with("kokomadekita"), "ここまできた");
        drop(lexicon);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_verb_the_lexicon_has_no_entry_for_is_japanese_before_a_sign() {
        let table = "空い\tすい\t8.0\tverb\nて\tて\t3.0\tpart\n\
                     道\tみち\t6.0\tnoun\nが\tが\t2.0\tpart\n\
                     投げ\tなげ\t12.0\tverb\nま\tま\t12.0\tpart\n";
        let path = std::env::temp_dir().join(format!(
            "setsuna-mixed-verb-before-a-sign-{}.lexicon",
            std::process::id()
        ));
        std::fs::write(&path, Lexicon::build(table, None).unwrap()).unwrap();
        let lexicon = Lexicon::open(&path).unwrap();
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        let with = |typed: &str| {
            let (chars, spans) = m.cased_with(typed, None, true, Casing::default(), Some(&lexicon));
            let (text, pending) = render_parts(&chars, &spans, true, &HashMap::new());
            text + &pending
        };
        assert_eq!(with("michigasuite,"), "みちがすいて、");
        assert_eq!(with("michigamanage,"), "みちがmanage、");
        drop(lexicon);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn punctuation_after_english_is_the_sentences() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        // a 。 after it once made this all Japanese (this is あ ぺん。)
        assert_eq!(cased(&m, "this is a pen.", None), "This is a pen.");
        assert_eq!(cased(&m, "it works!", None), "It works!");
        assert_eq!(
            cased(&m, "I think so, demo ikanai.", None),
            "I think so, でも いかない。"
        );
        assert_eq!(cased(&m, "korehagoogle.", None), "これはgoogle。");
        // after the text before the caret
        assert_eq!(cased(&m, ".", Some("This is a pen")), ".");
        assert_eq!(cased(&m, ", and", Some("This is a pen")), ", and");
        assert_eq!(cased(&m, ".", Some("これはGoogle")), "。");
    }

    #[test]
    fn a_sentence_wins_over_a_rare_word_it_overlaps() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let mut m = MixedModel::load(&dir).unwrap();
        m.add_names(
            "DLsite	0.3
",
        );
        // dl + して over the name, but the name before a particle
        assert_eq!(cased(&m, "dlsite", None), "dlして");
        assert_eq!(cased(&m, "dlsitemita", None), "dlしてみた");
        assert_eq!(cased(&m, "dlsitede", None), "DLsiteで");
        // a common word stays, and so does the name typed as it is written
        // (as the composition is read again on Space)
        assert_eq!(cased(&m, "website", None), "website");
        assert_eq!(cased(&m, "DLsite", None), "DLsite");
        assert_eq!(cased(&m, "DLsiteで", None), "DLsiteで");
    }

    #[test]
    fn english_after_reads_the_sentence_before() {
        assert!(english_after("This is a pen"));
        assert!(english_after("OK"));
        assert!(english_after("Fine. OK"));
        assert!(english_after("ありがとう。Thank you"));
        // Japanese in the sentence, or one word after a Japanese one
        assert!(!english_after("これはGoogle"));
        assert!(!english_after("ありがとう。OK"));
        for name in ["Claude Code", "GitHub Actions", "iPhone Pro", "OK Google"] {
            assert!(!english_after(&format!("使うのはこれ。{name}")), "{name}");
            assert!(!english_after(&format!("- 使う\n- {name}")), "{name}");
            assert!(english_after(&format!("I use this. {name}")), "{name}");
            assert!(english_after(name), "{name}");
        }
        assert!(english_after("使うのはこれ。Claude Code is good"));
        // not right after a word
        assert!(!english_after("Hello "));
        assert!(!english_after("100"));
        assert!(!english_after(""));
    }

    #[test]
    fn what_follows_an_address_is_japanese() {
        for (typed, end) in [
            ("test@gmail.comniokutte", 14),
            ("info@example.co.jpmaderenraku", 18),
            ("https://google.comwomite", 18),
            ("https://a.jp/x.pdfdesu", 18),
            ("~/memo.txtnikaku", 10),
            ("user@example.com", 16),
            ("user@example.commerce", 21),
            ("user@example.comn", 17),
            ("https://example.comno/de", 24),
        ] {
            let chars: Vec<char> = typed.chars().collect();
            let spans = protect(
                &chars,
                vec![Span {
                    lang: Lang::En,
                    start: 0,
                    end: chars.len(),
                }],
            );
            let langs: Vec<(Lang, usize)> = spans.iter().map(|s| (s.lang, s.end)).collect();
            let want = if end == chars.len() {
                vec![(Lang::En, end)]
            } else {
                vec![(Lang::En, end), (Lang::Ja, chars.len())]
            };
            assert_eq!(langs, want, "{typed}");
        }
    }

    #[test]
    fn urls_addresses_and_paths_stay_as_typed() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        let m = MixedModel::load(&dir).unwrap();
        assert_eq!(
            shown(&m, "shousaihahttps://example.com/a wo mite", None),
            "しょうさいはhttps://example.com/a を みて"
        );
        assert_eq!(
            shown(&m, "renrakusaki foo.bar@example.co.jp", None),
            "れんらくさき foo.bar@example.co.jp"
        );
        assert_eq!(
            shown(&m, "~/projects/setsuna niaru", None),
            "~/projects/setsuna にある"
        );
        assert_eq!(shown(&m, "@kasano san", None), "@kasano さん");
        assert_eq!(
            protected_ranges(&"kasano".chars().collect::<Vec<_>>()),
            vec![]
        );
        // slashes alone name nothing: the slash key's symbols, read as
        // Japanese (Space converts them, no space typed after English)
        for typed in ["///", "//", "~/", "./", "../", "\\\\"] {
            let chars: Vec<char> = typed.chars().collect();
            assert_eq!(protected_ranges(&chars), vec![], "{typed}");
        }
        // (the default table's ／, or the ・ a config gives the slash key)
        assert_eq!(shown(&m, "///", None), "／／／");
        assert_eq!(shown(&m, "/a/b", None), "/a/b");
        assert_eq!(shown(&m, "../a", None), "../a");
        for typed in ["/資料/メモ", "./あい"] {
            let chars: Vec<char> = typed.chars().collect();
            assert_eq!(protected_ranges(&chars), vec![(0, chars.len())], "{typed}");
        }
    }

    #[test]
    fn candidates_must_keep_the_latin_words() {
        assert!(keeps_latin("きょうはgoogleで", "今日はgoogleで"));
        assert!(!keeps_latin("きょうはgoogleで", "今日はGoogleで"));
        assert!(!keeps_latin("hello", "Hhello"));
        assert!(keeps_latin("hello", "hello!"));
        assert!(keeps_latin("きょうは", "今日は"));
        assert!(keeps_latin("きょうはgoogleで", "今日はｇｏｏｇｌｅで"));
    }
}
