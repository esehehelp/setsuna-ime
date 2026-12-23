//! Romaji tables other than the built-in one: AZIK, kana input on the JIS
//! layout, or the user's own, in Mozc's romaji table format (`input<TAB>
//! output[<TAB>pending]`, `#` comments; a table is case-sensitive when an
//! input has a capital, as Mozc's). `[frontend] romaji_table` picks one
//! ("standard", the built-in table, is none of these); the one active reads
//! every composition of the process (`composing_text::romaji_units`).
//!
//! Matching is Mozc's: the longest input that matches; input that may
//! still become a longer one waits (`Pending`) at the end of what is typed;
//! a rule's pending text (`kk	っ	k`) is read again.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::composing_text::{RomajiUnit, UnitKind};

/// The presets: name -> table text.
pub const PRESETS: &[(&str, &str)] = &[
    ("azik", include_str!("../data/romaji/azik.tsv")),
    ("kana_jis", include_str!("../data/romaji/kana_jis.tsv")),
    (
        "simplified_azik",
        include_str!("../data/romaji/simplified_azik.tsv"),
    ),
    ("shingetsu", include_str!("../data/romaji/shingetsu.tsv")),
    ("seoto", include_str!("../data/romaji/seoto.tsv")),
    ("seoto_plus", include_str!("../data/romaji/seoto_plus.tsv")),
];

pub struct RomajiTable {
    /// Input -> (output, chars of the input read again).
    rules: HashMap<String, (String, usize)>,
    /// Every proper prefix of an input.
    prefixes: HashSet<String>,
    max_len: usize,
    case_sensitive: bool,
    /// The chars inputs use (a punctuation key typed into the composition
    /// when one does: AZIK's `;`).
    chars: HashSet<char>,
    shown_while_pending: HashSet<String>,
    /// Kana input: every printable key goes into the composition.
    pub kana_keys: bool,
}

fn is_comment(line: &str) -> bool {
    line.starts_with('#')
        && !line.strip_prefix("#\t").is_some_and(|kana| {
            !kana.is_empty() && kana.chars().all(|c| matches!(c, 'ぁ'..='ゖ' | 'ー'))
        })
}

impl RomajiTable {
    /// Read a table; the lines it could not read come back as errors.
    pub fn parse(text: &str) -> Result<Self, Vec<String>> {
        let mut t = Self {
            rules: HashMap::new(),
            prefixes: HashSet::new(),
            max_len: 0,
            case_sensitive: false,
            chars: HashSet::new(),
            shown_while_pending: HashSet::new(),
            kana_keys: false,
        };
        let mut errors = Vec::new();
        for (n, line) in text.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            if line.trim().is_empty() || is_comment(line) {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 2
                || cols[0].is_empty()
                || (cols[1].is_empty() && cols.get(2).is_none_or(|p| p.is_empty()))
            {
                errors.push(format!("{}行目: 入力または出力が不足しています", n + 1));
                continue;
            }
            let input = cols[0].to_string();
            let pending = cols.get(2).copied().unwrap_or("");
            // the pending text must be the input's end, read again
            let again =
                if !pending.is_empty() && input.ends_with(pending) && pending.len() < input.len() {
                    pending.chars().count()
                } else if pending.is_empty() {
                    0
                } else {
                    errors.push(format!(
                        "{}行目: 保留文字列は入力の末尾と一致させてください",
                        n + 1
                    ));
                    continue;
                };
            let output = cols[1].to_string();
            if cols
                .get(3)
                .is_some_and(|a| a.split_whitespace().any(|a| a == "DisplayAmbiguousResult"))
            {
                t.shown_while_pending.insert(input.clone());
            }
            t.case_sensitive |= input.chars().any(|c| c.is_ascii_uppercase());
            t.chars.extend(input.chars());
            let chars: Vec<char> = input.chars().collect();
            t.max_len = t.max_len.max(chars.len());
            for k in 1..chars.len() {
                t.prefixes.insert(chars[..k].iter().collect());
            }
            t.rules.insert(input, (output, again));
        }
        if t.rules.is_empty() {
            errors.push("有効な変換規則がありません".to_string());
        }
        // kana input: digits and symbols are kana keys too
        t.kana_keys = t.rules.contains_key("3") && t.rules.contains_key("@");
        if errors.is_empty() {
            Ok(t)
        } else {
            Err(errors)
        }
    }

    /// Whether `c` is part of some input (a key the table reads).
    pub fn uses(&self, c: char) -> bool {
        self.chars.contains(&c)
            || (!self.case_sensitive && self.chars.contains(&c.to_ascii_lowercase()))
    }

    pub fn case_sensitive(&self) -> bool {
        self.case_sensitive
    }

    /// `chars` read with the table, as `composing_text::romaji_units`.
    pub(crate) fn units(&self, chars: &[char], flush: bool) -> Vec<RomajiUnit> {
        let chars = self.folded(chars);
        let mut units = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let unit = self.unit_at(&chars, i, flush);
            i = unit.end;
            units.push(unit);
        }
        units
    }

    pub(crate) fn folded(&self, chars: &[char]) -> Vec<char> {
        if self.case_sensitive {
            chars.to_vec()
        } else {
            chars.iter().map(|c| c.to_ascii_lowercase()).collect()
        }
    }

    pub(crate) fn unit_at(&self, chars: &[char], i: usize, flush: bool) -> RomajiUnit {
        let n = chars.len();
        let key = |b: usize| -> String { chars[i..b].iter().collect() };
        let unit = |end: usize, kind: UnitKind| RomajiUnit {
            start: i,
            end,
            kind,
        };
        // the longest run from `i` that is an input or the start of one
        let mut reach = 0;
        for len in 1..=self.max_len.min(n - i) {
            let k = key(i + len);
            if self.rules.contains_key(&k) || self.prefixes.contains(&k) {
                reach = len;
            } else {
                break;
            }
        }
        if reach == 0 {
            return unit(i + 1, UnitKind::Char(chars[i]));
        }
        if i + reach == n {
            let rest = key(n);
            if self.prefixes.contains(&rest)
                && !((flush || self.shown_while_pending.contains(&rest))
                    && self.rules.contains_key(&rest))
            {
                return unit(n, UnitKind::Pending);
            }
        }
        let best = (1..=reach)
            .rev()
            .find_map(|len| self.rules.get(&key(i + len)).map(|r| (len, r)));
        match best {
            Some((len, (out, again))) => {
                unit(i + len - *again, UnitKind::Kana(Cow::Owned(out.clone())))
            }
            None => unit(i + 1, UnitKind::Char(chars[i])),
        }
    }

    /// The kana `pending` may still become: the first of each rule it starts.
    pub fn pending_kana(&self, pending: &str) -> Vec<char> {
        let pending = if self.case_sensitive {
            pending.to_string()
        } else {
            pending.to_ascii_lowercase()
        };
        let mut out: Vec<char> = self
            .rules
            .iter()
            .filter(|(k, _)| k.starts_with(&pending))
            .filter_map(|(_, (o, _))| o.chars().next())
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// Active table together with its source text so repeated `configure` calls
/// with identical text reuse the parsed table without retaining old ones forever.
static ACTIVE: RwLock<Option<(String, Arc<RomajiTable>)>> = RwLock::new(None);
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Monotonic generation incremented whenever the active romaji table changes,
/// under the table's lock: one read before a conversion and one after it that
/// agree say the conversion read the table of that generation.
pub(crate) fn generation() -> u64 {
    GENERATION.load(Ordering::SeqCst)
}

/// The table in effect (`None`: the built-in romaji).
pub fn active() -> Option<Arc<RomajiTable>> {
    ACTIVE.read().ok()?.as_ref().map(|(_, t)| t.clone())
}

/// Whether `spec` names a table this build has ("standard", "", a
/// preset), not a file.
pub fn is_builtin(spec: &str) -> bool {
    let spec = spec.trim();
    spec.is_empty() || spec == "standard" || PRESETS.iter().any(|(name, _)| *name == spec)
}

/// The text of `spec`: a preset's name, or a file's path ("standard" and ""
/// are the built-in table: `None`).
pub fn text_of(spec: &str) -> Result<Option<String>, String> {
    let spec = spec.trim();
    if spec.is_empty() || spec == "standard" {
        return Ok(None);
    }
    if let Some((_, text)) = PRESETS.iter().find(|(name, _)| *name == spec) {
        return Ok(Some(text.to_string()));
    }
    std::fs::read_to_string(spec)
        .map(Some)
        .map_err(|e| format!("{spec}: {e}"))
}

/// Make `spec` the table in effect; on an error the built-in table is.
pub fn configure(spec: &str) -> Result<(), String> {
    let parsed = match text_of(spec) {
        Ok(Some(text)) => {
            if ACTIVE
                .read()
                .ok()
                .is_some_and(|a| a.as_ref().is_some_and(|(cur, _)| *cur == text))
            {
                return Ok(());
            }
            match RomajiTable::parse(&text) {
                Ok(t) => Ok(Some((text, Arc::new(t)))),
                Err(errors) => Err(errors.join("; ")),
            }
        }
        Ok(None) => Ok(None),
        Err(e) => Err(e),
    };
    let (table, result) = match parsed {
        Ok(t) => (t, Ok(())),
        Err(e) => (None, Err(e)),
    };
    if let Ok(mut a) = ACTIVE.write() {
        *a = table;
        // with the table: no reader sees the new table with the old generation
        GENERATION.fetch_add(1, Ordering::SeqCst);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(t: &RomajiTable, typed: &str, flush: bool) -> String {
        let chars: Vec<char> = typed.chars().collect();
        t.units(&chars, flush)
            .iter()
            .map(|u| match &u.kind {
                UnitKind::Kana(k) => k.to_string(),
                UnitKind::Char(c) => c.to_string(),
                UnitKind::Pending => {
                    format!("[{}]", chars[u.start..u.end].iter().collect::<String>())
                }
            })
            .collect()
    }

    #[test]
    fn azik_reads_its_shortcuts() {
        let t = RomajiTable::parse(PRESETS[0].1).unwrap();
        assert_eq!(read(&t, "kzsr", true), "かんする");
        assert_eq!(read(&t, "ds", true), "です");
        assert_eq!(read(&t, "ka;ta", true), "かった");
        assert_eq!(read(&t, "kajijikz", true), "かじじかん");
        assert!(t.uses(';'));
        // a start of a longer input waits at the end
        assert!(read(&t, "k", false).starts_with('['));
    }

    #[test]
    fn kana_input_reads_keys_and_voiced_marks() {
        let t = RomajiTable::parse(PRESETS[1].1).unwrap();
        assert!(t.kana_keys && t.case_sensitive());
        // t か, t@ が, 3 あ, E ぃ
        assert_eq!(read(&t, "t@3", true), "があ");
        assert_eq!(read(&t, "fE", true), "はぃ");
        assert_eq!(read(&t, "#f", true), "ぁは");
        assert_eq!(read(&t, "f[", true), "ぱ");
        // か may still take a ゛
        assert_eq!(read(&t, "t", false), "か");
        assert_eq!(read(&t, "t@", false), "が");
        assert_eq!(read(&t, "f[", false), "ぱ");
        assert_eq!(read(&t, "t", true), "か");
    }

    #[test]
    fn every_preset_reads() {
        for (name, text) in PRESETS {
            assert!(RomajiTable::parse(text).is_ok(), "{name}");
        }
        let preset = |name: &str| {
            RomajiTable::parse(PRESETS.iter().find(|(n, _)| *n == name).unwrap().1).unwrap()
        };
        assert_eq!(read(&preset("simplified_azik"), "kzds", true), "かんです");
        assert_eq!(read(&preset("shingetsu"), "kd", true), "ら");
        for (typed, shown) in [
            ("a", "は"),
            ("al", "ば"),
            ("kr", "ふ"),
            ("krl", "ぶ"),
            ("k", "[k]"),
            ("ek", "し[k]"),
            ("ekb", "しゃ"),
        ] {
            assert_eq!(read(&preset("shingetsu"), typed, false), shown, "{typed}");
        }
        assert_eq!(read(&preset("seoto"), "kka", true), "っか");
        let plus = preset("seoto_plus");
        assert_eq!(read(&plus, "sr", false), "する");
        assert_eq!(read(&plus, "srl", false), "すると");
    }

    #[test]
    fn an_ambiguous_input_shows_its_output_while_it_may_still_grow() {
        let t =
            RomajiTable::parse("sr\tする\t\tDisplayAmbiguousResult\nsrl\tすると\nk\tか\nky\tき\n")
                .unwrap();
        assert_eq!(read(&t, "sr", false), "する");
        assert_eq!(read(&t, "srl", false), "すると");
        assert_eq!(read(&t, "k", false), "[k]");
    }

    #[test]
    fn mozc_tables_with_pending_text() {
        let t = RomajiTable::parse("ka\tか\nkk\tっ\tk\nn\tん\nna\tな\n").unwrap();
        assert_eq!(read(&t, "kka", true), "っか");
        assert_eq!(read(&t, "na", true), "な");
        assert_eq!(read(&t, "n", false), "[n]");
        assert_eq!(read(&t, "n", true), "ん");
        assert!(RomajiTable::parse("ka\tか\tx\n").is_err());
        let t = RomajiTable::parse("#\tinput\toutput\n# か\n#\nka\tか\n").unwrap();
        assert_eq!(read(&t, "#ka", true), "#か");
    }
}
