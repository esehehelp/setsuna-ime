//! The user dictionary: words the user registered, in Mozc's / Google
//! Japanese Input's text format (`reading<TAB>word<TAB>品詞<TAB>comment`),
//! `user_dictionary.txt` next to the config, so that an export of either
//! imports as it is. The model has no dictionary to add them to, so they
//! come in around it:
//!
//! - a word whose reading is the whole reading converted (or the segment
//!   edited) is a candidate of its own, first;
//! - a word whose reading is part of a longer one replaces the chars the
//!   model wrote for that part (aligned to the reading by
//!   `segments::char_starts`), in a copy of each of the first candidates;
//!   the copies go before them (a sentence with the word, as Mozkey keeps
//!   the user's words in what its neural model writes);
//! - the part of speech 短縮よみ / サジェストのみ (a shortcut: きょう ->
//!   an address) matches the whole reading only, and 抑制単語 hides a word
//!   (for its reading, or for every reading when it has none).
//!
//! Imports read the other IMEs' exports (`import`): Mozc / Google TSV,
//! MS-IME's text, ATOK's and Gboard's.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

/// What an entry does, from its part of speech.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A word: the whole reading or a part of a longer one.
    Word,
    /// 短縮よみ / サジェストのみ: the whole reading only.
    Shortcut,
    /// 抑制単語: never shown.
    Suppress,
}

impl Kind {
    pub fn of(pos: &str) -> Self {
        match pos.trim() {
            "短縮よみ" | "短縮読み" | "サジェストのみ" => Kind::Shortcut,
            "抑制単語" => Kind::Suppress,
            _ => Kind::Word,
        }
    }
}

/// One line of the dictionary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub reading: String,
    pub word: String,
    pub pos: String,
    pub comment: String,
}

impl Entry {
    pub fn kind(&self) -> Kind {
        Kind::of(&self.pos)
    }

    fn line(&self) -> String {
        let clean = |s: &str| s.replace(['\t', '\n', '\r'], " ");
        let mut line = format!(
            "{}\t{}\t{}",
            clean(&self.reading),
            clean(&self.word),
            clean(&self.pos)
        );
        if !self.comment.is_empty() {
            line.push('\t');
            line.push_str(&clean(&self.comment));
        }
        line
    }
}

/// The default part of speech of an entry that names none.
pub const DEFAULT_POS: &str = "名詞";

/// A reading as the dictionary keys it: hiragana (katakana folded, romaji
/// typed as an IME would read it), or `None` when it is no reading. A
/// reading of ASCII letters, digits and symbols only that is no romaji
/// (`w`, `lol`, `:)`; full-width folded to half-width) stays as typed, in
/// lowercase, as MS-IME takes one: Space on the input typed so matches it
/// (`EngineBridge::handle_space`).
pub fn normalize_reading(reading: &str) -> Option<String> {
    let reading = reading.trim();
    if reading.is_empty() {
        return None;
    }
    let folded: String = reading
        .chars()
        .map(|c| match c {
            '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            c => c,
        })
        .collect();
    let kana: String = if folded
        .chars()
        .all(|c| c.is_ascii_alphabetic() || c == '-' || c == '\'')
    {
        let mut c = crate::composing_text::ComposingText::new();
        for ch in folded.chars() {
            c.input_char(ch.to_ascii_lowercase());
        }
        c.kana_reading()
    } else {
        folded
            .chars()
            .map(|c| match c {
                'ァ'..='ヶ' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
                c => c,
            })
            .collect::<String>()
            .replace("う゛", "ゔ")
            .replace("う\u{3099}", "ゔ")
    };
    if kana
        .chars()
        .all(|c| ('ぁ'..='ゖ').contains(&c) || "ーゝゞ".contains(c) || c.is_ascii_digit())
    {
        Some(kana)
    } else if is_typed_reading(&folded) {
        Some(folded.to_ascii_lowercase())
    } else {
        None
    }
}

/// Whether `reading` is one of ASCII letters or symbols (not digits only,
/// which the engine converts as a reading): what is typed is looked up
/// whole for it, not converted.
pub fn is_typed_reading(reading: &str) -> bool {
    !reading.is_empty()
        && reading.chars().all(|c| c.is_ascii_graphic())
        && !reading.chars().all(|c| c.is_ascii_digit())
}

/// The entries of a dictionary text (any format `import` reads), with the
/// lines it skipped and why.
pub fn parse(text: &str) -> (Vec<Entry>, Vec<String>) {
    let text = text.trim_start_matches('\u{FEFF}');
    let atok = text.starts_with("!!ATOK");
    let gboard = text.starts_with("# Gboard Dictionary");
    let mut entries = Vec::new();
    let mut skipped = Vec::new();
    let mut seen = HashSet::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        // a comment or a header (`# ...`, `!Microsoft IME ...`, `!!ATOK`,
        // the header `to_text` writes); a line whose first column is a
        // typed reading starting so (`#` for ＃, `!important`) is an entry,
        // as it was saved
        let comment = (line.starts_with('#') || line.starts_with('!'))
            && !line
                .split_once('\t')
                .is_some_and(|(first, _)| is_typed_reading(first.trim()));
        if line.trim().is_empty() || comment {
            continue;
        }
        let cols: Vec<&str> = if line.contains('\t') {
            line.split('\t').collect()
        } else if line.starts_with('"') {
            // Kotoeri CSV: "reading","word","pos"
            line.split("\",\"").map(|c| c.trim_matches('"')).collect()
        } else {
            skipped.push(format!("{line}（区切り文字がありません）"));
            continue;
        };
        if cols.len() < 2 {
            skipped.push(format!("{line}（列数が不足しています）"));
            continue;
        }
        let pos = match cols.get(2).map(|p| p.trim()) {
            // Gboard's third column is the locale
            _ if gboard => DEFAULT_POS.to_string(),
            // ATOK marks some parts of speech with * or $
            Some(p) if atok => p.trim_end_matches(['*', '$']).to_string(),
            Some(p) if !p.is_empty() => p.to_string(),
            _ => DEFAULT_POS.to_string(),
        };
        // a suppression word without a reading is hidden for every reading
        let reading = if cols[0].trim().is_empty() && Kind::of(&pos) == Kind::Suppress {
            String::new()
        } else if let Some(r) = normalize_reading(cols[0]) {
            r
        } else {
            skipped.push(format!("{line}（読みがひらがなではありません）"));
            continue;
        };
        let word = cols[1].trim().to_string();
        if word.is_empty() {
            skipped.push(format!("{line}（単語が空です）"));
            continue;
        }
        let comment = cols
            .get(3)
            .map(|c| c.trim().to_string())
            .unwrap_or_default();
        if seen.insert((reading.clone(), word.clone(), pos.clone())) {
            entries.push(Entry {
                reading,
                word,
                pos,
                comment,
            });
        }
    }
    (entries, skipped)
}

/// The dictionary text of `entries`, in Mozc / Google TSV.
pub fn to_text(entries: &[Entry]) -> String {
    let mut out =
        String::from("# Setsuna IME user dictionary: reading\tword\tpart of speech\tcomment\n");
    for e in entries {
        out.push_str(&e.line());
        out.push('\n');
    }
    out
}

/// The dictionary as conversion uses it.
#[derive(Default)]
pub struct UserDict {
    /// Reading -> (word, kind), in file order.
    by_reading: HashMap<String, Vec<(String, Kind)>>,
    inner_lengths: Vec<usize>,
    /// 抑制単語 for a reading, and for any reading.
    suppressed: HashSet<(String, String)>,
    suppressed_anywhere: HashSet<String>,
}

/// How many of the first candidates get a copy with a word inside them.
const INNER_CANDIDATES: usize = 3;

impl UserDict {
    pub fn new(entries: &[Entry]) -> Self {
        let mut d = Self::default();
        for e in entries {
            match e.kind() {
                Kind::Suppress if e.reading.is_empty() => {
                    d.suppressed_anywhere.insert(e.word.clone());
                }
                Kind::Suppress => {
                    d.suppressed.insert((e.reading.clone(), e.word.clone()));
                }
                kind => {
                    d.by_reading
                        .entry(e.reading.clone())
                        .or_default()
                        .push((e.word.clone(), kind));
                    // one char matches too much inside a reading; a reading of
                    // letters or symbols matches what is typed, whole
                    if kind == Kind::Word
                        && e.reading.chars().count() >= 2
                        && !is_typed_reading(&e.reading)
                    {
                        d.inner_lengths.push(e.reading.chars().count());
                    }
                }
            }
        }
        d.inner_lengths
            .sort_unstable_by_key(|&n| std::cmp::Reverse(n));
        d.inner_lengths.dedup();
        d
    }

    pub fn is_empty(&self) -> bool {
        self.by_reading.is_empty()
            && self.suppressed.is_empty()
            && self.suppressed_anywhere.is_empty()
    }

    /// The words of `reading` as a whole (shortcuts too), in file order,
    /// the suppressed ones left out.
    pub fn words(&self, reading: &str) -> Vec<String> {
        self.apply(reading, Vec::new(), None)
    }

    /// Whether `word` is a shortcut (短縮よみ) of `reading`, and no plain
    /// word of it too.
    pub fn is_shortcut(&self, reading: &str, word: &str) -> bool {
        self.by_reading.get(reading).is_some_and(|words| {
            words.iter().any(|(w, k)| w == word && *k == Kind::Shortcut)
                && !words.iter().any(|(w, k)| w == word && *k == Kind::Word)
        })
    }

    /// `candidates` for `reading` with the user's words: those of the whole
    /// reading first, then the first candidates with the words inside the
    /// reading put in, then the rest; the suppressed ones left out.
    pub fn apply(
        &self,
        reading: &str,
        candidates: Vec<String>,
        lexicon: Option<&crate::lexicon::Lexicon>,
    ) -> Vec<String> {
        if self.is_empty() {
            return candidates;
        }
        let mut out: Vec<String> = Vec::new();
        let push = |out: &mut Vec<String>, c: String| {
            if !out.contains(&c) {
                out.push(c);
            }
        };
        if let Some(words) = self.by_reading.get(reading) {
            for (w, _) in words {
                push(&mut out, w.clone());
            }
        }
        let spans = self.spans_in(reading);
        if !spans.is_empty() {
            for c in candidates.iter().take(INNER_CANDIDATES) {
                if let Some(with) = put_in(reading, c, &spans, lexicon) {
                    push(&mut out, with);
                }
            }
        }
        for c in candidates {
            push(&mut out, c);
        }
        out.retain(|c| {
            !self.suppressed_anywhere.contains(c)
                && !self.suppressed.contains(&(reading.to_string(), c.clone()))
        });
        out
    }

    /// The words that sit inside `reading` (but are not all of it), as
    /// (start, end, word) in reading chars, not overlapping, the longest
    /// readings first and then from the left.
    fn spans_in(&self, reading: &str) -> Vec<(usize, usize, String)> {
        let at: Vec<usize> = reading
            .char_indices()
            .map(|(i, _)| i)
            .chain([reading.len()])
            .collect();
        let chars = at.len() - 1;
        let mut taken = vec![false; chars];
        let mut out = Vec::new();
        for &len in self.inner_lengths.iter().filter(|&&n| n < chars) {
            for s in 0..=chars - len {
                let e = s + len;
                if taken[s..e].contains(&true) || reading[at[e]..].starts_with(['ゃ', 'ゅ', 'ょ'])
                {
                    continue;
                }
                let part = &reading[at[s]..at[e]];
                let word = self
                    .by_reading
                    .get(part)
                    .and_then(|words| words.iter().find(|(_, kind)| *kind == Kind::Word));
                if let Some((word, _)) = word.filter(|_| !is_typed_reading(part)) {
                    taken[s..e].fill(true);
                    out.push((s, e, word.clone()));
                }
            }
        }
        out.sort_by_key(|(s, _, _)| *s);
        out
    }
}

/// `candidate` with each span's chars (those whose reading starts fall in
/// it, and only they) replaced by its word; `None` when no span lines up
/// with the candidate's chars or nothing changes.
fn put_in(
    reading: &str,
    candidate: &str,
    spans: &[(usize, usize, String)],
    lexicon: Option<&crate::lexicon::Lexicon>,
) -> Option<String> {
    let starts = crate::alignment::align(reading, candidate, None, None, lexicon)?.starts;
    let chars: Vec<char> = candidate.chars().collect();
    let read: Vec<char> = reading.chars().collect();
    let n = read.len();
    let mut out = String::new();
    let mut i = 0;
    let mut changed = false;
    let mut words: Option<Words> = None;
    for (s, e, word) in spans {
        // the chars from the one starting the span to the one starting at its end
        let Some(a) = (i..chars.len()).find(|&k| starts[k] == *s) else {
            continue;
        };
        let b = (a..chars.len())
            .find(|&k| starts[k] >= *e)
            .unwrap_or(chars.len());
        if (b < chars.len() && starts[b] != *e) || (b == chars.len() && *e != n) {
            continue;
        }
        if starts[a..b].iter().any(|&x| x < *s || x >= *e) {
            continue;
        }
        if let Some(l) = lexicon {
            if inside_a_word(l, &read, &chars, &starts, (a, b), |_, _| true)
                || words
                    .get_or_insert_with(|| Words::of(l, reading, candidate, &starts))
                    .are_cut_by(a, b)
            {
                continue;
            }
        }
        out.extend(&chars[i..a]);
        out.push_str(word);
        changed |= chars[a..b].iter().collect::<String>() != *word;
        i = b;
    }
    out.extend(&chars[i..]);
    changed.then_some(out)
}

struct Words(Vec<Vec<(usize, f32, bool)>>);

impl Words {
    fn of(
        lexicon: &crate::lexicon::Lexicon,
        reading: &str,
        candidate: &str,
        starts: &[usize],
    ) -> Self {
        let read: Vec<usize> = reading
            .char_indices()
            .map(|(i, _)| i)
            .chain([reading.len()])
            .collect();
        let at: Vec<usize> = candidate
            .char_indices()
            .map(|(i, _)| i)
            .chain([candidate.len()])
            .collect();
        let start = |i: usize| read[starts.get(i).copied().unwrap_or(read.len() - 1)];
        let words = (0..starts.len())
            .map(|i| {
                let mut words = vec![(i + 1, crate::lexicon::UNKNOWN_COST, false)];
                lexicon.prefixes(&candidate[at[i]..], |len, e| {
                    let Ok(k) = at.binary_search(&(at[i] + len)) else {
                        return;
                    };
                    if start(i) < start(k) && reading[start(i)..start(k)] == *e.reading {
                        let told = candidate[at[i]..at[k]]
                            .chars()
                            .any(|c| !('ぁ'..='ゖ').contains(&c) && c != 'ー');
                        words.push((k, e.cost, told));
                    }
                });
                words
            })
            .collect();
        Self(words)
    }

    fn cheapest(&self, allowed: impl Fn(usize, usize) -> bool) -> f32 {
        let n = self.0.len();
        let mut best = vec![f32::INFINITY; n + 1];
        best[0] = 0.0;
        for (i, words) in self.0.iter().enumerate() {
            for &(k, cost, told) in words {
                if !told || allowed(i, k) {
                    best[k] = best[k].min(best[i] + cost);
                }
            }
        }
        best[n]
    }

    fn are_cut_by(&self, a: usize, b: usize) -> bool {
        let around = |i: usize, k: usize| (i, k) != (a, b) && i <= a && b <= k;
        let across = |i: usize, k: usize| (i < a && a < k) || (i < b && b < k);
        self.cheapest(|i, k| !around(i, k) && !across(i, k)) > self.cheapest(|i, k| !around(i, k))
    }
}

const WORD_REACH: usize = 4;
const RARE_WORD: f32 = 15.5;

pub(crate) fn inside_a_word(
    lexicon: &crate::lexicon::Lexicon,
    reading: &[char],
    chars: &[char],
    starts: &[usize],
    (a, b): (usize, usize),
    counts: impl Fn(usize, usize) -> bool,
) -> bool {
    let kanji = |r: &[char]| {
        r.iter()
            .filter(|&&c| crate::reading_align::is_kanji(c))
            .count()
    };
    match kanji(&chars[a..b]) {
        0 => {}
        1 if a > 0 && crate::postprocess::numeral(chars[a - 1]) => return true,
        1 => {}
        _ => return false,
    }
    let at = |i: usize| starts.get(i).copied().unwrap_or(reading.len());
    (a.saturating_sub(WORD_REACH)..=a).any(|i| {
        (b..=(b + WORD_REACH).min(chars.len()))
            .filter(|&k| (i, k) != (a, b) && at(i) < at(k) && counts(i, k))
            .any(|k| {
                let word: String = chars[i..k].iter().collect();
                let read: String = reading[at(i)..at(k)].iter().collect();
                lexicon
                    .get(&word)
                    .iter()
                    .any(|e| e.reading == read && e.cost < RARE_WORD)
            })
    })
}

/// Where the user dictionary is.
pub fn path() -> Option<PathBuf> {
    crate::config::Config::user_dictionary_path()
}

pub fn read(path: &Path) -> std::io::Result<Vec<Entry>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(parse(&text).0),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e),
    }
}

/// The entries of the file at `path` (none when there is none).
pub fn load(path: &Path) -> Vec<Entry> {
    read(path).unwrap_or_default()
}

/// Write `entries` to `path`.
pub fn save(path: &Path, entries: &[Entry]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    crate::private_file::write(path, to_text(entries).as_bytes())
}

/// What tells one version of the file from another: its time and length
/// (two saves within the clock's tick of each other differ in length, or
/// in nothing that matters).
type Stamp = Option<(SystemTime, u64)>;
type Known = (PathBuf, Stamp, Arc<UserDict>);

struct Cached {
    known: Option<Known>,
    reading: crate::file_tail::Later<Option<Known>>,
}

static SHARED: Mutex<Cached> = Mutex::new(Cached {
    known: None,
    reading: crate::file_tail::Later::new(),
});

/// The user dictionary of the default config directory, read again when
/// the file changed (the settings GUI saves it while the IME runs).
pub fn shared() -> Option<Arc<UserDict>> {
    let path = path()?;
    let mut cache = SHARED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cache = &mut *cache;
    if cache.known.as_ref().is_some_and(|(p, _, _)| *p != path) {
        cache.known = None;
        cache.reading = crate::file_tail::Later::new();
    }
    if cache.reading.is_out() {
        if let Some(changed) = cache.reading.arrived() {
            cache.known = changed.or(cache.known.take());
        }
    } else if !cache.reading.is_fresh() {
        let before = cache.known.as_ref().map(|(_, stamp, _)| *stamp);
        let changed = cache
            .reading
            .ask(before.is_none(), move || read_again(path, before));
        cache.known = changed.flatten().or(cache.known.take());
    }
    cache.known.as_ref().map(|(_, _, dict)| dict.clone())
}

fn read_again(path: PathBuf, before: Option<Stamp>) -> Option<Known> {
    let stamp = std::fs::metadata(&path)
        .and_then(|m| Ok((m.modified()?, m.len())))
        .ok();
    if before == Some(stamp) {
        return None;
    }
    match read(&path) {
        Ok(entries) => Some((path, stamp, Arc::new(UserDict::new(&entries)))),
        Err(_) if before.is_some() => None,
        Err(_) => Some((path, None, Arc::new(UserDict::new(&[])))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dict(text: &str) -> UserDict {
        UserDict::new(&parse(text).0)
    }

    fn list(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_registered_word_stays_out_of_the_middle_of_a_dictionary_word() {
        let lex = crate::lexicon::Lexicon::from_table(
            "理\tり\t12.0\tnoun\n由\tゆう\t12.0\tnoun\n理由\tりゆう\t9.0\tnoun\n\
             毎\tまい\t12.0\tnoun\n日\tにち\t12.0\tnoun\n毎日\tまいにち\t9.0\tnoun\n\
             遥か\tはるか\t10.0\tnoun\n遥\tはる\t13.0\tnoun\n春\tはる\t10.0\tnoun\n\
             勇\tゆう\t12.0\tnoun\n君\tくん\t10.0\tnoun\n勇君\tゆうくん\t18.0\tnoun\n\
             研\tけん\t12.0\tnoun\n修\tしゅう\t12.0\tnoun\n者\tしゃ\t10.0\tnoun\n\
             研修者\tけんしゅうしゃ\t12.0\tnoun\n歳\tさい\t10.0\tnoun\n\
             ありがとう\tありがとう\t9.0\tnoun\n",
        );
        let (entries, _) = parse(
            "ゆう\t優\t名詞\nまい\t舞\t名詞\nはる\t陽\t名詞\nけんしゅう\t検収\t名詞\n\
             さい\t彩\t名詞\nとう\t塔\t名詞\n",
        );
        let d = UserDict::new(&entries);
        let top = |reading: &str, shown: &str| {
            d.apply(reading, vec![shown.to_string()], Some(&lex))[0].clone()
        };
        for (reading, shown) in [
            ("りゆうは", "理由は"),
            ("まいにちの", "毎日の"),
            ("はるかに", "遥かに"),
            ("ありがとうの", "ありがとうの"),
            ("10さいの", "10歳の"),
        ] {
            assert_eq!(top(reading, shown), shown);
        }
        assert_eq!(top("ゆうくんと", "勇君と"), "優君と");
        assert_eq!(top("はるがきた", "春が来た"), "陽が来た");
        assert_eq!(top("けんしゅうしゃに", "研修者に"), "検収者に");
    }

    #[test]
    fn a_registered_word_does_not_cut_the_words_around_it() {
        let lex = crate::lexicon::Lexicon::from_table(
            "判別\tはんべつ\t10.0\tnoun\n別\tべつ\t10.0\tnoun\nが\tが\t4.0\tparticle\n\
             修正\tしゅうせい\t9.0\tnoun\n作業\tさぎょう\t9.0\tnoun\n正\tせい\t11.0\tnoun\n\
             作\tさ\t13.0\tnoun\n修正作業\tしゅうせいさぎょう\t12.0\tnoun\n\
             東京\tとうきょう\t8.0\tnoun\n大学\tだいがく\t8.0\tnoun\n\
             東京大学\tとうきょうだいがく\t11.0\tnoun\n京\tきょう\t11.0\tnoun\n大\tだい\t11.0\tnoun\n\
             京大\tきょうだい\t12.0\tnoun\nなの\tなの\t6.0\tparticle\nの\tの\t4.0\tparticle\n\
             は\tは\t4.0\tparticle\nもう\tもう\t8.0\tadv\nちょい\tちょい\t11.0\tadv\n",
        );
        let (entries, _) = parse(
            "べつが\t別駕\t名詞\nせいさ\t精査\t名詞\nとうきょう\tTOKYO\t名詞\n\
             だいがく\tUNIV\t名詞\nせつな\t刹那\t名詞\nもうち\t望地\t名詞\n",
        );
        let d = UserDict::new(&entries);
        let top = |reading: &str, shown: &str| {
            d.apply(reading, vec![shown.to_string()], Some(&lex))[0].clone()
        };
        for (reading, shown) in [
            ("はんべつが", "判別が"),
            ("しゅうせいさぎょうが", "修正作業が"),
            ("もうちょい", "もうちょい"),
        ] {
            assert_eq!(top(reading, shown), shown);
        }
        assert_eq!(top("べつがの", "別がの"), "別駕の");
        assert_eq!(top("とうきょうだいがくの", "東京大学の"), "TOKYOUNIVの");
        assert_eq!(top("せつなのは", "せつなのは"), "刹那のは");
    }

    #[test]
    fn formats_are_read() {
        let (e, skipped) =
            parse("# comment\nせつな\t刹那\t名詞\tIME の名前\nsetsuna\tSetsuna\t固有名詞\n");
        assert_eq!(e.len(), 2);
        assert_eq!(
            (e[1].reading.as_str(), e[1].word.as_str()),
            ("せつな", "Setsuna")
        );
        assert_eq!(e[0].comment, "IME の名前");
        assert!(skipped.is_empty());
        // MS-IME
        let (e, _) = parse("!Microsoft IME Dictionary Tool\nかなかな\t仮名々\t名詞\n");
        assert_eq!(e[0].word, "仮名々");
        let (e, skipped) = parse(
            "!Microsoft IME Dictionary Tool\r\nう゛ぃとん\tヴィトン\t固有名詞\r\nウ゛ェネツィア\tヴェネツィア\t地名\r\n",
        );
        assert_eq!(skipped, Vec::<String>::new());
        let readings: Vec<&str> = e.iter().map(|e| e.reading.as_str()).collect();
        assert_eq!(readings, ["ゔぃとん", "ゔぇねつぃあ"]);
        // ATOK
        let (e, _) = parse("!!ATOK_TANGO_TEXT_HEADER_1\nあとっく\tATOK\t固有一般*\n");
        assert_eq!(e[0].pos, "固有一般");
        // Gboard: the third column is the locale
        let (e, _) = parse("# Gboard Dictionary version:1\nじーぼーど\tGboard\tja-JP\n");
        assert_eq!(e[0].pos, DEFAULT_POS);
        // a reading that is no reading
        let (e, skipped) = parse("漢字\t語\t名詞\n");
        assert!(e.is_empty() && skipped.len() == 1);
        // typed readings starting as a comment does are read back as saved
        let saved = [
            Entry {
                reading: normalize_reading("#").unwrap(),
                word: "＃".into(),
                pos: DEFAULT_POS.into(),
                comment: String::new(),
            },
            Entry {
                reading: normalize_reading("!important").unwrap(),
                word: "重要".into(),
                pos: DEFAULT_POS.into(),
                comment: String::new(),
            },
        ];
        let (e, skipped) = parse(&to_text(&saved));
        assert_eq!(e.len(), 2, "{skipped:?}");
        assert_eq!(
            (e[0].reading.as_str(), e[1].reading.as_str()),
            ("#", "!important")
        );
    }

    #[test]
    fn a_whole_reading_puts_its_word_first() {
        let d = dict("せつな\t刹那\t名詞\n");
        assert_eq!(
            d.apply("せつな", list(&["切な", "せつな"]), None),
            list(&["刹那", "切な", "せつな"])
        );
        assert_eq!(d.apply("べつ", list(&["別"]), None), list(&["別"]));
    }

    #[test]
    fn a_word_inside_a_reading_replaces_its_part() {
        let d = dict("せつな\tSetsuna\t固有名詞\n");
        let out = d.apply("せつなをつかう", list(&["切なを使う", "刹那を使う"]), None);
        assert_eq!(out[0], "Setsunaを使う");
        assert_eq!(out[1..], list(&["切なを使う", "刹那を使う"])[..]);
        // a word of one char of reading stays out of longer readings
        let d = dict("き\t樹\t名詞\n");
        assert_eq!(
            d.apply("きをきる", list(&["木を切る"]), None),
            list(&["木を切る"])
        );
    }

    #[test]
    fn the_longest_words_go_into_a_reading_first_and_then_those_on_the_left() {
        let words = [
            ("うえ", "B", "名詞"),
            ("いうえ", "C", "短縮よみ"),
            ("あい", "A", "名詞"),
            ("いう", "D", "名詞"),
            ("おかき", "E", "名詞"),
            ("おか", "F", "名詞"),
            ("あい", "G", "名詞"),
        ];
        let entries = words.map(|(reading, word, pos)| Entry {
            reading: reading.into(),
            word: word.into(),
            pos: pos.into(),
            comment: String::new(),
        });
        let d = UserDict::new(&entries);
        let put = |reading: &str| -> String {
            d.spans_in(reading)
                .into_iter()
                .map(|(s, e, word)| format!("{s}-{e}{word} "))
                .collect()
        };
        assert_eq!(put("あいうえおかきあい"), "0-2A 2-4B 4-7E 7-9A ");
        assert_eq!(put("いうえ"), "0-2D ");
        assert_eq!(put("あい"), "");
        assert_eq!(put(""), "");
    }

    #[test]
    fn shortcuts_and_suppression() {
        let d =
            dict("じゅうしょ\t東京都千代田区1-1\t短縮よみ\nかみ\t加味\t抑制単語\n\t糞\t抑制単語\n");
        assert_eq!(
            d.apply("じゅうしょ", list(&["住所"]), None)[0],
            "東京都千代田区1-1"
        );
        // a shortcut is never put inside a longer reading
        assert_eq!(
            d.apply("じゅうしょを", list(&["住所を"]), None),
            list(&["住所を"])
        );
        assert_eq!(
            d.apply("かみ", list(&["紙", "加味", "神"]), None),
            list(&["紙", "神"])
        );
        assert_eq!(
            d.apply("くそ", list(&["糞", "くそ"]), None),
            list(&["くそ"])
        );
    }

    #[test]
    fn readings_are_normalized() {
        assert_eq!(normalize_reading("セツナ").as_deref(), Some("せつな"));
        assert_eq!(normalize_reading("setsuna").as_deref(), Some("せつな"));
        assert_eq!(normalize_reading("漢字"), None);
        // letters and symbols that are no romaji stay as typed, lowercase
        // and half-width (MS-IME takes `w` for (笑))
        assert_eq!(normalize_reading("w").as_deref(), Some("w"));
        assert_eq!(normalize_reading("ｗ").as_deref(), Some("w"));
        assert_eq!(normalize_reading("LOL").as_deref(), Some("lol"));
        assert_eq!(normalize_reading("ok").as_deref(), Some("ok"));
        assert_eq!(normalize_reading(":)").as_deref(), Some(":)"));
        assert_eq!(normalize_reading("2ch").as_deref(), Some("2ch"));
        assert_eq!(normalize_reading("110").as_deref(), Some("110"));
        assert_eq!(
            normalize_reading("ｓｅｔｓｕｎａ").as_deref(),
            Some("せつな")
        );
        assert_eq!(normalize_reading("わ").as_deref(), Some("わ"));
        assert_eq!(normalize_reading("wあ"), None);
        assert_eq!(normalize_reading("a b"), None);
    }

    #[test]
    fn a_file_that_cannot_be_read_does_not_empty_the_dictionary() {
        let dir = std::env::temp_dir().join(format!("setsuna-user-dict-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("user_dictionary.txt");
        assert_eq!(read(&path).unwrap(), []);
        std::fs::write(&path, "かさ\t笠\t名詞\n").unwrap();
        let (_, stamp, dict) = read_again(path.clone(), None).unwrap();
        assert_eq!(dict.words("かさ"), ["笠"]);
        assert!(read_again(path.clone(), Some(stamp)).is_none());
        std::fs::write(&path, [0x82u8, 0xa9, 0x82, 0xb3, b'\t', 0x8a, 0x7d]).unwrap();
        assert!(read(&path).is_err());
        assert!(read_again(path.clone(), Some(stamp)).is_none());
        let (_, stamp, dict) = read_again(path.clone(), None).unwrap();
        assert!(dict.is_empty());
        std::fs::write(&path, "かさ\t傘\t名詞\n").unwrap();
        let (_, _, dict) = read_again(path, Some(stamp)).unwrap();
        assert_eq!(dict.words("かさ"), ["傘"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_reading_of_letters_is_whole_only() {
        let (e, skipped) = parse("w\t(笑)\t名詞\nlol\t(爆笑)\t名詞\n");
        assert!(skipped.is_empty());
        let d = UserDict::new(&e);
        assert_eq!(d.words("w"), list(&["(笑)"]));
        assert_eq!(
            d.apply("lol", list(&["lol"]), None),
            list(&["(爆笑)", "lol"])
        );
        // not put inside a longer reading of letters
        assert_eq!(
            d.apply("lolです", list(&["lolです"]), None),
            list(&["lolです"])
        );
    }

    #[test]
    fn shortcuts_are_told_from_words() {
        let d = dict("じゅうしょ\t東京都千代田区1-1\t短縮よみ\nじゅうしょ\t住所\t名詞\n");
        assert!(d.is_shortcut("じゅうしょ", "東京都千代田区1-1"));
        assert!(!d.is_shortcut("じゅうしょ", "住所"));
        assert!(!d.is_shortcut("じゅうしょを", "東京都千代田区1-1"));
        assert_eq!(d.words("じゅうしょ"), list(&["東京都千代田区1-1", "住所"]));
    }
}
