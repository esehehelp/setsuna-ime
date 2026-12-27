//! A reading lexicon: (surface, reading) pairs with a cost each, to tell the
//! model's near-misses from conversions text uses. The model emits a
//! candidate char by char, so its list holds surfaces no dictionary has
//! (続頭 for ぞくとう, き今日 for きょう); `cost` reads a candidate against
//! its reading as a lattice of the lexicon's words, the kana, digits and
//! symbols spelled as typed, and other chars at a high cost, and gives the
//! cheapest path.
//!
//! The source is a text table,
//! `surface<TAB>reading<TAB>cost<TAB>class<TAB>segments<TAB>lid<TAB>rid`
//! (cost in nats, the reading in hiragana; segments ignored; a pair may have
//! a line for each of its forms), where lid and rid are the context ids of
//! the word's left and right ends, and a connection table, the cost in nats
//! of each (right id, the next word's left id) pair: the number of ids and
//! then a cost a line. Mozc's ids and connection costs, which the table's
//! source maps onto its own scale, are such: a word's cost then depends on
//! the word before it (書い before た, not 書き). A table's cost is -ln of
//! how often text uses the word, which already holds how often its part of
//! speech comes, so `build` keeps of a connection cost how much dearer the
//! word is after that right id than after the right ids text has (each as
//! often as the table's costs say): cost(r, l) + ln sum_r' p(r')
//! exp(-cost(r', l)), below 0 for a pair likelier than so. `build` compiles
//! them into the file the IME maps (`LEXICON1`), little-endian: a 64-byte
//! header (magic, version u32 = 3, keys u32, entries u32, key_bytes u32,
//! reading_bytes u32, ids u32, flags u32: bit 0 `partial`, zeros after) and
//! then, each padded to 8 bytes: key_off
//! u32[keys + 1] and key_blob u8[key_bytes] (the surfaces, UTF-8, ascending
//! by bytes), key_first u32[keys + 1] (each surface's entries), entry
//! u64[entries] (reading offset 32 bits, reading length 8, class 8, cost in
//! centinats 16), reading_blob u8[reading_bytes], by_reading u32[entries]
//! (the entries by reading, ascending by bytes, then by cost), context
//! u32[entries] (lid 16 bits, rid 16) and connection i16[ids * ids] (in
//! centinats, by right id then left id). Version 2 is the same without the
//! last two. Version 4 (`packed`, `build_packed`) holds the same in a
//! fraction of the bytes. The file is mapped, not read, so the processes
//! the IME runs in share one copy.
//!
//! `convert` goes the other way, as a dictionary IME does: the cheapest
//! sequences of the lexicon's words (and kana as typed) that read as a
//! reading, for the conversions the model does not find (大島村 for
//! おおしまむら, where it gave おおしま村).

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::reading_align::{is_kana, to_hira, voicings};
use anyhow::{bail, ensure, Context, Result};

mod packed;

/// What a candidate's score loses per nat of its lexicon cost, picked on the
/// distributed model's wiki_fresh_v2 conversions (Shiran-v2 s14000, its top
/// 20): EM1 74.73 -> 76.81 by the engine's score, 79.27 -> 79.95 with the
/// reranker at lambda 0.8; AJIMEE 72.0 -> 75.5 and 81.5 -> 83.0.
pub const WEIGHT: f32 = 0.4;
/// A candidate whose cost is this far above the cheapest of its list is
/// dropped, the engine's top and those it scores near it (`NEAR_TOP`) kept: 59% / 54% of the candidates of
/// wiki_fresh_v2 / AJIMEE go, and none of their golds.
pub const MARGIN: f32 = 10.0;
/// The lexicon's own conversions (`convert`) tried for the engine's list:
/// a conversion no more than `ADDED_OVER` dearer than the engine's cheapest
/// candidate is added, scored `ADDED_BELOW` under its top, for the lexicon's
/// cost and the reranker to place. Picked on wiki_fresh_v2 (Shiran-v2 s14000, the
/// reranker at lambda 0.8 over the top 20) with the connection costs: golds
/// in the list 4339 -> 4494, EM1 79.95 -> 81.57, by the engine's score and
/// the lexicon 76.81 -> 76.95; AJIMEE 183 -> 186, 83.0 -> 84.5, 75.5 ->
/// 74.5. Adding every conversion found more golds (4563, EM1 up to 82.29)
/// and left more of the lexicon's own misses in the list (about 8
/// candidates after the rerank against 4.9), so only the cheaper ones went
/// in at first (`ADDED_OVER` 0). That left out a word's homophones where it
/// costs more than the word (検収担当者 24.0 for けんしゅうたんとうしゃ, the
/// model giving 研修担当者 18.7), which the user then could not reach (user
/// 2026-10-28). Up to 8 dearer, over wiki_fresh_v2 with Shiran-v2 s7080 (the
/// reranker over the top 20): golds in the list 4528 -> 4592, EM1 82.09 ->
/// 82.17, 4.7 -> 6.6 candidates after the rerank (at 4: 4580, 82.19, 5.8);
/// AJIMEE with Bletilla-v0.1-small 189 -> 192, 86.5 -> 87.0, 5.8 -> 8.2 (at
/// 4 the same, 7.3); by the engine's score and the lexicon EM1 is the same.
pub const CONVERSIONS: usize = 10;
pub const ADDED_OVER: f32 = 8.0;
pub const ADDED_BELOW: f32 = 8.0;
pub const SPELLED_OVER: f32 = 2.5;
const SPELLED_REACH: usize = 3;
pub const PIECES_OVER: f32 = 2.0;
/// How much of the connection table's cost a path pays where one word
/// follows another: 0.5, 1 and 1.5 within 0.1 EM1 of each other on
/// wiki_fresh_v2, where the lexicon's top 10 conversions hold 225 of the 657
/// golds the engine's top 20 miss (192 without the connection costs).
pub const CONNECTION_WEIGHT: f32 = 1.0;
/// A prefix that ends the reading, which Mozc's connection costs do not
/// weigh (its end of sentence follows anything at 0): 神に各 for かみにかく
/// cost less than 紙に書く.
pub const PREFIX_LAST: f32 = 6.0;
/// The lexicon's words `word_candidates` lists for a reading of one word,
/// the chars of particle or okurigana it takes after the word, and how much
/// dearer than the cheapest a word may be (12: of ない's, 凪い in, 地震 out).
pub const WORDS: usize = 30;
pub const WORD_REST: usize = 3;
pub const WORD_MARGIN: f32 = 12.0;
/// Where the IME puts the words the model left out: after its first three
/// and the reading's kana forms (`kana_candidates`). Over wiki_fresh_v2's
/// golds cut into bunsetsu (21,842, each converted alone after the text
/// before it, as segment editing asks; Bletilla-v0.1-small), the gold is in
/// the segment's list 98.34% -> 98.90% and on its first page (9) 98.10%
/// -> 98.31% (98.10% with the words at the end of the list); AJIMEE's 999:
/// 98.40% -> 99.30%, first page 98.30% -> 99.00% (98.30%).
pub const WORDS_AT: usize = 5;
/// A reading of up to `CHAR_READING` kana lists up to `CHAR_WORDS` of the
/// lexicon's one-char words for it (`char_words`), however dear, after the
/// first page of the list (`CHAR_WORDS_AT`, the candidate window's 9): あ
/// listed 亜 亞 阿 有 在 合 and its kana, where a dictionary IME lists some
/// forty kanji.
pub const CHAR_READING: usize = 2;
pub const CHAR_WORDS: usize = 120;
pub const CHAR_WORDS_AT: usize = 9;
const MORE_WORDS_READING: usize = 3;
const MORE_WORDS: usize = 60;
const ONE_KANJI_READING: usize = 5;
const ONE_KANJI: usize = 40;

const MAGIC: &[u8; 8] = b"LEXICON1";
const VERSION: usize = 3;
const HEADER: usize = 64;
/// The header's flag of a lexicon of the commoner words only (`partial`).
const FLAG_PARTIAL: usize = 1;

/// One kanji (CJK unified ideographs, their extensions, compatibility ones).
fn one_kanji(s: &str) -> bool {
    let mut c = s.chars();
    match (c.next(), c.next()) {
        (Some(k), None) => matches!(k as u32,
            0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x3FFFF),
        _ => false,
    }
}
/// The context id of what has none: a kana, digit or symbol spelled as
/// typed, a word of a table without ids. It follows and precedes anything
/// at no cost.
const NO_ID: u16 = u16::MAX;
/// The context id of the start of the reading (Mozc's BOS/EOS).
const BOS: u16 = 0;
const FOLLOWERS: &[&str] = &["と", "が", "の", "は", "人", "時", "ます"];
const HARDLY_FOLLOWS: f32 = 1.0;
const LEFT_OPEN: f32 = 10.0;
const SIGN: &str = "きごう";
const LATEST_READINGS: usize = 4;
/// The longest surface (and reading) looked up, in chars.
const MAX_KEY_CHARS: usize = 24;
/// The surfaces of one reading `convert` tries, the cheapest.
const PER_READING: usize = 8;
/// The surfaces `convert` keeps at each reading position, and the right ids
/// (forms of the word it ends with) each.
const BEAM: usize = 8;
const FORMS: usize = 4;
const WORD_BEAM: usize = 24;
const WORD_PER_READING: usize = 16;
const WORD_POOL: usize = 4;
const DIVERSITY: f32 = 4.0;
const LONE_KANJI: f32 = 5.0;
pub const WORD_READING: usize = 12;
pub const ONE_WORD_READING: usize = 4;
pub const WORD_CONVERSIONS: usize = 15;
pub const WORDS_OVER: f32 = 13.0;
pub const PHRASES_OVER: f32 = 10.0;

/// A kana spelled as typed with no word of the lexicon over it.
pub const KANA_COST: f32 = 9.0;
/// A digit, Latin letter or symbol spelled as typed.
pub const TYPED_COST: f32 = 1.0;
/// A char that neither the lexicon nor the reading spells (a kanji of no
/// word, a Latin letter the reading does not have), per char; it may take
/// 1 to 4 reading chars.
pub const UNKNOWN_COST: f32 = 30.0;

enum Bytes {
    Mapped {
        map: memmap2::Mmap,
        file: std::fs::File,
    },
    Owned(Vec<u8>),
}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Mapped { map, .. } => map,
            Bytes::Owned(v) => v,
        }
    }
}

/// One reading of a surface, in one of its forms.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry<'a> {
    pub reading: Cow<'a, str>,
    pub cost: f32,
    pub class: u8,
    /// The context ids of its left and right ends (`NO_ID` for none).
    pub lid: u16,
    pub rid: u16,
}

impl Entry<'_> {
    /// What the word costs more when it ends the reading (`last`): a
    /// prefix, `PREFIX_LAST`.
    fn ending(&self, last: bool) -> f32 {
        ending(self.class, last)
    }
}

#[derive(Clone)]
struct Arrival {
    cost: f32,
    hash: u64,
    text: usize,
    piece: usize,
    rid: u16,
}

struct Text {
    text: String,
    hash: u64,
    shift: u64,
}

impl Default for Text {
    fn default() -> Self {
        Self::new("")
    }
}

impl Text {
    const BASE: u64 = 0x9E37_79B9_7F4A_7C15;

    fn new(text: &str) -> Self {
        let (hash, shift) = text.bytes().fold((0u64, 1u64), |(hash, shift), b| {
            (
                hash.wrapping_mul(Self::BASE).wrapping_add(u64::from(b) + 1),
                shift.wrapping_mul(Self::BASE),
            )
        });
        Self {
            text: text.to_string(),
            hash,
            shift,
        }
    }

    fn hash_with(&self, piece: &Text) -> u64 {
        self.hash.wrapping_mul(piece.shift).wrapping_add(piece.hash)
    }

    fn followed_by(&self, piece: &Text) -> Self {
        let mut text = String::with_capacity(self.text.len() + piece.text.len());
        text.push_str(&self.text);
        text.push_str(&piece.text);
        Self {
            text,
            hash: self.hash_with(piece),
            shift: self.shift.wrapping_mul(piece.shift),
        }
    }
}

static NEXT_LEXICON_ID: AtomicU64 = AtomicU64::new(1);

pub struct Lexicon {
    id: u64,
    bytes: Bytes,
    keys: usize,
    entries: usize,
    /// The context ids the connection table has (0: none).
    ids: usize,
    /// It holds the commoner words only (`build_partial`).
    partial: bool,
    /// Byte offsets of key_off, key_blob, key_first, entry, reading_blob,
    /// by_reading, context, connection.
    at: [usize; 8],
    /// A version 4 file's sections (`at` unused).
    packed: Option<packed::Packed>,
    latest: Mutex<Vec<Arc<ReadingWords>>>,
    followers: OnceLock<Vec<u16>>,
}

impl std::fmt::Debug for Lexicon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lexicon")
            .field("entries", &self.entries)
            .finish_non_exhaustive()
    }
}

/// The coarse parts of speech of the table's class column, by index.
pub const CLASSES: [&str; 17] = [
    "other", "noun", "propn", "verb", "adj", "adjn", "adv", "adnom", "conj", "intj", "part", "aux",
    "pref", "suff", "sym", "verbta", "verbda",
];

pub(crate) fn class_name(class: u8) -> &'static str {
    CLASSES.get(usize::from(class)).copied().unwrap_or_default()
}
/// The class of a prefix.
const PREFIX: usize = 12;
const KNOWN_WORD: f32 = 14.0;
const COUNTERS_AMONG: usize = 12;
const KNOWN_WORD_KANA: usize = 3;
const KNOWN_WORD_ALONE_KANA: usize = 2;
const AFTER_A_KNOWN_WORD: &[&str] = &[
    "が", "を", "は", "に", "で", "と", "も", "の", "へ", "か", "ね", "よ", "から", "まで", "けど",
    "ので", "のは", "なら", "とき",
];

fn pad8(n: usize) -> usize {
    n.div_ceil(8) * 8
}

impl Lexicon {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with(path, crate::config::cache_dir().as_deref())
    }

    fn open_with(path: &Path, cache: Option<&Path>) -> Result<Self> {
        let file =
            crate::data_file::open(path).with_context(|| format!("open {}", path.display()))?;
        if crate::data_file::may_change(path) {
            let bytes = crate::data_file::read_all(&file)
                .with_context(|| format!("read {}", path.display()))?;
            return Self::from_bytes(Bytes::Owned(bytes));
        }
        let mark = cache.and_then(|cache| {
            crate::data_file::mark(cache, "lexicon", packed::CHECKS, path, &file)
        });
        let sound = mark.as_deref().is_some_and(Path::exists);
        // SAFETY: the lexicon is a read-only data file the IME installs; it
        // is not written while mapped.
        let map = unsafe { memmap2::Mmap::map(&file) }
            .with_context(|| format!("map {}", path.display()))?;
        let lexicon = Self::from_checked(Bytes::Mapped { map, file }, sound)?;
        if let Some(mark) = mark.filter(|_| !sound) {
            crate::data_file::leave(&mark);
        }
        Ok(lexicon)
    }

    fn warm(&self) {
        if let Bytes::Mapped { file, .. } = &self.bytes {
            crate::data_file::warm(file);
        }
    }

    fn from_bytes(bytes: Bytes) -> Result<Self> {
        Self::from_checked(bytes, false)
    }

    fn from_checked(bytes: Bytes, sound: bool) -> Result<Self> {
        ensure!(
            bytes.len() >= HEADER && &bytes[..8] == MAGIC,
            "not a lexicon"
        );
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        let version = u32_at(8);
        ensure!(
            version == 2 || version == VERSION || version == packed::VERSION,
            "lexicon version {version} (this IME reads 2, {VERSION} and {})",
            packed::VERSION
        );
        let id = NEXT_LEXICON_ID.fetch_add(1, Ordering::Relaxed);
        if version == packed::VERSION {
            let p = packed::Packed::open(&bytes, sound)?;
            return Ok(Self {
                id,
                keys: p.keys(),
                entries: p.len(),
                ids: p.ids(),
                partial: u32_at(28) & FLAG_PARTIAL != 0,
                at: [0; 8],
                packed: Some(p),
                bytes,
                latest: Default::default(),
                followers: OnceLock::new(),
            });
        }
        let (keys, entries, key_bytes, reading_bytes) =
            (u32_at(12), u32_at(16), u32_at(20), u32_at(24));
        let ids = if version == 2 { 0 } else { u32_at(28) };
        let partial = u32_at(32) & FLAG_PARTIAL != 0;
        let mut sizes = vec![
            4 * (keys + 1),
            key_bytes,
            4 * (keys + 1),
            8 * entries,
            reading_bytes,
            4 * entries,
        ];
        if version == VERSION {
            sizes.extend([4 * entries, 2 * ids * ids]);
        }
        let mut at = [0usize; 8];
        let mut o = HEADER;
        for (k, s) in sizes.iter().enumerate() {
            at[k] = o;
            o += pad8(*s);
        }
        ensure!(bytes.len() >= o, "lexicon truncated");
        Ok(Self {
            id,
            bytes,
            keys,
            entries,
            ids,
            partial,
            at,
            packed: None,
            latest: Default::default(),
            followers: OnceLock::new(),
        })
    }

    /// Monotonic identifier unique to this loaded `Lexicon` instance (safe as a cache key without pointer ABA).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether the lexicon holds the commoner words only (`build_partial`):
    /// a candidate it reads at a high cost, or not at all, may well be
    /// right, so the IME takes its words but neither ranks nor drops the
    /// engine's candidates by it.
    pub fn partial(&self) -> bool {
        self.partial
    }

    /// The cost of a word with left id `lid` after one with right id `rid`.
    fn connection(&self, rid: u16, lid: u16) -> f32 {
        let (r, l) = (rid as usize, lid as usize);
        if rid == BOS || r >= self.ids || l >= self.ids {
            return 0.0;
        }
        if let Some(p) = &self.packed {
            return p.connection(&self.bytes, r, l) / 100.0 * CONNECTION_WEIGHT;
        }
        let o = self.at[7] + 2 * (r * self.ids + l);
        let c = i16::from_le_bytes(self.bytes[o..o + 2].try_into().unwrap());
        f32::from(c) / 100.0 * CONNECTION_WEIGHT
    }

    pub fn len(&self) -> usize {
        self.entries
    }

    pub fn is_empty(&self) -> bool {
        self.entries == 0
    }

    fn u32_in(&self, sec: usize, i: usize) -> usize {
        let o = self.at[sec] + 4 * i;
        u32::from_le_bytes(self.bytes[o..o + 4].try_into().unwrap()) as usize
    }

    fn key(&self, i: usize) -> &[u8] {
        let (a, b) = (self.u32_in(0, i), self.u32_in(0, i + 1));
        &self.bytes[self.at[1] + a..self.at[1] + b]
    }

    fn entry(&self, i: usize) -> Entry<'_> {
        let o = self.at[3] + 8 * i;
        let v = u64::from_le_bytes(self.bytes[o..o + 8].try_into().unwrap());
        let (off, len) = ((v >> 32) as usize, ((v >> 24) & 0xFF) as usize);
        let start = self.at[4] + off;
        let (lid, rid) = if self.ids == 0 {
            (NO_ID, NO_ID)
        } else {
            let o = self.at[6] + 4 * i;
            let ids = u32::from_le_bytes(self.bytes[o..o + 4].try_into().unwrap());
            ((ids >> 16) as u16, ids as u16)
        };
        Entry {
            // the blob holds what `build` wrote from a &str
            reading: Cow::Borrowed(
                std::str::from_utf8(&self.bytes[start..start + len]).unwrap_or(""),
            ),
            class: ((v >> 16) & 0xFF) as u8,
            cost: (v & 0xFFFF) as f32 / 100.0,
            lid,
            rid,
        }
    }

    fn reading_of(&self, i: usize) -> &[u8] {
        let o = self.at[3] + 8 * i;
        let v = u64::from_le_bytes(self.bytes[o..o + 8].try_into().unwrap());
        let (off, len) = ((v >> 32) as usize, ((v >> 24) & 0xFF) as usize);
        &self.bytes[self.at[4] + off..self.at[4] + off + len]
    }

    /// The surface entry `i` is of.
    fn surface_of(&self, i: usize) -> &str {
        // the last key whose first entry is not after `i`
        let (mut lo, mut hi) = (0, self.keys);
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if self.u32_in(2, mid) <= i {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        std::str::from_utf8(self.key(lo)).unwrap_or("")
    }

    /// The first key in `lo..hi` not below `probe`.
    fn lower_bound(&self, mut lo: usize, mut hi: usize, probe: &[u8]) -> usize {
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.key(mid) < probe {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    pub fn for_each_entry<'a>(&'a self, mut f: impl FnMut(&'a str, Entry<'a>)) -> Result<()> {
        ensure!(self.packed.is_none(), "a packed lexicon is not read out");
        for k in 0..self.keys {
            let surface = std::str::from_utf8(self.key(k)).context("surface")?;
            for e in self.u32_in(2, k)..self.u32_in(2, k + 1) {
                f(surface, self.entry(e));
            }
        }
        Ok(())
    }

    pub fn connection_table(&self) -> Result<(usize, Vec<f32>)> {
        ensure!(self.packed.is_none(), "a packed lexicon is not read out");
        let n = self.ids;
        let mut out = Vec::with_capacity(n * n);
        for r in 0..n {
            for l in 0..n {
                let o = self.at[7] + 2 * (r * n + l);
                let c = i16::from_le_bytes(self.bytes[o..o + 2].try_into().unwrap());
                out.push(f32::from(c) / 100.0);
            }
        }
        Ok((n, out))
    }

    pub fn starts_with_an_act(&self, text: &str) -> bool {
        let mut acts: Vec<u16> = Vec::new();
        for (act, reading) in [("計算", "けいさん"), ("変換", "へんかん")] {
            self.prefixes(act, |len, e| {
                if len == act.len() && e.reading == reading && e.lid != NO_ID {
                    acts.push(e.lid);
                }
            });
        }
        let mut found = false;
        self.prefixes(text, |len, e| {
            let word = &text[..len];
            found |= acts.contains(&e.lid)
                && word.chars().count() >= 2
                && word.chars().all(crate::reading_align::is_kanji);
        });
        found
    }

    fn cheapest(&self, word: &str, reading: Option<&str>) -> Option<(f32, u16)> {
        let mut best: Option<(f32, u16)> = None;
        self.prefixes(word, |len, e| {
            if len == word.len()
                && e.lid != NO_ID
                && reading.is_none_or(|r| r == e.reading)
                && best.is_none_or(|(cost, _)| e.cost < cost)
            {
                best = Some((e.cost, e.lid));
            }
        });
        best
    }

    pub fn ends_in_a_loanword_begun(&self, text: &str) -> bool {
        let start = text
            .char_indices()
            .rev()
            .take_while(|(_, c)| matches!(c, 'ァ'..='ー'))
            .last()
            .map_or(text.len(), |(i, _)| i);
        let said = &text[start..];
        said.chars().nth(1).is_some() && self.begins_a_word(said, USUAL_LOANWORD)
    }

    pub fn is_of_class(&self, word: &str, class: &str) -> bool {
        self.get(word)
            .iter()
            .any(|e| CLASSES.get(usize::from(e.class)) == Some(&class))
    }

    pub fn is_what_one_does(&self, word: &str) -> bool {
        self.starts_with_an_act(word)
            && self
                .cheapest(word, None)
                .is_some_and(|(cost, _)| cost <= RARE_ACT)
    }

    pub fn is_nothing_one_does(&self, word: &str) -> bool {
        self.cheapest(word, None).is_some_and(|(_, class)| {
            [("効果", "こうか"), ("可能", "かのう"), ("以上", "いじょう")]
                .into_iter()
                .filter_map(|(w, r)| self.cheapest(w, Some(r)))
                .any(|(_, c)| c == class)
        })
    }

    pub fn is_a_counter(&self, word: &str, reading: &str) -> bool {
        let counter = |e: &Entry<'_>| class_name(e.class) == "suff";
        let ids: Vec<u16> = self
            .get("匹")
            .iter()
            .filter(|e| counter(e))
            .map(|e| e.lid)
            .collect();
        self.get(word)
            .iter()
            .any(|e| counter(e) && e.reading == reading && ids.contains(&e.lid))
    }

    pub fn counts_things(&self, reading: &str) -> bool {
        self.words(reading, COUNTERS_AMONG)
            .iter()
            .any(|(word, _)| self.is_a_counter(word, reading))
    }

    pub fn is_no_ending(&self, kana: &str) -> bool {
        !self
            .get(kana)
            .iter()
            .any(|e| matches!(class_name(e.class), "part" | "aux" | "suff"))
    }

    fn begins_a_word(&self, start: &str, below: f32) -> bool {
        if let Some(p) = &self.packed {
            return p.begins(&self.bytes, start, below);
        }
        (self.lower_bound(0, self.keys, start.as_bytes())..self.keys)
            .take_while(|&k| self.key(k).starts_with(start.as_bytes()))
            .filter(|&k| self.key(k).len() > start.len())
            .any(|k| (self.u32_in(2, k)..self.u32_in(2, k + 1)).any(|e| self.entry(e).cost < below))
    }

    fn converts_below(&self, reading: &str, below: f32) -> bool {
        self.convert(reading, 1)
            .first()
            .is_some_and(|(_, cost)| *cost < below)
    }

    fn begins_a_loanword(&self, kana: &str) -> bool {
        let said = crate::kana_candidates::to_katakana(kana);
        let begun = match said.chars().count() {
            0..=2 => return false,
            3 if self.converts_below(kana.trim_end_matches('ー'), SHORT_LOANWORD_BEGUN) => {
                return false;
            }
            3 => SHORT_LOANWORD_BEGUN,
            _ => LOANWORD_BEGUN,
        };
        if self.begins_a_word(&said, begun) {
            return true;
        }
        said.char_indices().skip(3).any(|(at, c)| {
            let (first, rest) = said.split_at(at);
            c != 'ー'
                && rest.chars().count() >= 2
                && self.get(first).iter().any(|e| e.cost < USUAL_LOANWORD)
                && self.begins_a_word(rest, USUAL_LOANWORD)
        })
    }

    pub fn is_a_drawn_out_word(&self, kana: &str) -> bool {
        let loanword = |(word, cost): &(String, f32)| {
            word.chars().all(|c| matches!(c, 'ァ'..='ヺ' | 'ー'))
                && (*cost < RARE_LOANWORD || !kana.ends_with('ー'))
        };
        if self.partial || self.words(kana, DRAWN_OUT_WORDS).iter().any(loanword) {
            return false;
        }
        if kana.ends_with('ー') && self.begins_a_loanword(kana) {
            return false;
        }
        let mut long = String::with_capacity(kana.len());
        let mut vowel = None;
        for c in kana.chars() {
            if c == 'ー' {
                long.extend(vowel);
            } else {
                long.push(c);
                vowel = lengthened_by(c);
            }
        }
        let cost = |reading: &str| self.convert(reading, 1).first().map(|(_, cost)| *cost);
        let short = cost(&kana.replace('ー', ""));
        let plain = short.into_iter().chain(cost(&long)).reduce(f32::min);
        match (plain, cost(kana)) {
            (Some(plain), Some(drawn)) => plain <= PLAIN_WORD && drawn - plain >= DRAWN_OUT_OVER,
            _ => false,
        }
    }

    pub fn prefixes<'a>(&'a self, text: &str, mut f: impl FnMut(usize, Entry<'a>)) {
        if let Some(p) = &self.packed {
            p.prefixes(&self.bytes, text, MAX_KEY_CHARS, |len, e| f(len, e));
            return;
        }
        let (mut lo, mut hi) = (0, self.keys);
        for (n, (i, c)) in text.char_indices().enumerate() {
            if n == MAX_KEY_CHARS || lo == hi {
                break;
            }
            let prefix = &text.as_bytes()[..i + c.len_utf8()];
            lo = self.lower_bound(lo, hi, prefix);
            // the keys that start with `prefix` end before its last byte + 1
            let mut upper = prefix.to_vec();
            *upper.last_mut().unwrap() += 1;
            hi = self.lower_bound(lo, hi, &upper);
            if lo < hi && self.key(lo) == prefix {
                for e in self.u32_in(2, lo)..self.u32_in(2, lo + 1) {
                    f(prefix.len(), self.entry(e));
                }
            }
        }
    }

    /// Every reading of the lexicon that `text` starts with, as its length
    /// in bytes and the surfaces read so with their entries, shortest first,
    /// each reading's cheapest first.
    pub fn reading_prefixes<'a>(&'a self, text: &str, f: impl FnMut(usize, &str, Entry<'a>)) {
        self.reading_prefixes_of(text, MAX_KEY_CHARS, f);
    }

    fn reading_prefixes_of<'a>(
        &'a self,
        text: &str,
        max: usize,
        mut found: impl FnMut(usize, &str, Entry<'a>),
    ) -> Option<usize> {
        let mut f = |len: usize, surface: &str, e: Entry<'a>| {
            if len != SIGN.len() || !text.starts_with(SIGN) || !is_a_sign(surface) {
                found(len, surface, e);
            }
        };
        if let Some(p) = &self.packed {
            return p.reading_prefixes(&self.bytes, text, max, |len, s, e| f(len, s, e));
        }
        let at = |k: usize| self.u32_in(5, k);
        let lower = |mut lo: usize, mut hi: usize, probe: &[u8]| {
            while lo < hi {
                let mid = (lo + hi) / 2;
                if self.reading_of(at(mid)) < probe {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        let (mut lo, mut hi) = (0, self.entries);
        for (n, (i, c)) in text.char_indices().enumerate() {
            if n == max || lo == hi {
                return Some(i);
            }
            let prefix = &text.as_bytes()[..i + c.len_utf8()];
            lo = lower(lo, hi, prefix);
            let mut upper = prefix.to_vec();
            *upper.last_mut().unwrap() += 1;
            hi = lower(lo, hi, &upper);
            let mut k = lo;
            while k < hi && self.reading_of(at(k)) == prefix {
                let e = at(k);
                f(prefix.len(), self.surface_of(e), self.entry(e));
                k += 1;
            }
        }
        None
    }

    /// Up to `n` conversions of `reading` (hiragana, as typed) by the
    /// lexicon alone, cheapest first, with their costs: sequences of its
    /// words (each reading's `PER_READING` cheapest surfaces, in each of
    /// their forms), kana as typed (`KANA_COST`) and digits, letters and
    /// symbols as typed (`TYPED_COST`), with the connection costs between
    /// them, `BEAM` paths kept at each reading position.
    pub fn convert(&self, reading: &str, n: usize) -> Vec<(String, f32)> {
        self.lattice(reading, n, false, BEAM, PER_READING)
    }

    pub fn convert_words(&self, reading: &str, n: usize) -> Vec<(String, f32, f32)> {
        let latin = reading.chars().any(|c| c.is_ascii_alphabetic());
        let found: Vec<(String, f32)> = self
            .lattice(reading, n * WORD_POOL, true, WORD_BEAM, WORD_PER_READING)
            .into_iter()
            .filter(|(s, _)| latin || !s.chars().any(|c| c.is_ascii_alphabetic()))
            .collect();
        let Some(top) = found.first().map(|(s, _)| s.clone()) else {
            return Vec::new();
        };
        let kana = |s: &str| {
            let hira = s.chars().filter(|&c| ('ぁ'..='ゖ').contains(&c)).count();
            let kata = s.chars().filter(|&c| ('ァ'..='ヺ').contains(&c)).count();
            (hira, kata)
        };
        let (hira, kata) = kana(&top);
        let shape = |s: &str| self.compound_shape(s, reading).map(|(_, p, b)| (p, b));
        let (most, broken) = shape(&top).map_or((1, 0), |(p, b)| (p.max(1), b));
        let found = found
            .into_iter()
            .filter(|(s, _)| {
                let (h, k) = kana(s);
                h <= hira && k <= kata && shape(s).is_some_and(|(p, b)| p <= most && b <= broken)
            })
            .collect();
        diversify(found, n)
    }

    fn lattice(
        &self,
        reading: &str,
        n: usize,
        words_only: bool,
        beam: usize,
        per_reading: usize,
    ) -> Vec<(String, f32)> {
        let r: Vec<(usize, char)> = reading.char_indices().collect();
        let m = r.len();
        let byte = |j: usize| r.get(j).map_or(reading.len(), |&(b, _)| b);
        let known = self.reading_words(reading);
        let mut texts: Vec<Text> = vec![Text::default()];
        let mut pieces: Vec<Text> = vec![Text::default()];
        let mut paths: Vec<Vec<Arrival>> = vec![Vec::new(); m + 1];
        paths[0].push(Arrival {
            cost: 0.0,
            hash: 0,
            text: 0,
            piece: 0,
            rid: BOS,
        });
        for j in 0..m {
            if paths[j].is_empty() {
                continue;
            }
            // the `BEAM` cheapest surfaces, each ending in its `FORMS`
            // cheapest right ids
            let mut arrived = std::mem::take(&mut paths[j]);
            arrived.sort_by(|a, b| a.cost.total_cmp(&b.cost));
            let mut kept: Vec<(usize, Vec<u16>)> = Vec::new();
            let mut here: Vec<(f32, usize, u16)> = Vec::new();
            for p in &arrived {
                let (before, piece) = (&texts[p.text], &pieces[p.piece]);
                let same = |t: &Text| {
                    t.hash == p.hash
                        && t.text
                            .strip_prefix(before.text.as_str())
                            .is_some_and(|rest| rest == piece.text)
                };
                let full = kept.len() == beam;
                match kept.iter_mut().find(|(t, _)| same(&texts[*t])) {
                    Some((t, rids)) if rids.len() < FORMS && !rids.contains(&p.rid) => {
                        rids.push(p.rid);
                        here.push((p.cost, *t, p.rid));
                    }
                    None if !full => {
                        let whole = before.followed_by(piece);
                        kept.push((texts.len(), vec![p.rid]));
                        here.push((p.cost, texts.len(), p.rid));
                        texts.push(whole);
                    }
                    _ => {}
                }
            }
            // (to, surface, cost, lid, rid)
            let mut steps: Vec<(usize, usize, f32, u16, u16)> = Vec::new();
            let mut per: (usize, Vec<&str>) = (usize::MAX, Vec::new());
            for e in known.at[j].iter().filter(|e| e.chars <= MAX_KEY_CHARS) {
                let (chars, surface) = (e.chars, known.surface(e));
                // each reading's cheapest few surfaces
                if per.0 != chars {
                    per = (chars, Vec::new());
                }
                if !per.1.contains(&surface) {
                    if per.1.len() == per_reading {
                        continue;
                    }
                    per.1.push(surface);
                }
                let last = j + chars == m;
                let lone = words_only
                    && chars < m
                    && match CLASSES.get(usize::from(e.class)).copied() {
                        Some("noun" | "propn") => true,
                        Some("suff") => j == 0,
                        Some("pref") => last,
                        _ => false,
                    }
                    && {
                        let mut it = surface.chars();
                        matches!((it.next(), it.next()), (Some(k), None) if crate::reading_align::is_kanji(k))
                    };
                pieces.push(Text::new(surface));
                steps.push((
                    j + chars,
                    pieces.len() - 1,
                    e.cost + ending(e.class, last) + if lone { LONE_KANJI } else { 0.0 },
                    e.lid,
                    e.rid,
                ));
            }
            let c = r[j].1;
            if !(words_only && is_kana(c)) {
                let typed = if is_kana(c) { KANA_COST } else { TYPED_COST };
                pieces.push(Text::new(&reading[byte(j)..byte(j + 1)]));
                steps.push((j + 1, pieces.len() - 1, typed, NO_ID, NO_ID));
            }
            let mut joins: Vec<(u16, Vec<f32>)> = Vec::new();
            for &(cost, text, rid) in &here {
                let at = joins.iter().position(|(r, _)| *r == rid);
                let at = at.unwrap_or_else(|| {
                    let from = steps.iter().map(|s| self.connection(rid, s.3));
                    joins.push((rid, from.collect()));
                    joins.len() - 1
                });
                for (&(to, piece, c, _, next), join) in steps.iter().zip(&joins[at].1) {
                    paths[to].push(Arrival {
                        cost: cost + join + c,
                        hash: texts[text].hash_with(&pieces[piece]),
                        text,
                        piece,
                        rid: next,
                    });
                }
            }
        }
        let mut done: Vec<(f32, String)> = std::mem::take(&mut paths[m])
            .iter()
            .map(|p| (p.cost, texts[p.text].followed_by(&pieces[p.piece]).text))
            .collect();
        done.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut out: Vec<(String, f32)> = Vec::new();
        for (cost, surface) in done {
            if out.len() == n {
                break;
            }
            if !out.iter().any(|(s, _)| *s == surface) {
                out.push((surface, cost));
            }
        }
        out
    }

    /// Up to `n` of the lexicon's surfaces read `reading` whole, cheapest
    /// first, with their costs.
    pub fn words(&self, reading: &str, n: usize) -> Vec<(String, f32)> {
        let mut out: Vec<(String, f32)> = Vec::new();
        self.reading_prefixes(reading, |len, surface, e| {
            if len == reading.len() && out.len() < n && !out.iter().any(|(s, _)| s == surface) {
                out.push((surface.to_string(), e.cost));
            }
        });
        out
    }

    pub fn has_word(&self, reading: &str) -> bool {
        match &self.packed {
            _ if reading.is_empty() || reading.chars().count() > MAX_KEY_CHARS => false,
            Some(p) if reading != SIGN => p.has_reading(&self.bytes, reading),
            _ => {
                let mut found = false;
                self.reading_prefixes(reading, |len, _, _| found |= len == reading.len());
                found
            }
        }
    }

    pub fn is_a_known_word(&self, reading: &str) -> bool {
        let mut ends: Vec<usize> = Vec::new();
        self.reading_prefixes(reading, |len, _, e| {
            let content = matches!(
                CLASSES.get(usize::from(e.class)).copied(),
                Some("noun" | "propn" | "verb" | "adj" | "adjn" | "adv")
            );
            if content && e.cost <= KNOWN_WORD && !ends.contains(&len) {
                ends.push(len);
            }
        });
        ends.into_iter().any(|len| {
            let kana = reading[..len].chars().count();
            if len == reading.len() {
                kana >= KNOWN_WORD_ALONE_KANA
            } else {
                kana >= KNOWN_WORD_KANA && AFTER_A_KNOWN_WORD.contains(&&reading[len..])
            }
        })
    }

    /// The words a dictionary IME lists for a reading of one word, maybe
    /// with a particle or okurigana after it (けんしゅうを, なんい？): up to
    /// `WORDS` of the lexicon's surfaces read as the longest start of the
    /// reading that is a word of it (a noun, verb, ...: not a particle or an
    /// affix, unless it is the whole reading), each followed by the rest as
    /// typed, `WORD_REST` chars at most (kana or punctuation, not starting
    /// with a small kana, ん or ー: 見込みっと for みこみっと) and no more than
    /// the word's, those costing `WORD_MARGIN` more than the cheapest left
    /// out (地震 for ない). Empty for a longer reading: a sentence's list is
    /// the model's.
    pub fn word_candidates(&self, reading: &str) -> Vec<(String, f32)> {
        let m = reading.chars().count();
        let mut ends: Vec<usize> = Vec::new();
        self.reading_prefixes(reading, |len, _, e| {
            let whole = len == reading.len();
            let content = !matches!(
                CLASSES.get(usize::from(e.class)).copied(),
                Some("part" | "aux" | "suff" | "pref" | "sym")
            );
            if (whole || content) && !ends.contains(&len) {
                ends.push(len);
            }
        });
        let Some(&longest) = ends.iter().max() else {
            return Vec::new();
        };
        let fits = |len: usize| {
            let rest = &reading[len..];
            let rest_chars = rest.chars().count();
            let leans = rest
                .chars()
                .next()
                .is_some_and(|c| "ぁぃぅぇぉっゃゅょゎんー".contains(c));
            let typed = rest_chars <= WORD_REST
                && rest_chars <= m - rest_chars
                && !leans
                && rest
                    .chars()
                    .all(|c| is_kana(c) || (!c.is_alphanumeric() && !c.is_whitespace()));
            typed
                && (len == longest
                    || reading[..len].chars().count() > 1 && self.function_words(rest))
        };
        let mut out: Vec<(String, f32)> = Vec::new();
        let mut words: Vec<(String, usize)> = Vec::new();
        for &len in ends.iter().filter(|&&len| fits(len)) {
            let rest = &reading[len..];
            let tails_ok = rest.is_empty() || self.function_words(rest);
            let tails = if tails_ok {
                self.tails_of(rest)
            } else {
                Vec::new()
            };
            for (s, c) in self.words(&reading[..len], WORDS) {
                if s.chars().any(|c| matches!(c, '\u{1B000}'..='\u{1B16F}')) {
                    continue;
                }
                let text = format!("{s}{rest}");
                let cost = if rest.is_empty() {
                    c
                } else if tails_ok {
                    let head = &reading[..len];
                    let mut best = f32::INFINITY;
                    for e in self.get(&s).iter().filter(|e| e.reading == head) {
                        let class = CLASSES
                            .get(usize::from(e.class))
                            .copied()
                            .unwrap_or("other");
                        if let Some(tail) = self.function_cost(e.rid, (class, head), rest, &tails) {
                            let c = self.connection(BOS, e.lid) + e.cost + e.ending(false) + tail;
                            best = best.min(c);
                        }
                    }
                    best
                } else {
                    self.cost(&text, reading).unwrap_or(f32::INFINITY)
                };
                if !cost.is_finite() {
                    continue;
                }
                match out.iter().position(|(t, _)| *t == text) {
                    Some(i) if out[i].1 <= cost => {}
                    Some(i) => {
                        out[i].1 = cost;
                        words[i] = (s, rest.len());
                    }
                    None => {
                        out.push((text, cost));
                        words.push((s, rest.len()));
                    }
                }
            }
        }
        let kana = |w: &str| w.chars().filter(|c| matches!(c, 'ぁ'..='ゖ')).count();
        let kanji = |w: &str| w.chars().any(crate::reading_align::is_kanji);
        let kana_before_kanji = |w: &str| {
            w.chars().next().is_some_and(|c| matches!(c, 'ぁ'..='ゖ'))
                && w.chars()
                    .find(|&c| !matches!(c, 'ぁ'..='ゖ'))
                    .is_some_and(crate::reading_align::is_kanji)
        };
        let spelled_in_kanji = |i: usize| {
            let (w, rest) = &words[i];
            kana_before_kanji(w)
                && out.iter().zip(&words).any(|((_, c), (v, r))| {
                    r == rest && *c < out[i].1 && kanji(v) && kana(v) < kana(w)
                })
        };
        let keep: Vec<bool> = (0..out.len()).map(|i| !spelled_in_kanji(i)).collect();
        let mut k = keep.iter();
        out.retain(|_| *k.next().unwrap_or(&true));
        out.sort_by(|a, b| a.1.total_cmp(&b.1));
        let floor = out.first().map_or(0.0, |w| w.1) + WORD_MARGIN;
        out.retain(|w| w.1 <= floor);
        out.truncate(WORDS);
        out
    }

    fn tails_of(&self, text: &str) -> Vec<Tail> {
        let n = text.len();
        let mut tails = Vec::new();
        for at in (0..n).filter(|&at| text.is_char_boundary(at)) {
            self.reading_prefixes(&text[at..], |len, surface, e| {
                let class = CLASSES
                    .get(usize::from(e.class))
                    .copied()
                    .unwrap_or("other");
                let suru = class == "verb" && suru(surface);
                if surface == &text[at..at + len] && (matches!(class, "part" | "aux") || suru) {
                    tails.push(Tail {
                        at,
                        len,
                        class,
                        suru,
                        lid: e.lid,
                        rid: e.rid,
                        cost: e.cost + e.ending(at + len == n),
                    });
                }
            });
        }
        tails
    }

    fn function_cost(
        &self,
        rid: u16,
        after: (&str, &str),
        text: &str,
        tails: &[Tail],
    ) -> Option<f32> {
        let n = text.len();
        let mut best: Vec<Vec<(u16, f32)>> = vec![Vec::new(); n + 1];
        best[0].push((rid, 0.0));
        let relax =
            |v: &mut Vec<(u16, f32)>, rid: u16, c: f32| match v.iter_mut().find(|x| x.0 == rid) {
                Some(x) => x.1 = x.1.min(c),
                None => v.push((rid, c)),
            };
        for at in 0..n {
            if best[at].is_empty() || !text.is_char_boundary(at) {
                continue;
            }
            let here = std::mem::take(&mut best[at]);
            if let Some(c) = text[at..].chars().next().filter(|c| !c.is_alphanumeric()) {
                let plain = here.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
                relax(&mut best[at + c.len_utf8()], NO_ID, plain + TYPED_COST);
            }
            for t in tails.iter().filter(|t| t.at == at) {
                let surface = &text[at..at + t.len];
                let follows = !t.suru
                    || at == 0 && !matches!(after.0, "verb" | "verbta" | "verbda" | "adj" | "aux");
                if follows && (at > 0 || t.suru || attaches(after, surface, t.class)) {
                    let c = here
                        .iter()
                        .map(|&(r, c)| c + self.connection(r, t.lid))
                        .fold(f32::INFINITY, f32::min);
                    relax(&mut best[at + t.len], t.rid, c + t.cost);
                }
            }
        }
        best[n]
            .iter()
            .map(|x| x.1)
            .fold(None, |a: Option<f32>, c| Some(a.map_or(c, |a| a.min(c))))
    }

    fn function_words(&self, text: &str) -> bool {
        if text.is_empty() {
            return false;
        }
        let mut reach = vec![false; text.len() + 1];
        reach[0] = true;
        for at in 0..text.len() {
            if !reach[at] || !text.is_char_boundary(at) {
                continue;
            }
            if text[at..]
                .chars()
                .next()
                .is_some_and(|c| !c.is_alphanumeric())
            {
                let next = at + text[at..].chars().next().map_or(0, char::len_utf8);
                reach[next] = true;
            }
            self.reading_prefixes(&text[at..], |len, surface, e| {
                let class = CLASSES.get(usize::from(e.class)).copied();
                if matches!(class, Some("part" | "aux"))
                    || at == 0 && class == Some("verb") && suru(surface)
                {
                    reach[at + len] = true;
                }
            });
        }
        reach[text.len()]
    }

    /// The one-char words of a reading of one or two kana (`CHAR_READING`),
    /// as a dictionary IME lists them: up to `CHAR_WORDS` of the lexicon's
    /// surfaces of one char that is a kanji (whatever its class), read as
    /// the whole reading, cheapest first, however dear (亜 亞 啞 痾 在 婀 有
    /// 合 吾 唖 我 阿 for あ, where `word_candidates` keeps those up to
    /// `WORD_MARGIN` over the cheapest). Empty for a longer reading.
    pub fn char_words(&self, reading: &str) -> Vec<(String, f32)> {
        let m = morae(reading);
        if m == 0 || m > CHAR_READING || !reading.chars().all(is_kana) {
            return Vec::new();
        }
        let mut out: Vec<(String, f32)> = Vec::new();
        self.reading_prefixes(reading, |len, surface, e| {
            let mut chars = surface.chars();
            // a kanji, of any class (Mozc's single kanji are symbols: 阿 for
            // あ), not a symbol, a or 5 (the table has them for あ and い)
            let one = matches!(
                (chars.next(), chars.next()),
                (Some(c), None) if c.is_alphabetic()
                    && !c.is_ascii()
                    && !is_kana(c)
                    && !matches!(c, '\u{FF01}'..='\u{FF5E}')
            );
            if len == reading.len()
                && one
                && out.len() < CHAR_WORDS
                && !out.iter().any(|(s, _)| s == surface)
            {
                out.push((surface.to_string(), e.cost));
            }
        });
        out
    }

    pub fn more_words(&self, reading: &str) -> Vec<String> {
        use crate::reading_align::is_kanji;
        let m = morae(reading);
        if m == 0 || m > ONE_KANJI_READING || !reading.chars().all(is_kana) {
            return Vec::new();
        }
        let words = self.words(reading, WORDS + CHAR_WORDS + MORE_WORDS);
        let Some(dearest) = words.first().map(|w| w.1 + WORD_MARGIN) else {
            return Vec::new();
        };
        let one = |w: &str| w.chars().nth(1).is_none();
        let kanji = |w: &str| w.chars().next().is_some_and(is_kanji);
        let alone = words
            .iter()
            .filter(|w| m > CHAR_READING && one(&w.0) && kanji(&w.0))
            .take(ONE_KANJI);
        let more = words
            .iter()
            .skip(WORDS)
            .take_while(|w| w.1 <= dearest)
            .filter(|w| m <= MORE_WORDS_READING && !one(&w.0) && kanji(&w.0))
            .take(MORE_WORDS);
        alone.chain(more).map(|w| w.0.clone()).collect()
    }

    /// Where each char of `text` (a run of kanji the engine placed as one,
    /// 東京 for とうきょう) starts in `reading`, by the readings the lexicon
    /// has for each char alone, voiced at its start (人 of 恋人, びと) or
    /// with a small っ at its end (学 of 学校, がっ), 々 reading as the char
    /// before it; the cheapest such split. `None` when there is none.
    pub fn split_reading(&self, text: &str, reading: &str) -> Option<Vec<usize>> {
        let t: Vec<char> = text.chars().collect();
        let r: Vec<char> = reading.chars().collect();
        let (n, m) = (t.len(), r.len());
        if n == 0 || m < n {
            return None;
        }
        let options = self.char_readings(&t);
        // best[i][j]: the cheapest split of t[..i] over r[..j], with its starts
        let mut best: Vec<Vec<Option<(f32, Vec<usize>)>>> = vec![vec![None; m + 1]; n + 1];
        best[0][0] = Some((0.0, Vec::new()));
        for i in 0..n {
            for j in 0..m {
                let Some((cost, starts)) = best[i][j].clone() else {
                    continue;
                };
                for (w, c) in &options[i] {
                    let k = j + w.len();
                    if w.is_empty() || k > m || r[j..k] != w[..] {
                        continue;
                    }
                    if best[i + 1][k].as_ref().is_none_or(|b| cost + c < b.0) {
                        let mut s = starts.clone();
                        s.push(j);
                        best[i + 1][k] = Some((cost + c, s));
                    }
                }
            }
        }
        best[n][m].take().map(|(_, s)| s)
    }

    pub fn split_run(&self, text: &str, reading: &str) -> Option<Vec<usize>> {
        let mut starts = self
            .split_reading(text, reading)
            .or_else(|| self.split_words(text, reading))
            .or_else(|| self.split_by_the_rest(text, reading))?;
        let t: Vec<char> = text.chars().collect();
        let r: Vec<char> = reading.chars().collect();
        if starts.len() != t.len() {
            return None;
        }
        let mut i = 0;
        while i < t.len() {
            let from = starts[i];
            let j = (i..t.len()).find(|&j| starts[j] != from).unwrap_or(t.len());
            let to = starts.get(j).copied().unwrap_or(r.len());
            if j - i > 1 && from < to {
                let piece: String = t[i..j].iter().collect();
                let read: String = r[from..to].iter().collect();
                if let Some(split) = self.split_by_the_rest(&piece, &read) {
                    for (k, s) in split.into_iter().enumerate() {
                        starts[i + k] = from + s;
                    }
                }
            }
            i = j;
        }
        Some(starts)
    }

    pub fn split_by_the_rest(&self, text: &str, reading: &str) -> Option<Vec<usize>> {
        let t: Vec<char> = text.chars().collect();
        let r: Vec<char> = reading.chars().collect();
        if t.len() < 2 || !t.iter().all(|&c| crate::reading_align::is_kanji(c)) {
            return None;
        }
        let options = self.char_readings(&t);
        let mut found: Option<(f32, Vec<usize>)> = None;
        for guessed in 0..t.len() {
            let mut paths: Vec<(usize, f32, Vec<usize>)> = vec![(0, 0.0, Vec::new())];
            for (i, known) in options.iter().enumerate() {
                let mut next: Vec<(usize, f32, Vec<usize>)> = Vec::new();
                for &(at, cost, ref starts) in paths.iter().filter(|p| p.0 < r.len()) {
                    let mut take = |len: usize, c: f32| {
                        let (to, cost) = (at + len, cost + c);
                        let same = next.iter().position(|p| p.0 == to);
                        if same.is_some_and(|i| next[i].1 <= cost) {
                            return;
                        }
                        let mut s = starts.clone();
                        s.push(at);
                        match same {
                            Some(i) => next[i] = (to, cost, s),
                            None => next.push((to, cost, s)),
                        }
                    };
                    if i == guessed {
                        (1..=3)
                            .filter(|len| at + len <= r.len() && is_an_on_reading(&r[at..at + len]))
                            .for_each(|len| take(len, 0.0));
                    } else {
                        known
                            .iter()
                            .filter(|(w, _)| !w.is_empty() && r[at..].starts_with(w))
                            .for_each(|(w, c)| take(w.len(), *c));
                    }
                }
                paths = next;
            }
            for (at, cost, starts) in paths {
                if at == r.len() && found.as_ref().is_none_or(|f| cost < f.0) {
                    found = Some((cost, starts));
                }
            }
        }
        found.map(|(_, starts)| starts)
    }

    pub fn reading_of_text(&self, text: &str) -> Option<String> {
        let mut best: Vec<Option<(f32, String)>> = vec![None; text.len() + 1];
        best[0] = Some((0.0, String::new()));
        for (i, c) in text.char_indices() {
            let Some((cost, read)) = best[i].clone() else {
                continue;
            };
            let mut reach = |end: usize, more: f32, reading: &str| {
                let total = cost + more;
                if best[end].as_ref().is_none_or(|(b, _)| total < *b) {
                    best[end] = Some((total, format!("{read}{reading}")));
                }
            };
            self.prefixes(&text[i..], |len, e| reach(i + len, e.cost, &e.reading));
            if !crate::reading_align::is_kanji(c) {
                let typed = if is_kana(c) { KANA_COST } else { TYPED_COST };
                let as_is = crate::reading_align::to_hira(c).to_string();
                reach(i + c.len_utf8(), typed, &as_is);
            }
        }
        best.pop()?.map(|(_, reading)| reading)
    }

    fn latest_words(&self, reading: &str) -> Option<Arc<ReadingWords>> {
        let latest = self.latest.lock().ok()?;
        latest.iter().find(|w| w.reading == reading).cloned()
    }

    pub fn reading_words(&self, reading: &str) -> Arc<ReadingWords> {
        if let Some(known) = self.latest_words(reading) {
            return known;
        }
        let alike = |w: &ReadingWords| {
            let same = w.reading.char_indices().zip(reading.chars());
            same.take_while(|((_, a), b)| a == b)
                .last()
                .map_or(0, |((i, c), _)| i + c.len_utf8())
        };
        let before = self.latest.lock().ok().and_then(|latest| {
            let nearest = latest.iter().max_by_key(|w| alike(w))?;
            Some((alike(nearest), nearest.clone()))
        });
        let mut words = ReadingWords {
            reading: reading.to_string(),
            surfaces: String::new(),
            at: Vec::new(),
            read_to: Vec::new(),
            heads: Default::default(),
        };
        for (k, (start, _)) in reading.char_indices().enumerate() {
            let mut here: Vec<Known> = Vec::new();
            if let Some((_, old)) = before.as_ref().filter(|(same, old)| {
                old.read_to
                    .get(k)
                    .is_some_and(|to| to.is_some_and(|to| to <= *same))
            }) {
                for w in &old.at[k] {
                    let from = words.surfaces.len();
                    words.surfaces.push_str(old.surface(w));
                    here.push(Known {
                        from,
                        to: words.surfaces.len(),
                        ..*w
                    });
                }
                words.at.push(here);
                words.read_to.push(old.read_to[k]);
                continue;
            }
            let mut read = (0, 0);
            let to = self.reading_prefixes_of(&reading[start..], usize::MAX, |len, surface, e| {
                if read.0 != len {
                    read = (len, reading[start..start + len].chars().count());
                }
                let from = words.surfaces.len();
                words.surfaces.push_str(surface);
                here.push(Known {
                    from,
                    to: words.surfaces.len(),
                    chars: read.1,
                    lid: e.lid,
                    rid: e.rid,
                    class: e.class,
                    cost: e.cost,
                });
            });
            words.at.push(here);
            words.read_to.push(to.map(|to| start + to));
        }
        let words = Arc::new(words);
        if let Ok(mut latest) = self.latest.lock() {
            latest.retain(|w| !reading.starts_with(&w.reading));
            if latest.len() >= LATEST_READINGS {
                latest.remove(0);
            }
            latest.push(words.clone());
        }
        words
    }

    fn reads_as_written(&self, text: &str, reading: &str) -> bool {
        let Some(known) = self.latest_words(reading) else {
            return false;
        };
        let t: Vec<(usize, char)> = text.char_indices().collect();
        let r: Vec<char> = reading.chars().collect();
        let (n, m) = (t.len(), r.len());
        let mut reached = vec![vec![false; m + 1]; n + 1];
        reached[0][0] = true;
        for i in 0..n {
            for j in (0..m).filter(|&j| reached[i][j]).collect::<Vec<_>>() {
                for w in known.starting(j, &text[t[i].0..]) {
                    reached[i + w.letters][j + w.chars] = true;
                }
                let c = t[i].1;
                if is_kana(c) && crate::reading_align::to_hira(c) == r[j] {
                    reached[i + 1][j + 1] = true;
                }
            }
        }
        reached[n][m]
    }

    pub fn reads_as(&self, text: &str, reading: &str) -> bool {
        use crate::reading_align::{to_hira, unvoiced};
        if self.reads_as_written(text, reading) {
            return true;
        }
        let t: Vec<char> = text.chars().collect();
        let r: Vec<char> = reading.chars().collect();
        let (n, m) = (t.len(), r.len());
        let mut reached = vec![vec![false; m + 1]; n + 1];
        reached[0][0] = true;
        for i in 0..n {
            if !reached[i].contains(&true) {
                continue;
            }
            for k in i + 1..=n {
                let piece: String = t[i..k].iter().collect();
                let mut readings: Vec<Vec<char>> = self
                    .get(&piece)
                    .iter()
                    .map(|e| e.reading.chars().collect())
                    .collect();
                if k == i + 1 && is_kana(t[i]) {
                    readings.push(vec![to_hira(t[i])]);
                }
                for w in readings.iter().filter(|w| !w.is_empty()) {
                    for j in 0..m {
                        let q = j + w.len();
                        if q > m || !reached[i][j] {
                            continue;
                        }
                        let first = r[j] == w[0] || i > 0 && unvoiced(r[j]) == unvoiced(w[0]);
                        if first && r[j + 1..q] == w[1..] {
                            reached[k][q] = true;
                        }
                    }
                }
            }
        }
        reached[n][m]
    }

    fn char_readings(&self, t: &[char]) -> Vec<Vec<(Vec<char>, f32)>> {
        let mut options: Vec<Vec<(Vec<char>, f32)>> = Vec::with_capacity(t.len());
        for (i, &c) in t.iter().enumerate() {
            let mut o: Vec<(Vec<char>, f32)> = if c == '々' && i > 0 {
                options[i - 1].clone()
            } else {
                let words = self.get(c.encode_utf8(&mut [0; 4]));
                let own = words.iter().map(|e| (e.reading.chars().collect(), e.cost));
                let in_compounds = crate::kanji_readings::of(c)
                    .iter()
                    .filter(|(r, _)| words.iter().all(|e| e.reading != *r))
                    .map(|(r, cost)| (r.chars().collect(), *cost));
                own.chain(in_compounds).collect()
            };
            let base = o.clone();
            for (w, cost) in &base {
                for v in w.first().map_or(Vec::new(), |&k| voicings(k)) {
                    let mut w2 = w.clone();
                    w2[0] = v;
                    o.push((w2, cost + 1.0));
                }
                if w.len() > 1 && matches!(w.last(), Some('つ' | 'く' | 'ち' | 'き')) {
                    let mut w2 = w.clone();
                    *w2.last_mut().unwrap() = 'っ';
                    o.push((w2, cost + 1.0));
                }
            }
            options.push(o);
        }
        options
    }

    pub fn split_words(&self, text: &str, reading: &str) -> Option<Vec<usize>> {
        let t: Vec<char> = text.chars().collect();
        let r: Vec<char> = reading.chars().collect();
        let (n, m) = (t.len(), r.len());
        if n == 0 || m == 0 {
            return None;
        }
        let chars = self.char_readings(&t);
        let words: Vec<Vec<(usize, Vec<char>, f32)>> = (0..n)
            .map(|i| {
                (i + 2..=n)
                    .flat_map(|k| {
                        let piece: String = t[i..k].iter().collect();
                        self.get(&piece)
                            .iter()
                            .map(|e| (k, e.reading.chars().collect(), e.cost))
                            .collect::<Vec<_>>()
                    })
                    .collect()
            })
            .collect();
        type Split = (usize, f32, Vec<usize>);
        let mut best: Vec<Vec<Option<Split>>> = vec![vec![None; m + 1]; n + 1];
        best[0][0] = Some((0, 0.0, Vec::new()));
        for i in 0..n {
            for j in 0..m {
                let Some((joined, cost, starts)) = best[i][j].clone() else {
                    continue;
                };
                let steps = chars[i]
                    .iter()
                    .map(|(w, c)| (i + 1, w, *c))
                    .chain(words[i].iter().map(|(k, w, c)| (*k, w, *c)));
                for (k, w, c) in steps {
                    let end = j + w.len();
                    if w.is_empty() || end > m || r[j..end] != w[..] {
                        continue;
                    }
                    let next = (joined + (k - i - 1), cost + c);
                    if best[k][end]
                        .as_ref()
                        .is_none_or(|b| next.0 < b.0 || next.0 == b.0 && next.1 < b.1)
                    {
                        let mut s = starts.clone();
                        s.extend(std::iter::repeat_n(j, k - i));
                        best[k][end] = Some((next.0, next.1, s));
                    }
                }
            }
        }
        best[n][m].take().map(|(_, _, s)| s)
    }

    pub fn spells_a_word_otherwise(&self, a: &str, b: &str) -> bool {
        let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
        let before = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
        let most = a.len().min(b.len()) - before;
        let after = a.iter().rev().zip(b.iter().rev());
        let after = after.take_while(|(x, y)| x == y).count().min(most);
        let word = |c: &[char]| c.iter().collect::<String>();
        let hiragana = |c: &[char]| c.iter().all(|c| ('ぁ'..='ゖ').contains(c) || *c == 'ー');
        let counts = |c: &[char]| matches!(c, [one] if crate::postprocess::numeral(*one));
        (before.saturating_sub(SPELLED_REACH)..=before).any(|x| {
            (after.saturating_sub(SPELLED_REACH)..=after).any(|y| {
                let (one, other) = (&a[x..a.len() - y], &b[x..b.len() - y]);
                let (kana, kanji) = match (hiragana(one), hiragana(other)) {
                    (true, false) => (word(one), other),
                    (false, true) => (word(other), one),
                    _ => return false,
                };
                if kana.is_empty() || counts(kanji) {
                    return false;
                }
                let written = self.get(&word(kanji));
                self.get(&kana)
                    .iter()
                    .filter(|e| e.reading == kana)
                    .any(|e| {
                        written.iter().any(|k| {
                            k.reading == kana
                                && k.class == e.class
                                && e.cost <= k.cost + SPELLED_OVER
                        })
                    })
            })
        })
    }

    /// The entries of `surface`.
    pub fn get(&self, surface: &str) -> Vec<Entry<'_>> {
        let mut out = Vec::new();
        self.prefixes(surface, |len, e| {
            if len == surface.len() {
                out.push(e);
            }
        });
        out
    }

    /// The cheapest reading of `surface` as `reading` (hiragana, as typed):
    /// the lexicon's words with the connection costs between them, kana
    /// spelled as typed (`KANA_COST` each), digits, Latin letters and
    /// symbols the reading has (`TYPED_COST`), and any other char at
    /// `UNKNOWN_COST`, taking 1 to 4 reading chars. `None` when no path
    /// spells the reading out (a kana out of place, a reading char left
    /// over).
    pub fn cost(&self, surface: &str, reading: &str) -> Option<f32> {
        self.cost_and_shape(surface, reading).map(|(c, _, _)| c)
    }

    pub fn cost_and_shape(&self, surface: &str, reading: &str) -> Option<(f32, usize, usize)> {
        self.shape_with(surface, reading, false)
    }

    pub fn compound_shape(&self, surface: &str, reading: &str) -> Option<(f32, usize, usize)> {
        self.shape_with(surface, reading, true)
    }

    pub fn judged(&self, surface: &str, reading: &str) -> Option<(f32, usize, usize, f32)> {
        let ends = self.ends(surface, reading, false)?;
        let (total, (pieces, breaks)) = cheapest(&ends);
        total
            .is_finite()
            .then(|| (total, pieces, breaks, self.left_open(&ends)))
    }

    fn left_open(&self, ends: &[Step]) -> f32 {
        let least = |costs: &mut dyn Iterator<Item = f32>| costs.fold(f32::INFINITY, f32::min);
        let whole = least(&mut ends.iter().map(|e| e.1));
        let closed = least(&mut ends.iter().map(|e| {
            let open = if self.goes_on(e.0) { LEFT_OPEN } else { 0.0 };
            e.1 + open
        }));
        closed - whole
    }

    fn goes_on(&self, rid: u16) -> bool {
        let followers = self.followers.get_or_init(|| {
            let entries = FOLLOWERS.iter().flat_map(|w| self.get(w));
            entries
                .filter(|e| {
                    matches!(
                        CLASSES.get(usize::from(e.class)),
                        Some(&("part" | "noun" | "aux"))
                    )
                })
                .map(|e| e.lid)
                .collect()
        });
        rid != NO_ID
            && !followers.is_empty()
            && followers
                .iter()
                .all(|&lid| self.connection(rid, lid) >= HARDLY_FOLLOWS)
    }

    fn shape_with(
        &self,
        surface: &str,
        reading: &str,
        compounds: bool,
    ) -> Option<(f32, usize, usize)> {
        let ends = self.ends(surface, reading, compounds)?;
        let (total, (pieces, breaks)) = cheapest(&ends);
        total.is_finite().then_some((total, pieces, breaks))
    }

    fn ends(&self, surface: &str, reading: &str, compounds: bool) -> Option<Vec<Step>> {
        let s: Vec<(usize, char)> = surface.char_indices().collect();
        let r: Vec<char> = reading.chars().collect();
        let (n, m) = (s.len(), r.len());
        let at = |i: usize| s.get(i).map_or(surface.len(), |&(b, _)| b);
        let known = self.latest_words(reading);
        // the lexicon's words starting at each char: (chars, reading chars, entry)
        let mut words: Vec<Vec<(usize, Vec<char>, Entry<'_>)>> = vec![Vec::new(); n];
        for (i, w) in words.iter_mut().enumerate().filter(|_| known.is_none()) {
            let start = at(i);
            self.prefixes(&surface[start..], |len, e| {
                let chars = surface[start..start + len].chars().count();
                w.push((chars, e.reading.chars().collect(), e));
            });
        }
        let mut fits: Vec<Fit> = Vec::new();
        // the cheapest path to each (surface char, reading char) by the right
        // id it ends with
        const START: u8 = u8::MAX;
        const TYPED: u8 = u8::MAX - 1;
        let mut best: Vec<Vec<(usize, Vec<Step>)>> = vec![Vec::new(); n + 1];
        best[0].push((0, vec![(BOS, 0.0, (0, 0), START)]));
        let relax = |row: &mut Vec<(usize, Vec<Step>)>,
                     j: usize,
                     (rid, c, p, k): (u16, f32, (usize, usize), u8)| {
            let at = row.iter().position(|(x, _)| *x == j).unwrap_or_else(|| {
                row.push((j, Vec::new()));
                row.len() - 1
            });
            let v = &mut row[at].1;
            match v.iter_mut().find(|x| x.0 == rid) {
                Some(x) if c < x.1 => (x.1, x.2, x.3) = (c, p, k),
                Some(_) => {}
                None => v.push((rid, c, p, k)),
            }
        };
        for i in 0..n {
            // what leaves (i, j) arrives further on in the surface
            let mut row = std::mem::take(&mut best[i]);
            row.sort_by_key(|(j, _)| *j);
            for (j, here) in row {
                let (plain, (pieces, breaks)) = cheapest(&here);
                let head: String = r[j.saturating_sub(1)..j].iter().collect();
                fits.clear();
                match &known {
                    Some(known) if j < m => fits.extend(known.starting(j, &surface[at(i)..])),
                    Some(_) => {}
                    None => fits.extend(
                        words[i]
                            .iter()
                            .filter(|(_, wr, _)| r[j..].starts_with(wr))
                            .map(|(letters, wr, e)| Fit {
                                letters: *letters,
                                chars: wr.len(),
                                lid: e.lid,
                                rid: e.rid,
                                class: e.class,
                                cost: e.cost,
                            }),
                    ),
                }
                for e in &fits {
                    let (i2, j2) = (i + e.letters, j + e.chars);
                    let word = &surface[at(i)..at(i2)];
                    let read: String = r[j..j2].iter().collect();
                    let class = CLASSES
                        .get(usize::from(e.class))
                        .copied()
                        .unwrap_or("other");
                    let own = e.cost + ending(e.class, i2 == n && j2 == m);
                    let lone = usize::from(n > 1 && lone_katakana(word));
                    for &(rid, c, (p, b), before) in &here {
                        let after = CLASSES.get(usize::from(before)).copied();
                        let counted = match class {
                            "part" | "aux" => match after {
                                _ if before == START => 1,
                                Some(a) if !matches!(a, "part" | "aux" | "sym") => {
                                    usize::from(!attaches((a, &head), word, class))
                                }
                                _ => 0,
                            },
                            "sym" => 0,
                            "noun" | "suff"
                                if compounds
                                    && matches!(
                                        after,
                                        Some("noun" | "propn" | "pref" | "suff")
                                    ) =>
                            {
                                0
                            }
                            _ if word.chars().all(char::is_numeric) => 0,
                            "verb" if i > 0 && (suru(word) || leaning_verb(word)) => 0,
                            "noun" if i > 0 && formal(word, &read) => 0,
                            _ => 1,
                        };
                        let broke = counted > 0
                            && !matches!(class, "part" | "aux")
                            && matches!(after, Some("part" | "aux"));
                        let c = c + self.connection(rid, e.lid) + own;
                        let shape = (p + counted + lone, b + usize::from(broke));
                        relax(&mut best[i2], j2, (e.rid, c, shape, e.class));
                    }
                }
                let c = s[i].1;
                let rc = r.get(j).copied();
                if is_kana(c) {
                    if rc.is_some_and(|rc| to_hira(c) == rc) {
                        let lone = n > 1 && lone_katakana(&surface[at(i)..at(i + 1)]);
                        let shape = (pieces + 1 + usize::from(lone), breaks);
                        let step = (NO_ID, plain + KANA_COST, shape, TYPED);
                        relax(&mut best[i + 1], j + 1, step);
                    }
                    continue;
                }
                if rc == Some(c)
                    || (!c.is_alphanumeric()
                        && rc.is_some_and(|rc| !rc.is_alphanumeric() && !is_kana(rc)))
                {
                    let shape = (pieces + usize::from(c.is_alphabetic()), breaks);
                    let step = (NO_ID, plain + TYPED_COST, shape, TYPED);
                    relax(&mut best[i + 1], j + 1, step);
                }
                if c.is_alphanumeric() {
                    for k in 1..=4.min(m - j) {
                        let shape = (pieces + 1, breaks);
                        let step = (NO_ID, plain + UNKNOWN_COST, shape, TYPED);
                        relax(&mut best[i + 1], j + k, step);
                    }
                }
            }
        }
        let whole = best[n].iter().position(|(j, _)| *j == m)?;
        Some(best[n].swap_remove(whole).1)
    }

    /// Compile `table` and `connection` (see the module docs) into the bytes
    /// of a lexicon; without a connection table its words connect at no
    /// cost.
    pub fn build(table: &str, connection: Option<&str>) -> Result<Vec<u8>> {
        Self::build_with(table, connection, None, false)
    }

    /// `build` as version 4 (`packed`): the same words, a fraction of the
    /// bytes; the costs as `build` has them (centinats, up to 40.95 nats),
    /// the connection costs a byte each. With `max_cost`, as
    /// `build_partial`.
    pub fn build_packed(
        table: &str,
        connection: Option<&str>,
        max_cost: Option<f32>,
    ) -> Result<Vec<u8>> {
        Self::build_with(table, connection, max_cost, true)
    }

    /// `build` of the table's words of a cost up to `max_cost` (nats) and
    /// every one-char kanji with all its readings however dear (user
    /// 2026-11-10: "単語辞書だけ作るか。絶対に一文字の漢字とその読みを複数"),
    /// the file marked `partial`: the 3,700,000 words of lexicon-v1 are 232
    /// MB, those up to 15 (68,000: 京 12.7, 橋 13.0, 箸 12.2) and the 5,254
    /// one-char kanji's 24,831 readings 3.9 MB without the connection table.
    pub fn build_partial(table: &str, connection: Option<&str>, max_cost: f32) -> Result<Vec<u8>> {
        Self::build_with(table, connection, Some(max_cost), false)
    }

    fn build_with(
        table: &str,
        connection: Option<&str>,
        max_cost: Option<f32>,
        packed: bool,
    ) -> Result<Vec<u8>> {
        let mut raw: Vec<f64> = Vec::new();
        let mut ids = 0usize;
        if let Some(text) = connection {
            let mut lines = text.lines();
            ids = lines
                .next()
                .and_then(|l| l.trim().parse().ok())
                .context("connection: the number of ids wanted")?;
            ensure!(ids < NO_ID as usize, "connection: {ids} ids");
            for (k, l) in lines.enumerate() {
                raw.push(
                    l.trim()
                        .parse()
                        .with_context(|| format!("connection line {}: {l}", k + 2))?,
                );
            }
            ensure!(
                raw.len() == ids * ids,
                "connection: {} costs for {ids} ids",
                raw.len()
            );
        }
        let mut rows: Vec<(&str, &str, u16, u8, u32)> = Vec::new();
        for (n, line) in table.lines().enumerate() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut f = line.split('\t');
            let (Some(s), Some(r), Some(c)) = (f.next(), f.next(), f.next()) else {
                bail!("line {}: surface, reading and cost wanted", n + 1);
            };
            let cost: f32 = c
                .parse()
                .with_context(|| format!("line {}: cost {c}", n + 1))?;
            if max_cost.is_some_and(|m| cost > m) && !one_kanji(s) {
                continue;
            }
            let class = f
                .next()
                .and_then(|k| CLASSES.iter().position(|&x| x == k))
                .unwrap_or(0) as u8;
            // after the segments, the context ids (none past the connection
            // table's)
            let _segments = f.next();
            let mut id = || {
                f.next()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&v| v < ids)
                    .map_or(NO_ID, |v| v as u16)
            };
            let (lid, rid) = (id(), id());
            if s.is_empty() || r.is_empty() || r.len() > 255 {
                continue;
            }
            rows.push((
                s,
                r,
                (cost.max(0.0) * 100.0).round().min(65535.0) as u16,
                class,
                u32::from(lid) << 16 | u32::from(rid),
            ));
        }
        // how often text has each right id, by the table's costs
        let mut p = vec![0f64; ids];
        for row in &rows {
            if let Some(x) = p.get_mut((row.4 & 0xFFFF) as usize) {
                *x += (-f64::from(row.2) / 100.0).exp();
            }
        }
        let sum: f64 = p.iter().sum();
        p.iter_mut().for_each(|x| *x /= sum.max(f64::MIN_POSITIVE));
        // each left id's connection cost after those, on average
        let mut base = vec![0f64; ids];
        for (l, b) in base.iter_mut().enumerate() {
            let likely: f64 = (0..ids).map(|r| p[r] * (-raw[r * ids + l]).exp()).sum();
            *b = if likely > 0.0 { -likely.ln() } else { 0.0 };
        }
        let costs: Vec<i16> = raw
            .iter()
            .enumerate()
            .map(|(k, c)| {
                ((c - base[k % ids]) * 100.0)
                    .round()
                    .clamp(-32768.0, 32767.0) as i16
            })
            .collect();
        rows.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()).then(a.2.cmp(&b.2)));
        if packed {
            return packed::build(&rows, &costs, ids, max_cost.is_some());
        }
        let (mut key_off, mut key_blob, mut key_first) = (vec![0u32], Vec::new(), vec![0u32]);
        let (mut entry, mut reading_blob) = (Vec::with_capacity(rows.len()), Vec::new());
        for (k, (s, r, c, class, _)) in rows.iter().enumerate() {
            if k == 0 || rows[k - 1].0 != *s {
                if k > 0 {
                    key_first.push(k as u32);
                }
                key_blob.extend_from_slice(s.as_bytes());
                key_off.push(key_blob.len() as u32);
            }
            let off = reading_blob.len() as u64;
            reading_blob.extend_from_slice(r.as_bytes());
            entry
                .push(off << 32 | (r.len() as u64) << 24 | u64::from(*class) << 16 | u64::from(*c));
        }
        key_first.push(rows.len() as u32);
        let keys = key_off.len() - 1;
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        // the entries by reading, then cost
        let mut by_reading: Vec<u32> = (0..rows.len() as u32).collect();
        by_reading.sort_by(|&a, &b| {
            let (a, b) = (&rows[a as usize], &rows[b as usize]);
            a.1.as_bytes().cmp(b.1.as_bytes()).then(a.2.cmp(&b.2))
        });
        for v in [
            VERSION,
            keys,
            rows.len(),
            key_blob.len(),
            reading_blob.len(),
            ids,
            if max_cost.is_some() { FLAG_PARTIAL } else { 0 },
        ] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        out.resize(HEADER, 0);
        let mut put = |bytes: &[u8]| {
            out.extend_from_slice(bytes);
            out.resize(pad8(out.len()), 0);
        };
        put(&key_off
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>());
        put(&key_blob);
        put(&key_first
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>());
        put(&entry
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>());
        put(&reading_blob);
        put(&by_reading
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>());
        put(&rows
            .iter()
            .flat_map(|row| row.4.to_le_bytes())
            .collect::<Vec<_>>());
        put(&costs
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>());
        Ok(out)
    }

    #[cfg(test)]
    pub(crate) fn from_table(table: &str) -> Self {
        Self::from_bytes(Bytes::Owned(Self::build(table, None).unwrap())).unwrap()
    }
}

/// The lexicon at `path`, mapped once per process; `None` (logged) when it
/// cannot be opened.
pub fn shared(path: &str) -> Option<Arc<Lexicon>> {
    Shared::at(path).opened().clone()
}

#[derive(Clone, Debug)]
pub struct Shared {
    path: Arc<str>,
    lexicon: Arc<OnceLock<Option<Arc<Lexicon>>>>,
}

impl Shared {
    fn at(path: &str) -> Self {
        static CACHE: OnceLock<Mutex<HashMap<String, Shared>>> = OnceLock::new();
        CACHE
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(path.to_string())
            .or_insert_with(|| Self {
                path: path.into(),
                lexicon: Default::default(),
            })
            .clone()
    }

    pub fn open_ahead(path: &str) -> Self {
        let shared = Self::at(path);
        if shared.lexicon.get().is_none() {
            let ahead = shared.clone();
            let _ = std::thread::Builder::new()
                .name("setsuna-lexicon".into())
                .spawn(move || {
                    if let Some(lexicon) = ahead.opened() {
                        lexicon.warm();
                    }
                });
        }
        shared
    }

    fn opened(&self) -> &Option<Arc<Lexicon>> {
        self.lexicon
            .get_or_init(|| match Lexicon::open(Path::new(&*self.path)) {
                Ok(l) => Some(Arc::new(l)),
                Err(e) => {
                    crate::diagnostics::log(format!("lexicon: {e:#}"));
                    None
                }
            })
    }

    pub fn get(&self) -> Option<&Lexicon> {
        self.opened().as_deref()
    }

    pub(crate) fn get_if_ready(&self) -> Option<&Lexicon> {
        self.lexicon.get()?.as_deref()
    }
}

fn formal(word: &str, reading: &str) -> bool {
    let kanji = match reading {
        "の" | "ん" => "",
        "こと" => "事",
        "もの" => "物者",
        "ため" => "為",
        "よう" => "様",
        "ところ" => "所",
        "はず" => "筈",
        "わけ" => "訳",
        "まま" => "儘",
        "とき" => "時",
        "ほう" => "方",
        _ => return false,
    };
    word == reading || word.chars().count() == 1 && word.chars().all(|c| kanji.contains(c))
}

fn leaning_verb(word: &str) -> bool {
    ["れ", "られ", "せ", "させ"]
        .iter()
        .any(|p| word.starts_with(p))
}

fn diversify(found: Vec<(String, f32)>, n: usize) -> Vec<(String, f32, f32)> {
    let chars: Vec<Vec<char>> = found.iter().map(|(s, _)| s.chars().collect()).collect();
    let alike = |a: &[char], b: &[char]| {
        let common = a.iter().zip(b).take_while(|(x, y)| x == y).count();
        common as f32 / a.len().max(b.len()).max(1) as f32
    };
    let mut left: Vec<usize> = (0..found.len()).collect();
    let mut out: Vec<(String, f32, f32)> = Vec::new();
    let mut taken: Vec<usize> = Vec::new();
    while out.len() < n && !left.is_empty() {
        let placed = |i: usize| {
            let near = taken
                .iter()
                .map(|&t| alike(&chars[i], &chars[t]))
                .fold(0.0, f32::max);
            found[i].1 + DIVERSITY * near
        };
        let (k, &i) = left
            .iter()
            .enumerate()
            .min_by(|a, b| placed(*a.1).total_cmp(&placed(*b.1)))
            .unwrap();
        let p = placed(i);
        left.remove(k);
        taken.push(i);
        out.push((found[i].0.clone(), found[i].1, p));
    }
    out
}

const DRAWN_OUT_WORDS: usize = 4;

type Step = (u16, f32, (usize, usize), u8);

fn cheapest(steps: &[Step]) -> (f32, (usize, usize)) {
    steps.iter().map(|x| (x.1, x.2)).fold(
        (f32::INFINITY, (0, 0)),
        |a, b| if b.0 < a.0 { b } else { a },
    )
}

fn ending(class: u8, last: bool) -> f32 {
    if last && usize::from(class) == PREFIX {
        PREFIX_LAST
    } else {
        0.0
    }
}

struct Known {
    from: usize,
    to: usize,
    chars: usize,
    lid: u16,
    rid: u16,
    class: u8,
    cost: f32,
}

struct Fit {
    letters: usize,
    chars: usize,
    lid: u16,
    rid: u16,
    class: u8,
    cost: f32,
}

type Heads = Vec<(char, usize, usize)>;

pub struct ReadingWords {
    reading: String,
    surfaces: String,
    at: Vec<Vec<Known>>,
    read_to: Vec<Option<usize>>,
    heads: OnceLock<Vec<Heads>>,
}

impl ReadingWords {
    fn surface(&self, word: &Known) -> &str {
        &self.surfaces[word.from..word.to]
    }

    fn heads(&self) -> &[Heads] {
        self.heads.get_or_init(|| {
            let heads = |words: &Vec<Known>| {
                let mut heads: Heads = Vec::with_capacity(words.len());
                for (k, w) in words.iter().enumerate() {
                    let surface = self.surface(w);
                    let letters = surface.chars().count();
                    if let Some(c) = surface.chars().next().filter(|_| letters <= MAX_KEY_CHARS) {
                        heads.push((c, letters, k));
                    }
                }
                heads.sort_unstable();
                heads
            };
            self.at.iter().map(heads).collect()
        })
    }

    fn starting<'a>(&'a self, j: usize, rest: &'a str) -> impl Iterator<Item = Fit> + 'a {
        let heads = &self.heads()[j];
        let first = rest.chars().next().unwrap_or_default();
        let from = heads.partition_point(|h| h.0 < first);
        heads[from..]
            .iter()
            .take_while(move |h| h.0 == first)
            .map(move |h| (h.1, &self.at[j][h.2]))
            .filter(move |(_, w)| rest.starts_with(self.surface(w)))
            .map(|(letters, w)| Fit {
                letters,
                chars: w.chars,
                lid: w.lid,
                rid: w.rid,
                class: w.class,
                cost: w.cost,
            })
    }
}

struct Tail {
    at: usize,
    len: usize,
    class: &'static str,
    suru: bool,
    lid: u16,
    rid: u16,
    cost: f32,
}

fn morae(reading: &str) -> usize {
    reading
        .chars()
        .filter(|c| !"ぁぃぅぇぉゃゅょァィゥェォャュョ".contains(*c))
        .count()
}
const DRAWN_OUT_OVER: f32 = 6.0;
const PLAIN_WORD: f32 = 15.0;
const RARE_ACT: f32 = 15.0;
const RARE_LOANWORD: f32 = 18.9;
const USUAL_LOANWORD: f32 = 14.0;
const LOANWORD_BEGUN: f32 = 15.5;
const SHORT_LOANWORD_BEGUN: f32 = 12.0;

fn lengthened_by(kana: char) -> Option<char> {
    let rows = [
        ('あ', "あかがさざただなはばぱまやらわゃぁ"),
        (
            'い',
            "いきぎしじちぢにひびぴみりぃえけげせぜてでねへべぺめれぇ",
        ),
        (
            'う',
            "うくぐすずつづぬふぶぷむゆるゅぅおこごそぞとどのほぼぽもよろょぉ",
        ),
    ];
    rows.iter()
        .find(|(_, row)| row.contains(kana))
        .map(|&(vowel, _)| vowel)
}

fn lone_katakana(word: &str) -> bool {
    let mut chars = word.chars();
    matches!((chars.next(), chars.next()), (Some('ァ'..='ヺ'), None))
}

fn suru(surface: &str) -> bool {
    matches!(
        surface,
        "する" | "し" | "さ" | "せ" | "すれ" | "しろ" | "せよ" | "しよ"
    )
}

fn attaches((after, head): (&str, &str), surface: &str, class: &str) -> bool {
    match after {
        "verbta" => {
            return surface.starts_with('た')
                || surface.starts_with('て')
                || surface.starts_with("ちゃ");
        }
        "verbda" => {
            return surface.starts_with('だ')
                || surface.starts_with('で')
                || surface.starts_with("じゃ");
        }
        _ => {}
    }
    let last = head.chars().last().unwrap_or(' ');
    let inflects = matches!(after, "verb" | "adj");
    if last == 'っ' {
        return inflects && (surface.starts_with('て') || surface.starts_with('た'));
    }
    if after == "verb" && last == 'ん' {
        return surface.starts_with('で') || surface.starts_with('だ');
    }
    let stem = after == "verb" && "いきしちにひみりぎじぢびぴえけせねへめれげぜべぺ".contains(last);
    if stem
        && class == "part"
        && matches!(
            surface,
            "が" | "を"
                | "へ"
                | "と"
                | "から"
                | "より"
                | "まで"
                | "や"
                | "か"
                | "ので"
                | "のに"
                | "けど"
                | "けれど"
                | "けれども"
        )
    {
        return false;
    }
    match after {
        "verb" | "adj" | "aux" => !(class == "part" && matches!(surface, "を" | "へ")),
        _ if surface == "な" => after == "adjn",
        _ => {
            class == "part" && surface != "て"
                || ["だ", "で", "じゃ", "なら", "なの", "なん", "らし", "みたい"]
                    .iter()
                    .any(|p| surface.starts_with(p))
        }
    }
}

fn is_an_on_reading(kana: &[char]) -> bool {
    let whole = |c: char| !"ぁぃぅぇぉっゃゅょゎんー".contains(c);
    let ends = |c: char| "いうくきつちん".contains(c);
    match *kana {
        [a] => whole(a),
        [a, b] => whole(a) && (ends(b) || "ゃゅょ".contains(b)),
        [a, b, c] => whole(a) && "ゃゅょ".contains(b) && ends(c),
        _ => false,
    }
}

fn is_a_sign(surface: &str) -> bool {
    let word = |c: char| crate::reading_align::is_kanji(c) && !matches!(c, '々' | '〆' | '仝');
    !surface.contains(word) && !surface.chars().map(to_hira).eq(SIGN.chars())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLE: &str = "続投\tぞくとう\t15.0\tnoun\n\
                         続\tぞく\t13.3\tpref\n\
                         頭\tとう\t11.0\tnoun\n\
                         頭\tあたま\t9.0\tnoun\n\
                         が\tが\t3.0\tpart\n\
                         決まっ\tきまっ\t10.0\tverb\n\
                         た\tた\t3.5\taux\n\
                         今日\tきょう\t8.7\tnoun\n\
                         今日\tこんにち\t11.9\tnoun\n";

    #[test]
    fn a_sign_is_no_word_read_kigou() {
        let table = "記号\tきごう\t12.0\tnoun\nキゴウ\tきごう\t18.0\tnoun\n\
                     々\tきごう\t9.0\tnoun\n〆\tきごう\t15.1\tnoun\norz\tきごう\t15.4\tnoun\n\
                     ゴゴゴゴゴ\tきごう\t19.9\tnoun\n々\tのま\t10.0\tnoun\n";
        let lex = Lexicon::from_table(table);
        let words = |reading: &str| -> Vec<String> {
            lex.words(reading, 9).into_iter().map(|(w, _)| w).collect()
        };
        assert_eq!(words("きごう"), ["記号", "キゴウ"]);
        assert_eq!(words("のま"), ["々"]);
        assert_eq!(lex.convert("きごう", 1)[0].0, "記号");
    }

    #[test]
    fn a_reading_typed_on_or_back_has_the_words_of_one_read_afresh() {
        let table = "記号\tきごう\t9.0\tnoun\n々\tきごう\t5.0\tsym\n木\tき\t8.0\tnoun\n\
             気\tき\t7.0\tnoun\n号\tごう\t9.5\tnoun\n合う\tあう\t9.0\tverb\n\
             動詞\tどうし\t9.0\tnoun\n同士\tどうし\t9.4\tnoun\n銅\tどう\t9.9\tnoun\n\
             市\tし\t8.0\tnoun\n資料\tしりょう\t8.5\tnoun\n尻\tしり\t9.5\tnoun\n";
        let rows: Vec<&str> = table.lines().map(str::trim).collect();
        let flat = || Lexicon::from_table(&rows.join("\n"));
        let small = || {
            let packed = Lexicon::build_packed(&rows.join("\n"), None, None).unwrap();
            Lexicon::from_bytes(Bytes::Owned(packed)).unwrap()
        };
        let words = |lex: &Lexicon, reading: &str| -> Vec<Vec<(String, usize, f32)>> {
            let known = lex.reading_words(reading);
            let of = |w: &Known| (known.surface(w).to_string(), w.chars, w.cost);
            known
                .at
                .iter()
                .map(|w| w.iter().map(of).collect())
                .collect()
        };
        let typed = [
            "き",
            "きご",
            "きごう",
            "きごうど",
            "きごうどう",
            "きごうどうし",
            "きごうどう",
            "きごうどうしり",
            "きごうどうしりょう",
            "しりょう",
            "きごうしりょう",
            "き",
            "",
            "どうしり",
            "どうしりょうき",
            "どうしりょうきごう",
            "どうしりょうきごうx",
        ];
        for lexicon in [&flat as &dyn Fn() -> Lexicon, &small] {
            let kept = lexicon();
            for reading in typed {
                assert_eq!(
                    words(&kept, reading),
                    words(&lexicon(), reading),
                    "{reading}"
                );
            }
        }
    }

    #[test]
    fn a_lexicon_opened_ahead_is_waited_for_and_opened_once() {
        let dir = std::env::temp_dir().join(format!("setsuna-lex-ahead-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("words.lexicon");
        let table = "村\tむら\t6.0\tnoun\n";
        std::fs::write(&path, Lexicon::build(table, None).unwrap()).unwrap();
        let path = path.to_str().unwrap();
        let ahead: Vec<Shared> = (0..4).map(|_| Shared::open_ahead(path)).collect();
        let first = ahead[0].get().unwrap();
        assert_eq!(first.len(), 1);
        assert!(ahead.iter().all(|a| std::ptr::eq(a.get().unwrap(), first)));
        assert!(std::ptr::eq(&*shared(path).unwrap(), first));

        let broken = dir.join("broken.lexicon");
        std::fs::write(&broken, b"LEXICON1").unwrap();
        for path in [broken, dir.join("none.lexicon")] {
            assert!(Shared::open_ahead(path.to_str().unwrap()).get().is_none());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_reading_counts_its_words_and_kana_as_typed_not_its_particles_or_digits() {
        let lex = Lexicon::from_table(
            "月曜日\tげつようび\t12.0\tnoun\n月曜\tげつよう\t11.0\tnoun\n美\tび\t5.0\tsuff\n\
             に\tに\t3.0\tpart\n位\tい\t6.0\tsuff\n1\tいち\t6.0\tnoun\nだ\tだ\t3.0\taux\n\
             際\tさい\t7.0\tnoun\nダサい\tださい\t9.0\tadj\n到着\tとうちゃく\t9.0\tnoun\n\
             する\tする\t4.0\tverb\nる\tる\t4.0\taux\n混む\tこむ\t9.0\tverb\nの\tの\t3.0\tnoun\n\
             を\tを\t3.0\tpart\n朝\tあさ\t8.0\tnoun\nは\tは\t3.0\tpart\n灸\tやいと\t9.0\tnoun\n\
             早い\tはやい\t8.0\tadj\nと\tと\t3.0\tpart\n",
        );
        let shape = |s: &str, r: &str| lex.cost_and_shape(s, r).map(|(_, p, b)| (p, b));
        assert_eq!(shape("月曜日", "げつようび"), Some((1, 0)));
        assert_eq!(shape("月曜日に", "げつようびに"), Some((1, 0)));
        assert_eq!(shape("月曜美", "げつようび"), Some((2, 0)));
        assert_eq!(shape("月曜び", "げつようび"), Some((2, 0)));
        assert_eq!(shape("1位", "1い"), Some((1, 0)));
        assert_eq!(shape("1位", "いちい"), Some((1, 0)));
        assert_eq!(shape("ダサい", "ださい"), Some((1, 0)));
        assert_eq!(shape("だ際", "ださい"), Some((2, 1)));
        assert_eq!(shape("到着する", "とうちゃくする"), Some((1, 0)));
        assert_eq!(shape("到着スる", "とうちゃくする"), Some((3, 0)));
        assert_eq!(shape("混むのを", "こむのを"), Some((1, 0)));
        assert_eq!(shape("朝早いと", "あさはやいと"), Some((2, 0)));
        assert_eq!(shape("朝は灸", "あさはやいと"), Some((2, 1)));
        assert_eq!(
            lex.cost("月曜美", "げつようび"),
            lex.cost_and_shape("月曜美", "げつようび")
                .map(|(c, _, _)| c)
        );
    }

    #[test]
    fn surfaces_are_found_by_prefix_with_their_readings() {
        let lex = Lexicon::from_table(TABLE);
        assert_eq!(lex.len(), 9);
        let mut got = Vec::new();
        lex.prefixes("続投が", |len, e| got.push((len, e.reading.to_string())));
        assert_eq!(got, [(3, "ぞく".to_string()), (6, "ぞくとう".to_string())]);
        let today = lex.get("今日");
        assert_eq!(today.len(), 2);
        assert_eq!((today[0].reading.as_ref(), today[0].class), ("きょう", 1));
        assert!((today[0].cost - 8.7).abs() < 1e-6);
        assert!(lex.get("今").is_empty());
    }

    #[test]
    fn a_word_drawn_out_is_told_from_a_loanword() {
        let lex = Lexicon::from_table(
            "お休み\tおやすみ\t11.0\tnoun\nありがとう\tありがとう\t9.1\tint\n\
             無理\tむり\t9.6\tnoun\nムリー\tむりー\t19.2\tnoun\n\
             好き\tすき\t8.8\tadj\nスキー\tすきー\t11.8\tnoun\n\
             王\tおう\t9.0\tnoun\nオーエン\tおーえん\t17.1\tnoun\n応援\tおうえん\t10.0\tnoun\n\
             姉\tあね\t9.0\tnoun\nアーネ\tあーね\t19.3\tnoun\n",
        );
        for kana in ["おやすみー", "おやすーみ", "ありがとー", "むりー"] {
            assert!(lex.is_a_drawn_out_word(kana), "{kana}");
        }
        for kana in ["すきー", "おーえん", "あーね", "ほげふがー"] {
            assert!(!lex.is_a_drawn_out_word(kana), "{kana}");
        }
    }

    #[test]
    fn a_loanword_begun_is_no_word_drawn_out() {
        let table = "目星\tめぼし\t9.0\tnoun\nメッセ\tめっせ\t9.6\tnoun\n\
             メッセージ\tめっせーじ\t10.4\tnoun\nハード\tはーど\t10.1\tnoun\n\
             コード\tこーど\t10.2\tnoun\nハードコ\tはーどこ\t9.0\tnoun\n\
             面倒\tめんどう\t9.1\tnoun\nメンドーサ\tめんどーさ\t17.3\tnoun\n\
             無理\tむり\t9.6\tnoun\n駄目\tだめ\t9.6\tnoun\nダメージ\tだめーじ\t10.4\tnoun\n\
             リモ\tりも\t13.4\tnoun\n\
             リモート\tりもーと\t11.7\tnoun\n";
        let rows: Vec<&str> = table.lines().map(str::trim).collect();
        let whole = Lexicon::from_table(&rows.join("\n"));
        let packed = Lexicon::build_packed(&rows.join("\n"), None, None).unwrap();
        let small = Lexicon::from_bytes(Bytes::Owned(packed)).unwrap();
        for lex in [whole, small] {
            for kana in ["めっせー", "はーどこー", "りもー"] {
                assert!(lex.begins_a_loanword(kana), "{kana}");
                assert!(!lex.is_a_drawn_out_word(kana), "{kana}");
            }
            for kana in ["めんどー", "むりー", "だめー"] {
                assert!(!lex.begins_a_loanword(kana), "{kana}");
                assert!(lex.is_a_drawn_out_word(kana), "{kana}");
            }
        }
    }

    #[test]
    fn a_near_miss_costs_more_than_the_word() {
        let lex = Lexicon::from_table(TABLE);
        let good = lex.cost("続投が決まった", "ぞくとうがきまった").unwrap();
        let bad = lex.cost("続頭が決まった", "ぞくとうがきまった").unwrap();
        assert!((good - (15.0 + 3.0 + 10.0 + 3.5)).abs() < 1e-4, "{good}");
        assert!(bad > good + 5.0, "{bad} vs {good}");
        // a kanji the reading cannot take next to a word that took it
        let extra = lex.cost("き今日", "きょう").unwrap();
        assert!(extra >= KANA_COST + UNKNOWN_COST, "{extra}");
        // a kana out of place spells nothing
        assert_eq!(lex.cost("続投を", "ぞくとうが"), None);
    }

    #[test]
    fn a_reading_converts_to_the_cheapest_words() {
        let table = format!(
            "{TABLE}大島\tおおしま\t12.0\tpropn\n村\tむら\t10.0\tnoun\n大島村\tおおしまむら\t18.3\tpropn\n\
             大\tおお\t14.0\tpref\n島\tしま\t11.0\tnoun\n"
        );
        let lex = Lexicon::from_table(&table);
        let mut got = Vec::new();
        lex.reading_prefixes("おおしまむら", |len, s, e| {
            got.push((len, s.to_string(), e.cost))
        });
        assert_eq!(got[0], (6, "大".to_string(), 14.0));
        assert!(got.iter().any(|(_, s, _)| s == "大島村"));
        let out = lex.convert("おおしまむら", 3);
        assert_eq!(out[0].0, "大島村");
        assert!((out[0].1 - 18.3).abs() < 1e-4);
        // 大島 + 村 is the same surface again, not repeated
        assert_eq!(out[1].0, "大島むら");
        // kana the lexicon has no word for come as typed
        let out = lex.convert("ぞくとうがきまった", 1);
        assert_eq!(out[0].0, "続投が決まった");
        assert_eq!(lex.convert("ん", 2)[0].0, "ん");
    }

    #[test]
    fn a_noun_is_one_of_doing_by_its_class() {
        let connection = format!("5\n{}", "0\n".repeat(25));
        let table = "計算\tけいさん\t9.2\tnoun\t\t1\t1\n\
                     変換\tへんかん\t10.1\tnoun\t\t4\t4\n\
                     委譲\tいじょう\t14.0\tnoun\t\t1\t1\n\
                     製革\tせいかく\t17.1\tnoun\t\t1\t1\n\
                     効果\tこうか\t7.8\tnoun\t\t2\t2\n\
                     可能\tかのう\t7.6\tnoun\t\t3\t3\n\
                     異常\tいじょう\t9.6\tnoun\t\t3\t3\n\
                     異常\tいじょう\t14.9\tnoun\t\t2\t2\n\
                     仕様\tしよう\t10.5\tnoun\t\t4\t4\n";
        let lex = Lexicon::from_bytes(Bytes::Owned(
            Lexicon::build(table, Some(&connection)).unwrap(),
        ))
        .unwrap();
        assert!(lex.is_what_one_does("委譲"));
        assert!(lex.starts_with_an_act("製革する") && !lex.is_what_one_does("製革"));
        assert!(!lex.is_what_one_does("異常"));
        for (word, nothing) in [
            ("異常", true),
            ("効果", true),
            ("委譲", false),
            ("仕様", false),
            ("無い", false),
        ] {
            assert_eq!(lex.is_nothing_one_does(word), nothing, "{word}");
        }
    }

    #[test]
    fn a_form_nothing_but_an_ending_follows_is_left_open() {
        let table = "買い\tかい\t9.5\tnoun\t\t1\t1\n\
                     書い\tかい\t9.0\tverb\t\t2\t2\n\
                     酌い\tかい\t9.0\tverb\t\t2\t2\n\
                     酌い\tかい\t11.0\tnoun\t\t1\t1\n\
                     た\tた\t3.5\taux\t\t3\t3\n\
                     で\tで\t3.0\tpart\t\t4\t4\n\
                     と\tと\t3.0\tpart\t\t4\t4\n\
                     人\tひと\t8.0\tnoun\t\t1\t1\n\
                     書き\tかき\t9.0\tverb\t\t5\t5\n\
                     ます\tます\t4.0\taux\t\t6\t6\n";
        let mut connection = String::from("7\n");
        for r in 0..7 {
            for l in 0..7 {
                let c = if r == 2 && l != 3 || r == 5 && l != 6 {
                    6.0
                } else {
                    0.5
                };
                connection.push_str(&format!("{c}\n"));
            }
        }
        let lex = Lexicon::from_bytes(Bytes::Owned(
            Lexicon::build(table, Some(&connection)).unwrap(),
        ))
        .unwrap();
        let left_open = |lex: &Lexicon, s: &str, r: &str| lex.judged(s, r).unwrap().3;
        assert_eq!(left_open(&lex, "書い", "かい"), LEFT_OPEN);
        assert_eq!(left_open(&lex, "で書い", "でかい"), LEFT_OPEN);
        assert_eq!(left_open(&lex, "書いた", "かいた"), 0.0);
        assert_eq!(left_open(&lex, "買い", "かい"), 0.0);
        let either = left_open(&lex, "酌い", "かい");
        assert!((either - 2.0).abs() < 1e-4, "{either}");
        assert_eq!(left_open(&lex, "書き", "かき"), 0.0);
        assert_eq!(left_open(&lex, "無", "かい"), 0.0);
        let plain = Lexicon::from_table("書い\tかい\t9.0\tverb\nと\tと\t3.0\tpart\n");
        assert_eq!(left_open(&plain, "書い", "かい"), 0.0);
    }

    #[test]
    fn a_word_costs_by_the_word_before_it() {
        // ids: 0 the start, 1 a noun, 2 a verb's form before た, 3 its form
        // before ます, 4 た; た after 2 is cheap, after 1 or 3 dear
        let table = "貝\tかい\t8.5\tnoun\t\t1\t1\n\
                     書い\tかい\t9.0\tverb\t\t2\t2\n\
                     書き\tかき\t9.0\tverb\t\t3\t3\n\
                     柿\tかき\t8.5\tnoun\t\t1\t1\n\
                     た\tた\t3.5\taux\t\t4\t4\n";
        let mut connection = String::from("5\n");
        for r in 0..5 {
            for l in 0..5 {
                let c = if l == 4 && r != 2 { 6.0 } else { 1.0 };
                connection.push_str(&format!("{c}\n"));
            }
        }
        let bytes = Lexicon::build(table, Some(&connection)).unwrap();
        let lex = Lexicon::from_bytes(Bytes::Owned(bytes)).unwrap();
        let e = lex.get("書い");
        assert_eq!((e[0].lid, e[0].rid), (2, 2));
        let (verb, noun) = (
            lex.cost("書いた", "かいた").unwrap(),
            lex.cost("貝た", "かいた").unwrap(),
        );
        assert!(verb + 4.0 < noun, "{verb} vs {noun}");
        assert_eq!(lex.convert("かいた", 1)[0].0, "書いた");
        // alone, the cheaper word
        assert_eq!(lex.convert("かい", 1)[0].0, "貝");
        // a prefix does not end the reading if a word can
        assert_eq!(CLASSES[PREFIX], "pref");
        let more = format!("{table}各\tかく\t8.0\tpref\t\t1\t1\n書く\tかく\t9.0\tverb\t\t2\t2\n");
        let lex = Lexicon::from_bytes(Bytes::Owned(
            Lexicon::build(&more, Some(&connection)).unwrap(),
        ))
        .unwrap();
        assert_eq!(lex.convert("かく", 1)[0].0, "書く");
        let prefix = lex.cost("各", "かく").unwrap();
        assert!((prefix - lex.cost("書く", "かく").unwrap() - (PREFIX_LAST - 1.0)).abs() < 1e-4);
        // without the connection table, as before
        let flat = Lexicon::from_table(table);
        assert_eq!(flat.convert("かいた", 1)[0].0, "貝た");
        assert_eq!(flat.get("書い")[0].lid, NO_ID);
    }

    #[test]
    fn typed_digits_letters_and_symbols_spell_themselves() {
        let lex = Lexicon::from_table(TABLE);
        assert_eq!(lex.cost("3、", "3、"), Some(2.0 * TYPED_COST));
        assert!(lex.cost("今日。", "きょう。").is_some());
    }

    #[test]
    fn a_kanji_run_splits_by_its_chars_readings() {
        let table = "東\tとう\t10.0\tnoun\n京\tきょう\t10.0\tnoun\n学\tがく\t10.0\tnoun\n校\tこう\t10.0\tnoun\n人\tひと\t10.0\tnoun\n今日\tきょう\t8.0\tnoun\n";
        let lex = Lexicon::from_table(table);
        assert_eq!(lex.split_reading("東京", "とうきょう"), Some(vec![0, 2]));
        // a small っ at a char's end, a voiced start, 々 as the char before
        assert_eq!(lex.split_reading("学校", "がっこう"), Some(vec![0, 2]));
        assert_eq!(lex.split_reading("人々", "ひとびと"), Some(vec![0, 2]));
        // a word read whole (今日) has no reading of its chars
        assert_eq!(lex.split_reading("今日", "きょう"), None);
    }

    #[test]
    fn many_readings_of_a_long_run_are_split_at_once() {
        let lex =
            Lexicon::from_table("木\tき\t9.0\tnoun\n木\tき\t10.0\tpropn\n木\tもく\t9.0\tnoun\n");
        let text = format!("{}山", "木".repeat(40));
        let reading = format!("{}さん", "き".repeat(40));
        let at = std::time::Instant::now();
        let split = lex.split_by_the_rest(&text, &reading);
        assert_eq!(split, Some((0..=40).collect()));
        assert!(at.elapsed() < std::time::Duration::from_secs(2));
        assert_eq!(class_name(u8::MAX), "");
    }

    #[test]
    fn a_kanji_of_no_reading_takes_what_the_others_leave() {
        let table = "続\tぞく\t9.0\tsuff\n継\tつぐ\t9.0\tverb\n大\tお\t9.0\tpref\n\
                     今\tいま\t9.0\tnoun\n日\tひ\t9.0\tnoun\n本\tほん\t9.0\tnoun\n\
                     営\tえい\t9.0\tnoun\n継続\tけいぞく\t9.0\tnoun\n\
                     運営\tうんえい\t9.0\tnoun\n今日\tきょう\t9.0\tnoun\n";
        let lex = Lexicon::from_table(table);
        let split = |text: &str, reading: &str| lex.split_by_the_rest(text, reading);
        assert_eq!(split("継続", "けいぞく"), Some(vec![0, 2]));
        assert_eq!(split("運営", "うんえい"), Some(vec![0, 2]));
        assert_eq!(split("本省", "ほんしょう"), Some(vec![0, 2]));
        assert_eq!(
            lex.split_run("継続運営", "けいぞくうんえい"),
            Some(vec![0, 2, 4, 6])
        );
        for (text, reading) in [
            ("大人", "おとな"),
            ("今日", "きょう"),
            ("検察", "けんさつ"),
            ("続", "ぞく"),
        ] {
            assert_eq!(split(text, reading), None, "{text}");
        }
        assert_eq!(lex.split_run("今日", "きょう"), Some(vec![0, 0]));
    }

    #[test]
    fn a_reading_a_kanji_has_in_compounds_only_places_it() {
        let table = "回\tかい\t9.0\tsuff\n今\tいま\t9.0\tnoun\n日\tひ\t9.0\tnoun\n\
                     提示\tていじ\t9.0\tnoun\n撤回\tてっかい\t9.0\tnoun\n\
                     今日\tきょう\t9.0\tnoun\n";
        let lex = Lexicon::from_table(table);
        assert_eq!(lex.split_reading("提示", "ていじ"), Some(vec![0, 2]));
        assert_eq!(lex.split_reading("撤回", "てっかい"), Some(vec![0, 2]));
        assert_eq!(lex.split_reading("今日", "きょう"), None);
    }

    #[test]
    fn a_text_is_read_by_its_cheapest_words() {
        let table = "今日\tきょう\t8.0\tnoun\n今\tいま\t9.0\tnoun\n日\tひ\t9.0\tnoun\n\
                     会社\tかいしゃ\t8.0\tnoun\n行\tい\t9.0\tverb\n";
        let lex = Lexicon::from_table(table);
        let read = |text: &str| lex.reading_of_text(text);
        assert_eq!(
            read("今日はカイシャ、会社へ行く。").as_deref(),
            Some("きょうはかいしゃ、かいしゃへいく。")
        );
        assert_eq!(read("今日のPC").as_deref(), Some("きょうのPC"));
        assert_eq!(read("鬱"), None);
        assert_eq!(read("").as_deref(), Some(""));
    }

    #[test]
    fn a_text_reads_as_a_reading_by_its_words_and_chars() {
        let table = "空\tそら\t9.0\tnoun\n青空\tあおぞら\t9.0\tnoun\n宇宙\tそら\t15.0\tnoun\n\
                     淹れ\tいれ\t9.0\tverb\n今日\tきょう\t8.0\tnoun\n川\tかわ\t9.0\tnoun\n\
                     小\tお\t9.0\tpref\n";
        let lex = Lexicon::from_table(table);
        for (text, reading) in [
            ("空", "そら"),
            ("宇宙", "そら"),
            ("淹れて", "いれて"),
            ("今日は", "きょうは"),
            ("小川", "おがわ"),
        ] {
            assert!(lex.reads_as(text, reading), "{text}");
        }
        for (text, reading) in [
            ("青空", "そら"),
            ("空", "ぞら"),
            ("淹れ", "いれて"),
            ("", "そら"),
        ] {
            assert!(!lex.reads_as(text, reading), "{text}");
        }
    }

    #[test]
    fn a_word_is_listed_with_the_function_words_that_attach_to_its_class() {
        let lex = Lexicon::from_table(
            "域\tいき\t10.0\tnoun\n行き\tいき\t9.0\tverb\nます\tます\t4.0\taux\n\
             足\tあし\t9.0\tnoun\n明日\tあした\t8.0\tnoun\nた\tた\t4.0\taux\nに\tに\t3.0\tpart\n\
             端\tはし\t9.0\tnoun\n派し\tはし\t9.0\tverb\nを\tを\t3.0\tpart\n\
             学生\tがくせい\t9.0\tnoun\nです\tです\t4.0\taux\n\
             資料\tしりょう\t9.0\tnoun\nし料\tしりょう\t12.0\tnoun\nご飯\tごはん\t9.0\tnoun\n\
             静か\tしずか\t10.0\tadjn\n静香\tしずか\t9.0\tpropn\nな\tな\t4.0\taux\n\
             静\tしず\t9.0\tpropn\nかな\tかな\t6.0\tpart\n\
             乾い\tかわい\t9.0\tverb\nが\tが\t3.0\tpart\nて\tて\t3.0\tpart\n\
             破っ\tやぶっ\t9.0\tverb\nと\tと\t3.0\tpart\n\
             開い\tあい\t9.0\tverbta\n泳い\tおよい\t9.0\tverbda\nだ\tだ\t4.0\taux\nた\tた\t4.0\taux\n\
             目標\tもくひょう\t9.0\tnoun\n目ひょう\tもくひょう\t12.0\tnoun\n\
             愛国\tあいこく\t9.0\tnoun\n",
        );
        let words = |r: &str| -> Vec<String> {
            lex.word_candidates(r).into_iter().map(|(w, _)| w).collect()
        };
        let listed = words("いきます");
        assert!(listed.contains(&"行きます".to_string()), "{listed:?}");
        assert!(!listed.contains(&"域ます".to_string()), "{listed:?}");
        let listed = words("あしたに");
        assert!(listed.contains(&"明日に".to_string()), "{listed:?}");
        assert!(!listed.contains(&"足たに".to_string()), "{listed:?}");
        let listed = words("はしを");
        assert!(listed.contains(&"端を".to_string()), "{listed:?}");
        assert!(!listed.contains(&"派しを".to_string()), "{listed:?}");
        let listed = words("がくせいです");
        assert!(listed.contains(&"学生です".to_string()), "{listed:?}");
        let listed = words("しりょうを");
        assert!(listed.contains(&"資料を".to_string()), "{listed:?}");
        assert!(!listed.contains(&"し料を".to_string()), "{listed:?}");
        let listed = words("ごはんを");
        assert!(listed.contains(&"ご飯を".to_string()), "{listed:?}");
        let listed = words("しずかな");
        assert!(listed.contains(&"静かな".to_string()), "{listed:?}");
        let listed = words("かわいが");
        assert!(!listed.contains(&"乾いが".to_string()), "{listed:?}");
        let listed = words("かわいて");
        assert!(listed.contains(&"乾いて".to_string()), "{listed:?}");
        assert!(!words("あいだ").contains(&"開いだ".to_string()));
        assert!(words("あいた").contains(&"開いた".to_string()));
        assert!(words("およいだ").contains(&"泳いだ".to_string()));
        assert!(!words("およいた").contains(&"泳いた".to_string()));
        let listed = words("やぶっと");
        assert!(listed.is_empty(), "{listed:?}");
        let listed = words("もくひょうを");
        assert!(listed.contains(&"目標を".to_string()), "{listed:?}");
        let cost = |r: &str, w: &str| {
            lex.word_candidates(r)
                .into_iter()
                .find(|(t, _)| t == w)
                .map(|(_, c)| c)
        };
        assert_eq!(cost("しずかな", "静かな"), Some(14.0));
        assert!(!listed.contains(&"静香な".to_string()), "{listed:?}");
    }

    #[test]
    fn a_run_of_words_splits_by_its_words_where_its_chars_do_not() {
        let table = "学\tがく\t10.0\tnoun\n校\tこう\t10.0\tnoun\n明日\tあした\t8.0\tnoun\n\
                     日本\tにほん\t8.0\tnoun\n日本語\tにほんご\t8.0\tnoun\n語\tご\t10.0\tnoun\n\
                     入\tにゅう\t10.0\tnoun\n力\tりょく\t10.0\tnoun\n今日\tきょう\t8.0\tnoun\n";
        let lex = Lexicon::from_table(table);
        assert_eq!(lex.split_reading("明日学校", "あしたがっこう"), None);
        assert_eq!(
            lex.split_words("明日学校", "あしたがっこう"),
            Some(vec![0, 0, 3, 5])
        );
        assert_eq!(
            lex.split_words("日本語入力", "にほんごにゅうりょく"),
            Some(vec![0, 0, 3, 4, 7])
        );
        assert_eq!(lex.split_words("今日", "きょう"), Some(vec![0, 0]));
        assert_eq!(lex.split_words("学校", "がっこう"), Some(vec![0, 2]));
        assert_eq!(lex.split_words("明日学校", "あしたがっこ"), None);
    }

    #[test]
    fn a_reading_of_one_word_lists_its_words() {
        let table = format!(
            "{TABLE}研修\tけんしゅう\t9.4\tnoun\n検収\tけんしゅう\t14.6\tnoun\nを\tを\t3.0\tpart\n\
             謙\tけんしゅう\t25.7\tnoun\n見込み\tみこみ\t10.0\tnoun\n"
        );
        let lex = Lexicon::from_table(&table);
        let words = |r: &str| -> Vec<String> {
            lex.word_candidates(r).into_iter().map(|(w, _)| w).collect()
        };
        // cheapest first, those WORD_MARGIN dearer than the cheapest left out
        assert_eq!(words("けんしゅう"), ["研修", "検収"]);
        assert_eq!(
            lex.words("けんしゅう", 2),
            [("研修".to_string(), 9.4), ("検収".to_string(), 14.6)]
        );
        assert_eq!(words("けんしゅうを"), ["研修を", "検収を"]);
        assert_eq!(words("きょう？"), ["今日？"]);
        // a particle alone is its own word; after a word it is the rest
        assert_eq!(words("が"), ["が"]);
        // more after the word than it has, or a rest that leans on it, is no
        // reading of one word
        assert!(words("ぞくとうがきまった").is_empty());
        assert!(words("みこみっと").is_empty());
        assert!(words("ぞくがきまった").is_empty());
        assert!(words("ほげ").is_empty());
    }

    #[test]
    fn a_word_and_a_particle_read_as_another_word_lists_both() {
        let table = format!(
            "{TABLE}教派\tきょうは\t15.2\tnoun\n強\tきょう\t11.3\tnoun\n京\tきょう\t12.7\tnoun\n\
             は\tは\t3.0\tpart\n県\tけん\t9.0\tnoun\n研修\tけんしゅう\t9.4\tnoun\n"
        );
        let lex = Lexicon::from_table(&table);
        let words = |r: &str| -> Vec<String> {
            lex.word_candidates(r).into_iter().map(|(w, _)| w).collect()
        };
        assert_eq!(words("きょうは"), ["今日は", "強は", "教派", "京は"]);
        assert_eq!(words("けんしゅう"), ["研修"]);
        assert_eq!(
            words("きょうはが"),
            ["今日はが", "強はが", "教派が", "京はが"]
        );
    }

    #[test]
    fn an_inflected_word_takes_only_function_words_after_it() {
        let lex = Lexicon::from_table(
            "開始\tかいし\t9.0\tnoun\n介し\tかいし\t10.0\tverb\nた\tた\t3.5\taux\n\
             する\tする\t4.0\tverb\n",
        );
        let words = |r: &str| -> Vec<String> {
            lex.word_candidates(r).into_iter().map(|(w, _)| w).collect()
        };
        assert_eq!(words("かいしする"), ["開始する"]);
        assert!(words("かいした").contains(&"介した".to_string()));
    }

    #[test]
    fn a_word_of_one_kana_takes_no_particle_off_a_longer_word() {
        let lex = Lexicon::from_table(
            "岸\tきし\t9.0\tnoun\n木\tき\t9.0\tnoun\nし\tし\t3.0\tpart\nを\tを\t3.0\tpart\n",
        );
        let words = |r: &str| -> Vec<String> {
            lex.word_candidates(r).into_iter().map(|(w, _)| w).collect()
        };
        assert_eq!(words("きし"), ["岸"]);
        assert_eq!(words("きを"), ["木を"]);
    }

    #[test]
    fn a_reading_of_a_kana_or_two_lists_its_one_char_words() {
        let table = "亜\tあ\t12.7\tnoun\n阿\tあ\t23.7\tsym\nあ\tあ\t10.9\tintj\n\
                     a\tあ\t23.7\tnoun\n○\tまる\t9.0\tsym\n丸\tまる\t10.0\tnoun\n\
                     円\tまる\t15.0\tnoun\n丸い\tまるい\t9.0\tadj\n";
        let lex = Lexicon::from_table(table);
        let chars =
            |r: &str| -> Vec<String> { lex.char_words(r).into_iter().map(|(w, _)| w).collect() };
        // however dear, kanji only (阿 of the symbols' class, as Mozc has
        // single kanji): not the kana, a Latin letter or a symbol
        assert_eq!(chars("あ"), ["亜", "阿"]);
        assert_eq!(chars("まる"), ["丸", "円"]);
        // three kana are a word's reading, not a char's
        assert!(chars("まるい").is_empty());
    }

    #[test]
    fn the_words_of_a_reading_cost_a_surface_as_the_surface_s_own_words_do() {
        let table = "検収\tけんしゅう\t12.0\tnoun\n研修\tけんしゅう\t10.0\tnoun\n\
                     担当\tたんとう\t9.0\tnoun\n者\tしゃ\t8.0\tsuff\n者\tもの\t9.0\tnoun\n\
                     の\tの\t3.0\tpart\n人\tひと\t7.0\tnoun\n";
        let lex = Lexicon::from_table(table);
        let reading = "けんしゅうたんとうしゃの";
        let surfaces = [
            "研修担当者の",
            "検収担当者の",
            "検収担当ものの",
            "ケンシュウ担当者の",
            "人の",
        ];
        let read = |s: &str| (lex.compound_shape(s, reading), lex.reads_as(s, reading));
        let own: Vec<_> = surfaces.iter().map(|s| read(s)).collect();
        lex.reading_words(reading);
        let shared: Vec<_> = surfaces.iter().map(|s| read(s)).collect();
        assert_eq!(own, shared);
        assert!(own[0].1 && own[1].1 && !own[4].1);
        lex.reading_words("ひとびと");
        assert!(lex.reads_as("人びと", "ひとびと"));
        assert!(lex.reads_as("人人", "ひとびと"));
    }

    #[test]
    fn a_long_reading_s_words_cost_a_surface_as_the_surface_s_own_words_do() {
        let drawn = "ー".repeat(24);
        let table = format!(
            "検収\tけんしゅう\t12.0\tnoun\n研修\tけんしゅう\t10.0\tnoun\n\
             担当\tたんとう\t9.0\tnoun\n者\tしゃ\t8.0\tsuff\n\
             の\tの\t3.0\tpart\n波\tなみ{drawn}\t5.0\tnoun\n"
        );
        let lex = Lexicon::from_table(&table);
        let reading = format!("けんしゅうたんとうしゃのなみ{drawn}のけんしゅう");
        let surfaces = [
            "研修担当者の波の検収",
            "検収担当者の波の研修",
            "ケンシュウ担当者の波の研修",
            "研修担当者の波",
        ];
        let read = |s: &str| lex.cost_and_shape(s, &reading);
        let own: Vec<_> = surfaces.iter().map(|s| read(s)).collect();
        lex.reading_words(&reading);
        let shared: Vec<_> = surfaces.iter().map(|s| read(s)).collect();
        assert_eq!(own, shared);
        assert!(own[0].is_some() && own[3].is_none());
    }

    #[test]
    fn a_small_kana_does_not_make_a_reading_longer() {
        let lex = Lexicon::from_table(
            "賞\tしょう\t10.0\tnoun\n昇\tしょう\t15.3\tpropn\n諸派\tしょは\t15.0\tnoun\n",
        );
        let chars =
            |r: &str| -> Vec<String> { lex.char_words(r).into_iter().map(|(w, _)| w).collect() };
        assert_eq!(chars("しょう"), ["賞", "昇"]);
        assert!(chars("しょうり").is_empty());
    }

    #[test]
    fn a_short_reading_has_the_words_past_the_first_too() {
        let mut table = String::new();
        for i in 0..40u32 {
            let c = char::from_u32(0x4E00 + i).unwrap();
            table.push_str(&format!("{c}\tこう\t{}\tnoun\n", 9.0 + i as f32 * 0.1));
        }
        table.push_str("請う\tこう\t15.2\tverb\nKOU\tこう\t15.3\tnoun\n");
        table.push_str("講う\tこう\t29.0\tverb\n");
        let lex = Lexicon::from_table(&table);
        assert_eq!(lex.more_words("こう"), ["請う"]);
        assert!(!lex.word_candidates("こう").iter().any(|w| w.0 == "請う"));
        assert!(lex.more_words("こうこう").is_empty());
        assert!(lex.more_words("い").is_empty());
    }

    #[test]
    fn a_longer_reading_has_its_one_kanji_words_however_dear() {
        let lex = Lexicon::from_table(
            "違い\tちがい\t8.5\tnoun\n違\tちがい\t21.7\tsym\n稚貝\tちがい\t16.0\tnoun\n\
             承\tうけたまわる\t21.7\tsym\n承る\tうけたまわる\t12.0\tverb\n",
        );
        assert!(!lex.word_candidates("ちがい").iter().any(|w| w.0 == "違"));
        assert_eq!(lex.more_words("ちがい"), ["違"]);
        assert!(lex.more_words("ちがいを").is_empty());
        assert!(lex.more_words("うけたまわる").is_empty());
    }

    #[test]
    fn a_partial_lexicon_keeps_the_commoner_words_and_says_so() {
        let table = "今日\tきょう\t8.7\tnoun\n京\tきょう\t12.7\tpropn\n\
                     卿\tきょう\t16.2\tnoun\n京\tみやこ\t21.0\tnoun\n\
                     教会\tきょうかい\t16.5\tnoun\n";
        let full = Lexicon::from_bytes(Bytes::Owned(Lexicon::build(table, None).unwrap())).unwrap();
        assert!(!full.partial());
        assert_eq!(full.len(), 5);
        let part = Lexicon::from_bytes(Bytes::Owned(
            Lexicon::build_partial(table, None, 15.0).unwrap(),
        ))
        .unwrap();
        assert!(part.partial());
        // the dear word goes, the one-char kanji stay with every reading
        assert_eq!(part.len(), 4);
        let words: Vec<String> = part
            .word_candidates("きょう")
            .into_iter()
            .map(|(w, _)| w)
            .collect();
        assert!(
            words.contains(&"京".to_string()) && words.contains(&"卿".to_string()),
            "{words:?}"
        );
        assert!(!part
            .word_candidates("きょうかい")
            .iter()
            .any(|(w, _)| w == "教会"));
        assert!(part.cost("京", "みやこ").is_some());
        let packed = Lexicon::from_bytes(Bytes::Owned(
            Lexicon::build_packed(table, None, Some(15.0)).unwrap(),
        ))
        .unwrap();
        assert!(packed.partial());
        assert_eq!(packed.len(), 4);
    }

    #[cfg(windows)]
    #[test]
    fn a_lexicon_found_sound_is_not_read_through_again_until_it_changes() {
        let dir = std::env::temp_dir().join(format!("setsuna-lex-mark-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (path, cache) = (dir.join("a.lexicon"), dir.join("cache"));
        let table = "今日\tきょう\t8.0\tnoun\n京\tきょう\t11.0\tnoun\n会\tかい\t9.0\tnoun\n";
        let sound = Lexicon::build_packed(table, None, None).unwrap();
        let mut damaged = sound.clone();
        let entries = u32::from_le_bytes(sound[48 + 8 * 9..][..4].try_into().unwrap()) as usize;
        damaged[entries..entries + 4].fill(0xff);
        let marks = || {
            std::fs::read_dir(&cache)
                .map(|d| d.flatten().map(|e| e.file_name()).collect::<Vec<_>>())
                .unwrap_or_default()
        };
        let at = |secs: u64| {
            let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            f.set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(secs))
                .unwrap();
        };
        std::fs::write(&path, &damaged).unwrap();
        at(1_000);
        assert!(Lexicon::open_with(&path, Some(&cache)).is_err());
        assert!(marks().is_empty());
        std::fs::write(&path, &sound).unwrap();
        at(2_000);
        assert!(Lexicon::open_with(&path, Some(&cache)).is_ok());
        let first = marks();
        assert_eq!(first.len(), 1);
        std::fs::write(&path, &damaged).unwrap();
        at(2_000);
        assert!(Lexicon::open_with(&path, Some(&cache)).is_ok());
        assert!(Lexicon::open_with(&path, None).is_err());
        at(3_000);
        assert!(Lexicon::open_with(&path, Some(&cache)).is_err());
        std::fs::write(&path, &sound).unwrap();
        at(4_000);
        assert!(Lexicon::open_with(&path, Some(&cache)).is_ok());
        assert_eq!(marks().len(), 1);
        assert_ne!(marks(), first);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What a lexicon answers, to compare one file with another: its
    /// entries by surface and by reading, conversions, costs, words and
    /// splits for `texts` (surface, reading).
    fn answers(lex: &Lexicon, texts: &[(&str, &str)]) -> Vec<String> {
        let mut out = Vec::new();
        for &(surface, reading) in texts {
            lex.prefixes(surface, |len, e| {
                out.push(format!("p {surface} {len} {e:?}"))
            });
            lex.reading_prefixes(reading, |len, s, e| {
                out.push(format!("r {reading} {len} {s} {e:?}"))
            });
            // costs to a tenth of a nat: the connection costs are a byte each
            let conversions: Vec<(String, f32)> = lex
                .convert(reading, 5)
                .into_iter()
                .map(|(s, c)| (s, (c * 10.0).round()))
                .collect();
            out.push(format!("c {conversions:?}"));
            let cost = lex.cost(surface, reading).map(|c| (c * 10.0).round());
            out.push(format!("k {surface} {reading} {cost:?}"));
            out.push(format!("w {:?}", lex.word_candidates(reading)));
            out.push(format!("h {:?}", lex.char_words(reading)));
            out.push(format!("s {:?}", lex.split_reading(surface, reading)));
        }
        out
    }

    #[test]
    fn a_packed_lexicon_answers_as_the_flat_one() {
        let table = format!(
            "{TABLE}大島\tおおしま\t12.0\tpropn\t\t1\t1\n村\tむら\t10.0\tnoun\t\t1\t1\n\
             大島村\tおおしまむら\t18.3\tpropn\t\t1\t1\n大\tおお\t14.0\tpref\t\t3\t3\n\
             島\tしま\t11.0\tnoun\t\t1\t1\n書い\tかい\t9.0\tverb\t\t2\t2\n貝\tかい\t8.5\tnoun\t\t1\t1\n\
             た\tた\t3.5\taux\t\t4\t4\n東\tとう\t10.0\tnoun\t\t1\t1\n京\tきょう\t10.0\tnoun\t\t1\t1\n\
             亜\tあ\t17.0\tnoun\t\t1\t1\n阿\tあ\t18.5\tsym\t\t1\t1\n"
        );
        let mut connection = String::from("5\n");
        for r in 0..5 {
            for l in 0..5 {
                let c = if l == 4 && r != 2 {
                    6.0
                } else {
                    1.0 + 0.3 * (r + l) as f64
                };
                connection.push_str(&format!("{c}\n"));
            }
        }
        let flat = Lexicon::from_bytes(Bytes::Owned(
            Lexicon::build(&table, Some(&connection)).unwrap(),
        ))
        .unwrap();
        let packed = Lexicon::from_bytes(Bytes::Owned(
            Lexicon::build_packed(&table, Some(&connection), None).unwrap(),
        ))
        .unwrap();
        assert_eq!(
            (packed.len(), packed.keys, packed.ids),
            (flat.len(), flat.keys, flat.ids)
        );
        let texts = [
            ("続投が決まった", "ぞくとうがきまった"),
            ("大島村", "おおしまむら"),
            ("書いた", "かいた"),
            ("東京", "とうきょう"),
            ("今日", "きょう"),
            ("亜", "あ"),
            ("続頭", "ぞくとう"),
            ("", ""),
            ("ん", "ん"),
        ];
        assert_eq!(answers(&packed, &texts), answers(&flat, &texts));
        // more than 256 chars: codes of one byte or two by how common
        let mut many = String::new();
        for k in 0..400u32 {
            let c = char::from_u32(0x4E00 + k).unwrap();
            let r = ["あ", "い", "う", "え", "お"][k as usize % 5];
            many.push_str(&format!(
                "{c}\t{r}{}\t{}.0\tnoun\n",
                "か".repeat(k as usize % 3),
                k % 20
            ));
            if k % 7 == 0 {
                // a common char: in many surfaces
                many.push_str(&format!("{c}一\t{r}いち\t9.0\tnoun\n"));
            }
        }
        let flat = Lexicon::from_bytes(Bytes::Owned(Lexicon::build(&many, None).unwrap())).unwrap();
        let packed = Lexicon::from_bytes(Bytes::Owned(
            Lexicon::build_packed(&many, None, None).unwrap(),
        ))
        .unwrap();
        let texts: Vec<(String, String)> = (0..400u32)
            .step_by(13)
            .map(|k| {
                let c = char::from_u32(0x4E00 + k).unwrap();
                (
                    format!("{c}一"),
                    format!("{}かいち", ["あ", "い", "う", "え", "お"][k as usize % 5]),
                )
            })
            .collect();
        let texts: Vec<(&str, &str)> = texts
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        assert_eq!(answers(&packed, &texts), answers(&flat, &texts));
        assert_eq!(packed.get("丂").len(), flat.get("丂").len());
        // readings of more than 256 chars too
        let mut odd = String::new();
        for k in 0..300u32 {
            let c = char::from_u32(0x4E00 + k).unwrap();
            let d = char::from_u32(0x3400 + k).unwrap();
            let r = ["あ", "い", "う"][k as usize % 3];
            odd.push_str(&format!("{c}\t{d}{r}\t{}.0\tnoun\n", k % 20));
        }
        let flat = Lexicon::from_bytes(Bytes::Owned(Lexicon::build(&odd, None).unwrap())).unwrap();
        let packed = Lexicon::from_bytes(Bytes::Owned(
            Lexicon::build_packed(&odd, None, None).unwrap(),
        ))
        .unwrap();
        let texts: Vec<(String, String)> = (0..300u32)
            .step_by(11)
            .map(|k| {
                let c = char::from_u32(0x4E00 + k).unwrap();
                let d = char::from_u32(0x3400 + k).unwrap();
                (
                    c.to_string(),
                    format!("{d}{}", ["あ", "い", "う"][k as usize % 3]),
                )
            })
            .collect();
        let texts: Vec<(&str, &str)> = texts
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        assert_eq!(answers(&packed, &texts), answers(&flat, &texts));
        // a char no surface has, a reading no word has
        assert!(packed.get("無").is_empty());
        assert!(packed.words("ぬ", 3).is_empty());
    }

    #[test]
    fn words_only_conversions_list_compounds_of_homophones_without_stray_kana() {
        let lex = Lexicon::from_table(
            "研修員\tけんしゅういん\t13.4\tnoun\n研修\tけんしゅう\t8.8\tnoun\n\
             検収\tけんしゅう\t14.0\tnoun\n院\tいん\t11.0\tsuff\n印\tいん\t13.6\tsuff\n\
             員\tいん\t10.4\tsuff\n件\tけん\t9.3\tnoun\n衆院\tしゅういん\t13.8\tnoun\n\
             いん\tいん\t12.0\tnoun\nん\tん\t3.0\taux\n研修医\tけんしゅうい\t12.0\tnoun\n",
        );
        let found = lex.convert_words("けんしゅういん", 15);
        let words: Vec<String> = found.iter().map(|(w, _, _)| w.clone()).collect();
        assert_eq!(words[0], "研修員", "{words:?}");
        for w in ["研修院", "検収印"] {
            assert!(words.contains(&w.to_string()), "{w} not in {words:?}");
        }
        for w in ["研修いん", "研修医ん"] {
            assert!(!words.contains(&w.to_string()), "{w} in {words:?}");
        }
        let cost = |w: &str| found.iter().find(|x| x.0 == w).map(|x| x.1);
        assert!(
            cost("件衆院").is_none_or(|c| cost("検収印").is_some_and(|k| k < c)),
            "{found:?}"
        );
    }
}
