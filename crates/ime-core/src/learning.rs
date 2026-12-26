//! Learning of the user's candidate choices, and reranking by them.
//!
//! When the user commits a candidate other than the first one shown, the
//! choice is recorded as (reading, chosen, rejected), `rejected` being the
//! candidate that was on top. A later candidate list is reranked by every
//! recorded choice whose reading is similar enough to the current one:
//!
//! ```text
//! bonus(c) = Σ sim(R, r_i) · w_i · (cos(c, chosen_i) − cos(c, rejected_i)) / span_i
//! score(c) = −rank(c) / n + strength · SCALE · bonus(c)
//! ```
//!
//! `sim` and `cos` are cosine similarities of character-bigram count
//! vectors, `span_i = 1 − cos(chosen_i, rejected_i)` scales the difference so
//! the chosen surface itself gets +1 and the rejected one −1, and
//! `w_i = 1 + ln(count_i)` grows with repeated choices. What the chosen and
//! rejected surfaces share cancels out, so on a similar reading only the part
//! the user chose between (貴社 / 記者) counts.
//!
//! The best-scoring candidate moves to the top when it outscores the current
//! top; every other candidate keeps the engine's order. (Sorting the whole
//! list by score let misconversions that merely share the chosen characters,
//! 意志をつ伝えたい / 医志を伝えたい, jump over the engine's real
//! alternatives.) `SCALE` (0.3) keeps learning from overriding the model
//! elsewhere: with the default strength 1.0 a choice learned for the same
//! reading still moves its candidate to the top (its sentence and its words
//! both count), but a word choice in another sentence moves a candidate only
//! from the first 60% of the list until it is chosen again (w grows), and a
//! choice learned on a similar reading only one near the top.
//!
//! Each choice also yields word-level choices (`words`): the words the two
//! surfaces differ in, with their reading and up to two reading chars on
//! each side (きしゃ: 記者 -> 貴社, before にれ). A word choice applies wherever
//! its reading recurs next to the same context on one side (a reading of six
//! chars or more anywhere), however different the rest of the reading is,
//! and adds +w / -w to the candidates that write the chosen word / another
//! one (the rejected one, or any other word) at that place of the reading,
//! when one of the list writes another there (`word_bonuses`). A candidate
//! list is reranked when a sentence-level or a word-level choice applies.
//!
//! What a choice put up need not be in the next list: a sentence put
//! together segment by segment is no candidate of the whole reading's, nor
//! is the chosen word where the engine writes another in every candidate.
//! So the list gets them first (`with_learned_forms`): the chosen sentence
//! of a choice of the same reading, and the first candidate that writes
//! another word where a word choice applies, with its chosen form written
//! there.
//!
//! Choices are appended to `learning.jsonl` in the config directory, one
//! JSON object per line. Every process that loads the IME appends to the
//! same file and reads the lines others appended before reranking, so a
//! choice made in one application applies in the others. Deleting or
//! truncating the file (the settings GUI's "clear") resets the learning.
//!
//! The same choice made again is a line again, and one cancelled (chosen
//! back, Ctrl+Delete) stays in the file, so the file grows for good while
//! what it holds does not. Loading it compacts it (`compact`) when it has
//! more than `COMPACT_FLOOR` lines and more than twice the lines of what is
//! in effect: a first line `{"compacted": <ns>}`, each sentence choice in
//! effect once with its `count` (and `no_words`: its word choices are lines
//! of their own), and each word choice in effect as `{"word": {...},
//! "count": n}`; nothing cancelled or forgotten. It is written to a file of
//! its own and moved over the log, unless the log changed meanwhile (another
//! process appended: compacted another time). Another process sees that
//! the file is another one by its first bytes (or its length going down)
//! and reads it again from the start. A version from before compaction
//! reads a compacted file too: it skips the first line and the word lines,
//! and takes each sentence line as one choice with its word choices, so
//! going back to it loses the counts (each choice is as if made once).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::config::LearningCfg;
use crate::engine_client::EngineResult;
use crate::file_tail::{News, Tail};
use crate::predict::Predictor;

mod words;

/// Sparse character-bigram vector: (bigram key, weight) sorted by key, with
/// unit L2 norm.
type Vector = Vec<(u64, f32)>;

/// What every learned bonus counts for against the model's order (the
/// module doc): 0.3 of what it was, for all strengths alike.
const SCALE: f32 = 0.3;

const BOS: char = '\u{2}';
const EOS: char = '\u{3}';

fn bigrams(s: &str) -> Vector {
    let chars: Vec<char> = std::iter::once(BOS)
        .chain(s.chars())
        .chain(std::iter::once(EOS))
        .collect();
    let mut keys: Vec<u64> = chars
        .windows(2)
        .map(|w| ((w[0] as u64) << 32) | w[1] as u64)
        .collect();
    keys.sort_unstable();
    let mut v: Vector = Vec::with_capacity(keys.len());
    for k in keys {
        match v.last_mut() {
            Some((last, n)) if *last == k => *n += 1.0,
            _ => v.push((k, 1.0)),
        }
    }
    let norm = v.iter().map(|(_, n)| n * n).sum::<f32>().sqrt();
    for (_, n) in &mut v {
        *n /= norm;
    }
    v
}

fn cosine(a: &Vector, b: &Vector) -> f32 {
    let (mut i, mut j, mut dot) = (0, 0, 0.0);
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                dot += a[i].1 * b[j].1;
                i += 1;
                j += 1;
            }
        }
    }
    dot
}

/// One line of `learning.jsonl`: a choice, or (`forget`) that the choices
/// of `chosen` for `reading`, and the word choices inside it, are
/// forgotten (Ctrl+Delete on the candidate, as Mozc deletes it from its
/// history); in a compacted file also its first line (`compacted`) and the
/// word choices (`word`).
#[derive(Debug, Default, Serialize, Deserialize)]
struct Record {
    // without them, a line versions before compaction skip
    #[serde(default, skip_serializing_if = "String::is_empty")]
    reading: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    chosen: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    rejected: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    forget: bool,
    /// Times the choice was made (1 when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    count: Option<u32>,
    /// A sentence choice whose word choices are lines of their own.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    no_words: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    word: Option<words::Word>,
    /// The first line of a compacted file: when it was compacted (ns since
    /// the Unix epoch), which tells it from the file it replaced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    compacted: Option<u128>,
}

/// A file of fewer lines is not compacted.
const COMPACT_FLOOR: usize = 500;

struct Entry {
    /// Times this choice was made; 0 once the opposite choice cancelled it.
    count: u32,
    last: usize,
    /// The reading and the chosen sentence as they are, for a list of the
    /// same reading that lacks it (`with_learned_forms`).
    reading_text: String,
    chosen_text: String,
    rejected_text: String,
    forms: OnceLock<Forms>,
}

struct Forms {
    chosen: Vector,
    rejected: Vector,
    /// `1 − cos(chosen, rejected)`, floored so it never divides by ~0.
    span: f32,
    changed: Vec<String>,
}

impl Entry {
    fn forms(&self) -> &Forms {
        self.forms.get_or_init(|| {
            let chosen = bigrams(&self.chosen_text);
            let rejected = bigrams(&self.rejected_text);
            let span = (1.0 - cosine(&chosen, &rejected)).max(0.05);
            Forms {
                chosen,
                rejected,
                span,
                changed: words::changed(&self.chosen_text, &self.rejected_text),
            }
        })
    }

    fn is_about(&self, reading: &str, shown: &str) -> bool {
        let learned = self.reading_text.as_str();
        let chars = learned.chars().count();
        let same_word = reading == learned
            || chars >= WORD_GOING_ON && reading.starts_with(learned)
            || chars >= SAME_READING && reading.contains(learned);
        let changed = &self.forms().changed;
        same_word || changed.is_empty() || changed.iter().any(|part| shown.contains(part.as_str()))
    }
}

struct WordEntry {
    /// As `Entry::count`.
    count: u32,
    word: words::Word,
}

const SAME_READING: usize = 5;
const WORD_GOING_ON: usize = 3;
const USED_WITHIN: f32 = 3.0;
const USED_OFTEN_WITHIN: f32 = 5.0;

/// A learned choice, by index.
enum Learned {
    Sentence(usize),
    Word(usize),
}

pub struct Learning {
    path: PathBuf,
    strength: f32,
    threshold: f32,
    /// Whether word-level choices apply (`LearningCfg::words`).
    use_words: bool,
    tail: Tail,
    lines: usize,
    entries: Vec<Entry>,
    by_key: HashMap<(String, String, String), usize>,
    choices: usize,
    /// Reading bigram -> entries whose reading has it.
    postings: HashMap<u64, Vec<(u32, f32)>>,
    words: Vec<WordEntry>,
    word_starts: HashMap<(char, char), Vec<usize>>,
    word_key: HashMap<words::Word, usize>,
    loaded: bool,
    ahead: Option<std::thread::JoinHandle<Self>>,
    waited: bool,
    appends: crate::private_file::Appender,
}

impl Learning {
    /// The learning of the default config directory, or `None` when learning
    /// is disabled or there is no config directory.
    pub fn open(cfg: &LearningCfg) -> Option<Self> {
        if !cfg.enabled {
            return None;
        }
        crate::config::Config::learning_path().map(|p| Self::at(p, cfg))
    }

    /// The learning stored at `path` (which need not exist yet), the file
    /// compacted when it is due (the module docs).
    pub fn at(path: PathBuf, cfg: &LearningCfg) -> Self {
        let tail = Tail::of(path.clone());
        Self {
            path,
            strength: cfg.strength,
            threshold: cfg.similarity_threshold,
            use_words: cfg.words,
            tail,
            lines: 0,
            entries: Vec::new(),
            by_key: HashMap::new(),
            choices: 0,
            postings: HashMap::new(),
            words: Vec::new(),
            word_starts: HashMap::new(),
            word_key: HashMap::new(),
            loaded: false,
            ahead: None,
            waited: false,
            appends: Default::default(),
        }
    }

    pub fn load_ahead(&mut self) {
        if self.loaded || self.ahead.is_some() {
            return;
        }
        let cfg = LearningCfg {
            strength: self.strength,
            similarity_threshold: self.threshold,
            words: self.use_words,
            ..LearningCfg::default()
        };
        let mut read = Self::at(self.path.clone(), &cfg);
        self.ahead = std::thread::Builder::new()
            .name("setsuna-learning".into())
            .spawn(move || {
                read.sync_whole();
                read
            })
            .ok();
    }

    fn take_ahead(&mut self) {
        let Some(read) = self.ahead.take().and_then(|ahead| ahead.join().ok()) else {
            return;
        };
        if !self.loaded {
            let appends = std::mem::take(&mut self.appends);
            *self = Self { appends, ..read };
        }
    }

    pub fn open_again(before: Option<Self>, cfg: &LearningCfg) -> Option<Self> {
        let new = Self::open(cfg)?;
        Some(before.filter(|b| b.reads_as(&new)).unwrap_or(new))
    }

    fn reads_as(&self, other: &Self) -> bool {
        self.path == other.path
            && self.strength == other.strength
            && self.threshold == other.threshold
            && self.use_words == other.use_words
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Number of choices in effect.
    pub fn len(&mut self) -> usize {
        self.sync_whole();
        self.entries.iter().filter(|e| e.count > 0).count()
    }

    pub fn is_empty(&mut self) -> bool {
        self.len() == 0
    }

    fn reset(&mut self) {
        self.lines = 0;
        self.entries.clear();
        self.by_key.clear();
        self.postings.clear();
        self.words.clear();
        self.word_starts.clear();
        self.word_key.clear();
    }

    /// Apply the lines appended to the file since the last sync. A file that
    /// shrank or disappeared was cleared, and one that starts otherwise than
    /// it did was compacted (by another process): start over.
    fn sync(&mut self) {
        if !crate::file_tail::is_read(self.ahead.as_ref(), &mut self.waited) {
            return;
        }
        self.take_ahead();
        if self.appends.settle() {
            self.tail.soon();
        }
        let news = self.tail.news();
        self.take(news);
    }

    fn sync_whole(&mut self) {
        self.take_ahead();
        self.appends.settle();
        let news = self.tail.all_news();
        self.take(news);
    }

    fn take(&mut self, news: Option<News>) {
        self.apply_news(news);
        if !self.loaded && self.tail.known() {
            self.loaded = true;
            let live = self.entries.iter().filter(|e| e.count > 0).count()
                + self.words.iter().filter(|w| w.count > 0).count()
                + 1;
            if self.lines > COMPACT_FLOOR && self.lines > 2 * live {
                let _ = self.compact();
            }
        }
    }

    #[cfg(test)]
    fn load(path: PathBuf, cfg: &LearningCfg) -> Self {
        let mut l = Self::at(path, cfg);
        l.loaded = true;
        l.sync_whole();
        l
    }

    fn apply_news(&mut self, news: Option<News>) {
        let Some(news) = news else {
            return;
        };
        if news.anew {
            self.reset();
        }
        for line in news.lines() {
            self.lines += 1;
            if let Ok(rec) = serde_json::from_slice::<Record>(line) {
                self.apply(rec);
            }
        }
    }

    /// Write what is in effect as a compacted file (the module docs) and
    /// move it over the log; false when the log changed meanwhile (another
    /// process appended a line) and was left as it is.
    fn compact(&mut self) -> std::io::Result<bool> {
        if std::fs::metadata(&self.path)?.len() != self.tail.offset() {
            // a line being appended
            return Ok(false);
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let mut out = Vec::new();
        let mut line = |r: &Record| -> std::io::Result<()> {
            serde_json::to_writer(&mut out, r)?;
            out.push(b'\n');
            Ok(())
        };
        line(&Record {
            compacted: Some(now),
            ..Record::default()
        })?;
        let mut keys: Vec<(&(String, String, String), usize)> =
            self.by_key.iter().map(|(k, &i)| (k, i)).collect();
        keys.sort_unstable_by_key(|&(_, i)| self.entries[i].last);
        let count = |n: u32| (n > 1).then_some(n);
        for ((reading, chosen, rejected), i) in keys {
            let n = self.entries[i].count;
            if n > 0 {
                line(&Record {
                    reading: reading.clone(),
                    chosen: chosen.clone(),
                    rejected: rejected.clone(),
                    count: count(n),
                    no_words: true,
                    ..Record::default()
                })?;
            }
        }
        for w in self.words.iter().filter(|w| w.count > 0) {
            line(&Record {
                word: Some(w.word.clone()),
                count: count(w.count),
                ..Record::default()
            })?;
        }
        // under the lock every append takes: another process's line comes
        // after the file is replaced, or before the check that finds it
        // (and is compacted another time); with the lock held elsewhere,
        // another time too
        let offset = self.tail.offset();
        let path = self.path.clone();
        let moved = crate::private_file::try_locked(&self.path, || {
            if std::fs::metadata(&path)?.len() != offset {
                return Ok(false);
            }
            crate::private_file::write(&path, &out).map(|()| true)
        })?;
        if moved == Some(true) {
            self.reset();
            self.tail.restart();
            self.sync_whole();
            return Ok(true);
        }
        Ok(false)
    }

    fn apply(&mut self, r: Record) {
        let n = r.count.unwrap_or(1);
        if r.compacted.is_some() || n == 0 {
            return;
        }
        if let Some(w) = r.word {
            if !crate::date_time::writes_generated(&w.span, &w.chosen) {
                self.apply_word(w, n);
            }
            return;
        }
        if r.forget {
            for i in self.learned(&r.reading, &r.chosen) {
                match i {
                    Learned::Sentence(i) => self.entries[i].count = 0,
                    Learned::Word(i) => self.words[i].count = 0,
                }
            }
            return;
        }
        if r.reading.is_empty()
            || r.chosen.is_empty()
            || r.chosen == r.rejected
            || crate::date_time::writes_generated(&r.reading, &r.chosen)
        {
            return;
        }
        if !r.no_words {
            for w in words::derive(&r.reading, &r.chosen, &r.rejected) {
                self.apply_word(w, n);
            }
        }
        self.apply_sentence(r, n);
    }

    /// Apply a word choice made `n` times.
    fn apply_word(&mut self, w: words::Word, n: u32) {
        if let Some(&i) = self.word_key.get(&words::opposite(&w)) {
            self.words[i].count = 0;
        }
        if let Some(&i) = self.word_key.get(&w) {
            self.words[i].count = self.words[i].count.saturating_add(n);
            return;
        }
        let mut span = w.span.chars();
        if let Some(first) = span.next() {
            self.word_starts
                .entry((first, span.next().unwrap_or('\0')))
                .or_default()
                .push(self.words.len());
        }
        self.word_key.insert(w.clone(), self.words.len());
        self.words.push(WordEntry { count: n, word: w });
    }

    /// Apply a sentence choice made `n` times.
    fn apply_sentence(&mut self, r: Record, n: u32) {
        // Choosing back what was rejected cancels the earlier choice.
        let opposite = (r.reading.clone(), r.rejected.clone(), r.chosen.clone());
        if let Some(&i) = self.by_key.get(&opposite) {
            self.entries[i].count = 0;
        }
        let key = (r.reading, r.chosen, r.rejected);
        if let Some(&i) = self.by_key.get(&key) {
            self.entries[i].count = self.entries[i].count.saturating_add(n);
            self.entries[i].last = self.next_choice();
            return;
        }
        let last = self.next_choice();
        let id = self.entries.len();
        for (k, w) in bigrams(&key.0) {
            self.postings.entry(k).or_default().push((id as u32, w));
        }
        self.entries.push(Entry {
            count: n,
            last,
            reading_text: key.0.clone(),
            chosen_text: key.1.clone(),
            rejected_text: key.2.clone(),
            forms: OnceLock::new(),
        });
        self.by_key.insert(key, id);
    }

    fn words_in(&self, reading: &[char]) -> Vec<usize> {
        let mut found: Vec<usize> = reading
            .iter()
            .enumerate()
            .flat_map(|(p, &c)| {
                let next = reading.get(p + 1).copied().unwrap_or('\0');
                [(c, next), (c, '\0')]
            })
            .filter_map(|start| self.word_starts.get(&start))
            .flatten()
            .copied()
            .collect();
        found.sort_unstable();
        found.dedup();
        found
    }

    fn alike(&self, reading: &str) -> Vec<(usize, f32)> {
        let mut dots = vec![0.0f32; self.entries.len()];
        let mut met: Vec<usize> = Vec::new();
        for (k, v) in bigrams(reading) {
            for &(i, w) in self.postings.get(&k).into_iter().flatten() {
                let i = i as usize;
                if dots[i] == 0.0 {
                    met.push(i);
                }
                dots[i] += v * w;
            }
        }
        met.into_iter()
            .map(|i| (i, dots[i]))
            .filter(|&(i, sim)| self.entries[i].count > 0 && sim >= self.threshold)
            .collect()
    }

    fn next_choice(&mut self) -> usize {
        self.choices += 1;
        self.choices
    }

    /// The choices in effect that put `surface` up for `reading`: the
    /// sentence choices of it, and the word choices it writes where they
    /// apply in the reading (`words::places`, `words::writes`, as
    /// reranking takes them): a word learned elsewhere is no part of it (傘
    /// learned before のし stays when 傘の下 is deleted for かさの).
    fn learned(&self, reading: &str, surface: &str) -> Vec<Learned> {
        let reading_chars: Vec<char> = reading.chars().collect();
        let surface_chars: Vec<char> = surface.chars().collect();
        let surface_ranges = crate::reading_align::align(&surface_chars, &reading_chars);
        let mut out: Vec<Learned> = self
            .by_key
            .iter()
            .filter(|((r, c, _), &i)| r == reading && c == surface && self.entries[i].count > 0)
            .map(|(_, &i)| Learned::Sentence(i))
            .collect();
        out.extend(
            self.words
                .iter()
                .enumerate()
                .filter(|(_, w)| {
                    let n = w.word.span.chars().count();
                    let mut places = words::places(&w.word, &reading_chars);
                    // the word of a choice of the whole reading, which has
                    // no context to apply by
                    if w.word.span == reading && w.word.left.is_empty() && w.word.right.is_empty() {
                        places.push(0);
                    }
                    w.count > 0
                        && places.iter().any(|&p| {
                            words::writes(
                                &surface_chars,
                                surface_ranges.as_deref(),
                                p,
                                p + n,
                                &w.word.chosen,
                            )
                        })
                })
                .map(|(i, _)| Learned::Word(i)),
        );
        out
    }

    /// Forget what was learned to put `surface` up for `reading`; false
    /// when nothing was.
    pub fn forget(&mut self, reading: &str, surface: &str) -> std::io::Result<bool> {
        self.appends.settle_all();
        self.sync_whole();
        if reading.is_empty() || surface.is_empty() || self.learned(reading, surface).is_empty() {
            return Ok(false);
        }
        self.append(&Record {
            reading: reading.to_string(),
            chosen: surface.to_string(),
            rejected: String::new(),
            forget: true,
            ..Record::default()
        })?;
        Ok(true)
    }

    /// Record that the user committed `chosen` for `reading` while `rejected`
    /// was shown first; not a choice of what looks like a number, a key or
    /// an address to keep from the log (`privacy`).
    pub fn record(&mut self, reading: &str, chosen: &str, rejected: &str) -> std::io::Result<()> {
        self.record_with(reading, chosen, rejected, None)
    }

    pub fn record_with(
        &mut self,
        reading: &str,
        chosen: &str,
        rejected: &str,
        lexicon: Option<&crate::lexicon::Lexicon>,
    ) -> std::io::Result<()> {
        if reading.is_empty() || chosen.is_empty() || chosen == rejected {
            return Ok(());
        }
        if [reading, chosen, rejected]
            .iter()
            .any(|t| crate::privacy::holds_secret(t))
        {
            return Ok(());
        }
        let mut lines = Self::line_of(&Record {
            reading: reading.to_string(),
            chosen: chosen.to_string(),
            rejected: rejected.to_string(),
            ..Record::default()
        })?;
        if let Some(lexicon) = lexicon {
            for w in words::derive(reading, chosen, rejected) {
                if let Some(word) = words::narrower(&w, lexicon) {
                    lines.extend(Self::line_of(&Record {
                        word: Some(word),
                        ..Record::default()
                    })?);
                }
            }
        }
        self.appends.send(&self.path, lines);
        #[cfg(test)]
        self.appends.settle_all();
        Ok(())
    }

    fn line_of(record: &Record) -> std::io::Result<Vec<u8>> {
        let mut line = serde_json::to_vec(record)?;
        line.push(b'\n');
        Ok(line)
    }

    fn append(&mut self, record: &Record) -> std::io::Result<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let line = Self::line_of(record)?;
        // One append-mode write per line keeps lines from different
        // processes whole; the lock keeps them out of a compaction's way.
        crate::private_file::append_locked(&self.path, &line)?;
        self.sync_whole();
        Ok(())
    }

    /// Reorder `candidates` (best first) for `reading` by the learned choices,
    /// with the forms they put up that the list lacks (`with_learned_forms`).
    /// Without an applicable choice the list is kept as it is.
    pub fn rerank(&mut self, reading: &str, candidates: Vec<String>) -> Vec<String> {
        self.rerank_with(reading, candidates, None, None, |_| true)
    }

    /// `rerank`, the forms put up only where `fits` says they may go (a
    /// segment's list: the sentences that keep the other segments as they
    /// are).
    pub fn rerank_with(
        &mut self,
        reading: &str,
        candidates: Vec<String>,
        lexicon: Option<&crate::lexicon::Lexicon>,
        mut history: Option<&mut Predictor>,
        fits: impl Fn(&str) -> bool,
    ) -> Vec<String> {
        self.sync();
        if candidates.len() < 2
            || (self.entries.is_empty() && self.words.is_empty())
            || reading.is_empty()
        {
            return candidates;
        }
        let reading_chars: Vec<char> = reading.chars().collect();
        let top: Vec<char> = candidates[0].chars().collect();
        let top_ranges = crate::reading_align::align(&top, &reading_chars);
        let starts = std::cell::OnceCell::new();
        let part_of_a_word = |p: usize, e: usize| {
            lexicon.is_some_and(|l| {
                starts
                    .get_or_init(|| {
                        crate::alignment::align(reading, &candidates[0], None, None, Some(l))
                            .map(|a| a.starts)
                    })
                    .as_deref()
                    .is_some_and(|s| words::part_of_a_word(l, &reading_chars, &top, s, p, e))
            })
        };
        let in_question = |w: &words::Word, p: usize| {
            let Some(ranges) = top_ranges.as_deref() else {
                return true;
            };
            let e = p + w.span.chars().count();
            words::both_sides(w, &reading_chars, p)
                || match words::form_at(&top, ranges, p, e) {
                    Some(f) if f == w.chosen => true,
                    Some(f) => f != w.span && !part_of_a_word(p, e),
                    None => {
                        words::writes(&top, Some(ranges), p, e, &w.chosen)
                            || words::writes(&top, Some(ranges), p, e, &w.rejected)
                                && !part_of_a_word(p, e)
                    }
                }
        };
        let word_hits: Vec<(&WordEntry, Vec<usize>)> = self
            .words_in(&reading_chars)
            .into_iter()
            .map(|i| &self.words[i])
            .filter(|w| self.use_words && w.count > 0)
            .filter_map(|w| {
                let mut places = words::places(&w.word, &reading_chars);
                places.retain(|&p| in_question(&w.word, p));
                let used = |h: &mut Predictor| is_used_more(&w.word, h) != Some(false);
                (!places.is_empty() && history.as_deref_mut().is_none_or(used))
                    .then_some((w, places))
            })
            .collect();
        let mut hits = self.alike(reading);
        hits.retain(|&(i, _)| self.entries[i].is_about(reading, &candidates[0]));
        if hits.is_empty() && word_hits.is_empty() {
            return candidates;
        }
        let exact: Vec<&str> = hits
            .iter()
            .map(|&(i, _)| &self.entries[i])
            .filter(|e| e.reading_text == reading)
            .map(|e| e.chosen_text.as_str())
            .collect();
        let latest = hits
            .iter()
            .map(|&(i, _)| &self.entries[i])
            .filter(|e| e.reading_text == reading)
            .max_by_key(|e| e.last)
            .filter(|_| self.strength > 0.0)
            .filter(|_| reading_chars.len() >= SAME_READING || reading.is_ascii())
            .map(|e| e.chosen_text.as_str());
        let mut candidates =
            with_learned_forms(&reading_chars, candidates, &exact, &word_hits, fits);
        if let Some(at) = latest.and_then(|l| candidates.iter().position(|c| c == l)) {
            let chosen = candidates.remove(at);
            candidates.insert(0, chosen);
            return candidates;
        }
        let word_bonus = word_bonuses(&reading_chars, &candidates, &word_hits);
        let n = candidates.len() as f32;
        let learned: Vec<f32> = candidates
            .iter()
            .enumerate()
            .map(|(rank, c)| {
                let cv = bigrams(c);
                let bonus: f32 = hits
                    .iter()
                    .map(|&(i, sim)| {
                        let e = &self.entries[i];
                        let w = 1.0 + (e.count as f32).ln();
                        let f = e.forms();
                        sim * w * (cosine(&cv, &f.chosen) - cosine(&cv, &f.rejected)) / f.span
                    })
                    .sum();
                bonus + word_bonus[rank]
            })
            .collect();
        let score = |rank: usize| -(rank as f32) / n + self.strength * SCALE * learned[rank];
        let counted = |s: &str| s.chars().any(crate::postprocess::numeral);
        let numerals_chosen = word_hits.iter().any(|(w, _)| counted(&w.word.chosen))
            || hits
                .iter()
                .any(|&(i, _)| counted(&self.entries[i].chosen_text));
        // First index of the highest score: ties keep the engine's order. Only
        // a candidate the choices favour moves: the rejected form's penalty
        // alone is no reason to put up what lies below it (赤い神を刻む over
        // 赤い髪を刻む once 紙 was chosen over 髪).
        let chosen: Vec<&str> = hits
            .iter()
            .map(|&(i, _)| self.entries[i].chosen_text.as_str())
            .chain(word_hits.iter().map(|(w, _)| w.word.chosen.as_str()))
            .collect();
        let chosen_before = |i: usize| exact.contains(&candidates[i].as_str());
        let one_chosen = (0..learned.len()).any(|i| learned[i] > 0.0 && chosen_before(i));
        let best = (1..learned.len())
            .filter(|&i| learned[i] > 0.0)
            .filter(|&i| !one_chosen || chosen_before(i))
            .filter(|&i| words::writes_only(&candidates[0], &candidates[i], &chosen))
            .filter(|&i| {
                exact.contains(&candidates[i].as_str())
                    || !words::counts_for_kana(&candidates[0], &candidates[i])
                        && (numerals_chosen
                            || !words::turns_to_a_numeral(&candidates[0], &candidates[i]))
            })
            .fold(0, |b, i| if score(i) > score(b) { i } else { b });
        let mut candidates = candidates;
        if best > 0 {
            let c = candidates.remove(best);
            candidates.insert(0, c);
        }
        if self.strength > 0.0 {
            self.put_second_what_was_chosen(reading, &hits, &mut candidates);
        }
        candidates
    }

    pub(crate) fn chosen_with_a_number(&mut self) -> Vec<(String, String)> {
        self.sync();
        if self.strength <= 0.0 {
            return Vec::new();
        }
        let digit = |c: char| crate::postprocess::to_half(c).is_ascii_digit();
        let mut found: Vec<&Entry> = self
            .entries
            .iter()
            .filter(|e| e.count > 0 && e.reading_text.contains(digit))
            .collect();
        found.sort_by_key(|e| std::cmp::Reverse(e.last));
        found
            .into_iter()
            .map(|e| (e.reading_text.clone(), e.chosen_text.clone()))
            .collect()
    }

    fn put_second_what_was_chosen(
        &self,
        reading: &str,
        hits: &[(usize, f32)],
        candidates: &mut [String],
    ) {
        let mut chosen: Vec<&Entry> = hits
            .iter()
            .map(|&(i, _)| &self.entries[i])
            .filter(|e| e.reading_text == reading)
            .collect();
        chosen.sort_by_key(|e| std::cmp::Reverse(e.last));
        let mut to = 1;
        for e in chosen {
            let at = candidates.iter().position(|c| *c == e.chosen_text);
            if let Some(at) = at.filter(|&at| at >= to) {
                candidates[to..=at].rotate_right(1);
                to += 1;
            }
        }
    }
}

fn uses_of(w: &words::Word, history: &mut Predictor) -> [usize; 2] {
    let one = [&w.chosen, &w.rejected]
        .iter()
        .any(|form| form.chars().count() == 1);
    let right = if one { w.right.as_str() } else { "" };
    let [span, chosen, rejected] =
        [&w.span, &w.chosen, &w.rejected].map(|text| format!("{text}{right}"));
    history.uses(&span, [&chosen, &rejected])
}

fn is_used_more(w: &words::Word, history: &mut Predictor) -> Option<bool> {
    match uses_of(w, history) {
        [0, 0] => None,
        [chosen, rejected] => Some(chosen >= 2 * rejected),
    }
}

impl Learning {
    pub fn most_used_first(&self, result: &mut EngineResult, history: &mut Predictor) {
        if self.strength > 0.0 {
            most_used_first(result, history, self.use_words);
        }
    }
}

fn most_used_first(result: &mut EngineResult, history: &mut Predictor, by_words: bool) {
    let n = result.candidates.len();
    if result.scores.len() != n || n < 2 {
        return;
    }
    let top = result.scores[0];
    let kanji = |s: &str| s.chars().any(crate::reading_align::is_kanji);
    if let Some((last, often)) = history.last_of(&result.reading) {
        let within = if often {
            USED_OFTEN_WITHIN
        } else {
            USED_WITHIN
        };
        let at = result.candidates.iter().position(|c| *c == last);
        if let Some(i) = at.filter(|&i| kanji(&last) && top - result.scores[i] <= within) {
            let words = words::derive(&result.reading, &last, &result.candidates[0]);
            let less_used = |w: &words::Word| {
                let [this, other] = uses_of(w, history);
                words::both_in_kanji(w) && this < other
            };
            if often || i > 0 && !words.iter().any(less_used) {
                put_first(result, i);
                return;
            }
        }
    }
    let used = (1..n)
        .filter(|&i| by_words && top - result.scores[i] <= USED_WITHIN)
        .find(|&i| {
            let words = words::derive(
                &result.reading,
                &result.candidates[i],
                &result.candidates[0],
            );
            !words.is_empty()
                && words
                    .iter()
                    .all(|w| words::both_in_kanji(w) && is_used_more(w, history) == Some(true))
        });
    if let Some(i) = used {
        put_first(result, i);
    }
}

fn put_first(result: &mut EngineResult, i: usize) {
    let top = result.scores[0];
    result.candidates[..=i].rotate_right(1);
    result.scores[..=i].rotate_right(1);
    result.scores[0] = result.scores[0].max(top);
    if result.reading_pos.len() == result.candidates.len() {
        result.reading_pos[..=i].rotate_right(1);
    }
}

/// Whether `surface` is `reading` itself in kana (either script).
fn spells_reading(surface: &[char], reading: &[char]) -> bool {
    surface.len() == reading.len()
        && surface.iter().zip(reading).all(|(&c, &r)| {
            c == r || (crate::reading_align::is_kana(c) && crate::reading_align::to_hira(c) == r)
        })
}

/// `candidates` with what the learned choices put up that it lacks: the
/// chosen sentence of each choice of this very reading (`exact`), after the
/// first candidate; and the first candidate that writes another word than
/// the chosen one of a word choice where it applies (`hits`), with the
/// chosen forms written there instead, right after it; each only where
/// `fits` lets it. Reranking only reorders what the list holds, and the
/// engine's list may hold no candidate with the chosen form at all
/// (第三正規形 put together segment by segment, where every candidate
/// writes 第三世紀形 or 第三世紀系): the choice would never come back. The
/// reading in kana gives no form: it writes every kana word.
fn with_learned_forms(
    reading: &[char],
    mut candidates: Vec<String>,
    exact: &[&str],
    hits: &[(&WordEntry, Vec<usize>)],
    fits: impl Fn(&str) -> bool,
) -> Vec<String> {
    if !hits.is_empty() {
        for k in 0..candidates.len() {
            let s: Vec<char> = candidates[k].chars().collect();
            if spells_reading(&s, reading) {
                continue;
            }
            let Some(ranges) = crate::reading_align::align(&s, reading) else {
                continue;
            };
            let forms: Vec<(usize, usize, &str)> = hits
                .iter()
                .flat_map(|(w, places)| {
                    let n = w.word.span.chars().count();
                    let (s, ranges) = (&s, &ranges);
                    places
                        .iter()
                        .filter(move |&&p| {
                            words::form_at(s, ranges, p, p + n).is_some_and(|f| {
                                f != w.word.chosen && !words::counts_for_kana(&f, &w.word.chosen)
                            })
                        })
                        .map(move |&p| (p, p + n, w.word.chosen.as_str()))
                })
                .collect();
            if forms.is_empty() {
                continue;
            }
            match words::write_forms(&s, &ranges, &forms) {
                Some(form) if !fits(&form) => continue,
                Some(form) if !candidates.contains(&form) => candidates.insert(k + 1, form),
                _ => {}
            }
            break;
        }
    }
    for &chosen in exact {
        if fits(chosen) && !candidates.iter().any(|c| c == chosen) {
            let at = candidates.len().min(1);
            candidates.insert(at, chosen.to_string());
        }
    }
    candidates
}

/// The word choices' bonus of each candidate: ±w where a word choice
/// applies (`hits`, with the places of its reading) and the candidate
/// writes its chosen form / another at that place of the reading
/// (`words::writes`; another: the rejected form, or any other word of it
/// there, `words::form_at`). Only where the list offers another form there:
/// otherwise the choice is not in question (までは chosen over 迄は is no
/// reason to touch いまでは, which nothing writes with 迄). And never for the
/// reading itself in kana, which the list always holds and which writes
/// every kana word: a word chosen in kana would turn the whole sentence
/// into kana.
fn word_bonuses(
    reading: &[char],
    candidates: &[String],
    hits: &[(&WordEntry, Vec<usize>)],
) -> Vec<f32> {
    let mut out = vec![0.0; candidates.len()];
    if hits.is_empty() {
        return out;
    }
    let aligned: Vec<(Vec<char>, Option<Vec<(usize, usize)>>)> = candidates
        .iter()
        .map(|c| {
            let s: Vec<char> = c.chars().collect();
            let r = crate::reading_align::align(&s, reading);
            (s, r)
        })
        .collect();
    let spelled: Vec<bool> = aligned
        .iter()
        .map(|(s, _)| spells_reading(s, reading))
        .collect();
    for (w, places) in hits {
        let weight = 1.0 + (w.count as f32).ln();
        let n = w.word.span.chars().count();
        let writes = |k: usize, p: usize, form: &str| {
            let (s, r) = &aligned[k];
            words::writes(s, r.as_deref(), p, p + n, form)
        };
        // the rejected form there, or another word than the chosen one
        // (第三世紀系 where 第三正規形 was chosen over 第三世紀形)
        let other = |k: usize, p: usize| {
            let (s, r) = &aligned[k];
            writes(k, p, &w.word.rejected)
                || r.as_deref()
                    .and_then(|r| words::form_at(s, r, p, p + n))
                    .is_some_and(|f| f != w.word.chosen)
        };
        let contested: Vec<usize> = places
            .iter()
            .copied()
            .filter(|&p| (0..aligned.len()).any(|k| !spelled[k] && other(k, p)))
            .collect();
        if contested.is_empty() {
            continue;
        }
        for k in (0..aligned.len()).filter(|&k| !spelled[k]) {
            let chosen = contested.iter().any(|&p| writes(k, p, &w.word.chosen));
            let rejected = contested.iter().any(|&p| other(k, p));
            out[k] += weight * (f32::from(u8::from(chosen)) - f32::from(u8::from(rejected)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::io::Write;

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(tag: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("setsuna-learning-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            Self(dir.join("learning.jsonl"))
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            if let Some(dir) = self.0.parent() {
                let _ = std::fs::remove_dir_all(dir);
            }
        }
    }

    fn cfg() -> LearningCfg {
        LearningCfg::default()
    }

    #[test]
    fn a_word_stays_out_of_a_longer_word_and_a_mark_alone_does_not_spread_it() {
        let lex = crate::lexicon::Lexicon::from_table(
            "直す\tなおす\t9.0\tverb\n治す\tなおす\t10.0\tverb\n直\tなお\t12.0\tverb\n\
             治\tなお\t12.0\tverb\n作り直す\tつくりなおす\t11.0\tverb\n\
             見\tみ\t10.0\tverb\n見直す\tみなおす\t9.0\tverb\n",
        );
        let file = TempFile::new("part-of-a-word");
        let mut l = Learning::load(file.0.clone(), &cfg());
        l.record("これなおすか", "これ治すか", "これ直すか")
            .unwrap();
        l.record("きのう、", "昨日、", "機能、").unwrap();
        let mut top = |reading: &str, list: [&str; 2]| {
            l.rerank_with(
                reading,
                list.iter().map(|s| s.to_string()).collect(),
                Some(&lex),
                None,
                |_| true,
            )[0]
            .clone()
        };
        assert_eq!(
            top("それをなおすか", ["それを直すか", "それを治すか"]),
            "それを治すか"
        );
        assert_eq!(
            top(
                "ぜんぶけしてつくりなおすか",
                ["全部消して作り直すか", "全部消して作り治すか"]
            ),
            "全部消して作り直すか"
        );
        assert_eq!(
            top(
                "ほんやくもでるときのう、",
                ["翻訳モデルと機能、", "翻訳モデルと昨日、"]
            ),
            "翻訳モデルと機能、"
        );
        assert_eq!(
            top("もとからみなおすか", ["元から見直すか", "元から見治すか"]),
            "元から見直すか"
        );
        assert_eq!(top("きのう、", ["機能、", "昨日、"]), "昨日、");
    }

    fn list(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn opened_again_as_it_was_it_is_not_read_again() {
        let cfg = LearningCfg::default();
        let Some(mut read) = Learning::open(&cfg) else {
            return;
        };
        read.lines = 7;
        let kept = Learning::open_again(Some(read), &cfg).unwrap();
        assert_eq!(kept.lines, 7);
        let stronger = LearningCfg {
            strength: 2.0,
            ..cfg.clone()
        };
        let new = Learning::open_again(Some(kept), &stronger).unwrap();
        assert_eq!((new.lines, new.strength), (0, 2.0));
        let off = LearningCfg {
            enabled: false,
            ..cfg
        };
        assert!(Learning::open_again(Some(new), &off).is_none());
    }

    #[test]
    fn what_was_read_ahead_is_what_would_have_been_read() {
        let f = TempFile::new("ahead");
        let mut l = Learning::at(f.0.clone(), &cfg());
        l.record("きしゃにれんらくする", "貴社に連絡する", "記者に連絡する")
            .unwrap();
        let list = || vec!["記者に連絡する".to_string(), "貴社に連絡する".to_string()];
        let mut ahead = Learning::at(f.0.clone(), &cfg());
        ahead.load_ahead();
        ahead
            .record("こうえんにいく", "公演に行く", "公園に行く")
            .unwrap();
        assert_eq!(
            ahead.rerank("きしゃにれんらくする", list())[0],
            "貴社に連絡する"
        );
        assert!(ahead.loaded && ahead.ahead.is_none());
        assert_eq!(ahead.len(), 2);
        ahead.load_ahead();
        assert!(ahead.ahead.is_none());
        let mut gone = Learning::at(f.0.with_file_name("none.jsonl"), &cfg());
        gone.load_ahead();
        assert_eq!(gone.rerank("きしゃにれんらくする", list()), list());
        assert!(gone.is_empty());
    }

    #[test]
    fn cosine_of_bigrams() {
        let a = bigrams("きしゃにれんらく");
        assert!((cosine(&a, &a) - 1.0).abs() < 1e-5);
        let b = bigrams("きしゃにれんらくします");
        let s = cosine(&a, &b);
        assert!(s > 0.7 && s < 0.8, "{s}");
        assert!(cosine(&a, &bigrams("あいうえお")) < 0.01);
    }

    #[test]
    fn exact_reading_choice_moves_to_the_top() {
        let t = TempFile::new("exact");
        let mut l = Learning::at(t.0.clone(), &cfg());
        let cands = list(&["記者に連絡", "汽車に連絡", "帰社に連絡", "貴社に連絡"]);
        assert_eq!(l.rerank("きしゃにれんらく", cands.clone()), cands);
        l.record("きしゃにれんらく", "貴社に連絡", "記者に連絡")
            .unwrap();
        let got = l.rerank("きしゃにれんらく", cands);
        // Only the learned choice moves; the rest keep the engine's order.
        assert_eq!(
            got,
            list(&["貴社に連絡", "記者に連絡", "汽車に連絡", "帰社に連絡"])
        );
    }

    #[test]
    fn a_date_chosen_on_another_day_is_no_choice_in_effect() {
        let t = TempFile::new("dated");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("きょう", "2026-11-10", "今日").unwrap();
        l.record("きょうは", "2026/11/10は", "今日は").unwrap();
        l.record("いま", "9:05", "今").unwrap();
        assert_eq!(l.len(), 0);
        let cands = list(&["今日", "京", "きょう", "2026/12/05"]);
        assert_eq!(l.rerank("きょう", cands.clone()), cands);
        l.record("きょう", "京", "今日").unwrap();
        assert_eq!(l.len(), 1);
        assert_eq!(Learning::load(t.0.clone(), &cfg()).len(), 1);
    }

    #[test]
    fn candidates_sharing_the_chosen_characters_do_not_jump() {
        // Aster-v1.2-small's list for いしをつたえたい after 意思 -> 意志 was
        // learned on いしをつたえる.
        let t = TempFile::new("no-jump");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("いしをつたえる", "意志を伝える", "意思を伝える")
            .unwrap();
        let cands = list(&[
            "意思を伝えたい",
            "意志を伝えたい",
            "医思を伝えたい",
            "意師を伝えたい",
            "意志をつ伝えたい",
            "医志を伝えたい",
        ]);
        let got = l.rerank("いしをつたえたい", cands);
        assert_eq!(
            got[..4],
            list(&[
                "意志を伝えたい",
                "意思を伝えたい",
                "医思を伝えたい",
                "意師を伝えたい"
            ])[..]
        );
    }

    #[test]
    fn a_similar_choice_brings_in_no_kanji_it_did_not_choose() {
        let t = TempFile::new("no-other-kanji");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("はなに", "はなに", "は何に").unwrap();
        let cands = list(&["は何をする？", "葉なにをする？"]);
        assert_eq!(l.rerank("はなにをする？", cands.clone()), cands);
        l.record("はなに", "葉なに", "は何に").unwrap();
        assert_eq!(l.rerank("はなにをする？", cands)[0], "葉なにをする？");
    }

    #[test]
    fn a_similar_choice_is_no_reason_where_another_word_is_shown() {
        let t = TempFile::new("another-word");
        let strong = LearningCfg {
            strength: 0.9,
            similarity_threshold: 0.65,
            ..cfg()
        };
        let mut l = Learning::at(t.0.clone(), &strong);
        l.record("だい", "第", "代").unwrap();
        l.record("こうか", "こうか", "効果").unwrap();
        l.record("せいせい", "生成", "正々").unwrap();
        l.record("さちりはじめている", "サチり始めている", "散り始めている")
            .unwrap();
        for kept in [
            ("だいめい", list(&["題名", "第名", "だいめい"])),
            ("むこうか", list(&["無効化", "無効果", "むこうか"])),
            ("こうふか", list(&["高負荷", "こうふか"])),
        ] {
            assert_eq!(l.rerank(kept.0, kept.1.clone()), kept.1);
        }
        for (reading, shown, first) in [
            ("せいせいを", "精製を", "生成を"),
            (
                "ちょっとさちりはじめている",
                "ちょっとさちり始めている",
                "ちょっとサチり始めている",
            ),
        ] {
            let mut cands = list(&[shown, first]);
            cands.extend((0..18).map(|i| format!("ほか{i}")));
            assert_eq!(l.rerank(reading, cands)[0], first, "{reading}");
        }
    }

    #[test]
    fn two_opposite_choices_leave_the_order_as_it_is() {
        let t = TempFile::new("opposite");
        let strong = LearningCfg {
            strength: 0.9,
            similarity_threshold: 0.65,
            ..cfg()
        };
        let mut l = Learning::at(t.0.clone(), &strong);
        l.record(
            "のぶながとかにつかえるか",
            "信長とかに仕えるか",
            "信長とかに使えるか",
        )
        .unwrap();
        l.record("つかえるはず", "使えるはず", "仕えるはず")
            .unwrap();
        for first in [
            ["結構使える？", "結構仕える？"],
            ["結構仕える？", "結構使える？"],
        ] {
            let mut cands = list(&first);
            cands.extend((0..18).map(|i| format!("ほか{i}")));
            assert_eq!(l.rerank("けっこうつかえる？", cands.clone()), cands);
        }
    }

    #[test]
    fn a_similar_choice_does_not_write_its_kanji_twice() {
        let t = TempFile::new("kanji-once");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("こで", "個で", "こで").unwrap();
        let cands = list(&["ここで", "個々で", "個個で"]);
        assert_eq!(l.rerank("ここで", cands.clone()), cands);
        l.record("ここで", "個個で", "ここで").unwrap();
        assert_eq!(l.rerank("ここで", cands)[0], "個個で");
    }

    #[test]
    fn similar_reading_gets_the_choice_unrelated_does_not() {
        let t = TempFile::new("similar");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("きしゃにれんらく", "貴社に連絡", "記者に連絡")
            .unwrap();
        let got = l.rerank(
            "きしゃにれんらくします",
            list(&["記者に連絡します", "貴社に連絡します"]),
        );
        assert_eq!(got[0], "貴社に連絡します");
        let other = list(&["天気", "転機"]);
        assert_eq!(l.rerank("てんき", other.clone()), other);
    }

    #[test]
    fn a_number_chosen_for_one_reading_is_no_particle_of_another() {
        let t = TempFile::new("ni");
        let strong = LearningCfg {
            strength: 0.9,
            similarity_threshold: 0.65,
            ..cfg()
        };
        let mut l = Learning::at(t.0.clone(), &strong);
        for _ in 0..3 {
            l.record("もんだいのに", "問題の2", "問題の二").unwrap();
            l.record("かいぎはにじから", "会議は2時から", "会議は二時から")
                .unwrap();
        }
        for kept in [
            list(&["問題に", "問題2", "もんだいに", "モンダイニ", "門第に"]),
            list(&["問題に", "問題二", "問題2", "もんだいに", "モンダイニ"]),
        ] {
            assert_eq!(l.rerank("もんだいに", kept.clone()), kept);
        }
        let moved = list(&["問題に行く", "問題2いく", "問題2行く"]);
        assert_eq!(l.rerank("もんだいにいく", moved.clone()), moved);
        assert_eq!(
            l.rerank("もんだいのに", list(&["問題の二", "問題のに", "問題の2"]))[0],
            "問題の2"
        );
        assert_eq!(
            l.rerank(
                "かいぎはにじからです",
                list(&["会議は二時からです", "会議は2時からです"])
            )[0],
            "会議は2時からです"
        );
    }

    #[test]
    fn a_word_choice_applies_next_to_the_same_reading_only() {
        // かみをきる / かみをきっておく are only 0.54 similar as sentences,
        // below the 0.6 threshold: the word choice かみ: 髪 -> 紙 (before を)
        // carries it. かみがながい (before が) keeps 髪.
        let t = TempFile::new("words");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("かみをきる", "紙を切る", "髪を切る").unwrap();
        let cands = list(&["髪を切っておく", "紙を切っておく", "髪を切って置く"]);
        assert_eq!(
            l.rerank("かみをきっておく", cands),
            list(&["紙を切っておく", "髪を切っておく", "髪を切って置く"])
        );
        let long = list(&["髪が長い", "紙が長い"]);
        assert_eq!(l.rerank("かみがながい", long.clone()), long);

        let off = LearningCfg {
            words: false,
            ..cfg()
        };
        let mut l = Learning::at(t.0.clone(), &off);
        let cands = list(&["髪を切っておく", "紙を切っておく"]);
        assert_eq!(l.rerank("かみをきっておく", cands.clone()), cands);
    }

    #[test]
    fn a_word_chosen_once_moves_a_candidate_of_another_sentence_from_near_the_top_only() {
        // 紙 over 髪 before をき: in another sentence (no whole-sentence
        // choice reaches it) it moves 赤い紙を刻む from the first 60% of the
        // list, and from further down only once chosen again
        let t = TempFile::new("word-weak");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("かみをきる", "紙を切る", "髪を切る").unwrap();
        let reading = "あかいかみをきざむ";
        let near = list(&[
            "赤い髪を刻む",
            "赤い紙を刻む",
            "赤い神を刻む",
            "赤い上を刻む",
            "赤い髪を着ざむ",
        ]);
        assert_eq!(l.rerank(reading, near)[0], "赤い紙を刻む");
        let far = list(&[
            "赤い髪を刻む",
            "赤い神を刻む",
            "赤い上を刻む",
            "赤い髪を着ざむ",
            "紅い髪を刻む",
            "赤い髪をきざむ",
            "赤井髪を刻む",
            "赤い加味を刻む",
            "赤い紙を刻む",
            "あかい髪を刻む",
        ]);
        assert_eq!(l.rerank(reading, far.clone())[0], "赤い髪を刻む");
        l.record("かみをきる", "紙を切る", "髪を切る").unwrap();
        assert_eq!(l.rerank(reading, far)[0], "赤い紙を刻む");
    }

    fn history(tag: &str, commits: &[(&str, &str)]) -> (TempFile, Predictor) {
        let t = TempFile::new(tag);
        let mut h = Predictor::at(t.0.with_file_name("prediction.jsonl"));
        for (reading, surface) in commits {
            h.record(reading, surface, "").unwrap();
        }
        (t, h)
    }

    #[test]
    fn a_choice_does_not_spread_against_what_is_used_more() {
        let t = TempFile::new("used-more");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("じこをおもう", "自己を思う", "事故を思う")
            .unwrap();
        let shown = list(&["事故を起こそうとしている", "自己を起こそうとしている"]);
        let reading = "じこをおこそうとしている";
        let (_a, mut new) = history("used-new", &[("じこをおもう", "自己を思う")]);
        assert_eq!(
            l.rerank_with(reading, shown.clone(), None, Some(&mut new), |_| true)[0],
            "自己を起こそうとしている"
        );
        let (_b, mut old) = history(
            "used-old",
            &[
                ("じこがあった", "事故があった"),
                ("こうつうじこ", "交通事故"),
                ("じこをおもう", "自己を思う"),
            ],
        );
        assert_eq!(
            l.rerank_with(reading, shown.clone(), None, Some(&mut old), |_| true),
            shown
        );
        let same = list(&["事故を思う", "自己を思う"]);
        assert_eq!(
            l.rerank_with("じこをおもう", same, None, Some(&mut old), |_| true)[0],
            "自己を思う"
        );
    }

    fn result(reading: &str, candidates: &[(&str, f32)]) -> EngineResult {
        EngineResult {
            reading: reading.into(),
            candidates: candidates.iter().map(|(c, _)| c.to_string()).collect(),
            scores: candidates.iter().map(|&(_, s)| s).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn a_word_used_lately_comes_first_when_the_scores_are_near() {
        let (_t, mut h) = history(
            "used-first",
            &[
                ("くどうにして", "駆動にして"),
                ("けんしゅうした", "研修した"),
                ("けんしゅうずみ", "検収済み"),
            ],
        );
        let first = |h: &mut Predictor, reading: &str, list: &[(&str, f32)]| {
            let mut r = result(reading, list);
            most_used_first(&mut r, h, true);
            assert!(r.scores.windows(2).all(|w| w[0] >= w[1]));
            r.candidates[0].clone()
        };
        let near = [("工藤なはず", -1.0), ("駆動なはず", -2.0)];
        assert_eq!(first(&mut h, "くどうなはず", &near), "駆動なはず");
        let far = [("工藤なはず", -1.0), ("駆動なはず", -6.0)];
        assert_eq!(first(&mut h, "くどうなはず", &far), "工藤なはず");
        let kana = [("くどうなはず", -1.0), ("駆動なはず", -2.0)];
        assert_eq!(first(&mut h, "くどうなはず", &kana), "くどうなはず");
        let both = [("研修できる", -1.0), ("検収できる", -1.5)];
        assert_eq!(first(&mut h, "けんしゅうできる", &both), "研修できる");
        for reading in ["けんしゅうある", "けんしゅうなし"] {
            let surface = reading.replace("けんしゅう", "検収");
            h.record(reading, &surface, "").unwrap();
        }
        assert_eq!(first(&mut h, "けんしゅうできる", &both), "検収できる");
    }

    #[test]
    fn a_phrase_comes_as_it_was_committed_last_when_the_engine_nearly_agrees() {
        let first = |commits: &[(&str, &str)], tag: &str, reading: &str, list: &[(&str, f32)]| {
            let (_t, mut h) = history(tag, commits);
            let mut r = result(reading, list);
            most_used_first(&mut r, &mut h, true);
            r.candidates[0].clone()
        };
        let once = [("たいせつな", "大切な")];
        let often = [("たいせつな", "大切な"), ("たいせつな", "大切な")];
        let near = [("たいせつな", -1.0), ("大切な", -3.0)];
        assert_eq!(first(&once, "last-1", "たいせつな", &near), "大切な");
        let farther = [("たいせつな", -1.0), ("大切な", -5.0)];
        assert_eq!(first(&once, "last-2", "たいせつな", &farther), "たいせつな");
        assert_eq!(first(&often, "last-3", "たいせつな", &farther), "大切な");
        let far = [("たいせつな", -1.0), ("大切な", -8.0)];
        assert_eq!(first(&often, "last-4", "たいせつな", &far), "たいせつな");
        let broken = [("これはね", "これ派ね"), ("これはね", "これ派ね")];
        let list = [("これはね", -1.0), ("コレはね", -2.0)];
        assert_eq!(first(&broken, "last-5", "これはね", &list), "これはね");
        let changed = [("そうさで", "捜査で"), ("そうさで", "操作で")];
        let list = [("捜査で", -1.0), ("操作で", -2.0)];
        assert_eq!(first(&changed, "last-6", "そうさで", &list), "操作で");
        let mistaken = [
            ("のかんしたいしょうは", "の監視対象は"),
            ("よばれるたいしょう", "呼ばれる対象"),
            ("たいしょうの", "対照の"),
            ("たいしょう", "対象"),
        ];
        for list in [
            [("対照の", -1.0), ("対象の", -1.5)],
            [("対象の", -1.0), ("対照の", -1.5)],
        ] {
            assert_eq!(first(&mistaken, "last-7", "たいしょうの", &list), "対象の");
        }
    }

    #[test]
    fn a_word_shown_in_kana_takes_a_kanji_between_the_same_kana_only() {
        let t = TempFile::new("kana-shown");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("せっしょんないの", "セッション内の", "セッションないの")
            .unwrap();
        let kept = list(&[
            "最低限しかないので",
            "最低限しか無いので",
            "サイテイゲンシカナイノデ",
        ]);
        assert_eq!(l.rerank("さいていげんしかないので", kept.clone()), kept);
        let kept = list(&["まだできてない能力", "まだ出来てない能力"]);
        assert_eq!(l.rerank("まだできてないのうりょく", kept.clone()), kept);
        let got = l.rerank(
            "せっしょんないの",
            list(&["セッションないの", "セッション無いの", "せっしょんないの"]),
        );
        assert_eq!(got[0], "セッション内の");

        l.record(
            "べつにやってももんだいない",
            "別にヤッても問題ない",
            "別にやっても問題ない",
        )
        .unwrap();
        let kept = list(&["どうやっても無理", "同やっても無理", "どうヤッても無理"]);
        assert_eq!(l.rerank("どうやってもむり", kept.clone()), kept);

        l.record("ように", "様に", "用に").unwrap();
        let kept = list(&["動くようにする", "動く用にする", "動く様にする"]);
        assert_eq!(l.rerank("うごくようにする", kept.clone()), kept);
    }

    #[test]
    fn a_word_inside_a_compound_is_learned_as_a_word_of_its_own() {
        let lex = crate::lexicon::Lexicon::from_table(
            "形式\tけいしき\t9.0\tnoun\n型式\tけいしき\t11.0\tnoun\n証明\tしょうめい\t9.0\tnoun\n\
             形\tけい\t12.0\tnoun\n型\tけい\t12.0\tnoun\n式\tしき\t12.0\tnoun\n\
             証\tしょう\t12.0\tnoun\n明\tめい\t12.0\tnoun\n\
             耐\tたい\t12.0\tnoun\n障\tしょう\t12.0\tnoun\n害\tがい\t12.0\tnoun\n性\tせい\t12.0\tnoun\n\
             耐障害\tたいしょうがい\t12.0\tnoun\n入\tい\t12.0\tnoun\n",
        );
        let t = TempFile::new("inside");
        let mut l = Learning::at(t.0.clone(), &cfg());
        let later = "ならけいしきしょうひん";
        let shown = list(&["なら型式商品", "なら形式商品"]);
        l.record(
            "けいしきしょうめいいれるか",
            "形式証明入れるか",
            "型式証明入れるか",
        )
        .unwrap();
        assert_eq!(l.rerank(later, shown.clone()), shown);
        l.record_with(
            "けいしきしょうめいいれるか",
            "形式証明入れるか",
            "型式証明入れるか",
            Some(&lex),
        )
        .unwrap();
        assert_eq!(l.rerank(later, shown.clone())[0], "なら形式商品");
        let mut again = Learning::at(t.0.clone(), &cfg());
        assert_eq!(again.rerank(later, shown.clone())[0], "なら形式商品");
        assert!(l.forget(later, "なら形式商品").unwrap());
        assert_eq!(l.rerank(later, shown.clone()), shown);

        let choose = |l: &mut Learning, chosen: &str, rejected: &str| {
            l.record_with("けいしきしょうめい", chosen, rejected, Some(&lex))
                .unwrap()
        };
        choose(&mut l, "形式証明", "型式証明");
        assert_eq!(l.rerank(later, shown.clone())[0], "なら形式商品");
        choose(&mut l, "型式証明", "形式証明");
        assert_eq!(l.rerank(later, shown.clone()), shown);

        l.record_with(
            "たいしょうがいせいしかない",
            "耐障害性しかない",
            "対象外性しかない",
            Some(&lex),
        )
        .unwrap();
        let shown = list(&["完全に対象外", "完全に耐障害"]);
        assert_eq!(l.rerank("かんぜんにたいしょうがい", shown.clone()), shown);
    }

    #[test]
    fn a_verb_stem_is_written_before_its_own_ending_only() {
        let t = TempFile::new("stem");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("におくれるように", "に送れるように", "に遅れるように")
            .unwrap();
        l.record("がかえる", "が帰る", "が変える").unwrap();
        for (reading, kept) in [
            ("におくだけで", list(&["に置くだけで", "に措くだけで"])),
            (
                "いれかえるために",
                list(&["入れ替えるために", "入れ換えるために"]),
            ),
            ("かえるとなると", list(&["変えるとなると", "帰るとなると"])),
        ] {
            assert_eq!(l.rerank(reading, kept.clone()), kept);
        }
        l.record("すすめて", "進めて", "勧めて").unwrap();
        let got = l.rerank(
            "をすすめてくれ",
            list(&["を勧めてくれ", "を進めてくれ", "を薦めてくれ"]),
        );
        assert_eq!(got[0], "を進めてくれ");
    }

    #[test]
    fn a_kana_is_not_made_a_number_by_a_choice_without_one() {
        let t = TempFile::new("no-number");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("はなに", "はなに", "は何に").unwrap();
        let shown = list(&["は何をする", "はなにをする", "はな2をする", "花にをする"]);
        assert_eq!(l.rerank("はなにをする", shown.clone())[0], "は何をする");
    }

    #[test]
    fn a_word_chosen_in_kana_does_not_turn_a_sentence_into_kana() {
        // までは over 迄は learns まで over 迄 before は, which recurs in
        // いまでは; the reading itself writes まで there, 今では does not.
        // A whole sentence went to kana as soon as いまでは was typed.
        let t = TempFile::new("kana-word");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("までは", "までは", "迄は").unwrap();
        let reading = "ちちはていねんごにそばうちをはじめた。いまでは";
        let cands = list(&[
            "父は定年後にそば打ちを始めた。今では",
            "父は定年後にそば打ちを始めた。今は",
            reading,
            "父は定年後にそば打ちを始めた。いまでは",
        ]);
        assert_eq!(l.rerank(reading, cands.clone()), cands);
        // where 迄 is in question it still applies
        let got = l.rerank(
            "きょうまでは",
            list(&["今日迄は", "今日までは", "きょうまでは"]),
        );
        assert_eq!(got[0], "今日までは");
        // the reading itself, punctuation and all, gets nothing for writing
        // まで: what writes it of the conversions goes up (a word choice
        // learned once reaches the first 60% of a list, as long as the IME's)
        let got = l.rerank(
            "きょうまでは。",
            list(&[
                "今日迄は。",
                "きょうまでは。",
                "今日までは。",
                "京迄は。",
                "強迄は。",
                "キョウマデハ。",
            ]),
        );
        assert_eq!(got[0], "今日までは。");
    }

    #[test]
    fn a_word_choice_counts_where_its_reading_is_written() {
        // 紙 over 髪 learned before をき: 紙 elsewhere in a candidate is no
        // reason to put it up; written where its reading is, it is
        let t = TempFile::new("word-place");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("かみをきる", "紙を切る", "髪を切る").unwrap();
        let cands = list(&["髪を切ってから神", "髪を切ってから紙"]);
        let got = l.rerank("かみをきってからかみ", cands);
        assert_eq!(
            got,
            list(&["紙を切ってから神", "髪を切ってから神", "髪を切ってから紙"])
        );
    }

    #[test]
    fn the_latest_choice_for_the_same_reading_comes_first() {
        let t = TempFile::new("latest");
        let mut l = Learning::at(t.0.clone(), &cfg());
        let reading = "じょうりゅうのこうしん";
        let shown = list(&[
            "蒸留の更新",
            "上流の交信",
            "じょうりゅうのこうしん",
            "上流の更新",
        ]);
        for _ in 0..3 {
            l.record(
                "じょうりゅうはまだしない",
                "蒸留はまだしない",
                "上流はまだしない",
            )
            .unwrap();
            l.record("じょうりゅうすると", "蒸留すると", "上流すると")
                .unwrap();
        }
        l.record(reading, "上流の更新", "蒸留の更新").unwrap();
        assert_eq!(l.rerank(reading, shown.clone())[0], "上流の更新");
        l.record(reading, "上流の交信", "上流の更新").unwrap();
        assert_eq!(l.rerank(reading, shown.clone())[0], "上流の交信");
        l.record(reading, "上流の更新", "蒸留の更新").unwrap();
        assert_eq!(l.rerank(reading, shown.clone())[0], "上流の更新");
        assert!(l.compact().unwrap());
        assert_eq!(l.rerank(reading, shown.clone())[0], "上流の更新");
        assert!(l.forget(reading, "上流の更新").unwrap());
        assert_eq!(l.rerank(reading, shown.clone())[0], "上流の交信");

        let mut off = Learning::at(
            t.0.clone(),
            &LearningCfg {
                strength: 0.0,
                ..cfg()
            },
        );
        assert_eq!(off.rerank(reading, shown.clone())[0], shown[0]);
    }

    #[test]
    fn a_short_word_chosen_from_far_down_is_listed_second_after() {
        let t = TempFile::new("second");
        let mut l = Learning::at(t.0.clone(), &cfg());
        let shown = list(&[
            "倍", "バイ", "ばい", "杯", "梅", "枚", "敗", "唄", "売", "媒", "買",
        ]);
        l.record("ばい", "買", "倍").unwrap();
        let got = l.rerank("ばい", shown.clone());
        assert_eq!(got[..3], ["倍", "買", "バイ"]);
        l.record("ばい", "売", "倍").unwrap();
        let got = l.rerank("ばい", shown.clone());
        assert_eq!(got[..4], ["売", "買", "倍", "バイ"]);
        assert_eq!(got.len(), shown.len());
        assert_eq!(l.rerank("ばいん", shown.clone()), shown);
        assert!(l.forget("ばい", "売").unwrap());
        assert_eq!(l.rerank("ばい", shown.clone())[..3], ["倍", "買", "バイ"]);
    }

    #[test]
    fn what_was_chosen_comes_before_what_only_resembles_it() {
        let t = TempFile::new("resembles");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("かつB.", "かつB.", "活B.").unwrap();
        for shown in [
            list(&["活B.", "かつB.", "カツB.", "かつb.", "且つB."]),
            list(&["かつB.", "活B.", "カツB.", "かつb.", "且つB."]),
            list(&["かつB.", "かつb.", "活B.", "カツB.", "且つB."]),
        ] {
            assert_eq!(l.rerank("かつB.", shown)[0], "かつB.");
        }
    }

    #[test]
    fn a_word_in_letters_comes_as_last_written_however_short_or_low() {
        let t = TempFile::new("letters");
        let mut l = Learning::at(t.0.clone(), &cfg());
        let shown = list(&["api ", "アピ", "api", "亜日", "あぴ", "API", "Api"]);
        l.record("api", "API", "api ").unwrap();
        assert_eq!(l.rerank("api", shown.clone())[0], "API");
        l.record("api", "api", "API").unwrap();
        assert_eq!(l.rerank("api", shown.clone())[0], "api");
    }

    #[test]
    fn a_choice_the_list_lacks_is_put_into_it() {
        // 第三正規形 put together segment by segment: no candidate of the
        // engine's writes 正規形, and the choice still comes first
        let t = TempFile::new("lacking");
        let mut l = Learning::at(t.0.clone(), &cfg());
        let cands = list(&[
            "第三世紀形ではない。",
            "第三世紀系ではない。",
            "だいさんせいきけいではない。",
        ]);
        l.record(
            "だいさんせいきけいではない。",
            "第三正規形ではない。",
            &cands[0],
        )
        .unwrap();
        let got = l.rerank("だいさんせいきけいではない。", cands.clone());
        assert_eq!(got[0], "第三正規形ではない。");
        assert_eq!(got[1..], cands[..]);
        // the word in another sentence, a reading long enough to need no
        // context
        let got = l.rerank(
            "このかんけいはだいさんせいきけいにする。",
            list(&[
                "この関係は第三世紀系にする。",
                "この関係は第三世紀形にする。",
                "このかんけいはだいさんせいきけいにする。",
            ]),
        );
        assert_eq!(got[0], "この関係は第三正規形にする。");
        // a short one only next to its context: 紙 before をき, not before が
        l.record("かみをきる", "紙を切る", "髪を切る").unwrap();
        let other = list(&["髪が長い", "かみがながい"]);
        assert_eq!(l.rerank("かみがながい", other.clone()), other);
        let got = l.rerank(
            "あかいかみをきざむ",
            list(&["赤い髪を刻む", "赤い神を刻む"]),
        );
        assert_eq!(got[0], "赤い紙を刻む");
        // the reading in kana is no source of a form
        let kana = list(&["かみをきっておく"]);
        assert_eq!(l.rerank("かみをきっておく", kana.clone()), kana);
    }

    #[test]
    fn threshold_one_means_exact_reading_only() {
        let t = TempFile::new("exact-only");
        let strict = LearningCfg {
            similarity_threshold: 1.0,
            words: false,
            ..cfg()
        };
        let mut l = Learning::at(t.0.clone(), &strict);
        l.record("きしゃにれんらく", "貴社に連絡", "記者に連絡")
            .unwrap();
        let cands = list(&["記者に連絡します", "貴社に連絡します"]);
        assert_eq!(l.rerank("きしゃにれんらくします", cands.clone()), cands);
    }

    #[test]
    fn forgetting_a_candidate_drops_its_choices_everywhere() {
        let t = TempFile::new("forget");
        let mut a = Learning::at(t.0.clone(), &cfg());
        let mut b = Learning::at(t.0.clone(), &cfg());
        a.record("かみ", "紙", "神").unwrap();
        assert_eq!(a.rerank("かみ", list(&["神", "紙"]))[0], "紙");
        // nothing learned for 神: nothing to forget
        assert!(!a.forget("かみ", "神").unwrap());
        assert!(a.forget("かみ", "紙").unwrap());
        assert_eq!(a.rerank("かみ", list(&["神", "紙"]))[0], "神");
        assert_eq!(a.len(), 0);
        // another process sees it
        assert_eq!(b.rerank("かみ", list(&["神", "紙"]))[0], "神");
    }

    #[test]
    fn forgetting_leaves_a_word_learned_elsewhere() {
        let t = TempFile::new("forget-word");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("かさのした", "傘の下", "笠の下").unwrap();
        // 傘 was learned before のし: not what put 傘の下 up for かさの
        assert!(!l.forget("かさの", "傘の下").unwrap());
        assert_eq!(
            l.rerank("かさのしたで", list(&["笠の下で", "傘の下で"]))[0],
            "傘の下で"
        );
        // where it applies, it goes
        assert!(l.forget("かさのしたで", "傘の下で").unwrap());
    }

    #[test]
    fn a_choice_still_being_written_is_in_effect_for_the_next_list_and_forgotten_after() {
        let t = TempFile::new("queued");
        std::fs::create_dir_all(t.0.parent().unwrap()).unwrap();
        let mut l = Learning::at(t.0.clone(), &cfg());
        let held = crate::private_file::try_locked(&t.0, || {
            l.appends
                .send(&t.0, line("かんじ", "感じ", "漢字").into_bytes());
            Ok(t.0.exists())
        });
        assert_eq!(held.unwrap(), Some(false));
        let shown = list(&["漢字", "感じ"]);
        assert_eq!(l.rerank("かんじ", shown.clone())[0], "感じ");
        assert!(l.forget("かんじ", "感じ").unwrap());
        assert_eq!(l.rerank("かんじ", shown)[0], "漢字");
    }

    #[test]
    fn choosing_back_cancels_and_other_processes_see_appends() {
        let t = TempFile::new("share");
        let mut a = Learning::at(t.0.clone(), &cfg());
        let mut b = Learning::at(t.0.clone(), &cfg());
        a.record("かみ", "紙", "神").unwrap();
        // `b` picks up the line `a` appended.
        assert_eq!(b.rerank("かみ", list(&["神", "紙"]))[0], "紙");
        b.record("かみ", "神", "紙").unwrap();
        assert_eq!(b.len(), 1);
        assert_eq!(a.rerank("かみ", list(&["紙", "神"]))[0], "神");
    }

    #[test]
    fn deleting_the_file_clears_and_partial_lines_wait() {
        let t = TempFile::new("clear");
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.record("かみ", "紙", "神").unwrap();
        assert_eq!(l.len(), 1);
        std::fs::remove_file(&t.0).unwrap();
        assert_eq!(l.len(), 0);
        // A line without its newline yet is not applied.
        std::fs::write(&t.0, r#"{"reading":"かみ","chosen":"紙","rejected":"神"}"#).unwrap();
        assert_eq!(l.len(), 0);
        let mut f = OpenOptions::new().append(true).open(&t.0).unwrap();
        f.write_all(b"\n").unwrap();
        assert_eq!(l.len(), 1);
    }

    /// The choices and word choices in effect, with their counts.
    fn in_effect(l: &Learning) -> (Vec<(String, u32)>, Vec<(String, u32)>) {
        let mut s: Vec<(String, u32)> = l
            .by_key
            .iter()
            .filter(|(_, &i)| l.entries[i].count > 0)
            .map(|(k, &i)| (format!("{k:?}"), l.entries[i].count))
            .collect();
        let mut w: Vec<(String, u32)> = l
            .words
            .iter()
            .filter(|w| w.count > 0)
            .map(|w| (format!("{:?}", w.word), w.count))
            .collect();
        s.sort();
        w.sort();
        (s, w)
    }

    fn line(reading: &str, chosen: &str, rejected: &str) -> String {
        format!(
            "{{\"reading\":\"{reading}\",\"chosen\":\"{chosen}\",\"rejected\":\"{rejected}\"}}\n"
        )
    }

    /// A log of many lines and few choices: the same ones made again and
    /// again, one chosen back, one forgotten.
    fn long_log() -> String {
        let mut log = String::new();
        for _ in 0..300 {
            log += &line("きしゃにれんらく", "貴社に連絡", "記者に連絡");
            log += &line("かみをきる", "紙を切る", "髪を切る");
        }
        log += &line("かみ", "紙", "神");
        log += &line("かみ", "神", "紙");
        log += &line("こうえん", "公演", "公園");
        log += "{\"reading\":\"こうえん\",\"chosen\":\"公演\",\"forget\":true}\n";
        log
    }

    #[test]
    fn a_long_log_is_compacted_to_what_is_in_effect() {
        let t = TempFile::new("compact");
        std::fs::create_dir_all(t.0.parent().unwrap()).unwrap();
        std::fs::write(&t.0, long_log()).unwrap();
        let before = Learning::load(t.0.clone(), &cfg());
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.len();
        let text = std::fs::read_to_string(&t.0).unwrap();
        // a first line, two choices and their word choices (and 神 over 紙)
        assert!(text.lines().count() < 10, "{text}");
        assert!(text.starts_with("{\"compacted\":"), "{text}");
        assert!(text.contains("\"count\":300"), "{text}");
        assert!(!text.contains("公演"), "{text}");
        assert_eq!(in_effect(&l), in_effect(&before));
        // read again, it is the same, and is not compacted again
        let mut again = Learning::at(t.0.clone(), &cfg());
        again.len();
        assert_eq!(in_effect(&again), in_effect(&before));
        assert_eq!(std::fs::read_to_string(&t.0).unwrap(), text);
        // and reranks as before
        let cands = list(&["髪を切っておく", "紙を切っておく"]);
        assert_eq!(l.rerank("かみをきっておく", cands)[0], "紙を切っておく");
        // no file of its own is left but the lock every writer takes
        let files: Vec<String> = std::fs::read_dir(t.0.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| !n.ends_with(".lock"))
            .collect();
        assert_eq!(files.len(), 1, "{files:?}");
    }

    #[test]
    fn a_short_or_tight_log_is_left_as_it_is() {
        let t = TempFile::new("no-compact");
        std::fs::create_dir_all(t.0.parent().unwrap()).unwrap();
        let log = line("かみ", "紙", "神").repeat(COMPACT_FLOOR / 2);
        std::fs::write(&t.0, &log).unwrap();
        Learning::at(t.0.clone(), &cfg()).len();
        assert_eq!(std::fs::read_to_string(&t.0).unwrap(), log);
    }

    #[test]
    fn other_processes_read_a_compacted_log_again() {
        let t = TempFile::new("compact-share");
        std::fs::create_dir_all(t.0.parent().unwrap()).unwrap();
        // `short` read the log while it was a line, `long` while it was
        // long: the compacted file is longer than the one and shorter than
        // the other
        std::fs::write(&t.0, line("かみ", "神", "紙")).unwrap();
        let mut short = Learning::load(t.0.clone(), &cfg());
        let log = long_log();
        let mut f = OpenOptions::new().append(true).open(&t.0).unwrap();
        f.write_all(log.as_bytes()).unwrap();
        let mut long = Learning::load(t.0.clone(), &cfg());
        let before = in_effect(&long);
        let mut l = Learning::at(t.0.clone(), &cfg());
        l.len();
        assert_eq!(in_effect(&l), before);
        assert!(std::fs::metadata(&t.0).unwrap().len() > short.tail.offset());
        assert!(std::fs::metadata(&t.0).unwrap().len() < long.tail.offset());
        short.sync();
        long.sync();
        assert_eq!(in_effect(&short), before);
        assert_eq!(in_effect(&long), before);
        // a choice after it is appended as before and seen by all
        l.record("てんき", "転機", "天気").unwrap();
        assert_eq!(short.rerank("てんき", list(&["天気", "転機"]))[0], "転機");
    }

    #[test]
    fn a_log_appended_to_meanwhile_is_not_replaced() {
        let t = TempFile::new("compact-race");
        std::fs::create_dir_all(t.0.parent().unwrap()).unwrap();
        std::fs::write(&t.0, long_log()).unwrap();
        let mut l = Learning::load(t.0.clone(), &cfg());
        // another process appends after this one read the log
        let mut f = OpenOptions::new().append(true).open(&t.0).unwrap();
        f.write_all(line("てんき", "転機", "天気").as_bytes())
            .unwrap();
        let text = std::fs::read_to_string(&t.0).unwrap();
        assert!(!l.compact().unwrap());
        assert_eq!(std::fs::read_to_string(&t.0).unwrap(), text);
        let files = std::fs::read_dir(t.0.parent().unwrap()).unwrap().count();
        assert_eq!(files, 1);
    }

    #[test]
    fn a_version_before_compaction_reads_a_compacted_log() {
        // what the lines of the log were to it
        #[derive(Deserialize)]
        #[allow(dead_code)]
        struct Before {
            reading: String,
            chosen: String,
            #[serde(default)]
            rejected: String,
            #[serde(default)]
            forget: bool,
        }
        let t = TempFile::new("compact-old");
        std::fs::create_dir_all(t.0.parent().unwrap()).unwrap();
        std::fs::write(&t.0, long_log()).unwrap();
        Learning::at(t.0.clone(), &cfg()).len();
        let text = std::fs::read_to_string(&t.0).unwrap();
        let read: Vec<Before> = text
            .lines()
            .filter_map(|l| serde_json::from_str::<Before>(l).ok())
            .collect();
        // the sentence choices, each once; the first line and the word
        // choices skipped
        let mut chosen: Vec<&str> = read.iter().map(|r| r.chosen.as_str()).collect();
        chosen.sort();
        assert_eq!(chosen, ["神", "紙を切る", "貴社に連絡"]);
    }
}
