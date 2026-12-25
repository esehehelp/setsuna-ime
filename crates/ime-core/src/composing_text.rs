//! Romaji → hiragana composing buffer.
//!
//! Romaji composition is IME behaviour, so it lives in the frontend; the
//! engine only ever sees the finished hiragana. The buffer keeps the raw
//! input text and derives hiragana + pending romaji after each edit. That
//! keeps `nn` disambiguation deterministic across typing and commit.
//! Backspace and cursor moves first rewrite the raw text as the shown kana
//! (plus pending romaji), so they act on what the user sees: one kana, not
//! one romaji letter hidden behind it.
//!
//! With a mixed-input model (`set_mixed`), the letters are split into
//! Japanese and English spans (`crate::mixed`): the reading keeps the
//! English words as typed (the engine passes them through), letters keep
//! their case and typed ASCII symbols are shown per span (`.` in
//! `example.com`, 。 after Japanese).

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::char_forms::InputMode;
use crate::mixed::{Lang, MixedModel, Span};

const ROMAJI_TABLE: &[(&str, &str)] = &[
    // four-letter — explicit small-tsu spellings (`ltsu` / `xtsu`). Without
    // these the 3-letter `tsu` → つ entry would win and leave the `l`/`x`
    // prefix stranded in the buffer.
    ("ltsu", "っ"),
    ("xtsu", "っ"),
    // three-letter (yōon + small kana with y-row + extended th/dh/v)
    ("shi", "し"),
    ("chi", "ち"),
    ("tsu", "つ"),
    ("sha", "しゃ"),
    ("shu", "しゅ"),
    ("sho", "しょ"),
    ("cha", "ちゃ"),
    ("chu", "ちゅ"),
    ("cho", "ちょ"),
    ("tya", "ちゃ"),
    ("tyu", "ちゅ"),
    ("tyo", "ちょ"),
    ("sya", "しゃ"),
    ("syu", "しゅ"),
    ("syo", "しょ"),
    ("nya", "にゃ"),
    ("nyu", "にゅ"),
    ("nyo", "にょ"),
    ("hya", "ひゃ"),
    ("hyu", "ひゅ"),
    ("hyo", "ひょ"),
    ("mya", "みゃ"),
    ("myu", "みゅ"),
    ("myo", "みょ"),
    ("rya", "りゃ"),
    ("ryu", "りゅ"),
    ("ryo", "りょ"),
    ("gya", "ぎゃ"),
    ("gyu", "ぎゅ"),
    ("gyo", "ぎょ"),
    ("bya", "びゃ"),
    ("byu", "びゅ"),
    ("byo", "びょ"),
    ("pya", "ぴゃ"),
    ("pyu", "ぴゅ"),
    ("pyo", "ぴょ"),
    ("kya", "きゃ"),
    ("kyu", "きゅ"),
    ("kyo", "きょ"),
    ("jya", "じゃ"),
    ("jyu", "じゅ"),
    ("jyo", "じょ"),
    // small-kana — `x`- and `l`-prefixed aliases. MS-IME defaults to `l`
    // for small kana, so both families are accepted.
    ("xtu", "っ"),
    ("ltu", "っ"),
    ("xya", "ゃ"),
    ("xyu", "ゅ"),
    ("xyo", "ょ"),
    ("xwa", "ゎ"),
    ("lya", "ゃ"),
    ("lyu", "ゅ"),
    ("lyo", "ょ"),
    ("lwa", "ゎ"),
    // th/dh-row — small vowel on て / で base (katakana カ spellings).
    ("tha", "てぁ"),
    ("thi", "てぃ"),
    ("thu", "てゅ"),
    ("the", "てぇ"),
    ("tho", "てょ"),
    ("dha", "でぁ"),
    ("dhi", "でぃ"),
    ("dhu", "でゅ"),
    ("dhe", "でぇ"),
    ("dho", "でょ"),
    // v-row yōon
    ("vya", "ゔゃ"),
    ("vyu", "ゔゅ"),
    ("vyo", "ゔょ"),
    // extended foreign-sound yōon that MS-IME accepts but were missing here:
    // ち/し + small え, つ + small vowel, ふ + small y-row. Without them these
    // sequences stranded in the buffer and committed as raw latin.
    ("che", "ちぇ"),
    ("she", "しぇ"),
    ("tsa", "つぁ"),
    ("tsi", "つぃ"),
    ("tse", "つぇ"),
    ("tso", "つぉ"),
    ("fya", "ふゃ"),
    ("fyu", "ふゅ"),
    ("fyo", "ふょ"),
    // the rest of MS-IME's and Mozc's y-row and w-row: small い / え after
    // each consonant's i-kana (tye ちぇ, nye にぇ), the z- / c- / d- spellings
    // of じゃ / ちゃ / ぢゃ, small vowels after と / ど / く / ぐ / す / ふ / う
    // (twu とぅ, kwa くぁ, who うぉ). Without them `tye` stranded the `t` as
    // a letter.
    ("kyi", "きぃ"),
    ("kye", "きぇ"),
    ("gyi", "ぎぃ"),
    ("gye", "ぎぇ"),
    ("syi", "しぃ"),
    ("sye", "しぇ"),
    ("zya", "じゃ"),
    ("zyi", "じぃ"),
    ("zyu", "じゅ"),
    ("zye", "じぇ"),
    ("zyo", "じょ"),
    ("jyi", "じぃ"),
    ("jye", "じぇ"),
    ("tyi", "ちぃ"),
    ("tye", "ちぇ"),
    ("cya", "ちゃ"),
    ("cyi", "ちぃ"),
    ("cyu", "ちゅ"),
    ("cye", "ちぇ"),
    ("cyo", "ちょ"),
    ("dya", "ぢゃ"),
    ("dyi", "ぢぃ"),
    ("dyu", "ぢゅ"),
    ("dye", "ぢぇ"),
    ("dyo", "ぢょ"),
    ("nyi", "にぃ"),
    ("nye", "にぇ"),
    ("hyi", "ひぃ"),
    ("hye", "ひぇ"),
    ("byi", "びぃ"),
    ("bye", "びぇ"),
    ("pyi", "ぴぃ"),
    ("pye", "ぴぇ"),
    ("myi", "みぃ"),
    ("mye", "みぇ"),
    ("ryi", "りぃ"),
    ("rye", "りぇ"),
    ("fyi", "ふぃ"),
    ("fye", "ふぇ"),
    ("vyi", "ゔぃ"),
    ("vye", "ゔぇ"),
    ("twa", "とぁ"),
    ("twi", "とぃ"),
    ("twu", "とぅ"),
    ("twe", "とぇ"),
    ("two", "とぉ"),
    ("dwa", "どぁ"),
    ("dwi", "どぃ"),
    ("dwu", "どぅ"),
    ("dwe", "どぇ"),
    ("dwo", "どぉ"),
    ("kwa", "くぁ"),
    ("qwa", "くぁ"),
    ("qwi", "くぃ"),
    ("qwu", "くぅ"),
    ("qwe", "くぇ"),
    ("qwo", "くぉ"),
    ("gwa", "ぐぁ"),
    ("gwi", "ぐぃ"),
    ("gwu", "ぐぅ"),
    ("gwe", "ぐぇ"),
    ("gwo", "ぐぉ"),
    ("swa", "すぁ"),
    ("swi", "すぃ"),
    ("swu", "すぅ"),
    ("swe", "すぇ"),
    ("swo", "すぉ"),
    ("fwa", "ふぁ"),
    ("fwi", "ふぃ"),
    ("fwu", "ふぅ"),
    ("fwe", "ふぇ"),
    ("fwo", "ふぉ"),
    ("wha", "うぁ"),
    ("whi", "うぃ"),
    ("whu", "う"),
    ("whe", "うぇ"),
    ("who", "うぉ"),
    // two-letter
    ("zh", "←"),
    ("zj", "↓"),
    ("zk", "↑"),
    ("zl", "→"),
    ("ka", "か"),
    ("ki", "き"),
    ("ku", "く"),
    ("ke", "け"),
    ("ko", "こ"),
    ("sa", "さ"),
    ("si", "し"),
    ("su", "す"),
    ("se", "せ"),
    ("so", "そ"),
    ("ta", "た"),
    ("ti", "ち"),
    ("tu", "つ"),
    ("te", "て"),
    ("to", "と"),
    ("na", "な"),
    ("ni", "に"),
    ("nu", "ぬ"),
    ("ne", "ね"),
    ("no", "の"),
    ("ha", "は"),
    ("hi", "ひ"),
    ("hu", "ふ"),
    ("he", "へ"),
    ("ho", "ほ"),
    ("ma", "ま"),
    ("mi", "み"),
    ("mu", "む"),
    ("me", "め"),
    ("mo", "も"),
    ("ya", "や"),
    ("yi", "い"),
    ("yu", "ゆ"),
    ("ye", "いぇ"),
    ("yo", "よ"),
    ("ra", "ら"),
    ("ri", "り"),
    ("ru", "る"),
    ("re", "れ"),
    ("ro", "ろ"),
    ("wa", "わ"),
    ("wi", "うぃ"),
    ("wu", "う"),
    ("we", "うぇ"),
    ("wo", "を"),
    ("ga", "が"),
    ("gi", "ぎ"),
    ("gu", "ぐ"),
    ("ge", "げ"),
    ("go", "ご"),
    ("za", "ざ"),
    ("zi", "じ"),
    ("zu", "ず"),
    ("ze", "ぜ"),
    ("zo", "ぞ"),
    ("da", "だ"),
    ("di", "ぢ"),
    ("du", "づ"),
    ("de", "で"),
    ("do", "ど"),
    ("ba", "ば"),
    ("bi", "び"),
    ("bu", "ぶ"),
    ("be", "べ"),
    ("bo", "ぼ"),
    ("pa", "ぱ"),
    ("pi", "ぴ"),
    ("pu", "ぷ"),
    ("pe", "ぺ"),
    ("po", "ぽ"),
    ("fa", "ふぁ"),
    ("fi", "ふぃ"),
    ("fu", "ふ"),
    ("fe", "ふぇ"),
    ("fo", "ふぉ"),
    ("ja", "じゃ"),
    ("ji", "じ"),
    ("ju", "じゅ"),
    ("je", "じぇ"),
    ("jo", "じょ"),
    ("va", "ゔぁ"),
    ("vi", "ゔぃ"),
    ("vu", "ゔ"),
    ("ve", "ゔぇ"),
    ("vo", "ゔぉ"),
    ("xa", "ぁ"),
    ("xi", "ぃ"),
    ("xu", "ぅ"),
    ("xe", "ぇ"),
    ("xo", "ぉ"),
    ("la", "ぁ"),
    ("li", "ぃ"),
    ("lu", "ぅ"),
    ("le", "ぇ"),
    ("lo", "ぉ"),
    // Note: "nn" intentionally NOT in the table; the raw converter treats it
    // as a hard ん boundary, so `nne` becomes んえ.
    // single vowels
    ("a", "あ"),
    ("i", "い"),
    ("u", "う"),
    ("e", "え"),
    ("o", "お"),
];

#[derive(Debug, Clone, Default)]
pub struct ComposingText {
    raw: String,
    /// Raw ASCII characters as originally typed for this buffer (preserving
    /// case and exact romaji spelling across conversions and mode switches).
    typed_raw: String,
    hiragana: String,
    pending: String,
    /// Cursor measured in UTF-8 code points (chars) into `raw`.
    cursor: usize,
    mode: InputMode,
    auto_ascii_enabled: bool,
    auto_ascii_suppressed: bool,
    ascii_mode_active: bool,
    non_mixed_symbols: HashMap<char, String>,
    mixed: Option<MixedInput>,
    /// The reading lexicon the mixed model reads words spelled wholly in
    /// kana by (`MixedModel::segment_with`).
    lexicon: Option<crate::lexicon::Shared>,
    /// ず and づ put as the mixed model's kana model reads them
    /// (`typo::voicing`): つずく reads つづく.
    voicing: bool,
}

/// Mixed Japanese / English input: the model splitting the typed text, what
/// each ASCII symbol shows in Japanese, and the text before the caret.
#[derive(Debug, Clone)]
struct MixedInput {
    model: Arc<MixedModel>,
    symbols: HashMap<char, String>,
    before: String,
    casing: crate::mixed::Casing,
    cache: RefCell<MixedCache>,
}

/// Memoized `MixedModel::cased_with` outputs for the current `(before, lexicon,
/// casing, romaji_table)` so repeated queries on one Space / Enter (`ends_in_english`,
/// `full_reading`, `reads_otherwise_when_done`, `commit_reading`, `voicing_alt`, etc.)
/// avoid re-running the O(N²) DP.
#[derive(Debug, Clone, Default)]
struct MixedCache {
    romaji_gen: u64,
    entries: Vec<(String, bool, Vec<char>, Vec<Span>)>,
}

const MIXED_CACHE_CAP: usize = 8;

/// Chars of the text before the caret the mixed model looks at.
const MIXED_BEFORE: usize = 32;

impl ComposingText {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    /// Completed hiragana portion (used as the model's reading input
    /// during live conversion — pending romaji is excluded on purpose).
    pub fn hiragana(&self) -> &str {
        &self.hiragana
    }

    /// Un-converted romaji tail (e.g. `"k"` while the user is in the middle
    /// of typing `kak`). Shown verbatim at the end of the preedit and
    /// excluded from backend conversion.
    pub fn pending_romaji(&self) -> &str {
        &self.pending
    }

    /// What the next letter would be read after as romaji: the pending romaji,
    /// when the next letter goes at the end and the letters being typed are no
    /// English word (none of them a capital). None otherwise.
    pub fn romaji_context(&self) -> Option<&str> {
        if self.ascii_mode_active || self.cursor != self.raw.chars().count() {
            return None;
        }
        let english = self
            .raw
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_alphabetic())
            .any(|c| c.is_ascii_uppercase());
        (!english).then_some(self.pending.as_str())
    }

    pub fn mode(&self) -> InputMode {
        self.mode
    }

    pub fn set_auto_ascii(&mut self, enabled: bool) {
        self.auto_ascii_enabled = enabled;
        self.sync_ascii_mode();
        self.recompute(false);
    }

    pub fn auto_ascii_enabled(&self) -> bool {
        self.auto_ascii_enabled
    }

    pub fn is_auto_ascii(&self) -> bool {
        self.mode.is_kana()
            && self.auto_ascii_enabled
            && !self.auto_ascii_suppressed
            && !table_reads_keys(&self.typed_raw)
            && is_auto_ascii_prefix(&self.typed_raw, self.mixed.is_some())
    }

    pub fn is_ascii_mode(&self) -> bool {
        self.ascii_mode_active
    }

    pub fn typed_raw(&self) -> &str {
        &self.typed_raw
    }

    pub(crate) fn raw(&self) -> &str {
        &self.raw
    }

    pub(crate) fn raw_len(&self) -> usize {
        self.raw.chars().count()
    }

    pub(crate) fn raw_before_last(&self) -> Option<char> {
        self.raw.chars().rev().nth(1)
    }

    pub(crate) fn takes_romaji_at_the_end(&self) -> bool {
        self.mixed.is_some()
            && self.mode == InputMode::Hiragana
            && !self.ascii_mode_active
            && self.cursor == self.raw_len()
            && crate::romaji_table::active().is_none()
    }

    pub(crate) fn remove_raw(&mut self, at: usize) {
        let same = self.typed_raw.chars().count() == self.raw_len();
        let without = |text: &str| -> String {
            let kept = text.chars().enumerate().filter(|(i, _)| *i != at);
            kept.map(|(_, c)| c).collect()
        };
        self.raw = without(&self.raw);
        self.typed_raw = if same {
            without(&self.typed_raw)
        } else {
            crate::char_forms::romaji_of(&self.raw)
        };
        self.cursor = self.cursor.min(self.raw_len());
        self.recompute(false);
    }

    pub(crate) fn extra_of_a_pair(&self, first: usize) -> Option<usize> {
        let model = &self.mixed.as_ref()?.model;
        let raw: Vec<char> = self.raw.chars().collect();
        let of_a_word = |c: &char| c.is_ascii_lowercase() || *c == '-';
        let other = raw[..first].iter().rposition(|c| !of_a_word(c));
        let from = other.map_or(0, |i| i + 1);
        crate::typo::extra_of_a_pair(&raw[from..], first - from, model)
            .map(|second| first + usize::from(second))
    }

    /// Switch the input mode while preserving any uncommitted buffer and
    /// re-rendering it according to `mode`.
    pub fn set_mode(&mut self, mode: InputMode) {
        let was_auto_ascii = self.ascii_mode_active && self.mode.is_kana();
        self.mode = mode;
        if self.raw.is_empty() && self.typed_raw.is_empty() {
            self.ascii_mode_active = mode.is_alnum();
            return;
        }
        if self.typed_raw.is_empty() {
            self.typed_raw = crate::char_forms::romaji_of(&self.raw);
        }
        self.auto_ascii_suppressed = mode.is_kana();
        self.ascii_mode_active = mode.is_alnum();
        if self.ascii_mode_active {
            self.raw = self.typed_raw.clone();
        } else {
            self.raw = self.raw_for_kana_mode(&self.typed_raw, was_auto_ascii);
        }
        self.cursor = self.raw.chars().count();
        self.clear_mixed_cache();
        self.recompute(false);
    }

    /// Populate the buffer directly from raw ASCII text (e.g. when migrating
    /// out of temporary `Phase::Alphabet` on a mode switch) and render in `mode`.
    pub fn set_raw_text(&mut self, raw: &str, mode: InputMode) {
        self.typed_raw = raw.to_string();
        self.raw = raw.to_string();
        self.cursor = self.raw.chars().count();
        self.set_mode(mode);
    }

    fn raw_for_kana_mode(&self, typed: &str, as_romaji: bool) -> String {
        let case_sensitive = crate::romaji_table::active().is_some_and(|t| t.case_sensitive());
        if self.mixed.is_some() {
            if as_romaji && !case_sensitive {
                return typed.to_ascii_lowercase();
            }
            return typed.to_string();
        }
        let mut out = String::with_capacity(typed.len());
        for c in typed.chars() {
            if c.is_ascii_alphabetic() {
                out.push(if case_sensitive {
                    c
                } else {
                    c.to_ascii_lowercase()
                });
            } else if c != '-' && c.is_ascii_punctuation() {
                if let Some(s) = self.non_mixed_symbols.get(&c) {
                    out.push_str(s);
                } else {
                    out.push(c);
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    fn sync_ascii_mode(&mut self) {
        let want = self.mode.is_alnum() || self.is_auto_ascii();
        let after: String = self.raw.chars().skip(self.cursor).collect();
        if !self.ascii_mode_active && want {
            self.ascii_mode_active = true;
            if !self.typed_raw.is_empty() {
                self.raw = self.typed_raw.clone();
                let after = crate::char_forms::romaji_of(&after);
                self.cursor = self
                    .raw
                    .chars()
                    .count()
                    .saturating_sub(after.chars().count());
            }
        } else if self.ascii_mode_active && !want {
            self.ascii_mode_active = false;
            self.raw = self.raw_for_kana_mode(&self.typed_raw, self.auto_ascii_suppressed);
            let after = self.raw_for_kana_mode(&after, self.auto_ascii_suppressed);
            self.cursor = self
                .raw
                .chars()
                .count()
                .saturating_sub(after.chars().count());
        }
    }

    fn format_for_mode(&self, text: &str) -> String {
        match self.mode {
            InputMode::Katakana => crate::kana_candidates::to_katakana(text),
            InputMode::HalfKatakana => {
                crate::char_forms::to_half_katakana(&crate::kana_candidates::to_katakana(text))
            }
            _ => text.to_string(),
        }
    }

    /// The reading live conversion converts: the kana typed and a pending
    /// `n` as ん (`kekkon` is けっこん, not けっこ: a word typed to its end
    /// ends in ん, and a vowel after it converts again).
    pub fn live_reading(&self) -> String {
        if self.pending == "n" {
            format!("{}ん", self.hiragana)
        } else {
            self.hiragana.clone()
        }
    }

    /// Whether `live_reading` ends in a pending `n` read as ん, which the
    /// next key may still make な or にゃ.
    pub fn n_pending(&self) -> bool {
        self.pending == "n"
    }

    /// The romaji shown after the conversion of `live_reading`: the pending
    /// romaji but an `n` the reading holds.
    pub fn live_pending(&self) -> &str {
        if self.pending == "n" {
            ""
        } else {
            &self.pending
        }
    }

    /// `live_pending`, to append after a conversion of `live_reading` that
    /// is committed, then reset (`kekkon`: 結婚, not 結婚ん).
    pub fn commit_live_tail(&mut self) -> String {
        let tail = flushed(self.live_pending());
        self.reset();
        tail
    }

    /// Split the input with `model` (`None`: every letter is romaji);
    /// `symbols` is `[frontend.symbols]`, what ASCII symbols show in
    /// Japanese, `casing` what the English is cased.
    pub fn set_mixed(
        &mut self,
        model: Option<Arc<MixedModel>>,
        symbols: &BTreeMap<String, String>,
        casing: crate::mixed::Casing,
    ) {
        let sym_map: HashMap<char, String> = crate::config::SYMBOL_CHARS
            .iter()
            .filter_map(|(name, c)| symbols.get(*name).map(|s| (*c, s.clone())))
            .collect();
        self.non_mixed_symbols = sym_map.clone();
        self.mixed = model.map(|model| MixedInput {
            model,
            symbols: sym_map,
            before: String::new(),
            casing,
            cache: RefCell::default(),
        });
        self.sync_ascii_mode();
        self.recompute(false);
    }

    /// The reading lexicon for the mixed model (`None`: none).
    pub fn set_lexicon(&mut self, lexicon: Option<crate::lexicon::Shared>) {
        self.lexicon = lexicon;
        self.clear_mixed_cache();
        if self.mixed.is_some() {
            self.recompute(false);
        }
    }

    /// Whether ず and づ are put as the kana model reads them (つずく reads
    /// つづく; with mixed input only, whose kana model judges).
    pub fn set_voicing(&mut self, on: bool) {
        self.voicing = on;
        self.recompute(false);
    }

    /// The other reading to convert besides the one done typing (as
    /// `commit_reading` reads it), as ず and づ go: the reading as typed
    /// where they were swapped (きずいたら, read きづいたら: 築いたら) but for
    /// sure (つずく), or the reading with them swapped where it reads better
    /// short of correcting it (きずく: 気づく). `None` for none.
    pub fn voicing_alt(&self) -> Option<String> {
        let mixed = self.mixed.as_ref().filter(|_| self.voicing)?;
        let typed = self.convert_as_typed(&self.raw, true).text;
        let typed = self.with_the_n_left_out(&self.raw, typed);
        let voiced = self.voiced(typed.clone());
        if voiced != typed {
            // not where all of it is sure (つずく: no word)
            let sure = self.voicing_at(&typed, mixed, crate::typo::VOICING_SURE);
            return (sure.as_ref() != Some(&voiced)).then_some(typed);
        }
        self.voicing_at(&typed, mixed, crate::typo::VOICING_OFFER)
    }

    fn voicing_at(&self, kana: &str, mixed: &MixedInput, margin: f64) -> Option<String> {
        let lexicon = self.lexicon.as_ref().and_then(|l| l.get());
        crate::typo::voicing_with(kana, &mixed.model, lexicon, margin)
    }

    pub fn typo_alt(&self) -> Option<String> {
        let model = self.mixed_model();
        if crate::romaji_table::active().is_some() {
            return crate::typo::correct(&self.romaji(), model.as_deref());
        }
        crate::typo::correct_parts(&self.romaji(), model.as_deref(), |part| self.as_kana(part))
    }

    /// The reading with the capitals a Shift released a key late left read
    /// as romaji (`typo::shift_slips`: IMENo, read IMEの), to convert next
    /// to the one typed; `None` for none, or without mixed input (which
    /// alone reads a capital as English).
    pub fn shift_slip_alt(&self) -> Option<String> {
        self.mixed.as_ref()?;
        let fixed = crate::typo::shift_slips(&self.raw)?;
        let converted = self.convert(&fixed, true);
        let reading = converted.text + &converted.pending;
        // read as English again (the capital lowercase): nothing to offer
        (!reading.eq_ignore_ascii_case(&self.full_reading())).then_some(reading)
    }

    /// `text` with ず and づ as the kana model reads them, when it does.
    fn voiced(&self, text: String) -> String {
        match self.mixed.as_ref().filter(|_| self.voicing) {
            Some(mixed) => self
                .voicing_at(&text, mixed, crate::typo::VOICING_FIX)
                .unwrap_or(text),
            None => text,
        }
    }

    /// The mixed-input model, if mixed input is on (its kana model judges
    /// typo corrections).
    pub fn mixed_model(&self) -> Option<Arc<MixedModel>> {
        self.mixed.as_ref().map(|m| m.model.clone())
    }

    pub fn is_mixed(&self) -> bool {
        self.mixed.is_some()
    }

    /// The text before the caret, for the mixed model.
    pub fn set_before(&mut self, before: &str) {
        if let Some(mixed) = self.mixed.as_mut() {
            let n = before.chars().count();
            let trimmed: String = before
                .chars()
                .skip(n.saturating_sub(MIXED_BEFORE))
                .collect();
            if mixed.before != trimmed {
                mixed.before = trimmed;
                mixed.cache.get_mut().entries.clear();
            }
            // as typing shows it even when the text before is the same (a
            // reading finished by `commit_reading` goes back to typing)
            self.recompute(false);
        }
    }

    /// The whole input read as romaji, English or not, with a pending `n`
    /// as ん (what F6–F8 convert, and the other reading of a mixed one).
    /// With mixed input, whose typed symbols are in the input as ASCII, the
    /// symbols as the Japanese spans show them: a `.` is 。, so a reading of
    /// Japanese only is the mixed reading itself (with the `.` left in, it
    /// was another reading, and its candidates, 今日はいい天気ですね.どこかに
    /// 行きませんか, came into the list after the first three).
    pub fn kana_reading(&self) -> String {
        let source = if self.ascii_mode_active && !self.typed_raw.is_empty() {
            &self.typed_raw
        } else {
            &self.raw
        };
        self.as_kana(source)
    }

    fn as_kana(&self, source: &str) -> String {
        let Some(mixed) = &self.mixed else {
            let converted = convert_raw(source, true);
            return converted.text + &converted.pending;
        };
        let chars: Vec<char> = source.chars().collect();
        let all = [Span {
            lang: Lang::Ja,
            start: 0,
            end: chars.len(),
        }];
        let (text, pending) = crate::mixed::render_parts(&chars, &all, true, &mixed.symbols);
        self.voiced(self.with_the_n_left_out(source, text)) + &pending
    }

    fn with_the_n_left_out(&self, typed: &str, text: String) -> String {
        let mixed = self.mixed.as_ref().filter(|_| self.voicing);
        let lexicon = self.lexicon.as_ref().and_then(|l| l.get());
        mixed
            .zip(lexicon)
            .and_then(|(m, l)| crate::typo::with_the_n_left_out(typed, &text, &m.model, l))
            .unwrap_or(text)
    }

    /// Whether the whole input is one word the mixed model has seen as
    /// Latin (`made`, `google`), however it reads.
    pub fn is_known_word(&self) -> bool {
        self.mixed.as_ref().is_some_and(|mixed| {
            self.raw.chars().all(|c| c.is_ascii_alphabetic()) && mixed.model.knows(&self.raw)
        })
    }

    /// Whether the composition ends in an English word.
    pub fn ends_in_english(&self) -> bool {
        let len = self.raw.chars().count();
        self.with_cased_mixed(&self.raw, true, |chars, spans| {
            let english = |s: &Span| s.lang == Lang::En;
            let phrase_colon = match spans {
                [.., a, b, mark] => {
                    english(a) && english(b) && b.end == mark.start && chars[mark.start..] == [':']
                }
                _ => false,
            };
            spans
                .last()
                .is_some_and(|span| (english(span) || phrase_colon) && span.end == len)
                && !crate::mixed::ends_in_a_unit_after_japanese(chars, spans)
        })
        .unwrap_or(false)
    }

    pub fn has_a_known_word(&self) -> bool {
        self.with_cased_mixed(&self.raw, true, |chars, spans| {
            let mut english = spans.iter().filter(|s| s.lang == Lang::En);
            let word = english.next().filter(|_| english.next().is_none())?;
            Some(chars[word.start..word.end].iter().collect::<String>())
        })
        .flatten()
        .zip(self.mixed.as_ref())
        .is_some_and(|(word, mixed)| mixed.model.knows(&word))
    }

    pub fn english_word_forms(&self) -> Option<(String, Vec<String>)> {
        let (word, typed, ends) = self.with_cased_mixed(&self.raw, true, |chars, spans| {
            let mut english = spans.iter().filter(|s| s.lang == Lang::En);
            let span = english.next().filter(|_| english.next().is_none())?;
            let word = &chars[span.start..span.end];
            word.iter().all(char::is_ascii_alphabetic).then(|| {
                let typed = self.raw.chars().skip(span.start).take(word.len());
                let ends = span.end == chars.len();
                (word.iter().collect::<String>(), typed.collect(), ends)
            })
        })??;
        let lower = word.to_ascii_lowercase();
        let capitalized = lower[..1].to_ascii_uppercase() + &lower[1..];
        let mut forms = vec![typed, word.to_ascii_uppercase(), capitalized, lower];
        if ends {
            let done = self.full_reading();
            let typing = self.convert(&self.raw, false);
            let typing = typing.text + &typing.pending;
            forms.extend(
                done.strip_suffix(word.as_str())
                    .and_then(|before| typing.strip_prefix(before))
                    .filter(|t| t.contains(|c: char| c.is_ascii_alphabetic()))
                    .filter(|t| t.contains(crate::reading_align::is_kana))
                    .map(str::to_string),
            );
        }
        let mut seen = vec![word.clone()];
        forms.retain(|f| {
            let new = !seen.contains(f);
            seen.push(f.clone());
            new
        });
        Some((word, forms))
    }

    /// Whether the composition ends in a lone `i`, which the word after it
    /// may make English (`i think`: `mixed::ends_in_lone_i`).
    pub fn ends_in_lone_i(&self) -> bool {
        self.mixed.is_some() && crate::mixed::ends_in_lone_i(&self.raw)
    }

    /// Whether the composition ends in a space (one typed after English).
    pub fn ends_with_space(&self) -> bool {
        self.raw.ends_with(' ')
    }

    /// Drop the spaces at the end of the composition, the cursor at its end.
    pub fn trim_end_spaces(&mut self) {
        let trimmed = self.raw.trim_end_matches(' ').len();
        self.raw.truncate(trimmed);
        let typed_trimmed = self.typed_raw.trim_end_matches(' ').len();
        self.typed_raw.truncate(typed_trimmed);
        self.cursor = self.raw.chars().count();
        self.recompute(false);
    }

    /// Whether the char left of the cursor is a digit.
    pub fn digit_before_cursor(&self) -> bool {
        self.cursor > 0
            && self
                .raw
                .chars()
                .nth(self.cursor - 1)
                .is_some_and(|c| c.is_ascii_digit())
    }

    pub fn input_char(&mut self, c: char) {
        let orig_c = c;
        // Mixed input keeps the case: Shift marks English; so does a table
        // with capitals (kana input: Shift+E is ぃ).
        let table = crate::romaji_table::active();
        let of_the_table = table
            .as_ref()
            .is_some_and(|t| t.uses(orig_c) || ('ぁ'..='ゖ').contains(&orig_c));
        if !orig_c.is_ascii() && !of_the_table {
            return;
        }
        if self.ascii_mode_active {
            self.insert_raw_at_cursor(orig_c);
            self.typed_raw = self.raw.clone();
            self.sync_ascii_mode();
            self.recompute(false);
            return;
        }
        let at_end = self.cursor == self.raw.chars().count();
        let c = if self.mixed.is_some() || table.as_ref().is_some_and(|t| t.case_sensitive()) {
            orig_c
        } else {
            orig_c.to_ascii_lowercase()
        };
        self.insert_raw_at_cursor(c);
        if at_end {
            self.typed_raw.push(orig_c);
        } else {
            self.typed_raw = crate::char_forms::romaji_of(&self.raw);
        }
        self.sync_ascii_mode();
        self.recompute(false);
    }

    /// Insert a punctuation / symbol key (`kana` in Japanese mode, `ascii` in
    /// raw ASCII / auto-ASCII mode).
    pub fn input_punctuation(&mut self, kana: &str, ascii: Option<char>) {
        if self.ascii_mode_active {
            if let Some(c) = ascii {
                self.insert_raw_at_cursor(c);
            } else {
                for ch in kana.chars() {
                    self.insert_raw_at_cursor(ch);
                }
            }
            self.typed_raw = self.raw.clone();
            self.sync_ascii_mode();
            self.recompute(false);
            return;
        }
        let at_end = self.cursor == self.raw.chars().count();
        if at_end {
            if let Some(c) = ascii {
                self.typed_raw.push(c);
                self.sync_ascii_mode();
                if self.ascii_mode_active {
                    self.recompute(false);
                    return;
                }
                self.flush_romaji_and_insert_inner(kana);
                return;
            }
        }
        self.flush_romaji_and_insert_inner(kana);
        self.typed_raw = crate::char_forms::romaji_of(&self.raw);
    }

    fn insert_raw_at_cursor(&mut self, c: char) {
        let byte_pos = byte_pos_for_char(&self.raw, self.cursor);
        self.raw.insert(byte_pos, c);
        self.cursor += 1;
    }

    fn recompute(&mut self, flush_final_n: bool) {
        if self.ascii_mode_active {
            self.pending.clear();
            self.hiragana = if self.mode == InputMode::FullAlnum {
                crate::char_forms::to_full_ascii(&self.raw)
            } else {
                self.raw.clone()
            };
            return;
        }
        let converted = self.convert(&self.raw, flush_final_n);
        self.hiragana = converted.text;
        self.pending = converted.pending;
    }

    /// Delete the character shown left of the cursor: a whole kana (`moji` →
    /// `も`, not `もj`), or one letter of still-pending romaji (`kak` → `か`).
    pub fn delete_left(&mut self) {
        if self.cursor == 0 {
            return;
        }
        if self.ascii_mode_active {
            let prev_char_start = byte_pos_for_char(&self.raw, self.cursor - 1);
            let next_char_start = byte_pos_for_char(&self.raw, self.cursor);
            self.raw.drain(prev_char_start..next_char_start);
            self.cursor -= 1;
            self.typed_raw = self.raw.clone();
            if self.raw.is_empty() {
                self.auto_ascii_suppressed = false;
            }
            self.sync_ascii_mode();
            self.recompute(false);
            return;
        }
        let pending_at_end = self.cursor == self.raw.chars().count() && !self.pending.is_empty();
        if !pending_at_end {
            self.freeze_to_preedit();
        }
        let prev_char_start = byte_pos_for_char(&self.raw, self.cursor - 1);
        let next_char_start = byte_pos_for_char(&self.raw, self.cursor);
        self.raw.drain(prev_char_start..next_char_start);
        self.cursor -= 1;
        if self.raw.is_empty() {
            self.typed_raw.clear();
            self.auto_ascii_suppressed = false;
        } else if pending_at_end && !self.typed_raw.is_empty() {
            self.typed_raw.pop();
        } else {
            self.typed_raw = crate::char_forms::romaji_of(&self.raw);
        }
        self.sync_ascii_mode();
        self.recompute(false);
    }

    /// Delete the character shown right of the cursor (Delete).
    pub fn delete_right(&mut self) {
        if self.ascii_mode_active {
            let total = self.raw.chars().count();
            if self.cursor >= total {
                return;
            }
            let start = byte_pos_for_char(&self.raw, self.cursor);
            let end = byte_pos_for_char(&self.raw, self.cursor + 1);
            self.raw.drain(start..end);
            self.typed_raw = self.raw.clone();
            if self.raw.is_empty() {
                self.auto_ascii_suppressed = false;
            }
            self.sync_ascii_mode();
            self.recompute(false);
            return;
        }
        self.freeze_to_preedit();
        let total = self.raw.chars().count();
        if self.cursor >= total {
            return;
        }
        let start = byte_pos_for_char(&self.raw, self.cursor);
        let end = byte_pos_for_char(&self.raw, self.cursor + 1);
        self.raw.drain(start..end);
        self.typed_raw = if self.raw.is_empty() {
            self.auto_ascii_suppressed = false;
            String::new()
        } else {
            crate::char_forms::romaji_of(&self.raw)
        };
        self.sync_ascii_mode();
        self.recompute(false);
    }

    /// Put the cursor at the start (`false`) or the end (`true`).
    pub fn move_cursor_to_edge(&mut self, end: bool) {
        if self.ascii_mode_active {
            self.cursor = if end { self.raw.chars().count() } else { 0 };
            return;
        }
        self.freeze_to_preedit();
        self.cursor = if end { self.raw.chars().count() } else { 0 };
        self.recompute(false);
    }

    /// Whether the cursor is after the last character.
    pub fn cursor_at_end(&self) -> bool {
        self.cursor == self.raw.chars().count()
    }

    /// The cursor as a char offset into [`Self::preedit`].
    pub fn caret(&self) -> usize {
        if self.ascii_mode_active {
            return self.cursor;
        }
        let cut = self.cursor_cut();
        let left = self.convert(&self.raw[..byte_pos_for_char(&self.raw, cut)], false);
        self.format_for_mode(&left.text).chars().count()
            + left.pending.chars().count()
            + (self.cursor - cut)
    }

    /// Where the input is read apart at the cursor: the cursor, or the start
    /// of the English word it is in (`english_word_around`), which reads
    /// whole and shows as typed.
    fn cursor_cut(&self) -> usize {
        self.english_word_around(self.cursor)
            .map_or(self.cursor, |(start, _)| start)
    }

    /// The whole reading with a pending `n` as ん and other pending romaji
    /// kept (what F6–F8 convert), leaving the buffer as it is.
    pub fn full_reading(&self) -> String {
        if self.ascii_mode_active {
            return self.preedit();
        }
        let converted = self.convert(&self.raw, true);
        converted.text + &converted.pending
    }

    /// The romaji typed for the composition (what F9 / F10 spell): the raw
    /// input, with any kana a cursor edit froze into it spelled back.
    pub fn romaji(&self) -> String {
        if !self.typed_raw.is_empty() && self.cursor == self.raw.chars().count() {
            return crate::char_forms::romaji_of(&self.typed_raw);
        }
        crate::char_forms::romaji_of(&self.raw)
    }

    /// Move the cursor by `delta` characters of the preedit, so it steps over
    /// kana rather than over the romaji letters behind them.
    pub fn move_cursor(&mut self, delta: i32) {
        if self.ascii_mode_active {
            let total = self.raw.chars().count() as i32;
            self.cursor = (self.cursor as i32 + delta).clamp(0, total) as usize;
            return;
        }
        self.freeze_to_preedit();
        let total = self.raw.chars().count() as i32;
        let new_cursor = (self.cursor as i32 + delta).clamp(0, total) as usize;
        self.cursor = new_cursor;
        self.recompute(false);
    }

    /// Rewrite `raw` as exactly what the preedit shows (converted kana plus
    /// any still-pending romaji, on each side of the cursor), keeping the
    /// cursor where it is on screen. After this, one `raw` char is one shown
    /// char. Pending romaji stays raw, so a trailing `n` or `k` still combines
    /// with the next letter typed; English stays as typed (`frozen`), and an
    /// English word the cursor is in stays whole: read apart, the letters
    /// right of the cursor were romaji (`google`, ← twice: googlえ).
    fn freeze_to_preedit(&mut self) {
        let (cut, word) = match self.english_word_around(self.cursor) {
            Some((start, end)) => (start, end),
            None => (self.cursor, self.cursor),
        };
        let chars: Vec<char> = self.raw.chars().collect();
        let part = |a: usize, b: usize| chars[a..b].iter().collect::<String>();
        let left = self.frozen(&part(0, cut), false);
        let right = self.frozen(&part(word, chars.len()), false);
        let mut raw = left.text;
        raw.push_str(&left.pending);
        let cursor = raw.chars().count() + (self.cursor - cut);
        raw.push_str(&part(cut, word));
        raw.push_str(&right.text);
        raw.push_str(&right.pending);
        self.cursor = cursor;
        self.raw = raw;
    }

    /// The chars (start, end) of the English word of mixed input that char
    /// offset `at` of `raw` falls inside of; `None` at a word's edge or
    /// outside any.
    fn english_word_around(&self, at: usize) -> Option<(usize, usize)> {
        let (start, end) = self.with_cased_mixed(&self.raw, false, |_, spans| {
            spans
                .iter()
                .find(|s| s.lang == Lang::En && s.start < at && at < s.end)
                .map(|s| (s.start, s.end))
        })??;
        let kept = self.mode == InputMode::Hiragana
            || self
                .raw
                .chars()
                .take(end)
                .skip(start)
                .any(|c| c.is_ascii_uppercase());
        kept.then_some((start, end))
    }

    fn word_at_cursor(&self) -> (usize, String, usize) {
        let Some((start, end)) = self.english_word_around(self.cursor) else {
            return (self.cursor, String::new(), self.cursor);
        };
        let word = self
            .with_cased_mixed(&self.raw, false, |chars, _| {
                chars[start..end].iter().collect()
            })
            .unwrap_or_default();
        (start, word, end)
    }

    /// Preedit text = converted raw text plus its pending romaji tail.
    pub fn preedit(&self) -> String {
        if self.ascii_mode_active {
            return if self.mode == InputMode::FullAlnum {
                crate::char_forms::to_full_ascii(&self.raw)
            } else {
                self.raw.clone()
            };
        }
        if self.cursor == self.raw.chars().count() {
            return format!("{}{}", self.format_for_mode(&self.hiragana), self.pending);
        }
        let (start, word, end) = self.word_at_cursor();
        let left = self.convert(&self.raw[..byte_pos_for_char(&self.raw, start)], false);
        let right = self.convert(&self.raw[byte_pos_for_char(&self.raw, end)..], false);
        let left_text = self.format_for_mode(&left.text);
        let right_text = self.format_for_mode(&right.text);
        let mut out = String::with_capacity(
            left_text.len()
                + left.pending.len()
                + word.len()
                + right_text.len()
                + right.pending.len(),
        );
        out.push_str(&left_text);
        out.push_str(&left.pending);
        out.push_str(&word);
        out.push_str(&right_text);
        out.push_str(&right.pending);
        out
    }

    /// Whether mixed input reads the composition otherwise once typing is
    /// done than while it is typed (`ok`: お and a pending k while typed,
    /// OK when done), a pending `n` read as ん either way: the candidates
    /// of the reading typed so far are then not what Enter commits.
    pub fn reads_otherwise_when_done(&self) -> bool {
        if self.ascii_mode_active || self.mixed.is_none() {
            return false;
        }
        let read = |c: Converted| {
            let pending = if c.pending == "n" { "ん" } else { &c.pending };
            c.text + pending
        };
        read(self.convert(&self.raw, true)) != read(self.convert(&self.raw, false))
    }

    pub(crate) fn ends_in_letters_typed_as_a_word(&self) -> bool {
        self.mixed.is_some()
            && self.raw.contains(|c: char| c.is_ascii_alphabetic())
            && self.raw.ends_with(|c: char| c.is_ascii_alphanumeric())
            && self
                .live_reading()
                .ends_with(|c: char| c.is_ascii_alphanumeric())
    }

    /// Commit flushes a pending raw `n` as ん, appends any other pending
    /// partial romaji verbatim, then resets.
    pub fn commit(&mut self) -> String {
        if self.ascii_mode_active {
            let out = self.preedit();
            self.reset();
            return out;
        }
        let converted = self.convert(&self.raw, true);
        let mut out = self.format_for_mode(&converted.text);
        out.push_str(&converted.pending);
        self.reset();
        out
    }

    /// The raw romaji tail to append AFTER a chosen candidate has replaced the
    /// hiragana reading (so typing `neko` + `k` + Enter on a candidate commits
    /// `猫k`, not `猫`). A pending `n` becomes ん; anything else stays raw. The
    /// superseded hiragana is discarded by the caller; this only resets state.
    pub fn commit_tail(&mut self) -> String {
        if self.ascii_mode_active {
            self.reset();
            return String::new();
        }
        // Use the reading's existing tail. Re-segmenting mixed input with
        // fin=false could reinterpret an English word frozen by Space and
        // append letters that are already part of the chosen candidate.
        let tail = if self.pending == "n" {
            self.format_for_mode("ん")
        } else {
            flushed(&self.pending)
        };
        self.reset();
        tail
    }

    /// Flush pending `n` as ん and return the full hiragana text, leaving
    /// the buffer otherwise in place for potential further editing (callers
    /// can `reset()` themselves). Used by the conversion path so the
    /// model sees a clean reading even if the user pressed Space before
    /// typing the final vowel.
    pub fn commit_reading(&mut self) -> String {
        if self.ascii_mode_active {
            return self.preedit();
        }
        let read = self.convert(&self.raw, true);
        let frozen = self.frozen(&self.raw, true);
        let raw = frozen.text + &frozen.pending;
        // the input as read, unless it reads otherwise so: a word typed with
        // Shift read up to its particle (Nandina + は) is no longer at the
        // input's end once the particle is kana, and read finished it split
        // elsewhere (Nand + いなは); the input stays as typed then
        if self.convert(&raw, true) == read {
            self.raw = raw;
        }
        let reading = read.text;
        self.cursor = self.raw.chars().count();
        // typing is done for this conversion: a mixed input reads as it did
        // above (`how` English, not ほ + a pending w)
        self.recompute(true);
        reading
    }

    /// Drop any pending romaji (flushing `n` → ん first, unless already
    /// converted) and splice the given kana at the end. Used for punctuation
    /// (`,` → `、`, `.` → `。`) so the composition keeps going instead of
    /// auto-committing the half-width character.
    pub fn flush_romaji_and_insert(&mut self, kana: &str) {
        let ascii = if kana.chars().count() == 1 {
            kana.chars()
                .next()
                .and_then(crate::char_forms::to_half_ascii)
        } else {
            None
        };
        self.input_punctuation(kana, ascii);
    }

    fn flush_romaji_and_insert_inner(&mut self, kana: &str) {
        if self.cursor < self.raw.chars().count() {
            self.freeze_to_preedit();
            let inside_word = self.english_word_around(self.cursor).is_some();
            let right = self
                .raw
                .split_off(byte_pos_for_char(&self.raw, self.cursor));
            if !inside_word {
                let left = self.convert(&self.raw, false);
                self.raw = left.text;
                if left.pending == "n" {
                    self.raw.push('ん');
                }
            }
            self.raw.push_str(kana);
            self.cursor = self.raw.chars().count();
            self.raw.push_str(&right);
            self.recompute(false);
            return;
        }
        let converted = self.convert(&self.raw, false);
        let mut raw = converted.text;
        if converted.pending == "n" {
            raw.push('ん');
        }
        raw.push_str(kana);
        self.raw = raw;
        self.cursor = self.raw.chars().count();
        self.recompute(false);
    }

    pub fn reset(&mut self) {
        self.raw.clear();
        self.typed_raw.clear();
        self.hiragana.clear();
        self.pending.clear();
        self.cursor = 0;
        self.auto_ascii_suppressed = false;
        self.ascii_mode_active = self.mode.is_alnum();
        self.clear_mixed_cache();
    }

    fn clear_mixed_cache(&mut self) {
        if let Some(mixed) = self.mixed.as_mut() {
            mixed.cache.get_mut().entries.clear();
        }
    }

    /// Run `f` on the cached `(cased_chars, spans)` of `(raw, fin)` for the active mixed model.
    fn with_cased_mixed<R>(
        &self,
        raw: &str,
        fin: bool,
        f: impl FnOnce(&[char], &[Span]) -> R,
    ) -> Option<R> {
        let mixed = self.mixed.as_ref()?;
        let romaji_gen = crate::romaji_table::generation();
        {
            let mut cache = mixed.cache.borrow_mut();
            if cache.romaji_gen != romaji_gen {
                cache.entries.clear();
                cache.romaji_gen = romaji_gen;
            }
            if let Some(pos) = cache
                .entries
                .iter()
                .position(|(k, cached_fin, _, _)| *cached_fin == fin && k == raw)
            {
                let (_, _, chars, spans) = &cache.entries[pos];
                return Some(f(chars, spans));
            }
        }
        let lexicon = self.lexicon.as_ref().filter(|_| !raw.is_empty());
        let (chars, spans) = mixed.model.cased_with(
            raw,
            Some(&mixed.before),
            fin,
            mixed.casing,
            lexicon.and_then(|l| l.get()),
        );
        let out = f(&chars, &spans);
        let mut cache = mixed.cache.borrow_mut();
        // kept only when no other table came in while it was read (another
        // thread's `romaji_table::configure`): it may have read that one
        if cache.romaji_gen == romaji_gen && crate::romaji_table::generation() == romaji_gen {
            if cache.entries.len() >= MIXED_CACHE_CAP {
                cache.entries.remove(0);
            }
            cache.entries.push((raw.to_string(), fin, chars, spans));
        }
        Some(out)
    }

    fn kana_mode_mixed(&self, raw: &str, flush_final_n: bool, cased: bool) -> Option<Converted> {
        let mixed = self.mixed.as_ref()?;
        let typed: Vec<char> = raw.chars().collect();
        self.with_cased_mixed(raw, flush_final_n, |chars, spans| {
            let mut shown = typed.clone();
            let mut kept: Vec<Span> = Vec::new();
            for s in spans {
                let english = s.lang == Lang::En
                    && typed[s.start..s.end].iter().any(|c| c.is_ascii_uppercase());
                if english && cased {
                    shown[s.start..s.end].copy_from_slice(&chars[s.start..s.end]);
                }
                let lang = if english { Lang::En } else { Lang::Ja };
                match kept.last_mut() {
                    Some(last)
                        if lang == Lang::Ja && last.lang == Lang::Ja && last.end == s.start =>
                    {
                        last.end = s.end;
                    }
                    _ => kept.push(Span {
                        lang,
                        start: s.start,
                        end: s.end,
                    }),
                }
            }
            let (text, pending) =
                crate::mixed::render_parts(&shown, &kept, flush_final_n, &mixed.symbols);
            Converted { text, pending }
        })
    }

    /// `raw` as an edit writes it back: as shown, but the letters of an
    /// English span as typed, not as cased. A capital a name, an acronym or
    /// an English sentence's start gave it reads as no romaji, so the span
    /// would stay English when its letters are deleted down to romaji
    /// (`konnichiwq`, shown as English, then the q deleted).
    fn frozen(&self, raw: &str, flush_final_n: bool) -> Converted {
        if self.mode != InputMode::Hiragana {
            return self
                .kana_mode_mixed(raw, flush_final_n, false)
                .unwrap_or_else(|| convert_raw(raw, flush_final_n));
        }
        let Some(mixed) = &self.mixed else {
            return convert_raw(raw, flush_final_n);
        };
        let chars: Vec<char> = raw.chars().collect();
        self.with_cased_mixed(raw, flush_final_n, |_, spans| {
            let (text, pending) =
                crate::mixed::render_parts(&chars, spans, flush_final_n, &mixed.symbols);
            Converted { text, pending }
        })
        .expect("mixed is Some")
    }

    /// `raw` as shown: romaji as kana, or with a mixed model its spans, ず
    /// and づ as the kana model reads them (`voicing`).
    fn convert(&self, raw: &str, flush_final_n: bool) -> Converted {
        let mut converted = self.convert_as_typed(raw, flush_final_n);
        converted.text = self.voiced(self.with_the_n_left_out(raw, converted.text));
        converted
    }

    /// `convert` with ず and づ as typed.
    fn convert_as_typed(&self, raw: &str, flush_final_n: bool) -> Converted {
        if self.mode != InputMode::Hiragana {
            return self
                .kana_mode_mixed(raw, flush_final_n, true)
                .unwrap_or_else(|| convert_raw(raw, flush_final_n));
        }
        let Some(mixed) = &self.mixed else {
            return convert_raw(raw, flush_final_n);
        };
        self.with_cased_mixed(raw, flush_final_n, |chars, spans| {
            let (text, pending) =
                crate::mixed::render_parts(chars, spans, flush_final_n, &mixed.symbols);
            Converted { text, pending }
        })
        .expect("mixed is Some")
    }
}

/// Whether `typed` (from an empty buffer's initial characters) starts with a
/// URL, file path, CLI flag, or uppercase ASCII pattern that should be kept in
/// raw ASCII mode rather than converted as romaji.
pub fn is_auto_ascii_prefix(typed: &str, is_mixed: bool) -> bool {
    let b = typed.as_bytes();
    if b.is_empty() {
        return false;
    }
    let lower = typed.to_ascii_lowercase();
    // URLs (`http://`, `https://`, `ftp://`, `file://`, `ssh://`, `git://`, `www.…`)
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower == "http:"
        || lower == "http:/"
        || lower == "https:"
        || lower == "https:/"
        || lower.starts_with("ftp://")
        || lower.starts_with("file://")
        || lower.starts_with("ssh://")
        || lower.starts_with("git://")
        || (lower.starts_with("www.") && b.len() >= 5 && b[4].is_ascii_alphanumeric())
    {
        return true;
    }
    // File paths (`./…`, `../…`, `~/…`, `/foo`, `C:\…`, `C:/…`, `\\host…`)
    if typed.starts_with("./") || typed.starts_with("../") || typed.starts_with("~/") {
        return true;
    }
    if b[0] == b'/'
        && b.len() >= 3
        && (b[1].is_ascii_alphanumeric() || matches!(b[1], b'_' | b'.' | b'-'))
        && b[2..].contains(&b'/')
    {
        return true;
    }
    if b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && matches!(b[2], b'\\' | b'/') {
        return true;
    }
    if typed.starts_with("\\\\")
        && b.len() >= 3
        && (b[2].is_ascii_alphanumeric() || matches!(b[2], b'_' | b'.' | b'-'))
    {
        return true;
    }
    // CLI flags (`--foo`)
    if typed.starts_with("--") && b.len() >= 3 && (b[2].is_ascii_alphanumeric() || b[2] == b'_') {
        return true;
    }
    // Leading uppercase / consecutive uppercase ASCII patterns
    if b[0].is_ascii_uppercase() {
        if !is_mixed {
            return true;
        }
        // With `MixedModel` active, plain `Tokyo` / `GitHub` / `PC` / `IMENo`
        // already stay Latin while allowing trailing Japanese particles
        // (`Tokyoに`, `PCが`, `annA` -> `あんA`); lock snake-case / env-var
        // assignments (`FOO_BAR`, `RUST_LOG=info`) so `=` / `_` tails never
        // turn into kana.
        let tail = b[1..]
            .iter()
            .take_while(|&&c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
            .count();
        if tail > 0 {
            let prefix = &b[..1 + tail];
            if prefix.contains(&b'_') || b.get(1 + tail) == Some(&b'=') {
                return true;
            }
        }
        if b.get(1) == Some(&b'=') {
            return true;
        }
    }
    false
}

fn table_reads_keys(typed: &str) -> bool {
    crate::romaji_table::active().is_some_and(|t| {
        t.kana_keys
            || typed.chars().any(|c| {
                (!c.is_ascii_alphanumeric() || t.case_sensitive() && c.is_ascii_uppercase())
                    && t.uses(c)
            })
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Converted {
    text: String,
    pending: String,
}

fn convert_raw(raw: &str, flush_final_n: bool) -> Converted {
    let chars: Vec<char> = raw.chars().collect();
    let mut out = Converted {
        text: String::new(),
        pending: String::new(),
    };
    for unit in romaji_units(&chars, flush_final_n) {
        match unit.kind {
            UnitKind::Kana(kana) => out.text.push_str(&kana),
            UnitKind::Char(c) => out.text.push(c),
            UnitKind::Pending => out.pending = chars[unit.start..unit.end].iter().collect(),
        }
    }
    out
}

/// `text` with every letter read as romaji, as `kana_reading` reads them
/// (a final `n` as ん, the rest kept: 東京yoro → 東京よろ); `None` when a
/// letter reads as no kana (`google` → ごおgぇ) or there is none.
pub(crate) fn romaji_to_kana(text: &str) -> Option<String> {
    if !text.chars().any(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    let converted = convert_raw(text, true);
    let kana = converted.text + &converted.pending;
    (!kana.chars().any(|c| c.is_ascii_alphabetic())).then_some(kana)
}

/// The kana romaji still being typed (`k`, `ky`, `n`) may become: the
/// first kana of each table entry it starts, ん for `n`, っ for a lone
/// consonant (doubled next).
pub(crate) fn pending_kana(pending: &str) -> Vec<char> {
    if let Some(table) = crate::romaji_table::active() {
        return table.pending_kana(pending);
    }
    let pending = pending.to_ascii_lowercase();
    let mut out: Vec<char> = ROMAJI_TABLE
        .iter()
        .filter(|(romaji, _)| romaji.starts_with(&pending))
        .filter_map(|(_, kana)| kana.chars().next())
        .collect();
    match pending.as_str() {
        "n" => out.push('ん'),
        p if p.len() == 1 && !"aiueo".contains(p) => out.push('っ'),
        _ => {}
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// One step of reading romaji: the chars `start..end` of the input and
/// what they become.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RomajiUnit {
    pub start: usize,
    pub end: usize,
    pub kind: UnitKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum UnitKind {
    /// A syllable (`ka` → か, `-` → ー, a doubled consonant's first letter
    /// → っ). Borrowed for the built-in table; owned for custom tables.
    Kana(Cow<'static, str>),
    /// A char kept as it is: a non-letter (digit, symbol) or a letter that
    /// starts no romaji (lowercased).
    Char(char),
    /// The end of the input, a romaji not yet complete (`k`, `ky`, `n`).
    Pending,
}

/// `chars` read as romaji, left to right (letters in either case). A final
/// `n` is ん when `flush_final_n`, else pending.
pub(crate) fn romaji_units(chars: &[char], flush_final_n: bool) -> Vec<RomajiUnit> {
    let romaji = Romaji::new(chars, flush_final_n);
    let mut units = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let unit = romaji.unit_at(i);
        i = unit.end;
        units.push(unit);
    }
    units
}

pub(crate) struct Romaji {
    chars: Vec<char>,
    flush: bool,
    table: Option<Arc<crate::romaji_table::RomajiTable>>,
}

impl Romaji {
    pub(crate) fn new(chars: &[char], flush: bool) -> Self {
        let table = crate::romaji_table::active();
        let chars = match &table {
            Some(table) => table.folded(chars),
            None => chars.iter().map(|c| c.to_ascii_lowercase()).collect(),
        };
        Self {
            chars,
            flush,
            table,
        }
    }

    pub(crate) fn unit_at(&self, i: usize) -> RomajiUnit {
        match &self.table {
            Some(table) => table.unit_at(&self.chars, i, self.flush),
            None => romaji_unit_at(&self.chars, i, self.flush),
        }
    }
}

type RomajiEntry = (&'static str, &'static str);

fn romaji_starting_with(c: char) -> &'static [RomajiEntry] {
    static BY_LETTER: std::sync::OnceLock<Vec<Vec<RomajiEntry>>> = std::sync::OnceLock::new();
    let by_letter = BY_LETTER.get_or_init(|| {
        ('a'..='z')
            .map(|c| {
                ROMAJI_TABLE
                    .iter()
                    .filter(|(romaji, _)| romaji.starts_with(c))
                    .copied()
                    .collect()
            })
            .collect()
    });
    (c as usize)
        .checked_sub('a' as usize)
        .and_then(|i| by_letter.get(i))
        .map_or(&[], Vec::as_slice)
}

fn romaji_unit_at(chars: &[char], i: usize, flush_final_n: bool) -> RomajiUnit {
    let unit = |len: usize, kind: UnitKind| RomajiUnit {
        start: i,
        end: i + len,
        kind,
    };
    let kana = |len: usize, kana: &'static str| unit(len, UnitKind::Kana(Cow::Borrowed(kana)));
    let c = chars[i];
    if c == '-' {
        return kana(1, "ー");
    }
    if !c.is_ascii_alphabetic() {
        return unit(1, UnitKind::Char(c));
    }
    let next = chars.get(i + 1).copied();
    if c == 'n' {
        match next {
            None if flush_final_n => return kana(1, "ん"),
            None => return unit(1, UnitKind::Pending),
            Some('n' | '\'') => return kana(2, "ん"),
            Some('a' | 'i' | 'u' | 'e' | 'o' | 'y') => {}
            Some(_) => return kana(1, "ん"),
        }
    }
    if next == Some(c) && !matches!(c, 'a' | 'i' | 'u' | 'e' | 'o' | 'n') {
        return kana(1, "っ");
    }
    let entries = romaji_starting_with(c);
    if let Some((romaji, k)) = entries
        .iter()
        .find(|(romaji, _)| matches_at(chars, i, romaji))
    {
        return kana(romaji.len(), k);
    }
    let rest = &chars[i..];
    let starts_one = |romaji: &str| {
        let mut letters = romaji.chars();
        rest.iter().all(|&r| letters.next() == Some(r))
    };
    if entries.iter().any(|(romaji, _)| starts_one(romaji)) {
        return unit(rest.len(), UnitKind::Pending);
    }
    unit(1, UnitKind::Char(c))
}

/// Whether the letter `c` typed after the pending romaji `pending` still
/// reads as romaji (a kana, or the start of one), no letter left as it is:
/// after `k` a vowel, `y` or `k`, not `d`.
pub fn continues_romaji(pending: &str, c: char) -> bool {
    let chars: Vec<char> = pending.chars().chain(std::iter::once(c)).collect();
    romaji_units(&chars, false)
        .iter()
        .all(|u| !matches!(u.kind, UnitKind::Char(_)))
}

fn matches_at(chars: &[char], start: usize, key: &str) -> bool {
    let mut typed = chars[start..].iter();
    key.chars().all(|c| typed.next() == Some(&c))
}

fn byte_pos_for_char(s: &str, char_pos: usize) -> usize {
    s.char_indices()
        .nth(char_pos)
        .map(|(b, _)| b)
        .unwrap_or(s.len())
}

fn flushed(pending: &str) -> String {
    match crate::romaji_table::active() {
        Some(table) => flushed_with(&table, pending),
        None => pending.to_string(),
    }
}

fn flushed_with(table: &crate::romaji_table::RomajiTable, pending: &str) -> String {
    let chars: Vec<char> = pending.chars().collect();
    table
        .units(&chars, true)
        .iter()
        .map(|u| match &u.kind {
            UnitKind::Kana(k) => k.to_string(),
            UnitKind::Char(c) => c.to_string(),
            UnitKind::Pending => chars[u.start..u.end].iter().collect(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pending_key_of_a_table_is_read_when_committed() {
        let table = crate::romaji_table::RomajiTable::parse(
            crate::romaji_table::PRESETS
                .iter()
                .find(|(n, _)| *n == "shingetsu")
                .unwrap()
                .1,
        )
        .unwrap();
        assert_eq!(flushed_with(&table, "a"), "は");
        assert_eq!(flushed("k"), "k");
    }

    fn type_all(s: &str) -> ComposingText {
        let mut c = ComposingText::new();
        for ch in s.chars() {
            c.input_char(ch);
        }
        c
    }

    fn commit_all(s: &str) -> String {
        type_all(s).commit()
    }

    #[test]
    fn basic_vowels() {
        assert_eq!(commit_all("aiueo"), "あいうえお");
    }

    #[test]
    fn konnichiha() {
        assert_eq!(commit_all("konnichiha"), "こんいちは");
    }

    #[test]
    fn sokuon() {
        assert_eq!(commit_all("kitte"), "きって");
    }

    #[test]
    fn n_flush_on_commit() {
        assert_eq!(commit_all("shin"), "しん");
    }

    #[test]
    fn double_n_commit_is_single_n() {
        assert_eq!(commit_all("nn"), "ん");
    }

    #[test]
    fn nn_visible_in_preedit() {
        let mut c = ComposingText::new();
        c.input_char('n');
        assert_eq!(c.preedit(), "n");
        c.input_char('n');
        assert_eq!(c.preedit(), "ん");
    }

    #[test]
    fn nn_then_vowel_is_hard_n_boundary() {
        assert_eq!(commit_all("nna"), "んあ");
        assert_eq!(commit_all("nni"), "んい");
        assert_eq!(commit_all("nne"), "んえ");
    }

    #[test]
    fn nn_then_yoon() {
        assert_eq!(commit_all("nnyo"), "んよ");
        assert_eq!(commit_all("nnya"), "んや");
    }

    #[test]
    fn nnn_is_one_kana_plus_pending() {
        // "nn" is a hard ん boundary; the trailing single n flushes on commit.
        assert_eq!(commit_all("nnn"), "んん");
    }

    #[test]
    fn nnnn_is_two_kana() {
        // Two complete `nn` pairs.
        assert_eq!(commit_all("nnnn"), "んん");
    }

    #[test]
    fn nn_then_consonant_does_not_double_flush() {
        assert_eq!(commit_all("nnka"), "んか");
        assert_eq!(commit_all("nnta"), "んた");
    }

    #[test]
    fn nn_choon_is_n_choon() {
        // `n-` → んー. `nn-` should also be んー (single ん, single ー).
        assert_eq!(commit_all("nn-"), "んー");
    }

    #[test]
    fn nnk_a_combined_sequence() {
        assert_eq!(commit_all("nnka"), "んか");
    }

    #[test]
    fn triple_n_keeps_legacy_konnichiha_shape() {
        assert_eq!(commit_all("konnnichiha"), "こんにちは");
    }

    #[test]
    fn shinbun() {
        assert_eq!(commit_all("shinbun"), "しんぶん");
    }

    #[test]
    fn preedit_includes_pending() {
        let mut c = ComposingText::new();
        c.input_char('k');
        assert_eq!(c.preedit(), "k");
        c.input_char('o');
        assert_eq!(c.preedit(), "こ");
    }

    #[test]
    fn choon_single_hyphen() {
        assert_eq!(commit_all("ra-men"), "らーめん");
    }

    #[test]
    fn choon_double_hyphen_is_two_marks_not_sokuon() {
        assert_eq!(commit_all("a--"), "あーー");
    }

    #[test]
    fn n_before_choon_flushes() {
        assert_eq!(commit_all("san-"), "さんー");
    }

    // ---- small-kana family ----

    #[test]
    fn l_prefix_small_vowels() {
        assert_eq!(commit_all("la"), "ぁ");
        assert_eq!(commit_all("li"), "ぃ");
        assert_eq!(commit_all("lu"), "ぅ");
        assert_eq!(commit_all("le"), "ぇ");
        assert_eq!(commit_all("lo"), "ぉ");
    }

    #[test]
    fn x_prefix_small_vowels_still_work() {
        assert_eq!(commit_all("xa"), "ぁ");
        assert_eq!(commit_all("xi"), "ぃ");
        assert_eq!(commit_all("xu"), "ぅ");
        assert_eq!(commit_all("xe"), "ぇ");
        assert_eq!(commit_all("xo"), "ぉ");
    }

    #[test]
    fn l_prefix_small_y_row() {
        assert_eq!(commit_all("lya"), "ゃ");
        assert_eq!(commit_all("lyu"), "ゅ");
        assert_eq!(commit_all("lyo"), "ょ");
    }

    #[test]
    fn small_tsu_spellings() {
        assert_eq!(commit_all("ltu"), "っ");
        assert_eq!(commit_all("xtu"), "っ");
        assert_eq!(commit_all("ltsu"), "っ");
        assert_eq!(commit_all("xtsu"), "っ");
    }

    #[test]
    fn small_wa() {
        assert_eq!(commit_all("lwa"), "ゎ");
        assert_eq!(commit_all("xwa"), "ゎ");
    }

    #[test]
    fn modern_wi_we() {
        assert_eq!(commit_all("wi"), "うぃ");
        assert_eq!(commit_all("we"), "うぇ");
    }

    #[test]
    fn ll_triggers_sokuon_then_small_vowel() {
        // Matches MS-IME: first `l` becomes っ, then `la` → ぁ.
        assert_eq!(commit_all("lla"), "っぁ");
        assert_eq!(commit_all("xxi"), "っぃ");
    }

    // ---- extended consonants ----

    #[test]
    fn th_row() {
        assert_eq!(commit_all("thi"), "てぃ");
        assert_eq!(commit_all("tha"), "てぁ");
        assert_eq!(commit_all("thu"), "てゅ");
    }

    #[test]
    fn dh_row() {
        assert_eq!(commit_all("dhi"), "でぃ");
        assert_eq!(commit_all("dha"), "でぁ");
    }

    #[test]
    fn v_row_full() {
        // All five vowels + yōon, hiragana form of the MS-IME ヴ mapping.
        assert_eq!(commit_all("va"), "ゔぁ");
        assert_eq!(commit_all("vi"), "ゔぃ");
        assert_eq!(commit_all("vu"), "ゔ");
        assert_eq!(commit_all("ve"), "ゔぇ");
        assert_eq!(commit_all("vo"), "ゔぉ");
        assert_eq!(commit_all("vya"), "ゔゃ");
        assert_eq!(commit_all("vyu"), "ゔゅ");
        assert_eq!(commit_all("vyo"), "ゔょ");
    }

    #[test]
    fn vy_alone_stays_pending_until_vowel() {
        // `vy` without a trailing vowel must not auto-collapse to ゔ — a
        // buffered `vy` waits for the next vowel to disambiguate ゃ/ゅ/ょ.
        // (Commit without a vowel simply drops the incomplete romaji.)
        let mut c = ComposingText::new();
        c.input_char('v');
        c.input_char('y');
        assert_eq!(c.preedit(), "vy");
        c.input_char('u');
        assert_eq!(c.commit(), "ゔゅ");
    }

    #[test]
    fn fa_fi_fe_fo() {
        assert_eq!(commit_all("fa"), "ふぁ");
        assert_eq!(commit_all("fi"), "ふぃ");
        assert_eq!(commit_all("fe"), "ふぇ");
        assert_eq!(commit_all("fo"), "ふぉ");
    }

    #[test]
    fn ja_family() {
        assert_eq!(commit_all("ja"), "じゃ");
        assert_eq!(commit_all("ji"), "じ");
        assert_eq!(commit_all("ju"), "じゅ");
        assert_eq!(commit_all("jo"), "じょ");
        assert_eq!(commit_all("jya"), "じゃ");
        assert_eq!(commit_all("jyu"), "じゅ");
    }

    // ---- regression cases ----

    #[test]
    fn tsu_still_works_with_four_letter_prefix_in_table() {
        // Adding `ltsu`/`xtsu` must not break plain `tsu`.
        assert_eq!(commit_all("tsu"), "つ");
        assert_eq!(commit_all("matsuri"), "まつり");
    }

    #[test]
    fn konpyu_ta_choon_chain() {
        assert_eq!(commit_all("konpyu-ta-"), "こんぴゅーたー");
    }

    // ---- commit must not drop un-converted romaji ----

    #[test]
    fn letters_read_as_romaji() {
        assert_eq!(romaji_to_kana("yoro").as_deref(), Some("よろ"));
        assert_eq!(romaji_to_kana("Yoron").as_deref(), Some("よろん"));
        assert_eq!(romaji_to_kana("東京yoro").as_deref(), Some("東京よろ"));
        assert_eq!(romaji_to_kana("google"), None);
        assert_eq!(romaji_to_kana("かさ"), None);
    }

    #[test]
    fn garbage_does_not_block_embedded_conversion() {
        // The reported bug: a dead leading prefix ("cw") used to swallow the
        // whole buffer, so the embedded わ never converted and Enter dropped
        // it all. Now stuck chars flush as latin and わ still converts; the
        // doubled consonant still sokuons normally (ww → っ).
        assert_eq!(commit_all("cwwasd"), "cっわsd");
        assert_eq!(commit_all("abc"), "あbc");
        assert_eq!(commit_all("asdf"), "あsdf");
    }

    #[test]
    fn sokuon_still_standard_after_flush() {
        assert_eq!(commit_all("wwa"), "っわ");
        assert_eq!(commit_all("watto"), "わっと");
        assert_eq!(commit_all("xqkitte"), "xqきって");
    }

    #[test]
    fn commit_keeps_partial_trailing_romaji() {
        assert_eq!(commit_all("kak"), "かk");
        assert_eq!(commit_all("ky"), "ky");
    }

    #[test]
    fn commit_tail_after_candidate() {
        // hiragana replaced by a candidate; tail keeps the raw romaji, and a
        // pending n becomes ん.
        let mut c = type_all("nekok");
        assert_eq!(c.commit_tail(), "k");
        let mut c = type_all("nekon");
        assert_eq!(c.commit_tail(), "ん");
        let mut c = type_all("neko");
        assert_eq!(c.commit_tail(), "");
    }

    #[test]
    fn commit_tail_uses_the_frozen_mixed_reading() {
        let model = Arc::new(crate::mixed::tests::model());
        for word in [
            "how", "made", "hello", "google", "github", "k", "go", "Tokyo",
        ] {
            let mut c = ComposingText::new();
            c.set_mixed(
                Some(model.clone()),
                &crate::config::default_symbol_map(),
                crate::mixed::Casing::default(),
            );
            for ch in word.chars() {
                c.input_char(ch);
            }
            c.commit_reading();
            let expected = if c.pending == "n" {
                "ん".to_string()
            } else {
                c.pending.clone()
            };
            assert_eq!(c.commit_tail(), expected, "{word}");
            assert!(c.is_empty());
        }
    }

    #[test]
    fn the_text_before_set_again_shows_the_typing_as_typed() {
        // the same text before, after a reading finished by commit_reading:
        // the preedit is what typing shows again, as when it changed
        let model = Arc::new(crate::mixed::tests::model());
        // (`how`: ほw while typed, how once finished, the input kept as typed)
        for word in ["how", "ok", "kyouha"] {
            let mut c = ComposingText::new();
            c.set_mixed(
                Some(model.clone()),
                &crate::config::default_symbol_map(),
                crate::mixed::Casing::default(),
            );
            c.set_before("");
            word.chars().for_each(|ch| c.input_char(ch));
            let typing = c.preedit();
            c.commit_reading();
            if word == "how" {
                assert_eq!(c.preedit(), "how");
            }
            c.set_before("");
            assert_eq!(c.preedit(), typing, "{word}");
        }
    }

    #[test]
    fn the_all_romaji_reading_shows_symbols_as_the_mixed_one_does() {
        let model = Arc::new(crate::mixed::tests::model());
        let mut c = ComposingText::new();
        c.set_mixed(
            Some(model),
            &crate::config::default_symbol_map(),
            crate::mixed::Casing::default(),
        );
        // a typed period is in the input as `.`
        for ch in "kyouha.ii,tenki".chars() {
            c.input_char(ch);
        }
        assert_eq!(c.kana_reading(), "きょうは。いい、てんき");
        assert_eq!(c.kana_reading(), c.full_reading());
        // the decimal point of a number stays
        let mut c = ComposingText::new();
        c.set_mixed(
            Some(Arc::new(crate::mixed::tests::model())),
            &crate::config::default_symbol_map(),
            crate::mixed::Casing::default(),
        );
        for ch in "3.5bai".chars() {
            c.input_char(ch);
        }
        assert_eq!(c.kana_reading(), "3.5ばい");
    }

    // ---- backspace / cursor act on shown characters ----

    fn backspace(c: &mut ComposingText, n: usize) {
        for _ in 0..n {
            c.delete_left();
        }
    }

    #[test]
    fn backspace_deletes_a_whole_kana() {
        let mut c = type_all("moji");
        backspace(&mut c, 1);
        assert_eq!(c.preedit(), "も");
        assert_eq!(c.hiragana(), "も");
        assert_eq!(c.commit(), "も");
    }

    #[test]
    fn backspace_deletes_one_small_kana_of_a_yoon() {
        let mut c = type_all("kya");
        backspace(&mut c, 1);
        assert_eq!(c.preedit(), "き");
    }

    #[test]
    fn backspace_deletes_pending_romaji_letter_by_letter() {
        let mut c = type_all("kaky");
        backspace(&mut c, 1);
        assert_eq!(c.preedit(), "かk");
        backspace(&mut c, 1);
        assert_eq!(c.preedit(), "か");
    }

    #[test]
    fn the_next_letter_continues_romaji_or_not() {
        // after k: a vowel, y, k (っ); not a consonant that leaves k as it is
        for c in ['a', 'i', 'u', 'e', 'o', 'y', 'k'] {
            assert!(continues_romaji("k", c), "k{c}");
        }
        // (kw is くぁ's)
        for c in ['d', 'f', 'g', 'j', 'l', 'p'] {
            assert!(!continues_romaji("k", c), "k{c}");
        }
        // after n: anything (n before a consonant is ん); after ts, u
        assert!(continues_romaji("n", 'k') && continues_romaji("n", 'a'));
        assert!(continues_romaji("ts", 'u') && !continues_romaji("ts", 'k'));
        // nothing pending: any letter that starts a kana
        assert!(continues_romaji("", 'k') && continues_romaji("", 'a'));

        let mut c = ComposingText::new();
        for ch in "kak".chars() {
            c.input_char(ch);
        }
        assert_eq!(c.romaji_context(), Some("k"));
    }

    #[test]
    fn pending_n_survives_backspace_elsewhere() {
        // `kan` + BS drops the pending n; `kann` + BS drops the whole ん.
        let mut c = type_all("kan");
        backspace(&mut c, 1);
        assert_eq!(c.preedit(), "か");
        let mut c = type_all("kanji");
        backspace(&mut c, 1);
        assert_eq!(c.preedit(), "かん");
        c.input_char('a');
        assert_eq!(c.commit(), "かんあ");
    }

    #[test]
    fn a_letter_taken_back_leaves_what_was_there_before_it() {
        for (typed, then, shown, read) in [
            ("dount", "ika", "どうn", "どうにか"),
            ("kant", "da", "かn", "かんだ"),
            ("kk", "you", "k", "きょう"),
            ("ittt", "e", "いっt", "いって"),
            ("honnk", "wo", "ほん", "ほんを"),
            ("kank", "", "かn", "かん"),
        ] {
            let mut c = type_all(typed);
            backspace(&mut c, 1);
            assert_eq!(c.preedit(), shown, "{typed}");
            for ch in then.chars() {
                c.input_char(ch);
            }
            assert_eq!(c.commit(), read, "{typed}");
        }
    }

    #[test]
    fn typing_after_backspace_continues_romaji() {
        let mut c = type_all("mojik");
        backspace(&mut c, 2);
        assert_eq!(c.preedit(), "も");
        for ch in "ji".chars() {
            c.input_char(ch);
        }
        assert_eq!(c.commit(), "もじ");
    }

    #[test]
    fn backspace_to_empty() {
        let mut c = type_all("moji");
        backspace(&mut c, 3);
        assert!(c.is_empty());
        assert_eq!(c.preedit(), "");
    }

    #[test]
    fn cursor_moves_over_kana() {
        let mut c = type_all("moji");
        c.move_cursor(-1);
        assert_eq!(c.preedit(), "もじ");
        backspace(&mut c, 1);
        assert_eq!(c.preedit(), "じ");
        for ch in "ka".chars() {
            c.input_char(ch);
        }
        assert_eq!(c.commit(), "かじ");
    }

    #[test]
    fn an_english_words_forms_are_its_cases_and_what_typing_it_showed() {
        let model = Arc::new(crate::mixed::tests::model());
        let forms = |typed: &str| {
            let mut c = ComposingText::new();
            c.set_mixed(
                Some(model.clone()),
                &crate::config::default_symbol_map(),
                crate::mixed::Casing::default(),
            );
            for ch in typed.chars() {
                c.input_char(ch);
            }
            c.english_word_forms()
        };
        let of = |word: &str, forms: &[&str]| {
            Some((
                word.to_string(),
                forms.iter().map(|f| f.to_string()).collect::<Vec<_>>(),
            ))
        };
        assert_eq!(forms("google"), of("google", &["GOOGLE", "Google"]));
        assert_eq!(
            forms("GitHub"),
            of("GitHub", &["GITHUB", "Github", "github"])
        );
        assert_eq!(forms("googlewo"), of("google", &["GOOGLE", "Google"]));
        assert_eq!(forms("made"), None);
        assert_eq!(forms("hello google"), None);
        assert_eq!(forms("example.com"), None);
        assert_eq!(forms("how"), of("how", &["HOW", "How", "ほw"]));
    }

    #[test]
    fn cursor_moves_inside_an_english_word_and_leaves_it_whole() {
        let mut c = ComposingText::new();
        c.set_mixed(
            Some(Arc::new(crate::mixed::tests::model())),
            &crate::config::default_symbol_map(),
            crate::mixed::Casing::default(),
        );
        for ch in "google".chars() {
            c.input_char(ch);
        }
        assert_eq!(c.preedit(), "google");
        c.move_cursor(-1);
        c.move_cursor(-1);
        assert_eq!(c.preedit(), "google");
        assert_eq!(c.caret(), 4);
        c.move_cursor_to_edge(true);
        assert_eq!(c.preedit(), "google");
        assert_eq!(c.hiragana(), "google");
        assert_eq!(c.commit(), "google");
    }

    #[test]
    fn cursor_move_keeps_pending_romaji_combinable() {
        let mut c = type_all("kan");
        c.move_cursor(0);
        c.input_char('a');
        assert_eq!(c.commit(), "かな");
    }

    // ---- extended foreign-sound romaji ----

    #[test]
    fn extended_yoon() {
        assert_eq!(commit_all("che"), "ちぇ");
        assert_eq!(commit_all("she"), "しぇ");
        assert_eq!(commit_all("tsa"), "つぁ");
        assert_eq!(commit_all("tsi"), "つぃ");
        assert_eq!(commit_all("tse"), "つぇ");
        assert_eq!(commit_all("tso"), "つぉ");
        assert_eq!(commit_all("fya"), "ふゃ");
        assert_eq!(commit_all("fyu"), "ふゅ");
        assert_eq!(commit_all("fyo"), "ふょ");
        // the y-row and w-row of MS-IME and Mozc
        assert_eq!(commit_all("tye"), "ちぇ");
        assert_eq!(commit_all("tyekku"), "ちぇっく");
        assert_eq!(commit_all("nye"), "にぇ");
        assert_eq!(commit_all("cya"), "ちゃ");
        assert_eq!(commit_all("zyo"), "じょ");
        assert_eq!(commit_all("dyu"), "ぢゅ");
        assert_eq!(commit_all("twu"), "とぅ");
        assert_eq!(commit_all("kwa"), "くぁ");
        assert_eq!(commit_all("who"), "うぉ");
    }

    #[test]
    fn z_and_a_vi_key_type_an_arrow() {
        assert_eq!(commit_all("zhzjzkzl"), "←↓↑→");
        assert_eq!(commit_all("yazirusizl"), "やじるし→");
        assert_eq!(commit_all("zzl"), "っ→");
        assert_eq!(commit_all("za"), "ざ");
    }

    #[test]
    fn extended_does_not_break_base_forms() {
        assert_eq!(commit_all("tsu"), "つ");
        assert_eq!(commit_all("chi"), "ち");
        assert_eq!(commit_all("shi"), "し");
        assert_eq!(commit_all("fu"), "ふ");
    }

    #[test]
    fn mode_switches_preserve_buffer_and_case_across_all_input_modes() {
        let mut c = ComposingText::new();
        c.set_auto_ascii(true);
        for ch in "kishak".chars() {
            c.input_char(ch);
        }
        assert_eq!(c.preedit(), "きしゃk");

        c.set_mode(InputMode::Katakana);
        assert_eq!(c.preedit(), "キシャk");
        c.set_mode(InputMode::HalfKatakana);
        assert_eq!(c.preedit(), "ｷｼｬk");
        c.set_mode(InputMode::FullAlnum);
        assert_eq!(c.preedit(), "ｋｉｓｈａｋ");
        c.set_mode(InputMode::HalfAlnum);
        assert_eq!(c.preedit(), "kishak");
        c.set_mode(InputMode::Katakana);
        assert_eq!(c.preedit(), "キシャk");
        c.input_char('u');
        assert_eq!(c.preedit(), "キシャク");
        c.set_mode(InputMode::Hiragana);
        assert_eq!(c.preedit(), "きしゃく");
        assert_eq!(c.commit(), "きしゃく");

        // Original uppercase spelling is preserved across kana <-> alnum switches
        let mut c = ComposingText::new();
        c.set_auto_ascii(true);
        for ch in "Tokyo".chars() {
            c.input_char(ch);
        }
        assert_eq!(c.preedit(), "Tokyo");
        c.set_mode(InputMode::Hiragana);
        assert_eq!(c.preedit(), "ときょ");
        c.set_mode(InputMode::Katakana);
        assert_eq!(c.preedit(), "トキョ");
        c.set_mode(InputMode::HalfKatakana);
        assert_eq!(c.preedit(), "ﾄｷｮ");
        c.set_mode(InputMode::FullAlnum);
        assert_eq!(c.preedit(), "Ｔｏｋｙｏ");
        c.set_mode(InputMode::HalfAlnum);
        assert_eq!(c.preedit(), "Tokyo");
    }

    #[test]
    fn a_word_the_caret_is_in_shows_as_the_whole_text_reads_it() {
        let model = Arc::new(crate::mixed::tests::model());
        let typed = |keys: &str| {
            let mut c = ComposingText::new();
            c.set_mixed(
                Some(model.clone()),
                &crate::config::default_symbol_map(),
                crate::mixed::Casing::default(),
            );
            keys.chars().for_each(|ch| c.input_char(ch));
            c
        };
        for keys in ["kyouhagoogledesu", "moderukwlshorid", "ikikhitshirab"] {
            let mut c = typed(keys);
            for _ in 0..keys.len() {
                c.move_cursor(-1);
                let shown = c.preedit();
                assert!(c.caret() <= shown.chars().count(), "{} {shown}", c.caret());
                c.move_cursor(1);
                c.move_cursor(-1);
                assert_eq!(c.preedit(), shown, "{keys}");
            }
        }
        let mut c = typed("kyouhagoogledesu");
        (0..5).for_each(|_| c.move_cursor(-1));
        assert_eq!((c.preedit().as_str(), c.caret()), ("きょうはgoogleです", 7));
    }

    #[test]
    fn the_caret_in_kana_modes_is_after_what_was_typed() {
        let mut c = ComposingText::new();
        c.set_mixed(
            Some(Arc::new(crate::mixed::tests::model())),
            &crate::config::default_symbol_map(),
            crate::mixed::Casing::default(),
        );
        c.set_mode(InputMode::HalfKatakana);
        for ch in "nan".chars() {
            c.input_char(ch);
        }
        c.move_cursor(-1);
        for ch in "ommomouch".chars() {
            c.input_char(ch);
            assert!(
                c.caret() < c.preedit().chars().count(),
                "{} in {}",
                c.caret(),
                c.preedit()
            );
        }
        assert_eq!((c.preedit().as_str(), c.caret()), ("ﾅｵｯﾓﾓｳchn", 8));
    }

    #[test]
    fn letters_going_ascii_around_the_caret_leave_it_where_it_was() {
        let mut c = ComposingText::new();
        c.set_auto_ascii(true);
        c.input_punctuation("ー", Some('-'));
        c.input_char('n');
        c.move_cursor(-1);
        assert_eq!((c.preedit().as_str(), c.caret()), ("ーn", 1));
        c.input_punctuation("ー", Some('-'));
        assert_eq!(c.caret(), 2, "{}", c.preedit());
        c.input_char('a');
        assert_eq!((c.preedit().as_str(), c.caret()), ("--an", 3));

        let mut c = ComposingText::new();
        c.set_auto_ascii(true);
        for ch in "Tokyo".chars() {
            c.input_char(ch);
        }
        assert_eq!(c.preedit(), "Tokyo");
        for _ in 0..4 {
            c.move_cursor(-1);
        }
        c.delete_left();
        assert_eq!(c.caret(), 0, "{}", c.preedit());
    }

    #[test]
    fn auto_ascii_detects_urls_paths_cli_flags_and_uppercase_patterns() {
        let type_seq = |s: &str, auto: bool| {
            let mut c = ComposingText::new();
            c.set_auto_ascii(auto);
            for ch in s.chars() {
                if ch.is_ascii_punctuation() && ch != '-' {
                    let kana = crate::config::typed_symbol(
                        ch,
                        false,
                        &crate::config::default_symbol_map(),
                    );
                    c.input_punctuation(&kana, Some(ch));
                } else {
                    c.input_char(ch);
                }
            }
            c.preedit()
        };

        for sample in [
            "http://localhost:8080/api",
            "https://example.com/sakura/neko?q=1",
            "www.example.org/path",
            "/usr/local/bin/setsuna",
            "./src/main.rs",
            "../Cargo.toml",
            "~/Documents/memo.txt",
            r"C:\Dev\setsuna-ime\Cargo.toml",
            "C:/Dev/setsuna-ime",
            r"\\fileserver\share\doc",
            "--manifest-path",
            "--features=cuda",
            "Tokyo",
            "HTTPSConnection",
            "RUST_LOG=debug",
        ] {
            assert_eq!(type_seq(sample, true), sample, "{sample}");
        }

        // Disabled flag leaves standard romaji conversion untouched
        assert_eq!(type_seq("--foo", false), "ーーふぉお");

        assert_eq!(type_seq("/neko", true), "・ねこ");
        assert_eq!(type_seq("/usr", true), "・うsr");
    }
}
