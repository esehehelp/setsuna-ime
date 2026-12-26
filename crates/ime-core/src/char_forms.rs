//! Character-form conversions of a composition (F6–F10 in every Japanese
//! IME) and the width / script annotations of candidates.
//!
//! F6 hiragana, F7 katakana, F8 half-width katakana, F9 full-width
//! alphanumeric, F10 half-width alphanumeric. The alphanumeric forms spell
//! the composition in the romaji that was typed; kana that no longer has
//! its romaji (after a cursor edit) is spelled back from the romaji table.

use crate::kana_candidates::to_katakana;

/// Persistent input / conversion mode of an IME session or engine bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputMode {
    #[default]
    Hiragana,
    Katakana,
    HalfKatakana,
    FullAlnum,
    HalfAlnum,
}

impl InputMode {
    pub fn is_alnum(self) -> bool {
        matches!(self, Self::FullAlnum | Self::HalfAlnum)
    }

    pub fn is_kana(self) -> bool {
        !self.is_alnum()
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Hiragana => "ひらがな",
            Self::Katakana => "全角カタカナ",
            Self::HalfKatakana => "半角カタカナ",
            Self::FullAlnum => "全角英数",
            Self::HalfAlnum => "半角英数",
        }
    }

    pub fn glyph(self) -> &'static str {
        match self {
            Self::Hiragana => "あ",
            Self::Katakana => "カ",
            Self::HalfKatakana => "ｶ",
            Self::FullAlnum => "Ａ",
            Self::HalfAlnum => "A",
        }
    }

    pub fn toggle_kana(self) -> Self {
        match self {
            Self::Hiragana => Self::Katakana,
            Self::Katakana => Self::Hiragana,
            _ => Self::Hiragana,
        }
    }

    pub fn cycle_kana(self) -> Self {
        match self {
            Self::Hiragana => Self::Katakana,
            Self::Katakana => Self::HalfKatakana,
            Self::HalfKatakana | Self::FullAlnum | Self::HalfAlnum => Self::Hiragana,
        }
    }

    pub fn toggle_alnum(self) -> Self {
        match self {
            Self::HalfAlnum => Self::Hiragana,
            _ => Self::HalfAlnum,
        }
    }
}

/// A form F6–F10 convert the composition to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    Hiragana,
    Katakana,
    HalfKatakana,
    FullAlnum,
    HalfAlnum,
    English,
}

impl Form {
    /// The form's name and its key, as the panel shows them.
    pub fn label(self) -> (&'static str, &'static str) {
        match self {
            Form::Hiragana => ("ひらがな", "F6"),
            Form::Katakana => ("全角カタカナ", "F7"),
            Form::HalfKatakana => ("半角カタカナ", "F8"),
            Form::FullAlnum => ("全角英数", "F9"),
            Form::HalfAlnum => ("半角英数", "F10"),
            Form::English => ("英訳", "F11"),
        }
    }

    /// Whether pressing the key again cycles the letter case (F9 / F10:
    /// `kana` → `KANA` → `Kana`).
    pub fn cycles_case(self) -> bool {
        matches!(self, Form::FullAlnum | Form::HalfAlnum)
    }
}

/// `reading` (hiragana, maybe with symbols) and `romaji` (what was typed
/// for it) in `form`. `case` is the F9 / F10 press count from 0: lower,
/// upper, capitalized.
pub fn convert(form: Form, reading: &str, romaji: &str, case: usize) -> String {
    match form {
        Form::Hiragana => reading.to_string(),
        Form::Katakana => to_katakana(reading),
        Form::HalfKatakana => to_half_katakana(&to_katakana(reading)),
        Form::FullAlnum => to_full_ascii(&with_case(romaji, case)),
        Form::HalfAlnum => with_case(romaji, case),
        Form::English => reading.to_string(),
    }
}

fn with_case(s: &str, case: usize) -> String {
    match case % 3 {
        0 => s.to_ascii_lowercase(),
        1 => s.to_ascii_uppercase(),
        _ => {
            let lower = s.to_ascii_lowercase();
            let mut chars = lower.chars();
            match chars.next() {
                Some(first) => first.to_ascii_uppercase().to_string() + chars.as_str(),
                None => String::new(),
            }
        }
    }
}

/// Printable ASCII as its full-width form, space as U+3000.
pub fn to_full_ascii(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            ' ' => '\u{3000}',
            '!'..='~' => char::from_u32(c as u32 - 0x21 + 0xff01).unwrap_or(c),
            _ => c,
        })
        .collect()
}

pub fn has_a_width_of_its_own(reading: &str, text: &str) -> bool {
    let latin = reading.chars().any(|c| c.is_ascii_alphabetic());
    text.chars().any(|c| match c {
        'ｦ'..='ﾟ' => true,
        'Ａ'..='Ｚ' | 'ａ'..='ｚ' => !latin,
        _ => false,
    })
}

/// Full-width ASCII and the kana punctuation as the ASCII typed for them.
pub(crate) fn to_half_ascii(c: char) -> Option<char> {
    Some(match c {
        '\u{ff01}'..='\u{ff5e}' => char::from_u32(c as u32 - 0xff01 + 0x21)?,
        '\u{3000}' => ' ',
        '、' => ',',
        '。' => '.',
        'ー' => '-',
        '「' => '[',
        '」' => ']',
        '・' => '/',
        '￥' => '\\',
        _ if c.is_ascii() => c,
        _ => return None,
    })
}

/// The romaji for `text` as the user would have typed it: ASCII stays, kana
/// is spelled back from the romaji table (longest kana match first), the
/// kana punctuation goes back to its key.
pub fn romaji_of(text: &str) -> String {
    spelled(text, Spelling::Written).unwrap_or_default()
}

pub fn keys(reading: &str) -> Result<String, char> {
    spelled(reading, Spelling::Typed)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Spelling {
    Written,
    Typed,
}

fn spelled(text: &str, how: Spelling) -> Result<String, char> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        // small っ: double the next consonant
        if let Some(c) = doubled(&chars[i..]) {
            out.push(c);
            i += 1;
            continue;
        }
        if let Some((r, n)) = spell(&chars[i..]) {
            let rest = &chars[i + n..];
            let after = doubled(rest).or_else(|| spell(rest)?.0.chars().next());
            out.push_str(match (how, chars[i]) {
                (Spelling::Typed, 'ん') if after.is_some_and(|c| !"aiueoyn".contains(c)) => "n",
                (Spelling::Typed, 'っ') => "xtu",
                _ => r,
            });
            i += n;
            continue;
        }
        let c = chars[i];
        match (how, to_half_ascii(c)) {
            (Spelling::Written, h) => out.push(h.unwrap_or(c)),
            (Spelling::Typed, Some(h)) if h.is_ascii_graphic() => out.push(h),
            (Spelling::Typed, _) => return Err(c),
        }
        i += 1;
    }
    Ok(out)
}

fn doubled(chars: &[char]) -> Option<char> {
    match chars {
        ['っ', rest @ ..] if !rest.starts_with(&['っ']) => spell(rest)?
            .0
            .chars()
            .next()
            .filter(|c| !"aiueon".contains(*c)),
        _ => None,
    }
}

/// The romaji of the longest kana prefix of `chars` (2 chars for yōon), and
/// how many chars it spelled.
fn spell(chars: &[char]) -> Option<(&'static str, usize)> {
    for n in [2, 1] {
        if chars.len() < n {
            continue;
        }
        let kana: String = chars[..n].iter().collect();
        if let Some((r, _)) = KANA_ROMAJI.iter().find(|(_, k)| *k == kana) {
            return Some((r, n));
        }
    }
    None
}

/// Kana → the romaji spelling F9 / F10 write (Hepburn-leaning, as Mozc and
/// MS-IME do: し `shi`, つ `tsu`, ん `nn`).
#[rustfmt::skip]
const KANA_ROMAJI: &[(&str, &str)] = &[
    ("kya", "きゃ"), ("kyu", "きゅ"), ("kyo", "きょ"),
    ("gya", "ぎゃ"), ("gyu", "ぎゅ"), ("gyo", "ぎょ"),
    ("sha", "しゃ"), ("shu", "しゅ"), ("sho", "しょ"), ("she", "しぇ"),
    ("ja", "じゃ"), ("ju", "じゅ"), ("jo", "じょ"), ("je", "じぇ"),
    ("cha", "ちゃ"), ("chu", "ちゅ"), ("cho", "ちょ"), ("che", "ちぇ"),
    ("nya", "にゃ"), ("nyu", "にゅ"), ("nyo", "にょ"),
    ("hya", "ひゃ"), ("hyu", "ひゅ"), ("hyo", "ひょ"),
    ("bya", "びゃ"), ("byu", "びゅ"), ("byo", "びょ"),
    ("pya", "ぴゃ"), ("pyu", "ぴゅ"), ("pyo", "ぴょ"),
    ("mya", "みゃ"), ("myu", "みゅ"), ("myo", "みょ"),
    ("rya", "りゃ"), ("ryu", "りゅ"), ("ryo", "りょ"),
    ("dya", "ぢゃ"), ("dyu", "ぢゅ"), ("dyo", "ぢょ"),
    ("qwa", "くぁ"), ("qwi", "くぃ"), ("qwu", "くぅ"), ("qwe", "くぇ"), ("qwo", "くぉ"),
    ("gwa", "ぐぁ"), ("gwi", "ぐぃ"), ("gwu", "ぐぅ"), ("gwe", "ぐぇ"), ("gwo", "ぐぉ"),
    ("twu", "とぅ"), ("dwu", "どぅ"), ("ye", "いぇ"),
    ("thi", "てぃ"), ("dhi", "でぃ"), ("fa", "ふぁ"), ("fi", "ふぃ"),
    ("fe", "ふぇ"), ("fo", "ふぉ"), ("wi", "うぃ"), ("we", "うぇ"),
    ("va", "ゔぁ"), ("vi", "ゔぃ"), ("ve", "ゔぇ"), ("vo", "ゔぉ"),
    ("a", "あ"), ("i", "い"), ("u", "う"), ("e", "え"), ("o", "お"),
    ("ka", "か"), ("ki", "き"), ("ku", "く"), ("ke", "け"), ("ko", "こ"),
    ("ga", "が"), ("gi", "ぎ"), ("gu", "ぐ"), ("ge", "げ"), ("go", "ご"),
    ("sa", "さ"), ("shi", "し"), ("su", "す"), ("se", "せ"), ("so", "そ"),
    ("za", "ざ"), ("ji", "じ"), ("zu", "ず"), ("ze", "ぜ"), ("zo", "ぞ"),
    ("ta", "た"), ("chi", "ち"), ("tsu", "つ"), ("te", "て"), ("to", "と"),
    ("da", "だ"), ("di", "ぢ"), ("du", "づ"), ("de", "で"), ("do", "ど"),
    ("na", "な"), ("ni", "に"), ("nu", "ぬ"), ("ne", "ね"), ("no", "の"),
    ("ha", "は"), ("hi", "ひ"), ("fu", "ふ"), ("he", "へ"), ("ho", "ほ"),
    ("ba", "ば"), ("bi", "び"), ("bu", "ぶ"), ("be", "べ"), ("bo", "ぼ"),
    ("pa", "ぱ"), ("pi", "ぴ"), ("pu", "ぷ"), ("pe", "ぺ"), ("po", "ぽ"),
    ("ma", "ま"), ("mi", "み"), ("mu", "む"), ("me", "め"), ("mo", "も"),
    ("ya", "や"), ("yu", "ゆ"), ("yo", "よ"),
    ("ra", "ら"), ("ri", "り"), ("ru", "る"), ("re", "れ"), ("ro", "ろ"),
    ("wa", "わ"), ("wo", "を"), ("nn", "ん"), ("vu", "ゔ"),
    ("xa", "ぁ"), ("xi", "ぃ"), ("xu", "ぅ"), ("xe", "ぇ"), ("xo", "ぉ"),
    ("xya", "ゃ"), ("xyu", "ゅ"), ("xyo", "ょ"), ("xtsu", "っ"), ("xwa", "ゎ"),
];

/// Full-width katakana (and the kana punctuation) as half-width.
pub fn to_half_katakana(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match half_kana(c) {
            Some(h) => out.push_str(h),
            None => out.push(c),
        }
    }
    out
}

fn half_kana(c: char) -> Option<&'static str> {
    const PLAIN: &str =
        "ｧｱｨｲｩｳｪｴｫｵｶｶｷｷｸｸｹｹｺｺｻｻｼｼｽｽｾｾｿｿﾀﾀﾁﾁｯﾂﾂﾃﾃﾄﾄﾅﾆﾇﾈﾉﾊﾊﾊﾋﾋﾋﾌﾌﾌﾍﾍﾍﾎﾎﾎﾏﾐﾑﾒﾓｬﾔｭﾕｮﾖﾗﾘﾙﾚﾛﾜﾜｲｴｦﾝｳ";
    match c {
        'ー' => return Some("ｰ"),
        '・' => return Some("･"),
        '、' => return Some("､"),
        '。' => return Some("｡"),
        '「' => return Some("｢"),
        '」' => return Some("｣"),
        _ => {}
    }
    // U+30A1 ァ ..= U+30F4 ヴ: the half-width base in PLAIN, then its mark
    let i = (c as u32).checked_sub(0x30a1)? as usize;
    if i > 0x30f4 - 0x30a1 {
        return None;
    }
    let base = PLAIN.chars().nth(i)?;
    let mark = voicing(c);
    let s: &'static str = HALF_KANA
        .iter()
        .find(|(b, m, _)| *b == base && *m == mark)
        .map(|(_, _, s)| *s)?;
    Some(s)
}

/// 0 plain, 1 dakuten, 2 handakuten.
fn voicing(c: char) -> u8 {
    match c {
        'ガ' | 'ギ' | 'グ' | 'ゲ' | 'ゴ' | 'ザ' | 'ジ' | 'ズ' | 'ゼ' | 'ゾ' | 'ダ' | 'ヂ'
        | 'ヅ' | 'デ' | 'ド' | 'バ' | 'ビ' | 'ブ' | 'ベ' | 'ボ' | 'ヴ' => 1,
        'パ' | 'ピ' | 'プ' | 'ペ' | 'ポ' => 2,
        _ => 0,
    }
}

/// (half-width base, voicing, output). Built for every base char so the
/// lookup above returns a `'static` str.
#[rustfmt::skip]
const HALF_KANA: &[(char, u8, &str)] = &[
    ('ｧ', 0, "ｧ"), ('ｱ', 0, "ｱ"), ('ｨ', 0, "ｨ"), ('ｲ', 0, "ｲ"), ('ｩ', 0, "ｩ"),
    ('ｳ', 0, "ｳ"), ('ｳ', 1, "ｳﾞ"), ('ｪ', 0, "ｪ"), ('ｴ', 0, "ｴ"), ('ｫ', 0, "ｫ"),
    ('ｵ', 0, "ｵ"), ('ｶ', 0, "ｶ"), ('ｶ', 1, "ｶﾞ"), ('ｷ', 0, "ｷ"), ('ｷ', 1, "ｷﾞ"),
    ('ｸ', 0, "ｸ"), ('ｸ', 1, "ｸﾞ"), ('ｹ', 0, "ｹ"), ('ｹ', 1, "ｹﾞ"), ('ｺ', 0, "ｺ"),
    ('ｺ', 1, "ｺﾞ"), ('ｻ', 0, "ｻ"), ('ｻ', 1, "ｻﾞ"), ('ｼ', 0, "ｼ"), ('ｼ', 1, "ｼﾞ"),
    ('ｽ', 0, "ｽ"), ('ｽ', 1, "ｽﾞ"), ('ｾ', 0, "ｾ"), ('ｾ', 1, "ｾﾞ"), ('ｿ', 0, "ｿ"),
    ('ｿ', 1, "ｿﾞ"), ('ﾀ', 0, "ﾀ"), ('ﾀ', 1, "ﾀﾞ"), ('ﾁ', 0, "ﾁ"), ('ﾁ', 1, "ﾁﾞ"),
    ('ｯ', 0, "ｯ"), ('ﾂ', 0, "ﾂ"), ('ﾂ', 1, "ﾂﾞ"), ('ﾃ', 0, "ﾃ"), ('ﾃ', 1, "ﾃﾞ"),
    ('ﾄ', 0, "ﾄ"), ('ﾄ', 1, "ﾄﾞ"), ('ﾅ', 0, "ﾅ"), ('ﾆ', 0, "ﾆ"), ('ﾇ', 0, "ﾇ"),
    ('ﾈ', 0, "ﾈ"), ('ﾉ', 0, "ﾉ"), ('ﾊ', 0, "ﾊ"), ('ﾊ', 1, "ﾊﾞ"), ('ﾊ', 2, "ﾊﾟ"),
    ('ﾋ', 0, "ﾋ"), ('ﾋ', 1, "ﾋﾞ"), ('ﾋ', 2, "ﾋﾟ"), ('ﾌ', 0, "ﾌ"), ('ﾌ', 1, "ﾌﾞ"),
    ('ﾌ', 2, "ﾌﾟ"), ('ﾍ', 0, "ﾍ"), ('ﾍ', 1, "ﾍﾞ"), ('ﾍ', 2, "ﾍﾟ"), ('ﾎ', 0, "ﾎ"),
    ('ﾎ', 1, "ﾎﾞ"), ('ﾎ', 2, "ﾎﾟ"), ('ﾏ', 0, "ﾏ"), ('ﾐ', 0, "ﾐ"), ('ﾑ', 0, "ﾑ"),
    ('ﾒ', 0, "ﾒ"), ('ﾓ', 0, "ﾓ"), ('ｬ', 0, "ｬ"), ('ﾔ', 0, "ﾔ"), ('ｭ', 0, "ｭ"),
    ('ﾕ', 0, "ﾕ"), ('ｮ', 0, "ｮ"), ('ﾖ', 0, "ﾖ"), ('ﾗ', 0, "ﾗ"), ('ﾘ', 0, "ﾘ"),
    ('ﾙ', 0, "ﾙ"), ('ﾚ', 0, "ﾚ"), ('ﾛ', 0, "ﾛ"), ('ﾜ', 0, "ﾜ"), ('ｲ', 0, "ｲ"),
    ('ｴ', 0, "ｴ"), ('ｦ', 0, "ｦ"), ('ﾝ', 0, "ﾝ"),
];

fn sign_name(sign: char) -> Option<&'static str> {
    Some(match sign {
        '-' => "[半] ハイフン",
        '\u{2010}' => "ハイフン",
        '\u{2013}' => "enダッシュ",
        '\u{2014}' => "emダッシュ",
        '\u{2015}' => "ダッシュ",
        '\u{2500}' => "罫線",
        '\u{2502}' => "罫線",
        '\u{2212}' | '\u{ff0d}' => "[全] マイナス",
        'ー' => "長音",
        '~' => "[半] チルダ",
        '\u{301c}' => "波ダッシュ",
        '\u{ff5e}' => "[全] チルダ",
        '・' => "中点",
        '\u{ff65}' => "[半] 中点",
        '…' => "三点リーダー",
        '‥' => "二点リーダー",
        '×' => "かける",
        '〇' => "漢数字ゼロ",
        '◯' => "大きい丸",
        '\u{212b}' | 'Å' => "オングストローム",
        '\u{2160}'..='\u{217f}' => "ローマ数字",
        '\u{0391}'..='\u{03c9}' => "ギリシャ文字",
        '\u{0410}'..='\u{044f}' => "キリル文字",
        _ => return None,
    })
}

/// What the candidate window notes beside a candidate whose script or width
/// is not obvious at a glance (as Mozc does): `[全] カタカナ`, `[半] 英数`.
/// `None` for kanji and mixed text.
pub fn annotation(candidate: &str) -> Option<&'static str> {
    let all = |f: fn(char) -> bool| !candidate.is_empty() && candidate.chars().all(f);
    let is_full_kata = |c: char| matches!(c, '\u{30a1}'..='\u{30fa}' | 'ー' | '・');
    let is_half_kata = |c: char| matches!(c, '\u{ff66}'..='\u{ff9f}');
    let is_hira = |c: char| matches!(c, '\u{3041}'..='\u{3096}' | 'ー');
    let is_full_alnum = |c: char| matches!(c, '\u{ff10}'..='\u{ff19}' | '\u{ff21}'..='\u{ff3a}' | '\u{ff41}'..='\u{ff5a}');
    let is_half_alnum = |c: char| c.is_ascii_alphanumeric();
    let is_full = |c: char| matches!(c, '\u{ff01}'..='\u{ff5e}' | '\u{ffe0}'..='\u{ffe6}');
    let is_half = |c: char| c.is_ascii_graphic();
    let is_long = candidate.chars().nth(2).is_some();
    let mut chars = candidate.chars();
    let sign = chars.next().filter(|_| chars.next().is_none());
    let spaced = candidate.ends_with([' ', '\u{3000}']);
    if let Some(name) = sign.and_then(sign_name) {
        Some(name)
    } else if spaced && !candidate.trim().is_empty() {
        Some("末尾に空白")
    } else if all(is_full_kata) {
        Some("[全] カタカナ")
    } else if all(is_half_kata) {
        Some("[半] カタカナ")
    } else if all(is_hira) {
        Some("ひらがな")
    } else if all(is_full_alnum) {
        Some("[全] 英数")
    } else if all(is_half_alnum) {
        Some("[半] 英数")
    } else if all(is_full) {
        Some("[全]")
    } else if all(is_half) && (!is_long || candidate.contains(is_half_alnum)) {
        Some("[半]")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kana_forms() {
        assert_eq!(convert(Form::Hiragana, "がっこう", "gakkou", 0), "がっこう");
        assert_eq!(convert(Form::Katakana, "がっこう", "gakkou", 0), "ガッコウ");
        assert_eq!(convert(Form::HalfKatakana, "がっこう", "gakkou", 0), "ｶﾞｯｺｳ");
        assert_eq!(convert(Form::HalfKatakana, "ぱーてぃ。", "", 0), "ﾊﾟｰﾃｨ｡");
        assert_eq!(convert(Form::HalfKatakana, "ゔぁ", "", 0), "ｳﾞｧ");
    }

    #[test]
    fn alnum_forms_cycle_the_case() {
        assert_eq!(convert(Form::HalfAlnum, "", "tokyo", 0), "tokyo");
        assert_eq!(convert(Form::HalfAlnum, "", "tokyo", 1), "TOKYO");
        assert_eq!(convert(Form::HalfAlnum, "", "tokyo", 2), "Tokyo");
        assert_eq!(convert(Form::HalfAlnum, "", "tokyo", 3), "tokyo");
        assert_eq!(convert(Form::FullAlnum, "", "tokyo", 0), "ｔｏｋｙｏ");
        assert_eq!(convert(Form::FullAlnum, "", "a1-", 1), "Ａ１－");
    }

    #[test]
    fn romaji_is_spelled_back_from_kana() {
        assert_eq!(romaji_of("がっこう"), "gakkou");
        assert_eq!(romaji_of("しゃしん"), "shashinn");
        assert_eq!(romaji_of("abc"), "abc");
        assert_eq!(romaji_of("らーめん、"), "ra-menn,");
        assert_eq!(romaji_of("ちょっと"), "chotto");
    }

    #[test]
    fn keys_are_as_a_person_types_them() {
        assert_eq!(
            keys("きょうはいちにちあめだったね。").unwrap(),
            "kyouhaichinichiamedattane."
        );
        assert_eq!(keys("しんかんせん").unwrap(), "shinkansenn");
        assert_eq!(keys("こんや").unwrap(), "konnya");
        assert_eq!(keys("ほんの").unwrap(), "honnno");
        assert_eq!(keys("いっちょう").unwrap(), "icchou");
        assert_eq!(keys("ふぁいる").unwrap(), "fairu");
        assert_eq!(keys("ぱーてぃー").unwrap(), "pa-thi-");
        assert_eq!(keys("2026ねん11がつ").unwrap(), "2026nenn11gatsu");
        assert_eq!(keys("あっ！").unwrap(), "axtu!");
        assert_eq!(keys("「はい」、どうぞ").unwrap(), "[hai],douzo");
        assert_eq!(keys("くぉーたー").unwrap(), "qwo-ta-");
        assert_eq!(keys("カタカナ"), Err('カ'));
        assert_eq!(keys("かな 漢字"), Err(' '));
        assert_eq!(romaji_of("しんかんせん"), "shinnkannsenn");
        assert_eq!(romaji_of("あっ！"), "axtsu!");
        assert_eq!(romaji_of("カタカナ"), "カタカナ");
    }

    fn typed(keys: &str) -> String {
        let mut c = crate::composing_text::ComposingText::new();
        for k in keys.chars() {
            c.input_char(k);
        }
        c.commit()
    }

    #[test]
    fn spelled_kana_types_back_as_the_kana() {
        let mut readings = Vec::new();
        for (_, k) in KANA_ROMAJI {
            for around in [
                "{}",
                "ん{}",
                "っ{}",
                "んっ{}",
                "っん{}",
                "んん{}",
                "っっ{}",
                "{}ん",
                "{}っ",
                "{}ー",
                "{}ん{}",
                "{}っ{}",
                "{}んっ{}",
                "{}{}",
            ] {
                readings.push(around.replace("{}", k));
            }
        }
        let mut wrong = Vec::new();
        for r in &readings {
            let k = keys(r).unwrap();
            for spelling in [romaji_of(r), k] {
                let got = typed(&spelling);
                if got != *r {
                    wrong.push(format!("{r} as {spelling} types {got}"));
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{} of {}: {:?}",
            wrong.len(),
            readings.len(),
            &wrong[..wrong.len().min(40)]
        );
    }

    #[test]
    fn annotations() {
        assert_eq!(annotation("カタカナ"), Some("[全] カタカナ"));
        assert_eq!(annotation("ｶﾀｶﾅ"), Some("[半] カタカナ"));
        assert_eq!(annotation("ひらがな"), Some("ひらがな"));
        assert_eq!(annotation("ＡＢＣ１"), Some("[全] 英数"));
        assert_eq!(annotation("abc1"), Some("[半] 英数"));
        assert_eq!(annotation("漢字"), None);
        assert_eq!(annotation("漢かな"), None);
        assert_eq!(annotation("％"), Some("[全]"));
        assert_eq!(annotation("%"), Some("[半]"));
        assert_eq!(annotation("20%"), Some("[半]"));
        assert_eq!(annotation("20％"), None);
        assert_eq!(annotation("(^_^)"), None);
        assert_eq!(annotation("Α"), Some("ギリシャ文字"));
        assert_eq!(annotation("A"), Some("[半] 英数"));
        assert_eq!(annotation("ー"), Some("長音"));
        let dashes = ["-", "‐", "–", "—", "―", "─", "－"];
        let names: std::collections::HashSet<_> = dashes.iter().map(|d| annotation(d)).collect();
        assert_eq!(names.len(), dashes.len());
        assert_eq!(annotation(""), None);
        assert_eq!(annotation("issue "), Some("末尾に空白"));
        assert_eq!(annotation("これ消してok "), Some("末尾に空白"));
        assert_eq!(annotation("A　"), Some("末尾に空白"));
        assert_ne!(annotation(" "), Some("末尾に空白"));
    }
}
