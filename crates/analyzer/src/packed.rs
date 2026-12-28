//! Packed dictionaries (`vibrato-packed-zstd`, `crates/vibrato-packed`): the
//! same lattice and costs as a vibrato one in a fraction of the memory, the
//! words sorted by surface (no posting lists) and each word's features
//! packed into a few ASCII chars that the manifest's codes read
//! (`setsuna_artifact::PackedCodes`): one for the part of speech, then the
//! reading, `=` (the surface in hiragana), `*` (none), `~` and the reading
//! as it is, or one char a kana.

use anyhow::{ensure, Result};
use setsuna_artifact::PackedCodes;

/// The code chars, in order: printable ASCII but `"` and `,` (which a
/// lexicon line quotes or splits on) and the markers `=`, `*`, `~`.
pub const CODE_CHARS: &str =
    "!#$%&'()+-./0123456789:;<>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}";

const CODE_INDEX: [u8; 128] = {
    let mut lut = [u8::MAX; 128];
    let bytes = CODE_CHARS.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        lut[bytes[i] as usize] = i as u8;
        i += 1;
    }
    lut
};

#[inline(always)]
fn code_index(c: char) -> Option<usize> {
    let b = c as u32;
    if b < 128 {
        let idx = CODE_INDEX[b as usize];
        if idx != u8::MAX {
            return Some(idx as usize);
        }
    }
    None
}

/// Katakana as hiragana, the rest as it is.
pub fn hiragana(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'ァ'..='ヶ' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
            _ => c,
        })
        .collect()
}

/// A packed dictionary's codes, to read a word's features.
#[derive(Debug, Clone)]
pub struct Codes {
    pos: Vec<(String, String)>,
    kana: Vec<char>,
}

impl Codes {
    pub fn new(codes: &PackedCodes) -> Result<Self> {
        let kana: Vec<char> = codes.kana.chars().collect();
        let n = CODE_CHARS.chars().count();
        ensure!(
            codes.pos.len() <= n && kana.len() <= n,
            "packed codes: {} parts of speech and {} kana, {n} codes at most",
            codes.pos.len(),
            kana.len()
        );
        Ok(Self {
            pos: codes
                .pos
                .iter()
                .map(|[a, b]| (a.clone(), b.clone()))
                .collect(),
            kana,
        })
    }

    /// The (pos1, pos2, reading) a word `surface` with packed `feature`
    /// has; an unknown code reads as no part of speech.
    pub fn read(&self, surface: &str, feature: &str) -> (String, String, Option<String>) {
        let mut chars = feature.chars();
        let (pos1, pos2) = chars
            .next()
            .and_then(code_index)
            .and_then(|i| self.pos.get(i))
            .cloned()
            .unwrap_or_else(|| (String::new(), "*".to_string()));
        (pos1, pos2, self.decode_reading(surface, chars.as_str()))
    }

    pub(crate) fn reading(&self, surface: &str, feature: &str) -> Option<String> {
        let mut chars = feature.chars();
        chars.next();
        self.decode_reading(surface, chars.as_str())
    }

    fn decode_reading(&self, surface: &str, rest: &str) -> Option<String> {
        match rest {
            "" | "*" => None,
            "=" => Some(hiragana(surface)),
            _ => match rest.strip_prefix('~') {
                Some(raw) => Some(raw.to_string()),
                None => rest
                    .chars()
                    .map(|c| code_index(c).and_then(|i| self.kana.get(i).copied()))
                    .collect(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_chars_leave_out_the_markers_and_csv_chars() {
        assert_eq!(CODE_CHARS.chars().count(), 89);
        assert!(!CODE_CHARS.contains(['"', ',', '=', '*', '~', ' ']));
        for b in 0u8..128 {
            let c = b as char;
            assert_eq!(code_index(c), CODE_CHARS.find(c), "char {c:?}");
        }
        assert_eq!(code_index('あ'), None);
        let codes = Codes::new(&PackedCodes {
            pos: vec![
                ["名詞".into(), "普通名詞".into()],
                ["助詞".into(), "係助詞".into()],
            ],
            kana: "きょう".into(),
        })
        .unwrap();
        let p = |s: &str| s.to_string();
        assert_eq!(
            codes.read("今日", "!!#$"),
            (p("名詞"), p("普通名詞"), Some(p("きょう")))
        );
        assert_eq!(
            codes.read("ハ", "#="),
            (p("助詞"), p("係助詞"), Some(p("は")))
        );
        assert_eq!(codes.read("x", "!*"), (p("名詞"), p("普通名詞"), None));
        assert_eq!(
            codes.read("・", "!~てん"),
            (p("名詞"), p("普通名詞"), Some(p("てん")))
        );
    }
}
