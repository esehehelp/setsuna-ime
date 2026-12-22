//! Dictionary-free alignment of a converted surface to its reading, shared
//! by the learning (word choices) and the segmentation of a conversion.
//!
//! A kana (either script) must match its reading char, a symbol matches any
//! reading symbol, and a run of other characters (kanji, digits, latin)
//! takes 1 to 4 reading chars per character. A letter or digit the reading
//! has as typed is that char of it, where the surface fits so (`literals`):
//! the ID of 農園ID is the ID of のうえんID, not part of a run that reads
//! のうえんID as a whole.

/// Reading chars a run of `n` free characters may take at most.
const MAX_READING_PER_CHAR: usize = 4;

/// ヶ and ヵ (and their hiragana) are not: in 2ヶ月 and 鎌ヶ谷 they are
/// read か / が / こ, as a kanji is.
pub(crate) fn is_kana(c: char) -> bool {
    matches!(c, '\u{3041}'..='\u{3094}' | '\u{30A1}'..='\u{30F4}' | '\u{30F7}'..='\u{30FA}' | 'ー')
}

pub(crate) fn is_kanji(c: char) -> bool {
    matches!(c, '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}' | '々' | '〆' | 'ヵ' | 'ヶ')
}

const VOICED: [(char, char); 26] = [
    ('が', 'か'),
    ('ぎ', 'き'),
    ('ぐ', 'く'),
    ('げ', 'け'),
    ('ご', 'こ'),
    ('ざ', 'さ'),
    ('じ', 'し'),
    ('ず', 'す'),
    ('ぜ', 'せ'),
    ('ぞ', 'そ'),
    ('だ', 'た'),
    ('ぢ', 'ち'),
    ('づ', 'つ'),
    ('で', 'て'),
    ('ど', 'と'),
    ('ば', 'は'),
    ('び', 'ひ'),
    ('ぶ', 'ふ'),
    ('べ', 'へ'),
    ('ぼ', 'ほ'),
    ('ぱ', 'は'),
    ('ぴ', 'ひ'),
    ('ぷ', 'ふ'),
    ('ぺ', 'へ'),
    ('ぽ', 'ほ'),
    ('ゔ', 'う'),
];

pub(crate) fn unvoiced(c: char) -> char {
    VOICED.iter().find(|(v, _)| *v == c).map_or(c, |&(_, u)| u)
}

pub(crate) fn voicings(c: char) -> Vec<char> {
    VOICED
        .iter()
        .filter(|(_, u)| *u == c)
        .map(|&(v, _)| v)
        .collect()
}

pub(crate) fn to_hira(c: char) -> char {
    match c {
        '\u{30A1}'..='\u{30F6}' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
        _ => c,
    }
}

/// Kanji, digits, latin: characters whose reading is not written out.
pub(crate) fn is_free(c: char) -> bool {
    !is_kana(c) && c.is_alphanumeric()
}

pub(crate) fn anchor_matches(s: char, r: char) -> bool {
    if is_kana(s) {
        // ケ is が in place names (栗ケ沢)
        is_kana(r) && (to_hira(s) == to_hira(r) || (s == 'ケ' && r == 'が'))
    } else {
        // A symbol matches any reading symbol: its width or style (、 / ，)
        // may differ after post-processing.
        !is_kana(r) && !r.is_alphanumeric()
    }
}

/// The table of a surface and a reading at most this big (chars of one
/// plus one, times of the other plus one): longer ones are not aligned.
const MAX_CELLS: usize = 1 << 22;

/// For each surface char, whether it is a letter or digit typed in the
/// reading (`to_half` of it the same char there): each one matched to the
/// next such char of the reading, in order; `None` when none is.
fn literals(s: &[char], r: &[char]) -> Option<Vec<bool>> {
    let mut out = vec![false; s.len()];
    let mut j = 0;
    for (i, &c) in s.iter().enumerate() {
        let c = crate::postprocess::to_half(c);
        if !c.is_ascii_alphanumeric() {
            continue;
        }
        if let Some(k) = (j..r.len()).find(|&k| r[k] == c) {
            out[i] = true;
            j = k + 1;
        }
    }
    out.contains(&true).then_some(out)
}

/// The reading range of every surface char (a free run's chars share the
/// run's range), or `None` when the surface does not fit the reading.
/// Whether `text` spells `reading` out: no kana out of place, no reading
/// char left with nothing emitted for it (ゼロプラモデル does not, for
/// ぜろせんぷらもでる).
pub(crate) fn spells_out(text: &str, reading: &[char]) -> bool {
    align(&text.chars().collect::<Vec<_>>(), reading).is_some()
}

pub(crate) fn align(s: &[char], r: &[char]) -> Option<Vec<(usize, usize)>> {
    if let Some(lit) = literals(s, r) {
        if let Some(out) = align_with(s, r, &lit) {
            return Some(out);
        }
    }
    align_with(s, r, &vec![false; s.len()])
}

/// For each surface char, the reading char it is where it is a letter or
/// digit typed in the reading (`literals`) and the surface aligns so; `None`
/// when it does not.
pub(crate) fn typed_chars(s: &[char], r: &[char]) -> Option<Vec<Option<usize>>> {
    let lit = literals(s, r)?;
    let ranges = align_with(s, r, &lit)?;
    Some(
        lit.iter()
            .zip(&ranges)
            .map(|(&l, &(a, _))| l.then_some(a))
            .collect(),
    )
}

/// `align`, the chars `lit` says as their reading chars.
fn align_with(s: &[char], r: &[char], lit: &[bool]) -> Option<Vec<(usize, usize)>> {
    let width = r.len() + 1;
    let cells = (s.len() + 1).checked_mul(width)?;
    if cells > MAX_CELLS {
        return None;
    }
    let free: Vec<bool> = s
        .iter()
        .zip(lit)
        .map(|(&c, &lit)| !lit && is_free(c))
        .collect();
    let matches = |i: usize, j: usize| {
        if lit[i] {
            crate::postprocess::to_half(s[i]) == r[j]
        } else {
            anchor_matches(s[i], r[j])
        }
    };
    let mut tried = vec![false; cells];
    let mut runs: Vec<FreeRun> = Vec::new();
    let (mut i, mut j) = (0, 0);
    loop {
        while i < s.len() && !free[i] && j < r.len() && matches(i, j) {
            i += 1;
            j += 1;
        }
        if i == s.len() && j == r.len() {
            break;
        }
        if i < s.len() && free[i] {
            let end = (i..s.len()).find(|&k| !free[k]).unwrap_or(s.len());
            runs.push(FreeRun {
                start: i,
                end,
                from: j,
                to: j,
            });
        }
        (i, j) = loop {
            let run = runs.last_mut()?;
            let max = r
                .len()
                .min(run.from + MAX_READING_PER_CHAR * (run.end - run.start));
            if run.to >= max {
                runs.pop();
                continue;
            }
            run.to += 1;
            let seen = &mut tried[run.end * width + run.to];
            if !std::mem::replace(seen, true) {
                break (run.end, run.to);
            }
        };
    }
    let mut out = Vec::with_capacity(s.len());
    let mut j = 0;
    for run in &runs {
        while out.len() < run.start {
            out.push((j, j + 1));
            j += 1;
        }
        out.resize(run.end, (run.from, run.to));
        j = run.to;
    }
    while out.len() < s.len() {
        out.push((j, j + 1));
        j += 1;
    }
    Some(out)
}

struct FreeRun {
    start: usize,
    end: usize,
    from: usize,
    to: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spells(text: &str, reading: &str) -> bool {
        spells_out(text, &reading.chars().collect::<Vec<_>>())
    }

    #[test]
    fn a_lost_char_or_a_kana_out_of_place_does_not_spell_the_reading() {
        assert!(spells("ゼロ戦プラモデル", "ぜろせんぷらもでる"));
        assert!(!spells("ゼロプラモデル", "ぜろせんぷらもでる"));
        assert!(!spells("和えたたあん", "あえたたくあん"));
        // ヶ is read as a kanji is, ケ may be が
        assert!(spells("2ヶ月", "2かげつ"));
        assert!(spells("鎌ヶ谷", "かまがや"));
        assert!(spells("栗ケ沢", "くりがさわ"));
    }

    #[test]
    fn letters_and_digits_typed_are_their_own_reading_chars() {
        let r: Vec<char> = "{のうえんID}に".chars().collect();
        let s: Vec<char> = "{農園ID}に".chars().collect();
        // 農園 reads のうえん, I and D themselves, not one run over のうえんID
        assert_eq!(
            align(&s, &r).unwrap(),
            [(0, 1), (1, 5), (1, 5), (5, 6), (6, 7), (7, 8), (8, 9)]
        );
        // in full width too
        let s: Vec<char> = "{農園ＩＤ}に".chars().collect();
        assert_eq!(align(&s, &r).unwrap()[3..5], [(5, 6), (6, 7)]);
        // a digit the model wrote for kana is no typed one: 2 for に
        let r: Vec<char> = "にこと2こ".chars().collect();
        assert!(align(&"2個と2個".chars().collect::<Vec<_>>(), &r).is_some());
    }

    #[test]
    fn a_run_takes_the_shortest_reading_that_lets_the_rest_fit() {
        let ranges = |s: &str, r: &str| {
            align(
                &s.chars().collect::<Vec<_>>(),
                &r.chars().collect::<Vec<_>>(),
            )
        };
        assert_eq!(
            ranges("母の木の実", "ははのきのみ").unwrap(),
            [(0, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
        );
        assert_eq!(
            ranges("野の花", "ののはな").unwrap(),
            [(0, 1), (1, 2), (2, 4)]
        );
        assert_eq!(
            ranges("物の野の", "もののののの").unwrap(),
            [(0, 1), (1, 2), (2, 5), (5, 6)]
        );
        assert_eq!(ranges("木の実", "きのみのはなしです"), None);
        assert_eq!(ranges("", "").unwrap(), []);
        assert_eq!(ranges("", "あ"), None);
    }

    #[test]
    fn a_long_text_aligns_without_recursion_and_a_huge_one_not_at_all() {
        let text = "東京にいく".repeat(300);
        assert!(spells(&text, &"とうきょうにいく".repeat(300)));
        let huge = "あ".repeat(100_000);
        assert!(!spells(&huge, &huge));
    }
}
