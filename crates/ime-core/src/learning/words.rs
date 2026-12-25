//! Word-level choices derived from a sentence-level one.
//!
//! The engine's candidates are whole sentences with no segmentation, so a
//! learned choice (記者に連絡する -> 貴社に連絡する for きしゃにれんらくする)
//! is split here into the words it changed (きしゃ: 記者 -> 貴社) together
//! with up to two reading characters on either side (none / にれ). The word
//! choice then applies wherever that reading recurs next to the same context
//! on one side (きしゃにれんらくします), however different the rest of the
//! reading is. One character is not enough context: with Aster-v1.2-small,
//! かみ: 髪 -> 紙 learned before を turned まいにちかみをあらう into 毎日紙を洗う,
//! and こうえん: 公園 -> 公演 before に turned こうえんにあつまる into 公演.
//!
//! Surfaces are aligned to the reading without a dictionary: a kana (either
//! script) must match its reading char, a symbol matches any reading symbol,
//! and a run of other characters (kanji, digits, latin) takes 1 to 4 reading
//! chars per character. The diff of the two surfaces is widened to whole
//! runs (思 / 志 -> 意思 / 意志), and the reading span of the widened chosen
//! part is the word's reading.

/// One word choice: `chosen` over `rejected` for the reading `span`, seen
/// with the reading chars `left` / `right` next to it (up to `CONTEXT` each,
/// fewer at an end of the reading).
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub(super) struct Word {
    pub span: String,
    pub chosen: String,
    pub rejected: String,
    pub left: String,
    pub right: String,
}

/// Reading chars of context kept on each side of a word.
const CONTEXT: usize = 2;

use crate::reading_align::{align, is_free, is_kanji};

/// The longest pair of texts diffed (chars of one times chars of the
/// other): longer ones learn no words.
const MAX_DIFF_CELLS: usize = 1 << 22;

/// Differing regions of `a` and `b` (longest common subsequence diff), as
/// (a_start, a_end, b_start, b_end); none for texts too long to diff.
fn hunks(a: &[char], b: &[char]) -> Vec<(usize, usize, usize, usize)> {
    let (n, m) = (a.len(), b.len());
    if (n + 1).saturating_mul(m + 1) > MAX_DIFF_CELLS {
        return Vec::new();
    }
    let mut lcs = vec![vec![0u32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            lcs[i][j] = if a[i] == b[j] {
                lcs[i + 1][j + 1] + 1
            } else {
                lcs[i + 1][j].max(lcs[i][j + 1])
            };
        }
    }
    let mut out = Vec::new();
    let (mut i, mut j, mut start) = (0, 0, (0, 0));
    loop {
        let matched = i < n && j < m && a[i] == b[j] && lcs[i][j] == lcs[i + 1][j + 1] + 1;
        if matched || (i == n && j == m) {
            if (i, j) != start {
                out.push((start.0, i, start.1, j));
            }
            if i == n && j == m {
                return out;
            }
            i += 1;
            j += 1;
            start = (i, j);
        } else if j == m || (i < n && lcs[i + 1][j] >= lcs[i][j + 1]) {
            i += 1;
        } else {
            j += 1;
        }
    }
}

/// The word choices in choosing `chosen` over `rejected` for `reading`.
/// Empty when `chosen` cannot be aligned to the reading.
pub(super) fn derive(reading: &str, chosen: &str, rejected: &str) -> Vec<Word> {
    let r: Vec<char> = reading.chars().collect();
    let a: Vec<char> = chosen.chars().collect();
    let b: Vec<char> = rejected.chars().collect();
    let Some(ranges) = align(&a, &r) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (mut a0, mut a1, mut b0, mut b1) in hunks(&a, &b) {
        if a0 == a1 || b0 == b1 {
            continue;
        }
        // Widen over the common characters to whole free runs.
        while a0 > 0 && b0 > 0 && a[a0 - 1] == b[b0 - 1] && is_free(a[a0 - 1]) && is_free(a[a0]) {
            a0 -= 1;
            b0 -= 1;
        }
        while a1 < a.len() && b1 < b.len() && a[a1] == b[b1] && is_free(a[a1]) && is_free(a[a1 - 1])
        {
            a1 += 1;
            b1 += 1;
        }
        let (s, e) = (ranges[a0].0, ranges[a1 - 1].1);
        if s >= e {
            continue;
        }
        out.push(Word {
            span: r[s..e].iter().collect(),
            chosen: a[a0..a1].iter().collect(),
            rejected: b[b0..b1].iter().collect(),
            left: r[s.saturating_sub(CONTEXT)..s].iter().collect(),
            right: r[e..(e + CONTEXT).min(r.len())].iter().collect(),
        });
    }
    out
}

pub(super) fn changed(chosen: &str, rejected: &str) -> Vec<String> {
    let a: Vec<char> = chosen.chars().collect();
    let b: Vec<char> = rejected.chars().collect();
    hunks(&a, &b)
        .into_iter()
        .filter(|&(a0, a1, b0, b1)| a0 < a1 && b0 < b1)
        .flat_map(|(a0, a1, b0, b1)| [a[a0..a1].iter().collect(), b[b0..b1].iter().collect()])
        .collect()
}

pub(super) fn opposite(w: &Word) -> Word {
    Word {
        chosen: w.rejected.clone(),
        rejected: w.chosen.clone(),
        ..w.clone()
    }
}

pub(super) fn narrower(w: &Word, lexicon: &crate::lexicon::Lexicon) -> Option<Word> {
    narrower_by_chosen(w, lexicon)
        .or_else(|| narrower_by_chosen(&opposite(w), lexicon).map(|w| opposite(&w)))
}

fn narrower_by_chosen(w: &Word, lexicon: &crate::lexicon::Lexicon) -> Option<Word> {
    let chosen: Vec<char> = w.chosen.chars().collect();
    let rejected: Vec<char> = w.rejected.chars().collect();
    let span: Vec<char> = w.span.chars().collect();
    let n = chosen.len();
    let changed = hunks(&chosen, &rejected);
    let (from, to) = (changed.first()?.0, changed.last()?.1);
    if n < 3 || !chosen.iter().all(|&c| is_kanji(c)) {
        return None;
    }
    let mut starts = lexicon
        .split_reading(&w.chosen, &w.span)
        .or_else(|| lexicon.split_words(&w.chosen, &w.span))?;
    starts.push(span.len());
    let unit = |i: usize| i == 0 || starts[i] > starts[i - 1];
    let (i, k) = (2..n)
        .flat_map(|len| (0..=n - len).map(move |i| (i, i + len)))
        .filter(|&(i, k)| i <= from && to <= k && unit(i) && unit(k))
        .filter(|&(i, k)| {
            k - i == 2
                || rejected[i..rejected.len() - (n - k)]
                    .iter()
                    .any(|c| chosen[i..k].contains(c))
        })
        .find(|&(i, k)| {
            let word: String = chosen[i..k].iter().collect();
            let read: String = span[starts[i]..starts[k]].iter().collect();
            lexicon.get(&word).iter().any(|e| e.reading == read)
        })?;
    let around = |s: &str, kana: &[char], before: bool| -> String {
        let other: Vec<char> = s.chars().collect();
        if before {
            let all: Vec<char> = other.into_iter().chain(kana.iter().copied()).collect();
            all[all.len().saturating_sub(CONTEXT)..].iter().collect()
        } else {
            kana.iter().copied().chain(other).take(CONTEXT).collect()
        }
    };
    Some(Word {
        span: span[starts[i]..starts[k]].iter().collect(),
        chosen: chosen[i..k].iter().collect(),
        rejected: rejected[i..rejected.len() - (n - k)].iter().collect(),
        left: around(&w.left, &span[..starts[i]], true),
        right: around(&w.right, &span[starts[k]..], false),
    })
}

pub(super) fn writes_only(shown: &str, other: &str, chosen: &[&str]) -> bool {
    let a: Vec<char> = shown.chars().collect();
    let b: Vec<char> = other.chars().collect();
    hunks(&a, &b).into_iter().all(|(_, _, b0, b1)| {
        let new = &b[b0..b1];
        new.iter().filter(|&&c| is_kanji(c)).all(|&c| {
            let times = new.iter().filter(|&&n| n == c).count();
            chosen.iter().any(|s| s.matches(c).count() >= times)
        })
    })
}

pub(super) fn counts_for_kana(shown: &str, other: &str) -> bool {
    const SOUNDS: [&[char]; 5] = [&['に'], &['し'], &['ご'], &['く'], &['さ', 'ん']];
    let a: Vec<char> = shown.chars().collect();
    let b: Vec<char> = other.chars().collect();
    let numeral = |c: Option<&char>| c.is_some_and(|&c| crate::postprocess::numeral(c));
    hunks(&a, &b).into_iter().any(|(a0, a1, b0, b1)| {
        SOUNDS.iter().any(|sound| {
            let starts = a[a0..a1].starts_with(sound)
                && numeral(b[b0..b1].first())
                && !numeral(b.get(b0 + 1));
            let ends = a[a0..a1].ends_with(sound)
                && numeral(b[b0..b1].last())
                && !numeral((b1 - b0 > 1).then(|| &b[b1 - 2]));
            starts || ends
        })
    })
}

/// A span of this many reading chars or more applies with no context: a
/// reading that long is one word or compound wherever it recurs (第三正規形
/// for だいさんせいきけい, chosen before では, is the one before にする too).
const CONTEXT_FREE: usize = 6;

/// Where `w` applies in `reading`: the starts of its span where it occurs
/// with the same context on at least one side (both sides for a one-char
/// span, which would otherwise match almost anywhere; none for a span of
/// `CONTEXT_FREE` chars or more).
pub(super) fn places(w: &Word, reading: &[char]) -> Vec<usize> {
    let span: Vec<char> = w.span.chars().collect();
    let n = span.len();
    if n == 0 || n > reading.len() {
        return Vec::new();
    }
    let left: Vec<char> = w.left.chars().collect();
    let right: Vec<char> = w.right.chars().collect();
    let mut chosen = w.chosen.chars();
    let stem = chosen.next().is_some_and(is_kanji) && chosen.next().is_none();
    let whole = |kept: usize, from: usize| kept == CONTEXT || from + kept == reading.len();
    (0..=reading.len() - n)
        .filter(|&p| {
            if reading[p..p + n] != span[..] {
                return false;
            }
            if stem && !(reading[p + n..].starts_with(&right) && whole(right.len(), p + n)) {
                return false;
            }
            let before = !left.is_empty() && reading[..p].ends_with(&left);
            let after = !right.is_empty() && reading[p + n..].starts_with(&right);
            let word = |context: &[char]| context.iter().any(|c| c.is_alphanumeric());
            n >= CONTEXT_FREE
                || (n >= 2 && (before && word(&left) || after && word(&right)))
                || (before && after)
        })
        .collect()
}

pub(super) fn occurrences(w: &Word, reading: &[char]) -> Vec<usize> {
    let span: Vec<char> = w.span.chars().collect();
    if span.is_empty() || span.len() > reading.len() {
        return Vec::new();
    }
    (0..=reading.len() - span.len())
        .filter(|&p| reading[p..].starts_with(&span))
        .collect()
}

pub(super) fn both_in_kanji(w: &Word) -> bool {
    [&w.chosen, &w.rejected]
        .iter()
        .all(|t| t.chars().count() >= 2 && t.chars().all(is_kanji))
}

pub(super) fn both_sides(w: &Word, reading: &[char], p: usize) -> bool {
    let left: Vec<char> = w.left.chars().collect();
    let right: Vec<char> = w.right.chars().collect();
    let after = &reading[p + w.span.chars().count()..];
    let before = &reading[..p];
    (if left.is_empty() {
        before.is_empty()
    } else {
        before.ends_with(&left)
    }) && (if right.is_empty() {
        after.is_empty()
    } else {
        after.starts_with(&right)
    })
}

pub(super) fn part_of_a_word(
    lexicon: &crate::lexicon::Lexicon,
    reading: &[char],
    surface: &[char],
    starts: &[usize],
    p: usize,
    e: usize,
) -> bool {
    let at = |r: usize| {
        (0..=surface.len()).find(|&i| starts.get(i).copied().unwrap_or(reading.len()) == r)
    };
    let (Some(a), Some(b)) = (at(p), at(e)) else {
        return false;
    };
    let more =
        |i: usize, k: usize| i < a || surface[b..k].iter().any(|c| !('ぁ'..='ゖ').contains(c));
    a < b && crate::user_dict::inside_a_word(lexicon, reading, surface, starts, (a, b), more)
}

pub(super) fn turns_to_a_numeral(shown: &str, other: &str) -> bool {
    let a: Vec<char> = shown.chars().collect();
    let b: Vec<char> = other.chars().collect();
    let numeral = |c: &char| crate::postprocess::numeral(*c);
    hunks(&a, &b)
        .into_iter()
        .any(|(a0, a1, b0, b1)| !a[a0..a1].iter().any(numeral) && b[b0..b1].iter().any(numeral))
}

/// The chars of `surface` (aligned to the reading as `ranges`) that write
/// the reading chars `p..e`, as a range of its chars; `None` where a char
/// reads across `p` or `e` or nothing is written there (`form_at`).
fn chars_at(ranges: &[(usize, usize)], p: usize, e: usize) -> Option<(usize, usize)> {
    let mut at: Option<(usize, usize)> = None;
    let (mut lo, mut hi) = (usize::MAX, 0);
    for (i, &(s, t)) in ranges.iter().enumerate() {
        if t <= p || s >= e {
            continue;
        }
        if s < p || t > e {
            return None;
        }
        at = Some(at.map_or((i, i + 1), |(a, _)| (a, i + 1)));
        lo = lo.min(s);
        hi = hi.max(t);
    }
    at.filter(|_| lo == p && hi == e)
}

/// `surface` with each of `forms` ((p, e, form): the reading chars `p..e`
/// and what to write for them) written in place of what it writes there,
/// where that is a word of it (`chars_at`); `None` when none is. Forms
/// whose reading overlaps one written already are left out.
pub(super) fn write_forms(
    surface: &[char],
    ranges: &[(usize, usize)],
    forms: &[(usize, usize, &str)],
) -> Option<String> {
    let mut at: Vec<(usize, usize, &str)> = Vec::new();
    let mut taken: Vec<(usize, usize)> = Vec::new();
    for &(p, e, form) in forms {
        if taken.iter().any(|&(a, b)| p < b && a < e) {
            continue;
        }
        if let Some((i, j)) = chars_at(ranges, p, e) {
            taken.push((p, e));
            at.push((i, j, form));
        }
    }
    if at.is_empty() {
        return None;
    }
    at.sort_unstable_by_key(|&(i, _, _)| std::cmp::Reverse(i));
    let mut out = surface.to_vec();
    for (i, j, form) in at {
        out.splice(i..j, form.chars());
    }
    Some(out.into_iter().collect())
}

/// What `surface`, aligned to the reading as `ranges` (`align`), writes
/// for the reading chars `p..e`; `None` when a char of it reads across `p`
/// or `e`: the reading there is no word of that surface (今 of 今では
/// reads across まで of いまでは).
pub(super) fn form_at(
    surface: &[char],
    ranges: &[(usize, usize)],
    p: usize,
    e: usize,
) -> Option<String> {
    chars_at(ranges, p, e).map(|(i, j)| surface[i..j].iter().collect())
}

/// Whether `surface` writes `form` for the reading chars `p..e`: what it
/// writes there (`form_at`, `ranges` its alignment, `None` when it does not
/// fit the reading). Where that is no word of it, a form with a kanji (or
/// another char whose reading is not written out) still counts when the
/// surface holds it, inside a longer run of them (迄 in 今日迄は for まで of
/// きょうまでは); a kana form does not (まで is not written in 今では).
pub(super) fn writes(
    surface: &[char],
    ranges: Option<&[(usize, usize)]>,
    p: usize,
    e: usize,
    form: &str,
) -> bool {
    match ranges.and_then(|r| form_at(surface, r, p, e)) {
        Some(f) => f == form,
        None => form.chars().any(is_free) && surface.iter().collect::<String>().contains(form),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chars(s: &str) -> Vec<char> {
        s.chars().collect()
    }

    fn word(span: &str, chosen: &str, rejected: &str, l: &str, r: &str) -> Word {
        Word {
            span: span.into(),
            chosen: chosen.into(),
            rejected: rejected.into(),
            left: l.into(),
            right: r.into(),
        }
    }

    #[test]
    fn aligns_kanji_runs_between_kana() {
        let got = align(&chars("意志を伝える"), &chars("いしをつたえる")).unwrap();
        assert_eq!(got, [(0, 2), (0, 2), (2, 3), (3, 5), (5, 6), (6, 7)]);
        // katakana matches its hiragana reading
        assert!(align(&chars("メール@アドレス"), &chars("めーる@あどれす")).is_some());
        // a surface that does not fit its reading
        assert!(align(&chars("今日は"), &chars("あした")).is_none());
    }

    #[test]
    fn hunks_are_the_differing_regions() {
        assert_eq!(
            hunks(&chars("貴社に連絡"), &chars("記者に連絡")),
            [(0, 2, 0, 2)]
        );
        assert_eq!(hunks(&chars("abc"), &chars("abc")), []);
        assert_eq!(
            hunks(&chars("aXbY"), &chars("aZbW")),
            [(1, 2, 1, 2), (3, 4, 3, 4)]
        );
        // texts too long to diff: no hunks (a 16-bit count wrapped past
        // 65535 chars in common); 1500 chars diff as any other
        let long = "a".repeat(70_000);
        assert_eq!(
            hunks(&chars(&format!("{long}X")), &chars(&format!("{long}Y"))),
            []
        );
        let (a, b) = ("a".repeat(1500), "a".repeat(1500) + "b");
        assert_eq!(hunks(&chars(&a), &chars(&b)), [(1500, 1500, 1500, 1501)]);
    }

    #[test]
    fn derives_the_changed_words_with_their_context() {
        assert_eq!(
            derive("きしゃにれんらくする", "貴社に連絡する", "記者に連絡する"),
            [word("きしゃ", "貴社", "記者", "", "にれ")]
        );
        // only 志 / 思 differ: widened to the whole run
        assert_eq!(
            derive("いしをつたえる", "意志を伝える", "意思を伝える"),
            [word("いし", "意志", "意思", "", "をつ")]
        );
        assert_eq!(
            derive("こうえんにいく", "公演に行く", "公園に行く"),
            [word("こうえん", "公演", "公園", "", "にい")]
        );
        // two separate changes
        assert_eq!(
            derive("かみをきっておく", "紙を切って置く", "髪を切っておく"),
            [
                word("かみ", "紙", "髪", "", "をき"),
                word("お", "置", "お", "って", "く"),
            ]
        );
        // unalignable chosen surface: nothing
        assert!(derive("かみ", "紙を", "髪").is_empty());
    }

    fn applies(w: &Word, reading: &[char]) -> bool {
        !places(w, reading).is_empty()
    }

    fn writes_at(surface: &str, reading: &str, p: usize, e: usize, form: &str) -> bool {
        let s = chars(surface);
        let r = align(&s, &chars(reading));
        writes(&s, r.as_deref(), p, e, form)
    }

    #[test]
    fn a_form_is_what_the_surface_writes_for_that_reading() {
        // まで of いまでは
        assert!(writes_at("いまでは", "いまでは", 1, 3, "まで"));
        assert!(!writes_at("今では", "いまでは", 1, 3, "まで"));
        assert!(!writes_at("今では", "いまでは", 1, 3, "迄"));
        // まで of きょうまでは
        assert!(writes_at("今日までは", "きょうまでは", 3, 5, "まで"));
        // a kanji form inside a longer run of kanji still counts
        assert!(writes_at("今日迄は", "きょうまでは", 3, 5, "迄"));
        // かみ at the start, not the 紙 at the end
        assert!(writes_at(
            "髪を切ってから紙",
            "かみをきってからかみ",
            0,
            2,
            "髪"
        ));
        assert!(!writes_at(
            "髪を切ってから紙",
            "かみをきってからかみ",
            0,
            2,
            "紙"
        ));
    }

    #[test]
    fn applies_where_the_span_recurs_next_to_the_same_context() {
        let kami = word("かみ", "紙", "髪", "", "をき");
        assert!(applies(&kami, &chars("かみをきっておく")));
        assert!(applies(&kami, &chars("あかいかみをきざむ")));
        assert!(!applies(&kami, &chars("まいにちかみをあらう")));
        assert!(!applies(&kami, &chars("かみがながい")));
        let kisha = word("きしゃ", "貴社", "記者", "", "にれ");
        assert!(applies(&kisha, &chars("きしゃにれんらくします")));
        assert!(!applies(&kisha, &chars("きしゃのたんとうしゃ")));
        // a one-char span needs both sides
        let o = word("お", "置", "お", "って", "く");
        assert!(applies(&o, &chars("もっておく")));
        assert!(!applies(&o, &chars("おくる")));
    }
}
