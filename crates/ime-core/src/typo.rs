//! Typo correction of romaji, as azooKey's noisy channel (MIT): edits of
//! what was typed cost by kind (a neighbouring key α · distance, an extra
//! key β, two keys swapped γ), and the language model judges the kana
//! they make; tried only where a letter reads as no kana (`kaisga`), as
//! Meltype waits for one, so that what reads is never "corrected". The
//! correction is a second reading converted next to the one typed
//! (`EngineBridge::alt_for_space`), whose top stays first.
//!
//! ず and づ, which read the same, are put as the kana model reads them
//! (`voicing`): つずく is converted as つづく.

use crate::composing_text::{romaji_units, UnitKind};
use crate::lexicon::Lexicon;
use crate::mixed::MixedModel;

/// How much better (−ln P by the kana model) the reading with ず and づ
/// swapped must read for the reading converted to be it (つずく as つづく,
/// かたずける, みかずき, みづ as みず); the reading as typed is converted
/// too short of `VOICING_SURE`, its candidates after the first (築いたら
/// for きずいたら, made きづいたら). Measured: readings spelled right read
/// best as they are, but for ず/づ both in use (きずく 0.95 築く / 気づく,
/// いなづま 0.73, つまずく 1.51); the misspelt ones 1.9 (よこずな) to 18.
/// Of the readings of wiki_fresh v2 / v3 with ず or づ (384, 377), 3 each
/// are swapped: names (鹿角 かづの, 兎束 うづか, 牛頭 ごず) and a reading
/// starting inside a word (づけた).
pub const VOICING_FIX: f64 = 2.0;
const VOICING_FIRST: f64 = 8.5;
const WORD_BEFORE: usize = 5;
const WORD_LONGEST: usize = 9;
const WORD_SHORTEST: usize = 3;
const WORD_COST: f32 = 17.0;
const SPELT_BETTER: f32 = 1.0;
const VOICING_PLAIN: f64 = 9.5;
const SPELLINGS: usize = 12;
const PAIR_READS_BETTER: f64 = 8.0;
const PAIR_TOLD_APART: f64 = 2.0;
const VOWELS: [char; 5] = ['あ', 'い', 'う', 'え', 'お'];
const AFTER_N: [char; 5] = ['な', 'に', 'ぬ', 'ね', 'の'];
const N_WORD_COST: f32 = 14.2;
const N_WORD_BETTER: f32 = 3.0;
const N_READS_BETTER: f32 = 4.0;
/// Short of `VOICING_FIX`, the reading with them swapped is converted too,
/// its candidates after the first (気づく for きずく, 横綱 for よこずな).
pub const VOICING_OFFER: f64 = 0.5;
/// From this much better, the reading as typed is not converted too: it
/// is no word (つずく 17.8, かたずける 7.3, おこずかい 8.7), its conversions
/// noise (ツズク, 勝たずける); the words spelled so read better by 4.2 at
/// most (築かれた, きずかれた).
pub const VOICING_SURE: f64 = 6.0;

/// Costs of the edits (azooKey's α, β, γ), and of a vowel left out.
const ALPHA: f64 = 2.0;
const BETA: f64 = 3.0;
const GAMMA: f64 = 2.0;
const VOWEL: f64 = 2.5;
/// A correction no better than this (channel + language model, against the
/// best) is not offered.
const MAX_COST: f64 = 6.0;

/// The keys around each letter on a QWERTY keyboard (row, column).
fn position(c: char) -> Option<(f64, f64)> {
    const ROWS: [(&str, f64); 3] = [("qwertyuiop", 0.0), ("asdfghjkl", 0.25), ("zxcvbnm", 0.75)];
    ROWS.iter()
        .enumerate()
        .find_map(|(r, (keys, shift))| keys.find(c).map(|x| (r as f64, x as f64 + shift)))
}

fn distance(a: char, b: char) -> Option<f64> {
    let (pa, pb) = (position(a)?, position(b)?);
    Some(((pa.0 - pb.0).powi(2) + (pa.1 - pb.1).powi(2)).sqrt())
}

/// The kana `typed` reads as, when every letter reads.
fn reads(typed: &[char]) -> Option<String> {
    let mut out = String::new();
    for u in romaji_units(typed, true) {
        match u.kind {
            UnitKind::Kana(k) => out.push_str(&k),
            UnitKind::Char(c) if c.is_ascii_alphabetic() => return None,
            UnitKind::Char(c) => out.push(c),
            UnitKind::Pending => return None,
        }
    }
    Some(out)
}

/// The reading `typed` was probably meant as, when a letter of it reads as
/// no kana and one edit near it makes all of it read; `lm` judges the
/// kana (without one, the cheapest edit).
pub fn correct(typed: &str, lm: Option<&crate::mixed::MixedModel>) -> Option<String> {
    let edits = corrections(typed)?;
    // the edit's cost and how the kana it makes read: the kana model's cost
    // per kana, over the longest reading's length, so that a reading reads
    // no better for being shorter (a key left out of くもり is no くり). Of
    // one-key slips that leave a letter unread, this puts right 82% (the
    // cost as it is: 80%; the edit's cost alone, as when the typed letters
    // were judged for kana, all unknown: 51%).
    let len = |k: &str| k.chars().count() as f64 + 1.0;
    let longest = edits.iter().map(|(k, _)| len(k)).fold(0.0, f64::max);
    let mut best: Option<(f64, String)> = None;
    for (kana, channel) in edits {
        let cost = channel + lm.map_or(0.0, |m| m.kana_cost(&kana) / len(&kana) * longest);
        if best.as_ref().is_none_or(|(b, _)| cost < *b) {
            best = Some((cost, kana));
        }
    }
    let (cost, kana) = best?;
    // with a language model, a correction must also read well
    let fine = match lm {
        Some(m) => m.kana_cost(&kana) / (kana.chars().count() as f64 + 1.0) < MAX_COST + 3.0,
        None => cost <= MAX_COST,
    };
    fine.then_some(kana)
}

pub fn correct_parts(
    typed: &str,
    lm: Option<&MixedModel>,
    render: impl Fn(&str) -> String,
) -> Option<String> {
    let of_a_word = |c: char| c.is_ascii_alphabetic() || c == '-';
    let mut out = String::new();
    let mut fixed = false;
    let typed = &typed.replace("n'", "nn");
    let mut rest = typed.as_str();
    while let Some(first) = rest.chars().next() {
        let word = of_a_word(first);
        let end = rest.find(|c| of_a_word(c) != word).unwrap_or(rest.len());
        let (part, after) = rest.split_at(end);
        rest = after;
        let letters: Vec<char> = part.chars().collect();
        if !word || reads(&letters).is_some() {
            out.push_str(&render(part));
            continue;
        }
        out.push_str(&correct(part, lm)?);
        fixed = true;
    }
    fixed.then_some(out)
}

pub fn has_a_stray_letter(reading: &str) -> bool {
    let chars: Vec<char> = reading.chars().collect();
    (0..chars.len()).any(|i| {
        let kana = |c: Option<&char>| c.is_some_and(|c| matches!(c, 'ぁ'..='ゖ' | 'ー'));
        let before = i.checked_sub(1).and_then(|b| chars.get(b));
        chars[i].is_ascii_lowercase()
            && !"aiueo".contains(chars[i])
            && kana(before)
            && kana(chars.get(i + 1))
            && !(chars[i] == 'k' && before == Some(&'お'))
    })
}

/// The readings one edit near the first letter of `typed` that reads as no
/// kana makes, each with the edit's cost; `None` when every letter reads.
fn corrections(typed: &str) -> Option<Vec<(String, f64)>> {
    let chars: Vec<char> = typed.chars().map(|c| c.to_ascii_lowercase()).collect();
    if chars.is_empty() || !chars.iter().all(|c| c.is_ascii_lowercase() || *c == '-') {
        return None;
    }
    // where a letter reads as no kana
    let bad: Vec<usize> = romaji_units(&chars, true)
        .iter()
        .filter(|u| matches!(u.kind, UnitKind::Char(c) if c.is_ascii_alphabetic()))
        .map(|u| u.start)
        .collect();
    let &first = bad.first()?;
    let mut edits: Vec<(Vec<char>, f64)> = Vec::new();
    let around = first.saturating_sub(1)..(first + 2).min(chars.len());
    for p in around.clone() {
        // a neighbouring key
        for c in 'a'..='z' {
            if let Some(d) = distance(chars[p], c).filter(|&d| d > 0.0 && d <= 1.65) {
                let mut v = chars.clone();
                v[p] = c;
                edits.push((v, ALPHA * d));
            }
        }
        // an extra key
        let mut v = chars.clone();
        v.remove(p);
        edits.push((v, BETA));
        // two keys swapped
        if p + 1 < chars.len() {
            let mut v = chars.clone();
            v.swap(p, p + 1);
            edits.push((v, GAMMA));
        }
    }
    // a vowel left out after the letter
    for vowel in ['a', 'i', 'u', 'e', 'o'] {
        let mut v = chars.clone();
        v.insert(first + 1, vowel);
        edits.push((v, VOWEL));
    }
    Some(
        edits
            .into_iter()
            .filter_map(|(v, channel)| Some((reads(&v)?, channel)))
            .collect(),
    )
}

/// `typed` with the capitals a Shift released a key late left in lowercase
/// (`IMENo` for IME + の, `PCWokatta` for PC + をかった), `None` for none:
/// a capital right after two or more, with lowercase letters after it that
/// read wholly as kana with it, the capital starting a kana of more letters
/// (the consonant of の), not one of its own (the E of `IMEno`, IME + の as
/// meant) nor the ん of `CNNno`. A word that reads so too (`IMENote`,
/// `AIToken`) is put right as well: mixed input reads the capitals as
/// English, and that reading, as typed, stays first; this is only the
/// other reading, its conversions offered next to it (issue #6, user
/// 2026-11-19: typoのdomainとして扱う, 余計な候補でも入れておく).
pub fn shift_slips(typed: &str) -> Option<String> {
    let mut chars: Vec<char> = typed.chars().collect();
    let mut found = false;
    for at in 2..chars.len() {
        if !chars[at - 2..=at].iter().all(|c| c.is_ascii_uppercase()) {
            continue;
        }
        let end = (at + 1..chars.len())
            .find(|&k| !chars[k].is_ascii_lowercase())
            .unwrap_or(chars.len());
        if end == at + 1 {
            continue;
        }
        let word: Vec<char> = chars[at..end]
            .iter()
            .map(|c| c.to_ascii_lowercase())
            .collect();
        // the capital starts a kana of two letters or more
        let starts = romaji_units(&word, true)
            .first()
            .is_some_and(|u| u.end >= 2 && !matches!(&u.kind, UnitKind::Kana(k) if k == "ん"));
        if starts && reads(&word).is_some() {
            chars[at] = word[0];
            found = true;
        }
    }
    found.then(|| chars.into_iter().collect())
}

/// `kana` with each ず and づ swapped where the other reads better by the
/// kana model, by `margin` or more; `None` when none is. Only ず/づ: じ/ぢ
/// would make 間近's まぢか まじか, as the kana model has it.
pub fn voicing(kana: &str, lm: &MixedModel, margin: f64) -> Option<String> {
    voicing_with(kana, lm, None, margin)
}

fn is_with_ease(after: &[char]) -> bool {
    match after {
        ['に' | 'だ' | 'で' | 'を' | 'が' | 'し', ..] => true,
        ['な', next, ..] => !"るっらりいくか".contains(*next),
        _ => false,
    }
}

fn hard_to_do(chars: &[char], at: usize) -> bool {
    match chars[at + 1..] {
        ['ら', 'く', ..] if chars[at] == 'ず' && is_with_ease(&chars[at + 3..]) => false,
        ['ら', 'い' | 'く' | 'さ', ..] | ['ら', 'か', 'っ', ..] => {
            chars[at] == 'づ'
                || at > 0
                    && chars[at + 2] != 'さ'
                    && "いきしちにひみりぎじびえけせてねへめれげぜべ".contains(chars[at - 1])
        }
        _ => false,
    }
}

fn is_one_word_spelt_so(lexicon: &Lexicon, typed: &str, swapped: &str) -> bool {
    let words = lexicon.words(typed, SPELLINGS);
    let first = |words: &[(String, f32)]| words.first().map(|(word, _)| word.clone());
    let Some(word) = first(&words) else {
        return false;
    };
    word.chars().any(crate::reading_align::is_kanji)
        && words.iter().all(|(word, _)| word != typed)
        && first(&lexicon.convert(swapped, 1)) == Some(word)
}

fn shrinks(lexicon: Option<&Lexicon>, chars: &[char], at: usize) -> bool {
    if at == 0 || chars[at - 1..=at] != ['ち', 'じ'] {
        return false;
    }
    let from = at.saturating_sub(WORD_BEFORE);
    let mut part = chars[from..chars.len().min(at + WORD_BEFORE)].to_vec();
    let text = |part: &[char]| {
        let reading: String = part.iter().collect();
        let best = lexicon?.convert(&reading, 1).pop()?;
        best.0.contains('縮').then_some(best.0)
    };
    let typed = text(&part);
    part[at - from] = 'ぢ';
    typed.is_some() && typed == text(&part)
}

fn is_a_word_as_typed(
    lexicon: &Lexicon,
    chars: &[char],
    at: usize,
    swapped: char,
    better: f64,
) -> bool {
    let mut longest = (0, 0);
    let mut costs = [f32::INFINITY; 2];
    for start in at.saturating_sub(WORD_BEFORE)..=at {
        let end = chars.len().min(start + WORD_LONGEST);
        for (side, c) in [chars[at], swapped].into_iter().enumerate() {
            let mut part = chars[start..end].to_vec();
            part[at - start] = c;
            let part: String = part.into_iter().collect();
            lexicon.reading_prefixes(&part, |bytes, _, entry| {
                let span = (part[..bytes].chars().count(), start);
                let covers = span.0 >= WORD_SHORTEST && start + span.0 > at;
                if !covers || entry.cost > WORD_COST || span < longest {
                    return;
                }
                if span > longest {
                    longest = span;
                    costs = [f32::INFINITY; 2];
                }
                costs[side] = costs[side].min(entry.cost);
            });
        }
    }
    let (length, start) = longest;
    if chars[at] == 'ず' && length > 0 {
        let mut part = chars[start..start + length].to_vec();
        let typed: String = part.iter().collect();
        part[at - start] = swapped;
        if is_one_word_spelt_so(lexicon, &typed, &part.iter().collect::<String>()) {
            return false;
        }
    }
    let ahead = if chars[at] == 'づ' {
        -SPELT_BETTER
    } else {
        SPELT_BETTER
    };
    costs[0].is_finite()
        && costs[0] + ahead <= costs[1]
        && (longest.1 == 0 || better < VOICING_PLAIN)
}

pub fn voicing_with(
    kana: &str,
    lm: &MixedModel,
    lexicon: Option<&Lexicon>,
    margin: f64,
) -> Option<String> {
    let mut chars: Vec<char> = kana.chars().collect();
    let mut changed = false;
    for i in 0..chars.len() {
        if shrinks(lexicon, &chars, i) {
            chars[i] = 'ぢ';
            changed = true;
        }
    }
    let at: Vec<usize> = (0..chars.len())
        .filter(|&i| matches!(chars[i], 'ず' | 'づ'))
        .collect();
    if at.is_empty() || chars.len() == 1 {
        return changed.then(|| chars.into_iter().collect());
    }
    let swap = |c: char| if c == 'ず' { 'づ' } else { 'ず' };
    let mut settled = vec![false; at.len()];
    for (&i, settled) in at.iter().zip(&mut settled) {
        if hard_to_do(&chars, i) {
            *settled = true;
            changed |= chars[i] == 'ず';
            chars[i] = 'づ';
        }
    }
    let mut cost = lm.kana_cost(&chars.iter().collect::<String>());
    // two passes: a swap can change how a ず/づ beside it reads
    for _ in 0..2 {
        let mut again = false;
        for (&i, settled) in at.iter().zip(&mut settled).filter(|(_, s)| !**s) {
            let margin = if i == 0 && chars[0] == 'づ' {
                margin.max(VOICING_FIRST)
            } else {
                margin
            };
            chars[i] = swap(chars[i]);
            let swapped = lm.kana_cost(&chars.iter().collect::<String>());
            let gain = cost - swapped;
            let better = gain >= margin;
            chars[i] = swap(chars[i]);
            if better
                && lexicon.is_some_and(|l| is_a_word_as_typed(l, &chars, i, swap(chars[i]), gain))
            {
                *settled = true;
            } else if better {
                chars[i] = swap(chars[i]);
                cost = swapped;
                again = true;
            }
        }
        changed |= again;
        if !again {
            break;
        }
    }
    changed.then(|| chars.into_iter().collect())
}

pub(crate) fn extra_of_a_pair(typed: &[char], first: usize, lm: &MixedModel) -> Option<bool> {
    let cost = |left_out: Option<usize>| {
        let kept = typed.iter().enumerate();
        let kept = kept.filter(|(i, _)| Some(*i) != left_out).map(|(_, c)| *c);
        lm.typed_cost(&kept.collect::<String>())
    };
    let (first, second) = (cost(Some(first)), cost(Some(first + 1)));
    let sure = (first - second).abs() >= PAIR_TOLD_APART
        && cost(None) - first.min(second) >= PAIR_READS_BETTER;
    sure.then_some(second < first)
}

fn has_an_n_too_few(typed: &str) -> bool {
    let typed: Vec<char> = typed.chars().map(|c| c.to_ascii_lowercase()).collect();
    let short = |i: usize| {
        typed[i..].starts_with(&['n', 'n'])
            && typed.get(i + 2).is_some_and(|c| "aiueo".contains(*c))
            && (i == 0 || typed[i - 1] != 'n')
    };
    typed.iter().all(char::is_ascii)
        && !typed.contains(&'\'')
        && !typed.windows(2).any(|w| w == ['x', 'n'])
        && (0..typed.len()).any(short)
}

fn word_across(lexicon: &Lexicon, chars: &[char], at: usize) -> f32 {
    let mut best = f32::INFINITY;
    for start in at.saturating_sub(WORD_BEFORE + 2)..at {
        let part: String = chars[start..chars.len().min(start + WORD_LONGEST)]
            .iter()
            .collect();
        lexicon.reading_prefixes(&part, |bytes, _, entry| {
            let len = part[..bytes].chars().count();
            let goes_on = start + len > at + 1;
            let ends = start + len == at + 1 && (chars[at] == 'な' || VOWELS.contains(&chars[at]));
            if len >= WORD_SHORTEST && (goes_on || ends) {
                best = best.min(entry.cost);
            }
        });
    }
    best
}

pub fn with_the_n_left_out(
    typed: &str,
    kana: &str,
    lm: &MixedModel,
    lexicon: &Lexicon,
) -> Option<String> {
    if crate::romaji_table::active().is_some() || !has_an_n_too_few(typed) {
        return None;
    }
    let mut chars: Vec<char> = kana.chars().collect();
    let mut found = false;
    for at in 1..chars.len() {
        let Some(k) = VOWELS.iter().position(|v| *v == chars[at]) else {
            continue;
        };
        if chars[at - 1] != 'ん' {
            continue;
        }
        let mut meant = chars.clone();
        meant[at] = AFTER_N[k];
        let word = word_across(lexicon, &meant, at);
        if word > N_WORD_COST || word_across(lexicon, &chars, at) < word + N_WORD_BETTER {
            continue;
        }
        let near = |chars: &[char]| -> String {
            let end = chars.len().min(at + WORD_BEFORE + 2);
            chars[at.saturating_sub(WORD_BEFORE + 1)..end]
                .iter()
                .collect()
        };
        let cost = |text: &str| lexicon.convert(text, 1).first().map(|c| c.1);
        let (as_typed, as_meant) = (near(&chars), near(&meant));
        let reads_better = match (cost(&as_typed), cost(&as_meant)) {
            (Some(typed), Some(meant)) => typed - meant >= N_READS_BETTER,
            (None, Some(_)) => true,
            _ => false,
        };
        if reads_better && lm.kana_cost(&as_typed) >= lm.kana_cost(&as_meant) {
            chars = meant;
            found = true;
        }
    }
    found.then(|| chars.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lm() -> crate::mixed::MixedModel {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        crate::mixed::MixedModel::load(&dir).unwrap()
    }

    #[test]
    fn a_word_typed_with_one_n_too_few_is_that_word() {
        let m = lm();
        let lexicon = Lexicon::from_table(
            "女\tおんな\t9.0\tnoun\n子\tこ\t7.0\tnoun\nの\tの\t2.0\tpart\n\
             筋肉\tきんにく\t9.3\tnoun\n今日は\tこんにちは\t11.6\tnoun\n懇意\tこんい\t14.9\tnoun\n\
             範囲\tはんい\t8.0\tnoun\n原因\tげんいん\t8.0\tnoun\n犯人\tはんにん\t12.0\tnoun\n\
             班員\tはんいん\t9.3\tnoun\n電源\tでんげん\t9.0\tnoun\nオフ\tおふ\t9.0\tnoun\n\
             単位\tたんい\t9.0\tnoun\nに\tに\t2.0\tpart\nな\tな\t2.0\tpart\n",
        );
        let put = |typed: &str, kana: &str| with_the_n_left_out(typed, kana, &m, &lexicon);
        for (typed, kana, meant) in [
            ("onna", "おんあ", "おんな"),
            ("onnanoko", "おんあのこ", "おんなのこ"),
            ("kinniku", "きんいく", "きんにく"),
            ("konnichiha", "こんいちは", "こんにちは"),
        ] {
            assert_eq!(put(typed, kana).as_deref(), Some(meant), "{typed}");
        }
        for (typed, kana) in [
            ("on'na", "おんあ"),
            ("onnna", "おんな"),
            ("hanni", "はんい"),
            ("gennin", "げんいん"),
            ("hanninn", "はんいん"),
            ("tanni", "たんい"),
            ("dengennohu", "でんげんおふ"),
            ("dengenno", "でんげんお"),
        ] {
            assert_eq!(put(typed, kana), None, "{typed}");
        }
    }

    #[test]
    fn a_lone_du_is_no_slip_for_zu() {
        let m = lm();
        assert_eq!(voicing("づ", &m, 0.0), None);
        assert_eq!(voicing("ず", &m, 0.0), None);
        assert_eq!(
            voicing("つずく", &m, VOICING_SURE).as_deref(),
            Some("つづく")
        );
    }

    #[test]
    fn a_word_that_follows_another_keeps_its_first_du() {
        let m = lm();
        for k in [
            "づける",
            "づらい",
            "づくり",
            "づかい",
            "づき",
            "づめ",
            "づきあい",
            "づつみ",
        ] {
            assert_eq!(voicing(k, &m, VOICING_FIX), None, "{k}");
            assert_eq!(voicing(k, &m, VOICING_OFFER), None, "{k}");
        }
        for (typed, meant) in [
            ("づっと", "ずっと"),
            ("づつ", "ずつ"),
            ("づれる", "ずれる"),
            ("づいぶん", "ずいぶん"),
        ] {
            assert_eq!(voicing(typed, &m, VOICING_FIX).as_deref(), Some(meant));
        }
    }

    #[test]
    fn a_word_spelt_with_du_stays_and_a_slip_is_still_put_right() {
        let m = lm();
        let lexicon = Lexicon::from_table(
            "命綱\tいのちづな\t14.7\tnoun\n絆\tずな\t15.0\tnoun\n\
             会津\tあいづ\t12.0\tpropn\n合図\tあいず\t11.5\tnoun\n\
             島津\tしまづ\t14.2\tpropn\n唐津\tからづ\t14.0\tpropn\n\
             訪れ\tおとずれ\t9.0\tverb\n訪れ\tおとづれ\t11.3\tverb\n",
        );
        let put = |k: &str| voicing_with(k, &m, Some(&lexicon), VOICING_FIX);
        for right in [
            "いのちづな",
            "あいづ",
            "しまづが",
            "きめづらい",
            "すすめづらく",
        ] {
            assert_eq!(put(right), None, "{right}");
        }
        for (typed, meant) in [
            ("おとづれる", "おとずれる"),
            ("わからづ", "わからず"),
            ("まづ", "まず"),
            ("つずく", "つづく"),
            ("きめずらい", "きめづらい"),
            ("みわけずらい", "みわけづらい"),
        ] {
            assert_eq!(put(typed).as_deref(), Some(meant), "{typed}");
        }
        for right in ["めずらしい", "きめずに", "ひきずらない", "いちずらしい"]
        {
            assert_eq!(put(right), None, "{right}");
        }
    }

    #[test]
    fn a_misspelling_the_dictionary_has_is_read_as_the_word() {
        let m = lm();
        let lexicon = Lexicon::from_table(
            "三日月\tみかずき\t15.6\tnoun\n三日月\tみかづき\t17.4\tnoun\n\
             雷\tいかずち\t12.6\tnoun\nいかずち\tいかずち\t19.1\tnoun\n\
             雷\tいかづち\t16.4\tnoun\n\
             縮む\tちじむ\t16.6\tverb\n縮む\tちぢむ\t14.3\tverb\n\
             縮まる\tちじまる\t16.8\tverb\n縮まる\tちぢまる\t14.5\tverb\n\
             差\tさ\t9.0\tnoun\nが\tが\t3.0\tparticle\nまで\tまで\t5.0\tparticle\n\
             知事\tちじ\t11.0\tnoun\n一時\tいちじ\t9.0\tnoun\n\
             間近\tまじか\t11.9\tnoun\n間近\tまぢか\t9.9\tnoun\n",
        );
        let put = |k: &str| voicing_with(k, &m, Some(&lexicon), VOICING_FIX);
        for (typed, meant) in [
            ("みかずき", "みかづき"),
            ("ちじむ", "ちぢむ"),
            ("さがちじまる", "さがちぢまる"),
        ] {
            assert_eq!(put(typed).as_deref(), Some(meant), "{typed}");
        }
        for typed in ["いかずち", "ちじまで", "いちじまで", "まじか", "ちじ"] {
            assert_eq!(put(typed), None, "{typed}");
        }
        assert_eq!(voicing("ちじむ", &m, VOICING_FIX), None);
    }

    #[test]
    fn a_letter_that_reads_as_no_kana_is_corrected() {
        let m = lm();
        // g for h, its neighbour: かいしゃ
        assert_eq!(correct("kaisga", Some(&m)).as_deref(), Some("かいしゃ"));
        // a swap (konnichiwa, read こんいちわ: nn is ん)
        assert_eq!(
            correct("konnihciwa", Some(&m)).as_deref(),
            Some("こんいちわ")
        );
        // a key too many
        assert_eq!(
            correct("konnichiwqa", Some(&m)).as_deref(),
            Some("こんいちわ")
        );
    }

    #[test]
    fn the_kana_model_picks_among_the_edits_that_read() {
        let m = lm();
        // more than one edit reads (たんご, m for its neighbour n, is the
        // cheapest; たまご, たみご ... a vowel left out): the kana model picks
        for (typed, meant, cheapest) in [
            ("tamgo", "たまご", "たんご"),
            ("kaimno", "かいもの", "かみの"),
            ("konbnwa", "こんばんわ", "こんんわ"),
            ("yasmi", "やすみ", "やあみ"),
        ] {
            assert_eq!(correct(typed, Some(&m)).as_deref(), Some(meant), "{typed}");
            assert_eq!(correct(typed, None).as_deref(), Some(cheapest), "{typed}");
        }
    }

    #[test]
    fn what_reads_is_left_alone() {
        let m = lm();
        assert_eq!(correct("kaisha", Some(&m)), None);
        // all of it reads (ありがつお): nothing to correct
        assert_eq!(correct("arigatuo", Some(&m)), None);
        assert_eq!(correct("", Some(&m)), None);
        assert_eq!(correct("Kaisga", Some(&m)).as_deref(), Some("かいしゃ"));
    }

    #[test]
    fn without_and_with_ease_is_not_hard_to_do() {
        let m = lm();
        for (typed, meant) in [
            ("むりせずらくに", None),
            ("なにもせずらくをする", None),
            ("むりせずらくなほう", None),
            ("みせずらくなる", Some("みせづらくなる")),
            ("きめずらい", Some("きめづらい")),
            ("わかりずらくて", Some("わかりづらくて")),
        ] {
            let sure = voicing(typed, &m, VOICING_SURE);
            assert_eq!(sure.as_deref(), meant, "{typed}");
        }
    }

    #[test]
    fn punctuation_and_digits_do_not_stop_a_correction() {
        let m = lm();
        let fix = |typed: &str| {
            correct_parts(typed, Some(&m), |p| {
                let letters: Vec<char> = p.chars().collect();
                reads(&letters)
                    .unwrap_or_default()
                    .replace('.', "。")
                    .replace(',', "、")
            })
        };
        assert_eq!(fix("kaisga.").as_deref(), Some("かいしゃ。"));
        assert_eq!(
            fix("asita,kaisga10ji").as_deref(),
            Some("あした、かいしゃ10じ")
        );
        assert_eq!(fix("kaisga,yasmi?").as_deref(), Some("かいしゃ、やすみ?"));
        assert_eq!(fix("kaisha,yasumi."), None);
        assert_eq!(
            fix("kin'youbi,kaisga").as_deref(),
            Some("きんようび、かいしゃ")
        );
        assert_eq!(fix("github,kaisga."), None);
    }

    #[test]
    fn a_lone_consonant_among_kana_is_a_stray_letter() {
        for slip in ["きてるkが", "しーとhじゃ", "はんだんしrと、"] {
            assert!(has_a_stray_letter(slip), "{slip}");
        }
        for fine in [
            "おkなにが",
            "commitのへんこう",
            "あk",
            "kあ",
            "いaう",
            "さいz1の",
            "pqって",
            "かいしゃ",
        ] {
            assert!(!has_a_stray_letter(fine), "{fine}");
        }
    }

    #[test]
    fn a_shift_released_a_key_late_after_capitals_is_put_right() {
        // issue #6
        for (typed, meant) in [
            ("IMENo", "IMEno"),
            ("PCWokatta", "PCwokatta"),
            ("IMENotsukaikata", "IMEnotsukaikata"),
            ("kyouhaIMENotsukaikatawo", "kyouhaIMEnotsukaikatawo"),
            ("AIGa", "AIga"),
            ("OKDesu", "OKdesu"),
            ("JRNishinihon", "JRnishinihon"),
            ("PCWokattaIMENo", "PCwokattaIMEno"),
            // starting with no particle, or spelling a word
            ("AIDake", "AIdake"),
            ("PCMade", "PCmade"),
            ("IMENara", "IMEnara"),
            ("IMEDemo", "IMEdemo"),
            // a word that reads as kana too: only another reading offered
            ("IMENote", "IMEnote"),
            ("DOMNode", "DOMnode"),
            ("AIToken", "AItoken"),
        ] {
            assert_eq!(shift_slips(typed).as_deref(), Some(meant), "{typed}");
        }
        for typed in [
            // typed as meant: an acronym, then romaji
            "IMEno",
            "APIno",
            "NHKno",
            "USBni",
            "CNNno",
            "IMENO",
            "kaisha",
            // a word that reads as no kana
            "GPTWorks",
            "PDFViewer",
            "NSNotification",
            "HTMLElement",
            "IOError",
            "USBHub",
            // one capital before: a word's (Wo), not an acronym's
            "AWokatta",
        ] {
            assert_eq!(shift_slips(typed), None, "{typed}");
        }
    }

    #[test]
    fn zu_and_du_as_the_kana_model_reads_them() {
        let m = lm();
        let fix = |k: &str| voicing(k, &m, VOICING_FIX);
        for (typed, meant) in [
            ("つずく", "つづく"),
            ("つずけてください", "つづけてください"),
            ("かたずける", "かたづける"),
            ("みかずき", "みかづき"),
            ("こずつみ", "こづつみ"),
            ("もとずく", "もとづく"),
            ("おこずかい", "おこづかい"),
            ("わかりずらい", "わかりづらい"),
            ("みづ", "みず"),
            ("づっと", "ずっと"),
            ("おとづれる", "おとずれる"),
        ] {
            assert_eq!(fix(typed).as_deref(), Some(meant), "{typed}");
        }
        // spelled right, or both in use
        for k in [
            "つづく",
            "みず",
            "ずっと",
            "すこしずつ",
            "きずな",
            "わずか",
            "いなずま",
            "きずく",
            "つまずく",
            "ひざまずく",
            "きずつく",
            "ちず",
            "じめん",
            "まぢか",
            "はなぢ",
            "かんじ",
        ] {
            assert_eq!(fix(k), None, "{k}");
        }
        // short of it, offered: 気づく as well as 築く
        assert_eq!(
            voicing("きずく", &m, VOICING_OFFER).as_deref(),
            Some("きづく")
        );
        assert_eq!(
            voicing("よこずな", &m, VOICING_OFFER).as_deref(),
            Some("よこづな")
        );
        assert_eq!(voicing("かな", &m, VOICING_OFFER), None);
    }
}
