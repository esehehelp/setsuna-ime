//! Candidate ordering, post-processing, local generators, and mixed-input list assembly.

use chrono::Local;

use crate::config::SymbolWidth;
use crate::engine_client::EngineResult;

use super::state::{AltList, ALT_EARLY, ALT_MAX, NO_LEXICON_MARGIN};
use super::EngineBridge;

/// The IME's order of the engine's candidates (`lexicon` as the bridge
/// has it; public for evaluations): those that spell the
/// reading out first, by their scores
/// and, below the first of them, their lexicon costs taken
/// off (`[lexicon]`, which also adds its own conversions and drops those far
/// above the cheapest), then those that do not, in the
/// engine's order and scored no higher than the others. A candidate that
/// does not has lost a char or put a kana out of place (ゼロプラモデル for
/// ぜろせんぷらもでる): never the gold over wiki_fresh_v2 and AJIMEE.
pub fn order_candidates(lexicon: Option<&crate::lexicon::Lexicon>, result: &mut EngineResult) {
    order_candidates_with(lexicon, result, Order::Whole, Mend::AsTyped);
}

/// An engine's candidate the model scores no more than this (nats) below its
/// best stays in the list, whatever the lexicon makes of it: the lexicon
/// costs 80 for はちじゅう as chars it cannot read, and a name or a kanji
/// numeral in more pieces, so what the model held level with its first went
/// (一万円札を五枚 beside 1万円札を5枚, 100回 beside 百回, 藩校明新館). Answers
/// dropped from Diphylleia-v1.1-flash's candidates (with Primula-v1.1): 83
/// to 53 of the standard sets' 5,935 and 17 to 3 of 3,000 readings of a word
/// or two, the lists 9.9 candidates to 10.3 and 9.6 to 9.6; of
/// Cymbidium-v1.3's, 46 to 28 and 5 to 0. At 3 the short readings gain
/// nothing more and get は約 for はやく; what the lexicon is to drop (だ際 for
/// ださい, 続当 for ぞくとう) lies 4 to 12 below.
const NEAR_TOP: f32 = 2.0;

const BROKEN_GAP: f32 = 8.0;
const BROKEN_WITHIN: f32 = 1.5;
const KATAKANA_OVER: f32 = 3.5;
const KATAKANA_WORTH: f32 = 0.4;
const KATAKANA_WITHIN: f32 = 6.0;
const KATAKANA_WORD: usize = 3;
const KATAKANA_WORD_OVER: f32 = 3.0;
const KATAKANA_WORD_WORTH: f32 = 0.8;
const OKURI: usize = 3;
const OKURI_WITHIN: f32 = 3.0;
const OKURI_OVER: f32 = 1.0;
const OKURI_OVER_COMPOUND: f32 = 3.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum After {
    Verb,
    Adjective,
    Stem,
    Noun,
    Te,
    De,
}

struct Ending {
    kana: &'static str,
    after: After,
    over: f32,
    within: f32,
}

const fn ending(kana: &'static str, after: After, over: f32, within: f32) -> Ending {
    Ending {
        kana,
        after,
        over,
        within,
    }
}

const ENDINGS: &[Ending] = &[
    ending("とく", After::Te, 1.5, 7.5),
    ending("どく", After::De, 5.0, 7.5),
    ending("とこう", After::Te, 1.0, 7.5),
    ending("どこう", After::De, 1.0, 7.5),
    ending("てんの", After::Te, 0.3, 7.5),
    ending("でんの", After::De, 0.3, 7.5),
    ending("やね", After::Noun, 1.5, 5.0),
    ending("しか", After::Noun, 1.0, 5.0),
    ending("かな", After::Noun, 1.4, 5.0),
    ending("だね", After::Noun, 0.3, 5.0),
    ending("だな", After::Noun, 0.3, 5.0),
    ending("だけ", After::Noun, 0.3, 5.0),
    ending("より", After::Noun, 0.3, 5.0),
    ending("なの", After::Noun, 0.3, 5.0),
    ending("から", After::Adjective, -1.0, 4.5),
    ending("かも", After::Adjective, -2.0, 4.5),
    ending("し", After::Adjective, -1.1, 4.5),
    ending("と", After::Adjective, -1.0, 4.5),
    ending("か", After::Adjective, -2.0, 5.5),
    ending("ね", After::Adjective, 0.3, 5.0),
    ending("すぎ", After::Stem, -0.5, 4.5),
    ending("ね", After::Verb, 0.3, 7.5),
    ending("か", After::Verb, 0.3, 7.5),
    ending("よ", After::Verb, 0.3, 7.5),
    ending("だし", After::Noun, -2.0, 5.0),
    ending("すら", After::Noun, -2.0, 5.0),
    ending("さえ", After::Noun, -2.0, 5.0),
    ending("だわ", After::Noun, -2.0, 5.0),
    ending("やん", After::Noun, 0.3, 5.0),
    ending("たび", After::Verb, 3.0, 5.0),
    ending("もん", After::Verb, 0.3, 5.0),
    ending("ねん", After::Verb, 8.0, 5.0),
    ending("っけ", After::Verb, 0.3, 5.0),
    ending("し", After::Verb, 0.3, 5.0),
    ending("やん", After::Verb, 0.3, 5.0),
    ending("わけ", After::Verb, 0.3, 5.0),
    ending("もん", After::Adjective, 0.3, 5.0),
    ending("ねん", After::Adjective, 8.0, 5.0),
    ending("やん", After::Adjective, 0.3, 5.0),
    ending("わけ", After::Adjective, 0.3, 5.0),
];
const AFTER_TOKU: &[&str] = &["", "から", "けど", "ので", "か", "ね", "よ", "わ"];
const TE_STEMS: &str = "っいしえけせてねへめれげぜでべぺきちにみりぎじび見出寝着来得";

const AFTER_A_NEGATIVE: &[&str] = &[
    "かった",
    "から",
    "けど",
    "って",
    "ので",
    "し",
    "の",
    "よ",
    "わ",
    "な",
    "と",
    "",
];
const NEGATIVE_STEMS: &str =
    "あかがさざただなはばぱまやらわえけげせぜてでねへべぺめれいきぎしじちぢにびみり";
const ONE_KANA_STEMS: &str = "見出来寝着";
const NEGATIVE_WITHIN: f32 = 7.5;
const NEGATIVE_OVER: f32 = 1.0;
const NEGATIVE_IN_KANA_OVER: f32 = -3.0;
const NEEDLESS_OVER: f32 = 3.0;
const IN_KANJI_WITHIN: f32 = 4.0;
const KANA_NEGATIVES: &[&str] = &["いらん", "くれん"];

const SLIP_GAP: f64 = 8.0;
const SLIP_WORTH: f32 = 5.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mend {
    Never,
    AsTyped,
    Slip,
}

fn repaired(
    candidates: &[String],
    top: usize,
    order: &[usize],
    costs: &[Option<f32>],
    model: &[f32],
) -> Option<usize> {
    let dear = costs.get(top).copied().flatten()?;
    let at_top = *model.get(top)?;
    order
        .iter()
        .copied()
        .filter(|&i| i != top && i < model.len() && at_top - model[i] <= BROKEN_WITHIN)
        .filter(|&i| costs[i].is_some_and(|c| dear - c >= BROKEN_GAP))
        .filter(|&i| !crate::postprocess::flips_script(&candidates[i]))
        .max_by(|&a, &b| model[a].total_cmp(&model[b]))
}

fn in_katakana(text: &str) -> bool {
    let mut run = 0;
    text.chars().any(|c| {
        run = match c {
            'ァ'..='ヺ' => run + 1,
            'ー' if run > 0 => run + 1,
            _ => 0,
        };
        run >= 2
    })
}

fn kanji_in(text: &str) -> usize {
    text.chars()
        .filter(|&c| crate::reading_align::is_kanji(c))
        .count()
}

fn kanji_for_katakana(candidates: &[String], top: usize, i: usize, model: &[f32]) -> bool {
    i != top
        && model[top] - model[i] <= KATAKANA_WITHIN
        && !in_katakana(&candidates[i])
        && kanji_in(&candidates[i]) > kanji_in(&candidates[top])
}

fn needless_katakana(
    candidates: &[String],
    top: usize,
    order: &[usize],
    costs: &[Option<f32>],
    model: &[f32],
) -> Option<usize> {
    let dear = costs.get(top).copied().flatten()?;
    if top >= model.len() || !in_katakana(&candidates[top]) {
        return None;
    }
    order
        .iter()
        .copied()
        .filter(|&i| i < model.len() && kanji_for_katakana(candidates, top, i, model))
        .filter(|&i| {
            costs[i].is_some_and(|c| {
                dear - c >= KATAKANA_OVER && model[top] - model[i] <= KATAKANA_WORTH * (dear - c)
            })
        })
        .max_by(|&a, &b| model[a].total_cmp(&model[b]))
}

fn needless_katakana_word(
    lexicon: &crate::lexicon::Lexicon,
    candidates: &[String],
    top: usize,
    order: &[usize],
    model: &[f32],
) -> Option<usize> {
    if top >= model.len() || !in_katakana(&candidates[top]) {
        return None;
    }
    let katakana = |c: &char| matches!(c, 'ァ'..='ヺ' | 'ー');
    let shown: Vec<char> = candidates[top].chars().collect();
    let word = |text: &[char], kana: &str| {
        let text: String = text.iter().collect();
        lexicon
            .get(&text)
            .into_iter()
            .filter(|e| e.reading == kana)
            .map(|e| e.cost)
            .min_by(f32::total_cmp)
    };
    order
        .iter()
        .copied()
        .filter(|&i| i < model.len() && kanji_for_katakana(candidates, top, i, model))
        .filter(|&i| {
            let other: Vec<char> = candidates[i].chars().collect();
            let same = |(a, b): &(&char, &char)| a == b;
            let from = shown.iter().zip(&other).take_while(same).count();
            let (a, b) = (&shown[from..], &other[from..]);
            let after = a.iter().rev().zip(b.iter().rev()).take_while(same).count();
            let (a, b) = (&a[..a.len() - after], &b[..b.len() - after]);
            if a.len() < KATAKANA_WORD
                || !a.iter().all(katakana)
                || shown[..from].last().is_some_and(katakana)
                || shown.get(from + a.len()).is_some_and(katakana)
            {
                return false;
            }
            let kana: String = a
                .iter()
                .map(|&c| crate::reading_align::to_hira(c))
                .collect();
            let (Some(dear), Some(cheap)) = (word(a, &kana), word(b, &kana)) else {
                return false;
            };
            dear - cheap >= KATAKANA_WORD_OVER
                && model[top] - model[i] <= KATAKANA_WORD_WORTH * (dear - cheap)
        })
        .max_by(|&a, &b| model[a].total_cmp(&model[b]))
}

fn over_without_its_kana(
    candidates: &[String],
    top: usize,
    i: usize,
    model: &[f32],
) -> Option<f32> {
    let (short, full) = (&candidates[top], &candidates[i]);
    if i == top
        || model[top] - model[i] > OKURI_WITHIN
        || !(1..=OKURI * 'あ'.len_utf8()).contains(&full.len().wrapping_sub(short.len()))
    {
        return None;
    }
    let kanji = |c: &char| crate::reading_align::is_kanji(*c);
    let (s, f): (Vec<char>, Vec<char>) = (short.chars().collect(), full.chars().collect());
    let more = f.len().checked_sub(s.len()).filter(|&n| n > 0)?;
    let same = s.iter().zip(&f).take_while(|(a, b)| a == b).count();
    let at = (1..=same).rev().find(|&at| {
        kanji(&s[at - 1])
            && !s.get(at).is_some_and(kanji)
            && f[at..at + more].iter().all(|c| matches!(c, 'ぁ'..='ん'))
            && f[at + more..] == s[at..]
    })?;
    let compound = s[..at].iter().rev().take_while(|c| kanji(c)).count() > 1;
    Some(if compound {
        OKURI_OVER_COMPOUND
    } else {
        OKURI_OVER
    })
}

fn with_its_kana(
    candidates: &[String],
    top: usize,
    order: &[usize],
    costs: &[Option<f32>],
    model: &[f32],
) -> Option<usize> {
    let dear = costs.get(top).copied().flatten()?;
    if top >= model.len() {
        return None;
    }
    order
        .iter()
        .copied()
        .filter(|&i| i < model.len())
        .filter(|&i| {
            over_without_its_kana(candidates, top, i, model)
                .is_some_and(|over| costs[i].is_some_and(|c| dear - c >= over))
        })
        .max_by(|&a, &b| model[a].total_cmp(&model[b]))
}

fn said_ending(text: &str) -> Option<(&'static Ending, &str)> {
    let said = text.trim_end_matches(|c: char| !c.is_alphanumeric());
    let follows = |e: &Ending, word: &str| {
        let last = word.chars().next_back();
        let verb =
            last.is_some_and(|c| "うくぐすつぬぶむる".contains(c)) && word.chars().nth(1).is_some();
        match e.after {
            After::Verb => verb,
            After::Adjective => {
                last == Some('い') && word.chars().nth(1).is_some() && !word.ends_with("だい")
            }
            After::Stem => last.is_some_and(crate::reading_align::is_kanji),
            After::Noun => {
                verb || last
                    .is_some_and(|c| crate::reading_align::is_kanji(c) || matches!(c, 'ァ'..='ー'))
            }
            After::Te => last.is_some_and(|c| TE_STEMS.contains(c)),
            After::De => last.is_some_and(|c| "んい".contains(c)),
        }
    };
    ENDINGS.iter().find_map(|e| {
        let more = if e.kana.ends_with('く') {
            AFTER_TOKU
        } else {
            &AFTER_TOKU[..1]
        };
        more.iter().find_map(|more| {
            let word = said.strip_suffix(more)?.strip_suffix(e.kana)?;
            follows(e, word).then(|| (e, &said[word.len()..]))
        })
    })
}

fn ends_as_said(candidates: &[String], top: usize, i: usize, model: &[f32]) -> bool {
    let shown = candidates[top].trim_end_matches(|c: char| !c.is_alphanumeric());
    i != top
        && (kanji_in(&candidates[i]) > 0 || in_katakana(&candidates[i]))
        && said_ending(&candidates[i])
            .is_some_and(|(e, said)| model[top] - model[i] <= e.within && !shown.ends_with(said))
}

fn with_its_ending(
    candidates: &[String],
    top: usize,
    order: &[usize],
    costs: &[Option<f32>],
    model: &[f32],
) -> Option<usize> {
    let at_top = costs.get(top).copied().flatten()?;
    if top >= model.len() {
        return None;
    }
    order
        .iter()
        .copied()
        .filter(|&i| i < model.len() && ends_as_said(candidates, top, i, model))
        .max_by(|&a, &b| model[a].total_cmp(&model[b]))
        .filter(|&i| {
            let over = said_ending(&candidates[i]).map_or(0.0, |(e, _)| e.over);
            costs[i].is_some_and(|c| c <= at_top + over)
        })
}

fn negative_said(text: &str) -> Option<(&str, &'static str)> {
    let said = text.trim_end_matches(|c: char| !c.is_alphanumeric());
    AFTER_A_NEGATIVE.iter().find_map(|more| {
        let word = said.strip_suffix(more)?;
        word.ends_with('ん').then_some((word, *more))
    })
}

fn is_cut_before_de(lex: &crate::lexicon::Lexicon, text: &str) -> bool {
    let last = negative_said(text)
        .and_then(|(word, _)| word.char_indices().nth_back(1).map(|(i, _)| &word[i..]));
    last.is_some_and(|w| {
        w.starts_with(crate::reading_align::is_kanji)
            && lex.is_of_class(w, "verbda")
            && !lex.is_of_class(w, "verb")
    })
}

fn negative_in<'a>(lex: &crate::lexicon::Lexicon, text: &'a str) -> Option<&'a str> {
    let (word, _) = negative_said(text)?;
    let from = |n: usize| {
        word.char_indices()
            .rev()
            .nth(n - 1)
            .map(|(i, _)| &word[i..])
    };
    let verb = |n: usize| from(n).filter(|w| lex.is_of_class(w, "verb"));
    match word.chars().rev().nth(1)? {
        c if ONE_KANA_STEMS.contains(c) => verb(2),
        c if NEGATIVE_STEMS.contains(c) => {
            let verbs = || (3..=6).filter_map(verb);
            verbs().find(|w| kanji_in(w) > 0).or_else(|| verbs().next())
        }
        _ => None,
    }
}

fn with_its_negative(
    lex: &crate::lexicon::Lexicon,
    candidates: &[String],
    top: usize,
    order: &[usize],
    costs: &[Option<f32>],
    model: &[f32],
) -> Option<usize> {
    let at_top = costs.get(top).copied().flatten().unwrap_or(f32::MAX);
    let some = order
        .iter()
        .any(|&i| negative_said(&candidates[i]).is_some());
    if !some || negative_in(lex, &candidates[top]).is_some() {
        return None;
    }
    let cut = is_cut_before_de(lex, &candidates[top]);
    let typing = lex.ends_in_a_loanword_begun(&candidates[top]);
    let near = |i: usize| i != top && i < model.len() && model[top] - model[i] <= NEGATIVE_WITHIN;
    let said: Vec<(usize, &str, f32)> = order
        .iter()
        .copied()
        .filter(|&i| near(i))
        .filter_map(|i| Some((i, negative_in(lex, &candidates[i])?, costs[i]?)))
        .collect();
    let &(first, verb, _) = said
        .iter()
        .filter(|(i, verb, cost)| {
            let needless = verb.ends_with("いらん")
                && negative_said(&candidates[*i])
                    .is_some_and(|(_, more)| !["の", "と", "から"].contains(&more));
            if typing && !needless {
                return false;
            }
            let over = match kanji_in(verb) {
                _ if needless || cut => NEEDLESS_OVER,
                0 => NEGATIVE_IN_KANA_OVER,
                _ => NEGATIVE_OVER,
            };
            *cost <= at_top + over
        })
        .max_by(|a, b| model[a.0].total_cmp(&model[b.0]))?;
    if kanji_in(verb) > 0 || KANA_NEGATIVES.iter().any(|v| verb.ends_with(v)) {
        return Some(first);
    }
    let worth = |&(i, _, cost): &(usize, &str, f32)| model[i] - cost / 2.0;
    said.iter()
        .filter(|(i, verb, _)| kanji_in(verb) > 0 && model[first] - model[*i] <= IN_KANJI_WITHIN)
        .max_by(|a, b| worth(a).total_cmp(&worth(b)))
        .map(|(i, _, _)| *i)
        .or(Some(first))
}

pub(super) fn casual_ends(reading: &str) -> usize {
    reading
        .match_indices("っす")
        .filter(|&(i, _)| !reading[..i].ends_with(['ま', 'で']))
        .count()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Order {
    Quick,
    Whole,
    Segment,
}

/// `order_candidates`, with the lexicon's costs and conversions
/// (`lexicon_costs`) or without them: the same first candidate either way
/// (the lexicon's step keeps the one before it first), the others in the
/// engine's order and none added or dropped. The lexicon's part is most of
/// the ordering's time (3 ms of a reading of 20 to 30 kana, 8 to 19 of a
/// longer one), which a live conversion's preview, showing the first only,
/// need not wait for.
pub(super) fn order_candidates_with(
    lexicon: Option<&crate::lexicon::Lexicon>,
    result: &mut EngineResult,
    mode: Order,
    mend: Mend,
) {
    use unicode_normalization::UnicodeNormalization;
    // the lexicon that judges the engine's candidates: not a partial one,
    // whose missing words are no slips (Lexicon::partial)
    let ranking = lexicon.filter(|l| !l.partial());
    if ranking.is_none() || mode == Order::Segment {
        drop_far_below_top(result);
    }
    let mut n = result.candidates.len();
    let reading: Vec<char> = result.reading.nfkc().collect();
    let words_wanted = ranking.is_some()
        && mode != Order::Quick
        && reading.len() <= crate::lexicon::WORD_READING
        && result.scores.len() == n;
    if n == 0 || n < 2 && !words_wanted {
        return;
    }
    // the reading corrector's reading, when it changed the one typed: its
    // candidates spell that one out, and the lexicon costs them by it
    let corrected: Option<Vec<char>> = result
        .corrected_reading
        .as_ref()
        .filter(|r| casual_ends(r) >= casual_ends(&result.reading))
        .map(|r| r.nfkc().collect());
    let (mut order, mut rest): (Vec<usize>, Vec<usize>) = (0..n).partition(|&i| {
        let c = &result.candidates[i];
        crate::reading_align::spells_out(c, &reading)
            || corrected
                .as_ref()
                .is_some_and(|r| crate::reading_align::spells_out(c, r))
    });
    if order.is_empty() {
        std::mem::swap(&mut order, &mut rest);
    }
    let scored = result.scores.len() == n;
    // numbers in digits and in kanji in one candidate (postprocess::mixes_numerals)
    let mixed: Vec<bool> = result
        .candidates
        .iter()
        .map(|c| scored && crate::postprocess::mixes_numerals(c))
        .collect();
    let any_mixed = mixed.iter().any(|&m| m);
    if rest.is_empty() && !any_mixed && !(scored && ranking.is_some()) {
        return;
    }
    let mut scores = result.scores.clone();
    for (s, &m) in scores.iter_mut().zip(&mixed) {
        if m {
            *s -= crate::postprocess::MIXED_NUMERALS;
        }
    }
    if any_mixed {
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    }
    let r: String = reading.iter().collect();
    let fixed: Option<String> = corrected.as_ref().map(|r| r.iter().collect());
    let judge = |lex: &crate::lexicon::Lexicon, c: &str| {
        let c: String = c.nfkc().collect();
        lex.judged(&c, &r)
            .or_else(|| fixed.as_deref().and_then(|f| lex.judged(&c, f)))
    };
    let of_the_fixed = |lex: &crate::lexicon::Lexicon, c: &str| {
        let c: String = c.nfkc().collect();
        lex.cost_and_shape(&c, &r).is_none()
    };
    let alike = |lex: &crate::lexicon::Lexicon, candidates: &[String], top: usize| -> Vec<bool> {
        if mend == Mend::Slip || fixed.is_none() {
            return vec![true; candidates.len()];
        }
        let of_top = of_the_fixed(lex, &candidates[top]);
        candidates
            .iter()
            .map(|c| of_the_fixed(lex, c) == of_top)
            .collect()
    };
    if let (Some(lex), true) = (
        ranking.filter(|_| mode == Order::Quick && mend != Mend::Never && scored),
        order.len() > 1,
    ) {
        let top = order[0];
        let katakana = in_katakana(&result.candidates[top]);
        let negative = negative_said(&r).is_some();
        let near = |i: usize| {
            result.scores[top] - result.scores[i] <= BROKEN_WITHIN
                || negative && result.scores[top] - result.scores[i] <= NEGATIVE_WITHIN
                || katakana && kanji_for_katakana(&result.candidates, top, i, &result.scores)
                || ends_as_said(&result.candidates, top, i, &result.scores)
                || over_without_its_kana(&result.candidates, top, i, &result.scores).is_some()
        };
        if order[1..].iter().any(|&i| near(i)) {
            let mut costs: Vec<Option<f32>> = vec![None; n];
            let alike = alike(lex, &result.candidates, top);
            for &i in order.iter().filter(|&&i| i == top || near(i) && alike[i]) {
                costs[i] = judge(lex, &result.candidates[i]).map(|j| j.0);
            }
            let (list, scored) = (&result.candidates, &result.scores);
            if let Some(t) = with_its_ending(list, top, &order, &costs, scored)
                .or_else(|| with_its_negative(lex, list, top, &order, &costs, scored))
                .or_else(|| repaired(list, top, &order, &costs, scored))
                .or_else(|| needless_katakana(list, top, &order, &costs, scored))
                .or_else(|| needless_katakana_word(lex, list, top, &order, scored))
                .or_else(|| with_its_kana(list, top, &order, &costs, scored))
            {
                order.retain(|&i| i != t);
                scores[t] = order.iter().map(|&i| scores[i]).fold(scores[t], f32::max);
                order.insert(0, t);
            }
        }
    }
    if let (Some(lex), true) = (ranking.filter(|_| mode != Order::Quick), scored) {
        // the model's top as ordered so far stays first: the lexicon's costs
        // read no context, and putting their cheapest first lost more than
        // it won (Cymbidium-v1.1-xsmall's top 20, EM1: AJIMEE v2-fix2 77.9
        // -> 74.8, its homophones 77.1 -> 73.7, probe_v6's 83.3 -> 75.0;
        // wiki_fresh_v4 82.3 -> 83.2). What the lexicon adds and orders below
        // it put more golds in the first 20 (AJIMEE 87.9 -> 91.2, its proper
        // nouns 78.3 -> 83.3) either way.
        let model_top = order.first().copied();
        let short = r.chars().count() <= crate::lexicon::WORD_READING;
        if short || mode == Order::Whole {
            lex.reading_words(&r);
        }
        let judged: Vec<Option<(f32, usize, usize, f32)>> =
            result.candidates.iter().map(|c| judge(lex, c)).collect();
        let mut costs: Vec<Option<f32>> = judged.iter().map(|j| j.map(|j| j.0)).collect();
        let mut shapes: Vec<Option<(usize, usize)>> =
            judged.iter().map(|j| j.map(|j| (j.1, j.2))).collect();
        let cheapest = costs.iter().flatten().fold(f32::INFINITY, |a, &b| a.min(b));
        let near = cheapest + crate::lexicon::PIECES_OVER;
        let first = model_top.and_then(|t| shapes[t]);
        let plain = |shape: Option<(usize, usize)>, c: Option<f32>| {
            let (Some((m, mb)), Some((p, b))) = (first, shape) else {
                return true;
            };
            let m = m.max(1);
            (p <= m || m > 1 && p == m + 1 && c.is_some_and(|c| c <= near)) && (mb > 0 || b == 0)
        };
        // the lexicon's own conversions the engine missed (大島村 for
        // おおしまむら, where it gave おおしま村) and the homophones
        // of its words (検収担当者 for 研修担当者), those no more than
        // `ADDED_OVER` dearer than the engine's cheapest candidate,
        // scored `ADDED_BELOW` under its top: the lexicon's cost places
        // them
        let top = result.scores[0];
        let kanji = |c: &str| c.chars().any(crate::reading_align::is_kanji);
        let latin = |c: &str| c.chars().any(|c| c.is_ascii_alphabetic());
        let shown: Option<String> = model_top.map(|t| result.candidates[t].nfkc().collect());
        let (conversions, over) = if mode != Order::Whole {
            (Vec::new(), 0.0)
        } else if !short {
            let found = lex.convert(&r, crate::lexicon::CONVERSIONS);
            (found, crate::lexicon::ADDED_OVER)
        } else if r.chars().count() > crate::lexicon::ONE_WORD_READING && !latin(&r) {
            let mut found = lex.convert(&r, crate::lexicon::CONVERSIONS);
            found.retain(|(s, _)| {
                kanji(s)
                    && !latin(s)
                    && shown
                        .as_ref()
                        .is_some_and(|t| lex.spells_a_word_otherwise(t, s))
            });
            (found, crate::lexicon::SPELLED_OVER)
        } else {
            (Vec::new(), 0.0)
        };
        for (surface, cost) in conversions {
            if cost > cheapest + over
                || result
                    .candidates
                    .iter()
                    .any(|c| c.nfkc().eq(surface.chars()))
            {
                continue;
            }
            let shape = lex.cost_and_shape(&surface, &r).map(|(_, p, b)| (p, b));
            if !plain(shape, Some(cost)) {
                continue;
            }
            order.push(result.candidates.len());
            result.candidates.push(surface);
            scores.push(top - crate::lexicon::ADDED_BELOW);
            costs.push(Some(cost));
            shapes.push(shape);
            if result.reading_pos.len() == n {
                result.reading_pos.push(Vec::new());
            }
            n += 1;
        }
        let words_from = result.candidates.len();
        let mut found: Vec<usize> = Vec::new();
        let of_one_word = r.chars().count() <= crate::lexicon::ONE_WORD_READING;
        if short {
            for (surface, cost, placed) in lex.convert_words(&r, crate::lexicon::WORD_CONVERSIONS) {
                let counted = after_a_number(lex, &surface, &r);
                let more = counted.map_or(0.0, AfterANumber::costs_more);
                let above = cost + more - cheapest;
                let usual = || {
                    surface.chars().all(crate::reading_align::is_kanji)
                        || lex.get(&surface).iter().any(|e| e.reading == r)
                        || shown
                            .as_ref()
                            .is_some_and(|t| lex.spells_a_word_otherwise(t, &surface))
                };
                if above > crate::lexicon::WORDS_OVER
                    || above > crate::lexicon::PHRASES_OVER && !of_one_word && !usual()
                {
                    continue;
                }
                if let Some(i) = result
                    .candidates
                    .iter()
                    .position(|c| c.nfkc().eq(surface.chars()))
                {
                    found.push(i);
                    continue;
                }
                let shape = lex.cost_and_shape(&surface, &r).map(|(_, p, b)| (p, b));
                if let (Some((most, _)), Some((pieces, _)), true) = (first, shape, of_one_word) {
                    if pieces > most.max(1) {
                        continue;
                    }
                }
                result.candidates.push(surface);
                let below = match counted {
                    Some(AfterANumber::Counter) => COUNTER_BELOW,
                    _ => crate::lexicon::ADDED_BELOW,
                };
                scores.push(top - below - crate::lexicon::WEIGHT * (placed - cost));
                costs.push(Some(cost));
                shapes.push(shape);
                if result.reading_pos.len() == n {
                    result.reading_pos.push(Vec::new());
                }
                order.push(n);
                n += 1;
            }
        }
        if mode == Order::Whole {
            for (i, judged) in judged.iter().enumerate().skip(1) {
                let kanji = |c: &str| c.nfkc().any(crate::reading_align::is_kanji);
                if let (Some(cost), Some(j)) = (&mut costs[i], judged) {
                    if Some(i) != model_top && kanji(&result.candidates[i]) {
                        *cost += j.3;
                    }
                }
            }
        }
        for (i, cost) in costs.iter_mut().enumerate() {
            if let (Some(cost), false) = (cost, Some(i) == model_top) {
                *cost += after_a_number(lex, &result.candidates[i], &r)
                    .map_or(0.0, AfterANumber::costs_more);
            }
        }
        let best = costs.iter().flatten().fold(f32::INFINITY, |a, &b| a.min(b));
        if best.is_finite() {
            let worst = best + crate::lexicon::MARGIN;
            let near = result.scores.iter().copied().fold(f32::MIN, f32::max) - NEAR_TOP;
            // the engine's top stays whatever it costs, and so does a
            // one-char word of a reading of a kana or two (`char_words`)
            let chars: Vec<String> = lex.char_words(&r).into_iter().map(|(w, _)| w).collect();
            let said = model_top.and_then(|t| {
                let (list, scored) = (&result.candidates, &result.scores);
                with_its_ending(list, t, &order, &costs, scored)
                    .or_else(|| with_its_negative(lex, list, t, &order, &costs, scored))
            });
            let keep = |i: &usize| {
                *i == 0
                    || Some(*i) == model_top
                    || Some(*i) == said
                    || *i >= words_from
                    || result.scores.get(*i).is_some_and(|&s| s >= near)
                    || found.contains(i)
                    || costs[*i].is_some_and(|c| c <= worst) && plain(shapes[*i], costs[*i])
                    || chars
                        .iter()
                        .any(|w| result.candidates[*i].nfkc().eq(w.chars()))
            };
            order.retain(keep);
            rest.retain(keep);
            if order.is_empty() {
                std::mem::swap(&mut order, &mut rest);
            }
            for (i, c) in costs.iter().enumerate() {
                scores[i] -= crate::lexicon::WEIGHT * c.unwrap_or(worst);
            }
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            let first = model_top.map(|t| {
                let alike = alike(lex, &result.candidates, t);
                let costs: Vec<Option<f32>> = costs
                    .iter()
                    .zip(&alike)
                    .map(|(c, &a)| c.filter(|_| a))
                    .collect();
                let (list, scored) = (&result.candidates, &result.scores);
                (mend != Mend::Never)
                    .then(|| {
                        with_its_ending(list, t, &order, &costs, scored)
                            .or_else(|| with_its_negative(lex, list, t, &order, &costs, scored))
                            .or_else(|| repaired(list, t, &order, &costs, scored))
                            .or_else(|| needless_katakana(list, t, &order, &costs, scored))
                            .or_else(|| needless_katakana_word(lex, list, t, &order, scored))
                            .or_else(|| with_its_kana(list, t, &order, &costs, scored))
                            .or_else(|| counter_for_kana(lex, list, t, &order, &r))
                    })
                    .flatten()
                    .unwrap_or(t)
            });
            if let Some(pos) = first.and_then(|t| order.iter().position(|&i| i == t)) {
                let t = order.remove(pos);
                scores[t] = order.iter().map(|&i| scores[i]).fold(scores[t], f32::max);
                order.insert(0, t);
            }
        }
    }
    if scored {
        let floor = order
            .iter()
            .map(|&i| scores[i])
            .fold(f32::INFINITY, f32::min);
        for &i in &rest {
            scores[i] = scores[i].min(floor);
        }
    }
    order.extend(rest);
    fn permute<T>(v: &mut Vec<T>, order: &[usize]) {
        let mut old: Vec<Option<T>> = std::mem::take(v).into_iter().map(Some).collect();
        *v = order.iter().map(|&i| old[i].take().unwrap()).collect();
    }
    permute(&mut result.candidates, &order);
    if result.reading_pos.len() == n {
        permute(&mut result.reading_pos, &order);
    }
    if scored {
        result.scores = order.iter().map(|&i| scores[i]).collect();
    }
}

const COUNTER_BELOW: f32 = 4.0;

#[derive(Clone, Copy)]
enum AfterANumber {
    Counter,
    Noun,
    Other,
}

impl AfterANumber {
    fn costs_more(self) -> f32 {
        match self {
            AfterANumber::Counter => 0.0,
            AfterANumber::Noun => 4.0,
            AfterANumber::Other => 10.0,
        }
    }
}

fn past_the_number(text: &str) -> Option<&str> {
    let last = text.rfind(|c: char| c.is_ascii_digit())?;
    Some(&text[last + 1..])
}

fn after_a_number(
    lex: &crate::lexicon::Lexicon,
    text: &str,
    reading: &str,
) -> Option<AfterANumber> {
    let said = past_the_number(reading)?;
    let text: String = unicode_normalization::UnicodeNormalization::nfkc(text).collect();
    let word = past_the_number(&text)?;
    if !word.chars().any(crate::reading_align::is_kanji) {
        return None;
    }
    let entries = lex.get(word);
    if entries.is_empty() {
        let split = word.starts_with(|c: char| matches!(c, 'ぁ'..='ゖ'));
        return (split && lex.counts_things(said)).then_some(AfterANumber::Other);
    }
    entries
        .iter()
        .filter(|e| e.reading == said)
        .map(|e| match crate::lexicon::class_name(e.class) {
            "suff" => AfterANumber::Counter,
            "noun" | "adjn" | "pref" => AfterANumber::Noun,
            _ => AfterANumber::Other,
        })
        .min_by(|a, b| a.costs_more().total_cmp(&b.costs_more()))
}

fn counter_for_kana(
    lex: &crate::lexicon::Lexicon,
    list: &[String],
    top: usize,
    order: &[usize],
    reading: &str,
) -> Option<usize> {
    let said = past_the_number(reading)?;
    if past_the_number(&list[top]) != Some(said) || !lex.is_no_ending(said) {
        return None;
    }
    let up_to = |text: &str, word: &str| text[..text.len() - word.len()].to_string();
    let same = up_to(&list[top], said);
    order.iter().copied().find(|&i| {
        past_the_number(&list[i]).is_some_and(|word| {
            up_to(&list[i], word) == same
                && word.chars().any(crate::reading_align::is_kanji)
                && lex.is_a_counter(word, said)
        })
    })
}

const TYPED_AT: usize = 8;
const COUNT_AT: usize = 2;

/// The engine's candidates more than `NO_LEXICON_MARGIN` below its top
/// dropped, the top kept (the reading and its katakana come after, from
/// `kana_candidates::arrange`).
fn drop_far_below_top(result: &mut EngineResult) {
    let n = result.candidates.len();
    if result.scores.len() != n || n < 2 {
        return;
    }
    let top = result
        .scores
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let keep: Vec<bool> = result
        .scores
        .iter()
        .enumerate()
        .map(|(i, &s)| i == 0 || s >= top - NO_LEXICON_MARGIN)
        .collect();
    keep_only(result, &keep);
}

fn keep_only(result: &mut EngineResult, keep: &[bool]) {
    fn retain<T>(list: &mut Vec<T>, keep: &[bool]) {
        if list.len() == keep.len() {
            let mut k = keep.iter();
            list.retain(|_| *k.next().unwrap());
        }
    }
    retain(&mut result.scores, keep);
    retain(&mut result.reading_pos, keep);
    retain(&mut result.candidates, keep);
}

fn long_marks(reading: &str) -> usize {
    let marks = reading.split(|c| c != 'ー').filter(|run| !run.is_empty());
    marks.count()
}

fn shortens_a_repeat(reading: &str, fixed: &str) -> bool {
    let chars: Vec<char> = reading.chars().collect();
    let once = |text: &str| {
        let mut kana: Vec<char> = text.chars().collect();
        kana.dedup();
        kana
    };
    fixed.chars().count() < chars.len()
        && chars.windows(3).any(|w| w[0] == w[1] && w[1] == w[2])
        && once(reading) == once(fixed)
}

pub(super) fn repeats_as_typed(result: &mut EngineResult) {
    let shortened = result
        .corrected_reading
        .as_deref()
        .is_some_and(|fixed| shortens_a_repeat(&result.reading, fixed));
    if !shortened {
        return;
    }
    result.corrected_reading = None;
    let reading: Vec<char> = result.reading.chars().collect();
    let typed: Vec<bool> = result
        .candidates
        .iter()
        .map(|c| crate::reading_align::spells_out(c, &reading))
        .collect();
    let top = result.scores.first().copied();
    keep_only(result, &typed);
    if result.candidates.is_empty() {
        result.candidates.push(result.reading.clone());
        result.scores = top.into_iter().collect();
        result.reading_pos.clear();
    }
}

fn without_toku(reading: &str) -> String {
    let mut plain = reading.to_string();
    for (toku, te) in [
        ("といて", "ていて"),
        ("といた", "ていた"),
        ("ときま", "てきま"),
        ("どいて", "でいて"),
        ("どいた", "でいた"),
        ("どきま", "できま"),
    ] {
        plain = plain.replace(toku, te);
    }
    plain
}

pub(super) fn is_worth_correcting(
    lexicon: Option<&crate::lexicon::Lexicon>,
    result: &EngineResult,
) -> bool {
    let Some(fixed) = result.corrected_reading.as_deref() else {
        return true;
    };
    if long_marks(fixed) < long_marks(&result.reading) {
        return false;
    }
    if fixed != result.reading && without_toku(fixed) == without_toku(&result.reading) {
        return false;
    }
    if result.reading.ends_with("すら") && fixed.ends_with("する") {
        return false;
    }
    let Some(lexicon) = lexicon.filter(|l| !l.partial()) else {
        return true;
    };
    if lexicon.is_a_known_word(&result.reading) {
        return false;
    }
    let cost = |reading: &str| lexicon.convert(reading, 1).first().map(|(_, cost)| *cost);
    match (cost(&result.reading), cost(fixed)) {
        (Some(typed), Some(fixed)) => typed - fixed >= SLIP_WORTH,
        _ => true,
    }
}

pub(super) fn typed_reading_first(result: &mut EngineResult) {
    use unicode_normalization::UnicodeNormalization;
    let n = result.candidates.len();
    if n < 2 || result.scores.len() != n {
        return;
    }
    let reading: Vec<char> = result.reading.nfkc().collect();
    let typed = |c: &String| crate::reading_align::spells_out(c, &reading);
    if typed(&result.candidates[0]) {
        return;
    }
    let Some(best) = (1..n)
        .filter(|&i| typed(&result.candidates[i]))
        .max_by(|&a, &b| {
            result.scores[a]
                .total_cmp(&result.scores[b])
                .then(b.cmp(&a))
        })
    else {
        return;
    };
    result.candidates[..=best].rotate_right(1);
    result.scores[..=best].rotate_right(1);
    result.scores[0] = result.scores[0].max(result.scores[1]);
    if result.reading_pos.len() == n {
        result.reading_pos[..=best].rotate_right(1);
    }
}

impl EngineBridge {
    /// The engine's candidates in the IME's order (`order_candidates`),
    /// with this bridge's lexicon.
    pub(super) fn order_engine_result(&self, result: &mut EngineResult) {
        self.order_engine_result_with(result, Order::Whole);
    }

    pub(super) fn order_engine_result_with(&self, result: &mut EngineResult, order: Order) {
        repeats_as_typed(result);
        if let (Some(_), Some(history)) = (&self.learning, &self.predictor) {
            if order != Order::Segment {
                crate::learning::most_used_first(result, &mut history.borrow_mut());
            }
        }
        let lexicon = self.lexicon.as_ref().and_then(|l| l.get());
        let worth = is_worth_correcting(lexicon, result);
        if !worth {
            typed_reading_first(result);
        }
        let mend = if !self.cfg.replace_broken_top {
            Mend::Never
        } else if worth && self.is_a_slip(result) {
            Mend::Slip
        } else {
            Mend::AsTyped
        };
        order_candidates_with(
            self.lexicon.as_ref().and_then(|l| l.get()),
            result,
            order,
            mend,
        );
    }

    fn is_a_slip(&self, result: &EngineResult) -> bool {
        let (Some(fixed), Some(kana)) = (
            result.corrected_reading.as_deref(),
            self.composing.mixed_model(),
        ) else {
            return false;
        };
        casual_ends(&result.reading) <= casual_ends(fixed)
            && kana.kana_cost(&result.reading) - kana.kana_cost(fixed) >= SLIP_GAP
    }

    /// Whether the lexicon's costs would change the order of a result: a
    /// whole lexicon is loaded (`order_candidates`).
    pub(super) fn lexicon_ranks(&self) -> bool {
        self.lexicon
            .as_ref()
            .and_then(|l| l.get())
            .is_some_and(|l| !l.partial())
    }

    /// Space: the other reading to offer, or `None`: with English in the
    /// composition, a Shift released a key late put right
    /// (`ComposingText::shift_slip_alt`), or else every letter as romaji; a
    /// typo's correction; ず and づ the other way
    /// (`ComposingText::voicing_alt`).
    pub(super) fn alt_for_space(&self) -> Option<AltList> {
        // a typo: the reading one edit away, when a letter reads as no kana
        // and nothing was read as English
        let typo = || {
            // typed in capitals, English was meant (mixed input reads a
            // lowercase word it does not know as English too: kais + が)
            let shifted = self
                .composing
                .romaji()
                .chars()
                .any(|c| c.is_ascii_uppercase());
            if !self.cfg.typo_correction || shifted {
                return None;
            }
            self.composing
                .typo_alt()
                .or_else(|| self.composing.voicing_alt())
        };
        if !self.composing.is_mixed() {
            return typo().map(|reading| AltList {
                reading: Some(reading),
                req_id: None,
                awaited: false,
                candidates: Vec::new(),
                main: Vec::new(),
                ends_english: false,
                typed: String::new(),
                typed_early: false,
                user_words: Vec::new(),
            });
        }
        // a Shift released a key late (IMENo for IMEの): the capitals before
        // it were English, so it goes before every letter as romaji (いめの)
        let slip = || {
            self.cfg
                .typo_correction
                .then(|| self.composing.shift_slip_alt())
                .flatten()
        };
        let reading = self.composing.kana_reading();
        let mixed = self.composing.full_reading();
        let other = reading != mixed && !reading.chars().any(|c| c.is_ascii_alphabetic());
        Some(AltList {
            reading: slip().or_else(|| if other { Some(reading) } else { typo() }),
            req_id: None,
            awaited: false,
            candidates: Vec::new(),
            main: Vec::new(),
            ends_english: self.composing.ends_in_english(),
            typed: self.composing.romaji(),
            typed_early: self.composing.is_known_word(),
            user_words: Vec::new(),
        })
    }

    /// The list to show for the engine's list `main` of the reading open:
    /// with mixed input's other candidates, and the rewrite first.
    pub(super) fn shown_list(&mut self, main: Vec<String>) -> Vec<String> {
        let mut list = self.mixed_list(main);
        if let Some(text) = self.rewrite_shown() {
            list.retain(|c| *c != text);
            list.insert(0, text);
        }
        list
    }

    /// The rewrite of the reading typed, once it is in.
    pub(super) fn rewrite_shown(&self) -> Option<String> {
        self.comp
            .rewrite
            .as_ref()
            .filter(|j| j.reading == self.composing.hiragana())
            .and_then(|j| j.text.clone())
    }

    /// The list to show for the engine's list `main` of the mixed reading:
    /// with the other reading's candidates and the input as typed (see
    /// `AltList`). Unchanged without one.
    fn mixed_list(&mut self, main: Vec<String>) -> Vec<String> {
        let forms = self.word_forms(&main);
        let before_other = if self.has_a_slip_to_fix() {
            1
        } else {
            ALT_EARLY
        };
        let guessed = !self.has_a_slip_to_fix()
            && self.composing.has_a_known_word()
            && self.comp.alt.as_ref().is_some_and(|alt| {
                let read = alt.reading.as_ref();
                read.is_some_and(|r| *r != self.composing.kana_reading())
            });
        let Some(alt) = self.comp.alt.as_mut() else {
            return main;
        };
        alt.main = main.clone();
        let ends_english = alt.ends_english;
        // the user's words of the other reading first, all of them (よろ:
        // ten registered, read yoro after English: all ten offered)
        let (mine, rest): (Vec<&String>, Vec<&String>) = alt
            .candidates
            .iter()
            .partition(|c| alt.user_words.contains(c));
        let other: Vec<String> = mine
            .into_iter()
            .chain(rest.into_iter().take(ALT_MAX))
            .cloned()
            .collect();
        let early = if guessed { 0 } else { ALT_EARLY };
        let (other_early, other_late) = other.split_at(other.len().min(early));
        let mut list: Vec<String> = Vec::new();
        if alt.ends_english {
            list.extend(main.first().map(|top| format!("{top} ")));
            list.extend(other_early.iter().cloned());
            let (first, late) = main.split_at(main.len().min(1));
            list.extend(first.iter().cloned());
            list.extend(forms);
            list.extend(late.iter().cloned());
        } else {
            let (early, late) = main.split_at(main.len().min(before_other));
            list.extend(early.iter().cloned());
            list.extend(other_early.iter().cloned());
            list.extend(forms);
            list.extend(late.iter().cloned());
        }
        list.extend(other_late.iter().cloned());
        if let Some(count) = crate::mixed::count_in_a_short_unit(&alt.typed) {
            list.insert(list.len().min(COUNT_AT), count);
        }
        if alt.typed_early {
            list.insert(list.len().min(TYPED_AT), alt.typed.clone());
        } else {
            list.push(alt.typed.clone());
        }
        let mut seen = std::collections::HashSet::new();
        list.retain(|c| !c.is_empty() && seen.insert(c.clone()));
        // the user's choices over the whole list: one of the other
        // reading's chosen before (IMEの for IMENo) comes first as one of
        // the mixed reading's would, which `finish_list` reranked alone
        let reading = self.composing.hiragana().to_string();
        let ranked = self.rerank_learned(&reading, list.clone());
        if ends_english || ranked.first().is_none_or(|first| !main.contains(first)) {
            list = ranked;
        }
        if let Some(hidden) = self.hidden.as_mut() {
            let left = hidden.filter(&reading, list.clone());
            if !left.is_empty() {
                list = left;
            }
        }
        if let Some(first) = self.pinned.as_ref().and_then(|p| p.first_of(&reading)) {
            if let Some(i) = list
                .iter()
                .position(|c| c.strip_suffix(' ').unwrap_or(c) == first)
            {
                let pinned = list.remove(i);
                list.insert(0, pinned);
            }
        }
        // what Backspace left of the conversion shown stays first
        if let Some((_, text, _)) = self.comp.kept.as_ref().filter(|(r, _, _)| *r == reading) {
            if let Some(i) = list.iter().position(|c| c == text) {
                let kept = list.remove(i);
                list.insert(0, kept);
            }
        }
        list
    }

    fn has_a_slip_to_fix(&self) -> bool {
        self.comp.alt.as_ref().is_some_and(|a| {
            a.reading
                .as_ref()
                .is_some_and(|r| !r.chars().any(|c| c.is_ascii_alphabetic()))
        }) && crate::typo::has_a_stray_letter(&self.composing.full_reading())
    }

    fn word_forms(&self, main: &[String]) -> Vec<String> {
        if self.comp.alt.is_none() {
            return Vec::new();
        }
        let (Some(top), Some((word, forms))) = (main.first(), self.composing.english_word_forms())
        else {
            return Vec::new();
        };
        let mut found = top.match_indices(word.as_str());
        let (Some((at, _)), None) = (found.next(), found.next()) else {
            return Vec::new();
        };
        let (before, after) = (&top[..at], &top[at + word.len()..]);
        forms
            .iter()
            .map(|form| format!("{before}{form}{after}"))
            .collect()
    }

    /// The engine's candidates for `reading` as the IME lists them:
    /// post-processing, kana forms, symbols, char rules and (for a whole
    /// reading) the learned reranking.
    pub(super) fn finish_list(
        &mut self,
        reading: &str,
        corrected: Option<&str>,
        raw: Vec<String>,
        rerank: bool,
    ) -> Vec<String> {
        let processed = crate::postprocess::apply(
            reading,
            raw,
            self.cfg.symbol_width,
            &self.ctx.context,
            self.cfg.symbol_digits,
        );
        let processed = if self.cfg.drop_untyped_symbols {
            crate::postprocess::drop_untyped_symbols(reading, processed)
        } else {
            processed
        };
        let processed = crate::postprocess::drop_changed_digits(reading, processed);
        let processed = crate::postprocess::drop_broken_numbers(reading, processed);
        let processed = crate::postprocess::drop_misread_digits(reading, processed);
        let processed = crate::postprocess::drop_moved_sentence_ends(reading, processed);
        let processed = crate::postprocess::drop_script_flips(processed);
        let processed = crate::postprocess::drop_lone_katakana(processed);
        // The English words of a mixed reading stay as typed.
        let processed = if self.composing.is_mixed() {
            processed
                .into_iter()
                .filter(|c| crate::mixed::keeps_latin(reading, c))
                .collect()
        } else {
            processed
        };
        let processed = match self.lexicon.as_ref().and_then(|l| l.get()) {
            Some(lex) => {
                let context = &self.ctx.context;
                let act = |text: &str| lex.starts_with_an_act(text);
                let hand = crate::postprocess::hand_after_a_stop(reading, context, processed, act);
                crate::postprocess::what_one_does_before_suru(
                    hand,
                    |word| lex.is_what_one_does(word),
                    |word| lex.is_nothing_one_does(word),
                )
            }
            None => processed,
        };
        let processed = crate::postprocess::cut_before_a_stamp(reading, processed);
        let processed =
            crate::postprocess::pieces_after_a_number(reading, &self.ctx.context, processed);
        let processed =
            crate::postprocess::hours_before_orders(reading, &self.ctx.context, processed);
        let processed =
            crate::postprocess::counters_after_digits(reading, &self.ctx.context, processed);
        let processed = crate::postprocess::or_between_values(reading, processed);
        let processed = crate::postprocess::shall_we_before_the_fourth(reading, processed);
        let mut arranged = crate::kana_candidates::arrange(reading, corrected, processed);
        // a reading of one word: the lexicon's words for it that the model
        // left out (検収 for けんしゅう), after its first candidates; not
        // for a reading with English in it (`is_mixed` says only that the
        // mixed-input model is loaded, as it is by default)
        let english = reading
            .chars()
            .any(|c| crate::postprocess::to_half(c).is_ascii_alphabetic());
        if let (Some(lex), false) = (self.lexicon.as_ref().and_then(|l| l.get()), english) {
            use unicode_normalization::UnicodeNormalization;
            let at = crate::lexicon::WORDS_AT.min(arranged.len());
            let words: Vec<String> = lex
                .word_candidates(reading)
                .into_iter()
                .map(|(w, _)| w)
                .filter(|w| !arranged[..at].iter().any(|c| c.nfkc().eq(w.nfkc())))
                .collect();
            let mut i = 0;
            arranged.retain(|c| {
                let keep = i < at || !words.iter().any(|w| c.nfkc().eq(w.nfkc()));
                i += 1;
                keep
            });
            let usual = at + words.len();
            arranged.splice(at..at, words);
            // a reading of a kana or two: its one-char words however dear
            // (阿 吾 唖 for あ), after the first page
            let mut listed: std::collections::HashSet<String> =
                arranged.iter().map(|c| c.nfkc().collect()).collect();
            let mut chars = lex.char_words(reading);
            crate::kanji_readings::add(reading, &mut chars);
            let chars: Vec<String> = chars
                .into_iter()
                .map(|(w, _)| w)
                .filter(|w| listed.insert(w.nfkc().collect()))
                .collect();
            let at = crate::lexicon::CHAR_WORDS_AT.max(usual).min(arranged.len());
            arranged.splice(at..at, chars);
            arranged = crate::kana_candidates::arrange_short(
                reading,
                arranged,
                |c| lex.reads_as(c, reading),
                |c| lex.cost(c, reading).is_some(),
            );
            let more = lex.more_words(reading).into_iter();
            arranged.extend(more.filter(|w| listed.insert(w.nfkc().collect())));
        }
        arranged = crate::postprocess::one_sound_in_whole(reading, arranged);
        arranged = crate::postprocess::drop_digits_out_of_place(reading, arranged);
        arranged = crate::postprocess::numbers_for_kana_last(reading, arranged);
        arranged = crate::postprocess::wish_in_kana(reading, &self.ctx.context, arranged);
        arranged = crate::postprocess::casual_end_in_hiragana(reading, arranged);
        arranged = crate::postprocess::discount_after_percent(reading, arranged);
        if rerank {
            arranged = crate::postprocess::usual_verb_first(reading, &self.ctx.context, arranged);
        }
        if let Some(lex) = self.lexicon.as_ref().and_then(|l| l.get()) {
            arranged = crate::postprocess::drawn_out_in_hiragana(reading, arranged, |kana| {
                lex.is_a_drawn_out_word(kana)
            });
            arranged = crate::postprocess::drawn_out_from_its_word(lex, reading, arranged);
            arranged = crate::postprocess::drop_particles_in_kanji(arranged, |word| {
                !lex.get(word).is_empty()
            });
            if rerank {
                arranged = crate::postprocess::no_kana_left_over_at_a_start(
                    &self.ctx.context,
                    arranged,
                    |c| lex.cost(c, reading),
                );
            }
        }
        if !reading.contains("じゅうぶん") {
            arranged = crate::postprocess::other_numerals_second(reading, arranged);
        }
        let (width, context) = (self.cfg.symbol_width, &self.ctx.context);
        let learning = self.learning.as_mut();
        arranged = crate::units::arrange(
            reading,
            context,
            arranged,
            self.cfg.numbers_enabled,
            |text| match width {
                SymbolWidth::Auto => crate::postprocess::auto_width(&text, context),
                SymbolWidth::Full => text
                    .replace('%', "％")
                    .replace('$', "＄")
                    .replace('¥', "￥"),
                SymbolWidth::Half | SymbolWidth::AsTyped => text,
            },
            || learning.map_or_else(Vec::new, |l| l.chosen_with_a_number()),
        );
        if let Some(dict) = &self.symbol_dict {
            arranged = dict.insert(reading, arranged);
        }
        if self.cfg.date_time_enabled && crate::date_time::is_reading(reading) {
            self.comp.date_time_now.get_or_insert_with(Local::now);
            arranged =
                crate::date_time::insert(reading, arranged, self.date_time_candidates(reading));
        }
        if self.cfg.numbers_enabled {
            arranged =
                crate::numbers::insert(reading, arranged, crate::numbers::candidates(reading));
        }
        let arranged = crate::postprocess::insert_listed_numbers(reading, arranged);
        let mut list = self.cfg.char_rules.apply(arranged);
        // after the symbol widths: a kaomoji stays as it is drawn
        if self.cfg.emoji_enabled {
            list = crate::emoji::insert(reading, list);
        }
        if let Some(dict) = self.external_dict() {
            for w in dict.words(reading) {
                self.comp
                    .external_shown
                    .insert((reading.to_string(), w.clone()));
            }
            list = dict.insert(reading, list);
        }
        if let Some(dict) = self.user_dict() {
            list = dict.apply(reading, list, self.lexicon.as_ref().and_then(|l| l.get()));
        }
        if rerank {
            list = self.rerank_learned(reading, list);
        }
        if let Some(pinned) = self.pinned.as_mut() {
            list = pinned.apply(reading, list);
        }
        if let Some(hidden) = self.hidden.as_mut() {
            list = hidden.filter(reading, list);
        }
        let commands = self.command_candidates(reading);
        if !commands.is_empty() {
            list.retain(|c| !commands.contains(c));
            let at = list.len().min(1);
            list.splice(at..at, commands);
        }
        // what Backspace left of the conversion shown stays first
        if let Some((_, text, _)) = self.comp.kept.as_ref().filter(|(r, _, _)| r == reading) {
            list.retain(|c| c != text);
            list.insert(0, text.clone());
        }
        list
    }

    pub(super) fn date_time_candidates(&self, reading: &str) -> Vec<String> {
        if !self.cfg.date_time_enabled || !crate::date_time::is_reading(reading) {
            return Vec::new();
        }
        crate::date_time::candidates(reading, &self.comp.date_time_now.unwrap_or_else(Local::now))
    }

    /// `list` reranked by the learned choices, except that they never move a
    /// date or a time the reading generates first: those read as another one
    /// each day (a date chosen once for きょう then came first as soon as
    /// きょう was typed), and they are not learned (`commit_converting`).
    pub(super) fn rerank_learned(&mut self, reading: &str, list: Vec<String>) -> Vec<String> {
        let dates = self.date_time_candidates(reading);
        let Some(learning) = self.learning.as_mut() else {
            return list;
        };
        let lexicon = self.lexicon.as_ref().and_then(|l| l.get());
        let mut history = self.predictor.as_ref().map(|p| p.borrow_mut());
        let out = learning.rerank_with(
            reading,
            list.clone(),
            lexicon,
            history.as_deref_mut(),
            |_| true,
        );
        if out.first() != list.first() && out.first().is_some_and(|t| dates.contains(t)) {
            list
        } else {
            out
        }
    }
}
