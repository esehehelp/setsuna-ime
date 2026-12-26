//! IME-side post-processing of the engine's candidates (no inference here).
//!
//! The reading goes to the engine NFKC-normalized (child_daemon), so symbols
//! the engine splices back verbatim come out in their NFKC form (`（` -> `(`).
//! Two rules then run on every candidate, keyed on the reading as typed:
//!
//! 1. Symbol width: each typed symbol whose NFKC form differs (full-width
//!    `！（％`…) is found again in the candidate and written back as typed
//!    (`as_typed`), or forced to full / half width. Typed symbols are matched
//!    in order to the occurrences closest to their relative position in the
//!    reading; one the model dropped is skipped, and a symbol the model
//!    produced on its own (`例:(括))` for `れい：（かっこ）`) is left alone.
//!    With `auto`, the symbols go back half-width and `auto_width` then
//!    writes every digit, letter and symbol of the candidate in the width
//!    the text before the caret uses (see there).
//! 2. Reading in parentheses: a `(…)` group of the reading whose content is
//!    kana and equals the kana right before it (士幌町（しほろちょう）) is a
//!    reading annotation, so the same-numbered group of the candidate gets the
//!    typed kana back instead of a conversion. Skipped when the candidate's
//!    group count differs from the reading's.

use std::collections::HashMap;
use std::sync::OnceLock;

use unicode_normalization::UnicodeNormalization;

use crate::config::{FrontendCfg, SymbolWidth};
use crate::reading_align::is_kana;

fn nfkc(c: char) -> String {
    c.to_string().nfkc().collect()
}

fn is_open(c: char) -> bool {
    matches!(c, '(' | '（')
}

fn is_close(c: char) -> bool {
    matches!(c, ')' | '）')
}

/// Full-width form of an ASCII symbol (U+0021..U+007E -> U+FF01..U+FF5E).
fn to_full(c: char) -> char {
    match c {
        '!'..='~' if !c.is_ascii_alphanumeric() => {
            char::from_u32(c as u32 - 0x21 + 0xFF01).unwrap_or(c)
        }
        _ => c,
    }
}

/// Top-level parenthesis groups: (open byte, close byte) pairs.
fn groups(s: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut open: Option<usize> = None;
    for (i, c) in s.char_indices() {
        if is_open(c) && open.is_none() {
            open = Some(i);
        } else if is_close(c) {
            if let Some(o) = open.take() {
                out.push((o, i));
            }
        }
    }
    out
}

/// Cost of leaving a typed symbol without a match in the candidate. Above
/// the largest position cost (1.0), so a match is always preferred.
const SKIP_COST: f32 = 1.5;

/// Relative position of char `i` in a string of `n` chars, in (0, 1).
fn rel(i: usize, n: usize) -> f32 {
    (i as f32 + 0.5) / n as f32
}

fn is_stop(c: char) -> bool {
    matches!(c, '，' | '．')
}

fn inside_ascii(chars: &[char], i: usize) -> bool {
    let word = |j: Option<usize>| {
        j.and_then(|j| chars.get(j))
            .is_some_and(char::is_ascii_alphanumeric)
    };
    word(i.checked_sub(1)) && word(Some(i + 1))
}

fn restore_width(reading: &str, cand: &str, width: SymbolWidth) -> String {
    // typed symbols: relative position in the reading, the char typed and
    // the single char NFKC makes of it (what the engine saw)
    let n_reading = reading.chars().count();
    let typed: Vec<(f32, char, char)> = reading
        .chars()
        .enumerate()
        .filter(|&(_, c)| !c.is_alphanumeric() && !c.is_whitespace() && !is_kana(c))
        .filter_map(|(i, c)| {
            let n = nfkc(c);
            let mut it = n.chars();
            match (it.next(), it.next()) {
                (Some(m), None) if !m.is_alphanumeric() => Some((rel(i, n_reading), c, m)),
                _ => None,
            }
        })
        .collect();
    if typed.is_empty() {
        return cand.to_string();
    }
    let mut chars: Vec<char> = cand.chars().collect();
    // Either width of a typed symbol's NFKC form may come back (the engine
    // splices `!` verbatim but normalizes a converted `！`), and the engine
    // writes every `,` / `.` as `、` / `。` (so a typed `1，000` came back as
    // `1、000`).
    let matches = |t: &(f32, char, char), c: char| {
        c == t.2 || c == to_full(t.2) || (t.2 == ',' && c == '、') || (t.2 == '.' && c == '。')
    };
    let occ: Vec<usize> = (0..chars.len())
        .filter(|&j| typed.iter().any(|t| matches(t, chars[j])))
        .collect();
    // Order-preserving alignment of typed symbols to candidate occurrences,
    // minimizing the distance of their relative positions. A typed symbol
    // the model dropped is skipped instead of blocking the ones after it,
    // and a symbol the model wrote on its own stays unmatched (left as is).
    let (k_n, o_n) = (typed.len(), occ.len());
    let mut cost = vec![vec![0.0f32; o_n + 1]; k_n + 1];
    for k in 1..=k_n {
        cost[k][0] = k as f32 * SKIP_COST;
        for o in 1..=o_n {
            let mut best = (cost[k - 1][o] + SKIP_COST).min(cost[k][o - 1]);
            let t = &typed[k - 1];
            if matches(t, chars[occ[o - 1]]) {
                let d = (t.0 - rel(occ[o - 1], chars.len())).abs();
                best = best.min(cost[k - 1][o - 1] + d);
            }
            cost[k][o] = best;
        }
    }
    let (mut k, mut o) = (k_n, o_n);
    while k > 0 && o > 0 {
        let t = &typed[k - 1];
        let j = occ[o - 1];
        if matches(t, chars[j])
            && cost[k][o] == cost[k - 1][o - 1] + (t.0 - rel(j, chars.len())).abs()
        {
            chars[j] = match width {
                SymbolWidth::AsTyped => t.1,
                SymbolWidth::Full => to_full(t.2),
                SymbolWidth::Auto if is_stop(t.1) && !inside_ascii(&chars, j) => t.1,
                SymbolWidth::Half | SymbolWidth::Auto => t.2,
            };
            k -= 1;
            o -= 1;
        } else if cost[k][o] == cost[k][o - 1] {
            o -= 1;
        } else {
            k -= 1;
        }
    }
    chars.into_iter().collect()
}

fn keep_reading_in_parens(reading: &str, cand: &str) -> String {
    let rg = groups(reading);
    if rg.is_empty() {
        return cand.to_string();
    }
    // which reading groups are reading annotations, and their typed content
    let keep: Vec<Option<&str>> = rg
        .iter()
        .map(|&(o, c)| {
            let inner = &reading[o + reading[o..].chars().next().unwrap().len_utf8()..c];
            let before = &reading[..o];
            (inner.chars().count() >= 2 && inner.chars().all(is_kana) && before.ends_with(inner))
                .then_some(inner)
        })
        .collect();
    if keep.iter().all(Option::is_none) {
        return cand.to_string();
    }
    let cg = groups(cand);
    if cg.len() != rg.len() {
        return cand.to_string();
    }
    let mut out = String::new();
    let mut last = 0;
    for (&(o, c), k) in cg.iter().zip(&keep) {
        if let Some(inner) = k {
            let open_len = cand[o..].chars().next().unwrap().len_utf8();
            out.push_str(&cand[last..o + open_len]);
            out.push_str(inner);
            last = c;
        }
    }
    out.push_str(&cand[last..]);
    out
}

/// A character that is neither a letter, digit, kanji nor kana: punctuation,
/// brackets, other symbols, whitespace.
fn is_symbol(c: char) -> bool {
    !c.is_alphanumeric() && !is_kana(c)
}

/// The class a symbol is counted in: its NFKC form, with the forms the
/// engine or the frontend rules swap between folded together.
fn symbol_class(c: char) -> char {
    let n = nfkc(c);
    let mut it = n.chars();
    let c = match (it.next(), it.next()) {
        (Some(m), None) => m,
        _ => c,
    };
    match c {
        '、' | ',' => ',',
        '。' | '.' => '.',
        '·' | '‧' | '⋅' | '∙' => '・',
        '〜' => '~',
        '‐' | '‑' | '‒' | '–' | '—' | '―' | '−' => '-',
        c if c.is_whitespace() => ' ',
        c => c,
    }
}

/// Drop the candidates that contain a symbol the user did not type: more of
/// a symbol class than the reading has. The model writes punctuation,
/// brackets and junk (`〓`) into readings that have none; with
/// Aster-v1.2-small すうじときごう converts to 数字と: | 数字と) | 数字と号 | …
/// and 数字と記号 is 7th. A typed ー also allows a `-` (3ー4 -> 3-4).
///
/// A `,` / `.` between digits is part of the number, not a symbol; the
/// engine writes those as `、` / `。` (6.2 -> 6。2), so they are put back.
pub fn drop_untyped_symbols(reading: &str, candidates: Vec<String>) -> Vec<String> {
    let mut typed: std::collections::HashMap<char, usize> = std::collections::HashMap::new();
    for c in reading.chars() {
        if is_symbol(c) {
            *typed.entry(symbol_class(c)).or_default() += 1;
        } else if c == 'ー' {
            *typed.entry('-').or_default() += 1;
        }
    }
    candidates
        .into_iter()
        .filter_map(|cand| {
            let mut chars: Vec<char> = cand.chars().collect();
            let mut used: std::collections::HashMap<char, usize> = std::collections::HashMap::new();
            for i in 0..chars.len() {
                let c = chars[i];
                if !is_symbol(c) {
                    continue;
                }
                let class = symbol_class(c);
                let between_digits = i > 0
                    && i + 1 < chars.len()
                    && chars[i - 1].is_ascii_digit()
                    && chars[i + 1].is_ascii_digit();
                if between_digits && matches!(class, ',' | '.') {
                    if matches!(c, '、' | '。') {
                        chars[i] = class;
                    }
                    continue;
                }
                let n = used.entry(class).or_default();
                *n += 1;
                if *n > typed.get(&class).copied().unwrap_or(0) {
                    return None;
                }
            }
            Some(chars.into_iter().collect())
        })
        .collect()
}

/// Drop the candidates with one kana of a script between kana of the other
/// on both sides (続投がキまっ, デるタ, 依頼がクるように): the model's
/// char-by-char output puts a kana in the wrong script, and no word is
/// written so. A particle between katakana (ゲームをプレイ) and the
/// prolonged sound mark stay, and so does a kana next to a kanji, a digit
/// or a symbol (カシの木, 寺ノ台). Over the engine's candidates of
/// wiki_fresh_v2 and AJIMEE it drops no gold, and 1.5% of what the
/// reranker's score gap (`RERANK_GAP`) leaves.
pub fn drop_script_flips(candidates: Vec<String>) -> Vec<String> {
    candidates
        .into_iter()
        .filter(|c| !has_script_flip(c))
        .collect()
}

fn has_script_flip(text: &str) -> bool {
    let hira = |c: char| matches!(c, '\u{3041}'..='\u{3096}');
    let kata = |c: char| matches!(c, '\u{30A1}'..='\u{30FA}' | 'ー');
    let chars: Vec<char> = text.chars().collect();
    let sounded = |i: usize| {
        let before = chars[..=i].iter().rev().find(|&&c| c != 'ー');
        before.copied().filter(|&c| hira(c)).unwrap_or(chars[i])
    };
    (2..chars.len()).any(|i| {
        let (p, c, n) = (sounded(i - 2), chars[i - 1], chars[i]);
        let between_words = "ないる".contains(c)
            && i >= 3
            && kata(chars[i - 3])
            && chars.get(i + 1).is_some_and(|&c| kata(c));
        (hira(c) && kata(p) && kata(n) && !between_words && !"をがにはのでとへもやか".contains(c))
            || (kata(c) && c != 'ー' && hira(p) && hira(n))
    })
}

/// Drop the candidates that change a number typed in digits: each run of
/// digits of the reading must be a run of the candidate, in order (more
/// runs, from kana, may come between). The model's CTC merges a repeated
/// digit (19911225 -> 199125) and swaps digits for kanji (2025・11・2二), so
/// a typed number is kept as it was typed, as Mozc keeps it.
pub fn drop_changed_digits(reading: &str, candidates: Vec<String>) -> Vec<String> {
    if !reading.chars().any(|c| to_half(c).is_ascii_digit()) {
        return candidates;
    }
    candidates
        .into_iter()
        .filter(|cand| keeps_digits(reading, cand))
        .collect()
}

/// Whether `candidate` keeps the numbers typed in digits in `reading`
/// (`drop_changed_digits`).
/// Drop the candidates whose sentence ends are not the reading's: its 。！？
/// in order (a period, full-width or half-width, as 。), no more and no
/// fewer. The model writes a char a frame, and a beam's runners-up swap
/// one, a 。 among them (の展覧会に出展した『1900年4月, からである、こうした
/// for からである。こうした, a 。 left out); a reading of several sentences
/// goes to it whole, so they come into the list. Over Shiran-v2 s7080's
/// wiki_fresh_v2 lists of several sentences, 34 of 1,055 had one in the
/// first 5 and none at the top; no gold goes.
pub fn drop_moved_sentence_ends(reading: &str, candidates: Vec<String>) -> Vec<String> {
    let want = sentence_ends(reading);
    candidates
        .into_iter()
        .filter(|c| sentence_ends(c) == want)
        .collect()
}

fn sentence_ends(s: &str) -> Vec<char> {
    s.chars()
        .filter_map(|c| match c {
            '。' | '｡' | '.' | '．' => Some('。'),
            '!' | '！' => Some('!'),
            '?' | '？' => Some('?'),
            _ => None,
        })
        .collect()
}

pub fn keeps_digits(reading: &str, candidate: &str) -> bool {
    let mut runs = digit_runs(candidate).into_iter();
    digit_runs(reading).iter().all(|t| runs.any(|r| r == *t))
}

/// The runs of digits of `s`, full-width ones as half-width.
fn digit_runs(s: &str) -> Vec<String> {
    let mut runs: Vec<String> = Vec::new();
    let mut in_run = false;
    for c in s.chars().map(to_half) {
        if c.is_ascii_digit() {
            if !in_run {
                runs.push(String::new());
            }
            runs.last_mut().unwrap().push(c);
        }
        in_run = c.is_ascii_digit();
    }
    runs
}

/// A kanji numeral of a number below 万: a digit, 十, 百 or 千.
fn places_and_tens(chars: &[char]) -> bool {
    chars.iter().enumerate().any(|(i, &c)| {
        let figures = || chars[..i].iter().rev().take_while(|&&f| is_kanji_figure(f));
        "十百千".contains(c) && figures().any(|&f| f == '〇') && figures().any(|&f| f != '〇')
    })
}

fn is_kanji_figure(c: char) -> bool {
    matches!(
        c,
        '〇' | '一' | '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九'
    )
}

fn is_kanji_numeral(c: char) -> bool {
    matches!(
        c,
        '〇' | '一' | '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十' | '百' | '千'
    )
}

/// Drop the candidates with a number spelled half in digits and half in
/// kanji, or with a 0 the reading does not have. The model writes a char a
/// frame, and its runners-up swap one digit of a number for a kanji one
/// (1六番街, 五0年, 50歩1百歩, 十3歳) or put a 0 before it (03年 for さんねん
/// after 196, 09月, 戦後0年). A digit before 千万億兆 stays (3千人, 1万5000),
/// and so does a 0 where the reading has ぜろ, れい or a typed 0. Readings
/// spelling their numbers in kana are AJIMEE's; over wiki_fresh_v2, whose
/// numbers are typed in digits, Bletilla-v0.1-small's lists lost 1,090
/// candidates and no gold.
pub fn drop_broken_numbers(reading: &str, candidates: Vec<String>) -> Vec<String> {
    let zero_read = reading.contains("ぜろ")
        || reading.contains("れい")
        || reading.chars().any(|c| to_half(c) == '0');
    let mie = reading.contains("みえ");
    candidates
        .into_iter()
        .filter(|c| match mie && c.contains("三重") {
            true => !breaks_a_number(&c.replace("三重", "県"), zero_read),
            false => !breaks_a_number(c, zero_read),
        })
        .collect()
}

fn breaks_a_number(candidate: &str, zero_read: bool) -> bool {
    let chars: Vec<char> = candidate.chars().map(to_half).collect();
    let mixed = chars.windows(2).any(|w| {
        (w[0].is_ascii_digit() && is_kanji_numeral(w[1]) && w[1] != '千')
            || (is_kanji_numeral(w[0]) && w[1].is_ascii_digit())
    });
    let mixed = mixed
        || places_and_tens(&chars)
        || chars.windows(3).enumerate().any(|(i, w)| {
            numeral(w[0]) && w[1] == '重' && numeral(w[2]) && chars.get(i + 3) != Some(&'重')
        });
    // a run of digits that starts with 0 (not a decimal's digits)
    let zero = !zero_read
        && chars.iter().enumerate().any(|(i, &c)| {
            c == '0' && (i == 0 || !(chars[i - 1].is_ascii_digit() || chars[i - 1] == '.'))
        });
    mixed || zero
}

/// Drop the candidates with digits that stand for kana the reading does not
/// read as that number: the model writes a char a frame, and its
/// runners-up put a digit for a kana that sounds like one (学校に行ったとき2
/// and 学校に1たときに for がっこうにいったときに, 4路 and 4ろ for よろ, 9形状
/// for くけいじょう). Each run of digits not typed as such must be read, in
/// a way the candidate fits the reading (`reading_align`), as its number
/// (`numbers::reading_ends`): said alone (にがつ, さんぜんにん, こたえはに)
/// or in a form a counter takes, then before a char that is no hiragana (or
/// か, こ, つ: 1か月, 1つ) whose reading starts as the form asks (いっかい,
/// よにん, くがつ; ひとり, ついたち, はつか). A run beside a Latin letter
/// (MI6) and a candidate that does not fit its reading at all stay. With no
/// digit typed, a run between a hiragana that is no particle and the end or
/// a hiragana that is no particle or counter goes too (とき2 for ときに: the
/// 2 is read に, as a number may be). Over Bletilla-v0.1-small's lists
/// (without the reranker / with it over the top 20) it drops 46 candidates
/// of AJIMEE, EM1 76.5 -> 77.0 / 87.0 -> 87.0, and 720 of wiki_fresh_v2,
/// 78.65 / 82.65 unchanged; no gold of either goes.
pub fn drop_misread_digits(reading: &str, candidates: Vec<String>) -> Vec<String> {
    let reading: Vec<char> = reading.chars().map(to_half).collect();
    let typed = reading.iter().any(|c| c.is_ascii_digit());
    candidates
        .into_iter()
        .filter(|c| !misreads_digits(c, &reading, typed))
        .collect()
}

fn particle_after_count(s: &[char], reading: &[char]) -> bool {
    let kana = |c: char| matches!(c, '\u{3041}'..='\u{3096}') && !"つかこず".contains(c);
    let typed = std::cell::OnceCell::new();
    let is_typed = |i: usize| {
        typed
            .get_or_init(|| crate::reading_align::typed_chars(s, reading))
            .as_ref()
            .is_some_and(|typed| typed[i].is_some())
    };
    reading.contains(&'に')
        && (2..s.len()).any(|i| {
            matches!(s[i], '2' | '二')
                && COUNTERS.contains(s[i - 1])
                && numeral(s[i - 2])
                && s.get(i + 1).is_none_or(|&c| {
                    kana(c) || is_symbol(c) && !s.get(i + 2).is_some_and(|&n| numeral(n))
                })
                && !is_typed(i)
        })
}

const NO_VERB_ENDS_SO: &[&str] = &[
    "これ",
    "それ",
    "あれ",
    "やっぱ",
    "やっぱり",
    "たぶん",
    "多分",
    "全部",
    "一部",
    "一旦",
    "今回",
    "毎回",
    "今日",
    "明日",
    "結局",
    "基本",
    "普通",
    "最初",
    "最後",
    "自分",
];

fn particle_or_end(c: char) -> bool {
    "はがをにでともへのしてただるすい".contains(c)
}

pub fn hand_after_a_stop(
    reading: &str,
    context: &str,
    candidates: Vec<String>,
    does: impl Fn(&str) -> bool,
) -> Vec<String> {
    let stop = |c: Option<char>| c.is_none_or(|c| "。．、，！？!?「『（(【\n ".contains(c));
    let starts = |text: &str, i: usize| {
        let said = &text[..i];
        let before = said.chars().next_back();
        let after_a_noun = |c: char| {
            let noun = &said[..said.len() - c.len_utf8()];
            let ends = |s: &str| {
                s.chars()
                    .next_back()
                    .or_else(|| context.chars().next_back())
            };
            let before_long = noun.strip_suffix('や').filter(|_| c == 'が').map(ends);
            let yagate = before_long.is_some_and(|c| stop(c) || c.is_some_and(particle_or_end));
            !yagate && !stop(ends(noun))
        };
        stop(before.or_else(|| context.chars().next_back()))
            || before.is_some_and(|c| "はがを".contains(c) && after_a_noun(c))
            || NO_VERB_ENDS_SO.iter().any(|w| {
                said.strip_suffix(w)
                    .is_some_and(|b| !w.ends_with('れ') || stop(b.chars().next_back()))
            })
    };
    let said = reading.contains('て') || reading.starts_with("はみが");
    let Some(top) = candidates.first().filter(|_| said) else {
        return candidates;
    };
    let mut hand = String::with_capacity(top.len());
    for (i, c) in top.char_indices() {
        let after = &top[i + c.len_utf8()..];
        hand.push(match c {
            'て' | 'テ' if starts(top, i) && (does(after) || after.starts_with('洗')) => '手',
            'は' | 'ハ' if i == 0 && starts(top, i) && after.starts_with('磨') => '歯',
            _ => c,
        });
    }
    if hand == *top {
        return candidates;
    }
    let mut out = candidates;
    out.retain(|c| *c != hand);
    out.insert(0, hand);
    out
}

const DOES: &[&str] = &[
    "する",
    "すん",
    "した",
    "して",
    "しと",
    "しち",
    "しな",
    "しま",
    "しよう",
    "しろ",
    "しつつ",
    "され",
    "させ",
    "せず",
];

pub fn what_one_does_before_suru(
    mut candidates: Vec<String>,
    act: impl Fn(&str) -> bool,
    nothing: impl Fn(&str) -> bool,
) -> Vec<String> {
    let kanji = crate::reading_align::is_kanji;
    let Some(top) = candidates.first() else {
        return candidates;
    };
    let chars: Vec<(usize, char)> = top.char_indices().collect();
    let better = (2..chars.len())
        .filter(|&i| {
            kanji(chars[i - 1].1)
                && kanji(chars[i - 2].1)
                && (i == 2 || !kanji(chars[i - 3].1))
                && DOES.iter().any(|d| top[chars[i].0..].starts_with(d))
        })
        .map(|i| (chars[i - 2].0, chars[i].0))
        .filter(|&(from, to)| nothing(&top[from..to]))
        .find_map(|(from, to)| {
            candidates.iter().position(|c| {
                c.strip_prefix(&top[..from])
                    .and_then(|c| c.strip_suffix(&top[to..]))
                    .is_some_and(|w| w.chars().count() == 2 && w.chars().all(kanji) && act(w))
            })
        });
    if let Some(at) = better {
        candidates[..=at].rotate_right(1);
    }
    candidates
}

const STAMPS: &[&str] = &[
    "記念",
    "普通",
    "特殊",
    "速達",
    "慶弔",
    "年賀",
    "航空",
    "使用済み",
    "シート",
    "未使用",
    "古",
    "国",
    "本",
    "湾",
    "海外",
    "円",
    "アメリカ",
    "フランス",
    "ドイツ",
    "イギリス",
    "ロシア",
];

pub fn cut_before_a_stamp(reading: &str, mut candidates: Vec<String>) -> Vec<String> {
    let noun = |c: char| crate::reading_align::is_kanji(c) || matches!(c, 'ァ'..='ヺ' | 'ー');
    let cut = candidates
        .first()
        .filter(|_| reading.ends_with("きって"))
        .and_then(|top| top.strip_suffix("切手"))
        .filter(|what| what.ends_with(noun) && !STAMPS.iter().any(|s| what.ends_with(s)))
        .map(|what| format!("{what}切って"));
    if let Some(at) = candidates
        .iter()
        .position(|c| Some(c.as_str()) == cut.as_deref())
    {
        candidates[..=at].rotate_right(1);
    }
    candidates
}

pub fn pieces_after_a_number(
    reading: &str,
    context: &str,
    mut candidates: Vec<String>,
) -> Vec<String> {
    let counted = context
        .chars()
        .next_back()
        .is_some_and(|c| to_half(c).is_ascii_digit());
    let said = match reading {
        "こ" => "個",
        "この" => "個の",
        "こを" => "個を",
        "こが" => "個が",
        "こは" => "個は",
        "こに" => "個に",
        "こも" => "個も",
        "こで" => "個で",
        "こめ" => "個目",
        _ => return candidates,
    };
    if let Some(at) = candidates.iter().position(|c| counted && c == said) {
        candidates[..=at].rotate_right(1);
    }
    candidates
}

pub fn is_a_short_count(reading: &str) -> bool {
    let number = reading.trim_end_matches(['こ', 'ど', 'じ', 'わ', 'い']);
    reading.chars().count() == number.chars().count() + 1
        && !number.is_empty()
        && number.chars().all(|c| to_half(c).is_ascii_digit())
}

pub fn hours_before_orders(
    reading: &str,
    context: &str,
    mut candidates: Vec<String>,
) -> Vec<String> {
    let Some((number, rest)) = reading.split_once('じ') else {
        return candidates;
    };
    let hour = number.chars().map(to_half).collect::<String>();
    let of_a_day =
        hour.bytes().all(|b| b.is_ascii_digit()) && hour.parse::<u32>().is_ok_and(|h| h <= 24);
    let ends = [
        "", "に", "で", "は", "も", "を", "が", "の", "と", "か", "だ", "です",
    ];
    if !of_a_day || !ends.contains(&rest) || context.ends_with('第') {
        return candidates;
    }
    let is = |c: &String, unit: char| {
        c.split_once(unit)
            .is_some_and(|(n, r)| r == rest && n.chars().map(to_half).eq(hour.chars()))
    };
    if !candidates.first().is_some_and(|c| is(c, '次')) {
        return candidates;
    }
    if let Some(at) = candidates.iter().position(|c| is(c, '時')) {
        candidates[..=at].rotate_right(1);
    }
    candidates
}

const SHALL_WE: &str = "よっか";
const BEFORE_DAYS: [&str; 12] = [
    "延べ",
    "のべ",
    "だけ",
    "全て",
    "年明け",
    "休明け",
    "休み明け",
    "週明け",
    "月明け",
    "雨明け",
    "祭明け",
    "祝明け",
];

pub fn shall_we_before_the_fourth(reading: &str, mut candidates: Vec<String>) -> Vec<String> {
    let said = |s: &str| {
        s.trim_end_matches(['。', '！', '？', '!', '?', '…', 'ー', '～', '〜'])
            .len()
    };
    let stem_of = |s: &str| s[..said(s)].strip_suffix(SHALL_WE).map(str::to_string);
    let ends_a_verb =
        |s: &str| s.ends_with(|c| "えけせてねめれげぜでべ".contains(c)) || s.ends_with("おき");
    if !stem_of(reading).is_some_and(|s| ends_a_verb(&s)) {
        return candidates;
    }
    let Some(top) = candidates.first() else {
        return candidates;
    };
    let (text, end) = top.split_at(said(top));
    let Some(head) = text
        .strip_suffix('日')
        .and_then(|t| t.strip_suffix(['4', '４', '四']))
    else {
        return candidates;
    };
    let kanji = |c: char| crate::reading_align::is_kanji(c);
    let mut back = head.chars().rev();
    let (last, before) = (back.next(), back.next());
    let verb = match last {
        Some('て') => before.is_some_and(|c| kanji(c) && !"来見寝出経得着居".contains(c)),
        Some('で') | None => false,
        Some('き') => matches!(before, Some('お' | '起')),
        Some(c) => ends_a_verb(head) && !c.is_ascii(),
    };
    let form = if verb && !BEFORE_DAYS.iter().any(|w| head.ends_with(w)) {
        Some(format!("{head}{SHALL_WE}{end}"))
    } else if last.is_some_and(kanji) && last != Some('前') {
        candidates
            .iter()
            .find(|c| {
                stem_of(c).is_some_and(|s| {
                    let mut back = s.chars().rev();
                    ends_a_verb(&s) && back.nth(1).is_some_and(kanji)
                })
            })
            .cloned()
    } else {
        None
    };
    if let Some(form) = form {
        candidates.retain(|c| *c != form);
        candidates.insert(0, form);
    }
    candidates
}

pub fn wish_in_kana(reading: &str, context: &str, mut candidates: Vec<String>) -> Vec<String> {
    let said = reading.trim_end_matches(['、', '。', '，', '．', '！', '？', '…', 'ー']);
    let wish = matches!(said, "したいが" | "したいがな" | "したいし" | "したいしな");
    if !wish || !context.trim().is_empty() {
        return candidates;
    }
    let kana = |c: &String| c.starts_with(said);
    if let Some(at) = candidates.iter().position(kana) {
        candidates[..=at].rotate_right(1);
    }
    candidates
}

const NO_KANA_LEFT_OVER: &str = "がのをにへとでもはやかなねよさぞわおごえあうんこそど";
const LEFT_OVER_LOOKED_AT: usize = 5;
const LEFT_OVER_DEARER: f32 = 0.5;

pub fn no_kana_left_over_at_a_start(
    context: &str,
    mut candidates: Vec<String>,
    cost: impl Fn(&str) -> Option<f32>,
) -> Vec<String> {
    use crate::reading_align::is_kanji;
    let at_a_start = context
        .trim_end()
        .chars()
        .next_back()
        .is_none_or(|c| "。！？!?．".contains(c));
    let left_over = |c: &String| {
        let mut chars = c.chars();
        chars
            .next()
            .is_some_and(|c| ('ぁ'..='ゖ').contains(&c) && !NO_KANA_LEFT_OVER.contains(c))
            && chars.next().is_some_and(is_kanji)
    };
    if !at_a_start || !candidates.first().is_some_and(left_over) {
        return candidates;
    }
    let of_top = cost(&candidates[0]).unwrap_or(f32::INFINITY);
    let whole = |c: &String| {
        c.starts_with(is_kanji) && cost(c).is_some_and(|c| c + LEFT_OVER_DEARER <= of_top)
    };
    if let Some(at) = candidates.iter().take(LEFT_OVER_LOOKED_AT).position(whole) {
        candidates[..=at].rotate_right(1);
    }
    candidates
}

pub fn discount_after_percent(reading: &str, mut candidates: Vec<String>) -> Vec<String> {
    let percent = |c: char| matches!(c, '%' | '％');
    let after: Vec<&str> = reading.split(percent).skip(1).collect();
    let Some(top) = candidates.first() else {
        return candidates;
    };
    if top.chars().filter(|&c| percent(c)).count() != after.len() {
        return candidates;
    }
    let mut written = String::with_capacity(top.len() + 3);
    let mut kana = after.iter();
    let mut parts = top.split_inclusive(percent);
    written.extend(parts.next());
    for part in parts {
        let said = kana.next().copied().unwrap_or_default();
        let next: Vec<char> = part.chars().take(2).collect();
        let rest = |n: usize| part.chars().skip(n).collect::<String>();
        if said.starts_with("びき") && !part.is_empty() {
            let one = matches!(next[..], ['匹' | '疋' | '引'] | ['匹' | '疋' | '引', _])
                && next.get(1) != Some(&'き');
            written.push_str("引き");
            let rest = rest(if one { 1 } else { 2 });
            let mut left = rest.chars();
            let katakana = |c: Option<char>| c.filter(|c| matches!(c, 'ァ'..='ヶ' | 'ー'));
            let cut_word =
                katakana(left.next()).filter(|_| katakana(left.clone().next()).is_none());
            match said.chars().nth(2) {
                Some(c) if cut_word.is_some_and(|k| k as u32 == c as u32 + 0x60) => {
                    written.push(c);
                    written.push_str(left.as_str());
                }
                _ => written.push_str(&rest),
            }
        } else if said.starts_with("だい")
            && next.first() == Some(&'代')
            && !next
                .get(1)
                .is_some_and(|&c| crate::reading_align::is_kanji(c))
        {
            written.push('台');
            written.push_str(&rest(1));
        } else {
            written.push_str(part);
        }
    }
    if written != *top {
        candidates.retain(|c| *c != written);
        candidates.insert(0, written);
    }
    candidates
}

pub fn casual_end_in_hiragana(reading: &str, mut candidates: Vec<String>) -> Vec<String> {
    let mark = |c: char| "、。，．！？!?…ー".contains(c);
    let said = reading.trim_end_matches(mark);
    let end = ["っす", "っすね", "っすよ", "っすか", "っすわ", "っすよね"]
        .into_iter()
        .find(|end| said.ends_with(end));
    let Some(end) = end.filter(|end| said[..said.len() - end.len()].chars().count() >= 2) else {
        return candidates;
    };
    let katakana = |c: &String| {
        c.trim_end_matches(mark)
            .chars()
            .all(|c| matches!(c, '\u{30A1}'..='\u{30FA}' | 'ー'))
    };
    if !candidates.first().is_some_and(katakana) {
        return candidates;
    }
    let hiragana = |c: &String| c.trim_end_matches(mark).ends_with(end);
    if let Some(at) = candidates.iter().position(hiragana) {
        candidates[..=at].rotate_right(1);
    }
    candidates
}

const ILLNESS: [&str; 30] = [
    "病",
    "邪",
    "傷",
    "怪我",
    "熱",
    "痛",
    "薬",
    "医",
    "症",
    "炎",
    "喉",
    "咳",
    "腫",
    "骨",
    "肌",
    "体調",
    "早く治る",
    "お大事",
    "癌",
    "鬱",
    "虫歯",
    "寝た",
    "寝れば",
    "院",
    "患",
    "療",
    "けが",
    "ケガ",
    "かぜ",
    "カゼ",
];

const GOING_ON: &[&str] = &[
    "じゃあ",
    "それで",
    "これで",
    "こっちで",
    "そっちで",
    "次は",
    "まま",
    "全部",
];

pub(crate) fn reading_of_each(text: &str, reading: &str) -> Option<Vec<String>> {
    let text: Vec<char> = text.chars().collect();
    let reading: Vec<char> = reading.chars().map(to_half).collect();
    let ranges = crate::reading_align::align(&text, &reading)?;
    let said = |&(a, b): &(usize, usize)| reading[a..b].iter().collect();
    Some(ranges.iter().map(said).collect())
}

pub fn usual_verb_first(reading: &str, context: &str, mut candidates: Vec<String>) -> Vec<String> {
    let mends = reading.contains("なお");
    let scares = reading.contains("こわ") && !reading.contains("つよ");
    let Some(top) = candidates
        .first()
        .filter(|_| mends || scares || reading.contains("すすめ"))
    else {
        return candidates;
    };
    let ill = || {
        ILLNESS
            .iter()
            .any(|w| top.contains(w) || context.contains(w))
    };
    let of =
        |i: usize| !context.is_empty() && i == 0 && context.ends_with(['を', 'に', 'と', 'へ']);
    let begins = |i: usize| {
        let before = top[..i].chars().next_back();
        let because = top[..i]
            .strip_suffix("から")
            .is_some_and(|b| b.ends_with(['る', 'う', 'く', 'す', 'い', 'た', 'だ']));
        before.is_none_or(|c| "。．、，！？!?…\n ".contains(c)) && !of(i)
            || because
            || GOING_ON.iter().any(|w| top[..i].ends_with(w))
    };
    let read = scares
        .then(|| reading_of_each(top, reading))
        .flatten()
        .unwrap_or_default();
    let mut usual = String::with_capacity(top.len());
    let mut before = None;
    for (n, (i, c)) in top.char_indices().enumerate() {
        let after = &top[i + c.len_utf8()..];
        let is_scary = || read.get(n).is_none_or(|said| said.contains("こわ"));
        let verb = |ends: &str| after.starts_with(|c| ends.contains(c));
        let compound = before.is_some_and(|b| "政明統自完根法退主湯全難不".contains(b));
        usual.push(match c {
            '治' if mends && !compound && verb("らりるれろっしすさせそ") && !ill() => {
                '直'
            }
            '強' if scares && verb("いくかさ") && is_scary() => '怖',
            '勧' if begins(i)
                && after.strip_prefix('め').is_some_and(|rest| {
                    rest.is_empty() && !context.ends_with('の')
                        || rest.starts_with(|c| "てたるよろらなま".contains(c))
                        || ["といて", "といた", "とく", "とこ"]
                            .iter()
                            .any(|t| rest.starts_with(t))
                }) =>
            {
                '進'
            }
            _ => c,
        });
        before = Some(c);
    }
    if usual != *top {
        candidates.retain(|c| *c != usual);
        candidates.insert(0, usual);
    }
    candidates
}

fn ends_what_is_said(before: &str, kana: &str, after: &str) -> bool {
    let of_a_noun = |c: char| "のはがをにでとも".contains(c);
    let says = |c: char| matches!(c, 'ぁ'..='ゖ') && !of_a_noun(c);
    kana.starts_with(|c| "るかねよぞぜわなさ".contains(c))
        && before.ends_with(says)
        && (after.starts_with(|c| "、。，．！？!?…".contains(c)) || before.ends_with("すぎ"))
}

pub fn drawn_out_in_hiragana(
    reading: &str,
    mut candidates: Vec<String>,
    drawn_out: impl Fn(&str) -> bool,
) -> Vec<String> {
    let Some(top) = candidates.first().filter(|_| reading.contains('ー')) else {
        return candidates;
    };
    let katakana = |c: char| matches!(c, 'ァ'..='ヺ' | 'ー');
    let mut said = String::with_capacity(top.len());
    let mut rest = top.as_str();
    while let Some(start) = rest.find(|c| matches!(c, 'ァ'..='ヺ')) {
        let (before, from) = rest.split_at(start);
        let (word, after) = from.split_at(from.find(|c| !katakana(c)).unwrap_or(from.len()));
        let kana: String = word.chars().map(crate::reading_align::to_hira).collect();
        let casual = word.contains('ー')
            && reading.contains(&kana)
            && if kana.chars().nth(2).is_some() {
                drawn_out(&kana)
            } else {
                ends_what_is_said(before, &kana, after)
            };
        said.push_str(before);
        said.push_str(if casual { &kana } else { word });
        rest = after;
    }
    said.push_str(rest);
    if said != *top {
        candidates.retain(|c| *c != said);
        candidates.insert(0, said);
    }
    candidates
}

const DRAWN_OUT_KANA: std::ops::RangeInclusive<usize> = 2..=8;
const DRAWN_OUT_FROM: usize = 6;
const DRAWN_OUT_WORD: f32 = 15.0;
const DRAWN_OUT_NEAR: f32 = 2.0;
const DRAWN_OUT_LISTED: f32 = 4.0;
const DRAWN_OUT_FAR: f32 = 10.0;
const DRAWN_OUT_AT: usize = 2;
const LOANWORD_FIRST: usize = 4;
const DRAWN_OUT_APART: f32 = 1.0;
const USUAL_WORD: f32 = 11.0;

pub fn drawn_out_from_its_word(
    lexicon: &crate::lexicon::Lexicon,
    reading: &str,
    mut candidates: Vec<String>,
) -> Vec<String> {
    let word = reading.trim_end_matches('ー');
    let mark = &reading[word.len()..];
    if mark.is_empty()
        || !DRAWN_OUT_KANA.contains(&word.chars().count())
        || !word.chars().all(|c| ('ぁ'..='ゖ').contains(&c))
    {
        return candidates;
    }
    let words = lexicon.convert(word, DRAWN_OUT_FROM);
    let Some((plain, usual)) = words.first().filter(|w| w.1 <= DRAWN_OUT_WORD) else {
        return candidates;
    };
    let said = lexicon.is_a_drawn_out_word(reading);
    let loanword = || {
        let katakana = crate::kana_candidates::to_katakana(reading);
        lexicon.get(&katakana).iter().any(|e| e.reading == reading)
    };
    if !said && !loanword() {
        return candidates;
    }
    let plain_kanji = |w: &str| {
        let one_word = || lexicon.get(w).iter().any(|e| e.reading == word);
        w.chars().any(crate::reading_align::is_kanji)
            && !w.chars().any(|c| to_half(c).is_ascii_alphanumeric())
            && (!w.chars().any(numeral) || one_word())
    };
    let written: Vec<&(String, f32)> = words.iter().filter(|(w, _)| plain_kanji(w)).collect();
    if said {
        let kana = |c: &str| {
            c.chars()
                .all(|c| matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー'))
        };
        let read = |c: &str| lexicon.cost(c.trim_end_matches('ー'), word);
        let far = |c: &str| !kana(c) && read(c).is_none_or(|c| c > usual + DRAWN_OUT_FAR);
        if candidates.first().is_some_and(|top| far(top)) {
            let one_writing = match written[..] {
                [(w, _)] => w == plain,
                [(w, cost), (_, next), ..] => w == plain && next - cost >= DRAWN_OUT_APART,
                _ => false,
            };
            let whole = if one_writing {
                format!("{plain}{mark}")
            } else {
                reading.to_string()
            };
            candidates.retain(|c| *c != whole);
            candidates.insert(0, whole);
        }
        candidates.retain(|c| !c.chars().any(|c| to_half(c).is_ascii_alphabetic()));
    }
    let (most, dearest) = if said {
        (DRAWN_OUT_AT, usual + DRAWN_OUT_NEAR)
    } else {
        (LOANWORD_FIRST, USUAL_WORD.min(usual + DRAWN_OUT_NEAR))
    };
    let whole = |w: &(String, f32)| format!("{}{mark}", w.0);
    let listed = candidates
        .iter()
        .find(|c| {
            let mut near = written.iter().filter(|w| w.1 <= usual + DRAWN_OUT_LISTED);
            near.any(|w| **c == whole(w))
        })
        .cloned();
    let usual_one = || {
        let found = written.iter().find(|(_, c)| *c <= dearest);
        found.map(|w| whole(w))
    };
    if let Some(text) = listed.or_else(usual_one) {
        let at = most.min(candidates.len());
        if !candidates[..at].contains(&text) {
            candidates.retain(|c| *c != text);
            candidates.insert(at.min(candidates.len()), text);
        }
    }
    candidates
}

pub fn or_between_values(reading: &str, mut candidates: Vec<String>) -> Vec<String> {
    let half = |c: char| to_half(c).to_ascii_lowercase();
    let typed: String = reading.chars().map(half).collect();
    let Some(top) = candidates.first().filter(|_| typed.contains('か')) else {
        return candidates;
    };
    let mut said: Vec<char> = top.chars().collect();
    let read = reading_of_each(top, reading).unwrap_or_default();
    let no_digit = |c: &&char| !half(**c).is_ascii_digit();
    let mut last_or = false;
    for i in 1..said.len() {
        let (before, word, after) = (&said[..i], said[i], &said[i + 1..]);
        let left = half(before[i - 1]);
        if !(crate::reading_align::is_kanji(word) || word == 'カ') || !left.is_ascii_alphanumeric()
        {
            continue;
        }
        let day = word == '日';
        let counted = before.iter().rev().find(no_digit);
        let model =
            left.is_ascii_digit() && counted.is_some_and(|&c| half(c).is_ascii_alphabetic());
        let right = after.first().map(|&c| half(c));
        let or = match right.filter(char::is_ascii_alphanumeric) {
            Some(right) if typed.contains(&format!("{left}か{right}")) => {
                let next = after.iter().find(no_digit);
                let particle = next.is_none_or(|c| "でをにがはのともか、。？?".contains(*c));
                let number: String = after.iter().map(|&c| half(c)).collect();
                let number = &number[..number.bytes().take_while(u8::is_ascii_digit).count()];
                let either = next == Some(&'日')
                    && typed.contains(&format!("{left}か{number}か"))
                    && after[number.len()..]
                        .get(1)
                        .is_none_or(|c| "でをはが、。？?".contains(*c));
                !day || model
                    || right.is_ascii_alphabetic()
                    || (particle || either) && counted != Some(&'月')
            }
            Some(_) => false,
            None => day && (model || last_or) && typed.contains(&format!("{left}か")),
        };
        let or = or && read.get(i).is_none_or(|said| said.starts_with('か'));
        if or {
            said[i] = 'か';
        }
        last_or = or;
    }
    let said: String = said.into_iter().collect();
    if said != *top {
        candidates.retain(|c| *c != said);
        candidates.insert(0, said);
    }
    candidates
}

pub fn counters_after_digits(reading: &str, context: &str, candidates: Vec<String>) -> Vec<String> {
    let digit = |c: Option<char>| c.is_some_and(|c| to_half(c).is_ascii_digit());
    let counted = |text: &str, i: usize| {
        digit(text[..i].chars().next_back()) || i == 0 && digit(context.chars().next_back())
    };
    let read = ["まん", "ふん", "じかい"].iter().any(|kana| {
        reading
            .match_indices(kana)
            .any(|(i, _)| counted(reading, i))
    });
    if !read {
        return candidates;
    }
    let said = |text: String| {
        let wrong = [
            ("満開", "万回"),
            ("満点", "万点"),
            ("満天", "万点"),
            ("マンコ", "万個"),
            ("糞", "分"),
            ("次回", "次会"),
        ];
        let mut text = text;
        for (from, to) in wrong {
            let whole = |text: &str, i: usize| {
                let next = text[i + from.len()..].chars().next();
                from != "次回" || !next.is_some_and(crate::reading_align::is_kanji)
            };
            while let Some((i, _)) = text
                .match_indices(from)
                .find(|&(i, _)| counted(&text, i) && whole(&text, i))
            {
                text.replace_range(i..i + from.len(), to);
            }
        }
        text
    };
    let mut out: Vec<String> = Vec::with_capacity(candidates.len());
    for c in candidates {
        let c = said(c);
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

pub fn one_sound_in_whole(reading: &str, mut candidates: Vec<String>) -> Vec<String> {
    let small = |c: char| "ゃゅょぁぃぅぇぉャュョァィゥェォ".contains(c);
    if reading.chars().count() == 2 && reading.ends_with(small) {
        candidates.retain(|text| {
            let chars: Vec<char> = text.chars().collect();
            let is_split =
                |w: &[char]| small(w[1]) && (numeral(w[0]) || crate::reading_align::is_kanji(w[0]));
            !chars.windows(2).any(is_split)
        });
    }
    candidates
}

const PARTICLES_IN_KANJI: &[(char, &str)] = &[
    ('は', "波歯葉刃羽覇"),
    ('が', "画我賀蛾雅牙芽"),
    ('に', "二似煮荷尼弐"),
    ('と', "都戸途斗砥徒"),
    ('も', "藻喪裳"),
    ('の', "野之乃"),
    ('を', "尾緒雄"),
    ('へ', "屁辺"),
];
const WORD_AROUND: usize = 5;

pub fn drop_particles_in_kanji(
    mut candidates: Vec<String>,
    is_word: impl Fn(&str) -> bool,
) -> Vec<String> {
    let chars: Vec<Vec<char>> = candidates.iter().map(|c| c.chars().collect()).collect();
    let mut i = 0;
    candidates.retain(|_| {
        let (this, better) = (&chars[i], &chars[..i]);
        i += 1;
        let Some(at) = better.iter().find_map(|b| particle_in_kanji(b, this)) else {
            return true;
        };
        let from = at.saturating_sub(WORD_AROUND - 1);
        (from..=at).any(|start| {
            let ends = (at + 1).max(start + 2)..=this.len().min(start + WORD_AROUND);
            ends.into_iter()
                .any(|end| is_word(&this[start..end].iter().collect::<String>()))
        })
    });
    candidates
}

fn particle_in_kanji(better: &[char], text: &[char]) -> Option<usize> {
    if better.len() != text.len() || text.len() < 3 {
        return None;
    }
    let mut unlike = (0..text.len()).filter(|&i| better[i] != text[i]);
    let (at, None) = (unlike.next()?, unlike.next()) else {
        return None;
    };
    let spelt_out = || {
        better[0] == 'は'
            && better.iter().all(|&c| crate::reading_align::is_kana(c))
            && "にはもでの".contains(text[1])
    };
    let what_does = at == 0 && better[0] != 'の' && (matches!(text[1], 'が' | 'を') || spelt_out());
    let in_kanji = PARTICLES_IN_KANJI
        .iter()
        .any(|(kana, kanji)| better[at] == *kana && kanji.contains(text[at]));
    (in_kanji && !what_does).then_some(at)
}

const COUNTED: &str =
    "つカヵヶケ次進重乗色択連極種校型系万千億兆百十文字行列桁線通食泊発品組対勝敗打球手段級\
    課限節項条版棟室戸世代両束箱袋缶皿面幕場編巡周往厘升合坪畳里丁浪軸塁投拍音局尾輪葉株粒滴房基\
    機口戦審等流者親児女男強半国県都市町村区島駅層期学様辺角形体元値差膳報店箇大不兄姉弟妹冠";
const NUMBERED: &str = "第約計図表式例案型版章節項問題部組班期巻号編話成和正治";

pub fn drop_digits_out_of_place(reading: &str, mut candidates: Vec<String>) -> Vec<String> {
    if reading.chars().any(numeral) || !candidates.iter().skip(1).any(|c| has_digit(c)) {
        return candidates;
    }
    let chars: Vec<Vec<char>> = candidates
        .iter()
        .map(|c| c.chars().map(to_half).collect())
        .collect();
    let mut i = 0;
    candidates.retain(|_| {
        let kept = i == 0 || !has_digit_out_of_place(&chars[i], &chars[..i]);
        i += 1;
        kept
    });
    candidates
}

fn has_digit(text: &str) -> bool {
    text.chars().any(|c| to_half(c).is_ascii_digit())
}

fn has_digit_out_of_place(s: &[char], better: &[Vec<char>]) -> bool {
    let kanji = |c: char| crate::reading_align::is_kanji(c) || c == '々';
    let hira = |c: char| matches!(c, '\u{3041}'..='\u{3096}');
    let particle = |c: char| "とのはがをにでもやへか".contains(c);
    let counter = |c: char| COUNTERS.contains(c) || COUNTED.contains(c);
    let mut i = 0;
    while i < s.len() {
        let start = i;
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
        }
        if start == i {
            i += 1;
            continue;
        }
        let one_word = i == start + 1 || s[start..i] == ['1', '0'];
        let after = s.get(i).copied();
        if !one_word || after.is_some_and(|c| counter(c) || !(kanji(c) || hira(c))) {
            continue;
        }
        let stands_in = |b: &[char], fits: &dyn Fn(char) -> bool| {
            b.len() == s.len() + start + 1 - i
                && fits(b[start])
                && b[..start] == s[..start]
                && b[start + 1..] == s[i..]
        };
        let instead = |fits: fn(char) -> bool| better.iter().any(|b| stands_in(b, &fits));
        let value = s[start].to_digit(10).filter(|_| i == start + 1);
        let as_the_first = better.first().is_some_and(|b| {
            stands_in(b, &|c| match value {
                Some(_) => digit_said(c) == value,
                None => c == '十',
            })
        });
        let glued = start.checked_sub(1).is_some_and(|b| match s[b] {
            c if hira(c) => !particle(c) && !after.is_some_and(particle),
            c if kanji(c) => !NUMBERED.contains(c) && !(counter(c) && b > 0 && numeral(s[b - 1])),
            _ => false,
        });
        let first = as_the_first || s[start..i] == ['1'] && instead(|c| c == '一');
        let for_kana =
            !after.is_none_or(particle) && instead(|c| matches!(c, '\u{3041}'..='\u{3096}'));
        if glued && !first || for_kana {
            return true;
        }
    }
    false
}

pub fn numbers_for_kana_last(reading: &str, candidates: Vec<String>) -> Vec<String> {
    if reading.chars().any(numeral) {
        return candidates;
    }
    let chars: Vec<Vec<char>> = candidates.iter().map(|c| c.chars().collect()).collect();
    let last: Vec<bool> = chars
        .iter()
        .enumerate()
        .map(|(i, c)| {
            c.iter().any(|&c| to_half(c).is_ascii_digit())
                && chars[..i].iter().any(|better| number_for_kana(better, c))
        })
        .collect();
    let (mut kept, mut moved) = (Vec::with_capacity(candidates.len()), Vec::new());
    for (candidate, last) in candidates.into_iter().zip(last) {
        if last {
            moved.push(candidate);
        } else {
            kept.push(candidate);
        }
    }
    kept.append(&mut moved);
    kept
}

fn number_for_kana(better: &[char], candidate: &[char]) -> bool {
    let start = better
        .iter()
        .zip(candidate)
        .take_while(|(a, b)| a == b)
        .count();
    let Some(digits) = candidate[start..]
        .iter()
        .position(|&c| !to_half(c).is_ascii_digit())
        .or(Some(candidate.len() - start))
        .filter(|&n| n > 0)
    else {
        return false;
    };
    let rest = &candidate[start + digits..];
    better.len() == start + 1 + rest.len()
        && !numeral(better[start])
        && better[start + 1..] == *rest
        && !rest.first().is_some_and(|&c| COUNTERS.contains(c))
}

fn zero_said(reading: &[char]) -> bool {
    [['ぜ', 'ろ'], ['れ', 'い'], ['ま', 'る']]
        .iter()
        .any(|zero| reading.windows(2).any(|w| w == zero))
}

fn figures_for_places(s: &mut [char]) {
    for run in s.chunk_by_mut(|&a, &b| is_kanji_figure(a) && is_kanji_figure(b)) {
        if run.contains(&'〇') && run.iter().any(|&c| c != '〇') {
            for c in run {
                let at = "〇一二三四五六七八九".chars().position(|k| k == *c);
                *c = at.map_or(*c, |n| char::from(b'0' + n as u8));
            }
        }
    }
}

fn misreads_digits(candidate: &str, reading: &[char], typed: bool) -> bool {
    let mut s: Vec<char> = candidate.chars().map(to_half).collect();
    if !typed && !zero_said(reading) {
        figures_for_places(&mut s);
    }
    if particle_after_count(&s, reading) {
        return true;
    }
    if !s.iter().any(|c| c.is_ascii_digit()) {
        return false;
    }
    if !typed && digits_among_kana(&s) {
        return true;
    }
    if crate::reading_align::align(&s, reading).is_none() {
        return false;
    }
    !reads_numbers(&s, reading)
}

/// A run of digits after a hiragana that is no particle, at the end or
/// before a hiragana that is no particle or counter (ため2, よう9, これ2より).
fn digits_among_kana(s: &[char]) -> bool {
    const PARTICLES: &str = "とのはがをにでもやへ";
    let hira = |c: Option<&char>| c.is_some_and(|&c| matches!(c, '\u{3041}'..='\u{3096}'));
    let mut i = 0;
    while i < s.len() {
        if !s[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
        }
        let before = start.checked_sub(1).and_then(|b| s.get(b));
        let after = s.get(i);
        if hira(before)
            && !before.is_some_and(|&c| PARTICLES.contains(c))
            && (after.is_none()
                || (hira(after)
                    && !after.is_some_and(|&c| PARTICLES.contains(c) || "つかこず".contains(c))))
        {
            return true;
        }
    }
    false
}

/// Whether `s` reads as `r` with each run of digits not typed read as its
/// number (`drop_misread_digits`); kana and symbols as `reading_align`
/// matches them, other chars 1 to 4 reading chars each. A table of whether
/// `s[i..]` reads as `r[j..]`, filled from the end (not a recursion, which a
/// long text ran out of stack), for each kana or symbol and each run's
/// start; the caller has aligned the two (`reading_align::align`), which
/// bounds its size.
fn reads_numbers(s: &[char], r: &[char]) -> bool {
    use crate::reading_align::{anchor_matches, is_free};
    #[derive(PartialEq, Clone, Copy)]
    enum Kind {
        Anchor,
        Digit,
        Free,
    }
    let kinds: Vec<Kind> = s
        .iter()
        .map(|&c| match c {
            c if !is_free(c) => Kind::Anchor,
            c if c.is_ascii_digit() => Kind::Digit,
            _ => Kind::Free,
        })
        .collect();
    let width = r.len() + 1;
    let mut seen = vec![false; (s.len() + 1) * width];
    let mut todo = vec![(0, 0)];
    let latin = |c: Option<&char>| c.is_some_and(|c| c.is_ascii_alphabetic());
    while let Some((mut i, mut j)) = todo.pop() {
        while i < s.len() && kinds[i] == Kind::Anchor && j < r.len() && anchor_matches(s[i], r[j]) {
            i += 1;
            j += 1;
        }
        if i == s.len() {
            if j == r.len() {
                return true;
            }
            continue;
        }
        if kinds[i] == Kind::Anchor {
            continue;
        }
        let k = (i..s.len())
            .find(|&k| kinds[k] != kinds[i])
            .unwrap_or(s.len());
        let n = k - i;
        let mut go = |l: usize| {
            if !std::mem::replace(&mut seen[k * width + l], true) {
                todo.push((k, l));
            }
        };
        if kinds[i] == Kind::Free {
            (j + 1..=r.len().min(j + 4 * n)).for_each(go);
            continue;
        }
        if latin(i.checked_sub(1).and_then(|b| s.get(b))) || latin(s.get(k)) {
            // a name (MI6, えむあいしっくす): read as it may be
            (j + 1..=r.len().min(j + 4 * n)).for_each(&mut go);
        } else {
            let digits: String = s[i..k].iter().collect();
            let follower = s.get(k).copied();
            for (end, said) in crate::numbers::reading_ends(&digits, r, j) {
                let fits = match said {
                    crate::numbers::Said::Alone => true,
                    crate::numbers::Said::BeforeCounter(next) => {
                        follower.is_some_and(|f| {
                            !matches!(f, '\u{3041}'..='\u{3096}') || "かこつ".contains(f)
                        }) && (next.is_empty() || r.get(end).is_some_and(|c| next.contains(*c)))
                    }
                };
                if fits && end <= r.len() {
                    go(end);
                }
            }
        }
        if r.get(j..j + n).is_some_and(|t| t == &s[i..k]) {
            go(j + n);
        }
    }
    false
}

/// Drop the candidates of kana alone with a katakana char between hiragana
/// (or at an end next to one) that is no part of a katakana word: よロ and
/// ヨろ for よろ, コれまで, アり. `drop_script_flips` takes a kana between
/// two of the other script; these are the model's flips at a candidate's
/// end or before a small kana. A candidate with a kanji, a digit or a
/// symbol stays (ソ連), and so does a katakana word with hiragana after it
/// (メモる, ナントカしないとね). Over Bletilla-v0.1-small's lists it drops
/// 368 candidates of wiki_fresh_v2 and 10 of AJIMEE, no gold, EM1 the same.
pub fn drop_lone_katakana(candidates: Vec<String>) -> Vec<String> {
    candidates
        .into_iter()
        .filter(|c| !has_lone_katakana(c))
        .collect()
}

pub(crate) fn flips_script(text: &str) -> bool {
    has_script_flip(text) || has_lone_katakana(text)
}

fn has_lone_katakana(text: &str) -> bool {
    let hira = |c: char| matches!(c, '\u{3041}'..='\u{3096}');
    let kata = |c: char| matches!(c, '\u{30A1}'..='\u{30FA}') && !matches!(c, 'ヵ' | 'ヶ');
    let chars: Vec<char> = text.chars().collect();
    if !chars.iter().all(|&c| hira(c) || kata(c) || c == 'ー') {
        return false;
    }
    (0..chars.len()).any(|i| {
        let near = [
            i.checked_sub(1).map(|b| chars[b]),
            chars.get(i + 1).copied(),
        ];
        kata(chars[i])
            && !near.iter().flatten().any(|&c| kata(c) || c == 'ー')
            && near.iter().flatten().any(|&c| hira(c))
    })
}

/// What `order_engine_result` takes off the score of a candidate that
/// `mixes_numerals`.
pub const MIXED_NUMERALS: f32 = 5.0;

/// Whether a candidate writes its numbers both ways: in digits, and in
/// kanji right before 年, 月 or 日 (新暦八月1日, 一日の…10時間). A runner-up
/// writes them in digits throughout as the text does (8月1日, 1日), and the
/// one with both is scored down (`MIXED_NUMERALS`): on AJIMEE, whose
/// readings spell numbers in kana, Bletilla-v0.1-small's top 1 with the
/// lexicon 76.0 -> 77.5 together with `drop_broken_numbers` (+3, none lost),
/// with the reranker over the top 20 86.5 -> 87.0; wiki_fresh_v2 unchanged.
pub fn mixes_numerals(candidate: &str) -> bool {
    let chars: Vec<char> = candidate.chars().map(to_half).collect();
    chars.iter().any(|c| c.is_ascii_digit())
        && chars
            .windows(2)
            .any(|w| is_kanji_numeral(w[0]) && matches!(w[1], '年' | '月' | '日'))
}

/// Half-width form of a full-width ASCII char (U+FF01..U+FF5E), else `c`.
pub(crate) fn to_half(c: char) -> char {
    match c {
        '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFF01 + 0x21).unwrap_or(c),
        _ => c,
    }
}

/// Full-width form of a printable ASCII char, digits and letters included.
pub(crate) fn to_full_ascii(c: char) -> char {
    match c {
        '!'..='~' => char::from_u32(c as u32 - 0x21 + 0xFF01).unwrap_or(c),
        _ => c,
    }
}

/// The widths the text before the caret writes, each the last one seen:
/// `true` is full-width.
#[derive(Debug, Default)]
struct WidthHint {
    digit: Option<bool>,
    letter: Option<bool>,
    /// by the symbol's half-width form
    symbols: std::collections::HashMap<char, bool>,
}

impl WidthHint {
    fn of(context: &str) -> Self {
        let mut hint = Self::default();
        for c in context.chars() {
            let h = to_half(c);
            if !('!'..='~').contains(&h) {
                continue;
            }
            let full = h != c;
            if h.is_ascii_digit() {
                hint.digit = Some(full);
            } else if h.is_ascii_alphabetic() {
                hint.letter = Some(full);
            } else {
                hint.symbols.insert(h, full);
            }
        }
        hint
    }

    /// Whether a digit / letter is written full-width; `None` for a symbol.
    fn alnum_full(&self, c: char) -> Option<bool> {
        if c.is_ascii_digit() {
            Some(self.digit.unwrap_or(false))
        } else if c.is_ascii_alphabetic() {
            Some(self.letter.unwrap_or(false))
        } else {
            None
        }
    }
}

pub fn insert_listed_numbers(reading: &str, mut list: Vec<String>) -> Vec<String> {
    let listed = |s: &str| -> String {
        let chars: Vec<char> = s.chars().collect();
        let digit = |j: Option<usize>| {
            j.and_then(|j| chars.get(j))
                .is_some_and(|&c| to_half(c).is_ascii_digit())
        };
        let form = |(i, &c): (usize, &char)| match c {
            '/' | ',' if digit(i.checked_sub(1)) && digit(Some(i + 1)) => {
                if c == '/' {
                    '・'
                } else {
                    '、'
                }
            }
            c => c,
        };
        chars.iter().enumerate().map(form).collect()
    };
    if listed(reading) == reading {
        return list;
    }
    if let Some(text) = list.first().map(|top| listed(top)) {
        if !list.contains(&text) {
            list.insert(list.len().min(2), text);
        }
    }
    list
}

#[derive(PartialEq)]
enum Numerals {
    Digits,
    Kanji,
}

pub(crate) fn digit_said(c: char) -> Option<u32> {
    match c {
        '〇' => Some(0),
        c => c.to_digit(10).or_else(|| {
            "一二三四五六七八九"
                .chars()
                .position(|d| d == c)
                .map(|i| i as u32 + 1)
        }),
    }
}

fn in_digits(text: &str) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    let runs = || chars.chunk_by(|&a, &b| numeral(a) == numeral(b));
    let long = |run: &[char]| run.len() > 2 || run.iter().any(|&c| "十百千".contains(c));
    if !runs().any(|run| numeral(run[0]) && run[0] != '〇' && long(run)) {
        return None;
    }
    let mut out = String::new();
    for run in runs() {
        if numeral(run[0]) {
            match number_said(run)? {
                0 => out.push('0'),
                n => out.push_str(&crate::numbers::man(n)),
            }
        } else {
            out.extend(run);
        }
    }
    Some(out)
}

pub(crate) fn number_said(run: &[char]) -> Option<u64> {
    let (mut total, mut section, mut digits) = (0u64, 0u64, None::<u64>);
    for &c in run {
        if let Some(d) = digit_said(c) {
            digits = Some(
                digits
                    .unwrap_or(0)
                    .checked_mul(10)?
                    .checked_add(u64::from(d))?,
            );
            continue;
        }
        let (unit, large) = match c {
            '十' => (10, false),
            '百' => (100, false),
            '千' => (1000, false),
            '万' => (1_0000, true),
            '億' => (1_0000_0000, true),
            _ => (1_0000_0000_0000, true),
        };
        if large {
            section = section.checked_add(digits.take().unwrap_or(0))?.max(1);
            total = total.checked_add(section.checked_mul(unit)?)?;
            section = 0;
        } else {
            section = section.checked_add(digits.take().unwrap_or(1).checked_mul(unit)?)?;
        }
    }
    total.checked_add(section)?.checked_add(digits.unwrap_or(0))
}

fn numbers_said(text: &str) -> Option<(Numerals, String)> {
    let chars: Vec<char> = text.chars().map(to_half).collect();
    let digits = chars.iter().any(char::is_ascii_digit);
    let kanji = |set: &str| chars.iter().any(|&c| set.contains(c));
    let form = if digits && !kanji("〇一二三四五六七八九十") {
        Numerals::Digits
    } else if !digits && kanji("〇一二三四五六七八九十百千") {
        Numerals::Kanji
    } else {
        return None;
    };
    let mut said = String::new();
    for run in chars.chunk_by(|&a, &b| numeral(a) == numeral(b)) {
        if numeral(run[0]) {
            said.push_str(&number_said(run)?.to_string());
        } else {
            said.extend(run);
        }
    }
    Some((form, said))
}

fn counts(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let mut rest = &chars[..];
    for run in chars.chunk_by(|&a, &b| numeral(a) == numeral(b)) {
        rest = &rest[run.len()..];
        if !numeral(run[0]) {
            continue;
        }
        let first_of_all =
            run == ['一'] && rest.first() == Some(&'番') && rest.get(1) != Some(&'目');
        let counted = match rest.first() {
            Some(&c) => {
                COUNTERS.contains(c) || "つ丁代か箇%％".contains(c) || matches!(c, 'ァ'..='ヶ')
            }
            None => run.len() == chars.len(),
        };
        if first_of_all || !counted {
            return false;
        }
    }
    true
}

pub fn other_numerals_second(reading: &str, mut list: Vec<String>) -> Vec<String> {
    let Some((form, said)) = list
        .first()
        .filter(|top| top.chars().any(numeral) && counts(top))
        .and_then(|top| numbers_said(top))
    else {
        return list;
    };
    let said_so: Vec<char> = reading.chars().map(to_half).collect();
    let digits = (form == Numerals::Kanji)
        .then(|| in_digits(&list[0]))
        .flatten()
        .filter(|text| !misreads_digits(text, &said_so, false));
    let other = list.iter().skip(1).position(|c| match &digits {
        Some(text) => c.chars().map(to_half).eq(text.chars()),
        None => numbers_said(c).is_some_and(|(other, same)| other != form && same == said),
    });
    match other {
        Some(0) => {}
        Some(i) => {
            let text = list.remove(i + 1);
            list.insert(1, text);
        }
        None => {
            list.splice(1..1, digits);
        }
    }
    list
}

const WIDTH_TABLE: &str = include_str!("../data/symbol_width.tsv");

/// Whether Japanese text writes ASCII symbol `c` full-width with `beside`
/// (0, 1, 2) digits or letters right beside it (`data/symbol_width.tsv`).
pub(crate) fn usually_full(c: char, beside: usize) -> bool {
    static TABLE: OnceLock<HashMap<char, [u8; 3]>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        WIDTH_TABLE
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .filter_map(|l| {
                let mut f = l.split('\t');
                let c = f.next()?.chars().next()?;
                let mut pct = [0u8; 3];
                for p in &mut pct {
                    *p = f.next()?.parse().ok()?;
                }
                Some((c, pct))
            })
            .collect()
    });
    let c = if c == '<' && beside > 0 { '>' } else { c };
    table.get(&c).is_some_and(|p| p[beside.min(2)] > 50)
}

/// `symbol_width = "auto"`: every ASCII or full-width ASCII char of `cand`
/// in the width the text before the caret (`context`) uses.
///
/// - A digit / letter: the width of the last digit / letter of the context;
///   none there, half-width.
/// - A symbol between two digits / letters: full-width when Japanese text
///   usually writes it so there (`data/symbol_width.tsv`: （ in 1（2）),
///   else the width of the one before it (10:30, １０：３０, 1,000).
/// - Any other symbol: the width the context last wrote it in. Never written
///   there, full-width when Japanese text usually writes it so (凄い！,
///   （本当）, 50％), else the width of the digit / letter beside it (C#, Ｃ＃)
///   or half-width (" ' [ ] | -).
/// - But a symbol of English, in the width of the letters: one inside a
///   word (https://example.com, e.g), or at a word's edge in a sentence
///   with no Japanese before it (`Thank you!`, `hello, world`; これはGoogle！
///   is Japanese's).
pub fn auto_width(cand: &str, context: &str) -> String {
    let hint = WidthHint::of(context);
    let chars: Vec<char> = cand.chars().collect();
    let half: Vec<char> = chars.iter().map(|&c| to_half(c)).collect();
    let alnum_at = |j: Option<usize>| {
        j.and_then(|j| half.get(j))
            .and_then(|&n| hint.alnum_full(n))
    };
    let ascii = |j: usize| ('!'..='~').contains(&half[j]);
    let english = |i: usize| {
        // the word of ASCII chars around it
        let (mut a, mut b) = (i, i + 1);
        while a > 0 && ascii(a - 1) {
            a -= 1;
        }
        while b < half.len() && ascii(b) {
            b += 1;
        }
        if !half[a..b].iter().any(|c| c.is_ascii_alphabetic()) {
            return false;
        }
        let word = |part: &[char]| part.iter().any(char::is_ascii_alphanumeric);
        let inside = word(&half[a..i]) && word(&half[i + 1..b]);
        inside || {
            let before: String = context.chars().chain(chars[..i].iter().copied()).collect();
            let sentence = crate::mixed::sentence_of(&before);
            match half[i] {
                ':' => sentence.is_english() && !crate::mixed::colon_is_japanese(&before),
                '(' if half.get(i + 1).is_some_and(|c| !c.is_ascii()) => false,
                '!' | '?' | '(' | ')' => sentence.is_english(),
                _ => !sentence.japanese,
            }
        }
    };
    let mut full: Vec<bool> = (0..chars.len())
        .map(|i| {
            let h = half[i];
            ascii(i)
                && hint.alnum_full(h).unwrap_or_else(|| {
                    if english(i) {
                        return hint.letter.unwrap_or(false);
                    }
                    let (left, right) = (alnum_at(i.checked_sub(1)), alnum_at(Some(i + 1)));
                    let beside = left.or(right);
                    let n = usize::from(left.is_some()) + usize::from(right.is_some());
                    let by_text = || usually_full(h, n) || beside.unwrap_or(false);
                    if n == 2 {
                        by_text()
                    } else {
                        hint.symbols.get(&h).copied().unwrap_or_else(by_text)
                    }
                })
        })
        .collect();
    one_width(&half, &mut full, hint.letter.unwrap_or(false));
    (0..chars.len())
        .map(|i| match (ascii(i), full[i]) {
            (false, _) => chars[i],
            _ if is_stop(chars[i]) && !inside_ascii(&half, i) => chars[i],
            (true, true) => to_full_ascii(half[i]),
            (true, false) => half[i],
        })
        .collect()
}

fn one_width(half: &[char], full: &mut [bool], letters: bool) {
    let ends = |c: char| matches!(c, '!' | '?');
    let same = |a: char, b: char| a == b || ends(a) && ends(b);
    let mut i = 0;
    while i < half.len() {
        let n = half[i..].iter().take_while(|&&c| same(half[i], c)).count();
        if n > 1 && half[i].is_ascii_punctuation() {
            let width = full[if ends(half[i]) { i + n - 1 } else { i }];
            full[i..i + n].fill(width);
        }
        i += n;
    }
    for i in 1..half.len() {
        if matches!(
            [half[i - 1], half[i]],
            ['-' | '=', '>'] | ['<', '-' | '='] | ['>', '=']
        ) {
            full[i - 1..=i].fill(letters);
        }
    }
    let mut open: Vec<usize> = Vec::new();
    for (i, &c) in half.iter().enumerate() {
        match c {
            '(' | '[' | '{' => open.push(i),
            ')' | ']' | '}' => {
                let Some(o) = open
                    .pop()
                    .filter(|&o| matches!([half[o], c], ['(', ')'] | ['[', ']'] | ['{', '}']))
                else {
                    open.clear();
                    continue;
                };
                let call = o > 0
                    && half[o - 1].is_ascii_alphabetic()
                    && half[o..i].iter().all(char::is_ascii);
                full[o] = if call { letters } else { full[i] };
                full[i] = full[o];
            }
            _ => {}
        }
    }
}

/// Apply both rules to every candidate (dropping duplicates they create).
/// `context` is the text before the caret, for `SymbolWidth::Auto`.
const BY_DIGITS: &str = "%％°&＆#＃@＠~～〜*＊=＝+＋/／¥￥$＄:：";
const COUNTERS: &str =
    "人個本枚回円日月年時分秒度歳件台匹冊階番位倍杯点社名部歩割週号軒頭羽隻着足問章話巻席曲票";

const BETWEEN_NUMBERS: &str = "&＆~～〜*＊=＝+＋/／:：";

fn kanji_numeral(c: char) -> bool {
    "〇一二三四五六七八九十百千万億兆".contains(c)
}

pub(crate) fn numeral(c: char) -> bool {
    kanji_numeral(c) || c.is_ascii_digit() || ('０'..='９').contains(&c)
}

pub fn digits_by_symbols(reading: &str, text: &str) -> String {
    let t: Vec<char> = text.chars().collect();
    let ends_number =
        |x: usize| numeral(t[x]) || x > 0 && COUNTERS.contains(t[x]) && numeral(t[x - 1]);
    let before = |i: usize| {
        i > 0
            && BY_DIGITS.contains(t[i - 1])
            && (!BETWEEN_NUMBERS.contains(t[i - 1]) || i < 2 || ends_number(i - 2))
    };
    let after = |j: usize| {
        j < t.len()
            && BY_DIGITS.contains(t[j])
            && (!BETWEEN_NUMBERS.contains(t[j]) || j + 1 == t.len() || numeral(t[j + 1]))
    };
    let after_counter = |j: usize, k: usize| {
        if k != j + 1 || k >= t.len() || !BETWEEN_NUMBERS.contains(t[k]) {
            return false;
        }
        let n = (k + 1..t.len()).take_while(|&x| numeral(t[x])).count();
        n > 0 && t.get(k + 1 + n) == Some(&t[j])
    };
    let mut runs = Vec::new();
    let mut i = 0;
    while i < t.len() {
        if !kanji_numeral(t[i]) {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < t.len() && kanji_numeral(t[j]) {
            j += 1;
        }
        let k = (j..t.len())
            .find(|&k| !crate::reading_align::is_kanji(t[k]))
            .unwrap_or(t.len());
        let inside_word = i > 0 && crate::reading_align::is_kanji(t[i - 1]);
        let counted = k == j || COUNTERS.contains(t[j]);
        if counted && !inside_word && (before(i) || after(j) || after_counter(j, k)) {
            runs.push((i, j, k));
        }
        i = j;
    }
    if runs.is_empty() {
        return text.to_string();
    }
    let Some(starts) = crate::segments::char_starts(reading, text, None) else {
        return text.to_string();
    };
    let r: Vec<char> = reading.chars().collect();
    let mut out = String::new();
    let mut at = 0;
    for (i, j, k) in runs {
        let (a, e) = (starts[i], starts.get(k).copied().unwrap_or(r.len()));
        let value = (a + 1..=e).rev().find_map(|b| {
            let read: String = r[a..b].iter().collect();
            crate::numbers::kana_value(&read)
        });
        out.extend(&t[at..i]);
        match value {
            Some(v) => out.push_str(&v.to_string()),
            None => out.extend(&t[i..j]),
        }
        at = j;
    }
    out.extend(&t[at..]);
    out
}

fn mark_runs(s: &str) -> Vec<(char, usize, usize)> {
    let mut runs: Vec<(char, usize, usize)> = Vec::new();
    let mark = |c: char| is_symbol(c) && !c.is_whitespace();
    for (i, c) in s.chars().enumerate().filter(|&(_, c)| mark(c)) {
        let class = symbol_class(c);
        match runs.last_mut() {
            Some((of, start, n)) if *of == class && *start + *n == i => *n += 1,
            _ => runs.push((class, i, 1)),
        }
    }
    runs
}

fn restore_mark_runs(reading: &str, candidate: String) -> Option<String> {
    let typed = mark_runs(reading);
    if typed.iter().all(|&(_, _, n)| n < 2) || candidate.contains(['…', '‥']) {
        return Some(candidate);
    }
    let runs = mark_runs(&candidate);
    let chars: Vec<char> = candidate.chars().collect();
    let len = reading.chars().count();
    let same_place = |t: &(char, usize, usize), r: &(char, usize, usize)| {
        t.0 == r.0 && (t.1 == 0) == (r.1 == 0) && (t.1 + t.2 == len) == (r.1 + r.2 == chars.len())
    };
    if typed.len() != runs.len() || !typed.iter().zip(&runs).all(|(t, r)| same_place(t, r)) {
        let mut left = runs.iter();
        let kept = typed
            .iter()
            .filter(|&&(_, _, n)| n > 1)
            .all(|t| left.any(|r| t.2 == r.2 && same_place(t, r)));
        return kept.then_some(candidate);
    }
    let mut out = String::with_capacity(candidate.len());
    let mut at = 0;
    for (&(_, _, want), &(_, start, n)) in typed.iter().zip(&runs) {
        out.extend(&chars[at..start]);
        out.extend(std::iter::repeat_n(chars[start], want));
        at = start + n;
    }
    out.extend(&chars[at..]);
    Some(out)
}

pub fn apply(
    reading: &str,
    candidates: Vec<String>,
    width: SymbolWidth,
    context: &str,
    digits: bool,
) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    candidates
        .into_iter()
        .filter_map(|c| restore_mark_runs(reading, c))
        .map(|c| keep_reading_in_parens(reading, &restore_width(reading, &c, width)))
        .map(|c| {
            if digits {
                digits_by_symbols(reading, &c)
            } else {
                c
            }
        })
        .map(|c| match width {
            SymbolWidth::Auto => auto_width(&c, context),
            _ => c,
        })
        .filter(|c| seen.insert(c.clone()))
        .collect()
}

/// Character rules of the `[frontend]` config: touten / kuten style, the
/// middle dot and literal replacements. They run on the final list (after
/// `kana_candidates::arrange`), so the typed-reading entries get them too.
///
/// Only the ideographic / full-width / half-width-katakana forms of the
/// comma and period are rewritten, never ASCII `,` `.`, so numbers such as
/// `6.2` and `2,727` keep theirs.
#[derive(Debug, Clone, Default)]
pub struct CharRules {
    marks: Option<(char, char)>,
    middle_dot: bool,
    replacements: Vec<(String, String)>,
}

impl CharRules {
    pub fn from_frontend(f: &FrontendCfg) -> Self {
        Self {
            marks: f.punctuation.marks(),
            middle_dot: f.normalize_middle_dot,
            replacements: f
                .replacements
                .iter()
                .filter(|r| r.enabled && !r.from.is_empty())
                .map(|r| (r.from.clone(), r.to.clone()))
                .collect(),
        }
    }

    pub fn with_marks(&self, s: String) -> String {
        let Some((comma, period)) = self.marks else {
            return s;
        };
        if !s.contains(['、', '，', '。', '．']) {
            return s;
        }
        s.chars()
            .map(|c| match c {
                '、' | '，' => comma,
                '。' | '．' => period,
                _ => c,
            })
            .collect()
    }

    pub fn apply_one(&self, s: &str) -> String {
        let mut out: String = s
            .chars()
            .map(|c| match (c, self.marks) {
                ('、' | '，' | '､', Some((comma, _))) => comma,
                ('。' | '．' | '｡', Some((_, period))) => period,
                ('･' | '·' | '‧' | '⋅' | '∙', _) if self.middle_dot => '・',
                _ => c,
            })
            .collect();
        for (from, to) in &self.replacements {
            if out.contains(from.as_str()) {
                out = out.replace(from.as_str(), to);
            }
        }
        out
    }

    /// Apply to every candidate, dropping empty results and the duplicates
    /// the rules create (first occurrence wins).
    pub fn apply(&self, candidates: Vec<String>) -> Vec<String> {
        let mut seen = std::collections::HashSet::new();
        candidates
            .into_iter()
            .map(|c| self.apply_one(&c))
            .filter(|c| !c.is_empty() && seen.insert(c.clone()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{PunctuationStyle, Replacement};

    #[test]
    fn a_particle_written_in_kanji_is_not_listed() {
        let words = ["衝撃波", "映画", "今野", "煮だし", "問題"];
        let left = |list: &[&str]| {
            let list = list.iter().map(|c| c.to_string()).collect();
            drop_particles_in_kanji(list, |w| words.contains(&w)).join(" ")
        };
        for (list, want) in [
            (
                &["問題は", "問題波", "問題派", "問題歯"][..],
                "問題は 問題派",
            ),
            (&["人間はもっと", "人間波もっと"], "人間はもっと"),
            (&["ユーザーが", "ユーザー画"], "ユーザーが"),
            (&["に戻そう", "似戻そう", "2戻そう"], "に戻そう 2戻そう"),
            (&["にだして", "煮だして", "二だして"], "にだして 煮だして"),
            (
                &["ラヴィとコックス", "ラヴィ都コックス"],
                "ラヴィとコックス",
            ),
            (&["今のところ", "今野ところ"], "今のところ 今野ところ"),
            (&["衝撃は", "衝撃波"], "衝撃は 衝撃波"),
            (&["問題波", "問題は"], "問題波 問題は"),
            (&["木は", "木葉"], "木は 木葉"),
            (
                &["はがいたい", "歯がいたい", "葉がいたい"],
                "はがいたい 歯がいたい 葉がいたい",
            ),
            (&["にもかかわらず", "似もかかわらず"], "にもかかわらず"),
            (&["のがいい", "野がいい"], "のがいい"),
            (&["問題が", "問題は"], "問題が 問題は"),
            (&["は", "波"], "は 波"),
            (&[], ""),
        ] {
            assert_eq!(left(list), want);
        }
    }

    #[test]
    fn a_digit_glued_to_a_word_is_not_listed() {
        let left = |reading: &str, list: &[&str]| {
            let list = list.iter().map(|c| c.to_string()).collect();
            drop_digits_out_of_place(reading, list).join(" ")
        };
        for (reading, list, want) in [
            ("ぐたいてきに", &["具体的に", "具体的2"][..], "具体的に"),
            (
                "きほんてきには",
                &["基本的には", "基本的2は", "きほんてきには"],
                "基本的には きほんてきには",
            ),
            (
                "でーたきょうきゅうを",
                &["データ供給を", "データ強9を", "データ強９を"],
                "データ供給を",
            ),
            (
                "にほんごで",
                &["日本語で", "2本後で", "日本5で", "2本語で"],
                "日本語で 2本後で 2本語で",
            ),
            (
                "かってにけすよ",
                &["勝手に消すよ", "勝手2消すよ"],
                "勝手に消すよ",
            ),
            (
                "についての",
                &["についての", "2ついての"],
                "についての 2ついての",
            ),
            ("にかんしては", &["に関しては", "2関しては"], "に関しては"),
            (
                "ごかくにんください",
                &["ご確認ください", "5確認ください"],
                "ご確認ください",
            ),
            ("たいじゅうを", &["体重を", "耐10を"], "体重を"),
            ("ぐたいてきに", &["具体的2"], "具体的2"),
            ("には", &["には", "2は"], "には 2は"),
            ("ふたつ", &["二つ", "2つ"], "二つ 2つ"),
            (
                "りゆうはみっつ",
                &["理由は三つ", "理由は3つ"],
                "理由は三つ 理由は3つ",
            ),
            ("れべるに", &["レベルに", "レベル2"], "レベルに レベル2"),
            ("だいに", &["第二", "第2"], "第二 第2"),
            ("ずに", &["図に", "図2"], "図に 図2"),
            ("にほんいち", &["日本一", "日本1"], "日本一 日本1"),
            (
                "きおんにじゅうご",
                &["気温二十五", "気温25"],
                "気温二十五 気温25",
            ),
            ("さんがつふつか", &["三月二日", "3月2日"], "三月二日 3月2日"),
            ("さんたいに", &["三対二", "3対2"], "三対二 3対2"),
            (
                "やまださんきょうだい",
                &["山田三兄弟", "山田3兄弟"],
                "山田三兄弟 山田3兄弟",
            ),
            ("さんじげん", &["三次元", "3次元"], "三次元 3次元"),
            (
                "ばーじょん3に",
                &["バージョン3に", "番3に"],
                "バージョン3に 番3に",
            ),
        ] {
            assert_eq!(left(reading, list), want, "{reading}");
        }
        assert!(drop_digits_out_of_place("に", Vec::new()).is_empty());
    }

    #[test]
    fn a_word_drawn_out_is_listed_as_the_word_is_written() {
        let lexicon = crate::lexicon::Lexicon::from_table(
            "無理\tむり\t9.6\tnoun\n凄い\tすごい\t11.9\tadj\nすごい\tすごい\t10.7\tadj\n\
             了解\tりょうかい\t11.5\tnoun\n領海\tりょうかい\t13.0\tnoun\n好き\tすき\t8.8\tadjn\n\
             スキー\tすきー\t11.0\tnoun\nユーザー\tゆーざー\t9.0\tnoun\nだめ\tだめ\t11.3\tadjn\n\
             乙\tおつ\t14.0\tnoun\nカレー\tかれー\t11.0\tnoun\nお疲れ\tおつかれ\t13.2\tnoun\n\
             東京\tとうきょう\t8.0\tnoun\n強い\tこわい\t10.4\tadj\n怖い\tこわい\t11.0\tadj\n\
             ごめん\tごめん\t9.0\tint\n面\tめん\t9.0\tnoun\n五\tご\t2.0\tnoun\n\
             いく\tいく\t7.2\tverb\n行く\tいく\t9.1\tverb\n育\tいく\t12.7\tpropn\nタクシー\tたくしー\t10.0\tnoun\n\
             託し\tたくし\t13.3\tverb\n",
        );
        let listed = |reading: &str, list: &[&str]| {
            let list = list.iter().map(|c| c.to_string()).collect();
            drawn_out_from_its_word(&lexicon, reading, list).join(" ")
        };
        for (reading, list, want) in [
            ("むりー", &["むりー", "ムリー"][..], "むりー ムリー 無理ー"),
            ("むりー", &["無理ー", "むりー"], "無理ー むりー"),
            ("むりーー", &["むりーー"], "むりーー 無理ーー"),
            ("すごいー", &["すごE", "すごいー"], "すごいー 凄いー"),
            (
                "りょうかいー",
                &["良かE", "良かいー", "了解ー"],
                "了解ー 良かいー",
            ),
            (
                "おつかれー",
                &["乙カレー", "おつかれー", "オツカレー"],
                "お疲れー 乙カレー おつかれー オツカレー",
            ),
            ("すきー", &["スキー", "すきー"], "スキー すきー 好きー"),
            ("だめー", &["だめー", "ダメー"], "だめー ダメー"),
            (
                "こわいー",
                &["こわE", "強いー", "怖いー"],
                "こわいー 強いー 怖いー",
            ),
            ("ごめんー", &["ごめんー", "ゴメンー"], "ごめんー ゴメンー"),
            (
                "いくー",
                &["いくー", "イクー", "育ー", "行くー"],
                "いくー イクー 行くー 育ー",
            ),
            ("たくしー", &["タクシー", "たくしー"], "タクシー たくしー"),
            ("ゆーざー", &["ユーザー"], "ユーザー"),
            ("むり", &["無理"], "無理"),
            ("ー", &["ー"], "ー"),
            ("とうきょうー", &["東京ー"], "東京ー"),
        ] {
            assert_eq!(listed(reading, list), want, "{reading}");
        }
        assert!(drawn_out_from_its_word(&lexicon, "むりー", Vec::new()).len() == 1);
    }

    #[test]
    fn a_number_in_the_other_numerals_comes_second() {
        let order = |list: &[&str]| {
            super::other_numerals_second("", list.iter().map(|c| c.to_string()).collect()).join(" ")
        };
        assert_eq!(
            order(&["十二月二十四日", "12月廿四日", "12月二十四日", "12月24日"]),
            "十二月二十四日 12月24日 12月廿四日 12月二十四日"
        );
        assert_eq!(
            order(&["九時", "くじ", "クジ", "9時"]),
            "九時 9時 くじ クジ"
        );
        assert_eq!(order(&["１回", "一階", "一回"]), "１回 一回 一階");
        assert_eq!(order(&["千二百円", "先200円"]), "千二百円 1200円 先200円");
        assert_eq!(
            order(&["三万五千人", "3マン"]),
            "三万五千人 3万5000人 3マン"
        );
        for alone in ["〇〇〇円", "千八百屋", "二三日"] {
            assert_eq!(order(&[alone, "他"]), format!("{alone} 他"));
        }
        assert_eq!(
            order(&["1万2千円", "壱万円", "一万二千円"]),
            "1万2千円 一万二千円 壱万円"
        );
        assert_eq!(order(&["1200円", "店", "千二百円"]), "1200円 千二百円 店");
        assert_eq!(
            order(&["二千円", "2千円", "に千円"]),
            "二千円 2000円 2千円 に千円"
        );
        assert_eq!(order(&["三千円", "3千円", "3000円"]), "三千円 3000円 3千円");
        assert_eq!(
            order(&["二千円", "に千円", "２０００円"]),
            "二千円 ２０００円 に千円"
        );
        assert_eq!(order(&["二百五十", "に", "250"]), "二百五十 250 に");
        assert_eq!(order(&["一番目", "市", "1番目"]), "一番目 1番目 市");
        assert_eq!(order(&["一ヶ月", "一か月", "1ヶ月"]), "一ヶ月 1ヶ月 一か月");
        for left in [
            &["三日後", "3日後", "みっかご"][..],
            &["九時", "くじ", "8時"],
            &["九時", "くじ", "9児"],
            &["今日", "きょう", "1"],
            &["万が一", "まんがいち", "マンガイチ"],
            &["一意に", "一位に", "1意に"],
            &["一番楽", "一番ラク", "1番楽"],
            &["女子の二", "女子に", "女子の2"],
            &["99999999999999999999円", "円", "九円"],
        ] {
            assert_eq!(order(left), left.join(" "));
        }
        assert!(super::other_numerals_second("", Vec::new()).is_empty());
    }

    #[test]
    fn a_number_with_a_counter_is_offered_in_digits_where_its_reading_is_the_number() {
        let second = |reading: &str, top: &str| {
            let list = vec![top.to_string(), "他".to_string()];
            super::other_numerals_second(reading, list)[1].clone()
        };
        for (reading, top, digits) in [
            ("にじゅっぷん", "二十分", "20分"),
            ("さんじゅっぷん", "三十分", "30分"),
            ("さんびゃくにん", "三百人", "300人"),
            ("ひゃっかい", "百回", "100回"),
            ("せんかい", "千回", "1000回"),
            ("じゅうにん", "十人", "10人"),
        ] {
            assert_eq!(second(reading, top), digits, "{reading}");
        }
        for (reading, top) in [
            ("むかで", "百足"),
            ("ちとせ", "千歳"),
            ("おはこ", "十八番"),
            ("にさんにち", "二三日"),
        ] {
            assert_eq!(second(reading, top), "他", "{reading}");
        }
    }

    #[test]
    fn numbers_with_a_slash_or_a_comma_offer_the_listed_form_too() {
        let v = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            insert_listed_numbers("1/2がっき", v(&["1/2学期", "1/2楽器", "1/2がっき"])),
            v(&["1/2学期", "1/2楽器", "1・2学期", "1/2がっき"])
        );
        assert_eq!(
            insert_listed_numbers("1,2", v(&["1,2"])),
            v(&["1,2", "1、2"])
        );
        for plain in ["りんご・みかん", "3.5", "and/or"] {
            assert_eq!(insert_listed_numbers(plain, v(&["x1/2"])), v(&["x1/2"]));
        }
    }

    #[test]
    fn one_contracted_sound_is_not_split_between_a_kanji_and_a_kana() {
        let kept = |reading: &str, given: &[&str]| {
            let given = given.iter().map(|c| c.to_string()).collect();
            one_sound_in_whole(reading, given).join(" ")
        };
        assert_eq!(
            kept("みゃ", &["ミャ", "見ゃ", "みゃ", "身ャ", "2ゃ"]),
            "ミャ みゃ"
        );
        assert_eq!(kept("うぇ", &["ウェ", "右ぇ", "うぇ"]), "ウェ うぇ");
        assert_eq!(kept("しょ", &["所", "書", "しょ"]), "所 書 しょ");
        assert_eq!(kept("みゃあ", &["ミャア", "見ゃあ"]), "ミャア 見ゃあ");
    }

    #[test]
    fn numbers_beside_a_symbol_are_written_in_digits() {
        assert_eq!(digits_by_symbols("ごじゅう%おふ", "五十%オフ"), "50%オフ");
        assert_eq!(digits_by_symbols("いち/に", "一/二"), "1/2");
        assert_eq!(digits_by_symbols("さん〜ごにん", "三〜五人"), "3〜5人");
        assert_eq!(digits_by_symbols("じゅう%", "十%"), "10%");
        assert_eq!(
            digits_by_symbols("じゅうじ：さんじゅう", "十時：三十"),
            "十時：30"
        );
        assert_eq!(digits_by_symbols("ゆいいつ/", "唯一/"), "唯一/");
        assert_eq!(digits_by_symbols("/いっしょ", "/一緒"), "/一緒");
        assert_eq!(digits_by_symbols("/いっこ", "/一個"), "/1個");
        assert_eq!(digits_by_symbols("さんにん", "三人"), "三人");
        assert_eq!(digits_by_symbols("ぜんぶ/いちぶ", "全部/一部"), "全部/一部");
        assert_eq!(digits_by_symbols("いちぶ/ぜんぶ", "一部/全部"), "一部/全部");
        assert_eq!(digits_by_symbols("いちばん/にばん", "一番/二番"), "1番/2番");
        assert_eq!(digits_by_symbols("いちど/にど", "一度/二度"), "1度/2度");
        assert_eq!(
            digits_by_symbols("ひゃくえん/いっこ", "百円/一個"),
            "百円/1個"
        );
        assert_eq!(
            digits_by_symbols("もういちど/さいど", "もう一度/再度"),
            "もう一度/再度"
        );
        assert_eq!(
            apply(
                "ごじゅう%おふ",
                vec!["五十%オフ".into()],
                SymbolWidth::AsTyped,
                "",
                true
            ),
            ["50%オフ"]
        );
        assert_eq!(
            apply(
                "ごじゅう%おふ",
                vec!["五十%オフ".into()],
                SymbolWidth::AsTyped,
                "",
                false
            ),
            ["五十%オフ"]
        );
    }

    #[test]
    fn a_kana_in_the_wrong_script_between_two_drops_the_candidate() {
        let v = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let got = drop_script_flips(v(&[
            "続投が決まっ",
            "続投がキまっ",
            "デるタ",
            "依頼がクるように",
            "ゲームをプレイ",
            "あのテレビ",
            "ピリッとした",
            "カシの木",
            "寺ノ台",
            "コーヒー",
        ]));
        assert_eq!(
            got,
            v(&[
                "続投が決まっ",
                "ゲームをプレイ",
                "あのテレビ",
                "ピリッとした",
                "カシの木",
                "寺ノ台",
                "コーヒー",
            ])
        );
    }

    #[test]
    fn a_long_mark_is_of_the_script_of_the_kana_before_it() {
        let kept = |c: &str| !drop_script_flips(vec![c.to_string()]).is_empty();
        for c in [
            "よーしリリース準備するぞ",
            "うーんモジュールの依存",
            "さーてリリースする",
            "そーゆーコード",
            "らーめんセット",
            "データとデータ",
            "シンプルなコサイン類似度",
            "ヤバいバグ",
            "バグるケース",
        ] {
            assert!(kept(c), "{c}");
        }
        for c in [
            "よーシやるぞ",
            "スーぱーマーケット",
            "データきセット",
            "デーたベース",
            "デるタ",
            "ハなシタ",
            "コンなト",
        ] {
            assert!(!kept(c), "{c}");
        }
    }

    fn one(reading: &str, cand: &str, w: SymbolWidth) -> String {
        apply(reading, vec![cand.to_string()], w, "", true).remove(0)
    }

    fn auto(reading: &str, cand: &str, context: &str) -> String {
        apply(
            reading,
            vec![cand.to_string()],
            SymbolWidth::Auto,
            context,
            true,
        )
        .remove(0)
    }

    #[test]
    fn auto_width_without_context_writes_symbols_as_japanese_text_does() {
        assert_eq!(
            auto("すごい！（ほんとう）", "凄い!(本当)", ""),
            "凄い！（本当）"
        );
        assert_eq!(auto("10：30に", "10:30に", ""), "10:30に");
        assert_eq!(auto("50％", "50%", ""), "50％");
        assert_eq!(auto("（2020ねん）", "(2020年)", ""), "（2020年）");
        assert_eq!(auto("1，000えん", "1,000円", ""), "1,000円");
        // symbols Japanese text writes half-width
        assert_eq!(auto("＂ほげ＂と", "\"ほげ\"と", ""), "\"ほげ\"と");
        assert_eq!(auto("［ちゅう］", "[注]", ""), "[注]");
        assert_eq!(auto("ｃ＃で", "C#で", ""), "C#で");
        assert_eq!(auto("ｃ＃で", "C#で", "ＸＹＺ"), "Ｃ＃で");
        assert_eq!(auto("れい：", "例:", ""), "例：");
    }

    #[test]
    fn a_full_width_stop_typed_stays_after_japanese() {
        assert_eq!(auto("めざす．", "目指す。", ""), "目指す．");
        assert_eq!(auto("めざす．", "目指す。", "a, b. あ."), "目指す．");
        assert_eq!(auto("かいしゃくはOK．", "解釈はOK。", ""), "解釈はOK．");
        assert_eq!(auto("めざす，", "目指す、", "a, b."), "目指す，");
        assert_eq!(auto("3．5ばい", "3。5倍", ""), "3.5倍");
        assert_eq!(auto("1，000えん", "1、000円", ""), "1,000円");
        assert_eq!(auto("めざす。", "目指す。", "a. b."), "目指す。");
    }

    #[test]
    fn auto_width_follows_the_context() {
        // full-width digits before: digits and the symbols beside them too
        assert_eq!(
            auto("10：30に", "10:30に", "会議は１２時から"),
            "１０：３０に"
        );
        assert_eq!(auto("50％", "50%", "税率は１０％"), "５０％");
        // letters and digits are judged apart
        assert_eq!(auto("ABCと1", "ABCと1", "ＸＹＺと9"), "ＡＢＣと1");
        // a symbol on its own: as the context last wrote it
        assert_eq!(auto("すごい！", "凄い!", "やった!"), "凄い!");
        assert_eq!(auto("すごい！", "凄い!", "やった!よし！"), "凄い！");
        // the last one written wins
        assert_eq!(auto("1こ", "1個", "１つ、2つ"), "1個");
        assert_eq!(auto("1こ", "1個", "2つ、３つ"), "１個");
    }

    #[test]
    fn auto_width_writes_english_symbols_as_its_letters() {
        assert_eq!(
            auto("https://example.com", "https://example.com", ""),
            "https://example.com"
        );
        assert_eq!(auto("Thank you!", "Thank you!", "やった！"), "Thank you!");
        assert_eq!(auto("hello, world.", "hello, world.", ""), "hello, world.");
        // a URL inside Japanese too
        assert_eq!(
            auto("しょうさいはhttps://a.com", "詳細はhttps://a.com", ""),
            "詳細はhttps://a.com"
        );
        assert_eq!(auto("My DSL:", "My DSL:", "書けない。"), "My DSL：");
        assert_eq!(auto("My DSL:", "My DSL:", ""), "My DSL:");
        assert_eq!(auto("My DSL!", "My DSL!", "書けない。"), "My DSL！");
        assert_eq!(auto("My DSL!", "My DSL!", ""), "My DSL!");
        assert_eq!(auto("See http://a", "See http://a", "あ："), "See http://a");
        // full-width letters: their symbols too
        assert_eq!(auto("Ｏｋ！", "Ok!", "ＸＹＺ"), "Ｏｋ！");
        // English inside Japanese ends as Japanese does
        assert_eq!(
            auto("これはGoogle！", "これはGoogle!", ""),
            "これはGoogle！"
        );
    }

    #[test]
    fn auto_width_writes_marks_that_go_together_in_one_width() {
        for (cand, want) in [
            ("どこのホストのE?????", "どこのホストのE？？？？？"),
            ("これはAI!!です", "これはAI！！です"),
            ("これはAI!?です", "これはAI！？です"),
            ("AI???", "AI???"),
            ("AI(人口)の", "AI（人口）の"),
            ("AI(人", "AI（人"),
            ("それw(笑)", "それw（笑）"),
            ("API(REST)を", "API(REST)を"),
            ("これはfoo()です", "これはfoo()です"),
            ("これはfoo(x)です", "これはfoo(x)です"),
            ("これはC++です", "これはC++です"),
            ("これはC#です", "これはC#です"),
            ("日本->アメリカ", "日本->アメリカ"),
            ("Vue -> React", "Vue -> React"),
            ("明日=>来た", "明日=>来た"),
            ("(本当)", "（本当）"),
            ("本当)", "本当）"),
        ] {
            assert_eq!(auto_width(cand, ""), want);
        }
        assert_eq!(auto_width("(a)と(b)", "（あ)"), "(a)と(b)");
        assert_eq!(auto_width("X->Y", "ＡＢＣ"), "Ｘ－＞Ｙ");
    }

    #[test]
    fn auto_width_leaves_other_chars() {
        assert_eq!(auto("まる", "○", "ＡＢＣ"), "○");
        assert_eq!(auto("ほんとう、", "本当、", "１２３"), "本当、");
    }

    #[test]
    fn typed_width_comes_back() {
        assert_eq!(
            one("すごい！（ほんとう）", "凄い!(本当)", SymbolWidth::AsTyped),
            "凄い！（本当）"
        );
        assert_eq!(one("すごい！", "凄い!", SymbolWidth::Half), "凄い!");
        assert_eq!(one("すごい!", "凄い!", SymbolWidth::Full), "凄い！");
    }

    #[test]
    fn a_dropped_symbol_does_not_block_the_later_ones() {
        // the model dropped the colon; the ！ after it still comes back
        assert_eq!(
            one("じかん：いまから！", "時間今から!", SymbolWidth::AsTyped),
            "時間今から！"
        );
    }

    #[test]
    fn a_symbol_the_model_added_is_not_taken_for_a_typed_one() {
        // Aster-v1.2-small writes 括) for かっこ: the typed ） is the last one
        assert_eq!(
            one("れい：（かっこ）", "例:(括))", SymbolWidth::AsTyped),
            "例：（括)）"
        );
        // the typed colon sits between ひ and ふ, the model's own one at the end
        assert_eq!(one("ひ：ふ", "比:ふ:", SymbolWidth::AsTyped), "比：ふ:");
    }

    #[test]
    fn a_run_of_marks_keeps_its_length() {
        for (reading, raw, want) in [
            (
                "てすと、、、、、、、、",
                "テスト、、、、、、、、、",
                "テスト、、、、、、、、",
            ),
            (
                "てすと、、、、、、、、",
                "テスト、、、、、",
                "テスト、、、、、、、、",
            ),
            (
                "ええ、、、ね。。。。",
                "ええ、、ね。。。。。",
                "ええ、、、ね。。。。",
            ),
            ("ほんと！！！！", "本当!!!", "本当！！！！"),
            ("・・・・ね", "・・・ね", "・・・・ね"),
            ("てすと、、、", "テスト…", "テスト…"),
            ("てすと、だよ。", "テスト、、だよ。", "テスト、、だよ。"),
        ] {
            assert_eq!(one(reading, raw, SymbolWidth::AsTyped), want, "{reading}");
        }
    }

    #[test]
    fn a_candidate_that_loses_a_run_of_marks_is_dropped() {
        let all = |reading: &str, raw: &[&str]| {
            let raw = raw.iter().map(|s| s.to_string()).collect();
            apply(reading, raw, SymbolWidth::AsTyped, "", false)
        };
        assert_eq!(
            all(
                "OK、、、、、、、、ね、、",
                &["OK、、、、、、、、", "OK、、、、、、、ね、、", "OKね"]
            ),
            ["OK、、、、、、、、ね、、"]
        );
        assert_eq!(
            all(
                "ん、、、、ね",
                &["ん、、、、、", "ん、、、、", "ん、、、ね"]
            ),
            ["ん、、、、ね"]
        );
        assert_eq!(
            all("ん、、、、ね、", &["ん、、、、", "ん、、、、ね、"]),
            ["ん、、、、ね、"]
        );
        assert_eq!(
            all("「てすと」、、", &["『テスト』、、", "『テスト』"]),
            ["『テスト』、、"]
        );
        assert_eq!(all("てすと、だよ", &["テストだよ"]), ["テストだよ"]);
    }

    #[test]
    fn candidates_that_move_a_sentence_end_are_dropped() {
        let v = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // Shiran-v2 s7080's runners-up for a reading of two sentences
        let reading = "のてんらんかいにしゅってんした。1900ねん4がつ";
        assert_eq!(
            drop_moved_sentence_ends(
                reading,
                v(&[
                    "の展覧会に出展した。1900年4月",
                    "の展覧会に出展した『1900年4月",
                    "の展覧会に出展した1900年4月",
                    "の展覧会に出展したば1900年4月",
                    "の展覧会に出展した。。1900年4月",
                ])
            ),
            v(&["の展覧会に出展した。1900年4月"])
        );
        // full-width and half-width forms are the same ends; numbers and
        // URLs keep theirs
        assert_eq!(
            drop_moved_sentence_ends(
                "ほんとう？うん！",
                v(&["本当?うん!", "本当？うん", "本当、うん！"])
            ),
            v(&["本当?うん!"])
        );
        assert_eq!(
            drop_moved_sentence_ends("３．５ばい", v(&["3.5倍", "35倍"])),
            v(&["3.5倍"])
        );
        assert_eq!(
            drop_moved_sentence_ends("いいてんき", v(&["いい天気", "いい天気。"])),
            v(&["いい天気"])
        );
    }

    fn digits(reading: &str, cands: &[&str]) -> Vec<String> {
        drop_changed_digits(reading, cands.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn candidates_that_change_a_typed_number_are_dropped() {
        // shion-v4.10 for 19911225 and 11じ22ふん: CTC merges a repeated digit
        assert_eq!(
            digits(
                "19911225",
                &["199125", "1991125", "19911225", "１９９１１２２５"]
            ),
            ["19911225", "１９９１１２２５"]
        );
        assert_eq!(
            digits(
                "11じ22ふん",
                &[
                    "11時22分",
                    "11時に2分",
                    "11時2二分",
                    "1一時22分",
                    "11時229分"
                ]
            ),
            ["11時22分"]
        );
        assert_eq!(
            digits(
                "2025・11・22",
                &["2025/11/22", "2025・11・2二", "2025011・22"]
            ),
            ["2025/11/22"]
        );
        assert_eq!(digits("100まん", &["100万", "1000万", "10〇万"]), ["100万"]);
        assert_eq!(digits("3.14", &["3.14", "314"]), ["3.14"]);
        // a number from kana may come beside the typed ones
        assert_eq!(digits("2がつついたち", &["2月1日"]), ["2月1日"]);
        // no digit typed: nothing to keep
        assert_eq!(digits("いちばん", &["1番", "一番"]), ["1番", "一番"]);
    }

    fn numbers(reading: &str, cands: &[&str]) -> Vec<String> {
        drop_broken_numbers(reading, cands.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn numbers_half_in_digits_half_in_kanji_are_dropped() {
        // Bletilla-v0.1-small's lists on AJIMEE
        assert_eq!(
            numbers(
                "じゅうろくばんがい",
                &["16番街", "1六番街", "十六番街", "十6番街"]
            ),
            ["16番街", "十六番街"]
        );
        assert_eq!(
            numbers(
                "ごじゅっぽひゃっぽ",
                &["50歩100歩", "50歩1百歩", "5十歩100歩", "五十歩百歩"]
            ),
            ["50歩100歩", "五十歩百歩"]
        );
        // digits before 千万億兆 are how numbers are written
        assert_eq!(
            numbers(
                "さんぜんにん、いちまんごせん",
                &["3千人、1万5000", "3千人、1万5〇〇〇"]
            ),
            ["3千人、1万5000"]
        );
        // full-width digits too
        assert_eq!(numbers("じゅうさんさい", &["１３歳", "十３歳"]), ["１３歳"]);
    }

    #[test]
    fn a_zero_the_reading_does_not_have_is_dropped() {
        assert_eq!(
            numbers(
                "さんねんくがつじゅうごにち",
                &["03年9月15日", "3年9月15日", "3年09月15日"]
            ),
            ["3年9月15日"]
        );
        assert_eq!(
            numbers("せんごじゅうねん", &["戦後0年", "戦後10年"]),
            ["戦後10年"]
        );
        // read or typed, and a decimal's digits, stay
        assert_eq!(numbers("れいじ", &["0時", "零時"]), ["0時", "零時"]);
        assert_eq!(numbers("ぜろてんご", &["0.5"]), ["0.5"]);
        assert_eq!(numbers("0ばん", &["0番"]), ["0番"]);
        assert_eq!(numbers("いってんまるご", &["1.05"]), ["1.05"]);
        assert_eq!(numbers("にせんねん", &["2000年"]), ["2000年"]);
    }

    #[test]
    fn numbers_in_digits_and_kanji_before_a_date_unit_mix() {
        assert!(mixes_numerals("は新暦八月1日もしくは月遅れの九月1日"));
        assert!(mixes_numerals("、一日の将棋の勉強時間が10時間を超える"));
        assert!(mixes_numerals("一日の勉強時間が１０時間"));
        assert!(!mixes_numerals("は新暦8月1日もしくは月遅れの9月1日"));
        assert!(!mixes_numerals("九月一日"));
        // kanji numerals elsewhere are words
        assert!(!mixes_numerals("一人前になり、30も半ばにして"));
        assert!(!mixes_numerals("一時的に10人"));
    }

    fn misread(reading: &str, cands: &[&str]) -> Vec<String> {
        drop_misread_digits(reading, cands.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn digits_standing_for_kana_are_dropped() {
        assert_eq!(
            misread(
                "がっこうにいったときに",
                &[
                    "学校に行ったときに",
                    "学校に行ったとき2",
                    "学校にいったとき2",
                    "学校に1たときに",
                ]
            ),
            ["学校に行ったときに"]
        );
        assert_eq!(misread("よろ", &["よろ", "4路", "4ろ", "4炉"]), ["よろ"]);
        assert_eq!(misread("くけいじょう", &["9形状", "矩形状"]), ["矩形状"]);
        // the wrong number for its reading (AJIMEE)
        assert_eq!(
            misread("ごじゅっぽひゃっぽ", &["50歩100歩", "50歩10歩"]),
            ["50歩100歩"]
        );
        assert_eq!(
            misread("じゃっかんじゅうさんさい", &["若干13歳", "若干103歳"]),
            ["若干13歳"]
        );
    }

    #[test]
    fn kanji_figures_that_are_another_number_are_dropped() {
        assert_eq!(
            misread(
                "ひゃくごえん",
                &["百五円", "105円", "一〇〇五円", "一〇五円"]
            ),
            ["百五円", "105円", "一〇五円"]
        );
        assert_eq!(
            misread("ななじゅうごめーとる", &["75メートル", "七〇五メートル"]),
            ["75メートル"]
        );
        for (reading, kept) in [
            ("にせんにじゅうろくねん", "二〇二六年"),
            ("はつか", "二〇日"),
            ("まるまるさん", "〇〇さん"),
            ("いちまるいち", "一〇一"),
            ("100えん", "一〇〇円"),
            ("じゅうまんえん", "一〇万円"),
        ] {
            assert_eq!(misread(reading, &[kept]), [kept]);
        }
    }

    #[test]
    fn ten_is_no_layer_between_two_numerals() {
        assert_eq!(
            numbers(
                "ななじゅうごめーとる",
                &[
                    "75メートル",
                    "7重5メートル",
                    "7重五メートル",
                    "七重五メートル"
                ]
            ),
            ["75メートル"]
        );
        assert_eq!(
            numbers("にひゃくごじゅうえん", &["二百五十円", "二〇〇五十円"]),
            ["二百五十円"]
        );
        for (reading, kept) in [
            ("にじゅうさんじゅう", "二重三重"),
            ("にじゅうそう", "二重窓"),
            ("まるまるひゃっかてん", "〇〇百貨店"),
            ("せんきゅうひゃくきゅうじゅうねん", "一九九〇年"),
        ] {
            assert_eq!(numbers(reading, &[kept]), [kept]);
        }
    }

    #[test]
    fn te_after_a_stop_is_a_hand_before_what_one_does() {
        let does = |text: &str| ["実装", "変換"].iter().any(|w| text.starts_with(w));
        let listed = |reading: &str, context: &str, cands: &[&str]| {
            let cands = cands.iter().map(|s| s.to_string()).collect();
            hand_after_a_stop(reading, context, cands, does)
        };
        assert_eq!(
            listed(
                "みて。てじっそうの",
                "",
                &["見て。て実装の", "みて。て実装の", "見て。手実装の"]
            ),
            ["見て。手実装の", "見て。て実装の", "みて。て実装の"]
        );
        assert_eq!(
            listed("てへんかん", "確認した。", &["テ変換", "て返還"]),
            ["手変換", "テ変換", "て返還"]
        );
        for (reading, context, top, hand) in [
            ("てじっそうの", "", "て実装の", "手実装の"),
            ("これてじっそう？", "", "これて実装？", "これ手実装？"),
            ("ここはてじっそう", "", "ここはテ実装", "ここは手実装"),
            ("てあらって", "", "て洗って", "手洗って"),
            ("はみがいて", "", "は磨いて", "歯磨いて"),
            (
                "ぜんぶてへんかんした",
                "",
                "全部て変換した",
                "全部手変換した",
            ),
        ] {
            assert_eq!(listed(reading, context, &[top, "別"]), [hand, top, "別"]);
        }
        for (reading, context, top) in [
            ("てじっそうの", "食べ", "て実装の"),
            ("はみがいて", "床", "は磨いて"),
            ("つくれてじっそう", "", "作れて実装"),
            ("つくられてじっそう", "", "つくられて実装"),
            ("ぜんぶみてじっそう", "", "全部見て実装"),
            ("たべてじっそう", "、", "食べて実装"),
            ("てけっきょく", "。", "て結局"),
            ("みて。てみる", "", "見て。てみる"),
        ] {
            assert_eq!(listed(reading, context, &[top, "別"]), [top, "別"]);
        }
        assert!(listed("てじっそう", "。", &[]).is_empty());
    }

    #[test]
    fn a_noun_before_kitte_is_cut_unless_it_is_a_stamp() {
        let first = |reading: &str, cands: &[&str]| {
            let cands = cands.iter().map(|s| s.to_string()).collect();
            cut_before_a_stamp(reading, cands).remove(0)
        };
        let cut = first(
            "ぶらんちきって",
            &["ブランチ切手", "ブランチきって", "ブランチ切って"],
        );
        assert_eq!(cut, "ブランチ切って");
        for (reading, top, other) in [
            ("きねんきって", "記念切手", "記念切って"),
            ("84えんきって", "84円切手", "84円切って"),
            ("きって", "切手", "切って"),
            ("しーときって", "シート切手", "シート切って"),
            ("ふるいきって", "古い切手", "古い切って"),
            ("ぶらんちきって", "ブランチ切手", "ブランチ斬って"),
        ] {
            assert_eq!(first(reading, &[top, other]), top);
        }
        assert!(cut_before_a_stamp("きって", Vec::new()).is_empty());
    }

    #[test]
    fn a_noun_of_doing_goes_before_suru() {
        let listed = |cands: &[&str]| {
            what_one_does_before_suru(
                cands.iter().map(|s| s.to_string()).collect(),
                |w| ["委譲", "降下"].contains(&w),
                |w| ["異常", "以上", "効果"].contains(&w),
            )
        };
        assert_eq!(
            listed(&["解釈は異常するな", "解釈は以上するな", "解釈は委譲するな"]),
            ["解釈は委譲するな", "解釈は異常するな", "解釈は以上するな"]
        );
        for cands in [
            ["使用した", "委譲した"],
            ["効果しか", "降下しか"],
            ["効果がした", "降下がした"],
            ["異常する", "介錯は委譲する"],
        ] {
            assert_eq!(listed(&cands), cands);
        }
        assert!(listed(&[]).is_empty());
    }

    #[test]
    fn a_casual_ending_is_hiragana_first() {
        let listed = |reading: &str, cands: &[&str]| {
            casual_end_in_hiragana(reading, cands.iter().map(|s| s.to_string()).collect())
        };
        assert_eq!(
            listed("いくっす", &["イクッス", "いくっす", "行くっす"]),
            ["いくっす", "イクッス", "行くっす"]
        );
        assert_eq!(
            listed(
                "くるっすよ。",
                &["クルッスヨ。", "クルっすよ。", "来るっすよ。"]
            )[0],
            "クルっすよ。"
        );
        for (reading, cands) in [
            ("きっす", ["キッス", "きっす"]),
            ("だめっす", ["ダメっす", "だめっす"]),
            ("いくっす", ["イクッス", "行くッス"]),
            ("れっすん", ["レッスン", "れっすん"]),
        ] {
            assert_eq!(listed(reading, &cands), cands);
        }
    }

    #[test]
    fn a_word_drawn_out_in_speech_stays_in_hiragana() {
        let listed = |reading: &str, list: &[&str]| {
            let list = list.iter().map(|s| s.to_string()).collect();
            drawn_out_in_hiragana(reading, list, |kana| {
                matches!(kana, "おやすみー" | "ありがとー" | "だめー")
            })
        };
        assert_eq!(
            listed("おやすみー", &["オヤスミー", "おやすみー"]),
            ["おやすみー", "オヤスミー"]
        );
        assert_eq!(
            listed(
                "きょうもありがとー！",
                &["今日もアリガトー！", "今日も有りガトー！"]
            ),
            [
                "今日もありがとー！",
                "今日もアリガトー！",
                "今日も有りガトー！"
            ]
        );
        for (reading, list, top) in [
            (
                "こうせいぶひんたかすぎるー。",
                ["構成部品高すぎルー。", "構成部品高すぎるー。"],
                "構成部品高すぎるー。",
            ),
            (
                "やばすぎるー",
                ["ヤバすぎルー", "やば杉ルー"],
                "ヤバすぎるー",
            ),
            (
                "せいどきょうかするかー。",
                ["精度強化するカー。", "精度強化するかー。"],
                "精度強化するかー。",
            ),
            (
                "かれーのるー。",
                ["カレーのルー。", "カレーのるー。"],
                "カレーのルー。",
            ),
            ("しゅきー。", ["主キー。", "シュキー。"], "主キー。"),
            ("ふるいきー。", ["古いキー。", "古いきー。"], "古いキー。"),
            ("あたらしいさー", ["新しいサー", "新しいさー"], "新しいサー"),
        ] {
            assert_eq!(listed(reading, &list)[0], top);
        }
        for (reading, top) in [
            ("こーひー", "コーヒー"),
            ("だめ", "ダメ"),
            ("おやすみー", "お休みー"),
            ("だめでーたー", "ダメデーター"),
        ] {
            assert_eq!(listed(reading, &[top]), [top]);
        }
    }

    #[test]
    fn a_rule_leaves_what_is_read_otherwise_alone() {
        let v = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for (reading, top) in [
            ("こわいけどこころづよい", "怖いけど心強い"),
            ("こわいけどてごわい", "怖いけど手強い"),
        ] {
            assert_eq!(usual_verb_first(reading, "", v(&[top])), [top]);
        }
        for (reading, top) in [
            ("1か2、ひりつは1たい2", "1か2、比率は1対2"),
            ("A4かA3で1たい1", "A4かA3で1対1"),
        ] {
            assert_eq!(or_between_values(reading, v(&[top])), [top]);
        }
        for (reading, top) in [
            ("やがてあらいながされる", "やがて洗い流される"),
            ("それがやがてあらわれる", "それがやがて洗われる"),
            ("はてあらい", "はて洗い"),
        ] {
            assert_eq!(hand_after_a_stop(reading, "", v(&[top]), |_| false), [top]);
        }
        let hand = hand_after_a_stop("ははがてあらい", "", v(&["母がて洗い"]), |_| {
            false
        });
        assert_eq!(hand[0], "母が手洗い");
        assert_eq!(
            drop_broken_numbers("みえ1くのこうほしゃ", v(&["三重1区の候補者"])),
            ["三重1区の候補者"]
        );
        assert!(drop_broken_numbers("にじゅうさん", v(&["2重3"])).is_empty());
        assert_eq!(
            drop_misread_digits("1にち2さじ", v(&["1日2さじ", "1日2匙"])),
            ["1日2さじ", "1日2匙"]
        );
        assert_eq!(
            drop_misread_digits("3がつ5にちに", v(&["3月5日に", "3月5日2"])),
            ["3月5日に"]
        );
        assert_eq!(
            drop_digits_out_of_place("しんどごじゃく", v(&["震度五弱", "震度5弱", "震度後弱"])),
            ["震度五弱", "震度5弱", "震度後弱"]
        );
        assert_eq!(
            other_numerals_second("にじゅうじれいふん", v(&["二十時〇分"])),
            ["二十時〇分", "20時0分"]
        );
    }

    #[test]
    fn things_are_mended_and_work_goes_on_unless_the_text_says_otherwise() {
        let first = |reading: &str, context: &str, top: &str| {
            usual_verb_first(reading, context, vec![top.to_string()]).remove(0)
        };
        for (reading, context, top, usual) in [
            ("なおった", "", "治った", "直った"),
            (
                "さいきどうしたらなおった",
                "",
                "再起動したら治った",
                "再起動したら直った",
            ),
            ("ぜんぶなおして", "", "全部治して", "全部直して"),
            ("すすめてくれ", "それでいいよ", "勧めてくれ", "進めてくれ"),
            ("ok。すすめてくれ", "", "ok。勧めてくれ", "ok。進めてくれ"),
            ("じゃあすすめて", "", "じゃあ勧めて", "じゃあ進めて"),
            ("つぎはすすめてくれ", "", "次は勧めてくれ", "次は進めてくれ"),
            ("すすめといて", "", "勧めといて", "進めといて"),
            ("おばけがこわい", "", "お化けが強い", "お化けが怖い"),
            ("じゃあすすめ", "", "じゃあ勧め", "じゃあ進め"),
            (
                "くるからすすめておいて",
                "",
                "くるから勧めておいて",
                "くるから進めておいて",
            ),
        ] {
            assert_eq!(first(reading, context, top), usual);
            let list = usual_verb_first(reading, context, vec![top.into(), usual.into()]);
            assert_eq!(list, [usual, top]);
        }
        for (reading, context, top) in [
            ("かぜがなおった", "", "風邪が治った"),
            ("なおった？", "病院に行ってきた。", "治った？"),
            ("ねたらなおった", "", "寝たら治った"),
            ("はやくなおるといいね", "", "早く治るといいね"),
            ("なお、とうちする", "", "なお、統治する"),
            ("せいじをなおす", "", "政治を直す"),
            ("すすめてくれ", "この本を", "勧めてくれ"),
            ("ともだちにすすめて", "", "友達に勧めて"),
            ("すすめどおり", "", "勧めどおり"),
            ("すすめというか", "", "勧めというか"),
            ("こわいしつよい", "", "怖いし強い"),
            ("てごわい", "", "手強い"),
            ("すすめ", "学問の", "勧め"),
            ("がくもんのすすめ", "", "学問の勧め"),
            ("ともだちからすすめられた", "", "友達から勧められた"),
            ("みせですすめていた", "", "店で勧めていた"),
            ("おすすめ", "", "お勧め"),
        ] {
            assert_eq!(first(reading, context, top), top);
        }
    }

    #[test]
    fn a_ka_between_two_values_is_or() {
        let first = |reading: &str, top: &str| {
            super::or_between_values(reading, vec![top.to_string()])[0].clone()
        };
        for (reading, top, want) in [
            ("1か2", "1課2", "1か2"),
            ("3か4", "3日4", "3か4"),
            ("3か4で", "3日4で", "3か4で"),
            ("A4かA3", "A4日A3", "A4かA3"),
            ("A4か", "A4日", "A4か"),
            ("USBかHDMI", "USB化HDMI", "USBかHDMI"),
            ("USBか", "USB化", "USB化"),
            ("3Dか", "3D化", "3D化"),
            ("2か", "2日", "2日"),
            ("2か3じ", "2日3時", "2日3時"),
            ("12がつ3か4", "12月3日4", "12月3日4"),
            ("2かかん", "2日間", "2日間"),
            ("1だい2かい", "1台2回", "1台2回"),
            ("1か2か", "1日2日", "1か2か"),
            ("10か20かで", "10日20日で", "10か20かで"),
            ("2か3かかかる", "2日3日かかる", "2日3日かかる"),
            ("2か3かの", "2日3日の", "2日3日の"),
            ("12がつ3か4か", "12月3日4日", "12月3日4日"),
        ] {
            assert_eq!(first(reading, top), want, "{reading}");
        }
        let list = ["1課2", "1か2", "1カ2"].map(str::to_string).to_vec();
        assert_eq!(
            super::or_between_values("1か2", list),
            ["1か2", "1課2", "1カ2"]
        );
    }

    #[test]
    fn man_and_fun_after_digits_are_counters() {
        let listed = |reading: &str, context: &str, list: &[&str]| {
            let list = list.iter().map(|s| s.to_string()).collect();
            counters_after_digits(reading, context, list)
        };
        assert_eq!(
            listed("100まんかい", "", &["100満開", "100万回", "100万階"]),
            ["100万回", "100万階"]
        );
        assert_eq!(listed("まんてん", "累計５", &["満点"]), ["万点"]);
        assert_eq!(listed("ふんげんしゅ", "5", &["糞厳守"]), ["分厳守"]);
        assert_eq!(listed("ふんだと", "5つ", &["糞だと"]), ["糞だと"]);
        assert_eq!(
            listed("3まんこのねじ", "", &["3マンコのネジ"]),
            ["3万個のネジ"]
        );
        assert_eq!(
            listed("2じかいにいく", "", &["2次回に行く", "2次会に行く"]),
            ["2次会に行く"]
        );
        assert_eq!(listed("2じかいとう", "", &["2次回答"]), ["2次回答"]);
        for (reading, context, top) in [
            ("まんかい", "", "満開"),
            ("さくらがまんかい", "2", "桜が満開"),
            ("10てんまんてん", "", "10点満点"),
            ("2まんまんてん", "", "2万満点"),
        ] {
            assert_eq!(listed(reading, context, &[top]), [top]);
        }
    }

    #[test]
    fn a_number_and_its_counter_are_a_short_count() {
        for reading in ["3こ", "1ど", "５じ", "12わ", "2い"] {
            assert!(is_a_short_count(reading), "{reading}");
        }
        for reading in ["3", "こ", "3が", "3ほ", "3ここ", "3kこ", "ここ", ""] {
            assert!(!is_a_short_count(reading), "{reading}");
        }
    }

    #[test]
    fn shall_we_is_not_the_fourth_day() {
        let first = |reading: &str, list: &[&str]| {
            let list = list.iter().map(|c| c.to_string()).collect();
            shall_we_before_the_fourth(reading, list).join(" ")
        };
        assert_eq!(
            first("しらべよっか", &["調べ4日", "調べ四日", "調べよっか"]),
            "調べよっか 調べ4日 調べ四日"
        );
        assert_eq!(
            first("たてよっか。", &["立て4日。"]),
            "立てよっか。 立て4日。"
        );
        assert_eq!(
            first("おきよっか", &["おき4日", "起き四日"]),
            "おきよっか おき4日 起き四日"
        );
        assert_eq!(
            first("みせよっか", &["店4日", "みせよっか", "見せよっか"]),
            "見せよっか 店4日 みせよっか"
        );
        for (reading, list) in [
            ("よっか", ["4日", "よっか"]),
            ("さんがつよっか", ["3月4日", "3月よっか"]),
            ("としあけよっか", ["年明け4日", "年明けよっか"]),
            ("まえよっか", ["前4日", "前よっか"]),
            ("のべよっか", ["延べ4日", "述べよっか"]),
            ("それだけよっか", ["それだけ4日", "それだけよっか"]),
            ("とうきょうへよっか", ["東京へ4日", "東京へよっか"]),
            ("きてよっか", ["来て四日", "来てよっか"]),
            ("たべよっか", ["食べよっか", "食べ4日"]),
        ] {
            assert_eq!(first(reading, &list), list.join(" "), "{reading}");
        }
    }

    #[test]
    fn an_hour_comes_before_an_order() {
        let v = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let got = |reading: &str, context: &str, list: &[&str]| {
            hours_before_orders(reading, context, v(list))
        };
        assert_eq!(
            got("3じ", "", &["3次", "3時", "3字"]),
            v(&["3時", "3次", "3字"])
        );
        assert_eq!(
            got("3じに", "明日", &["3次に", "3自に", "3時に"]),
            v(&["3時に", "3次に", "3自に"])
        );
        for (reading, context, list) in [
            ("3じ", "第", ["3次", "3時"]),
            ("25じ", "", ["25次", "25時"]),
            ("3じかい", "", ["3次会", "3時会"]),
            ("だい3じ", "", ["第3次", "第3時"]),
            ("3じ", "", ["3字", "3時"]),
            ("じ", "", ["次", "時"]),
        ] {
            assert_eq!(got(reading, context, &list), v(&list), "{reading}");
        }
    }

    #[test]
    fn pieces_are_counted_after_a_number() {
        let first = |reading: &str, context: &str, list: &[&str]| {
            let list = list.iter().map(|c| c.to_string()).collect();
            super::pieces_after_a_number(reading, context, list).join(" ")
        };
        let kono = ["この", "子の", "個の"];
        assert_eq!(first("この", "3", &kono), "個の この 子の");
        assert_eq!(first("この", "基板１０", &kono), "個の この 子の");
        assert_eq!(first("こ", "5", &["子", "個"]), "個 子");
        assert_eq!(first("こめ", "2", &["コメ", "個目"]), "個目 コメ");
        for before in ["", "3 ", "3つ", "v"] {
            assert_eq!(first("この", before, &kono), "この 子の 個の");
        }
        assert_eq!(first("これ", "3", &["これ", "個れ"]), "これ 個れ");
        assert_eq!(first("この", "3", &["この"]), "この");
    }

    #[test]
    fn a_sentence_starts_with_no_kana_left_over_from_a_word() {
        let cost = |c: &str| match c {
            "く持っている" => Some(19.9),
            "曇っている" => Some(16.9),
            "に合っている" => Some(18.0),
            "似合っている" => Some(17.2),
            "み合う" => Some(12.0),
            "見合う" => Some(11.8),
            _ => None,
        };
        let first = |context: &str, list: &[&str]| {
            let list = list.iter().map(|c| c.to_string()).collect();
            no_kana_left_over_at_a_start(context, list, cost)[0].clone()
        };
        let cloudy = ["く持っている", "くもっている", "曇っている"];
        assert_eq!(first("", &cloudy), "曇っている");
        assert_eq!(first("昨日は雨。", &cloudy), "曇っている");
        assert_eq!(first("空が", &cloudy), "く持っている");
        assert_eq!(first("", &["く持っている", "くもっている"]), "く持っている");
        assert_eq!(first("", &["に合っている", "似合っている"]), "に合っている");
        assert_eq!(first("", &["み合う", "見合う"]), "み合う");
        assert!(no_kana_left_over_at_a_start("", Vec::new(), cost).is_empty());
    }

    #[test]
    fn a_discount_is_written_so_after_a_percent_sign() {
        for (reading, top, want) in [
            ("50%びき", "50%美姫", "50%引き"),
            ("50％びきで", "50％匹で", "50％引きで"),
            ("20%びき", "20%引", "20%引き"),
            ("20%びきの", "20%引きの", "20%引きの"),
            ("30％びきのしょうひん", "30％美姫の商品", "30％引きの商品"),
            ("10%か20%びき", "10%か20%ビキ", "10%か20%引き"),
            ("10%びきになる", "10%ビキニなる", "10%引きになる"),
            ("10%びきセール", "10%ビキセール", "10%引きセール"),
            ("10%びきせーる", "10%美姫セール", "10%引きセール"),
            ("30%だいの", "30%代の", "30%台の"),
            ("100%だいじょうぶ", "100%大丈夫", "100%大丈夫"),
            ("50%だいたい", "50%代替", "50%代替"),
            ("3びき", "3匹", "3匹"),
        ] {
            let list = discount_after_percent(reading, vec![top.into(), "他".into()]);
            assert_eq!(list[0], want, "{reading}");
            assert_eq!(list.last().unwrap(), "他", "{reading}");
        }
        assert!(discount_after_percent("50%びき", Vec::new()).is_empty());
    }

    #[test]
    fn a_wish_with_nothing_before_it_is_kana_first() {
        let listed = |reading: &str, context: &str, cands: &[&str]| {
            let cands = cands.iter().map(|s| s.to_string()).collect();
            wish_in_kana(reading, context, cands)
        };
        assert_eq!(
            listed("したいが", "", &["死体が", "したいが", "シタイガ"]),
            ["したいが", "死体が", "シタイガ"]
        );
        assert_eq!(
            listed("したいし、", "", &["した医師、", "下医師、", "したいし、"]),
            ["したいし、", "した医師、", "下医師、"]
        );
        for (reading, context, top) in [
            ("したいが", "川で見つかった", "死体が"),
            ("したいし", "診察", "した医師"),
            ("したいがみつかる", "", "死体が見つかる"),
            ("したい", "", "死体"),
        ] {
            assert_eq!(listed(reading, context, &[top, reading]), [top, reading]);
        }
        assert_eq!(listed("したいが", "", &["死体が"]), ["死体が"]);
    }

    #[test]
    fn a_number_standing_for_kana_goes_below_the_other_candidates() {
        for (reading, cands, listed) in [
            (
                "きほんてきに",
                vec!["基本的に", "基本的2", "基本てきに"],
                vec!["基本的に", "基本てきに", "基本的2"],
            ),
            (
                "さきにかいけつ",
                vec!["先に解決", "先２解決", "先2解決", "さきに解決"],
                vec!["先に解決", "さきに解決", "先２解決", "先2解決"],
            ),
            (
                "にほんごにゅうりょく",
                vec!["日本語入力", "日本5入力", "日本ご入力"],
                vec!["日本語入力", "日本ご入力", "日本5入力"],
            ),
            (
                "いちにちじゅう",
                vec!["一日中", "一日10", "1日中"],
                vec!["一日中", "1日中", "一日10"],
            ),
        ] {
            let cands = cands.into_iter().map(String::from).collect();
            assert_eq!(numbers_for_kana_last(reading, cands), listed, "{reading}");
        }
        for (reading, cands) in [
            ("いっかい", vec!["一回", "1回", "一階"]),
            ("にわりびき", vec!["に割引", "2割引", "二割引"]),
            ("もんだいに", vec!["問題2", "問題に", "もんだい2"]),
            ("もんだい2に", vec!["問題2に", "問題22", "問題2二"]),
            ("きゅうまいめ", vec!["球枚目", "9枚目"]),
        ] {
            let cands: Vec<String> = cands.into_iter().map(String::from).collect();
            assert_eq!(
                numbers_for_kana_last(reading, cands.clone()),
                cands,
                "{reading}"
            );
        }
    }

    #[test]
    fn a_number_standing_for_the_particle_after_a_count_is_dropped() {
        for (reading, cands, kept) in [
            ("3がつ5にちに", vec!["3月5日に", "3月5日2", "3月5日二"], 1),
            ("10じに", vec!["10時に", "10時2"], 1),
            ("さんがつに、", vec!["三月に、", "3月2、", "三月二、"], 1),
            ("いちばんにする", vec!["1番にする", "1番2する"], 1),
            ("さんがつふつか", vec!["3月2日", "三月二日"], 2),
            ("みっかふたつ", vec!["3日2つ", "三日二つ"], 2),
            ("もんだいに", vec!["問題に", "問題2", "問題二"], 3),
            ("いったいに", vec!["1対2", "一対二"], 2),
            ("いちにちに、さんかい", vec!["1日2、3回", "一日二、三回"], 2),
        ] {
            assert_eq!(misread(reading, &cands), cands[..kept], "{reading}");
        }
    }

    #[test]
    fn numbers_read_as_numbers_stay() {
        for (reading, cand) in [
            ("にがつ", "2月"),
            ("よにん", "4人"),
            ("いっかい", "1回"),
            ("さんぜんにん", "3千人"),
            ("ついたち", "1日"),
            ("はつか", "20日"),
            ("みっか", "3日"),
            ("よっか", "4日"),
            ("じゅうよっか", "14日"),
            ("ひとつ", "1つ"),
            ("もうひとつ", "もう1つ"),
            ("ふたり", "2人"),
            ("はたち", "20歳"),
            ("よじ", "4時"),
            ("しがつ", "4月"),
            ("くがつ", "9月"),
            ("しちじ", "7時"),
            ("にじゅうよじかん", "24時間"),
            ("ひゃっかい", "100回"),
            ("いっかげつ", "1か月"),
            ("いっかげつ", "1ヶ月"),
            ("しじゅうかた", "40肩"),
            ("いちまん", "1万"),
            ("いっちょう", "1兆"),
            ("じゅっぷん", "10分"),
            ("はっさい", "8歳"),
            ("ろっぴゃくにん", "600人"),
            ("はっせんえん", "8000円"),
            ("にせんごねん", "2005年"),
            ("せんきゅうひゃくきゅうじゅういちねん", "1991年"),
            ("いちきゅうはちよん", "1984"),
            ("ぜろいちにぜろ", "0120"),
            ("いったいいち", "1対1"),
            ("こたえはに", "答えは2"),
            ("えむあいしっくす", "MI6"),
            ("ごじゅっせんちめーとる", "50cm"),
            ("さんてんご", "3.5"),
            ("2がつ", "2月"),
            ("じゅうさんさい", "１３歳"),
        ] {
            assert_eq!(misread(reading, &[cand]), [cand], "{reading}");
        }
    }

    #[test]
    fn a_lone_katakana_among_hiragana_is_dropped() {
        let v = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            drop_lone_katakana(v(&[
                "よろ",
                "よロ",
                "ヨろ",
                "ヨロ",
                "コれまで",
                "メモる",
                "ナントカしないとね",
                "ソ連",
                "ピリッとした",
            ])),
            v(&[
                "よろ",
                "ヨロ",
                "メモる",
                "ナントカしないとね",
                "ソ連",
                "ピリッとした"
            ])
        );
    }

    fn drop(reading: &str, cands: &[&str]) -> Vec<String> {
        drop_untyped_symbols(reading, cands.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn candidates_with_untyped_symbols_are_dropped() {
        // Aster-v1.2-small for すうじときごう
        assert_eq!(
            drop(
                "すうじときごう",
                &[
                    "数字と:",
                    "数字と)",
                    "数字と号",
                    "数字と記:",
                    "数字と  ",
                    "数字と記号"
                ]
            ),
            ["数字と号", "数字と記号"]
        );
        assert_eq!(
            drop(
                "めーるあどれす",
                &[
                    "メールアドレス",
                    "メール アドレス",
                    "メール・アドレス",
                    "メールアドレ〓"
                ]
            ),
            ["メールアドレス"]
        );
        assert_eq!(
            drop("そうですか", &["そうですか", "そうですか？"]),
            ["そうですか"]
        );
    }

    #[test]
    fn typed_symbols_are_allowed_as_often_as_typed() {
        // either width / style of a typed symbol
        assert_eq!(drop("はい、そう。", &["はい，そう．"]), ["はい，そう．"]);
        // the model's extra ) for かっこ is one more than typed
        assert_eq!(
            drop("れい：（かっこ）", &["例：（括)）", "例：（括弧）"]),
            ["例：（括弧）"]
        );
        // a typed ー allows a hyphen
        assert_eq!(drop("3ー4", &["3-4"]), ["3-4"]);
    }

    #[test]
    fn a_separator_between_digits_is_part_of_the_number() {
        assert_eq!(
            drop("ろくてんにぱーせんと", &["6。2パーセント", "6。2パーセン%"]),
            ["6.2パーセント"]
        );
        assert_eq!(drop("にせんななひゃくにじゅうなな", &["2、727"]), ["2,727"]);
        // a typed full-width comma put back by restore_width stays
        assert_eq!(drop("1，000えん", &["1，000円"]), ["1，000円"]);
    }

    #[test]
    fn a_typed_comma_the_engine_wrote_as_touten_comes_back() {
        // Aster-v1.2-small via the engine's normalization: `,` -> `、`
        assert_eq!(
            one(
                "ねだん：￥1，000（ぜいこみ）",
                "値段:¥1、000(税込)",
                SymbolWidth::AsTyped
            ),
            "値段：￥1，000（税込）"
        );
        // a touten the model wrote on its own stays
        assert_eq!(
            one("1，000えん、やすい", "1、000円、安い", SymbolWidth::AsTyped),
            "1，000円、安い"
        );
    }

    #[test]
    fn a_full_width_form_from_the_engine_is_matched_too() {
        assert_eq!(one("すごい！", "凄い！", SymbolWidth::Half), "凄い!");
    }

    #[test]
    fn model_symbols_are_left_alone() {
        // the reading has no full-width symbol: 6.2 and 2,727 stay as the model wrote them
        assert_eq!(one("ろくてんに", "6.2", SymbolWidth::AsTyped), "6.2");
        assert_eq!(
            one("にせんななひゃく", "2,727円", SymbolWidth::Full),
            "2,727円"
        );
    }

    #[test]
    fn reading_annotation_stays_kana() {
        let r = "しほろちょう（しほろちょう）は";
        assert_eq!(
            one(r, "士幌町(士幌町)は", SymbolWidth::AsTyped),
            "士幌町（しほろちょう）は"
        );
    }

    #[test]
    fn other_parentheses_are_converted() {
        let r = "けっか（ちゅうりゃく）";
        assert_eq!(one(r, "結果(中略)", SymbolWidth::AsTyped), "結果（中略）");
    }

    #[test]
    fn group_count_mismatch_is_left_alone() {
        let r = "しほろちょう（しほろちょう）";
        assert_eq!(one(r, "士幌町", SymbolWidth::AsTyped), "士幌町");
    }

    #[test]
    fn duplicates_are_dropped() {
        let r = "しほろちょう（しほろちょう）";
        let got = apply(
            r,
            vec!["士幌町(士幌町)".into(), "士幌町(志幌町)".into()],
            SymbolWidth::AsTyped,
            "",
            true,
        );
        assert_eq!(got, vec!["士幌町（しほろちょう）".to_string()]);
    }

    fn rules(punctuation: PunctuationStyle, middle_dot: bool, repl: &[(&str, &str)]) -> CharRules {
        CharRules::from_frontend(&FrontendCfg {
            punctuation,
            normalize_middle_dot: middle_dot,
            replacements: repl
                .iter()
                .map(|(f, t)| Replacement {
                    from: f.to_string(),
                    to: t.to_string(),
                    enabled: true,
                })
                .collect(),
            ..FrontendCfg::default()
        })
    }

    #[test]
    fn punctuation_styles_leave_ascii_numbers_alone() {
        let s = "はい、そう。6.2と2,727，よ．";
        assert_eq!(rules(PunctuationStyle::AsIs, false, &[]).apply_one(s), s);
        assert_eq!(
            rules(PunctuationStyle::CommaPeriod, false, &[]).apply_one(s),
            "はい，そう．6.2と2,727，よ．"
        );
        assert_eq!(
            rules(PunctuationStyle::CommaKuten, false, &[]).apply_one(s),
            "はい，そう。6.2と2,727，よ。"
        );
        assert_eq!(
            rules(PunctuationStyle::TotenPeriod, false, &[]).apply_one(s),
            "はい、そう．6.2と2,727、よ．"
        );
        assert_eq!(
            rules(PunctuationStyle::TotenKuten, false, &[]).apply_one(s),
            "はい、そう。6.2と2,727、よ。"
        );
    }

    #[test]
    fn middle_dot_variants_and_replacements() {
        let r = rules(PunctuationStyle::AsIs, true, &[("～", "〜"), ("", "x")]);
        assert_eq!(r.apply_one("A･B·C‧D⋅E∙F"), "A・B・C・D・E・F");
        assert_eq!(r.apply_one("1～2"), "1〜2");
        let off = rules(PunctuationStyle::AsIs, false, &[]);
        assert_eq!(off.apply_one("A･B"), "A･B");
    }

    #[test]
    fn disabled_replacements_are_skipped_and_duplicates_dropped() {
        let mut f = FrontendCfg {
            punctuation: PunctuationStyle::CommaPeriod,
            ..FrontendCfg::default()
        };
        f.replacements.push(Replacement {
            from: "a".into(),
            to: "b".into(),
            enabled: false,
        });
        let r = CharRules::from_frontend(&f);
        assert_eq!(
            r.apply(vec!["a、b".into(), "a，b".into(), "c".into()]),
            vec!["a，b".to_string(), "c".to_string()]
        );
    }
}
