//! Segments of a conversion from the engine's analysis of it (`--analyzer`:
//! its words, with their readings and parts of speech), where the char
//! alignment alone (`segments`) cuts compound verbs (申し|出る, 引き|続き)
//! and leaves runs uncut (パリオリンピックに、なでしこ).
//!
//! Each word is placed on the reading by the cheapest way the words read as
//! it: a word by its own reading, by one of its other readings (what the
//! analysis says the path costs more with it), or as written when it holds
//! no kanji; a word whose ASCII digits lead (16年 じゅうろくねん) by the
//! digits and a tail of its reading, one whose digits trail by a head of
//! its reading and the digits; a reading that differs only by voicing
//! (ほんかわ for ほんがわ) costs [`VOICE`] more. Where they do, each char's
//! reading start is kept within its word's (the engine can emit a kanji a
//! char off: ま|ほうの for 魔法の), else the engine's are kept.
//!
//! A segment starts at a word that stands on its own (a noun, verb,
//! adjective, adverb, ...) unless it leans on the word before, after
//! KWDLC's bunsetsu: a 非自立可能 word after て / で, a noun or a verb (い
//! of ている, し of 保管し, 始め of 働き始め), a noun after a noun or a
//! prefix, ある after で (である), ともに after と, a suffix, a particle,
//! an auxiliary, punctuation; a numeral after a numeral starts one (2000年|
//! 3月|24日), so does an opening bracket. Over KWDLC's dev sentences (the
//! rules picked there; the engine's char positions where its top is the
//! sentence) the boundaries' F1 is 94.3, the char alignment's 85.4; over its
//! test sentences 94.4 against 83.4.

use std::collections::HashMap;

use crate::engine_client::Word;
use crate::reading_align::{is_kanji, unvoiced};
use crate::segments::Segment;

/// Cost of a reading that differs from a word's only by voicing.
pub const VOICE: i32 = 1000;

fn hira(s: &str) -> Vec<char> {
    use unicode_normalization::UnicodeNormalization;
    s.nfkc().map(crate::reading_align::to_hira).collect()
}

fn is_digit(c: char) -> bool {
    c.is_ascii_digit()
}

/// What `w` can read as: (chars, cost).
fn options(w: &Word) -> Vec<(Vec<char>, i32)> {
    let s = hira(&w.surface);
    let mut readings: Vec<(Vec<char>, i32)> = Vec::new();
    if let Some(r) = &w.reading {
        readings.push((hira(r), 0));
    }
    readings.extend(w.alts.iter().map(|(r, d)| (hira(r), *d)));
    let mut out = readings.clone();
    if !s.iter().any(|&c| is_kanji(c)) {
        out.push((s.clone(), 0));
    }
    let lead = s.iter().take_while(|&&c| is_digit(c)).count();
    let trail = s.iter().rev().take_while(|&&c| is_digit(c)).count();
    for (r, d) in &readings {
        if lead > 0 && lead < s.len() {
            // 16年 じゅうろくねん: 16 and a tail of the reading
            for k in 1..r.len() {
                out.push((s[..lead].iter().chain(&r[k..]).copied().collect(), *d));
            }
        } else if trail > 0 && trail < s.len() {
            for k in 1..r.len() {
                out.push((
                    r[..k]
                        .iter()
                        .chain(&s[s.len() - trail..])
                        .copied()
                        .collect(),
                    *d,
                ));
            }
        }
    }
    out.retain(|(o, _)| !o.is_empty());
    out
}

/// The reading char each word starts at, by the cheapest way the words
/// read as `reading`; `None` when no way does.
pub fn word_starts(words: &[Word], reading: &str) -> Option<Vec<usize>> {
    let r = hira(reading);
    let mut at = 0;
    let mut starts = Vec::with_capacity(words.len());
    let mut remaining = words.iter().map(options).peekable();
    while let Some(opts) = remaining.peek() {
        let width = opts.first()?.0.len();
        if opts.iter().any(|(o, _)| o.len() != width)
            || !opts.iter().any(|(o, _)| r[at..].starts_with(o))
        {
            break;
        }
        starts.push(at);
        at += width;
        remaining.next();
    }
    if remaining.peek().is_none() {
        return (at == r.len()).then_some(starts);
    }
    let ru: Vec<char> = r.iter().map(|&c| unvoiced(c)).collect();
    // reading position -> (cost, each word's start so far)
    let mut best: HashMap<usize, (i64, Vec<usize>)> = HashMap::from([(at, (0, starts))]);
    for opts in remaining {
        let mut next: HashMap<usize, (i64, Vec<usize>)> = HashMap::new();
        for (&p, (c, path)) in &best {
            for (o, d) in &opts {
                let q = p + o.len();
                if q > r.len() {
                    continue;
                }
                let e = if r[p..q] == o[..] {
                    *d
                } else if ru[p..q].iter().copied().eq(o.iter().map(|&c| unvoiced(c))) {
                    d + VOICE
                } else {
                    continue;
                };
                let cost = c + i64::from(e);
                if next.get(&q).is_none_or(|(b, _)| cost < *b) {
                    let mut path = path.clone();
                    path.push(p);
                    next.insert(q, (cost, path));
                }
            }
        }
        if next.is_empty() {
            return None;
        }
        best = next;
    }
    best.remove(&r.len()).map(|(_, path)| path)
}

pub fn misread(words: &[Word], reading: &str) -> Vec<usize> {
    let lower =
        |v: Vec<char>| -> Vec<char> { v.into_iter().map(|c| c.to_ascii_lowercase()).collect() };
    let r = lower(hira(reading));
    let ru: Vec<char> = r.iter().map(|&c| unvoiced(c)).collect();
    let n = words.len();
    if n == 0 {
        return Vec::new();
    }
    let opts: Vec<Vec<Vec<char>>> = words
        .iter()
        .map(|w| options(w).into_iter().map(|(o, _)| lower(o)).collect())
        .collect();
    let reads = |p: usize, o: &[char]| {
        let q = p + o.len();
        q <= r.len()
            && (r[p..q] == o[..] || ru[p..q].iter().copied().eq(o.iter().map(|&c| unvoiced(c))))
    };
    let mut fwd: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    fwd[0].push(0);
    for i in 0..n {
        let mut next: Vec<usize> = fwd[i]
            .iter()
            .flat_map(|&p| {
                opts[i]
                    .iter()
                    .filter(move |o| reads(p, o))
                    .map(move |o| p + o.len())
            })
            .collect();
        next.sort_unstable();
        next.dedup();
        fwd[i + 1] = next;
    }
    if fwd[n].contains(&r.len()) {
        return Vec::new();
    }
    let mut bwd: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    bwd[n].push(r.len());
    for i in (0..n).rev() {
        let mut prev: Vec<usize> = bwd[i + 1]
            .iter()
            .flat_map(|&q| {
                opts[i]
                    .iter()
                    .filter(move |o| o.len() <= q && reads(q - o.len(), o))
                    .map(move |o| q - o.len())
            })
            .collect();
        prev.sort_unstable();
        prev.dedup();
        bwd[i] = prev;
    }
    let head = (0..=n).rev().find(|&i| !fwd[i].is_empty()).unwrap_or(0);
    let tail = (0..=n).find(|&j| !bwd[j].is_empty()).unwrap_or(n);
    let (a, b) = if head <= tail {
        (head, tail)
    } else {
        (tail, head)
    };
    let (a, b) = if a == b {
        (a.saturating_sub(1), (b + 1).min(n))
    } else {
        (a, b.min(n))
    };
    (a..b).collect()
}

const OWN: [&str; 11] = [
    "名詞",
    "代名詞",
    "動詞",
    "形容詞",
    "形状詞",
    "副詞",
    "連体詞",
    "接続詞",
    "感動詞",
    "接頭辞",
    "記号",
];
const NOUNISH: [&str; 4] = ["名詞", "代名詞", "接頭辞", "記号"];
const BREAK_AFTER: [&str; 4] = ["句点", "読点", "括弧閉", "空白"];
const AFTER_TO: [&str; 9] = [
    "し", "する", "すれ", "さ", "いう", "いっ", "いえ", "いわ", "いい",
];
const COPULA: [&str; 9] = [
    "だ", "で", "な", "に", "なら", "だっ", "です", "でし", "だろ",
];
const ARU: [&str; 6] = ["あっ", "ある", "あり", "あれ", "あら", "あろ"];
const STANDS_ALONE: [&str; 43] = [
    "全部",
    "全て",
    "すべて",
    "今",
    "一回",
    "あと",
    "そもそも",
    "一応",
    "大体",
    "だいたい",
    "一切",
    "結局",
    "もう少し",
    "若干",
    "そのまま",
    "ほとんど",
    "一旦",
    "当面",
    "今日",
    "明日",
    "昨日",
    "これ",
    "それ",
    "あれ",
    "ここ",
    "どこ",
    "いつ",
    "こっち",
    "そっち",
    "あっち",
    "何を",
    "何が",
    "何も",
    "もう一度",
    "もっかい",
    "さっき",
    "概ね",
    "それぞれ",
    "ごめん",
    "いくつ",
    "その後",
    "一通り",
    "随時",
];
const GOES_WITH_IT: [&str; 11] = [
    "自体", "自身", "同士", "専用", "関連", "関係", "相応", "相当", "次第", "限定", "単体",
];

fn stands_alone(w: &Word) -> bool {
    STANDS_ALONE.contains(&w.surface.as_str())
        && (w.surface != "今" || w.reading.as_deref() == Some("いま"))
}

fn stands_before(prev: &Word, w: &Word) -> bool {
    let part_of_a_name = matches!(prev.surface.as_str(), "今" | "あと" | "全部" | "全て")
        && w.surface.chars().count() < 2;
    stands_alone(prev)
        && (w.pos == "代名詞" || w.pos == "名詞" && !part_of_a_name)
        && !w.surface.starts_with('以')
        && !GOES_WITH_IT.contains(&w.surface.as_str())
}

const NAI: [&str; 8] = [
    "ない",
    "なく",
    "なかっ",
    "なけれ",
    "なさ",
    "無い",
    "無く",
    "無かっ",
];
const AFTER_NI: [&str; 11] = [
    "つい",
    "つき",
    "おけ",
    "おける",
    "おい",
    "よる",
    "よっ",
    "より",
    "よれ",
    "とっ",
    "とり",
];
const ASKING: [&str; 11] = [
    "何",
    "なに",
    "なん",
    "いつ",
    "どこ",
    "誰",
    "だれ",
    "どれ",
    "どっち",
    "いくつ",
    "いくら",
];
const AFTER_ASKING: [&str; 6] = ["か", "も", "でも", "とか", "とも", "かしら"];

pub fn leans_on_what_is_before(words: &[Word], k: usize) -> bool {
    let (Some(w), Some(prev)) = (words.get(k), k.checked_sub(1).map(|i| &words[i])) else {
        return false;
    };
    let (s, before) = (w.surface.as_str(), prev.surface.as_str());
    let earlier = k.checked_sub(2).map(|i| &words[i]);
    let particle = prev.pos == "助詞" || prev.pos == "助動詞";
    let not_so = || {
        prev.pos == "形容詞"
            || particle && before == "じゃ"
            || prev.pos == "助動詞" && before == "で"
    };
    let not_quite = || {
        particle
            && matches!(before, "は" | "も")
            && earlier.is_some_and(|e| {
                matches!(e.surface.as_str(), "で" | "じゃ")
                    || matches!(e.pos.as_str(), "形容詞" | "助動詞") && e.surface.ends_with('く')
            })
    };
    let dependent = w.pos2 == "非自立可能";
    match w.pos.as_str() {
        "形状詞" => w.pos2 == "助動詞語幹",
        "副詞" => s == "そう" && prev.pos2 == "接続助詞" && matches!(before, "て" | "で"),
        "形容詞" => dependent && NAI.contains(&s) && (not_so() || not_quite()),
        "動詞" => {
            dependent && ARU.contains(&s) && not_quite()
                || dependent && prev.pos == "接尾辞" && matches!(before, "化" | "視")
                || prev.pos == "助詞" && before == "に" && AFTER_NI.contains(&s)
                || matches!(before, "そう" | "こう" | "どう" | "ああ")
                    && matches!(s, "いう" | "いっ" | "ゆう")
                || before == "も"
                    && (s.starts_with("しれ") || s.starts_with("知れ"))
                    && earlier.is_some_and(|e| e.surface == "か")
        }
        _ => false,
    }
}

/// Whether a segment starts at `w`, after `prev`.
fn starts_segment(prev: &Word, w: &Word) -> bool {
    let (pos, pos2, s) = (w.pos.as_str(), w.pos2.as_str(), w.surface.as_str());
    let noun = |p: &str| NOUNISH.contains(&p);
    let sign = |w: &Word| w.surface.chars().all(crate::segments::stands_alone);
    if sign(w) || sign(prev) && prev.pos != "補助記号" {
        return false;
    }
    if pos == "補助記号" {
        return pos2 == "括弧開";
    }
    if prev.pos == "補助記号" {
        // after 、。」 and spaces unless a function word follows; none after
        // ・ - / and an opening bracket, inside 1,310 and Q.E.D. and between
        // latin words
        let latin =
            prev.surface.is_ascii() && s.chars().next().is_some_and(|c| c.is_ascii_alphanumeric());
        return BREAK_AFTER.contains(&prev.pos2.as_str()) && OWN.contains(&pos) && !latin;
    }
    if !OWN.contains(&pos) {
        return false;
    }
    if pos2 == "非自立可能"
        && !(pos == "動詞" && stands_alone(prev))
        && (prev.pos2 == "接続助詞" || noun(&prev.pos) || prev.pos == "動詞")
    {
        return false;
    }
    if pos == "動詞"
        && (s.starts_with("すぎ") || s.starts_with("過ぎ"))
        && matches!(prev.pos.as_str(), "形容詞" | "形状詞" | "助動詞" | "接尾辞")
    {
        return false;
    }
    if pos == "動詞"
        && prev.surface == "で"
        && matches!(prev.pos.as_str(), "助詞" | "助動詞")
        && ARU.contains(&s)
    {
        return false;
    }
    if prev.surface == "と" && matches!(s, "ともに" | "共に") {
        return false;
    }
    if pos == "動詞" && prev.surface == "と" && prev.pos == "助詞" && AFTER_TO.contains(&s) {
        return false;
    }
    if pos == "接頭辞" {
        return prev.pos != "接頭辞";
    }
    if pos2 == "数詞" && prev.pos2 == "数詞" {
        return !prev.surface.chars().last().is_some_and(is_numeral);
    }
    if stands_before(prev, w) {
        return true;
    }
    !(noun(pos) && noun(&prev.pos)) && prev.pos != "接頭辞"
}

fn is_numeral(c: char) -> bool {
    c.is_numeric() || "〇一二三四五六七八九十百千万億兆".contains(c)
}

fn after_ni_and_te(words: &[Word], k: usize) -> bool {
    let at = |n: usize| k.checked_sub(n).map(|i| words[i].surface.as_str());
    words[k].pos == "動詞"
        && at(1) == Some("て")
        && at(2).is_some_and(|s| AFTER_NI.contains(&s))
        && at(3) == Some("に")
}

/// The words each segment after the first starts at.
fn segment_starts(words: &[Word]) -> Vec<usize> {
    (1..words.len())
        .filter(|&k| {
            !leans_on_what_is_before(words, k)
                && (starts_segment(&words[k - 1], &words[k]) || after_ni_and_te(words, k))
        })
        .collect()
}

pub fn particles(words: &[Word]) -> Vec<usize> {
    let starts = segment_starts(words);
    let mut out = Vec::new();
    let mut taken = false;
    for k in 1..words.len() {
        if starts.contains(&k) {
            taken = false;
        }
        let (prev, w) = (&words[k - 1], &words[k]);
        let nominal = matches!(prev.pos.as_str(), "名詞" | "代名詞" | "接尾辞" | "記号")
            && !(prev.pos == "接尾辞" && prev.pos2 != "名詞的");
        let attached = w.pos == "助詞" || w.pos == "助動詞" && COPULA.contains(&w.surface.as_str());
        let any_of_them = ASKING.contains(&prev.surface.as_str())
            && (AFTER_ASKING.contains(&w.surface.as_str())
                || words.get(k + 1).is_some_and(|n| {
                    matches!(
                        (w.surface.as_str(), n.surface.as_str()),
                        ("で", "も") | ("と", "か")
                    )
                }));
        if !taken && nominal && attached && !any_of_them {
            out.push(w.start);
            taken = true;
        }
    }
    out
}

/// `text` (read `reading`, its chars' reading starts `starts` as
/// `segments::char_starts` gives them) cut into segments by its analysis
/// `words`, with each char's reading start kept within its word's where the
/// words read as the reading. `None` when the words are not the text's.
pub fn cut(
    text: &str,
    reading: &str,
    words: &[Word],
    starts: &[usize],
) -> Option<(Vec<usize>, Vec<Segment>, bool)> {
    let n = text.chars().count();
    let reading_len = reading.chars().count();
    if words.is_empty() || starts.len() != n || reading_len == 0 {
        return None;
    }
    // the words cover the text in order, each a char or more
    let covered = words.first()?.start == 0
        && words.last()?.end == n
        && words.windows(2).all(|p| p[0].end == p[1].start)
        && words.iter().all(|w| w.start < w.end);
    if !covered {
        return None;
    }
    let mut fixed = starts.to_vec();
    // the words are placed on the reading as NFKC reads it (ｶﾞ as ガ): where
    // that changes its length (…, ㈱), their places are not the reading's
    // chars, and the starts given stay
    let placed = (hira(reading).len() == reading_len)
        .then(|| word_starts(words, reading))
        .flatten();
    let is_placed = placed.is_some();
    if let Some(ws) = placed {
        for (k, w) in words.iter().enumerate() {
            let (a, b) = (ws[k], ws.get(k + 1).copied().unwrap_or(reading_len));
            let last = b.max(a + 1) - 1;
            for (i, f) in fixed.iter_mut().enumerate().take(w.end).skip(w.start) {
                *f = if i == w.start { a } else { (*f).clamp(a, last) };
            }
        }
        for i in 1..n {
            fixed[i] = fixed[i].max(fixed[i - 1]);
        }
    }
    let mut out: Vec<Segment> = Vec::new();
    let (mut text_start, mut read_start) = (0, 0);
    for k in segment_starts(words) {
        let t = words[k].start;
        let r = fixed[t];
        // each segment reads at least one char
        if r <= read_start || r >= reading_len {
            continue;
        }
        out.push(Segment {
            reading: (read_start, r),
            text: (text_start, t),
        });
        (text_start, read_start) = (t, r);
    }
    out.push(Segment {
        reading: (read_start, reading_len),
        text: (text_start, n),
    });
    Some((fixed, out, is_placed))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Words of `spec`: "surface/reading/pos/pos2" each, a space apart
    /// (reading `-` for none).
    fn words(spec: &str) -> Vec<Word> {
        let mut at = 0;
        spec.split(' ')
            .map(|w| {
                let f: Vec<&str> = w.split('/').collect();
                let n = f[0].chars().count();
                let word = Word {
                    surface: f[0].to_string(),
                    start: at,
                    end: at + n,
                    reading: (f[1] != "-").then(|| f[1].to_string()),
                    pos: f[2].to_string(),
                    pos2: f.get(3).unwrap_or(&"*").to_string(),
                    alts: Vec::new(),
                    cost: 0,
                };
                at += n;
                word
            })
            .collect()
    }

    #[test]
    fn the_words_that_do_not_read_as_typed_are_misread() {
        let w = words("今日/きょう/名詞 は/は/助詞 天気/てんき/名詞");
        assert!(misread(&w, "きょうはてんき").is_empty());
        assert_eq!(misread(&w, "きょうはでんき"), Vec::<usize>::new());
        assert_eq!(misread(&w, "きょうはげんき"), vec![2]);
        let w = words("東京/とうきょう/名詞 に/に/助詞 行く/いく/動詞");
        assert_eq!(misread(&w, "きょうとにいく"), vec![0]);
        let w = words("GitHub/-/名詞 を/を/助詞 使う/つかう/動詞");
        assert!(misread(&w, "githubをつかう").is_empty());
    }

    fn texts(text: &str, reading: &str, segs: &[Segment]) -> Vec<(String, String)> {
        let t: Vec<char> = text.chars().collect();
        let r: Vec<char> = reading.chars().collect();
        segs.iter()
            .map(|s| {
                (
                    t[s.text.0..s.text.1].iter().collect(),
                    r[s.reading.0..s.reading.1].iter().collect(),
                )
            })
            .collect()
    }

    fn cut_of(text: &str, reading: &str, spec: &str, starts: &[usize]) -> Vec<(String, String)> {
        let (_, segs, _) = cut(text, reading, &words(spec), starts).unwrap();
        texts(text, reading, &segs)
    }

    fn pairs(v: &[(&str, &str)]) -> Vec<(String, String)> {
        v.iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect()
    }

    #[test]
    fn a_particle_after_a_noun_is_told_apart_and_one_after_a_verb_is_not() {
        let apart = |spec: &str| particles(&words(spec));
        let sentence = "前/まえ/名詞/普通名詞 の/の/助詞/格助詞 単語/たんご/名詞/普通名詞 \
                        に/に/助詞/格助詞 は/は/助詞/係助詞 くっつける/くっつける/動詞/一般 \
                        の/の/助詞/準体助詞";
        assert_eq!(apart(sentence), vec![1, 4]);
        let sentence = "自分/じぶん/名詞/普通名詞 事/ごと/接尾辞/名詞的 で/で/助動詞 \
                        あり/あり/動詞/非自立可能 、/、/補助記号/読点";
        assert_eq!(apart(sentence), vec![3]);
        for spec in [
            "食べ/たべ/動詞/一般 て/て/助詞/接続助詞 から/から/助詞/格助詞",
            "静か/しずか/形状詞/一般 な/な/助動詞",
            "悪い/わるい/形容詞/一般 から/から/助詞/接続助詞",
        ] {
            assert!(apart(spec).is_empty(), "{spec}");
        }
    }

    #[test]
    fn to_shite_and_to_iu_are_one_segment() {
        let count = |spec: &str| segment_starts(&words(spec)).len() + 1;
        let noun = "祭り/まつり/名詞/普通名詞 と/と/助詞/格助詞";
        assert_eq!(
            count(&format!("{noun} し/し/動詞/非自立可能 て/て/助詞/接続助詞")),
            1
        );
        assert_eq!(count(&format!("{noun} いう/いう/動詞/一般")), 1);
        assert_eq!(count(&format!("{noun} 言う/いう/動詞/一般")), 2);
    }

    #[test]
    fn a_noun_that_stands_as_an_adverb_ends_its_segment() {
        let count = |spec: &str| segment_starts(&words(spec)).len() + 1;
        for spec in [
            "結局/けっきょく/名詞/普通名詞 加工/かこう/名詞/普通名詞",
            "全部/ぜんぶ/名詞/普通名詞 修正/しゅうせい/名詞/普通名詞",
            "今/いま/名詞/普通名詞 これ/これ/代名詞",
            "これ/これ/代名詞 結果/けっか/名詞/普通名詞",
            "何を/なにを/代名詞 送信/そうしん/名詞/普通名詞",
            "だいたい/だいたい/名詞/普通名詞 船/ふね/名詞/普通名詞",
            "全部/ぜんぶ/名詞/普通名詞 やれ/やれ/動詞/非自立可能",
            "今/いま/名詞/普通名詞 見/み/動詞/非自立可能 てる/てる/助動詞",
        ] {
            assert_eq!(count(spec), 2, "{spec}");
        }
        for spec in [
            "今/いま/名詞/普通名詞 枝/えだ/名詞/普通名詞",
            "全部/ぜんぶ/名詞/普通名詞 品/ひん/名詞/普通名詞",
            "今/こん/名詞/普通名詞 大会/たいかい/名詞/普通名詞",
            "それ/それ/代名詞 以外/いがい/名詞/普通名詞",
            "これ/これ/代名詞 自体/じたい/名詞/普通名詞",
            "学習/がくしゅう/名詞/普通名詞 速度/そくど/名詞/普通名詞",
            "全部/ぜんぶ/名詞/普通名詞 で/で/助詞/格助詞",
        ] {
            assert_eq!(count(spec), 1, "{spec}");
        }
    }

    #[test]
    fn what_only_leans_starts_no_segment() {
        let count = |spec: &str| segment_starts(&words(spec)).len() + 1;
        let nai = "ない/ない/形容詞/非自立可能";
        let sou = "そう/そう/形状詞/助動詞語幹";
        for spec in [
            format!("面白/おもしろ/形容詞/一般 {sou}"),
            "効い/きい/動詞/一般 て/て/助詞/接続助詞 そう/そう/副詞".to_string(),
            "動く/うごく/動詞/一般 よう/よう/形状詞/助動詞語幹 に/に/助動詞".to_string(),
            format!("良く/よく/形容詞/非自立可能 {nai}"),
            format!("不要/ふよう/形状詞/一般 じゃ/じゃ/助動詞 {nai}"),
            format!("回線/かいせん/名詞/普通名詞 で/で/助詞/格助詞 は/は/助詞/係助詞 {nai}"),
            format!("正しく/ただしく/形容詞/一般 は/は/助詞/係助詞 {nai}"),
            "点/てん/名詞/普通名詞 に/に/助詞/格助詞 つい/つい/動詞/一般 て/て/助詞/接続助詞"
                .to_string(),
            "天職/てんしょく/名詞/普通名詞 か/か/助詞/副助詞 も/も/助詞/係助詞 \
             しれ/しれ/動詞/一般 ない/ない/助動詞"
                .to_string(),
            "関数/かんすう/名詞/普通名詞 化/か/接尾辞/名詞的 し/し/動詞/非自立可能".to_string(),
            "そう/そう/副詞 いう/いう/動詞/一般".to_string(),
        ] {
            assert_eq!(count(&spec), 1, "{spec}");
        }
        for spec in [
            format!("差/さ/名詞/普通名詞 が/が/助詞/格助詞 {nai}"),
            format!("差/さ/名詞/普通名詞 は/は/助詞/係助詞 {nai}"),
            "駅/えき/名詞/普通名詞 に/に/助詞/格助詞 着い/つい/動詞/一般".to_string(),
            "これ/これ/代名詞 も/も/助詞/係助詞 しれ/しれ/動詞/一般".to_string(),
            "何を/なにを/代名詞 やっ/やっ/動詞/非自立可能".to_string(),
            "に/に/助詞/格助詞 つい/つい/動詞/一般 て/て/助詞/接続助詞 見/み/動詞/非自立可能"
                .to_string(),
        ] {
            assert_eq!(count(&spec), 2, "{spec}");
        }
    }

    #[test]
    fn a_word_that_asks_keeps_its_particle() {
        let apart = |spec: &str| particles(&words(spec));
        for spec in [
            "何/なに/代名詞 か/か/助詞/副助詞",
            "いつ/いつ/代名詞 で/で/助詞/格助詞 も/も/助詞/係助詞",
            "なん/なん/代名詞 と/と/助詞/格助詞 か/か/助詞/副助詞",
        ] {
            assert!(apart(spec).is_empty(), "{spec}");
        }
        assert_eq!(apart("何/なに/代名詞 が/が/助詞/格助詞"), vec![1]);
        assert_eq!(apart("これ/これ/代名詞 も/も/助詞/係助詞"), vec![2]);
    }

    #[test]
    fn sugiru_stays_with_the_word_it_is_too_much_of() {
        let count = |spec: &str| segment_starts(&words(spec)).len() + 1;
        for spec in [
            "弱/よわ/形容詞/一般 すぎる/すぎる/動詞/非自立可能",
            "静か/しずか/形状詞/一般 すぎる/すぎる/動詞/非自立可能",
            "食べ/たべ/動詞/一般 過ぎ/すぎ/動詞/非自立可能 た/た/助動詞",
            "馬鹿/ばか/名詞/普通名詞 すぎる/すぎる/動詞/非自立可能",
        ] {
            assert_eq!(count(spec), 1, "{spec}");
        }
        let spec = "三時/さんじ/名詞/普通名詞 を/を/助詞/格助詞 過ぎる/すぎる/動詞/非自立可能";
        assert_eq!(count(spec), 2, "{spec}");
    }

    #[test]
    fn words_that_do_not_cover_the_text_or_read_another_length_cut_nothing_wrong() {
        // an empty last word at the end of the text
        let mut w = words("前/まえ/名詞/普通名詞 に/に/助詞/格助詞");
        w.push(Word {
            surface: String::new(),
            start: 2,
            end: 2,
            reading: None,
            pos: "名詞".into(),
            pos2: "*".into(),
            alts: Vec::new(),
            cost: 0,
        });
        assert!(cut("前に", "まえに", &w, &[0, 2]).is_none());
        // a reading NFKC makes longer (… is ...): the starts given stay
        let (fixed, _, _) = cut(
            "前…に",
            "まえ…に",
            &words("前/まえ/名詞/普通名詞 …/…/補助記号/一般 に/に/助詞/格助詞"),
            &[0, 2, 3],
        )
        .unwrap();
        assert_eq!(fixed, [0, 2, 3]);
    }

    #[test]
    fn a_sign_the_analysis_reads_as_a_verb_starts_nothing() {
        let word = |surface: &str, start: usize, reading: &str, pos: &str| Word {
            surface: surface.into(),
            start,
            end: start + surface.chars().count(),
            reading: Some(reading.into()),
            pos: pos.into(),
            pos2: "一般".into(),
            ..Default::default()
        };
        let w = [
            word("12", 0, "じゅうに", "名詞"),
            word("/", 2, "わる", "動詞"),
            word("24", 3, "にじゅうよん", "名詞"),
            word("の", 5, "の", "助詞"),
            word("予定", 6, "よてい", "名詞"),
        ];
        let (_, segs, _) = cut(
            "12/24の予定",
            "12/24のよてい",
            &w,
            &[0, 1, 2, 3, 4, 5, 6, 7],
        )
        .unwrap();
        assert_eq!(
            texts("12/24の予定", "12/24のよてい", &segs),
            pairs(&[("12/24の", "12/24の"), ("予定", "よてい")])
        );
    }

    #[test]
    fn compound_verbs_stay_whole() {
        // the char alignment: 前までに|申し|出る
        let starts = [0, 1, 2, 3, 4, 5, 7, 8];
        assert_eq!(
            cut_of(
                "前までに申し出る",
                "まえまでにもうしでる",
                "前/まえ/名詞/普通名詞 まで/まで/助詞/副助詞 に/に/助詞/格助詞 申し出る/もうしでる/動詞/一般",
                &starts
            ),
            pairs(&[("前までに", "まえまでに"), ("申し出る", "もうしでる")])
        );
    }

    #[test]
    fn auxiliaries_lean_and_content_words_start() {
        let spec = "工場/こうじょう/名詞/普通名詞 を/を/助詞/格助詞 置い/おい/動詞/非自立可能 て/て/助詞/接続助詞 \
                    いる/いる/動詞/非自立可能";
        let text = "工場を置いている";
        let reading = "こうじょうをおいている";
        let starts = [0, 2, 5, 6, 7, 8, 9, 10];
        assert_eq!(
            cut_of(text, reading, spec, &starts),
            pairs(&[("工場を", "こうじょうを"), ("置いている", "おいている")])
        );
        // する of a verbal noun, numerals each, ある of である
        let spec = "保管/ほかん/名詞/普通名詞 し/し/動詞/非自立可能 た/た/助動詞 2000年/にせんねん/名詞/数詞 \
                    3月/さんがつ/名詞/数詞 で/で/助動詞 ある/ある/動詞/非自立可能";
        let text = "保管した2000年3月である";
        let reading = "ほかんした2000ねん3がつである";
        let starts = (0..text.chars().count()).collect::<Vec<_>>();
        assert_eq!(
            cut_of(text, reading, spec, &starts),
            pairs(&[
                ("保管した", "ほかんした"),
                ("2000年", "2000ねん"),
                ("3月である", "3がつである")
            ])
        );
    }

    #[test]
    fn a_numeral_after_a_numeral_starts_a_segment_only_after_a_counter() {
        let spec = "合計/ごうけい/名詞/普通名詞 で/で/助詞/格助詞 3万/さんまん/名詞/数詞 \
                    5千円/ごせんえん/名詞/数詞 かかっ/かかっ/動詞/非自立可能 た/た/助動詞";
        let text = "合計で3万5千円かかった";
        let reading = "ごうけいで3まん5せんえんかかった";
        let starts = (0..text.chars().count()).collect::<Vec<_>>();
        assert_eq!(
            cut_of(text, reading, spec, &starts),
            pairs(&[
                ("合計で", "ごうけいで"),
                ("3万5千円かかった", "3まん5せんえんかかった")
            ])
        );
        let spec = "二/に/名詞/数詞 十歳/じゅっさい/名詞/数詞 の/の/助詞/格助詞";
        let text = "二十歳の";
        let reading = "にじゅっさいの";
        let starts = (0..text.chars().count()).collect::<Vec<_>>();
        assert_eq!(
            cut_of(text, reading, spec, &starts),
            pairs(&[("二十歳の", "にじゅっさいの")])
        );
    }

    #[test]
    fn punctuation_breaks_and_brackets_start() {
        let spec = "なり/なり/動詞/非自立可能 、/、/補助記号/読点 また/また/接続詞 「/「/補助記号/括弧開 \
                    歌/うた/名詞/普通名詞 」/」/補助記号/括弧閉 1/1/名詞/数詞 ,/,/補助記号/読点 310/310/名詞/数詞";
        let text = "なり、また「歌」1,310";
        let reading = "なり、また「うた」1,310";
        let starts = (0..text.chars().count()).collect::<Vec<_>>();
        assert_eq!(
            cut_of(text, reading, spec, &starts),
            pairs(&[
                ("なり、", "なり、"),
                ("また", "また"),
                ("「歌」", "「うた」"),
                ("1,310", "1,310")
            ])
        );
    }

    #[test]
    fn the_words_correct_the_engines_char_starts() {
        // the engine put 法 at the の: ま|ほうの
        let spec = "魔法/まほう/名詞/普通名詞 の/の/助詞/格助詞 呪文/じゅもん/名詞/普通名詞";
        let (fixed, segs, _) = cut(
            "魔法の呪文",
            "まほうのじゅもん",
            &words(spec),
            &[0, 3, 3, 4, 6],
        )
        .unwrap();
        // 法 within 魔法's まほう
        assert_eq!(fixed, [0, 2, 3, 4, 6]);
        assert_eq!(
            texts("魔法の呪文", "まほうのじゅもん", &segs),
            pairs(&[("魔法の", "まほうの"), ("呪文", "じゅもん")])
        );
    }

    #[test]
    fn exact_prefix_starts_survive_a_later_choice_of_reading_length() {
        let mut w = words("今日/きょう/名詞/普通名詞 は/は/助詞/係助詞 川/かわ/名詞/普通名詞");
        assert_eq!(word_starts(&w, "きょうはかわ"), Some(vec![0, 3, 4]));
        assert_eq!(word_starts(&w, "きょうはかわの"), None);
        w[2].alts = vec![("りばー".into(), 1)];
        assert_eq!(word_starts(&w, "きょうはりばー"), Some(vec![0, 3, 4]));
        assert_eq!(word_starts(&w, "きょうはがわ"), Some(vec![0, 3, 4]));
    }

    #[test]
    fn readings_by_digits_alternatives_and_voicing() {
        let mut w = words("16年/じゅうろくねん/名詞/数詞 本川/もとかわ/名詞/固有名詞");
        assert_eq!(word_starts(&w, "16ねんほんかわ"), None);
        w[1].alts = vec![("ほんかわ".into(), 0)];
        assert_eq!(word_starts(&w, "16ねんほんかわ"), Some(vec![0, 4]));
        // ほんがわ by voicing
        assert_eq!(word_starts(&w, "16ねんほんがわ"), Some(vec![0, 4]));
        assert_eq!(word_starts(&w, "16ねんかわ"), None);
    }

    #[test]
    fn words_that_are_not_the_texts_cut_nothing() {
        let w = words("今日/きょう/名詞/普通名詞");
        assert!(cut("今日は", "きょうは", &w, &[0, 0, 3]).is_none());
        assert!(cut("今日", "きょう", &[], &[0, 0]).is_none());
    }
}
