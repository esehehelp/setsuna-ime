//! Emoji and kaomoji candidates (`data/emoji.tsv`, from Mozc's emoji and
//! emoticon data). A reading of an emoji puts up to `INLINE` of them
//! after the kana forms and the rest at the end of the list (as Mozc's
//! emoji rewriter puts them low); kaomoji go at the end only, never first.
//! えもじ / かおもじ list them all at the end. A reading of one followed by
//! a particle (にこにこを) gives it with the particle.

use std::sync::OnceLock;

const TABLE: &str = include_str!("../data/emoji.tsv");

/// Emoji put among the first candidates; the rest go at the end.
const INLINE: usize = 3;
const WORDS_BEFORE: usize = 7;

const EMOJI_BEFORE_KAOMOJI: usize = 9;

const ALSO: &[(&str, &[&str])] = &[
    ("わらい", &["にこにこ"]),
    ("わら", &["にこにこ"]),
    ("わらう", &["にこにこ"]),
    ("えがお", &["にこにこ"]),
    ("かお", &["にこにこ", "なく", "びっくり", "むか", "てれ"]),
    ("なき", &["なく"]),
    ("なける", &["なく"]),
    ("かなしい", &["しくしく"]),
    ("かなしみ", &["かなしい", "しくしく"]),
    ("おこ", &["ぷんぷん", "むか"]),
    ("おこり", &["ぷんぷん", "むか"]),
    ("おこる", &["ぷんぷん", "むか"]),
    ("おどろき", &["びっくり"]),
    ("おどろく", &["びっくり"]),
    ("よろこび", &["うれしい", "わーい"]),
    ("よろこぶ", &["うれしい", "わーい"]),
    ("やった", &["わーい", "ばんざい"]),
    ("てれる", &["てれ"]),
    ("あせる", &["あせ"]),
    ("ねむり", &["ねむい", "ねる"]),
    ("ねむる", &["ねむい", "ねる"]),
    ("しょぼん", &["しょぼーん", "しょんぼり"]),
    ("ぺこ", &["ぺこり"]),
    ("ぺこぺこ", &["ぺこり"]),
    ("おねがい", &["ぺこり"]),
    ("おねがいします", &["おねがい", "ぺこり"]),
    ("すみません", &["ごめん"]),
    ("すいません", &["ごめん"]),
    ("すまん", &["ごめん"]),
    ("さんきゅー", &["ありがとう"]),
    ("かんしゃ", &["ありがとう"]),
    ("おつ", &["ぺこり"]),
    ("おつかれ", &["ぺこり"]),
    ("おつかれさま", &["ぺこり"]),
    ("りょうかい", &["けいれい"]),
    ("らじゃー", &["けいれい"]),
    ("こまる", &["こまった", "うーん"]),
    ("こまった", &["うーん"]),
    ("ぎもん", &["はてな"]),
    ("おけ", &["おっけー"]),
    ("おわった", &["おわた"]),
];

/// Particles a reading of an emoji may end in.
const PARTICLES: &[&str] = &["を", "が", "は", "に", "で", "の", "と", "も", "や"];

fn hash(reading: &str) -> u32 {
    reading.bytes().fold(0x811c_9dc5, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    })
}

fn rows() -> impl Iterator<Item = &'static str> {
    TABLE.lines().filter(|l| !l.starts_with('#'))
}

fn symbol(row: &'static str) -> Option<(&'static str, bool)> {
    let mut cols = row.split('\t');
    Some((cols.next()?, cols.next()? == "k"))
}

fn index() -> &'static [u64] {
    static INDEX: OnceLock<Box<[u64]>> = OnceLock::new();
    INDEX.get_or_init(|| {
        let (mut index, mut at) = (Vec::with_capacity(TABLE.len() / 16), 0);
        for line in TABLE.split_inclusive('\n') {
            let row = line.trim_end_matches(['\r', '\n']);
            let named = row.match_indices('\t').nth(1).map(|(i, _)| i + 1);
            if let Some(mut from) = named.filter(|_| !row.starts_with('#')) {
                for reading in row[from..].split(' ') {
                    index.push(u64::from(hash(reading)) << 32 | (at + from) as u64);
                    from += reading.len() + 1;
                }
            }
            at += line.len();
        }
        index.sort_unstable();
        index.into()
    })
}

fn named(reading: &str) -> Vec<(&'static str, bool)> {
    let (index, h) = (index(), hash(reading));
    let from = index.partition_point(|&e| ((e >> 32) as u32) < h);
    index[from..]
        .iter()
        .take_while(|&&e| (e >> 32) as u32 == h)
        .filter_map(|&e| {
            let at = e as u32 as usize;
            let rest = TABLE[at..].strip_prefix(reading)?;
            if !rest.is_empty() && !rest.starts_with([' ', '\r', '\n', '\t']) {
                return None;
            }
            let row = TABLE[..at].rfind('\n').map_or(0, |n| n + 1);
            symbol(&TABLE[row..])
        })
        .collect()
}

fn named_or_alike(reading: &str) -> Vec<(&'static str, bool)> {
    let mut found = named(reading);
    let alike = ALSO.iter().find(|(r, _)| *r == reading);
    for other in alike.map_or(&[][..], |(_, others)| others) {
        for symbol in named(other) {
            if !found.contains(&symbol) {
                found.push(symbol);
            }
        }
    }
    found
}

fn all(kaomoji: bool) -> Vec<String> {
    rows()
        .filter_map(symbol)
        .filter(|&(_, k)| k == kaomoji)
        .map(|(s, _)| s.to_string())
        .collect()
}

/// The emoji and kaomoji of `reading`: (put among the first, at the end).
pub fn candidates(reading: &str) -> (Vec<String>, Vec<String>) {
    match reading {
        "えもじ" => return (Vec::new(), all(false)),
        "かおもじ" => return (Vec::new(), all(true)),
        _ => {}
    }
    let mut found = named_or_alike(reading);
    let mut particle = "";
    if found.is_empty() {
        if let Some((w, p)) = PARTICLES
            .iter()
            .find_map(|p| reading.strip_suffix(p).map(|w| (w, *p)))
            .filter(|(w, _)| w.chars().count() >= 2)
        {
            found = named(w);
            particle = p;
        }
    }
    let of = |kaomoji: bool| {
        found
            .iter()
            .filter(move |&&(_, k)| k == kaomoji)
            .map(|(s, _)| format!("{s}{particle}"))
            .collect::<Vec<String>>()
    };
    let (emoji, kaomoji) = (of(false), of(true));
    // with a particle (かさの: ⛱の) they are a guess: at the end only
    let inline_n = if particle.is_empty() { INLINE } else { 0 };
    let inline: Vec<String> = emoji.iter().take(inline_n).cloned().collect();
    let mut rest = emoji.into_iter().skip(inline_n);
    let mut end: Vec<String> = rest.by_ref().take(EMOJI_BEFORE_KAOMOJI).collect();
    end.extend(kaomoji);
    end.extend(rest);
    (inline, end)
}

/// `candidates` with the emoji of `reading` in.
pub fn insert(reading: &str, candidates: Vec<String>) -> Vec<String> {
    let (inline, end) = self::candidates(reading);
    if inline.is_empty() && end.is_empty() {
        return candidates;
    }
    let mut out: Vec<String> = candidates
        .into_iter()
        .filter(|c| !inline.contains(c))
        .collect();
    let kana = [
        reading.to_string(),
        crate::kana_candidates::to_katakana(reading),
    ];
    let after_kana = out
        .iter()
        .rposition(|c| kana.contains(c))
        .map_or(0, |i| i + 1);
    let at = after_kana.max(out.len().min(WORDS_BEFORE));
    out.splice(at..at, inline);
    for c in end {
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn emoji_go_after_the_kana_and_kaomoji_last() {
        let out = insert("にこにこ", list(&["ニコニコ", "にこにこ", "にこ二個"]));
        assert_eq!(out[0], "ニコニコ");
        assert_eq!(out[..3], ["ニコニコ", "にこにこ", "にこ二個"]);
        assert!(out[3].chars().all(|c| c as u32 > 0x2000), "{out:?}");
        // kaomoji last
        assert!(out.last().unwrap().contains('^'));
        assert!(out.contains(&"＼(^o^)／".to_string()));
    }

    #[test]
    fn emoji_leave_the_words_of_a_short_reading_the_first_places() {
        let words = ["花", "はな", "ハナ", "鼻", "華", "端", "派な", "洟", "英"];
        let out = insert("はな", list(&words));
        assert_eq!(out[..7], words[..7]);
        assert!(out[7..10].iter().all(|c| !words.contains(&c.as_str())));
        assert_eq!(out[10..12], ["洟", "英"]);
        let out = insert("て", list(&["て", "手", "照", "テ"]));
        assert_eq!(out[..4], ["て", "手", "照", "テ"]);
        assert_eq!(out.iter().filter(|c| *c == "手").count(), 1);
    }

    #[test]
    fn a_particle_after_the_reading_stays() {
        // with a particle they go at the end only
        let (inline, end) = candidates("にこにこを");
        assert!(inline.is_empty() && !end.is_empty() && end.iter().all(|c| c.ends_with('を')));
        let (inline, end) = candidates("きょうを");
        assert!(inline.is_empty() && end.is_empty());
    }

    #[test]
    fn every_reading_gives_its_rows_in_order() {
        let mut rows: std::collections::HashMap<&str, Vec<(&str, bool)>> = Default::default();
        for line in TABLE.lines().filter(|l| !l.starts_with('#')) {
            let cols: Vec<&str> = line.split('\t').collect();
            for r in cols[2].split(' ') {
                rows.entry(r).or_default().push((cols[0], cols[1] == "k"));
            }
        }
        assert!(rows.len() > 1000);
        for (reading, listed) in &rows {
            assert_eq!(&named(reading), listed, "{reading}");
        }
        for reading in ["", "に", "にこにこに", "ぬるぽが", "k", "🙂"] {
            assert_eq!(
                named(reading),
                rows.get(reading).cloned().unwrap_or_default()
            );
        }
    }

    #[test]
    fn a_word_of_a_face_has_the_faces_of_the_words_like_it() {
        for (reading, others) in ALSO {
            assert!(
                named(reading).len() < named_or_alike(reading).len(),
                "{reading}"
            );
            for other in *others {
                assert!(!named(other).is_empty(), "{other}");
            }
        }
        let of = |reading: &str| {
            let (mut first, end) = candidates(reading);
            first.extend(end);
            first
        };
        for (reading, symbols) in [
            ("わらい", &["😁", "(笑)", "(^o^)"][..]),
            ("なき", &["😢", "(泣)", "(T_T)"]),
            ("おこ", &["😠"]),
            ("おけ", &["🪣", "👌"]),
        ] {
            let list = of(reading);
            for s in symbols {
                assert!(list.contains(&s.to_string()), "{reading} {s}");
            }
        }
        let faces = of("かお");
        let at = |s: &str| faces.iter().position(|c| c == s).unwrap();
        assert_eq!(at("(^o^)"), INLINE + EMOJI_BEFORE_KAOMOJI + 1);
        assert_eq!(
            faces.len(),
            faces.iter().collect::<std::collections::HashSet<_>>().len()
        );
    }

    #[test]
    fn all_of_them_by_their_names() {
        let (_, all) = candidates("えもじ");
        assert!(all.len() > 1500);
        let (_, all) = candidates("かおもじ");
        assert!(all.len() > 300);
    }
}
