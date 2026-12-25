//! Emoji and kaomoji candidates (`data/emoji.tsv`, from Mozc's emoji and
//! emoticon data). A reading of an emoji puts up to `INLINE` of them
//! after the kana forms and the rest at the end of the list (as Mozc's
//! emoji rewriter puts them low); kaomoji go at the end only, never first.
//! えもじ / かおもじ list them all at the end. A reading of one followed by
//! a particle (にこにこを) gives it with the particle.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const TABLE: &str = include_str!("../data/emoji.tsv");

/// Emoji put among the first candidates; the rest go at the end.
const INLINE: usize = 3;
const WORDS_BEFORE: usize = 7;

const EMOJI_BEFORE_KAOMOJI: usize = 9;

const KAOMOJI_INLINE: usize = 2;

const COMMON: &str = "\
    ⭐️ 🌟 ✨️ 🌙 🌕️ ☀️ ☁️ 🌤️ ☔️ 🌧️ ⛄️ ❄️ ⚡️ 🌈 🌊 🔥 💧 💦 🌸 🌹 🌻 🌷 🌺 💐 🍀 🐱 🐈️ 🐶 🐕️ 🐰 🐻 🐼 🐵 🐴 🐦️ 🐤 🐟️ 🐠 🐮 🐷 \
    🍎 🍊 🍇 🍓 🍌 🍑 🍅 🥕 🍆 🍉 🍙 🍚 🍞 🍣 🍕 🍔 🍰 🎂 🍺 🍻 ☕️ 🍵 🍷 🍶 \
    🚗 🚙 🚌 🚃 🚄 🚲️ ✈️ 🚀 🏠️ 🏢 🏫 🏥 ⏰️ ⌚️ ⏳️ 📱 💻️ 📷️ 📞 ☎️ ✉️ 📧 📚️ 📖 📝 💴 🎁 🎉 🎊 🎄 🎅 🎵 🎶 🎤 🎸 🎹 ⚽️ ⚾️ 🏀 🎾 👩 👨 👧 👦 👶 🧑 👤 👥 🏃 🚶 \
    ❤️ 💕 💖 💗 💔 💙 💚 💛 🧡 💜 🖤 🤍 ➡️ ⬅️ ⬆️ ⬇️ ✅️ ☑️ ⭕️ ❌️ ❗️ ❓️ ‼️ ⁉️ ⚠️ 💯 💡 💢 💤 \
    ✋️ 👍️ 👎️ 👌 ✌️ ✊️ 👊 👏 🙏 👋 🙌 💪 👉️ 👈️ 👆️ 👇️ 🤝 🙇 🙆 🙅 👀";

const FACES: &str = "😊 😭 😢 😂 🤣 😍 🥰 😀 😄 😁 😆 😅 😉 😋 😎 🤔 🥺 😡 😠 😱 😲 😳 😴 😪 🥱 😘 😜 😇 😏 😔 😞 😓 😰 😨 💀 👻 🤖";

const IN_ORDER: &[&str] = &["えと", "じゅうにし", "せいざ"];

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
    ("すみません", &["ごめん", "ごめんなさい"]),
    ("すいません", &["ごめん", "ごめんなさい"]),
    ("すまん", &["ごめん", "ごめんなさい"]),
    ("ひと", &["ひとかげ", "ふたり"]),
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
    ("がんばる", &["ちからこぶ"]),
    ("がんばれ", &["ちからこぶ"]),
    ("がんばろう", &["ちからこぶ"]),
    ("ふぁいと", &["ちからこぶ"]),
    ("すき", &["はーと"]),
    ("だいすき", &["はーと"]),
    ("らぶらぶ", &["はーと"]),
    ("ちゅー", &["ちゅっ"]),
    ("きす", &["ちゅっ"]),
    ("はずかしい", &["てれ"]),
    ("いらいら", &["むか", "ぷんぷん"]),
    ("むかつく", &["むか", "ぷんぷん"]),
    ("しくしく", &["なく"]),
    ("えーん", &["なく"]),
    ("たのしい", &["わーい"]),
    ("てへぺろ", &["てへ", "ぺろっ", "ぺろ"]),
    ("てへっ", &["てへ"]),
    ("ぐっじょぶ", &["ぐっど", "いいね"]),
    ("ちら", &["ちらっ"]),
    ("にや", &["にやり", "にやにや"]),
    ("ふふ", &["ふふふ", "うふふ"]),
    ("すやすや", &["すやぁ", "ねる"]),
    ("ぱくぱく", &["もぐもぐ"]),
    ("じゃあね", &["ばいばい"]),
    ("ばいばーい", &["ばいばい"]),
    ("おやすー", &["おやすみ"]),
    ("おめ", &["おめでとう"]),
    ("おめでと", &["おめでとう"]),
    ("あけおめ", &["おめでとう"]),
    ("ことよろ", &["よろしく"]),
    ("えええ", &["えー", "びっくり"]),
    ("がくがく", &["がくぶる"]),
    ("ぶるぶる", &["がくぶる"]),
    ("ぎゃー", &["きゃー"]),
    ("びくびく", &["がくぶる", "びくっ"]),
    ("めそめそ", &["しくしく"]),
    ("しゃきん", &["しゃきーん"]),
    ("えっへん", &["どや"]),
    ("どき", &["どきどき"]),
    ("はあと", &["はーと"]),
    ("おしょうがつ", &["しょうがつ"]),
    ("ぽかん", &["ぽかーん"]),
    ("じー", &["じとー"]),
    ("じーっ", &["じとー"]),
    ("むー", &["むっ"]),
    ("ぶーぶー", &["ぶー"]),
    ("やだ", &["やだやだ"]),
    ("いやだ", &["やだやだ"]),
    ("わからん", &["わからない"]),
    ("しらん", &["しらない"]),
    ("あわあわ", &["あせ"]),
    ("あたふた", &["あせ"]),
    ("つらい", &["しくしく", "なく"]),
    ("つら", &["しくしく", "なく"]),
    ("しんどい", &["つかれた"]),
    ("おつです", &["ぺこり"]),
    ("おつかれさまです", &["ぺこり"]),
    ("がんばって", &["ちからこぶ"]),
    ("がんばった", &["ちからこぶ"]),
    ("がんばります", &["ちからこぶ"]),
    ("ありがと", &["ありがとう"]),
    ("さんくす", &["ありがとう"]),
    ("あざす", &["ありがとう"]),
    ("ごめんね", &["ごめん", "ごめんなさい"]),
    ("ぱちぱちぱち", &["ぱちぱち"]),
    ("わーいわーい", &["わーい"]),
    ("いえーい", &["いえい", "ぴーす"]),
    ("いぇーい", &["いえい", "ぴーす"]),
    ("よっしゃ", &["よし"]),
    ("よっしゃー", &["よし"]),
    ("ひらめいた", &["ぴこーん"]),
    ("はー", &["はぁ"]),
    ("はあ", &["はぁ"]),
    ("ふう", &["ふぅ"]),
    ("おどる", &["だんす"]),
    ("ぎゅー", &["はぐ"]),
    ("ぎゅっ", &["はぐ"]),
    ("ちゅ", &["ちゅっ"]),
    ("うーむ", &["うーん"]),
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

fn is_composed(emoji: &str) -> bool {
    emoji
        .chars()
        .any(|c| matches!(c, '\u{200d}' | '\u{1f1e6}'..='\u{1f1ff}'))
}

fn common_first(reading: &str, found: &mut [(&'static str, bool)]) {
    static PLACES: OnceLock<HashMap<&str, (bool, usize)>> = OnceLock::new();
    let places = PLACES.get_or_init(|| {
        let things = COMMON.split_whitespace().map(|emoji| (emoji, false));
        let faces = FACES.split_whitespace().map(|emoji| (emoji, true));
        let all = things.chain(faces).enumerate();
        all.map(|(i, (emoji, face))| (emoji, (face, i))).collect()
    });
    let faces_first = matches!(reading, "かお" | "えもじ");
    found.sort_by_cached_key(|(symbol, _)| match places.get(symbol) {
        Some(&(face, i)) => (usize::from(face != faces_first), i),
        None => (2 + usize::from(is_composed(symbol)), 0),
    });
}

fn all(kaomoji: bool) -> Vec<String> {
    let mut found: Vec<_> = rows()
        .filter_map(symbol)
        .filter(|&(_, k)| k == kaomoji)
        .collect();
    common_first("えもじ", &mut found);
    found.into_iter().map(|(s, _)| s.to_string()).collect()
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
    if !IN_ORDER.contains(&reading) {
        common_first(reading, &mut found);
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
    let (emoji, end) = self::candidates(reading);
    if emoji.is_empty() && end.is_empty() {
        return candidates;
    }
    let mut faces = named_or_alike(reading)
        .into_iter()
        .filter(|&(face, kaomoji)| kaomoji && !candidates.iter().any(|c| c == face))
        .map(|(face, _)| face.to_string())
        .take(KAOMOJI_INLINE);
    let mut inline = Vec::with_capacity(INLINE + KAOMOJI_INLINE);
    for e in emoji {
        inline.push(e);
        inline.extend(faces.next());
    }
    inline.extend(faces);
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
    let mut at = after_kana.max(out.len().min(WORDS_BEFORE));
    let is_a_sign = |c: &String| !c.chars().any(char::is_alphanumeric);
    while out.get(at).is_some_and(is_a_sign) {
        at += 1;
    }
    out.splice(at..at, inline);
    let mut listed: HashSet<String> = out.iter().cloned().collect();
    out.extend(end.into_iter().filter(|c| listed.insert(c.clone())));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn plain_emoji_come_before_composed_ones() {
        let first = |reading: &str| candidates(reading).0;
        assert_eq!(first("おんな")[..2], ["👩", "👧"]);
        assert_eq!(first("おとこ")[0], "👨");
        assert_eq!(first("あかちゃん")[0], "👶");
        assert_eq!(first("ひと")[..2], ["👤", "👥"]);
        assert!(first("すみません").contains(&"🙇".to_string()));
        assert_eq!(first("さかな")[..2], ["🐟️", "🐠"]);
        for reading in ["はた", "こども", "ひと", "かぞく"] {
            let (inline, end) = candidates(reading);
            let all: Vec<bool> = inline.iter().chain(&end).map(|e| is_composed(e)).collect();
            let emoji = &all[..all.len().min(INLINE + EMOJI_BEFORE_KAOMOJI)];
            assert!(emoji.windows(2).all(|w| w[0] <= w[1]), "{reading}");
            assert!(!emoji[0], "{reading}");
        }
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
    fn a_kaomoji_or_two_go_with_the_first_emoji() {
        let words = [
            "ごめん",
            "ゴメン",
            "御免",
            "五面",
            "5面",
            "御面",
            "後免",
            "後面",
        ];
        let out = insert("ごめん", list(&words));
        assert_eq!(out[..7], words[..7]);
        assert!(out[7..11].iter().any(|c| c.contains("m(")), "{out:?}");
        assert!(out.iter().position(|c| c == "後面").unwrap() < 12);
        let out = insert("わら", list(&["わら", "ワラ", "（笑）", "藁"]));
        assert_eq!(out[..4], ["わら", "ワラ", "（笑）", "藁"]);
        assert_eq!(out.iter().filter(|c| *c == "（笑）").count(), 1);
    }

    #[test]
    fn every_other_reading_is_one_with_a_symbol() {
        for (i, (reading, others)) in ALSO.iter().enumerate() {
            assert!(ALSO[..i].iter().all(|(r, _)| r != reading), "{reading}");
            assert!(others.iter().all(|o| !named(o).is_empty()), "{reading}");
        }
    }

    #[test]
    fn plain_signs_stay_before_the_emoji() {
        let words = [
            "星", "干し", "ほし", "欲し", "干", "乾し", "ホシ", "☆", "★", "保し",
        ];
        let out = insert("ほし", list(&words));
        assert_eq!(out[..10], [&words[..9], &["⭐️"]].concat()[..]);
    }

    #[test]
    fn the_emoji_in_common_use_go_first() {
        for emoji in COMMON.split_whitespace().chain(FACES.split_whitespace()) {
            assert!(
                rows().filter_map(symbol).any(|s| s == (emoji, false)),
                "{emoji}"
            );
        }
        for (reading, first) in [
            ("つき", "🌙"),
            ("ひ", "🔥"),
            ("ほし", "⭐️"),
            ("くるま", "🚗"),
            ("かお", "😊"),
            ("はーと", "❤️"),
            ("みぎ", "➡️"),
            ("すき", "❤️"),
            ("がんばる", "💪"),
            ("えと", "🐭"),
        ] {
            assert_eq!(candidates(reading).0[0], first, "{reading}");
        }
        assert_eq!(candidates("えもじ").1[0], "😊");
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
