use std::sync::OnceLock;

use crate::kana_candidates::to_katakana;
use crate::postprocess::to_half;

struct Unit {
    kana: String,
    word: String,
    signs: Vec<String>,
    leads: bool,
    before_number: bool,
}

const PREFIXES: &[(char, &str)] = &[
    ('k', "きろ"),
    ('M', "めが"),
    ('G', "ぎが"),
    ('T', "てら"),
    ('h', "へくと"),
    ('d', "でし"),
    ('c', "せんち"),
    ('m', "みり"),
    ('μ', "まいくろ"),
    ('n', "なの"),
    ('p', "ぴこ"),
];

const SCALED: &[(&str, &str, &str, &str, Lead)] = &[
    ("おーむ", "オーム", "Ω", "kMGm", Lead::Always),
    ("ぼると", "ボルト", "V", "kMmμn", Lead::Always),
    ("あんぺあ", "アンペア", "A", "kmμnp", Lead::Always),
    ("わっと", "ワット", "W", "kMGTmμ", Lead::Always),
    ("へるつ", "ヘルツ", "Hz", "kMGT", Lead::Always),
    ("ふぁらど", "ファラド", "F", "mμnp", Lead::Always),
    ("へんりー", "ヘンリー", "H", "mμn", Lead::Always),
    ("わっとじ", "ワット時", "Wh", "kMG", Lead::Always),
    ("わっとあわー", "ワットアワー", "Wh", "kMG", Lead::Always),
    ("あんぺあじ", "アンペア時", "Ah", "m", Lead::Always),
    ("あんぺああわー", "アンペアアワー", "Ah", "m", Lead::Always),
    ("ぱすかる", "パスカル", "Pa", "hkM", Lead::Scaled),
    ("めーとる", "メートル", "m", "kcmμn", Lead::Scaled),
    ("ぐらむ", "グラム", "g", "kmμ", Lead::Scaled),
    ("りっとる", "リットル", "L", "dmμ", Lead::Scaled),
    ("ばいと", "バイト", "B", "kMGT", Lead::Scaled),
    ("かろりー", "カロリー", "cal", "k", Lead::Scaled),
    ("びっと", "ビット", "bit", "kMG", Lead::Never),
    ("じゅーる", "ジュール", "J", "kM", Lead::Never),
    ("にゅーとん", "ニュートン", "N", "k", Lead::Never),
    ("びょう", "秒", "s", "mμn", Lead::Never),
    ("ぼるとあんぺあ", "ボルトアンペア", "VA", "kM", Lead::Always),
    ("びっとまいびょう", "ビット毎秒", "bps", "kMG", Lead::Never),
    ("しーべると", "シーベルト", "Sv", "mμ", Lead::Never),
    ("べくれる", "ベクレル", "Bq", "kM", Lead::Never),
    ("じーめんす", "ジーメンス", "S", "mμ", Lead::Never),
];

const PLAIN: &[(&str, &str, &[&str], bool)] = &[
    ("でしべる", "デシベル", &["dB"], true),
    ("ぱーせんと", "パーセント", &["%"], true),
    ("めぐおーむ", "メグオーム", &["MΩ"], true),
    ("しーしー", "シーシー", &["cc"], true),
    ("ど", "度", &["℃", "°"], false),
    ("きろ", "キロ", &["km", "kg"], false),
    ("せんち", "センチ", &["cm"], false),
    ("みり", "ミリ", &["mm"], false),
    ("めが", "メガ", &["MB"], false),
    ("ぎが", "ギガ", &["GB"], false),
    ("てら", "テラ", &["TB"], false),
    ("とん", "トン", &["t"], false),
    ("いんち", "インチ", &["in"], false),
    ("ぴくせる", "ピクセル", &["px"], false),
    ("ぽいんと", "ポイント", &["pt"], false),
    ("もる", "モル", &["mol"], false),
    ("けるびん", "ケルビン", &["K"], false),
    ("てすら", "テスラ", &["T"], false),
    ("くーろん", "クーロン", &["C"], false),
    ("るくす", "ルクス", &["lx"], false),
    ("るーめん", "ルーメン", &["lm"], false),
    ("へくたーる", "ヘクタール", &["ha"], false),
    ("かいてんまいふん", "回転毎分", &["rpm"], false),
    ("めーとるまいびょう", "メートル毎秒", &["m/s"], false),
    ("きろめーとるまいじ", "キロメートル毎時", &["km/h"], false),
    ("ぱーみる", "パーミル", &["‰"], false),
    ("らじあん", "ラジアン", &["rad"], false),
    ("ばーる", "バール", &["bar"], false),
    ("のっと", "ノット", &["kt"], false),
    ("まいる", "マイル", &["mi"], false),
    ("ふぃーと", "フィート", &["ft"], false),
    ("ぽんど", "ポンド", &["lb"], false),
    ("おんす", "オンス", &["oz"], false),
    ("へいべい", "平米", &["㎡", "m²"], false),
    ("へいほうめーとる", "平方メートル", &["㎡", "m²"], false),
    (
        "へいほうせんちめーとる",
        "平方センチメートル",
        &["cm²"],
        false,
    ),
    ("へいほうきろめーとる", "平方キロメートル", &["km²"], false),
    ("りっぽうめーとる", "立方メートル", &["㎥", "m³"], false),
    (
        "りっぽうせんちめーとる",
        "立方センチメートル",
        &["cm³"],
        false,
    ),
];

const MONEY: &[(&str, &str, &str)] = &[
    ("えん", "円", "¥"),
    ("どる", "ドル", "$"),
    ("ゆーろ", "ユーロ", "€"),
];

const IN_A_SENTENCE: usize = 3;

#[derive(Clone, Copy, PartialEq)]
enum Lead {
    Always,
    Scaled,
    Never,
}

fn units() -> &'static [Unit] {
    static UNITS: OnceLock<Vec<Unit>> = OnceLock::new();
    UNITS.get_or_init(|| {
        let mut out = Vec::new();
        for &(kana, word, sign, scales, lead) in SCALED {
            out.push(Unit {
                kana: kana.into(),
                word: word.into(),
                signs: vec![sign.into()],
                leads: lead == Lead::Always,
                before_number: false,
            });
            for &(letter, name) in PREFIXES.iter().filter(|(c, _)| scales.contains(*c)) {
                let letter = match (letter, sign) {
                    ('k', "B") => 'K',
                    _ => letter,
                };
                let signs = match (letter, sign) {
                    ('m' | 'd', "L") => vec![format!("{letter}l"), format!("{letter}L")],
                    _ => vec![format!("{letter}{sign}")],
                };
                out.push(Unit {
                    kana: format!("{name}{kana}"),
                    word: format!("{}{word}", to_katakana(name)),
                    signs,
                    leads: lead != Lead::Never,
                    before_number: false,
                });
            }
        }
        for &(kana, word, signs, leads) in PLAIN {
            out.push(Unit {
                kana: kana.into(),
                word: word.into(),
                signs: signs.iter().map(|s| s.to_string()).collect(),
                leads,
                before_number: false,
            });
        }
        for &(kana, word, sign) in MONEY {
            out.push(Unit {
                kana: kana.into(),
                word: word.into(),
                signs: vec![sign.into()],
                leads: false,
                before_number: true,
            });
        }
        out
    })
}

struct Count {
    number: usize,
    at: usize,
    end: usize,
    unit: &'static Unit,
}

fn is_digit(c: char) -> bool {
    to_half(c).is_ascii_digit()
}

fn number_before(text: &str, at: usize) -> Option<usize> {
    let number = text[..at]
        .char_indices()
        .rev()
        .take_while(|&(_, c)| is_digit(c) || matches!(to_half(c), '.' | ','))
        .last()?
        .0;
    let last = text[..at].chars().next_back()?;
    is_digit(last).then_some(number)
}

fn goes_on(form: &str, next: Option<char>) -> bool {
    let Some(next) = next else {
        return false;
    };
    match form.chars().next_back() {
        Some(c) if c.is_ascii_alphanumeric() => to_half(next).is_ascii_alphanumeric(),
        Some('度') => crate::reading_align::is_kanji(next),
        Some('ァ'..='ヶ' | 'ー') => matches!(next, 'ァ'..='ヶ' | 'ー'),
        _ => false,
    }
}

fn counts(reading: &str, text: &str, after_a_number: bool) -> Vec<Count> {
    let half: String = text.chars().map(to_half).collect();
    let mut found = counts_in(reading, &half, after_a_number);
    if half.len() != text.len() && !found.is_empty() {
        let ends = |s: &str| -> Vec<usize> {
            let starts = s.char_indices().map(|(i, _)| i);
            starts.chain(std::iter::once(s.len())).collect()
        };
        let (from, to) = (ends(&half), ends(text));
        let moved = |at: usize| from.binary_search(&at).map_or(at, |i| to[i]);
        for c in &mut found {
            c.number = moved(c.number);
            c.at = moved(c.at);
            c.end = moved(c.end);
        }
    }
    found
}

fn counts_in(reading: &str, text: &str, after_a_number: bool) -> Vec<Count> {
    let read: Vec<&Unit> = units()
        .iter()
        .filter(|u| reading.contains(u.kana.as_str()))
        .collect();
    let mut out: Vec<Count> = Vec::new();
    if read.is_empty() {
        return out;
    }
    for (at, _) in text.char_indices() {
        let number = match number_before(text, at) {
            Some(number) => number,
            None if at == 0 && after_a_number => 0,
            None => continue,
        };
        let rest = &text[at..];
        let longest = read
            .iter()
            .flat_map(|&u| {
                std::iter::once(&u.word)
                    .chain(&u.signs)
                    .map(move |form| (u, form))
            })
            .filter(|(_, form)| {
                rest.strip_prefix(form.as_str())
                    .is_some_and(|after| !goes_on(form, after.chars().next()))
            })
            .max_by_key(|(u, form)| (form.len(), u.kana.len()));
        if let Some((unit, form)) = longest {
            out.push(Count {
                number,
                at,
                end: at + form.len(),
                unit,
            });
        }
    }
    out
}

fn written(
    text: &str,
    counts: &[Count],
    form: impl Fn(&'static Unit) -> Option<&'static str>,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    for c in counts {
        let Some(form) = form(c.unit) else {
            continue;
        };
        let sign = form != c.unit.word;
        if sign && c.unit.before_number && c.number < c.at {
            out.push_str(&text[from..c.number]);
            out.push_str(form);
            out.push_str(&text[c.number..c.at]);
        } else if sign && c.unit.before_number {
            continue;
        } else {
            out.push_str(&text[from..c.at]);
            out.push_str(form);
        }
        from = c.end;
    }
    out.push_str(&text[from..]);
    out
}

fn chosen_form(unit: &'static Unit, reading: &str, chosen: &str) -> Option<&'static str> {
    let half: String = chosen.chars().map(to_half).collect();
    if unit.before_number && counted(reading, unit) {
        let sign = unit.signs[0].as_str();
        let before = half
            .match_indices(sign)
            .any(|(i, _)| half[i + sign.len()..].chars().next().is_some_and(is_digit));
        if before {
            return Some(sign);
        }
    }
    let count = counts_in(reading, &half, false)
        .into_iter()
        .find(|c| c.unit.kana == unit.kana)?;
    let written = &half[count.at..count.end];
    std::iter::once(&unit.word)
        .chain(&unit.signs)
        .find(|form| *form == written)
        .map(String::as_str)
}

fn counted(reading: &str, unit: &Unit) -> bool {
    reading
        .match_indices(unit.kana.as_str())
        .any(|(at, _)| number_before(reading, at).is_some())
}

fn put(list: &mut Vec<String>, at: usize, text: String) -> usize {
    if list.iter().take(at).any(|c| *c == text) {
        return at;
    }
    list.retain(|c| *c != text);
    list.insert(at.min(list.len()), text);
    at + 1
}

const SUMS: &[(&str, &str, &str)] = &[
    ("たす", "足す", "+"),
    ("ひく", "引く", "-"),
    ("かける", "かける", "×"),
    ("わる", "割る", "÷"),
];

fn sum(reading: &str) -> Option<(String, String)> {
    let [mut numbers, mut word, mut signs] = [(); 3].map(|()| reading.to_string());
    for (kana, written, sign) in SUMS {
        numbers = numbers.replace(kana, " ");
        word = word.replace(kana, written);
        signs = signs.replace(kana, sign);
    }
    let is_a_number = |n: &str| {
        n.starts_with(is_digit)
            && n.ends_with(is_digit)
            && n.chars().all(|c| is_digit(c) || matches!(c, '.' | ','))
    };
    (numbers.contains(' ') && numbers.split(' ').all(is_a_number)).then_some((word, signs))
}

const MISREAD: &[(&str, char, &str)] = &[
    ("かける", '駆', "かける"),
    ("わる", '悪', "割る"),
    ("わり", '部', "分"),
];

fn mended(reading: &str, text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let read = crate::postprocess::reading_of_each(text, reading).unwrap_or_default();
    let said_so = |i: usize, kana: &str| read.get(i).is_none_or(|said| said == kana);
    let mut out = String::with_capacity(text.len());
    for (i, &c) in chars.iter().enumerate() {
        let digits = chars[..i]
            .iter()
            .rev()
            .take_while(|&&c| is_digit(c))
            .count();
        let then = match c {
            '部' => digits < i && chars[i - digits - 1] == '割',
            _ => chars.get(i + 1).is_some_and(|&c| is_digit(c)),
        };
        match MISREAD.iter().find(|(kana, wrong, _)| {
            *wrong == c && reading.contains(kana) && (c == '部' || said_so(i, kana))
        }) {
            Some((_, _, right)) if digits > 0 && then => out.push_str(right),
            _ => out.push(c),
        }
    }
    out
}

fn in_the_scale_said(reading: &str, text: String) -> String {
    let mut text = text;
    let said = |u: &&Unit| {
        let other = match u.kana.strip_prefix("みり") {
            Some(unit) => format!("めが{unit}"),
            None => match u.kana.strip_prefix("めが") {
                Some(unit) => format!("みり{unit}"),
                None => return false,
            },
        };
        reading.contains(&u.kana) && !reading.contains(&other)
    };
    for sign in units().iter().filter(said).flat_map(|u| &u.signs) {
        let (scale, unit) = sign.split_at(1);
        let other = match scale {
            "m" => format!("M{unit}"),
            _ => format!("m{unit}"),
        };
        let letter = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphabetic());
        let alone = |text: &str, i: usize| {
            !letter(text[..i].chars().next_back())
                && !letter(text[i + other.len()..].chars().next())
        };
        while let Some((i, _)) = text
            .match_indices(other.as_str())
            .find(|&(i, _)| !reading.contains(&other) && alone(&text, i))
        {
            text.replace_range(i..i + other.len(), sign);
        }
    }
    text
}

fn with_a_point(reading: &str, text: &str) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    let is_numeral = |c: &char| crate::postprocess::numeral(*c) || *c == '零';
    let one = |c: char| match c {
        '零' => Some(0),
        c => crate::postprocess::digit_said(to_half(c)),
    };
    (1..chars.len())
        .filter(|&i| chars[i] == '点')
        .find_map(|i| {
            let before = chars[..i].iter().rev().take_while(|c| is_numeral(c));
            let start = i - before.count();
            let whole: Vec<char> = chars[start..i]
                .iter()
                .map(|&c| if c == '零' { '〇' } else { to_half(c) })
                .collect();
            let digits: String = chars[i + 1..]
                .iter()
                .map_while(|&c| one(c))
                .map(|d| d.to_string())
                .collect();
            let end = i + 1 + digits.len();
            let ends = |c: &char| !matches!(c, '十' | '百' | '千' | '点');
            if whole.is_empty() || digits.is_empty() || !chars.get(end).is_none_or(ends) {
                return None;
            }
            let typed = reading.contains(&format!("てん{digits}"));
            if typed && (digits.len() > 1 || chars.get(end) == Some(&'円')) {
                return None;
            }
            let whole = crate::postprocess::number_said(&whole)?;
            let [head, tail] = [&chars[..start], &chars[end..]].map(String::from_iter);
            Some(format!("{head}{whole}.{digits}{tail}"))
        })
}

fn with_points(
    reading: &str,
    list: Vec<String>,
    numbers: bool,
    shown: impl Fn(String) -> String,
) -> Vec<String> {
    let typed = reading.contains(is_digit);
    let mut out: Vec<String> = Vec::with_capacity(list.len() + 1);
    for (i, text) in list.into_iter().enumerate() {
        let number = with_a_point(reading, &text).filter(|_| numbers || typed);
        let stays = number.is_none() || i == 0 || !text.contains(is_digit);
        out.extend(number.map(&shown));
        out.extend(stays.then_some(text));
    }
    if let Some(number) = crate::numbers::decimal(reading).filter(|_| numbers) {
        let is_a_word = reading.ends_with("てんに") || reading.starts_with("はってん");
        let at = usize::from(is_a_word);
        put(&mut out, at, shown(number));
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|text| seen.insert(text.clone()));
    out
}

pub fn arrange(
    reading: &str,
    context: &str,
    mut list: Vec<String>,
    numbers: bool,
    shown: impl Fn(String) -> String,
    chosen: impl FnOnce() -> Vec<(String, String)>,
) -> Vec<String> {
    if reading.contains(is_digit) && MISREAD.iter().any(|(kana, ..)| reading.contains(kana)) {
        let mut seen = std::collections::HashSet::new();
        list = list.iter().map(|text| mended(reading, text)).collect();
        list.retain(|text| seen.insert(text.clone()));
    }
    if reading.contains("みり") || reading.contains("めが") {
        let mut seen = std::collections::HashSet::new();
        list = list
            .into_iter()
            .map(|text| in_the_scale_said(reading, text))
            .filter(|text| seen.insert(text.clone()))
            .collect();
    }
    if reading.contains("てん") {
        list = with_points(reading, list, numbers, &shown);
    }
    let measured = units().iter().filter(|_| numbers).find_map(|u| {
        let said = reading.strip_suffix(u.kana.as_str())?;
        let whole = || crate::numbers::kana_number(said).filter(|_| u.leads);
        let number = crate::numbers::decimal(said).or_else(|| Some(whole()?.to_string()))?;
        Some(format!("{number}{}", u.kana))
    });
    let reading = measured.as_deref().unwrap_or(reading);
    if let Some((word, signs)) = sum(reading).filter(|_| numbers) {
        let named = [reading.to_string(), word.replace("かける", "掛ける")];
        if list.first().is_none_or(|top| !named.contains(top)) {
            put(&mut list, 0, shown(word));
        }
        put(&mut list, 1, shown(signs));
        return list;
    }
    let after_a_number = context.chars().next_back().is_some_and(is_digit);
    let alone = units().iter().find(|u| {
        reading.strip_suffix(u.kana.as_str()).is_some_and(|number| {
            number_before(number, number.len()) == Some(0) || number.is_empty() && after_a_number
        })
    });
    if let Some(unit) = alone {
        let number = &reading[..reading.len() - unit.kana.len()];
        let forms = std::iter::once(&unit.word).chain(&unit.signs);
        let mut forms = forms.map(|form| shown(format!("{number}{form}")));
        let word = forms.next().unwrap_or_default();
        if list
            .first()
            .is_none_or(|top| *top != word && !forms.any(|form| form == *top))
        {
            put(&mut list, 0, word);
        }
    } else if let Some(unit) = units().iter().find(|u| u.leads && u.kana == reading) {
        if list.first().is_some_and(|top| unit.signs.contains(top)) {
            put(&mut list, 0, unit.word.clone());
        }
        for (i, sign) in unit.signs.iter().enumerate() {
            put(&mut list, 1 + i, shown(sign.clone()));
        }
        return list;
    }
    let Some((base, top, found)) = list.iter().take(2).enumerate().find_map(|(i, c)| {
        let found = counts(reading, c, after_a_number);
        (!found.is_empty()).then(|| (i, c.clone(), found))
    }) else {
        return list;
    };
    let after = found.last().map_or("", |c| &top[c.end..]);
    let is_short = found.len() == 1
        && found[0].number == 0
        && after.chars().count() <= 2
        && after.chars().all(crate::reading_align::is_kana);
    let chosen = chosen();
    let first = shown(written(&top, &found, |u| {
        let named = ["ど", "きろ"].contains(&u.kana.as_str());
        chosen
            .iter()
            .filter(|_| is_short || !named)
            .find_map(|(reading, chosen)| chosen_form(u, reading, chosen))
            .or_else(|| u.leads.then(|| u.signs[0].as_str()))
    }));
    let in_words = shown(written(&top, &found, |u| Some(u.word.as_str())));
    let most = found.iter().map(|c| c.unit.signs.len()).max().unwrap_or(0);
    let in_signs: Vec<String> = (0..most)
        .map(|i| {
            shown(written(&top, &found, |u| {
                Some(u.signs[i.min(u.signs.len() - 1)].as_str())
            }))
        })
        .collect();
    let leads = first != top;
    put(&mut list, base, first);
    let mut at = if is_short || leads {
        base + 1
    } else {
        IN_A_SENTENCE.min(list.len())
    };
    at = put(&mut list, at, in_words);
    for text in in_signs {
        at = put(&mut list, at, text);
    }
    list
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(reading: &str, context: &str, given: &[&str]) -> Vec<String> {
        let given = given.iter().map(|s| s.to_string()).collect();
        arrange(reading, context, given, true, |s| s, Vec::new)
    }

    #[test]
    fn milli_is_not_mega() {
        assert_eq!(
            list("みりあんぺあ", "", &["MA", "mA", "ミリアンペア"]),
            ["ミリアンペア", "mA"]
        );
        assert_eq!(
            list("みりぼるとの", "", &["MVの", "mVの", "ミリボルトの"]),
            ["mVの", "ミリボルトの"]
        );
        assert_eq!(
            list("5みりあんぺあ", "", &["5mA", "5MA"]),
            ["5mA", "5ミリアンペア"]
        );
        assert_eq!(
            list("めがわっと", "", &["メガワット", "mW", "MW"]),
            ["メガワット", "MW"]
        );
        assert_eq!(list("MAのみりあんぺあ", "", &["MAのmA"]), ["MAのmA"]);
        assert_eq!(
            list("みりあんぺあ", "", &["DMA", "MAC"]),
            ["DMA", "mA", "MAC"]
        );
    }

    #[test]
    fn no_number_is_added_when_number_candidates_are_off() {
        for (reading, given) in [
            ("さんてんいちよん", "三点一四"),
            ("10たす5", "10多数5"),
            ("さんてんごきろ", "三点五キロ"),
        ] {
            let with = |numbers: bool| {
                arrange(
                    reading,
                    "",
                    vec![given.to_string()],
                    numbers,
                    |s| s,
                    Vec::new,
                )
            };
            assert_eq!(with(false), [given]);
            assert!(with(true).len() > 1, "{reading}");
        }
        let kept = arrange("10きろ", "", vec!["10キロ".into()], false, |s| s, Vec::new);
        assert!(kept.contains(&"10km".to_string()), "{kept:?}");
    }

    #[test]
    fn a_rule_applies_only_where_the_reading_says_so() {
        for (reading, given) in [
            ("1みりわっとと2めがわっと", "1mWと2MW"),
            ("5みりぼるとと3めがぼると", "5mVと3MV"),
            ("4く2だいをみかける", "4駆2台を見かける"),
            ("1てん500えん", "1点500円"),
            ("3てん100えん", "3点100円"),
        ] {
            assert_eq!(list(reading, "", &[given])[0], given, "{reading}");
        }
        assert_eq!(list("1てん5ばい", "", &["1点5倍"])[0], "1.5倍");
    }

    #[test]
    fn a_sum_is_read_as_one() {
        let two = |reading: &str, given: &[&str]| list(reading, "", given)[..2].to_vec();
        assert_eq!(two("5かける3", &["5駆3", "5かける3"]), ["5かける3", "5×3"]);
        assert_eq!(
            two("10たす5ひく2", &["10足す5引く2"]),
            ["10足す5引く2", "10+5-2"]
        );
        assert_eq!(two("9わる3", &["9悪3"]), ["9割る3", "9÷3"]);
        assert_eq!(two("5かける3", &["5掛ける3"]), ["5掛ける3", "5×3"]);
        assert_eq!(list("3かける", "", &["3駆ける"]), ["3駆ける"]);
        let given = ["答え5駆3", "答え5かける3", "答え5書ける3"];
        assert_eq!(
            list("こたえ5かける3", "", &given),
            ["答え5かける3", "答え5書ける3"]
        );
        assert_eq!(list("4く2だい", "", &["4駆2台"]), ["4駆2台"]);
        assert_eq!(list("3わり5ぶ", "", &["3割5部", "3割5分"]), ["3割5分"]);
        assert_eq!(list("4わりの2ぶ", "", &["4割の2部"]), ["4割の2部"]);
        assert_eq!(list("たす5", "", &["足す5"]), ["足す5"]);
    }

    #[test]
    fn a_number_said_with_a_point_is_a_decimal() {
        let all = |reading: &str, given: &[&str]| list(reading, "", given).join(" ");
        assert_eq!(
            all(
                "いってんごばい",
                &["1点5倍", "一点五倍", "一点5倍", "一転五倍"]
            ),
            "1.5倍 1点5倍 一点五倍 一転五倍"
        );
        assert_eq!(
            all("さんてんよんまんにん", &["三点四万人", "3点4万人"]),
            "3.4万人 三点四万人"
        );
        assert_eq!(all("れいてんごびょう", &["零点5秒"]), "0.5秒 0.5s 零点5秒");
        assert_eq!(all("れいてんご", &["れ移転後"]), "0.5 れ移転後");
        assert_eq!(all("はってんご", &["発展後"]), "発展後 8.5");
        assert_eq!(
            list("さんじゅうろくてんごど", "", &["3重6点五度"])[..3],
            ["36.5度", "36.5℃", "36.5°"]
        );
        assert_eq!(
            all("いってんに", &["一転に", "一点に"]),
            "一転に 1.2 一点に"
        );
        for (reading, text) in [
            ("いってんいってん", "1点1点"),
            ("いってんごせんえん", "1点5千円"),
            ("さんてんひゃくえん", "三点百円"),
            ("このてんについて", "この点について"),
            ("ひゃくてんごうかく", "100点合格"),
        ] {
            assert_eq!(all(reading, &[text]), text);
        }
    }

    #[test]
    fn a_form_chosen_for_one_number_is_the_form_for_the_others() {
        let first = |reading: &str, top: &str, chosen: &[(&str, &str)]| {
            let given = vec![top.to_string(), "別の候補".to_string()];
            let chosen = chosen
                .iter()
                .map(|(r, c)| (r.to_string(), c.to_string()))
                .collect();
            arrange(reading, "", given, true, |s| s, || chosen)[0].clone()
        };
        let volts = [("22ぼると", "22ボルト")];
        assert_eq!(first("5ぼると", "5V", &volts), "5ボルト");
        assert_eq!(first("12ぼるとでんげん", "12V電源", &volts), "12ボルト電源");
        assert_eq!(first("5おーむ", "5オーム", &volts), "5Ω");
        let volts = [("5ぼると", "5V"), ("22ぼると", "22ボルト")];
        assert_eq!(first("9ぼると", "9ボルト", &volts), "9V");
        let sent = [("10ぱーせんとの", "10パーセントの"), ("5めーとる", "５ｍ")];
        assert_eq!(first("80ぱーせんと", "80パーセント", &sent), "80パーセント");
        assert_eq!(first("8めーとる", "8メートル", &sent), "8m");
        assert_eq!(first("8どる", "8ドル", &[("5どる", "＄5")]), "$8");
        let hot = [("36ど", "36℃")];
        assert_eq!(first("5ど", "5度", &hot), "5℃");
        assert_eq!(first("3どたべた", "3度食べた", &hot), "3度食べた");
    }

    #[test]
    fn full_width_digits_are_a_number_too() {
        let got = list("２２ぼると", "", &["２２Ｖ", "二"]);
        assert_eq!(got[..2], ["２２V", "２２ボルト"]);
    }

    #[test]
    fn a_unit_after_a_number_is_its_sign_and_then_its_word() {
        for (reading, top, wanted) in [
            ("22おーむ", "22オーム", ["22Ω", "22オーム"]),
            ("4.7ぼると", "4.7V", ["4.7V", "4.7ボルト"]),
            (
                "22きろおーむの",
                "22キロオームの",
                ["22kΩの", "22キロオームの"],
            ),
            (
                "10まいくろふぁらど",
                "10マイクロファラド",
                ["10μF", "10マイクロファラド"],
            ),
            ("16ぎがばいと", "16ギガバイト", ["16GB", "16ギガバイト"]),
            ("3きろばいと", "3キロバイト", ["3KB", "3キロバイト"]),
            ("10ぱーせんと", "10パーセント", ["10%", "10パーセント"]),
            ("5みりびょう", "5ミリ秒", ["5ミリ秒", "5ms"]),
            ("2りっとる", "2リットル", ["2リットル", "2L"]),
            ("100えん", "100円", ["100円", "¥100"]),
            ("22どる", "22ドル", ["22ドル", "$22"]),
            ("22めが", "22目が", ["22メガ", "22MB"]),
        ] {
            let got = list(reading, "", &[top, "別の候補"]);
            assert_eq!(got[..2], wanted, "{reading}");
            assert!(got.contains(&"別の候補".to_string()));
        }
        assert_eq!(
            list("22ど", "", &["22度", "22土"])[..4],
            ["22度", "22℃", "22°", "22土"]
        );
    }

    #[test]
    fn a_count_the_model_wrote_wrong_or_second_is_put_right() {
        assert_eq!(
            list("5みりあんぺああわー", "", &["5mAhアワー"])[..3],
            ["5mAh", "5ミリアンペアアワー", "5mAhアワー"]
        );
        assert_eq!(
            list("にじゅうにおーむ", "", &["二十二オーム", "22オーム", "三"]),
            ["22Ω", "22オーム", "二十二オーム", "三"]
        );
        let given = ["五十キロ", "50キロ"];
        assert_eq!(list("ごじゅっきろ", "", &given)[..2], given);
        for (reading, word, sign) in [
            ("3000かいてんまいふん", "3000回転毎分", "3000rpm"),
            ("60きろめーとるまいじ", "60キロメートル毎時", "60km/h"),
            ("100めがびっとまいびょう", "100メガビット毎秒", "100Mbps"),
            ("3みりしーべると", "3ミリシーベルト", "3mSv"),
            ("10へいべい", "10平米", "10㎡"),
        ] {
            assert_eq!(list(reading, "", &[word])[..2], [word, sign]);
        }
        let got = list("36ど5ふん", "", &["36度5分", "36度五分", "三", "四"]);
        assert_eq!(got[..3], ["36度5分", "36度五分", "三"]);
    }

    #[test]
    fn what_is_no_count_stays() {
        for (reading, given) in [
            ("おーむがい", vec!["オーム貝", "オームガイ"]),
            ("2どめの", vec!["2度目の", "二度目の"]),
            ("5きろく", vec!["5記録", "五記録"]),
            ("22えんそく", vec!["22遠足"]),
            ("さんぼると", vec!["三ボルト"]),
        ] {
            assert_eq!(list(reading, "", &given), given, "{reading}");
        }
    }

    #[test]
    fn a_unit_typed_after_the_number_was_committed_is_one_too() {
        assert_eq!(
            list("おーむ", "抵抗は22", &["オーム", "Ω"]),
            ["Ω", "オーム"]
        );
        assert_eq!(list("どる", "100", &["ドル", "取る"]), ["ドル", "取る"]);
        assert_eq!(
            list("きろおーむ", "", &["キロオーム"]),
            ["キロオーム", "kΩ"]
        );
    }

    #[test]
    fn in_a_sentence_the_sign_of_an_everyday_unit_leaves_the_first_places() {
        let given = [
            "部屋は20平方メートルです",
            "部屋派20平方メートルです",
            "三",
            "四",
        ];
        let got = list("へやは20へいほうめーとるです", "", &given);
        assert_eq!(got[..3], given[..3]);
        assert_eq!(got[3], "部屋は20㎡です");
        let got = list("ていこうは22おーむです", "", &["抵抗は22オームです", "二"]);
        assert_eq!(got[..2], ["抵抗は22Ωです", "抵抗は22オームです"]);
    }
}
