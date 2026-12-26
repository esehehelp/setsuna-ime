//! Candidates for numbers, made by rule as Mozc's number, date and
//! calculator rewriters and azooKey's special conversions make them (the
//! rules are facts: era start years, numeral characters; no code taken):
//!
//! - digits: the dates they may be first (three or four digits: 1001 ->
//!   10月1日, 10/1, 10/01; eight: 20261001 -> 2026/10/01, 2026年10月1日) and their times (10:01, 10時1分), then 1,234 /
//!   １２３４ / 千二百三十四 / 一二三四 / 壱阡弐百参拾四 / 1万2345, circled
//!   and Roman numerals for small ones (and the times of digits that are
//!   no date: 2025, 20:25);
//! - a number read in kana (じゅうに, さんぜんまん): 12 and 十二;
//! - a year: 2025ねん -> 令和7年 (both eras in a year of a change),
//!   れいわ7ねん -> 2025年;
//! - a calculation typed with `=` before or after it (1+2=): its result
//!   first, then the expression with it;
//! - `U+3042`: the character.

/// Eras from Meiji, with their first years.
const ERAS: &[(&str, &str, i64)] = &[
    ("令和", "れいわ", 2019),
    ("平成", "へいせい", 1989),
    ("昭和", "しょうわ", 1926),
    ("大正", "たいしょう", 1912),
    ("明治", "めいじ", 1868),
];

/// Candidates for `reading` that are a number (empty when it is none).
pub fn candidates(reading: &str) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(c) = calculation(reading) {
        out.extend(c);
    } else if let Some(c) = unicode(reading) {
        out.push(c);
    } else if let Some(c) = year(reading) {
        out.extend(c);
    } else if reading.chars().all(|c| c.is_ascii_digit()) && !reading.is_empty() {
        out.extend(digit_forms(reading));
    } else if let Some(c) = date_or_time(reading) {
        out.extend(c);
    } else if let Some(n) = kana_number(reading) {
        out.push(n.to_string());
        if n >= 1000 {
            out.push(group(n));
        }
        out.push(kanji(n));
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|c| c != reading && seen.insert(c.clone()));
    out
}

/// Whether `reading` is digits only or a calculation: what its candidates
/// are needs no model.
pub fn stands_alone(reading: &str) -> bool {
    !reading.is_empty() && reading.chars().all(|c| c.is_ascii_digit()) || is_calculation(reading)
}

/// Whether the result of `reading` is a calculation (its result goes first).
pub fn is_calculation(reading: &str) -> bool {
    calculation(reading).is_some()
}

/// `candidates` with the number candidates in: a calculation's first, the
/// others after the kana forms (as the date and time candidates go).
pub fn insert(reading: &str, candidates: Vec<String>, generated: Vec<String>) -> Vec<String> {
    if generated.is_empty() {
        return candidates;
    }
    if is_calculation(reading) {
        let mut out = generated;
        for c in candidates {
            if !out.contains(&c) {
                out.push(c);
            }
        }
        return out;
    }
    let said = kana_number(reading).is_some();
    if let Some(top) = candidates.first().filter(|c| said && generated.contains(c)) {
        let mut out = vec![top.clone()];
        for c in generated.into_iter().chain(candidates) {
            if !out.contains(&c) {
                out.push(c);
            }
        }
        return out;
    }
    crate::date_time::insert(reading, candidates, generated)
}

pub fn decimal(reading: &str) -> Option<String> {
    let (whole, mut rest) = reading.split_once("てん")?;
    let whole = match whole {
        "れい" | "れー" | "ぜろ" => 0,
        "し" | "く" | "よ" | "せん" | "まん" | "おく" | "ちょう" => return None,
        _ => kana_value(whole)?,
    };
    let mut out = format!("{whole}.");
    while !rest.is_empty() {
        let (kana, digit) = [
            ("れい", '0'),
            ("ぜろ", '0'),
            ("いち", '1'),
            ("に", '2'),
            ("さん", '3'),
            ("よん", '4'),
            ("ご", '5'),
            ("ろく", '6'),
            ("なな", '7'),
            ("はち", '8'),
            ("きゅう", '9'),
        ]
        .into_iter()
        .find(|(kana, _)| rest.starts_with(kana))?;
        out.push(digit);
        rest = &rest[kana.len()..];
    }
    (!out.ends_with('.')).then_some(out)
}

/// The forms of a number typed in digits: its dates and its times, then
/// the number's own; digits that are no date (2025, 1200) have their times
/// after those, as before dates came first.
fn digit_forms(digits: &str) -> Vec<String> {
    let mut out = dates(digits);
    let date = !out.is_empty();
    if date {
        out.extend(times(digits));
    }
    let trimmed = digits.trim_start_matches('0');
    let n: Option<u64> = digits.parse().ok().filter(|_| digits.len() <= 16);
    if let Some(n) = n {
        if n >= 1000 && trimmed.len() == digits.len() {
            out.push(group(n));
        }
    }
    out.push(crate::char_forms::to_full_ascii(digits));
    if let Some(n) = n.filter(|_| trimmed.len() == digits.len() || digits == "0") {
        out.push(kanji(n));
        if digits.len() > 1 {
            out.push(digits.chars().map(kanji_digit).collect());
        }
        if n >= 10_000 {
            out.push(man(n));
        }
        out.push(daiji(n));
        if let Some(c) = circled(n) {
            out.push(c);
        }
        if let Some(r) = roman(n) {
            out.push(r);
        }
    } else {
        out.push(digits.chars().map(kanji_digit).collect());
    }
    if !date {
        out.extend(times(digits));
    }
    out
}

/// 1,234,567
fn group(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn kanji_digit(c: char) -> char {
    "〇一二三四五六七八九"
        .chars()
        .nth(c.to_digit(10).unwrap_or(0) as usize)
        .unwrap_or(c)
}

const BIG: [(u64, &str); 4] = [
    (1_0000_0000_0000_0000, "京"),
    (1_0000_0000_0000, "兆"),
    (1_0000_0000, "億"),
    (1_0000, "万"),
];

/// 千二百三十四万五千六百七十八 (positional kanji with 十百千 and 万億兆京).
fn kanji(n: u64) -> String {
    if n == 0 {
        return "〇".to_string();
    }
    fn below(n: u64, units: [&str; 3], digits: &str) -> String {
        let d: Vec<char> = digits.chars().collect();
        let mut out = String::new();
        for (i, (p, u)) in [(1000, units[2]), (100, units[1]), (10, units[0])]
            .iter()
            .enumerate()
        {
            let _ = i;
            let k = (n / p) % 10;
            if k > 1 {
                out.push(d[k as usize]);
            }
            if k > 0 {
                out.push_str(u);
            }
        }
        let k = n % 10;
        if k > 0 {
            out.push(d[k as usize]);
        }
        out
    }
    let mut out = String::new();
    let mut rest = n;
    for (unit, name) in BIG {
        if rest >= unit {
            out.push_str(&below(
                rest / unit,
                ["十", "百", "千"],
                "〇一二三四五六七八九",
            ));
            out.push_str(name);
            rest %= unit;
        }
    }
    out.push_str(&below(rest, ["十", "百", "千"], "〇一二三四五六七八九"));
    out
}

/// 大字: 壱萬弐阡参百四拾伍 as used on documents (壱弐参, 拾 阡 萬; 1 is
/// always written).
fn daiji(n: u64) -> String {
    if n == 0 {
        return "零".to_string();
    }
    let d: Vec<char> = "零壱弐参四伍六七八九".chars().collect();
    let below = |n: u64| {
        let mut out = String::new();
        for (p, u) in [(1000, '阡'), (100, '百'), (10, '拾')] {
            let k = (n / p) % 10;
            if k > 0 {
                out.push(d[k as usize]);
                out.push(u);
            }
        }
        if n % 10 > 0 {
            out.push(d[(n % 10) as usize]);
        }
        out
    };
    let mut out = String::new();
    let mut rest = n;
    for (unit, name) in BIG {
        if rest >= unit {
            out.push_str(&below(rest / unit));
            out.push_str(if name == "万" { "萬" } else { name });
            rest %= unit;
        }
    }
    out.push_str(&below(rest));
    out
}

/// 1万2345, 3億
pub(crate) fn man(n: u64) -> String {
    let mut out = String::new();
    let mut rest = n;
    for (unit, name) in BIG {
        if rest >= unit {
            out.push_str(&(rest / unit).to_string());
            out.push_str(name);
            rest %= unit;
        }
    }
    if rest > 0 {
        out.push_str(&rest.to_string());
    }
    out
}

fn circled(n: u64) -> Option<String> {
    let c = match n {
        1..=20 => 0x2460 + n as u32 - 1,
        21..=35 => 0x3251 + n as u32 - 21,
        36..=50 => 0x32B1 + n as u32 - 36,
        _ => return None,
    };
    char::from_u32(c).map(String::from)
}

fn roman(n: u64) -> Option<String> {
    match n {
        1..=12 => char::from_u32(0x2160 + n as u32 - 1).map(String::from),
        _ => None,
    }
}

/// 3 digits: 1:23 1時23分; 4 digits: 12:34 12時34分 (when the parts are a
/// time).
fn times(d: &str) -> Vec<String> {
    let (a, b) = match d.len() {
        3 => d.split_at(1),
        4 => d.split_at(2),
        _ => return Vec::new(),
    };
    let (Ok(h), Ok(m)) = (a.parse::<u32>(), b.parse::<u32>()) else {
        return Vec::new();
    };
    if h <= 24 && m < 60 {
        let time = match m {
            0 => format!("{h}時"),
            m => format!("{h}時{m}分"),
        };
        vec![format!("{h}:{b}"), time]
    } else {
        Vec::new()
    }
}

fn date_or_time(reading: &str) -> Option<Vec<String>> {
    let half: String = reading.chars().map(crate::postprocess::to_half).collect();
    let mark = half.chars().find(|c| !c.is_ascii_digit())?;
    let parts: Vec<&str> = half.split(mark).collect();
    let digits = |p: &&str| p.bytes().all(|b| b.is_ascii_digit());
    let numbers: Vec<u32> = parts
        .iter()
        .take_while(|p| digits(p))
        .map_while(|p| p.parse().ok())
        .collect();
    if numbers.len() != parts.len() {
        return None;
    }
    let short = |i: usize| parts[i].len() <= 2;
    match (mark, &numbers[..]) {
        ('/', &[m, d]) if short(0) && short(1) && month_day(m, d) => {
            Some(vec![format!("{m}月{d}日")])
        }
        ('/' | '-', &[y, m, d]) if parts[0].len() == 4 => {
            chrono::NaiveDate::from_ymd_opt(y as i32, m, d)?;
            let forms = [
                format!("{y}年{m}月{d}日"),
                format!("{y}/{m:02}/{d:02}"),
                format!("{y}-{m:02}-{d:02}"),
            ];
            Some(forms.into_iter().filter(|form| *form != half).collect())
        }
        (':', &[h, m]) if h <= 24 && short(0) && parts[1].len() == 2 && m < 60 => {
            let minutes = match m {
                0 => String::new(),
                m => format!("{m}分"),
            };
            let half_day = match h {
                0..12 => format!("午前{h}時{minutes}"),
                12..24 => format!("午後{}時{minutes}", h - 12),
                _ => String::new(),
            };
            let forms = [format!("{h}時{minutes}"), half_day];
            Some(forms.into_iter().filter(|form| !form.is_empty()).collect())
        }
        _ => None,
    }
}

/// Whether month `m` has a day `d` (in a leap year: 0229 is a date).
fn month_day(m: u32, d: u32) -> bool {
    chrono::NaiveDate::from_ymd_opt(2024, m, d).is_some()
}

/// The dates digits may be: 4 digits MMDD (1001: 10月1日 10/1 10/01), 3
/// digits M/DD or MM/D (123: 1月23日 and 12月3日; 101: 10月1日 first, a
/// day typed with a leading zero being unlikely in three digits), 8
/// digits YYYYMMDD (20261001: 2026/10/01 2026年10月1日 2026-10-01).
fn dates(d: &str) -> Vec<String> {
    let month_day_forms = |(a, b): (&str, &str)| -> Option<Vec<String>> {
        let (m, day) = (a.parse::<u32>().ok()?, b.parse::<u32>().ok()?);
        if !month_day(m, day) {
            return None;
        }
        let mut out = vec![format!("{m}月{day}日"), format!("{m}/{day}")];
        // as typed, its zeros kept (10/01, 09/30)
        let typed = format!("{a}/{b}");
        if !out.contains(&typed) {
            out.push(typed);
        }
        Some(out)
    };
    let mut out = Vec::new();
    match d.len() {
        3 => {
            let short_month = month_day_forms(d.split_at(1));
            let long_month = month_day_forms(d.split_at(2));
            let first_short = !d[1..].starts_with('0');
            let (first, second) = if first_short {
                (short_month, long_month)
            } else {
                (long_month, short_month)
            };
            out.extend(first.into_iter().flatten());
            out.extend(second.into_iter().flatten());
        }
        4 => out.extend(month_day_forms(d.split_at(2)).into_iter().flatten()),
        8 => {
            let (y, md) = d.split_at(4);
            let (m, day) = md.split_at(2);
            let parsed = (y.parse::<i32>(), m.parse::<u32>(), day.parse::<u32>());
            if let (Ok(y), Ok(m), Ok(day)) = parsed {
                if (1000..=2999).contains(&y)
                    && chrono::NaiveDate::from_ymd_opt(y, m, day).is_some()
                {
                    out.push(format!("{y}/{m:02}/{day:02}"));
                    out.push(format!("{y}年{m}月{day}日"));
                    out.push(format!("{y}-{m:02}-{day:02}"));
                }
            }
        }
        _ => {}
    }
    out
}

/// A number read in kana, up to the 兆s: じゅうに, にせんにじゅうご,
/// さんおくごせんまん.
pub fn kana_number(s: &str) -> Option<u64> {
    // a unit alone is a word far more often (線, 満, 奥, 町, 銃)
    if ["じゅう", "ひゃく", "せん", "まん", "おく", "ちょう"].contains(&s) {
        return None;
    }
    let v = kana_value(s)?;
    (v >= 10 || s.chars().count() >= 3).then_some(v)
}

pub fn kana_value(s: &str) -> Option<u64> {
    if s.is_empty() || s.chars().any(|c| !('ぁ'..='ゖ').contains(&c)) {
        return None;
    }
    let mut total = 0u64;
    let mut rest = s.to_string();
    let mut any = false;
    for (unit, name) in [
        (1_0000_0000_0000u64, "ちょう"),
        (1_0000_0000, "おく"),
        (1_0000, "まん"),
    ] {
        if let Some((head, tail)) = rest.split_once(name) {
            let k = if head.is_empty() {
                1
            } else {
                below_10000(head)?
            };
            total += k * unit;
            rest = tail.to_string();
            any = true;
        }
    }
    if rest.is_empty() {
        return any.then_some(total);
    }
    Some(total + below_10000(&rest)?)
}

fn below_10000(s: &str) -> Option<u64> {
    if s == "ぜろ" {
        return Some(0);
    }
    let digit = |s: &str| -> Option<u64> {
        Some(match s {
            "" => 0,
            "いち" | "いっ" => 1,
            "に" => 2,
            "さん" => 3,
            // よ as in よねん, よじ
            "よん" | "よ" | "し" => 4,
            "ご" => 5,
            "ろく" | "ろっ" => 6,
            "なな" | "しち" => 7,
            "はち" | "はっ" => 8,
            "きゅう" | "く" => 9,
            _ => return None,
        })
    };
    let s = s.replace("じゅっ", "じゅう").replace("じっ", "じゅう");
    let mut n = 0u64;
    let mut rest = s.as_str();
    for (prefixes, value) in [
        (
            &[
                "きゅうせん",
                "はっせん",
                "ななせん",
                "ろくせん",
                "ごせん",
                "よんせん",
                "さんぜん",
                "にせん",
                "いっせん",
                "せん",
            ][..],
            1000u64,
        ),
        (
            &[
                "きゅうひゃく",
                "はっぴゃく",
                "ななひゃく",
                "ろっぴゃく",
                "ごひゃく",
                "よんひゃく",
                "さんびゃく",
                "にひゃく",
                "ひゃく",
            ][..],
            100,
        ),
    ] {
        for p in prefixes {
            if let Some(r) = rest.strip_prefix(p) {
                let head = &p[..p.len()
                    - if value == 1000 {
                        "せん".len()
                    } else {
                        "ひゃく".len()
                    }];
                let k = match head {
                    "" => 1,
                    "さん" | "さんぜ" => 3,
                    "は" | "はっ" => 8,
                    "ろっ" | "ろ" => 6,
                    "いっ" => 1,
                    h => digit(h)?,
                };
                n += k * value;
                rest = r;
                break;
            }
        }
    }
    if let Some((a, b)) = rest.split_once("じゅう") {
        n += if a.is_empty() { 1 } else { digit(a)? } * 10 + digit(b)?;
    } else {
        n += digit(rest)?;
    }
    (n > 0).then_some(n)
}

/// A year: `2025ねん` (digits) -> its era years; `れいわ7ねん` /
/// `れいわななねん` / `れいわがんねん` -> the Western year.
fn year(reading: &str) -> Option<Vec<String>> {
    let body = reading.strip_suffix("ねん")?;
    if !body.is_empty() && body.chars().all(|c| c.is_ascii_digit()) {
        let y: i64 = body.parse().ok()?;
        let mut out = Vec::new();
        for (i, (name, _, start)) in ERAS.iter().enumerate() {
            if y >= *start {
                out.push(era_year(name, y - start + 1));
                // the year an era began is the last of the one before
                if y == *start {
                    if let Some((prev, _, prev_start)) = ERAS.get(i + 1) {
                        out.push(era_year(prev, y - prev_start + 1));
                    }
                }
                break;
            }
        }
        return (!out.is_empty()).then_some(out);
    }
    for (name, kana, start) in ERAS {
        let Some(n) = body.strip_prefix(kana) else {
            continue;
        };
        let k = if n == "がん" {
            1
        } else if !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()) {
            n.parse().ok()?
        } else {
            kana_number(n).or_else(|| below_10000(n))? as i64
        };
        if k < 1 || k > 99 {
            return None;
        }
        return Some(vec![format!("{}年", start + k - 1), era_year(name, k)]);
    }
    None
}

fn era_year(name: &str, k: i64) -> String {
    if k == 1 {
        format!("{name}元年")
    } else {
        format!("{name}{k}年")
    }
}

/// `U+3042` (typed as うﾌ+3042 too: `u` is う in romaji) -> the character.
fn unicode(reading: &str) -> Option<String> {
    let rest = ["U+", "u+", "う+", "U＋", "u＋", "う＋"]
        .iter()
        .find_map(|p| reading.strip_prefix(p))?;
    if !(4..=6).contains(&rest.len()) || !rest.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let c = char::from_u32(u32::from_str_radix(rest, 16).ok()?)?;
    (!c.is_control()).then(|| c.to_string())
}

/// A calculation with `=` before or after it: the result, then the
/// expression with it (`1+2=` -> 3, 1+2=3).
fn calculation(reading: &str) -> Option<Vec<String>> {
    let ascii: String = reading
        .chars()
        .map(|c| match c {
            '＋' => '+',
            '－' | 'ー' | '−' => '-',
            '＊' | '×' => '*',
            '／' | '÷' | '・' => '/',
            '＝' => '=',
            '（' => '(',
            '）' => ')',
            '＾' => '^',
            '．' => '.',
            c @ '０'..='９' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            c => c,
        })
        .collect();
    let expr = ascii
        .strip_suffix('=')
        .or_else(|| ascii.strip_prefix('='))?;
    let operates =
        |w: &[u8]| (w[0].is_ascii_digit() || b").".contains(&w[0])) && b"+-*/^".contains(&w[1]);
    if !expr.as_bytes().windows(2).any(operates)
        || !expr
            .chars()
            .all(|c| c.is_ascii_digit() || "+-*/^().".contains(c))
    {
        return None;
    }
    if expr.len() > MAX_EXPR {
        return None;
    }
    let mut p = Parser {
        s: expr.as_bytes(),
        i: 0,
        depth: 0,
    };
    let v = p.sum()?;
    if p.i != p.s.len() || !v.is_finite() {
        return None;
    }
    let result = format_number(v);
    Some(vec![result.clone(), format!("{expr}={result}")])
}

fn format_number(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let s = format!("{v:.10}");
        let s = s.trim_end_matches('0').trim_end_matches('.');
        // a value that rounds to nothing is 0, not -0
        if s == "-0" { "0" } else { s }.to_string()
    }
}

/// The longest expression calculated, and the deepest nesting (brackets,
/// minus signs, powers) in one: deeper, the parser's recursion could run
/// out of the host app's stack.
const MAX_EXPR: usize = 256;
const MAX_DEPTH: u32 = 32;

/// A recursive-descent calculator: + - * / ^ ( ), unary minus (which
/// binds looser than ^: -2^2 is -4).
struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    depth: u32,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    /// `f` one level deeper; `None` past `MAX_DEPTH`.
    fn deeper(&mut self, f: impl FnOnce(&mut Self) -> Option<f64>) -> Option<f64> {
        if self.depth >= MAX_DEPTH {
            return None;
        }
        self.depth += 1;
        let v = f(self);
        self.depth -= 1;
        v
    }

    fn sum(&mut self) -> Option<f64> {
        let mut v = self.product()?;
        while let Some(op @ (b'+' | b'-')) = self.peek() {
            self.i += 1;
            let r = self.product()?;
            v = if op == b'+' { v + r } else { v - r };
        }
        Some(v)
    }

    fn product(&mut self) -> Option<f64> {
        let mut v = self.unary()?;
        while let Some(op @ (b'*' | b'/')) = self.peek() {
            self.i += 1;
            let r = self.unary()?;
            if op == b'/' && r == 0.0 {
                return None;
            }
            v = if op == b'*' { v * r } else { v / r };
        }
        Some(v)
    }

    fn power(&mut self) -> Option<f64> {
        let base = self.atom()?;
        if self.peek() == Some(b'^') {
            self.i += 1;
            // 2^-1, and 2^3^2 as 2^(3^2)
            let e = self.deeper(Self::unary)?;
            return Some(base.powf(e));
        }
        Some(base)
    }

    fn unary(&mut self) -> Option<f64> {
        if self.peek() == Some(b'-') {
            self.i += 1;
            return Some(-self.deeper(Self::unary)?);
        }
        self.power()
    }

    fn atom(&mut self) -> Option<f64> {
        if self.peek() == Some(b'(') {
            self.i += 1;
            let v = self.deeper(Self::sum)?;
            if self.peek() != Some(b')') {
                return None;
            }
            self.i += 1;
            return Some(v);
        }
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit() || c == b'.') {
            self.i += 1;
        }
        std::str::from_utf8(&self.s[start..self.i])
            .ok()?
            .parse()
            .ok()
    }
}

/// How a number is read where a reading ends: as it is said alone (いち,
/// にじゅう), or in a form only a counter after it takes (いっ of いっかい, よ
/// of よじ, ひと of ひとつ), with the kana the counter's reading may start
/// with ("" for any).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Said {
    Alone,
    BeforeCounter(&'static str),
}

/// The kana a geminated number (いっ, はっ, じゅっ) goes before.
const VOICELESS: &str = "かきくけこさしすせそたちつてとぱぴぷぺぽ";
const GEMINATED: Said = Said::BeforeCounter(VOICELESS);
/// よ (よじ, よねん, よにん), and し and く (しがつ, くじ).
const YO: Said = Said::BeforeCounter("じねに");
const SHI_KU: Said = Said::BeforeCounter("がじ");
const NATIVE: Said = Said::BeforeCounter("");

/// The ways a digit 1-9 is read in a number, and before a counter.
fn ones(d: u64) -> &'static [(&'static str, Said)] {
    match d {
        1 => &[("いち", Said::Alone), ("いっ", GEMINATED)],
        2 => &[("に", Said::Alone)],
        3 => &[("さん", Said::Alone)],
        4 => &[
            ("よん", Said::Alone),
            ("よっ", GEMINATED),
            ("よ", YO),
            ("し", SHI_KU),
        ],
        5 => &[("ご", Said::Alone)],
        6 => &[("ろく", Said::Alone), ("ろっ", GEMINATED)],
        7 => &[("なな", Said::Alone), ("しち", Said::Alone)],
        8 => &[("はち", Said::Alone), ("はっ", GEMINATED)],
        9 => &[("きゅう", Said::Alone), ("く", SHI_KU)],
        _ => &[],
    }
}

fn tens(d: u64) -> &'static [(&'static str, Said)] {
    match d {
        1 => &[
            ("じゅう", Said::Alone),
            ("じゅっ", GEMINATED),
            ("じっ", GEMINATED),
        ],
        2 => &[
            ("にじゅう", Said::Alone),
            ("にじゅっ", GEMINATED),
            ("にじっ", GEMINATED),
        ],
        3 => &[
            ("さんじゅう", Said::Alone),
            ("さんじゅっ", GEMINATED),
            ("さんじっ", GEMINATED),
        ],
        4 => &[
            ("よんじゅう", Said::Alone),
            ("しじゅう", Said::Alone),
            ("よんじゅっ", GEMINATED),
            ("よんじっ", GEMINATED),
        ],
        5 => &[
            ("ごじゅう", Said::Alone),
            ("ごじゅっ", GEMINATED),
            ("ごじっ", GEMINATED),
        ],
        6 => &[
            ("ろくじゅう", Said::Alone),
            ("ろくじゅっ", GEMINATED),
            ("ろくじっ", GEMINATED),
        ],
        7 => &[
            ("ななじゅう", Said::Alone),
            ("しちじゅう", Said::Alone),
            ("ななじゅっ", GEMINATED),
            ("ななじっ", GEMINATED),
        ],
        8 => &[
            ("はちじゅう", Said::Alone),
            ("はちじゅっ", GEMINATED),
            ("はちじっ", GEMINATED),
        ],
        9 => &[
            ("きゅうじゅう", Said::Alone),
            ("きゅうじゅっ", GEMINATED),
            ("きゅうじっ", GEMINATED),
        ],
        _ => &[],
    }
}

fn hundreds(d: u64) -> &'static [(&'static str, Said)] {
    match d {
        1 => &[("ひゃく", Said::Alone), ("ひゃっ", GEMINATED)],
        2 => &[("にひゃく", Said::Alone)],
        3 => &[("さんびゃく", Said::Alone)],
        4 => &[("よんひゃく", Said::Alone)],
        5 => &[("ごひゃく", Said::Alone)],
        6 => &[("ろっぴゃく", Said::Alone)],
        7 => &[("ななひゃく", Said::Alone)],
        8 => &[("はっぴゃく", Said::Alone)],
        9 => &[("きゅうひゃく", Said::Alone)],
        _ => &[],
    }
}

fn thousands(d: u64) -> &'static [(&'static str, Said)] {
    match d {
        1 => &[("せん", Said::Alone), ("いっせん", Said::Alone)],
        2 => &[("にせん", Said::Alone)],
        3 => &[("さんぜん", Said::Alone)],
        4 => &[("よんせん", Said::Alone)],
        5 => &[("ごせん", Said::Alone)],
        6 => &[("ろくせん", Said::Alone)],
        7 => &[("ななせん", Said::Alone)],
        8 => &[("はっせん", Said::Alone)],
        9 => &[("きゅうせん", Said::Alone)],
        _ => &[],
    }
}

/// The native readings, only said before a counter (ひとつ, ふたり, みっか,
/// ついたち, はつか, はたち).
fn native(n: u64) -> &'static [(&'static str, Said)] {
    match n {
        1 => &[("ひと", NATIVE), ("つい", NATIVE)],
        2 => &[("ふた", NATIVE), ("ふつ", NATIVE)],
        3 => &[("み", NATIVE), ("みっ", GEMINATED)],
        5 => &[("いつ", NATIVE)],
        6 => &[("む", NATIVE), ("むい", NATIVE), ("むっ", GEMINATED)],
        7 => &[("なの", NATIVE)],
        8 => &[("や", NATIVE), ("よう", NATIVE), ("やっ", GEMINATED)],
        9 => &[("ここの", NATIVE)],
        10 => &[("とお", NATIVE), ("と", NATIVE)],
        20 => &[("はつ", NATIVE), ("はた", NATIVE)],
        _ => &[],
    }
}

/// A digit read alone, as in a phone number (ぜろいちにぜろ).
fn digit_alone(d: u32) -> &'static [&'static str] {
    match d {
        0 => &["ぜろ", "れい", "まる"],
        1 => &["いち"],
        2 => &["に", "にい"],
        3 => &["さん"],
        4 => &["よん"],
        5 => &["ご", "ごお"],
        6 => &["ろく"],
        7 => &["なな"],
        8 => &["はち"],
        9 => &["きゅう"],
        _ => &[],
    }
}

/// Where a reading of the number `digits` (ASCII digits) that starts at
/// `reading[at]` can end, and how it is said there: the number as a whole
/// (にせんご, さんびゃく, いっかい's いっ, ひとつ's ひと), or each digit
/// alone. Empty when no reading of it starts there.
pub(crate) fn reading_ends(digits: &str, reading: &[char], at: usize) -> Vec<(usize, Said)> {
    let starts = |j: usize, text: &str| {
        let mut k = j;
        for c in text.chars() {
            if reading.get(k) != Some(&c) {
                return None;
            }
            k += 1;
        }
        Some(k)
    };
    let mut out: Vec<(usize, Said)> = Vec::new();
    let leading_zero = digits.len() > 1 && digits.starts_with('0');
    if let (false, Ok(n)) = (leading_zero || digits.len() > 16, digits.parse::<u64>()) {
        if n == 0 {
            for t in digit_alone(0) {
                out.extend(starts(at, t).map(|k| (k, Said::Alone)));
            }
        }
        // the parts of the number, the 兆, 億 and 万 groups and then the
        // ones, each read in turn: only its last read before a counter
        let mut parts: Vec<Vec<(&'static str, Said)>> = Vec::new();
        for (unit, name) in [
            (1_0000_0000_0000u64, "ちょう"),
            (1_0000_0000, "おく"),
            (1_0000, "まん"),
            (1, ""),
        ] {
            let g = n / unit % 1_0000;
            if g == 0 {
                continue;
            }
            for (v, table) in [
                (
                    g / 1000,
                    thousands as fn(u64) -> &'static [(&'static str, Said)],
                ),
                (g / 100 % 10, hundreds),
                (g / 10 % 10, tens),
                (g % 10, ones),
            ] {
                if v > 0 {
                    parts.push(table(v).to_vec());
                }
            }
            if !name.is_empty() {
                parts.push(vec![(name, Said::Alone)]);
            }
        }
        let mut at_ends: Vec<(usize, Said)> = vec![(at, Said::Alone)];
        for (i, options) in parts.iter().enumerate() {
            let last = i + 1 == parts.len();
            // いっちょう, はっちょう: a geminated digit before 兆
            let before_cho = parts.get(i + 1).is_some_and(|p| p[0].0 == "ちょう");
            let mut next = Vec::new();
            for &(j, _) in &at_ends {
                for &(text, said) in options {
                    if said != Said::Alone && !last && !(before_cho && said == GEMINATED) {
                        continue;
                    }
                    if let Some(k) = starts(j, text) {
                        if !next.contains(&(k, said)) {
                            next.push((k, said));
                        }
                    }
                }
            }
            at_ends = next;
            if at_ends.is_empty() {
                break;
            }
        }
        if !parts.is_empty() {
            out.extend(at_ends);
        }
        for &(text, said) in native(n) {
            out.extend(starts(at, text).map(|k| (k, said)));
        }
    }
    if digits.len() > 1 {
        let mut at_ends = vec![at];
        for d in digits.chars().filter_map(|c| c.to_digit(10)) {
            let mut next = Vec::new();
            for &j in &at_ends {
                for t in digit_alone(d) {
                    if let Some(k) = starts(j, t) {
                        if !next.contains(&k) {
                            next.push(k);
                        }
                    }
                }
            }
            at_ends = next;
        }
        out.extend(at_ends.into_iter().map(|k| (k, Said::Alone)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn has(reading: &str, c: &str) -> bool {
        candidates(reading).iter().any(|x| x == c)
    }

    #[test]
    fn a_sign_alone_is_no_calculation() {
        for reading in ["=-1", "＝-1", "＝ー5", "-5=", "=-(3)"] {
            assert!(!is_calculation(reading), "{reading}");
        }
        assert_eq!(candidates("=-1+3")[0], "2");
        assert_eq!(candidates("(1+2)*3=")[0], "9");
    }

    #[test]
    fn digits_get_their_forms() {
        for c in [
            "1,234",
            "１２３４",
            "千二百三十四",
            "一二三四",
            "壱阡弐百参拾四",
            "12:34",
            "12時34分",
        ] {
            assert!(has("1234", c), "{c}: {:?}", candidates("1234"));
        }
        assert!(has("123", "1:23") && has("123", "1月23日") && has("123", "1/23"));
        assert!(has("12345", "1万2345") && has("12345", "一万二千三百四十五"));
        assert!(has("7", "⑦") && has("7", "Ⅶ") && has("7", "七"));
        assert!(has("100000000", "一億") && has("100000000", "1億"));
        // no date for 1399, no time for 1299 (99 minutes)
        assert!(!has("1399", "13月99日") && !has("1299", "12時99分"));
        // a leading zero keeps the digits
        assert!(has("0120", "〇一二〇") && !has("0120", "百二十"));
    }

    #[test]
    fn digits_list_their_dates_first() {
        assert_eq!(
            candidates("1001")[..7],
            [
                "10月1日",
                "10/1",
                "10/01",
                "10:01",
                "10時1分",
                "1,001",
                "１００１"
            ]
        );
        assert_eq!(candidates("0930")[..3], ["9月30日", "9/30", "09/30"]);
        // a day the month has (0229 in a leap year), none it lacks
        assert!(has("0229", "2月29日") && !has("0231", "2月31日") && !has("1301", "13月1日"));
        // three digits: M/DD or MM/D, a day typed 0x last
        assert_eq!(
            candidates("123")[..4],
            ["1月23日", "1/23", "12月3日", "12/3"]
        );
        assert_eq!(candidates("101")[..2], ["10月1日", "10/1"]);
        // eight: a year's date
        assert_eq!(
            candidates("20261001")[..3],
            ["2026/10/01", "2026年10月1日", "2026-10-01"]
        );
        assert!(!has("20261301", "2026/13/01"));
        // a number that is no date keeps its forms first, its times last
        assert_eq!(candidates("2025")[0], "2,025");
        assert_eq!(candidates("1200").last().unwrap(), "12時");
    }

    #[test]
    fn kana_numbers() {
        assert_eq!(kana_number("じゅうに"), Some(12));
        assert_eq!(kana_number("にせんにじゅうご"), Some(2025));
        assert_eq!(kana_number("さんびゃくろくじゅうご"), Some(365));
        assert_eq!(kana_number("はっせんまん"), Some(8000_0000));
        assert_eq!(kana_number("さんおくごせんまん"), Some(3_5000_0000));
        assert_eq!(kana_number("いっせん"), Some(1000));
        // single digit words and units alone are left alone
        assert_eq!(kana_number("に"), None);
        assert_eq!(kana_number("せん"), None);
        assert_eq!(kana_number("おく"), None);
        assert_eq!(kana_number("かさ"), None);
        assert!(has("じゅうに", "12") && has("じゅうに", "十二"));
        let list = |reading: &str, given: &[&str]| {
            let given = given.iter().map(|c| c.to_string()).collect();
            insert(reading, given, candidates(reading)).join(" ")
        };
        assert_eq!(
            list("せんきゅうひゃく", &["千九百", "先900", "せんきゅうひゃく"]),
            "千九百 1900 1,900 先900 せんきゅうひゃく"
        );
        assert_eq!(
            list("くじゅう", &["苦渋", "くじゅう", "九十"]),
            "苦渋 くじゅう 90 九十"
        );
    }

    #[test]
    fn a_decimal_is_read_digit_by_digit() {
        for (reading, number) in [
            ("いってんご", "1.5"),
            ("れいてんれいいち", "0.01"),
            ("さんてんいちよん", "3.14"),
            ("さんじゅうろくてんご", "36.5"),
        ] {
            assert_eq!(decimal(reading).as_deref(), Some(number), "{reading}");
        }
        for word in [
            "てんご",
            "ごてん",
            "いってんし",
            "ようてんに",
            "ちょうてんに",
            "まんてんご",
            "くてんご",
            "してんに",
            "さんてんひゃく",
        ] {
            assert_eq!(decimal(word), None, "{word}");
        }
    }

    #[test]
    fn years_and_eras() {
        assert_eq!(candidates("2025ねん"), ["令和7年"]);
        assert_eq!(candidates("2019ねん"), ["令和元年", "平成31年"]);
        assert_eq!(candidates("1989ねん"), ["平成元年", "昭和64年"]);
        assert_eq!(candidates("れいわ7ねん"), ["2025年", "令和7年"]);
        assert_eq!(candidates("へいせいがんねん"), ["1989年", "平成元年"]);
        assert_eq!(candidates("しょうわろくじゅうよねん")[0], "1989年");
    }

    #[test]
    fn a_date_or_a_time_with_its_marks_is_written_out() {
        for (typed, forms) in [
            ("12/25", &["12月25日"][..]),
            ("９／５", &["9月5日"]),
            ("9:30", &["9時30分", "午前9時30分"]),
            ("15:00", &["15時", "午後3時"]),
            ("2026/12/25", &["2026年12月25日", "2026-12-25"]),
            ("2026-1-5", &["2026年1月5日", "2026/01/05", "2026-01-05"]),
        ] {
            assert_eq!(candidates(typed), forms, "{typed}");
        }
        for typed in [
            "24/7",
            "3/",
            "/3",
            "2026/13/1",
            "9:3",
            "25:00",
            "1/2/3",
            "03-1234-5678",
        ] {
            assert!(candidates(typed).is_empty(), "{typed}");
        }
    }

    #[test]
    fn calculations_and_code_points() {
        assert_eq!(candidates("1＋2＝"), ["3", "1+2=3"]);
        assert_eq!(candidates("1.+2=")[0], "3");
        assert!(candidates("9:+5").is_empty());
        assert!(candidates("1/+2").is_empty());
        assert_eq!(candidates("(1+2)*3="), ["9", "(1+2)*3=9"]);
        assert_eq!(candidates("10／4＝")[0], "2.5");
        assert_eq!(candidates("2^10=")[0], "1024");
        assert_eq!(candidates("5ー3＝")[0], "2");
        assert!(candidates("1/0=").is_empty());
        // minus binds looser than ^; a power's exponent may be negative
        assert_eq!(candidates("-2^2=")[0], "-4");
        assert_eq!(candidates("2^-1=")[0], "0.5");
        assert_eq!(candidates("2^3^2=")[0], "512");
        assert_eq!(candidates("0-0.00000000001=")[0], "0");
        // nesting too deep for the stack is no calculation
        let deep = format!("{}1{}+1=", "(".repeat(100_000), ")".repeat(100_000));
        assert!(candidates(&deep).is_empty());
        let minus = format!("{}1+1=", "-".repeat(200));
        assert!(candidates(&minus).is_empty());
        assert_eq!(
            candidates(&format!("{}1{}+1=", "(".repeat(20), ")".repeat(20)))[0],
            "2"
        );
        assert_eq!(below_10000("ぜろ"), Some(0));
        assert_eq!(candidates("う＋3042"), ["あ"]);
        assert_eq!(candidates("U+1F600"), ["😀"]);
        let out = insert("1＋2＝", vec!["1＋2＝".to_string()], candidates("1＋2＝"));
        assert_eq!(out[0], "3");
    }
}
