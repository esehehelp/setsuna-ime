//! Scores: an output is right when, NFKC-normalized, without whitespace and
//! in lower case, it equals one of the row's accepted forms; its CER is the
//! edit distance to the nearest accepted form over that form's length. The
//! style of the full-width punctuation (，． or 、。, a setting of the input
//! method) does not count.

use std::collections::BTreeMap;

use unicode_normalization::UnicodeNormalization;

use crate::set::Row;

pub trait Scored {
    fn id(&self) -> &str;
    fn category(&self) -> &str;
    fn answers(&self) -> Vec<&str>;
    fn norm(text: &str) -> String;
}

impl Scored for Row {
    fn id(&self) -> &str {
        &self.id
    }

    fn category(&self) -> &str {
        &self.category
    }

    fn answers(&self) -> Vec<&str> {
        self.answers.iter().map(String::as_str).collect()
    }

    fn norm(text: &str) -> String {
        norm(text)
    }
}

pub fn exact<T: Scored>(row: &T, output: &str) -> bool {
    row.answers().contains(&output)
}

pub fn norm(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '，' => '、',
            '．' => '。',
            _ => c,
        })
        .collect::<String>()
        .nfkc()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect()
}

fn distance(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(ca != cb))
                .min(prev[j + 1] + 1)
                .min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Whether `output` is right for `row`, and its CER.
pub fn judge<T: Scored>(row: &T, output: &str) -> (bool, f64) {
    let o: Vec<char> = T::norm(output).chars().collect();
    let mut best = f64::INFINITY;
    for a in row.answers() {
        let a: Vec<char> = T::norm(a).chars().collect();
        let d = distance(&o, &a) as f64 / a.len().max(1) as f64;
        best = best.min(d);
    }
    (best == 0.0, best)
}

pub fn percentile(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let k = ((v.len() - 1) as f64 * p).round() as usize;
    v[k]
}

#[derive(Default)]
pub struct Tally {
    pub n: usize,
    pub exact: usize,
    pub right: usize,
    pub cer: f64,
}

/// Per category and over all: rows, right, summed CER; `outputs` by row id.
pub fn tally<T: Scored>(rows: &[T], outputs: &BTreeMap<String, String>) -> BTreeMap<String, Tally> {
    let mut t: BTreeMap<String, Tally> = BTreeMap::new();
    for row in rows {
        let Some(out) = outputs.get(row.id()) else {
            continue;
        };
        let (ok, cer) = judge(row, out);
        let keys: &[&str] = if row.category() == "all" {
            &["all"]
        } else {
            &[row.category(), "all"]
        };
        for &key in keys {
            let e = t.entry(key.to_string()).or_default();
            e.n += 1;
            e.exact += usize::from(exact(row, out));
            e.right += usize::from(ok);
            e.cer += cer;
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(id: &str, category: &str, answers: &[&str]) -> Row {
        Row {
            id: id.to_string(),
            category: category.to_string(),
            context: String::new(),
            reading: String::new(),
            answers: answers.iter().map(|s| s.to_string()).collect(),
        }
    }

    #[test]
    fn norm_folds_width_case_whitespace_and_the_full_width_punctuation_style() {
        assert_eq!(norm("ＡＢＣ　Ｄｅｆ"), "abcdef");
        assert_eq!(norm("ｶﾀｶﾅ"), "カタカナ");
        assert_eq!(norm("はい，そうです．"), "はい、そうです。");
        assert_eq!(norm("はい、そうです。"), "はい、そうです。");
        assert_eq!(norm(" a\tb\nc "), "abc");
        assert_eq!(norm("①"), "1");
        assert_eq!(norm(""), "");
    }

    #[test]
    fn exact_wants_an_accepted_form_as_written() {
        let r = row("short-001", "short", &["確認します", "確認致します"]);
        assert!(exact(&r, "確認します"));
        assert!(exact(&r, "確認致します"));
        assert!(!exact(&r, "確認 します"));
        assert!(!exact(&r, "かくにんします"));
    }

    #[test]
    fn judge_is_right_on_any_accepted_form_after_normalizing() {
        let r = row("tech-001", "tech", &["GitHub", "Ｇｉｔｈｕｂ"]);
        assert_eq!(judge(&r, "github"), (true, 0.0));
        assert_eq!(judge(&r, " Ｇｉｔ Ｈｕｂ "), (true, 0.0));
        let p = row("day-001", "day", &["はい、そうです。"]);
        assert_eq!(judge(&p, "はい，そうです．"), (true, 0.0));
    }

    #[test]
    fn judge_gives_the_cer_to_the_nearest_accepted_form() {
        let r = row("work-001", "work", &["確認します", "承知"]);
        let (ok, cer) = judge(&r, "確認しました");
        assert!(!ok);
        assert!((cer - 2.0 / 5.0).abs() < 1e-12, "{cer}");
        let (ok, cer) = judge(&r, "承認");
        assert!(!ok);
        assert!((cer - 0.5).abs() < 1e-12, "{cer}");
        let (ok, cer) = judge(&r, "");
        assert!(!ok);
        assert!((cer - 1.0).abs() < 1e-12, "{cer}");
    }

    #[test]
    fn judge_counts_insertions_deletions_and_substitutions_but_no_transpositions() {
        let r = row("x-1", "x", &["abcd"]);
        assert_eq!(judge(&r, "abcde").1, 0.25);
        assert_eq!(judge(&r, "abd").1, 0.25);
        assert_eq!(judge(&r, "abxd").1, 0.25);
        assert_eq!(judge(&r, "badc").1, 0.75);
        assert_eq!(judge(&r, "wxyzabcd").1, 1.0);
    }

    #[test]
    fn judge_of_an_empty_answer_divides_by_one() {
        let r = row("x-1", "x", &[""]);
        assert_eq!(judge(&r, ""), (true, 0.0));
        assert_eq!(judge(&r, "ab"), (false, 2.0));
    }

    #[test]
    fn percentile_sorts_and_rounds_the_rank_between_the_ends() {
        let mut v = vec![5.0, 1.0, 4.0, 2.0, 3.0];
        assert_eq!(percentile(&mut v, 0.5), 3.0);
        assert_eq!(v, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(percentile(&mut v, 0.0), 1.0);
        assert_eq!(percentile(&mut v, 1.0), 5.0);
        assert_eq!(percentile(&mut v, 0.9), 5.0);
        assert_eq!(percentile(&mut v, 0.85), 4.0);
        let mut one = vec![7.5];
        assert_eq!(percentile(&mut one, 0.99), 7.5);
        assert!(percentile(&mut [], 0.5).is_nan());
    }

    #[test]
    fn tally_counts_per_category_and_over_all_skipping_rows_without_output() {
        let rows = vec![
            row("short-001", "short", &["確認します"]),
            row("short-002", "short", &["お疲れ様です", "お疲れさまです"]),
            row("tech-001", "tech", &["GitHub"]),
            row("tech-002", "tech", &["Rust"]),
        ];
        let outputs: BTreeMap<String, String> = [
            ("short-001", "確認します"),
            ("short-002", "お疲れ様デス"),
            ("tech-001", "github"),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        let t = tally(&rows, &outputs);
        assert_eq!(
            t.keys().map(String::as_str).collect::<Vec<_>>(),
            ["all", "short", "tech"]
        );
        let short = &t["short"];
        assert_eq!((short.n, short.exact, short.right), (2, 1, 1));
        assert!((short.cer - 2.0 / 6.0).abs() < 1e-12, "{}", short.cer);
        let tech = &t["tech"];
        assert_eq!((tech.n, tech.exact, tech.right), (1, 0, 1));
        assert_eq!(tech.cer, 0.0);
        let all = &t["all"];
        assert_eq!((all.n, all.exact, all.right), (3, 1, 2));
        assert!((all.cer - short.cer - tech.cer).abs() < 1e-12);
    }

    #[test]
    fn a_row_of_a_category_named_all_counts_once() {
        let rows = vec![row("all-1", "all", &["あ"]), row("x-1", "x", &["い"])];
        let outputs: BTreeMap<String, String> = [("all-1", "あ"), ("x-1", "う")]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let t = tally(&rows, &outputs);
        assert_eq!((t["all"].n, t["all"].right), (2, 1));
        assert_eq!((t["x"].n, t["x"].right), (1, 0));
    }

    #[test]
    fn tally_of_no_outputs_is_empty() {
        let rows = vec![row("short-001", "short", &["確認します"])];
        assert!(tally(&rows, &BTreeMap::new()).is_empty());
    }
}
