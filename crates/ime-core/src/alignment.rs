use crate::engine_client::Word;
use crate::lexicon::Lexicon;
use crate::reading_align::is_kanji;
use crate::segments::{self, Segment};

#[derive(Debug, Clone, PartialEq)]
pub struct Aligned {
    pub starts: Vec<usize>,
    pub segments: Vec<Segment>,
    pub placed: bool,
}

impl Aligned {
    pub fn unit_starts_at(&self, i: usize) -> bool {
        i == 0 || self.starts.get(i).is_some_and(|&s| s > self.starts[i - 1])
    }
}

pub fn align(
    reading: &str,
    text: &str,
    given: Option<&[usize]>,
    words: Option<&[Word]>,
    lexicon: Option<&Lexicon>,
) -> Option<Aligned> {
    let n = reading.chars().count();
    let base = match given.filter(|s| fits(s, text, n)) {
        Some(s) => s.to_vec(),
        None => segments::char_starts(reading, text, None)?,
    };
    if !fits(&base, text, n) {
        return None;
    }
    let cut = words.and_then(|w| crate::bunsetsu::cut(text, reading, w, &base).map(|c| (w, c)));
    let (mut starts, segments, placed, hard) = match cut {
        Some((words, (fixed, segs, placed))) => {
            let mut hard = vec![false; fixed.len()];
            for w in words {
                if let Some(h) = hard.get_mut(w.start) {
                    *h = true;
                }
            }
            (fixed, segs, placed, hard)
        }
        None => {
            let segs = segments::segment(text, &base, n);
            let mut hard = vec![false; base.len()];
            for s in &segs {
                if let Some(h) = hard.get_mut(s.text.0) {
                    *h = true;
                }
            }
            (base, segs, false, hard)
        }
    };
    let segments = segments::split_at_symbols(text, &starts, segments);
    let mut hard = hard;
    for s in &segments {
        if let Some(h) = hard.get_mut(s.text.0) {
            *h = true;
        }
    }
    if let Some(lex) = lexicon {
        split_runs(lex, reading, text, &mut starts, &hard);
    }
    Some(Aligned {
        starts,
        segments,
        placed,
    })
}

pub fn fits(starts: &[usize], text: &str, n: usize) -> bool {
    starts.len() == text.chars().count()
        && starts.windows(2).all(|w| w[0] <= w[1])
        && starts.last().is_none_or(|&s| s <= n)
}

fn split_runs(lex: &Lexicon, reading: &str, text: &str, starts: &mut [usize], hard: &[bool]) {
    let r: Vec<char> = reading.chars().collect();
    let t: Vec<char> = text.chars().collect();
    if !fits(starts, text, r.len()) || hard.len() != t.len() {
        return;
    }
    let mut i = 0;
    while i < t.len() {
        let mut j = i + 1;
        while j < t.len()
            && !hard[j]
            && (starts[j] == starts[i] || is_kanji(t[j - 1]) && is_kanji(t[j]))
        {
            j += 1;
        }
        let end = if j < t.len() { starts[j] } else { r.len() };
        if j - i > 1 && starts[i] < end {
            let run: String = t[i..j].iter().collect();
            let read: String = r[starts[i]..end].iter().collect();
            match lex
                .split_reading(&run, &read)
                .or_else(|| lex.split_words(&run, &read))
                .filter(|s| s.len() == j - i)
            {
                Some(split) => {
                    for (k, s) in split.into_iter().enumerate() {
                        starts[i + k] = starts[i] + s;
                    }
                }
                None => {
                    let s = starts[i];
                    starts[i..j].iter_mut().for_each(|x| *x = s);
                }
            }
        }
        i = j;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noun(surface: &str, start: usize, reading: &str) -> Word {
        Word {
            surface: surface.into(),
            start,
            end: start + surface.chars().count(),
            reading: Some(reading.into()),
            pos: "名詞".into(),
            pos2: "普通名詞".into(),
            ..Default::default()
        }
    }

    fn lexicon() -> Lexicon {
        Lexicon::from_table(
            "会\tかい\t10.0\tnoun\n社\tしゃ\t10.0\tnoun\n学\tがく\t10.0\tnoun\n\
             校\tこう\t10.0\tnoun\n明日\tあした\t8.0\tnoun\n",
        )
    }

    #[test]
    fn the_words_place_their_chars_and_the_lexicon_splits_inside_them() {
        let lex = lexicon();
        let words = [noun("会社", 0, "かいしゃ")];
        let a = align("かいしゃ", "会社", Some(&[0, 3]), Some(&words), Some(&lex)).unwrap();
        assert_eq!(a.starts, [0, 2]);
        assert!(a.placed);
        let words = [noun("明日", 0, "あした"), noun("学校", 2, "がっこう")];
        let a = align(
            "あしたがっこう",
            "明日学校",
            Some(&[0, 2, 3, 5]),
            Some(&words),
            Some(&lex),
        )
        .unwrap();
        assert_eq!(a.starts, [0, 0, 3, 5]);
        assert!(!a.unit_starts_at(1));
        assert!(a.unit_starts_at(3));
    }

    #[test]
    fn without_words_the_lexicon_splits_the_runs_and_nothing_is_placed() {
        let lex = lexicon();
        let a = align(
            "あしたがっこう",
            "明日学校",
            Some(&[0, 2, 3, 5]),
            None,
            Some(&lex),
        )
        .unwrap();
        assert_eq!(a.starts, [0, 0, 3, 5]);
        assert!(!a.placed);
        let a = align("かいしゃ", "会社", Some(&[0, 3]), None, None).unwrap();
        assert_eq!(a.starts, [0, 3]);
    }

    #[test]
    fn starts_that_do_not_fit_the_text_are_not_taken() {
        assert!(fits(&[0, 2, 2], "東京に", 4));
        assert!(!fits(&[0, 2], "東京に", 4));
        assert!(!fits(&[0, 3, 2], "東京に", 4));
        assert!(!fits(&[0, 2, 5], "東京に", 4));
        let a = align("とうきょうに", "東京に", Some(&[0, 2]), None, None).unwrap();
        assert_eq!(a.starts.len(), 3);
    }
}
