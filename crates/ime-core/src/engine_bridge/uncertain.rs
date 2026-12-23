use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::engine_client::Word;
use crate::reading_align::is_kanji;
use crate::segmented::Segmented;

use super::state::Phase;
use super::{Action, EngineBridge};

pub(super) const UNCERTAIN_MARGIN: f32 = 3.0;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SegmentCheck {
    pub start: usize,
    pub end: usize,
    pub text: String,
    pub gap: Option<f32>,
    pub rival: Option<String>,
    pub corrected: bool,
    pub misread: bool,
}

impl SegmentCheck {
    pub fn uncertain(&self) -> bool {
        self.gap.is_some_and(|g| g <= UNCERTAIN_MARGIN) || self.corrected || self.misread
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Checked {
    pub(super) reading: String,
    pub(super) text: String,
    pub(super) segments: Vec<SegmentCheck>,
}

impl Checked {
    pub(super) fn ranges(&self) -> Vec<(usize, usize)> {
        self.segments
            .iter()
            .filter(|s| s.uncertain())
            .map(|s| (s.start, s.end))
            .collect()
    }

    pub(super) fn marks(&self) -> Vec<(usize, usize)> {
        let mut at = 0;
        let mut out: Vec<(usize, usize)> = Vec::new();
        for s in &self.segments {
            let n = s.text.chars().count();
            if s.uncertain() && n > 0 {
                match out.last_mut() {
                    Some(last) if last.1 == at => last.1 = at + n,
                    _ => out.push((at, at + n)),
                }
            }
            at += n;
        }
        out
    }
}

fn spelling_variant(a: &str, b: &str) -> bool {
    let ka: Vec<char> = a.chars().filter(|&c| is_kanji(c)).collect();
    let kb: Vec<char> = b.chars().filter(|&c| is_kanji(c)).collect();
    ka.iter().all(|c| kb.contains(c)) || kb.iter().all(|c| ka.contains(c))
}

fn changed_range(a: &[char], b: &[char]) -> Option<(usize, usize)> {
    if a == b {
        return None;
    }
    let p = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let max_s = a.len().min(b.len()) - p;
    let s = a
        .iter()
        .rev()
        .zip(b.iter().rev())
        .take(max_s)
        .take_while(|(x, y)| x == y)
        .count();
    let (start, end) = (p, a.len() - s);
    if start < end {
        Some((start, end))
    } else {
        Some((start.saturating_sub(1), (end + 1).min(a.len()).max(start)))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Shown<'a> {
    pub(super) reading: &'a str,
    pub(super) list: &'a [String],
    pub(super) selected: usize,
    pub(super) starts: &'a HashMap<String, Vec<usize>>,
    pub(super) scores: &'a HashMap<String, f32>,
    pub(super) corrected: Option<&'a str>,
    pub(super) words: Option<&'a [Word]>,
    pub(super) lexicon: Option<&'a crate::lexicon::Lexicon>,
}

pub(super) fn check(shown: Shown<'_>) -> Option<Checked> {
    let Shown {
        reading,
        list,
        selected,
        starts,
        scores,
        corrected,
        words,
        lexicon,
    } = shown;
    let text = list.get(selected)?.clone();
    let seg = Segmented::build(reading, list, selected, starts, words, lexicon, false)?;
    let ranges: Vec<(usize, usize)> = seg.segs.iter().map(|s| (s.start, s.end)).collect();
    let shown: Vec<String> = seg
        .segs
        .iter()
        .map(|s| s.cands.first().cloned().unwrap_or_default())
        .collect();
    let reading_chars: Vec<char> = reading.chars().collect();
    let seg_reading =
        |k: usize| -> String { reading_chars[ranges[k].0..ranges[k].1].iter().collect() };
    let kana = [
        reading.to_string(),
        crate::kana_candidates::to_katakana(reading),
    ];
    let top = scores
        .get(&text)
        .copied()
        .or_else(|| scores.values().copied().reduce(f32::max));
    let mut checks: Vec<SegmentCheck> = ranges
        .iter()
        .zip(&shown)
        .map(|(&(start, end), text)| SegmentCheck {
            start,
            end,
            text: text.clone(),
            ..SegmentCheck::default()
        })
        .collect();
    if let Some(top) = top {
        for c in list {
            if *c == text || kana.contains(c) {
                continue;
            }
            let (Some(&score), Some(s)) = (scores.get(c), starts.get(c)) else {
                continue;
            };
            let gap = (top - score).max(0.0);
            for (k, piece) in crate::segments::slice(c, s, &ranges)
                .into_iter()
                .enumerate()
            {
                if piece.is_empty()
                    || piece == shown[k]
                    || spelling_variant(&shown[k], &piece)
                    || !crate::segments::fits(&seg_reading(k), &shown[k], &piece)
                {
                    continue;
                }
                if checks[k].gap.is_none_or(|g| gap < g) {
                    checks[k].gap = Some(gap);
                    checks[k].rival = Some(piece);
                }
            }
        }
    }
    if let Some((a, b)) = corrected.and_then(|c| {
        let c: Vec<char> = c.chars().collect();
        changed_range(&reading_chars, &c)
    }) {
        for ch in checks.iter_mut() {
            if ch.start < b && a < ch.end {
                ch.corrected = true;
            }
        }
    }
    if let Some(words) = words {
        let mut text_at = Vec::with_capacity(checks.len());
        let mut at = 0;
        for ch in &checks {
            let n = ch.text.chars().count();
            text_at.push((at, at + n));
            at += n;
        }
        let numeral = |w: &Word| {
            w.surface
                .chars()
                .any(|c| c.is_numeric() || "〇一二三四五六七八九十百千万億兆".contains(c))
        };
        for w in crate::bunsetsu::misread(words, reading)
            .into_iter()
            .filter_map(|i| words.get(i))
            .filter(|w| !numeral(w))
        {
            for (k, &(a, b)) in text_at.iter().enumerate() {
                if a < w.end && w.start < b {
                    checks[k].misread = true;
                }
            }
        }
    }
    Some(Checked {
        reading: reading.to_string(),
        text,
        segments: checks,
    })
}

impl EngineBridge {
    pub(super) fn check_shown(&self) -> Option<Checked> {
        if !self.shows_whole_conversion() || self.comp.cached_shortcut.is_some() {
            return None;
        }
        let Phase::Composing { candidates } = &self.phase else {
            return None;
        };
        let reading = &self.comp.list_reading;
        let text = &self.comp.cached_prefix_kanji;
        if *reading != self.composing.live_reading() {
            return None;
        }
        let selected = candidates.iter().position(|c| c == text)?;
        let words = self.analysis(text, reading);
        check(Shown {
            reading,
            list: candidates,
            selected,
            starts: &self.comp.list_starts,
            scores: &self.comp.list_scores,
            corrected: self.comp.corrected_reading.as_deref(),
            words: words.as_deref(),
            lexicon: self.lexicon.as_ref().and_then(|l| l.get()),
        })
    }

    pub(super) fn checked_now(&mut self) -> Option<&Checked> {
        let fresh = self.comp.uncertain.as_ref().is_some_and(|c| {
            c.reading == self.comp.list_reading && c.text == self.comp.cached_prefix_kanji
        });
        if !fresh {
            self.comp.uncertain = self.check_shown();
        }
        self.comp.uncertain_due = None;
        self.comp.uncertain.as_ref()
    }

    pub fn uncertainty(&mut self) -> Option<Vec<SegmentCheck>> {
        self.finish_list_now(false);
        self.checked_now().map(|c| c.segments.clone())
    }

    pub(super) fn uncertain_marks(&mut self) -> Vec<Action> {
        if !self.cfg.mark_uncertain {
            return Vec::new();
        }
        let due = self.comp.uncertain_due.is_some_and(|d| Instant::now() >= d);
        if !due {
            return Vec::new();
        }
        let Some(checked) = self.checked_now() else {
            return Vec::new();
        };
        let ranges = checked.marks();
        if ranges.is_empty() {
            return Vec::new();
        }
        vec![Action::MarkUncertain {
            text: self.live_preedit(),
            ranges,
        }]
    }

    pub(super) fn uncertain_for(&self) -> Option<Duration> {
        if !self.cfg.mark_uncertain || !matches!(self.phase, Phase::Composing { .. }) {
            return None;
        }
        self.comp
            .uncertain_due
            .map(|d| d.saturating_duration_since(Instant::now()))
    }

    pub(super) fn segment_marks(&self) -> Vec<Action> {
        if !self.cfg.mark_uncertain {
            return Vec::new();
        }
        let (Some(s), Some(checked)) = (self.segmented(), self.comp.uncertain.as_ref()) else {
            return Vec::new();
        };
        if checked.reading != s.full_reading() {
            return Vec::new();
        }
        let ranges = checked.ranges();
        let mut texts = s.texts();
        if let Some(last) = texts.last_mut() {
            *last = self.with_pending(std::mem::take(last));
        }
        let mut at = 0;
        let mut marks: Vec<(usize, usize)> = Vec::new();
        for (k, seg) in s.segs.iter().enumerate() {
            let n = texts[k].chars().count();
            let overlaps = ranges.iter().any(|&(a, b)| seg.start < b && a < seg.end);
            if overlaps && !seg.particle && k != s.focus && seg.selected == 0 && n > 0 {
                marks.push((at, at + n));
            }
            at += n;
        }
        if marks.is_empty() {
            return Vec::new();
        }
        vec![Action::MarkUncertain {
            text: texts.concat(),
            ranges: marks,
        }]
    }

    pub(super) fn uncertain_segments(&self) -> Vec<usize> {
        let (Some(s), Some(checked)) = (self.segmented(), self.comp.uncertain.as_ref()) else {
            return Vec::new();
        };
        if checked.reading != s.full_reading() {
            return Vec::new();
        }
        let ranges = checked.ranges();
        s.segs
            .iter()
            .enumerate()
            .filter(|(_, seg)| !seg.particle)
            .filter(|(_, seg)| ranges.iter().any(|&(a, b)| seg.start < b && a < seg.end))
            .map(|(k, _)| k)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn starts_of(list: &[(&str, &[usize])]) -> HashMap<String, Vec<usize>> {
        list.iter()
            .map(|(t, s)| (t.to_string(), s.to_vec()))
            .collect()
    }

    #[test]
    fn a_rival_close_to_the_shown_conversion_marks_its_segment() {
        let reading = "きしゃがくる";
        let list: Vec<String> = ["汽車が来る", "記者が来る", "貴社が来る"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let starts = starts_of(&[
            ("汽車が来る", &[0, 2, 3, 4, 5]),
            ("記者が来る", &[0, 2, 3, 4, 5]),
            ("貴社が来る", &[0, 2, 3, 4, 5]),
        ]);
        let scores: HashMap<String, f32> = [
            ("汽車が来る".to_string(), -1.0),
            ("記者が来る".to_string(), -1.5),
            ("貴社が来る".to_string(), -9.0),
        ]
        .into_iter()
        .collect();
        let c = check(Shown {
            reading,
            list: &list,
            selected: 0,
            starts: &starts,
            scores: &scores,
            corrected: None,
            words: None,
            lexicon: None,
        })
        .unwrap();
        let flagged: Vec<&str> = c
            .segments
            .iter()
            .filter(|s| s.uncertain())
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(flagged, vec!["汽車が"]);
        assert_eq!(c.segments[0].rival.as_deref(), Some("記者が"));
        assert_eq!(c.marks(), vec![(0, 3)]);
    }

    #[test]
    fn a_far_rival_leaves_the_conversion_unmarked() {
        let reading = "きしゃがくる";
        let list: Vec<String> = ["汽車が来る", "貴社が来る"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let starts = starts_of(&[
            ("汽車が来る", &[0, 2, 3, 4, 5]),
            ("貴社が来る", &[0, 2, 3, 4, 5]),
        ]);
        let scores: HashMap<String, f32> = [
            ("汽車が来る".to_string(), -1.0),
            ("貴社が来る".to_string(), -9.0),
        ]
        .into_iter()
        .collect();
        let c = check(Shown {
            reading,
            list: &list,
            selected: 0,
            starts: &starts,
            scores: &scores,
            corrected: None,
            words: None,
            lexicon: None,
        })
        .unwrap();
        assert!(c.marks().is_empty());
    }

    #[test]
    fn what_the_corrector_changed_is_uncertain() {
        assert_eq!(
            changed_range(&['あ', 'い', 'う'], &['あ', 'か', 'う']),
            Some((1, 2))
        );
        assert_eq!(changed_range(&['あ', 'い'], &['あ', 'い']), None);
        assert_eq!(
            changed_range(&['あ', 'い', 'う'], &['あ', 'い', 'い', 'う']),
            Some((1, 3))
        );
    }
}
