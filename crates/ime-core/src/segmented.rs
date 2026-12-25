//! State of a conversion being edited segment by segment (Converting phase
//! after ← / → / Shift+← / Shift+→): the segments over the reading, the
//! candidates and choice of each, and the focused one.
//!
//! Built from the whole-sentence list: the chosen sentence is cut into
//! segments (by its words, `bunsetsu::cut`, when the engine analyzed it; else
//! `segments::segment`) and every candidate of the list with an
//! alignment is cut at the same reading ranges, so a segment starts out with
//! the alternatives the sentence beam already had. Converting a segment's
//! own reading (with the segments before it as left context) adds more;
//! a segment whose range was resized starts over from its hiragana and waits
//! for that conversion (`stale`).

use std::collections::HashMap;

use crate::segments;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Seg {
    /// Reading chars `[start, end)`.
    pub start: usize,
    pub end: usize,
    pub cands: Vec<String>,
    pub selected: usize,
    /// Its own reading has been converted (its candidates include that).
    pub queried: bool,
    /// Resized: `cands` is only the hiragana until its conversion arrives.
    pub stale: bool,
    /// Continuations of its conversion asked for so far (`continue_beam`).
    pub more: u32,
    /// Its last continuation brought nothing new: the list goes round.
    pub exhausted: bool,
    /// Stepped past its last candidate: select the first new one when the
    /// continuation arrives.
    pub advance: bool,
    /// The conversion of its letters read as romaji (an English segment's
    /// other reading, `composing_text::romaji_to_kana`) was asked for.
    pub kana_queried: bool,
    pub particle: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Segmented {
    pub reading: Vec<char>,
    pub segs: Vec<Seg>,
    pub focus: usize,
    /// The whole-sentence top shown before segment editing (what a changed
    /// commit is learned against).
    pub initial: String,
    particles: Vec<(usize, usize)>,
}

/// Whether `piece`, a slice for a segment read `seg_reading` of the
/// reading `reading`, has more letters or digits than the segment's reading
/// while the reading has some as typed: those are another segment's (the ID
/// of {農園ID for {のうえん of {のうえんID}). Letters the model wrote for kana
/// (候補Key for こうほきー) are another matter, where nothing was typed so.
fn takes_typed_letters(reading: &str, seg_reading: &str, piece: &str) -> bool {
    let typed = |s: &str| {
        s.chars()
            .filter(|&c| crate::postprocess::to_half(c).is_ascii_alphanumeric())
            .count()
    };
    typed(reading) > 0 && typed(piece) > typed(seg_reading)
}

const OWN_AMONG_THE_FIRST: usize = 4;

impl Segmented {
    /// Cut `list[selected]` into segments. `starts` gives the reading start
    /// of each char of a candidate (`segments::char_starts`); candidates
    /// without one contribute nothing to the segments' lists. `words`, the
    /// engine's analysis of `list[selected]`, cuts it by its words.
    pub fn build(
        reading: &str,
        list: &[String],
        selected: usize,
        starts: &HashMap<String, Vec<usize>>,
        words: Option<&[crate::engine_client::Word]>,
        lexicon: Option<&crate::lexicon::Lexicon>,
        apart: bool,
    ) -> Option<Self> {
        let chosen = list.get(selected)?;
        let reading_chars: Vec<char> = reading.chars().collect();
        let aligned = crate::alignment::align(
            reading,
            chosen,
            starts.get(chosen).map(Vec::as_slice),
            words,
            lexicon,
        )?;
        let (chosen_starts, cut) = (aligned.starts, aligned.segments);
        if cut.is_empty() {
            return None;
        }
        let particle_starts: Vec<usize> = words
            .filter(|_| apart && aligned.placed)
            .map(crate::bunsetsu::particles)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|c| chosen_starts.get(c).copied())
            .collect();
        let mut particles: Vec<(usize, usize)> = Vec::new();
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (start, end) in cut.iter().map(|s| s.reading) {
            match particle_starts.iter().find(|&&p| start < p && p < end) {
                Some(&p) => {
                    ranges.extend([(start, p), (p, end)]);
                    particles.push((p, end));
                }
                None => ranges.push((start, end)),
            }
        }
        let mut cands: Vec<Vec<String>> = segments::slice(chosen, &chosen_starts, &ranges)
            .into_iter()
            .map(|s| vec![s])
            .collect();
        // The whole reading's kana forms are not cut: each segment gets its
        // own hiragana / katakana (`kana_candidates::arrange`).
        let kana = [
            reading.to_string(),
            crate::kana_candidates::to_katakana(reading),
        ];
        for c in list {
            if c == chosen || kana.contains(c) {
                continue;
            }
            let Some(s) = starts.get(c) else {
                continue;
            };
            for (k, piece) in segments::slice(c, s, &ranges).into_iter().enumerate() {
                let seg_reading: String = reading_chars[ranges[k].0..ranges[k].1].iter().collect();
                // with the segment's letters as typed: a piece cut off the
                // ID of {のうえんID} (`}`) or with the next one's ({農園ID) is
                // none of it
                if !piece.is_empty()
                    && !cands[k].contains(&piece)
                    && segments::fits(&seg_reading, &cands[k][0], &piece)
                    && crate::mixed::keeps_latin(&seg_reading, &piece)
                    && !takes_typed_letters(reading, &seg_reading, &piece)
                {
                    cands[k].push(piece);
                }
            }
        }
        let segs = ranges
            .iter()
            .zip(cands)
            .map(|(&(start, end), cands)| Seg {
                start,
                end,
                cands,
                selected: 0,
                queried: false,
                stale: false,
                more: 0,
                exhausted: false,
                advance: false,
                kana_queried: false,
                particle: particles.contains(&(start, end)),
            })
            .collect();
        let mut made = Self {
            reading: reading_chars,
            segs,
            focus: 0,
            initial: list.first().cloned().unwrap_or_default(),
            particles,
        };
        for k in 0..made.segs.len() {
            made.two_particles_last(k);
        }
        Some(made)
    }

    fn two_particles_last(&mut self, k: usize) {
        if self.particle_after(k).is_none() || self.segs[k].selected != 0 {
            return;
        }
        let Some(last) = self.reading[..self.segs[k].end].last().copied() else {
            return;
        };
        let with_a_particle = |c: &String| {
            let mut from_the_end = c.chars().rev();
            from_the_end.next() == Some(last)
                && from_the_end
                    .next()
                    .is_some_and(|c| !('ぁ'..='ゖ').contains(&c))
        };
        let cands = &mut self.segs[k].cands;
        if !"とのをにはがもでへやな".contains(last) || cands.first().is_none_or(with_a_particle)
        {
            return;
        }
        let (late, usual): (Vec<String>, Vec<String>) = cands.drain(..).partition(with_a_particle);
        cands.extend(usual);
        cands.extend(late);
    }

    fn particle_after(&self, k: usize) -> Option<usize> {
        (!self.segs[k].particle && self.segs.get(k + 1)?.particle).then_some(k + 1)
    }

    pub fn asked_reading(&self, k: usize) -> String {
        let after = self.particle_after(k).map(|p| self.reading_of(p));
        self.reading_of(k) + &after.unwrap_or_default()
    }

    pub fn without_the_particle(&self, k: usize, list: Vec<String>) -> Vec<String> {
        let Some(p) = self.particle_after(k) else {
            return list;
        };
        let ends = [self.text_of(p), self.reading_of(p)];
        list.into_iter()
            .filter_map(|c| {
                ends.iter()
                    .find_map(|e| c.strip_suffix(e.as_str()))
                    .filter(|c| !c.is_empty())
                    .map(str::to_string)
            })
            .collect()
    }

    pub fn last_word(&self) -> usize {
        (0..self.segs.len())
            .rev()
            .find(|&k| !self.segs[k].particle)
            .unwrap_or(0)
    }

    pub fn reading_of(&self, k: usize) -> String {
        let s = &self.segs[k];
        self.reading[s.start..s.end].iter().collect()
    }

    pub fn full_reading(&self) -> String {
        self.reading.iter().collect()
    }

    /// The text shown for segment `k`: its choice, or its reading.
    pub fn text_of(&self, k: usize) -> String {
        let s = &self.segs[k];
        s.cands
            .get(s.selected)
            .cloned()
            .unwrap_or_else(|| self.reading_of(k))
    }

    pub fn texts(&self) -> Vec<String> {
        (0..self.segs.len()).map(|k| self.text_of(k)).collect()
    }

    pub fn text(&self) -> String {
        self.texts().concat()
    }

    /// The converted text before segment `k`.
    pub fn text_before(&self, k: usize) -> String {
        (0..k).map(|i| self.text_of(i)).collect()
    }

    /// UTF-16 offset of the focused segment in the shown text.
    pub fn focus_utf16_offset(&self) -> usize {
        self.text_before(self.focus).encode_utf16().count()
    }

    pub fn move_focus(&mut self, delta: i32) {
        for _ in 0..delta.unsigned_abs() {
            let next = if delta > 0 {
                (self.focus + 1..self.segs.len()).find(|&k| !self.segs[k].particle)
            } else {
                (0..self.focus).rev().find(|&k| !self.segs[k].particle)
            };
            let Some(next) = next else {
                break;
            };
            self.focus = next;
        }
    }

    fn reset(&mut self, k: usize) {
        let hira = self.reading_of(k);
        let s = &mut self.segs[k];
        s.cands = vec![hira];
        s.selected = 0;
        s.queried = false;
        s.stale = true;
        s.more = 0;
        s.exhausted = false;
        s.advance = false;
        s.kana_queried = false;
        s.particle = false;
    }

    fn keep_as_particle(&mut self, k: usize) {
        self.reset(k);
        let s = &mut self.segs[k];
        s.stale = false;
        s.queried = true;
        s.particle = true;
    }

    /// Grow (`delta` > 0) or shrink the focused segment by one reading char,
    /// taking from or giving to the next one. Returns whether anything
    /// changed; the segments whose range changed become stale.
    pub fn resize(&mut self, delta: i32) -> bool {
        let k = self.focus;
        if delta > 0 {
            if k + 1 >= self.segs.len() {
                return false;
            }
            self.segs[k].end += 1;
            self.segs[k + 1].start += 1;
            if self.segs[k + 1].start >= self.segs[k + 1].end {
                self.segs.remove(k + 1);
            } else if self.segs[k + 1].particle {
                self.keep_as_particle(k + 1);
            } else {
                self.reset(k + 1);
            }
        } else {
            if self.segs[k].end - self.segs[k].start <= 1 {
                return false;
            }
            let was = self.segs[k].end;
            self.segs[k].end -= 1;
            let end = self.segs[k].end;
            let left_a_particle = self.particles.iter().any(|&(a, b)| a <= end && was <= b);
            let joins = self
                .segs
                .get(k + 1)
                .is_some_and(|s| s.particle && self.particles.iter().any(|p| p.1 == s.end));
            if left_a_particle {
                if joins {
                    self.segs[k + 1].start = end;
                } else {
                    let mut particle = self.segs[k].clone();
                    (particle.start, particle.end) = (end, was);
                    self.segs.insert(k + 1, particle);
                }
                self.keep_as_particle(k + 1);
            } else if k + 1 < self.segs.len() {
                self.segs[k + 1].start = end;
                self.reset(k + 1);
            } else {
                self.segs.push(Seg {
                    start: end,
                    end: self.reading.len(),
                    cands: Vec::new(),
                    selected: 0,
                    queried: false,
                    stale: false,
                    more: 0,
                    exhausted: false,
                    advance: false,
                    kana_queried: false,
                    particle: false,
                });
                self.reset(k + 1);
            }
        }
        self.reset(k);
        true
    }

    /// The segment to convert next: the focused one if stale, else the
    /// first stale one.
    pub fn next_stale(&self) -> Option<usize> {
        if self.segs[self.focus].stale {
            return Some(self.focus);
        }
        self.segs.iter().position(|s| s.stale)
    }

    /// Take a conversion of segment `k`'s reading. A stale segment takes the
    /// list as is; otherwise its new candidates go after the ones it had,
    /// keeping the current choice.
    pub fn take(&mut self, k: usize, list: Vec<String>) {
        let s = &mut self.segs[k];
        if s.stale {
            if !list.is_empty() {
                s.cands = list;
            }
            s.selected = 0;
            s.stale = false;
        } else {
            let untouched = s.selected == 0 && !s.queried;
            let first = s.cands.first().cloned();
            let own = list.into_iter().filter(|c| Some(c) != first.as_ref());
            let mut placed = 0;
            for (i, c) in own.enumerate() {
                let had = s.cands.iter().position(|x| *x == c);
                let at = i + 2 + placed;
                if untouched && i < OWN_AMONG_THE_FIRST && had.is_none_or(|p| p > at) {
                    if let Some(p) = had {
                        s.cands.remove(p);
                    }
                    s.cands.insert(at.min(s.cands.len()), c);
                    placed += 1;
                } else if had.is_none() {
                    s.cands.push(c);
                }
            }
        }
        s.queried = true;
        self.two_particles_last(k);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| s.to_string()).collect()
    }

    fn kisha() -> Segmented {
        let reading = "きしゃのきしゃ";
        let list = v(&["記者の記者", "汽車の記者", "記者の汽車"]);
        let mut starts = HashMap::new();
        for c in &list {
            starts.insert(c.clone(), vec![0, 2, 3, 4, 6]);
        }
        Segmented::build(reading, &list, 0, &starts, None, None, true).unwrap()
    }

    #[test]
    fn build_cuts_every_aligned_candidate_at_the_same_ranges() {
        let s = kisha();
        assert_eq!(s.segs.len(), 2);
        assert_eq!((s.segs[0].start, s.segs[0].end), (0, 4));
        assert_eq!(s.segs[0].cands, v(&["記者の", "汽車の"]));
        assert_eq!(s.segs[1].cands, v(&["記者", "汽車"]));
        assert_eq!(s.text(), "記者の記者");
        assert_eq!(s.initial, "記者の記者");
    }

    #[test]
    fn what_the_segments_own_conversion_puts_first_is_not_left_to_the_end() {
        let had = ["あさって", "朝って", "アサッテ", "漁って"];
        let own = ["あさって", "明後日", "アサッテ", "朝って"];
        let merged = ["あさって", "朝って", "明後日", "アサッテ", "漁って"];
        let given = |cands: &[&str], selected: usize| {
            let mut s = kisha();
            s.segs[0].cands = v(cands);
            s.segs[0].selected = selected;
            s.take(0, v(&own));
            s
        };
        let mut s = given(&had, 0);
        assert_eq!(s.segs[0].cands, v(&merged));
        s.take(0, v(&["あさって", "麻って"]));
        assert_eq!(s.segs[0].cands.last().unwrap(), "麻って");
        let at_the_end = ["あさって", "朝って", "アサッテ", "漁って", "明後日"];
        assert_eq!(given(&at_the_end, 0).segs[0].cands, v(&merged));
        let moved = given(&had, 2);
        assert_eq!(moved.segs[0].cands[..4], v(&had));
        assert_eq!(moved.segs[0].cands[4], "明後日");
    }

    fn word(surface: &str, start: usize, reading: &str, pos: &str) -> crate::engine_client::Word {
        crate::engine_client::Word {
            surface: surface.into(),
            start,
            end: start + surface.chars().count(),
            reading: Some(reading.into()),
            pos: pos.into(),
            pos2: "*".into(),
            ..Default::default()
        }
    }

    fn mae(apart: bool) -> Segmented {
        let words = [
            word("前", 0, "まえ", "名詞"),
            word("から", 1, "から", "助詞"),
            word("単語", 3, "たんご", "名詞"),
            word("に", 5, "に", "助詞"),
        ];
        let list = v(&["前から単語に", "前空単語に", "真江から端午に"]);
        let starts = HashMap::from([
            (list[0].clone(), vec![0, 2, 3, 4, 6, 7]),
            (list[1].clone(), vec![0, 2, 4, 6, 7]),
            (list[2].clone(), vec![0, 1, 2, 3, 4, 6, 7]),
        ]);
        Segmented::build(
            "まえからたんごに",
            &list,
            0,
            &starts,
            Some(&words),
            None,
            apart,
        )
        .unwrap()
    }

    #[test]
    fn a_particle_is_a_segment_the_arrows_pass_over() {
        assert_eq!(mae(false).texts(), v(&["前から", "単語に"]));
        let mut s = mae(true);
        assert_eq!(s.texts(), v(&["前", "から", "単語", "に"]));
        assert_eq!(s.segs[0].cands, v(&["前", "真江"]));
        assert_eq!(s.segs[1].cands, v(&["から"]));
        s.move_focus(1);
        assert_eq!((s.focus, s.last_word()), (2, 2));
        s.move_focus(1);
        assert_eq!(s.focus, 2);
        s.move_focus(-1);
        assert_eq!(s.focus, 0);
        s.move_focus(-1);
        assert_eq!(s.focus, 0);
    }

    #[test]
    fn a_noun_before_a_particle_lists_those_with_another_particle_last() {
        let words = [
            word("着物", 0, "きもの", "名詞"),
            word("を", 2, "を", "助詞"),
            word("見る", 3, "みる", "動詞"),
        ];
        let list = v(&["着物を見る", "肝のを見る", "き物を見る"]);
        let starts = HashMap::from([
            (list[0].clone(), vec![0, 1, 3, 4, 5]),
            (list[1].clone(), vec![0, 2, 3, 4, 5]),
            (list[2].clone(), vec![0, 1, 3, 4, 5]),
        ]);
        let cut = |words: &[crate::engine_client::Word]| {
            Segmented::build("きものをみる", &list, 0, &starts, Some(words), None, true).unwrap()
        };
        let mut s = cut(&words);
        assert_eq!(s.segs[0].cands, v(&["着物", "き物", "肝の"]));
        s.take(0, v(&["着物", "胆の", "きもの", "生物"]));
        assert_eq!(s.segs[0].cands[..4], v(&["着物", "き物", "きもの", "生物"]));
        assert_eq!(s.segs[0].cands.len(), 6);
        let mut chosen = cut(&words);
        chosen.segs[0].selected = 2;
        chosen.take(0, v(&["着物", "きもの"]));
        assert_eq!(chosen.text_of(0), "肝の");
        assert_eq!(chosen.segs[0].cands[3], "きもの");
    }

    #[test]
    fn a_noun_is_asked_for_with_its_particle_and_listed_without() {
        let s = mae(true);
        assert_eq!(s.asked_reading(0), "まえから");
        assert_eq!(s.asked_reading(2), "たんごに");
        let list = v(&["前から", "前カラ", "から", "眞江から"]);
        assert_eq!(s.without_the_particle(0, list), v(&["前", "眞江"]));
        let s = mae(false);
        assert_eq!(s.asked_reading(0), "まえから");
        assert_eq!(s.without_the_particle(0, v(&["前から"])), v(&["前から"]));
    }

    #[test]
    fn a_noun_grows_over_its_particle_and_shrinks_back() {
        let mut s = mae(true);
        let before = s.texts();
        assert!(s.resize(1));
        assert_eq!(s.texts(), v(&["まえか", "ら", "単語", "に"]));
        assert!(s.segs[1].particle && !s.segs[1].stale);
        assert_eq!(s.asked_reading(0), "まえから");
        assert!(s.resize(1));
        assert_eq!(s.texts(), v(&["まえから", "単語", "に"]));
        assert_eq!(s.asked_reading(0), "まえから");
        for _ in 0..2 {
            assert!(s.resize(-1));
        }
        assert_eq!(s.texts(), v(&["まえ", "から", "単語", "に"]));
        assert_eq!(before[1..], s.texts()[1..]);
        assert_eq!(s.next_stale(), Some(0));
        assert!(s.resize(-1));
        assert_eq!(s.texts(), v(&["ま", "えから", "単語", "に"]));
        assert!(!s.segs[1].particle && s.segs[1].stale);
        s.focus = 2;
        assert!(s.resize(-1));
        assert_eq!(s.texts(), v(&["ま", "えから", "たん", "ごに"]));
    }

    #[test]
    fn focus_and_offsets() {
        let mut s = kisha();
        s.move_focus(1);
        assert_eq!(s.focus, 1);
        assert_eq!(s.focus_utf16_offset(), 3);
        assert_eq!(s.text_before(1), "記者の");
        s.move_focus(5);
        assert_eq!(s.focus, 1);
        s.move_focus(-5);
        assert_eq!(s.focus, 0);
    }

    #[test]
    fn resizing_moves_a_reading_char_and_makes_both_stale() {
        let mut s = kisha();
        assert!(s.resize(-1));
        assert_eq!(s.reading_of(0), "きしゃ");
        assert_eq!(s.reading_of(1), "のきしゃ");
        assert_eq!(s.text(), "きしゃのきしゃ");
        assert_eq!(s.next_stale(), Some(0));
        s.take(0, v(&["記者", "汽車"]));
        assert_eq!(s.next_stale(), Some(1));
        s.take(1, v(&["の記者"]));
        assert_eq!(s.text(), "記者の記者");
        assert_eq!(s.next_stale(), None);
        // growing into the last char of the next segment removes it
        s.focus = 0;
        for _ in 0..4 {
            s.resize(1);
        }
        assert_eq!(s.segs.len(), 1);
        assert!(!s.resize(1));
    }

    #[test]
    fn shrinking_the_last_segment_adds_one() {
        let mut s = kisha();
        s.focus = 1;
        assert!(s.resize(-1));
        assert_eq!(s.segs.len(), 3);
        assert_eq!(s.reading_of(2), "ゃ");
    }

    #[test]
    fn a_new_conversion_extends_a_live_segment() {
        let mut s = kisha();
        s.segs[0].selected = 1;
        s.take(0, v(&["記者の", "帰社の"]));
        assert_eq!(s.segs[0].cands, v(&["記者の", "汽車の", "帰社の"]));
        assert_eq!(s.segs[0].selected, 1);
        assert!(s.segs[0].queried);
    }
}
