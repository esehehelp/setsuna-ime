use std::collections::{HashMap, HashSet};

use crate::candidate::{Candidate, CandidateSource};

const ABSENT: f32 = 1.0;

fn extension<'a>(text: &'a str, said: &str) -> Option<&'a str> {
    text.strip_prefix(said).filter(|rest| !rest.is_empty())
}

pub(crate) fn can_extend(candidates: &[Candidate], said: &str) -> bool {
    candidates
        .iter()
        .any(|c| extension(&c.text, said).is_some())
}

pub fn rest_of(c: Candidate, said: &str, shift: u32) -> Option<Candidate> {
    let rest = extension(&c.text, said)?;
    let skip = said.chars().count();
    let reading_pos = if c.reading_pos.len() == c.text.chars().count() {
        c.reading_pos[skip..]
            .iter()
            .map(|&p| p.checked_sub(shift))
            .collect::<Option<Vec<u32>>>()
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    Some(Candidate {
        text: rest.to_string(),
        reading_pos,
        ..c
    })
}

fn scored(cs: &[Candidate]) -> bool {
    cs.iter().all(|c| {
        matches!(
            c.source,
            CandidateSource::Beam | CandidateSource::OtherReading
        ) && c.score.is_finite()
    })
}

fn firsts(cs: &[Candidate]) -> (HashMap<String, f32>, f32) {
    let mut m = HashMap::new();
    for c in cs {
        m.entry(c.text.clone()).or_insert(c.score);
    }
    let floor = m.values().copied().fold(f32::INFINITY, f32::min) - ABSENT;
    (m, floor)
}

pub fn combine(own: Vec<Candidate>, joint: Vec<Candidate>, limit: usize) -> Vec<Candidate> {
    if own.is_empty() || joint.is_empty() || !scored(&own) || !scored(&joint) {
        return own;
    }
    let (a, fa) = firsts(&own);
    let (b, fb) = firsts(&joint);
    let mut seen = HashSet::new();
    let mut all: Vec<(f32, Candidate)> = Vec::new();
    for c in own.into_iter().chain(joint) {
        if !seen.insert(c.text.clone()) {
            continue;
        }
        let s = a.get(&c.text).copied().unwrap_or(fa) + b.get(&c.text).copied().unwrap_or(fb);
        all.push((s, c));
    }
    all.sort_by(|x, y| y.0.total_cmp(&x.0));
    all.into_iter()
        .take(limit)
        .map(|(s, c)| Candidate {
            score: s / 2.0,
            ..c
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn beam(text: &str, score: f32, pos: &[u32]) -> Candidate {
        Candidate {
            text: text.to_string(),
            score,
            source: CandidateSource::Beam,
            reading_pos: pos.to_vec(),
        }
    }

    #[test]
    fn only_skip_a_joint_pool_when_no_candidate_can_extend_the_prefix() {
        let mut pool = vec![beam("おちゃ。熱い", -0.1, &[]), beam("お茶。", -1.0, &[])];
        assert!(!can_extend(&pool, "お茶。"));
        pool.push(beam("お茶。熱い", -5.0, &[0, 1, 2, 2, 2]));
        assert!(can_extend(&pool, "お茶。"));
        assert!(rest_of(pool.pop().unwrap(), "お茶。", 4).is_some());
    }

    #[test]
    fn the_rest_after_what_was_said_keeps_its_reading_positions_on_the_reading_typed() {
        let c = beam("お茶。熱いね", -1.0, &[0, 1, 3, 4, 5, 6]);
        let r = rest_of(c, "お茶。", 4).unwrap();
        assert_eq!(r.text, "熱いね");
        assert_eq!(r.reading_pos, vec![0, 1, 2]);
        assert_eq!(r.score, -1.0);
        let c = beam("お茶。熱いね", -1.0, &[0, 1, 3, 3, 5, 6]);
        assert!(rest_of(c, "お茶。", 4).unwrap().reading_pos.is_empty());
        assert!(rest_of(beam("お茶。熱いね", -1.0, &[]), "お茶。", 4)
            .unwrap()
            .reading_pos
            .is_empty());
        assert!(rest_of(beam("おちゃ。熱いね", -1.0, &[]), "お茶。", 4).is_none());
        assert!(rest_of(beam("お茶。", -1.0, &[]), "お茶。", 4).is_none());
    }

    #[test]
    fn both_conversions_score_a_candidate_and_one_neither_holds_scores_below_their_last() {
        let own = vec![
            beam("暑いね", -0.1, &[0, 2, 3]),
            beam("熱いね", -3.0, &[0, 2, 3]),
            beam("厚いね", -5.0, &[0, 2, 3]),
        ];
        let joint = vec![
            beam("熱いね", -0.2, &[]),
            beam("篤いね", -3.0, &[]),
            beam("暑いね", -4.0, &[]),
            beam("圧いね", -6.0, &[]),
        ];
        let out = combine(own, joint, 10);
        let texts: Vec<&str> = out.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts, ["熱いね", "暑いね", "篤いね", "厚いね", "圧いね"]);
        assert_eq!(out[0].reading_pos, vec![0, 2, 3]);
        assert_eq!(out[0].score, -1.6);
        assert_eq!(out[2].score, (-6.0 - 3.0) / 2.0);
        assert_eq!(combine(out.clone(), Vec::new(), 10).len(), 5);
        assert_eq!(combine(out, vec![beam("熱いね", 0.0, &[])], 2).len(), 2);
    }

    #[test]
    fn a_greedy_or_fallback_answer_is_left_as_it_is() {
        let greedy = vec![Candidate {
            source: CandidateSource::Greedy,
            ..beam("暑いね", 0.0, &[])
        }];
        let joint = vec![beam("熱いね", -0.2, &[])];
        assert_eq!(combine(greedy.clone(), joint.clone(), 10)[0].text, "暑いね");
        assert_eq!(combine(joint.clone(), greedy, 10)[0].text, "熱いね");
    }
}
