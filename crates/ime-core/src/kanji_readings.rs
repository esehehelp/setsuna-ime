use std::collections::HashMap;
use std::sync::OnceLock;

const TABLE: &str = include_str!("../data/kanji_readings.tsv");

fn table() -> &'static HashMap<&'static str, Vec<(&'static str, f32)>> {
    static READINGS: OnceLock<HashMap<&str, Vec<(&str, f32)>>> = OnceLock::new();
    READINGS.get_or_init(|| {
        let mut map: HashMap<&str, Vec<(&str, f32)>> = HashMap::new();
        for line in TABLE.lines() {
            let mut fields = line.split('\t');
            if let (Some(reading), Some(kanji), Some(Ok(cost))) =
                (fields.next(), fields.next(), fields.next().map(str::parse))
            {
                map.entry(reading).or_default().push((kanji, cost));
            }
        }
        map
    })
}

pub fn of(kanji: char) -> &'static [(&'static str, f32)] {
    static KANJI: OnceLock<HashMap<char, Vec<(&str, f32)>>> = OnceLock::new();
    let map = KANJI.get_or_init(|| {
        let mut map: HashMap<char, Vec<(&str, f32)>> = HashMap::new();
        for (&reading, kanji) in table() {
            for (kanji, cost) in kanji {
                for c in kanji.chars() {
                    map.entry(c).or_default().push((reading, *cost));
                }
            }
        }
        map
    });
    map.get(&kanji).map_or(&[], Vec::as_slice)
}

pub fn add(reading: &str, words: &mut Vec<(String, f32)>) {
    for &(kanji, cost) in table().get(reading).into_iter().flatten() {
        if !words.iter().any(|(w, _)| w == kanji) {
            let at = words.partition_point(|(_, c)| *c <= cost);
            words.insert(at, (kanji.to_string(), cost));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_line_is_a_kanji_with_a_short_reading_and_a_cost() {
        let mut seen = std::collections::HashSet::new();
        for line in TABLE.lines() {
            let fields: Vec<&str> = line.split('\t').collect();
            let [reading, kanji, cost] = fields[..] else {
                panic!("{line}");
            };
            let mut chars = kanji.chars();
            assert!(chars.next().is_some_and(crate::reading_align::is_kanji));
            assert!(chars.next().is_none(), "{line}");
            assert!(reading.chars().all(|c| ('ぁ'..='ん').contains(&c)));
            assert!(cost.parse::<f32>().is_ok_and(|c| c > 0.0), "{line}");
            assert!(seen.insert((reading, kanji)), "{line}");
        }
    }

    #[test]
    fn a_kanji_only_compounds_use_joins_the_others_by_its_cost() {
        let word = |w: &str, c: f32| (w.to_string(), c);
        let mut words = vec![word("層", 9.7), word("送", 12.0), word("叟", 22.0)];
        add("そう", &mut words);
        let at = |k: &str| words.iter().position(|(w, _)| w == k);
        assert_eq!(at("層"), Some(0));
        assert_eq!(at("送"), Some(1));
        assert_eq!(words.iter().filter(|(w, _)| w == "送").count(), 1);
        assert!(at("争").is_some() && at("争") < at("叟"));
        assert!(words.windows(2).all(|w| w[0].1 <= w[1].1));
        let before = words.len();
        add("そうじ", &mut words);
        assert_eq!(words.len(), before);
    }
}
