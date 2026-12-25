use super::state::consumed;
use super::{EngineBridge, KeyOutcome, Phase};

const TOGETHER_MS: u32 = 16;
const TOGETHER_IF_ONE_IS_EXTRA_MS: u32 = 32;
const KEYS_TO_TELL: usize = 4;
const NEAR: f64 = 1.3;
const ROWS: [(&str, f64); 4] = [
    ("1234567890-", -0.5),
    ("qwertyuiop", 0.0),
    ("asdfghjkl", 0.25),
    ("zxcvbnm,./", 0.75),
];

#[derive(Debug, Default)]
pub(super) struct Presses {
    came: Option<u32>,
    last: Option<Press>,
    pair: Option<Pair>,
}

#[derive(Debug, Clone, Copy)]
struct Press {
    key: char,
    at: u32,
    gap: u32,
    len: usize,
}

#[derive(Debug, Clone, Copy)]
struct Pair {
    first: usize,
    len: usize,
    keys: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Extra {
    First,
    Second,
    Either,
    Neither,
}

fn place(key: char) -> Option<(f64, f64)> {
    ROWS.iter()
        .enumerate()
        .find_map(|(row, (keys, shift))| keys.find(key).map(|x| (row as f64, x as f64 + shift)))
}

fn are_near(a: char, b: char) -> bool {
    let (Some(a), Some(b)) = (place(a), place(b)) else {
        return false;
    };
    let apart = (a.0 - b.0).hypot(a.1 - b.1);
    apart > 0.0 && apart < NEAR
}

fn is_of_a_word(c: char) -> bool {
    c.is_ascii_lowercase() || c == '-'
}

fn extra(before: Option<char>, first: char, second: char) -> Extra {
    let in_a_word = before.is_some_and(|c| is_of_a_word(c) || matches!(c, 'ぁ'..='ゖ' | 'ー'));
    let mark = |c: char| matches!(c, ',' | '.' | '/');
    let consonant = |c: char| c.is_ascii_lowercase() && !"aiueon".contains(c);
    match (first, second) {
        (a, b) if a.is_ascii_digit() && is_of_a_word(b) && in_a_word => Extra::First,
        (a, b) if is_of_a_word(a) && b.is_ascii_digit() && in_a_word => Extra::Second,
        (a, b) if mark(a) && mark(b) => Extra::Second,
        (a, b) if consonant(a) && mark(b) => Extra::First,
        (a, b) if is_of_a_word(a) && is_of_a_word(b) => Extra::Either,
        _ => Extra::Neither,
    }
}

impl Extra {
    fn of_a_pair(self, gap: u32, gap_before: u32) -> Self {
        let most = match self {
            Extra::First | Extra::Second => TOGETHER_IF_ONE_IS_EXTRA_MS,
            Extra::Either | Extra::Neither => TOGETHER_MS,
        };
        if gap <= most && gap_before > most {
            self
        } else {
            Extra::Neither
        }
    }
}

impl EngineBridge {
    pub fn key_came_at(&mut self, ms: u32) {
        self.presses.came = Some(ms);
    }

    pub fn handle_char(&mut self, c: char) -> KeyOutcome {
        self.press(c, |bridge| bridge.take_char(c))
    }

    pub fn handle_punctuation(&mut self, kana: &str) -> KeyOutcome {
        let key = match kana {
            "、" | "，" => ',',
            "。" | "．" => '.',
            "・" | "／" => '/',
            _ => kana.chars().next().unwrap_or(' '),
        };
        self.press(key, |bridge| bridge.take_punctuation(kana))
    }

    fn press(&mut self, c: char, take: impl FnOnce(&mut Self) -> KeyOutcome) -> KeyOutcome {
        let Some(at) = self.presses.came.take() else {
            self.presses = Presses::default();
            return take(self);
        };
        let typing = self.cfg.typo_correction
            && matches!(self.phase, Phase::Composing { .. })
            && self.composing.takes_romaji_at_the_end();
        let len = self.composing.raw_len();
        let last = self.presses.last.take();
        let gap = last.map_or(u32::MAX, |p| at.wrapping_sub(p.at));
        let apart = gap > TOGETHER_MS;
        self.presses.pair = self
            .presses
            .pair
            .filter(|pair| typing && apart && pair.len == len);
        let with = last.filter(|p| typing && p.len == len && are_near(p.key, c));
        let extra = with.map_or(Extra::Neither, |p| {
            extra(self.composing.raw_before_last(), p.key, c).of_a_pair(gap, p.gap)
        });
        let key = Press {
            key: c,
            at,
            gap,
            len,
        };
        match extra {
            Extra::Second => {
                crate::diagnostics::log("two keys together: the second left out");
                self.presses.last = Some(key);
                return consumed(vec![]);
            }
            Extra::First => {
                crate::diagnostics::log("two keys together: the first left out");
                self.composing.remove_raw(len - 1);
            }
            Extra::Either | Extra::Neither => {}
        }
        let out = take(self);
        let len = self.composing.raw_len();
        if extra == Extra::Either {
            self.presses.pair = len.checked_sub(2).map(|first| Pair {
                first,
                len,
                keys: 0,
            });
        }
        self.presses.last = Some(Press { len, ..key });
        out
    }

    pub(super) fn drop_the_extra_key(&mut self) {
        let grown = self.composing.raw_len();
        let pair = self.presses.pair.take();
        let Some(pair) = pair.filter(|pair| grown == pair.len + 1) else {
            return;
        };
        if let Some(at) = self.composing.extra_of_a_pair(pair.first) {
            crate::diagnostics::log(format!(
                "two keys together: {} left out after {} more",
                if at == pair.first {
                    "the first"
                } else {
                    "the second"
                },
                pair.keys + 1
            ));
            self.composing.remove_raw(at);
        } else if pair.keys + 1 < KEYS_TO_TELL {
            self.presses.pair = Some(Pair {
                len: grown,
                keys: pair.keys + 1,
                ..pair
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_beside_each_other_are_near() {
        for (a, b) in [
            ('0', '-'),
            ('p', '-'),
            (',', '.'),
            ('g', 'h'),
            ('o', '9'),
            ('m', ','),
            ('k', 'i'),
        ] {
            assert!(are_near(a, b) && are_near(b, a), "{a}{b}");
        }
        for (a, b) in [('a', 'a'), ('t', 'e'), ('u', 'o'), ('0', '8'), ('q', '-')] {
            assert!(!are_near(a, b), "{a}{b}");
        }
    }

    #[test]
    fn a_digit_or_a_second_mark_is_the_extra_one() {
        assert_eq!(extra(Some('u'), '0', '-'), Extra::First);
        assert_eq!(extra(Some('u'), '-', '0'), Extra::Second);
        assert_eq!(extra(Some('5'), '0', '-'), Extra::Neither);
        assert_eq!(extra(None, '0', '-'), Extra::Neither);
        assert_eq!(extra(Some('a'), ',', '.'), Extra::Second);
        assert_eq!(extra(Some('i'), 'm', ','), Extra::First);
        assert_eq!(extra(Some('i'), ',', 'm'), Extra::Neither);
        assert_eq!(extra(Some('o'), 'g', 'h'), Extra::Either);
    }

    #[test]
    fn a_key_that_can_only_be_a_slip_may_come_a_little_later() {
        for surely in [Extra::First, Extra::Second] {
            assert_eq!(surely.of_a_pair(32, 90), surely);
            assert_eq!(surely.of_a_pair(40, 90), Extra::Neither);
            assert_eq!(surely.of_a_pair(20, 20), Extra::Neither);
        }
        assert_eq!(Extra::Either.of_a_pair(16, 20), Extra::Either);
        assert_eq!(Extra::Either.of_a_pair(32, 90), Extra::Neither);
    }
}
