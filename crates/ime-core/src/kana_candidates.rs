//! Kana entries of the candidate list.
//!
//! The engine's candidates are model hypotheses, so an all-hiragana one can
//! differ from what was typed (`もし` for `もじ`). As an IME the list should
//! offer the typed reading itself as hiragana and as katakana, and no other
//! pure-hiragana spelling. `arrange` drops all-hiragana candidates that are
//! not the reading, and kana-only ones with katakana that do not spell it
//! (`spells_as_kana`: デタ or テルタ for でるた, ウルス for ういるす; a
//! katakana spelling of its own, コンピュータ for こんぴゅーたー, stays), and
//! puts the reading and its katakana right after the
//! model's top two (3rd / 4th): below that the model's candidates are mostly
//! near-misses, and at the end of a 20-candidate list the kana forms sat on
//! the third page of the window. A kana form the model ranked in its top two
//! (は for a particle, パソコン) stays there. Order is otherwise kept and
//! duplicates dropped.
//!
//! One other spelling can be kept where the list has it (`kept`): the
//! engine's reading corrector's reading (`ありがとう` for `ありがと`, whose
//! candidates the engine merged in), or the text a segment was cut to.

use std::collections::HashSet;

pub fn arrange(reading: &str, kept: Option<&str>, candidates: Vec<String>) -> Vec<String> {
    if reading.is_empty() {
        return candidates;
    }
    let kana = [reading.to_string(), to_katakana(reading)];
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::with_capacity(candidates.len() + 2);
    let reading_chars: Vec<char> = reading.chars().collect();
    let on_top = if reading_chars.len() < LONG_READING {
        KEEP_ON_TOP
    } else {
        KEEP_ON_TOP_OF_LONG
    };
    for c in candidates {
        let keep = kept == Some(c.as_str());
        if c.is_empty()
            || (!keep && is_hiragana(&c) && c != reading)
            || (!keep && is_kana_only(&c) && !spells_as_kana(&c, &reading_chars))
        {
            continue;
        }
        // A kana form below the model's top two moves up with the others.
        if out.len() >= on_top && kana.contains(&c) {
            continue;
        }
        if seen.insert(c.clone()) {
            out.push(c);
        }
    }
    let at = out.len().min(on_top);
    let missing: Vec<String> = kana
        .into_iter()
        .filter(|k| seen.insert(k.clone()))
        .collect();
    out.splice(at..at, missing);
    out
}

/// Model candidates kept above the reading and its katakana.
const KEEP_ON_TOP: usize = 2;

const LONG_READING: usize = 6;

const KEEP_ON_TOP_OF_LONG: usize = 7;

pub const SHORT_READING: usize = 3;

const WORDS_ABOVE_KATAKANA: usize = 6;

fn katakana_after_words(
    mut list: Vec<String>,
    katakana: &str,
    listed: impl Fn(&str) -> bool,
) -> Vec<String> {
    let Some(from) = list.iter().position(|c| c == katakana).filter(|&i| i > 1) else {
        return list;
    };
    let form = list.remove(from);
    let a_word = |c: &String| listed(c) || !c.chars().any(|c| matches!(c, 'ァ'..='ヺ'));
    let to = (from..list.len().min(WORDS_ABOVE_KATAKANA))
        .find(|&i| !a_word(&list[i]))
        .unwrap_or(list.len().min(WORDS_ABOVE_KATAKANA).max(from));
    list.insert(to, form);
    list
}

fn cuts_the_last_kana_off(c: &str) -> bool {
    let mut back = c.chars().rev();
    back.next()
        .is_some_and(|l| "とはにのでをがもやへ".contains(l))
        && back.clone().next().is_some()
        && back.all(|c| matches!(c, 'ァ'..='ヺ' | 'ー'))
}

pub fn arrange_short(
    reading: &str,
    list: Vec<String>,
    reads: impl Fn(&str) -> bool,
    listed: impl Fn(&str) -> bool,
) -> Vec<String> {
    let len = reading.chars().count();
    if list.len() < 3 || len >= LONG_READING || !is_kana_only(reading) {
        return list;
    }
    let katakana = to_katakana(reading);
    if len > SHORT_READING {
        return katakana_after_words(list, &katakana, listed);
    }
    let one_word = list[0] == katakana;
    let (mut words, mut other_script, mut misread) = (Vec::new(), Vec::new(), Vec::new());
    let (mut kana, mut in_katakana) = (None, None);
    for (i, c) in list.into_iter().enumerate() {
        let written = |f: fn(char) -> bool| c.chars().any(f);
        let kanji = written(crate::reading_align::is_kanji);
        if i == 0 {
            words.push(c);
        } else if c == reading {
            kana = Some(c);
        } else if c == katakana && i > 1 {
            in_katakana = Some(c);
        } else if one_word && cuts_the_last_kana_off(&c) {
            misread.push(c);
        } else if written(|c| crate::postprocess::to_half(c).is_ascii_digit()) || listed(&c) {
            words.push(c);
        } else if written(|c| crate::postprocess::to_half(c).is_ascii_alphabetic()) || !kanji {
            other_script.push(c);
        } else if reads(&c) {
            words.push(c);
        } else {
            misread.push(c);
        }
    }
    if let Some(c) = kana {
        words.insert(words.len().min(2), c);
    }
    if let Some(c) = in_katakana {
        words.insert(words.len().min(WORDS_ABOVE_KATAKANA), c);
    }
    words.extend(other_script);
    words.extend(misread);
    words
}

/// Every char is hiragana (including ゝゞ) or the prolonged sound mark.
fn is_hiragana(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| matches!(c, '\u{3041}'..='\u{3096}' | '\u{309D}' | '\u{309E}' | 'ー'))
}

/// Every char is kana of either script or the prolonged sound mark.
fn is_kana_only(s: &str) -> bool {
    !s.is_empty() && s.chars().all(crate::reading_align::is_kana)
}

/// Whether a kana-only `surface` spells `reading` out, char for char as
/// hiragana, but for the ways katakana writes a word otherwise than its
/// reading: a prolonged sound mark added, left out or for a vowel
/// (コンピュータ, ケータイ for けいたい), a small vowel for a large one or
/// the other way (ウィルス for ういるす), ヴ and a small vowel for a b-row
/// kana (ヴァイオリン for ばいおりん), ケ for が. A reading char left out
/// (デタ for でるた) or another kana (テルタ) does not.
pub fn spells_as_kana(surface: &str, reading: &[char]) -> bool {
    let s: Vec<char> = surface.chars().map(crate::reading_align::to_hira).collect();
    let (n, m) = (s.len(), reading.len());
    // ok[i][j]: s[i..] spells reading[j..]
    let mut ok = vec![vec![false; m + 1]; n + 1];
    ok[n][m] = true;
    for i in (0..=n).rev() {
        for j in (0..=m).rev() {
            if i == n && j == m {
                continue;
            }
            let mut v = false;
            if i < n && j < m {
                let (a, b) = (s[i], reading[j]);
                v |= (a == b || (a == 'け' && b == 'が') || small_for(a, b) || small_for(b, a))
                    && ok[i + 1][j + 1];
                // ー for a vowel
                v |= a == 'ー' && "あいうえお".contains(b) && ok[i + 1][j + 1];
                // ヴ (and a small vowel) for a b-row kana
                if a == 'ゔ' {
                    v |= b == 'ぶ' && ok[i + 1][j + 1];
                    if let Some(&small) = s.get(i + 1) {
                        v |= b_row(small) == Some(b) && ok[i + 2][j + 1];
                    }
                }
            }
            // a prolonged sound mark added or left out
            v |= i < n && s[i] == 'ー' && ok[i + 1][j];
            v |= j < m && reading[j] == 'ー' && ok[i][j + 1];
            ok[i][j] = v;
        }
    }
    ok[0][0]
}

/// `small` is the small form of the vowel `large` (ぃ for い).
fn small_for(small: char, large: char) -> bool {
    matches!(
        (small, large),
        ('ぁ', 'あ') | ('ぃ', 'い') | ('ぅ', 'う') | ('ぇ', 'え') | ('ぉ', 'お')
    )
}

/// The b-row kana ヴ and the small vowel `small` write (ヴァ: ば).
fn b_row(small: char) -> Option<char> {
    Some(match small {
        'ぁ' => 'ば',
        'ぃ' => 'び',
        'ぇ' => 'べ',
        'ぉ' => 'ぼ',
        _ => return None,
    })
}

pub fn to_katakana(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\u{3041}'..='\u{3096}' | '\u{309D}' | '\u{309E}' => {
                char::from_u32(c as u32 + 0x60).unwrap_or(c)
            }
            other => other,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn wrong_hiragana_is_dropped_and_reading_inserted() {
        let got = arrange("もじ", None, v(&["文字", "もし", "模字"]));
        assert_eq!(got, v(&["文字", "模字", "もじ", "モジ"]));
    }

    #[test]
    fn a_short_reading_lists_its_words_before_other_scripts_and_misreadings() {
        let words = ["橋", "端", "箸", "椅", "土師", "嘴", "梯"];
        let short = |reading: &str, list: &[&str]| {
            arrange_short(reading, v(list), |c| words.contains(&c), |c| c == "ハッシ")
        };
        let list = [
            "橋",
            "橋本",
            "はし",
            "ハシ",
            "端",
            "箸",
            "hashi",
            "椅",
            "土師",
            "嘴",
            "2し",
            "ハッシ",
        ];
        assert_eq!(
            short("はし", &list),
            v(&[
                "橋",
                "端",
                "はし",
                "箸",
                "椅",
                "土師",
                "ハシ",
                "嘴",
                "2し",
                "ハッシ",
                "hashi",
                "橋本"
            ])
        );
        assert_eq!(short("はし", &["橋本", "橋", "はし"])[0], "橋本");
        let two = ["ハシ", "橋"];
        assert_eq!(short("はし", &two), v(&two));
        let long = ["橋を", "橋本", "はしをを", "端を"];
        assert_eq!(short("はしをを", &long), v(&long));
    }

    #[test]
    fn katakana_goes_below_the_words_of_a_reading_of_four_or_five_kana() {
        let short = |reading: &str, list: &[&str]| {
            arrange_short(reading, v(list), |_| true, |c| c == "ソウコウ車")
        };
        assert_eq!(
            short(
                "そうこう",
                &[
                    "走行",
                    "装甲",
                    "そうこう",
                    "ソウコウ",
                    "草稿",
                    "奏功",
                    "奏効",
                    "壮行"
                ]
            ),
            v(&[
                "走行",
                "装甲",
                "そうこう",
                "草稿",
                "奏功",
                "奏効",
                "ソウコウ",
                "壮行"
            ])
        );
        assert_eq!(
            short(
                "つくるか",
                &[
                    "作るか",
                    "つくるか",
                    "ツクルカ",
                    "創るか",
                    "ツクルか",
                    "造るか"
                ]
            ),
            v(&[
                "作るか",
                "つくるか",
                "創るか",
                "ツクルカ",
                "ツクルか",
                "造るか"
            ])
        );
        for kept in [
            &["パソコン", "PC", "ぱそこん"][..],
            &["ぱそこん", "パソコン", "PC", "派ソコン"],
        ] {
            assert_eq!(short("ぱそこん", kept), v(kept));
        }
        let long = ["仕様は", "使用は", "シヨウハミ", "私用は"];
        assert_eq!(short("しようはみて", &long), v(&long));
    }

    #[test]
    fn a_word_in_katakana_is_not_cut_before_its_last_kana() {
        let short =
            |reading: &str, list: &[&str]| arrange_short(reading, v(list), |_| true, |_| true);
        assert_eq!(
            short("はーと", &["ハート", "ハーと", "はーと", "♡"]),
            v(&["ハート", "♡", "はーと", "ハーと"])
        );
        let mine = ["俺が", "オレが", "おれが"];
        assert_eq!(short("おれが", &mine), v(&mine));
        let spelled = ["ヤバイ", "ヤバい", "やばい"];
        assert_eq!(short("やばい", &spelled), v(&spelled));
    }

    #[test]
    fn reading_and_katakana_go_third_and_fourth() {
        let got = arrange("かみ", None, v(&["紙", "神", "髪", "加味", "カミ"]));
        assert_eq!(got, v(&["紙", "神", "かみ", "カミ", "髪", "加味"]));
    }

    #[test]
    fn a_long_readings_kana_go_last_on_the_first_page() {
        let model = [
            "仕様は未定",
            "使用は未定",
            "仕様は見て",
            "仕様派未定",
            "私用は未定",
        ];
        let more = ["試用は未定", "枝葉は未定", "飼養は未定", "仕様は身底"];
        let all: Vec<&str> = model.into_iter().chain(more).collect();
        let got = arrange("しようはみてい", None, v(&all));
        assert_eq!(got[..7], v(&all[..7]));
        assert_eq!(got[7..9], v(&["しようはみてい", "シヨウハミテイ"]));
        assert_eq!(got[9..], v(&all[7..]));
        let got = arrange("しようはみてい", None, v(&model[..3]));
        assert_eq!(got[3..], v(&["しようはみてい", "シヨウハミテイ"]));
        let got = arrange("すまーとふぉん", None, v(&["スマートフォン", "スマホ用"]));
        assert_eq!(got[0], "スマートフォン");
        assert_eq!(got.last().unwrap(), "すまーとふぉん");
    }

    #[test]
    fn reading_keeps_a_top_two_rank() {
        let got = arrange("は", None, v(&["は", "葉", "歯"]));
        assert_eq!(got, v(&["は", "葉", "ハ", "歯"]));
    }

    #[test]
    fn model_katakana_keeps_its_rank_and_is_not_repeated() {
        let got = arrange("ぱそこん", None, v(&["パソコン", "ぱそこん"]));
        assert_eq!(got, v(&["パソコン", "ぱそこん"]));
        let got = arrange("ぱそこん", None, v(&["パソコン", "PC", "ぱそこん"]));
        assert_eq!(got, v(&["パソコン", "PC", "ぱそこん"]));
    }

    #[test]
    fn katakana_variants_are_kept_and_wrong_hiragana_dropped() {
        // Katakana spellings other than the reading's are legitimate
        // conversions; only the pure-hiragana misspelling goes. The reading's
        // katakana is already in the list, so only the reading is inserted.
        let got = arrange(
            "こんぴゅーたー",
            None,
            v(&["コンピューター", "コンピュータ", "こんぴゅーた"]),
        );
        assert_eq!(
            got,
            v(&["コンピューター", "コンピュータ", "こんぴゅーたー"])
        );
    }

    #[test]
    fn kana_only_candidates_that_lose_a_reading_char_are_dropped() {
        let got = arrange(
            "でるた",
            None,
            v(&["デルタ", "デタ", "デル", "テルタ", "出ルタ"]),
        );
        assert_eq!(got, v(&["デルタ", "出ルタ", "でるた"]));
        let got = arrange("ういるす", None, v(&["ウイルス", "ウルス", "ウィルス"]));
        assert_eq!(got, v(&["ウイルス", "ウィルス", "ういるす"]));
        // a kana-only candidate that leaves out what is not kana in the reading
        let got = arrange("3でるた", None, v(&["3デルタ", "デルタ"]));
        assert_eq!(got, v(&["3デルタ", "3でるた"]));
    }

    #[test]
    fn katakana_writes_some_words_otherwise_than_their_reading() {
        let r = |s: &str| s.chars().collect::<Vec<_>>();
        assert!(spells_as_kana("コンピュータ", &r("こんぴゅーたー")));
        assert!(spells_as_kana("ケータイ", &r("けいたい")));
        assert!(spells_as_kana("ウィルス", &r("ういるす")));
        assert!(spells_as_kana("ヴァイオリン", &r("ばいおりん")));
        assert!(spells_as_kana("ヴァイオリン", &r("ゔぁいおりん")));
        assert!(spells_as_kana("ヴ", &r("ぶ")));
        assert!(spells_as_kana("ケ", &r("が")));
        assert!(spells_as_kana("でルタ", &r("でるた")));
        assert!(!spells_as_kana("デタ", &r("でるた")));
        assert!(!spells_as_kana("テルタ", &r("でるた")));
        assert!(!spells_as_kana("バオリン", &r("ばいおりん")));
        assert!(!spells_as_kana("デルタ", &r("3でるた")));
    }

    #[test]
    fn empty_model_output_still_offers_reading_and_katakana() {
        assert_eq!(arrange("あい", None, Vec::new()), v(&["あい", "アイ"]));
    }

    #[test]
    fn reading_with_digits() {
        let got = arrange("3がつ", None, v(&["3月", "さんがつ"]));
        assert_eq!(got, v(&["3月", "3がつ", "3ガツ"]));
    }

    #[test]
    fn duplicates_are_dropped() {
        let got = arrange("かみ", None, v(&["紙", "紙", "神", "紙"]));
        assert_eq!(got, v(&["紙", "神", "かみ", "カミ"]));
    }

    #[test]
    fn a_short_list_gets_the_kana_after_it() {
        assert_eq!(arrange("か", None, v(&["可"])), v(&["可", "か", "カ"]));
    }

    #[test]
    fn the_kept_spelling_stays_where_it_is() {
        // the reading corrector's reading: kept at its rank, other hiragana
        // still dropped
        let got = arrange(
            "ありがと",
            Some("ありがとう"),
            v(&["ありがとう", "有難う", "ありがど"]),
        );
        assert_eq!(got, v(&["ありがとう", "有難う", "ありがと", "アリガト"]));
        let got = arrange("ありがと", None, v(&["ありがとう", "有難う"]));
        assert_eq!(got, v(&["有難う", "ありがと", "アリガト"]));
    }
}
