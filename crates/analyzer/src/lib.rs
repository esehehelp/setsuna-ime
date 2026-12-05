//! Setsuna analyzer: morphological analysis, text -> words with their
//! readings, and nothing else.
//!
//! A packed dictionary (`vibrato-packed-zstd`, read with
//! `vendor/vibrato-packed`: a MeCab-compatible lattice of dictionary words,
//! and unknown words grouped by character class, with a CRF's word and
//! connection costs) named by an analyzer manifest cuts a text into its
//! cheapest path of words; each word carries the reading and part of speech
//! its dictionary entry gives. What the readings are used for (a reading for
//! text the user did not type, words to learn, a check of a conversion's
//! candidates) is the host's.
//!
//! Modules:
//!   - packed: packed dictionaries, their codes and their build

pub mod packed;

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;
use setsuna_artifact::AnalyzerManifest;

/// Defaults where the manifest's `analyze_defaults` sets none.
pub const MAX_GROUPING_LEN: usize = 24;
/// The most bytes a dictionary may be once decompressed.
const MAX_DICTIONARY_BYTES: u64 = 1 << 30;
const VOICE: i32 = 2000;

/// One word of an analysis.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Token {
    pub surface: String,
    /// The surface's chars `[start, end)` in the text.
    pub start: usize,
    pub end: usize,
    /// Hiragana; none for a word the dictionary does not hold.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reading: Option<String>,
    /// The part of speech (the feature column `pos1`, else the first).
    pub pos: String,
    /// Its subdivision (`pos2`, else the second column; `*` for none):
    /// 普通名詞, 係助詞, 非自立可能.
    pub pos2: String,
    /// The path's cost from the text's start through this word (the
    /// dictionary's units): the last word's is the analysis's.
    pub cost: i32,
}

/// Analysis settings: the manifest's, else the defaults above.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnalyzeConfig {
    pub max_grouping_len: usize,
}

pub struct Analyzer {
    tokenizer: vibrato_packed::Tokenizer,
    codes: packed::Codes,
    pub config: AnalyzeConfig,
}

impl Analyzer {
    pub fn load(manifest: &AnalyzerManifest) -> Result<Self> {
        let path = &manifest.dictionary_path;
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let config = AnalyzeConfig {
            max_grouping_len: manifest
                .analyze_defaults
                .max_grouping_len
                .unwrap_or(MAX_GROUPING_LEN),
        };
        let read = || format!("read dictionary {}", path.display());
        // no more than a dictionary may be once decompressed: a small file
        // that decompresses past it (damaged or crafted) ends there
        let unzip = |file| -> Result<_> {
            use std::io::Read;
            Ok(zstd::Decoder::new(file)?.take(MAX_DICTIONARY_BYTES))
        };
        Ok(Self {
            tokenizer: vibrato_packed::Tokenizer::new(
                vibrato_packed::Dictionary::read(unzip(file)?).with_context(read)?,
            )
            .max_grouping_len(config.max_grouping_len),
            codes: packed::Codes::new(&manifest.packed)?,
            config,
        })
    }

    /// Load the analyzer a manifest file names.
    pub fn from_manifest_path(path: &Path) -> Result<Self> {
        let manifest = AnalyzerManifest::load(path)
            .with_context(|| format!("load analyzer manifest {}", path.display()))?;
        Self::load(&manifest)
    }

    /// A reusable worker holding the lattice scratch buffers for repeated
    /// [`AnalyzeWorker::analyze`] calls without per-sentence allocation.
    pub fn worker(&self) -> AnalyzeWorker<'_> {
        AnalyzeWorker {
            analyzer: self,
            inner: self.tokenizer.new_worker(),
        }
    }

    /// The words of `text`, in order.
    pub fn analyze(&self, text: &str) -> Vec<Token> {
        if text.is_empty() {
            return Vec::new();
        }
        self.worker().analyze(text)
    }

    pub fn analyze_in(&self, context: &str, text: &str, reading: Option<&str>) -> Vec<Token> {
        if text.is_empty() {
            return Vec::new();
        }
        self.worker().analyze_in(context, text, reading)
    }

    /// Analyze a batch of texts reusing one worker across the whole batch.
    pub fn analyze_many<S: AsRef<str>>(&self, texts: &[S]) -> Vec<Vec<Token>> {
        if texts.is_empty() {
            return Vec::new();
        }
        let mut worker = self.worker();
        texts.iter().map(|t| worker.analyze(t.as_ref())).collect()
    }
}

/// Reusable analysis worker tied to an [`Analyzer`] (`Analyzer::worker`).
pub struct AnalyzeWorker<'a> {
    analyzer: &'a Analyzer,
    inner: vibrato_packed::tokenizer::worker::Worker<'a>,
}

impl AnalyzeWorker<'_> {
    /// The words of `text`, in order, reusing the worker's lattice buffers.
    pub fn analyze(&mut self, text: &str) -> Vec<Token> {
        self.analyze_in("", text, None)
    }

    pub fn analyze_in(&mut self, context: &str, text: &str, reading: Option<&str>) -> Vec<Token> {
        if text.is_empty() {
            return Vec::new();
        }
        let at = context.chars().count();
        let sentence = format!("{context}{text}");
        let analyzer = self.analyzer;
        let worker = &mut self.inner;
        worker.reset_sentence(&sentence);
        worker.set_boundary((at > 0).then_some(at));
        worker.tokenize();
        if !worker.is_connected() {
            return if at > 0 {
                self.analyze_in("", text, reading)
            } else {
                Vec::new()
            };
        }
        if let Some(reading) = reading {
            let typed = hira(reading);
            let flat: Vec<char> = typed.iter().map(|&c| unvoiced(c)).collect();
            let chars: Vec<char> = sentence.chars().collect();
            let dict = analyzer.tokenizer.dictionary();
            let mut cache: HashMap<
                (usize, usize, vibrato_packed::dictionary::WordIdx),
                Vec<Vec<char>>,
            > = HashMap::new();
            let goal = u32::try_from(typed.len()).unwrap_or(u32::MAX);
            worker.tokenize_constrained(at, goal, |s, e, w, from, out| {
                let opts = cache.entry((s, e, w)).or_insert_with(|| {
                    let surface: String = chars[s..e].iter().collect();
                    let (_, _, r) = analyzer.codes.read(&surface, dict.word_feature(w));
                    options(&surface, r.as_deref())
                });
                let p = from as usize;
                for o in opts.iter() {
                    let q = p + o.len();
                    if q > typed.len() {
                        continue;
                    }
                    let cost = if typed[p..q] == o[..] {
                        0
                    } else if flat[p..q]
                        .iter()
                        .copied()
                        .eq(o.iter().map(|&c| unvoiced(c)))
                    {
                        VOICE
                    } else {
                        continue;
                    };
                    out.push((u32::try_from(q).unwrap_or(u32::MAX), cost));
                }
            });
        }
        (0..worker.num_tokens())
            .map(|i| worker.token(i))
            .filter(|t| t.range_char().start >= at)
            .map(|t| {
                let (pos, pos2, reading) = analyzer.codes.read(t.surface(), t.feature());
                let range = t.range_char();
                Token {
                    surface: t.surface().to_string(),
                    start: range.start - at,
                    end: range.end - at,
                    reading,
                    pos,
                    pos2,
                    cost: t.total_cost(),
                }
            })
            .collect()
    }
}

fn hira(s: &str) -> Vec<char> {
    use unicode_normalization::UnicodeNormalization;
    s.nfkc()
        .map(|c| match c {
            '\u{30A1}'..='\u{30F6}' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
            _ => c,
        })
        .collect()
}

fn unvoiced(c: char) -> char {
    use unicode_normalization::UnicodeNormalization;
    let mut d = std::iter::once(c).nfd();
    match (d.next(), d.next(), d.next()) {
        (Some(base), Some('\u{3099}' | '\u{309A}'), None) => base,
        _ => c,
    }
}

fn is_kanji(c: char) -> bool {
    matches!(c, '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}' | '々' | '〆' | 'ヵ' | 'ヶ')
}

fn options(surface: &str, reading: Option<&str>) -> Vec<Vec<char>> {
    let s = hira(surface);
    let readings: Vec<Vec<char>> = reading.map(hira).into_iter().collect();
    let mut out = readings.clone();
    if !s.iter().any(|&c| is_kanji(c)) {
        out.push(s.clone());
    }
    let lead = s.iter().take_while(|c| c.is_ascii_digit()).count();
    let trail = s.iter().rev().take_while(|c| c.is_ascii_digit()).count();
    for r in &readings {
        if lead > 0 && lead < s.len() {
            for k in 1..r.len() {
                out.push(s[..lead].iter().chain(&r[k..]).copied().collect());
            }
        } else if trail > 0 && trail < s.len() {
            for k in 1..r.len() {
                out.push(
                    r[..k]
                        .iter()
                        .chain(&s[s.len() - trail..])
                        .copied()
                        .collect(),
                );
            }
        }
    }
    out.retain(|o| !o.is_empty());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn source(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("setsuna-analyzer-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("matrix.def"),
            "3 3\n0 0 0\n0 1 0\n0 2 0\n1 0 0\n1 1 500\n1 2 -100\n2 0 0\n2 1 -100\n2 2 500\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("lex3.csv"),
            "今日,1,1,100,名詞,普通名詞,きょう\n\
             今日,1,1,1500,名詞,普通名詞,こんにち\n\
             は,2,2,50,助詞,係助詞,は\n\
             晴れ,1,1,300,名詞,普通名詞,はれ\n\
             ハレ,1,1,4000,名詞,普通名詞,はれ\n\
             \"1,000\",1,1,200,名詞,数詞,せん\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("unk3.def"),
            "DEFAULT,1,1,3000,名詞,一般,*\nKANJI,1,1,3000,名詞,一般,*\nHIRAGANA,1,1,3000,名詞,一般,*\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("char.def"),
            "DEFAULT 0 1 0\nKANJI 0 0 2\nHIRAGANA 0 1 0\n0x3041..0x309F HIRAGANA\n0x4E00..0x9FFF KANJI\n",
        )
        .unwrap();
        dir
    }

    #[test]
    fn the_typed_reading_and_the_text_before_steer_the_analysis() {
        let src = source("steer");
        let built = packed::build(
            &packed::BuildInput {
                lex: src.join("lex3.csv"),
                unk: src.join("unk3.def"),
                char_def: src.join("char.def"),
                connection: src.join("matrix.def"),
                features: ["pos1", "pos2", "reading"].map(String::from).to_vec(),
                usage: None,
                top: None,
            },
            &src.join("packed"),
        )
        .unwrap();
        let a = Analyzer::from_manifest_path(&built.manifest).unwrap();
        let first = |context: &str, text: &str, reading: Option<&str>| {
            a.analyze_in(context, text, reading)[0].reading.clone()
        };
        assert_eq!(first("", "今日は", None).as_deref(), Some("きょう"));
        assert_eq!(
            first("", "今日は", Some("こんにちは")).as_deref(),
            Some("こんにち")
        );
        assert_eq!(
            first("", "今日は", Some("きょうは")).as_deref(),
            Some("きょう")
        );
        assert_eq!(
            first("", "今日は", Some("あしたは")).as_deref(),
            Some("きょう")
        );
        assert_eq!(first("", "晴れ", Some("ばれ")).as_deref(), Some("はれ"));
        assert_eq!(
            a.analyze_in("", "今日は晴れ", None),
            a.analyze("今日は晴れ")
        );
        let words = |t: Vec<Token>| -> Vec<(String, usize, usize)> {
            t.into_iter().map(|t| (t.surface, t.start, t.end)).collect()
        };
        assert_eq!(
            words(a.analyze_in("今", "日は晴れ", None)),
            [
                ("日".into(), 0, 1),
                ("は".into(), 1, 2),
                ("晴れ".into(), 2, 4)
            ]
        );
        assert_eq!(
            words(a.analyze_in("今日は", "晴れ", Some("はれ"))),
            [("晴れ".into(), 0, 2)]
        );
        assert!(a.analyze_in("今日", "", Some("")).is_empty());
        std::fs::remove_dir_all(&src).ok();
    }

    #[test]
    fn a_packed_dictionary_analyzes_with_readings() {
        let src = source("packed");
        let input = |top: Option<usize>, usage: Option<PathBuf>| packed::BuildInput {
            lex: src.join("lex3.csv"),
            unk: src.join("unk3.def"),
            char_def: src.join("char.def"),
            connection: src.join("matrix.def"),
            features: ["pos1", "pos2", "reading"].map(String::from).to_vec(),
            usage,
            top,
        };
        let built = packed::build(&input(None, None), &src.join("packed")).unwrap();
        assert_eq!(built.words, 6);
        let a = Analyzer::from_manifest_path(&built.manifest).unwrap();
        assert_eq!(a.config.max_grouping_len, MAX_GROUPING_LEN);
        let t = a.analyze("今日は晴れ");
        let words: Vec<(&str, Option<&str>, usize, usize)> = t
            .iter()
            .map(|t| (t.surface.as_str(), t.reading.as_deref(), t.start, t.end))
            .collect();
        assert_eq!(
            words,
            [
                ("今日", Some("きょう"), 0, 2),
                ("は", Some("は"), 2, 3),
                ("晴れ", Some("はれ"), 3, 5)
            ]
        );
        assert_eq!(
            (t[0].pos.as_str(), t[0].pos2.as_str()),
            ("名詞", "普通名詞")
        );
        let t = a.analyze("雨");
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].reading, None);
        assert!(a.analyze("").is_empty());
        let texts = ["今日は晴れ", "", "雨", "今日", "はれ"];
        assert_eq!(
            a.analyze_many(&texts),
            texts.iter().map(|t| a.analyze(t)).collect::<Vec<_>>()
        );
        let t = a.analyze("1,000はハレ");
        assert_eq!(t[0].reading.as_deref(), Some("せん"));
        assert_eq!((t[0].pos.as_str(), t[0].pos2.as_str()), ("名詞", "数詞"));
        assert_eq!(t[2].reading.as_deref(), Some("はれ"));
        std::fs::write(
            src.join("usage.tsv"),
            "晴れ\t名詞\t普通名詞\tはれ\t9\nは\t助詞\t係助詞\tは\t5\n",
        )
        .unwrap();
        let built = packed::build(
            &input(Some(2), Some(src.join("usage.tsv"))),
            &src.join("top"),
        )
        .unwrap();
        assert_eq!(built.words, 2);
        let a = Analyzer::from_manifest_path(&built.manifest).unwrap();
        let words: Vec<(String, Option<String>)> = a
            .analyze("今日は晴れ")
            .into_iter()
            .map(|t| (t.surface, t.reading))
            .collect();
        assert_eq!(
            words[1..],
            [
                ("は".into(), Some("は".into())),
                ("晴れ".into(), Some("はれ".into()))
            ]
        );
        assert_eq!(words[0].1, None);
        std::fs::remove_dir_all(&src).ok();
    }
}
