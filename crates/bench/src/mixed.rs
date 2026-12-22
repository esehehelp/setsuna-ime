//! Benchmark of mixed Japanese / English romaji input: what is committed
//! when a line is typed and Enter pressed, Japanese left as hiragana.
//!
//! ```text
//! setsuna-bench mixed prepare --out <cases.jsonl> [--corpus <reading jsonl> --corpus-n 2000]
//!                             [--mixed <reading jsonl> --mixed-n 1500] [--vocab <latin.tsv>]
//! setsuna-bench mixed run --cases <cases.jsonl> --out <predictions.jsonl>
//!                         [--model <dir> [--names <latin-names.tsv>] [--param name=value]... [--bridge]]
//!                         [--name-case acronyms|proper|off] [--no-sentence-case]
//! setsuna-bench mixed tune --cases <dev cases.jsonl> --model <dir> [--names <tsv>] [--fix name]...
//!                          [--typos <typo cases.jsonl> --typo-weight 1] [--write]
//! setsuna-bench mixed live --cases <cases.jsonl> --model <dir> [--names <tsv>] [--show 20]
//! setsuna-bench mixed trace <typed> [--before <text>] [--no-mixed | --model <dir>]
//! setsuna-bench mixed timing --model <dir> [--lexicon <file>] [--text <typed>]
//! setsuna-bench mixed gap --cases <cases.jsonl> --model <dir> [--names <tsv>] [--show 30]
//! setsuna-bench mixed flips --cases <cases.jsonl> --model <dir> [--names <tsv>] --out <flips.jsonl>
//!                           [--lexicon <file>]
//! setsuna-bench mixed score --cases <cases.jsonl> --predictions <predictions.jsonl> [--show 20]
//! setsuna-bench mixed typos --cases <cases.jsonl> --out <typo cases.jsonl> [--seed 1]
//! ```
//!
//! `prepare` writes the hand-made cases of `crates/bench/sets/mixed/hand.tsv` and, with
//! `--corpus`, Japanese-only cases typed from the `reading` of a corpus
//! (hiragana with 、。 only): how often plain Japanese comes out with ASCII
//! in it. With `--mixed`, cases typed from readings that keep Latin words
//! and digits as written (Japanese sentences with English words, the
//! Japanese read by a morphological analyzer): once as written, capitals
//! typed with Shift, and once all lowercase. A case where a Latin word's
//! last letter runs into the romaji after it (`5s` + は typed `5sha`,
//! `Japan` + の typed `Japanno`) is put in a `-fused` category: the keys do
//! not tell where the word ends.
//! A case is `{"id", "cat", "typed", "expected", "before"?}`.
//! `run` types each case into the engine bridge without an engine, or with
//! `--model` segments it with `setsuna_core::mixed` (Japanese as kana);
//! `--bridge` types it into the bridge with that model as
//! `[frontend] mixed_model`.
//! `tune` searches the model's parameters on dev cases, one at a time, for
//! the best mean accuracy on the mixed categories (`web-mixed*` but the
//! fused ones, `multi-*-mixed*`) less ten times the error rate on
//! `corpus-ja` and `multi-ja` (Japanese turned English is worse than
//! English left as kana); `--fix` keeps a parameter as it is (`known`:
//! new names are rarer in the dev cases than in typing); with `--typos`
//! less `--typo-weight` times the error rate on those `typo-ja` cases (a
//! slip read as English); `--write` saves them as the model's `params.txt`.
//! `live` checks what typing shows: for each case whose expected text has
//! no Latin letter, whether some preedit on the way showed letters other
//! than the romaji still being typed (`。ko` while typing これ).
//! `trace` types into the bridge with the user's config and its engine,
//! printing the preedit after each key (waiting for the engine) and what
//! Enter commits.
//! With `--vocab` (a mixed model's `latin.tsv`), a web case with a Latin
//! word the model has not seen goes to a `-oov` category: how it does on
//! new names.
//! With both, `multi-*` cases type two sentences in one composition: two
//! Japanese ones, and a Japanese one and a mixed one either way round.
//! `gap` lists the cases the model reads otherwise than expected (case
//! aside) with what the expected reading costs over the model's (the
//! letters of the expected text's Latin runs held English, the rest
//! Japanese), by how far. `flips` writes, for every Latin word the model
//! knows inside a Japanese span of its reading, its cost read English and
//! whether either reading is the expected one: a rule to be weighed offline.
//! `typos` types each Japanese case (`corpus-ja`, `multi-ja`) again with one
//! slip of the fingers among its letters (a neighbouring key instead, one
//! more, a letter left out, two swapped) as a `typo-ja` case, which should
//! still read as Japanese, the slip left in the kana.
//! `--lexicon` gives the model (and the bridge) the reading lexicon, by
//! which a known Latin word romaji reads wholly as kana may be English
//! (`MixedModel::segment_with`); with it `flips` writes those words only,
//! with the lexicon's costs of the span's kana and of the kana each side.
//! `score` compares any system's `{"id", "actual"}` lines with the cases,
//! per category: with the case (a lowercase case's `cased`, its English as
//! written, as a names dictionary would give it) and ignoring it (where the
//! English is, whatever its case). `--names` adds a names dictionary to the
//! model.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use setsuna_core::engine_bridge::{Action, EngineBridge};
use setsuna_core::mixed::tuning::{Tuning, PARAMS};
use setsuna_core::mixed::{self, MixedModel};

const HAND_MADE: &str = include_str!("../sets/mixed/hand.tsv");

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Case {
    id: String,
    cat: String,
    typed: String,
    expected: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    before: Option<String>,
    /// A case typed in lowercase: what it should show, its English cased as
    /// written (`expected` is the same in lowercase).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cased: Option<String>,
}

impl Case {
    /// What the case should show, case and all.
    fn truth(&self) -> &str {
        self.cased.as_deref().unwrap_or(&self.expected)
    }
}

impl crate::score::Scored for Case {
    fn id(&self) -> &str {
        &self.id
    }

    fn category(&self) -> &str {
        &self.cat
    }

    fn answers(&self) -> Vec<&str> {
        vec![self.truth()]
    }

    fn norm(text: &str) -> String {
        text.to_ascii_lowercase()
    }
}

/// What the bench cases (`--name-case`, `--no-sentence-case`), set once.
static CASING: std::sync::OnceLock<mixed::Casing> = std::sync::OnceLock::new();

fn casing() -> mixed::Casing {
    CASING.get().copied().unwrap_or_default()
}

/// The reading lexicon the model and the bridge read with (`--lexicon`).
static LEXICON: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();

fn lexicon() -> Option<std::sync::Arc<setsuna_core::lexicon::Lexicon>> {
    LEXICON
        .get()
        .and_then(|p| p.as_deref())
        .and_then(setsuna_core::lexicon::shared)
}

/// A bridge as `frontend` sets it up, with the reading lexicon.
fn new_bridge(frontend: &setsuna_core::config::FrontendCfg) -> EngineBridge {
    let mut bridge = EngineBridge::with_frontend(None, frontend);
    if let Some(file) = LEXICON.get().cloned().flatten() {
        bridge.set_lexicon(&setsuna_core::config::LexiconCfg { file: Some(file) });
    }
    bridge
}

/// What `model` shows for `typed` once typing is done, cased.
fn shown(model: &MixedModel, typed: &str, before: Option<&str>) -> String {
    let lexicon = lexicon();
    let (chars, spans) = model.cased_with(typed, before, true, casing(), lexicon.as_deref());
    let (text, pending) = mixed::render_parts(&chars, &spans, true, &HashMap::new());
    text + &pending
}

#[derive(Debug, Serialize, Deserialize)]
struct Prediction {
    id: String,
    actual: String,
}

pub fn main(args: Vec<String>) -> Result<()> {
    let flag = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let need = |name: &str| flag(name).ok_or_else(|| anyhow!("{name} is required"));
    let names = match flag("--name-case").as_deref() {
        None | Some("acronyms") => setsuna_core::config::NameCase::Acronyms,
        Some("proper") => setsuna_core::config::NameCase::Proper,
        Some("off") => setsuna_core::config::NameCase::Off,
        Some(other) => bail!("--name-case {other}: acronyms, proper or off"),
    };
    let _ = CASING.set(mixed::Casing {
        names,
        sentences: !args.iter().any(|a| a == "--no-sentence-case"),
    });
    let _ = LEXICON.set(flag("--lexicon"));
    match args.first().map(String::as_str) {
        Some("prepare") => {
            let mut cases = hand_made()?;
            let mut corpus = Vec::new();
            if let Some(path) = flag("--corpus") {
                let n = flag("--corpus-n").map_or(Ok(2000), |s| s.parse())?;
                corpus = corpus_cases(&path, n)?;
            }
            let mut mixed = Vec::new();
            if let Some(path) = flag("--mixed") {
                let n = flag("--mixed-n").map_or(Ok(1500), |s| s.parse())?;
                mixed = mixed_cases(&path, n)?;
            }
            if let Some(path) = flag("--vocab") {
                tag_oov(
                    &mut mixed,
                    &std::fs::read_to_string(&path).with_context(|| path.clone())?,
                );
            }
            let multi = multi_cases(&corpus, &mixed);
            cases.extend(corpus);
            cases.extend(mixed);
            cases.extend(multi);
            write_jsonl(&need("--out")?, &cases)?;
            eprintln!("{} cases", cases.len());
        }
        Some("run") => {
            let cases: Vec<Case> = read_jsonl(&need("--cases")?)?;
            let mut frontend = setsuna_core::config::FrontendCfg::default();
            let bridge = args.iter().any(|a| a == "--bridge");
            if bridge {
                frontend.mixed_model = Some(need("--model")?);
                frontend.name_dictionary_file = flag("--names");
                frontend.name_case = casing().names;
                frontend.sentence_case = casing().sentences;
            }
            let model = flag("--model")
                .filter(|_| !bridge)
                .map(|dir| load_model(&dir, &args))
                .transpose()?;
            let started = std::time::Instant::now();
            let predictions: Vec<Prediction> = cases
                .iter()
                .map(|c| Prediction {
                    id: c.id.clone(),
                    actual: match &model {
                        Some(model) => shown(model, &c.typed, c.before.as_deref()),
                        None => type_line(&c.typed, c.before.as_deref(), &frontend),
                    },
                })
                .collect();
            eprintln!(
                "{:.2} ms per case",
                started.elapsed().as_secs_f64() * 1000.0 / cases.len().max(1) as f64
            );
            write_jsonl(&need("--out")?, &predictions)?;
        }
        Some("tune") => {
            let mut cases: Vec<Case> = read_jsonl(&need("--cases")?)?;
            if let Some(path) = flag("--typos") {
                cases.extend(read_jsonl::<Case>(&path)?);
            }
            let typo_weight = flag("--typo-weight").map_or(Ok(1.0), |s| s.parse())?;
            let dir = need("--model")?;
            let mut model = load_model(&dir, &args)?;
            let fixed: Vec<&str> = args
                .iter()
                .enumerate()
                .filter(|(_, a)| *a == "--fix")
                .filter_map(|(i, _)| args.get(i + 1).map(String::as_str))
                .collect();
            tune(&mut model, &cases, &fixed, typo_weight);
            print!("{}", model.params_text());
            if args.iter().any(|a| a == "--write") {
                std::fs::write(
                    std::path::Path::new(&dir).join("params.txt"),
                    model.params_text(),
                )?;
            }
        }
        Some("live") => {
            let cases: Vec<Case> = read_jsonl(&need("--cases")?)?;
            let show = flag("--show").map_or(Ok(20), |s| s.parse())?;
            let mut frontend = setsuna_core::config::FrontendCfg::default();
            frontend.mixed_model = Some(need("--model")?);
            frontend.name_dictionary_file = flag("--names");
            live(&cases, &frontend, show);
        }
        Some("timing") => {
            let dir = need("--model")?;
            let model = load_model(&dir, &args)?;
            let mut frontend = setsuna_core::config::FrontendCfg::default();
            frontend.mixed_model = Some(dir);
            let text = flag("--text").unwrap_or_else(|| {
                "kyouhagoogledekensakushitekaraashitanomeetingnisankashimasu.".into()
            });
            let lexicon = lexicon();
            for len in [10, 20, 40, 60, 90, 120] {
                let typed: String = text.chars().cycle().take(len).collect();
                // the first time (the lexicon's costs not kept yet), then again
                let t = std::time::Instant::now();
                std::hint::black_box(model.segment_with(&typed, None, false, lexicon.as_deref()));
                let first = t.elapsed().as_secs_f64() * 1000.0;
                let runs = 200;
                let t = std::time::Instant::now();
                for _ in 0..runs {
                    std::hint::black_box(model.segment_with(
                        &typed,
                        None,
                        false,
                        lexicon.as_deref(),
                    ));
                }
                let seg = t.elapsed().as_secs_f64() * 1000.0 / runs as f64;
                // the key that makes it `len` long, through the bridge
                let mut bridge = new_bridge(&frontend);
                for c in typed.chars().take(len - 1) {
                    bridge.handle_char(c);
                }
                let t = std::time::Instant::now();
                bridge.handle_char(typed.chars().last().unwrap());
                let key = t.elapsed().as_secs_f64() * 1000.0;
                println!("{len:>4} chars: segment {seg:.2} ms (first {first:.2}), key {key:.2} ms");
            }
        }
        Some("flips") => {
            let cases: Vec<Case> = read_jsonl(&need("--cases")?)?;
            let model = load_model(&need("--model")?, &args)?;
            let lexicon = lexicon();
            flips(&model, lexicon.as_deref(), &cases, &need("--out")?)?;
        }
        Some("gap") => {
            let cases: Vec<Case> = read_jsonl(&need("--cases")?)?;
            let model = load_model(&need("--model")?, &args)?;
            let show = flag("--show").map_or(Ok(30), |s| s.parse())?;
            gap(&model, &cases, show);
        }
        Some("trace") => {
            let typed = args.get(1).context("trace <typed>")?;
            trace(
                typed,
                flag("--before").as_deref(),
                args.iter().any(|a| a == "--no-mixed"),
                flag("--model"),
            );
        }
        Some("score") => {
            let cases: Vec<Case> = read_jsonl(&need("--cases")?)?;
            let predictions: Vec<Prediction> = read_jsonl(&need("--predictions")?)?;
            let show = flag("--show").map_or(Ok(20), |s| s.parse())?;
            score(&cases, &predictions, show, &mut std::io::stdout().lock())?;
        }
        Some("typos") => {
            let cases: Vec<Case> = read_jsonl(&need("--cases")?)?;
            let seed = flag("--seed").map_or(Ok(1), |s| s.parse())?;
            let typos = typo_cases(&cases, seed);
            write_jsonl(&need("--out")?, &typos)?;
            eprintln!("{} cases", typos.len());
        }
        _ => bail!(
            "usage: setsuna-bench mixed prepare|run|tune|live|trace|timing|gap|flips|score|typos"
        ),
    }
    Ok(())
}

/// The keys next to each letter on a QWERTY keyboard.
fn neighbours(c: char) -> &'static str {
    match c {
        'q' => "wa",
        'w' => "qeas",
        'e' => "wrsd",
        'r' => "etdf",
        't' => "ryfg",
        'y' => "tugh",
        'u' => "yihj",
        'i' => "uojk",
        'o' => "ipkl",
        'p' => "ol",
        'a' => "qwsz",
        's' => "weadzx",
        'd' => "erfsxc",
        'f' => "rtdgcv",
        'g' => "tyfhvb",
        'h' => "yugjbn",
        'j' => "uihknm",
        'k' => "iojlm",
        'l' => "opk",
        'z' => "asx",
        'x' => "zsdc",
        'c' => "xdfv",
        'v' => "cfgb",
        'b' => "vghn",
        'n' => "bhjm",
        'm' => "njk",
        _ => "",
    }
}

/// `typo-ja` cases from the Japanese cases (see the module docs).
fn typo_cases(cases: &[Case], seed: u64) -> Vec<Case> {
    let mut state = seed.max(1);
    let mut next = move |n: usize| {
        // xorshift64
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    let mut out = Vec::new();
    for case in cases
        .iter()
        .filter(|c| matches!(c.cat.as_str(), "corpus-ja" | "multi-ja"))
    {
        let mut chars: Vec<char> = case.typed.chars().collect();
        let letters: Vec<usize> = (0..chars.len())
            .filter(|&i| chars[i].is_ascii_lowercase())
            .collect();
        if letters.len() < 2 {
            continue;
        }
        let at = letters[next(letters.len())];
        let near = |c: char, k: usize| neighbours(c).chars().nth(k);
        match next(4) {
            0 => {
                let n = neighbours(chars[at]);
                chars[at] = near(chars[at], next(n.len())).unwrap_or(chars[at]);
            }
            1 => {
                let n = neighbours(chars[at]);
                let c = near(chars[at], next(n.len())).unwrap_or(chars[at]);
                chars.insert(at + 1, c);
            }
            2 => {
                chars.remove(at);
            }
            _ if at + 1 < chars.len() && chars[at + 1].is_ascii_lowercase() => {
                chars.swap(at, at + 1);
            }
            _ => {
                chars.remove(at);
            }
        }
        let typed: String = chars.iter().collect();
        if typed == case.typed {
            continue;
        }
        let expected = mixed::render(
            &typed,
            &[mixed::Span {
                lang: mixed::Lang::Ja,
                start: 0,
                end: chars.len(),
            }],
            true,
        );
        out.push(Case {
            id: format!("typo-{}", case.id),
            cat: "typo-ja".to_string(),
            typed,
            expected,
            before: case.before.clone(),
            cased: None,
        });
    }
    out
}

fn hand_made() -> Result<Vec<Case>> {
    let mut cases = Vec::new();
    for (i, line) in HAND_MADE.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if !(3..=4).contains(&cols.len()) {
            bail!("sets/mixed/hand.tsv:{}: expected 3 or 4 columns", i + 1);
        }
        cases.push(Case {
            id: format!("hand-{:04}", i + 1),
            cat: cols[0].to_string(),
            typed: cols[1].to_string(),
            expected: cols[2].to_string(),
            before: cols.get(3).map(|s| s.replace('␣', " ")),
            cased: None,
        });
    }
    Ok(cases)
}

/// The first `n` usable readings of a corpus, typed as romaji. A reading
/// whose romaji the IME does not type back (a spelling the table lacks) is
/// skipped, so with no detection every corpus case passes.
fn corpus_cases(path: &str, n: usize) -> Result<Vec<Case>> {
    #[derive(Deserialize)]
    struct Line {
        reading: String,
    }
    let reader = BufReader::new(File::open(path).with_context(|| path.to_string())?);
    let mut cases = Vec::new();
    let mut skipped = 0;
    for line in reader.lines() {
        if cases.len() >= n {
            break;
        }
        let Ok(line) = serde_json::from_str::<Line>(&line?) else {
            continue;
        };
        let reading = line.reading;
        let len = reading.chars().count();
        if !(4..=40).contains(&len) {
            continue;
        }
        let Some(typed) = setsuna_core::char_forms::keys(&reading).ok() else {
            continue;
        };
        if type_line(&typed, None, &Default::default()) != reading {
            skipped += 1;
            continue;
        }
        cases.push(Case {
            id: format!("corpus-{:05}", cases.len() + 1),
            cat: "corpus-ja".to_string(),
            typed,
            expected: reading,
            before: None,
            cased: None,
        });
    }
    eprintln!("corpus: {} cases, {skipped} skipped", cases.len());
    Ok(cases)
}

/// Move the web cases with a Latin word (2+ letters) missing from
/// `latin_tsv` to a `-oov` category (`web-mixed-oov`).
fn tag_oov(cases: &mut [Case], latin_tsv: &str) {
    let vocab: std::collections::HashSet<&str> = latin_tsv
        .lines()
        .filter_map(|l| l.split('\t').next())
        .collect();
    for case in cases.iter_mut() {
        if case.cat.ends_with("-fused") {
            continue;
        }
        let oov = case
            .expected
            .split(|c: char| !c.is_ascii_alphabetic())
            .filter(|w| w.len() >= 2)
            .any(|w| !vocab.contains(w.to_ascii_lowercase().as_str()));
        if oov {
            case.cat.push_str("-oov");
        }
    }
}

/// Two sentences typed in one composition: Japanese + Japanese, Japanese +
/// mixed and mixed + Japanese (the first one ending in 。).
fn multi_cases(corpus: &[Case], mixed: &[Case]) -> Vec<Case> {
    let ends = |c: &&Case| c.expected.ends_with('。');
    let japanese: Vec<&Case> = corpus.iter().filter(ends).collect();
    let web: Vec<&Case> = mixed.iter().filter(|c| c.cat == "web-mixed").collect();
    let web_ending: Vec<&Case> = web.iter().copied().filter(ends).collect();
    let join = |cat: &str, k: usize, a: &Case, b: &Case| Case {
        id: format!("{cat}-{k:05}"),
        cat: cat.to_string(),
        typed: format!("{}{}", a.typed, b.typed),
        expected: format!("{}{}", a.expected, b.expected),
        before: None,
        cased: None,
    };
    let mut out = Vec::new();
    for (k, pair) in japanese.chunks(2).take(500).enumerate() {
        if let [a, b] = pair {
            out.push(join("multi-ja", k + 1, a, b));
        }
    }
    for (k, (a, b)) in japanese.iter().zip(&web).take(500).enumerate() {
        out.push(join("multi-ja-mixed", k + 1, a, b));
    }
    for (k, (a, b)) in web_ending
        .iter()
        .zip(japanese.iter().rev())
        .take(500)
        .enumerate()
    {
        out.push(join("multi-mixed-ja", k + 1, a, b));
    }
    out
}

/// Cases from readings with Latin words and digits kept as written. A
/// reading whose Japanese parts the IME does not type back is skipped.
fn mixed_cases(path: &str, n: usize) -> Result<Vec<Case>> {
    #[derive(Deserialize)]
    struct Line {
        reading: String,
    }
    let reader = BufReader::new(File::open(path).with_context(|| path.to_string())?);
    let mut written = Vec::new();
    let mut lower = Vec::new();
    let mut skipped = 0;
    for line in reader.lines() {
        if written.len() >= n {
            break;
        }
        let Ok(line) = serde_json::from_str::<Line>(&line?) else {
            continue;
        };
        let reading = line.reading;
        let Some(typed) = setsuna_core::char_forms::keys(&reading).ok() else {
            skipped += 1;
            continue;
        };
        let japanese_types_back = reading
            .split(is_kept)
            .filter(|run| !run.is_empty())
            .all(|run| {
                setsuna_core::char_forms::keys(run)
                    .ok()
                    .is_some_and(|r| type_line(&r, None, &Default::default()) == run)
            });
        if !japanese_types_back {
            skipped += 1;
            continue;
        }
        let fused = if fused_boundary(&reading) {
            "-fused"
        } else {
            ""
        };
        if typed.chars().any(|c| c.is_ascii_uppercase()) {
            lower.push(Case {
                id: format!("web-lower-{:05}", written.len() + 1),
                cat: format!("web-mixed-lower{fused}"),
                typed: typed.to_ascii_lowercase(),
                expected: reading.to_ascii_lowercase(),
                before: None,
                cased: Some(reading.clone()),
            });
        }
        written.push(Case {
            id: format!("web-{:05}", written.len() + 1),
            cat: format!("web-mixed{fused}"),
            typed,
            expected: reading,
            before: None,
            cased: None,
        });
    }
    eprintln!(
        "mixed: {} cases ({} lowercase), {skipped} skipped",
        written.len(),
        lower.len()
    );
    written.extend(lower);
    Ok(written)
}

/// Whether a Latin word's last letter and the romaji typed after it read as
/// a syllable together (a consonant before a vowel or `y`, a doubled
/// consonant, `sh` / `ch` / `th` …).
fn fused_boundary(reading: &str) -> bool {
    let chars: Vec<char> = reading.chars().collect();
    let vowel = |c: char| "aiueo".contains(c);
    for i in 1..chars.len() {
        if !chars[i - 1].is_ascii_alphabetic() || is_kept(chars[i]) {
            continue;
        }
        let rest: String = chars[i..].iter().take_while(|&&c| !is_kept(c)).collect();
        let Some(first) = setsuna_core::char_forms::keys(&rest)
            .ok()
            .and_then(|r| r.chars().next())
        else {
            continue;
        };
        let last = chars[i - 1].to_ascii_lowercase();
        if (!vowel(last) && (vowel(first) || first == 'y'))
            || (last == first && first.is_ascii_alphabetic())
            || ("sctdw".contains(last) && first == 'h')
        {
            return true;
        }
    }
    false
}

/// A character a mixed reading keeps as typed (Latin words, digits).
fn is_kept(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '+' | '-' | '\'')
}

/// What the IME commits for `typed` then Enter, given the text before the
/// caret. Keys go to the bridge as the frontends send them (Shift+letter as
/// uppercase, symbols through the default symbol map); a key the bridge
/// does not take reaches the app as typed.
fn type_line(
    typed: &str,
    before: Option<&str>,
    frontend: &setsuna_core::config::FrontendCfg,
) -> String {
    let symbols = &frontend.symbols;
    let mut bridge = new_bridge(frontend);
    if let Some(before) = before {
        bridge.set_app_context(Some(before));
    }
    let mut out = String::new();
    let collect = |out: &mut String, actions: Vec<Action>| {
        for action in actions {
            if let Action::Commit { text } = action {
                out.push_str(&text);
            }
        }
    };
    for c in typed.chars() {
        let outcome = match c {
            'A'..='Z' => bridge.handle_shifted_alpha(c),
            'a'..='z' | '0'..='9' | '-' => bridge.handle_char(c),
            ' ' => bridge.handle_space(),
            _ => {
                let kana = setsuna_core::config::SYMBOL_CHARS
                    .iter()
                    .find(|(_, ch)| *ch == c)
                    .and_then(|(name, _)| symbols.get(*name).cloned())
                    .unwrap_or_else(|| full_width(c).to_string());
                bridge.handle_punctuation(&kana)
            }
        };
        if !outcome.consumed {
            out.push(c);
        }
        collect(&mut out, outcome.actions);
    }
    collect(&mut out, bridge.handle_enter().actions);
    out
}

fn full_width(c: char) -> char {
    match c {
        '!'..='~' => char::from_u32(c as u32 - 0x21 + 0xff01).unwrap_or(c),
        _ => c,
    }
}

fn trace(typed: &str, before: Option<&str>, no_mixed: bool, model: Option<String>) {
    let mut cfg = setsuna_core::config::Config::load_with_install();
    if no_mixed {
        cfg.frontend.mixed_model = None;
    } else if model.is_some() {
        cfg.frontend.mixed_model = model;
    }
    let (tx, rx) = std::sync::mpsc::channel::<u64>();
    let notify: setsuna_core::engine_client::Notify = Box::new(move |id| {
        let _ = tx.send(id);
    });
    let client = setsuna_core::child_daemon::spawn_with_config(&cfg, notify);
    println!("engine: {}", client.is_some());
    let mut bridge = EngineBridge::with_frontend(client, &cfg.frontend);
    bridge.set_live_conversion(cfg.frontend.live_conversion.unwrap_or(true));
    bridge.set_app_context(before);
    let symbols = &cfg.frontend.symbols;
    let show = |label: &str, actions: &[Action]| {
        for a in actions {
            match a {
                Action::UpdatePreedit { text } => println!("{label:>6}  preedit {text}"),
                Action::Commit { text } => println!("{label:>6}  COMMIT  {text:?}"),
                Action::ShowCandidates { list, .. } => println!("{label:>6}  list    {list:?}"),
                _ => {}
            }
        }
    };
    let settle = |bridge: &mut EngineBridge, label: &str| {
        // the engine's answer(s) to this key
        while rx
            .recv_timeout(std::time::Duration::from_millis(400))
            .is_ok()
        {
            let actions = bridge.apply_async_result();
            show(&format!("{label}*"), &actions);
        }
    };
    for c in typed.chars() {
        let label = c.to_string();
        let outcome = match c {
            'A'..='Z' => bridge.handle_shifted_alpha(c),
            'a'..='z' | '0'..='9' | '-' => bridge.handle_char(c),
            ' ' => bridge.handle_space(),
            _ => {
                let kana = setsuna_core::config::SYMBOL_CHARS
                    .iter()
                    .find(|(_, ch)| *ch == c)
                    .and_then(|(name, _)| symbols.get(*name).cloned())
                    .unwrap_or_else(|| full_width(c).to_string());
                bridge.handle_punctuation(&kana)
            }
        };
        show(&label, &outcome.actions);
        settle(&mut bridge, &label);
    }
    let out = bridge.handle_enter();
    show("Enter", &out.actions);
}

fn live(cases: &[Case], frontend: &setsuna_core::config::FrontendCfg, show: usize) {
    let mut by_cat: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut shown = 0;
    for case in cases {
        if case.expected.chars().any(|c| c.is_ascii_alphabetic()) || case.typed.contains(' ') {
            continue;
        }
        let mut bridge = new_bridge(frontend);
        bridge.set_app_context(case.before.as_deref());
        let mut bad = None;
        for (k, c) in case.typed.char_indices() {
            let outcome = match c {
                'a'..='z' | '0'..='9' | '-' => bridge.handle_char(c),
                _ => {
                    let kana = setsuna_core::config::SYMBOL_CHARS
                        .iter()
                        .find(|(_, ch)| *ch == c)
                        .and_then(|(name, _)| frontend.symbols.get(*name).cloned())
                        .unwrap_or_else(|| full_width(c).to_string());
                    bridge.handle_punctuation(&kana)
                }
            };
            let preedit = outcome.actions.iter().rev().find_map(|a| match a {
                Action::UpdatePreedit { text } => Some(text.clone()),
                _ => None,
            });
            // Letters before the trailing romaji being typed.
            if let Some(p) = preedit {
                let body = p.trim_end_matches(|c: char| c.is_ascii_alphabetic());
                if body.chars().any(|c| c.is_ascii_alphabetic()) && bad.is_none() {
                    bad = Some(format!("{} → {p}", &case.typed[..k + c.len_utf8()]));
                }
            }
        }
        let e = by_cat.entry(case.cat.as_str()).or_default();
        e.1 += 1;
        match bad {
            None => e.0 += 1,
            Some(b) if shown < show => {
                println!("  [{}] {b}", case.cat);
                shown += 1;
            }
            Some(_) => {}
        }
    }
    for (cat, (p, t)) in &by_cat {
        println!(
            "{cat:<22} {p:>5}/{t:<5} {:>6.1}% shown as Japanese all along",
            100.0 * *p as f64 / *t as f64
        );
    }
    enter_keeps(cases, frontend, show);
}

/// Whether Enter commits what typing showed last: the preedit before Enter
/// but its trailing letters (romaji still being typed, or the English word
/// being typed) is how the commit starts, case aside. `zokudomax` showing
/// ぞくどまx and committing ぞくどmax does not (the shown ま went); かn
/// committing かん does.
fn enter_keeps(cases: &[Case], frontend: &setsuna_core::config::FrontendCfg, show: usize) {
    let mut by_cat: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut shown = 0;
    for case in cases {
        if case.typed.contains(' ') {
            continue;
        }
        let mut bridge = new_bridge(frontend);
        bridge.set_app_context(case.before.as_deref());
        let mut last = String::new();
        let mut committed = String::new();
        for c in case.typed.chars() {
            let outcome = match c {
                'A'..='Z' => bridge.handle_shifted_alpha(c),
                'a'..='z' | '0'..='9' | '-' => bridge.handle_char(c),
                _ => {
                    let kana = setsuna_core::config::SYMBOL_CHARS
                        .iter()
                        .find(|(_, ch)| *ch == c)
                        .and_then(|(name, _)| frontend.symbols.get(*name).cloned())
                        .unwrap_or_else(|| full_width(c).to_string());
                    bridge.handle_punctuation(&kana)
                }
            };
            for a in outcome.actions {
                match a {
                    Action::UpdatePreedit { text } => last = text,
                    Action::Commit { text } => {
                        committed.push_str(&text);
                        last.clear();
                    }
                    _ => {}
                }
            }
        }
        let shown_before = committed.clone() + &last;
        for a in bridge.handle_enter().actions {
            if let Action::Commit { text } = a {
                committed.push_str(&text);
            }
        }
        let body = shown_before.trim_end_matches(|c: char| c.is_ascii_alphabetic());
        let keeps = committed.to_lowercase().starts_with(&body.to_lowercase());
        let e = by_cat.entry(case.cat.as_str()).or_default();
        e.1 += 1;
        if keeps {
            e.0 += 1;
        } else if shown < show {
            println!(
                "  [{}] {}: {shown_before} → {committed}",
                case.cat, case.typed
            );
            shown += 1;
        }
    }
    let (mut p, mut t) = (0, 0);
    for (cat, (kp, kt)) in &by_cat {
        println!(
            "{cat:<22} {kp:>5}/{kt:<5} {:>6.1}% committed as shown",
            100.0 * *kp as f64 / *kt as f64
        );
        p += kp;
        t += kt;
    }
    println!(
        "{:<22} {p:>5}/{t:<5} {:>6.1}% committed as shown",
        "all",
        100.0 * p as f64 / t.max(1) as f64
    );
}

/// The language of each typed char as `expected` reads it: the letters of
/// each of its Latin runs, found in order, English; other letters Japanese;
/// the rest free.
fn mask_of(typed: &str, expected: &str) -> Vec<Option<mixed::Lang>> {
    let low: Vec<char> = typed.chars().map(|c| c.to_ascii_lowercase()).collect();
    let mut mask: Vec<Option<mixed::Lang>> = low
        .iter()
        .map(|c| c.is_ascii_alphabetic().then_some(mixed::Lang::Ja))
        .collect();
    let e: Vec<char> = expected.chars().map(|c| c.to_ascii_lowercase()).collect();
    let (mut at, mut i) = (0, 0);
    while i < e.len() {
        if !e[i].is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        let j = (i..e.len())
            .find(|&j| !e[j].is_ascii_alphabetic())
            .unwrap_or(e.len());
        let run = &e[i..j];
        let last = low.len().checked_sub(run.len());
        if let Some(k) = last.and_then(|last| (at..=last).find(|&k| low[k..k + run.len()] == *run))
        {
            mask[k..k + run.len()].fill(Some(mixed::Lang::En));
            at = k + run.len();
        }
        i = j;
    }
    mask
}

/// Every known Latin word (3 letters or more) inside a Japanese span of the
/// model's reading, read as English instead: its cost over the best, and
/// whether each reading is the expected one (case aside), as JSON lines, for
/// a rule that turns such words English to be weighed offline.
fn flips(
    model: &MixedModel,
    lexicon: Option<&setsuna_core::lexicon::Lexicon>,
    cases: &[Case],
    out: &str,
) -> Result<()> {
    let ja = |text: &str| {
        let n = text.chars().count();
        mixed::render(
            text,
            &[mixed::Span {
                lang: mixed::Lang::Ja,
                start: 0,
                end: n,
            }],
            true,
        )
    };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = cases.len().div_ceil(threads).max(1);
    let lines: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = cases
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    let mut cache: HashMap<String, f64> = HashMap::new();
                    let mut lex = |kana: &str| -> f64 {
                        match lexicon {
                            Some(l) if !kana.is_empty() => {
                                *cache.entry(kana.to_string()).or_insert_with(|| {
                                    l.convert(kana, 1).first().map_or(f64::NAN, |c| c.1 as f64)
                                })
                            }
                            _ => 0.0,
                        }
                    };
                    let mut lines = Vec::new();
                    for c in part {
                        let before = c.before.as_deref();
                        let chars: Vec<char> = c.typed.chars().collect();
                        let (free, cost) = model.segment_masked(&c.typed, before, true, None);
                        let want = c.expected.to_lowercase();
                        let ok = mixed::render(&c.typed, &free, true).to_lowercase() == want;
                        for span in free.iter().filter(|s| s.lang == mixed::Lang::Ja) {
                            for a in span.start..span.end {
                                for b in a + 3..=(a + 15).min(span.end) {
                                    let word: String = chars[a..b].iter().collect();
                                    if !word.chars().all(|c| c.is_ascii_alphabetic())
                                        || !model.knows(&word)
                                    {
                                        continue;
                                    }
                                    let kana = ja(&word);
                                    // with a lexicon: the words romaji reads wholly as kana only
                                    let span_text: String =
                                        chars[span.start..span.end].iter().collect();
                                    let left: String = chars[span.start..a].iter().collect();
                                    let right: String = chars[b..span.end].iter().collect();
                                    let (k_all, k_left, k_right) =
                                        (ja(&span_text), ja(&left), ja(&right));
                                    let all_kana = !kana.chars().any(|c| c.is_ascii_alphabetic())
                                        && k_all == format!("{k_left}{kana}{k_right}");
                                    if lexicon.is_some() && !all_kana {
                                        continue;
                                    }
                                    let mut mask = vec![None; chars.len()];
                                    mask[span.start..span.end].fill(Some(mixed::Lang::Ja));
                                    mask[a..b].fill(Some(mixed::Lang::En));
                                    let (flipped, fcost) =
                                        model.segment_masked(&c.typed, before, true, Some(&mask));
                                    let ok2 = mixed::render(&c.typed, &flipped, true)
                                        .to_lowercase()
                                        == want;
                                    let mut line = serde_json::json!({
                                        "id": c.id, "cat": c.cat, "word": word, "kana": kana,
                                        "gap": fcost - cost, "ok": ok, "ok2": ok2,
                                        "freq": model.frequency(&word),
                                    });
                                    if lexicon.is_some() {
                                        let extra = serde_json::json!({
                                            "k_all": k_all, "k_left": k_left, "k_right": k_right,
                                            "lex_all": lex(&k_all), "lex_left": lex(&k_left),
                                            "lex_right": lex(&k_right), "lex_word": lex(&kana),
                                        });
                                        for (k, v) in extra.as_object().unwrap() {
                                            line[k] = v.clone();
                                        }
                                    }
                                    lines.push(line.to_string());
                                }
                            }
                        }
                    }
                    lines
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    let mut w = BufWriter::new(File::create(out)?);
    for line in lines {
        writeln!(w, "{line}")?;
    }
    w.flush()?;
    Ok(())
}

/// The cases the model reads otherwise than expected (case aside), each with
/// the cost of its expected reading over the model's best (the gap), as
/// `segment` scores them: how far each is from being read right.
fn gap(model: &MixedModel, cases: &[Case], show: usize) {
    let mut gaps = Vec::new();
    for c in cases {
        let before = c.before.as_deref();
        let (free, cost) = model.segment_masked(&c.typed, before, true, None);
        let got = mixed::render(&c.typed, &free, true);
        if got.to_lowercase() == c.expected.to_lowercase() {
            continue;
        }
        let mask = mask_of(&c.typed, &c.expected);
        let (forced, fcost) = model.segment_masked(&c.typed, before, true, Some(&mask));
        let want = mixed::render(&c.typed, &forced, true);
        gaps.push((fcost - cost, c, got, want));
    }
    gaps.sort_by(|a, b| a.0.total_cmp(&b.0));
    let bins = [1.0, 2.0, 5.0, 10.0, 20.0, f64::INFINITY];
    println!(
        "{} read otherwise; gap of the expected reading:",
        gaps.len()
    );
    let mut lo = f64::NEG_INFINITY;
    for hi in bins {
        let n = gaps.iter().filter(|g| g.0 > lo && g.0 <= hi).count();
        println!("  ({lo:>5}, {hi:>5}]  {n}");
        lo = hi;
    }
    for (g, c, got, want) in gaps.iter().take(show) {
        println!(
            "{g:7.2} [{}] {}
        got  {got}
        want {want}",
            c.cat, c.typed
        );
    }
}

fn load_model(dir: &str, args: &[String]) -> Result<MixedModel> {
    let mut model = MixedModel::load(std::path::Path::new(dir))?;
    for (i, a) in args.iter().enumerate() {
        if a == "--names" {
            let path = args.get(i + 1).map_or("", String::as_str);
            model.add_names(&std::fs::read_to_string(path).with_context(|| path.to_string())?);
        }
        if a == "--param" {
            model.set_param(args.get(i + 1).map_or("", String::as_str))?;
        }
    }
    Ok(model)
}

/// The tuning objective of `model` on `cases` (see the module docs).
fn objective(model: &MixedModel, cases: &[Case], typo_weight: f64) -> f64 {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = cases.len().div_ceil(threads).max(1);
    let mut by_cat: HashMap<String, (usize, usize)> = HashMap::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = cases
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    let mut counts: HashMap<String, (usize, usize)> = HashMap::new();
                    for c in part {
                        let ok =
                            crate::score::exact(c, &shown(model, &c.typed, c.before.as_deref()));
                        let e = counts.entry(c.cat.clone()).or_default();
                        e.0 += ok as usize;
                        e.1 += 1;
                    }
                    counts
                })
            })
            .collect();
        for handle in handles {
            for (cat, (p, t)) in handle.join().expect("worker panicked") {
                let e = by_cat.entry(cat).or_default();
                e.0 += p;
                e.1 += t;
            }
        }
    });
    let acc = |cat: &str| {
        by_cat
            .get(cat)
            .map_or(1.0, |&(p, t)| p as f64 / t.max(1) as f64)
    };
    let mixed = [
        "web-mixed",
        "web-mixed-lower",
        "web-mixed-oov",
        "web-mixed-lower-oov",
        "multi-ja-mixed",
        "multi-mixed-ja",
    ];
    let japanese = ["corpus-ja", "multi-ja"];
    mixed.iter().map(|c| acc(c)).sum::<f64>() / mixed.len() as f64
        - 10.0 * japanese.iter().map(|c| 1.0 - acc(c)).sum::<f64>()
        - typo_weight * (1.0 - acc("typo-ja"))
}

/// Coordinate search: each parameter scaled up and down in turn, a change
/// kept when it raises the objective; the step halves when a round keeps
/// none.
fn tune(model: &mut MixedModel, cases: &[Case], fixed: &[&str], typo_weight: f64) {
    let mut best = objective(model, cases, typo_weight);
    eprintln!("start {best:.4}");
    let mut step = 0.4;
    for round in 0..8 {
        let mut improved = false;
        for name in PARAMS.into_iter().filter(|n| !fixed.contains(n)) {
            for dir in [1.0, -1.0] {
                let old = *model.param(name).expect("known name");
                let new = if matches!(name, "known" | "ja_text") {
                    // a weight in (0, 1): a step in log-odds
                    let logit = (old / (1.0 - old)).ln() + dir * step * 4.0;
                    1.0 / (1.0 + (-logit).exp())
                } else {
                    old * (1.0 + step).powf(dir)
                };
                *model.param(name).expect("known name") = new;
                let score = objective(model, cases, typo_weight);
                if score > best + 1e-9 {
                    eprintln!("round {round}: {name} {old:.4} -> {new:.4}: {score:.4}");
                    best = score;
                    improved = true;
                    break;
                }
                *model.param(name).expect("known name") = old;
            }
        }
        if !improved {
            step /= 2.0;
            if step < 0.05 {
                break;
            }
        }
    }
    eprintln!("best {best:.4}");
}

fn score(
    cases: &[Case],
    predictions: &[Prediction],
    show: usize,
    out: &mut impl Write,
) -> std::io::Result<()> {
    let actual: BTreeMap<String, String> = predictions
        .iter()
        .map(|p| (p.id.clone(), p.actual.clone()))
        .collect();
    let tally = crate::score::tally(cases, &actual);
    let mut failures: Vec<String> = Vec::new();
    for case in cases {
        let Some(got) = actual.get(&case.id) else {
            continue;
        };
        if !crate::score::exact(case, got) {
            let before = case
                .before
                .as_deref()
                .map_or(String::new(), |b| format!("「{b}」+ "));
            failures.push(format!(
                "[{}] {before}{} → {got} (expected {})",
                case.cat,
                case.typed,
                case.truth()
            ));
        }
    }
    writeln!(out, "{:<22} {:>11} {:>7}  ignoring case", "", "", "")?;
    let pct = |p: usize, t: usize| 100.0 * p as f64 / t.max(1) as f64;
    let all = crate::score::Tally::default();
    let all = tally.get("all").unwrap_or(&all);
    let cats = tally.iter().filter(|(cat, _)| *cat != "all");
    for (cat, t) in cats.chain([(&"all".to_string(), all)]) {
        writeln!(
            out,
            "{cat:<22} {:>5}/{:<5} {:>6.1}%  {:>6.1}%",
            t.exact,
            t.n,
            pct(t.exact, t.n),
            pct(t.right, t.n)
        )?;
    }
    let missing = cases.len().saturating_sub(all.n);
    if missing > 0 {
        writeln!(out, "{missing} cases have no prediction")?;
    }
    for failure in failures.iter().take(show) {
        writeln!(out, "  {failure}")?;
    }
    if failures.len() > show {
        writeln!(out, "  … {} more", failures.len() - show)?;
    }
    Ok(())
}

fn read_jsonl<T: for<'de> Deserialize<'de>>(path: &str) -> Result<Vec<T>> {
    let reader = BufReader::new(File::open(path).with_context(|| path.to_string())?);
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if !line.trim().is_empty() {
            out.push(serde_json::from_str(&line).with_context(|| line.clone())?);
        }
    }
    Ok(out)
}

fn write_jsonl<T: Serialize>(path: &str, items: &[T]) -> Result<()> {
    if let Some(dir) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut w = BufWriter::new(File::create(path).with_context(|| path.to_string())?);
    for item in items {
        serde_json::to_writer(&mut w, item)?;
        w.write_all(b"\n")?;
    }
    w.flush().with_context(|| path.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FAILING: &[&str] = &[
        "amazondekatta",
        "win11nikoushin",
        "setsuna-enginetomeltype",
        "meltypewotsukau",
        "meltypenohikaku",
        "zylqanosettei",
        "gplv3noraisensu",
        "sudachipydebunkatsu",
    ];

    fn case(id: &str, cat: &str, typed: &str, expected: &str) -> Case {
        Case {
            id: id.to_string(),
            cat: cat.to_string(),
            typed: typed.to_string(),
            expected: expected.to_string(),
            before: None,
            cased: None,
        }
    }

    struct Dir(std::path::PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "setsuna-bench-mixed-{name}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Dir(p)
        }

        fn path(&self, name: &str) -> String {
            self.0.join(name).to_string_lossy().into_owned()
        }

        fn write(&self, name: &str, text: &str) -> String {
            let p = self.path(name);
            std::fs::write(&p, text).unwrap();
            p
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    type Key = (
        String,
        String,
        String,
        String,
        Option<String>,
        Option<String>,
    );

    fn keys(cases: &[Case]) -> Vec<Key> {
        cases
            .iter()
            .map(|c| {
                (
                    c.id.clone(),
                    c.cat.clone(),
                    c.typed.clone(),
                    c.expected.clone(),
                    c.before.clone(),
                    c.cased.clone(),
                )
            })
            .collect()
    }

    fn run(args: &[&str]) -> Result<()> {
        setsuna_core::config::disable_cache();
        main(args.iter().map(|s| s.to_string()).collect())
    }

    fn model_dir() -> String {
        setsuna_core::config::disable_cache();
        concat!(env!("CARGO_MANIFEST_DIR"), "/../ime-core/data/mixed").to_string()
    }

    fn readings(lines: &[&str]) -> String {
        lines
            .iter()
            .map(|r| serde_json::json!({ "reading": r }).to_string() + "\n")
            .collect()
    }

    #[test]
    fn neighbouring_keys_are_neighbours_both_ways() {
        for a in 'a'..='z' {
            let n = neighbours(a);
            assert!(!n.is_empty(), "{a}");
            assert!(!n.contains(a), "{a}");
            for b in n.chars() {
                assert!(b.is_ascii_lowercase(), "{a}: {b}");
                assert!(neighbours(b).contains(a), "{a} -> {b} but not back");
            }
        }
        for c in ['A', '1', '-', 'あ', ' '] {
            assert_eq!(neighbours(c), "");
        }
    }

    fn one_slip(from: &str, to: &str) -> bool {
        let a: Vec<char> = from.chars().collect();
        let b: Vec<char> = to.chars().collect();
        let near = |x: char, y: char| neighbours(x).contains(y);
        if b.len() + 1 == a.len() {
            return (0..a.len())
                .any(|i| a[i].is_ascii_lowercase() && a[..i] == b[..i] && a[i + 1..] == b[i..]);
        }
        if b.len() == a.len() + 1 {
            return (0..a.len())
                .any(|i| a[..=i] == b[..=i] && a[i + 1..] == b[i + 2..] && near(a[i], b[i + 1]));
        }
        if a.len() != b.len() {
            return false;
        }
        let diff: Vec<usize> = (0..a.len()).filter(|&i| a[i] != b[i]).collect();
        match diff[..] {
            [i] => near(a[i], b[i]),
            [i, j] => j == i + 1 && a[i] == b[j] && a[j] == b[i],
            _ => false,
        }
    }

    #[test]
    fn typo_cases_slip_one_key_of_each_japanese_case() {
        let mut before = case(
            "corpus-00002",
            "corpus-ja",
            "kyouhaiitenkidesu.",
            "きょうはいいてんきです。",
        );
        before.before = Some("前の文".to_string());
        let cases = vec![
            case(
                "corpus-00001",
                "corpus-ja",
                "watashihagakuseidesu.",
                "わたしはがくせいです。",
            ),
            before,
            case(
                "multi-ja-00001",
                "multi-ja",
                "arigatou.sayounara.",
                "ありがとう。さようなら。",
            ),
            case("web-00001", "web-mixed", "rustdekaku", "rustでかく"),
            case("corpus-00003", "corpus-ja", "a1", "あ1"),
        ];
        let mut kinds = std::collections::BTreeSet::new();
        for seed in 0..60 {
            let typos = typo_cases(&cases, seed);
            assert_eq!(keys(&typos), keys(&typo_cases(&cases, seed)));
            for t in &typos {
                let from = cases
                    .iter()
                    .find(|c| t.id == format!("typo-{}", c.id))
                    .unwrap();
                assert!(
                    matches!(from.cat.as_str(), "corpus-ja" | "multi-ja"),
                    "{}",
                    t.id
                );
                assert_ne!(from.id, "corpus-00003");
                assert_eq!(t.cat, "typo-ja");
                assert_eq!(t.before, from.before);
                assert_eq!(t.cased, None);
                assert!(
                    one_slip(&from.typed, &t.typed),
                    "{} -> {}",
                    from.typed,
                    t.typed
                );
                let n = t.typed.chars().count();
                let ja = mixed::Span {
                    lang: mixed::Lang::Ja,
                    start: 0,
                    end: n,
                };
                assert_eq!(t.expected, mixed::render(&t.typed, &[ja], true));
                kinds.insert(t.typed.chars().count() as i64 - from.typed.chars().count() as i64);
            }
        }
        assert_eq!(kinds.into_iter().collect::<Vec<_>>(), [-1, 0, 1]);
        assert_eq!(keys(&typo_cases(&cases, 0)), keys(&typo_cases(&cases, 1)));
    }

    #[test]
    fn hand_made_cases_are_numbered_by_their_line() {
        let cases = hand_made().unwrap();
        let lines: Vec<&str> = HAND_MADE.lines().collect();
        for c in &cases {
            let n: usize = c.id.strip_prefix("hand-").unwrap().parse().unwrap();
            let cols: Vec<&str> = lines[n - 1].split('\t').collect();
            assert_eq!(c.cat, cols[0]);
            assert_eq!(c.typed, cols[1]);
            assert_eq!(c.expected, cols[2]);
            assert_eq!(
                c.before.as_deref(),
                cols.get(3).map(|b| b.replace('␣', " ")).as_deref()
            );
            assert!(!c.before.as_deref().unwrap_or("").contains('␣'));
        }
        assert!(cases
            .iter()
            .any(|c| c.before.as_deref().is_some_and(|b| b.ends_with(' '))));
        let ids: std::collections::BTreeSet<&str> = cases.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids.len(), cases.len());
    }

    #[test]
    fn tag_oov_moves_web_cases_with_an_unknown_latin_word() {
        let mut cases = vec![
            case("1", "web-mixed", "Rustdekaku", "Rustで書く"),
            case("2", "web-mixed", "Zigdekaku", "Zigで書く"),
            case("3", "web-mixed", "Xde", "Xで"),
            case("4", "web-mixed", "GitHubtoRust", "GitHubとRust"),
            case("5", "web-mixed-fused", "Zigno", "Zigの"),
            case("6", "web-mixed-lower", "zigdekaku", "zigで書く"),
            case("7", "web-mixed", "C++toRust", "C++とRust"),
        ];
        tag_oov(&mut cases, "rust\t3\ngithub\t2\n\n");
        let cats: Vec<&str> = cases.iter().map(|c| c.cat.as_str()).collect();
        assert_eq!(
            cats,
            [
                "web-mixed",
                "web-mixed-oov",
                "web-mixed",
                "web-mixed",
                "web-mixed-fused",
                "web-mixed-lower-oov",
                "web-mixed",
            ]
        );
    }

    #[test]
    fn multi_cases_join_two_sentences_in_one_composition() {
        let corpus = vec![
            case("c1", "corpus-ja", "a.", "あ。"),
            case("c2", "corpus-ja", "i.", "い。"),
            case("c3", "corpus-ja", "u", "う"),
            case("c4", "corpus-ja", "e.", "え。"),
        ];
        let mixed = vec![
            case("w1", "web-mixed", "Rustda.", "Rustだ。"),
            case("w2", "web-mixed", "Goda", "Goだ"),
            case("w3", "web-mixed-lower", "goda.", "goだ。"),
        ];
        let got: Vec<(String, String, String, String)> = multi_cases(&corpus, &mixed)
            .into_iter()
            .map(|c| (c.id, c.cat, c.typed, c.expected))
            .collect();
        let want = [
            ("multi-ja-00001", "multi-ja", "a.i.", "あ。い。"),
            (
                "multi-ja-mixed-00001",
                "multi-ja-mixed",
                "a.Rustda.",
                "あ。Rustだ。",
            ),
            (
                "multi-ja-mixed-00002",
                "multi-ja-mixed",
                "i.Goda",
                "い。Goだ",
            ),
            (
                "multi-mixed-ja-00001",
                "multi-mixed-ja",
                "Rustda.e.",
                "Rustだ。え。",
            ),
        ]
        .map(|(a, b, c, d)| (a.to_string(), b.to_string(), c.to_string(), d.to_string()));
        assert_eq!(got, want);
        assert!(multi_cases(&[], &mixed).is_empty());
    }

    #[test]
    fn fused_boundary_finds_a_latin_word_running_into_the_romaji_after_it() {
        for (reading, fused) in [
            ("5sは", true),
            ("Japanの", true),
            ("Gitや", true),
            ("Macは", true),
            ("Rustあ", true),
            ("Japanで", false),
            ("Appleを", false),
            ("Rustで", false),
            ("Linuxの", false),
            ("1つ", false),
            ("ぼくのPC", false),
            ("ねこ", false),
        ] {
            assert_eq!(fused_boundary(reading), fused, "{reading}");
        }
    }

    #[test]
    fn is_kept_and_full_width_take_the_keys_a_mixed_reading_keeps_as_typed() {
        for c in ['a', 'Z', '0', '9', '.', '+', '-', '\''] {
            assert!(is_kept(c), "{c}");
        }
        for c in ['あ', '、', ' ', '!', '_', 'Ａ'] {
            assert!(!is_kept(c), "{c}");
        }
        assert_eq!(full_width('!'), '！');
        assert_eq!(full_width('A'), 'Ａ');
        assert_eq!(full_width('~'), '～');
        assert_eq!(full_width('?'), '？');
        for c in ['\t', ' ', '\u{7f}', 'あ', '\0'] {
            assert_eq!(full_width(c), c);
        }
    }

    #[test]
    fn mask_of_marks_the_letters_of_each_latin_run_english_in_order() {
        use mixed::Lang::{En, Ja};
        assert_eq!(
            mask_of("Rustdekaku", "Rustで書く"),
            [vec![Some(En); 4], vec![Some(Ja); 6]].concat()
        );
        assert_eq!(
            mask_of("githubtogit", "GitHubとgit"),
            [vec![Some(En); 6], vec![Some(Ja); 2], vec![Some(En); 3]].concat()
        );
        assert_eq!(
            mask_of("kyou1ji", "今日1時"),
            [vec![Some(Ja); 4], vec![None], vec![Some(Ja); 2]].concat()
        );
        assert_eq!(mask_of("neko", "Cat"), vec![Some(Ja); 4]);
        assert_eq!(mask_of("", "Go"), Vec::<Option<mixed::Lang>>::new());
        assert_eq!(mask_of("go", "Golang"), vec![Some(Ja); 2]);
        assert_eq!(
            mask_of("rustgo", "Rust Golang"),
            [vec![Some(En); 4], vec![Some(Ja); 2]].concat()
        );
    }

    #[test]
    fn jsonl_round_trips_cases_skipping_blank_lines() {
        let d = Dir::new("jsonl");
        let mut with_before = case("2", "context", "sushi", "sushi");
        with_before.before = Some("I love ".to_string());
        with_before.cased = Some("Sushi".to_string());
        let cases = vec![
            case("1", "web-mixed", "Rustdekaku", "Rustで書く"),
            with_before,
        ];
        let path = d.path("deep/er/cases.jsonl");
        write_jsonl(&path, &cases).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.lines().next().unwrap().contains("before"));
        assert!(!text.lines().next().unwrap().contains("cased"));
        std::fs::write(&path, text.replace('\n', "\n\n  \n")).unwrap();
        let back: Vec<Case> = read_jsonl(&path).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[1].before.as_deref(), Some("I love "));
        assert_eq!(back[1].truth(), "Sushi");
        assert_eq!(back[0].truth(), "Rustで書く");
        std::fs::write(&path, "{\"id\": \"x\"}\n").unwrap();
        let err = format!("{:#}", read_jsonl::<Case>(&path).unwrap_err());
        assert!(err.starts_with("{\"id\": \"x\"}"), "{err}");
        assert!(read_jsonl::<Case>(&d.path("missing.jsonl")).is_err());
    }

    #[test]
    fn the_command_line_wants_a_known_subcommand_and_its_flags() {
        let err = run(&["nothing"]).unwrap_err().to_string();
        assert!(err.starts_with("usage: setsuna-bench mixed"), "{err}");
        assert!(run(&[]).is_err());
        let err = run(&["prepare"]).unwrap_err().to_string();
        assert_eq!(err, "--out is required");
        let err = run(&["score", "--cases"]).unwrap_err().to_string();
        assert_eq!(err, "--cases is required");
        let err = run(&["prepare", "--name-case", "loud"])
            .unwrap_err()
            .to_string();
        assert_eq!(err, "--name-case loud: acronyms, proper or off");
    }

    #[test]
    fn prepare_writes_the_hand_made_corpus_mixed_and_multi_cases() {
        let d = Dir::new("prepare");
        let corpus = d.write(
            "corpus.jsonl",
            &(readings(&[
                "あ",
                "きょうはいいてんきです。",
                "漢字です",
                "あしたはあめです。",
            ]) + "not json\n"
                + &readings(&["さようならまたあした。"])),
        );
        let mixed = d.write(
            "mixed.jsonl",
            &readings(&["Rustでかく。", "Japanのひと", "zigでかく", "漢字とRust"]),
        );
        let vocab = d.write("latin.tsv", "rust\t1\njapan\t1\n");
        let out = d.path("cases.jsonl");
        run(&[
            "prepare",
            "--corpus",
            &corpus,
            "--corpus-n",
            "2",
            "--mixed",
            &mixed,
            "--vocab",
            &vocab,
            "--out",
            &out,
        ])
        .unwrap();
        let cases: Vec<Case> = read_jsonl(&out).unwrap();
        let hand = hand_made().unwrap().len();
        let rest: Vec<(&str, &str, &str, &str, Option<&str>)> = cases[hand..]
            .iter()
            .map(|c| {
                (
                    c.id.as_str(),
                    c.cat.as_str(),
                    c.typed.as_str(),
                    c.expected.as_str(),
                    c.cased.as_deref(),
                )
            })
            .collect();
        assert_eq!(
            rest,
            [
                (
                    "corpus-00001",
                    "corpus-ja",
                    "kyouhaiitenkidesu.",
                    "きょうはいいてんきです。",
                    None
                ),
                (
                    "corpus-00002",
                    "corpus-ja",
                    "ashitahaamedesu.",
                    "あしたはあめです。",
                    None
                ),
                (
                    "web-00001",
                    "web-mixed",
                    "Rustdekaku.",
                    "Rustでかく。",
                    None
                ),
                (
                    "web-00002",
                    "web-mixed-fused",
                    "Japannohito",
                    "Japanのひと",
                    None
                ),
                ("web-00003", "web-mixed-oov", "zigdekaku", "zigでかく", None),
                (
                    "web-lower-00001",
                    "web-mixed-lower",
                    "rustdekaku.",
                    "rustでかく。",
                    Some("Rustでかく。")
                ),
                (
                    "web-lower-00002",
                    "web-mixed-lower-fused",
                    "japannohito",
                    "japanのひと",
                    Some("Japanのひと")
                ),
                (
                    "multi-ja-00001",
                    "multi-ja",
                    "kyouhaiitenkidesu.ashitahaamedesu.",
                    "きょうはいいてんきです。あしたはあめです。",
                    None
                ),
                (
                    "multi-ja-mixed-00001",
                    "multi-ja-mixed",
                    "kyouhaiitenkidesu.Rustdekaku.",
                    "きょうはいいてんきです。Rustでかく。",
                    None
                ),
                (
                    "multi-mixed-ja-00001",
                    "multi-mixed-ja",
                    "Rustdekaku.ashitahaamedesu.",
                    "Rustでかく。あしたはあめです。",
                    None
                ),
            ]
        );
        assert!(run(&["prepare", "--corpus", &d.path("none.jsonl"), "--out", &out]).is_err());
        assert!(run(&[
            "prepare",
            "--corpus",
            &corpus,
            "--corpus-n",
            "two",
            "--out",
            &out
        ])
        .is_err());
    }

    #[test]
    fn run_and_score_type_the_cases_with_and_without_the_mixed_model() {
        let d = Dir::new("run");
        let mut ctx = case("c-2", "context", "sushi", "sushi");
        ctx.before = Some("I love ".to_string());
        let cases = vec![
            case(
                "c-1",
                "corpus-ja",
                "kyouhaiitenkidesu.",
                "きょうはいいてんきです。",
            ),
            ctx,
            case("c-3", "web-mixed", "Rustdekaku", "Rustでかく"),
        ];
        let path = d.path("cases.jsonl");
        write_jsonl(&path, &cases).unwrap();
        let plain = d.path("plain.jsonl");
        run(&["run", "--cases", &path, "--out", &plain]).unwrap();
        let p: Vec<Prediction> = read_jsonl(&plain).unwrap();
        assert_eq!(
            p.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(),
            ["c-1", "c-2", "c-3"]
        );
        assert_eq!(p[0].actual, "きょうはいいてんきです。");
        let model = d.path("model.jsonl");
        run(&[
            "run",
            "--cases",
            &path,
            "--model",
            &model_dir(),
            "--out",
            &model,
        ])
        .unwrap();
        let m: Vec<Prediction> = read_jsonl(&model).unwrap();
        assert_eq!(m[0].actual, "きょうはいいてんきです。");
        assert_eq!(m[2].actual, "Rustでかく");
        let bridge = d.path("bridge.jsonl");
        run(&[
            "run",
            "--cases",
            &path,
            "--model",
            &model_dir(),
            "--bridge",
            "--out",
            &bridge,
        ])
        .unwrap();
        let b: Vec<Prediction> = read_jsonl(&bridge).unwrap();
        assert_eq!(b[0].actual, "きょうはいいてんきです。");
        assert_eq!(b[1].actual, "sushi");
        assert_eq!(b[2].actual, "Rustでかく");
        let err = run(&["run", "--cases", &path, "--bridge", "--out", &bridge]).unwrap_err();
        assert_eq!(err.to_string(), "--model is required");
        write_jsonl(&model, &m[..2]).unwrap();
        run(&[
            "score",
            "--cases",
            &path,
            "--predictions",
            &model,
            "--show",
            "0",
        ])
        .unwrap();
        run(&["score", "--cases", &path, "--predictions", &plain]).unwrap();
    }

    #[test]
    fn score_counts_each_category_with_and_without_case_and_lists_failures() {
        let mut cased = case("c-3", "web-mixed-lower", "rustdekaku", "rustでかく");
        cased.cased = Some("Rustでかく".to_string());
        let mut ctx = case("c-4", "context", "sushi", "sushi");
        ctx.before = Some("I love ".to_string());
        let cases = vec![
            case("c-1", "corpus-ja", "kyouha", "きょうは"),
            case("c-2", "corpus-ja", "ashita", "あした"),
            cased,
            ctx,
            case("c-5", "all", "a", "あ"),
        ];
        let predictions: Vec<Prediction> = [
            ("c-1", "きょうは"),
            ("c-2", "明日"),
            ("c-3", "rustでかく"),
            ("c-4", "すし"),
            ("c-5", "あ"),
        ]
        .into_iter()
        .map(|(id, actual)| Prediction {
            id: id.to_string(),
            actual: actual.to_string(),
        })
        .collect();
        let mut out = Vec::new();
        score(&cases, &predictions, 1, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let line = |cat: &str| {
            text.lines()
                .find(|l| l.split_whitespace().next() == Some(cat))
                .unwrap_or_else(|| panic!("{cat} not in {text}"))
                .split_whitespace()
                .collect::<Vec<_>>()
        };
        assert_eq!(line("corpus-ja")[1..], ["1/2", "50.0%", "50.0%"]);
        assert_eq!(line("web-mixed-lower")[1..], ["0/1", "0.0%", "100.0%"]);
        assert_eq!(line("context")[1..], ["0/1", "0.0%", "0.0%"]);
        assert_eq!(line("all")[1..], ["2/5", "40.0%", "60.0%"]);
        assert!(
            text.contains("  [corpus-ja] ashita → 明日 (expected あした)"),
            "{text}"
        );
        assert!(text.contains("  … 2 more"), "{text}");
        assert!(!text.contains("have no prediction"), "{text}");
        let mut out = Vec::new();
        score(&cases, &predictions[..3], 5, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("2 cases have no prediction"), "{text}");
        assert!(!text.contains("「I love 」+"), "{text}");
        let mut out = Vec::new();
        score(&cases, &predictions, 9, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.contains("  [context] 「I love 」+ sushi → すし (expected sushi)"),
            "{text}"
        );
    }

    #[test]
    fn typos_writes_a_slip_of_each_japanese_case() {
        let d = Dir::new("typos");
        let cases = vec![
            case(
                "c-1",
                "corpus-ja",
                "kyouhaiitenkidesu.",
                "きょうはいいてんきです。",
            ),
            case("c-2", "web-mixed", "Rustdekaku", "Rustでかく"),
        ];
        let path = d.path("cases.jsonl");
        write_jsonl(&path, &cases).unwrap();
        let out = d.path("typos.jsonl");
        run(&["typos", "--cases", &path, "--seed", "5", "--out", &out]).unwrap();
        let typos: Vec<Case> = read_jsonl(&out).unwrap();
        assert_eq!(keys(&typos), keys(&typo_cases(&cases, 5)));
        assert_eq!(typos.len(), 1);
        assert_eq!(typos[0].id, "typo-c-1");
    }

    #[test]
    fn gap_flips_and_live_read_the_cases_with_the_shipped_model() {
        let d = Dir::new("model");
        let cases = vec![
            case(
                "c-1",
                "corpus-ja",
                "kyouhaiitenkidesu.",
                "きょうはいいてんきです。",
            ),
            case("c-2", "web-mixed", "Rustdekaku", "Rustでかく"),
            case("c-3", "web-mixed", "sushidekaku", "sushiでかく"),
            case(
                "c-4",
                "corpus-ja",
                "kanojohapenwomotsu",
                "かのじょはぺんをもつ",
            ),
        ];
        let path = d.path("cases.jsonl");
        write_jsonl(&path, &cases).unwrap();
        run(&[
            "gap",
            "--cases",
            &path,
            "--model",
            &model_dir(),
            "--show",
            "5",
        ])
        .unwrap();
        run(&[
            "live",
            "--cases",
            &path,
            "--model",
            &model_dir(),
            "--show",
            "5",
        ])
        .unwrap();
        let out = d.path("flips.jsonl");
        run(&[
            "flips",
            "--cases",
            &path,
            "--model",
            &model_dir(),
            "--out",
            &out,
        ])
        .unwrap();
        let text = std::fs::read_to_string(&out).unwrap();
        assert!(text.lines().count() > 0, "no flips written");
        for line in text.lines() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            let word = v["word"].as_str().unwrap();
            assert!(
                word.len() >= 3 && word.chars().all(|c| c.is_ascii_alphabetic()),
                "{line}"
            );
            assert!(v["gap"].as_f64().is_some(), "{line}");
            assert!(v["ok"].is_boolean() && v["ok2"].is_boolean(), "{line}");
            let case = cases.iter().find(|c| c.id == v["id"]).unwrap();
            assert!(case.typed.contains(word), "{line}");
        }
        let err = run(&["gap", "--cases", &path, "--model", &d.path("none")]);
        assert!(err.is_err());
    }

    #[test]
    fn load_model_takes_names_and_params_from_the_command_line() {
        let d = Dir::new("load");
        let names = d.write("names.tsv", "Zylqa\t1\n");
        let args: Vec<String> = ["--names", names.as_str()]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(!load_model(&model_dir(), &[]).unwrap().knows("Zylqa"));
        let model = load_model(&model_dir(), &args).unwrap();
        assert!(model.knows("zylqa"));
        let bad: Vec<String> = ["--param", "no_such_param=1"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(load_model(&model_dir(), &bad).is_err());
        let missing: Vec<String> = ["--names", &d.path("none.tsv")]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(load_model(&model_dir(), &missing).is_err());
    }

    #[test]
    fn hand_made_cases_commit_as_expected_with_the_shipped_model() {
        setsuna_core::config::disable_cache();
        let frontend = setsuna_core::config::FrontendCfg {
            mixed_model: Some(
                concat!(env!("CARGO_MANIFEST_DIR"), "/../ime-core/data/mixed").to_string(),
            ),
            ..Default::default()
        };
        let cases = hand_made().unwrap();
        assert_eq!(cases.len(), 267);
        let failed: Vec<String> = cases
            .iter()
            .filter(|c| !FAILING.contains(&c.typed.as_str()))
            .filter_map(|c| {
                let got = type_line(&c.typed, c.before.as_deref(), &frontend);
                (!crate::score::exact(c, &got))
                    .then(|| format!("[{}] {} -> {got} ({})", c.cat, c.typed, c.truth()))
            })
            .collect();
        assert!(failed.is_empty(), "{failed:#?}");
    }
}
