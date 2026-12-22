//! setsuna-bench: the IME benchmark (`sets/`): `check` the sets, type them
//! into the IME session (`harness`), or through a Windows input method in a
//! real text field (`tsf`), `score` / `report` the runs, or run the mixed
//! Japanese / English input bench (`mixed`).

mod harness;
mod mixed;
mod score;
mod set;
#[cfg(windows)]
mod tsf;

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(about = "Benchmark of the IME as a whole")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// The keys typed for a reading.
    Keys { reading: String },
    /// Check the sets: every row typeable, ids unique; with --analyze, the
    /// analyzer's reading of each answer against the row's reading.
    Check {
        #[arg(long, default_value = "crates/bench/sets/v1")]
        sets: PathBuf,
        #[arg(long)]
        analyze: bool,
    },
    /// Type the sets into the IME session (no desktop needed).
    Harness {
        #[arg(long, default_value = "crates/bench/sets/v1")]
        sets: PathBuf,
        /// JSONL of the outputs, one row a line.
        #[arg(long)]
        out: PathBuf,
        /// Only these categories (comma-separated).
        #[arg(long, value_delimiter = ',')]
        only: Vec<String>,
        #[arg(long)]
        no_lexicon: bool,
        /// Keep the context of the rows before, as a field TSF cannot read.
        #[arg(long)]
        carry: bool,
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Settings from this file instead of the user's config.toml
        #[arg(long)]
        config: Option<PathBuf>,
        /// Keys this far apart; 0: one after another without waiting.
        #[arg(long, default_value_t = 0)]
        key_ms: u64,
        #[arg(long, default_value_t = 100)]
        quiet_ms: u64,
        /// Enter at the earliest this long after Space.
        #[arg(long, default_value_t = 500)]
        look_ms: u64,
        #[arg(long, default_value_t = usize::MAX)]
        limit: usize,
    },
    Uncertain {
        #[arg(long, default_value = "crates/bench/sets/v1")]
        sets: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, value_delimiter = ',')]
        only: Vec<String>,
        #[arg(long)]
        no_lexicon: bool,
        #[arg(long)]
        manifest: Option<PathBuf>,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long, default_value_t = 100)]
        quiet_ms: u64,
        #[arg(long, default_value_t = usize::MAX)]
        limit: usize,
    },
    /// Type the sets through a Windows input method into a real text field.
    #[cfg(windows)]
    Tsf(tsf::Args),
    /// Score runs (name=path.jsonl ...) on the sets.
    Score {
        #[arg(long, default_value = "crates/bench/sets/v1")]
        sets: PathBuf,
        runs: Vec<String>,
    },
    /// The `tsf` runs under a directory side by side: accuracy per
    /// category, latency, CPU, memory and storage.
    Report {
        #[arg(long, default_value = "crates/bench/sets/v1")]
        sets: PathBuf,
        /// The directory holding one directory per run (rows.jsonl, meta.json).
        runs: PathBuf,
    },
    Mixed {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// The IME's order of an engine bench run's candidates (neo-ime's
    /// `*__beam.full.jsonl`: reading, context, candidates, candidate_scores,
    /// references) with each reading lexicon given and with none: EM1 of
    /// the top before and after.
    Rank {
        /// The bench run's directory.
        run: PathBuf,
        /// Lexicon files (name=path) to order with; "none" orders without.
        #[arg(num_args = 1.., required = true)]
        lexicons: Vec<String>,
        /// Also write each item's ordered list (its first 20) by lexicon, as
        /// JSON lines: bench, index, category, references, lists.
        #[arg(long)]
        items: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Keys { reading } => {
            println!(
                "{}",
                setsuna_core::char_forms::keys(&reading)
                    .map_err(|c| anyhow::anyhow!("cannot type {c:?}"))?
            );
        }
        Cmd::Check { sets, analyze } => check(&sets, analyze)?,
        Cmd::Mixed { args } => mixed::main(args)?,
        Cmd::Harness {
            sets,
            out,
            only,
            no_lexicon,
            carry,
            manifest,
            config,
            key_ms,
            quiet_ms,
            look_ms,
            limit,
        } => {
            let rows = set::load(&sets, &only)?;
            let opts = harness::Options {
                config,
                lexicon: !no_lexicon,
                carry,
                manifest,
                key_ms,
                quiet_ms,
                look_ms,
                limit,
            };
            let mut h = harness::Harness::new(opts)?;
            let mut f = std::io::BufWriter::new(std::fs::File::create(&out)?);
            let n = rows.len().min(limit);
            let t0 = std::time::Instant::now();
            let mut k = 0;
            // a row that cannot be written (a full disk) is no row of the
            // run: the first such error ends it, reported
            let mut written: std::io::Result<()> = Ok(());
            let typed = h.run(&rows, |t| {
                written = serde_json::to_string(t)
                    .map_err(std::io::Error::other)
                    .and_then(|line| writeln!(f, "{line}"))
                    .and_then(|()| f.flush());
                k += 1;
                if k % 50 == 0 {
                    eprintln!("{k}/{n} in {:.1} min", t0.elapsed().as_secs_f64() / 60.0);
                }
                written.is_ok()
            })?;
            written.with_context(|| format!("write {}", out.display()))?;
            let mut engine = h.engine_ms.lock().unwrap().clone();
            let mut space: Vec<f64> = typed.iter().map(|t| t.space_ms).collect();
            eprintln!(
                "{} rows in {:.1} min; engine request p50 {:.1} / p95 {:.1} ms; Space to settled p50 {:.0} / p95 {:.0} ms",
                typed.len(),
                t0.elapsed().as_secs_f64() / 60.0,
                score::percentile(&mut engine, 0.5),
                score::percentile(&mut engine, 0.95),
                score::percentile(&mut space, 0.5),
                score::percentile(&mut space, 0.95),
            );
        }
        Cmd::Uncertain {
            sets,
            out,
            only,
            no_lexicon,
            manifest,
            config,
            quiet_ms,
            limit,
        } => {
            let rows = set::load(&sets, &only)?;
            let opts = harness::Options {
                config,
                lexicon: !no_lexicon,
                carry: false,
                manifest,
                key_ms: 0,
                quiet_ms,
                look_ms: 0,
                limit,
            };
            let mut h = harness::Harness::new(opts)?;
            let mut f = std::io::BufWriter::new(std::fs::File::create(&out)?);
            for (k, row) in rows.iter().take(limit).enumerate() {
                if let Some(v) = h.check_row(row)? {
                    writeln!(f, "{v}")?;
                }
                if (k + 1) % 100 == 0 {
                    eprintln!("{}/{}", k + 1, rows.len().min(limit));
                }
            }
            f.flush()?;
        }
        #[cfg(windows)]
        Cmd::Tsf(args) => tsf::run(args)?,
        Cmd::Score { sets, runs } => score_runs(&sets, &runs, &mut std::io::stdout().lock())?,
        Cmd::Report { sets, runs } => report(&sets, &runs, &mut std::io::stdout().lock())?,
        Cmd::Rank {
            run,
            lexicons,
            items,
        } => rank(&run, &lexicons, items.as_deref())?,
    }
    Ok(())
}

/// One `tsf` run: its outputs by row id and its meta.json.
fn read_run(dir: &std::path::Path) -> Result<(BTreeMap<String, String>, serde_json::Value)> {
    let mut outputs = BTreeMap::new();
    let rows = std::fs::read_to_string(dir.join("rows.jsonl"))
        .with_context(|| format!("read {}", dir.display()))?;
    for line in rows.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line)?;
        outputs.insert(
            v["id"].as_str().unwrap_or_default().to_string(),
            v["output"].as_str().unwrap_or_default().to_string(),
        );
    }
    let meta = serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json"))?)?;
    Ok((outputs, meta))
}

fn report(sets: &std::path::Path, runs: &std::path::Path, out: &mut impl Write) -> Result<()> {
    let rows = set::load(sets, &[])?;
    let mut cats: Vec<String> = rows.iter().map(|r| r.category.clone()).collect();
    cats.sort();
    cats.dedup();
    cats.push("all".into());
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(runs)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("meta.json").is_file())
        .collect();
    dirs.sort();
    let name = |d: &PathBuf| {
        d.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    };
    let mut loaded = Vec::new();
    for d in &dirs {
        loaded.push((name(d), read_run(d)?));
    }
    // the runner's own cost: its CPU per row with no input method
    let base_cpu_row = loaded
        .iter()
        .find(|(n, _)| n.starts_with("none"))
        .map(|(_, (_, m))| {
            m["cpu_ms"][0].as_f64().unwrap_or(0.0) / m["rows"].as_f64().unwrap_or(1.0).max(1.0)
        })
        .unwrap_or(0.0);

    writeln!(
        out,
        "Accuracy: % right per category (as scored: width, case and spaces aside), CER over all"
    )?;
    write!(out, "{:18}", "run")?;
    for c in &cats {
        write!(out, "{:>9}", c)?;
    }
    writeln!(out, "{:>8}", "CER")?;
    for (n, (outputs, _)) in &loaded {
        if n.starts_with("none") {
            continue;
        }
        let t = score::tally(&rows, outputs);
        write!(out, "{n:18}")?;
        for c in &cats {
            match t.get(c) {
                Some(x) if x.n > 0 => write!(out, "{:>9.1}", 100.0 * x.right as f64 / x.n as f64),
                _ => write!(out, "{:>9}", "-"),
            }?;
        }
        let all = t.get("all");
        writeln!(
            out,
            "{:>8.3}",
            all.map_or(f64::NAN, |x| x.cer / x.n.max(1) as f64)
        )?;
    }

    writeln!(out)?;
    writeln!(out, "Speed and resources, ms p50/p95: a row's keys sent at once to the field still; a key typed alone to")?;
    writeln!(out, "the key shown and to its conversion in; Space to the last change (rows where it changed anything).")?;
    writeln!(out, "CPU a row: in this process less the runner's own ({base_cpu_row:.0} ms), and in the input method's processes.")?;
    writeln!(
        out,
        "{:18}{:>8}{:>12}{:>14}{:>14}{:>16}{:>12}{:>12}{:>11}{:>12}{:>12}{:>10}",
        "run",
        "min",
        "row keys",
        "key shown",
        "key conv",
        "Space (rows)",
        "CPU/row in",
        "CPU/row own",
        "idle CPU%",
        "mem in MB",
        "mem own MB",
        "disk MB"
    )?;
    for (n, (_, m)) in &loaded {
        if n.starts_with("none") {
            continue;
        }
        let f = |k: &str| m[k].as_f64().unwrap_or(f64::NAN);
        let rows_n = f("rows").max(1.0);
        let cpu_in = m["cpu_ms"][0].as_f64().unwrap_or(0.0) / rows_n - base_cpu_row;
        let cpu_own = m["cpu_ms"][1].as_f64().unwrap_or(0.0) / rows_n;
        let idle_pct = (m["idle_cpu_ms"][0].as_f64().unwrap_or(0.0)
            + m["idle_cpu_ms"][1].as_f64().unwrap_or(0.0))
            / 5000.0
            * 100.0;
        let mem_in = m["peak_private_mb"][0].as_f64().unwrap_or(0.0)
            - m["base"]["private_mb"].as_f64().unwrap_or(0.0);
        let mem_own = m["peak_private_mb"][1].as_f64().unwrap_or(0.0);
        let p = |k: &str| {
            format!(
                "{:.0}/{:.0}",
                f(&format!("{k}_p50")),
                f(&format!("{k}_p95"))
            )
        };
        writeln!(
            out,
            "{n:18}{:>8.1}{:>12}{:>14}{:>14}{:>16}{:>12.0}{:>12.0}{:>11.1}{:>12.1}{:>12.1}{:>10.0}",
            f("minutes"),
            p("burst_ms"),
            p("key_first_ms"),
            p("key_last_ms"),
            format!("{} ({:.0})", p("space_last_ms"), f("space_changed")),
            cpu_in,
            cpu_own,
            idle_pct,
            mem_in,
            mem_own,
            f("storage_mb"),
        )?;
    }
    Ok(())
}

fn rank(run: &std::path::Path, lexicons: &[String], items: Option<&std::path::Path>) -> Result<()> {
    use setsuna_core::engine_bridge::order_candidates;
    use setsuna_core::engine_client::EngineResult;
    use setsuna_core::lexicon::Lexicon;
    let mut lex: Vec<(String, Option<Lexicon>)> = Vec::new();
    for spec in lexicons {
        match spec.split_once('=') {
            Some((name, path)) => lex.push((
                name.to_string(),
                Some(Lexicon::open(std::path::Path::new(path))?),
            )),
            None if spec == "none" => lex.push(("none".to_string(), None)),
            None => bail!("{spec}: name=path or none"),
        }
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(run)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.to_string_lossy().ends_with(".full.jsonl"))
        .collect();
    files.sort();
    let mut items = match items {
        Some(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)),
        None => None,
    };
    print!("{:24}{:>7}{:>9}", "bench", "n", "engine");
    for (name, _) in &lex {
        print!("{:>14}", name);
    }
    println!();
    for file in files {
        let text = std::fs::read_to_string(&file)?;
        let (mut n, mut engine) = (0usize, 0usize);
        let mut right = vec![0usize; lex.len()];
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line)?;
            let strs = |k: &str| -> Vec<String> {
                v[k].as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let refs = strs("references");
            let candidates = strs("candidates");
            let scores: Vec<f32> = v["candidate_scores"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_f64().map(|f| f as f32))
                        .collect()
                })
                .unwrap_or_default();
            if candidates.is_empty() {
                continue;
            }
            n += 1;
            engine += usize::from(refs.contains(&candidates[0]));
            let mut lists = serde_json::Map::new();
            lists.insert(
                "engine".to_string(),
                serde_json::json!(candidates.iter().take(20).collect::<Vec<_>>()),
            );
            for (k, (name, l)) in lex.iter().enumerate() {
                let mut r = EngineResult {
                    reading: v["reading"].as_str().unwrap_or("").to_string(),
                    context: v["context"].as_str().unwrap_or("").to_string(),
                    candidates: candidates.clone(),
                    scores: scores.clone(),
                    ..Default::default()
                };
                order_candidates(l.as_ref(), &mut r);
                right[k] += usize::from(r.candidates.first().is_some_and(|c| refs.contains(c)));
                lists.insert(
                    name.clone(),
                    serde_json::json!(r.candidates.iter().take(20).collect::<Vec<_>>()),
                );
            }
            if let Some(w) = items.as_mut() {
                let line = serde_json::json!({
                    "bench": v["bench"],
                    "index": v["index"],
                    "category": v["category"],
                    "references": refs,
                    "lists": lists,
                });
                writeln!(w, "{line}")?;
            }
        }
        let name = file
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .replace("__beam.full.jsonl", "");
        let pct = |x: usize| 100.0 * x as f64 / n.max(1) as f64;
        print!("{name:24}{n:>7}{:>9.2}", pct(engine));
        for r in &right {
            print!("{:>14.2}", pct(*r));
        }
        println!();
    }
    if let Some(w) = items.as_mut() {
        w.flush()?;
    }
    Ok(())
}

fn check(sets: &std::path::Path, analyze: bool) -> Result<()> {
    let rows = set::load(sets, &[])?;
    let mut seen = HashSet::new();
    let mut bad = 0;
    for r in &rows {
        if !seen.insert(r.id.clone()) {
            println!("{}: duplicate id", r.id);
            bad += 1;
        }
        if let Err(c) = setsuna_core::char_forms::keys(&r.reading) {
            println!("{}: cannot type {c:?} in {}", r.id, r.reading);
            bad += 1;
        }
    }
    let mut per: BTreeMap<&str, usize> = BTreeMap::new();
    for r in &rows {
        *per.entry(&r.category).or_default() += 1;
    }
    println!(
        "{} rows {:?}; {bad} not typeable or duplicate",
        rows.len(),
        per
    );
    if bad > 0 {
        bail!("{bad} rows not typeable or duplicate");
    }
    if !analyze {
        return Ok(());
    }
    use setsuna_core::engine_client::{AnalyzeRequest, EngineClient};
    let cfg = setsuna_core::config::Config::load_with_install();
    if cfg.engine.analyzer_manifest.is_none() {
        bail!("no [engine] analyzer_manifest in the config");
    }
    let manifest = cfg
        .engine
        .model_manifest
        .clone()
        .context("model_manifest")?;
    let exe = cfg.engine.engine_exe.clone().context("engine_exe")?;
    let client = setsuna_core::child_daemon::ChildDaemonClient::spawn(
        &manifest,
        &exe,
        Box::new(|_| {}),
        &cfg.engine,
    )?;
    // the daemon up, or gone (a model it cannot load): not a wait forever
    let deadline = std::time::Instant::now() + Duration::from_secs(120);
    while !client.is_ready() {
        if !client.is_alive() {
            bail!("the engine exited before it was ready (its stderr log says why)");
        }
        if std::time::Instant::now() >= deadline {
            bail!("the engine was not ready in 120 s");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    // hiragana only: katakana folded, everything else dropped
    let kana = |s: &str| -> String {
        s.chars()
            .map(|c| match c {
                'ァ'..='ヶ' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
                _ => c,
            })
            .filter(|c| matches!(c, 'ぁ'..='ゖ' | 'ー'))
            .collect()
    };
    // the analyzer loads its dictionary with the first request
    // (answered without words until it is in)
    let t0 = std::time::Instant::now();
    while client
        .analyze(&[AnalyzeRequest::of("今日")], Duration::from_secs(30))
        .is_none()
    {
        if t0.elapsed() > Duration::from_secs(120) {
            bail!("the analyzer did not answer");
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    let mut differ = 0;
    // the engine analyzes 16 texts a request at most
    for chunk in rows.chunks(16) {
        let texts: Vec<AnalyzeRequest> = chunk
            .iter()
            .map(|r| AnalyzeRequest::of(&r.answers[0]))
            .collect();
        let words = client
            .analyze(&texts, Duration::from_secs(30))
            .context("the analyzer did not answer")?;
        for (r, ws) in chunk.iter().zip(words) {
            let read: String = ws
                .iter()
                .map(|w| w.reading.clone().unwrap_or_else(|| w.surface.clone()))
                .collect();
            if kana(&read) != kana(&r.reading) {
                differ += 1;
                println!(
                    "{}\t{}\t{}\t{}",
                    r.id,
                    kana(&r.reading),
                    kana(&read),
                    r.answers[0]
                );
            }
        }
    }
    println!("{differ} rows whose answer the analyzer reads otherwise (review them)");
    Ok(())
}

fn score_runs(sets: &std::path::Path, runs: &[String], out: &mut impl Write) -> Result<()> {
    let rows = set::load(sets, &[])?;
    let mut cats: Vec<String> = rows.iter().map(|r| r.category.clone()).collect();
    cats.dedup();
    cats.sort();
    cats.dedup();
    cats.push("all".into());
    write!(out, "{:24}", "run")?;
    for c in &cats {
        write!(out, "{:>14}", c)?;
    }
    writeln!(
        out,
        "{:>22}{:>22}",
        "Space shown p50/p95", "Space settled p50/p95"
    )?;
    for spec in runs {
        let (name, path) = spec
            .split_once('=')
            .unwrap_or((spec.as_str(), spec.as_str()));
        let text = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
        let mut outputs = BTreeMap::new();
        let mut space = Vec::new();
        let mut first = Vec::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line)?;
            let id = v["id"].as_str().unwrap_or_default().to_string();
            outputs.insert(id, v["output"].as_str().unwrap_or_default().to_string());
            if let Some(ms) = v["space_ms"].as_f64() {
                space.push(ms);
            }
            if let Some(ms) = v["space_first_ms"].as_f64() {
                first.push(ms);
            }
        }
        let t = score::tally(&rows, &outputs);
        write!(out, "{name:24}")?;
        for c in &cats {
            match t.get(c) {
                Some(x) if x.n > 0 => write!(
                    out,
                    "{:>14}",
                    format!("{:.1} ({})", 100.0 * x.right as f64 / x.n as f64, x.n)
                ),
                _ => write!(out, "{:>14}", "-"),
            }?;
        }
        let pair = |v: &mut Vec<f64>| {
            format!(
                "{:.0} / {:.0}",
                score::percentile(&mut v.clone(), 0.5),
                score::percentile(v, 0.95)
            )
        };
        writeln!(out, "{:>22}{:>22}", pair(&mut first), pair(&mut space))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use std::path::Path;

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "setsuna-bench-main-{name}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Dir(p)
        }

        fn write(&self, name: &str, text: &str) -> PathBuf {
            let p = self.0.join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, text).unwrap();
            p
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn sets() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("sets/v1")
    }

    #[test]
    fn the_command_line_is_well_formed() {
        Cli::command().debug_assert();
    }

    #[test]
    fn harness_flags_parse_with_their_defaults() {
        let cli = Cli::try_parse_from([
            "setsuna-bench",
            "harness",
            "--out",
            "o.jsonl",
            "--only",
            "short,tech",
            "--carry",
        ])
        .unwrap();
        let Cmd::Harness {
            sets,
            out,
            only,
            no_lexicon,
            carry,
            key_ms,
            quiet_ms,
            look_ms,
            limit,
            ..
        } = cli.cmd
        else {
            panic!("not harness");
        };
        assert_eq!(sets, PathBuf::from("crates/bench/sets/v1"));
        assert_eq!(out, PathBuf::from("o.jsonl"));
        assert_eq!(only, ["short", "tech"]);
        assert!(!no_lexicon && carry);
        assert_eq!(
            (key_ms, quiet_ms, look_ms, limit),
            (0, 100, 500, usize::MAX)
        );
        assert!(Cli::try_parse_from(["setsuna-bench", "harness"]).is_err());
    }

    #[test]
    fn mixed_takes_every_argument_after_it_as_is() {
        let cli = Cli::try_parse_from([
            "setsuna-bench",
            "mixed",
            "run",
            "--cases",
            "c.jsonl",
            "--bridge",
            "--param",
            "x=1",
        ])
        .unwrap();
        let Cmd::Mixed { args } = cli.cmd else {
            panic!("not mixed");
        };
        assert_eq!(
            args,
            ["run", "--cases", "c.jsonl", "--bridge", "--param", "x=1"]
        );
    }

    #[test]
    fn rank_wants_a_lexicon() {
        assert!(Cli::try_parse_from(["setsuna-bench", "rank", "dir"]).is_err());
        let cli = Cli::try_parse_from(["setsuna-bench", "rank", "dir", "none", "a=b.bin"]).unwrap();
        let Cmd::Rank {
            lexicons, items, ..
        } = cli.cmd
        else {
            panic!("not rank");
        };
        assert_eq!(lexicons, ["none", "a=b.bin"]);
        assert!(items.is_none());
    }

    #[test]
    fn check_reads_the_shipped_sets_and_one_with_bad_rows() {
        check(&sets(), false).unwrap();
        let d = Dir::new("check");
        d.write(
            "x.tsv",
            "x-1\t\tかな\t仮名\nx-1\t\tかな\t仮名\nx-2\t\t漢字\t漢字\n",
        );
        let err = check(&d.0, false).unwrap_err();
        assert_eq!(err.to_string(), "2 rows not typeable or duplicate");
        d.write("x.tsv", "x-1\t\tかな\t仮名\n");
        check(&d.0, false).unwrap();
        assert!(check(&d.0.join("none"), false).is_err());
    }

    #[test]
    fn read_run_takes_the_outputs_by_id_and_the_meta() {
        let d = Dir::new("read-run");
        d.write(
            "run/rows.jsonl",
            "{\"id\":\"short-001\",\"output\":\"確認します\"}\n\n{\"id\":\"short-002\"}\n",
        );
        d.write("run/meta.json", "{\"rows\": 2, \"cpu_ms\": [10.0, 4.0]}");
        let (outputs, meta) = read_run(&d.0.join("run")).unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs["short-001"], "確認します");
        assert_eq!(outputs["short-002"], "");
        assert_eq!(meta["rows"], 2);
        assert!(read_run(&d.0.join("none")).is_err());
        d.write("bad/rows.jsonl", "{}\n");
        assert!(read_run(&d.0.join("bad")).is_err());
    }

    #[test]
    fn report_and_score_read_runs_of_the_shipped_sets() {
        let d = Dir::new("report");
        let rows = "{\"id\":\"short-004\",\"output\":\"確認します\",\"space_ms\":120.0,\"space_first_ms\":40.0}\n\
                    {\"id\":\"short-005\",\"output\":\"しょうちしました\",\"space_ms\":80.0}\n";
        d.write("runs/ime-a/rows.jsonl", rows);
        d.write(
            "runs/ime-a/meta.json",
            "{\"rows\": 2, \"minutes\": 0.5, \"cpu_ms\": [400.0, 30.0], \"idle_cpu_ms\": [5.0, 1.0], \
             \"peak_private_mb\": [120.0, 40.0], \"base\": {\"private_mb\": 100.0}, \
             \"burst_ms_p50\": 3.0, \"burst_ms_p95\": 9.0, \"storage_mb\": 250.0}",
        );
        d.write("runs/none-0/rows.jsonl", "");
        d.write(
            "runs/none-0/meta.json",
            "{\"rows\": 2, \"cpu_ms\": [100.0, 0.0]}",
        );
        d.write("runs/stray/rows.jsonl", rows);
        let mut out = Vec::new();
        report(&sets(), &d.0.join("runs"), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<Vec<&str>> = text
            .lines()
            .filter(|l| l.starts_with("ime-a"))
            .map(|l| l.split_whitespace().collect())
            .collect();
        assert_eq!(lines.len(), 2, "{text}");
        assert_eq!(
            lines[0],
            ["ime-a", "-", "-", "-", "-", "-", "50.0", "-", "-", "50.0", "0.333"]
        );
        assert_eq!(lines[1][1..3], ["0.5", "3/9"]);
        assert_eq!(
            lines[1][lines[1].len() - 6..],
            ["150", "15", "0.1", "20.0", "40.0", "250"]
        );
        assert!(
            !text
                .lines()
                .any(|l| l.starts_with("none") || l.starts_with("stray")),
            "{text}"
        );
        let run = d.write("run.jsonl", rows);
        let mut out = Vec::new();
        score_runs(
            &sets(),
            &[format!("a={}", run.display()), run.display().to_string()],
            &mut out,
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        let a: Vec<&str> = text
            .lines()
            .find(|l| l.starts_with("a "))
            .unwrap()
            .split_whitespace()
            .collect();
        assert_eq!(a[6..8], ["50.0", "(2)"]);
        assert_eq!(
            a[a.len() - 8..],
            ["50.0", "(2)", "40", "/", "40", "120", "/", "120"]
        );
        assert_eq!(text.lines().count(), 3, "{text}");
        let mut out = Vec::new();
        assert!(score_runs(&sets(), &["a=missing.jsonl".to_string()], &mut out).is_err());
        assert!(report(&sets(), &d.0.join("none"), &mut Vec::new()).is_err());
    }

    #[test]
    fn rank_orders_each_bench_file_and_writes_the_lists() {
        let d = Dir::new("rank");
        d.write(
            "run/ajimee__beam.full.jsonl",
            &[
                serde_json::json!({
                    "bench": "ajimee", "index": 0, "category": "x",
                    "reading": "かくにん", "context": "",
                    "candidates": ["確認", "核人"], "candidate_scores": [-1.0, -3.0],
                    "references": ["確認"],
                }),
                serde_json::json!({
                    "bench": "ajimee", "index": 1, "category": "x",
                    "reading": "なし", "context": "", "candidates": [], "references": ["無し"],
                }),
            ]
            .map(|v| v.to_string() + "\n")
            .concat(),
        );
        d.write("run/other.jsonl", "not json\n");
        let items = d.0.join("items.jsonl");
        rank(&d.0.join("run"), &["none".to_string()], Some(&items)).unwrap();
        let text = std::fs::read_to_string(&items).unwrap();
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["index"], 0);
        assert_eq!(lines[0]["references"], serde_json::json!(["確認"]));
        assert_eq!(
            lines[0]["lists"]["engine"],
            serde_json::json!(["確認", "核人"])
        );
        assert_eq!(lines[0]["lists"]["none"][0], "確認");
        let err = rank(&d.0.join("run"), &["lexicon".to_string()], None).unwrap_err();
        assert_eq!(err.to_string(), "lexicon: name=path or none");
        assert!(rank(&d.0.join("run"), &["a=missing.bin".to_string()], None).is_err());
    }
}
