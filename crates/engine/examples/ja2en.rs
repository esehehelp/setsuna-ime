use std::io::{BufRead, Write};
use std::path::Path;

use anyhow::{bail, Result};
use setsuna_engine::translate::model::Model;
use setsuna_engine::translate::spm::Unigram;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["ids", pieces] => {
            let t = Unigram::load(Path::new(pieces))?;
            for line in stdin.lock().lines() {
                let ids = t.encode(&line?);
                let ids: Vec<String> = ids.iter().map(u32::to_string).collect();
                writeln!(out, "{}", ids.join(" "))?;
            }
        }
        ["text", pieces] => {
            let t = Unigram::load(Path::new(pieces))?;
            for line in stdin.lock().lines() {
                let ids: Vec<u32> = line?
                    .split_whitespace()
                    .filter_map(|s| s.parse().ok())
                    .collect();
                writeln!(out, "{}", t.decode(&ids))?;
            }
        }
        ["translate", weights, pieces, rest @ ..] => {
            let width: usize = rest.first().and_then(|w| w.parse().ok()).unwrap_or(1);
            let t0 = std::time::Instant::now();
            let t = Unigram::load(Path::new(pieces))?;
            let outputs = t.output_ids();
            let all = rest.get(1).is_some_and(|a| *a == "all");
            let model = Model::load_for(Path::new(weights), (!all).then_some(&outputs[..]))?;
            eprintln!("loaded in {:.2} s", t0.elapsed().as_secs_f64());
            for line in stdin.lock().lines() {
                let line = line?;
                let t1 = std::time::Instant::now();
                let ids = model.source_ids(t.encode(&line));
                let memory = model.encode(&ids)?;
                let t2 = std::time::Instant::now();
                let out_ids = model.beam(&memory, width, 192, 0.6);
                let t3 = std::time::Instant::now();
                writeln!(
                    out,
                    "{}	{:.1}	{:.1}	{}",
                    t.decode(&out_ids),
                    (t2 - t1).as_secs_f64() * 1e3,
                    (t3 - t2).as_secs_f64() * 1e3,
                    out_ids.len()
                )?;
                out.flush()?;
            }
        }
        _ => bail!(
            "usage: ja2en ids <pieces.tsv> | text <pieces.tsv> | translate <weights> <pieces.tsv>"
        ),
    }
    Ok(())
}
