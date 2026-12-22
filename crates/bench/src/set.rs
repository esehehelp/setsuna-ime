//! The bench's sets: one TSV per category (`sets/<version>/<category>.tsv`),
//! a row `id, context, reading, answer, accepted...`. The context is the text
//! put before the caret first (empty for most rows); the reading is what is
//! typed, in kana as it is typed (the particle は as は), digits and symbols as
//! the keys give them; the answer and any further accepted forms are what a
//! conversion may commit. Lines starting with `#` are comments.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

#[derive(Debug, Clone)]
pub struct Row {
    pub id: String,
    pub category: String,
    pub context: String,
    pub reading: String,
    /// The answer first, then the other accepted forms.
    pub answers: Vec<String>,
}

/// Every row of the sets under `dir` (its `*.tsv`, by file name), or of the
/// one file `dir` names; `only` keeps the categories named.
pub fn load(dir: &Path, only: &[String]) -> Result<Vec<Row>> {
    let files: Vec<PathBuf> = if dir.is_file() {
        vec![dir.to_path_buf()]
    } else {
        let mut f: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("read {}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "tsv"))
            .collect();
        f.sort();
        f
    };
    let mut rows = Vec::new();
    for file in files {
        let category = file
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        if !only.is_empty() && !only.contains(&category) {
            continue;
        }
        let text =
            std::fs::read_to_string(&file).with_context(|| format!("read {}", file.display()))?;
        for (n, line) in text.lines().enumerate() {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 4 || f[0].is_empty() || f[2].is_empty() || f[3].is_empty() {
                bail!(
                    "{}:{}: want id, context, reading, answer",
                    file.display(),
                    n + 1
                );
            }
            rows.push(Row {
                id: f[0].to_string(),
                category: category.clone(),
                context: f[1].to_string(),
                reading: f[2].to_string(),
                answers: f[3..]
                    .iter()
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .collect(),
            });
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "setsuna-bench-set-{name}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Dir(p)
        }

        fn write(&self, name: &str, text: &str) -> PathBuf {
            let p = self.0.join(name);
            std::fs::write(&p, text).unwrap();
            p
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn load_reads_every_tsv_of_a_directory_by_file_name() {
        let d = Dir::new("dir");
        d.write(
            "work.tsv",
            "# work: id\tcontext\treading\tanswer\n\
             work-001\t\tかくにん\t確認\t確認\n\
             \n\
             work-002\t前の文\tしょうち\t承知\t\t了承\n",
        );
        d.write("day.tsv", "day-001\t\tきょう\t今日\n");
        d.write("notes.txt", "not\ta\trow\tat all\n");
        let rows = load(&d.0, &[]).unwrap();
        let ids: Vec<&str> = rows.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids, ["day-001", "work-001", "work-002"]);
        assert_eq!(rows[0].category, "day");
        assert_eq!(rows[0].context, "");
        assert_eq!(rows[0].reading, "きょう");
        assert_eq!(rows[0].answers, ["今日"]);
        assert_eq!(rows[1].category, "work");
        assert_eq!(rows[1].answers, ["確認", "確認"]);
        assert_eq!(rows[2].context, "前の文");
        assert_eq!(rows[2].answers, ["承知", "了承"]);
    }

    #[test]
    fn load_keeps_only_the_categories_named() {
        let d = Dir::new("only");
        d.write("a.tsv", "a-1\t\tあ\t亜\n");
        d.write("b.tsv", "b-1\t\tび\t美\n");
        d.write("c.tsv", "c-1\t\tし\t氏\n");
        let rows = load(&d.0, &["c".to_string(), "a".to_string()]).unwrap();
        let ids: Vec<&str> = rows.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids, ["a-1", "c-1"]);
        assert!(load(&d.0, &["z".to_string()]).unwrap().is_empty());
    }

    #[test]
    fn load_of_a_file_reads_that_file_alone() {
        let d = Dir::new("file");
        let f = d.write("name.tsv", "name-1\t\tやまだ\t山田\n");
        d.write("other.tsv", "other-1\t\tほか\t他\n");
        let rows = load(&f, &[]).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].category, "name");
        assert!(load(&f, &["other".to_string()]).unwrap().is_empty());
    }

    #[test]
    fn load_refuses_a_row_without_id_reading_or_answer_naming_its_line() {
        for (bad, why) in [
            ("x-1\t\tよみ\n", "three fields"),
            ("\t\tよみ\t読み\n", "no id"),
            ("x-1\t\t\t読み\n", "no reading"),
            ("x-1\t\tよみ\t\t読み\n", "no answer"),
        ] {
            let d = Dir::new("bad");
            d.write("x.tsv", &format!("# x\nx-0\t\tよ\t世\n{bad}"));
            let err = load(&d.0, &[]).unwrap_err().to_string();
            assert!(
                err.ends_with("x.tsv:3: want id, context, reading, answer"),
                "{why}: {err}"
            );
        }
    }

    #[test]
    fn load_of_a_missing_directory_is_an_error() {
        let d = Dir::new("missing");
        let gone = d.0.join("nowhere");
        assert!(load(&gone, &[]).is_err());
    }

    #[test]
    fn the_shipped_v1_sets_have_700_rows_of_unique_ids_by_category() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("sets/v1");
        let rows = load(&dir, &[]).unwrap();
        assert_eq!(rows.len(), 700);
        let mut per: BTreeMap<&str, usize> = BTreeMap::new();
        for r in &rows {
            *per.entry(r.category.as_str()).or_default() += 1;
            assert!(r.id.starts_with(&format!("{}-", r.category)), "{}", r.id);
            assert!(!r.answers.is_empty(), "{}", r.id);
            assert_eq!(r.context.is_empty(), r.category != "ctx", "{}", r.id);
        }
        assert_eq!(
            per.into_iter().collect::<Vec<_>>(),
            [
                ("ctx", 120),
                ("day", 100),
                ("long", 60),
                ("name", 80),
                ("num", 80),
                ("short", 80),
                ("tech", 80),
                ("work", 100),
            ]
        );
        let ids: BTreeSet<&str> = rows.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids.len(), rows.len());
    }
}
