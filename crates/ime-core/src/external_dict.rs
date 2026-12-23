use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use crate::config::ExternalDictCfg;
use crate::file_tail::Later;

pub const MAX_FILES: usize = 32;
pub const MAX_ENTRIES: usize = 200_000;
pub const MAX_PER_READING: usize = 64;
pub const MAX_FILE_BYTES: u64 = 16 << 20;
const CHECK_EVERY: Duration = Duration::from_secs(1);

#[derive(Debug, Default)]
pub struct ExternalDicts {
    exact: HashMap<String, Vec<String>>,
    prefix: BTreeMap<String, Vec<String>>,
}

pub fn parse(text: &str) -> Vec<(String, String)> {
    text.trim_start_matches('\u{feff}')
        .lines()
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let mut cols = l.split('\t');
            let reading = crate::user_dict::normalize_reading(cols.next()?)?;
            let word = cols.next()?.trim();
            (!word.is_empty()).then(|| (reading, word.to_string()))
        })
        .take(MAX_ENTRIES)
        .collect()
}

impl ExternalDicts {
    pub fn new<'a>(files: impl IntoIterator<Item = (&'a [(String, String)], bool)>) -> Self {
        let mut d = Self::default();
        let mut total = 0;
        'files: for (entries, prefix) in files {
            for (reading, word) in entries {
                if total >= MAX_ENTRIES {
                    break 'files;
                }
                let words = d.exact.entry(reading.clone()).or_default();
                if words.len() >= MAX_PER_READING || words.contains(word) {
                    continue;
                }
                words.push(word.clone());
                total += 1;
                if prefix {
                    d.prefix
                        .entry(reading.clone())
                        .or_default()
                        .push(word.clone());
                }
            }
        }
        d
    }

    pub fn is_empty(&self) -> bool {
        self.exact.is_empty()
    }

    pub fn words(&self, reading: &str) -> &[String] {
        self.exact.get(reading).map_or(&[], |w| w.as_slice())
    }

    pub fn has(&self, reading: &str, word: &str) -> bool {
        self.words(reading).iter().any(|w| w == word)
    }

    pub fn insert(&self, reading: &str, mut list: Vec<String>) -> Vec<String> {
        let words: Vec<String> = self
            .words(reading)
            .iter()
            .filter(|w| !list.contains(w))
            .cloned()
            .collect();
        let at = list.len().min(1);
        list.splice(at..at, words);
        list
    }

    pub fn completions(&self, start: &str, limit: usize) -> Vec<(String, String)> {
        if start.is_empty() {
            return Vec::new();
        }
        self.prefix
            .range(start.to_string()..)
            .take_while(|(r, _)| r.starts_with(start))
            .filter(|(r, _)| r.as_str() != start)
            .flat_map(|(r, words)| words.iter().map(move |w| (r.clone(), w.clone())))
            .take(limit)
            .collect()
    }
}

type Stamp = Option<(SystemTime, u64)>;

#[derive(Clone)]
struct Loaded {
    stamp: Stamp,
    entries: Arc<Vec<(String, String)>>,
}

#[derive(Clone)]
struct Cache {
    cfg: Vec<ExternalDictCfg>,
    files: HashMap<String, Loaded>,
    built: Arc<ExternalDicts>,
    checked: Instant,
}

static CACHE: Mutex<Option<Cache>> = Mutex::new(None);
static READING: Mutex<Later<Cache>> = Mutex::new(Later::new());

fn stamp(path: &str) -> Stamp {
    std::fs::metadata(path)
        .and_then(|m| Ok((m.modified()?, m.len())))
        .ok()
}

pub fn read(path: &str) -> Result<Vec<(String, String)>, String> {
    let len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if len > MAX_FILE_BYTES {
        return Err(format!(
            "{len} バイトは大きすぎます（上限 {MAX_FILE_BYTES} バイト）"
        ));
    }
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let text = String::from_utf8(bytes).map_err(|_| "UTF-8 ではありません".to_string())?;
    Ok(parse(&text))
}

pub fn shared(cfg: &[ExternalDictCfg]) -> Option<Arc<ExternalDicts>> {
    if active(cfg).is_empty() {
        return None;
    }
    let mut cache = CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut reading = READING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(new) = reading.arrived() {
        *cache = Some(new);
    }
    let known = cache.as_ref().filter(|c| c.cfg == cfg);
    let due = known.is_none_or(|c| c.checked.elapsed() >= CHECK_EVERY);
    if due && !reading.is_out() {
        let (cfg, before) = (cfg.to_vec(), cache.clone());
        if let Some(new) = reading.ask(known.is_none(), move || read_again(cfg, before)) {
            *cache = Some(new);
        }
    }
    cache
        .as_ref()
        .filter(|c| c.cfg == cfg)
        .map(|c| c.built.clone())
}

fn active(cfg: &[ExternalDictCfg]) -> Vec<&ExternalDictCfg> {
    cfg.iter()
        .filter(|c| c.enabled && !c.path.trim().is_empty())
        .take(MAX_FILES)
        .collect()
}

fn read_again(cfg: Vec<ExternalDictCfg>, before: Option<Cache>) -> Cache {
    let active = active(&cfg);
    let (mut files, mut changed, old_built) = match before {
        Some(c) => {
            let same = c.cfg == cfg;
            (c.files, !same, Some(c.built))
        }
        None => (HashMap::new(), true, None),
    };
    for c in &active {
        let path = c.path.trim();
        let now = stamp(path);
        if files
            .get(path)
            .is_some_and(|f| f.stamp == now && now.is_some())
        {
            continue;
        }
        match read(path) {
            Ok(entries) => {
                files.insert(
                    path.to_string(),
                    Loaded {
                        stamp: now,
                        entries: Arc::new(entries),
                    },
                );
                changed = true;
            }
            Err(e) => {
                if !files.contains_key(path) {
                    crate::diagnostics::log(format!("external dictionary {path}: {e}"));
                    files.insert(
                        path.to_string(),
                        Loaded {
                            stamp: None,
                            entries: Arc::new(Vec::new()),
                        },
                    );
                    changed = true;
                }
            }
        }
    }
    files.retain(|p, _| active.iter().any(|c| c.path.trim() == p));
    let built = match (changed, old_built) {
        (false, Some(b)) => b,
        _ => Arc::new(ExternalDicts::new(active.iter().filter_map(|c| {
            files
                .get(c.path.trim())
                .map(|f| (f.entries.as_slice(), c.prefix))
        }))),
    };
    Cache {
        files,
        built,
        checked: Instant::now(),
        cfg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(text: &str) -> Vec<(String, String)> {
        parse(text)
    }

    #[test]
    fn lines_are_read_as_reading_and_word() {
        let e = entries("\u{feff}せいひん\tABC-1234\n# memo\n\nseihin\tDEF-5678\tcomment\nカタカナ\t片仮名\nbad\n漢字\t語\n");
        assert_eq!(
            e,
            [
                ("せいひん".to_string(), "ABC-1234".to_string()),
                ("せいひん".to_string(), "DEF-5678".to_string()),
                ("かたかな".to_string(), "片仮名".to_string()),
            ]
        );
    }

    #[test]
    fn words_come_after_the_first_candidate_and_prefixes_complete() {
        let a = entries("せいひん\tABC-1234\nせいひん\tDEF-5678\nれんらくさき\t山田 太郎\n");
        let b = entries("せいひん\tABC-1234\nせいかつ\t生活A\n");
        let d = ExternalDicts::new([(a.as_slice(), false), (b.as_slice(), true)]);
        assert_eq!(
            d.insert("せいひん", vec!["製品".into(), "せいひん".into()]),
            ["製品", "ABC-1234", "DEF-5678", "せいひん"]
        );
        assert_eq!(d.insert("せいひん", vec![]), ["ABC-1234", "DEF-5678"]);
        assert!(d.has("れんらくさき", "山田 太郎"));
        assert_eq!(
            d.completions("せい", 10),
            [("せいかつ".to_string(), "生活A".to_string())]
        );
        assert!(d.completions("れん", 10).is_empty());
    }

    #[test]
    fn a_reading_keeps_at_most_its_limit() {
        let many: Vec<(String, String)> = (0..100)
            .map(|i| ("かず".to_string(), i.to_string()))
            .collect();
        let d = ExternalDicts::new([(many.as_slice(), false)]);
        assert_eq!(d.words("かず").len(), MAX_PER_READING);
    }

    #[test]
    fn a_file_is_read_again_when_it_changes_and_kept_when_it_goes() {
        let dir = std::env::temp_dir().join(format!("setsuna-external-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.tsv");
        std::fs::write(&path, "かわせ\t150円\n").unwrap();
        let cfg = vec![ExternalDictCfg {
            path: path.to_string_lossy().into_owned(),
            name: String::new(),
            prefix: false,
            enabled: true,
        }];
        assert_eq!(shared(&cfg).unwrap().words("かわせ"), ["150円"]);
        std::fs::write(&path, "かわせ\t151.5円\n").unwrap();
        CACHE.lock().unwrap().as_mut().unwrap().checked -= CHECK_EVERY;
        assert_eq!(shared(&cfg).unwrap().words("かわせ"), ["151.5円"]);
        std::fs::remove_file(&path).unwrap();
        CACHE.lock().unwrap().as_mut().unwrap().checked -= CHECK_EVERY;
        assert_eq!(shared(&cfg).unwrap().words("かわせ"), ["151.5円"]);
        std::fs::write(&path, [0xff, 0xfe, 0x00]).unwrap();
        CACHE.lock().unwrap().as_mut().unwrap().checked -= CHECK_EVERY;
        assert_eq!(shared(&cfg).unwrap().words("かわせ"), ["151.5円"]);
        let off = vec![ExternalDictCfg {
            enabled: false,
            ..cfg[0].clone()
        }];
        assert!(shared(&off).is_none());
        std::fs::remove_dir_all(&dir).ok();
    }
}
