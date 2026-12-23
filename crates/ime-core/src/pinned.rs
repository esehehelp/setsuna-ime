use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::file_tail::{News, Tail};

#[derive(Debug, Serialize, Deserialize)]
struct Record {
    reading: String,
    surface: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    unpin: bool,
}

pub struct Pinned {
    tail: Tail,
    first: HashMap<String, String>,
}

impl Pinned {
    pub fn open() -> Option<Self> {
        crate::config::Config::pinned_path().map(Self::at)
    }

    pub fn at(path: PathBuf) -> Self {
        let mut p = Self {
            tail: Tail::of(path),
            first: HashMap::new(),
        };
        p.sync();
        p
    }

    pub fn path(&self) -> &Path {
        self.tail.path()
    }

    pub fn list(&mut self) -> Vec<(String, String)> {
        let news = self.tail.all_news();
        self.take(news);
        let mut v: Vec<_> = self
            .first
            .iter()
            .map(|(r, s)| (r.clone(), s.clone()))
            .collect();
        v.sort();
        v
    }

    fn sync(&mut self) {
        let news = self.tail.news();
        self.take(news);
    }

    fn take(&mut self, news: Option<News>) {
        let Some(news) = news else {
            return;
        };
        if news.anew {
            self.first.clear();
        }
        for line in news.lines() {
            if let Ok(r) = serde_json::from_slice::<Record>(line) {
                if !r.unpin {
                    self.first.insert(r.reading, r.surface);
                } else if self.first.get(&r.reading) == Some(&r.surface) {
                    self.first.remove(&r.reading);
                }
            }
        }
    }

    fn append(&mut self, record: &Record) -> std::io::Result<()> {
        if let Some(parent) = self.path().parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut line = serde_json::to_vec(record)?;
        line.push(b'\n');
        crate::private_file::append(self.path())?.write_all(&line)?;
        self.tail.soon();
        self.sync();
        Ok(())
    }

    pub fn pin(&mut self, reading: &str, surface: &str) -> std::io::Result<()> {
        self.append(&Record {
            reading: reading.to_string(),
            surface: surface.to_string(),
            unpin: false,
        })
    }

    pub fn unpin(&mut self, reading: &str, surface: &str) -> std::io::Result<()> {
        self.append(&Record {
            reading: reading.to_string(),
            surface: surface.to_string(),
            unpin: true,
        })
    }

    pub fn first_of(&self, reading: &str) -> Option<&str> {
        self.first.get(reading).map(String::as_str)
    }

    pub fn apply(&mut self, reading: &str, mut list: Vec<String>) -> Vec<String> {
        self.sync();
        if let Some(word) = self.first.get(reading) {
            list.retain(|c| c != word);
            list.insert(0, word.clone());
        }
        list
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_pinned_word_comes_first_for_its_reading_in_every_process() {
        let path =
            std::env::temp_dir().join(format!("setsuna-pinned-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut a = Pinned::at(path.clone());
        let mut b = Pinned::at(path.clone());
        a.pin("かみ", "神").unwrap();
        assert_eq!(
            a.apply("かみ", list(&["紙", "神", "髪"])),
            list(&["神", "紙", "髪"])
        );
        assert_eq!(a.apply("かみの", list(&["紙の"])), list(&["紙の"]));
        assert_eq!(b.apply("かみ", list(&["紙"])), list(&["神", "紙"]));
        b.pin("かみ", "髪").unwrap();
        assert_eq!(
            a.apply("かみ", list(&["紙", "神", "髪"])),
            list(&["髪", "紙", "神"])
        );
        a.unpin("かみ", "神").unwrap();
        assert_eq!(a.first_of("かみ"), Some("髪"));
        b.unpin("かみ", "髪").unwrap();
        assert_eq!(a.apply("かみ", list(&["紙", "髪"])), list(&["紙", "髪"]));
        assert!(a.list().is_empty());
        let _ = std::fs::remove_file(&path);
    }
}
