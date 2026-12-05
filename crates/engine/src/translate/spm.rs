use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};

const NORMAL: u8 = 1;
const UNKNOWN: u8 = 2;
const CONTROL: u8 = 3;
const USER_DEFINED: u8 = 4;
const BYTE: u8 = 6;
const UNK_PENALTY: f32 = 10.0;
const SPACE: char = '\u{2581}';

#[derive(Debug, Clone)]
struct Piece {
    text: String,
    score: f32,
    kind: u8,
}

pub struct Unigram {
    pieces: Vec<Piece>,
    lookup: HashMap<String, u32>,
    longest: usize,
    unk: u32,
    unk_score: f32,
    max_score: f32,
    bytes: [Option<u32>; 256],
}

impl Unigram {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read pieces {}", path.display()))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self> {
        let mut pieces = Vec::new();
        for (n, line) in text.lines().enumerate() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() != 3 {
                bail!("pieces line {}: want type, score, hex", n + 1);
            }
            let kind: u8 = f[0]
                .parse()
                .with_context(|| format!("pieces line {}", n + 1))?;
            let score: f32 = f[1]
                .parse()
                .with_context(|| format!("pieces line {}", n + 1))?;
            let bytes = unhex(f[2]).with_context(|| format!("pieces line {}", n + 1))?;
            let text =
                String::from_utf8(bytes).with_context(|| format!("pieces line {}", n + 1))?;
            pieces.push(Piece { text, score, kind });
        }
        if pieces.is_empty() {
            bail!("no pieces");
        }
        let mut lookup = HashMap::new();
        let mut longest = 1;
        let mut unk = None;
        let mut min_score = f32::INFINITY;
        let mut max_score = f32::NEG_INFINITY;
        let mut bytes = [None; 256];
        for (id, p) in pieces.iter().enumerate() {
            let id = u32::try_from(id).context("too many pieces")?;
            match p.kind {
                NORMAL | USER_DEFINED => {
                    lookup.entry(p.text.clone()).or_insert(id);
                    longest = longest.max(p.text.chars().count());
                    if p.kind == NORMAL {
                        min_score = min_score.min(p.score);
                        max_score = max_score.max(p.score);
                    }
                }
                UNKNOWN => unk = unk.or(Some(id)),
                BYTE => {
                    if let Some(b) = byte_of(&p.text) {
                        bytes[usize::from(b)] = Some(id);
                    }
                }
                _ => {}
            }
        }
        let unk = unk.context("no unknown piece")?;
        if !min_score.is_finite() {
            bail!("no normal pieces");
        }
        Ok(Self {
            pieces,
            lookup,
            longest,
            unk,
            unk_score: min_score - UNK_PENALTY,
            max_score,
            bytes,
        })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    pub fn id(&self, piece: &str) -> Option<u32> {
        self.pieces
            .iter()
            .position(|p| p.text == piece)
            .and_then(|i| u32::try_from(i).ok())
    }

    pub fn output_ids(&self) -> Vec<u32> {
        (0..self.pieces.len() as u32)
            .filter(|&i| {
                self.pieces[i as usize]
                    .text
                    .chars()
                    .all(|c| (c as u32) < 0x3000 || c == SPACE)
            })
            .collect()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let norm = normalize(text);
        if norm.is_empty() {
            return Vec::new();
        }
        let starts: Vec<usize> = norm
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(norm.len()))
            .collect();
        let n = starts.len() - 1;
        let mut best: Vec<Option<(f32, usize, Option<u32>)>> = vec![None; n + 1];
        best[0] = Some((0.0, 0, None));
        for start in 0..n {
            let Some((base, _, _)) = best[start] else {
                continue;
            };
            let mut single = false;
            for len in 1..=self.longest.min(n - start) {
                let end = start + len;
                let piece = &norm[starts[start]..starts[end]];
                let Some(&id) = self.lookup.get(piece) else {
                    continue;
                };
                let p = &self.pieces[id as usize];
                let score = if p.kind == USER_DEFINED {
                    len as f32 * self.max_score - 0.1
                } else {
                    p.score
                };
                if len == 1 {
                    single = true;
                }
                let total = base + score;
                if best[end].is_none_or(|(s, _, _)| total > s) {
                    best[end] = Some((total, start, Some(id)));
                }
            }
            if !single {
                let total = base + self.unk_score;
                if best[start + 1].is_none_or(|(s, _, _)| total > s) {
                    best[start + 1] = Some((total, start, None));
                }
            }
        }
        let mut path = Vec::new();
        let mut at = n;
        while at > 0 {
            let Some((_, start, id)) = best[at] else {
                break;
            };
            path.push((start, at, id));
            at = start;
        }
        path.reverse();
        let mut out = Vec::with_capacity(path.len());
        for (start, end, id) in path {
            match id {
                Some(id) => out.push(id),
                None => {
                    let s = &norm[starts[start]..starts[end]];
                    if s.bytes().all(|b| self.bytes[usize::from(b)].is_some()) {
                        out.extend(s.bytes().filter_map(|b| self.bytes[usize::from(b)]));
                    } else {
                        out.push(self.unk);
                    }
                }
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            let Some(p) = self.pieces.get(id as usize) else {
                continue;
            };
            match p.kind {
                BYTE => {
                    if let Some(b) = byte_of(&p.text) {
                        bytes.push(b);
                    }
                }
                CONTROL => {}
                UNKNOWN => bytes.extend_from_slice(" \u{2047} ".as_bytes()),
                _ => bytes.extend_from_slice(p.text.as_bytes()),
            }
        }
        let text = String::from_utf8_lossy(&bytes).replace(SPACE, " ");
        text.trim().to_string()
    }
}

fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 3);
    let mut space = true;
    for c in text.chars() {
        if c == ' ' {
            space = true;
            continue;
        }
        if space {
            out.push(SPACE);
            space = false;
        }
        out.push(c);
    }
    out
}

fn byte_of(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok()
}

fn unhex(s: &str) -> Result<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        bail!("odd hex length");
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).context("hex"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> String {
        s.bytes().map(|b| format!("{b:02x}")).collect()
    }

    fn table() -> Unigram {
        let mut lines = vec![
            format!("3\t0.0\t{}", hex("<pad>")),
            format!("3\t0.0\t{}", hex("<s>")),
            format!("3\t0.0\t{}", hex("</s>")),
            format!("2\t0.0\t{}", hex("<unk>")),
        ];
        for b in 0..=255u8 {
            lines.push(format!("6\t0.0\t{}", hex(&format!("<0x{b:02X}>"))));
        }
        for (p, s) in [
            ("\u{2581}", -3.0),
            ("\u{2581}今日", -4.0),
            ("今日", -5.0),
            ("今", -6.0),
            ("日", -6.0),
            ("は", -3.5),
            ("\u{2581}a", -5.0),
            ("a", -5.5),
            ("b", -5.5),
            ("ab", -5.2),
        ] {
            lines.push(format!("1\t{s}\t{}", hex(p)));
        }
        Unigram::parse(&lines.join("\n")).unwrap()
    }

    #[test]
    fn the_cheapest_pieces_after_a_space_mark() {
        let t = table();
        let ids = t.encode("今日は");
        assert_eq!(
            ids,
            vec![t.id("\u{2581}今日").unwrap(), t.id("は").unwrap()]
        );
        assert_eq!(t.decode(&ids), "今日は");
        let ids = t.encode("  ab  ab ");
        let pieces: Vec<&str> = ids
            .iter()
            .map(|&i| t.pieces[i as usize].text.as_str())
            .collect();
        assert_eq!(pieces, ["\u{2581}", "ab", "\u{2581}", "ab"]);
        assert_eq!(t.decode(&ids), "ab ab");
        assert!(t.encode("   ").is_empty());
    }

    #[test]
    fn the_outputs_are_the_pieces_without_kana_or_kanji() {
        let t = table();
        let out = t.output_ids();
        for p in ["\u{2581}", "\u{2581}a", "ab", "</s>", "<0xE7>"] {
            assert!(out.contains(&t.id(p).unwrap()), "{p}");
        }
        for p in ["\u{2581}今日", "今日", "は"] {
            assert!(!out.contains(&t.id(p).unwrap()), "{p}");
        }
    }

    #[test]
    fn a_char_with_no_piece_is_its_bytes() {
        let t = table();
        let ids = t.encode("は猫");
        let mut want = vec![t.id("\u{2581}").unwrap(), t.id("は").unwrap()];
        want.extend("猫".bytes().map(|b| t.id(&format!("<0x{b:02X}>")).unwrap()));
        assert_eq!(ids, want);
        assert_eq!(t.decode(&ids), "は猫");
        assert_eq!(t.decode(&[t.id("<s>").unwrap(), t.id("は").unwrap()]), "は");
    }
}
