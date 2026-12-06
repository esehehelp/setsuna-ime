pub mod background;
pub mod model;
pub mod spm;
pub mod workers;

use std::path::Path;

use anyhow::{Context, Result};
use setsuna_artifact::TranslatorManifest;

pub const MAX_NEW_TOKENS: usize = 192;
pub const BEAM: usize = 4;
pub const LENGTH_PENALTY: f32 = 0.6;

pub struct Translator {
    model: model::Model,
    pieces: spm::Unigram,
}

impl Translator {
    pub fn load(manifest: &TranslatorManifest) -> Result<Self> {
        let pieces = spm::Unigram::load(&manifest.pieces_path)?;
        let model = model::Model::load_for(&manifest.weights_path, Some(&pieces.output_ids()))
            .with_context(|| format!("translator weights {}", manifest.weights_path.display()))?;
        anyhow::ensure!(
            pieces.len() == model.config.vocab,
            "{} pieces for a vocabulary of {}",
            pieces.len(),
            model.config.vocab
        );
        Ok(Self { model, pieces })
    }

    pub fn from_manifest_path(path: &Path) -> Result<Self> {
        let manifest = TranslatorManifest::load(path)?;
        Self::load(&manifest)
    }

    pub fn translate(&self, text: &str) -> Result<String> {
        Ok(self.translate_until(text, &|| false)?.unwrap_or_default())
    }

    pub fn translate_until(&self, text: &str, stop: &dyn Fn() -> bool) -> Result<Option<String>> {
        let mut lines = Vec::new();
        for line in text.trim().lines() {
            let mut said = Vec::new();
            for s in sentences(line) {
                let Some(t) = self.translate_one(s, stop)? else {
                    return Ok(None);
                };
                if !t.is_empty() {
                    said.push(t);
                }
            }
            lines.push(said.join(" "));
        }
        Ok(Some(lines.join("\n")))
    }

    pub fn translate_whole_until(
        &self,
        text: &str,
        stop: &dyn Fn() -> bool,
    ) -> Result<Option<String>> {
        let text = text.trim();
        if text.is_empty() {
            return Ok(Some(String::new()));
        }
        self.translate_one(text, stop)
    }

    fn translate_one(&self, text: &str, stop: &dyn Fn() -> bool) -> Result<Option<String>> {
        if stop() {
            return Ok(None);
        }
        let ids = self.model.source_ids(self.pieces.encode(text));
        let memory = self.model.encode(&ids)?;
        let out = self
            .model
            .beam_until(&memory, BEAM, MAX_NEW_TOKENS, LENGTH_PENALTY, stop);
        Ok(out.map(|out| self.pieces.decode(&out)))
    }
}

const ENDS: &[char] = &['。', '！', '？', '!', '?'];
const OPENS: &[char] = &[
    '「', '『', '（', '(', '【', '〔', '〈', '《', '［', '[', '｛', '{',
];
const CLOSES: &[char] = &[
    '」', '』', '）', ')', '】', '〕', '〉', '》', '］', ']', '｝', '}',
];

fn push_trimmed<'a>(out: &mut Vec<&'a str>, s: &'a str) {
    let s = s.trim();
    if !s.is_empty() {
        out.push(s);
    }
}

pub fn sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut start, mut depth) = (0, 0usize);
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if OPENS.contains(&c) {
            depth += 1;
            continue;
        }
        if CLOSES.contains(&c) {
            depth = depth.saturating_sub(1);
            continue;
        }
        if depth > 0 || !ENDS.contains(&c) {
            continue;
        }
        let mut end = i + c.len_utf8();
        while let Some(&(j, d)) = chars.peek() {
            if !ENDS.contains(&d) && !CLOSES.contains(&d) {
                break;
            }
            end = j + d.len_utf8();
            chars.next();
        }
        push_trimmed(&mut out, &text[start..end]);
        start = end;
    }
    push_trimmed(&mut out, &text[start..]);
    out
}

#[cfg(test)]
mod tests {
    use super::sentences;

    #[test]
    fn a_text_is_translated_a_sentence_at_a_time() {
        assert_eq!(
            sentences("今日は晴れ。明日は雨！ 本当？"),
            ["今日は晴れ。", "明日は雨！", "本当？"]
        );
        assert_eq!(
            sentences("「行くよ。」と言った。それで？"),
            ["「行くよ。」と言った。", "それで？"]
        );
        assert_eq!(sentences("えっ！？そうなの"), ["えっ！？", "そうなの"]);
        assert_eq!(sentences("終わり。」続き"), ["終わり。」", "続き"]);
        assert_eq!(sentences("円周率は3.14です"), ["円周率は3.14です"]);
        assert!(sentences("  ").is_empty());
    }
}
