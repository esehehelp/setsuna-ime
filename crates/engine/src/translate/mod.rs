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
        let text = text.trim();
        if text.is_empty() {
            return Ok(Some(String::new()));
        }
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
