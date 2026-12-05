pub mod model;
pub mod spm;

use std::path::Path;

use anyhow::{Context, Result};
use setsuna_artifact::TranslatorManifest;

pub const MAX_NEW_TOKENS: usize = 192;

pub struct Translator {
    model: model::Model,
    pieces: spm::Unigram,
}

impl Translator {
    pub fn load(manifest: &TranslatorManifest) -> Result<Self> {
        let model = model::Model::load(&manifest.weights_path)
            .with_context(|| format!("translator weights {}", manifest.weights_path.display()))?;
        let pieces = spm::Unigram::load(&manifest.pieces_path)?;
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
        let text = text.trim();
        if text.is_empty() {
            return Ok(String::new());
        }
        let ids = self.model.source_ids(self.pieces.encode(text));
        let memory = self.model.encode(&ids)?;
        let out = self.model.greedy(&memory, MAX_NEW_TOKENS);
        Ok(self.pieces.decode(&out))
    }
}
