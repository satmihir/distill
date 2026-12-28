mod bert;
mod weights;
mod words;

use crate::error::Error;
use bert::Bert;
use serde::Deserialize;
use std::path::Path;
use weights::Weights;
use words::Words;

/// Embedder turns text into vectors that are near each other when the texts mean similar things.
/// It runs a BERT model on one processor core, in the thread that calls it.
pub struct Embedder {
    words: Words,
    bert: Bert,
}

/// Shape is what `config.json` says of a model.
#[derive(Deserialize)]
struct Shape {
    hidden_size: usize,
    intermediate_size: usize,
    max_position_embeddings: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
}

impl Embedder {
    /// Open reads a model from a folder with its `config.json`, `tokenizer.json` and
    /// `model.safetensors`, as published on Hugging Face. The model has to take lowercase text and
    /// give a text's vector at its first token, as `BAAI/bge-small-en-v1.5` does.
    pub fn open(dir: impl AsRef<Path>) -> Result<Embedder, Error> {
        #[cfg(target_arch = "x86_64")]
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            let reason = "a model runs only on a processor with AVX2 and FMA";
            return Err(Error::Refused(reason.into()));
        }
        let dir = dir.as_ref();
        let shape: Shape = crate::file::read(&dir.join("config.json"))?
            .ok_or_else(|| Error::Store(format!("{} has no config.json", dir.display())))?;
        let weights = Weights::open(&dir.join("model.safetensors"))?;
        let bert = Bert::new(&shape, &weights)?;
        Ok(Embedder {
            words: Words::open(&dir.join("tokenizer.json"), bert.known())?,
            bert,
        })
    }

    /// Vectors embeds each text, as a History asks of its caller. Of a long text it reads the
    /// beginning, about 2,000 characters.
    pub fn vectors(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        let longest = self.bert.longest();
        let vector = |text: &&str| self.bert.run(&self.words.tokens(text, longest));
        texts.iter().map(vector).collect()
    }
}
