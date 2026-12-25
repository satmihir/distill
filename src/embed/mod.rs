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
    model: u64,
}

/// Vector says where a text's meaning lies. It has length 1, and compares only with vectors of the
/// same model.
#[derive(Clone, Debug, PartialEq)]
pub struct Vector {
    pub(crate) model: u64,
    pub(crate) values: Vec<f32>,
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
            model: weights.id(),
        })
    }

    /// Model tells this model from others by its numbers.
    pub(crate) fn model(&self) -> u64 {
        self.model
    }

    /// Vector embeds a text. Of a long one it reads the beginning, about 2,000 characters.
    pub fn vector(&self, text: &str) -> Vector {
        let tokens = self.words.tokens(text, self.bert.longest());
        Vector {
            model: self.model,
            values: self.bert.run(&tokens),
        }
    }
}
