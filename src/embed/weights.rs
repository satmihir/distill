use crate::error::Error;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

/// Weights are a model's numbers in a safetensors file: the length of a header, the header, which
/// says in JSON where each tensor is, and the tensors.
pub(super) struct Weights {
    tensors: HashMap<String, Tensor>,
    data: Vec<u8>,
}

#[derive(Deserialize)]
struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: (usize, usize),
}

impl Weights {
    pub fn open(path: &Path) -> Result<Weights, Error> {
        let mut data = std::fs::read(path)?;
        let cut = || damaged("it is cut short");
        let length = data.first_chunk().copied().ok_or_else(cut)?;
        let start = usize::try_from(u64::from_le_bytes(length))
            .ok()
            .and_then(|length| length.checked_add(8))
            .ok_or_else(cut)?;
        let header = data.get(8..start).ok_or_else(cut)?;
        let mut header: HashMap<String, serde_json::Value> =
            serde_json::from_slice(header).map_err(damaged)?;
        header.remove("__metadata__");
        let tensors = header
            .into_iter()
            .map(|(name, tensor)| Ok((name, serde_json::from_value(tensor)?)))
            .collect::<Result<_, serde_json::Error>>()
            .map_err(damaged)?;
        data.drain(..start);
        Ok(Weights { tensors, data })
    }

    /// Get gives a tensor that has to have a shape.
    pub fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Error> {
        let wrong = || {
            damaged(format!(
                "it has no {name} of numbers in the shape {shape:?}"
            ))
        };
        let tensor = self.tensors.get(name).ok_or_else(wrong)?;
        let (start, end) = tensor.data_offsets;
        let bytes = self.data.get(start..end).ok_or_else(wrong)?;
        let size = 4 * shape.iter().product::<usize>();
        if tensor.dtype != "F32" || tensor.shape != shape || bytes.len() != size {
            return Err(wrong());
        }
        let numbers = bytes.chunks_exact(4);
        Ok(numbers
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect())
    }

    /// Rows is how many rows a tensor has.
    pub fn rows(&self, name: &str) -> usize {
        let tensor = self.tensors.get(name);
        tensor.map_or(0, |tensor| tensor.shape.first().copied().unwrap_or(0))
    }

    /// Id tells models apart by their numbers. It is FNV-1a over eight bytes at a time.
    pub fn id(&self) -> u64 {
        self.data
            .chunks_exact(8)
            .fold(0xcbf2_9ce4_8422_2325, |id, bytes| {
                (id ^ u64::from_le_bytes(bytes.try_into().unwrap())).wrapping_mul(0x100_0000_01b3)
            })
    }
}

fn damaged(reason: impl std::fmt::Display) -> Error {
    Error::Store(format!("model.safetensors: {reason}"))
}
