//! Loads safetensors weights into Burn tensors.

use std::{fs::File, path::Path};

use burn::tensor::{Device, Tensor, TensorData};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use crate::Error;

/// Memory-mapped safetensors files: one `model.safetensors`, or the shards listed in
/// `model.safetensors.index.json`.
pub struct Weights {
    files: Vec<Mmap>,
}

impl Weights {
    /// Opens the weights in a model directory.
    pub fn open_dir(dir: &Path) -> Result<Self, Error> {
        let single = dir.join("model.safetensors");
        if single.exists() {
            return Ok(Self { files: vec![map(&single)?] });
        }
        let index = dir.join("model.safetensors.index.json");
        let text = std::fs::read_to_string(&index).map_err(|e| Error::Io(index.display().to_string(), e))?;
        let index: serde_json::Value = serde_json::from_str(&text).map_err(|e| Error::Weights(e.to_string()))?;
        let mut names: Vec<&str> = index["weight_map"]
            .as_object()
            .ok_or_else(|| Error::Weights("the index has no weight_map".into()))?
            .values()
            .filter_map(|v| v.as_str())
            .collect();
        names.sort_unstable();
        names.dedup();
        let files = names.iter().map(|n| map(&dir.join(n))).collect::<Result<_, _>>()?;
        Ok(Self { files })
    }

    /// Reads one tensor as `f32`, checking its rank.
    pub fn get<const D: usize>(&self, name: &str, device: &Device) -> Result<Tensor<D>, Error> {
        let (values, shape) = self.read(name, D)?;
        Ok(Tensor::from_data(TensorData::new(values, shape), device))
    }

    /// Reads a matrix `[rows, cols]` and stores it transposed, as `[cols, rows]`, laid out in
    /// memory that way, so matmuls read it contiguously.
    pub fn get_transposed(&self, name: &str, device: &Device) -> Result<Tensor<2>, Error> {
        let (values, shape) = self.read(name, 2)?;
        let (rows, cols) = (shape[0], shape[1]);
        let mut t = vec![0.0f32; values.len()];
        for r in 0..rows {
            for c in 0..cols {
                t[c * rows + r] = values[r * cols + c];
            }
        }
        Ok(Tensor::from_data(TensorData::new(t, [cols, rows]), device))
    }

    fn read(&self, name: &str, rank: usize) -> Result<(Vec<f32>, Vec<usize>), Error> {
        let view = self
            .files
            .iter()
            .filter_map(|m| SafeTensors::deserialize(m).ok())
            .find_map(|st| st.tensor(name).ok())
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        let shape = view.shape().to_vec();
        if shape.len() != rank {
            return Err(Error::Weights(format!("{name}: expected rank {rank}, got {shape:?}")));
        }
        let bytes = view.data();
        let values: Vec<f32> = match view.dtype() {
            Dtype::BF16 => bytes
                .chunks_exact(2)
                .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            Dtype::F16 => bytes
                .chunks_exact(2)
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            Dtype::F32 => bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            other => return Err(Error::Weights(format!("{name}: unsupported dtype {other:?}"))),
        };
        Ok((values, shape))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.files
            .iter()
            .filter_map(|m| SafeTensors::deserialize(m).ok())
            .any(|st| st.tensor(name).is_ok())
    }
}

fn map(path: &Path) -> Result<Mmap, Error> {
    let file = File::open(path).map_err(|e| Error::Io(path.display().to_string(), e))?;
    // SAFETY: the file is opened read-only and is not modified while mapped.
    unsafe { Mmap::map(&file) }.map_err(|e| Error::Io(path.display().to_string(), e))
}
