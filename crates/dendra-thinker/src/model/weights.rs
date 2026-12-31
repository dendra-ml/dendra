//! Loads safetensors weights into Burn tensors.

use std::{fs::File, path::Path};

use burn::tensor::{Device, Tensor, TensorData};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use crate::Error;

/// A memory-mapped safetensors file.
pub struct Weights {
    mmap: Mmap,
}

impl Weights {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let file = File::open(path).map_err(|e| Error::Io(path.display().to_string(), e))?;
        // SAFETY: the file is opened read-only and is not modified while mapped.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| Error::Io(path.display().to_string(), e))?;
        Ok(Self { mmap })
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
        let st = SafeTensors::deserialize(&self.mmap).map_err(|e| Error::Weights(e.to_string()))?;
        let view = st.tensor(name).map_err(|_| Error::MissingTensor(name.to_string()))?;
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
        SafeTensors::deserialize(&self.mmap)
            .map(|st| st.tensor(name).is_ok())
            .unwrap_or(false)
    }
}
