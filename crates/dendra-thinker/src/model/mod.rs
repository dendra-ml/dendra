//! Model code. Each model reads its own `config.json` and safetensors weights.

pub mod qwen3;
mod weights;

pub use weights::Weights;
