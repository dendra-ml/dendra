//! Dendra's thinker: runs the model and owns the KV cache.

pub mod model;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}: {1}")]
    Io(String, std::io::Error),
    #[error("bad model config: {0}")]
    Config(String),
    #[error("bad weights: {0}")]
    Weights(String),
    #[error("missing tensor {0}")]
    MissingTensor(String),
}
