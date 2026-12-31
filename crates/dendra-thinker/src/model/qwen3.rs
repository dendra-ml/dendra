//! Qwen3 dense models (0.6B–32B), following Hugging Face's `Qwen3ForCausalLM`.

use std::path::Path;

use burn::tensor::{
    DType, Device, Int, Tensor, TensorData,
    activation::silu,
    module::attention,
    ops::{AttentionModuleOptions, CausalAlignment},
};
use serde::Deserialize;

use super::Weights;
use crate::Error;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

impl Config {
    pub fn load(dir: &Path) -> Result<Self, Error> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| Error::Io(path.display().to_string(), e))?;
        serde_json::from_str(&text).map_err(|e| Error::Config(e.to_string()))
    }
}

/// Linear layers keep their weights and multiply in this type. f16 is about 4x faster on Arm
/// CPUs, but Burn's CPU kernels lose enough precision that greedy output drifts from
/// transformers after a few tokens, so this stays f32 for now.
const MATMUL_DTYPE: DType = DType::F32;

/// A linear layer stored as `[d_in, d_out]`, so `forward` is one matmul.
struct Linear {
    weight: Tensor<2>,
}

impl Linear {
    fn load(w: &Weights, name: &str, device: &Device) -> Result<Self, Error> {
        // Safetensors stores PyTorch's `[d_out, d_in]`.
        let weight = w.get_transposed(&format!("{name}.weight"), device)?.cast(MATMUL_DTYPE);
        Ok(Self { weight })
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        // A plain 2D matmul: `[batch * seq, d_in] x [d_in, d_out]`.
        let [b, s, d] = x.dims();
        let [_, d_out] = self.weight.dims();
        let x = x.reshape([b * s, d]).cast(MATMUL_DTYPE);
        x.matmul(self.weight.clone()).cast(DType::F32).reshape([b, s, d_out])
    }
}

/// Root-mean-square norm over the last dimension.
struct RmsNorm {
    weight: Tensor<1>,
    eps: f64,
}

impl RmsNorm {
    fn load(w: &Weights, name: &str, eps: f64, device: &Device) -> Result<Self, Error> {
        Ok(Self { weight: w.get::<1>(&format!("{name}.weight"), device)?, eps })
    }

    fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let rms = (x.clone().square().mean_dim(D - 1) + self.eps).sqrt();
        (x / rms) * self.weight.clone().unsqueeze()
    }
}

struct Layer {
    input_norm: RmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    post_norm: RmsNorm,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

/// The keys and values of one sequence, per layer, in buffers `[1, kv_heads, capacity, head_dim]`
/// that new positions are written into. Only the first `len` positions are valid.
#[derive(Default)]
pub struct KvCache {
    layers: Vec<Option<(Tensor<4>, Tensor<4>)>>,
    len: usize,
}

/// Buffers grow by doubling, at least to this many positions.
const MIN_CAPACITY: usize = 512;

/// Writes `new` (`[1, h, seq, d]`) at position `at` of `buf`, growing it if needed, and returns
/// the buffer and a view of its first `at + seq` positions.
fn append(buf: Option<Tensor<4>>, new: Tensor<4>, at: usize) -> (Tensor<4>, Tensor<4>) {
    let [b, h, seq, d] = new.dims();
    let end = at + seq;
    let buf = match buf {
        Some(buf) if buf.dims()[2] >= end => buf,
        old => {
            let capacity = end.max(MIN_CAPACITY).next_power_of_two();
            let grown = Tensor::<4>::zeros([b, h, capacity, d], &new.device());
            match old {
                Some(old) if at > 0 => grown.slice_assign([0..b, 0..h, 0..at, 0..d], old.narrow(2, 0, at)),
                _ => grown,
            }
        }
    };
    let buf = buf.slice_assign([0..b, 0..h, at..end, 0..d], new);
    let view = buf.clone().narrow(2, 0, end);
    (buf, view)
}

impl KvCache {
    /// How many positions the cache holds.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Keeps only the first `len` positions.
    pub fn truncate(&mut self, len: usize) {
        // Positions past `len` are simply overwritten later.
        self.len = self.len.min(len);
    }
}

pub struct Qwen3 {
    config: Config,
    embed: Tensor<2>,
    layers: Vec<Layer>,
    norm: RmsNorm,
    lm_head: Tensor<2>,
    inv_freq: Vec<f32>,
    device: Device,
}

impl Qwen3 {
    /// Loads `config.json` and `model.safetensors` from a model directory.
    pub fn load(dir: &Path, device: &Device) -> Result<Self, Error> {
        let config = Config::load(dir)?;
        let w = Weights::open_dir(dir)?;
        let eps = config.rms_norm_eps;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("model.layers.{i}");
            layers.push(Layer {
                input_norm: RmsNorm::load(&w, &format!("{p}.input_layernorm"), eps, device)?,
                q_proj: Linear::load(&w, &format!("{p}.self_attn.q_proj"), device)?,
                k_proj: Linear::load(&w, &format!("{p}.self_attn.k_proj"), device)?,
                v_proj: Linear::load(&w, &format!("{p}.self_attn.v_proj"), device)?,
                o_proj: Linear::load(&w, &format!("{p}.self_attn.o_proj"), device)?,
                q_norm: RmsNorm::load(&w, &format!("{p}.self_attn.q_norm"), eps, device)?,
                k_norm: RmsNorm::load(&w, &format!("{p}.self_attn.k_norm"), eps, device)?,
                post_norm: RmsNorm::load(&w, &format!("{p}.post_attention_layernorm"), eps, device)?,
                gate_proj: Linear::load(&w, &format!("{p}.mlp.gate_proj"), device)?,
                up_proj: Linear::load(&w, &format!("{p}.mlp.up_proj"), device)?,
                down_proj: Linear::load(&w, &format!("{p}.mlp.down_proj"), device)?,
            });
        }
        let embed = w.get::<2>("model.embed_tokens.weight", device)?;
        let lm_head = if config.tie_word_embeddings || !w.contains("lm_head.weight") {
            w.get_transposed("model.embed_tokens.weight", device)?
        } else {
            w.get_transposed("lm_head.weight", device)?
        };
        let half = config.head_dim / 2;
        let inv_freq = (0..half)
            .map(|i| (config.rope_theta.powf(-((2 * i) as f64) / config.head_dim as f64)) as f32)
            .collect();
        Ok(Self {
            norm: RmsNorm::load(&w, "model.norm", eps, device)?,
            config,
            embed,
            layers,
            lm_head,
            inv_freq,
            device: device.clone(),
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Runs `tokens` after what `cache` holds, appends their keys and values to it, and returns
    /// the logits of the last token.
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache) -> Vec<f32> {
        let c = &self.config;
        let seq = tokens.len();
        let start = cache.len;
        if cache.layers.is_empty() {
            cache.layers = (0..c.num_hidden_layers).map(|_| None).collect();
        }
        let ids = Tensor::<1, Int>::from_data(
            TensorData::new(tokens.iter().map(|&t| t as i64).collect(), [seq]),
            &self.device,
        );
        let mut x: Tensor<3> = self.embed.clone().select(0, ids).unsqueeze();
        let (cos, sin) = self.rope_tables(start, seq);
        let options = AttentionModuleOptions {
            is_causal: true,
            causal_alignment: CausalAlignment::BottomRight,
            ..Default::default()
        };

        let profile = std::env::var_os("DENDRA_PROFILE").is_some();
        let mut prof = Profile::new(profile);
        for (layer, slot) in self.layers.iter().zip(cache.layers.iter_mut()) {
            let h = layer.input_norm.forward(x.clone());
            prof.mark("norm", &h);
            let q = layer.q_proj.forward(h.clone()).reshape([1, seq, c.num_attention_heads, c.head_dim]);
            let k = layer.k_proj.forward(h.clone()).reshape([1, seq, c.num_key_value_heads, c.head_dim]);
            let v = layer.v_proj.forward(h).reshape([1, seq, c.num_key_value_heads, c.head_dim]);
            prof.mark("qkv matmul", &v);
            let q = rope(layer.q_norm.forward(q).swap_dims(1, 2), &cos, &sin);
            let k = rope(layer.k_norm.forward(k).swap_dims(1, 2), &cos, &sin);
            let v = v.swap_dims(1, 2);
            prof.mark("qk norm + rope", &k);
            let (kb, vb) = match slot.take() {
                Some((kb, vb)) => (Some(kb), Some(vb)),
                None => (None, None),
            };
            let (kb, k) = append(kb, k, start);
            let (vb, v) = append(vb, v, start);
            *slot = Some((kb, vb));
            prof.mark("kv cat", &v);
            let a = attention(q, k, v, None, None, None, options);
            prof.mark("attention", &a);
            let a = a.swap_dims(1, 2).reshape([1, seq, c.num_attention_heads * c.head_dim]);
            x = x + layer.o_proj.forward(a);
            prof.mark("o matmul", &x);

            let h = layer.post_norm.forward(x.clone());
            prof.mark("norm", &h);
            let mlp = silu(layer.gate_proj.forward(h.clone())) * layer.up_proj.forward(h);
            x = x + layer.down_proj.forward(mlp);
            prof.mark("mlp matmul", &x);
        }
        prof.print();
        cache.len += seq;

        let last = self.norm.forward(x.narrow(1, seq - 1, 1)).reshape([1, c.hidden_size]);
        let logits = last.matmul(self.lm_head.clone());
        logits.into_data().try_to_vec::<f32>().expect("logits are f32")
    }

    /// `cos` and `sin` for positions `start..start + seq`, shaped `[1, 1, seq, head_dim]`.
    fn rope_tables(&self, start: usize, seq: usize) -> (Tensor<4>, Tensor<4>) {
        let d = self.config.head_dim;
        let mut cos = Vec::with_capacity(seq * d);
        let mut sin = Vec::with_capacity(seq * d);
        for p in start..start + seq {
            for _ in 0..2 {
                for f in &self.inv_freq {
                    let angle = p as f32 * f;
                    cos.push(angle.cos());
                    sin.push(angle.sin());
                }
            }
        }
        let t = |v| Tensor::<4>::from_data(TensorData::new(v, [1, 1, seq, d]), &self.device);
        (t(cos), t(sin))
    }
}

/// Rotary position embedding, in Hugging Face's "rotate half" layout.
fn rope(x: Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>) -> Tensor<4> {
    let [_, _, _, d] = x.dims();
    let x1 = x.clone().narrow(3, 0, d / 2);
    let x2 = x.clone().narrow(3, d / 2, d / 2);
    let rotated = Tensor::cat(vec![x2.neg(), x1], 3);
    x * cos.clone() + rotated * sin.clone()
}

/// Index of the largest logit.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// Optional timing of a forward pass's parts (`DENDRA_PROFILE=1`). Each mark waits for the
/// tensor, so it slows the pass a little.
struct Profile {
    on: bool,
    last: std::time::Instant,
    parts: Vec<(&'static str, f64)>,
}

impl Profile {
    fn new(on: bool) -> Self {
        Self { on, last: std::time::Instant::now(), parts: vec![] }
    }

    fn mark<const D: usize>(&mut self, name: &'static str, t: &Tensor<D>) {
        if !self.on {
            return;
        }
        let _ = t.clone().into_data();
        let s = self.last.elapsed().as_secs_f64();
        match self.parts.iter_mut().find(|(n, _)| *n == name) {
            Some((_, total)) => *total += s,
            None => self.parts.push((name, s)),
        }
        self.last = std::time::Instant::now();
    }

    fn print(&self) {
        if self.on {
            let parts: Vec<String> = self.parts.iter().map(|(n, s)| format!("{n} {s:.2}s")).collect();
            eprintln!("profile: {}", parts.join(", "));
        }
    }
}
