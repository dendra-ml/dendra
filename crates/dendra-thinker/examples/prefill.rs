//! Times prompt processing in 512-token chunks as the context grows.
//! `cargo run --release -p dendra-thinker --example prefill -- <model dir> [tokens]`

use std::{path::PathBuf, time::Instant};

use dendra_thinker::model::qwen3::{KvCache, Qwen3};

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("model dir"));
    let total: usize = args.next().map(|n| n.parse().unwrap()).unwrap_or(4096);
    let model = Qwen3::load(&dir, &burn::tensor::Device::flex()).unwrap();
    let tokens: Vec<u32> = (0..total as u32).map(|i| 1000 + i % 5000).collect();
    let mut cache = KvCache::default();
    let start = Instant::now();
    for (i, chunk) in tokens.chunks(512).enumerate() {
        let t = Instant::now();
        model.forward(chunk, &mut cache);
        let s = t.elapsed().as_secs_f64();
        println!("chunk {i:>3} at {:>6}: {:.2}s ({:.0} tok/s)", i * 512, s, chunk.len() as f64 / s);
    }
    let s = start.elapsed().as_secs_f64();
    println!("total {total} tokens: {s:.1}s ({:.0} tok/s)", total as f64 / s);
}
