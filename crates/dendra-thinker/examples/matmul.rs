//! Times one matmul on Burn's CPU backend.
use std::time::Instant;

use burn::tensor::{Device, Distribution, Tensor};

fn main() {
    let d = Device::flex();
    let a = Tensor::<2>::random([512, 1024], Distribution::Default, &d);
    let b = Tensor::<2>::random([1024, 3072], Distribution::Default, &d);
    for _ in 0..3 {
        let t = Instant::now();
        let c = a.clone().matmul(b.clone());
        let _ = c.into_data();
        let s = t.elapsed().as_secs_f64();
        println!("matmul 512x1024x3072: {:.1} ms, {:.0} GFLOPS", s * 1e3, 2.0 * 512.0 * 1024.0 * 3072.0 / s / 1e9);
    }
}
