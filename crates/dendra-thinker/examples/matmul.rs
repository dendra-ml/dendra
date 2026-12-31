//! Times one matmul on Burn's CPU backend in f32, f16 and bf16.
use std::time::Instant;

use burn::tensor::{DType, Device, Distribution, Tensor};

fn main() {
    let d = Device::flex();
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let a = Tensor::<2>::random([512, 2048], Distribution::Default, &d).cast(dtype);
        let b = Tensor::<2>::random([2048, 6144], Distribution::Default, &d).cast(dtype);
        let mut best = f64::MAX;
        for _ in 0..4 {
            let t = Instant::now();
            let _ = a.clone().matmul(b.clone()).into_data();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{dtype:?} 512x2048x6144: {:.1} ms, {:.0} GFLOPS", best * 1e3, 2.0 * 512.0 * 2048.0 * 6144.0 / best / 1e9);
    }
}
