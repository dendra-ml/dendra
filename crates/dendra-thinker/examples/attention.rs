//! Times the pieces of one attention layer on Burn's CPU backend for a 512-token chunk.
use std::time::Instant;

use burn::tensor::{
    Device, Distribution, Tensor,
    module::attention,
    ops::{AttentionModuleOptions, CausalAlignment},
};

fn time<T>(name: &str, f: impl Fn() -> T) -> T {
    let mut best = f64::MAX;
    let mut out = None;
    for _ in 0..3 {
        let t = Instant::now();
        out = Some(f());
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("{name}: {:.1} ms", best * 1e3);
    out.unwrap()
}

fn main() {
    let d = Device::flex();
    let opts = AttentionModuleOptions { is_causal: true, causal_alignment: CausalAlignment::BottomRight, ..Default::default() };
    for ctx in [512, 4096] {
        println!("-- context {ctx}");
        let q = Tensor::<4>::random([1, 16, 512, 128], Distribution::Default, &d);
        let k = Tensor::<4>::random([1, 8, ctx, 128], Distribution::Default, &d);
        let v = Tensor::<4>::random([1, 8, ctx, 128], Distribution::Default, &d);
        let kr = time("repeat_kv k", || {
            k.clone().unsqueeze_dim::<5>(2).expand([1, 8, 2, ctx, 128]).reshape([1, 16, ctx, 128]).into_data();
            k.clone().unsqueeze_dim::<5>(2).expand([1, 8, 2, ctx, 128]).reshape([1, 16, ctx, 128])
        });
        let vr = v.clone().unsqueeze_dim::<5>(2).expand([1, 8, 2, ctx, 128]).reshape([1, 16, ctx, 128]);
        time("attention", || attention(q.clone(), kr.clone(), vr.clone(), None, None, None, opts).into_data());
        time("cat kv", || Tensor::cat(vec![k.clone(), k.clone().narrow(2, 0, 512)], 2).into_data());
        let x = Tensor::<3>::random([1, 512, 1024], Distribution::Default, &d);
        time("rms norm", || {
            let rms = (x.clone().square().mean_dim(2) + 1e-6).sqrt();
            (x.clone() / rms).into_data()
        });
    }
}
