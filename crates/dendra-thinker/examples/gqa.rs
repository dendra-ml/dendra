//! Does Burn's attention take fewer key/value heads than query heads (grouped-query)?
use burn::tensor::{Device, Distribution, Tensor, module::attention, ops::AttentionModuleOptions};

fn main() {
    let d = Device::flex();
    let q = Tensor::<4>::random([1, 16, 4, 128], Distribution::Default, &d);
    let k = Tensor::<4>::random([1, 8, 64, 128], Distribution::Default, &d);
    let v = Tensor::<4>::random([1, 8, 64, 128], Distribution::Default, &d);
    let opts = AttentionModuleOptions { is_causal: true, ..Default::default() };
    let gqa = std::panic::catch_unwind(|| attention(q.clone(), k.clone(), v.clone(), None, None, None, opts));
    let rep = |x: Tensor<4>| x.unsqueeze_dim::<5>(2).expand([1, 8, 2, 64, 128]).reshape([1, 16, 64, 128]);
    let full = attention(q.clone(), rep(k), rep(v), None, None, None, opts);
    match gqa {
        Ok(out) => println!("gqa supported, max diff {}", (out - full).abs().max().into_scalar::<f32>()),
        Err(_) => println!("gqa not supported"),
    }
}
