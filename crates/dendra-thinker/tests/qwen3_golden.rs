//! Compares Qwen3 with Hugging Face transformers. Needs real weights:
//! `DENDRA_QWEN3_DIR=~/models/qwen3-0.6b cargo test --release -p dendra-thinker --test qwen3_golden`

use std::path::PathBuf;

use dendra_thinker::model::qwen3::{KvCache, Qwen3, argmax};
use serde_json::Value;

fn model_dir() -> Option<PathBuf> {
    std::env::var_os("DENDRA_QWEN3_DIR").map(PathBuf::from)
}

fn fixture() -> Value {
    let path = &std::env::var("DENDRA_QWEN3_FIXTURE").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/qwen3-0.6b.json").into());
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

#[test]
fn matches_transformers() {
    let Some(dir) = model_dir() else {
        eprintln!("skipped: DENDRA_QWEN3_DIR is not set");
        return;
    };
    let device = Default::default();
    let model = Qwen3::load(&dir, &device).unwrap();

    for case in fixture()["cases"].as_array().unwrap() {
        let input = ids(&case["input_ids"]);
        let mut cache = KvCache::default();
        let logits = model.forward(&input, &mut cache);

        // The same top-5 tokens, with logits within a small tolerance.
        let top5 = ids(&case["top5_ids"]);
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
        let ours: Vec<u32> = order[..5].iter().map(|&i| i as u32).collect();
        assert_eq!(ours, top5, "top-5 for {:?}", case["text"]);
        for (id, want) in top5.iter().zip(case["top5_logits"].as_array().unwrap()) {
            let got = logits[*id as usize];
            let want = want.as_f64().unwrap() as f32;
            assert!((got - want).abs() < 1e-2, "logit of {id}: {got} vs {want}");
        }

        // Greedy decoding with the KV cache gives the same tokens.
        let want = ids(&case["greedy_ids"]);
        let mut got = vec![argmax(&logits)];
        while got.len() < want.len() {
            let logits = model.forward(&[*got.last().unwrap()], &mut cache);
            got.push(argmax(&logits));
        }
        assert_eq!(got, want, "greedy for {:?}", case["text"]);
    }
}
