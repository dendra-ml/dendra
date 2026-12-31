//! Runs the engine thread on real weights: greedy output matches transformers, and a repeated
//! prompt reuses the cache without changing the answer.
//! `DENDRA_QWEN3_DIR=~/models/qwen3-0.6b cargo test --release -p dendra-thinker --test engine_golden`

use std::path::PathBuf;

use dendra_thinker::{
    engine::{self, Event, Job, Sampling},
    model::qwen3::{KvCache, Qwen3, argmax},
};
use serde_json::Value;

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

fn generate(inbox: &flume::Sender<Job>, prompt: &[u32], max_tokens: u32) -> (Vec<u32>, u32) {
    let (events, rx) = flume::unbounded();
    let job = Job { prompt: prompt.to_vec(), sampling: Sampling::default(), stop_tokens: vec![], max_tokens, events };
    inbox.send(job).unwrap();
    let mut out = vec![];
    for event in rx.iter() {
        match event {
            Event::Tokens(t) => out.extend(t),
            Event::Done { cached_tokens, .. } => return (out, cached_tokens),
        }
    }
    panic!("no Done event");
}

#[test]
fn engine_matches_transformers_and_reuses_the_prefix() {
    let Some(dir) = std::env::var_os("DENDRA_QWEN3_DIR").map(PathBuf::from) else {
        eprintln!("skipped: DENDRA_QWEN3_DIR is not set");
        return;
    };
    let path = &std::env::var("DENDRA_QWEN3_FIXTURE").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/qwen3-0.6b.json").into());
    let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = &fixture["cases"][0];
    let prompt = ids(&case["input_ids"]);
    let want = ids(&case["greedy_ids"]);
    let device = Default::default();

    // A prompt run in two pieces gives the same next token as in one.
    let model = Qwen3::load(&dir, &device).unwrap();
    let mut cache = KvCache::default();
    let half = prompt.len() / 2;
    model.forward(&prompt[..half], &mut cache);
    assert_eq!(argmax(&model.forward(&prompt[half..], &mut cache)), want[0]);

    let inbox = engine::spawn(model, vec![], None);
    let (first, cached) = generate(&inbox, &prompt, want.len() as u32);
    assert_eq!((first.as_slice(), cached), (want.as_slice(), 0));

    // The same prompt again: all but its last token come from the cache.
    let (again, cached) = generate(&inbox, &prompt, want.len() as u32);
    assert_eq!(again, want);
    assert_eq!(cached as usize, prompt.len() - 1);

    // The next turn: the prompt plus the answer so far reuses everything before it.
    let mut longer = prompt.clone();
    longer.extend_from_slice(&want[..4]);
    let (next, cached) = generate(&inbox, &longer, 4);
    assert_eq!(next, want[4..8]);
    assert_eq!(cached as usize, longer.len() - 1);

    // A side request in between doesn't evict the conversation.
    let other = ids(&fixture["cases"][1]["input_ids"]);
    let (side, _) = generate(&inbox, &other, 2);
    assert_eq!(side, ids(&fixture["cases"][1]["greedy_ids"])[..2]);
    let (again, cached) = generate(&inbox, &longer, 4);
    assert_eq!(again, want[4..8]);
    assert_eq!(cached as usize, longer.len() - 1);
}
