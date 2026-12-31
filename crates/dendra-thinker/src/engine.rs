//! The engine thread: owns the model and runs every request on it.
//!
//! Others reach it through channels only, so it never blocks them, and they never block it.
//! v0.1 runs one request at a time; batching comes next.

use std::thread;

use crate::model::qwen3::{KvCache, Qwen3};

/// How to pick the next token.
#[derive(Debug, Clone, Copy, Default)]
pub struct Sampling {
    /// 0 picks the most likely token.
    pub temperature: f32,
    /// 0 or 1 turns it off.
    pub top_p: f32,
    /// 0 turns it off.
    pub top_k: u32,
    pub seed: Option<u64>,
}

/// A request for the engine.
pub struct Job {
    pub prompt: Vec<u32>,
    pub sampling: Sampling,
    pub stop_tokens: Vec<u32>,
    pub max_tokens: u32,
    /// Where the tokens go. When the receiver is gone, the job is cancelled.
    pub events: flume::Sender<Event>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    Stop,
    Length,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    Tokens(Vec<u32>),
    Done { reason: Reason, prompt_tokens: u32, completion_tokens: u32, cached_tokens: u32 },
}

/// Starts the engine thread, which runs until every sender of the inbox is gone.
pub fn spawn(model: Qwen3, end_tokens: Vec<u32>, cpu: Option<usize>) -> flume::Sender<Job> {
    let (inbox, jobs) = flume::unbounded::<Job>();
    thread::Builder::new()
        .name("dendra-engine".into())
        .spawn(move || {
            if let Some(cpu) = cpu {
                pin_to_cpu(cpu);
            }
            let context = model.config().max_position_embeddings;
            let mut cached: Vec<Cached> = Vec::new();
            // Parked here, using no CPU, while there is no work.
            while let Ok(job) = jobs.recv() {
                // Take the entry that shares the longest start with this prompt.
                let best = cached
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, c)| shared_prefix(&c.tokens, &job.prompt))
                    .filter(|(_, c)| shared_prefix(&c.tokens, &job.prompt) > 0)
                    .map(|(i, _)| i);
                let entry = best.map(|i| cached.remove(i)).unwrap_or_default();
                let entry = run(&model, &end_tokens, context, job, entry);
                cached.insert(0, entry);
                cached.truncate(CACHE_ENTRIES);
            }
        })
        .expect("can start the engine thread");
    inbox
}

/// How many conversations keep their KV cache: the main one, and side requests beside it.
const CACHE_ENTRIES: usize = 4;

fn shared_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Prompts run in pieces of this many tokens, so attention never holds one huge matrix.
const PREFILL_CHUNK: usize = 512;

/// The KV cache of a past request, and the tokens it holds. A new request that starts the
/// same way (the next turn of a conversation) reuses it.
#[derive(Default)]
struct Cached {
    tokens: Vec<u32>,
    cache: KvCache,
}

fn run(model: &Qwen3, end_tokens: &[u32], context: usize, job: Job, last: Cached) -> Cached {
    let prompt_tokens = job.prompt.len() as u32;
    if job.prompt.is_empty() || job.prompt.len() >= context {
        let _ = job.events.send(Event::Done {
            reason: Reason::Length,
            prompt_tokens,
            completion_tokens: 0,
            cached_tokens: 0,
        });
        return last;
    }

    // Reuse the longest shared start, but always run at least the prompt's last token.
    let Cached { mut tokens, mut cache } = last;
    let shared = shared_prefix(&tokens, &job.prompt);
    let reused = shared.min(job.prompt.len() - 1);
    if reused == 0 {
        cache = KvCache::default();
    } else {
        cache.truncate(reused);
    }
    tokens.truncate(reused);
    let cached_tokens = reused as u32;
    let done = |reason, completion_tokens| Event::Done { reason, prompt_tokens, completion_tokens, cached_tokens };

    let mut logits = Vec::new();
    for chunk in job.prompt[reused..].chunks(PREFILL_CHUNK) {
        logits = model.forward(chunk, &mut cache);
        tokens.extend_from_slice(chunk);
        if job.events.is_disconnected() {
            return Cached { tokens, cache };
        }
    }

    let mut rng = Rng::new(job.sampling.seed);
    let mut generated = 0u32;
    loop {
        let token = sample(&mut logits, job.sampling, &mut rng);
        generated += 1;
        // A closed channel means the questioner gave up on this request.
        if job.events.send(Event::Tokens(vec![token])).is_err() {
            break;
        }
        if end_tokens.contains(&token) || job.stop_tokens.contains(&token) {
            let _ = job.events.send(done(Reason::Stop, generated));
            break;
        }
        if generated >= job.max_tokens || cache.len() + 1 >= context {
            let _ = job.events.send(done(Reason::Length, generated));
            break;
        }
        logits = model.forward(&[token], &mut cache);
        tokens.push(token);
    }
    // `tokens` lists exactly what `cache` holds.
    Cached { tokens, cache }
}

/// Picks a token: greedy at temperature 0, otherwise top-k, then top-p, then a weighted draw.
pub fn sample(logits: &mut [f32], s: Sampling, rng: &mut Rng) -> u32 {
    if s.temperature <= 0.0 {
        return crate::model::qwen3::argmax(logits);
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    let k = if s.top_k == 0 { logits.len() } else { (s.top_k as usize).min(logits.len()) };
    order.select_nth_unstable_by(k - 1, |a, b| logits[*b].total_cmp(&logits[*a]));
    order.truncate(k);
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    let max = logits[order[0]];
    let mut probs: Vec<f32> = order.iter().map(|&i| ((logits[i] - max) / s.temperature).exp()).collect();
    let sum: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= sum);
    if s.top_p > 0.0 && s.top_p < 1.0 {
        let mut total = 0.0;
        let keep = probs.iter().take_while(|p| {
            let before = total;
            total += **p;
            before < s.top_p
        });
        let n = keep.count().max(1);
        probs.truncate(n);
        order.truncate(n);
    }
    let sum: f32 = probs.iter().sum();
    let mut draw = rng.next_f32() * sum;
    for (i, p) in order.iter().zip(&probs) {
        draw -= p;
        if draw <= 0.0 {
            return *i as u32;
        }
    }
    *order.last().expect("at least one token") as u32
}

/// A small, seedable random number generator (xorshift64*).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: Option<u64>) -> Self {
        let seed = seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(1)
        });
        Self(seed.max(1))
    }

    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / (1u64 << 24) as f32
    }
}

#[cfg(target_os = "linux")]
fn pin_to_cpu(cpu: usize) {
    // SAFETY: `cpu_set_t` is a plain bit set; `sched_setaffinity(0, ..)` applies to this thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        if libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) != 0 {
            eprintln!("dendra: could not pin the engine thread to CPU {cpu}");
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_to_cpu(_cpu: usize) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_takes_the_largest() {
        let mut logits = vec![0.1, 3.0, -1.0, 2.9];
        assert_eq!(sample(&mut logits, Sampling::default(), &mut Rng::new(Some(1))), 1);
    }

    #[test]
    fn top_k_one_is_greedy() {
        let s = Sampling { temperature: 1.0, top_k: 1, ..Default::default() };
        let mut logits = vec![0.1, 3.0, -1.0, 2.9];
        for seed in 1..20 {
            assert_eq!(sample(&mut logits, s, &mut Rng::new(Some(seed))), 1);
        }
    }

    #[test]
    fn same_seed_same_tokens() {
        let s = Sampling { temperature: 1.0, ..Default::default() };
        let logits: Vec<f32> = (0..50).map(|i| (i % 7) as f32).collect();
        let draw = |seed| {
            let mut rng = Rng::new(Some(seed));
            (0..10).map(|_| sample(&mut logits.clone(), s, &mut rng)).collect::<Vec<_>>()
        };
        assert_eq!(draw(42), draw(42));
    }
}
