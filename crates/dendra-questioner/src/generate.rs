//! Runs one generation on the thinker and turns its tokens into text, watching for stop
//! strings. Dropping the receiver, or reaching a stop string, ends the gRPC stream, which
//! cancels the request in the thinker.

use std::rc::Rc;

use dendra_proto::{GenerateRequest, Sampling, done, generate_event};
use futures_util::StreamExt;

use crate::{State, text::Detokenizer};

pub struct Generation {
    pub prompt: Vec<u32>,
    pub sampling: Sampling,
    pub max_tokens: u32,
    pub stop: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Usage {
    pub prompt: u32,
    pub completion: u32,
    pub cached: u32,
}

#[derive(Debug, Clone)]
pub enum Finish {
    /// The model ended its answer.
    End,
    /// `max_tokens`, or the context is full.
    Length,
    /// One of the request's stop strings.
    StopString(String),
}

pub enum Out {
    Text(String),
    Finish(Finish, Usage),
    Error(String),
}

pub fn start(state: Rc<State>, g: Generation) -> flume::Receiver<Out> {
    let (tx, rx) = flume::unbounded();
    compio::runtime::spawn(async move {
        if let Err(e) = run(&state, g, &tx).await {
            let _ = tx.send(Out::Error(e));
        }
    })
    .detach();
    rx
}

async fn run(state: &State, g: Generation, tx: &flume::Sender<Out>) -> Result<(), String> {
    let started = std::time::Instant::now();
    let request = GenerateRequest {
        prompt: g.prompt.clone(),
        sampling: Some(g.sampling),
        stop_tokens: vec![],
        max_tokens: g.max_tokens,
    };
    let mut stream = state
        .client
        .generate(request)
        .await
        .map_err(|s| format!("thinker: {}", s.message()))?
        .into_inner();
    let mut detok = Detokenizer::default();
    let mut held = String::new();
    let hold = g.stop.iter().map(|s| s.chars().count()).max().unwrap_or(1).saturating_sub(1);
    let mut completion = 0;

    while let Some(event) = stream.next().await {
        let event = event.map_err(|s| format!("thinker: {}", s.message()))?;
        match event.event {
            Some(generate_event::Event::Tokens(t)) => {
                completion += t.ids.len() as u32;
                held.push_str(&detok.push(&state.text, &t.ids));
                if let Some(stop) = find_stop(&mut held, &g.stop) {
                    send_text(tx, std::mem::take(&mut held));
                    let usage = Usage { prompt: g.prompt.len() as u32, completion, cached: 0 };
                    let _ = tx.send(Out::Finish(Finish::StopString(stop), usage));
                    return Ok(()); // Dropping the stream cancels the rest.
                }
                // Keep back what could still be the start of a stop string.
                let keep_from = held.char_indices().rev().nth(hold.saturating_sub(1)).map(|(i, _)| i);
                let ready = match (hold, keep_from) {
                    (0, _) => std::mem::take(&mut held),
                    (_, Some(i)) => {
                        let rest = held.split_off(i);
                        std::mem::replace(&mut held, rest)
                    }
                    (_, None) => String::new(),
                };
                if !send_text(tx, ready) {
                    return Ok(()); // The client is gone.
                }
            }
            Some(generate_event::Event::Done(d)) => {
                held.push_str(&detok.finish(&state.text));
                let usage = Usage { prompt: d.prompt_tokens, completion: d.completion_tokens, cached: d.cached_tokens };
                eprintln!(
                    "dendra-questioner: done: {} prompt tokens ({} cached), {} generated, {:.1?}",
                    usage.prompt,
                    usage.cached,
                    usage.completion,
                    started.elapsed()
                );
                let finish = match find_stop(&mut held, &g.stop) {
                    Some(stop) => Finish::StopString(stop),
                    None if d.reason == done::Reason::Length as i32 => Finish::Length,
                    None => Finish::End,
                };
                send_text(tx, held);
                let _ = tx.send(Out::Finish(finish, usage));
                return Ok(());
            }
            None => {}
        }
    }
    Err("thinker: the stream ended early".into())
}

/// Cuts `text` at the first stop string, returning which one it was.
fn find_stop(text: &mut String, stops: &[String]) -> Option<String> {
    let (at, stop) = stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()).map(|i| (i, s)))
        .min_by_key(|(i, _)| *i)?;
    text.truncate(at);
    Some(stop.clone())
}

fn send_text(tx: &flume::Sender<Out>, text: String) -> bool {
    text.is_empty() || tx.send(Out::Text(text)).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_at_the_first_stop() {
        let mut t = "hello\nUser: hi".to_string();
        assert_eq!(find_stop(&mut t, &["User:".into(), "\n".into()]), Some("\n".into()));
        assert_eq!(t, "hello");
    }
}
