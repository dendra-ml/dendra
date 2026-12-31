//! The HTTP APIs: OpenAI (chat completions, completions, models) and Anthropic (messages,
//! count_tokens). Both become the same token request for the thinker.

use std::{convert::Infallible, rc::Rc, time::SystemTime};

use bytes::Bytes;
use dendra_proto::Sampling;
use futures_util::StreamExt;
use http::{Method, Request, Response, StatusCode, header};
use http_body_util::{BodyExt, Full, StreamBody, combinators::UnsyncBoxBody};
use hyper::body::{Frame, Incoming};
use serde_json::{Value, json};

use crate::{
    State,
    generate::{self, Finish, Generation, Out, Usage},
    tools::{Splitter, ToolCall},
};

pub type Body = UnsyncBoxBody<Bytes, Infallible>;

/// The largest request body we read.
const MAX_BODY: usize = 32 << 20;

#[derive(Clone, Copy, PartialEq)]
enum Api {
    OpenAi,
    Anthropic,
}

pub async fn handle(state: Rc<State>, request: Request<Incoming>) -> Result<Response<Body>, Infallible> {
    let path = request.uri().path().to_string();
    let method = request.method().clone();
    let api = if path.starts_with("/v1/messages") { Api::Anthropic } else { Api::OpenAi };
    let response = match (method, path.as_str()) {
        (Method::GET, "/health") => Ok(text(StatusCode::OK, "ok\n")),
        (Method::GET, "/v1/models") => models(&state),
        (Method::POST, p) => match read_json(request).await {
            Ok(body) => match p {
                "/v1/chat/completions" => chat_completions(state, body).await,
                "/v1/completions" => completions(state, body).await,
                "/v1/messages" => messages(state, body).await,
                "/v1/messages/count_tokens" => count_tokens(&state, body),
                "/tokenize" => tokenize(&state, body),
                "/detokenize" => detokenize(&state, body),
                _ => Err(not_found()),
            },
            Err(e) => Err((StatusCode::BAD_REQUEST, e)),
        },
        _ => Err(not_found()),
    };
    Ok(response.unwrap_or_else(|(status, message)| error(api, status, &message)))
}

type Answer = Result<Response<Body>, (StatusCode, String)>;

fn not_found() -> (StatusCode, String) {
    (StatusCode::NOT_FOUND, "no such endpoint".into())
}

fn bad(message: impl Into<String>) -> (StatusCode, String) {
    (StatusCode::BAD_REQUEST, message.into())
}

async fn read_json(request: Request<Incoming>) -> Result<Value, String> {
    let body = http_body_util::Limited::new(request.into_body(), MAX_BODY)
        .collect()
        .await
        .map_err(|e| format!("reading the body: {e}"))?
        .to_bytes();
    serde_json::from_slice(&body).map_err(|e| format!("the body is not JSON: {e}"))
}

fn models(state: &State) -> Answer {
    Ok(json_response(json!({
        "object": "list",
        "data": [{ "id": state.info.name, "object": "model", "created": now(), "owned_by": "dendra" }],
    })))
}

// ---- OpenAI -------------------------------------------------------------------------------

async fn chat_completions(state: Rc<State>, body: Value) -> Answer {
    let mut messages = vec![];
    for m in body["messages"].as_array().ok_or_else(|| bad("messages is required"))? {
        let role = m["role"].as_str().unwrap_or("user");
        let role = if role == "developer" { "system" } else { role };
        let mut out = json!({ "role": role, "content": content_text(&m["content"])? });
        if let Some(calls) = m["tool_calls"].as_array() {
            out["tool_calls"] = calls.iter().map(|c| json!({ "function": c["function"] })).collect();
        }
        messages.push(out);
    }
    let tools: Vec<Value> = body["tools"].as_array().cloned().unwrap_or_default();
    let thinking = body["chat_template_kwargs"]["enable_thinking"].as_bool().unwrap_or_else(|| {
        body["reasoning_effort"].as_str().is_some_and(|e| e != "none" && e != "minimal")
    });
    let prompt = state.text.render(&one_system_message(messages), &tools, thinking).map_err(bad)?;
    let g = generation(&state, &body, &prompt, openai_stops(&body["stop"]))?;
    let id = format!("chatcmpl-{}", unique());
    let model = state.info.name.clone();
    let usage_in_stream = body["stream_options"]["include_usage"].as_bool().unwrap_or(false);
    let use_tools = !tools.is_empty();
    let outs = generate::start(state, g);
    let openai_calls = |calls: &[ToolCall]| -> Vec<Value> {
        calls.iter().enumerate().map(|(i, c)| json!({
            "index": i, "id": format!("call_{}_{i}", unique()), "type": "function",
            "function": { "name": c.name, "arguments": c.arguments.to_string() } })).collect()
    };

    if body["stream"].as_bool().unwrap_or(false) {
        let created = now();
        let chunk = move |delta: Value, finish: Value| {
            json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }] })
        };
        return Ok(sse(OPENAI_PING, move |tx| async move {
            let mut split = Splitter::default();
            send_data(&tx, &chunk(json!({ "role": "assistant", "content": "" }), Value::Null));
            while let Ok(out) = outs.recv_async().await {
                match out {
                    Out::Text(t) => {
                        let t = if use_tools { split.push(&t) } else { t };
                        if !t.is_empty() {
                            send_data(&tx, &chunk(json!({ "content": t }), Value::Null));
                        }
                    }
                    Out::Finish(f, u) => {
                        let (rest, calls) = split.finish();
                        if !rest.is_empty() {
                            send_data(&tx, &chunk(json!({ "content": rest }), Value::Null));
                        }
                        let finish = if calls.is_empty() {
                            openai_finish(&f)
                        } else {
                            send_data(&tx, &chunk(json!({ "tool_calls": openai_calls(&calls) }), Value::Null));
                            "tool_calls"
                        };
                        send_data(&tx, &chunk(json!({}), json!(finish)));
                        if usage_in_stream {
                            let mut last = chunk(json!({}), Value::Null);
                            last["choices"] = json!([]);
                            last["usage"] = openai_usage(u);
                            send_data(&tx, &last);
                        }
                        break;
                    }
                    Out::Error(e) => {
                        send_data(&tx, &json!({ "error": { "message": e, "type": "server_error" } }));
                        break;
                    }
                }
            }
            let _ = tx.send(Bytes::from_static(b"data: [DONE]\n\n"));
        }));
    }
    let (text, finish, usage) = collect(outs).await?;
    let (text, calls) = if use_tools { split_all(&text) } else { (text, vec![]) };
    let mut message = json!({ "role": "assistant", "content": if text.is_empty() && !calls.is_empty() { Value::Null } else { json!(text) } });
    let finish = if calls.is_empty() {
        openai_finish(&finish)
    } else {
        message["tool_calls"] = openai_calls(&calls).into_iter().map(|mut c| { c.as_object_mut().map(|o| o.remove("index")); c }).collect();
        "tool_calls"
    };
    Ok(json_response(json!({
        "id": id, "object": "chat.completion", "created": now(), "model": model,
        "choices": [{ "index": 0, "message": message, "finish_reason": finish }],
        "usage": openai_usage(usage),
    })))
}

async fn completions(state: Rc<State>, body: Value) -> Answer {
    let prompt = match &body["prompt"] {
        Value::String(s) => s.clone(),
        Value::Array(a) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap_or_default().to_string(),
        _ => return Err(bad("prompt must be a string")),
    };
    let g = generation(&state, &body, &prompt, openai_stops(&body["stop"]))?;
    let id = format!("cmpl-{}", unique());
    let model = state.info.name.clone();
    let outs = generate::start(state, g);
    if body["stream"].as_bool().unwrap_or(false) {
        let created = now();
        let chunk = move |text: &str, finish: Value| {
            json!({ "id": id, "object": "text_completion", "created": created, "model": model,
                    "choices": [{ "index": 0, "text": text, "finish_reason": finish }] })
        };
        return Ok(sse(OPENAI_PING, move |tx| async move {
            while let Ok(out) = outs.recv_async().await {
                match out {
                    Out::Text(t) => send_data(&tx, &chunk(&t, Value::Null)),
                    Out::Finish(f, _) => {
                        send_data(&tx, &chunk("", json!(openai_finish(&f))));
                        break;
                    }
                    Out::Error(e) => {
                        send_data(&tx, &json!({ "error": { "message": e, "type": "server_error" } }));
                        break;
                    }
                }
            }
            let _ = tx.send(Bytes::from_static(b"data: [DONE]\n\n"));
        }));
    }
    let (text, finish, usage) = collect(outs).await?;
    Ok(json_response(json!({
        "id": id, "object": "text_completion", "created": now(), "model": model,
        "choices": [{ "index": 0, "text": text, "finish_reason": openai_finish(&finish) }],
        "usage": openai_usage(usage),
    })))
}

fn openai_stops(stop: &Value) -> Vec<String> {
    match stop {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a.iter().filter_map(|s| s.as_str().map(String::from)).collect(),
        _ => vec![],
    }
}

fn openai_finish(f: &Finish) -> &'static str {
    match f {
        Finish::End | Finish::StopString(_) => "stop",
        Finish::Length => "length",
    }
}

fn openai_usage(u: Usage) -> Value {
    json!({ "prompt_tokens": u.prompt, "completion_tokens": u.completion,
            "total_tokens": u.prompt + u.completion,
            "prompt_tokens_details": { "cached_tokens": u.cached } })
}

// ---- Anthropic ----------------------------------------------------------------------------

/// Anthropic messages in the chat template's terms. Tool results become `tool` messages,
/// tool uses become `tool_calls`, and tools take OpenAI's shape, which Qwen's template reads.
fn anthropic_prompt(state: &State, body: &Value) -> Result<(String, bool), (StatusCode, String)> {
    let mut messages = vec![];
    let system = without_billing_header(&content_text(&body["system"])?);
    if !system.is_empty() {
        messages.push(json!({ "role": "system", "content": system }));
    }
    for m in body["messages"].as_array().ok_or_else(|| bad("messages is required"))? {
        let role = m["role"].as_str().unwrap_or("user");
        let blocks = match &m["content"] {
            Value::Array(blocks) => blocks.clone(),
            other => vec![json!({ "type": "text", "text": other.as_str().unwrap_or_default() })],
        };
        let mut text = String::new();
        let mut calls = vec![];
        for b in &blocks {
            match b["type"].as_str() {
                Some("text") => text.push_str(b["text"].as_str().unwrap_or_default()),
                Some("tool_use") => calls.push(json!({ "function": { "name": b["name"], "arguments": b["input"] } })),
                Some("tool_result") => {
                    let mut content = content_text(&b["content"])?;
                    if b["is_error"].as_bool() == Some(true) {
                        content = format!("Error: {content}");
                    }
                    messages.push(json!({ "role": "tool", "content": content }));
                }
                Some("image") => return Err(bad("this model doesn't accept images")),
                _ => {}
            }
        }
        if role == "assistant" {
            let mut out = json!({ "role": "assistant", "content": text });
            if !calls.is_empty() {
                out["tool_calls"] = json!(calls);
            }
            messages.push(out);
        } else if !text.is_empty() {
            messages.push(json!({ "role": role, "content": text }));
        }
    }
    let tools: Vec<Value> = body["tools"]
        .as_array()
        .map(|t| {
            t.iter()
                .filter(|t| t["name"].is_string())
                .map(|t| json!({ "type": "function", "function": {
                    "name": t["name"], "description": t["description"], "parameters": t["input_schema"] } }))
                .collect()
        })
        .unwrap_or_default();
    let thinking = body["thinking"]["type"].as_str() == Some("enabled");
    let prompt = state.text.render(&one_system_message(messages), &tools, thinking).map_err(bad)?;
    if let Some(dir) = std::env::var_os("DENDRA_DUMP_DIR") {
        // For debugging: the exact prompt the model sees.
        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("prompt-{}.txt", unique())), &prompt);
    }
    Ok((prompt, !tools.is_empty()))
}

async fn messages(state: Rc<State>, body: Value) -> Answer {
    let (prompt, use_tools) = anthropic_prompt(&state, &body)?;
    let stops: Vec<String> = body["stop_sequences"]
        .as_array()
        .map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let g = generation(&state, &body, &prompt, stops)?;
    let tool_names: Vec<&str> = body["tools"].as_array().map(|t| t.iter().filter_map(|t| t["name"].as_str()).collect()).unwrap_or_default();
    eprintln!(
        "dendra-questioner: messages: {} prompt tokens, {} messages, temperature {} top_p {} top_k {}, {} tools {:?}, system {} chars",
        g.prompt.len(),
        body["messages"].as_array().map_or(0, Vec::len),
        body["temperature"],
        body["top_p"],
        body["top_k"],
        tool_names.len(),
        tool_names,
        content_text(&body["system"]).map(|s| s.len()).unwrap_or(0),
    );
    let input_tokens = g.prompt.len();
    let id = format!("msg_{}", unique());
    let model = body["model"].as_str().unwrap_or(&state.info.name).to_string();
    let outs = generate::start(state, g);

    if body["stream"].as_bool().unwrap_or(false) {
        return Ok(sse(ANTHROPIC_PING, move |tx| async move {
            send_event(&tx, "message_start", &json!({ "type": "message_start", "message": {
                "id": id, "type": "message", "role": "assistant", "model": model, "content": [],
                "stop_reason": null, "stop_sequence": null,
                "usage": { "input_tokens": input_tokens, "output_tokens": 0 } } }));
            let mut split = Splitter::default();
            let mut text_open = false;
            let text_delta = |tx: &flume::Sender<Bytes>, t: &str, open: &mut bool| {
                if t.is_empty() {
                    return;
                }
                if !*open {
                    *open = true;
                    send_event(tx, "content_block_start", &json!({ "type": "content_block_start", "index": 0,
                        "content_block": { "type": "text", "text": "" } }));
                }
                send_event(tx, "content_block_delta", &json!({ "type": "content_block_delta", "index": 0,
                    "delta": { "type": "text_delta", "text": t } }));
            };
            while let Ok(out) = outs.recv_async().await {
                match out {
                    Out::Text(t) => {
                        let t = if use_tools { split.push(&t) } else { t };
                        text_delta(&tx, &t, &mut text_open);
                    }
                    Out::Finish(f, u) => {
                        let (rest, calls) = std::mem::take(&mut split).finish();
                        text_delta(&tx, &rest, &mut text_open);
                        let mut index = 0;
                        if text_open {
                            send_event(&tx, "content_block_stop", &json!({ "type": "content_block_stop", "index": 0 }));
                            index = 1;
                        }
                        for (i, c) in calls.iter().enumerate() {
                            let index = index + i;
                            send_event(&tx, "content_block_start", &json!({ "type": "content_block_start", "index": index,
                                "content_block": { "type": "tool_use", "id": format!("toolu_{}_{i}", unique()),
                                                   "name": c.name, "input": {} } }));
                            send_event(&tx, "content_block_delta", &json!({ "type": "content_block_delta", "index": index,
                                "delta": { "type": "input_json_delta", "partial_json": c.arguments.to_string() } }));
                            send_event(&tx, "content_block_stop", &json!({ "type": "content_block_stop", "index": index }));
                        }
                        let (reason, sequence) = if calls.is_empty() { anthropic_finish(&f) } else { ("tool_use", Value::Null) };
                        send_event(&tx, "message_delta", &json!({ "type": "message_delta",
                            "delta": { "stop_reason": reason, "stop_sequence": sequence },
                            "usage": { "output_tokens": u.completion, "cache_read_input_tokens": u.cached } }));
                        send_event(&tx, "message_stop", &json!({ "type": "message_stop" }));
                        break;
                    }
                    Out::Error(e) => {
                        send_event(&tx, "error", &json!({ "type": "error",
                            "error": { "type": "api_error", "message": e } }));
                        break;
                    }
                }
            }
        }));
    }
    let (text, finish, usage) = collect(outs).await?;
    let (text, calls) = if use_tools { split_all(&text) } else { (text, vec![]) };
    let mut content = vec![];
    if !text.is_empty() || calls.is_empty() {
        content.push(json!({ "type": "text", "text": text }));
    }
    for (i, c) in calls.iter().enumerate() {
        content.push(json!({ "type": "tool_use", "id": format!("toolu_{}_{i}", unique()), "name": c.name, "input": c.arguments }));
    }
    let (reason, sequence) = if calls.is_empty() { anthropic_finish(&finish) } else { ("tool_use", Value::Null) };
    Ok(json_response(json!({
        "id": id, "type": "message", "role": "assistant", "model": model, "content": content,
        "stop_reason": reason, "stop_sequence": sequence,
        "usage": { "input_tokens": usage.prompt, "output_tokens": usage.completion,
                   "cache_read_input_tokens": usage.cached },
    })))
}

fn count_tokens(state: &State, body: Value) -> Answer {
    let (prompt, _) = anthropic_prompt(state, &body)?;
    let n = state.text.encode(&prompt).map_err(bad)?.len();
    Ok(json_response(json!({ "input_tokens": n })))
}

fn anthropic_finish(f: &Finish) -> (&'static str, Value) {
    match f {
        Finish::End => ("end_turn", Value::Null),
        Finish::Length => ("max_tokens", Value::Null),
        Finish::StopString(s) => ("stop_sequence", json!(s)),
    }
}

// ---- Shared -------------------------------------------------------------------------------

fn tokenize(state: &State, body: Value) -> Answer {
    let text = body["prompt"].as_str().or(body["text"].as_str()).ok_or_else(|| bad("prompt is required"))?;
    let tokens = state.text.encode(text).map_err(bad)?;
    Ok(json_response(json!({ "count": tokens.len(), "tokens": tokens })))
}

fn detokenize(state: &State, body: Value) -> Answer {
    let ids: Vec<u32> = body["tokens"]
        .as_array()
        .ok_or_else(|| bad("tokens is required"))?
        .iter()
        .filter_map(|v| v.as_u64().map(|v| v as u32))
        .collect();
    Ok(json_response(json!({ "prompt": state.text.decode(&ids) })))
}

/// The text of a message's content: a string, or text blocks. Images aren't supported yet.
fn content_text(content: &Value) -> Result<String, (StatusCode, String)> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(blocks) => {
            let mut out = String::new();
            for b in blocks {
                match b["type"].as_str() {
                    Some("text") => out.push_str(b["text"].as_str().unwrap_or_default()),
                    Some("image") | Some("image_url") => {
                        return Err(bad("this model doesn't accept images"));
                    }
                    _ => {}
                }
            }
            Ok(out)
        }
        _ => Err(bad("content must be a string or a list of blocks")),
    }
}

fn generation(state: &State, body: &Value, prompt: &str, stop: Vec<String>) -> Result<Generation, (StatusCode, String)> {
    let prompt = state.text.encode(prompt).map_err(bad)?;
    if prompt.len() as u32 >= state.info.context_length {
        return Err(bad(format!(
            "the prompt has {} tokens; the model's context is {}",
            prompt.len(),
            state.info.context_length
        )));
    }
    let max_tokens = body["max_completion_tokens"]
        .as_u64()
        .or(body["max_tokens"].as_u64())
        .unwrap_or(1024) as u32;
    let f = |k: &str, default: f32| body[k].as_f64().map(|v| v as f32).unwrap_or(default);
    Ok(Generation {
        prompt,
        sampling: Sampling {
            temperature: f("temperature", state.default_temperature),
            top_p: f("top_p", 0.8),
            top_k: body["top_k"].as_u64().unwrap_or(20) as u32,
            seed: body["seed"].as_u64(),
        },
        max_tokens,
        stop,
    })
}

async fn collect(outs: flume::Receiver<Out>) -> Result<(String, Finish, Usage), (StatusCode, String)> {
    let mut text = String::new();
    while let Ok(out) = outs.recv_async().await {
        match out {
            Out::Text(t) => text.push_str(&t),
            Out::Finish(f, u) => return Ok((text, f, u)),
            Out::Error(e) => return Err((StatusCode::BAD_GATEWAY, e)),
        }
    }
    Err((StatusCode::BAD_GATEWAY, "the generation stopped early".into()))
}

/// Sent while the model still reads a long prompt, so clients don't give up on a quiet stream.
const OPENAI_PING: &[u8] = b": ping\n\n";
const ANTHROPIC_PING: &[u8] = b"event: ping\ndata: {\"type\": \"ping\"}\n\n";
const PING_EVERY: std::time::Duration = std::time::Duration::from_secs(15);

/// A server-sent events response, written by `fill` on a task of its own, with a ping every
/// [`PING_EVERY`] until `fill` is done.
fn sse<F, Fut>(ping: &'static [u8], fill: F) -> Response<Body>
where
    F: FnOnce(flume::Sender<Bytes>) -> Fut,
    Fut: Future<Output = ()> + 'static,
{
    let (tx, rx) = flume::unbounded::<Bytes>();
    let weak = tx.downgrade();
    compio::runtime::spawn(async move {
        loop {
            compio::time::sleep(PING_EVERY).await;
            // Once `fill` drops its sender, the stream ends and so do the pings.
            match weak.upgrade() {
                Some(tx) if tx.send(Bytes::from_static(ping)).is_ok() => {}
                _ => break,
            }
        }
    })
    .detach();
    compio::runtime::spawn(fill(tx)).detach();
    let body = StreamBody::new(rx.into_stream().map(|b| Ok::<_, Infallible>(Frame::data(b))));
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(BodyExt::boxed_unsync(body))
        .expect("a valid response")
}

fn send_data(tx: &flume::Sender<Bytes>, value: &Value) {
    let _ = tx.send(Bytes::from(format!("data: {value}\n\n")));
}

fn send_event(tx: &flume::Sender<Bytes>, event: &str, value: &Value) {
    let _ = tx.send(Bytes::from(format!("event: {event}\ndata: {value}\n\n")));
}

fn json_response(value: Value) -> Response<Body> {
    Response::builder()
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(value.to_string())).boxed_unsync())
        .expect("a valid response")
}

fn text(status: StatusCode, text: &'static str) -> Response<Body> {
    Response::builder().status(status).body(Full::new(Bytes::from_static(text.as_bytes())).boxed_unsync()).expect("a valid response")
}

fn error(api: Api, status: StatusCode, message: &str) -> Response<Body> {
    let kind = if status.is_client_error() { "invalid_request_error" } else { "api_error" };
    let body = match api {
        Api::OpenAi => json!({ "error": { "message": message, "type": kind } }),
        Api::Anthropic => json!({ "type": "error", "error": { "type": kind, "message": message } }),
    };
    let mut response = json_response(body);
    *response.status_mut() = status;
    response
}

fn now() -> u64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn unique() -> String {
    let nanos = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{nanos:x}")
}

/// Splits finished text into its plain text and its tool calls.
fn split_all(text: &str) -> (String, Vec<ToolCall>) {
    let mut split = Splitter::default();
    let mut out = split.push(text);
    let (rest, calls) = split.finish();
    out.push_str(&rest);
    (out.trim().to_string(), calls)
}

/// Claude Code starts its system prompt with `x-anthropic-billing-header: cc_version=...;
/// cc_entrypoint=...;`, where the version carries a fingerprint of the conversation. It means
/// nothing to the model, and leaving it in would give every conversation a different first
/// line, so no two could share the prefix cache.
fn without_billing_header(system: &str) -> String {
    const HEADER: &str = "x-anthropic-billing-header:";
    let Some(rest) = system.strip_prefix(HEADER) else {
        return system.to_string();
    };
    // The header is `key=value;` pairs; the prompt starts after the last of them.
    let mut end = 0;
    for (i, part) in rest.split_inclusive(';').scan(0, |at, p| {
        let start = *at;
        *at += p.len();
        Some((start, p))
    }) {
        if part.trim_start().split_once('=').is_some_and(|(k, _)| !k.trim().contains(char::is_whitespace)) && part.ends_with(';') {
            end = i + part.len();
        } else {
            break;
        }
    }
    rest[end..].trim_start().to_string()
}

#[cfg(test)]
mod tests {
    use super::without_billing_header;

    #[test]
    fn drops_claude_codes_billing_header() {
        let a = without_billing_header("x-anthropic-billing-header: cc_version=2.1.329.0a8; cc_entrypoint=t3-code;You are a Claude agent.");
        let b = without_billing_header("x-anthropic-billing-header: cc_version=2.1.329.387; cc_entrypoint=cli;\nYou are a Claude agent.");
        assert_eq!(a, "You are a Claude agent.");
        assert_eq!(a, b);
        assert_eq!(without_billing_header("You are helpful."), "You are helpful.");
    }
}

/// Moves every system message into one at the start. Qwen's template, like its training,
/// expects a single leading system message; Claude Code also sends its environment notes as
/// a system message after the user's, which small models then answer instead of the user.
fn one_system_message(messages: Vec<Value>) -> Vec<Value> {
    let (system, rest): (Vec<Value>, Vec<Value>) =
        messages.into_iter().partition(|m| m["role"].as_str() == Some("system"));
    if system.is_empty() {
        return rest;
    }
    let text: Vec<&str> = system.iter().filter_map(|m| m["content"].as_str()).filter(|s| !s.is_empty()).collect();
    let mut out = vec![json!({ "role": "system", "content": text.join("\n\n") })];
    out.extend(rest);
    out
}

#[cfg(test)]
mod system_tests {
    use serde_json::json;

    use super::one_system_message;

    #[test]
    fn later_system_messages_join_the_first() {
        let out = one_system_message(vec![
            json!({"role": "system", "content": "A"}),
            json!({"role": "user", "content": "hi"}),
            json!({"role": "system", "content": "B"}),
        ]);
        assert_eq!(out, vec![json!({"role": "system", "content": "A\n\nB"}), json!({"role": "user", "content": "hi"})]);
    }
}
