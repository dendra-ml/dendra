//! `dendra-thinker --model <dir> [--listen <addr>] [--engine-cpu <n>]`
//!
//! Loads the model, starts the engine thread and serves the thinker's gRPC service.

use std::path::PathBuf;

use dendra_proto::{ModelInfo, thinker_server::ThinkerServer};
use dendra_thinker::{engine, model::qwen3::Qwen3, service::Service};
use grpc_compio::server::Server;

/// Large enough for `tokenizer.json`.
const MAX_MESSAGE: usize = 64 << 20;

#[compio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut model_dir = None;
    let mut listen = "127.0.0.1:50061".to_string();
    let mut engine_cpu = None;
    let mut gpu = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model_dir = args.next().map(PathBuf::from),
            "--listen" => listen = args.next().ok_or("--listen needs an address")?,
            "--device" => gpu = args.next().as_deref() == Some("gpu"),
            "--engine-cpu" => engine_cpu = Some(args.next().ok_or("--engine-cpu needs a CPU")?.parse()?),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let dir = model_dir.ok_or("--model <dir> is required")?;
    let info = model_info(&dir)?;

    let device = if gpu { gpu_device()? } else { burn::tensor::Device::flex() };
    let started = std::time::Instant::now();
    let model = Qwen3::load(&dir, &device)?;
    eprintln!("dendra-thinker: loaded {} in {:.1?}", info.name, started.elapsed());
    let context = model.config().max_position_embeddings as u32;
    let inbox = engine::spawn(model, info.end_tokens.clone(), engine_cpu);

    let service = Service { inbox, info: ModelInfo { context_length: context, ..info }, max_tokens: context };
    eprintln!("dendra-thinker: listening on {listen}");
    Server::builder()
        .listen(listen.parse()?)
        .add_service(ThinkerServer::new(service).max_encoding_message_size(MAX_MESSAGE))
        .serve()
        .await?;
    Ok(())
}

/// What the questioner needs: the tokenizer, the chat template and the end tokens.
fn model_info(dir: &std::path::Path) -> Result<ModelInfo, Box<dyn std::error::Error>> {
    let read = |name: &str| std::fs::read_to_string(dir.join(name));
    let config: serde_json::Value = serde_json::from_str(&read("tokenizer_config.json")?)?;
    let chat_template = config["chat_template"].as_str().unwrap_or_default().to_string();
    let generation: serde_json::Value = read("generation_config.json")
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let end_tokens = match &generation["eos_token_id"] {
        serde_json::Value::Array(ids) => ids.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect(),
        serde_json::Value::Number(n) => n.as_u64().map(|v| vec![v as u32]).unwrap_or_default(),
        _ => vec![],
    };
    let name = dir
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_else(|| "model".into());
    Ok(ModelInfo { name, tokenizer_json: read("tokenizer.json")?, chat_template, end_tokens, context_length: 0 })
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn gpu_device() -> Result<burn::tensor::Device, Box<dyn std::error::Error>> {
    Ok(burn::tensor::Device::wgpu(burn::tensor::DeviceKind::DefaultDevice))
}

#[cfg(not(any(feature = "vulkan", feature = "metal")))]
fn gpu_device() -> Result<burn::tensor::Device, Box<dyn std::error::Error>> {
    Err("built without a GPU backend: rebuild with --features vulkan or --features metal".into())
}
