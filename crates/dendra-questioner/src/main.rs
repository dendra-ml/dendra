//! `dendra-questioner [--listen <addr>] [--thinker <url>]`
//!
//! Serves the OpenAI and Anthropic APIs over HTTP and asks the thinker for tokens over gRPC.

mod api;
mod generate;
mod text;
mod tools;

use std::rc::Rc;

use compio::net::TcpListener;
use cyper_core::HyperStream;
use dendra_proto::{ModelInfo, ModelRequest, thinker_client::ThinkerClient};
use grpc_compio::client::{Channel, Endpoint};
use hyper::{server::conn::http1, service::service_fn};

/// Large enough for `tokenizer.json`.
const MAX_MESSAGE: usize = 64 << 20;

pub struct State {
    pub client: ThinkerClient<Channel>,
    pub text: text::Text,
    pub info: ModelInfo,
}

#[compio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut listen = "127.0.0.1:8080".to_string();
    let mut thinker = "http://127.0.0.1:50061".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--listen" => listen = args.next().ok_or("--listen needs an address")?,
            "--thinker" => thinker = args.next().ok_or("--thinker needs a URL")?,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let channel = Endpoint::from_shared(thinker.clone())?.connect_lazy();
    let client = ThinkerClient::new(channel).max_decoding_message_size(MAX_MESSAGE);
    let info = client.model(ModelRequest {}).await?.into_inner();
    let text = text::Text::new(&info.tokenizer_json, &info.chat_template)?;
    eprintln!("dendra-questioner: model {} from {thinker}, context {}", info.name, info.context_length);
    let state = Rc::new(State { client, text, info });

    let listener = TcpListener::bind(&listen).await?;
    eprintln!("dendra-questioner: listening on http://{listen}");
    loop {
        let (stream, _) = listener.accept().await?;
        let state = state.clone();
        compio::runtime::spawn(async move {
            let service = service_fn(move |request| api::handle(state.clone(), request));
            if let Err(e) = http1::Builder::new()
                .serve_connection(HyperStream::new_plain(stream), service)
                .await
            {
                eprintln!("dendra-questioner: connection: {e}");
            }
        })
        .detach();
    }
}
