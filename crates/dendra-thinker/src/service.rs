//! The thinker's gRPC service: hands requests to the engine thread and streams its tokens.

use dendra_proto::{
    Done, GenerateEvent, GenerateRequest, ModelInfo, ModelRequest, Tokens, done, generate_event,
    thinker_server::Thinker,
};
use futures_util::{StreamExt, stream::LocalBoxStream};
use grpc_compio::{Request, Response, Status};

use crate::engine::{Event, Job, Reason, Sampling};

pub struct Service {
    pub inbox: flume::Sender<Job>,
    pub info: ModelInfo,
    pub max_tokens: u32,
}

impl Thinker for Service {
    type GenerateStream = LocalBoxStream<'static, Result<GenerateEvent, Status>>;

    async fn generate(
        &self,
        request: Request<GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        let r = request.into_inner();
        if r.prompt.is_empty() {
            return Err(Status::invalid_argument("the prompt is empty"));
        }
        let s = r.sampling.unwrap_or_default();
        let max_tokens = if r.max_tokens == 0 { self.max_tokens } else { r.max_tokens.min(self.max_tokens) };
        let (events, received) = flume::unbounded();
        let job = Job {
            prompt: r.prompt,
            sampling: Sampling { temperature: s.temperature, top_p: s.top_p, top_k: s.top_k, seed: s.seed },
            stop_tokens: r.stop_tokens,
            max_tokens,
            events,
        };
        self.inbox
            .send_async(job)
            .await
            .map_err(|_| Status::unavailable("the engine has stopped"))?;
        // Dropping this stream drops the receiver, which cancels the job in the engine.
        let stream = received.into_stream().map(|event| {
            Ok(GenerateEvent {
                event: Some(match event {
                    Event::Tokens(ids) => generate_event::Event::Tokens(Tokens { ids }),
                    Event::Done { reason, prompt_tokens, completion_tokens, cached_tokens } => {
                        generate_event::Event::Done(Done {
                            reason: match reason {
                                Reason::Stop => done::Reason::Stop,
                                Reason::Length => done::Reason::Length,
                            } as i32,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                        })
                    }
                }),
            })
        });
        Ok(Response::new(stream.boxed_local()))
    }

    async fn model(&self, _: Request<ModelRequest>) -> Result<Response<ModelInfo>, Status> {
        Ok(Response::new(self.info.clone()))
    }
}
