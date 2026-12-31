//! Text on the questioner's side: the chat template, tokenizing and turning tokens back
//! into text.

use minijinja::{Environment, Error, ErrorKind, context};
use serde_json::Value;
use tokenizers::Tokenizer;

pub struct Text {
    tokenizer: Tokenizer,
    env: Environment<'static>,
}

impl Text {
    pub fn new(tokenizer_json: &str, chat_template: &str) -> Result<Self, String> {
        let tokenizer = Tokenizer::from_bytes(tokenizer_json.as_bytes()).map_err(|e| e.to_string())?;
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |message: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        });
        env.add_template_owned("chat", chat_template.to_string()).map_err(|e| e.to_string())?;
        Ok(Self { tokenizer, env })
    }

    /// Renders chat messages (`[{role, content}]`) into the model's prompt.
    pub fn render(&self, messages: &[Value], tools: &[Value], enable_thinking: bool) -> Result<String, String> {
        let template = self.env.get_template("chat").map_err(|e| e.to_string())?;
        template
            .render(context! {
                messages => messages,
                tools => if tools.is_empty() { None } else { Some(tools) },
                add_generation_prompt => true,
                enable_thinking => enable_thinking,
            })
            .map_err(|e| format!("chat template: {e}"))
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        // The template already wrote the special tokens.
        let encoding = self.tokenizer.encode(text, false).map_err(|e| e.to_string())?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids, true).unwrap_or_default()
    }
}

/// Turns tokens into text as they come, holding back bytes until they form whole characters.
#[derive(Default)]
pub struct Detokenizer {
    ids: Vec<u32>,
    sent: usize,
}

impl Detokenizer {
    /// Adds tokens and returns the text that is now complete.
    pub fn push(&mut self, text: &Text, ids: &[u32]) -> String {
        self.ids.extend_from_slice(ids);
        let all = text.decode(&self.ids);
        // A token that ends in the middle of a character decodes to U+FFFD: wait for the rest.
        if all.ends_with('\u{FFFD}') || all.len() < self.sent {
            return String::new();
        }
        let new = all[self.sent..].to_string();
        self.sent = all.len();
        new
    }

    /// Whatever is left, even if incomplete.
    pub fn finish(&mut self, text: &Text) -> String {
        let all = text.decode(&self.ids);
        let rest = all.get(self.sent..).unwrap_or_default().to_string();
        self.sent = all.len();
        rest
    }
}
