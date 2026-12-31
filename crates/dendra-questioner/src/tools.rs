//! Tool calls in Qwen's format: the model writes
//! `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`. This splits a stream of text
//! into the answer's text and its tool calls.

use serde_json::Value;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

/// Passes text through until the first `<tool_call>`, then keeps the rest for parsing.
#[derive(Default)]
pub struct Splitter {
    held: String,
    in_calls: bool,
}

impl Splitter {
    /// Adds text and returns what is surely plain text.
    pub fn push(&mut self, text: &str) -> String {
        self.held.push_str(text);
        if self.in_calls {
            return String::new();
        }
        if let Some(i) = self.held.find(OPEN) {
            self.in_calls = true;
            let calls = self.held.split_off(i);
            return std::mem::replace(&mut self.held, calls);
        }
        // Hold back an end that could be the start of `<tool_call>`.
        let keep = (1..OPEN.len())
            .rev()
            .find(|n| self.held.ends_with(&OPEN[..*n]))
            .unwrap_or(0);
        let rest = self.held.split_off(self.held.len() - keep);
        std::mem::replace(&mut self.held, rest)
    }

    /// The remaining text, and the tool calls. A call that doesn't parse stays as text.
    pub fn finish(self) -> (String, Vec<ToolCall>) {
        if !self.in_calls {
            return (self.held, vec![]);
        }
        let mut text = String::new();
        let mut calls = vec![];
        let mut rest = self.held.as_str();
        while let Some(start) = rest.find(OPEN) {
            text.push_str(&rest[..start]);
            let after = &rest[start + OPEN.len()..];
            let (body, next) = match after.find(CLOSE) {
                Some(end) => (&after[..end], &after[end + CLOSE.len()..]),
                None => (after, ""),
            };
            match parse(body) {
                Some(call) => calls.push(call),
                None => text.push_str(&rest[start..rest.len() - next.len()]),
            }
            rest = next;
        }
        text.push_str(rest);
        (text.trim().to_string(), calls)
    }
}

fn parse(body: &str) -> Option<ToolCall> {
    let v: Value = serde_json::from_str(body.trim()).ok()?;
    let name = v["name"].as_str()?.to_string();
    let arguments = match &v["arguments"] {
        Value::String(s) => serde_json::from_str(s).unwrap_or(Value::String(s.clone())),
        Value::Null => Value::Object(Default::default()),
        other => other.clone(),
    };
    Some(ToolCall { name, arguments })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn split(pieces: &[&str]) -> (String, String, Vec<ToolCall>) {
        let mut s = Splitter::default();
        let streamed: String = pieces.iter().map(|p| s.push(p)).collect();
        let (rest, calls) = s.finish();
        (streamed, rest, calls)
    }

    #[test]
    fn plain_text_passes_through() {
        assert_eq!(split(&["Hello", " world"]), ("Hello world".into(), "".into(), vec![]));
    }

    #[test]
    fn a_call_split_across_pieces() {
        let (streamed, rest, calls) =
            split(&["Let me look.\n<tool", "_call>\n{\"name\": \"Read\", \"arg", "uments\": {\"path\": \"a.txt\"}}\n</tool_call>"]);
        assert_eq!(streamed, "Let me look.\n");
        assert_eq!(rest, "");
        assert_eq!(calls, vec![ToolCall { name: "Read".into(), arguments: json!({"path": "a.txt"}) }]);
    }

    #[test]
    fn two_calls() {
        let (_, _, calls) = split(&[
            "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>\n<tool_call>\n{\"name\": \"b\", \"arguments\": {\"x\": 1}}\n</tool_call>",
        ]);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].arguments, json!({"x": 1}));
    }

    #[test]
    fn a_broken_call_stays_text() {
        let (_, rest, calls) = split(&["<tool_call>\n{not json}\n</tool_call>"]);
        assert!(calls.is_empty());
        assert!(rest.contains("{not json}"));
    }
}
