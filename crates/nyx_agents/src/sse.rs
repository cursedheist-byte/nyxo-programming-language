//! Incremental Server-Sent Events (SSE) parser plus a decoder for the
//! OpenAI-compatible chat-completions streaming wire format.
//!
//! The parser is transport-independent: feed it arbitrary UTF-8 chunks (a
//! chunk may split a line, a `\r\n` pair or a JSON document) and it returns
//! the events completed by that chunk.  Lines follow the SSE specification:
//! `field: value`, optional single leading space after the colon, comment
//! lines starting with `:`, multi-line `data:` joined with `\n`, and dispatch
//! on an empty line.  An event with no `data:` line is not dispatched.
//!
//! [`OpenAiStreamDecoder`] consumes SSE events, extracts `choices[0].delta`
//! text and tool-call fragments, calls a delta callback for text, and builds
//! the same [`CompletionResponse`] a non-streaming call returns.

use std::collections::BTreeMap;

use nyx_json::Json;

use crate::message::{Message, ToolCall};
use crate::provider::{estimate_tokens, CompletionResponse, Usage};
use crate::{AgentError, Result};

/// One dispatched SSE event.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
    pub id: Option<String>,
}

/// Incremental SSE line/event parser.
#[derive(Debug, Default)]
pub struct SseParser {
    line: String,
    data: String,
    has_data: bool,
    event: Option<String>,
    id: Option<String>,
    pending_cr: bool,
    events_dispatched: usize,
}

impl SseParser {
    pub fn new() -> SseParser {
        SseParser::default()
    }

    /// Number of events dispatched so far.
    pub fn events_dispatched(&self) -> usize {
        self.events_dispatched
    }

    /// Feed a UTF-8 chunk and return every event completed by it.
    pub fn feed(&mut self, chunk: &str) -> Vec<SseEvent> {
        let mut out = Vec::new();
        for ch in chunk.chars() {
            if ch == '\n' {
                if self.pending_cr {
                    // Second half of a CRLF pair split across chunks.
                    self.pending_cr = false;
                    continue;
                }
                self.finish_line(&mut out);
            } else if ch == '\r' {
                self.finish_line(&mut out);
                self.pending_cr = true;
            } else {
                self.pending_cr = false;
                self.line.push(ch);
            }
        }
        out
    }

    /// Flush the parser at end of stream.  A trailing event without a final
    /// blank line is dispatched if it carries data; an incomplete line is
    /// treated as a final line.
    pub fn finish(&mut self) -> Option<SseEvent> {
        let mut out = Vec::new();
        if !self.line.is_empty() {
            self.finish_line(&mut out);
        }
        self.pending_cr = false;
        self.dispatch(&mut out);
        out.into_iter().next()
    }

    fn finish_line(&mut self, out: &mut Vec<SseEvent>) {
        let line = std::mem::take(&mut self.line);
        if line.is_empty() {
            self.dispatch(out);
            return;
        }
        if line.starts_with(':') {
            return;
        }
        let (field, value) = match line.find(':') {
            Some(i) => {
                let v = &line[i + 1..];
                (&line[..i], v.strip_prefix(' ').unwrap_or(v))
            }
            None => (line.as_str(), ""),
        };
        match field {
            "data" => {
                if self.has_data {
                    self.data.push('\n');
                }
                self.data.push_str(value);
                self.has_data = true;
            }
            "event" => self.event = Some(value.to_string()),
            "id" => {
                if !value.contains('\0') {
                    self.id = Some(value.to_string());
                }
            }
            // "retry" and unknown fields are ignored.
            _ => {}
        }
    }

    fn dispatch(&mut self, out: &mut Vec<SseEvent>) {
        if self.has_data {
            out.push(SseEvent {
                event: self.event.take(),
                data: std::mem::take(&mut self.data),
                id: self.id.clone(),
            });
            self.events_dispatched += 1;
        }
        self.event = None;
        self.has_data = false;
        self.data.clear();
    }
}

/// Parse a complete SSE document (convenience for tests and offline data).
pub fn parse_sse_document(text: &str) -> Vec<SseEvent> {
    let mut parser = SseParser::new();
    let mut events = parser.feed(text);
    if let Some(ev) = parser.finish() {
        events.push(ev);
    }
    events
}

#[derive(Default)]
struct ToolAccum {
    id: String,
    name: String,
    arguments: String,
}

/// Decoder for OpenAI-compatible `stream: true` chat-completion responses.
pub struct OpenAiStreamDecoder {
    parser: SseParser,
    content: String,
    tool_calls: BTreeMap<usize, ToolAccum>,
    finish_reason: Option<String>,
    model: Option<String>,
    usage: Usage,
    seen_sse: bool,
    done: bool,
    error: Option<String>,
    raw: String,
    events: usize,
}

impl Default for OpenAiStreamDecoder {
    fn default() -> Self {
        OpenAiStreamDecoder::new()
    }
}

impl OpenAiStreamDecoder {
    pub fn new() -> OpenAiStreamDecoder {
        OpenAiStreamDecoder {
            parser: SseParser::new(),
            content: String::new(),
            tool_calls: BTreeMap::new(),
            finish_reason: None,
            model: None,
            usage: Usage::default(),
            seen_sse: false,
            done: false,
            error: None,
            raw: String::new(),
            events: 0,
        }
    }

    /// True once at least one SSE `data:` payload has been processed.
    pub fn saw_sse(&self) -> bool {
        self.seen_sse
    }

    /// Number of SSE events processed.
    pub fn events(&self) -> usize {
        self.events
    }

    /// Raw response text accumulated for fallback to non-streaming JSON.
    pub fn raw_body(&self) -> &str {
        &self.raw
    }

    /// Feed a chunk of the HTTP response body.  Text deltas are forwarded to
    /// `on_delta` as soon as the SSE event carrying them is complete.
    pub fn feed(&mut self, chunk: &str, on_delta: &mut dyn FnMut(&str)) -> Result<()> {
        self.raw.push_str(chunk);
        if self.done {
            return Ok(());
        }
        let events = self.parser.feed(chunk);
        self.process_events(events, on_delta)
    }

    /// Finish the stream and, when SSE data was seen, return the assembled
    /// response.  Returns `Ok(None)` when the body was not SSE so the caller
    /// can parse it as a normal JSON response.
    pub fn finish(&mut self, on_delta: &mut dyn FnMut(&str)) -> Result<Option<CompletionResponse>> {
        if self.done {
            // [DONE] already received; nothing further is expected.
        } else if let Some(ev) = self.parser.finish() {
            self.process_events(vec![ev], on_delta)?;
        }
        if let Some(err) = self.error.take() {
            return Err(AgentError::Provider(err));
        }
        if !self.seen_sse {
            return Ok(None);
        }
        let tool_calls: Vec<ToolCall> = self
            .tool_calls
            .iter()
            .filter(|(_, t)| !t.name.is_empty())
            .map(|(idx, t)| {
                let args_text = t.arguments.trim();
                let args = if args_text.is_empty() {
                    Json::obj()
                } else {
                    Json::parse(args_text).map_err(|e| {
                        AgentError::Provider(format!(
                            "streamed tool call {} ('{}') has invalid JSON arguments: {}",
                            idx, t.name, e
                        ))
                    })?
                };
                let id = if t.id.is_empty() {
                    format!("call_{}", idx)
                } else {
                    t.id.clone()
                };
                Ok(ToolCall::new(id, t.name.clone(), args))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut usage = self.usage.clone();
        if usage.total_tokens == 0 {
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens;
        }
        let message = if tool_calls.is_empty() {
            Message::assistant(self.content.clone())
        } else {
            let content = if self.content.is_empty() {
                None
            } else {
                Some(self.content.clone())
            };
            Message::assistant_tool_calls(content, tool_calls)
        };
        Ok(Some(CompletionResponse {
            message,
            usage,
            finish_reason: self.finish_reason.clone(),
            model: self.model.clone(),
        }))
    }

    fn process_events(
        &mut self,
        events: Vec<SseEvent>,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<()> {
        for ev in events {
            if self.done {
                break;
            }
            self.seen_sse = true;
            self.events += 1;
            let data = ev.data.trim();
            if data.is_empty() {
                continue;
            }
            if data == "[DONE]" {
                self.done = true;
                continue;
            }
            let json = Json::parse(data)
                .map_err(|e| AgentError::Provider(format!("SSE data is not valid JSON: {}", e)))?;
            if let Some(err) = json.get("error") {
                if !err.is_null() {
                    let msg = err
                        .get("message")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| err.stringify());
                    self.error = Some(format!("API stream error: {}", msg));
                    return Ok(());
                }
            }
            if let Some(m) = json.get("model").and_then(|v| v.as_str()) {
                if !m.is_empty() {
                    self.model = Some(m.to_string());
                }
            }
            if let Some(u) = json.get("usage") {
                if !u.is_null() {
                    let get = |k: &str| -> u64 {
                        u.get(k).and_then(|v| v.as_i64()).unwrap_or(0).max(0) as u64
                    };
                    let p = get("prompt_tokens");
                    let c = get("completion_tokens");
                    let t = match u.get("total_tokens").and_then(|v| v.as_i64()) {
                        Some(t) if t >= 0 => t as u64,
                        _ => p + c,
                    };
                    if p > 0 || c > 0 || t > 0 {
                        self.usage = Usage {
                            prompt_tokens: p,
                            completion_tokens: c,
                            total_tokens: t,
                        };
                    }
                }
            }
            let choices = match json.get("choices").and_then(|v| v.as_array()) {
                Some(c) => c,
                None => continue,
            };
            let first = match choices
                .iter()
                .find(|c| c.get("index").and_then(|v| v.as_i64()).unwrap_or(0) == 0)
            {
                Some(c) => c,
                None => continue,
            };
            if let Some(fr) = first.get("finish_reason").and_then(|v| v.as_str()) {
                self.finish_reason = Some(fr.to_string());
            }
            // OpenAI sends "delta"; some compatible servers send "message"
            // even while streaming.  Accept either.
            let delta = first.get("delta").or_else(|| first.get("message"));
            let delta = match delta {
                Some(d) if !d.is_null() => d,
                _ => continue,
            };
            if let Some(content) = delta.get("content").and_then(|v| v.as_str()) {
                if !content.is_empty() {
                    self.content.push_str(content);
                    on_delta(content);
                }
            }
            if let Some(calls) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for (pos, call) in calls.iter().enumerate() {
                    let index = call
                        .get("index")
                        .and_then(|v| v.as_i64())
                        .filter(|i| *i >= 0)
                        .map(|i| i as usize)
                        .unwrap_or(pos);
                    let acc = self.tool_calls.entry(index).or_default();
                    if let Some(id) = call.get("id").and_then(|v| v.as_str()) {
                        if !id.is_empty() {
                            acc.id = id.to_string();
                        }
                    }
                    let func = call.get("function").unwrap_or(call);
                    if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                        if !name.is_empty() {
                            // Standard delta streams send the name once; if a
                            // server resends the full name, do not duplicate it.
                            if acc.name.is_empty() {
                                acc.name = name.to_string();
                            } else if acc.name != name && !acc.name.ends_with(name) {
                                acc.name.push_str(name);
                            }
                        }
                    }
                    if let Some(args) = func.get("arguments") {
                        match args {
                            Json::Str(s) => acc.arguments.push_str(s),
                            Json::Object(_) => acc.arguments = args.stringify(),
                            _ => {}
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Rough token accounting helper for streamed responses without a usage chunk.
pub fn estimate_stream_tokens(response: &CompletionResponse) -> Usage {
    if response.usage.total_tokens > 0 {
        return response.usage.clone();
    }
    let completion = estimate_tokens(&response.message.text());
    Usage {
        prompt_tokens: 0,
        completion_tokens: completion,
        total_tokens: completion,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data_of(events: &[SseEvent]) -> Vec<&str> {
        events.iter().map(|e| e.data.as_str()).collect()
    }

    #[test]
    fn parser_handles_crlf_lf_cr_and_chunk_splits() {
        let mut p = SseParser::new();
        let mut events = p.feed("data: a\r\n\r\ndata: b\n\nevent: x\rdata: c\r\r");
        assert_eq!(data_of(&events), vec!["a", "b", "c"]);
        assert_eq!(events[2].event.as_deref(), Some("x"));
        assert_eq!(p.events_dispatched(), 3);

        // Split CRLF across chunks and split a line mid-way.
        let mut p = SseParser::new();
        events.clear();
        events.extend(p.feed("da"));
        events.extend(p.feed("ta: hello\r"));
        events.extend(p.feed("\n\r"));
        events.extend(p.feed("\n"));
        assert_eq!(data_of(&events), vec!["hello"]);

        // A bare CR line ending is also accepted.
        let mut p = SseParser::new();
        let events = p.feed("data: cr-only\r\r");
        assert_eq!(data_of(&events), vec!["cr-only"]);
    }

    #[test]
    fn parser_multiline_comments_fields_and_no_data_events() {
        let mut p = SseParser::new();
        let events = p.feed(
            ": keepalive comment\nid: 42\nretry: 1000\nevent: weird\n\ndata: line1\ndata: line2\n\ndata:no-space\n\n",
        );
        // First block has no data line -> not dispatched.
        assert_eq!(data_of(&events), vec!["line1\nline2", "no-space"]);
        assert_eq!(events[0].id.as_deref(), Some("42"));
        assert_eq!(events[0].event, None);

        // Single leading space after ':' is stripped, further spaces kept.
        let events = parse_sse_document("data:  two\n\n");
        assert_eq!(data_of(&events), vec![" two"]);
    }

    #[test]
    fn parser_finish_and_document_helper() {
        let mut p = SseParser::new();
        let events = p.feed("data: tail");
        assert!(events.is_empty());
        let last = p.finish().unwrap();
        assert_eq!(last.data, "tail");
        assert!(p.finish().is_none());

        let events = parse_sse_document("data: one\n\ndata: two");
        assert_eq!(data_of(&events), vec!["one", "two"]);
    }

    fn chunk_delta(json: &str) -> String {
        format!("data: {}\n\n", json)
    }

    #[test]
    fn decoder_assembles_content_deltas_across_arbitrary_chunks() {
        let body = [
            chunk_delta(r#"{"model":"m1","choices":[{"index":0,"delta":{"role":"assistant"}}]}"#),
            chunk_delta(r#"{"choices":[{"index":0,"delta":{"content":"Hel"}}]}"#),
            chunk_delta(r#"{"choices":[{"index":0,"delta":{"content":"lo"}}]}"#),
            chunk_delta(r#"{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#),
            chunk_delta(r#"{"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#),
            "data: [DONE]\n\n".to_string(),
        ]
        .concat();
        // Feed one byte at a time (valid UTF-8 boundaries for ASCII input).
        let mut dec = OpenAiStreamDecoder::new();
        let mut deltas: Vec<String> = Vec::new();
        for ch in body.chars() {
            let s = ch.to_string();
            dec.feed(&s, &mut |d| deltas.push(d.to_string())).unwrap();
        }
        let resp = dec
            .finish(&mut |d| deltas.push(d.to_string()))
            .unwrap()
            .unwrap();
        assert!(dec.saw_sse());
        assert_eq!(deltas, vec!["Hel", "lo"]);
        assert_eq!(resp.message.content.as_deref(), Some("Hello"));
        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
        assert_eq!(resp.model.as_deref(), Some("m1"));
        assert_eq!(resp.usage.total_tokens, 5);
        assert!(resp.message.tool_calls.is_empty());
        assert!(dec.raw_body().starts_with("data: "));
    }

    #[test]
    fn decoder_accumulates_tool_call_fragments_by_index() {
        let body = [
            chunk_delta(r#"{"choices":[{"index":0,"delta":{"role":"assistant","content":null,"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"add","arguments":""}}]}}]}"#),
            chunk_delta(r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"a\":"}}]}}]}"#),
            chunk_delta(r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"2}"}}]}}]}"#),
            chunk_delta(r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_2","function":{"name":"echo","arguments":"{}"}}]}}]}"#),
            chunk_delta(r#"{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#),
            "data: [DONE]\n\n".to_string(),
        ]
        .concat();
        let mut dec = OpenAiStreamDecoder::new();
        let mut deltas: Vec<String> = Vec::new();
        dec.feed(&body[..37], &mut |d| deltas.push(d.to_string()))
            .unwrap();
        dec.feed(&body[37..], &mut |d| deltas.push(d.to_string()))
            .unwrap();
        let resp = dec
            .finish(&mut |d| deltas.push(d.to_string()))
            .unwrap()
            .unwrap();
        assert!(deltas.is_empty());
        assert!(resp.message.content.is_none());
        assert_eq!(resp.message.tool_calls.len(), 2);
        assert_eq!(resp.message.tool_calls[0].id, "call_1");
        assert_eq!(resp.message.tool_calls[0].name, "add");
        assert_eq!(
            resp.message.tool_calls[0]
                .arguments
                .get("a")
                .unwrap()
                .as_i64(),
            Some(2)
        );
        assert_eq!(resp.message.tool_calls[1].id, "call_2");
        assert_eq!(resp.message.tool_calls[1].name, "echo");
        assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn decoder_reports_errors_and_non_sse_bodies() {
        // Error object inside a 200 SSE stream.
        let mut dec = OpenAiStreamDecoder::new();
        let mut noop = |_: &str| {};
        dec.feed(
            "data: {\"error\":{\"message\":\"rate limited\"}}\n\n",
            &mut noop,
        )
        .unwrap();
        let err = dec.finish(&mut noop).unwrap_err();
        assert!(matches!(err, AgentError::Provider(ref m) if m.contains("rate limited")));

        // Malformed JSON event.
        let mut dec = OpenAiStreamDecoder::new();
        let err = dec.feed("data: {oops\n\n", &mut noop).unwrap_err();
        assert!(matches!(err, AgentError::Provider(_)));

        // Invalid tool argument JSON is reported at finish.
        let mut dec = OpenAiStreamDecoder::new();
        dec.feed(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":\"{bad\"}}]}}]}\n\n",
            &mut noop,
        )
        .unwrap();
        let err = dec.finish(&mut noop).unwrap_err();
        assert!(matches!(err, AgentError::Provider(ref m) if m.contains("invalid JSON arguments")));

        // Plain JSON body is not SSE.
        let mut dec = OpenAiStreamDecoder::new();
        dec.feed("{\"choices\":[]}", &mut noop).unwrap();
        assert!(!dec.saw_sse());
        assert!(dec.finish(&mut noop).unwrap().is_none());
        assert_eq!(dec.raw_body(), "{\"choices\":[]}");

        // Stream truncated before [DONE] still assembles from complete events.
        let mut dec = OpenAiStreamDecoder::new();
        dec.feed(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n",
            &mut noop,
        )
        .unwrap();
        let resp = dec.finish(&mut noop).unwrap().unwrap();
        assert_eq!(resp.message.content.as_deref(), Some("partial"));
    }
}
