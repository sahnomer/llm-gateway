//! Minimal incremental Server-Sent Events decoder for upstream streams.

use bytes::Bytes;
use futures::{Stream, StreamExt};

use crate::error::{ProviderError, ProviderErrorKind};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

/// Incremental decoder: feed arbitrary byte chunks, get complete events.
/// Handles `\n` and `\r\n`, multi-line `data:`, comments and split UTF-8.
#[derive(Debug, Default)]
pub struct SseDecoder {
    buf: Vec<u8>,
    event: Option<String>,
    data: Vec<String>,
}

impl SseDecoder {
    pub fn push(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut line: Vec<u8> = self.buf.drain(..=pos).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            self.process_line(&String::from_utf8_lossy(&line), &mut out);
        }
        out
    }

    /// Flush a trailing event that was not terminated by a blank line.
    pub fn finish(&mut self) -> Option<SseEvent> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            let line = String::from_utf8_lossy(&std::mem::take(&mut self.buf)).into_owned();
            self.process_line(line.trim_end_matches('\r'), &mut out);
        }
        self.dispatch(&mut out);
        out.pop()
    }

    fn process_line(&mut self, line: &str, out: &mut Vec<SseEvent>) {
        if line.is_empty() {
            self.dispatch(out);
            return;
        }
        if line.starts_with(':') {
            return;
        }
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => self.event = Some(value.to_owned()),
            "data" => self.data.push(value.to_owned()),
            _ => {}
        }
    }

    fn dispatch(&mut self, out: &mut Vec<SseEvent>) {
        if self.data.is_empty() && self.event.is_none() {
            return;
        }
        out.push(SseEvent {
            event: self.event.take(),
            data: std::mem::take(&mut self.data).join("\n"),
        });
    }
}

/// Adapt an HTTP body byte stream into a stream of SSE events.
pub fn decode_stream<S>(
    provider: String,
    body: S,
) -> impl Stream<Item = Result<SseEvent, ProviderError>> + Send
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    async_stream::stream! {
        let mut decoder = SseDecoder::default();
        let mut body = std::pin::pin!(body);
        while let Some(chunk) = body.next().await {
            match chunk {
                Ok(bytes) => {
                    for ev in decoder.push(&bytes) {
                        yield Ok(ev);
                    }
                }
                Err(e) => {
                    let kind = if e.is_timeout() { ProviderErrorKind::Timeout } else { ProviderErrorKind::Connection };
                    yield Err(ProviderError::new(kind, provider.clone(), format!("stream interrupted: {e}")));
                    return;
                }
            }
        }
        if let Some(ev) = decoder.finish() {
            yield Ok(ev);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_split_chunks_and_crlf() {
        let mut d = SseDecoder::default();
        assert!(d.push(b"event: message_start\r\nda").is_empty());
        let evs = d.push(b"ta: {\"a\":1}\r\n\r\n: keepalive\n\ndata: x\ndata: y\n\n");
        assert_eq!(
            evs,
            vec![
                SseEvent {
                    event: Some("message_start".into()),
                    data: "{\"a\":1}".into()
                },
                SseEvent {
                    event: None,
                    data: "x\ny".into()
                },
            ]
        );
    }

    #[test]
    fn finish_flushes_unterminated_event() {
        let mut d = SseDecoder::default();
        assert!(d.push(b"data: [DONE]").is_empty());
        assert_eq!(d.finish().unwrap().data, "[DONE]");
        assert!(d.finish().is_none());
    }

    #[test]
    fn multibyte_utf8_split_across_chunks() {
        let mut d = SseDecoder::default();
        let s = "data: héllo\n\n".as_bytes();
        let (a, b) = s.split_at(8); // splits inside 'é'
        assert!(d.push(a).is_empty());
        assert_eq!(d.push(b)[0].data, "héllo");
    }
}
