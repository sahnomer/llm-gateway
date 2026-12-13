//! Exact-match response cache.
//!
//! The key is a SHA-256 over the *semantic* request (resolved alias, messages,
//! tools, sampling params) — never over transport details like `stream` or
//! `user`. Entries are scoped per virtual key by default so one tenant can
//! never read another tenant's completions.

use std::collections::{HashMap, VecDeque};
use std::time::Duration;

use async_trait::async_trait;
use parking_lot::Mutex;
use serde::Serialize;
use sha2::{Digest, Sha256};
use tokio::time::Instant;

use crate::canonical::{ChatRequest, ChatResponse, Message, ToolChoice, ToolDefinition};

/// Storage backend for cached responses. In-memory today; Redis-ready interface.
#[async_trait]
pub trait ResponseCache: Send + Sync {
    async fn get(&self, key: &str) -> Option<ChatResponse>;
    async fn put(&self, key: String, value: ChatResponse, ttl: Duration);
}

#[derive(Serialize)]
struct CacheKeyMaterial<'a> {
    v: u8,
    scope: Option<&'a str>,
    alias: &'a str,
    messages: &'a [Message],
    tools: &'a [ToolDefinition],
    tool_choice: &'a Option<ToolChoice>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    stop: &'a [String],
}

/// Deterministic cache key. `scope` is the virtual key name for per-key caching.
pub fn cache_key(scope: Option<&str>, req: &ChatRequest) -> String {
    let material = CacheKeyMaterial {
        v: 1,
        scope,
        alias: &req.model,
        messages: &req.messages,
        tools: &req.tools,
        tool_choice: &req.tool_choice,
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        stop: &req.stop,
    };
    let bytes = serde_json::to_vec(&material).expect("cache key material serializes");
    hex::encode(Sha256::digest(&bytes))
}

#[derive(Debug)]
struct Entry {
    expires: Instant,
    value: ChatResponse,
}

#[derive(Debug, Default)]
struct Inner {
    map: HashMap<String, Entry>,
    /// Insertion order for FIFO eviction (may contain stale keys; skipped lazily).
    order: VecDeque<String>,
}

/// Bounded in-memory TTL cache with FIFO eviction.
#[derive(Debug)]
pub struct InMemoryCache {
    max_entries: usize,
    inner: Mutex<Inner>,
}

impl InMemoryCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            inner: Mutex::new(Inner::default()),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.lock().map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[async_trait]
impl ResponseCache for InMemoryCache {
    async fn get(&self, key: &str) -> Option<ChatResponse> {
        let mut inner = self.inner.lock();
        match inner.map.get(key) {
            Some(e) if e.expires > Instant::now() => Some(e.value.clone()),
            Some(_) => {
                inner.map.remove(key);
                None
            }
            None => None,
        }
    }

    async fn put(&self, key: String, value: ChatResponse, ttl: Duration) {
        let mut inner = self.inner.lock();
        let now = Instant::now();
        if !inner.map.contains_key(&key) {
            while inner.map.len() >= self.max_entries {
                // Prefer dropping expired entries, then the oldest insertion.
                match inner.order.pop_front() {
                    Some(old) => {
                        inner.map.remove(&old);
                    }
                    None => break,
                }
            }
            inner.order.push_back(key.clone());
        }
        inner.map.insert(
            key,
            Entry {
                expires: now + ttl,
                value,
            },
        );
        // Bound the order queue if many keys were overwritten/expired.
        if inner.order.len() > self.max_entries * 2 {
            let Inner { map, order } = &mut *inner;
            order.retain(|k| map.contains_key(k));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canonical::{FinishReason, Usage};

    fn resp(id: &str) -> ChatResponse {
        ChatResponse {
            id: id.into(),
            model: "m".into(),
            content: Some("hi".into()),
            tool_calls: vec![],
            finish_reason: FinishReason::Stop,
            usage: Usage::new(1, 1),
        }
    }

    #[test]
    fn key_ignores_transport_fields_but_not_semantics() {
        let mut a = ChatRequest::new("smart", vec![Message::user("hello")]);
        let mut b = a.clone();
        b.stream = true;
        b.user = Some("u1".into());
        assert_eq!(cache_key(Some("k"), &a), cache_key(Some("k"), &b));
        assert_ne!(
            cache_key(Some("k"), &a),
            cache_key(Some("other"), &a),
            "scoped per key"
        );
        a.temperature = Some(0.7);
        assert_ne!(cache_key(Some("k"), &a), cache_key(Some("k"), &b));
    }

    #[tokio::test(start_paused = true)]
    async fn ttl_expiry() {
        let c = InMemoryCache::new(10);
        c.put("k".into(), resp("1"), Duration::from_secs(5)).await;
        assert!(c.get("k").await.is_some());
        tokio::time::advance(Duration::from_secs(6)).await;
        assert!(c.get("k").await.is_none());
        assert!(c.is_empty());
    }

    #[tokio::test]
    async fn bounded_fifo_eviction() {
        let c = InMemoryCache::new(2);
        let ttl = Duration::from_secs(60);
        c.put("a".into(), resp("a"), ttl).await;
        c.put("b".into(), resp("b"), ttl).await;
        c.put("a".into(), resp("a2"), ttl).await; // overwrite does not evict
        assert_eq!(c.len(), 2);
        c.put("c".into(), resp("c"), ttl).await;
        assert_eq!(c.len(), 2);
        assert!(c.get("a").await.is_none(), "oldest evicted");
        assert_eq!(c.get("c").await.unwrap().id, "c");
    }
}
