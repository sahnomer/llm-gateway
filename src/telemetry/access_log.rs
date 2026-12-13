//! Structured JSON access log: one record per client request.
//!
//! The schema is also the format of `scenarios/llm/*/fixtures/*/logs.jsonl`,
//! so offline analysis tools (e.g. the SRE agent) and the gateway agree.

use std::io::Write;
use std::sync::Arc;

use chrono::{DateTime, Utc};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::error::AttemptSummary;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AccessLogRecord {
    pub ts: DateTime<Utc>,
    /// Always `llm-gateway`.
    pub source: String,
    /// `info` (2xx), `warn` (4xx / degraded), `error` (5xx).
    pub level: String,
    pub message: String,
    pub request_id: String,
    pub key: Option<String>,
    pub team: Option<String>,
    /// Alias requested by the client.
    pub model: String,
    /// Provider/model that served the request (absent on failure).
    pub provider: Option<String>,
    pub provider_model: Option<String>,
    pub status: u16,
    pub error_code: Option<String>,
    /// `gateway` | `rate_limit` | `budget` | `upstream`.
    pub error_source: Option<String>,
    pub stream: bool,
    /// `hit` | `miss` | `bypass`.
    pub cache: String,
    pub attempts: Vec<AttemptSummary>,
    pub fallback: bool,
    pub latency_ms: u64,
    pub ttft_ms: Option<u64>,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
    pub budget_spent_usd: Option<f64>,
    pub budget_limit_usd: Option<f64>,
    #[serde(default)]
    pub redactions: u32,
}

pub trait AccessLogSink: Send + Sync {
    fn write(&self, record: &AccessLogRecord);
}

/// Writes JSON lines to stdout (the container-native log transport).
#[derive(Debug, Default)]
pub struct StdoutSink;

impl AccessLogSink for StdoutSink {
    fn write(&self, record: &AccessLogRecord) {
        if let Ok(line) = serde_json::to_string(record) {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{line}");
        }
    }
}

/// Discards records (access logging disabled).
#[derive(Debug, Default)]
pub struct NullSink;

impl AccessLogSink for NullSink {
    fn write(&self, _record: &AccessLogRecord) {}
}

/// Keeps records in memory; used by tests and the benchmark.
#[derive(Debug, Default, Clone)]
pub struct MemorySink {
    records: Arc<Mutex<Vec<AccessLogRecord>>>,
}

impl MemorySink {
    pub fn records(&self) -> Vec<AccessLogRecord> {
        self.records.lock().clone()
    }

    pub fn clear(&self) {
        self.records.lock().clear();
    }
}

impl AccessLogSink for MemorySink {
    fn write(&self, record: &AccessLogRecord) {
        self.records.lock().push(record.clone());
    }
}
