//! # llm-gateway
//!
//! An OpenAI-compatible gateway in front of LLM providers (Amazon Bedrock,
//! Anthropic, any OpenAI-compatible server). Apps get one API; the platform
//! team gets routing with fallback, circuit breaking, rate limits, budgets,
//! caching, PII redaction, cost accounting and GenAI-semconv telemetry.

pub mod canonical;
pub mod config;
pub mod controls;
pub mod cost;
pub mod error;
pub mod providers;
pub mod routing;
pub mod telemetry;
pub mod wire;

pub use config::Config;
