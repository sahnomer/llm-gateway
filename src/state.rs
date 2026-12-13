//! Application state.
//!
//! * [`Runtime`] — everything derived from config (providers, routes, keys,
//!   pricing, hooks). Immutable; swapped atomically on hot reload.
//! * [`Shared`] — stateful components that must survive reloads: circuit
//!   breakers, latency stats, rate-limit buckets, the spend ledger, the cache,
//!   metrics and the access-log sink.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context;
use arc_swap::ArcSwap;
use chrono::{DateTime, Utc};
use sha2::{Digest, Sha256};

use crate::config::{BudgetConfig, Config, ModelRoute, RateLimitConfig};
use crate::controls::budget::{InMemoryUsageStore, UsageStore};
use crate::controls::cache::{InMemoryCache, ResponseCache};
use crate::controls::ratelimit::RateLimiter;
use crate::controls::redact::{PromptHook, Redactor};
use crate::cost::PricingTable;
use crate::providers::{DefaultProviderFactory, ProviderFactory};
use crate::routing::breaker::BreakerRegistry;
use crate::routing::strategy::LatencyTracker;
use crate::routing::{ProviderEntry, ProviderSettings};
use crate::telemetry::access_log::{AccessLogSink, NullSink};
use crate::telemetry::metrics::Metrics;

/// Hex SHA-256 of a virtual key; only hashes are kept in memory.
pub fn hash_key(raw: &str) -> String {
    hex::encode(Sha256::digest(raw.as_bytes()))
}

#[derive(Debug, Clone)]
pub struct VirtualKey {
    pub name: String,
    pub team: Option<String>,
    allowed_models: HashSet<String>,
    pub rate_limit: Option<RateLimitConfig>,
    pub budget: Option<BudgetConfig>,
}

impl VirtualKey {
    pub fn allows(&self, alias: &str) -> bool {
        self.allowed_models.is_empty() || self.allowed_models.contains(alias)
    }
}

pub struct Runtime {
    pub config: Config,
    pub providers: HashMap<String, ProviderEntry>,
    pub routes: HashMap<String, ModelRoute>,
    keys: HashMap<String, Arc<VirtualKey>>,
    pub pricing: PricingTable,
    pub hooks: Vec<Arc<dyn PromptHook>>,
    pub admin_token: Option<String>,
    pub loaded_at: DateTime<Utc>,
}

impl Runtime {
    pub async fn build(config: Config, factory: &dyn ProviderFactory) -> anyhow::Result<Self> {
        config.validate()?;
        let mut providers = HashMap::new();
        for (name, pcfg) in &config.providers {
            let provider = factory.build(name, pcfg).await?;
            providers.insert(
                name.clone(),
                ProviderEntry {
                    provider,
                    settings: ProviderSettings::from_config(pcfg, &config.retry),
                },
            );
        }
        let routes = config
            .models
            .iter()
            .map(|r| (r.alias.clone(), r.clone()))
            .collect();
        let keys = config
            .keys
            .iter()
            .map(|k| {
                let hash = match (&k.key, &k.key_sha256) {
                    (Some(raw), _) => hash_key(raw),
                    (None, Some(h)) => h.to_ascii_lowercase(),
                    (None, None) => unreachable!("validated"),
                };
                let vk = VirtualKey {
                    name: k.name.clone(),
                    team: k.team.clone(),
                    allowed_models: k.allowed_models.iter().cloned().collect(),
                    rate_limit: k.rate_limit,
                    budget: k.budget,
                };
                (hash, Arc::new(vk))
            })
            .collect();
        let mut hooks: Vec<Arc<dyn PromptHook>> = Vec::new();
        if config.redaction.enabled {
            hooks.push(Arc::new(
                Redactor::from_config(&config.redaction).context("building PII redactor")?,
            ));
        }
        Ok(Self {
            pricing: PricingTable::new(config.pricing.clone()),
            admin_token: config.server.resolve_admin_token(),
            providers,
            routes,
            keys,
            hooks,
            loaded_at: Utc::now(),
            config,
        })
    }

    /// Look up a virtual key by its raw value.
    pub fn authenticate(&self, raw: &str) -> Option<Arc<VirtualKey>> {
        self.keys.get(&hash_key(raw)).cloned()
    }

    pub fn virtual_keys(&self) -> impl Iterator<Item = &Arc<VirtualKey>> {
        self.keys.values()
    }
}

pub struct Shared {
    pub breakers: BreakerRegistry,
    pub latency: LatencyTracker,
    pub rate_limiter: RateLimiter,
    pub usage: Arc<dyn UsageStore>,
    pub cache: Arc<dyn ResponseCache>,
    pub metrics: Metrics,
    pub access_log: Arc<dyn AccessLogSink>,
}

struct StateInner {
    runtime: ArcSwap<Runtime>,
    shared: Shared,
    factory: Arc<dyn ProviderFactory>,
    config_path: Option<PathBuf>,
    reload_lock: tokio::sync::Mutex<()>,
}

/// Cheaply cloneable handle passed to handlers.
#[derive(Clone)]
pub struct AppState {
    inner: Arc<StateInner>,
}

impl AppState {
    pub fn builder(config: Config) -> AppStateBuilder {
        AppStateBuilder {
            config,
            factory: None,
            access_log: None,
            usage: None,
            cache: None,
            config_path: None,
        }
    }

    pub fn runtime(&self) -> Arc<Runtime> {
        self.inner.runtime.load_full()
    }

    pub fn shared(&self) -> &Shared {
        &self.inner.shared
    }

    pub fn metrics(&self) -> &Metrics {
        &self.inner.shared.metrics
    }

    pub fn config_path(&self) -> Option<&PathBuf> {
        self.inner.config_path.as_ref()
    }

    /// Build a new runtime from `config` and swap it in atomically. In-flight
    /// requests keep the runtime they started with. On error nothing changes.
    pub async fn reload(&self, config: Config) -> anyhow::Result<()> {
        let _guard = self.inner.reload_lock.lock().await;
        let result = Runtime::build(config, self.inner.factory.as_ref()).await;
        let label = if result.is_ok() { "success" } else { "error" };
        self.metrics()
            .config_reloads
            .with_label_values(&[label])
            .inc();
        let runtime = result?;
        self.apply(&runtime);
        self.inner.runtime.store(Arc::new(runtime));
        Ok(())
    }

    /// Sync long-lived components with a (new) runtime.
    fn apply(&self, runtime: &Runtime) {
        let shared = &self.inner.shared;
        let breakers: Vec<_> = runtime
            .providers
            .iter()
            .map(|(n, e)| (n.clone(), e.settings.breaker.clone()))
            .collect();
        shared.breakers.sync(&breakers);
        for (name, state) in shared.breakers.snapshot() {
            shared
                .metrics
                .breaker_state
                .with_label_values(&[&name])
                .set(state.as_gauge());
        }
        for key in runtime.virtual_keys() {
            if let Some(b) = key.budget {
                shared
                    .metrics
                    .budget_limit_usd
                    .with_label_values(&[&key.name])
                    .set(b.monthly_usd);
            }
        }
    }
}

pub struct AppStateBuilder {
    config: Config,
    factory: Option<Arc<dyn ProviderFactory>>,
    access_log: Option<Arc<dyn AccessLogSink>>,
    usage: Option<Arc<dyn UsageStore>>,
    cache: Option<Arc<dyn ResponseCache>>,
    config_path: Option<PathBuf>,
}

impl AppStateBuilder {
    pub fn provider_factory(mut self, factory: Arc<dyn ProviderFactory>) -> Self {
        self.factory = Some(factory);
        self
    }

    pub fn access_log(mut self, sink: Arc<dyn AccessLogSink>) -> Self {
        self.access_log = Some(sink);
        self
    }

    pub fn usage_store(mut self, store: Arc<dyn UsageStore>) -> Self {
        self.usage = Some(store);
        self
    }

    pub fn cache(mut self, cache: Arc<dyn ResponseCache>) -> Self {
        self.cache = Some(cache);
        self
    }

    /// File to re-read on `POST /admin/reload` and watch for changes.
    pub fn config_path(mut self, path: PathBuf) -> Self {
        self.config_path = Some(path);
        self
    }

    pub async fn build(self) -> anyhow::Result<AppState> {
        let factory = self
            .factory
            .unwrap_or_else(|| Arc::new(DefaultProviderFactory::default()));
        let cache = self
            .cache
            .unwrap_or_else(|| Arc::new(InMemoryCache::new(self.config.cache.max_entries)));
        let runtime = Runtime::build(self.config, factory.as_ref()).await?;
        let state = AppState {
            inner: Arc::new(StateInner {
                runtime: ArcSwap::from_pointee(runtime),
                shared: Shared {
                    breakers: BreakerRegistry::default(),
                    latency: LatencyTracker::default(),
                    rate_limiter: RateLimiter::default(),
                    usage: self
                        .usage
                        .unwrap_or_else(|| Arc::new(InMemoryUsageStore::new())),
                    cache,
                    metrics: Metrics::new(),
                    access_log: self.access_log.unwrap_or_else(|| Arc::new(NullSink)),
                },
                factory,
                config_path: self.config_path,
                reload_lock: tokio::sync::Mutex::new(()),
            }),
        };
        state.apply(&state.runtime());
        Ok(state)
    }
}
