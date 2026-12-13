//! Per-provider circuit breaker (closed -> open -> half-open -> closed).
//!
//! Counts *consecutive* health failures (see
//! [`ProviderErrorKind::counts_toward_breaker`](crate::error::ProviderErrorKind::counts_toward_breaker)).
//! While open, calls are rejected locally so a degraded provider is shed
//! instantly instead of costing every request a timeout. After `open_ms`, a
//! limited number of probe requests are let through (half-open); one success
//! closes the circuit, one failure re-opens it.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use serde::Serialize;
use tokio::time::Instant;

use crate::config::BreakerConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BreakerState {
    Closed,
    Open,
    HalfOpen,
}

impl BreakerState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Closed => "closed",
            Self::Open => "open",
            Self::HalfOpen => "half_open",
        }
    }

    /// Numeric encoding for the Prometheus gauge.
    pub fn as_gauge(self) -> i64 {
        match self {
            Self::Closed => 0,
            Self::Open => 1,
            Self::HalfOpen => 2,
        }
    }
}

#[derive(Debug)]
enum State {
    Closed { failures: u32 },
    Open { until: Instant },
    HalfOpen { in_flight: u32 },
}

impl State {
    fn public(&self) -> BreakerState {
        match self {
            State::Closed { .. } => BreakerState::Closed,
            State::Open { .. } => BreakerState::Open,
            State::HalfOpen { .. } => BreakerState::HalfOpen,
        }
    }
}

#[derive(Debug)]
struct Inner {
    cfg: BreakerConfig,
    state: State,
}

/// Returned when a call changed the breaker state, so callers can emit metrics/logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transition {
    pub from: BreakerState,
    pub to: BreakerState,
}

#[derive(Debug)]
pub struct CircuitBreaker {
    inner: Mutex<Inner>,
}

/// Outcome of asking the breaker for permission to call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    Allowed(Option<Transition>),
    /// Rejected; contains how long until the next probe is allowed.
    Rejected(Duration),
}

impl CircuitBreaker {
    pub fn new(cfg: BreakerConfig) -> Self {
        Self {
            inner: Mutex::new(Inner {
                cfg,
                state: State::Closed { failures: 0 },
            }),
        }
    }

    pub fn state(&self) -> BreakerState {
        self.inner.lock().state.public()
    }

    pub fn update_config(&self, cfg: BreakerConfig) {
        self.inner.lock().cfg = cfg;
    }

    pub fn try_acquire(&self) -> Admission {
        let mut inner = self.inner.lock();
        let now = Instant::now();
        let max_probes = inner.cfg.half_open_max_requests.max(1);
        match inner.state {
            State::Closed { .. } => Admission::Allowed(None),
            State::Open { until } if now < until => Admission::Rejected(until - now),
            State::Open { .. } => {
                inner.state = State::HalfOpen { in_flight: 1 };
                Admission::Allowed(Some(Transition {
                    from: BreakerState::Open,
                    to: BreakerState::HalfOpen,
                }))
            }
            State::HalfOpen { ref mut in_flight } if *in_flight < max_probes => {
                *in_flight += 1;
                Admission::Allowed(None)
            }
            State::HalfOpen { .. } => Admission::Rejected(Duration::ZERO),
        }
    }

    pub fn on_success(&self) -> Option<Transition> {
        let mut inner = self.inner.lock();
        let from = inner.state.public();
        inner.state = State::Closed { failures: 0 };
        (from != BreakerState::Closed).then_some(Transition {
            from,
            to: BreakerState::Closed,
        })
    }

    pub fn on_failure(&self) -> Option<Transition> {
        let mut inner = self.inner.lock();
        let open_for = Duration::from_millis(inner.cfg.open_ms);
        let threshold = inner.cfg.failure_threshold.max(1);
        let from = inner.state.public();
        match inner.state {
            State::Closed { ref mut failures } => {
                *failures += 1;
                if *failures < threshold {
                    return None;
                }
            }
            // A failure while open (a call admitted just before opening) changes nothing.
            State::Open { .. } => return None,
            State::HalfOpen { .. } => {}
        }
        inner.state = State::Open {
            until: Instant::now() + open_for,
        };
        Some(Transition {
            from,
            to: BreakerState::Open,
        })
    }

    /// The call finished with an outcome that says nothing about provider health
    /// (e.g. invalid request, unknown model): release a half-open probe slot.
    pub fn on_neutral(&self) {
        let mut inner = self.inner.lock();
        if let State::HalfOpen { ref mut in_flight } = inner.state {
            *in_flight = in_flight.saturating_sub(1);
        }
    }
}

/// Breakers keyed by provider name; survives config reloads.
#[derive(Debug, Default)]
pub struct BreakerRegistry {
    breakers: Mutex<HashMap<String, Arc<CircuitBreaker>>>,
}

impl BreakerRegistry {
    pub fn get_or_create(&self, provider: &str, cfg: &BreakerConfig) -> Arc<CircuitBreaker> {
        let mut map = self.breakers.lock();
        if let Some(b) = map.get(provider) {
            return b.clone();
        }
        let b = Arc::new(CircuitBreaker::new(cfg.clone()));
        map.insert(provider.to_owned(), b.clone());
        b
    }

    /// Apply new settings after a reload; state is preserved, removed providers dropped.
    pub fn sync(&self, configs: &[(String, BreakerConfig)]) {
        let mut map = self.breakers.lock();
        map.retain(|name, _| configs.iter().any(|(n, _)| n == name));
        for (name, cfg) in configs {
            map.entry(name.clone())
                .and_modify(|b| b.update_config(cfg.clone()))
                .or_insert_with(|| Arc::new(CircuitBreaker::new(cfg.clone())));
        }
    }

    pub fn snapshot(&self) -> Vec<(String, BreakerState)> {
        let mut v: Vec<_> = self
            .breakers
            .lock()
            .iter()
            .map(|(k, b)| (k.clone(), b.state()))
            .collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(threshold: u32, open_ms: u64) -> BreakerConfig {
        BreakerConfig {
            failure_threshold: threshold,
            open_ms,
            half_open_max_requests: 1,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn opens_after_threshold_and_recovers_via_half_open() {
        let b = CircuitBreaker::new(cfg(3, 1_000));
        assert_eq!(b.on_failure(), None);
        assert_eq!(b.on_failure(), None);
        assert_eq!(
            b.on_failure(),
            Some(Transition {
                from: BreakerState::Closed,
                to: BreakerState::Open
            })
        );
        assert!(matches!(b.try_acquire(), Admission::Rejected(d) if d <= Duration::from_secs(1)));

        tokio::time::advance(Duration::from_millis(1_001)).await;
        assert_eq!(
            b.try_acquire(),
            Admission::Allowed(Some(Transition {
                from: BreakerState::Open,
                to: BreakerState::HalfOpen
            }))
        );
        // Only one probe at a time.
        assert!(matches!(b.try_acquire(), Admission::Rejected(_)));
        assert_eq!(
            b.on_success(),
            Some(Transition {
                from: BreakerState::HalfOpen,
                to: BreakerState::Closed
            })
        );
        assert_eq!(b.state(), BreakerState::Closed);
    }

    #[tokio::test(start_paused = true)]
    async fn half_open_failure_reopens() {
        let b = CircuitBreaker::new(cfg(1, 500));
        b.on_failure();
        tokio::time::advance(Duration::from_millis(600)).await;
        assert!(matches!(b.try_acquire(), Admission::Allowed(_)));
        assert_eq!(
            b.on_failure(),
            Some(Transition {
                from: BreakerState::HalfOpen,
                to: BreakerState::Open
            })
        );
        assert!(matches!(b.try_acquire(), Admission::Rejected(_)));
    }

    #[tokio::test]
    async fn success_resets_consecutive_count() {
        let b = CircuitBreaker::new(cfg(2, 1_000));
        b.on_failure();
        b.on_success();
        b.on_failure();
        assert_eq!(b.state(), BreakerState::Closed);
    }

    #[tokio::test(start_paused = true)]
    async fn neutral_outcome_releases_probe() {
        let b = CircuitBreaker::new(cfg(1, 100));
        b.on_failure();
        tokio::time::advance(Duration::from_millis(150)).await;
        assert!(matches!(b.try_acquire(), Admission::Allowed(_)));
        b.on_neutral();
        assert!(matches!(b.try_acquire(), Admission::Allowed(_)));
    }

    #[test]
    fn registry_sync_keeps_state_and_drops_removed() {
        let reg = BreakerRegistry::default();
        reg.get_or_create("a", &cfg(1, 60_000)).on_failure();
        reg.get_or_create("b", &cfg(1, 60_000));
        reg.sync(&[("a".into(), cfg(5, 1_000))]);
        assert_eq!(reg.snapshot(), vec![("a".into(), BreakerState::Open)]);
    }
}
