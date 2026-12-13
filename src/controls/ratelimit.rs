//! Token-bucket rate limiting per virtual key: requests/min and tokens/min.
//!
//! Token limits have a chicken-and-egg problem: the true token count is only
//! known after the provider answers. We debit an *estimate* up front and
//! settle the difference afterwards; the bucket may go negative, which
//! throttles the key until it refills — exact over any window longer than one
//! request.

use std::collections::HashMap;
use std::time::Duration;

use parking_lot::Mutex;
use tokio::time::Instant;

use crate::config::RateLimitConfig;
use crate::error::LimitKind;

#[derive(Debug, Clone)]
pub struct TokenBucket {
    capacity: f64,
    level: f64,
    refill_per_sec: f64,
    last: Instant,
}

impl TokenBucket {
    pub fn per_minute(limit: u32, now: Instant) -> Self {
        let capacity = f64::from(limit.max(1));
        Self {
            capacity,
            level: capacity,
            refill_per_sec: capacity / 60.0,
            last: now,
        }
    }

    fn refill(&mut self, now: Instant) {
        let elapsed = now.saturating_duration_since(self.last).as_secs_f64();
        self.level = (self.level + elapsed * self.refill_per_sec).min(self.capacity);
        self.last = now;
    }

    /// Time until `amount` (capped at capacity) is available; zero if available now.
    fn wait_for(&self, amount: f64) -> Duration {
        let need = amount.min(self.capacity) - self.level;
        if need <= 0.0 {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(need / self.refill_per_sec)
        }
    }

    fn take(&mut self, amount: f64) {
        self.level -= amount;
    }

    pub fn level(&self) -> f64 {
        self.level
    }
}

#[derive(Debug)]
struct KeyBuckets {
    cfg: RateLimitConfig,
    requests: Option<TokenBucket>,
    tokens: Option<TokenBucket>,
}

impl KeyBuckets {
    fn new(cfg: RateLimitConfig, now: Instant) -> Self {
        Self {
            cfg,
            requests: cfg
                .requests_per_minute
                .map(|l| TokenBucket::per_minute(l, now)),
            tokens: cfg
                .tokens_per_minute
                .map(|l| TokenBucket::per_minute(l, now)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateLimitRejection {
    pub limit: LimitKind,
    pub retry_after: Duration,
}

#[derive(Debug, Default)]
pub struct RateLimiter {
    keys: Mutex<HashMap<String, KeyBuckets>>,
}

impl RateLimiter {
    /// Admit one request estimated at `est_tokens`, or say which limit rejected it.
    /// Nothing is consumed on rejection.
    pub fn check(
        &self,
        key: &str,
        cfg: &RateLimitConfig,
        est_tokens: u64,
    ) -> Result<(), RateLimitRejection> {
        let now = Instant::now();
        let mut keys = self.keys.lock();
        let entry = keys
            .entry(key.to_owned())
            .or_insert_with(|| KeyBuckets::new(*cfg, now));
        if entry.cfg != *cfg {
            // Limits changed via hot reload: start fresh with the new capacity.
            *entry = KeyBuckets::new(*cfg, now);
        }
        let est = est_tokens as f64;
        if let Some(b) = entry.requests.as_mut() {
            b.refill(now);
            let wait = b.wait_for(1.0);
            if !wait.is_zero() {
                return Err(RateLimitRejection {
                    limit: LimitKind::Requests,
                    retry_after: wait,
                });
            }
        }
        if let Some(b) = entry.tokens.as_mut() {
            b.refill(now);
            let wait = b.wait_for(est);
            if !wait.is_zero() {
                return Err(RateLimitRejection {
                    limit: LimitKind::Tokens,
                    retry_after: wait,
                });
            }
        }
        if let Some(b) = entry.requests.as_mut() {
            b.take(1.0);
        }
        if let Some(b) = entry.tokens.as_mut() {
            b.take(est);
        }
        Ok(())
    }

    /// Correct the token bucket once real usage is known.
    pub fn settle(&self, key: &str, est_tokens: u64, actual_tokens: u64) {
        if let Some(b) = self
            .keys
            .lock()
            .get_mut(key)
            .and_then(|k| k.tokens.as_mut())
        {
            b.take(actual_tokens as f64 - est_tokens as f64);
        }
    }

    #[cfg(test)]
    fn token_level(&self, key: &str) -> Option<f64> {
        self.keys
            .lock()
            .get(key)
            .and_then(|k| k.tokens.as_ref())
            .map(TokenBucket::level)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(rpm: Option<u32>, tpm: Option<u32>) -> RateLimitConfig {
        RateLimitConfig {
            requests_per_minute: rpm,
            tokens_per_minute: tpm,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn request_limit_and_refill() {
        let rl = RateLimiter::default();
        let c = cfg(Some(2), None);
        assert!(rl.check("k", &c, 10).is_ok());
        assert!(rl.check("k", &c, 10).is_ok());
        let rej = rl.check("k", &c, 10).unwrap_err();
        assert_eq!(rej.limit, LimitKind::Requests);
        assert!(
            rej.retry_after > Duration::from_secs(29) && rej.retry_after <= Duration::from_secs(30)
        );
        // Other keys are independent.
        assert!(rl.check("other", &c, 10).is_ok());
        tokio::time::advance(Duration::from_secs(30)).await;
        assert!(rl.check("k", &c, 10).is_ok());
    }

    #[tokio::test(start_paused = true)]
    async fn token_limit_settles_actual_usage() {
        let rl = RateLimiter::default();
        let c = cfg(None, Some(1_000));
        assert!(rl.check("k", &c, 100).is_ok());
        // The provider reported far more tokens than estimated.
        rl.settle("k", 100, 1_500);
        assert!(rl.token_level("k").unwrap() < 0.0);
        let rej = rl.check("k", &c, 10).unwrap_err();
        assert_eq!(rej.limit, LimitKind::Tokens);
        tokio::time::advance(rej.retry_after).await;
        assert!(rl.check("k", &c, 10).is_ok());
    }

    #[tokio::test(start_paused = true)]
    async fn oversized_request_is_admitted_when_bucket_full() {
        let rl = RateLimiter::default();
        let c = cfg(None, Some(100));
        assert!(
            rl.check("k", &c, 10_000).is_ok(),
            "capped at capacity, not unservable forever"
        );
        assert!(rl.check("k", &c, 1).is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn rejection_consumes_nothing() {
        let rl = RateLimiter::default();
        let c = cfg(Some(10), Some(100));
        assert!(rl.check("k", &c, 100).is_ok());
        assert_eq!(rl.check("k", &c, 50).unwrap_err().limit, LimitKind::Tokens);
        tokio::time::advance(Duration::from_secs(60)).await;
        // 9 request tokens left + refilled; tokens bucket full again.
        assert!(rl.check("k", &c, 100).is_ok());
    }
}
