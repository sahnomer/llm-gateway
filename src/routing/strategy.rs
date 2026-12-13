//! Target ordering strategies and backoff.

use std::collections::HashMap;
use std::time::Duration;

use parking_lot::Mutex;

use crate::config::{Strategy, Target};

/// Exponentially-weighted moving average of attempt latency per target.
#[derive(Debug, Default)]
pub struct LatencyTracker {
    ewma_ms: Mutex<HashMap<String, f64>>,
}

impl LatencyTracker {
    const ALPHA: f64 = 0.3;

    pub fn key(target: &Target) -> String {
        format!("{}/{}", target.provider, target.model)
    }

    pub fn record(&self, target: &Target, latency: Duration) {
        let ms = latency.as_secs_f64() * 1_000.0;
        self.ewma_ms
            .lock()
            .entry(Self::key(target))
            .and_modify(|v| *v = Self::ALPHA * ms + (1.0 - Self::ALPHA) * *v)
            .or_insert(ms);
    }

    /// Penalize a failed/timed-out target so latency routing moves away from it.
    pub fn penalize(&self, target: &Target, timeout: Duration) {
        self.record(target, timeout);
    }

    pub fn get(&self, target: &Target) -> Option<f64> {
        self.ewma_ms.lock().get(&Self::key(target)).copied()
    }
}

/// Order in which a route's targets are attempted (indexes into `targets`).
pub fn order_targets(
    strategy: Strategy,
    targets: &[Target],
    latency: &LatencyTracker,
) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..targets.len()).collect();
    match strategy {
        Strategy::Ordered => {}
        Strategy::Latency => {
            // Unmeasured targets sort first (explore), then fastest EWMA. Stable sort
            // keeps config order among ties.
            idx.sort_by(|&a, &b| {
                let la = latency.get(&targets[a]).unwrap_or(f64::NEG_INFINITY);
                let lb = latency.get(&targets[b]).unwrap_or(f64::NEG_INFINITY);
                la.total_cmp(&lb)
            });
        }
        Strategy::Weighted => {
            // Weighted random permutation (sampling without replacement).
            let mut pool: Vec<(usize, u64)> = idx
                .iter()
                .map(|&i| (i, u64::from(targets[i].weight)))
                .collect();
            idx.clear();
            while !pool.is_empty() {
                let total: u64 = pool.iter().map(|(_, w)| *w).sum();
                let pick = if total == 0 {
                    0
                } else {
                    let mut r = fastrand::u64(0..total);
                    pool.iter()
                        .position(|(_, w)| {
                            if r < *w {
                                true
                            } else {
                                r -= *w;
                                false
                            }
                        })
                        .unwrap_or(0)
                };
                idx.push(pool.remove(pick).0);
            }
        }
    }
    idx
}

/// "Full jitter" exponential backoff: uniform in `[0, min(max, base * 2^attempt)]`.
/// A provider-supplied `Retry-After` acts as a floor (capped at `max`).
pub fn backoff_delay(
    attempt: u32,
    base: Duration,
    max: Duration,
    retry_after: Option<Duration>,
) -> Duration {
    let exp = base.saturating_mul(2u32.saturating_pow(attempt.min(16)));
    let ceiling = exp.min(max);
    let jittered = Duration::from_secs_f64(ceiling.as_secs_f64() * fastrand::f64());
    match retry_after {
        Some(ra) => jittered.max(ra.min(max)),
        None => jittered,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(p: &str, w: u32) -> Target {
        Target {
            provider: p.into(),
            model: "m".into(),
            weight: w,
        }
    }

    #[test]
    fn ordered_keeps_config_order() {
        let targets = [t("a", 1), t("b", 1), t("c", 1)];
        assert_eq!(
            order_targets(Strategy::Ordered, &targets, &LatencyTracker::default()),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn latency_explores_unmeasured_then_prefers_fastest() {
        let targets = [t("slow", 1), t("fast", 1), t("new", 1)];
        let lt = LatencyTracker::default();
        lt.record(&targets[0], Duration::from_millis(900));
        lt.record(&targets[1], Duration::from_millis(50));
        assert_eq!(
            order_targets(Strategy::Latency, &targets, &lt),
            vec![2, 1, 0]
        );
    }

    #[test]
    fn weighted_respects_weights_statistically() {
        let targets = [t("heavy", 9), t("light", 1), t("off", 0)];
        let lt = LatencyTracker::default();
        let mut heavy_first = 0;
        for _ in 0..2_000 {
            let order = order_targets(Strategy::Weighted, &targets, &lt);
            assert_eq!(order.len(), 3);
            assert_eq!(*order.last().unwrap(), 2, "zero weight always last");
            if order[0] == 0 {
                heavy_first += 1;
            }
        }
        assert!((1_600..=1_990).contains(&heavy_first), "got {heavy_first}");
    }

    #[test]
    fn backoff_is_bounded_and_honours_retry_after() {
        let base = Duration::from_millis(100);
        let max = Duration::from_secs(2);
        for attempt in 0..10 {
            let d = backoff_delay(attempt, base, max, None);
            assert!(d <= max.min(base * 2u32.pow(attempt)));
        }
        let d = backoff_delay(0, base, max, Some(Duration::from_secs(1)));
        assert!(d >= Duration::from_secs(1));
        let d = backoff_delay(0, base, max, Some(Duration::from_secs(60)));
        assert!(d <= max, "retry-after is capped by max backoff");
    }

    #[test]
    fn ewma_moves_toward_new_samples() {
        let lt = LatencyTracker::default();
        let target = t("a", 1);
        lt.record(&target, Duration::from_millis(100));
        lt.record(&target, Duration::from_millis(1_100));
        let v = lt.get(&target).unwrap();
        assert!(
            (v - 400.0).abs() < 1e-6,
            "0.3*1100 + 0.7*100 = 400, got {v}"
        );
    }
}
