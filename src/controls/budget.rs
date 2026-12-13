//! Spend ledger and monthly budgets per virtual key.
//!
//! [`UsageStore`] is deliberately synchronous: it sits on the hot path of every
//! request (including stream teardown in `Drop`), so implementations must be
//! non-blocking. A shared backend (Redis/Postgres) would keep a local view and
//! flush/sync asynchronously — see the README roadmap.
//!
//! Budget checks are "check, then record": concurrent in-flight requests can
//! overshoot a hard limit by at most their own cost.

use std::collections::{BTreeMap, HashMap};

use chrono::{DateTime, Datelike, TimeZone, Utc};
use parking_lot::Mutex;
use serde::Serialize;

use crate::canonical::Usage;
use crate::config::{BudgetConfig, BudgetEnforcement};

/// Budget period identifier, e.g. `2026-12` (calendar month, UTC).
pub fn period_of(at: DateTime<Utc>) -> String {
    at.format("%Y-%m").to_string()
}

/// Start of the next budget period.
pub fn next_period_start(at: DateTime<Utc>) -> DateTime<Utc> {
    let (y, m) = if at.month() == 12 {
        (at.year() + 1, 1)
    } else {
        (at.year(), at.month() + 1)
    };
    Utc.with_ymd_and_hms(y, m, 1, 0, 0, 0)
        .single()
        .expect("first day of month at midnight is unambiguous in UTC")
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ModelUsage {
    pub requests: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct KeyUsage {
    pub requests: u64,
    pub cache_hits: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
    pub by_model: BTreeMap<String, ModelUsage>,
}

pub trait UsageStore: Send + Sync {
    /// Record one completed request. `model` is the provider model id.
    fn record(
        &self,
        key: &str,
        model: &str,
        usage: Usage,
        cost_usd: f64,
        cache_hit: bool,
        at: DateTime<Utc>,
    );
    /// Total spend for `key` in `period`.
    fn spent(&self, key: &str, period: &str) -> f64;
    /// Per-key usage for `period`.
    fn report(&self, period: &str) -> BTreeMap<String, KeyUsage>;
}

#[derive(Debug, Default)]
pub struct InMemoryUsageStore {
    ledger: Mutex<HashMap<String, BTreeMap<String, KeyUsage>>>,
}

impl InMemoryUsageStore {
    pub fn new() -> Self {
        Self::default()
    }
}

impl UsageStore for InMemoryUsageStore {
    fn record(
        &self,
        key: &str,
        model: &str,
        usage: Usage,
        cost_usd: f64,
        cache_hit: bool,
        at: DateTime<Utc>,
    ) {
        let mut ledger = self.ledger.lock();
        let entry = ledger
            .entry(period_of(at))
            .or_default()
            .entry(key.to_owned())
            .or_default();
        entry.requests += 1;
        entry.cache_hits += u64::from(cache_hit);
        entry.input_tokens += usage.input_tokens;
        entry.output_tokens += usage.output_tokens;
        entry.cost_usd += cost_usd;
        let m = entry.by_model.entry(model.to_owned()).or_default();
        m.requests += 1;
        m.input_tokens += usage.input_tokens;
        m.output_tokens += usage.output_tokens;
        m.cost_usd += cost_usd;
    }

    fn spent(&self, key: &str, period: &str) -> f64 {
        self.ledger
            .lock()
            .get(period)
            .and_then(|keys| keys.get(key))
            .map_or(0.0, |u| u.cost_usd)
    }

    fn report(&self, period: &str) -> BTreeMap<String, KeyUsage> {
        self.ledger.lock().get(period).cloned().unwrap_or_default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BudgetStatus {
    WithinBudget,
    /// Past `soft_limit_pct` but still allowed.
    SoftLimitReached,
    /// Fully spent. Rejected under hard enforcement, flagged under soft.
    Exhausted {
        enforce: bool,
    },
}

pub fn evaluate(cfg: &BudgetConfig, spent_usd: f64) -> BudgetStatus {
    if spent_usd >= cfg.monthly_usd {
        BudgetStatus::Exhausted {
            enforce: cfg.enforcement == BudgetEnforcement::Hard,
        }
    } else if spent_usd >= cfg.monthly_usd * cfg.soft_limit_pct / 100.0 {
        BudgetStatus::SoftLimitReached
    } else {
        BudgetStatus::WithinBudget
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(y: i32, m: u32, d: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(y, m, d, 12, 0, 0).unwrap()
    }

    #[test]
    fn periods_roll_over_months_and_years() {
        assert_eq!(period_of(at(2026, 12, 10)), "2026-12");
        assert_eq!(
            next_period_start(at(2026, 12, 10)).to_rfc3339(),
            "2027-01-01T00:00:00+00:00"
        );
        assert_eq!(
            next_period_start(at(2026, 3, 31)).to_rfc3339(),
            "2026-04-01T00:00:00+00:00"
        );
    }

    #[test]
    fn ledger_is_per_period_and_per_model() {
        let s = InMemoryUsageStore::new();
        s.record("a", "m1", Usage::new(10, 5), 0.5, false, at(2026, 12, 1));
        s.record("a", "m2", Usage::new(1, 1), 0.25, false, at(2026, 12, 2));
        s.record("a", "m1", Usage::default(), 0.0, true, at(2026, 12, 3));
        s.record("a", "m1", Usage::new(1, 1), 9.0, false, at(2027, 1, 1));
        assert_eq!(s.spent("a", "2026-12"), 0.75);
        assert_eq!(s.spent("a", "2027-01"), 9.0);
        assert_eq!(s.spent("b", "2026-12"), 0.0);
        let r = s.report("2026-12");
        assert_eq!(r["a"].requests, 3);
        assert_eq!(r["a"].cache_hits, 1);
        assert_eq!(r["a"].by_model["m1"].requests, 2);
    }

    #[test]
    fn budget_evaluation() {
        let hard = BudgetConfig {
            monthly_usd: 100.0,
            soft_limit_pct: 80.0,
            enforcement: BudgetEnforcement::Hard,
        };
        assert_eq!(evaluate(&hard, 10.0), BudgetStatus::WithinBudget);
        assert_eq!(evaluate(&hard, 80.0), BudgetStatus::SoftLimitReached);
        assert_eq!(
            evaluate(&hard, 100.0),
            BudgetStatus::Exhausted { enforce: true }
        );
        let soft = BudgetConfig {
            enforcement: BudgetEnforcement::Soft,
            ..hard
        };
        assert_eq!(
            evaluate(&soft, 150.0),
            BudgetStatus::Exhausted { enforce: false }
        );
    }
}
