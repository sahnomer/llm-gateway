//! Token pricing and cost computation.

use std::collections::BTreeMap;

use crate::canonical::Usage;
use crate::config::Price;

/// Prices per million tokens keyed by provider model id.
#[derive(Debug, Clone, Default)]
pub struct PricingTable {
    prices: BTreeMap<String, Price>,
}

impl PricingTable {
    pub fn new(prices: BTreeMap<String, Price>) -> Self {
        Self { prices }
    }

    /// Cost in USD, or `None` if the model has no configured price.
    pub fn cost(&self, model: &str, usage: Usage) -> Option<f64> {
        self.prices.get(model).map(|p| {
            (usage.input_tokens as f64 * p.input_per_mtok
                + usage.output_tokens as f64 * p.output_per_mtok)
                / 1_000_000.0
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_cost_per_mtok() {
        let table = PricingTable::new(BTreeMap::from([(
            "claude-sonnet-5-5".to_owned(),
            Price {
                input_per_mtok: 2.0,
                output_per_mtok: 10.0,
            },
        )]));
        let cost = table
            .cost("claude-sonnet-5-5", Usage::new(1_000_000, 500_000))
            .unwrap();
        assert!((cost - 7.0).abs() < 1e-9);
        assert_eq!(table.cost("unknown", Usage::new(1, 1)), None);
    }
}
