//! Admin endpoints: usage/spend report, provider health, config reload.

use std::collections::HashMap;

use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::bearer_token;
use crate::config::Config;
use crate::controls::budget::{ModelUsage, period_of};
use crate::error::GatewayError;
use crate::state::AppState;

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn authorize(state: &AppState, headers: &HeaderMap) -> Result<(), GatewayError> {
    let runtime = state.runtime();
    match (runtime.admin_token.as_deref(), bearer_token(headers)) {
        (Some(expected), Some(given))
            if constant_time_eq(expected.as_bytes(), given.as_bytes()) =>
        {
            Ok(())
        }
        _ => Err(GatewayError::AdminForbidden),
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct UsageQuery {
    /// `YYYY-MM`; defaults to the current month.
    period: Option<String>,
}

#[derive(Debug, Serialize)]
struct KeyReport {
    key: String,
    team: Option<String>,
    requests: u64,
    cache_hits: u64,
    input_tokens: u64,
    output_tokens: u64,
    cost_usd: f64,
    budget_usd: Option<f64>,
    budget_remaining_usd: Option<f64>,
    budget_used_pct: Option<f64>,
    budget_enforcement: Option<crate::config::BudgetEnforcement>,
    by_model: std::collections::BTreeMap<String, ModelUsage>,
}

#[derive(Debug, Serialize)]
struct UsageReport {
    period: String,
    total_cost_usd: f64,
    keys: Vec<KeyReport>,
}

pub(super) async fn usage(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<UsageQuery>,
) -> Response {
    if let Err(e) = authorize(&state, &headers) {
        return e.into_response();
    }
    let period = q.period.unwrap_or_else(|| period_of(chrono::Utc::now()));
    let runtime = state.runtime();
    let mut ledger = state.shared().usage.report(&period);

    let mut keys: Vec<KeyReport> = runtime
        .virtual_keys()
        .map(|k| {
            let u = ledger.remove(&k.name).unwrap_or_default();
            let budget = k.budget.map(|b| b.monthly_usd);
            KeyReport {
                key: k.name.clone(),
                team: k.team.clone(),
                requests: u.requests,
                cache_hits: u.cache_hits,
                input_tokens: u.input_tokens,
                output_tokens: u.output_tokens,
                cost_usd: u.cost_usd,
                budget_usd: budget,
                budget_remaining_usd: budget.map(|b| (b - u.cost_usd).max(0.0)),
                budget_used_pct: budget.filter(|b| *b > 0.0).map(|b| u.cost_usd / b * 100.0),
                budget_enforcement: k.budget.map(|b| b.enforcement),
                by_model: u.by_model,
            }
        })
        .collect();
    // Keys removed from config since but with spend this period.
    keys.extend(ledger.into_iter().map(|(name, u)| KeyReport {
        key: name,
        team: None,
        requests: u.requests,
        cache_hits: u.cache_hits,
        input_tokens: u.input_tokens,
        output_tokens: u.output_tokens,
        cost_usd: u.cost_usd,
        budget_usd: None,
        budget_remaining_usd: None,
        budget_used_pct: None,
        budget_enforcement: None,
        by_model: u.by_model,
    }));
    keys.sort_by(|a, b| {
        b.cost_usd
            .total_cmp(&a.cost_usd)
            .then_with(|| a.key.cmp(&b.key))
    });
    let total_cost_usd = keys.iter().map(|k| k.cost_usd).sum();
    axum::Json(UsageReport {
        period,
        total_cost_usd,
        keys,
    })
    .into_response()
}

pub(super) async fn providers(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(e) = authorize(&state, &headers) {
        return e.into_response();
    }
    let runtime = state.runtime();
    let breakers: HashMap<String, _> = state.shared().breakers.snapshot().into_iter().collect();
    let mut providers: Vec<_> = runtime
        .providers
        .iter()
        .map(|(name, entry)| {
            json!({
                "name": name,
                "system": entry.provider.system(),
                "breaker": breakers.get(name).map_or("closed", |s| s.as_str()),
                "timeout_ms": entry.settings.timeout.as_millis() as u64,
                "first_token_timeout_ms": entry.settings.first_token_timeout.as_millis() as u64,
                "max_retries": entry.settings.max_retries,
            })
        })
        .collect();
    providers.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    let routes: Vec<_> = runtime
        .config
        .models
        .iter()
        .map(|r| {
            json!({
                "alias": r.alias,
                "strategy": r.strategy,
                "targets": r.targets.iter().map(|t| json!({"provider": t.provider, "model": t.model, "weight": t.weight})).collect::<Vec<_>>(),
            })
        })
        .collect();
    axum::Json(json!({
        "loaded_at": runtime.loaded_at.to_rfc3339(),
        "providers": providers,
        "models": routes,
    }))
    .into_response()
}

pub(super) async fn reload(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(e) = authorize(&state, &headers) {
        return e.into_response();
    }
    let Some(path) = state.config_path().cloned() else {
        return (
            StatusCode::CONFLICT,
            axum::Json(
                json!({"status": "error", "error": "gateway was not started from a config file"}),
            ),
        )
            .into_response();
    };
    let result = match Config::load(&path) {
        Ok(cfg) => state.reload(cfg).await,
        Err(e) => {
            state
                .metrics()
                .config_reloads
                .with_label_values(&["error"])
                .inc();
            Err(e)
        }
    };
    match result {
        Ok(()) => axum::Json(json!({"status": "reloaded"})).into_response(),
        Err(e) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            axum::Json(json!({"status": "error", "error": format!("{e:#}")})),
        )
            .into_response(),
    }
}
