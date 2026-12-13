//! HTTP layer (axum). Thin: authentication, (de)serialization and headers.
//! All policy lives in [`crate::gateway`].

mod admin;
mod chat;

use axum::Router;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};

use crate::error::GatewayError;
use crate::state::AppState;
use crate::wire::openai::{ModelList, ModelObject};

pub const REQUEST_ID_HEADER: &str = "x-request-id";

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route("/v1/models", get(list_models))
        .route("/admin/usage", get(admin::usage))
        .route("/admin/providers", get(admin::providers))
        .route("/admin/reload", post(admin::reload))
        .route("/metrics", get(metrics))
        .route("/healthz", get(|| async { "ok" }))
        .route("/readyz", get(|| async { "ready" }))
        .layer(DefaultBodyLimit::max(10 * 1024 * 1024))
        .with_state(state)
}

/// Extract a bearer token (`Authorization: Bearer ...`) or `x-api-key`.
pub(crate) fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            v.strip_prefix("Bearer ")
                .or_else(|| v.strip_prefix("bearer "))
        })
        .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()))
        .map(str::trim)
        .filter(|t| !t.is_empty())
}

async fn list_models(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let runtime = state.runtime();
    let Some(key) = bearer_token(&headers).and_then(|t| runtime.authenticate(t)) else {
        return GatewayError::Unauthorized.into_response();
    };
    let created = runtime.loaded_at.timestamp();
    let mut data: Vec<ModelObject> = runtime
        .config
        .models
        .iter()
        .filter(|r| key.allows(&r.alias))
        .map(|r| ModelObject {
            id: r.alias.clone(),
            object: "model".into(),
            created,
            owned_by: "llm-gateway".into(),
        })
        .collect();
    data.sort_by(|a, b| a.id.cmp(&b.id));
    axum::Json(ModelList {
        object: "list".into(),
        data,
    })
    .into_response()
}

async fn metrics(State(state): State<AppState>) -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        state.metrics().render(),
    )
        .into_response()
}
