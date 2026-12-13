//! Traces follow the OpenTelemetry GenAI semantic conventions.

mod common;

use std::collections::HashMap;
use std::sync::Arc;

use common::*;
use llm_gateway::canonical::{ChatRequest, Message};
use llm_gateway::gateway::{self, CallContext, ChatOutcome};
use llm_gateway::{AppState, Config};
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_sdk::trace::{InMemorySpanExporter, SdkTracerProvider, SpanData};
use tracing_subscriber::layer::SubscriberExt;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn attrs(span: &SpanData) -> HashMap<String, String> {
    span.attributes
        .iter()
        .map(|kv| (kv.key.as_str().to_owned(), kv.value.as_str().into_owned()))
        .collect()
}

#[tokio::test]
async fn spans_carry_genai_semantic_convention_attributes() {
    let bedrock = MockServer::start().await;
    let anthropic = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(bedrock_error(
            429,
            "ThrottlingException",
            "Too many requests",
        ))
        .mount(&bedrock)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_message(
            "claude-sonnet-5-5",
            "hi",
            42,
            7,
        )))
        .mount(&anthropic)
        .await;

    let exporter = InMemorySpanExporter::default();
    let provider = SdkTracerProvider::builder()
        .with_simple_exporter(exporter.clone())
        .build();
    let subscriber = tracing_subscriber::registry()
        .with(tracing_opentelemetry::layer().with_tracer(provider.tracer("test")));
    let _guard = tracing::subscriber::set_default(subscriber);

    let cfg = Config::from_toml_str(&format!(
        r#"
        [providers.bedrock-us]
        kind = "bedrock"
        endpoint_url = "{}"
        max_retries = 0
        [providers.anthropic]
        kind = "anthropic"
        base_url = "{}"
        [[models]]
        alias = "smart"
        targets = [
          {{ provider = "bedrock-us", model = "global.anthropic.claude-sonnet-5-5" }},
          {{ provider = "anthropic", model = "claude-sonnet-5-5" }},
        ]
        [[keys]]
        name = "team-a"
        key = "k"
        "#,
        bedrock.uri(),
        anthropic.uri()
    ))
    .unwrap();
    let state = AppState::builder(cfg)
        .provider_factory(Arc::new(TestProviderFactory::default()))
        .build()
        .await
        .unwrap();
    let key = state.runtime().authenticate("k").unwrap();
    let mut req = ChatRequest::new("smart", vec![Message::user("hello")]);
    req.max_tokens = Some(128);
    let outcome = gateway::chat(
        &state,
        CallContext {
            request_id: "r1".into(),
            key,
        },
        req,
    )
    .await
    .unwrap();
    assert!(matches!(outcome, ChatOutcome::Complete { .. }));
    provider.force_flush().unwrap();

    let spans = exporter.get_finished_spans().unwrap();
    let by_name = |name: &str| spans.iter().filter(|s| s.name == name).collect::<Vec<_>>();

    // One client span per upstream attempt, named "{operation} {model}".
    let bedrock_span = by_name("chat global.anthropic.claude-sonnet-5-5");
    let anthropic_span = by_name("chat claude-sonnet-5-5");
    assert_eq!(bedrock_span.len(), 1);
    assert_eq!(anthropic_span.len(), 1);

    let failed = attrs(bedrock_span[0]);
    assert_eq!(failed["gen_ai.operation.name"], "chat");
    assert_eq!(failed["gen_ai.system"], "aws.bedrock");
    assert_eq!(failed["gen_ai.provider.name"], "aws.bedrock");
    assert_eq!(
        failed["gen_ai.request.model"],
        "global.anthropic.claude-sonnet-5-5"
    );
    assert_eq!(failed["error.type"], "rate_limited");

    let ok = attrs(anthropic_span[0]);
    assert_eq!(ok["gen_ai.system"], "anthropic");
    assert_eq!(ok["gen_ai.response.model"], "claude-sonnet-5-5");
    assert_eq!(ok["gen_ai.response.id"], "msg_01XFDUDYJgAACzvnptvVoYEL");
    assert_eq!(ok["gen_ai.usage.input_tokens"], "42");
    assert_eq!(ok["gen_ai.usage.output_tokens"], "7");
    assert_eq!(ok["gen_ai.response.finish_reasons"], "stop");

    // The request span ties attempts together and carries the alias + totals.
    let root = by_name("chat smart");
    assert_eq!(root.len(), 1);
    let root_attrs = attrs(root[0]);
    assert_eq!(root_attrs["gen_ai.request.model"], "smart");
    assert_eq!(root_attrs["gen_ai.request.max_tokens"], "128");
    assert_eq!(root_attrs["gen_ai.system"], "anthropic");
    assert_eq!(root_attrs["gen_ai.usage.input_tokens"], "42");
    assert_eq!(
        anthropic_span[0].parent_span_id,
        root[0].span_context.span_id()
    );
    assert_eq!(
        bedrock_span[0].parent_span_id,
        root[0].span_context.span_id()
    );
}
