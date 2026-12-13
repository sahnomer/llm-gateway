//! Gateway overhead benchmark.
//!
//! Measures the latency the gateway *adds* on top of a provider, by sending the
//! same request (a) directly to an in-process mock OpenAI-compatible provider
//! and (b) through the gateway in front of it, over keep-alive HTTP/1.1 on
//! loopback. The mock answers instantly, so the difference is gateway cost:
//! auth, parsing, controls, routing, translation, accounting, metrics, logging.
//!
//! Run: `cargo bench --bench overhead` (optionally `-- <requests> <concurrency>`).

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::http::header;
use axum::routing::post;
use llm_gateway::{AppState, Config};
use serde_json::json;

const BODY: &str = r#"{"id":"chatcmpl-bench","object":"chat.completion","created":1765360000,"model":"bench-model","choices":[{"index":0,"message":{"role":"assistant","content":"Hello! How can I help you today?"},"finish_reason":"stop"}],"usage":{"prompt_tokens":24,"completion_tokens":9,"total_tokens":33}}"#;

async fn start_mock() -> String {
    let app = Router::new().route(
        "/v1/chat/completions",
        post(|| async { ([(header::CONTENT_TYPE, "application/json")], BODY) }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

fn config(mock: &str, full: bool) -> String {
    let controls = if full {
        r#"
        rate_limit = { requests_per_minute = 100000000, tokens_per_minute = 2000000000 }
        budget = { monthly_usd = 1000000000.0 }

        [redaction]
        enabled = true
        "#
    } else {
        ""
    };
    format!(
        r#"
        [providers.mock]
        kind = "openai"
        base_url = "{mock}/v1"
        max_retries = 0

        [[models]]
        alias = "bench"
        targets = [{{ provider = "mock", model = "bench-model" }}]

        [pricing]
        "bench-model" = {{ input_per_mtok = 1.0, output_per_mtok = 2.0 }}

        [[keys]]
        name = "bench"
        key = "sk-bench"
        {controls}
        "#
    )
}

async fn start_gateway(mock: &str, full: bool) -> String {
    let cfg = Config::from_toml_str(&config(mock, full)).unwrap();
    let state = AppState::builder(cfg).build().await.unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        llm_gateway::serve(listener, state, std::future::pending())
            .await
            .unwrap()
    });
    format!("http://{addr}")
}

fn request_body(model: &str) -> serde_json::Value {
    json!({
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "You are a concise assistant for an internal developer platform."},
            {"role": "user", "content": "Summarize the on-call handover notes for the payments service in two sentences."}
        ]
    })
}

async fn sequential(client: &reqwest::Client, url: &str, model: &str, n: usize) -> Vec<Duration> {
    let body = serde_json::to_vec(&request_body(model)).unwrap();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let start = Instant::now();
        let resp = client
            .post(format!("{url}/v1/chat/completions"))
            .bearer_auth("sk-bench")
            .header(header::CONTENT_TYPE, "application/json")
            .body(body.clone())
            .send()
            .await
            .unwrap();
        assert!(resp.status().is_success(), "status {}", resp.status());
        let _ = resp.bytes().await.unwrap();
        out.push(start.elapsed());
    }
    out
}

async fn throughput(url: &str, model: &str, total: usize, concurrency: usize) -> f64 {
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(concurrency)
        .build()
        .unwrap();
    let per_worker = total / concurrency;
    let start = Instant::now();
    let tasks: Vec<_> = (0..concurrency)
        .map(|_| {
            let client = client.clone();
            let url = url.to_owned();
            let model = model.to_owned();
            tokio::spawn(async move { sequential(&client, &url, &model, per_worker).await })
        })
        .collect();
    for t in tasks {
        t.await.unwrap();
    }
    (per_worker * concurrency) as f64 / start.elapsed().as_secs_f64()
}

fn percentile(sorted: &[Duration], p: f64) -> Duration {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx]
}

fn us(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

#[tokio::main(flavor = "multi_thread")]
async fn main() {
    let args: Vec<String> = std::env::args().filter(|a| !a.starts_with("--")).collect();
    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(5_000);
    let concurrency: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);

    let mock = start_mock().await;
    let minimal = start_gateway(&mock, false).await;
    let full = start_gateway(&mock, true).await;
    let client = Arc::new(reqwest::Client::new());

    // Warm up connections, allocators and caches.
    for (url, model) in [
        (&mock, "bench-model"),
        (&minimal, "bench"),
        (&full, "bench"),
    ] {
        sequential(&client, url, model, 500).await;
    }

    println!(
        "llm-gateway overhead benchmark: {n} requests per target (interleaved), keep-alive, loopback"
    );
    // Interleave targets request-by-request so drift (thermal, scheduler) hits all equally.
    let targets = [
        ("direct -> mock provider", mock.as_str(), "bench-model"),
        ("gateway (routing only) -> mock", minimal.as_str(), "bench"),
        ("gateway (all controls) -> mock", full.as_str(), "bench"),
    ];
    let mut samples: Vec<Vec<Duration>> = vec![Vec::with_capacity(n); targets.len()];
    for _ in 0..n {
        for (i, (_, url, model)) in targets.iter().enumerate() {
            samples[i].extend(sequential(&client, url, model, 1).await);
        }
    }
    println!(
        "{:<34} {:>10} {:>10} {:>10} {:>10}",
        "target", "p50 (us)", "p90 (us)", "p99 (us)", "mean (us)"
    );
    let mut direct = (0.0, 0.0, 0.0, 0.0);
    for ((label, _, _), lat) in targets.iter().zip(samples.iter_mut()) {
        lat.sort();
        let mean = us(lat.iter().sum::<Duration>() / lat.len() as u32);
        let (p50, p90, p99) = (
            us(percentile(lat, 0.50)),
            us(percentile(lat, 0.90)),
            us(percentile(lat, 0.99)),
        );
        println!("{label:<34} {p50:>10.1} {p90:>10.1} {p99:>10.1} {mean:>10.1}");
        if label.starts_with("direct") {
            direct = (p50, p90, p99, mean);
        } else {
            println!(
                "{:<34} {:>10.1} {:>10.1} {:>10.1} {:>10.1}",
                "  added by gateway",
                p50 - direct.0,
                p90 - direct.1,
                p99 - direct.2,
                mean - direct.3
            );
        }
    }

    let total = n * 4;
    println!("\nthroughput: {total} requests, {concurrency} concurrent clients");
    for (label, url, model) in [
        ("direct -> mock provider", &mock, "bench-model"),
        ("gateway (all controls) -> mock", &full, "bench"),
    ] {
        let rps = throughput(url, model, total, concurrency).await;
        println!("{label:<34} {rps:>10.0} req/s");
    }
}
