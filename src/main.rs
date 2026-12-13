use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context;
use clap::{Parser, Subcommand};
use llm_gateway::telemetry::access_log::{AccessLogSink, NullSink, StdoutSink};
use llm_gateway::{AppState, Config, reload, state, telemetry};

#[derive(Debug, Parser)]
#[command(name = "llm-gateway", version, about = "OpenAI-compatible LLM gateway")]
struct Cli {
    /// Path to the TOML config file.
    #[arg(
        short,
        long,
        env = "LLM_GATEWAY_CONFIG",
        default_value = "config/example.toml",
        global = true
    )]
    config: PathBuf,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run the gateway (default).
    Serve {
        /// Disable watching the config file for changes.
        #[arg(long)]
        no_watch: bool,
    },
    /// Validate the config file and exit.
    Check,
    /// Print the SHA-256 of a virtual key, for `key_sha256` in the config.
    HashKey { key: String },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command.unwrap_or(Command::Serve { no_watch: false }) {
        Command::HashKey { key } => {
            println!("{}", state::hash_key(&key));
            Ok(())
        }
        Command::Check => {
            let cfg = Config::load(&cli.config)?;
            println!(
                "config OK: {} providers, {} models, {} keys",
                cfg.providers.len(),
                cfg.models.len(),
                cfg.keys.len()
            );
            Ok(())
        }
        Command::Serve { no_watch } => serve(cli.config, !no_watch).await,
    }
}

async fn serve(path: PathBuf, watch: bool) -> anyhow::Result<()> {
    let cfg = Config::load(&path)?;
    let _telemetry = telemetry::init(&cfg.telemetry)?;
    let listen = cfg.server.listen;
    let sink: Arc<dyn AccessLogSink> = if cfg.telemetry.access_log {
        Arc::new(StdoutSink)
    } else {
        Arc::new(NullSink)
    };
    if cfg.server.resolve_admin_token().is_none() {
        tracing::warn!("no admin token configured; /admin endpoints are disabled");
    }

    let state = AppState::builder(cfg)
        .access_log(sink)
        .config_path(path.clone())
        .build()
        .await?;
    let _watcher = if watch {
        Some(reload::spawn_watcher(state.clone(), path.clone())?)
    } else {
        None
    };

    let listener = tokio::net::TcpListener::bind(listen)
        .await
        .with_context(|| format!("binding {listen}"))?;
    tracing::info!(%listen, config = %path.display(), "llm-gateway listening");
    llm_gateway::serve(listener, state, shutdown_signal()).await?;
    tracing::info!("shut down cleanly");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        if let Ok(mut s) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            s.recv().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {},
        () = term => {},
    }
}
