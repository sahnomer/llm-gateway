//! Config hot reload: watch the config file and swap the runtime on change.
//!
//! The *parent directory* is watched rather than the file itself, because
//! editors and Kubernetes ConfigMap volumes replace files atomically (rename /
//! `..data` symlink swap), which would orphan a watch on the old inode.
//! Events are debounced and content-hashed so a burst of events causes one
//! reload, and a touch without a content change causes none. An invalid
//! config is logged and ignored; the previous runtime keeps serving.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context;
use notify::{RecommendedWatcher, RecursiveMode, Watcher};
use sha2::{Digest, Sha256};

use crate::config::Config;
use crate::state::AppState;

const DEBOUNCE: Duration = Duration::from_millis(250);

fn content_hash(path: &Path) -> Option<[u8; 32]> {
    std::fs::read(path).ok().map(|b| Sha256::digest(&b).into())
}

/// Reload from `path`. Returns `Ok(false)` if the file did not parse/validate.
pub async fn reload_from_path(state: &AppState, path: &Path) -> bool {
    let result = match Config::load(path) {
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
        Ok(()) => {
            tracing::info!(path = %path.display(), "configuration reloaded");
            true
        }
        Err(e) => {
            tracing::error!(path = %path.display(), error = %format!("{e:#}"), "config reload rejected; keeping previous configuration");
            false
        }
    }
}

/// Keep the returned watcher alive for as long as reloads should happen.
pub struct ConfigWatcher {
    _watcher: RecommendedWatcher,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for ConfigWatcher {
    fn drop(&mut self) {
        self.task.abort();
    }
}

pub fn spawn_watcher(state: AppState, path: PathBuf) -> anyhow::Result<ConfigWatcher> {
    let path = path.canonicalize().unwrap_or(path);
    let dir = path
        .parent()
        .map(Path::to_path_buf)
        .context("config path has no parent directory")?;
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    let mut watcher = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
        if let Ok(ev) = res
            && !ev.kind.is_access()
        {
            let _ = tx.send(());
        }
    })
    .context("creating file watcher")?;
    watcher
        .watch(&dir, RecursiveMode::NonRecursive)
        .with_context(|| format!("watching {}", dir.display()))?;

    let task = tokio::spawn(async move {
        let mut last = content_hash(&path);
        while rx.recv().await.is_some() {
            // Debounce: wait for the burst to settle, then drain.
            tokio::time::sleep(DEBOUNCE).await;
            while rx.try_recv().is_ok() {}
            let current = content_hash(&path);
            if current.is_none() || current == last {
                continue;
            }
            last = current;
            reload_from_path(&state, &path).await;
        }
    });
    Ok(ConfigWatcher {
        _watcher: watcher,
        task,
    })
}
