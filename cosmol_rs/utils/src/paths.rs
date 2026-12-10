//! Paths supplied by applications, independent of a particular repository layout.
use anyhow::{Result, ensure};
use std::path::{Path, PathBuf};

pub fn expand(path: &str) -> PathBuf {
    if let Some(suffix) = path.strip_prefix("~/") {
        PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(suffix)
    } else {
        PathBuf::from(path)
    }
}

/// An absolute/existing path wins; otherwise resolve relative to root.
pub fn existing(root: &Path, path: &str) -> Result<PathBuf> {
    let path = expand(path);
    let path = if path.is_absolute() || path.exists() {
        path
    } else {
        root.join(path)
    };
    ensure!(path.exists(), "missing {}", path.display());
    Ok(path)
}
