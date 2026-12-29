//! Paths shared by the command line and the trainer.

use miette::{Result, miette};
use std::path::{Path, PathBuf};

/// Separates disposable work from the persistent data folder.
///
/// # Errors
/// Returns an error if the OS has no local project directories.
pub fn locations() -> Result<(PathBuf, PathBuf, PathBuf)> {
    let dirs = directories::ProjectDirs::from("", "", "shuai")
        .ok_or_else(|| miette!("no local directories"))?;
    Ok((
        crate::directory()?,
        dirs.cache_dir().to_owned(),
        std::env::temp_dir(),
    ))
}

/// All files belonging to one managed training run.
pub struct Training {
    pub root: PathBuf,
    pub state: PathBuf,
    pub output: PathBuf,
    pub snapshots: PathBuf,
}

impl Training {
    /// Resolves the same files on first launch and on restart.
    ///
    /// # Errors
    /// Rejects invalid run IDs.
    pub fn new(data: &Path, id: &str) -> Result<Self> {
        if id.len() != 16 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(miette!("invalid training run ID"));
        }
        let root = data.join("training").join(id);
        Ok(Self {
            state: root.join("state.safetensors"),
            output: root.join("model.safetensors"),
            snapshots: root.join("snaps"),
            root,
        })
    }
}

/// Returns the parent directory of evaluation runs.
///
/// # Errors
/// Returns an error if the data directory cannot be located.
pub fn runs() -> Result<PathBuf> {
    Ok(crate::directory()?.join("runs"))
}

/// Returns the folder shared with the replay viewer.
///
/// # Errors
/// Returns an error if the data directory cannot be located.
pub fn replays() -> Result<PathBuf> {
    Ok(crate::directory()?.join("replays"))
}
