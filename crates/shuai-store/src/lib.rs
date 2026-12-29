//! Stores accounts, training artifacts and evaluation records.

pub mod layout;
pub mod metrics;
pub mod models;
pub mod research;

mod contents;
mod snapshot;
mod store;

use std::path::PathBuf;

use miette::{Result, miette};

pub use contents::{Account, Contents, Setting};
pub use store::Store;

/// Returns the folder that holds the database, weights, runs and replays. Every checkout of
/// the repository shares it.
///
/// # Errors
/// Returns an error if this user has no home directory.
pub fn directory() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("SHUAI_DATA") {
        return std::path::absolute(path).map_err(|e| miette!("{e}"));
    }
    directories::ProjectDirs::from("", "", "shuai")
        .map(|directories| directories.data_local_dir().to_owned())
        .ok_or_else(|| miette!("this user has no home directory"))
}

/// Shared storage types for clients and trainers.
pub mod prelude {
    pub use crate::{
        Account, Contents, Setting, Store, directory, layout, metrics, models, research,
    };
}
