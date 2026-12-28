//! Keeps what Shuai remembers on this computer: its generals.io accounts and its settings.
//!
//! Both are in `shuai.db`, in the [data directory](directory). This crate is the only one that
//! knows the database engine, so other crates build without it.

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
    directories::ProjectDirs::from("", "", "shuai")
        .map(|directories| directories.data_local_dir().to_owned())
        .ok_or_else(|| miette!("this user has no home directory"))
}
