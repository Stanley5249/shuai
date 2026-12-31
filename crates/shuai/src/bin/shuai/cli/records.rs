//! The commands of the archived models and the research records.

use std::io;
use std::path::PathBuf;

use clap::Subcommand;
use miette::Result;

use crate::storage;

#[derive(Debug, Subcommand)]
pub enum Model {
    /// List model names and digests.
    List,
    /// Show provenance and historical paths.
    Show { model: String },
    /// Resolve a pinned name or a digest to a verified file.
    Path { model: String },
    /// Register an inference file and print the frozen path.
    Import {
        file: PathBuf,
        /// Read where the model comes from as JSON from standard input.
        #[arg(long)]
        origin: bool,
    },
    /// Give an archived model a permanent name.
    Pin { name: String, model: String },
}

impl Model {
    pub fn run(self) -> Result<()> {
        let root = shuai_store::directory()?;
        match self {
            Self::List => storage::list_models(&root),
            Self::Show { model } => storage::show_model(&root, &model),
            Self::Path { model } => {
                let path = shuai_store::models::resolve(&root, &model)?;
                println!("{}", path.display());
                Ok(())
            }
            Self::Import { file, origin } => {
                let path = if origin {
                    storage::publish(&root, &file, io::stdin().lock())?
                } else {
                    shuai_store::models::freeze(&root, &file)?
                };
                println!("{}", path.display());
                Ok(())
            }
            Self::Pin { name, model } => shuai_store::models::pin(&root, &name, &model),
        }
    }
}

#[derive(Debug, Subcommand)]
pub enum Storage {
    /// Show persistent, cache and temporary directories.
    Paths,
    /// Export research records as newline-delimited JSON.
    Export,
    /// Import exported research records in one transaction.
    Import,
    /// Check every object against its digest.
    Verify,
    /// Show the number and total size of archived models.
    Usage,
    /// Show the schedule of a run.
    Run { folder: PathBuf },
}

impl Storage {
    pub fn run(self) -> Result<()> {
        let root = shuai_store::directory()?;
        match self {
            Self::Paths => storage::show_paths(),
            Self::Export => storage::export(&root, io::stdout().lock()),
            Self::Import => storage::import(&root, io::stdin().lock()),
            Self::Verify => {
                storage::verify(&root)?;
                storage::show_usage(&root)
            }
            Self::Usage => storage::show_usage(&root),
            Self::Run { folder } => storage::show_run(&root, &folder),
        }
    }
}
