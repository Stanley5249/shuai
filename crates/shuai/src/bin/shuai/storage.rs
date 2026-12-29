//! Research commands. The export excludes the account tables.

use clap::Subcommand;
use miette::{IntoDiagnostic, Result, miette};
use shuai_store::{
    models,
    research::{self, Record},
};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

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
        #[arg(long)]
        origin: bool,
    },
    /// Give an archived model a permanent name.
    Pin { name: String, model: String },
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

pub fn model(command: Model) -> Result<()> {
    let root = shuai_store::directory()?;
    match command {
        Model::Path { model } => println!("{}", models::resolve(&root, &model)?.display()),
        Model::Import { file, origin } => {
            let path = if origin {
                let data = std::fs::read(&file).into_diagnostic()?;
                let info = serde_json::from_reader(io::stdin().lock()).into_diagnostic()?;
                models::publish(&root, &file, &data, info, true)?
            } else {
                models::freeze(&root, &file)?
            };
            println!("{}", path.display());
        }
        Model::Pin { name, model } => models::pin(&root, &name, &model)?,
        Model::List => {
            for (name, sha) in research::names(&root)? {
                println!("{} {name}", &sha[..12]);
            }
        }
        Model::Show { model } => {
            let path = models::resolve(&root, &model)?;
            let id = path
                .file_stem()
                .expect("verified weights")
                .to_string_lossy();
            for item in research::sources(&root, &id)? {
                println!("{item}");
            }
        }
    }
    Ok(())
}

pub fn storage(command: Storage) -> Result<()> {
    let root = shuai_store::directory()?;
    match command {
        Storage::Paths => {
            let (data, cache, scratch) = shuai_store::layout::locations()?;
            println!(
                "data {}\ncache {}\nscratch {}",
                data.display(),
                cache.display(),
                scratch.display()
            );
        }
        Storage::Run { folder } => {
            let path = folder.canonicalize().into_diagnostic()?;
            let (info, _, _) = research::read(&root, &path.to_string_lossy())?;
            println!("{}", info.ok_or_else(|| miette!("unknown run"))?);
        }
        Storage::Export => {
            let mut out = io::BufWriter::new(io::stdout().lock());
            for record in research::export(&root)? {
                serde_json::to_writer(&mut out, &record).into_diagnostic()?;
                writeln!(out).into_diagnostic()?;
            }
            out.flush().into_diagnostic()?;
        }
        Storage::Import => {
            let mut batch = Vec::new();
            for line in io::stdin().lock().lines() {
                let record = serde_json::from_str(&line.into_diagnostic()?).into_diagnostic()?;
                if let Record::Model { sha, bytes } = &record {
                    let file = models::verify(&root, sha)?;
                    if file.metadata().into_diagnostic()?.len()
                        != u64::try_from(*bytes).into_diagnostic()?
                    {
                        return Err(miette!("wrong length for {sha}"));
                    }
                }
                batch.push(record);
            }
            research::write(&root, &batch)?;
        }
        Storage::Verify | Storage::Usage => {
            if matches!(command, Storage::Verify) {
                research::check_links(&root)?;
            }
            let mut count = 0;
            let mut total = 0;
            for record in research::export(&root)? {
                if let Record::Model { sha, bytes } = record {
                    if matches!(command, Storage::Verify) {
                        let path = models::verify(&root, &sha)?;
                        if path.metadata().into_diagnostic()?.len()
                            != u64::try_from(bytes).into_diagnostic()?
                        {
                            return Err(miette!("wrong length for {sha}"));
                        }
                    }
                    count += 1;
                    total += bytes;
                }
            }
            println!("{count} models, {total} bytes");
        }
    }
    Ok(())
}
