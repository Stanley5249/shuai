//! The archived models and the research records. The export excludes the account tables.

use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};

use miette::{IntoDiagnostic, Result, miette};
use shuai_store::models;
use shuai_store::research::{self, Record};

pub fn list_models(root: &Path) -> Result<()> {
    for (name, sha) in research::names(root)? {
        println!("{} {name}", &sha[..12]);
    }
    Ok(())
}

pub fn show_model(root: &Path, model: &str) -> Result<()> {
    let path = models::resolve(root, model)?;
    let id = path
        .file_stem()
        .expect("verified weights")
        .to_string_lossy();
    for item in research::sources(root, &id)? {
        println!("{item}");
    }
    Ok(())
}

/// Archives a model together with where it comes from.
pub fn publish(root: &Path, file: &Path, origin: impl Read) -> Result<PathBuf> {
    let data = fs::read(file).into_diagnostic()?;
    let origin = serde_json::from_reader(origin).into_diagnostic()?;
    models::publish(root, file, &data, origin, true)
}

pub fn show_paths() -> Result<()> {
    let (data, cache, scratch) = shuai_store::layout::locations()?;
    println!("data {}", data.display());
    println!("cache {}", cache.display());
    println!("scratch {}", scratch.display());
    Ok(())
}

pub fn show_run(root: &Path, folder: &Path) -> Result<()> {
    let path = folder.canonicalize().into_diagnostic()?;
    let (info, _, _) = research::read(root, &path.to_string_lossy())?;
    println!("{}", info.ok_or_else(|| miette!("unknown run"))?);
    Ok(())
}

pub fn export(root: &Path, out: impl Write) -> Result<()> {
    let mut out = io::BufWriter::new(out);
    for record in research::export(root)? {
        serde_json::to_writer(&mut out, &record).into_diagnostic()?;
        writeln!(out).into_diagnostic()?;
    }
    out.flush().into_diagnostic()
}

pub fn import(root: &Path, text: impl BufRead) -> Result<()> {
    let mut batch = Vec::new();
    for line in text.lines() {
        let record = serde_json::from_str(&line.into_diagnostic()?).into_diagnostic()?;
        if let Record::Model { sha, bytes } = &record {
            check_model(root, sha, *bytes)?;
        }
        batch.push(record);
    }
    research::write(root, &batch)
}

/// Checks the links between records, and every model against its digest and length.
pub fn verify(root: &Path) -> Result<()> {
    research::check_links(root)?;
    for (sha, bytes) in archived(root)? {
        check_model(root, &sha, bytes)?;
    }
    Ok(())
}

pub fn show_usage(root: &Path) -> Result<()> {
    let models = archived(root)?;
    let total: i64 = models.iter().map(|(_, bytes)| bytes).sum();
    println!("{} models, {total} bytes", models.len());
    Ok(())
}

/// Returns the digest and length of every archived model.
fn archived(root: &Path) -> Result<Vec<(String, i64)>> {
    let records = research::export(root)?.into_iter();
    let models = records.filter_map(|record| match record {
        Record::Model { sha, bytes } => Some((sha, bytes)),
        _ => None,
    });
    Ok(models.collect())
}

fn check_model(root: &Path, sha: &str, bytes: i64) -> Result<()> {
    let length = (models::verify(root, sha)?.metadata())
        .into_diagnostic()?
        .len();
    if length != u64::try_from(bytes).into_diagnostic()? {
        return Err(miette!("wrong length for {sha}"));
    }
    Ok(())
}
