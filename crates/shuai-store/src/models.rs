//! Immutable inference files. The trainer replaces links, never the underlying object.

use crate::research::{self, Record};
use miette::{IntoDiagnostic, Result, miette};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;

#[must_use]
pub fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

///
/// # Errors
/// Rejects malformed digests.
pub fn object(root: &Path, sha: &str) -> Result<PathBuf> {
    if sha.len() != 64 || !sha.bytes().all(|x| x.is_ascii_hexdigit()) {
        return Err(miette!("invalid model digest"));
    }
    Ok(root.join("models").join(format!("{sha}.safetensors")))
}

///
/// # Errors
/// Fails if the weights are missing or their digest differs.
pub fn verify(root: &Path, sha: &str) -> Result<PathBuf> {
    let path = object(root, sha)?;
    if digest(&fs::read(&path).into_diagnostic()?) != sha {
        return Err(miette!("damaged model {sha}"));
    }
    Ok(path)
}

/// Resolves a fixed name or a unique digest prefix.
///
/// # Errors
/// Rejects missing, ambiguous or damaged models.
pub fn resolve(root: &Path, name: &str) -> Result<PathBuf> {
    let found = research::lookup(root, name)?;
    let [sha] = found.as_slice() else {
        return Err(miette!("unknown or ambiguous model {name}"));
    };
    verify(root, sha)
}

///
/// # Errors
/// Rejects invalid names, missing weights and changes to pinned names.
pub fn pin(root: &Path, name: &str, id: &str) -> Result<()> {
    if name.is_empty()
        || name.bytes().all(|b| b.is_ascii_hexdigit())
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_/".contains(&b))
    {
        return Err(miette!("invalid model name {name}"));
    }
    let path = resolve(root, id)?;
    let sha = path
        .file_stem()
        .ok_or_else(|| miette!("missing model digest"))?
        .to_string_lossy()
        .into_owned();
    research::write(
        root,
        &[Record::Name {
            name: name.into(),
            sha,
        }],
    )
}

///
/// # Errors
/// Fails if the source cannot be verified or archived.
pub fn freeze(root: &Path, input: &Path) -> Result<PathBuf> {
    if !input.is_file() {
        return resolve(root, &input.to_string_lossy());
    }
    let data = fs::read(input).into_diagnostic()?;
    let sha = digest(&data);
    let real = input.canonicalize().into_diagnostic()?;
    if real.parent() == Some(root.join("models").as_path()) {
        if real != object(root, &sha)? {
            return Err(miette!("damaged archived model {}", input.display()));
        }
        if !research::lookup(root, &sha)?.is_empty() {
            return Ok(real);
        }
    }
    publish(root, input, &data, Value::Null, false)
}

/// Records the origin before publishing the requested output path.
///
/// # Errors
/// Fails for invalid weights, inconsistent provenance or a storage error.
pub fn publish(
    root: &Path,
    output: &Path,
    data: &[u8],
    mut origin: Value,
    link: bool,
) -> Result<PathBuf> {
    if !origin.is_null() && !origin.is_object() {
        return Err(miette!("expected an origin object"));
    }
    let tensors = safetensors::SafeTensors::deserialize(data).into_diagnostic()?;
    if tensors.tensor("0.attend").is_err() {
        return Err(miette!("expected inference weights"));
    }
    let sha = digest(data);
    if !origin.is_null() {
        if origin.get("sha256").is_some_and(|value| value != &sha) {
            return Err(miette!("wrong origin hash"));
        }
        origin["sha256"] = json!(sha);
    }
    let path = object(root, &sha)?;
    let folder = root.join("models");
    fs::create_dir_all(&folder).into_diagnostic()?;
    if !path.exists() {
        let mut temp = NamedTempFile::new_in(&folder).into_diagnostic()?;
        temp.write_all(data).into_diagnostic()?;
        temp.as_file().sync_all().into_diagnostic()?;
        let mut permissions = temp.as_file().metadata().into_diagnostic()?.permissions();
        permissions.set_readonly(true);
        temp.as_file()
            .set_permissions(permissions)
            .into_diagnostic()?;
        if let Err(error) = temp.persist_noclobber(&path)
            && !path.exists()
        {
            return Err(error.error).into_diagnostic();
        }
    }
    verify(root, &sha)?;
    let metadata = safetensors::SafeTensors::read_metadata(data)
        .into_diagnostic()?
        .1;
    let details = json!({"metadata":metadata.metadata(),"origin":origin}).to_string();
    let output = std::path::absolute(output).into_diagnostic()?;
    let mut records = vec![
        Record::Model {
            sha: sha.clone(),
            bytes: i64::try_from(data.len()).into_diagnostic()?,
        },
        Record::Source {
            sha: sha.clone(),
            path: output.display().to_string(),
            details,
        },
    ];
    if let (Some(id), Some(round)) = (
        origin["run_id"]
            .as_str()
            .or(origin["export_session"].as_str()),
        origin["round"].as_u64().or(origin["step"].as_u64()),
    ) {
        records.push(Record::Name {
            name: format!("run-{id}/r{round}-{}", &sha[..12]),
            sha,
        });
    }
    if link && origin["kind"] == "training" {
        research::record(root, &records)?;
    } else {
        research::write(root, &records)?;
    }
    if link && output != path {
        link_output(root, &path, &output)?;
    }
    Ok(path)
}

/// Replaces a working path without modifying any other link to the old weights.
///
/// # Errors
/// Fails on an archive destination or an I/O error.
pub fn link_output(root: &Path, path: &Path, output: &Path) -> Result<()> {
    let folder = root.join("models");
    let parent = output.parent().ok_or_else(|| miette!("invalid output"))?;
    fs::create_dir_all(parent).into_diagnostic()?;
    if parent.canonicalize().into_diagnostic()? == folder.canonicalize().into_diagnostic()? {
        return Err(miette!("cannot overwrite the model archive"));
    }
    let stage = tempfile::tempdir_in(parent).into_diagnostic()?;
    let tmp = stage.path().join("weights");
    if let Err(e) = fs::hard_link(path, &tmp) {
        if e.kind() != std::io::ErrorKind::CrossesDevices {
            return Err(e).into_diagnostic();
        }
        fs::copy(path, &tmp).into_diagnostic()?;
    }
    fs::rename(&tmp, output).into_diagnostic()?;
    Ok(())
}

/// Updates a transient inference file without retaining every version.
///
/// # Errors
/// Rejects archive destinations and reports I/O failures.
pub fn rolling(root: &Path, output: &Path, data: &[u8]) -> Result<()> {
    let absolute = std::path::absolute(output).into_diagnostic()?;
    let parent = absolute.parent().ok_or_else(|| miette!("invalid output"))?;
    fs::create_dir_all(parent).into_diagnostic()?;
    let archive = root.join("models");
    if archive.exists()
        && parent.canonicalize().into_diagnostic()? == archive.canonicalize().into_diagnostic()?
    {
        return Err(miette!("cannot overwrite the model archive"));
    }
    let mut stage = NamedTempFile::new_in(parent).into_diagnostic()?;
    stage.write_all(data).into_diagnostic()?;
    stage.persist(output).into_diagnostic()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{Dtype, TensorView, serialize};

    fn weights(value: u8) -> Vec<u8> {
        let data = [value];
        let view = TensorView::new(Dtype::U8, vec![1], &data).unwrap();
        serialize([("0.attend", view)], None).unwrap()
    }

    #[test]
    fn replacing_a_working_path_preserves_pins_and_snapshots() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let working = root.join("latest.safetensors");
        let original = weights(1);
        let sha = digest(&original);
        let origin = json!({"kind":"training","run_id":"1234","round":50});
        let archive = publish(root, &working, &original, origin, true).unwrap();
        pin(root, "trial/r1", &sha[..12]).unwrap();
        let name = format!("run-1234/r50-{}", &sha[..12]);
        assert_eq!(resolve(root, &name).unwrap(), archive);
        rolling(root, &working, &weights(2)).unwrap();
        assert_eq!(
            fs::read(resolve(root, "trial/r1").unwrap()).unwrap(),
            original
        );
        resolve(root, &digest(&weights(2))).unwrap_err();
        freeze(root, &working).unwrap();
        assert!(pin(root, "trial/r1", &digest(&weights(2))).is_err());
        assert!(rolling(root, &archive, &weights(2)).is_err());
        fs::remove_file(&archive).unwrap();
        fs::write(archive, weights(3)).unwrap();
        resolve(root, "trial/r1").unwrap_err();
    }

    #[test]
    fn rejects_optimizer_state_and_stale_provenance() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("model");
        let tensor = TensorView::new(Dtype::U8, vec![1], &[1]).unwrap();
        let state = serialize([("average", tensor)], None).unwrap();
        publish(temp.path(), &path, &state, Value::Null, true).unwrap_err();
        publish(
            temp.path(),
            &path,
            &weights(1),
            json!({"sha256":"wrong"}),
            true,
        )
        .unwrap_err();
        assert!(!path.exists());
        assert!(research::export(temp.path()).unwrap().is_empty());
    }
}
