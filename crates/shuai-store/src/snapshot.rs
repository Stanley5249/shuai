//! Copies of the store as JSON, readable without the database engine.

use std::fs::{self, DirBuilder, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use miette::{IntoDiagnostic, Result, miette};

use crate::Contents;

const SUFFIX_LENGTH: usize = 8;

/// Writes a new snapshot, flushed to disk, and returns its path. It never replaces another one.
pub fn write(directory: &Path, contents: &Contents) -> Result<PathBuf> {
    let time = SystemTime::now().duration_since(UNIX_EPOCH);
    let millis = time.into_diagnostic()?.as_millis();
    let path = directory.join(format!("shuai-{millis}-{}.json", random(SUFFIX_LENGTH)?));
    let partial = path.with_extension("partial");
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(&partial).into_diagnostic()?;
    let text = serde_json::to_string_pretty(contents).into_diagnostic()?;
    writeln!(file, "{text}").into_diagnostic()?;
    file.sync_all().into_diagnostic()?;
    drop(file);
    fs::rename(&partial, &path).into_diagnostic()?;
    Ok(path)
}

/// Creates a folder that only this user can open. An existing one stays as it is.
pub fn create_private_directory(path: &Path) -> Result<()> {
    let mut builder = DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(path).into_diagnostic()
}

/// Lets only this user read a file, if it exists.
pub fn restrict(path: &Path) -> Result<()> {
    #[cfg(unix)]
    if path.exists() {
        let permissions = std::os::unix::fs::PermissionsExt::from_mode(0o600);
        fs::set_permissions(path, permissions).into_diagnostic()?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Generates text from the operating system's random source, because a user ID is a credential,
/// and a seeded generator can repeat across processes.
pub fn random(length: usize) -> Result<String> {
    const ALPHABET: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    // Rejecting bytes above this multiple of the alphabet's length avoids any bias.
    let limit = u8::MAX - u8::MAX % u8::try_from(ALPHABET.len()).expect("the alphabet is short");
    let mut text = String::with_capacity(length);
    while text.len() < length {
        let mut bytes = [0; 64];
        getrandom::fill(&mut bytes).map_err(|error| miette!("no randomness: {error}"))?;
        text.extend(
            (bytes.iter())
                .filter(|&&byte| byte < limit)
                .map(|&byte| char::from(ALPHABET[usize::from(byte) % ALPHABET.len()]))
                .take(length - text.len()),
        );
    }
    Ok(text)
}
