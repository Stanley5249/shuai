//! Measurements are immutable Parquet parts. Keep the full event for older schemas.
use miette::{IntoDiagnostic, Result};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::record::RecordWriter;
use parquet_derive::ParquetRecordWriter;
use std::fs;
use std::path::Path;
use tempfile::NamedTempFile;

#[derive(ParquetRecordWriter)]
struct Measurement {
    sequence: i64,
    payload: String,
}

/// Publishes one batch after its footer is complete.
///
/// # Errors
/// Fails if encoding or publishing the part fails.
pub fn publish(path: &Path, events: Vec<String>) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| miette::miette!("invalid metrics path"))?;
    fs::create_dir_all(parent).into_diagnostic()?;
    let mut tmp = NamedTempFile::new_in(parent).into_diagnostic()?;
    let items: Vec<_> = events
        .into_iter()
        .zip(0_i64..)
        .map(|(payload, sequence)| Measurement { sequence, payload })
        .collect();
    let rows = items.as_slice();
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .build();
    let mut writer = SerializedFileWriter::new(
        tmp.as_file_mut(),
        rows.schema().into_diagnostic()?,
        props.into(),
    )
    .into_diagnostic()?;
    let mut group = writer.next_row_group().into_diagnostic()?;
    rows.write_to_row_group(&mut group).into_diagnostic()?;
    group.close().into_diagnostic()?;
    writer.close().into_diagnostic()?;
    tmp.persist_noclobber(path).into_diagnostic()?;
    Ok(())
}
