#![expect(
    clippy::unwrap_used,
    reason = "Clippy does not see that these helpers are tests"
)]

use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};

use safetensors::SafeTensors;

/// Runs the trainer, and calls `watch` with each line that it prints.
fn train(folder: &Path, arguments: &[&str], mut watch: impl FnMut(&str)) {
    let mut run = Command::new(env!("CARGO_BIN_EXE_shuai-train"))
        .env("SHUAI_DATA", folder.join("data"))
        .env("TT_METAL_LOGS_PATH", folder.join("logs"))
        .args(arguments)
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    for line in BufReader::new(run.stdout.take().unwrap()).lines() {
        watch(&line.unwrap());
    }
    assert!(run.wait().unwrap().success());
}

#[test]
#[ignore = "requires an idle N300d and a release build"]
fn resumed_ppo_matches_an_uninterrupted_run_bit_for_bit() {
    let folder = tempfile::tempdir().unwrap();
    let run = || {
        let mut runs = fs::read_dir(folder.path().join("data/training")).unwrap();
        runs.next().unwrap().unwrap().path()
    };
    let first = folder.path().join("first");
    let start = ["start", "731", "3", "--shape", "tiny", "--geovit", "--ppo"];
    let settings = "ticks=4,epochs=1,burn_in=2,critic_rounds=1,keep_percent=50";
    train(folder.path(), &[&start[..], &[settings]].concat(), |line| {
        if line.contains("\"round\":2,") {
            // Round 1 has its checkpoint by now, and round 3 will replace the file.
            fs::hard_link(run().join("state.safetensors"), &first).unwrap();
        }
    });
    let run = run();
    let files = ["state.safetensors", "model.safetensors"].map(|name| run.join(name));
    let expected = files.each_ref().map(|file| fs::read(file).unwrap());

    fs::rename(&first, &files[0]).unwrap();
    // Recovery ignores what a killed run left beside its checkpoint.
    fs::write(run.join("state.safetensors.pending.999999"), b"corrupt").unwrap();
    train(
        folder.path(),
        &["resume", run.file_name().unwrap().to_str().unwrap()],
        |_| {},
    );
    for round in ["000002", "000003"] {
        for parent in ["rounds", "superseded/1"] {
            assert!(
                run.join(parent)
                    .join(round)
                    .join("metrics.parquet")
                    .is_file()
            );
        }
    }

    for (expected, file) in expected.iter().zip(&files) {
        let actual = fs::read(file).unwrap();
        let baseline = SafeTensors::deserialize(expected).unwrap();
        let restarted = SafeTensors::deserialize(&actual).unwrap();
        assert_eq!(baseline.len(), restarted.len());
        for (name, tensor) in baseline.tensors() {
            let other = restarted.tensor(&name).unwrap();
            assert_eq!(tensor.shape(), other.shape());
            assert_eq!(tensor.dtype(), other.dtype());
            assert!(tensor.data() == other.data(), "different tensor: {name}");
        }
        assert_eq!(
            SafeTensors::read_metadata(expected).unwrap().1.metadata(),
            SafeTensors::read_metadata(&actual).unwrap().1.metadata()
        );
    }
}
