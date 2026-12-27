use std::process::Command;

#[test]
fn incompatible_workers_reject_checkpoint_requests_before_startup() {
    for (option, value) in [("SHUAI_WORKER", "legacy"), ("SHUAI_CPU_OPTIMIZER", "1")] {
        for request in ["SHUAI_CHECKPOINT", "SHUAI_RESUME"] {
            let result = Command::new(env!("CARGO_BIN_EXE_shuai-train"))
                .env_clear()
                .env(option, value)
                .env(request, "state.safetensors")
                .env("SHUAI_PYTHON", "missing-worker")
                .args(["self-play", "731", "weights.safetensors", "1"])
                .output()
                .unwrap();
            let error = String::from_utf8_lossy(&result.stderr);
            assert!(!result.status.success());
            assert!(error.contains("requires the TT optimizer"), "{error}");
        }
    }
}

#[test]
#[ignore = "requires an idle N300d and a release build"]
fn resumed_self_play_matches_an_uninterrupted_run() {
    use safetensors::SafeTensors;
    use std::fs;
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;

    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.state");
    for name in ["continuous", "resumed"] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_shuai-train"));
        command
            .current_dir(dir.path())
            .env("TT_METAL_LOGS_PATH", dir.path().join("logs"))
            .env_remove("SHUAI_SNAPSHOTS")
            .env_remove("SHUAI_RECORD")
            .env_remove("SHUAI_RESUME")
            .env("SHUAI_CHECKPOINT", format!("{name}.state"))
            .args(["self-play", "731", name, "3"])
            .stdout(Stdio::piped());
        if name == "resumed" {
            command
                .env("SHUAI_RESUME", &first)
                .env("SHUAI_RECORD", dir.path());
        }
        let mut run = command.spawn().unwrap();
        for line in BufReader::new(run.stdout.take().unwrap()).lines() {
            let line = line.unwrap();
            if name == "continuous" && line.starts_with("round 2,") {
                // Round one is committed by now. The final save replaces the file.
                fs::hard_link(dir.path().join("continuous.state"), &first).unwrap();
            }
        }
        assert!(run.wait().unwrap().success());
    }
    for round in ["000002", "000003"] {
        assert!(
            dir.path()
                .join("rounds")
                .join(round)
                .join("updates.parquet")
                .is_file()
        );
    }
    for suffix in [".state", ""] {
        let read = |name: &str| fs::read(dir.path().join(format!("{name}{suffix}"))).unwrap();
        let expected = read("continuous");
        let actual = read("resumed");
        let baseline = SafeTensors::deserialize(&expected).unwrap();
        let restarted = SafeTensors::deserialize(&actual).unwrap();
        assert_eq!(baseline.len(), restarted.len());
        for (name, tensor) in baseline.tensors() {
            let other = restarted.tensor(&name).unwrap();
            assert_eq!(tensor.shape(), other.shape());
            assert_eq!(tensor.dtype(), other.dtype());
            assert!(tensor.data() == other.data(), "different tensor: {name}");
        }
        assert_eq!(
            SafeTensors::read_metadata(&expected).unwrap().1.metadata(),
            SafeTensors::read_metadata(&actual).unwrap().1.metadata()
        );
    }
}
