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
