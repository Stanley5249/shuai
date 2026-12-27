#![cfg(target_os = "linux")]
#![expect(
    clippy::unwrap_used,
    reason = "Clippy does not see that these helpers are tests"
)]

use std::fs::{self, File};
use std::path::Path;
use std::process::Command;

use parquet::file::reader::{FileReader, SerializedFileReader};
use serde_json::Value;

fn rows(path: &Path) -> i64 {
    SerializedFileReader::new(File::open(path).unwrap())
        .unwrap()
        .metadata()
        .file_metadata()
        .num_rows()
}

#[test]
fn ppo_tags_each_epoch_and_publishes_sampled_steps() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    // The shared output pages start at zero, so all legal moves are equally likely.
    fs::write(root.join("worker"), r#"echo ready
while read -r command; do
    echo "$command" >> commands
    case "$command" in
        'backward 1'*) ;;
        'update '*' stats '*) echo 'done 1 [{"matrix":"answer","gradient_l2":1,"max_abs":1,"zero_ratio":0,"update_ratio":null}]';;
        'update '*) echo 'done 1';;
        *) echo done;;
    esac
done
"#).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_shuai-train"))
        .current_dir(root)
        .env_clear()
        .env("SHUAI_PYTHON", "/bin/sh worker")
        .env("SHUAI_RECORD", root)
        .env("SHUAI_GRADIENT_INTERVAL", "2")
        .env("SHUAI_SHAPE", "tiny")
        .env("SHUAI_PPO", "ticks=2,epochs=2,burn_in=1,small_maps=2.5")
        .env("TT_METAL_FLIGHT_RECORDER", "1")
        .env("RAYON_NUM_THREADS", "2")
        .args(["ppo", "731", "model.safetensors", "1"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let manifest: Value =
        serde_json::from_slice(&fs::read(root.join("run.json")).unwrap()).unwrap();
    let id = manifest["run_id"].as_str().unwrap();
    let commands = fs::read_to_string(root.join("commands")).unwrap();
    assert_eq!(
        commands
            .lines()
            .filter(|s| s.starts_with("play ") && s.ends_with(&format!(" @ {id} 1 1 0")))
            .count(),
        6
    );
    for step in 1..=4 {
        let suffix = format!(" @ {id} 1 1 {step}");
        let batch = (step - 1) % 2;
        for call in [&format!("learn {batch}"), "backward 0", "backward 1"] {
            assert!(commands.lines().any(|s| s == format!("{call}{suffix}")));
        }
        let call = commands
            .lines()
            .find(|s| s.starts_with("update ") && s.ends_with(&suffix))
            .unwrap();
        assert_eq!(call.contains(" stats "), step % 2 == 0);
    }
    let round = root.join("rounds/000001");
    assert_eq!(rows(&round.join("updates.parquet")), 4);
    assert_eq!(rows(&round.join("gradients.parquet")), 2);
    assert_eq!(rows(&round.join("rounds.parquet")), 1);
    assert_eq!(
        rows(&round.join("maps.parquet")),
        rows(&round.join("games.parquet"))
    );
    assert_eq!(
        fs::read_to_string(root.join("metrics.jsonl"))
            .unwrap()
            .lines()
            .count(),
        4
    );
}
