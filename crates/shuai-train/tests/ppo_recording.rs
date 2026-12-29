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
        .env("SHUAI_DATA", root.join("data"))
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
    let (manifest, _, _) = shuai_store::research::read(
        &root.join("data"),
        &root.canonicalize().unwrap().to_string_lossy(),
    )
    .unwrap();
    let manifest: Value = serde_json::from_str(&manifest.unwrap()).unwrap();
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
    assert_eq!(rows(&round.join("metrics.parquet")), 4);
}

#[test]
fn managed_training_records_flight_and_rejects_changed_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let data = root.join("data");
    let flight = root.join("flight");
    fs::create_dir(root.join("league")).unwrap();
    fs::write(root.join("worker"),r#"echo ready
while read -r command; do
    case "$command" in
        'backward 1'*) ;;
        'save_checkpoint '*) printf '\010\000\000\000\000\000\000\000{}      ' > "${command#* }"; echo done;;
        'update '*) echo 'done 1';;
        *) echo done;;
    esac
done
"#).unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_shuai-train"));
    cmd.current_dir(root)
        .env_clear()
        .env("SHUAI_DATA", &data)
        .env("TT_PILOT_FLIGHT", &flight)
        .env("SHUAI_PYTHON", "/bin/sh worker")
        .env("SHUAI_SHAPE", "tiny")
        .env("SHUAI_LEAGUE", "league")
        .env("SHUAI_PPO", "ticks=2,epochs=1,burn_in=1,small_maps=2.5")
        .env("RAYON_NUM_THREADS", "2")
        .args(["start", "ppo", "731", "1"]);
    let result = cmd.output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let run = fs::read_dir(data.join("training"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let id = run.file_name().unwrap().to_str().unwrap();
    assert!(run.join("state.safetensors").is_file());
    let model = fs::read(run.join("model.safetensors")).unwrap();
    assert_eq!(
        model,
        fs::read(run.join("snaps/round-00001.safetensors")).unwrap()
    );
    let archived =
        shuai_store::models::resolve(&data, &shuai_store::models::digest(&model)).unwrap();
    assert_eq!(fs::read(archived).unwrap(), model);
    assert_eq!(
        rows(&flight.join(format!("tables/shuai_{id}_1/000001/rounds.parquet"))),
        1
    );
    fs::write(root.join("league/new"), "changed").unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_shuai-train"))
        .env_clear()
        .env("SHUAI_DATA", &data)
        .args(["resume", id])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&result.stderr).contains("training input files changed"));
}
