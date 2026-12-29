use shuai_store::research::{self, Record};
use std::error::Error;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::record::RecordWriter;
use parquet_derive::ParquetRecordWriter;
use serde_json::{Value, json};
use shuai_net::Shape;
use shuai_sim::prelude::{Attack, Game, Setup};

use crate::curriculum::Tier;
use crate::seat::Seat;

use super::{BatchMetrics, Budget, Finished, TABLES, TURNS, Table};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(ParquetRecordWriter)]
struct RoundSummary {
    run_id: String,
    attempt_id: usize,
    round_id: usize,
    environment_steps: usize,
    played_s: f32,
    learned_s: f32,
    buffer_games: usize,
    value_explained: Option<f32>,
    advantage_deviation: Option<f32>,
    games: usize,
    updates: usize,
}

#[derive(ParquetRecordWriter)]
pub(super) struct Update {
    run_id: String,
    attempt_id: usize,
    round_id: usize,
    optimizer_step: usize,
    learning_rate: f32,
    gradient_norm: f32,
    samples: f32,
    policy_loss: f32,
    top1: f32,
    entropy: f32,
    win_mse: f32,
    general_probability: f32,
    grad_clip: f32,
    hidden_samples: usize,
    hidden_nll_sum: f32,
    policy_logit_span: f32,
    policy_grad_rms: f32,
}

impl Update {
    pub(super) fn new(
        recorder: &Recorder,
        round_id: usize,
        optimizer_step: usize,
        learning_rate: f32,
        gradient_norm: f32,
        grad_clip: f32,
        m: BatchMetrics,
    ) -> Self {
        let n = m.boards.max(1.0);
        Self {
            run_id: recorder.run_id.clone(),
            attempt_id: recorder.attempt_id,
            round_id,
            optimizer_step,
            learning_rate,
            gradient_norm,
            samples: m.boards,
            policy_loss: m.policy_loss / n,
            top1: m.top1 / n,
            entropy: m.entropy / n,
            win_mse: m.win_error / n,
            general_probability: m.general / n,
            grad_clip,
            hidden_samples: m.hidden_samples,
            hidden_nll_sum: m.hidden_nll,
            policy_logit_span: m.logit_span / n,
            policy_grad_rms: (m.policy_gradient_sq / n).sqrt(),
        }
    }
}

#[derive(ParquetRecordWriter)]
struct GameSummary {
    round_id: usize,
    game_id: String,
    tier: String,
    width: usize,
    height: usize,
    general_distance: usize,
    warmup_ticks: u32,
    end_tick: u32,
    winner: Option<i32>,
    sampled: bool,
}

#[derive(ParquetRecordWriter)]
struct PlayerSummary {
    game_id: String,
    player: usize,
    first_contact_tick: Option<u32>,
    first_sighting_tick: Option<u32>,
    first_general_attack_tick: Option<u32>,
    executed_moves: usize,
    final_army: i64,
    final_land: u32,
}

#[derive(ParquetRecordWriter)]
struct Decision {
    game_id: String,
    player: usize,
    tick: u32,
    source_tile: Option<usize>,
    target_tile: Option<usize>,
    half: bool,
    candidates: usize,
    chosen_advantage: Option<i32>,
    best_advantage: Option<i32>,
}

#[derive(ParquetRecordWriter)]
struct MapRow {
    game_id: String,
    setup_json: String,
}

#[derive(ParquetRecordWriter)]
struct MoveRow {
    game_id: String,
    sequence: usize,
    tick: u32,
    player: usize,
    source_tile: usize,
    target_tile: usize,
    half: bool,
}

#[derive(ParquetRecordWriter)]
struct ExitRow {
    game_id: String,
    sequence: usize,
    tick: u32,
    player: usize,
}

pub(crate) struct GameRecord {
    game: GameSummary,
    players: [PlayerSummary; 2],
    decisions: Vec<Decision>,
    setup: Setup,
    moves: Vec<MoveRow>,
    exits: Vec<ExitRow>,
}

impl GameRecord {
    pub(super) fn capture(table: &Table) -> Self {
        let mut log = GameLog::new(table.tier, table.seed, table.warmup);
        if log.sampled {
            for player in 0..2 {
                for (tick, (action, policy)) in
                    (table.warmup..).zip(table.moves[player].iter().zip(&table.policies[player]))
                {
                    log.decisions.push(Decision {
                        game_id: log.id.clone(),
                        player,
                        tick,
                        source_tile: action.map(|a| a.start),
                        target_tile: action.map(|a| a.end),
                        half: action.is_some_and(|a| a.half),
                        candidates: policy.entries.len(),
                        chosen_advantage: policy
                            .entries
                            .iter()
                            .find(|(a, _)| a == action)
                            .map(|(_, q)| i32::from(*q)),
                        best_advantage: policy.entries.iter().map(|(_, q)| i32::from(*q)).max(),
                    });
                }
            }
        }
        log.finish(&table.setup, &table.game, &table.seats)
    }
}

pub(crate) struct GameLog {
    id: String,
    tier: Tier,
    sampled: bool,
    warmup: u32,
    decisions: Vec<Decision>,
}

impl GameLog {
    pub(crate) fn new(tier: Tier, seed: u64, warmup: u32) -> Self {
        Self {
            id: format!("{}-{seed:016x}", tier.name()),
            tier,
            sampled: seed.is_multiple_of(32),
            warmup,
            decisions: Vec::new(),
        }
    }

    pub(crate) fn choose(
        &mut self,
        tick: u32,
        player: usize,
        action: Option<Attack>,
        candidates: usize,
    ) {
        if self.sampled {
            self.decisions.push(Decision {
                game_id: self.id.clone(),
                player,
                tick,
                source_tile: action.map(|a| a.start),
                target_tile: action.map(|a| a.end),
                half: action.is_some_and(|a| a.half),
                candidates,
                chosen_advantage: None,
                best_advantage: None,
            });
        }
    }

    pub(crate) fn finish(self, setup: &Setup, game: &Game, seats: &[Seat; 2]) -> GameRecord {
        let grid = setup.grid;
        let homes = &setup.generals;
        let scores = game.scores();
        let id = self.id;
        let players = [0, 1].map(|player| {
            let seat = &seats[player];
            let mut moves = game.moves().iter().filter(|m| m.player == player);
            let score = scores
                .iter()
                .find(|s| s.player == player)
                .expect("both players have scores");
            PlayerSummary {
                game_id: id.clone(),
                player,
                first_contact_tick: seat.first_contact,
                first_sighting_tick: seat.first_sighting,
                executed_moves: moves.clone().count(),
                first_general_attack_tick: moves
                    .find(|m| m.end == homes[1 - player])
                    .map(|m| m.turn),
                final_army: score.army,
                final_land: score.land,
            }
        });
        let moves = game
            .moves()
            .iter()
            .enumerate()
            .map(|(sequence, m)| MoveRow {
                game_id: id.clone(),
                sequence,
                tick: m.turn,
                player: m.player,
                source_tile: m.start,
                target_tile: m.end,
                half: m.half,
            })
            .collect();
        let exits = game
            .exits()
            .iter()
            .enumerate()
            .map(|(sequence, &(player, tick))| ExitRow {
                game_id: id.clone(),
                sequence,
                player,
                tick,
            })
            .collect();
        GameRecord {
            game: GameSummary {
                round_id: 0,
                game_id: id,
                tier: self.tier.name().into(),
                width: grid.width,
                height: grid.height,
                general_distance: grid.distance(homes[0], homes[1]),
                warmup_ticks: self.warmup,
                end_tick: game.turn(),
                winner: game.winning_team().map(|team| i32::from(team) - 1),
                sampled: self.sampled,
            },
            players,
            decisions: self.decisions,
            setup: setup.clone(),
            moves,
            exits,
        }
    }
}

fn write<T>(path: &Path, rows: &[T]) -> Result<()>
where
    for<'a> &'a [T]: RecordWriter<T>,
{
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(1)?))
        .build();
    let mut writer = SerializedFileWriter::new(Vec::new(), rows.schema()?, props.into())?;
    if !rows.is_empty() {
        let mut group = writer.next_row_group()?;
        rows.write_to_row_group(&mut group)?;
        group.close()?;
    }
    fs::write(path, writer.into_inner()?)?;
    Ok(())
}

pub(crate) struct Recorder {
    pub(crate) run_id: String,
    pub(crate) attempt_id: usize,
    root: PathBuf,
    lock: File,
    gradients: Vec<crate::device::MatrixGradient>,
}

impl Drop for Recorder {
    fn drop(&mut self) {
        // Explicit unlock releases flock immediately even if a concurrent fork/exec briefly
        // duplicated the fd before O_CLOEXEC ran.
        let _ = self.lock.unlock();
    }
}

pub(crate) struct Round {
    pub id: usize,
    pub played_s: f32,
    pub learned_s: f32,
    pub environment_steps: usize,
    pub buffer_games: usize,
    pub value_explained: Option<f32>,
    pub advantage_deviation: Option<f32>,
}

impl Recorder {
    pub(super) fn start(
        budget: Budget,
        start: usize,
        rng: u64,
        shape: Shape,
        candidates: usize,
        native: bool,
    ) -> Option<Self> {
        let root = PathBuf::from(std::env::var_os("SHUAI_RECORD")?);
        let Budget::Rounds(total) = budget else {
            eprintln!("SHUAI_RECORD needs a fixed round budget");
            return None;
        };
        let config = json!({
            "schema": 2, "seed": std::env::args().nth(2), "initial_rng": rng,
            "rounds": total.get(), "tables": TABLES, "ticks_per_round": TURNS,
            "width": shape.width, "layers": shape.layers, "heads": shape.heads, "hidden": shape.hidden,
            "dynamics": shape.dynamics, "spatial": shape.spatial,
            "candidates": candidates, "native_optimizer": native,
        });
        Self::open(root, start, &config)
            .map_err(|e| eprintln!("recording disabled: {e}"))
            .ok()
    }

    pub(crate) fn open(root: PathBuf, start: usize, config: &Value) -> Result<Self> {
        let rounds = root.join("rounds");
        fs::create_dir_all(&rounds)?;
        let git = |args: &[&str]| {
            Command::new("git")
                .current_dir(env!("CARGO_MANIFEST_DIR"))
                .args(args)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        };
        let revision = git(&["rev-parse", "HEAD"]);
        let dirty = git(&["status", "--porcelain"]).map(|status| !status.is_empty());
        // Windows cannot lock a handle opened only for appending.
        let lock = File::options()
            .read(true)
            .create(true)
            .append(true)
            .open(root.join(".lock"))?;
        lock.try_lock()?;
        let folder = root.canonicalize()?.display().to_string();
        #[cfg(test)]
        let data = root.join("data");
        #[cfg(not(test))]
        let data = shuai_store::directory().map_err(|e| e.to_string())?;
        let (previous, _, _) = research::read(&data, &folder).map_err(|e| e.to_string())?;
        let mut run = if let Some(previous) = previous {
            let old: Value = serde_json::from_str(&previous)?;
            if start == 1 || old["config"] != *config {
                return Err("choose a fresh SHUAI_RECORD directory or resume the same run".into());
            }
            old
        } else {
            if fs::read_dir(&rounds)?.next().is_some() {
                return Err("missing database record for existing rounds".into());
            }
            json!({"config": config, "attempts": []})
        };
        if run.get("run_id").is_none() {
            run["run_id"] = json!(std::env::var("SHUAI_RUN_ID").unwrap_or(format!(
                "{:016x}",
                getrandom::u64().map_err(std::io::Error::other)?
            )));
            if let Ok(launch) = std::env::var("SHUAI_LAUNCH") {
                run["launch"] = serde_json::from_str(&launch)?;
            }
        }
        let run_id = run["run_id"]
            .as_str()
            .filter(|id| id.len() == 16 && id.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or("invalid run_id")?
            .to_owned();
        let attempts = run["attempts"].as_array_mut().ok_or("missing attempts")?;
        let archive = root.join("superseded").join(attempts.len().to_string());
        let attempt_id = attempts.len() + 1;
        attempts.push(json!({
            "attempt_id":attempt_id, "compression":"zstd-1",
            "flight": std::env::var("TT_PILOT_FLIGHT").ok(),
            "first_round": start, "revision": revision, "dirty": dirty,
            "started_unix_s": SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?.as_secs(),
        }));
        research::write(
            &data,
            &[Record::Run {
                folder,
                manifest: run.to_string(),
            }],
        )
        .map_err(|e| e.to_string())?;
        // A restart can roll back several rounds to the last durable checkpoint.
        for item in fs::read_dir(&rounds)? {
            let entry = item?;
            if entry.file_type()?.is_dir()
                && entry
                    .file_name()
                    .to_string_lossy()
                    .parse::<usize>()
                    .is_ok_and(|n| n >= start)
            {
                fs::create_dir_all(&archive)?;
                fs::rename(entry.path(), archive.join(entry.file_name()))?;
            }
        }
        Ok(Self {
            root,
            lock,
            gradients: Vec::new(),
            run_id,
            attempt_id,
        })
    }

    pub(crate) fn pending_metrics(&self) -> PathBuf {
        self.root
            .join(format!(".attempt-{}.pending", self.attempt_id))
    }

    fn share_round(&self, dir: &Path) -> std::io::Result<()> {
        let Some(flight) = std::env::var_os("TT_PILOT_FLIGHT") else {
            return Ok(());
        };
        let tables = PathBuf::from(flight).join("tables");
        let parent = tables.join(format!("shuai_{}_{}", self.run_id, self.attempt_id));
        fs::create_dir_all(&parent)?;
        if std::env::var_os("TT_METAL_FLIGHT_RECORDER").is_some() {
            let view = tables.join("training.sql");
            if !view.exists() {
                use std::io::Write;
                let mut file = tempfile::NamedTempFile::new_in(&tables)?;
                file.write_all(include_bytes!("../../../../scripts/training.sql"))?;
                if let Err(error) = file.persist_noclobber(view)
                    && error.error.kind() != std::io::ErrorKind::AlreadyExists
                {
                    return Err(error.error);
                }
            }
        }
        let destination = parent.join(dir.file_name().expect("round directory"));
        let stage = tempfile::tempdir_in(&parent)?;
        for file in fs::read_dir(dir)? {
            let file = file?;
            if file.path().extension().is_some_and(|ext| ext == "parquet") {
                let link = stage.path().join(file.file_name());
                if let Err(error) = fs::hard_link(file.path(), &link) {
                    if error.kind() != std::io::ErrorKind::CrossesDevices {
                        return Err(error);
                    }
                    fs::copy(file.path(), link)?;
                }
            }
        }
        fs::rename(stage.path(), destination)?;
        Ok(())
    }

    pub(crate) fn record_gradients(
        &mut self,
        round: usize,
        step: usize,
        rows: Vec<crate::device::MatrixGradient>,
    ) {
        self.gradients.extend(rows.into_iter().map(|mut row| {
            row.round_id = round;
            row.optimizer_step = step;
            row
        }));
    }

    pub(super) fn publish(
        &mut self,
        round_id: usize,
        played_s: f32,
        learned_s: f32,
        buffer_games: usize,
        updates: &[Update],
        finished: Vec<Finished>,
    ) -> Result<()> {
        let records = finished
            .into_iter()
            .map(|item| item.record.map(|r| *r).ok_or("missing game record"))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        self.publish_round(
            &Round {
                id: round_id,
                played_s,
                learned_s,
                environment_steps: TABLES * TURNS,
                buffer_games,
                value_explained: None,
                advantage_deviation: None,
            },
            updates,
            records,
            Vec::new(),
        )
    }

    pub(crate) fn publish_round<T>(
        &mut self,
        round: &Round,
        updates: &[T],
        finished: Vec<GameRecord>,
        events: Vec<String>,
    ) -> Result<()>
    where
        for<'a> &'a [T]: RecordWriter<T>,
    {
        let stage = tempfile::tempdir_in(&self.root)?;
        write(&stage.path().join("updates.parquet"), updates)?;
        if !events.is_empty() {
            shuai_store::metrics::publish(&stage.path().join("metrics.parquet"), events)
                .map_err(|e| e.to_string())?;
        }
        self.write_round(stage.path(), round, updates.len(), finished)?;
        let dir = self.root.join("rounds").join(format!("{:06}", round.id));
        fs::rename(stage.path(), &dir)?;
        if let Err(error) = self.share_round(&dir) {
            eprintln!("could not attach measurements to tt-pilot: {error}");
        }
        self.gradients.clear();
        Ok(())
    }

    fn write_round(
        &self,
        dir: &Path,
        round: &Round,
        updates: usize,
        finished: Vec<GameRecord>,
    ) -> Result<()> {
        let Round {
            id: round_id,
            played_s,
            learned_s,
            environment_steps,
            buffer_games,
            value_explained,
            advantage_deviation,
        } = *round;
        let mut games = Vec::new();
        let mut players = Vec::new();
        let mut decisions = Vec::new();
        let mut maps = Vec::new();
        let mut moves = Vec::new();
        let mut exits = Vec::new();
        for mut record in finished {
            record.game.round_id = round_id;
            maps.push(MapRow {
                game_id: record.game.game_id.clone(),
                setup_json: serde_json::to_string(&record.setup)?,
            });
            moves.append(&mut record.moves);
            exits.append(&mut record.exits);
            games.push(record.game);
            players.extend(record.players);
            decisions.append(&mut record.decisions);
        }
        write(&dir.join("maps.parquet"), &maps)?;
        write(&dir.join("moves.parquet"), &moves)?;
        write(&dir.join("exits.parquet"), &exits)?;
        write(&dir.join("games.parquet"), &games)?;
        write(&dir.join("players.parquet"), &players)?;
        write(&dir.join("decisions.parquet"), &decisions)?;
        write(&dir.join("gradients.parquet"), &self.gradients)?;
        write(
            &dir.join("rounds.parquet"),
            &[RoundSummary {
                run_id: self.run_id.clone(),
                attempt_id: self.attempt_id,
                round_id,
                environment_steps,
                played_s,
                learned_s,
                buffer_games,
                value_explained,
                advantage_deviation,
                games: games.len(),
                updates,
            }],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shuai_search::push;

    use crate::practice::PolicyTarget;
    use parquet::file::reader::{FileReader, SerializedFileReader};

    fn rows(path: &Path) -> i64 {
        SerializedFileReader::new(File::open(path).unwrap())
            .unwrap()
            .metadata()
            .file_metadata()
            .num_rows()
    }

    #[test]
    fn sampled_ppo_choices_exclude_burn_in_but_replay_keeps_it() {
        let mut table = Table::from_seed(
            Tier::Tactical,
            32,
            shuai_net::ObservationSchema::SeatTiePriority,
        );
        let action = table.seats[0]
            .observer
            .actions()
            .find_map(|a| table.seats[0].observer.frame().attack(a))
            .expect("a tactical start can move");
        push(&mut table.game, 0, Some(action));
        table.game.tick();
        let start = table.game.turn();
        let mut log = GameLog::new(table.tier, table.seed, start);
        log.choose(start, 0, None, 3);
        table.game.tick();
        let record = log.finish(&table.setup, &table.game, &table.seats);
        assert_eq!(record.game.warmup_ticks, start);
        assert_eq!(record.game.end_tick, start + 1);
        assert_eq!(record.moves.len(), 1);
        assert!(record.moves[0].tick < start);
        assert_eq!(record.decisions.len(), 1);
        assert_eq!(record.decisions[0].tick, start);
        assert_eq!(record.decisions[0].source_tile, None);
        assert_eq!(record.decisions[0].chosen_advantage, None);
    }

    #[test]
    fn publishes_complete_rounds_and_archives_only_the_restarted_tail() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_owned();
        let config = json!({"seed": 731});
        let mut writer = Recorder::open(root.clone(), 1, &config).unwrap();
        assert!(Recorder::open(root.clone(), 2, &config).is_err());
        writer.publish(1, 1., 0., 0, &[], vec![]).unwrap();
        assert_eq!(rows(&root.join("rounds/000001/games.parquet")), 0);
        writer.publish(2, 1., 0., 0, &[], vec![]).unwrap();
        let run_id = writer.run_id.clone();
        assert_eq!(writer.attempt_id, 1);
        drop(writer);
        assert!(Recorder::open(root.clone(), 1, &config).is_err());
        assert!(Recorder::open(root.clone(), 2, &json!({})).is_err());
        let mut writer = Recorder::open(root.clone(), 2, &config).unwrap();
        assert_eq!(writer.run_id, run_id);
        assert_eq!(writer.attempt_id, 2);
        assert!(root.join("rounds/000001").exists());
        assert!(root.join("superseded/1/000002").exists());
        assert!(!root.join("rounds/000002").exists());
        writer.publish(2, 1., 0., 0, &[], vec![]).unwrap();
        assert_eq!(fs::read_dir(root.join("rounds")).unwrap().count(), 2);
    }

    #[test]
    fn records_truncated_games_without_consuming_randomness() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_owned();
        let mut writer = Recorder::open(root.clone(), 1, &json!({})).unwrap();
        let mut table = Table::from_seed(
            Tier::Tactical,
            32,
            shuai_net::ObservationSchema::SeatTiePriority,
        );
        while table.game.turn() < table.turn_limit {
            for player in 0..2 {
                let seat = &mut table.seats[player];
                let action = seat
                    .observer
                    .actions()
                    .filter_map(|i| seat.observer.frame().attack(i))
                    .find(|a| a.end != table.setup.generals[1 - player]);
                table.moves[player].push(action);
                table.policies[player].push(PolicyTarget {
                    entries: vec![(action, 17)],
                });
                seat.observer.moved(action);
                push(&mut table.game, player, action);
            }
            table.game.tick();
            for seat in &mut table.seats {
                seat.update(&table.game);
            }
        }
        let seed = table.rng.get_seed();
        let game = GameRecord::capture(&table);
        assert_eq!(seed, table.rng.get_seed());
        assert_eq!(game.game.winner, None);
        assert_ne!(table.game.moves(), []);
        let id = game.game.game_id.clone();
        let finished = Finished {
            record: Some(Box::new(game)),
            tier: table.tier,
            decisive: false,
            turns: table.game.turn(),
        };
        let update = Update::new(
            &writer,
            1,
            1,
            0.001,
            0.3,
            0.5,
            BatchMetrics {
                hidden_samples: 1,
                hidden_nll: 1.25,
                policy_gradient_sq: 8.,
                logit_span: 6.,
                boards: 2.,
                top1: 1.,
                ..BatchMetrics::default()
            },
        );
        assert_eq!(update.hidden_samples, 1);
        assert_eq!(update.hidden_nll_sum.to_bits(), 1.25_f32.to_bits());
        assert_eq!(update.policy_grad_rms.to_bits(), 2_f32.to_bits());
        assert_eq!(update.policy_logit_span.to_bits(), 3_f32.to_bits());
        let gradients = serde_json::from_value(json!([{
            "matrix":"embed","gradient_l2":0.125,"max_abs":0.01,"zero_ratio":0.5,"update_ratio":null
        }]))
        .unwrap();
        writer.record_gradients(1, 64, gradients);
        writer
            .publish(1, 0.5, 0.2, 0, &[update], vec![finished])
            .unwrap();
        let dir = root.join("rounds/000001");
        for (name, count) in [
            ("games", 1),
            ("maps", 1),
            ("moves", i64::try_from(table.game.moves().len()).unwrap()),
            ("exits", 0),
            ("players", 2),
            ("updates", 1),
            ("gradients", 1),
            ("decisions", 400),
        ] {
            assert_eq!(rows(&dir.join(format!("{name}.parquet"))), count);
        }
        let file =
            SerializedFileReader::new(File::open(dir.join("moves.parquet")).unwrap()).unwrap();
        assert!(
            file.metadata()
                .row_group(0)
                .columns()
                .iter()
                .all(|col| matches!(col.compression(), Compression::ZSTD(_)))
        );
        assert!(!dir.join(format!("{id}.gior")).exists());
    }
}
