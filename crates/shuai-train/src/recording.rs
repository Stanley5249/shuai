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
use shuai_sim::prelude::{Attack, Game, Replay, Setup};

use crate::curriculum::Tier;
use crate::ppo::Coverage;
use crate::seat::Seat;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(ParquetRecordWriter)]
struct RoundSummary {
    run_id: String,
    attempt_id: usize,
    round_id: usize,
    environment_steps: usize,
    played_s: f32,
    learned_s: f32,
    value_explained: Option<f32>,
    advantage_deviation: Option<f32>,
    games: usize,
    updates: usize,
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
    /// The place in the pool of the position that the game restarted from.
    position: Option<usize>,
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

pub(crate) struct GameLog {
    id: String,
    tier: Tier,
    sampled: bool,
    warmup: u32,
    position: Option<usize>,
    decisions: Vec<Decision>,
}

impl GameLog {
    pub(crate) fn new(tier: Tier, seed: u64, position: Option<usize>, warmup: u32) -> Self {
        Self {
            id: format!("{}-{seed:016x}", tier.name()),
            tier,
            sampled: seed.is_multiple_of(32),
            warmup,
            position,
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
                position: self.position,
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
    pub value_explained: Option<f32>,
    pub advantage_deviation: Option<f32>,
}

/// Turns a replay of the arena into the format of generals.io.
pub fn export(input: &Path, output: &Path) -> Result<()> {
    use std::io::Write;
    let (replay, end) = Replay::from_self_play(&fs::read(input)?)?;
    if end > replay.finish().turn() {
        eprintln!("Keep the JSON to preserve trailing waits through tick {end}.");
    }
    File::create_new(output)?.write_all(&replay.encode())?;
    Ok(())
}

impl Recorder {
    pub(crate) fn open(
        root: PathBuf,
        start: usize,
        config: &Value,
        id: &str,
        launch: &Value,
    ) -> Result<Self> {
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
                return Err("the folder holds another run".into());
            }
            old
        } else {
            if fs::read_dir(&rounds)?.next().is_some() {
                return Err("missing database record for existing rounds".into());
            }
            json!({"config": config, "attempts": [], "run_id": id, "launch": launch})
        };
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
                file.write_all(include_bytes!("../../../scripts/training.sql"))?;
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

    pub(crate) fn publish_round<T>(
        &mut self,
        round: &Round,
        updates: &[T],
        coverage: &[Coverage],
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
        self.write_round(stage.path(), round, updates.len(), coverage, finished)?;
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
        coverage: &[Coverage],
        finished: Vec<GameRecord>,
    ) -> Result<()> {
        write(&dir.join("coverage.parquet"), coverage)?;
        let Round {
            id: round_id,
            played_s,
            learned_s,
            environment_steps,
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
    use fastrand::Rng;
    use parquet::file::reader::{FileReader, SerializedFileReader};
    use shuai_search::push;

    use crate::curriculum::build_game;

    fn rows(path: &Path) -> i64 {
        SerializedFileReader::new(File::open(path).unwrap())
            .unwrap()
            .metadata()
            .file_metadata()
            .num_rows()
    }

    fn open(root: &Path, start: usize, config: &Value) -> Result<Recorder> {
        let id = "0123456789abcdef";
        Recorder::open(root.to_owned(), start, config, id, &Value::Null)
    }

    fn publish(writer: &mut Recorder, id: usize, games: Vec<GameRecord>) {
        let round = Round {
            id,
            played_s: 1.0,
            learned_s: 0.0,
            environment_steps: 1,
            value_explained: None,
            advantage_deviation: None,
        };
        writer
            .publish_round::<PlayerSummary>(&round, &[], &[], games, Vec::new())
            .unwrap();
    }

    fn tactical_game() -> (Setup, Game, [Seat; 2], u32) {
        let mut rng = Rng::with_seed(32);
        let (setup, _, game, _, limit) = build_game(Tier::Tactical, &mut rng);
        let seats = [0, 1].map(|player| Seat::new(&game, player, &mut rng));
        (setup, game, seats, limit)
    }

    #[test]
    fn sampled_choices_exclude_burn_in_but_replay_keeps_it() {
        let (setup, mut game, seats, _) = tactical_game();
        let observer = &seats[0].observer;
        let action = observer
            .actions()
            .into_iter()
            .find_map(|a| observer.frame().attack(a.into()))
            .expect("a tactical start can move");
        push(&mut game, 0, Some(action));
        game.tick();
        let start = game.turn();
        let mut log = GameLog::new(Tier::Tactical, 32, None, start);
        log.choose(start, 0, None, 3);
        game.tick();
        let record = log.finish(&setup, &game, &seats);
        assert_eq!(record.game.warmup_ticks, start);
        assert_eq!(record.game.end_tick, start + 1);
        assert_eq!(record.moves.len(), 1);
        assert!(record.moves[0].tick < start);
        assert_eq!(record.decisions.len(), 1);
        assert_eq!(record.decisions[0].tick, start);
        assert_eq!(record.decisions[0].source_tile, None);
    }

    #[test]
    fn publishes_complete_rounds_and_archives_only_the_restarted_tail() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_owned();
        let config = json!({"seed": 731});
        let mut writer = open(&root, 1, &config).unwrap();
        assert!(open(&root, 2, &config).is_err());
        publish(&mut writer, 1, vec![]);
        assert_eq!(rows(&root.join("rounds/000001/games.parquet")), 0);
        publish(&mut writer, 2, vec![]);
        let run_id = writer.run_id.clone();
        assert_eq!(writer.attempt_id, 1);
        drop(writer);
        assert!(open(&root, 1, &config).is_err());
        assert!(open(&root, 2, &json!({})).is_err());
        let mut writer = open(&root, 2, &config).unwrap();
        assert_eq!(writer.run_id, run_id);
        assert_eq!(writer.attempt_id, 2);
        assert!(root.join("rounds/000001").exists());
        assert!(root.join("superseded/1/000002").exists());
        assert!(!root.join("rounds/000002").exists());
        publish(&mut writer, 2, vec![]);
        assert_eq!(fs::read_dir(root.join("rounds")).unwrap().count(), 2);
    }

    #[test]
    fn records_games_that_nobody_wins() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_owned();
        let mut writer = open(&root, 1, &json!({})).unwrap();
        let (setup, mut game, mut seats, limit) = tactical_game();
        let mut log = GameLog::new(Tier::Tactical, 32, None, game.turn());
        let ticks = limit - game.turn();
        while game.turn() < limit {
            for (player, seat) in seats.iter_mut().enumerate() {
                let action = seat
                    .observer
                    .actions()
                    .into_iter()
                    .filter_map(|a| seat.observer.frame().attack(a.into()))
                    .find(|a| a.end != setup.generals[1 - player]);
                log.choose(game.turn(), player, action, 1);
                seat.observer.moved(action);
                push(&mut game, player, action);
            }
            game.tick();
            for seat in &mut seats {
                seat.update(&game);
            }
        }
        let record = log.finish(&setup, &game, &seats);
        assert_eq!(record.game.winner, None);
        assert_ne!(game.moves(), []);
        let gradients = serde_json::from_value(json!([{
            "matrix":"embed","gradient_l2":0.125,"max_abs":0.01,"zero_ratio":0.5,"update_ratio":null
        }]))
        .unwrap();
        writer.record_gradients(1, 64, gradients);
        publish(&mut writer, 1, vec![record]);
        let dir = root.join("rounds/000001");
        for (name, count) in [
            ("games", 1),
            ("maps", 1),
            ("moves", i64::try_from(game.moves().len()).unwrap()),
            ("exits", 0),
            ("players", 2),
            ("updates", 0),
            ("gradients", 1),
            ("decisions", 2 * i64::from(ticks)),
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
    }
}
