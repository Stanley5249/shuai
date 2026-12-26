//! High-throughput parallel Parquet replay auditor for `SHUAI_RECORD` runs.
//!
//! Replays every recorded game in a `SHUAI_RECORD` directory (or compares two runs
//! side by side) in parallel across round directories, verifying exact move execution
//! and reporting gameplay, tactical, opening, movement, observer, and training metrics.
//!
//! ```text
//! cargo run --release -p shuai-train --example replay_audit -- <rec_dir> [baseline_rec_dir]
//!   [--min-round N] [--max-round N] [--tier full|medium|tactical|all]
//!   [--threads N] [--json]
//! ```

use std::collections::HashMap;
use std::error::Error;
use std::fs::{self, File};
use std::ops::AddAssign;
use std::path::{Path, PathBuf};
use std::time::Instant;

use parquet::column::reader::ColumnReader;
use parquet::data_type::ByteArray;
use parquet::file::reader::{FileReader, SerializedFileReader};
use rayon::prelude::*;
use serde::Serialize;
use shuai_sim::prelude::Setup;

#[derive(Debug, Clone)]
struct Args {
    primary: PathBuf,
    baseline: Option<PathBuf>,
    min_round: usize,
    max_round: usize,
    tier: Option<String>,
    threads: Option<usize>,
    json: bool,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut primary: Option<PathBuf> = None;
    let mut baseline: Option<PathBuf> = None;
    let mut min_round = 1_usize;
    let mut max_round = usize::MAX;
    let mut tier: Option<String> = Some("full".to_owned());
    let mut threads: Option<usize> = None;
    let mut json = false;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--min-round" => {
                min_round = it.next().ok_or("missing value for --min-round")?.parse()?;
            }
            "--max-round" => {
                max_round = it.next().ok_or("missing value for --max-round")?.parse()?;
            }
            "--tier" => {
                let value = it.next().ok_or("missing value for --tier")?;
                tier = if value == "all" { None } else { Some(value) };
            }
            "--threads" => {
                threads = Some(it.next().ok_or("missing value for --threads")?.parse()?);
            }
            "--json" => json = true,
            "-h" | "--help" => {
                eprintln!(
                    "usage: replay_audit <rec_dir> [baseline_rec_dir] [--min-round N] [--max-round N] [--tier full|medium|tactical|all] [--threads N] [--json]"
                );
                std::process::exit(0);
            }
            _ if arg.starts_with('-') => return Err(format!("unknown flag: {arg}").into()),
            _ => {
                if primary.is_none() {
                    primary = Some(PathBuf::from(arg));
                } else if baseline.is_none() {
                    baseline = Some(PathBuf::from(arg));
                } else {
                    return Err(format!("unexpected positional argument: {arg}").into());
                }
            }
        }
    }
    let primary = primary.ok_or("pass a SHUAI_RECORD directory")?;
    Ok(Args {
        primary,
        baseline,
        min_round,
        max_round,
        tier,
        threads,
        json,
    })
}

#[derive(Debug, Default, Clone, Serialize)]
struct Metrics {
    rounds: usize,
    games: usize,
    decisive_games: usize,
    truncated_games: usize,
    total_played_ticks: u64,
    total_moves: u64,
    p0_wins: usize,
    p1_wins: usize,

    // Contact & sighting (from players.parquet)
    seats: usize,
    never_saw_enemy_seats: usize,
    never_saw_general_seats: usize,
    attacked_general_seats: usize,
    both_saw_general_games: usize,
    first_sighter_wins: usize,
    winner_sight_to_attack_ticks: u64,
    winner_sight_to_attack_count: u64,
    winner_attack_to_kill_ticks: u64,
    winner_attack_to_kill_count: u64,

    // Neutral city & enemy combat (exact replay)
    neutral_city_attacks: u64,
    neutral_city_captured: u64,
    neutral_city_failed: u64,
    neutral_city_failed_army_lost: u64,
    zero_city_capture_games: usize,
    cities_owned_at_300_sum: u64,
    cities_owned_at_300_seats: u64,
    cities_owned_at_end_sum: u64,
    cities_owned_at_end_seats: u64,

    enemy_attacks: u64,
    enemy_attacks_failed: u64,
    enemy_attacks_failed_army_lost: u64,
    general_attack_failed_count: u64,
    general_attack_failed_games: usize,

    // Missed 1-step adjacent lethal general kills
    missed_adj_gen_kill: u64,
    missed_adj_gen_kill_odd: u64,
    missed_adj_gen_kill_even: u64,
    missed_adj_gen_kill_off_by_one: u64,
    missed_adj_gen_kill_margin_ge2: u64,
    missed_adj_gen_kill_games: usize,

    // Opening (t=50) & concentration (t=300)
    verus_land50_sum: u64,
    verus_army50_sum: u64,
    verus_open_seats: u64,
    nonverus_land50_sum: u64,
    nonverus_army50_sum: u64,
    nonverus_open_seats: u64,
    max_stack_ratio_at_300_sum: f64,
    max_stack_ratio_at_300_seats: u64,

    // Mid/late 1-army trickles (tick >= 200)
    midlate_moves: u64,
    trickle_moves: u64,
    trickle_to_own: u64,
    trickle_to_empty: u64,
    trickle_to_enemy: u64,

    // Movement pathologies
    consecutive_move_pairs: u64,
    edge_reversals: u64,
    games_with_10_reversals: usize,
    square_4cycles: u64,
    games_with_square_4cycle: usize,
    identical_full_repeats: u64,
    tile_jumps: u64,

    // Home-general abandonment on losing seats
    losing_seats: usize,
    home_abandon_last5: usize,
    home_abandon_last10: usize,

    // Observer::inferred_enemy_cities accuracy at t=200/400/600 (current Observer formula)
    obs_city_samples: u64,
    obs_city_abs_err_sum: f64,
    obs_city_signed_err_sum: f64,
    obs_city_large_err: u64,

    // Decisions & updates (from Parquet)
    decisions_post50: u64,
    decisions_post50_bypass: u64,
    decisions_searched: u64,
    decisions_subopt_q: u64,
    decisions_big_q: u64,
    decisions_big_q_subopt: u64,
    decisions_zero_adv: u64,

    updates: u64,
    grad_norm_sum: f64,
    grad_clipped_05: u64,
    grad_clipped_35: u64,
    played_s_sum: f64,
    learned_s_sum: f64,
    sim_mismatches: usize,
}

impl AddAssign for Metrics {
    fn add_assign(&mut self, rhs: Self) {
        self.rounds += rhs.rounds;
        self.games += rhs.games;
        self.decisive_games += rhs.decisive_games;
        self.truncated_games += rhs.truncated_games;
        self.total_played_ticks += rhs.total_played_ticks;
        self.total_moves += rhs.total_moves;
        self.p0_wins += rhs.p0_wins;
        self.p1_wins += rhs.p1_wins;

        self.seats += rhs.seats;
        self.never_saw_enemy_seats += rhs.never_saw_enemy_seats;
        self.never_saw_general_seats += rhs.never_saw_general_seats;
        self.attacked_general_seats += rhs.attacked_general_seats;
        self.both_saw_general_games += rhs.both_saw_general_games;
        self.first_sighter_wins += rhs.first_sighter_wins;
        self.winner_sight_to_attack_ticks += rhs.winner_sight_to_attack_ticks;
        self.winner_sight_to_attack_count += rhs.winner_sight_to_attack_count;
        self.winner_attack_to_kill_ticks += rhs.winner_attack_to_kill_ticks;
        self.winner_attack_to_kill_count += rhs.winner_attack_to_kill_count;

        self.neutral_city_attacks += rhs.neutral_city_attacks;
        self.neutral_city_captured += rhs.neutral_city_captured;
        self.neutral_city_failed += rhs.neutral_city_failed;
        self.neutral_city_failed_army_lost += rhs.neutral_city_failed_army_lost;
        self.zero_city_capture_games += rhs.zero_city_capture_games;
        self.cities_owned_at_300_sum += rhs.cities_owned_at_300_sum;
        self.cities_owned_at_300_seats += rhs.cities_owned_at_300_seats;
        self.cities_owned_at_end_sum += rhs.cities_owned_at_end_sum;
        self.cities_owned_at_end_seats += rhs.cities_owned_at_end_seats;

        self.enemy_attacks += rhs.enemy_attacks;
        self.enemy_attacks_failed += rhs.enemy_attacks_failed;
        self.enemy_attacks_failed_army_lost += rhs.enemy_attacks_failed_army_lost;
        self.general_attack_failed_count += rhs.general_attack_failed_count;
        self.general_attack_failed_games += rhs.general_attack_failed_games;

        self.missed_adj_gen_kill += rhs.missed_adj_gen_kill;
        self.missed_adj_gen_kill_odd += rhs.missed_adj_gen_kill_odd;
        self.missed_adj_gen_kill_even += rhs.missed_adj_gen_kill_even;
        self.missed_adj_gen_kill_off_by_one += rhs.missed_adj_gen_kill_off_by_one;
        self.missed_adj_gen_kill_margin_ge2 += rhs.missed_adj_gen_kill_margin_ge2;
        self.missed_adj_gen_kill_games += rhs.missed_adj_gen_kill_games;

        self.verus_land50_sum += rhs.verus_land50_sum;
        self.verus_army50_sum += rhs.verus_army50_sum;
        self.verus_open_seats += rhs.verus_open_seats;
        self.nonverus_land50_sum += rhs.nonverus_land50_sum;
        self.nonverus_army50_sum += rhs.nonverus_army50_sum;
        self.nonverus_open_seats += rhs.nonverus_open_seats;
        self.max_stack_ratio_at_300_sum += rhs.max_stack_ratio_at_300_sum;
        self.max_stack_ratio_at_300_seats += rhs.max_stack_ratio_at_300_seats;

        self.midlate_moves += rhs.midlate_moves;
        self.trickle_moves += rhs.trickle_moves;
        self.trickle_to_own += rhs.trickle_to_own;
        self.trickle_to_empty += rhs.trickle_to_empty;
        self.trickle_to_enemy += rhs.trickle_to_enemy;

        self.consecutive_move_pairs += rhs.consecutive_move_pairs;
        self.edge_reversals += rhs.edge_reversals;
        self.games_with_10_reversals += rhs.games_with_10_reversals;
        self.square_4cycles += rhs.square_4cycles;
        self.games_with_square_4cycle += rhs.games_with_square_4cycle;
        self.identical_full_repeats += rhs.identical_full_repeats;
        self.tile_jumps += rhs.tile_jumps;

        self.losing_seats += rhs.losing_seats;
        self.home_abandon_last5 += rhs.home_abandon_last5;
        self.home_abandon_last10 += rhs.home_abandon_last10;

        self.obs_city_samples += rhs.obs_city_samples;
        self.obs_city_abs_err_sum += rhs.obs_city_abs_err_sum;
        self.obs_city_signed_err_sum += rhs.obs_city_signed_err_sum;
        self.obs_city_large_err += rhs.obs_city_large_err;

        self.decisions_post50 += rhs.decisions_post50;
        self.decisions_post50_bypass += rhs.decisions_post50_bypass;
        self.decisions_searched += rhs.decisions_searched;
        self.decisions_subopt_q += rhs.decisions_subopt_q;
        self.decisions_big_q += rhs.decisions_big_q;
        self.decisions_big_q_subopt += rhs.decisions_big_q_subopt;
        self.decisions_zero_adv += rhs.decisions_zero_adv;

        self.updates += rhs.updates;
        self.grad_norm_sum += rhs.grad_norm_sum;
        self.grad_clipped_05 += rhs.grad_clipped_05;
        self.grad_clipped_35 += rhs.grad_clipped_35;
        self.played_s_sum += rhs.played_s_sum;
        self.learned_s_sum += rhs.learned_s_sum;
        self.sim_mismatches += rhs.sim_mismatches;
    }
}

struct GameMeta {
    warmup_ticks: u32,
    end_tick: u32,
    winner: Option<usize>,
    setup: Option<Setup>,
    moves: Vec<RawMove>,
    players: [Option<PlayerRow>; 2],
}

#[derive(Clone, Copy)]
struct RawMove {
    tick: u32,
    player: u8,
    source: u16,
    target: u16,
    half: bool,
}

#[derive(Clone, Copy)]
struct PlayerRow {
    contact: Option<u32>,
    sighting: Option<u32>,
    general_attack: Option<u32>,
    final_army: i64,
    final_land: u32,
}

fn read_bytes_col(
    rg: &dyn parquet::file::reader::RowGroupReader,
    col: usize,
    rows: usize,
) -> Result<Vec<ByteArray>, Box<dyn Error>> {
    let mut vals = Vec::with_capacity(rows);
    let ColumnReader::ByteArrayColumnReader(mut reader) = rg.get_column_reader(col)? else {
        return Err(format!("column {col} is not ByteArray").into());
    };
    while vals.len() < rows {
        let (_, read, _) = reader.read_records(rows - vals.len(), None, None, &mut vals)?;
        if read == 0 {
            break;
        }
    }
    Ok(vals)
}

fn read_i64_col(
    rg: &dyn parquet::file::reader::RowGroupReader,
    col: usize,
    rows: usize,
) -> Result<Vec<i64>, Box<dyn Error>> {
    let mut vals = Vec::with_capacity(rows);
    let ColumnReader::Int64ColumnReader(mut reader) = rg.get_column_reader(col)? else {
        return Err(format!("column {col} is not Int64").into());
    };
    while vals.len() < rows {
        let (_, read, _) = reader.read_records(rows - vals.len(), None, None, &mut vals)?;
        if read == 0 {
            break;
        }
    }
    Ok(vals)
}

fn read_i32_col(
    rg: &dyn parquet::file::reader::RowGroupReader,
    col: usize,
    rows: usize,
) -> Result<Vec<i32>, Box<dyn Error>> {
    let mut vals = Vec::with_capacity(rows);
    let ColumnReader::Int32ColumnReader(mut reader) = rg.get_column_reader(col)? else {
        return Err(format!("column {col} is not Int32").into());
    };
    while vals.len() < rows {
        let (_, read, _) = reader.read_records(rows - vals.len(), None, None, &mut vals)?;
        if read == 0 {
            break;
        }
    }
    Ok(vals)
}

fn read_opt_i32_col(
    rg: &dyn parquet::file::reader::RowGroupReader,
    col: usize,
    rows: usize,
) -> Result<Vec<Option<i32>>, Box<dyn Error>> {
    let mut vals = Vec::with_capacity(rows);
    let mut defs = Vec::with_capacity(rows);
    let ColumnReader::Int32ColumnReader(mut reader) = rg.get_column_reader(col)? else {
        return Err(format!("column {col} is not Int32").into());
    };
    while defs.len() < rows {
        let (_, _, levels) =
            reader.read_records(rows - defs.len(), Some(&mut defs), None, &mut vals)?;
        if levels == 0 {
            break;
        }
    }
    let mut out = Vec::with_capacity(defs.len());
    let mut val_idx = 0;
    for def in defs {
        if def > 0 {
            out.push(Some(vals[val_idx]));
            val_idx += 1;
        } else {
            out.push(None);
        }
    }
    Ok(out)
}

fn read_bool_col(
    rg: &dyn parquet::file::reader::RowGroupReader,
    col: usize,
    rows: usize,
) -> Result<Vec<bool>, Box<dyn Error>> {
    let mut vals = Vec::with_capacity(rows);
    let ColumnReader::BoolColumnReader(mut reader) = rg.get_column_reader(col)? else {
        return Err(format!("column {col} is not Bool").into());
    };
    while vals.len() < rows {
        let (_, read, _) = reader.read_records(rows - vals.len(), None, None, &mut vals)?;
        if read == 0 {
            break;
        }
    }
    Ok(vals)
}

fn read_f32_col(
    rg: &dyn parquet::file::reader::RowGroupReader,
    col: usize,
    rows: usize,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut vals = Vec::with_capacity(rows);
    let ColumnReader::FloatColumnReader(mut reader) = rg.get_column_reader(col)? else {
        return Err(format!("column {col} is not Float").into());
    };
    while vals.len() < rows {
        let (_, read, _) = reader.read_records(rows - vals.len(), None, None, &mut vals)?;
        if read == 0 {
            break;
        }
    }
    Ok(vals)
}

fn column_index(
    rg: &dyn parquet::file::reader::RowGroupReader,
    name: &str,
) -> Result<usize, Box<dyn Error>> {
    let schema = rg.metadata().schema_descr();
    (0..schema.num_columns())
        .find(|&i| schema.column(i).name() == name)
        .ok_or_else(|| format!("missing parquet column '{name}'").into())
}

#[expect(
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "reads per-round parquet tables in one pass for zero cross-round join overhead"
)]
fn audit_round(dir: &Path, tier_filter: Option<&str>) -> Result<Metrics, Box<dyn Error>> {
    let mut metrics = Metrics {
        rounds: 1,
        ..Metrics::default()
    };

    // 1. rounds.parquet (played_s, learned_s)
    let rounds_path = dir.join("rounds.parquet");
    if rounds_path.exists() {
        let reader = SerializedFileReader::new(File::open(&rounds_path)?)?;
        for rg_idx in 0..reader.num_row_groups() {
            let rg = reader.get_row_group(rg_idx)?;
            let n = rg.metadata().num_rows() as usize;
            if n == 0 {
                continue;
            }
            let played = read_f32_col(rg.as_ref(), column_index(rg.as_ref(), "played_s")?, n)?;
            let learned = read_f32_col(rg.as_ref(), column_index(rg.as_ref(), "learned_s")?, n)?;
            metrics.played_s_sum += played.iter().map(|&v| f64::from(v)).sum::<f64>();
            metrics.learned_s_sum += learned.iter().map(|&v| f64::from(v)).sum::<f64>();
        }
    }

    // 2. updates.parquet (gradient_norm)
    let updates_path = dir.join("updates.parquet");
    if updates_path.exists() {
        let reader = SerializedFileReader::new(File::open(&updates_path)?)?;
        for rg_idx in 0..reader.num_row_groups() {
            let rg = reader.get_row_group(rg_idx)?;
            let n = rg.metadata().num_rows() as usize;
            if n == 0 {
                continue;
            }
            let norms = read_f32_col(rg.as_ref(), column_index(rg.as_ref(), "gradient_norm")?, n)?;
            metrics.updates += norms.len() as u64;
            for &gn in &norms {
                metrics.grad_norm_sum += f64::from(gn);
                if gn > 0.5 {
                    metrics.grad_clipped_05 += 1;
                }
                if gn > 3.5 {
                    metrics.grad_clipped_35 += 1;
                }
            }
        }
    }

    // 3. games.parquet
    let mut games: Vec<GameMeta> = Vec::new();
    let mut index_by_id: HashMap<String, usize> = HashMap::new();
    let games_path = dir.join("games.parquet");
    if !games_path.exists() {
        return Ok(metrics);
    }
    {
        let reader = SerializedFileReader::new(File::open(&games_path)?)?;
        for rg_idx in 0..reader.num_row_groups() {
            let rg = reader.get_row_group(rg_idx)?;
            let n = rg.metadata().num_rows() as usize;
            if n == 0 {
                continue;
            }
            let ids = read_bytes_col(rg.as_ref(), column_index(rg.as_ref(), "game_id")?, n)?;
            let tiers = read_bytes_col(rg.as_ref(), column_index(rg.as_ref(), "tier")?, n)?;
            let warmups = read_i32_col(rg.as_ref(), column_index(rg.as_ref(), "warmup_ticks")?, n)?;
            let ends = read_i32_col(rg.as_ref(), column_index(rg.as_ref(), "end_tick")?, n)?;
            let winners = read_opt_i32_col(rg.as_ref(), column_index(rg.as_ref(), "winner")?, n)?;

            for i in 0..n {
                let tier_str = tiers[i].as_utf8()?;
                if let Some(want) = tier_filter
                    && tier_str != want
                {
                    continue;
                }
                let game_id = ids[i].as_utf8()?.to_owned();
                let winner = winners[i].map(|w| w as usize);
                let idx = games.len();
                index_by_id.insert(game_id, idx);
                games.push(GameMeta {
                    warmup_ticks: warmups[i] as u32,
                    end_tick: ends[i] as u32,
                    winner,
                    setup: None,
                    moves: Vec::new(),
                    players: [None, None],
                });
            }
        }
    }
    if games.is_empty() {
        return Ok(metrics);
    }

    // 4. maps.parquet
    let maps_path = dir.join("maps.parquet");
    if maps_path.exists() {
        let reader = SerializedFileReader::new(File::open(&maps_path)?)?;
        for rg_idx in 0..reader.num_row_groups() {
            let rg = reader.get_row_group(rg_idx)?;
            let n = rg.metadata().num_rows() as usize;
            if n == 0 {
                continue;
            }
            let ids = read_bytes_col(rg.as_ref(), column_index(rg.as_ref(), "game_id")?, n)?;
            let setups = read_bytes_col(rg.as_ref(), column_index(rg.as_ref(), "setup_json")?, n)?;
            for i in 0..n {
                let id = ids[i].as_utf8()?;
                if let Some(&idx) = index_by_id.get(id) {
                    games[idx].setup = Some(serde_json::from_slice(setups[i].data())?);
                }
            }
        }
    }

    // 5. players.parquet
    let players_path = dir.join("players.parquet");
    if players_path.exists() {
        let reader = SerializedFileReader::new(File::open(&players_path)?)?;
        for rg_idx in 0..reader.num_row_groups() {
            let rg = reader.get_row_group(rg_idx)?;
            let n = rg.metadata().num_rows() as usize;
            if n == 0 {
                continue;
            }
            let ids = read_bytes_col(rg.as_ref(), column_index(rg.as_ref(), "game_id")?, n)?;
            let players = read_i64_col(rg.as_ref(), column_index(rg.as_ref(), "player")?, n)?;
            let contacts = read_opt_i32_col(
                rg.as_ref(),
                column_index(rg.as_ref(), "first_contact_tick")?,
                n,
            )?;
            let sightings = read_opt_i32_col(
                rg.as_ref(),
                column_index(rg.as_ref(), "first_sighting_tick")?,
                n,
            )?;
            let attacks = read_opt_i32_col(
                rg.as_ref(),
                column_index(rg.as_ref(), "first_general_attack_tick")?,
                n,
            )?;
            let final_armies =
                read_i64_col(rg.as_ref(), column_index(rg.as_ref(), "final_army")?, n)?;
            let final_lands =
                read_i32_col(rg.as_ref(), column_index(rg.as_ref(), "final_land")?, n)?;
            for i in 0..n {
                let id = ids[i].as_utf8()?;
                if let Some(&idx) = index_by_id.get(id) {
                    let p = players[i] as usize;
                    if p < 2 {
                        games[idx].players[p] = Some(PlayerRow {
                            contact: contacts[i].map(|v| v as u32),
                            sighting: sightings[i].map(|v| v as u32),
                            general_attack: attacks[i].map(|v| v as u32),
                            final_army: final_armies[i],
                            final_land: final_lands[i] as u32,
                        });
                    }
                }
            }
        }
    }

    // 6. decisions.parquet
    let decisions_path = dir.join("decisions.parquet");
    if decisions_path.exists() {
        let reader = SerializedFileReader::new(File::open(&decisions_path)?)?;
        for rg_idx in 0..reader.num_row_groups() {
            let rg = reader.get_row_group(rg_idx)?;
            let n = rg.metadata().num_rows() as usize;
            if n == 0 {
                continue;
            }
            let ids = read_bytes_col(rg.as_ref(), column_index(rg.as_ref(), "game_id")?, n)?;
            let ticks = read_i32_col(rg.as_ref(), column_index(rg.as_ref(), "tick")?, n)?;
            let cands = read_i64_col(rg.as_ref(), column_index(rg.as_ref(), "candidates")?, n)?;
            let chosen = read_opt_i32_col(
                rg.as_ref(),
                column_index(rg.as_ref(), "chosen_advantage")?,
                n,
            )?;
            let best =
                read_opt_i32_col(rg.as_ref(), column_index(rg.as_ref(), "best_advantage")?, n)?;
            let mut last_id: &[u8] = &[];
            let mut last_match = false;
            for i in 0..n {
                let raw = ids[i].data();
                if raw != last_id {
                    last_id = raw;
                    last_match =
                        std::str::from_utf8(raw).is_ok_and(|s| index_by_id.contains_key(s));
                }
                if !last_match {
                    continue;
                }
                if ticks[i] >= 50 {
                    metrics.decisions_post50 += 1;
                    if cands[i] == 0 {
                        metrics.decisions_post50_bypass += 1;
                    }
                }
                if let (Some(c_adv), Some(b_adv)) = (chosen[i], best[i]) {
                    metrics.decisions_searched += 1;
                    if c_adv < b_adv {
                        metrics.decisions_subopt_q += 1;
                    }
                    if b_adv == 0 {
                        metrics.decisions_zero_adv += 1;
                    }
                    if b_adv >= 6 {
                        metrics.decisions_big_q += 1;
                        if c_adv < b_adv {
                            metrics.decisions_big_q_subopt += 1;
                        }
                    }
                }
            }
        }
    }

    // 7. moves.parquet (cached last game_id lookup avoids millions of hash probes)
    let moves_path = dir.join("moves.parquet");
    if moves_path.exists() {
        let reader = SerializedFileReader::new(File::open(&moves_path)?)?;
        for rg_idx in 0..reader.num_row_groups() {
            let rg = reader.get_row_group(rg_idx)?;
            let n = rg.metadata().num_rows() as usize;
            if n == 0 {
                continue;
            }
            let ids = read_bytes_col(rg.as_ref(), column_index(rg.as_ref(), "game_id")?, n)?;
            let ticks = read_i32_col(rg.as_ref(), column_index(rg.as_ref(), "tick")?, n)?;
            let players = read_i64_col(rg.as_ref(), column_index(rg.as_ref(), "player")?, n)?;
            let sources = read_i64_col(rg.as_ref(), column_index(rg.as_ref(), "source_tile")?, n)?;
            let targets = read_i64_col(rg.as_ref(), column_index(rg.as_ref(), "target_tile")?, n)?;
            let halves = read_bool_col(rg.as_ref(), column_index(rg.as_ref(), "half")?, n)?;

            let mut last_id: &[u8] = &[];
            let mut last_idx: Option<usize> = None;
            for i in 0..n {
                let raw = ids[i].data();
                if raw != last_id {
                    last_id = raw;
                    last_idx = std::str::from_utf8(raw)
                        .ok()
                        .and_then(|s| index_by_id.get(s).copied());
                }
                if let Some(idx) = last_idx {
                    games[idx].moves.push(RawMove {
                        tick: ticks[i] as u32,
                        player: players[i] as u8,
                        source: sources[i] as u16,
                        target: targets[i] as u16,
                        half: halves[i],
                    });
                }
            }
        }
    }

    // 8. Replay every matched game with exact 1v1 simulator rules.
    let mut scratch = ReplayScratch::default();
    for game in &games {
        replay_one(game, &mut metrics, &mut scratch);
    }

    Ok(metrics)
}

#[derive(Default)]
struct ReplayScratch {
    owner: Vec<i8>,
    army: Vec<i32>,
    is_city: Vec<bool>,
    known_city_owner: [Vec<i8>; 2],
    cities: Vec<usize>,
    last_inferred_cities: [f32; 2],
}

#[expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "single-pass exact 1v1 replay collects all audit metrics without re-scanning"
)]
fn replay_one(game: &GameMeta, metrics: &mut Metrics, scratch: &mut ReplayScratch) {
    let Some(setup) = &game.setup else {
        return;
    };
    if setup.generals.len() != 2 {
        return;
    }
    metrics.games += 1;
    metrics.total_played_ticks += u64::from(game.end_tick.saturating_sub(game.warmup_ticks));
    metrics.total_moves += game.moves.len() as u64;
    match game.winner {
        Some(0) => {
            metrics.decisive_games += 1;
            metrics.p0_wins += 1;
        }
        Some(1) => {
            metrics.decisive_games += 1;
            metrics.p1_wins += 1;
        }
        Some(_) => metrics.decisive_games += 1,
        None => metrics.truncated_games += 1,
    }

    // Player summary metrics
    if let [Some(p0), Some(p1)] = game.players {
        for p in [p0, p1] {
            metrics.seats += 1;
            if p.contact.is_none() {
                metrics.never_saw_enemy_seats += 1;
            }
            if p.sighting.is_none() {
                metrics.never_saw_general_seats += 1;
            }
            if p.general_attack.is_some() {
                metrics.attacked_general_seats += 1;
            }
        }
        if let (Some(s0), Some(s1)) = (p0.sighting, p1.sighting)
            && s0 != s1
            && let Some(winner) = game.winner
        {
            metrics.both_saw_general_games += 1;
            let first = usize::from(s1 < s0);
            if first == winner {
                metrics.first_sighter_wins += 1;
            }
        }
        if let Some(winner) = game.winner {
            let wp = [p0, p1][winner];
            if let (Some(sight), Some(atk)) = (wp.sighting, wp.general_attack) {
                metrics.winner_sight_to_attack_ticks += u64::from(atk.saturating_sub(sight));
                metrics.winner_sight_to_attack_count += 1;
                metrics.winner_attack_to_kill_ticks += u64::from(game.end_tick.saturating_sub(atk));
                metrics.winner_attack_to_kill_count += 1;
            }
        }
    }

    let width = setup.grid.width;
    let height = setup.grid.height;
    let tiles = width * height;
    let mut gens = [setup.generals[0], setup.generals[1]];

    scratch.owner.clear();
    scratch.owner.resize(tiles, -1);
    scratch.army.clear();
    scratch.army.resize(tiles, 0);
    scratch.is_city.clear();
    scratch.is_city.resize(tiles, false);
    scratch.cities.clear();

    for &m in &setup.mountains {
        scratch.owner[m] = -2;
    }
    for c in &setup.cities {
        scratch.army[c.tile] = c.army;
        scratch.is_city[c.tile] = true;
        scratch.cities.push(c.tile);
    }
    for c in &setup.neutrals {
        scratch.army[c.tile] = c.army;
    }
    for (p, &g) in gens.iter().enumerate() {
        scratch.owner[g] = i8::try_from(p).expect("2 players fit i8");
        scratch.army[g] = 1;
    }
    let city_count = scratch.cities.len();
    for known in &mut scratch.known_city_owner {
        known.clear();
        known.resize(city_count, -1);
    }
    scratch.last_inferred_cities = [0.0, 0.0];

    // Track exact movement pathologies and Verus opening detection directly on game.moves.
    let open_moves_p0 = game
        .moves
        .iter()
        .take_while(|m| m.tick < 50)
        .filter(|m| m.player == 0)
        .count();
    let is_verus = open_moves_p0 < 33;

    // Movement pathology tracking per player
    let mut prev_moves: [[Option<RawMove>; 4]; 2] = [[None; 4]; 2];
    let mut rev_streak = [0_u32; 2];
    let mut has_10_rev = false;
    let mut has_4cycle = false;
    let mut last_home_full_exit = [None::<u32>; 2];

    for &mv in &game.moves {
        let p = usize::from(mv.player);
        if p >= 2 {
            continue;
        }
        if usize::from(mv.source) == gens[p] && !mv.half {
            last_home_full_exit[p] = Some(mv.tick);
        }
        if let Some(prev) = prev_moves[p][0] {
            metrics.consecutive_move_pairs += 1;
            if prev.source == mv.target && prev.target == mv.source {
                metrics.edge_reversals += 1;
                rev_streak[p] += 1;
                if rev_streak[p] >= 10 {
                    has_10_rev = true;
                }
            } else {
                rev_streak[p] = 0;
            }
            if !prev.half && !mv.half && prev.source == mv.source && prev.target == mv.target {
                metrics.identical_full_repeats += 1;
            }
            if prev.target != mv.source {
                metrics.tile_jumps += 1;
            }
            // 4-tick square cycle: A->B, B->C, C->D, D->A with 4 distinct tiles
            if let (Some(m2), Some(m1), Some(m0)) =
                (prev_moves[p][2], prev_moves[p][1], prev_moves[p][0])
                && m2.target == m1.source
                && m1.target == m0.source
                && m0.target == mv.source
                && mv.target == m2.source
                && m2.source != m1.source
                && m1.source != m0.source
                && m0.source != mv.source
                && m2.source != m0.source
                && m1.source != mv.source
            {
                metrics.square_4cycles += 1;
                has_4cycle = true;
            }
        }
        prev_moves[p][3] = prev_moves[p][2];
        prev_moves[p][2] = prev_moves[p][1];
        prev_moves[p][1] = prev_moves[p][0];
        prev_moves[p][0] = Some(mv);
    }
    if has_10_rev {
        metrics.games_with_10_reversals += 1;
    }
    if has_4cycle {
        metrics.games_with_square_4cycle += 1;
    }
    if let Some(winner) = game.winner {
        let loser = 1 - winner;
        metrics.losing_seats += 1;
        if let Some(t_exit) = last_home_full_exit[loser] {
            let gap = game.end_tick.saturating_sub(t_exit);
            if gap <= 5 {
                metrics.home_abandon_last5 += 1;
            }
            if gap <= 10 {
                metrics.home_abandon_last10 += 1;
            }
        }
    }

    // Track per-player total army & land incrementally for O(1) Observer city-inference updates.
    let mut total_army = [1_i64, 1_i64];
    let mut total_land = [1_i64, 1_i64];
    let mut prev_army = total_army;
    let mut prev_land = total_land;
    let mut inferred_cities = [0.0_f32, 0.0_f32];
    let mut owned_cities = [0_i64, 0_i64];

    let mut move_cursor = 0_usize;
    let mut game_missed_kill = false;
    let mut game_city_caps = 0_u32;
    let mut game_gen_atk_fail = false;

    for tick in 0..game.end_tick {
        let tick_start = move_cursor;
        while move_cursor < game.moves.len() && game.moves[move_cursor].tick <= tick {
            move_cursor += 1;
        }
        let orders = &game.moves[tick_start..move_cursor];

        // Check missed 1-step adjacent lethal general kill BEFORE executing moves.
        let mut ord_by_p: [Option<RawMove>; 2] = [None, None];
        for &o in orders {
            let p = usize::from(o.player);
            if p < 2 && ord_by_p[p].is_none() {
                ord_by_p[p] = Some(o);
            }
        }
        for (p, ord_p) in ord_by_p.iter().enumerate() {
            let opp = 1 - p;
            let eg = gens[opp];
            let opp_i8 = i8::try_from(opp).expect("2 players");
            let p_i8 = i8::try_from(p).expect("2 players");
            if scratch.owner[eg] == opp_i8 {
                let best_margin = neighbors_4(eg, width, height)
                    .into_iter()
                    .flatten()
                    .filter(|&nb| scratch.owner[nb] == p_i8)
                    .map(|nb| (scratch.army[nb] - 1) - scratch.army[eg])
                    .max()
                    .unwrap_or(-999);
                if best_margin > 0 {
                    let did_kill = ord_p.is_some_and(|op| {
                        usize::from(op.target) == eg
                            && !op.half
                            && scratch.army[usize::from(op.source)] - 1 > scratch.army[eg]
                    });
                    if !did_kill {
                        metrics.missed_adj_gen_kill += 1;
                        if tick % 2 == 1 {
                            metrics.missed_adj_gen_kill_odd += 1;
                            if best_margin == 1 || (tick % 50 == 49 && best_margin <= 2) {
                                metrics.missed_adj_gen_kill_off_by_one += 1;
                            }
                        } else {
                            metrics.missed_adj_gen_kill_even += 1;
                        }
                        if best_margin >= 2 && !(tick % 50 == 49 && best_margin == 2) {
                            metrics.missed_adj_gen_kill_margin_ge2 += 1;
                        }
                        if !game_missed_kill {
                            game_missed_kill = true;
                            metrics.missed_adj_gen_kill_games += 1;
                        }
                    }
                }
            }
        }

        // Execute moves in recorded order, matching shuai-sim::turn::Game::execute including
        // mutual general capture (swap_land) and full capture (halved victim land).
        let mut game_over = false;
        let is_mutual_gen_swap = orders.len() == 2 && {
            let a = orders[0];
            let b = orders[1];
            let pa = usize::from(a.player);
            let pb = usize::from(b.player);
            pa < 2 && pb < 2 && pa != pb && {
                let cap = |step: RawMove, ans: RawMove, sp: usize, ap: usize| {
                    let s = usize::from(step.source);
                    let d = usize::from(step.target);
                    let p_i8 = i8::try_from(sp).expect("2 players");
                    let a_i8 = i8::try_from(ap).expect("2 players");
                    if scratch.owner[s] != p_i8
                        || scratch.army[s] < 2
                        || d != gens[ap]
                        || scratch.owner[d] != a_i8
                    {
                        return false;
                    }
                    let moving = if step.half {
                        scratch.army[s] / 2
                    } else {
                        scratch.army[s] - 1
                    };
                    let defending = if usize::from(ans.source) == d {
                        if ans.half {
                            (scratch.army[d] + 1) / 2
                        } else {
                            1
                        }
                    } else {
                        scratch.army[d]
                    };
                    moving > defending
                };
                cap(a, b, pa, pb) && cap(b, a, pb, pa)
            }
        };

        if is_mutual_gen_swap {
            let a = orders[0];
            let b = orders[1];
            let pa = usize::from(a.player);
            let pb = usize::from(b.player);
            let sa = usize::from(a.source);
            let sb = usize::from(b.source);
            let da = usize::from(a.target);
            let db = usize::from(b.target);
            let res_a = if a.half {
                (scratch.army[sa] + 1) / 2
            } else {
                1
            };
            let res_b = if b.half {
                (scratch.army[sb] + 1) / 2
            } else {
                1
            };
            let mov_a = scratch.army[sa] - res_a;
            let mov_b = scratch.army[sb] - res_b;
            let def_a = if sb == da { res_b } else { scratch.army[da] };
            let def_b = if sa == db { res_a } else { scratch.army[db] };
            let surv_a = mov_a - def_a;
            let surv_b = mov_b - def_b;
            metrics.enemy_attacks += 2;
            scratch.army[sa] = res_a;
            scratch.army[sb] = res_b;
            for t in 0..tiles {
                if scratch.owner[t] == 0 {
                    scratch.owner[t] = 1;
                    scratch.army[t] = (scratch.army[t] + 1) / 2;
                } else if scratch.owner[t] == 1 {
                    scratch.owner[t] = 0;
                    scratch.army[t] = (scratch.army[t] + 1) / 2;
                }
            }
            scratch.army[da] = surv_a;
            scratch.army[db] = surv_b;
            gens[pa] = da;
            gens[pb] = db;
            // Recompute incremental totals after land swap.
            total_army = [0, 0];
            total_land = [0, 0];
            owned_cities = [0, 0];
            for t in 0..tiles {
                let own = scratch.owner[t];
                if own == 0 || own == 1 {
                    let idx = usize::try_from(own).expect("0 or 1");
                    total_army[idx] += i64::from(scratch.army[t]);
                    total_land[idx] += 1;
                    if scratch.is_city[t] {
                        owned_cities[idx] += 1;
                    }
                }
            }
        } else {
            for &order in orders {
                let player = usize::from(order.player);
                if player >= 2 {
                    continue;
                }
                let p_i8 = i8::try_from(player).expect("2 players");
                let opp = 1 - player;
                let opp_i8 = i8::try_from(opp).expect("2 players");
                let src = usize::from(order.source);
                let dst = usize::from(order.target);
                if scratch.owner[src] != p_i8 || scratch.army[src] < 2 || scratch.owner[dst] == -2 {
                    continue;
                }
                let moving = if order.half {
                    scratch.army[src] / 2
                } else {
                    scratch.army[src] - 1
                };
                if moving < 1 {
                    continue;
                }
                if tick >= 200 {
                    metrics.midlate_moves += 1;
                    if moving == 1 {
                        metrics.trickle_moves += 1;
                        if scratch.owner[dst] == p_i8 {
                            metrics.trickle_to_own += 1;
                        } else if scratch.owner[dst] == -1 {
                            metrics.trickle_to_empty += 1;
                        } else {
                            metrics.trickle_to_enemy += 1;
                        }
                    }
                }

                scratch.army[src] -= moving;
                if scratch.owner[dst] == p_i8 {
                    scratch.army[dst] += moving;
                } else if scratch.owner[dst] == -1 && scratch.is_city[dst] {
                    metrics.neutral_city_attacks += 1;
                    let def = scratch.army[dst];
                    if moving > def {
                        scratch.owner[dst] = p_i8;
                        scratch.army[dst] = moving - def;
                        total_army[player] -= i64::from(def);
                        total_land[player] += 1;
                        owned_cities[player] += 1;
                        metrics.neutral_city_captured += 1;
                        game_city_caps += 1;
                    } else {
                        scratch.army[dst] -= moving;
                        total_army[player] -= i64::from(moving);
                        metrics.neutral_city_failed += 1;
                        metrics.neutral_city_failed_army_lost += u64::try_from(moving).unwrap_or(0);
                    }
                } else if scratch.owner[dst] == opp_i8 {
                    metrics.enemy_attacks += 1;
                    let def = scratch.army[dst];
                    if moving > def {
                        scratch.owner[dst] = p_i8;
                        scratch.army[dst] = moving - def;
                        total_army[player] -= i64::from(def);
                        total_army[opp] -= i64::from(def);
                        total_land[player] += 1;
                        total_land[opp] -= 1;
                        if scratch.is_city[dst] {
                            owned_cities[player] += 1;
                            owned_cities[opp] -= 1;
                        }
                        if dst == gens[opp] {
                            // Transfer victim's land at halved army and convert victim general to city.
                            for t in 0..tiles {
                                if scratch.owner[t] == opp_i8 {
                                    scratch.owner[t] = p_i8;
                                    scratch.army[t] = (scratch.army[t] + 1) / 2;
                                }
                            }
                            if !scratch.is_city[dst] {
                                scratch.is_city[dst] = true;
                                scratch.cities.push(dst);
                            }
                            total_army = [0, 0];
                            total_land = [0, 0];
                            owned_cities = [0, 0];
                            for t in 0..tiles {
                                let own = scratch.owner[t];
                                if own == 0 || own == 1 {
                                    let idx = usize::try_from(own).expect("0 or 1");
                                    total_army[idx] += i64::from(scratch.army[t]);
                                    total_land[idx] += 1;
                                    if scratch.is_city[t] {
                                        owned_cities[idx] += 1;
                                    }
                                }
                            }
                            game_over = true;
                            break;
                        }
                    } else {
                        scratch.army[dst] -= moving;
                        total_army[player] -= i64::from(moving);
                        total_army[opp] -= i64::from(moving);
                        metrics.enemy_attacks_failed += 1;
                        metrics.enemy_attacks_failed_army_lost +=
                            u64::try_from(moving).unwrap_or(0);
                        if dst == gens[opp] {
                            metrics.general_attack_failed_count += 1;
                            if !game_gen_atk_fail {
                                game_gen_atk_fail = true;
                                metrics.general_attack_failed_games += 1;
                            }
                        }
                    }
                } else if scratch.owner[dst] == -1 {
                    let def = scratch.army[dst];
                    if moving > def {
                        scratch.owner[dst] = p_i8;
                        scratch.army[dst] = moving - def;
                        total_army[player] -= i64::from(def);
                        total_land[player] += 1;
                    } else {
                        scratch.army[dst] -= moving;
                        total_army[player] -= i64::from(moving);
                    }
                }
            }
        }

        let next_tick = tick + 1;
        if next_tick % 2 == 0 {
            for (p, &g) in gens.iter().enumerate() {
                if (!game_over || game.winner == Some(p))
                    && scratch.owner[g] == i8::try_from(p).expect("2 players")
                {
                    scratch.army[g] += 1;
                    total_army[p] += 1;
                }
            }
            for &c in &scratch.cities {
                let own = scratch.owner[c];
                if own == 0 || own == 1 {
                    scratch.army[c] += 1;
                    total_army[usize::try_from(own).expect("0 or 1")] += 1;
                }
            }
        }
        if next_tick % 50 == 0 {
            for t in 0..tiles {
                let own = scratch.owner[t];
                if own == 0 || own == 1 {
                    scratch.army[t] += 1;
                }
            }
            total_army[0] += total_land[0];
            total_army[1] += total_land[1];
        }
        if game_over {
            break;
        }

        // Exact current Observer::inferred_enemy_cities tracking (matches observer.rs:144-171).
        if next_tick > 0 && next_tick % 2 == 0 && next_tick % 50 != 0 {
            for (p, inferred) in inferred_cities.iter_mut().enumerate() {
                let opp = 1 - p;
                let delta = total_army[opp] - prev_army[opp];
                let land_delta = total_land[opp] - prev_land[opp];
                if (0..=1).contains(&land_delta) && (1..=32).contains(&delta) {
                    let observed = (delta - 1) as f32;
                    let alpha = if observed >= *inferred { 0.50 } else { 0.12 };
                    *inferred = (1.0 - alpha) * *inferred + alpha * observed;
                }
            }
        }
        // Lower-bound by cities visible or remembered under opponent control (matches observer.rs).
        for (ci, &c) in scratch.cities.iter().enumerate() {
            let own = scratch.owner[c];
            for p in 0..2 {
                let p_i8 = i8::try_from(p).expect("2 players");
                let opp_i8 = i8::try_from(1 - p).expect("2 players");
                if is_visible_to(c, width, height, p_i8, &scratch.owner) {
                    scratch.known_city_owner[p][ci] = own;
                } else if scratch.known_city_owner[p][ci] == p_i8 {
                    // Own land is never fogged, so losing visibility means the opponent took it.
                    scratch.known_city_owner[p][ci] = opp_i8;
                }
            }
        }
        for p in 0..2 {
            let opp_i8 = i8::try_from(1 - p).expect("2 players");
            let vis_enemy = scratch.known_city_owner[p]
                .iter()
                .filter(|&&o| o == opp_i8)
                .count() as f32;
            if vis_enemy > inferred_cities[p] {
                inferred_cities[p] = vis_enemy;
            }
        }
        scratch.last_inferred_cities = inferred_cities;
        prev_army = total_army;
        prev_land = total_land;

        if next_tick == 50 {
            for p in 0..2 {
                let land = u64::try_from(total_land[p]).unwrap_or(0);
                let army = u64::try_from(total_army[p]).unwrap_or(0);
                if is_verus {
                    metrics.verus_land50_sum += land;
                    metrics.verus_army50_sum += army;
                    metrics.verus_open_seats += 1;
                } else {
                    metrics.nonverus_land50_sum += land;
                    metrics.nonverus_army50_sum += army;
                    metrics.nonverus_open_seats += 1;
                }
            }
        }

        if next_tick == 300 {
            for p in 0..2 {
                let p_i8 = i8::try_from(p).expect("2 players");
                metrics.cities_owned_at_300_sum += u64::try_from(owned_cities[p]).unwrap_or(0);
                metrics.cities_owned_at_300_seats += 1;
                let max_s = (0..tiles)
                    .filter(|&t| scratch.owner[t] == p_i8 && t != gens[p])
                    .map(|t| (scratch.army[t] - 1).max(0))
                    .max()
                    .unwrap_or(0);
                if total_army[p] > 0 {
                    metrics.max_stack_ratio_at_300_sum += f64::from(max_s) / total_army[p] as f64;
                    metrics.max_stack_ratio_at_300_seats += 1;
                }
            }
        }

        if matches!(next_tick, 200 | 400 | 600) {
            for (p, &inferred) in inferred_cities.iter().enumerate() {
                let opp = 1 - p;
                let true_c = owned_cities[opp] as f64;
                let err = f64::from(inferred) - true_c;
                metrics.obs_city_samples += 1;
                metrics.obs_city_abs_err_sum += err.abs();
                metrics.obs_city_signed_err_sum += err;
                if err.abs() >= 1.5 {
                    metrics.obs_city_large_err += 1;
                }
            }
        }
    }

    if game_city_caps == 0 {
        metrics.zero_city_capture_games += 1;
    }
    for &cities in &owned_cities {
        metrics.cities_owned_at_end_sum += u64::try_from(cities).unwrap_or(0);
        metrics.cities_owned_at_end_seats += 1;
    }
    if let [Some(p0), Some(p1)] = game.players
        && (total_army[0] != p0.final_army
            || total_land[0] != i64::from(p0.final_land)
            || total_army[1] != p1.final_army
            || total_land[1] != i64::from(p1.final_land))
    {
        metrics.sim_mismatches += 1;
    }
}

fn neighbors_4(tile: usize, w: usize, h: usize) -> [Option<usize>; 4] {
    let r = tile / w;
    let c = tile % w;
    [
        (r > 0).then(|| tile - w),
        (r + 1 < h).then(|| tile + w),
        (c > 0).then(|| tile - 1),
        (c + 1 < w).then(|| tile + 1),
    ]
}

fn is_visible_to(tile: usize, w: usize, h: usize, player: i8, owner: &[i8]) -> bool {
    let r = tile / w;
    let c = tile % w;
    let r0 = r.saturating_sub(1);
    let r1 = (r + 1).min(h - 1);
    let c0 = c.saturating_sub(1);
    let c1 = (c + 1).min(w - 1);
    for rr in r0..=r1 {
        let base = rr * w;
        for cc in c0..=c1 {
            if owner[base + cc] == player {
                return true;
            }
        }
    }
    false
}

fn audit_run(
    root: &Path,
    min_round: usize,
    max_round: usize,
    tier: Option<&str>,
) -> Result<Metrics, Box<dyn Error>> {
    let rounds_dir = root.join("rounds");
    let mut dirs: Vec<(usize, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&rounds_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        if let Ok(round_id) = entry.file_name().to_string_lossy().parse::<usize>()
            && (min_round..=max_round).contains(&round_id)
        {
            dirs.push((round_id, entry.path()));
        }
    }
    dirs.sort_unstable_by_key(|&(id, _)| id);

    let per_round: Result<Vec<Metrics>, String> = dirs
        .par_iter()
        .map(|(_, path)| audit_round(path, tier).map_err(|e| format!("{}: {e}", path.display())))
        .collect();
    let per_round = per_round?;

    let mut total = Metrics::default();
    for part in per_round {
        total += part;
    }
    Ok(total)
}

#[expect(clippy::cast_precision_loss, reason = "display ratios for report")]
fn pct(num: u64, den: u64) -> f64 {
    if den == 0 {
        0.0
    } else {
        100.0 * num as f64 / den as f64
    }
}

#[expect(clippy::cast_precision_loss, reason = "display averages for report")]
fn avg_u64(sum: u64, den: u64) -> f64 {
    if den == 0 {
        0.0
    } else {
        sum as f64 / den as f64
    }
}

#[expect(clippy::cast_precision_loss, reason = "display averages for report")]
fn avg_f64(sum: f64, den: u64) -> f64 {
    if den == 0 { 0.0 } else { sum / den as f64 }
}

#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "display ratios for the flat audit summary table"
)]
fn summary_rows(m: &Metrics) -> Vec<(&'static str, f64, &'static str)> {
    vec![
        ("rounds", m.rounds as f64, ""),
        ("games", m.games as f64, ""),
        (
            "timeout_pct",
            pct(m.truncated_games as u64, m.games as u64),
            "%",
        ),
        (
            "mean_played_ticks",
            avg_u64(m.total_played_ticks, m.games as u64),
            "",
        ),
        (
            "p0_win_pct",
            pct(m.p0_wins as u64, (m.p0_wins + m.p1_wins) as u64),
            "%",
        ),
        (
            "never_saw_enemy_pct",
            pct(m.never_saw_enemy_seats as u64, m.seats as u64),
            "%",
        ),
        (
            "never_saw_general_pct",
            pct(m.never_saw_general_seats as u64, m.seats as u64),
            "%",
        ),
        (
            "first_sighter_win_pct",
            pct(m.first_sighter_wins as u64, m.both_saw_general_games as u64),
            "%",
        ),
        (
            "winner_sight_to_atk_ticks",
            avg_u64(
                m.winner_sight_to_attack_ticks,
                m.winner_sight_to_attack_count,
            ),
            "",
        ),
        (
            "neutral_city_fail_pct",
            pct(m.neutral_city_failed, m.neutral_city_attacks),
            "%",
        ),
        (
            "neutral_city_army_wasted",
            m.neutral_city_failed_army_lost as f64,
            "",
        ),
        (
            "zero_city_capture_pct",
            pct(m.zero_city_capture_games as u64, m.games as u64),
            "%",
        ),
        (
            "cities_at_300",
            avg_u64(m.cities_owned_at_300_sum, m.cities_owned_at_300_seats),
            "",
        ),
        (
            "cities_at_end",
            avg_u64(m.cities_owned_at_end_sum, m.cities_owned_at_end_seats),
            "",
        ),
        (
            "enemy_atk_fail_pct",
            pct(m.enemy_attacks_failed, m.enemy_attacks),
            "%",
        ),
        (
            "gen_atk_fail_games_pct",
            pct(m.general_attack_failed_games as u64, m.games as u64),
            "%",
        ),
        ("missed_adj_gen_kill_cnt", m.missed_adj_gen_kill as f64, ""),
        (
            "missed_adj_gen_kill_games_pct",
            pct(m.missed_adj_gen_kill_games as u64, m.games as u64),
            "%",
        ),
        (
            "missed_adj_odd_offby1_cnt",
            m.missed_adj_gen_kill_off_by_one as f64,
            "",
        ),
        (
            "max_stack_ratio_at_300_pct",
            100.0 * avg_f64(m.max_stack_ratio_at_300_sum, m.max_stack_ratio_at_300_seats),
            "%",
        ),
        (
            "verus_land_at_50",
            avg_u64(m.verus_land50_sum, m.verus_open_seats),
            "",
        ),
        (
            "nonverus_land_at_50",
            avg_u64(m.nonverus_land50_sum, m.nonverus_open_seats),
            "",
        ),
        (
            "trickle_midlate_pct",
            pct(m.trickle_moves, m.midlate_moves),
            "%",
        ),
        (
            "edge_reversal_pct",
            pct(m.edge_reversals, m.consecutive_move_pairs),
            "%",
        ),
        (
            "games_10plus_rev_pct",
            pct(m.games_with_10_reversals as u64, m.games as u64),
            "%",
        ),
        (
            "square_4cycle_games_pct",
            pct(m.games_with_square_4cycle as u64, m.games as u64),
            "%",
        ),
        (
            "tile_jump_pct",
            pct(m.tile_jumps, m.consecutive_move_pairs),
            "%",
        ),
        (
            "home_abandon_last5_pct",
            pct(m.home_abandon_last5 as u64, m.losing_seats as u64),
            "%",
        ),
        (
            "home_abandon_last10_pct",
            pct(m.home_abandon_last10 as u64, m.losing_seats as u64),
            "%",
        ),
        (
            "obs_city_mae",
            avg_f64(m.obs_city_abs_err_sum, m.obs_city_samples),
            "",
        ),
        (
            "obs_city_bias",
            avg_f64(m.obs_city_signed_err_sum, m.obs_city_samples),
            "",
        ),
        (
            "obs_city_err_ge1_5_pct",
            pct(m.obs_city_large_err, m.obs_city_samples),
            "%",
        ),
        (
            "bypass_post50_pct",
            pct(m.decisions_post50_bypass, m.decisions_post50),
            "%",
        ),
        (
            "subopt_q_pct",
            pct(m.decisions_subopt_q, m.decisions_searched),
            "%",
        ),
        (
            "subopt_big_q_pct",
            pct(m.decisions_big_q_subopt, m.decisions_big_q),
            "%",
        ),
        (
            "zero_adv_tie_pct",
            pct(m.decisions_zero_adv, m.decisions_searched),
            "%",
        ),
        ("avg_grad_norm", avg_f64(m.grad_norm_sum, m.updates), ""),
        (
            "grad_clipped_05_pct",
            pct(m.grad_clipped_05, m.updates),
            "%",
        ),
        (
            "avg_played_s",
            avg_f64(m.played_s_sum, m.rounds as u64),
            "s",
        ),
        (
            "avg_learned_s",
            avg_f64(m.learned_s_sum, m.rounds as u64),
            "s",
        ),
        ("sim_mismatches", m.sim_mismatches as f64, ""),
    ]
}

fn print_single(path: &Path, m: &Metrics, elapsed_s: f64) {
    println!(
        "# Replay Audit: {} ({} rounds, {} games, {} moves in {:.3} s)",
        path.display(),
        m.rounds,
        m.games,
        m.total_moves,
        elapsed_s
    );
    println!("| Metric | Value |");
    println!("| --- | ---: |");
    for (name, val, unit) in summary_rows(m) {
        if unit.is_empty() && val.fract() == 0.0 && val.abs() >= 10.0 {
            println!("| `{name}` | {val:.0} |");
        } else {
            println!("| `{name}` | {val:.2}{unit} |");
        }
    }
}

fn print_diff(cand_path: &Path, cand: &Metrics, base_path: &Path, base: &Metrics, elapsed_s: f64) {
    println!(
        "# Replay Audit Diff ({:.3} s): {} vs {}",
        elapsed_s,
        cand_path.display(),
        base_path.display()
    );
    println!("| Metric | Candidate | Baseline | Delta |");
    println!("| --- | ---: | ---: | ---: |");
    for ((name, c_val, unit), (_, b_val, _)) in
        summary_rows(cand).into_iter().zip(summary_rows(base))
    {
        let d = c_val - b_val;
        println!("| `{name}` | {c_val:.2}{unit} | {b_val:.2}{unit} | {d:+.2}{unit} |");
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    if let Some(threads) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()?;
    }

    let t0 = Instant::now();
    let primary = audit_run(
        &args.primary,
        args.min_round,
        args.max_round,
        args.tier.as_deref(),
    )?;
    let baseline = match &args.baseline {
        Some(path) => Some(audit_run(
            path,
            args.min_round,
            args.max_round,
            args.tier.as_deref(),
        )?),
        None => None,
    };
    let elapsed_s = t0.elapsed().as_secs_f64();

    if args.json {
        #[derive(Serialize)]
        struct JsonOut<'a> {
            elapsed_s: f64,
            primary: &'a Metrics,
            baseline: Option<&'a Metrics>,
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&JsonOut {
                elapsed_s,
                primary: &primary,
                baseline: baseline.as_ref(),
            })?
        );
    } else if let (Some(base_path), Some(base)) = (&args.baseline, &baseline) {
        print_diff(&args.primary, &primary, base_path, base, elapsed_s);
    } else {
        print_single(&args.primary, &primary, elapsed_s);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use shuai_net::{Frame, Observer};
    use shuai_sim::prelude::{Attack, Game, Terrain, random_map};

    fn meta_from_game(setup: Setup, game: &Game) -> GameMeta {
        let scores = game.scores();
        let mut players: [Option<PlayerRow>; 2] = [None, None];
        for s in scores {
            if s.player < 2 {
                players[s.player] = Some(PlayerRow {
                    contact: None,
                    sighting: None,
                    general_attack: None,
                    final_army: s.army,
                    final_land: s.land,
                });
            }
        }
        let moves = game
            .moves()
            .iter()
            .map(|m| RawMove {
                tick: m.turn,
                player: u8::try_from(m.player).expect("2 players"),
                source: u16::try_from(m.start).expect("tile fits u16"),
                target: u16::try_from(m.end).expect("tile fits u16"),
                half: m.half,
            })
            .collect();
        GameMeta {
            warmup_ticks: 0,
            end_tick: game.turn(),
            winner: game.winning_team().map(|t| usize::from(t - 1)),
            setup: Some(setup),
            moves,
            players,
        }
    }

    #[test]
    fn replay_matches_game_and_observer_on_played_matches() {
        let mut rng = fastrand::Rng::with_seed(2026);
        for seed in 10_u64..14 {
            let setup = random_map(&[1, 2], seed);
            let mut game = Game::new(&setup).expect("valid map");
            let mut observers = [
                Observer::new(&game.view(0, false), Frame::new(setup.grid).expect("frame"))
                    .expect("observer 0"),
                Observer::new(&game.view(1, false), Frame::new(setup.grid).expect("frame"))
                    .expect("observer 1"),
            ];
            let mut obs_inferred_end = [0.0_f32; 2];

            for _ in 0..220 {
                if game.winning_team().is_some() {
                    break;
                }
                for (seat, obs) in observers.iter_mut().enumerate() {
                    let view = game.view(seat, false);
                    let me = Terrain::Player(u8::try_from(seat).expect("2 seats"));
                    let mut choices = Vec::new();
                    for tile in 0..view.grid.size() {
                        if view.terrain[tile] == me && view.armies[tile] >= 2 {
                            for nb in view.grid.neighbors(tile) {
                                if view.terrain[nb] != Terrain::Mountain {
                                    choices.push((tile, nb));
                                }
                            }
                        }
                    }
                    if choices.is_empty() {
                        obs.moved(None);
                    } else {
                        let pick = usize::try_from(
                            rng.u32(..u32::try_from(choices.len()).expect("fits u32")),
                        )
                        .expect("fits usize");
                        let (start, end) = choices[pick];
                        let half = rng.u8(..5) == 0;
                        let atk = Attack { start, end, half };
                        game.push_attack(seat, atk, i64::from(game.turn()));
                        obs.moved(Some(atk));
                    }
                }
                game.tick();
                if game.winning_team().is_none() {
                    for (seat, obs) in observers.iter_mut().enumerate() {
                        let v = game.view(seat, false);
                        obs.update(&v);
                        obs_inferred_end[seat] = obs.inferred_enemy_cities();
                    }
                }
            }

            let meta = meta_from_game(setup.clone(), &game);
            let mut metrics = Metrics::default();
            let mut scratch = ReplayScratch::default();
            replay_one(&meta, &mut metrics, &mut scratch);

            assert_eq!(metrics.sim_mismatches, 0, "seed {seed} mismatch");
            let full = game.view(0, true);
            for tile in 0..full.grid.size() {
                let expected_owner = match full.terrain[tile] {
                    Terrain::Player(p) => i8::try_from(p).expect("fits i8"),
                    Terrain::Mountain => -2,
                    _ => -1,
                };
                assert_eq!(
                    scratch.owner[tile], expected_owner,
                    "seed {seed} tile {tile} owner mismatch"
                );
                assert_eq!(
                    scratch.army[tile], full.armies[tile],
                    "seed {seed} tile {tile} army mismatch"
                );
            }
            if game.winning_team().is_none() {
                for seat in 0..2 {
                    assert!(
                        (scratch.last_inferred_cities[seat] - obs_inferred_end[seat]).abs() < 1e-5,
                        "seed {seed} seat {seat} inferred_cities: replay={} obs={}",
                        scratch.last_inferred_cities[seat],
                        obs_inferred_end[seat]
                    );
                }
            }
        }
    }

    #[test]
    fn replay_matches_game_on_mutual_general_capture_swap_land() {
        // 2x3 grid: A at 0, B at 1, extra land below so mutual capture halves & swaps everything.
        let setup: Setup = "A B .\n. . .".parse().expect("valid setup");
        let mut game = Game::new(&setup).expect("valid game");

        // Grow armies on both generals for 10 ticks, then claim an adjacent tile each, then grow.
        for _ in 0..10 {
            game.tick();
        }
        game.push_attack(
            0,
            Attack {
                start: 0,
                end: 3,
                half: true,
            },
            0,
        );
        game.push_attack(
            1,
            Attack {
                start: 1,
                end: 4,
                half: true,
            },
            0,
        );
        game.tick();
        for _ in 0..10 {
            game.tick();
        }

        // Both generals now have > 4 armies and attack each other's general simultaneously.
        game.push_attack(
            0,
            Attack {
                start: 0,
                end: 1,
                half: false,
            },
            1,
        );
        game.push_attack(
            1,
            Attack {
                start: 1,
                end: 0,
                half: false,
            },
            1,
        );
        game.tick();
        // Run a few more ticks after swap to verify general positions and growth stayed aligned.
        for _ in 0..6 {
            game.tick();
        }
        assert!(
            game.winning_team().is_none(),
            "mutual capture keeps playing"
        );

        let meta = meta_from_game(setup, &game);
        let mut metrics = Metrics::default();
        let mut scratch = ReplayScratch::default();
        replay_one(&meta, &mut metrics, &mut scratch);

        assert_eq!(metrics.sim_mismatches, 0);
        let full = game.view(0, true);
        for tile in 0..full.grid.size() {
            let expected_owner = match full.terrain[tile] {
                Terrain::Player(p) => i8::try_from(p).expect("fits i8"),
                Terrain::Mountain => -2,
                _ => -1,
            };
            assert_eq!(scratch.owner[tile], expected_owner, "tile {tile} owner");
            assert_eq!(scratch.army[tile], full.armies[tile], "tile {tile} army");
        }
    }
}
