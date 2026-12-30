//! Trains the Shuai network.
//!
//! ```text
//! shuai-train start <seed> <rounds> [first model]
//! shuai-train resume <run-id>
//! shuai-train export-replay <game.json> <output.gior>
//! shuai-train ppo <seed> <output> <rounds> [first model]
//! shuai-train rollout <model> <seed> <pairs> [settings] [settings of the opponent] [its model]
//! shuai-train trial <width | depth | games> <model> <seed> <games> <positions of each player>
//! shuai-train styles <model> <its rival> <seed> <maps> <style> <style of the rival>
//! shuai-train serve <model> <address> [settings]
//! shuai-train positions scan <replay folder> <output.csv> <ticks between rows>
//! shuai-train positions pool <maps.json> <replay folder> <model> <output.json> <seed> <positions per replay> <games per position> [maps to avoid...]
//! shuai-train positions score <positions.json> <model> <baseline> <repeats> <seed>
//! shuai-train positions trade <positions.json> <model> <games per plan> <seed>
//! ```
//!
//! `SHUAI_PYTHON` is the command that runs Python with TTNN.

#![expect(clippy::cast_precision_loss, reason = "the counts are small")]

mod bf16;
mod curriculum;
mod device;
mod dream;
mod loss;
mod managed;
mod positions;
mod ppo;
mod recording;
mod rollout;
mod seat;
mod sparse;
mod study;

use std::error::Error;
use std::fs;
use std::path::Path;

use fastrand::Rng;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use shuai_net::{Network, Shape};

const BASELINE_SHAPE: Shape = Shape {
    width: 256,
    layers: 6,
    heads: 8,
    hidden: 768,
    dynamics: 0,
    spatial: false,
};

fn configured_shape() -> Result<Shape, Box<dyn Error>> {
    let spatial = matches!(
        std::env::var("SHUAI_ARCH").ok().as_deref(),
        Some("geovit" | "spatial")
    );
    let Ok(spec) = std::env::var("SHUAI_SHAPE") else {
        return Ok(Shape {
            spatial,
            ..BASELINE_SHAPE
        });
    };
    let mut shape = match spec.as_str() {
        "baseline" | "base" => BASELINE_SHAPE,
        "medium" | "med" => Shape {
            width: 192,
            layers: 4,
            heads: 6,
            hidden: 576,
            dynamics: 0,
            spatial: false,
        },
        "small" => Shape {
            width: 128,
            layers: 6,
            heads: 4,
            hidden: 384,
            dynamics: 0,
            spatial: false,
        },
        "tiny" => Shape {
            width: 128,
            layers: 4,
            heads: 4,
            hidden: 384,
            dynamics: 0,
            spatial: false,
        },
        custom => {
            let nums: Result<Vec<usize>, _> = custom.split(',').map(str::parse).collect();
            let nums = nums?;
            let (&[width, layers, heads, hidden], &[dynamics]) = (match nums.split_at_checked(4) {
                Some((base, [])) => (base, &[0][..]),
                Some(parts) => parts,
                None => (&[][..], &[][..]),
            }) else {
                return Err(
                    "SHUAI_SHAPE must be baseline|medium|small|tiny or W,L,H,D[,dynamics]".into(),
                );
            };
            Shape {
                width,
                layers,
                heads,
                hidden,
                dynamics,
                spatial: false,
            }
        }
    };
    shape.spatial = spatial;
    if !shape.width.is_multiple_of(32)
        || !shape.hidden.is_multiple_of(32)
        || shape.width != shape.heads * 32
    {
        return Err(
            "TT shapes require width == heads * 32 and width, hidden multiples of 32".into(),
        );
    }
    if shape.spatial && !shape.hidden.is_multiple_of(192) {
        return Err("GeoViT on TT requires hidden divisible by 192 (6 * 32)".into());
    }
    Ok(shape)
}

fn main() -> Result<(), Box<dyn Error>> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if matches!(
        arguments.first().map(String::as_str),
        Some("start" | "resume")
    ) {
        return managed::launch(&arguments);
    }
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let python = std::env::var("SHUAI_PYTHON").unwrap_or_else(|_| {
        let bundled = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.pixi/envs/tt/bin/python");
        if bundled.is_file() {
            bundled.display().to_string()
        } else {
            "python".to_owned()
        }
    });
    match arguments.as_slice() {
        ["export-replay", input, output] => {
            use std::io::Write;
            let (replay, end) = shuai_sim::prelude::Replay::from_self_play(&fs::read(input)?)?;
            if end > replay.finish().turn() {
                eprintln!("Keep the JSON to preserve trailing waits through tick {end}.");
            }
            fs::File::create_new(output)?.write_all(&replay.encode())?;
            Ok(())
        }
        ["ppo", seed, output, rounds, rest @ ..] => {
            let mut rng = Rng::with_seed(seed.parse()?);
            let (first, origin) = initial(rest.first().copied(), &mut rng)?;
            let first = match std::env::var("SHUAI_DYNAMICS") {
                Ok(layers) if first.shape().dynamics == 0 => {
                    first.with_dynamics(layers.parse()?, &mut rng)
                }
                _ => first,
            };
            ppo::train(
                &python,
                &first,
                Path::new(output),
                rounds.parse()?,
                rng,
                &origin,
            )
        }
        ["rollout", weights, seed, pairs, settings @ ..] => {
            let [first, second] =
                [0, 1].map(|side| shuai_search::Settings::parse(settings.get(side).unwrap_or(&"")));
            let rival = settings.get(2).map(|path| load_answers(path)).transpose()?;
            rollout::measure(
                &python,
                &load_answers(weights)?,
                seed.parse()?,
                pairs.parse()?,
                [first?, second?],
                rival.as_ref(),
            )
        }
        ["trial", question, weights, seed, games, positions] => rollout::try_selectors(
            &python,
            &load_answers(weights)?,
            seed.parse()?,
            games.parse()?,
            positions.parse()?,
            question,
        ),
        ["styles", weights, rival, seed, maps, own, other] => rollout::styles(
            &python,
            [&load_answers(weights)?, &load_answers(rival)?],
            seed.parse()?,
            maps.parse()?,
            [
                shuai_search::Style::parse(own)?,
                shuai_search::Style::parse(other)?,
            ],
        ),
        ["serve", weights, address, settings @ ..] => rollout::serve(
            &python,
            &load_answers(weights)?,
            address,
            shuai_search::Settings::parse(settings.first().unwrap_or(&""))?,
        ),
        ["positions", rest @ ..] => positions_command(&python, rest),
        _ => Err(
            "use start, resume, export-replay, ppo, rollout, trial, styles, serve or positions"
                .into(),
        ),
    }
}

/// Builds and scores pools of recorded positions.
fn positions_command(python: &str, arguments: &[&str]) -> Result<(), Box<dyn Error>> {
    match arguments {
        ["scan", folder, output, every] => {
            positions::scan(Path::new(folder), Path::new(output), every.parse()?)
        }
        [
            "pool",
            maps,
            folder,
            weights,
            output,
            seed,
            each,
            games,
            avoided @ ..,
        ] => positions::collect(
            Path::new(maps),
            avoided,
            Path::new(folder),
            python,
            &load_answers(weights)?,
            Path::new(output),
            &positions::Wanted {
                seed: seed.parse()?,
                each: each.parse()?,
                games: games.parse()?,
            },
        ),
        ["score", pool, weights, baseline, repeats, seed] => positions::score(
            python,
            &positions::load(Path::new(pool))?,
            [&load_answers(weights)?, &load_answers(baseline)?],
            repeats.parse()?,
            seed.parse()?,
        ),
        ["trade", pool, weights, games, seed] => positions::trade(
            python,
            &positions::load(Path::new(pool))?,
            &load_answers(weights)?,
            games.parse()?,
            seed.parse()?,
        ),
        _ => Err("use positions scan, pool, score or trade".into()),
    }
}

/// Loads what a search needs. It moves the real game forward, so it never imagines.
fn load_answers(path: &str) -> Result<Network, Box<dyn Error>> {
    Ok(load(path)?.without_dynamics())
}

fn load(path: &str) -> Result<Network, Box<dyn Error>> {
    let path = if Path::new(path).is_file() {
        Path::new(path).to_owned()
    } else {
        shuai_store::models::resolve(&shuai_store::directory().map_err(|e| e.to_string())?, path)
            .map_err(|e| e.to_string())?
    };
    Ok(Network::decode(&fs::read(path)?)?)
}

fn initial(path: Option<&str>, rng: &mut Rng) -> Result<(Network, Value), Box<dyn Error>> {
    let seed = rng.get_seed();
    let (first, parent) = if let Some(path) = path {
        let data = fs::read(
            shuai_store::models::freeze(
                &shuai_store::directory().map_err(|e| e.to_string())?,
                Path::new(path),
            )
            .map_err(|e| e.to_string())?,
        )?;
        (
            Network::decode(&data)?,
            Some(format!("{:x}", Sha256::digest(&data))),
        )
    } else {
        (Network::random(configured_shape()?, rng), None)
    };
    let args: Vec<_> = std::env::args().skip(1).collect();
    let resume = std::env::var_os("SHUAI_RESUME")
        .map(|path| -> std::io::Result<String> {
            let mut hash = Sha256::new();
            std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
            Ok(format!("{:x}", hash.finalize()))
        })
        .transpose()?;
    let session = getrandom::u64().map_err(std::io::Error::other)?;
    let origin = json!({
        "kind": "training",
        "seed": seed,
        "arguments": args,
        "initial_sha256": parent,
        "resume_sha256": resume,
        "export_session": format!("{session:016x}"),
        "trainer_sha256": format!("{:x}", Sha256::digest(fs::read(std::env::current_exe()?)?)),
        "record": std::env::var("SHUAI_RECORD").ok(),
        "ppo": std::env::var("SHUAI_PPO").ok(),
    });
    Ok((first, origin))
}

fn save(
    output: &Path,
    shape: Shape,
    schema: shuai_net::ObservationSchema,
    weights: &[f32],
    origin: Value,
    retain: bool,
) -> Result<(), Box<dyn Error>> {
    let data = Network::new(shape, weights.to_vec())
        .with_schema(schema)
        .encode();
    let root = shuai_store::directory().map_err(|e| e.to_string())?;
    if retain {
        shuai_store::models::publish(&root, output, &data, origin, true)
            .map_err(|e| e.to_string())?;
    } else {
        shuai_store::models::rolling(&root, output, &data).map_err(|e| e.to_string())?;
    }
    Ok(())
}
