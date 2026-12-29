//! Trains the Shuai network.
//!
//! ```text
//! shuai-train start self-play <seed> <rounds>
//! shuai-train start ppo <seed> <rounds> [first weights]
//! shuai-train resume <run-id>
//! shuai-train export-replay <game.json> <output.gior>
//! shuai-train imitate <folder of replays> <output> [minutes] [first weights]
//! shuai-train self-play <seed> <output> <rounds>
//! shuai-train ppo <seed> <output> <rounds> [first weights]
//! shuai-train practice <weights> <output> [minutes]
//! shuai-train compare <first weights> <second weights>
//! shuai-train rollout <weights> <seed> <pairs> [settings] [settings of the opponent] [its weights]
//! shuai-train bank <weights> <seed> <games> <output folder> <settings>
//! shuai-train trial <width | depth | games> <weights> <seed> <games> <positions of each player>
//! shuai-train serve <weights> <address> [settings]
//! ```
//!
//! `SHUAI_PYTHON` is the command that runs Python with TTNN.

#![expect(clippy::cast_precision_loss, reason = "the counts are small")]

mod bf16;
mod compare;
mod curriculum;
mod device;
mod dream;
mod imitation;
mod library;
mod loss;
mod managed;
mod optimizer;
mod ppo;
mod practice;
mod profile;
mod rollout;
mod seat;
mod sparse;

use std::error::Error;
use std::fs;
use std::path::Path;
use std::time::Duration;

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

#[expect(clippy::too_many_lines, reason = "one arm for each command")]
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
    let minutes = |text: Option<&&str>| -> Result<Duration, Box<dyn Error>> {
        let minutes: f32 = text.map_or(Ok(60.0), |text| text.parse())?;
        if !minutes.is_finite() || minutes <= 0.0 {
            return Err("minutes must be a positive finite number".into());
        }
        Ok(Duration::from_secs_f32(60.0 * minutes))
    };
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
        ["imitate", folder, output, rest @ ..] => {
            let (first, origin) = initial(rest.get(1).copied(), &mut Rng::with_seed(0))?;
            let time = minutes(rest.first())?;
            imitation::imitate(&python, &first, Path::new(folder), Path::new(output), time, &origin)
        }
        ["self-play", seed, output, rounds] => {
            let mut rng = Rng::with_seed(seed.parse()?);
            let (first, origin) = initial(None, &mut rng)?;
            practice::practice(
                &python,
                &first,
                Path::new(output),
                practice::Budget::Rounds(rounds.parse()?),
                rng,
                &origin,
            )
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
            ppo::train(&python, &first, Path::new(output), rounds.parse()?, rng, &origin)
        }
        ["practice", first, output, rest @ ..] => {
            let mut rng = Rng::new();
            let (network, origin) = initial(Some(first), &mut rng)?;
            practice::practice(
                &python,
                &network,
                Path::new(output),
                practice::Budget::Time(minutes(rest.first())?),
                rng,
                &origin,
            )
        }
        ["compare", first, second] => compare::compare(&python, first, second),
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
        ["bank", weights, seed, games, folder, settings] => rollout::fill_bank(
            &python,
            &load_answers(weights)?,
            seed.parse()?,
            games.parse()?,
            Path::new(folder),
            settings,
        ),
        ["trial", question, weights, seed, games, positions] => rollout::try_selectors(
            &python,
            &load_answers(weights)?,
            seed.parse()?,
            games.parse()?,
            positions.parse()?,
            question,
        ),
        ["serve", weights, address, settings @ ..] => rollout::serve(
            &python,
            &load_answers(weights)?,
            address,
            shuai_search::Settings::parse(settings.first().unwrap_or(&""))?,
        ),
        _ => Err(
            "use start, resume, export-replay, imitate, self-play, ppo, practice, compare, rollout, bank, trial or serve".into(),
        ),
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
    device::native_optimizer()?;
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
    let resume = if matches!(
        args.first().map(String::as_str),
        Some("ppo" | "self-play" | "practice")
    ) {
        std::env::var_os("SHUAI_RESUME")
            .map(|path| -> std::io::Result<String> {
                let mut hash = Sha256::new();
                std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
                Ok(format!("{:x}", hash.finalize()))
            })
            .transpose()?
    } else {
        None
    };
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
