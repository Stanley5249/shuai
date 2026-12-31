//! Reads and writes the files of networks, and names their sizes.

use std::error::Error;
use std::fs;
use std::path::Path;

use serde_json::Value;
use shuai_net::{Network, ObservationSchema, Shape};

pub const BASELINE: Shape = Shape {
    width: 256,
    layers: 6,
    heads: 8,
    hidden: 768,
    dynamics: 0,
    spatial: false,
};

/// Reads the name of a size, or its width, layers, heads and hidden numbers.
pub fn parse_shape(text: &str) -> Result<Shape, String> {
    let [width, layers, heads, hidden] = match text {
        "baseline" => return Ok(BASELINE),
        "medium" => [192, 4, 6, 576],
        "small" => [128, 6, 4, 384],
        "tiny" => [128, 4, 4, 384],
        custom => (custom.split(','))
            .map(|size| size.parse().ok())
            .collect::<Option<Vec<usize>>>()
            .and_then(|sizes| sizes.try_into().ok())
            .ok_or("use baseline, medium, small, tiny or four numbers such as 128,6,4,384")?,
    };
    if !width.is_multiple_of(32) || !hidden.is_multiple_of(32) || width != heads * 32 {
        return Err("the card needs heads * 32 = width, and a hidden multiple of 32".into());
    }
    Ok(Shape {
        width,
        layers,
        heads,
        hidden,
        ..BASELINE
    })
}

/// Loads a file or an archived model.
fn load(path: &Path) -> Result<Network, Box<dyn Error>> {
    let path = if path.is_file() {
        path.to_owned()
    } else {
        let root = shuai_store::directory().map_err(|e| e.to_string())?;
        shuai_store::models::resolve(&root, &path.to_string_lossy()).map_err(|e| e.to_string())?
    };
    Ok(Network::decode(&fs::read(path)?)?)
}

/// Loads what a search needs. It moves the real game forward, so it never imagines.
pub fn load_answers(path: &Path) -> Result<Network, Box<dyn Error>> {
    Ok(load(path)?.without_dynamics())
}

/// Writes the weights of a run, and archives them if the run should keep them.
pub fn save(
    output: &Path,
    shape: Shape,
    schema: ObservationSchema,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_have_names_or_four_numbers() {
        assert_eq!(parse_shape("small"), parse_shape("128,6,4,384"));
        for bad in ["", "large", "128,6,4", "128,6,4,384,1", "128,6,8,384"] {
            assert!(parse_shape(bad).is_err(), "expected an error for `{bad}`");
        }
    }
}
