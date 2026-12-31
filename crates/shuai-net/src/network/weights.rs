use std::collections::HashMap;

use safetensors::{Dtype, SafeTensors, tensor::TensorView};

use super::{INPUTS, Network, NetworkError, ObservationSchema, Shape};

impl Network {
    /// Reads a safetensors file.
    ///
    /// # Errors
    /// Returns an error if the file is damaged or holds something else.
    pub fn decode(file: &[u8]) -> Result<Self, NetworkError> {
        let (_, header) = SafeTensors::read_metadata(file)?;
        let meta = header.metadata().as_ref();
        if let Some(format) = meta.and_then(|fields| fields.get("format"))
            && format != "v2"
        {
            return Err(NetworkError::Incompatible(format!(
                "unsupported format `{format}` (expected `v2`)"
            )));
        }
        if let Some(inputs_str) = meta.and_then(|fields| fields.get("inputs")) {
            let inputs = inputs_str.parse::<usize>().map_err(|_| {
                NetworkError::Incompatible(format!("invalid inputs metadata `{inputs_str}`"))
            })?;
            if inputs != INPUTS {
                return Err(NetworkError::Incompatible(format!(
                    "checkpoint expects {inputs} inputs per token, but this build encodes {INPUTS}"
                )));
            }
        }
        let obs_raw = meta.and_then(|fields| fields.get("obs").map(String::as_str));
        let schema = ObservationSchema::from_metadata(obs_raw).ok_or_else(|| {
            NetworkError::Incompatible(format!(
                "unknown observation schema `{}`",
                obs_raw.unwrap_or("")
            ))
        })?;
        let field = |name: &str| meta?.get(name)?.parse::<usize>().ok();
        let shape = (|| {
            Some(Shape {
                width: field("width")?,
                layers: field("layers")?,
                heads: field("heads")?,
                hidden: field("hidden")?,
                dynamics: field("dynamics").unwrap_or(0),
                spatial: field("spatial").unwrap_or(0) != 0,
            })
        })();
        let shape = shape.ok_or(NetworkError::Shape)?;
        if shape.width == 0
            || shape.heads == 0
            || !shape.width.is_multiple_of(shape.heads)
            || shape.hidden == 0
            || (shape.spatial && !shape.hidden.is_multiple_of(6))
        {
            return Err(NetworkError::Incompatible(format!(
                "invalid shape invariants: {shape:?}"
            )));
        }
        let tensors = SafeTensors::deserialize(file)?;
        let mut weights = Vec::new();
        for (name, rows, columns) in shape.matrices() {
            let tensor = tensors.tensor(&name)?;
            if tensor.dtype() != Dtype::F32 || tensor.shape() != [rows, columns] {
                return Err(NetworkError::Tensor(name));
            }
            let (numbers, _) = tensor.data().as_chunks::<4>();
            let first = weights.len();
            weights.extend(numbers.iter().map(|&bytes| f32::from_le_bytes(bytes)));
            if !weights[first..].iter().all(|weight| weight.is_finite()) {
                return Err(NetworkError::Diverged(name));
            }
        }
        Ok(Self::new(shape, weights).with_schema(schema))
    }

    /// Writes a safetensors file.
    ///
    /// # Panics
    /// Never panics, because the matrices match their own shape.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let Shape {
            width,
            layers,
            heads,
            hidden,
            dynamics,
            spatial,
        } = self.shape;
        let mut header = vec![
            ("format".to_owned(), "v2".to_owned()),
            ("obs".to_owned(), self.schema.as_metadata_str().to_owned()),
            ("inputs".to_owned(), INPUTS.to_string()),
            ("width".to_owned(), width.to_string()),
            ("layers".to_owned(), layers.to_string()),
            ("heads".to_owned(), heads.to_string()),
            ("hidden".to_owned(), hidden.to_string()),
            ("dynamics".to_owned(), dynamics.to_string()),
        ];
        if spatial {
            header.push(("spatial".to_owned(), "1".to_owned()));
        }
        let bytes: Vec<u8> = self.weights.iter().flat_map(|w| w.to_le_bytes()).collect();
        let matrices = self.shape.matrices();
        let tensors: Vec<(String, TensorView<'_>)> = (matrices.iter().zip(&self.ranges))
            .map(|((name, rows, columns), range)| {
                let data = &bytes[4 * range.start..4 * range.end];
                let view = TensorView::new(Dtype::F32, vec![*rows, *columns], data);
                (name.clone(), view.expect("a range covers its matrix"))
            })
            .collect();
        let header_map: HashMap<String, String> = header.into_iter().collect();
        safetensors::serialize(tensors, Some(header_map)).expect("the tensors have valid shapes")
    }
}
