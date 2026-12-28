//! Writes a network in the [IR format] of OpenVINO, which needs no other tools to convert it.
//!
//! [IR format]: https://docs.openvino.ai/2026/documentation/openvino-ir-format.html

use std::fmt::Write;

use shuai_net::{INPUTS, Network, Shape, TOKENS};

/// What the network adds to the mean square of a token before the root.
const EPSILON: f32 = 1e-6;
/// OpenVINO reads constants in place, so they start where vector instructions can load them.
const ALIGNMENT: usize = 64;

/// The graph as XML, and the numbers that it refers to.
pub struct Model {
    pub graph: String,
    pub numbers: Vec<u8>,
}

/// The output of an operation.
#[derive(Clone, Copy)]
struct Value {
    layer: usize,
    port: usize,
}

#[derive(Default)]
struct Writer {
    layers: String,
    edges: String,
    numbers: Vec<u8>,
    count: usize,
}

impl Writer {
    /// Adds an operation with `outputs`, and returns the first of them.
    fn layer(
        &mut self,
        operation: &str,
        attributes: &str,
        inputs: &[Value],
        outputs: usize,
        precision: &str,
    ) -> Value {
        let layer = self.count;
        self.count += 1;
        let mut text = format!(
            r#"<layer id="{layer}" name="{operation}{layer}" type="{operation}" version="opset1">"#
        );
        let _ = write!(text, "<data {attributes}/>");
        if !inputs.is_empty() {
            text.push_str("<input>");
            for (port, input) in inputs.iter().enumerate() {
                let _ = write!(text, r#"<port id="{port}"/>"#);
                let _ = write!(
                    self.edges,
                    r#"<edge from-layer="{}" from-port="{}" to-layer="{layer}" to-port="{port}"/>"#,
                    input.layer, input.port
                );
            }
            text.push_str("</input>");
        }
        if outputs > 0 {
            text.push_str("<output>");
            for port in inputs.len()..inputs.len() + outputs {
                let _ = write!(text, r#"<port id="{port}" precision="{precision}"/>"#);
            }
            text.push_str("</output>");
        }
        text.push_str("</layer>");
        self.layers.push_str(&text);
        Value {
            layer,
            port: inputs.len(),
        }
    }

    fn operation(&mut self, operation: &str, attributes: &str, inputs: &[Value]) -> Value {
        self.layer(operation, attributes, inputs, 1, "FP32")
    }

    fn constant(&mut self, kind: &str, shape: &[usize], bytes: impl Iterator<Item = u8>) -> Value {
        let offset = self.numbers.len().next_multiple_of(ALIGNMENT);
        self.numbers.resize(offset, 0);
        self.numbers.extend(bytes);
        let size = self.numbers.len() - offset;
        let shape = join(shape);
        let attributes =
            format!(r#"element_type="{kind}" shape="{shape}" offset="{offset}" size="{size}""#);
        let precision = if kind == "f32" { "FP32" } else { "I64" };
        self.layer("Const", &attributes, &[], 1, precision)
    }

    fn floats(&mut self, shape: &[usize], numbers: &[f32]) -> Value {
        let bytes = numbers.iter().flat_map(|number| number.to_le_bytes());
        self.constant("f32", shape, bytes)
    }

    fn integers(&mut self, numbers: &[i64]) -> Value {
        let bytes = numbers.iter().flat_map(|number| number.to_le_bytes());
        self.constant("i64", &[numbers.len()], bytes)
    }

    fn multiply(&mut self, left: Value, right: Value, transposes_right: bool) -> Value {
        let attributes = format!(r#"transpose_a="false" transpose_b="{transposes_right}""#);
        self.operation("MatMul", &attributes, &[left, right])
    }

    fn each(&mut self, operation: &str, left: Value, right: Value) -> Value {
        self.operation(operation, r#"auto_broadcast="numpy""#, &[left, right])
    }

    fn reshape(&mut self, value: Value, shape: &[usize]) -> Value {
        let shape: Vec<i64> = shape.iter().map(|&size| signed(size)).collect();
        let shape = self.integers(&shape);
        self.operation("Reshape", r#"special_zero="false""#, &[value, shape])
    }

    fn transpose(&mut self, value: Value, order: &[i64]) -> Value {
        let order = self.integers(order);
        self.operation("Transpose", "", &[value, order])
    }

    /// Divides each token by its root mean square.
    fn normalize(&mut self, value: Value) -> Value {
        let square = self.each("Multiply", value, value);
        let axis = self.integers(&[-1]);
        let mean = self.operation("ReduceMean", r#"keep_dims="true""#, &[square, axis]);
        let epsilon = self.floats(&[], &[EPSILON]);
        let sum = self.each("Add", mean, epsilon);
        let root = self.operation("Sqrt", "", &[sum]);
        self.each("Divide", value, root)
    }
}

fn join(shape: &[usize]) -> String {
    let sizes: Vec<String> = shape.iter().map(ToString::to_string).collect();
    sizes.join(",")
}

fn signed(size: usize) -> i64 {
    i64::try_from(size).expect("a network is small")
}

/// Writes the network for exactly `boards` 24x24 boards at once.
///
/// A fixed size lets the plugins plan their memory and kernels once.
#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "an attention head has few numbers and IR construction stays together"
)]
pub fn write(network: &Network, boards: usize) -> Model {
    let Shape {
        width,
        layers,
        heads,
        hidden,
        spatial,
        ..
    } = network.shape();
    let head = width / heads;
    let mut writer = Writer::default();
    let mut rest = network.weights();
    let mut matrices = network.shape().matrices().into_iter();
    let mut matrix = |writer: &mut Writer, expected: &str| {
        let (name, rows, columns) = matrices.next().expect("the shape lists every matrix");
        assert!(name.ends_with(expected), "{name} is not {expected}");
        let (numbers, others) = rest.split_at(rows * columns);
        rest = others;
        writer.floats(&[rows, columns], numbers)
    };
    let shape = join(&[boards, TOKENS, INPUTS]);
    let parameter = format!(r#"shape="{shape}" element_type="f32""#);
    let inputs = writer.operation("Parameter", &parameter, &[]);
    let embed = matrix(&mut writer, "embed");
    let embedded = writer.multiply(inputs, embed, false);
    let mut tokens = if spatial {
        embedded
    } else {
        let place = matrix(&mut writer, "place");
        writer.each("Add", embedded, place)
    };
    let shift_matrix = spatial.then(|| {
        // 6-group `[I, I, N, S, W, E]` 64x64 shift matrices matching `shift5_2d_into`.
        let mut data = vec![0.0_f32; 6 * TOKENS * TOKENS];
        for r in 0..8_usize {
            for c in 0..8_usize {
                let dst = r * 8 + c;
                data[dst * TOKENS + dst] = 1.0;
                data[TOKENS * TOKENS + dst * TOKENS + dst] = 1.0;
                if r > 0 {
                    data[2 * TOKENS * TOKENS + dst * TOKENS + ((r - 1) * 8 + c)] = 1.0;
                }
                if r + 1 < 8 {
                    data[3 * TOKENS * TOKENS + dst * TOKENS + ((r + 1) * 8 + c)] = 1.0;
                }
                if c > 0 {
                    data[4 * TOKENS * TOKENS + dst * TOKENS + (r * 8 + c - 1)] = 1.0;
                }
                if c + 1 < 8 {
                    data[5 * TOKENS * TOKENS + dst * TOKENS + (r * 8 + c + 1)] = 1.0;
                }
            }
        }
        writer.floats(&[1, 6, TOKENS, TOKENS], &data)
    });
    for _ in 0..layers {
        let [attend, join, widen, narrow] =
            ["attend", "join", "widen", "narrow"].map(|name| matrix(&mut writer, name));
        let normal = writer.normalize(tokens);
        let mixed = writer.multiply(normal, attend, false);
        let mixed = writer.reshape(mixed, &[boards, TOKENS, 3, heads, head]);
        let mixed = writer.transpose(mixed, &[2, 0, 3, 1, 4]);
        let axis = writer.constant("i64", &[], 0_i64.to_le_bytes().into_iter());
        let split = writer.layer("Split", r#"num_splits="3""#, &[mixed, axis], 3, "FP32");
        let [query, key, value] = [0, 1, 2].map(|part| {
            let part = Value {
                port: split.port + part,
                ..split
            };
            writer.reshape(part, &[boards, heads, TOKENS, head])
        });
        let scores = writer.multiply(query, key, true);
        let scale = writer.floats(&[], &[1.0 / (head as f32).sqrt()]);
        let scores = writer.each("Multiply", scores, scale);
        let shares = writer.operation("SoftMax", r#"axis="3""#, &[scores]);
        let attended = writer.multiply(shares, value, false);
        let attended = writer.transpose(attended, &[0, 2, 1, 3]);
        let attended = writer.reshape(attended, &[boards, TOKENS, width]);
        let attended = writer.multiply(attended, join, false);
        tokens = writer.each("Add", tokens, attended);
        let normal = writer.normalize(tokens);
        let wide = writer.multiply(normal, widen, false);
        let wide = writer.operation("ReLU", "", &[wide]);
        let wide = if let Some(shift) = shift_matrix {
            let group = hidden / 6;
            let reshaped = writer.reshape(wide, &[boards, TOKENS, 6, group]);
            let transposed = writer.transpose(reshaped, &[0, 2, 1, 3]);
            let shifted = writer.multiply(shift, transposed, false);
            let back = writer.transpose(shifted, &[0, 2, 1, 3]);
            writer.reshape(back, &[boards, TOKENS, hidden])
        } else {
            wide
        };
        let narrow = writer.multiply(wide, narrow, false);
        tokens = writer.each("Add", tokens, narrow);
    }
    let normal = writer.normalize(tokens);
    let answer = matrix(&mut writer, "answer");
    let answers = writer.multiply(normal, answer, false);
    writer.layer("Result", "", &[answers], 0, "FP32");
    let Writer {
        layers,
        edges,
        numbers,
        ..
    } = writer;
    Model {
        graph: format!(
            r#"<?xml version="1.0"?><net name="shuai" version="11"><layers>{layers}</layers><edges>{edges}</edges></net>"#
        ),
        numbers,
    }
}
