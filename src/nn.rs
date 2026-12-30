//! Neural-network layers and the reference weight-file container.
//!
//! The implementation follows `docs/spec/nn-layers.md`.  In particular, the
//! int8 matrix is kept in its blocked representation; no dense float copy of
//! an int8 network is made while evaluating it.

use core::fmt;

/// Size of one record header in a weight file.
pub const WEIGHT_HEADER_SIZE: usize = 64;

/// An error in a weight file or in a network description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NnError {
    /// The input ended in the middle of a record or its payload.
    CutShort,
    /// The record header has an unsupported array type.
    UnsupportedType(u32),
    /// A record has a non-positive data size.
    NonPositiveDataSize,
    /// The stored size is smaller than the data size.
    StoredTooSmall,
    /// A record name is not zero terminated.
    UnterminatedName,
    /// A record payload extends beyond the supplied file.
    PayloadTooLong,
    /// A required array is not present.
    MissingArray(String),
    /// An array has the wrong element type.
    WrongType(String),
    /// An array has the wrong number of elements.
    WrongSize(String),
    /// An int8 layer has dimensions incompatible with its block layout.
    BadBlockLayout,
    /// A sparse index array is malformed.
    BadSparseIndices,
    /// A layer received an input of the wrong size.
    BadInputSize,
    /// A state has the wrong size.
    BadStateSize,
}

impl fmt::Display for NnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NnError::CutShort => write!(f, "weight file ends in a record header"),
            NnError::UnsupportedType(t) => write!(f, "unsupported weight array type {t}"),
            NnError::NonPositiveDataSize => write!(f, "weight array has no data"),
            NnError::StoredTooSmall => write!(f, "stored weight size is smaller than data size"),
            NnError::UnterminatedName => write!(f, "weight array name is not terminated"),
            NnError::PayloadTooLong => write!(f, "weight array payload is cut short"),
            NnError::MissingArray(n) => write!(f, "missing weight array {n}"),
            NnError::WrongType(n) => write!(f, "weight array {n} has the wrong type"),
            NnError::WrongSize(n) => write!(f, "weight array {n} has the wrong size"),
            NnError::BadBlockLayout => write!(f, "invalid int8 block layout"),
            NnError::BadSparseIndices => write!(f, "invalid sparse int8 indices"),
            NnError::BadInputSize => write!(f, "neural layer input has the wrong size"),
            NnError::BadStateSize => write!(f, "recurrent state has the wrong size"),
        }
    }
}

impl std::error::Error for NnError {}

/// The three array representations supported by the weight container.
#[derive(Clone, Debug, PartialEq)]
pub enum WeightData {
    /// Native little-endian float32 values.
    Float32(Vec<f32>),
    /// Native little-endian signed 32-bit values (used for sparse indices).
    Int32(Vec<i32>),
    /// Signed 8-bit values.
    Int8(Vec<i8>),
}

/// One named array in a weight file.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightRecord {
    /// Zero-terminated record name, without the terminator.
    pub name: String,
    /// Numeric representation of the record payload.
    pub data: WeightData,
}

/// A parsed collection of named weight arrays.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WeightFile {
    records: Vec<WeightRecord>,
}

impl WeightFile {
    /// Parse a binary weight file.
    ///
    /// Header integers and floating-point payloads are decoded as little
    /// endian, which is the representation used by the reference format in
    /// practice.  As specified, the magic and version fields are not used as
    /// validation checks.
    pub fn parse(bytes: &[u8]) -> Result<Self, NnError> {
        let mut records = Vec::new();
        let mut pos = 0usize;
        while pos < bytes.len() {
            if bytes.len() - pos < WEIGHT_HEADER_SIZE {
                return Err(NnError::CutShort);
            }
            let header = &bytes[pos..pos + WEIGHT_HEADER_SIZE];
            let kind = read_u32(header, 8)?;
            let data_size = read_u32(header, 12)? as usize;
            let stored_size = read_u32(header, 16)? as usize;
            if data_size == 0 {
                return Err(NnError::NonPositiveDataSize);
            }
            if stored_size < data_size {
                return Err(NnError::StoredTooSmall);
            }
            let name_bytes = &header[20..64];
            let terminator = name_bytes
                .iter()
                .position(|&b| b == 0)
                .ok_or(NnError::UnterminatedName)?;
            let name = core::str::from_utf8(&name_bytes[..terminator])
                .map_err(|_| NnError::UnterminatedName)?
                .to_owned();
            let payload_start = pos + WEIGHT_HEADER_SIZE;
            let payload_end = payload_start
                .checked_add(stored_size)
                .ok_or(NnError::PayloadTooLong)?;
            if payload_end > bytes.len() {
                return Err(NnError::PayloadTooLong);
            }
            let payload = &bytes[payload_start..payload_start + data_size];
            let data = match kind {
                0 => {
                    if data_size % 4 != 0 {
                        return Err(NnError::WrongSize(name));
                    }
                    WeightData::Float32(
                        payload
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            .collect(),
                    )
                }
                1 => {
                    if data_size % 4 != 0 {
                        return Err(NnError::WrongSize(name));
                    }
                    WeightData::Int32(
                        payload
                            .chunks_exact(4)
                            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            .collect(),
                    )
                }
                3 => WeightData::Int8(payload.iter().map(|&b| b as i8).collect()),
                other => return Err(NnError::UnsupportedType(other)),
            };
            records.push(WeightRecord { name, data });
            pos = payload_end;
        }
        Ok(Self { records })
    }

    /// Iterate over all records in file order.
    pub fn records(&self) -> impl Iterator<Item = &WeightRecord> {
        self.records.iter()
    }

    /// Find a record by its exact name.
    pub fn get(&self, name: &str) -> Option<&WeightRecord> {
        self.records.iter().find(|r| r.name == name)
    }

    /// Return a float32 array, or a descriptive error.
    pub fn floats(&self, name: &str) -> Result<&[f32], NnError> {
        match self.get(name).map(|r| &r.data) {
            Some(WeightData::Float32(v)) => Ok(v),
            Some(_) => Err(NnError::WrongType(name.to_owned())),
            None => Err(NnError::MissingArray(name.to_owned())),
        }
    }

    /// Return a signed 8-bit array, or a descriptive error.
    pub fn int8s(&self, name: &str) -> Result<&[i8], NnError> {
        match self.get(name).map(|r| &r.data) {
            Some(WeightData::Int8(v)) => Ok(v),
            Some(_) => Err(NnError::WrongType(name.to_owned())),
            None => Err(NnError::MissingArray(name.to_owned())),
        }
    }

    /// Return an integer index array (int32 or int8 is accepted).
    pub fn indices(&self, name: &str) -> Result<Vec<i32>, NnError> {
        match self.get(name).map(|r| &r.data) {
            Some(WeightData::Int32(v)) => Ok(v.clone()),
            Some(WeightData::Int8(v)) => Ok(v.iter().map(|&x| x as i32).collect()),
            Some(_) => Err(NnError::WrongType(name.to_owned())),
            None => Err(NnError::MissingArray(name.to_owned())),
        }
    }

    /// Return an optional float32 bias array (zero when absent).
    pub fn optional_bias(&self, name: &str, outputs: usize) -> Result<Vec<f32>, NnError> {
        let array_name = format!("{name}_bias");
        if self.get(&array_name).is_none() {
            return Ok(vec![0.0; outputs]);
        }
        let values = self.floats(&array_name)?;
        if values.len() != outputs {
            return Err(NnError::WrongSize(array_name));
        }
        Ok(values.to_vec())
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, NnError> {
    let b = bytes.get(offset..offset + 4).ok_or(NnError::CutShort)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Activation applied by a dense or composite layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// No activation.
    Linear,
    /// The polynomial approximation from the specification.
    Tanh,
    /// `0.5 + 0.5*tanh(x/2)`.
    Sigmoid,
}

/// Evaluate the specified tanh polynomial.
pub fn tanh_approx(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    let numerator = x * (952.52801514 + 96.39235687 * x2 + 0.60863042 * x4);
    let denominator = 952.72399902 + 413.36801147 * x2 + 11.88600922 * x4;
    (numerator / denominator).clamp(-1.0, 1.0)
}

/// Evaluate the specified sigmoid approximation.
pub fn sigmoid_approx(x: f32) -> f32 {
    0.5 + 0.5 * tanh_approx(x * 0.5)
}

/// Apply an activation to one value.
pub fn activate(x: f32, activation: Activation) -> f32 {
    match activation {
        Activation::Linear => x,
        Activation::Tanh => tanh_approx(x),
        Activation::Sigmoid => sigmoid_approx(x),
    }
}

/// Weight storage for a linear layer.
#[derive(Clone, Debug, PartialEq)]
pub enum LinearWeights {
    /// Float matrix in weight-file order: `weight[i * outputs + n]` is W[n][i].
    Float(Vec<f32>),
    /// Blocked signed bytes and one scale per output.
    Int8 {
        /// Blocked weights; see the specification for the block ordering.
        weights: Vec<i8>,
        /// Output scale factors.
        scale: Vec<f32>,
        /// For each output group, the first input of each stored block.
        sparse: Option<Vec<Vec<usize>>>,
    },
}

/// A fully connected linear layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Linear {
    /// Number of inputs.
    pub inputs: usize,
    /// Number of outputs.
    pub outputs: usize,
    /// Bias values, or zeros when the model omits a bias.
    pub bias: Vec<f32>,
    /// Matrix representation.
    pub weights: LinearWeights,
}

impl Linear {
    /// Construct a float layer from weights in the file's W[n][i] order
    /// (`weights[i * outputs + n]`).
    pub fn from_float(
        inputs: usize,
        outputs: usize,
        weights: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self, NnError> {
        if weights.len()
            != inputs
                .checked_mul(outputs)
                .ok_or(NnError::WrongSize("weights".into()))?
            || bias.len() != outputs
        {
            return Err(NnError::WrongSize("float layer".into()));
        }
        Ok(Self {
            inputs,
            outputs,
            bias,
            weights: LinearWeights::Float(weights),
        })
    }

    /// Construct a float layer from logical row-major weights
    /// (`weights[n * inputs + i]`).
    pub fn from_float_row_major(
        inputs: usize,
        outputs: usize,
        weights: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self, NnError> {
        if weights.len()
            != inputs
                .checked_mul(outputs)
                .ok_or(NnError::WrongSize("weights".into()))?
            || bias.len() != outputs
        {
            return Err(NnError::WrongSize("float layer".into()));
        }
        let mut file_order = vec![0.0; weights.len()];
        for n in 0..outputs {
            for i in 0..inputs {
                file_order[i * outputs + n] = weights[n * inputs + i];
            }
        }
        Self::from_float(inputs, outputs, file_order, bias)
    }

    /// Construct an int8 layer.  `sparse` contains input positions for each
    /// output group; `None` denotes a dense blocked matrix.
    pub fn from_int8(
        inputs: usize,
        outputs: usize,
        weights: Vec<i8>,
        scale: Vec<f32>,
        bias: Vec<f32>,
        sparse: Option<Vec<Vec<usize>>>,
    ) -> Result<Self, NnError> {
        if inputs == 0 || outputs == 0 || inputs % 4 != 0 || outputs % 8 != 0 {
            return Err(NnError::BadBlockLayout);
        }
        if scale.len() != outputs || bias.len() != outputs {
            return Err(NnError::WrongSize("int8 layer".into()));
        }
        let input_groups = inputs / 4;
        let output_groups = outputs / 8;
        let expected = match &sparse {
            None => inputs.checked_mul(outputs).ok_or(NnError::BadBlockLayout)?,
            Some(groups) => {
                if groups.len() != output_groups {
                    return Err(NnError::BadSparseIndices);
                }
                let mut blocks = 0usize;
                for group in groups {
                    if group.len() > input_groups
                        || group.iter().any(|&p| p % 4 != 0 || p >= inputs)
                    {
                        return Err(NnError::BadSparseIndices);
                    }
                    blocks = blocks
                        .checked_add(group.len())
                        .ok_or(NnError::BadSparseIndices)?;
                }
                blocks.checked_mul(32).ok_or(NnError::BadSparseIndices)?
            }
        };
        if weights.len() != expected {
            return Err(NnError::WrongSize("int8 weights".into()));
        }
        Ok(Self {
            inputs,
            outputs,
            bias,
            weights: LinearWeights::Int8 {
                weights,
                scale,
                sparse,
            },
        })
    }

    /// Load `<name>_weights_float` and optional `<name>_bias`.
    pub fn float_from_file(
        file: &WeightFile,
        name: &str,
        inputs: usize,
        outputs: usize,
    ) -> Result<Self, NnError> {
        let array_name = format!("{name}_weights_float");
        let weights = file.floats(&array_name)?;
        if weights.len() != inputs * outputs {
            return Err(NnError::WrongSize(array_name));
        }
        Self::from_float(
            inputs,
            outputs,
            weights.to_vec(),
            file.optional_bias(name, outputs)?,
        )
    }

    /// Load `<name>_weights_int8`, `<name>_scale`, optional sparse indices and
    /// optional bias.
    pub fn int8_from_file(
        file: &WeightFile,
        name: &str,
        inputs: usize,
        outputs: usize,
    ) -> Result<Self, NnError> {
        if inputs == 0 || outputs == 0 || inputs % 4 != 0 || outputs % 8 != 0 {
            return Err(NnError::BadBlockLayout);
        }
        let weights_name = format!("{name}_weights_int8");
        let scale_name = format!("{name}_scale");
        let weights = file.int8s(&weights_name)?.to_vec();
        let scale = file.floats(&scale_name)?;
        if scale.len() != outputs {
            return Err(NnError::WrongSize(scale_name));
        }
        let index_name = format!("{name}_weights_idx");
        let sparse = if file.get(&index_name).is_some() {
            let indices = file.indices(&index_name)?;
            Some(parse_sparse_indices(&indices, inputs, outputs)?)
        } else {
            None
        };
        Self::from_int8(
            inputs,
            outputs,
            weights,
            scale.to_vec(),
            file.optional_bias(name, outputs)?,
            sparse,
        )
    }

    /// Evaluate the linear layer.
    pub fn run(&self, input: &[f32]) -> Result<Vec<f32>, NnError> {
        if input.len() != self.inputs {
            return Err(NnError::BadInputSize);
        }
        let mut output = self.bias.clone();
        match &self.weights {
            LinearWeights::Float(w) => {
                for n in 0..self.outputs {
                    let mut sum = 0.0f32;
                    for i in 0..self.inputs {
                        sum += w[i * self.outputs + n] * input[i];
                    }
                    output[n] += sum;
                }
            }
            LinearWeights::Int8 {
                weights,
                scale,
                sparse,
            } => {
                let mut quantized = vec![0i32; self.inputs];
                for (i, &x) in input.iter().enumerate() {
                    quantized[i] = (0.5 + 127.0 * x).floor() as i32;
                }
                match sparse {
                    None => {
                        let input_groups = self.inputs / 4;
                        for og in 0..self.outputs / 8 {
                            for ig in 0..input_groups {
                                let block = og * input_groups + ig;
                                for r in 0..8 {
                                    let n = og * 8 + r;
                                    let mut sum = 0i32;
                                    for c in 0..4 {
                                        let i = ig * 4 + c;
                                        sum +=
                                            weights[block * 32 + 4 * r + c] as i32 * quantized[i];
                                    }
                                    output[n] += scale[n] * sum as f32;
                                }
                            }
                        }
                    }
                    Some(groups) => {
                        let mut block = 0usize;
                        for (og, positions) in groups.iter().enumerate() {
                            for &first_input in positions {
                                let ig = first_input / 4;
                                for r in 0..8 {
                                    let n = og * 8 + r;
                                    let mut sum = 0i32;
                                    for c in 0..4 {
                                        let i = first_input + c;
                                        sum +=
                                            weights[block * 32 + 4 * r + c] as i32 * quantized[i];
                                    }
                                    output[n] += scale[n] * sum as f32;
                                }
                                block += 1;
                                let _ = ig;
                            }
                        }
                    }
                }
            }
        }
        Ok(output)
    }
}

fn parse_sparse_indices(
    indices: &[i32],
    inputs: usize,
    outputs: usize,
) -> Result<Vec<Vec<usize>>, NnError> {
    if inputs == 0 || outputs == 0 || inputs % 4 != 0 || outputs % 8 != 0 {
        return Err(NnError::BadBlockLayout);
    }
    let output_groups = outputs / 8;
    let input_groups = inputs / 4;
    let mut at = 0usize;
    let mut result = Vec::with_capacity(output_groups);
    for _ in 0..output_groups {
        let count = *indices.get(at).ok_or(NnError::BadSparseIndices)?;
        at += 1;
        if count < 0 || count as usize > input_groups {
            return Err(NnError::BadSparseIndices);
        }
        let count = count as usize;
        if indices.len() - at < count {
            return Err(NnError::BadSparseIndices);
        }
        let mut group = Vec::with_capacity(count);
        for &position in &indices[at..at + count] {
            if position < 0 || position as usize % 4 != 0 || position as usize >= inputs {
                return Err(NnError::BadSparseIndices);
            }
            group.push(position as usize);
        }
        at += count;
        result.push(group);
    }
    if at != indices.len() {
        return Err(NnError::BadSparseIndices);
    }
    Ok(result)
}

/// A linear layer followed by an activation.
#[derive(Clone, Debug, PartialEq)]
pub struct Dense {
    /// Linear part.
    pub linear: Linear,
    /// Activation after the linear part.
    pub activation: Activation,
}

impl Dense {
    /// Construct a dense layer.
    pub fn new(linear: Linear, activation: Activation) -> Self {
        Self { linear, activation }
    }

    /// Evaluate the dense layer.
    pub fn run(&self, input: &[f32]) -> Result<Vec<f32>, NnError> {
        Ok(self
            .linear
            .run(input)?
            .into_iter()
            .map(|x| activate(x, self.activation))
            .collect())
    }

    /// Load a dense layer from a weight file.
    pub fn from_file(
        file: &WeightFile,
        name: &str,
        inputs: usize,
        outputs: usize,
        activation: Activation,
        int8: bool,
    ) -> Result<Self, NnError> {
        let linear = if int8 {
            Linear::int8_from_file(file, name, inputs, outputs)?
        } else {
            Linear::float_from_file(file, name, inputs, outputs)?
        };
        Ok(Self::new(linear, activation))
    }
}

/// Evaluate a gated unit: `input * sigmoid(linear(input))`.
pub fn gated_unit(linear: &Linear, input: &[f32]) -> Result<Vec<f32>, NnError> {
    if linear.inputs != linear.outputs || input.len() != linear.inputs {
        return Err(NnError::BadInputSize);
    }
    let gated = linear.run(input)?;
    Ok(input
        .iter()
        .zip(gated)
        .map(|(&x, g)| x * sigmoid_approx(g))
        .collect())
}

/// A convolution over time.  The memory contains earlier input vectors and
/// the current vector is appended as the newest one.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvolutionTime {
    /// Dense layer applied to the concatenated history and current input.
    pub dense: Dense,
    /// Number of earlier vectors retained.
    pub history_len: usize,
    /// Earlier vectors, oldest first.
    pub memory: Vec<Vec<f32>>,
}

impl ConvolutionTime {
    /// Construct a convolution with zero-filled history.
    pub fn new(dense: Dense, history_len: usize, input_size: usize) -> Self {
        Self {
            dense,
            history_len,
            memory: vec![vec![0.0; input_size]; history_len],
        }
    }

    /// Evaluate one new input vector and update the time memory.
    pub fn run(&mut self, input: &[f32]) -> Result<Vec<f32>, NnError> {
        if self.memory.len() != self.history_len {
            self.memory = vec![vec![0.0; input.len()]; self.history_len];
        }
        let mut combined = Vec::with_capacity(self.dense.linear.inputs);
        for old in &self.memory {
            combined.extend_from_slice(old);
        }
        combined.extend_from_slice(input);
        let result = self.dense.run(&combined)?;
        if self.history_len > 0 {
            self.memory.remove(0);
            self.memory.push(input.to_vec());
        }
        Ok(result)
    }

    /// Clear all time memory to zero.
    pub fn clear(&mut self, input_size: usize) {
        self.memory = vec![vec![0.0; input_size]; self.history_len];
    }
}

/// A recurrent unit with the gating specified in section 3.
#[derive(Clone, Debug, PartialEq)]
pub struct RecurrentUnit {
    /// Number of cells.
    pub cells: usize,
    /// Input-to-state linear layer (3N outputs).
    pub input: Linear,
    /// State-to-state linear layer (3N outputs).
    pub recurrent: Linear,
}

impl RecurrentUnit {
    /// Construct a recurrent unit.
    pub fn new(cells: usize, input: Linear, recurrent: Linear) -> Result<Self, NnError> {
        if cells == 0
            || input.outputs != 3 * cells
            || recurrent.outputs != 3 * cells
            || input.inputs == 0
            || recurrent.inputs != cells
        {
            return Err(NnError::BadBlockLayout);
        }
        Ok(Self {
            cells,
            input,
            recurrent,
        })
    }

    /// Run one step with an explicit state.
    pub fn run(&self, input: &[f32], state: &[f32]) -> Result<Vec<f32>, NnError> {
        if state.len() != self.cells {
            return Err(NnError::BadStateSize);
        }
        let a = self.input.run(input)?;
        let r = self.recurrent.run(state)?;
        let n = self.cells;
        let mut next = vec![0.0; n];
        for i in 0..n {
            let z = sigmoid_approx(a[i] + r[i]);
            let g = sigmoid_approx(a[n + i] + r[n + i]);
            let c = tanh_approx(a[2 * n + i] + g * r[2 * n + i]);
            next[i] = z * state[i] + (1.0 - z) * c;
        }
        Ok(next)
    }
}

/// A small helper for models whose float arrays use the pitch network's
/// singular `_weight_float` suffix.
pub fn float_array_with_suffix(
    file: &WeightFile,
    name: &str,
    suffix: &str,
) -> Result<Vec<f32>, NnError> {
    let array_name = format!("{name}_{suffix}");
    Ok(file.floats(&array_name)?.to_vec())
}
