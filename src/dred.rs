//! DRED payload discovery, entropy decoding and feature-network evaluation.
//!
//! DRED is deliberately independent of the neuralPLC weights.  Payload
//! discovery and header/state/latent decoding are available without a model;
//! feature vectors are computed only when a [`DredModel`] is supplied.

use core::fmt;

#[path = "dred_tables.rs"]
mod dred_tables;

use crate::extensions::{parse_extensions, Extension};
use crate::nn::{Activation, Dense, Linear, NnError, RecurrentUnit, WeightFile};
use crate::packet::{frame_duration_2_5ms, parse_packet};
use crate::range::RangeDecoder;
use dred_tables::{LATENT_DECAY, LATENT_P0, LATENT_SCALE, STATE_DECAY, STATE_P0, STATE_SCALE};

/// DRED extension identifier.
pub const DRED_EXTENSION_ID: u8 = 126;
/// DRED prefix in an extension payload.
pub const DRED_PREFIX: [u8; 2] = [0x44, 0x0c];

/// An error in DRED discovery or in request-size arithmetic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DredError {
    /// The Opus packet framing is invalid.
    InvalidPacket,
    /// The extension area is malformed before a usable DRED entry.
    MalformedExtensions,
    /// A sample rate or sample count cannot be represented safely.
    BadSampleRequest,
    /// A neural model could not be constructed or evaluated.
    Network(NnError),
}

impl fmt::Display for DredError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DredError::InvalidPacket => write!(f, "invalid Opus packet"),
            DredError::MalformedExtensions => write!(f, "malformed extension area before DRED"),
            DredError::BadSampleRequest => write!(f, "invalid DRED sample request"),
            DredError::Network(e) => write!(f, "DRED feature network: {e}"),
        }
    }
}

impl std::error::Error for DredError {}

impl From<NnError> for DredError {
    fn from(value: NnError) -> Self {
        DredError::Network(value)
    }
}

/// A discovered DRED extension, including its frame index and payload after
/// the two-byte prefix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DredExtension {
    /// Frame index to which the extension applies.
    pub frame: usize,
    /// Range-coded payload (the `44 0c` prefix is removed).
    pub payload: Vec<u8>,
}

/// Find the first usable DRED entry in an extension area.
///
/// Entries with other ids, other DRED versions, and short DRED entries are
/// ignored.  A malformed area is an error only when no usable entry was
/// found before the malformed entry.
pub fn discover_extension_area(
    area: &[u8],
    num_frames: usize,
) -> Result<Option<DredExtension>, DredError> {
    let parsed = parse_extensions(area, num_frames, None);
    for extension in &parsed.extensions {
        if is_dred(extension) {
            return Ok(Some(DredExtension {
                frame: extension.frame,
                payload: extension.payload[DRED_PREFIX.len()..].to_vec(),
            }));
        }
    }
    if parsed.error.is_some() {
        Err(DredError::MalformedExtensions)
    } else {
        Ok(None)
    }
}

/// Find DRED in a regularly framed Opus packet.
pub fn discover_packet(packet: &[u8]) -> Result<Option<DredExtension>, DredError> {
    let info = parse_packet(packet, false).map_err(|_| DredError::InvalidPacket)?;
    discover_extension_area(info.padding(packet), info.frame_count)
}

/// Find DRED and also return the frame duration in 2.5 ms units.
///
/// This is useful to callers that want to decode the payload without first
/// parsing the packet again.
pub fn discover_packet_with_duration(
    packet: &[u8],
) -> Result<Option<(DredExtension, usize)>, DredError> {
    let info = parse_packet(packet, false).map_err(|_| DredError::InvalidPacket)?;
    let duration = frame_duration_2_5ms(info.config);
    Ok(
        discover_extension_area(info.padding(packet), info.frame_count)?
            .map(|extension| (extension, duration)),
    )
}

fn is_dred(extension: &Extension) -> bool {
    extension.id == DRED_EXTENSION_ID
        && extension.payload.len() > DRED_PREFIX.len()
        && extension.payload[0] == DRED_PREFIX[0]
        && extension.payload[1] == DRED_PREFIX[1]
}

/// One decoded latent vector.  The first 25 values are coefficients and the
/// last value is the computed level value.
#[derive(Clone, Debug, PartialEq)]
pub struct LatentVector {
    /// Twenty-five decoded coefficients followed by the level value.
    pub values: [f32; 26],
}

/// Header, state and latent vectors decoded from one DRED payload.
#[derive(Clone, Debug, PartialEq)]
pub struct DredDecoded {
    /// First quantiser level.
    pub q0: u32,
    /// Level growth selector.
    pub dq: u32,
    /// Extra header displacement.
    pub extra: u32,
    /// Decoded position field.
    pub position: u32,
    /// Highest quantiser level used by latent vectors.
    pub qmax: u32,
    /// Signed displacement in 2.5 ms units.
    pub offset: i64,
    /// Fifty decoded state coefficients.
    pub state: [f32; 50],
    /// Latent vectors, newest first.
    pub latents: Vec<LatentVector>,
    /// Number of whole bits reported by the range decoder.
    pub bits_used: u32,
}

impl DredDecoded {
    /// Number of latent vectors read.
    pub fn latent_count(&self) -> usize {
        self.latents.len()
    }

    /// Compute the available-sample count for a request.
    pub fn available(&self, samples: usize, rate: u32) -> Result<usize, DredError> {
        Ok(sample_counts(self.latent_count(), self.offset, samples, rate)?.0)
    }

    /// Compute the silent-end count for a request.
    pub fn silent_end(&self, samples: usize, rate: u32) -> Result<usize, DredError> {
        Ok(sample_counts(self.latent_count(), self.offset, samples, rate)?.1)
    }

    /// Compute both sample counts.  The request-size validation is shared with
    /// [`sample_counts`].
    pub fn sample_counts(&self, samples: usize, rate: u32) -> Result<(usize, usize), DredError> {
        sample_counts(self.latent_count(), self.offset, samples, rate)
    }
}

/// Decode a DRED payload at a given frame index and frame duration.
///
/// `request_frames` is F, the number of 10 ms feature frames requested by the
/// caller.  It controls only how many latent vectors are eligible to be read;
/// the stopping rule can produce fewer.
pub fn decode_payload(
    payload: &[u8],
    frame_index: usize,
    frame_duration_2_5ms: usize,
    request_frames: usize,
) -> DredDecoded {
    let mut rd = RangeDecoder::new(payload);
    let q0 = rd.decode_uint(16);
    let dq = rd.decode_uint(8);
    let extra = if rd.decode_uint(2) == 1 {
        32u32.saturating_mul(rd.decode_uint(256))
    } else {
        0
    };
    let position = rd.decode_uint(32);
    let qmax = if q0 < 14 && dq > 0 {
        // Symbol with total 2n: symbol 0 covers 0..n (frequency n) and
        // symbols 1..n cover s..s+1 (frequency 1 each).
        let n = 14 - q0;
        let mut freqs = Vec::with_capacity(n as usize + 1);
        freqs.push(n);
        for _ in 0..n {
            freqs.push(1);
        }
        let s = rd.decode_symbol(&freqs);
        if s == 0 {
            15
        } else {
            q0 + s
        }
    } else {
        15
    };
    let frame_units = (frame_index as i64).saturating_mul(frame_duration_2_5ms as i64);
    let offset = 16i64 - position as i64 - extra as i64 + frame_units;

    let mut state = [0.0f32; 50];
    let state_level = q0.min(15) as usize;
    for i in 0..50 {
        state[i] = decode_coefficient(
            &mut rd,
            STATE_SCALE[state_level][i],
            STATE_DECAY[state_level][i],
            STATE_P0[state_level][i],
        );
    }

    let f = request_frames.min(i64::MAX as usize) as i64;
    let offset_quarter = ceil_div_i64(offset, 4);
    let eligible = (f.saturating_add(offset_quarter)).max(0);
    let max_vectors = ((eligible + 3) / 4).min(26) as usize;
    let mut latents = Vec::with_capacity(max_vectors);
    let step = [0u32, 2, 3, 4, 6, 8, 12, 16];
    for k in 0..max_vectors {
        // The header's uint(8) makes dq at most 7, so this index is always
        // valid for a conforming header.  The fallback keeps damaged input
        // from causing a panic if a different range decoder is used.
        let growth = step.get(dq as usize).copied().unwrap_or(0);
        let level = qmax.min(q0.saturating_add((growth * k as u32 + 8) / 16));
        if rd.tell().saturating_add(7) >= (payload.len() as u32).saturating_mul(8) {
            break;
        }
        let level_index = level.min(15) as usize;
        let mut values = [0.0f32; 26];
        for i in 0..25 {
            values[i] = decode_coefficient(
                &mut rd,
                LATENT_SCALE[level_index][i],
                LATENT_DECAY[level_index][i],
                LATENT_P0[level_index][i],
            );
        }
        values[25] = level as f32 / 8.0 - 1.0;
        latents.push(LatentVector { values });
    }
    DredDecoded {
        q0,
        dq,
        extra,
        position,
        qmax,
        offset,
        state,
        latents,
        bits_used: rd.tell(),
    }
}

fn decode_coefficient(rd: &mut RangeDecoder<'_>, scale: u16, decay: u16, p0: u16) -> f32 {
    if decay == 0 || p0 == 255 {
        return 0.0;
    }
    let v = rd.decode_laplace_dred(p0 as i32 * 128, decay as i32 * 128);
    let v = v.clamp(-1024, 1024);
    let scale = if scale == 0 { 1 } else { scale };
    v as f32 * 256.0 / scale as f32
}

fn ceil_div_i64(value: i64, divisor: i64) -> i64 {
    if value >= 0 {
        (value + divisor - 1) / divisor
    } else {
        -((-value) / divisor)
    }
}

/// Compute `(available, silent_end)` for decoded DRED data.
///
/// The request is rejected if `100 * samples` cannot be represented in the
/// intermediate integer type or if the rate is zero.
pub fn sample_counts(
    latent_count: usize,
    offset: i64,
    samples: usize,
    rate: u32,
) -> Result<(usize, usize), DredError> {
    if rate == 0 {
        return Err(DredError::BadSampleRequest);
    }
    // The specification explicitly bounds S so that 100*S cannot overflow.
    samples
        .checked_mul(100)
        .ok_or(DredError::BadSampleRequest)?;
    let rate_i = rate as i128;
    let samples_i = samples as i128;
    let scaled = samples_i * 100;
    let _frames_for_validation = scaled.div_euclid(rate_i) + i128::from(scaled % rate_i != 0);
    let latent_part = (latent_count as i128)
        .checked_mul(rate_i)
        .ok_or(DredError::BadSampleRequest)?
        / 25;
    let offset_part = (offset as i128)
        .checked_mul(rate_i)
        .ok_or(DredError::BadSampleRequest)?
        / 400;
    let available = (latent_part - offset_part).max(0);
    let silent = (-offset_part).max(0);
    let available = usize::try_from(available).map_err(|_| DredError::BadSampleRequest)?;
    let silent = usize::try_from(silent).map_err(|_| DredError::BadSampleRequest)?;
    Ok((available, silent))
}

/// Compute sample counts for an optional decoded payload.  No DRED means zero
/// for both values.
pub fn optional_sample_counts(
    decoded: Option<&DredDecoded>,
    samples: usize,
    rate: u32,
) -> Result<(usize, usize), DredError> {
    match decoded {
        Some(d) => d.sample_counts(samples, rate),
        None => {
            if rate == 0 {
                Err(DredError::BadSampleRequest)
            } else {
                Ok((0, 0))
            }
        }
    }
}

/// Convert a sample request to the feature-frame count F from section 4.
pub fn request_frames(samples: usize, rate: u32) -> Result<usize, DredError> {
    if rate == 0 {
        return Err(DredError::BadSampleRequest);
    }
    let scaled = samples
        .checked_mul(100)
        .ok_or(DredError::BadSampleRequest)?;
    Ok((scaled / rate as usize) + usize::from(scaled % rate as usize != 0))
}

/// Decode a payload for a sample request, using `F = ceil(100*S/R)`.
pub fn decode_payload_for_samples(
    payload: &[u8],
    frame_index: usize,
    frame_duration_2_5ms: usize,
    samples: usize,
    rate: u32,
) -> Result<DredDecoded, DredError> {
    let frames = request_frames(samples, rate)?;
    Ok(decode_payload(
        payload,
        frame_index,
        frame_duration_2_5ms,
        frames,
    ))
}

/// Decode the payload discovered in a packet.
pub fn decode_packet(
    packet: &[u8],
    request_frames: usize,
) -> Result<Option<DredDecoded>, DredError> {
    let Some((extension, duration)) = discover_packet_with_duration(packet)? else {
        return Ok(None);
    };
    Ok(Some(decode_payload(
        &extension.payload,
        extension.frame,
        duration,
        request_frames,
    )))
}

/// Decode DRED from a packet for a sample request.
pub fn decode_packet_for_samples(
    packet: &[u8],
    samples: usize,
    rate: u32,
) -> Result<Option<DredDecoded>, DredError> {
    let frames = request_frames(samples, rate)?;
    decode_packet(packet, frames)
}

/// The five recurrent start states and convolution memories used by the DRED
/// feature network.
#[derive(Clone, Debug)]
pub struct DredModel {
    hidden_init: Dense,
    gru_init: Dense,
    dense1: Dense,
    gru: [RecurrentUnit; 5],
    glu: [Linear; 5],
    conv_dense: [Dense; 5],
    conv: [crate::nn::ConvolutionTime; 5],
    output: Linear,
}

impl DredModel {
    /// Load the DRED feature network from a weight file.
    ///
    /// `hidden_init` and `dense1` use float weights.  All remaining layers use
    /// int8 weights, including the recurrent and gated layers.  `dec_gru_init`
    /// is a plain sparse int8 dense layer (128 -> 320) despite its name.
    pub fn from_weight_file(file: &WeightFile) -> Result<Self, NnError> {
        let hidden_init =
            Dense::from_file(file, "dec_hidden_init", 50, 128, Activation::Tanh, false)?;
        let gru_init = Dense::from_file(
            file,
            "dec_gru_init",
            128,
            320,
            Activation::Tanh,
            true,
        )?;
        let dense1 = Dense::from_file(file, "dec_dense1", 26, 96, Activation::Tanh, false)?;
        let mut gru = Vec::with_capacity(5);
        let mut glu = Vec::with_capacity(5);
        let mut conv_dense = Vec::with_capacity(5);
        let mut conv = Vec::with_capacity(5);
        for j in 1..=5usize {
            // B has size 96, 192, 288, 384, 480 when entering gru1..gru5.
            let recurrent_inputs = 96 + 96 * (j - 1);
            gru.push(RecurrentUnit::new(
                64,
                Linear::int8_from_file(file, &format!("dec_gru{j}_input"), recurrent_inputs, 192)?,
                Linear::int8_from_file(file, &format!("dec_gru{j}_recurrent"), 64, 192)?,
            )?);
            let glu_name = format!("dec_glu{j}");
            let glu_name = if file.get(&format!("{glu_name}_weights_int8")).is_some() {
                glu_name
            } else {
                format!("{glu_name}_gate")
            };
            glu.push(Linear::int8_from_file(file, &glu_name, 64, 64)?);
            conv_dense.push(Dense::from_file(
                file,
                &format!("dec_conv_dense{j}"),
                recurrent_inputs + 64,
                32,
                Activation::Tanh,
                true,
            )?);
            conv.push(crate::nn::ConvolutionTime::new(
                Dense::from_file(
                    file,
                    &format!("dec_conv{j}"),
                    64,
                    32,
                    Activation::Tanh,
                    true,
                )?,
                1,
                32,
            ));
        }
        let output = Linear::int8_from_file(file, "dec_output", 576, 80)
            .or_else(|_| Linear::int8_from_file(file, "dec_dense_out", 576, 80))?;
        Ok(Self {
            hidden_init,
            gru_init,
            dense1,
            gru: gru.try_into().map_err(|_| NnError::BadBlockLayout)?,
            glu: glu.try_into().map_err(|_| NnError::BadBlockLayout)?,
            conv_dense: conv_dense.try_into().map_err(|_| NnError::BadBlockLayout)?,
            conv: conv.try_into().map_err(|_| NnError::BadBlockLayout)?,
            output,
        })
    }

    /// Compute four feature vectors per latent vector, newest first.
    pub fn features(&self, decoded: &DredDecoded) -> Result<Vec<[f32; 20]>, NnError> {
        let x = self.hidden_init.run(&decoded.state)?;
        // hidden_init already applies tanh.  Keep the explicit shape check
        // close to the network description.
        if x.len() != 128 {
            return Err(NnError::BadInputSize);
        }
        let h = self.gru_init.run(&x)?;
        let mut states: [Vec<f32>; 5] = core::array::from_fn(|j| h[j * 64..(j + 1) * 64].to_vec());
        // `features` takes &self so a model can be shared.  Convolution
        // memories are therefore kept in a local clone below.
        let mut conv = self.conv.clone();
        for memory in &mut conv {
            memory.clear(32);
        }
        let mut features = Vec::new();
        for latent in &decoded.latents {
            let mut b = self.dense1.run(&latent.values)?;
            for j in 0..5 {
                let hj = self.gru[j].run(&b, &states[j])?;
                states[j] = hj.clone();
                let gated = crate::nn::gated_unit(&self.glu[j], &hj)?;
                b.extend_from_slice(&gated);
                let y = self.conv_dense[j].run(&b)?;
                let appended = conv[j].run(&y)?;
                b.extend_from_slice(&appended);
            }
            if b.len() != 576 {
                return Err(NnError::BadInputSize);
            }
            let output = self.output.run(&b)?;
            for k in 0..4 {
                let mut vector = [0.0f32; 20];
                vector.copy_from_slice(&output[k * 20..(k + 1) * 20]);
                features.push(vector);
            }
        }
        Ok(features)
    }
}

/// Compute DRED features with an explicitly supplied model.
///
/// This function is intentionally separate from payload decoding so applications
/// can use DRED metadata without shipping neural weights.
pub fn compute_features(
    decoded: &DredDecoded,
    model: &DredModel,
) -> Result<Vec<[f32; 20]>, DredError> {
    Ok(model.features(decoded)?)
}
