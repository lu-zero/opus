//! Weight storage for DRED audio recovery (LPCNet deep PLC + FARGAN).
//!
//! The neural weights are not part of this crate: they come from the separate
//! libopus model download (see `docs/DRED.md`) and are read at runtime from a
//! binary blob described below.
//!
//! # Blob format
//!
//! Little-endian throughout:
//!
//! ```text
//! magic     [u8; 8]   "DREDAUD1"
//! version   u32       currently 1
//! records   u32       number of records
//! record*:
//!   kind    u8        0 = f32, 1 = i8, 2 = i32, 3 = u16
//!   namelen u8
//!   name    [u8; namelen]
//!   count   u32
//!   data    count values of the element type
//! ```
//!
//! Records are named after the arrays of the reference model data
//! (`fargan_data.c`, `plc_data.c`, `pitchdnn_data.c`, `lpcnet_tables.c`), so
//! the loader can mirror `init_fargan()`/`init_plcmodel()`/`init_pitchdnn()`
//! name for name. `examples/gen_dred_audio_weights.rs` produces the blob from
//! a libopus checkout with the model data extracted.

use crate::error::{Error, Result};
use std::collections::HashMap;

pub(crate) const BLOB_MAGIC: &[u8; 8] = b"DREDAUD1";
pub(crate) const BLOB_VERSION: u32 = 1;

const KIND_F32: u8 = 0;
const KIND_I8: u8 = 1;
const KIND_I32: u8 = 2;
const KIND_U16: u8 = 3;

/// One named array of the reference model data.
#[derive(Clone, Debug)]
pub(crate) enum Record {
    F32(Vec<f32>),
    I8(Vec<i8>),
    I32(Vec<i32>),
    U16(Vec<u16>),
}

/// One affine layer, mirroring libopus `LinearLayer`.
///
/// The reference build always has float weights for the layers used here
/// (`compute_linear()` prefers `float_weights`), but the int8 representation
/// is kept so a blob built from a model without float weights still loads.
#[derive(Debug, Default)]
pub(crate) struct Linear {
    pub bias: Vec<f32>,
    pub subias: Vec<f32>,
    pub weights: Vec<i8>,
    pub float_weights: Vec<f32>,
    pub scale: Vec<f32>,
    pub diag: Vec<f32>,
    pub nb_inputs: usize,
    pub nb_outputs: usize,
}

/// One 2-D convolution, mirroring libopus `Conv2dLayer`.
#[derive(Debug, Default)]
pub(crate) struct Conv2d {
    pub bias: Vec<f32>,
    pub float_weights: Vec<f32>,
    pub in_channels: usize,
    pub out_channels: usize,
    pub ktime: usize,
    pub kheight: usize,
}

/// The FARGAN vocoder weights (`FARGAN` in `dnn/fargan_data.h`).
#[derive(Debug, Default)]
pub(crate) struct FarganModel {
    pub cond_net_pembed: Linear,
    pub cond_net_fdense1: Linear,
    pub cond_net_fconv1: Linear,
    pub cond_net_fdense2: Linear,
    pub sig_net_cond_gain_dense: Linear,
    pub sig_net_fwc0_conv: Linear,
    pub sig_net_fwc0_glu_gate: Linear,
    pub sig_net_gru1_input: Linear,
    pub sig_net_gru1_recurrent: Linear,
    pub sig_net_gru2_input: Linear,
    pub sig_net_gru2_recurrent: Linear,
    pub sig_net_gru3_input: Linear,
    pub sig_net_gru3_recurrent: Linear,
    pub sig_net_gru1_glu_gate: Linear,
    pub sig_net_gru2_glu_gate: Linear,
    pub sig_net_gru3_glu_gate: Linear,
    pub sig_net_skip_glu_gate: Linear,
    pub sig_net_skip_dense: Linear,
    pub sig_net_sig_dense_out: Linear,
    pub sig_net_gain_dense_out: Linear,
}

/// The PLC feature-prediction weights (`PLCModel` in `dnn/plc_data.h`).
#[derive(Debug, Default)]
pub(crate) struct PlcModel {
    pub plc_dense_in: Linear,
    pub plc_dense_out: Linear,
    pub plc_gru1_input: Linear,
    pub plc_gru1_recurrent: Linear,
    pub plc_gru2_input: Linear,
    pub plc_gru2_recurrent: Linear,
}

/// The pitch estimator weights (`PitchDNN` in `dnn/pitchdnn_data.h`).
#[derive(Debug, Default)]
pub(crate) struct PitchDnnModel {
    pub dense_if_upsampler_1: Linear,
    pub dense_if_upsampler_2: Linear,
    pub dense_downsampler: Linear,
    pub dense_final_upsampler: Linear,
    pub conv2d_1: Conv2d,
    pub conv2d_2: Conv2d,
    pub gru_1_input: Linear,
    pub gru_1_recurrent: Linear,
}

/// Fixed LPCNet tables: the analysis window, the DCT matrix and the
/// 320-point radix 5/4/4/4 FFT (twiddles, bit-reversal, factors).
#[derive(Debug)]
pub(crate) struct LpcNetTables {
    pub half_window: Vec<f32>,
    pub dct_table: Vec<f32>,
    pub fft_twiddles: Vec<f32>,
    pub fft_bitrev: Vec<u16>,
    pub fft_factors: Vec<i32>,
}

/// A loaded DRED audio-recovery model.
///
/// Build one with [`DredAudioModel::load`] and share it between PLC
/// instances through an `Arc`.
#[derive(Debug)]
pub struct DredAudioModel {
    pub(crate) tables: LpcNetTables,
    pub(crate) fargan: FarganModel,
    pub(crate) plc: PlcModel,
    pub(crate) pitch: PitchDnnModel,
}

fn parse_blob(data: &[u8]) -> Result<HashMap<String, Record>> {
    if data.len() < 16 {
        return Err(Error::Truncated);
    }
    if &data[..8] != BLOB_MAGIC {
        return Err(Error::InvalidPacket);
    }
    let version = u32::from_le_bytes([data[8], data[9], data[10], data[11]]);
    if version != BLOB_VERSION {
        return Err(Error::Unsupported);
    }
    let count = u32::from_le_bytes([data[12], data[13], data[14], data[15]]) as usize;
    let mut pos = 16usize;
    let mut records = HashMap::with_capacity(count);
    for _ in 0..count {
        if pos + 2 > data.len() {
            return Err(Error::Truncated);
        }
        let kind = data[pos];
        let name_len = data[pos + 1] as usize;
        pos += 2;
        if pos + name_len + 4 > data.len() {
            return Err(Error::Truncated);
        }
        let name =
            core::str::from_utf8(&data[pos..pos + name_len]).map_err(|_| Error::InvalidPacket)?;
        pos += name_len;
        let len =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        let (elem, record) = match kind {
            KIND_F32 => {
                let end = pos.checked_add(len * 4).ok_or(Error::Truncated)?;
                if end > data.len() {
                    return Err(Error::Truncated);
                }
                let mut v = Vec::with_capacity(len);
                for c in data[pos..end].chunks_exact(4) {
                    v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                (4, Record::F32(v))
            }
            KIND_I8 => {
                let end = pos.checked_add(len).ok_or(Error::Truncated)?;
                if end > data.len() {
                    return Err(Error::Truncated);
                }
                (
                    1,
                    Record::I8(data[pos..end].iter().map(|&b| b as i8).collect()),
                )
            }
            KIND_I32 => {
                let end = pos.checked_add(len * 4).ok_or(Error::Truncated)?;
                if end > data.len() {
                    return Err(Error::Truncated);
                }
                let mut v = Vec::with_capacity(len);
                for c in data[pos..end].chunks_exact(4) {
                    v.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                (4, Record::I32(v))
            }
            KIND_U16 => {
                let end = pos.checked_add(len * 2).ok_or(Error::Truncated)?;
                if end > data.len() {
                    return Err(Error::Truncated);
                }
                let mut v = Vec::with_capacity(len);
                for c in data[pos..end].chunks_exact(2) {
                    v.push(u16::from_le_bytes([c[0], c[1]]));
                }
                (2, Record::U16(v))
            }
            _ => return Err(Error::InvalidPacket),
        };
        pos += len * elem;
        if records.insert(name.to_string(), record).is_some() {
            return Err(Error::InvalidPacket);
        }
    }
    Ok(records)
}

fn f32_array(records: &HashMap<String, Record>, name: &str, len: usize) -> Result<Vec<f32>> {
    match records.get(name) {
        Some(Record::F32(v)) if v.len() == len => Ok(v.clone()),
        Some(Record::F32(_)) | Some(_) => Err(Error::InvalidPacket),
        None => Err(Error::InvalidPacket),
    }
}

fn opt_f32_array(
    records: &HashMap<String, Record>,
    name: Option<&str>,
) -> Result<Option<Vec<f32>>> {
    match name {
        None => Ok(None),
        Some(name) => match records.get(name) {
            Some(Record::F32(v)) => Ok(Some(v.clone())),
            Some(_) => Err(Error::InvalidPacket),
            None => Ok(None),
        },
    }
}

fn i32_array(records: &HashMap<String, Record>, name: &str, len: usize) -> Result<Vec<i32>> {
    match records.get(name) {
        Some(Record::I32(v)) if v.len() == len => Ok(v.clone()),
        Some(Record::I32(_)) | Some(_) => Err(Error::InvalidPacket),
        None => Err(Error::InvalidPacket),
    }
}

fn u16_array(records: &HashMap<String, Record>, name: &str, len: usize) -> Result<Vec<u16>> {
    match records.get(name) {
        Some(Record::U16(v)) if v.len() == len => Ok(v.clone()),
        Some(Record::U16(_)) | Some(_) => Err(Error::InvalidPacket),
        None => Err(Error::InvalidPacket),
    }
}

/// Mirror of libopus `linear_init()`: resolve a layer from the blob.
///
/// `float_weights` takes precedence over the int8 representation, exactly
/// like `compute_linear()`. `bias` is always the float bias; the int8 path
/// uses `subias` instead when it is present (`USE_SU_BIAS`).
#[allow(clippy::too_many_arguments)]
fn linear(
    records: &HashMap<String, Record>,
    bias: Option<&str>,
    subias: Option<&str>,
    weights: Option<&str>,
    float_weights: Option<&str>,
    scale: Option<&str>,
    diag: Option<&str>,
    nb_inputs: usize,
    nb_outputs: usize,
) -> Result<Linear> {
    let mut layer = Linear {
        nb_inputs,
        nb_outputs,
        bias: opt_f32_array(records, bias)?.unwrap_or_default(),
        subias: opt_f32_array(records, subias)?.unwrap_or_default(),
        float_weights: opt_f32_array(records, float_weights)?.unwrap_or_default(),
        diag: opt_f32_array(records, diag)?.unwrap_or_default(),
        ..Linear::default()
    };
    if let Some(name) = weights {
        // The generator drops the int8 copy when the float one exists, so a
        // missing int8 array is only fine in that case.
        match records.get(name) {
            Some(Record::I8(v)) => {
                if v.len() != nb_inputs * nb_outputs {
                    return Err(Error::InvalidPacket);
                }
                layer.weights = v.clone();
                let scale = scale.ok_or(Error::InvalidPacket)?;
                layer.scale = f32_array(records, scale, nb_outputs)?;
            }
            Some(_) => return Err(Error::InvalidPacket),
            None if !layer.float_weights.is_empty() => {}
            None => return Err(Error::InvalidPacket),
        }
    }
    if layer.float_weights.is_empty() && layer.weights.is_empty() {
        return Err(Error::InvalidPacket);
    }
    if !layer.float_weights.is_empty() && layer.float_weights.len() != nb_inputs * nb_outputs {
        return Err(Error::InvalidPacket);
    }
    if layer.bias.is_empty() && layer.subias.is_empty() {
        // Layers without any bias are allowed in principle; keep empty.
    } else if !layer.bias.is_empty() && layer.bias.len() != nb_outputs {
        return Err(Error::InvalidPacket);
    } else if !layer.subias.is_empty() && layer.subias.len() != nb_outputs {
        return Err(Error::InvalidPacket);
    }
    Ok(layer)
}

fn conv2d(
    records: &HashMap<String, Record>,
    bias: Option<&str>,
    float_weights: Option<&str>,
    in_channels: usize,
    out_channels: usize,
    ktime: usize,
    kheight: usize,
) -> Result<Conv2d> {
    Ok(Conv2d {
        bias: opt_f32_array(records, bias)?.unwrap_or_default(),
        float_weights: opt_f32_array(records, float_weights)?.unwrap_or_default(),
        in_channels,
        out_channels,
        ktime,
        kheight,
    })
}

impl FarganModel {
    fn load(r: &HashMap<String, Record>) -> Result<Self> {
        Ok(FarganModel {
            cond_net_pembed: linear(
                r,
                Some("cond_net_pembed_bias"),
                None,
                None,
                Some("cond_net_pembed_weights_float"),
                None,
                None,
                224,
                12,
            )?,
            cond_net_fdense1: linear(
                r,
                Some("cond_net_fdense1_bias"),
                None,
                None,
                Some("cond_net_fdense1_weights_float"),
                None,
                None,
                32,
                64,
            )?,
            cond_net_fconv1: linear(
                r,
                Some("cond_net_fconv1_bias"),
                Some("cond_net_fconv1_subias"),
                Some("cond_net_fconv1_weights_int8"),
                Some("cond_net_fconv1_weights_float"),
                Some("cond_net_fconv1_scale"),
                None,
                192,
                128,
            )?,
            cond_net_fdense2: linear(
                r,
                Some("cond_net_fdense2_bias"),
                Some("cond_net_fdense2_subias"),
                Some("cond_net_fdense2_weights_int8"),
                Some("cond_net_fdense2_weights_float"),
                Some("cond_net_fdense2_scale"),
                None,
                128,
                320,
            )?,
            sig_net_cond_gain_dense: linear(
                r,
                Some("sig_net_cond_gain_dense_bias"),
                None,
                None,
                Some("sig_net_cond_gain_dense_weights_float"),
                None,
                None,
                80,
                1,
            )?,
            sig_net_fwc0_conv: linear(
                r,
                Some("sig_net_fwc0_conv_bias"),
                Some("sig_net_fwc0_conv_subias"),
                Some("sig_net_fwc0_conv_weights_int8"),
                Some("sig_net_fwc0_conv_weights_float"),
                Some("sig_net_fwc0_conv_scale"),
                None,
                328,
                192,
            )?,
            sig_net_fwc0_glu_gate: linear(
                r,
                Some("sig_net_fwc0_glu_gate_bias"),
                Some("sig_net_fwc0_glu_gate_subias"),
                Some("sig_net_fwc0_glu_gate_weights_int8"),
                Some("sig_net_fwc0_glu_gate_weights_float"),
                Some("sig_net_fwc0_glu_gate_scale"),
                None,
                192,
                192,
            )?,
            sig_net_gru1_input: linear(
                r,
                None,
                Some("sig_net_gru1_input_subias"),
                Some("sig_net_gru1_input_weights_int8"),
                Some("sig_net_gru1_input_weights_float"),
                Some("sig_net_gru1_input_scale"),
                None,
                272,
                480,
            )?,
            sig_net_gru1_recurrent: linear(
                r,
                None,
                Some("sig_net_gru1_recurrent_subias"),
                Some("sig_net_gru1_recurrent_weights_int8"),
                Some("sig_net_gru1_recurrent_weights_float"),
                Some("sig_net_gru1_recurrent_scale"),
                None,
                160,
                480,
            )?,
            sig_net_gru2_input: linear(
                r,
                None,
                Some("sig_net_gru2_input_subias"),
                Some("sig_net_gru2_input_weights_int8"),
                Some("sig_net_gru2_input_weights_float"),
                Some("sig_net_gru2_input_scale"),
                None,
                240,
                384,
            )?,
            sig_net_gru2_recurrent: linear(
                r,
                None,
                Some("sig_net_gru2_recurrent_subias"),
                Some("sig_net_gru2_recurrent_weights_int8"),
                Some("sig_net_gru2_recurrent_weights_float"),
                Some("sig_net_gru2_recurrent_scale"),
                None,
                128,
                384,
            )?,
            sig_net_gru3_input: linear(
                r,
                None,
                Some("sig_net_gru3_input_subias"),
                Some("sig_net_gru3_input_weights_int8"),
                Some("sig_net_gru3_input_weights_float"),
                Some("sig_net_gru3_input_scale"),
                None,
                208,
                384,
            )?,
            sig_net_gru3_recurrent: linear(
                r,
                None,
                Some("sig_net_gru3_recurrent_subias"),
                Some("sig_net_gru3_recurrent_weights_int8"),
                Some("sig_net_gru3_recurrent_weights_float"),
                Some("sig_net_gru3_recurrent_scale"),
                None,
                128,
                384,
            )?,
            sig_net_gru1_glu_gate: linear(
                r,
                Some("sig_net_gru1_glu_gate_bias"),
                Some("sig_net_gru1_glu_gate_subias"),
                Some("sig_net_gru1_glu_gate_weights_int8"),
                Some("sig_net_gru1_glu_gate_weights_float"),
                Some("sig_net_gru1_glu_gate_scale"),
                None,
                160,
                160,
            )?,
            sig_net_gru2_glu_gate: linear(
                r,
                Some("sig_net_gru2_glu_gate_bias"),
                Some("sig_net_gru2_glu_gate_subias"),
                Some("sig_net_gru2_glu_gate_weights_int8"),
                Some("sig_net_gru2_glu_gate_weights_float"),
                Some("sig_net_gru2_glu_gate_scale"),
                None,
                128,
                128,
            )?,
            sig_net_gru3_glu_gate: linear(
                r,
                Some("sig_net_gru3_glu_gate_bias"),
                Some("sig_net_gru3_glu_gate_subias"),
                Some("sig_net_gru3_glu_gate_weights_int8"),
                Some("sig_net_gru3_glu_gate_weights_float"),
                Some("sig_net_gru3_glu_gate_scale"),
                None,
                128,
                128,
            )?,
            sig_net_skip_glu_gate: linear(
                r,
                Some("sig_net_skip_glu_gate_bias"),
                Some("sig_net_skip_glu_gate_subias"),
                Some("sig_net_skip_glu_gate_weights_int8"),
                Some("sig_net_skip_glu_gate_weights_float"),
                Some("sig_net_skip_glu_gate_scale"),
                None,
                128,
                128,
            )?,
            sig_net_skip_dense: linear(
                r,
                Some("sig_net_skip_dense_bias"),
                Some("sig_net_skip_dense_subias"),
                Some("sig_net_skip_dense_weights_int8"),
                Some("sig_net_skip_dense_weights_float"),
                Some("sig_net_skip_dense_scale"),
                None,
                688,
                128,
            )?,
            sig_net_sig_dense_out: linear(
                r,
                Some("sig_net_sig_dense_out_bias"),
                Some("sig_net_sig_dense_out_subias"),
                Some("sig_net_sig_dense_out_weights_int8"),
                Some("sig_net_sig_dense_out_weights_float"),
                Some("sig_net_sig_dense_out_scale"),
                None,
                128,
                40,
            )?,
            sig_net_gain_dense_out: linear(
                r,
                Some("sig_net_gain_dense_out_bias"),
                None,
                None,
                Some("sig_net_gain_dense_out_weights_float"),
                None,
                None,
                192,
                4,
            )?,
        })
    }
}

impl PlcModel {
    fn load(r: &HashMap<String, Record>) -> Result<Self> {
        Ok(PlcModel {
            plc_dense_in: linear(
                r,
                Some("plc_dense_in_bias"),
                None,
                None,
                Some("plc_dense_in_weights_float"),
                None,
                None,
                57,
                128,
            )?,
            plc_dense_out: linear(
                r,
                Some("plc_dense_out_bias"),
                None,
                None,
                Some("plc_dense_out_weights_float"),
                None,
                None,
                192,
                20,
            )?,
            plc_gru1_input: linear(
                r,
                Some("plc_gru1_input_bias"),
                Some("plc_gru1_input_subias"),
                Some("plc_gru1_input_weights_int8"),
                Some("plc_gru1_input_weights_float"),
                Some("plc_gru1_input_scale"),
                None,
                128,
                576,
            )?,
            plc_gru1_recurrent: linear(
                r,
                Some("plc_gru1_recurrent_bias"),
                Some("plc_gru1_recurrent_subias"),
                Some("plc_gru1_recurrent_weights_int8"),
                Some("plc_gru1_recurrent_weights_float"),
                Some("plc_gru1_recurrent_scale"),
                None,
                192,
                576,
            )?,
            plc_gru2_input: linear(
                r,
                Some("plc_gru2_input_bias"),
                Some("plc_gru2_input_subias"),
                Some("plc_gru2_input_weights_int8"),
                Some("plc_gru2_input_weights_float"),
                Some("plc_gru2_input_scale"),
                None,
                192,
                576,
            )?,
            plc_gru2_recurrent: linear(
                r,
                Some("plc_gru2_recurrent_bias"),
                Some("plc_gru2_recurrent_subias"),
                Some("plc_gru2_recurrent_weights_int8"),
                Some("plc_gru2_recurrent_weights_float"),
                Some("plc_gru2_recurrent_scale"),
                None,
                192,
                576,
            )?,
        })
    }
}

impl PitchDnnModel {
    fn load(r: &HashMap<String, Record>) -> Result<Self> {
        Ok(PitchDnnModel {
            dense_if_upsampler_1: linear(
                r,
                Some("dense_if_upsampler_1_bias"),
                Some("dense_if_upsampler_1_subias"),
                Some("dense_if_upsampler_1_weights_int8"),
                Some("dense_if_upsampler_1_weights_float"),
                Some("dense_if_upsampler_1_scale"),
                None,
                88,
                64,
            )?,
            dense_if_upsampler_2: linear(
                r,
                Some("dense_if_upsampler_2_bias"),
                Some("dense_if_upsampler_2_subias"),
                Some("dense_if_upsampler_2_weights_int8"),
                Some("dense_if_upsampler_2_weights_float"),
                Some("dense_if_upsampler_2_scale"),
                None,
                64,
                64,
            )?,
            dense_downsampler: linear(
                r,
                Some("dense_downsampler_bias"),
                Some("dense_downsampler_subias"),
                Some("dense_downsampler_weights_int8"),
                Some("dense_downsampler_weights_float"),
                Some("dense_downsampler_scale"),
                None,
                288,
                64,
            )?,
            dense_final_upsampler: linear(
                r,
                Some("dense_final_upsampler_bias"),
                Some("dense_final_upsampler_subias"),
                Some("dense_final_upsampler_weights_int8"),
                Some("dense_final_upsampler_weights_float"),
                Some("dense_final_upsampler_scale"),
                None,
                64,
                192,
            )?,
            conv2d_1: conv2d(
                r,
                Some("conv2d_1_bias"),
                Some("conv2d_1_weight_float"),
                1,
                4,
                3,
                3,
            )?,
            conv2d_2: conv2d(
                r,
                Some("conv2d_2_bias"),
                Some("conv2d_2_weight_float"),
                4,
                1,
                3,
                3,
            )?,
            gru_1_input: linear(
                r,
                Some("gru_1_input_bias"),
                Some("gru_1_input_subias"),
                Some("gru_1_input_weights_int8"),
                Some("gru_1_input_weights_float"),
                Some("gru_1_input_scale"),
                None,
                64,
                192,
            )?,
            gru_1_recurrent: linear(
                r,
                Some("gru_1_recurrent_bias"),
                Some("gru_1_recurrent_subias"),
                Some("gru_1_recurrent_weights_int8"),
                Some("gru_1_recurrent_weights_float"),
                Some("gru_1_recurrent_scale"),
                None,
                64,
                192,
            )?,
        })
    }
}

impl LpcNetTables {
    fn load(r: &HashMap<String, Record>) -> Result<Self> {
        Ok(LpcNetTables {
            half_window: f32_array(r, "half_window", 160)?,
            dct_table: f32_array(r, "dct_table", 18 * 18)?,
            fft_twiddles: f32_array(r, "fft_twiddles", 2 * 320)?,
            fft_bitrev: u16_array(r, "fft_bitrev", 320)?,
            fft_factors: i32_array(r, "fft_factors", 16)?,
        })
    }
}

impl DredAudioModel {
    /// Parse a model blob.
    ///
    /// Returns [`Error::InvalidPacket`] when a record is missing or has the
    /// wrong shape, [`Error::Truncated`] for a short blob and
    /// [`Error::Unsupported`] for an unknown format version.
    pub fn load(data: &[u8]) -> Result<Self> {
        let records = parse_blob(data)?;
        Ok(DredAudioModel {
            tables: LpcNetTables::load(&records)?,
            fargan: FarganModel::load(&records)?,
            plc: PlcModel::load(&records)?,
            pitch: PitchDnnModel::load(&records)?,
        })
    }

    /// Load a model blob from a file.
    pub fn load_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let data = std::fs::read(path).map_err(|_| Error::InvalidConfig)?;
        Self::load(&data)
    }
}
