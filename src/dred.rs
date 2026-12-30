//! DRED (deep redundancy) extension payload (ID 126).
//!
//! Stages 1 and 2 of the port described in `docs/DRED.md`:
//!
//! 1. [`parse`] entropy-decodes the payload into the RDOVAE state and latent
//!    vectors.
//! 2. [`synthesize_features`] runs the RDOVAE decoder network on those
//!    vectors and produces LPCNet features (20 values per 10 ms frame).
//!
//! Audio synthesis from the features (LPCNet PLC and FARGAN) is still out of
//! scope: this module stops at the feature array that `OpusDRED` exposes.
//!
//! The extension payload starts with a temporary experimental prefix (the
//! extension ID is not assigned yet):
//!
//! ```text
//! 'D' | version (12) | range-coded payload
//! ```
//!
//! [`parse`] validates that prefix and decodes the range-coded payload exactly
//! like `dred_ec_decode()` in libopus `dnn/dred_decoder.c`.

use crate::error::{Error, Result};
use crate::extensions::Extension;
use crate::packet::Packet;
use crate::range::RangeDecoder;

/// Extension ID carrying DRED data (`DRED_EXTENSION_ID`).
pub const DRED_EXTENSION_ID: u8 = 126;
/// Experimental version byte expected after `'D'`
/// (`DRED_EXPERIMENTAL_VERSION`).
pub const DRED_EXPERIMENTAL_VERSION: u8 = 12;

const EXPERIMENTAL_PREFIX: u8 = b'D';

/// Number of RDOVAE state dimensions (`DRED_STATE_DIM`).
const STATE_DIM: usize = 50;
/// Number of latent values per vector, without the quantizer side value
/// (`DRED_LATENT_DIM`).
const LATENT_DIM: usize = 25;
/// Maximum number of latent vectors in one payload (`DRED_MAX_LATENTS`).
const MAX_LATENTS: usize = 26;
/// Redundancy frames per payload: two 20 ms frames per latent vector.
const NUM_REDUNDANCY_FRAMES: usize = 2 * MAX_LATENTS;
/// Maximum DRED duration in 10 ms frames (`DRED_MAX_FRAMES`).
const MAX_FRAMES: u32 = 4 * MAX_LATENTS as u32;
/// Safety bound for the Laplace magnitude. The reference clamps decoded
/// values to 1024 and the encoder never produces values near it, so a larger
/// magnitude can only come from a malformed payload; stopping there keeps a
/// corrupt stream from looping for a long time.
const MAX_LAPLACE_VALUE: i32 = 2048;

/// Decoded DRED payload (stage 1: entropy decoding only).
///
/// This is the input of the RDOVAE decoder. No features or audio are
/// produced here.
#[derive(Debug, Clone)]
pub struct DredPayload {
    /// Position of the redundancy in 2.5 ms units, relative to the packet
    /// that carried it (`dred_offset`). It can be negative, which means the
    /// redundancy extends past the packet into trailing silence.
    pub offset: i32,
    /// Number of decoded latent vectors, `0..=26`.
    pub nb_latents: usize,
    /// RDOVAE initial state: 50 dequantized values.
    pub state: [f32; STATE_DIM],
    /// Latent vectors, newest first. Only the first
    /// [`nb_latents`](DredPayload::nb_latents) rows are meaningful. Each row
    /// holds 25 dequantized values followed by the quantizer side value
    /// `q_level * 0.125 - 1`.
    pub latents: [[f32; LATENT_DIM + 1]; MAX_LATENTS],
}

/// Parse a DRED extension payload.
///
/// `data` starts at the experimental prefix, i.e. at the first byte after the
/// ID 126 extension header. The payload is decoded up to the format maximum
/// (1.04 s of redundancy), with the offset relative to the packet itself.
pub fn parse(data: &[u8]) -> Result<DredPayload> {
    parse_with_limits(data, MAX_FRAMES, 0)
}

/// Find the DRED extension entry of a packet.
///
/// Walks the extension container in order and returns the first ID 126 entry
/// that is longer than two bytes and starts with the experimental prefix
/// `'D'` and version 12.  Wrong-version or too-short ID 126 entries are
/// ignored and the search continues.  A malformed extension area before a
/// usable entry is an error.
pub fn find_extension<'a>(packet: &'a Packet<'a>) -> Result<Option<Extension<'a>>> {
    let mut iter = packet.extensions();
    loop {
        let ext = match iter.find(DRED_EXTENSION_ID)? {
            Some(ext) => ext,
            None => return Ok(None),
        };
        if ext.data.len() > 2
            && ext.data[0] == EXPERIMENTAL_PREFIX
            && ext.data[1] == DRED_EXPERIMENTAL_VERSION
        {
            return Ok(Some(ext));
        }
    }
}

/// Find and decode the DRED payload of a parsed packet.
///
/// The frame position of the extension is added to the decoded offset
/// (`offset = 16 - position - extra + frame_offset`), like the reference
/// `dred_find_payload()` does.  Returns `Ok(None)` when the packet has no
/// DRED payload.  The payload is decoded up to the format maximum (1.04 s).
pub fn parse_packet(packet: &Packet) -> Result<Option<DredPayload>> {
    parse_packet_with_limits(packet, MAX_FRAMES)
}

/// Like [`parse_packet`], capping the redundancy to `max_dred_features`
/// frames of 10 ms.
pub fn parse_packet_with_limits(
    packet: &Packet,
    max_dred_features: u32,
) -> Result<Option<DredPayload>> {
    match find_extension(packet)? {
        Some(ext) => {
            // One 2.5 ms unit is 120 samples at 48 kHz.
            let frame_offset =
                ext.frame as i32 * (packet.frame_duration().samples_48k() / 120) as i32;
            parse_with_limits(ext.data, max_dred_features, frame_offset).map(Some)
        }
        None => Ok(None),
    }
}

/// Like [`parse`], with the duration cap and frame position used by the
/// reference `opus_dred_parse()`.
///
/// `max_dred_features` is the maximum redundancy in 10 ms units and
/// `frame_offset` is the position of the extension's frame in the packet, in
/// 2.5 ms units (libopus computes it as `ext.frame * frame_size / 120`).
/// Fewer latent vectors are decoded when either this cap or the remaining
/// payload bits run out.
pub fn parse_with_limits(
    data: &[u8],
    max_dred_features: u32,
    frame_offset: i32,
) -> Result<DredPayload> {
    if data.len() < 2 {
        return Err(Error::Truncated);
    }
    if data[0] != EXPERIMENTAL_PREFIX {
        return Err(Error::InvalidPacket);
    }
    if data[1] != DRED_EXPERIMENTAL_VERSION {
        return Err(Error::Unsupported);
    }
    let payload = &data[2..];
    if payload.is_empty() {
        return Err(Error::Truncated);
    }

    let total_bits = payload.len() * 8;
    let mut rd = RangeDecoder::new(payload);

    // Header: initial state quantizer, quantizer step, optional extra offset
    // and the DRED position.
    let q0 = rd.decode_uint(16) as usize;
    let d_q = rd.decode_uint(8) as usize;
    let extra_offset = if rd.decode_uint(2) != 0 {
        32 * rd.decode_uint(256) as i32
    } else {
        0
    };
    let offset = 16 - rd.decode_uint(32) as i32 - extra_offset + frame_offset;
    if rd.error() || rd.tell() as usize > total_bits {
        return Err(Error::Truncated);
    }

    // How many latent vectors cover the requested duration plus offset.
    // max_dred_features is in 10 ms units, offset in 2.5 ms units.
    let min_feature_frames = (4 * max_dred_features as i64 + offset as i64 + 3) / 4;
    let min_feature_frames = min_feature_frames.max(0) as usize;

    // Optional maximum quantizer index. The symbol is split evenly between
    // "no maximum" (qmax stays 15) and the values q0 + 1 ..= 14.
    let mut qmax = 15;
    if q0 < 14 && d_q > 0 {
        let nvals = 15 - (q0 as u32 + 1);
        let ft = 2 * nvals;
        let s = rd.decode(ft);
        if s >= nvals {
            qmax = q0 as i32 + (s - nvals) as i32 + 1;
            rd.update(s, s + 1, ft);
        } else {
            rd.update(0, nvals, ft);
        }
    }

    // RDOVAE initial state.
    let mut state = [0.0f32; STATE_DIM];
    let state_offset = q0 * STATE_DIM;
    decode_vector(
        &mut rd,
        &mut state,
        &STATE_QUANT_SCALES_Q8[state_offset..state_offset + STATE_DIM],
        &STATE_R_Q8[state_offset..state_offset + STATE_DIM],
        &STATE_P0_Q8[state_offset..state_offset + STATE_DIM],
    )?;
    if rd.error() || rd.tell() as usize > total_bits {
        return Err(Error::Truncated);
    }

    // Latent vectors, newest to oldest. Each iteration decodes one vector;
    // `i` counts redundancy frames so the loop bound matches the reference.
    let mut latents = [[0.0f32; LATENT_DIM + 1]; MAX_LATENTS];
    let limit = NUM_REDUNDANCY_FRAMES.min((min_feature_frames + 1) / 2);
    let mut i = 0;
    while i < limit {
        // Stop when fewer than 8 bits are left in the payload.
        if total_bits as i64 - rd.tell() as i64 <= 7 {
            break;
        }
        let index = i / 2;
        let q_level = compute_quantizer(q0 as i32, d_q as i32, qmax, index as i32);
        let latent_offset = q_level as usize * LATENT_DIM;
        let row = &mut latents[index];
        decode_vector(
            &mut rd,
            &mut row[..LATENT_DIM],
            &LATENT_QUANT_SCALES_Q8[latent_offset..latent_offset + LATENT_DIM],
            &LATENT_R_Q8[latent_offset..latent_offset + LATENT_DIM],
            &LATENT_P0_Q8[latent_offset..latent_offset + LATENT_DIM],
        )?;
        row[LATENT_DIM] = q_level as f32 * 0.125 - 1.0;
        i += 2;
    }
    if rd.error() {
        return Err(Error::CorruptStream);
    }

    Ok(DredPayload {
        offset,
        nb_latents: i / 2,
        state,
        latents,
    })
}

/// Quantizer index for latent vector `i` (`compute_quantizer()` in
/// `dnn/dred_coding.c`).
fn compute_quantizer(q0: i32, d_q: i32, qmax: i32, i: i32) -> i32 {
    const DQ_TABLE: [i32; 8] = [0, 2, 3, 4, 6, 8, 12, 16];
    let quant = q0 + (DQ_TABLE[d_q as usize] * i + 8) / 16;
    quant.min(qmax)
}

/// Decode one RDOVAE vector (`dred_decode_latents()`): a Laplace-coded integer
/// per dimension, clamped and scaled to a float.
fn decode_vector(
    rd: &mut RangeDecoder,
    x: &mut [f32],
    scale: &[u8],
    r: &[u8],
    p0: &[u8],
) -> Result<()> {
    debug_assert_eq!(x.len(), scale.len());
    debug_assert_eq!(x.len(), r.len());
    debug_assert_eq!(x.len(), p0.len());
    for i in 0..x.len() {
        let q = if r[i] == 0 || p0[i] == 255 {
            0
        } else {
            laplace_decode_p0(rd, (p0[i] as u16) << 7, (r[i] as u16) << 7)?
        };
        // Bound what a malicious payload can inject into the network.
        let q = q.clamp(-1024, 1024);
        let scale = if scale[i] == 0 { 1.0 } else { scale[i] as f32 };
        x[i] = q as f32 * 256.0 / scale;
    }
    Ok(())
}

/// `ec_laplace_decode_p0()` from `celt/laplace.c`.
///
/// Returns `Err(Error::CorruptStream)` if the decoded magnitude grows past
/// [`MAX_LAPLACE_VALUE`]; the reference would keep looping on such a payload.
fn laplace_decode_p0(rd: &mut RangeDecoder, p0: u16, decay: u16) -> Result<i32> {
    let sign_fs = 32768 - p0;
    let sign_icdf = [sign_fs, sign_fs / 2, 0];
    let mut s = rd.decode_icdf16_raw(&sign_icdf, 15) as i32;
    if s == 2 {
        s = -1;
    }
    if s == 0 {
        return Ok(0);
    }

    let mut icdf = [0u16; 8];
    icdf[0] = 7.max(decay);
    for i in 1..7 {
        let prev = icdf[i - 1] as i32 * decay as i32 >> 15;
        icdf[i] = (7 - i as i32).max(prev) as u16;
    }
    icdf[7] = 0;

    let mut value = 1;
    loop {
        let v = rd.decode_icdf16_raw(&icdf, 15) as i32;
        value += v;
        if v != 7 {
            break;
        }
        if value > MAX_LAPLACE_VALUE {
            return Err(Error::CorruptStream);
        }
    }
    Ok(s * value)
}

// Tables extracted mechanically from libopus
// `dnn/dred_rdovae_stats_data.c` (the model data is a separate download; see
// docs/DRED.md). Only the decoder-side tables are included.

/// `dred_latent_quant_scales_q8` from the reference model data.
const LATENT_QUANT_SCALES_Q8: [u8; 400] = [
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 219, 213, 200, 217, 216, 210, 215, 208, 208, 208, 208, 213, 213,
    207, 210, 218, 214, 210, 217, 212, 213, 211, 214, 199, 218, 191, 182, 156, 187, 185, 175, 183,
    170, 171, 170, 171, 179, 179, 169, 174, 188, 181, 174, 187, 179, 180, 176, 182, 154, 189, 168,
    158, 120, 164, 161, 147, 158, 140, 141, 140, 141, 153, 153, 139, 146, 165, 155, 146, 163, 152,
    154, 148, 156, 119, 167, 151, 139, 90, 148, 142, 126, 139, 117, 116, 116, 118, 134, 132, 115,
    124, 148, 140, 124, 144, 132, 134, 126, 136, 90, 151, 138, 123, 65, 140, 127, 109, 123, 99, 97,
    97, 99, 119, 117, 97, 106, 134, 159, 107, 129, 116, 119, 109, 119, 66, 148, 135, 108, 46, 152,
    110, 97, 108, 84, 86, 83, 85, 111, 106, 82, 93, 126, 117, 93, 114, 105, 108, 96, 134, 46, 166,
    3, 91, 32, 2, 4, 86, 2, 73, 0, 70, 73, 107, 97, 70, 81, 3, 2, 81, 4, 100, 103, 83, 3, 3, 3, 2,
    83, 20, 2, 3, 79, 2, 62, 0, 59, 62, 103, 92, 60, 71, 2, 2, 71, 3, 95, 93, 77, 2, 2, 2, 2, 74,
    1, 2, 2, 85, 1, 55, 0, 51, 53, 96, 91, 52, 66, 2, 2, 66, 2, 104, 87, 81, 2, 2, 2, 1, 64, 2, 1,
    2, 74, 1, 48, 0, 43, 45, 28, 88, 45, 55, 1, 1, 61, 2, 11, 64, 73, 1, 1, 1, 1, 54, 0, 1, 1, 9,
    1, 43, 0, 37, 34, 0, 10, 40, 15, 1, 1, 42, 1, 2, 11, 5, 1, 1, 1, 1, 44, 0, 1, 1, 3, 1, 38, 0,
    32, 12, 0, 5, 35, 3, 1, 1, 8, 1, 1, 4, 2, 1, 1, 1, 1, 38, 0, 1, 1, 2, 1, 33, 0, 27, 8, 0, 3,
    31, 2, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 35, 0, 1, 1, 2, 0, 29, 0, 23, 7, 0, 2, 27, 2, 1, 1, 1,
    1, 1, 2, 1, 1, 1, 1, 1, 32, 0, 1, 1, 1, 0, 25, 0, 20, 6, 0, 2, 24, 1, 1, 0, 1, 1, 1, 2, 1, 1,
    1, 1,
];

/// `dred_latent_r_q8` from the reference model data.
const LATENT_R_Q8: [u8; 400] = [
    51, 5, 248, 50, 67, 110, 61, 193, 73, 228, 168, 87, 92, 197, 125, 51, 35, 131, 67, 95, 79, 118,
    55, 156, 43, 38, 3, 246, 36, 51, 93, 44, 183, 52, 222, 153, 70, 77, 187, 105, 37, 23, 114, 52,
    76, 65, 100, 39, 138, 31, 28, 2, 243, 25, 37, 76, 30, 171, 33, 216, 136, 54, 64, 175, 86, 25,
    15, 96, 38, 58, 49, 82, 25, 119, 23, 20, 2, 239, 17, 26, 60, 19, 158, 17, 208, 119, 41, 53,
    162, 67, 16, 10, 79, 27, 43, 35, 65, 16, 99, 16, 14, 1, 234, 12, 18, 46, 12, 144, 6, 199, 101,
    30, 45, 149, 51, 10, 8, 64, 19, 31, 24, 51, 9, 77, 13, 10, 1, 226, 8, 11, 34, 7, 130, 1, 190,
    85, 23, 37, 136, 37, 6, 0, 50, 12, 21, 16, 38, 5, 49, 7, 3, 1, 215, 0, 6, 26, 3, 117, 0, 180,
    69, 18, 28, 123, 27, 3, 0, 39, 6, 15, 10, 28, 1, 23, 0, 0, 0, 198, 0, 0, 19, 0, 103, 0, 168,
    55, 14, 19, 111, 18, 0, 0, 28, 0, 12, 5, 19, 0, 0, 0, 0, 0, 170, 0, 0, 14, 0, 89, 0, 155, 41,
    10, 11, 99, 12, 0, 0, 20, 0, 8, 3, 14, 0, 0, 0, 0, 0, 0, 0, 0, 13, 0, 77, 0, 143, 30, 4, 5, 89,
    10, 0, 0, 16, 0, 3, 1, 12, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 65, 0, 129, 20, 0, 0, 80, 5, 0, 0, 11,
    0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 55, 0, 116, 8, 0, 0, 72, 0, 0, 0, 1, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 44, 0, 101, 0, 0, 0, 63, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 33, 0, 84, 0, 0, 0, 51, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 23,
    0, 70, 0, 0, 0, 40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 0, 56, 0, 0, 0,
    31, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// `dred_latent_p0_q8` from the reference model data.
const LATENT_P0_Q8: [u8; 400] = [
    171, 251, 4, 158, 146, 115, 140, 63, 120, 14, 66, 141, 142, 51, 84, 158, 174, 100, 152, 117,
    172, 110, 138, 93, 169, 190, 253, 5, 178, 165, 130, 159, 73, 141, 17, 75, 157, 160, 59, 98,
    177, 194, 113, 170, 132, 191, 123, 158, 109, 189, 207, 254, 6, 198, 183, 145, 178, 83, 164, 21,
    85, 173, 177, 69, 112, 195, 213, 127, 187, 149, 207, 137, 179, 129, 208, 221, 254, 8, 216, 200,
    161, 197, 92, 189, 26, 97, 188, 193, 79, 128, 211, 230, 141, 203, 165, 221, 152, 199, 153, 224,
    233, 255, 11, 232, 215, 176, 214, 102, 216, 30, 109, 202, 207, 90, 144, 226, 246, 155, 217,
    181, 232, 166, 218, 179, 238, 243, 255, 15, 246, 230, 190, 230, 111, 242, 36, 122, 215, 219,
    101, 161, 238, 255, 169, 230, 196, 240, 181, 235, 207, 249, 253, 255, 21, 255, 243, 203, 245,
    121, 255, 42, 135, 226, 228, 113, 177, 250, 255, 182, 241, 210, 246, 194, 255, 233, 255, 255,
    255, 31, 255, 255, 215, 255, 132, 255, 49, 150, 236, 237, 126, 194, 255, 255, 195, 255, 225,
    251, 208, 255, 255, 255, 255, 255, 48, 255, 255, 226, 255, 143, 255, 57, 164, 244, 245, 140,
    210, 255, 255, 208, 255, 239, 253, 223, 255, 255, 255, 255, 255, 255, 255, 255, 239, 255, 155,
    255, 65, 183, 252, 251, 153, 227, 255, 255, 224, 255, 252, 255, 239, 255, 255, 255, 255, 255,
    255, 255, 255, 248, 255, 166, 255, 74, 209, 255, 255, 167, 242, 255, 255, 237, 255, 255, 255,
    250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 176, 255, 84, 242, 255, 255, 179, 255,
    255, 255, 251, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 189, 255,
    95, 255, 255, 255, 192, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 202, 255, 109, 255, 255, 255, 205, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 214, 255, 123, 255, 255, 255, 216, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 224, 255, 136,
    255, 255, 255, 225, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
];

/// `dred_state_quant_scales_q8` from the reference model data.
const STATE_QUANT_SCALES_Q8: [u8; 800] = [
    255, 99, 255, 255, 108, 255, 255, 255, 255, 255, 255, 255, 209, 255, 136, 255, 255, 255, 44,
    255, 147, 169, 255, 255, 255, 241, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 72, 255, 255, 255, 255, 61, 255, 255, 255, 255, 208, 88, 210, 208, 96, 206, 206, 209,
    212, 210, 210, 207, 190, 207, 123, 203, 212, 218, 40, 206, 134, 154, 198, 209, 205, 219, 211,
    208, 207, 212, 218, 210, 207, 208, 227, 207, 209, 212, 217, 208, 66, 207, 211, 206, 205, 56,
    210, 207, 205, 212, 171, 79, 174, 171, 86, 167, 167, 173, 179, 174, 174, 169, 173, 170, 111,
    159, 177, 190, 37, 168, 122, 140, 154, 172, 167, 199, 176, 171, 169, 178, 188, 174, 169, 172,
    205, 169, 173, 179, 186, 169, 62, 170, 177, 168, 165, 51, 174, 169, 166, 173, 141, 71, 146,
    142, 79, 136, 137, 145, 153, 146, 146, 139, 158, 140, 101, 124, 150, 167, 34, 137, 110, 128,
    119, 143, 136, 181, 149, 142, 139, 151, 165, 145, 138, 144, 186, 138, 144, 153, 162, 139, 57,
    140, 150, 137, 135, 47, 147, 139, 136, 140, 118, 64, 123, 119, 73, 112, 112, 123, 132, 124,
    125, 116, 143, 117, 92, 95, 129, 150, 31, 113, 101, 118, 91, 121, 112, 165, 127, 119, 116, 131,
    147, 123, 114, 121, 172, 115, 122, 133, 143, 115, 52, 117, 130, 113, 111, 43, 125, 116, 112,
    115, 100, 58, 106, 100, 69, 92, 93, 105, 115, 107, 107, 97, 131, 98, 87, 72, 113, 139, 29, 95,
    94, 110, 69, 103, 93, 151, 110, 100, 98, 115, 135, 105, 95, 104, 161, 96, 103, 118, 130, 96,
    47, 98, 114, 94, 91, 40, 108, 99, 92, 95, 86, 54, 91, 86, 68, 77, 78, 92, 104, 95, 94, 83, 122,
    83, 93, 54, 101, 138, 27, 80, 92, 106, 52, 90, 78, 141, 97, 85, 84, 103, 133, 93, 81, 90, 160,
    81, 90, 111, 129, 80, 45, 84, 105, 79, 76, 37, 96, 86, 77, 80, 74, 54, 80, 73, 72, 65, 66, 81,
    80, 78, 82, 71, 128, 71, 167, 41, 88, 157, 28, 68, 125, 105, 39, 79, 66, 134, 81, 73, 71, 86,
    157, 84, 69, 77, 155, 68, 77, 111, 147, 65, 47, 72, 94, 66, 64, 36, 87, 73, 65, 68, 63, 58, 69,
    62, 79, 54, 55, 72, 75, 69, 80, 62, 128, 62, 158, 37, 77, 139, 27, 57, 118, 110, 32, 70, 56,
    127, 72, 63, 60, 76, 138, 77, 59, 64, 140, 57, 65, 101, 132, 51, 52, 63, 78, 56, 54, 39, 85,
    63, 55, 57, 54, 255, 61, 53, 114, 47, 47, 67, 68, 61, 78, 55, 180, 54, 202, 56, 65, 122, 255,
    50, 151, 147, 35, 63, 49, 182, 60, 56, 52, 66, 119, 76, 52, 42, 117, 49, 55, 102, 120, 40, 255,
    55, 54, 49, 46, 255, 81, 57, 47, 49, 48, 220, 57, 45, 152, 40, 41, 67, 52, 50, 69, 49, 209, 50,
    221, 44, 49, 107, 204, 44, 183, 173, 27, 58, 43, 210, 49, 50, 45, 55, 104, 68, 46, 37, 106, 42,
    51, 99, 106, 34, 222, 48, 35, 42, 39, 212, 73, 49, 40, 41, 42, 175, 46, 39, 227, 35, 35, 64,
    34, 43, 60, 44, 249, 47, 255, 34, 40, 95, 161, 39, 252, 225, 21, 53, 38, 255, 40, 45, 40, 41,
    91, 60, 40, 27, 95, 36, 46, 90, 94, 30, 177, 42, 16, 37, 33, 166, 64, 42, 34, 35, 35, 141, 41,
    38, 255, 31, 30, 58, 26, 39, 53, 39, 255, 44, 233, 26, 34, 83, 127, 34, 255, 255, 16, 49, 33,
    234, 30, 40, 34, 29, 79, 54, 34, 22, 74, 30, 38, 76, 81, 26, 144, 37, 12, 31, 29, 133, 57, 37,
    29, 30, 30, 113, 41, 36, 225, 26, 26, 54, 23, 37, 47, 35, 228, 42, 198, 20, 29, 73, 99, 29,
    224, 232, 13, 45, 30, 202, 26, 35, 28, 23, 68, 50, 30, 19, 72, 25, 33, 65, 72, 23, 116, 32, 11,
    26, 24, 106, 51, 32, 25, 25, 26, 95, 41, 33, 194, 23, 23, 49, 20, 35, 43, 32, 202, 39, 171, 15,
    25, 66, 77, 26, 195, 205, 10, 43, 26, 180, 23, 33, 24, 19, 61, 46, 26, 17, 69, 22, 29, 57, 71,
    21, 96, 30, 9, 22, 21, 84, 45, 29, 22, 21, 23, 92, 38, 31, 168, 20, 20, 45, 18, 34, 39, 30,
    181, 37, 150, 12, 23, 63, 61, 23, 172, 179, 8, 43, 24, 170, 20, 32, 21, 17, 56, 42, 23, 15, 62,
    18, 26, 50, 74, 18, 84, 29, 8, 19, 18, 68, 41, 27, 19, 18,
];

/// `dred_state_r_q8` from the reference model data.
const STATE_R_Q8: [u8; 800] = [
    207, 0, 141, 141, 2, 226, 226, 98, 103, 78, 79, 160, 1, 138, 0, 251, 114, 120, 4, 203, 0, 1,
    232, 134, 192, 1, 111, 175, 223, 104, 136, 102, 201, 119, 88, 247, 114, 144, 94, 130, 0, 181,
    103, 239, 246, 0, 73, 187, 232, 254, 197, 0, 124, 123, 1, 219, 220, 79, 83, 68, 61, 146, 0,
    121, 0, 250, 97, 104, 2, 193, 0, 0, 225, 117, 181, 0, 93, 161, 216, 86, 121, 86, 190, 100, 75,
    244, 95, 128, 76, 111, 0, 168, 83, 236, 244, 0, 56, 173, 226, 254, 186, 0, 107, 104, 0, 211,
    212, 60, 65, 61, 44, 132, 0, 103, 0, 248, 79, 90, 1, 181, 0, 0, 217, 101, 169, 0, 76, 145, 208,
    69, 107, 72, 178, 81, 64, 242, 76, 112, 63, 92, 0, 153, 64, 231, 241, 0, 40, 158, 220, 253,
    174, 0, 90, 85, 0, 202, 204, 44, 49, 49, 29, 117, 0, 86, 0, 246, 63, 79, 0, 167, 0, 0, 207, 86,
    156, 0, 61, 129, 199, 54, 96, 60, 164, 63, 56, 239, 58, 97, 53, 72, 0, 137, 48, 226, 238, 0,
    26, 143, 212, 253, 161, 0, 74, 67, 0, 191, 195, 32, 38, 35, 18, 103, 0, 71, 0, 243, 49, 72, 0,
    153, 0, 0, 195, 72, 143, 0, 47, 113, 189, 41, 87, 50, 149, 48, 54, 235, 42, 85, 48, 52, 0, 121,
    35, 220, 234, 0, 15, 127, 204, 252, 147, 0, 60, 51, 0, 180, 184, 22, 27, 24, 11, 90, 0, 58, 0,
    240, 35, 68, 0, 138, 0, 0, 179, 59, 130, 0, 36, 97, 178, 31, 81, 41, 133, 34, 55, 232, 29, 76,
    49, 36, 0, 104, 24, 214, 229, 0, 8, 113, 194, 251, 134, 0, 48, 37, 0, 168, 173, 16, 20, 16, 7,
    79, 0, 48, 0, 235, 27, 70, 0, 123, 0, 0, 159, 48, 117, 0, 28, 82, 167, 23, 79, 35, 118, 23, 54,
    227, 19, 70, 48, 22, 0, 88, 19, 207, 224, 0, 6, 101, 184, 251, 121, 0, 37, 25, 0, 155, 160, 11,
    7, 10, 3, 67, 0, 41, 6, 228, 23, 82, 0, 107, 0, 0, 137, 39, 104, 0, 14, 67, 155, 11, 93, 29,
    101, 15, 50, 223, 12, 63, 60, 10, 0, 72, 10, 198, 219, 0, 4, 83, 173, 250, 106, 0, 26, 15, 0,
    141, 147, 8, 3, 6, 2, 57, 0, 37, 15, 225, 12, 65, 2, 91, 0, 0, 120, 32, 92, 0, 11, 54, 142, 6,
    76, 22, 85, 7, 36, 216, 5, 59, 46, 2, 0, 57, 4, 189, 212, 0, 2, 66, 161, 248, 92, 85, 19, 8, 8,
    128, 134, 5, 1, 3, 0, 48, 2, 28, 42, 235, 5, 52, 192, 77, 9, 0, 128, 26, 80, 7, 5, 43, 128, 3,
    62, 14, 70, 1, 24, 210, 1, 64, 37, 0, 99, 44, 0, 181, 206, 142, 0, 58, 149, 247, 81, 64, 15, 4,
    42, 114, 120, 1, 0, 2, 0, 39, 12, 17, 55, 230, 1, 39, 179, 63, 28, 7, 107, 20, 69, 16, 2, 34,
    115, 0, 49, 1, 56, 0, 15, 203, 0, 61, 27, 0, 79, 32, 0, 170, 198, 122, 0, 44, 136, 246, 66, 45,
    7, 1, 84, 100, 106, 0, 0, 1, 0, 30, 36, 10, 67, 223, 0, 28, 163, 51, 53, 43, 84, 16, 58, 30, 0,
    25, 103, 0, 36, 0, 45, 0, 8, 195, 0, 49, 18, 0, 61, 21, 0, 160, 189, 101, 0, 32, 122, 244, 51,
    25, 3, 0, 95, 85, 91, 0, 0, 0, 0, 22, 32, 6, 52, 214, 0, 18, 143, 38, 57, 59, 61, 11, 48, 19,
    0, 17, 86, 0, 24, 0, 31, 0, 2, 186, 0, 37, 9, 0, 40, 12, 0, 147, 180, 77, 0, 21, 108, 242, 36,
    11, 1, 0, 77, 69, 77, 0, 0, 0, 0, 16, 20, 4, 37, 202, 0, 9, 121, 26, 40, 44, 40, 7, 39, 10, 0,
    10, 69, 0, 13, 0, 20, 0, 0, 175, 0, 24, 3, 0, 23, 6, 0, 131, 169, 54, 0, 11, 93, 239, 24, 3, 0,
    0, 62, 55, 63, 0, 0, 0, 0, 11, 11, 2, 25, 187, 0, 3, 97, 17, 28, 31, 24, 3, 31, 4, 0, 6, 54, 0,
    6, 0, 11, 0, 0, 163, 0, 14, 0, 0, 10, 2, 0, 115, 158, 33, 0, 5, 79, 236, 14, 0, 0, 0, 48, 43,
    50, 0, 0, 0, 0, 7, 5, 1, 15, 169, 0, 1, 72, 11, 17, 21, 12, 1, 25, 1, 0, 2, 40, 0, 2, 0, 6, 0,
    0, 151, 0, 7, 0, 0, 2, 1, 0, 100, 146, 18, 0, 1, 65, 233,
];

/// `dred_state_p0_q8` from the reference model data.
const STATE_P0_Q8: [u8; 800] = [
    27, 255, 68, 67, 253, 19, 29, 100, 94, 152, 115, 82, 255, 79, 255, 2, 98, 81, 251, 53, 255,
    255, 16, 99, 64, 255, 88, 47, 17, 106, 70, 122, 29, 81, 107, 5, 85, 64, 106, 74, 255, 58, 99,
    8, 5, 255, 120, 37, 13, 1, 32, 255, 81, 79, 255, 23, 35, 116, 110, 169, 131, 96, 255, 94, 255,
    3, 112, 93, 254, 62, 255, 255, 20, 114, 75, 255, 103, 57, 21, 120, 80, 138, 35, 96, 120, 6,
    100, 75, 117, 87, 255, 68, 111, 10, 6, 255, 137, 45, 16, 1, 38, 255, 96, 94, 255, 26, 40, 134,
    128, 188, 151, 111, 255, 110, 255, 4, 126, 104, 255, 68, 255, 255, 25, 129, 87, 255, 121, 69,
    25, 136, 90, 155, 43, 112, 129, 7, 117, 87, 130, 103, 255, 79, 129, 13, 8, 255, 155, 55, 19, 1,
    45, 255, 112, 109, 255, 30, 46, 154, 147, 206, 170, 127, 255, 127, 255, 5, 141, 114, 255, 76,
    255, 255, 32, 145, 100, 255, 139, 81, 30, 151, 99, 172, 51, 129, 136, 9, 134, 98, 139, 121,
    255, 90, 147, 15, 9, 255, 175, 65, 23, 2, 53, 255, 128, 126, 255, 35, 52, 174, 168, 221, 190,
    142, 255, 145, 255, 6, 154, 120, 255, 84, 255, 255, 40, 160, 113, 255, 158, 94, 36, 166, 107,
    187, 61, 146, 139, 11, 153, 109, 145, 140, 255, 101, 164, 19, 11, 255, 195, 76, 28, 2, 62, 255,
    144, 143, 255, 41, 59, 193, 187, 232, 209, 157, 255, 163, 255, 8, 165, 124, 255, 93, 255, 255,
    50, 174, 126, 255, 174, 108, 42, 179, 112, 202, 71, 163, 138, 13, 170, 117, 144, 160, 255, 113,
    180, 22, 14, 255, 212, 86, 33, 2, 71, 255, 160, 160, 255, 49, 65, 210, 202, 240, 225, 171, 255,
    179, 255, 11, 173, 122, 255, 104, 255, 255, 64, 188, 139, 255, 189, 123, 49, 189, 113, 214, 82,
    179, 138, 15, 186, 122, 145, 180, 255, 125, 189, 26, 16, 255, 228, 95, 39, 3, 80, 255, 176,
    177, 255, 57, 73, 225, 213, 246, 241, 185, 255, 197, 230, 14, 180, 111, 255, 114, 255, 255, 82,
    201, 152, 255, 198, 138, 57, 204, 102, 225, 95, 194, 143, 17, 200, 129, 132, 206, 255, 138,
    205, 31, 19, 255, 243, 110, 45, 3, 91, 255, 192, 195, 255, 66, 81, 238, 230, 250, 252, 198,
    255, 214, 194, 16, 200, 127, 253, 124, 255, 255, 97, 212, 164, 255, 217, 153, 66, 221, 116,
    233, 108, 215, 160, 21, 219, 133, 148, 235, 255, 151, 223, 36, 23, 255, 253, 126, 53, 4, 103,
    109, 203, 210, 210, 75, 89, 249, 247, 253, 255, 207, 235, 228, 153, 11, 219, 141, 34, 136, 208,
    254, 86, 220, 176, 212, 236, 170, 75, 238, 130, 240, 122, 242, 178, 24, 238, 128, 158, 255, 97,
    165, 246, 41, 27, 66, 255, 134, 61, 4, 112, 128, 214, 225, 152, 85, 98, 254, 255, 254, 255,
    217, 201, 238, 138, 13, 237, 156, 42, 147, 171, 214, 105, 227, 187, 193, 250, 185, 85, 253,
    144, 245, 136, 255, 195, 28, 252, 132, 173, 255, 114, 177, 255, 47, 31, 79, 255, 150, 69, 5,
    126, 149, 230, 242, 109, 96, 109, 255, 255, 255, 255, 226, 160, 246, 125, 17, 254, 171, 52,
    160, 140, 151, 129, 236, 198, 169, 255, 198, 94, 255, 160, 250, 149, 255, 212, 32, 255, 143,
    189, 255, 131, 192, 255, 54, 36, 95, 255, 165, 79, 6, 142, 175, 244, 254, 100, 109, 119, 255,
    255, 255, 255, 233, 166, 250, 141, 22, 255, 189, 65, 174, 135, 134, 157, 243, 208, 187, 255,
    213, 107, 255, 178, 253, 167, 255, 233, 38, 255, 159, 207, 255, 154, 209, 255, 62, 42, 115,
    255, 182, 90, 7, 160, 203, 253, 255, 115, 123, 130, 255, 255, 255, 255, 240, 185, 252, 159, 29,
    255, 209, 80, 189, 154, 150, 186, 249, 217, 207, 255, 227, 123, 255, 198, 255, 185, 255, 254,
    44, 255, 178, 228, 255, 180, 223, 255, 73, 48, 139, 255, 202, 102, 9, 178, 230, 255, 255, 130,
    137, 141, 255, 255, 255, 255, 245, 204, 254, 176, 37, 255, 227, 99, 203, 172, 167, 214, 253,
    225, 226, 255, 238, 139, 255, 217, 255, 202, 255, 255, 52, 255, 196, 248, 255, 206, 236, 255,
    84, 55, 165, 255, 222, 114, 10, 197, 253, 255, 255, 145, 151, 152, 255, 255, 255, 255, 249,
    221, 255, 194, 48, 255, 244, 120, 215, 189, 183, 237, 255, 231, 243, 255, 248, 155, 255, 234,
    255, 218, 255, 255, 59, 255, 215, 255, 255, 232, 246, 255, 96, 62, 193, 255, 240, 127, 12,
];

// ---------------------------------------------------------------------------
// Stage 2: RDOVAE feature decoder
// ---------------------------------------------------------------------------

/// LPCNet features per 10 ms frame (`DRED_NUM_FEATURES`).
const FEATURE_DIM: usize = 20;
/// Width of one RDOVAE decoder hidden state (`DEC_GRU*_STATE_SIZE`).
const DEC_HIDDEN: usize = 64;
/// Number of GRU/GLU/conv stages in the RDOVAE decoder.
const DEC_STAGES: usize = 5;
/// Convolution delay line length (`DEC_CONV*_STATE_SIZE`).
const DEC_CONV_STATE: usize = 32;

#[path = "dred_rdovae_data.rs"]
mod rdovae_data;

mod audio;
mod audio_model;

pub use audio::{DredPlc, DRED_PLC_SAMPLE_RATE};
pub use audio_model::DredAudioModel;

use rdovae_data::MODEL;

/// One affine layer of the RDOVAE decoder, mirroring libopus `LinearLayer`.
///
/// The reference build defines `DISABLE_DEBUG_FLOAT`, so only two layers carry
/// float weights; the rest run on int8 weights with a per-output scale. A
/// layer uses exactly one of `weights` and `weights_i8`, like libopus
/// `compute_linear()`.
pub(crate) struct Linear {
    pub bias: &'static [f32],
    /// Float weights, when the layer has them.
    pub weights: &'static [f32],
    /// Quantized weights, in 8x4 blocks as the NEON kernels read them. Dense
    /// layers index as `w[((output/8)*(inputs/4) + input/4)*32
    /// + (output%8)*4 + input%4]`; sparse layers hold one 32-value block per
    /// `(8 outputs, 4 inputs)` pair selected by `idx`.
    pub weights_i8: &'static [i8],
    /// Per-output dequantization scale for `weights_i8`.
    pub scale: &'static [f32],
    /// Sparse block positions grouped by 8 outputs; empty for dense layers.
    pub idx: &'static [i32],
    pub nb_inputs: usize,
    pub nb_outputs: usize,
}

/// The RDOVAE decoder weights (`RDOVAEDec` in libopus).
pub(crate) struct RdovaeDec {
    dec_dense1: Linear,
    dec_glu1: Linear,
    dec_glu2: Linear,
    dec_glu3: Linear,
    dec_glu4: Linear,
    dec_glu5: Linear,
    dec_hidden_init: Linear,
    dec_output: Linear,
    dec_conv_dense1: Linear,
    dec_conv_dense2: Linear,
    dec_conv_dense3: Linear,
    dec_conv_dense4: Linear,
    dec_conv_dense5: Linear,
    dec_gru_init: Linear,
    dec_gru1_input: Linear,
    dec_gru1_recurrent: Linear,
    dec_gru2_input: Linear,
    dec_gru2_recurrent: Linear,
    dec_gru3_input: Linear,
    dec_gru3_recurrent: Linear,
    dec_gru4_input: Linear,
    dec_gru4_recurrent: Linear,
    dec_gru5_input: Linear,
    dec_gru5_recurrent: Linear,
    dec_conv1: Linear,
    dec_conv2: Linear,
    dec_conv3: Linear,
    dec_conv4: Linear,
    dec_conv5: Linear,
}

/// LPCNet features produced by the RDOVAE decoder for one DRED payload.
///
/// The decoder emits four 10 ms frames per latent vector, so the first
/// `4 * 20 * nb_latents` values are meaningful, in the same memory order as
/// libopus writes them (the four frames of a quadruple are stored in reverse
/// order). The rest of the array stays zero.
///
/// Synthesizing audio from these features (LPCNet PLC and FARGAN) is not
/// implemented; this is the deepest DRED stage available in this crate.
#[derive(Debug, Clone)]
pub struct DredFeatures {
    /// Feature frames in decoder output order; see the struct docs for which
    /// entries are meaningful.
    pub data: [f32; 2 * NUM_REDUNDANCY_FRAMES * FEATURE_DIM],
}

/// Run the RDOVAE decoder on an entropy-decoded payload.
///
/// This is `DRED_rdovae_decode_all()` from libopus `dnn/dred_rdovae_dec.c`:
/// the 50-value state initializes the five GRU states and each latent vector
/// produces a quadruple of feature frames. The arithmetic follows the
/// reference build (fused multiply-add order, the NEON tanh/sigmoid
/// approximations and the `FRECPE` reciprocal estimate), so the output
/// matches it bit for bit.
///
/// Returns [`Error::InvalidPacket`] if `nb_latents` exceeds the format limit
/// and [`Error::CorruptStream`] if the state or a latent is not finite.
pub fn synthesize_features(payload: &DredPayload) -> Result<DredFeatures> {
    if payload.nb_latents > MAX_LATENTS {
        return Err(Error::InvalidPacket);
    }
    if payload.state.iter().any(|v| !v.is_finite())
        || payload.latents[..payload.nb_latents]
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err(Error::CorruptStream);
    }

    let mut state = RdovaeDecState::new();
    init_states(&mut state, &payload.state);

    let mut features = DredFeatures {
        data: [0.0; 2 * NUM_REDUNDANCY_FRAMES * FEATURE_DIM],
    };
    for (k, latent) in payload.latents.iter().take(payload.nb_latents).enumerate() {
        let start = 4 * FEATURE_DIM * k;
        decode_qframe(
            &mut state,
            &mut features.data[start..start + 4 * FEATURE_DIM],
            latent,
        );
    }
    Ok(features)
}

/// Running state of the RDOVAE decoder (`RDOVAEDecState`).
struct RdovaeDecState {
    initialized: bool,
    gru: [[f32; DEC_HIDDEN]; DEC_STAGES],
    conv: [[f32; DEC_CONV_STATE]; DEC_STAGES],
}

impl RdovaeDecState {
    fn new() -> Self {
        Self {
            initialized: false,
            gru: [[0.0; DEC_HIDDEN]; DEC_STAGES],
            conv: [[0.0; DEC_CONV_STATE]; DEC_STAGES],
        }
    }
}

/// `dred_rdovae_dec_init_states()`: initialize the GRU states from the
/// entropy-decoded state vector.
fn init_states(state: &mut RdovaeDecState, initial_state: &[f32; STATE_DIM]) {
    let mut hidden = [0.0f32; 128];
    let mut init = [0.0f32; 320];
    dense(
        &MODEL.dec_hidden_init,
        &mut hidden,
        initial_state,
        Activation::Tanh,
    );
    dense(&MODEL.dec_gru_init, &mut init, &hidden, Activation::Tanh);
    for (k, gru) in state.gru.iter_mut().enumerate() {
        gru.copy_from_slice(&init[k * DEC_HIDDEN..(k + 1) * DEC_HIDDEN]);
    }
    state.initialized = false;
}

/// `dred_rdovae_decode_qframe()`: one latent vector to four feature frames.
fn decode_qframe(state: &mut RdovaeDecState, qframe: &mut [f32], latent: &[f32; LATENT_DIM + 1]) {
    // buffer[] is the growing concatenation of every stage output, exactly as
    // in the C code: [dense1, glu1, conv1, glu2, conv2, ...].
    let mut buffer = [0.0f32; 576];
    let mut conv_in = [0.0f32; 128];

    // conv1_cond_init(): the delay lines are cleared before the first frame.
    if !state.initialized {
        for mem in state.conv.iter_mut() {
            *mem = [0.0; DEC_CONV_STATE];
        }
    }

    dense(
        &MODEL.dec_dense1,
        &mut buffer[0..96],
        latent,
        Activation::Tanh,
    );

    gru(
        &MODEL.dec_gru1_input,
        &MODEL.dec_gru1_recurrent,
        &mut state.gru[0],
        &buffer[0..96],
    );
    glu(&MODEL.dec_glu1, &mut buffer[96..160], &state.gru[0]);
    dense(
        &MODEL.dec_conv_dense1,
        &mut conv_in[0..32],
        &buffer[0..160],
        Activation::Tanh,
    );
    conv1d(
        &MODEL.dec_conv1,
        &mut buffer[160..192],
        &mut state.conv[0],
        &conv_in[0..32],
    );

    gru(
        &MODEL.dec_gru2_input,
        &MODEL.dec_gru2_recurrent,
        &mut state.gru[1],
        &buffer[0..192],
    );
    glu(&MODEL.dec_glu2, &mut buffer[192..256], &state.gru[1]);
    dense(
        &MODEL.dec_conv_dense2,
        &mut conv_in[0..32],
        &buffer[0..256],
        Activation::Tanh,
    );
    conv1d(
        &MODEL.dec_conv2,
        &mut buffer[256..288],
        &mut state.conv[1],
        &conv_in[0..32],
    );

    gru(
        &MODEL.dec_gru3_input,
        &MODEL.dec_gru3_recurrent,
        &mut state.gru[2],
        &buffer[0..288],
    );
    glu(&MODEL.dec_glu3, &mut buffer[288..352], &state.gru[2]);
    dense(
        &MODEL.dec_conv_dense3,
        &mut conv_in[0..32],
        &buffer[0..352],
        Activation::Tanh,
    );
    conv1d(
        &MODEL.dec_conv3,
        &mut buffer[352..384],
        &mut state.conv[2],
        &conv_in[0..32],
    );

    gru(
        &MODEL.dec_gru4_input,
        &MODEL.dec_gru4_recurrent,
        &mut state.gru[3],
        &buffer[0..384],
    );
    glu(&MODEL.dec_glu4, &mut buffer[384..448], &state.gru[3]);
    dense(
        &MODEL.dec_conv_dense4,
        &mut conv_in[0..32],
        &buffer[0..448],
        Activation::Tanh,
    );
    conv1d(
        &MODEL.dec_conv4,
        &mut buffer[448..480],
        &mut state.conv[3],
        &conv_in[0..32],
    );

    gru(
        &MODEL.dec_gru5_input,
        &MODEL.dec_gru5_recurrent,
        &mut state.gru[4],
        &buffer[0..480],
    );
    glu(&MODEL.dec_glu5, &mut buffer[480..544], &state.gru[4]);
    dense(
        &MODEL.dec_conv_dense5,
        &mut conv_in[0..32],
        &buffer[0..544],
        Activation::Tanh,
    );
    conv1d(
        &MODEL.dec_conv5,
        &mut buffer[544..576],
        &mut state.conv[4],
        &conv_in[0..32],
    );

    dense(
        &MODEL.dec_output,
        qframe,
        &buffer[0..576],
        Activation::Linear,
    );

    state.initialized = true;
}

#[derive(Clone, Copy)]
enum Activation {
    Linear,
    Tanh,
    Sigmoid,
}

/// `compute_generic_dense()`: affine layer followed by an activation.
fn dense(layer: &Linear, out: &mut [f32], input: &[f32], activation: Activation) {
    linear(layer, out, input);
    let out = &mut out[..layer.nb_outputs];
    match activation {
        Activation::Linear => {}
        Activation::Tanh => vec_tanh(out),
        Activation::Sigmoid => vec_sigmoid(out),
    }
}

/// `compute_linear()`: matrix-vector product plus bias.
fn linear(layer: &Linear, out: &mut [f32], input: &[f32]) {
    if !layer.weights.is_empty() {
        sgemv(layer, out, input);
    } else if layer.idx.is_empty() {
        cgemv8x4(layer, out, input);
    } else {
        sparse_cgemv8x4(layer, out, input);
    }
    for i in 0..layer.nb_outputs {
        out[i] += layer.bias[i];
    }
}

/// Quantize a vector to int8 exactly like the NEON kernels:
/// `vcvtnq_s32_f32(127*x)` (round to nearest, ties to even), then a truncating
/// narrow to int16 and to int8.
fn quantize_i8(input: &[f32], x: &mut [i8]) {
    for (dst, &v) in x.iter_mut().zip(input) {
        *dst = (127.0 * v).round_ties_even() as i32 as i16 as i8;
    }
}

/// Dense int8 matrix-vector product, `cgemv8x4()` from `dnn/vec_neon.h`.
///
/// The integer dot products are exact, so only the quantization and the final
/// `float(acc) * scale` matter for bit exactness.
fn cgemv8x4(layer: &Linear, out: &mut [f32], input: &[f32]) {
    let rows = layer.nb_outputs;
    let cols = layer.nb_inputs;
    let mut x = [0i8; 2048];
    quantize_i8(&input[..cols], &mut x[..cols]);
    let w = layer.weights_i8;
    for i in (0..rows).step_by(8) {
        let mut acc = [0i32; 8];
        for jb in 0..cols / 4 {
            let base = ((i / 8) * (cols / 4) + jb) * 32;
            for (lane, a) in acc.iter_mut().enumerate() {
                for q in 0..4 {
                    *a += (w[base + lane * 4 + q] as i32) * (x[4 * jb + q] as i32);
                }
            }
        }
        for (lane, a) in acc.iter().enumerate() {
            out[i + lane] = (*a as f32) * layer.scale[i + lane];
        }
    }
}

/// Sparse int8 matrix-vector product, `sparse_cgemv8x4()` from
/// `dnn/vec_neon.h`.
fn sparse_cgemv8x4(layer: &Linear, out: &mut [f32], input: &[f32]) {
    let rows = layer.nb_outputs;
    let mut x = [0i8; 2048];
    quantize_i8(&input[..layer.nb_inputs], &mut x[..layer.nb_inputs]);
    let mut w = 0;
    let mut idx = layer.idx.iter();
    for i in (0..rows).step_by(8) {
        let blocks = *idx.next().expect("sparse index has a block count") as usize;
        let mut acc = [0i32; 8];
        for _ in 0..blocks {
            let pos = *idx.next().expect("sparse index has a block position") as usize;
            for (lane, a) in acc.iter_mut().enumerate() {
                for q in 0..4 {
                    *a += (layer.weights_i8[w + lane * 4 + q] as i32) * (x[pos + q] as i32);
                }
            }
            w += 32;
        }
        for (lane, a) in acc.iter().enumerate() {
            out[i + lane] = (*a as f32) * layer.scale[i + lane];
        }
    }
}

/// Dense float matrix-vector product, `sgemv()` from `dnn/vec_neon.h`.
///
/// The output is computed 16 (or 8) lanes at a time with one fused
/// multiply-add per input, in increasing input order, matching the NEON
/// kernel's accumulation order exactly.
fn sgemv(layer: &Linear, out: &mut [f32], input: &[f32]) {
    let rows = layer.nb_outputs;
    let cols = layer.nb_inputs;
    let w = layer.weights;
    if rows.is_multiple_of(16) {
        for i in (0..rows).step_by(16) {
            let mut y = [0.0f32; 16];
            for (j, &xj) in input[..cols].iter().enumerate() {
                let base = j * rows + i;
                for (k, yk) in y.iter_mut().enumerate() {
                    *yk = w[base + k].mul_add(xj, *yk);
                }
            }
            out[i..i + 16].copy_from_slice(&y);
        }
    } else if rows.is_multiple_of(8) {
        for i in (0..rows).step_by(8) {
            let mut y = [0.0f32; 8];
            for (j, &xj) in input[..cols].iter().enumerate() {
                let base = j * rows + i;
                for (k, yk) in y.iter_mut().enumerate() {
                    *yk = w[base + k].mul_add(xj, *yk);
                }
            }
            out[i..i + 8].copy_from_slice(&y);
        }
    } else {
        for i in 0..rows {
            let mut acc = 0.0f32;
            for (j, &xj) in input[..cols].iter().enumerate() {
                acc = w[j * rows + i].mul_add(xj, acc);
            }
            out[i] = acc;
        }
    }
}

/// `compute_generic_gru()`: one GRU step, updating `state` in place.
fn gru(
    input_layer: &Linear,
    recurrent_layer: &Linear,
    state: &mut [f32; DEC_HIDDEN],
    input: &[f32],
) {
    let n = DEC_HIDDEN;
    let mut zrh = [0.0f32; 3 * DEC_HIDDEN];
    let mut recur = [0.0f32; 3 * DEC_HIDDEN];
    linear(input_layer, &mut zrh, input);
    linear(recurrent_layer, &mut recur, state);
    for i in 0..2 * n {
        zrh[i] += recur[i];
    }
    vec_sigmoid(&mut zrh[..2 * n]);
    for i in 0..n {
        zrh[2 * n + i] = recur[2 * n + i].mul_add(zrh[n + i], zrh[2 * n + i]);
    }
    vec_tanh(&mut zrh[2 * n..]);
    for i in 0..n {
        let z = zrh[i];
        let t = (1.0 - z) * zrh[2 * n + i];
        state[i] = z.mul_add(state[i], t);
    }
}

/// `compute_glu()`: affine layer, sigmoid gate, multiply with the input.
fn glu(layer: &Linear, out: &mut [f32], input: &[f32]) {
    let n = layer.nb_outputs;
    let mut act = [0.0f32; 64];
    dense(layer, &mut act, input, Activation::Sigmoid);
    for i in 0..n {
        out[i] = input[i] * act[i];
    }
}

/// `compute_generic_conv1d()`: affine layer over the delay line plus input.
fn conv1d(layer: &Linear, out: &mut [f32], mem: &mut [f32], input: &[f32]) {
    let input_size = input.len();
    let mem_size = layer.nb_inputs - input_size;
    let mut tmp = [0.0f32; 128];
    tmp[..mem_size].copy_from_slice(&mem[..mem_size]);
    tmp[mem_size..layer.nb_inputs].copy_from_slice(input);
    linear(layer, out, &tmp[..layer.nb_inputs]);
    vec_tanh(&mut out[..layer.nb_outputs]);
    mem[..mem_size].copy_from_slice(&tmp[input_size..layer.nb_inputs]);
}

/// `vec_tanh()` from `dnn/vec_neon.h`.
fn vec_tanh(x: &mut [f32]) {
    let n = x.len();
    let mut i = 0;
    while i + 3 < n {
        for v in &mut x[i..i + 4] {
            *v = tanh4_approx(*v);
        }
        i += 4;
    }
    while i < n {
        let ex2 = lpcnet_exp(2.0 * x[i]);
        x[i] = (ex2 - 1.0) / (ex2 + 1.0);
        i += 1;
    }
}

/// `vec_sigmoid()` from `dnn/vec_neon.h`.
fn vec_sigmoid(x: &mut [f32]) {
    let n = x.len();
    let mut i = 0;
    while i + 3 < n {
        for v in &mut x[i..i + 4] {
            *v = sigmoid4_approx(*v);
        }
        i += 4;
    }
    while i < n {
        let ex = lpcnet_exp(x[i]);
        x[i] = ex / (ex + 1.0);
        i += 1;
    }
}

/// One lane of `tanh4_approx()`.
fn tanh4_approx(x: f32) -> f32 {
    const N0: f32 = 952.528_015_14;
    const N1: f32 = 96.392_356_87;
    const N2: f32 = 0.608_630_42;
    const D0: f32 = 952.723_999_02;
    const D1: f32 = 413.368_011_47;
    const D2: f32 = 11.886_009_22;
    let x2 = x * x;
    let num = x2.mul_add(N2.mul_add(x2, N1), N0);
    let den = x2.mul_add(D2.mul_add(x2, D1), D0);
    let num = num * x;
    let den = vrecpe(den);
    (num * den).clamp(-1.0, 1.0)
}

/// One lane of `sigmoid4_approx()`.
fn sigmoid4_approx(x: f32) -> f32 {
    const N0: f32 = 238.132_003_78;
    const N1: f32 = 6.024_522_30;
    const N2: f32 = 0.009_509_85;
    const D0: f32 = 952.723_999_02;
    const D1: f32 = 103.342_002_87;
    const D2: f32 = 0.742_875_58;
    let x2 = x * x;
    let num = x2.mul_add(N2.mul_add(x2, N1), N0);
    let den = x2.mul_add(D2.mul_add(x2, D1), D0);
    let num = num * x;
    let den = vrecpe(den);
    num.mul_add(den, 0.5).clamp(0.0, 1.0)
}

/// `exp4_approx()` from `dnn/vec_neon.h`, one lane. Only used by the scalar
/// tail of [`vec_tanh`]/[`vec_sigmoid`].
fn lpcnet_exp(x: f32) -> f32 {
    let x = x.clamp(-88.0, 88.0);
    let x = 1.442_695_04f32.mul_add(x, 127.0);
    let i = x as i32;
    let mut x = x - i as f32;
    let y = 0.078_024_523f32.mul_add(x, 0.226_067_16);
    let y = x.mul_add(y, 0.695_833_54);
    x = 0.999_925_22f32.mul_add(x, y);
    x * f32::from_bits((i as u32) << 23)
}

/// AArch64 `FRECPE` reciprocal estimate (`vrecpeq_f32()`).
///
/// The estimate is a table lookup on the top 8 mantissa bits with the result
/// exponent `253 - exponent`, as specified by the architecture. Only finite
/// positive normals occur in the RDOVAE decoder (the denominators of the
/// activation approximations are at least 952).
fn vrecpe(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xff;
    if exp == 0 {
        return if bits << 1 == 0 {
            f32::INFINITY
        } else {
            f32::MAX
        };
    }
    if exp == 0xff {
        return if bits & 0x7f_ffff == 0 { 0.0 } else { f32::NAN };
    }
    if exp > 253 {
        return f32::from_bits(1);
    }
    let frac = ((bits >> 15) & 0xff) as usize;
    f32::from_bits(((253 - exp) << 23) | ((RECIP_ESTIMATE[frac] as u32) << 15))
}

/// 8-bit FRECPE mantissa estimates, indexed by the top 8 mantissa bits.
const RECIP_ESTIMATE: [u8; 256] = [
    255, 253, 251, 249, 247, 245, 243, 241, 240, 238, 236, 234, 232, 230, 229, 227, 225, 223, 221,
    220, 218, 216, 215, 213, 211, 210, 208, 206, 205, 203, 201, 200, 198, 197, 195, 194, 192, 191,
    189, 188, 186, 185, 183, 182, 180, 179, 177, 176, 174, 173, 172, 170, 169, 167, 166, 165, 163,
    162, 161, 159, 158, 157, 156, 154, 153, 152, 150, 149, 148, 147, 145, 144, 143, 142, 141, 139,
    138, 137, 136, 135, 134, 132, 131, 130, 129, 128, 127, 126, 124, 123, 122, 121, 120, 119, 118,
    117, 116, 115, 114, 113, 112, 111, 110, 109, 108, 107, 106, 105, 104, 103, 102, 101, 100, 99,
    98, 97, 96, 95, 94, 93, 92, 91, 90, 89, 88, 88, 87, 86, 85, 84, 83, 82, 81, 81, 80, 79, 78, 77,
    76, 75, 75, 74, 73, 72, 71, 70, 70, 69, 68, 67, 66, 66, 65, 64, 63, 63, 62, 61, 60, 59, 59, 58,
    57, 56, 56, 55, 54, 53, 53, 52, 51, 51, 50, 49, 48, 48, 47, 46, 46, 45, 44, 44, 43, 42, 42, 41,
    40, 40, 39, 38, 38, 37, 36, 36, 35, 34, 34, 33, 32, 32, 31, 30, 30, 29, 29, 28, 27, 27, 26, 26,
    25, 24, 24, 23, 23, 22, 21, 21, 20, 20, 19, 18, 18, 17, 17, 16, 16, 15, 15, 14, 13, 13, 12, 12,
    11, 11, 10, 10, 9, 9, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extensions::ExtensionIter;
    use crate::packet::Packet;

    /// Last DRED packet of the reference stream (packet 49 of
    /// `tools/gen_dred_reference.c`, 76 bytes).
    const DRED_PACKET_HEX: &str =
        "6b41203f7b331ec63d61823ddbc2f9bb5cb09d878e8ac0741bd8e7984c7bbd45\
         037ab0e9ec8b7746724296e8fc440c9a315f885cf714d61652de929531718790\
         3723530f9428f7a29f211da8";

    /// Reference output of the C tool for this packet.
    const EXPECTED_OFFSET: i32 = 10;
    const EXPECTED_NB_LATENTS: usize = 4;
    const EXPECTED_STATE_HASH: u64 = 0x17b0_6478_1d73_e322;
    const EXPECTED_LATENTS_HASH: u64 = 0xd9ab_94c3_0f34_2e69;
    /// FNV-1a of the first `2*nb_latents*20` feature values, as printed by the
    /// C reference tool (`hash features f186d986093a7a8f`).
    const EXPECTED_FEATURES_HASH: u64 = 0xf186_d986_093a_7a8f;
    /// FNV-1a of all `4*nb_latents*20` feature values the decoder writes,
    /// from a full dump of the C reference build.
    const EXPECTED_FEATURES_HASH_ALL: u64 = 0xc640_a8ea_736a_e34e;

    fn hex(s: &str) -> Vec<u8> {
        let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    /// FNV-1a over the native-endian bytes of the floats, like the C tool.
    fn hash_floats(values: &[f32]) -> u64 {
        let mut h = FNV_INIT;
        for v in values {
            h = fnv1a(h, &v.to_ne_bytes());
        }
        h
    }

    const FNV_INIT: u64 = 0xcbf2_9ce4_8422_2325;

    fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// The embedded tables must be byte-for-byte the reference arrays.
    #[test]
    fn stats_tables_match_reference_data() {
        assert_eq!(
            fnv1a(FNV_INIT, &LATENT_QUANT_SCALES_Q8),
            0x6236_b710_eaf1_37bb
        );
        assert_eq!(fnv1a(FNV_INIT, &LATENT_R_Q8), 0x0815_8590_dd01_0910);
        assert_eq!(fnv1a(FNV_INIT, &LATENT_P0_Q8), 0x00ec_0fd7_ceb2_456a);
        assert_eq!(
            fnv1a(FNV_INIT, &STATE_QUANT_SCALES_Q8),
            0x329d_64ea_bdb9_b13b
        );
        assert_eq!(fnv1a(FNV_INIT, &STATE_R_Q8), 0x32a8_8ca9_93a2_3700);
        assert_eq!(fnv1a(FNV_INIT, &STATE_P0_Q8), 0x4aba_c85b_aa22_8855);
    }

    fn payload_of(packet_hex: &str) -> Vec<u8> {
        let packet = hex(packet_hex);
        let p = Packet::parse(&packet).unwrap();
        let mut iter: ExtensionIter<'_> = p.extensions();
        iter.find(DRED_EXTENSION_ID)
            .unwrap()
            .expect("packet has a DRED extension")
            .data
            .to_vec()
    }

    fn packet_with_padding(area: &[u8], frames: u8) -> Vec<u8> {
        // Code 3, padding, no frame bytes, 20 ms SILK NB frames (TOC 0x0b).
        let mut p = vec![0x0bu8, 0x40 | frames, area.len() as u8];
        p.extend_from_slice(area);
        p
    }

    #[test]
    fn parse_packet_finds_the_payload() {
        let packet = hex(DRED_PACKET_HEX);
        let p = Packet::parse(&packet).unwrap();
        let dred = parse_packet(&p).unwrap().expect("packet has DRED");
        assert_eq!(dred.offset, EXPECTED_OFFSET);
        assert_eq!(dred.nb_latents, EXPECTED_NB_LATENTS);
        assert_eq!(hash_floats(&dred.state), EXPECTED_STATE_HASH);
        assert_eq!(
            hash_floats(&dred.latents[..dred.nb_latents].concat()),
            EXPECTED_LATENTS_HASH
        );
    }

    #[test]
    fn parse_packet_ignores_wrong_version_and_adds_frame_offset() {
        let payload = payload_of(DRED_PACKET_HEX);
        assert_eq!(&payload[..2], b"D\x0c");

        // A 20 ms frame is 8 units of 2.5 ms.
        let good = {
            let mut area = vec![0xfcu8];
            area.extend_from_slice(&payload);
            area
        };
        // Wrong version first (framed with L=1 so the area continues), then
        // a good entry in frame 1 of a two-frame packet.
        let mut area = vec![0xfdu8, 2, b'D', 0x0b, 0x02];
        area.extend_from_slice(&good);
        let packet = packet_with_padding(&area, 2);
        let p = Packet::parse(&packet).unwrap();
        let dred = parse_packet(&p).unwrap().expect("second entry is DRED");
        // The payload gives offset 10 in frame 0; frame 1 of a 20 ms packet
        // adds 8 units of 2.5 ms.
        assert_eq!(dred.offset, EXPECTED_OFFSET + 8);
        assert_eq!(dred.nb_latents, EXPECTED_NB_LATENTS);

        // No DRED entry at all.
        let packet = packet_with_padding(&[0xfdu8, 2, b'D', 0x0b], 1);
        let p = Packet::parse(&packet).unwrap();
        assert!(parse_packet(&p).unwrap().is_none());

        // A malformed extension area before a usable entry is an error.
        let packet = packet_with_padding(&[0x81], 1);
        let p = Packet::parse(&packet).unwrap();
        assert_eq!(parse_packet(&p).unwrap_err(), Error::InvalidPacket);
    }

    #[test]
    fn rejects_bad_prefix() {
        assert_eq!(parse(&[]).unwrap_err(), Error::Truncated);
        assert_eq!(parse(b"D").unwrap_err(), Error::Truncated);
        assert_eq!(parse(b"X\x0c\x00").unwrap_err(), Error::InvalidPacket);
        assert_eq!(parse(b"D\x0b\x00").unwrap_err(), Error::Unsupported);
        assert_eq!(parse(b"D\x0c").unwrap_err(), Error::Truncated);
    }

    #[test]
    fn truncated_payload_is_an_error_not_a_panic() {
        let payload = payload_of(DRED_PACKET_HEX);
        for n in 0..payload.len() {
            // Any prefix may decode (the range coder reads zeros past the
            // end) but none may panic.
            let _ = parse(&payload[..n]);
        }
        // Two payload bytes cannot even hold the header.
        assert_eq!(parse(&payload[..4]).unwrap_err(), Error::Truncated);
    }

    #[test]
    fn matches_reference_decoder() {
        let payload = payload_of(DRED_PACKET_HEX);
        assert_eq!(&payload[..2], b"D\x0c");

        // The reference tool calls opus_dred_parse(FS, FS) for this packet:
        // 48000 samples at 48 kHz -> 100 features of 10 ms.
        let dred = parse_with_limits(&payload, 100, 0).unwrap();
        assert_eq!(dred.offset, EXPECTED_OFFSET);
        assert_eq!(dred.nb_latents, EXPECTED_NB_LATENTS);
        assert_eq!(hash_floats(&dred.state), EXPECTED_STATE_HASH);
        assert_eq!(
            hash_floats(&dred.latents[..dred.nb_latents].concat()),
            EXPECTED_LATENTS_HASH
        );

        // The uncapped entry point decodes the same vectors: the payload runs
        // out of bits first.
        let full = parse(&payload).unwrap();
        assert_eq!(full.offset, EXPECTED_OFFSET);
        assert_eq!(full.nb_latents, EXPECTED_NB_LATENTS);
        assert_eq!(hash_floats(&full.state), EXPECTED_STATE_HASH);
        assert_eq!(
            hash_floats(&full.latents[..full.nb_latents].concat()),
            EXPECTED_LATENTS_HASH
        );
    }

    #[test]
    fn rdovae_features_match_reference() {
        let payload = payload_of(DRED_PACKET_HEX);
        let dred = parse_with_limits(&payload, 100, 0).unwrap();
        let features = synthesize_features(&dred).unwrap();

        // The C tool hashes 2*nb_latents feature frames...
        let tool_len = 2 * dred.nb_latents * FEATURE_DIM;
        assert_eq!(
            hash_floats(&features.data[..tool_len]),
            EXPECTED_FEATURES_HASH
        );

        // ... while the decoder writes four frames per latent. The full-array
        // hash covers everything the reference build produced.
        let all_len = 4 * dred.nb_latents * FEATURE_DIM;
        assert_eq!(
            hash_floats(&features.data[..all_len]),
            EXPECTED_FEATURES_HASH_ALL
        );

        // Spot-check the first frame against the reference dump.
        let expected = [
            0x4142_6addu32,
            0x3ea6_376a,
            0x3f33_f14a,
            0xbf5e_8314,
            0xbe8e_2a2b,
        ];
        for (got, want) in features.data.iter().zip(expected) {
            assert_eq!(got.to_bits(), want);
        }
    }

    #[test]
    fn rdovae_features_shape_and_finiteness() {
        let payload = payload_of(DRED_PACKET_HEX);
        let dred = parse(&payload).unwrap();
        let features = synthesize_features(&dred).unwrap();

        let used = 4 * FEATURE_DIM * dred.nb_latents;
        assert!(features.data[..used].iter().all(|v| v.is_finite()));
        // Latent vectors beyond nb_latents are never decoded into the array.
        assert!(features.data[used..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn rdovae_rejects_invalid_input() {
        let payload = payload_of(DRED_PACKET_HEX);

        // A payload claiming more latent vectors than the format allows.
        let mut dred = parse(&payload).unwrap();
        dred.nb_latents = MAX_LATENTS + 1;
        assert_eq!(
            synthesize_features(&dred).unwrap_err(),
            Error::InvalidPacket
        );

        // Non-finite network inputs are rejected before inference.
        let mut dred = parse(&payload).unwrap();
        dred.state[7] = f32::NAN;
        assert_eq!(
            synthesize_features(&dred).unwrap_err(),
            Error::CorruptStream
        );

        let mut dred = parse(&payload).unwrap();
        dred.latents[0][3] = f32::INFINITY;
        assert_eq!(
            synthesize_features(&dred).unwrap_err(),
            Error::CorruptStream
        );

        // No latents: a valid payload that produces an all-zero feature array.
        let mut dred = parse(&payload).unwrap();
        dred.nb_latents = 0;
        let features = synthesize_features(&dred).unwrap();
        assert!(features.data.iter().all(|&v| v == 0.0));

        // A truncated payload never reaches the network.
        assert_eq!(parse(&payload[..4]).unwrap_err(), Error::Truncated);
    }
}
