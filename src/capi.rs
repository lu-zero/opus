//! C API (feature `capi`).
//!
//! The ABI is declared in `include/opus_rs.h`.  Handles are opaque and every
//! function is `unsafe extern "C"`; the safe Rust API stays the primary one.
//!
//! The C library is named `opus_rs` so it can be installed next to the
//! reference `libopus` without clashing.

#![allow(clippy::missing_safety_doc)]

use std::os::raw::c_int;
use std::ptr;

use crate::decoder::OpusDecoder;
use crate::error::Error;
use crate::multistream::MultistreamDecoder;
use crate::opus_head::OpusHead;

/// Success.
pub const OPUS_RS_OK: c_int = 0;
/// Invalid argument or configuration.
pub const OPUS_RS_BAD_ARG: c_int = -1;
/// Malformed Opus packet.
pub const OPUS_RS_INVALID_PACKET: c_int = -2;
/// Valid input using an unsupported feature.
pub const OPUS_RS_UNSUPPORTED: c_int = -3;
/// Output buffer too small.
pub const OPUS_RS_BUFFER_TOO_SMALL: c_int = -4;
/// Internal error.
pub const OPUS_RS_INTERNAL: c_int = -5;

fn error_code(error: Error) -> c_int {
    match error {
        Error::InvalidPacket | Error::Truncated | Error::CorruptStream => OPUS_RS_INVALID_PACKET,
        Error::InvalidConfig => OPUS_RS_BAD_ARG,
        Error::BufferTooSmall => OPUS_RS_BUFFER_TOO_SMALL,
        Error::Unsupported => OPUS_RS_UNSUPPORTED,
        _ => OPUS_RS_INTERNAL,
    }
}

/// Opaque handle for a single-stream decoder.
pub struct OpusRsDecoder {
    inner: OpusDecoder,
}

/// Opaque handle for a multistream/projection decoder.
pub struct OpusRsMultistreamDecoder {
    inner: MultistreamDecoder,
}

unsafe fn input<'a>(data: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        Some(&[])
    } else if data.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts(data, len))
    }
}

unsafe fn output<'a, T>(data: *mut T, len: usize) -> Option<&'a mut [T]> {
    if len == 0 {
        None
    } else if data.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts_mut(data, len))
    }
}

fn set_error(error: *mut c_int, value: c_int) {
    if !error.is_null() {
        unsafe { *error = value };
    }
}

/// Create a decoder for `channels` (1 or 2) at `sample_rate` (8-48 kHz).
///
/// Returns NULL on failure and stores an `OPUS_RS_*` code in `error` when it
/// is not NULL.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_decoder_create(
    sample_rate: u32,
    channels: c_int,
    error: *mut c_int,
) -> *mut OpusRsDecoder {
    match OpusDecoder::new(sample_rate, channels as usize) {
        Ok(inner) => {
            set_error(error, OPUS_RS_OK);
            Box::into_raw(Box::new(OpusRsDecoder { inner }))
        }
        Err(e) => {
            set_error(error, error_code(e));
            ptr::null_mut()
        }
    }
}

/// Destroy a decoder.  NULL is accepted.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_decoder_destroy(dec: *mut OpusRsDecoder) {
    if !dec.is_null() {
        drop(Box::from_raw(dec));
    }
}

/// Decode one packet to interleaved f32 PCM.
///
/// `frame_size` is the capacity in samples per channel.  Returns the number
/// of samples per channel, or a negative `OPUS_RS_*` code.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_decode_float(
    dec: *mut OpusRsDecoder,
    data: *const u8,
    len: usize,
    pcm: *mut f32,
    frame_size: usize,
    fec: c_int,
) -> c_int {
    if dec.is_null() {
        return OPUS_RS_BAD_ARG;
    }
    let dec = &mut *dec;
    let data = match input(data, len) {
        Some(data) => data,
        None => return OPUS_RS_BAD_ARG,
    };
    let channels = dec.inner.channels();
    let capacity = match frame_size.checked_mul(channels) {
        Some(capacity) => capacity,
        None => return OPUS_RS_BAD_ARG,
    };
    let pcm = match output(pcm, capacity) {
        Some(pcm) => pcm,
        None => return OPUS_RS_BAD_ARG,
    };
    match dec.inner.decode_float(data, pcm, fec != 0) {
        Ok(samples) => samples as c_int,
        Err(e) => error_code(e),
    }
}

/// Decode one packet to interleaved i16 PCM.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_decode(
    dec: *mut OpusRsDecoder,
    data: *const u8,
    len: usize,
    pcm: *mut i16,
    frame_size: usize,
    fec: c_int,
) -> c_int {
    if dec.is_null() {
        return OPUS_RS_BAD_ARG;
    }
    let dec = &mut *dec;
    let data = match input(data, len) {
        Some(data) => data,
        None => return OPUS_RS_BAD_ARG,
    };
    let channels = dec.inner.channels();
    let capacity = match frame_size.checked_mul(channels) {
        Some(capacity) => capacity,
        None => return OPUS_RS_BAD_ARG,
    };
    let pcm = match output(pcm, capacity) {
        Some(pcm) => pcm,
        None => return OPUS_RS_BAD_ARG,
    };
    match dec.inner.decode(data, pcm, fec != 0) {
        Ok(samples) => samples as c_int,
        Err(e) => error_code(e),
    }
}

/// Conceal a lost packet into interleaved f32 PCM.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_decode_loss_float(
    dec: *mut OpusRsDecoder,
    pcm: *mut f32,
    samples: usize,
) -> c_int {
    if dec.is_null() {
        return OPUS_RS_BAD_ARG;
    }
    let dec = &mut *dec;
    let capacity = match samples.checked_mul(dec.inner.channels()) {
        Some(capacity) => capacity,
        None => return OPUS_RS_BAD_ARG,
    };
    let pcm = match output(pcm, capacity) {
        Some(pcm) => pcm,
        None => return OPUS_RS_BAD_ARG,
    };
    match dec.inner.decode_loss_float(pcm, samples) {
        Ok(n) => n as c_int,
        Err(e) => error_code(e),
    }
}

/// Conceal a lost packet into interleaved i16 PCM.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_decode_loss(
    dec: *mut OpusRsDecoder,
    pcm: *mut i16,
    samples: usize,
) -> c_int {
    if dec.is_null() {
        return OPUS_RS_BAD_ARG;
    }
    let dec = &mut *dec;
    let capacity = match samples.checked_mul(dec.inner.channels()) {
        Some(capacity) => capacity,
        None => return OPUS_RS_BAD_ARG,
    };
    let pcm = match output(pcm, capacity) {
        Some(pcm) => pcm,
        None => return OPUS_RS_BAD_ARG,
    };
    match dec.inner.decode_loss(pcm) {
        Ok(n) => n as c_int,
        Err(e) => error_code(e),
    }
}

/// Enable or disable ignoring the extension container.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_decoder_set_ignore_extensions(
    dec: *mut OpusRsDecoder,
    ignore: c_int,
) -> c_int {
    if dec.is_null() {
        return OPUS_RS_BAD_ARG;
    }
    (*dec).inner.set_ignore_extensions(ignore != 0);
    OPUS_RS_OK
}

/// Final range coder state of the last decoded frame.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_decoder_last_range(dec: *const OpusRsDecoder) -> u32 {
    if dec.is_null() {
        0
    } else {
        (*dec).inner.last_range()
    }
}

/// Reset the decoder state.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_decoder_reset(dec: *mut OpusRsDecoder) {
    if !dec.is_null() {
        (*dec).inner.reset();
    }
}

/// Set the output gain in Q7.8 dB (`OPUS_SET_GAIN`), -32768..=32767.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_decoder_set_gain(dec: *mut OpusRsDecoder, gain: i32) -> c_int {
    if dec.is_null() {
        return OPUS_RS_BAD_ARG;
    }
    match (*dec).inner.set_gain(gain) {
        Ok(()) => OPUS_RS_OK,
        Err(e) => error_code(e),
    }
}

/// Get the output gain in Q7.8 dB.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_decoder_get_gain(
    dec: *const OpusRsDecoder,
    gain: *mut i32,
) -> c_int {
    if dec.is_null() || gain.is_null() {
        return OPUS_RS_BAD_ARG;
    }
    *gain = (*dec).inner.gain();
    OPUS_RS_OK
}

/// Create a multistream/projection decoder from `OpusHead` extradata.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_multistream_decoder_create(
    extradata: *const u8,
    len: usize,
    sample_rate: u32,
    error: *mut c_int,
) -> *mut OpusRsMultistreamDecoder {
    create_multistream(extradata, len, sample_rate, None, error)
}

/// Create a projection decoder, supplying the demixing matrix (family 3).
///
/// `demixing_matrix` is column-wise Q15 (`int16_t`), with
/// `channels * decoded_channels` entries.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_multistream_decoder_create_projection(
    extradata: *const u8,
    len: usize,
    sample_rate: u32,
    demixing_matrix: *const i16,
    demixing_len: usize,
    error: *mut c_int,
) -> *mut OpusRsMultistreamDecoder {
    let matrix = if demixing_len == 0 {
        None
    } else if demixing_matrix.is_null() {
        set_error(error, OPUS_RS_BAD_ARG);
        return ptr::null_mut();
    } else {
        Some(std::slice::from_raw_parts(demixing_matrix, demixing_len))
    };
    create_multistream(extradata, len, sample_rate, matrix, error)
}

unsafe fn create_multistream(
    extradata: *const u8,
    len: usize,
    sample_rate: u32,
    demixing: Option<&[i16]>,
    error: *mut c_int,
) -> *mut OpusRsMultistreamDecoder {
    let extradata = match input(extradata, len) {
        Some(data) => data,
        None => {
            set_error(error, OPUS_RS_BAD_ARG);
            return ptr::null_mut();
        }
    };
    let head = match OpusHead::parse(extradata) {
        Ok(head) => head,
        Err(e) => {
            set_error(error, error_code(e));
            return ptr::null_mut();
        }
    };
    match MultistreamDecoder::new_projection(&head, sample_rate, demixing) {
        Ok(inner) => {
            set_error(error, OPUS_RS_OK);
            Box::into_raw(Box::new(OpusRsMultistreamDecoder { inner }))
        }
        Err(e) => {
            set_error(error, error_code(e));
            ptr::null_mut()
        }
    }
}

/// Destroy a multistream decoder.  NULL is accepted.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_multistream_decoder_destroy(dec: *mut OpusRsMultistreamDecoder) {
    if !dec.is_null() {
        drop(Box::from_raw(dec));
    }
}

/// Decode a multistream packet to interleaved f32 PCM.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_multistream_decode_float(
    dec: *mut OpusRsMultistreamDecoder,
    data: *const u8,
    len: usize,
    pcm: *mut f32,
    frame_size: usize,
) -> c_int {
    if dec.is_null() {
        return OPUS_RS_BAD_ARG;
    }
    let dec = &mut *dec;
    let data = match input(data, len) {
        Some(data) => data,
        None => return OPUS_RS_BAD_ARG,
    };
    let capacity = match frame_size.checked_mul(dec.inner.channels()) {
        Some(capacity) => capacity,
        None => return OPUS_RS_BAD_ARG,
    };
    let pcm = match output(pcm, capacity) {
        Some(pcm) => pcm,
        None => return OPUS_RS_BAD_ARG,
    };
    match dec.inner.decode_float(data, pcm) {
        Ok(samples) => samples as c_int,
        Err(e) => error_code(e),
    }
}

/// Decode a multistream packet to interleaved i16 PCM.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_multistream_decode(
    dec: *mut OpusRsMultistreamDecoder,
    data: *const u8,
    len: usize,
    pcm: *mut i16,
    frame_size: usize,
) -> c_int {
    if dec.is_null() {
        return OPUS_RS_BAD_ARG;
    }
    let dec = &mut *dec;
    let data = match input(data, len) {
        Some(data) => data,
        None => return OPUS_RS_BAD_ARG,
    };
    let capacity = match frame_size.checked_mul(dec.inner.channels()) {
        Some(capacity) => capacity,
        None => return OPUS_RS_BAD_ARG,
    };
    let pcm = match output(pcm, capacity) {
        Some(pcm) => pcm,
        None => return OPUS_RS_BAD_ARG,
    };
    match dec.inner.decode(data, pcm) {
        Ok(samples) => samples as c_int,
        Err(e) => error_code(e),
    }
}

/// Parse `OpusHead` extradata.
///
/// Any of the output pointers may be NULL.  Returns an `OPUS_RS_*` code.
#[no_mangle]
pub unsafe extern "C" fn opus_rs_head_parse(
    extradata: *const u8,
    len: usize,
    channels: *mut c_int,
    mapping_family: *mut c_int,
    streams: *mut c_int,
    coupled_streams: *mut c_int,
) -> c_int {
    let extradata = match input(extradata, len) {
        Some(data) => data,
        None => return OPUS_RS_BAD_ARG,
    };
    match OpusHead::parse(extradata) {
        Ok(head) => {
            if !channels.is_null() {
                *channels = head.channels as c_int;
            }
            if !mapping_family.is_null() {
                *mapping_family = head.mapping_family as c_int;
            }
            if !streams.is_null() {
                *streams = head.stream_count as c_int;
            }
            if !coupled_streams.is_null() {
                *coupled_streams = head.coupled_count as c_int;
            }
            OPUS_RS_OK
        }
        Err(e) => error_code(e),
    }
}
