//! SILK decoder (`docs/spec/silk/`).
//!
//! The implementation follows the integer behaviour in the specification;
//! the Opus layer owns packet framing and output-format conversion.

mod arith;
mod filters;
mod icdf;
mod params;
mod plc;
mod resample;
mod split;
mod state;
mod synthesis;
pub mod tables;

use crate::error::Error;
use crate::range::RangeDecoder;

use params::FrameParams;
use state::ChannelState;
use synthesis::{mix_frame, synthesize, SynthesisResult};
use tables::*;

/// Stateful SILK decoder.
#[derive(Clone, Debug)]
pub struct SilkDecoder {
    mid: ChannelState,
    side: ChannelState,
    stream_channels: usize,
    output_channels: usize,
    last_weights: [i32; 2],
    last_mid: [i32; 2],
    last_side: [i32; 2],
    last_mid_only: bool,
    mix_left: Vec<i32>,
    mix_right: Vec<i32>,
}

impl Default for SilkDecoder {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone)]
struct Header {
    frames: usize,
    subframes: usize,
    mid_active: Vec<bool>,
    side_active: Vec<bool>,
    mid_lbrr: Vec<bool>,
    side_lbrr: Vec<bool>,
}

impl SilkDecoder {
    /// Create a new SILK decoder in its reset state.
    pub fn new() -> Self {
        Self {
            mid: ChannelState::default(),
            side: ChannelState::default(),
            stream_channels: 0,
            output_channels: 0,
            last_weights: [0; 2],
            last_mid: [0; 2],
            last_side: [0; 2],
            last_mid_only: false,
            mix_left: Vec::new(),
            mix_right: Vec::new(),
        }
    }

    /// Reset all SILK state (Opus layer reset or mode switch).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Decode one Opus frame of SILK (or the SILK part of a hybrid frame).
    pub fn decode(
        &mut self,
        rd: &mut RangeDecoder,
        output_rate: u32,
        channels: usize,
        stream_channels: usize,
        internal_rate: u32,
        frame_size_48k: usize,
        out: &mut [i16],
    ) -> Result<usize, Error> {
        let (fs_khz, subframes, silk_frames, _expected) = validate_args(
            output_rate,
            channels,
            stream_channels,
            internal_rate,
            frame_size_48k,
            out.len(),
        )?;
        let old_stream = self.stream_channels;
        let old_internal = self.mid.rate;
        self.begin_call(output_rate, channels, stream_channels, internal_rate);
        let header = read_header(rd, silk_frames, subframes, stream_channels);
        read_redundant(
            rd,
            &mut self.mid,
            &mut self.side,
            &header,
            fs_khz,
            stream_channels,
        );

        let mono_after_stereo = channels == 2
            && stream_channels == 1
            && old_stream == 2
            && old_internal == internal_rate;
        let mut out_pos = 0usize;
        let mut side_was_coded = stream_channels == 2 && !self.last_mid_only;
        for i in 0..silk_frames {
            let previous_mid_only = self.last_mid_only;
            let (weights, mid_only) = if stream_channels == 2 {
                let w = read_stereo_weights(rd);
                let mo = if !header.side_active[i] {
                    read_mid_only(rd)
                } else {
                    false
                };
                (w, mo)
            } else {
                ([0, 0], false)
            };

            let mid_conditional = i > 0;
            let mid_params = FrameParams::read(
                rd,
                &mut self.mid,
                fs_khz,
                subframes,
                header.mid_active[i],
                mid_conditional,
                false,
                true,
            );
            let mut mid_result = synthesize(&mut self.mid, &mid_params);
            plc::after_good(&mut self.mid, &mid_params, &mut mid_result);
            finish_good_channel(&mut self.mid, &mid_result);

            let side_result = if stream_channels == 2 && !mid_only {
                if previous_mid_only {
                    self.side.reset_channel_signal();
                }
                let side_conditional = i > 0 && side_was_coded;
                let side_params = FrameParams::read(
                    rd,
                    &mut self.side,
                    fs_khz,
                    subframes,
                    header.side_active[i],
                    side_conditional,
                    i > 0 && !side_was_coded,
                    true,
                );
                let mut side_result = synthesize(&mut self.side, &side_params);
                plc::after_good(&mut self.side, &side_params, &mut side_result);
                finish_good_channel(&mut self.side, &side_result);
                Some(side_result)
            } else {
                None
            };
            side_was_coded = stream_channels == 2 && !mid_only;

            let side_samples = side_result.as_ref().map(|r| r.samples.as_slice());
            let (last_mid, last_side) = mix_frame(
                &mid_result.samples,
                side_samples,
                self.last_mid,
                self.last_side,
                self.last_weights,
                weights,
                fs_khz,
                channels == 2 && stream_channels == 2,
                &mut self.mix_left,
                &mut self.mix_right,
            );
            self.mid.samples_buf = std::mem::take(&mut mid_result.samples);
            if let Some(mut r) = side_result {
                self.side.samples_buf = std::mem::take(&mut r.samples);
            }
            self.last_mid = last_mid;
            self.last_side = last_side;
            self.last_weights = weights;
            self.last_mid_only = mid_only;
            let left = std::mem::take(&mut self.mix_left);
            let right = std::mem::take(&mut self.mix_right);
            self.append_resampled(
                &left,
                &right,
                fs_khz,
                output_rate,
                channels,
                stream_channels,
                mono_after_stereo && i == 0,
                out,
                &mut out_pos,
            );
            self.mix_left = left;
            self.mix_right = right;
        }
        self.stream_channels = stream_channels;
        self.output_channels = channels;
        Ok(out_pos)
    }

    /// Decode the SILK FEC copy of one Opus frame.
    pub fn decode_fec(
        &mut self,
        rd: &mut RangeDecoder,
        output_rate: u32,
        channels: usize,
        stream_channels: usize,
        internal_rate: u32,
        frame_size_48k: usize,
        out: &mut [i16],
    ) -> Result<usize, Error> {
        let (fs_khz, subframes, silk_frames, expected) = validate_args(
            output_rate,
            channels,
            stream_channels,
            internal_rate,
            frame_size_48k,
            out.len(),
        )?;
        let _ = expected;
        self.begin_call(output_rate, channels, stream_channels, internal_rate);
        let header = read_header(rd, silk_frames, subframes, stream_channels);
        let mut out_pos = 0usize;
        for i in 0..silk_frames {
            let previous_mid_only = self.last_mid_only;
            let (weights, mid_only) = if stream_channels == 2 && header.mid_lbrr[i] {
                let w = read_stereo_weights(rd);
                let mo = if !header.side_lbrr[i] {
                    read_mid_only(rd)
                } else {
                    false
                };
                (w, mo)
            } else if stream_channels == 2 {
                (self.last_weights, false)
            } else {
                ([0, 0], false)
            };

            let mid_result = if header.mid_lbrr[i] {
                let conditional = i > 0 && header.mid_lbrr[i - 1];
                let p = FrameParams::read(
                    rd,
                    &mut self.mid,
                    fs_khz,
                    subframes,
                    true,
                    conditional,
                    false,
                    true,
                );
                let mut r = synthesize(&mut self.mid, &p);
                plc::after_good(&mut self.mid, &p, &mut r);
                finish_good_channel(&mut self.mid, &r);
                Some(r)
            } else {
                let samples = plc::conceal(
                    &mut self.mid,
                    fs_khz,
                    frame_n(fs_khz, subframes),
                    subframes,
                    fs_khz == 16,
                );
                self.mid.first = false;
                Some(SynthesisResult {
                    samples,
                    a1: self.mid.plc.filter,
                    last_lag: self.mid.last_lag,
                    last_signal: self.mid.last_signal,
                })
            };

            let side_result = if stream_channels == 2 {
                if header.side_lbrr[i] {
                    if previous_mid_only {
                        self.side.reset_channel_signal();
                    }
                    let conditional = i > 0 && header.side_lbrr[i - 1];
                    let p = FrameParams::read(
                        rd,
                        &mut self.side,
                        fs_khz,
                        subframes,
                        true,
                        conditional,
                        false,
                        true,
                    );
                    let mut r = synthesize(&mut self.side, &p);
                    plc::after_good(&mut self.side, &p, &mut r);
                    finish_good_channel(&mut self.side, &r);
                    Some(r)
                } else if previous_mid_only {
                    None
                } else {
                    let samples = plc::conceal(
                        &mut self.side,
                        fs_khz,
                        frame_n(fs_khz, subframes),
                        subframes,
                        fs_khz == 16,
                    );
                    self.side.first = false;
                    Some(SynthesisResult {
                        samples,
                        a1: self.side.plc.filter,
                        last_lag: self.side.last_lag,
                        last_signal: self.side.last_signal,
                    })
                }
            } else {
                None
            };

            let mid_samples = mid_result.as_ref().unwrap().samples.as_slice();
            let side_samples = side_result.as_ref().map(|r| r.samples.as_slice());
            let (last_mid, last_side) = mix_frame(
                mid_samples,
                side_samples,
                self.last_mid,
                self.last_side,
                self.last_weights,
                weights,
                fs_khz,
                channels == 2 && stream_channels == 2,
                &mut self.mix_left,
                &mut self.mix_right,
            );
            if let Some(mut r) = mid_result {
                self.mid.samples_buf = std::mem::take(&mut r.samples);
            }
            if let Some(mut r) = side_result {
                self.side.samples_buf = std::mem::take(&mut r.samples);
            }
            self.last_mid = last_mid;
            self.last_side = last_side;
            self.last_weights = weights;
            self.last_mid_only = mid_only;
            let left = std::mem::take(&mut self.mix_left);
            let right = std::mem::take(&mut self.mix_right);
            self.append_resampled(
                &left,
                &right,
                fs_khz,
                output_rate,
                channels,
                stream_channels,
                false,
                out,
                &mut out_pos,
            );
            self.mix_left = left;
            self.mix_right = right;
        }
        self.stream_channels = stream_channels;
        self.output_channels = channels;
        Ok(out_pos)
    }

    /// Conceal one Opus frame of SILK.
    pub fn conceal(
        &mut self,
        output_rate: u32,
        channels: usize,
        stream_channels: usize,
        internal_rate: u32,
        frame_size_48k: usize,
        out: &mut [i16],
    ) -> Result<usize, Error> {
        let (fs_khz, subframes, silk_frames, expected) = validate_args(
            output_rate,
            channels,
            stream_channels,
            internal_rate,
            frame_size_48k,
            out.len(),
        )?;
        let _ = expected;
        self.begin_call(output_rate, channels, stream_channels, internal_rate);
        let mut out_pos = 0usize;
        for _ in 0..silk_frames {
            let mid_samples = plc::conceal(
                &mut self.mid,
                fs_khz,
                frame_n(fs_khz, subframes),
                subframes,
                fs_khz == 16,
            );
            self.mid.gain_index = 10;
            self.mid.first = false;
            let side_samples = if stream_channels == 2 && !self.last_mid_only {
                let samples = plc::conceal(
                    &mut self.side,
                    fs_khz,
                    frame_n(fs_khz, subframes),
                    subframes,
                    fs_khz == 16,
                );
                self.side.gain_index = 10;
                self.side.first = false;
                Some(samples)
            } else {
                None
            };
            if stream_channels == 2 {
                self.side.gain_index = 10;
            }
            let side_ref = side_samples.as_deref();
            let (last_mid, last_side) = mix_frame(
                &mid_samples,
                side_ref,
                self.last_mid,
                self.last_side,
                self.last_weights,
                self.last_weights,
                fs_khz,
                channels == 2 && stream_channels == 2,
                &mut self.mix_left,
                &mut self.mix_right,
            );
            self.last_mid = last_mid;
            self.last_side = last_side;
            let left = std::mem::take(&mut self.mix_left);
            let right = std::mem::take(&mut self.mix_right);
            self.append_resampled(
                &left,
                &right,
                fs_khz,
                output_rate,
                channels,
                stream_channels,
                false,
                out,
                &mut out_pos,
            );
            self.mix_left = left;
            self.mix_right = right;
        }
        self.stream_channels = stream_channels;
        self.output_channels = channels;
        Ok(out_pos)
    }

    fn begin_call(
        &mut self,
        output_rate: u32,
        channels: usize,
        stream_channels: usize,
        internal_rate: u32,
    ) {
        if stream_channels == 2 && self.stream_channels != 2 {
            self.side = ChannelState::default();
        }
        self.mid.set_rate(internal_rate, output_rate);
        if stream_channels == 2 {
            self.side.set_rate(internal_rate, output_rate);
        }
        if channels == 2
            && stream_channels == 2
            && (self.output_channels != 2 || self.stream_channels != 2)
        {
            self.last_weights = [0; 2];
            self.last_side = [0; 2];
            self.side.resampler = self.mid.resampler.clone();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn append_resampled(
        &mut self,
        left: &[i32],
        right: &[i32],
        fs_khz: u32,
        output_rate: u32,
        channels: usize,
        stream_channels: usize,
        mono_after_stereo: bool,
        out: &mut [i16],
        out_pos: &mut usize,
    ) {
        let fo = output_rate / 1000;
        if channels == 2 && stream_channels == 2 {
            let l = self.mid.resampler.process_ref(left, fs_khz, fo);
            let r = self.side.resampler.process_ref(right, fs_khz, fo);
            write_interleaved(out, out_pos, l, r, 2);
        } else {
            let m = self.mid.resampler.process_ref(left, fs_khz, fo);
            if channels == 2 {
                if mono_after_stereo {
                    let r = self.side.resampler.process_ref(left, fs_khz, fo);
                    write_interleaved(out, out_pos, m, r, 2);
                } else {
                    write_interleaved(out, out_pos, m, m, 2);
                }
            } else {
                write_interleaved(out, out_pos, m, &[], 1);
            }
        }
    }
}

fn finish_good_channel(channel: &mut ChannelState, result: &SynthesisResult) {
    channel.last_lag = result.last_lag;
    channel.last_signal = result.last_signal;
    channel.first = false;
}

fn validate_args(
    output_rate: u32,
    channels: usize,
    stream_channels: usize,
    internal_rate: u32,
    frame_size_48k: usize,
    out_len: usize,
) -> Result<(u32, usize, usize, usize), Error> {
    if !matches!(output_rate, 8000 | 12000 | 16000 | 24000 | 48000)
        || !matches!(channels, 1 | 2)
        || !matches!(stream_channels, 1 | 2)
        || !matches!(internal_rate, 8000 | 12000 | 16000)
        || !matches!(frame_size_48k, 480 | 960 | 1920 | 2880)
    {
        return Err(Error::BadArg);
    }
    let expected = (frame_size_48k * output_rate as usize / 48000) * channels;
    if out_len < expected {
        return Err(Error::BufferTooSmall);
    }
    let subframes = if frame_size_48k == 480 { 2 } else { 4 };
    let silk_frames = if frame_size_48k == 480 {
        1
    } else {
        frame_size_48k / 960
    };
    Ok((internal_rate / 1000, subframes, silk_frames, expected))
}

fn frame_n(fs_khz: u32, subframes: usize) -> usize {
    fs_khz as usize * 5 * subframes
}

fn read_bit(rd: &mut RangeDecoder) -> bool {
    rd.decode_bit(1) != 0
}

fn read_header(
    rd: &mut RangeDecoder,
    frames: usize,
    subframes: usize,
    stream_channels: usize,
) -> Header {
    let mid_active = (0..frames).map(|_| read_bit(rd)).collect();
    let mid_lbrr = read_bit(rd);
    let (side_active, side_lbrr) = if stream_channels == 2 {
        let active = (0..frames).map(|_| read_bit(rd)).collect();
        (active, read_bit(rd))
    } else {
        (Vec::new(), false)
    };
    let mid_redundant = read_lbrr_flags(rd, frames, mid_lbrr);
    let side_redundant = read_lbrr_flags(rd, frames, side_lbrr);
    Header {
        frames,
        subframes,
        mid_active,
        side_active,
        mid_lbrr: mid_redundant,
        side_lbrr: side_redundant,
    }
}

fn read_lbrr_flags(rd: &mut RangeDecoder, frames: usize, enabled: bool) -> Vec<bool> {
    if !enabled {
        return vec![false; frames];
    }
    if frames == 1 {
        return vec![true];
    }
    let flags = if frames == 2 {
        rd.decode_symbol_256_icdf(&icdf::LBRR_FLAGS_2_ICDF) + 1
    } else {
        rd.decode_symbol_256_icdf(&icdf::LBRR_FLAGS_3_ICDF) + 1
    };
    (0..frames).map(|i| flags & (1 << i) != 0).collect()
}

fn read_redundant(
    rd: &mut RangeDecoder,
    mid: &mut ChannelState,
    side: &mut ChannelState,
    header: &Header,
    fs_khz: u32,
    stream_channels: usize,
) {
    for i in 0..header.frames {
        if stream_channels == 2 && header.mid_lbrr[i] {
            let _ = read_stereo_weights(rd);
            if !header.side_lbrr[i] {
                let _ = read_mid_only(rd);
            }
        }
        if header.mid_lbrr[i] {
            let conditional = i > 0 && header.mid_lbrr[i - 1];
            let _ = FrameParams::read(
                rd,
                mid,
                fs_khz,
                header.subframes,
                true,
                conditional,
                false,
                false,
            );
        }
        if stream_channels == 2 && header.side_lbrr[i] {
            let conditional = i > 0 && header.side_lbrr[i - 1];
            let _ = FrameParams::read(
                rd,
                side,
                fs_khz,
                header.subframes,
                true,
                conditional,
                false,
                false,
            );
        }
    }
}

fn read_stereo_weights(rd: &mut RangeDecoder) -> [i32; 2] {
    let n = rd.decode_symbol_256_icdf(&icdf::STEREO_JOINT_ICDF) as usize;
    let a0 = rd.decode_symbol_256_icdf(&icdf::UNIFORM_3_ICDF) as usize;
    let b0 = rd.decode_symbol_256_icdf(&icdf::UNIFORM_5_ICDF) as usize;
    let a1 = rd.decode_symbol_256_icdf(&icdf::UNIFORM_3_ICDF) as usize;
    let b1 = rd.decode_symbol_256_icdf(&icdf::UNIFORM_5_ICDF) as usize;
    let i0 = a0 + 3 * (n / 5);
    let i1 = a1 + 3 * (n % 5);
    let v0 = STEREO_WEIGHT[i0].wrapping_add(
        mul16_for_silk(STEREO_WEIGHT[i0 + 1] - STEREO_WEIGHT[i0], 6554)
            .wrapping_mul(2 * b0 as i32 + 1),
    );
    let v1 = STEREO_WEIGHT[i1].wrapping_add(
        mul16_for_silk(STEREO_WEIGHT[i1 + 1] - STEREO_WEIGHT[i1], 6554)
            .wrapping_mul(2 * b1 as i32 + 1),
    );
    [v0.wrapping_sub(v1), v1]
}

fn read_mid_only(rd: &mut RangeDecoder) -> bool {
    rd.decode_symbol_256_icdf(&icdf::MID_ONLY_ICDF) != 0
}

#[inline]
fn mul16_for_silk(a: i32, b: i32) -> i32 {
    arith::mul16(a, b)
}

fn write_interleaved(
    out: &mut [i16],
    pos: &mut usize,
    left: &[i32],
    right: &[i32],
    channels: usize,
) {
    let n = left.len();
    let at = *pos * channels;
    if channels == 2 {
        let dst = &mut out[at..at + 2 * n];
        for i in 0..n {
            dst[2 * i] = left[i] as i16;
            dst[2 * i + 1] = right[i] as i16;
        }
    } else {
        let dst = &mut out[at..at + n];
        for i in 0..n {
            dst[i] = left[i] as i16;
        }
    }
    *pos += n;
}
