//! Opus decoder layer (`docs/spec/opus-layer.md`).

use crate::celt::CeltDecoder;
use crate::error::Error;
use crate::extensions::parse_extensions;
use crate::packet::{parse_packet, samples_per_frame_48k, PacketInfo};
use crate::range::RangeDecoder;
use crate::silk::SilkDecoder;
use crate::softclip::{float_to_i16, soft_clip};

/// Opus coding mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// SILK-only (configs 0..11).
    SilkOnly,
    /// Hybrid SILK + CELT (configs 12..15).
    Hybrid,
    /// CELT-only (configs 16..31).
    CeltOnly,
}

/// Decoded TOC parameters.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TocParams {
    pub mode: Mode,
    pub internal_rate: u32,
    pub celt_start: usize,
    pub celt_end: usize,
    pub frame_size_48k: usize,
    pub stream_channels: usize,
}

pub(crate) fn toc_params(toc: u8) -> TocParams {
    let config = toc >> 3;
    let stereo = (toc & 4) != 0;
    let stream_channels = if stereo { 2 } else { 1 };
    if config < 12 {
        let internal_rate = 8000 + 4000 * (config as u32 / 4);
        let frame_size_48k = samples_per_frame_48k(config);
        let celt_end = if config < 4 { 13 } else { 17 };
        TocParams {
            mode: Mode::SilkOnly,
            internal_rate,
            celt_start: 0,
            celt_end,
            frame_size_48k,
            stream_channels,
        }
    } else if config < 16 {
        let frame_size_48k = samples_per_frame_48k(config);
        let celt_end = if config < 14 { 19 } else { 21 };
        TocParams {
            mode: Mode::Hybrid,
            internal_rate: 16000,
            celt_start: 17,
            celt_end,
            frame_size_48k,
            stream_channels,
        }
    } else {
        let bw = (config - 16) / 4;
        let celt_end = [13usize, 17, 19, 21][bw as usize];
        let frame_size_48k = samples_per_frame_48k(config);
        TocParams {
            mode: Mode::CeltOnly,
            internal_rate: 0,
            celt_start: 0,
            celt_end,
            frame_size_48k,
            stream_channels,
        }
    }
}

/// CELT window values (120 entries), computed from the formula in
/// `celt/01-mode-tables.md`.
fn celt_window() -> [f32; 120] {
    let mut w = [0f32; 120];
    for n in 0..120 {
        let t = (std::f32::consts::PI * (n as f32 + 0.5) / 240.0).sin();
        w[n] = ((std::f32::consts::PI / 2.0) * (t * t)).sin();
    }
    w
}

/// Gain factor for the output gain in 1/256 dB.
pub fn gain_factor(gain: i32) -> f32 {
    if gain == 0 {
        return 1.0;
    }
    // 2^(6.48814081e-4 * gain)
    (2.0f64).powf(6.48814081e-4 * gain as f64) as f32
}

/// FEC check of `opus-layer.md` section 10.
///
/// Returns true if the packet is not in CELT mode, its first frame is not
/// empty and the FEC flag bits in the first byte of that frame are set.
/// `channels` is the number of output channels (2 additionally checks the
/// stereo flag bit).
pub fn packet_has_fec(data: &[u8], channels: usize) -> Result<bool, Error> {
    let info = parse_packet(data, false)?;
    let params = toc_params(info.toc);
    if params.mode == Mode::CeltOnly {
        return Ok(false);
    }
    let frames = info.frames(data);
    let first = match frames.first() {
        Some(f) if !f.is_empty() => *f,
        _ => return Ok(false),
    };
    // k = number of 20 ms units in the frame, at least 1.
    let k = (params.frame_size_48k / 960).max(1);
    let b = first[0];
    let flag1 = 1u8 << (7 - k);
    if (b & flag1) == 0 {
        return Ok(false);
    }
    if channels == 2 {
        let flag2 = 1u8 << (6 - 2 * k);
        if (b & flag2) == 0 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Decoder for a single Opus stream.
pub struct OpusDecoder {
    sample_rate: u32,
    channels: usize,

    silk: SilkDecoder,
    celt: CeltDecoder,

    // Last packet parameters (mode, bandwidth, stream channels, F).
    mode: Option<Mode>,
    last_config: u8,
    last_stream_channels: usize,
    last_frame_size_48k: usize,

    // Previous decoded or concealed frame mode.
    prev_mode: Option<Mode>,

    // Redundancy flag: the last frame ended with a redundant CELT frame.
    redundancy: bool,

    last_range: u32,
    last_duration: usize,

    softclip_mem: Vec<f32>,
    gain: i32,
    phase_inversion_disabled: bool,
    ignore_extensions: bool,

    // CELT settings of the previous frame, used for concealment.
    celt_end_band: usize,
    celt_stream_channels: usize,

    qext_enabled: bool,
    silk_scratch: Vec<i16>,
}

/// Whether switching to `mode` after `prev` needs a concealment cross-fade.
fn needs_transition(mode: Mode, prev: Option<Mode>, redundancy: bool) -> bool {
    match (mode, prev) {
        (Mode::CeltOnly, Some(Mode::SilkOnly)) | (Mode::CeltOnly, Some(Mode::Hybrid))
            if !redundancy =>
        {
            true
        }
        (Mode::SilkOnly, Some(Mode::CeltOnly)) | (Mode::Hybrid, Some(Mode::CeltOnly)) => true,
        _ => false,
    }
}

/// Multiply an interleaved buffer by the output gain (Q7.8 dB).
fn apply_output_gain(gain: i32, buf: &mut [f32]) {
    if gain != 0 {
        let factor = gain_factor(gain);
        for v in buf.iter_mut() {
            *v *= factor;
        }
    }
}

impl OpusDecoder {
    /// Create a new Opus decoder.
    ///
    /// `sample_rate` must be 8000, 12000, 16000, 24000 or 48000 Hz and
    /// `channels` must be 1 or 2.
    pub fn new(sample_rate: u32, channels: usize) -> Result<Self, Error> {
        if !matches!(sample_rate, 8000 | 12000 | 16000 | 24000 | 48000) {
            return Err(Error::BadArg);
        }
        if channels != 1 && channels != 2 {
            return Err(Error::BadArg);
        }
        let phase_inversion_disabled = channels == 1;
        let mut celt = CeltDecoder::new();
        celt.set_phase_inversion_disabled(phase_inversion_disabled);
        Ok(OpusDecoder {
            sample_rate,
            channels,
            silk: SilkDecoder::new(),
            celt,
            mode: None,
            last_config: 0,
            last_stream_channels: channels,
            last_frame_size_48k: 120,
            prev_mode: None,
            redundancy: false,
            last_range: 0,
            last_duration: 0,
            softclip_mem: vec![0.0; channels],
            gain: 0,
            phase_inversion_disabled,
            ignore_extensions: true,
            celt_end_band: 21,
            celt_stream_channels: channels,
            qext_enabled: true,
            silk_scratch: Vec::new(),
        })
    }

    /// Current output sample rate.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Current output channel count.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Reset the decoder state, keeping settings (gain, phase inversion,
    /// extension setting).
    pub fn reset(&mut self) {
        self.silk.reset();
        self.celt.reset();
        self.celt
            .set_phase_inversion_disabled(self.phase_inversion_disabled);
        self.mode = None;
        self.last_config = 0;
        self.last_stream_channels = self.channels;
        self.last_frame_size_48k = 120;
        self.prev_mode = None;
        self.redundancy = false;
        self.last_range = 0;
        self.last_duration = 0;
        for v in self.softclip_mem.iter_mut() {
            *v = 0.0;
        }
        self.celt_end_band = 21;
        self.celt_stream_channels = self.channels;
    }

    /// Set the output gain in 1/256 dB, from -32768 to 32767.
    pub fn set_gain(&mut self, gain: i32) -> Result<(), Error> {
        if !(-32768..=32767).contains(&gain) {
            return Err(Error::BadArg);
        }
        self.gain = gain;
        Ok(())
    }

    /// Get the current output gain.
    pub fn gain(&self) -> i32 {
        self.gain
    }

    /// Disable or enable CELT phase inversion.
    pub fn set_phase_inversion_disabled(&mut self, disabled: bool) {
        self.phase_inversion_disabled = disabled;
        self.celt.set_phase_inversion_disabled(disabled);
    }

    /// Ignore extension payloads (QEXT) in packets.
    ///
    /// Extensions are ignored by default so that ordinary Opus packets,
    /// including the official test vectors, decode with their base audio and
    /// the stored final range.  Call `set_ignore_extensions(false)` to decode
    /// experimental extension payloads such as QEXT.
    pub fn set_ignore_extensions(&mut self, ignore: bool) {
        self.ignore_extensions = ignore;
    }

    /// Enable or disable QEXT decoding (enabled by default).
    pub fn set_qext_enabled(&mut self, enabled: bool) {
        self.qext_enabled = enabled;
    }

    /// Final range coder state of the last decoded packet.
    pub fn last_range(&self) -> u32 {
        self.last_range
    }

    /// Duration of the last call, in samples per channel at the output rate.
    pub fn last_duration(&self) -> usize {
        self.last_duration
    }

    /// Decode the DRED entropy payload of a packet, if it carries one.
    ///
    /// `samples` is the number of output samples per channel requested (used
    /// to compute F = ceil(100 * samples / sample_rate)).  Returns `None` when
    /// the packet has no DRED extension.
    pub fn dred_info(
        &self,
        packet: &[u8],
        samples: usize,
    ) -> Result<Option<crate::dred::DredDecoded>, crate::dred::DredError> {
        let f = ((samples as u64 * 100 + self.sample_rate as u64 - 1) / self.sample_rate as u64)
            as usize;
        crate::dred::decode_packet(packet, f)
    }

    /// FEC check (`opus-layer.md` section 10) using this decoder's channel
    /// count.
    pub fn has_fec(&self, packet: &[u8]) -> Result<bool, Error> {
        packet_has_fec(packet, self.channels)
    }

    /// Samples per 2.5 ms block at the output rate (U).
    fn u_samples(&self) -> usize {
        (self.sample_rate / 400) as usize
    }

    /// Convert samples at 48 kHz to samples at the output rate.
    fn to_out(&self, s48: usize) -> usize {
        s48 * self.sample_rate as usize / 48000
    }

    /// Frame size F of the last packet in output-rate samples (U at start).
    fn frame_out_samples(&self) -> usize {
        self.to_out(self.last_frame_size_48k)
    }

    /// Decode one Opus packet to float samples, interleaved.
    ///
    /// When `fec` is true the packet is treated as a forward error correction
    /// packet: the output must hold H samples per channel (H is derived from
    /// `out.len() / channels`), and H must be a positive multiple of 2.5 ms.
    /// Returns the number of samples per channel written.
    pub fn decode_float(
        &mut self,
        packet: &[u8],
        out: &mut [f32],
        fec: bool,
    ) -> Result<usize, Error> {
        let capacity = out.len() / self.channels;
        if packet.is_empty() {
            if fec {
                // Treat as FEC with no data: lost packet.
            }
            let res = self.decode_loss_float(out, capacity);
            return res;
        }
        if fec {
            let h = capacity;
            let res = self.decode_fec_native(packet, out, h)?;
            return Ok(res);
        }
        let res = self.decode_native(packet, out)?;
        // A good packet with float output clears the soft clip memory.
        for v in self.softclip_mem.iter_mut() {
            *v = 0.0;
        }
        self.last_duration = res;
        Ok(res)
    }

    /// Decode one Opus packet to 16-bit samples, interleaved.
    ///
    /// Soft clipping is applied once to the whole output of a good packet and
    /// skipped for concealed and FEC output (whose soft clip memory is left
    /// unchanged). Returns the number of samples per channel written.
    pub fn decode(&mut self, packet: &[u8], out: &mut [i16], fec: bool) -> Result<usize, Error> {
        let capacity = out.len() / self.channels;
        let capacity_samples = capacity
            .checked_mul(self.channels)
            .ok_or(Error::BufferTooSmall)?;
        let mut tmp = vec![0f32; capacity_samples];
        if packet.is_empty() {
            let n = self.decode_loss_float(&mut tmp[..capacity_samples], capacity)?;
            for (o, f) in out.iter_mut().zip(tmp.iter().take(n * self.channels)) {
                *o = float_to_i16(*f);
            }
            return Ok(n);
        }
        if fec {
            let n = self.decode_fec_native(packet, &mut tmp, capacity)?;
            for (o, f) in out.iter_mut().zip(tmp.iter().take(n * self.channels)) {
                *o = float_to_i16(*f);
            }
            return Ok(n);
        }
        let n = self.decode_native(packet, &mut tmp)?;
        let mut slice = tmp[..n * self.channels].to_vec();
        soft_clip(&mut slice, self.channels, n, &mut self.softclip_mem);
        for (o, f) in out.iter_mut().zip(slice.iter()) {
            *o = float_to_i16(*f);
        }
        self.last_duration = n;
        Ok(n)
    }

    /// Conceal `samples` samples per channel at the output rate.
    pub fn decode_loss_float(&mut self, out: &mut [f32], samples: usize) -> Result<usize, Error> {
        let u = self.u_samples();
        if samples == 0 || samples % u != 0 {
            return Err(Error::BadArg);
        }
        let count = samples
            .checked_mul(self.channels)
            .ok_or(Error::BufferTooSmall)?;
        if out.len() < count {
            return Err(Error::BufferTooSmall);
        }
        for v in out[..count].iter_mut() {
            *v = 0.0;
        }
        self.conceal_loss(samples, &mut out[..count])?;
        self.last_duration = samples;
        Ok(samples)
    }

    /// Conceal `samples` samples per channel and write 16-bit output.
    pub fn decode_loss(&mut self, out: &mut [i16], samples: usize) -> Result<usize, Error> {
        let count = samples
            .checked_mul(self.channels)
            .ok_or(Error::BufferTooSmall)?;
        if out.len() < count {
            return Err(Error::BufferTooSmall);
        }
        let mut tmp = vec![0f32; count];
        let n = self.decode_loss_float(&mut tmp, samples)?;
        for (o, f) in out.iter_mut().zip(tmp.iter().take(n * self.channels)) {
            *o = float_to_i16(*f);
        }
        Ok(n)
    }

    /// Decode a packet whose framing was already parsed (used by multistream),
    /// returning float samples.
    pub(crate) fn decode_float_parsed(
        &mut self,
        packet: &[u8],
        info: &PacketInfo,
        out: &mut [f32],
        fec: bool,
    ) -> Result<usize, Error> {
        if fec {
            let h = out.len() / self.channels;
            return self.decode_fec_native_parsed(packet, Some(info), out, h);
        }
        let res = self.decode_native_parsed(packet, Some(info), out)?;
        for v in self.softclip_mem.iter_mut() {
            *v = 0.0;
        }
        self.last_duration = res;
        Ok(res)
    }

    /// Decode a packet whose framing was already parsed (used by multistream),
    /// returning 16-bit samples with per-stream soft clipping.
    pub(crate) fn decode_i16_parsed(
        &mut self,
        packet: &[u8],
        info: &PacketInfo,
        out: &mut [i16],
        fec: bool,
    ) -> Result<usize, Error> {
        let capacity = out.len() / self.channels;
        let capacity_samples = capacity
            .checked_mul(self.channels)
            .ok_or(Error::BufferTooSmall)?;
        let mut tmp = vec![0f32; capacity_samples];
        if fec {
            let n = self.decode_fec_native_parsed(packet, Some(info), &mut tmp, capacity)?;
            for (o, f) in out.iter_mut().zip(tmp.iter().take(n * self.channels)) {
                *o = float_to_i16(*f);
            }
            return Ok(n);
        }
        let n = self.decode_native_parsed(packet, Some(info), &mut tmp)?;
        let mut slice = tmp[..n * self.channels].to_vec();
        soft_clip(&mut slice, self.channels, n, &mut self.softclip_mem);
        for (o, f) in out.iter_mut().zip(slice.iter()) {
            *o = float_to_i16(*f);
        }
        self.last_duration = n;
        Ok(n)
    }

    /// Core packet decode. Writes into `out` (must have capacity for the whole
    /// packet) and updates `last_range`.
    fn decode_native(&mut self, packet: &[u8], out: &mut [f32]) -> Result<usize, Error> {
        self.decode_native_parsed(packet, None, out)
    }

    fn decode_native_parsed(
        &mut self,
        packet: &[u8],
        pre_parsed: Option<&PacketInfo>,
        out: &mut [f32],
    ) -> Result<usize, Error> {
        let info = match pre_parsed {
            Some(i) => i.clone(),
            None => parse_packet(packet, false)?,
        };
        let params = toc_params(info.toc);
        let n_out_frame = self.to_out(params.frame_size_48k);
        let total = n_out_frame * info.frame_count;
        if out.len() < total * self.channels {
            return Err(Error::BufferTooSmall);
        }

        // Old state before storing the new packet parameters.
        let old_config = self.last_config;
        let old_stream_channels = self.last_stream_channels;
        let old_end_band = self.celt_end_band;

        self.mode = Some(params.mode);
        self.last_config = info.toc;
        self.last_stream_channels = params.stream_channels;
        self.last_frame_size_48k = params.frame_size_48k;

        // Extension parsing (QEXT payloads).  Extensions are ignored by
        // default, so avoid allocating per-frame data in that case.
        let extensions_enabled = self.qext_enabled && !self.ignore_extensions;
        let qext_payloads: Vec<Option<Vec<u8>>> = if extensions_enabled {
            let pad = info.padding(packet);
            if pad.is_empty() {
                vec![None; info.frame_count]
            } else {
                let parsed = parse_extensions(pad, info.frame_count, None);
                let mut v = vec![None; info.frame_count];
                let mut seen = vec![false; info.frame_count];
                for e in parsed.extensions {
                    if e.id == 124 && e.frame < info.frame_count && !seen[e.frame] {
                        seen[e.frame] = true;
                        if !e.payload.is_empty() && e.payload.len() <= 12000 {
                            v[e.frame] = Some(e.payload);
                        }
                    }
                }
                v
            }
        } else {
            Vec::new()
        };

        let no_qext: Option<Vec<u8>> = None;
        let mut final_range = 0u32;
        let mut frame_offset = info.payload_offset;
        for idx in 0..info.frame_count {
            let frame_len = info.frame_sizes[idx];
            let frame = &packet[frame_offset..frame_offset + frame_len];
            frame_offset += frame_len;
            let off = idx * n_out_frame * self.channels;
            let frame_out = &mut out[off..(off + n_out_frame * self.channels)];
            if frame.len() <= 1 {
                // A frame of 0 or 1 bytes is a lost frame of length F.
                for v in frame_out.iter_mut() {
                    *v = 0.0;
                }
                self.conceal_loss_params(
                    params.mode,
                    old_config,
                    old_stream_channels,
                    old_end_band,
                    n_out_frame,
                    frame_out,
                )?;
                final_range = 0;
            } else {
                let qext = if extensions_enabled {
                    &qext_payloads[idx]
                } else {
                    &no_qext
                };
                final_range = self.decode_frame(
                    frame,
                    &params,
                    qext,
                    old_config,
                    old_stream_channels,
                    old_end_band,
                    frame_out,
                )?;
            }
        }
        self.last_range = final_range;
        Ok(total)
    }

    /// Conceal a whole requested loss, following opus-layer.md section 7.
    fn conceal_loss(&mut self, samples: usize, out: &mut [f32]) -> Result<(), Error> {
        self.conceal_loss_generic(
            self.last_config,
            self.last_stream_channels,
            self.celt_end_band,
            samples,
            out,
        )
    }

    /// Generic concealment loop of opus-layer.md section 7.
    fn conceal_loss_generic(
        &mut self,
        config: u8,
        stream_channels: usize,
        end_band: usize,
        samples: usize,
        out: &mut [f32],
    ) -> Result<(), Error> {
        let u = self.u_samples();
        let mut written = 0usize;
        while written < samples {
            let remaining = samples - written;
            let f = self.frame_out_samples();
            let mut g = remaining.min(f);
            if g == 0 {
                break;
            }

            // If there is no previous mode (and no redundancy flag), output
            // zeros and do not change state.
            if self.prev_mode.is_none() && !self.redundancy {
                for v in out[written * self.channels..(written + g) * self.channels].iter_mut() {
                    *v = 0.0;
                }
                written += g;
                continue;
            }

            let m = if self.redundancy {
                Mode::CeltOnly
            } else {
                self.prev_mode.unwrap()
            };

            // Reduce G to a length the decoders support.  The ranges are
            // strictly between the listed bounds: exactly 20 ms (8U), 10 ms
            // (4U) and 5 ms (2U) stay as they are.
            if g > 8 * u {
                g = 8 * u;
            } else if g > 4 * u && g < 8 * u {
                g = 4 * u;
            } else if g > 2 * u && g < 4 * u && m != Mode::SilkOnly {
                g = 2 * u;
            }

            let slice = &mut out[written * self.channels..(written + g) * self.channels];
            self.conceal_into(m, config, stream_channels, end_band, g, slice);
            self.last_range = 0;
            self.prev_mode = Some(m);
            self.redundancy = false;
            written += g;
        }
        self.last_range = 0;
        Ok(())
    }

    /// Conceal a frame of a lost packet inside `decode_native` (frame length 0
    /// or 1). Section 7 uses the previous mode (or CELT if the redundancy
    /// flag is set) and the previous packet's configuration.
    #[allow(clippy::too_many_arguments)]
    fn conceal_loss_params(
        &mut self,
        _mode: Mode,
        old_config: u8,
        old_stream_channels: usize,
        old_end_band: usize,
        samples: usize,
        out: &mut [f32],
    ) -> Result<(), Error> {
        self.conceal_loss_generic(old_config, old_stream_channels, old_end_band, samples, out)
    }

    /// Conceal `samples` output-rate samples with the given mode, adding to
    /// `out` (which must already hold zeros or prior output). Applies gain.
    #[allow(clippy::too_many_arguments)]
    fn conceal_into(
        &mut self,
        mode: Mode,
        config: u8,
        stream_channels: usize,
        end_band: usize,
        samples: usize,
        out: &mut [f32],
    ) {
        let r = self.sample_rate;
        let channels = self.channels;
        let internal_rate = if mode == Mode::SilkOnly {
            let cfg = config >> 3;
            8000 + 4000 * (cfg as u32 / 4)
        } else {
            16000
        };

        if mode != Mode::CeltOnly {
            // SILK conceals at least 10 ms.
            let g48 = samples * 48000 / r as usize;
            let ask_48k = if g48 <= 480 { 480 } else { 960 };
            let ask_out = self.to_out(ask_48k);
            let mut silk_out = vec![0i16; ask_out * channels];
            if self
                .silk
                .conceal(
                    r,
                    channels,
                    stream_channels,
                    internal_rate,
                    ask_48k,
                    &mut silk_out,
                )
                .is_err()
            {
                // If concealment fails, leave zeros (reference behaviour).
            } else {
                let copy = samples.min(ask_out);
                for i in 0..copy * channels {
                    out[i] += silk_out[i] as f32 / 32768.0;
                }
            }
        }
        if mode != Mode::SilkOnly {
            let start_band = if mode == Mode::Hybrid { 17 } else { 0 };
            let s48 = samples * 48000 / r as usize;
            let _ = self
                .celt
                .conceal(s48, start_band, end_band, stream_channels, channels, r, out);
        }
        // Apply gain to the concealed output.
        apply_output_gain(self.gain, &mut out[..samples * channels]);
        // The caller updates `prev_mode` and `redundancy`.
    }

    /// Decode the FEC copy of a packet.
    ///
    /// `h` is the number of samples per channel to produce at the output rate
    /// (a positive multiple of 2.5 ms).
    fn decode_fec_native(
        &mut self,
        packet: &[u8],
        out: &mut [f32],
        h: usize,
    ) -> Result<usize, Error> {
        self.decode_fec_native_parsed(packet, None, out, h)
    }

    fn decode_fec_native_parsed(
        &mut self,
        packet: &[u8],
        pre_parsed: Option<&PacketInfo>,
        out: &mut [f32],
        h: usize,
    ) -> Result<usize, Error> {
        let u = self.u_samples();
        if h == 0 || h % u != 0 {
            return Err(Error::BadArg);
        }
        if out.len() < h * self.channels {
            return Err(Error::BufferTooSmall);
        }
        let info = match pre_parsed {
            Some(i) => i.clone(),
            None => parse_packet(packet, false)?,
        };
        let params = toc_params(info.toc);
        let f_out = self.to_out(params.frame_size_48k);

        // Conditions for falling back to plain concealment.
        if h < f_out || params.mode == Mode::CeltOnly || self.mode == Some(Mode::CeltOnly) {
            for v in out[..h * self.channels].iter_mut() {
                *v = 0.0;
            }
            self.conceal_loss(h, &mut out[..h * self.channels])?;
            self.last_duration = h;
            return Ok(h);
        }

        // First H - F samples are concealed with the existing state.
        let lost = h - f_out;
        if lost > 0 {
            for v in out[..lost * self.channels].iter_mut() {
                *v = 0.0;
            }
            self.conceal_loss(lost, &mut out[..lost * self.channels])?;
        }

        // Decode the first frame as a FEC copy.
        let old_config = self.last_config;
        let old_stream_channels = self.last_stream_channels;
        let old_end_band = self.celt_end_band;

        self.mode = Some(params.mode);
        self.last_config = info.toc;
        self.last_stream_channels = params.stream_channels;
        self.last_frame_size_48k = params.frame_size_48k;

        let frames = info.frames(packet);
        let first = frames.first().copied().unwrap_or(&[]);
        let frame_out = &mut out[lost * self.channels..h * self.channels];
        for v in frame_out.iter_mut() {
            *v = 0.0;
        }
        if first.len() <= 1 {
            // A first frame of 0 or 1 bytes is concealed.
            self.conceal_into(
                params.mode,
                info.toc,
                params.stream_channels,
                params.celt_end,
                f_out,
                frame_out,
            );
            self.prev_mode = Some(params.mode);
            self.redundancy = false;
            self.last_range = 0;
        } else {
            let final_range = self.decode_frame_fec(
                first,
                &params,
                old_config,
                old_stream_channels,
                old_end_band,
                frame_out,
            )?;
            self.last_range = final_range;
        }
        self.last_duration = h;
        Ok(h)
    }

    /// Decode one frame in FEC mode: SILK decodes the redundant copy (or
    /// conceals), hybrid CELT conceals, no redundancy, no QEXT.
    #[allow(clippy::too_many_arguments)]
    fn decode_frame_fec(
        &mut self,
        frame: &[u8],
        params: &TocParams,
        old_config: u8,
        old_stream_channels: usize,
        old_end_band: usize,
        out: &mut [f32],
    ) -> Result<u32, Error> {
        let r = self.sample_rate;
        let channels = self.channels;
        let n_out_frame = self.to_out(params.frame_size_48k);
        let u = self.u_samples();
        let old_prev = self.prev_mode;
        let old_red = self.redundancy;

        let transition = needs_transition(params.mode, old_prev, old_red);
        let mut t_buf: Vec<f32> = Vec::new();
        let mut t_len = 0usize;
        if transition && params.mode == Mode::CeltOnly {
            let n = n_out_frame.min(2 * u);
            t_buf = vec![0f32; n * channels];
            let old_mode = old_prev.unwrap();
            self.conceal_into(
                old_mode,
                old_config,
                old_stream_channels,
                old_end_band,
                n,
                &mut t_buf,
            );
            t_len = n;
        }

        let mut rd = RangeDecoder::new(frame);

        // SILK part (FEC copy).
        if params.mode != Mode::CeltOnly {
            if old_prev == Some(Mode::CeltOnly) {
                self.silk.reset();
            }
            let mut silk_out = std::mem::take(&mut self.silk_scratch);
            silk_out.clear();
            silk_out.resize(n_out_frame * channels, 0);
            self.silk.decode_fec(
                &mut rd,
                r,
                channels,
                params.stream_channels,
                params.internal_rate,
                params.frame_size_48k,
                &mut silk_out,
            )?;
            crate::simd::i16_to_f32_scale(
                &mut out[..n_out_frame * channels],
                &silk_out[..n_out_frame * channels],
                1.0 / 32768.0,
            );
            self.silk_scratch = silk_out;
        }

        let main_range;
        if params.mode == Mode::CeltOnly {
            main_range = rd.final_range();
        } else {
            main_range = rd.final_range();
        }

        // Hybrid: CELT conceals.
        if params.mode == Mode::Hybrid {
            let _ = self.celt.conceal(
                params.frame_size_48k,
                params.celt_start,
                params.celt_end,
                params.stream_channels,
                channels,
                r,
                out,
            );
            self.celt_end_band = params.celt_end;
            self.celt_stream_channels = params.stream_channels;
        } else if params.mode == Mode::SilkOnly {
            self.celt_end_band = params.celt_end;
            self.celt_stream_channels = params.stream_channels;
        }

        if transition && t_len > 0 {
            self.mix_transition(&t_buf, t_len, n_out_frame, out);
        }
        apply_output_gain(self.gain, &mut out[..n_out_frame * channels]);
        self.prev_mode = Some(params.mode);
        self.redundancy = false;
        Ok(main_range)
    }

    fn mix_transition(&self, t: &[f32], t_len: usize, n_frame: usize, out: &mut [f32]) {
        let u = self.u_samples();
        let w = celt_window();
        let r = self.sample_rate;
        let channels = self.channels;
        let g = |n: usize| -> f32 {
            let idx = n * 48000 / r as usize;
            let wv = w[idx.min(119)];
            wv * wv
        };
        if n_frame >= 2 * u {
            for n in 0..u {
                for c in 0..channels {
                    out[n * channels + c] = t[n * channels + c];
                }
            }
            for n in 0..u {
                let gv = g(n);
                for c in 0..channels {
                    let idx = (u + n) * channels + c;
                    out[idx] = (1.0 - gv) * t[idx] + gv * out[idx];
                }
            }
        } else if n_frame == u {
            for n in 0..u {
                let gv = g(n);
                for c in 0..channels {
                    let idx = n * channels + c;
                    out[idx] = (1.0 - gv) * t[idx] + gv * out[idx];
                }
            }
        } else {
            // Should not happen for valid frame sizes; blend what exists.
            let lim = t_len.min(n_frame);
            for n in 0..lim {
                let gv = g(n);
                for c in 0..channels {
                    let idx = n * channels + c;
                    out[idx] = (1.0 - gv) * t[idx] + gv * out[idx];
                }
            }
        }
    }

    /// Decode one Opus frame (section 4).
    #[allow(clippy::too_many_arguments)]
    fn decode_frame(
        &mut self,
        frame: &[u8],
        params: &TocParams,
        qext: &Option<Vec<u8>>,
        old_config: u8,
        old_stream_channels: usize,
        old_end_band: usize,
        out: &mut [f32],
    ) -> Result<u32, Error> {
        let r = self.sample_rate;
        let channels = self.channels;
        let n_out_frame = self.to_out(params.frame_size_48k);
        let u = self.u_samples();
        let old_prev = self.prev_mode;
        let old_red = self.redundancy;
        let mode = params.mode;

        let transition = needs_transition(mode, old_prev, old_red);
        let mut t_buf: Vec<f32> = Vec::new();
        let mut t_len = 0usize;

        // Step 1: CELT mode with a transition: conceal with the old state.
        if transition && mode == Mode::CeltOnly {
            let n = n_out_frame.min(2 * u);
            t_buf = vec![0f32; n * channels];
            let old_mode = old_prev.unwrap();
            self.conceal_into(
                old_mode,
                old_config,
                old_stream_channels,
                old_end_band,
                n,
                &mut t_buf,
            );
            t_len = n;
        }

        // Output starts as zeros for CELT-only; SILK overwrites it.
        if mode == Mode::CeltOnly {
            for v in out[..n_out_frame * channels].iter_mut() {
                *v = 0.0;
            }
        }

        let mut rd = RangeDecoder::new(frame);

        // Step 2: SILK or hybrid.
        if mode != Mode::CeltOnly {
            if old_prev == Some(Mode::CeltOnly) {
                self.silk.reset();
            }
            let mut silk_out = std::mem::take(&mut self.silk_scratch);
            silk_out.clear();
            silk_out.resize(n_out_frame * channels, 0);
            self.silk.decode(
                &mut rd,
                r,
                channels,
                params.stream_channels,
                params.internal_rate,
                params.frame_size_48k,
                &mut silk_out,
            )?;
            crate::simd::i16_to_f32_scale(
                &mut out[..n_out_frame * channels],
                &silk_out[..n_out_frame * channels],
                1.0 / 32768.0,
            );
            self.silk_scratch = silk_out;
        }

        // Step 4: redundancy discovery (SILK and hybrid only).
        let mut has_red = false;
        let mut red_dir = 0u32; // 0 = SILK to CELT, 1 = CELT to SILK
        let mut red_offset = 0usize;
        let mut red_len = 0usize;
        let mut l_current = frame.len();
        let silk_range_after_step4;

        if mode != Mode::CeltOnly {
            let l_orig = frame.len();
            let t_bits = rd.tell() as usize;
            let mut maybe_red = false;
            if mode == Mode::Hybrid {
                if t_bits + 37 <= 8 * l_orig {
                    maybe_red = rd.decode_bit(12) == 1;
                }
            } else if t_bits + 17 <= 8 * l_orig {
                maybe_red = true;
            }
            if maybe_red {
                red_dir = rd.decode_bit(1);
                let b = if mode == Mode::Hybrid {
                    2 + rd.decode_uint(256) as usize
                } else {
                    let t_after = rd.tell() as usize;
                    let used_bytes = (t_after + 7) / 8;
                    l_orig.saturating_sub(used_bytes)
                };
                if b > l_orig {
                    l_current = 0;
                    has_red = false;
                } else {
                    let l_new = l_orig - b;
                    if 8 * l_new < rd.tell() as usize {
                        // Damaged redundant frame: L = 0, no redundant frame.
                        l_current = 0;
                        has_red = false;
                    } else {
                        l_current = l_new;
                        red_offset = l_new;
                        red_len = b;
                        has_red = true;
                    }
                }
            }
            if has_red {
                rd.shrink(red_len);
            }
            silk_range_after_step4 = rd.final_range();
        } else {
            silk_range_after_step4 = 0;
        }

        // Step 5: SILK or hybrid with a transition: conceal with CELT (old
        // state, previous mode is CELT).
        if transition && mode != Mode::CeltOnly && old_prev == Some(Mode::CeltOnly) && !has_red {
            // Note: even with a redundant frame, step 4 says it is no longer a
            // transition, so no T is mixed. We still avoid the conceal.
            let n = n_out_frame.min(2 * u);
            t_buf = vec![0f32; n * channels];
            self.conceal_into(
                Mode::CeltOnly,
                old_config,
                old_stream_channels,
                old_end_band,
                n,
                &mut t_buf,
            );
            t_len = n;
        }

        // Step 6: set CELT end band and stream channels for this frame.
        self.celt_end_band = params.celt_end;
        self.celt_stream_channels = params.stream_channels;

        // Step 7: redundant CELT to SILK frame is decoded now, before the
        // CELT part of the frame, without a reset.
        let mut red_c2s_audio: Vec<f32> = Vec::new();
        let mut red_range = 0u32;
        if has_red && red_dir == 1 {
            let n = 2 * u;
            red_c2s_audio = vec![0f32; n * channels];
            let red_bytes = &frame[red_offset..red_offset + red_len];
            let mut rrd = RangeDecoder::new(red_bytes);
            self.celt.decode(
                &mut rrd,
                red_len,
                240,
                0,
                params.celt_end,
                params.stream_channels,
                channels,
                r,
                &mut red_c2s_audio,
                None,
            )?;
            red_range = self.celt.final_range();
        }

        // Step 8: CELT or hybrid.
        let main_range;
        if mode != Mode::SilkOnly {
            if old_prev.is_some() && old_prev != Some(mode) && !old_red {
                self.celt.reset();
            }
            let qext_ref = if l_current > 1 { qext.as_deref() } else { None };
            self.celt.decode(
                &mut rd,
                l_current,
                params.frame_size_48k,
                params.celt_start,
                params.celt_end,
                params.stream_channels,
                channels,
                r,
                out,
                qext_ref,
            )?;
            main_range = self.celt.final_range();
        } else {
            main_range = silk_range_after_step4;
        }

        // Step 9: SILK, and prev is hybrid: fade out CELT by decoding ff ff as
        // a CELT frame of 2.5 ms with start band 0.
        if mode == Mode::SilkOnly
            && old_prev == Some(Mode::Hybrid)
            && !(has_red && red_dir == 1 && old_red)
        {
            let ff = [0xffu8, 0xffu8];
            let mut frd = RangeDecoder::new(&ff);
            let n = u;
            let mut fade = vec![0f32; n * channels];
            self.celt.decode(
                &mut frd,
                2,
                120,
                0,
                params.celt_end,
                params.stream_channels,
                channels,
                r,
                &mut fade,
                None,
            )?;
            for i in 0..n * channels {
                out[i] += fade[i];
            }
        }

        // Step 10: SILK to CELT redundant frame, then mix in CELT to SILK.
        if has_red && red_dir == 0 {
            self.celt.reset();
            let n = 2 * u;
            let mut a = vec![0f32; n * channels];
            let red_bytes = &frame[red_offset..red_offset + red_len];
            let mut rrd = RangeDecoder::new(red_bytes);
            self.celt.decode(
                &mut rrd,
                red_len,
                240,
                0,
                params.celt_end,
                params.stream_channels,
                channels,
                r,
                &mut a,
                None,
            )?;
            red_range = self.celt.final_range();
            let w = celt_window();
            for i in 0..u {
                let idx = i * 48000 / r as usize;
                let wv = w[idx.min(119)];
                let gv = wv * wv;
                for c in 0..channels {
                    let oi = (n_out_frame - u + i) * channels + c;
                    let ai = (u + i) * channels + c;
                    out[oi] = (1.0 - gv) * out[oi] + gv * a[ai];
                }
            }
        }
        if has_red && red_dir == 1 {
            // Mix in C2S only if prev is not SILK or the redundancy flag is
            // set.
            if old_prev != Some(Mode::SilkOnly) || old_red {
                let w = celt_window();
                for i in 0..u {
                    let idx = i * 48000 / r as usize;
                    let wv = w[idx.min(119)];
                    let gv = wv * wv;
                    for c in 0..channels {
                        let oi = i * channels + c;
                        out[oi] = red_c2s_audio[oi];
                        let oi2 = (u + i) * channels + c;
                        out[oi2] = (1.0 - gv) * red_c2s_audio[oi2] + gv * out[oi2];
                    }
                }
            }
        }

        // Step 11: if this is still a transition, mix in T.
        if transition && !has_red && t_len > 0 {
            self.mix_transition(&t_buf, t_len, n_out_frame, out);
        }

        // Step 12: apply gain.
        apply_output_gain(self.gain, &mut out[..n_out_frame * channels]);

        // Step 13: final range and state update.
        let final_range = if l_current <= 1 {
            0
        } else {
            let mut fr = main_range;
            if has_red {
                fr ^= red_range;
            }
            fr
        };
        self.prev_mode = Some(mode);
        self.redundancy = has_red && red_dir == 0;
        self.last_range = final_range;
        Ok(final_range)
    }
}
