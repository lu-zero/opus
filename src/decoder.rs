//! Public Opus decoder API.
//!
//! The API is deliberately independent from any container or codec framework:
//! it takes Opus packet bytes and produces PCM.  Adapters for rust-av live
//! outside the core.

use crate::celt::Celt;
use crate::dred::{DredAudioModel, DredPayload, DredPlc};
use crate::error::{Error, Result};
use crate::packet::{FrameDuration, Mode, Packet};
use crate::range::RangeDecoder;
use crate::silk::Silk;
use std::sync::Arc;

/// Maximum number of samples per channel in a single Opus packet at 48 kHz.
pub const MAX_FRAME_SAMPLES: usize = crate::packet::MAX_PACKET_DURATION_48K;

/// State of the previous decoded frame, needed by transition logic.
#[derive(Debug, Clone, Copy)]
struct PreviousFrame {
    mode: Option<Mode>,
    /// Whether the previous frame ended with CELT redundancy.
    redundancy: bool,
    /// End band of the previous packet.
    end_band: usize,
}

impl PreviousFrame {
    fn new() -> Self {
        PreviousFrame {
            mode: None,
            redundancy: false,
            end_band: 21,
        }
    }

    /// Whether switching to `mode` needs a PLC cross-fade.
    fn needs_transition(self, mode: Mode, redundancy: bool) -> bool {
        if redundancy {
            return false;
        }
        match self.mode {
            Some(prev) => {
                (mode == Mode::CELT && prev != Mode::CELT && !self.redundancy)
                    || (mode != Mode::CELT && prev == Mode::CELT)
            }
            None => false,
        }
    }
}

/// Redundant CELT frame carried at the end of an Opus frame.
#[derive(Debug, Clone, Copy)]
struct Redundancy {
    celt_to_silk: bool,
    bytes: usize,
}

/// A decoder for a single Opus stream.
///
/// A stream is either mono or stereo and decodes at one of the standard Opus
/// rates (8, 12, 16, 24 or 48 kHz).
pub struct OpusDecoder {
    channels: usize,
    sample_rate: u32,
    silk: Silk,
    celt: Celt,
    mode: Option<Mode>,
    /// Interleaved staging buffer for one packet, at the API rate.
    pcm: Vec<f32>,
    /// Per-frame staging buffer, interleaved at the API rate.
    frame_buf: Vec<f32>,
    /// Scratch buffer for the i16 output conversion.
    scratch: Vec<f32>,
    /// Range coder state after the last decoded frame.
    last_range: u32,
    /// 5 ms redundant CELT frame, at the API rate.
    redundant: Vec<f32>,
    /// State of the previous frame (across packets).
    prev: PreviousFrame,
    /// 5 ms buffer for mode-transition cross-fades, at the API rate.
    transition: Vec<f32>,
    /// Ignore the extension container in the padding area.
    ignore_extensions: bool,
    /// Soft-clipping memory for the i16 output.
    softclip_mem: [f32; 2],
    /// Deep-PLC engine for DRED audio recovery, once a model is loaded.
    dred_plc: Option<DredPlc>,
}

impl OpusDecoder {
    /// Create a decoder.
    ///
    /// `sample_rate` is the output rate and must be one of 8000, 12000,
    /// 16000, 24000 or 48000.  `channels` must be 1 or 2.
    pub fn new(sample_rate: u32, channels: usize) -> Result<Self> {
        if !matches!(sample_rate, 8000 | 12000 | 16000 | 24000 | 48000) {
            return Err(Error::InvalidConfig);
        }
        if !matches!(channels, 1 | 2) {
            return Err(Error::InvalidConfig);
        }
        let downsample = 48000 / sample_rate as usize;
        let mut silk = Silk::new(channels > 1);
        silk.set_sample_rate(sample_rate as usize);
        let mut celt = Celt::new(channels > 1);
        celt.set_sample_rate(sample_rate as usize);
        // 5 ms at the API rate, in samples per channel.
        let f5 = 240 / downsample;
        Ok(OpusDecoder {
            channels,
            sample_rate,
            silk,
            celt,
            mode: None,
            pcm: Vec::new(),
            frame_buf: Vec::new(),
            scratch: Vec::new(),
            last_range: 0,
            redundant: vec![0.0; f5 * channels],
            prev: PreviousFrame::new(),
            transition: vec![0.0; f5 * channels],
            ignore_extensions: false,
            softclip_mem: [0.0; 2],
            dred_plc: None,
        })
    }

    /// Create a decoder from an `OpusHead` identification header.
    ///
    /// The output rate is 48 kHz; channel mapping beyond mono/stereo is
    /// handled by [`crate::MultistreamDecoder`].
    pub fn from_head(head: &crate::OpusHead) -> Result<Self> {
        Self::new(48000, head.channels as usize)
    }

    /// Output sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Number of output channels.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Enable or disable the extension container in the padding area.
    ///
    /// Extensions are ignored by default only if the build has no support
    /// for them; this flag mirrors libopus' `OPUS_SET_IGNORE_EXTENSIONS`.
    pub fn set_ignore_extensions(&mut self, ignore: bool) {
        self.ignore_extensions = ignore;
    }

    /// Whether extensions are being ignored.
    pub fn ignore_extensions(&self) -> bool {
        self.ignore_extensions
    }

    /// Load the DRED audio-recovery model.
    ///
    /// This enables deep-PLC concealment: decoded SILK/CELT history primes the
    /// LPCNet PLC state, and [`decode_dred`](Self::decode_dred) can synthesize
    /// audio from DRED features.  Without a model the decoder keeps its regular
    /// PLC and DRED only produces features.
    pub fn set_dred_model(&mut self, model: Arc<DredAudioModel>) -> Result<()> {
        self.dred_plc = Some(DredPlc::new(model, self.channels)?);
        Ok(())
    }

    /// Whether a DRED audio-recovery model is loaded.
    pub fn has_dred_model(&self) -> bool {
        self.dred_plc.is_some()
    }

    /// Enable the neural PLC for plain losses, like libopus with decode
    /// complexity 5 or more.  Queued DRED features enable it on their own.
    pub fn set_deep_plc(&mut self, enable: bool) {
        self.silk.set_deep_plc(enable);
        self.celt.set_deep_plc(enable);
    }

    /// Decode a packet into floating point PCM in `-1.0..=1.0`.
    ///
    /// `out` is interleaved and must hold at least
    /// `packet.duration_48k() * channels` samples (scaled for lower output
    /// rates).  Returns the number of samples per channel written.
    ///
    /// `fec` decodes the in-band recovery data of this packet, used to
    /// reconstruct the previous (lost) packet.
    pub fn decode_float(&mut self, data: &[u8], out: &mut [f32], fec: bool) -> Result<usize> {
        self.decode_float_inner(data, out, fec, false)
    }

    /// Decode a self-delimited packet (Appendix B framing).
    ///
    /// Returns the number of samples per channel and the bytes consumed
    /// from `data`.
    pub fn decode_float_self_delimited(
        &mut self,
        data: &[u8],
        out: &mut [f32],
        fec: bool,
    ) -> Result<(usize, usize)> {
        let consumed = Packet::parse_self_delimited(data)?.1;
        let samples = self.decode_float_inner(data, out, fec, true)?;
        Ok((samples, consumed))
    }

    pub(crate) fn decode_float_inner(
        &mut self,
        data: &[u8],
        out: &mut [f32],
        fec: bool,
        self_delimited: bool,
    ) -> Result<usize> {
        // The reference clears the DRED feature queue on every decode call
        // (`lpcnet_plc_fec_clear()` in opus_decode_native()).
        if let Some(plc) = self.dred_plc.as_mut() {
            plc.fec_clear();
        }
        // The internal DSP pipeline runs at 48 kHz; the output stage of each
        // layer writes at the API rate (one sample out of `downsample`).
        let downsample = 48000 / self.sample_rate as usize;
        let packet = Packet::parse_with(data, self_delimited)?;
        let samples = packet.duration_48k() / downsample;
        let needed = samples * self.channels;
        if out.len() < needed {
            return Err(Error::BufferTooSmall);
        }
        self.pcm.clear();
        self.pcm.resize(needed, 0.0);

        self.configure(&packet);

        // FEC recovers the previous packet from the in-band data of this one:
        // SILK LBRR frames and/or CELT concealment, exactly like libopus.
        if fec {
            let frame_len = packet.frame_duration().samples_48k() / downsample * self.channels;
            let duration = packet.frame_duration();
            let mut offset = 0;
            for frame in packet.frames() {
                let mut rd = RangeDecoder::new(frame);
                let dst = &mut out[offset..offset + frame_len];
                if packet.mode() != Mode::CELT {
                    self.silk
                        .decode_frame_fec_with_dred(&mut rd, dst, self.dred_plc.as_mut())?;
                }
                if packet.mode() != Mode::SILK {
                    self.celt
                        .conceal_with_dred(dst, duration, self.dred_plc.as_mut())?;
                }
                offset += frame_len;
            }
            return Ok(samples);
        }

        let frame_samples = packet.frame_duration().samples_48k() / downsample;
        let frame_len = frame_samples * self.channels;
        self.frame_buf.clear();
        self.frame_buf.resize(frame_len, 0.0);

        let mode = packet.mode();
        let end_band = packet.bandwidth().celt_band();
        // 2.5 and 5 ms in samples per channel at the API rate.
        let f2_5 = 120 / downsample;
        let f5 = 240 / downsample;
        // Stride into the 48 kHz MDCT window (`inc = 48000/Fs`).
        let inc = downsample;

        #[cfg(feature = "qext")]
        let mut extension_iter = packet.extensions();

        let mut offset = 0;
        for (frame_index, frame) in packet.frames().iter().enumerate() {
            // QEXT (extension ID 124) is looked up before every frame,
            // including DTX frames, exactly like opus_decode_native().
            #[cfg(feature = "qext")]
            let qext = if self.ignore_extensions {
                None
            } else {
                find_extension(&mut extension_iter, 124, frame_index)
            };
            #[cfg(not(feature = "qext"))]
            let qext: Option<&[u8]> = {
                let _ = frame_index;
                None
            };

            // A frame of 0 or 1 byte is DTX or a dropped frame: libopus runs
            // PLC for it instead of decoding it.
            if frame.len() <= 1 {
                self.frame_buf.iter_mut().for_each(|v| *v = 0.0);
                match mode {
                    Mode::CELT => {
                        self.celt.conceal_with_dred(
                            &mut self.frame_buf,
                            packet.frame_duration(),
                            self.dred_plc.as_mut(),
                        )?;
                    }
                    _ => {
                        self.silk.conceal_with_dred(
                            &mut self.frame_buf,
                            frame_samples,
                            self.dred_plc.as_mut(),
                        )?;
                    }
                }
                let n = frame_len.min(self.pcm.len() - offset);
                self.pcm[offset..offset + n].copy_from_slice(&self.frame_buf[..n]);
                offset += frame_len;
                self.prev.mode = Some(mode);
                self.prev.redundancy = false;
                self.last_range = 0;
                continue;
            }

            let mut rd = RangeDecoder::new(frame);
            self.frame_buf.iter_mut().for_each(|v| *v = 0.0);

            if mode != Mode::CELT {
                // Writes interleaved output at the API rate.
                self.silk.decode_frame_with_dred(
                    &mut rd,
                    &mut self.frame_buf,
                    self.dred_plc.as_mut(),
                )?;
            }

            // Redundant CELT frame at the end of the packet (RFC 6716
            // section 4.5).  This header sits between SILK and CELT and is
            // decoded here, exactly like opus_decode_frame() in libopus.
            let redundancy = if fec {
                None
            } else {
                self.parse_redundancy(&mut rd, mode, frame)
            };
            let (celt_to_silk, redundancy_bytes) = match redundancy {
                Some(redundancy) => (redundancy.celt_to_silk, redundancy.bytes),
                None => (false, 0),
            };
            let has_redundancy = redundancy.is_some();
            let mut redundant_rng = 0u32;

            // 5 ms redundant frame for CELT->SILK transitions.  It must be
            // decoded *before* the main CELT frame so the decoder state is
            // the same as in the reference.
            if has_redundancy && celt_to_silk {
                let mut rd2 = RangeDecoder::new(&frame[frame.len() - redundancy_bytes..]);
                self.redundant.iter_mut().for_each(|v| *v = 0.0);
                self.celt.decode(
                    &mut rd2,
                    &mut self.redundant,
                    FrameDuration::Short,
                    0..end_band,
                );
                redundant_rng = rd2.range();
            }

            // Mode transitions without redundancy are cross-faded using a
            // short PLC frame of the previous mode (opus_decode_frame's
            // `transition` path).
            let transition = self.prev.needs_transition(mode, has_redundancy);
            if transition && mode == Mode::CELT {
                let n = f5.min(frame_samples);
                let mut buf = core::mem::take(&mut self.transition);
                buf.iter_mut().for_each(|v| *v = 0.0);
                let result = self.plc_frame(&mut buf, n);
                self.transition = buf;
                result?;
            }

            if mode != Mode::SILK {
                // Make sure to discard any previous CELT state after a mode
                // change (unless the previous frame had redundancy).
                if self.prev.mode.is_some() && Some(mode) != self.prev.mode && !self.prev.redundancy
                {
                    self.celt.reset();
                }
                // Adds the CELT layer: it is the whole output for CELT-only
                // packets and the high band for hybrid packets.
                self.celt
                    .decode_frame_with_qext(&mut rd, qext, &mut self.frame_buf)?;
            } else {
                // For hybrid -> SILK transitions, let the CELT MDCT do a
                // fade-out by decoding a silence frame.
                if self.prev.mode == Some(Mode::HYBRID)
                    && !(has_redundancy && celt_to_silk && self.prev.redundancy)
                {
                    let silence = [0xffu8, 0xff];
                    let mut rd2 = RangeDecoder::new(&silence);
                    self.celt.decode(
                        &mut rd2,
                        &mut self.frame_buf,
                        FrameDuration::VeryShort,
                        0..end_band,
                    );
                }
            }

            if transition && mode != Mode::CELT {
                let n = f5.min(frame_samples);
                let mut buf = core::mem::take(&mut self.transition);
                buf.iter_mut().for_each(|v| *v = 0.0);
                let result = self.plc_frame(&mut buf, n);
                self.transition = buf;
                result?;
            }

            // 5 ms redundant frame for SILK->CELT transitions.
            if has_redundancy && !celt_to_silk {
                self.celt.reset();
                let mut rd2 = RangeDecoder::new(&frame[frame.len() - redundancy_bytes..]);
                self.redundant.iter_mut().for_each(|v| *v = 0.0);
                self.celt.decode(
                    &mut rd2,
                    &mut self.redundant,
                    FrameDuration::Short,
                    0..end_band,
                );
                redundant_rng = rd2.range();
                let tail = frame_len - f2_5 * self.channels;
                crossfade(
                    &mut self.frame_buf[tail..],
                    &self.redundant[f2_5 * self.channels..],
                    f2_5,
                    self.channels,
                    false,
                    inc,
                );
            }
            // CELT->SILK redundancy is used for the first 2.5 ms unless the
            // previous frame was SILK without redundancy.
            if has_redundancy
                && celt_to_silk
                && (self.prev.mode != Some(Mode::SILK) || self.prev.redundancy)
            {
                let head = f2_5 * self.channels;
                self.frame_buf[..head].copy_from_slice(&self.redundant[..head]);
                crossfade(
                    &mut self.frame_buf[head..head * 2],
                    &self.redundant[head..],
                    f2_5,
                    self.channels,
                    true,
                    inc,
                );
            }

            if transition {
                if frame_samples >= f5 {
                    let head = f2_5 * self.channels;
                    self.frame_buf[..head].copy_from_slice(&self.transition[..head]);
                    crossfade(
                        &mut self.frame_buf[head..head * 2],
                        &self.transition[head..head * 2],
                        f2_5,
                        self.channels,
                        true,
                        inc,
                    );
                } else {
                    crossfade(
                        &mut self.frame_buf[..frame_len],
                        &self.transition[..frame_len],
                        f2_5,
                        self.channels,
                        true,
                        inc,
                    );
                }
            }

            self.last_range = rd.range();
            if frame.len() <= 1 {
                self.last_range = 0;
            } else {
                self.last_range ^= redundant_rng;
            }
            self.prev = PreviousFrame {
                mode: Some(mode),
                redundancy: has_redundancy && !celt_to_silk,
                end_band,
            };

            let n = frame_len.min(self.pcm.len() - offset);
            self.pcm[offset..offset + n].copy_from_slice(&self.frame_buf[..n]);
            offset += frame_len;
        }

        out[..needed].copy_from_slice(&self.pcm[..needed]);
        Ok(samples)
    }

    /// Decode a packet into signed 16-bit PCM.
    ///
    /// See [`decode_float`](Self::decode_float) for the buffer requirements.
    pub fn decode(&mut self, data: &[u8], out: &mut [i16], fec: bool) -> Result<usize> {
        let mut buf = core::mem::take(&mut self.scratch);
        buf.clear();
        buf.resize(out.len(), 0.0);
        let result = self.decode_float(data, &mut buf, fec);
        if let Ok(samples) = result {
            let n = samples * self.channels;
            crate::softclip::soft_clip(&mut buf[..n], self.channels, &mut self.softclip_mem);
            for (o, v) in out[..n].iter_mut().zip(buf[..n].iter()) {
                *o = (v.clamp(-1.0, 1.0) * 32768.0).round() as i16;
            }
        }
        self.scratch = buf;
        result
    }

    /// Decode a self-delimited packet into signed 16-bit PCM.
    ///
    /// Returns the number of samples per channel and the bytes consumed.
    pub fn decode_self_delimited(
        &mut self,
        data: &[u8],
        out: &mut [i16],
        fec: bool,
    ) -> Result<(usize, usize)> {
        let mut buf = core::mem::take(&mut self.scratch);
        buf.clear();
        buf.resize(out.len(), 0.0);
        let result = self.decode_float_self_delimited(data, &mut buf, fec);
        if let Ok((samples, _)) = result {
            let n = samples * self.channels;
            crate::softclip::soft_clip(&mut buf[..n], self.channels, &mut self.softclip_mem);
            for (o, v) in out[..n].iter_mut().zip(buf[..n].iter()) {
                *o = (v.clamp(-1.0, 1.0) * 32768.0).round() as i16;
            }
        }
        self.scratch = buf;
        result
    }

    /// Conceal a lost packet into floating point PCM.
    ///
    /// `samples` is the requested number of samples per channel at the
    /// decoder's output rate; `out` must hold `samples * channels` values.
    pub fn decode_loss_float(&mut self, out: &mut [f32], samples: usize) -> Result<usize> {
        // A plain loss decode starts a new reference decode call: drop any
        // queued DRED features (`lpcnet_plc_fec_clear()`).
        if let Some(plc) = self.dred_plc.as_mut() {
            plc.fec_clear();
        }
        self.conceal_float(out, samples)
    }

    /// Recover audio from a DRED payload, like `opus_decoder_dred_decode()`.
    ///
    /// `dred_offset` is the position of the redundancy to decode, in samples
    /// at the decoder's output rate before the audio of the packet that
    /// carried it.  `out` receives interleaved floating point PCM and must
    /// hold `samples * channels` values; returns the number of samples per
    /// channel written.
    ///
    /// A DRED audio-recovery model must have been loaded with
    /// [`set_dred_model`](Self::set_dred_model); the payload's features are
    /// synthesized with [`crate::dred::synthesize_features`] first.
    pub fn decode_dred(
        &mut self,
        payload: &DredPayload,
        dred_offset: i32,
        out: &mut [f32],
        samples: usize,
    ) -> Result<usize> {
        let sample_rate = self.sample_rate as usize;
        let downsample = 48000 / sample_rate;
        let call_samples = samples.min(MAX_FRAME_SAMPLES / downsample);
        if out.len() < call_samples * self.channels || self.dred_plc.is_none() {
            return Err(Error::InvalidConfig);
        }
        let features = crate::dred::synthesize_features(payload)?;
        let plc = self.dred_plc.as_mut().ok_or(Error::InvalidConfig)?;
        plc.fec_clear();
        plc.add_dred_features(
            &features,
            payload.nb_latents,
            payload.offset,
            dred_offset,
            samples,
            sample_rate,
        )?;
        self.conceal_float(out, samples)
    }

    /// Run the concealment path selected by the last decoded mode, with the
    /// DRED features already queued.
    fn conceal_float(&mut self, out: &mut [f32], samples: usize) -> Result<usize> {
        let downsample = 48000 / self.sample_rate as usize;
        let samples = samples.min(MAX_FRAME_SAMPLES / downsample);
        if out.len() < samples * self.channels {
            return Err(Error::BufferTooSmall);
        }
        // The reference conceals in the last used mode, or in CELT when the
        // last packet ended with CELT redundancy
        // (`st->prev_redundancy ? MODE_CELT_ONLY : st->prev_mode`).
        let mode = if self.prev.redundancy {
            Some(Mode::CELT)
        } else {
            self.prev.mode.or(self.mode)
        };
        match mode {
            Some(Mode::CELT) => {
                // The CELT PLC runs at 48 kHz internally; `conceal_samples`
                // does the reference's rounding to 2.5/5/10/20 ms chunks.
                self.celt.conceal_samples_with_dred(
                    out,
                    samples * downsample,
                    self.dred_plc.as_mut(),
                )
            }
            Some(Mode::HYBRID) => {
                // Hybrid losses run the SILK PLC and then let CELT accumulate
                // its high band on top, like opus_decode_frame().
                let n = self
                    .silk
                    .conceal_with_dred(out, samples, self.dred_plc.as_mut())?;
                self.celt.conceal_samples_with_dred(
                    out,
                    samples * downsample,
                    self.dred_plc.as_mut(),
                )?;
                Ok(n)
            }
            _ => self
                .silk
                .conceal_with_dred(out, samples, self.dred_plc.as_mut()),
        }
    }

    /// Parse the redundant-CELT header that follows the SILK payload.
    ///
    /// Returns `None` when the frame is too short, the flag is clear, or the
    /// announced size is inconsistent (the reference discards redundancy in
    /// that case).
    fn parse_redundancy(
        &self,
        rd: &mut RangeDecoder,
        mode: Mode,
        frame: &[u8],
    ) -> Option<Redundancy> {
        if mode == Mode::CELT {
            return None;
        }
        let extra = if mode == Mode::HYBRID { 20 } else { 0 };
        if sol_rd_tell(rd) + 17 + extra > frame.len() * 8 {
            return None;
        }
        let present = if mode == Mode::HYBRID {
            rd.decode_bit_logp(12)
        } else {
            true
        };
        if !present {
            return None;
        }
        let celt_to_silk = rd.decode_bit_logp(1);
        let bytes = if mode == Mode::HYBRID {
            rd.decode_uint(256) as usize + 2
        } else {
            frame.len() - ((sol_rd_tell(rd) + 7) >> 3)
        };
        if bytes > frame.len() || (frame.len() - bytes) * 8 < sol_rd_tell(rd) {
            return None;
        }
        rd.shrink_storage(bytes);
        Some(Redundancy {
            celt_to_silk,
            bytes,
        })
    }

    /// Run a short PLC frame in the previous mode, for transitions.
    fn plc_frame(&mut self, out: &mut [f32], samples: usize) -> Result<()> {
        let mode = if self.prev.redundancy {
            Mode::CELT
        } else {
            self.prev.mode.ok_or(Error::InvalidConfig)?
        };
        let downsample = 48000 / self.sample_rate as usize;
        match mode {
            Mode::CELT => {
                let duration = duration_from_samples(samples * downsample)?;
                self.celt
                    .conceal_with_dred(out, duration, self.dred_plc.as_mut())?;
            }
            _ => {
                self.silk
                    .conceal_with_dred(out, samples, self.dred_plc.as_mut())?;
                // For hybrid -> SILK transitions, let the CELT MDCT do a
                // fade-out by decoding a silence frame.
                if self.prev.mode == Some(Mode::HYBRID) {
                    let silence = [0xffu8, 0xff];
                    let mut rd = RangeDecoder::new(&silence);
                    self.celt.decode(
                        &mut rd,
                        out,
                        FrameDuration::VeryShort,
                        0..self.prev.end_band,
                    );
                }
            }
        }
        // The reference PLC call clears the redundancy flag.
        self.prev.redundancy = false;
        Ok(())
    }

    /// Conceal a lost packet into signed 16-bit PCM.
    pub fn decode_loss(&mut self, out: &mut [i16]) -> Result<usize> {
        let downsample = 48000 / self.sample_rate as usize;
        let samples = (out.len() / self.channels).min(MAX_FRAME_SAMPLES / downsample);
        let mut buf = core::mem::take(&mut self.scratch);
        buf.clear();
        buf.resize(samples * self.channels, 0.0);
        let result = self.decode_loss_float(&mut buf, samples);
        if let Ok(n) = result {
            for (o, v) in out[..n * self.channels]
                .iter_mut()
                .zip(buf[..n * self.channels].iter())
            {
                *o = (v.clamp(-1.0, 1.0) * 32768.0).round() as i16;
            }
        }
        self.scratch = buf;
        result
    }

    /// Range coder state after the last decoded frame.
    ///
    /// This must match the reference decoder's `OPUS_GET_FINAL_RANGE` for a
    /// correct bitstream parse, independently of the audio synthesis.
    pub fn last_range(&self) -> u32 {
        self.last_range
    }

    /// Reset the decoder state.
    pub fn reset(&mut self) {
        self.mode = None;
        self.softclip_mem = [0.0; 2];
        self.silk.flush();
        self.celt.reset();
        if let Some(plc) = self.dred_plc.as_mut() {
            plc.reset();
        }
    }

    fn configure(&mut self, packet: &Packet) {
        if packet.mode() != Mode::CELT {
            self.silk.setup(packet);
        }
        // Always keep the CELT layer configured: it is also used for the
        // redundant frames of SILK-only packets.
        self.celt.setup(packet);
        self.mode = Some(packet.mode());
    }
}

/// Find an extension with `id` for `frame`, mirroring the iterator dance in
/// `opus_decode_native()`.
#[cfg(feature = "qext")]
fn find_extension<'a>(
    iter: &mut crate::extensions::ExtensionIter<'a>,
    id: u8,
    frame: usize,
) -> Option<&'a [u8]> {
    loop {
        let saved = iter.clone();
        match iter.find(id) {
            Ok(Some(ext)) => {
                if ext.frame > frame {
                    *iter = saved;
                    return None;
                }
                if ext.frame == frame {
                    return Some(ext.data);
                }
            }
            _ => return None,
        }
    }
}

/// Map a sample count at 48 kHz to the matching frame duration.
fn duration_from_samples(samples: usize) -> Result<FrameDuration> {
    match samples {
        120 => Ok(FrameDuration::VeryShort),
        240 => Ok(FrameDuration::Short),
        480 => Ok(FrameDuration::Medium),
        960 => Ok(FrameDuration::Standard),
        1920 => Ok(FrameDuration::Long),
        2880 => Ok(FrameDuration::VeryLong),
        _ => Err(Error::InvalidConfig),
    }
}

/// `ec_tell()` as a byte count comparison helper.
#[inline]
fn sol_rd_tell(rd: &RangeDecoder<'_>) -> usize {
    rd.tell() as usize
}

/// Cross-fade between decoded PCM and a redundant frame.
///
/// `other_is_first` selects which side gets the squared MDCT window:
/// * `true`:  `out = w*out + (1-w)*other` (CELT->SILK)
/// * `false`: `out = w*other + (1-w)*out` (SILK->CELT)
fn crossfade(
    out: &mut [f32],
    other: &[f32],
    overlap: usize,
    channels: usize,
    other_is_first: bool,
    inc: usize,
) {
    let window = Celt::window();
    for c in 0..channels {
        for i in 0..overlap {
            let w = window[i * inc];
            let w = w * w;
            let o = other[i * channels + c];
            let v = out[i * channels + c];
            out[i * channels + c] = if other_is_first {
                w * v + (1.0 - w) * o
            } else {
                w * o + (1.0 - w) * v
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configuration_is_validated() {
        assert!(OpusDecoder::new(48000, 1).is_ok());
        assert!(OpusDecoder::new(48000, 2).is_ok());
        assert!(OpusDecoder::new(8000, 2).is_ok());
        assert!(OpusDecoder::new(44100, 2).is_err());
        assert!(OpusDecoder::new(48000, 0).is_err());
        assert!(OpusDecoder::new(48000, 3).is_err());
    }

    #[test]
    fn hybrid_packet_final_range() {
        // First hybrid packet of testvector05: 20 ms, super-wideband, mono.
        const PACKET: [u8; 29] = [
            0x68, 0x0c, 0x53, 0x1a, 0x44, 0x1c, 0xbb, 0x26, 0x98, 0xea, 0x08, 0xa1, 0xf7, 0x6a,
            0x72, 0x68, 0x60, 0x66, 0xfd, 0x55, 0x1e, 0xd9, 0x43, 0x42, 0x2b, 0x9e, 0x64, 0x2a,
            0x40,
        ];
        let mut dec = OpusDecoder::new(48000, 2).unwrap();
        let mut pcm = vec![0f32; 960 * 2];
        assert_eq!(dec.decode_float(&PACKET, &mut pcm, false).unwrap(), 960);
        // Matches libopus's OPUS_GET_FINAL_RANGE.
        assert_eq!(dec.last_range(), 0x08F1_4B00);
    }

    /// Decoding at every API output rate (8/12/16/24/48 kHz).
    ///
    /// The packet is the 40 ms narrowband SILK packet 100 of
    /// `assets/testvector02.mka`.  SILK is fixed point and its resampler is
    /// integer, so the output is bit-exact: the hashes (FNV-1a over the
    /// interleaved i16 samples) match libopus 1.6.1 decoding the same packet
    /// at each rate.
    #[test]
    fn all_output_rates_silk() {
        const PACKET: [u8; 76] = [
            0x10, 0xce, 0x9b, 0xfa, 0xcc, 0xd9, 0x99, 0x68, 0x68, 0xd1, 0xf2, 0xad, 0x4d, 0xc1,
            0xcc, 0x04, 0x28, 0x85, 0x82, 0x39, 0x2b, 0x85, 0x89, 0xc8, 0x2c, 0xac, 0xea, 0x15,
            0x99, 0x03, 0xf1, 0xbc, 0x01, 0x1b, 0x21, 0xb8, 0x1b, 0x57, 0xcb, 0x42, 0xcb, 0xd7,
            0xeb, 0x95, 0xd7, 0x82, 0x02, 0x6d, 0x90, 0x01, 0x5a, 0xca, 0x7f, 0x5d, 0xea, 0x30,
            0x8b, 0x81, 0x55, 0x30, 0x28, 0xf9, 0x6d, 0xdd, 0x7c, 0x11, 0xde, 0xba, 0xe9, 0x5d,
            0x6e, 0x1a, 0xf7, 0x48, 0x50, 0x80,
        ];
        // FNV-1a over the interleaved i16 output, for 2 and 1 output channels.
        const STEREO: [(u32, u64); 5] = [
            (48000, 0x0762_9ba0_7bc2_aca7),
            (24000, 0xdc74_f6bb_40d2_adb1),
            (16000, 0x46a0_1d26_46d7_471f),
            (12000, 0x92ed_b720_fe3b_6a65),
            (8000, 0xf233_824d_08cc_cc95),
        ];
        const MONO: [(u32, u64); 5] = [
            (48000, 0x7114_d328_3fc6_5112),
            (24000, 0xd085_21d0_10e5_2333),
            (16000, 0x5425_690e_9f59_5740),
            (12000, 0xafbf_bd39_3068_4467),
            (8000, 0x17ad_d316_8500_a14b),
        ];
        for (channels, hashes) in [(2usize, STEREO), (1, MONO)] {
            for (rate, expected) in hashes {
                let mut dec = OpusDecoder::new(rate, channels).unwrap();
                let mut pcm = vec![0f32; 5760 * channels];
                let n = dec.decode_float(&PACKET, &mut pcm, false).unwrap();
                assert_eq!(
                    n,
                    1920 * rate as usize / 48000,
                    "rate {rate}/{channels}ch: samples"
                );
                assert!(
                    pcm[..n * channels].iter().all(|v| v.is_finite()),
                    "rate {rate}/{channels}ch: finite"
                );
                let mut hash = 0xcbf2_9ce4_8422_2325u64;
                for &v in &pcm[..n * channels] {
                    let q = (v.clamp(-1.0, 1.0) * 32768.0).round() as i16 as u16;
                    hash ^= q as u64;
                    hash = hash.wrapping_mul(0x100_0000_01b3);
                }
                assert_eq!(hash, expected, "rate {rate}/{channels}ch: pcm hash");
            }
        }
    }

    /// CELT and hybrid decoding plus concealment at every API rate.
    ///
    /// CELT synthesis is floating point (not bit-exact with libopus), so this
    /// only pins down the sample counts and finiteness.
    #[test]
    fn all_output_rates_celt_and_hybrid() {
        // First hybrid packet of testvector05: 20 ms, super-wideband, mono.
        const PACKET: [u8; 29] = [
            0x68, 0x0c, 0x53, 0x1a, 0x44, 0x1c, 0xbb, 0x26, 0x98, 0xea, 0x08, 0xa1, 0xf7, 0x6a,
            0x72, 0x68, 0x60, 0x66, 0xfd, 0x55, 0x1e, 0xd9, 0x43, 0x42, 0x2b, 0x9e, 0x64, 0x2a,
            0x40,
        ];
        for rate in [48000u32, 24000, 16000, 12000, 8000] {
            let mut dec = OpusDecoder::new(rate, 2).unwrap();
            let mut pcm = vec![0f32; 5760 * 2];
            let n = dec.decode_float(&PACKET, &mut pcm, false).unwrap();
            assert_eq!(n, 960 * rate as usize / 48000, "rate {rate}: samples");
            assert!(
                pcm[..n * 2].iter().all(|v| v.is_finite()),
                "rate {rate}: finite"
            );

            // PLC at the same rate, then recovery.
            let lost = dec.decode_loss_float(&mut pcm, n).unwrap();
            assert_eq!(lost, n, "rate {rate}: concealed samples");
            assert!(
                pcm[..lost * 2].iter().all(|v| v.is_finite()),
                "rate {rate}: concealed PCM finite"
            );
            let recovered = dec.decode_float(&PACKET, &mut pcm, false).unwrap();
            assert_eq!(recovered, n, "rate {rate}: recovered samples");
        }
    }

    /// A one-byte packet is DTX: it runs PLC, at every API rate.
    #[test]
    fn all_output_rates_dtx() {
        // 20 ms CELT-only and 20 ms SILK-only packets with an empty frame.
        for toc in [0x98u8, 0x08u8] {
            for rate in [48000u32, 24000, 16000, 12000, 8000] {
                let mut dec = OpusDecoder::new(rate, 1).unwrap();
                let mut pcm = vec![0f32; 5760];
                let n = dec.decode_float(&[toc], &mut pcm, false).unwrap();
                assert_eq!(n, 960 * rate as usize / 48000, "rate {rate}: samples");
                assert!(
                    pcm[..n].iter().all(|v| v.is_finite()),
                    "rate {rate}: finite"
                );
            }
        }
    }

    #[test]
    fn loss_before_any_packet_is_silence() {
        let mut dec = OpusDecoder::new(48000, 2).unwrap();
        let mut out = [1i16; 960 * 2];
        let n = dec.decode_loss(&mut out).unwrap();
        assert_eq!(n, 960);
        assert!(out.iter().all(|&s| s == 0));
    }

    /// Compare loss/FEC/concealment at a given rate with libopus.
    ///
    /// The inputs are produced outside the repository:
    ///
    /// ```sh
    /// cargo run --example dump_mka -- assets/testvector02.mka > tv02.packets
    /// # one action byte per packet: 0 decode, 1 drop, 2 FEC, 3 reset
    /// printf '\x00\x00\x00\x01\x02' > tv02.actions
    /// cc -O2 -I ../libopus/include -o /tmp/opus_ref_loss \
    ///    tools/opus_ref_loss.c ../libopus/libopus.a -lm
    /// /tmp/opus_ref_loss 2 16000 tv02.loss16000.pcm tv02.actions < tv02.packets
    /// ```
    ///
    /// Run with
    /// `LOSS_PACKETS=tv02.packets LOSS_ACTIONS=tv02.actions
    /// LOSS_REF=tv02.loss16000.pcm LOSS_RATE=16000 cargo test --lib
    /// decoder::tests::loss_reference_at_rates -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs reference data produced with libopus"]
    fn loss_reference_at_rates() {
        let packets_path = match std::env::var("LOSS_PACKETS") {
            Ok(p) => p,
            _ => return,
        };
        let actions = std::fs::read(std::env::var("LOSS_ACTIONS").unwrap()).unwrap();
        let reference = std::fs::read(std::env::var("LOSS_REF").unwrap()).unwrap();
        let rate: u32 = std::env::var("LOSS_RATE").unwrap().parse().unwrap();
        let channels = 2usize;

        let data = std::fs::read(packets_path).unwrap();
        let mut packets: Vec<&[u8]> = Vec::new();
        let mut pos = 0;
        while pos + 4 <= data.len() {
            let len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            packets.push(&data[pos..pos + len]);
            pos += len;
        }

        let mut dec = OpusDecoder::new(rate, channels).unwrap();
        let mut pcm = vec![0f32; 5760 * channels];
        let mut last_samples = (rate / 50) as usize;
        let mut rpos = 0usize;
        let mut total_sq = 0f64;
        let mut total_n = 0usize;
        let mut worst = 0i32;
        let mut worst_i = 0usize;
        for (i, (&action, packet)) in actions.iter().zip(packets.iter()).enumerate() {
            let n = match action {
                1 => dec.decode_loss_float(&mut pcm, last_samples).unwrap(),
                2 => {
                    let n = dec.decode_float(packet, &mut pcm, true).unwrap();
                    last_samples = n;
                    n
                }
                3 => {
                    dec.reset();
                    continue;
                }
                _ => {
                    let n = dec.decode_float(packet, &mut pcm, false).unwrap();
                    last_samples = n;
                    n
                }
            };
            let ref_samples =
                u32::from_le_bytes(reference[rpos..rpos + 4].try_into().unwrap()) as usize;
            rpos += 4;
            assert_eq!(n, ref_samples, "packet {i}");
            for k in 0..n * channels {
                let r = i16::from_le_bytes([reference[rpos + 2 * k], reference[rpos + 2 * k + 1]])
                    as i32;
                let q = (pcm[k].clamp(-1.0, 1.0) * 32768.0).round() as i32;
                let e = (q - r).abs();
                if e > worst {
                    worst = e;
                    worst_i = i;
                }
                total_sq += (e * e) as f64;
                total_n += 1;
            }
            rpos += ref_samples * channels * 2;
        }
        println!(
            "rate {rate}: max {worst} (packet {worst_i}) rms {:.4}",
            (total_sq / total_n as f64).sqrt()
        );
    }

    #[test]
    fn invalid_packet_is_rejected() {
        let mut dec = OpusDecoder::new(48000, 2).unwrap();
        let mut out = [0f32; 16];
        assert_eq!(
            dec.decode_float(&[], &mut out, false).unwrap_err(),
            Error::InvalidPacket
        );
    }

    #[test]
    fn dred_decode_requires_a_model() {
        let mut dec = OpusDecoder::new(48000, 2).unwrap();
        assert!(!dec.has_dred_model());
        let payload = crate::dred::DredPayload {
            offset: 0,
            nb_latents: 0,
            state: [0.0; 50],
            latents: [[0.0; 26]; 26],
        };
        let mut out = [0f32; 960 * 2];
        assert_eq!(
            dec.decode_dred(&payload, 0, &mut out, 960).unwrap_err(),
            Error::InvalidConfig
        );
    }
}
