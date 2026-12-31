//! CELT decoder (`docs/spec/celt/`), including QEXT.
//!
//! The bitstream logic is integer-exact; floating point is used only for
//! energies, spectra and audio samples.

mod alloc;
mod bands;
mod plc;
pub mod pvq;
mod qext;
mod synth;
pub mod tables;

use crate::error::Error;
use crate::range::RangeDecoder;

use alloc::Allocation;
use synth::{PostFilter, SynthState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameKind {
    None,
    Normal,
    Noise,
    Periodic,
}

/// Stateful CELT decoder.
#[derive(Clone, Debug)]
pub struct CeltDecoder {
    energy: [[f32; 21]; 2],
    energy1: [[f32; 21]; 2],
    energy2: [[f32; 21]; 2],
    energy_bg: [[f32; 21]; 2],
    energy_extra: [[f32; 14]; 2],
    synth: SynthState,
    noise_seed: u32,
    /// `None` means automatic: disabled for one output channel, enabled for two.
    phase_inversion_disabled: Option<bool>,
    last_kind: FrameKind,
    loss_duration: u32,
    holdoff: bool,
    rebuild_tail: bool,
    last_frame_units: usize,
    stored_period: u32,
    stored_lpc: [[f32; 24]; 2],
    stored_decay: [f32; 2],
    last_range: u32,
    last_error: bool,
    spectrum_buf: [Vec<f32>; 2],
    fold_buf: [Vec<f32>; 2],
    extra_spectrum_buf: [Vec<f32>; 2],
    combined_spectrum_buf: [Vec<f32>; 2],
}

impl Default for CeltDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl CeltDecoder {
    /// Create a new CELT decoder in its reset state.
    pub fn new() -> Self {
        Self {
            energy: [[0.0; 21]; 2],
            energy1: [[-28.0; 21]; 2],
            energy2: [[-28.0; 21]; 2],
            energy_bg: [[0.0; 21]; 2],
            energy_extra: [[0.0; 14]; 2],
            synth: SynthState::default(),
            noise_seed: 0,
            phase_inversion_disabled: None,
            last_kind: FrameKind::None,
            loss_duration: 0,
            holdoff: true,
            rebuild_tail: false,
            last_frame_units: 0,
            stored_period: 0,
            stored_lpc: [[0.0; 24]; 2],
            stored_decay: [0.0; 2],
            last_range: 0,
            last_error: false,
            spectrum_buf: [Vec::new(), Vec::new()],
            fold_buf: [Vec::new(), Vec::new()],
            extra_spectrum_buf: [Vec::new(), Vec::new()],
            combined_spectrum_buf: [Vec::new(), Vec::new()],
        }
    }

    /// Full reset of the decoder state.
    pub fn reset(&mut self) {
        let phase = self.phase_inversion_disabled;
        *self = Self::new();
        self.phase_inversion_disabled = phase;
    }

    /// Final range state of the last decoded or concealed CELT frame.
    pub fn final_range(&self) -> u32 {
        self.last_range
    }

    /// Range decoder error flag of the last decoded frame.
    pub fn error(&self) -> bool {
        self.last_error
    }

    /// Enable or disable phase inversion independently of the output channel
    /// count (the Opus layer sets the default: disabled for mono, enabled for
    /// stereo).
    pub fn set_phase_inversion_disabled(&mut self, disabled: bool) {
        self.phase_inversion_disabled = Some(disabled);
    }

    /// Decode one CELT frame, adding the result to `out`.
    ///
    /// * `rd`: range decoder (already positioned after SILK data in hybrid).
    /// * `len_bytes`: number of bytes of this CELT frame (excluding
    ///   redundant frames and extensions).
    /// * `frame_size_48k`: 120, 240, 480 or 960 samples at 48 kHz.
    /// * `start_band`, `end_band`: first coded band and one past the last.
    /// * `stream_channels`: coded channels C (1 or 2).
    /// * `output_channels`: output channels CC (1 or 2).
    /// * `output_rate`: API output rate in Hz (8000..48000).
    /// * `out`: interleaved `f32` output, full scale 1.0.
    /// * `qext`: optional QEXT payload (extension id 124) for this frame.
    ///
    /// Returns the number of samples per channel added.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &mut self,
        rd: &mut RangeDecoder,
        len_bytes: usize,
        frame_size_48k: usize,
        start_band: usize,
        end_band: usize,
        stream_channels: usize,
        output_channels: usize,
        output_rate: u32,
        out: &mut [f32],
        qext: Option<&[u8]>,
    ) -> Result<usize, Error> {
        let lm = frame_lm(frame_size_48k)?;
        let expected = frame_size_48k * output_rate as usize / 48000 * output_channels;
        if output_channels == 0
            || out.len() != expected
            || !matches!(stream_channels, 1 | 2)
            || !matches!(output_channels, 1 | 2)
            || start_band >= end_band
            || end_band > 21
            || !valid_output_rate(output_rate)
        {
            return Err(Error::BadArg);
        }
        if len_bytes > 1275 {
            return Err(Error::InvalidPacket);
        }
        if len_bytes <= 1 {
            let result = self.conceal(
                frame_size_48k,
                start_band,
                end_band,
                stream_channels,
                output_channels,
                output_rate,
                out,
            );
            self.last_range = rd.final_range();
            self.last_error = rd.error();
            return result;
        }
        if rd.storage() > len_bytes {
            rd.shrink(rd.storage() - len_bytes);
        }
        if self.loss_duration == 0 {
            self.holdoff = false;
        }
        if stream_channels == 1 {
            for i in 0..21 {
                self.energy[0][i] = self.energy[0][i].max(self.energy[1][i]);
            }
        }

        let total = 8 * len_bytes as i32;
        let silence = if rd.tell() == 1 {
            rd.decode_bit(15) != 0
        } else {
            rd.tell() as i32 >= total
        };
        if silence {
            rd.skip_to_end();
        }

        let mut new_post = PostFilter::default();
        let post_on = start_band == 0 && rd.tell() as i32 + 16 <= total && rd.decode_bit(1) != 0;
        if post_on {
            let octave = rd.decode_uint(6) as i32;
            let fine = rd.bits(4 + octave as u32) as i32;
            let gain_index = rd.bits(3) as i32;
            new_post.period = 16 * (1 << octave) + fine - 1;
            new_post.gain = 3.0 * (gain_index + 1) as f32 / 32.0;
            if rd.tell() as i32 + 2 <= total {
                new_post.tapset = rd.decode_icdf_u8(&[2, 1, 0], 2) as usize;
            }
        }

        let transient_sym = if lm > 0 && rd.tell() as i32 + 3 <= total {
            rd.decode_bit(3)
        } else {
            0
        };
        let transient = transient_sym != 0;
        let intra_sym = if rd.tell() as i32 + 3 <= total {
            rd.decode_bit(3)
        } else {
            0
        };
        let intra = intra_sym != 0;

        if !intra && self.last_kind != FrameKind::Normal && self.last_kind != FrameKind::None {
            self.energy_safety(lm, start_band, end_band);
        }
        self.coarse_energy(
            rd,
            len_bytes,
            lm,
            stream_channels,
            start_band,
            end_band,
            intra,
        );
        let tf_change =
            self.time_frequency_flags(rd, len_bytes, lm, transient, start_band, end_band);
        let spread = if rd.tell() as i32 + 4 <= total {
            rd.decode_icdf_u8(&[25, 23, 2, 0], 5) as usize
        } else {
            2
        };
        let (allocation, total8, reserve_anti) = alloc::allocate(
            rd,
            len_bytes,
            lm,
            stream_channels,
            start_band,
            end_band,
            transient,
        );
        self.fine_energy(
            rd,
            len_bytes,
            stream_channels,
            start_band,
            end_band,
            &allocation,
        );

        let phase_disabled = self
            .phase_inversion_disabled
            .unwrap_or(output_channels == 1);
        let payload = qext.filter(|p| !p.is_empty() && p.len() <= 12000);
        let mut xrd = payload.map(RangeDecoder::new);
        let mut qinfo = None;
        if let Some(x) = xrd.as_mut() {
            qinfo = Some(qext::header(
                self,
                x,
                lm,
                stream_channels,
                start_band,
                end_band,
                &allocation,
            ));
        }
        let mut spectrum = std::mem::take(&mut self.spectrum_buf);
        let mut fold = std::mem::take(&mut self.fold_buf);
        let (masks, band_seed) = if let (Some(x), Some(info)) = (xrd.as_mut(), qinfo.as_ref()) {
            let x_total = 64 * x.storage() as i32;
            let mut xb = [0i32; 21];
            xb.copy_from_slice(&info.x_bits[..21]);
            bands::decode_bands_impl(
                rd,
                &allocation,
                lm,
                stream_channels,
                start_band,
                end_band,
                transient,
                spread,
                tf_change,
                total8,
                phase_disabled,
                self.noise_seed,
                Some(x),
                x_total,
                xb,
                false,
                &mut spectrum,
                &mut fold,
            )
        } else {
            bands::decode_bands_impl(
                rd,
                &allocation,
                lm,
                stream_channels,
                start_band,
                end_band,
                transient,
                spread,
                tf_change,
                total8,
                phase_disabled,
                self.noise_seed,
                None,
                0,
                [0; 21],
                false,
                &mut spectrum,
                &mut fold,
            )
        };

        let mut extra_spectrum: Option<[Vec<f32>; 2]> = None;
        let mut extra_count = 0usize;
        let mut anti_seed = band_seed;
        if let (Some(x), Some(info)) = (xrd.as_mut(), qinfo.as_ref()) {
            let balance = qext::extra_fine(self, x, stream_channels, info);
            if info.xe > 0 {
                let mut pulse_bits = [0i32; 21];
                let mut fine = [0i32; 21];
                for k in 0..info.xe {
                    pulse_bits[k] = info.x_bits[21 + k];
                    fine[k] = info.x_fine[21 + k];
                }
                let extra_allocation = Allocation {
                    pulse_bits,
                    fine,
                    priority: [false; 21],
                    coded: info.xe,
                    intensity: info.x_intensity,
                    dual: info.x_dual,
                    balance,
                    caps: [0; 21],
                };
                let x_total = 64 * x.storage() as i32;
                let mut extra_buf = std::mem::take(&mut self.extra_spectrum_buf);
                let (_, seed) = bands::decode_bands_impl(
                    x,
                    &extra_allocation,
                    lm,
                    stream_channels,
                    0,
                    info.xe,
                    transient,
                    spread,
                    [0; 21],
                    x_total,
                    phase_disabled,
                    band_seed,
                    None,
                    x_total,
                    [0; 21],
                    true,
                    &mut extra_buf,
                    &mut fold,
                );
                extra_spectrum = Some(extra_buf);
                extra_count = info.xe;
                anti_seed = seed;
            }
        }

        let mut combined_spectrum: Option<[Vec<f32>; 2]> = None;
        if let Some(extra) = extra_spectrum.as_ref() {
            let m = 1usize << lm;
            let mut combined = std::mem::take(&mut self.combined_spectrum_buf);
            for c in 0..2 {
                combined[c].resize(240 * m, 0.0);
                combined[c][..spectrum[c].len()].copy_from_slice(&spectrum[c]);
                combined[c][100 * m..].copy_from_slice(&extra[c][100 * m..]);
            }
            combined_spectrum = Some(combined);
        }
        let active: &mut [Vec<f32>; 2] = match combined_spectrum.as_mut() {
            Some(combined) => combined,
            None => &mut spectrum,
        };

        let anti_collapse = reserve_anti && rd.bits(1) != 0;
        self.final_energy(
            rd,
            len_bytes,
            stream_channels,
            start_band,
            end_band,
            &allocation,
            qinfo.is_none(),
        );
        if anti_collapse {
            self.anti_collapse(
                lm,
                stream_channels,
                start_band,
                end_band,
                &allocation,
                &masks,
                active,
                anti_seed,
            );
        }
        if silence {
            for c in 0..stream_channels {
                self.energy[c].fill(-28.0);
            }
            for c in 0..2 {
                active[c].fill(0.0);
            }
        }

        if stream_channels == 1 {
            self.energy[1] = self.energy[0];
        }
        self.update_energy_history(lm, transient, start_band, end_band);
        self.noise_seed = if let Some(x) = xrd.as_ref() {
            rd.final_range() ^ x.final_range()
        } else {
            rd.final_range()
        };
        self.last_range = self.noise_seed;
        self.last_error = rd.error() || xrd.as_ref().map(|x| x.error()).unwrap_or(false);

        self.rebuild_overlap_tail();
        self.scale_spectrum(
            active,
            lm,
            stream_channels,
            start_band,
            end_band,
            extra_count,
        );
        let samples = synth::synthesize(
            &mut self.synth,
            active,
            stream_channels,
            output_channels,
            lm,
            transient,
            output_rate,
            extra_count,
            new_post,
            out,
        );
        self.spectrum_buf = spectrum;
        self.fold_buf = fold;
        if let Some(extra) = extra_spectrum {
            self.extra_spectrum_buf = extra;
        }
        if let Some(combined) = combined_spectrum {
            self.combined_spectrum_buf = combined;
        }
        self.last_kind = FrameKind::Normal;
        self.loss_duration = 0;
        self.rebuild_tail = false;
        self.last_frame_units = 1 << lm;
        Ok(samples)
    }

    /// Conceal `samples_48k` samples (a multiple of 120), adding the result
    /// to `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn conceal(
        &mut self,
        samples_48k: usize,
        start_band: usize,
        end_band: usize,
        stream_channels: usize,
        output_channels: usize,
        output_rate: u32,
        out: &mut [f32],
    ) -> Result<usize, Error> {
        self.last_range = 0;
        self.last_error = false;
        if samples_48k == 0
            || samples_48k % 120 != 0
            || start_band >= end_band
            || end_band > 21
            || !matches!(stream_channels, 1 | 2)
            || !matches!(output_channels, 1 | 2)
            || !valid_output_rate(output_rate)
            || out.len() != samples_48k * output_rate as usize / 48000 * output_channels
        {
            return Err(Error::BadArg);
        }
        // Until a packet has been decoded the specified output is zero.
        if self.last_frame_units == 0 {
            return Ok(samples_48k * output_rate as usize / 48000);
        }
        let units = samples_48k / 120;
        let mut done = 0usize;
        while done < units {
            let remaining = units - done;
            let g = remaining.min(self.last_frame_units);
            let step = if g > 8 {
                8
            } else if g == 8 || g == 4 || g <= 2 {
                g
            } else if g > 4 {
                4
            } else {
                2
            };
            let step = step.max(1).min(remaining);
            let first = done * 120 * output_rate as usize / 48000 * output_channels;
            let count = step * 120 * output_rate as usize / 48000 * output_channels;
            self.conceal_step(
                step,
                start_band,
                end_band,
                stream_channels,
                output_channels,
                output_rate,
                &mut out[first..first + count],
            )?;
            done += step;
        }
        Ok(samples_48k * output_rate as usize / 48000)
    }

    fn energy_safety(&mut self, lm: usize, start: usize, end: usize) {
        let missing = (self.loss_duration >> lm).min(10) as i32;
        let safety = match lm {
            0 => 1.5,
            1 => 0.5,
            _ => 0.0,
        };
        for c in 0..2 {
            for i in start..end {
                let e = self.energy[c][i];
                if e < self.energy1[c][i].max(self.energy2[c][i]) {
                    let slope =
                        (2.0f32).min((self.energy1[c][i] - e).max((self.energy2[c][i] - e) / 2.0));
                    self.energy[c][i] = (e - (1 + missing) as f32 * slope.max(0.0)).max(-20.0);
                } else {
                    self.energy[c][i] = e.min(self.energy1[c][i]).min(self.energy2[c][i]);
                }
                self.energy[c][i] -= safety;
            }
        }
    }

    fn coarse_energy(
        &mut self,
        rd: &mut RangeDecoder,
        len_bytes: usize,
        lm: usize,
        channels: usize,
        start: usize,
        end: usize,
        intra: bool,
    ) {
        const ALPHA: [f32; 4] = [29440.0 / 32768.0, 26112.0 / 32768.0, 21248.0 / 32768.0, 0.5];
        const BETA: [f32; 4] = [
            30147.0 / 32768.0,
            22282.0 / 32768.0,
            12124.0 / 32768.0,
            6554.0 / 32768.0,
        ];
        let alpha = if intra { 0.0 } else { ALPHA[lm] };
        let beta = if intra { 4915.0 / 32768.0 } else { BETA[lm] };
        let mut prev = [0.0f32; 2];
        let total = 8 * len_bytes as i32;
        for i in start..end {
            let j = i.min(20);
            let f0 = tables::ENERGY_MODEL[lm][intra as usize][2 * j] as u32 * 128;
            let decay = tables::ENERGY_MODEL[lm][intra as usize][2 * j + 1] as u32 * 64;
            for c in 0..channels {
                let left = total - rd.tell() as i32;
                let q = if left >= 15 {
                    rd.decode_laplace(f0, decay)
                } else if left >= 2 {
                    match rd.decode_icdf_u8(&[2, 1, 0], 2) {
                        0 => 0,
                        1 => -1,
                        _ => 1,
                    }
                } else if left == 1 {
                    if rd.decode_bit(1) != 0 {
                        -1
                    } else {
                        0
                    }
                } else {
                    -1
                };
                self.energy[c][i] = alpha * self.energy[c][i].max(-9.0) + prev[c] + q as f32;
                prev[c] += q as f32 - beta * q as f32;
            }
        }
    }

    fn time_frequency_flags(
        &mut self,
        rd: &mut RangeDecoder,
        len_bytes: usize,
        lm: usize,
        transient: bool,
        start: usize,
        end: usize,
    ) -> [i32; 21] {
        let total = 8 * len_bytes as i32;
        let mut p = if transient { 2 } else { 4 };
        let reserved = lm > 0 && rd.tell() as i32 + p + 1 <= total;
        let limit = if reserved { total - 1 } else { total };
        let mut cur = 0u32;
        let mut any = 0u32;
        let mut flags = [0u32; 21];
        for i in start..end {
            if rd.tell() as i32 + p <= limit {
                cur ^= rd.decode_bit(p as u32);
                any |= cur;
            }
            flags[i] = cur;
            // The first band uses the initial probability; every later band
            // uses the post-first-band probability.
            p = if transient { 4 } else { 5 };
        }
        let mut select = 0usize;
        if reserved {
            let a = tables::TF_ADJUST[lm][4 * transient as usize + any as usize] as i32;
            let b = tables::TF_ADJUST[lm][4 * transient as usize + 2 + any as usize] as i32;
            if a != b {
                select = rd.decode_bit(1) as usize;
            }
        }
        let mut change = [0i32; 21];
        for i in start..end {
            change[i] =
                tables::TF_ADJUST[lm][4 * transient as usize + 2 * select + flags[i] as usize];
        }
        change
    }

    fn fine_energy(
        &mut self,
        rd: &mut RangeDecoder,
        len_bytes: usize,
        channels: usize,
        start: usize,
        end: usize,
        allocation: &Allocation,
    ) {
        let total = 8 * len_bytes as i32;
        for i in start..end {
            let f = allocation.fine[i];
            if f <= 0 || rd.tell() as i32 + channels as i32 * f > total {
                continue;
            }
            for c in 0..channels {
                let v = rd.bits(f as u32) as i32;
                self.energy[c][i] += (v as f32 + 0.5) / (1u32 << f) as f32 - 0.5;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn final_energy(
        &mut self,
        rd: &mut RangeDecoder,
        len_bytes: usize,
        channels: usize,
        start: usize,
        end: usize,
        allocation: &Allocation,
        apply: bool,
    ) {
        let total = 8 * len_bytes as i32;
        let mut left = total - rd.tell() as i32;
        for priority in 0..2 {
            for i in start..end {
                if left < channels as i32 {
                    break;
                }
                if allocation.priority[i] == (priority == 1) && allocation.fine[i] < 8 {
                    for c in 0..channels {
                        let v = rd.bits(1) as i32;
                        if apply {
                            self.energy[c][i] +=
                                (v as f32 - 0.5) / (1u32 << (allocation.fine[i] + 1)) as f32;
                        }
                        left -= 1;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn anti_collapse(
        &mut self,
        lm: usize,
        channels: usize,
        start: usize,
        end: usize,
        allocation: &Allocation,
        masks: &[[u32; 21]; 2],
        spectrum: &mut [Vec<f32>; 2],
        mut seed: u32,
    ) {
        let m = 1usize << lm;
        for i in start..end {
            let w = tables::BAND_EDGES[i + 1] - tables::BAND_EDGES[i];
            let depth = ((1 + allocation.pulse_bits[i]) / w as i32) >> lm;
            let thresh = 0.5 * 2.0f32.powf(-(depth as f32) / 8.0);
            for c in 0..channels {
                let (p1, p2) = if channels == 1 {
                    (
                        self.energy1[0][i].max(self.energy1[1][i]),
                        self.energy2[0][i].max(self.energy2[1][i]),
                    )
                } else {
                    (self.energy1[c][i], self.energy2[c][i])
                };
                let d = (self.energy[c][i] - p1.min(p2)).max(0.0);
                let mut r = 2.0 * 2.0f32.powf(-d);
                if lm == 3 {
                    r *= std::f32::consts::SQRT_2;
                }
                r = r.min(thresh) / ((w * m) as f32).sqrt();
                let at = tables::BAND_EDGES[i] * m;
                let mut filled = false;
                for k in 0..m {
                    if masks[c][i] & (1 << k) == 0 {
                        for j in 0..w {
                            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            spectrum[c][at + j * m + k] = if seed & 0x8000 != 0 { r } else { -r };
                            filled = true;
                        }
                    }
                }
                if filled {
                    let n = w * m;
                    let energy: f32 = spectrum[c][at..at + n].iter().map(|x| x * x).sum();
                    let scale = if energy > 0.0 {
                        1.0 / energy.sqrt()
                    } else {
                        0.0
                    };
                    for x in &mut spectrum[c][at..at + n] {
                        *x *= scale;
                    }
                }
            }
        }
    }

    fn update_energy_history(&mut self, lm: usize, transient: bool, start: usize, end: usize) {
        let m = 1usize << lm;
        for c in 0..2 {
            for i in 0..21 {
                if !transient {
                    self.energy2[c][i] = self.energy1[c][i];
                    self.energy1[c][i] = self.energy[c][i];
                } else {
                    self.energy1[c][i] = self.energy1[c][i].min(self.energy[c][i]);
                }
                let lost = self.loss_duration + m as u32;
                self.energy_bg[c][i] =
                    (self.energy_bg[c][i] + 0.001 * lost.min(160) as f32).min(self.energy[c][i]);
                if i < start || i >= end {
                    self.energy[c][i] = 0.0;
                    self.energy1[c][i] = -28.0;
                    self.energy2[c][i] = -28.0;
                }
            }
        }
    }

    fn scale_spectrum(
        &mut self,
        spectrum: &mut [Vec<f32>; 2],
        lm: usize,
        channels: usize,
        start: usize,
        end: usize,
        extra_bands: usize,
    ) {
        let m = 1usize << lm;
        for i in start..end {
            let n = (tables::BAND_EDGES[i + 1] - tables::BAND_EDGES[i]) * m;
            let at = tables::BAND_EDGES[i] * m;
            for c in 0..channels {
                let amp = crate::simd::fast_exp2(
                    (self.energy[c][i] + tables::ENERGY_MEAN[i] as f32 / 16.0).min(32.0),
                );
                #[cfg(target_arch = "riscv64")]
                crate::simd::scale_f32(&mut spectrum[c][at..at + n], amp);
                #[cfg(not(target_arch = "riscv64"))]
                for x in &mut spectrum[c][at..at + n] {
                    *x *= amp;
                }
            }
        }
        for k in 0..extra_bands.min(14) {
            let n = 10 * m;
            let at = (100 + 10 * k) * m;
            for c in 0..channels {
                let amp = crate::simd::fast_exp2(
                    (self.energy_extra[c][k] + tables::ENERGY_MEAN[k] as f32 / 16.0).min(32.0),
                );
                #[cfg(target_arch = "riscv64")]
                crate::simd::scale_f32(&mut spectrum[c][at..at + n], amp);
                #[cfg(not(target_arch = "riscv64"))]
                for x in &mut spectrum[c][at..at + n] {
                    *x *= amp;
                }
            }
        }
    }
}

fn frame_lm(frame_size_48k: usize) -> Result<usize, Error> {
    match frame_size_48k {
        120 => Ok(0),
        240 => Ok(1),
        480 => Ok(2),
        960 => Ok(3),
        _ => Err(Error::BadArg),
    }
}

fn valid_output_rate(rate: u32) -> bool {
    matches!(rate, 8000 | 12000 | 16000 | 24000 | 48000)
}
