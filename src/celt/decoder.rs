//! CELT decoder: frame decoding, synthesis, post-filter and de-emphasis.
//!
//! A port of the decoder side of `celt/celt_decoder.c` for the 48 kHz mode,
//! with the range coder from [`crate::range`].  Like the reference, the CELT
//! layer always runs at 48 kHz internally; for lower API rates the de-emphasis
//! stage decimates its output (`downsample`) while the filter state is still
//! updated on every 48 kHz sample.

use std::ops::Range;

use super::bands;
use super::bands::ExtState;
use super::mode::{
    Mode, COMBFILTER_MINPERIOD, DECODE_BUFFER_SIZE, MAX_LM, NB_EBANDS, OVERLAP, PREEMPH,
    SHORT_MDCT_SIZE,
};
use super::mode::{QextMode, NB_QEXT_BANDS};

/// Largest QEXT extension payload the decoder will use
/// (`QEXT_PAYLOAD_SIZE_CAP`).
#[cfg(feature = "qext")]
const QEXT_PAYLOAD_SIZE_CAP: usize = 12000;
use super::plc;
use super::quant_bands;
use super::rate;
use super::tables;
use super::vq;
use crate::dred::DredPlc;
use crate::error::{Error, Result};
use crate::packet::{FrameDuration, Mode as PacketMode, Packet};
use crate::range::RangeDecoder;

/// No spreading.
pub const SPREAD_NONE: usize = 0;
/// Light spreading.
#[allow(dead_code)]
pub const SPREAD_LIGHT: usize = 1;
/// Normal spreading.
pub const SPREAD_NORMAL: usize = 2;
/// Aggressive spreading.
pub const SPREAD_AGGRESSIVE: usize = 3;

const BITRES: i32 = 3;

/// Taps of the post-filter, per tapset.
const POSTFILTER_GAINS: [[f32; 3]; 3] = [
    [0.3066406250, 0.2170410156, 0.1296386719],
    [0.4638671875, 0.2680664062, 0.0],
    [0.7998046875, 0.1000976562, 0.0],
];

const TAPSET_ICDF: [u8; 3] = [2, 1, 0];
const TRIM_ICDF: [u8; 11] = [126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0];
const SPREAD_ICDF: [u8; 4] = [25, 23, 2, 0];

const MAX_FRAME_SIZE: usize = SHORT_MDCT_SIZE << MAX_LM;

/// Test-only switch that forces the portable scalar paths of the kernels
/// below, so the tests can compare the vectorised output bit for bit.  It is
/// thread-local: every test runs on its own thread and sees its own value.
#[cfg(test)]
thread_local! {
    static FORCE_SCALAR: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// Whether [`FORCE_SCALAR`] is set.  Always `false` outside tests, where the
/// whole check folds away.
#[inline(always)]
fn force_scalar() -> bool {
    #[cfg(test)]
    {
        FORCE_SCALAR.with(|f| f.get())
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Decimation factor of the output stage for an API sample rate
/// (`resampling_factor()` in `celt/celt.c`).  `None` for unsupported rates.
pub(crate) fn resampling_factor(rate: usize) -> Option<usize> {
    match rate {
        48000 => Some(1),
        24000 => Some(2),
        16000 => Some(3),
        12000 => Some(4),
        8000 => Some(6),
        _ => None,
    }
}

// Values of `st->last_frame_type` in libopus.
const FRAME_NONE: i32 = 0;
const FRAME_NORMAL: i32 = 1;
#[allow(dead_code)]
const FRAME_PLC_NOISE: i32 = 2;
#[allow(dead_code)]
const FRAME_PLC_PERIODIC: i32 = 3;
const FRAME_PLC_NEURAL: i32 = 4;
const FRAME_DRED: i32 = 5;

/// Taps of the 48 kHz -> 16 kHz resampler used to prime the deep PLC
/// (`sinc_filter` in `celt/celt_decoder.c`).
const SINC_ORDER: usize = 48;
const SINC_FILTER: [f32; SINC_ORDER + 1] = [
    4.2931e-05,
    -0.000190293,
    -0.000816132,
    -0.000637162,
    0.00141662,
    0.00354764,
    0.00184368,
    -0.00428274,
    -0.00856105,
    -0.0034003,
    0.00930201,
    0.0159616,
    0.00489785,
    -0.0169649,
    -0.0259484,
    -0.00596856,
    0.0286551,
    0.0405872,
    0.00649994,
    -0.0509284,
    -0.0716655,
    -0.00665212,
    0.134336,
    0.278927,
    0.339995,
    0.278927,
    0.134336,
    -0.00665212,
    -0.0716655,
    -0.0509284,
    0.00649994,
    0.0405872,
    0.0286551,
    -0.00596856,
    -0.0259484,
    -0.0169649,
    0.00489785,
    0.0159616,
    0.00930201,
    -0.0034003,
    -0.00856105,
    -0.00428274,
    0.00184368,
    0.00354764,
    0.00141662,
    -0.000637162,
    -0.000816132,
    -0.000190293,
    4.2931e-05,
];

/// 10 ms LPCNet frames kept for the deep PLC (`PLC_UPDATE_FRAMES`).
const PLC_UPDATE_FRAMES: usize = 4;
/// 16 kHz samples kept for the deep PLC (`PLC_UPDATE_SAMPLES`).
const PLC_UPDATE_SAMPLES: usize = PLC_UPDATE_FRAMES * 160;
/// The pre-emphasis coefficient of the deep PLC path (`dnn/freq.h`).
const PLC_PREEMPHASIS: f32 = 0.85;

/// Per-frame state that does not need to survive across frames.
struct FrameState {
    tf_res: [i32; NB_EBANDS],
    collapse_masks: [u8; 2 * NB_EBANDS],
}

impl Default for FrameState {
    fn default() -> Self {
        FrameState {
            tf_res: [0; NB_EBANDS],
            collapse_masks: [0; 2 * NB_EBANDS],
        }
    }
}

/// The CELT decoder state.
/// Per-packet configuration saved by [`Celt::setup`].
#[derive(Debug, Clone)]
struct PacketConfig {
    stereo: bool,
    duration: FrameDuration,
    band: Range<usize>,
}

pub struct Celt {
    channels: usize,
    stereo_pkt: bool,
    mode: Mode,
    /// Decimation factor of the output stage: 1, 2, 3, 4 or 6 for an API rate
    /// of 48, 24, 16, 12 or 8 kHz (`resampling_factor(Fs)`).
    downsample: usize,

    // Persistent state.
    decode_mem: [Vec<f32>; 2],
    old_band_e: [f32; 2 * NB_EBANDS],
    old_log_e: [f32; 2 * NB_EBANDS],
    old_log_e2: [f32; 2 * NB_EBANDS],
    background_log_e: [f32; 2 * NB_EBANDS],
    preemph_mem_d: [f32; 2],
    rng: u32,
    postfilter_period: usize,
    postfilter_period_old: usize,
    postfilter_gain: f32,
    postfilter_gain_old: f32,
    postfilter_tapset: usize,
    postfilter_tapset_old: usize,
    last_pitch_index: usize,
    plc_decay: [f32; 2],
    loss_duration: i32,
    plc_duration: i32,
    last_frame_type: i32,
    skip_plc: bool,
    prefilter_and_fold: bool,
    lpc: [f32; 2 * plc::CELT_LPC_ORDER],

    /// Deep-PLC 16 kHz frame buffer (`plc_pcm` in the reference).
    plc_pcm: [i16; PLC_UPDATE_SAMPLES],
    /// Samples of `plc_pcm` filled by the deep PLC.
    plc_fill: usize,
    /// Pre-emphasis memory of the deep PLC output.
    plc_preemphasis_mem: f32,
    /// Run the deep PLC on every loss (`st->complexity >= 5` in libopus).
    /// Queued DRED features enable it even when this is false.
    deep_plc: bool,

    /// Energy history of the QEXT layer, one pair of channels.
    #[cfg(feature = "qext")]
    qext_old_band_e: [f32; 2 * NB_QEXT_BANDS],

    // Packet information saved by `setup`.
    packet: Option<PacketConfig>,
    // Configuration of the last frame actually decoded or set up.  Used by
    // `conceal` to reproduce `st->start`, `st->end` and `st->frame_size`.
    last_duration: FrameDuration,
    last_band: Range<usize>,
    started: bool,

    // Scratch reused by every frame.
    frame: FrameState,
    x: Vec<f32>,
    y: Vec<f32>,
}

impl Celt {
    /// The MDCT window used for overlap and cross-fades.
    pub fn window() -> &'static [f32] {
        &tables::WINDOW
    }

    /// Final range coder state of the last decoded frame (`st->rng`), including
    /// the QEXT stream range when a QEXT payload was decoded.
    pub fn rng(&self) -> u32 {
        self.rng
    }

    /// Create a decoder producing `stereo` (1 or 2) output channels.
    pub fn new(stereo: bool) -> Self {
        let channels = if stereo { 2 } else { 1 };
        let mut celt = Celt {
            channels,
            stereo_pkt: stereo,
            mode: Mode::standard(),
            downsample: 1,
            decode_mem: [
                vec![0.0; DECODE_BUFFER_SIZE + OVERLAP],
                vec![0.0; DECODE_BUFFER_SIZE + OVERLAP],
            ],
            old_band_e: [0.0; 2 * NB_EBANDS],
            old_log_e: [0.0; 2 * NB_EBANDS],
            old_log_e2: [0.0; 2 * NB_EBANDS],
            background_log_e: [0.0; 2 * NB_EBANDS],
            preemph_mem_d: [0.0; 2],
            rng: 0,
            postfilter_period: 0,
            postfilter_period_old: 0,
            postfilter_gain: 0.0,
            postfilter_gain_old: 0.0,
            postfilter_tapset: 0,
            postfilter_tapset_old: 0,
            last_pitch_index: 0,
            plc_decay: [0.0; 2],
            loss_duration: 0,
            plc_duration: 0,
            last_frame_type: FRAME_NONE,
            skip_plc: true,
            prefilter_and_fold: false,
            lpc: [0.0; 2 * plc::CELT_LPC_ORDER],
            plc_pcm: [0; PLC_UPDATE_SAMPLES],
            plc_fill: 0,
            plc_preemphasis_mem: 0.0,
            deep_plc: false,
            #[cfg(feature = "qext")]
            qext_old_band_e: [0.0; 2 * NB_QEXT_BANDS],
            packet: None,
            last_duration: FrameDuration::VeryShort,
            last_band: 0..NB_EBANDS,
            started: false,
            frame: FrameState::default(),
            x: vec![0.0; 2 * MAX_FRAME_SIZE],
            y: vec![0.0; MAX_FRAME_SIZE],
        };
        celt.reset();
        celt
    }

    /// Set the API output sample rate: 8, 12, 16, 24 or 48 kHz.
    ///
    /// This only configures the output stage ([`Celt::downsample`]); the
    /// decoder always runs internally at 48 kHz.  Unsupported rates are
    /// ignored and keep the current setting (libopus rejects them with
    /// `OPUS_BAD_ARG` in `celt_decoder_init`).
    pub fn set_sample_rate(&mut self, hz: usize) {
        if let Some(ds) = resampling_factor(hz) {
            self.downsample = ds;
        }
    }

    /// Decimation factor of the output stage (1 for 48 kHz output).
    #[allow(dead_code)] // used by the unit tests
    pub fn downsample(&self) -> usize {
        self.downsample
    }

    /// Enable or disable the deep PLC on plain losses (`st->complexity >= 5`
    /// in libopus).  Queued DRED features enable it even when this is false.
    pub fn set_deep_plc(&mut self, enable: bool) {
        self.deep_plc = enable;
    }

    /// Reset the decoder state (`OPUS_RESET_STATE`).
    pub fn reset(&mut self) {
        for m in self.decode_mem.iter_mut() {
            m.fill(0.0);
        }
        self.old_band_e = [0.0; 2 * NB_EBANDS];
        self.old_log_e = [-28.0; 2 * NB_EBANDS];
        self.old_log_e2 = [-28.0; 2 * NB_EBANDS];
        self.background_log_e = [0.0; 2 * NB_EBANDS];
        self.preemph_mem_d = [0.0; 2];
        self.rng = 0;
        self.postfilter_period = 0;
        self.postfilter_period_old = 0;
        self.postfilter_gain = 0.0;
        self.postfilter_gain_old = 0.0;
        self.postfilter_tapset = 0;
        self.postfilter_tapset_old = 0;
        self.last_pitch_index = 0;
        self.plc_decay = [0.0; 2];
        self.loss_duration = 0;
        self.plc_duration = 0;
        self.last_frame_type = FRAME_NONE;
        self.skip_plc = true;
        self.prefilter_and_fold = false;
        self.lpc = [0.0; 2 * plc::CELT_LPC_ORDER];
        self.plc_pcm = [0; PLC_UPDATE_SAMPLES];
        self.plc_fill = 0;
        self.plc_preemphasis_mem = 0.0;
        #[cfg(feature = "qext")]
        {
            self.qext_old_band_e = [0.0; 2 * NB_QEXT_BANDS];
        }
    }

    /// Configure for a packet.  Called once before its frames.
    pub fn setup(&mut self, pkt: &Packet) {
        self.stereo_pkt = pkt.stereo();
        let start = if pkt.mode() == PacketMode::CELT {
            0
        } else {
            17
        };
        let end = pkt.bandwidth().celt_band();
        self.packet = Some(PacketConfig {
            stereo: pkt.stereo(),
            duration: pkt.frame_duration(),
            band: start..end,
        });
        self.last_duration = pkt.frame_duration();
        self.last_band = start..end;
    }

    /// Decode one frame into `out`, adding to it.
    ///
    /// Uses the packet information saved by [`setup`](Self::setup).
    #[allow(dead_code)] // convenience wrapper without QEXT, used by the unit tests
    pub fn decode_frame(&mut self, rd: &mut RangeDecoder, out: &mut [f32]) -> Result<usize> {
        self.decode_frame_with_qext(rd, None, out)
    }

    /// Decode one frame with an optional QEXT extension payload.
    ///
    /// `qext` is the payload of a QEXT extension (ID 124) for this frame, as
    /// returned by [`crate::extensions::ExtensionIter`]. With `None` this is
    /// exactly [`decode_frame`](Self::decode_frame); without the `qext`
    /// feature the payload is ignored and the base CELT frame is decoded.
    ///
    /// Uses the packet information saved by [`setup`](Self::setup).
    pub fn decode_frame_with_qext(
        &mut self,
        rd: &mut RangeDecoder,
        qext: Option<&[u8]>,
        out: &mut [f32],
    ) -> Result<usize> {
        let (stereo, duration, band) = match &self.packet {
            Some(config) => (config.stereo, config.duration, config.band.clone()),
            None => return Err(crate::error::Error::InvalidConfig),
        };
        self.stereo_pkt = stereo;
        self.decode_ext(rd, qext, out, duration, band);
        Ok(duration.samples_48k() / self.downsample)
    }

    /// Decode one CELT frame.
    ///
    /// `band` selects the coded band range (0..21 for CELT-only, 17..21 for
    /// the CELT part of a hybrid frame).  The output is interleaved `f32` at
    /// the API rate (`48 kHz / downsample`) and is added to `out`.
    pub fn decode(
        &mut self,
        rd: &mut RangeDecoder,
        out: &mut [f32],
        frame_duration: FrameDuration,
        band: Range<usize>,
    ) {
        self.decode_ext(rd, None, out, frame_duration, band)
    }

    /// Decode one CELT frame, optionally with a QEXT extension payload.
    #[allow(unused_variables)]
    fn decode_ext(
        &mut self,
        rd: &mut RangeDecoder,
        qext: Option<&[u8]>,
        out: &mut [f32],
        frame_duration: FrameDuration,
        band: Range<usize>,
    ) {
        let frame_size = frame_duration.samples_48k();
        let lm = match frame_size {
            120 => 0,
            240 => 1,
            480 => 2,
            _ => 3,
        };
        let start = band.start;
        let end = band.end.min(NB_EBANDS);
        assert!(start < end);

        self.last_duration = frame_duration;
        self.last_band = band.clone();
        self.started = true;
        // A packet was received: allow the pitch-based PLC again once two
        // good frames have been decoded in a row.
        if self.loss_duration == 0 {
            self.skip_plc = false;
        }

        let c = if self.stereo_pkt { 2 } else { 1 };
        let cc = self.channels;
        let m = 1usize << lm;
        let n = m * SHORT_MDCT_SIZE;
        let total_bits = rd.len() as i32;
        let eff_end = end;

        self.x[..n * c].fill(0.0);
        self.y[..n].fill(0.0);
        self.frame.collapse_masks = [0; 2 * NB_EBANDS];

        // Mono stream: use the same energy history for both channels.
        if c == 1 {
            for i in 0..NB_EBANDS {
                self.old_band_e[i] = self.old_band_e[i].max(self.old_band_e[NB_EBANDS + i]);
            }
        }

        let mut tell = rd.tell() as i32;
        let silence = if tell >= total_bits {
            true
        } else if tell == 1 {
            rd.decode_logp(15)
        } else {
            false
        };
        if silence {
            // Pretend we have read all the remaining bits.
            rd.to_end();
            tell = total_bits;
        }

        // Post-filter parameters.
        let mut postfilter_gain = 0.0f32;
        let mut postfilter_pitch = 0usize;
        let mut postfilter_tapset = 0usize;
        if start == 0 && tell + 16 <= total_bits {
            if rd.decode_logp(1) {
                let octave = rd.decode_uint(6) as usize;
                postfilter_pitch = (16 << octave) + rd.decode_bits(4 + octave as u32) as usize - 1;
                let qg = rd.decode_bits(3);
                if rd.tell() as i32 + 2 <= total_bits {
                    postfilter_tapset = rd.decode_icdf_raw(&TAPSET_ICDF, 2);
                }
                postfilter_gain = 0.09375 * (qg + 1) as f32;
            }
            tell = rd.tell() as i32;
        }

        // Transient flag.
        let is_transient = if lm > 0 && tell + 3 <= total_bits {
            let t = rd.decode_logp(3);
            tell = rd.tell() as i32;
            t
        } else {
            false
        };
        let short_blocks = if is_transient { m } else { 0 };

        // Intra flag and coarse energy.
        let intra_ener = if tell + 3 <= total_bits {
            rd.decode_logp(3)
        } else {
            false
        };
        // If recovering from packet loss, make sure we make the energy
        // prediction safe to reduce the risk of getting loud artifacts.
        if !intra_ener && self.loss_duration != 0 {
            for ch in 0..2 {
                let mut safety = 0.0f32;
                let missing = 10.min(self.loss_duration >> lm);
                if lm == 0 {
                    safety = 1.5;
                } else if lm == 1 {
                    safety = 0.5;
                }
                for i in start..end {
                    let idx = ch * NB_EBANDS + i;
                    let e0 = self.old_band_e[idx];
                    let e1 = self.old_log_e[idx];
                    let e2 = self.old_log_e2[idx];
                    if e0 < e1.max(e2) {
                        // If energy is going down already, continue the trend.
                        let mut slope = (e1 - e0).max(0.5 * (e2 - e0));
                        slope = slope.min(2.0);
                        let mut energy = e0 - 0.0f32.max((1 + missing) as f32 * slope);
                        energy = (-20.0f32).max(energy);
                        self.old_band_e[idx] = energy;
                    } else {
                        // Otherwise take the min of the last frames.
                        self.old_band_e[idx] = e0.min(e1).min(e2);
                    }
                    // Shorter frames have more natural fluctuations -- play it safe.
                    self.old_band_e[idx] -= safety;
                }
            }
        }
        quant_bands::unquant_coarse_energy(
            start,
            end,
            &mut self.old_band_e,
            NB_EBANDS,
            intra_ener,
            rd,
            c,
            lm,
        );

        tf_decode(start, end, is_transient, &mut self.frame.tf_res, lm, rd);

        // Spreading decision.
        tell = rd.tell() as i32;
        let spread_decision = if tell + 4 <= total_bits {
            rd.decode_icdf_raw(&SPREAD_ICDF, 5)
        } else {
            SPREAD_NORMAL
        };

        // Dynamic allocation.
        let mut cap = [0i32; NB_EBANDS];
        rate::init_caps(&self.mode, &mut cap, lm, c);

        let mut offsets = [0i32; NB_EBANDS];
        let mut dynalloc_logp = 6;
        let mut total_bits_frac = total_bits << BITRES;
        let mut tell_frac = rd.tell_frac() as i32;
        for i in start..end {
            let width = c * (self.mode.eb(i + 1) - self.mode.eb(i)) << lm;
            // quanta is 6 bits, but no more than 1 bit/sample and no less
            // than 1/8 bit/sample.
            let quanta = ((width << BITRES) as i32).min((6 << BITRES).max(width as i32));
            let mut dynalloc_loop_logp = dynalloc_logp;
            let mut boost = 0i32;
            while tell_frac + (dynalloc_loop_logp << BITRES) < total_bits_frac && boost < cap[i] {
                let flag = rd.decode_logp(dynalloc_loop_logp as usize);
                tell_frac = rd.tell_frac() as i32;
                if !flag {
                    break;
                }
                boost += quanta;
                total_bits_frac -= quanta;
                dynalloc_loop_logp = 1;
            }
            offsets[i] = boost;
            if boost > 0 {
                dynalloc_logp = 2.max(dynalloc_logp - 1);
            }
        }

        let alloc_trim = if tell_frac + (6 << BITRES) <= total_bits_frac {
            rd.decode_icdf_raw(&TRIM_ICDF, 7) as i32
        } else {
            5
        };

        let mut bits = (total_bits << BITRES) - rd.tell_frac() as i32 - 1;
        let anti_collapse_rsv = if is_transient && lm >= 2 && bits >= ((lm as i32 + 2) << BITRES) {
            1 << BITRES
        } else {
            0
        };
        bits -= anti_collapse_rsv;

        let mut pulses = [0i32; NB_EBANDS];
        let mut fine_quant = [0i32; NB_EBANDS];
        let mut fine_priority = [0i32; NB_EBANDS];
        let mut intensity = 0usize;
        let mut dual_stereo = false;
        let mut balance = 0i32;
        let coded_bands = rate::clt_compute_allocation(
            &self.mode,
            start,
            end,
            &offsets,
            &cap,
            alloc_trim,
            &mut intensity,
            &mut dual_stereo,
            bits,
            &mut balance,
            &mut pulses,
            &mut fine_quant,
            &mut fine_priority,
            c,
            lm,
            rd,
        );

        quant_bands::unquant_fine_energy(
            start,
            end,
            &mut self.old_band_e,
            NB_EBANDS,
            None,
            &fine_quant,
            rd,
            c,
        );

        // QEXT: decode the extension's own energy, split its bit budget
        // between the main bands and the extra bands, and refine the main
        // band fine energy from the extension stream.
        #[cfg(feature = "qext")]
        let qext_len = qext.map_or(0, |q| q.len());
        #[cfg(feature = "qext")]
        let qext_bytes = if qext.is_some() && qext_len <= QEXT_PAYLOAD_SIZE_CAP {
            qext_len
        } else {
            0
        };
        #[cfg(feature = "qext")]
        let mut ext_dec = RangeDecoder::new(if qext_bytes > 0 { qext.unwrap() } else { &[] });
        #[cfg(feature = "qext")]
        let mut qext_mode: Option<QextMode> = None;
        #[cfg(feature = "qext")]
        let mut qext_end = 0usize;
        #[cfg(feature = "qext")]
        let mut qext_intensity = 0usize;
        #[cfg(feature = "qext")]
        let mut qext_dual_stereo = false;
        #[cfg(feature = "qext")]
        let mut extra_quant = [0i32; NB_EBANDS + NB_QEXT_BANDS];
        #[cfg(feature = "qext")]
        let mut extra_pulses = [0i32; NB_EBANDS + NB_QEXT_BANDS];

        #[cfg(feature = "qext")]
        {
            if qext_bytes > 0 && end == NB_EBANDS {
                qext_end = if ext_dec.decode_logp(1) {
                    NB_QEXT_BANDS
                } else {
                    2
                };
                if c == 2 {
                    qext_intensity = ext_dec.decode_uint((qext_end + 1) as u32) as usize;
                    if qext_intensity != 0 {
                        qext_dual_stereo = ext_dec.decode_logp(1);
                    }
                }
                let qext_intra_ener = if ext_dec.tell() as i32 + 3 <= qext_bytes as i32 * 8 {
                    ext_dec.decode_logp(3)
                } else {
                    false
                };
                quant_bands::unquant_coarse_energy(
                    0,
                    qext_end,
                    &mut self.qext_old_band_e,
                    NB_QEXT_BANDS,
                    qext_intra_ener,
                    &mut ext_dec,
                    c,
                    lm,
                );
                qext_mode = Some(QextMode::new());
            }
            let qext_bits = ((qext_bytes as i32) << 3 << BITRES) - ext_dec.tell_frac() as i32 - 1;
            rate::clt_compute_extra_allocation(
                &self.mode,
                qext_mode.as_ref(),
                start,
                end,
                qext_end,
                qext_bits,
                &mut extra_pulses,
                &mut extra_quant,
                c,
                lm,
                &mut ext_dec,
            );
            if qext_bytes > 0 {
                quant_bands::unquant_fine_energy(
                    start,
                    end,
                    &mut self.old_band_e,
                    NB_EBANDS,
                    Some(&fine_quant),
                    &extra_quant,
                    &mut ext_dec,
                    c,
                );
            }
        }

        // Move the decode buffer one frame to the left.
        for ch in 0..cc {
            copy_within_forward(
                &mut self.decode_mem[ch],
                n,
                DECODE_BUFFER_SIZE + OVERLAP - n,
            );
        }

        // Decode the fixed codebook.
        let mut x = std::mem::take(&mut self.x);
        let mut y = std::mem::take(&mut self.y);
        {
            #[cfg(not(feature = "qext"))]
            let mut dummy_ext_dec = RangeDecoder::new(&[]);
            #[cfg(feature = "qext")]
            let mut ext_state = ExtState {
                dec: &mut ext_dec,
                total_bits: (qext_bytes as i32) * (8 << BITRES),
                extra_pulses: &extra_pulses,
                cap: Some(&cap[..]),
                extra_bands: false,
                enabled: qext_bytes > 0,
            };
            #[cfg(not(feature = "qext"))]
            let mut ext_state = ExtState::disabled(&mut dummy_ext_dec);
            let yslice = if c == 2 { Some(&mut y[..n]) } else { None };
            bands::quant_all_bands(
                rd,
                &self.mode.band_config(),
                start,
                end,
                &mut x[..n],
                yslice,
                &mut self.frame.collapse_masks,
                &pulses,
                short_blocks,
                spread_decision,
                dual_stereo,
                intensity,
                &self.frame.tf_res,
                total_bits * 8 - anti_collapse_rsv,
                balance,
                lm,
                coded_bands,
                &mut self.rng,
                cc == 1,
                &mut ext_state,
            );
        }

        // QEXT layer: decode the extra bands into the top of the spectrum.
        #[cfg(feature = "qext")]
        if let Some(qm) = qext_mode.as_ref() {
            let mut dummy_dec = RangeDecoder::new(&[]);
            let zeros = [0i32; NB_EBANDS];
            let mut qext_collapse = [0u8; 2 * NB_QEXT_BANDS];
            let mut ext_balance = (qext_bytes as i32) * (8 << BITRES) - ext_dec.tell_frac() as i32;
            for i in 0..qext_end {
                ext_balance -=
                    extra_pulses[NB_EBANDS + i] + c as i32 * (extra_quant[NB_EBANDS + i] << BITRES);
            }
            quant_bands::unquant_fine_energy(
                0,
                qext_end,
                &mut self.qext_old_band_e,
                NB_QEXT_BANDS,
                None,
                &extra_quant[NB_EBANDS..],
                &mut ext_dec,
                c,
            );
            let mut ext_state2 = ExtState {
                dec: &mut dummy_dec,
                total_bits: 0,
                extra_pulses: &zeros,
                cap: None,
                extra_bands: true,
                enabled: true,
            };
            let yslice = if c == 2 { Some(&mut y[..n]) } else { None };
            bands::quant_all_bands(
                &mut ext_dec,
                &qm.band_config(),
                0,
                qext_end,
                &mut x[..n],
                yslice,
                &mut qext_collapse,
                &extra_pulses[NB_EBANDS..],
                short_blocks,
                spread_decision,
                qext_dual_stereo,
                qext_intensity,
                &zeros,
                (qext_bytes as i32) * (8 << BITRES),
                ext_balance,
                lm,
                qext_end,
                &mut self.rng,
                cc == 1,
                &mut ext_state2,
            );
        }

        let anti_collapse_on = if anti_collapse_rsv > 0 {
            rd.decode_bits(1) != 0
        } else {
            false
        };

        #[cfg(feature = "qext")]
        let finalise_old = if qext_bytes > 0 {
            None
        } else {
            Some(&mut self.old_band_e)
        };
        #[cfg(not(feature = "qext"))]
        let finalise_old = Some(&mut self.old_band_e);
        quant_bands::unquant_energy_finalise(
            start,
            end,
            finalise_old,
            &fine_quant,
            &fine_priority,
            total_bits - rd.tell() as i32,
            rd,
            c,
        );

        if anti_collapse_on {
            self.rng = quant_bands::anti_collapse(
                &self.mode,
                &mut x[..c * n],
                &self.frame.collapse_masks,
                lm,
                c,
                n,
                start,
                end,
                &self.old_band_e,
                &self.old_log_e,
                &self.old_log_e2,
                &pulses,
                self.rng,
            );
        }

        if silence {
            for i in 0..c * NB_EBANDS {
                self.old_band_e[i] = -28.0;
            }
        }
        if self.prefilter_and_fold {
            self.prefilter_and_fold(n);
        }

        // Synthesis: denormalise, inverse MDCT and overlap-add.
        #[cfg(feature = "qext")]
        let qext_e = self.qext_old_band_e;
        #[cfg(feature = "qext")]
        let qext_synth = qext_mode.as_ref().map(|qm| (qm, &qext_e[..], qext_end));
        #[cfg(not(feature = "qext"))]
        let qext_synth: Option<(&QextMode, &[f32], usize)> = None;
        self.celt_synthesis(
            &x[..n],
            &y[..n],
            is_transient,
            lm,
            start,
            eff_end,
            c,
            silence,
            qext_synth,
        );

        // Post-filter.
        for ch in 0..cc {
            self.postfilter_period = self.postfilter_period.max(COMBFILTER_MINPERIOD);
            self.postfilter_period_old = self.postfilter_period_old.max(COMBFILTER_MINPERIOD);
            let off = DECODE_BUFFER_SIZE - n;
            comb_filter(
                &mut self.decode_mem[ch],
                off,
                self.postfilter_period_old,
                self.postfilter_period,
                SHORT_MDCT_SIZE,
                self.postfilter_gain_old,
                self.postfilter_gain,
                self.postfilter_tapset_old,
                self.postfilter_tapset,
            );
            if lm != 0 {
                comb_filter(
                    &mut self.decode_mem[ch],
                    off + SHORT_MDCT_SIZE,
                    self.postfilter_period,
                    postfilter_pitch,
                    n - SHORT_MDCT_SIZE,
                    self.postfilter_gain,
                    postfilter_gain,
                    self.postfilter_tapset,
                    postfilter_tapset,
                );
            }
        }
        self.postfilter_period_old = self.postfilter_period;
        self.postfilter_gain_old = self.postfilter_gain;
        self.postfilter_tapset_old = self.postfilter_tapset;
        self.postfilter_period = postfilter_pitch;
        self.postfilter_gain = postfilter_gain;
        self.postfilter_tapset = postfilter_tapset;
        if lm != 0 {
            self.postfilter_period_old = self.postfilter_period;
            self.postfilter_gain_old = self.postfilter_gain;
            self.postfilter_tapset_old = self.postfilter_tapset;
        }

        // Energy history.
        if c == 1 {
            self.old_band_e.copy_within(..NB_EBANDS, NB_EBANDS);
        }
        if !is_transient {
            self.old_log_e2 = self.old_log_e;
            self.old_log_e = self.old_band_e;
        } else {
            for i in 0..2 * NB_EBANDS {
                self.old_log_e[i] = self.old_log_e[i].min(self.old_band_e[i]);
            }
        }
        // In normal circumstances, we only allow the noise floor to increase
        // by up to 2.4 dB/second, but when we're in DTX we give the weight of
        // all missing packets to the update packet.
        let max_background_increase = 160.min(self.loss_duration + m as i32) as f32 * 0.001;
        for i in 0..2 * NB_EBANDS {
            self.background_log_e[i] =
                (self.background_log_e[i] + max_background_increase).min(self.old_band_e[i]);
        }
        for ch in 0..2 {
            for i in 0..start {
                self.old_band_e[ch * NB_EBANDS + i] = 0.0;
                self.old_log_e[ch * NB_EBANDS + i] = -28.0;
                self.old_log_e2[ch * NB_EBANDS + i] = -28.0;
            }
            for i in end..NB_EBANDS {
                self.old_band_e[ch * NB_EBANDS + i] = 0.0;
                self.old_log_e[ch * NB_EBANDS + i] = -28.0;
                self.old_log_e2[ch * NB_EBANDS + i] = -28.0;
            }
        }
        self.rng = rd.range;
        #[cfg(feature = "qext")]
        if qext_bytes > 0 {
            self.rng ^= ext_dec.range();
        }

        // De-emphasis and output.
        self.deemphasis(n, cc, out);

        self.loss_duration = 0;
        self.plc_duration = 0;
        self.last_frame_type = FRAME_NORMAL;
        self.prefilter_and_fold = false;

        self.x = x;
        self.y = y;
    }

    /// Denormalise the bands and run the inverse MDCT into the decode
    /// buffer.
    #[allow(clippy::too_many_arguments)]
    fn celt_synthesis(
        &mut self,
        x: &[f32],
        y: &[f32],
        is_transient: bool,
        lm: usize,
        start: usize,
        eff_end: usize,
        c: usize,
        silence: bool,
        qext: Option<(&QextMode, &[f32], usize)>,
    ) {
        let m = 1usize << lm;
        let n = m * SHORT_MDCT_SIZE;
        let cc = self.channels;
        // At 48 kHz only the first two QEXT bands are below Nyquist
        // (`if (mode->Fs != 96000) qext_end=2;` in the reference).
        let qext = qext.map(|(qm, e, end)| (qm, e, end.min(2)));

        let (b_count, nb, shift) = if is_transient {
            (m, SHORT_MDCT_SIZE, MAX_LM)
        } else {
            (1, n, MAX_LM - lm)
        };

        let mut freq = [0f32; MAX_FRAME_SIZE];
        let out_off = DECODE_BUFFER_SIZE - n;
        let window = &tables::WINDOW;

        if cc == 2 && c == 1 {
            // Copying a mono stream to two channels.
            quant_bands::denormalise_bands(
                &self.mode.ebands,
                x,
                &mut freq,
                &self.old_band_e,
                start,
                eff_end,
                m,
                self.downsample,
                silence,
            );
            if let Some((qm, e, qend)) = qext {
                quant_bands::denormalise_bands(
                    qm.ebands(),
                    x,
                    &mut freq,
                    e,
                    0,
                    qend,
                    m,
                    self.downsample,
                    silence,
                );
            }
            // Store a temporary copy in the output buffer because the IMDCT
            // destroys its input.
            let tmp_off = out_off + OVERLAP / 2;
            self.decode_mem[1][tmp_off..tmp_off + n].copy_from_slice(&freq[..n]);
            {
                let (dm0, dm1) = self.decode_mem.split_at_mut(1);
                for b in 0..b_count {
                    self.mode.mdct.backward(
                        &dm1[0][tmp_off + b..],
                        &mut dm0[0][out_off + nb * b..],
                        window,
                        OVERLAP,
                        shift,
                        b_count,
                    );
                }
            }
            for b in 0..b_count {
                self.mode.mdct.backward(
                    &freq[b..],
                    &mut self.decode_mem[1][out_off + nb * b..],
                    window,
                    OVERLAP,
                    shift,
                    b_count,
                );
            }
        } else if cc == 1 && c == 2 {
            // Downmixing a stereo stream to mono.
            let tmp_off = out_off + OVERLAP / 2;
            quant_bands::denormalise_bands(
                &self.mode.ebands,
                x,
                &mut freq,
                &self.old_band_e,
                start,
                eff_end,
                m,
                self.downsample,
                silence,
            );
            quant_bands::denormalise_bands(
                &self.mode.ebands,
                y,
                &mut self.decode_mem[0][tmp_off..tmp_off + n],
                &self.old_band_e[NB_EBANDS..],
                start,
                eff_end,
                m,
                self.downsample,
                silence,
            );
            if let Some((qm, e, qend)) = qext {
                quant_bands::denormalise_bands(
                    qm.ebands(),
                    x,
                    &mut freq,
                    e,
                    0,
                    qend,
                    m,
                    self.downsample,
                    silence,
                );
                quant_bands::denormalise_bands(
                    qm.ebands(),
                    y,
                    &mut self.decode_mem[0][tmp_off..tmp_off + n],
                    &e[NB_QEXT_BANDS..],
                    0,
                    qend,
                    m,
                    self.downsample,
                    silence,
                );
            }
            for i in 0..n {
                freq[i] = 0.5 * freq[i] + 0.5 * self.decode_mem[0][tmp_off + i];
            }
            for b in 0..b_count {
                self.mode.mdct.backward(
                    &freq[b..],
                    &mut self.decode_mem[0][out_off + nb * b..],
                    window,
                    OVERLAP,
                    shift,
                    b_count,
                );
            }
        } else {
            for ch in 0..cc {
                let src = if ch == 0 { x } else { y };
                quant_bands::denormalise_bands(
                    &self.mode.ebands,
                    src,
                    &mut freq,
                    &self.old_band_e[ch * NB_EBANDS..],
                    start,
                    eff_end,
                    m,
                    self.downsample,
                    silence,
                );
                if let Some((qm, e, qend)) = qext {
                    quant_bands::denormalise_bands(
                        qm.ebands(),
                        src,
                        &mut freq,
                        &e[ch * NB_QEXT_BANDS..],
                        0,
                        qend,
                        m,
                        self.downsample,
                        silence,
                    );
                }
                for b in 0..b_count {
                    self.mode.mdct.backward(
                        &freq[b..],
                        &mut self.decode_mem[ch][out_off + nb * b..],
                        window,
                        OVERLAP,
                        shift,
                        b_count,
                    );
                }
            }
        }
    }

    /// De-emphasis filter and interleaved output (adds to `out`).
    fn deemphasis(&mut self, n: usize, cc: usize, out: &mut [f32]) {
        self.deemphasis_impl(n, cc, out, true);
    }

    /// De-emphasis filter and interleaved output.
    ///
    /// When `accum` is set the result is added to `out`, otherwise `out` is
    /// overwritten.  This mirrors the `accum` argument of the reference
    /// decoder (`celt_accum`), which is set whenever CELT runs on top of the
    /// SILK output.
    ///
    /// This is a first-order recurrence per channel: it cannot be
    /// vectorised across time without reassociating the arithmetic, which
    /// would change the result.  A two-lane RVV version (one channel per
    /// lane, `vfmv.v.f` + `vfslide1down.vf` to gather the pair) was measured
    /// on the SpacemiT K1 at 0.85x the speed of this scalar loop - the wider
    /// dependency chain costs more than the second channel saves - so the
    /// scalar code stays.
    fn deemphasis_impl(&mut self, n: usize, cc: usize, out: &mut [f32], accum: bool) {
        const SCALE: f32 = 1.0 / 32768.0;
        const EPS: f32 = 1e-30;
        let off = DECODE_BUFFER_SIZE - n;
        let coef0 = PREEMPH[0];
        let ds = self.downsample;
        if ds == 1 {
            if cc == 2 {
                // Both channels run the same first-order IIR with independent
                // state.  Interleaving them gives the scheduler two dependency
                // chains to overlap, and working on slices lets LLVM drop the
                // per-sample bounds checks.  Every sample keeps the reference
                // operation order: tmp = (x + EPS) + mem, mem = coef0 * tmp.
                let b0 = &self.decode_mem[0][off..off + n];
                let b1 = &self.decode_mem[1][off..off + n];
                let mut m0 = self.preemph_mem_d[0];
                let mut m1 = self.preemph_mem_d[1];
                let o = &mut out[..2 * n];
                if accum {
                    for (j, oo) in o.chunks_exact_mut(2).enumerate() {
                        let t0 = (b0[j] + EPS) + m0;
                        m0 = coef0 * t0;
                        let t1 = (b1[j] + EPS) + m1;
                        m1 = coef0 * t1;
                        oo[0] += t0 * SCALE;
                        oo[1] += t1 * SCALE;
                    }
                } else {
                    // Two samples per iteration: the two channel chains stay
                    // independent, and the four results are stored together.
                    let mut j = 0;
                    while j + 2 <= n {
                        let t0a = (b0[j] + EPS) + m0;
                        m0 = coef0 * t0a;
                        let t1a = (b1[j] + EPS) + m1;
                        m1 = coef0 * t1a;
                        let t0b = (b0[j + 1] + EPS) + m0;
                        m0 = coef0 * t0b;
                        let t1b = (b1[j + 1] + EPS) + m1;
                        m1 = coef0 * t1b;
                        o[2 * j] = t0a * SCALE;
                        o[2 * j + 1] = t1a * SCALE;
                        o[2 * j + 2] = t0b * SCALE;
                        o[2 * j + 3] = t1b * SCALE;
                        j += 2;
                    }
                    if j < n {
                        let t0 = (b0[j] + EPS) + m0;
                        m0 = coef0 * t0;
                        let t1 = (b1[j] + EPS) + m1;
                        m1 = coef0 * t1;
                        o[2 * j] = t0 * SCALE;
                        o[2 * j + 1] = t1 * SCALE;
                    }
                }
                self.preemph_mem_d = [m0, m1];
            } else {
                for ch in 0..cc {
                    let mut mem = self.preemph_mem_d[ch];
                    let buf = &self.decode_mem[ch][off..off + n];
                    // Exactly the `n` interleaved slots belonging to channel
                    // `ch`, so `step_by(cc)` visits one sample per frame.
                    let o = &mut out[ch..ch + (n - 1) * cc + 1];
                    if accum {
                        for (j, ov) in o.iter_mut().step_by(cc).enumerate() {
                            let tmp = (buf[j] + EPS) + mem;
                            mem = coef0 * tmp;
                            *ov += tmp * SCALE;
                        }
                    } else {
                        for (j, ov) in o.iter_mut().step_by(cc).enumerate() {
                            let tmp = (buf[j] + EPS) + mem;
                            mem = coef0 * tmp;
                            *ov = tmp * SCALE;
                        }
                    }
                    self.preemph_mem_d[ch] = mem;
                }
            }
            return;
        }
        // Downsampled output: the de-emphasis state is updated on every
        // 48 kHz sample, but only every `ds`-th one is written (`Nd =
        // N/downsample` in the reference).
        let nd = n / ds;
        for ch in 0..cc {
            let mut mem = self.preemph_mem_d[ch];
            let buf = &self.decode_mem[ch][off..off + n];
            let olen = if nd == 0 { 0 } else { (nd - 1) * cc + 1 };
            let o = &mut out[ch..ch + olen];
            if accum {
                for (k, ov) in o.iter_mut().step_by(cc).enumerate() {
                    let base = k * ds;
                    let first = (buf[base] + EPS) + mem;
                    mem = coef0 * first;
                    for d in 1..ds {
                        let tmp = (buf[base + d] + EPS) + mem;
                        mem = coef0 * tmp;
                    }
                    *ov += first * SCALE;
                }
            } else {
                for (k, ov) in o.iter_mut().step_by(cc).enumerate() {
                    let base = k * ds;
                    let first = (buf[base] + EPS) + mem;
                    mem = coef0 * first;
                    for d in 1..ds {
                        let tmp = (buf[base + d] + EPS) + mem;
                        mem = coef0 * tmp;
                    }
                    *ov = first * SCALE;
                }
            }
            // Keep the filter state exact if `n` is not a multiple of `ds`.
            for j in nd * ds..n {
                let tmp = (buf[j] + EPS) + mem;
                mem = coef0 * tmp;
            }
            self.preemph_mem_d[ch] = mem;
        }
    }

    /// Conceal one lost frame, producing interleaved f32 output at the API
    /// rate.
    ///
    /// This is the CELT part of `opus_decode()` called with `NULL` data: it
    /// runs `celt_decode_lost()` and the de-emphasis, and updates all CELT
    /// decoder state exactly like the reference (loss duration, pitch and
    /// excitation history, post-filter, energy and background-noise
    /// estimates, LCG state and the pre-filter/fold flag).
    ///
    /// * For a CELT-only stream (`start == 0`) `out` is **overwritten**,
    ///   exactly like `opus_decode()`'s CELT-only path.
    /// * For a hybrid stream (`start == 17`) the concealed CELT signal is
    ///   **added** to `out`, because the reference lets CELT accumulate on
    ///   top of the SILK PLC output.
    ///
    /// `duration` is the frame duration requested by the caller.  Like
    /// `opus_decode()` it is clamped to the duration of the last decoded
    /// frame and requests longer than 20 ms are split into chunks of at most
    /// 20 ms (with the reference's 2.5 ms rounding).  The PLC itself always
    /// runs at 48 kHz; for lower API rates the output is decimated by
    /// [`Celt::downsample`].  Returns the number of samples per channel
    /// produced at the API rate.
    #[allow(dead_code)]
    pub fn conceal(&mut self, out: &mut [f32], duration: FrameDuration) -> Result<usize> {
        self.conceal_with_dred(out, duration, None)
    }

    /// Like [`conceal`](Self::conceal), with a deep-PLC engine that takes over
    /// the concealment when DRED features are queued (or deep PLC is enabled).
    #[allow(dead_code)]
    pub fn conceal_with_dred(
        &mut self,
        out: &mut [f32],
        duration: FrameDuration,
        dred: Option<&mut DredPlc>,
    ) -> Result<usize> {
        self.conceal_samples_with_dred(out, duration.samples_48k(), dred)
    }

    /// Like [`conceal`](Self::conceal), with the requested duration in
    /// samples per channel at 48 kHz (`out` receives
    /// `requested / downsample` samples).
    #[allow(dead_code)]
    pub(crate) fn conceal_samples(&mut self, out: &mut [f32], requested: usize) -> Result<usize> {
        self.conceal_samples_with_dred(out, requested, None)
    }

    /// Like [`conceal_samples`](Self::conceal_samples), with a deep-PLC engine.
    #[allow(dead_code)]
    pub(crate) fn conceal_samples_with_dred(
        &mut self,
        out: &mut [f32],
        requested: usize,
        dred: Option<&mut DredPlc>,
    ) -> Result<usize> {
        let band = self.last_band.clone();
        self.conceal_samples_in_band(out, requested, dred, band)
    }

    /// Like [`conceal_samples_with_dred`](Self::conceal_samples_with_dred),
    /// with an explicit band range.
    ///
    /// Used for mode-transition concealment, where the reference uses the CELT
    /// state of the previous frame (start band 0 for CELT-only, 17 for hybrid)
    /// and the end band of that frame.
    pub(crate) fn conceal_samples_in_band(
        &mut self,
        out: &mut [f32],
        requested: usize,
        mut dred: Option<&mut DredPlc>,
        band: Range<usize>,
    ) -> Result<usize> {
        let channels = self.channels;
        let ds = self.downsample;
        let produced = requested / ds;
        if out.len() < produced * channels {
            return Err(Error::InvalidConfig);
        }
        if !self.started {
            // Nothing was decoded yet: like opus_decode() we can only return
            // silence and leave the decoder state untouched.
            for v in out[..produced * channels].iter_mut() {
                *v = 0.0;
            }
            return Ok(produced);
        }

        let last = self.last_duration.samples_48k();
        let accum = band.start != 0;
        let mut remaining = requested;
        let mut done = 0usize;
        while remaining > 0 {
            // opus_decode_frame() never conceals more than the last packet's
            // frame size, and rounds odd sizes to 2.5/5/10 ms.
            let mut take = remaining.min(960).min(last);
            if take > 480 {
                if take < 960 {
                    take = 480;
                }
            } else if take > 240 && take < 480 {
                take = 240;
            }
            if take == 0 {
                break;
            }
            if take < SHORT_MDCT_SIZE {
                return Err(Error::InvalidConfig);
            }
            self.conceal_one(
                &mut out[(done / ds) * channels..((done + take) / ds) * channels],
                take,
                band.clone(),
                accum,
                dred.as_deref_mut(),
            );
            done += take;
            remaining -= take;
        }
        Ok(done / ds)
    }

    /// One `celt_decode_lost()` + de-emphasis call of `n` samples per channel.
    #[allow(dead_code)]
    fn conceal_one(
        &mut self,
        out: &mut [f32],
        n: usize,
        band: Range<usize>,
        accum: bool,
        dred: Option<&mut DredPlc>,
    ) {
        let lm = match n {
            120 => 0,
            240 => 1,
            480 => 2,
            _ => 3,
        };
        let start = band.start;
        let end = band.end.min(NB_EBANDS);
        let c = self.channels;
        let eff_end = start.max(end.min(NB_EBANDS));
        let mut curr_frame_type = FRAME_PLC_PERIODIC;
        if self.plc_duration >= 40 || start != 0 || self.skip_plc {
            curr_frame_type = FRAME_PLC_NOISE;
        }
        let mut dred = dred;
        if start == 0 && dred.is_some() {
            if self.deep_plc && self.plc_duration < 80 && !self.skip_plc {
                curr_frame_type = FRAME_PLC_NEURAL;
            }
            if dred.as_ref().map(|d| d.has_pending_fec()).unwrap_or(false) {
                curr_frame_type = FRAME_DRED;
            }
        }

        if curr_frame_type == FRAME_PLC_NOISE {
            // Noise-based PLC/CNG.
            for ch in 0..c {
                copy_within_forward(
                    &mut self.decode_mem[ch],
                    n,
                    DECODE_BUFFER_SIZE + OVERLAP - n,
                );
            }
            if self.prefilter_and_fold {
                self.prefilter_and_fold(n);
            }

            // Energy decay.
            let mut decay = (1 << lm) as f32 * 0.0625;
            if self.last_frame_type != FRAME_PLC_NOISE {
                let extra = 160.min(self.loss_duration) as f32 * 0.0625;
                decay += if 1.0f32 > extra { 1.0f32 } else { extra };
            }
            for ch in 0..c {
                for i in start..end {
                    let idx = ch * NB_EBANDS + i;
                    self.old_band_e[idx] =
                        self.background_log_e[idx].max(self.old_band_e[idx] - decay);
                }
            }

            let mut seed = self.rng;
            let mut x = vec![0.0f32; c * n];
            for ch in 0..c {
                for i in start..eff_end {
                    let boffs = n * ch + (self.mode.eb(i) << lm);
                    let blen = (self.mode.eb(i + 1) - self.mode.eb(i)) << lm;
                    for j in 0..blen {
                        seed = plc::lcg_rand(seed);
                        x[boffs + j] = ((seed as i32) >> 20) as f32;
                    }
                    vq::renormalise_vector(&mut x[boffs..], blen, 1.0);
                }
            }
            self.rng = seed;

            {
                let (x0, x1) = x.split_at(n);
                self.celt_synthesis(x0, x1, false, lm, start, eff_end, c, false, None);
            }

            // Run the post-filter with the last parameters.
            for ch in 0..c {
                self.postfilter_period = self.postfilter_period.max(COMBFILTER_MINPERIOD);
                self.postfilter_period_old = self.postfilter_period_old.max(COMBFILTER_MINPERIOD);
                let off = DECODE_BUFFER_SIZE - n;
                comb_filter(
                    &mut self.decode_mem[ch],
                    off,
                    self.postfilter_period_old,
                    self.postfilter_period,
                    SHORT_MDCT_SIZE,
                    self.postfilter_gain_old,
                    self.postfilter_gain,
                    self.postfilter_tapset_old,
                    self.postfilter_tapset,
                );
                if lm != 0 {
                    comb_filter(
                        &mut self.decode_mem[ch],
                        off + SHORT_MDCT_SIZE,
                        self.postfilter_period,
                        self.postfilter_period,
                        n - SHORT_MDCT_SIZE,
                        self.postfilter_gain,
                        self.postfilter_gain,
                        self.postfilter_tapset,
                        self.postfilter_tapset,
                    );
                }
            }
            self.postfilter_period_old = self.postfilter_period;
            self.postfilter_gain_old = self.postfilter_gain;
            self.postfilter_tapset_old = self.postfilter_tapset;

            self.prefilter_and_fold = false;
            // Skip regular PLC until we get two consecutive packets.
            self.skip_plc = true;
        } else {
            // Pitch-based PLC.
            let mut fade = 1.0f32;
            let curr_neural = curr_frame_type == FRAME_PLC_NEURAL || curr_frame_type == FRAME_DRED;
            let last_neural =
                self.last_frame_type == FRAME_PLC_NEURAL || self.last_frame_type == FRAME_DRED;
            if self.last_frame_type != FRAME_PLC_PERIODIC && !(last_neural && curr_neural) {
                self.last_pitch_index = plc::plc_pitch_search(&self.decode_mem, c);
            } else if self.plc_duration * SHORT_MDCT_SIZE as i32 >= self.last_pitch_index as i32 {
                fade = 0.8;
            }
            let pitch_index = self.last_pitch_index;
            if curr_neural && !last_neural {
                if let Some(plc) = dred.as_deref_mut() {
                    self.update_plc_state(plc);
                }
            }
            let recompute =
                self.last_frame_type != FRAME_PLC_PERIODIC && !(last_neural && curr_neural);
            // We want the excitation for 2 pitch periods in order to look
            // for a decaying signal, and at least max_period to search for
            // pitch multiples.
            let exc_length = plc::MAX_PERIOD.max(2 * pitch_index);
            let mut sig = vec![0.0f32; exc_length + plc::CELT_LPC_ORDER];
            let mut exc = vec![0.0f32; exc_length];
            let mut old_overlap = vec![0.0f32; OVERLAP >> 1];
            let mut etmp = vec![0.0f32; OVERLAP];

            for ch in 0..c {
                let mut buf = std::mem::take(&mut self.decode_mem[ch]);
                for i in 0..exc_length + plc::CELT_LPC_ORDER {
                    sig[i] = buf[DECODE_BUFFER_SIZE - exc_length - plc::CELT_LPC_ORDER + i];
                }

                if recompute {
                    // Compute LPC coefficients for the last max_period samples
                    // before the first loss so we can work in the
                    // excitation-filter domain.
                    let mut ac = [0.0f32; plc::CELT_LPC_ORDER + 1];
                    let aoff = exc_length - plc::MAX_PERIOD + plc::CELT_LPC_ORDER;
                    plc::autocorr(
                        &sig[aoff..exc_length + plc::CELT_LPC_ORDER],
                        &mut ac,
                        Some(&tables::WINDOW),
                        OVERLAP,
                        plc::CELT_LPC_ORDER,
                        plc::MAX_PERIOD,
                    );
                    // Add a noise floor of -40 dB.
                    ac[0] *= 1.0001;
                    // Use lag windowing to stabilize the Levinson-Durbin
                    // recursion.
                    for i in 1..=plc::CELT_LPC_ORDER {
                        ac[i] -= ac[i] * (0.008 * i as f32) * (0.008 * i as f32);
                    }
                    let loff = ch * plc::CELT_LPC_ORDER;
                    plc::celt_lpc(
                        &mut self.lpc[loff..loff + plc::CELT_LPC_ORDER],
                        &ac,
                        plc::CELT_LPC_ORDER,
                        0.001,
                    );
                }
                // Initialize the LPC history with the samples just before
                // the start of the region for which we're computing the
                // excitation.
                let loff = ch * plc::CELT_LPC_ORDER;
                plc::celt_fir(
                    &sig,
                    plc::CELT_LPC_ORDER,
                    &self.lpc[loff..loff + plc::CELT_LPC_ORDER],
                    &mut exc,
                    exc_length,
                    plc::CELT_LPC_ORDER,
                );

                // Check if the waveform is decaying, and if so how fast.  We
                // do this to avoid adding energy when concealing in a segment
                // with decaying energy.
                let decay;
                if recompute {
                    let mut e1 = 1.0f32;
                    let mut e2 = 1.0f32;
                    for i in 0..pitch_index {
                        let e = exc[exc_length - pitch_index + i];
                        e1 += e * e;
                        let e = exc[exc_length - 2 * pitch_index + i];
                        e2 += e * e;
                    }
                    e1 = if e1 < e2 { e1 } else { e2 };
                    decay = (e1 / e2).sqrt();
                    self.plc_decay[ch] = decay;
                } else {
                    decay = self.plc_decay[ch];
                }

                // Use a large integer multiple of the pitch period to avoid
                // repeating a short sequence too many times, stopping before
                // any >6 dB change.
                let mut pitch_index = pitch_index;
                {
                    let mut e0 = 1.0f32;
                    let k_max = exc_length / pitch_index;
                    for i in 0..pitch_index {
                        let e = exc[exc_length - pitch_index + i];
                        e0 += e * e;
                    }
                    let mut k = 2;
                    while k <= k_max {
                        let mut ek = 1.0f32;
                        for i in 0..pitch_index {
                            let e = exc[exc_length - k * pitch_index + i];
                            ek += e * e;
                        }
                        if ek < 0.25 * e0 || e0 < 0.25 * ek {
                            break;
                        }
                        k += 1;
                    }
                    pitch_index *= k - 1;
                }

                // Save the folded right-overlap tail from the previous MDCT
                // frame before moving the decoder memory one frame to the
                // left.
                if self.last_frame_type == FRAME_NORMAL {
                    old_overlap.copy_from_slice(
                        &buf[DECODE_BUFFER_SIZE..DECODE_BUFFER_SIZE + (OVERLAP >> 1)],
                    );
                }
                copy_within_forward(&mut buf, n, DECODE_BUFFER_SIZE - n);

                // Extrapolate from the end of the excitation with a period of
                // "pitch_index", scaling down each period by an additional
                // factor of "decay".
                let extrapolation_offset = exc_length - pitch_index;
                // We need to extrapolate enough samples to cover a complete
                // MDCT window (including overlap/2 samples on both sides).
                let extrapolation_len = n + OVERLAP;
                // We also apply fading if this is not the first loss.
                let mut attenuation = fade * decay;
                let mut s1 = 0.0f32;
                let mut j = 0usize;
                for i in 0..extrapolation_len {
                    if j >= pitch_index {
                        j -= pitch_index;
                        attenuation *= decay;
                    }
                    buf[DECODE_BUFFER_SIZE - n + i] = attenuation * exc[extrapolation_offset + j];
                    // Compute the expected energy of the attenuated signal
                    // whose excitation we're copying.
                    let tmp = attenuation * sig[extrapolation_offset + j + plc::CELT_LPC_ORDER];
                    s1 += tmp * tmp;
                    j += 1;
                }

                {
                    let mut lpc_mem = [0.0f32; plc::CELT_LPC_ORDER];
                    // Copy the last decoded samples (prior to the overlap
                    // region) to synthesis filter memory so we can have a
                    // continuous signal.
                    for i in 0..plc::CELT_LPC_ORDER {
                        lpc_mem[i] = buf[DECODE_BUFFER_SIZE - n - 1 - i];
                    }
                    // Apply the synthesis filter to convert the excitation
                    // back into the signal domain.
                    plc::celt_iir(
                        &mut buf,
                        DECODE_BUFFER_SIZE - n,
                        &self.lpc[loff..loff + plc::CELT_LPC_ORDER],
                        extrapolation_len,
                        plc::CELT_LPC_ORDER,
                        &mut lpc_mem,
                    );
                }

                // Check if the synthesis energy is higher than expected,
                // which can happen with the signal changes during our
                // window.  If so, attenuate.
                {
                    let mut s2 = 0.0f32;
                    for i in 0..extrapolation_len {
                        let tmp = buf[DECODE_BUFFER_SIZE - n + i];
                        s2 += tmp * tmp;
                    }
                    // This checks for an "explosion" in the synthesis.  The
                    // float test also catches NaNs from the IIR filter.
                    if !(s1 > 0.2 * s2) {
                        for i in 0..extrapolation_len {
                            buf[DECODE_BUFFER_SIZE - n + i] = 0.0;
                        }
                    } else if s1 < s2 {
                        let ratio = ((s1 + 1.0) / (s2 + 1.0)).sqrt();
                        for i in 0..OVERLAP {
                            let tmp_g = 1.0 - tables::WINDOW[i] * (1.0 - ratio);
                            buf[DECODE_BUFFER_SIZE - n + i] *= tmp_g;
                        }
                        for i in OVERLAP..extrapolation_len {
                            buf[DECODE_BUFFER_SIZE - n + i] *= ratio;
                        }
                    }
                }

                if self.last_frame_type == FRAME_NORMAL {
                    let xoff = DECODE_BUFFER_SIZE - n;
                    comb_filter_out(
                        &mut etmp,
                        &buf,
                        xoff,
                        self.postfilter_period_old,
                        OVERLAP,
                        -self.postfilter_gain_old,
                        self.postfilter_tapset_old,
                    );
                    for i in 0..OVERLAP / 2 {
                        let w1 = tables::WINDOW[i];
                        let w2 = tables::WINDOW[OVERLAP - 1 - i];
                        let x2 = old_overlap[i];
                        let x1 = w2 * etmp[OVERLAP - 1 - i] - w1 * etmp[i];
                        buf[xoff + i] = w2 * x2 - w1 * x1;
                        buf[xoff + OVERLAP - 1 - i] = w1 * x2 + w2 * x1;
                    }
                    comb_filter(
                        &mut buf,
                        xoff,
                        self.postfilter_period_old,
                        self.postfilter_period_old,
                        OVERLAP,
                        self.postfilter_gain_old,
                        self.postfilter_gain_old,
                        self.postfilter_tapset_old,
                        self.postfilter_tapset_old,
                    );
                }

                self.decode_mem[ch] = buf;
            }

            if curr_neural {
                if let Some(plc) = dred {
                    self.conceal_neural(plc, n, last_neural);
                }
            }

            self.prefilter_and_fold = true;
        }

        // Saturate to something large to avoid wrap-around.
        self.loss_duration = (self.loss_duration + (1 << lm)).min(10000);
        self.plc_duration = (self.plc_duration + (1 << lm)).min(10000);
        if curr_frame_type == FRAME_DRED {
            self.plc_duration = 0;
            self.skip_plc = false;
        }
        self.last_frame_type = curr_frame_type;

        self.deemphasis_impl(n, c, out, accum);
    }

    /// Prime the deep-PLC state from the decoder history, `update_plc_state()`:
    /// downsample the last 40 ms of 48 kHz output to 16 kHz and feed it to the
    /// LPCNet PLC.
    fn update_plc_state(&mut self, plc: &mut DredPlc) {
        let mut buf48k = [0.0f32; DECODE_BUFFER_SIZE];
        if self.channels == 1 {
            buf48k.copy_from_slice(&self.decode_mem[0][..DECODE_BUFFER_SIZE]);
        } else {
            for i in 0..DECODE_BUFFER_SIZE {
                buf48k[i] = 0.5 * (self.decode_mem[0][i] + self.decode_mem[1][i]);
            }
        }
        for i in 1..DECODE_BUFFER_SIZE {
            buf48k[i] += PLC_PREEMPHASIS * buf48k[i - 1];
        }
        self.plc_preemphasis_mem = buf48k[DECODE_BUFFER_SIZE - 1];
        let offset = DECODE_BUFFER_SIZE - SINC_ORDER - 1 - 3 * (PLC_UPDATE_SAMPLES - 1);
        let mut buf16k = [0i16; PLC_UPDATE_SAMPLES];
        for (i, v) in buf16k.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for (j, &h) in SINC_FILTER.iter().enumerate() {
                sum += buf48k[3 * i + j + offset] * h;
            }
            *v = sum.clamp(-32767.0, 32767.0).round_ties_even() as i32 as i16;
        }
        plc.reset_state();
        for i in 0..PLC_UPDATE_FRAMES {
            let _ = plc.update(&buf16k[160 * i..160 * (i + 1)]);
        }
    }

    /// Replace the regular PLC output with the deep-PLC synthesis and
    /// resample it to 48 kHz, the neural branch of `celt_decode_lost()`.
    fn conceal_neural(&mut self, plc: &mut DredPlc, n: usize, last_neural: bool) {
        let mut buf_copy = [[0.0f32; OVERLAP]; 2];
        for ch in 0..self.channels {
            buf_copy[ch].copy_from_slice(
                &self.decode_mem[ch][DECODE_BUFFER_SIZE - n..DECODE_BUFFER_SIZE - n + OVERLAP],
            );
        }

        // Enough 16 kHz samples to cover the frame, the resampling delay and
        // the overlap at the end.
        let samples_needed16k = (n + SINC_ORDER + OVERLAP) / 3;
        if !last_neural {
            self.plc_fill = 0;
        }
        while self.plc_fill < samples_needed16k {
            let pcm = plc.conceal_frame();
            self.plc_pcm[self.plc_fill..self.plc_fill + 160].copy_from_slice(&pcm);
            self.plc_fill += 160;
        }

        // Resample to 48 kHz.
        {
            let buf = &mut self.decode_mem[0];
            for i in 0..(n + OVERLAP) / 3 {
                let mut sum = 0.0f32;
                for j in 0..17 {
                    sum += (3 * self.plc_pcm[i + j] as i32) as f32 * SINC_FILTER[3 * j];
                }
                buf[DECODE_BUFFER_SIZE - n + 3 * i] = sum;
                let mut sum = 0.0f32;
                for j in 0..16 {
                    sum += (3 * self.plc_pcm[i + j + 1] as i32) as f32 * SINC_FILTER[3 * j + 2];
                }
                buf[DECODE_BUFFER_SIZE - n + 3 * i + 1] = sum;
                let mut sum = 0.0f32;
                for j in 0..16 {
                    sum += (3 * self.plc_pcm[i + j + 1] as i32) as f32 * SINC_FILTER[3 * j + 1];
                }
                buf[DECODE_BUFFER_SIZE - n + 3 * i + 2] = sum;
            }
        }
        let moved = self.plc_fill - n / 3;
        self.plc_pcm.copy_within(n / 3..n / 3 + moved, 0);
        self.plc_fill -= n / 3;

        {
            let buf = &mut self.decode_mem[0];
            for i in 0..n {
                let tmp = buf[DECODE_BUFFER_SIZE - n + i];
                buf[DECODE_BUFFER_SIZE - n + i] -= PLC_PREEMPHASIS * self.plc_preemphasis_mem;
                self.plc_preemphasis_mem = tmp;
            }
            // The overlap region updates a local memory: the reference does
            // not write it back to plc_preemphasis_mem.
            let mut overlap_mem = self.plc_preemphasis_mem;
            for i in 0..OVERLAP {
                let tmp = buf[DECODE_BUFFER_SIZE + i];
                buf[DECODE_BUFFER_SIZE + i] -= PLC_PREEMPHASIS * overlap_mem;
                overlap_mem = tmp;
            }
        }

        // For now, the reference does mono PLC only.
        if self.channels == 2 {
            let (first, rest) = self.decode_mem.split_at_mut(1);
            rest[0].copy_from_slice(&first[0]);
        }
        if !last_neural {
            // Cross-fade with the 48 kHz non-neural PLC for the first 2.5 ms
            // to avoid a discontinuity.
            for ch in 0..self.channels {
                for i in 0..OVERLAP {
                    let w = tables::WINDOW[i];
                    self.decode_mem[ch][DECODE_BUFFER_SIZE - n + i] = (1.0 - w) * buf_copy[ch][i]
                        + w * self.decode_mem[ch][DECODE_BUFFER_SIZE - n + i];
                }
            }
        }
    }

    /// Apply the pre-filter to the MDCT overlap and simulate TDAC.
    fn prefilter_and_fold(&mut self, n: usize) {
        let mut etmp = [0.0f32; OVERLAP];
        let xoff = DECODE_BUFFER_SIZE - n;
        for ch in 0..self.channels {
            // Apply the pre-filter to the MDCT overlap for the next frame
            // because the post-filter will be re-applied in the decoder after
            // the MDCT overlap.
            comb_filter_out(
                &mut etmp,
                &self.decode_mem[ch],
                xoff,
                self.postfilter_period,
                OVERLAP,
                -self.postfilter_gain,
                self.postfilter_tapset,
            );
            // Simulate TDAC on the concealed audio so that it blends with the
            // MDCT of the next frame.
            for i in 0..OVERLAP / 2 {
                self.decode_mem[ch][xoff + i] = tables::WINDOW[i] * etmp[OVERLAP - 1 - i]
                    + tables::WINDOW[OVERLAP - i - 1] * etmp[i];
            }
        }
    }
}

/// Constant-tap comb filter applied out of place, as used by the PLC for the
/// MDCT overlap.  This is `comb_filter()` with `overlap == 0`.
fn comb_filter_out(
    y: &mut [f32],
    x: &[f32],
    xoff: usize,
    t: usize,
    n: usize,
    g: f32,
    tapset: usize,
) {
    let t = t.max(COMBFILTER_MINPERIOD);
    let g10 = g * POSTFILTER_GAINS[tapset][0];
    let g11 = g * POSTFILTER_GAINS[tapset][1];
    let g12 = g * POSTFILTER_GAINS[tapset][2];
    if g == 0.0 {
        y[..n].copy_from_slice(&x[xoff..xoff + n]);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    let done = {
        if force_scalar() {
            0
        } else {
            // SAFETY: `t >= COMBFILTER_MINPERIOD` and the history before
            // `xoff` is valid, exactly as the scalar version below requires.
            unsafe { neon::comb_filter_out(y, x, xoff, t, n, g10, g11, g12) }
        }
    };
    #[cfg(target_arch = "riscv64")]
    let done = {
        if force_scalar() || !crate::arch::has_rvv() || t < 6 || xoff < t + 2 {
            0
        } else {
            // SAFETY: `t >= 6` keeps every vector read behind the current
            // block, `xoff >= t + 2` the history, and the slices cover
            // `x[xoff..xoff + n]` / `y[..n]`.
            unsafe {
                rvv::opus_rvv_comb_filter_out(y.as_mut_ptr(), x.as_ptr(), xoff, t, n, g10, g11, g12)
            }
        }
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    let done = 0;
    if done < n {
        comb_filter_out_scalar(&mut y[done..], x, xoff + done, t, n - done, g10, g11, g12);
    }
}

fn comb_filter_out_scalar(
    y: &mut [f32],
    x: &[f32],
    xoff: usize,
    t: usize,
    n: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    let mut x4 = x[xoff - t - 2];
    let mut x3 = x[xoff - t - 1];
    let mut x2 = x[xoff - t];
    let mut x1 = x[xoff - t + 1];
    for i in 0..n {
        let x0 = x[xoff + i - t + 2];
        y[i] = x[xoff + i] + g10 * x2 + g11 * (x1 + x3) + g12 * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}

/// Decode the TF resolution changes (`tf_decode`).
fn tf_decode(
    start: usize,
    end: usize,
    is_transient: bool,
    tf_res: &mut [i32; NB_EBANDS],
    lm: usize,
    rd: &mut RangeDecoder,
) {
    let budget = rd.len() as u32;
    let mut tell = rd.tell();
    let mut logp = if is_transient { 2 } else { 4 };
    let tf_select_rsv = lm > 0 && tell + logp + 1 <= budget;
    let budget = budget - tf_select_rsv as u32;
    let mut tf_changed = false;
    let mut curr = false;
    for i in start..end {
        if tell + logp <= budget {
            curr ^= rd.decode_logp(logp as usize);
            tell = rd.tell();
            tf_changed |= curr;
        }
        tf_res[i] = curr as i32;
        logp = if is_transient { 4 } else { 5 };
    }
    let mut tf_select = false;
    if tf_select_rsv
        && tables::TF_SELECT_TABLE[lm][4 * is_transient as usize + tf_changed as usize]
            != tables::TF_SELECT_TABLE[lm][4 * is_transient as usize + 2 + tf_changed as usize]
    {
        tf_select = rd.decode_logp(1);
    }
    for i in start..end {
        tf_res[i] = tables::TF_SELECT_TABLE[lm]
            [4 * is_transient as usize + 2 * tf_select as usize + tf_res[i] as usize]
            as i32;
    }
}

/// `buf.copy_within(src..src + len, 0)`, using the vector copy where it is
/// available.
///
/// The source is always after the destination, so a forward copy is a valid
/// `memmove`, and the vector kernel never reads a byte it has overwritten.
fn copy_within_forward(buf: &mut [f32], src: usize, len: usize) {
    #[cfg(target_arch = "riscv64")]
    if !force_scalar() && crate::arch::has_rvv() {
        // One pointer: the source is `src` elements ahead of the
        // destination, and a forward copy is safe for that direction.
        let dst = buf.as_mut_ptr();
        // SAFETY: `src + len <= buf.len()` is the caller's `copy_within`
        // contract, and `dst <= dst.add(src)`.
        unsafe { rvv::opus_rvv_copy_fwd(dst, dst.add(src), len) };
        return;
    }
    buf.copy_within(src..src + len, 0);
}

/// In-place comb filter (`comb_filter`), operating at `off` in `buf`.
#[allow(clippy::too_many_arguments)]
fn comb_filter(
    buf: &mut [f32],
    off: usize,
    t0: usize,
    t1: usize,
    n: usize,
    g0: f32,
    g1: f32,
    tapset0: usize,
    tapset1: usize,
) {
    if g0 == 0.0 && g1 == 0.0 {
        return;
    }
    let t0 = t0.max(COMBFILTER_MINPERIOD);
    let t1 = t1.max(COMBFILTER_MINPERIOD);

    let g00 = g0 * POSTFILTER_GAINS[tapset0][0];
    let g01 = g0 * POSTFILTER_GAINS[tapset0][1];
    let g02 = g0 * POSTFILTER_GAINS[tapset0][2];
    let g10 = g1 * POSTFILTER_GAINS[tapset1][0];
    let g11 = g1 * POSTFILTER_GAINS[tapset1][1];
    let g12 = g1 * POSTFILTER_GAINS[tapset1][2];

    // If the filter didn't change, we don't need the overlap.
    let overlap = if g0 == g1 && t0 == t1 && tapset0 == tapset1 {
        0
    } else {
        OVERLAP
    };

    if overlap > 0 {
        comb_filter_overlap(buf, off, t0, t1, overlap, g00, g01, g02, g10, g11, g12);
    }
    if g1 == 0.0 {
        return;
    }
    comb_filter_const(buf, off + overlap, t1, n - overlap, g10, g11, g12);
}

/// Overlap window between the old and the new post-filter parameters.
///
/// Every lane keeps the reference operation order, and `t0`/`t1` are large
/// enough that a four-lane block only reads samples written by earlier
/// blocks, so processing whole blocks in order is exactly equivalent to the
/// scalar loop.
#[allow(clippy::too_many_arguments)]
fn comb_filter_overlap(
    buf: &mut [f32],
    off: usize,
    t0: usize,
    t1: usize,
    overlap: usize,
    g00: f32,
    g01: f32,
    g02: f32,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if !force_scalar() && overlap % 4 == 0 && t0 >= 6 && t1 >= 6 {
            // SAFETY: the caller guarantees the history behind `off`, and
            // `WINDOW` has `OVERLAP` entries with `overlap <= OVERLAP`.
            unsafe {
                neon::comb_filter_overlap(buf, off, t0, t1, overlap, g00, g01, g02, g10, g11, g12)
            };
            return;
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if !force_scalar()
            && crate::arch::has_rvv()
            && t0 >= 6
            && t1 >= 6
            && off >= t0.max(t1) + 2
            && overlap <= tables::WINDOW.len()
        {
            // SAFETY: as for the NEON path; the vector kernel caps its block
            // length at `min(t0, t1) - 2` so no lane reads a value written by
            // its own block, and `overlap <= WINDOW.len()` bounds the window.
            unsafe {
                rvv::opus_rvv_comb_filter_overlap(
                    buf.as_mut_ptr().add(off),
                    t0,
                    t1,
                    overlap,
                    tables::WINDOW.as_ptr(),
                    g00,
                    g01,
                    g02,
                    g10,
                    g11,
                    g12,
                )
            };
            return;
        }
    }
    comb_filter_overlap_scalar(buf, off, t0, t1, overlap, g00, g01, g02, g10, g11, g12);
}

#[allow(clippy::too_many_arguments)]
fn comb_filter_overlap_scalar(
    buf: &mut [f32],
    off: usize,
    t0: usize,
    t1: usize,
    overlap: usize,
    g00: f32,
    g01: f32,
    g02: f32,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    let mut x1 = buf[off - t1 + 1];
    let mut x2 = buf[off - t1];
    let mut x3 = buf[off - t1 - 1];
    let mut x4 = buf[off - t1 - 2];

    let window = &tables::WINDOW;
    for i in 0..overlap {
        let x0 = buf[off + i - t1 + 2];
        let f = window[i] * window[i];
        buf[off + i] = buf[off + i]
            + ((1.0 - f) * g00) * buf[off + i - t0]
            + ((1.0 - f) * g01) * (buf[off + i - t0 + 1] + buf[off + i - t0 - 1])
            + ((1.0 - f) * g02) * (buf[off + i - t0 + 2] + buf[off + i - t0 - 2])
            + (f * g10) * x2
            + (f * g11) * (x1 + x3)
            + (f * g12) * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}

/// Constant-tap part of the comb filter (`comb_filter_const_c`).
fn comb_filter_const(
    buf: &mut [f32],
    off: usize,
    t: usize,
    n: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    #[cfg(target_arch = "aarch64")]
    let done = {
        if force_scalar() || t < 6 {
            0
        } else {
            // SAFETY: `t >= 6` keeps every vector read behind the current
            // block, and the caller guarantees the history before `off`.
            unsafe { neon::comb_filter_const(buf, off, t, n, g10, g11, g12) }
        }
    };
    #[cfg(target_arch = "riscv64")]
    let done = {
        if force_scalar() || !crate::arch::has_rvv() || t < 6 || off < t + 2 {
            0
        } else {
            // SAFETY: `t >= 6` keeps every vector read behind the current
            // block, `off >= t + 2` the history, and `off + n <= buf.len()`.
            unsafe {
                rvv::opus_rvv_comb_filter_const(buf.as_mut_ptr().add(off), t, n, g10, g11, g12)
            }
        }
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    let done = 0;
    if done < n {
        comb_filter_const_scalar(buf, off + done, t, n - done, g10, g11, g12);
    }
}

fn comb_filter_const_scalar(
    buf: &mut [f32],
    off: usize,
    t: usize,
    n: usize,
    g10: f32,
    g11: f32,
    g12: f32,
) {
    let mut x4 = buf[off - t - 2];
    let mut x3 = buf[off - t - 1];
    let mut x2 = buf[off - t];
    let mut x1 = buf[off - t + 1];
    for i in 0..n {
        let x0 = buf[off + i - t + 2];
        buf[off + i] = buf[off + i] + g10 * x2 + g11 * (x1 + x3) + g12 * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}

/// NEON versions of the comb filter loops.
///
/// Every lane performs exactly the same `f32` multiply/add sequence, in the
/// same order, as the scalar code, so the output is bit-identical.  Blocks
/// are processed in order: for `t >= 6` the highest index a four-lane block
/// reads is `i + 3 - t + 2 <= i - 1`, always behind the block's first write
/// at `i`, so a block never observes its own stores and earlier stores are
/// visible exactly as in the scalar loop.
#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    /// Vectorised prefix of [`super::comb_filter_out`]; returns the number of
    /// samples written.
    ///
    /// # Safety
    ///
    /// `t >= 6`, `xoff >= t + 2`, `xoff + n <= x.len()` and `n <= y.len()`.
    #[inline]
    pub(super) unsafe fn comb_filter_out(
        y: &mut [f32],
        x: &[f32],
        xoff: usize,
        t: usize,
        n: usize,
        g10: f32,
        g11: f32,
        g12: f32,
    ) -> usize {
        let xp = x.as_ptr().add(xoff);
        let yp = y.as_mut_ptr();
        let g10v = vdupq_n_f32(g10);
        let g11v = vdupq_n_f32(g11);
        let g12v = vdupq_n_f32(g12);
        let mut i = 0;
        while i + 4 <= n {
            let s = vld1q_f32(xp.add(i));
            let x2 = vld1q_f32(xp.sub(t).add(i));
            let x1 = vld1q_f32(xp.sub(t - 1).add(i));
            let x3 = vld1q_f32(xp.sub(t + 1).add(i));
            let x0 = vld1q_f32(xp.sub(t - 2).add(i));
            let x4 = vld1q_f32(xp.sub(t + 2).add(i));
            let mut acc = vaddq_f32(s, vmulq_f32(g10v, x2));
            acc = vaddq_f32(acc, vmulq_f32(g11v, vaddq_f32(x1, x3)));
            acc = vaddq_f32(acc, vmulq_f32(g12v, vaddq_f32(x0, x4)));
            vst1q_f32(yp.add(i), acc);
            i += 4;
        }
        i
    }

    /// Vectorised prefix of [`super::comb_filter_const`]; returns the number
    /// of samples processed.
    ///
    /// # Safety
    ///
    /// `t >= 6`, `off >= t + 2` and `off + n <= buf.len()`.
    #[inline]
    pub(super) unsafe fn comb_filter_const(
        buf: &mut [f32],
        off: usize,
        t: usize,
        n: usize,
        g10: f32,
        g11: f32,
        g12: f32,
    ) -> usize {
        let p = buf.as_mut_ptr().add(off);
        let g10v = vdupq_n_f32(g10);
        let g11v = vdupq_n_f32(g11);
        let g12v = vdupq_n_f32(g12);
        let mut i = 0;
        while i + 4 <= n {
            let b = vld1q_f32(p.add(i));
            let x2 = vld1q_f32(p.sub(t).add(i));
            let x1 = vld1q_f32(p.sub(t - 1).add(i));
            let x3 = vld1q_f32(p.sub(t + 1).add(i));
            let x0 = vld1q_f32(p.sub(t - 2).add(i));
            let x4 = vld1q_f32(p.sub(t + 2).add(i));
            let mut y = vaddq_f32(b, vmulq_f32(g10v, x2));
            y = vaddq_f32(y, vmulq_f32(g11v, vaddq_f32(x1, x3)));
            y = vaddq_f32(y, vmulq_f32(g12v, vaddq_f32(x0, x4)));
            vst1q_f32(p.add(i), y);
            i += 4;
        }
        i
    }

    /// Vectorised overlap window; the caller checks `overlap % 4 == 0`,
    /// `t0 >= 6`, `t1 >= 6` and `overlap <= super::OVERLAP`.
    ///
    /// # Safety
    ///
    /// `off + overlap <= buf.len()`, `off >= max(t0, t1) + 2`, and
    /// `overlap % 4 == 0`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn comb_filter_overlap(
        buf: &mut [f32],
        off: usize,
        t0: usize,
        t1: usize,
        overlap: usize,
        g00: f32,
        g01: f32,
        g02: f32,
        g10: f32,
        g11: f32,
        g12: f32,
    ) {
        let p = buf.as_mut_ptr().add(off);
        let w = super::tables::WINDOW.as_ptr();
        let one = vdupq_n_f32(1.0);
        let g00v = vdupq_n_f32(g00);
        let g01v = vdupq_n_f32(g01);
        let g02v = vdupq_n_f32(g02);
        let g10v = vdupq_n_f32(g10);
        let g11v = vdupq_n_f32(g11);
        let g12v = vdupq_n_f32(g12);
        let mut i = 0;
        while i + 4 <= overlap {
            let win = vld1q_f32(w.add(i));
            let f = vmulq_f32(win, win);
            let omf = vsubq_f32(one, f);

            let a0 = vld1q_f32(p.sub(t0).add(i));
            let a1 = vld1q_f32(p.sub(t0 - 1).add(i));
            let am1 = vld1q_f32(p.sub(t0 + 1).add(i));
            let a2 = vld1q_f32(p.sub(t0 - 2).add(i));
            let am2 = vld1q_f32(p.sub(t0 + 2).add(i));

            let x2 = vld1q_f32(p.sub(t1).add(i));
            let x1 = vld1q_f32(p.sub(t1 - 1).add(i));
            let x3 = vld1q_f32(p.sub(t1 + 1).add(i));
            let x0 = vld1q_f32(p.sub(t1 - 2).add(i));
            let x4 = vld1q_f32(p.sub(t1 + 2).add(i));

            let mut y = vld1q_f32(p.add(i));
            y = vaddq_f32(y, vmulq_f32(vmulq_f32(omf, g00v), a0));
            y = vaddq_f32(y, vmulq_f32(vmulq_f32(omf, g01v), vaddq_f32(a1, am1)));
            y = vaddq_f32(y, vmulq_f32(vmulq_f32(omf, g02v), vaddq_f32(a2, am2)));
            y = vaddq_f32(y, vmulq_f32(vmulq_f32(f, g10v), x2));
            y = vaddq_f32(y, vmulq_f32(vmulq_f32(f, g11v), vaddq_f32(x1, x3)));
            y = vaddq_f32(y, vmulq_f32(vmulq_f32(f, g12v), vaddq_f32(x0, x4)));
            vst1q_f32(p.add(i), y);
            i += 4;
        }
    }
}

/// RISC-V Vector (RVV 1.0) versions of the comb filter loops.
///
/// Every lane performs exactly the same `f32` multiply/add sequence, in the
/// same order, as the scalar code, so the output is bit-identical: no fused
/// multiply-add is used, the three taps are accumulated left to right and the
/// pair sums are formed before the multiply, exactly like the scalar
/// expressions.
///
/// The loops are strictly vector-length agnostic: every iteration asks
/// `vsetvli` for the remaining count (capped, see below) and advances by the
/// `vl` it returns, so nothing assumes `VLEN=256`.
///
/// A block starting at `i` writes `[i, i+vl)` and reads up to
/// `i + vl + 1 - t` for the longest tap (`t` is the smallest period involved),
/// so a block may only observe its own stores when `vl > t - 2`.  Each
/// iteration therefore caps the requested length at `t - 2`; since
/// `t >= COMBFILTER_MINPERIOD = 15` this is at least 13 lanes.  Blocks run in
/// order, so earlier stores are visible exactly as in the scalar loop.
///
/// The kernels are full functions in `global_asm!` rather than `asm!`
/// blocks: they clobber `vtype` and `vl`, which the `asm!` register grammar
/// of this toolchain cannot name as clobbers, but which the RISC-V vector
/// ABI already defines as caller-saved (like every vector register), so a
/// call boundary is exactly the right contract.  No stack is used and no
/// callee-saved register is touched.
///
/// The module is compiled for every `riscv64` target and reached only when
/// [`super::riscv_has_vector`] reports the V extension: `.option arch, +v`
/// scopes the vector ISA to this assembly, so a plain `rv64gc` build (whose
/// scalar path stays in place) assembles it too.
#[cfg(target_arch = "riscv64")]
mod rvv {
    use core::arch::global_asm;

    extern "C" {
        /// Vectorised forward copy, valid when `dst <= src`.
        pub(super) fn opus_rvv_copy_fwd(dst: *mut f32, src: *const f32, n: usize);
        /// Vectorised prefix of [`super::comb_filter_const`]; returns the
        /// number of samples processed.
        pub(super) fn opus_rvv_comb_filter_const(
            p: *mut f32,
            t: usize,
            n: usize,
            g10: f32,
            g11: f32,
            g12: f32,
        ) -> usize;
        /// Vectorised prefix of [`super::comb_filter_out`]; returns the
        /// number of samples written.
        pub(super) fn opus_rvv_comb_filter_out(
            y: *mut f32,
            x: *const f32,
            xoff: usize,
            t: usize,
            n: usize,
            g10: f32,
            g11: f32,
            g12: f32,
        ) -> usize;
        /// Vectorised [`super::comb_filter_overlap`].
        #[allow(clippy::too_many_arguments)]
        pub(super) fn opus_rvv_comb_filter_overlap(
            p: *mut f32,
            t0: usize,
            t1: usize,
            overlap: usize,
            w: *const f32,
            g00: f32,
            g01: f32,
            g02: f32,
            g10: f32,
            g11: f32,
            g12: f32,
        );
    }

    global_asm!(
        ".option push",
        ".option arch, +v",
        // ---------------------------------------------------------------
        // void opus_rvv_copy_fwd(f32 *dst, const f32 *src, usize n)
        // Forward copy, valid as a memmove when dst <= src.
        // a0 = dst, a1 = src, a2 = n, t0 = vl, t1 = bytes.
        // ---------------------------------------------------------------
        ".text",
        ".globl opus_rvv_copy_fwd",
        ".p2align 2",
        ".type opus_rvv_copy_fwd, @function",
        "opus_rvv_copy_fwd:",
        "    beqz    a2, .Lrvv_cpy_done",
        ".Lrvv_cpy_loop:",
        "    vsetvli t0, a2, e32, m8",
        "    vle32.v v8, (a1)",
        "    vse32.v v8, (a0)",
        "    slli    t1, t0, 2",
        "    add     a0, a0, t1",
        "    add     a1, a1, t1",
        "    sub     a2, a2, t0",
        "    bnez    a2, .Lrvv_cpy_loop",
        ".Lrvv_cpy_done:",
        "    ret",
        ".size opus_rvv_copy_fwd, .-opus_rvv_copy_fwd",
        // Vector memory operands take no immediate offset in this assembler
        // (only "(reg)"), so addresses are formed with addi into a scratch
        // register.
        // ---------------------------------------------------------------
        // usize opus_rvv_comb_filter_const(f32 *p, usize t, usize n,
        //                                 f32 g10, f32 g11, f32 g12)
        // a0 = p, a1 = t, a2 = n, fa0..fa2 = taps.
        // a3 = i (returned), a4 = pi, a5 = si, a6 = lim, a7 = rem,
        // t0 = avl, t1 = bytes, t2 = vl, t3 = address scratch.
        // ---------------------------------------------------------------
        ".text",
        ".globl opus_rvv_comb_filter_const",
        ".p2align 2",
        ".type opus_rvv_comb_filter_const, @function",
        "opus_rvv_comb_filter_const:",
        "    li      a3, 0",  // i
        "    mv      a4, a0", // pi = p + i
        "    slli    a5, a1, 2",
        "    sub     a5, a0, a5",        // si = p + i - t
        "    addi    a6, a1, -2",        // lim = t - 2
        "    mv      a7, a2",            // rem = n
        "    vsetvli t0, zero, e32, m2", // vl = VLMAX for the broadcasts
        "    vfmv.v.f v20, fa0",         // g10
        "    vfmv.v.f v22, fa1",         // g11
        "    vfmv.v.f v24, fa2",         // g12
        ".Lrvv_cfc_loop:",
        "    beqz    a7, .Lrvv_cfc_done",
        "    mv      t0, a7", // avl = min(rem, lim)
        "    bltu    a7, a6, .Lrvv_cfc_avl",
        "    mv      t0, a6",
        ".Lrvv_cfc_avl:",
        "    vsetvli t2, t0, e32, m2",
        "    vle32.v v8, (a4)",  // b
        "    vle32.v v10, (a5)", // x2
        "    vfmul.vv v10, v10, v20",
        "    vfadd.vv v8, v8, v10", // b + g10*x2
        "    addi    t3, a5, -4",
        "    vle32.v v12, (t3)", // x1
        "    addi    t3, a5, 4",
        "    vle32.v v14, (t3)", // x3
        "    vfadd.vv v12, v12, v14",
        "    vfmul.vv v12, v12, v22",
        "    vfadd.vv v8, v8, v12",
        "    addi    t3, a5, -8",
        "    vle32.v v12, (t3)", // x0
        "    addi    t3, a5, 8",
        "    vle32.v v14, (t3)", // x4
        "    vfadd.vv v12, v12, v14",
        "    vfmul.vv v12, v12, v24",
        "    vfadd.vv v8, v8, v12",
        "    vse32.v v8, (a4)",
        "    slli    t1, t2, 2",
        "    add     a4, a4, t1",
        "    add     a5, a5, t1",
        "    add     a3, a3, t2",
        "    sub     a7, a7, t2",
        "    j       .Lrvv_cfc_loop",
        ".Lrvv_cfc_done:",
        "    mv      a0, a3",
        "    ret",
        ".size opus_rvv_comb_filter_const, .-opus_rvv_comb_filter_const",
        // ---------------------------------------------------------------
        // usize opus_rvv_comb_filter_out(f32 *y, const f32 *x, usize xoff,
        //                                usize t, usize n,
        //                                f32 g10, f32 g11, f32 g12)
        // a0 = y, a1 = x, a2 = xoff, a3 = t, a4 = n, fa0..fa2 = taps.
        // a5 = xi, a6 = si, a7 = yi, t4 = lim, t5 = rem,
        // t0 = avl, t1 = bytes, t2 = vl, t3 = address scratch.
        // ---------------------------------------------------------------
        ".text",
        ".globl opus_rvv_comb_filter_out",
        ".p2align 2",
        ".type opus_rvv_comb_filter_out, @function",
        "opus_rvv_comb_filter_out:",
        "    slli    a5, a2, 2",
        "    add     a5, a1, a5", // xi = x + xoff + i
        "    slli    a6, a3, 2",
        "    sub     a6, a5, a6",        // si = xi - t
        "    mv      a7, a0",            // yi = y + i
        "    addi    t4, a3, -2",        // lim = t - 2
        "    mv      t5, a4",            // rem = n
        "    vsetvli t0, zero, e32, m2", // vl = VLMAX for the broadcasts
        "    vfmv.v.f v20, fa0",
        "    vfmv.v.f v22, fa1",
        "    vfmv.v.f v24, fa2",
        ".Lrvv_cfo_loop:",
        "    beqz    t5, .Lrvv_cfo_done",
        "    mv      t0, t5", // avl = min(rem, lim)
        "    bltu    t5, t4, .Lrvv_cfo_avl",
        "    mv      t0, t4",
        ".Lrvv_cfo_avl:",
        "    vsetvli t2, t0, e32, m2",
        "    vle32.v v8, (a5)",  // b
        "    vle32.v v10, (a6)", // x2
        "    vfmul.vv v10, v10, v20",
        "    vfadd.vv v8, v8, v10",
        "    addi    t3, a6, -4",
        "    vle32.v v12, (t3)", // x1
        "    addi    t3, a6, 4",
        "    vle32.v v14, (t3)", // x3
        "    vfadd.vv v12, v12, v14",
        "    vfmul.vv v12, v12, v22",
        "    vfadd.vv v8, v8, v12",
        "    addi    t3, a6, -8",
        "    vle32.v v12, (t3)", // x0
        "    addi    t3, a6, 8",
        "    vle32.v v14, (t3)", // x4
        "    vfadd.vv v12, v12, v14",
        "    vfmul.vv v12, v12, v24",
        "    vfadd.vv v8, v8, v12",
        "    vse32.v v8, (a7)",
        "    slli    t1, t2, 2",
        "    add     a5, a5, t1",
        "    add     a6, a6, t1",
        "    add     a7, a7, t1",
        "    sub     t5, t5, t2",
        "    j       .Lrvv_cfo_loop",
        ".Lrvv_cfo_done:",
        "    mv      a0, a4",
        "    ret",
        ".size opus_rvv_comb_filter_out, .-opus_rvv_comb_filter_out",
        // ---------------------------------------------------------------
        // void opus_rvv_comb_filter_overlap(f32 *p, usize t0, usize t1,
        //                                   usize overlap, const f32 *w,
        //                                   f32 g00, f32 g01, f32 g02,
        //                                   f32 g10, f32 g11, f32 g12)
        // a0 = p, a1 = t0, a2 = t1, a3 = overlap, a4 = w,
        // fa0..fa5 = taps.
        // a5 = lim, a7 = rem, t0 = avl, t1 = vl, t2 = bytes,
        // t3 = address scratch.
        // ---------------------------------------------------------------
        ".text",
        ".globl opus_rvv_comb_filter_overlap",
        ".p2align 2",
        ".type opus_rvv_comb_filter_overlap, @function",
        "opus_rvv_comb_filter_overlap:",
        "    addi    a5, a1, -2", // lim = min(t0, t1) - 2
        "    addi    t0, a2, -2",
        "    bltu    a5, t0, .Lrvv_cfo2_lim",
        "    mv      a5, t0",
        ".Lrvv_cfo2_lim:",
        "    slli    a1, a1, 2",
        "    sub     a1, a0, a1", // s0 = p + i - t0
        "    slli    a2, a2, 2",
        "    sub     a2, a0, a2",        // s1 = p + i - t1
        "    mv      a7, a3",            // rem = overlap
        "    vsetvli t0, zero, e32, m2", // vl = VLMAX for the broadcasts
        "    vfmv.v.f v2, fa0",          // g00
        "    vfmv.v.f v4, fa1",          // g01
        "    vfmv.v.f v6, fa2",          // g02
        "    vfmv.v.f v8, fa3",          // g10
        "    vfmv.v.f v10, fa4",         // g11
        "    vfmv.v.f v12, fa5",         // g12
        "    li      t0, 0x3f800000",
        "    fmv.w.x ft0, t0",
        "    vfmv.v.f v14, ft0", // 1.0
        ".Lrvv_cfo2_loop:",
        "    beqz    a7, .Lrvv_cfo2_done",
        "    mv      t0, a7", // avl = min(rem, lim)
        "    bltu    a7, a5, .Lrvv_cfo2_avl",
        "    mv      t0, a5",
        ".Lrvv_cfo2_avl:",
        "    vsetvli t1, t0, e32, m2",
        "    vle32.v v16, (a0)",      // b
        "    vle32.v v18, (a4)",      // window
        "    vfmul.vv v18, v18, v18", // f = w*w
        "    vfsub.vv v20, v14, v18", // omf = 1 - f
        "    vle32.v v22, (a1)",      // a0
        "    vfmul.vv v24, v20, v2",
        "    vfmul.vv v24, v24, v22",
        "    vfadd.vv v16, v16, v24",
        "    addi    t3, a1, -4",
        "    vle32.v v22, (t3)", // a1
        "    addi    t3, a1, 4",
        "    vle32.v v24, (t3)", // am1
        "    vfadd.vv v22, v22, v24",
        "    vfmul.vv v24, v20, v4",
        "    vfmul.vv v24, v24, v22",
        "    vfadd.vv v16, v16, v24",
        "    addi    t3, a1, -8",
        "    vle32.v v22, (t3)", // a2
        "    addi    t3, a1, 8",
        "    vle32.v v24, (t3)", // am2
        "    vfadd.vv v22, v22, v24",
        "    vfmul.vv v24, v20, v6",
        "    vfmul.vv v24, v24, v22",
        "    vfadd.vv v16, v16, v24",
        "    vle32.v v22, (a2)", // x2
        "    vfmul.vv v24, v18, v8",
        "    vfmul.vv v24, v24, v22",
        "    vfadd.vv v16, v16, v24",
        "    addi    t3, a2, -4",
        "    vle32.v v22, (t3)", // x1
        "    addi    t3, a2, 4",
        "    vle32.v v24, (t3)", // x3
        "    vfadd.vv v22, v22, v24",
        "    vfmul.vv v24, v18, v10",
        "    vfmul.vv v24, v24, v22",
        "    vfadd.vv v16, v16, v24",
        "    addi    t3, a2, -8",
        "    vle32.v v22, (t3)", // x0
        "    addi    t3, a2, 8",
        "    vle32.v v24, (t3)", // x4
        "    vfadd.vv v22, v22, v24",
        "    vfmul.vv v24, v18, v12",
        "    vfmul.vv v24, v24, v22",
        "    vfadd.vv v16, v16, v24",
        "    vse32.v v16, (a0)",
        "    slli    t2, t1, 2",
        "    add     a0, a0, t2",
        "    add     a1, a1, t2",
        "    add     a2, a2, t2",
        "    add     a4, a4, t2",
        "    sub     a7, a7, t1",
        "    j       .Lrvv_cfo2_loop",
        ".Lrvv_cfo2_done:",
        "    ret",
        ".size opus_rvv_comb_filter_overlap, .-opus_rvv_comb_filter_overlap",
        ".option pop",
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic noise in `[-1, 1)` for the kernel tests.
    fn noise(state: &mut u32) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        (*state >> 8) as f32 / 8388608.0 - 1.0
    }

    /// Bitwise comparison: `-0.0` and `0.0` are different results here.
    fn assert_bit_eq(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{what}: sample {i}: {x} ({:#x}) vs {y} ({:#x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    /// Every vectorised comb filter kernel must be bit-identical to the
    /// scalar reference for every period, length and overlap.
    ///
    /// The lengths deliberately include values that are not multiples of any
    /// plausible lane count (4, 8, 16, 32, 64 elements for `e32` at VLEN=64
    /// through 1024 with LMUL=2), plus every tail residue around them: this
    /// is the vector-length agnosticism check at the kernel level.
    #[test]
    fn comb_filter_kernels_match_scalar() {
        let len = 4096;
        let off = 2048;
        let mut state = 0x1234_5678u32;
        let buf: Vec<f32> = (0..len).map(|_| noise(&mut state)).collect();
        let periods = [
            5usize, 6, 7, 15, 16, 17, 18, 31, 32, 33, 64, 120, 240, 480, 960, 1023,
        ];
        // Every tail length below the largest plausible lane count for
        // `e32,m2` (64 lanes at VLEN=1024), so every residue class of every
        // VLMAX is covered, plus large sizes.
        let lengths = (0usize..=68).chain([120, 121, 480, 960, 1024]);
        let gains = [(0.1f32, 0.2, 0.3), (0.0, 0.0, 0.0), (-0.5, 0.25, -0.125)];

        for &t in &periods {
            for n in lengths.clone() {
                for &(g10, g11, g12) in &gains {
                    // Constant taps, in place.
                    let mut a = buf.clone();
                    let mut b = buf.clone();
                    comb_filter_const_scalar(&mut a, off, t, n, g10, g11, g12);
                    comb_filter_const(&mut b, off, t, n, g10, g11, g12);
                    assert_bit_eq(&a, &b, &format!("const t={t} n={n}"));

                    // Out of place, reading history before `off`.  The
                    // dispatcher clamps the period, like production does.
                    if t >= COMBFILTER_MINPERIOD {
                        let (g, tapset) = (0.5f32, 1usize);
                        let mut ya = vec![0f32; len];
                        let mut yb = vec![0f32; len];
                        comb_filter_out_scalar(
                            &mut ya,
                            &buf,
                            off,
                            t,
                            n,
                            g * POSTFILTER_GAINS[tapset][0],
                            g * POSTFILTER_GAINS[tapset][1],
                            g * POSTFILTER_GAINS[tapset][2],
                        );
                        comb_filter_out(&mut yb, &buf, off, t, n, g, tapset);
                        assert_bit_eq(&ya, &yb, &format!("out t={t} n={n}"));
                    }
                }
            }
            // Overlap window, in place, for every overlap length.
            for &overlap in &[0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 120] {
                for &t1 in &[6usize, 15, 16, 17, 120, 240] {
                    let mut a = buf.clone();
                    let mut b = buf.clone();
                    comb_filter_overlap_scalar(
                        &mut a, off, t, t1, overlap, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6,
                    );
                    comb_filter_overlap(&mut b, off, t, t1, overlap, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6);
                    assert_bit_eq(&a, &b, &format!("overlap t0={t} t1={t1} n={overlap}"));
                }
            }
        }
    }

    /// The full decode output (packet decode plus two concealed frames, so
    /// the de-emphasis and all three comb filter kernels run) must be
    /// bit-identical with the vector kernels and with the scalar reference.
    #[test]
    fn decode_output_matches_scalar() {
        // First hybrid packet of testvector05: 20 ms, super-wideband, mono.
        const PACKET: [u8; 29] = [
            0x68, 0x0c, 0x53, 0x1a, 0x44, 0x1c, 0xbb, 0x26, 0x98, 0xea, 0x08, 0xa1, 0xf7, 0x6a,
            0x72, 0x68, 0x60, 0x66, 0xfd, 0x55, 0x1e, 0xd9, 0x43, 0x42, 0x2b, 0x9e, 0x64, 0x2a,
            0x40,
        ];
        let pkt = Packet::parse(&PACKET).unwrap();
        let samples = pkt.frame_duration().samples_48k();

        let run = |scalar: bool| -> Vec<f32> {
            FORCE_SCALAR.with(|f| f.set(scalar));
            let mut celt = Celt::new(true);
            celt.setup(&pkt);
            let mut pcm = Vec::new();
            for frame in pkt.frames() {
                let mut rd = RangeDecoder::new(frame);
                let mut out = vec![0f32; samples * 2];
                celt.decode(
                    &mut rd,
                    &mut out,
                    pkt.frame_duration(),
                    0..pkt.bandwidth().celt_band(),
                );
                pcm.extend_from_slice(&out);
            }
            // Give the post-filter something to do, then conceal two frames
            // so the PLC comb filter (out, overlap and constant taps) runs.
            celt.postfilter_gain = 0.5;
            celt.postfilter_gain_old = 0.5;
            celt.postfilter_period = 120;
            celt.postfilter_period_old = 120;
            celt.postfilter_tapset = 1;
            celt.postfilter_tapset_old = 1;
            for _ in 0..2 {
                let mut out = vec![0f32; samples * 2];
                celt.conceal(&mut out, FrameDuration::Standard).unwrap();
                pcm.extend_from_slice(&out);
            }
            FORCE_SCALAR.with(|f| f.set(false));
            pcm
        };

        let fast = run(false);
        let scalar = run(true);
        assert_bit_eq(&scalar, &fast, "decode");
    }

    /// Vector forward copy for the benchmark, or `copy_within` elsewhere.
    #[cfg(target_arch = "riscv64")]
    unsafe fn rvv_copy(buf: &mut [f32], src: usize, len: usize) {
        let dst = buf.as_mut_ptr();
        rvv::opus_rvv_copy_fwd(dst, dst.add(src), len);
    }

    /// Vector forward copy for the benchmark, or `copy_within` elsewhere.
    #[cfg(not(target_arch = "riscv64"))]
    unsafe fn rvv_copy(buf: &mut [f32], src: usize, len: usize) {
        buf.copy_within(src..src + len, 0);
    }

    /// Micro-benchmark of the comb filter kernels: run with
    /// `cargo test --release --lib bench_comb_filter -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark; run with --release --ignored --nocapture"]
    fn bench_comb_filter() {
        use std::hint::black_box;
        use std::time::Instant;

        let len = 4096;
        let off = 2048;
        let mut state = 0xdead_beefu32;
        let buf: Vec<f32> = (0..len).map(|_| noise(&mut state)).collect();

        // Best of several rounds of `iters` calls, so frequency changes on
        // the development board do not decide the result.
        fn time<F: FnMut()>(mut f: F, iters: usize) -> f64 {
            for _ in 0..iters / 10 {
                f();
            }
            let mut best = f64::INFINITY;
            for _ in 0..5 {
                let start = Instant::now();
                for _ in 0..iters {
                    f();
                }
                best = best.min(start.elapsed().as_secs_f64() / iters as f64);
            }
            best
        }

        for &t in &[15usize, 120, 480] {
            for &n in &[120usize, 960] {
                let iters = if n >= 480 { 4000 } else { 20000 };
                let mut a = buf.clone();
                let scalar = time(
                    || comb_filter_const_scalar(&mut a, off, t, n, 0.1, 0.2, 0.3),
                    iters,
                );
                black_box(&a);
                let mut b = buf.clone();
                let fast = time(
                    || comb_filter_const(&mut b, off, t, n, 0.1, 0.2, 0.3),
                    iters,
                );
                black_box(&b);
                println!(
                    "comb_filter_const t={t:4} n={n:3}: scalar {:8.2} ns/call ({:5.2} ns/sample), fast {:8.2} ns/call ({:5.2} ns/sample), speedup {:5.2}x",
                    scalar * 1e9,
                    scalar * 1e9 / n as f64,
                    fast * 1e9,
                    fast * 1e9 / n as f64,
                    scalar / fast,
                );
            }
        }

        for &(t0, t1, overlap) in &[
            (120usize, 120usize, 120usize),
            (15, 16, 120),
            (60, 240, 120),
        ] {
            let iters = 20000;
            let mut a = buf.clone();
            let scalar = time(
                || {
                    comb_filter_overlap_scalar(
                        &mut a, off, t0, t1, overlap, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6,
                    )
                },
                iters,
            );
            black_box(&a);
            let mut b = buf.clone();
            let fast = time(
                || comb_filter_overlap(&mut b, off, t0, t1, overlap, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
                iters,
            );
            black_box(&b);
            println!(
                "comb_filter_overlap t0={t0:4} t1={t1:4} n={overlap:3}: scalar {:8.2} ns/call, fast {:8.2} ns/call, speedup {:5.2}x",
                scalar * 1e9,
                fast * 1e9,
                scalar / fast,
            );
        }

        for &t in &[15usize, 120] {
            let n = 120;
            let iters = 20000;
            let mut ya = vec![0f32; len];
            let scalar = time(
                || comb_filter_out_scalar(&mut ya, &buf, off, t, n, 0.1, 0.2, 0.3),
                iters,
            );
            black_box(&ya);
            let mut yb = vec![0f32; len];
            let fast = time(|| comb_filter_out(&mut yb, &buf, off, t, n, 0.5, 1), iters);
            black_box(&yb);
            println!(
                "comb_filter_out     t={t:4} n={n:3}: scalar {:8.2} ns/call, fast {:8.2} ns/call, speedup {:5.2}x",
                scalar * 1e9,
                fast * 1e9,
                scalar / fast,
            );
        }

        // decode_mem shift: copy_within of the synthesis history.
        {
            let len = DECODE_BUFFER_SIZE + OVERLAP;
            let src = 960;
            let iters = 20000;
            let mut a = buf[..len].to_vec();
            let scalar = time(|| a.copy_within(src..len, 0), iters);
            black_box(&a);
            let mut b = buf[..len].to_vec();
            let fast = time(|| unsafe { rvv_copy(&mut b, src, len - src) }, iters);
            black_box(&b);
            println!(
                "decode_mem shift ({} f32): memmove {:8.2} ns/call, rvv {:8.2} ns/call, speedup {:5.2}x",
                len - src,
                scalar * 1e9,
                fast * 1e9,
                scalar / fast,
            );
        }

        // De-emphasis, both channels, 48 kHz output: ns per sample pair.
        {
            let n = 960;
            let iters = 4000;
            let mut celt = Celt::new(true);
            for (i, v) in celt.decode_mem[0].iter_mut().enumerate() {
                *v = noise(&mut state) + i as f32 * 1e-6;
            }
            for (i, v) in celt.decode_mem[1].iter_mut().enumerate() {
                *v = noise(&mut state) - i as f32 * 1e-6;
            }
            let mut out = vec![0f32; 2 * n];
            let fast = time(|| celt.deemphasis(n, 2, &mut out), iters);
            println!(
                "deemphasis          n={n:3}: {:8.2} ns/call ({:5.2} ns/sample pair)",
                fast * 1e9,
                fast * 1e9 / n as f64
            );
        }
    }

    /// The comb filter's feedback must stay bounded: a single impulse must
    /// not blow up into non-finite samples.
    #[test]
    fn comb_filter_is_stable() {
        let mut buf = vec![0f32; DECODE_BUFFER_SIZE + OVERLAP];
        buf[100] = 1.0;
        comb_filter(&mut buf, 500, 120, 120, 120, 0.5, 0.5, 0, 0);
        assert!(buf.iter().all(|v| v.is_finite()));
    }

    /// Without the `qext` feature the extension payload is ignored and the
    /// base frame decodes exactly as without it.
    #[cfg(not(feature = "qext"))]
    #[test]
    fn qext_payload_is_ignored_without_the_feature() {
        const PACKET: [u8; 29] = [
            0x68, 0x0c, 0x53, 0x1a, 0x44, 0x1c, 0xbb, 0x26, 0x98, 0xea, 0x08, 0xa1, 0xf7, 0x6a,
            0x72, 0x68, 0x60, 0x66, 0xfd, 0x55, 0x1e, 0xd9, 0x43, 0x42, 0x2b, 0x9e, 0x64, 0x2a,
            0x40,
        ];
        let pkt = Packet::parse(&PACKET).unwrap();
        let mut a = Celt::new(true);
        let mut b = Celt::new(true);
        a.setup(&pkt);
        b.setup(&pkt);
        let samples = pkt.frame_duration().samples_48k();
        for frame in pkt.frames() {
            let mut out_a = vec![0f32; samples * 2];
            let mut out_b = vec![0f32; samples * 2];
            let mut rd_a = RangeDecoder::new(frame);
            let mut rd_b = RangeDecoder::new(frame);
            a.decode_frame(&mut rd_a, &mut out_a).unwrap();
            b.decode_frame_with_qext(&mut rd_b, Some(&[0xF8, 0x00, 0x11]), &mut out_b)
                .unwrap();
            assert_eq!(out_a, out_b);
            assert_eq!(rd_a.range(), rd_b.range());
        }
    }

    /// Compare the QEXT decode against a QEXT-enabled libopus build.
    ///
    /// The reference data is produced outside the repository with a QEXT
    /// build of libopus:
    ///
    /// ```sh
    /// opus_demo -e restricted-celt 48000 2 510000 -qext -max_payload 1275 \
    ///     input.pcm qext.opus
    /// # qext.packets: repeated [u32 LE len][payload] converted from
    /// # opus_demo's big-endian length/range prefix format
    /// ./opus_ref_pcm 2 ref.pcm < qext.packets
    /// ./opus_ref_decode 2 < qext.packets > ref.txt
    /// ```
    ///
    /// Run with `CELT_QEXT_PACKETS`, `CELT_QEXT_PCM` and optionally
    /// `CELT_QEXT_RNG` (the `opus_ref_decode` output), e.g.
    ///
    /// `CELT_QEXT_PACKETS=qext.packets CELT_QEXT_PCM=ref.pcm
    /// CELT_QEXT_RNG=ref.txt cargo test --features qext --lib
    /// celt::decoder::tests::qext_reference_pcm -- --ignored --nocapture`.
    #[cfg(feature = "qext")]
    #[test]
    #[ignore = "needs reference data produced by QEXT-enabled libopus"]
    fn qext_reference_pcm() {
        let (packets_path, pcm_path) = match (
            std::env::var("CELT_QEXT_PACKETS"),
            std::env::var("CELT_QEXT_PCM"),
        ) {
            (Ok(a), Ok(b)) => (a, b),
            _ => return,
        };
        let packets = std::fs::read(packets_path).unwrap();
        let reference = std::fs::read(pcm_path).unwrap();
        let rngs = std::env::var("CELT_QEXT_RNG")
            .ok()
            .map(|p| std::fs::read_to_string(p).unwrap());
        let channels: usize = std::env::var("CELT_QEXT_CHANNELS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);

        let mut celt = Celt::new(channels > 1);
        let mut pp = 0usize;
        let mut rp = 0usize;
        let mut packet_no = 0usize;
        let mut qext_packets = 0usize;
        let mut total_sq = 0f64;
        let mut total_n = 0usize;
        let mut worst = 0i32;
        let mut worst_packet = 0usize;

        while pp + 4 <= packets.len() {
            let len = u32::from_le_bytes(packets[pp..pp + 4].try_into().unwrap()) as usize;
            pp += 4;
            let data = &packets[pp..pp + len];
            pp += len;

            let ref_samples =
                u32::from_le_bytes(reference[rp..rp + 4].try_into().unwrap()) as usize;
            rp += 4;
            let ref_len = ref_samples * channels;
            let ref_pcm: Vec<i32> = (0..ref_len)
                .map(|i| {
                    let off = rp + 2 * i;
                    i16::from_le_bytes([reference[off], reference[off + 1]]) as i32
                })
                .collect();
            rp += ref_len * 2;

            let packet = Packet::parse(data).unwrap();
            if packet.mode() != PacketMode::CELT {
                celt.reset();
                packet_no += 1;
                continue;
            }
            celt.setup(&packet);
            let mut decoded: Vec<f32> = Vec::new();
            let mut last_range = 0u32;
            for (frame_no, frame) in packet.frames().iter().enumerate() {
                // Find the QEXT extension (ID 124) belonging to this frame.
                let mut qext = None;
                let mut iter = packet.extensions();
                while let Ok(Some(ext)) = iter.next_ext() {
                    if ext.frame == frame_no && ext.id == 124 {
                        qext = Some(ext.data);
                        break;
                    }
                }
                if qext.is_some() {
                    qext_packets += 1;
                }
                let mut rd = RangeDecoder::new(frame);
                let samples = packet.frame_duration().samples_48k();
                let mut out = vec![0f32; samples * channels];
                let decoded_samples = celt
                    .decode_frame_with_qext(&mut rd, qext, &mut out)
                    .unwrap();
                decoded.extend_from_slice(&out[..decoded_samples * channels]);
                // The reference final range includes the QEXT stream
                // (`st->rng = dec->rng ^ ext_dec.rng`).
                last_range = celt.rng;
            }
            if let Some(ref rngs) = rngs {
                let line = rngs.lines().nth(packet_no).unwrap();
                let mut toks = line.split_whitespace();
                while let Some(tok) = toks.next() {
                    if tok == "range" {
                        let expect = u32::from_str_radix(toks.next().unwrap(), 16).unwrap();
                        assert_eq!(last_range, expect, "packet {packet_no}: range");
                    }
                }
            }
            assert_eq!(decoded.len(), ref_len, "packet {packet_no} length");

            let mut max_err = 0i32;
            for (i, &r) in ref_pcm.iter().enumerate() {
                let q = (decoded[i].clamp(-1.0, 1.0) * 32768.0).round() as i32;
                let err = (q - r).abs();
                max_err = max_err.max(err);
                total_sq += (err as i64 * err as i64) as f64;
                total_n += 1;
            }
            if max_err > worst {
                worst = max_err;
                worst_packet = packet_no;
            }
            packet_no += 1;
        }

        let rms = (total_sq / total_n.max(1) as f64).sqrt();
        println!(
            "qext packets {packet_no} (with qext {qext_packets}) samples {total_n} max_abs_error {worst} (packet {worst_packet}) rms {rms:.4}"
        );
        assert!(qext_packets > 0, "no QEXT extension found");
        assert!(worst <= 4, "max error {worst}");
    }

    /// Compare the CELT layer against libopus PCM for a CELT-only stream.
    ///
    /// The reference data is produced outside the repository:
    ///
    /// ```sh
    /// cargo run --example dump_mka -- assets/testvector01.mka > packets.bin
    /// ./opus_ref_pcm 2 ref.pcm < packets.bin
    /// ./opus_ref_decode 2 < packets.bin > ref.txt   # optional final ranges
    /// ```
    ///
    /// Run with
    /// `CELT_TEST_PACKETS=packets.bin CELT_TEST_PCM=ref.pcm cargo test --lib
    /// celt::decoder::tests::reference_pcm -- --ignored --nocapture`.
    /// `CELT_TEST_RNG` additionally checks the final range coder state of
    /// every packet.
    #[test]
    #[ignore = "needs reference data produced by libopus"]
    fn reference_pcm() {
        let (packets_path, pcm_path) = match (
            std::env::var("CELT_TEST_PACKETS"),
            std::env::var("CELT_TEST_PCM"),
        ) {
            (Ok(a), Ok(b)) => (a, b),
            _ => return,
        };
        let packets = std::fs::read(packets_path).unwrap();
        let reference = std::fs::read(pcm_path).unwrap();
        let rngs = std::env::var("CELT_TEST_RNG")
            .ok()
            .map(|p| std::fs::read_to_string(p).unwrap());

        let mut celt = Celt::new(true);
        let mut pp = 0usize;
        let mut rp = 0usize;
        let mut packet_no = 0usize;
        let mut total_sq = 0f64;
        let mut total_n = 0usize;
        let mut worst = 0i32;
        let mut worst_packet = 0usize;

        while pp + 4 <= packets.len() {
            let len = u32::from_le_bytes(packets[pp..pp + 4].try_into().unwrap()) as usize;
            pp += 4;
            let data = &packets[pp..pp + len];
            pp += len;

            let ref_samples =
                u32::from_le_bytes(reference[rp..rp + 4].try_into().unwrap()) as usize;
            rp += 4;
            let ref_len = ref_samples * 2;
            let ref_pcm: Vec<i32> = (0..ref_len)
                .map(|i| {
                    let off = rp + 2 * i;
                    i16::from_le_bytes([reference[off], reference[off + 1]]) as i32
                })
                .collect();
            rp += ref_len * 2;

            let packet = crate::packet::Packet::parse(data).unwrap();
            if packet.mode() != crate::packet::Mode::CELT {
                // The reference decoder resets the CELT state when the mode
                // changes, so mirror that here.
                celt.reset();
                packet_no += 1;
                continue;
            }
            celt.setup(&packet);
            let mut decoded: Vec<f32> = Vec::new();
            let mut last_range = 0u32;
            for frame in packet.frames() {
                let mut rd = RangeDecoder::new(frame);
                let samples = packet.frame_duration().samples_48k();
                let mut out = vec![0f32; samples * 2];
                celt.decode(
                    &mut rd,
                    &mut out,
                    packet.frame_duration(),
                    0..packet.bandwidth().celt_band(),
                );
                decoded.extend_from_slice(&out);
                last_range = rd.range;
            }
            if let Some(ref rngs) = rngs {
                let line = rngs.lines().nth(packet_no).unwrap();
                let expect: u32 = line.split_whitespace().nth(2).unwrap().parse().unwrap();
                assert_eq!(last_range, expect, "packet {packet_no}: range");
            }
            assert_eq!(decoded.len(), ref_len, "packet {packet_no} length");

            let mut max_err = 0i32;
            for (i, &r) in ref_pcm.iter().enumerate() {
                let q = (decoded[i].clamp(-1.0, 1.0) * 32768.0).round() as i32;
                let err = (q - r).abs();
                max_err = max_err.max(err);
                total_sq += (err as i64 * err as i64) as f64;
                total_n += 1;
            }
            if max_err > worst {
                worst = max_err;
                worst_packet = packet_no;
            }
            packet_no += 1;
        }

        let rms = (total_sq / total_n.max(1) as f64).sqrt();
        println!(
            "packets {packet_no} samples {total_n} max_abs_error {worst} (packet {worst_packet}) rms {rms:.4}"
        );
        assert!(worst <= 2, "max error {worst}");
    }

    /// Compare the CELT PLC against libopus on a CELT-only stream.
    ///
    /// The inputs are produced outside the repository:
    ///
    /// ```sh
    /// # records: [u8 dropped][u32 len][payload]
    /// ./make_records.py tv01.packets every7 records.bin
    /// # reference: [u32 samples][f32 PCM] per record
    /// ./ref_plc 2 < records.bin > reference.bin
    /// ```
    ///
    /// Run with
    /// `CELT_PLC_RECORDS=records.bin CELT_PLC_REFERENCE=reference.bin cargo
    /// test --lib celt::decoder::tests::plc_reference -- --ignored --nocapture`.
    /// `CELT_PLC_TOL` sets the maximum allowed loss error in 16-bit LSB
    /// (default 4).
    #[test]
    #[ignore = "needs reference data produced by libopus"]
    fn plc_reference() {
        let records_path = std::env::var("CELT_PLC_RECORDS").unwrap();
        let reference_path = std::env::var("CELT_PLC_REFERENCE").unwrap();
        let tol: f32 = std::env::var("CELT_PLC_TOL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4.0);
        let records = std::fs::read(records_path).unwrap();
        let reference = std::fs::read(reference_path).unwrap();
        let channels = 2usize;

        let mut celt = Celt::new(true);
        let mut pp = 0usize;
        let mut rp = 0usize;
        let mut rec = 0usize;
        let mut losses = 0usize;
        let mut total_sq = 0f64;
        let mut total_n = 0usize;
        let mut worst = 0f32;
        let mut worst_rec = 0usize;
        let mut loss_sq = 0f64;
        let mut loss_n = 0usize;
        let mut loss_worst = 0f32;
        let mut loss_worst_rec = 0usize;
        let mut loss_errors: Vec<(f32, usize)> = Vec::new();

        while pp + 5 <= records.len() {
            let dropped = records[pp] != 0;
            let len = u32::from_le_bytes(records[pp + 1..pp + 5].try_into().unwrap()) as usize;
            pp += 5;
            let data = &records[pp..pp + len];
            pp += len;

            let packet = crate::packet::Packet::parse(data).unwrap();
            assert_eq!(
                packet.mode(),
                crate::packet::Mode::CELT,
                "record {rec}: only CELT-only streams are compared"
            );

            let mut pcm: Vec<f32> = Vec::new();
            if !dropped {
                celt.setup(&packet);
                let samples = packet.frame_duration().samples_48k();
                for frame in packet.frames() {
                    let mut rd = RangeDecoder::new(frame);
                    let mut out = vec![0f32; samples * channels];
                    celt.decode(
                        &mut rd,
                        &mut out,
                        packet.frame_duration(),
                        0..packet.bandwidth().celt_band(),
                    );
                    pcm.extend_from_slice(&out);
                }
            } else {
                losses += 1;
                let duration = packet.duration_48k();
                let mut out = vec![0f32; duration * channels];
                let produced = celt.conceal_samples(&mut out, duration).unwrap();
                assert_eq!(produced, duration, "record {rec}: concealed samples");
                pcm.extend_from_slice(&out);
            }

            let ref_samples =
                u32::from_le_bytes(reference[rp..rp + 4].try_into().unwrap()) as usize;
            rp += 4;
            let ref_pcm: Vec<f32> = (0..ref_samples * channels)
                .map(|i| {
                    let off = rp + 4 * i;
                    f32::from_le_bytes(reference[off..off + 4].try_into().unwrap())
                })
                .collect();
            rp += ref_samples * channels * 4;

            assert_eq!(pcm.len(), ref_pcm.len(), "record {rec}: length");
            if std::env::var("CELT_PLC_DEBUG_REC")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                == Some(rec)
            {
                for ch in 0..channels {
                    let mut worst = 0f32;
                    let mut worst_t = 0usize;
                    let mut first = None;
                    for t in 0..pcm.len() / channels {
                        let e = (pcm[t * channels + ch] - ref_pcm[t * channels + ch]).abs();
                        if e > 1e-9 && first.is_none() {
                            first = Some(t);
                        }
                        if e > worst {
                            worst = e;
                            worst_t = t;
                        }
                    }
                    println!(
                        "plc dbg: rec {rec} ch {ch}: max {worst:.6e} at t {worst_t}, first {first:?}, lpc {:?}",
                        &celt.lpc[ch * plc::CELT_LPC_ORDER..(ch + 1) * plc::CELT_LPC_ORDER]
                    );
                    for t in 0..pcm.len() / channels {
                        let a = pcm[t * channels + ch];
                        let b = ref_pcm[t * channels + ch];
                        if (a - b).abs() > 1e-5 {
                            println!("plc dbg: sample {t} ch {ch}: {a} vs {b} err {:.6e}", a - b);
                        }
                    }
                }
            }
            let mut max_err = 0f32;
            for (&a, &b) in pcm.iter().zip(ref_pcm.iter()) {
                let e = (a - b).abs();
                max_err = max_err.max(e);
                total_sq += (e as f64) * (e as f64);
                total_n += 1;
                if dropped {
                    loss_sq += (e as f64) * (e as f64);
                    loss_n += 1;
                }
            }
            if max_err > worst {
                worst = max_err;
                worst_rec = rec;
            }
            if dropped && max_err > loss_worst {
                loss_worst = max_err;
                loss_worst_rec = rec;
            }
            if dropped {
                loss_errors.push((max_err, rec));
            }
            rec += 1;
        }
        assert_eq!(rp, reference.len(), "reference size");

        let rms = (total_sq / total_n.max(1) as f64).sqrt();
        let loss_rms = (loss_sq / loss_n.max(1) as f64).sqrt();
        println!("plc: records {rec} losses {losses} samples {total_n} loss_samples {loss_n}");
        println!(
            "plc: all max {worst:.6e} ({:.3} LSB, record {worst_rec}) rms {rms:.6e}",
            worst * 32768.0
        );
        println!(
            "plc: loss max {loss_worst:.6e} ({:.3} LSB, record {loss_worst_rec}) rms {loss_rms:.6e}",
            loss_worst * 32768.0
        );
        loss_errors.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (e, r) in loss_errors.iter().take(5) {
            println!("plc:   record {r}: {:.3} LSB", e * 32768.0);
        }
        let mut sorted: Vec<f32> = loss_errors.iter().map(|e| e.0 * 32768.0).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pct = |q: f64| -> f32 {
            if sorted.is_empty() {
                0.0
            } else {
                sorted[((sorted.len() - 1) as f64 * q) as usize]
            }
        };
        let above = |t: f32| sorted.iter().filter(|&&e| e > t).count();
        println!(
            "plc: loss LSB p50 {:.3} p95 {:.3} p99 {:.3} max {:.3} | >1 {} >2 {} >4 {} of {}",
            pct(0.5),
            pct(0.95),
            pct(0.99),
            pct(1.0),
            above(1.0),
            above(2.0),
            above(4.0),
            sorted.len()
        );
        assert!(
            loss_worst * 32768.0 <= tol,
            "loss max error {:.3} LSB",
            loss_worst * 32768.0
        );
    }

    /// The CELT layer produces the right number of samples at every API rate.
    #[test]
    fn decodes_at_all_output_rates() {
        // First hybrid packet of testvector05: 20 ms, super-wideband, mono.
        const PACKET: [u8; 29] = [
            0x68, 0x0c, 0x53, 0x1a, 0x44, 0x1c, 0xbb, 0x26, 0x98, 0xea, 0x08, 0xa1, 0xf7, 0x6a,
            0x72, 0x68, 0x60, 0x66, 0xfd, 0x55, 0x1e, 0xd9, 0x43, 0x42, 0x2b, 0x9e, 0x64, 0x2a,
            0x40,
        ];
        let pkt = Packet::parse(&PACKET).unwrap();
        for rate in [48000usize, 24000, 16000, 12000, 8000] {
            let ds = 48000 / rate;
            let mut celt = Celt::new(true);
            celt.set_sample_rate(rate);
            assert_eq!(celt.downsample(), ds);
            celt.setup(&pkt);
            let samples = pkt.frame_duration().samples_48k();
            for frame in pkt.frames() {
                let mut out = vec![0f32; samples * 2];
                let mut rd = RangeDecoder::new(frame);
                let n = celt.decode_frame(&mut rd, &mut out).unwrap();
                assert_eq!(n, samples / ds, "rate {rate}: samples");
                assert!(
                    out[..n * 2].iter().all(|v| v.is_finite()),
                    "rate {rate}: finite"
                );
            }
        }
    }

    #[test]
    fn conceal_without_history_is_silent() {
        let mut celt = Celt::new(true);
        let mut out = vec![1.0f32; 960 * 2];
        let n = celt.conceal(&mut out, FrameDuration::Standard).unwrap();
        assert_eq!(n, 960);
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(celt.loss_duration, 0);
    }

    #[test]
    fn conceal_after_decode_stays_finite() {
        let mut celt = Celt::new(true);
        // 20 ms of silence decoded as a CELT frame would be, then a loss.
        celt.started = true;
        celt.last_band = 0..NB_EBANDS;
        celt.last_duration = FrameDuration::Standard;
        celt.skip_plc = false;
        let mut out = vec![0f32; 960 * 2];
        for _ in 0..4 {
            let n = celt.conceal(&mut out, FrameDuration::Standard).unwrap();
            assert_eq!(n, 960);
            assert!(out.iter().all(|v| v.is_finite()));
        }
        assert_eq!(celt.loss_duration, 4 * 8);
        assert_eq!(celt.plc_duration, 4 * 8);
        assert_eq!(celt.last_frame_type, FRAME_PLC_PERIODIC);
    }

    #[test]
    fn conceal_hybrid_accumulates() {
        let mut a = Celt::new(true);
        let mut b = Celt::new(true);
        for c in [&mut a, &mut b] {
            c.started = true;
            c.last_band = 17..NB_EBANDS;
            c.last_duration = FrameDuration::Standard;
            c.skip_plc = true;
        }
        let mut out_a = vec![1.0f32; 960 * 2];
        let mut out_b = vec![0.0f32; 960 * 2];
        a.conceal(&mut out_a, FrameDuration::Standard).unwrap();
        b.conceal(&mut out_b, FrameDuration::Standard).unwrap();
        for (&x, &y) in out_a.iter().zip(out_b.iter()) {
            assert!((x - y - 1.0).abs() < 1e-6, "{x} {y}");
        }
    }

    #[test]
    fn conceal_splits_long_requests() {
        let mut celt = Celt::new(true);
        celt.started = true;
        celt.last_band = 0..NB_EBANDS;
        celt.last_duration = FrameDuration::Standard;
        celt.skip_plc = true;
        let mut out = vec![0f32; 1440 * 2];
        // 30 ms: one 20 ms chunk followed by one 10 ms chunk.
        assert_eq!(celt.conceal_samples(&mut out, 1440).unwrap(), 1440);
        assert_eq!(celt.loss_duration, 8 + 4);
        assert_eq!(celt.plc_duration, 8 + 4);
    }
}
