//!
//! SILK decoding
//!
//! See [section-4.2](https://tools.ietf.org/html/rfc6716#section-4.2)
//!
//! This is a port of the reference implementation's fixed-point decoder
//! (`silk/dec_API.c`, `decode_frame.c`, `decode_core.c`, ...).  SILK is a
//! fixed-point codec even in a floating-point Opus build, so the arithmetic
//! here mirrors the C macros exactly; only the final conversion to `f32`
//! happens in floating point.

use crate::dred::DredPlc;
use crate::error::Result;
use crate::packet::{Bandwidth, Packet};
use crate::range::RangeDecoder;

use super::fix::*;
use super::resampler::ResamplerState;
use super::tables::*;

const LTP_MEM_LENGTH_MS: usize = 20;
const SUB_FRAME_LENGTH_MS: usize = 5;

const N_LEVELS_QGAIN: i32 = 64;
const MAX_DELTA_GAIN_QUANT: i32 = 36;
const MIN_DELTA_GAIN_QUANT: i32 = -4;
/// `(MIN_QGAIN_DB * 128) / 6 + 16 * 128`
const OFFSET_QGAIN: i32 = 2090;
/// `(65536 * (((MAX_QGAIN_DB - MIN_QGAIN_DB) * 128) / 6)) / (N_LEVELS_QGAIN - 1)`
const INV_SCALE_Q16: i32 = 1907825;
const QUANT_LEVEL_ADJUST_Q10: i32 = 80;

const TYPE_NO_VOICE_ACTIVITY: i32 = 0;
const TYPE_VOICED: i32 = 2;

const CODE_INDEPENDENTLY: u8 = 0;
const CODE_INDEPENDENTLY_NO_LTP_SCALING: u8 = 1;
const CODE_CONDITIONALLY: u8 = 2;

const STEREO_INTERP_LEN_MS: usize = 8;

const PE_MIN_LAG_MS: i32 = 2;
const PE_MAX_LAG_MS: i32 = 18;

const MAX_LPC_STABILIZE_ITERATIONS: usize = 16;

/// `NLSF_QUANT_MAX_AMPLITUDE`
const NLSF_QUANT_MAX_AMPLITUDE: i32 = 4;
/// `SILK_FIX_CONST(NLSF_QUANT_LEVEL_ADJ, 10)`
const NLSF_QUANT_LEVEL_ADJ_Q10: i32 = 102;

// --- PLC (silk/PLC.c) ------------------------------------------------------
const NB_ATT: usize = 2;
/// `HARM_ATT_Q15`
const HARM_ATT_Q15: [i32; NB_ATT] = [32440, 31130];
/// `PLC_RAND_ATTENUATE_V_Q15`
const PLC_RAND_ATTENUATE_V_Q15: [i32; NB_ATT] = [31130, 26214];
/// `PLC_RAND_ATTENUATE_UV_Q15`
const PLC_RAND_ATTENUATE_UV_Q15: [i32; NB_ATT] = [32440, 29491];
/// `SILK_FIX_CONST(BWE_COEF, 16)`
const BWE_COEF_Q16: i32 = 64881;
const V_PITCH_GAIN_START_MIN_Q14: i32 = 11469;
const V_PITCH_GAIN_START_MAX_Q14: i32 = 15565;
const MAX_PITCH_LAG_MS: i32 = 18;
const RAND_BUF_SIZE: usize = 128;
const RAND_BUF_MASK: i32 = (RAND_BUF_SIZE - 1) as i32;
const LOG2_INV_LPC_GAIN_HIGH_THRES: u32 = 3;
const LOG2_INV_LPC_GAIN_LOW_THRES: u32 = 8;
const PITCH_DRIFT_FAC_Q16: i32 = 655;

/// `BWE_AFTER_LOSS_Q16`
const BWE_AFTER_LOSS_Q16: i32 = 63570;

/// Samples written by one LPCNet concealment call: a 10 ms frame at 16 kHz.
const DRED_FRAME_SIZE: usize = 160;

// --- CNG (silk/CNG.c) ------------------------------------------------------
const CNG_BUF_MASK_MAX: i32 = 255;
/// `CNG_GAIN_SMTH_Q16`
const CNG_GAIN_SMTH_Q16: i32 = 4634;
/// `CNG_GAIN_SMTH_THRESHOLD_Q16`
const CNG_GAIN_SMTH_THRESHOLD_Q16: i32 = 46396;
/// `CNG_NLSF_SMTH_Q16`
const CNG_NLSF_SMTH_Q16: i32 = 16348;

/// Packet loss concealment state (`silk_PLC_struct`).
#[derive(Debug, Clone)]
struct PlcState {
    pitch_l_q8: i32,
    ltp_coef_q14: [i16; LTP_ORDER],
    prev_lpc_q12: [i16; MAX_LPC_ORDER],
    last_frame_lost: bool,
    rand_seed: i32,
    rand_scale_q14: i16,
    conc_energy: i32,
    conc_energy_shift: i32,
    prev_ltp_scale_q14: i16,
    prev_gain_q16: [i32; 2],
    fs_khz: usize,
    nb_subfr: usize,
    subfr_length: usize,
}

impl PlcState {
    fn new() -> Self {
        PlcState {
            pitch_l_q8: 0,
            ltp_coef_q14: [0; LTP_ORDER],
            prev_lpc_q12: [0; MAX_LPC_ORDER],
            last_frame_lost: false,
            rand_seed: 0,
            rand_scale_q14: 0,
            conc_energy: 0,
            conc_energy_shift: 0,
            prev_ltp_scale_q14: 0,
            prev_gain_q16: [65536, 65536],
            fs_khz: 0,
            nb_subfr: 2,
            subfr_length: 20,
        }
    }

    /// `silk_PLC_Reset`: only the fields that function touches.
    fn reset(&mut self, frame_length: usize) {
        self.pitch_l_q8 = (frame_length as i32) << 7;
        self.prev_gain_q16 = [65536, 65536];
        self.subfr_length = 20;
        self.nb_subfr = 2;
    }
}

/// Comfort noise generation state (`silk_CNG_struct`).
#[derive(Debug, Clone)]
struct CngState {
    exc_buf_q14: [i32; MAX_FRAME_LENGTH],
    smth_nlsf_q15: [i16; MAX_LPC_ORDER],
    synth_state: [i32; MAX_LPC_ORDER],
    smth_gain_q16: i32,
    rand_seed: i32,
    fs_khz: usize,
}

impl CngState {
    fn new() -> Self {
        CngState {
            exc_buf_q14: [0; MAX_FRAME_LENGTH],
            smth_nlsf_q15: [0; MAX_LPC_ORDER],
            synth_state: [0; MAX_LPC_ORDER],
            smth_gain_q16: 0,
            rand_seed: 3176576,
            fs_khz: 0,
        }
    }

    /// `silk_CNG_Reset`.
    fn reset(&mut self, lpc_order: usize) {
        let nlsf_step_q15 = INT16_MAX / (lpc_order as i32 + 1);
        let mut nlsf_acc_q15 = 0i32;
        for i in 0..lpc_order {
            nlsf_acc_q15 += nlsf_step_q15;
            self.smth_nlsf_q15[i] = nlsf_acc_q15 as i16;
        }
        self.smth_gain_q16 = 0;
        self.rand_seed = 3176576;
    }
}

/// `offset = frame_length`, `ltp_mem_length`, `subfr_length`: how much of
/// `out_buf` is valid history.
#[derive(Debug, Clone)]
struct ChannelState {
    prev_gain_q16: i32,
    exc_q14: [i32; MAX_FRAME_LENGTH],
    slpc_q14_buf: [i32; MAX_LPC_ORDER],
    out_buf: [i16; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH],
    lag_prev: i32,
    last_gain_index: i8,
    fs_khz: usize,
    nb_subfr: usize,
    frame_length: usize,
    subfr_length: usize,
    ltp_mem_length: usize,
    lpc_order: usize,
    prev_nlsf_q15: [i16; MAX_LPC_ORDER],
    first_frame_after_reset: bool,
    ec_prev_signal_type: i32,
    ec_prev_lag_index: i16,
    vad_flags: [bool; MAX_FRAMES_PER_PACKET],
    lbrr_flag: bool,
    lbrr_flags: [bool; MAX_FRAMES_PER_PACKET],
    resampler: ResamplerState,
    nlsf_cb: &'static NlsfCodebook,
    indices: SideInfoIndices,
    prev_signal_type: i32,
    loss_cnt: i32,
    plc: PlcState,
    cng: CngState,
}

impl ChannelState {
    /// `silk_init_decoder` + the parts of `silk_reset_decoder` that are
    /// visible to the decoder.
    fn new() -> Self {
        ChannelState {
            prev_gain_q16: 65536,
            exc_q14: [0; MAX_FRAME_LENGTH],
            slpc_q14_buf: [0; MAX_LPC_ORDER],
            out_buf: [0; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH],
            lag_prev: 100,
            last_gain_index: 10,
            fs_khz: 0,
            nb_subfr: 0,
            frame_length: 0,
            subfr_length: 0,
            ltp_mem_length: 0,
            lpc_order: 0,
            prev_nlsf_q15: [0; MAX_LPC_ORDER],
            first_frame_after_reset: true,
            ec_prev_signal_type: 0,
            ec_prev_lag_index: 0,
            vad_flags: [false; MAX_FRAMES_PER_PACKET],
            lbrr_flag: false,
            lbrr_flags: [false; MAX_FRAMES_PER_PACKET],
            resampler: ResamplerState::default(),
            nlsf_cb: &NLSF_CB_NB_MB,
            indices: SideInfoIndices::default(),
            prev_signal_type: TYPE_NO_VOICE_ACTIVITY,
            loss_cnt: 0,
            plc: PlcState::new(),
            cng: CngState::new(),
        }
    }

    /// `silk_init_decoder`: full reset of the channel state.
    fn reset(&mut self) {
        *self = ChannelState::new();
    }

    /// `silk_decoder_set_fs`.
    fn set_fs(&mut self, fs_khz: usize, fs_api_hz: usize, nb_subfr: usize) {
        self.subfr_length = SUB_FRAME_LENGTH_MS * fs_khz;
        let frame_length = nb_subfr * self.subfr_length;

        if self.fs_khz != fs_khz || self.resampler.api_hz() != fs_api_hz {
            self.resampler.init(fs_khz * 1000, fs_api_hz);
        }

        if self.fs_khz != fs_khz || frame_length != self.frame_length {
            if self.fs_khz != fs_khz {
                self.ltp_mem_length = LTP_MEM_LENGTH_MS * fs_khz;
                if fs_khz == 16 {
                    self.lpc_order = MAX_LPC_ORDER;
                    self.nlsf_cb = &NLSF_CB_WB;
                } else {
                    self.lpc_order = MIN_LPC_ORDER;
                    self.nlsf_cb = &NLSF_CB_NB_MB;
                }
                self.first_frame_after_reset = true;
                self.lag_prev = 100;
                self.last_gain_index = 10;
                self.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
                self.out_buf = [0; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH];
                self.slpc_q14_buf = [0; MAX_LPC_ORDER];
            }
            self.fs_khz = fs_khz;
            self.frame_length = frame_length;
        }
        self.nb_subfr = nb_subfr;
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct SideInfoIndices {
    gains_indices: [i8; MAX_NB_SUBFR],
    ltp_index: [i8; MAX_NB_SUBFR],
    nlsf_indices: [i8; MAX_LPC_ORDER + 1],
    lag_index: i16,
    contour_index: i8,
    signal_type: i8,
    quant_offset_type: i8,
    nlsf_interp_coef_q2: i8,
    per_index: i8,
    ltp_scale_index: i8,
    seed: i8,
}

#[derive(Debug, Clone)]
struct DecoderControl {
    pitch_l: [i32; MAX_NB_SUBFR],
    gains_q16: [i32; MAX_NB_SUBFR],
    pred_coef_q12: [[i16; MAX_LPC_ORDER]; 2],
    ltp_coef_q14: [i16; LTP_ORDER * MAX_NB_SUBFR],
    ltp_scale_q14: i32,
}

impl Default for DecoderControl {
    fn default() -> Self {
        DecoderControl {
            pitch_l: [0; MAX_NB_SUBFR],
            gains_q16: [0; MAX_NB_SUBFR],
            pred_coef_q12: [[0; MAX_LPC_ORDER]; 2],
            ltp_coef_q14: [0; LTP_ORDER * MAX_NB_SUBFR],
            ltp_scale_q14: 0,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct StereoState {
    pred_prev_q13: [i16; 2],
    mid: [i16; 2],
    side: [i16; 2],
}

#[derive(Debug)]
pub struct Silk {
    /// Number of output channels requested by the API.
    channels_api: usize,
    /// Number of channels of the previous packet's bitstream.
    channels_internal_prev: usize,
    prev_decode_only_middle: bool,
    stereo: StereoState,
    ch: [ChannelState; 2],

    // Configuration of the packet being decoded.
    payload_ms: usize,
    frames_per_packet: usize,
    nb_subfr: usize,
    fs_khz: usize,
    channels_internal: usize,

    // Per-Opus-frame scratch.
    samples1: [[i16; MAX_FRAME_LENGTH + 2]; 2],

    /// Set once a frame has been decoded: before that libopus returns silence
    /// for lost packets without touching the SILK decoder.
    started: bool,

    /// Output sample rate requested by the API, in Hz.
    api_hz: usize,

    /// Run the deep PLC on every loss, like libopus with complexity >= 5
    /// (`DecControl.enable_deep_plc`).  Queued DRED features enable it even
    /// when this is false.
    deep_plc: bool,
}

impl Silk {
    pub fn new(stereo_out: bool) -> Self {
        Silk {
            channels_api: if stereo_out { 2 } else { 1 },
            channels_internal_prev: 0,
            prev_decode_only_middle: false,
            stereo: StereoState::default(),
            ch: [ChannelState::new(), ChannelState::new()],
            payload_ms: 20,
            frames_per_packet: 1,
            nb_subfr: 4,
            fs_khz: 16,
            channels_internal: 1,
            samples1: [[0; MAX_FRAME_LENGTH + 2]; 2],
            started: false,
            api_hz: 48000,
            deep_plc: false,
        }
    }

    /// Enable or disable the deep PLC for plain losses (libopus
    /// `DecControl.enable_deep_plc`, set from the decoder complexity).
    pub fn set_deep_plc(&mut self, enable: bool) {
        self.deep_plc = enable;
    }

    /// Reset the decoder state (like `silk_ResetDecoder`): channel history,
    /// stereo predictors and buffered samples.  The API configuration
    /// (channel counts, sample rate) is kept.
    /// Set the output sample rate (8, 12, 16, 24 or 48 kHz).
    pub fn set_sample_rate(&mut self, hz: usize) {
        self.api_hz = hz;
    }

    pub fn flush(&mut self) {
        self.ch[0].reset();
        self.ch[1].reset();
        self.stereo = StereoState::default();
        self.prev_decode_only_middle = false;
        self.started = false;
    }

    pub fn setup(&mut self, pkt: &Packet) {
        self.payload_ms = pkt.frame_duration().samples_48k() / 48;
        self.frames_per_packet = match self.payload_ms {
            10 | 20 => 1,
            40 => 2,
            60 => 3,
            _ => 1,
        };
        self.nb_subfr = if self.payload_ms == 10 { 2 } else { 4 };
        self.channels_internal = if pkt.stereo() { 2 } else { 1 };
        self.fs_khz = match pkt.bandwidth().min(Bandwidth::Wide) {
            Bandwidth::Narrow => 8,
            Bandwidth::Medium => 12,
            _ => 16,
        };
    }

    /// Decode one Opus frame and write interleaved f32 samples at the API rate.
    ///
    /// `out` must hold at least `payload_ms * api_hz / 1000 * channels`
    /// samples.  Returns the number of samples per channel.
    #[allow(dead_code)] // convenience wrapper without deep PLC, used by the tests
    pub fn decode_frame(&mut self, rd: &mut RangeDecoder, out: &mut [f32]) -> Result<usize> {
        self.decode_frame_with_dred(rd, out, None)
    }

    /// Like [`Silk::decode_frame`], feeding the decoded 16 kHz signal to a
    /// deep-PLC engine as libopus `lpcnet_plc_update()` does.
    pub fn decode_frame_with_dred(
        &mut self,
        rd: &mut RangeDecoder,
        out: &mut [f32],
        dred: Option<&mut DredPlc>,
    ) -> Result<usize> {
        self.started = true;
        let stereo_to_mono = self.configure_channels();
        self.decode_payload(rd, out, 0, stereo_to_mono, dred)
    }

    /// Decode the in-band LBRR (FEC) data of one Opus frame.
    ///
    /// This mirrors libopus with `decode_fec=1`: the LBRR frames carried by
    /// the packet are decoded and frames without LBRR data are concealed, but
    /// the normal frame is not decoded.  `setup` must have been called for the
    /// packet, like for [`Silk::decode_frame`].
    ///
    /// For a multi-frame packet every LBRR frame is decoded, which is what
    /// `silk_Decode` does when it is handed the whole packet duration.  (The
    /// public libopus API only reconstructs one frame per `decode_fec` call;
    /// the core can combine this with [`Silk::conceal`] to reproduce that.)
    #[allow(dead_code)] // convenience wrapper without deep PLC, used by the tests
    pub fn decode_frame_fec(&mut self, rd: &mut RangeDecoder, out: &mut [f32]) -> Result<usize> {
        self.decode_frame_fec_with_dred(rd, out, None)
    }

    /// Like [`Silk::decode_frame_fec`], with a deep-PLC engine for the
    /// concealed frames.
    pub fn decode_frame_fec_with_dred(
        &mut self,
        rd: &mut RangeDecoder,
        out: &mut [f32],
        dred: Option<&mut DredPlc>,
    ) -> Result<usize> {
        self.started = true;
        let stereo_to_mono = self.configure_channels();
        self.decode_payload(rd, out, 2, stereo_to_mono, dred)
    }

    /// Shared per-packet channel transition handling (`silk_Decode` prologue).
    /// Returns whether this is a stereo -> mono transition.
    fn configure_channels(&mut self) -> bool {
        let fs_khz = self.fs_khz;
        let nb_subfr = self.nb_subfr;
        let channels_internal = self.channels_internal;

        // Mono -> stereo transition: the second channel starts from scratch.
        if channels_internal > self.channels_internal_prev {
            self.ch[1].reset();
        }

        // Stereo -> mono transition while the API stays stereo.  This is
        // evaluated before `set_fs`, exactly like the reference.
        let stereo_to_mono = channels_internal == 1
            && self.channels_internal_prev == 2
            && fs_khz == self.ch[0].fs_khz;

        for n in 0..channels_internal {
            self.ch[n].set_fs(fs_khz, self.api_hz, nb_subfr);
        }

        if self.channels_api == 2
            && channels_internal == 2
            && (self.channels_api == 1 || self.channels_internal_prev == 1)
        {
            self.stereo.pred_prev_q13 = [0; 2];
            self.stereo.side = [0; 2];
            self.ch[1].resampler = self.ch[0].resampler.clone();
        }
        self.channels_internal_prev = channels_internal;
        stereo_to_mono
    }

    /// One Opus frame of SILK payload.  `lost_flag` is 0 for normal decoding
    /// and 2 for LBRR (FEC) decoding, like `silk_Decode`'s `lostFlag`.
    fn decode_payload(
        &mut self,
        rd: &mut RangeDecoder,
        out: &mut [f32],
        lost_flag: u8,
        stereo_to_mono: bool,
        mut dred: Option<&mut DredPlc>,
    ) -> Result<usize> {
        let fs_khz = self.fs_khz;
        let frames_per_packet = self.frames_per_packet;
        let channels_internal = self.channels_internal;
        let api_hz = self.api_hz;
        let deep_plc = self.deep_plc;

        // --- VAD and LBRR flags -------------------------------------------
        for n in 0..channels_internal {
            for i in 0..frames_per_packet {
                self.ch[n].vad_flags[i] = rd.decode_bit_logp(1);
            }
            self.ch[n].lbrr_flag = rd.decode_bit_logp(1);
        }
        for n in 0..channels_internal {
            self.ch[n].lbrr_flags = [false; MAX_FRAMES_PER_PACKET];
            if self.ch[n].lbrr_flag {
                if frames_per_packet == 1 {
                    self.ch[n].lbrr_flags[0] = true;
                } else {
                    let symbol = rd.decode_icdf_raw(LBRR_FLAGS_ICDF[frames_per_packet - 2], 8) + 1;
                    for i in 0..frames_per_packet {
                        self.ch[n].lbrr_flags[i] = (symbol >> i) & 1 != 0;
                    }
                }
            }
        }

        // Regular decoding skips any LBRR data: it only has to advance the
        // range decoder.  FEC decoding reads it in the frame loop below.
        if lost_flag == 0 {
            for i in 0..frames_per_packet {
                for n in 0..channels_internal {
                    if self.ch[n].lbrr_flags[i] {
                        let mut pulses = [0i16; MAX_FRAME_LENGTH];
                        if channels_internal == 2 && n == 0 {
                            let mut ms_pred = [0i32; 2];
                            stereo_decode_pred(rd, &mut ms_pred);
                            if !self.ch[1].lbrr_flags[i] {
                                stereo_decode_mid_only(rd);
                            }
                        }
                        let cond = if i > 0 && self.ch[n].lbrr_flags[i - 1] {
                            CODE_CONDITIONALLY
                        } else {
                            CODE_INDEPENDENTLY
                        };
                        decode_indices(&mut self.ch[n], rd, i, true, cond);
                        decode_pulses(
                            rd,
                            &mut pulses,
                            self.ch[n].indices.signal_type as i32,
                            self.ch[n].indices.quant_offset_type as i32,
                            self.ch[n].frame_length,
                        );
                    }
                }
            }
        }

        // --- Per-SILK-frame decoding --------------------------------------
        let frame_length = self.ch[0].frame_length;
        let n_samples_out = frame_length * api_hz / (fs_khz * 1000);

        for i in 0..frames_per_packet {
            let mut ms_pred_q13 = [0i32; 2];
            let mut decode_only_middle = false;

            if channels_internal == 2 {
                if lost_flag == 0 {
                    stereo_decode_pred(rd, &mut ms_pred_q13);
                    decode_only_middle = if !self.ch[1].vad_flags[i] {
                        stereo_decode_mid_only(rd)
                    } else {
                        false
                    };
                } else if self.ch[0].lbrr_flags[i] {
                    stereo_decode_pred(rd, &mut ms_pred_q13);
                    decode_only_middle = if !self.ch[1].lbrr_flags[i] {
                        stereo_decode_mid_only(rd)
                    } else {
                        false
                    };
                } else {
                    ms_pred_q13 = [
                        self.stereo.pred_prev_q13[0] as i32,
                        self.stereo.pred_prev_q13[1] as i32,
                    ];
                }
            }

            // Reset side channel prediction when side coding resumes.
            if channels_internal == 2 && !decode_only_middle && self.prev_decode_only_middle {
                self.ch[1].out_buf = [0; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH];
                self.ch[1].slpc_q14_buf = [0; MAX_LPC_ORDER];
                self.ch[1].lag_prev = 100;
                self.ch[1].last_gain_index = 10;
                self.ch[1].prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
                self.ch[1].first_frame_after_reset = true;
            }

            let has_side = if lost_flag == 0 {
                !decode_only_middle
            } else {
                !self.prev_decode_only_middle
                    || (channels_internal == 2 && self.ch[1].lbrr_flags[i])
            };

            for n in 0..channels_internal {
                if n == 0 || has_side {
                    // FrameIndex = channel_state[0].nFramesDecoded - n.  The
                    // counter of channel 0 has already been incremented when
                    // channel 1 runs, so this is `i` for both channels.
                    let frame_index = i;
                    let cond = if frame_index == 0 {
                        CODE_INDEPENDENTLY
                    } else if lost_flag == 2 {
                        if self.ch[n].lbrr_flags[frame_index - 1] {
                            CODE_CONDITIONALLY
                        } else {
                            CODE_INDEPENDENTLY
                        }
                    } else if n > 0 && self.prev_decode_only_middle {
                        CODE_INDEPENDENTLY_NO_LTP_SCALING
                    } else {
                        CODE_CONDITIONALLY
                    };
                    let (ch, samples) = (&mut self.ch[n], &mut self.samples1[n]);
                    let ch_dred = if n == 0 { dred.as_deref_mut() } else { None };
                    decode_channel_frame(
                        ch,
                        rd,
                        &mut samples[2..],
                        i,
                        cond,
                        lost_flag,
                        ch_dred,
                        deep_plc,
                    );
                } else {
                    let l = self.ch[n].frame_length;
                    self.samples1[n][2..2 + l].fill(0);
                }
            }

            // --- Mid/side -> left/right (or buffering) --------------------
            if channels_internal == 2 && self.channels_api == 2 {
                let (left, right) = self.samples1.split_at_mut(1);
                stereo_ms_to_lr(
                    &mut self.stereo,
                    &mut left[0],
                    &mut right[0],
                    &ms_pred_q13,
                    fs_khz,
                    frame_length,
                );
            } else {
                self.samples1[0][0] = self.stereo.mid[0];
                self.samples1[0][1] = self.stereo.mid[1];
                self.stereo.mid = [
                    self.samples1[0][frame_length],
                    self.samples1[0][frame_length + 1],
                ];
            }

            // --- Resample to the API rate and interleave ------------------
            let out_base = i * n_samples_out * self.channels_api;
            let channels_resampled = self.channels_api.min(channels_internal);
            let mut resample_tmp = [0i16; 968];
            let frame_out = &mut out[out_base..out_base + n_samples_out * self.channels_api];
            if self.channels_api == 2 {
                let len = self.ch[0].frame_length;
                self.ch[0].resampler.resample(
                    &mut resample_tmp,
                    &self.samples1[0][1..1 + len],
                    len,
                );
                for (chunk, &s) in frame_out
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(&resample_tmp[..n_samples_out])
                {
                    chunk[0] = s as f32 * (1.0 / 32768.0);
                }
                if channels_resampled == 2 {
                    let len = self.ch[1].frame_length;
                    self.ch[1].resampler.resample(
                        &mut resample_tmp,
                        &self.samples1[1][1..1 + len],
                        len,
                    );
                    for (chunk, &s) in frame_out
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(&resample_tmp[..n_samples_out])
                    {
                        chunk[1] = s as f32 * (1.0 / 32768.0);
                    }
                } else if stereo_to_mono && i == 0 {
                    // Only the first SILK frame of a stereo->mono
                    // transition uses the side resampler (libopus updates
                    // nChannelsInternal after the first silk_Decode call).
                    let len = self.ch[0].frame_length;
                    self.ch[1].resampler.resample(
                        &mut resample_tmp,
                        &self.samples1[0][1..1 + len],
                        len,
                    );
                    for (chunk, &s) in frame_out
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(&resample_tmp[..n_samples_out])
                    {
                        chunk[1] = s as f32 * (1.0 / 32768.0);
                    }
                } else {
                    for chunk in frame_out.as_chunks_mut::<2>().0 {
                        chunk[1] = chunk[0];
                    }
                }
            } else {
                let len = self.ch[0].frame_length;
                self.ch[0].resampler.resample(
                    &mut resample_tmp,
                    &self.samples1[0][1..1 + len],
                    len,
                );
                for (slot, &s) in frame_out.iter_mut().zip(&resample_tmp[..n_samples_out]) {
                    *slot = s as f32 * (1.0 / 32768.0);
                }
            }

            self.prev_decode_only_middle = decode_only_middle;
        }

        Ok(frames_per_packet * n_samples_out)
    }

    /// Conceal a lost packet: generate `samples` samples per channel of
    /// interleaved f32 output at the API rate, like [`Silk::decode_frame`].
    ///
    /// This is `silk_Decode` with `lostFlag == FLAG_PACKET_LOST`: PLC, comfort
    /// noise and the glue-frames logic, using the configuration of the last
    /// decoded packet.  Returns the number of samples per channel written.
    #[allow(dead_code)] // convenience wrapper without deep PLC, used by the tests
    pub fn conceal(&mut self, out: &mut [f32], samples: usize) -> Result<usize> {
        self.conceal_with_dred(out, samples, None)
    }

    /// Like [`Silk::conceal`], with a deep-PLC engine replacing the regular
    /// concealment when the reference would run `lpcnet_plc_conceal()`.
    pub fn conceal_with_dred(
        &mut self,
        out: &mut [f32],
        samples: usize,
        mut dred: Option<&mut DredPlc>,
    ) -> Result<usize> {
        let channels = self.channels_api;
        if !self.started {
            // No packet decoded yet: libopus can only return silence.
            for v in out[..samples * channels].iter_mut() {
                *v = 0.0;
            }
            return Ok(samples);
        }

        // The reference API breaks losses longer than 20 ms into pieces of at
        // most 20 ms, and rounds odd sizes the same way opus_decode_frame does.
        // Like opus_decode_frame with NULL data, a chunk is also never longer
        // than the last packet's frame size (`st->frame_size`).  All sizes are
        // in samples per channel at the API rate.
        let f20 = self.api_hz / 50;
        let f10 = self.api_hz / 100;
        let max_chunk = self.payload_ms * self.api_hz / 1000;
        let mut done = 0usize;
        while done < samples {
            let remaining = samples - done;
            let mut take = remaining.min(f20).min(max_chunk);
            // Like opus_decode_frame(): requests between 10 and 20 ms are
            // shortened to 10 ms.  Shorter requests stay as they are: SILK
            // always runs a whole 10 ms frame and only the first `take`
            // samples are copied out.
            if take > f10 && take < f20 {
                take = f10;
            }
            self.conceal_one(out, done, take, dred.as_deref_mut());
            done += take;
        }
        Ok(samples)
    }

    /// Conceal one lost Opus frame, producing `take` output samples per
    /// channel (SILK always runs a whole 10 or 20 ms frame).
    fn conceal_one(
        &mut self,
        out: &mut [f32],
        out_offset: usize,
        take: usize,
        mut dred: Option<&mut DredPlc>,
    ) {
        let nb_subfr = if take > self.api_hz / 100 { 4 } else { 2 };
        let fs_khz = self.fs_khz;
        let channels_internal = self.channels_internal;
        let channels_api = self.channels_api;

        for n in 0..channels_internal {
            self.ch[n].set_fs(fs_khz, self.api_hz, nb_subfr);
        }

        // On a lost packet the stereo predictor is the previous one and the
        // side channel is decoded only if the previous frame was not
        // mid-only.
        let ms_pred_q13 = [
            self.stereo.pred_prev_q13[0] as i32,
            self.stereo.pred_prev_q13[1] as i32,
        ];
        let has_side = !self.prev_decode_only_middle;

        let frame_length = self.ch[0].frame_length;
        let n_samples_out = frame_length * self.api_hz / (fs_khz * 1000);
        let deep_plc = self.deep_plc;

        for n in 0..channels_internal {
            if n == 0 || has_side {
                let (ch, samples) = (&mut self.ch[n], &mut self.samples1[n]);
                let ch_dred = if n == 0 { dred.as_deref_mut() } else { None };
                conceal_channel_frame(ch, &mut samples[2..], ch_dred, deep_plc);
            } else {
                let l = self.ch[n].frame_length;
                self.samples1[n][2..2 + l].fill(0);
            }
        }

        // Mid/side -> left/right (or buffering).
        if channels_internal == 2 && channels_api == 2 {
            let (left, right) = self.samples1.split_at_mut(1);
            stereo_ms_to_lr(
                &mut self.stereo,
                &mut left[0],
                &mut right[0],
                &ms_pred_q13,
                fs_khz,
                frame_length,
            );
        } else {
            self.samples1[0][0] = self.stereo.mid[0];
            self.samples1[0][1] = self.stereo.mid[1];
            self.stereo.mid = [
                self.samples1[0][frame_length],
                self.samples1[0][frame_length + 1],
            ];
        }

        // Resample to the API rate and interleave.
        let out_base = out_offset * channels_api;
        let channels_resampled = channels_api.min(channels_internal);
        let mut resample_tmp = [0i16; 968];
        for n in 0..channels_resampled {
            let len = self.ch[n].frame_length;
            self.ch[n]
                .resampler
                .resample(&mut resample_tmp, &self.samples1[n][1..1 + len], len);
            for j in 0..take.min(n_samples_out) {
                out[out_base + j * channels_api + n] = resample_tmp[j] as f32 * (1.0 / 32768.0);
            }
        }
        if channels_api == 2 && channels_internal == 1 {
            // A lost packet never switches from stereo to mono: the
            // reference duplicates the single channel.
            for j in 0..take.min(n_samples_out) {
                out[out_base + j * 2 + 1] = out[out_base + j * 2];
            }
        }

        // On packet loss libopus removes the gain clamping.
        for n in 0..channels_internal {
            self.ch[n].last_gain_index = 10;
        }
    }
}

// ---------------------------------------------------------------------------
// One SILK frame for one channel: `silk_decode_frame`.
// ---------------------------------------------------------------------------

fn decode_channel_frame(
    ch: &mut ChannelState,
    rd: &mut RangeDecoder,
    out: &mut [i16],
    frame_index: usize,
    cond: u8,
    lost_flag: u8,
    dred: Option<&mut DredPlc>,
    deep_plc: bool,
) {
    let mut ctrl = DecoderControl::default();
    ctrl.ltp_scale_q14 = 0;

    if lost_flag == 0 || (lost_flag == 2 && ch.lbrr_flags[frame_index]) {
        decode_indices(ch, rd, frame_index, lost_flag != 0, cond);
        let mut pulses = [0i16; MAX_FRAME_LENGTH];
        decode_pulses(
            rd,
            &mut pulses,
            ch.indices.signal_type as i32,
            ch.indices.quant_offset_type as i32,
            ch.frame_length,
        );
        decode_parameters(ch, &mut ctrl, cond);
        decode_core(ch, &mut ctrl, &mut out[..ch.frame_length], &pulses);

        // Update the LTP history buffer.
        let frame_length = ch.frame_length;
        let mv_len = ch.ltp_mem_length - frame_length;
        ch.out_buf
            .copy_within(frame_length..frame_length + mv_len, 0);
        ch.out_buf[mv_len..mv_len + frame_length].copy_from_slice(&out[..frame_length]);

        // Update PLC state.
        ch.plc(&mut ctrl, out, false, dred, deep_plc);
        ch.loss_cnt = 0;
        ch.prev_signal_type = ch.indices.signal_type as i32;
        ch.first_frame_after_reset = false;
    } else {
        // Handle packet loss by extrapolation.
        ch.plc(&mut ctrl, out, true, dred, deep_plc);

        let frame_length = ch.frame_length;
        let mv_len = ch.ltp_mem_length - frame_length;
        ch.out_buf
            .copy_within(frame_length..frame_length + mv_len, 0);
        ch.out_buf[mv_len..mv_len + frame_length].copy_from_slice(&out[..frame_length]);
    }

    // Comfort noise generation / estimation.
    let frame_length = ch.frame_length;
    ch.cng(&ctrl, out, frame_length);

    // Ensure smooth connection of extrapolated and good frames.
    ch.plc_glue_frames(out, frame_length);

    ch.lag_prev = ctrl.pitch_l[ch.nb_subfr - 1];
}

/// One concealed SILK frame for one channel: `silk_decode_frame` with
/// `lostFlag == FLAG_PACKET_LOST` (PLC, CNG and glue frames).
fn conceal_channel_frame(
    ch: &mut ChannelState,
    out: &mut [i16],
    dred: Option<&mut DredPlc>,
    deep_plc: bool,
) {
    let mut ctrl = DecoderControl::default();
    ctrl.ltp_scale_q14 = 0;

    ch.plc(&mut ctrl, out, true, dred, deep_plc);

    // Update the LTP history buffer with the concealed signal.
    let frame_length = ch.frame_length;
    let mv_len = ch.ltp_mem_length - frame_length;
    ch.out_buf
        .copy_within(frame_length..frame_length + mv_len, 0);
    ch.out_buf[mv_len..mv_len + frame_length].copy_from_slice(&out[..frame_length]);

    // Comfort noise generation / estimation.
    ch.cng(&ctrl, out, frame_length);

    // Ensure smooth connection of extrapolated and good frames.
    ch.plc_glue_frames(out, frame_length);

    ch.lag_prev = ctrl.pitch_l[ch.nb_subfr - 1];
}

// ---------------------------------------------------------------------------
// Entropy decoding of the side information
// ---------------------------------------------------------------------------

fn nlsf_unpack(
    cb: &NlsfCodebook,
    cb1_index: usize,
) -> ([usize; MAX_LPC_ORDER], [u8; MAX_LPC_ORDER]) {
    let mut ec_ix = [0usize; MAX_LPC_ORDER];
    let mut pred_q8 = [0u8; MAX_LPC_ORDER];
    let ec_sel = &cb.ec_sel[cb1_index * cb.order / 2..];
    for i in (0..cb.order).step_by(2) {
        let entry = ec_sel[i / 2];
        ec_ix[i] = (((entry >> 1) & 7) as usize) * (2 * NLSF_QUANT_MAX_AMPLITUDE as usize + 1);
        pred_q8[i] = cb.pred_q8[i + (entry as usize & 1) * (cb.order - 1)];
        ec_ix[i + 1] = (((entry >> 5) & 7) as usize) * (2 * NLSF_QUANT_MAX_AMPLITUDE as usize + 1);
        pred_q8[i + 1] = cb.pred_q8[i + (((entry >> 4) & 1) as usize) * (cb.order - 1) + 1];
    }
    (ec_ix, pred_q8)
}

/// `silk_decode_indices`.
fn decode_indices(
    ch: &mut ChannelState,
    rd: &mut RangeDecoder,
    frame_index: usize,
    decode_lbrr: bool,
    cond: u8,
) {
    // Signal type and quantizer offset.
    let ix = if decode_lbrr || ch.vad_flags[frame_index] {
        rd.decode_icdf_raw(TYPE_OFFSET_VAD_ICDF, 8) as i32 + 2
    } else {
        rd.decode_icdf_raw(TYPE_OFFSET_NO_VAD_ICDF, 8) as i32
    };
    ch.indices.signal_type = (ix >> 1) as i8;
    ch.indices.quant_offset_type = (ix & 1) as i8;

    // Gains.
    if cond == CODE_CONDITIONALLY {
        ch.indices.gains_indices[0] = rd.decode_icdf_raw(DELTA_GAIN_ICDF, 8) as i8;
    } else {
        let st = ch.indices.signal_type as usize;
        ch.indices.gains_indices[0] = (rd.decode_icdf_raw(&GAIN_ICDF[st * 8..], 8) as i8) << 3;
        ch.indices.gains_indices[0] += rd.decode_icdf_raw(UNIFORM8_ICDF, 8) as i8;
    }
    for i in 1..ch.nb_subfr {
        ch.indices.gains_indices[i] = rd.decode_icdf_raw(DELTA_GAIN_ICDF, 8) as i8;
    }

    // LSF indices.
    let cb = ch.nlsf_cb;
    let st = ch.indices.signal_type as usize >> 1;
    ch.indices.nlsf_indices[0] = rd.decode_icdf_raw(&cb.cb1_icdf[st * cb.n_vectors..], 8) as i8;
    let (ec_ix, _pred_q8) = nlsf_unpack(cb, ch.indices.nlsf_indices[0] as usize);
    for i in 0..cb.order {
        let mut ix = rd.decode_icdf_raw(&cb.ec_icdf[ec_ix[i]..], 8) as i32;
        if ix == 0 {
            ix -= rd.decode_icdf_raw(NLSF_EXT_ICDF, 8) as i32;
        } else if ix == 2 * NLSF_QUANT_MAX_AMPLITUDE {
            ix += rd.decode_icdf_raw(NLSF_EXT_ICDF, 8) as i32;
        }
        ch.indices.nlsf_indices[i + 1] = (ix - NLSF_QUANT_MAX_AMPLITUDE) as i8;
    }

    // LSF interpolation factor.
    if ch.nb_subfr == MAX_NB_SUBFR {
        ch.indices.nlsf_interp_coef_q2 =
            rd.decode_icdf_raw(NLSF_INTERPOLATION_FACTOR_ICDF, 8) as i8;
    } else {
        ch.indices.nlsf_interp_coef_q2 = 4;
    }

    if ch.indices.signal_type as i32 == TYPE_VOICED {
        // Pitch lags.
        let mut decode_absolute_lag_index = true;
        if cond == CODE_CONDITIONALLY && ch.ec_prev_signal_type == TYPE_VOICED {
            let mut delta = rd.decode_icdf_raw(PITCH_DELTA_ICDF, 8) as i32;
            if delta > 0 {
                delta -= 9;
                ch.indices.lag_index = (ch.ec_prev_lag_index as i32 + delta) as i16;
                decode_absolute_lag_index = false;
            }
        }
        if decode_absolute_lag_index {
            ch.indices.lag_index =
                (rd.decode_icdf_raw(PITCH_LAG_ICDF, 8) as i32 * (ch.fs_khz as i32 >> 1)) as i16;
            ch.indices.lag_index += rd.decode_icdf_raw(ch.pitch_lag_low_bits_icdf(), 8) as i16;
        }
        ch.ec_prev_lag_index = ch.indices.lag_index;

        // Contour index.
        ch.indices.contour_index = rd.decode_icdf_raw(ch.pitch_contour_icdf(), 8) as i8;

        // LTP gains.
        ch.indices.per_index = rd.decode_icdf_raw(LTP_PER_INDEX_ICDF, 8) as i8;
        for k in 0..ch.nb_subfr {
            ch.indices.ltp_index[k] =
                rd.decode_icdf_raw(LTP_GAIN_ICDF[ch.indices.per_index as usize], 8) as i8;
        }

        // LTP scaling.
        if cond == CODE_INDEPENDENTLY {
            ch.indices.ltp_scale_index = rd.decode_icdf_raw(LTP_SCALE_ICDF, 8) as i8;
        } else {
            ch.indices.ltp_scale_index = 0;
        }
    }
    ch.ec_prev_signal_type = ch.indices.signal_type as i32;

    // Seed.
    ch.indices.seed = rd.decode_icdf_raw(UNIFORM4_ICDF, 8) as i8;
}

// ---------------------------------------------------------------------------
// Parameter decoding
// ---------------------------------------------------------------------------

/// `silk_gains_dequant`.
fn gains_dequant(
    gain_q16: &mut [i32; MAX_NB_SUBFR],
    ind: &[i8; MAX_NB_SUBFR],
    prev_ind: &mut i8,
    conditional: bool,
    nb_subfr: usize,
) {
    for k in 0..nb_subfr {
        if k == 0 && !conditional {
            // The gain index may not drop more than 16 steps.
            *prev_ind = ind[k].max(*prev_ind - 16);
        } else {
            let ind_tmp = ind[k] as i32 + MIN_DELTA_GAIN_QUANT;
            let double_step_size_threshold =
                2 * MAX_DELTA_GAIN_QUANT - N_LEVELS_QGAIN + *prev_ind as i32;
            if ind_tmp > double_step_size_threshold {
                *prev_ind = (*prev_ind as i32 + (ind_tmp << 1) - double_step_size_threshold) as i8;
            } else {
                *prev_ind = (*prev_ind as i32 + ind_tmp) as i8;
            }
        }
        *prev_ind = (*prev_ind as i32).clamp(0, N_LEVELS_QGAIN - 1) as i8;
        let x = (smulwb(INV_SCALE_Q16, *prev_ind as i32) + OFFSET_QGAIN).min(3967);
        gain_q16[k] = log2lin(x);
    }
}

/// `silk_NLSF_stabilize`.
fn nlsf_stabilize(nlsf_q15: &mut [i16], ndelta_min_q15: &[i16], l: usize) {
    const MAX_LOOPS: usize = 20;
    let mut loops = 0;
    while loops < MAX_LOOPS {
        // Find the smallest distance.
        let mut min_diff_q15 = nlsf_q15[0] as i32 - ndelta_min_q15[0] as i32;
        let mut big_i = 0;
        for i in 1..l {
            let diff = nlsf_q15[i] as i32 - (nlsf_q15[i - 1] as i32 + ndelta_min_q15[i] as i32);
            if diff < min_diff_q15 {
                min_diff_q15 = diff;
                big_i = i;
            }
        }
        let diff = (1 << 15) - (nlsf_q15[l - 1] as i32 + ndelta_min_q15[l] as i32);
        if diff < min_diff_q15 {
            min_diff_q15 = diff;
            big_i = l;
        }

        if min_diff_q15 >= 0 {
            return;
        }

        if big_i == 0 {
            nlsf_q15[0] = ndelta_min_q15[0];
        } else if big_i == l {
            nlsf_q15[l - 1] = ((1 << 15) - ndelta_min_q15[l] as i32) as i16;
        } else {
            let mut min_center_q15 = 0i32;
            for k in 0..big_i {
                min_center_q15 += ndelta_min_q15[k] as i32;
            }
            min_center_q15 += ndelta_min_q15[big_i] as i32 >> 1;

            let mut max_center_q15 = 1i32 << 15;
            for k in (big_i + 1..=l).rev() {
                max_center_q15 -= ndelta_min_q15[k] as i32;
            }
            max_center_q15 -= ndelta_min_q15[big_i] as i32 >> 1;

            let center_freq_q15 =
                (rshift_round(nlsf_q15[big_i - 1] as i32 + nlsf_q15[big_i] as i32, 1))
                    .clamp(min_center_q15, max_center_q15) as i16;
            nlsf_q15[big_i - 1] = center_freq_q15 - (ndelta_min_q15[big_i] >> 1);
            nlsf_q15[big_i] = nlsf_q15[big_i - 1].wrapping_add(ndelta_min_q15[big_i]);
        }
        loops += 1;
    }

    // Fallback: insertion sort and clamp into the allowed range.
    nlsf_q15[..l].sort_unstable();
    nlsf_q15[0] = nlsf_q15[0].max(ndelta_min_q15[0]);
    for i in 1..l {
        nlsf_q15[i] = nlsf_q15[i].max(nlsf_q15[i - 1].saturating_add(ndelta_min_q15[i]));
    }
    nlsf_q15[l - 1] = nlsf_q15[l - 1].min(((1 << 15) - ndelta_min_q15[l] as i32) as i16);
    for i in (0..l - 1).rev() {
        nlsf_q15[i] = nlsf_q15[i].min(nlsf_q15[i + 1] - ndelta_min_q15[i + 1]);
    }
}

/// `silk_NLSF_decode`.
fn nlsf_decode(out: &mut [i16], indices: &[i8; MAX_LPC_ORDER + 1], cb: &NlsfCodebook) {
    let (_ec_ix, pred_q8) = nlsf_unpack(cb, indices[0] as usize);

    // Predictive residual dequantizer.
    let mut res_q10 = [0i32; MAX_LPC_ORDER];
    let mut out_q10 = 0i32;
    for i in (0..cb.order).rev() {
        let pred_q10 = smulbb(out_q10, pred_q8[i] as i32) >> 8;
        out_q10 = (indices[i + 1] as i32) << 10;
        if out_q10 > 0 {
            out_q10 -= NLSF_QUANT_LEVEL_ADJ_Q10;
        } else if out_q10 < 0 {
            out_q10 += NLSF_QUANT_LEVEL_ADJ_Q10;
        }
        out_q10 = smlawb(pred_q10, out_q10, cb.quant_step_size_q16);
        res_q10[i] = out_q10;
    }

    // Apply inverse weights to the first stage and add.
    let cb1 = &cb.cb1_nlsf_q8[indices[0] as usize * cb.order..];
    let wght = &cb.cb1_wght_q9[indices[0] as usize * cb.order..];
    for i in 0..cb.order {
        let tmp = add_lshift32((res_q10[i] << 14) / wght[i] as i32, cb1[i] as i32, 7);
        out[i] = tmp.clamp(0, 32767) as i16;
    }

    nlsf_stabilize(out, cb.delta_min_q15, cb.order);
}

/// `silk_NLSF2A_find_poly`.
fn nlsf2a_find_poly(out: &mut [i32], clsf: &[i32], dd: usize) {
    out[0] = 1 << 16;
    out[1] = -clsf[0];
    for k in 1..dd {
        let ftmp = clsf[2 * k];
        out[k + 1] =
            (out[k - 1] << 1).wrapping_sub(rshift_round64(ftmp as i64 * out[k] as i64, 16) as i32);
        for n in (2..=k).rev() {
            out[n] = out[n].wrapping_add(
                out[n - 2].wrapping_sub(rshift_round64(ftmp as i64 * out[n - 1] as i64, 16) as i32),
            );
        }
        out[1] = out[1].wrapping_sub(ftmp);
    }
}

/// `silk_LPC_inverse_pred_gain_c`.
fn lpc_inverse_pred_gain(a_q12: &[i16], order: usize) -> i32 {
    const QA: u32 = 24;
    const A_LIMIT: i32 = 16773022; // SILK_FIX_CONST(0.99975, 24)

    let mut a_qa = [0i32; MAX_LPC_ORDER];
    let mut dc_resp = 0i32;
    for k in 0..order {
        dc_resp += a_q12[k] as i32;
        a_qa[k] = (a_q12[k] as i32) << (QA - 12);
    }
    if dc_resp >= 4096 {
        return 0;
    }

    let mut inv_gain_q30 = 1i32 << 30;
    for k in (1..order).rev() {
        if a_qa[k] > A_LIMIT || a_qa[k] < -A_LIMIT {
            return 0;
        }
        let rc_q31 = -(a_qa[k] << (31 - QA));
        let rc_mult1_q30 = (1i32 << 30) - smmul(rc_q31, rc_q31);
        inv_gain_q30 = smmul(inv_gain_q30, rc_mult1_q30) << 2;
        if inv_gain_q30 < (1i32 << 30) / 10000 {
            return 0;
        }
        let mult2q = 32 - clz32(abs32(rc_mult1_q30));
        let rc_mult2 = inverse32_varq(rc_mult1_q30, (mult2q + 30) as u32);
        for n in 0..(k + 1) >> 1 {
            let tmp1 = a_qa[n];
            let tmp2 = a_qa[k - n - 1];
            let t = rshift_round64(
                sub_sat32(tmp1, rshift_round64(tmp2 as i64 * rc_q31 as i64, 31) as i32) as i64
                    * rc_mult2 as i64,
                mult2q as u32,
            );
            if t > i32::MAX as i64 || t < i32::MIN as i64 {
                return 0;
            }
            a_qa[n] = t as i32;
            let t = rshift_round64(
                sub_sat32(tmp2, rshift_round64(tmp1 as i64 * rc_q31 as i64, 31) as i32) as i64
                    * rc_mult2 as i64,
                mult2q as u32,
            );
            if t > i32::MAX as i64 || t < i32::MIN as i64 {
                return 0;
            }
            a_qa[k - n - 1] = t as i32;
        }
    }

    if a_qa[0] > A_LIMIT || a_qa[0] < -A_LIMIT {
        return 0;
    }
    let rc_q31 = -(a_qa[0] << (31 - QA));
    let rc_mult1_q30 = (1i32 << 30) - smmul(rc_q31, rc_q31);
    inv_gain_q30 = smmul(inv_gain_q30, rc_mult1_q30) << 2;
    if inv_gain_q30 < (1i32 << 30) / 10000 {
        return 0;
    }
    inv_gain_q30
}

/// `silk_NLSF2A`.
fn nlsf2a(a_q12: &mut [i16], nlsf: &[i16], d: usize) {
    const QA: u32 = 16;
    const ORDERING10: [u8; 10] = [0, 9, 6, 3, 4, 5, 8, 1, 2, 7];
    const ORDERING16: [u8; 16] = [0, 15, 8, 7, 4, 11, 12, 3, 2, 13, 10, 5, 6, 9, 14, 1];
    let ordering: &[u8] = if d == 16 { &ORDERING16 } else { &ORDERING10 };

    let mut cos_lsf_qa = [0i32; MAX_LPC_ORDER];
    for k in 0..d {
        let f_int = (nlsf[k] >> 8) as usize;
        let f_frac = nlsf[k] as i32 - ((f_int as i32) << 8);
        let cos_val = LSF_COS_TAB_FIX_Q12[f_int] as i32; // Q12
        let delta = LSF_COS_TAB_FIX_Q12[f_int + 1] as i32 - cos_val;
        cos_lsf_qa[ordering[k] as usize] = rshift_round((cos_val << 8) + delta * f_frac, 20 - QA);
    }

    let dd = d >> 1;
    let mut p = [0i32; MAX_LPC_ORDER / 2 + 1];
    let mut q = [0i32; MAX_LPC_ORDER / 2 + 1];
    nlsf2a_find_poly(&mut p, &cos_lsf_qa, dd);
    nlsf2a_find_poly(&mut q, &cos_lsf_qa[1..], dd);

    let mut a32_qa1 = [0i32; MAX_LPC_ORDER];
    for k in 0..dd {
        let ptmp = p[k + 1] + p[k];
        let qtmp = q[k + 1] - q[k];
        a32_qa1[k] = qtmp.wrapping_neg().wrapping_sub(ptmp);
        a32_qa1[d - k - 1] = qtmp.wrapping_sub(ptmp);
    }

    lpc_fit(a_q12, &mut a32_qa1, 12, QA + 1, d);

    let mut i = 0;
    while lpc_inverse_pred_gain(a_q12, d) == 0 && i < MAX_LPC_STABILIZE_ITERATIONS {
        bwexpander_32(&mut a32_qa1, d, 65536 - (2 << i));
        for k in 0..d {
            a_q12[k] = rshift_round(a32_qa1[k], QA + 1 - 12) as i16;
        }
        i += 1;
    }
}

/// `silk_decode_pitch`.
fn decode_pitch(
    lag_index: i32,
    contour_index: i32,
    pitch_lags: &mut [i32; MAX_NB_SUBFR],
    fs_khz: usize,
    nb_subfr: usize,
) {
    let (cb, cbk_size) = match (fs_khz, nb_subfr) {
        (8, 4) => (CB_LAGS_STAGE2, 11),
        (8, _) => (CB_LAGS_STAGE2_10_MS, 3),
        (_, 4) => (CB_LAGS_STAGE3, 34),
        (_, _) => (CB_LAGS_STAGE3_10_MS, 12),
    };
    let min_lag = PE_MIN_LAG_MS * fs_khz as i32;
    let max_lag = PE_MAX_LAG_MS * fs_khz as i32;
    let lag = min_lag + lag_index;
    for k in 0..nb_subfr {
        pitch_lags[k] = lag + cb[k * cbk_size + contour_index as usize] as i32;
        pitch_lags[k] = pitch_lags[k].clamp(min_lag, max_lag);
    }
}

/// `silk_decode_parameters`.
fn decode_parameters(ch: &mut ChannelState, ctrl: &mut DecoderControl, cond: u8) {
    gains_dequant(
        &mut ctrl.gains_q16,
        &ch.indices.gains_indices,
        &mut ch.last_gain_index,
        cond == CODE_CONDITIONALLY,
        ch.nb_subfr,
    );

    let mut nlsf_q15 = [0i16; MAX_LPC_ORDER];
    nlsf_decode(
        &mut nlsf_q15[..ch.lpc_order],
        &ch.indices.nlsf_indices,
        ch.nlsf_cb,
    );
    nlsf2a(
        &mut ctrl.pred_coef_q12[1][..ch.lpc_order],
        &nlsf_q15[..ch.lpc_order],
        ch.lpc_order,
    );

    if ch.first_frame_after_reset {
        ch.indices.nlsf_interp_coef_q2 = 4;
    }
    if (ch.indices.nlsf_interp_coef_q2 as i32) < 4 {
        let mut nlsf0_q15 = [0i16; MAX_LPC_ORDER];
        for i in 0..ch.lpc_order {
            nlsf0_q15[i] = (ch.prev_nlsf_q15[i] as i32
                + ((ch.indices.nlsf_interp_coef_q2 as i32
                    * (nlsf_q15[i] as i32 - ch.prev_nlsf_q15[i] as i32))
                    >> 2)) as i16;
        }
        nlsf2a(
            &mut ctrl.pred_coef_q12[0][..ch.lpc_order],
            &nlsf0_q15[..ch.lpc_order],
            ch.lpc_order,
        );
    } else {
        ctrl.pred_coef_q12[0] = ctrl.pred_coef_q12[1];
    }
    ch.prev_nlsf_q15[..ch.lpc_order].copy_from_slice(&nlsf_q15[..ch.lpc_order]);

    // After a packet loss do BWE of LPC coefs.
    if ch.loss_cnt > 0 {
        bwexpander(&mut ctrl.pred_coef_q12[0], ch.lpc_order, BWE_AFTER_LOSS_Q16);
        bwexpander(&mut ctrl.pred_coef_q12[1], ch.lpc_order, BWE_AFTER_LOSS_Q16);
    }

    if ch.indices.signal_type as i32 == TYPE_VOICED {
        decode_pitch(
            ch.indices.lag_index as i32,
            ch.indices.contour_index as i32,
            &mut ctrl.pitch_l,
            ch.fs_khz,
            ch.nb_subfr,
        );

        let cbk = LTP_VQ_Q7[ch.indices.per_index as usize];
        for k in 0..ch.nb_subfr {
            let ix = ch.indices.ltp_index[k] as usize;
            for i in 0..LTP_ORDER {
                ctrl.ltp_coef_q14[k * LTP_ORDER + i] = (cbk[ix * LTP_ORDER + i] as i16) << 7;
            }
        }
        ctrl.ltp_scale_q14 = LTP_SCALES_TABLE_Q14[ch.indices.ltp_scale_index as usize] as i32;
    } else {
        ctrl.pitch_l = [0; MAX_NB_SUBFR];
        ctrl.ltp_coef_q14 = [0; LTP_ORDER * MAX_NB_SUBFR];
        ch.indices.per_index = 0;
        ctrl.ltp_scale_q14 = 0;
    }
}

// ---------------------------------------------------------------------------
// Excitation decoding
// ---------------------------------------------------------------------------

/// `decode_split` from `shell_coder.c`.
fn decode_split(
    child: &mut [i16],
    rd: &mut RangeDecoder,
    p: i32,
    shell_table: &[u8],
    offsets: &[u8],
) {
    if p > 0 {
        child[0] = rd.decode_icdf_raw(&shell_table[offsets[p as usize] as usize..], 8) as i16;
        child[1] = (p - child[0] as i32) as i16;
    } else {
        child[0] = 0;
        child[1] = 0;
    }
}

/// `silk_shell_decoder`.
fn shell_decoder(pulses0: &mut [i16], rd: &mut RangeDecoder, pulses4: i32) {
    let mut pulses3 = [0i16; 2];
    let mut pulses2 = [0i16; 4];
    let mut pulses1 = [0i16; 8];

    decode_split(
        &mut pulses3[0..2],
        rd,
        pulses4,
        SHELL_CODE_TABLE3,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses2[0..2],
        rd,
        pulses3[0] as i32,
        SHELL_CODE_TABLE2,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses1[0..2],
        rd,
        pulses2[0] as i32,
        SHELL_CODE_TABLE1,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses0[0..2],
        rd,
        pulses1[0] as i32,
        SHELL_CODE_TABLE0,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses0[2..4],
        rd,
        pulses1[1] as i32,
        SHELL_CODE_TABLE0,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses1[2..4],
        rd,
        pulses2[1] as i32,
        SHELL_CODE_TABLE1,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses0[4..6],
        rd,
        pulses1[2] as i32,
        SHELL_CODE_TABLE0,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses0[6..8],
        rd,
        pulses1[3] as i32,
        SHELL_CODE_TABLE0,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses2[2..4],
        rd,
        pulses3[1] as i32,
        SHELL_CODE_TABLE2,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses1[4..6],
        rd,
        pulses2[2] as i32,
        SHELL_CODE_TABLE1,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses0[8..10],
        rd,
        pulses1[4] as i32,
        SHELL_CODE_TABLE0,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses0[10..12],
        rd,
        pulses1[5] as i32,
        SHELL_CODE_TABLE0,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses1[6..8],
        rd,
        pulses2[3] as i32,
        SHELL_CODE_TABLE1,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses0[12..14],
        rd,
        pulses1[6] as i32,
        SHELL_CODE_TABLE0,
        SHELL_CODE_TABLE_OFFSETS,
    );
    decode_split(
        &mut pulses0[14..16],
        rd,
        pulses1[7] as i32,
        SHELL_CODE_TABLE0,
        SHELL_CODE_TABLE_OFFSETS,
    );
}

/// `silk_decode_signs`.
fn decode_signs(
    rd: &mut RangeDecoder,
    pulses: &mut [i16],
    length: usize,
    signal_type: i32,
    quant_offset_type: i32,
    sum_pulses: &[i32],
) {
    let i = 7 * (quant_offset_type + (signal_type << 1));
    let icdf_ptr = &SIGN_ICDF[i as usize..];
    let blocks = (length + SHELL_CODEC_FRAME_LENGTH / 2) >> 4;
    for b in 0..blocks {
        let p = sum_pulses[b];
        if p > 0 {
            let icdf = [icdf_ptr[(p & 0x1f).min(6) as usize], 0];
            for j in 0..SHELL_CODEC_FRAME_LENGTH {
                let idx = b * SHELL_CODEC_FRAME_LENGTH + j;
                if pulses[idx] > 0 {
                    // silk_dec_map: (a << 1) - 1
                    let sign = (rd.decode_icdf_raw(&icdf, 8) as i32) * 2 - 1;
                    pulses[idx] = (pulses[idx] as i32 * sign) as i16;
                }
            }
        }
    }
}

/// `silk_decode_pulses`.
fn decode_pulses(
    rd: &mut RangeDecoder,
    pulses: &mut [i16],
    signal_type: i32,
    quant_offset_type: i32,
    frame_length: usize,
) {
    let rate_level_index =
        rd.decode_icdf_raw(&RATE_LEVELS_ICDF[(signal_type >> 1) as usize * 9..], 8);

    let mut iter = frame_length >> 4;
    if iter * SHELL_CODEC_FRAME_LENGTH < frame_length {
        iter += 1;
    }

    let mut sum_pulses = [0i32; MAX_NB_SHELL_BLOCKS];
    let mut n_lshifts = [0i32; MAX_NB_SHELL_BLOCKS];
    let cdf = &PULSES_PER_BLOCK_ICDF[rate_level_index * 18..];
    for i in 0..iter {
        n_lshifts[i] = 0;
        sum_pulses[i] = rd.decode_icdf_raw(cdf, 8) as i32;
        // LSB indication.
        while sum_pulses[i] == 17 {
            n_lshifts[i] += 1;
            // After ten LSBs the table is shifted to disallow 17.
            let offset = 9 * 18 + if n_lshifts[i] == 10 { 1 } else { 0 };
            sum_pulses[i] = rd.decode_icdf_raw(&PULSES_PER_BLOCK_ICDF[offset..], 8) as i32;
        }
    }

    // Shell decoding.
    for i in 0..iter {
        if sum_pulses[i] > 0 {
            shell_decoder(
                &mut pulses[i * SHELL_CODEC_FRAME_LENGTH..],
                rd,
                sum_pulses[i],
            );
        } else {
            pulses[i * SHELL_CODEC_FRAME_LENGTH..(i + 1) * SHELL_CODEC_FRAME_LENGTH].fill(0);
        }
    }

    // LSB decoding.
    for i in 0..iter {
        if n_lshifts[i] > 0 {
            let n_ls = n_lshifts[i];
            for k in 0..SHELL_CODEC_FRAME_LENGTH {
                let mut abs_q = pulses[i * SHELL_CODEC_FRAME_LENGTH + k] as i32;
                for _ in 0..n_ls {
                    abs_q <<= 1;
                    abs_q += rd.decode_icdf_raw(LSB_ICDF, 8) as i32;
                }
                pulses[i * SHELL_CODEC_FRAME_LENGTH + k] = abs_q as i16;
            }
            sum_pulses[i] |= n_ls << 5;
        }
    }

    decode_signs(
        rd,
        pulses,
        frame_length,
        signal_type,
        quant_offset_type,
        &sum_pulses,
    );
}

// ---------------------------------------------------------------------------
// LTP + LPC synthesis
// ---------------------------------------------------------------------------

/// One LPC prediction sample: `silk_SMLAWB` over `D` taps, with the state in
/// ascending time order (`state[D - 1]` is the most recent sample).
///
/// The scalar version adds every shifted product to an `i32` with wrapping
/// adds; accumulating the same terms in `i64` and truncating once gives the
/// identical value modulo 2^32, and lets LLVM keep the whole dot product in
/// registers without a per-tap compare against the runtime LPC order.
#[inline(always)]
fn lpc_pred_q10<const D: usize>(state: &[i32], a_q12: &[i16; MAX_LPC_ORDER]) -> i32 {
    let mut acc = (D >> 1) as i64;
    for j in 0..D {
        acc += ((state[D - 1 - j] as i64) * (a_q12[j] as i64)) >> 16;
    }
    acc as i32
}

/// `silk_LPC_analysis_filter`, specialized for the decoder's short filters.
/// Semantics match [`lpc_analysis_filter`]: i16 products accumulated with
/// wrapping i32 adds, then rounded and saturated.
fn lpc_analysis_filter_fast(out: &mut [i16], input: &[i16], b: &[i16], len: usize, d: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; the callers guarantee
        // `out.len() >= len`, `input.len() >= len` and `b.len() >= d`.
        unsafe { lpc_analysis_filter_neon(out, input, b, len, d) };
        return;
    }
    #[cfg(target_arch = "riscv64")]
    {
        if crate::arch::has_rvv() {
            // SAFETY: the callers guarantee `out.len() >= len`,
            // `input.len() >= len` and `b.len() >= d`.
            unsafe {
                rvv::lpc_analysis_filter_rvv(out.as_mut_ptr(), input.as_ptr(), b.as_ptr(), len, d)
            };
            return;
        }
    }
    #[allow(unreachable_code)]
    lpc_analysis_filter(out, input, b, len, d);
}

/// RVV 1.0 kernel for [`lpc_analysis_filter_fast`].
///
/// Vector-length agnostic: the output loop sets `vl` from the remaining
/// outputs each iteration, the tap loop is scalar, and the only vector
/// configurations used are `e16/m1` and `e32/m2`, both valid down to
/// VLEN=64 (VLMAX 4).  No stack buffers are involved.  All vector memory
/// accesses are e16 on i16-aligned pointers, so they stay naturally aligned.
#[cfg(target_arch = "riscv64")]
mod rvv {
    use core::arch::global_asm;

    global_asm!(
        r#"
        .option push
        .option arch, +v
        .text

        // void lpc_analysis_filter_rvv(i16 *out, const i16 *input,
        //                              const i16 *b, usize len, usize d)
        //
        // out[0..d] = 0 and for ix in d..len:
        //   pred = sum over j < d of input[ix-1-j] * b[j]   (wrapping i32)
        //   a    = (input[ix] << 12) - pred              (wrapping i32)
        //   out[ix] = sat16(((a >> 11) + 1) >> 1)
        //
        // One output vector per iteration: the d taps are accumulated with
        // vwmacc.vx into e32/m2 lanes (one lane per output sample), so the
        // per-lane arithmetic matches the scalar loop modulo 2^32 and the
        // final rounding is the reference's arithmetic-shift form, which is
        // not the same as (a + 2048) >> 12 when a + 2048 overflows.
        //
        // Clobbers: t0-t5, a5-a7, v8, v12, v16, v20, v24, vl, vtype.
        .balign 4
        .globl lpc_analysis_filter_rvv
        .hidden lpc_analysis_filter_rvv
        .type lpc_analysis_filter_rvv, @function
    lpc_analysis_filter_rvv:
        mv a5, a0
        li t1, 0
    1:  sub t0, a4, t1
        beqz t0, 2f
        vsetvli t0, t0, e16, m1, ta, ma
        vmv.v.i v8, 0
        vse16.v v8, (a5)
        slli t2, t0, 1
        add a5, a5, t2
        add t1, t1, t0
        j 1b
    2:  mv t1, a4
    3:  sub t0, a3, t1
        blez t0, 9f
        vsetvli t5, t0, e16, m1, ta, ma
        vsetvli zero, zero, e32, m2, ta, ma
        vmv.v.i v16, 0
        vsetvli zero, zero, e16, m1, ta, ma
        slli t0, t1, 1
        add a6, a1, t0
        addi a6, a6, -2
        mv a7, a2
        mv t3, a4
        srli t2, t3, 1
        beqz t2, 6f
    4:  lw t4, 0(a7)
        vle16.v v8, (a6)
        vwmacc.vx v16, t4, v8
        addi a6, a6, -2
        vle16.v v8, (a6)
        srai t4, t4, 16
        vwmacc.vx v16, t4, v8
        addi a6, a6, -2
        addi a7, a7, 4
        addi t2, t2, -1
        bnez t2, 4b
    6:  andi t3, t3, 1
        beqz t3, 7f
        lh t4, 0(a7)
        vle16.v v8, (a6)
        vwmacc.vx v16, t4, v8
    7:  slli t0, t1, 1
        add t0, a1, t0
        vle16.v v12, (t0)
        vsetvli zero, zero, e32, m2, ta, ma
        vsext.vf2 v20, v12
        vsll.vi v20, v20, 12
        vsub.vv v20, v20, v16
        vsra.vi v20, v20, 11
        vadd.vi v20, v20, 1
        vsra.vi v20, v20, 1
        vsetvli zero, zero, e16, m1, ta, ma
        vnclip.wi v24, v20, 0
        slli t0, t1, 1
        add t0, a0, t0
        vse16.v v24, (t0)
        add t1, t1, t5
        j 3b
    9:  ret
        .size lpc_analysis_filter_rvv, .-lpc_analysis_filter_rvv

        .section .note.GNU-stack,"",@progbits
        .option pop
        "#
    );

    extern "C" {
        pub fn lpc_analysis_filter_rvv(
            out: *mut i16,
            input: *const i16,
            b: *const i16,
            len: usize,
            d: usize,
        );
    }
}

/// NEON version of [`lpc_analysis_filter_fast`]: the coefficient vector is
/// reversed once, then each output is an eight-tap `vmlal_s16` dot product
/// (wrapping i32 lanes, exact) plus a scalar tail.
#[cfg(target_arch = "aarch64")]
unsafe fn lpc_analysis_filter_neon(
    out: &mut [i16],
    input: &[i16],
    b: &[i16],
    len: usize,
    d: usize,
) {
    use core::arch::aarch64::*;

    let mut b_rev = [0i16; MAX_LPC_ORDER];
    for j in 0..d {
        b_rev[j] = b[d - 1 - j];
    }

    let in_ptr = input.as_ptr();
    let out_ptr = out.as_mut_ptr();
    for ix in d..len {
        let base = in_ptr.add(ix - d);
        let mut acc = vdupq_n_s32(0);
        let mut j = 0;
        while j + 8 <= d {
            let x = vld1q_s16(base.add(j));
            let c = vld1q_s16(b_rev.as_ptr().add(j));
            acc = vmlal_s16(acc, vget_low_s16(x), vget_low_s16(c));
            acc = vmlal_s16(acc, vget_high_s16(x), vget_high_s16(c));
            j += 8;
        }
        let mut pred = vaddvq_s32(acc);
        while j < d {
            pred = pred.wrapping_add((*base.add(j) as i32) * (b_rev[j] as i32));
            j += 1;
        }
        let x = (*in_ptr.add(ix) as i32) << 12;
        *out_ptr.add(ix) = sat16(rshift_round(x.wrapping_sub(pred), 12));
    }
    for o in out[..d].iter_mut() {
        *o = 0;
    }
}

/// `silk_decode_core`.
fn decode_core(ch: &mut ChannelState, ctrl: &mut DecoderControl, xq: &mut [i16], pulses: &[i16]) {
    let frame_length = ch.frame_length;
    let subfr_length = ch.subfr_length;
    let lpc_order = ch.lpc_order;
    let nb_subfr = ch.nb_subfr;
    let ltp_mem_length = ch.ltp_mem_length;

    let offset_q10 = QUANTIZATION_OFFSETS_Q10
        [(ch.indices.signal_type >> 1) as usize * 2 + ch.indices.quant_offset_type as usize]
        as i32;
    let nlsf_interpolation_flag = ch.indices.nlsf_interp_coef_q2 < 4;

    // Decode excitation.
    let mut rand_seed = ch.indices.seed as i32;
    for i in 0..frame_length {
        rand_seed = rand(rand_seed);
        let mut exc = (pulses[i] as i32) << 14;
        if exc > 0 {
            exc -= QUANT_LEVEL_ADJUST_Q10 << 4;
        } else if exc < 0 {
            exc += QUANT_LEVEL_ADJUST_Q10 << 4;
        }
        exc += offset_q10 << 4;
        if rand_seed < 0 {
            exc = -exc;
        }
        ch.exc_q14[i] = exc;
        rand_seed = rand_seed.wrapping_add(pulses[i] as i32);
    }

    let mut slpc_q14 = [0i32; MAX_LPC_ORDER + MAX_SUB_FRAME_LENGTH];
    slpc_q14[..MAX_LPC_ORDER].copy_from_slice(&ch.slpc_q14_buf);

    let mut s_ltp = [0i16; MAX_FRAME_LENGTH];
    let mut s_ltp_q15 = [0i32; MAX_FRAME_LENGTH + MAX_FRAME_LENGTH];
    let mut res_q14 = [0i32; MAX_SUB_FRAME_LENGTH];

    let mut s_ltp_buf_idx = ltp_mem_length;

    for k in 0..nb_subfr {
        let mut signal_type = ch.indices.signal_type as i32;

        // Avoid abrupt transition from voiced PLC to unvoiced normal decoding.
        if ch.loss_cnt != 0
            && ch.prev_signal_type == TYPE_VOICED
            && signal_type != TYPE_VOICED
            && k < MAX_NB_SUBFR / 2
        {
            ctrl.ltp_coef_q14[k * LTP_ORDER..(k + 1) * LTP_ORDER].fill(0);
            ctrl.ltp_coef_q14[k * LTP_ORDER + LTP_ORDER / 2] = 4096; // 0.25 in Q14
            signal_type = TYPE_VOICED;
            ctrl.pitch_l[k] = ch.lag_prev;
        }

        let a_q12 = &ctrl.pred_coef_q12[k >> 1];
        let b_q14 = &ctrl.ltp_coef_q14[k * LTP_ORDER..];

        let gain_q10 = ctrl.gains_q16[k] >> 6;
        let mut inv_gain_q31 = inverse32_varq(ctrl.gains_q16[k], 47);

        // Gain adjustment factor.
        let gain_adj_q16 = if ctrl.gains_q16[k] != ch.prev_gain_q16 {
            let adj = div32_varq(ch.prev_gain_q16, ctrl.gains_q16[k], 16);
            for s in slpc_q14[..MAX_LPC_ORDER].iter_mut() {
                *s = smulww(adj, *s);
            }
            adj
        } else {
            1 << 16
        };
        ch.prev_gain_q16 = ctrl.gains_q16[k];

        let pexc = k * subfr_length;
        if signal_type == TYPE_VOICED {
            let lag = ctrl.pitch_l[k] as usize;

            // Re-whitening.
            if k == 0 || (k == 2 && nlsf_interpolation_flag) {
                let start_idx = ltp_mem_length - lag - lpc_order - LTP_ORDER / 2;

                if k == 2 {
                    ch.out_buf[ltp_mem_length..ltp_mem_length + 2 * subfr_length]
                        .copy_from_slice(&xq[..2 * subfr_length]);
                }

                lpc_analysis_filter_fast(
                    &mut s_ltp[start_idx..],
                    &ch.out_buf[start_idx + k * subfr_length..],
                    a_q12,
                    ltp_mem_length - start_idx,
                    lpc_order,
                );

                // After rewhitening the LTP state is unscaled.
                if k == 0 {
                    inv_gain_q31 = smulwb(inv_gain_q31, ctrl.ltp_scale_q14) << 2;
                }
                for i in 0..lag + LTP_ORDER / 2 {
                    s_ltp_q15[s_ltp_buf_idx - i - 1] =
                        smulwb(inv_gain_q31, s_ltp[ltp_mem_length - i - 1] as i32);
                }
            } else if gain_adj_q16 != 1 << 16 {
                for i in 0..lag + LTP_ORDER / 2 {
                    s_ltp_q15[s_ltp_buf_idx - i - 1] =
                        smulww(gain_adj_q16, s_ltp_q15[s_ltp_buf_idx - i - 1]);
                }
            }

            // Long-term prediction.
            let mut pred_lag = s_ltp_buf_idx - lag + LTP_ORDER / 2;
            for i in 0..subfr_length {
                let mut ltp_pred_q13 = 2i32;
                for t in 0..LTP_ORDER {
                    ltp_pred_q13 = smlawb(ltp_pred_q13, s_ltp_q15[pred_lag - t], b_q14[t] as i32);
                }
                pred_lag += 1;

                res_q14[i] = add_lshift32(ch.exc_q14[pexc + i], ltp_pred_q13, 1);
                s_ltp_q15[s_ltp_buf_idx] = res_q14[i] << 1;
                s_ltp_buf_idx += 1;
            }
        } else {
            res_q14[..subfr_length].copy_from_slice(&ch.exc_q14[pexc..pexc + subfr_length]);
        }

        for i in 0..subfr_length {
            let end = MAX_LPC_ORDER + i;
            let lpc_pred_q10 = if lpc_order == MAX_LPC_ORDER {
                lpc_pred_q10::<MAX_LPC_ORDER>(&slpc_q14[end - MAX_LPC_ORDER..end], a_q12)
            } else {
                lpc_pred_q10::<MIN_LPC_ORDER>(&slpc_q14[end - MIN_LPC_ORDER..end], a_q12)
            };
            slpc_q14[end] = add_sat32(res_q14[i], lshift_sat32(lpc_pred_q10, 4));
            xq[k * subfr_length + i] = sat16(rshift_round(smulww(slpc_q14[end], gain_q10), 8));
        }

        // Update the LPC filter state.
        slpc_q14.copy_within(subfr_length..subfr_length + MAX_LPC_ORDER, 0);
    }

    ch.slpc_q14_buf.copy_from_slice(&slpc_q14[..MAX_LPC_ORDER]);
}

// ---------------------------------------------------------------------------
// Packet loss concealment and comfort noise (silk/PLC.c, silk/CNG.c)
// ---------------------------------------------------------------------------

impl ChannelState {
    /// `silk_PLC`: update the concealment state or generate a concealed frame.
    fn plc(
        &mut self,
        ctrl: &mut DecoderControl,
        frame: &mut [i16],
        lost: bool,
        dred: Option<&mut DredPlc>,
        deep_plc: bool,
    ) {
        if self.fs_khz != self.plc.fs_khz {
            self.plc.reset(self.frame_length);
            self.plc.fs_khz = self.fs_khz;
        }
        if lost {
            self.plc_conceal(ctrl, frame, dred, deep_plc);
            self.loss_cnt += 1;
        } else {
            self.plc_update(ctrl);
            if let Some(plc) = dred {
                if self.fs_khz == 16 {
                    let sub = self.subfr_length;
                    for k in (0..self.nb_subfr).step_by(2) {
                        let _ = plc.update(&frame[k * sub..k * sub + 2 * sub]);
                    }
                }
            }
        }
    }

    /// `silk_PLC_update`: save the parameters used if the next frame is lost.
    fn plc_update(&mut self, ctrl: &DecoderControl) {
        self.prev_signal_type = self.indices.signal_type as i32;
        let mut ltp_gain_q14 = 0i32;
        if self.indices.signal_type as i32 == TYPE_VOICED {
            // Find the parameters for the last subframe which contains a
            // pitch pulse.
            let last_lag = ctrl.pitch_l[self.nb_subfr - 1] as usize;
            let mut j = 0usize;
            while j * self.subfr_length < last_lag {
                if j == self.nb_subfr {
                    break;
                }
                let mut temp_ltp_gain_q14 = 0i32;
                for i in 0..LTP_ORDER {
                    temp_ltp_gain_q14 +=
                        ctrl.ltp_coef_q14[(self.nb_subfr - 1 - j) * LTP_ORDER + i] as i32;
                }
                if temp_ltp_gain_q14 > ltp_gain_q14 {
                    ltp_gain_q14 = temp_ltp_gain_q14;
                    self.plc.ltp_coef_q14.copy_from_slice(
                        &ctrl.ltp_coef_q14[(self.nb_subfr - 1 - j) * LTP_ORDER..][..LTP_ORDER],
                    );
                    self.plc.pitch_l_q8 = ctrl.pitch_l[self.nb_subfr - 1 - j] << 8;
                }
                j += 1;
            }

            self.plc.ltp_coef_q14 = [0; LTP_ORDER];
            self.plc.ltp_coef_q14[LTP_ORDER / 2] = ltp_gain_q14 as i16;

            // Limit LT coefs.
            if ltp_gain_q14 < V_PITCH_GAIN_START_MIN_Q14 {
                let scale_q10 = (V_PITCH_GAIN_START_MIN_Q14 << 10) / ltp_gain_q14.max(1);
                for c in self.plc.ltp_coef_q14.iter_mut() {
                    *c = (smulbb(*c as i32, scale_q10) >> 10) as i16;
                }
            } else if ltp_gain_q14 > V_PITCH_GAIN_START_MAX_Q14 {
                let scale_q14 = (V_PITCH_GAIN_START_MAX_Q14 << 14) / ltp_gain_q14.max(1);
                for c in self.plc.ltp_coef_q14.iter_mut() {
                    *c = (smulbb(*c as i32, scale_q14) >> 14) as i16;
                }
            }
        } else {
            self.plc.pitch_l_q8 = smulbb(self.fs_khz as i32, 18) << 8;
            self.plc.ltp_coef_q14 = [0; LTP_ORDER];
        }

        // Save LPC coefficients.
        self.plc.prev_lpc_q12[..self.lpc_order]
            .copy_from_slice(&ctrl.pred_coef_q12[1][..self.lpc_order]);
        self.plc.prev_ltp_scale_q14 = ctrl.ltp_scale_q14 as i16;

        // Save last two gains.
        self.plc.prev_gain_q16 = [
            ctrl.gains_q16[self.nb_subfr - 2],
            ctrl.gains_q16[self.nb_subfr - 1],
        ];

        self.plc.subfr_length = self.subfr_length;
        self.plc.nb_subfr = self.nb_subfr;
    }

    /// `silk_PLC_conceal`: generate a concealed frame in `frame`.
    fn plc_conceal(
        &mut self,
        ctrl: &mut DecoderControl,
        frame: &mut [i16],
        mut dred: Option<&mut DredPlc>,
        deep_plc: bool,
    ) {
        let frame_length = self.frame_length;
        let subfr_length = self.subfr_length;
        let nb_subfr = self.nb_subfr;
        let ltp_mem_length = self.ltp_mem_length;
        let lpc_order = self.lpc_order;

        let prev_gain_q10 = [
            self.plc.prev_gain_q16[0] >> 6,
            self.plc.prev_gain_q16[1] >> 6,
        ];

        if self.first_frame_after_reset {
            self.plc.prev_lpc_q12 = [0; MAX_LPC_ORDER];
        }

        // silk_PLC_energy: find the random noise component.
        let mut exc_buf = [0i16; 2 * MAX_SUB_FRAME_LENGTH];
        for k in 0..2 {
            for i in 0..subfr_length {
                exc_buf[k * subfr_length + i] = sat16(
                    smulww(
                        self.exc_q14[i + (k + nb_subfr - 2) * subfr_length],
                        prev_gain_q10[k],
                    ) >> 8,
                );
            }
        }
        let (energy1, shift1) = sum_sqr_shift(&exc_buf[..subfr_length]);
        let (energy2, shift2) = sum_sqr_shift(&exc_buf[subfr_length..2 * subfr_length]);

        // Use the subframe with lowest energy as random noise generator.
        let rand_offset = if (energy1 >> shift2) < (energy2 >> shift1) {
            ((self.plc.nb_subfr - 1) * self.plc.subfr_length).saturating_sub(RAND_BUF_SIZE)
        } else {
            (self.plc.nb_subfr * self.plc.subfr_length).saturating_sub(RAND_BUF_SIZE)
        };

        // Set up gain to random noise component.
        let mut b_q14 = self.plc.ltp_coef_q14;
        let mut rand_scale_q14 = self.plc.rand_scale_q14;

        // Set up attenuation gains.
        let att_idx = (NB_ATT - 1).min(self.loss_cnt.max(0) as usize);
        let harm_gain_q15 = HARM_ATT_Q15[att_idx];
        let mut rand_gain_q15 = if self.prev_signal_type == TYPE_VOICED {
            PLC_RAND_ATTENUATE_V_Q15[att_idx]
        } else {
            PLC_RAND_ATTENUATE_UV_Q15[att_idx]
        };

        // LPC concealment. Apply BWE to previous LPC.
        bwexpander(&mut self.plc.prev_lpc_q12, lpc_order, BWE_COEF_Q16);

        let mut a_q12 = [0i16; MAX_LPC_ORDER];
        a_q12[..lpc_order].copy_from_slice(&self.plc.prev_lpc_q12[..lpc_order]);

        // First lost frame.
        if self.loss_cnt == 0 {
            rand_scale_q14 = 1 << 14;

            if self.prev_signal_type == TYPE_VOICED {
                // Reduce random noise gain for voiced frames.
                for i in 0..LTP_ORDER {
                    rand_scale_q14 -= b_q14[i];
                }
                rand_scale_q14 = rand_scale_q14.max(3277); // 0.2
                rand_scale_q14 = (smulbb(rand_scale_q14 as i32, self.plc.prev_ltp_scale_q14 as i32)
                    >> 14) as i16;
            } else {
                // Reduce random noise for unvoiced frames with high LPC gain.
                let inv_gain_q30 = lpc_inverse_pred_gain(&self.plc.prev_lpc_q12, lpc_order);
                let mut down_scale_q30 =
                    ((1i32 << 30) >> LOG2_INV_LPC_GAIN_HIGH_THRES).min(inv_gain_q30);
                down_scale_q30 = ((1i32 << 30) >> LOG2_INV_LPC_GAIN_LOW_THRES).max(down_scale_q30);
                down_scale_q30 <<= LOG2_INV_LPC_GAIN_HIGH_THRES;
                rand_gain_q15 = smulwb(down_scale_q30, rand_gain_q15) >> 14;
            }
        }

        let mut rand_seed = self.plc.rand_seed;
        let mut lag = rshift_round(self.plc.pitch_l_q8, 8);
        let mut s_ltp_buf_idx = ltp_mem_length;

        // Rewhiten LTP state.
        //
        // The reference asserts that `idx > 0`; it can only be violated when
        // concealing before any successfully decoded frame, where libopus
        // itself would index out of bounds.  Clamp instead of panicking.
        let idx = (ltp_mem_length as i32 - lag - lpc_order as i32 - (LTP_ORDER / 2) as i32).max(0)
            as usize;
        let mut s_ltp = [0i16; MAX_FRAME_LENGTH];
        lpc_analysis_filter_fast(
            &mut s_ltp[idx..],
            &self.out_buf[idx..],
            &a_q12,
            ltp_mem_length - idx,
            lpc_order,
        );

        // Scale LTP state.
        let mut inv_gain_q30 = inverse32_varq(self.plc.prev_gain_q16[1], 46);
        inv_gain_q30 = inv_gain_q30.min(INT32_MAX >> 1);
        let mut s_ltp_q14 = [0i32; MAX_FRAME_LENGTH + MAX_FRAME_LENGTH];
        for i in idx + lpc_order..ltp_mem_length {
            s_ltp_q14[i] = smulwb(inv_gain_q30, s_ltp[i] as i32);
        }

        // LTP synthesis filtering.
        for _k in 0..nb_subfr {
            let mut pred_lag = s_ltp_buf_idx - lag as usize + LTP_ORDER / 2;
            for _i in 0..subfr_length {
                // Avoids introducing a bias because silk_SMLAWB() always
                // rounds to -inf.
                let mut ltp_pred_q12 = 2i32;
                for t in 0..LTP_ORDER {
                    ltp_pred_q12 = smlawb(
                        ltp_pred_q12,
                        s_ltp_q14[pred_lag.saturating_sub(t)],
                        b_q14[t] as i32,
                    );
                }
                pred_lag += 1;

                // Generate LPC excitation.
                rand_seed = rand(rand_seed);
                let r_idx = ((rand_seed >> 25) & RAND_BUF_MASK) as usize;
                s_ltp_q14[s_ltp_buf_idx] = lshift32(
                    smlawb(
                        ltp_pred_q12,
                        self.exc_q14[rand_offset + r_idx],
                        rand_scale_q14 as i32,
                    ),
                    2,
                );
                s_ltp_buf_idx += 1;
            }

            // Gradually reduce LTP gain.
            for j in 0..LTP_ORDER {
                b_q14[j] = (smulbb(harm_gain_q15, b_q14[j] as i32) >> 15) as i16;
            }
            // Gradually reduce excitation gain.
            rand_scale_q14 = (smulbb(rand_scale_q14 as i32, rand_gain_q15) >> 15) as i16;

            // Slowly increase pitch lag.
            self.plc.pitch_l_q8 = smlawb(
                self.plc.pitch_l_q8,
                self.plc.pitch_l_q8,
                PITCH_DRIFT_FAC_Q16,
            );
            self.plc.pitch_l_q8 = self
                .plc
                .pitch_l_q8
                .min((MAX_PITCH_LAG_MS * self.fs_khz as i32) << 8);
            lag = rshift_round(self.plc.pitch_l_q8, 8);
        }

        // LPC synthesis filtering.
        let s_lpc_base = ltp_mem_length - MAX_LPC_ORDER;
        s_ltp_q14[s_lpc_base..s_lpc_base + MAX_LPC_ORDER].copy_from_slice(&self.slpc_q14_buf);
        for i in 0..frame_length {
            // Avoids introducing a bias because silk_SMLAWB() always rounds
            // to -inf.
            let mut lpc_pred_q10 = (lpc_order >> 1) as i32;
            for j in 0..lpc_order {
                lpc_pred_q10 = smlawb(
                    lpc_pred_q10,
                    s_ltp_q14[s_lpc_base + MAX_LPC_ORDER + i - 1 - j],
                    a_q12[j] as i32,
                );
            }

            // Add prediction to LPC excitation.
            s_ltp_q14[s_lpc_base + MAX_LPC_ORDER + i] = add_sat32(
                s_ltp_q14[s_lpc_base + MAX_LPC_ORDER + i],
                lshift_sat32(lpc_pred_q10, 4),
            );

            // Scale with gain.
            frame[i] = sat16(rshift_round(
                smulww(s_ltp_q14[s_lpc_base + MAX_LPC_ORDER + i], prev_gain_q10[1]),
                8,
            ));
        }

        // Deep PLC: the reference replaces the concealed frame with the
        // LPCNet output when DRED features are queued (or deep PLC is
        // enabled), and keeps the network primed with the regular PLC output
        // otherwise.  Only channel 0 drives the engine.
        if let Some(plc) = dred.as_deref_mut() {
            if self.fs_khz == 16 {
                if deep_plc || plc.has_pending_fec() {
                    let mut k = 0;
                    while k < nb_subfr {
                        let pcm = plc.conceal_frame();
                        frame[k * subfr_length..k * subfr_length + DRED_FRAME_SIZE]
                            .copy_from_slice(&pcm);
                        k += 2;
                    }
                    for i in 0..frame_length {
                        s_ltp_q14[s_lpc_base + MAX_LPC_ORDER + i] =
                            (0.5 + frame[i] as f32 * (1 << 24) as f32 / prev_gain_q10[1] as f32)
                                .floor() as i32;
                    }
                } else {
                    for k in (0..nb_subfr).step_by(2) {
                        let _ = plc
                            .update(&frame[k * subfr_length..k * subfr_length + 2 * subfr_length]);
                    }
                }
            }
        }

        // Save LPC state.
        self.slpc_q14_buf.copy_from_slice(
            &s_ltp_q14[s_lpc_base + frame_length..s_lpc_base + frame_length + MAX_LPC_ORDER],
        );

        // Update states.
        self.plc.rand_seed = rand_seed;
        self.plc.rand_scale_q14 = rand_scale_q14;
        // `B_Q14` points into the PLC state in the reference: the per-subframe
        // attenuation above persists across concealed frames.
        self.plc.ltp_coef_q14 = b_q14;
        for p in ctrl.pitch_l.iter_mut() {
            *p = lag;
        }
    }

    /// `silk_CNG`: update the comfort noise estimate and add it to lost frames.
    fn cng(&mut self, ctrl: &DecoderControl, frame: &mut [i16], length: usize) {
        if self.fs_khz != self.cng.fs_khz {
            self.cng.reset(self.lpc_order);
            self.cng.fs_khz = self.fs_khz;
        }

        if self.loss_cnt == 0 && self.prev_signal_type == TYPE_NO_VOICE_ACTIVITY {
            // Smoothing of LSF's.
            for i in 0..self.lpc_order {
                self.cng.smth_nlsf_q15[i] = (self.cng.smth_nlsf_q15[i] as i32
                    + smulwb(
                        self.prev_nlsf_q15[i] as i32 - self.cng.smth_nlsf_q15[i] as i32,
                        CNG_NLSF_SMTH_Q16,
                    )) as i16;
            }

            // Find the subframe with the highest gain.
            let mut max_gain_q16 = 0i32;
            let mut subfr = 0usize;
            for i in 0..self.nb_subfr {
                if ctrl.gains_q16[i] > max_gain_q16 {
                    max_gain_q16 = ctrl.gains_q16[i];
                    subfr = i;
                }
            }

            // Update CNG excitation buffer with excitation from this subframe.
            let sub = self.subfr_length;
            self.cng
                .exc_buf_q14
                .copy_within(0..(self.nb_subfr - 1) * sub, sub);
            self.cng.exc_buf_q14[..sub]
                .copy_from_slice(&self.exc_q14[subfr * sub..subfr * sub + sub]);

            // Smooth gains.
            for i in 0..self.nb_subfr {
                self.cng.smth_gain_q16 += smulwb(
                    ctrl.gains_q16[i] - self.cng.smth_gain_q16,
                    CNG_GAIN_SMTH_Q16,
                );
                // If the smoothed gain is 3 dB above this subframe's gain,
                // use this subframe's gain to adapt faster.
                if smulww(self.cng.smth_gain_q16, CNG_GAIN_SMTH_THRESHOLD_Q16) > ctrl.gains_q16[i] {
                    self.cng.smth_gain_q16 = ctrl.gains_q16[i];
                }
            }
        }

        if self.loss_cnt > 0 {
            let mut gain_q16 = smulww(self.plc.rand_scale_q14 as i32, self.plc.prev_gain_q16[1]);
            if gain_q16 >= (1 << 21) || self.cng.smth_gain_q16 > (1 << 23) {
                gain_q16 = smultt(gain_q16, gain_q16);
                gain_q16 = sub_lshift32(
                    smultt(self.cng.smth_gain_q16, self.cng.smth_gain_q16),
                    gain_q16,
                    5,
                );
                gain_q16 = lshift32(sqrt_approx(gain_q16), 16);
            } else {
                gain_q16 = smulww(gain_q16, gain_q16);
                gain_q16 = sub_lshift32(
                    smulww(self.cng.smth_gain_q16, self.cng.smth_gain_q16),
                    gain_q16,
                    5,
                );
                gain_q16 = lshift32(sqrt_approx(gain_q16), 8);
            }
            let gain_q10 = gain_q16 >> 6;

            // Generate CNG excitation.
            let mut exc_mask = CNG_BUF_MASK_MAX;
            while exc_mask > length as i32 {
                exc_mask >>= 1;
            }
            let mut seed = self.cng.rand_seed;
            let mut cng_sig_q14 = [0i32; MAX_FRAME_LENGTH + MAX_LPC_ORDER];
            for i in 0..length {
                seed = rand(seed);
                let idx = ((seed >> 24) & exc_mask) as usize;
                cng_sig_q14[MAX_LPC_ORDER + i] = self.cng.exc_buf_q14[idx];
            }
            self.cng.rand_seed = seed;

            // Convert CNG NLSF to filter representation.
            let mut a_q12 = [0i16; MAX_LPC_ORDER];
            nlsf2a(
                &mut a_q12[..self.lpc_order],
                &self.cng.smth_nlsf_q15[..self.lpc_order],
                self.lpc_order,
            );

            // Generate CNG signal by synthesis filtering.
            cng_sig_q14[..MAX_LPC_ORDER].copy_from_slice(&self.cng.synth_state);
            for i in 0..length {
                // Avoids introducing a bias because silk_SMLAWB() always
                // rounds to -inf.
                let mut lpc_pred_q10 = (self.lpc_order >> 1) as i32;
                for j in 0..self.lpc_order {
                    lpc_pred_q10 = smlawb(
                        lpc_pred_q10,
                        cng_sig_q14[MAX_LPC_ORDER + i - 1 - j],
                        a_q12[j] as i32,
                    );
                }

                // Update states.
                cng_sig_q14[MAX_LPC_ORDER + i] = add_sat32(
                    cng_sig_q14[MAX_LPC_ORDER + i],
                    lshift_sat32(lpc_pred_q10, 4),
                );

                // Scale with gain and add to the input signal.
                frame[i] = add_sat16(
                    frame[i],
                    sat16(rshift_round(
                        smulww(cng_sig_q14[MAX_LPC_ORDER + i], gain_q10),
                        8,
                    )),
                );
            }
            self.cng
                .synth_state
                .copy_from_slice(&cng_sig_q14[length..length + MAX_LPC_ORDER]);
        } else {
            for s in self.cng.synth_state[..self.lpc_order].iter_mut() {
                *s = 0;
            }
        }
    }

    /// `silk_PLC_glue_frames`: fade concealed frames into a recovered one.
    fn plc_glue_frames(&mut self, frame: &mut [i16], length: usize) {
        if self.loss_cnt > 0 {
            let (energy, shift) = sum_sqr_shift(&frame[..length]);
            self.plc.conc_energy = energy;
            self.plc.conc_energy_shift = shift;
            self.plc.last_frame_lost = true;
        } else {
            if self.plc.last_frame_lost {
                // Calculate residual in decoded signal if last frame was lost.
                let (mut energy, energy_shift) = sum_sqr_shift(&frame[..length]);

                // Normalize energies.
                if energy_shift > self.plc.conc_energy_shift {
                    self.plc.conc_energy >>= energy_shift - self.plc.conc_energy_shift;
                } else if energy_shift < self.plc.conc_energy_shift {
                    energy >>= self.plc.conc_energy_shift - energy_shift;
                }

                // Fade in the energy difference.
                if energy > self.plc.conc_energy {
                    let mut lz = clz32(self.plc.conc_energy);
                    lz -= 1;
                    self.plc.conc_energy = lshift32(self.plc.conc_energy, lz as u32);
                    energy >>= (24 - lz).max(0) as u32;

                    let frac_q24 = self.plc.conc_energy / energy.max(1);
                    let mut gain_q16 = lshift32(sqrt_approx(frac_q24), 4);
                    let mut slope_q16 = ((1i32 << 16) - gain_q16) / length as i32;
                    // Make slope 4x steeper to avoid missing onsets after DTX.
                    slope_q16 = lshift32(slope_q16, 2);
                    for f in frame[..length].iter_mut() {
                        // The spec limits the scaled sample (libopus wraps it
                        // because the gain can be slightly above 1).
                        *f = sat16(smulwb(gain_q16, *f as i32));
                        gain_q16 += slope_q16;
                        if gain_q16 > (1i32 << 16) {
                            break;
                        }
                    }
                }
            }
            self.plc.last_frame_lost = false;
        }
    }
}

// ---------------------------------------------------------------------------
// Stereo
// ---------------------------------------------------------------------------

/// `silk_stereo_decode_pred`.
fn stereo_decode_pred(rd: &mut RangeDecoder, pred_q13: &mut [i32; 2]) {
    let n = rd.decode_icdf_raw(STEREO_PRED_JOINT_ICDF, 8) as i32;
    let mut ix = [[0i32; 3]; 2];
    ix[0][2] = n / 5;
    ix[1][2] = n - 5 * ix[0][2];
    for row in ix.iter_mut() {
        row[0] = rd.decode_icdf_raw(UNIFORM3_ICDF, 8) as i32;
        row[1] = rd.decode_icdf_raw(UNIFORM5_ICDF, 8) as i32;
    }
    for n in 0..2 {
        ix[n][0] += 3 * ix[n][2];
        let low_q13 = STEREO_PRED_QUANT_Q13[ix[n][0] as usize] as i32;
        let step_q13 = smulwb(
            STEREO_PRED_QUANT_Q13[ix[n][0] as usize + 1] as i32 - low_q13,
            6554, // SILK_FIX_CONST(0.5 / STEREO_QUANT_SUB_STEPS, 16)
        );
        pred_q13[n] = smlabb(low_q13, step_q13, 2 * ix[n][1] + 1);
    }
    pred_q13[0] -= pred_q13[1];
}

/// `silk_stereo_decode_mid_only`.
fn stereo_decode_mid_only(rd: &mut RangeDecoder) -> bool {
    rd.decode_icdf_raw(STEREO_ONLY_CODE_MID_ICDF, 8) != 0
}

/// `silk_stereo_MS_to_LR`.
fn stereo_ms_to_lr(
    state: &mut StereoState,
    x1: &mut [i16],
    x2: &mut [i16],
    pred_q13: &[i32; 2],
    fs_khz: usize,
    frame_length: usize,
) {
    // Buffering.
    x1[0] = state.mid[0];
    x1[1] = state.mid[1];
    x2[0] = state.side[0];
    x2[1] = state.side[1];
    state.mid = [x1[frame_length], x1[frame_length + 1]];
    state.side = [x2[frame_length], x2[frame_length + 1]];

    // Interpolate predictors and add prediction to the side channel.
    let mut pred0_q13 = state.pred_prev_q13[0] as i32;
    let mut pred1_q13 = state.pred_prev_q13[1] as i32;
    let denom_q16 = (1i32 << 16) / (STEREO_INTERP_LEN_MS * fs_khz) as i32;
    let delta0_q13 = rshift_round(
        smulbb(pred_q13[0] - state.pred_prev_q13[0] as i32, denom_q16),
        16,
    );
    let delta1_q13 = rshift_round(
        smulbb(pred_q13[1] - state.pred_prev_q13[1] as i32, denom_q16),
        16,
    );
    for n in 0..STEREO_INTERP_LEN_MS * fs_khz {
        pred0_q13 += delta0_q13;
        pred1_q13 += delta1_q13;
        let mut sum = (x1[n] as i32 + x1[n + 2] as i32 + ((x1[n + 1] as i32) << 1)) << 9; // Q11
        sum = smlawb((x2[n + 1] as i32) << 8, sum, pred0_q13); // Q8
        sum = smlawb(sum, (x1[n + 1] as i32) << 11, pred1_q13); // Q8
        x2[n + 1] = sat16(rshift_round(sum, 8));
    }
    pred0_q13 = pred_q13[0];
    pred1_q13 = pred_q13[1];
    for n in STEREO_INTERP_LEN_MS * fs_khz..frame_length {
        let mut sum = (x1[n] as i32 + x1[n + 2] as i32 + ((x1[n + 1] as i32) << 1)) << 9; // Q11
        sum = smlawb((x2[n + 1] as i32) << 8, sum, pred0_q13); // Q8
        sum = smlawb(sum, (x1[n + 1] as i32) << 11, pred1_q13); // Q8
        x2[n + 1] = sat16(rshift_round(sum, 8));
    }
    state.pred_prev_q13 = [pred_q13[0] as i16, pred_q13[1] as i16];

    // Convert to left/right signals.
    for n in 0..frame_length {
        let sum = x1[n + 1] as i32 + x2[n + 1] as i32;
        let diff = x1[n + 1] as i32 - x2[n + 1] as i32;
        x1[n + 1] = sat16(sum);
        x2[n + 1] = sat16(diff);
    }
}

// ---------------------------------------------------------------------------
// Range related
// ---------------------------------------------------------------------------

impl ChannelState {
    fn pitch_lag_low_bits_icdf(&self) -> &'static [u8] {
        match self.fs_khz {
            8 => UNIFORM4_ICDF,
            12 => UNIFORM6_ICDF,
            _ => UNIFORM8_ICDF,
        }
    }

    fn pitch_contour_icdf(&self) -> &'static [u8] {
        match (self.fs_khz == 8, self.nb_subfr == MAX_NB_SUBFR) {
            (true, true) => PITCH_CONTOUR_NB_ICDF,
            (true, false) => PITCH_CONTOUR_10_MS_NB_ICDF,
            (false, true) => PITCH_CONTOUR_ICDF,
            (false, false) => PITCH_CONTOUR_10_MS_ICDF,
        }
    }
}

#[cfg(test)]
mod rate_tests {
    use super::*;
    /// The 2x upsampling path must consume exactly `inLen - Fs_in_kHz` input
    /// samples in its second call (the resampler's input delay is held back
    /// for the next call).  Expected values were produced by libopus's
    /// `silk_resampler` with `silk_resampler_init(8 kHz -> 16 kHz)`.
    #[test]
    fn up2_resampler_matches_reference() {
        let mut rs = ResamplerState::default();
        rs.init(8000, 16000);
        let input: Vec<i16> = (0..64)
            .map(|k| (((k as u32).wrapping_mul(2654435761) >> 13) & 0x3fff) as i16 - 8192)
            .collect();
        let expected0: [i16; 64] = [
            0, 0, 0, 0, -30, -286, -1255, -3251, -5181, -4383, 416, 5640, 5304, -1216, -7026,
            -6406, -2079, 603, 2243, 5473, 6853, 1857, -5071, -5590, -421, 3136, 4090, 6629, 8585,
            4149, -3329, -4821, -1206, -1540, -5903, -4511, 4405, 9937, 5392, -2239, -4359, -2258,
            -1009, 103, 4278, 9018, 8310, 1933, -3327, -3129, -1369, -3163, -5969, -3325, 4281,
            8744, 5303, -1415, -4468, -3143, -1106, 666, 4173, 8353,
        ];
        let expected1: [i16; 64] = [
            8210, 2309, -3430, -3636, -1469, -2921, -6071, -3718, 4179, 8888, 5201, -1726, -4570,
            -3068, -1207, 415, 4071, 8377, 8108, 2099, -3532, -3646, -1571, -3100, -6172, -3754,
            4077, 8730, 5099, -1781, -4672, -3210, -1309, 347, 3970, 8248, 8006, 2021, -3634,
            -3769, -1673, -3184, -6274, -3870, 3976, 8641, 4997, -1894, -4774, -3303, -1411, 237,
            3868, 8152, 7905, 1915, -3736, -3866, -1775, -3290, -6376, -3969, 3874, 8537,
        ];
        for (i, expected) in [expected0, expected1].iter().enumerate() {
            let mut out = [0i16; 256];
            rs.resample(&mut out, &input[i * 32..], 32);
            assert_eq!(&out[..64], expected, "call {i}");
        }
    }
}

#[cfg(all(test, target_arch = "riscv64"))]
mod rvv_tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn lcg(seed: &mut u32) -> i16 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 16) as i16
    }

    /// Every length, including tails that are not a multiple of the lane
    /// count, must match the scalar filter bit for bit.
    #[test]
    fn lpc_analysis_filter_matches_scalar() {
        let mut seed = 0xdead_beefu32;
        for &d in &[1usize, 2, 3, 10, 11, 15, 16] {
            for len in 0..=300usize {
                let input: Vec<i16> = (0..len).map(|_| lcg(&mut seed)).collect();
                let b: Vec<i16> = (0..d).map(|_| lcg(&mut seed)).collect();
                let cap = len.max(d);
                let mut got = vec![0i16; cap];
                let mut want = vec![0i16; cap];
                unsafe {
                    rvv::lpc_analysis_filter_rvv(
                        got.as_mut_ptr(),
                        input.as_ptr(),
                        b.as_ptr(),
                        len,
                        d,
                    );
                }
                lpc_analysis_filter(&mut want, &input, &b, len, d);
                assert_eq!(got, want, "d={d} len={len}");
            }
        }
        // Extremes exercise the wrapping accumulation and saturation.
        let d = 16;
        let input: Vec<i16> = (0..64)
            .map(|i| if i % 2 == 0 { i16::MIN } else { i16::MAX })
            .collect();
        let b: Vec<i16> = (0..d)
            .map(|i| if i % 2 == 0 { i16::MAX } else { i16::MIN })
            .collect();
        let mut got = vec![0i16; 64];
        let mut want = vec![0i16; 64];
        unsafe {
            rvv::lpc_analysis_filter_rvv(got.as_mut_ptr(), input.as_ptr(), b.as_ptr(), 64, d);
        }
        lpc_analysis_filter(&mut want, &input, &b, 64, d);
        assert_eq!(got, want);
    }

    #[test]
    #[ignore = "benchmark, run with --ignored --nocapture on RVV hardware"]
    fn bench_lpc_analysis_filter() {
        let len = 320usize;
        let d = 16usize;
        let mut seed = 11u32;
        let input: Vec<i16> = (0..len).map(|_| lcg(&mut seed)).collect();
        let b: Vec<i16> = (0..d).map(|_| lcg(&mut seed)).collect();
        let mut out = vec![0i16; len];
        let iters = 200_000u32;

        let start = Instant::now();
        for _ in 0..iters {
            lpc_analysis_filter(
                black_box(&mut out),
                black_box(&input),
                black_box(&b),
                len,
                d,
            );
        }
        let scalar_ns = start.elapsed().as_nanos() as f64 / (iters as f64 * len as f64);

        let start = Instant::now();
        for _ in 0..iters {
            unsafe {
                rvv::lpc_analysis_filter_rvv(
                    black_box(out.as_mut_ptr()),
                    black_box(input.as_ptr()),
                    black_box(b.as_ptr()),
                    black_box(len),
                    black_box(d),
                );
            }
        }
        let rvv_ns = start.elapsed().as_nanos() as f64 / (iters as f64 * len as f64);
        black_box(&out);

        println!(
            "lpc_analysis_filter len={len} d={d}: scalar {scalar_ns:7.3} ns/sample  \
             rvv {rvv_ns:7.3} ns/sample  speedup {:.2}x",
            scalar_ns / rvv_ns
        );
    }
}

#[cfg(test)]
mod spec_tests {
    use super::*;

    /// Independent model of the stereo mix from 03-synthesis.md section 3,
    /// including the 16-bit wrap of the weight difference and of the ramped
    /// weights when they are used.
    fn stereo_reference(
        state: &mut StereoState,
        x1: &mut [i16],
        x2: &mut [i16],
        pred_q13: &[i32; 2],
        fs_khz: usize,
        frame_length: usize,
    ) {
        x1[0] = state.mid[0];
        x1[1] = state.mid[1];
        x2[0] = state.side[0];
        x2[1] = state.side[1];
        state.mid = [x1[frame_length], x1[frame_length + 1]];
        state.side = [x2[frame_length], x2[frame_length + 1]];

        let j_max = 8 * fs_khz;
        let denom = (1 << 16) / j_max as i32;
        let wrap16 = |v: i32| v as i16 as i32;
        let mut p0 = state.pred_prev_q13[0] as i32;
        let mut p1 = state.pred_prev_q13[1] as i32;
        let step0 =
            (wrap16(pred_q13[0] - state.pred_prev_q13[0] as i32) * wrap16(denom) + (1 << 15)) >> 16;
        let step1 =
            (wrap16(pred_q13[1] - state.pred_prev_q13[1] as i32) * wrap16(denom) + (1 << 15)) >> 16;

        for n in 0..frame_length {
            if n < j_max {
                p0 += step0;
                p1 += step1;
            } else if n == j_max {
                p0 = pred_q13[0];
                p1 = pred_q13[1];
            }
            let w0 = p0 as i16 as i32;
            let w1 = p1 as i16 as i32;
            let t = (x1[n] as i32 + x1[n + 2] as i32 + ((x1[n + 1] as i32) << 1)) << 9;
            let s = (((x2[n + 1] as i32) << 8) as i64
                + ((t as i64 * w0 as i64) >> 16)
                + ((((x1[n + 1] as i32) << 11) as i64 * w1 as i64) >> 16))
                as i32;
            x2[n + 1] = sat16((s + (1 << 7)) >> 8);
        }
        state.pred_prev_q13 = [pred_q13[0] as i16, pred_q13[1] as i16];
        for n in 0..frame_length {
            let sum = x1[n + 1] as i32 + x2[n + 1] as i32;
            let diff = x1[n + 1] as i32 - x2[n + 1] as i32;
            x1[n + 1] = sat16(sum);
            x2[n + 1] = sat16(diff);
        }
    }

    #[test]
    fn stereo_mix_wraps_weights_to_16_bits() {
        let cases: [([i16; 2], [i32; 2], usize, i16); 4] = [
            ([0, 0], [3000, -2000], 16, 1000),
            // W - V overflows 16 bits: the reference wraps the difference.
            ([32767, 0], [-32768, 0], 16, 1000),
            ([-32768, 0], [32767, 0], 8, 500),
            ([30000, -30000], [-30000, 30001], 12, -777),
        ];
        for (prev, pred, fs_khz, level) in cases {
            let frame_length = 8 * fs_khz * 3;
            let state = StereoState {
                pred_prev_q13: prev,
                mid: [11, -13],
                side: [-5, 7],
            };
            let x1: Vec<i16> = (0..frame_length + 2)
                .map(|i| {
                    if i == 1 {
                        30000
                    } else {
                        (i as i16 % 17) * 13 - 100
                    }
                })
                .collect();
            let x2: Vec<i16> = (0..frame_length + 2)
                .map(|i| level.wrapping_add(i as i16 * 7))
                .collect();

            let mut got_state = state;
            let mut got_x1 = x1.clone();
            let mut got_x2 = x2.clone();
            stereo_ms_to_lr(
                &mut got_state,
                &mut got_x1,
                &mut got_x2,
                &pred,
                fs_khz,
                frame_length,
            );

            let mut ref_state = state;
            let mut ref_x1 = x1;
            let mut ref_x2 = x2;
            stereo_reference(
                &mut ref_state,
                &mut ref_x1,
                &mut ref_x2,
                &pred,
                fs_khz,
                frame_length,
            );

            assert_eq!(got_x1, ref_x1, "left {prev:?} {pred:?}");
            assert_eq!(got_x2, ref_x2, "right {prev:?} {pred:?}");
            assert_eq!(got_state.pred_prev_q13, ref_state.pred_prev_q13);
        }
    }

    #[test]
    fn lpc_prediction_is_limited_to_28_bits_before_the_shift() {
        // lim32 on the prediction happens before the shift by 4: the maximum
        // is (2^27 - 1) * 16 = 2147483632.
        assert_eq!(lshift_sat32((1 << 27) - 1, 4), 2_147_483_632);
        assert_eq!(lshift_sat32(1 << 27, 4), 2_147_483_632);
        assert_eq!(lshift_sat32(i32::MAX, 4), 2_147_483_632);
        assert_eq!(lshift_sat32(-(1 << 27), 4), i32::MIN);
        assert_eq!(lshift_sat32(i32::MIN, 4), i32::MIN);
        assert_eq!(lshift_sat32(0, 4), 0);
    }

    #[test]
    fn fade_in_limits_instead_of_wrapping() {
        let mut ch = ChannelState::new();
        ch.loss_cnt = 0;
        ch.plc.last_frame_lost = true;

        // A block whose energy and ratio to the previous concealed block make
        // sqrt_approx return 65744 / 65536 > 1.
        let mut frame = [0i16; 160];
        frame[0] = -32768;
        frame[1] = 2897;
        let (energy, shift) = sum_sqr_shift(&frame);
        assert_eq!((energy, shift), (270_533_608, 2));
        ch.plc.conc_energy = energy - 1;
        ch.plc.conc_energy_shift = shift;

        ch.plc_glue_frames(&mut frame, 160);

        // libopus would wrap -32872 to 32664; the spec limits to -32768.
        assert_eq!(frame[0], -32768);
        assert!(frame.iter().all(|&v| v != 32664));
    }

    #[test]
    fn plc_and_cng_reset_when_the_channel_next_uses_a_new_rate() {
        let mut ch = ChannelState::new();
        ch.set_fs(8, 48000, 2);
        // Simulate state from a previous 8 kHz decode.
        ch.plc.fs_khz = 8;
        ch.cng.fs_khz = 8;
        ch.cng.rand_seed = 12345;
        ch.plc.pitch_l_q8 = 4321;

        // The packet rate changes, but this channel has not decoded or
        // concealed at the new rate yet: the PLC/CNG state is not reset.
        ch.set_fs(16, 48000, 4);
        assert_eq!(ch.plc.fs_khz, 8);
        assert_eq!(ch.cng.fs_khz, 8);
        assert_eq!(ch.cng.rand_seed, 12345);
        assert_eq!(ch.plc.pitch_l_q8, 4321);

        // Next decode: both PLC and CNG reset to the new rate.
        let mut ctrl = DecoderControl::default();
        ctrl.gains_q16 = [65536; MAX_NB_SUBFR];
        let mut frame = [0i16; 320];
        ch.plc(&mut ctrl, &mut frame, false, None, false);
        ch.cng(&ctrl, &mut frame, 320);
        assert_eq!(ch.plc.fs_khz, 16);
        assert_eq!(ch.cng.fs_khz, 16);
        assert_eq!(ch.cng.rand_seed, 3176576);
    }

    #[test]
    fn cng_clears_only_the_oldest_lpc_order_values_of_its_filter_memory() {
        let mut ch = ChannelState::new();
        ch.fs_khz = 8;
        ch.lpc_order = 10;
        ch.nb_subfr = 4;
        ch.subfr_length = 40;
        ch.cng.fs_khz = 8;
        ch.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
        ch.loss_cnt = 0;
        for (i, v) in ch.cng.synth_state.iter_mut().enumerate() {
            *v = i as i32 + 1;
        }
        let mut ctrl = DecoderControl::default();
        ctrl.gains_q16 = [65536; MAX_NB_SUBFR];
        let mut frame = [0i16; 160];
        ch.cng(&ctrl, &mut frame, 160);
        // For d = 10, the first ten values (oldest) are cleared and the six
        // newest stay.
        assert_eq!(&ch.cng.synth_state[..10], &[0i32; 10]);
        assert_eq!(&ch.cng.synth_state[10..], &[11, 12, 13, 14, 15, 16]);
    }
}
