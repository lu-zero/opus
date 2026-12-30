//! DRED audio recovery: LPCNet deep PLC + FARGAN.
//!
//! This is a Rust port of the synthesis half of libopus DRED decoding
//! (`opus_decoder_dred_decode()`): the LPCNet packet-loss-concealment state
//! machine from `dnn/lpcnet_plc.c`, the FARGAN vocoder (`dnn/fargan.c`) and
//! the LPCNet analysis front-end it relies on (`dnn/lpcnet_enc.c`,
//! `dnn/freq.c`, `dnn/pitchdnn.c`).
//!
//! # Scope
//!
//! The engine works at the LPCNet rate, 16 kHz mono. [`DredPlc::recover`]
//! produces concealed 16 kHz PCM from DRED features. [`DredPlc::update`] is
//! fed the decoded 16 kHz history the reference passes to
//! `lpcnet_plc_update()`, so a full Opus decoder can prime the state from its
//! own stream before requesting concealment; mixing the result into the
//! decoder's SILK/CELT PLC and 48 kHz output stage is the caller's job.
//!
//! # Weights
//!
//! Every neural layer is loaded from a blob at runtime through
//! [`DredAudioModel`]; nothing is compiled into the crate. See
//! `src/dred/audio_model.rs` for the format and
//! `examples/gen_dred_audio_weights.rs` for the generator. The blob for the
//! reference model is about 1.4 MB: the FARGAN vocoder (20 layers), the PLC
//! feature predictor (6 layers) and the pitch DNN (8 layers, two of them 2-D
//! convolutions), plus the analysis window, DCT matrix and 320-point FFT
//! tables. Most layers are int8 with a per-output scale, as the reference
//! build defines `DISABLE_DEBUG_FLOAT`; a few small layers keep float
//! weights.
//!
//! # Verification
//!
//! The port was checked stage by stage against libopus built with
//! `-ffp-contract=off` (GCC otherwise fuses multiply-adds in generic C code,
//! which no portable Rust expression can reproduce): the 320-point FFT, band
//! energies, IF/pitch/correlation features, pitch DNN, FARGAN output and a
//! ten-frame PLC concealment sequence are bit-exact. Against the stock
//! reference build the only remaining differences are last-ULP effects from
//! that contraction: features stay within ~2e-6, FARGAN within ~2.5e-4 and
//! concealed 16-bit samples within a few dozen LSB.
//!
//! One deliberate difference: the reference indexes the pitch buffer with
//! `PITCH_MAX_PERIOD - pitch` without a bound when the estimated pitch period
//! exceeds 256 samples (an out-of-bounds read); this port clamps the lag.

use super::audio_model::{
    Conv2d, DredAudioModel, FarganModel, Linear, LpcNetTables, PitchDnnModel, PlcModel,
};
use super::DredFeatures;
use crate::error::{Error, Result};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// LPCNet constants (`dnn/freq.h`, `dnn/lpcnet.h`, `dnn/lpcnet_private.h`,
// `dnn/fargan.h`, `dnn/pitchdnn.h`).
// ---------------------------------------------------------------------------

/// LPCNet feature count per 10 ms frame.
pub const NB_FEATURES: usize = 20;
/// Number of cepstral bands.
pub const NB_BANDS: usize = 18;
/// Feature vector length of the analysis front-end (cepstrum + pitch +
/// correlation + LPC).
pub const NB_TOTAL_FEATURES: usize = 36;
/// Samples per 10 ms LPCNet frame at 16 kHz.
pub const FRAME_SIZE: usize = 160;
/// LPC order.
pub const LPC_ORDER: usize = 16;
/// Analysis overlap.
pub const OVERLAP_SIZE: usize = 160;
/// Analysis window length.
pub const WINDOW_SIZE: usize = 320;
/// Number of non-redundant FFT bins.
pub const FREQ_SIZE: usize = 161;

const PITCH_IF_MAX_FREQ: usize = 30;
const PITCH_IF_FEATURES: usize = 3 * PITCH_IF_MAX_FREQ - 2;
const PITCH_MIN_PERIOD: usize = 32;
const PITCH_MAX_PERIOD: usize = 256;
const NB_XCORR_FEATURES: usize = PITCH_MAX_PERIOD - PITCH_MIN_PERIOD;
const PITCH_BUF_SIZE: usize = PITCH_MAX_PERIOD + PITCH_FRAME_SIZE;
const PITCH_FRAME_SIZE: usize = 320;

const PLC_MAX_FEC: usize = 104;
const CONT_VECTORS: usize = 5;
const PLC_BUF_SIZE: usize = (CONT_VECTORS + 10) * FRAME_SIZE;

const FARGAN_CONT_SAMPLES: usize = 320;
const FARGAN_NB_SUBFRAMES: usize = 4;
const FARGAN_SUBFRAME_SIZE: usize = 40;
const FARGAN_FRAME_SIZE: usize = FARGAN_NB_SUBFRAMES * FARGAN_SUBFRAME_SIZE;
const FARGAN_COND_SIZE: usize = 80;
const FARGAN_DEEMPHASIS: f32 = 0.85;

const COND_NET_PEMBED_OUT_SIZE: usize = 12;
const COND_NET_FCONV1_IN_SIZE: usize = 64;
const COND_NET_FDENSE2_OUT_SIZE: usize = 320;
const COND_NET_FCONV1_STATE_SIZE: usize = 64 * 2;

const SIG_NET_FWC0_CONV_OUT_SIZE: usize = 192;
const SIG_NET_GRU1_OUT_SIZE: usize = 160;
const SIG_NET_GRU2_OUT_SIZE: usize = 128;
const SIG_NET_GRU3_OUT_SIZE: usize = 128;
const SIG_NET_GRU1_STATE_SIZE: usize = 160;
const SIG_NET_GRU2_STATE_SIZE: usize = 128;
const SIG_NET_GRU3_STATE_SIZE: usize = 128;
const SIG_NET_INPUT_SIZE: usize = FARGAN_COND_SIZE + 2 * FARGAN_SUBFRAME_SIZE + 4;
const SIG_NET_FWC0_STATE_SIZE: usize = 2 * SIG_NET_INPUT_SIZE;

const PLC_DENSE_IN_OUT_SIZE: usize = 128;
const PLC_GRU1_STATE_SIZE: usize = 192;
const PLC_GRU2_STATE_SIZE: usize = 192;

const DENSE_IF_UPSAMPLER_1_OUT_SIZE: usize = 64;
const DENSE_IF_UPSAMPLER_2_OUT_SIZE: usize = 64;
const DENSE_DOWNSAMPLER_OUT_SIZE: usize = 64;
const DENSE_FINAL_UPSAMPLER_OUT_SIZE: usize = 192;
const GRU_1_STATE_SIZE: usize = 64;

/// The sample rate of the PCM produced by [`DredPlc`], in Hz.
pub const DRED_PLC_SAMPLE_RATE: usize = 16000;

// ---------------------------------------------------------------------------
// Generic neural-network ops (`dnn/nnet.c` and `dnn/vec*.h`).
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Cpx {
    r: f32,
    i: f32,
}

impl Cpx {
    const ZERO: Cpx = Cpx { r: 0.0, i: 0.0 };
}

fn cadd(a: Cpx, b: Cpx) -> Cpx {
    Cpx {
        r: a.r + b.r,
        i: a.i + b.i,
    }
}

fn csub(a: Cpx, b: Cpx) -> Cpx {
    Cpx {
        r: a.r - b.r,
        i: a.i - b.i,
    }
}

fn cmul(a: Cpx, b: Cpx) -> Cpx {
    Cpx {
        r: a.r * b.r - a.i * b.i,
        i: a.r * b.i + a.i * b.r,
    }
}

/// `C_MULC`: multiply by the conjugate of the second operand.
fn cmulc(a: Cpx, b: Cpx) -> Cpx {
    Cpx {
        r: a.r * b.r + a.i * b.i,
        i: a.i * b.r - a.r * b.i,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Activation {
    Linear,
    Sigmoid,
    Tanh,
}

/// `vec_tanh()` from `dnn/vec_neon.h`, one lane of `tanh4_approx()`.
fn tanh_approx(x: f32) -> f32 {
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
    let den = super::vrecpe(den);
    (num * den).clamp(-1.0, 1.0)
}

/// `vec_sigmoid()` from `dnn/vec_neon.h`, one lane of `sigmoid4_approx()`.
fn sigmoid_approx(x: f32) -> f32 {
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
    let den = super::vrecpe(den);
    num.mul_add(den, 0.5).clamp(0.0, 1.0)
}

fn activation(x: &mut [f32], act: Activation) {
    match act {
        Activation::Linear => {}
        Activation::Tanh => x.iter_mut().for_each(|v| *v = tanh_approx(*v)),
        Activation::Sigmoid => x.iter_mut().for_each(|v| *v = sigmoid_approx(*v)),
    }
}

/// `sgemv()` from `dnn/vec_avx.h`: float matrix-vector product with the same
/// fused-multiply-add accumulation order as the reference kernel.
fn sgemv(layer: &Linear, out: &mut [f32], input: &[f32]) {
    let rows = layer.nb_outputs;
    let cols = layer.nb_inputs;
    let w = &layer.float_weights;
    let mut i = 0;
    while i + 16 <= rows {
        let mut y = [0.0f32; 16];
        for (j, &xj) in input[..cols].iter().enumerate() {
            let base = j * rows + i;
            for (k, yk) in y.iter_mut().enumerate() {
                *yk = w[base + k].mul_add(xj, *yk);
            }
        }
        out[i..i + 16].copy_from_slice(&y);
        i += 16;
    }
    while i + 8 <= rows {
        let mut y = [0.0f32; 8];
        for (j, &xj) in input[..cols].iter().enumerate() {
            let base = j * rows + i;
            for (k, yk) in y.iter_mut().enumerate() {
                *yk = w[base + k].mul_add(xj, *yk);
            }
        }
        out[i..i + 8].copy_from_slice(&y);
        i += 8;
    }
    while i + 4 <= rows {
        let mut y = [0.0f32; 4];
        for (j, &xj) in input[..cols].iter().enumerate() {
            let base = j * rows + i;
            for (k, yk) in y.iter_mut().enumerate() {
                *yk = w[base + k].mul_add(xj, *yk);
            }
        }
        out[i..i + 4].copy_from_slice(&y);
        i += 4;
    }
    while i < rows {
        // The scalar tail of the NEON kernel uses plain multiply-add.
        let mut acc = 0.0f32;
        for (j, &xj) in input[..cols].iter().enumerate() {
            acc += w[j * rows + i] * xj;
        }
        out[i] = acc;
        i += 1;
    }
}

/// Input quantization of the NEON int8 kernel: `vcvtnq_s32_f32(127*x)`
/// (round to nearest, ties to even) followed by truncating narrows to i16
/// and i8.
fn quantize_i8(input: &[f32], x: &mut [i8]) {
    for (dst, &v) in x.iter_mut().zip(input) {
        *dst = (127.0 * v).round_ties_even() as i32 as i16 as i8;
    }
}

/// `cgemv8x4()` from `dnn/vec_neon.h`, including the wrapping 16-bit
/// pairwise sums of the `vpadalq_s16` kernel used without dot-product
/// support.
fn cgemv8x4(layer: &Linear, out: &mut [f32], input: &[f32]) {
    let rows = layer.nb_outputs;
    let cols = layer.nb_inputs;
    let mut x = vec![0i8; cols];
    quantize_i8(&input[..cols], &mut x);
    let w = &layer.weights;
    let mut i = 0;
    while i + 8 <= rows {
        let mut acc = [0i32; 8];
        let mut j = 0;
        while j + 4 <= cols {
            let base = ((i / 8) * (cols / 4) + j / 4) * 32;
            for (lane, a) in acc.iter_mut().enumerate() {
                let p0 = x[j] as i32 * w[base + lane * 4] as i32;
                let p1 = x[j + 1] as i32 * w[base + lane * 4 + 1] as i32;
                let p2 = x[j + 2] as i32 * w[base + lane * 4 + 2] as i32;
                let p3 = x[j + 3] as i32 * w[base + lane * 4 + 3] as i32;
                // vpaddq_s16 wraps at 16 bits, then vpadalq_s16 widens.
                let s0 = (p0 as i16).wrapping_add(p1 as i16) as i32;
                let s1 = (p2 as i16).wrapping_add(p3 as i16) as i32;
                *a += s0 + s1;
            }
            j += 4;
        }
        for (lane, a) in acc.iter().enumerate() {
            out[i + lane] = *a as f32 * layer.scale[i + lane];
        }
        i += 8;
    }
    while i < rows {
        let mut acc = 0i32;
        for j in 0..cols {
            acc += x[j] as i32 * w[j * rows + i] as i32;
        }
        out[i] = acc as f32 * layer.scale[i];
        i += 1;
    }
}

/// `compute_linear()`: matrix-vector product, bias and optional diagonal.
fn compute_linear(layer: &Linear, out: &mut [f32], input: &[f32]) {
    let rows = layer.nb_outputs;
    if !layer.float_weights.is_empty() {
        sgemv(layer, out, input);
    } else if !layer.weights.is_empty() {
        cgemv8x4(layer, out, input);
    } else {
        out[..rows].fill(0.0);
    }
    // The reference NEON build does not define USE_SU_BIAS: the plain bias
    // is added even for int8 layers (and is absent for the GRU matrices).
    let bias = &layer.bias[..];
    for (o, b) in out[..rows].iter_mut().zip(bias) {
        *o += b;
    }
    if !layer.diag.is_empty() {
        let m = layer.nb_inputs;
        for i in 0..m {
            out[i] += layer.diag[i] * input[i];
            out[i + m] += layer.diag[i + m] * input[i];
            out[i + 2 * m] += layer.diag[i + 2 * m] * input[i];
        }
    }
}

fn dense(layer: &Linear, out: &mut [f32], input: &[f32], act: Activation) {
    compute_linear(layer, out, input);
    activation(&mut out[..layer.nb_outputs], act);
}

/// `compute_generic_gru()`.
fn gru(input_weights: &Linear, recurrent_weights: &Linear, state: &mut [f32], input: &[f32]) {
    let n = recurrent_weights.nb_inputs;
    let mut zrh = vec![0.0f32; 3 * n];
    let mut recur = vec![0.0f32; 3 * n];
    compute_linear(input_weights, &mut zrh, input);
    compute_linear(recurrent_weights, &mut recur, state);
    for i in 0..2 * n {
        zrh[i] += recur[i];
    }
    activation(&mut zrh[..2 * n], Activation::Sigmoid);
    for i in 0..n {
        zrh[2 * n + i] += recur[2 * n + i] * zrh[n + i];
    }
    activation(&mut zrh[2 * n..], Activation::Tanh);
    for i in 0..n {
        let z = zrh[i];
        zrh[2 * n + i] = z * state[i] + (1.0 - z) * zrh[2 * n + i];
        state[i] = zrh[2 * n + i];
    }
}

/// `compute_glu()`.
fn glu(layer: &Linear, out: &mut [f32], input: &[f32]) {
    let n = layer.nb_outputs;
    let mut act = vec![0.0f32; n];
    dense(layer, &mut act, input, Activation::Sigmoid);
    for i in 0..n {
        out[i] = input[i] * act[i];
    }
}

/// `compute_generic_conv1d()`.
fn conv1d(
    layer: &Linear,
    out: &mut [f32],
    mem: &mut [f32],
    input: &[f32],
    input_size: usize,
    act: Activation,
) {
    let mem_size = layer.nb_inputs - input_size;
    let mut tmp = vec![0.0f32; layer.nb_inputs];
    tmp[..mem_size].copy_from_slice(&mem[..mem_size]);
    tmp[mem_size..].copy_from_slice(&input[..input_size]);
    compute_linear(layer, out, &tmp);
    activation(&mut out[..layer.nb_outputs], act);
    if mem_size > 0 {
        mem[..mem_size].copy_from_slice(&tmp[input_size..]);
    }
}

/// `compute_conv2d_c()` / `conv2d_float()`.
fn conv2d(
    conv: &Conv2d,
    out: &mut [f32],
    mem: &mut [f32],
    input: &[f32],
    height: usize,
    hstride: usize,
    act: Activation,
) {
    let time_stride = conv.in_channels * (height + conv.kheight - 1);
    let mut in_buf = vec![0.0f32; conv.ktime * time_stride];
    let mem_len = (conv.ktime - 1) * time_stride;
    in_buf[..mem_len].copy_from_slice(&mem[..mem_len]);
    in_buf[mem_len..].copy_from_slice(&input[..time_stride]);
    mem[..mem_len].copy_from_slice(&in_buf[time_stride..]);
    let w = &conv.float_weights;
    let in_stride = height + conv.kheight - 1;
    for i in 0..conv.out_channels {
        out[i * hstride..i * hstride + height].fill(0.0);
        for m in 0..conv.in_channels {
            for t in 0..conv.ktime {
                for h in 0..conv.kheight {
                    for j in 0..height {
                        out[i * hstride + j] += w[i * conv.in_channels * conv.ktime * conv.kheight
                            + m * conv.ktime * conv.kheight
                            + t * conv.kheight
                            + h]
                            * in_buf[t * conv.in_channels * in_stride + m * in_stride + j + h];
                    }
                }
            }
        }
        for j in 0..height {
            out[i * hstride + j] += conv.bias[i];
        }
        activation(&mut out[i * hstride..i * hstride + height], act);
    }
}

// ---------------------------------------------------------------------------
// 320-point FFT (`celt/kiss_fft.c`, `kf_bfly2/3/4/5`, float build).
// ---------------------------------------------------------------------------

struct KissFft {
    twiddles: Vec<Cpx>,
    bitrev: Vec<u16>,
    factors: Vec<i32>,
    nfft: usize,
    scale: f32,
}

impl KissFft {
    fn new(tables: &LpcNetTables) -> Self {
        KissFft {
            twiddles: tables
                .fft_twiddles
                .chunks_exact(2)
                .map(|c| Cpx { r: c[0], i: c[1] })
                .collect(),
            bitrev: tables.fft_bitrev.clone(),
            factors: tables.fft_factors.clone(),
            nfft: 320,
            scale: 1.0 / 320.0,
        }
    }

    /// `opus_fft()`: bit-reversed, scaled copy followed by the butterflies.
    fn fft(&self, fin: &[Cpx], fout: &mut [Cpx]) {
        for i in 0..self.nfft {
            let x = fin[i];
            fout[self.bitrev[i] as usize] = Cpx {
                r: x.r * self.scale,
                i: x.i * self.scale,
            };
        }
        self.fft_impl(fout);
    }

    fn fft_impl(&self, fout: &mut [Cpx]) {
        let mut fstride = [0usize; 8];
        fstride[0] = 1;
        let mut l = 0usize;
        loop {
            let p = self.factors[2 * l] as usize;
            let m = self.factors[2 * l + 1] as usize;
            fstride[l + 1] = fstride[l] * p;
            l += 1;
            if m == 1 {
                break;
            }
        }
        let mut m = self.factors[2 * l - 1] as usize;
        for i in (0..l).rev() {
            let m2 = if i != 0 {
                self.factors[2 * i - 1] as usize
            } else {
                1
            };
            match self.factors[2 * i] {
                2 => self.bfly2(fout, m, fstride[i]),
                4 => self.bfly4(fout, m, fstride[i], m2),
                3 => self.bfly3(fout, m, fstride[i], m2),
                5 => self.bfly5(fout, m, fstride[i], m2),
                _ => unreachable!(),
            }
            m = m2;
        }
    }

    fn bfly2(&self, fout: &mut [Cpx], _m: usize, n: usize) {
        const TW: f32 = std::f32::consts::FRAC_1_SQRT_2;
        let mut base = 0;
        for _ in 0..n {
            let mut t = fout[base + 4];
            fout[base + 4] = csub(fout[base], t);
            fout[base] = cadd(fout[base], t);

            t.r = (fout[base + 5].r + fout[base + 5].i) * TW;
            t.i = (fout[base + 5].i - fout[base + 5].r) * TW;
            fout[base + 5] = csub(fout[base + 1], t);
            fout[base + 1] = cadd(fout[base + 1], t);

            t.r = fout[base + 6].i;
            t.i = -fout[base + 6].r;
            fout[base + 6] = csub(fout[base + 2], t);
            fout[base + 2] = cadd(fout[base + 2], t);

            t.r = (fout[base + 7].i - fout[base + 7].r) * TW;
            t.i = -(fout[base + 7].i + fout[base + 7].r) * TW;
            fout[base + 7] = csub(fout[base + 3], t);
            fout[base + 3] = cadd(fout[base + 3], t);
            base += 8;
        }
    }

    fn bfly4(&self, fout: &mut [Cpx], m: usize, fstride: usize, mm: usize) {
        if m == 1 {
            let mut base = 0;
            for _ in 0..fstride {
                let f0 = fout[base];
                let f1 = fout[base + 1];
                let f2 = fout[base + 2];
                let f3 = fout[base + 3];
                let scratch0 = csub(f0, f2);
                fout[base] = cadd(f0, f2);
                let scratch1 = cadd(f1, f3);
                fout[base + 2] = csub(fout[base], scratch1);
                fout[base] = cadd(fout[base], scratch1);
                let scratch1 = csub(f1, f3);
                fout[base + 1] = Cpx {
                    r: scratch0.r + scratch1.i,
                    i: scratch0.i - scratch1.r,
                };
                fout[base + 3] = Cpx {
                    r: scratch0.r - scratch1.i,
                    i: scratch0.i + scratch1.r,
                };
                base += 4;
            }
        } else {
            let m2 = 2 * m;
            let m3 = 3 * m;
            for i in 0..fstride {
                let mut f = i * mm;
                let (mut tw1, mut tw2, mut tw3) = (0usize, 0usize, 0usize);
                for _ in 0..m {
                    let scratch0 = cmul(fout[f + m], self.twiddles[tw1]);
                    let scratch1 = cmul(fout[f + m2], self.twiddles[tw2]);
                    let scratch2 = cmul(fout[f + m3], self.twiddles[tw3]);
                    let scratch5 = csub(fout[f], scratch1);
                    fout[f] = cadd(fout[f], scratch1);
                    let scratch3 = cadd(scratch0, scratch2);
                    let scratch4 = csub(scratch0, scratch2);
                    fout[f + m2] = csub(fout[f], scratch3);
                    tw1 += fstride;
                    tw2 += 2 * fstride;
                    tw3 += 3 * fstride;
                    fout[f] = cadd(fout[f], scratch3);
                    fout[f + m] = Cpx {
                        r: scratch5.r + scratch4.i,
                        i: scratch5.i - scratch4.r,
                    };
                    fout[f + m3] = Cpx {
                        r: scratch5.r - scratch4.i,
                        i: scratch5.i + scratch4.r,
                    };
                    f += 1;
                }
            }
        }
    }

    fn bfly3(&self, fout: &mut [Cpx], m: usize, fstride: usize, mm: usize) {
        let m2 = 2 * m;
        let epi3 = self.twiddles[fstride * m];
        for i in 0..fstride {
            let mut f = i * mm;
            let (mut tw1, mut tw2) = (0usize, 0usize);
            for _ in 0..m {
                let s1 = cmul(fout[f + m], self.twiddles[tw1]);
                let s2 = cmul(fout[f + m2], self.twiddles[tw2]);
                tw1 += fstride;
                tw2 += 2 * fstride;
                let s3 = cadd(s1, s2);
                let mut s0 = csub(s1, s2);
                fout[f + m].r = fout[f].r - 0.5 * s3.r;
                fout[f + m].i = fout[f].i - 0.5 * s3.i;
                s0.r *= epi3.i;
                s0.i *= epi3.i;
                fout[f] = cadd(fout[f], s3);
                fout[f + m2].r = fout[f + m].r + s0.i;
                fout[f + m2].i = fout[f + m].i - s0.r;
                fout[f + m].r -= s0.i;
                fout[f + m].i += s0.r;
                f += 1;
            }
        }
    }

    fn bfly5(&self, fout: &mut [Cpx], m: usize, fstride: usize, mm: usize) {
        let ya = self.twiddles[fstride * m];
        let yb = self.twiddles[fstride * 2 * m];
        for i in 0..fstride {
            let base = i * mm;
            let (mut f0, mut f1, mut f2, mut f3, mut f4) =
                (base, base + m, base + 2 * m, base + 3 * m, base + 4 * m);
            for u in 0..m {
                let s0 = fout[f0];
                let s1 = cmul(fout[f1], self.twiddles[u * fstride]);
                let s2 = cmul(fout[f2], self.twiddles[2 * u * fstride]);
                let s3 = cmul(fout[f3], self.twiddles[3 * u * fstride]);
                let s4 = cmul(fout[f4], self.twiddles[4 * u * fstride]);

                let s7 = cadd(s1, s4);
                let s10 = csub(s1, s4);
                let s8 = cadd(s2, s3);
                let s9 = csub(s2, s3);

                fout[f0].r += s7.r + s8.r;
                fout[f0].i += s7.i + s8.i;

                let s5r = s0.r + (s7.r * ya.r + s8.r * yb.r);
                let s5i = s0.i + (s7.i * ya.r + s8.i * yb.r);
                let s6r = s10.i * ya.i + s9.i * yb.i;
                let s6i = -(s10.r * ya.i + s9.r * yb.i);
                fout[f1] = Cpx {
                    r: s5r - s6r,
                    i: s5i - s6i,
                };
                fout[f4] = Cpx {
                    r: s5r + s6r,
                    i: s5i + s6i,
                };

                let s11r = s0.r + (s7.r * yb.r + s8.r * ya.r);
                let s11i = s0.i + (s7.i * yb.r + s8.i * ya.r);
                let s12r = s9.i * ya.i - s10.i * yb.i;
                let s12i = s10.r * yb.i - s9.r * ya.i;
                fout[f2] = Cpx {
                    r: s11r + s12r,
                    i: s11i + s12i,
                };
                fout[f3] = Cpx {
                    r: s11r - s12r,
                    i: s11i - s12i,
                };
                f0 += 1;
                f1 += 1;
                f2 += 1;
                f3 += 1;
                f4 += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// LPCNet analysis front-end (`dnn/freq.c`, `dnn/lpcnet_enc.c`, `dnn/burg.c`).
// ---------------------------------------------------------------------------

const EBAND5MS: [usize; NB_BANDS + 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 40,
];

const COMPENSATION: [f32; NB_BANDS] = [
    0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.666667, 0.5, 0.5, 0.5, 0.333333, 0.25, 0.25, 0.2,
    0.166667, 0.173913,
];

/// `celt_log2()` for the float build: `(float)(1.442695040888963387*log(x))`.
fn celt_log2(x: f32) -> f32 {
    (1.442_695_040_888_963_4 * (x as f64).ln()) as f32
}

/// `celt_log10()`: `0.3010299957f*celt_log2(x)`.
fn celt_log10(x: f32) -> f32 {
    0.301_029_995_7 * celt_log2(x)
}

fn apply_window(x: &mut [f32], tables: &LpcNetTables) {
    for i in 0..OVERLAP_SIZE {
        x[i] *= tables.half_window[i];
        x[WINDOW_SIZE - 1 - i] *= tables.half_window[i];
    }
}

fn forward_transform(fft: &KissFft, out: &mut [Cpx; FREQ_SIZE], input: &[f32; WINDOW_SIZE]) {
    let mut x = [Cpx::ZERO; WINDOW_SIZE];
    for i in 0..WINDOW_SIZE {
        x[i] = Cpx {
            r: input[i],
            i: 0.0,
        };
    }
    let mut y = [Cpx::ZERO; WINDOW_SIZE];
    fft.fft(&x, &mut y);
    out.copy_from_slice(&y[..FREQ_SIZE]);
}

fn inverse_transform(fft: &KissFft, out: &mut [f32; WINDOW_SIZE], input: &[Cpx; FREQ_SIZE]) {
    let mut x = [Cpx::ZERO; WINDOW_SIZE];
    x[..FREQ_SIZE].copy_from_slice(input);
    for i in FREQ_SIZE..WINDOW_SIZE {
        x[i].r = x[WINDOW_SIZE - i].r;
        x[i].i = -x[WINDOW_SIZE - i].i;
    }
    let mut y = [Cpx::ZERO; WINDOW_SIZE];
    fft.fft(&x, &mut y);
    // Output in reverse order for IFFT, with the 1/N of opus_fft undone.
    out[0] = WINDOW_SIZE as f32 * y[0].r;
    for i in 1..WINDOW_SIZE {
        out[i] = WINDOW_SIZE as f32 * y[WINDOW_SIZE - i].r;
    }
}

fn lpcn_compute_band_energy(band_e: &mut [f32; NB_BANDS], x: &[Cpx; FREQ_SIZE]) {
    let mut sum = [0.0f32; NB_BANDS];
    for i in 0..NB_BANDS - 1 {
        let band_size = (EBAND5MS[i + 1] - EBAND5MS[i]) * 4;
        for j in 0..band_size {
            let frac = j as f32 / band_size as f32;
            let tmp = x[EBAND5MS[i] * 4 + j].r * x[EBAND5MS[i] * 4 + j].r
                + x[EBAND5MS[i] * 4 + j].i * x[EBAND5MS[i] * 4 + j].i;
            sum[i] += (1.0 - frac) * tmp;
            sum[i + 1] += frac * tmp;
        }
    }
    sum[0] *= 2.0;
    sum[NB_BANDS - 1] *= 2.0;
    band_e.copy_from_slice(&sum);
}

fn compute_band_energy_inverse(band_e: &mut [f32; NB_BANDS], x: &[Cpx; FREQ_SIZE]) {
    let mut sum = [0.0f32; NB_BANDS];
    for i in 0..NB_BANDS - 1 {
        let band_size = (EBAND5MS[i + 1] - EBAND5MS[i]) * 4;
        for j in 0..band_size {
            let frac = j as f32 / band_size as f32;
            let tmp = x[EBAND5MS[i] * 4 + j].r * x[EBAND5MS[i] * 4 + j].r
                + x[EBAND5MS[i] * 4 + j].i * x[EBAND5MS[i] * 4 + j].i;
            // `1.f/(tmp + 1e-9)`: the literal is a double, so the C code
            // divides in double and stores back to float.
            let tmp = (1.0f64 / (tmp as f64 + 1e-9)) as f32;
            sum[i] += (1.0 - frac) * tmp;
            sum[i + 1] += frac * tmp;
        }
    }
    sum[0] *= 2.0;
    sum[NB_BANDS - 1] *= 2.0;
    band_e.copy_from_slice(&sum);
}

fn dct(out: &mut [f32], input: &[f32], tables: &LpcNetTables) {
    for i in 0..NB_BANDS {
        let mut sum = 0.0f32;
        for j in 0..NB_BANDS {
            sum += input[j] * tables.dct_table[j * NB_BANDS + i];
        }
        out[i] = (sum as f64 * (2.0f64 / NB_BANDS as f64).sqrt()) as f32;
    }
}

fn idct(out: &mut [f32], input: &[f32], tables: &LpcNetTables) {
    for i in 0..NB_BANDS {
        let mut sum = 0.0f32;
        for j in 0..NB_BANDS {
            sum += input[j] * tables.dct_table[i * NB_BANDS + j];
        }
        out[i] = (sum as f64 * (2.0f64 / NB_BANDS as f64).sqrt()) as f32;
    }
}

fn interp_band_gain(g: &mut [f32; FREQ_SIZE], band_e: &[f32; NB_BANDS]) {
    g.fill(0.0);
    for i in 0..NB_BANDS - 1 {
        let band_size = (EBAND5MS[i + 1] - EBAND5MS[i]) * 4;
        for j in 0..band_size {
            let frac = j as f32 / band_size as f32;
            g[EBAND5MS[i] * 4 + j] = (1.0 - frac) * band_e[i] + frac * band_e[i + 1];
        }
    }
}

/// `lpcn_lpc()`: Levinson-Durbin for the float build.
fn lpcn_lpc(
    lpc: &mut [f32; LPC_ORDER],
    rc: &mut [f32; LPC_ORDER],
    ac: &[f32; LPC_ORDER + 1],
    p: usize,
) -> f32 {
    let mut error = ac[0];
    lpc.fill(0.0);
    rc.fill(0.0);
    if ac[0] != 0.0 {
        for i in 0..p {
            let mut rr = 0.0f32;
            for j in 0..i {
                rr += lpc[j] * ac[i - j];
            }
            rr += ac[i + 1];
            let r = -rr / error;
            rc[i] = r;
            lpc[i] = r;
            for j in 0..(i + 1) >> 1 {
                let tmp1 = lpc[j];
                let tmp2 = lpc[i - 1 - j];
                lpc[j] = tmp1 + r * tmp2;
                lpc[i - 1 - j] = tmp2 + r * tmp1;
            }
            error -= (r * r) * error;
            if error < 0.001 * ac[0] {
                break;
            }
        }
    }
    error
}

fn lpc_from_bands(lpc: &mut [f32; LPC_ORDER], ex: &[f32; NB_BANDS], fft: &KissFft) -> f32 {
    let mut xr = [0.0f32; FREQ_SIZE];
    interp_band_gain(&mut xr, ex);
    xr[FREQ_SIZE - 1] = 0.0;
    let mut x_auto = [Cpx::ZERO; FREQ_SIZE];
    for i in 0..FREQ_SIZE {
        x_auto[i].r = xr[i];
    }
    let mut x_auto_time = [0.0f32; WINDOW_SIZE];
    inverse_transform(fft, &mut x_auto_time, &x_auto);
    let mut ac = [0.0f32; LPC_ORDER + 1];
    ac.copy_from_slice(&x_auto_time[..LPC_ORDER + 1]);

    // -40 dB noise floor.
    // `320/12/38.` in C: 320/12 is integer division (26), then 26/38.
    ac[0] = (ac[0] as f64 + (ac[0] as f64 * 1e-4 + (320 / 12) as f64 / 38.0)) as f32;
    // Lag windowing.
    for i in 1..LPC_ORDER + 1 {
        ac[i] = (ac[i] as f64 * (1.0 - 6e-5 * (i * i) as f64)) as f32;
    }
    let mut rc = [0.0f32; LPC_ORDER];
    lpcn_lpc(lpc, &mut rc, &ac, LPC_ORDER)
}

fn lpc_from_cepstrum(
    lpc: &mut [f32; LPC_ORDER],
    cepstrum: &[f32],
    tables: &LpcNetTables,
    fft: &KissFft,
) -> f32 {
    let mut tmp = [0.0f32; NB_BANDS];
    tmp.copy_from_slice(&cepstrum[..NB_BANDS]);
    tmp[0] += 4.0;
    let mut ex = [0.0f32; NB_BANDS];
    idct(&mut ex, &tmp, tables);
    for i in 0..NB_BANDS {
        ex[i] = ((10.0f64).powf(ex[i] as f64) * COMPENSATION[i] as f64) as f32;
    }
    lpc_from_bands(lpc, &ex, fft)
}

fn preemphasis(y: &mut [f32], mem: &mut f32, x: &[f32], coef: f32, n: usize) {
    for i in 0..n {
        let yi = x[i] + *mem;
        *mem = -coef * x[i];
        y[i] = yi;
    }
}

/// `celt_inner_prod_c()` for the float build.
fn celt_inner_prod(x: &[f32], y: &[f32]) -> f32 {
    let mut xy = 0.0f32;
    for i in 0..x.len().min(y.len()) {
        xy += x[i] * y[i];
    }
    xy
}

/// `celt_pitch_xcorr_c()` for the float build: `xcorr[i] = <x, y+i>`.
fn celt_pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, max_pitch: usize) {
    for i in 0..max_pitch {
        let mut sum = 0.0f32;
        for j in 0..len {
            sum += x[j] * y[i + j];
        }
        xcorr[i] = sum;
    }
}

/// `celt_fir_c()` for the float build.
///
/// `x` holds `ord` samples of history followed by the `n` samples to filter,
/// which is how the reference indexes before the frame start.
fn celt_fir(x: &[f32], num: &[f32], y: &mut [f32], n: usize, ord: usize) {
    let mut rnum = [0.0f32; LPC_ORDER];
    for i in 0..ord {
        rnum[i] = num[ord - i - 1];
    }
    for i in 0..n {
        let mut sum = x[ord + i];
        for (j, &r) in rnum.iter().take(ord).enumerate() {
            sum += r * x[i + j];
        }
        y[i] = sum;
    }
}

/// `silk_energy_FLP()`: double accumulation, 4x unrolled.
fn silk_energy_flp(data: &[f32]) -> f64 {
    let mut result = 0.0f64;
    let mut i = 0;
    while i + 4 <= data.len() {
        result += data[i] as f64 * data[i] as f64
            + data[i + 1] as f64 * data[i + 1] as f64
            + data[i + 2] as f64 * data[i + 2] as f64
            + data[i + 3] as f64 * data[i + 3] as f64;
        i += 4;
    }
    while i < data.len() {
        result += data[i] as f64 * data[i] as f64;
        i += 1;
    }
    result
}

/// `silk_inner_product_FLP()`: double accumulation, 4x unrolled.
fn silk_inner_product_flp(a: &[f32], b: &[f32]) -> f64 {
    let mut result = 0.0f64;
    let mut i = 0;
    while i + 4 <= a.len() {
        result += a[i] as f64 * b[i] as f64
            + a[i + 1] as f64 * b[i + 1] as f64
            + a[i + 2] as f64 * b[i + 2] as f64
            + a[i + 3] as f64 * b[i + 3] as f64;
        i += 4;
    }
    while i < a.len() {
        result += a[i] as f64 * b[i] as f64;
        i += 1;
    }
    result
}

/// `silk_burg_analysis()` from `dnn/burg.c`.
fn silk_burg_analysis(
    a: &mut [f32; LPC_ORDER],
    x: &[f32],
    min_inv_gain: f32,
    subfr_length: usize,
    nb_subfr: usize,
    d: usize,
) -> f32 {
    const SILK_MAX_ORDER_LPC: usize = 16;
    const FIND_LPC_COND_FAC: f32 = 1e-5;
    let mut c0 = silk_energy_flp(x);
    let mut c_first_row = [0.0f64; SILK_MAX_ORDER_LPC];
    let mut c_last_row = [0.0f64; SILK_MAX_ORDER_LPC];
    let mut caf = [0.0f64; SILK_MAX_ORDER_LPC + 1];
    let mut cab = [0.0f64; SILK_MAX_ORDER_LPC + 1];
    let mut af = [0.0f64; SILK_MAX_ORDER_LPC];
    for s in 0..nb_subfr {
        let x_ptr = &x[s * subfr_length..];
        for n in 1..d + 1 {
            c_first_row[n - 1] +=
                silk_inner_product_flp(&x_ptr[..subfr_length - n], &x_ptr[n..subfr_length]);
        }
    }
    c_last_row.copy_from_slice(&c_first_row);

    cab[0] = c0 + FIND_LPC_COND_FAC as f64 * c0 + 1e-9f64;
    caf[0] = cab[0];
    let mut inv_gain = 1.0f64;
    let mut reached_max_gain = false;
    for n in 0..d {
        for s in 0..nb_subfr {
            let x_ptr = &x[s * subfr_length..];
            let mut tmp1 = x_ptr[n] as f64;
            let mut tmp2 = x_ptr[subfr_length - n - 1] as f64;
            for k in 0..n {
                c_first_row[k] -= (x_ptr[n] * x_ptr[n - k - 1]) as f64;
                c_last_row[k] -= (x_ptr[subfr_length - n - 1] * x_ptr[subfr_length - n + k]) as f64;
                let atmp = af[k];
                tmp1 += x_ptr[n - k - 1] as f64 * atmp;
                tmp2 += x_ptr[subfr_length - n + k] as f64 * atmp;
            }
            for k in 0..=n {
                caf[k] -= tmp1 * x_ptr[n - k] as f64;
                cab[k] -= tmp2 * x_ptr[subfr_length - n + k - 1] as f64;
            }
        }
        let mut tmp1 = c_first_row[n];
        let mut tmp2 = c_last_row[n];
        for k in 0..n {
            let atmp = af[k];
            tmp1 += c_last_row[n - k - 1] * atmp;
            tmp2 += c_first_row[n - k - 1] * atmp;
        }
        caf[n + 1] = tmp1;
        cab[n + 1] = tmp2;

        let mut num = cab[n + 1];
        let mut nrg_b = cab[0];
        let mut nrg_f = caf[0];
        for k in 0..n {
            let atmp = af[k];
            num += cab[n - k] * atmp;
            nrg_b += cab[k + 1] * atmp;
            nrg_f += caf[k + 1] * atmp;
        }
        let mut rc = -2.0 * num / (nrg_f + nrg_b);
        let tmp1 = inv_gain * (1.0 - rc * rc);
        if tmp1 <= min_inv_gain as f64 {
            rc = (1.0 - min_inv_gain as f64 / inv_gain).sqrt();
            if num > 0.0 {
                rc = -rc;
            }
            inv_gain = min_inv_gain as f64;
            reached_max_gain = true;
        } else {
            inv_gain = tmp1;
        }
        for k in 0..(n + 1) >> 1 {
            let tmp1 = af[k];
            let tmp2 = af[n - k - 1];
            af[k] = tmp1 + rc * tmp2;
            af[n - k - 1] = tmp2 + rc * tmp1;
        }
        af[n] = rc;
        if reached_max_gain {
            for k in n + 1..d {
                af[k] = 0.0;
            }
            break;
        }
        for k in 0..=n + 1 {
            let tmp1 = caf[k];
            let idx = (n as isize - k as isize + 1) as usize;
            caf[k] += rc * cab[idx];
            cab[idx] += rc * tmp1;
        }
    }

    let mut nrg_f;
    if reached_max_gain {
        for k in 0..d {
            a[k] = -af[k] as f32;
        }
        for s in 0..nb_subfr {
            c0 -= silk_energy_flp(&x[s * subfr_length..s * subfr_length + d]);
        }
        nrg_f = c0 * inv_gain;
    } else {
        nrg_f = caf[0];
        let mut tmp1 = 1.0f64;
        for k in 0..d {
            let atmp = af[k];
            nrg_f += caf[k + 1] * atmp;
            tmp1 += atmp * atmp;
            a[k] = -atmp as f32;
        }
        nrg_f -= FIND_LPC_COND_FAC as f64 * c0 * tmp1;
    }
    0.0f32.max(nrg_f as f32)
}

fn compute_burg_cepstrum(
    pcm: &[f32],
    burg_cepstrum: &mut [f32],
    len: usize,
    order: usize,
    tables: &LpcNetTables,
    fft: &KissFft,
) {
    let mut burg_in = [0.0f32; FRAME_SIZE];
    let mut burg_lpc = [0.0f32; LPC_ORDER];
    for i in 0..len - 1 {
        burg_in[i] = pcm[i + 1] - 0.85 * pcm[i];
    }
    let mut g = silk_burg_analysis(&mut burg_lpc, &burg_in[..len - 1], 1e-3, len - 1, 1, order);
    g /= (len - 2 * (order - 1)) as f32;
    let mut x = [0.0f32; WINDOW_SIZE];
    x[0] = 1.0;
    for i in 0..order {
        x[i + 1] = (-(burg_lpc[i] as f64) * 0.995f64.powf((i + 1) as f64)) as f32;
    }
    let mut lpc_fft = [Cpx::ZERO; FREQ_SIZE];
    forward_transform(fft, &mut lpc_fft, &x);
    let mut eburg = [0.0f32; NB_BANDS];
    compute_band_energy_inverse(&mut eburg, &lpc_fft);
    for i in 0..NB_BANDS {
        eburg[i] = (eburg[i] as f64
            * (0.45
                * g as f64
                * (1.0f32 / (WINDOW_SIZE * WINDOW_SIZE * WINDOW_SIZE) as f32) as f64))
            as f32;
    }
    let mut ly = [0.0f32; NB_BANDS];
    let mut log_max = -2.0f32;
    let mut follow = -2.0f32;
    for i in 0..NB_BANDS {
        ly[i] = (1e-2f64 + eburg[i] as f64).log10() as f32;
        ly[i] = (log_max - 8.0).max((follow - 2.5).max(ly[i]));
        log_max = log_max.max(ly[i]);
        follow = (follow - 2.5).max(ly[i]);
    }
    dct(burg_cepstrum, &ly, tables);
    burg_cepstrum[0] += -4.0;
}

fn burg_cepstral_analysis(
    ceps: &mut [f32; 2 * NB_BANDS],
    x: &[f32],
    tables: &LpcNetTables,
    fft: &KissFft,
) {
    compute_burg_cepstrum(
        x,
        &mut ceps[..NB_BANDS],
        FRAME_SIZE / 2,
        LPC_ORDER,
        tables,
        fft,
    );
    compute_burg_cepstrum(
        &x[FRAME_SIZE / 2..],
        &mut ceps[NB_BANDS..],
        FRAME_SIZE / 2,
        LPC_ORDER,
        tables,
        fft,
    );
    for i in 0..NB_BANDS {
        let c0 = ceps[i];
        let c1 = ceps[NB_BANDS + i];
        ceps[i] = 0.5 * (c0 + c1);
        ceps[NB_BANDS + i] = c0 - c1;
    }
}

// ---------------------------------------------------------------------------
// Pitch DNN (`dnn/pitchdnn.c`).
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct PitchDnnState {
    gru_state: [f32; GRU_1_STATE_SIZE],
    xcorr_mem1: [f32; (NB_XCORR_FEATURES + 2) * 2],
    xcorr_mem2: [f32; (NB_XCORR_FEATURES + 2) * 2 * 8],
}

impl PitchDnnState {
    fn new() -> Self {
        PitchDnnState {
            gru_state: [0.0; GRU_1_STATE_SIZE],
            xcorr_mem1: [0.0; (NB_XCORR_FEATURES + 2) * 2],
            xcorr_mem2: [0.0; (NB_XCORR_FEATURES + 2) * 2 * 8],
        }
    }
}

/// `compute_pitchdnn()`: returns the pitch estimate in the log domain.
fn compute_pitchdnn(
    model: &PitchDnnModel,
    st: &mut PitchDnnState,
    if_features: &[f32],
    xcorr_features: &[f32],
) -> f32 {
    let mut if1_out = [0.0f32; DENSE_IF_UPSAMPLER_1_OUT_SIZE];
    let mut downsampler_in = [0.0f32; NB_XCORR_FEATURES + DENSE_IF_UPSAMPLER_2_OUT_SIZE];
    let mut downsampler_out = [0.0f32; DENSE_DOWNSAMPLER_OUT_SIZE];
    let mut conv1_tmp1 = [0.0f32; (NB_XCORR_FEATURES + 2) * 8];
    let mut conv1_tmp2 = [0.0f32; (NB_XCORR_FEATURES + 2) * 8];
    let mut output = [0.0f32; DENSE_FINAL_UPSAMPLER_OUT_SIZE];

    dense(
        &model.dense_if_upsampler_1,
        &mut if1_out,
        if_features,
        Activation::Tanh,
    );
    dense(
        &model.dense_if_upsampler_2,
        &mut downsampler_in[NB_XCORR_FEATURES..],
        &if1_out,
        Activation::Tanh,
    );
    conv1_tmp1[1..1 + NB_XCORR_FEATURES].copy_from_slice(xcorr_features);
    conv2d(
        &model.conv2d_1,
        &mut conv1_tmp2[1..],
        &mut st.xcorr_mem1,
        &conv1_tmp1,
        NB_XCORR_FEATURES,
        NB_XCORR_FEATURES + 2,
        Activation::Tanh,
    );
    conv2d(
        &model.conv2d_2,
        &mut downsampler_in,
        &mut st.xcorr_mem2,
        &conv1_tmp2,
        NB_XCORR_FEATURES,
        NB_XCORR_FEATURES,
        Activation::Tanh,
    );
    dense(
        &model.dense_downsampler,
        &mut downsampler_out,
        &downsampler_in,
        Activation::Tanh,
    );
    gru(
        &model.gru_1_input,
        &model.gru_1_recurrent,
        &mut st.gru_state,
        &downsampler_out,
    );
    dense(
        &model.dense_final_upsampler,
        &mut output,
        &st.gru_state,
        Activation::Linear,
    );
    let mut pos = 0;
    let mut maxval = -1.0f32;
    for (i, &v) in output.iter().enumerate().take(180) {
        if v > maxval {
            pos = i;
            maxval = v;
        }
    }
    let mut sum = 0.0f32;
    let mut count = 0.0f32;
    for i in pos.saturating_sub(2)..=179.min(pos + 2) {
        let p = (output[i] as f64).exp() as f32;
        sum += p * i as f32;
        count += p;
    }
    (1.0 / 60.0) * (sum / count) - 1.5
}

// ---------------------------------------------------------------------------
// LPCNet encoder state (`LPCNetEncState` in `dnn/lpcnet_private.h`).
// ---------------------------------------------------------------------------

struct LpcNetEncState {
    pitchdnn: PitchDnnState,
    analysis_mem: [f32; OVERLAP_SIZE],
    mem_preemph: f32,
    prev_if: [Cpx; PITCH_IF_MAX_FREQ],
    if_features: [f32; PITCH_IF_FEATURES],
    xcorr_features: [f32; NB_XCORR_FEATURES],
    dnn_pitch: f32,
    pitch_mem: [f32; LPC_ORDER],
    pitch_filt: f32,
    exc_buf: [f32; PITCH_BUF_SIZE],
    lp_buf: [f32; PITCH_BUF_SIZE],
    lp_mem: [f32; 4],
    lpc: [f32; LPC_ORDER],
    features: [f32; NB_TOTAL_FEATURES],
}

impl LpcNetEncState {
    fn new() -> Self {
        LpcNetEncState {
            pitchdnn: PitchDnnState::new(),
            analysis_mem: [0.0; OVERLAP_SIZE],
            mem_preemph: 0.0,
            prev_if: [Cpx::ZERO; PITCH_IF_MAX_FREQ],
            if_features: [0.0; PITCH_IF_FEATURES],
            xcorr_features: [0.0; NB_XCORR_FEATURES],
            dnn_pitch: 0.0,
            pitch_mem: [0.0; LPC_ORDER],
            pitch_filt: 0.0,
            exc_buf: [0.0; PITCH_BUF_SIZE],
            lp_buf: [0.0; PITCH_BUF_SIZE],
            lp_mem: [0.0; 4],
            lpc: [0.0; LPC_ORDER],
            features: [0.0; NB_TOTAL_FEATURES],
        }
    }

    /// `lpcnet_encoder_reset()`.
    fn reset(&mut self) {
        *self = LpcNetEncState::new();
    }

    fn frame_analysis(
        &mut self,
        x_out: &mut [Cpx; FREQ_SIZE],
        ex: &mut [f32; NB_BANDS],
        input: &[f32; FRAME_SIZE],
        tables: &LpcNetTables,
        fft: &KissFft,
    ) {
        let mut x = [0.0f32; WINDOW_SIZE];
        x[..OVERLAP_SIZE].copy_from_slice(&self.analysis_mem);
        x[OVERLAP_SIZE..].copy_from_slice(input);
        self.analysis_mem.copy_from_slice(input);
        apply_window(&mut x, tables);
        forward_transform(fft, x_out, &x);
        lpcn_compute_band_energy(ex, x_out);
    }

    /// `compute_frame_features()`.
    fn compute_frame_features(
        &mut self,
        input: &[f32; FRAME_SIZE],
        tables: &LpcNetTables,
        fft: &KissFft,
        pitch: &PitchDnnModel,
    ) {
        let mut aligned_in = [0.0f32; FRAME_SIZE];
        aligned_in[..80].copy_from_slice(&self.analysis_mem[OVERLAP_SIZE - 80..]);
        let mut x_fft = [Cpx::ZERO; FREQ_SIZE];
        let mut ex = [0.0f32; NB_BANDS];
        self.frame_analysis(&mut x_fft, &mut ex, input, tables, fft);

        self.if_features[0] = ((1.0 / 64.0)
            * (10.0 * celt_log10(1e-15 + x_fft[0].r * x_fft[0].r) - 6.0))
            .clamp(-1.0, 1.0);
        for i in 1..PITCH_IF_MAX_FREQ {
            let prod = cmulc(x_fft[i], self.prev_if[i]);
            let norm_1 =
                (1.0f64 / ((1e-15f32 + prod.r * prod.r + prod.i * prod.i) as f64).sqrt()) as f32;
            self.if_features[3 * i - 2] = prod.r * norm_1;
            self.if_features[3 * i - 1] = prod.i * norm_1;
            self.if_features[3 * i] = ((1.0 / 64.0)
                * (10.0 * celt_log10(1e-15 + x_fft[i].r * x_fft[i].r + x_fft[i].i * x_fft[i].i)
                    - 6.0))
                .clamp(-1.0, 1.0);
        }
        self.prev_if.copy_from_slice(&x_fft[..PITCH_IF_MAX_FREQ]);

        let mut ly = [0.0f32; NB_BANDS];
        let mut log_max = -2.0f32;
        let mut follow = -2.0f32;
        for i in 0..NB_BANDS {
            ly[i] = celt_log10(1e-2 + ex[i]);
            ly[i] = (log_max - 8.0).max((follow - 2.5).max(ly[i]));
            log_max = log_max.max(ly[i]);
            follow = (follow - 2.5).max(ly[i]);
        }
        let mut feats = [0.0f32; NB_BANDS];
        dct(&mut feats, &ly, tables);
        self.features[..NB_BANDS].copy_from_slice(&feats);
        self.features[0] -= 4.0;
        lpc_from_cepstrum(&mut self.lpc, &self.features[..NB_BANDS], tables, fft);
        self.features[NB_BANDS + 2..NB_BANDS + 2 + LPC_ORDER].copy_from_slice(&self.lpc);

        self.exc_buf.copy_within(FRAME_SIZE.., 0);
        self.lp_buf.copy_within(FRAME_SIZE.., 0);
        aligned_in[80..].copy_from_slice(&input[..FRAME_SIZE - 80]);
        let mut x = [0.0f32; FRAME_SIZE + LPC_ORDER];
        x[..LPC_ORDER].copy_from_slice(&self.pitch_mem);
        x[LPC_ORDER..].copy_from_slice(&aligned_in);
        self.pitch_mem
            .copy_from_slice(&aligned_in[FRAME_SIZE - LPC_ORDER..]);
        celt_fir(
            &x,
            &self.lpc,
            &mut self.lp_buf[PITCH_MAX_PERIOD..],
            FRAME_SIZE,
            LPC_ORDER,
        );
        for i in 0..FRAME_SIZE {
            self.exc_buf[PITCH_MAX_PERIOD + i] =
                self.lp_buf[PITCH_MAX_PERIOD + i] + 0.7 * self.pitch_filt;
            self.pitch_filt = self.lp_buf[PITCH_MAX_PERIOD + i];
        }
        biquad_in_place(
            &mut self.lp_buf[PITCH_MAX_PERIOD..PITCH_MAX_PERIOD + FRAME_SIZE],
            &mut self.lp_mem,
        );

        let ener0 = celt_inner_prod(
            &self.exc_buf[PITCH_MAX_PERIOD..PITCH_MAX_PERIOD + FRAME_SIZE],
            &self.exc_buf[PITCH_MAX_PERIOD..PITCH_MAX_PERIOD + FRAME_SIZE],
        );
        let mut ener1 =
            celt_inner_prod(&self.exc_buf[..FRAME_SIZE], &self.exc_buf[..FRAME_SIZE]) as f64;
        let mut xcorr = [0.0f32; PITCH_MAX_PERIOD];
        {
            let (before, after) = self.exc_buf.split_at(PITCH_MAX_PERIOD);
            let _ = before;
            celt_pitch_xcorr(
                after,
                &self.exc_buf[..],
                &mut xcorr,
                FRAME_SIZE,
                NB_XCORR_FEATURES,
            );
        }
        let mut ener_norm = [0.0f32; NB_XCORR_FEATURES];
        for i in 0..NB_XCORR_FEATURES {
            let ener = (1.0f64 + ener0 as f64 + ener1) as f32;
            self.xcorr_features[i] = 2.0 * xcorr[i];
            ener_norm[i] = ener;
            ener1 += self.exc_buf[i + FRAME_SIZE] as f64 * self.exc_buf[i + FRAME_SIZE] as f64
                - self.exc_buf[i] as f64 * self.exc_buf[i] as f64;
        }
        for i in 0..NB_XCORR_FEATURES {
            self.xcorr_features[i] /= ener_norm[i];
        }

        self.dnn_pitch = compute_pitchdnn(
            pitch,
            &mut self.pitchdnn,
            &self.if_features,
            &self.xcorr_features,
        );
        let pitch_period = (0.5
            + 256.0 / 2f64.powf((1.0 / 60.0) * ((self.dnn_pitch as f64 + 1.5) * 60.0)))
        .floor() as i32;

        // The reference uses the unclamped period and can read before the
        // pitch buffer; clamp instead of reproducing that out-of-bounds read.
        let lag = pitch_period.clamp(0, PITCH_MAX_PERIOD as i32) as usize;
        let xx = celt_inner_prod(
            &self.lp_buf[PITCH_MAX_PERIOD..PITCH_MAX_PERIOD + FRAME_SIZE],
            &self.lp_buf[PITCH_MAX_PERIOD..PITCH_MAX_PERIOD + FRAME_SIZE],
        );
        let yy = celt_inner_prod(
            &self.lp_buf[PITCH_MAX_PERIOD - lag..PITCH_MAX_PERIOD - lag + FRAME_SIZE],
            &self.lp_buf[PITCH_MAX_PERIOD - lag..PITCH_MAX_PERIOD - lag + FRAME_SIZE],
        );
        let xy = celt_inner_prod(
            &self.lp_buf[PITCH_MAX_PERIOD..PITCH_MAX_PERIOD + FRAME_SIZE],
            &self.lp_buf[PITCH_MAX_PERIOD - lag..PITCH_MAX_PERIOD - lag + FRAME_SIZE],
        );
        let mut frame_corr = xy as f64 / ((1.0f32 + xx * yy) as f64).sqrt();
        frame_corr = (1.0f64 + ((5.0f32 * frame_corr as f32) as f64).exp()).ln()
            / (1.0f64 + (5.0f64).exp()).ln();
        self.features[NB_BANDS] = self.dnn_pitch;
        self.features[NB_BANDS + 1] = frame_corr as f32 - 0.5;
    }

    /// `lpcnet_compute_single_frame_features_float()`.
    fn compute_single_frame_features(
        &mut self,
        pcm: &[f32; FRAME_SIZE],
        out: &mut [f32; NB_TOTAL_FEATURES],
        tables: &LpcNetTables,
        fft: &KissFft,
        pitch: &PitchDnnModel,
    ) {
        let mut x = *pcm;
        preemphasis(&mut x, &mut self.mem_preemph, pcm, 0.85, FRAME_SIZE);
        self.compute_frame_features(&x, tables, fft, pitch);
        out.copy_from_slice(&self.features);
    }
}

/// `biquad()` from `dnn/lpcnet_enc.c`, applied in place.
fn biquad_in_place(buf: &mut [f32], mem: &mut [f32]) {
    const B: [f32; 2] = [-0.84946, 1.0];
    const A: [f32; 2] = [-1.54220, 0.70781];
    let mut mem0 = mem[0];
    let mut mem1 = mem[1];
    for v in buf.iter_mut() {
        let xi = *v;
        let yi = xi + mem0;
        let mem00 = mem0;
        mem0 = (B[0] - A[0]) * xi + mem1 - A[0] * mem0;
        mem1 = (B[1] - A[1]) * xi + 1e-30f32 - A[1] * mem00;
        *v = yi;
    }
    mem[0] = mem0;
    mem[1] = mem1;
}

// ---------------------------------------------------------------------------
// FARGAN (`dnn/fargan.c`).
// ---------------------------------------------------------------------------

struct FarganState {
    cont_initialized: bool,
    deemph_mem: f32,
    pitch_buf: [f32; PITCH_MAX_PERIOD],
    cond_conv1_state: [f32; COND_NET_FCONV1_STATE_SIZE],
    fwc0_mem: [f32; SIG_NET_FWC0_STATE_SIZE],
    gru1_state: [f32; SIG_NET_GRU1_STATE_SIZE],
    gru2_state: [f32; SIG_NET_GRU2_STATE_SIZE],
    gru3_state: [f32; SIG_NET_GRU3_STATE_SIZE],
    last_period: i32,
}

impl FarganState {
    fn new() -> Self {
        let mut st = FarganState {
            cont_initialized: false,
            deemph_mem: 0.0,
            pitch_buf: [0.0; PITCH_MAX_PERIOD],
            cond_conv1_state: [0.0; COND_NET_FCONV1_STATE_SIZE],
            fwc0_mem: [0.0; SIG_NET_FWC0_STATE_SIZE],
            gru1_state: [0.0; SIG_NET_GRU1_STATE_SIZE],
            gru2_state: [0.0; SIG_NET_GRU2_STATE_SIZE],
            gru3_state: [0.0; SIG_NET_GRU3_STATE_SIZE],
            last_period: 0,
        };
        st.reset();
        st
    }

    /// `fargan_reset()`: clears everything from `cont_initialized` on.
    fn reset(&mut self) {
        self.cont_initialized = false;
        self.deemph_mem = 0.0;
        self.pitch_buf = [0.0; PITCH_MAX_PERIOD];
        self.cond_conv1_state = [0.0; COND_NET_FCONV1_STATE_SIZE];
        self.fwc0_mem = [0.0; SIG_NET_FWC0_STATE_SIZE];
        self.gru1_state = [0.0; SIG_NET_GRU1_STATE_SIZE];
        self.gru2_state = [0.0; SIG_NET_GRU2_STATE_SIZE];
        self.gru3_state = [0.0; SIG_NET_GRU3_STATE_SIZE];
        self.last_period = 0;
    }
}

fn fargan_period(features: &[f32]) -> i32 {
    let period = (0.5
        + 256.0 / 2f64.powf((1.0 / 60.0) * ((features[NB_BANDS] as f64 + 1.5) * 60.0)))
    .floor() as i32;
    period.clamp(PITCH_MIN_PERIOD as i32, PITCH_MAX_PERIOD as i32)
}

fn compute_fargan_cond(
    model: &FarganModel,
    st: &mut FarganState,
    cond: &mut [f32; COND_NET_FDENSE2_OUT_SIZE],
    features: &[f32],
    period: i32,
) {
    let mut dense_in = [0.0f32; NB_FEATURES + COND_NET_PEMBED_OUT_SIZE];
    let mut conv1_in = [0.0f32; COND_NET_FCONV1_IN_SIZE];
    let mut fdense2_in = [0.0f32; COND_NET_FCONV1_IN_SIZE * 2];
    let idx = (period - PITCH_MIN_PERIOD as i32).clamp(0, 223) as usize;
    dense_in[NB_FEATURES..].copy_from_slice(
        &model.cond_net_pembed.float_weights
            [idx * COND_NET_PEMBED_OUT_SIZE..(idx + 1) * COND_NET_PEMBED_OUT_SIZE],
    );
    dense_in[..NB_FEATURES].copy_from_slice(&features[..NB_FEATURES]);
    dense(
        &model.cond_net_fdense1,
        &mut conv1_in,
        &dense_in,
        Activation::Tanh,
    );
    conv1d(
        &model.cond_net_fconv1,
        &mut fdense2_in,
        &mut st.cond_conv1_state,
        &conv1_in,
        COND_NET_FCONV1_IN_SIZE,
        Activation::Tanh,
    );
    dense(&model.cond_net_fdense2, cond, &fdense2_in, Activation::Tanh);
}

fn run_fargan_subframe(
    model: &FarganModel,
    st: &mut FarganState,
    pcm: &mut [f32],
    cond: &[f32],
    period: i32,
) {
    let mut fwc0_in = [0.0f32; SIG_NET_INPUT_SIZE];
    let mut gru1_in = [0.0f32; SIG_NET_FWC0_CONV_OUT_SIZE + 2 * FARGAN_SUBFRAME_SIZE];
    let mut gru2_in = [0.0f32; SIG_NET_GRU1_OUT_SIZE + 2 * FARGAN_SUBFRAME_SIZE];
    let mut gru3_in = [0.0f32; SIG_NET_GRU2_OUT_SIZE + 2 * FARGAN_SUBFRAME_SIZE];
    let mut pred = [0.0f32; FARGAN_SUBFRAME_SIZE + 4];
    let mut prev = [0.0f32; FARGAN_SUBFRAME_SIZE];
    let mut pitch_gate = [0.0f32; 4];
    let mut skip_cat = [0.0f32; 688];
    let mut skip_out = [0.0f32; 128];

    let mut gain = [0.0f32; 1];
    dense(
        &model.sig_net_cond_gain_dense,
        &mut gain,
        cond,
        Activation::Linear,
    );
    let gain = (gain[0] as f64).exp() as f32;
    let gain_1 = 1.0 / (1e-5 + gain);

    let mut pos = PITCH_MAX_PERIOD as i32 - period - 2;
    for p in pred.iter_mut() {
        let v = gain_1 * st.pitch_buf[pos.max(0) as usize];
        *p = v.clamp(-1.0, 1.0);
        pos += 1;
        if pos == PITCH_MAX_PERIOD as i32 {
            pos -= period;
        }
    }
    for i in 0..FARGAN_SUBFRAME_SIZE {
        prev[i] =
            (gain_1 * st.pitch_buf[PITCH_MAX_PERIOD - FARGAN_SUBFRAME_SIZE + i]).clamp(-1.0, 1.0);
    }

    fwc0_in[..FARGAN_COND_SIZE].copy_from_slice(&cond[..FARGAN_COND_SIZE]);
    fwc0_in[FARGAN_COND_SIZE..FARGAN_COND_SIZE + FARGAN_SUBFRAME_SIZE + 4].copy_from_slice(&pred);
    fwc0_in[FARGAN_COND_SIZE + FARGAN_SUBFRAME_SIZE + 4..].copy_from_slice(&prev);

    conv1d(
        &model.sig_net_fwc0_conv,
        &mut gru1_in[..SIG_NET_FWC0_CONV_OUT_SIZE],
        &mut st.fwc0_mem,
        &fwc0_in,
        SIG_NET_INPUT_SIZE,
        Activation::Tanh,
    );
    glu_in_place(
        &model.sig_net_fwc0_glu_gate,
        &mut gru1_in[..SIG_NET_FWC0_CONV_OUT_SIZE],
    );

    dense(
        &model.sig_net_gain_dense_out,
        &mut pitch_gate,
        &gru1_in[..SIG_NET_FWC0_CONV_OUT_SIZE],
        Activation::Sigmoid,
    );

    for i in 0..FARGAN_SUBFRAME_SIZE {
        gru1_in[SIG_NET_FWC0_CONV_OUT_SIZE + i] = pitch_gate[0] * pred[i + 2];
    }
    gru1_in[SIG_NET_FWC0_CONV_OUT_SIZE + FARGAN_SUBFRAME_SIZE..].copy_from_slice(&prev);
    gru(
        &model.sig_net_gru1_input,
        &model.sig_net_gru1_recurrent,
        &mut st.gru1_state,
        &gru1_in,
    );
    glu(
        &model.sig_net_gru1_glu_gate,
        &mut gru2_in[..SIG_NET_GRU1_OUT_SIZE],
        &st.gru1_state,
    );

    for i in 0..FARGAN_SUBFRAME_SIZE {
        gru2_in[SIG_NET_GRU1_OUT_SIZE + i] = pitch_gate[1] * pred[i + 2];
    }
    gru2_in[SIG_NET_GRU1_OUT_SIZE + FARGAN_SUBFRAME_SIZE..].copy_from_slice(&prev);
    gru(
        &model.sig_net_gru2_input,
        &model.sig_net_gru2_recurrent,
        &mut st.gru2_state,
        &gru2_in,
    );
    glu(
        &model.sig_net_gru2_glu_gate,
        &mut gru3_in[..SIG_NET_GRU2_OUT_SIZE],
        &st.gru2_state,
    );

    for i in 0..FARGAN_SUBFRAME_SIZE {
        gru3_in[SIG_NET_GRU2_OUT_SIZE + i] = pitch_gate[2] * pred[i + 2];
    }
    gru3_in[SIG_NET_GRU2_OUT_SIZE + FARGAN_SUBFRAME_SIZE..].copy_from_slice(&prev);
    gru(
        &model.sig_net_gru3_input,
        &model.sig_net_gru3_recurrent,
        &mut st.gru3_state,
        &gru3_in,
    );
    {
        let mut tmp = [0.0f32; SIG_NET_GRU3_OUT_SIZE];
        glu(&model.sig_net_gru3_glu_gate, &mut tmp, &st.gru3_state);
        skip_cat[288..288 + SIG_NET_GRU3_OUT_SIZE].copy_from_slice(&tmp);
    }

    skip_cat[..SIG_NET_GRU1_OUT_SIZE].copy_from_slice(&gru2_in[..SIG_NET_GRU1_OUT_SIZE]);
    skip_cat[SIG_NET_GRU1_OUT_SIZE..SIG_NET_GRU1_OUT_SIZE + SIG_NET_GRU2_OUT_SIZE]
        .copy_from_slice(&gru3_in[..SIG_NET_GRU2_OUT_SIZE]);
    skip_cat[416..416 + SIG_NET_FWC0_CONV_OUT_SIZE]
        .copy_from_slice(&gru1_in[..SIG_NET_FWC0_CONV_OUT_SIZE]);
    for i in 0..FARGAN_SUBFRAME_SIZE {
        skip_cat[608 + i] = pitch_gate[3] * pred[i + 2];
    }
    skip_cat[648..].copy_from_slice(&prev);

    dense(
        &model.sig_net_skip_dense,
        &mut skip_out,
        &skip_cat,
        Activation::Tanh,
    );
    glu_in_place(&model.sig_net_skip_glu_gate, &mut skip_out);
    dense(
        &model.sig_net_sig_dense_out,
        pcm,
        &skip_out,
        Activation::Tanh,
    );
    for v in pcm[..FARGAN_SUBFRAME_SIZE].iter_mut() {
        *v *= gain;
    }

    st.pitch_buf.copy_within(FARGAN_SUBFRAME_SIZE.., 0);
    st.pitch_buf[PITCH_MAX_PERIOD - FARGAN_SUBFRAME_SIZE..]
        .copy_from_slice(&pcm[..FARGAN_SUBFRAME_SIZE]);
    fargan_deemphasis_array(pcm, &mut st.deemph_mem);
}

fn fargan_deemphasis_array(pcm: &mut [f32], deemph_mem: &mut f32) {
    for v in pcm.iter_mut() {
        *v += FARGAN_DEEMPHASIS * *deemph_mem;
        *deemph_mem = *v;
    }
}

/// `compute_glu()` when the output aliases the input.
fn glu_in_place(layer: &Linear, data: &mut [f32]) {
    let n = layer.nb_outputs;
    let mut act = vec![0.0f32; n];
    dense(layer, &mut act, &data[..n], Activation::Sigmoid);
    for (v, a) in data[..n].iter_mut().zip(act.iter()) {
        *v *= *a;
    }
}

/// `fargan_cont()`: initialize the vocoder from the last 20 ms of PCM and
/// five feature vectors.
fn fargan_cont(model: &FarganModel, st: &mut FarganState, pcm0: &[f32], features0: &[f32]) {
    st.reset();
    let mut cond = [0.0f32; COND_NET_FDENSE2_OUT_SIZE];
    let mut x0 = [0.0f32; FARGAN_CONT_SAMPLES];
    let mut dummy = [0.0f32; FARGAN_SUBFRAME_SIZE];
    let mut period = 0i32;
    for i in 0..CONT_VECTORS {
        let features = &features0[i * NB_FEATURES..];
        st.last_period = period;
        period = fargan_period(features);
        compute_fargan_cond(model, st, &mut cond, features, period);
    }
    x0[0] = 0.0;
    for i in 1..FARGAN_CONT_SAMPLES {
        x0[i] = pcm0[i] - FARGAN_DEEMPHASIS * pcm0[i - 1];
    }
    st.pitch_buf[PITCH_MAX_PERIOD - FARGAN_FRAME_SIZE..].copy_from_slice(&x0[..FARGAN_FRAME_SIZE]);
    st.cont_initialized = true;
    for i in 0..FARGAN_NB_SUBFRAMES {
        let last_period = st.last_period;
        run_fargan_subframe(
            model,
            st,
            &mut dummy,
            &cond[i * FARGAN_COND_SIZE..(i + 1) * FARGAN_COND_SIZE],
            last_period,
        );
        st.pitch_buf[PITCH_MAX_PERIOD - FARGAN_SUBFRAME_SIZE..].copy_from_slice(
            &x0[FARGAN_FRAME_SIZE + i * FARGAN_SUBFRAME_SIZE
                ..FARGAN_FRAME_SIZE + (i + 1) * FARGAN_SUBFRAME_SIZE],
        );
    }
    st.deemph_mem = pcm0[FARGAN_CONT_SAMPLES - 1];
}

/// `fargan_synthesize()`: one 10 ms frame of 160 samples.
fn fargan_synthesize(
    model: &FarganModel,
    st: &mut FarganState,
    pcm: &mut [f32; FARGAN_FRAME_SIZE],
    features: &[f32],
) {
    let period = fargan_period(features);
    let mut cond = [0.0f32; COND_NET_FDENSE2_OUT_SIZE];
    compute_fargan_cond(model, st, &mut cond, features, period);
    let last = st.last_period;
    for subframe in 0..FARGAN_NB_SUBFRAMES {
        run_fargan_subframe(
            model,
            st,
            &mut pcm[subframe * FARGAN_SUBFRAME_SIZE..(subframe + 1) * FARGAN_SUBFRAME_SIZE],
            &cond[subframe * FARGAN_COND_SIZE..(subframe + 1) * FARGAN_COND_SIZE],
            last,
        );
    }
    st.last_period = period;
}

// ---------------------------------------------------------------------------
// PLC feature prediction (`compute_plc_pred()` in `dnn/lpcnet_plc.c`).
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct PlcNetState {
    gru1_state: [f32; PLC_GRU1_STATE_SIZE],
    gru2_state: [f32; PLC_GRU2_STATE_SIZE],
}

impl Default for PlcNetState {
    fn default() -> Self {
        PlcNetState {
            gru1_state: [0.0; PLC_GRU1_STATE_SIZE],
            gru2_state: [0.0; PLC_GRU2_STATE_SIZE],
        }
    }
}

fn compute_plc_pred(model: &PlcModel, net: &mut PlcNetState, out: &mut [f32], input: &[f32; 57]) {
    let mut tmp = [0.0f32; PLC_DENSE_IN_OUT_SIZE];
    dense(&model.plc_dense_in, &mut tmp, input, Activation::Tanh);
    gru(
        &model.plc_gru1_input,
        &model.plc_gru1_recurrent,
        &mut net.gru1_state,
        &tmp,
    );
    gru(
        &model.plc_gru2_input,
        &model.plc_gru2_recurrent,
        &mut net.gru2_state,
        &net.gru1_state,
    );
    dense(
        &model.plc_dense_out,
        out,
        &net.gru2_state,
        Activation::Linear,
    );
}

// ---------------------------------------------------------------------------
// LPCNet PLC state machine (`dnn/lpcnet_plc.c`).
// ---------------------------------------------------------------------------

const ATT_TABLE: [f32; 10] = [0.0, 0.0, -0.2, -0.2, -0.4, -0.4, -0.8, -0.8, -1.6, -1.6];

/// LPCNet deep-PLC engine: feature prediction, FEC feature queue and FARGAN
/// synthesis, primed by decoded 16 kHz history.
///
/// One instance is mono; with two channels the mono concealment is
/// duplicated, like the CELT path of the reference does for stereo.
pub struct DredPlc {
    model: Arc<DredAudioModel>,
    fft: KissFft,
    channels: usize,
    enc: LpcNetEncState,
    plc_net: PlcNetState,
    plc_bak: [PlcNetState; 2],
    fargan: FarganState,
    fec: Vec<[f32; NB_FEATURES]>,
    fec_read_pos: usize,
    fec_fill_pos: usize,
    fec_skip: usize,
    analysis_gap: bool,
    analysis_pos: usize,
    predict_pos: usize,
    pcm: [f32; PLC_BUF_SIZE],
    blend: bool,
    features: [f32; NB_TOTAL_FEATURES],
    cont_features: [f32; CONT_VECTORS * NB_FEATURES],
    loss_count: i32,
}

impl DredPlc {
    /// Create a PLC engine for one stream.
    ///
    /// `channels` must be 1 or 2; the synthesis itself is mono.
    pub fn new(model: Arc<DredAudioModel>, channels: usize) -> Result<Self> {
        if channels == 0 || channels > 2 {
            return Err(Error::InvalidConfig);
        }
        let fft = KissFft::new(&model.tables);
        let mut plc = DredPlc {
            model,
            fft,
            channels,
            enc: LpcNetEncState::new(),
            plc_net: PlcNetState::default(),
            plc_bak: [PlcNetState::default(), PlcNetState::default()],
            fargan: FarganState::new(),
            fec: vec![[0.0; NB_FEATURES]; PLC_MAX_FEC],
            fec_read_pos: 0,
            fec_fill_pos: 0,
            fec_skip: 0,
            analysis_gap: true,
            analysis_pos: PLC_BUF_SIZE,
            predict_pos: PLC_BUF_SIZE,
            pcm: [0.0; PLC_BUF_SIZE],
            blend: false,
            features: [0.0; NB_TOTAL_FEATURES],
            cont_features: [0.0; CONT_VECTORS * NB_FEATURES],
            loss_count: 0,
        };
        plc.reset();
        Ok(plc)
    }

    /// Number of interleaved channels written by [`DredPlc::recover`].
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// `lpcnet_plc_reset()`: drop all history and pending FEC features.
    pub fn reset(&mut self) {
        self.fec = vec![[0.0; NB_FEATURES]; PLC_MAX_FEC];
        self.fec_read_pos = 0;
        self.fec_fill_pos = 0;
        self.fec_skip = 0;
        self.reset_state();
    }

    /// `lpcnet_plc_reset_state()`: drop the synthesis history but keep the
    /// queued FEC features.  Used when (re)priming the concealment from a
    /// decoder's PCM history before consuming DRED features.
    pub fn reset_state(&mut self) {
        self.analysis_gap = true;
        self.analysis_pos = PLC_BUF_SIZE;
        self.predict_pos = PLC_BUF_SIZE;
        self.pcm = [0.0; PLC_BUF_SIZE];
        self.blend = false;
        self.features = [0.0; NB_TOTAL_FEATURES];
        self.cont_features = [0.0; CONT_VECTORS * NB_FEATURES];
        self.loss_count = 0;
        self.plc_net = PlcNetState::default();
        self.plc_bak = [PlcNetState::default(), PlcNetState::default()];
        self.enc.reset();
        self.fargan.reset();
    }

    /// Feed decoded 16 kHz PCM history, as `lpcnet_plc_update()` does for
    /// every good SILK frame. `pcm` must be a multiple of 160 samples.
    pub fn update(&mut self, pcm: &[i16]) -> Result<()> {
        if pcm.len() % FRAME_SIZE != 0 {
            return Err(Error::InvalidConfig);
        }
        for frame in pcm.chunks_exact(FRAME_SIZE) {
            self.update_frame(frame);
        }
        Ok(())
    }

    fn update_frame(&mut self, frame: &[i16]) {
        if self.analysis_pos >= FRAME_SIZE {
            self.analysis_pos -= FRAME_SIZE;
        } else {
            self.analysis_gap = true;
        }
        if self.predict_pos >= FRAME_SIZE {
            self.predict_pos -= FRAME_SIZE;
        }
        self.pcm.copy_within(FRAME_SIZE.., 0);
        for (o, v) in self.pcm[PLC_BUF_SIZE - FRAME_SIZE..].iter_mut().zip(frame) {
            *o = *v as f32 / 32768.0;
        }
        self.loss_count = 0;
        self.blend = false;
    }

    /// `lpcnet_plc_fec_clear()`.
    pub fn fec_clear(&mut self) {
        self.fec_read_pos = 0;
        self.fec_fill_pos = 0;
        self.fec_skip = 0;
    }

    /// Whether queued FEC features are waiting to be consumed
    /// (`fec_fill_pos > fec_read_pos`).  The reference uses this test to decide
    /// when the deep PLC replaces the regular concealment.
    pub fn has_pending_fec(&self) -> bool {
        self.fec_fill_pos > self.fec_read_pos
    }

    /// `lpcnet_plc_fec_add()`: queue one 20-value feature frame, or a skip
    /// slot when `features` is `None`.
    pub fn fec_add(&mut self, features: Option<&[f32]>) -> Result<()> {
        match features {
            None => self.fec_skip += 1,
            Some(f) => {
                if f.len() < NB_FEATURES || self.fec_fill_pos >= PLC_MAX_FEC {
                    return Err(Error::InvalidConfig);
                }
                self.fec[self.fec_fill_pos].copy_from_slice(&f[..NB_FEATURES]);
                self.fec_fill_pos += 1;
            }
        }
        Ok(())
    }

    /// Reproduce the DRED FEC feature selection of `opus_decode_native()`:
    /// pick the feature frames covering `frame_size` samples at
    /// `sample_rate`, starting `sample_offset` samples before the packet, for
    /// a payload whose redundancy starts at `dred_offset` (2.5 ms units) and
    /// holds `nb_latents` vectors.
    #[allow(clippy::too_many_arguments)]
    pub fn add_dred_features(
        &mut self,
        features: &DredFeatures,
        nb_latents: usize,
        dred_offset: i32,
        sample_offset: i32,
        frame_size: usize,
        sample_rate: usize,
    ) -> Result<()> {
        if nb_latents > 26 || sample_rate < 100 {
            return Err(Error::InvalidConfig);
        }
        let f10 = sample_rate / 100;
        // if blend==0, the last PLC call was "update" and we need two extra
        // 10 ms frames.
        let init_frames = if self.blend { 0i32 } else { 2i32 };
        let features_per_frame = (frame_size / f10).max(1);
        let needed = init_frames as usize + features_per_frame;
        let base =
            ((sample_offset + dred_offset * f10 as i32 / 4) as f32 / f10 as f32).floor() as i32;
        let available = 4 * nb_latents as i32;
        for i in 0..needed {
            // Floor instead of rounding: the 5 ms overlap compensates for
            // the missing 0.5 rounding offset.
            let feature_offset = init_frames - i as i32 - 2 + base;
            if feature_offset >= 0 && feature_offset < available {
                let off = feature_offset as usize * NB_FEATURES;
                self.fec_add(Some(&features.data[off..off + NB_FEATURES]))?;
            } else if feature_offset >= 0 {
                self.fec_add(None)?;
            }
        }
        Ok(())
    }

    fn queue_features(&mut self) {
        self.cont_features.copy_within(NB_FEATURES.., 0);
        self.cont_features[(CONT_VECTORS - 1) * NB_FEATURES..]
            .copy_from_slice(&self.features[..NB_FEATURES]);
    }

    fn get_fec_or_pred(&mut self) -> bool {
        if self.fec_read_pos != self.fec_fill_pos && self.fec_skip == 0 {
            let mut plc_features = [0.0f32; 2 * NB_BANDS + NB_FEATURES + 1];
            let mut discard = [0.0f32; NB_FEATURES];
            let frame = self.fec[self.fec_read_pos];
            self.features[..NB_FEATURES].copy_from_slice(&frame);
            self.fec_read_pos += 1;
            // Update PLC state using FEC, so without Burg features.
            plc_features[2 * NB_BANDS..2 * NB_BANDS + NB_FEATURES].copy_from_slice(&frame);
            plc_features[2 * NB_BANDS + NB_FEATURES] = -1.0;
            compute_plc_pred(
                &self.model.plc,
                &mut self.plc_net,
                &mut discard,
                &plc_features,
            );
            true
        } else {
            let zeros = [0.0f32; 2 * NB_BANDS + NB_FEATURES + 1];
            compute_plc_pred(
                &self.model.plc,
                &mut self.plc_net,
                &mut self.features,
                &zeros,
            );
            if self.fec_skip > 0 {
                self.fec_skip -= 1;
            }
            false
        }
    }

    /// `lpcnet_plc_conceal()`: one 10 ms concealed frame.
    pub fn conceal_frame(&mut self) -> [i16; FRAME_SIZE] {
        if !self.blend {
            let mut count = 0;
            if self.analysis_gap {
                self.enc.reset();
            }
            if self.predict_pos == 0 {
                self.plc_net = PlcNetState::default();
            } else {
                self.plc_net = self.plc_bak[0].clone();
            }
            while self.analysis_pos + FRAME_SIZE <= PLC_BUF_SIZE {
                let mut x = [0.0f32; FRAME_SIZE];
                let mut plc_features = [0.0f32; 2 * NB_BANDS + NB_FEATURES + 1];
                for i in 0..FRAME_SIZE {
                    x[i] = 32768.0 * self.pcm[self.analysis_pos + i];
                }
                burg_cepstral_analysis(
                    (&mut plc_features[..2 * NB_BANDS]).try_into().unwrap(),
                    &x,
                    &self.model.tables,
                    &self.fft,
                );
                self.enc.compute_single_frame_features(
                    &x,
                    &mut self.features,
                    &self.model.tables,
                    &self.fft,
                    &self.model.pitch,
                );
                if (!self.analysis_gap || count > 0) && self.analysis_pos >= self.predict_pos {
                    self.queue_features();
                    plc_features[2 * NB_BANDS..2 * NB_BANDS + NB_FEATURES]
                        .copy_from_slice(&self.features[..NB_FEATURES]);
                    plc_features[2 * NB_BANDS + NB_FEATURES] = 1.0;
                    self.plc_bak[0] = self.plc_bak[1].clone();
                    self.plc_bak[1] = self.plc_net.clone();
                    compute_plc_pred(
                        &self.model.plc,
                        &mut self.plc_net,
                        &mut self.features,
                        &plc_features,
                    );
                }
                self.analysis_pos += FRAME_SIZE;
                count += 1;
            }
            self.plc_bak[0] = self.plc_bak[1].clone();
            self.plc_bak[1] = self.plc_net.clone();
            self.get_fec_or_pred();
            self.queue_features();
            self.plc_bak[0] = self.plc_bak[1].clone();
            self.plc_bak[1] = self.plc_net.clone();
            self.get_fec_or_pred();
            self.queue_features();
            fargan_cont(
                &self.model.fargan,
                &mut self.fargan,
                &self.pcm[PLC_BUF_SIZE - FARGAN_CONT_SAMPLES..],
                &self.cont_features,
            );
            self.analysis_gap = false;
        }
        self.plc_bak[0] = self.plc_bak[1].clone();
        self.plc_bak[1] = self.plc_net.clone();
        if self.get_fec_or_pred() {
            self.loss_count = 0;
        } else {
            self.loss_count += 1;
        }
        if self.loss_count >= 10 {
            self.features[0] = (-15.0f32)
                .max(self.features[0] + ATT_TABLE[9] - 2.0 * (self.loss_count - 9) as f32);
        } else {
            self.features[0] =
                (-15.0f32).max(self.features[0] + ATT_TABLE[self.loss_count as usize]);
        }
        let mut pcm = [0i16; FRAME_SIZE];
        {
            let mut fpcm = [0.0f32; FARGAN_FRAME_SIZE];
            fargan_synthesize(
                &self.model.fargan,
                &mut self.fargan,
                &mut fpcm,
                &self.features[..NB_FEATURES],
            );
            for (o, v) in pcm.iter_mut().zip(fpcm.iter()) {
                let v = (32768.0 * v).clamp(-32767.0, 32767.0);
                *o = (0.5 + v as f64).floor() as i32 as i16;
            }
        }
        self.queue_features();
        if self.analysis_pos >= FRAME_SIZE {
            self.analysis_pos -= FRAME_SIZE;
        } else {
            self.analysis_gap = true;
        }
        self.predict_pos = PLC_BUF_SIZE;
        self.pcm.copy_within(FRAME_SIZE.., 0);
        for (o, v) in self.pcm[PLC_BUF_SIZE - FRAME_SIZE..]
            .iter_mut()
            .zip(pcm.iter())
        {
            *o = *v as f32 / 32768.0;
        }
        self.blend = true;
        pcm
    }

    /// Conceal `samples` samples per channel, writing interleaved float PCM in
    /// `[-1, 1]` at [`DRED_PLC_SAMPLE_RATE`]. Returns the number of samples
    /// written per channel.
    pub fn recover(&mut self, out: &mut [f32], samples: usize) -> Result<usize> {
        let needed = samples
            .checked_mul(self.channels)
            .ok_or(Error::InvalidConfig)?;
        if out.len() < needed {
            return Err(Error::InvalidConfig);
        }
        let mut produced = 0;
        while produced < samples {
            let pcm = self.conceal_frame();
            let n = (samples - produced).min(FRAME_SIZE);
            for i in 0..n {
                let v = pcm[i] as f32 / 32768.0;
                for c in 0..self.channels {
                    out[(produced + i) * self.channels + c] = v;
                }
            }
            produced += n;
        }
        Ok(samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_rejects_short_and_unknown_input() {
        assert!(matches!(
            DredAudioModel::load(b"DRED"),
            Err(Error::Truncated)
        ));
        let mut data = vec![0u8; 16];
        data[..8].copy_from_slice(b"DREDAUD1");
        assert!(matches!(
            DredAudioModel::load(&data),
            Err(Error::Unsupported)
        ));
    }

    #[test]
    fn blob_rejects_truncated_record() {
        let mut data = Vec::new();
        data.extend_from_slice(b"DREDAUD1");
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&1u32.to_le_bytes());
        data.push(0); // f32
        data.push(3); // name len
        data.extend_from_slice(b"abc");
        data.extend_from_slice(&2u32.to_le_bytes());
        data.extend_from_slice(&0u32.to_le_bytes()); // only one of two values
        assert!(matches!(DredAudioModel::load(&data), Err(Error::Truncated)));
    }

    #[test]
    fn plcmodel_shape() {
        // The blob carries the model; without it every layer lookup fails.
        // This test documents the expected failure mode of an empty blob.
        let mut data = Vec::new();
        data.extend_from_slice(b"DREDAUD1");
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            DredAudioModel::load(&data),
            Err(Error::InvalidPacket)
        ));
    }

    // ------------------------------------------------------------------
    // Reference comparison. The model blob and the fixture directory are
    // produced outside the repo (see docs/DRED.md); both tests are ignored
    // unless the environment provides them:
    //
    //   DRED_AUDIO_MODEL=/tmp/dred-audio/model.bin
    //   DRED_AUDIO_REF_DIR=/tmp/dred-audio/ref
    // ------------------------------------------------------------------

    fn ref_path(name: &str) -> std::path::PathBuf {
        std::env::var_os(name)
            .unwrap_or_else(|| panic!("{name} must point at the reference data"))
            .into()
    }

    fn read_file(dir: &std::path::Path, name: &str) -> Vec<u8> {
        std::fs::read(dir.join(name)).unwrap()
    }

    fn as_f32(data: &[u8]) -> Vec<f32> {
        data.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn as_i16(data: &[u8]) -> Vec<i16> {
        data.chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    /// (max absolute deviation, its index, count of differing values)
    fn deviation(actual: &[f32], expected: &[f32]) -> (f32, usize, usize) {
        assert_eq!(actual.len(), expected.len());
        let mut worst = (0.0f32, 0usize);
        let mut differing = 0;
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            let d = (a - e).abs();
            if d > 0.0 {
                differing += 1;
            }
            if d > worst.0 {
                worst = (d, i);
            }
        }
        (worst.0, worst.1, differing)
    }

    fn load_model() -> Arc<DredAudioModel> {
        Arc::new(DredAudioModel::load_file(ref_path("DRED_AUDIO_MODEL")).unwrap())
    }

    #[test]
    #[ignore = "needs DRED_AUDIO_MODEL and DRED_AUDIO_REF_DIR"]
    fn reference_analysis_frontend() {
        let model = load_model();
        let fft = KissFft::new(&model.tables);
        let dir = ref_path("DRED_AUDIO_REF_DIR");
        let frames = as_f32(&read_file(&dir, "frames.f32"));
        let expected = as_f32(&read_file(&dir, "features.f32"));
        let mut enc = LpcNetEncState::new();
        let mut worst = (0.0f32, 0usize, 0usize, 0usize);
        for k in 0..frames.len() / FRAME_SIZE {
            let frame: [f32; FRAME_SIZE] = frames[k * FRAME_SIZE..(k + 1) * FRAME_SIZE]
                .try_into()
                .unwrap();
            let mut out = [0.0f32; NB_TOTAL_FEATURES];
            enc.compute_single_frame_features(&frame, &mut out, &model.tables, &fft, &model.pitch);
            let d = deviation(
                &out,
                &expected[k * NB_TOTAL_FEATURES..(k + 1) * NB_TOTAL_FEATURES],
            );

            if d.0 > worst.0 {
                worst = (d.0, d.1, d.2, k);
            }
        }
        eprintln!(
            "features: max deviation {:e} at index {} (frame {}), {} values differ",
            worst.0, worst.1, worst.3, worst.2
        );
        assert!(worst.0 <= 1e-4, "features deviate: {:e}", worst.0);
    }

    #[test]
    #[ignore = "needs DRED_AUDIO_MODEL and DRED_AUDIO_REF_DIR"]
    fn reference_burg() {
        let model = load_model();
        let fft = KissFft::new(&model.tables);
        let dir = ref_path("DRED_AUDIO_REF_DIR");
        let frames = as_f32(&read_file(&dir, "frames.f32"));
        let expected = as_f32(&read_file(&dir, "burg.f32"));
        let mut worst = (0.0f32, 0usize, 0usize, 0usize);
        for k in 0..frames.len() / FRAME_SIZE {
            let frame = &frames[k * FRAME_SIZE..(k + 1) * FRAME_SIZE];
            let mut out = [0.0f32; 2 * NB_BANDS];
            burg_cepstral_analysis(&mut out, frame, &model.tables, &fft);
            let d = deviation(&out, &expected[k * 2 * NB_BANDS..(k + 1) * 2 * NB_BANDS]);
            if d.0 > worst.0 {
                worst = (d.0, d.1, d.2, k);
            }
        }
        eprintln!(
            "burg: max deviation {:e} at index {} (frame {}), {} values differ",
            worst.0, worst.1, worst.3, worst.2
        );
        assert!(worst.0 <= 1e-4, "burg deviates: {:e}", worst.0);
    }

    #[test]
    #[ignore = "needs DRED_AUDIO_MODEL and DRED_AUDIO_REF_DIR"]
    fn reference_fargan() {
        let model = load_model();
        let dir = ref_path("DRED_AUDIO_REF_DIR");
        let pcm0 = as_f32(&read_file(&dir, "fargan_cont_pcm.f32"));
        let features0 = as_f32(&read_file(&dir, "fargan_cont_features.f32"));
        let feats = as_f32(&read_file(&dir, "fargan_features.f32"));
        let expected = as_f32(&read_file(&dir, "fargan.f32"));
        let mut st = FarganState::new();
        fargan_cont(&model.fargan, &mut st, &pcm0, &features0);
        let mut worst = (0.0f32, 0usize, 0usize, 0usize);
        for k in 0..feats.len() / NB_FEATURES {
            let mut pcm = [0.0f32; FARGAN_FRAME_SIZE];
            fargan_synthesize(
                &model.fargan,
                &mut st,
                &mut pcm,
                &feats[k * NB_FEATURES..(k + 1) * NB_FEATURES],
            );
            let d = deviation(
                &pcm,
                &expected[k * FARGAN_FRAME_SIZE..(k + 1) * FARGAN_FRAME_SIZE],
            );
            if d.0 > worst.0 {
                worst = (d.0, d.1, d.2, k);
            }
        }
        eprintln!(
            "fargan: max deviation {:e} at index {} (frame {}), {} values differ",
            worst.0, worst.1, worst.3, worst.2
        );
        assert!(worst.0 <= 5e-4, "fargan deviates: {:e}", worst.0);
    }

    #[test]
    #[ignore = "needs DRED_AUDIO_MODEL and DRED_AUDIO_REF_DIR"]
    fn reference_plc() {
        let model = load_model();
        let dir = ref_path("DRED_AUDIO_REF_DIR");
        let prime = as_i16(&read_file(&dir, "prime_pcm.i16"));
        let fec = as_f32(&read_file(&dir, "fec_features.f32"));
        let expected = as_i16(&read_file(&dir, "conceal.i16"));
        let mut plc = DredPlc::new(model, 1).unwrap();
        plc.update(&prime).unwrap();
        plc.fec_clear();
        for f in fec.chunks_exact(NB_FEATURES) {
            plc.fec_add(Some(f)).unwrap();
        }
        let mut exact = 0usize;
        let mut total = 0usize;
        let mut max_diff = 0i32;
        for k in 0..expected.len() / FRAME_SIZE {
            let pcm = plc.conceal_frame();
            for i in 0..FRAME_SIZE {
                let e = expected[k * FRAME_SIZE + i] as i32;
                let a = pcm[i] as i32;
                let d = (a - e).abs();
                if d == 0 {
                    exact += 1;
                }
                max_diff = max_diff.max(d);
                total += 1;
            }
        }
        eprintln!("plc: {exact}/{total} samples identical, max sample difference {max_diff}");
        // Bit-exact against a reference built without FP contraction; a
        // reference built with GCC's default contraction differs by a few
        // LSB per sample after several recursive frames.
        assert!(
            max_diff <= 32,
            "PLC output differs from the reference: {max_diff}"
        );
    }
}
