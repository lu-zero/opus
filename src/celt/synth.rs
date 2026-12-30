//! Inverse MDCT, overlap-add, post-filter and output-rate conversion.

use std::sync::OnceLock;

use super::tables::BAND_EDGES;

pub const DEEMPHASIS: f32 = 27853.0 / 32768.0;

/// Number of output history samples kept between frames.
pub const HISTORY_SIZE: usize = 2048;
/// Extra room for the current frame (at most 20 ms) before trimming.
const HISTORY_CAPACITY: usize = HISTORY_SIZE + 960;
/// Largest CELT frame at 48 kHz (20 ms).
const MAX_FRAME_SIZE: usize = 960;
/// Largest spectrum including QEXT extra bands.
const MAX_SPECTRUM: usize = 240 * 8;
/// Largest FFT needed by the half-size DCT-IV IMDCT (H/2 for H <= 960).
const MAX_FFT: usize = 480;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostFilter {
    pub period: i32,
    pub gain: f32,
    pub tapset: usize,
}

impl Default for PostFilter {
    fn default() -> Self {
        Self {
            period: 0,
            gain: 0.0,
            tapset: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SynthState {
    pub history: [[f32; HISTORY_CAPACITY]; 2],
    pub history_len: [usize; 2],
    pub tails: [[f32; 60]; 2],
    pub raw_tail: [[f32; 120]; 2],
    pub post_previous: PostFilter,
    pub post_current: PostFilter,
    pub deemphasis: [f32; 2],
}

impl Default for SynthState {
    fn default() -> Self {
        Self {
            history: [[0.0; HISTORY_CAPACITY]; 2],
            history_len: [0; 2],
            tails: [[0.0; 60]; 2],
            raw_tail: [[0.0; 120]; 2],
            post_previous: PostFilter::default(),
            post_current: PostFilter::default(),
            deemphasis: [0.0; 2],
        }
    }
}

impl SynthState {
    pub fn history_slice(&self, channel: usize) -> Vec<f32> {
        self.history[channel][..self.history_len[channel]].to_vec()
    }

    pub fn set_history(&mut self, channel: usize, values: &[f32]) {
        let start = values.len().saturating_sub(HISTORY_SIZE);
        let kept = &values[start..];
        self.history[channel][..kept.len()].copy_from_slice(kept);
        self.history_len[channel] = kept.len();
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    #[inline]
    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }

    #[inline]
    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    #[inline]
    fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }
}

#[derive(Clone, Copy)]
struct StageTwiddles {
    tw1: [Complex; 120],
    tw2: [Complex; 120],
    tw3: [Complex; 120],
}

struct MdctTrig {
    /// `exp(-2*pi*i*k/480)` for k = 0..479.
    tw480: [Complex; 480],
    /// Pre-rotations for H = 120, 240, 480, 960.
    pre: [[Complex; MAX_FFT]; 4],
    /// Post-rotations for H = 120, 240, 480, 960.
    post: [[Complex; MAX_FFT]; 4],
    /// Contiguous stage twiddles for FFT sizes 480, 240, 120, 60 and 30.
    stages: [StageTwiddles; 5],
}

static MDCT_TRIG: OnceLock<MdctTrig> = OnceLock::new();

fn mdct_trig() -> &'static MdctTrig {
    MDCT_TRIG.get_or_init(|| {
        let mut tw480 = [Complex::default(); 480];
        for (k, slot) in tw480.iter_mut().enumerate() {
            let angle = -2.0 * std::f32::consts::PI * k as f32 / 480.0;
            *slot = Complex::new(angle.cos(), angle.sin());
        }
        let mut pre = [[Complex::default(); MAX_FFT]; 4];
        let mut post = [[Complex::default(); MAX_FFT]; 4];
        for (idx, &h) in [120usize, 240, 480, 960].iter().enumerate() {
            for n in 0..h / 2 {
                let angle = -std::f32::consts::PI * (n as f32 + 0.25) / h as f32;
                pre[idx][n] = Complex::new(angle.cos(), angle.sin());
            }
            for k in 0..h / 2 {
                let angle = -std::f32::consts::PI * k as f32 / h as f32;
                post[idx][k] = Complex::new(angle.cos(), angle.sin());
            }
        }
        let mut stages = [StageTwiddles {
            tw1: [Complex::default(); 120],
            tw2: [Complex::default(); 120],
            tw3: [Complex::default(); 120],
        }; 5];
        for (idx, &n) in [480usize, 240, 120, 60, 30].iter().enumerate() {
            for k in 0..n {
                let angle = -2.0 * std::f32::consts::PI * k as f32 / n as f32;
                let w = Complex::new(angle.cos(), angle.sin());
                if k < 120 {
                    stages[idx].tw1[k] = w;
                }
                let k2 = 2 * k;
                if k < 120 && k2 < n {
                    let angle2 = -2.0 * std::f32::consts::PI * k2 as f32 / n as f32;
                    stages[idx].tw2[k] = Complex::new(angle2.cos(), angle2.sin());
                }
                let k3 = 3 * k;
                if k < 120 && k3 < n {
                    let angle3 = -2.0 * std::f32::consts::PI * k3 as f32 / n as f32;
                    stages[idx].tw3[k] = Complex::new(angle3.cos(), angle3.sin());
                }
            }
        }
        MdctTrig {
            tw480,
            pre,
            post,
            stages,
        }
    })
}

#[inline]
fn stage_index(n: usize) -> Option<usize> {
    match n {
        480 => Some(0),
        240 => Some(1),
        120 => Some(2),
        60 => Some(3),
        30 => Some(4),
        _ => None,
    }
}

#[inline]
fn size_index(h: usize) -> Option<usize> {
    match h {
        120 => Some(0),
        240 => Some(1),
        480 => Some(2),
        960 => Some(3),
        _ => None,
    }
}

#[inline]
fn fft_twiddle(trig: &MdctTrig, n: usize, k: usize) -> Complex {
    if n != 0 && 480 % n == 0 {
        trig.tw480[k * (480 / n)]
    } else {
        let angle = -2.0 * std::f32::consts::PI * k as f32 / n as f32;
        Complex::new(angle.cos(), angle.sin())
    }
}

const COS_2PI_3: f32 = -0.5;
const SIN_2PI_3: f32 = -0.866_025_4;
const COS_2PI_5: f32 = 0.309_016_99;
const SIN_2PI_5: f32 = -0.951_056_5;
const COS_4PI_5: f32 = -0.809_017;
const SIN_4PI_5: f32 = -0.587_785_25;

#[inline]
fn dft3(x0: Complex, x1: Complex, x2: Complex) -> [Complex; 3] {
    let out0 = x0.add(x1).add(x2);
    let sum = x1.add(x2);
    let diff = x1.sub(x2);
    let base = x0.add(Complex::new(COS_2PI_3 * sum.re, COS_2PI_3 * sum.im));
    // W = c + i*s; out1 = base + i*s*diff, out2 = base - i*s*diff
    // i*(s*diff) = (-s*diff.im, s*diff.re)
    let rot = Complex::new(-SIN_2PI_3 * diff.im, SIN_2PI_3 * diff.re);
    [out0, base.add(rot), base.sub(rot)]
}

#[inline]
fn dft5(x0: Complex, x1: Complex, x2: Complex, x3: Complex, x4: Complex) -> [Complex; 5] {
    let a1 = x1.add(x4);
    let b1 = x1.sub(x4);
    let a2 = x2.add(x3);
    let b2 = x2.sub(x3);
    let out0 = x0.add(a1).add(a2);
    let c1a1 = Complex::new(COS_2PI_5 * a1.re, COS_2PI_5 * a1.im);
    let c2a2 = Complex::new(COS_4PI_5 * a2.re, COS_4PI_5 * a2.im);
    let si1 = Complex::new(SIN_2PI_5 * b1.re, SIN_2PI_5 * b1.im);
    let si2 = Complex::new(SIN_4PI_5 * b2.re, SIN_4PI_5 * b2.im);
    // i * z = (-z.im, z.re)
    let i1 = Complex::new(-si1.im, si1.re);
    let i2 = Complex::new(-si2.im, si2.re);
    let base1 = x0.add(c1a1).add(c2a2);
    let out1 = base1.add(i1).add(i2);
    let out4 = base1.sub(i1).sub(i2);
    let c2a1 = Complex::new(COS_4PI_5 * a1.re, COS_4PI_5 * a1.im);
    let c1a2 = Complex::new(COS_2PI_5 * a2.re, COS_2PI_5 * a2.im);
    let si2b = Complex::new(SIN_4PI_5 * b1.re, SIN_4PI_5 * b1.im);
    let si1b = Complex::new(SIN_2PI_5 * b2.re, SIN_2PI_5 * b2.im);
    let i2b = Complex::new(-si2b.im, si2b.re);
    let i1b = Complex::new(-si1b.im, si1b.re);
    let base2 = x0.add(c2a1).add(c1a2);
    let out2 = base2.add(i2b).sub(i1b);
    let out3 = base2.sub(i2b).add(i1b);
    [out0, out1, out2, out3, out4]
}

/// In-place output mixed-radix forward FFT of lengths dividing 480 (60, 120,
/// 240, 480), using precomputed twiddles.  `input` is strided by `stride` and
/// starts at `offset`; `output` receives `n` contiguous values.
#[allow(clippy::too_many_arguments)]
fn fft_rec_impl(
    input: &[Complex],
    offset: usize,
    stride: usize,
    n: usize,
    output: &mut [Complex],
    trig: &MdctTrig,
    use_simd: bool,
) {
    if n <= 1 {
        output[0] = input[offset];
        return;
    }
    if n <= 5 {
        match n {
            2 => {
                let x0 = input[offset];
                let x1 = input[offset + stride];
                output[0] = x0.add(x1);
                output[1] = x0.sub(x1);
            }
            3 => {
                let x0 = input[offset];
                let x1 = input[offset + stride];
                let x2 = input[offset + 2 * stride];
                output[..3].copy_from_slice(&dft3(x0, x1, x2));
            }
            4 => {
                let x0 = input[offset];
                let x1 = input[offset + stride];
                let x2 = input[offset + 2 * stride];
                let x3 = input[offset + 3 * stride];
                let t0 = x0.add(x2);
                let t1 = x0.sub(x2);
                let t2 = x1.add(x3);
                let t3 = x1.sub(x3);
                output[0] = t0.add(t2);
                output[2] = t0.sub(t2);
                output[1] = Complex::new(t1.re + t3.im, t1.im - t3.re);
                output[3] = Complex::new(t1.re - t3.im, t1.im + t3.re);
            }
            5 => {
                let x0 = input[offset];
                let x1 = input[offset + stride];
                let x2 = input[offset + 2 * stride];
                let x3 = input[offset + 3 * stride];
                let x4 = input[offset + 4 * stride];
                output[..5].copy_from_slice(&dft5(x0, x1, x2, x3, x4));
            }
            _ => unreachable!(),
        }
        return;
    }
    let r = if n % 4 == 0 {
        4
    } else if n % 2 == 0 {
        2
    } else if n % 3 == 0 {
        3
    } else if n % 5 == 0 {
        5
    } else {
        // Direct DFT fallback for unusual sizes.
        for k in 0..n {
            let mut sum = Complex::default();
            for j in 0..n {
                sum = sum.add(input[offset + j * stride].mul(fft_twiddle(trig, n, (j * k) % n)));
            }
            output[k] = sum;
        }
        return;
    };
    let m = n / r;
    for s in 0..r {
        fft_rec_impl(
            input,
            offset + s * stride,
            stride * r,
            m,
            &mut output[s * m..(s + 1) * m],
            trig,
            use_simd,
        );
    }

    let stage = stage_index(n);
    if r == 2 {
        if let Some(idx) = stage {
            let tw = &trig.stages[idx];
            let mut k0 = 0usize;
            #[cfg(target_arch = "aarch64")]
            if use_simd && m >= 4 {
                unsafe {
                    k0 = combine_radix2_neon(output, m, tw);
                }
            }
            let _ = use_simd;
            while k0 < m {
                let v0 = output[k0];
                let v1 = if k0 == 0 {
                    output[m + k0]
                } else {
                    output[m + k0].mul(tw.tw1[k0])
                };
                output[k0] = v0.add(v1);
                output[m + k0] = v0.sub(v1);
                k0 += 1;
            }
        } else {
            for k0 in 0..m {
                let v0 = output[k0];
                let v1 = output[m + k0].mul(fft_twiddle(trig, n, k0));
                output[k0] = v0.add(v1);
                output[m + k0] = v0.sub(v1);
            }
        }
        return;
    }
    if r == 4 {
        if let Some(idx) = stage {
            let tw = &trig.stages[idx];
            let mut k0 = 0usize;
            #[cfg(target_arch = "aarch64")]
            if use_simd && m >= 4 {
                unsafe {
                    k0 = combine_radix4_neon(output, m, tw);
                }
            }
            let _ = use_simd;
            while k0 < m {
                let y0 = output[k0];
                let y1 = if k0 == 0 {
                    output[m + k0]
                } else {
                    output[m + k0].mul(tw.tw1[k0])
                };
                let y2 = if k0 == 0 {
                    output[2 * m + k0]
                } else {
                    output[2 * m + k0].mul(tw.tw2[k0])
                };
                let y3 = if k0 == 0 {
                    output[3 * m + k0]
                } else {
                    output[3 * m + k0].mul(tw.tw3[k0])
                };
                let a = y0.add(y2);
                let b = y0.sub(y2);
                let c = y1.add(y3);
                let d = y1.sub(y3);
                output[k0] = a.add(c);
                output[m + k0] = Complex::new(b.re + d.im, b.im - d.re);
                output[2 * m + k0] = a.sub(c);
                output[3 * m + k0] = Complex::new(b.re - d.im, b.im + d.re);
                k0 += 1;
            }
        } else {
            for k0 in 0..m {
                let y0 = output[k0];
                let y1 = output[m + k0].mul(fft_twiddle(trig, n, k0));
                let y2 = output[2 * m + k0].mul(fft_twiddle(trig, n, 2 * k0));
                let y3 = output[3 * m + k0].mul(fft_twiddle(trig, n, 3 * k0));
                let a = y0.add(y2);
                let b = y0.sub(y2);
                let c = y1.add(y3);
                let d = y1.sub(y3);
                output[k0] = a.add(c);
                output[m + k0] = Complex::new(b.re + d.im, b.im - d.re);
                output[2 * m + k0] = a.sub(c);
                output[3 * m + k0] = Complex::new(b.re - d.im, b.im + d.re);
            }
        }
        return;
    }
    if r == 3 {
        for k0 in 0..m {
            let t0 = output[k0];
            let t1 = if k0 == 0 {
                output[m + k0]
            } else {
                output[m + k0].mul(fft_twiddle(trig, n, k0))
            };
            let t2 = if k0 == 0 {
                output[2 * m + k0]
            } else {
                output[2 * m + k0].mul(fft_twiddle(trig, n, 2 * k0))
            };
            let d = dft3(t0, t1, t2);
            output[k0] = d[0];
            output[m + k0] = d[1];
            output[2 * m + k0] = d[2];
        }
    } else {
        for k0 in 0..m {
            let mut tmp = [Complex::default(); 5];
            for (s, slot) in tmp.iter_mut().enumerate().take(r) {
                let v = output[s * m + k0];
                *slot = if s == 0 || k0 == 0 {
                    v
                } else {
                    v.mul(fft_twiddle(trig, n, s * k0))
                };
            }
            let d = dft5(tmp[0], tmp[1], tmp[2], tmp[3], tmp[4]);
            for u in 0..5 {
                output[k0 + m * u] = d[u];
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn combine_radix2_neon(output: &mut [Complex], m: usize, tw: &StageTwiddles) -> usize {
    use std::arch::aarch64::*;
    let mut k0 = 0usize;
    let out_ptr = output.as_mut_ptr();
    while k0 + 4 <= m {
        let a = vld2q_f32(out_ptr.add(k0) as *const f32);
        let b = vld2q_f32(out_ptr.add(m + k0) as *const f32);
        let wt = vld2q_f32(tw.tw1.as_ptr().add(k0) as *const f32);
        let wr = wt.0;
        let wi = wt.1;
        let br = b.0;
        let bi = b.1;
        let vr = vsubq_f32(vmulq_f32(br, wr), vmulq_f32(bi, wi));
        let vi = vaddq_f32(vmulq_f32(br, wi), vmulq_f32(bi, wr));
        let or = vaddq_f32(a.0, vr);
        let oi = vaddq_f32(a.1, vi);
        let sr = vsubq_f32(a.0, vr);
        let si = vsubq_f32(a.1, vi);
        vst2q_f32(out_ptr.add(k0) as *mut f32, float32x4x2_t(or, oi));
        vst2q_f32(out_ptr.add(m + k0) as *mut f32, float32x4x2_t(sr, si));
        k0 += 4;
    }
    k0
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn combine_radix4_neon(output: &mut [Complex], m: usize, tw: &StageTwiddles) -> usize {
    use std::arch::aarch64::*;
    let mut k0 = 0usize;
    let out_ptr = output.as_mut_ptr();
    while k0 + 4 <= m {
        let y0 = vld2q_f32(out_ptr.add(k0) as *const f32);
        let y1 = vld2q_f32(out_ptr.add(m + k0) as *const f32);
        let y2 = vld2q_f32(out_ptr.add(2 * m + k0) as *const f32);
        let y3 = vld2q_f32(out_ptr.add(3 * m + k0) as *const f32);
        let w1 = vld2q_f32(tw.tw1.as_ptr().add(k0) as *const f32);
        let w2 = vld2q_f32(tw.tw2.as_ptr().add(k0) as *const f32);
        let w3 = vld2q_f32(tw.tw3.as_ptr().add(k0) as *const f32);
        let (w1r, w1i) = (w1.0, w1.1);
        let (w2r, w2i) = (w2.0, w2.1);
        let (w3r, w3i) = (w3.0, w3.1);

        let x1r = vsubq_f32(vmulq_f32(y1.0, w1r), vmulq_f32(y1.1, w1i));
        let x1i = vaddq_f32(vmulq_f32(y1.0, w1i), vmulq_f32(y1.1, w1r));
        let x2r = vsubq_f32(vmulq_f32(y2.0, w2r), vmulq_f32(y2.1, w2i));
        let x2i = vaddq_f32(vmulq_f32(y2.0, w2i), vmulq_f32(y2.1, w2r));
        let x3r = vsubq_f32(vmulq_f32(y3.0, w3r), vmulq_f32(y3.1, w3i));
        let x3i = vaddq_f32(vmulq_f32(y3.0, w3i), vmulq_f32(y3.1, w3r));

        let ar = vaddq_f32(y0.0, x2r);
        let ai = vaddq_f32(y0.1, x2i);
        let br = vsubq_f32(y0.0, x2r);
        let bi = vsubq_f32(y0.1, x2i);
        let cr = vaddq_f32(x1r, x3r);
        let ci = vaddq_f32(x1i, x3i);
        let dr = vsubq_f32(x1r, x3r);
        let di = vsubq_f32(x1i, x3i);

        let o0r = vaddq_f32(ar, cr);
        let o0i = vaddq_f32(ai, ci);
        let o1r = vaddq_f32(br, di);
        let o1i = vsubq_f32(bi, dr);
        let o2r = vsubq_f32(ar, cr);
        let o2i = vsubq_f32(ai, ci);
        let o3r = vsubq_f32(br, di);
        let o3i = vaddq_f32(bi, dr);

        vst2q_f32(out_ptr.add(k0) as *mut f32, float32x4x2_t(o0r, o0i));
        vst2q_f32(out_ptr.add(m + k0) as *mut f32, float32x4x2_t(o1r, o1i));
        vst2q_f32(out_ptr.add(2 * m + k0) as *mut f32, float32x4x2_t(o2r, o2i));
        vst2q_f32(out_ptr.add(3 * m + k0) as *mut f32, float32x4x2_t(o3r, o3i));
        k0 += 4;
    }
    k0
}

/// Inverse MDCT with pre/post rotations and a half-size complex FFT, writing
/// into `out`.  `x.len()` must equal `out.len()` and be even.
pub fn inverse_mdct_into(x: &[f32], out: &mut [f32]) {
    inverse_mdct_impl(x, out, true);
}

fn inverse_mdct_impl(x: &[f32], out: &mut [f32], use_simd: bool) {
    let h = x.len();
    assert_eq!(out.len(), h);
    if h == 0 {
        return;
    }
    if h % 2 != 0 {
        // Fallback direct formula (never used by CELT, kept for API safety).
        for j in 0..h {
            let mut sum = 0.0f32;
            for k in 0..h {
                let angle = std::f32::consts::PI / h as f32
                    * (j as f32 + 0.5 + h as f32)
                    * (k as f32 + 0.5);
                sum += x[k] * angle.cos();
            }
            out[j] = sum;
        }
        return;
    }
    let m = h / 2;
    let trig = mdct_trig();
    let idx = size_index(h);
    let mut input = [Complex::default(); MAX_FFT];
    for n in 0..m {
        let re = x[h - 1 - 2 * n];
        let im = -x[2 * n];
        let pre = match idx {
            Some(i) => trig.pre[i][n],
            None => {
                let angle = -std::f32::consts::PI * (n as f32 + 0.25) / h as f32;
                Complex::new(angle.cos(), angle.sin())
            }
        };
        input[n] = Complex::new(re, im).mul(pre);
    }
    let mut transformed = [Complex::default(); MAX_FFT];
    fft_rec_impl(&input, 0, 1, m, &mut transformed, trig, use_simd);
    for k in 0..m {
        let post = match idx {
            Some(i) => trig.post[i][k],
            None => {
                let angle = -std::f32::consts::PI * k as f32 / h as f32;
                Complex::new(angle.cos(), angle.sin())
            }
        };
        let t = transformed[k].mul(post);
        out[2 * k] = t.re;
        out[h - 1 - 2 * k] = t.im;
    }
}

#[cfg(test)]
fn inverse_mdct_scalar(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    inverse_mdct_impl(x, &mut out, false);
    out
}

/// Inverse MDCT convenience wrapper.
#[cfg(test)]
pub fn inverse_mdct(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    inverse_mdct_into(x, &mut out);
    out
}

fn taps(tapset: usize) -> (f32, f32, f32) {
    match tapset {
        1 => (0.4638671875, 0.2680664062, 0.0),
        2 => (0.7998046875, 0.1000976562, 0.0),
        _ => (0.3066406250, 0.2170410156, 0.1296386719),
    }
}

pub(crate) fn comb(x: &[f32], n: usize, period: i32, gain: f32, tapset: usize) -> f32 {
    if gain == 0.0 {
        return 0.0;
    }
    let t = period.max(15) as usize;
    let len = x.len();
    let at = |index: isize| -> f32 {
        if index < 0 {
            0.0
        } else {
            let i = index as usize;
            if i < len {
                x[i]
            } else {
                0.0
            }
        }
    };
    let nn = n;
    let (g0, g1, g2) = taps(tapset);
    let p0 = at(nn as isize - t as isize);
    let p1a = at(nn as isize - t as isize + 1);
    let p1b = at(nn as isize - t as isize - 1);
    let p2a = at(nn as isize - t as isize + 2);
    let p2b = at(nn as isize - t as isize - 2);
    gain * (g0 * p0 + g1 * (p1a + p1b) + g2 * (p2a + p2b))
}

#[inline]
fn comb_fast(x: &[f32], n: usize, t: usize, gain: f32, g0: f32, g1: f32, g2: f32) -> f32 {
    // Caller guarantees n >= t + 2 and x has enough samples.
    let base = n - t;
    gain * (g0 * x[base] + g1 * (x[base + 1] + x[base - 1]) + g2 * (x[base + 2] + x[base - 2]))
}

fn filter_segment(
    x: &mut [f32],
    start: usize,
    end: usize,
    from: PostFilter,
    to: PostFilter,
    w: &[f32; 120],
) {
    if end <= start || (from.gain == 0.0 && to.gain == 0.0) {
        return;
    }
    let same = from == to;
    let from_t = from.period.max(15) as usize;
    let to_t = to.period.max(15) as usize;
    let (fg0, fg1, fg2) = taps(from.tapset);
    let (tg0, tg1, tg2) = taps(to.tapset);
    let blend_end = if same { start } else { (start + 120).min(end) };

    // Cross-fade from the previous post-filter to the current one.
    for n in start..blend_end {
        let local = n - start;
        let f = w[local] * w[local];
        let xv = x[n];
        let add = if n >= from_t.max(to_t) + 2 {
            let a = comb_fast(x, n, from_t, from.gain, fg0, fg1, fg2);
            let b = comb_fast(x, n, to_t, to.gain, tg0, tg1, tg2);
            (1.0 - f) * a + f * b
        } else {
            let a = comb(x, n, from.period, from.gain, from.tapset);
            let b = comb(x, n, to.period, to.gain, to.tapset);
            (1.0 - f) * a + f * b
        };
        x[n] = xv + add;
    }

    // Constant post-filter for the rest of the segment.
    if to.gain == 0.0 || blend_end >= end {
        return;
    }
    let mut n = blend_end;
    let fast_start = to_t + 2;
    if n < fast_start {
        let stop = fast_start.min(end);
        while n < stop {
            let add = comb(x, n, to.period, to.gain, to.tapset);
            x[n] += add;
            n += 1;
        }
    }
    let gain = to.gain;
    while n < end {
        let base = n - to_t;
        let add = gain
            * (tg0 * x[base]
                + tg1 * (x[base + 1] + x[base - 1])
                + tg2 * (x[base + 2] + x[base - 2]));
        x[n] += add;
        n += 1;
    }
}

fn block_spectrum_transient(
    spectrum: &[f32],
    m: usize,
    block: usize,
    extra_bands: usize,
    cutoff: usize,
    out: &mut [f32],
) {
    let h = 120;
    out.fill(0.0);
    for i in 0..21 {
        let start = BAND_EDGES[i];
        let width = BAND_EDGES[i + 1] - start;
        for k in 0..width {
            let source = (start + k) * m + block;
            let target = start + k;
            if target < h && source < cutoff && source < spectrum.len() {
                out[target] = spectrum[source];
            }
        }
    }
    for e in 0..extra_bands.min(14) {
        let start = 100 + 10 * e;
        for k in 0..10 {
            let source = (start + k) * m + block;
            let target = start + k;
            if target < h && source < cutoff && source < spectrum.len() {
                out[target] = spectrum[source];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize(
    state: &mut SynthState,
    spectrum: &[Vec<f32>; 2],
    stream_channels: usize,
    output_channels: usize,
    lm: usize,
    transient: bool,
    output_rate: u32,
    extra_bands: usize,
    new_post: PostFilter,
    out: &mut [f32],
) -> usize {
    let m = 1usize << lm;
    let block_len = if transient { 120 } else { 120 * m };
    let blocks_count = if transient { m } else { 1 };
    let frame_samples = 120 * m;
    let w = super::pvq::window_ref();
    let d = (48000 / output_rate) as usize;
    let mut scratch = [0.0f32; MAX_SPECTRUM];
    let mut coeff = [0.0f32; MAX_FRAME_SIZE];
    let mut r = [0.0f32; MAX_FRAME_SIZE];

    // Save history lengths before appending any frame.
    let hist_len0 = state.history_len[0];
    let hist_len1 = state.history_len[1];
    let _ = (hist_len0, hist_len1);

    for c in 0..output_channels {
        let source_channel = if stream_channels == 1 || output_channels == 1 {
            0
        } else {
            c
        };
        let cutoff = 120 * m / d;

        let spec: &[f32] = if stream_channels == 2 && output_channels == 1 {
            let len = spectrum[0].len().min(spectrum[1].len()).min(MAX_SPECTRUM);
            for j in 0..len {
                scratch[j] = 0.5 * (spectrum[0][j] + spectrum[1][j]);
            }
            &scratch[..len]
        } else {
            &spectrum[source_channel]
        };

        let hist_len = state.history_len[c];
        if hist_len + frame_samples > HISTORY_CAPACITY {
            // Should not happen (history is trimmed to HISTORY_SIZE), but keep
            // the buffer safe on unusual sequences.
            let excess = hist_len + frame_samples - HISTORY_CAPACITY;
            state.history[c].copy_within(excess..hist_len, 0);
            state.history_len[c] -= excess;
        }
        let hist_len = state.history_len[c];
        let hist_end = hist_len + frame_samples;

        if !transient {
            let h = block_len;
            if cutoff >= h {
                let src = &spec[..h.min(spec.len())];
                coeff[..src.len()].copy_from_slice(src);
                if src.len() < h {
                    coeff[src.len()..h].fill(0.0);
                }
            } else {
                coeff[..cutoff].copy_from_slice(&spec[..cutoff]);
                coeff[cutoff..h].fill(0.0);
            }
            inverse_mdct_into(&coeff[..h], &mut r[..h]);
            let base = hist_len;
            let hist = &mut state.history[c];
            for i in 0..60 {
                let tail = state.tails[c][i];
                let rv = r[59 - i];
                hist[base + i] = tail * w[119 - i] - rv * w[i];
                hist[base + 119 - i] = tail * w[i] + rv * w[119 - i];
            }
            if h > 120 {
                hist[base + 120..base + h].copy_from_slice(&r[60..h - 60]);
            }
            state.tails[c].copy_from_slice(&r[h - 60..h]);
        } else {
            for block in 0..blocks_count {
                block_spectrum_transient(spec, m, block, extra_bands, cutoff, &mut coeff[..120]);
                inverse_mdct_into(&coeff[..120], &mut r[..120]);
                let base = hist_len + block * 120;
                let hist = &mut state.history[c];
                for i in 0..60 {
                    let tail = state.tails[c][i];
                    let rv = r[59 - i];
                    hist[base + i] = tail * w[119 - i] - rv * w[i];
                    hist[base + 119 - i] = tail * w[i] + rv * w[119 - i];
                }
                state.tails[c].copy_from_slice(&r[60..120]);
            }
        }

        // Post-filter on history + frame.
        let hist = &mut state.history[c][..hist_end];
        if lm == 0 {
            filter_segment(
                hist,
                hist_len,
                hist_len + 120,
                state.post_previous,
                state.post_current,
                w,
            );
        } else {
            filter_segment(
                hist,
                hist_len,
                hist_len + 120,
                state.post_previous,
                state.post_current,
                w,
            );
            filter_segment(
                hist,
                hist_len + 120,
                hist_end,
                state.post_current,
                new_post,
                w,
            );
        }
        // De-emphasis and output.
        let mut memory = state.deemphasis[c];
        let hist = &state.history[c];
        if d == 1 {
            for n in 0..frame_samples {
                let y = hist[hist_len + n];
                let v = y + memory;
                memory = DEEMPHASIS * v;
                out[n * output_channels + c] += v / 32768.0;
            }
        } else {
            for n in 0..frame_samples {
                let y = hist[hist_len + n];
                let v = y + memory;
                memory = DEEMPHASIS * v;
                if n % d == 0 {
                    out[(n / d) * output_channels + c] += v / 32768.0;
                }
            }
        }
        state.deemphasis[c] = memory;
        // Trim history to the last HISTORY_SIZE samples.
        if hist_end > HISTORY_SIZE {
            state.history[c].copy_within(hist_end - HISTORY_SIZE..hist_end, 0);
            state.history_len[c] = HISTORY_SIZE;
        } else {
            state.history_len[c] = hist_end;
        }
    }

    if lm == 0 {
        state.post_previous = state.post_current;
    } else {
        state.post_previous = new_post;
    }
    state.post_current = new_post;

    frame_samples / d
}

#[cfg(test)]
mod tests {
    use super::{inverse_mdct, inverse_mdct_scalar};

    #[test]
    fn mdct_simd_matches_scalar_bit_for_bit() {
        for &h in &[120usize, 240, 480, 960] {
            let x: Vec<f32> = (0..h)
                .map(|k| ((k as f32 * 0.37 - 0.4).sin()) * 1234.5)
                .collect();
            let scalar = inverse_mdct_scalar(&x);
            let got = inverse_mdct(&x);
            for j in 0..h {
                assert_eq!(
                    scalar[j].to_bits(),
                    got[j].to_bits(),
                    "h={h} j={j} scalar={} simd={}",
                    scalar[j],
                    got[j]
                );
            }
        }
    }

    #[test]
    fn mdct_matches_direct_formula() {
        for h in [2usize, 4, 6, 8, 10, 12, 20, 60, 120] {
            let x: Vec<f32> = (0..h).map(|k| (k as f32 * 0.37 - 0.4).sin()).collect();
            let got = inverse_mdct(&x);
            for j in 0..h {
                let mut want = 0.0f64;
                for k in 0..h {
                    let angle = std::f64::consts::PI / h as f64
                        * (j as f64 + 0.5 + h as f64)
                        * (k as f64 + 0.5);
                    want += x[k] as f64 * angle.cos();
                }
                assert!(
                    (got[j] as f64 - want).abs() < 2e-3,
                    "h={h} j={j} got={} want={want}",
                    got[j]
                );
            }
        }
    }
}
