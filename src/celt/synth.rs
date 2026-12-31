//! Inverse MDCT, overlap-add, post-filter and output-rate conversion.

use std::sync::OnceLock;

use super::tables::BAND_EDGES;

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
use std::arch::powerpc64::vector_float;

pub const DEEMPHASIS: f32 = 27853.0 / 32768.0;

/// Number of output history samples kept between frames.
pub const HISTORY_SIZE: usize = 2048;
/// Extra room for up to two current frames (at most 20 ms each) plus the
/// shifted MDCT output tail before trimming.
const HISTORY_CAPACITY: usize = HISTORY_SIZE + 2 * 960 + 60;
/// Largest history length kept between frames; ensures one maximum-size frame
/// plus its MDCT tail always fits.
const HISTORY_KEEP_MAX: usize = HISTORY_CAPACITY - 960 - 60;
/// Largest CELT frame at 48 kHz (20 ms).
const MAX_FRAME_SIZE: usize = 960;
/// Largest spectrum including QEXT extra bands.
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
    /// True while output channels 0 and 1 have identical signal state.
    pub channels_identical: bool,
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
            channels_identical: true,
        }
    }
}

impl SynthState {
    pub fn history_slice(&self, channel: usize) -> Vec<f32> {
        let len = self.history_len[channel].min(HISTORY_SIZE);
        let start = self.history_len[channel] - len;
        self.history[channel][start..start + len].to_vec()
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
            re: self.re.mul_add(other.re, -(self.im * other.im)),
            im: self.re.mul_add(other.im, self.im * other.re),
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
    tw4: [Complex; 120],
}

struct MdctTrig {
    /// `exp(-2*pi*i*k/480)` for k = 0..479.
    tw480: [Complex; 480],
    /// Pre-rotations for H = 120, 240, 480, 960.
    pre: [[Complex; MAX_FFT]; 4],
    /// Post-rotations for H = 120, 240, 480, 960.
    post: [[Complex; MAX_FFT]; 4],
    /// Contiguous stage twiddles for every divisor of 480 from 2 to 480.
    stages: [StageTwiddles; 19],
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
            tw4: [Complex::default(); 120],
        }; 19];
        for (idx, &n) in STAGE_SIZES.iter().enumerate() {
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
                let k4 = 4 * k;
                if k < 120 && k4 < n {
                    let angle4 = -2.0 * std::f32::consts::PI * k4 as f32 / n as f32;
                    stages[idx].tw4[k] = Complex::new(angle4.cos(), angle4.sin());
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

const STAGE_SIZES: [usize; 19] = [
    2, 3, 4, 5, 6, 8, 10, 12, 15, 16, 24, 30, 32, 48, 60, 96, 120, 240, 480,
];

#[inline]
fn stage_index(n: usize) -> Option<usize> {
    STAGE_SIZES.iter().position(|&size| size == n)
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

struct FftPlan {
    perm: Vec<u16>,
    factors: Vec<u8>,
}

struct FftPlans {
    plans: Vec<Option<FftPlan>>,
}

static FFT_PLANS: OnceLock<FftPlans> = OnceLock::new();

fn fft_plans() -> &'static FftPlans {
    FFT_PLANS.get_or_init(|| {
        let mut plans: Vec<Option<FftPlan>> = (0..=480).map(|_| None).collect();
        for n in 1..=480usize {
            if 480 % n != 0 {
                continue;
            }
            // Factors are stored in the recursive top-to-deepest order; the
            // iterative FFT processes them in reverse.  Put radix-4 first in
            // the processing order so its m>=4 stages can use NEON.
            let mut rem = n;
            let mut processing = Vec::new();
            while rem % 4 == 0 {
                processing.push(4u8);
                rem /= 4;
            }
            if rem % 2 == 0 {
                processing.push(2);
                rem /= 2;
            }
            while rem % 3 == 0 {
                processing.push(3);
                rem /= 3;
            }
            while rem % 5 == 0 {
                processing.push(5);
                rem /= 5;
            }
            if rem > 1 {
                processing.push(rem as u8);
            }
            processing.reverse();
            let factors = processing;
            let l = factors.len();
            let mut rev_place = vec![1usize; l];
            if l > 0 {
                for i in (0..l - 1).rev() {
                    rev_place[i] = rev_place[i + 1] * factors[i + 1] as usize;
                }
            }
            let mut perm = vec![0u16; n];
            for old in 0..n {
                let mut rem = old;
                let mut new_index = 0usize;
                for i in 0..l {
                    let radix = factors[i] as usize;
                    let digit = rem % radix;
                    rem /= radix;
                    new_index += digit * rev_place[i];
                }
                perm[new_index] = old as u16;
            }
            plans[n] = Some(FftPlan { perm, factors });
        }
        FftPlans { plans }
    })
}

/// In-place output mixed-radix forward FFT of lengths dividing 480 (60, 120,
/// 240, 480), using precomputed twiddles.  `input` is strided by `stride` and
/// starts at `offset`; `output` receives `n` contiguous values.
fn fft_direct(input: &[Complex], n: usize, output: *mut Complex, trig: &MdctTrig) {
    for k in 0..n {
        let mut sum = Complex::default();
        for j in 0..n {
            sum = sum.add(input[j].mul(fft_twiddle(trig, n, (j * k) % n)));
        }
        unsafe {
            output.add(k).write(sum);
        }
    }
}

#[cfg(target_arch = "riscv64")]
extern "C" {
    fn av_opus_rvv_fft_radix2(
        output: *mut f32,
        tw1: *const f32,
        tw2: *const f32,
        tw3: *const f32,
        tw4: *const f32,
        m: usize,
    );
    fn av_opus_rvv_fft_radix3(
        output: *mut f32,
        tw1: *const f32,
        tw2: *const f32,
        tw3: *const f32,
        tw4: *const f32,
        m: usize,
    );
    fn av_opus_rvv_fft_radix4(
        output: *mut f32,
        tw1: *const f32,
        tw2: *const f32,
        tw3: *const f32,
        tw4: *const f32,
        m: usize,
    );
    fn av_opus_rvv_fft_radix5(
        output: *mut f32,
        tw1: *const f32,
        tw2: *const f32,
        tw3: *const f32,
        tw4: *const f32,
        m: usize,
    );
}

#[cfg(target_arch = "riscv64")]
extern "C" {
    fn av_opus_rvv_mdct_pre(x: *const f32, h: usize, m: usize, pre: *const f32, out: *mut f32);
    fn av_opus_rvv_mdct_post(
        transformed: *const f32,
        out: *mut f32,
        h: usize,
        m: usize,
        post: *const f32,
    );
}

#[cfg(target_arch = "riscv64")]
unsafe fn mdct_pre_rvv(x: &[f32], h: usize, m: usize, pre: &[Complex; MAX_FFT], out: *mut Complex) {
    av_opus_rvv_mdct_pre(
        x.as_ptr(),
        h,
        m,
        pre.as_ptr() as *const f32,
        out as *mut f32,
    );
}

#[cfg(target_arch = "riscv64")]
unsafe fn mdct_post_rvv(
    transformed: &[Complex],
    out: &mut [f32],
    h: usize,
    m: usize,
    post: &[Complex; MAX_FFT],
) {
    av_opus_rvv_mdct_post(
        transformed.as_ptr() as *const f32,
        out.as_mut_ptr(),
        h,
        m,
        post.as_ptr() as *const f32,
    );
}

#[cfg(target_arch = "riscv64")]
unsafe fn combine_radix2_rvv(block: &mut [Complex], m: usize, tw: &StageTwiddles) {
    av_opus_rvv_fft_radix2(
        block.as_mut_ptr() as *mut f32,
        tw.tw1.as_ptr() as *const f32,
        tw.tw1.as_ptr() as *const f32,
        tw.tw1.as_ptr() as *const f32,
        tw.tw1.as_ptr() as *const f32,
        m,
    );
}

#[cfg(target_arch = "riscv64")]
unsafe fn combine_radix3_rvv(block: &mut [Complex], m: usize, tw: &StageTwiddles) {
    av_opus_rvv_fft_radix3(
        block.as_mut_ptr() as *mut f32,
        tw.tw1.as_ptr() as *const f32,
        tw.tw2.as_ptr() as *const f32,
        tw.tw1.as_ptr() as *const f32,
        tw.tw1.as_ptr() as *const f32,
        m,
    );
}

#[cfg(target_arch = "riscv64")]
unsafe fn combine_radix4_rvv(block: &mut [Complex], m: usize, tw: &StageTwiddles) {
    av_opus_rvv_fft_radix4(
        block.as_mut_ptr() as *mut f32,
        tw.tw1.as_ptr() as *const f32,
        tw.tw2.as_ptr() as *const f32,
        tw.tw3.as_ptr() as *const f32,
        tw.tw1.as_ptr() as *const f32,
        m,
    );
}

#[cfg(target_arch = "riscv64")]
unsafe fn combine_radix5_rvv(block: &mut [Complex], m: usize, tw: &StageTwiddles) {
    av_opus_rvv_fft_radix5(
        block.as_mut_ptr() as *mut f32,
        tw.tw1.as_ptr() as *const f32,
        tw.tw2.as_ptr() as *const f32,
        tw.tw3.as_ptr() as *const f32,
        tw.tw4.as_ptr() as *const f32,
        m,
    );
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
#[inline]
fn combine_block(
    block: &mut [Complex],
    m: usize,
    r: usize,
    tw: Option<&StageTwiddles>,
    trig: &MdctTrig,
    use_simd: bool,
) {
    let use_power9 = use_simd && crate::simd::power9_available();
    let use_rvv = use_simd && crate::simd::rvv_available();
    combine_block_inner(block, m, r, tw, trig, use_simd, use_power9, use_rvv);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn combine_block_inner(
    block: &mut [Complex],
    m: usize,
    r: usize,
    tw: Option<&StageTwiddles>,
    trig: &MdctTrig,
    use_simd: bool,
    use_power9: bool,
    use_rvv: bool,
) {
    let _ = (use_power9, use_rvv);
    let n_stage = m * r;
    let mut k0 = 0usize;
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    if use_power9 && m >= 4 {
        if let Some(tw) = tw {
            // Multiplication by the zero twiddle is bit-identical to the
            // scalar bypass only for finite, nonzero branch components.
            // Otherwise retain the scalar path for this block.
            let identity_exact = matches!(r, 2 | 3 | 4 | 5)
                && (0..r).all(|s| {
                    let v = block[s * m];
                    v.re != 0.0 && v.im != 0.0 && v.re.is_finite() && v.im.is_finite()
                });
            if identity_exact {
                unsafe {
                    k0 = match r {
                        2 => combine_radix2_vsx(block, m, tw),
                        3 => combine_radix3_vsx(block, m, tw),
                        4 => combine_radix4_vsx(block, m, tw),
                        5 => combine_radix5_vsx(block, m, tw),
                        _ => 0,
                    };
                }
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if use_simd && m >= 4 {
        if let Some(tw) = tw {
            unsafe {
                k0 = match r {
                    2 => combine_radix2_neon(block, m, tw),
                    3 => combine_radix3_neon(block, m, tw),
                    4 => combine_radix4_neon(block, m, tw),
                    5 => combine_radix5_neon(block, m, tw),
                    _ => 0,
                };
            }
        }
    }
    #[cfg(target_arch = "riscv64")]
    if use_rvv && m >= 4 {
        if let Some(tw) = tw {
            unsafe {
                match r {
                    2 => {
                        combine_radix2_rvv(block, m, tw);
                        return;
                    }
                    3 => {
                        combine_radix3_rvv(block, m, tw);
                        return;
                    }
                    4 => {
                        combine_radix4_rvv(block, m, tw);
                        return;
                    }
                    5 => {
                        combine_radix5_rvv(block, m, tw);
                        return;
                    }
                    _ => {}
                }
            }
        }
    }
    let _ = use_simd;
    if r == 2 {
        while k0 < m {
            let v0 = block[k0];
            let v1 = if k0 == 0 {
                block[m + k0]
            } else if let Some(tw) = tw {
                block[m + k0].mul(tw.tw1[k0])
            } else {
                block[m + k0].mul(fft_twiddle(trig, n_stage, k0))
            };
            block[k0] = v0.add(v1);
            block[m + k0] = v0.sub(v1);
            k0 += 1;
        }
    } else if r == 4 {
        while k0 < m {
            let y0 = block[k0];
            let y1 = if k0 == 0 {
                block[m + k0]
            } else if let Some(tw) = tw {
                block[m + k0].mul(tw.tw1[k0])
            } else {
                block[m + k0].mul(fft_twiddle(trig, n_stage, k0))
            };
            let y2 = if k0 == 0 {
                block[2 * m + k0]
            } else if let Some(tw) = tw {
                block[2 * m + k0].mul(tw.tw2[k0])
            } else {
                block[2 * m + k0].mul(fft_twiddle(trig, n_stage, 2 * k0))
            };
            let y3 = if k0 == 0 {
                block[3 * m + k0]
            } else if let Some(tw) = tw {
                block[3 * m + k0].mul(tw.tw3[k0])
            } else {
                block[3 * m + k0].mul(fft_twiddle(trig, n_stage, 3 * k0))
            };
            let a = y0.add(y2);
            let b = y0.sub(y2);
            let c = y1.add(y3);
            let d = y1.sub(y3);
            block[k0] = a.add(c);
            block[m + k0] = Complex::new(b.re + d.im, b.im - d.re);
            block[2 * m + k0] = a.sub(c);
            block[3 * m + k0] = Complex::new(b.re - d.im, b.im + d.re);
            k0 += 1;
        }
    } else if r == 3 {
        while k0 < m {
            let t0 = block[k0];
            let t1 = if k0 == 0 {
                block[m + k0]
            } else if let Some(tw) = tw {
                block[m + k0].mul(tw.tw1[k0])
            } else {
                block[m + k0].mul(fft_twiddle(trig, n_stage, k0))
            };
            let t2 = if k0 == 0 {
                block[2 * m + k0]
            } else if let Some(tw) = tw {
                block[2 * m + k0].mul(tw.tw2[k0])
            } else {
                block[2 * m + k0].mul(fft_twiddle(trig, n_stage, 2 * k0))
            };
            let d = dft3(t0, t1, t2);
            block[k0] = d[0];
            block[m + k0] = d[1];
            block[2 * m + k0] = d[2];
            k0 += 1;
        }
    } else if r == 5 {
        while k0 < m {
            let mut tmp = [Complex::default(); 5];
            for (s, slot) in tmp.iter_mut().enumerate() {
                let v = block[s * m + k0];
                *slot = if s == 0 || k0 == 0 {
                    v
                } else if let Some(tw) = tw {
                    let wt = match s {
                        1 => tw.tw1[k0],
                        2 => tw.tw2[k0],
                        3 => tw.tw3[k0],
                        _ => tw.tw4[k0],
                    };
                    v.mul(wt)
                } else {
                    v.mul(fft_twiddle(trig, n_stage, s * k0))
                };
            }
            let d = dft5(tmp[0], tmp[1], tmp[2], tmp[3], tmp[4]);
            for u in 0..5 {
                block[k0 + m * u] = d[u];
            }
            k0 += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fft_iter(input: &[Complex], n: usize, output: *mut Complex, trig: &MdctTrig, use_simd: bool) {
    let plans = fft_plans();
    let Some(plan) = plans.plans.get(n).and_then(|p| p.as_ref()) else {
        fft_direct(input, n, output, trig);
        return;
    };
    let src_ptr = input.as_ptr();
    let dst_ptr = output;
    for (new_index, &old_index) in plan.perm.iter().enumerate() {
        unsafe {
            *dst_ptr.add(new_index) = *src_ptr.add(old_index as usize);
        }
    }
    if plan.factors.is_empty() {
        return;
    }
    // First stage (m = 1): direct small DFT per contiguous block, no twiddles.
    let first_r = *plan.factors.last().unwrap() as usize;
    let out_ptr = output;
    for base in (0..n).step_by(first_r) {
        unsafe {
            let block = out_ptr.add(base);
            match first_r {
                2 => {
                    let a = *block;
                    let b = *block.add(1);
                    *block = a.add(b);
                    *block.add(1) = a.sub(b);
                }
                3 => {
                    let d = dft3(*block, *block.add(1), *block.add(2));
                    *block = d[0];
                    *block.add(1) = d[1];
                    *block.add(2) = d[2];
                }
                4 => {
                    let y0 = *block;
                    let y1 = *block.add(1);
                    let y2 = *block.add(2);
                    let y3 = *block.add(3);
                    let a = y0.add(y2);
                    let b = y0.sub(y2);
                    let c = y1.add(y3);
                    let d = y1.sub(y3);
                    *block = a.add(c);
                    *block.add(1) = Complex::new(b.re + d.im, b.im - d.re);
                    *block.add(2) = a.sub(c);
                    *block.add(3) = Complex::new(b.re - d.im, b.im + d.re);
                }
                _ => {
                    let d = dft5(
                        *block,
                        *block.add(1),
                        *block.add(2),
                        *block.add(3),
                        *block.add(4),
                    );
                    *block = d[0];
                    *block.add(1) = d[1];
                    *block.add(2) = d[2];
                    *block.add(3) = d[3];
                    *block.add(4) = d[4];
                }
            }
        }
    }
    // SAFETY: the permutation and first stage above initialized all `n`
    // elements of the output buffer.
    let output = unsafe { std::slice::from_raw_parts_mut(output, n) };
    let mut m = first_r;
    let count = plan.factors.len();
    let use_power9 = use_simd && crate::simd::power9_available();
    let use_rvv = use_simd && crate::simd::rvv_available();
    for &radix in plan.factors[..count - 1].iter().rev() {
        let r = radix as usize;
        let block_size = m * r;
        let tw = stage_index(block_size).map(|idx| &trig.stages[idx]);
        for base in (0..n).step_by(block_size) {
            let block = &mut output[base..base + block_size];
            combine_block_inner(block, m, r, tw, trig, use_simd, use_power9, use_rvv);
        }
        m = block_size;
    }
}

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
#[inline]
unsafe fn load_complex4_vsx(ptr: *const Complex) -> (vector_float, vector_float) {
    use std::arch::powerpc64::*;
    let a = vec_xl(0, ptr as *const f32);
    let b = vec_xl(0, (ptr as *const f32).add(4));
    let p = vec_mergeh(a, b);
    let q = vec_mergel(a, b);
    (vec_mergeh(p, q), vec_mergel(p, q))
}

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
#[inline]
unsafe fn store_complex4_vsx(ptr: *mut Complex, re: vector_float, im: vector_float) {
    use std::arch::powerpc64::*;
    let lo = vec_mergeh(re, im);
    let hi = vec_mergel(re, im);
    vec_xst(lo, 0, ptr as *mut f32);
    vec_xst(hi, 0, (ptr as *mut f32).add(4));
}

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
#[inline]
unsafe fn cmul_vsx(
    xr: vector_float,
    xi: vector_float,
    yr: vector_float,
    yi: vector_float,
) -> (vector_float, vector_float) {
    use std::arch::powerpc64::*;
    // Matches Complex::mul, which uses f32::mul_add.
    let re = vec_madd(xr, yr, vec_neg(vec_mul(xi, yi)));
    let im = vec_madd(xr, yi, vec_mul(xi, yr));
    (re, im)
}

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
const VSX_REVERSE4_MASK: [u8; 16] = [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3];

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
#[inline]
unsafe fn reverse4_vsx(v: vector_float) -> vector_float {
    use std::arch::powerpc64::*;
    let mask = vec_xl(0, VSX_REVERSE4_MASK.as_ptr());
    vec_perm(v, v, mask)
}

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
unsafe fn mdct_pre_vsx(
    x: &[f32],
    h: usize,
    m: usize,
    pre: &[Complex; MAX_FFT],
    out: *mut Complex,
) -> usize {
    use std::arch::powerpc64::*;
    let mut n = 0usize;
    while n + 4 <= m {
        let even = load_complex4_vsx(x.as_ptr().add(2 * n).cast::<Complex>()).0;
        let hbase = h - 8 - 2 * n;
        let pair = load_complex4_vsx(x.as_ptr().add(hbase).cast::<Complex>());
        let odd_rev = reverse4_vsx(pair.1);
        let im = vec_neg(even);
        let p = load_complex4_vsx(pre.as_ptr().add(n));
        let (re, im) = cmul_vsx(odd_rev, im, p.0, p.1);
        store_complex4_vsx(out.add(n), re, im);
        n += 4;
    }
    n
}

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
unsafe fn mdct_post_vsx(
    transformed: &[Complex],
    out: &mut [f32],
    h: usize,
    m: usize,
    post: &[Complex; MAX_FFT],
) {
    let chunks = m / 4;
    if chunks == 0 {
        return;
    }
    debug_assert_eq!(m % 4, 0);
    let t_ptr = transformed.as_ptr();
    let p_ptr = post.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let compute = |k: usize| {
        let y = load_complex4_vsx(t_ptr.add(k));
        let p = load_complex4_vsx(p_ptr.add(k));
        cmul_vsx(y.0, y.1, p.0, p.1)
    };
    let mut low = 0usize;
    let mut high = chunks;
    while low < high {
        if low + 1 == high {
            let k = low * 4;
            let (re, im) = compute(k);
            store_complex4_vsx(out_ptr.add(2 * k).cast::<Complex>(), re, reverse4_vsx(im));
            break;
        }
        let ka = low * 4;
        let kb = (high - 1) * 4;
        let (re_a, im_a) = compute(ka);
        let (re_b, im_b) = compute(kb);
        store_complex4_vsx(
            out_ptr.add(2 * ka).cast::<Complex>(),
            re_a,
            reverse4_vsx(im_b),
        );
        store_complex4_vsx(
            out_ptr.add(h - 8 - 2 * ka).cast::<Complex>(),
            re_b,
            reverse4_vsx(im_a),
        );
        low += 1;
        high -= 1;
    }
}

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
unsafe fn combine_radix2_vsx(output: &mut [Complex], m: usize, tw: &StageTwiddles) -> usize {
    use std::arch::powerpc64::*;
    let mut k0 = 0usize;
    let out_ptr = output.as_mut_ptr();
    while k0 + 4 <= m {
        let y0 = load_complex4_vsx(out_ptr.add(k0));
        let y1 = load_complex4_vsx(out_ptr.add(m + k0));
        let w1 = load_complex4_vsx(tw.tw1.as_ptr().add(k0));
        let x1 = cmul_vsx(y1.0, y1.1, w1.0, w1.1);
        let o0 = (vec_add(y0.0, x1.0), vec_add(y0.1, x1.1));
        let o1 = (vec_sub(y0.0, x1.0), vec_sub(y0.1, x1.1));
        store_complex4_vsx(out_ptr.add(k0), o0.0, o0.1);
        store_complex4_vsx(out_ptr.add(m + k0), o1.0, o1.1);
        k0 += 4;
    }
    k0
}

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
unsafe fn combine_radix3_vsx(output: &mut [Complex], m: usize, tw: &StageTwiddles) -> usize {
    use std::arch::powerpc64::*;
    let mut k0 = 0usize;
    let out_ptr = output.as_mut_ptr();
    let vc = vec_splats(COS_2PI_3);
    let vs = vec_splats(SIN_2PI_3);
    while k0 + 4 <= m {
        let y0 = load_complex4_vsx(out_ptr.add(k0));
        let y1 = load_complex4_vsx(out_ptr.add(m + k0));
        let y2 = load_complex4_vsx(out_ptr.add(2 * m + k0));
        let w1 = load_complex4_vsx(tw.tw1.as_ptr().add(k0));
        let w2 = load_complex4_vsx(tw.tw2.as_ptr().add(k0));
        let t1 = cmul_vsx(y1.0, y1.1, w1.0, w1.1);
        let t2 = cmul_vsx(y2.0, y2.1, w2.0, w2.1);

        let out0r = vec_add(vec_add(y0.0, t1.0), t2.0);
        let out0i = vec_add(vec_add(y0.1, t1.1), t2.1);
        let sumr = vec_add(t1.0, t2.0);
        let sumi = vec_add(t1.1, t2.1);
        let diffr = vec_sub(t1.0, t2.0);
        let diffi = vec_sub(t1.1, t2.1);
        let base_r = vec_add(y0.0, vec_mul(vc, sumr));
        let base_i = vec_add(y0.1, vec_mul(vc, sumi));
        let rot_r = vec_mul(vec_neg(diffi), vs);
        let rot_i = vec_mul(diffr, vs);
        let out1r = vec_add(base_r, rot_r);
        let out1i = vec_add(base_i, rot_i);
        let out2r = vec_sub(base_r, rot_r);
        let out2i = vec_sub(base_i, rot_i);

        store_complex4_vsx(out_ptr.add(k0), out0r, out0i);
        store_complex4_vsx(out_ptr.add(m + k0), out1r, out1i);
        store_complex4_vsx(out_ptr.add(2 * m + k0), out2r, out2i);
        k0 += 4;
    }
    k0
}

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
unsafe fn combine_radix4_vsx(output: &mut [Complex], m: usize, tw: &StageTwiddles) -> usize {
    use std::arch::powerpc64::*;
    let mut k0 = 0usize;
    let out_ptr = output.as_mut_ptr();
    while k0 + 4 <= m {
        let y0 = load_complex4_vsx(out_ptr.add(k0));
        let y1 = load_complex4_vsx(out_ptr.add(m + k0));
        let y2 = load_complex4_vsx(out_ptr.add(2 * m + k0));
        let y3 = load_complex4_vsx(out_ptr.add(3 * m + k0));
        let w1 = load_complex4_vsx(tw.tw1.as_ptr().add(k0));
        let w2 = load_complex4_vsx(tw.tw2.as_ptr().add(k0));
        let w3 = load_complex4_vsx(tw.tw3.as_ptr().add(k0));
        let x1 = cmul_vsx(y1.0, y1.1, w1.0, w1.1);
        let x2 = cmul_vsx(y2.0, y2.1, w2.0, w2.1);
        let x3 = cmul_vsx(y3.0, y3.1, w3.0, w3.1);

        let ar = vec_add(y0.0, x2.0);
        let ai = vec_add(y0.1, x2.1);
        let br = vec_sub(y0.0, x2.0);
        let bi = vec_sub(y0.1, x2.1);
        let cr = vec_add(x1.0, x3.0);
        let ci = vec_add(x1.1, x3.1);
        let dr = vec_sub(x1.0, x3.0);
        let di = vec_sub(x1.1, x3.1);

        let o0r = vec_add(ar, cr);
        let o0i = vec_add(ai, ci);
        let o1r = vec_add(br, di);
        let o1i = vec_sub(bi, dr);
        let o2r = vec_sub(ar, cr);
        let o2i = vec_sub(ai, ci);
        let o3r = vec_sub(br, di);
        let o3i = vec_add(bi, dr);

        store_complex4_vsx(out_ptr.add(k0), o0r, o0i);
        store_complex4_vsx(out_ptr.add(m + k0), o1r, o1i);
        store_complex4_vsx(out_ptr.add(2 * m + k0), o2r, o2i);
        store_complex4_vsx(out_ptr.add(3 * m + k0), o3r, o3i);
        k0 += 4;
    }
    k0
}

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
unsafe fn combine_radix5_vsx(output: &mut [Complex], m: usize, tw: &StageTwiddles) -> usize {
    use std::arch::powerpc64::*;
    let mut k0 = 0usize;
    let out_ptr = output.as_mut_ptr();
    let vc1 = vec_splats(COS_2PI_5);
    let vs1 = vec_splats(SIN_2PI_5);
    let vc2 = vec_splats(COS_4PI_5);
    let vs2 = vec_splats(SIN_4PI_5);
    while k0 + 4 <= m {
        let x0 = load_complex4_vsx(out_ptr.add(k0));
        let y1 = load_complex4_vsx(out_ptr.add(m + k0));
        let y2 = load_complex4_vsx(out_ptr.add(2 * m + k0));
        let y3 = load_complex4_vsx(out_ptr.add(3 * m + k0));
        let y4 = load_complex4_vsx(out_ptr.add(4 * m + k0));
        let w1 = load_complex4_vsx(tw.tw1.as_ptr().add(k0));
        let w2 = load_complex4_vsx(tw.tw2.as_ptr().add(k0));
        let w3 = load_complex4_vsx(tw.tw3.as_ptr().add(k0));
        let w4 = load_complex4_vsx(tw.tw4.as_ptr().add(k0));
        let t1 = cmul_vsx(y1.0, y1.1, w1.0, w1.1);
        let t2 = cmul_vsx(y2.0, y2.1, w2.0, w2.1);
        let t3 = cmul_vsx(y3.0, y3.1, w3.0, w3.1);
        let t4 = cmul_vsx(y4.0, y4.1, w4.0, w4.1);

        let a1r = vec_add(t1.0, t4.0);
        let a1i = vec_add(t1.1, t4.1);
        let b1r = vec_sub(t1.0, t4.0);
        let b1i = vec_sub(t1.1, t4.1);
        let a2r = vec_add(t2.0, t3.0);
        let a2i = vec_add(t2.1, t3.1);
        let b2r = vec_sub(t2.0, t3.0);
        let b2i = vec_sub(t2.1, t3.1);

        let out0r = vec_add(vec_add(x0.0, a1r), a2r);
        let out0i = vec_add(vec_add(x0.1, a1i), a2i);

        let c1a1r = vec_mul(vc1, a1r);
        let c1a1i = vec_mul(vc1, a1i);
        let c2a2r = vec_mul(vc2, a2r);
        let c2a2i = vec_mul(vc2, a2i);
        let si1r = vec_mul(vs1, b1r);
        let si1i = vec_mul(vs1, b1i);
        let si2r = vec_mul(vs2, b2r);
        let si2i = vec_mul(vs2, b2i);
        let i1r = vec_neg(si1i);
        let i1i = si1r;
        let i2r = vec_neg(si2i);
        let i2i = si2r;
        let base1r = vec_add(vec_add(x0.0, c1a1r), c2a2r);
        let base1i = vec_add(vec_add(x0.1, c1a1i), c2a2i);
        let out1r = vec_add(vec_add(base1r, i1r), i2r);
        let out1i = vec_add(vec_add(base1i, i1i), i2i);
        let out4r = vec_sub(vec_sub(base1r, i1r), i2r);
        let out4i = vec_sub(vec_sub(base1i, i1i), i2i);

        let c2a1r = vec_mul(vc2, a1r);
        let c2a1i = vec_mul(vc2, a1i);
        let c1a2r = vec_mul(vc1, a2r);
        let c1a2i = vec_mul(vc1, a2i);
        let si2br = vec_mul(vs2, b1r);
        let si2bi = vec_mul(vs2, b1i);
        let si1br = vec_mul(vs1, b2r);
        let si1bi = vec_mul(vs1, b2i);
        let i2br = vec_neg(si2bi);
        let i2bi = si2br;
        let i1br = vec_neg(si1bi);
        let i1bi = si1br;
        let base2r = vec_add(vec_add(x0.0, c2a1r), c1a2r);
        let base2i = vec_add(vec_add(x0.1, c2a1i), c1a2i);
        let out2r = vec_sub(vec_add(base2r, i2br), i1br);
        let out2i = vec_sub(vec_add(base2i, i2bi), i1bi);
        let out3r = vec_add(vec_sub(base2r, i2br), i1br);
        let out3i = vec_add(vec_sub(base2i, i2bi), i1bi);

        store_complex4_vsx(out_ptr.add(k0), out0r, out0i);
        store_complex4_vsx(out_ptr.add(m + k0), out1r, out1i);
        store_complex4_vsx(out_ptr.add(2 * m + k0), out2r, out2i);
        store_complex4_vsx(out_ptr.add(3 * m + k0), out3r, out3i);
        store_complex4_vsx(out_ptr.add(4 * m + k0), out4r, out4i);
        k0 += 4;
    }
    k0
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
        let vr = vfmaq_f32(vnegq_f32(vmulq_f32(bi, wi)), br, wr);
        let vi = vfmaq_f32(vmulq_f32(bi, wr), br, wi);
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
unsafe fn combine_radix3_neon(output: &mut [Complex], m: usize, tw: &StageTwiddles) -> usize {
    use std::arch::aarch64::*;
    let mut k0 = 0usize;
    let out_ptr = output.as_mut_ptr();
    let vc = vdupq_n_f32(COS_2PI_3);
    let vs = vdupq_n_f32(SIN_2PI_3);
    while k0 + 4 <= m {
        let y0 = vld2q_f32(out_ptr.add(k0) as *const f32);
        let y1 = vld2q_f32(out_ptr.add(m + k0) as *const f32);
        let y2 = vld2q_f32(out_ptr.add(2 * m + k0) as *const f32);
        let w1 = vld2q_f32(tw.tw1.as_ptr().add(k0) as *const f32);
        let w2 = vld2q_f32(tw.tw2.as_ptr().add(k0) as *const f32);
        let t1r = vfmaq_f32(vnegq_f32(vmulq_f32(y1.1, w1.1)), y1.0, w1.0);
        let t1i = vfmaq_f32(vmulq_f32(y1.1, w1.0), y1.0, w1.1);
        let t2r = vfmaq_f32(vnegq_f32(vmulq_f32(y2.1, w2.1)), y2.0, w2.0);
        let t2i = vfmaq_f32(vmulq_f32(y2.1, w2.0), y2.0, w2.1);

        let out0r = vaddq_f32(vaddq_f32(y0.0, t1r), t2r);
        let out0i = vaddq_f32(vaddq_f32(y0.1, t1i), t2i);
        let sumr = vaddq_f32(t1r, t2r);
        let sumi = vaddq_f32(t1i, t2i);
        let diffr = vsubq_f32(t1r, t2r);
        let diffi = vsubq_f32(t1i, t2i);
        let base_r = vaddq_f32(y0.0, vmulq_f32(vc, sumr));
        let base_i = vaddq_f32(y0.1, vmulq_f32(vc, sumi));
        let rot_r = vmulq_f32(vnegq_f32(diffi), vs);
        let rot_i = vmulq_f32(diffr, vs);
        let out1r = vaddq_f32(base_r, rot_r);
        let out1i = vaddq_f32(base_i, rot_i);
        let out2r = vsubq_f32(base_r, rot_r);
        let out2i = vsubq_f32(base_i, rot_i);

        vst2q_f32(out_ptr.add(k0) as *mut f32, float32x4x2_t(out0r, out0i));
        vst2q_f32(out_ptr.add(m + k0) as *mut f32, float32x4x2_t(out1r, out1i));
        vst2q_f32(
            out_ptr.add(2 * m + k0) as *mut f32,
            float32x4x2_t(out2r, out2i),
        );
        k0 += 4;
    }
    k0
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn combine_radix5_neon(output: &mut [Complex], m: usize, tw: &StageTwiddles) -> usize {
    use std::arch::aarch64::*;
    let mut k0 = 0usize;
    let out_ptr = output.as_mut_ptr();
    let vc1 = vdupq_n_f32(COS_2PI_5);
    let vs1 = vdupq_n_f32(SIN_2PI_5);
    let vc2 = vdupq_n_f32(COS_4PI_5);
    let vs2 = vdupq_n_f32(SIN_4PI_5);
    while k0 + 4 <= m {
        let x0 = vld2q_f32(out_ptr.add(k0) as *const f32);
        let y1 = vld2q_f32(out_ptr.add(m + k0) as *const f32);
        let y2 = vld2q_f32(out_ptr.add(2 * m + k0) as *const f32);
        let y3 = vld2q_f32(out_ptr.add(3 * m + k0) as *const f32);
        let y4 = vld2q_f32(out_ptr.add(4 * m + k0) as *const f32);
        let w1 = vld2q_f32(tw.tw1.as_ptr().add(k0) as *const f32);
        let w2 = vld2q_f32(tw.tw2.as_ptr().add(k0) as *const f32);
        let w3 = vld2q_f32(tw.tw3.as_ptr().add(k0) as *const f32);
        let w4 = vld2q_f32(tw.tw4.as_ptr().add(k0) as *const f32);
        let x1r = vfmaq_f32(vnegq_f32(vmulq_f32(y1.1, w1.1)), y1.0, w1.0);
        let x1i = vfmaq_f32(vmulq_f32(y1.1, w1.0), y1.0, w1.1);
        let x2r = vfmaq_f32(vnegq_f32(vmulq_f32(y2.1, w2.1)), y2.0, w2.0);
        let x2i = vfmaq_f32(vmulq_f32(y2.1, w2.0), y2.0, w2.1);
        let x3r = vfmaq_f32(vnegq_f32(vmulq_f32(y3.1, w3.1)), y3.0, w3.0);
        let x3i = vfmaq_f32(vmulq_f32(y3.1, w3.0), y3.0, w3.1);
        let x4r = vfmaq_f32(vnegq_f32(vmulq_f32(y4.1, w4.1)), y4.0, w4.0);
        let x4i = vfmaq_f32(vmulq_f32(y4.1, w4.0), y4.0, w4.1);

        let a1r = vaddq_f32(x1r, x4r);
        let a1i = vaddq_f32(x1i, x4i);
        let b1r = vsubq_f32(x1r, x4r);
        let b1i = vsubq_f32(x1i, x4i);
        let a2r = vaddq_f32(x2r, x3r);
        let a2i = vaddq_f32(x2i, x3i);
        let b2r = vsubq_f32(x2r, x3r);
        let b2i = vsubq_f32(x2i, x3i);

        let out0r = vaddq_f32(vaddq_f32(x0.0, a1r), a2r);
        let out0i = vaddq_f32(vaddq_f32(x0.1, a1i), a2i);

        let c1a1r = vmulq_f32(vc1, a1r);
        let c1a1i = vmulq_f32(vc1, a1i);
        let c2a2r = vmulq_f32(vc2, a2r);
        let c2a2i = vmulq_f32(vc2, a2i);
        let si1r = vmulq_f32(vs1, b1r);
        let si1i = vmulq_f32(vs1, b1i);
        let si2r = vmulq_f32(vs2, b2r);
        let si2i = vmulq_f32(vs2, b2i);
        let i1r = vnegq_f32(si1i);
        let i1i = si1r;
        let i2r = vnegq_f32(si2i);
        let i2i = si2r;
        let base1r = vaddq_f32(vaddq_f32(x0.0, c1a1r), c2a2r);
        let base1i = vaddq_f32(vaddq_f32(x0.1, c1a1i), c2a2i);
        let out1r = vaddq_f32(vaddq_f32(base1r, i1r), i2r);
        let out1i = vaddq_f32(vaddq_f32(base1i, i1i), i2i);
        let out4r = vsubq_f32(vsubq_f32(base1r, i1r), i2r);
        let out4i = vsubq_f32(vsubq_f32(base1i, i1i), i2i);

        let c2a1r = vmulq_f32(vc2, a1r);
        let c2a1i = vmulq_f32(vc2, a1i);
        let c1a2r = vmulq_f32(vc1, a2r);
        let c1a2i = vmulq_f32(vc1, a2i);
        let si2br = vmulq_f32(vs2, b1r);
        let si2bi = vmulq_f32(vs2, b1i);
        let si1br = vmulq_f32(vs1, b2r);
        let si1bi = vmulq_f32(vs1, b2i);
        let i2br = vnegq_f32(si2bi);
        let i2bi = si2br;
        let i1br = vnegq_f32(si1bi);
        let i1bi = si1br;
        let base2r = vaddq_f32(vaddq_f32(x0.0, c2a1r), c1a2r);
        let base2i = vaddq_f32(vaddq_f32(x0.1, c2a1i), c1a2i);
        let out2r = vsubq_f32(vaddq_f32(base2r, i2br), i1br);
        let out2i = vsubq_f32(vaddq_f32(base2i, i2bi), i1bi);
        let out3r = vaddq_f32(vsubq_f32(base2r, i2br), i1br);
        let out3i = vaddq_f32(vsubq_f32(base2i, i2bi), i1bi);

        vst2q_f32(out_ptr.add(k0) as *mut f32, float32x4x2_t(out0r, out0i));
        vst2q_f32(out_ptr.add(m + k0) as *mut f32, float32x4x2_t(out1r, out1i));
        vst2q_f32(
            out_ptr.add(2 * m + k0) as *mut f32,
            float32x4x2_t(out2r, out2i),
        );
        vst2q_f32(
            out_ptr.add(3 * m + k0) as *mut f32,
            float32x4x2_t(out3r, out3i),
        );
        vst2q_f32(
            out_ptr.add(4 * m + k0) as *mut f32,
            float32x4x2_t(out4r, out4i),
        );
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

        let x1r = vfmaq_f32(vnegq_f32(vmulq_f32(y1.1, w1i)), y1.0, w1r);
        let x1i = vfmaq_f32(vmulq_f32(y1.1, w1r), y1.0, w1i);
        let x2r = vfmaq_f32(vnegq_f32(vmulq_f32(y2.1, w2i)), y2.0, w2r);
        let x2i = vfmaq_f32(vmulq_f32(y2.1, w2r), y2.0, w2i);
        let x3r = vfmaq_f32(vnegq_f32(vmulq_f32(y3.1, w3i)), y3.0, w3r);
        let x3i = vfmaq_f32(vmulq_f32(y3.1, w3r), y3.0, w3i);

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

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn mdct_pre_neon(
    x: &[f32],
    h: usize,
    m: usize,
    pre: &[Complex; MAX_FFT],
    out: *mut Complex,
) -> usize {
    use std::arch::aarch64::*;
    let mut n = 0usize;
    while n + 4 <= m {
        let even = vld2q_f32(x.as_ptr().add(2 * n) as *const f32).0;
        let hbase = h - 8 - 2 * n;
        let pair = vld2q_f32(x.as_ptr().add(hbase) as *const f32);
        let odd_rev = vextq_f32(vrev64q_f32(pair.1), vrev64q_f32(pair.1), 2);
        let im = vnegq_f32(even);
        let p = vld2q_f32(pre.as_ptr().add(n) as *const f32);
        let out_re = vfmaq_f32(vnegq_f32(vmulq_f32(im, p.1)), odd_rev, p.0);
        let out_im = vfmaq_f32(vmulq_f32(im, p.0), odd_rev, p.1);
        vst2q_f32(out.add(n) as *mut f32, float32x4x2_t(out_re, out_im));
        n += 4;
    }
    n
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn mdct_post_neon(
    transformed: &[Complex],
    out: &mut [f32],
    h: usize,
    m: usize,
    post: &[Complex; MAX_FFT],
) {
    use std::arch::aarch64::*;
    let chunks = m / 4;
    if chunks == 0 {
        return;
    }
    let t_ptr = transformed.as_ptr();
    let p_ptr = post.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let compute = |k: usize| -> (float32x4_t, float32x4_t) {
        let y = vld2q_f32(t_ptr.add(k) as *const f32);
        let p = vld2q_f32(p_ptr.add(k) as *const f32);
        let re = vfmaq_f32(vnegq_f32(vmulq_f32(y.1, p.1)), y.0, p.0);
        let im = vfmaq_f32(vmulq_f32(y.1, p.0), y.0, p.1);
        (re, im)
    };
    let reverse4 = |v: float32x4_t| -> float32x4_t {
        let r = vrev64q_f32(v);
        vextq_f32(r, r, 2)
    };
    let mut low = 0usize;
    let mut high = chunks;
    while low < high {
        if low + 1 == high {
            let k = low * 4;
            let (re, im) = compute(k);
            vst2q_f32(
                out_ptr.add(2 * k) as *mut f32,
                float32x4x2_t(re, reverse4(im)),
            );
            break;
        }
        let ka = low * 4;
        let kb = (high - 1) * 4;
        let (re_a, im_a) = compute(ka);
        let (re_b, im_b) = compute(kb);
        vst2q_f32(
            out_ptr.add(2 * ka) as *mut f32,
            float32x4x2_t(re_a, reverse4(im_b)),
        );
        vst2q_f32(
            out_ptr.add(h - 8 - 2 * ka) as *mut f32,
            float32x4x2_t(re_b, reverse4(im_a)),
        );
        low += 1;
        high -= 1;
    }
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
    if h % 2 != 0 || h > MAX_FRAME_SIZE {
        // Fallback direct formula for sizes CELT never uses (odd lengths or
        // longer than the largest CELT frame), kept for API safety.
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
    let pre_table = idx.map(|i| &trig.pre[i]);
    let post_table = idx.map(|i| &trig.post[i]);
    #[cfg(target_arch = "riscv64")]
    let use_rvv = use_simd && crate::simd::rvv_available();
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    let use_power9 = use_simd && crate::simd::power9_available();
    // The input and FFT output arrays are fully written before use.  Keeping
    // them uninitialised avoids clearing ~7.7 KiB per MDCT call.
    let mut input_uninit = [std::mem::MaybeUninit::<Complex>::uninit(); MAX_FFT];
    let input_ptr = input_uninit.as_mut_ptr() as *mut Complex;
    #[allow(unused_mut)]
    let mut start = 0usize;
    #[cfg(target_arch = "aarch64")]
    if use_simd && m >= 4 {
        if let Some(pre) = pre_table {
            unsafe {
                start = mdct_pre_neon(x, h, m, pre, input_ptr);
            }
        }
    }
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    if use_power9 && m >= 4 {
        if let Some(pre) = pre_table {
            unsafe {
                start = mdct_pre_vsx(x, h, m, pre, input_ptr);
            }
        }
    }
    #[cfg(target_arch = "riscv64")]
    if use_rvv && m >= 4 {
        if let Some(pre) = pre_table {
            unsafe {
                mdct_pre_rvv(x, h, m, pre, input_ptr);
            }
            start = m;
        }
    }
    for n in start..m {
        let re = x[h - 1 - 2 * n];
        let im = -x[2 * n];
        let pre = match pre_table {
            Some(table) => table[n],
            None => {
                let angle = -std::f32::consts::PI * (n as f32 + 0.25) / h as f32;
                Complex::new(angle.cos(), angle.sin())
            }
        };
        unsafe {
            input_ptr.add(n).write(Complex::new(re, im).mul(pre));
        }
    }
    // SAFETY: the first `m` entries were written just above and `m <= MAX_FFT`.
    let input = unsafe { std::slice::from_raw_parts(input_ptr as *const Complex, m) };
    let mut transformed_uninit = [std::mem::MaybeUninit::<Complex>::uninit(); MAX_FFT];
    let transformed_ptr = transformed_uninit.as_mut_ptr() as *mut Complex;
    // `fft_iter` writes all `m` output entries before the safe slice is made.
    fft_iter(input, m, transformed_ptr, trig, use_simd);
    // SAFETY: `fft_iter` initialized the first `m` entries and `m <= MAX_FFT`.
    let transformed = unsafe { std::slice::from_raw_parts(transformed_ptr, m) };
    #[cfg(target_arch = "aarch64")]
    if let Some(post) = post_table {
        if use_simd && m >= 4 {
            unsafe {
                mdct_post_neon(transformed, out, h, m, post);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    if let Some(post) = post_table {
        if use_power9 && m >= 4 {
            unsafe {
                mdct_post_vsx(transformed, out, h, m, post);
            }
            return;
        }
    }
    #[cfg(target_arch = "riscv64")]
    if let Some(post) = post_table {
        if use_rvv && m >= 4 {
            unsafe {
                mdct_post_rvv(transformed, out, h, m, post);
            }
            return;
        }
    }
    for k in 0..m {
        let post = match post_table {
            Some(table) => table[k],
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

fn filter_segment(x: &mut [f32], start: usize, end: usize, from: PostFilter, to: PostFilter) {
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
    let w_sq = super::pvq::window_sq_ref();
    let fast_start = from_t.max(to_t) + 2;
    let mut n = start;
    let to_scalar = if start < fast_start {
        blend_end.min(fast_start)
    } else {
        start
    };
    while n < to_scalar {
        let local = n - start;
        let f = w_sq[local];
        let a = comb(x, n, from.period, from.gain, from.tapset);
        let b = comb(x, n, to.period, to.gain, to.tapset);
        x[n] += (1.0 - f) * a + f * b;
        n += 1;
    }
    if n < blend_end {
        crate::simd::postfilter_crossfade_add(
            x, n, blend_end, start, from_t, from.gain, fg0, fg1, fg2, to_t, to.gain, tg0, tg1, tg2,
            w_sq,
        );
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
    if n < end {
        crate::simd::postfilter_comb_add(x, n, end, to_t, to.gain, tg0, tg1, tg2);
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
    if stream_channels == 2 && output_channels == 2 {
        state.channels_identical = false;
    }
    let duplicate_mono = stream_channels == 1 && output_channels == 2 && state.channels_identical;
    let decode_channels = if duplicate_mono { 1 } else { output_channels };

    for c in 0..decode_channels {
        let source_channel = if stream_channels == 1 || output_channels == 1 {
            0
        } else {
            c
        };
        let cutoff = 120 * m / d;

        let downmix_storage: Vec<f32> = if stream_channels == 2 && output_channels == 1 {
            let len = spectrum[0].len().min(spectrum[1].len());
            (0..len)
                .map(|j| 0.5 * (spectrum[0][j] + spectrum[1][j]))
                .collect()
        } else {
            Vec::new()
        };
        let spec: &[f32] = if stream_channels == 2 && output_channels == 1 {
            &downmix_storage
        } else {
            &spectrum[source_channel]
        };

        let mut hist_len = state.history_len[c];
        if hist_len + frame_samples + 60 > HISTORY_CAPACITY {
            state.history[c].copy_within(hist_len - HISTORY_SIZE..hist_len, 0);
            state.history_len[c] = HISTORY_SIZE;
            hist_len = HISTORY_SIZE;
        }
        let hist_end = hist_len + frame_samples;

        if !transient {
            let h = block_len;
            let base = hist_len;
            let hist = &mut state.history[c];
            let out_base = base + 60;
            if cutoff >= h && h <= spec.len() {
                inverse_mdct_into(&spec[..h], &mut hist[out_base..out_base + h]);
            } else {
                let mut coeff = [0.0f32; MAX_FRAME_SIZE];
                let cutoff = cutoff.min(h).min(spec.len());
                coeff[..cutoff].copy_from_slice(&spec[..cutoff]);
                inverse_mdct_into(&coeff[..h], &mut hist[out_base..out_base + h]);
            }
            let new_tail: [f32; 60] = hist[out_base + h - 60..out_base + h].try_into().unwrap();
            crate::simd::overlap_add(hist, base, &state.tails[c], w, 60);
            state.tails[c] = new_tail;
        } else {
            let mut coeff = [0.0f32; 120];
            for block in 0..blocks_count {
                block_spectrum_transient(spec, m, block, extra_bands, cutoff, &mut coeff);
                let base = hist_len + block * 120;
                let hist = &mut state.history[c];
                inverse_mdct_into(&coeff, &mut hist[base + 60..base + 180]);
                crate::simd::overlap_add(hist, base, &state.tails[c], w, 60);
                state.tails[c].copy_from_slice(&hist[base + 120..base + 180]);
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
            );
        } else {
            filter_segment(
                hist,
                hist_len,
                hist_len + 120,
                state.post_previous,
                state.post_current,
            );
            filter_segment(hist, hist_len + 120, hist_end, state.post_current, new_post);
        }
    }

    // De-emphasis and output.  Processing all output channels in the same
    // sample loop exposes independent IIR chains to the scheduler.
    if d == 1 {
        if output_channels == 2 && duplicate_mono {
            let mut m0 = state.deemphasis[0];
            let h0 = unsafe { state.history[0].as_ptr().add(state.history_len[0]) };
            let out_ptr = out.as_mut_ptr();
            for n in 0..frame_samples {
                let v0 = unsafe { *h0.add(n) } + m0;
                m0 = DEEMPHASIS * v0;
                let sample = v0 / 32768.0;
                unsafe {
                    *out_ptr.add(2 * n) += sample;
                    *out_ptr.add(2 * n + 1) += sample;
                }
            }
            state.deemphasis[0] = m0;
            state.deemphasis[1] = m0;
        } else if output_channels == 2 {
            let mut m0 = state.deemphasis[0];
            let mut m1 = state.deemphasis[1];
            let h0 = unsafe { state.history[0].as_ptr().add(state.history_len[0]) };
            let h1 = unsafe { state.history[1].as_ptr().add(state.history_len[1]) };
            let out_ptr = out.as_mut_ptr();
            for n in 0..frame_samples {
                let v0 = unsafe { *h0.add(n) } + m0;
                let v1 = unsafe { *h1.add(n) } + m1;
                m0 = DEEMPHASIS * v0;
                m1 = DEEMPHASIS * v1;
                unsafe {
                    *out_ptr.add(2 * n) += v0 / 32768.0;
                    *out_ptr.add(2 * n + 1) += v1 / 32768.0;
                }
            }
            state.deemphasis[0] = m0;
            state.deemphasis[1] = m1;
        } else {
            let mut m0 = state.deemphasis[0];
            let h0 = unsafe { state.history[0].as_ptr().add(state.history_len[0]) };
            let out_ptr = out.as_mut_ptr();
            for n in 0..frame_samples {
                let v0 = unsafe { *h0.add(n) } + m0;
                m0 = DEEMPHASIS * v0;
                unsafe {
                    *out_ptr.add(n) += v0 / 32768.0;
                }
            }
            state.deemphasis[0] = m0;
        }
    } else {
        for c in 0..decode_channels {
            let mut memory = state.deemphasis[c];
            let hist = &state.history[c];
            let len = state.history_len[c];
            for n in 0..frame_samples {
                let v = hist[len + n] + memory;
                memory = DEEMPHASIS * v;
                if n % d == 0 {
                    let sample = v / 32768.0;
                    out[(n / d) * output_channels + c] += sample;
                    if duplicate_mono {
                        out[(n / d) * output_channels + 1] += sample;
                    }
                }
            }
            state.deemphasis[c] = memory;
        }
        if duplicate_mono {
            state.deemphasis[1] = state.deemphasis[0];
        }
    }

    // Trim histories to the last HISTORY_SIZE samples.
    for c in 0..decode_channels {
        let hist_end = state.history_len[c] + frame_samples;
        if hist_end > HISTORY_KEEP_MAX {
            state.history[c].copy_within(hist_end - HISTORY_SIZE..hist_end, 0);
            state.history_len[c] = HISTORY_SIZE;
        } else {
            state.history_len[c] = hist_end;
        }
    }
    if duplicate_mono {
        let len = state.history_len[0];
        let (h0, h1) = state.history.split_at_mut(1);
        h1[0][..len].copy_from_slice(&h0[0][..len]);
        state.history_len[1] = len;
        state.tails[1] = state.tails[0];
        state.deemphasis[1] = state.deemphasis[0];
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
    fn mdct_accepts_oversized_input_via_fallback() {
        // Larger than MAX_FRAME_SIZE: must take the direct formula instead of
        // the fixed-size FFT buffers.
        let h = 962usize;
        let x: Vec<f32> = (0..h).map(|k| (k as f32 * 0.11).sin()).collect();
        let got = inverse_mdct(&x);
        assert_eq!(got.len(), h);
        assert!(got.iter().all(|v| v.is_finite()));
    }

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

    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    #[test]
    fn power9_mdct_signed_zero_matches_scalar() {
        if !crate::simd::power9_available() {
            return;
        }
        for &h in &[120usize, 240, 480, 960] {
            for pattern in 0..3 {
                let x: Vec<f32> = (0..h)
                    .map(|k| match pattern {
                        0 => 0.0,
                        1 => -0.0,
                        _ => {
                            if k % 2 == 0 {
                                0.0
                            } else {
                                -0.0
                            }
                        }
                    })
                    .collect();
                let scalar = inverse_mdct_scalar(&x);
                let got = inverse_mdct(&x);
                for j in 0..h {
                    assert_eq!(
                        scalar[j].to_bits(),
                        got[j].to_bits(),
                        "h={h} pattern={pattern} j={j} scalar={} simd={}",
                        scalar[j],
                        got[j]
                    );
                }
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

    #[cfg(target_arch = "riscv64")]
    #[test]
    fn rvv_combine_matches_scalar() {
        let trig = super::mdct_trig();
        let plans = super::fft_plans();
        for total in [60usize, 120, 240, 480] {
            let plan = plans.plans[total].as_ref().unwrap();
            let mut m = 1usize;
            for &radix in plan.factors.iter().rev() {
                let r = radix as usize;
                let n = m * r;
                if m >= 1 {
                    let tw = &trig.stages[super::stage_index(n).unwrap()];
                    let input: Vec<super::Complex> = (0..n)
                        .map(|i| {
                            let v = (i as f32 * 0.37 + 0.11).sin();
                            super::Complex::new(v, (v * 1.7).cos())
                        })
                        .collect();
                    let mut scalar = input.clone();
                    let mut vector = input.clone();
                    super::combine_block(&mut scalar, m, r, Some(tw), trig, false);
                    super::combine_block(&mut vector, m, r, Some(tw), trig, true);
                    for i in 0..n {
                        assert_eq!(
                            scalar[i].re.to_bits(),
                            vector[i].re.to_bits(),
                            "m={m} r={r} total={total} i={i} re"
                        );
                        assert_eq!(
                            scalar[i].im.to_bits(),
                            vector[i].im.to_bits(),
                            "m={m} r={r} total={total} i={i} im"
                        );
                    }
                }
                m = n;
            }
        }
    }

    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    #[test]
    fn power9_combine_preserves_zero_twiddle_bypass() {
        if !crate::simd::power9_available() {
            return;
        }
        let trig = super::mdct_trig();
        for (m, r) in [(4usize, 2usize), (4, 3), (4, 4), (6, 5)] {
            let n = m * r;
            let tw = &trig.stages[super::stage_index(n).unwrap()];
            let mut input = vec![super::Complex::default(); n];
            for s in 1..r {
                input[s * m] = super::Complex::new(f32::INFINITY, 1.0);
            }
            let mut scalar = input.clone();
            let mut vector = input.clone();
            super::combine_block(&mut scalar, m, r, Some(tw), trig, false);
            super::combine_block(&mut vector, m, r, Some(tw), trig, true);
            for i in 0..n {
                assert_eq!(
                    scalar[i].re.to_bits(),
                    vector[i].re.to_bits(),
                    "m={m} r={r} i={i} re scalar={} vector={}",
                    scalar[i].re,
                    vector[i].re
                );
                assert_eq!(
                    scalar[i].im.to_bits(),
                    vector[i].im.to_bits(),
                    "m={m} r={r} i={i} im scalar={} vector={}",
                    scalar[i].im,
                    vector[i].im
                );
            }
        }
    }
}
