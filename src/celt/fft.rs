//! Float FFT used by the CELT MDCT.
//!
//! This is a port of the subset of `kiss_fft.c` used by the decoder.  The
//! twiddle factors and bit-reversal tables are the ones of the reference
//! 48 kHz mode, so the arithmetic follows libopus exactly.
//!
//! The four sizes used by the 48 kHz mode (60, 120, 240 and 480 points) are
//! compiled as fixed stage sequences, so every loop bound, stride and
//! twiddle offset is a constant that LLVM can fold and unroll.  The
//! butterflies operate on the interleaved buffer with unchecked indexing;
//! the index invariants are documented next to each kernel.  The generic
//! table-driven implementation is kept in the test module as the reference
//! the specialized paths are checked against.

use super::tables;

#[derive(Clone, Copy, Default)]
struct Cpx {
    r: f32,
    i: f32,
}

/// Load complex element `i` of an interleaved buffer.
///
/// # Panics
///
/// In debug builds, if `i` is out of bounds.
#[inline(always)]
fn get(x: &[f32], i: usize) -> Cpx {
    debug_assert!(2 * i + 1 < x.len());
    unsafe {
        Cpx {
            r: *x.get_unchecked(2 * i),
            i: *x.get_unchecked(2 * i + 1),
        }
    }
}

/// Store complex element `i` of an interleaved buffer.
///
/// # Panics
///
/// In debug builds, if `i` is out of bounds.
#[inline(always)]
fn set(x: &mut [f32], i: usize, v: Cpx) {
    debug_assert!(2 * i + 1 < x.len());
    unsafe {
        *x.get_unchecked_mut(2 * i) = v.r;
        *x.get_unchecked_mut(2 * i + 1) = v.i;
    }
}

/// Twiddle factor `i`; callers never index past the 480-point table.
#[inline(always)]
fn twiddle(i: usize) -> Cpx {
    debug_assert!(2 * i + 1 < tables::FFT_TWIDDLES.len());
    unsafe {
        Cpx {
            r: *tables::FFT_TWIDDLES.get_unchecked(2 * i),
            i: *tables::FFT_TWIDDLES.get_unchecked(2 * i + 1),
        }
    }
}

#[inline(always)]
fn add(a: Cpx, b: Cpx) -> Cpx {
    Cpx {
        r: a.r + b.r,
        i: a.i + b.i,
    }
}

#[inline(always)]
fn sub(a: Cpx, b: Cpx) -> Cpx {
    Cpx {
        r: a.r - b.r,
        i: a.i - b.i,
    }
}

#[inline(always)]
fn cmul(a: Cpx, b: Cpx) -> Cpx {
    Cpx {
        r: a.r * b.r - a.i * b.i,
        i: a.r * b.i + a.i * b.r,
    }
}

#[inline(always)]
fn half(a: Cpx) -> Cpx {
    Cpx {
        r: a.r * 0.5,
        i: a.i * 0.5,
    }
}

/// One butterfly stage with all parameters as literals.
macro_rules! fft_stage {
    (2, $f:expr, $tw5:expr, $fs:expr, $m:expr, $n:expr, $mm:expr) => {
        kf_bfly2($f, $m, $n)
    };
    (3, $f:expr, $tw5:expr, $fs:expr, $m:expr, $n:expr, $mm:expr) => {
        kf_bfly3($f, $fs, $m, $n, $mm)
    };
    (4, $f:expr, $tw5:expr, $fs:expr, $m:expr, $n:expr, $mm:expr) => {
        kf_bfly4($f, $fs, $m, $n, $mm)
    };
    (5, $f:expr, $tw5:expr, $fs:expr, $m:expr, $n:expr, $mm:expr) => {
        kf_bfly5($f, $tw5, $fs, $m, $n, $mm)
    };
}

macro_rules! fft_stages {
    ($f:expr, $tw5:expr, $(($p:tt, $fs:tt, $m:tt, $n:tt, $mm:tt)),+ $(,)?) => {
        $( fft_stage!($p, $f, $tw5, $fs, $m, $n, $mm); )+
    };
}

/// One FFT size.  All sizes share the same twiddle table, exactly like the
/// reference build, where smaller FFTs point into the 480-point table.
/// `tw5` gathers the twiddles of the (single) radix-5 stage contiguously so
/// the NEON kernel can load four of them at a time.
pub struct KissFft {
    nfft: usize,
    bitrev: &'static [u16],
    tw5: Vec<f32>,
}

/// Radix-5 twiddles, tap-major: tap `t` for element `u` at `(t - 1) * m + u`.
fn gather_tw5(m: usize, fstride: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(8 * m);
    for tap in 1..=4 {
        for u in 0..m {
            let t = twiddle(tap * u * fstride);
            v.push(t.r);
            v.push(t.i);
        }
    }
    v
}

impl KissFft {
    pub fn new(nfft: usize) -> Self {
        // The radix-5 parameters (m, fstride) repeat the last stage of the
        // stage lists in `fft_impl`; the bit-exactness tests cover them.
        let (bitrev, tw5): (&'static [u16], Vec<f32>) = match nfft {
            480 => (&tables::FFT_BITREV_480, gather_tw5(96, 1)),
            240 => (&tables::FFT_BITREV_240, gather_tw5(48, 2)),
            120 => (&tables::FFT_BITREV_120, gather_tw5(24, 4)),
            60 => (&tables::FFT_BITREV_60, gather_tw5(12, 8)),
            _ => panic!("unsupported FFT size {nfft}"),
        };
        KissFft { nfft, bitrev, tw5 }
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.nfft
    }

    #[allow(dead_code)] // used by the unit tests
    pub fn bitrev(&self, i: usize) -> usize {
        self.bitrev[i] as usize
    }

    /// Bit-reversal of `i`, without bounds checks.
    ///
    /// The caller must have `i < nfft`; used by the MDCT pre-rotation.
    #[inline(always)]
    pub(crate) fn bitrev_unchecked(&self, i: usize) -> usize {
        debug_assert!(i < self.nfft);
        unsafe { *self.bitrev.get_unchecked(i) as usize }
    }

    /// In-place complex FFT (`opus_fft_impl`).  `fout` holds `nfft`
    /// interleaved complex values, already bit-reversed.
    pub fn fft_impl(&self, fout: &mut [f32]) {
        assert!(fout.len() >= 2 * self.nfft);
        let fout = &mut fout[..2 * self.nfft];
        let tw5 = &self.tw5[..];
        match self.nfft {
            // Stages, outermost (largest `m`) first, as (radix, fstride,
            // m, n, mm) with the values the generic driver computes from
            // the factor table.  `mm` is the group stride (`m` of the next
            // stage); `n * mm == nfft` at every stage.
            480 => {
                fft_stages!(
                    fout,
                    tw5,
                    (4, 120, 1, 120, 4),
                    (2, 60, 4, 60, 8),
                    (4, 15, 8, 15, 32),
                    (3, 5, 32, 5, 96),
                    (5, 1, 96, 1, 1)
                );
            }
            240 => {
                fft_stages!(
                    fout,
                    tw5,
                    (4, 120, 1, 60, 4),
                    (4, 30, 4, 15, 16),
                    (3, 10, 16, 5, 48),
                    (5, 2, 48, 1, 1)
                );
            }
            120 => {
                fft_stages!(
                    fout,
                    tw5,
                    (4, 120, 1, 30, 4),
                    (2, 15, 4, 15, 8),
                    (3, 20, 8, 5, 24),
                    (5, 4, 24, 1, 1)
                );
            }
            60 => {
                fft_stages!(
                    fout,
                    tw5,
                    (4, 120, 1, 15, 4),
                    (3, 40, 4, 5, 12),
                    (5, 8, 12, 1, 1)
                );
            }
            _ => unreachable!(),
        }
    }
}

/// Radix-2 butterfly.  `m` is always 4 in the standard mode (a radix-2 stage
/// directly follows a radix-4 one).
///
/// Index invariant: `base` visits `8 * n` consecutive complex slots and
/// `8 * n == nfft` for the sizes using this stage, so every access is in
/// bounds.
#[inline(always)]
fn kf_bfly2(fout: &mut [f32], m: usize, n: usize) {
    debug_assert_eq!(m, 4);
    const TW: f32 = 0.7071067812;
    let mut base = 0;
    for _ in 0..n {
        // The reference processes two groups of four complex values:
        // Fout[0..4] and Fout2 = Fout[4..8].
        for k in 0..4 {
            let a = get(fout, base + k);
            let b = get(fout, base + 4 + k);
            let t = match k {
                0 => b,
                1 => Cpx {
                    r: (b.r + b.i) * TW,
                    i: (b.i - b.r) * TW,
                },
                2 => Cpx { r: b.i, i: -b.r },
                _ => Cpx {
                    r: (b.i - b.r) * TW,
                    i: -(b.i + b.r) * TW,
                },
            };
            set(fout, base + 4 + k, sub(a, t));
            set(fout, base + k, add(a, t));
        }
        base += 8;
    }
}

/// Radix-4 butterfly.
///
/// Index invariant: for group `i` the kernel touches slots
/// `i * mm + k * m + u` with `k < 4`, `u < m`; `n * mm == nfft` and
/// `4 * m <= mm`, so the largest index is `(n - 1) * mm + 4 * m - 1 < nfft`.
/// Twiddle indices are `3 * (m - 1) * fstride` at most, inside the table for
/// every stage of every size (checked by the tests).
#[inline(always)]
fn kf_bfly4(fout: &mut [f32], fstride: usize, m: usize, n: usize, mm: usize) {
    if m == 1 {
        // Degenerate case where all the twiddles are 1.
        let mut base = 0;
        for _ in 0..n {
            let f0 = get(fout, base);
            let f1 = get(fout, base + 1);
            let f2 = get(fout, base + 2);
            let f3 = get(fout, base + 3);

            let s0 = sub(f0, f2);
            let f0n = add(f0, f2);
            let s1 = add(f1, f3);
            let f2n = sub(f0n, s1);
            let f0n = add(f0n, s1);
            let s1b = sub(f1, f3);

            set(fout, base, f0n);
            set(
                fout,
                base + 1,
                Cpx {
                    r: s0.r + s1b.i,
                    i: s0.i - s1b.r,
                },
            );
            set(fout, base + 2, f2n);
            set(
                fout,
                base + 3,
                Cpx {
                    r: s0.r - s1b.i,
                    i: s0.i + s1b.r,
                },
            );
            base += 4;
        }
    } else {
        let m2 = 2 * m;
        let m3 = 3 * m;
        for i in 0..n {
            let mut base = i * mm;
            let mut tw = 0;
            for _ in 0..m {
                let f0 = get(fout, base);
                let t1 = cmul(get(fout, base + m), twiddle(tw));
                let t2 = cmul(get(fout, base + m2), twiddle(2 * tw));
                let t3 = cmul(get(fout, base + m3), twiddle(3 * tw));

                let s5 = sub(f0, t2);
                let f0n = add(f0, t2);
                let s3 = add(t1, t3);
                let s4 = sub(t1, t3);

                set(fout, base + m2, sub(f0n, s3));
                set(fout, base, add(f0n, s3));
                set(
                    fout,
                    base + m,
                    Cpx {
                        r: s5.r + s4.i,
                        i: s5.i - s4.r,
                    },
                );
                set(
                    fout,
                    base + m3,
                    Cpx {
                        r: s5.r - s4.i,
                        i: s5.i + s4.r,
                    },
                );

                base += 1;
                tw += fstride;
            }
        }
    }
}

/// Radix-3 butterfly.
///
/// Index invariant as for [`kf_bfly4`] with `k < 3`; twiddle indices are at
/// most `2 * (m - 1) * fstride`.
#[inline(always)]
fn kf_bfly3(fout: &mut [f32], fstride: usize, m: usize, n: usize, mm: usize) {
    let m2 = 2 * m;
    let epi3 = twiddle(fstride * m).i;
    for i in 0..n {
        let mut base = i * mm;
        let mut tw1 = 0;
        let mut tw2 = 0;
        for _ in 0..m {
            let s1 = cmul(get(fout, base + m), twiddle(tw1));
            let s2 = cmul(get(fout, base + m2), twiddle(tw2));
            tw1 += fstride;
            tw2 += 2 * fstride;

            let s3 = add(s1, s2);
            let mut s0 = sub(s1, s2);

            let f0 = get(fout, base);
            let fm = sub(f0, half(s3));
            s0.r *= epi3;
            s0.i *= epi3;
            let f0n = add(f0, s3);

            set(
                fout,
                base + m2,
                Cpx {
                    r: fm.r + s0.i,
                    i: fm.i - s0.r,
                },
            );
            set(
                fout,
                base + m,
                Cpx {
                    r: fm.r - s0.i,
                    i: fm.i + s0.r,
                },
            );
            set(fout, base, f0n);
            base += 1;
        }
    }
}

/// Radix-5 butterfly.
///
/// Index invariant as for [`kf_bfly4`] with `k < 5`; twiddle indices are at
/// most `4 * (m - 1) * fstride`.
#[inline(always)]
fn kf_bfly5(fout: &mut [f32], tw5: &[f32], fstride: usize, m: usize, n: usize, mm: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the stage invariants documented on `kf_bfly5_scalar` hold.
        unsafe { neon::kf_bfly5(fout, tw5, fstride, m, n, mm) };
    }
    #[cfg(target_arch = "riscv64")]
    {
        if crate::arch::has_rvv() {
            // SAFETY: the stage invariants documented on `kf_bfly5_scalar`
            // hold, and `tw5` holds `4 * m` complex twiddles.
            unsafe { rvv::kf_bfly5(fout, tw5, fstride, m, n, mm) };
        } else {
            let _ = tw5;
            kf_bfly5_scalar(fout, fstride, m, n, mm);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    {
        let _ = tw5;
        kf_bfly5_scalar(fout, fstride, m, n, mm);
    }
}

#[allow(dead_code)] // scalar reference for non-accelerated targets and the tests
fn kf_bfly5_scalar(fout: &mut [f32], fstride: usize, m: usize, n: usize, mm: usize) {
    let ya = twiddle(fstride * m);
    let yb = twiddle(fstride * 2 * m);
    for i in 0..n {
        let mut base = i * mm;
        for u in 0..m {
            let f0 = get(fout, base);
            let s1 = cmul(get(fout, base + m), twiddle(u * fstride));
            let s2 = cmul(get(fout, base + 2 * m), twiddle(2 * u * fstride));
            let s3 = cmul(get(fout, base + 3 * m), twiddle(3 * u * fstride));
            let s4 = cmul(get(fout, base + 4 * m), twiddle(4 * u * fstride));

            let s7 = add(s1, s4);
            let s10 = sub(s1, s4);
            let s8 = add(s2, s3);
            let s9 = sub(s2, s3);

            let f0n = add(f0, add(s7, s8));
            let s5 = Cpx {
                r: f0.r + (s7.r * ya.r + s8.r * yb.r),
                i: f0.i + (s7.i * ya.r + s8.i * yb.r),
            };
            let s6 = Cpx {
                r: s10.i * ya.i + s9.i * yb.i,
                i: -(s10.r * ya.i + s9.r * yb.i),
            };
            let f1 = sub(s5, s6);
            let f4 = add(s5, s6);

            let s11 = Cpx {
                r: f0.r + (s7.r * yb.r + s8.r * ya.r),
                i: f0.i + (s7.i * yb.r + s8.i * ya.r),
            };
            let s12 = Cpx {
                r: s9.i * ya.i - s10.i * yb.i,
                i: s10.r * yb.i - s9.r * ya.i,
            };
            let f2 = add(s11, s12);
            let f3 = sub(s11, s12);

            set(fout, base, f0n);
            set(fout, base + m, f1);
            set(fout, base + 2 * m, f2);
            set(fout, base + 3 * m, f3);
            set(fout, base + 4 * m, f4);
            base += 1;
        }
    }
}

/// NEON radix-5 butterfly.  Every lane performs exactly the same `f32`
/// multiply/add sequence, in the same order, as `kf_bfly5_scalar`.
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use core::arch::aarch64::*;

    /// Complex product of interleaved `(re, im)` vectors.
    #[inline(always)]
    unsafe fn cmulq(x: float32x4x2_t, t: float32x4x2_t) -> (float32x4_t, float32x4_t) {
        (
            vsubq_f32(vmulq_f32(x.0, t.0), vmulq_f32(x.1, t.1)),
            vaddq_f32(vmulq_f32(x.0, t.1), vmulq_f32(x.1, t.0)),
        )
    }

    /// # Safety
    ///
    /// `fout` must hold `nfft` complex values; `tw` must hold the gathered
    /// radix-5 twiddles (`4 * m` complex); `n * mm == nfft` and
    /// `5 * m <= mm`.
    pub(super) unsafe fn kf_bfly5(
        fout: &mut [f32],
        tw: &[f32],
        fstride: usize,
        m: usize,
        n: usize,
        mm: usize,
    ) {
        let ya = twiddle(fstride * m);
        let yb = twiddle(fstride * 2 * m);
        let yar = vdupq_n_f32(ya.r);
        let yai = vdupq_n_f32(ya.i);
        let ybr = vdupq_n_f32(yb.r);
        let ybi = vdupq_n_f32(yb.i);

        let fp = fout.as_mut_ptr();
        let tp = tw.as_ptr();
        for i in 0..n {
            let base = i * mm;
            let mut u = 0;
            while u + 4 <= m {
                let p0 = fp.add(2 * (base + u));
                let f0 = vld2q_f32(p0);
                let x1 = vld2q_f32(p0.add(2 * m));
                let x2 = vld2q_f32(p0.add(4 * m));
                let x3 = vld2q_f32(p0.add(6 * m));
                let x4 = vld2q_f32(p0.add(8 * m));

                let t1 = vld2q_f32(tp.add(2 * u));
                let t2 = vld2q_f32(tp.add(2 * (u + m)));
                let t3 = vld2q_f32(tp.add(2 * (u + 2 * m)));
                let t4 = vld2q_f32(tp.add(2 * (u + 3 * m)));

                let (s1r, s1i) = cmulq(x1, t1);
                let (s2r, s2i) = cmulq(x2, t2);
                let (s3r, s3i) = cmulq(x3, t3);
                let (s4r, s4i) = cmulq(x4, t4);

                let s7r = vaddq_f32(s1r, s4r);
                let s7i = vaddq_f32(s1i, s4i);
                let s10r = vsubq_f32(s1r, s4r);
                let s10i = vsubq_f32(s1i, s4i);
                let s8r = vaddq_f32(s2r, s3r);
                let s8i = vaddq_f32(s2i, s3i);
                let s9r = vsubq_f32(s2r, s3r);
                let s9i = vsubq_f32(s2i, s3i);

                let f0nr = vaddq_f32(f0.0, vaddq_f32(s7r, s8r));
                let f0ni = vaddq_f32(f0.1, vaddq_f32(s7i, s8i));
                let s5r = vaddq_f32(f0.0, vaddq_f32(vmulq_f32(s7r, yar), vmulq_f32(s8r, ybr)));
                let s5i = vaddq_f32(f0.1, vaddq_f32(vmulq_f32(s7i, yar), vmulq_f32(s8i, ybr)));
                let s6r = vaddq_f32(vmulq_f32(s10i, yai), vmulq_f32(s9i, ybi));
                let s6i = vnegq_f32(vaddq_f32(vmulq_f32(s10r, yai), vmulq_f32(s9r, ybi)));
                let f1r = vsubq_f32(s5r, s6r);
                let f1i = vsubq_f32(s5i, s6i);
                let f4r = vaddq_f32(s5r, s6r);
                let f4i = vaddq_f32(s5i, s6i);

                let s11r = vaddq_f32(f0.0, vaddq_f32(vmulq_f32(s7r, ybr), vmulq_f32(s8r, yar)));
                let s11i = vaddq_f32(f0.1, vaddq_f32(vmulq_f32(s7i, ybr), vmulq_f32(s8i, yar)));
                let s12r = vsubq_f32(vmulq_f32(s9i, yai), vmulq_f32(s10i, ybi));
                let s12i = vsubq_f32(vmulq_f32(s10r, ybi), vmulq_f32(s9r, yai));
                let f2r = vaddq_f32(s11r, s12r);
                let f2i = vaddq_f32(s11i, s12i);
                let f3r = vsubq_f32(s11r, s12r);
                let f3i = vsubq_f32(s11i, s12i);

                vst2q_f32(p0, float32x4x2_t(f0nr, f0ni));
                vst2q_f32(p0.add(2 * m), float32x4x2_t(f1r, f1i));
                vst2q_f32(p0.add(4 * m), float32x4x2_t(f2r, f2i));
                vst2q_f32(p0.add(6 * m), float32x4x2_t(f3r, f3i));
                vst2q_f32(p0.add(8 * m), float32x4x2_t(f4r, f4i));
                u += 4;
            }
            // `m` is a multiple of 4 for every stage in use; keep the tail
            // for completeness.
            while u < m {
                let b = base + u;
                let f0 = get(fout, b);
                let s1 = cmul(get(fout, b + m), twiddle(u * fstride));
                let s2 = cmul(get(fout, b + 2 * m), twiddle(2 * u * fstride));
                let s3 = cmul(get(fout, b + 3 * m), twiddle(3 * u * fstride));
                let s4 = cmul(get(fout, b + 4 * m), twiddle(4 * u * fstride));

                let s7 = add(s1, s4);
                let s10 = sub(s1, s4);
                let s8 = add(s2, s3);
                let s9 = sub(s2, s3);

                let f0n = add(f0, add(s7, s8));
                let s5 = Cpx {
                    r: f0.r + (s7.r * ya.r + s8.r * yb.r),
                    i: f0.i + (s7.i * ya.r + s8.i * yb.r),
                };
                let s6 = Cpx {
                    r: s10.i * ya.i + s9.i * yb.i,
                    i: -(s10.r * ya.i + s9.r * yb.i),
                };
                let f1 = sub(s5, s6);
                let f4 = add(s5, s6);

                let s11 = Cpx {
                    r: f0.r + (s7.r * yb.r + s8.r * ya.r),
                    i: f0.i + (s7.i * yb.r + s8.i * ya.r),
                };
                let s12 = Cpx {
                    r: s9.i * ya.i - s10.i * yb.i,
                    i: s10.r * yb.i - s9.r * ya.i,
                };
                let f2 = add(s11, s12);
                let f3 = sub(s11, s12);

                set(fout, b, f0n);
                set(fout, b + m, f1);
                set(fout, b + 2 * m, f2);
                set(fout, b + 3 * m, f3);
                set(fout, b + 4 * m, f4);
                u += 1;
            }
        }
    }
}

/// RVV radix-5 butterfly.  Every lane performs exactly the same `f32`
/// multiply/add sequence, in the same order, as `kf_bfly5_scalar`.
///
/// The kernel is vector-length agnostic: every block sets `vsetvli` with the
/// remaining butterfly count as AVL and advances the pointers by the `vl` it
/// returns.  It only uses `e32, m1`, which is valid down to VLEN=64
/// (VLMAX=2), and keeps no vector state in memory.  The assembly contract is
/// documented on the module: it clobbers all vector registers it names plus
/// `vl`/`vtype`, which it saves and restores.
#[cfg(target_arch = "riscv64")]
mod rvv {
    use super::*;
    use core::arch::global_asm;

    extern "C" {
        fn kf_bfly5_rvv(
            fout: *mut f32,
            tw: *const f32,
            m: usize,
            n: usize,
            mm: usize,
            ya_r: f32,
            ya_i: f32,
            yb_r: f32,
            yb_i: f32,
        );
    }

    /// # Safety
    ///
    /// `fout` must hold `nfft` complex values; `tw` must hold the gathered
    /// radix-5 twiddles (`4 * m` complex); `n * mm == nfft` and
    /// `5 * m <= mm`.
    pub(super) unsafe fn kf_bfly5(
        fout: &mut [f32],
        tw: &[f32],
        fstride: usize,
        m: usize,
        n: usize,
        mm: usize,
    ) {
        let ya = twiddle(fstride * m);
        let yb = twiddle(fstride * 2 * m);
        kf_bfly5_rvv(
            fout.as_mut_ptr(),
            tw.as_ptr(),
            m,
            n,
            mm,
            ya.r,
            ya.i,
            yb.r,
            yb.i,
        );
    }

    global_asm!(
        r#"
        .text
        .option push
        .option arch, +v
        .global kf_bfly5_rvv
        .type kf_bfly5_rvv, @function
kf_bfly5_rvv:
        addi sp, sp, -80
        sd s0, 0(sp)
        sd s1, 8(sp)
        sd s2, 16(sp)
        sd s3, 24(sp)
        sd s4, 32(sp)
        sd s5, 40(sp)
        sd s6, 48(sp)
        sd s7, 56(sp)
        csrr t0, vtype
        csrr t1, vl
        sd t0, 64(sp)
        sd t1, 72(sp)

        mv s0, a0              # fout
        mv s1, a1              # gathered radix-5 twiddles
        mv s2, a2              # m
        mv s3, a3              # n
        mv s4, a4              # mm

        li s5, 0               # i
1:
        slli t0, s5, 3
        mul t0, t0, s4
        add t0, t0, s0         # &fout[2 * i * mm]
        li s6, 0               # u
2:
        sub t1, s2, s6
        vsetvli t2, t1, e32, m1, ta, ma   # vl = min(m - u, VLMAX)
        slli t3, s6, 3
        add t3, t3, t0         # &fout[2 * (i * mm + u)]
        slli t4, s6, 3
        add t4, t4, s1         # &tw[2 * u]
        slli t5, s2, 3         # 8 * m bytes between taps

        vlseg2e32.v v2, (t3)
        add t6, t3, t5
        vlseg2e32.v v4, (t6)
        add t6, t6, t5
        vlseg2e32.v v6, (t6)
        add t6, t6, t5
        vlseg2e32.v v8, (t6)
        add t6, t6, t5
        vlseg2e32.v v10, (t6)

        vlseg2e32.v v12, (t4)
        add t6, t4, t5
        vlseg2e32.v v14, (t6)
        add t6, t6, t5
        vlseg2e32.v v16, (t6)
        add t6, t6, t5
        vlseg2e32.v v18, (t6)

        # s1 = x1 * t1
        vfmul.vv v20, v4, v12
        vfmul.vv v22, v5, v13
        vfsub.vv v20, v20, v22
        vfmul.vv v21, v4, v13
        vfmul.vv v22, v5, v12
        vfadd.vv v21, v21, v22
        # s2 = x2 * t2
        vfmul.vv v22, v6, v14
        vfmul.vv v24, v7, v15
        vfsub.vv v22, v22, v24
        vfmul.vv v23, v6, v15
        vfmul.vv v24, v7, v14
        vfadd.vv v23, v23, v24
        # s3 = x3 * t3
        vfmul.vv v24, v8, v16
        vfmul.vv v26, v9, v17
        vfsub.vv v24, v24, v26
        vfmul.vv v25, v8, v17
        vfmul.vv v26, v9, v16
        vfadd.vv v25, v25, v26
        # s4 = x4 * t4
        vfmul.vv v26, v10, v18
        vfmul.vv v28, v11, v19
        vfsub.vv v26, v26, v28
        vfmul.vv v27, v10, v19
        vfmul.vv v28, v11, v18
        vfadd.vv v27, v27, v28

        # s7 = s1 + s4, s10 = s1 - s4
        vfadd.vv v4, v20, v26
        vfadd.vv v5, v21, v27
        vfsub.vv v6, v20, v26
        vfsub.vv v7, v21, v27
        # s8 = s2 + s3, s9 = s2 - s3
        vfadd.vv v8, v22, v24
        vfadd.vv v9, v23, v25
        vfsub.vv v10, v22, v24
        vfsub.vv v11, v23, v25

        # f0n = f0 + (s7 + s8)
        vfadd.vv v12, v4, v8
        vfadd.vv v13, v5, v9
        vfadd.vv v12, v12, v2
        vfadd.vv v13, v13, v3

        # s5.r = f0.r + (s7.r * ya.r + s8.r * yb.r)
        # s5.i = f0.i + (s7.i * ya.r + s8.i * yb.r)
        vfmul.vf v14, v4, fa0
        vfmul.vf v16, v8, fa2
        vfadd.vv v14, v14, v16
        vfadd.vv v14, v14, v2
        vfmul.vf v15, v5, fa0
        vfmul.vf v17, v9, fa2
        vfadd.vv v15, v15, v17
        vfadd.vv v15, v15, v3

        # s6.r = s10.i * ya.i + s9.i * yb.i
        # s6.i = -(s10.r * ya.i + s9.r * yb.i)
        vfmul.vf v18, v7, fa1
        vfmul.vf v20, v11, fa3
        vfadd.vv v18, v18, v20
        vfmul.vf v19, v6, fa1
        vfmul.vf v21, v10, fa3
        vfadd.vv v19, v19, v21
        vfneg.v v19, v19

        # f1 = s5 - s6, f4 = s5 + s6
        vfsub.vv v22, v14, v18
        vfsub.vv v23, v15, v19
        vfadd.vv v24, v14, v18
        vfadd.vv v25, v15, v19

        # s11.r = f0.r + (s7.r * yb.r + s8.r * ya.r)
        # s11.i = f0.i + (s7.i * yb.r + s8.i * ya.r)
        vfmul.vf v26, v4, fa2
        vfmul.vf v28, v8, fa0
        vfadd.vv v26, v26, v28
        vfadd.vv v26, v26, v2
        vfmul.vf v27, v5, fa2
        vfmul.vf v29, v9, fa0
        vfadd.vv v27, v27, v29
        vfadd.vv v27, v27, v3

        # s12.r = s9.i * ya.i - s10.i * yb.i
        # s12.i = s10.r * yb.i - s9.r * ya.i
        vfmul.vf v30, v11, fa1
        vfmul.vf v31, v7, fa3
        vfsub.vv v30, v30, v31
        vfmul.vf v6, v6, fa3
        vfmul.vf v10, v10, fa1
        vfsub.vv v6, v6, v10

        # f2 = s11 + s12, f3 = s11 - s12
        vfadd.vv v8, v26, v30
        vfadd.vv v9, v27, v6
        vfsub.vv v10, v26, v30
        vfsub.vv v11, v27, v6

        vsseg2e32.v v12, (t3)
        add t6, t3, t5
        vsseg2e32.v v22, (t6)
        add t6, t6, t5
        vsseg2e32.v v8, (t6)
        add t6, t6, t5
        vsseg2e32.v v10, (t6)
        add t6, t6, t5
        vsseg2e32.v v24, (t6)

        add s6, s6, t2
        blt s6, s2, 2b
        addi s5, s5, 1
        blt s5, s3, 1b

        ld t0, 64(sp)
        ld t1, 72(sp)
        vsetvl zero, t1, t0
        ld s0, 0(sp)
        ld s1, 8(sp)
        ld s2, 16(sp)
        ld s3, 24(sp)
        ld s4, 32(sp)
        ld s5, 40(sp)
        ld s6, 48(sp)
        ld s7, 56(sp)
        addi sp, sp, 80
        ret
        .size kf_bfly5_rvv, .-kf_bfly5_rvv
        .option pop
        "#
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The generic table-driven implementation, kept as the reference the
    /// specialized stage sequences are checked against.
    mod reference {
        use super::super::*;

        const MAX_FACTORS: usize = 8;

        // Reference factorizations of the 48 kHz mode, as `(radix, remaining)`.
        const FACTORS_480: &[(usize, usize)] = &[(5, 96), (3, 32), (4, 8), (2, 4), (4, 1)];
        const FACTORS_240: &[(usize, usize)] = &[(5, 48), (3, 16), (4, 4), (4, 1)];
        const FACTORS_120: &[(usize, usize)] = &[(5, 24), (3, 8), (2, 4), (4, 1)];
        const FACTORS_60: &[(usize, usize)] = &[(5, 12), (3, 4), (4, 1)];

        pub fn factors(nfft: usize) -> &'static [(usize, usize)] {
            match nfft {
                480 => FACTORS_480,
                240 => FACTORS_240,
                120 => FACTORS_120,
                60 => FACTORS_60,
                _ => panic!("unsupported FFT size {nfft}"),
            }
        }

        fn shift(nfft: usize) -> usize {
            match nfft {
                480 => 0,
                240 => 1,
                120 => 2,
                60 => 3,
                _ => panic!("unsupported FFT size {nfft}"),
            }
        }

        pub fn fft_impl(nfft: usize, fout: &mut [f32]) {
            assert!(fout.len() >= 2 * nfft);
            let factors = factors(nfft);
            let shift = shift(nfft);

            let mut fstride = [0usize; MAX_FACTORS + 1];
            fstride[0] = 1;
            let mut l = 0;
            loop {
                let (p, m) = factors[l];
                fstride[l + 1] = fstride[l] * p;
                l += 1;
                if m == 1 {
                    break;
                }
            }
            let mut m = factors[l - 1].1;
            for i in (0..l).rev() {
                let m2 = if i != 0 { factors[i - 1].1 } else { 1 };
                match factors[i].0 {
                    2 => bfly2(fout, m, fstride[i]),
                    4 => bfly4(fout, fstride[i] << shift, m, fstride[i], m2),
                    3 => bfly3(fout, fstride[i] << shift, m, fstride[i], m2),
                    5 => bfly5(fout, fstride[i] << shift, m, fstride[i], m2),
                    _ => unreachable!(),
                }
                m = m2;
            }
        }

        #[inline(always)]
        fn get(x: &[f32], i: usize) -> Cpx {
            Cpx {
                r: x[2 * i],
                i: x[2 * i + 1],
            }
        }

        #[inline(always)]
        fn set(x: &mut [f32], i: usize, v: Cpx) {
            x[2 * i] = v.r;
            x[2 * i + 1] = v.i;
        }

        fn bfly2(fout: &mut [f32], _m: usize, n: usize) {
            const TW: f32 = 0.7071067812;
            let mut base = 0;
            for _ in 0..n {
                for k in 0..4 {
                    let a = get(fout, base + k);
                    let b = get(fout, base + 4 + k);
                    let t = match k {
                        0 => b,
                        1 => Cpx {
                            r: (b.r + b.i) * TW,
                            i: (b.i - b.r) * TW,
                        },
                        2 => Cpx { r: b.i, i: -b.r },
                        _ => Cpx {
                            r: (b.i - b.r) * TW,
                            i: -(b.i + b.r) * TW,
                        },
                    };
                    set(fout, base + 4 + k, sub(a, t));
                    set(fout, base + k, add(a, t));
                }
                base += 8;
            }
        }

        fn bfly4(fout: &mut [f32], fstride: usize, m: usize, n: usize, mm: usize) {
            if m == 1 {
                let mut base = 0;
                for _ in 0..n {
                    let f0 = get(fout, base);
                    let f1 = get(fout, base + 1);
                    let f2 = get(fout, base + 2);
                    let f3 = get(fout, base + 3);

                    let s0 = sub(f0, f2);
                    let f0n = add(f0, f2);
                    let s1 = add(f1, f3);
                    let f2n = sub(f0n, s1);
                    let f0n = add(f0n, s1);
                    let s1b = sub(f1, f3);

                    set(fout, base, f0n);
                    set(
                        fout,
                        base + 1,
                        Cpx {
                            r: s0.r + s1b.i,
                            i: s0.i - s1b.r,
                        },
                    );
                    set(fout, base + 2, f2n);
                    set(
                        fout,
                        base + 3,
                        Cpx {
                            r: s0.r - s1b.i,
                            i: s0.i + s1b.r,
                        },
                    );
                    base += 4;
                }
            } else {
                let m2 = 2 * m;
                let m3 = 3 * m;
                for i in 0..n {
                    let mut base = i * mm;
                    let mut tw = 0;
                    for _ in 0..m {
                        let f0 = get(fout, base);
                        let t1 = cmul(get(fout, base + m), twiddle(tw));
                        let t2 = cmul(get(fout, base + m2), twiddle(2 * tw));
                        let t3 = cmul(get(fout, base + m3), twiddle(3 * tw));

                        let s5 = sub(f0, t2);
                        let f0n = add(f0, t2);
                        let s3 = add(t1, t3);
                        let s4 = sub(t1, t3);

                        set(fout, base + m2, sub(f0n, s3));
                        set(fout, base, add(f0n, s3));
                        set(
                            fout,
                            base + m,
                            Cpx {
                                r: s5.r + s4.i,
                                i: s5.i - s4.r,
                            },
                        );
                        set(
                            fout,
                            base + m3,
                            Cpx {
                                r: s5.r - s4.i,
                                i: s5.i + s4.r,
                            },
                        );

                        base += 1;
                        tw += fstride;
                    }
                }
            }
        }

        fn bfly3(fout: &mut [f32], fstride: usize, m: usize, n: usize, mm: usize) {
            let m2 = 2 * m;
            let epi3 = twiddle(fstride * m).i;
            for i in 0..n {
                let mut base = i * mm;
                let mut tw1 = 0;
                let mut tw2 = 0;
                for _ in 0..m {
                    let s1 = cmul(get(fout, base + m), twiddle(tw1));
                    let s2 = cmul(get(fout, base + m2), twiddle(tw2));
                    tw1 += fstride;
                    tw2 += 2 * fstride;

                    let s3 = add(s1, s2);
                    let mut s0 = sub(s1, s2);

                    let f0 = get(fout, base);
                    let fm = sub(f0, half(s3));
                    s0.r *= epi3;
                    s0.i *= epi3;
                    let f0n = add(f0, s3);

                    set(
                        fout,
                        base + m2,
                        Cpx {
                            r: fm.r + s0.i,
                            i: fm.i - s0.r,
                        },
                    );
                    set(
                        fout,
                        base + m,
                        Cpx {
                            r: fm.r - s0.i,
                            i: fm.i + s0.r,
                        },
                    );
                    set(fout, base, f0n);
                    base += 1;
                }
            }
        }

        fn bfly5(fout: &mut [f32], fstride: usize, m: usize, n: usize, mm: usize) {
            let ya = twiddle(fstride * m);
            let yb = twiddle(fstride * 2 * m);
            for i in 0..n {
                let mut base = i * mm;
                for u in 0..m {
                    let f0 = get(fout, base);
                    let s1 = cmul(get(fout, base + m), twiddle(u * fstride));
                    let s2 = cmul(get(fout, base + 2 * m), twiddle(2 * u * fstride));
                    let s3 = cmul(get(fout, base + 3 * m), twiddle(3 * u * fstride));
                    let s4 = cmul(get(fout, base + 4 * m), twiddle(4 * u * fstride));

                    let s7 = add(s1, s4);
                    let s10 = sub(s1, s4);
                    let s8 = add(s2, s3);
                    let s9 = sub(s2, s3);

                    let f0n = add(f0, add(s7, s8));
                    let s5 = Cpx {
                        r: f0.r + (s7.r * ya.r + s8.r * yb.r),
                        i: f0.i + (s7.i * ya.r + s8.i * yb.r),
                    };
                    let s6 = Cpx {
                        r: s10.i * ya.i + s9.i * yb.i,
                        i: -(s10.r * ya.i + s9.r * yb.i),
                    };
                    let f1 = sub(s5, s6);
                    let f4 = add(s5, s6);

                    let s11 = Cpx {
                        r: f0.r + (s7.r * yb.r + s8.r * ya.r),
                        i: f0.i + (s7.i * yb.r + s8.i * ya.r),
                    };
                    let s12 = Cpx {
                        r: s9.i * ya.i - s10.i * yb.i,
                        i: s10.r * yb.i - s9.r * ya.i,
                    };
                    let f2 = add(s11, s12);
                    let f3 = sub(s11, s12);

                    set(fout, base, f0n);
                    set(fout, base + m, f1);
                    set(fout, base + 2 * m, f2);
                    set(fout, base + 3 * m, f3);
                    set(fout, base + 4 * m, f4);
                    base += 1;
                }
            }
        }
    }

    fn pseudo_random(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..2 * n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    /// The specialized stage sequences must be bit-identical to the generic
    /// table-driven driver: the arithmetic order is unchanged, only constant
    /// folding differs.
    #[test]
    fn specialized_matches_generic() {
        for &n in &[60usize, 120, 240, 480] {
            for seed in [1u32, 2, 3] {
                let src = pseudo_random(n, seed);
                let fft = KissFft::new(n);
                let mut fast = src.clone();
                let mut slow = src;
                fft.fft_impl(&mut fast);
                reference::fft_impl(n, &mut slow);
                for (i, (a, b)) in fast.iter().zip(slow.iter()).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "n={n} seed={seed} i={i}");
                }
            }
        }
    }

    /// Compare against a straightforward O(n^2) DFT.
    #[test]
    fn matches_naive_dft() {
        use std::f64::consts::PI;
        for &n in &[60usize, 120, 240, 480] {
            let src = pseudo_random(n, 42);
            // Bit-reverse the input, as the MDCT pre-rotation does.
            let fft = KissFft::new(n);
            let mut buf = vec![0f32; 2 * n];
            for k in 0..n {
                let r = fft.bitrev(k);
                buf[2 * r] = src[2 * k];
                buf[2 * r + 1] = src[2 * k + 1];
            }
            fft.fft_impl(&mut buf);
            for f in 0..n {
                let (mut re, mut im) = (0f64, 0f64);
                for k in 0..n {
                    let ph = -2.0 * PI * (f * k % n) as f64 / n as f64;
                    let (s, c) = (ph.sin(), ph.cos());
                    let (xr, xi) = (src[2 * k] as f64, src[2 * k + 1] as f64);
                    re += xr * c - xi * s;
                    im += xr * s + xi * c;
                }
                let dr = (buf[2 * f] as f64 - re).abs();
                let di = (buf[2 * f + 1] as f64 - im).abs();
                assert!(
                    dr < 1e-4 * n as f64 && di < 1e-4 * n as f64,
                    "n={n} f={f}: got ({}, {}) want ({re}, {im})",
                    buf[2 * f],
                    buf[2 * f + 1]
                );
            }
        }
    }

    #[test]
    fn fft_roundtrip_energy() {
        // A complex exponential at bin 7 must map to a single peak.
        for &n in &[60usize, 120, 240, 480] {
            let fft = KissFft::new(n);
            let mut data = vec![0f32; 2 * n];
            for k in 0..n {
                let phase = 2.0 * std::f32::consts::PI * 7.0 * k as f32 / n as f32;
                data[2 * k] = phase.cos();
                data[2 * k + 1] = phase.sin();
            }
            // Bit-reverse the input, as opus_fft does.
            let mut inb = vec![0f32; 2 * n];
            for k in 0..n {
                let r = fft.bitrev(k);
                inb[2 * r] = data[2 * k];
                inb[2 * r + 1] = data[2 * k + 1];
            }
            fft.fft_impl(&mut inb);
            let mut best = 0;
            let mut bestv = 0f32;
            for k in 0..n {
                let v = inb[2 * k] * inb[2 * k] + inb[2 * k + 1] * inb[2 * k + 1];
                if v > bestv {
                    bestv = v;
                    best = k;
                }
            }
            assert_eq!(best, 7, "n={n}");
            assert!((bestv - (n * n) as f32).abs() < 1.0, "n={n} peak {bestv}");
        }
    }

    /// The riscv64 vector radix-5 kernel against the scalar reference for
    /// every small `m`, so the vector tail (m not a multiple of the lane
    /// count) is exercised at every VLEN: at VLEN=64 (vlmax 2), 128 (4),
    /// 256 (8) and 512 (16) the same loop takes a different number of
    /// blocks and a different tail.
    #[cfg(target_arch = "riscv64")]
    #[test]
    fn rvv_bfly5_matches_scalar_all_tails() {
        if !crate::arch::has_rvv() {
            return;
        }
        let mut seed = 7u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        for m in 1..=65usize {
            for n in 1..=3usize {
                let mm = 5 * m;
                let nfft = n * mm;
                let src: Vec<f32> = (0..2 * nfft).map(|_| next()).collect();
                let tw: Vec<f32> = (1..=4)
                    .flat_map(|t| {
                        (0..m).flat_map(move |u| {
                            let w = twiddle(t * u);
                            [w.r, w.i]
                        })
                    })
                    .collect();
                let mut fast = src.clone();
                let mut slow = src;
                unsafe { rvv::kf_bfly5(&mut fast, &tw, 1, m, n, mm) };
                kf_bfly5_scalar(&mut slow, 1, m, n, mm);
                for (i, (a, b)) in fast.iter().zip(slow.iter()).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "m={m} n={n} i={i}");
                }
            }
        }
    }

    /// A/B micro-benchmark of the riscv64 radix-5 kernel against the scalar
    /// reference; run with
    /// `cargo test --release --lib celt::fft::tests::bench_bfly5_rvv -- --ignored --nocapture`.
    #[cfg(target_arch = "riscv64")]
    #[test]
    #[ignore]
    fn bench_bfly5_rvv() {
        use std::hint::black_box;
        use std::time::Instant;
        assert!(
            crate::arch::has_rvv(),
            "the vector extension is required for this benchmark"
        );
        let iters = 200_000;
        for &nfft in &[60usize, 120, 240, 480] {
            let fft = KissFft::new(nfft);
            let m = nfft / 5;
            let tw = &fft.tw5;
            // Same input class as bench_fft_impl.
            let src: Vec<f32> = (0..2 * nfft)
                .map(|k| (((k * 37) % 101) as f32) * 0.01 - 0.5)
                .collect();
            let mut data = src.clone();
            for _ in 0..1000 {
                kf_bfly5_scalar(&mut data, 1, m, 1, 1);
            }
            let start = Instant::now();
            for _ in 0..iters {
                kf_bfly5_scalar(black_box(&mut data), black_box(1), m, 1, 1);
            }
            let scalar = start.elapsed().as_secs_f64();
            for _ in 0..1000 {
                unsafe { rvv::kf_bfly5(&mut data, tw, 1, m, 1, 1) };
            }
            let start = Instant::now();
            for _ in 0..iters {
                unsafe { rvv::kf_bfly5(black_box(&mut data), black_box(tw), 1, m, 1, 1) };
            }
            let vector = start.elapsed().as_secs_f64();
            black_box(&data);
            println!(
                "bfly5 n={nfft} m={m}: scalar {:6.1} ns/op  rvv {:6.1} ns/op  speedup {:.2}x",
                scalar * 1e9 / iters as f64,
                vector * 1e9 / iters as f64,
                scalar / vector
            );
        }
    }

    /// Micro-benchmark for `fft_impl`; run with
    /// `cargo test --release --lib celt::fft::tests::bench_fft_impl -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_fft_impl() {
        use std::hint::black_box;
        use std::time::Instant;
        let iters = 50_000;
        for &n in &[60usize, 120, 240, 480] {
            let fft = KissFft::new(n);
            let src: Vec<f32> = (0..2 * n)
                .map(|k| (((k * 37) % 101) as f32) * 0.01 - 0.5)
                .collect();
            let mut data = src.clone();
            for _ in 0..1000 {
                data.copy_from_slice(&src);
                fft.fft_impl(black_box(&mut data));
            }
            let start = Instant::now();
            for _ in 0..iters {
                data.copy_from_slice(&src);
                fft.fft_impl(black_box(&mut data));
            }
            let elapsed = start.elapsed().as_secs_f64();
            let start = Instant::now();
            for _ in 0..iters {
                data.copy_from_slice(&src);
            }
            let copy = start.elapsed().as_secs_f64();
            black_box(&data);
            println!(
                "fft n={n}: {:7.1} ns/op (copy {:5.1} ns/op)",
                (elapsed - copy) * 1e9 / iters as f64,
                copy * 1e9 / iters as f64
            );
        }
    }
}
