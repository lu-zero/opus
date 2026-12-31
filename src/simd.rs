//! SIMD kernels with scalar reference implementations.
//!
//! Every vector kernel is bit-identical to its scalar reference.  On aarch64
//! NEON is part of the baseline and is used directly.  On riscv64 the RVV 1.0
//! kernels are selected at runtime by the V bit of AT_HWCAP; otherwise the
//! scalar paths are used.

#[cfg(target_arch = "riscv64")]
use std::sync::OnceLock;

/// Whether aarch64 NEON is available (always true on aarch64).
pub const fn has_neon() -> bool {
    cfg!(target_arch = "aarch64")
}

/// Whether RVV 1.0 is available at runtime.
#[cfg(target_arch = "riscv64")]
pub fn rvv_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // Read /proc/self/auxv: pairs of 64-bit (type, value).
        // AT_HWCAP = 16.  On RISC-V the V extension is bit ('V' - 'A') = 21.
        let data = match std::fs::read("/proc/self/auxv") {
            Ok(d) => d,
            Err(_) => return false,
        };
        let mut i = 0usize;
        while i + 16 <= data.len() {
            let kind = u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
            let value = u64::from_le_bytes(data[i + 8..i + 16].try_into().unwrap());
            if kind == 16 {
                return (value & (1u64 << 21)) != 0;
            }
            i += 16;
        }
        false
    })
}

/// Whether RVV 1.0 is available at runtime (false off riscv64).
#[cfg(not(target_arch = "riscv64"))]
pub fn rvv_available() -> bool {
    false
}

/// Whether PowerPC VSX is available at runtime.
///
/// The nightly-only POWER9 path uses stdarch's runtime feature detection;
/// stable builds return false and use the scalar fallback.
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
pub fn power9_available() -> bool {
    std::arch::is_powerpc_feature_detected!("power9")
}

/// Whether PowerPC VSX is available at runtime (false off powerpc64 and in
/// stable builds).
#[cfg(not(all(target_arch = "powerpc64", feature = "power9")))]
pub fn power9_available() -> bool {
    false
}

/// Fast, deterministic `2^x` approximation with a degree-7 minimax-style
/// Taylor polynomial on the fractional part (max relative error about 1.4e-6).
#[inline]
pub fn fast_exp2(x: f32) -> f32 {
    if x <= -126.0 {
        return 0.0;
    }
    if x >= 127.0 {
        return f32::INFINITY;
    }
    let xi = x.floor();
    let f = x - xi;
    let mut p = 0.000015252734f32;
    p = p * f + 0.0001540353;
    p = p * f + 0.0013333558;
    p = p * f + 0.009618129;
    p = p * f + 0.05550411;
    p = p * f + 0.24022651;
    p = p * f + std::f32::consts::LN_2;
    p = p * f + 1.0;
    let scale = f32::from_bits(((xi as i32 + 127) << 23) as u32);
    p * scale
}

/// Scalar reference for SILK's LPC synthesis dot product.
///
/// Computes `seed + sum_k ((z[k] as i64 * a[k] as i64) >> 16)` with wrapping
/// 32-bit addition, matching the SILK synthesis loop exactly.
#[inline]
pub fn silk_lpc_dot_scalar(z: &[i32], a: &[i32], seed: i32) -> i32 {
    let len = z.len().min(a.len());
    let mut sum = seed;
    for k in 0..len {
        let term = ((z[k] as i64 * a[k] as i64) >> 16) as i32;
        sum = sum.wrapping_add(term);
    }
    sum
}

/// SILK LPC synthesis dot product, dispatching to RVV where available.
#[inline]
pub fn silk_lpc_dot(z: &[i32], a: &[i32], seed: i32) -> i32 {
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() && z.len() == a.len() {
            return silk_lpc_dot_rvv_ready(z, a, seed);
        }
    }
    // On POWER9 the VSX kernel is bit-exact but slower than this short
    // scalar loop for the supported LPC orders (10 and 16), so production
    // dispatch stays scalar there; the kernel remains available and tested.
    silk_lpc_dot_scalar(z, a, seed)
}

/// RVV LPC dot product for callers that have already checked `rvv_available()`.
#[cfg(target_arch = "riscv64")]
#[inline]
pub fn silk_lpc_dot_rvv_ready(z: &[i32], a: &[i32], seed: i32) -> i32 {
    let mut sum: i64 = 0;
    unsafe {
        av_opus_rvv_lpc_dot(z.as_ptr(), a.as_ptr(), z.len(), &mut sum);
    }
    seed.wrapping_add(sum as i32)
}

/// Scalar reference for SILK's fractional upsampler FIR stage.
///
/// `h` must contain at least 8 samples before `base` and cover all accessed
/// indices; `out` is cleared and filled with `n_out` samples.
#[allow(clippy::too_many_arguments)]
pub fn silk_upsample_fir_scalar(
    h: &[i16],
    base: usize,
    coefficients: &[[i16; 8]; 12],
    frac_table: &[u8; 97],
    fo: usize,
    fs: usize,
    n_out: usize,
    out: &mut Vec<i32>,
) {
    out.clear();
    out.reserve(n_out);
    let delta = 2 * fs;
    let single_step = delta < fo;
    let mut j = 0usize;
    let mut rem = 0usize;
    for _ in 0..n_out {
        let f = frac_table[rem] as usize;
        let coeff = &coefficients[f];
        let lo = base + j - 8;
        let v = fir8_dot_i16_scalar(&h[lo..lo + 8], coeff);
        out.push(lim16_local(rnd64_local(v, 15) as i32));
        rem += delta;
        if single_step {
            if rem >= fo {
                rem -= fo;
                j += 1;
            }
        } else {
            while rem >= fo {
                rem -= fo;
                j += 1;
            }
        }
    }
}

#[inline]
fn lim16_local(x: i32) -> i32 {
    x.clamp(-32768, 32767)
}

#[inline]
fn rnd64_local(x: i64, s: u32) -> i64 {
    if s == 0 {
        x
    } else {
        (x + (1i64 << (s - 1))) >> s
    }
}

/// SILK fractional upsampler FIR stage, dispatching to NEON/RVV where
/// available.  The result is bit-identical to [`silk_upsample_fir_scalar`].
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[allow(clippy::too_many_arguments)]
#[inline]
fn silk_upsample_fir_impl<const ASSUME_BOUNDED: bool>(
    h: &[i16],
    base: usize,
    coefficients: &[[i16; 8]; 12],
    frac_table: &[u8; 97],
    fo: usize,
    fs: usize,
    n_out: usize,
    out: &mut Vec<i32>,
) {
    if n_out > 0 {
        assert!(fo > 0, "silk_upsample_fir requires fo > 0");
        assert!(
            fo <= frac_table.len(),
            "silk_upsample_fir requires fo <= frac_table.len()"
        );
        assert!(base >= 8, "silk_upsample_fir requires base >= 8");
        let last_numerator = (n_out - 1)
            .checked_mul(2)
            .and_then(|v| v.checked_mul(fs))
            .expect("silk_upsample_fir index overflow");
        let j_max = last_numerator / fo;
        let end = base
            .checked_add(j_max)
            .expect("silk_upsample_fir index overflow");
        assert!(
            end <= h.len(),
            "silk_upsample_fir history slice out of bounds"
        );
        for &f in &frac_table[..fo] {
            assert!(
                (f as usize) < coefficients.len(),
                "silk_upsample_fir coefficient index out of range"
            );
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            silk_upsample_fir_neon(h, base, coefficients, frac_table, fo, fs, n_out, out);
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() {
            unsafe {
                silk_upsample_fir_rvv(h, base, coefficients, frac_table, fo, fs, n_out, out);
            }
        } else {
            silk_upsample_fir_scalar(h, base, coefficients, frac_table, fo, fs, n_out, out);
        }
    }
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    {
        // Without a -32768 coefficient, every product pair is bounded by
        // 2 * 32768 * 32767 < i32::MAX, so the shorter reduction is exact.
        let bounded = ASSUME_BOUNDED
            || coefficients
                .iter()
                .all(|row| row.iter().all(|&c| c != -32768));
        if power9_available() && bounded {
            unsafe {
                silk_upsample_fir_vsx_impl::<true>(
                    h,
                    base,
                    coefficients,
                    frac_table,
                    fo,
                    fs,
                    n_out,
                    out,
                );
            }
        } else {
            // The fully widened whole-frame variant is slower than scalar for
            // arbitrary coefficients, so retain the scalar fallback here.
            silk_upsample_fir_scalar(h, base, coefficients, frac_table, fo, fs, n_out, out);
        }
    }
    #[cfg(all(target_arch = "powerpc64", not(feature = "power9")))]
    {
        silk_upsample_fir_scalar(h, base, coefficients, frac_table, fo, fs, n_out, out);
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "powerpc64"
    )))]
    {
        silk_upsample_fir_scalar(h, base, coefficients, frac_table, fo, fs, n_out, out);
    }
}

/// SILK fractional upsampler FIR stage with runtime coefficient validation.
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn silk_upsample_fir(
    h: &[i16],
    base: usize,
    coefficients: &[[i16; 8]; 12],
    frac_table: &[u8; 97],
    fo: usize,
    fs: usize,
    n_out: usize,
    out: &mut Vec<i32>,
) {
    silk_upsample_fir_impl::<false>(h, base, coefficients, frac_table, fo, fs, n_out, out);
}

/// SILK fractional upsampler using the specification's bounded coefficient table.
///
/// # Safety
/// `coefficients` must not contain -32768, so every product pair fits in i32.
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) unsafe fn silk_upsample_fir_bounded(
    h: &[i16],
    base: usize,
    coefficients: &[[i16; 8]; 12],
    frac_table: &[u8; 97],
    fo: usize,
    fs: usize,
    n_out: usize,
    out: &mut Vec<i32>,
) {
    silk_upsample_fir_impl::<true>(h, base, coefficients, frac_table, fo, fs, n_out, out);
}

/// SILK fractional upsampler FIR stage, dispatching to NEON/RVV where
/// available. The result is bit-identical to [`silk_upsample_fir_scalar`].
#[cfg(not(all(target_arch = "powerpc64", feature = "power9")))]
#[allow(clippy::too_many_arguments)]
pub fn silk_upsample_fir(
    h: &[i16],
    base: usize,
    coefficients: &[[i16; 8]; 12],
    frac_table: &[u8; 97],
    fo: usize,
    fs: usize,
    n_out: usize,
    out: &mut Vec<i32>,
) {
    if n_out > 0 {
        assert!(fo > 0, "silk_upsample_fir requires fo > 0");
        assert!(
            fo <= frac_table.len(),
            "silk_upsample_fir requires fo <= frac_table.len()"
        );
        assert!(base >= 8, "silk_upsample_fir requires base >= 8");
        let last_numerator = (n_out - 1)
            .checked_mul(2)
            .and_then(|v| v.checked_mul(fs))
            .expect("silk_upsample_fir index overflow");
        let j_max = last_numerator / fo;
        let end = base
            .checked_add(j_max)
            .expect("silk_upsample_fir index overflow");
        assert!(
            end <= h.len(),
            "silk_upsample_fir history slice out of bounds"
        );
        for &f in &frac_table[..fo] {
            assert!(
                (f as usize) < coefficients.len(),
                "silk_upsample_fir coefficient index out of range"
            );
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            silk_upsample_fir_neon(h, base, coefficients, frac_table, fo, fs, n_out, out);
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() {
            unsafe {
                silk_upsample_fir_rvv(h, base, coefficients, frac_table, fo, fs, n_out, out);
            }
        } else {
            silk_upsample_fir_scalar(h, base, coefficients, frac_table, fo, fs, n_out, out);
        }
    }
    #[cfg(all(target_arch = "powerpc64", not(feature = "power9")))]
    {
        silk_upsample_fir_scalar(h, base, coefficients, frac_table, fo, fs, n_out, out);
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "powerpc64"
    )))]
    {
        silk_upsample_fir_scalar(h, base, coefficients, frac_table, fo, fs, n_out, out);
    }
}

#[cfg(target_arch = "riscv64")]
#[allow(clippy::too_many_arguments)]
unsafe fn silk_upsample_fir_rvv(
    h: &[i16],
    base: usize,
    coefficients: &[[i16; 8]; 12],
    frac_table: &[u8; 97],
    fo: usize,
    fs: usize,
    n_out: usize,
    out: &mut Vec<i32>,
) {
    out.clear();
    if n_out == 0 {
        return;
    }
    if base < 8 || fo == 0 || fs == 0 {
        return;
    }
    let last_numerator = 2 * (n_out - 1) * fs;
    let j_max = last_numerator / fo;
    if base + j_max > h.len() {
        return;
    }
    out.reserve(n_out);
    let h_start = h.as_ptr().add(base - 8);
    av_opus_rvv_silk_upsample_fir(
        h_start,
        coefficients.as_ptr() as *const i16,
        frac_table.as_ptr(),
        out.as_mut_ptr(),
        n_out,
        fo,
        2 * fs,
    );
    out.set_len(n_out);
}

/// aarch64 NEON implementation of SILK's fractional upsampler FIR stage.
/// # Safety
/// `h` must cover every filtered index, `base >= 8`, `fo > 0` and at most 97, and every used `frac_table` entry must be a valid coefficient index (`< 12`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn silk_upsample_fir_neon(
    h: &[i16],
    base: usize,
    coefficients: &[[i16; 8]; 12],
    frac_table: &[u8; 97],
    fo: usize,
    fs: usize,
    n_out: usize,
    out: &mut Vec<i32>,
) {
    out.clear();
    if n_out == 0 {
        return;
    }
    if base < 8 || fo == 0 || fs == 0 {
        return;
    }
    let last_numerator = 2 * (n_out - 1) * fs;
    let j_max = last_numerator / fo;
    if base + j_max > h.len() {
        return;
    }
    out.reserve(n_out);
    let h_ptr = h.as_ptr();
    let coeff_ptr = coefficients.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let delta = 2 * fs;
    let single_step = delta < fo;
    let mut j = 0usize;
    let mut rem = 0usize;
    for i in 0..n_out {
        let f = *frac_table.get_unchecked(rem) as usize;
        let coeff = coeff_ptr.add(f);
        let lo = base + j - 8;
        let v = fir8_dot_i16_neon(h_ptr.add(lo), coeff as *const i16);
        *out_ptr.add(i) = lim16_local(rnd64_local(v, 15) as i32);
        rem += delta;
        if single_step {
            if rem >= fo {
                rem -= fo;
                j += 1;
            }
        } else {
            while rem >= fo {
                rem -= fo;
                j += 1;
            }
        }
    }
    out.set_len(n_out);
}

/// Scalar reference for the CELT overlap-add/TDAC step.
///
/// The inverse MDCT output `r[0..120]` is stored at `hist[base+60 .. base+120]`.
/// `tails` holds the previous overlap tail.  The first `count` (at most 60)
/// symmetric pairs are windowed into `hist[base .. base+120]`.
#[inline]
pub fn overlap_add_scalar(
    hist: &mut [f32],
    base: usize,
    tails: &[f32],
    w: &[f32; 120],
    count: usize,
) {
    for i in 0..count {
        let tail = tails[i];
        let rv = hist[base + 119 - i];
        let wi = w[i];
        let wre = w[119 - i];
        hist[base + i] = tail * wre - rv * wi;
        hist[base + 119 - i] = tail * wi + rv * wre;
    }
}

/// CELT overlap-add/TDAC step, dispatching to NEON where available.
#[inline]
pub fn overlap_add(hist: &mut [f32], base: usize, tails: &[f32], w: &[f32; 120], count: usize) {
    assert!(count <= 60, "overlap_add requires count <= 60");
    assert!(tails.len() >= count, "overlap_add tails shorter than count");
    if count > 0 {
        let end = base.checked_add(120).expect("overlap_add base overflow");
        assert!(end <= hist.len(), "overlap_add history slice out of bounds");
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            overlap_add_neon(hist, base, tails, w, count);
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() {
            unsafe {
                overlap_add_rvv(hist, base, tails, w, count);
            }
        } else {
            overlap_add_scalar(hist, base, tails, w, count);
        }
    }
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    {
        if power9_available() {
            unsafe {
                overlap_add_vsx(hist, base, tails, w, count);
            }
        } else {
            overlap_add_scalar(hist, base, tails, w, count);
        }
    }
    #[cfg(all(target_arch = "powerpc64", not(feature = "power9")))]
    {
        overlap_add_scalar(hist, base, tails, w, count);
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "powerpc64"
    )))]
    {
        overlap_add_scalar(hist, base, tails, w, count);
    }
}

#[cfg(target_arch = "riscv64")]
extern "C" {
    fn av_opus_rvv_overlap_add(hist: *mut f32, tails: *const f32, window: *const f32, count: usize);
}

#[cfg(target_arch = "riscv64")]
unsafe fn overlap_add_rvv(
    hist: &mut [f32],
    base: usize,
    tails: &[f32],
    w: &[f32; 120],
    count: usize,
) {
    av_opus_rvv_overlap_add(
        hist.as_mut_ptr().add(base),
        tails.as_ptr(),
        w.as_ptr(),
        count,
    );
}

#[cfg(target_arch = "riscv64")]
extern "C" {
    fn av_opus_rvv_postfilter_comb(
        x: *mut f32,
        count: usize,
        period: usize,
        gain: f32,
        g0: f32,
        g1: f32,
        g2: f32,
    );
    fn av_opus_rvv_postfilter_crossfade(
        x: *mut f32,
        count: usize,
        from_period: usize,
        to_period: usize,
        window_sq: *const f32,
        from_gain: f32,
        fg0: f32,
        fg1: f32,
        fg2: f32,
        to_gain: f32,
        tg0: f32,
        tg1: f32,
        tg2: f32,
    );
}

#[cfg(target_arch = "riscv64")]
#[allow(clippy::too_many_arguments)]
unsafe fn postfilter_comb_add_rvv(
    x: &mut [f32],
    start: usize,
    end: usize,
    period: usize,
    gain: f32,
    g0: f32,
    g1: f32,
    g2: f32,
) {
    av_opus_rvv_postfilter_comb(
        x.as_mut_ptr().add(start),
        end - start,
        period,
        gain,
        g0,
        g1,
        g2,
    );
}

#[cfg(target_arch = "riscv64")]
#[allow(clippy::too_many_arguments)]
unsafe fn postfilter_crossfade_add_rvv(
    x: &mut [f32],
    start: usize,
    end: usize,
    local_base: usize,
    from_period: usize,
    from_gain: f32,
    fg0: f32,
    fg1: f32,
    fg2: f32,
    to_period: usize,
    to_gain: f32,
    tg0: f32,
    tg1: f32,
    tg2: f32,
    window_sq: &[f32; 120],
) {
    av_opus_rvv_postfilter_crossfade(
        x.as_mut_ptr().add(start),
        end - start,
        from_period,
        to_period,
        window_sq.as_ptr().add(start - local_base),
        from_gain,
        fg0,
        fg1,
        fg2,
        to_gain,
        tg0,
        tg1,
        tg2,
    );
}

/// Scalar reference for the constant-tap CELT post-filter loop.
///
/// `start` must be at least `period + 2`, and `end` must not exceed `x.len()`.
/// When `period >= 6`, each output only reads samples at least four positions
/// earlier, so four consecutive outputs are independent.
#[inline]
pub fn postfilter_comb_add_scalar(
    x: &mut [f32],
    start: usize,
    end: usize,
    period: usize,
    gain: f32,
    g0: f32,
    g1: f32,
    g2: f32,
) {
    for n in start..end {
        let base = n - period;
        let add = gain
            * (g0 * x[base] + g1 * (x[base + 1] + x[base - 1]) + g2 * (x[base + 2] + x[base - 2]));
        x[n] += add;
    }
}

/// Constant-tap CELT post-filter loop, dispatching to NEON where available.
#[inline]
pub fn postfilter_comb_add(
    x: &mut [f32],
    start: usize,
    end: usize,
    period: usize,
    gain: f32,
    g0: f32,
    g1: f32,
    g2: f32,
) {
    assert!(period >= 2, "postfilter_comb_add requires period >= 2");
    assert!(
        start
            >= period
                .checked_add(2)
                .expect("postfilter_comb_add period overflow"),
        "postfilter_comb_add requires start >= period + 2"
    );
    assert!(start <= end, "postfilter_comb_add requires start <= end");
    assert!(end <= x.len(), "postfilter_comb_add end out of bounds");
    #[cfg(target_arch = "aarch64")]
    {
        if period >= 6 {
            unsafe {
                postfilter_comb_add_neon(x, start, end, period, gain, g0, g1, g2);
            }
        } else {
            postfilter_comb_add_scalar(x, start, end, period, gain, g0, g1, g2);
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() && period >= 6 {
            unsafe {
                postfilter_comb_add_rvv(x, start, end, period, gain, g0, g1, g2);
            }
        } else {
            postfilter_comb_add_scalar(x, start, end, period, gain, g0, g1, g2);
        }
    }
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    {
        if power9_available() && period >= 6 {
            unsafe {
                postfilter_comb_add_vsx(x, start, end, period, gain, g0, g1, g2);
            }
        } else {
            postfilter_comb_add_scalar(x, start, end, period, gain, g0, g1, g2);
        }
    }
    #[cfg(all(target_arch = "powerpc64", not(feature = "power9")))]
    {
        postfilter_comb_add_scalar(x, start, end, period, gain, g0, g1, g2);
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "powerpc64"
    )))]
    {
        postfilter_comb_add_scalar(x, start, end, period, gain, g0, g1, g2);
    }
}

/// Scalar reference for converting interleaved i16 SILK samples to f32.
#[inline]
pub fn i16_to_f32_scale_scalar(out: &mut [f32], input: &[i16], scale: f32) {
    let n = out.len().min(input.len());
    for i in 0..n {
        out[i] = input[i] as f32 * scale;
    }
}

/// Convert i16 samples to scaled f32, using RVV where available.
#[inline]
pub fn i16_to_f32_scale(out: &mut [f32], input: &[i16], scale: f32) {
    let n = out.len().min(input.len());
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() && n > 0 {
            unsafe {
                av_opus_rvv_i16_to_f32_scale(out.as_mut_ptr(), input.as_ptr(), n, scale);
            }
            return;
        }
    }
    i16_to_f32_scale_scalar(&mut out[..n], &input[..n], scale);
}

/// Scalar reference for the CELT stereo band recombination loop.
#[inline]
pub fn stereo_recombine_scalar(
    left: &mut [f32],
    right: &mut [f32],
    mid: f32,
    inv_el: f32,
    inv_er: f32,
) {
    let n = left.len().min(right.len());
    for j in 0..n {
        let x = left[j];
        let y = right[j];
        left[j] = (mid * x - y) * inv_el;
        right[j] = (mid * x + y) * inv_er;
    }
}

/// CELT stereo band recombination, using RVV where available.
#[inline]
pub fn stereo_recombine(left: &mut [f32], right: &mut [f32], mid: f32, inv_el: f32, inv_er: f32) {
    let n = left.len().min(right.len());
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() && n > 0 {
            unsafe {
                av_opus_rvv_stereo_recombine(
                    left.as_mut_ptr(),
                    right.as_mut_ptr(),
                    n,
                    mid,
                    inv_el,
                    inv_er,
                );
            }
            return;
        }
    }
    stereo_recombine_scalar(&mut left[..n], &mut right[..n], mid, inv_el, inv_er);
}

/// Scalar reference for multiplying a slice of f32 by a scalar in place.
#[inline]
pub fn scale_f32_scalar(x: &mut [f32], scale: f32) {
    for v in x {
        *v *= scale;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scale_f32_neon(x: &mut [f32], scale: f32) {
    use std::arch::aarch64::*;
    let vscale = vdupq_n_f32(scale);
    let ptr = x.as_mut_ptr();
    let n = x.len();
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = vld1q_f32(ptr.add(i) as *const f32);
        let v1 = vld1q_f32(ptr.add(i + 4) as *const f32);
        let v2 = vld1q_f32(ptr.add(i + 8) as *const f32);
        let v3 = vld1q_f32(ptr.add(i + 12) as *const f32);
        vst1q_f32(ptr.add(i), vmulq_f32(v0, vscale));
        vst1q_f32(ptr.add(i + 4), vmulq_f32(v1, vscale));
        vst1q_f32(ptr.add(i + 8), vmulq_f32(v2, vscale));
        vst1q_f32(ptr.add(i + 12), vmulq_f32(v3, vscale));
        i += 16;
    }
    while i + 4 <= n {
        let v = vld1q_f32(ptr.add(i) as *const f32);
        vst1q_f32(ptr.add(i), vmulq_f32(v, vscale));
        i += 4;
    }
    while i < n {
        *ptr.add(i) *= scale;
        i += 1;
    }
}

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
unsafe fn scale_f32_power9(x: &mut [f32], scale: f32) {
    use std::arch::powerpc64::*;
    let vscale = vec_splats(scale);
    let ptr = x.as_mut_ptr();
    let n = x.len();
    let mut i = 0usize;
    while i + 4 <= n {
        let v = vec_xl(0, ptr.add(i) as *const f32);
        vec_xst(vec_mul(v, vscale), 0, ptr.add(i));
        i += 4;
    }
    while i < n {
        *ptr.add(i) *= scale;
        i += 1;
    }
}

/// Multiply a slice of f32 by a scalar in place, using SIMD where available.
#[inline]
pub fn scale_f32(x: &mut [f32], scale: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            scale_f32_neon(x, scale);
        }
        return;
    }
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() && !x.is_empty() {
            unsafe {
                av_opus_rvv_scale_f32(x.as_mut_ptr(), x.len(), scale);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    {
        if power9_available() {
            unsafe {
                scale_f32_power9(x, scale);
            }
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scale_f32_scalar(x, scale);
}

/// Scalar reference for scaling a PVQ integer vector to floating point.
pub fn pvq_scale_scalar(input: &[i32], scale: f32, out: &mut [f32]) {
    let n = input.len().min(out.len());
    for i in 0..n {
        out[i] = input[i] as f32 * scale;
    }
}

/// Scale a PVQ integer vector to floating point, using NEON/RVV when
/// available.
#[inline]
pub fn pvq_scale(input: &[i32], scale: f32, out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            pvq_scale_neon(input, scale, out);
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() {
            unsafe {
                pvq_scale_rvv(input, scale, out);
            }
        } else {
            pvq_scale_scalar(input, scale, out);
        }
    }
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    {
        if power9_available() {
            unsafe {
                pvq_scale_vsx(input, scale, out);
            }
        } else {
            pvq_scale_scalar(input, scale, out);
        }
    }
    #[cfg(all(target_arch = "powerpc64", not(feature = "power9")))]
    {
        pvq_scale_scalar(input, scale, out);
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "powerpc64"
    )))]
    {
        pvq_scale_scalar(input, scale, out);
    }
}

/// Scalar reference for one PVQ spreading-rotation pass.
///
/// `step(i)` updates `x[i]` and `x[i + stride]` using the old values.  The
/// forward pass visits `i` from 0 to `len - stride - 1`; the backward pass
/// visits `i` from `len - 2*stride - 1` down to 0.
#[inline]
pub fn pvq_rotate_pass_scalar(x: &mut [f32], stride: usize, a: f32, b: f32) {
    let r = x.len();
    if stride == 0 || stride >= r {
        return;
    }
    if stride == 1 {
        // Specialised serial pass carrying the updated value in a register.
        let mut u = x[0];
        for i in 1..r {
            let v = x[i];
            let new_u = a.mul_add(u, -(b * v));
            let new_v = a.mul_add(v, b * u);
            x[i - 1] = new_u;
            if i + 1 == r {
                x[i] = new_v;
            }
            u = new_v;
        }
        if r > 2 {
            let mut v = x[r - 2];
            for i in (0..=r - 3).rev() {
                let u = x[i];
                let new_u = a.mul_add(u, -(b * v));
                let new_v = a.mul_add(v, b * u);
                x[i + 1] = new_v;
                v = new_u;
            }
            x[0] = v;
        }
        return;
    }
    for i in 0..r - stride {
        let u = x[i];
        let v = x[i + stride];
        x[i + stride] = a.mul_add(v, b * u);
        x[i] = a.mul_add(u, -(b * v));
    }
    if r > 2 * stride {
        let start = r - 2 * stride - 1;
        for i in (0..=start).rev() {
            let u = x[i];
            let v = x[i + stride];
            x[i + stride] = a.mul_add(v, b * u);
            x[i] = a.mul_add(u, -(b * v));
        }
    }
}

/// One PVQ spreading-rotation pass, using NEON/RVV when available.
#[inline]
pub fn pvq_rotate_pass(x: &mut [f32], stride: usize, a: f32, b: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        if stride >= 4 {
            unsafe {
                pvq_rotate_pass_neon(x, stride, a, b);
            }
        } else {
            pvq_rotate_pass_scalar(x, stride, a, b);
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() && stride >= 4 {
            unsafe {
                pvq_rotate_pass_rvv(x, stride, a, b);
            }
        } else {
            pvq_rotate_pass_scalar(x, stride, a, b);
        }
    }
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    {
        if power9_available() && stride >= 4 {
            unsafe {
                pvq_rotate_pass_vsx(x, stride, a, b);
            }
        } else {
            pvq_rotate_pass_scalar(x, stride, a, b);
        }
    }
    #[cfg(all(target_arch = "powerpc64", not(feature = "power9")))]
    {
        pvq_rotate_pass_scalar(x, stride, a, b);
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "powerpc64"
    )))]
    {
        pvq_rotate_pass_scalar(x, stride, a, b);
    }
}

/// Scalar reference for the cross-fade part of the CELT post-filter.
///
/// `local_base` is the start of the original post-filter segment; the window
/// index for sample `n` is `n - local_base`. `start` must be at least
/// `max(from_period, to_period) + 2`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn postfilter_crossfade_add_scalar(
    x: &mut [f32],
    start: usize,
    end: usize,
    local_base: usize,
    from_period: usize,
    from_gain: f32,
    fg0: f32,
    fg1: f32,
    fg2: f32,
    to_period: usize,
    to_gain: f32,
    tg0: f32,
    tg1: f32,
    tg2: f32,
    window_sq: &[f32; 120],
) {
    for n in start..end {
        let local = n - local_base;
        let f = window_sq[local];
        let bf = n - from_period;
        let bt = n - to_period;
        let a = from_gain
            * (fg0 * x[bf] + fg1 * (x[bf + 1] + x[bf - 1]) + fg2 * (x[bf + 2] + x[bf - 2]));
        let b =
            to_gain * (tg0 * x[bt] + tg1 * (x[bt + 1] + x[bt - 1]) + tg2 * (x[bt + 2] + x[bt - 2]));
        x[n] += (1.0 - f) * a + f * b;
    }
}

/// Cross-fade post-filter loop, dispatching to NEON where available.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn postfilter_crossfade_add(
    x: &mut [f32],
    start: usize,
    end: usize,
    local_base: usize,
    from_period: usize,
    from_gain: f32,
    fg0: f32,
    fg1: f32,
    fg2: f32,
    to_period: usize,
    to_gain: f32,
    tg0: f32,
    tg1: f32,
    tg2: f32,
    window_sq: &[f32; 120],
) {
    assert!(
        from_period >= 2,
        "postfilter_crossfade_add requires from_period >= 2"
    );
    assert!(
        to_period >= 2,
        "postfilter_crossfade_add requires to_period >= 2"
    );
    let min_start = from_period
        .max(to_period)
        .checked_add(2)
        .expect("postfilter_crossfade_add period overflow");
    assert!(
        start >= min_start,
        "postfilter_crossfade_add requires start >= max(from_period, to_period) + 2"
    );
    assert!(
        start <= end,
        "postfilter_crossfade_add requires start <= end"
    );
    assert!(end <= x.len(), "postfilter_crossfade_add end out of bounds");
    assert!(
        local_base <= start,
        "postfilter_crossfade_add requires local_base <= start"
    );
    assert!(
        end - local_base <= window_sq.len(),
        "postfilter_crossfade_add window out of bounds"
    );
    #[cfg(target_arch = "aarch64")]
    {
        if from_period.min(to_period) >= 6 {
            unsafe {
                postfilter_crossfade_add_neon(
                    x,
                    start,
                    end,
                    local_base,
                    from_period,
                    from_gain,
                    fg0,
                    fg1,
                    fg2,
                    to_period,
                    to_gain,
                    tg0,
                    tg1,
                    tg2,
                    window_sq,
                );
            }
        } else {
            postfilter_crossfade_add_scalar(
                x,
                start,
                end,
                local_base,
                from_period,
                from_gain,
                fg0,
                fg1,
                fg2,
                to_period,
                to_gain,
                tg0,
                tg1,
                tg2,
                window_sq,
            );
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() && from_period.min(to_period) >= 6 {
            unsafe {
                postfilter_crossfade_add_rvv(
                    x,
                    start,
                    end,
                    local_base,
                    from_period,
                    from_gain,
                    fg0,
                    fg1,
                    fg2,
                    to_period,
                    to_gain,
                    tg0,
                    tg1,
                    tg2,
                    window_sq,
                );
            }
        } else {
            postfilter_crossfade_add_scalar(
                x,
                start,
                end,
                local_base,
                from_period,
                from_gain,
                fg0,
                fg1,
                fg2,
                to_period,
                to_gain,
                tg0,
                tg1,
                tg2,
                window_sq,
            );
        }
    }
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    {
        if power9_available() && from_period.min(to_period) >= 6 {
            unsafe {
                postfilter_crossfade_add_vsx(
                    x,
                    start,
                    end,
                    local_base,
                    from_period,
                    from_gain,
                    fg0,
                    fg1,
                    fg2,
                    to_period,
                    to_gain,
                    tg0,
                    tg1,
                    tg2,
                    window_sq,
                );
            }
        } else {
            postfilter_crossfade_add_scalar(
                x,
                start,
                end,
                local_base,
                from_period,
                from_gain,
                fg0,
                fg1,
                fg2,
                to_period,
                to_gain,
                tg0,
                tg1,
                tg2,
                window_sq,
            );
        }
    }
    #[cfg(all(target_arch = "powerpc64", not(feature = "power9")))]
    {
        postfilter_crossfade_add_scalar(
            x,
            start,
            end,
            local_base,
            from_period,
            from_gain,
            fg0,
            fg1,
            fg2,
            to_period,
            to_gain,
            tg0,
            tg1,
            tg2,
            window_sq,
        );
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "powerpc64"
    )))]
    {
        postfilter_crossfade_add_scalar(
            x,
            start,
            end,
            local_base,
            from_period,
            from_gain,
            fg0,
            fg1,
            fg2,
            to_period,
            to_gain,
            tg0,
            tg1,
            tg2,
            window_sq,
        );
    }
}

/// aarch64 NEON implementation of the CELT overlap-add/TDAC step.
/// # Safety
/// `count <= 60`, `tails.len() >= count`, and `hist.len() >= base + 120` when `count > 0`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn overlap_add_neon(
    hist: &mut [f32],
    base: usize,
    tails: &[f32],
    w: &[f32; 120],
    count: usize,
) {
    use std::arch::aarch64::*;
    let ptr = hist.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= count {
        let tail = vld1q_f32(tails.as_ptr().add(i));
        // r[59-i], r[58-i], ... are ascending in memory at base+116-i.
        let rblock = vld1q_f32(ptr.add(base + 116 - i) as *const f32);
        let rrev = vrev64q_f32(rblock);
        let rv = vextq_f32(rrev, rrev, 2);
        let w_i = vld1q_f32(w.as_ptr().add(i));
        let wblock = vld1q_f32(w.as_ptr().add(116 - i));
        let wrev = vrev64q_f32(wblock);
        let w_rev = vextq_f32(wrev, wrev, 2);
        let low = vsubq_f32(vmulq_f32(tail, w_rev), vmulq_f32(rv, w_i));
        let high = vaddq_f32(vmulq_f32(tail, w_i), vmulq_f32(rv, w_rev));
        let high_rev = {
            let a = vrev64q_f32(high);
            vextq_f32(a, a, 2)
        };
        vst1q_f32(ptr.add(base + i), low);
        vst1q_f32(ptr.add(base + 116 - i), high_rev);
        i += 4;
    }
    while i < count {
        let tail = tails[i];
        let rv = hist[base + 119 - i];
        let wi = w[i];
        let wre = w[119 - i];
        hist[base + i] = tail * wre - rv * wi;
        hist[base + 119 - i] = tail * wi + rv * wre;
        i += 1;
    }
}

/// aarch64 NEON implementation of the constant-tap post-filter loop.
/// # Safety
/// `period >= 2`, `start >= period + 2`, `start <= end`, and `end <= x.len()`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn postfilter_comb_add_neon(
    x: &mut [f32],
    start: usize,
    end: usize,
    period: usize,
    gain: f32,
    g0: f32,
    g1: f32,
    g2: f32,
) {
    use std::arch::aarch64::*;
    if period < 6 {
        postfilter_comb_add_scalar(x, start, end, period, gain, g0, g1, g2);
        return;
    }
    let vg0 = vdupq_n_f32(g0);
    let vg1 = vdupq_n_f32(g1);
    let vg2 = vdupq_n_f32(g2);
    let vgain = vdupq_n_f32(gain);
    let ptr = x.as_mut_ptr();
    let mut n = start;
    while n + 4 <= end {
        let base = n - period - 2;
        let v0 = vld1q_f32(ptr.add(base) as *const f32);
        let v1 = vld1q_f32(ptr.add(base + 4) as *const f32);
        let xm2 = v0;
        let xm1 = vextq_f32(v0, v1, 1);
        let x0 = vextq_f32(v0, v1, 2);
        let xp1 = vextq_f32(v0, v1, 3);
        let xp2 = v1;
        let t0 = vmulq_f32(vg0, x0);
        let t1 = vmulq_f32(vg1, vaddq_f32(xp1, xm1));
        let t2 = vmulq_f32(vg2, vaddq_f32(xp2, xm2));
        let add = vmulq_f32(vgain, vaddq_f32(vaddq_f32(t0, t1), t2));
        let cur = vld1q_f32(ptr.add(n) as *const f32);
        vst1q_f32(ptr.add(n), vaddq_f32(cur, add));
        n += 4;
    }
    while n < end {
        let base = n - period;
        let add = gain
            * (g0 * x[base] + g1 * (x[base + 1] + x[base - 1]) + g2 * (x[base + 2] + x[base - 2]));
        x[n] += add;
        n += 1;
    }
}

/// Scalar reference for an 8-tap signed 16-bit FIR dot product.
#[inline(always)]
pub fn fir8_dot_i16_scalar(h: &[i16], c: &[i16; 8]) -> i64 {
    let h = &h[..8];
    let p0 = h[0] as i32 * c[0] as i32;
    let p1 = h[1] as i32 * c[1] as i32;
    let p2 = h[2] as i32 * c[2] as i32;
    let p3 = h[3] as i32 * c[3] as i32;
    let p4 = h[4] as i32 * c[4] as i32;
    let p5 = h[5] as i32 * c[5] as i32;
    let p6 = h[6] as i32 * c[6] as i32;
    let p7 = h[7] as i32 * c[7] as i32;
    (p0 as i64 + p1 as i64)
        + (p2 as i64 + p3 as i64)
        + (p4 as i64 + p5 as i64)
        + (p6 as i64 + p7 as i64)
}

/// 8-tap signed 16-bit FIR dot product, using NEON/RVV/VSX when available.
#[inline]
pub fn fir8_dot_i16(h: &[i16], c: &[i16; 8]) -> i64 {
    assert!(
        h.len() >= 8,
        "fir8_dot_i16 requires at least 8 history samples"
    );
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { fir8_dot_i16_neon(h.as_ptr(), c.as_ptr()) }
    }
    #[cfg(target_arch = "riscv64")]
    {
        // The standalone RVV dispatch is slower than scalar on the K1, and
        // the decoder's hot path uses the whole-frame SILK upsampler instead.
        fir8_dot_i16_scalar(h, c)
    }
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    {
        if power9_available() {
            unsafe { fir8_dot_i16_vsx(h.as_ptr(), c.as_ptr()) }
        } else {
            fir8_dot_i16_scalar(h, c)
        }
    }
    #[cfg(all(target_arch = "powerpc64", not(feature = "power9")))]
    {
        fir8_dot_i16_scalar(h, c)
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "powerpc64"
    )))]
    {
        fir8_dot_i16_scalar(h, c)
    }
}

/// aarch64 NEON implementation of the cross-fade post-filter loop.
/// # Safety
/// Both periods are at least 2, `start >= max(from_period, to_period) + 2`, `start <= end <= x.len()`, `local_base <= start`, and `end - local_base <= 120`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn postfilter_crossfade_add_neon(
    x: &mut [f32],
    start: usize,
    end: usize,
    local_base: usize,
    from_period: usize,
    from_gain: f32,
    fg0: f32,
    fg1: f32,
    fg2: f32,
    to_period: usize,
    to_gain: f32,
    tg0: f32,
    tg1: f32,
    tg2: f32,
    window_sq: &[f32; 120],
) {
    use std::arch::aarch64::*;
    if from_period.min(to_period) < 6 {
        postfilter_crossfade_add_scalar(
            x,
            start,
            end,
            local_base,
            from_period,
            from_gain,
            fg0,
            fg1,
            fg2,
            to_period,
            to_gain,
            tg0,
            tg1,
            tg2,
            window_sq,
        );
        return;
    }
    let vfg0 = vdupq_n_f32(fg0);
    let vfg1 = vdupq_n_f32(fg1);
    let vfg2 = vdupq_n_f32(fg2);
    let vfgain = vdupq_n_f32(from_gain);
    let vtg0 = vdupq_n_f32(tg0);
    let vtg1 = vdupq_n_f32(tg1);
    let vtg2 = vdupq_n_f32(tg2);
    let vtgain = vdupq_n_f32(to_gain);
    let vone = vdupq_n_f32(1.0);
    let ptr = x.as_ptr();
    let mut n = start;
    let comb4 = |base: usize,
                 vg0: float32x4_t,
                 vg1: float32x4_t,
                 vg2: float32x4_t,
                 vgain: float32x4_t|
     -> float32x4_t {
        let v0 = vld1q_f32(ptr.add(base - 2));
        let v1 = vld1q_f32(ptr.add(base + 2));
        let xm2 = v0;
        let xm1 = vextq_f32(v0, v1, 1);
        let x0 = vextq_f32(v0, v1, 2);
        let xp1 = vextq_f32(v0, v1, 3);
        let xp2 = v1;
        let t0 = vmulq_f32(vg0, x0);
        let t1 = vmulq_f32(vg1, vaddq_f32(xp1, xm1));
        let t2 = vmulq_f32(vg2, vaddq_f32(xp2, xm2));
        vmulq_f32(vgain, vaddq_f32(vaddq_f32(t0, t1), t2))
    };
    while n + 4 <= end {
        let bf = n - from_period;
        let bt = n - to_period;
        let a = comb4(bf, vfg0, vfg1, vfg2, vfgain);
        let b = comb4(bt, vtg0, vtg1, vtg2, vtgain);
        let local = n - local_base;
        let f = vld1q_f32(window_sq.as_ptr().add(local) as *const f32);
        let add = vaddq_f32(vmulq_f32(vsubq_f32(vone, f), a), vmulq_f32(f, b));
        let cur = vld1q_f32(ptr.add(n) as *const f32);
        vst1q_f32(x.as_mut_ptr().add(n), vaddq_f32(cur, add));
        n += 4;
    }
    while n < end {
        let local = n - local_base;
        let f = window_sq[local];
        let bf = n - from_period;
        let bt = n - to_period;
        let a = from_gain
            * (fg0 * x[bf] + fg1 * (x[bf + 1] + x[bf - 1]) + fg2 * (x[bf + 2] + x[bf - 2]));
        let b =
            to_gain * (tg0 * x[bt] + tg1 * (x[bt + 1] + x[bt - 1]) + tg2 * (x[bt + 2] + x[bt - 2]));
        x[n] += (1.0 - f) * a + f * b;
        n += 1;
    }
}

/// aarch64 NEON implementation of [`pvq_scale`].
/// # Safety
/// `input` and `out` are valid slices; only `min(input.len(), out.len())` elements are read/written.
#[cfg(target_arch = "aarch64")]
pub unsafe fn pvq_scale_neon(input: &[i32], scale: f32, out: &mut [f32]) {
    pvq_scale_neon_inner(input, scale, out);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pvq_scale_neon_inner(input: &[i32], scale: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = input.len().min(out.len());
    let vscale = vdupq_n_f32(scale);
    let mut i = 0usize;
    let in_ptr = input.as_ptr();
    let out_ptr = out.as_mut_ptr();
    while i + 4 <= n {
        let v = vld1q_s32(in_ptr.add(i));
        let f = vcvtq_f32_s32(v);
        let result = vmulq_f32(f, vscale);
        vst1q_f32(out_ptr.add(i), result);
        i += 4;
    }
    while i < n {
        *out_ptr.add(i) = *in_ptr.add(i) as f32 * scale;
        i += 1;
    }
}

/// aarch64 NEON implementation of [`fir8_dot_i16`].
/// # Safety
/// `h` and `c` must point to at least 8 readable `i16` values.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn fir8_dot_i16_neon(h: *const i16, c: *const i16) -> i64 {
    use std::arch::aarch64::*;
    let hv = vld1q_s16(h);
    let cv = vld1q_s16(c);
    let p0 = vmull_s16(vget_low_s16(hv), vget_low_s16(cv));
    let p1 = vmull_s16(vget_high_s16(hv), vget_high_s16(cv));
    // Widen each product before adding: two i16 products can overflow i32.
    let p0_lo = vmovl_s32(vget_low_s32(p0));
    let p0_hi = vmovl_high_s32(p0);
    let p1_lo = vmovl_s32(vget_low_s32(p1));
    let p1_hi = vmovl_high_s32(p1);
    let sum0 = vaddq_s64(p0_lo, p0_hi);
    let sum1 = vaddq_s64(p1_lo, p1_hi);
    let sum = vaddq_s64(sum0, sum1);
    vgetq_lane_s64(sum, 0).wrapping_add(vgetq_lane_s64(sum, 1))
}

/// aarch64 NEON implementation of [`pvq_rotate_pass`].
/// Scalar reference for an 8-tap integer FIR dot product.
///
/// The result is the exact 64-bit sum of the eight 32-bit products.
#[inline]
pub fn fir8_dot_scalar(h: &[i32], c: &[i32; 8]) -> i64 {
    let mut sum = 0i64;
    for k in 0..8 {
        sum = sum.wrapping_add(h[k] as i64 * c[k] as i64);
    }
    sum
}

/// 8-tap integer FIR dot product, using NEON/RVV when available.
#[inline]
pub fn fir8_dot(h: &[i32], c: &[i32; 8]) -> i64 {
    assert!(h.len() >= 8, "fir8_dot requires at least 8 history samples");
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { fir8_dot_neon(h.as_ptr(), c.as_ptr()) }
    }
    #[cfg(target_arch = "riscv64")]
    {
        // The standalone RVV dispatch is slower than scalar on the K1.
        fir8_dot_scalar(h, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    {
        fir8_dot_scalar(h, c)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fir8_dot_neon(h: *const i32, c: *const i32) -> i64 {
    use std::arch::aarch64::*;
    let hv0 = vld1q_s32(h);
    let hv1 = vld1q_s32(h.add(4));
    let cv0 = vld1q_s32(c);
    let cv1 = vld1q_s32(c.add(4));
    let p0 = vmulq_s32(hv0, cv0);
    let p1 = vmulq_s32(hv1, cv1);
    let lo0 = vmovl_s32(vget_low_s32(p0));
    let hi0 = vmovl_high_s32(p0);
    let lo1 = vmovl_s32(vget_low_s32(p1));
    let hi1 = vmovl_high_s32(p1);
    let sum0 = vaddq_s64(lo0, hi0);
    let sum1 = vaddq_s64(lo1, hi1);
    let sum = vaddq_s64(sum0, sum1);
    vgetq_lane_s64(sum, 0).wrapping_add(vgetq_lane_s64(sum, 1))
}

/// aarch64 NEON implementation of [`pvq_rotate_pass`].
/// # Safety
/// `x` is a valid mutable slice; the implementation checks `stride` bounds internally.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn pvq_rotate_pass_neon(x: &mut [f32], stride: usize, a: f32, b: f32) {
    use std::arch::aarch64::*;
    if stride < 4 {
        pvq_rotate_pass_scalar(x, stride, a, b);
        return;
    }
    let r = x.len();
    if stride == 0 || stride >= r {
        return;
    }
    let va = vdupq_n_f32(a);
    let vb = vdupq_n_f32(b);
    let ptr = x.as_mut_ptr();
    // Forward pass, vectorising groups of 4 independent steps.
    let forward = r - stride;
    let mut i = 0usize;
    while i + 4 <= forward {
        let uv = vld1q_f32(ptr.add(i));
        let vv = vld1q_f32(ptr.add(i + stride));
        let new_v = vfmaq_f32(vmulq_f32(vb, uv), va, vv);
        let new_u = vfmaq_f32(vnegq_f32(vmulq_f32(vb, vv)), va, uv);
        vst1q_f32(ptr.add(i + stride), new_v);
        vst1q_f32(ptr.add(i), new_u);
        i += 4;
    }
    while i < forward {
        let u = *ptr.add(i);
        let v = *ptr.add(i + stride);
        *ptr.add(i + stride) = a.mul_add(v, b * u);
        *ptr.add(i) = a.mul_add(u, -(b * v));
        i += 1;
    }
    // Backward pass.
    if r > 2 * stride {
        let start = r - 2 * stride - 1;
        let mut hi = start as isize;
        while hi >= 3 {
            let base = (hi - 3) as usize;
            let uv = vld1q_f32(ptr.add(base));
            let vv = vld1q_f32(ptr.add(base + stride));
            let new_v = vfmaq_f32(vmulq_f32(vb, uv), va, vv);
            let new_u = vfmaq_f32(vnegq_f32(vmulq_f32(vb, vv)), va, uv);
            vst1q_f32(ptr.add(base + stride), new_v);
            vst1q_f32(ptr.add(base), new_u);
            hi -= 4;
        }
        while hi >= 0 {
            let idx = hi as usize;
            let u = *ptr.add(idx);
            let v = *ptr.add(idx + stride);
            *ptr.add(idx + stride) = a.mul_add(v, b * u);
            *ptr.add(idx) = a.mul_add(u, -(b * v));
            hi -= 1;
        }
    }
}

/// PowerPC VSX implementation of [`silk_lpc_dot`].
///
/// The exact 32x32->64 product shifted right by 16 is computed from 16-bit
/// limbs using 32-bit vector multiplies, avoiding the need for a 64-bit
/// vector element type in stdarch.
/// # Safety
/// `z` and `a` are valid slices and the implementation reads only the shorter length.
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
pub unsafe fn silk_lpc_dot_vsx(z: &[i32], a: &[i32], seed: i32) -> i32 {
    use std::arch::powerpc64::*;
    let n = z.len().min(a.len());
    let z_ptr = z.as_ptr();
    let a_ptr = a.as_ptr();
    let mask = vec_splats(0xFFFFi32);
    let shift16 = vec_splats(16u32);
    let mut acc = vec_splats(0i32);
    let mut i = 0usize;
    while i + 4 <= n {
        let zv = vec_xl(0, z_ptr.add(i));
        let av = vec_xl(0, a_ptr.add(i));
        let z_lo = vec_and(zv, mask);
        let a_lo = vec_and(av, mask);
        let z_hi = vec_sra(zv, shift16);
        let a_hi = vec_sra(av, shift16);
        let p_lo = vec_mul(z_lo, a_lo);
        let p_lo_hi = vec_sr(p_lo, shift16);
        let p_hl = vec_mul(z_hi, a_lo);
        let p_lh = vec_mul(z_lo, a_hi);
        let p_hh = vec_sl(vec_mul(z_hi, a_hi), shift16);
        let term = vec_add(vec_add(p_lo_hi, p_hl), vec_add(p_lh, p_hh));
        acc = vec_add(acc, term);
        i += 4;
    }
    let mut lanes = [0i32; 4];
    vec_xst(acc, 0, lanes.as_mut_ptr());
    let mut sum = seed;
    for lane in lanes {
        sum = sum.wrapping_add(lane);
    }
    while i < n {
        let term = ((*z_ptr.add(i) as i64 * *a_ptr.add(i) as i64) >> 16) as i32;
        sum = sum.wrapping_add(term);
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
const VSX_REVERSE4_MASK: [u8; 16] = [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3];

/// PowerPC VSX implementation of [`pvq_scale`].
/// # Safety
/// `input` and `out` are valid slices; only `min(input.len(), out.len())` elements are read/written.
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
pub unsafe fn pvq_scale_vsx(input: &[i32], scale: f32, out: &mut [f32]) {
    use std::arch::powerpc64::*;
    let n = input.len().min(out.len());
    let vscale = vec_splats(scale);
    let in_ptr = input.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        let v = vec_xl(0, in_ptr.add(i));
        let f = vec_ctf::<0, _>(v);
        let result = vec_mul(f, vscale);
        vec_xst(result, 0, out_ptr.add(i));
        i += 4;
    }
    while i < n {
        *out_ptr.add(i) = *in_ptr.add(i) as f32 * scale;
        i += 1;
    }
}

/// PowerPC VSX implementation of [`pvq_rotate_pass`].
///
/// The scalar reference uses `f32::mul_add`, so the vector multiply-add must
/// be fused to remain bit-identical. This mirrors the NEON/RVV kernels.
/// # Safety
/// `x` is a valid mutable slice; the implementation checks `stride` bounds internally.
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
pub unsafe fn pvq_rotate_pass_vsx(x: &mut [f32], stride: usize, a: f32, b: f32) {
    use std::arch::powerpc64::*;
    if stride < 4 {
        pvq_rotate_pass_scalar(x, stride, a, b);
        return;
    }
    let r = x.len();
    if stride == 0 || stride >= r {
        return;
    }
    let va = vec_splats(a);
    let vb = vec_splats(b);
    let ptr = x.as_mut_ptr();
    let cptr = ptr as *const f32;
    let forward = r - stride;
    let mut i = 0usize;
    while i + 4 <= forward {
        let uv = vec_xl(0, cptr.add(i));
        let vv = vec_xl(0, cptr.add(i + stride));
        let new_v = vec_madd(va, vv, vec_mul(vb, uv));
        let new_u = vec_madd(va, uv, vec_neg(vec_mul(vb, vv)));
        vec_xst(new_v, 0, ptr.add(i + stride));
        vec_xst(new_u, 0, ptr.add(i));
        i += 4;
    }
    while i < forward {
        let u = *ptr.add(i);
        let v = *ptr.add(i + stride);
        *ptr.add(i + stride) = a.mul_add(v, b * u);
        *ptr.add(i) = a.mul_add(u, -(b * v));
        i += 1;
    }
    if r > 2 * stride {
        let start = r - 2 * stride - 1;
        let mut hi = start as isize;
        while hi >= 3 {
            let base = (hi - 3) as usize;
            let uv = vec_xl(0, cptr.add(base));
            let vv = vec_xl(0, cptr.add(base + stride));
            let new_v = vec_madd(va, vv, vec_mul(vb, uv));
            let new_u = vec_madd(va, uv, vec_neg(vec_mul(vb, vv)));
            vec_xst(new_v, 0, ptr.add(base + stride));
            vec_xst(new_u, 0, ptr.add(base));
            hi -= 4;
        }
        while hi >= 0 {
            let idx = hi as usize;
            let u = *ptr.add(idx);
            let v = *ptr.add(idx + stride);
            *ptr.add(idx + stride) = a.mul_add(v, b * u);
            *ptr.add(idx) = a.mul_add(u, -(b * v));
            hi -= 1;
        }
    }
}

/// PowerPC VSX implementation of [`overlap_add`].
/// # Safety
/// `count <= 60`, `tails.len() >= count`, and `hist.len() >= base + 120` when `count > 0`.
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
pub unsafe fn overlap_add_vsx(
    hist: &mut [f32],
    base: usize,
    tails: &[f32],
    w: &[f32; 120],
    count: usize,
) {
    use std::arch::powerpc64::*;
    let ptr = hist.as_mut_ptr();
    let cptr = ptr as *const f32;
    let tails_ptr = tails.as_ptr();
    let w_ptr = w.as_ptr();
    let rev_mask = vec_xl(0, VSX_REVERSE4_MASK.as_ptr());
    let mut i = 0usize;
    while i + 4 <= count {
        let tail = vec_xl(0, tails_ptr.add(i));
        let rblock = vec_xl(0, cptr.add(base + 116 - i));
        let rv = vec_perm(rblock, rblock, rev_mask);
        let w_i = vec_xl(0, w_ptr.add(i));
        let wblock = vec_xl(0, w_ptr.add(116 - i));
        let wrev = vec_perm(wblock, wblock, rev_mask);
        let low = vec_sub(vec_mul(tail, wrev), vec_mul(rv, w_i));
        let high = vec_add(vec_mul(tail, w_i), vec_mul(rv, wrev));
        let high_rev = vec_perm(high, high, rev_mask);
        vec_xst(low, 0, ptr.add(base + i));
        vec_xst(high_rev, 0, ptr.add(base + 116 - i));
        i += 4;
    }
    while i < count {
        let tail = tails[i];
        let rv = hist[base + 119 - i];
        let wi = w[i];
        let wre = w[119 - i];
        hist[base + i] = tail * wre - rv * wi;
        hist[base + 119 - i] = tail * wi + rv * wre;
        i += 1;
    }
}

/// PowerPC VSX implementation of the constant-tap post-filter loop.
/// # Safety
/// `period >= 2`, `start >= period + 2`, `start <= end`, and `end <= x.len()`.
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn postfilter_comb_add_vsx(
    x: &mut [f32],
    start: usize,
    end: usize,
    period: usize,
    gain: f32,
    g0: f32,
    g1: f32,
    g2: f32,
) {
    use std::arch::powerpc64::*;
    if period < 6 {
        postfilter_comb_add_scalar(x, start, end, period, gain, g0, g1, g2);
        return;
    }
    let vg0 = vec_splats(g0);
    let vg1 = vec_splats(g1);
    let vg2 = vec_splats(g2);
    let vgain = vec_splats(gain);
    let ptr = x.as_mut_ptr();
    let cptr = ptr as *const f32;
    let mut n = start;
    while n + 4 <= end {
        let base = n - period - 2;
        let v0 = vec_xl(0, cptr.add(base));
        let v1 = vec_xl(0, cptr.add(base + 4));
        let xm2 = v0;
        let xm1 = vec_sld::<_, 12>(v1, v0);
        let x0 = vec_sld::<_, 8>(v1, v0);
        let xp1 = vec_sld::<_, 4>(v1, v0);
        let xp2 = v1;
        let t0 = vec_mul(vg0, x0);
        let t1 = vec_mul(vg1, vec_add(xp1, xm1));
        let t2 = vec_mul(vg2, vec_add(xp2, xm2));
        let add = vec_mul(vgain, vec_add(vec_add(t0, t1), t2));
        let cur = vec_xl(0, cptr.add(n));
        vec_xst(vec_add(cur, add), 0, ptr.add(n));
        n += 4;
    }
    while n < end {
        let base = n - period;
        let add = gain
            * (g0 * x[base] + g1 * (x[base + 1] + x[base - 1]) + g2 * (x[base + 2] + x[base - 2]));
        x[n] += add;
        n += 1;
    }
}

/// PowerPC VSX implementation of the cross-fade post-filter loop.
/// # Safety
/// Both periods are at least 2, `start >= max(from_period, to_period) + 2`, `start <= end <= x.len()`, `local_base <= start`, and `end - local_base <= 120`.
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn postfilter_crossfade_add_vsx(
    x: &mut [f32],
    start: usize,
    end: usize,
    local_base: usize,
    from_period: usize,
    from_gain: f32,
    fg0: f32,
    fg1: f32,
    fg2: f32,
    to_period: usize,
    to_gain: f32,
    tg0: f32,
    tg1: f32,
    tg2: f32,
    window_sq: &[f32; 120],
) {
    use std::arch::powerpc64::*;
    if from_period.min(to_period) < 6 {
        postfilter_crossfade_add_scalar(
            x,
            start,
            end,
            local_base,
            from_period,
            from_gain,
            fg0,
            fg1,
            fg2,
            to_period,
            to_gain,
            tg0,
            tg1,
            tg2,
            window_sq,
        );
        return;
    }
    let vfg0 = vec_splats(fg0);
    let vfg1 = vec_splats(fg1);
    let vfg2 = vec_splats(fg2);
    let vfgain = vec_splats(from_gain);
    let vtg0 = vec_splats(tg0);
    let vtg1 = vec_splats(tg1);
    let vtg2 = vec_splats(tg2);
    let vtgain = vec_splats(to_gain);
    let vone = vec_splats(1.0f32);
    let ptr = x.as_mut_ptr();
    let cptr = ptr as *const f32;
    let mut n = start;
    let comb4 = |base: usize,
                 vg0: vector_float,
                 vg1: vector_float,
                 vg2: vector_float,
                 vgain: vector_float|
     -> vector_float {
        let xm2 = vec_xl(0, cptr.add(base - 2));
        let xm1 = vec_xl(0, cptr.add(base - 1));
        let x0 = vec_xl(0, cptr.add(base));
        let xp1 = vec_xl(0, cptr.add(base + 1));
        let xp2 = vec_xl(0, cptr.add(base + 2));
        let t0 = vec_mul(vg0, x0);
        let t1 = vec_mul(vg1, vec_add(xp1, xm1));
        let t2 = vec_mul(vg2, vec_add(xp2, xm2));
        vec_mul(vgain, vec_add(vec_add(t0, t1), t2))
    };
    while n + 4 <= end {
        let bf = n - from_period;
        let bt = n - to_period;
        let a = comb4(bf, vfg0, vfg1, vfg2, vfgain);
        let b = comb4(bt, vtg0, vtg1, vtg2, vtgain);
        let f = vec_xl(0, window_sq.as_ptr().add(n - local_base));
        let add = vec_add(vec_mul(vec_sub(vone, f), a), vec_mul(f, b));
        let cur = vec_xl(0, cptr.add(n));
        vec_xst(vec_add(cur, add), 0, ptr.add(n));
        n += 4;
    }
    while n < end {
        let local = n - local_base;
        let f = window_sq[local];
        let bf = n - from_period;
        let bt = n - to_period;
        let a = from_gain
            * (fg0 * x[bf] + fg1 * (x[bf + 1] + x[bf - 1]) + fg2 * (x[bf + 2] + x[bf - 2]));
        let b =
            to_gain * (tg0 * x[bt] + tg1 * (x[bt + 1] + x[bt - 1]) + tg2 * (x[bt + 2] + x[bt - 2]));
        x[n] += (1.0 - f) * a + f * b;
        n += 1;
    }
}

/// PowerPC VSX implementation of [`fir8_dot_i16`].
/// # Safety
/// `h` and `c` must point to at least 8 readable `i16` values.
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
#[inline(always)]
pub unsafe fn fir8_dot_i16_vsx(h: *const i16, c: *const i16) -> i64 {
    use std::arch::powerpc64::*;
    let hv = vec_xl(0, h);
    let cv = vec_xl(0, c);
    let pe = vec_mule(hv, cv);
    let po = vec_mulo(hv, cv);
    // Widen each product before adding: two i16 products can overflow i32.
    let mut even = [0i32; 4];
    let mut odd = [0i32; 4];
    vec_xst(pe, 0, even.as_mut_ptr());
    vec_xst(po, 0, odd.as_mut_ptr());
    ((even[0] as i64 + odd[0] as i64) + (even[1] as i64 + odd[1] as i64))
        + ((even[2] as i64 + odd[2] as i64) + (even[3] as i64 + odd[3] as i64))
}

/// Fast FIR variant for coefficients other than -32768, whose pair sums fit i32.
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
#[inline(always)]
unsafe fn fir8_dot_i16_vsx_bounded(h: *const i16, c: *const i16) -> i64 {
    use std::arch::powerpc64::*;
    let hv = vec_xl(0, h);
    let cv = vec_xl(0, c);
    let pe = vec_mule(hv, cv);
    let po = vec_mulo(hv, cv);
    let sum = vec_add(pe, po);
    let mut lanes = [0i32; 4];
    vec_xst(sum, 0, lanes.as_mut_ptr());
    (lanes[0] as i64 + lanes[1] as i64) + (lanes[2] as i64 + lanes[3] as i64)
}

/// PowerPC VSX implementation of [`silk_upsample_fir`].
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
#[allow(clippy::too_many_arguments)]
unsafe fn silk_upsample_fir_vsx_impl<const BOUNDED: bool>(
    h: &[i16],
    base: usize,
    coefficients: &[[i16; 8]; 12],
    frac_table: &[u8; 97],
    fo: usize,
    fs: usize,
    n_out: usize,
    out: &mut Vec<i32>,
) {
    out.clear();
    if n_out == 0 {
        return;
    }
    if base < 8 || fo == 0 {
        return;
    }
    out.reserve(n_out);
    let h_ptr = h.as_ptr();
    let coeff_ptr = coefficients.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let delta = 2 * fs;
    let single_step = delta < fo;
    let mut j = 0usize;
    let mut rem = 0usize;
    for i in 0..n_out {
        let f = *frac_table.get_unchecked(rem) as usize;
        let coeff = coeff_ptr.add(f);
        let lo = base + j - 8;
        let v = if BOUNDED {
            fir8_dot_i16_vsx_bounded(h_ptr.add(lo), coeff as *const i16)
        } else {
            fir8_dot_i16_vsx(h_ptr.add(lo), coeff as *const i16)
        };
        *out_ptr.add(i) = lim16_local(rnd64_local(v, 15) as i32);
        rem += delta;
        if single_step {
            if rem >= fo {
                rem -= fo;
                j += 1;
            }
        } else {
            while rem >= fo {
                rem -= fo;
                j += 1;
            }
        }
    }
    out.set_len(n_out);
}

/// PowerPC VSX implementation of [`silk_upsample_fir`] for arbitrary coefficients.
/// # Safety
/// `h` must cover every filtered index, `base >= 8`, `fo > 0` and at most 97, and every used `frac_table` entry must be a valid coefficient index (`< 12`).
#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[target_feature(enable = "power9-vector")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn silk_upsample_fir_vsx(
    h: &[i16],
    base: usize,
    coefficients: &[[i16; 8]; 12],
    frac_table: &[u8; 97],
    fo: usize,
    fs: usize,
    n_out: usize,
    out: &mut Vec<i32>,
) {
    silk_upsample_fir_vsx_impl::<false>(h, base, coefficients, frac_table, fo, fs, n_out, out);
}

#[cfg(target_arch = "riscv64")]
core::arch::global_asm!(
    r#"
    .option push
    .option arch, +v
    .text
    .globl av_opus_rvv_scale
    .type av_opus_rvv_scale, @function
av_opus_rvv_scale:
.Lav_opus_rvv_scale_loop:
    beqz a2, .Lav_opus_rvv_scale_done
    vsetvli t0, a2, e32, m1, ta, ma
    vle32.v v0, (a0)
    vfcvt.f.x.v v0, v0
    vfmul.vf v0, v0, fa0
    vse32.v v0, (a1)
    slli t1, t0, 2
    add a0, a0, t1
    add a1, a1, t1
    sub a2, a2, t0
    j .Lav_opus_rvv_scale_loop
.Lav_opus_rvv_scale_done:
    ret
    .size av_opus_rvv_scale, .-av_opus_rvv_scale

    .globl av_opus_rvv_fir8_dot
    .type av_opus_rvv_fir8_dot, @function
av_opus_rvv_fir8_dot:
    li a3, 8
    vsetvli t2, x0, e64, m2, ta, ma
    vmv.v.i v4, 0
.Lav_opus_rvv_fir8_loop:
    beqz a3, .Lav_opus_rvv_fir8_done
    vsetvli t0, a3, e32, m1, ta, ma
    vle32.v v0, (a0)
    vle32.v v1, (a1)
    vwmul.vv v2, v0, v1
    vsetvli zero, t0, e64, m2, tu, ma
    vadd.vv v4, v4, v2
    slli t1, t0, 2
    add a0, a0, t1
    add a1, a1, t1
    sub a3, a3, t0
    j .Lav_opus_rvv_fir8_loop
.Lav_opus_rvv_fir8_done:
    vsetvli t0, x0, e64, m2, ta, ma
    vmv.v.i v6, 0
    vredsum.vs v8, v4, v6
    vsetivli zero, 1, e64, m1, ta, ma
    vse64.v v8, (a2)
    ret
    .size av_opus_rvv_fir8_dot, .-av_opus_rvv_fir8_dot

    .globl av_opus_rvv_fir8_dot_i16
    .type av_opus_rvv_fir8_dot_i16, @function
av_opus_rvv_fir8_dot_i16:
    mv t5, a0
    mv t6, a1
    li t4, 8
    li t1, 8
    vsetvli t2, x0, e32, m1, ta, ma
    bge t2, t1, .Lav_opus_rvv_fir8i16_cap_ok
    mv t1, t2
.Lav_opus_rvv_fir8i16_cap_ok:
    vsetvli t2, x0, e64, m2, ta, ma
    vmv.v.i v4, 0
.Lav_opus_rvv_fir8i16_loop:
    mv t3, t4
    ble t3, t1, .Lav_opus_rvv_fir8i16_use_t3
    mv t3, t1
.Lav_opus_rvv_fir8i16_use_t3:
    vsetvli t3, t3, e32, m1, tu, ma
    vle16.v v0, (t5)
    vle16.v v1, (t6)
    vsext.vf2 v2, v0
    vsext.vf2 v3, v1
    vwmacc.vv v4, v2, v3
    slli t2, t3, 1
    add t5, t5, t2
    add t6, t6, t2
    sub t4, t4, t3
    bnez t4, .Lav_opus_rvv_fir8i16_loop
    vsetvli t2, x0, e64, m2, ta, ma
    vmv.v.i v6, 0
    vredsum.vs v6, v4, v6
    vsetivli zero, 1, e64, m1, ta, ma
    vse64.v v6, (a2)
    ret
    .size av_opus_rvv_fir8_dot_i16, .-av_opus_rvv_fir8_dot_i16

    .globl av_opus_rvv_silk_upsample_fir
    .type av_opus_rvv_silk_upsample_fir, @function
av_opus_rvv_silk_upsample_fir:
    addi sp, sp, -16
    sd s0, 0(sp)
    sd s1, 8(sp)
    li t1, 8
    vsetvli t2, x0, e32, m1, ta, ma
    blt t2, t1, .Lav_opus_rvv_silk_slow_setup
    vsetvli t2, x0, e64, m2, ta, ma
    vmv.v.i v30, 0
    beqz a4, .Lav_opus_rvv_silk_done
    li s0, 0
    li s1, 0
    li t0, 16384
    li t1, 32767
    li t4, -32768
.Lav_opus_rvv_silk_fast_quad_check:
    li t5, 4
    blt a4, t5, .Lav_opus_rvv_silk_fast_single_check
.Lav_opus_rvv_silk_fast_quad:
    vsetivli t3, 8, e32, m1, ta, ma
    add t5, a2, s0
    lbu t5, 0(t5)
    slli t6, t5, 4
    add t6, a1, t6
    slli t5, s1, 1
    add t5, a0, t5
    vle16.v v0, (t5)
    vle16.v v1, (t6)
    vsext.vf2 v2, v0
    vsext.vf2 v3, v1
    vwmul.vv v4, v2, v3
    add s0, s0, a6
.Lav_opus_rvv_silk_fast_quad_rem1:
    blt s0, a5, .Lav_opus_rvv_silk_fast_quad_second
    sub s0, s0, a5
    addi s1, s1, 1
    j .Lav_opus_rvv_silk_fast_quad_rem1
.Lav_opus_rvv_silk_fast_quad_second:
    add t5, a2, s0
    lbu t5, 0(t5)
    slli t6, t5, 4
    add t6, a1, t6
    slli t5, s1, 1
    add t5, a0, t5
    vle16.v v0, (t5)
    vle16.v v1, (t6)
    vsext.vf2 v2, v0
    vsext.vf2 v3, v1
    vwmul.vv v8, v2, v3
    add s0, s0, a6
.Lav_opus_rvv_silk_fast_quad_rem2:
    blt s0, a5, .Lav_opus_rvv_silk_fast_quad_third
    sub s0, s0, a5
    addi s1, s1, 1
    j .Lav_opus_rvv_silk_fast_quad_rem2
.Lav_opus_rvv_silk_fast_quad_third:
    add t5, a2, s0
    lbu t5, 0(t5)
    slli t6, t5, 4
    add t6, a1, t6
    slli t5, s1, 1
    add t5, a0, t5
    vle16.v v0, (t5)
    vle16.v v1, (t6)
    vsext.vf2 v2, v0
    vsext.vf2 v3, v1
    vwmul.vv v12, v2, v3
    add s0, s0, a6
.Lav_opus_rvv_silk_fast_quad_rem3:
    blt s0, a5, .Lav_opus_rvv_silk_fast_quad_fourth
    sub s0, s0, a5
    addi s1, s1, 1
    j .Lav_opus_rvv_silk_fast_quad_rem3
.Lav_opus_rvv_silk_fast_quad_fourth:
    add t5, a2, s0
    lbu t5, 0(t5)
    slli t6, t5, 4
    add t6, a1, t6
    slli t5, s1, 1
    add t5, a0, t5
    vle16.v v0, (t5)
    vle16.v v1, (t6)
    vsext.vf2 v2, v0
    vsext.vf2 v3, v1
    vwmul.vv v16, v2, v3
    add s0, s0, a6
.Lav_opus_rvv_silk_fast_quad_rem4:
    blt s0, a5, .Lav_opus_rvv_silk_fast_quad_reduce
    sub s0, s0, a5
    addi s1, s1, 1
    j .Lav_opus_rvv_silk_fast_quad_rem4
.Lav_opus_rvv_silk_fast_quad_reduce:
    vsetivli zero, 8, e64, m2, ta, ma
    vredsum.vs v6, v4, v30
    vredsum.vs v10, v8, v30
    vredsum.vs v14, v12, v30
    vredsum.vs v18, v16, v30
    vmv.x.s t2, v6
    vmv.x.s t3, v10
    vmv.x.s t5, v14
    vmv.x.s t6, v18
    add t2, t2, t0
    add t3, t3, t0
    add t5, t5, t0
    add t6, t6, t0
    srai t2, t2, 15
    srai t3, t3, 15
    srai t5, t5, 15
    srai t6, t6, 15
    bgt t2, t1, .Lav_opus_rvv_silk_fast_quad_hi1
    blt t2, t4, .Lav_opus_rvv_silk_fast_quad_lo1
.Lav_opus_rvv_silk_fast_quad_store1:
    bgt t3, t1, .Lav_opus_rvv_silk_fast_quad_hi2
    blt t3, t4, .Lav_opus_rvv_silk_fast_quad_lo2
.Lav_opus_rvv_silk_fast_quad_store2:
    bgt t5, t1, .Lav_opus_rvv_silk_fast_quad_hi3
    blt t5, t4, .Lav_opus_rvv_silk_fast_quad_lo3
.Lav_opus_rvv_silk_fast_quad_store3:
    bgt t6, t1, .Lav_opus_rvv_silk_fast_quad_hi4
    blt t6, t4, .Lav_opus_rvv_silk_fast_quad_lo4
.Lav_opus_rvv_silk_fast_quad_store4:
    sw t2, 0(a3)
    sw t3, 4(a3)
    sw t5, 8(a3)
    sw t6, 12(a3)
    addi a3, a3, 16
    addi a4, a4, -4
    bnez a4, .Lav_opus_rvv_silk_fast_quad_check
    j .Lav_opus_rvv_silk_done
.Lav_opus_rvv_silk_fast_quad_hi1:
    mv t2, t1
    j .Lav_opus_rvv_silk_fast_quad_store1
.Lav_opus_rvv_silk_fast_quad_lo1:
    mv t2, t4
    j .Lav_opus_rvv_silk_fast_quad_store1
.Lav_opus_rvv_silk_fast_quad_hi2:
    mv t3, t1
    j .Lav_opus_rvv_silk_fast_quad_store2
.Lav_opus_rvv_silk_fast_quad_lo2:
    mv t3, t4
    j .Lav_opus_rvv_silk_fast_quad_store2
.Lav_opus_rvv_silk_fast_quad_hi3:
    mv t5, t1
    j .Lav_opus_rvv_silk_fast_quad_store3
.Lav_opus_rvv_silk_fast_quad_lo3:
    mv t5, t4
    j .Lav_opus_rvv_silk_fast_quad_store3
.Lav_opus_rvv_silk_fast_quad_hi4:
    mv t6, t1
    j .Lav_opus_rvv_silk_fast_quad_store4
.Lav_opus_rvv_silk_fast_quad_lo4:
    mv t6, t4
    j .Lav_opus_rvv_silk_fast_quad_store4

.Lav_opus_rvv_silk_fast_single_check:
    beqz a4, .Lav_opus_rvv_silk_done
.Lav_opus_rvv_silk_fast_output:
    add t5, a2, s0
    lbu t5, 0(t5)
    slli t6, t5, 4
    add t6, a1, t6
    slli t5, s1, 1
    add t5, a0, t5
    vsetivli t3, 8, e32, m1, ta, ma
    vle16.v v0, (t5)
    vle16.v v1, (t6)
    vsext.vf2 v2, v0
    vsext.vf2 v3, v1
    vwmul.vv v4, v2, v3
    vsetivli zero, 8, e64, m2, ta, ma
    vredsum.vs v6, v4, v30
    vmv.x.s t2, v6
    add t2, t2, t0
    srai t2, t2, 15
    bgt t2, t1, .Lav_opus_rvv_silk_fast_hi
    blt t2, t4, .Lav_opus_rvv_silk_fast_lo
.Lav_opus_rvv_silk_fast_store:
    sw t2, 0(a3)
    addi a3, a3, 4
    add s0, s0, a6
.Lav_opus_rvv_silk_fast_rem:
    blt s0, a5, .Lav_opus_rvv_silk_fast_next
    sub s0, s0, a5
    addi s1, s1, 1
    j .Lav_opus_rvv_silk_fast_rem
.Lav_opus_rvv_silk_fast_next:
    addi a4, a4, -1
    bnez a4, .Lav_opus_rvv_silk_fast_output
    j .Lav_opus_rvv_silk_done
.Lav_opus_rvv_silk_fast_hi:
    mv t2, t1
    j .Lav_opus_rvv_silk_fast_store
.Lav_opus_rvv_silk_fast_lo:
    mv t2, t4
    j .Lav_opus_rvv_silk_fast_store
.Lav_opus_rvv_silk_slow_setup:
    mv t1, t2
    beqz a4, .Lav_opus_rvv_silk_done
    li s0, 0
    li s1, 0
.Lav_opus_rvv_silk_output:
    add t5, a2, s0
    lbu t5, 0(t5)
    slli t6, t5, 4
    add t6, a1, t6
    slli t5, s1, 1
    add t5, a0, t5
    vsetvli t2, x0, e64, m2, ta, ma
    vmv.v.i v4, 0
    li t4, 8
.Lav_opus_rvv_silk_dot:
    mv t3, t4
    ble t3, t1, .Lav_opus_rvv_silk_use_t3
    mv t3, t1
.Lav_opus_rvv_silk_use_t3:
    vsetvli t3, t3, e32, m1, tu, ma
    vle16.v v0, (t5)
    vle16.v v1, (t6)
    vsext.vf2 v2, v0
    vsext.vf2 v3, v1
    vwmacc.vv v4, v2, v3
    slli t2, t3, 1
    add t5, t5, t2
    add t6, t6, t2
    sub t4, t4, t3
    bnez t4, .Lav_opus_rvv_silk_dot
    vsetvli t2, x0, e64, m2, ta, ma
    vmv.v.i v6, 0
    vredsum.vs v6, v4, v6
    vmv.x.s t2, v6
    li t3, 16384
    add t2, t2, t3
    srai t2, t2, 15
    li t3, 32767
    bgt t2, t3, .Lav_opus_rvv_silk_hi
    li t3, -32768
    blt t2, t3, .Lav_opus_rvv_silk_lo
.Lav_opus_rvv_silk_store:
    sw t2, 0(a3)
    addi a3, a3, 4
    add s0, s0, a6
.Lav_opus_rvv_silk_rem:
    blt s0, a5, .Lav_opus_rvv_silk_next
    sub s0, s0, a5
    addi s1, s1, 1
    j .Lav_opus_rvv_silk_rem
.Lav_opus_rvv_silk_next:
    addi a4, a4, -1
    bnez a4, .Lav_opus_rvv_silk_output
    j .Lav_opus_rvv_silk_done
.Lav_opus_rvv_silk_hi:
    li t2, 32767
    j .Lav_opus_rvv_silk_store
.Lav_opus_rvv_silk_lo:
    li t2, -32768
    j .Lav_opus_rvv_silk_store
.Lav_opus_rvv_silk_done:
    ld s0, 0(sp)
    ld s1, 8(sp)
    addi sp, sp, 16
    ret
    .size av_opus_rvv_silk_upsample_fir, .-av_opus_rvv_silk_upsample_fir

    .globl av_opus_rvv_rotate_chunk
    .type av_opus_rvv_rotate_chunk, @function
av_opus_rvv_rotate_chunk:
.Lav_opus_rvv_rot_loop:
    beqz a2, .Lav_opus_rvv_rot_done
    vsetvli t0, a2, e32, m1, ta, ma
    vle32.v v0, (a0)
    vle32.v v1, (a1)
    vfmul.vf v2, v0, fa1
    vfmacc.vf v2, fa0, v1
    vfmul.vf v3, v1, fa1
    vfneg.v v3, v3
    vfmacc.vf v3, fa0, v0
    vse32.v v2, (a1)
    vse32.v v3, (a0)
    slli t1, t0, 2
    add a0, a0, t1
    add a1, a1, t1
    sub a2, a2, t0
    j .Lav_opus_rvv_rot_loop
.Lav_opus_rvv_rot_done:
    ret
    .size av_opus_rvv_rotate_chunk, .-av_opus_rvv_rotate_chunk
    .globl av_opus_rvv_fft_radix2
    .type av_opus_rvv_fft_radix2, @function
av_opus_rvv_fft_radix2:
    mv a6, a5
    slli a5, a5, 3
.Lav_opus_rvv_fft2_loop:
    beqz a6, .Lav_opus_rvv_fft2_done
    vsetvli t0, a6, e32, m1, ta, ma
    vlseg2e32.v v0, (a0)
    add t1, a0, a5
    vlseg2e32.v v2, (t1)
    vlseg2e32.v v4, (a1)
    vfmul.vv v6, v3, v5
    vfneg.v v6, v6
    vfmacc.vv v6, v2, v4
    vfmul.vv v7, v3, v4
    vfmacc.vv v7, v2, v5
    vfadd.vv v8, v0, v6
    vfadd.vv v9, v1, v7
    vfsub.vv v10, v0, v6
    vfsub.vv v11, v1, v7
    vsseg2e32.v v8, (a0)
    vsseg2e32.v v10, (t1)
    slli t1, t0, 3
    add a0, a0, t1
    add a1, a1, t1
    sub a6, a6, t0
    j .Lav_opus_rvv_fft2_loop
.Lav_opus_rvv_fft2_done:
    ret
    .size av_opus_rvv_fft_radix2, .-av_opus_rvv_fft_radix2

    .globl av_opus_rvv_fft_radix3
    .type av_opus_rvv_fft_radix3, @function
av_opus_rvv_fft_radix3:
    li t6, 0xbf000000
    fmv.w.x ft0, t6
    li t6, 0xbf5db3d7
    fmv.w.x ft1, t6
    mv a6, a5
    slli a5, a5, 3
.Lav_opus_rvv_fft3_loop:
    beqz a6, .Lav_opus_rvv_fft3_done
    vsetvli t0, a6, e32, m1, ta, ma
    vlseg2e32.v v0, (a0)
    add t1, a0, a5
    vlseg2e32.v v2, (t1)
    add t2, t1, a5
    vlseg2e32.v v4, (t2)
    vlseg2e32.v v6, (a1)
    vlseg2e32.v v8, (a2)
    vfmul.vv v10, v3, v7
    vfneg.v v10, v10
    vfmacc.vv v10, v2, v6
    vfmul.vv v11, v3, v6
    vfmacc.vv v11, v2, v7
    vfmul.vv v12, v5, v9
    vfneg.v v12, v12
    vfmacc.vv v12, v4, v8
    vfmul.vv v13, v5, v8
    vfmacc.vv v13, v4, v9
    vfadd.vv v14, v0, v10
    vfadd.vv v15, v1, v11
    vfadd.vv v14, v14, v12
    vfadd.vv v15, v15, v13
    vfadd.vv v16, v10, v12
    vfadd.vv v17, v11, v13
    vfsub.vv v18, v10, v12
    vfsub.vv v19, v11, v13
    vfmul.vf v20, v16, ft0
    vfmul.vf v21, v17, ft0
    vfadd.vv v20, v20, v0
    vfadd.vv v21, v21, v1
    vfmul.vf v22, v19, ft1
    vfneg.v v22, v22
    vfmul.vf v23, v18, ft1
    vfadd.vv v24, v20, v22
    vfadd.vv v25, v21, v23
    vfsub.vv v26, v20, v22
    vfsub.vv v27, v21, v23
    vsseg2e32.v v14, (a0)
    vsseg2e32.v v24, (t1)
    vsseg2e32.v v26, (t2)
    slli t1, t0, 3
    add a0, a0, t1
    add a1, a1, t1
    add a2, a2, t1
    sub a6, a6, t0
    j .Lav_opus_rvv_fft3_loop
.Lav_opus_rvv_fft3_done:
    ret
    .size av_opus_rvv_fft_radix3, .-av_opus_rvv_fft_radix3

    .globl av_opus_rvv_fft_radix4
    .type av_opus_rvv_fft_radix4, @function
av_opus_rvv_fft_radix4:
    mv a6, a5
    slli a5, a5, 3
.Lav_opus_rvv_fft4_loop:
    beqz a6, .Lav_opus_rvv_fft4_done
    vsetvli t0, a6, e32, m1, ta, ma
    vlseg2e32.v v0, (a0)
    add t1, a0, a5
    vlseg2e32.v v2, (t1)
    add t2, t1, a5
    vlseg2e32.v v4, (t2)
    add t3, t2, a5
    vlseg2e32.v v6, (t3)
    vlseg2e32.v v8, (a1)
    vlseg2e32.v v10, (a2)
    vlseg2e32.v v12, (a3)
    vfmul.vv v14, v3, v9
    vfneg.v v14, v14
    vfmacc.vv v14, v2, v8
    vfmul.vv v15, v3, v8
    vfmacc.vv v15, v2, v9
    vfmul.vv v16, v5, v11
    vfneg.v v16, v16
    vfmacc.vv v16, v4, v10
    vfmul.vv v17, v5, v10
    vfmacc.vv v17, v4, v11
    vfmul.vv v18, v7, v13
    vfneg.v v18, v18
    vfmacc.vv v18, v6, v12
    vfmul.vv v19, v7, v12
    vfmacc.vv v19, v6, v13
    vfadd.vv v20, v0, v16
    vfadd.vv v21, v1, v17
    vfsub.vv v22, v0, v16
    vfsub.vv v23, v1, v17
    vfadd.vv v24, v14, v18
    vfadd.vv v25, v15, v19
    vfsub.vv v26, v14, v18
    vfsub.vv v27, v15, v19
    vfadd.vv v28, v20, v24
    vfadd.vv v29, v21, v25
    vfsub.vv v30, v22, v27
    vfadd.vv v31, v23, v26
    vfsub.vv v8, v20, v24
    vfsub.vv v9, v21, v25
    vfadd.vv v10, v22, v27
    vfsub.vv v11, v23, v26
    vsseg2e32.v v28, (a0)
    vsseg2e32.v v10, (t1)
    vsseg2e32.v v8, (t2)
    vsseg2e32.v v30, (t3)
    slli t1, t0, 3
    add a0, a0, t1
    add a1, a1, t1
    add a2, a2, t1
    add a3, a3, t1
    sub a6, a6, t0
    j .Lav_opus_rvv_fft4_loop
.Lav_opus_rvv_fft4_done:
    ret
    .size av_opus_rvv_fft_radix4, .-av_opus_rvv_fft_radix4

    .globl av_opus_rvv_fft_radix5
    .type av_opus_rvv_fft_radix5, @function
av_opus_rvv_fft_radix5:
    li t6, 0x3e9e377a
    fmv.w.x ft0, t6
    li t6, 0xbf737870
    fmv.w.x ft1, t6
    li t6, 0xbf4f1bbd
    fmv.w.x ft2, t6
    li t6, 0xbf167918
    fmv.w.x ft3, t6
    mv a6, a5
    slli a5, a5, 3
.Lav_opus_rvv_fft5_loop:
    beqz a6, .Lav_opus_rvv_fft5_done
    vsetvli t0, a6, e32, m1, ta, ma
    vlseg2e32.v v0, (a0)
    add t1, a0, a5
    vlseg2e32.v v2, (t1)
    add t2, t1, a5
    vlseg2e32.v v4, (t2)
    add t3, t2, a5
    vlseg2e32.v v6, (t3)
    add t4, t3, a5
    vlseg2e32.v v8, (t4)
    vlseg2e32.v v10, (a1)
    vlseg2e32.v v12, (a2)
    vlseg2e32.v v14, (a3)
    vlseg2e32.v v16, (a4)
    vfmul.vv v18, v3, v11
    vfneg.v v18, v18
    vfmacc.vv v18, v2, v10
    vfmul.vv v19, v3, v10
    vfmacc.vv v19, v2, v11
    vfmul.vv v20, v5, v13
    vfneg.v v20, v20
    vfmacc.vv v20, v4, v12
    vfmul.vv v21, v5, v12
    vfmacc.vv v21, v4, v13
    vfmul.vv v22, v7, v15
    vfneg.v v22, v22
    vfmacc.vv v22, v6, v14
    vfmul.vv v23, v7, v14
    vfmacc.vv v23, v6, v15
    vfmul.vv v24, v9, v17
    vfneg.v v24, v24
    vfmacc.vv v24, v8, v16
    vfmul.vv v25, v9, v16
    vfmacc.vv v25, v8, v17
    vfadd.vv v2, v18, v24
    vfadd.vv v3, v19, v25
    vfsub.vv v4, v18, v24
    vfsub.vv v5, v19, v25
    vfadd.vv v6, v20, v22
    vfadd.vv v7, v21, v23
    vfsub.vv v8, v20, v22
    vfsub.vv v9, v21, v23
    vfadd.vv v10, v0, v2
    vfadd.vv v11, v1, v3
    vfadd.vv v10, v10, v6
    vfadd.vv v11, v11, v7
    vfmul.vf v12, v2, ft0
    vfmul.vf v13, v3, ft0
    vfmul.vf v14, v6, ft2
    vfmul.vf v15, v7, ft2
    vfmul.vf v16, v4, ft1
    vfmul.vf v17, v5, ft1
    vfmul.vf v26, v8, ft3
    vfmul.vf v27, v9, ft3
    vfneg.v v18, v17
    vmv.v.v v19, v16
    vfneg.v v20, v27
    vmv.v.v v21, v26
    vfadd.vv v22, v0, v12
    vfadd.vv v23, v1, v13
    vfadd.vv v22, v22, v14
    vfadd.vv v23, v23, v15
    vfadd.vv v24, v22, v18
    vfadd.vv v25, v23, v19
    vfadd.vv v24, v24, v20
    vfadd.vv v25, v25, v21
    vfsub.vv v28, v22, v18
    vfsub.vv v29, v23, v19
    vfsub.vv v28, v28, v20
    vfsub.vv v29, v29, v21
    vfmul.vf v12, v2, ft2
    vfmul.vf v13, v3, ft2
    vfmul.vf v14, v6, ft0
    vfmul.vf v15, v7, ft0
    vfmul.vf v16, v4, ft3
    vfmul.vf v17, v5, ft3
    vfmul.vf v26, v8, ft1
    vfmul.vf v27, v9, ft1
    vfneg.v v18, v17
    vmv.v.v v19, v16
    vfneg.v v20, v27
    vmv.v.v v21, v26
    vfadd.vv v22, v0, v12
    vfadd.vv v23, v1, v13
    vfadd.vv v22, v22, v14
    vfadd.vv v23, v23, v15
    vfsub.vv v30, v22, v18
    vfsub.vv v31, v23, v19
    vfadd.vv v30, v30, v20
    vfadd.vv v31, v31, v21
    vfadd.vv v18, v22, v18
    vfadd.vv v19, v23, v19
    vfsub.vv v18, v18, v20
    vfsub.vv v19, v19, v21
    vsseg2e32.v v10, (a0)
    vsseg2e32.v v24, (t1)
    vsseg2e32.v v18, (t2)
    vsseg2e32.v v30, (t3)
    vsseg2e32.v v28, (t4)
    slli t1, t0, 3
    add a0, a0, t1
    add a1, a1, t1
    add a2, a2, t1
    add a3, a3, t1
    add a4, a4, t1
    sub a6, a6, t0
    j .Lav_opus_rvv_fft5_loop
.Lav_opus_rvv_fft5_done:
    ret
    .size av_opus_rvv_fft_radix5, .-av_opus_rvv_fft_radix5


    .globl av_opus_rvv_postfilter_comb
    .type av_opus_rvv_postfilter_comb, @function
av_opus_rvv_postfilter_comb:
    addi a4, a2, -2
    slli a2, a2, 2
    sub a3, a0, a2
.Lav_opus_rvv_pfcomb_loop:
    beqz a1, .Lav_opus_rvv_pfcomb_done
    mv t2, a1
    ble t2, a4, .Lav_opus_rvv_pfcomb_cap
    mv t2, a4
.Lav_opus_rvv_pfcomb_cap:
    vsetvli t0, t2, e32, m1, ta, ma
    addi t1, a3, -8
    vle32.v v0, (t1)
    addi t1, a3, -4
    vle32.v v1, (t1)
    vle32.v v2, (a3)
    addi t1, a3, 4
    vle32.v v3, (t1)
    addi t1, a3, 8
    vle32.v v4, (t1)
    vfmul.vf v5, v2, fa1
    vfadd.vv v6, v3, v1
    vfmul.vf v6, v6, fa2
    vfadd.vv v7, v4, v0
    vfmul.vf v7, v7, fa3
    vfadd.vv v5, v5, v6
    vfadd.vv v5, v5, v7
    vfmul.vf v5, v5, fa0
    vle32.v v8, (a0)
    vfadd.vv v8, v8, v5
    vse32.v v8, (a0)
    slli t1, t0, 2
    add a0, a0, t1
    add a3, a3, t1
    sub a1, a1, t0
    j .Lav_opus_rvv_pfcomb_loop
.Lav_opus_rvv_pfcomb_done:
    ret
    .size av_opus_rvv_postfilter_comb, .-av_opus_rvv_postfilter_comb

    .globl av_opus_rvv_postfilter_crossfade
    .type av_opus_rvv_postfilter_crossfade, @function
av_opus_rvv_postfilter_crossfade:
    mv a5, a2
    ble a2, a3, .Lav_opus_rvv_pfx_min
    mv a5, a3
.Lav_opus_rvv_pfx_min:
    addi a5, a5, -2
    slli a2, a2, 2
    slli a3, a3, 2
    sub a6, a0, a2
    sub a7, a0, a3
    li t5, 0x3f800000
    fmv.w.x ft0, t5
    vsetvli t5, x0, e32, m1, ta, ma
    vfmv.v.f v31, ft0
.Lav_opus_rvv_pfx_loop:
    beqz a1, .Lav_opus_rvv_pfx_done
    mv t2, a1
    ble t2, a5, .Lav_opus_rvv_pfx_cap
    mv t2, a5
.Lav_opus_rvv_pfx_cap:
    vsetvli t0, t2, e32, m1, ta, ma
    addi t1, a6, -8
    vle32.v v0, (t1)
    addi t1, a6, -4
    vle32.v v1, (t1)
    vle32.v v2, (a6)
    addi t1, a6, 4
    vle32.v v3, (t1)
    addi t1, a6, 8
    vle32.v v4, (t1)
    vfmul.vf v5, v2, fa1
    vfadd.vv v6, v3, v1
    vfmul.vf v6, v6, fa2
    vfadd.vv v7, v4, v0
    vfmul.vf v7, v7, fa3
    vfadd.vv v5, v5, v6
    vfadd.vv v5, v5, v7
    vfmul.vf v8, v5, fa0
    addi t1, a7, -8
    vle32.v v9, (t1)
    addi t1, a7, -4
    vle32.v v10, (t1)
    vle32.v v11, (a7)
    addi t1, a7, 4
    vle32.v v12, (t1)
    addi t1, a7, 8
    vle32.v v13, (t1)
    vfmul.vf v14, v11, fa5
    vfadd.vv v15, v12, v10
    vfmul.vf v15, v15, fa6
    vfadd.vv v16, v13, v9
    vfmul.vf v16, v16, fa7
    vfadd.vv v14, v14, v15
    vfadd.vv v14, v14, v16
    vfmul.vf v17, v14, fa4
    vle32.v v18, (a4)
    vfsub.vv v19, v31, v18
    vfmul.vv v20, v19, v8
    vfmul.vv v21, v18, v17
    vfadd.vv v20, v20, v21
    vle32.v v22, (a0)
    vfadd.vv v22, v22, v20
    vse32.v v22, (a0)
    slli t1, t0, 2
    add a0, a0, t1
    add a4, a4, t1
    add a6, a6, t1
    add a7, a7, t1
    sub a1, a1, t0
    j .Lav_opus_rvv_pfx_loop
.Lav_opus_rvv_pfx_done:
    ret
    .size av_opus_rvv_postfilter_crossfade, .-av_opus_rvv_postfilter_crossfade


    .globl av_opus_rvv_mdct_pre
    .type av_opus_rvv_mdct_pre, @function
av_opus_rvv_mdct_pre:
    mv a6, a0
    mv a5, a1
.Lav_opus_rvv_mdctpre_loop:
    beqz a2, .Lav_opus_rvv_mdctpre_done
    vsetvli t0, a2, e32, m1, ta, ma
    vid.v v20
    addi t1, t0, -1
    vrsub.vx v20, v20, t1
    vlseg2e32.v v0, (a0)
    slli t2, t0, 1
    sub a5, a5, t2
    slli t2, a5, 2
    add t2, a6, t2
    vlseg2e32.v v2, (t2)
    vrgather.vv v4, v3, v20
    vfneg.v v1, v0
    vlseg2e32.v v6, (a3)
    vfmul.vv v8, v1, v7
    vfneg.v v8, v8
    vfmacc.vv v8, v4, v6
    vfmul.vv v9, v1, v6
    vfmacc.vv v9, v4, v7
    vsseg2e32.v v8, (a4)
    slli t2, t0, 3
    add a0, a0, t2
    add a3, a3, t2
    add a4, a4, t2
    sub a2, a2, t0
    j .Lav_opus_rvv_mdctpre_loop
.Lav_opus_rvv_mdctpre_done:
    ret
    .size av_opus_rvv_mdct_pre, .-av_opus_rvv_mdct_pre

    .globl av_opus_rvv_mdct_post
    .type av_opus_rvv_mdct_post, @function
av_opus_rvv_mdct_post:
    mv a5, a1
    mv a7, a2
    li t5, 8
.Lav_opus_rvv_mdctpost_loop:
    beqz a3, .Lav_opus_rvv_mdctpost_done
    vsetvli t0, a3, e32, m1, ta, ma
    vlseg2e32.v v0, (a0)
    vlseg2e32.v v2, (a4)
    vfmul.vv v4, v1, v3
    vfneg.v v4, v4
    vfmacc.vv v4, v0, v2
    vfmul.vv v5, v1, v2
    vfmacc.vv v5, v0, v3
    vid.v v20
    addi t1, t0, -1
    vrsub.vx v20, v20, t1
    vrgather.vv v21, v5, v20
    vsse32.v v4, (a5), t5
    slli t2, t0, 1
    sub a7, a7, t2
    addi t2, a7, 1
    slli t2, t2, 2
    add t2, a1, t2
    vsse32.v v21, (t2), t5
    slli t2, t0, 3
    add a0, a0, t2
    add a4, a4, t2
    add a5, a5, t2
    sub a3, a3, t0
    j .Lav_opus_rvv_mdctpost_loop
.Lav_opus_rvv_mdctpost_done:
    ret
    .size av_opus_rvv_mdct_post, .-av_opus_rvv_mdct_post


    .globl av_opus_rvv_overlap_add
    .type av_opus_rvv_overlap_add, @function
av_opus_rvv_overlap_add:
    li t3, 0
.Lav_opus_rvv_ovla_loop:
    beqz a3, .Lav_opus_rvv_ovla_done
    vsetvli t0, a3, e32, m1, ta, ma
    slli t4, t3, 2
    add t5, a0, t4
    slli t2, t0, 2
    li t6, 480
    sub t6, t6, t4
    sub t6, t6, t2
    add t6, a0, t6
    add a5, a2, t4
    li a4, 480
    sub a4, a4, t4
    sub a4, a4, t2
    add a4, a2, a4
    add a6, a1, t4
    vle32.v v1, (a6)
    vle32.v v2, (t6)
    vle32.v v3, (a4)
    vle32.v v4, (a5)
    vid.v v20
    addi t1, t0, -1
    vrsub.vx v20, v20, t1
    vrgather.vv v5, v2, v20
    vrgather.vv v6, v3, v20
    vfmul.vv v7, v1, v6
    vfmul.vv v8, v5, v4
    vfsub.vv v7, v7, v8
    vfmul.vv v9, v1, v4
    vfmul.vv v10, v5, v6
    vfadd.vv v9, v9, v10
    vrgather.vv v11, v9, v20
    vse32.v v7, (t5)
    vse32.v v11, (t6)
    add t3, t3, t0
    sub a3, a3, t0
    j .Lav_opus_rvv_ovla_loop
.Lav_opus_rvv_ovla_done:
    ret
    .size av_opus_rvv_overlap_add, .-av_opus_rvv_overlap_add


    .globl av_opus_rvv_lpc_dot
    .type av_opus_rvv_lpc_dot, @function
av_opus_rvv_lpc_dot:
    vsetvli t2, x0, e64, m2, ta, ma
    vmv.v.i v4, 0
.Lav_opus_rvv_lpcdot_loop:
    beqz a2, .Lav_opus_rvv_lpcdot_done
    vsetvli t0, a2, e32, m1, ta, ma
    vle32.v v0, (a0)
    vle32.v v1, (a1)
    vwmul.vv v2, v0, v1
    vsetvli zero, t0, e64, m2, tu, ma
    vsra.vi v2, v2, 16
    vadd.vv v4, v4, v2
    slli t1, t0, 2
    add a0, a0, t1
    add a1, a1, t1
    sub a2, a2, t0
    j .Lav_opus_rvv_lpcdot_loop
.Lav_opus_rvv_lpcdot_done:
    vsetvli t2, x0, e64, m2, ta, ma
    vmv.v.i v6, 0
    vredsum.vs v6, v4, v6
    vsetivli zero, 1, e64, m1, ta, ma
    vse64.v v6, (a3)
    ret
    .size av_opus_rvv_lpc_dot, .-av_opus_rvv_lpc_dot

    .globl av_opus_rvv_scale_f32
    .type av_opus_rvv_scale_f32, @function
av_opus_rvv_scale_f32:
.Lav_opus_rvv_scale_f32_loop:
    beqz a1, .Lav_opus_rvv_scale_f32_done
    vsetvli t0, a1, e32, m1, ta, ma
    vle32.v v0, (a0)
    vfmul.vf v0, v0, fa0
    vse32.v v0, (a0)
    slli t1, t0, 2
    add a0, a0, t1
    sub a1, a1, t0
    j .Lav_opus_rvv_scale_f32_loop
.Lav_opus_rvv_scale_f32_done:
    ret
    .size av_opus_rvv_scale_f32, .-av_opus_rvv_scale_f32

    .globl av_opus_rvv_i16_to_f32_scale
    .type av_opus_rvv_i16_to_f32_scale, @function
av_opus_rvv_i16_to_f32_scale:
.Lav_opus_rvv_i16_to_f32_loop:
    beqz a2, .Lav_opus_rvv_i16_to_f32_done
    vsetvli t0, a2, e32, m1, ta, ma
    vle16.v v0, (a1)
    vsext.vf2 v2, v0
    vfcvt.f.x.v v2, v2
    vfmul.vf v2, v2, fa0
    vse32.v v2, (a0)
    slli t1, t0, 1
    add a1, a1, t1
    slli t1, t0, 2
    add a0, a0, t1
    sub a2, a2, t0
    j .Lav_opus_rvv_i16_to_f32_loop
.Lav_opus_rvv_i16_to_f32_done:
    ret
    .size av_opus_rvv_i16_to_f32_scale, .-av_opus_rvv_i16_to_f32_scale

    .globl av_opus_rvv_stereo_recombine
    .type av_opus_rvv_stereo_recombine, @function
av_opus_rvv_stereo_recombine:
.Lav_opus_rvv_stereo_recombine_loop:
    beqz a2, .Lav_opus_rvv_stereo_recombine_done
    vsetvli t0, a2, e32, m1, ta, ma
    vle32.v v0, (a0)
    vle32.v v1, (a1)
    vfmul.vf v2, v0, fa0
    vfsub.vv v3, v2, v1
    vfmul.vf v3, v3, fa1
    vfadd.vv v4, v2, v1
    vfmul.vf v4, v4, fa2
    vse32.v v3, (a0)
    vse32.v v4, (a1)
    slli t1, t0, 2
    add a0, a0, t1
    add a1, a1, t1
    sub a2, a2, t0
    j .Lav_opus_rvv_stereo_recombine_loop
.Lav_opus_rvv_stereo_recombine_done:
    ret
    .size av_opus_rvv_stereo_recombine, .-av_opus_rvv_stereo_recombine

    .option pop
    "#
);

#[cfg(target_arch = "riscv64")]
extern "C" {
    fn av_opus_rvv_scale(input: *const i32, output: *mut f32, len: usize, scale: f32);
    fn av_opus_rvv_rotate_chunk(u: *mut f32, v: *mut f32, len: usize, a: f32, b: f32);
    fn av_opus_rvv_fir8_dot(h: *const i32, c: *const i32, out: *mut i64);
    fn av_opus_rvv_fir8_dot_i16(h: *const i16, c: *const i16, out: *mut i64);
    fn av_opus_rvv_lpc_dot(z: *const i32, a: *const i32, len: usize, out: *mut i64);
    fn av_opus_rvv_scale_f32(x: *mut f32, len: usize, scale: f32);
    fn av_opus_rvv_i16_to_f32_scale(out: *mut f32, input: *const i16, len: usize, scale: f32);
    fn av_opus_rvv_stereo_recombine(
        left: *mut f32,
        right: *mut f32,
        len: usize,
        mid: f32,
        inv_el: f32,
        inv_er: f32,
    );
    fn av_opus_rvv_silk_upsample_fir(
        h_start: *const i16,
        coefficients: *const i16,
        frac_table: *const u8,
        out: *mut i32,
        n_out: usize,
        fo: usize,
        delta: usize,
    );
}

/// RISC-V RVV 1.0 implementation of [`pvq_scale`].
/// # Safety
/// `input` and `out` are valid slices; only `min(input.len(), out.len())` elements are read/written.
#[cfg(target_arch = "riscv64")]
pub unsafe fn pvq_scale_rvv(input: &[i32], scale: f32, out: &mut [f32]) {
    let n = input.len().min(out.len());
    av_opus_rvv_scale(input.as_ptr(), out.as_mut_ptr(), n, scale);
}

/// RISC-V RVV 1.0 implementation of [`fir8_dot`].
/// # Safety
/// `h` and `c` must point to at least 8 readable `i32` values and `out` must be writable.
#[cfg(target_arch = "riscv64")]
pub unsafe fn fir8_dot_rvv(h: *const i32, c: *const i32, out: *mut i64) {
    av_opus_rvv_fir8_dot(h, c, out);
}

/// RISC-V RVV 1.0 implementation of [`fir8_dot_i16`].
/// # Safety
/// `h` and `c` must point to at least 8 readable `i16` values and `out` must be writable.
#[cfg(target_arch = "riscv64")]
pub unsafe fn fir8_dot_i16_rvv(h: *const i16, c: *const i16, out: *mut i64) {
    av_opus_rvv_fir8_dot_i16(h, c, out);
}

/// RISC-V RVV 1.0 implementation of [`pvq_rotate_pass`].
/// # Safety
/// `x` is a valid mutable slice; the implementation checks `stride` bounds internally.
#[cfg(target_arch = "riscv64")]
pub unsafe fn pvq_rotate_pass_rvv(x: &mut [f32], stride: usize, a: f32, b: f32) {
    let r = x.len();
    if stride == 0 || stride >= r {
        return;
    }
    let ptr = x.as_mut_ptr();
    // Forward pass: groups of at most `stride` consecutive independent steps.
    let forward = r - stride;
    let mut i = 0usize;
    while i < forward {
        let group = (forward - i).min(stride);
        av_opus_rvv_rotate_chunk(ptr.add(i), ptr.add(i + stride), group, a, b);
        i += group;
    }
    // Backward pass: groups of at most `stride` consecutive independent steps,
    // processed from higher indices to lower ones.
    if r > 2 * stride {
        let start = r - 2 * stride - 1;
        let mut hi = start + 1;
        while hi > 0 {
            let low = hi.saturating_sub(stride);
            av_opus_rvv_rotate_chunk(ptr.add(low), ptr.add(low + stride), hi - low, a, b);
            hi = low;
        }
    }
}
