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
    let coeffs = [
        1.0f32,
        0.69314718,
        0.24022651,
        0.05550411,
        0.009618129,
        0.0013333558,
        0.0001540353,
        0.000015252734,
    ];
    let mut p = coeffs[7];
    for i in (0..=6).rev() {
        p = p * f + coeffs[i];
    }
    let scale = f32::from_bits(((xi as i32 + 127) << 23) as u32);
    p * scale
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
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            silk_upsample_fir_neon(h, base, coefficients, frac_table, fo, fs, n_out, out);
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        // On RVV the scalar loop calls `fir8_dot_i16`, which dispatches to
        // the vector dot product when V is present.
        silk_upsample_fir_rvv_dispatch(h, base, coefficients, frac_table, fo, fs, n_out, out);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    {
        silk_upsample_fir_scalar(h, base, coefficients, frac_table, fo, fs, n_out, out);
    }
}

#[cfg(target_arch = "riscv64")]
#[allow(clippy::too_many_arguments)]
fn silk_upsample_fir_rvv_dispatch(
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
        let v = fir8_dot_i16(&h[lo..lo + 8], coeff);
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

/// aarch64 NEON implementation of SILK's fractional upsampler FIR stage.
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
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            overlap_add_neon(hist, base, tails, w, count);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        overlap_add_scalar(hist, base, tails, w, count);
    }
}

/// Scalar reference for the constant-tap CELT post-filter loop.
///
/// `start` must be at least `period + 2`, and `end` must not exceed `x.len()`.
/// Each output only reads samples at least `period - 2` positions earlier, so
/// four consecutive outputs are independent.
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
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            postfilter_comb_add_neon(x, start, end, period, gain, g0, g1, g2);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        postfilter_comb_add_scalar(x, start, end, period, gain, g0, g1, g2);
    }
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
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    {
        pvq_scale_scalar(input, scale, out);
    }
}

/// Scalar reference for one PVQ spreading-rotation pass.
///
/// `step(i)` updates `x[i]` and `x[i + stride]` using the old values.  The
/// forward pass visits `i` from 0 to `len - stride - 1`; the backward pass
/// visits `i` from `len - 2*stride - 1` down to 0.
pub fn pvq_rotate_pass_scalar(x: &mut [f32], stride: usize, a: f32, b: f32) {
    let r = x.len();
    if stride == 0 || stride >= r {
        return;
    }
    if stride == 1 {
        // Specialised serial pass carrying the updated value in a register.
        let mut iter = x.iter_mut();
        let mut prev = match iter.next() {
            Some(v) => v,
            None => return,
        };
        let mut u = *prev;
        for slot in iter {
            let v = *slot;
            let new_u = a.mul_add(u, -(b * v));
            let new_v = a.mul_add(v, b * u);
            *prev = new_u;
            *slot = new_v;
            prev = slot;
            u = new_v;
        }
        if r > 2 {
            let mut i = r - 3;
            let mut v = x[r - 2];
            loop {
                let u = x[i];
                let new_u = a.mul_add(u, -(b * v));
                let new_v = a.mul_add(v, b * u);
                x[i] = new_u;
                x[i + 1] = new_v;
                v = new_u;
                if i == 0 {
                    break;
                }
                i -= 1;
            }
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
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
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
    #[cfg(target_arch = "aarch64")]
    {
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
    }
    #[cfg(not(target_arch = "aarch64"))]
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
#[inline]
pub fn fir8_dot_i16_scalar(h: &[i16], c: &[i16; 8]) -> i64 {
    let mut sum = 0i64;
    for k in 0..8 {
        sum = sum.wrapping_add(h[k] as i64 * c[k] as i64);
    }
    sum
}

/// 8-tap signed 16-bit FIR dot product, using NEON/RVV when available.
#[inline]
pub fn fir8_dot_i16(h: &[i16], c: &[i16; 8]) -> i64 {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { fir8_dot_i16_neon(h.as_ptr(), c.as_ptr()) }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() {
            let mut hi = [0i32; 8];
            let mut ci = [0i32; 8];
            for k in 0..8 {
                hi[k] = h[k] as i32;
                ci[k] = c[k] as i32;
            }
            let mut result: i64 = 0;
            unsafe {
                fir8_dot_rvv(hi.as_ptr(), ci.as_ptr(), &mut result);
            }
            return result;
        }
        return fir8_dot_i16_scalar(h, c);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    {
        fir8_dot_i16_scalar(h, c)
    }
}

/// aarch64 NEON implementation of the cross-fade post-filter loop.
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
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn fir8_dot_i16_neon(h: *const i16, c: *const i16) -> i64 {
    use std::arch::aarch64::*;
    let hv = vld1q_s16(h);
    let cv = vld1q_s16(c);
    let p0 = vmull_s16(vget_low_s16(hv), vget_low_s16(cv));
    let p1 = vmull_s16(vget_high_s16(hv), vget_high_s16(cv));
    // Each pair of products fits in i32 (max 2 * 32768 * 30567 < 2^31).
    let pairs = vaddq_s32(p0, p1);
    let lo = vmovl_s32(vget_low_s32(pairs));
    let hi = vmovl_high_s32(pairs);
    let sum = vaddq_s64(lo, hi);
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
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { fir8_dot_neon(h.as_ptr(), c.as_ptr()) }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() {
            let mut result: i64 = 0;
            unsafe {
                fir8_dot_rvv(h.as_ptr(), c.as_ptr(), &mut result);
            }
            return result;
        }
        return fir8_dot_scalar(h, c);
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
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn pvq_rotate_pass_neon(x: &mut [f32], stride: usize, a: f32, b: f32) {
    use std::arch::aarch64::*;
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
    vsetvli zero, t0, e64, m2, ta, ma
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
    .option pop
    "#
);

#[cfg(target_arch = "riscv64")]
extern "C" {
    fn av_opus_rvv_scale(input: *const i32, output: *mut f32, len: usize, scale: f32);
    fn av_opus_rvv_rotate_chunk(u: *mut f32, v: *mut f32, len: usize, a: f32, b: f32);
    fn av_opus_rvv_fir8_dot(h: *const i32, c: *const i32, out: *mut i64);
}

/// RISC-V RVV 1.0 implementation of [`pvq_scale`].
#[cfg(target_arch = "riscv64")]
pub unsafe fn pvq_scale_rvv(input: &[i32], scale: f32, out: &mut [f32]) {
    let n = input.len().min(out.len());
    av_opus_rvv_scale(input.as_ptr(), out.as_mut_ptr(), n, scale);
}

/// RISC-V RVV 1.0 implementation of [`fir8_dot`].
#[cfg(target_arch = "riscv64")]
pub unsafe fn fir8_dot_rvv(h: *const i32, c: *const i32, out: *mut i64) {
    av_opus_rvv_fir8_dot(h, c, out);
}

/// RISC-V RVV 1.0 implementation of [`pvq_rotate_pass`].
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
