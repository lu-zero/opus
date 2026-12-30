//! Fixed-point helpers matching the reference SILK implementation.
//!
//! SILK is a fixed-point codec even in a floating-point Opus build, so the
//! decoder works on `i32`/`i16` samples exactly like `libopus`.  These
//! functions mirror the macros from `silk/macros.h`, `silk/SigProc_FIX.h`
//! and `silk/Inlines.h`.

pub const MAX_LPC_ORDER: usize = 16;
pub const LTP_ORDER: usize = 5;
pub const MAX_NB_SUBFR: usize = 4;
pub const MAX_FRAME_LENGTH: usize = 320;
pub const MAX_SUB_FRAME_LENGTH: usize = 80;
pub const SHELL_CODEC_FRAME_LENGTH: usize = 16;
pub const MAX_NB_SHELL_BLOCKS: usize = MAX_FRAME_LENGTH / SHELL_CODEC_FRAME_LENGTH;
pub const MAX_FRAMES_PER_PACKET: usize = 3;
pub const MIN_LPC_ORDER: usize = 10;

pub const INT16_MIN: i32 = -32768;
pub const INT16_MAX: i32 = 32767;
pub const INT32_MIN: i32 = i32::MIN;
pub const INT32_MAX: i32 = i32::MAX;

/// `(a32 * (opus_int16)b32) >> 16`
#[inline]
pub fn smulwb(a: i32, b: i32) -> i32 {
    ((a as i64 * (b as i16) as i64) >> 16) as i32
}

/// `a32 + ((b32 * (opus_int16)c32) >> 16)`
#[inline]
pub fn smlawb(a: i32, b: i32, c: i32) -> i32 {
    (a as i64 + ((b as i64 * (c as i16) as i64) >> 16)) as i32
}

/// `(a32 * b32) >> 16`
#[inline]
pub fn smulww(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> 16) as i32
}

/// `a32 + ((b32 * c32) >> 16)`
#[inline]
pub fn smlaww(a: i32, b: i32, c: i32) -> i32 {
    (a as i64 + ((b as i64 * c as i64) >> 16)) as i32
}

/// `(opus_int16)a32 * (opus_int16)b32`
#[inline]
pub fn smulbb(a: i32, b: i32) -> i32 {
    (a as i16 as i32) * (b as i16 as i32)
}

/// `a32 + (opus_int16)b32 * (opus_int16)c32`
#[inline]
pub fn smlabb(a: i32, b: i32, c: i32) -> i32 {
    a.wrapping_add((b as i16 as i32) * (c as i16 as i32))
}

/// `(a32 * b32) >> 32`
#[inline]
pub fn smmul(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> 32) as i32
}

/// `silk_RSHIFT_ROUND(a, shift)`
#[inline]
pub fn rshift_round(a: i32, shift: u32) -> i32 {
    if shift == 1 {
        (a >> 1) + (a & 1)
    } else {
        ((a >> (shift - 1)) + 1) >> 1
    }
}

/// `silk_RSHIFT_ROUND64(a, shift)`
#[inline]
pub fn rshift_round64(a: i64, shift: u32) -> i64 {
    if shift == 1 {
        (a >> 1) + (a & 1)
    } else {
        ((a >> (shift - 1)) + 1) >> 1
    }
}

/// `silk_SAT16(a)`
#[inline]
pub fn sat16(a: i32) -> i16 {
    a.clamp(INT16_MIN, INT16_MAX) as i16
}

/// `silk_ADD_SAT32(a, b)`
#[inline]
pub fn add_sat32(a: i32, b: i32) -> i32 {
    a.saturating_add(b)
}

/// `silk_SUB_SAT32(a, b)`
#[inline]
pub fn sub_sat32(a: i32, b: i32) -> i32 {
    a.saturating_sub(b)
}

/// `silk_LSHIFT_SAT32(a, shift)`
#[inline]
pub fn lshift_sat32(a: i32, shift: u32) -> i32 {
    let lo = INT32_MIN >> shift;
    let hi = INT32_MAX >> shift;
    a.clamp(lo, hi) << shift
}

/// `silk_LSHIFT32(a, shift)` (wrapping, like the C unsigned shift)
#[inline]
pub fn lshift32(a: i32, shift: u32) -> i32 {
    ((a as u32) << shift) as i32
}

/// `silk_ADD_LSHIFT32(a, b, shift)`
#[inline]
pub fn add_lshift32(a: i32, b: i32, shift: u32) -> i32 {
    a.wrapping_add(lshift32(b, shift))
}

/// `silk_SUB32_ovflw(a, b)`
#[inline]
pub fn sub32_ovflw(a: i32, b: i32) -> i32 {
    a.wrapping_sub(b)
}

/// `silk_CLZ32(a)`
#[inline]
pub fn clz32(a: i32) -> i32 {
    (a as u32).leading_zeros() as i32
}

/// `silk_abs(a)`
#[inline]
pub fn abs32(a: i32) -> i32 {
    if a > 0 {
        a
    } else {
        -a
    }
}

/// `silk_RAND(seed)`
#[inline]
pub fn rand(seed: i32) -> i32 {
    seed.wrapping_mul(196314165).wrapping_add(907633515)
}

/// `silk_DIV32_varQ`: approximation of `(a32 << Qres) / b32`.
pub fn div32_varq(a: i32, b: i32, qres: u32) -> i32 {
    debug_assert!(b != 0);
    let a_headrm = clz32(abs32(a)) - 1;
    let a32_nrm = lshift32(a, a_headrm as u32); // Q: a_headrm
    let b_headrm = clz32(abs32(b)) - 1;
    let b32_nrm = lshift32(b, b_headrm as u32); // Q: b_headrm

    // Inverse of b32, with 14 bits of precision.
    let b32_inv = (INT32_MAX >> 2) / (b32_nrm >> 16); // Q: 29 + 16 - b_headrm

    // First approximation.
    let mut result = smulwb(a32_nrm, b32_inv); // Q: 29 + a_headrm - b_headrm

    // Compute residual by subtracting product of denominator and approximation.
    let a32_nrm = sub32_ovflw(a32_nrm, lshift32(smmul(b32_nrm, result), 3)); // Q: a_headrm

    // Refinement.
    result = smlawb(result, a32_nrm, b32_inv); // Q: 29 + a_headrm - b_headrm

    let lshift = 29 + a_headrm - b_headrm - qres as i32;
    if lshift < 0 {
        lshift_sat32(result, (-lshift) as u32)
    } else if lshift < 32 {
        result >> lshift
    } else {
        0
    }
}

/// `silk_INVERSE32_varQ`: approximation of `(1 << Qres) / b32`.
pub fn inverse32_varq(b: i32, qres: u32) -> i32 {
    debug_assert!(b != 0);
    let b_headrm = clz32(abs32(b)) - 1;
    let b32_nrm = lshift32(b, b_headrm as u32); // Q: b_headrm

    let b32_inv = (INT32_MAX >> 2) / (b32_nrm >> 16); // Q: 29 + 16 - b_headrm

    // First approximation.
    let mut result = lshift32(b32_inv, 16); // Q: 61 - b_headrm

    // Compute residual.
    let err_q32 = lshift32((1i32 << 29) - smulwb(b32_nrm, b32_inv), 3); // Q32

    // Refinement.
    result = smlaww(result, err_q32, b32_inv); // Q: 61 - b_headrm

    let lshift = 61 - b_headrm - qres as i32;
    if lshift <= 0 {
        lshift_sat32(result, (-lshift) as u32)
    } else if lshift < 32 {
        result >> lshift
    } else {
        0
    }
}

/// `silk_log2lin`: 2^() approximation, inverse of [`lin2log`].
pub fn log2lin(log_q7: i32) -> i32 {
    if log_q7 < 0 {
        return 0;
    } else if log_q7 >= 3967 {
        return INT32_MAX;
    }
    let mut out = 1i32 << (log_q7 >> 7);
    let frac_q7 = log_q7 & 0x7f;
    if log_q7 < 2048 {
        out = out.wrapping_add(
            (out.wrapping_mul(smlawb(frac_q7, smulbb(frac_q7, 128 - frac_q7), -174))) >> 7,
        );
    } else {
        out = out.wrapping_add((out >> 7).wrapping_mul(smlawb(
            frac_q7,
            smulbb(frac_q7, 128 - frac_q7),
            -174,
        )));
    }
    out
}

/// `silk_SMULTT(a32, b32)`: `((a32 >> 16) * (b32 >> 16))`.
#[inline]
pub fn smultt(a: i32, b: i32) -> i32 {
    (a >> 16) * (b >> 16)
}

/// `silk_SUB_LSHIFT32(a, b, shift)`: `a - (b << shift)` with wrapping.
#[inline]
pub fn sub_lshift32(a: i32, b: i32, shift: u32) -> i32 {
    a.wrapping_sub(lshift32(b, shift))
}

/// `silk_ROR32`: rotate right, negative rotation rotates left.
pub fn ror32(a: i32, rot: i32) -> i32 {
    let x = a as u32;
    if rot == 0 {
        a
    } else if rot < 0 {
        let m = (-rot) as u32;
        ((x << m) | (x >> (32 - m))) as i32
    } else {
        let r = rot as u32;
        ((x << (32 - r)) | (x >> r)) as i32
    }
}

/// `silk_SQRT_APPROX`: approximation of the square root.
pub fn sqrt_approx(x: i32) -> i32 {
    if x <= 0 {
        return 0;
    }
    let lz = clz32(x);
    let frac_q7 = ror32(x, 24 - lz) & 0x7f;
    let mut y = if lz & 1 != 0 { 32768 } else { 46214 };
    y >>= lz >> 1;
    smlawb(y, y, smulbb(213, frac_q7))
}

/// `silk_bwexpander`: chirp (bandwidth expand) a Q12 AR filter.
pub fn bwexpander(ar: &mut [i16], d: usize, mut chirp_q16: i32) {
    let chirp_minus_one_q16 = chirp_q16 - 65536;
    for a in ar.iter_mut().take(d - 1) {
        *a = rshift_round(chirp_q16.wrapping_mul(*a as i32), 16) as i16;
        chirp_q16 = chirp_q16.wrapping_add(rshift_round(
            chirp_q16.wrapping_mul(chirp_minus_one_q16),
            16,
        ));
    }
    ar[d - 1] = rshift_round(chirp_q16.wrapping_mul(ar[d - 1] as i32), 16) as i16;
}

/// `silk_sum_sqr_shift`: energy of a 16-bit vector and the right shift needed
/// to make it fit in 32 bits.
pub fn sum_sqr_shift(x: &[i16]) -> (i32, i32) {
    let len = x.len();
    let mut shft = 31 - clz32(len as i32);
    let mut nrg: u32 = len as u32;
    let mut i = 0;
    while i + 1 < len {
        let mut nrg_tmp = (x[i] as i32) * (x[i] as i32);
        nrg_tmp = nrg_tmp.wrapping_add((x[i + 1] as i32) * (x[i + 1] as i32));
        nrg = nrg.wrapping_add((nrg_tmp as u32) >> shft);
        i += 2;
    }
    if i < len {
        let nrg_tmp = (x[i] as i32) * (x[i] as i32);
        nrg = nrg.wrapping_add((nrg_tmp as u32) >> shft);
    }
    shft = (shft + 3 - clz32(nrg as i32)).max(0);
    nrg = 0;
    let mut i = 0;
    while i + 1 < len {
        let mut nrg_tmp = (x[i] as i32) * (x[i] as i32);
        nrg_tmp = nrg_tmp.wrapping_add((x[i + 1] as i32) * (x[i + 1] as i32));
        nrg = nrg.wrapping_add((nrg_tmp as u32) >> shft);
        i += 2;
    }
    if i < len {
        let nrg_tmp = (x[i] as i32) * (x[i] as i32);
        nrg = nrg.wrapping_add((nrg_tmp as u32) >> shft);
    }
    (nrg as i32, shft)
}

/// `silk_ADD_SAT16(a, b)`.
#[inline]
pub fn add_sat16(a: i16, b: i16) -> i16 {
    sat16(a as i32 + b as i32)
}

/// `silk_LPC_analysis_filter` in fixed point: writes the prediction residual
/// of `in` under the AR filter `b`, leaving the first `d` outputs zero.
pub fn lpc_analysis_filter(out: &mut [i16], input: &[i16], b: &[i16], len: usize, d: usize) {
    for ix in d..len {
        let mut out32_q12 = 0i32;
        for j in 0..d {
            out32_q12 = smlabb(out32_q12, input[ix - 1 - j] as i32, b[j] as i32);
        }
        out32_q12 = sub32_ovflw((input[ix] as i32) << 12, out32_q12);
        out[ix] = sat16(rshift_round(out32_q12, 12));
    }
    for o in out.iter_mut().take(d) {
        *o = 0;
    }
}

/// `silk_bwexpander_32`.
pub fn bwexpander_32(ar: &mut [i32], d: usize, mut chirp_q16: i32) {
    let chirp_minus_one_q16 = chirp_q16 - 65536;
    for a in ar.iter_mut().take(d - 1) {
        *a = smulww(chirp_q16, *a);
        chirp_q16 = chirp_q16.wrapping_add(rshift_round(
            chirp_q16.wrapping_mul(chirp_minus_one_q16),
            16,
        ));
    }
    ar[d - 1] = smulww(chirp_q16, ar[d - 1]);
}

/// `silk_LPC_fit`: convert int32 coefficients to Q(`qout`) int16.
pub fn lpc_fit(a_qout: &mut [i16], a_qin: &mut [i32], qout: u32, qin: u32, d: usize) {
    let mut idx = 0usize;
    let mut i = 0;
    while i < 10 {
        let mut maxabs = 0i32;
        for k in 0..d {
            let absval = abs32(a_qin[k]);
            if absval > maxabs {
                maxabs = absval;
                idx = k;
            }
        }
        maxabs = rshift_round(maxabs, qin - qout);
        if maxabs > INT16_MAX {
            let maxabs = maxabs.min(163838);
            let chirp_q16 =
                65470 - ((maxabs - INT16_MAX) << 14) / ((maxabs.wrapping_mul(idx as i32 + 1)) >> 2);
            bwexpander_32(a_qin, d, chirp_q16);
        } else {
            break;
        }
        i += 1;
    }
    if i == 10 {
        for k in 0..d {
            a_qout[k] = sat16(rshift_round(a_qin[k], qin - qout));
            a_qin[k] = (a_qout[k] as i32) << (qin - qout);
        }
    } else {
        for k in 0..d {
            a_qout[k] = rshift_round(a_qin[k], qin - qout) as i16;
        }
    }
}
