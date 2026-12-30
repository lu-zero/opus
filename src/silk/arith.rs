//! Integer arithmetic primitives used by the SILK specification.
//!
//! The specification deliberately uses wrapping 32-bit operations in a few
//! places.  Keeping those operations here makes the rest of the decoder much
//! easier to audit.

#[inline]
pub fn wrap16(x: i32) -> i32 {
    x as u16 as i16 as i32
}

#[inline]
#[allow(dead_code)]
pub fn wrap32(x: i64) -> i32 {
    x as u32 as i32
}

#[inline]
pub fn rnd(x: i32, s: u32) -> i32 {
    rnd64(x as i64, s) as i32
}

#[inline]
pub fn rnd64(x: i64, s: u32) -> i64 {
    if s == 0 {
        x
    } else {
        (x + (1i64 << (s - 1))) >> s
    }
}

#[inline]
pub fn mul16(a: i32, b: i32) -> i32 {
    (((a as i64) * (b as i64)) >> 16) as i32
}

#[inline]
pub fn div(a: i32, b: i32) -> i32 {
    if b == 0 {
        0
    } else {
        ((a as i64) / (b as i64)) as i32
    }
}

#[inline]
pub fn lim16(x: i32) -> i32 {
    x.clamp(-32768, 32767)
}

#[inline]
#[allow(dead_code)]
pub fn lim16_64(x: i64) -> i32 {
    x.clamp(-32768, 32767) as i32
}

#[inline]
pub fn lim32(x: i64) -> i32 {
    x.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

#[inline]
pub fn lead(x: u32) -> u32 {
    x.leading_zeros()
}

#[inline]
pub fn bits(x: u32) -> u32 {
    if x == 0 {
        0
    } else {
        32 - x.leading_zeros()
    }
}

/// Reciprocal approximation from SILK overview section 2.
pub fn recip(b: i32, q: u32) -> i32 {
    debug_assert!(b > 0);
    let b = b as u32;
    let h = lead(b) - 1;
    let m = b << h;
    let i = ((0x1fff_ffffu32) / (m >> 16)) as i32;
    let mut r = (i as u32) << 16;
    let e = (0x2000_0000u32)
        .wrapping_sub(mul16(m as i32, wrap16(i)) as u32)
        .wrapping_shl(3) as i32;
    r = r.wrapping_add(mul16(e, i) as u32);
    let s = 61i32 - h as i32 - q as i32;
    shift_result(r as i32, s)
}

/// Ratio approximation from SILK overview section 2.
pub fn ratio(a: i32, b: i32) -> i32 {
    debug_assert!(a > 0 && b > 0);
    let b = b as u32;
    let h = lead(b) - 1;
    let m = b << h;
    let i = ((0x1fff_ffffu32) / (m >> 16)) as i32;
    let a = a as u32;
    let k = lead(a) - 1;
    let mut u = a << k;
    let mut r = mul16(u as i32, wrap16(i));
    let mr = (((m as i32 as i64) * (r as i64)) >> 32) as i32;
    u = (u as i32).wrapping_sub(mr.wrapping_shl(3)) as u32;
    r = r.wrapping_add(mul16(u as i32, wrap16(i)));
    let s = 13i32 + k as i32 - h as i32;
    if s >= 32 {
        0
    } else {
        shift_result(r, s)
    }
}

#[inline]
fn shift_result(x: i32, s: i32) -> i32 {
    if s >= 0 {
        if s >= 32 {
            0
        } else {
            x >> s
        }
    } else {
        lim32((x as i64) << (-s))
    }
}

/// Approximate square root from SILK overview section 2.
pub fn root(x: i32) -> i32 {
    if x <= 0 {
        return 0;
    }
    let x = x as u32;
    let l = lead(x);
    let normalized = x << l;
    let f = ((normalized >> 24) & 127) as i32;
    let mut y: i32 = if l & 1 != 0 { 32768 } else { 46214 };
    y >>= l >> 1;
    y.wrapping_add(mul16(y, wrap16(213 * f)))
}

#[inline]
pub fn next(seed: i32) -> i32 {
    seed.wrapping_mul(196314165).wrapping_add(907633515)
}

/// Gain exponential from parameters section 1.
pub fn expo(x: i32) -> i32 {
    if x < 0 {
        return 0;
    }
    if x >= 3967 {
        return i32::MAX;
    }
    let o = 1i32 << (x >> 7);
    let f = x & 127;
    let g = f.wrapping_add(mul16(f.wrapping_mul(128 - f), -174));
    if x < 2048 {
        o.wrapping_add((((o as i64) * (g as i64)) >> 7) as i32)
    } else {
        o.wrapping_add((o >> 7).wrapping_mul(g))
    }
}

/// Energy pair used by concealment fade-in (PLC section 5).
pub fn energy(samples: &[i32]) -> (i32, u32) {
    let n = samples.len() as i32;
    if n == 0 {
        return (0, 0);
    }
    let mut s = 31 - lead(n as u32);
    let mut e = n;
    let mut i = 0usize;
    while i < samples.len() {
        let mut v = (samples[i] as i64) * (samples[i] as i64);
        if i + 1 < samples.len() {
            v += (samples[i + 1] as i64) * (samples[i + 1] as i64);
            i += 2;
        } else {
            i += 1;
        }
        e = e.wrapping_add((v >> s) as i32);
    }
    s = (s as i32 + 3 - lead(e as u32) as i32).max(0) as u32;
    e = 0;
    i = 0;
    while i < samples.len() {
        let mut v = (samples[i] as i64) * (samples[i] as i64);
        if i + 1 < samples.len() {
            v += (samples[i + 1] as i64) * (samples[i + 1] as i64);
            i += 2;
        } else {
            i += 1;
        }
        e = e.wrapping_add((v >> s) as i32);
    }
    (e, s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapping_and_rounding() {
        assert_eq!(wrap16(65536), 0);
        assert_eq!(wrap16(-32769), 32767);
        assert_eq!(rnd(-3, 1), -1);
        assert_eq!(mul16(65536, 65536), 65536);
        assert_eq!(next(0), 907633515);
    }

    #[test]
    fn large_shifts_return_zero() {
        // silk/00-overview.md section 2: results are 0 when s >= 32, even for
        // negative values.
        assert_eq!(shift_result(-12345, 32), 0);
        assert_eq!(shift_result(12345, 32), 0);
        assert_eq!(shift_result(-1, 40), 0);
        assert_eq!(recip(1 << 30, 29), 0);
        assert_eq!(ratio(1, 1 << 30), 0);
    }

    #[test]
    fn reciprocal_and_ratio_are_finite() {
        for b in [1, 2, 3, 100, 16384, 65536, 1 << 30] {
            let r = recip(b, 30);
            assert!(r >= 0, "recip({b}) = {r}");
            let q = ratio(65536, b);
            assert!(q >= 0, "ratio({b}) = {q}");
        }
        // Normal operands give a positive approximation.
        for b in [1, 2, 3, 100, 16384, 65536] {
            assert!(recip(b, 30) > 0, "recip({b})");
            assert!(ratio(65536, b) > 0, "ratio({b})");
        }
    }
}
