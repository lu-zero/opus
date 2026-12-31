//! SILK gains, line spectral frequencies and short-term filters.

use super::arith::{bits, div, lim16, lim32, mul16, rnd, rnd64};
use super::tables::*;

pub const MAX_LSF: usize = 16;

#[inline]
pub fn order(wide: bool, k: usize) -> usize {
    const NARROW: [usize; 10] = [0, 9, 6, 3, 4, 5, 8, 1, 2, 7];
    const WIDE: [usize; 16] = [0, 15, 8, 7, 4, 11, 12, 3, 2, 13, 10, 5, 6, 9, 14, 1];
    if wide {
        WIDE[k]
    } else {
        NARROW[k]
    }
}

#[inline]
pub fn order_len(wide: bool) -> usize {
    if wide {
        16
    } else {
        10
    }
}

/// Update the gain index and return the Q16 gain for each subframe.
pub fn decode_gains(previous: i32, coded: &[i32], conditional_first: bool) -> (i32, [i32; 4]) {
    let mut g = previous;
    let mut gains = [65536; 4];
    for (s, &x) in coded.iter().enumerate() {
        if s == 0 && !conditional_first {
            g = x.max(g - 16);
        } else {
            let y = x - 4;
            let t = 8 + g;
            if y > t {
                g = g.wrapping_add(2 * y - t);
            } else {
                g = g.wrapping_add(y);
            }
        }
        g = g.clamp(0, 63);
        let x = (mul16(1907825, g) + 2090).min(3967);
        gains[s] = super::arith::expo(x);
    }
    (g, gains)
}

/// Reconstruct and stabilise an LSF vector from its decoded residuals.
pub fn lsf_vector(wide: bool, index: usize, residuals: &[i32]) -> [i32; MAX_LSF] {
    let d = order_len(wide);
    let step = if wide { LSFWIDE_STEP } else { LSFNARROW_STEP };
    let mut residual = [0i32; MAX_LSF];
    let mut o = 0i32;
    for k in (0..d).rev() {
        let p = if k == d - 1 {
            0
        } else {
            let ps = predictor_select(wide, index, k);
            (((o as i64) * (predictor(wide, ps, k) as i64)) >> 8) as i32
        };
        let r = residuals[k];
        let mut x = 1024 * r;
        if r > 0 {
            x -= 102;
        } else if r < 0 {
            x += 102;
        }
        o = p.wrapping_add(mul16(x, step));
        residual[k] = o;
    }

    let weights = if wide {
        &LSF_WIDE_WEIGHTS[index]
    } else {
        &LSF_NARROW_WEIGHTS[index]
    };

    let mut l = [0i32; MAX_LSF];
    for k in 0..d {
        let v = (codebook(wide, index, k) << 7).wrapping_add(div(residual[k] << 14, weights[k]));
        l[k] = v.clamp(0, 32767);
    }
    stabilise(&mut l, wide);
    l
}

const fn lsf_weight(cb: &[i32], d: usize, k: usize) -> i32 {
    let ck = cb[k];
    let cm1 = if k == 0 { 0 } else { cb[k - 1] };
    let cp1 = if k == d - 1 { 256 } else { cb[k + 1] };
    let z = ((1024 / (ck - cm1)) + (1024 / (cp1 - ck))) << 16;
    let zu = z as u32;
    let b = if zu == 0 { 0 } else { 32 - zu.leading_zeros() };
    let f = if b >= 8 { (z >> (b - 8)) & 127 } else { 0 };
    let y: i32 = (if b & 1 != 0 { 32768 } else { 46214 }) >> ((32 - b) >> 1);
    y.wrapping_add(((213i64 * f as i64 * y as i64) >> 16) as i32)
}

const fn make_lsf_weights_narrow() -> [[i32; MAX_LSF]; 32] {
    let mut out = [[0i32; MAX_LSF]; 32];
    let mut index = 0usize;
    while index < 32 {
        let mut k = 0usize;
        while k < 10 {
            out[index][k] = lsf_weight(&LSFNARROW_VECTORS[index], 10, k);
            k += 1;
        }
        index += 1;
    }
    out
}

const fn make_lsf_weights_wide() -> [[i32; MAX_LSF]; 32] {
    let mut out = [[0i32; MAX_LSF]; 32];
    let mut index = 0usize;
    while index < 32 {
        let mut k = 0usize;
        while k < 16 {
            out[index][k] = lsf_weight(&LSFWIDE_VECTORS[index], 16, k);
            k += 1;
        }
        index += 1;
    }
    out
}

const LSF_NARROW_WEIGHTS: [[i32; MAX_LSF]; 32] = make_lsf_weights_narrow();
const LSF_WIDE_WEIGHTS: [[i32; MAX_LSF]; 32] = make_lsf_weights_wide();

#[inline]
fn codebook(wide: bool, index: usize, k: usize) -> i32 {
    if wide {
        LSFWIDE_VECTORS[index][k]
    } else {
        LSFNARROW_VECTORS[index][k]
    }
}

#[inline]
fn predictor_select(wide: bool, index: usize, k: usize) -> usize {
    if wide {
        LSFWIDE_PREDICTOR_SELECT[index][k]
    } else {
        LSFNARROW_PREDICTOR_SELECT[index][k]
    }
}

#[inline]
fn predictor(wide: bool, row: usize, k: usize) -> i32 {
    if wide {
        LSFWIDE_PREDICTOR[row][k]
    } else {
        LSFNARROW_PREDICTOR[row][k]
    }
}

fn stabilise(l: &mut [i32; MAX_LSF], wide: bool) {
    let d = order_len(wide);
    let distance: &[i32] = if wide {
        &LSFWIDE_MIN_DISTANCE
    } else {
        &LSFNARROW_MIN_DISTANCE
    };
    for _ in 0..20 {
        let mut z = [0i32; MAX_LSF + 1];
        z[0] = l[0] - distance[0];
        for k in 1..d {
            z[k] = l[k] - l[k - 1] - distance[k];
        }
        z[d] = 32768 - l[d - 1] - distance[d];
        let mut at = 0usize;
        for i in 1..=d {
            if z[i] < z[at] {
                at = i;
            }
        }
        if z[at] >= 0 {
            return;
        }
        if at == 0 {
            l[0] = distance[0];
        } else if at == d {
            l[d - 1] = 32768 - distance[d];
        } else {
            let half = distance[at] >> 1;
            let mut lowest = half;
            for j in 0..at {
                lowest += distance[j];
            }
            let mut highest = 32768 - half;
            for j in at + 1..=d {
                highest -= distance[j];
            }
            let centre = rnd(l[at - 1].wrapping_add(l[at]), 1).clamp(lowest, highest);
            l[at - 1] = centre - half;
            l[at] = l[at - 1] + distance[at];
        }
    }

    l[..d].sort_unstable();
    l[0] = l[0].max(distance[0]);
    for k in 1..d {
        l[k] = l[k].max(lim16(l[k - 1].wrapping_add(distance[k])));
    }
    l[d - 1] = l[d - 1].min(32768 - distance[d]);
    for k in (0..d - 1).rev() {
        l[k] = l[k].min(l[k + 1] - distance[k + 1]);
    }
}

/// Convert an LSF vector to Q12 short-term filter coefficients.
pub fn lsf_to_filter(l: &[i32; MAX_LSF], wide: bool) -> [i32; MAX_LSF] {
    let d = order_len(wide);
    let mut c = [0i32; MAX_LSF];
    for k in 0..d {
        let i = (l[k] >> 8) as usize;
        let f = l[k] & 255;
        let t0 = COSINE[i] as i64;
        let t1 = COSINE[i + 1] as i64;
        c[order(wide, k)] = rnd64((t0 << 8) + (t1 - t0) * f as i64, 4) as i32;
    }

    let h = d / 2;
    let mut p = [0i32; MAX_LSF / 2 + 1];
    let mut q = [0i32; MAX_LSF / 2 + 1];
    polynomial(&mut p, &c, true, h);
    polynomial(&mut q, &c, false, h);
    let mut a = [0i32; MAX_LSF];
    for k in 0..h {
        let u = p[k + 1].wrapping_add(p[k]);
        let v = q[k + 1].wrapping_sub(q[k]);
        a[k] = v.wrapping_neg().wrapping_sub(u);
        a[d - 1 - k] = v.wrapping_sub(u);
    }

    let mut out = [0i32; MAX_LSF];
    let mut stable = false;
    for _ in 0..10 {
        let mut at = 0usize;
        let mut largest = 0i32;
        for k in 0..d {
            let m = (a[k] as i64).abs() as i32;
            if m > largest {
                largest = m;
                at = k;
            }
        }
        let m = rnd(largest, 5);
        if m <= 32767 {
            for k in 0..d {
                out[k] = rnd(a[k], 5);
            }
            stable = true;
            break;
        }
        let m = m.min(163838);
        let numerator = (m - 32767) << 14;
        let denominator = (m * (at as i32 + 1)) >> 2;
        let g = 65470 - div(numerator, denominator);
        shrink32(&mut a[..d], g);
    }
    if !stable {
        for k in 0..d {
            out[k] = lim16(rnd(a[k], 5));
            a[k] = out[k] << 5;
        }
    }

    for i in 0..16 {
        if gain_ok(&out[..d], wide) != 0 {
            break;
        }
        let g = 65536 - (2i32 << i);
        shrink32(&mut a[..d], g);
        for k in 0..d {
            out[k] = rnd(a[k], 5);
        }
    }
    out
}

fn polynomial(p: &mut [i32; MAX_LSF / 2 + 1], c: &[i32; MAX_LSF], even: bool, h: usize) {
    let x = |k: usize| if even { c[2 * k] } else { c[2 * k + 1] };
    p[0] = 65536;
    p[1] = -x(0);
    for k in 1..h {
        let old = *p;
        p[k + 1] = (2 * old[k - 1]).wrapping_sub(rnd64(x(k) as i64 * old[k] as i64, 16) as i32);
        for n in 2..=k {
            p[n] = old[n]
                .wrapping_add(old[n - 2])
                .wrapping_sub(rnd64(x(k) as i64 * old[n - 1] as i64, 16) as i32);
        }
        p[1] = old[1].wrapping_sub(x(k));
    }
}

pub fn shrink32(a: &mut [i32], mut g: i32) {
    let g0 = g;
    for v in a.iter_mut() {
        *v = (((g as i64) * (*v as i64)) >> 16) as i32;
        g = g.wrapping_add(rnd64(g as i64 * (g0 - 65536) as i64, 16) as i32);
    }
}

pub fn shrink16(a: &mut [i32], mut g: i32) {
    let g0 = g;
    for v in a.iter_mut() {
        *v = rnd64(g as i64 * (*v as i64), 16) as i32;
        g = g.wrapping_add(rnd64(g as i64 * (g0 - 65536) as i64, 16) as i32);
    }
}

/// Inverse prediction gain, Q30, or zero for an unstable filter.
pub fn gain_ok(a16: &[i32], wide: bool) -> i32 {
    let d = order_len(wide);
    let mut sum = 0i32;
    for &v in &a16[..d] {
        sum = sum.wrapping_add(v);
    }
    if sum >= 4096 {
        return 0;
    }
    let mut a = [0i32; MAX_LSF];
    for k in 0..d {
        a[k] = a16[k] << 12;
    }
    let mut g = 1i64 << 30;
    for k in (0..d).rev() {
        if (a[k] as i64).abs() > 16773022 {
            return 0;
        }
        let r = -((a[k] as i64) << 7);
        let m = (1i64 << 30) - ((r * r) >> 32);
        g = (((g * m) >> 32) << 2) as i64;
        if g < 107374 {
            return 0;
        }
        if k == 0 {
            break;
        }
        let q = bits(m as u32);
        let z = super::arith::recip(m as i32, q + 30);
        let mut n = 0usize;
        while n < (k + 1) >> 1 {
            let other = k - n - 1;
            let x = a[n] as i64;
            let y = a[other] as i64;
            let xr = rnd64(x * r, 31);
            let yr = rnd64(y * r, 31);
            let xn = lim32(x - yr) as i64;
            let yn = lim32(y - xr) as i64;
            let an = rnd64(xn * z as i64, q);
            let ao = rnd64(yn * z as i64, q);
            if an < i32::MIN as i64
                || an > i32::MAX as i64
                || ao < i32::MIN as i64
                || ao > i32::MAX as i64
            {
                return 0;
            }
            a[n] = an as i32;
            a[other] = ao as i32;
            n += 1;
        }
    }
    g as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_filter_is_finite_and_stable() {
        let l = lsf_vector(false, 0, &[0; 10]);
        let a = lsf_to_filter(&l, false);
        assert!(a[..10].iter().all(|&x| x >= -32768 && x <= 32767));
        assert!(gain_ok(&a, false) != 0);
    }

    #[test]
    fn wide_filter_is_finite_and_stable() {
        let l = lsf_vector(true, 0, &[0; 16]);
        let a = lsf_to_filter(&l, true);
        assert!(a.iter().all(|&x| x >= -32768 && x <= 32767));
        assert!(gain_ok(&a, true) != 0);
    }

    #[test]
    fn decode_gains_respects_two_subframes() {
        let coded = [0i32, 0, 0, 0];
        let (saved, gains) = decode_gains(10, &coded[..2], true);
        assert_eq!(saved, 2);
        assert_eq!(gains[2..], [65536, 65536]);
        let (saved4, _) = decode_gains(10, &coded, true);
        assert_eq!(saved4, 0);
    }
}
