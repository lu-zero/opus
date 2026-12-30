//! PVQ vector decoding and spreading.
//!
//! A port of the float path of `celt/vq.c`.

use super::cwrs;
use super::tables;
use crate::range::RangeDecoder;

/// `celt_cos_norm()` in a float build.
#[inline]
fn cos_norm(x: f32) -> f32 {
    ((0.5 * std::f64::consts::PI) * x as f64).cos() as f32
}

/// `celt_cos_norm2()` in a float build: an estimated cosine of `(PI/2)*x`
/// using only even polynomial terms. Used by the QEXT path.
#[inline]
#[cfg_attr(not(feature = "qext"), allow(dead_code))]
pub fn cos_norm2(x: f32) -> f32 {
    const A0: f32 = 9.999999403953552246093750000000e-01;
    const A2: f32 = -1.233698248863220214843750000000000;
    const A4: f32 = 2.536507546901702880859375000000e-01;
    const A6: f32 = -2.08106283098459243774414062500e-02;
    const A8: f32 = 8.581906440667808055877685546875e-04;
    let mut x = x;
    // These constants are doubles in C, so the reduction is done in double.
    x = (x as f64 - 4.0 * (0.25 * (x as f64 + 1.0)).floor()) as f32;
    let output_sign = if x > 1.0 { -1.0f32 } else { 1.0 };
    if x > 1.0 {
        x -= 2.0;
    }
    let x2 = x * x;
    output_sign * (A0 + x2 * (A2 + x2 * (A4 + x2 * (A6 + x2 * A8))))
}

/// One spreading step: rotates the pair `(x1, x2)` by `(c, s)`, returning the
/// new `(x1, x2)`.
///
/// On aarch64 the products are fused.  The `stride == 1` sweep is a serial
/// recurrence (`x[i]` feeds the update of `x[i + 1]`), so fusing halves its
/// dependency chain (one `fma` instead of `mul` + `add` per step).  This
/// changes the last-bit rounding of the rotation; measured against libopus
/// the decoded PCM error does not regress (the RMS improves slightly, since
/// the reference build contracts as well).  Elsewhere the unfused sequence
/// is kept: without a hardware FMA `mul_add` can be a library call.
#[inline(always)]
fn rotate(x1: f32, x2: f32, c: f32, s: f32) -> (f32, f32) {
    #[cfg(target_arch = "aarch64")]
    {
        (s.mul_add(x1, c * x2), c.mul_add(x1, -(s * x2)))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        (c * x2 + s * x1, c * x1 - s * x2)
    }
}

/// `exp_rotation1()`: one pass of the spreading rotation.
fn exp_rotation1(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
    let end = len - stride;
    for i in 0..end {
        let x1 = x[i];
        let x2 = x[i + stride];
        let (a, b) = rotate(x1, x2, c, s);
        x[i + stride] = a;
        x[i] = b;
    }
    if len > 2 * stride {
        let mut i = len - 2 * stride - 1;
        loop {
            let x1 = x[i];
            let x2 = x[i + stride];
            let (a, b) = rotate(x1, x2, c, s);
            x[i + stride] = a;
            x[i] = b;
            if i == 0 {
                break;
            }
            i -= 1;
        }
    }
}

/// `exp_rotation()`: spread the pulses in a band.
pub fn exp_rotation(x: &mut [f32], len: usize, dir: i32, stride: usize, k: usize, spread: usize) {
    if 2 * k >= len || spread == crate::celt::SPREAD_NONE {
        return;
    }
    let factor = tables::SPREAD_FACTOR[spread - 1] as usize;

    let gain = len as f32 / (len + factor * k) as f32;
    let theta = 0.5 * (gain * gain);
    let c = cos_norm(theta);
    let s = cos_norm(1.0 - theta);

    let mut stride2 = 0;
    if len >= 8 * stride {
        stride2 = 1;
        while (stride2 * stride2 + stride2) * stride + (stride >> 2) < len {
            stride2 += 1;
        }
    }

    let len = len / stride;
    for i in 0..stride {
        let x = &mut x[i * len..];
        if dir < 0 {
            if stride2 != 0 {
                exp_rotation1(x, len, stride2, s, c);
            }
            exp_rotation1(x, len, 1, c, s);
        } else {
            exp_rotation1(x, len, 1, c, -s);
            if stride2 != 0 {
                exp_rotation1(x, len, stride2, s, -c);
            }
        }
    }
}

/// Normalize the decoded integer PVQ codeword to unit norm.
fn normalise_residual(iy: &[i32], x: &mut [f32], n: usize, ryy: f32, gain: f32) {
    let g = (1.0 / ryy.sqrt()) * gain;
    for i in 0..n {
        x[i] = iy[i] as f32 * g;
    }
}

fn extract_collapse_mask(iy: &[i32], n: usize, b: usize) -> u32 {
    if b <= 1 {
        return 1;
    }
    let n0 = n / b;
    let mut collapse_mask = 0;
    for i in 0..b {
        let mut tmp = 0;
        for j in 0..n0 {
            tmp |= iy[i * n0 + j];
        }
        collapse_mask |= ((tmp != 0) as u32) << i;
    }
    collapse_mask
}

/// Largest band width kept on the stack by [`alg_unquant_ext`].
///
/// CELT band widths go up to 176, but the common ones are much smaller and
/// zeroing the whole buffer on every band costs more than it saves; wider
/// bands fall back to the heap.
const MAX_BAND_N: usize = 32;

/// Decode a PVQ codeword into `x`, returning the collapse mask
/// (`alg_unquant`).
#[cfg_attr(feature = "qext", allow(dead_code))]
pub fn alg_unquant(
    x: &mut [f32],
    n: usize,
    k: usize,
    spread: usize,
    b: usize,
    dec: &mut RangeDecoder,
    gain: f32,
) -> u32 {
    alg_unquant_ext(x, n, k, spread, b, dec, gain, None, 0)
}

/// `ec_dec_refine()`: decode the refinement of one pulse position.
#[cfg(feature = "qext")]
fn ec_dec_refine(dec: &mut RangeDecoder, up: i32, extra_bits: i32, use_entropy: bool) -> i32 {
    let large = dec.decode_bit_logp(if use_entropy { 3 } else { 1 });
    if large {
        let sign = dec.decode_bits(1);
        let mut refine = dec.decode_bits((extra_bits - 1) as u32) as i32 + up / 2 + 1;
        if sign != 0 {
            refine = -refine;
        }
        refine
    } else {
        dec.decode_bits(extra_bits as u32) as i32 - up / 2
    }
}

/// `alg_unquant()` with the QEXT refinement carried by a second range
/// decoder.
#[allow(clippy::too_many_arguments)]
pub fn alg_unquant_ext(
    x: &mut [f32],
    n: usize,
    k: usize,
    spread: usize,
    b: usize,
    dec: &mut RangeDecoder,
    gain: f32,
    ext_dec: Option<&mut RangeDecoder>,
    extra_bits: i32,
) -> u32 {
    assert!(k > 0);
    assert!(n > 1);
    #[cfg(not(feature = "qext"))]
    let _ = (ext_dec, extra_bits);
    let mut iy_stack = [0i32; MAX_BAND_N];
    let mut iy_heap;
    let iy: &mut [i32] = if n <= MAX_BAND_N {
        &mut iy_stack[..n]
    } else {
        iy_heap = vec![0i32; n];
        &mut iy_heap[..]
    };
    #[allow(unused_mut)]
    let mut ryy = cwrs::decode_pulses(iy, n, k, dec);
    #[cfg(feature = "qext")]
    if let Some(ext_dec) = ext_dec {
        if n == 2 && extra_bits >= 2 {
            let up = (1 << extra_bits) - 1;
            let refine = ext_dec.decode_uint(up as u32) as i32 - (up - 1) / 2;
            iy[0] *= up;
            iy[1] *= up;
            if iy[1] == 0 {
                iy[1] = if iy[0] > 0 { -refine } else { refine };
                iy[0] += if refine.wrapping_mul(iy[0]) > 0 {
                    -refine
                } else {
                    refine
                };
            } else if iy[1] > 0 {
                iy[0] += refine;
                iy[1] -= refine * if iy[0] > 0 { 1 } else { -1 };
            } else {
                iy[0] -= refine;
                iy[1] -= refine * if iy[0] > 0 { 1 } else { -1 };
            }
            ryy = (iy[0] as i64 * iy[0] as i64 + iy[1] as i64 * iy[1] as i64) as f32;
        } else if extra_bits >= 2 {
            let up = (1 << extra_bits) - 1;
            let use_entropy = ext_dec.len() as i32 - ext_dec.tell() as i32
                > (n as i32 - 1) * (extra_bits + 3) + 1;
            let mut refine = vec![0i32; n];
            for r in refine.iter_mut().take(n - 1) {
                *r = ec_dec_refine(ext_dec, up, extra_bits, use_entropy);
            }
            let sign = if iy[n - 1] == 0 {
                ext_dec.decode_bits(1) != 0
            } else {
                iy[n - 1] < 0
            };
            for i in 0..n - 1 {
                iy[i] = iy[i] * up + refine[i];
            }
            iy[n - 1] = up * k as i32;
            for i in 0..n - 1 {
                iy[n - 1] -= iy[i].abs();
            }
            if sign {
                iy[n - 1] = -iy[n - 1];
            }
            ryy = iy.iter().map(|&v| (v as i64 * v as i64) as f32).sum();
        }
    }
    normalise_residual(iy, x, n, ryy, gain);
    exp_rotation(x, n, -1, b, k, spread);
    extract_collapse_mask(iy, n, b)
}

/// `cubic_synthesis()`: turn the integer codevector into a normalised
/// pyramid vector scaled by `gain`.
#[cfg(feature = "qext")]
fn cubic_synthesis(
    x: &mut [f32],
    iy: &[i32],
    n: usize,
    k: i32,
    face: usize,
    sign: bool,
    gain: f32,
) {
    let mut sum = 0f32;
    for i in 0..n {
        x[i] = ((1 + 2 * iy[i]) - k) as f32;
    }
    x[face] = if sign { -(k as f32) } else { k as f32 };
    for i in 0..n {
        sum += x[i] * x[i];
    }
    let mag = 1.0 / sum.sqrt();
    for v in x[..n].iter_mut() {
        *v *= mag * gain;
    }
}

/// `cubic_unquant()`: decode the cubic (pyramid face) refinement used at
/// very high rate in the QEXT layer.
#[cfg(feature = "qext")]
pub fn cubic_unquant(
    x: &mut [f32],
    n: usize,
    res: i32,
    b: usize,
    dec: &mut RangeDecoder,
    gain: f32,
) -> u32 {
    let mut iy = vec![0i32; n];
    let mut k = 1i32 << res;
    // Using odd K on transients avoids adding pre-echo.
    if b != 1 {
        k = 1.max(k - 1);
    }
    if k == 1 {
        x[..n].fill(0.0);
        return 0;
    }
    let face = dec.decode_uint(n as u32) as usize;
    let sign = dec.decode_bits(1) != 0;
    for i in 0..n {
        if i != face {
            iy[i] = dec.decode_bits(res as u32) as i32;
        }
    }
    iy[face] = 0;
    cubic_synthesis(x, &iy, n, k, face, sign, gain);
    (1u32 << b) - 1
}

/// Renormalise a vector to unit norm, scaled by `gain`.
pub fn renormalise_vector(x: &mut [f32], n: usize, gain: f32) {
    let e: f32 = 1e-15 + x[..n].iter().map(|&v| v * v).sum::<f32>();
    let g = (1.0 / e.sqrt()) * gain;
    for v in x[..n].iter_mut() {
        *v = g * *v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapse_mask() {
        let iy = [0, 0, 1, -1, 4, 8, -4, 4];
        assert_eq!(extract_collapse_mask(&iy, 8, 8), 252);
        let iy = [1, -2, 0, -2, 0, 2, 0, 0, 0, 1, 1, 0, 1, 1, -1, 0];
        assert_eq!(extract_collapse_mask(&iy, 16, 4), 15);
    }

    #[test]
    fn cos_norm2_endpoints() {
        assert!((cos_norm2(0.0) - 1.0).abs() < 1e-6);
        assert!(cos_norm2(1.0).abs() < 1e-6);
        assert!((cos_norm2(2.0) + 1.0).abs() < 1e-6);
        assert!((cos_norm2(0.5) - 0.7071).abs() < 1e-3);
    }

    #[test]
    fn rotation_preserves_energy() {
        let mut x: Vec<f32> = (0..32).map(|i| (i as f32 * 0.37).sin()).collect();
        let e0: f32 = x.iter().map(|v| v * v).sum();
        exp_rotation(&mut x, 32, 1, 4, 10, 2);
        exp_rotation(&mut x, 32, -1, 4, 10, 2);
        let e1: f32 = x.iter().map(|v| v * v).sum();
        assert!((e0 - e1).abs() < 1e-4, "{e0} {e1}");
    }
}
