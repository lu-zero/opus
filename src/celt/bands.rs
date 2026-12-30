//! Band (PVQ) decoding for the CELT layer.
//!
//! A port of the decoder path of `celt/bands.c`.

use super::bitexact;
use super::mode::BandConfig;
use super::vq;
use crate::range::{CeltOnly, RangeDecoder};

const BITRES: i32 = 3;
const QTHETA_OFFSET: i32 = 4;
const QTHETA_OFFSET_TWOPHASE: i32 = 16;

/// State of the QEXT side stream while decoding a frame.
///
/// The base CELT layer runs with the QEXT range decoder and the extra pulse
/// allocation as its "extension"; the QEXT layer itself runs with a disabled
/// extension (a dummy decoder), which is what enables its cubic quantizer.
pub struct ExtState<'a, 'b> {
    /// Range decoder of the extension stream.
    pub dec: &'a mut RangeDecoder<'b>,
    /// Total number of bits in the extension stream.
    pub total_bits: i32,
    /// Extra pulses per band, as computed by the extra allocation.
    pub extra_pulses: &'a [i32],
    /// Per-band bit caps of the main layer (`NULL` in the QEXT layer).
    pub cap: Option<&'a [i32]>,
    /// Whether this is the QEXT layer itself (`cap == NULL` in C).
    #[cfg_attr(not(feature = "qext"), allow(dead_code))]
    pub extra_bands: bool,
    /// Whether the extension machinery is active at all.
    pub enabled: bool,
}

impl<'a, 'b> ExtState<'a, 'b> {
    /// An inert extension state: no side bits, no QEXT layer behaviour.
    #[cfg_attr(feature = "qext", allow(dead_code))]
    pub fn disabled(dec: &'a mut RangeDecoder<'b>) -> Self {
        ExtState {
            dec,
            total_bits: 0,
            extra_pulses: &[],
            cap: None,
            extra_bands: false,
            enabled: false,
        }
    }
}

const QN_EXP2: [i32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];

const BIT_INTERLEAVE: [u8; 16] = [0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3];
const BIT_DEINTERLEAVE: [u8; 16] = [
    0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F, 0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3, 0xFC, 0xFF,
];
const HADAMARD_ORDERY: [u8; 30] = [
    1, 0, 3, 0, 2, 1, 7, 0, 4, 3, 6, 1, 5, 2, 15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5,
];

/// Shared state for one band decode.
struct BandCtx {
    i: usize,
    intensity: usize,
    spread: usize,
    tf_change: i32,
    remaining_bits: i32,
    seed: u32,
    disable_inv: bool,
}

struct SplitCtx {
    inv: bool,
    imid: i32,
    iside: i32,
    delta: i32,
    itheta: usize,
    /// Theta in Q30, refined by the QEXT side stream when present.
    #[cfg_attr(not(feature = "qext"), allow(dead_code))]
    itheta_q30: i32,
    qalloc: usize,
}

#[inline]
fn lcg(seed: u32) -> u32 {
    1664525u32.wrapping_mul(seed).wrapping_add(1013904223)
}

#[inline]
fn haar1(x: &mut [f32], n0: usize, stride: usize) {
    let n0 = n0 >> 1;
    for i in 0..stride {
        for j in 0..n0 {
            let a = x[stride * 2 * j + i];
            let b = x[stride * (2 * j + 1) + i];
            x[stride * 2 * j + i] = 0.70710678 * (a + b);
            x[stride * (2 * j + 1) + i] = 0.70710678 * (a - b);
        }
    }
}

fn deinterleave_hadamard(
    x: &mut [f32],
    n0: usize,
    stride: usize,
    hadamard: bool,
    scratch: &mut [f32],
) {
    let n = n0 * stride;
    if hadamard {
        let ordery = &HADAMARD_ORDERY[stride - 2..];
        for i in 0..stride {
            for j in 0..n0 {
                scratch[ordery[i] as usize * n0 + j] = x[j * stride + i];
            }
        }
    } else {
        for i in 0..stride {
            for j in 0..n0 {
                scratch[i * n0 + j] = x[j * stride + i];
            }
        }
    }
    x[..n].copy_from_slice(&scratch[..n]);
}

fn interleave_hadamard(
    x: &mut [f32],
    n0: usize,
    stride: usize,
    hadamard: bool,
    scratch: &mut [f32],
) {
    let n = n0 * stride;
    if hadamard {
        let ordery = &HADAMARD_ORDERY[stride - 2..];
        for i in 0..stride {
            for j in 0..n0 {
                scratch[j * stride + i] = x[ordery[i] as usize * n0 + j];
            }
        }
    } else {
        for i in 0..stride {
            for j in 0..n0 {
                scratch[j * stride + i] = x[i * n0 + j];
            }
        }
    }
    x[..n].copy_from_slice(&scratch[..n]);
}

/// Compute the resolution for the split parameter theta (`compute_qn`).
fn compute_qn(n: usize, b: i32, offset: i32, pulse_cap: i32, stereo: bool) -> i32 {
    let mut n2 = (2 * n - 1) as i32;
    if stereo && n == 2 {
        n2 -= 1;
    }
    let mut qb = (b + n2 * offset) / n2;
    qb = qb.min(b - pulse_cap - (4 << BITRES));
    qb = qb.min(8 << BITRES);

    if qb < (1 << BITRES >> 1) {
        1
    } else {
        let qn = QN_EXP2[(qb & 0x7) as usize] >> (14 - (qb >> BITRES));
        (qn + 1) >> 1 << 1
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_theta(
    ctx: &mut BandCtx,
    dec: &mut RangeDecoder,
    band: usize,
    lm: i32,
    n: usize,
    b: &mut i32,
    blocks: usize,
    b0: usize,
    stereo: bool,
    fill: &mut u32,
    log_n: &[i16],
    ext: &mut ExtState<'_, '_>,
    ext_b: &mut i32,
) -> SplitCtx {
    #[cfg(not(feature = "qext"))]
    let _ = (&mut *ext, &mut *ext_b);
    let pulse_cap = log_n[band] as i32 + (lm << BITRES);
    let offset = (pulse_cap >> 1)
        - if stereo && n == 2 {
            QTHETA_OFFSET_TWOPHASE
        } else {
            QTHETA_OFFSET
        };

    let mut qn = compute_qn(n, *b, offset, pulse_cap, stereo);
    if stereo && ctx.i >= ctx.intensity {
        qn = 1;
    }

    let tell = dec.tell_frac();
    let mut itheta = 0usize;
    let mut itheta_q30 = 0i32;
    let mut inv = false;
    if qn != 1 {
        itheta = if stereo && n > 2 {
            dec.decode_step((qn >> 1) as usize)
        } else if stereo || b0 > 1 {
            dec.decode_uint((qn + 1) as u32) as usize
        } else {
            dec.decode_triangular(qn as usize)
        };
        itheta = itheta * 16384 / qn as usize;
        #[cfg(feature = "qext")]
        {
            *ext_b = (*ext_b).min(ext.total_bits - ext.dec.tell_frac() as i32);
            if *ext_b >= 2 * n as i32 * 8
                && ext.total_bits - ext.dec.tell_frac() as i32 - 1 > 2 << BITRES
            {
                let ext_tell = ext.dec.tell_frac() as i32;
                let ebits = 14.min(2.max(*ext_b / (((2 * n - 1) << BITRES) as i32)));
                itheta_q30 = ext.dec.decode_uint((1u32 << ebits) - 1) as i32;
                itheta_q30 -= (1 << (ebits - 1)) - 1;
                itheta_q30 = ((itheta as i32) << 16)
                    + ((itheta_q30 as i64 * (1 << 30)) / (qn as i64 * (((1 << ebits) - 1) as i64)))
                        as i32;
                itheta_q30 = itheta_q30.clamp(0, 1073741824);
                *ext_b -= ext.dec.tell_frac() as i32 - ext_tell;
            } else {
                itheta_q30 = (itheta as i32) << 16;
            }
        }
        #[cfg(not(feature = "qext"))]
        {
            itheta_q30 = (itheta as i32) << 16;
        }
    } else if stereo {
        if *b > 2 << BITRES && ctx.remaining_bits > 2 << BITRES {
            inv = dec.decode_logp(2);
        }
        if ctx.disable_inv {
            inv = false;
        }
        itheta = 0;
    }
    let qalloc = (dec.tell_frac() - tell) as usize;
    *b -= qalloc as i32;

    let (imid, iside, delta) = if itheta == 0 {
        *fill &= (1u32 << blocks) - 1;
        (32767, 0, -16384)
    } else if itheta == 16384 {
        *fill &= ((1u32 << blocks) - 1) << blocks;
        (0, 32767, 16384)
    } else {
        let imid = bitexact::cos(itheta as i16) as i32;
        let iside = bitexact::cos((16384 - itheta) as i16) as i32;
        let delta =
            bitexact::frac_mul16(((n - 1) << 7) as i16, bitexact::log2tan(iside, imid) as i16)
                as i32;
        (imid, iside, delta)
    };

    SplitCtx {
        inv,
        imid,
        iside,
        delta,
        itheta,
        itheta_q30,
        qalloc,
    }
}

/// Reallocate bits that a stereo half cannot use to the QEXT stream.
#[inline]
fn qext_extra(ext: &ExtState<'_, '_>, cap: Option<&[i32]>, ext_b: i32, bits: i32, i: usize) -> i32 {
    #[cfg(feature = "qext")]
    {
        if let Some(cap) = cap {
            if ext_b != 0 {
                let _ = ext;
                return 0.max((ext_b / 2).min(bits - cap[i] / 2));
            }
        }
    }
    let _ = (ext, cap, ext_b, bits, i);
    0
}

/// Mid/side gains for a theta split.
///
/// A QEXT build always uses the Q30 cosine approximation (like the
/// reference `ENABLE_QEXT` code); the plain build uses the bit-exact
/// integer cosines.
#[inline]
fn theta_gains(sctx: &SplitCtx) -> (f32, f32) {
    #[cfg(feature = "qext")]
    {
        let _ = (sctx.imid, sctx.iside);
        let theta = sctx.itheta_q30 as f32 * (1.0 / (1u64 << 30) as f32);
        (vq::cos_norm2(theta), vq::cos_norm2(1.0 - theta))
    }
    #[cfg(not(feature = "qext"))]
    {
        (sctx.imid as f32 / 32768.0, sctx.iside as f32 / 32768.0)
    }
}

/// `bits2pulses()`: number of pulses that fit in `bits`.
fn bits2pulses(cache: &[u8], bits: i32) -> i32 {
    let mut lo = 0usize;
    let mut hi = cache[0] as usize;
    let bits = bits - 1;
    for _ in 0..6 {
        let mid = (lo + hi + 1) >> 1;
        if cache[mid] as i32 >= bits {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let low_bits = bits - if lo == 0 { -1 } else { cache[lo] as i32 };
    let high_bits = cache[hi] as i32 - bits;
    if low_bits <= high_bits {
        lo as i32
    } else {
        hi as i32
    }
}

/// `pulses2bits()`: bits needed for `pulses` pulses.
fn pulses2bits(cache: &[u8], pulses: i32) -> i32 {
    if pulses == 0 {
        0
    } else {
        cache[pulses as usize] as i32 + 1
    }
}

fn quant_band_n1(
    ctx: &mut BandCtx,
    dec: &mut RangeDecoder,
    x: &mut [f32],
    mut y: Option<&mut [f32]>,
    lowband_out: Option<&mut [f32]>,
) -> u32 {
    let count = 1 + y.is_some() as usize;
    for c in 0..count {
        let mut sign = 0;
        if ctx.remaining_bits >= 1 << BITRES {
            sign = dec.decode_bits(1) as i32;
            ctx.remaining_bits -= 1 << BITRES;
        }
        let v = if sign != 0 { -1.0f32 } else { 1.0f32 };
        if c == 0 {
            x[0] = v;
        } else if let Some(y) = y.as_deref_mut() {
            y[0] = v;
        }
    }
    if let Some(out) = lowband_out {
        out[0] = x[0];
    }
    1
}

#[allow(clippy::too_many_arguments)]
fn quant_partition(
    ctx: &mut BandCtx,
    dec: &mut RangeDecoder,
    x: &mut [f32],
    n: usize,
    b: i32,
    blocks: usize,
    lowband: Option<&[f32]>,
    lm: i32,
    gain: f32,
    fill: u32,
    mode: &BandConfig<'_>,
    ext: &mut ExtState<'_, '_>,
    mut ext_b: i32,
) -> u32 {
    let cache =
        &mode.cache_bits[mode.cache_index[((lm + 1) as usize) * mode.nb_ebands + ctx.i] as usize..];

    if lm != -1 && b > cache[cache[0] as usize] as i32 + 12 && n > 2 {
        // Split the band in two.
        let n = n >> 1;
        let (x, y) = x.split_at_mut(n);
        let lm = lm - 1;
        let mut fill = fill;
        if blocks == 1 {
            fill = (fill & 1) | (fill << 1);
        }
        let b0 = blocks;
        let blocks = (blocks + 1) >> 1;
        let mut b = b;
        let sctx = compute_theta(
            ctx, dec, ctx.i, lm, n, &mut b, blocks, b0, false, &mut fill, mode.log_n, ext,
            &mut ext_b,
        );
        let mut delta = sctx.delta;
        let itheta = sctx.itheta;
        let qalloc = sctx.qalloc;
        let (mid, side) = theta_gains(&sctx);

        // Give more bits to low-energy MDCTs than they would otherwise
        // deserve.
        if b0 > 1 && (itheta & 0x3fff) != 0 {
            if itheta > 8192 {
                // Rough approximation for pre-echo masking.
                delta -= delta >> (4 - lm);
            } else {
                // Forward-masking slope of 1.5 dB per 10 ms.
                delta = 0.min(delta + ((n as i32) << BITRES >> (5 - lm)));
            }
        }
        let mut mbits = ((b - delta) / 2).max(0).min(b);
        let mut sbits = b - mbits;
        ctx.remaining_bits -= qalloc as i32;

        let next_lowband2 = lowband.map(|l| &l[n..]);

        let rebalance = ctx.remaining_bits;
        if mbits >= sbits {
            let mut cm = quant_partition(
                ctx,
                dec,
                x,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                gain * mid,
                fill,
                mode,
                ext,
                ext_b / 2,
            );
            let rebalance = mbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && itheta != 0 {
                sbits += rebalance - (3 << BITRES);
            }
            cm |= quant_partition(
                ctx,
                dec,
                y,
                n,
                sbits,
                blocks,
                next_lowband2,
                lm,
                gain * side,
                fill >> blocks,
                mode,
                ext,
                ext_b / 2,
            ) << (b0 >> 1);
            cm
        } else {
            let mut cm = quant_partition(
                ctx,
                dec,
                y,
                n,
                sbits,
                blocks,
                next_lowband2,
                lm,
                gain * side,
                fill >> blocks,
                mode,
                ext,
                ext_b / 2,
            ) << (b0 >> 1);
            let rebalance = sbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && itheta != 16384 {
                mbits += rebalance - (3 << BITRES);
            }
            cm |= quant_partition(
                ctx,
                dec,
                x,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                gain * mid,
                fill,
                mode,
                ext,
                ext_b / 2,
            );
            cm
        }
    } else {
        // No split: basic PVQ (or noise/folding) case.
        #[cfg(feature = "qext")]
        let mut extra_bits = 0;
        #[cfg(feature = "qext")]
        if ext.enabled {
            let n_i = n as i32;
            extra_bits = ext_b / (n_i - 1) >> BITRES;
            let ext_remaining_bits = ext.total_bits - ext.dec.tell_frac() as i32;
            if ext_remaining_bits < ((extra_bits + 1) * (n_i - 1) + n_i) << BITRES {
                extra_bits = (ext_remaining_bits - (n_i << BITRES)) / (n_i - 1) >> BITRES;
                extra_bits = (extra_bits - 1).max(0);
            }
            extra_bits = extra_bits.min(14);
        }
        let mut q = bits2pulses(cache, b);
        let mut curr_bits = pulses2bits(cache, q);
        ctx.remaining_bits -= curr_bits;

        // Ensure we can never bust the budget.
        while ctx.remaining_bits < 0 && q > 0 {
            ctx.remaining_bits += curr_bits;
            q -= 1;
            curr_bits = pulses2bits(cache, q);
            ctx.remaining_bits -= curr_bits;
        }

        if q != 0 {
            let k = if q < 8 {
                q as usize
            } else {
                ((8 + (q & 7)) << ((q >> 3) - 1)) as usize
            };
            #[cfg(feature = "qext")]
            {
                let ext_dec = if ext.enabled {
                    Some(&mut *ext.dec)
                } else {
                    None
                };
                return vq::alg_unquant_ext(
                    x, n, k, ctx.spread, blocks, dec, gain, ext_dec, extra_bits,
                );
            }
            #[cfg(not(feature = "qext"))]
            vq::alg_unquant(x, n, k, ctx.spread, blocks, dec, gain)
        } else {
            #[cfg(feature = "qext")]
            if ext_b > (2 * n as i32) << BITRES {
                let n_i = n as i32;
                let mut extra_bits = ext_b / (n_i - 1) >> BITRES;
                let ext_remaining_bits = ext.total_bits - ext.dec.tell_frac() as i32;
                if ext_remaining_bits < ((extra_bits + 1) * (n_i - 1) + n_i) << BITRES {
                    extra_bits = (ext_remaining_bits - (n_i << BITRES)) / (n_i - 1) >> BITRES;
                    extra_bits = (extra_bits - 1).max(0);
                }
                extra_bits = extra_bits.min(14);
                return vq::cubic_unquant(x, n, extra_bits, blocks, &mut *ext.dec, gain);
            }
            let cm_mask = (1u32 << blocks) - 1;
            let fill = fill & cm_mask;
            if fill == 0 {
                x[..n].fill(0.0);
                0
            } else {
                let cm = if let Some(lowband) = lowband {
                    for j in 0..n {
                        ctx.seed = lcg(ctx.seed);
                        // About 48 dB below the "normal" folding level.
                        let tmp = if ctx.seed & 0x8000 != 0 {
                            1.0 / 256.0
                        } else {
                            -1.0 / 256.0
                        };
                        x[j] = lowband[j] + tmp;
                    }
                    fill
                } else {
                    for v in x[..n].iter_mut() {
                        ctx.seed = lcg(ctx.seed);
                        *v = (ctx.seed as i32 >> 20) as f32;
                    }
                    cm_mask
                };
                vq::renormalise_vector(x, n, gain);
                cm
            }
        }
    }
}

/// Cubic (pyramid face) quantization used by the QEXT layer at very high
/// rate (`cubic_quant_partition`, decoder path).
#[cfg(feature = "qext")]
#[allow(clippy::too_many_arguments)]
fn cubic_quant_partition(
    ctx: &mut BandCtx,
    dec: &mut RangeDecoder,
    x: &mut [f32],
    n0: usize,
    b: i32,
    blocks: usize,
    lm: i32,
    gain: f32,
    log_n: &[i16],
) -> u32 {
    assert!(lm >= 0);
    ctx.remaining_bits = ((dec.len() as i32) << BITRES) - dec.tell_frac() as i32;
    let mut b = b.min(ctx.remaining_bits);
    // As long as we have at least two bits of depth, split all the way to
    // LM=0 (not -1 like PVQ).
    if lm == 0 || b <= (2 * n0 as i32) << BITRES {
        b = (b + (((n0 - 1) as i32) << BITRES) / 2).min(ctx.remaining_bits);
        // Resolution left after taking into account coding the cube face.
        let mut res = (b - (1 << BITRES) - log_n[ctx.i] as i32 - (lm << BITRES) - 1)
            / (n0 as i32 - 1)
            >> BITRES;
        res = res.clamp(0, 14);
        let ret = vq::cubic_unquant(x, n0, res, blocks, dec, gain);
        ctx.remaining_bits = ((dec.len() as i32) << BITRES) - dec.tell_frac() as i32;
        ret
    } else {
        let n = n0 >> 1;
        let (xx, yy) = x.split_at_mut(n);
        let lm = lm - 1;
        let blocks = (blocks + 1) >> 1;
        let theta_res = 16.min((b >> BITRES) / (n0 as i32 - 1) + 1);
        let qtheta = dec.decode_uint((1u32 << theta_res) + 1) as i32;
        let itheta_q30 = qtheta << (30 - theta_res);
        b -= theta_res << BITRES;
        let delta = (n0 as i32 - 1) * 23 * ((itheta_q30 >> 16) - 8192) >> (17 - BITRES);
        let theta = itheta_q30 as f32 * (1.0 / (1u64 << 30) as f32);
        let g1 = vq::cos_norm2(theta);
        let g2 = vq::cos_norm2(1.0 - theta);
        let (b1, b2) = if itheta_q30 == 0 {
            (b, 0)
        } else if itheta_q30 == 1073741824 {
            (0, b)
        } else {
            let b1 = b.min(0.max((b - delta) / 2));
            (b1, b - b1)
        };
        let mut cm = cubic_quant_partition(ctx, dec, xx, n, b1, blocks, lm, gain * g1, log_n);
        cm |= cubic_quant_partition(ctx, dec, yy, n, b2, blocks, lm, gain * g2, log_n);
        cm
    }
}

#[allow(clippy::too_many_arguments)]
fn quant_band(
    ctx: &mut BandCtx,
    dec: &mut RangeDecoder,
    x: &mut [f32],
    n0: usize,
    b: i32,
    mut blocks: usize,
    lowband: Option<&mut [f32]>,
    lm: i32,
    lowband_out: Option<&mut [f32]>,
    gain: f32,
    lowband_scratch: Option<&mut [f32]>,
    mut fill: u32,
    mode: &BandConfig<'_>,
    scratch: &mut [f32],
    ext: &mut ExtState<'_, '_>,
    ext_b: i32,
) -> u32 {
    let n = n0;
    let mut n_b = n / blocks;
    let mut b0 = blocks;
    let mut time_divide = 0usize;
    let mut recombine = 0usize;
    let long_blocks = b0 == 1;
    let mut tf_change = ctx.tf_change;

    if n == 1 {
        return quant_band_n1(ctx, dec, x, None, lowband_out);
    }

    if tf_change > 0 {
        recombine = tf_change as usize;
    }

    // Band recombining to increase frequency resolution.
    let needs_copy = recombine != 0 || ((n_b & 1) == 0 && tf_change < 0) || b0 > 1;
    let mut scratch_guard = lowband_scratch;
    let mut lowband = lowband;
    let mut lowband: Option<&mut [f32]> = if needs_copy {
        match (lowband.take(), scratch_guard.as_deref_mut()) {
            (Some(lb), Some(sc)) => {
                sc[..n].copy_from_slice(lb);
                Some(sc)
            }
            (lb, _) => lb,
        }
    } else {
        lowband
    };

    for k in 0..recombine {
        if let Some(lb) = lowband.as_deref_mut() {
            haar1(lb, n >> k, 1 << k);
        }
        fill = BIT_INTERLEAVE[(fill & 0xF) as usize] as u32
            | (BIT_INTERLEAVE[(fill >> 4) as usize] as u32) << 2;
    }
    blocks >>= recombine;
    n_b <<= recombine;

    // Increasing the time resolution.
    while (n_b & 1) == 0 && tf_change < 0 {
        if let Some(lb) = lowband.as_deref_mut() {
            haar1(lb, n_b, blocks);
        }
        fill |= fill << blocks;
        blocks <<= 1;
        n_b >>= 1;
        time_divide += 1;
        tf_change += 1;
    }
    b0 = blocks;
    let n_b0 = n_b;

    // Reorganize the samples in time order instead of frequency order.
    if b0 > 1 {
        if let Some(lb) = lowband.as_deref_mut() {
            deinterleave_hadamard(lb, n_b >> recombine, b0 << recombine, long_blocks, scratch);
        }
    }

    #[cfg(feature = "qext")]
    let cubic_path =
        ext.extra_bands && b > ((3 * n as i32) << BITRES) + (mode.log_n[ctx.i] as i32 + 8 + 8 * lm);
    #[cfg(feature = "qext")]
    let mut cm = if cubic_path {
        cubic_quant_partition(ctx, dec, x, n, b, blocks, lm, gain, mode.log_n)
    } else {
        quant_partition(
            ctx,
            dec,
            x,
            n,
            b,
            blocks,
            lowband.as_deref(),
            lm,
            gain,
            fill,
            mode,
            ext,
            ext_b,
        )
    };
    #[cfg(not(feature = "qext"))]
    let mut cm = quant_partition(
        ctx,
        dec,
        x,
        n,
        b,
        blocks,
        lowband.as_deref(),
        lm,
        gain,
        fill,
        mode,
        ext,
        ext_b,
    );
    let _ = ext_b;

    // Undo the sample reorganization going from time order to frequency order.
    if b0 > 1 {
        interleave_hadamard(x, n_b >> recombine, b0 << recombine, long_blocks, scratch);
    }

    // Undo time-freq changes that we did earlier.
    n_b = n_b0;
    blocks = b0;
    for _ in 0..time_divide {
        blocks >>= 1;
        n_b <<= 1;
        cm |= cm >> blocks;
        haar1(x, n_b, blocks);
    }

    for k in 0..recombine {
        cm = BIT_DEINTERLEAVE[(cm & 0xf) as usize] as u32;
        haar1(x, n0 >> k, 1 << k);
    }
    blocks <<= recombine;

    // Scale output for later folding.
    if let Some(out) = lowband_out {
        let n = (n0 as f32).sqrt();
        for j in 0..n0 {
            out[j] = n * x[j];
        }
    }

    cm & ((1u32 << blocks) - 1)
}

#[allow(clippy::too_many_arguments)]
fn quant_band_stereo(
    ctx: &mut BandCtx,
    dec: &mut RangeDecoder,
    x: &mut [f32],
    y: &mut [f32],
    n: usize,
    b: i32,
    blocks: usize,
    lowband: Option<&mut [f32]>,
    lm: i32,
    lowband_out: Option<&mut [f32]>,
    lowband_scratch: Option<&mut [f32]>,
    fill: u32,
    mode: &BandConfig<'_>,
    scratch: &mut [f32],
    ext: &mut ExtState<'_, '_>,
    mut ext_b: i32,
    cap: Option<&[i32]>,
) -> u32 {
    if n == 1 {
        return quant_band_n1(ctx, dec, x, Some(y), lowband_out);
    }

    let orig_fill = fill;
    let mut fill = fill;
    let mut b = b;
    let sctx = compute_theta(
        ctx, dec, ctx.i, lm, n, &mut b, blocks, blocks, true, &mut fill, mode.log_n, ext,
        &mut ext_b,
    );
    let inv = sctx.inv;
    let delta = sctx.delta;
    let itheta = sctx.itheta;
    let qalloc = sctx.qalloc;
    let (mid, side) = theta_gains(&sctx);

    if n == 2 {
        // Special case: mid and side are orthogonal, so the side only needs
        // one bit.
        let mut mbits = b;
        let mut sbits = 0;
        if itheta != 0 && itheta != 16384 {
            sbits = 1 << BITRES;
        }
        mbits -= sbits;
        let c = itheta > 8192;
        ctx.remaining_bits -= qalloc as i32 + sbits;

        let sign;
        if sbits != 0 {
            sign = 1 - 2 * dec.decode_bits(1) as i32;
        } else {
            sign = 1;
        }

        let cm = if c {
            let cm = quant_band(
                ctx,
                dec,
                y,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                lowband_out,
                1.0,
                lowband_scratch,
                orig_fill,
                mode,
                scratch,
                ext,
                ext_b,
            );
            let x2_0 = y[0];
            let x2_1 = y[1];
            x[0] = -(sign as f32) * x2_1;
            x[1] = (sign as f32) * x2_0;
            cm
        } else {
            let cm = quant_band(
                ctx,
                dec,
                x,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                lowband_out,
                1.0,
                lowband_scratch,
                orig_fill,
                mode,
                scratch,
                ext,
                ext_b,
            );
            let x2_0 = x[0];
            let x2_1 = x[1];
            y[0] = -(sign as f32) * x2_1;
            y[1] = (sign as f32) * x2_0;
            cm
        };

        // Undo mid/side scaling and merge.
        x[0] *= mid;
        x[1] *= mid;
        y[0] *= side;
        y[1] *= side;
        let tmp = x[0];
        x[0] = tmp - y[0];
        y[0] = tmp + y[0];
        let tmp = x[1];
        x[1] = tmp - y[1];
        y[1] = tmp + y[1];
        if inv {
            for v in y[..n].iter_mut() {
                *v = -*v;
            }
        }
        cm
    } else {
        let mut mbits = ((b - delta) / 2).max(0).min(b);
        let mut sbits = b - mbits;
        ctx.remaining_bits -= qalloc as i32;

        let rebalance = ctx.remaining_bits;
        let cm = if mbits >= sbits {
            let qext_extra = qext_extra(ext, cap, ext_b, mbits, ctx.i);
            let mut cm = quant_band(
                ctx,
                dec,
                x,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                lowband_out,
                1.0,
                lowband_scratch,
                fill,
                mode,
                scratch,
                ext,
                ext_b / 2 + qext_extra,
            );
            let rebalance = mbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && itheta != 0 {
                sbits += rebalance - (3 << BITRES);
            }
            #[cfg(feature = "qext")]
            if ext.extra_bands {
                sbits = sbits.min(ctx.remaining_bits);
            }
            cm |= quant_band(
                ctx,
                dec,
                y,
                n,
                sbits,
                blocks,
                None,
                lm,
                None,
                side,
                None,
                fill >> blocks,
                mode,
                scratch,
                ext,
                ext_b / 2 - qext_extra,
            );
            cm
        } else {
            let qext_extra = qext_extra(ext, cap, ext_b, sbits, ctx.i);
            let mut cm = quant_band(
                ctx,
                dec,
                y,
                n,
                sbits,
                blocks,
                None,
                lm,
                None,
                side,
                None,
                fill >> blocks,
                mode,
                scratch,
                ext,
                ext_b / 2 + qext_extra,
            );
            let rebalance = sbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && itheta != 16384 {
                mbits += rebalance - (3 << BITRES);
            }
            #[cfg(feature = "qext")]
            if ext.extra_bands {
                mbits = mbits.min(ctx.remaining_bits);
            }
            cm |= quant_band(
                ctx,
                dec,
                x,
                n,
                mbits,
                blocks,
                lowband,
                lm,
                lowband_out,
                1.0,
                lowband_scratch,
                fill,
                mode,
                scratch,
                ext,
                ext_b / 2 - qext_extra,
            );
            cm
        };

        stereo_merge(x, y, mid, n);
        if inv {
            for v in y[..n].iter_mut() {
                *v = -*v;
            }
        }
        cm
    }
}

fn stereo_merge(x: &mut [f32], y: &mut [f32], mid: f32, n: usize) {
    let mut xp = 0f32;
    let mut side = 0f32;
    for j in 0..n {
        xp += x[j] * y[j];
        side += y[j] * y[j];
    }
    xp *= mid;

    let el = mid * mid + side - 2.0 * xp;
    let er = mid * mid + side + 2.0 * xp;
    if er < 6e-4 || el < 6e-4 {
        y[..n].copy_from_slice(&x[..n]);
        return;
    }

    let lgain = 1.0 / el.sqrt();
    let rgain = 1.0 / er.sqrt();
    for j in 0..n {
        let l = mid * x[j];
        let r = y[j];
        x[j] = lgain * (l - r);
        y[j] = rgain * (l + r);
    }
}

#[allow(clippy::too_many_arguments)]
fn special_hybrid_folding(
    norm: &mut [f32],
    norm2: &mut [f32],
    start: usize,
    m: usize,
    dual_stereo: bool,
    ebands: &[i16],
) {
    let n1 = m * (ebands[start + 1] - ebands[start]) as usize;
    let n2 = m * (ebands[start + 2] - ebands[start + 1]) as usize;
    norm.copy_within(2 * n1 - n2..n1, n1);
    if dual_stereo {
        norm2.copy_within(2 * n1 - n2..n1, n1);
    }
}

/// Decode all bands (`quant_all_bands`, decoder path).
#[allow(clippy::too_many_arguments)]
pub fn quant_all_bands(
    dec: &mut RangeDecoder,
    mode: &BandConfig<'_>,
    start: usize,
    end: usize,
    x: &mut [f32],
    mut y: Option<&mut [f32]>,
    collapse_masks: &mut [u8],
    pulses: &[i32],
    short_blocks: usize,
    spread: usize,
    mut dual_stereo: bool,
    intensity: usize,
    tf_res: &[i32],
    total_bits: i32,
    mut balance: i32,
    lm: usize,
    coded_bands: usize,
    seed: &mut u32,
    disable_inv: bool,
    ext: &mut ExtState<'_, '_>,
) {
    let c = if y.is_some() { 2 } else { 1 };
    let m = 1usize << lm;
    let b_blocks = if short_blocks != 0 { m } else { 1 };
    let nb_ebands = mode.nb_ebands;
    let norm_offset = m * mode.eb(start);
    let norm_len = m * mode.eb(nb_ebands - 1) - norm_offset;

    let mut norm = vec![0f32; norm_len];
    let mut norm2 = vec![0f32; norm_len];
    let mut lowband_scratch = vec![0f32; 176];
    let mut scratch = vec![0f32; 176];
    let mut lowband_buf = [0f32; 176];
    let mut out_buf = [0f32; 176];

    let mut ctx = BandCtx {
        i: 0,
        intensity,
        spread,
        tf_change: 0,
        remaining_bits: 0,
        seed: *seed,
        disable_inv,
    };

    let mut lowband_offset = 0usize;
    let mut update_lowband = true;
    let mut ext_balance = 0i32;
    let mut ext_tell = 0i32;

    for i in start..end {
        let last = i == end - 1;
        let band_offset = m * mode.eb(i);
        let band_size = m * (mode.eb(i + 1) - mode.eb(i));
        let tell = dec.tell_frac() as i32;
        if i != start {
            balance -= tell;
        }
        ctx.remaining_bits = total_bits - tell - 1;
        ctx.i = i;

        let ext_b = if ext.enabled {
            if i != start {
                ext_balance += ext.extra_pulses[i - 1] + ext_tell;
            }
            ext_tell = ext.dec.tell_frac() as i32;
            if i != start {
                ext_balance -= ext_tell;
            }
            if i <= coded_bands - 1 {
                let ext_curr_balance = ext_balance / 3i32.min((coded_bands - i) as i32);
                ((ext.total_bits - ext_tell).min(ext.extra_pulses[i] + ext_curr_balance))
                    .max(0)
                    .min(16383)
            } else {
                0
            }
        } else {
            0
        };

        let b = if i <= coded_bands - 1 {
            let curr_balance = balance / 3i32.min((coded_bands - i) as i32);
            (ctx.remaining_bits + 1)
                .min(pulses[i] + curr_balance)
                .max(0)
                .min(16383)
        } else {
            0
        };

        if (band_offset as isize - band_size as isize) >= (m * mode.eb(start)) as isize
            || i == start + 1
        {
            if update_lowband || lowband_offset == 0 {
                lowband_offset = i;
            }
        }
        if i == start + 1 {
            special_hybrid_folding(&mut norm, &mut norm2, start, m, dual_stereo, mode.ebands);
        }

        ctx.tf_change = tf_res[i];

        // How many bands to fold from, and which bands.
        let mut x_cm;
        let mut y_cm;
        let mut effective_lowband: Option<usize> = None;
        if lowband_offset != 0
            && (spread != crate::celt::SPREAD_AGGRESSIVE || b_blocks > 1 || ctx.tf_change < 0)
        {
            let eff = (m * mode.eb(lowband_offset)).saturating_sub(norm_offset + band_size);
            effective_lowband = Some(eff);
            let mut fold_start = lowband_offset;
            loop {
                fold_start -= 1;
                if m * mode.eb(fold_start) <= eff + norm_offset {
                    break;
                }
            }
            let mut fold_end = lowband_offset - 1;
            loop {
                fold_end += 1;
                if !(fold_end < i && m * mode.eb(fold_end) < eff + norm_offset + band_size) {
                    break;
                }
            }
            x_cm = 0;
            y_cm = 0;
            for fold_i in fold_start..fold_end {
                x_cm |= collapse_masks[fold_i * c] as u32;
                y_cm |= collapse_masks[fold_i * c + c - 1] as u32;
            }
        } else {
            x_cm = (1u32 << b_blocks) - 1;
            y_cm = x_cm;
        }

        let nbo = band_offset - norm_offset;
        if dual_stereo && i == intensity {
            // Switch off dual stereo to do intensity.
            dual_stereo = false;
            for j in 0..nbo {
                norm[j] = 0.5 * (norm[j] + norm2[j]);
            }
        }

        // Bands past the effective bandwidth are decoded into the folding
        // scratch buffer, as in the reference.
        let use_norm = i >= mode.eff_ebands;
        let has_out = !last;
        let mut lowband_scratch_opt: Option<&mut [f32]> = if use_norm {
            None
        } else {
            Some(&mut lowband_scratch[..])
        };

        if dual_stereo {
            let lowband_mid = effective_lowband.map(|off| {
                lowband_buf[..band_size].copy_from_slice(&norm[off..off + band_size]);
                &mut lowband_buf[..band_size]
            });
            let lowband_mid_out = if has_out {
                Some(&mut out_buf[..band_size])
            } else {
                None
            };
            let xslice: &mut [f32] = if use_norm {
                &mut norm[..band_size]
            } else {
                &mut x[band_offset..]
            };
            x_cm = quant_band(
                &mut ctx,
                dec,
                xslice,
                band_size,
                b / 2,
                b_blocks,
                lowband_mid,
                lm as i32,
                lowband_mid_out,
                1.0,
                lowband_scratch_opt.as_deref_mut(),
                x_cm,
                mode,
                &mut scratch,
                ext,
                ext_b / 2,
            );
            if has_out {
                norm[nbo..nbo + band_size].copy_from_slice(&out_buf[..band_size]);
            }

            let lowband_side = effective_lowband.map(|off| {
                lowband_buf[..band_size].copy_from_slice(&norm2[off..off + band_size]);
                &mut lowband_buf[..band_size]
            });
            let lowband_side_out = if has_out {
                Some(&mut out_buf[..band_size])
            } else {
                None
            };
            let yslice: &mut [f32] = if use_norm {
                &mut norm2[..band_size]
            } else {
                &mut y.as_deref_mut().unwrap()[band_offset..]
            };
            y_cm = quant_band(
                &mut ctx,
                dec,
                yslice,
                band_size,
                b / 2,
                b_blocks,
                lowband_side,
                lm as i32,
                lowband_side_out,
                1.0,
                lowband_scratch_opt.as_deref_mut(),
                y_cm,
                mode,
                &mut scratch,
                ext,
                ext_b / 2,
            );
            if has_out {
                norm2[nbo..nbo + band_size].copy_from_slice(&out_buf[..band_size]);
            }
        } else if y.is_some() {
            let lowband_mid = effective_lowband.map(|off| {
                lowband_buf[..band_size].copy_from_slice(&norm[off..off + band_size]);
                &mut lowband_buf[..band_size]
            });
            let lowband_mid_out = if has_out {
                Some(&mut out_buf[..band_size])
            } else {
                None
            };
            let xslice: &mut [f32] = if use_norm {
                &mut norm[..band_size]
            } else {
                &mut x[band_offset..]
            };
            let yslice: &mut [f32] = if use_norm {
                &mut norm2[..band_size]
            } else {
                &mut y.as_deref_mut().unwrap()[band_offset..]
            };
            x_cm = quant_band_stereo(
                &mut ctx,
                dec,
                xslice,
                yslice,
                band_size,
                b,
                b_blocks,
                lowband_mid,
                lm as i32,
                lowband_mid_out,
                lowband_scratch_opt,
                x_cm | y_cm,
                mode,
                &mut scratch,
                ext,
                ext_b,
                ext.cap,
            );
            y_cm = x_cm;
            if has_out {
                norm[nbo..nbo + band_size].copy_from_slice(&out_buf[..band_size]);
            }
        } else {
            let lowband_mid = effective_lowband.map(|off| {
                lowband_buf[..band_size].copy_from_slice(&norm[off..off + band_size]);
                &mut lowband_buf[..band_size]
            });
            let lowband_mid_out = if has_out {
                Some(&mut out_buf[..band_size])
            } else {
                None
            };
            let xslice: &mut [f32] = if use_norm {
                &mut norm[..band_size]
            } else {
                &mut x[band_offset..]
            };
            x_cm = quant_band(
                &mut ctx,
                dec,
                xslice,
                band_size,
                b,
                b_blocks,
                lowband_mid,
                lm as i32,
                lowband_mid_out,
                1.0,
                lowband_scratch_opt.as_deref_mut(),
                x_cm | y_cm,
                mode,
                &mut scratch,
                ext,
                ext_b,
            );
            y_cm = x_cm;
            if has_out {
                norm[nbo..nbo + band_size].copy_from_slice(&out_buf[..band_size]);
            }
        }

        collapse_masks[i * c] = x_cm as u8;
        collapse_masks[i * c + c - 1] = y_cm as u8;
        balance += pulses[i] + tell;

        // Update the folding position only as long as we have 1 bit/sample
        // depth.
        update_lowband = b > (band_size << BITRES) as i32;
    }

    *seed = ctx.seed;
}
