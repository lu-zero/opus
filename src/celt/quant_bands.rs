//! Band energy decoding, denormalisation and anti-collapse.
//!
//! A port of the float path of `celt/quant_bands.c`.

use super::mode::{Mode, NB_EBANDS};
use super::tables;
use super::vq::renormalise_vector;
use crate::range::{CeltOnly, RangeDecoder};

const PRED_COEF: [f32; 4] = [
    29440.0 / 32768.0,
    26112.0 / 32768.0,
    21248.0 / 32768.0,
    16384.0 / 32768.0,
];
const BETA_COEF: [f32; 4] = [
    30147.0 / 32768.0,
    22282.0 / 32768.0,
    12124.0 / 32768.0,
    6554.0 / 32768.0,
];
const BETA_INTRA: f32 = 4915.0 / 32768.0;

pub const MAX_FINE_BITS: i32 = 8;

/// `celt_exp2()` in a float build without `FLOAT_APPROX`.
#[inline]
pub fn celt_exp2(x: f32) -> f32 {
    (0.6931471805599453094f64 * x as f64).exp() as f32
}

/// Decode the coarse energy of all bands.
///
/// `stride` is the number of bands per channel in `old_ebands` (`NB_EBANDS`
/// for the main CELT layer, `NB_QEXT_BANDS` for QEXT).
pub fn unquant_coarse_energy(
    start: usize,
    end: usize,
    old_ebands: &mut [f32],
    stride: usize,
    intra: bool,
    dec: &mut RangeDecoder,
    c: usize,
    lm: usize,
) {
    let prob_model = &tables::E_PROB_MODEL[lm][intra as usize];
    let (coef, beta) = if intra {
        (0.0, BETA_INTRA)
    } else {
        (PRED_COEF[lm], BETA_COEF[lm])
    };
    let budget = dec.len() as i32;
    let mut prev = [0f32; 2];

    for i in start..end {
        for ch in 0..c {
            let tell = dec.tell() as i32;
            let qi = if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                dec.decode_laplace(
                    (prob_model[pi] as usize) << 7,
                    (prob_model[pi + 1] as isize) << 6,
                ) as i32
            } else if budget - tell >= 2 {
                let qi = dec.decode_icdf_raw(&[2, 1, 0], 2) as i32;
                (qi >> 1) ^ -(qi & 1)
            } else if budget - tell >= 1 {
                -(dec.decode_logp(1) as i32)
            } else {
                -1
            };
            let q = qi as f32;
            let idx = i + ch * stride;
            old_ebands[idx] = old_ebands[idx].max(-9.0);
            let tmp = coef * old_ebands[idx] + prev[ch] + q;
            old_ebands[idx] = tmp;
            prev[ch] = prev[ch] + q - beta * q;
        }
    }
}

/// Decode the fine energy bits.
///
/// `stride` is the number of bands per channel in `old_ebands`.
pub fn unquant_fine_energy(
    start: usize,
    end: usize,
    old_ebands: &mut [f32],
    stride: usize,
    prev_quant: Option<&[i32]>,
    extra_quant: &[i32],
    dec: &mut RangeDecoder,
    c: usize,
) {
    for i in start..end {
        let extra = extra_quant[i];
        if extra <= 0 {
            continue;
        }
        if dec.tell() as i32 + c as i32 * extra > dec.len() as i32 {
            continue;
        }
        let prev = prev_quant.map(|p| p[i]).unwrap_or(0);
        for ch in 0..c {
            let q2 = dec.decode_bits(extra as u32) as i32;
            let mut offset = (q2 as f32 + 0.5) * (1 << (14 - extra)) as f32 * (1.0 / 16384.0) - 0.5;
            offset *= (1 << (14 - prev)) as f32 * (1.0 / 16384.0);
            old_ebands[i + ch * stride] += offset;
        }
    }
}

/// Decode the remaining fine energy bits.
pub fn unquant_energy_finalise(
    start: usize,
    end: usize,
    old_ebands: Option<&mut [f32; 2 * NB_EBANDS]>,
    fine_quant: &[i32],
    fine_priority: &[i32],
    bits_left: i32,
    dec: &mut RangeDecoder,
    c: usize,
) {
    let mut bits_left = bits_left;
    let mut old_ebands = old_ebands;
    for prio in 0..2 {
        for i in start..end {
            if bits_left < c as i32 {
                break;
            }
            if fine_quant[i] >= MAX_FINE_BITS || fine_priority[i] != prio {
                continue;
            }
            for ch in 0..c {
                let q2 = dec.decode_bits(1);
                let offset =
                    (q2 as f32 - 0.5) * (1 << (14 - fine_quant[i] - 1)) as f32 * (1.0 / 16384.0);
                if let Some(ref mut e) = old_ebands {
                    e[i + ch * NB_EBANDS] += offset;
                }
                bits_left -= 1;
            }
        }
    }
}

/// Convert the normalised coefficients to the MDCT spectrum.
///
/// `ebands` are the band edges of the mode: the CELT mode for the main
/// layer, the QEXT mode for the quality extension.
#[allow(clippy::too_many_arguments)]
pub fn denormalise_bands(
    ebands: &[i16],
    x: &[f32],
    freq: &mut [f32],
    band_log_e: &[f32],
    start: usize,
    end: usize,
    m: usize,
    downsample: usize,
    silence: bool,
) {
    let n = m * super::mode::SHORT_MDCT_SIZE;
    let mut bound = m * ebands[end] as usize;
    if downsample != 1 {
        bound = bound.min(n / downsample);
    }
    let (start, end) = if silence { (0, 0) } else { (start, end) };

    let mut f = 0usize;
    let mut xp = m * ebands[start] as usize;
    if start != 0 {
        for _ in 0..m * ebands[start] as usize {
            freq[f] = 0.0;
            f += 1;
        }
    } else {
        f += m * ebands[start] as usize;
    }
    for i in start..end {
        let band_end = m * ebands[i + 1] as usize;
        let lg = band_log_e[i] + tables::E_MEANS[i];
        let g = celt_exp2(lg.min(32.0));
        while f < band_end {
            freq[f] = x[xp] * g;
            f += 1;
            xp += 1;
        }
    }
    for v in &mut freq[bound..n] {
        *v = 0.0;
    }
}

/// Fill collapsed bands with noise (`anti_collapse()`), returning the updated
/// seed.
#[allow(clippy::too_many_arguments)]
pub fn anti_collapse(
    mode: &Mode,
    x: &mut [f32],
    collapse_masks: &[u8],
    lm: usize,
    c: usize,
    size: usize,
    start: usize,
    end: usize,
    log_e: &[f32],
    prev1log_e: &[f32],
    prev2log_e: &[f32],
    pulses: &[i32],
    mut seed: u32,
) -> u32 {
    for i in start..end {
        let n0 = mode.eb(i + 1) - mode.eb(i);
        let depth = ((1 + pulses[i]) as usize / n0) >> lm;
        let thresh = 0.5 * celt_exp2(-0.125 * depth as f32);
        let sqrt_1 = 1.0 / ((n0 << lm) as f32).sqrt();

        for ch in 0..c {
            let mut prev1 = prev1log_e[ch * NB_EBANDS + i];
            let mut prev2 = prev2log_e[ch * NB_EBANDS + i];
            if c == 1 {
                prev1 = prev1.max(prev1log_e[NB_EBANDS + i]);
                prev2 = prev2.max(prev2log_e[NB_EBANDS + i]);
            }
            let mut ediff = log_e[ch * NB_EBANDS + i] - prev1.min(prev2);
            ediff = ediff.max(0.0);

            // r needs to be multiplied by 2 or 2*sqrt(2) depending on LM
            // because short blocks don't have the same energy as long.
            let mut r = 2.0 * celt_exp2(-ediff);
            if lm == 3 {
                r *= 1.41421356;
            }
            r = thresh.min(r);
            r *= sqrt_1;

            let xoff = ch * size + (mode.eb(i) << lm);
            let mut renormalize = false;
            for k in 0..1 << lm {
                if collapse_masks[i * c + ch] & (1 << k) == 0 {
                    for j in 0..n0 {
                        seed = 1664525u32.wrapping_mul(seed).wrapping_add(1013904223);
                        x[xoff + (j << lm) + k] = if seed & 0x8000 != 0 { r } else { -r };
                    }
                    renormalize = true;
                }
            }
            if renormalize {
                renormalise_vector(&mut x[xoff..], n0 << lm, 1.0);
            }
        }
    }
    seed
}
