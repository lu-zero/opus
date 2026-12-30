//! Pulse-vector codebooks, spreading and the integer angle helpers.
#![allow(missing_docs)]

use crate::range::RangeDecoder;

use super::tables::{COST_DATA, COST_INDEX};

// Codebook sizes are 32-bit at the range-decoder boundary, but cumulative
// counts used while unranking can be larger. Keep those counts exact well
// beyond the 32-bit domain instead of saturating them there.
const CAP: u128 = u128::MAX / 4;

#[inline]
pub fn pulses(q: usize) -> usize {
    if q < 8 {
        q
    } else {
        (8 + (q % 8)) << (q / 8 - 1)
    }
}

/// Return `(Q, cost(0), cost(1), ...)` for a partition.
pub fn cost_list(level: i32, band: usize) -> (&'static [u8], usize) {
    let start = COST_INDEX[(level + 1) as usize][band] as usize;
    let q = COST_DATA[start] as usize;
    (&COST_DATA[start..=start + q], q)
}

#[inline]
pub fn pulse_cost(list: &[u8], q: usize) -> i32 {
    if q == 0 {
        0
    } else {
        list[q] as i32 + 1
    }
}

pub fn choose_pulse_index(list: &[u8], budget: i32) -> usize {
    let qmax = list.len() - 1;
    if qmax == 0 {
        return 0;
    }
    let mut hi = qmax;
    for q in 1..=qmax {
        if pulse_cost(list, q) >= budget {
            hi = q;
            break;
        }
    }
    let lo = hi - 1;
    if budget - pulse_cost(list, lo) <= pulse_cost(list, hi) - budget {
        lo
    } else {
        hi
    }
}

fn binom_capped(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut v = 1u128;
    for i in 1..=k {
        v = v.saturating_mul((n - k + i) as u128) / i as u128;
        if v >= CAP {
            return CAP;
        }
    }
    v
}

/// Number of signed integer vectors of length `n` with L1 norm `k`.
/// Values above the range-decoder domain saturate; all valid codebook sizes
/// are represented exactly.
pub fn vector_count(n: usize, k: usize) -> u32 {
    vector_count_wide(n, k).min(u32::MAX as u128) as u32
}

pub fn vector_count_wide(n: usize, k: usize) -> u128 {
    if k == 0 {
        return 1;
    }
    if n == 0 {
        return 0;
    }
    let mut sum = 0u128;
    for j in 1..=n.min(k) {
        let signs = if j >= 127 { CAP } else { 1u128 << j };
        let term = signs
            .saturating_mul(binom_capped(n, j))
            .saturating_mul(binom_capped(k - 1, j - 1))
            .min(CAP);
        sum = sum.saturating_add(term).min(CAP);
        if sum >= CAP {
            break;
        }
    }
    sum
}

/// Number of vectors with L1 norm at most `k`.
fn vector_count_at_most(n: usize, k: usize) -> u128 {
    if k == 0 {
        return 1;
    }
    if n == 0 {
        return 1;
    }
    let mut sum = 1u128;
    for j in 1..=n.min(k) {
        let signs = if j >= 127 { CAP } else { 1u128 << j };
        let term = signs
            .saturating_mul(binom_capped(n, j))
            .saturating_mul(binom_capped(k, j))
            .min(CAP);
        sum = sum.saturating_add(term).min(CAP);
        if sum >= CAP {
            break;
        }
    }
    sum
}

fn below(r: usize, k: usize, m: usize) -> u128 {
    if m >= k {
        0
    } else {
        vector_count_at_most(r, k - m - 1)
    }
}

/// Decode one PVQ integer vector. The returned vector has unit L1 norm `k`.
pub fn decode_vector(rd: &mut RangeDecoder, n: usize, k: usize) -> Vec<i32> {
    if n == 0 {
        return Vec::new();
    }
    if k == 0 {
        return vec![0; n];
    }
    let total = vector_count_wide(n, k);
    let index = if total > u32::MAX as u128 {
        // This is outside the usable codebook domain. Keep corrupt input
        // memory-safe and deterministic.
        rd.decode_uint(u32::MAX) as u128
    } else {
        rd.decode_uint(total as u32) as u128
    };
    unrank_vector(index, n, k)
}

/// Unrank a PVQ index without touching a range decoder.
pub fn unrank_vector(mut index: u128, n: usize, k: usize) -> Vec<i32> {
    if n == 0 {
        return Vec::new();
    }
    if k == 0 {
        return vec![0; n];
    }
    let mut y = vec![0i32; n];
    let mut remaining_pulses = k;

    for pos in 0..n {
        let r = n - 1 - pos;
        let v0 = vector_count_wide(r, remaining_pulses);
        let v1 = vector_count_wide(r + 1, remaining_pulses);
        let half = (v0 + v1) / 2;
        let negative = index >= half;
        if negative {
            index -= half;
        }

        let first_m = if negative { 1 } else { 0 };
        let mut chosen = remaining_pulses;
        let mut chosen_below = 0u128;
        for m in (first_m..=remaining_pulses).rev() {
            let b = below(r, remaining_pulses, m);
            let count = vector_count_wide(r, remaining_pulses - m);
            if index < b.saturating_add(count) {
                chosen = m;
                chosen_below = b;
                break;
            }
        }
        // A corrupt index can only reach here through an inconsistent range
        // decoder state. Selecting the largest magnitude keeps the L1 norm.
        index = index.saturating_sub(chosen_below);
        if negative {
            y[pos] = -(chosen as i32);
        } else {
            y[pos] = chosen as i32;
        }
        remaining_pulses -= chosen;
    }
    y
}

pub fn normalize_and_spread(y: &[i32], gain: f32, blocks: usize, spread: usize, out: &mut [f32]) {
    let k = y.iter().map(|&v| v.unsigned_abs() as usize).sum();
    normalize_and_spread_with_k(y, gain, blocks, spread, k, out);
}

pub fn normalize_and_spread_with_k(
    y: &[i32],
    gain: f32,
    blocks: usize,
    spread: usize,
    k: usize,
    out: &mut [f32],
) {
    let n = y.len();
    if n == 0 {
        return;
    }
    let energy: f32 = y.iter().map(|&v| (v as i64 * v as i64) as f32).sum();
    let scale = if energy > 0.0 {
        gain / energy.sqrt()
    } else {
        0.0
    };
    for j in 0..n {
        out[j] = y[j] as f32 * scale;
    }

    if spread == 0 || 2 * k >= n {
        return;
    }
    let factor = match spread {
        1 => 15.0,
        2 => 10.0,
        3 => 5.0,
        _ => return,
    };
    let g = n as f32 / (n as f32 + factor * k as f32);
    let angle = std::f32::consts::FRAC_PI_4 * g * g;
    let c = angle.cos();
    let s = angle.sin();
    let runs = blocks.min(n);
    let run_len = n / runs;
    if run_len == 0 {
        return;
    }

    let second_stride = if n >= 8 * runs {
        let mut stride = 1usize;
        while (stride * stride + stride) * runs + (runs >> 2) < n {
            stride += 1;
        }
        Some(stride)
    } else {
        None
    };

    for run in 0..runs {
        let base = run * run_len;
        let x = &mut out[base..base + run_len];
        if let Some(stride) = second_stride {
            rotate_pass(x, stride, s, c);
        }
        rotate_pass(x, 1, c, s);
    }
}

fn rotate_pass(x: &mut [f32], stride: usize, a: f32, b: f32) {
    let r = x.len();
    if stride == 0 || stride >= r {
        return;
    }
    for i in 0..r - stride {
        let u = x[i];
        let v = x[i + stride];
        x[i + stride] = a * v + b * u;
        x[i] = a * u - b * v;
    }
    if r > 2 * stride {
        let start = r - 2 * stride - 1;
        for i in (0..=start).rev() {
            let u = x[i];
            let v = x[i + stride];
            x[i + stride] = a * v + b * u;
            x[i] = a * u - b * v;
        }
    }
}

pub fn collapse_mask(y: &[i32], blocks: usize) -> u32 {
    let b = blocks.max(1).min(32);
    if b == 1 {
        return 1;
    }
    let run_len = y.len() / b;
    let mut mask = 0u32;
    for block in 0..b {
        let start = block * run_len;
        let end = if block + 1 == b {
            y.len()
        } else {
            start + run_len
        };
        if y[start..end].iter().any(|&v| v != 0) {
            mask |= 1 << block;
        }
    }
    mask
}

#[inline]
pub fn mulr(a: i32, b: i32) -> i32 {
    (a * b + 16384) >> 15
}

pub fn integer_cosine(x: i32) -> i32 {
    let z = (4096 + x * x) >> 13;
    1 + (32767 - z) + mulr(z, -7651 + mulr(z, 8277 + mulr(-626, z)))
}

#[inline]
fn log_poly(v: i32) -> i32 {
    mulr(v, mulr(v, -2597) + 7932)
}

pub fn integer_log_ratio(s: i32, c: i32) -> i32 {
    let ls = 32 - (s as u32).leading_zeros();
    let lc = 32 - (c as u32).leading_zeros();
    let sp = if ls == 0 { 0 } else { s << (15 - ls) };
    let cp = if lc == 0 { 0 } else { c << (15 - lc) };
    (ls as i32 - lc as i32) * 2048 + log_poly(sp) - log_poly(cp)
}

pub fn window() -> [f32; 120] {
    let mut w = [0.0f32; 120];
    for (n, v) in w.iter_mut().enumerate() {
        let x = std::f32::consts::PI * (n as f32 + 0.5) / 240.0;
        *v = (std::f32::consts::FRAC_PI_2 * x.sin() * x.sin()).sin();
    }
    w
}
