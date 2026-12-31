//! Pulse-vector codebooks, spreading and the integer angle helpers.
#![allow(missing_docs)]

use std::sync::OnceLock;

use crate::range::RangeDecoder;

use super::tables::{COST_DATA, COST_INDEX};

// Codebook sizes are 32-bit at the range-decoder boundary, but cumulative
// counts used while unranking can be larger. Keep those counts exact well
// beyond the 32-bit domain instead of saturating them there.
const CAP: u128 = u128::MAX / 4;

fn inv_sqrt_table() -> &'static [f32; 16385] {
    static TABLE: OnceLock<[f32; 16385]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0.0f32; 16385];
        for (i, slot) in table.iter_mut().enumerate().skip(1) {
            *slot = 1.0f32 / (i as f32).sqrt();
        }
        table
    })
}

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
    let level_index = level
        .saturating_add(1)
        .clamp(0, COST_INDEX.len() as i32 - 1) as usize;
    let band_index = band.min(COST_INDEX[level_index].len() - 1);
    let raw = COST_INDEX[level_index][band_index];
    let start = if raw < 0 { 0 } else { raw as usize };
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
/// Largest dimension covered by the precomputed PVQ tables.
pub(crate) const PVQ_MAX_N: usize = 176;
/// Largest pulse count covered by the precomputed PVQ tables.
pub(crate) const PVQ_MAX_K: usize = 128;

struct PvqTables {
    /// `v[n * (PVQ_MAX_K + 1) + k]` = V(n, k), saturated at `u32::MAX`.
    v: Vec<u32>,
    /// `u[n * (PVQ_MAX_K + 1) + k]` = sum_{j=0..k} V(n, j), saturated at `u32::MAX`.
    u: Vec<u32>,
}

static PVQ_TABLES: OnceLock<PvqTables> = OnceLock::new();

#[inline]
fn tables() -> &'static PvqTables {
    PVQ_TABLES.get_or_init(|| {
        let stride = PVQ_MAX_K + 1;
        let mut v = vec![0u32; (PVQ_MAX_N + 1) * stride];
        let mut u = vec![0u32; (PVQ_MAX_N + 1) * stride];
        for n in 0..=PVQ_MAX_N {
            v[n * stride] = 1;
        }
        for n in 1..=PVQ_MAX_N {
            for k in 1..=PVQ_MAX_K {
                let value = finalize_v(
                    v[(n - 1) * stride + k] as u64
                        + v[n * stride + k - 1] as u64
                        + v[(n - 1) * stride + k - 1] as u64,
                );
                v[n * stride + k] = value;
            }
        }
        for n in 0..=PVQ_MAX_N {
            let mut sum = 0u64;
            for k in 0..=PVQ_MAX_K {
                sum = sum.saturating_add(v[n * stride + k] as u64);
                u[n * stride + k] = sum.min(u32::MAX as u64) as u32;
            }
        }
        PvqTables { v, u }
    })
}

#[inline]
fn finalize_v(value: u64) -> u32 {
    if value >= u32::MAX as u64 {
        u32::MAX
    } else {
        value as u32
    }
}

#[inline]
fn table_v(t: &PvqTables, n: usize, k: usize) -> u32 {
    t.v[n * (PVQ_MAX_K + 1) + k]
}

pub fn vector_count(n: usize, k: usize) -> u32 {
    vector_count_wide(n, k).min(u32::MAX as u128) as u32
}

pub fn vector_count_wide(n: usize, k: usize) -> u128 {
    if n <= PVQ_MAX_N && k <= PVQ_MAX_K {
        let t = tables();
        let value = table_v(t, n, k);
        if value < u32::MAX {
            return value as u128;
        }
    }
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

/// Decode one PVQ integer vector into `out` (which must have room for `n`
/// values). The returned vector has unit L1 norm `k`.
pub fn decode_vector_into(rd: &mut RangeDecoder, n: usize, k: usize, out: &mut [i32]) {
    let n = n.min(out.len());
    if n == 0 {
        return;
    }
    if k == 0 {
        out[..n].fill(0);
        return;
    }
    if n <= PVQ_MAX_N && k <= PVQ_MAX_K {
        let t = tables();
        // A saturated table entry means the exact codebook size is at least
        // u32::MAX; outside the 32-bit range-decoder domain the same capped
        // total is used, so no wide recomputation is needed here.
        let total = table_v(t, n, k);
        let index = rd.decode_uint(total);
        unrank_table(t, index, n, k, out);
        return;
    }
    let total = vector_count_wide(n, k).min(u32::MAX as u128) as u32;
    let index = rd.decode_uint(total) as u128;
    unrank_vector_into(index, n, k, out);
}

/// Decode one PVQ integer vector. The returned vector has unit L1 norm `k`.
pub fn decode_vector(rd: &mut RangeDecoder, n: usize, k: usize) -> Vec<i32> {
    let mut out = vec![0i32; n];
    decode_vector_into(rd, n, k, &mut out);
    out
}

/// Unrank a PVQ index into `out` (which must have room for `n` values).
pub fn unrank_vector_into(index: u128, n: usize, k: usize, out: &mut [i32]) {
    if n == 0 {
        return;
    }
    let n = n.min(out.len());
    if k == 0 {
        out[..n].fill(0);
        return;
    }
    if n > PVQ_MAX_N || k > PVQ_MAX_K || index >= u32::MAX as u128 {
        let y = unrank_vector_fallback(index, n, k);
        out[..n].copy_from_slice(&y);
        return;
    }
    let t = tables();
    unrank_table(t, index as u32, n, k, out);
}

fn unrank_table(t: &PvqTables, mut index: u32, n: usize, k: usize, out: &mut [i32]) {
    let stride = PVQ_MAX_K + 1;
    let u_ptr = t.u.as_ptr();
    let mut remaining = k;
    for pos in 0..n {
        if remaining == 0 {
            out[pos..n].fill(0);
            return;
        }
        if remaining == 1 {
            let len = n - pos;
            if (index as u64) < 2 * len as u64 {
                out[pos..n].fill(0);
                let idx = index as usize;
                if idx < len {
                    out[pos + idx] = 1;
                } else {
                    out[pos + (len - 1 - (idx - len))] = -1;
                }
                return;
            }
        }
        let r = n - 1 - pos;
        // n <= PVQ_MAX_N and remaining <= k <= PVQ_MAX_K, both checked above.
        let urow = unsafe { u_ptr.add(r * stride) };
        // U(r, remaining) = (V(r, remaining) + V(r+1, remaining)) / 2,
        // the number of non-negative vectors at this position.
        let half = unsafe { *urow.add(remaining) };
        let negative = index >= half;
        if negative {
            index -= half;
        }
        let first_m = usize::from(negative);
        let max_kk = remaining - first_m;
        let (chosen, chosen_below) = if r == 0 {
            (remaining, 0u32)
        } else if index < unsafe { *urow.add(max_kk) } {
            // For positive integers, remaining / (r + 1) <= 4 is exactly
            // remaining < 5 * (r + 1). The bounded table path cannot overflow.
            let kk = if remaining < 5 * (r + 1) {
                let mut kk = max_kk;
                while kk > 0 && index < unsafe { *urow.add(kk - 1) } {
                    kk -= 1;
                }
                kk
            } else {
                let mut lo = 0usize;
                let mut hi = max_kk;
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if index < unsafe { *urow.add(mid) } {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                lo
            };
            let below = if kk == 0 {
                0
            } else {
                unsafe { *urow.add(kk - 1) }
            };
            (remaining - kk, below)
        } else {
            // Corrupt index: keep the previous deterministic fallback.
            (remaining, 0)
        };
        index -= chosen_below;
        out[pos] = if negative {
            -(chosen as i32)
        } else {
            chosen as i32
        };
        remaining -= chosen;
    }
}

/// Unrank a PVQ index without touching a range decoder.
pub fn unrank_vector(index: u128, n: usize, k: usize) -> Vec<i32> {
    let mut out = vec![0i32; n];
    unrank_vector_into(index, n, k, &mut out);
    out
}

fn unrank_vector_fallback(mut index: u128, n: usize, k: usize) -> Vec<i32> {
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
        index = index.saturating_sub(chosen_below);
        y[pos] = if negative {
            -(chosen as i32)
        } else {
            chosen as i32
        };
        remaining_pulses -= chosen;
    }
    y
}

pub fn normalize_and_spread(y: &[i32], gain: f32, blocks: usize, spread: usize, out: &mut [f32]) {
    let k = y.iter().map(|&v| v.unsigned_abs() as usize).sum();
    normalize_and_spread_with_k(y, gain, blocks, spread, k, out);
}

#[inline]
fn pvq_spread_trig(n: usize, k: usize, spread: usize) -> (f32, f32) {
    const MAX_K: usize = 88;
    let factor = match spread {
        1 => 15.0,
        2 => 10.0,
        3 => 5.0,
        _ => return (1.0, 0.0),
    };
    if n <= PVQ_MAX_N && k < MAX_K {
        static TABLE: OnceLock<Box<[[f32; 2]]>> = OnceLock::new();
        let table = TABLE.get_or_init(|| {
            let mut table = vec![[0.0f32; 2]; 3 * (PVQ_MAX_N + 1) * MAX_K];
            for sp in 1..=3usize {
                let factor = match sp {
                    1 => 15.0,
                    2 => 10.0,
                    _ => 5.0,
                };
                for n in 1..=PVQ_MAX_N {
                    let nf = n as f32;
                    for k in 0..MAX_K {
                        if 2 * k >= n {
                            break;
                        }
                        let g = nf / (nf + factor * k as f32);
                        let angle = std::f32::consts::FRAC_PI_4 * g * g;
                        let slot = ((sp - 1) * (PVQ_MAX_N + 1) + n) * MAX_K + k;
                        table[slot] = [angle.cos(), angle.sin()];
                    }
                }
            }
            table.into_boxed_slice()
        });
        let slot = ((spread - 1) * (PVQ_MAX_N + 1) + n) * MAX_K + k;
        let entry = table[slot];
        return (entry[0], entry[1]);
    }
    let g = n as f32 / (n as f32 + factor * k as f32);
    let angle = std::f32::consts::FRAC_PI_4 * g * g;
    (angle.cos(), angle.sin())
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
    let mut energy = 0u64;
    for &v in y {
        energy += (v as i64 * v as i64) as u64;
    }
    let scale = if energy == 0 {
        0.0
    } else if energy <= 16384 {
        gain * inv_sqrt_table()[energy as usize]
    } else {
        gain / (energy as f32).sqrt()
    };
    crate::simd::pvq_scale(y, scale, out);

    if spread == 0 || 2 * k >= n {
        return;
    }
    let (c, s) = pvq_spread_trig(n, k, spread);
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
            crate::simd::pvq_rotate_pass(x, stride, s, c);
        }
        crate::simd::pvq_rotate_pass(x, 1, c, s);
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

fn window_cached() -> &'static [f32; 120] {
    static WINDOW: OnceLock<[f32; 120]> = OnceLock::new();
    WINDOW.get_or_init(|| {
        let mut w = [0.0f32; 120];
        for (n, v) in w.iter_mut().enumerate() {
            let x = std::f32::consts::PI * (n as f32 + 0.5) / 240.0;
            *v = (std::f32::consts::FRAC_PI_2 * x.sin() * x.sin()).sin();
        }
        w
    })
}

/// CELT overlap window values, computed once and cached.
pub fn window() -> [f32; 120] {
    *window_cached()
}

#[inline]
pub(crate) fn window_ref() -> &'static [f32; 120] {
    window_cached()
}

fn window_sq_cached() -> &'static [f32; 120] {
    static WINDOW_SQ: OnceLock<[f32; 120]> = OnceLock::new();
    WINDOW_SQ.get_or_init(|| {
        let w = window_cached();
        let mut sq = [0.0f32; 120];
        for i in 0..120 {
            sq[i] = w[i] * w[i];
        }
        sq
    })
}

#[inline]
pub(crate) fn window_sq_ref() -> &'static [f32; 120] {
    window_sq_cached()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_list_invalid_inputs_are_safe() {
        for &(level, band) in &[(-1, 0usize), (i32::MIN, 0), (i32::MAX, usize::MAX), (0, 21)] {
            let (list, q) = cost_list(level, band);
            assert_eq!(list.len(), q + 1);
        }
    }

    #[test]
    fn saturated_table_unrank_matches_fallback() {
        let mut state = 0x12345678u32;
        for &(n, k) in &[(120usize, 5usize), (100, 6), (176, 5)] {
            assert_eq!(table_v(tables(), n, k), u32::MAX);
            for _ in 0..4 {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let index = (state & 0x7fff_ffff) as u128;
                let mut got = vec![0i32; n];
                unrank_vector_into(index, n, k, &mut got);
                assert_eq!(
                    got,
                    unrank_vector_fallback(index, n, k),
                    "n={n} k={k} index={index}"
                );
            }
        }
    }
}
