//! Exact CELT bit allocation (`celt/04-allocation.md`).

use crate::range::RangeDecoder;

use super::tables::{ALLOC, CAPS, INTENSITY_COST};

#[derive(Clone, Debug)]
pub struct Allocation {
    pub pulse_bits: [i32; 21],
    pub fine: [i32; 21],
    pub priority: [bool; 21],
    pub coded: usize,
    pub intensity: usize,
    pub dual: bool,
    pub balance: i32,
    pub caps: [i32; 21],
}

#[allow(clippy::too_many_arguments)]
pub fn allocate(
    rd: &mut RangeDecoder,
    len_bytes: usize,
    lm: usize,
    channels: usize,
    start: usize,
    end: usize,
    transient: bool,
) -> (Allocation, i32, bool) {
    let m = 1usize << lm;
    let c = channels as i32;
    let total = 64 * len_bytes as i32;
    let mut room = total;
    let mut first = 6i32;
    let mut t = rd.tell_frac() as i32;
    let mut boosts = [0i32; 21];
    let mut caps = [0i32; 21];
    let mut ns = [0i32; 21];
    let mut ws = [0i32; 21];

    for i in start..end {
        let w = (super::tables::BAND_EDGES[i + 1] - super::tables::BAND_EDGES[i]) as i32;
        let n = w * m as i32;
        ws[i] = w;
        ns[i] = n;
        caps[i] = ((CAPS[lm][channels - 1][i] + 64) * c * n) >> 2;
        let step = (8 * c * n).min((c * n).max(48));
        let mut cost = first;
        while t + 8 * cost < room && boosts[i] < caps[i] {
            let bit = rd.decode_bit(cost as u32) != 0;
            t = rd.tell_frac() as i32;
            if !bit {
                break;
            }
            boosts[i] += step;
            room -= step;
            cost = 1;
        }
        if boosts[i] > 0 {
            first = (first - 1).max(2);
        }
    }
    let trim = if t + 48 <= room {
        rd.decode_icdf_u8(&[126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0], 7) as i32
    } else {
        5
    };

    let mut bits = total - rd.tell_frac() as i32 - 1;
    let reserve_anti = transient && lm >= 2 && bits >= 8 * (lm as i32 + 2);
    if reserve_anti {
        bits -= 8;
    }
    let total8 = total - if reserve_anti { 8 } else { 0 };

    let mut big_t = bits.max(0);
    let skip_rsv = if big_t >= 8 { 8 } else { 0 };
    big_t -= skip_rsv;
    let mut int_rsv = 0i32;
    let mut dual_rsv = 0i32;
    if channels == 2 {
        int_rsv = INTENSITY_COST[end - start];
        if int_rsv > big_t {
            int_rsv = 0;
        } else {
            big_t -= int_rsv;
            dual_rsv = if big_t >= 8 { 8 } else { 0 };
            big_t -= dual_rsv;
        }
    }

    let mut thresh = [0i32; 21];
    let mut tilt = [0i32; 21];
    for i in start..end {
        thresh[i] = (8 * c).max((24 * ns[i]) >> 4);
        tilt[i] =
            (c * ws[i] * (trim - 5 - lm as i32) * (end as i32 - i as i32 - 1) * (1i32 << (lm + 3)))
                >> 6;
        if ns[i] == 1 {
            tilt[i] -= 8 * c;
        }
    }

    let base = |row: usize, i: usize| -> i32 {
        let raw = (c * ws[i] * ALLOC[row][i] * m as i32) >> 2;
        if raw > 0 {
            (raw + tilt[i]).max(0)
        } else {
            raw
        }
    };
    let mut lo = 1i32;
    let mut hi = 10i32;
    while lo <= hi {
        let mid = ((lo + hi) >> 1) as usize;
        let mut sum = 0i32;
        let mut at_threshold = false;
        for i in (start..end).rev() {
            let amount = base(mid, i) + boosts[i];
            if !at_threshold {
                if amount >= thresh[i] {
                    at_threshold = true;
                    sum += amount.min(caps[i]);
                } else if amount >= 8 * c {
                    sum += 8 * c;
                }
            } else {
                sum += amount.min(caps[i]);
            }
        }
        if sum > big_t {
            hi = mid as i32 - 1;
        } else {
            lo = mid as i32 + 1;
        }
    }
    let lower = (lo - 1).max(0) as usize;
    let upper = lo.max(0) as usize;
    let mut a1 = [0i32; 21];
    let mut a2 = [0i32; 21];
    let mut delta = [0i32; 21];
    for i in start..end {
        a1[i] = base(lower, i);
        if lower > 0 {
            a1[i] += boosts[i];
        }
        if upper == 11 {
            a2[i] = (caps[i] + tilt[i]).max(0);
        } else if upper <= 10 {
            a2[i] = base(upper, i);
        } else {
            a2[i] = 0;
        }
        a2[i] += boosts[i];
        delta[i] = (a2[i] - a1[i]).max(0);
    }

    let mut skip_start = start;
    for i in start..end {
        if boosts[i] > 0 {
            skip_start = i;
        }
    }

    let mut f = 0i32;
    let mut g = 64i32;
    for _ in 0..6 {
        let mid = (f + g) >> 1;
        let mut sum = 0i32;
        let mut at_threshold = false;
        for i in (start..end).rev() {
            let amount = a1[i] + ((mid * delta[i]) >> 6);
            if !at_threshold {
                if amount >= thresh[i] {
                    at_threshold = true;
                    sum += amount.min(caps[i]);
                } else if amount >= 8 * c {
                    sum += 8 * c;
                }
            } else {
                sum += amount.min(caps[i]);
            }
        }
        if sum > big_t {
            g = mid;
        } else {
            f = mid;
        }
    }
    let mut band_bits = [0i32; 21];
    for i in start..end {
        band_bits[i] = a1[i] + ((f * delta[i]) >> 6);
    }
    let mut at_threshold = false;
    for i in (start..end).rev() {
        if !at_threshold {
            if band_bits[i] >= thresh[i] {
                at_threshold = true;
                band_bits[i] = band_bits[i].min(caps[i]);
            } else if band_bits[i] >= 8 * c {
                band_bits[i] = 8 * c;
            } else {
                band_bits[i] = 0;
            }
        } else {
            band_bits[i] = band_bits[i].min(caps[i]);
        }
    }
    let mut used: i32 = band_bits[start..end].iter().sum();
    let mut coded = end;

    while coded > start {
        let j = coded - 1;
        if j <= skip_start {
            big_t += skip_rsv;
            break;
        }
        let left = big_t - used;
        let span = (super::tables::BAND_EDGES[coded] - super::tables::BAND_EDGES[start]) as i32;
        let per = left / span;
        let prefix = (super::tables::BAND_EDGES[j] - super::tables::BAND_EDGES[start]) as i32;
        let rem = (left - per * span - prefix).max(0);
        let whole_width = (super::tables::BAND_EDGES[coded] - super::tables::BAND_EDGES[j]) as i32;
        let mut have = band_bits[j] + per * whole_width + rem;
        if have >= thresh[j].max(8 * c + 8) {
            let keep = rd.decode_bit(1) != 0;
            if keep {
                break;
            }
            used += 8;
            have -= 8;
        }
        used -= band_bits[j] + int_rsv;
        if int_rsv > 0 {
            int_rsv = INTENSITY_COST[j - start];
        }
        used += int_rsv;
        if have >= 8 * c {
            band_bits[j] = 8 * c;
            used += 8 * c;
        } else {
            band_bits[j] = 0;
        }
        coded -= 1;
    }

    let mut intensity = 0usize;
    if int_rsv > 0 {
        intensity = start + rd.decode_uint((coded + 1 - start) as u32) as usize;
    }
    if intensity <= start {
        big_t += dual_rsv;
        dual_rsv = 0;
    }
    let dual = if dual_rsv > 0 {
        rd.decode_bit(1) != 0
    } else {
        false
    };

    let left0 = big_t - used;
    let span = (super::tables::BAND_EDGES[coded] - super::tables::BAND_EDGES[start]) as i32;
    let per = if span > 0 { left0 / span } else { 0 };
    let mut left = left0 - per * span;
    for j in start..coded {
        band_bits[j] += per * ws[j];
    }
    for j in start..coded {
        let give = left.min(ws[j]);
        band_bits[j] += give;
        left -= give;
    }

    let mut result = Allocation {
        pulse_bits: [0; 21],
        fine: [0; 21],
        priority: [false; 21],
        coded,
        intensity,
        dual,
        balance: 0,
        caps,
    };
    let mut carry = 0i32;
    for j in start..coded {
        let n = ns[j];
        let old_carry = carry;
        let mut b = band_bits[j] + carry;
        let mut excess;
        let fine;
        if n > 1 {
            excess = (b - caps[j]).max(0);
            b -= excess;
            let mut den = c * n;
            if channels == 2 && n > 2 && !dual && j < intensity {
                den += 1;
            }
            let gg = den * (super::tables::LOG_WIDTH[j] + 8 * lm as i32);
            let mut off = (gg >> 1) - 21 * den;
            if n == 2 {
                off += (8 * den) >> 2;
            }
            if b + off < 16 * den {
                off += gg >> 2;
            } else if b + off < 24 * den {
                off += gg >> 3;
            }
            let mut ff = ((b + off + 4 * den).max(0) / den) >> 3;
            if c * ff > (b >> 3) {
                ff = (b >> (channels - 1)) >> 3;
            }
            ff = ff.min(8);
            fine = ff;
            result.priority[j] = ff * 8 * den >= b + off;
            b -= 8 * c * ff;
        } else {
            excess = (b - 8 * c).max(0);
            b -= excess;
            fine = 0;
            result.priority[j] = true;
        }
        if excess > 0 {
            let x = (excess >> (channels + 2)).min(8 - fine);
            result.fine[j] = fine + x;
            result.priority[j] = 8 * c * x >= excess - old_carry;
            excess -= 8 * c * x;
        } else {
            result.fine[j] = fine;
        }
        carry = excess;
        result.pulse_bits[j] = b;
    }
    result.balance = carry;
    for j in coded..end {
        result.fine[j] = (band_bits[j] >> (channels - 1)) >> 3;
        result.pulse_bits[j] = 0;
        result.priority[j] = result.fine[j] == 0;
    }

    (result, total8, reserve_anti)
}
