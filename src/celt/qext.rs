//! QEXT payload header, depth allocation and energy refinement.

use crate::range::RangeDecoder;

use super::alloc::Allocation;
use super::tables::{BAND_EDGES, ENERGY_MODEL};
use super::CeltDecoder;

pub struct QextInfo {
    pub xe: usize,
    pub x_intensity: usize,
    pub x_dual: bool,
    pub x_intra: bool,
    pub x_fine: [i32; 35],
    pub x_bits: [i32; 35],
}

impl QextInfo {
    fn new() -> Self {
        Self {
            xe: 0,
            x_intensity: 0,
            x_dual: false,
            x_intra: false,
            x_fine: [0; 35],
            x_bits: [0; 35],
        }
    }
}

pub fn header(
    dec: &mut CeltDecoder,
    xrd: &mut RangeDecoder,
    lm: usize,
    channels: usize,
    start: usize,
    end: usize,
    allocation: &Allocation,
) -> QextInfo {
    let mut info = QextInfo::new();
    let x_total = 64 * xrd.storage() as i32;
    let m = 1usize << lm;
    if end == 21 {
        info.xe = if xrd.decode_bit(1) != 0 { 14 } else { 2 };
        if channels == 2 {
            info.x_intensity = xrd.decode_uint((info.xe + 1) as u32) as usize;
            info.x_dual = info.x_intensity != 0 && xrd.decode_bit(1) != 0;
        }
        info.x_intra = xrd.tell() as i32 + 3 <= 8 * xrd.storage() as i32 && xrd.decode_bit(3) != 0;
        coarse_extra(dec, xrd, lm, channels, info.xe, info.x_intra);
    }

    let budget = x_total - xrd.tell_frac() as i32 - 1;
    if budget > 0 {
        let mut last = 0i32;
        for i in start..end {
            let depth = read_depth(xrd, &mut last);
            set_depth(
                &mut info,
                i,
                depth,
                (BAND_EDGES[i + 1] - BAND_EDGES[i]) * m,
                channels,
            );
        }
        for k in 0..info.xe {
            let depth = read_depth(xrd, &mut last);
            set_depth(&mut info, 21 + k, depth, 10 * m, channels);
        }
    }

    // Extra fine energy for the normal bands.
    for i in start..end {
        let f = info.x_fine[i];
        if f <= 0 || xrd.tell() as i32 + channels as i32 * f > 8 * xrd.storage() as i32 {
            continue;
        }
        for c in 0..channels {
            let q = xrd.bits(f as u32) as i32;
            dec.energy[c][i] +=
                ((q as f32 + 0.5) / (1u32 << f) as f32 - 0.5) / (1u32 << allocation.fine[i]) as f32;
        }
    }
    let _ = allocation;
    info
}

fn read_depth(xrd: &mut RangeDecoder, last: &mut i32) -> i32 {
    if xrd.tell_frac() as i32 + 80 >= 64 * xrd.storage() as i32 {
        return 0;
    }
    let symbol = if *last == 0 {
        xrd.decode_icdf_u8(&[64, 50, 0], 7)
    } else if *last == 56 {
        xrd.decode_icdf_u8(&[110, 60, 0], 7)
    } else {
        xrd.decode_icdf_u8(&[120, 112, 70, 0], 7)
    };
    // The three- and four-entry tables have different `same`/`new` positions.
    let depth = if *last == 0 || *last == 56 {
        match symbol {
            0 => 0,
            1 => 56,
            _ => 1 + xrd.decode_uint(56) as i32,
        }
    } else {
        match symbol {
            0 => 0,
            1 => 56,
            2 => *last,
            _ => 1 + xrd.decode_uint(56) as i32,
        }
    };
    *last = depth;
    depth
}

fn set_depth(info: &mut QextInfo, index: usize, depth: i32, n: usize, channels: usize) {
    info.x_fine[index] = (depth + 3) >> 2;
    info.x_bits[index] = (((n - 1) * channels * depth as usize * 8 + 2) >> 2) as i32;
}

fn coarse_extra(
    dec: &mut CeltDecoder,
    xrd: &mut RangeDecoder,
    lm: usize,
    channels: usize,
    xe: usize,
    intra: bool,
) {
    const ALPHA: [f32; 4] = [29440.0 / 32768.0, 26112.0 / 32768.0, 21248.0 / 32768.0, 0.5];
    const BETA: [f32; 4] = [
        30147.0 / 32768.0,
        22282.0 / 32768.0,
        12124.0 / 32768.0,
        6554.0 / 32768.0,
    ];
    let alpha = if intra { 0.0 } else { ALPHA[lm] };
    let beta = if intra { 4915.0 / 32768.0 } else { BETA[lm] };
    let mut prev = [0.0f32; 2];
    let total = 8 * xrd.storage() as i32;
    for k in 0..xe {
        let f0 = ENERGY_MODEL[lm][intra as usize][2 * k] as u32 * 128;
        let decay = ENERGY_MODEL[lm][intra as usize][2 * k + 1] as u32 * 64;
        for c in 0..channels {
            let left = total - xrd.tell() as i32;
            let q = if left >= 15 {
                xrd.decode_laplace(f0, decay)
            } else if left >= 2 {
                match xrd.decode_icdf_u8(&[2, 1, 0], 2) {
                    0 => 0,
                    1 => -1,
                    _ => 1,
                }
            } else if left == 1 {
                if xrd.decode_bit(1) != 0 {
                    -1
                } else {
                    0
                }
            } else {
                -1
            };
            dec.energy_extra[c][k] = alpha * dec.energy_extra[c][k].max(-9.0) + prev[c] + q as f32;
            prev[c] += q as f32 - beta * q as f32;
        }
    }
}

pub fn extra_fine(
    dec: &mut CeltDecoder,
    xrd: &mut RangeDecoder,
    channels: usize,
    info: &QextInfo,
) -> i32 {
    let x_total = 64 * xrd.storage() as i32;
    let mut balance = x_total - xrd.tell_frac() as i32;
    for k in 0..info.xe {
        balance -= info.x_bits[21 + k] + 8 * channels as i32 * info.x_fine[21 + k];
    }
    for k in 0..info.xe {
        let f = info.x_fine[21 + k];
        if f <= 0 || xrd.tell() as i32 + channels as i32 * f > 8 * xrd.storage() as i32 {
            continue;
        }
        for c in 0..channels {
            let q = xrd.bits(f as u32) as i32;
            dec.energy_extra[c][k] += (q as f32 + 0.5) / (1u32 << f) as f32 - 0.5;
        }
    }
    balance
}
