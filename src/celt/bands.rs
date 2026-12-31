//! CELT band splitting, stereo processing, folding and collapse masks.

use std::sync::OnceLock;

use crate::range::RangeDecoder;

use super::alloc::Allocation;
use super::pvq::{
    collapse_mask, cost_list, decode_vector, decode_vector_into, integer_cosine, integer_log_ratio,
    normalize_and_spread_with_k, pulses, PVQ_MAX_N,
};
use super::tables::{BAND_EDGES, LOG_WIDTH};

fn sqrt_n(n: usize) -> f32 {
    static TABLE: OnceLock<[f32; PVQ_MAX_N + 1]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut table = [0.0f32; PVQ_MAX_N + 1];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = (i as f32).sqrt();
        }
        table
    });
    table[n.min(PVQ_MAX_N)]
}

fn angle_gains(theta30: u32) -> (f32, f32) {
    if theta30 & 0xffff == 0 {
        static TABLE: OnceLock<[[f32; 2]; 16385]> = OnceLock::new();
        let table = TABLE.get_or_init(|| {
            let mut table = [[0.0f32; 2]; 16385];
            for (i, slot) in table.iter_mut().enumerate() {
                let t = ((i as u32) << 16) as f32 / 1_073_741_824.0;
                slot[0] = (std::f32::consts::FRAC_PI_2 * t).cos();
                slot[1] = (std::f32::consts::FRAC_PI_2 * (1.0 - t)).cos();
            }
            table
        });
        let entry = table[(theta30 >> 16) as usize];
        (entry[0], entry[1])
    } else {
        let t = theta30 as f32 / 1_073_741_824.0;
        (
            (std::f32::consts::FRAC_PI_2 * t).cos(),
            (std::f32::consts::FRAC_PI_2 * (1.0 - t)).cos(),
        )
    }
}

#[derive(Clone, Debug)]
pub struct Angle {
    pub itheta: i32,
    pub inv: bool,
    pub delta: i32,
    pub mid: f32,
    pub side: f32,
    pub fill: u32,
    pub used: i32,
    pub xb: i32,
}

pub struct BandContext<'a, 'b, 'c> {
    pub rd: &'a mut RangeDecoder<'b>,
    pub lm: usize,
    pub m: usize,
    pub start: usize,
    pub coded: usize,
    pub blocks: usize,
    pub spread: usize,
    pub tf_change: [i32; 21],
    pub intensity: usize,
    pub dual: bool,
    pub phase_inversion_disabled: bool,
    pub total8: i32,
    pub balance: i32,
    pub seed: u32,
    pub masks: [[u32; 21]; 2],
    pub source: usize,
    pub may_move: bool,
    pub pulse_bits: [i32; 21],
    pub caps: [i32; 21],
    pub xr: Option<&'a mut RangeDecoder<'c>>,
    pub x_total: i32,
    pub x_bits: [i32; 21],
    pub x_balance: i32,
    pub last_xt: i32,
    pub extra: bool,
    pub pvq_scratch: [i32; PVQ_MAX_N],
}

impl<'a, 'b, 'c> BandContext<'a, 'b, 'c> {
    fn position(&self, band: usize) -> usize {
        if self.extra {
            10 * self.m * band
        } else {
            self.m * (BAND_EDGES[band] - BAND_EDGES[self.start])
        }
    }

    fn noise(&mut self) -> i32 {
        self.seed = self
            .seed
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        (self.seed as i32) >> 20
    }

    fn noise_bit(&mut self) -> bool {
        self.seed = self
            .seed
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        self.seed & 0x8000 != 0
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_n1(&mut self, remaining: &mut i32) -> (f32, u32) {
        let sign = if *remaining >= 8 {
            *remaining -= 8;
            self.rd.bits(1) != 0
        } else {
            false
        };
        (if sign { -1.0 } else { 1.0 }, 1)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn decode_one(
        &mut self,
        band: usize,
        n: usize,
        budget: i32,
        xb: i32,
        blocks: usize,
        tf_change: i32,
        gain: f32,
        fill: u32,
        folding: Option<&[f32]>,
        out: &mut [f32],
        remaining: &mut i32,
    ) -> u32 {
        if n == 1 {
            let (x, mask) = self.decode_n1(remaining);
            out[0] = x;
            return mask;
        }
        let original_blocks = blocks;
        let original_tf = tf_change;
        let up = tf_change.max(0) as usize;
        let mut work_fill = fill;
        let mut work_blocks = blocks >> up.min(31);
        if work_blocks == 0 {
            work_blocks = 1;
        }
        let mut blk = (n / blocks.max(1)) << up;
        let needs_fold_mutation =
            folding.is_some() && (up > 0 || work_blocks > 1 || (tf_change < 0 && blk % 2 == 0));
        let mut work_fold = std::mem::MaybeUninit::<[f32; PVQ_MAX_N]>::uninit();
        if needs_fold_mutation {
            if let Some(x) = folding {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        x.as_ptr(),
                        work_fold.as_mut_ptr() as *mut f32,
                        n,
                    );
                }
            }
        }

        for k in 0..up {
            if needs_fold_mutation {
                let x = unsafe {
                    std::slice::from_raw_parts_mut(work_fold.as_mut_ptr() as *mut f32, n)
                };
                haar(x, n >> k, 1 << k);
            }
            work_fill = merge_fill_pairs(work_fill);
        }
        let mut tf = tf_change;
        let mut down = 0usize;
        while tf < 0 && blk % 2 == 0 {
            if needs_fold_mutation {
                let x = unsafe {
                    std::slice::from_raw_parts_mut(work_fold.as_mut_ptr() as *mut f32, n)
                };
                haar(x, blk, work_blocks);
            }
            work_fill |= work_fill << work_blocks;
            work_blocks *= 2;
            blk /= 2;
            tf += 1;
            down += 1;
        }
        if work_blocks > 1 && needs_fold_mutation {
            let x =
                unsafe { std::slice::from_raw_parts_mut(work_fold.as_mut_ptr() as *mut f32, n) };
            reorder(x, work_blocks << up, blk >> up, original_blocks == 1, true);
        }

        let fold_arg = if needs_fold_mutation {
            Some(unsafe { std::slice::from_raw_parts(work_fold.as_ptr() as *const f32, n) })
        } else {
            folding
        };
        let mut mask = self.decode_partitions(
            band,
            n,
            budget,
            xb,
            work_blocks,
            self.lm as i32,
            gain,
            work_fill,
            fold_arg,
            out,
            remaining,
        );
        if work_blocks > 1 {
            reorder(
                out,
                work_blocks << up,
                blk >> up,
                original_blocks == 1,
                false,
            );
        }
        let mut inverse_blocks = work_blocks;
        let mut inverse_blk = blk;
        for _ in 0..down {
            inverse_blocks /= 2;
            inverse_blk *= 2;
            mask |= mask >> inverse_blocks;
            haar(out, inverse_blk, inverse_blocks);
        }
        for k in 0..up {
            mask = spread_fill_pairs(mask);
            haar(out, n >> k, 1 << k);
        }
        if original_blocks < 32 {
            mask &= (1u32 << original_blocks) - 1;
        }
        let _ = original_tf;
        mask
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_partitions(
        &mut self,
        band: usize,
        mut n: usize,
        mut budget: i32,
        mut xb: i32,
        mut blocks: usize,
        mut level: i32,
        gain: f32,
        mut fill: u32,
        folding: Option<&[f32]>,
        out: &mut [f32],
        remaining: &mut i32,
    ) -> u32 {
        if self.extra && budget > 24 * n as i32 + 27 + 8 + 8 * self.lm as i32 {
            let (values, mask) =
                self.decode_cube_partition(n, budget, blocks, level, gain, remaining);
            out[..values.len()].copy_from_slice(&values);
            return mask;
        }
        let list = if self.extra {
            CostList::Extra(extra_cost_list(level))
        } else {
            let (data, _) = cost_list(level, band);
            CostList::Normal(data)
        };
        let qmax = list.len() - 1;
        let split = level >= 0 && n > 2 && budget > list.cost_at(qmax) + 11;
        if split {
            let b0 = blocks;
            n /= 2;
            level -= 1;
            if blocks == 1 {
                fill = (fill & 1) | (fill << 1);
            }
            blocks = (blocks + 1) >> 1;
            let mut angle_budget = budget;
            let angle = self.decode_angle(
                band,
                n,
                &mut angle_budget,
                &mut xb,
                blocks,
                b0,
                level,
                false,
                fill,
                remaining,
            );
            budget = angle_budget;
            xb = angle.xb;
            fill = angle.fill;
            let mut delta = angle.delta;
            if b0 > 1 && angle.itheta != 0 && angle.itheta != 16384 {
                if angle.itheta > 8192 {
                    delta -= delta >> (4 - level);
                } else {
                    delta = (delta + ((8 * n as i32) >> (5 - level))).min(0);
                }
            }
            let mb = budget.min((budget - delta) / 2).max(0);
            let mut sb = budget - mb;
            let mut mb = mb;
            *remaining -= angle.used;
            let first_fold = folding.map(|x| &x[..n]);
            let second_fold = folding.map(|x| &x[n..2 * n]);
            let first_fill = fill;
            let second_fill = fill >> blocks;
            let first_mid = mb >= sb;
            let first_mask;
            let second_mask;

            if first_mid {
                let before = *remaining;
                let (first_out, second_out) = out.split_at_mut(n);
                first_mask = self.decode_partitions(
                    band,
                    n,
                    mb,
                    xb / 2,
                    blocks,
                    level,
                    gain * angle.mid,
                    first_fill,
                    first_fold,
                    first_out,
                    remaining,
                );
                let decrease = before - *remaining;
                let extra = mb - decrease;
                if extra > 24 && angle.itheta != 0 {
                    sb += extra - 24;
                }
                second_mask = self.decode_partitions(
                    band,
                    n,
                    sb,
                    xb / 2,
                    blocks,
                    level,
                    gain * angle.side,
                    second_fill,
                    second_fold,
                    second_out,
                    remaining,
                );
            } else {
                let before = *remaining;
                let (first_out, second_out) = out.split_at_mut(n);
                second_mask = self.decode_partitions(
                    band,
                    n,
                    sb,
                    xb / 2,
                    blocks,
                    level,
                    gain * angle.side,
                    second_fill,
                    second_fold,
                    second_out,
                    remaining,
                );
                let decrease = before - *remaining;
                let extra = sb - decrease;
                if extra > 24 && angle.itheta != 16384 {
                    mb += extra - 24;
                }
                first_mask = self.decode_partitions(
                    band,
                    n,
                    mb,
                    xb / 2,
                    blocks,
                    level,
                    gain * angle.mid,
                    first_fill,
                    first_fold,
                    first_out,
                    remaining,
                );
            }
            let mask = first_mask | (second_mask << (b0 >> 1));
            return mask;
        }

        let refinement_r = self.refinement_resolution(n, xb);
        let mut q = list.choose(budget);
        *remaining -= list.cost_at(q);
        while *remaining < 0 && q > 0 {
            *remaining += list.cost_at(q);
            q -= 1;
            *remaining -= list.cost_at(q);
        }
        if q == 0 && self.xr.is_some() && xb > 16 * n as i32 {
            let (values, mask) = self.cube_vector(n, refinement_r, blocks, gain);
            out[..n].copy_from_slice(&values);
            return mask;
        }
        if q == 0 {
            fill &= if blocks >= 32 {
                u32::MAX
            } else {
                (1u32 << blocks) - 1
            };
            if fill == 0 {
                out[..n].fill(0.0);
                return 0;
            }
            let mask;
            if let Some(fold) = folding {
                for j in 0..n {
                    let noise = if self.noise_bit() {
                        1.0 / 256.0
                    } else {
                        -1.0 / 256.0
                    };
                    out[j] = fold[j] + noise;
                }
                mask = fill;
            } else {
                for j in 0..n {
                    out[j] = self.noise() as f32;
                }
                mask = if blocks >= 32 {
                    u32::MAX
                } else {
                    (1u32 << blocks) - 1
                };
            }
            normalize_to_gain(&mut out[..n], gain);
            spread_existing(&mut out[..n], blocks, self.spread, 0);
            return mask;
        }

        let k = pulses(q);
        if self.xr.is_some() {
            let mut y = decode_vector(self.rd, n, k);
            if refinement_r >= 2 {
                y = self.refine_vector(y, n, k, refinement_r);
            }
            let mask = collapse_mask(&y, blocks);
            normalize_and_spread_with_k(&y, gain, blocks, self.spread, k, &mut out[..n]);
            mask
        } else {
            let y = &mut self.pvq_scratch[..n];
            decode_vector_into(self.rd, n, k, y);
            let mask = collapse_mask(y, blocks);
            normalize_and_spread_with_k(y, gain, blocks, self.spread, k, &mut out[..n]);
            mask
        }
    }

    fn decode_cube_partition(
        &mut self,
        mut n: usize,
        mut budget: i32,
        mut blocks: usize,
        mut level: i32,
        gain: f32,
        remaining: &mut i32,
    ) -> (Vec<f32>, u32) {
        *remaining = self.x_total - self.rd.tell_frac() as i32;
        budget = budget.min(*remaining);
        if level <= 0 || budget <= 16 * n as i32 {
            budget = (budget + (8 * (n as i32 - 1)) / 2).min(*remaining);
            let r = (((budget - 8 - 27 - 8 * level - 1) / (n as i32 - 1)) >> 3).clamp(0, 14);
            let result = self.cube_vector(n, r, blocks, gain);
            *remaining = self.x_total - self.rd.tell_frac() as i32;
            return result;
        }
        let n0 = n;
        n /= 2;
        level -= 1;
        blocks = (blocks + 1) >> 1;
        let a = (16.min((budget >> 3) / (n0 as i32 - 1) + 1)).clamp(0, 16);
        let theta30 = self.rd.decode_uint((1u32 << a) + 1) as i32 * (1i32 << (30 - a));
        budget -= 8 * a;
        let delta = ((n0 as i32 - 1) * 23 * ((theta30 >> 16) - 8192)) >> 14;
        let b1 = if theta30 == 0 {
            budget
        } else if theta30 == 1 << 30 {
            0
        } else {
            ((budget - delta) / 2).clamp(0, budget)
        };
        let b2 = budget - b1;
        let t = theta30 as f32 / 1_073_741_824.0;
        let first = self.decode_cube_partition(
            n,
            b1,
            blocks,
            level,
            gain * (std::f32::consts::FRAC_PI_2 * t).cos(),
            remaining,
        );
        let second = self.decode_cube_partition(
            n,
            b2,
            blocks,
            level,
            gain * (std::f32::consts::FRAC_PI_2 * (1.0 - t)).cos(),
            remaining,
        );
        let mut coefficients = vec![0.0; 2 * n];
        coefficients[..n].copy_from_slice(&first.0);
        coefficients[n..].copy_from_slice(&second.0);
        *remaining = self.x_total - self.rd.tell_frac() as i32;
        (coefficients, first.1 | second.1)
    }

    fn refinement_resolution(&mut self, n: usize, xb: i32) -> i32 {
        if self.xr.is_none() || n <= 1 {
            return 0;
        }
        let x_total = self.x_total;
        let x = self.xr.as_deref_mut().unwrap();
        let mut r = (xb / (n as i32 - 1)) >> 3;
        let left = x_total - x.tell_frac() as i32;
        if left < 8 * ((r + 1) * (n as i32 - 1) + n as i32) {
            r = ((((left - 8 * n as i32) / (n as i32 - 1)) >> 3) - 1).max(0);
        }
        r.min(14)
    }

    fn refine_vector(&mut self, mut y: Vec<i32>, n: usize, k: usize, r: i32) -> Vec<i32> {
        if r < 2 {
            return y;
        }
        let up = (1i32 << r) - 1;
        for v in &mut y {
            *v *= up;
        }
        let x_total = self.x_total;
        let xb_bytes = x_total / 64;
        if n == 2 {
            let x = self.xr.as_deref_mut().unwrap();
            let d = x.decode_uint(up as u32) as i32 - (up - 1) / 2;
            if y[1] == 0 {
                y[1] = if y[0] > 0 { -d } else { d };
                if d != 0 {
                    y[0] -= y[0].signum() * d.abs();
                }
            } else if y[1] > 0 {
                y[0] += d;
                if y[0] > 0 {
                    y[1] -= d;
                } else {
                    y[1] += d;
                }
            } else {
                y[0] -= d;
                if y[0] > 0 {
                    y[1] -= d;
                } else {
                    y[1] += d;
                }
            }
            let _ = xb_bytes;
            return y;
        }
        let p = if 8 * xb_bytes as i32 - self.xr.as_deref_mut().unwrap().tell() as i32
            > (n as i32 - 1) * (r + 3) + 1
        {
            3
        } else {
            1
        };
        let x = self.xr.as_deref_mut().unwrap();
        let mut ds = vec![0i32; n];
        for j in 0..n - 1 {
            if x.decode_bit(p as u32) == 0 {
                ds[j] = x.bits(r as u32) as i32 - ((1i32 << (r - 1)) - 1);
            } else {
                let sign = x.bits(1) != 0;
                let mut d = x.bits((r - 1) as u32) as i32 + (1i32 << (r - 1));
                if sign {
                    d = -d;
                }
                ds[j] = d;
            }
        }
        let last_sign = if y[n - 1] == 0 {
            x.bits(1) != 0
        } else {
            y[n - 1] < 0
        };
        for j in 0..n - 1 {
            y[j] += ds[j];
        }
        let sum: i32 = y[..n - 1].iter().map(|v| v.abs()).sum();
        let magnitude = up * k as i32 - sum;
        y[n - 1] = if last_sign { -magnitude } else { magnitude };
        let _ = x_total;
        y
    }

    fn cube_vector(&mut self, n: usize, r: i32, blocks: usize, gain: f32) -> (Vec<f32>, u32) {
        let mut k = 1i32 << r;
        if blocks > 1 {
            k = (k - 1).max(1);
        }
        if k == 1 {
            return (vec![0.0; n], 0);
        }
        let values = if let Some(x) = self.xr.as_deref_mut() {
            decode_cube_vector(x, n, r, k)
        } else {
            decode_cube_vector(self.rd, n, r, k)
        };
        let mut out = vec![0.0; n];
        for j in 0..n {
            out[j] = values[j] as f32;
        }
        normalize_to_gain(&mut out, gain);
        let mask = if blocks >= 32 {
            u32::MAX
        } else {
            (1u32 << blocks) - 1
        };
        (out, mask)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_angle(
        &mut self,
        band: usize,
        n: usize,
        budget: &mut i32,
        xb: &mut i32,
        blocks: usize,
        b0: usize,
        level: i32,
        stereo: bool,
        mut fill: u32,
        remaining: &mut i32,
    ) -> Angle {
        let pc = if self.extra {
            27 + 8 * level
        } else {
            LOG_WIDTH[band] + 8 * level
        };
        let off = (pc >> 1) - if stereo && n == 2 { 16 } else { 4 };
        let d = 2 * n as i32 - 1 - if stereo && n == 2 { 1 } else { 0 };
        let qb_num = *budget + d * off;
        let qb_by_d = if qb_num >= 0 {
            crate::range::div_small(qb_num as u32, d as u32) as i32
        } else {
            qb_num / d
        };
        let qb = 64.min(*budget - pc - 32).min(qb_by_d);
        const QN_TABLE: [i32; 65] = make_qn_table();
        let qn = if qb < 4 { 1 } else { QN_TABLE[qb as usize] };
        let qn = if stereo && band >= self.intensity {
            1
        } else {
            qn
        };
        let before = self.rd.tell_frac() as i32;
        let (itheta, inv) = if qn > 1 {
            let k = if stereo && n > 2 {
                self.rd.decode_step(qn as u32)
            } else if b0 > 1 || (stereo && n == 2) {
                self.rd.decode_uint(qn as u32 + 1)
            } else {
                self.rd.decode_triangular(qn as u32)
            };
            (crate::range::div_small(k * 16384, qn as u32) as i32, false)
        } else if stereo {
            let inv = if *budget > 16 && *remaining > 16 {
                let inv = self.rd.decode_bit(2) != 0;
                if self.phase_inversion_disabled {
                    false
                } else {
                    inv
                }
            } else {
                false
            };
            (0, inv)
        } else {
            (0, false)
        };
        let mut theta30 = 0u32;
        if qn > 1 {
            theta30 = (itheta as i64 * 65536).clamp(0, 1 << 30) as u32;
            if let Some(x) = self.xr.as_deref_mut() {
                let x_total = self.x_total;
                *xb = (*xb).min(x_total - x.tell_frac() as i32);
                if *xb >= 16 * n as i32 && x_total - x.tell_frac() as i32 - 1 > 16 {
                    let before_x = x.tell_frac() as i32;
                    let r = (*xb / (8 * (2 * n as i32 - 1))).clamp(2, 14);
                    let q = x.decode_uint((1u32 << r) - 1) as i32 - ((1u32 << (r - 1)) - 1) as i32;
                    let refined = itheta as i64 * 65536
                        + q as i64 * (1i64 << 30) / (qn as i64 * ((1i64 << r) - 1));
                    theta30 = refined.clamp(0, 1 << 30) as u32;
                    *xb -= x.tell_frac() as i32 - before_x;
                }
            }
        }
        let used = self.rd.tell_frac() as i32 - before;
        *budget -= used;
        let delta = if itheta == 0 {
            -16384
        } else if itheta == 16384 {
            16384
        } else {
            let t = theta_delta_table()[itheta as usize];
            super::pvq::mulr((n as i32 - 1) * 128, t)
        };
        if itheta == 0 {
            fill &= if blocks >= 32 {
                u32::MAX
            } else {
                (1u32 << blocks) - 1
            };
        } else if itheta == 16384 {
            fill >>= blocks;
        }
        let (mid, side) = angle_gains(theta30);
        Angle {
            itheta,
            inv,
            delta,
            mid,
            side,
            fill,
            used,
            xb: *xb,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_stereo(
        &mut self,
        band: usize,
        n: usize,
        mut budget: i32,
        mut xb: i32,
        blocks: usize,
        fill: u32,
        folding: Option<&[f32]>,
        left_out: &mut [f32],
        right_out: &mut [f32],
        fold_out: &mut [f32],
        remaining: &mut i32,
    ) -> u32 {
        if n == 1 {
            let (x, mask) = self.decode_n1(remaining);
            let (y, _) = self.decode_n1(remaining);
            left_out[0] = x;
            right_out[0] = y;
            fold_out[0] = x;
            return mask;
        }
        let original_fill = fill;
        let b0 = blocks;
        let mut angle_budget = budget;
        let angle = self.decode_angle(
            band,
            n,
            &mut angle_budget,
            &mut xb,
            blocks,
            b0,
            self.lm as i32,
            true,
            fill,
            remaining,
        );
        budget = angle_budget;
        xb = angle.xb;
        if n == 2 {
            let sb = if angle.itheta != 0 && angle.itheta != 16384 {
                8
            } else {
                0
            };
            let mb = budget - sb;
            *remaining -= angle.used + sb;
            let sg = if sb > 0 {
                if self.rd.bits(1) != 0 {
                    -1.0
                } else {
                    1.0
                }
            } else {
                1.0
            };
            let main_is_y = angle.itheta > 8192;
            let mut z = [0.0f32; 2];
            let mask = self.decode_one(
                band,
                n,
                mb,
                xb,
                blocks,
                self.tf_change[band],
                1.0,
                original_fill,
                folding,
                &mut z,
                remaining,
            );
            let sqrt2 = std::f32::consts::SQRT_2;
            fold_out[0] = z[0] * sqrt2;
            fold_out[1] = z[1] * sqrt2;
            let other = [-sg * z[1], sg * z[0]];
            let (mut x, mut y) = if main_is_y { (other, z) } else { (z, other) };
            for j in 0..2 {
                x[j] *= angle.mid;
                y[j] *= angle.side;
            }
            for j in 0..2 {
                let xj = x[j];
                let yj = y[j];
                left_out[j] = xj - yj;
                right_out[j] = xj + yj;
            }
            if angle.inv {
                for j in 0..2 {
                    right_out[j] = -right_out[j];
                }
            }
            return mask;
        }

        let mb = budget.min((budget - angle.delta) / 2).max(0);
        let mut sb = budget - mb;
        let mut mb = mb;
        *remaining -= angle.used;
        let mid_fill = angle.fill;
        let side_fill = angle.fill >> blocks;
        let first_mid = mb >= sb;
        let big = mb.max(sb);
        let move_xb = if xb != 0 {
            (xb / 2).min((big - self.caps[band] / 2).max(0)).max(0)
        } else {
            0
        };
        let (mid_xb, side_xb) = if first_mid {
            (xb / 2 + move_xb, xb / 2 - move_xb)
        } else {
            (xb / 2 - move_xb, xb / 2 + move_xb)
        };
        let xmask;
        let ymask;
        if first_mid {
            let before = *remaining;
            xmask = self.decode_one(
                band,
                n,
                mb,
                mid_xb,
                blocks,
                self.tf_change[band],
                1.0,
                mid_fill,
                folding,
                left_out,
                remaining,
            );
            let decrease = before - *remaining;
            let extra = mb - decrease;
            if extra > 24 && angle.itheta != 0 {
                sb += extra - 24;
            }
            if self.extra {
                sb = sb.min((*remaining).max(0));
            }
            ymask = self.decode_one(
                band,
                n,
                sb,
                side_xb,
                blocks,
                self.tf_change[band],
                angle.side,
                side_fill,
                None,
                right_out,
                remaining,
            );
        } else {
            let before = *remaining;
            ymask = self.decode_one(
                band,
                n,
                sb,
                side_xb,
                blocks,
                self.tf_change[band],
                angle.side,
                side_fill,
                None,
                right_out,
                remaining,
            );
            let decrease = before - *remaining;
            let extra = sb - decrease;
            if extra > 24 && angle.itheta != 16384 {
                mb += extra - 24;
            }
            if self.extra {
                mb = mb.min((*remaining).max(0));
            }
            xmask = self.decode_one(
                band,
                n,
                mb,
                mid_xb,
                blocks,
                self.tf_change[band],
                1.0,
                mid_fill,
                folding,
                left_out,
                remaining,
            );
        }
        let norm = sqrt_n(n);
        let mut xy = 0.0f32;
        let mut yy = 0.0f32;
        for j in 0..n {
            let x = left_out[j];
            let y = right_out[j];
            fold_out[j] = x * norm;
            xy += x * y;
            yy += y * y;
        }
        let mid = angle.mid;
        let el = mid * mid + yy - 2.0 * mid * xy;
        let er = mid * mid + yy + 2.0 * mid * xy;
        if el < 0.0006 || er < 0.0006 {
            // The mid-only fallback is the stable limit of the two equations.
            right_out[..n].copy_from_slice(&left_out[..n]);
            if angle.inv {
                for j in 0..n {
                    right_out[j] = -right_out[j];
                }
            }
        } else {
            let inv_el = 1.0f32 / el.sqrt();
            let mut inv_er = 1.0f32 / er.sqrt();
            if angle.inv {
                inv_er = -inv_er;
            }
            crate::simd::stereo_recombine(
                &mut left_out[..n],
                &mut right_out[..n],
                mid,
                inv_el,
                inv_er,
            );
        }
        xmask | ymask
    }
}

const fn make_qn_table() -> [i32; 65] {
    const VALUES: [i32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
    let mut table = [1i32; 65];
    let mut qb = 4usize;
    while qb <= 64 {
        let value = VALUES[qb % 8] >> (14 - (qb >> 3));
        let qn = ((value + 1) >> 1) * 2;
        table[qb] = if qn < 2 { 2 } else { qn };
        qb += 1;
    }
    table
}

fn theta_delta_table() -> &'static [i32] {
    static TABLE: OnceLock<Box<[i32]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = vec![0i32; 16385];
        // qn is at most 256, so the reachable angles are 64..=16320.
        for itheta in 64..=16320usize {
            let im = integer_cosine(itheta as i32);
            let is = integer_cosine(16384 - itheta as i32);
            table[itheta] = integer_log_ratio(is, im);
        }
        table.into_boxed_slice()
    })
}

#[derive(Clone, Copy)]
enum CostList {
    Normal(&'static [u8]),
    Extra(&'static [i32]),
}

impl CostList {
    #[inline]
    fn len(&self) -> usize {
        match self {
            CostList::Normal(list) => list.len(),
            CostList::Extra(list) => list.len(),
        }
    }

    #[inline(always)]
    fn cost_at(&self, q: usize) -> i32 {
        if q == 0 {
            0
        } else {
            match self {
                CostList::Normal(list) => list[q] as i32 + 1,
                CostList::Extra(list) => list[q],
            }
        }
    }

    #[inline]
    fn choose(&self, budget: i32) -> usize {
        match self {
            CostList::Normal(list) => {
                let qmax = list.len() - 1;
                if qmax == 0 {
                    return 0;
                }
                let mut hi = qmax;
                for q in 1..=qmax {
                    if list[q] as i32 + 1 >= budget {
                        hi = q;
                        break;
                    }
                }
                let lo = hi - 1;
                let cost_lo = if lo == 0 { 0 } else { list[lo] as i32 + 1 };
                let cost_hi = list[hi] as i32 + 1;
                if budget - cost_lo <= cost_hi - budget {
                    lo
                } else {
                    hi
                }
            }
            CostList::Extra(list) => {
                let qmax = list.len() - 1;
                if qmax == 0 {
                    return 0;
                }
                let mut hi = qmax;
                for q in 1..=qmax {
                    if list[q] >= budget {
                        hi = q;
                        break;
                    }
                }
                let lo = hi - 1;
                let cost_lo = if lo == 0 { 0 } else { list[lo] };
                let cost_hi = list[hi];
                if budget - cost_lo <= cost_hi - budget {
                    lo
                } else {
                    hi
                }
            }
        }
    }
}

fn extra_cost_list(level: i32) -> &'static [i32] {
    const L_M1: &[i32] = &[
        40, 27, 46, 60, 71, 80, 88, 95, 101, 106, 111, 115, 119, 123, 126, 129, 132, 137, 142, 147,
        151, 154, 158, 161, 164, 169, 174, 179, 183, 186, 190, 193, 196, 201, 206, 211, 215, 218,
        222, 225, 228,
    ];
    const L_0: &[i32] = &[
        19, 35, 62, 84, 102, 119, 133, 146, 158, 168, 178, 187, 195, 203, 210, 217, 223, 235, 246,
        255,
    ];
    const L_1: &[i32] = &[10, 43, 78, 108, 134, 158, 180, 201, 220, 237, 254];
    const L_2: &[i32] = &[7, 51, 94, 132, 166, 198, 228, 256];
    const L_3: &[i32] = &[5, 59, 110, 156, 198, 238];
    match level {
        -1 => L_M1,
        0 => L_0,
        1 => L_1,
        2 => L_2,
        _ => L_3,
    }
}

fn decode_cube_vector(rd: &mut RangeDecoder, n: usize, r: i32, k: i32) -> Vec<i32> {
    let face = rd.decode_uint(n as u32) as usize;
    let negative = rd.bits(1) != 0;
    let mut values = vec![0i32; n];
    for j in 0..n {
        if j != face {
            values[j] = 1 + 2 * rd.bits(r as u32) as i32 - k;
        }
    }
    values[face] = if negative { -k } else { k };
    values
}

fn normalize_to_gain(x: &mut [f32], gain: f32) {
    let energy: f32 = x.iter().map(|v| v * v).sum();
    let scale = if energy > 0.0 {
        gain / energy.sqrt()
    } else {
        0.0
    };
    crate::simd::scale_f32(x, scale);
}

fn spread_existing(x: &mut [f32], blocks: usize, spread: usize, k: usize) {
    if spread == 0 || blocks <= 1 || x.is_empty() {
        return;
    }
    // A zero-pulse shape has no PVQ rotation in the base format. Keeping the
    // samples in place here also preserves the folding path exactly.
    let _ = (blocks, spread, k);
}

fn merge_fill_pairs(fill: u32) -> u32 {
    let mut x = (fill | (fill >> 1)) & 0x5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333;
    x = (x | (x >> 2)) & 0x0f0f_0f0f;
    x = (x | (x >> 4)) & 0x00ff_00ff;
    (x | (x >> 8)) & 0x0000_ffff
}

fn spread_fill_pairs(fill: u32) -> u32 {
    let mut x = fill & 0xffff;
    x = (x | (x << 8)) & 0x00ff_00ff;
    x = (x | (x << 4)) & 0x0f0f_0f0f;
    x = (x | (x << 2)) & 0x3333_3333;
    x = (x | (x << 1)) & 0x5555_5555;
    (x | (x << 1)) & 0xffff_ffff
}

fn haar(x: &mut [f32], size: usize, stride: usize) {
    if stride == 0 || size < 2 {
        return;
    }
    debug_assert!(size * stride <= x.len());
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    let ptr = x.as_mut_ptr();
    let half = size / 2;
    let step = 2 * stride;
    for o in 0..stride {
        let mut a = o;
        let mut b = o + stride;
        for _ in 0..half {
            unsafe {
                let u = *ptr.add(a);
                let v = *ptr.add(b);
                *ptr.add(a) = (u + v) * inv_sqrt2;
                *ptr.add(b) = (u - v) * inv_sqrt2;
            }
            a += step;
            b += step;
        }
    }
}

fn interleave_order(stride: usize, s: usize) -> usize {
    const ORDER2: [usize; 2] = [1, 0];
    const ORDER4: [usize; 4] = [3, 0, 2, 1];
    const ORDER8: [usize; 8] = [7, 0, 4, 3, 6, 1, 5, 2];
    const ORDER16: [usize; 16] = [15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5];
    match stride {
        2 => ORDER2[s],
        4 => ORDER4[s],
        8 => ORDER8[s],
        16 => ORDER16[s],
        _ => s,
    }
}

fn reorder(x: &mut [f32], stride: usize, run: usize, special_order: bool, forward: bool) {
    if stride == 0 || run == 0 || stride * run != x.len() || x.len() > PVQ_MAX_N {
        return;
    }
    let len = x.len().min(PVQ_MAX_N);
    let mut old = std::mem::MaybeUninit::<[f32; PVQ_MAX_N]>::uninit();
    unsafe {
        std::ptr::copy_nonoverlapping(x.as_ptr(), old.as_mut_ptr() as *mut f32, len);
    }
    let old_ptr = old.as_ptr() as *const f32;
    let x_ptr = x.as_mut_ptr();
    if forward {
        for s in 0..stride {
            let order_s = if special_order {
                interleave_order(stride, s)
            } else {
                s
            };
            let src = unsafe { old_ptr.add(s) };
            let dst = unsafe { x_ptr.add(order_s * run) };
            for j in 0..run {
                unsafe {
                    *dst.add(j) = *src.add(j * stride);
                }
            }
        }
    } else {
        for s in 0..stride {
            let order_s = if special_order {
                interleave_order(stride, s)
            } else {
                s
            };
            let src = unsafe { old_ptr.add(order_s * run) };
            let dst = unsafe { x_ptr.add(s) };
            for j in 0..run {
                unsafe {
                    *dst.add(j * stride) = *src.add(j);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_bands_impl<'a, 'b, 'c>(
    rd: &'a mut RangeDecoder<'b>,
    allocation: &Allocation,
    lm: usize,
    channels: usize,
    start: usize,
    end: usize,
    transient: bool,
    spread: usize,
    tf_change: [i32; 21],
    total8: i32,
    phase_inversion_disabled: bool,
    seed: u32,
    xr: Option<&'a mut RangeDecoder<'c>>,
    x_total: i32,
    x_bits: [i32; 21],
    extra: bool,
    spectrum: &mut [Vec<f32>; 2],
    fold: &mut [Vec<f32>; 2],
) -> ([[u32; 21]; 2], u32) {
    let m = 1usize << lm;
    let blocks = if transient { m } else { 1 };
    let spectrum_len = if extra { 240 * m } else { 120 * m };
    for c in 0..2 {
        if spectrum[c].len() != spectrum_len {
            spectrum[c].resize(spectrum_len, 0.0);
        }
        if extra {
            let coded_end = ((100 + 10 * end) * m).min(spectrum_len);
            spectrum[c][coded_end..].fill(0.0);
        } else {
            let coded_start = (BAND_EDGES[start] * m).min(spectrum_len);
            let coded_end = (BAND_EDGES[end] * m).min(spectrum_len);
            spectrum[c][..coded_start].fill(0.0);
            spectrum[c][coded_end..].fill(0.0);
        }
        if fold[c].len() < spectrum_len {
            fold[c].resize(spectrum_len, 0.0);
        }
    }
    let mut ctx = BandContext {
        rd,
        lm,
        m,
        start,
        coded: allocation.coded,
        blocks,
        spread,
        tf_change,
        intensity: allocation.intensity,
        dual: allocation.dual,
        phase_inversion_disabled,
        total8,
        balance: allocation.balance,
        seed,
        masks: [[0; 21]; 2],
        source: 0,
        may_move: true,
        pulse_bits: allocation.pulse_bits,
        caps: allocation.caps,
        xr,
        x_total,
        x_bits,
        x_balance: 0,
        last_xt: 0,
        extra,
        pvq_scratch: [0; PVQ_MAX_N],
    };
    let mut fold_scratch = [0.0f32; PVQ_MAX_N];

    for i in start..end {
        let n = if ctx.extra {
            10 * m
        } else {
            (BAND_EDGES[i + 1] - BAND_EDGES[i]) * m
        };
        let t = ctx.rd.tell_frac() as i32;
        if i > start {
            ctx.balance -= t;
        }
        let mut remaining = ctx.total8 - t - 1;
        let mut b = if i < ctx.coded {
            let div = (ctx.coded - i).min(3) as i32;
            let value = ctx.pulse_bits[i] + ctx.balance / div;
            let upper = (ctx.total8 - t - 1 + 1).min(16383).max(0);
            value.max(0).min(upper)
        } else {
            0
        };
        let p = ctx.position(i);
        let band_at = p;
        if (p >= n || i == start + 1) && (ctx.may_move || ctx.source == 0) {
            ctx.source = i;
        }

        // RFC 8251 hybrid second-band folding.
        if !ctx.extra && i == start + 1 {
            let n1 = (BAND_EDGES[i] - BAND_EDGES[i - 1]) * m;
            let n2 = n;
            if n1 != n2 && 2 * n1 >= n2 {
                let from = 2 * n1 - n2;
                for c in 0..2 {
                    if c == 1 && !ctx.dual {
                        continue;
                    }
                    if n1 <= fold[c].len() && n2 <= fold[c].len() {
                        fold[c].copy_within(from..n1, n1);
                    }
                }
            }
        }

        let mut folding_has = [false, false];
        let mut fold_from = 0usize;
        let mut fills = [0u32; 2];
        let folding_enabled =
            ctx.source > 0 && (ctx.spread != 3 || ctx.blocks > 1 || ctx.tf_change[i] < 0);
        if folding_enabled {
            fold_from = ctx.position(ctx.source).saturating_sub(n);
            let mut first = ctx.source.saturating_sub(1).max(start);
            while first > start && ctx.position(first) > fold_from {
                first -= 1;
            }
            let mut last = ctx.source;
            while last < i && ctx.position(last) < fold_from + n {
                last += 1;
            }
            for c in 0..channels {
                let mut fill = 0u32;
                for mask_band in first..last {
                    fill |= ctx.masks[c][mask_band];
                }
                fills[c] = fill;
                if fold_from + n <= fold[c].len() {
                    folding_has[c] = true;
                }
            }
        } else {
            let all = if ctx.blocks >= 32 {
                u32::MAX
            } else {
                (1u32 << ctx.blocks) - 1
            };
            fills = [all, all];
        }

        let dual_blend = ctx.dual && i == ctx.intensity;
        if dual_blend {
            ctx.dual = false;
        }

        let mut xb = 0i32;
        if let Some(x) = ctx.xr.as_deref_mut() {
            let xt = x.tell_frac() as i32;
            if i > start {
                ctx.x_balance += ctx.x_bits[i - 1] - (xt - ctx.last_xt);
            }
            ctx.last_xt = xt;
            if i < ctx.coded {
                let div = (ctx.coded - i).min(3) as i32;
                xb = (ctx.x_total - xt)
                    .min(ctx.x_bits[i] + ctx.x_balance / div)
                    .clamp(0, 16383);
            }
        }
        let spec_at = if ctx.extra {
            (100 + 10 * i) * m
        } else {
            BAND_EDGES[i] * m
        };
        if ctx.dual {
            let bhalf = b / 2;
            for c in 0..channels {
                let dest = &mut spectrum[c][spec_at..spec_at + n];
                let mask = ctx.decode_one(
                    i,
                    n,
                    bhalf,
                    xb / 2,
                    ctx.blocks,
                    ctx.tf_change[i],
                    1.0,
                    fills[c],
                    if folding_has[c] {
                        Some(&fold[c][fold_from..fold_from + n])
                    } else {
                        None
                    },
                    dest,
                    &mut remaining,
                );
                let at = band_at;
                if i + 1 != end && at + n <= fold[c].len() {
                    let norm = sqrt_n(n);
                    for j in 0..n {
                        fold[c][at + j] = dest[j] * norm;
                    }
                }
                ctx.masks[c][i] = mask;
            }
        } else if channels == 2 {
            let both_fill = fills[0] | fills[1];
            let (left_vec, right_vec) = spectrum.split_at_mut(1);
            let left_slice = &mut left_vec[0][spec_at..spec_at + n];
            let right_slice = &mut right_vec[0][spec_at..spec_at + n];
            let mask = ctx.decode_stereo(
                i,
                n,
                b / 1,
                xb,
                ctx.blocks,
                both_fill,
                if folding_has[0] {
                    Some(&fold[0][fold_from..fold_from + n])
                } else {
                    None
                },
                left_slice,
                right_slice,
                &mut fold_scratch[..n],
                &mut remaining,
            );
            let fold_at = band_at;
            if i + 1 != end && fold_at + n <= fold[0].len() {
                fold[0][fold_at..fold_at + n].copy_from_slice(&fold_scratch[..n]);
            }
            ctx.masks[0][i] = mask;
            ctx.masks[1][i] = mask;
        } else {
            let dest = &mut spectrum[0][spec_at..spec_at + n];
            let mask = ctx.decode_one(
                i,
                n,
                b,
                xb,
                ctx.blocks,
                ctx.tf_change[i],
                1.0,
                fills[0],
                if folding_has[0] {
                    Some(&fold[0][fold_from..fold_from + n])
                } else {
                    None
                },
                dest,
                &mut remaining,
            );
            let at = band_at;
            if i + 1 != end && at + n <= fold[0].len() {
                let norm = sqrt_n(n);
                for j in 0..n {
                    fold[0][at + j] = dest[j] * norm;
                }
            }
            ctx.masks[0][i] = mask;
            ctx.masks[1][i] = mask;
        }
        if dual_blend {
            let upto = band_at.min(fold[0].len()).min(fold[1].len());
            for j in 0..upto {
                fold[0][j] = 0.5 * (fold[0][j] + fold[1][j]);
            }
        }
        ctx.balance += ctx.pulse_bits[i] + t;
        ctx.may_move = b > 8 * n as i32;
        b = 0;
        let _ = b;
    }
    (ctx.masks, ctx.seed)
}
