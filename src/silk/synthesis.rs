//! SILK excitation and short-term/long-term synthesis.

use super::arith::{lim16, lim32, mul16, next, ratio, recip, rnd, wrap16};
use super::filters::{lsf_to_filter, shrink16, MAX_LSF};
use super::params::FrameParams;
use super::state::{ChannelState, SignalType};
use super::tables::EXCITATION_OFFSET;

pub struct SynthesisResult {
    pub samples: Vec<i32>,
    pub a1: [i32; MAX_LSF],
    pub last_lag: usize,
    pub last_signal: SignalType,
}

pub fn synthesize(channel: &mut ChannelState, p: &FrameParams) -> SynthesisResult {
    let d = if p.wide { 16 } else { 10 };
    let m = channel.history.len();
    let n = p.n;
    let s_count = p.subframes;
    let interpolate_a0 = p.lsf_interpolation < 4 && !channel.first;

    let a1 = lsf_to_filter(&p.lsf, p.wide);
    let a0 = if s_count == 2 || !interpolate_a0 {
        a1
    } else {
        let mut interpolated = [0i32; MAX_LSF];
        for k in 0..d {
            interpolated[k] = channel.last_lsf[k]
                + ((p.lsf_interpolation as i32 * (p.lsf[k] - channel.last_lsf[k])) >> 2);
        }
        lsf_to_filter(&interpolated, p.wide)
    };
    let mut a0 = a0;
    let mut a1 = a1;
    if channel.was_lost {
        shrink16(&mut a0[..d], 63570);
        shrink16(&mut a1[..d], 63570);
    }
    channel.last_lsf = p.lsf;

    // Excitation, Q14.  The store is deliberately only overwritten for the
    // samples in this frame; PLC uses the older tail as well.
    let mut seed = p.seed;
    let offset = EXCITATION_OFFSET[p.signal_type.index()][p.offset_type];
    for i in 0..n {
        seed = next(seed);
        let q = p.q[i];
        let mut e = (q << 14)
            .wrapping_sub(if q > 0 { 1280 } else { 0 })
            .wrapping_add(if q < 0 { 1280 } else { 0 })
            .wrapping_add(offset << 4);
        if seed < 0 {
            e = e.wrapping_neg();
        }
        seed = seed.wrapping_add(q);
        channel.excitation[i] = e;
    }

    if channel.history.len() != m || m == 0 {
        channel.history = vec![0; (channel.rate as usize * 20) / 1000];
    }
    let m = channel.history.len();
    channel.history.resize(m + n, 0);
    let mut z = [0i32; 640];
    z[m - 16..m].copy_from_slice(&channel.filter_memory);
    let mut r = [0i32; 640];

    let was_lost = channel.was_lost;
    let previous_signal = channel.last_signal;
    let previous_lag = channel.last_lag;
    let mut last_lag = 0usize;
    let mut last_signal = p.signal_type;

    for s in 0..s_count {
        let start = m + s * (n / s_count);
        let len = n / s_count;
        let end = start + len;
        let k_gain = p.gains[s];
        let adj = if k_gain != channel.last_gain {
            let adj = ratio(channel.last_gain, k_gain);
            for j in start - 16..start {
                z[j] = mul16(adj, z[j]);
            }
            adj
        } else {
            65536
        };
        channel.last_gain = k_gain;

        let transition =
            was_lost && previous_signal.voiced() && !p.signal_type.voiced() && (s == 0 || s == 1);
        let voiced = p.signal_type.voiced() || transition;
        let lag = if transition { previous_lag } else { p.lag[s] };
        let mut b = if transition {
            [0, 0, 4096, 0, 0]
        } else if p.signal_type.voiced() {
            p.ltp_filters[s]
        } else {
            [0; 5]
        };
        if !voiced {
            b = [0; 5];
        }
        let a = if s < 2 { &a0 } else { &a1 };

        if voiced {
            let h = lag + 2;
            let recompute = s == 0 || (s == 2 && interpolate_a0);
            if recompute {
                let mut v = recip(k_gain, 47);
                if s == 0 {
                    let scale = if transition { 0 } else { p.ltp_scale };
                    v = mul16(v, scale) << 2;
                }
                for i in start - h..start {
                    let prev = &channel.history[i - d..i];
                    let mut sum = 0i32;
                    match d {
                        10 => {
                            for k in 0..10 {
                                sum = sum.wrapping_add(a[k].wrapping_mul(prev[9 - k]));
                            }
                        }
                        16 => {
                            for k in 0..16 {
                                sum = sum.wrapping_add(a[k].wrapping_mul(prev[15 - k]));
                            }
                        }
                        _ => {
                            for k in 0..d {
                                sum = sum.wrapping_add(a[k].wrapping_mul(prev[d - 1 - k]));
                            }
                        }
                    }
                    let x = (channel.history[i] << 12).wrapping_sub(sum);
                    r[i] = mul16(v, lim16(rnd(x, 12)));
                }
            } else if adj != 65536 {
                for i in start - h..start {
                    r[i] = mul16(adj, r[i]);
                }
            }
        }

        let mut a_rev = [0i32; 16];
        for k in 0..d {
            a_rev[k] = a[d - 1 - k];
        }
        #[cfg(target_arch = "riscv64")]
        let use_rvv_lpc = crate::simd::rvv_available();
        let gain6 = k_gain >> 6;
        macro_rules! lpc_step {
            ($d:expr, $seed:expr, $i:expr, $x:expr) => {{
                let filter_sum = {
                    #[cfg(target_arch = "riscv64")]
                    {
                        if use_rvv_lpc {
                            crate::simd::silk_lpc_dot_rvv_ready(
                                &z[$i - $d..$i],
                                &a_rev[..$d],
                                $seed,
                            )
                        } else {
                            let mut sum: i32 = $seed;
                            for k in 0..$d {
                                sum = sum.wrapping_add(
                                    ((z[$i - $d + k] as i64 * a_rev[k] as i64) >> 16) as i32,
                                );
                            }
                            sum
                        }
                    }
                    #[cfg(not(target_arch = "riscv64"))]
                    {
                        let mut sum: i32 = $seed;
                        for k in 0..$d {
                            sum = sum.wrapping_add(
                                ((z[$i - $d + k] as i64 * a_rev[k] as i64) >> 16) as i32,
                            );
                        }
                        sum
                    }
                };
                let filter_sum = filter_sum.clamp(-(1 << 27), (1 << 27) - 1);
                z[$i] = lim32($x as i64 + (filter_sum as i64) * 16);
                channel.history[$i] = lim16(rnd(mul16(z[$i], gain6), 8));
            }};
        }
        macro_rules! filter_loop {
            ($d:expr, $seed:expr) => {{
                if voiced {
                    for i in start..end {
                        let mut x = channel.excitation[i - m];
                        let at = i + 2 - lag;
                        let mut lt = 2i32;
                        for j in 0..5 {
                            lt = lt.wrapping_add(mul16(r[at - j], b[j]));
                        }
                        x = x.wrapping_add(lt.wrapping_shl(1));
                        r[i] = x.wrapping_shl(1);
                        lpc_step!($d, $seed, i, x);
                    }
                } else {
                    for i in start..end {
                        let x = channel.excitation[i - m];
                        lpc_step!($d, $seed, i, x);
                    }
                }
            }};
        }
        if d == 10 {
            filter_loop!(10, 5);
        } else {
            filter_loop!(16, 8);
        }
        if voiced {
            last_lag = lag;
            last_signal = SignalType::Voiced;
        } else {
            last_lag = 0;
            last_signal = p.signal_type;
        }
    }

    let total = m + n;
    channel.filter_memory.copy_from_slice(&z[total - 16..total]);
    let samples = channel.history[m..total].to_vec();
    channel.history.copy_within(total - m..total, 0);
    channel.history.truncate(m);
    SynthesisResult {
        samples,
        a1,
        last_lag,
        last_signal,
    }
}

/// Apply the stereo delay and mid/side mixing for one synthesized frame.
pub fn mix_frame(
    mid: &[i32],
    side: Option<&[i32]>,
    previous_mid: [i32; 2],
    previous_side: [i32; 2],
    previous_weights: [i32; 2],
    weights: [i32; 2],
    fs_khz: u32,
    stereo_output: bool,
) -> (Vec<i32>, Vec<i32>, [i32; 2], [i32; 2]) {
    let n = mid.len();
    let zero_side;
    let side_samples = match side {
        Some(s) => s,
        None => {
            zero_side = vec![0i32; n];
            &zero_side
        }
    };
    let mid_history = last_two(previous_mid, mid);
    let side_history = last_two(previous_side, side_samples);
    let mut left = vec![0i32; n];
    let mut right = vec![0i32; n];
    if !stereo_output {
        for i in 0..n {
            let value = if i == 0 { previous_mid[1] } else { mid[i - 1] };
            left[i] = value;
            right[i] = value;
        }
        return (left, right, mid_history, side_history);
    }

    let j_len = 8 * fs_khz as usize;
    let d = 65536 / j_len.max(1) as i32;
    for i in 0..n {
        let mid_prev1 = if i == 0 { previous_mid[1] } else { mid[i - 1] };
        let mid_prev2 = if i == 0 {
            previous_mid[0]
        } else if i == 1 {
            previous_mid[1]
        } else {
            mid[i - 2]
        };
        let side_prev1 = if i == 0 {
            previous_side[1]
        } else {
            side_samples[i - 1]
        };
        let (w0, w1) = if i < j_len {
            let step0 = rnd(
                wrap16(weights[0].wrapping_sub(previous_weights[0])).wrapping_mul(d),
                16,
            );
            let step1 = rnd(
                wrap16(weights[1].wrapping_sub(previous_weights[1])).wrapping_mul(d),
                16,
            );
            (
                previous_weights[0].wrapping_add((i as i32 + 1).wrapping_mul(step0)),
                previous_weights[1].wrapping_add((i as i32 + 1).wrapping_mul(step1)),
            )
        } else {
            (weights[0], weights[1])
        };
        let w0 = wrap16(w0);
        let w1 = wrap16(w1);
        let t = mid_prev2
            .wrapping_add(2i32.wrapping_mul(mid_prev1))
            .wrapping_add(mid[i])
            .wrapping_shl(9);
        let side_term = side_prev1.wrapping_shl(8);
        let s = side_term
            .wrapping_add(mul16(t, w0))
            .wrapping_add(mul16(mid_prev1.wrapping_shl(11), w1));
        let s = lim16(rnd(s, 8));
        left[i] = lim16(mid_prev1.wrapping_add(s));
        right[i] = lim16(mid_prev1.wrapping_sub(s));
    }
    (left, right, mid_history, side_history)
}

fn last_two(previous: [i32; 2], current: &[i32]) -> [i32; 2] {
    if current.len() >= 2 {
        [current[current.len() - 2], current[current.len() - 1]]
    } else if current.len() == 1 {
        [previous[1], current[0]]
    } else {
        previous
    }
}
