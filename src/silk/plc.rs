//! SILK packet loss concealment, comfort noise and fade-in.

use super::arith::{div, energy, lim16, lim32, mul16, next, recip, rnd, root, wrap16};
use super::filters::{gain_ok, lsf_to_filter, shrink16, MAX_LSF};
use super::params::FrameParams;
use super::state::{ChannelState, SignalType};
use super::synthesis::SynthesisResult;

pub fn after_good(channel: &mut ChannelState, p: &FrameParams, result: &mut SynthesisResult) {
    let fs = channel.rate / 1000;
    let wide = p.wide;
    let d = if wide { 16 } else { 10 };
    channel.plc.new_rate_n(channel.rate, p.n, wide);

    if p.signal_type.voiced() {
        let last_lag = p.lag[p.subframes - 1];
        let mut best = 0i32;
        let mut found = false;
        for j in 0..p.subframes {
            if j * (p.n / p.subframes) >= last_lag {
                break;
            }
            let s = p.subframes - 1 - j;
            let sum = p.ltp_filters[s]
                .iter()
                .fold(0i32, |a, &b| a.wrapping_add(b));
            if sum > 0 && (!found || sum > best) {
                best = sum;
                found = true;
                channel.plc.lag_estimate = (p.lag[s] as i32) << 8;
            }
        }
        channel.plc.long_term_gain = if found { best } else { 0 };
        let g = channel.plc.long_term_gain;
        if g < 11469 {
            let factor = wrap16(div(11469 << 10, g.max(1)));
            channel.plc.long_term_gain = (((wrap16(g) as i64) * (factor as i64)) >> 10) as i32;
        } else if g > 15565 {
            let factor = div(15565 << 14, g);
            channel.plc.long_term_gain = (((g as i64) * (factor as i64)) >> 14) as i32;
        }
    } else {
        channel.plc.long_term_gain = 0;
        channel.plc.lag_estimate = (18 * fs as i32) << 8;
    }
    channel.plc.filter = result.a1;
    channel.plc.last_ltp_scale = if p.signal_type.voiced() {
        p.ltp_scale
    } else {
        0
    };
    channel.plc.last_gains = [p.gains[p.subframes - 2], p.gains[p.subframes - 1]];
    channel.plc.subframe_len = p.n / p.subframes;
    channel.plc.subframe_count = p.subframes;
    channel.plc.loss_count = 0;

    if p.signal_type == SignalType::Inactive {
        learn_comfort_noise(channel, p, d);
    }
    // The oldest d entries are the first entries in our contiguous memory.
    channel.plc.noise_filter_memory[..d].fill(0);

    if channel.was_lost {
        fade_in(channel, &mut result.samples);
        channel.was_lost = false;
    }
}

fn learn_comfort_noise(channel: &mut ChannelState, p: &FrameParams, d: usize) {
    for k in 0..d {
        let c = channel.plc.noise_lsf[k];
        channel.plc.noise_lsf[k] = c.wrapping_add(mul16(p.lsf[k] - c, 16348));
    }
    let mut largest = 0usize;
    for s in 1..p.subframes {
        if p.gains[s] > p.gains[largest] {
            largest = s;
        }
    }
    let n = p.n / p.subframes;
    let move_count = (p.subframes - 1) * n;
    channel.plc.noise_excitation.copy_within(0..move_count, n);
    let from = largest * n;
    channel.plc.noise_excitation[..n].copy_from_slice(&channel.excitation[from..from + n]);
    for s in 0..p.subframes {
        let k = p.gains[s];
        let ng = channel.plc.noise_gain;
        channel.plc.noise_gain = ng.wrapping_add(mul16(k.wrapping_sub(ng), 4634));
        if mul16(channel.plc.noise_gain, 46396) > k {
            channel.plc.noise_gain = k;
        }
    }
}

fn fade_in(channel: &mut ChannelState, samples: &mut [i32]) {
    let (mut e, mut es) = energy(samples);
    let (mut c, mut cs) = channel.plc.conceal_energy;
    if es > cs {
        c >>= es - cs;
        cs = es;
    } else if cs > es {
        e >>= cs - es;
        es = cs;
    }
    let _ = (es, cs);
    if e <= c {
        return;
    }
    // lead(c)-1, with c positive in this branch.
    let shift = (c as u32).leading_zeros().saturating_sub(1);
    c = c.wrapping_shl(shift);
    e >>= (24i32 - shift as i32).max(0) as u32;
    let mut gain = root(div(c, e.max(1))).wrapping_shl(4);
    let slope = div(65536i32.wrapping_sub(gain), samples.len() as i32).wrapping_shl(2);
    for sample in samples.iter_mut() {
        *sample = lim16(mul16(gain, *sample));
        gain = gain.wrapping_add(slope);
        if gain > 65536 {
            break;
        }
    }
}

/// Conceal one SILK frame.  The returned samples are before stereo mixing and
/// resampling, and include comfort noise but not the post-loss fade.
pub fn conceal(
    channel: &mut ChannelState,
    fs_khz: u32,
    n: usize,
    subframes: usize,
    wide: bool,
) -> Vec<i32> {
    let d = if wide { 16 } else { 10 };
    channel.plc.new_rate_n(channel.rate, n, wide);
    let m = channel.history.len();
    let subframe_len = n / subframes;
    let k0 = channel.plc.last_gains[0];
    let k1 = channel.plc.last_gains[1];

    let block0_start = (subframes - 2) * subframe_len;
    let block1_start = (subframes - 1) * subframe_len;
    let u0 = noise_source_block(&channel.excitation, block0_start, subframe_len, k0);
    let u1 = noise_source_block(&channel.excitation, block1_start, subframe_len, k1);
    let (e0, s0) = energy(&u0);
    let (e1, s1) = energy(&u1);
    let stored_n = channel.plc.subframe_len;
    let stored_s = channel.plc.subframe_count;
    let start = if (e0 >> s1) < (e1 >> s0) {
        (stored_s - 1) * stored_n
    } else {
        stored_s * stored_n
    };
    let start = (start as i32 - 128).max(0) as usize;

    let first = channel.plc.loss_count == 0;
    let ah = if first { 32440 } else { 31130 };
    let voiced = channel.last_signal.voiced();
    let mut an = match (first, voiced) {
        (true, true) => 31130,
        (true, false) => 32440,
        (false, true) => 26214,
        (false, false) => 29491,
    };
    if channel.first {
        channel.plc.filter = [0; MAX_LSF];
    }
    shrink16(&mut channel.plc.filter[..d], 64881);
    let mut q = channel.plc.noise_level;
    if first {
        q = 16384;
        if voiced {
            q = 3277.max(16384 - channel.plc.long_term_gain);
            q = ((q as i64 * channel.plc.last_ltp_scale as i64) >> 14) as i32;
        } else {
            let z = gain_ok(&channel.plc.filter[..d], wide)
                .clamp(1 << 22, 1 << 27)
                .wrapping_mul(8);
            an = (mul16(z, an) >> 14) as i32;
        }
    }
    channel.plc.noise_level = q;

    let mut lag = rnd(channel.plc.lag_estimate, 8).max(0) as usize;
    let h = lag + 2;
    let mut y = vec![0i32; m + n];
    y[..m].copy_from_slice(&channel.history);
    let mut r = vec![0i32; m + n];
    let v = recip(k1, 46).min((1 << 30) - 1);
    for i in m - h..m {
        let mut sum = 0i32;
        for k in 0..d {
            sum = sum.wrapping_add(channel.plc.filter[k].wrapping_mul(y[i - 1 - k]));
        }
        let x = (y[i] << 12).wrapping_sub(sum);
        r[i] = mul16(v, lim16(rnd(x, 12)));
    }

    let mut x = vec![0i32; n];
    let mut g = channel.plc.long_term_gain;
    for s in 0..subframes {
        let begin = m + s * subframe_len;
        for i in begin..begin + subframe_len {
            let p = 2i32.wrapping_add(mul16(r[i - lag], g));
            channel.plc.random_seed1 = next(channel.plc.random_seed1);
            let at = start + ((channel.plc.random_seed1 >> 25) & 127) as usize;
            let noise = channel.excitation[at.min(319)];
            let value = p.wrapping_add(mul16(noise, q)).wrapping_shl(2);
            x[i - m] = value;
            r[i] = value;
        }
        g = ((ah as i64 * g as i64) >> 15) as i32;
        q = ((q as i64 * an as i64) >> 15) as i32;
        channel.plc.noise_level = q;
        channel.plc.lag_estimate = channel
            .plc
            .lag_estimate
            .wrapping_add(mul16(channel.plc.lag_estimate, 655));
        channel.plc.lag_estimate = channel.plc.lag_estimate.min((18 * fs_khz as i32) << 8);
        lag = rnd(channel.plc.lag_estimate, 8).max(0) as usize;
    }

    let mut z = vec![0i32; m + n];
    z[m - 16..m].copy_from_slice(&channel.filter_memory);
    for i in 0..n {
        let at = m + i;
        let mut sum = (d / 2) as i32;
        for k in 0..d {
            sum = sum.wrapping_add(mul16(z[at - 1 - k], channel.plc.filter[k]));
        }
        sum = sum.clamp(-(1 << 27), (1 << 27) - 1);
        z[at] = lim32(x[i] as i64 + (sum as i64) * 16);
        y[at] = lim16(rnd(mul16(z[at], k1 >> 6), 8));
    }
    channel.filter_memory.copy_from_slice(&z[m + n - 16..m + n]);
    channel.history.clear();
    channel.history.extend_from_slice(&y[m + n - m..m + n]);
    channel.last_lag = lag;
    channel.plc.loss_count = channel.plc.loss_count.wrapping_add(1);

    add_comfort_noise(channel, &mut y[m..m + n], q, k1, n, wide);
    let output = y[m..m + n].to_vec();
    channel.plc.conceal_energy = energy(&output);
    channel.was_lost = true;
    output
}

fn noise_source_block(excitation: &[i32; 320], start: usize, len: usize, gain: i32) -> Vec<i32> {
    let mut out = Vec::with_capacity(len);
    for i in start..start + len {
        let at = i.min(319);
        out.push(lim16(wrap32_for_plc(mul16(excitation[at], gain >> 6)) >> 8));
    }
    out
}

#[inline]
fn wrap32_for_plc(x: i32) -> i32 {
    x
}

fn add_comfort_noise(
    channel: &mut ChannelState,
    output: &mut [i32],
    q: i32,
    k1: i32,
    n: usize,
    wide: bool,
) {
    let d = if wide { 16 } else { 10 };
    let a = mul16(q, k1);
    let c = channel.plc.noise_gain;
    let level = if a >= (1 << 21) || c > (1 << 23) {
        let x =
            ((c >> 16) as i64 * (c >> 16) as i64) - (((a >> 16) as i64 * (a >> 16) as i64) << 5);
        root_wide(x).wrapping_shl(16)
    } else {
        let x = mul16(c, c) as i64 - ((mul16(a, a) as i64) << 5);
        root_wide(x).wrapping_shl(8)
    };
    let mut mask = 255usize;
    while mask > n {
        mask >>= 1;
    }
    let noise_filter = lsf_to_filter(&channel.plc.noise_lsf, wide);
    let mut nz = vec![0i32; 16 + n];
    nz[..16].copy_from_slice(&channel.plc.noise_filter_memory);
    for i in 0..n {
        channel.plc.random_seed2 = next(channel.plc.random_seed2);
        let at = ((channel.plc.random_seed2 >> 24) & mask as i32) as usize;
        let x = channel.plc.noise_excitation[at.min(319)];
        let pos = 16 + i;
        let mut sum = (d / 2) as i32;
        for k in 0..d {
            sum = sum.wrapping_add(mul16(nz[pos - 1 - k], noise_filter[k]));
        }
        sum = sum.clamp(-(1 << 27), (1 << 27) - 1);
        nz[pos] = lim32(x as i64 + (sum as i64) * 16);
        let noise = lim16(rnd(mul16(nz[pos], level >> 6), 8));
        output[i] = lim16(output[i].wrapping_add(noise));
    }
    channel
        .plc
        .noise_filter_memory
        .copy_from_slice(&nz[16 + n - 16..16 + n]);
}

fn root_wide(x: i64) -> i32 {
    // The specification's root input is a signed 32-bit value; products
    // leaving that range wrap before the approximation is evaluated.
    root(x as i32)
}
