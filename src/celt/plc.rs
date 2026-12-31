//! CELT packet-loss concealment (`celt/08-plc.md`).

use super::synth::{comb, synthesize, DEEMPHASIS};
use super::tables::{BAND_EDGES, ENERGY_MEAN};
use super::CeltDecoder;
use crate::error::Error;

impl CeltDecoder {
    pub(crate) fn rebuild_overlap_tail(&mut self) {
        if !self.rebuild_tail {
            return;
        }
        let w = super::pvq::window_ref();
        for c in 0..2 {
            let history = self.synth.history_slice(c);
            let z = self.synth.raw_tail[c];
            let mut u = [0.0f32; 120];
            for n in 0..120 {
                let mut extended = history.clone();
                extended.extend(z.iter().copied());
                let at = history.len() + n;
                u[n] = z[n]
                    - comb(
                        &extended,
                        at,
                        self.synth.post_current.period,
                        self.synth.post_current.gain,
                        self.synth.post_current.tapset,
                    );
            }
            for i in 0..60 {
                self.synth.tails[c][i] = w[i] * u[119 - i] + w[119 - i] * u[i];
            }
        }
        self.rebuild_tail = false;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conceal_step(
        &mut self,
        units: usize,
        start_band: usize,
        end_band: usize,
        stream_channels: usize,
        output_channels: usize,
        output_rate: u32,
        out: &mut [f32],
    ) -> Result<usize, Error> {
        let m = units;
        let lm = m.trailing_zeros() as usize;
        // The method choice uses the loss duration accumulated before this
        // frame, then the frame adds its own duration.
        let use_noise = self.loss_duration >= 40 || start_band != 0 || self.holdoff;
        self.loss_duration = (self.loss_duration + units as u32).min(10000);
        if use_noise {
            self.conceal_noise(
                m,
                lm,
                start_band,
                end_band,
                output_channels,
                output_rate,
                out,
            )
        } else {
            self.conceal_periodic(
                m,
                lm,
                start_band,
                end_band,
                stream_channels,
                output_channels,
                output_rate,
                out,
            )
        }
    }

    fn conceal_noise(
        &mut self,
        m: usize,
        lm: usize,
        start_band: usize,
        end_band: usize,
        output_channels: usize,
        output_rate: u32,
        out: &mut [f32],
    ) -> Result<usize, Error> {
        self.rebuild_overlap_tail();
        let mut decay = m as f32 / 16.0;
        if self.last_kind != super::FrameKind::Noise {
            decay += (self.loss_duration.min(160).max(1)) as f32 / 16.0;
        }
        let n = 120 * m;
        let mut spectrum: [Vec<f32>; 2] = [vec![0.0; n], vec![0.0; n]];
        let mut seed = self.noise_seed;
        for c in 0..output_channels {
            for i in start_band..end_band {
                self.energy[c][i] = self.energy_bg[c][i].max(self.energy[c][i] - decay);
                let w = BAND_EDGES[i + 1] - BAND_EDGES[i];
                let at = BAND_EDGES[i] * m;
                let count = w * m;
                for x in &mut spectrum[c][at..at + count] {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *x = ((seed as i32) >> 20) as f32;
                }
                let energy: f32 = spectrum[c][at..at + count].iter().map(|x| x * x).sum();
                let scale = if energy > 0.0 {
                    1.0 / energy.sqrt()
                } else {
                    0.0
                };
                let amp = crate::simd::fast_exp2(
                    (self.energy[c][i] + ENERGY_MEAN[i] as f32 / 16.0).min(32.0),
                );
                for x in &mut spectrum[c][at..at + count] {
                    *x *= scale * amp;
                }
            }
        }
        self.noise_seed = seed;
        let post_current = self.synth.post_current;
        let samples = synthesize(
            &mut self.synth,
            &spectrum,
            output_channels,
            output_channels,
            lm,
            false,
            output_rate,
            0,
            post_current,
            out,
        );
        self.last_kind = super::FrameKind::Noise;
        self.holdoff = true;
        self.rebuild_tail = false;
        self.last_range = 0;
        self.last_error = false;
        Ok(samples)
    }

    #[allow(clippy::too_many_arguments)]
    fn conceal_periodic(
        &mut self,
        m: usize,
        _lm: usize,
        _start_band: usize,
        _end_band: usize,
        _stream_channels: usize,
        output_channels: usize,
        output_rate: u32,
        out: &mut [f32],
    ) -> Result<usize, Error> {
        let first = self.last_kind != super::FrameKind::Periodic;
        let period = if first {
            let p = period_search(&self.synth, output_channels);
            self.stored_period = p;
            p
        } else {
            self.stored_period.max(100)
        };
        let fade = if first || 120 * self.loss_duration < period {
            1.0
        } else {
            0.8
        };
        let n = 120 * m;
        let mut blocks: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for c in 0..output_channels {
            let history = padded_history(&self.synth, c, 2048.max(2 * period as usize + 24));
            let lpc = if first {
                let lpc = analysis_lpc(&history[history.len() - 1024..], 24);
                self.stored_lpc[c].copy_from_slice(&lpc[..24]);
                lpc
            } else {
                self.stored_lpc[c].to_vec()
            };
            let x = max_x(period);
            let excitation = excitation(&history, x, &lpc);
            let decay = if first {
                let p = period as usize;
                let e1 = 1.0 + excitation[x - p..].iter().map(|v| v * v).sum::<f32>();
                let e2 = 1.0
                    + excitation[x - 2 * p..x - p]
                        .iter()
                        .map(|v| v * v)
                        .sum::<f32>();
                let d = (e1.min(e2) / e2).sqrt();
                self.stored_decay[c] = d;
                d
            } else {
                self.stored_decay[c]
            };
            let long_period = longer_period(&excitation, period as usize);
            let s = extrapolate(
                &history,
                &excitation,
                &lpc,
                period as usize,
                long_period,
                n,
                fade,
                decay,
            );
            blocks[c] = s;
        }

        if self.last_kind == super::FrameKind::Normal {
            for c in 0..output_channels {
                join_periodic(&mut blocks[c], &self.synth, c);
            }
        }
        let d = 48000 / output_rate;
        for c in 0..output_channels {
            let mut history = self.synth.history_slice(c);
            history.extend(blocks[c][..n].iter().copied());
            self.synth.set_history(c, &history);
            self.synth.raw_tail[c].copy_from_slice(&blocks[c][n..n + 120]);
            let mut memory = self.synth.deemphasis[c];
            for i in 0..n {
                let v = blocks[c][i] + memory;
                memory = DEEMPHASIS * v;
                if i % d as usize == 0 {
                    let index = (i / d as usize) * output_channels + c;
                    if index < out.len() {
                        out[index] += v / 32768.0;
                    }
                }
            }
            self.synth.deemphasis[c] = memory;
        }
        self.rebuild_tail = true;
        self.last_kind = super::FrameKind::Periodic;
        self.last_range = 0;
        self.last_error = false;
        Ok(n * output_rate as usize / 48000)
    }
}

fn max_x(period: u32) -> usize {
    (1024usize).max(2 * period as usize)
}

fn padded_history(state: &super::synth::SynthState, channel: usize, at_least: usize) -> Vec<f32> {
    let h = state.history_slice(channel);
    let needed = at_least.max(1024 + 24).max(h.len());
    let mut out = vec![0.0; needed.saturating_sub(h.len())];
    out.extend(h);
    out
}

fn levinson(ac: &[f32], order: usize, limit: f32) -> Vec<f32> {
    let mut a = vec![0.0f32; order];
    if ac[0] <= 1e-10 {
        return a;
    }
    let mut err = ac[0];
    for i in 0..order {
        let mut sum = 0.0;
        for j in 0..i {
            sum += a[j] * ac[i - j];
        }
        let r = -(ac[i + 1] + sum) / err;
        let old = a.clone();
        a[i] = r;
        for j in 0..i {
            a[j] = old[j] + r * old[i - 1 - j];
        }
        err -= r * r * err;
        if err <= limit * ac[0] {
            break;
        }
    }
    a
}

fn autocorrelation(x: &[f32], order: usize) -> Vec<f32> {
    let mut ac = vec![0.0; order + 1];
    for lag in 0..=order {
        ac[lag] = x[lag..]
            .iter()
            .zip(&x[..x.len() - lag])
            .map(|(a, b)| a * b)
            .sum();
    }
    ac[0] *= 1.0001;
    for i in 1..=order {
        ac[i] -= ac[i] * (0.008 * i as f32).powi(2);
    }
    ac
}

fn analysis_lpc(x: &[f32], order: usize) -> Vec<f32> {
    let mut windowed = x.to_vec();
    let w = super::pvq::window_ref();
    for n in 0..120 {
        windowed[n] *= w[n];
        let at = windowed.len() - 1 - n;
        windowed[at] *= w[n];
    }
    levinson(&autocorrelation(&windowed, order), order, 0.001)
}

fn excitation(history: &[f32], x: usize, lpc: &[f32]) -> Vec<f32> {
    let start = history.len() - x;
    let mut e = vec![0.0; x];
    for n in 0..x {
        let at = start + n;
        let mut v = history[at];
        for (j, &a) in lpc.iter().enumerate() {
            if at >= j + 1 {
                v += a * history[at - 1 - j];
            }
        }
        e[n] = v;
    }
    e
}

fn longer_period(e: &[f32], p: usize) -> usize {
    let x = e.len();
    if p == 0 || x < p {
        return p;
    }
    let z = |k: usize| -> f32 {
        let end = x - (k - 1) * p;
        let start = end - p;
        1.0 + e[start..end].iter().map(|v| v * v).sum::<f32>()
    };
    let z1 = z(1);
    let mut k = 2;
    while k <= x / p {
        let zk = z(k);
        if zk < z1 / 4.0 || z1 < zk / 4.0 {
            return p * (k - 1);
        }
        k += 1;
    }
    p * (x / p)
}

fn extrapolate(
    history: &[f32],
    e: &[f32],
    lpc: &[f32],
    period: usize,
    long_period: usize,
    n: usize,
    fade: f32,
    decay: f32,
) -> Vec<f32> {
    let p = long_period.max(1).min(e.len());
    let x = e.len();
    let lx = n + 120;
    let mut s = vec![0.0; lx];
    let mut s1 = 0.0;
    let hist_start = history.len() - x;
    for i in 0..lx {
        let j = i % p;
        let att = fade * decay * decay.powi((i / p) as i32);
        s[i] = att * e[x - p + j];
        let xv = history[hist_start + x - p + j];
        s1 += (att * xv) * (att * xv);
    }
    for i in 0..lx {
        let mut v = s[i];
        for (j, &a) in lpc.iter().enumerate() {
            let index = i as isize - 1 - j as isize;
            let previous = if index >= 0 {
                s[index as usize]
            } else {
                let back = (-index - 1) as usize;
                if back < history.len() {
                    history[history.len() - 1 - back]
                } else {
                    0.0
                }
            };
            v -= a * previous;
        }
        s[i] = v;
    }
    let s2: f32 = s.iter().map(|v| v * v).sum();
    if !(s1 > 0.2 * s2) {
        s.fill(0.0);
    } else if s1 < s2 {
        let ratio = ((s1 + 1.0) / (s2 + 1.0)).sqrt();
        let w = super::pvq::window_ref();
        for i in 0..lx {
            s[i] *= if i < 120 {
                1.0 - w[i] * (1.0 - ratio)
            } else {
                ratio
            };
        }
    }
    let _ = period;
    s
}

fn join_periodic(s: &mut [f32], state: &super::synth::SynthState, channel: usize) {
    let w = super::pvq::window_ref();
    let history = state.history_slice(channel);
    let pf = state.post_previous;
    let mut extended = history.clone();
    extended.extend(s.iter().copied());
    let mut u = [0.0f32; 120];
    for n in 0..120 {
        u[n] = s[n] - comb(&extended, history.len() + n, pf.period, pf.gain, pf.tapset);
    }
    let tail = state.tails[channel];
    for i in 0..60 {
        let v = w[119 - i] * u[119 - i] - w[i] * u[i];
        s[i] = w[119 - i] * tail[i] - w[i] * v;
        s[119 - i] = w[i] * tail[i] + w[119 - i] * v;
    }
    extended = history.clone();
    extended.extend(s.iter().copied());
    for n in 0..120 {
        let at = extended.len() - s.len() + n;
        s[n] += comb(&extended, at, pf.period, pf.gain, pf.tapset);
        extended[history.len() + n] = s[n];
    }
}

fn period_search(state: &super::synth::SynthState, output_channels: usize) -> u32 {
    let mut p = vec![0.0f32; 1024];
    for c in 0..output_channels {
        let x = padded_history(state, c, 2048);
        let x = &x[x.len() - 2048..];
        p[0] += x[1] / 4.0 + x[0] / 2.0;
        for n in 1..1024 {
            p[n] += x[2 * n - 1] / 4.0 + x[2 * n] / 2.0 + x[2 * n + 1] / 4.0;
        }
    }
    let ac = autocorrelation(&p, 4);
    let mut a = levinson(&ac, 4, 0.001);
    for (i, v) in a.iter_mut().enumerate() {
        *v *= 0.9f32.powi(i as i32 + 1);
    }
    let mut white = vec![0.0; p.len()];
    for n in 0..p.len() {
        let at = |k: isize| -> f32 {
            if k < 0 {
                0.0
            } else {
                p[k as usize]
            }
        };
        white[n] = p[n]
            + (a[0] + 0.8) * at(n as isize - 1)
            + (a[1] + 0.8 * a[0]) * at(n as isize - 2)
            + (a[2] + 0.8 * a[1]) * at(n as isize - 3)
            + (a[3] + 0.8 * a[2]) * at(n as isize - 4)
            + 0.8 * a[3] * at(n as isize - 5);
    }
    let p = white;
    let q = &p[360..];
    let mut coarse = [0usize, 1usize];
    let mut best = [f32::NEG_INFINITY; 2];
    for d in 0..=154 {
        let mut c = 0.0f32;
        let mut y = 1.0f32;
        for j in 0..332 {
            let v = p[2 * j + 2 * d];
            c += q[2 * j] * v;
            y += v * v;
        }
        let score = if c > 0.0 {
            c * c / y.max(1.0)
        } else {
            f32::NEG_INFINITY
        };
        if score > best[0] {
            best = [score, best[0]];
            coarse = [d, coarse[0]];
        } else if score > best[1] {
            best[1] = score;
            coarse[1] = d;
        }
    }
    let mut correlations = [0.0f32; 310];
    let mut scores = [f32::NEG_INFINITY; 310];
    for d in 0..=309 {
        if (d as isize - 2 * coarse[0] as isize).abs() > 2
            && (d as isize - 2 * coarse[1] as isize).abs() > 2
        {
            continue;
        }
        let mut c = 0.0f32;
        let mut y = 1.0f32;
        for j in 0..664 {
            c += q[j] * p[j + d];
            y += p[j + d] * p[j + d];
        }
        let c = c.max(-1.0);
        correlations[d] = c;
        if c > 0.0 {
            scores[d] = c * c / y.max(1.0);
        }
    }
    let mut d0 = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for d in 0..=309 {
        if scores[d] > best_score {
            best_score = scores[d];
            d0 = d;
        }
    }
    let mut offset = 0i32;
    if d0 > 0 && d0 < 309 {
        let a = correlations[d0 - 1];
        let b = correlations[d0];
        let c = correlations[d0 + 1];
        if c - a > 0.7 * (b - a) {
            offset = 1;
        } else if a - c > 0.7 * (b - c) {
            offset = -1;
        }
    }
    (720 - (2 * d0 as i32 - offset)).clamp(100, 720) as u32
}
