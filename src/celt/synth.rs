//! Inverse MDCT, overlap-add, post-filter and output-rate conversion.

use std::collections::VecDeque;

use super::tables::BAND_EDGES;

pub const DEEMPHASIS: f32 = 27853.0 / 32768.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostFilter {
    pub period: i32,
    pub gain: f32,
    pub tapset: usize,
}

impl Default for PostFilter {
    fn default() -> Self {
        Self {
            period: 0,
            gain: 0.0,
            tapset: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SynthState {
    pub history: [VecDeque<f32>; 2],
    pub tails: [[f32; 60]; 2],
    pub raw_tail: [[f32; 120]; 2],
    pub post_previous: PostFilter,
    pub post_current: PostFilter,
    pub deemphasis: [f32; 2],
}

impl Default for SynthState {
    fn default() -> Self {
        Self {
            history: [VecDeque::new(), VecDeque::new()],
            tails: [[0.0; 60]; 2],
            raw_tail: [[0.0; 120]; 2],
            post_previous: PostFilter::default(),
            post_current: PostFilter::default(),
            deemphasis: [0.0; 2],
        }
    }
}

impl SynthState {
    pub fn history_slice(&self, channel: usize) -> Vec<f32> {
        self.history[channel].iter().copied().collect()
    }

    pub fn set_history(&mut self, channel: usize, values: &[f32]) {
        let start = values.len().saturating_sub(2048);
        self.history[channel].clear();
        self.history[channel].extend(values[start..].iter().copied());
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
}

fn fft_positive(input: &[Complex]) -> Vec<Complex> {
    let n = input.len();
    if n <= 1 {
        return input.to_vec();
    }
    if n <= 5 {
        let mut out = vec![Complex::default(); n];
        for k in 0..n {
            let mut sum = Complex::default();
            for (j, &x) in input.iter().enumerate() {
                let angle = 2.0 * std::f32::consts::PI * (j * k) as f32 / n as f32;
                let rotation = Complex {
                    re: angle.cos(),
                    im: angle.sin(),
                };
                sum.re += x.re * rotation.re - x.im * rotation.im;
                sum.im += x.re * rotation.im + x.im * rotation.re;
            }
            out[k] = sum;
        }
        return out;
    }
    let p = (2..=n)
        .find(|p| n % p == 0)
        .unwrap_or(n);
    let m = n / p;
    let mut parts = Vec::with_capacity(p);
    for r in 0..p {
        let mut sub = Vec::with_capacity(m);
        for t in 0..m {
            sub.push(input[r + p * t]);
        }
        parts.push(fft_positive(&sub));
    }
    let mut out = vec![Complex::default(); n];
    for k in 0..n {
        let mut sum = Complex::default();
        for r in 0..p {
            let angle = 2.0 * std::f32::consts::PI * (r * k) as f32 / n as f32;
            let rotation = Complex {
                re: angle.cos(),
                im: angle.sin(),
            };
            sum.re += parts[r][k % m].re * rotation.re
                - parts[r][k % m].im * rotation.im;
            sum.im += parts[r][k % m].re * rotation.im
                + parts[r][k % m].im * rotation.re;
        }
        out[k] = sum;
    }
    out
}

/// Inverse MDCT using the formula in `celt/07-synthesis.md` section 2.
pub fn inverse_mdct(x: &[f32]) -> Vec<f32> {
    let h = x.len();
    if h == 0 {
        return Vec::new();
    }
    let nfft = 2 * h;
    let mut input = vec![Complex::default(); nfft];
    for k in 0..h {
        let angle = std::f32::consts::PI * k as f32
            + std::f32::consts::FRAC_PI_2
            + std::f32::consts::PI * (k as f32 + 0.5) / (2.0 * h as f32);
        let rotation = Complex {
            re: angle.cos(),
            im: angle.sin(),
        };
        input[k] = Complex {
            re: x[k] * rotation.re,
            im: x[k] * rotation.im,
        };
    }
    let transformed = fft_positive(&input);
    let mut out = vec![0.0; h];
    for j in 0..h {
        let angle = std::f32::consts::PI * j as f32 / (2.0 * h as f32);
        let outer = Complex {
            re: angle.cos(),
            im: angle.sin(),
        };
        let v = outer.mul(transformed[j]);
        out[j] = v.re;
    }
    out
}

pub fn window() -> [f32; 120] {
    super::pvq::window()
}

#[derive(Clone, Copy)]
struct BandLayout {
    start: usize,
    width: usize,
}

fn layouts(m: usize, extra_bands: usize) -> Vec<BandLayout> {
    let mut result = Vec::with_capacity(21 + extra_bands);
    for i in 0..21 {
        result.push(BandLayout {
            start: BAND_EDGES[i],
            width: BAND_EDGES[i + 1] - BAND_EDGES[i],
        });
    }
    for k in 0..extra_bands.min(14) {
        result.push(BandLayout {
            start: 100 + 10 * k,
            width: 10,
        });
    }
    let _ = m;
    result
}

fn block_spectrum(
    spectrum: &[Vec<f32>; 2],
    channel: usize,
    lm: usize,
    transient: bool,
    block: usize,
    extra_bands: usize,
) -> Vec<f32> {
    let m = 1usize << lm;
    let h = 120 * if transient { 1 } else { m };
    let mut out = vec![0.0; h];
    if !transient {
        out.copy_from_slice(&spectrum[channel][..h]);
        return out;
    }
    for layout in layouts(m, extra_bands) {
        for k in 0..layout.width {
            let source = layout.start * m + k * m + block;
            let target = layout.start + k;
            if source < spectrum[channel].len() && target < h {
                out[target] = spectrum[channel][source];
            }
        }
    }
    out
}

fn taps(tapset: usize) -> (f32, f32, f32) {
    match tapset {
        1 => (0.4638671875, 0.2680664062, 0.0),
        2 => (0.7998046875, 0.1000976562, 0.0),
        _ => (0.3066406250, 0.2170410156, 0.1296386719),
    }
}

pub(crate) fn comb(x: &[f32], n: usize, period: i32, gain: f32, tapset: usize) -> f32 {
    if gain == 0.0 {
        return 0.0;
    }
    let t = period.max(15) as isize;
    let at = |index: isize| -> f32 {
        if index < 0 {
            0.0
        } else {
            x.get(index as usize).copied().unwrap_or(0.0)
        }
    };
    let nn = n as isize;
    let (g0, g1, g2) = taps(tapset);
    gain
        * (g0 * at(nn - t)
            + g1 * (at(nn - t + 1) + at(nn - t - 1))
            + g2 * (at(nn - t + 2) + at(nn - t - 2)))
}

fn filter_segment(
    x: &mut [f32],
    start: usize,
    end: usize,
    from: PostFilter,
    to: PostFilter,
    w: &[f32; 120],
) {
    if end <= start || (from.gain == 0.0 && to.gain == 0.0) {
        return;
    }
    let same = from == to;
    for n in start..end {
        let local = n - start;
        let f = if same || local >= 120 {
            1.0
        } else {
            w[local].powi(2)
        };
        let a = comb(x, n, from.period, from.gain, from.tapset);
        let b = comb(x, n, to.period, to.gain, to.tapset);
        x[n] += (1.0 - f) * a + f * b;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize(
    state: &mut SynthState,
    spectrum: &[Vec<f32>; 2],
    stream_channels: usize,
    output_channels: usize,
    lm: usize,
    transient: bool,
    output_rate: u32,
    extra_bands: usize,
    new_post: PostFilter,
    out: &mut [f32],
) -> usize {
    let m = 1usize << lm;
    let h = 120 * if transient { 1 } else { m };
    let blocks_count = if transient { m } else { 1 };
    let w = window();
    let d = 48000 / output_rate;
    let mut frame: [Vec<f32>; 2] = [Vec::new(), Vec::new()];

    for c in 0..output_channels {
        let source_channel = if stream_channels == 1 {
            0
        } else if output_channels == 1 {
            0
        } else {
            c
        };
        let mut channel_spectrum = spectrum[source_channel].clone();
        if stream_channels == 2 && output_channels == 1 {
            for j in 0..channel_spectrum.len() {
                channel_spectrum[j] = 0.5 * (spectrum[0][j] + spectrum[1][j]);
            }
        }
        // Anti-aliasing is the only rate-conversion filter.
        let cutoff = 120 * m / d as usize;
        if cutoff < channel_spectrum.len() {
            channel_spectrum[cutoff..].fill(0.0);
        }
        let mut channel_out = Vec::with_capacity(h * blocks_count);
        for block in 0..blocks_count {
            let coefficients = block_spectrum(
                &[channel_spectrum.clone(), channel_spectrum.clone()],
                0,
                lm,
                transient,
                block,
                extra_bands,
            );
            let r = inverse_mdct(&coefficients);
            let mut block_out = vec![0.0; h];
            for i in 0..60 {
                block_out[i] = state.tails[c][i] * w[119 - i] - r[59 - i] * w[i];
                block_out[119 - i] =
                    state.tails[c][i] * w[i] + r[59 - i] * w[119 - i];
            }
            for t in 120..h {
                block_out[t] = r[t - 60];
            }
            state.tails[c].copy_from_slice(&r[h - 60..h]);
            channel_out.extend(block_out);
        }
        frame[c] = channel_out;
    }

    let history_len = state.history[0].len();
    let mut all: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    for c in 0..output_channels {
        all[c] = state.history_slice(c);
        all[c].extend(frame[c].iter().copied());
        if lm == 0 {
            filter_segment(
                &mut all[c],
                history_len,
                history_len + 120,
                state.post_previous,
                state.post_current,
                &w,
            );
        } else {
            filter_segment(
                &mut all[c],
                history_len,
                history_len + 120,
                state.post_previous,
                state.post_current,
                &w,
            );
            let frame_end = all[c].len();
            filter_segment(
                &mut all[c],
                history_len + 120,
                frame_end,
                state.post_current,
                new_post,
                &w,
            );
        }
        state.set_history(c, &all[c]);
    }

    if lm == 0 {
        state.post_previous = state.post_current;
    } else {
        state.post_previous = new_post;
    }
    state.post_current = new_post;

    let samples_per_channel = h * blocks_count / d as usize;
    for c in 0..output_channels {
        let mut memory = state.deemphasis[c];
        for n in 0..h * blocks_count {
            let y = all[c][history_len + n];
            let v = y + memory;
            memory = DEEMPHASIS * v;
            if n % d as usize == 0 {
                let index = (n / d as usize) * output_channels + c;
                if index < out.len() {
                    out[index] += v / 32768.0;
                }
            }
        }
        state.deemphasis[c] = memory;
    }
    samples_per_channel
}

#[cfg(test)]
mod tests {
    use super::inverse_mdct;

    #[test]
    fn mdct_matches_direct_formula() {
        for h in [2usize, 4, 6, 8, 10, 12, 20, 60, 120] {
            let x: Vec<f32> = (0..h).map(|k| (k as f32 * 0.37 - 0.4).sin()).collect();
            let got = inverse_mdct(&x);
            for j in 0..h {
                let mut want = 0.0f64;
                for k in 0..h {
                    let angle = std::f64::consts::PI / h as f64
                        * (j as f64 + 0.5 + h as f64)
                        * (k as f64 + 0.5);
                    want += x[k] as f64 * angle.cos();
                }
                assert!((got[j] as f64 - want).abs() < 2e-3, "h={h} j={j} got={} want={want}", got[j]);
            }
        }
    }
}
