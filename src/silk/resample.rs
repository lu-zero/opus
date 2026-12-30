//! SILK's integer resamplers (synthesis section 4).

use super::arith::{lim16, mul16, rnd, rnd64};
use super::tables::{
    RESAMPLER_UP, RSD_12_8_FIR, RSD_12_8_RECURSIVE, RSD_16_12_FIR, RSD_16_12_RECURSIVE,
    RSD_16_8_FIR, RSD_16_8_RECURSIVE,
};

#[derive(Clone, Debug)]
pub struct Resampler {
    fs: u32,
    fo: u32,
    delay: usize,
    delay_line: Vec<i32>,
    // The doubled-rate signal and the recursive downsampler signal include
    // zero padding so that negative indices are well defined at the start.
    h_hist: Vec<i32>,
    y_hist: Vec<i32>,
    up_state: [[i32; 3]; 2],
    down_state: [i32; 2],
}

impl Resampler {
    pub fn new() -> Self {
        Self {
            fs: 0,
            fo: 0,
            delay: 0,
            delay_line: Vec::new(),
            h_hist: Vec::new(),
            y_hist: Vec::new(),
            up_state: [[0; 3]; 2],
            down_state: [0; 2],
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn ensure_rate(&mut self, fs: u32, fo: u32) {
        if self.fs == fs && self.fo == fo {
            return;
        }
        self.fs = fs;
        self.fo = fo;
        self.delay = delay(fs, fo);
        self.delay_line = vec![0; self.delay];
        self.h_hist = if fo > fs { vec![0; 8] } else { Vec::new() };
        let e = downsampler_shape(fs, fo)
            .map(|shape| shape.width())
            .unwrap_or(0);
        self.y_hist = if fo < fs { vec![0; 2 * e] } else { Vec::new() };
        self.up_state = [[0; 3]; 2];
        self.down_state = [0; 2];
    }

    /// Resample one SILK frame.  The input and output are at `fs` and `fo`
    /// Hz respectively; all rates are in kHz in the specification tables.
    pub fn process(&mut self, input: &[i32], fs: u32, fo: u32) -> Vec<i32> {
        self.ensure_rate(fs, fo);
        let delayed = self.delay_input(input);
        if fs == fo {
            return delayed;
        }
        if fo == 2 * fs {
            let mut h = Vec::with_capacity(2 * delayed.len());
            for &x in &delayed {
                Self::double_sample(&mut self.up_state, x, &mut h);
            }
            return h;
        }
        if fo > fs {
            let base = self.h_hist.len();
            for &x in &delayed {
                Self::double_sample(&mut self.up_state, x, &mut self.h_hist);
            }
            let n_out = delayed.len() * fo as usize / fs as usize;
            let mut out = Vec::with_capacity(n_out);
            for n in 0..n_out {
                let numerator = 2 * n * fs as usize;
                let j = numerator / fo as usize;
                let rem = numerator % fo as usize;
                let f = (12 * rem / fo as usize) as usize;
                let mut v = 0i64;
                for k in 0..4 {
                    let a = h_index(&self.h_hist, base, j as isize - 8 + k as isize);
                    let b = h_index(&self.h_hist, base, j as isize - 1 - k as isize);
                    v += self.h_hist[a] as i64 * super::tables::RESAMPLER_FRACTION[f][k] as i64;
                    v +=
                        self.h_hist[b] as i64 * super::tables::RESAMPLER_FRACTION[11 - f][k] as i64;
                }
                out.push(lim16(rnd64(v, 15) as i32));
            }
            return out;
        }

        let shape = downsampler_shape(fs, fo).unwrap();
        let recursive = shape.recursive();
        let e = shape.width();
        let q = shape.rows();
        let base = self.y_hist.len();
        for &x in &delayed {
            let y = self.down_state[0].wrapping_add(x << 8);
            let z = y.wrapping_shl(2);
            let old_m1 = self.down_state[1];
            self.down_state[0] = old_m1.wrapping_add(mul16(z, recursive[0]));
            self.down_state[1] = mul16(z, recursive[1]);
            self.y_hist.push(y);
        }
        let n_out = delayed.len() * fo as usize / fs as usize;
        let mut out = Vec::with_capacity(n_out);
        for n in 0..n_out {
            let numerator = n * fs as usize;
            let j = numerator / fo as usize;
            let rem = numerator % fo as usize;
            let f = (q * rem / fo as usize) as usize;
            let mut v = 0i32;
            if q == 1 {
                for k in 0..e {
                    let a = y_index(&self.y_hist, base, j as isize - 2 * e as isize + k as isize);
                    let b = y_index(&self.y_hist, base, j as isize - 1 - k as isize);
                    let sum = self.y_hist[a].wrapping_add(self.y_hist[b]);
                    v = v.wrapping_add(mul16(sum, shape.row(0)[k]));
                }
            } else {
                for k in 0..e {
                    let a = y_index(&self.y_hist, base, j as isize - 2 * e as isize + k as isize);
                    let b = y_index(&self.y_hist, base, j as isize - 1 - k as isize);
                    v = v.wrapping_add(mul16(self.y_hist[a], shape.row(f)[k]));
                    v = v.wrapping_add(mul16(self.y_hist[b], shape.row(q - 1 - f)[k]));
                }
            }
            out.push(lim16(rnd(v, 6)));
        }
        out
    }

    fn delay_input(&mut self, input: &[i32]) -> Vec<i32> {
        if self.delay == 0 {
            return input.to_vec();
        }
        let mut out = Vec::with_capacity(input.len());
        for &x in input {
            out.push(self.delay_line.remove(0));
            self.delay_line.push(x);
        }
        out
    }

    fn double_sample(up_state: &mut [[i32; 3]; 2], x: i32, h: &mut Vec<i32>) {
        for g in 0..2 {
            let mut y = x << 10;
            for j in 0..3 {
                let old_y = y;
                let u = y.wrapping_sub(up_state[g][j]);
                let xx = mul16(u, RESAMPLER_UP[g][j]).wrapping_add(if j == 2 { u } else { 0 });
                y = up_state[g][j].wrapping_add(xx);
                up_state[g][j] = old_y.wrapping_add(xx);
            }
            h.push(lim16(rnd(y, 10)));
        }
    }
}

fn h_index(_hist: &[i32], base: usize, index: isize) -> usize {
    (base as isize + index) as usize
}

fn y_index(_hist: &[i32], base: usize, index: isize) -> usize {
    (base as isize + index) as usize
}

fn delay(fs: u32, fo: u32) -> usize {
    match (fs, fo) {
        (8, 8) => 4,
        (8, 12) => 0,
        (8, 16) => 2,
        (8, 24) | (8, 48) | (8, 96) => 0,
        (12, 8) => 0,
        (12, 12) => 9,
        (12, 16) => 4,
        (12, 24) => 7,
        (12, 48) | (12, 96) => 4,
        (16, 8) => 0,
        (16, 12) => 3,
        (16, 16) => 12,
        (16, 24) => 7,
        (16, 48) | (16, 96) => 7,
        _ => 0,
    }
}

#[derive(Clone, Copy)]
enum Downsampler {
    D16_12,
    D12_8,
    D16_8,
}

impl Downsampler {
    fn recursive(self) -> &'static [i32; 2] {
        match self {
            Self::D16_12 => &RSD_16_12_RECURSIVE,
            Self::D12_8 => &RSD_12_8_RECURSIVE,
            Self::D16_8 => &RSD_16_8_RECURSIVE,
        }
    }

    fn width(self) -> usize {
        match self {
            Self::D16_8 => 12,
            _ => 9,
        }
    }

    fn rows(self) -> usize {
        match self {
            Self::D16_12 => 3,
            Self::D12_8 => 2,
            Self::D16_8 => 1,
        }
    }

    fn row(self, row: usize) -> &'static [i32] {
        match self {
            Self::D16_12 => &RSD_16_12_FIR[row],
            Self::D12_8 => &RSD_12_8_FIR[row],
            Self::D16_8 => &RSD_16_8_FIR[0],
        }
    }
}

fn downsampler_shape(fs: u32, fo: u32) -> Option<Downsampler> {
    match (fs, fo) {
        (16, 12) => Some(Downsampler::D16_12),
        (12, 8) => Some(Downsampler::D12_8),
        (16, 8) => Some(Downsampler::D16_8),
        _ => None,
    }
}
