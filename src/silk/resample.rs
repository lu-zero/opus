//! SILK's integer resamplers (synthesis section 4).

use std::sync::OnceLock;

use super::arith::{lim16, mul16, rnd};
use super::tables::{
    RESAMPLER_UP, RSD_12_8_FIR, RSD_12_8_RECURSIVE, RSD_16_12_FIR, RSD_16_12_RECURSIVE,
    RSD_16_8_FIR, RSD_16_8_RECURSIVE,
};

/// Combined 8-tap coefficients for the fractional upsampler, indexed by `f`.
///
/// The first four taps multiply `h[lo .. lo+4]`, the last four multiply
/// `h[lo+4 .. lo+8]` (the reversed second filter row).
fn fractional_fir_coefficients() -> &'static [[i16; 8]; 12] {
    static COEFFICIENTS: OnceLock<[[i16; 8]; 12]> = OnceLock::new();
    COEFFICIENTS.get_or_init(|| {
        let mut table = [[0i16; 8]; 12];
        for (f, row) in table.iter_mut().enumerate() {
            for k in 0..4 {
                row[k] = super::tables::RESAMPLER_FRACTION[f][k] as i16;
                row[4 + k] = super::tables::RESAMPLER_FRACTION[11 - f][3 - k] as i16;
            }
        }
        table
    })
}

#[derive(Clone, Debug)]
pub struct Resampler {
    fs: u32,
    fo: u32,
    delay: usize,
    delay_line: Vec<i32>,
    delay_pos: usize,
    // The doubled-rate signal (16-bit samples) and the recursive downsampler
    // signal include zero padding so that negative indices are defined.
    h_hist: Vec<i16>,
    y_hist: Vec<i32>,
    up_state: [[i32; 3]; 2],
    down_state: [i32; 2],
    // Reusable buffers for the decoder's internal path.
    delay_buf: Vec<i32>,
    out_buf: Vec<i32>,
    frac_table: [u8; 97],
}

impl Resampler {
    pub fn new() -> Self {
        Self {
            fs: 0,
            fo: 0,
            delay: 0,
            delay_line: Vec::new(),
            delay_pos: 0,
            h_hist: Vec::new(),
            y_hist: Vec::new(),
            up_state: [[0; 3]; 2],
            down_state: [0; 2],
            delay_buf: Vec::new(),
            out_buf: Vec::new(),
            frac_table: [0; 97],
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
        self.delay_pos = 0;
        self.h_hist = if fo > fs { vec![0i16; 8] } else { Vec::new() };
        let e = downsampler_shape(fs, fo)
            .map(|shape| shape.width())
            .unwrap_or(0);
        self.y_hist = if fo < fs { vec![0; 2 * e] } else { Vec::new() };
        self.up_state = [[0; 3]; 2];
        self.down_state = [0; 2];
        self.delay_buf.clear();
        self.out_buf.clear();
        if fo > fs {
            for (rem, slot) in self.frac_table.iter_mut().enumerate().take(fo as usize) {
                *slot = (12 * rem / fo as usize) as u8;
            }
        }
    }

    /// Resample one SILK frame into the internal reusable output buffer.
    ///
    /// The returned slice is valid until the next call on this resampler.
    /// Unsupported downsampling rate pairs return an empty slice.
    pub fn process_ref(&mut self, input: &[i32], fs: u32, fo: u32) -> &[i32] {
        self.ensure_rate(fs, fo);
        let delayed_buf = if self.delay == 0 {
            None
        } else {
            let mut buf = std::mem::take(&mut self.delay_buf);
            buf.clear();
            buf.reserve(input.len());
            let d = self.delay;
            if input.len() >= d {
                buf.extend_from_slice(&self.delay_line[self.delay_pos..]);
                buf.extend_from_slice(&self.delay_line[..self.delay_pos]);
                buf.extend_from_slice(&input[..input.len() - d]);
                self.delay_line.copy_from_slice(&input[input.len() - d..]);
                self.delay_pos = 0;
            } else {
                let out_ptr = buf.as_mut_ptr();
                for (idx, &x) in input.iter().enumerate() {
                    let v = self.delay_line[self.delay_pos];
                    self.delay_line[self.delay_pos] = x;
                    self.delay_pos += 1;
                    if self.delay_pos == d {
                        self.delay_pos = 0;
                    }
                    unsafe {
                        out_ptr.add(idx).write(v);
                    }
                }
                unsafe {
                    buf.set_len(input.len());
                }
            }
            Some(buf)
        };
        {
            let delayed: &[i32] = match &delayed_buf {
                Some(buf) => buf,
                None => input,
            };
            self.resample_delayed(delayed, fs, fo);
        }
        if let Some(buf) = delayed_buf {
            self.delay_buf = buf;
        }
        &self.out_buf
    }

    /// Resample one SILK frame and return an owned vector.
    ///
    /// The input and output are at `fs` and `fo` Hz respectively; all rates
    /// are in kHz in the specification tables.
    #[allow(dead_code)]
    pub fn process(&mut self, input: &[i32], fs: u32, fo: u32) -> Vec<i32> {
        self.process_ref(input, fs, fo).to_vec()
    }

    fn resample_delayed(&mut self, delayed: &[i32], fs: u32, fo: u32) {
        self.out_buf.clear();
        if fs == fo {
            self.out_buf.extend_from_slice(delayed);
            return;
        }
        if fo == 2 * fs {
            let out = &mut self.out_buf;
            out.reserve(2 * delayed.len());
            let out_ptr = out.as_mut_ptr();
            for (idx, &x) in delayed.iter().enumerate() {
                let pair = Self::double_sample_i32(&mut self.up_state, x);
                unsafe {
                    out_ptr.add(2 * idx).write(pair[0]);
                    out_ptr.add(2 * idx + 1).write(pair[1]);
                }
            }
            unsafe {
                out.set_len(2 * delayed.len());
            }
            return;
        }
        if fo > fs {
            let base = self.h_hist.len();
            self.h_hist.reserve(2 * delayed.len());
            let h_ptr = self.h_hist.as_mut_ptr();
            for (idx, &x) in delayed.iter().enumerate() {
                let pair = Self::double_sample_i16(&mut self.up_state, x);
                unsafe {
                    h_ptr.add(base + 2 * idx).write(pair[0]);
                    h_ptr.add(base + 2 * idx + 1).write(pair[1]);
                }
            }
            unsafe {
                self.h_hist.set_len(base + 2 * delayed.len());
            }
            let fo_usize = fo as usize;
            let n_out = delayed.len() * fo_usize / fs as usize;
            let frac_table = self.frac_table;
            let coefficients = fractional_fir_coefficients();
            #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
            // SAFETY: this is the fixed specification coefficient table, which
            // contains no -32768 entry. The callee validates all other inputs.
            unsafe {
                crate::simd::silk_upsample_fir_bounded(
                    &self.h_hist,
                    base,
                    coefficients,
                    &frac_table,
                    fo_usize,
                    fs as usize,
                    n_out,
                    &mut self.out_buf,
                );
            }
            #[cfg(not(all(target_arch = "powerpc64", feature = "power9")))]
            crate::simd::silk_upsample_fir(
                &self.h_hist,
                base,
                coefficients,
                &frac_table,
                fo_usize,
                fs as usize,
                n_out,
                &mut self.out_buf,
            );
            // Only the last 8 doubled-rate samples are needed by the next
            // frame's lookback window.
            let keep = 8;
            let end = self.h_hist.len();
            if end > keep {
                self.h_hist.copy_within(end - keep..end, 0);
                self.h_hist.truncate(keep);
            }
            return;
        }

        let Some(shape) = downsampler_shape(fs, fo) else {
            self.out_buf.clear();
            return;
        };
        let recursive = shape.recursive();
        let e = shape.width();
        let q = shape.rows();
        let base = self.y_hist.len();
        self.y_hist.reserve(delayed.len());
        let y_ptr = self.y_hist.as_mut_ptr();
        for (idx, &x) in delayed.iter().enumerate() {
            let y = self.down_state[0].wrapping_add(x << 8);
            let z = y.wrapping_shl(2);
            let old_m1 = self.down_state[1];
            self.down_state[0] = old_m1.wrapping_add(mul16(z, recursive[0]));
            self.down_state[1] = mul16(z, recursive[1]);
            unsafe {
                y_ptr.add(base + idx).write(y);
            }
        }
        unsafe {
            self.y_hist.set_len(base + delayed.len());
        }
        let fo_usize = fo as usize;
        let fs_usize = fs as usize;
        let n_out = delayed.len() * fo_usize / fs_usize;
        let out = &mut self.out_buf;
        out.reserve(n_out);
        let out_ptr = out.as_mut_ptr();
        let mut j = 0usize;
        let mut rem = 0usize;
        let y_hist = &self.y_hist;
        if q == 1 {
            let row = shape.row(0);
            for idx in 0..n_out {
                let mut v = 0i32;
                for k in 0..e {
                    let a = base + j - 2 * e + k;
                    let b = base + j - 1 - k;
                    let sum = y_hist[a].wrapping_add(y_hist[b]);
                    v = v.wrapping_add(mul16(sum, row[k]));
                }
                unsafe {
                    out_ptr.add(idx).write(lim16(rnd(v, 6)));
                }
                rem += fs_usize;
                while rem >= fo_usize {
                    rem -= fo_usize;
                    j += 1;
                }
            }
        } else {
            let mut phase = [0usize; 16];
            for (i, slot) in phase.iter_mut().enumerate().take(fo_usize) {
                *slot = q * i / fo_usize;
            }
            for idx in 0..n_out {
                let f = phase[rem];
                let row_f = shape.row(f);
                let row_inv = shape.row(q - 1 - f);
                let mut v = 0i32;
                for k in 0..e {
                    let a = base + j - 2 * e + k;
                    let b = base + j - 1 - k;
                    v = v.wrapping_add(mul16(y_hist[a], row_f[k]));
                    v = v.wrapping_add(mul16(y_hist[b], row_inv[k]));
                }
                unsafe {
                    out_ptr.add(idx).write(lim16(rnd(v, 6)));
                }
                rem += fs_usize;
                while rem >= fo_usize {
                    rem -= fo_usize;
                    j += 1;
                }
            }
        }
        unsafe {
            out.set_len(n_out);
        }
        // Keep only the 2*E samples needed by the next frame's filter.
        let keep = 2 * e;
        let end = self.y_hist.len();
        if end > keep {
            self.y_hist.copy_within(end - keep..end, 0);
            self.y_hist.truncate(keep);
        }
    }

    #[inline]
    fn double_sample_i32(up_state: &mut [[i32; 3]; 2], x: i32) -> [i32; 2] {
        let mut out = [0i32; 2];
        for g in 0..2 {
            let state = &mut up_state[g];
            let mut y = x << 10;
            let s0 = state[0];
            let u0 = y.wrapping_sub(s0);
            let x0 = mul16(u0, RESAMPLER_UP[g][0]);
            state[0] = y.wrapping_add(x0);
            y = s0.wrapping_add(x0);
            let s1 = state[1];
            let u1 = y.wrapping_sub(s1);
            let x1 = mul16(u1, RESAMPLER_UP[g][1]);
            state[1] = y.wrapping_add(x1);
            y = s1.wrapping_add(x1);
            let s2 = state[2];
            let u2 = y.wrapping_sub(s2);
            let x2 = mul16(u2, RESAMPLER_UP[g][2]).wrapping_add(u2);
            state[2] = y.wrapping_add(x2);
            y = s2.wrapping_add(x2);
            out[g] = lim16(rnd(y, 10));
        }
        out
    }

    #[inline]
    fn double_sample_i16(up_state: &mut [[i32; 3]; 2], x: i32) -> [i16; 2] {
        let mut out = [0i16; 2];
        for g in 0..2 {
            let state = &mut up_state[g];
            let mut y = x << 10;
            let s0 = state[0];
            let u0 = y.wrapping_sub(s0);
            let x0 = mul16(u0, RESAMPLER_UP[g][0]);
            state[0] = y.wrapping_add(x0);
            y = s0.wrapping_add(x0);
            let s1 = state[1];
            let u1 = y.wrapping_sub(s1);
            let x1 = mul16(u1, RESAMPLER_UP[g][1]);
            state[1] = y.wrapping_add(x1);
            y = s1.wrapping_add(x1);
            let s2 = state[2];
            let u2 = y.wrapping_sub(s2);
            let x2 = mul16(u2, RESAMPLER_UP[g][2]).wrapping_add(u2);
            state[2] = y.wrapping_add(x2);
            y = s2.wrapping_add(x2);
            out[g] = lim16(rnd(y, 10)) as i16;
        }
        out
    }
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

#[cfg(test)]
mod tests {
    use super::Resampler;

    #[test]
    fn unsupported_downsample_returns_empty() {
        let mut resampler = Resampler::new();
        let input = [1i32, 2, 3, 4, 5, 6, 7, 8];
        assert!(resampler.process_ref(&input, 16, 11).is_empty());
        assert!(!resampler.process_ref(&input, 16, 8).is_empty());
    }
}
