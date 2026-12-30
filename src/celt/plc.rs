//! Signal processing helpers for CELT packet loss concealment.
//!
//! Ports of the float paths of `celt/pitch.c` and `celt/celt_lpc.c`, plus the
//! small pieces of `celt/bands.c` / `celt/vq.c` used by `celt_decode_lost()` in
//! `celt/celt_decoder.c`.  Everything here is 48 kHz only.
//!
//! The PLC entry point is only wired into the public decoder by the core
//! layer, so these helpers are not reachable from a plain library build yet.
#![allow(dead_code)]

use super::mode::DECODE_BUFFER_SIZE;

/// Maximum pitch lag used by the PLC pitch search (66.67 Hz).
pub const PLC_PITCH_LAG_MAX: usize = 720;
/// Minimum pitch lag used by the PLC pitch search (480 Hz).
pub const PLC_PITCH_LAG_MIN: usize = 100;
/// Order of the LPC filter used by the PLC.
pub const CELT_LPC_ORDER: usize = 24;
/// Longest pitch period the CELT PLC works with.
pub const MAX_PERIOD: usize = 1024;

/// `celt_lcg_rand`.
#[inline]
pub fn lcg_rand(seed: u32) -> u32 {
    seed.wrapping_mul(1664525).wrapping_add(1013904223)
}

/// `xcorr_kernel_c`: cross-correlation of `x` with four consecutive lags of
/// `y`, accumulating into `sum`.
#[allow(unused_assignments)]
fn xcorr_kernel(x: &[f32], y: &[f32], sum: &mut [f32; 4], len: usize) {
    assert!(len >= 3);
    let mut xi = 0usize;
    let mut yi = 0usize;
    let mut y0 = y[yi];
    yi += 1;
    let mut y1 = y[yi];
    yi += 1;
    let mut y2 = y[yi];
    yi += 1;
    let mut y3 = 0.0f32;
    let mut j = 0usize;
    while j + 3 < len {
        let mut tmp = x[xi];
        xi += 1;
        y3 = y[yi];
        yi += 1;
        sum[0] += tmp * y0;
        sum[1] += tmp * y1;
        sum[2] += tmp * y2;
        sum[3] += tmp * y3;
        tmp = x[xi];
        xi += 1;
        y0 = y[yi];
        yi += 1;
        sum[0] += tmp * y1;
        sum[1] += tmp * y2;
        sum[2] += tmp * y3;
        sum[3] += tmp * y0;
        tmp = x[xi];
        xi += 1;
        y1 = y[yi];
        yi += 1;
        sum[0] += tmp * y2;
        sum[1] += tmp * y3;
        sum[2] += tmp * y0;
        sum[3] += tmp * y1;
        tmp = x[xi];
        xi += 1;
        y2 = y[yi];
        yi += 1;
        sum[0] += tmp * y3;
        sum[1] += tmp * y0;
        sum[2] += tmp * y1;
        sum[3] += tmp * y2;
        j += 4;
    }
    if {
        let r = j < len;
        j += 1;
        r
    } {
        let tmp = x[xi];
        xi += 1;
        y3 = y[yi];
        yi += 1;
        sum[0] += tmp * y0;
        sum[1] += tmp * y1;
        sum[2] += tmp * y2;
        sum[3] += tmp * y3;
    }
    if {
        let r = j < len;
        j += 1;
        r
    } {
        let tmp = x[xi];
        xi += 1;
        y0 = y[yi];
        yi += 1;
        sum[0] += tmp * y1;
        sum[1] += tmp * y2;
        sum[2] += tmp * y3;
        sum[3] += tmp * y0;
    }
    if j < len {
        let tmp = x[xi];
        y1 = y[yi];
        sum[0] += tmp * y2;
        sum[1] += tmp * y3;
        sum[2] += tmp * y0;
        sum[3] += tmp * y1;
    }
}

/// `celt_inner_prod_c`.
#[inline]
fn inner_prod(x: &[f32], y: &[f32], n: usize) -> f32 {
    let mut xy = 0.0f32;
    for i in 0..n {
        xy += x[i] * y[i];
    }
    xy
}

/// `celt_pitch_xcorr_c` for the float build.
fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, max_pitch: usize) {
    let mut i = 0usize;
    while i + 3 < max_pitch {
        let mut sum = [0.0f32; 4];
        xcorr_kernel(x, &y[i..], &mut sum, len);
        xcorr[i..i + 4].copy_from_slice(&sum);
        i += 4;
    }
    while i < max_pitch {
        xcorr[i] = inner_prod(x, &y[i..], len);
        i += 1;
    }
}

/// `find_best_pitch` for the float build.
fn find_best_pitch(
    xcorr: &[f32],
    y: &[f32],
    len: usize,
    max_pitch: usize,
    best_pitch: &mut [usize; 2],
) {
    let mut syy = 1.0f32;
    let mut best_num = [-1.0f32; 2];
    let mut best_den = [0.0f32; 2];
    best_pitch[0] = 0;
    best_pitch[1] = 1;
    for j in 0..len {
        syy += y[j] * y[j];
    }
    for i in 0..max_pitch {
        if xcorr[i] > 0.0 {
            let mut xcorr16 = xcorr[i];
            // Avoids both underflows and overflows when squaring xcorr16.
            xcorr16 *= 1e-12f32;
            let num = xcorr16 * xcorr16;
            if num * best_den[1] > best_num[1] * syy {
                if num * best_den[0] > best_num[0] * syy {
                    best_num[1] = best_num[0];
                    best_den[1] = best_den[0];
                    best_pitch[1] = best_pitch[0];
                    best_num[0] = num;
                    best_den[0] = syy;
                    best_pitch[0] = i;
                } else {
                    best_num[1] = num;
                    best_den[1] = syy;
                    best_pitch[1] = i;
                }
            }
        }
        syy += y[i + len] * y[i + len] - y[i] * y[i];
        syy = if 1.0f32 > syy { 1.0f32 } else { syy };
    }
}

/// `pitch_downsample` for the 48 kHz mode (`factor == 2`).
fn pitch_downsample(x: &[Vec<f32>], x_lp: &mut [f32], len: usize, c: usize) {
    let factor = 2usize;
    let offset = factor / 2;
    for i in 1..len {
        x_lp[i] = 0.25 * x[0][factor * i - offset]
            + 0.25 * x[0][factor * i + offset]
            + 0.5 * x[0][factor * i];
    }
    x_lp[0] = 0.25 * x[0][offset] + 0.5 * x[0][0];
    if c == 2 {
        for i in 1..len {
            x_lp[i] += 0.25 * x[1][factor * i - offset]
                + 0.25 * x[1][factor * i + offset]
                + 0.5 * x[1][factor * i];
        }
        x_lp[0] += 0.25 * x[1][offset] + 0.5 * x[1][0];
    }
    let mut ac = [0.0f32; 5];
    autocorr(x_lp, &mut ac, None, 0, 4, len);
    // Noise floor -40 dB.
    ac[0] *= 1.0001;
    // Lag windowing.
    for i in 1..=4 {
        ac[i] -= ac[i] * (0.008 * i as f32) * (0.008 * i as f32);
    }
    let mut lpc = [0.0f32; 4];
    celt_lpc(&mut lpc, &ac, 4, 0.001);
    let mut tmp = 1.0f32;
    for i in 0..4 {
        tmp *= 0.9;
        lpc[i] *= tmp;
    }
    // Add a zero.
    let c1 = 0.8f32;
    let lpc2 = [
        lpc[0] + 0.8,
        lpc[1] + c1 * lpc[0],
        lpc[2] + c1 * lpc[1],
        lpc[3] + c1 * lpc[2],
        c1 * lpc[3],
    ];
    fir5(x_lp, &lpc2, len);
}

/// `celt_fir5`.
fn fir5(x: &mut [f32], num: &[f32; 5], n: usize) {
    let (num0, num1, num2, num3, num4) = (num[0], num[1], num[2], num[3], num[4]);
    let (mut mem0, mut mem1, mut mem2, mut mem3, mut mem4) =
        (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for i in 0..n {
        let mut sum = x[i];
        sum += num0 * mem0;
        sum += num1 * mem1;
        sum += num2 * mem2;
        sum += num3 * mem3;
        sum += num4 * mem4;
        mem4 = mem3;
        mem3 = mem2;
        mem2 = mem1;
        mem1 = mem0;
        mem0 = x[i];
        x[i] = sum;
    }
}

/// `pitch_search` for the float build.  Returns the best pitch lag.
fn pitch_search(x_lp: &[f32], y: &[f32], len: usize, max_pitch: usize) -> usize {
    let lag = len + max_pitch;
    let mut x_lp4 = vec![0.0f32; len >> 2];
    let mut y_lp4 = vec![0.0f32; lag >> 2];
    let mut xcorr = vec![0.0f32; max_pitch >> 1];

    // Downsample by 2 again.
    for j in 0..len >> 2 {
        x_lp4[j] = x_lp[2 * j];
    }
    for j in 0..lag >> 2 {
        y_lp4[j] = y[2 * j];
    }

    // Coarse search with 4x decimation.
    pitch_xcorr(&x_lp4, &y_lp4, &mut xcorr, len >> 2, max_pitch >> 2);
    let mut best_pitch = [0usize; 2];
    find_best_pitch(&xcorr, &y_lp4, len >> 2, max_pitch >> 2, &mut best_pitch);

    // Finer search with 2x decimation.
    for i in 0..max_pitch >> 1 {
        xcorr[i] = 0.0;
        let d0 = i as isize - 2 * best_pitch[0] as isize;
        let d1 = i as isize - 2 * best_pitch[1] as isize;
        if d0.abs() > 2 && d1.abs() > 2 {
            continue;
        }
        let sum = inner_prod(x_lp, &y[i..], len >> 1);
        xcorr[i] = if -1.0f32 > sum { -1.0f32 } else { sum };
    }
    find_best_pitch(&xcorr, y, len >> 1, max_pitch >> 1, &mut best_pitch);

    // Refine by pseudo-interpolation.
    let offset: i32 = if best_pitch[0] > 0 && best_pitch[0] < (max_pitch >> 1) - 1 {
        let a = xcorr[best_pitch[0] - 1];
        let b = xcorr[best_pitch[0]];
        let c = xcorr[best_pitch[0] + 1];
        if c - a > 0.7 * (b - a) {
            1
        } else if a - c > 0.7 * (b - c) {
            -1
        } else {
            0
        }
    } else {
        0
    };
    (2 * best_pitch[0] as i32 - offset) as usize
}

/// `celt_plc_pitch_search`: best pitch lag from the decoded history.
pub fn plc_pitch_search(decode_mem: &[Vec<f32>], channels: usize) -> usize {
    let mut lp_pitch_buf = vec![0.0f32; DECODE_BUFFER_SIZE >> 1];
    pitch_downsample(
        decode_mem,
        &mut lp_pitch_buf,
        DECODE_BUFFER_SIZE >> 1,
        channels,
    );
    let pitch_index = pitch_search(
        &lp_pitch_buf[PLC_PITCH_LAG_MAX >> 1..],
        &lp_pitch_buf,
        DECODE_BUFFER_SIZE - PLC_PITCH_LAG_MAX,
        PLC_PITCH_LAG_MAX - PLC_PITCH_LAG_MIN,
    );
    PLC_PITCH_LAG_MAX - pitch_index
}

/// `_celt_autocorr` for the float build.
pub fn autocorr(
    x: &[f32],
    ac: &mut [f32],
    window: Option<&[f32]>,
    overlap: usize,
    lag: usize,
    n: usize,
) {
    let fast_n = n - lag;
    let mut xx = vec![0.0f32; n];
    xx[..n].copy_from_slice(&x[..n]);
    if overlap > 0 {
        let window = window.unwrap();
        for i in 0..overlap {
            let w = window[i];
            xx[i] = x[i] * w;
            xx[n - i - 1] = x[n - i - 1] * w;
        }
    }
    let xptr = &xx;
    pitch_xcorr(xptr, xptr, ac, fast_n, lag + 1);
    for k in 0..=lag {
        let mut d = 0.0f32;
        for i in k + fast_n..n {
            d += xptr[i] * xptr[i - k];
        }
        ac[k] += d;
    }
}

/// `_celt_lpc` for the float build: Levinson-Durbin.
pub fn celt_lpc(lpc: &mut [f32], ac: &[f32], p: usize, min_error: f32) {
    let mut error = ac[0];
    for v in lpc[..p].iter_mut() {
        *v = 0.0;
    }
    if ac[0] > 1e-10f32 {
        let error_thresh = min_error * ac[0];
        for i in 0..p {
            // Sum up this iteration's reflection coefficient.
            let mut rr = 0.0f32;
            for j in 0..i {
                rr += lpc[j] * ac[i - j];
            }
            rr += ac[i + 1];
            let r = -rr / error;
            // Update LPC coefficients and total error.
            lpc[i] = r;
            for j in 0..(i + 1) >> 1 {
                let tmp1 = lpc[j];
                let tmp2 = lpc[i - 1 - j];
                lpc[j] = tmp1 + r * tmp2;
                lpc[i - 1 - j] = tmp2 + r * tmp1;
            }
            error -= (r * r) * error;
            // Bail out once the prediction error drops below min_error*ac[0].
            if error <= error_thresh {
                break;
            }
        }
    }
}

/// `celt_fir`.
///
/// `x_off` is the index in `x` that corresponds to the C pointer passed as the
/// filter input; the filter may read up to `ord` samples before it.
pub fn celt_fir(x: &[f32], x_off: usize, num: &[f32], y: &mut [f32], n: usize, ord: usize) {
    let mut rnum = vec![0.0f32; ord];
    for i in 0..ord {
        rnum[i] = num[ord - i - 1];
    }
    let base = x_off as isize - ord as isize;
    let mut i = 0usize;
    while i + 3 < n {
        for k in 0..4 {
            let mut sum = x[x_off + i + k];
            for j in 0..ord {
                sum += rnum[j] * x[(base + (i + j + k) as isize) as usize];
            }
            y[i + k] = sum;
        }
        i += 4;
    }
    while i < n {
        let mut sum = x[x_off + i];
        for j in 0..ord {
            sum += rnum[j] * x[(base + (i + j) as isize) as usize];
        }
        y[i] = sum;
        i += 1;
    }
}

/// `celt_iir`, in place on `buf[off..off + n]`.
pub fn celt_iir(buf: &mut [f32], off: usize, den: &[f32], n: usize, ord: usize, mem: &mut [f32]) {
    assert!(ord & 3 == 0);
    let mut rden = vec![0.0f32; ord];
    for i in 0..ord {
        rden[i] = den[ord - i - 1];
    }
    let mut y = vec![0.0f32; n + ord];
    for i in 0..ord {
        y[i] = -mem[ord - i - 1];
    }
    let mut i = 0usize;
    while i + 3 < n {
        // Unroll by 4 as if it were an FIR filter.
        let mut sum = [
            buf[off + i],
            buf[off + i + 1],
            buf[off + i + 2],
            buf[off + i + 3],
        ];
        xcorr_kernel(&rden, &y[i..], &mut sum, ord);
        // Patch up the result to compensate for the fact that this is an IIR.
        y[i + ord] = -sum[0];
        buf[off + i] = sum[0];
        sum[1] += y[i + ord] * den[0];
        y[i + ord + 1] = -sum[1];
        buf[off + i + 1] = sum[1];
        sum[2] += y[i + ord + 1] * den[0];
        sum[2] += y[i + ord] * den[1];
        y[i + ord + 2] = -sum[2];
        buf[off + i + 2] = sum[2];
        sum[3] += y[i + ord + 2] * den[0];
        sum[3] += y[i + ord + 1] * den[1];
        sum[3] += y[i + ord] * den[2];
        y[i + ord + 3] = -sum[3];
        buf[off + i + 3] = sum[3];
        i += 4;
    }
    while i < n {
        let mut sum = buf[off + i];
        for j in 0..ord {
            sum -= rden[j] * y[i + j];
        }
        y[i + ord] = sum;
        buf[off + i] = sum;
        i += 1;
    }
    for i in 0..ord {
        mem[i] = buf[off + n - i - 1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Token reader for the reference dump produced by `plc_blocks.c`.
    struct Reader {
        tokens: Vec<String>,
        pos: usize,
    }

    impl Reader {
        fn new(text: &str) -> Self {
            Reader {
                tokens: text.split_whitespace().map(str::to_string).collect(),
                pos: 0,
            }
        }

        fn next(&mut self) -> &str {
            let t = &self.tokens[self.pos];
            self.pos += 1;
            t
        }

        fn usize(&mut self) -> usize {
            self.next().parse().unwrap()
        }

        fn flt(&mut self) -> f32 {
            let pos = self.pos;
            let tok = self.next();
            match u32::from_str_radix(tok, 16) {
                Ok(bits) => f32::from_bits(bits),
                Err(e) => panic!("token {} at {}: {}", tok, pos, e),
            }
        }

        fn floats(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.flt()).collect()
        }

        fn tag(&mut self, expected: &str) {
            assert_eq!(self.next(), expected);
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    /// Compare the PLC DSP helpers against libopus bit for bit.
    ///
    /// The reference dump is produced outside the repository:
    ///
    /// ```sh
    /// gcc -O2 plc_blocks.c ../libopus/libopus.a -lm -o plc_blocks
    /// ./plc_blocks > blocks.txt
    /// CELT_PLC_BLOCKS=blocks.txt cargo test --lib plc::tests::blocks_reference -- --ignored
    /// ```
    #[test]
    #[ignore = "needs reference data produced by libopus"]
    fn blocks_reference() {
        let path = std::env::var("CELT_PLC_BLOCKS").unwrap();
        let text = std::fs::read_to_string(path).unwrap();
        let mut r = Reader::new(&text);

        r.tag("AUTOCORR");
        let (n, lag, ov) = (r.usize(), r.usize(), r.usize());
        r.tag("x");
        let x = r.floats(n);
        let window = if ov > 0 {
            r.tag("w");
            r.floats(ov)
        } else {
            Vec::new()
        };
        r.tag("ac");
        let expected_ac = r.floats(lag + 1);
        let mut ac = vec![0.0f32; lag + 1];
        autocorr(
            &x,
            &mut ac,
            if ov > 0 { Some(&window) } else { None },
            ov,
            lag,
            n,
        );
        assert_eq!(bits(&ac), bits(&expected_ac), "autocorr windowed");

        r.tag("AUTOCORR");
        let (n, lag, ov) = (r.usize(), r.usize(), r.usize());
        assert_eq!(ov, 0);
        r.tag("x");
        let x = r.floats(n);
        r.tag("ac");
        let expected_ac = r.floats(lag + 1);
        let mut ac = vec![0.0f32; lag + 1];
        autocorr(&x, &mut ac, None, 0, lag, n);
        assert_eq!(bits(&ac), bits(&expected_ac), "autocorr plain");

        r.tag("LPC");
        let p = r.usize();
        r.tag("ac");
        let ac = r.floats(p + 1);
        r.tag("lpc");
        let expected = r.floats(p);
        let mut lpc = vec![0.0f32; p];
        celt_lpc(&mut lpc, &ac, p, 0.001);
        assert_eq!(bits(&lpc), bits(&expected), "lpc");

        r.tag("FIR");
        let (n, ord) = (r.usize(), r.usize());
        r.tag("x");
        let x = r.floats(n + ord);
        r.tag("num");
        let num = r.floats(ord);
        r.tag("y");
        let expected = r.floats(n);
        let mut y = vec![0.0f32; n];
        celt_fir(&x, ord, &num, &mut y, n, ord);
        assert_eq!(bits(&y), bits(&expected), "fir");

        r.tag("IIR");
        let (n, ord, off) = (r.usize(), r.usize(), r.usize());
        r.tag("buf");
        let mut buf = r.floats(n + off + 50);
        r.tag("den");
        let den = r.floats(ord);
        r.tag("mem");
        let mut mem = r.floats(ord);
        r.tag("bufout");
        let expected_buf = r.floats(n + off + 50);
        r.tag("memout");
        let expected_mem = r.floats(ord);
        celt_iir(&mut buf, off, &den, n, ord, &mut mem);
        assert_eq!(bits(&buf), bits(&expected_buf), "iir buffer");
        assert_eq!(bits(&mem), bits(&expected_mem), "iir mem");

        r.tag("PITCHDS");
        let (len, c) = (r.usize(), r.usize());
        r.tag("m0");
        let m0 = r.floats(len * 2);
        r.tag("m1");
        let m1 = r.floats(len * 2);
        r.tag("lp");
        let expected_lp = r.floats(len);
        let mut lp = vec![0.0f32; len];
        pitch_downsample(&[m0, m1], &mut lp, len, c);
        assert_eq!(bits(&lp), bits(&expected_lp), "pitch_downsample");

        r.tag("PITCHSEARCH");
        let (len, max_pitch) = (r.usize(), r.usize());
        r.tag("lp");
        let lp = r.floats(DECODE_BUFFER_SIZE >> 1);
        r.tag("pitch");
        let expected = r.usize();
        let pitch = pitch_search(&lp[PLC_PITCH_LAG_MAX >> 1..], &lp, len, max_pitch);
        assert_eq!(pitch, expected, "pitch_search");

        r.tag("RENORM");
        let n = r.usize();
        r.tag("x");
        let mut x = r.floats(n);
        r.tag("y");
        let expected = r.floats(n);
        crate::celt::vq::renormalise_vector(&mut x, n, 1.0);
        assert_eq!(bits(&x), bits(&expected), "renormalise_vector");

        r.tag("LCG");
        let mut seed = 0xdeadbeefu32;
        for _ in 0..8 {
            seed = lcg_rand(seed);
            let expected = u32::from_str_radix(r.next(), 16).unwrap();
            assert_eq!(seed, expected, "lcg");
        }
    }
}
