//! Standalone scalar-vs-SIMD bit-exactness check.
//!
//! Useful under qemu-riscv64 with varying VLEN settings because it avoids the
//! libtest thread teardown path.

use av_opus::simd;

fn xorshift(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn main() {
    let mut state = 0x12345678u32;
    let mut cases = 0usize;

    for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 67] {
        let input: Vec<i32> = (0..len)
            .map(|_| (xorshift(&mut state) as i32) >> 4)
            .collect();
        for &scale in &[0.0f32, 1.0, -0.5, 0.1234567] {
            let mut scalar = vec![0.0f32; len];
            let mut got = vec![0.0f32; len];
            simd::pvq_scale_scalar(&input, scale, &mut scalar);
            simd::pvq_scale(&input, scale, &mut got);
            assert_eq!(scalar.len(), got.len());
            for i in 0..len {
                assert_eq!(
                    scalar[i].to_bits(),
                    got[i].to_bits(),
                    "scale len={len} i={i}"
                );
            }
            cases += 1;
        }
    }

    for len in [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17, 31, 32, 33, 64, 65,
    ] {
        for stride in [0usize, 1, 2, 3, 4, 5, 7, 8, 13, 16] {
            let base: Vec<f32> = (0..len)
                .map(|_| ((xorshift(&mut state) as f32) / 4294967296.0) * 2.0 - 1.0)
                .collect();
            for &(a, b) in &[(1.0f32, 0.0f32), (0.7, -0.3), (-0.25, 0.5)] {
                let mut scalar = base.clone();
                let mut got = base.clone();
                simd::pvq_rotate_pass_scalar(&mut scalar, stride, a, b);
                simd::pvq_rotate_pass(&mut got, stride, a, b);
                for i in 0..len {
                    assert_eq!(
                        scalar[i].to_bits(),
                        got[i].to_bits(),
                        "rotate len={len} stride={stride} i={i}"
                    );
                }
                cases += 1;
            }
        }
    }

    let fixed_h = [-32768i32, 32767, -1, 1, 0, 12345, -23456, 30000];
    let fixed_c = [30567i32, -3956, 12345, -1, 0, 1, 7, -32768];
    assert_eq!(
        simd::fir8_dot_scalar(&fixed_h, &fixed_c),
        simd::fir8_dot(&fixed_h, &fixed_c)
    );
    for _ in 0..256 {
        let mut h = [0i32; 8];
        let mut c = [0i32; 8];
        for k in 0..8 {
            h[k] = (xorshift(&mut state) as i32) >> 16;
            c[k] = ((xorshift(&mut state) % 40000) as i32) - 4000;
        }
        assert_eq!(simd::fir8_dot_scalar(&h, &c), simd::fir8_dot(&h, &c));
        #[cfg(target_arch = "riscv64")]
        if simd::rvv_available() {
            let mut out = 0i64;
            unsafe { simd::fir8_dot_rvv(h.as_ptr(), c.as_ptr(), &mut out) };
            assert_eq!(simd::fir8_dot_scalar(&h, &c), out);
        }
        cases += 1;
    }

    for _ in 0..256 {
        let mut h = [0i16; 8];
        let mut c = [0i16; 8];
        for k in 0..8 {
            h[k] = (xorshift(&mut state) >> 16) as i16;
            c[k] = ((xorshift(&mut state) % 60000) as i32 - 30000) as i16;
        }
        assert_eq!(
            simd::fir8_dot_i16_scalar(&h, &c),
            simd::fir8_dot_i16(&h, &c)
        );
        #[cfg(target_arch = "riscv64")]
        if simd::rvv_available() {
            let mut out = 0i64;
            unsafe { simd::fir8_dot_i16_rvv(h.as_ptr(), c.as_ptr(), &mut out) };
            assert_eq!(simd::fir8_dot_i16_scalar(&h, &c), out);
        }
        cases += 1;
    }

    // SILK LPC dot product, including lengths that leave partial RVV chunks.
    for &len in &[1usize, 2, 3, 4, 5, 7, 8, 9, 10, 11, 15, 16, 17, 31, 32, 33] {
        for _ in 0..8 {
            let z: Vec<i32> = (0..len)
                .map(|_| (xorshift(&mut state) as i32) >> 8)
                .collect();
            let a: Vec<i32> = (0..len)
                .map(|_| ((xorshift(&mut state) % 65535) as i32) - 32767)
                .collect();
            let seed = (xorshift(&mut state) as i32) >> 16;
            assert_eq!(
                simd::silk_lpc_dot_scalar(&z, &a, seed),
                simd::silk_lpc_dot(&z, &a, seed),
                "lpc len={len}"
            );
            cases += 1;
        }
    }

    // postfilter constant-tap loop
    for &len in &[32usize, 33, 40, 47, 64, 127] {
        for &period in &[15usize, 16, 31] {
            if len < period + 8 {
                continue;
            }
            let base: Vec<f32> = (0..len)
                .map(|_| ((xorshift(&mut state) as f32) / 4294967296.0) * 2.0 - 1.0)
                .collect();
            let start = period + 2 + (len % 5);
            let end = len - (len % 3);
            if end <= start {
                continue;
            }
            let mut scalar = base.clone();
            let mut got = base.clone();
            simd::postfilter_comb_add_scalar(
                &mut scalar,
                start,
                end,
                period,
                0.46875,
                0.3066406250,
                0.21704062,
                0.12963867,
            );
            simd::postfilter_comb_add(
                &mut got,
                start,
                end,
                period,
                0.46875,
                0.3066406250,
                0.21704062,
                0.12963867,
            );
            for i in 0..len {
                assert_eq!(scalar[i].to_bits(), got[i].to_bits());
            }
            cases += 1;
        }
    }

    // postfilter cross-fade loop
    let mut w_sq = [0.0f32; 120];
    for n in 0..120 {
        let x = std::f32::consts::PI * (n as f32 + 0.5) / 240.0;
        let w = (std::f32::consts::FRAC_PI_2 * x.sin() * x.sin()).sin();
        w_sq[n] = w * w;
    }
    for &len in &[40usize, 64, 65, 127] {
        for &(fp, tp) in &[(15usize, 15usize), (15, 31), (31, 16)] {
            let base: Vec<f32> = (0..len)
                .map(|_| ((xorshift(&mut state) as f32) / 4294967296.0) * 2.0 - 1.0)
                .collect();
            let start = fp.max(tp) + 2;
            for &end in &[start + 1, start + 3, start + 4, start + 7, len] {
                if end > len || end <= start || end > 120 {
                    continue;
                }
                let mut scalar = base.clone();
                let mut got = base.clone();
                simd::postfilter_crossfade_add_scalar(
                    &mut scalar,
                    start,
                    end,
                    0,
                    fp,
                    0.46875,
                    0.3066406250,
                    0.21704062,
                    0.12963867,
                    tp,
                    0.28125,
                    0.7998046875,
                    0.1000976562,
                    0.0,
                    &w_sq,
                );
                simd::postfilter_crossfade_add(
                    &mut got,
                    start,
                    end,
                    0,
                    fp,
                    0.46875,
                    0.3066406250,
                    0.21704062,
                    0.12963867,
                    tp,
                    0.28125,
                    0.7998046875,
                    0.1000976562,
                    0.0,
                    &w_sq,
                );
                for i in 0..len {
                    assert_eq!(scalar[i].to_bits(), got[i].to_bits());
                }
                cases += 1;
            }
        }
    }

    // overlap-add / TDAC
    for &count in &[0usize, 1, 2, 3, 4, 5, 17, 60] {
        for &base_at in &[0usize, 5, 17] {
            let len = base_at + 120;
            let hist: Vec<f32> = (0..len)
                .map(|_| ((xorshift(&mut state) as f32) / 4294967296.0) * 2000.0 - 1000.0)
                .collect();
            let tails: Vec<f32> = (0..count)
                .map(|_| ((xorshift(&mut state) as f32) / 4294967296.0) * 2000.0 - 1000.0)
                .collect();
            let mut scalar = hist.clone();
            let mut got = hist.clone();
            simd::overlap_add_scalar(&mut scalar, base_at, &tails, &w_full_window(), count);
            simd::overlap_add(&mut got, base_at, &tails, &w_full_window(), count);
            for i in 0..len {
                assert_eq!(scalar[i].to_bits(), got[i].to_bits());
            }
            cases += 1;
        }
    }

    // SILK fractional upsampler FIR
    let mut coefficients = [[0i16; 8]; 12];
    for f in 0..12 {
        for k in 0..4 {
            coefficients[f][k] = av_opus::silk::tables::RESAMPLER_FRACTION[f][k] as i16;
            coefficients[f][4 + k] =
                av_opus::silk::tables::RESAMPLER_FRACTION[11 - f][3 - k] as i16;
        }
    }
    for &(fs, fo) in &[(8usize, 48usize), (12, 48), (16, 48), (8, 24), (16, 24)] {
        let mut frac_table = [0u8; 97];
        for rem in 0..fo {
            frac_table[rem] = (12 * rem / fo) as u8;
        }
        for &input_len in &[1usize, 2, 5, 40] {
            let base_at = 8usize;
            let mut h = vec![0i16; base_at + 2 * input_len];
            for value in h.iter_mut().skip(base_at) {
                *value = (xorshift(&mut state) >> 16) as i16;
            }
            let n_out = input_len * fo / fs;
            let mut scalar = Vec::new();
            let mut got = Vec::new();
            simd::silk_upsample_fir_scalar(
                &h,
                base_at,
                &coefficients,
                &frac_table,
                fo,
                fs,
                n_out,
                &mut scalar,
            );
            simd::silk_upsample_fir(
                &h,
                base_at,
                &coefficients,
                &frac_table,
                fo,
                fs,
                n_out,
                &mut got,
            );
            assert_eq!(scalar.len(), n_out);
            assert_eq!(scalar.len(), got.len());
            for i in 0..n_out {
                assert_eq!(scalar[i], got[i]);
            }
            cases += 1;
        }
    }

    println!(
        "simd_verify: ok cases={} neon={} rvv={}",
        cases,
        simd::has_neon(),
        simd::rvv_available()
    );
}

fn w_full_window() -> [f32; 120] {
    let mut w = [0.0f32; 120];
    for n in 0..120 {
        let x = std::f32::consts::PI * (n as f32 + 0.5) / 240.0;
        w[n] = (std::f32::consts::FRAC_PI_2 * x.sin() * x.sin()).sin();
    }
    w
}
