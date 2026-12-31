use av_opus::simd;

fn xorshift(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

#[test]
fn scale_matches_scalar_bit_for_bit() {
    let mut state = 0x12345678u32;
    for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 67] {
        let input: Vec<i32> = (0..len)
            .map(|_| (xorshift(&mut state) as i32) >> 4)
            .collect();
        for &scale in &[0.0f32, 1.0, -0.5, 0.1234567, 1e-7] {
            let mut scalar = vec![0.0f32; len];
            let mut dispatched = vec![0.0f32; len];
            simd::pvq_scale_scalar(&input, scale, &mut scalar);
            simd::pvq_scale(&input, scale, &mut dispatched);
            for i in 0..len {
                assert_eq!(
                    scalar[i].to_bits(),
                    dispatched[i].to_bits(),
                    "len={len} i={i} scale={scale}"
                );
            }
            #[cfg(target_arch = "aarch64")]
            {
                let mut neon = vec![0.0f32; len];
                unsafe { simd::pvq_scale_neon(&input, scale, &mut neon) };
                for i in 0..len {
                    assert_eq!(scalar[i].to_bits(), neon[i].to_bits());
                }
            }
            #[cfg(target_arch = "riscv64")]
            {
                if simd::rvv_available() {
                    let mut rvv = vec![0.0f32; len];
                    unsafe { simd::pvq_scale_rvv(&input, scale, &mut rvv) };
                    for i in 0..len {
                        assert_eq!(scalar[i].to_bits(), rvv[i].to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn stereo_recombine_matches_scalar_bit_for_bit() {
    let mut state = 0x243f6a88u32;
    for len in [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 67, 176,
    ] {
        for _ in 0..8 {
            let left: Vec<f32> = (0..len)
                .map(|_| ((xorshift(&mut state) as f32) / 4294967296.0) * 2.0 - 1.0)
                .collect();
            let right: Vec<f32> = (0..len)
                .map(|_| ((xorshift(&mut state) as f32) / 4294967296.0) * 2.0 - 1.0)
                .collect();
            let mid = ((xorshift(&mut state) as f32) / 4294967296.0) * 2.0 - 1.0;
            let inv_el = 1.0 + (xorshift(&mut state) % 1000) as f32 / 1000.0;
            let inv_er = 1.0 + (xorshift(&mut state) % 1000) as f32 / 1000.0;
            let mut scalar_l = left.clone();
            let mut scalar_r = right.clone();
            let mut got_l = left;
            let mut got_r = right;
            simd::stereo_recombine_scalar(&mut scalar_l, &mut scalar_r, mid, inv_el, inv_er);
            simd::stereo_recombine(&mut got_l, &mut got_r, mid, inv_el, inv_er);
            for i in 0..len {
                assert_eq!(
                    scalar_l[i].to_bits(),
                    got_l[i].to_bits(),
                    "len={len} i={i} l"
                );
                assert_eq!(
                    scalar_r[i].to_bits(),
                    got_r[i].to_bits(),
                    "len={len} i={i} r"
                );
            }
        }
    }
}

#[test]
fn scale_f32_matches_scalar_bit_for_bit() {
    let mut state = 0x7f4a7c15u32;
    for len in [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 67, 176,
    ] {
        for _ in 0..8 {
            let mut base: Vec<f32> = (0..len)
                .map(|_| ((xorshift(&mut state) as f32) / 4294967296.0) * 2.0 - 1.0)
                .collect();
            let scale = ((xorshift(&mut state) as f32) / 4294967296.0) * 2.0 - 1.0;
            let mut scalar = base.clone();
            simd::scale_f32_scalar(&mut scalar, scale);
            simd::scale_f32(&mut base, scale);
            for i in 0..len {
                assert_eq!(scalar[i].to_bits(), base[i].to_bits(), "len={len} i={i}");
            }
        }
    }
}

#[test]
fn rotate_pass_matches_scalar_bit_for_bit() {
    let mut state = 0x9e3779b9u32;
    for len in [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17, 31, 32, 33, 64, 65,
    ] {
        for stride in [0usize, 1, 2, 3, 4, 5, 7, 8, 13, 16] {
            let base: Vec<f32> = (0..len)
                .map(|_| ((xorshift(&mut state) as f32) / 4294967296.0) * 2.0 - 1.0)
                .collect();
            for &(a, b) in &[(1.0f32, 0.0f32), (0.7, -0.3), (-0.25, 0.5)] {
                let mut scalar = base.clone();
                let mut dispatched = base.clone();
                simd::pvq_rotate_pass_scalar(&mut scalar, stride, a, b);
                simd::pvq_rotate_pass(&mut dispatched, stride, a, b);
                for i in 0..len {
                    assert_eq!(
                        scalar[i].to_bits(),
                        dispatched[i].to_bits(),
                        "len={len} stride={stride} i={i}"
                    );
                }
                #[cfg(target_arch = "aarch64")]
                {
                    let mut neon = base.clone();
                    unsafe { simd::pvq_rotate_pass_neon(&mut neon, stride, a, b) };
                    for i in 0..len {
                        assert_eq!(scalar[i].to_bits(), neon[i].to_bits());
                    }
                }
                #[cfg(target_arch = "riscv64")]
                if simd::rvv_available() && stride >= 4 {
                    let mut rvv = base.clone();
                    unsafe { simd::pvq_rotate_pass_rvv(&mut rvv, stride, a, b) };
                    for i in 0..len {
                        assert_eq!(scalar[i].to_bits(), rvv[i].to_bits());
                    }
                }
                #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
                if simd::power9_available() {
                    let mut vsx = base.clone();
                    unsafe { simd::pvq_rotate_pass_vsx(&mut vsx, stride, a, b) };
                    for i in 0..len {
                        assert_eq!(scalar[i].to_bits(), vsx[i].to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn dispatch_capabilities_are_consistent() {
    #[cfg(target_arch = "aarch64")]
    assert!(simd::has_neon());
    assert_eq!(
        simd::rvv_available(),
        cfg!(target_arch = "riscv64") && simd::rvv_available()
    );
}

#[test]
fn fir8_dot_matches_scalar_bit_for_bit() {
    let mut state = 0xdeadbeefu32;
    let mut cases = 0usize;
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
        assert_eq!(
            simd::fir8_dot_scalar(&h, &c),
            simd::fir8_dot(&h, &c),
            "case {cases} h={h:?} c={c:?}"
        );
        #[cfg(target_arch = "riscv64")]
        if simd::rvv_available() {
            let mut got = 0i64;
            unsafe { simd::fir8_dot_rvv(h.as_ptr(), c.as_ptr(), &mut got) };
            assert_eq!(simd::fir8_dot_scalar(&h, &c), got);
        }
        cases += 1;
    }
    assert_eq!(cases, 256);
}

#[test]
fn postfilter_comb_add_matches_scalar_bit_for_bit() {
    let mut state = 0x31415926u32;
    for &len in &[32usize, 33, 40, 47, 64, 96, 127, 256, 305] {
        for &period in &[2usize, 3, 4, 5, 6, 7, 8, 15, 16, 17, 31, 64] {
            if len < period + 8 {
                continue;
            }
            let base: Vec<f32> = (0..len)
                .map(|_| ((xorshift(&mut state) as f32) / 4294967296.0) * 2.0 - 1.0)
                .collect();
            for &(gain, g0, g1, g2) in &[
                (0.46875f32, 0.3066406250f32, 0.21704062f32, 0.12963867f32),
                (0.09375, 0.4638671875, 0.2680664062, 0.0),
                (0.28125, 0.7998046875, 0.1000976562, 0.0),
                (0.0, 0.3, 0.2, 0.1),
            ] {
                let start = period + 2 + (len % 5);
                let end = len - (len % 3);
                if end <= start {
                    continue;
                }
                let mut scalar = base.clone();
                let mut dispatched = base.clone();
                simd::postfilter_comb_add_scalar(&mut scalar, start, end, period, gain, g0, g1, g2);
                simd::postfilter_comb_add(&mut dispatched, start, end, period, gain, g0, g1, g2);
                for i in 0..len {
                    assert_eq!(
                        scalar[i].to_bits(),
                        dispatched[i].to_bits(),
                        "len={len} period={period} i={i}"
                    );
                }
                #[cfg(target_arch = "aarch64")]
                {
                    let mut neon = base.clone();
                    unsafe {
                        simd::postfilter_comb_add_neon(
                            &mut neon, start, end, period, gain, g0, g1, g2,
                        );
                    }
                    for i in 0..len {
                        assert_eq!(scalar[i].to_bits(), neon[i].to_bits());
                    }
                }
                #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
                if simd::power9_available() {
                    let mut vsx = base.clone();
                    unsafe {
                        simd::postfilter_comb_add_vsx(
                            &mut vsx, start, end, period, gain, g0, g1, g2,
                        );
                    }
                    for i in 0..len {
                        assert_eq!(scalar[i].to_bits(), vsx[i].to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn postfilter_crossfade_matches_scalar_bit_for_bit() {
    use std::sync::OnceLock;
    static W: OnceLock<[f32; 120]> = OnceLock::new();
    let w = W.get_or_init(|| {
        let mut w = [0.0f32; 120];
        for n in 0..120 {
            let x = std::f32::consts::PI * (n as f32 + 0.5) / 240.0;
            w[n] = (std::f32::consts::FRAC_PI_2 * x.sin() * x.sin()).sin();
        }
        w
    });
    let mut w_sq = [0.0f32; 120];
    for i in 0..120 {
        w_sq[i] = w[i] * w[i];
    }
    let mut state = 0x27182818u32;
    for &len in &[40usize, 64, 65, 96, 127, 200, 305] {
        for &(fp, tp) in &[
            (4usize, 4usize),
            (4, 5),
            (5, 4),
            (5, 5),
            (4, 6),
            (6, 4),
            (5, 6),
            (6, 5),
            (6, 6),
            (15, 15),
            (15, 31),
            (31, 16),
            (64, 64),
        ] {
            let base: Vec<f32> = (0..len)
                .map(|_| ((xorshift(&mut state) as f32) / 4294967296.0) * 2.0 - 1.0)
                .collect();
            let start = fp.max(tp) + 2;
            for &end in &[start + 1, start + 3, start + 4, start + 7, len] {
                if end > len || end <= start {
                    continue;
                }
                for &local_base in &[0usize, 5] {
                    if local_base + (end - local_base) > 120 && end > local_base + 120 {
                        continue;
                    }
                    let mut scalar = base.clone();
                    let mut dispatched = base.clone();
                    simd::postfilter_crossfade_add_scalar(
                        &mut scalar,
                        start,
                        end,
                        local_base,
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
                        &mut dispatched,
                        start,
                        end,
                        local_base,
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
                        assert_eq!(scalar[i].to_bits(), dispatched[i].to_bits());
                    }
                    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
                    if simd::power9_available() {
                        let mut vsx = base.clone();
                        unsafe {
                            simd::postfilter_crossfade_add_vsx(
                                &mut vsx,
                                start,
                                end,
                                local_base,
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
                        }
                        for i in 0..len {
                            assert_eq!(scalar[i].to_bits(), vsx[i].to_bits());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn fir8_dot_i16_matches_scalar_bit_for_bit() {
    let mut state = 0x13579bdfu32;
    let fixed_h = [-32768i16, 32767, -1, 1, 0, 12345, -23456, 30000];
    let fixed_c = [30567i16, -3956, 12345, -1, 0, 1, 7, -32768];
    assert_eq!(
        simd::fir8_dot_i16_scalar(&fixed_h, &fixed_c),
        simd::fir8_dot_i16(&fixed_h, &fixed_c)
    );
    let extreme = [-32768i16; 8];
    assert_eq!(simd::fir8_dot_i16_scalar(&extreme, &extreme), 8_589_934_592);
    assert_eq!(
        simd::fir8_dot_i16_scalar(&extreme, &extreme),
        simd::fir8_dot_i16(&extreme, &extreme)
    );
    #[cfg(target_arch = "aarch64")]
    assert_eq!(simd::fir8_dot_i16_scalar(&extreme, &extreme), unsafe {
        simd::fir8_dot_i16_neon(extreme.as_ptr(), extreme.as_ptr())
    });
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    if simd::power9_available() {
        assert_eq!(simd::fir8_dot_i16_scalar(&extreme, &extreme), unsafe {
            simd::fir8_dot_i16_vsx(extreme.as_ptr(), extreme.as_ptr())
        });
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
            let mut got = 0i64;
            unsafe { simd::fir8_dot_i16_rvv(h.as_ptr(), c.as_ptr(), &mut got) };
            assert_eq!(simd::fir8_dot_i16_scalar(&h, &c), got);
        }
        #[cfg(target_arch = "aarch64")]
        {
            let got = unsafe { simd::fir8_dot_i16_neon(h.as_ptr(), c.as_ptr()) };
            assert_eq!(simd::fir8_dot_i16_scalar(&h, &c), got);
        }
        #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
        if simd::power9_available() {
            let got = unsafe { simd::fir8_dot_i16_vsx(h.as_ptr(), c.as_ptr()) };
            assert_eq!(simd::fir8_dot_i16_scalar(&h, &c), got);
        }
    }
    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    if simd::power9_available() {
        for h_offset in 0..4 {
            for c_offset in 0..4 {
                let h_storage = [1i16, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12];
                let c_storage = [13i16, -14, 15, -16, 17, -18, 19, -20, 21, -22, 23, -24];
                let h = &h_storage[h_offset..h_offset + 8];
                let c: &[i16; 8] = c_storage[c_offset..c_offset + 8].try_into().unwrap();
                let got =
                    unsafe { simd::fir8_dot_i16_vsx(h.as_ptr(), c_storage[c_offset..].as_ptr()) };
                assert_eq!(
                    simd::fir8_dot_i16_scalar(h, c),
                    got,
                    "h_offset={h_offset} c_offset={c_offset}"
                );
            }
        }
    }
}

#[test]
fn overlap_add_matches_scalar_bit_for_bit() {
    use std::sync::OnceLock;
    static W: OnceLock<[f32; 120]> = OnceLock::new();
    let w = *W.get_or_init(|| {
        let mut w = [0.0f32; 120];
        for n in 0..120 {
            let x = std::f32::consts::PI * (n as f32 + 0.5) / 240.0;
            w[n] = (std::f32::consts::FRAC_PI_2 * x.sin() * x.sin()).sin();
        }
        w
    });
    let mut state = 0xabcdef01u32;
    for &count in &[0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 59, 60] {
        for &base in &[0usize, 5, 17, 64] {
            let len = base + 120;
            let base_hist: Vec<f32> = (0..len)
                .map(|_| ((xorshift(&mut state) as f32) / 4294967296.0) * 2000.0 - 1000.0)
                .collect();
            let tails: Vec<f32> = (0..count.max(1))
                .map(|_| ((xorshift(&mut state) as f32) / 4294967296.0) * 2000.0 - 1000.0)
                .collect();
            let tails = &tails[..count];
            let mut scalar = base_hist.clone();
            let mut dispatched = base_hist.clone();
            av_opus::simd::overlap_add_scalar(&mut scalar, base, tails, &w, count);
            av_opus::simd::overlap_add(&mut dispatched, base, tails, &w, count);
            for i in 0..len {
                assert_eq!(
                    scalar[i].to_bits(),
                    dispatched[i].to_bits(),
                    "count={count} base={base} i={i}"
                );
            }
        }
    }
}

#[test]
fn silk_upsample_fir_matches_scalar_bit_for_bit() {
    let mut state = 0x2468ace0u32;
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
        for &input_len in &[1usize, 2, 3, 5, 17, 40, 160] {
            let base = 8usize;
            let mut h = vec![0i16; base + 2 * input_len];
            for value in h.iter_mut().skip(base) {
                *value = (xorshift(&mut state) >> 16) as i16;
            }
            let n_out = input_len * fo / fs;
            let mut scalar = Vec::new();
            let mut dispatched = Vec::new();
            av_opus::simd::silk_upsample_fir_scalar(
                &h,
                base,
                &coefficients,
                &frac_table,
                fo,
                fs,
                n_out,
                &mut scalar,
            );
            av_opus::simd::silk_upsample_fir(
                &h,
                base,
                &coefficients,
                &frac_table,
                fo,
                fs,
                n_out,
                &mut dispatched,
            );
            assert_eq!(scalar.len(), n_out);
            assert_eq!(dispatched.len(), n_out);
            for i in 0..n_out {
                assert_eq!(
                    scalar[i], dispatched[i],
                    "fs={fs} fo={fo} len={input_len} out={i}"
                );
            }
        }
    }

    for &c in &[32767i16, -32768] {
        let coefficients = [[c; 8]; 12];
        let h = [-32768i16; 8];
        let frac_table = [0u8; 97];
        let mut scalar = Vec::new();
        let mut dispatched = Vec::new();
        av_opus::simd::silk_upsample_fir_scalar(
            &h,
            8,
            &coefficients,
            &frac_table,
            1,
            1,
            1,
            &mut scalar,
        );
        av_opus::simd::silk_upsample_fir(
            &h,
            8,
            &coefficients,
            &frac_table,
            1,
            1,
            1,
            &mut dispatched,
        );
        assert_eq!(scalar, dispatched, "coefficient={c}");
        #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
        if simd::power9_available() {
            let mut vsx = Vec::new();
            unsafe {
                simd::silk_upsample_fir_vsx(&h, 8, &coefficients, &frac_table, 1, 1, 1, &mut vsx);
            }
            assert_eq!(scalar, vsx, "direct VSX coefficient={c}");
        }
    }
}

#[test]
fn silk_lpc_dot_matches_scalar_bit_for_bit() {
    let mut state = 0x0badf00du32;
    for len in 1..=16usize {
        for _ in 0..64 {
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
                "len={len}"
            );
            #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
            if simd::power9_available() {
                assert_eq!(
                    simd::silk_lpc_dot_scalar(&z, &a, seed),
                    unsafe { simd::silk_lpc_dot_vsx(&z, &a, seed) },
                    "power9 len={len}"
                );
            }
        }
    }

    #[cfg(all(target_arch = "powerpc64", feature = "power9"))]
    if simd::power9_available() {
        for &(z_len, a_len) in &[
            (1usize, 1usize),
            (5, 3),
            (3, 5),
            (16, 10),
            (10, 16),
            (17, 4),
            (4, 17),
        ] {
            let z_storage: Vec<i32> = (0..z_len + 4)
                .map(|_| xorshift(&mut state) as i32)
                .collect();
            let a_storage: Vec<i32> = (0..a_len + 4)
                .map(|_| xorshift(&mut state) as i32)
                .collect();
            let z = &z_storage[1..1 + z_len];
            let a = &a_storage[2..2 + a_len];
            let seed = xorshift(&mut state) as i32;
            assert_eq!(
                simd::silk_lpc_dot_scalar(z, a, seed),
                unsafe { simd::silk_lpc_dot_vsx(z, a, seed) },
                "z_len={z_len} a_len={a_len}"
            );
        }
        let z: Vec<i32> = (0..16)
            .map(|i| if i % 2 == 0 { i32::MIN } else { i32::MAX })
            .collect();
        let a: Vec<i32> = (0..16)
            .map(|i| match i % 4 {
                0 => i32::MAX,
                1 => i32::MIN,
                2 => -1,
                _ => 1,
            })
            .collect();
        assert_eq!(simd::silk_lpc_dot_scalar(&z, &a, i32::MIN), unsafe {
            simd::silk_lpc_dot_vsx(&z, &a, i32::MIN)
        });
    }
}

#[cfg(all(target_arch = "powerpc64", feature = "power9"))]
#[test]
fn power9_unaligned_subslices_preserve_canaries() {
    if !simd::power9_available() {
        return;
    }
    let mut state = 0x64f0c9a3u32;
    for len in [1usize, 2, 3, 4, 5, 7, 8, 9, 17] {
        for offset in 0..4 {
            let storage: Vec<i32> = (0..len + 8).map(|_| xorshift(&mut state) as i32).collect();
            let input = &storage[offset..offset + len];
            let mut scalar = vec![-1234.5f32; len + 8];
            let mut got = scalar.clone();
            simd::pvq_scale_scalar(input, 0.1234567, &mut scalar[3..]);
            unsafe { simd::pvq_scale_vsx(input, 0.1234567, &mut got[3..]) };
            for i in 0..scalar.len() {
                assert_eq!(
                    scalar[i].to_bits(),
                    got[i].to_bits(),
                    "scale len={len} offset={offset} i={i}"
                );
            }
        }
    }

    for len in [5usize, 9, 17] {
        for stride in [4usize, 5, 8] {
            for offset in 0..4 {
                let storage: Vec<f32> = (0..len + 8)
                    .map(|_| (xorshift(&mut state) as f32) / 4294967296.0)
                    .collect();
                let mut scalar = storage.clone();
                let mut got = storage.clone();
                simd::pvq_rotate_pass_scalar(&mut scalar[offset..offset + len], stride, 0.7, -0.3);
                unsafe {
                    simd::pvq_rotate_pass_vsx(&mut got[offset..offset + len], stride, 0.7, -0.3)
                };
                for i in 0..scalar.len() {
                    assert_eq!(
                        scalar[i].to_bits(),
                        got[i].to_bits(),
                        "rotate len={len} stride={stride} offset={offset} i={i}"
                    );
                }
            }
        }
    }
}

#[test]
fn safe_wrappers_validate_preconditions() {
    let c32 = [0i32; 8];
    let c16 = [0i16; 8];
    assert!(std::panic::catch_unwind(|| simd::fir8_dot(&[0i32; 7], &c32)).is_err());
    assert!(std::panic::catch_unwind(|| simd::fir8_dot_i16(&[0i16; 7], &c16)).is_err());

    let coefficients = [[0i16; 8]; 12];
    let mut frac_table = [0u8; 97];
    let mut out = Vec::new();
    let h = [0i16; 32];
    // fo == 0
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        av_opus::simd::silk_upsample_fir(&h, 8, &coefficients, &frac_table, 0, 8, 1, &mut out)
    }))
    .is_err());
    // fo > 97
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        av_opus::simd::silk_upsample_fir(&h, 8, &coefficients, &frac_table, 98, 8, 1, &mut out)
    }))
    .is_err());
    // base < 8
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        av_opus::simd::silk_upsample_fir(&h, 7, &coefficients, &frac_table, 8, 8, 1, &mut out)
    }))
    .is_err());
    // history too short
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        av_opus::simd::silk_upsample_fir(&h[..7], 8, &coefficients, &frac_table, 8, 8, 1, &mut out)
    }))
    .is_err());
    // coefficient index out of range
    frac_table[0] = 12;
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        av_opus::simd::silk_upsample_fir(&h, 8, &coefficients, &frac_table, 1, 8, 1, &mut out)
    }))
    .is_err());

    let window = [0.0f32; 120];
    let mut hist = vec![0.0f32; 120];
    let tails = [0.0f32; 64];
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        simd::overlap_add(&mut hist[..119], 0, &tails, &window, 1)
    }))
    .is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        simd::overlap_add(&mut hist, 0, &tails, &window, 61)
    }))
    .is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        simd::overlap_add(&mut hist, 0, &tails[..3], &window, 4)
    }))
    .is_err());

    let mut x = vec![0.0f32; 128];
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        simd::postfilter_comb_add(&mut x, 20, 64, 1, 1.0, 0.3, 0.2, 0.1)
    }))
    .is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        simd::postfilter_comb_add(&mut x, 16, 64, 16, 1.0, 0.3, 0.2, 0.1)
    }))
    .is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        simd::postfilter_comb_add(&mut x, 18, 129, 16, 1.0, 0.3, 0.2, 0.1)
    }))
    .is_err());

    let w_sq = [0.5f32; 120];
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        simd::postfilter_crossfade_add(
            &mut x, 20, 64, 0, 1, 1.0, 0.3, 0.2, 0.1, 16, 1.0, 0.3, 0.2, 0.1, &w_sq,
        )
    }))
    .is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        simd::postfilter_crossfade_add(
            &mut x, 17, 64, 0, 16, 1.0, 0.3, 0.2, 0.1, 16, 1.0, 0.3, 0.2, 0.1, &w_sq,
        )
    }))
    .is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        simd::postfilter_crossfade_add(
            &mut x, 20, 129, 0, 16, 1.0, 0.3, 0.2, 0.1, 16, 1.0, 0.3, 0.2, 0.1, &w_sq,
        )
    }))
    .is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        simd::postfilter_crossfade_add(
            &mut x, 20, 130, 0, 16, 1.0, 0.3, 0.2, 0.1, 16, 1.0, 0.3, 0.2, 0.1, &w_sq,
        )
    }))
    .is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        simd::postfilter_crossfade_add(
            &mut x, 20, 64, 21, 16, 1.0, 0.3, 0.2, 0.1, 16, 1.0, 0.3, 0.2, 0.1, &w_sq,
        )
    }))
    .is_err());
}
