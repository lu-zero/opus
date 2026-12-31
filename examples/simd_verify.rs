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
        cases += 1;
    }

    println!(
        "simd_verify: ok cases={} neon={} rvv={}",
        cases,
        simd::has_neon(),
        simd::rvv_available()
    );
}
