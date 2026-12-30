//! Soft clipping for loud signals (`opus_pcm_soft_clip`).
//!
//! This is a port of `opus_pcm_soft_clip_impl()` from libopus `src/opus.c`.
//! It is applied to the float output before converting to 16-bit PCM, like
//! the reference `opus_decode()` does.

/// Soft-clip `x` in place.
///
/// `channels` is the number of interleaved channels and `memory` keeps the
/// non-linearity state across calls (one entry per channel).
pub fn soft_clip(x: &mut [f32], channels: usize, memory: &mut [f32]) {
    if channels < 1 || memory.len() < channels || x.is_empty() {
        return;
    }
    let n = x.len() / channels;
    if n < 1 {
        return;
    }

    // The non-linearity is only defined on [-2, 2]; clamp first like
    // opus_limit2_checkwithin1().  This also turns NaNs into -2.
    for v in x.iter_mut() {
        if !(*v <= 2.0 && *v >= -2.0) {
            *v = if *v > 2.0 { 2.0 } else { -2.0 };
        }
    }

    for c in 0..channels {
        let mut a = memory[c];

        // Continue applying the non-linearity from the previous block.
        for i in 0..n {
            let v = x[i * channels + c];
            if v * a >= 0.0 {
                break;
            }
            x[i * channels + c] = v + a * v * v;
        }

        let mut curr = 0;
        let x0 = x[c];
        loop {
            let mut i = curr;
            while i < n {
                let v = x[i * channels + c];
                if v > 1.0 || v < -1.0 {
                    break;
                }
                i += 1;
            }
            if i == n {
                a = 0.0;
                break;
            }

            let mut peak_pos = i;
            let mut start = i;
            let mut end = i;
            let vi = x[i * channels + c];
            let mut maxval = vi.abs();

            // First zero crossing before the peak.
            while start > 0 && vi * x[(start - 1) * channels + c] >= 0.0 {
                start -= 1;
            }
            // First zero crossing after the peak, tracking the real peak.
            while end < n && vi * x[end * channels + c] >= 0.0 {
                let v = x[end * channels + c].abs();
                if v > maxval {
                    maxval = v;
                    peak_pos = end;
                }
                end += 1;
            }

            // Special case: clipping starts before the first zero crossing.
            let special = start == 0 && vi * x[c] >= 0.0;

            // Compute a such that maxval + a*maxval^2 = 1.
            a = (maxval - 1.0) / (maxval * maxval);
            a += a * 2.4e-7;
            if vi > 0.0 {
                a = -a;
            }
            for j in start..end {
                let v = x[j * channels + c];
                x[j * channels + c] = v + a * v * v;
            }

            if special && peak_pos >= 2 {
                // Ramp from the first sample to the peak to avoid a
                // discontinuity at the start of the block.
                let mut offset = x0 - x[c];
                let delta = offset / peak_pos as f32;
                for j in curr..peak_pos {
                    offset -= delta;
                    let v = x[j * channels + c] + offset;
                    x[j * channels + c] = v.clamp(-1.0, 1.0);
                }
            }

            curr = end;
            if curr == n {
                break;
            }
        }
        memory[c] = a;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_signal_is_unchanged() {
        let mut x = [0.5f32, -0.25, 0.75, -0.1];
        let mut mem = [0.0f32; 2];
        soft_clip(&mut x, 2, &mut mem);
        assert_eq!(x, [0.5, -0.25, 0.75, -0.1]);
        assert_eq!(mem, [0.0, 0.0]);
    }

    #[test]
    fn loud_signal_is_bounded() {
        let mut state = 0x1234_5678u32;
        let mut x = Vec::new();
        for _ in 0..4000 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            x.push((state as f32 / u32::MAX as f32) * 6.0 - 3.0);
        }
        let mut mem = [0.0f32; 2];
        soft_clip(&mut x, 2, &mut mem);
        assert!(x.iter().all(|v| v.abs() <= 1.0 + 1e-5), "still above 1.0");
        assert!(x.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn state_continues_across_blocks() {
        let mut mem = [0.0f32; 1];
        let mut first = [2.0f32];
        soft_clip(&mut first, 1, &mut mem);
        assert!(first[0] <= 1.0);
        assert!(mem[0] != 0.0);

        // A same-sign sample at the start of the next block is pulled by the
        // remembered non-linearity, unlike the same call with fresh state.
        let mut second = [0.5f32];
        soft_clip(&mut second, 1, &mut mem);
        let mut fresh = [0.5f32];
        soft_clip(&mut fresh, 1, &mut [0.0f32; 1]);
        assert!(
            second[0] < fresh[0],
            "state was not continued: {} vs {}",
            second[0],
            fresh[0]
        );
        // The quiet block has no peak, so the state is cleared again.
        assert_eq!(mem[0], 0.0);
    }

    #[test]
    fn golden_against_libopus() {
        // Generated by tools/gen_softclip_reference.c.
        let corpus = include_str!("../tests/data/softclip_reference.txt");
        let mut lines = corpus.lines();
        let mut worst = 0.0f32;
        let mut block = 0;
        while let Some(line) = lines.next() {
            // header: c <C> n <N> mem <m0> <m1>
            let h: Vec<&str> = line.split_whitespace().collect();
            let channels: usize = h[1].parse().unwrap();
            let n: usize = h[3].parse().unwrap();
            let mut mem = [h[5].parse::<f32>().unwrap(), h[6].parse::<f32>().unwrap()];
            let input: Vec<f32> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            let expected: Vec<f32> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            let mut x = input;
            assert_eq!(x.len(), n * channels);
            soft_clip(&mut x, channels, &mut mem);
            for (i, (a, b)) in x.iter().zip(expected.iter()).enumerate() {
                if (a - b).abs() > 1e-5 {
                    eprintln!(
                        "block {block} channels {channels} n {n} sample {i}: ours {a} expected {b}"
                    );
                }
                worst = worst.max((a - b).abs());
            }
            block += 1;
        }
        assert!(worst < 1e-5, "worst deviation {worst}");
    }
}
