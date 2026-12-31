//! Soft clipping and sample output conversion (`docs/spec/soft-clip.md`).

/// Apply soft clipping in place to interleaved float samples.
///
/// `samples` is interleaved with `channels` channels and `frames` samples per
/// channel.  `memory` holds one `a` value per channel and is updated in place.
pub fn soft_clip(samples: &mut [f32], channels: usize, frames: usize, memory: &mut [f32]) {
    let Some(count) = frames.checked_mul(channels) else {
        return;
    };
    if frames < 1 || channels == 0 || memory.len() < channels || samples.len() < count {
        return;
    }

    // Clamp every sample to -2..2 first.
    for v in samples.iter_mut().take(count) {
        if *v > 2.0 {
            *v = 2.0;
        } else if *v < -2.0 {
            *v = -2.0;
        }
    }

    let n = frames;
    for c in 0..channels {
        let mut a = memory[c];
        // Channel samples in place (stride channels).
        let get = |k: usize, s: &[f32]| s[k * channels + c];
        let set = |k: usize, val: f32, s: &mut [f32]| s[k * channels + c] = val;

        // Continue the previous curve.
        if a != 0.0 {
            let mut i = 0usize;
            while i < n {
                let xi = get(i, samples);
                if xi * a >= 0.0 {
                    break;
                }
                set(i, xi + a * xi * xi, samples);
                i += 1;
            }
        }

        let x0 = get(0, samples);
        let mut curr = 0usize;
        loop {
            // 1. Find first i >= curr with x[i] > 1 or x[i] < -1.
            let mut i = curr;
            while i < n {
                let xi = get(i, samples);
                if xi > 1.0 || xi < -1.0 {
                    break;
                }
                i += 1;
            }
            if i >= n {
                a = 0.0;
                break;
            }
            let xi = get(i, samples);

            // 2. start: go back while x[i] * x[start-1] >= 0.
            let mut start = i;
            while start > 0 && xi * get(start - 1, samples) >= 0.0 {
                start -= 1;
            }
            // 3. end: go forward while end < n and x[i] * x[end] >= 0.
            let mut end = i;
            while end < n && xi * get(end, samples) >= 0.0 {
                end += 1;
            }

            // 4. m = largest magnitude in i..end-1, p = first position.
            let mut m = 0f32;
            let mut p = i;
            for k in i..end {
                let v = get(k, samples).abs();
                if v > m {
                    m = v;
                    p = k;
                }
            }

            // 5. a = (m - 1) / (m * m) * (1 + 2.4e-7), negated if x[i] > 0.
            let mut new_a = (m - 1.0) / (m * m);
            new_a *= 1.0 + 2.4e-7;
            if xi > 0.0 {
                new_a = -new_a;
            }
            a = new_a;

            // 6. Apply the curve to the run.
            for k in start..end {
                let v = get(k, samples);
                set(k, v + a * v * v, samples);
            }

            // 7. Ramp if the run starts at 0 and the peak is at position >= 2.
            if start == 0 && p >= 2 {
                let d = x0 - get(0, samples);
                for k in 0..p {
                    let v = get(k, samples) + d * (p - 1 - k) as f32 / p as f32;
                    set(k, v.clamp(-1.0, 1.0), samples);
                }
            }

            // 8.
            curr = end;
            if curr == n {
                break;
            }
        }
        memory[c] = a;
    }
}

/// Convert a float sample to 16-bit: multiply by 32768, clamp, round ties to
/// even.
#[inline]
pub fn float_to_i16(x: f32) -> i16 {
    let v = (x * 32768.0).clamp(-32768.0, 32767.0);
    v.round_ties_even() as i16
}

/// Convert interleaved float output to interleaved 16-bit output.
pub fn convert_to_i16(input: &[f32], output: &mut [i16]) {
    for (i, o) in input.iter().zip(output.iter_mut()) {
        *o = float_to_i16(*i);
    }
}
