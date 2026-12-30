//! Combinatorial pulse decoding (PVQ codeword to pulse vector).
//!
//! A port of the non-small-footprint `cwrsi()`/`decode_pulses()` from
//! `celt/cwrs.c`.

use super::tables;

/// The PVQ U table: row starts and row data.
///
/// The QEXT build uses the extended PVQ U rows (`CWRS_EXTRA_ROWS`).
#[inline(always)]
fn pvq_u_table() -> (&'static [usize], &'static [u32]) {
    #[cfg(feature = "qext")]
    {
        (&tables::QEXT_PVQ_U_ROW, &tables::QEXT_PVQ_U_DATA)
    }
    #[cfg(not(feature = "qext"))]
    {
        (&tables::PVQ_U_ROW, &tables::PVQ_U_DATA)
    }
}

#[inline(always)]
fn pvq_u(n: usize, k: usize) -> u32 {
    let (a, b) = if n < k { (n, k) } else { (k, n) };
    let (rows, data) = pvq_u_table();
    data[rows[a] + b]
}

#[inline(always)]
fn pvq_v(n: usize, k: usize) -> u32 {
    pvq_u(n, k) + pvq_u(n, k + 1)
}

/// Find the largest `k' <= k` with `U(n, k') <= i`, returning `(k', U(n, k'))`.
///
/// This is the search of the `k >= n` branch of [`cwrsi`], which has the
/// invariants `n <= k` and `U(n, n) <= i`.  In that branch `min(n, k')` is
/// always `n`, so `U(n, k')` is one contiguous table row (entry `k'` of row
/// `n`): the search scans memory linearly instead of doing the
/// swap-and-index of [`pvq_u`] at every step, and because the row is
/// nondecreasing one comparison can discard a whole group.
#[inline]
fn pvq_u_floor(n: usize, mut k: usize, i: u32) -> (usize, u32) {
    let (rows, data) = pvq_u_table();
    // Same panic as the `pvq_u` access this replaces.
    let start = rows[n];
    // `U(n, k)` is increasing for `k` in `n..row_len`.  Past the end the flat
    // table continues with the next row, which is not monotone, so the fast
    // scan only runs inside the row; out-of-row indices fall back to the
    // exact scalar access pattern.
    let end = rows.get(n + 1).copied().unwrap_or(data.len());
    if k < end - start {
        // SAFETY: `k < row_len` and `k` only decreases, so every access
        // below is in bounds of the row (and of `data`).
        unsafe {
            let row = data.as_ptr().add(start);
            // Skip whole groups while even their lowest entry is above `i`.
            // The answer is never below `n` because `U(n, n) <= i`.
            while k >= n + 7 && *row.add(k - 7) > i {
                k -= 8;
            }
            while k >= n + 3 && *row.add(k - 3) > i {
                k -= 4;
            }
            while *row.add(k) > i {
                k -= 1;
            }
            return (k, *row.add(k));
        }
    }
    // Out of the table: preserve the scalar behaviour (including the panic
    // for indices the table does not cover).
    loop {
        let p = pvq_u(n, k);
        if i >= p {
            return (k, p);
        }
        k -= 1;
    }
}

/// Decode the PVQ index into `y`, returning the squared norm of the vector.
pub fn cwrsi(n: usize, k: usize, mut i: u32, y: &mut [i32]) -> f32 {
    assert!(k > 0);
    assert!(n > 1);
    let mut n = n;
    let mut k = k;
    // The squared norm is an integer (the sum of the squared components of a
    // PVQ vector with `k` pulses is at most `k * k`), so it is accumulated
    // exactly in an integer and converted once.  This is bit-identical to the
    // f32 accumulation it replaces: every partial sum is an integer below
    // 2^24 and therefore exactly representable.
    let mut yy = 0u32;
    let mut j = 0usize;

    while n > 2 {
        if k >= n {
            // Lots of pulses case.
            let p = pvq_u(n, k + 1);
            let s = if i >= p {
                i -= p;
                -1i32
            } else {
                0
            };
            let k0 = k;
            let q = pvq_u(n, n);
            let mut p;
            if q > i {
                k = n;
                loop {
                    k -= 1;
                    p = pvq_u(k, n);
                    if i >= p {
                        break;
                    }
                }
            } else {
                // `U(n, k')` is the contiguous row `n` of the table here.
                let found = pvq_u_floor(n, k, i);
                k = found.0;
                p = found.1;
            }
            i -= p;
            let val = ((k0 - k) as i32 + s) ^ s;
            y[j] = val;
            yy += (val * val) as u32;
        } else {
            // Lots of dimensions case.
            let p = pvq_u(k, n);
            let q = pvq_u(k + 1, n);
            if p <= i && i < q {
                i -= p;
                y[j] = 0;
            } else {
                let s = if i >= q {
                    i -= q;
                    -1i32
                } else {
                    0
                };
                let k0 = k;
                let mut p;
                loop {
                    k -= 1;
                    p = pvq_u(k, n);
                    if i >= p {
                        break;
                    }
                }
                i -= p;
                let val = ((k0 - k) as i32 + s) ^ s;
                y[j] = val;
                yy += (val * val) as u32;
            }
        }
        j += 1;
        n -= 1;
    }

    // n == 2
    {
        let p = 2 * k as u32 + 1;
        let s = if i >= p {
            i -= p;
            -1i32
        } else {
            0
        };
        let k0 = k as u32;
        let kk = (i + 1) >> 1;
        if kk != 0 {
            i -= 2 * kk - 1;
        }
        let val = ((k0 - kk) as i32 + s) ^ s;
        y[j] = val;
        yy += (val * val) as u32;
        j += 1;
        k = kk as usize;
    }

    // n == 1
    {
        let s = -(i as i32);
        let val = (k as i32 + s) ^ s;
        y[j] = val;
        yy += (val * val) as u32;
    }

    yy as f32
}

/// Decode one PVQ codeword, returning the squared norm (`decode_pulses`).
pub fn decode_pulses(
    y: &mut [i32],
    n: usize,
    k: usize,
    rd: &mut crate::range::RangeDecoder,
) -> f32 {
    let idx = rd.decode_uint(pvq_v(n, k));
    cwrsi(n, k, idx, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u_values() {
        assert_eq!(pvq_u(1, 1), 1);
        assert_eq!(pvq_u(2, 5), 9);
        assert_eq!(pvq_u(3, 4), 25);
        assert_eq!(pvq_u(4, 4), 63);
        assert_eq!(pvq_u(8, 8), 48639);
    }

    #[test]
    fn cwrsi_known_vectors() {
        // (n=8, k=22, i=68441748) from the reference unit test data.
        let mut y = [0i32; 8];
        let yy = cwrsi(8, 22, 68441748, &mut y);
        assert_eq!(y, [0, 0, -1, -1, 4, 8, -4, 4]);
        assert_eq!(yy, 114.0);
    }

    /// The original linear search, as the definition of the table row scan.
    fn pvq_u_floor_scalar(n: usize, k: usize, i: u32) -> (usize, u32) {
        let mut k = k;
        loop {
            let p = pvq_u(n, k);
            if i >= p {
                return (k, p);
            }
            k -= 1;
        }
    }

    #[test]
    fn row_scan_matches_linear_search() {
        let (rows, data) = pvq_u_table();
        for n in 2..rows.len() {
            let row = &data[rows[n]..];
            for k in n..row.len().min(160) {
                let lo = row[n];
                for i in [
                    lo,
                    row[k].saturating_sub(1),
                    row[k],
                    row[k] + 1,
                    (lo + row[k]) / 2,
                ] {
                    if i < lo {
                        // The search requires U(n, n) <= i.
                        continue;
                    }
                    let (ka, pa) = pvq_u_floor(n, k, i);
                    let (kb, pb) = pvq_u_floor_scalar(n, k, i);
                    assert_eq!((ka, pa), (kb, pb), "n={n} k={k} i={i}");
                }
            }
        }
    }

    /// Original `cwrsi`, kept as the reference for the optimized one.
    fn cwrsi_reference(n: usize, k: usize, mut i: u32, y: &mut [i32]) -> f32 {
        assert!(k > 0);
        assert!(n > 1);
        let mut n = n;
        let mut k = k;
        let mut yy = 0f32;
        let mut j = 0usize;

        while n > 2 {
            if k >= n {
                let p = pvq_u(n, k + 1);
                let s = if i >= p {
                    i -= p;
                    -1i32
                } else {
                    0
                };
                let k0 = k;
                let q = pvq_u(n, n);
                let mut p;
                if q > i {
                    k = n;
                    loop {
                        k -= 1;
                        p = pvq_u(k, n);
                        if i >= p {
                            break;
                        }
                    }
                } else {
                    loop {
                        p = pvq_u(n, k);
                        if i >= p {
                            break;
                        }
                        k -= 1;
                    }
                }
                i -= p;
                let val = ((k0 - k) as i32 + s) ^ s;
                y[j] = val;
                yy += val as f32 * val as f32;
            } else {
                let p = pvq_u(k, n);
                let q = pvq_u(k + 1, n);
                if p <= i && i < q {
                    i -= p;
                    y[j] = 0;
                } else {
                    let s = if i >= q {
                        i -= q;
                        -1i32
                    } else {
                        0
                    };
                    let k0 = k;
                    let mut p;
                    loop {
                        k -= 1;
                        p = pvq_u(k, n);
                        if i >= p {
                            break;
                        }
                    }
                    i -= p;
                    let val = ((k0 - k) as i32 + s) ^ s;
                    y[j] = val;
                    yy += val as f32 * val as f32;
                }
            }
            j += 1;
            n -= 1;
        }

        {
            let p = 2 * k as u32 + 1;
            let s = if i >= p {
                i -= p;
                -1i32
            } else {
                0
            };
            let k0 = k as u32;
            let kk = (i + 1) >> 1;
            if kk != 0 {
                i -= 2 * kk - 1;
            }
            let val = ((k0 - kk) as i32 + s) ^ s;
            y[j] = val;
            yy += val as f32 * val as f32;
            j += 1;
            k = kk as usize;
        }

        {
            let s = -(i as i32);
            let val = (k as i32 + s) ^ s;
            y[j] = val;
            yy += val as f32 * val as f32;
        }

        yy
    }

    fn xorshift(state: &mut u32) -> u32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *state = x;
        x
    }

    #[test]
    fn cwrsi_matches_reference() {
        let mut state = 0x1234_5678u32;
        let (rows, data) = pvq_u_table();
        let in_table = |n: usize, k: usize| {
            let (a, b) = if n < k { (n, k) } else { (k, n) };
            rows[a] + b < data.len()
        };
        for _ in 0..20000 {
            let n = 3 + (xorshift(&mut state) as usize % 12);
            let k = 1 + (xorshift(&mut state) as usize % 14);
            if !in_table(n, k) || !in_table(n, k + 1) {
                continue;
            }
            let total = pvq_v(n, k);
            if total == 0 {
                continue;
            }
            let i = xorshift(&mut state) % total;
            let mut a = vec![0i32; n];
            let mut b = vec![0i32; n];
            let ya = cwrsi(n, k, i, &mut a);
            let yb = cwrsi_reference(n, k, i, &mut b);
            assert_eq!(a, b, "n={n} k={k} i={i}");
            assert_eq!(ya.to_bits(), yb.to_bits(), "n={n} k={k} i={i}");
        }
    }

    /// Timing probe for the PVQ search (`cargo test --release -- --ignored`).
    #[test]
    #[ignore]
    fn bench_cwrsi() {
        use std::hint::black_box;
        use std::time::Instant;
        // Shapes seen in the conformance corpus.
        let cases = [
            (4usize, 128usize, 400u32),
            (6, 88, 350),
            (3, 128, 330),
            (9, 26, 180),
            (11, 18, 120),
            (8, 36, 45),
            (8, 8, 40),
            (16, 8, 40),
            (16, 12, 30),
            (24, 9, 20),
        ];
        let mut sum = 0f32;
        let iters = 2000;
        let mut total_new = 0.0f64;
        let mut total_ref = 0.0f64;
        for &(n, k, w) in &cases {
            let total = pvq_v(n, k);
            let mut y = [0i32; 32];
            let start = Instant::now();
            for _ in 0..iters {
                for t in 0..w {
                    let i = (t * 2654435761 + 12345) % total;
                    sum += cwrsi(black_box(n), black_box(k), black_box(i), &mut y[..n]);
                }
            }
            let elapsed = start.elapsed();
            let start = Instant::now();
            for _ in 0..iters {
                for t in 0..w {
                    let i = (t * 2654435761 + 12345) % total;
                    sum += cwrsi_reference(black_box(n), black_box(k), black_box(i), &mut y[..n]);
                }
            }
            let elapsed_ref = start.elapsed();
            let calls = (iters * w) as f64;
            total_new += elapsed.as_secs_f64();
            total_ref += elapsed_ref.as_secs_f64();
            println!(
                "n={n:2} k={k:3}: {:6.1} ns/call, reference {:6.1} ns/call ({:.2}x)",
                elapsed.as_nanos() as f64 / calls,
                elapsed_ref.as_nanos() as f64 / calls,
                elapsed_ref.as_secs_f64() / elapsed.as_secs_f64(),
            );
        }
        println!(
            "cwrsi overall: {:.2}x, checksum {}",
            total_ref / total_new,
            black_box(sum)
        );
    }
}
