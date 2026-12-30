//! Bit allocation for the CELT layer.
//!
//! A port of `celt/rate.c` (`init_caps`, `clt_compute_allocation` and
//! `interp_bits2pulses`) for the 48 kHz mode.

use super::mode::{Mode, NB_EBANDS};
#[cfg(feature = "qext")]
use super::mode::{QextMode, NB_QEXT_BANDS};
use super::quant_bands::MAX_FINE_BITS;
use super::tables;
use crate::range::RangeDecoder;

const BITRES: i32 = 3;
const ALLOC_STEPS: i32 = 6;
const FINE_OFFSET: i32 = 21;
const QTHETA_OFFSET: i32 = 4;
const QTHETA_OFFSET_TWOPHASE: i32 = 16;

/// Unsigned division with the reference's semantics.
#[inline]
fn celt_udiv(n: i32, d: i32) -> i32 {
    ((n as u32) / (d as u32)) as i32
}

/// Compute the per-band bit cap (`init_caps`).
pub fn init_caps(mode: &Mode, cap: &mut [i32; NB_EBANDS], lm: usize, c: usize) {
    for i in 0..NB_EBANDS {
        let n = (mode.eb(i + 1) - mode.eb(i)) << lm;
        cap[i] = (tables::CACHE_CAPS[NB_EBANDS * (2 * lm + c - 1) + i] as i32 + 64)
            * c as i32
            * n as i32
            >> 2;
    }
}

#[allow(clippy::too_many_arguments)]
fn interp_bits2pulses(
    mode: &Mode,
    start: usize,
    end: usize,
    skip_start: usize,
    bits1: &[i32; NB_EBANDS],
    bits2: &[i32; NB_EBANDS],
    thresh: &[i32; NB_EBANDS],
    cap: &[i32; NB_EBANDS],
    mut total: i32,
    balance_out: &mut i32,
    skip_rsv: i32,
    intensity: &mut usize,
    mut intensity_rsv: i32,
    dual_stereo: &mut bool,
    mut dual_stereo_rsv: i32,
    bits: &mut [i32; NB_EBANDS],
    ebits: &mut [i32; NB_EBANDS],
    fine_priority: &mut [i32; NB_EBANDS],
    c: usize,
    lm: usize,
    dec: &mut RangeDecoder,
) -> usize {
    let alloc_floor = (c as i32) << BITRES;
    let stereo = c > 1;
    let log_m = (lm as i32) << BITRES;

    let mut lo = 0;
    let mut hi = 1 << ALLOC_STEPS;
    for _ in 0..ALLOC_STEPS {
        let mid = (lo + hi) >> 1;
        let mut psum = 0;
        let mut done = false;
        for j in (start..end).rev() {
            let tmp = bits1[j] + (mid * bits2[j] >> ALLOC_STEPS);
            if tmp >= thresh[j] || done {
                done = true;
                psum += tmp.min(cap[j]);
            } else if tmp >= alloc_floor {
                psum += alloc_floor;
            }
        }
        if psum > total {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    let mut psum = 0;
    let mut done = false;
    for j in (start..end).rev() {
        let mut tmp = bits1[j] + (lo * bits2[j] >> ALLOC_STEPS);
        if tmp < thresh[j] && !done {
            if tmp >= alloc_floor {
                tmp = alloc_floor;
            } else {
                tmp = 0;
            }
        } else {
            done = true;
        }
        tmp = tmp.min(cap[j]);
        bits[j] = tmp;
        psum += tmp;
    }

    // Decide which bands to skip, working backwards from the end.
    let mut coded_bands = end;
    loop {
        let j = coded_bands - 1;
        if j <= skip_start {
            total += skip_rsv;
            break;
        }
        let mut left = total - psum;
        let percoeff = celt_udiv(left, (mode.eb(coded_bands) - mode.eb(start)) as i32);
        left -= (mode.eb(coded_bands) - mode.eb(start)) as i32 * percoeff;
        let rem = (left - (mode.eb(j) - mode.eb(start)) as i32).max(0);
        let band_width = (mode.eb(coded_bands) - mode.eb(j)) as i32;
        let mut band_bits = bits[j] + percoeff * band_width + rem;

        if band_bits >= thresh[j].max(alloc_floor + (1 << BITRES)) {
            if dec.decode_logp(1) {
                break;
            }
            psum += 1 << BITRES;
            band_bits -= 1 << BITRES;
        }
        psum -= bits[j] + intensity_rsv;
        if intensity_rsv > 0 {
            intensity_rsv = tables::LOG2_FRAC_TABLE[j - start] as i32;
        }
        psum += intensity_rsv;
        if band_bits >= alloc_floor {
            psum += alloc_floor;
            bits[j] = alloc_floor;
        } else {
            bits[j] = 0;
        }
        coded_bands -= 1;
    }

    debug_assert!(coded_bands > start);

    // Code the intensity and dual stereo parameters.
    if intensity_rsv > 0 {
        *intensity = start + dec.decode_uint((coded_bands + 1 - start) as u32) as usize;
    } else {
        *intensity = 0;
    }
    if *intensity <= start {
        total += dual_stereo_rsv;
        dual_stereo_rsv = 0;
    }
    if dual_stereo_rsv > 0 {
        *dual_stereo = dec.decode_logp(1);
    } else {
        *dual_stereo = false;
    }

    // Allocate the remaining bits.
    let mut left = total - psum;
    let percoeff = celt_udiv(left, (mode.eb(coded_bands) - mode.eb(start)) as i32);
    left -= (mode.eb(coded_bands) - mode.eb(start)) as i32 * percoeff;
    for j in start..coded_bands {
        bits[j] += percoeff * (mode.eb(j + 1) - mode.eb(j)) as i32;
    }
    for j in start..coded_bands {
        let tmp = left.min((mode.eb(j + 1) - mode.eb(j)) as i32);
        bits[j] += tmp;
        left -= tmp;
    }

    let mut balance = 0i32;
    let mut j = start;
    while j < coded_bands {
        let n0 = (mode.eb(j + 1) - mode.eb(j)) as i32;
        let n = n0 << lm;
        let bit = bits[j] + balance;

        let mut excess;
        if n > 1 {
            excess = (bit - cap[j]).max(0);
            bits[j] = bit - excess;

            // Compensate for the extra DoF in stereo.
            let den = c as i32 * n
                + if c == 2 && n > 2 && !*dual_stereo && j < *intensity {
                    1
                } else {
                    0
                };

            let nc_log_n = den * (mode.log_n[j] as i32 + log_m);

            // Offset for the number of fine bits by log2(N)/2 + FINE_OFFSET
            // compared to their "fair share" of total/N.
            let mut offset = (nc_log_n >> 1) - den * FINE_OFFSET;

            // N=2 is the only point that doesn't match the curve.
            if n == 2 {
                offset += den << BITRES >> 2;
            }

            // Changing the offset for allocating the second and third fine
            // energy bit.
            if bits[j] + offset < den * 2 << BITRES {
                offset += nc_log_n >> 2;
            } else if bits[j] + offset < den * 3 << BITRES {
                offset += nc_log_n >> 3;
            }

            // Divide with rounding.
            ebits[j] = (bits[j] + offset + (den << (BITRES - 1))).max(0);
            ebits[j] = celt_udiv(ebits[j], den) >> BITRES;

            // Make sure not to bust.
            if c as i32 * ebits[j] > (bits[j] >> BITRES) {
                ebits[j] = bits[j] >> (stereo as usize) >> BITRES;
            }

            // More than that is useless because that's about as far as PVQ
            // can go.
            ebits[j] = ebits[j].min(MAX_FINE_BITS);

            // If we rounded down or capped this band, make it a candidate
            // for the final fine energy pass.
            fine_priority[j] = if ebits[j] * (den << BITRES) >= bits[j] + offset {
                1
            } else {
                0
            };

            // Remove the allocated fine bits; the rest are assigned to PVQ.
            bits[j] -= c as i32 * ebits[j] << BITRES;
        } else {
            // For N=1, all bits go to fine energy except for a single sign
            // bit.
            excess = (bit - ((c as i32) << BITRES)).max(0);
            bits[j] = bit - excess;
            ebits[j] = 0;
            fine_priority[j] = 1;
        }

        // Fine energy can't take advantage of the re-balancing in
        // quant_all_bands().  Instead, do the re-balancing here.
        if excess > 0 {
            let extra_fine =
                (excess >> (stereo as usize + BITRES as usize)).min(MAX_FINE_BITS - ebits[j]);
            ebits[j] += extra_fine;
            let extra_bits = extra_fine * (c as i32) << BITRES;
            fine_priority[j] = if extra_bits >= excess - balance { 1 } else { 0 };
            excess -= extra_bits;
        }
        balance = excess;
        j += 1;
    }
    *balance_out = balance;

    // The skipped bands use all their bits for fine energy.
    for jj in j..end {
        ebits[jj] = bits[jj] >> (stereo as usize) >> BITRES;
        bits[jj] = 0;
        fine_priority[jj] = if ebits[jj] < 1 { 1 } else { 0 };
    }

    coded_bands
}

/// Compute the bit allocation for all bands (`clt_compute_allocation`).
#[allow(clippy::too_many_arguments)]
pub fn clt_compute_allocation(
    mode: &Mode,
    start: usize,
    end: usize,
    offsets: &[i32; NB_EBANDS],
    cap: &[i32; NB_EBANDS],
    alloc_trim: i32,
    intensity: &mut usize,
    dual_stereo: &mut bool,
    total: i32,
    balance: &mut i32,
    pulses: &mut [i32; NB_EBANDS],
    ebits: &mut [i32; NB_EBANDS],
    fine_priority: &mut [i32; NB_EBANDS],
    c: usize,
    lm: usize,
    dec: &mut RangeDecoder,
) -> usize {
    let mut total = total.max(0);
    let mut skip_start = start;

    // Reserve a bit to signal the end of manually skipped bands.
    let skip_rsv = if total >= 1 << BITRES { 1 << BITRES } else { 0 };
    total -= skip_rsv;

    // Reserve bits for the intensity and dual stereo parameters.
    let mut intensity_rsv = 0;
    let mut dual_stereo_rsv = 0;
    if c == 2 {
        intensity_rsv = tables::LOG2_FRAC_TABLE[end - start] as i32;
        if intensity_rsv > total {
            intensity_rsv = 0;
        } else {
            total -= intensity_rsv;
            dual_stereo_rsv = if total >= 1 << BITRES { 1 << BITRES } else { 0 };
            total -= dual_stereo_rsv;
        }
    }

    let mut bits1 = [0i32; NB_EBANDS];
    let mut bits2 = [0i32; NB_EBANDS];
    let mut thresh = [0i32; NB_EBANDS];
    let mut trim_offset = [0i32; NB_EBANDS];

    for j in start..end {
        // Below this threshold, we're sure not to allocate any PVQ bits.
        thresh[j] = ((c as i32) << BITRES)
            .max((3 * (mode.eb(j + 1) - mode.eb(j)) as i32) << lm << BITRES >> 4);
        // Tilt of the allocation curve.
        trim_offset[j] = c as i32
            * (mode.eb(j + 1) - mode.eb(j)) as i32
            * (alloc_trim - 5 - lm as i32)
            * (end - j - 1) as i32
            * (1 << (lm + BITRES as usize))
            >> 6;
        // Giving less resolution to single-coefficient bands because they
        // get more benefit from having one coarse value per coefficient.
        if (mode.eb(j + 1) - mode.eb(j)) << lm == 1 {
            trim_offset[j] -= (c as i32) << BITRES;
        }
    }

    let mut lo = 1i32;
    let mut hi = mode.nb_alloc_vectors as i32 - 1;
    loop {
        let mut done = false;
        let mut psum = 0i32;
        let mid = (lo + hi) >> 1;
        for j in (start..end).rev() {
            let n = (mode.eb(j + 1) - mode.eb(j)) as i32;
            let mut bitsj =
                c as i32 * n * (tables::ALLOC_VECTORS[mid as usize][j] as i32) << lm >> 2;
            if bitsj > 0 {
                bitsj = (bitsj + trim_offset[j]).max(0);
            }
            bitsj += offsets[j];
            if bitsj >= thresh[j] || done {
                done = true;
                psum += bitsj.min(cap[j]);
            } else if bitsj >= (c as i32) << BITRES {
                psum += (c as i32) << BITRES;
            }
        }
        if psum > total {
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
        if lo > hi {
            break;
        }
    }
    hi = lo;
    lo -= 1;

    for j in start..end {
        let n = (mode.eb(j + 1) - mode.eb(j)) as i32;
        let mut bits1j = c as i32 * n * (tables::ALLOC_VECTORS[lo as usize][j] as i32) << lm >> 2;
        let mut bits2j = if hi as usize >= mode.nb_alloc_vectors {
            cap[j]
        } else {
            c as i32 * n * (tables::ALLOC_VECTORS[hi as usize][j] as i32) << lm >> 2
        };
        if bits1j > 0 {
            bits1j = (bits1j + trim_offset[j]).max(0);
        }
        if bits2j > 0 {
            bits2j = (bits2j + trim_offset[j]).max(0);
        }
        if lo > 0 {
            bits1j += offsets[j];
        }
        bits2j += offsets[j];
        if offsets[j] > 0 {
            skip_start = j;
        }
        bits2j = (bits2j - bits1j).max(0);
        bits1[j] = bits1j;
        bits2[j] = bits2j;
    }

    let coded_bands = interp_bits2pulses(
        mode,
        start,
        end,
        skip_start,
        &bits1,
        &bits2,
        &thresh,
        cap,
        total,
        balance,
        skip_rsv,
        intensity,
        intensity_rsv,
        dual_stereo,
        dual_stereo_rsv,
        pulses,
        ebits,
        fine_priority,
        c,
        lm,
        dec,
    );
    let _ = QTHETA_OFFSET;
    let _ = QTHETA_OFFSET_TWOPHASE;
    coded_bands
}

/// Decode one per-band depth for the QEXT extra allocation
/// (`ec_dec_depth`).
#[cfg(feature = "qext")]
fn ec_dec_depth(dec: &mut RangeDecoder, cap: i32, last: &mut i32) -> i32 {
    const LAST_ZERO: [u8; 3] = [64, 50, 0];
    const LAST_CAP: [u8; 3] = [110, 60, 0];
    const LAST_OTHER: [u8; 4] = [120, 112, 70, 0];

    let sym = if *last == 0 {
        let s = dec.decode_icdf_raw(&LAST_ZERO, 7) as i32;
        if s == 2 {
            3
        } else {
            s
        }
    } else if *last == cap {
        let s = dec.decode_icdf_raw(&LAST_CAP, 7) as i32;
        if s == 2 {
            3
        } else {
            s
        }
    } else {
        dec.decode_icdf_raw(&LAST_OTHER, 7) as i32
    };
    let depth = match sym {
        0 => 0,
        1 => cap,
        2 => *last,
        _ => 1 + dec.decode_uint(cap as u32) as i32,
    };
    *last = depth;
    depth
}

/// Split the extension bit budget between the main CELT bands and the QEXT
/// bands (`clt_compute_extra_allocation`, decoder path).
///
/// `extra_pulses` and `extra_equant` hold one entry per band of the main
/// layer followed by one per QEXT band.
#[cfg(feature = "qext")]
#[allow(clippy::too_many_arguments)]
pub fn clt_compute_extra_allocation(
    mode: &Mode,
    qext_mode: Option<&QextMode>,
    start: usize,
    end: usize,
    qext_end: usize,
    total: i32,
    extra_pulses: &mut [i32],
    extra_equant: &mut [i32],
    c: usize,
    lm: usize,
    dec: &mut RangeDecoder,
) {
    let mut last = 0i32;
    let tot_bands = if qext_mode.is_some() {
        end + qext_end
    } else {
        end
    };

    let mut cap = [0i32; NB_EBANDS + NB_QEXT_BANDS];
    for v in cap.iter_mut().take(end).skip(start) {
        *v = 14;
    }
    if qext_mode.is_some() {
        for i in 0..qext_end {
            cap[end + i] = 14;
        }
    }

    if total <= 0 {
        for i in start..NB_EBANDS + qext_end {
            extra_pulses[i] = 0;
            extra_equant[i] = 0;
        }
        return;
    }

    let mut depth = [0i32; NB_EBANDS + NB_QEXT_BANDS];
    for i in start..tot_bands {
        if dec.tell_frac() as i32 + 80 < (dec.len() as i32) << BITRES {
            depth[i] = ec_dec_depth(dec, 4 * cap[i], &mut last);
        } else {
            depth[i] = 0;
        }
    }

    for i in start..end {
        extra_equant[i] = (depth[i] + 3) >> 2;
        extra_pulses[i] = ((((mode.eb(i + 1) - mode.eb(i)) << lm) as i32 - 1)
            * c as i32
            * depth[i]
            * (1 << BITRES)
            + 2)
            >> 2;
    }
    if let Some(qext) = qext_mode {
        for i in 0..qext_end {
            extra_equant[end + i] = (depth[end + i] + 3) >> 2;
            extra_pulses[end + i] = ((((qext.eb(i + 1) - qext.eb(i)) << lm) as i32 - 1)
                * c as i32
                * depth[end + i]
                * (1 << BITRES)
                + 2)
                >> 2;
        }
    }
}
