//! SILK bitstream symbols and decoded frame parameters.

use crate::range::RangeDecoder;

use super::filters::{decode_gains, lsf_vector, order_len};
use super::icdf;
use super::state::{ChannelState, SignalType};
use super::tables::*;

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct FrameParams {
    pub signal_type: SignalType,
    pub offset_type: usize,
    pub active: bool,
    pub conditional: bool,
    pub independent: bool,
    pub no_ltp_scale: bool,
    pub coded_gains: [i32; 4],
    pub gains: [i32; 4],
    pub gain_index: i32,
    pub lsf_index: usize,
    pub lsf: [i32; 16],
    pub lsf_interpolation: usize,
    pub lag_index: i32,
    pub lag: [usize; 4],
    pub ltp_class: usize,
    pub ltp_indices: [usize; 4],
    pub ltp_filters: [[i32; 5]; 4],
    pub ltp_scale: i32,
    pub seed: i32,
    pub q: [i32; 320],
    pub n: usize,
    pub subframes: usize,
    pub wide: bool,
}

impl FrameParams {
    #[allow(clippy::too_many_arguments)]
    pub fn read(
        rd: &mut RangeDecoder,
        channel: &mut ChannelState,
        fs_khz: u32,
        subframes: usize,
        active: bool,
        conditional: bool,
        no_ltp_scale: bool,
        synthesize: bool,
    ) -> Self {
        let n = fs_khz as usize * 5 * subframes;
        let wide = fs_khz == 16;
        let d = order_len(wide);
        // The active table has two entries for each signal type.  Inactive
        // frames use the two-entry inactive table instead.
        let t = if active {
            rd.decode_symbol_256_icdf(&icdf::FRAME_TYPE_ACTIVE_ICDF) as u32 + 2
        } else {
            // An inactive activity bit selects the inactive table.  The type
            // itself is still read for every frame.
            rd.decode_symbol_256_icdf(&icdf::FRAME_TYPE_INACTIVE_ICDF) as u32
        };
        let signal_type = SignalType::from_t(t);
        let offset_type = (t & 1) as usize;
        let voiced = signal_type.voiced();
        let v = if voiced { 1 } else { 0 };

        let mut coded_gains = [0i32; 4];
        if conditional {
            coded_gains[0] = rd.decode_symbol_256_icdf(&icdf::GAIN_DELTA_ICDF) as i32;
        } else {
            coded_gains[0] =
                8 * rd.decode_symbol_256_icdf(&icdf::GAIN_HIGH_ICDF[signal_type.index()]) as i32
                    + rd.decode_symbol_256_icdf(&icdf::UNIFORM_8_ICDF) as i32;
        }
        for s in 1..subframes {
            coded_gains[s] = rd.decode_symbol_256_icdf(&icdf::GAIN_DELTA_ICDF) as i32;
        }

        let lsf_index = if wide {
            rd.decode_symbol_256_icdf(&icdf::LSFWIDE_INDEX_ICDF[v]) as usize
        } else {
            rd.decode_symbol_256_icdf(&icdf::LSFNARROW_INDEX_ICDF[v]) as usize
        };
        let mut residuals = [0i32; 16];
        for k in 0..d {
            let residual_select = if wide {
                LSFWIDE_RESIDUAL_SELECT[lsf_index][k]
            } else {
                LSFNARROW_RESIDUAL_SELECT[lsf_index][k]
            };
            let residual_icdf = if wide {
                &icdf::LSFWIDE_RESIDUAL_ICDF[residual_select]
            } else {
                &icdf::LSFNARROW_RESIDUAL_ICDF[residual_select]
            };
            let mut r = rd.decode_symbol_256_icdf(residual_icdf) as i32;
            if r == 0 {
                r -= rd.decode_symbol_256_icdf(&icdf::LSF_EXTENSION_ICDF) as i32;
            } else if r == 8 {
                r += rd.decode_symbol_256_icdf(&icdf::LSF_EXTENSION_ICDF) as i32;
            }
            residuals[k] = r - 4;
        }
        let lsf_interpolation = if subframes == 4 {
            rd.decode_symbol_256_icdf(&icdf::LSF_INTERPOLATION_ICDF) as usize
        } else {
            4
        };

        let mut lag_index = 0i32;
        let mut contour = [0i32; 4];
        let mut ltp_class = 0usize;
        let mut ltp_indices = [0usize; 4];
        let mut ltp_filters = [[0i32; 5]; 4];
        let mut ltp_scale = 0i32;
        if voiced {
            if conditional && channel.last_coded_signal.voiced() {
                let delta = rd.decode_symbol_256_icdf(&icdf::LAG_DELTA_ICDF) as i32;
                if delta != 0 {
                    lag_index = channel
                        .last_coded_lag_index
                        .wrapping_add(delta)
                        .wrapping_sub(9);
                } else {
                    lag_index = read_lag(rd, fs_khz);
                }
            } else {
                lag_index = read_lag(rd, fs_khz);
            }
            let contour_table = read_contour(rd, fs_khz, subframes);
            for s in 0..subframes {
                contour[s] = contour_table[s];
            }
            ltp_class = rd.decode_symbol_256_icdf(&icdf::LTP_CLASS_ICDF) as usize;
            for s in 0..subframes {
                let index = match ltp_class {
                    0 => rd.decode_symbol_256_icdf(&icdf::LTP_INDEX_ICDF_0) as usize,
                    1 => rd.decode_symbol_256_icdf(&icdf::LTP_INDEX_ICDF_1) as usize,
                    _ => rd.decode_symbol_256_icdf(&icdf::LTP_INDEX_ICDF_2) as usize,
                };
                ltp_indices[s] = index;
                let row = match ltp_class {
                    0 => LTP_FILTER_0[index],
                    1 => LTP_FILTER_1[index],
                    _ => LTP_FILTER_2[index],
                };
                for j in 0..5 {
                    ltp_filters[s][j] = row[j] << 7;
                }
            }
            if !conditional && !no_ltp_scale {
                let scale_index = rd.decode_symbol_256_icdf(&icdf::LTP_SCALE_ICDF) as usize;
                ltp_scale = LTP_SCALE[scale_index];
            } else {
                // A zero scale selector is index zero, not numeric zero.
                ltp_scale = LTP_SCALE[0];
            }
        }
        let seed = rd.decode_symbol_256_icdf(&icdf::UNIFORM_4_ICDF) as i32;
        let mut q = [0i32; 320];
        read_excitation(rd, t, n, signal_type, &mut q);

        // "Last coded" includes redundant frames, but all other parameter
        // state changes are restricted to frames which are synthesised.
        channel.last_coded_signal = signal_type;
        if voiced {
            channel.last_coded_lag_index = lag_index;
        }

        let (gain_index, gains) = if synthesize {
            let (g, gains) =
                decode_gains(channel.gain_index, &coded_gains[..subframes], conditional);
            channel.gain_index = g;
            (g, gains)
        } else {
            (channel.gain_index, [65536; 4])
        };
        let lsf = if synthesize {
            lsf_vector(wide, lsf_index, &residuals)
        } else {
            [0; 16]
        };
        let lag = if voiced {
            let mut lag = [0usize; 4];
            for s in 0..subframes {
                let value = (2 * fs_khz as i32)
                    .wrapping_add(lag_index)
                    .wrapping_add(contour[s]);
                lag[s] = (value.clamp(2 * fs_khz as i32, 18 * fs_khz as i32)) as usize;
            }
            lag
        } else {
            [0; 4]
        };

        Self {
            signal_type,
            offset_type,
            active,
            conditional,
            independent: !conditional,
            no_ltp_scale,
            coded_gains,
            gains,
            gain_index,
            lsf_index,
            lsf,
            lsf_interpolation,
            lag_index,
            lag,
            ltp_class,
            ltp_indices,
            ltp_filters,
            ltp_scale,
            seed,
            q,
            n,
            subframes,
            wide,
        }
    }
}

fn read_lag(rd: &mut RangeDecoder, fs_khz: u32) -> i32 {
    let high = rd.decode_symbol_256_icdf(&icdf::LAG_HIGH_ICDF) as i32;
    let low = match fs_khz {
        8 => rd.decode_symbol_256_icdf(&icdf::UNIFORM_4_ICDF),
        12 => rd.decode_symbol_256_icdf(&icdf::UNIFORM_6_ICDF),
        _ => rd.decode_symbol_256_icdf(&icdf::UNIFORM_8_ICDF),
    };
    high * (fs_khz as i32 / 2) + low as i32
}

fn read_contour(rd: &mut RangeDecoder, fs_khz: u32, subframes: usize) -> &'static [i32] {
    match (fs_khz, subframes) {
        (8, 2) => {
            let i = rd.decode_symbol_256_icdf(&icdf::CONTOUR_NB_10_ICDF) as usize;
            &CONTOUR_NB_10[i]
        }
        (8, _) => {
            let i = rd.decode_symbol_256_icdf(&icdf::CONTOUR_NB_20_ICDF) as usize;
            &CONTOUR_NB_20[i]
        }
        (_, 2) => {
            let i = rd.decode_symbol_256_icdf(&icdf::CONTOUR_WIDE_10_ICDF) as usize;
            &CONTOUR_WIDE_10[i]
        }
        _ => {
            let i = rd.decode_symbol_256_icdf(&icdf::CONTOUR_WIDE_20_ICDF) as usize;
            &CONTOUR_WIDE_20[i]
        }
    }
}

fn read_excitation(
    rd: &mut RangeDecoder,
    t: u32,
    n: usize,
    signal_type: SignalType,
    out: &mut [i32; 320],
) {
    read_excitation_indexed(rd, t, n, signal_type, out)
}

/// Read excitation with explicit block indices.  Kept separate to make the
/// order of all three passes clear.
fn read_excitation_indexed(
    rd: &mut RangeDecoder,
    t: u32,
    n: usize,
    signal_type: SignalType,
    out: &mut [i32; 320],
) {
    let blocks = (n + 15) / 16;
    let rate_level = rd
        .decode_symbol_256_icdf(&icdf::RATE_LEVEL_ICDF[if signal_type.voiced() { 1 } else { 0 }])
        as usize;
    let mut counts = [0usize; 20];
    let mut extra = [0u32; 20];
    for b in 0..blocks {
        let mut c = rd.decode_symbol_256_icdf(&icdf::PULSE_COUNT_ICDF[rate_level]) as usize;
        let mut e = 0u32;
        while c == 17 {
            e += 1;
            c = if e >= 10 {
                rd.decode_symbol_256_icdf(&icdf::PULSE_COUNT_ICDF[10]) as usize
            } else {
                rd.decode_symbol_256_icdf(&icdf::PULSE_COUNT_ICDF[9]) as usize
            };
        }
        counts[b] = c;
        extra[b] = e;
    }

    let split_icdf = icdf::split_icdf();
    for b in 0..blocks {
        split_block(
            rd,
            split_icdf,
            counts[b],
            0,
            0,
            16,
            &mut out[b * 16..(b + 1) * 16],
        );
    }
    for b in 0..blocks {
        if extra[b] == 0 {
            continue;
        }
        for j in 0..16 {
            let mut value = out[b * 16 + j];
            for _ in 0..extra[b] {
                value = 2 * value + rd.decode_symbol_256_icdf2(icdf::LSB_ICDF[0]) as i32;
            }
            out[b * 16 + j] = value;
        }
    }
    for b in 0..blocks {
        let c = counts[b].min(6);
        let sign_icdf = icdf::SIGN_ICDF[t as usize][c][0];
        for j in 0..16 {
            let at = b * 16 + j;
            let value = out[at];
            if value > 0 {
                if rd.decode_symbol_256_icdf2(sign_icdf) == 0 {
                    out[at] = -value;
                }
            }
        }
    }
}

fn split_block(
    rd: &mut RangeDecoder,
    icdf: &icdf::SplitIcdf,
    pulses: usize,
    depth: usize,
    offset: usize,
    len: usize,
    out: &mut [i32],
) {
    // Length 16 has depth 4, so at most 5 pending nodes are ever live.
    let mut stack = [std::mem::MaybeUninit::<(usize, usize, usize, usize)>::uninit(); 8];
    stack[0].write((pulses, depth, offset, len));
    let mut sp = 1usize;
    while sp > 0 {
        sp -= 1;
        let (p, dep, off, l) = unsafe { stack[sp].assume_init() };
        if l == 1 {
            out[off] = p as i32;
            continue;
        }
        if p == 0 {
            continue;
        }
        let row = &icdf.rows[dep][p - 1][..icdf.lens[dep][p - 1] as usize];
        let left = rd.decode_symbol_256_icdf(row) as usize;
        let right = p - left;
        let half = l / 2;
        if right != 0 {
            stack[sp].write((right, dep + 1, off + half, half));
            sp += 1;
        }
        if left != 0 {
            stack[sp].write((left, dep + 1, off, half));
            sp += 1;
        }
    }
}
