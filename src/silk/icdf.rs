//! Precomputed 8-bit inverse cumulative frequency tables for SILK PDFs.

use std::sync::OnceLock;

use super::split::SPLIT_PDF_FULL;
use super::tables::*;

const fn make_icdf<const N: usize>(pdf: &[u32; N]) -> [u8; N] {
    let mut out = [0u8; N];
    let mut sum = 0u32;
    let mut i = 0usize;
    while i < N {
        sum = sum.wrapping_add(pdf[i]);
        out[i] = 256u32.wrapping_sub(sum) as u8;
        i += 1;
    }
    out
}

const fn make_icdf2<const M: usize, const N: usize>(pdf: &[[u32; N]; M]) -> [[u8; N]; M] {
    let mut out = [[0u8; N]; M];
    let mut i = 0usize;
    while i < M {
        out[i] = make_icdf(&pdf[i]);
        i += 1;
    }
    out
}

const fn make_icdf3<const A: usize, const B: usize, const N: usize>(
    pdf: &[[[u32; N]; B]; A],
) -> [[[u8; N]; B]; A] {
    let mut out = [[[0u8; N]; B]; A];
    let mut i = 0usize;
    while i < A {
        out[i] = make_icdf2(&pdf[i]);
        i += 1;
    }
    out
}

pub(crate) const LBRR_FLAGS_2_ICDF: [u8; 3] = make_icdf(&LBRR_FLAGS_2_PDF);
pub(crate) const LBRR_FLAGS_3_ICDF: [u8; 7] = make_icdf(&LBRR_FLAGS_3_PDF);
pub(crate) const STEREO_JOINT_ICDF: [u8; 25] = make_icdf(&STEREO_JOINT_PDF);
pub(crate) const MID_ONLY_ICDF: [u8; 2] = make_icdf(&MID_ONLY_PDF);
pub(crate) const LSF_EXTENSION_ICDF: [u8; 7] = make_icdf(&LSF_EXTENSION_PDF);
pub(crate) const LSF_INTERPOLATION_ICDF: [u8; 5] = make_icdf(&LSF_INTERPOLATION_PDF);
pub(crate) const LAG_HIGH_ICDF: [u8; 32] = make_icdf(&LAG_HIGH_PDF);
pub(crate) const LAG_DELTA_ICDF: [u8; 21] = make_icdf(&LAG_DELTA_PDF);
pub(crate) const LTP_CLASS_ICDF: [u8; 3] = make_icdf(&LTP_CLASS_PDF);
pub(crate) const LTP_SCALE_ICDF: [u8; 3] = make_icdf(&LTP_SCALE_PDF);
pub(crate) const GAIN_HIGH_ICDF: [[u8; 8]; 3] = make_icdf2(&GAIN_HIGH_PDF);
pub(crate) const GAIN_DELTA_ICDF: [u8; 41] = make_icdf(&GAIN_DELTA_PDF);
pub(crate) const FRAME_TYPE_INACTIVE_ICDF: [u8; 2] = make_icdf(&FRAME_TYPE_INACTIVE_PDF);
pub(crate) const FRAME_TYPE_ACTIVE_ICDF: [u8; 4] = make_icdf(&FRAME_TYPE_ACTIVE_PDF);
pub(crate) const UNIFORM_3_ICDF: [u8; 3] = make_icdf(&UNIFORM_3_PDF);
pub(crate) const UNIFORM_4_ICDF: [u8; 4] = make_icdf(&UNIFORM_4_PDF);
pub(crate) const UNIFORM_5_ICDF: [u8; 5] = make_icdf(&UNIFORM_5_PDF);
pub(crate) const UNIFORM_6_ICDF: [u8; 6] = make_icdf(&UNIFORM_6_PDF);
pub(crate) const UNIFORM_8_ICDF: [u8; 8] = make_icdf(&UNIFORM_8_PDF);
pub(crate) const LSFNARROW_INDEX_ICDF: [[u8; 32]; 2] = make_icdf2(&LSFNARROW_INDEX_PDF);
pub(crate) const LSFNARROW_RESIDUAL_ICDF: [[u8; 9]; 8] = make_icdf2(&LSFNARROW_RESIDUAL_PDF);
pub(crate) const LSFWIDE_INDEX_ICDF: [[u8; 32]; 2] = make_icdf2(&LSFWIDE_INDEX_PDF);
pub(crate) const LSFWIDE_RESIDUAL_ICDF: [[u8; 9]; 8] = make_icdf2(&LSFWIDE_RESIDUAL_PDF);
pub(crate) const CONTOUR_NB_10_ICDF: [u8; 3] = make_icdf(&CONTOUR_NB_10_PDF);
pub(crate) const CONTOUR_NB_20_ICDF: [u8; 11] = make_icdf(&CONTOUR_NB_20_PDF);
pub(crate) const CONTOUR_WIDE_10_ICDF: [u8; 12] = make_icdf(&CONTOUR_WIDE_10_PDF);
pub(crate) const CONTOUR_WIDE_20_ICDF: [u8; 34] = make_icdf(&CONTOUR_WIDE_20_PDF);
pub(crate) const LTP_INDEX_ICDF_0: [u8; 8] = make_icdf(&LTP_INDEX_PDF_0);
pub(crate) const LTP_INDEX_ICDF_1: [u8; 16] = make_icdf(&LTP_INDEX_PDF_1);
pub(crate) const LTP_INDEX_ICDF_2: [u8; 32] = make_icdf(&LTP_INDEX_PDF_2);
pub(crate) const RATE_LEVEL_ICDF: [[u8; 9]; 2] = make_icdf2(&RATE_LEVEL_PDF);
pub(crate) const PULSE_COUNT_ICDF: [[u8; 18]; 11] = make_icdf2(&PULSE_COUNT_PDF);
pub(crate) const LSB_ICDF: [u8; 2] = make_icdf(&LSB_PDF);
pub(crate) const SIGN_ICDF: [[[u8; 2]; 7]; 6] = make_icdf3(&SIGN_PDF);

pub(crate) struct SplitIcdf {
    pub(crate) rows: [[[u8; 17]; 16]; 4],
    pub(crate) lens: [[u8; 16]; 4],
}

pub(crate) fn split_icdf() -> &'static SplitIcdf {
    static TABLE: OnceLock<SplitIcdf> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = SplitIcdf {
            rows: [[[0u8; 17]; 16]; 4],
            lens: [[0u8; 16]; 4],
        };
        for dep in 0..4 {
            for (idx, pdf) in SPLIT_PDF_FULL[dep].iter().enumerate() {
                let mut sum = 0u32;
                for (j, &f) in pdf.iter().enumerate() {
                    sum = sum.wrapping_add(f);
                    table.rows[dep][idx][j] = 256u32.wrapping_sub(sum) as u8;
                }
                table.lens[dep][idx] = pdf.len() as u8;
            }
        }
        table
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range::RangeDecoder;

    fn check(pdf: &[u32], icdf: &[u8], data: &[u8]) {
        let mut a = RangeDecoder::new(data);
        let mut b = RangeDecoder::new(data);
        for _ in 0..64 {
            let want = a.decode_symbol_256(pdf);
            let got = b.decode_symbol_256_icdf(icdf);
            assert_eq!(want, got);
            assert_eq!(a.range(), b.range());
            assert_eq!(a.value(), b.value());
        }
    }

    #[test]
    fn icdf_matches_frequency_walk() {
        let data: Vec<u8> = (0..128).map(|i| (i * 73 + 19) as u8).collect();
        check(&FRAME_TYPE_ACTIVE_PDF, &FRAME_TYPE_ACTIVE_ICDF, &data);
        check(&FRAME_TYPE_INACTIVE_PDF, &FRAME_TYPE_INACTIVE_ICDF, &data);
        check(&GAIN_DELTA_PDF, &GAIN_DELTA_ICDF, &data);
        check(&PULSE_COUNT_PDF[10], &PULSE_COUNT_ICDF[10], &data);
        check(&SIGN_PDF[5][6], &SIGN_ICDF[5][6], &data);
        check(&LSFWIDE_RESIDUAL_PDF[7], &LSFWIDE_RESIDUAL_ICDF[7], &data);
        check(&CONTOUR_WIDE_20_PDF, &CONTOUR_WIDE_20_ICDF, &data);
        for t in 0..6 {
            for c in 0..7 {
                let pdf = &SIGN_PDF[t][c];
                let icdf = &SIGN_ICDF[t][c];
                let mut a = RangeDecoder::new(&data);
                let mut b = RangeDecoder::new(&data);
                for _ in 0..64 {
                    assert_eq!(a.decode_symbol_256(pdf), b.decode_symbol_256_icdf2(icdf[0]));
                    assert_eq!(a.range(), b.range());
                    assert_eq!(a.value(), b.value());
                }
            }
        }
        for dep in 0..4 {
            let table = split_icdf();
            for (idx, pdf) in SPLIT_PDF_FULL[dep].iter().enumerate() {
                let len = table.lens[dep][idx] as usize;
                check(pdf, &table.rows[dep][idx][..len], &data);
            }
        }
    }
}
