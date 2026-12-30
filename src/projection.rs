//! Projection decoding for Opus mapping family 3 (RFC 8486).
//!
//! A projection stream carries ambisonic (or arbitrary) channels through a
//! smaller set of Opus streams.  After the streams are decoded, a Q15
//! demixing matrix from the `OpusHead` reconstructs the output channels.
//!
//! Only family 3 has a matrix.  Family 2 is a plain multistream mapping whose
//! outputs are already the ambisonic channels (RFC 8486 section 3.1); do not
//! apply a matrix to it.
//!
//! The multiply matches libopus `mapping_matrix_multiply_channel_out_float()`
//! (float build): one accumulation per input channel, scaled by 1/32768.

use crate::ambisonic_tables::AMBISONIC_MIXING;
use crate::error::{Error, Result};

/// Highest ambisonic order with a built-in matrix in this port.
pub const MAX_AMBISONIC_ORDER: usize = 5;

/// A Q15 demixing matrix, stored column-wise (`data[col * rows + row]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectionMatrix {
    rows: usize,
    cols: usize,
    data: Vec<i16>,
}

impl ProjectionMatrix {
    /// Build a matrix from column-wise Q15 coefficients.
    pub fn from_data(rows: usize, cols: usize, data: &[i16]) -> Result<Self> {
        if rows == 0 || cols == 0 || data.len() != rows * cols {
            return Err(Error::InvalidConfig);
        }
        Ok(ProjectionMatrix {
            rows,
            cols,
            data: data.to_vec(),
        })
    }

    /// The standard ambisonic demixing matrix for `channels` output channels.
    ///
    /// `channels` must be `(order+1)^2` or `(order+1)^2 + 2` (the extra two
    /// are non-diegetic stereo channels) for an order up to
    /// [`MAX_AMBISONIC_ORDER`].  The matrix is the transpose of the built-in
    /// mixing matrix, restricted to the requested channels.
    ///
    /// This is a convenience for callers who need to build a family 3
    /// demixing matrix from a standard ambisonic layout; it is never applied
    /// automatically to family 2 streams.
    pub fn ambisonic(channels: usize) -> Result<Self> {
        let table = AMBISONIC_MIXING
            .iter()
            .find(|t| channels == t.channels || channels + 2 == t.channels)
            .ok_or(Error::Unsupported)?;
        debug_assert_eq!(table.gain, 0, "ambisonic mixing matrices are unscaled");
        let acn = (table.order + 1) * (table.order + 1);
        debug_assert!(channels == acn || channels == acn + 2);
        let full = table.channels;
        let mut data = vec![0i16; channels * channels];
        // T = M^T, both column-wise: T_data[j*channels + i] = M_data[i*full + j].
        for j in 0..channels {
            for i in 0..channels {
                data[j * channels + i] = table.data[i * full + j];
            }
        }
        ProjectionMatrix::from_data(channels, channels, &data)
    }

    /// Number of output rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of input columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The column-wise Q15 coefficients.
    pub fn data(&self) -> &[i16] {
        &self.data
    }

    /// Matrix-multiply planar input channels into interleaved output.
    ///
    /// `input` holds `input_channels * samples` values in channel-major
    /// order, `output` receives `samples * output_channels` interleaved
    /// values (matching libopus's `copy_channel_out` layout).
    pub fn multiply(
        &self,
        input: &[f32],
        input_channels: usize,
        output: &mut [f32],
        output_channels: usize,
        samples: usize,
    ) -> Result<()> {
        if input_channels > self.cols
            || output_channels > self.rows
            || input.len() < input_channels * samples
            || output.len() < output_channels * samples
        {
            return Err(Error::InvalidConfig);
        }
        for v in output[..output_channels * samples].iter_mut() {
            *v = 0.0;
        }
        // Same accumulation order as the reference: per input channel, then
        // per sample, then per output row, with the 1/32768 scale applied to
        // each product.
        for c in 0..input_channels {
            for i in 0..samples {
                let x = input[c * samples + i];
                for r in 0..output_channels {
                    let m = self.data[c * self.rows + r] as f32;
                    output[i * output_channels + r] += (1.0 / 32768.0) * m * x;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ambisonic_matrices_are_orthogonal() {
        for order in 1..=MAX_AMBISONIC_ORDER {
            let acn = (order + 1) * (order + 1);
            for channels in [acn, acn + 2] {
                let matrix = ProjectionMatrix::ambisonic(channels).unwrap();
                assert_eq!(matrix.rows(), channels);
                assert_eq!(matrix.cols(), channels);
                for r in 0..channels {
                    for c in 0..channels {
                        let dot: i64 = (0..channels)
                            .map(|k| {
                                matrix.data[k * channels + r] as i64
                                    * matrix.data[k * channels + c] as i64
                            })
                            .sum();
                        let expected = if r == c { 32768i64 * 32768 } else { 0 };
                        assert!(
                            (dot - expected).abs() < 32768 * 8,
                            "order {order} channels {channels} ({r},{c}): {dot} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn identity_matrix_is_a_passthrough() {
        let identity = ProjectionMatrix::from_data(2, 2, &[32767, 0, 0, 32767]).unwrap();
        // Planar input: channel 0 = [0.5, -0.25], channel 1 = [0.125, 0.75].
        let input = [0.5f32, -0.25, 0.125, 0.75];
        let mut output = [0f32; 4];
        identity.multiply(&input, 2, &mut output, 2, 2).unwrap();
        // Interleaved output.
        let expected = [0.5f32, 0.125, -0.25, 0.75];
        for (a, b) in expected.iter().zip(output.iter()) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn matrix_dimensions_are_validated() {
        assert_eq!(
            ProjectionMatrix::from_data(2, 2, &[1, 2, 3]).unwrap_err(),
            Error::InvalidConfig
        );
        assert_eq!(
            ProjectionMatrix::from_data(0, 2, &[]).unwrap_err(),
            Error::InvalidConfig
        );
        assert_eq!(
            ProjectionMatrix::ambisonic(3).unwrap_err(),
            Error::Unsupported
        );
        assert_eq!(
            ProjectionMatrix::ambisonic(1000).unwrap_err(),
            Error::Unsupported
        );
    }

    fn fnv_i16(mut h: u64, v: i16) -> u64 {
        h ^= v as u16 as u64;
        h.wrapping_mul(0x100000001b3)
    }

    fn xs(state: &mut u32) -> u32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *state = x;
        x
    }

    #[test]
    fn matches_libopus_projection() {
        use crate::ambisonic_tables::AMBISONIC_MIXING;
        let corpus = include_str!("../tests/data/projection_reference.txt");
        for line in corpus.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            let order: usize = f[1].parse().unwrap();
            let channels: usize = f[3].parse().unwrap();
            let matrix_hash = u64::from_str_radix(f[5], 16).unwrap();
            let reference: Vec<f32> = f[7..]
                .iter()
                .map(|v| f32::from_bits(u32::from_str_radix(v, 16).unwrap()))
                .collect();

            // Matrix hash: libopus hashes the first `channels` columns of the
            // full transposed matrix.
            let table = AMBISONIC_MIXING[order - 1];
            let full = table.channels;
            let mut h = 0xcbf29ce484222325u64;
            for j in 0..channels {
                for i in 0..full {
                    h = fnv_i16(h, table.data[i * full + j]);
                }
            }
            assert_eq!(h, matrix_hash, "order {order} channels {channels}: matrix");

            let matrix = ProjectionMatrix::ambisonic(channels).unwrap();
            let mut state = 0x12345678u32;
            let interleaved: Vec<f32> = (0..channels * 16)
                .map(|_| (xs(&mut state) as f32 / 4294967296.0) * 2.0 - 1.0)
                .collect();
            // The reference feeds the matrix an interleaved buffer; our
            // decoded streams are planar, so de-interleave first.
            let src = &interleaved;
            let input: Vec<f32> = (0..channels)
                .flat_map(|c| (0..16).map(move |i| src[c + channels * i]))
                .collect();
            let mut output = vec![0f32; channels * 16];
            matrix
                .multiply(&input, channels, &mut output, channels, 16)
                .unwrap();
            assert_eq!(output.len(), reference.len());
            let mut worst = 0.0f32;
            for (a, b) in output.iter().zip(reference.iter()) {
                worst = worst.max((a - b).abs());
            }
            assert!(
                worst < 1e-6,
                "order {order} channels {channels}: worst output deviation {worst}"
            );
        }
    }

    #[test]
    fn header_matrices_match_projection_reference() {
        // `projection_matrices.txt` holds the family 3 demixing matrices the
        // libopus projection encoder puts in the OpusHead, generated by
        // tools/gen_projection_matrices.c.
        let matrices = include_str!("../tests/data/projection_matrices.txt");
        let reference = include_str!("../tests/data/projection_reference.txt");
        let mut count = 0;
        for (ml, rl) in matrices.lines().zip(reference.lines()) {
            let mf: Vec<&str> = ml.split_whitespace().collect();
            let rf: Vec<&str> = rl.split_whitespace().collect();
            assert_eq!(mf[1], rf[1], "order");
            assert_eq!(mf[3], rf[3], "channels");
            let channels: usize = rf[3].parse().unwrap();
            let matrix_pos = mf.iter().position(|&v| v == "matrix").unwrap();
            let hex = mf[matrix_pos + 1];
            assert_eq!(hex.len(), 2 * 2 * channels * channels);
            let matrix: Vec<i16> = (0..hex.len() / 4)
                .map(|i| {
                    let b0 = u8::from_str_radix(&hex[4 * i..4 * i + 2], 16).unwrap();
                    let b1 = u8::from_str_radix(&hex[4 * i + 2..4 * i + 4], 16).unwrap();
                    i16::from_le_bytes([b0, b1])
                })
                .collect();

            // The C reference hashes the first `channels` columns of the full
            // (table size) transposed matrix.  For the full-size variants the
            // header matrix is the whole matrix; for the smaller ones the
            // remaining rows are not in the header.  Check what is available.
            let reference_out: Vec<f32> = rf[7..]
                .iter()
                .map(|v| f32::from_bits(u32::from_str_radix(v, 16).unwrap()))
                .collect();
            let matrix = ProjectionMatrix::from_data(channels, channels, &matrix).unwrap();
            let mut state = 0x12345678u32;
            let interleaved: Vec<f32> = (0..channels * 16)
                .map(|_| (xs(&mut state) as f32 / 4294967296.0) * 2.0 - 1.0)
                .collect();
            let src = &interleaved;
            let input: Vec<f32> = (0..channels)
                .flat_map(|c| (0..16).map(move |i| src[c + channels * i]))
                .collect();
            let mut output = vec![0f32; channels * 16];
            matrix
                .multiply(&input, channels, &mut output, channels, 16)
                .unwrap();
            let mut worst = 0.0f32;
            for (a, b) in output.iter().zip(reference_out.iter()) {
                worst = worst.max((a - b).abs());
            }
            assert!(
                worst < 1e-6,
                "order {} channels {channels}: worst {worst}",
                mf[1]
            );
            count += 1;
        }
        assert_eq!(count, 10);
    }

    #[test]
    fn multiply_rejects_small_buffers() {
        let m = ProjectionMatrix::from_data(2, 2, &[32767, 0, 0, 32767]).unwrap();
        let input = [0f32; 4];
        let mut output = [0f32; 2];
        assert_eq!(
            m.multiply(&input, 2, &mut output, 2, 2).unwrap_err(),
            Error::InvalidConfig
        );
    }
}
