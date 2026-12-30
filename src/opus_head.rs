//! The `OpusHead` identification header (RFC 7845 section 5.1).
//!
//! This is the metadata an Opus stream carries in Ogg (and, in a slightly
//! different form, in Matroska).  Parsing it here keeps the codec crate
//! independent of any container while still owning the Opus-specific parts.

use crate::error::{Error, Result};

/// Magic signature of an `OpusHead` packet.
pub const OPUS_HEAD_MAGIC: &[u8; 8] = b"OpusHead";

/// Minimum size of an `OpusHead` packet (mapping family 0).
pub const OPUS_HEAD_MIN_SIZE: usize = 19;

/// The `OpusHead` identification header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpusHead {
    /// Version number: major in the high 4 bits, minor in the low 4 bits.
    pub version: u8,
    /// Number of output channels.
    pub channels: u8,
    /// Number of samples to discard at the start of the stream, at 48 kHz.
    pub pre_skip: u16,
    /// Original sample rate of the input, in Hz (informational).
    pub input_sample_rate: u32,
    /// Output gain in Q7.8 dB.
    pub output_gain: i16,
    /// Channel mapping family.
    pub mapping_family: u8,
    /// Number of Opus streams in the packet.
    pub stream_count: u8,
    /// Number of coupled (stereo) Opus streams.
    pub coupled_count: u8,
    /// Channel mapping table (`channels` entries, empty for family 0 and
    /// family 3).
    pub channel_mapping: Vec<u8>,
    /// Demixing matrix for mapping family 3, column-wise Q15
    /// (`channels * (stream_count + coupled_count)` entries).  Empty for
    /// other families.
    pub demixing_matrix: Vec<i16>,
}

impl OpusHead {
    /// Parse an `OpusHead` packet.
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < OPUS_HEAD_MIN_SIZE || &data[..8] != OPUS_HEAD_MAGIC {
            return Err(Error::InvalidConfig);
        }
        Self::from_fields(
            data[8],
            data[9],
            u16::from_le_bytes([data[10], data[11]]),
            u32::from_le_bytes([data[12], data[13], data[14], data[15]]),
            i16::from_le_bytes([data[16], data[17]]),
            data[18],
            &data[OPUS_HEAD_MIN_SIZE..],
        )
    }

    /// Parse a `dOps` box payload (the ISO-BMFF / Matroska form).
    ///
    /// Unlike `OpusHead`, `dOps` has no magic, its version field is 0 and its
    /// integer fields are big-endian (Opus in ISOBMFF).
    pub fn parse_dops(data: &[u8]) -> Result<Self> {
        // version(1) channels(1) pre_skip(2) rate(4) gain(2) family(1)
        const DOPS_MIN_SIZE: usize = 11;
        if data.len() < DOPS_MIN_SIZE {
            return Err(Error::InvalidConfig);
        }
        if data[0] != 0 {
            return Err(Error::InvalidConfig);
        }
        // Family 3 is not defined for dOps: the box only has room for a
        // channel mapping table, not a demixing matrix.
        if data[10] == 3 {
            return Err(Error::InvalidConfig);
        }
        Self::from_fields(
            1, // dOps version 0 is the same header format as OpusHead 1
            data[1],
            u16::from_be_bytes([data[2], data[3]]),
            u32::from_be_bytes([data[4], data[5], data[6], data[7]]),
            i16::from_be_bytes([data[8], data[9]]),
            data[10],
            &data[DOPS_MIN_SIZE..],
        )
    }

    fn from_fields(
        version: u8,
        channels: u8,
        pre_skip: u16,
        input_sample_rate: u32,
        output_gain: i16,
        mapping_family: u8,
        rest: &[u8],
    ) -> Result<Self> {
        // The upper four bits are the major version.  Only major 0 exists.
        if version >> 4 != 0 || channels == 0 {
            return Err(Error::InvalidConfig);
        }

        let (stream_count, coupled_count, channel_mapping, demixing_matrix) = if mapping_family == 0
        {
            if channels > 2 {
                return Err(Error::InvalidConfig);
            }
            (1, channels - 1, Vec::new(), Vec::new())
        } else {
            if rest.len() < 2 + channels as usize {
                return Err(Error::InvalidConfig);
            }
            let stream_count = rest[0];
            let coupled_count = rest[1];
            if stream_count == 0 || coupled_count > stream_count {
                return Err(Error::InvalidConfig);
            }
            if stream_count as u16 + coupled_count as u16 > 255 {
                return Err(Error::InvalidConfig);
            }
            let streams = stream_count as usize + coupled_count as usize;
            if mapping_family == 3 {
                // Family 3's table is the demixing matrix, not a channel
                // mapping.
                let needed = 2 + 2 * streams * channels as usize;
                if rest.len() < needed {
                    return Err(Error::InvalidConfig);
                }
                let matrix = (0..streams * channels as usize)
                    .map(|i| i16::from_le_bytes([rest[2 + 2 * i], rest[3 + 2 * i]]))
                    .collect();
                (stream_count, coupled_count, Vec::new(), matrix)
            } else {
                let channel_mapping = rest[2..2 + channels as usize].to_vec();
                // Families 1, 2 and 255 index the mapping table directly.
                if mapping_family == 1 || mapping_family == 2 || mapping_family == 255 {
                    if channel_mapping
                        .iter()
                        .any(|&m| m != 255 && m as usize >= streams)
                    {
                        return Err(Error::InvalidConfig);
                    }
                }
                (stream_count, coupled_count, channel_mapping, Vec::new())
            }
        };

        Ok(OpusHead {
            version,
            channels,
            pre_skip,
            input_sample_rate,
            output_gain,
            mapping_family,
            stream_count,
            coupled_count,
            channel_mapping,
            demixing_matrix,
        })
    }

    fn write_table(&self, out: &mut Vec<u8>) {
        if self.mapping_family != 0 {
            out.push(self.stream_count);
            out.push(self.coupled_count);
            if self.mapping_family == 3 {
                for v in &self.demixing_matrix {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            } else {
                out.extend_from_slice(&self.channel_mapping);
            }
        }
    }

    /// Serialize the header.
    pub fn write(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(OPUS_HEAD_MIN_SIZE + 2 + self.channels as usize);
        out.extend_from_slice(OPUS_HEAD_MAGIC);
        out.push(self.version);
        out.push(self.channels);
        out.extend_from_slice(&self.pre_skip.to_le_bytes());
        out.extend_from_slice(&self.input_sample_rate.to_le_bytes());
        out.extend_from_slice(&self.output_gain.to_le_bytes());
        out.push(self.mapping_family);
        self.write_table(&mut out);
        out
    }

    /// Serialize as a `dOps` box payload (big-endian, like the box).
    ///
    /// Family 3 is not defined for `dOps`: the box has no room for a demixing
    /// matrix, and [`parse_dops`](Self::parse_dops) refuses it.
    pub fn write_dops(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(11 + 2 + self.channels as usize);
        out.push(0); // dOps version
        out.push(self.channels);
        out.extend_from_slice(&self.pre_skip.to_be_bytes());
        out.extend_from_slice(&self.input_sample_rate.to_be_bytes());
        out.extend_from_slice(&self.output_gain.to_be_bytes());
        out.push(self.mapping_family);
        self.write_table(&mut out);
        out
    }

    /// Total number of decoded channels (streams plus coupled streams).
    pub fn total_streams(&self) -> u16 {
        self.stream_count as u16 + self.coupled_count as u16
    }

    /// Output gain in linear amplitude (a Q7.8 dB value).
    pub fn output_gain_linear(&self) -> f32 {
        10f32.powf(self.output_gain as f32 / (20.0 * 256.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(family: u8, channels: u8, streams: u8, coupled: u8, map: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"OpusHead");
        v.push(1);
        v.push(channels);
        v.extend_from_slice(&312u16.to_le_bytes());
        v.extend_from_slice(&44100u32.to_le_bytes());
        v.extend_from_slice(&0i16.to_le_bytes());
        v.push(family);
        if family != 0 {
            v.push(streams);
            v.push(coupled);
            v.extend_from_slice(map);
        }
        v
    }

    #[test]
    fn family0_stereo() {
        let data = head(0, 2, 1, 1, &[]);
        let h = OpusHead::parse(&data).unwrap();
        assert_eq!(h.version, 1);
        assert_eq!(h.channels, 2);
        assert_eq!(h.pre_skip, 312);
        assert_eq!(h.input_sample_rate, 44100);
        assert_eq!(h.stream_count, 1);
        assert_eq!(h.coupled_count, 1);
        assert!(h.channel_mapping.is_empty());
        assert_eq!(h.write(), data);
    }

    #[test]
    fn family0_mono() {
        let h = OpusHead::parse(&head(0, 1, 1, 0, &[])).unwrap();
        assert_eq!(h.stream_count, 1);
        assert_eq!(h.coupled_count, 0);
    }

    #[test]
    fn family1_mapping() {
        let data = head(1, 4, 2, 2, &[0, 1, 2, 3]);
        let h = OpusHead::parse(&data).unwrap();
        assert_eq!(h.total_streams(), 4);
        assert_eq!(h.channel_mapping, [0, 1, 2, 3]);
        assert_eq!(h.write(), data);
    }

    #[test]
    fn dops_is_big_endian() {
        // dOps: version 0, 2 channels, pre-skip 312, rate 48000, gain -256,
        // family 0.
        let dops = [
            0u8, 2, 0x01, 0x38, 0x00, 0x00, 0xbb, 0x80, 0xff, 0x00, 0,
        ];
        let h = OpusHead::parse_dops(&dops).unwrap();
        assert_eq!(h.channels, 2);
        assert_eq!(h.pre_skip, 312);
        assert_eq!(h.input_sample_rate, 48000);
        assert_eq!(h.output_gain, -256);
        assert_eq!(h.mapping_family, 0);
        assert_eq!(h.write_dops(), dops);

        // Family 3 is not defined for dOps.
        let mut family3 = vec![0u8, 2, 0, 0, 0, 0, 0xbb, 0x80, 0, 0, 3];
        family3.extend_from_slice(&[0u8; 32]);
        assert_eq!(
            OpusHead::parse_dops(&family3).unwrap_err(),
            Error::InvalidConfig
        );
    }

    #[test]
    fn family3_matrix_roundtrip() {
        // C = 4, K = 2 (one stereo stream): 8 matrix entries.
        let matrix: Vec<i16> = vec![16384, -16384, 8192, -8192, 1, 2, 3, 4];
        let mut data = Vec::new();
        data.extend_from_slice(b"OpusHead");
        data.push(1);
        data.push(4);
        data.extend_from_slice(&312u16.to_le_bytes());
        data.extend_from_slice(&48000u32.to_le_bytes());
        data.extend_from_slice(&0i16.to_le_bytes());
        data.push(3);
        data.push(1);
        data.push(1);
        for v in &matrix {
            data.extend_from_slice(&v.to_le_bytes());
        }

        let h = OpusHead::parse(&data).unwrap();
        assert_eq!(h.channels, 4);
        assert_eq!(h.stream_count, 1);
        assert_eq!(h.coupled_count, 1);
        assert!(h.channel_mapping.is_empty());
        assert_eq!(h.demixing_matrix, matrix);
        assert_eq!(h.write(), data);

        // Family 3 is not defined for dOps, so a family 3 dOps can never be
        // parsed back.
        let dops = h.write_dops();
        assert_eq!(
            OpusHead::parse_dops(&dops).unwrap_err(),
            Error::InvalidConfig
        );

        // A truncated matrix is rejected.
        assert_eq!(
            OpusHead::parse(&data[..data.len() - 1]).unwrap_err(),
            Error::InvalidConfig
        );
    }

    #[test]
    fn rejects_bad_headers() {
        assert_eq!(OpusHead::parse(&[]).unwrap_err(), Error::InvalidConfig);
        assert_eq!(
            OpusHead::parse(b"OpusTag\x01\x02").unwrap_err(),
            Error::InvalidConfig
        );
        // Major version 1 is not defined.
        let mut data = head(0, 2, 1, 1, &[]);
        data[8] = 0x10;
        assert_eq!(OpusHead::parse(&data).unwrap_err(), Error::InvalidConfig);
        // Zero channels.
        let mut data = head(0, 2, 1, 1, &[]);
        data[9] = 0;
        assert_eq!(OpusHead::parse(&data).unwrap_err(), Error::InvalidConfig);
        // Family 0 supports at most two channels.
        assert_eq!(
            OpusHead::parse(&head(0, 3, 1, 2, &[])).unwrap_err(),
            Error::InvalidConfig
        );
        // Truncated mapping table.
        assert_eq!(
            OpusHead::parse(&head(1, 4, 2, 2, &[0, 1])).unwrap_err(),
            Error::InvalidConfig
        );
        // Mapping entry out of range.
        assert_eq!(
            OpusHead::parse(&head(1, 4, 2, 1, &[0, 1, 2, 3])).unwrap_err(),
            Error::InvalidConfig
        );
    }

    #[test]
    fn gain() {
        let mut data = head(0, 1, 1, 0, &[]);
        data[16..18].copy_from_slice(&(-256i16).to_le_bytes());
        let h = OpusHead::parse(&data).unwrap();
        // Q7.8 dB: -256 is -1 dB.
        let db = 20.0 * h.output_gain_linear().log10();
        assert!((db + 1.0).abs() < 1e-6);
    }

    #[test]
    fn dops_roundtrip() {
        for data in [
            head(0, 2, 1, 1, &[]),
            head(0, 1, 1, 0, &[]),
            head(1, 4, 2, 2, &[0, 1, 2, 3]),
        ] {
            let h = OpusHead::parse(&data).unwrap();
            let dops = h.write_dops();
            assert_eq!(dops[0], 0, "dOps version");
            let h2 = OpusHead::parse_dops(&dops).unwrap();
            assert_eq!(h2.channels, h.channels);
            assert_eq!(h2.pre_skip, h.pre_skip);
            assert_eq!(h2.input_sample_rate, h.input_sample_rate);
            assert_eq!(h2.mapping_family, h.mapping_family);
            assert_eq!(h2.stream_count, h.stream_count);
            assert_eq!(h2.coupled_count, h.coupled_count);
            assert_eq!(h2.channel_mapping, h.channel_mapping);
            assert_eq!(h2.write_dops(), dops);
        }
    }

    #[test]
    fn dops_rejects_bad_headers() {
        assert_eq!(OpusHead::parse_dops(&[]).unwrap_err(), Error::InvalidConfig);
        // Non-zero dOps version.
        let h = OpusHead::parse(&head(0, 2, 1, 1, &[])).unwrap();
        let mut dops = h.write_dops();
        dops[0] = 1;
        assert_eq!(
            OpusHead::parse_dops(&dops).unwrap_err(),
            Error::InvalidConfig
        );
        // OpusHead magic is not valid dOps.
        assert_eq!(
            OpusHead::parse_dops(&head(0, 2, 1, 1, &[])).unwrap_err(),
            Error::InvalidConfig
        );
        // And dOps is not valid OpusHead.
        assert_eq!(
            OpusHead::parse(&h.write_dops()).unwrap_err(),
            Error::InvalidConfig
        );
    }
}
