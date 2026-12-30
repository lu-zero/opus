//! Multistream channel mapping (RFC 7845 section 5.1.1, RFC 8486).
//!
//! An Opus packet can carry several independent Opus streams, each with one
//! or two channels.  The mapping table decides which decoded channel feeds
//! each output channel.

use crate::error::{Error, Result};
use crate::opus_head::OpusHead;
use crate::packet::Packet;

/// Maximum number of Opus streams in a multistream packet (mapping entries
/// are 8 bit, stream + coupled is at most 255).
pub const MAX_STREAMS: usize = 255;

/// How the decoded streams map onto the output channels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mapping {
    /// Number of Opus streams.
    pub streams: usize,
    /// Number of coupled (stereo) streams.
    pub coupled: usize,
    /// Output channel -> decoded channel index, 255 meaning silence.
    pub mapping: Vec<u8>,
}

impl Mapping {
    /// Build a mapping, validating the table.
    pub fn new(streams: usize, coupled: usize, mapping: Vec<u8>) -> Result<Self> {
        let total = streams + coupled;
        if streams == 0 || coupled > streams || total > MAX_STREAMS {
            return Err(Error::InvalidConfig);
        }
        if mapping.is_empty() {
            return Err(Error::InvalidConfig);
        }
        if mapping.iter().any(|&m| m as usize >= total && m != 255) {
            return Err(Error::InvalidConfig);
        }
        Ok(Mapping {
            streams,
            coupled,
            mapping,
        })
    }

    /// Derive the mapping from an `OpusHead`.
    ///
    /// Families 0, 1, 2 and 255 are plain channel mappings; family 2's
    /// mapping table works exactly like family 1 and produces the ambisonic
    /// channels directly (there is no matrix: RFC 8486 section 3.1).  Family
    /// 3 is the projection family: its table is a demixing matrix, so the
    /// trivial mapping is used here and [`crate::MultistreamDecoder`] applies
    /// the matrix.
    pub fn from_head(head: &OpusHead) -> Result<Self> {
        let channels = head.channels as usize;
        match head.mapping_family {
            0 => Mapping::new(
                1,
                head.channels.saturating_sub(1) as usize,
                (0..head.channels).collect(),
            ),
            1 | 2 | 255 => {
                if head.mapping_family == 2 {
                    // C = (n+1)^2 or (n+1)^2 + 2 for n = 0..14.
                    if !(1..=227).contains(&channels) {
                        return Err(Error::InvalidConfig);
                    }
                    let order_plus_one = (channels as f64).sqrt().floor() as usize;
                    let order_plus_one = if (order_plus_one + 1) * (order_plus_one + 1) <= channels
                    {
                        order_plus_one + 1
                    } else {
                        order_plus_one
                    };
                    let acn = order_plus_one * order_plus_one;
                    let nondiegetic = channels - acn;
                    if nondiegetic != 0 && nondiegetic != 2 {
                        return Err(Error::InvalidConfig);
                    }
                }
                Mapping::new(
                    head.stream_count as usize,
                    head.coupled_count as usize,
                    head.channel_mapping.clone(),
                )
            }
            3 => {
                // Family 3: the header table is the demixing matrix.  The
                // reference projection decoder uses a trivial mapping and the
                // matrix maps all K decoded channels to the C outputs.  C and
                // K need not be equal.
                let streams = head.stream_count as usize;
                let coupled = head.coupled_count as usize;
                let decoded = streams + coupled;
                let mapping: Vec<u8> = (0..channels)
                    .map(|i| if i < decoded { i as u8 } else { 255 })
                    .collect();
                Mapping::new(streams, coupled, mapping)
            }
            _ => Err(Error::Unsupported),
        }
    }

    /// Number of channels produced by the streams.
    pub fn decoded_channels(&self) -> usize {
        self.streams + self.coupled
    }

    /// Number of output channels.
    pub fn output_channels(&self) -> usize {
        self.mapping.len()
    }

    /// Split a multistream packet into one Opus packet per stream.
    ///
    /// All streams but the last use the self-delimiting framing; the last
    /// stream consumes the rest of the input.
    pub fn split<'a>(&self, data: &'a [u8]) -> Result<StreamPackets<'a>> {
        let mut packets: [&'a [u8]; MAX_STREAMS] = [&[]; MAX_STREAMS];
        let mut pos = 0;
        for stream in 0..self.streams {
            if stream + 1 == self.streams {
                packets[stream] = &data[pos..];
                pos = data.len();
            } else {
                let (packet, consumed) = Packet::parse_self_delimited(&data[pos..])?;
                packets[stream] = &data[pos..pos + consumed];
                let _ = packet;
                pos += consumed;
            }
        }
        Ok(StreamPackets {
            packets,
            streams: self.streams,
            consumed: pos,
        })
    }
}

/// The per-stream packets extracted from a multistream packet.
#[derive(Debug)]
pub struct StreamPackets<'a> {
    packets: [&'a [u8]; MAX_STREAMS],
    streams: usize,
    consumed: usize,
}

impl<'a> StreamPackets<'a> {
    /// The packet of each stream.
    pub fn packets(&self) -> &[&'a [u8]] {
        &self.packets[..self.streams]
    }

    /// Bytes consumed from the multistream packet.
    pub fn consumed(&self) -> usize {
        self.consumed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(family: u8, channels: u8, streams: u8, coupled: u8, map: &[u8]) -> OpusHead {
        let mut v = Vec::new();
        v.extend_from_slice(b"OpusHead");
        v.push(1);
        v.push(channels);
        v.extend_from_slice(&0u16.to_le_bytes());
        v.extend_from_slice(&48000u32.to_le_bytes());
        v.extend_from_slice(&0i16.to_le_bytes());
        v.push(family);
        if family != 0 {
            v.push(streams);
            v.push(coupled);
            v.extend_from_slice(map);
        }
        OpusHead::parse(&v).unwrap()
    }

    #[test]
    fn family0() {
        let m = Mapping::from_head(&head(0, 2, 1, 1, &[])).unwrap();
        assert_eq!(m.streams, 1);
        assert_eq!(m.coupled, 1);
        assert_eq!(m.decoded_channels(), 2);
        assert_eq!(m.output_channels(), 2);
        assert_eq!(m.mapping, [0, 1]);

        let m = Mapping::from_head(&head(0, 1, 1, 0, &[])).unwrap();
        assert_eq!(m.decoded_channels(), 1);
        assert_eq!(m.output_channels(), 1);
    }

    #[test]
    fn family1() {
        let m = Mapping::from_head(&head(1, 4, 2, 2, &[0, 1, 2, 3])).unwrap();
        assert_eq!(m.streams, 2);
        assert_eq!(m.coupled, 2);
        assert_eq!(m.decoded_channels(), 4);
        assert_eq!(m.output_channels(), 4);
    }

    #[test]
    fn family2_is_plain_mapping() {
        // Order 1 is 4 ambisonic channels, coded as 4 mono streams.
        let h = head(2, 4, 4, 0, &[0, 1, 2, 3]);
        let m = Mapping::from_head(&h).unwrap();
        assert_eq!(m.streams, 4);
        assert_eq!(m.coupled, 0);
        assert_eq!(m.output_channels(), 4);

        // With the two non-diegetic channels: 5 streams, one coupled.
        let h = head(2, 6, 5, 1, &[2, 3, 4, 5, 0, 1]);
        assert!(Mapping::from_head(&h).is_ok());

        // A skipped channel uses mapping byte 255; K need not equal C.
        let h = head(2, 4, 3, 0, &[0, 1, 2, 255]);
        let m = Mapping::from_head(&h).unwrap();
        assert_eq!(m.decoded_channels(), 3);
        assert_eq!(m.output_channels(), 4);

        // Order 0 (1 or 3 channels) and orders above 5 are valid: family 2
        // has no matrix.
        assert!(Mapping::from_head(&head(2, 1, 1, 0, &[0])).is_ok());
        assert!(Mapping::from_head(&head(2, 3, 3, 0, &[0, 1, 2])).is_ok());
        let map64: Vec<u8> = (0..64).collect();
        assert!(Mapping::from_head(&head(2, 64, 64, 0, &map64)).is_ok());

        // A channel count that is not an ambisonic layout is rejected.
        let h = head(2, 5, 5, 0, &[0, 1, 2, 3, 4]);
        assert_eq!(Mapping::from_head(&h).unwrap_err(), Error::InvalidConfig);
    }

    #[test]
    fn family3_uses_trivial_mapping_and_allows_c_different_from_k() {
        // C = 2, K = 2; the 8 bytes after streams/coupled are matrix bytes,
        // not mapping bytes.
        let matrix = [0x34u8, 0x12, 0x78, 0x56, 0xbc, 0x9a, 0xde, 0xf0];
        let h = head(3, 2, 1, 1, &matrix);
        let m = Mapping::from_head(&h).unwrap();
        assert_eq!(m.streams, 1);
        assert_eq!(m.coupled, 1);
        assert_eq!(m.decoded_channels(), 2);
        assert_eq!(m.mapping, [0, 1]);

        // C = 4 > K = 2: mapping entries above K are unused placeholders.
        let matrix16 = [0x11u8; 16];
        let h = head(3, 4, 1, 1, &matrix16);
        let m = Mapping::from_head(&h).unwrap();
        assert_eq!(m.decoded_channels(), 2);
        assert_eq!(m.output_channels(), 4);
        assert_eq!(m.mapping, [0, 1, 255, 255]);
    }

    #[test]
    fn split_multistream_packet() {
        // Family 1, 2 streams, both mono: mapping [0, 1].
        let m = Mapping::from_head(&head(1, 2, 2, 0, &[0, 1])).unwrap();
        // Stream 0 is self-delimited: TOC, size, payload. Stream 1 is the
        // remainder: TOC, payload, trailing bytes.
        let data = [0x00, 2, 0xaa, 0xbb, 0x00, 0xcc, 0xdd];
        let split = m.split(&data).unwrap();
        assert_eq!(split.consumed(), data.len());
        assert_eq!(split.packets()[0], &data[..4]);
        assert_eq!(split.packets()[1], &data[4..]);
    }

    #[test]
    fn split_rejects_truncated_stream() {
        let m = Mapping::from_head(&head(1, 2, 2, 0, &[0, 1])).unwrap();
        // Self-delimited length says 4 bytes but only two follow.
        assert_eq!(m.split(&[0x00, 4, 0xaa]).unwrap_err(), Error::InvalidPacket);
    }

    #[test]
    fn mapping_validation() {
        assert_eq!(
            Mapping::new(0, 0, vec![0]).unwrap_err(),
            Error::InvalidConfig
        );
        assert_eq!(
            Mapping::new(1, 2, vec![0]).unwrap_err(),
            Error::InvalidConfig
        );
        assert_eq!(
            Mapping::new(1, 0, vec![]).unwrap_err(),
            Error::InvalidConfig
        );
        assert_eq!(
            Mapping::new(1, 0, vec![1]).unwrap_err(),
            Error::InvalidConfig
        );
        assert!(Mapping::new(1, 0, vec![255]).is_ok());
    }
}
