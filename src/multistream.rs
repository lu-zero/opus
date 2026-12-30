//! Multistream Opus decoding (RFC 7845 channel mappings).
//!
//! A multistream packet contains several independent Opus streams, each with
//! one or two channels.  The mapping table decides how the decoded channels
//! feed the output channels.  This is the decoder counterpart of
//! `opus_multistream_decode`.

use crate::decoder::{OpusDecoder, MAX_FRAME_SAMPLES};
use crate::error::{Error, Result};
use crate::mapping::Mapping;
use crate::opus_head::OpusHead;
use crate::projection::ProjectionMatrix;

/// A decoder for a multistream Opus stream.
pub struct MultistreamDecoder {
    mapping: Mapping,
    decoders: Vec<OpusDecoder>,
    stream_channels: Vec<usize>,
    channels: usize,
    sample_rate: u32,
    /// Decoded PCM per stream, interleaved.
    stream_pcm: Vec<Vec<f32>>,
    /// Flattened decoded channels, planar.
    decoded: Vec<f32>,
    /// Interleaved output staging.
    pcm: Vec<f32>,
    /// Ambisonic/projection demixing matrix, if this is a projection stream.
    projection: Option<ProjectionMatrix>,
    /// Planar channels before the projection matrix.
    projection_buf: Vec<f32>,
}

impl MultistreamDecoder {
    /// Create a decoder from the `OpusHead` information.
    ///
    /// Mapping families 0 and 1 (and 255 for the decoder) are supported;
    /// ambisonic projection families return [`Error::Unsupported`].
    pub fn new(head: &OpusHead, sample_rate: u32) -> Result<Self> {
        Self::new_projection(head, sample_rate, None)
    }

    /// Create a decoder, optionally supplying the demixing matrix for
    /// mapping family 3.
    ///
    /// Family 2 derives its matrix from the built-in ambisonic tables.
    /// Family 3 needs `demixing` (column-wise Q15, `channels * decoded
    /// channels` entries); without it it returns [`Error::Unsupported`].
    pub fn new_projection(
        head: &OpusHead,
        sample_rate: u32,
        demixing: Option<&[i16]>,
    ) -> Result<Self> {
        let mut mapping = Mapping::from_head(head)?;
        let mut decoders = Vec::with_capacity(mapping.streams);
        let mut stream_channels = Vec::with_capacity(mapping.streams);
        let mut stream_pcm = Vec::with_capacity(mapping.streams);
        for stream in 0..mapping.streams {
            let channels = if stream < mapping.coupled { 2 } else { 1 };
            decoders.push(OpusDecoder::new(sample_rate, channels)?);
            stream_channels.push(channels);
            stream_pcm.push(vec![0.0; MAX_FRAME_SAMPLES * channels]);
        }
        let channels = mapping.output_channels();
        let decoded_channels = mapping.decoded_channels();
        let projection = match head.mapping_family {
            2 => Some(ProjectionMatrix::ambisonic(channels)?),
            3 => {
                let matrix = demixing.ok_or(Error::Unsupported)?;
                Some(ProjectionMatrix::from_data(
                    channels,
                    decoded_channels,
                    matrix,
                )?)
            }
            _ => None,
        };
        if projection.is_some() {
            // The reference projection decoder uses a trivial mapping inside
            // the multistream layer; the matrix does the real mapping.
            mapping.mapping = (0..channels as u8).collect();
        }
        Ok(MultistreamDecoder {
            mapping,
            decoders,
            stream_channels,
            channels,
            sample_rate,
            stream_pcm,
            decoded: vec![0.0; MAX_FRAME_SAMPLES * decoded_channels],
            pcm: vec![0.0; MAX_FRAME_SAMPLES * channels],
            projection,
            projection_buf: vec![0.0; MAX_FRAME_SAMPLES * channels],
        })
    }

    /// Whether this stream uses a projection mapping.
    pub fn is_projection(&self) -> bool {
        self.projection.is_some()
    }

    /// Number of output channels.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Output sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The channel mapping in use.
    pub fn mapping(&self) -> &Mapping {
        &self.mapping
    }

    /// Reset all stream decoders.
    pub fn reset(&mut self) {
        for decoder in &mut self.decoders {
            decoder.reset();
        }
    }

    /// Decode one multistream packet into interleaved f32 PCM at 48 kHz.
    ///
    /// Returns the number of samples per channel.
    pub fn decode_float(&mut self, data: &[u8], out: &mut [f32]) -> Result<usize> {
        let split = self.mapping.split(data)?;
        let stream_packets = split.packets();
        let streams = self.decoders.len();
        debug_assert_eq!(stream_packets.len(), streams);

        let mut samples = 0usize;
        for stream in 0..streams {
            let packet = stream_packets[stream];
            let n = if stream + 1 == streams {
                self.decoders[stream].decode_float(packet, &mut self.stream_pcm[stream], false)?
            } else {
                self.decoders[stream]
                    .decode_float_self_delimited(packet, &mut self.stream_pcm[stream], false)?
                    .0
            };
            if stream == 0 {
                samples = n;
            } else if n != samples {
                return Err(Error::InvalidPacket);
            }
        }

        // Flatten the decoded streams into planar channels.
        let mut base = 0;
        for stream in 0..streams {
            let channels = self.stream_channels[stream];
            for i in 0..samples {
                for c in 0..channels {
                    self.decoded[(base + c) * samples + i] =
                        self.stream_pcm[stream][i * channels + c];
                }
            }
            base += channels;
        }

        let needed = samples * self.channels;
        if out.len() < needed {
            return Err(Error::BufferTooSmall);
        }
        if self.projection.is_some() {
            for i in 0..samples {
                for c in 0..self.channels {
                    let mapped = self.mapping.mapping[c];
                    self.projection_buf[i * self.channels + c] = if mapped == 255 {
                        0.0
                    } else {
                        self.decoded[mapped as usize * samples + i]
                    };
                }
            }
            let matrix = self.projection.as_ref().unwrap();
            matrix.multiply(
                &self.projection_buf[..needed],
                self.channels,
                out,
                self.channels,
                samples,
            )?;
        } else {
            for i in 0..samples {
                for c in 0..self.channels {
                    let mapped = self.mapping.mapping[c];
                    out[i * self.channels + c] = if mapped == 255 {
                        0.0
                    } else {
                        self.decoded[mapped as usize * samples + i]
                    };
                }
            }
        }
        Ok(samples)
    }

    /// Decode one multistream packet into interleaved i16 PCM.
    pub fn decode(&mut self, data: &[u8], out: &mut [i16]) -> Result<usize> {
        let mut pcm = core::mem::take(&mut self.pcm);
        let result = self.decode_float(data, &mut pcm);
        if let Ok(samples) = result {
            let n = samples * self.channels;
            for (o, v) in out[..n].iter_mut().zip(pcm[..n].iter()) {
                *o = (v.clamp(-1.0, 1.0) * 32768.0).round() as i16;
            }
        }
        self.pcm = pcm;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(family: u8, channels: u8, streams: u8, coupled: u8, map: &[u8]) -> OpusHead {
        OpusHead {
            version: 1,
            channels,
            pre_skip: 0,
            input_sample_rate: 48000,
            output_gain: 0,
            mapping_family: family,
            stream_count: if family == 0 { 1 } else { streams },
            coupled_count: if family == 0 { channels - 1 } else { coupled },
            channel_mapping: map.to_vec(),
        }
    }

    #[test]
    fn single_stream_matches_plain_decoder() {
        // A real SILK packet from testvector02.
        let data = [
            24u8, 0, 117, 35, 193, 30, 132, 212, 10, 126, 208, 7, 81, 52, 218, 159, 252, 5, 41,
            239, 159, 65, 1, 87, 181, 124, 31, 132, 62, 64,
        ];
        let mut ms = MultistreamDecoder::new(&head(0, 2, 1, 1, &[]), 48000).unwrap();
        let mut plain = OpusDecoder::new(48000, 2).unwrap();
        let mut a = vec![0f32; 5760 * 2];
        let mut b = vec![0f32; 5760 * 2];
        let n = ms.decode_float(&data, &mut a).unwrap();
        let m = plain.decode_float(&data, &mut b, false).unwrap();
        assert_eq!(n, m);
        assert_eq!(a[..n * 2], b[..m * 2]);
    }

    #[test]
    fn two_mono_streams_are_demuxed() {
        let mut ms = MultistreamDecoder::new(&head(1, 2, 2, 0, &[0, 1]), 48000).unwrap();
        assert_eq!(ms.channels(), 2);
        assert_eq!(ms.mapping().decoded_channels(), 2);

        // Stream 0 is self-delimited (TOC + zero length), stream 1 is the
        // remainder (TOC only). Both are empty 20 ms SILK frames.
        let data = [0x08u8, 0x00, 0x08];
        let mut out = vec![0f32; 5760 * 2];
        let n = ms.decode_float(&data, &mut out).unwrap();
        assert_eq!(n, 960);
        // No history yet: concealment yields silence.
        assert!(out[..n * 2].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn silence_mapping_entry() {
        // Family 255: one decoded channel, output channel mapped to silence.
        let mut ms = MultistreamDecoder::new(&head(255, 1, 1, 0, &[255]), 48000).unwrap();
        let data = [0x08u8, 0x00];
        let mut out = vec![0f32; 5760];
        let n = ms.decode_float(&data, &mut out).unwrap();
        assert_eq!(n, 960);
        assert!(out[..n].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn family2_builds_an_ambisonic_matrix() {
        // First order: four ambisonic channels, four mono streams.
        let mut ms = MultistreamDecoder::new(&head(2, 4, 4, 0, &[0, 1, 2, 3]), 48000).unwrap();
        assert!(ms.is_projection());
        assert_eq!(ms.channels(), 4);
        // A 20 ms packet per stream: self-delimited for the first three.
        let data = [0x08u8, 0x00, 0x08, 0x00, 0x08, 0x00, 0x08];
        let mut out = vec![0f32; 5760 * 4];
        assert_eq!(ms.decode_float(&data, &mut out).unwrap(), 960);
        assert!(out[..960 * 4].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn family3_needs_an_external_matrix() {
        let h = head(3, 2, 2, 0, &[0, 1]);
        assert_eq!(
            MultistreamDecoder::new(&h, 48000).err(),
            Some(Error::Unsupported)
        );
        let identity = [32767i16, 0, 0, 32767];
        let ms = MultistreamDecoder::new_projection(&h, 48000, Some(&identity)).unwrap();
        assert!(ms.is_projection());
        assert_eq!(ms.channels(), 2);
    }

    #[test]
    fn self_delimited_packet_is_consumed_exactly() {
        let mut dec = OpusDecoder::new(48000, 2).unwrap();
        let data = [0x08u8, 0x00, 0x08];
        let (n, consumed) = dec
            .decode_float_self_delimited(&data, &mut vec![0f32; 5760 * 2], false)
            .unwrap();
        assert_eq!(n, 960);
        assert_eq!(consumed, 2);
    }
}
