//! Multistream packets, channel mapping and projection
//! (`docs/spec/multistream.md`).

use crate::error::Error;
use crate::opus_layer::OpusDecoder;
use crate::packet::{parse_packet, PacketInfo};

/// OpusHead / dOps header describing an Opus stream's channel layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpusHead {
    /// Version (0..15 accepted).
    pub version: u8,
    /// Output channel count C.
    pub channels: usize,
    /// Pre-skip in samples at 48 kHz.
    pub pre_skip: u16,
    /// Informational input sample rate.
    pub input_sample_rate: u32,
    /// Output gain in Q7.8 dB.
    pub output_gain: i16,
    /// Mapping family.
    pub mapping_family: u8,
    /// Number of Opus streams N.
    pub streams: usize,
    /// Number of coupled (stereo) streams M.
    pub coupled_streams: usize,
    /// Channel mapping table (C bytes; empty for family 0 and family 3).
    pub mapping: Vec<u8>,
    /// Demixing matrix for family 3, stored column-major as in the header:
    /// entry for output r and decoded channel k is at index k * C + r.
    pub demixing_matrix: Vec<i16>,
    /// True for a mapping family this implementation does not know.
    pub unknown_family: bool,
}

fn is_ambisonic_channels(c: usize) -> bool {
    for n in 0..=14usize {
        let base = (n + 1) * (n + 1);
        if c == base || c == base + 2 {
            return true;
        }
    }
    false
}

fn read_u16(data: &[u8], off: usize, big_endian: bool) -> Result<u16, Error> {
    if off + 2 > data.len() {
        return Err(Error::InvalidPacket);
    }
    let b = [data[off], data[off + 1]];
    Ok(if big_endian {
        u16::from_be_bytes(b)
    } else {
        u16::from_le_bytes(b)
    })
}

fn read_u32(data: &[u8], off: usize, big_endian: bool) -> Result<u32, Error> {
    if off + 4 > data.len() {
        return Err(Error::InvalidPacket);
    }
    let b = [data[off], data[off + 1], data[off + 2], data[off + 3]];
    Ok(if big_endian {
        u32::from_be_bytes(b)
    } else {
        u32::from_le_bytes(b)
    })
}

fn parse_header_fields(
    version: u8,
    channels: usize,
    pre_skip: u16,
    input_sample_rate: u32,
    output_gain: i16,
    mapping_family: u8,
    rest: &[u8],
) -> Result<OpusHead, Error> {
    if version >= 16 {
        return Err(Error::InvalidPacket);
    }
    if channels == 0 {
        return Err(Error::InvalidPacket);
    }
    let mut head = OpusHead {
        version,
        channels,
        pre_skip,
        input_sample_rate,
        output_gain,
        mapping_family,
        streams: 0,
        coupled_streams: 0,
        mapping: Vec::new(),
        demixing_matrix: Vec::new(),
        unknown_family: false,
    };
    match mapping_family {
        0 => {
            if channels != 1 && channels != 2 {
                return Err(Error::InvalidPacket);
            }
            head.streams = 1;
            head.coupled_streams = channels - 1;
            head.mapping = (0..channels as u8).collect();
        }
        1 | 2 | 255 => {
            if mapping_family == 1 && !(1..=8).contains(&channels) {
                return Err(Error::InvalidPacket);
            }
            if mapping_family == 2 && !is_ambisonic_channels(channels) {
                return Err(Error::InvalidPacket);
            }
            if rest.len() < 2 + channels {
                return Err(Error::InvalidPacket);
            }
            let streams = rest[0] as usize;
            let coupled = rest[1] as usize;
            if streams == 0 || coupled > streams || streams + coupled > 255 {
                return Err(Error::InvalidPacket);
            }
            let k = streams + coupled;
            let mapping = rest[2..2 + channels].to_vec();
            for &v in &mapping {
                if v != 255 && (v as usize) >= k {
                    return Err(Error::InvalidPacket);
                }
            }
            head.streams = streams;
            head.coupled_streams = coupled;
            head.mapping = mapping;
        }
        3 => {
            if !is_ambisonic_channels(channels) {
                return Err(Error::InvalidPacket);
            }
            if rest.len() < 2 {
                return Err(Error::InvalidPacket);
            }
            let streams = rest[0] as usize;
            let coupled = rest[1] as usize;
            if streams == 0 || coupled > streams || streams + coupled > 255 {
                return Err(Error::InvalidPacket);
            }
            let k = streams + coupled;
            let need = 2 * k * channels;
            if rest.len() < 2 + need {
                return Err(Error::InvalidPacket);
            }
            let mut matrix = Vec::with_capacity(k * channels);
            for i in 0..k * channels {
                let off = 2 + 2 * i;
                matrix.push(i16::from_le_bytes([rest[off], rest[off + 1]]));
            }
            head.streams = streams;
            head.coupled_streams = coupled;
            head.demixing_matrix = matrix;
        }
        240..=254 => {
            // Experimental / unknown: use only the first 19 bytes.
            head.unknown_family = true;
        }
        _ => {
            // Other unknown mapping families are not decoded either.
            head.unknown_family = true;
        }
    }
    Ok(head)
}

impl OpusHead {
    /// Parse a little-endian `OpusHead` header.
    pub fn parse(data: &[u8]) -> Result<Self, Error> {
        if data.len() < 19 || &data[0..8] != b"OpusHead" {
            return Err(Error::InvalidPacket);
        }
        let version = data[8];
        let channels = data[9] as usize;
        let pre_skip = read_u16(data, 10, false)?;
        let input_sample_rate = read_u32(data, 12, false)?;
        let output_gain = i16::from_le_bytes([data[16], data[17]]);
        let mapping_family = data[18];
        parse_header_fields(
            version,
            channels,
            pre_skip,
            input_sample_rate,
            output_gain,
            mapping_family,
            &data[19..],
        )
    }

    /// Parse a big-endian Ogg `dOps` header (without the `OpusHead` magic and
    /// comment fields).
    ///
    /// `dOps` requires version 0 and does not define mapping family 3
    /// (ambisonics with a matrix).
    pub fn parse_dops(data: &[u8]) -> Result<Self, Error> {
        if data.is_empty() || data[0] != 0 {
            return Err(Error::InvalidPacket);
        }
        if data.len() < 11 {
            return Err(Error::InvalidPacket);
        }
        let version = data[0];
        let channels = data[1] as usize;
        let pre_skip = read_u16(data, 2, true)?;
        let input_sample_rate = read_u32(data, 4, true)?;
        let output_gain = i16::from_be_bytes([data[8], data[9]]);
        let mapping_family = data[10];
        if mapping_family == 3 {
            return Err(Error::InvalidPacket);
        }
        parse_header_fields(
            version,
            channels,
            pre_skip,
            input_sample_rate,
            output_gain,
            mapping_family,
            &data[11..],
        )
    }

    /// Number of decoded channels K = N + M.
    pub fn decoded_channels(&self) -> usize {
        self.streams + self.coupled_streams
    }

    /// Output gain as a linear factor.
    pub fn gain_factor(&self) -> f32 {
        crate::opus_layer::gain_factor(self.output_gain as i32)
    }
}

/// Decoder for multistream / ambisonic packets.
pub struct MultistreamDecoder {
    sample_rate: u32,
    channels: usize,
    streams: usize,
    coupled: usize,
    decoded_channels: usize,
    mapping: Vec<u8>,
    family: u8,
    matrix: Vec<i16>,
    decoders: Vec<OpusDecoder>,
    last_range: u32,
    last_duration: usize,
}

#[inline]
fn project_frame_float(matrix: &[i16], channels: usize, decoded: &[f32], out: &mut [f32]) {
    let k_total = decoded.len();
    for r in 0..channels {
        let mut acc = 0f32;
        for k in 0..k_total {
            let d = matrix[k * channels + r] as f32 / 32768.0;
            acc += d * decoded[k];
        }
        out[r] = acc;
    }
}

#[inline]
fn project_frame_i16(matrix: &[i16], channels: usize, decoded: &[i16], out: &mut [i16]) {
    let k_total = decoded.len();
    for r in 0..channels {
        let mut sum: i32 = 0;
        for k in 0..k_total {
            let d = matrix[k * channels + r] as i32;
            let s = decoded[k] as i32;
            let term = (d * s + 16384) >> 15;
            sum = sum.wrapping_add(term);
        }
        out[r] = sum as i16;
    }
}

impl MultistreamDecoder {
    /// Build a decoder from a parsed `OpusHead`.
    ///
    /// The header's output gain is applied to every stream decoder.
    pub fn from_head(head: &OpusHead, sample_rate: u32) -> Result<Self, Error> {
        if head.unknown_family {
            return Err(Error::Unimplemented);
        }
        if head.version >= 16 || head.channels == 0 {
            return Err(Error::InvalidPacket);
        }
        match head.mapping_family {
            0 => {
                if !(1..=2).contains(&head.channels) {
                    return Err(Error::InvalidPacket);
                }
            }
            1 => {
                if !(1..=8).contains(&head.channels) {
                    return Err(Error::InvalidPacket);
                }
            }
            2 | 3 => {
                if !is_ambisonic_channels(head.channels) {
                    return Err(Error::InvalidPacket);
                }
            }
            255 => {}
            _ => return Err(Error::InvalidPacket),
        }
        let matrix = if head.mapping_family == 3 {
            Some(head.demixing_matrix.as_slice())
        } else {
            None
        };
        let mut dec = Self::new_with_family(
            sample_rate,
            head.channels,
            head.streams,
            head.coupled_streams,
            &head.mapping,
            head.mapping_family,
            matrix,
        )?;
        if head.output_gain != 0 {
            dec.set_gain(head.output_gain as i32)?;
        }
        Ok(dec)
    }

    /// Create a mapped multistream decoder (families 0, 1, 2, 255).
    ///
    /// `mapping` has one byte per output channel.
    pub fn new(
        sample_rate: u32,
        channels: usize,
        streams: usize,
        coupled_streams: usize,
        mapping: &[u8],
    ) -> Result<Self, Error> {
        Self::new_with_family(
            sample_rate,
            channels,
            streams,
            coupled_streams,
            mapping,
            1,
            None,
        )
    }

    /// Create a projection decoder (family 3).
    ///
    /// `matrix` has `channels * (streams + coupled_streams)` i16 values in
    /// column-major order as stored in the OpusHead.
    pub fn new_projection(
        sample_rate: u32,
        channels: usize,
        streams: usize,
        coupled_streams: usize,
        matrix: &[i16],
    ) -> Result<Self, Error> {
        Self::new_with_family(
            sample_rate,
            channels,
            streams,
            coupled_streams,
            &[],
            3,
            Some(matrix),
        )
    }

    /// General constructor.
    #[allow(clippy::too_many_arguments)]
    fn new_with_family(
        sample_rate: u32,
        channels: usize,
        streams: usize,
        coupled_streams: usize,
        mapping: &[u8],
        family: u8,
        matrix: Option<&[i16]>,
    ) -> Result<Self, Error> {
        if channels == 0 || channels > 255 || streams == 0 || coupled_streams > streams {
            return Err(Error::BadArg);
        }
        match family {
            0 => {
                if !(1..=2).contains(&channels) {
                    return Err(Error::BadArg);
                }
            }
            1 => {
                if !(1..=8).contains(&channels) {
                    return Err(Error::BadArg);
                }
            }
            2 | 3 => {
                if !is_ambisonic_channels(channels) {
                    return Err(Error::BadArg);
                }
            }
            255 => {}
            _ => return Err(Error::BadArg),
        }
        let k = streams.checked_add(coupled_streams).ok_or(Error::BadArg)?;
        if k > 255 {
            return Err(Error::BadArg);
        }
        if family == 3 {
            let m = matrix.ok_or(Error::BadArg)?;
            let expected = k.checked_mul(channels).ok_or(Error::BadArg)?;
            if m.len() != expected {
                return Err(Error::BadArg);
            }
        } else {
            if mapping.len() != channels {
                return Err(Error::BadArg);
            }
            for &v in mapping {
                if v != 255 && (v as usize) >= k {
                    return Err(Error::BadArg);
                }
            }
        }

        // Validate the sample rate and build the stream decoders.
        let mut decoders = Vec::with_capacity(streams);
        for i in 0..streams {
            let ch = if i < coupled_streams { 2 } else { 1 };
            decoders.push(OpusDecoder::new(sample_rate, ch)?);
        }
        Ok(MultistreamDecoder {
            sample_rate,
            channels,
            streams,
            coupled: coupled_streams,
            decoded_channels: k,
            mapping: mapping.to_vec(),
            family,
            matrix: matrix.map(|m| m.to_vec()).unwrap_or_default(),
            decoders,
            last_range: 0,
            last_duration: 0,
        })
    }

    /// Set the output gain (Q7.8 dB) on every stream decoder.
    pub fn set_gain(&mut self, gain: i32) -> Result<(), Error> {
        for d in self.decoders.iter_mut() {
            d.set_gain(gain)?;
        }
        Ok(())
    }

    /// Reset all stream decoders.
    pub fn reset(&mut self) {
        for d in self.decoders.iter_mut() {
            d.reset();
        }
        self.last_range = 0;
        self.last_duration = 0;
    }

    /// Final range of the last decoded packet (XOR of all streams).
    pub fn last_range(&self) -> u32 {
        self.last_range
    }

    /// Duration of the last call in samples per channel at the output rate.
    pub fn last_duration(&self) -> usize {
        self.last_duration
    }

    fn max_frames_120ms(&self) -> usize {
        (120 * self.sample_rate as usize) / 1000
    }

    fn parse_all(&self, packet: &[u8]) -> Result<Vec<(usize, PacketInfo)>, Error> {
        let n = self.streams;
        if packet.len() < 2 * n - 1 {
            return Err(Error::InvalidPacket);
        }
        let mut result = Vec::with_capacity(n);
        let mut offset = 0usize;
        for i in 0..n {
            let slice = &packet[offset..];
            let info = parse_packet(slice, i + 1 < n)?;
            if i + 1 < n {
                let sz = info.packet_size;
                if sz == 0 || offset + sz > packet.len() {
                    return Err(Error::InvalidPacket);
                }
                result.push((offset, info));
                offset += sz;
            } else {
                result.push((offset, info));
            }
        }
        Ok(result)
    }

    /// Decode a multistream packet to float.
    pub fn decode_float(
        &mut self,
        packet: &[u8],
        out: &mut [f32],
        fec: bool,
    ) -> Result<usize, Error> {
        let capacity = out.len() / self.channels;
        if capacity == 0 {
            return Err(Error::BadArg);
        }
        if packet.is_empty() {
            let h = capacity.min(self.max_frames_120ms());
            return self.decode_loss_float_impl(out, h);
        }
        let parsed = self.parse_all(packet)?;
        let total_48k = parsed[0].1.total_samples_48k();
        for (_, info) in parsed.iter().skip(1) {
            if info.total_samples_48k() != total_48k {
                return Err(Error::InvalidPacket);
            }
        }
        let frames = total_48k * self.sample_rate as usize / 48000;
        if frames > capacity.min(self.max_frames_120ms()) {
            return Err(Error::BufferTooSmall);
        }
        if fec {
            let h = capacity.min(self.max_frames_120ms());
            return self.decode_streams_float(packet, &parsed, out, h, true);
        }
        self.decode_streams_float(packet, &parsed, out, frames, false)
    }

    fn decode_loss_float_impl(&mut self, out: &mut [f32], h: usize) -> Result<usize, Error> {
        let mut stream_bufs: Vec<Vec<f32>> = Vec::with_capacity(self.streams);
        for i in 0..self.streams {
            let sch = if i < self.coupled { 2 } else { 1 };
            let mut buf = vec![0f32; h * sch];
            self.decoders[i].decode_loss_float(&mut buf, h)?;
            stream_bufs.push(buf);
        }
        self.project_float(&stream_bufs, out, h);
        self.last_range = 0;
        self.last_duration = h;
        Ok(h)
    }

    fn decode_streams_float(
        &mut self,
        packet: &[u8],
        parsed: &[(usize, PacketInfo)],
        out: &mut [f32],
        frames: usize,
        fec: bool,
    ) -> Result<usize, Error> {
        let mut stream_bufs: Vec<Vec<f32>> = Vec::with_capacity(self.streams);
        let mut range_xor = 0u32;
        for i in 0..self.streams {
            let sch = if i < self.coupled { 2 } else { 1 };
            let (start, info) = &parsed[i];
            let slice = &packet[*start..];
            let mut buf = vec![0f32; frames * sch];
            let n = self.decoders[i].decode_float_parsed(slice, info, &mut buf, fec)?;
            let _ = n;
            range_xor ^= self.decoders[i].last_range();
            stream_bufs.push(buf);
        }
        self.project_float(&stream_bufs, out, frames);
        self.last_range = range_xor;
        self.last_duration = frames;
        Ok(frames)
    }

    fn project_float(&self, stream_bufs: &[Vec<f32>], out: &mut [f32], frames: usize) {
        if self.family == 3 {
            let k_total = self.decoded_channels;
            let c_out = self.channels;
            // Precompute source mapping for decoded channels.
            let mut src_stream = vec![0usize; k_total];
            let mut src_ch = vec![0usize; k_total];
            for k in 0..k_total {
                if k < 2 * self.coupled {
                    src_stream[k] = k / 2;
                    src_ch[k] = k % 2;
                } else {
                    src_stream[k] = k - self.coupled;
                    src_ch[k] = 0;
                }
            }
            let mut decoded = vec![0f32; k_total];
            for t in 0..frames {
                for k in 0..k_total {
                    decoded[k] = stream_bufs[src_stream[k]]
                        [t * (if src_stream[k] < self.coupled { 2 } else { 1 }) + src_ch[k]];
                }
                project_frame_float(
                    &self.matrix,
                    c_out,
                    &decoded,
                    &mut out[t * c_out..(t + 1) * c_out],
                );
            }
        } else {
            let c_out = self.channels;
            for t in 0..frames {
                for c in 0..c_out {
                    let v = self.mapping[c];
                    let value = if v == 255 {
                        0.0
                    } else if (v as usize) < 2 * self.coupled {
                        let s = v as usize / 2;
                        let ch = v as usize % 2;
                        stream_bufs[s][t * 2 + ch]
                    } else {
                        let s = v as usize - self.coupled;
                        stream_bufs[s][t]
                    };
                    out[t * c_out + c] = value;
                }
            }
        }
    }

    /// Decode a multistream packet to 16-bit output.
    pub fn decode(&mut self, packet: &[u8], out: &mut [i16], fec: bool) -> Result<usize, Error> {
        let capacity = out.len() / self.channels;
        if capacity == 0 {
            return Err(Error::BadArg);
        }
        if packet.is_empty() {
            let h = capacity.min(self.max_frames_120ms());
            let mut stream_bufs: Vec<Vec<i16>> = Vec::with_capacity(self.streams);
            for i in 0..self.streams {
                let sch = if i < self.coupled { 2 } else { 1 };
                let mut buf = vec![0i16; h * sch];
                self.decoders[i].decode_loss(&mut buf, h)?;
                stream_bufs.push(buf);
            }
            self.project_i16(&stream_bufs, out, h);
            self.last_range = 0;
            self.last_duration = h;
            return Ok(h);
        }
        let parsed = self.parse_all(packet)?;
        let total_48k = parsed[0].1.total_samples_48k();
        for (_, info) in parsed.iter().skip(1) {
            if info.total_samples_48k() != total_48k {
                return Err(Error::InvalidPacket);
            }
        }
        let frames = total_48k * self.sample_rate as usize / 48000;
        if frames > capacity.min(self.max_frames_120ms()) {
            return Err(Error::BufferTooSmall);
        }
        let target_frames = if fec {
            capacity.min(self.max_frames_120ms())
        } else {
            frames
        };
        let mut stream_bufs: Vec<Vec<i16>> = Vec::with_capacity(self.streams);
        let mut range_xor = 0u32;
        for i in 0..self.streams {
            let sch = if i < self.coupled { 2 } else { 1 };
            let (start, info) = &parsed[i];
            let slice = &packet[*start..];
            let mut buf = vec![0i16; target_frames * sch];
            self.decoders[i].decode_i16_parsed(slice, info, &mut buf, fec)?;
            range_xor ^= self.decoders[i].last_range();
            stream_bufs.push(buf);
        }
        self.project_i16(&stream_bufs, out, target_frames);
        self.last_range = range_xor;
        self.last_duration = target_frames;
        Ok(target_frames)
    }

    fn project_i16(&self, stream_bufs: &[Vec<i16>], out: &mut [i16], frames: usize) {
        if self.family == 3 {
            let k_total = self.decoded_channels;
            let c_out = self.channels;
            let mut src_stream = vec![0usize; k_total];
            let mut src_ch = vec![0usize; k_total];
            for k in 0..k_total {
                if k < 2 * self.coupled {
                    src_stream[k] = k / 2;
                    src_ch[k] = k % 2;
                } else {
                    src_stream[k] = k - self.coupled;
                    src_ch[k] = 0;
                }
            }
            let mut decoded = vec![0i16; k_total];
            for t in 0..frames {
                for k in 0..k_total {
                    decoded[k] = stream_bufs[src_stream[k]]
                        [t * (if src_stream[k] < self.coupled { 2 } else { 1 }) + src_ch[k]];
                }
                project_frame_i16(
                    &self.matrix,
                    c_out,
                    &decoded,
                    &mut out[t * c_out..(t + 1) * c_out],
                );
            }
        } else {
            let c_out = self.channels;
            for t in 0..frames {
                for c in 0..c_out {
                    let v = self.mapping[c];
                    let value = if v == 255 {
                        0
                    } else if (v as usize) < 2 * self.coupled {
                        let s = v as usize / 2;
                        let ch = v as usize % 2;
                        stream_bufs[s][t * 2 + ch]
                    } else {
                        let s = v as usize - self.coupled;
                        stream_bufs[s][t]
                    };
                    out[t * c_out + c] = value;
                }
            }
        }
    }
}

/// Projection decoder for ambisonic streams (mapping families 2 and 3).
pub struct ProjectionDecoder {
    inner: MultistreamDecoder,
}

impl ProjectionDecoder {
    /// Create a projection decoder from a parsed `OpusHead`.
    pub fn from_head(head: &OpusHead, sample_rate: u32) -> Result<Self, Error> {
        Ok(ProjectionDecoder {
            inner: MultistreamDecoder::from_head(head, sample_rate)?,
        })
    }

    /// Decode to float output.
    pub fn decode_float(
        &mut self,
        packet: &[u8],
        out: &mut [f32],
        fec: bool,
    ) -> Result<usize, Error> {
        self.inner.decode_float(packet, out, fec)
    }

    /// Decode to 16-bit output.
    pub fn decode(&mut self, packet: &[u8], out: &mut [i16], fec: bool) -> Result<usize, Error> {
        self.inner.decode(packet, out, fec)
    }

    /// Final range of the last decoded packet.
    pub fn last_range(&self) -> u32 {
        self.inner.last_range()
    }

    /// Reset the decoder.
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_bytes(text: &str) -> Vec<u8> {
        assert_eq!(text.len() % 2, 0);
        (0..text.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn projection_helper_matches_reference_corpus() {
        struct MatrixLine {
            order: usize,
            channels: usize,
            streams: usize,
            coupled: usize,
            bytes: Vec<u8>,
        }
        let matrix_text = std::fs::read_to_string("tests/data/projection_matrices.txt").unwrap();
        let mut matrices: Vec<MatrixLine> = Vec::new();
        for line in matrix_text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let p: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(p[0], "order");
            assert_eq!(p[2], "channels");
            assert_eq!(p[4], "streams");
            assert_eq!(p[6], "coupled");
            assert_eq!(p[8], "matrix");
            matrices.push(MatrixLine {
                order: p[1].parse().unwrap(),
                channels: p[3].parse().unwrap(),
                streams: p[5].parse().unwrap(),
                coupled: p[7].parse().unwrap(),
                bytes: hex_bytes(p[9]),
            });
        }
        assert_eq!(matrices.len(), 10);

        let ref_text = std::fs::read_to_string("tests/data/projection_reference.txt").unwrap();
        let mut checked = 0usize;
        for line in ref_text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let p: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(p[0], "order");
            assert_eq!(p[2], "channels");
            assert_eq!(p[4], "matrix");
            assert_eq!(p[6], "out");
            let order: usize = p[1].parse().unwrap();
            let channels: usize = p[3].parse().unwrap();
            let ref_out: Vec<f32> = p[7..]
                .iter()
                .map(|h| f32::from_bits(u32::from_str_radix(h, 16).unwrap()))
                .collect();
            let mline = matrices
                .iter()
                .find(|m| m.order == order && m.channels == channels)
                .unwrap_or_else(|| panic!("no matrix for order {order} channels {channels}"));
            let k = mline.streams + mline.coupled;
            assert_eq!(k, channels, "expected K == C for this corpus");
            let matrix: Vec<i16> = mline
                .bytes
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]))
                .collect();

            let mut state: u32 = 0x12345678;
            let mut interleaved = Vec::with_capacity(channels * 16);
            for _ in 0..channels * 16 {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let v = (state as f32 / 4294967296.0) * 2.0 - 1.0;
                interleaved.push(v);
            }
            let mut decoded = vec![vec![0.0f32; 16]; k];
            for t in 0..16 {
                for c in 0..k {
                    decoded[c][t] = interleaved[t * channels + c];
                }
            }
            let mut got = vec![0.0f32; 16 * channels];
            let mut frame = vec![0.0f32; k];
            for t in 0..16 {
                for kk in 0..k {
                    frame[kk] = decoded[kk][t];
                }
                project_frame_float(
                    &matrix,
                    channels,
                    &frame,
                    &mut got[t * channels..(t + 1) * channels],
                );
            }
            for (a, b) in got.iter().zip(ref_out.iter()) {
                assert!(
                    (a - b).abs() <= 1e-6,
                    "order {order} channels {channels}: got {a}, want {b}"
                );
            }
            checked += 1;
        }
        assert_eq!(checked, 10);
    }
}
