//! Opus packet framing.
//!
//! This is a complete, allocation-free implementation of the packet format
//! described in RFC 6716 section 3, including the optional self-delimiting
//! variant from Appendix B.  Every accepted packet is guaranteed to satisfy
//! the well-formedness rules `R1`-`R7`.
//!
//! The parser only describes the packet: it does not interpret the frame
//! payloads, which is the job of the SILK and CELT decoders.

use crate::error::{Error, Result};

/// Maximum size of a single compressed Opus frame, in bytes (rule `R2`).
pub const MAX_FRAME_SIZE: usize = 1275;

/// Maximum number of frames in an Opus packet.
pub const MAX_FRAMES: usize = 48;

/// Maximum audio duration of a packet, in samples at 48 kHz (120 ms).
pub const MAX_PACKET_DURATION_48K: usize = 5760;

/// Operating mode of an Opus frame.
#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
#[allow(clippy::upper_case_acronyms)]
pub enum Mode {
    /// SILK-only (speech, up to wideband).
    SILK,
    /// SILK + CELT (speech, super-wideband/fullband).
    HYBRID,
    /// CELT-only (music/low delay, all bandwidths).
    CELT,
}

/// Audio bandwidth coded by a packet.
///
/// The discriminants are the sample rate in Hz associated with the
/// bandwidth.  The declaration order matches the bandwidth ordering used by
/// the decoder.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Clone, Copy, Hash)]
pub enum Bandwidth {
    /// 4 kHz (8 kHz sampling).
    Narrow = 8000,
    /// 6 kHz (12 kHz sampling).
    Medium = 12000,
    /// 8 kHz (16 kHz sampling).
    Wide = 16000,
    /// 12 kHz (24 kHz sampling).
    SuperWide = 24000,
    /// 20 kHz (48 kHz sampling).
    Full = 48000,
}

impl Bandwidth {
    /// Sample rate in Hz associated with this bandwidth.
    pub fn sample_rate(self) -> u32 {
        self as u32
    }

    /// Number of CELT frequency bands covered by this bandwidth.
    pub fn celt_band(self) -> usize {
        match self {
            Bandwidth::Narrow => 13,
            Bandwidth::Medium => 17,
            Bandwidth::Wide => 17,
            Bandwidth::SuperWide => 19,
            Bandwidth::Full => 21,
        }
    }
}

/// Duration of a single Opus frame.
///
/// The discriminants are the duration in samples at 48 kHz.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Clone, Copy, Hash)]
pub enum FrameDuration {
    /// 2.5 ms (120 samples at 48 kHz), CELT only.
    VeryShort = 120,
    /// 5 ms (240 samples), CELT only.
    Short = 240,
    /// 10 ms (480 samples).
    Medium = 480,
    /// 20 ms (960 samples).
    Standard = 960,
    /// 40 ms (1920 samples), SILK only.
    Long = 1920,
    /// 60 ms (2880 samples), SILK only.
    VeryLong = 2880,
}

impl FrameDuration {
    /// Duration in samples at 48 kHz.
    pub fn samples_48k(self) -> usize {
        self as usize
    }

    /// Duration in milliseconds.
    pub fn millis_f32(self) -> f32 {
        self as usize as f32 * 1000.0 / 48000.0
    }

    /// Duration in tenths of a millisecond (exact for every frame size).
    pub fn millis_x10(self) -> u32 {
        self as u32 * 10 / 48
    }
}

/// The table-of-contents byte of an Opus packet (RFC 6716 section 3.1).
#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
pub struct Toc(u8);

impl Toc {
    /// Split a TOC byte into its fields.
    #[inline]
    pub fn from_byte(byte: u8) -> Self {
        Toc(byte)
    }

    /// The raw TOC byte.
    #[inline]
    pub fn byte(self) -> u8 {
        self.0
    }

    /// Configuration number, 0..
    #[inline]
    pub fn config(self) -> u8 {
        self.0 >> 3
    }

    /// Whether the packet is stereo.
    #[inline]
    pub fn stereo(self) -> bool {
        self.0 & 0x04 != 0
    }

    /// Frame count code, 0..
    #[inline]
    pub fn code(self) -> u8 {
        self.0 & 0x03
    }

    /// Operating mode selected by the configuration.
    #[inline]
    pub fn mode(self) -> Mode {
        match self.config() {
            0..=11 => Mode::SILK,
            12..=15 => Mode::HYBRID,
            _ => Mode::CELT,
        }
    }

    /// Audio bandwidth selected by the configuration.
    #[inline]
    pub fn bandwidth(self) -> Bandwidth {
        match self.config() {
            0..=3 => Bandwidth::Narrow,
            4..=7 => Bandwidth::Medium,
            8..=11 => Bandwidth::Wide,
            12..=13 => Bandwidth::SuperWide,
            14..=15 => Bandwidth::Full,
            16..=19 => Bandwidth::Narrow,
            20..=23 => Bandwidth::Wide,
            24..=27 => Bandwidth::SuperWide,
            _ => Bandwidth::Full,
        }
    }

    /// Duration of a single frame selected by the configuration.
    #[inline]
    pub fn frame_duration(self) -> FrameDuration {
        const SILK: [FrameDuration; 4] = [
            FrameDuration::Medium,
            FrameDuration::Standard,
            FrameDuration::Long,
            FrameDuration::VeryLong,
        ];
        const CELT: [FrameDuration; 4] = [
            FrameDuration::VeryShort,
            FrameDuration::Short,
            FrameDuration::Medium,
            FrameDuration::Standard,
        ];

        match self.config() {
            0..=11 => SILK[(self.config() & 3) as usize],
            12..=15 => {
                if self.config() & 1 == 0 {
                    FrameDuration::Medium
                } else {
                    FrameDuration::Standard
                }
            }
            _ => CELT[(self.config() & 3) as usize],
        }
    }

    /// Number of samples per frame at 48 kHz.
    #[inline]
    pub fn samples_per_frame(self) -> usize {
        self.frame_duration().samples_48k()
    }
}

impl From<u8> for Toc {
    fn from(byte: u8) -> Self {
        Toc::from_byte(byte)
    }
}

/// A parsed Opus packet.
///
/// The packet borrows the input buffer; frames are sub-slices of it.
#[derive(Clone)]
pub struct Packet<'a> {
    toc: Toc,
    frames: [&'a [u8]; MAX_FRAMES],
    count: usize,
    padding: &'a [u8],
    payload_offset: usize,
    consumed: usize,
}

impl<'a> Packet<'a> {
    /// Parse an undelimited Opus packet (the normal framing).
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        Self::parse_inner(data, false)
    }

    /// Parse a self-delimiting Opus packet.
    ///
    /// Returns the packet and the number of bytes consumed from `data`.
    /// Bytes after the consumed region belong to the next packet.
    pub fn parse_self_delimited(data: &'a [u8]) -> Result<(Self, usize)> {
        let packet = Self::parse_inner(data, true)?;
        let consumed = packet.consumed;
        Ok((packet, consumed))
    }

    /// Parse a packet with the chosen framing.
    pub fn parse_with(data: &'a [u8], self_delimited: bool) -> Result<Self> {
        Self::parse_inner(data, self_delimited)
    }

    fn parse_inner(data: &'a [u8], self_delimited: bool) -> Result<Self> {
        // [R1] A packet contains at least one byte.
        if data.is_empty() {
            return Err(Error::InvalidPacket);
        }

        let toc = Toc::from_byte(data[0]);
        let framesize = toc.samples_per_frame();

        let mut pos = 1;
        let mut len = data.len() - 1;
        let mut last_size = len;
        let mut sizes = [0usize; MAX_FRAMES];
        let mut pad = 0usize;
        let mut cbr = false;

        let count = match toc.code() {
            // One frame, no length field.
            0 => 1,
            // Two CBR frames.
            1 => {
                cbr = true;
                if !self_delimited {
                    // [R3] (N-1) must be even.
                    if len & 1 != 0 {
                        return Err(Error::InvalidPacket);
                    }
                    last_size = len / 2;
                    sizes[0] = last_size;
                }
                2
            }
            // Two VBR frames: one length field for the first frame.
            2 => {
                let (bytes, size) = parse_size(&data[pos..])?;
                if bytes > len {
                    return Err(Error::InvalidPacket);
                }
                len -= bytes;
                pos += bytes;
                // [R4] The first frame must fit in the remaining payload.
                if size > len {
                    return Err(Error::InvalidPacket);
                }
                sizes[0] = size;
                last_size = len - size;
                2
            }
            // Arbitrary number of CBR or VBR frames, with optional padding.
            3 => {
                // [R6,R7] At least the frame count byte is needed.
                if len < 1 {
                    return Err(Error::InvalidPacket);
                }
                let ch = data[pos];
                pos += 1;
                len -= 1;

                let count = (ch & 0x3f) as usize;
                // [R5] At most 120 ms of audio, and at least one frame.
                if count == 0 || framesize * count > MAX_PACKET_DURATION_48K {
                    return Err(Error::InvalidPacket);
                }

                // Opus padding: a chain of bytes, 255 meaning 254 more bytes.
                if ch & 0x40 != 0 {
                    loop {
                        if len == 0 {
                            return Err(Error::InvalidPacket);
                        }
                        let p = data[pos];
                        pos += 1;
                        len -= 1;
                        let tmp = if p == 255 { 254 } else { p as usize };
                        if tmp > len {
                            return Err(Error::InvalidPacket);
                        }
                        len -= tmp;
                        pad += tmp;
                        if p != 255 {
                            break;
                        }
                    }
                }

                cbr = ch & 0x80 == 0;
                if !cbr {
                    // [R7] M-1 explicit lengths, then the last frame gets the rest.
                    last_size = len;
                    for size in sizes.iter_mut().take(count - 1) {
                        let (bytes, frame_size) = parse_size(&data[pos..])?;
                        if bytes > len {
                            return Err(Error::InvalidPacket);
                        }
                        len -= bytes;
                        pos += bytes;
                        if frame_size > len {
                            return Err(Error::InvalidPacket);
                        }
                        *size = frame_size;
                        last_size = last_size
                            .checked_sub(bytes + frame_size)
                            .ok_or(Error::InvalidPacket)?;
                    }
                } else if !self_delimited {
                    // [R6] (N-2-P) must be a multiple of M.
                    last_size = len / count;
                    if last_size * count != len {
                        return Err(Error::InvalidPacket);
                    }
                    for size in sizes.iter_mut().take(count - 1) {
                        *size = last_size;
                    }
                }
                count
            }
            _ => unreachable!(),
        };

        if self_delimited {
            // Appendix B: an extra length field for the last frame (or for
            // every frame in the CBR case).
            let (bytes, size) = parse_size(&data[pos..])?;
            if bytes > len {
                return Err(Error::InvalidPacket);
            }
            len -= bytes;
            pos += bytes;
            if size > len {
                return Err(Error::InvalidPacket);
            }
            if cbr {
                if size * count > len {
                    return Err(Error::InvalidPacket);
                }
                for frame_size in sizes.iter_mut().take(count) {
                    *frame_size = size;
                }
            } else {
                if bytes + size > last_size {
                    return Err(Error::InvalidPacket);
                }
                sizes[count - 1] = size;
            }
        } else {
            // [R2] Implicit lengths must also respect the 1275 byte limit.
            if last_size > MAX_FRAME_SIZE {
                return Err(Error::InvalidPacket);
            }
            sizes[count - 1] = last_size;
        }

        // Materialize the frames and make sure they are all inside the
        // packet.  This also protects against arithmetic mistakes above:
        // the parser never indexes out of bounds.
        let payload_len = sizes[..count].iter().sum::<usize>();
        if pos + payload_len > data.len() {
            return Err(Error::InvalidPacket);
        }

        let mut frames = [&data[0..0]; MAX_FRAMES];
        let mut offset = pos;
        for (frame, &size) in frames.iter_mut().zip(sizes[..count].iter()) {
            *frame = &data[offset..offset + size];
            offset += size;
        }
        let padding = &data[offset..offset + pad];

        let consumed = if self_delimited {
            let consumed = offset + pad;
            if consumed > data.len() {
                return Err(Error::InvalidPacket);
            }
            consumed
        } else {
            data.len()
        };

        Ok(Packet {
            toc,
            frames,
            count,
            padding,
            payload_offset: pos,
            consumed,
        })
    }

    /// The table-of-contents information of this packet.
    #[inline]
    pub fn toc(&self) -> Toc {
        self.toc
    }

    /// Operating mode.
    #[inline]
    pub fn mode(&self) -> Mode {
        self.toc.mode()
    }

    /// Audio bandwidth.
    #[inline]
    pub fn bandwidth(&self) -> Bandwidth {
        self.toc.bandwidth()
    }

    /// Duration of a single frame.
    #[inline]
    pub fn frame_duration(&self) -> FrameDuration {
        self.toc.frame_duration()
    }

    /// Whether the packet is stereo.
    #[inline]
    pub fn stereo(&self) -> bool {
        self.toc.stereo()
    }

    /// Frame count code (0..=3).
    #[inline]
    pub fn code(&self) -> u8 {
        self.toc.code()
    }

    /// Number of frames in the packet.
    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether the packet has no frames (never true for a parsed packet).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The compressed frames, in order.
    #[inline]
    pub fn frames(&self) -> &[&'a [u8]] {
        &self.frames[..self.count]
    }

    /// A single compressed frame.
    #[inline]
    pub fn frame(&self, index: usize) -> Option<&'a [u8]> {
        self.frames().get(index).copied()
    }

    /// Iterate over the compressed frames.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, &'a [u8]> {
        self.frames().iter()
    }

    /// Number of Opus padding bytes (not counting the padding length bytes).
    #[inline]
    pub fn padding(&self) -> usize {
        self.padding.len()
    }

    /// The raw Opus padding bytes.
    ///
    /// RFC 6716 requires decoders to accept any value here.  In practice
    /// libopus stores extension payloads (see `docs/OPUS-EXTENSIONS.md`) in
    /// this area.
    #[inline]
    pub fn padding_data(&self) -> &'a [u8] {
        self.padding
    }

    /// Offset of the first compressed frame from the start of the packet.
    #[inline]
    pub fn payload_offset(&self) -> usize {
        self.payload_offset
    }

    /// Number of bytes consumed from the input.
    ///
    /// For an undelimited packet this is the whole input; for a
    /// self-delimited packet it is the size of this packet, including
    /// trailing padding.
    #[inline]
    pub fn consumed(&self) -> usize {
        self.consumed
    }

    /// Total audio duration in samples at 48 kHz.
    #[inline]
    pub fn duration_48k(&self) -> usize {
        self.toc.samples_per_frame() * self.count
    }

    /// Total audio duration in milliseconds.
    #[inline]
    pub fn duration_millis(&self) -> f32 {
        self.duration_48k() as f32 * 1000.0 / 48000.0
    }
}

impl core::fmt::Debug for Packet<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Packet")
            .field("toc", &self.toc)
            .field("mode", &self.mode())
            .field("bandwidth", &self.bandwidth())
            .field("frame_duration", &self.frame_duration())
            .field("stereo", &self.stereo())
            .field("frames", &self.frames())
            .field("padding", &self.padding)
            .finish()
    }
}

/// Decode a one- or two-byte frame length (RFC 6716 section 3.2.1).
fn parse_size(data: &[u8]) -> Result<(usize, usize)> {
    let first = *data.first().ok_or(Error::InvalidPacket)? as usize;
    if first < 252 {
        Ok((1, first))
    } else {
        let second = *data.get(1).ok_or(Error::InvalidPacket)? as usize;
        Ok((2, first + 4 * second))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The packet borrows its input.  Tests may use short-lived literals, so
    // they parse leaked copies; this keeps the assertions readable.
    fn parse(data: &[u8]) -> Result<Packet<'static>> {
        Packet::parse(Box::leak(data.to_vec().into_boxed_slice()))
    }

    fn parse_sd(data: &[u8]) -> Result<(Packet<'static>, usize)> {
        Packet::parse_self_delimited(Box::leak(data.to_vec().into_boxed_slice()))
    }

    fn toc(config: u8, stereo: bool, code: u8) -> u8 {
        (config << 3) | ((stereo as u8) << 2) | code
    }

    #[test]
    fn configuration_table() {
        use Bandwidth as Bw;
        use FrameDuration as Fd;
        use Mode as M;

        // (mode, bandwidth, 10/20/40/60ms)
        const SILK: [(M, Bw, [Fd; 4]); 3] = [
            (
                M::SILK,
                Bw::Narrow,
                [Fd::Medium, Fd::Standard, Fd::Long, Fd::VeryLong],
            ),
            (
                M::SILK,
                Bw::Medium,
                [Fd::Medium, Fd::Standard, Fd::Long, Fd::VeryLong],
            ),
            (
                M::SILK,
                Bw::Wide,
                [Fd::Medium, Fd::Standard, Fd::Long, Fd::VeryLong],
            ),
        ];
        const HYBRID: [(M, Bw, [Fd; 4]); 2] = [
            (
                M::HYBRID,
                Bw::SuperWide,
                [Fd::Medium, Fd::Standard, Fd::Medium, Fd::Standard],
            ),
            (
                M::HYBRID,
                Bw::Full,
                [Fd::Medium, Fd::Standard, Fd::Medium, Fd::Standard],
            ),
        ];
        const CELT: [(M, Bw, [Fd; 4]); 4] = [
            (
                M::CELT,
                Bw::Narrow,
                [Fd::VeryShort, Fd::Short, Fd::Medium, Fd::Standard],
            ),
            (
                M::CELT,
                Bw::Wide,
                [Fd::VeryShort, Fd::Short, Fd::Medium, Fd::Standard],
            ),
            (
                M::CELT,
                Bw::SuperWide,
                [Fd::VeryShort, Fd::Short, Fd::Medium, Fd::Standard],
            ),
            (
                M::CELT,
                Bw::Full,
                [Fd::VeryShort, Fd::Short, Fd::Medium, Fd::Standard],
            ),
        ];

        for config in 0..32u8 {
            let toc = Toc::from_byte(toc(config, false, 0));
            assert_eq!(toc.config(), config);
            assert!(!toc.stereo());
            assert_eq!(toc.code(), 0);

            let c = config as usize;
            let (mode, bandwidth, durations) = match c {
                0..=11 => SILK[c / 4],
                12..=15 => HYBRID[c / 2 - 6],
                _ => CELT[(c - 16) / 4],
            };
            assert_eq!(toc.mode(), mode, "config {config}");
            assert_eq!(toc.bandwidth(), bandwidth, "config {config}");
            assert_eq!(toc.frame_duration(), durations[c % 4], "config {config}");
            assert_eq!(toc.samples_per_frame(), durations[c % 4] as usize);
        }

        assert_eq!(
            Toc::from_byte(toc(0, false, 0)).frame_duration(),
            Fd::Medium
        );
        assert_eq!(
            Toc::from_byte(toc(3, false, 0)).frame_duration(),
            Fd::VeryLong
        );
        assert_eq!(
            Toc::from_byte(toc(16, false, 0)).frame_duration(),
            Fd::VeryShort
        );
        assert_eq!(
            Toc::from_byte(toc(31, false, 3)).frame_duration(),
            Fd::Standard
        );

        assert_eq!(Fd::VeryShort.millis_x10(), 25);
        assert_eq!(Fd::Medium.millis_x10(), 100);
        assert_eq!(Fd::VeryLong.millis_x10(), 600);
    }

    #[test]
    fn toc_fields() {
        // config 29, stereo, code 1
        let t = Toc::from_byte(0b1110_1101);
        assert_eq!(t.config(), 29);
        assert!(t.stereo());
        assert_eq!(t.code(), 1);
        assert_eq!(t.mode(), Mode::CELT);
        assert_eq!(t.bandwidth(), Bandwidth::Full);
        assert_eq!(t.frame_duration(), FrameDuration::Short);
    }

    #[test]
    fn rejects_empty() {
        assert_eq!(parse(&[]).unwrap_err(), Error::InvalidPacket);
        assert_eq!(parse_sd(&[]).unwrap_err(), Error::InvalidPacket);
    }

    #[test]
    fn code0() {
        let p = parse(&[toc(0, false, 0)]).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p.frames(), &[&[][..]]);
        assert_eq!(p.duration_48k(), 480);
        assert_eq!(p.padding(), 0);

        let p = parse(&[toc(0, false, 0), 1, 2, 3]).unwrap();
        assert_eq!(p.frames(), &[&[1u8, 2, 3][..]]);

        // One frame may be at most 1275 bytes.
        let mut data = vec![toc(0, false, 0)];
        data.extend(std::iter::repeat(0xaa).take(MAX_FRAME_SIZE));
        assert!(parse(&data).is_ok());
        data.push(0xbb);
        assert_eq!(parse(&data).unwrap_err(), Error::InvalidPacket);
    }

    #[test]
    fn code1() {
        let p = parse(&[toc(0, false, 1), 1, 2]).unwrap();
        assert_eq!(p.frames(), &[&[1u8][..], &[2u8][..]]);
        assert_eq!(p.duration_48k(), 960);

        // Empty frames are legal.
        let p = parse(&[toc(0, false, 1)]).unwrap();
        assert_eq!(p.frames(), &[&[][..], &[][..]]);

        // Odd payload length [R3].
        assert_eq!(
            parse(&[toc(0, false, 1), 1]).unwrap_err(),
            Error::InvalidPacket
        );

        // Each frame is limited to 1275 bytes.
        let mut data = vec![toc(0, false, 1)];
        data.extend(std::iter::repeat(0xaa).take(2 * (MAX_FRAME_SIZE + 1)));
        assert_eq!(parse(&data).unwrap_err(), Error::InvalidPacket);
    }

    #[test]
    fn code2() {
        let p = parse(&[toc(0, false, 2), 1, 0xaa]).unwrap();
        assert_eq!(p.frames(), &[&[0xaau8][..], &[][..]]);

        let p = parse(&[toc(0, false, 2), 0]).unwrap();
        assert_eq!(p.frames(), &[&[][..], &[][..]]);

        // Missing length byte.
        assert_eq!(
            parse(&[toc(0, false, 2)]).unwrap_err(),
            Error::InvalidPacket
        );
        // Two-byte length with only one byte available.
        assert_eq!(
            parse(&[toc(0, false, 2), 252]).unwrap_err(),
            Error::InvalidPacket
        );
        // Length larger than the remaining payload [R4].
        assert_eq!(
            parse(&[toc(0, false, 2), 1]).unwrap_err(),
            Error::InvalidPacket
        );
    }

    #[test]
    fn code3_cbr() {
        // One empty frame.
        let p = parse(&[toc(0, false, 3), 1]).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p.frames(), &[&[][..]]);

        // Two empty frames.
        let p = parse(&[toc(0, false, 3), 2]).unwrap();
        assert_eq!(p.frames(), &[&[][..], &[][..]]);

        // R must be a multiple of M [R6].
        let p = parse(&[toc(0, false, 3), 2, 1]).unwrap_err();
        assert_eq!(p, Error::InvalidPacket);

        // M must not be zero [R5].
        assert_eq!(
            parse(&[toc(0, false, 3), 0]).unwrap_err(),
            Error::InvalidPacket
        );
        // A frame count byte is required [R6,R7].
        assert_eq!(
            parse(&[toc(0, false, 3)]).unwrap_err(),
            Error::InvalidPacket
        );
    }

    #[test]
    fn code3_duration_limit() {
        // 2.5 ms CELT frames: 49 frames would be 122.5 ms.
        let toc = toc(16, false, 3);
        assert_eq!(parse(&[toc, 49]).unwrap_err(), Error::InvalidPacket);
        let p = parse(&[toc, 48]).unwrap();
        assert_eq!(p.len(), 48);
        assert_eq!(p.duration_48k(), MAX_PACKET_DURATION_48K);
    }

    #[test]
    fn code3_vbr() {
        // VBR, 2 frames: first frame is one byte.
        let p = parse(&[toc(0, false, 3), 0x82, 1, 0xaa]).unwrap();
        assert_eq!(p.frames(), &[&[0xaau8][..], &[][..]]);

        // VBR, 2 empty frames.
        let p = parse(&[toc(0, false, 3), 0x82, 0]).unwrap();
        assert_eq!(p.frames(), &[&[][..], &[][..]]);

        // Length larger than the remaining payload [R7].
        assert_eq!(
            parse(&[toc(0, false, 3), 0x82, 1]).unwrap_err(),
            Error::InvalidPacket
        );
    }

    #[test]
    fn code3_padding() {
        // Padding flag, M=1, no padding.
        let p = parse(&[toc(0, false, 3), 0x41, 0]).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p.padding(), 0);
        assert_eq!(p.frames(), &[&[][..]]);

        // One padding byte, which is included in P.
        let p = parse(&[toc(0, false, 3), 0x41, 1, 0]).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p.padding(), 1);
        assert_eq!(p.frames(), &[&[][..]]);

        // Padding bytes may have any value.
        let p = parse(&[toc(0, false, 3), 0x41, 1, 0xff]).unwrap();
        assert_eq!(p.padding(), 1);
        assert_eq!(p.padding_data(), &[0xff]);

        // Not enough bytes for the declared padding.
        assert_eq!(
            parse(&[toc(0, false, 3), 0x41, 1]).unwrap_err(),
            Error::InvalidPacket
        );
        // Padding length byte itself is missing.
        assert_eq!(
            parse(&[toc(0, false, 3), 0x41]).unwrap_err(),
            Error::InvalidPacket
        );

        // RFC 6716 example: 255 bytes of padding with a single 254 byte
        // length byte.
        let mut data = vec![toc(0, false, 3), 0x41, 254];
        data.extend(std::iter::repeat(0).take(254));
        let p = parse(&data).unwrap();
        assert_eq!(p.padding(), 254);
        assert_eq!(p.len(), 1);

        // RFC 6716 example: 256 bytes of padding with 255, 0.
        let mut data = vec![toc(0, false, 3), 0x41, 255, 0];
        data.extend(std::iter::repeat(0).take(254));
        let p = parse(&data).unwrap();
        assert_eq!(p.padding(), 254);
        assert_eq!(p.len(), 1);
    }

    #[test]
    fn self_delimited() {
        // Code 0: one length byte before the frame.
        let (p, consumed) = parse_sd(&[toc(0, false, 0), 2, 0xaa, 0xbb, 9]).unwrap();
        assert_eq!(p.frames(), &[&[0xaau8, 0xbb][..]]);
        assert_eq!(consumed, 4);

        // Code 1: one length used by both frames.
        let (p, consumed) = parse_sd(&[toc(0, false, 1), 1, 0xaa, 0xbb, 9]).unwrap();
        assert_eq!(p.frames(), &[&[0xaau8][..], &[0xbbu8][..]]);
        assert_eq!(consumed, 4);

        // Code 2: length of the second frame.
        let (p, consumed) = parse_sd(&[toc(0, false, 2), 1, 2, 0xaa, 0xbb, 0xcc]).unwrap();
        assert_eq!(p.frames(), &[&[0xaau8][..], &[0xbbu8, 0xcc][..]]);
        assert_eq!(consumed, 6);

        // CBR code 3: length of all frames.
        let (p, consumed) = parse_sd(&[toc(0, false, 3), 2, 1, 0xaa, 0xbb, 9]).unwrap();
        assert_eq!(p.frames(), &[&[0xaau8][..], &[0xbbu8][..]]);
        assert_eq!(consumed, 5);

        // VBR code 3: length of the last frame.
        let (p, consumed) = parse_sd(&[toc(0, false, 3), 0x82, 1, 1, 0xaa, 0xbb, 9]).unwrap();
        assert_eq!(p.frames(), &[&[0xaau8][..], &[0xbbu8][..]]);
        assert_eq!(consumed, 6);

        // Truncated length field.
        assert_eq!(
            parse_sd(&[toc(0, false, 0), 252]).unwrap_err(),
            Error::InvalidPacket
        );
        // Frame longer than the available data.
        assert_eq!(
            parse_sd(&[toc(0, false, 0), 2, 0xaa]).unwrap_err(),
            Error::InvalidPacket
        );
    }

    #[test]
    fn self_delimited_padding() {
        // M=1, padding=1: header, frame length 0, frame, padding byte.
        let data = [toc(0, false, 3), 0x41, 1, 0, 0x99];
        let (p, consumed) = parse_sd(&data).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p.frames(), &[&[][..]]);
        assert_eq!(p.padding(), 1);
        assert_eq!(consumed, data.len());
    }

    #[test]
    fn every_short_input_is_safe() {
        // Exhaustive over all one and two byte inputs: never panic, and any
        // accepted packet must have frames inside the input.
        for a in 0..=255u8 {
            for len in 0..=2 {
                let mut data = [0u8; 2];
                data[0] = a;
                for b in 0..=255u8 {
                    data[1] = b;
                    let input = &data[..len];
                    if let Ok(p) = parse(input) {
                        for f in p.frames() {
                            assert!(f.len() <= input.len());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn all_toc_values_parse_a_minimal_packet() {
        for byte in 0..=255u8 {
            let data = [byte];
            let result = parse(&data);
            // Code 2 needs a length byte and code 3 a frame count byte.
            match byte & 3 {
                0 => assert_eq!(result.unwrap().len(), 1),
                1 => assert_eq!(result.unwrap().len(), 2),
                _ => assert_eq!(result.unwrap_err(), Error::InvalidPacket),
            }
        }
    }
}
