//! Opus packet framing (`docs/spec/packet-framing.md`).

use crate::error::Error;

/// Largest compressed frame, in bytes.
pub const MAX_FRAME_BYTES: usize = 1275;

/// Parsed packet information.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PacketInfo {
    /// Raw TOC byte.
    pub toc: u8,
    /// Configuration index 0..31 (TOC bits 7..3).
    pub config: u8,
    /// Stereo flag (TOC bit 2).
    pub stereo: bool,
    /// Frame count code (TOC bits 1..0).
    pub code: u8,
    /// Number of frames.
    pub frame_count: usize,
    /// Size in bytes of each frame.
    pub frame_sizes: Vec<usize>,
    /// Offset of the first frame's data (equals the header size).
    pub payload_offset: usize,
    /// Offset of the padding in the packet.
    pub padding_offset: usize,
    /// Size of the padding in bytes (0 when absent).
    pub padding_size: usize,
    /// Total packet size (section 6).
    pub packet_size: usize,
}

/// Samples per frame per channel at 48 kHz for a TOC configuration.
pub fn samples_per_frame_48k(config: u8) -> usize {
    if config < 12 {
        match config & 3 {
            0 => 480,  // 10 ms
            1 => 960,  // 20 ms
            2 => 1920, // 40 ms
            _ => 2880, // 60 ms
        }
    } else if config < 16 {
        if config & 1 == 0 {
            480
        } else {
            960
        }
    } else {
        120 << (config & 3)
    }
}

/// Frame duration in units of 2.5 ms (1..24).
pub fn frame_duration_2_5ms(config: u8) -> usize {
    samples_per_frame_48k(config) / 120
}

/// `opus_packet_get_nb_frames` (packet-framing.md section 9).
///
/// Does not reject `M = 0` or an otherwise malformed packet.
pub fn packet_get_nb_frames(data: &[u8]) -> Result<usize, Error> {
    if data.is_empty() {
        return Err(Error::InvalidPacket);
    }
    match data[0] & 3 {
        0 => Ok(1),
        1 | 2 => Ok(2),
        _ => {
            if data.len() < 2 {
                Err(Error::InvalidPacket)
            } else {
                Ok((data[1] & 0x3f) as usize)
            }
        }
    }
}

/// Read a frame length field (section 3). Returns `(length, new_pos)`.
fn read_length(data: &[u8], pos: usize, n: usize) -> Result<(usize, usize), Error> {
    if pos >= n {
        return Err(Error::InvalidPacket);
    }
    let a = data[pos] as usize;
    if a < 252 {
        Ok((a, pos + 1))
    } else {
        if pos + 1 >= n {
            return Err(Error::InvalidPacket);
        }
        let b = data[pos + 1] as usize;
        Ok((a + 4 * b, pos + 2))
    }
}

/// Parse an Opus packet.
///
/// `self_delimited` selects self-delimited framing (section 6).
pub fn parse_packet(data: &[u8], self_delimited: bool) -> Result<PacketInfo, Error> {
    let n = data.len();
    if n < 1 {
        return Err(Error::InvalidPacket);
    }
    let toc = data[0];
    let config = toc >> 3;
    let stereo = (toc & 4) != 0;
    let code = toc & 3;

    let mut pos = 1usize;

    let frame_count: usize;
    let mut vbr = false;
    let mut padding_size: usize = 0;
    let mut padding_length_bytes: usize = 0;

    if code == 3 {
        if pos >= n {
            return Err(Error::InvalidPacket);
        }
        let fc = data[pos];
        pos += 1;
        vbr = (fc & 0x80) != 0;
        let has_padding = (fc & 0x40) != 0;
        frame_count = (fc & 0x3f) as usize;
        // R5: M >= 1 and total duration <= 120 ms.
        if frame_count == 0 || frame_count * samples_per_frame_48k(config) > 5760 {
            return Err(Error::InvalidPacket);
        }
        if has_padding {
            // Padding length bytes: 255 contributes 254 and continues;
            // the final byte 0..254 contributes itself.
            loop {
                if pos >= n {
                    return Err(Error::InvalidPacket);
                }
                let b = data[pos];
                pos += 1;
                padding_length_bytes += 1;
                if b == 255 {
                    padding_size = padding_size.checked_add(254).ok_or(Error::InvalidPacket)?;
                    // Keep reading: another byte follows.
                    if padding_size > n {
                        return Err(Error::InvalidPacket);
                    }
                } else {
                    padding_size = padding_size
                        .checked_add(b as usize)
                        .ok_or(Error::InvalidPacket)?;
                    break;
                }
            }
            if padding_size > n - pos {
                return Err(Error::InvalidPacket);
            }
        }
    } else {
        frame_count = match code {
            0 => 1,
            1 | 2 => 2,
            _ => unreachable!(),
        };
    }
    let _ = padding_length_bytes;

    let frame_sizes: Vec<usize>;
    let payload_offset: usize;
    let padding_offset: usize;
    let packet_size: usize;

    if !self_delimited {
        match code {
            0 => {
                let size = n - pos;
                if size > MAX_FRAME_BYTES {
                    return Err(Error::InvalidPacket);
                }
                payload_offset = pos;
                frame_sizes = vec![size];
                padding_offset = payload_offset + size;
                packet_size = n;
            }
            1 => {
                let remaining = n - pos;
                if remaining % 2 != 0 {
                    return Err(Error::InvalidPacket);
                }
                let size = remaining / 2;
                if size > MAX_FRAME_BYTES {
                    return Err(Error::InvalidPacket);
                }
                payload_offset = pos;
                frame_sizes = vec![size, size];
                padding_offset = payload_offset + 2 * size;
                packet_size = n;
            }
            2 => {
                let (size1, new_pos) = read_length(data, pos, n)?;
                pos = new_pos;
                let remaining = n - pos;
                if size1 > remaining {
                    return Err(Error::InvalidPacket);
                }
                let size2 = remaining - size1;
                if size1 > MAX_FRAME_BYTES || size2 > MAX_FRAME_BYTES {
                    return Err(Error::InvalidPacket);
                }
                payload_offset = pos;
                frame_sizes = vec![size1, size2];
                padding_offset = payload_offset + size1 + size2;
                packet_size = n;
            }
            3 => {
                // Bytes available for frame data after header and padding.
                let mut avail = n - pos;
                if padding_size > avail {
                    return Err(Error::InvalidPacket);
                }
                avail -= padding_size;
                if vbr {
                    let mut sizes = Vec::with_capacity(frame_count);
                    let mut total = 0usize;
                    for _ in 0..frame_count - 1 {
                        let (sz, new_pos) = read_length(data, pos, n)?;
                        pos = new_pos;
                        // The length just read must not exceed the bytes
                        // then remaining (including padding).
                        let remaining_now = n - pos;
                        if sz > remaining_now {
                            return Err(Error::InvalidPacket);
                        }
                        total += sz;
                        sizes.push(sz);
                    }
                    let remaining_after = n - pos;
                    if padding_size > remaining_after {
                        return Err(Error::InvalidPacket);
                    }
                    let frame_bytes = remaining_after - padding_size;
                    if total > frame_bytes {
                        return Err(Error::InvalidPacket);
                    }
                    let last = frame_bytes - total;
                    for &s in &sizes {
                        if s > MAX_FRAME_BYTES {
                            return Err(Error::InvalidPacket);
                        }
                    }
                    if last > MAX_FRAME_BYTES {
                        return Err(Error::InvalidPacket);
                    }
                    sizes.push(last);
                    payload_offset = pos;
                    frame_sizes = sizes;
                    padding_offset = payload_offset + frame_bytes;
                    packet_size = n;
                } else {
                    if avail % frame_count != 0 {
                        return Err(Error::InvalidPacket);
                    }
                    let size = avail / frame_count;
                    if size > MAX_FRAME_BYTES {
                        return Err(Error::InvalidPacket);
                    }
                    payload_offset = pos;
                    frame_sizes = vec![size; frame_count];
                    padding_offset = payload_offset + avail;
                    packet_size = n;
                }
            }
            _ => unreachable!(),
        }
    } else {
        // Self-delimited framing (section 6).
        match code {
            0 => {
                let (size, new_pos) = read_length(data, pos, n)?;
                pos = new_pos;
                if size > MAX_FRAME_BYTES {
                    return Err(Error::InvalidPacket);
                }
                payload_offset = pos;
                if payload_offset + size + padding_size > n {
                    return Err(Error::InvalidPacket);
                }
                frame_sizes = vec![size];
                padding_offset = payload_offset + size;
                packet_size = padding_offset + padding_size;
            }
            1 => {
                let (size, new_pos) = read_length(data, pos, n)?;
                pos = new_pos;
                if size > MAX_FRAME_BYTES {
                    return Err(Error::InvalidPacket);
                }
                payload_offset = pos;
                if payload_offset + 2 * size + padding_size > n {
                    return Err(Error::InvalidPacket);
                }
                frame_sizes = vec![size, size];
                padding_offset = payload_offset + 2 * size;
                packet_size = padding_offset + padding_size;
            }
            2 => {
                let (size1, new_pos) = read_length(data, pos, n)?;
                pos = new_pos;
                let (size2, new_pos) = read_length(data, pos, n)?;
                pos = new_pos;
                if size1 > MAX_FRAME_BYTES || size2 > MAX_FRAME_BYTES {
                    return Err(Error::InvalidPacket);
                }
                payload_offset = pos;
                if payload_offset + size1 + size2 + padding_size > n {
                    return Err(Error::InvalidPacket);
                }
                frame_sizes = vec![size1, size2];
                padding_offset = payload_offset + size1 + size2;
                packet_size = padding_offset + padding_size;
            }
            3 => {
                if vbr {
                    let mut sizes = Vec::with_capacity(frame_count);
                    let mut total = 0usize;
                    for _ in 0..frame_count - 1 {
                        let (sz, new_pos) = read_length(data, pos, n)?;
                        pos = new_pos;
                        if sz > MAX_FRAME_BYTES {
                            return Err(Error::InvalidPacket);
                        }
                        total += sz;
                        sizes.push(sz);
                    }
                    let (last, new_pos) = read_length(data, pos, n)?;
                    pos = new_pos;
                    if last > MAX_FRAME_BYTES {
                        return Err(Error::InvalidPacket);
                    }
                    total += last;
                    payload_offset = pos;
                    if payload_offset + total + padding_size > n {
                        return Err(Error::InvalidPacket);
                    }
                    sizes.push(last);
                    frame_sizes = sizes;
                    padding_offset = payload_offset + total;
                    packet_size = padding_offset + padding_size;
                } else {
                    let (size, new_pos) = read_length(data, pos, n)?;
                    pos = new_pos;
                    if size > MAX_FRAME_BYTES {
                        return Err(Error::InvalidPacket);
                    }
                    payload_offset = pos;
                    if payload_offset + frame_count * size + padding_size > n {
                        return Err(Error::InvalidPacket);
                    }
                    frame_sizes = vec![size; frame_count];
                    padding_offset = payload_offset + frame_count * size;
                    packet_size = padding_offset + padding_size;
                }
            }
            _ => unreachable!(),
        }
    }

    Ok(PacketInfo {
        toc,
        config,
        stereo,
        code,
        frame_count,
        frame_sizes,
        payload_offset,
        padding_offset,
        padding_size,
        packet_size,
    })
}

impl PacketInfo {
    /// Total duration in samples per channel at 48 kHz.
    pub fn total_samples_48k(&self) -> usize {
        self.frame_count
            .saturating_mul(samples_per_frame_48k(self.config))
    }

    /// Padding bytes of the packet.
    pub fn padding<'a>(&self, data: &'a [u8]) -> &'a [u8] {
        if self.padding_size == 0 {
            return &[];
        }
        let Some(end) = self.padding_offset.checked_add(self.padding_size) else {
            return &[];
        };
        if self.padding_offset > data.len() || end > data.len() {
            return &[];
        }
        &data[self.padding_offset..end]
    }

    /// Frame data slices.
    pub fn frames<'a>(&self, data: &'a [u8]) -> Vec<&'a [u8]> {
        let mut out = Vec::with_capacity(self.frame_sizes.len().min(64));
        let mut off = self.payload_offset;
        for &sz in &self.frame_sizes {
            let Some(end) = off.checked_add(sz) else {
                break;
            };
            if off > data.len() || end > data.len() {
                break;
            }
            out.push(&data[off..end]);
            off = end;
        }
        out
    }
}
