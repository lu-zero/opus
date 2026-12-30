//! Opus extension container (the TLV data stored in the padding area).
//!
//! This is a port of the extension iterator in libopus `src/extensions.c`.
//! Extensions live in the Opus padding of a code 3 packet, so decoders that
//! do not understand them simply skip them as padding (RFC 6716).
//!
//! The container is per frame:
//!
//! * an ID byte holds `id = byte >> 1` and `L = byte & 1`;
//! * IDs 0, 1 and 2 are padding, frame separators and "repeat these
//!   extensions";
//! * IDs 3..31 are short extensions (`L` is the payload length, 0 or 1);
//! * IDs 32..127 are long extensions (a lacing length, or "to the end" for
//!   the last one).
//!
//! See `docs/OPUS-EXTENSIONS.md` for the inventory of known IDs.

use crate::error::{Error, Result};
use crate::packet::Packet;

/// One extension payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extension<'a> {
    /// Extension ID (3..=127 for real payloads).
    pub id: u8,
    /// Frame this extension belongs to.
    pub frame: usize,
    /// Extension payload.
    pub data: &'a [u8],
}

/// Iterator over the extensions of a packet.
///
/// Because of the "repeat these extensions" mechanism, extensions are
/// returned in bitstream order, which is not necessarily frame order.
#[derive(Debug, Clone)]
pub struct ExtensionIter<'a> {
    data: &'a [u8],

    repeat_pos: usize,
    curr_pos: usize,
    last_long: Option<usize>,
    src_pos: usize,

    len: i32,
    curr_len: i32,
    repeat_len: i32,
    src_len: i32,
    trailing_short_len: i32,

    curr_short_zeros_seen: u32,
    repeat_short_zeros_seen: u32,
    future_short_zeros_seen: u32,

    nb_frames: usize,
    frame_max: usize,
    curr_frame: usize,
    repeat_frame: usize,
    repeat_l: u8,
}

impl<'a> ExtensionIter<'a> {
    /// Iterate over `data`, the padding area of a packet with `nb_frames`.
    pub fn new(data: &'a [u8], nb_frames: usize) -> Self {
        let len = data.len() as i32;
        ExtensionIter {
            data,
            repeat_pos: 0,
            curr_pos: 0,
            last_long: None,
            src_pos: 0,
            len,
            curr_len: len,
            repeat_len: 0,
            src_len: 0,
            trailing_short_len: 0,
            curr_short_zeros_seen: 0,
            repeat_short_zeros_seen: 0,
            future_short_zeros_seen: 0,
            nb_frames,
            frame_max: nb_frames,
            curr_frame: 0,
            repeat_frame: 0,
            repeat_l: 0,
        }
    }

    /// Stop returning extensions for frames at or after `frame_max`.
    ///
    /// This lets the iterator finish early when later frames are not needed.
    pub fn set_frame_max(&mut self, frame_max: usize) {
        self.frame_max = frame_max.min(self.nb_frames);
    }

    /// Rewind the iterator to the first extension.
    pub fn reset(&mut self) {
        self.repeat_pos = 0;
        self.curr_pos = 0;
        self.last_long = None;
        self.src_pos = 0;
        self.curr_len = self.len;
        self.repeat_len = 0;
        self.src_len = 0;
        self.trailing_short_len = 0;
        self.curr_short_zeros_seen = 0;
        self.repeat_short_zeros_seen = 0;
        self.future_short_zeros_seen = 0;
        self.curr_frame = 0;
        self.repeat_frame = 0;
        self.repeat_l = 0;
    }

    /// Return the next extension, if any.
    pub fn next_ext(&mut self) -> Result<Option<Extension<'a>>> {
        if self.curr_len < 0 {
            return Err(Error::InvalidPacket);
        }
        if self.repeat_frame > 0 {
            if let Some(ext) = self.next_repeat()? {
                return Ok(Some(ext));
            }
        }
        if self.curr_frame >= self.frame_max {
            return Ok(None);
        }
        while self.curr_len > 0 {
            let curr_data0 = self.curr_pos;
            let id_byte = self.data[curr_data0];
            let id = (id_byte >> 1) as i32;
            let l = (id_byte & 1) as i32;
            let mut header_size = 0i32;
            self.curr_len = skip_extension(
                self.data,
                &mut self.curr_pos,
                self.curr_len,
                &mut header_size,
            );
            if self.curr_len < 0 {
                return Err(Error::InvalidPacket);
            }
            debug_assert_eq!(self.curr_pos, self.len as usize - self.curr_len as usize);

            if id == 1 {
                if l == 0 {
                    self.curr_frame += 1;
                } else {
                    let increment = self.data[curr_data0 + 1];
                    if increment == 0 {
                        continue;
                    }
                    self.curr_frame += increment as usize;
                }
                if self.curr_frame >= self.nb_frames {
                    self.curr_len = -1;
                    return Err(Error::InvalidPacket);
                }
                if self.curr_frame >= self.frame_max {
                    self.curr_len = 0;
                }
                self.repeat_pos = self.curr_pos;
                self.last_long = None;
                self.curr_short_zeros_seen = self.future_short_zeros_seen;
            } else if id == 2 {
                self.repeat_l = l as u8;
                self.repeat_frame = self.curr_frame + 1;
                self.repeat_len = (curr_data0 - self.repeat_pos) as i32;
                self.src_pos = self.repeat_pos;
                self.src_len = self.repeat_len;
                self.repeat_short_zeros_seen = self.future_short_zeros_seen;
                if let Some(ext) = self.next_repeat()? {
                    return Ok(Some(ext));
                }
            } else if id > 2 {
                // Track the last long extension, needed to fix the L flag when
                // repeating with L == 0.
                if id >= 32 {
                    self.last_long = Some(self.curr_pos);
                    self.trailing_short_len = 0;
                } else if l == 0 {
                    // Ignore duplicate zero-length short extensions per frame.
                    let flag = 1u32 << id;
                    if self.curr_short_zeros_seen & flag != 0 {
                        continue;
                    }
                    self.curr_short_zeros_seen |= flag;
                } else {
                    self.trailing_short_len += l;
                }
                return Ok(Some(Extension {
                    id: id as u8,
                    frame: self.curr_frame,
                    data: &self.data[curr_data0 + header_size as usize..self.curr_pos],
                }));
            }
        }
        Ok(None)
    }

    /// Return the next extension with the given ID.
    pub fn find(&mut self, id: u8) -> Result<Option<Extension<'a>>> {
        while let Some(ext) = self.next_ext()? {
            if ext.id == id {
                return Ok(Some(ext));
            }
        }
        Ok(None)
    }

    fn next_repeat(&mut self) -> Result<Option<Extension<'a>>> {
        debug_assert!(self.repeat_frame > 0);
        while self.repeat_frame < self.nb_frames {
            while self.src_len > 0 {
                let mut header_size = 0i32;
                let mut repeat_id_byte = self.data[self.src_pos];
                self.src_len =
                    skip_extension(self.data, &mut self.src_pos, self.src_len, &mut header_size);
                debug_assert!(self.src_len >= 0);

                // Never repeat padding or zero-increment frame separators.
                if repeat_id_byte <= 3 {
                    continue;
                }
                if repeat_id_byte < 63 && repeat_id_byte & 1 == 0 {
                    let flag = 1u32 << (repeat_id_byte >> 1);
                    if self.repeat_short_zeros_seen & flag != 0 {
                        continue;
                    }
                    self.repeat_short_zeros_seen |= flag;
                }
                // With L == 0, the last repeated long extension has no length
                // prefix.
                if self.repeat_l == 0
                    && self.repeat_frame + 1 >= self.nb_frames
                    && Some(self.src_pos) == self.last_long
                {
                    repeat_id_byte &= !1;
                }

                let curr_data0 = self.curr_pos;
                self.curr_len = skip_extension_payload(
                    self.data,
                    &mut self.curr_pos,
                    self.curr_len,
                    &mut header_size,
                    repeat_id_byte,
                    self.trailing_short_len,
                );
                if self.curr_len < 0 {
                    return Err(Error::InvalidPacket);
                }
                debug_assert_eq!(self.curr_pos, self.len as usize - self.curr_len as usize);

                if self.repeat_frame >= self.frame_max {
                    continue;
                }
                return Ok(Some(Extension {
                    id: repeat_id_byte >> 1,
                    frame: self.repeat_frame,
                    data: &self.data[curr_data0 + header_size as usize..self.curr_pos],
                }));
            }
            self.src_pos = self.repeat_pos;
            self.src_len = self.repeat_len;
            self.repeat_short_zeros_seen = self.future_short_zeros_seen;
            self.repeat_frame += 1;
        }
        self.repeat_pos = self.curr_pos;
        self.last_long = None;
        // If L == 0, advance the frame number to handle data not consumed by
        // an L == 0 long extension.
        if self.repeat_l == 0 {
            self.curr_frame += 1;
            if self.curr_frame >= self.frame_max {
                self.curr_len = 0;
            }
        }
        self.repeat_frame = 0;
        self.future_short_zeros_seen = self.curr_short_zeros_seen;
        Ok(None)
    }
}

impl Packet<'_> {
    /// Iterate over the extensions stored in this packet's padding area.
    pub fn extensions(&self) -> ExtensionIter<'_> {
        ExtensionIter::new(self.padding_data(), self.len())
    }
}

/// Skip one extension (ID byte plus payload).
fn skip_extension(data: &[u8], pos: &mut usize, mut len: i32, header_size: &mut i32) -> i32 {
    if len == 0 {
        *header_size = 0;
        return 0;
    }
    if len < 1 {
        return -1;
    }
    let id_byte = data[*pos];
    *pos += 1;
    len -= 1;
    len = skip_extension_payload(data, pos, len, header_size, id_byte, 0);
    if len >= 0 {
        *header_size += 1;
    }
    len
}

/// Skip the payload of one extension (the ID byte is already consumed).
fn skip_extension_payload(
    data: &[u8],
    pos: &mut usize,
    mut len: i32,
    header_size: &mut i32,
    id_byte: u8,
    trailing_short_len: i32,
) -> i32 {
    let id = (id_byte >> 1) as i32;
    let l = (id_byte & 1) as i32;
    *header_size = 0;

    if (id == 0 && l == 1) || id == 2 {
        // Nothing to skip.
    } else if id > 0 && id < 32 {
        if len < l {
            return -1;
        }
        *pos += l as usize;
        len -= l;
    } else if l == 0 {
        // The last long extension: payload runs to the end of the area.
        if len < trailing_short_len {
            return -1;
        }
        *pos += (len - trailing_short_len) as usize;
        len = trailing_short_len;
    } else {
        // Long extension: lacing length followed by the payload.
        let mut bytes = 0i32;
        loop {
            if len < 1 {
                return -1;
            }
            let lacing = data[*pos] as i32;
            *pos += 1;
            bytes += lacing;
            *header_size += 1;
            len -= lacing + 1;
            if lacing != 255 {
                break;
            }
        }
        if len < 0 {
            return -1;
        }
        *pos += bytes as usize;
    }
    len
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(padding: &[u8], frames: usize) -> Result<Vec<Extension<'_>>> {
        let mut iter = ExtensionIter::new(padding, frames);
        let mut out = Vec::new();
        while let Some(ext) = iter.next_ext()? {
            out.push(ext);
        }
        Ok(out)
    }

    #[test]
    fn empty_padding_has_no_extensions() {
        assert_eq!(collect(&[], 1).unwrap(), vec![]);
    }

    #[test]
    fn short_extension() {
        // id 3, L = 1, one payload byte.
        let exts = collect(&[3 << 1 | 1, 0xaa], 1).unwrap();
        assert_eq!(
            exts,
            vec![Extension {
                id: 3,
                frame: 0,
                data: &[0xaa]
            }]
        );

        // id 3, L = 0: zero length payload.
        let exts = collect(&[3 << 1], 1).unwrap();
        assert_eq!(exts[0].data, &[]);
    }

    #[test]
    fn long_extension_with_lacing() {
        // id 32, L = 1, lacing length 2, payload.
        let exts = collect(&[32 << 1 | 1, 2, 0xaa, 0xbb], 1).unwrap();
        assert_eq!(exts.len(), 1);
        assert_eq!(exts[0].id, 32);
        assert_eq!(exts[0].data, &[0xaa, 0xbb]);
    }

    #[test]
    fn frame_separators() {
        // Frame 0: id 3. Separator. Frame 1: id 4.
        let exts = collect(&[3 << 1 | 1, 0xaa, 1 << 1, 4 << 1 | 1, 0xbb], 2).unwrap();
        assert_eq!(exts.len(), 2);
        assert_eq!((exts[0].frame, exts[0].id), (0, 3));
        assert_eq!((exts[1].frame, exts[1].id), (1, 4));

        // Explicit frame increment of 1 is the same as a separator.
        let exts = collect(&[3 << 1 | 1, 0xaa, 1 << 1 | 1, 1, 4 << 1 | 1, 0xbb], 2).unwrap();
        assert_eq!(exts[1].frame, 1);

        // Increment past the last frame is invalid.
        assert_eq!(
            collect(&[1 << 1 | 1, 2], 2).unwrap_err(),
            Error::InvalidPacket
        );
    }

    #[test]
    fn repeat_extensions() {
        // Frame 0: id 3 with payload. Repeat. Payload is re-sent without the
        // ID byte for frame 1.
        let exts = collect(&[3 << 1 | 1, 0xaa, 2 << 1, 0xbb], 2).unwrap();
        assert_eq!(exts.len(), 2);
        assert_eq!(
            (exts[0].frame, exts[0].id, exts[0].data),
            (0, 3, &[0xaa][..])
        );
        assert_eq!(
            (exts[1].frame, exts[1].id, exts[1].data),
            (1, 3, &[0xbb][..])
        );
    }

    #[test]
    fn duplicate_zero_length_short_extensions_are_ignored() {
        let exts = collect(&[3 << 1, 3 << 1, 4 << 1], 1).unwrap();
        assert_eq!(exts.iter().map(|e| e.id).collect::<Vec<_>>(), [3, 4]);
    }

    #[test]
    fn malformed_padding_is_rejected() {
        // Long extension whose lacing claims more bytes than available.
        assert_eq!(
            collect(&[32 << 1 | 1, 5, 0xaa], 1).unwrap_err(),
            Error::InvalidPacket
        );
        // Missing lacing byte.
        assert_eq!(
            collect(&[32 << 1 | 1], 1).unwrap_err(),
            Error::InvalidPacket
        );
    }

    #[test]
    fn frame_max_stops_early() {
        let padding = [3 << 1 | 1, 0xaa, 1 << 1, 4 << 1 | 1, 0xbb];
        let mut iter = ExtensionIter::new(&padding, 2);
        iter.set_frame_max(1);
        assert_eq!(iter.next_ext().unwrap().unwrap().frame, 0);
        assert_eq!(iter.next_ext().unwrap(), None);
    }

    #[test]
    fn packet_integration() {
        // Code 3 packet with one frame and 2 padding bytes: an extension
        // (id 3, one payload byte) plus the padding terminator.
        let packet = Packet::parse(&[0x03, 0x41, 2, 3 << 1 | 1, 0xaa]).unwrap();
        assert_eq!(packet.padding(), 2);
        let mut iter = packet.extensions();
        let ext = iter.next_ext().unwrap().unwrap();
        assert_eq!((ext.id, ext.frame, ext.data), (3, 0, &[0xaa][..]));
        assert_eq!(iter.next_ext().unwrap(), None);
    }
}
