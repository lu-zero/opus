//! Extension container (`docs/spec/extensions.md`).
//!
//! Extensions live in the padding of a code 3 packet.  A malformed extension
//! area never makes the base packet invalid; the extensions found before the
//! error remain valid.

use crate::error::EXTENSIONS_BAD;

/// One extension found in the padding of a packet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Extension {
    /// Frame index the extension applies to.
    pub frame: usize,
    /// Extension id (byte >> 1).
    pub id: u8,
    /// Payload bytes.
    pub payload: Vec<u8>,
}

/// Result of parsing an extension area.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtensionParse {
    /// Extensions found, in bitstream order, up to any error.
    pub extensions: Vec<Extension>,
    /// Error code (currently always `-4`) if the area is malformed.
    pub error: Option<i32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
enum Kind {
    Padding,
    Separator,
    Short,
    Long,
}

#[derive(Clone, Copy, Debug)]
struct GroupEntry {
    kind: Kind,
    id: u8,
    l: bool,
    #[allow(dead_code)]
    inc: u8,
}

struct Parser<'a> {
    data: &'a [u8],
    pos: usize,
    num_frames: usize,
    limit: usize,
    extensions: Vec<Extension>,
}

impl<'a> Parser<'a> {
    fn read_byte(&mut self) -> Result<u8, ()> {
        if self.pos >= self.data.len() {
            return Err(());
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_coded_length(&mut self) -> Result<usize, ()> {
        let mut len: usize = 0;
        loop {
            let b = self.read_byte()? as usize;
            len = len.checked_add(b).ok_or(())?;
            if b != 255 {
                return Ok(len);
            }
            // Protect against absurd lengths running away.
            if len > self.data.len() + 255 {
                return Err(());
            }
        }
    }

    fn read_payload(&mut self, len: usize) -> Result<Vec<u8>, ()> {
        if len > self.data.len() - self.pos {
            return Err(());
        }
        let p = self.data[self.pos..self.pos + len].to_vec();
        self.pos += len;
        Ok(p)
    }

    fn push(&mut self, frame: usize, id: u8, payload: Vec<u8>) {
        if frame < self.limit {
            self.extensions.push(Extension { frame, id, payload });
        }
    }
}

/// Parse an extension area.
///
/// `padding` is the padding bytes returned by the packet parser (without the
/// padding length bytes), `num_frames` is F and `frame_limit` is the optional
/// limit X (defaults to F).
pub fn parse_extensions(
    padding: &[u8],
    num_frames: usize,
    frame_limit: Option<usize>,
) -> ExtensionParse {
    if num_frames > 48 {
        return ExtensionParse {
            extensions: Vec::new(),
            error: Some(EXTENSIONS_BAD),
        };
    }
    let limit = frame_limit.unwrap_or(num_frames).min(num_frames);
    if padding.is_empty() || num_frames == 0 || limit == 0 {
        return ExtensionParse {
            extensions: Vec::new(),
            error: None,
        };
    }
    let mut p = Parser {
        data: padding,
        pos: 0,
        num_frames,
        limit,
        extensions: Vec::new(),
    };
    match parse_area(&mut p) {
        Ok(()) => ExtensionParse {
            extensions: p.extensions,
            error: None,
        },
        Err(()) => ExtensionParse {
            extensions: p.extensions,
            error: Some(EXTENSIONS_BAD),
        },
    }
}

fn parse_area(p: &mut Parser<'_>) -> Result<(), ()> {
    let mut frame: usize = 0;
    let mut seen: Vec<u8> = Vec::new(); // short flags in current frame
    let mut inherited: Vec<u8> = Vec::new(); // flags earlier repeats gave to all later frames
    let mut entries: Vec<GroupEntry> = Vec::new();

    loop {
        if p.pos >= p.data.len() {
            return Ok(());
        }
        let byte = p.read_byte()?;
        let id = byte >> 1;
        let l = (byte & 1) != 0;

        match id {
            0 => {
                // Padding.
                if !l {
                    // This byte and all that follow are ignored.
                    return Ok(());
                }
                // Only this byte; not part of any repeated payload.
            }
            1 => {
                // Separator.
                let inc = if l {
                    let b = p.read_byte()?;
                    b as usize
                } else {
                    1
                };
                if inc == 0 {
                    // Does nothing at all: does not start a new group.
                    continue;
                }
                frame = frame.checked_add(inc).ok_or(())?;
                if frame >= p.num_frames {
                    return Err(());
                }
                if frame >= p.limit {
                    return Ok(());
                }
                seen = inherited.clone();
                entries.clear();
            }
            2 => {
                // Repeat.
                repeat_group(p, frame, l, &entries, &inherited)?;
                inherited = seen.clone();
                entries.clear();
                if !l {
                    // Current frame becomes c + 1.
                    frame += 1;
                    if frame >= p.limit {
                        return Ok(());
                    }
                }
                // With L = 1 the current frame stays c.
            }
            3..=31 => {
                if !l {
                    entries.push(GroupEntry {
                        kind: Kind::Short,
                        id: id as u8,
                        l: false,
                        inc: 0,
                    });
                    if !seen.contains(&(id as u8)) {
                        seen.push(id as u8);
                        p.push(frame, id as u8, Vec::new());
                    }
                } else {
                    let b = p.read_byte()?;
                    entries.push(GroupEntry {
                        kind: Kind::Short,
                        id: id as u8,
                        l: true,
                        inc: 0,
                    });
                    p.push(frame, id as u8, vec![b]);
                }
            }
            _ => {
                // 32..127: long extension.
                if !l {
                    // Payload is all bytes that follow.
                    let payload = p.data[p.pos..].to_vec();
                    p.pos = p.data.len();
                    entries.push(GroupEntry {
                        kind: Kind::Long,
                        id: id as u8,
                        l: false,
                        inc: 0,
                    });
                    p.push(frame, id as u8, payload);
                    return Ok(());
                } else {
                    let len = p.read_coded_length()?;
                    let payload = p.read_payload(len)?;
                    entries.push(GroupEntry {
                        kind: Kind::Long,
                        id: id as u8,
                        l: true,
                        inc: 0,
                    });
                    p.push(frame, id as u8, payload);
                }
            }
        }
    }
}

fn repeat_group(
    p: &mut Parser<'_>,
    frame: usize,
    repeat_l: bool,
    entries: &[GroupEntry],
    inherited: &[u8],
) -> Result<(), ()> {
    // Find the last long extension in the group and the number of short L=1
    // extensions after it (for the open-ended last payload rule).
    let mut last_long_idx: Option<usize> = None;
    for (i, e) in entries.iter().enumerate() {
        if e.kind == Kind::Long {
            last_long_idx = Some(i);
        }
    }
    let trailing_short_l1 = match last_long_idx {
        Some(li) => entries[li + 1..]
            .iter()
            .filter(|e| e.kind == Kind::Short && e.l)
            .count(),
        None => 0,
    };

    for t in (frame + 1)..p.num_frames {
        let mut copy: Vec<u8> = inherited.to_vec();
        for (idx, e) in entries.iter().enumerate() {
            match e.kind {
                Kind::Padding | Kind::Separator => {}
                Kind::Short => {
                    if !e.l {
                        if !copy.contains(&e.id) {
                            copy.push(e.id);
                            p.push(t, e.id, Vec::new());
                        }
                    } else {
                        let b = p.read_byte()?;
                        p.push(t, e.id, vec![b]);
                    }
                }
                Kind::Long => {
                    if !repeat_l && t == p.num_frames - 1 && Some(idx) == last_long_idx {
                        let remaining = p.data.len() - p.pos;
                        if remaining < trailing_short_l1 {
                            return Err(());
                        }
                        let len = remaining - trailing_short_l1;
                        let payload = p.read_payload(len)?;
                        p.push(t, e.id, payload);
                    } else {
                        let len = p.read_coded_length()?;
                        let payload = p.read_payload(len)?;
                        p.push(t, e.id, payload);
                    }
                }
            }
        }
    }
    Ok(())
}
