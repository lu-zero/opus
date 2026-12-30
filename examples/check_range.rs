//! Print the final range coder state for each packet of a Matroska file.
//!
//! Usage: cargo run --example check_range -- file.mka
//!
//! Compare with the `range` field printed by `tools/opus_ref_decode.c`; a
//! mismatch means the bitstream parse diverged, independent of synthesis.

use av_format::{buffer::AccReader, demuxer};
use matroska::demuxer::MkvDemuxer;
use opus::OpusDecoder;
use std::fs::File;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: check_range <file.mka>")?;
    let mut ctx = demuxer::Context::new(MkvDemuxer::new(), AccReader::new(File::open(path)?));
    ctx.read_headers()?;
    let mut dec = OpusDecoder::new(48000, 2)?;
    let mut pcm = vec![0f32; 5760 * 2];
    let mut index = 0;
    loop {
        match ctx.read_event()? {
            demuxer::Event::NewPacket(p) => {
                match dec.decode_float(&p.data, &mut pcm, false) {
                    Ok(samples) => println!("{index} ok {samples} {:08x}", dec.last_range()),
                    Err(e) => println!("{index} err {e}"),
                }
                index += 1;
            }
            demuxer::Event::Eof => break,
            _ => {}
        }
    }
    Ok(())
}
