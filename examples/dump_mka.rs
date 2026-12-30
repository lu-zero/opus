//! Dump the Opus packets of a Matroska file.
//!
//! Usage: `cargo run --example dump_mka -- file.mka > packets.bin`
//!
//! The output is a sequence of `[u32 little-endian length][payload]` records.
//! Stream information (OpusHead fields) is printed on stderr.

use av_format::{buffer::AccReader, demuxer};
use matroska::demuxer::MkvDemuxer;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: dump_mka <file.mka>")?;
    let file = std::fs::File::open(&path)?;
    let mut ctx = demuxer::Context::new(MkvDemuxer::new(), AccReader::new(file));
    ctx.read_headers()?;

    let stream = ctx.info.streams.first().ok_or("no stream in file")?;
    let extra = stream.get_extradata().unwrap_or(&[]);
    if extra.len() >= 19 && &extra[..8] == b"OpusHead" {
        let pre_skip = u16::from_le_bytes([extra[10], extra[11]]);
        let rate = u32::from_le_bytes([extra[12], extra[13], extra[14], extra[15]]);
        let gain = i16::from_le_bytes([extra[16], extra[17]]);
        eprintln!(
            "OpusHead channels={} pre_skip={} input_rate={} gain={} mapping_family={}",
            extra[9], pre_skip, rate, gain, extra[18]
        );
    } else {
        eprintln!("stream has no OpusHead extradata ({} bytes)", extra.len());
    }

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    loop {
        match ctx.read_event() {
            Ok(demuxer::Event::NewPacket(p)) => {
                out.write_all(&(p.data.len() as u32).to_le_bytes())?;
                out.write_all(&p.data)?;
            }
            Ok(demuxer::Event::Eof) => break,
            Ok(_) => {}
            Err(e) => {
                eprintln!("demux error: {e:?}");
                break;
            }
        }
    }
    Ok(())
}
