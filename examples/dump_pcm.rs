//! Dump decoded PCM from a Matroska Opus file as raw interleaved i16.
//!
//! Usage: cargo run --example dump_pcm -- file.mka [rate] > out.sw
//!
//! Companion of `tools/opus_ref_pcm.c`; the output can be scored with
//! libopus's `opus_compare`.

use av_format::{buffer::AccReader, demuxer};
use matroska::demuxer::MkvDemuxer;
use opus::OpusDecoder;
use std::fs::File;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: dump_pcm <file.mka> [rate]")?;
    let rate: u32 = args.next().map(|v| v.parse()).transpose()?.unwrap_or(48000);
    let mut ctx = demuxer::Context::new(MkvDemuxer::new(), AccReader::new(File::open(path)?));
    ctx.read_headers()?;
    let channels = ctx
        .info
        .streams
        .first()
        .and_then(|s| s.get_extradata())
        .and_then(|e| e.get(9).copied())
        .unwrap_or(2) as usize;
    let mut dec = OpusDecoder::new(rate, channels)?;
    let mut pcm = vec![0f32; 5760 * channels];
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    loop {
        match ctx.read_event()? {
            demuxer::Event::NewPacket(p) => {
                let n = dec.decode_float(&p.data, &mut pcm, false)?;
                for &v in &pcm[..n * channels] {
                    let q = (v.clamp(-1.0, 1.0) * 32768.0).round() as i16;
                    out.write_all(&q.to_le_bytes())?;
                }
            }
            demuxer::Event::Eof => break,
            _ => {}
        }
    }
    Ok(())
}
