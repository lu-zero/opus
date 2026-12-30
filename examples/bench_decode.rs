//! Decode throughput of the twelve test vectors.
//!
//! Run with optimizations:
//!   cargo run --release --example bench_decode
//!
//! This is the baseline for the optimization work described in
//! docs/SIMD-PLAN.md: it reports the realtime factor for the whole decoder.

use av_format::{buffer::AccReader, demuxer};
use matroska::demuxer::MkvDemuxer;
use opus::OpusDecoder;
use std::fs::File;
use std::path::PathBuf;
use std::time::Instant;

fn packets(index: u8) -> Vec<Vec<u8>> {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "assets",
        &format!("testvector{index:02}.mka"),
    ]
    .iter()
    .collect();
    let mut ctx =
        demuxer::Context::new(MkvDemuxer::new(), AccReader::new(File::open(path).unwrap()));
    ctx.read_headers().unwrap();
    let mut out = Vec::new();
    loop {
        match ctx.read_event().unwrap() {
            demuxer::Event::NewPacket(p) => out.push(p.data),
            demuxer::Event::Eof => break,
            _ => {}
        }
    }
    out
}

fn main() {
    let mut total_samples = 0usize;
    let mut total_time = 0.0f64;

    for index in 1..=12u8 {
        let packets = packets(index);
        let mut dec = OpusDecoder::new(48000, 2).unwrap();
        let mut pcm = vec![0f32; 5760 * 2];
        let mut samples = 0usize;

        let start = Instant::now();
        for packet in &packets {
            samples += dec.decode_float(packet, &mut pcm, false).unwrap();
        }
        let elapsed = start.elapsed().as_secs_f64();

        let audio_seconds = samples as f64 / 48000.0;
        println!(
            "vector {index:02}: {:5} packets {:8} samples {:7.3} s audio in {:6.3} s = {:6.1}x realtime",
            packets.len(),
            samples,
            audio_seconds,
            elapsed,
            audio_seconds / elapsed
        );
        total_samples += samples;
        total_time += elapsed;
    }

    let audio_seconds = total_samples as f64 / 48000.0;
    println!(
        "total: {total_samples} samples, {audio_seconds:.3} s audio in {total_time:.3} s = {:.1}x realtime",
        audio_seconds / total_time
    );
}
