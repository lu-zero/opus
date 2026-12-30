//! Benchmark the decoder on a length-prefixed packet file.
//!
//! Usage: bench_packets <packets.bin> [label] [channels]
//!
//! The packet file format is `[u32 LE length][Opus packet]`, as produced by
//! `examples/dump_mka.rs`.  This mirrors `tools/opus_ref_bench.c` so the Rust
//! and libopus numbers can be compared on the same machine and input.

use opus::OpusDecoder;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: bench_packets <packets.bin> [label] [channels]")?;
    let label = args.next().unwrap_or_else(|| "stream".to_string());
    let channels: usize = args.next().map(|v| v.parse()).transpose()?.unwrap_or(2);

    let data = std::fs::read(path)?;
    let mut packets = Vec::new();
    let mut pos = 0;
    while pos + 4 <= data.len() {
        let len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        packets.push(&data[pos..pos + len]);
        pos += len;
    }

    let mut dec = OpusDecoder::new(48000, channels)?;
    let mut pcm = vec![0f32; 5760 * channels];
    let mut samples = 0usize;

    let start = Instant::now();
    for packet in &packets {
        samples += dec.decode_float(packet, &mut pcm, false)?;
    }
    let elapsed = start.elapsed().as_secs_f64();

    println!(
        "{label:<8} packets {:5} samples {:8} audio {:7.3} s decode {:6.3} s = {:6.1}x realtime",
        packets.len(),
        samples,
        samples as f64 / 48000.0,
        elapsed,
        (samples as f64 / 48000.0) / elapsed
    );
    Ok(())
}
