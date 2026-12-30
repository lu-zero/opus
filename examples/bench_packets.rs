//! Benchmark harness for length-prefixed Opus packet streams.
//!
//! Usage: `bench_packets <packet-file> [label]`
//!
//! Each record in the packet file is `[u32 little-endian length][packet]`.
//! Packets are decoded consecutively at 48 kHz stereo float into a 5760*2
//! sample buffer, mirroring the C benchmark used for libopus.

use std::time::Instant;

use av_opus::OpusDecoder;

fn read_packets(path: &str) -> std::io::Result<Vec<Vec<u8>>> {
    let data = std::fs::read(path)?;
    let mut packets = Vec::new();
    let mut p = 0usize;
    while p + 4 <= data.len() {
        let len = u32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]) as usize;
        p += 4;
        if p + len > data.len() {
            break;
        }
        packets.push(data[p..p + len].to_vec());
        p += len;
    }
    Ok(packets)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: bench_packets <packet-file> [label]");
        std::process::exit(2);
    }
    let path = &args[1];
    let label = if args.len() >= 3 {
        args[2].clone()
    } else {
        std::path::Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("packets")
            .to_string()
    };
    let packets = read_packets(path).expect("read packet file");
    let mut decoder = OpusDecoder::new(48000, 2).expect("create decoder");
    let mut out = vec![0.0f32; 5760 * 2];
    let hash_output = std::env::var_os("OPUS_BENCH_HASH").is_some();
    let mut hash: u64 = 0xcbf29ce484222325;
    let start = Instant::now();
    let mut samples = 0usize;
    for packet in &packets {
        let n = decoder
            .decode_float(packet, &mut out, false)
            .expect("decode packet");
        if hash_output {
            for &v in &out[..n * 2] {
                hash ^= v.to_bits() as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
        }
        samples += n;
    }
    let decode_s = start.elapsed().as_secs_f64();
    let audio_s = samples as f64 / 48000.0;
    let realtime = if decode_s > 0.0 {
        audio_s / decode_s
    } else {
        0.0
    };
    println!(
        "{} packets {} samples {} audio {:.3} s decode {:.3} s = {:.1}x realtime",
        label,
        packets.len(),
        samples,
        audio_s,
        decode_s,
        realtime
    );
    if hash_output {
        println!("hash {hash:016x}");
    }
}
