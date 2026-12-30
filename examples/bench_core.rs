//! Micro-benchmarks for the core bitstream layers.
//!
//! Run with optimizations:
//!   cargo run --release --example bench_core
//!
//! These are the hot paths that every decoded frame goes through, and the
//! baseline for later SIMD/architecture work.

use std::hint::black_box;
use std::time::Instant;

use opus::packet::Packet;
use opus::range::{ICDFContext, RangeDecoder};

fn xorshift(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

fn make_packets(count: usize) -> Vec<Vec<u8>> {
    let mut state = 0x5eedu32;
    (0..count)
        .map(|i| {
            let len = 40 + (xorshift(&mut state) % 900) as usize;
            let mut p = vec![0u8; len];
            for b in p.iter_mut() {
                *b = xorshift(&mut state) as u8;
            }
            // Valid CELT 20 ms TOC and a single frame.
            p[0] = (28 << 3) | ((i as u8 & 1) << 2);
            p
        })
        .collect()
}

const ICDF: ICDFContext = ICDFContext {
    total: 4,
    dist: &[2, 3, 4],
};

fn main() {
    let packets = make_packets(4096);

    let start = Instant::now();
    let mut frames = 0usize;
    let mut bytes = 0usize;
    for _ in 0..64 {
        for p in &packets {
            match Packet::parse(black_box(p)) {
                Ok(pkt) => {
                    frames += pkt.len();
                    bytes += p.len();
                }
                Err(_) => {}
            }
        }
    }
    let elapsed = start.elapsed();
    println!(
        "packet parse: {:.2} ns/packet, {:.1} MiB/s ({} frames)",
        elapsed.as_nanos() as f64 / (packets.len() * 64) as f64,
        bytes as f64 / elapsed.as_secs_f64() / (1024.0 * 1024.0),
        frames
    );

    // Range decoder: a fixed mix of symbol decodes over random data.
    let data: Vec<u8> = (0..200_000).map(|_| xorshift(&mut 0x1234) as u8).collect();
    let start = Instant::now();
    let mut sum = 0u32;
    for _ in 0..64 {
        let mut dec = RangeDecoder::new(black_box(&data));
        for _ in 0..2000 {
            sum = sum.wrapping_add(dec.decode(256));
            dec.update(dec.range() / 2, dec.range() / 2 + 1, 256);
            let _ = dec.decode_icdf(&ICDF);
            let _ = dec.decode_bits(7);
            if dec.available() == 0 {
                break;
            }
        }
    }
    let elapsed = start.elapsed();
    println!(
        "range decode: {:.1} ns/symbol-mix, checksum {}",
        elapsed.as_nanos() as f64 / (64.0 * 2000.0),
        black_box(sum)
    );
}
