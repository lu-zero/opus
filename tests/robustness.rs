//! The decoder must never panic on malformed or corrupted input.
//!
//! Valid packets from the test vectors are mutated (bit flips, truncation,
//! trailing garbage) and decoded; every outcome must be `Ok` or `Err`.

use av_format::{buffer::AccReader, demuxer};
use matroska::demuxer::MkvDemuxer;
use opus::OpusDecoder;
use std::fs::File;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;

fn xorshift(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

fn packets(name: &str) -> Vec<Vec<u8>> {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "assets", name]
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

#[test]
fn mutated_packets_do_not_panic() {
    // Keep the test focused: a few packets of each mode.
    let mut corpus = Vec::new();
    for (name, count) in [
        ("testvector01.mka", 40), // CELT
        ("testvector02.mka", 40), // SILK
        ("testvector05.mka", 40), // hybrid
    ] {
        corpus.extend(packets(name).into_iter().take(count));
    }

    let mut state = 0x1234_5678u32;
    let mut out = vec![0f32; 5760 * 2];
    let mut dec = OpusDecoder::new(48000, 2).unwrap();

    // Silence panic output; failures are reported by the assertion below.
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));

    let mut failures = Vec::new();
    for basis in &corpus {
        for _ in 0..8 {
            let mut data = basis.clone();
            match xorshift(&mut state) % 4 {
                0 => {
                    let flips = 1 + xorshift(&mut state) % 8;
                    for _ in 0..flips {
                        let i = xorshift(&mut state) as usize % data.len();
                        data[i] ^= 1 << (xorshift(&mut state) % 8);
                    }
                }
                1 => {
                    let n = xorshift(&mut state) as usize % (data.len() + 1);
                    data.truncate(n);
                }
                2 => {
                    let extra = xorshift(&mut state) as usize % 16;
                    data.extend((0..extra).map(|_| xorshift(&mut state) as u8));
                }
                _ => {
                    let i = xorshift(&mut state) as usize % data.len();
                    data[i] = xorshift(&mut state) as u8;
                }
            }
            let result = catch_unwind(AssertUnwindSafe(|| {
                let _ = dec.decode_float(&data, &mut out, false);
            }));
            if result.is_err() {
                failures.push(data);
            }
        }
    }

    std::panic::set_hook(previous);
    assert!(
        failures.is_empty(),
        "{} mutated packets panicked, first: {:02x?}",
        failures.len(),
        failures.first()
    );
}
