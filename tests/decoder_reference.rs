//! Decoder behaviour against libopus on a mixed stream: output gain, loss
//! concealment, FEC, reset and mode switches.
//!
//! The reference files were produced from the packets of the official test
//! vectors (tv12 SILK, tv11 CELT, tv05 hybrid) with:
//!
//! ```sh
//! cc -O2 -I ../libopus/include -o /tmp/opus_ref_loss \
//!    tools/opus_ref_loss.c ../libopus/libopus.a -lm
//! /tmp/opus_ref_loss 2 48000 tests/data/loss_fec_gain_ref.pcm \
//!    tests/data/loss_fec_gain.actions 512 < tests/data/loss_fec_gain.packets
//! ```
//!
//! The actions file has one byte per call: 0 = decode, 1 = loss (conceal),
//! 2 = FEC with H = packet duration, 3 = reset, 4 = FEC with H = last
//! duration, 5 = FEC with H = twice the packet duration (capped at 120 ms),
//! 6 = FEC with H = half the packet duration rounded down to 2.5 ms.

use opus::packet::Packet;
use opus::OpusDecoder;
use std::path::PathBuf;

const CHANNELS: usize = 2;
const GAIN: i32 = 512;

fn read_u32(data: &[u8], pos: &mut usize) -> u32 {
    let v = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    v
}

#[test]
fn loss_fec_gain_matches_libopus() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let packets = std::fs::read(dir.join("tests/data/loss_fec_gain.packets")).unwrap();
    let actions = std::fs::read(dir.join("tests/data/loss_fec_gain.actions")).unwrap();
    let reference = std::fs::read(dir.join("tests/data/loss_fec_gain_ref.pcm")).unwrap();

    let mut dec = OpusDecoder::new(48000, CHANNELS).unwrap();
    dec.set_gain(GAIN).unwrap();

    let mut ppos = 0usize;
    let mut rpos = 0usize;
    let mut out = vec![0i16; 5760 * CHANNELS];
    let mut last_samples = 48000 / 50;
    let mut worst = 0i32;
    let mut calls = 0usize;

    for (call, &action) in actions.iter().enumerate() {
        if action == 3 {
            dec.reset();
            assert_eq!(dec.gain(), GAIN, "gain survives reset");
            continue;
        }
        let len = read_u32(&packets, &mut ppos) as usize;
        let packet = &packets[ppos..ppos + len];
        ppos += len;

        let n = match action {
            1 => dec
                .decode_loss(&mut out[..last_samples * CHANNELS])
                .unwrap_or_else(|e| panic!("call {call}: loss failed: {e}")),
            2 | 4 | 5 | 6 => {
                let packet_samples = Packet::parse(packet).unwrap().duration_48k();
                let h = match action {
                    2 => packet_samples,
                    4 => last_samples,
                    5 => (packet_samples * 2).min(5760),
                    _ => {
                        let u = 48000 / 400;
                        (packet_samples / 2) / u * u
                    }
                };
                let n = dec
                    .decode(packet, &mut out[..h * CHANNELS], true)
                    .unwrap_or_else(|e| panic!("call {call}: FEC failed: {e}"));
                last_samples = n;
                n
            }
            _ => {
                let n = dec
                    .decode(packet, &mut out, false)
                    .unwrap_or_else(|e| panic!("call {call}: decode failed: {e}"));
                last_samples = n;
                n
            }
        };

        let ref_samples = read_u32(&reference, &mut rpos) as usize;
        assert_eq!(n, ref_samples, "call {call}: sample count");
        for k in 0..n * CHANNELS {
            let r =
                i16::from_le_bytes([reference[rpos + 2 * k], reference[rpos + 2 * k + 1]]) as i32;
            let e = (out[k] as i32 - r).abs();
            worst = worst.max(e);
        }
        rpos += n * CHANNELS * 2;
        calls += 1;
    }

    assert_eq!(rpos, reference.len(), "all reference data consumed");
    assert_eq!(ppos, packets.len(), "all packets consumed");
    assert!(calls > 20);
    // SILK sections are bit-exact; CELT/hybrid keep the documented float
    // residual (measured worst case is 3 LSB).
    assert!(worst <= 4, "max error {worst} LSB");
}
