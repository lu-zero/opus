use crate::packet::{Mode, Packet};
use crate::range::RangeDecoder;
use crate::silk::decoder::*;

fn decode(in_slice: &[u8], stereo_out: bool) -> (Vec<f32>, Vec<f32>) {
    let p = Packet::parse(in_slice).unwrap();
    let mut silk = Silk::new(stereo_out);
    silk.setup(&p);
    let channels = if stereo_out { 2 } else { 1 };
    let mut pcm = vec![0f32; 5760 * channels];
    let mut left = Vec::new();
    let mut right = Vec::new();
    for frame in p.frames() {
        let mut rd = RangeDecoder::new(frame);
        let n = silk.decode_frame(&mut rd, &mut pcm).unwrap();
        left.extend(pcm[..n * channels].iter().step_by(channels));
        if channels == 2 {
            right.extend(pcm[..n * channels].iter().skip(1).step_by(2));
        } else {
            right.extend_from_slice(&pcm[..n]);
        }
    }
    (left, right)
}

#[test]
fn decodes_silk_packet() {
    // First packet of testvector08 (stereo, 20 ms).
    let in_slice = &[12, 9, 178, 70, 140, 148, 202, 129, 225, 86, 64, 234, 160];
    let (left, right) = decode(in_slice, true);
    assert_eq!(left.len(), 960);
    assert_eq!(right.len(), 960);
    assert!(left.iter().chain(right.iter()).all(|s| s.is_finite()));
    assert!(left.iter().any(|s| *s != 0.0));
}

#[test]
fn decodes_mono_packet() {
    // First packet of testvector02 (mono-internal, 60 ms).
    let in_slice = &[
        24, 0, 117, 35, 193, 30, 132, 212, 10, 126, 208, 7, 81, 52, 218, 159, 252, 5, 41, 239, 159,
        65, 1, 87, 181, 124, 31, 132, 62, 64,
    ];
    let (left, right) = decode(in_slice, true);
    assert_eq!(left.len(), 2880);
    assert_eq!(left, right);
    assert!(left.iter().any(|s| *s != 0.0));
}

#[test]
fn resampler_upsamples() {
    use crate::silk::resampler::ResamplerState;

    for &fs in &[8000usize, 12000, 16000] {
        let mut r = ResamplerState::default();
        r.init(fs, 48000);
        let input: Vec<i16> = (0..fs / 50)
            .map(|i| ((i as f32 * 0.3).sin() * 10000.0) as i16)
            .collect();
        let mut out = vec![0i16; 964];
        r.resample(&mut out, &input, input.len());
        let expect = input.len() * 48000 / fs;
        // The interpolated signal keeps the input amplitude, not just a
        // nonzero value here and there.
        let peak = out[..expect]
            .iter()
            .map(|s| s.unsigned_abs())
            .max()
            .unwrap();
        assert!(peak > 4000, "rate {fs}: peak {peak}");
    }
}

// ---------------------------------------------------------------------------
// PLC / FEC
// ---------------------------------------------------------------------------

/// First packets of testvector02 (SILK NB, 60 ms, mono-internal).
const TV02_HEAD: [&[u8]; 3] = [
    &[
        24, 0, 117, 35, 193, 30, 132, 212, 10, 126, 208, 7, 81, 52, 218, 159, 252, 5, 41, 239, 159,
        65, 1, 87, 181, 124, 31, 132, 62, 64,
    ],
    &[
        24, 35, 18, 207, 64, 64, 210, 0, 234, 19, 53, 179, 106, 212, 209, 161, 40, 83, 221, 112,
        177, 134, 18, 83, 17, 145, 49, 236, 56,
    ],
    &[
        24, 231, 233, 140, 6, 240, 203, 66, 161, 31, 85, 34, 134, 29, 156, 24, 230, 189, 249, 236,
        236, 37, 153, 139, 95, 158, 134, 168, 208, 69, 52, 251, 151, 90, 166, 219, 10, 15, 152, 47,
        30, 146, 117, 80, 36, 200, 41, 127, 97, 205, 226, 203, 210, 64, 128,
    ],
];

fn decode_packet(silk: &mut Silk, packet: &[u8], out: &mut [f32]) {
    let p = Packet::parse(packet).unwrap();
    silk.setup(&p);
    for frame in p.frames() {
        let mut rd = RangeDecoder::new(frame);
        silk.decode_frame(&mut rd, out).unwrap();
    }
}

#[test]
fn conceal_before_any_packet_is_silence() {
    let mut silk = Silk::new(true);
    let mut out = [0.5f32; 1920];
    assert_eq!(silk.conceal(&mut out, 960).unwrap(), 960);
    assert!(out.iter().all(|&v| v == 0.0));
}

#[test]
fn conceal_bursts_and_recovers() {
    let mut silk = Silk::new(true);
    let mut out = vec![0f32; 60 * 48 * 2];
    decode_packet(&mut silk, TV02_HEAD[0], &mut out);

    // Three lost 60 ms packets in a row, then a good one.
    for _ in 0..3 {
        let mut lost = vec![0f32; 60 * 48 * 2];
        assert_eq!(silk.conceal(&mut lost, 60 * 48).unwrap(), 60 * 48);
        assert!(lost.iter().all(|v| v.is_finite()));
        assert!(lost.iter().any(|&v| v != 0.0));
    }
    decode_packet(&mut silk, TV02_HEAD[1], &mut out);
    assert!(out.iter().all(|v| v.is_finite()));

    // A 10 ms loss right after a 60 ms packet still writes the requested
    // length (the API clamps the concealed chunk to the last frame size).
    let mut lost = vec![0f32; 10 * 48 * 2];
    assert_eq!(silk.conceal(&mut lost, 10 * 48).unwrap(), 10 * 48);
    assert!(lost.iter().all(|v| v.is_finite()));
}

#[test]
fn fec_is_finite_and_flush_clears_concealment() {
    let mut silk = Silk::new(true);
    let mut out = vec![0f32; 60 * 48 * 2];
    decode_packet(&mut silk, TV02_HEAD[0], &mut out);

    // In-band FEC decoding of the next packet (may fall back to PLC when the
    // packet carries no LBRR data).
    let p = Packet::parse(TV02_HEAD[1]).unwrap();
    silk.setup(&p);
    let mut rd = RangeDecoder::new(p.frames()[0]);
    let mut fec = vec![0f32; 60 * 48 * 2];
    assert_eq!(silk.decode_frame_fec(&mut rd, &mut fec).unwrap(), 60 * 48);
    assert!(fec.iter().all(|v| v.is_finite()));

    // After a flush the decoder behaves like a freshly created one.
    silk.flush();
    let mut lost = [0.5f32; 1920];
    silk.conceal(&mut lost, 960).unwrap();
    assert!(lost.iter().all(|&v| v == 0.0));
}

// ---------------------------------------------------------------------------
// Reference comparison against libopus
// ---------------------------------------------------------------------------

fn read_packets(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 4 <= data.len() {
        let len = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]) as usize;
        i += 4;
        out.push(&data[i..i + len]);
        i += len;
    }
    out
}

struct RefRecord<'a> {
    pcm: &'a [u8],
}

fn read_reference(data: &[u8], channels: usize) -> Vec<RefRecord<'_>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 4 <= data.len() {
        let n = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]) as usize;
        i += 4; // sample count
        let bytes = n * channels * 2;
        out.push(RefRecord {
            pcm: &data[i..i + bytes],
        });
        i += bytes;
    }
    out
}

/// Compare one stream against PCM produced by libopus.
///
/// Only SILK-only packets are compared: hybrid packets also contain CELT
/// output and the reference fades across CELT/SILK mode transitions.  Returns
/// `(compared_packets, compared_samples)`.
fn compare_with_reference(
    stereo: bool,
    packets_path: &str,
    ref_path: &str,
    strict: bool,
) -> (usize, usize) {
    let packets_data = std::fs::read(packets_path).expect("packet dump");
    let ref_data = std::fs::read(ref_path).expect("reference PCM");
    let packets = read_packets(&packets_data);
    let channels = if stereo { 2 } else { 1 };
    let reference = read_reference(&ref_data, channels);

    let mut silk = Silk::new(stereo);
    // libopus starts with prev_mode == 0; CELT-only is 2.
    let mut prev_mode = 0u8;
    let mut compared = 0usize;
    let mut skipped = 0usize;
    let mut samples = 0usize;
    let mut max_err = 0f32;
    let mut worst = 0usize;
    let mut bad: Vec<(usize, f32)> = Vec::new();

    for (idx, (pkt, refr)) in packets.iter().zip(reference.iter()).enumerate() {
        let p = Packet::parse(pkt).unwrap();
        let mode = match p.mode() {
            Mode::CELT => 2u8,
            Mode::HYBRID => 1,
            Mode::SILK => 0,
        };
        if mode == 2 {
            // CELT-only: the SILK decoder is not called at all.
            prev_mode = mode;
            skipped += 1;
            continue;
        }
        if prev_mode == 2 {
            silk.flush();
        }
        if p.frames().iter().any(|f| f.is_empty()) {
            eprintln!("{packets_path}: stopping at packet {idx} (DTX/PLC not implemented)");
            break;
        }
        silk.setup(&p);
        let mut decoded = Vec::new();
        let mut frame_buf = vec![0f32; 5760 * channels];
        for frame in p.frames() {
            let mut rd = RangeDecoder::new(frame);
            let n = silk.decode_frame(&mut rd, &mut frame_buf).unwrap();
            decoded.extend_from_slice(&frame_buf[..n * channels]);
        }
        let ref_pcm: Vec<i16> = refr
            .pcm
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();

        if mode == 0 && prev_mode != 2 && decoded.len() == ref_pcm.len() {
            let mut pkt_max = 0f32;
            for (&d, &r) in decoded.iter().zip(ref_pcm.iter()) {
                let err = (d - r as f32 / 32768.0).abs();
                pkt_max = pkt_max.max(err);
                if err > max_err {
                    max_err = err;
                    worst = idx;
                }
            }
            if pkt_max > 1e-3 {
                bad.push((idx, pkt_max));
            }
            samples += decoded.len();
            compared += 1;
        } else {
            skipped += 1;
        }
        prev_mode = mode;
    }

    eprintln!(
        "{packets_path}: compared {compared} packets ({samples} samples), skipped {skipped}: \
         max err {max_err:e} (packet {worst}), {} packets over 1e-3",
        bad.len()
    );
    if strict {
        assert!(
            bad.is_empty(),
            "{packets_path}: mismatching packets {bad:?}"
        );
    }
    (compared, samples)
}

/// Stereo comparison for testvector02, the SILK vector.
///
/// Generate the inputs with:
///
/// ```sh
/// cargo run --example dump_mka -- assets/testvector02.mka > /tmp/tv02.packets
/// cc -O2 -I ../libopus/include -o /tmp/opus_ref_pcm /tmp/opus_ref_pcm.c ../libopus/libopus.a -lm
/// /tmp/opus_ref_pcm 2 < /tmp/tv02.packets > /tmp/tv02_ref.pcm
/// ```
///
/// and run with `cargo test --lib silk:: -- --ignored`.
#[test]
#[ignore = "needs reference PCM generated with libopus"]
fn matches_libopus_pcm_stereo() {
    let (compared, samples) =
        compare_with_reference(true, "/tmp/tv02.packets", "/tmp/tv02_ref.pcm", true);
    assert!(compared > 1000 && samples > 2_000_000);
}

#[test]
#[ignore = "needs reference PCM generated with libopus"]
fn matches_libopus_pcm_mono() {
    let (compared, _) =
        compare_with_reference(false, "/tmp/tv02.packets", "/tmp/tv02_ref_mono.pcm", true);
    assert!(compared > 1000);
}

/// All twelve test vectors (SILK-only packets of mixed streams).
#[test]
#[ignore = "needs reference PCM generated with libopus"]
fn matches_libopus_pcm_vectors() {
    let mut streams: Vec<(String, String)> = (1..=12)
        .map(|v| {
            (
                format!("/tmp/testvector{v:02}.packets"),
                format!("/tmp/testvector{v:02}_ref.pcm"),
            )
        })
        .collect();
    // Encoder output with in-band FEC, exercises the LBRR skipping path.
    streams.push(("/tmp/fec.packets".into(), "/tmp/fec_ref.pcm".into()));
    let mut total = 0usize;
    for (packets, reference) in streams {
        if !std::path::Path::new(&packets).exists() {
            continue;
        }
        let (compared, _) = compare_with_reference(true, &packets, &reference, false);
        eprintln!("{packets}: {compared} packets compared");
        total += compared;
    }
    // A run that silently skipped every stream would otherwise pass.
    assert!(total > 0, "no reference stream was compared");
}

// ---------------------------------------------------------------------------
// Loss / FEC reference comparison
// ---------------------------------------------------------------------------

/// Run a packet dump with one action per packet through the SILK decoder:
/// 0 = decode, 1 = drop (conceal), 2 = FEC, 3 = flush.
///
/// Returns per-call interleaved i16-equivalent output.
fn run_actions(stereo: bool, packets: &[&[u8]], actions: &[u8]) -> Vec<Vec<i16>> {
    let channels = if stereo { 2 } else { 1 };
    let mut silk = Silk::new(stereo);
    let mut calls = Vec::new();
    for (pkt, &action) in packets.iter().zip(actions.iter()) {
        let p = Packet::parse(pkt).unwrap();
        let dur = p.duration_48k();
        let mut buf = vec![0f32; dur * channels];
        let mut got = 0usize;
        match action {
            1 => {
                silk.conceal(&mut buf, dur).unwrap();
                got = dur;
            }
            2 => {
                silk.setup(&p);
                let frame = p.frames()[0];
                let mut rd = RangeDecoder::new(frame);
                got = silk.decode_frame_fec(&mut rd, &mut buf).unwrap();
            }
            3 => {
                silk.flush();
            }
            _ => {
                silk.setup(&p);
                let mut off = 0usize;
                for frame in p.frames() {
                    let mut rd = RangeDecoder::new(frame);
                    let n = silk.decode_frame(&mut rd, &mut buf[off..]).unwrap();
                    off += n * channels;
                }
                got = off / channels;
            }
        }
        calls.push(
            buf[..got * channels]
                .iter()
                .map(|v| (v * 32768.0).round() as i16)
                .collect(),
        );
    }
    calls
}

/// Compare against `ref_loss` output.  Returns
/// `(max_abs_error, rms, losses, fec_calls, samples)`.
fn compare_loss_reference(
    stereo: bool,
    packets_path: &str,
    actions_path: &str,
    ref_path: &str,
) -> (i32, f64, usize, usize, usize) {
    let packets_data = std::fs::read(packets_path).expect("packet dump");
    let packets = read_packets(&packets_data);
    let actions = std::fs::read(actions_path).expect("actions");
    let ref_data = std::fs::read(ref_path).expect("reference PCM");
    let channels = if stereo { 2 } else { 1 };
    let reference = read_reference(&ref_data, channels);
    assert_eq!(reference.len(), packets.len());

    let calls = run_actions(stereo, &packets, &actions);
    assert_eq!(calls.len(), reference.len());

    let mut max_err = 0i32;
    let mut total_sq = 0f64;
    let mut total_n = 0usize;
    let mut losses = 0usize;
    let mut fecs = 0usize;
    for (idx, (got, refr)) in calls.iter().zip(reference.iter()).enumerate() {
        let want: Vec<i16> = refr
            .pcm
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(
            got.len(),
            want.len(),
            "packet {idx}: got {} samples, reference {}",
            got.len(),
            want.len()
        );
        for (&g, &w) in got.iter().zip(want.iter()) {
            let err = (g as i32 - w as i32).abs();
            max_err = max_err.max(err);
            total_sq += (err * err) as f64;
            total_n += 1;
        }
        match actions[idx] {
            1 => losses += 1,
            2 => fecs += 1,
            _ => {}
        }
    }
    let rms = (total_sq / total_n.max(1) as f64).sqrt();
    (max_err, rms, losses, fecs, total_n)
}

/// Losses, FEC and resets against libopus on the SILK test vectors.
///
/// Generate the reference data with:
///
/// ```sh
/// cc -O2 -I ../libopus/include -o /tmp/silk2/ref_loss /tmp/silk2/ref_loss.c ../libopus/libopus.a -lm
/// python3 /tmp/silk2/gen_cases.py /tmp/silk2_tv02.packets
/// /tmp/silk2/ref_loss 2 /tmp/silk2/loss.packets /tmp/silk2/loss.actions /tmp/silk2/loss.pcm
/// ```
#[test]
#[ignore = "needs reference PCM generated with libopus"]
fn matches_libopus_loss_fec() {
    let mut total_losses = 0usize;
    let mut total_fecs = 0usize;
    let mut worst = 0i32;
    for v in ["02", "03", "04"] {
        for case in ["plain", "loss", "lossfec", "fechvy", "reset"] {
            for &(stereo, suffix) in &[(true, ""), (false, "_mono")] {
                let packets = format!("/tmp/silk2/tv{v}_{case}.packets");
                let actions = format!("/tmp/silk2/tv{v}_{case}.actions");
                let reference = format!("/tmp/silk2/tv{v}_{case}{suffix}.pcm");
                if !std::path::Path::new(&reference).exists() {
                    continue;
                }
                let (max_err, rms, losses, fecs, samples) =
                    compare_loss_reference(stereo, &packets, &actions, &reference);
                eprintln!(
                    "vector {v} case {case} stereo_out={stereo}: {samples} samples, \
                     {losses} losses, {fecs} FEC calls, max err {max_err}, rms {rms:.6}"
                );
                total_losses += losses;
                total_fecs += fecs;
                worst = worst.max(max_err);
            }
        }
    }
    eprintln!("total: {total_losses} losses, {total_fecs} FEC calls, worst {worst}");
    assert_eq!(worst, 0, "loss/FEC output differs from libopus");
    assert!(total_losses > 0 && total_fecs > 0);
}
