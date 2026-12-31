use av_opus::celt::{pvq, CeltDecoder};
use av_opus::{parse_extensions, parse_packet, RangeDecoder};

fn records(path: &str) -> Vec<Vec<u8>> {
    let data = std::fs::read(path).unwrap();
    let mut out = Vec::new();
    let mut at = 0;
    while at < data.len() {
        assert!(at + 4 <= data.len());
        let n = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        assert!(at + n <= data.len());
        out.push(data[at..at + n].to_vec());
        at += n;
    }
    out
}

fn end_band(config: u8) -> usize {
    match config {
        16..=19 => 13,
        20..=23 => 17,
        24..=27 => 19,
        28..=31 => 21,
        _ => panic!("not a CELT config: {config}"),
    }
}

fn enumerate_pvq(n: usize, k: usize) -> Vec<Vec<i32>> {
    fn rec(n: usize, k: usize, prefix: &mut Vec<i32>, out: &mut Vec<Vec<i32>>) {
        if n == 0 {
            if k == 0 {
                out.push(prefix.clone());
            }
            return;
        }
        for negative in [false, true] {
            let first = if negative { 1 } else { 0 };
            for m in (first..=k).rev() {
                prefix.push(if negative { -(m as i32) } else { m as i32 });
                rec(n - 1, k - m, prefix, out);
                prefix.pop();
            }
        }
    }
    let mut out = Vec::new();
    rec(n, k, &mut Vec::new(), &mut out);
    out
}

#[test]
fn pvq_worked_cases_and_integer_helpers() {
    assert_eq!(pvq::vector_count(2, 2), 8);
    assert_eq!(pvq::vector_count(3, 2), 18);
    assert_eq!(pvq::vector_count(4, 3), 88);
    assert_eq!(pvq::vector_count(8, 4), 2816);
    let expected = [
        [2, 0],
        [1, 1],
        [1, -1],
        [0, 2],
        [0, -2],
        [-2, 0],
        [-1, 1],
        [-1, -1],
    ];
    for (index, want) in expected.iter().enumerate() {
        assert_eq!(
            pvq::unrank_vector(index as u128, 2, 2),
            *want,
            "index {index}"
        );
    }
    for (n, k) in [(3usize, 2usize), (4, 3), (3, 3)] {
        let all = enumerate_pvq(n, k);
        assert_eq!(all.len(), pvq::vector_count(n, k) as usize);
        for (index, want) in all.iter().enumerate() {
            assert_eq!(
                &pvq::unrank_vector(index as u128, n, k),
                want,
                "N={n} K={k} index={index}"
            );
        }
    }
    assert_eq!(pvq::integer_cosine(8192), 23171);
    assert_eq!(pvq::integer_log_ratio(1234, 1234), 0);
    let w = pvq::window();
    for n in 0..120 {
        assert!((w[n] * w[n] + w[119 - n] * w[119 - n] - 1.0).abs() < 2e-6);
    }
}

fn laplace_frequencies(f0: u32, decay: u32) -> Vec<u32> {
    let mut frequencies = vec![f0];
    let mut left = 32768 - f0;
    let mut w = (((32768 - 32 - f0) as u64 * (16384 - decay) as u64) >> 15) as u32;
    let mut k = 1u32;
    while left > 0 {
        for _ in 0..2 {
            if left == 0 {
                break;
            }
            let f = (w + 1).min(left);
            frequencies.push(f);
            left -= f;
        }
        w = ((2 * w as u64 * decay as u64) >> 15) as u32;
        k += 1;
        if k > 100000 {
            break;
        }
    }
    frequencies
}

#[test]
fn laplace_matches_explicit_frequency_intervals() {
    let data: Vec<u8> = (0..256).map(|i| (i * 73 + 19) as u8).collect();
    for lm in 0..4 {
        for intra in 0..2 {
            for band in 0..21 {
                let f0 = av_opus::celt::tables::ENERGY_MODEL[lm][intra][2 * band] as u32 * 128;
                let decay =
                    av_opus::celt::tables::ENERGY_MODEL[lm][intra][2 * band + 1] as u32 * 64;
                let frequencies = laplace_frequencies(f0, decay);
                assert_eq!(frequencies.iter().sum::<u32>(), 32768);
                let mut a = RangeDecoder::new(&data);
                let mut b = RangeDecoder::new(&data);
                for _ in 0..20 {
                    let x = a.decode_laplace(f0, decay);
                    let y = b.decode_symbol(&frequencies) as i32;
                    let signed = if y == 0 {
                        0
                    } else if y % 2 == 1 {
                        -((y as i32 + 1) / 2)
                    } else {
                        y / 2
                    };
                    assert_eq!(x, signed, "f0={f0} decay={decay}");
                    assert_eq!(a.final_range(), b.final_range());
                    assert_eq!(a.value(), b.value());
                }
            }
        }
    }
}

#[test]
fn raw_bits_match_independent_reader() {
    for len in [1usize, 2, 7, 64] {
        let data: Vec<u8> = (0..len).map(|i| (i * 73 + 19) as u8).collect();
        let mut rd = RangeDecoder::new(&data);
        let mut bitpos = 0usize;
        for n in [1u32, 7, 3, 8, 25, 2, 11, 4, 16, 5] {
            let mut want = 0u32;
            for j in 0..n {
                let index = len as isize - 1 - (bitpos / 8) as isize;
                let byte = if index < 0 { 0 } else { data[index as usize] };
                want |= (((byte >> (bitpos % 8)) & 1) as u32) << j;
                bitpos += 1;
            }
            assert_eq!(rd.bits(n), want, "len={len} n={n}");
        }
    }
}

#[test]
fn large_uniform_symbols_match_general_decoder() {
    let data: Vec<u8> = (0..128).map(|i| (i * 97 + 13) as u8).collect();
    for ft in [257u32, 1000, 4608, 96_376_832, 1_229_360, u32::MAX] {
        let mut a = RangeDecoder::new(&data);
        let mut b = RangeDecoder::new(&data);
        let m = ft - 1;
        let bits = 32 - m.leading_zeros();
        let got = a.decode_uint(ft);
        let want = if bits <= 8 {
            b.decode_symbol(&vec![1; ft as usize])
        } else {
            let r = bits - 8;
            let high = (m >> r) + 1;
            let h = b.decode_symbol(&vec![1; high as usize]);
            let low = b.bits(r);
            let value = (h << r) | low;
            if value > m {
                m
            } else {
                value
            }
        };
        assert_eq!(got, want, "ft={ft}");
        assert_eq!(a.final_range(), b.final_range(), "ft={ft}");
        assert_eq!(a.value(), b.value(), "ft={ft}");
    }
}

fn check_celt_vector(vector: &str) {
    let packets = records(&format!("tests/data/packets/tv{vector}.bin"));
    let text = std::fs::read_to_string(format!("tests/data/testvector{vector}.ref")).unwrap();
    let expected: Vec<u32> = text
        .lines()
        .filter(|line| line.starts_with("pkt "))
        .map(|line| u32::from_str_radix(&line.split("range ").nth(1).unwrap()[..8], 16).unwrap())
        .collect();
    assert_eq!(packets.len(), expected.len());
    let mut decoder = CeltDecoder::new();
    for (packet_index, packet) in packets.iter().enumerate() {
        let info = parse_packet(packet, false).unwrap();
        let frames = info.frames(packet);
        let config = info.config;
        let lm = (config & 3) as usize;
        let frame_size = 120usize << lm;
        let channels = if info.stereo { 2 } else { 1 };
        let mut last_range = 0;
        for (frame_index, frame) in frames.iter().enumerate() {
            let mut rd = RangeDecoder::new(frame);
            let mut out = vec![0.0; frame_size * 2];
            decoder
                .decode(
                    &mut rd,
                    frame.len(),
                    frame_size,
                    0,
                    end_band(config),
                    channels,
                    2,
                    48000,
                    &mut out,
                    None,
                )
                .unwrap_or_else(|e| panic!("decode error vector {vector} packet {packet_index} frame {frame_index}: {e}"));
            last_range = rd.final_range();
        }
        assert_eq!(
            last_range, expected[packet_index],
            "vector {vector} packet {packet_index}"
        );
        assert_eq!(
            decoder.final_range(),
            expected[packet_index],
            "stored range vector {vector} packet {packet_index}"
        );
    }
}

#[test]
fn celt_vector_final_ranges() {
    for vector in ["01", "07", "11"] {
        check_celt_vector(vector);
    }
}

#[test]
fn qext_short_pcm() {
    let packets = records("tests/data/qext_short.packets");
    let pcm_data = std::fs::read("tests/data/qext_short_ref.pcm").unwrap();
    let mut references = Vec::new();
    let mut at = 0;
    while at < pcm_data.len() {
        let n = u32::from_le_bytes(pcm_data[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        let mut samples = Vec::with_capacity(n);
        for _ in 0..n {
            samples.push(i16::from_le_bytes(pcm_data[at..at + 2].try_into().unwrap()));
            at += 2;
        }
        references.push(samples);
    }
    assert_eq!(packets.len(), references.len());
    let mut decoder = CeltDecoder::new();
    let mut clip_memory = [0.0f32];
    for (index, packet) in packets.iter().enumerate() {
        let info = parse_packet(packet, false).unwrap();
        let extensions = parse_extensions(info.padding(packet), info.frame_count, None);
        let payload = extensions
            .extensions
            .iter()
            .find(|e| e.frame == 0 && e.id == 124)
            .map(|e| e.payload.clone());
        let frame = info.frames(packet)[0];
        let mut rd = RangeDecoder::new(frame);
        let mut out = vec![0.0; 120];
        decoder
            .decode(
                &mut rd,
                frame.len(),
                120,
                0,
                21,
                1,
                1,
                48000,
                &mut out,
                payload.as_deref(),
            )
            .unwrap_or_else(|e| panic!("QEXT decode packet {index}: {e}"));
        av_opus::softclip::soft_clip(&mut out, 1, 120, &mut clip_memory);
        for (sample, (&got, &want)) in out.iter().zip(&references[index]).enumerate() {
            let got = av_opus::softclip::float_to_i16(got) as i32;
            let want = want as i32;
            assert!(
                (got - want).abs() <= 1,
                "QEXT packet {index} sample {sample}: got {got}, want {want}"
            );
        }
    }
}

#[test]
fn plc_reset_and_post_frame_concealment() {
    let mut decoder = CeltDecoder::new();
    for _ in 0..2 {
        let mut out = vec![1.0; 120];
        let added = decoder.conceal(120, 0, 21, 1, 1, 48000, &mut out).unwrap();
        assert_eq!(added, 120);
        assert!(out.iter().all(|&v| v == 1.0));
    }

    let packets = records("tests/data/packets/tv07.bin");
    let packet = &packets[0];
    let info = parse_packet(packet, false).unwrap();
    let frame = info.frames(packet)[0];
    let mut rd = RangeDecoder::new(frame);
    let mut out = vec![0.0; 960 * 2];
    decoder
        .decode(
            &mut rd,
            frame.len(),
            960,
            0,
            21,
            1,
            2,
            48000,
            &mut out,
            None,
        )
        .unwrap();

    let mut concealed = vec![0.0; 120 * 2];
    let added = decoder
        .conceal(120, 0, 21, 1, 2, 48000, &mut concealed)
        .unwrap();
    assert_eq!(added, 120);
    assert!(concealed.iter().all(|v| v.is_finite()));

    let mut long_loss = vec![0.0; 4800 * 2];
    let added = decoder
        .conceal(4800, 0, 21, 1, 2, 48000, &mut long_loss)
        .unwrap();
    assert_eq!(added, 4800);
    assert!(long_loss.iter().all(|v| v.is_finite()));
}

#[test]
fn qext_one_byte_payload_is_accepted() {
    let packets = records("tests/data/qext_short.packets");
    let packet = &packets[0];
    let info = parse_packet(packet, false).unwrap();
    let frame = info.frames(packet)[0];
    let mut rd = RangeDecoder::new(frame);
    let mut decoder = CeltDecoder::new();
    let mut out = vec![0.0; 120];
    let added = decoder
        .decode(
            &mut rd,
            frame.len(),
            120,
            0,
            21,
            1,
            1,
            48000,
            &mut out,
            Some(&[0x55]),
        )
        .unwrap();
    assert_eq!(added, 120);
}

#[test]
fn pvq_single_pulse_order() {
    for n in 1..=8usize {
        let all = enumerate_pvq(n, 1);
        assert_eq!(all.len(), pvq::vector_count(n, 1) as usize);
        for (index, want) in all.iter().enumerate() {
            assert_eq!(&pvq::unrank_vector(index as u128, n, 1), want);
        }
    }
}
