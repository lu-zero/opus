use av_opus::{multistream::OpusHead, Error, MultistreamDecoder, OpusDecoder, ProjectionDecoder};

fn make_opus_head(family: u8, channels: u8, table: &[u8], matrix: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(b"OpusHead");
    v.push(1); // version
    v.push(channels);
    v.extend_from_slice(&[0u8, 0]); // pre-skip
    v.extend_from_slice(&48000u32.to_le_bytes()); // input rate
    v.extend_from_slice(&0i16.to_le_bytes()); // gain
    v.push(family);
    v.extend_from_slice(table);
    v.extend_from_slice(matrix);
    v
}

fn read_packets(path: &str) -> Vec<Vec<u8>> {
    let data = std::fs::read(path).unwrap();
    let mut out = Vec::new();
    let mut p = 0usize;
    while p + 4 <= data.len() {
        let len = u32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]) as usize;
        p += 4;
        out.push(data[p..p + len].to_vec());
        p += len;
    }
    out
}

#[test]
fn opus_head_families_and_errors() {
    // Family 0, mono and stereo.
    let h = OpusHead::parse(&make_opus_head(0, 1, &[], &[])).unwrap();
    assert_eq!(h.streams, 1);
    assert_eq!(h.coupled_streams, 0);
    assert_eq!(h.mapping, vec![0]);
    let h = OpusHead::parse(&make_opus_head(0, 2, &[], &[])).unwrap();
    assert_eq!(h.streams, 1);
    assert_eq!(h.coupled_streams, 1);
    assert_eq!(h.mapping, vec![0, 1]);
    // Family 0 rejects 3 channels.
    assert!(OpusHead::parse(&make_opus_head(0, 3, &[], &[])).is_err());

    // Family 1: 4 channels, 3 streams, 1 coupled, mapping [0,1,2,3] -> invalid
    // because mapping 3 >= K=4? 3 < 4 valid. Use N=2, M=1 => K=3, mapping 3 invalid.
    let h = OpusHead::parse(&make_opus_head(1, 4, &[2, 1, 0, 1, 2, 255], &[])).unwrap();
    assert_eq!(h.streams, 2);
    assert_eq!(h.coupled_streams, 1);
    assert_eq!(h.mapping, vec![0, 1, 2, 255]);
    assert!(OpusHead::parse(&make_opus_head(1, 4, &[2, 1, 0, 1, 2, 3], &[])).is_err());

    // Family 2 ambisonics: order 1 -> 4 channels.
    let h = OpusHead::parse(&make_opus_head(2, 4, &[2, 1, 0, 1, 2, 255], &[])).unwrap();
    assert_eq!(h.streams, 2);
    assert_eq!(h.coupled_streams, 1);
    assert_eq!(h.mapping.len(), 4);
    // Invalid channel count for ambisonics.
    assert!(OpusHead::parse(&make_opus_head(2, 5, &[1, 1, 0, 1, 2, 3, 4], &[])).is_err());

    // Family 3: N=1, M=1, K=2, C=4 (order 1 ambisonic) matrix 4*2*2 bytes.
    let matrix = [0u8; 16];
    let h = OpusHead::parse(&make_opus_head(3, 4, &[1, 1], &matrix)).unwrap();
    assert_eq!(h.streams, 1);
    assert_eq!(h.coupled_streams, 1);
    assert_eq!(h.demixing_matrix.len(), 8);
    // Short matrix is rejected.
    assert!(OpusHead::parse(&make_opus_head(3, 4, &[1, 1], &matrix[..14])).is_err());
    // Extra trailing bytes are ignored.
    let mut v = make_opus_head(3, 4, &[1, 1], &matrix);
    v.extend_from_slice(&[1, 2, 3]);
    assert!(OpusHead::parse(&v).is_ok());

    // Family 255: validation like family 1.
    let h = OpusHead::parse(&make_opus_head(255, 2, &[1, 1, 0, 1], &[])).unwrap();
    assert_eq!(h.streams, 1);
    assert_eq!(h.coupled_streams, 1);

    // Unknown family 240: accepted, marked unknown, only first 19 bytes used.
    let h = OpusHead::parse(&make_opus_head(240, 4, &[], &[])).unwrap();
    assert!(h.unknown_family);
    assert_eq!(h.channels, 4);

    // Version 16 rejected; version 15 accepted; extra bytes ignored.
    let mut v = make_opus_head(0, 1, &[], &[]);
    v[8] = 16;
    assert_eq!(OpusHead::parse(&v), Err(Error::InvalidPacket));
    v[8] = 15;
    v.extend_from_slice(&[9, 9, 9]);
    assert!(OpusHead::parse(&v).is_ok());

    // Bad magic / too short.
    assert_eq!(OpusHead::parse(&[]), Err(Error::InvalidPacket));
    assert_eq!(
        OpusHead::parse(b"OpusHed").unwrap_err(),
        Error::InvalidPacket
    );
    let mut v = make_opus_head(0, 1, &[], &[]);
    v[0] = b'X';
    assert_eq!(OpusHead::parse(&v), Err(Error::InvalidPacket));
    // C = 0 rejected.
    assert!(OpusHead::parse(&make_opus_head(0, 0, &[], &[])).is_err());
    // N = 0 rejected, M > N rejected, K > 255 rejected.
    assert!(OpusHead::parse(&make_opus_head(255, 1, &[0, 0, 0], &[])).is_err());
    assert!(OpusHead::parse(&make_opus_head(255, 1, &[1, 2, 0], &[])).is_err());
    let mut v = make_opus_head(255, 1, &[200, 100, 0], &[]);
    assert_eq!(OpusHead::parse(&v), Err(Error::InvalidPacket));
    v[19] = 200; // N=200, M=100 -> K=300
    assert_eq!(OpusHead::parse(&v), Err(Error::InvalidPacket));
}

#[test]
fn dops_parse_big_endian() {
    // dOps: version, channels, pre-skip BE, rate BE, gain BE, family, table.
    let mut d = vec![0u8];
    d.push(2); // channels
    d.extend_from_slice(&312u16.to_be_bytes());
    d.extend_from_slice(&44100u32.to_be_bytes());
    d.extend_from_slice(&(-256i16).to_be_bytes());
    d.push(0);
    let h = OpusHead::parse_dops(&d).unwrap();
    assert_eq!(h.version, 0);
    assert_eq!(h.channels, 2);
    assert_eq!(h.pre_skip, 312);
    assert_eq!(h.input_sample_rate, 44100);
    assert_eq!(h.output_gain, -256);
    assert_eq!(h.mapping_family, 0);
    assert_eq!(h.streams, 1);
    assert_eq!(h.coupled_streams, 1);
    assert_eq!(h.mapping, vec![0, 1]);

    // dOps family 3 is not defined: it must be refused.
    let mut d = vec![0u8, 4];
    d.extend_from_slice(&0u16.to_be_bytes());
    d.extend_from_slice(&48000u32.to_be_bytes());
    d.extend_from_slice(&0i16.to_be_bytes());
    d.push(3);
    d.extend_from_slice(&[1, 1]);
    d.extend_from_slice(&[0u8; 16]);
    assert_eq!(OpusHead::parse_dops(&d), Err(Error::InvalidPacket));

    // dOps version must be 0.
    let mut d = vec![1u8, 2];
    d.extend_from_slice(&0u16.to_be_bytes());
    d.extend_from_slice(&48000u32.to_be_bytes());
    d.extend_from_slice(&0i16.to_be_bytes());
    d.push(0);
    assert_eq!(OpusHead::parse_dops(&d), Err(Error::InvalidPacket));

    // Family 2 dOps is defined and uses the same mapping table bytes.
    let mut d = vec![0u8, 4];
    d.extend_from_slice(&0u16.to_be_bytes());
    d.extend_from_slice(&48000u32.to_be_bytes());
    d.extend_from_slice(&0i16.to_be_bytes());
    d.push(2);
    d.extend_from_slice(&[2, 1, 0, 1, 2, 255]);
    let h = OpusHead::parse_dops(&d).unwrap();
    assert_eq!(h.mapping_family, 2);
    assert_eq!(h.streams, 2);
    assert_eq!(h.coupled_streams, 1);
    assert_eq!(h.mapping, vec![0, 1, 2, 255]);

    // Too short dOps.
    let short = [0u8; 10];
    assert_eq!(OpusHead::parse_dops(&short), Err(Error::InvalidPacket));
}

#[test]
fn multistream_matches_single_stream_and_maps_channels() {
    // tv01 is CELT stereo. Decode packet 0 with a single OpusDecoder and with a
    // 1-stream multistream decoder with identity mapping, and compare.
    let packets = read_packets("tests/data/packets/tv01.bin");
    let pkt = &packets[0];
    let mut single = OpusDecoder::new(48000, 2).unwrap();
    let mut a = vec![0f32; 5760 * 2];
    let na = single.decode_float(pkt, &mut a, false).unwrap();
    let head = OpusHead::parse(&make_opus_head(0, 2, &[], &[])).unwrap();
    let mut ms = MultistreamDecoder::from_head(&head, 48000).unwrap();
    let mut b = vec![0f32; 5760 * 2];
    let nb = ms.decode_float(pkt, &mut b, false).unwrap();
    assert_eq!(na, nb);
    assert_eq!(single.last_range(), ms.last_range());
    for i in 0..na * 2 {
        assert!((a[i] - b[i]).abs() < 1e-8);
    }

    // Swap mapping [1, 0] should swap the channels.
    let mut ms = MultistreamDecoder::new(48000, 2, 1, 1, &[1, 0]).unwrap();
    let mut c = vec![0f32; 5760 * 2];
    let nc = ms.decode_float(pkt, &mut c, false).unwrap();
    assert_eq!(na, nc);
    for t in 0..na {
        assert!((c[t * 2] - a[t * 2 + 1]).abs() < 1e-8);
        assert!((c[t * 2 + 1] - a[t * 2]).abs() < 1e-8);
    }

    // Mono mapping: only left channel used; extra output channel silence 255.
    let mut ms = MultistreamDecoder::new(48000, 3, 1, 1, &[0, 255, 1]).unwrap();
    let mut d = vec![0f32; 5760 * 3];
    let nd = ms.decode_float(pkt, &mut d, false).unwrap();
    assert_eq!(nd, na);
    for t in 0..na {
        assert!((d[t * 3] - a[t * 2]).abs() < 1e-8);
        assert_eq!(d[t * 3 + 1], 0.0);
        assert!((d[t * 3 + 2] - a[t * 2 + 1]).abs() < 1e-8);
    }
}

#[test]
fn projection_float_and_16bit() {
    let packets = read_packets("tests/data/packets/tv01.bin");
    let pkt = &packets[1];

    // Decode reference stereo (K=2) with a single decoder.
    let mut single_f = OpusDecoder::new(48000, 2).unwrap();
    let mut sf = vec![0f32; 5760 * 2];
    let n = single_f.decode_float(pkt, &mut sf, false).unwrap();
    let mut single_i = OpusDecoder::new(48000, 2).unwrap();
    let mut si = vec![0i16; 5760 * 2];
    let ni = single_i.decode(pkt, &mut si, false).unwrap();
    assert_eq!(n, ni);

    // Family 3 projection with C=4 (C > K=2) and arbitrary matrix:
    // column-major: D[r][k] = matrix[k*C + r].
    let c = 4usize;
    let k = 2usize;
    let mut matrix = vec![0i16; k * c];
    let vals = [
        16384i16, 0, -16384, 8192, // k=0: D[0][0..3]
        0, 16384, 16384, -8192, // k=1
    ];
    matrix.copy_from_slice(&vals);
    let mut proj_f = MultistreamDecoder::new_projection(48000, c, 1, 1, &matrix).unwrap();
    let mut pf = vec![0f32; 5760 * c];
    let np = proj_f.decode_float(pkt, &mut pf, false).unwrap();
    assert_eq!(np, n);
    assert_eq!(proj_f.last_range(), single_f.last_range());
    for t in 0..n {
        let l = sf[t * 2];
        let r = sf[t * 2 + 1];
        for out_c in 0..c {
            let d0 = matrix[out_c] as f32 / 32768.0;
            let d1 = matrix[c + out_c] as f32 / 32768.0;
            let expected = d0 * l + d1 * r;
            assert!(
                (pf[t * c + out_c] - expected).abs() < 1e-6,
                "t={t} c={out_c} got {} expected {}",
                pf[t * c + out_c],
                expected
            );
        }
    }

    // 16-bit projection: integer formula with wrapping sum.
    let mut proj_i = MultistreamDecoder::new_projection(48000, c, 1, 1, &matrix).unwrap();
    let mut pi = vec![0i16; 5760 * c];
    let npi = proj_i.decode(pkt, &mut pi, false).unwrap();
    assert_eq!(npi, n);
    for t in 0..n {
        let l = si[t * 2] as i32;
        let r = si[t * 2 + 1] as i32;
        for out_c in 0..c {
            let d0 = matrix[out_c] as i32;
            let d1 = matrix[c + out_c] as i32;
            let mut sum: i32 = 0;
            sum = sum.wrapping_add((d0 * l + 16384) >> 15);
            sum = sum.wrapping_add((d1 * r + 16384) >> 15);
            let expected = sum as i16;
            assert_eq!(pi[t * c + out_c], expected, "t={t} c={out_c}");
        }
    }
    // Spec worked 16-bit projection examples:
    // d=16384, s=3 -> 2; d=-16384, s=3 -> -1.
    assert_eq!((16384 * 3 + 16384) >> 15, 2);
    assert_eq!((-16384 * 3 + 16384) >> 15, -1);
}

#[test]
fn projection_decoder_wrapper_from_head() {
    let matrix: Vec<u8> = {
        let mut v = Vec::new();
        // C=4, K=2: 8 i16 entries, column-major.
        for val in [16384i16, 0, 0, 0, 0, 16384, 0, 0] {
            v.extend_from_slice(&val.to_le_bytes());
        }
        v
    };
    let head = OpusHead::parse(&make_opus_head(3, 4, &[1, 1], &matrix)).unwrap();
    let mut proj = ProjectionDecoder::from_head(&head, 48000).unwrap();
    let packets = read_packets("tests/data/packets/tv01.bin");
    let mut out = vec![0f32; 5760 * 4];
    let n = proj.decode_float(&packets[0], &mut out, false).unwrap();
    assert!(n > 0);
    assert!(proj.last_range() != 0);
}

#[test]
fn projection_reference_file_structure() {
    // The reference file stores only a hash of the demixing matrix (the
    // matrices are not part of the clean-room data), so we can check its
    // structure and that every output has 16 * channels float samples.
    let text = std::fs::read_to_string("tests/data/projection_reference.txt").unwrap();
    let mut lines = 0;
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(parts[0], "order");
        let order: usize = parts[1].parse().unwrap();
        assert_eq!(parts[2], "channels");
        let channels: usize = parts[3].parse().unwrap();
        let base = (order + 1) * (order + 1);
        assert!(
            channels == base || channels == base + 2,
            "order {order} channels {channels}"
        );
        assert_eq!(parts[4], "matrix");
        assert_eq!(parts[5].len(), 16);
        assert!(parts[5].chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(parts[6], "out");
        let vals = &parts[7..];
        assert_eq!(vals.len(), 16 * channels);
        for v in vals {
            assert_eq!(v.len(), 8);
            assert!(v.chars().all(|c| c.is_ascii_hexdigit()));
            let f = f32::from_bits(u32::from_str_radix(v, 16).unwrap());
            assert!(f.is_finite());
        }
        lines += 1;
    }
    assert_eq!(lines, 10);
}

#[test]
fn opus_head_output_gain_applied() {
    let mut raw = make_opus_head(0, 2, &[], &[]);
    raw[16..18].copy_from_slice(&512i16.to_le_bytes());
    let head = OpusHead::parse(&raw).unwrap();
    assert_eq!(head.output_gain, 512);
    assert!((head.gain_factor() - 2f32.powf(6.48814081e-4 * 512.0)).abs() < 1e-12);

    let packets = read_packets("tests/data/packets/tv01.bin");
    let pkt = &packets[0];
    let mut single = OpusDecoder::new(48000, 2).unwrap();
    single.set_gain(512).unwrap();
    let mut a = vec![0f32; 5760 * 2];
    let na = single.decode_float(pkt, &mut a, false).unwrap();
    let mut ms = MultistreamDecoder::from_head(&head, 48000).unwrap();
    let mut b = vec![0f32; 5760 * 2];
    let nb = ms.decode_float(pkt, &mut b, false).unwrap();
    assert_eq!(na, nb);
    for i in 0..na * 2 {
        assert!((a[i] - b[i]).abs() < 1e-8);
    }
}

#[test]
fn mapping_families_1_2_255() {
    let packets = read_packets("tests/data/packets/tv01.bin");
    let pkt = &packets[0];
    let mut single = OpusDecoder::new(48000, 2).unwrap();
    let mut ref_out = vec![0f32; 5760 * 2];
    let n = single.decode_float(pkt, &mut ref_out, false).unwrap();

    // Family 255: stereo, 1 stream, 1 coupled, identity mapping.
    let head = OpusHead::parse(&make_opus_head(255, 2, &[1, 1, 0, 1], &[])).unwrap();
    assert_eq!(head.mapping_family, 255);
    let mut dec = MultistreamDecoder::from_head(&head, 48000).unwrap();
    let mut out = vec![0f32; 5760 * 2];
    let m = dec.decode_float(pkt, &mut out, false).unwrap();
    assert_eq!(m, n);
    assert_eq!(dec.last_range(), single.last_range());
    for i in 0..n * 2 {
        assert!((out[i] - ref_out[i]).abs() < 1e-8);
    }

    // Family 2 (ambisonics, C=4): map [L, R, L, R] from the two decoded
    // channels of one coupled stream.
    let head = OpusHead::parse(&make_opus_head(2, 4, &[1, 1, 0, 1, 0, 1], &[])).unwrap();
    assert_eq!(head.mapping_family, 2);
    assert_eq!(head.mapping, vec![0, 1, 0, 1]);
    let mut dec = MultistreamDecoder::from_head(&head, 48000).unwrap();
    let mut out = vec![0f32; 5760 * 4];
    let m = dec.decode_float(pkt, &mut out, false).unwrap();
    assert_eq!(m, n);
    assert_eq!(dec.last_range(), single.last_range());
    for t in 0..n {
        assert!((out[t * 4] - ref_out[t * 2]).abs() < 1e-8);
        assert!((out[t * 4 + 1] - ref_out[t * 2 + 1]).abs() < 1e-8);
        assert!((out[t * 4 + 2] - ref_out[t * 2]).abs() < 1e-8);
        assert!((out[t * 4 + 3] - ref_out[t * 2 + 1]).abs() < 1e-8);
    }

    // Family 1 (surround, C=2) is the same mapping path.
    let head = OpusHead::parse(&make_opus_head(1, 2, &[1, 1, 0, 1], &[])).unwrap();
    let mut dec = MultistreamDecoder::from_head(&head, 48000).unwrap();
    let mut out = vec![0f32; 5760 * 2];
    let m = dec.decode_float(pkt, &mut out, false).unwrap();
    assert_eq!(m, n);
    assert_eq!(dec.last_range(), single.last_range());
}

fn hex_bytes(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0, "odd hex length: {}", s.len());
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn projection_reference_with_matrices() {
    // Parse the family 3 matrices (same bytes an OpusHead carries after the
    // streams and coupled-stream count bytes).
    struct MatrixLine {
        order: usize,
        channels: usize,
        streams: usize,
        coupled: usize,
        bytes: Vec<u8>,
    }
    let matrix_text = std::fs::read_to_string("tests/data/projection_matrices.txt").unwrap();
    let mut matrices: Vec<MatrixLine> = Vec::new();
    for line in matrix_text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let p: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(p[0], "order");
        assert_eq!(p[2], "channels");
        assert_eq!(p[4], "streams");
        assert_eq!(p[6], "coupled");
        assert_eq!(p[8], "matrix");
        matrices.push(MatrixLine {
            order: p[1].parse().unwrap(),
            channels: p[3].parse().unwrap(),
            streams: p[5].parse().unwrap(),
            coupled: p[7].parse().unwrap(),
            bytes: hex_bytes(p[9]),
        });
    }
    assert_eq!(matrices.len(), 10);

    let ref_text = std::fs::read_to_string("tests/data/projection_reference.txt").unwrap();
    let mut checked = 0usize;
    for line in ref_text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let p: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(p[0], "order");
        assert_eq!(p[2], "channels");
        assert_eq!(p[4], "matrix");
        assert_eq!(p[6], "out");
        let order: usize = p[1].parse().unwrap();
        let channels: usize = p[3].parse().unwrap();
        let ref_matrix_hash = p[5];
        let ref_out: Vec<f32> = p[7..]
            .iter()
            .map(|h| f32::from_bits(u32::from_str_radix(h, 16).unwrap()))
            .collect();

        let mline = matrices
            .iter()
            .find(|m| m.order == order && m.channels == channels)
            .unwrap_or_else(|| panic!("no matrix for order {order} channels {channels}"));
        let k = mline.streams + mline.coupled;
        assert_eq!(k, channels, "expected K == C for this corpus");
        assert_eq!(mline.bytes.len(), 2 * k * channels);
        assert_eq!(mline.bytes.len() % 2, 0);
        let matrix: Vec<i16> = mline
            .bytes
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();

        // Building a family 3 OpusHead from these bytes (streams, coupled,
        // matrix) must produce the same matrix.
        let mut head_bytes = Vec::new();
        head_bytes.extend_from_slice(b"OpusHead");
        head_bytes.push(1);
        head_bytes.push(channels as u8);
        head_bytes.extend_from_slice(&0u16.to_le_bytes());
        head_bytes.extend_from_slice(&48000u32.to_le_bytes());
        head_bytes.extend_from_slice(&0i16.to_le_bytes());
        head_bytes.push(3);
        head_bytes.push(mline.streams as u8);
        head_bytes.push(mline.coupled as u8);
        head_bytes.extend_from_slice(&mline.bytes);
        let head = OpusHead::parse(&head_bytes).unwrap();
        assert_eq!(head.mapping_family, 3);
        assert_eq!(head.demixing_matrix, matrix);

        // Optional matrix hash check for the full-matrix (+2 channel) cases.
        if matches!(channels, 6 | 11 | 18 | 27 | 38) {
            let mut h: u64 = 0xcbf29ce484222325;
            for &v in &matrix {
                h ^= (v as u16) as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            assert_eq!(
                format!("{h:016x}"),
                ref_matrix_hash,
                "matrix hash order {order} channels {channels}"
            );
        }

        // Reproduce the reference planar input with xorshift32 seeded 0x12345678.
        let mut state: u32 = 0x12345678;
        let mut interleaved = Vec::with_capacity(channels * 16);
        for _ in 0..channels * 16 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let v = (state as f32 / 4294967296.0) * 2.0 - 1.0;
            interleaved.push(v);
        }
        // De-interleave into planar decoded channels: decoded[k][t] =
        // interleaved[t * channels + k].
        let mut decoded = vec![vec![0.0f32; 16]; k];
        for t in 0..16 {
            for c in 0..k {
                decoded[c][t] = interleaved[t * channels + c];
            }
        }

        // Float projection rule: out[t][r] = sum_k (D[r][k] / 32768) * decoded[k][t],
        // with D[r][k] at matrix[k * C + r], accumulated in f32 in increasing k.
        let mut got = vec![0.0f32; 16 * channels];
        for t in 0..16 {
            for r in 0..channels {
                let mut sum = 0.0f32;
                for kk in 0..k {
                    let d = matrix[kk * channels + r] as f32 / 32768.0;
                    sum += d * decoded[kk][t];
                }
                got[t * channels + r] = sum;
            }
        }
        assert_eq!(got.len(), ref_out.len());
        let mut max_diff = 0.0f32;
        for (a, b) in got.iter().zip(ref_out.iter()) {
            let diff = (a - b).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            assert!(
                diff <= 1e-6,
                "order {order} channels {channels}: got {a}, want {b}, diff {diff}"
            );
        }
        let _ = max_diff;
        checked += 1;
    }
    assert_eq!(checked, 10);
}
