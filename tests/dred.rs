use av_opus::dred::{decode_packet, decode_payload, discover_extension_area, sample_counts};
use av_opus::neural_plc::{
    band_sums, cepstrum, dtx_convolution, levinson_durbin, neural_convolution_resample, NeuralPlc,
    RESAMPLER_TAPS,
};
use av_opus::nn::{
    gated_unit, tanh_approx, ConvolutionTime, Dense, Linear, RecurrentUnit, WeightFile,
};
use av_opus::RangeDecoder;

fn hex(s: &str) -> Vec<u8> {
    let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    s.as_bytes()
        .chunks_exact(2)
        .map(|b| {
            let digit = |c: u8| match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'f' => c - b'a' + 10,
                b'A'..=b'F' => c - b'A' + 10,
                _ => panic!("bad hex"),
            };
            digit(b[0]) * 16 + digit(b[1])
        })
        .collect()
}

#[test]
fn range_worked_trace() {
    let bytes = hex("5ac391e67802");
    let mut rd = RangeDecoder::new(&bytes);
    assert_eq!(
        (rd.range(), rd.value(), rd.tell(), rd.tell_frac()),
        (2147483648, 1386100492, 1, 8)
    );
    assert_eq!(rd.decode_bit(1), 0);
    assert_eq!(
        (rd.range(), rd.value(), rd.tell(), rd.tell_frac()),
        (1073741824, 312358668, 2, 16)
    );
    assert_eq!(rd.decode_icdf(&[25, 23, 2, 0], 5), 2);
    assert_eq!(
        (rd.range(), rd.value(), rd.tell(), rd.tell_frac()),
        (704643072, 245249804, 3, 21)
    );
    assert_eq!(rd.decode_uint(6), 3);
    assert_eq!(
        (rd.range(), rd.value(), rd.tell(), rd.tell_frac()),
        (117440512, 10368780, 6, 42)
    );
    assert_eq!(rd.bits(3), 2);
    assert_eq!(
        (rd.range(), rd.value(), rd.tell(), rd.tell_frac()),
        (117440512, 10368780, 9, 66)
    );
    assert_eq!(rd.decode_laplace(9216, 8128), -4);
    assert_eq!(
        (rd.range(), rd.value(), rd.tell(), rd.tell_frac()),
        (664272896, 656084163, 14, 110)
    );
}

#[test]
fn spec_packet_example() {
    let packet = hex(concat!(
        "6b41203f7b331ec63d61823ddbc2f9bb5cb09d878e8ac0741bd8e7984c7b",
        "bd45037ab0e9ec8b7746724296e8fc440c9a315f885cf714d61652de9295",
        "317187903723530f9428f7a29f211da8"
    ));
    assert_eq!(packet.len(), 76);
    let decoded = decode_packet(&packet, 100).unwrap().unwrap();
    assert_eq!(decoded.latent_count(), 4);
    assert_eq!(decoded.offset, 10);
    assert_eq!(decoded.sample_counts(48000, 48000).unwrap(), (6480, 0));
    assert_eq!(decoded.latents.last().unwrap().values[25], 0.375);
}

fn location_payload() -> Vec<u8> {
    (0x07..=0x2e).collect()
}

fn long_entry(payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0xfd, payload.len() as u8];
    out.extend_from_slice(payload);
    out
}

#[test]
fn spec_location_examples() {
    let payload = location_payload();
    let mut prefix = vec![0x44, 0x0c];
    prefix.extend_from_slice(&payload);
    let area = long_entry(&prefix);
    let decoded = decode_payload(&payload, 0, 8, 100);
    assert_eq!(decoded.latent_count(), 3);
    assert_eq!(decoded.offset, -241);
    assert_eq!(
        sample_counts(3, -241, 48000, 48000).unwrap(),
        (34680, 28920)
    );
    assert!(discover_extension_area(&area, 1).unwrap().is_some());

    let zero = decode_payload(&payload, 0, 8, 0);
    assert_eq!(zero.latent_count(), 0);
    assert_eq!(zero.sample_counts(0, 48000).unwrap(), (28920, 28920));

    let one = decode_payload(&payload, 1, 8, 100);
    assert_eq!(one.offset, -233);
    let three = decode_payload(&payload, 3, 8, 100);
    assert_eq!(three.offset, -217);
}

#[test]
fn header_offsets_and_sample_count_arithmetic() {
    let packet = hex(concat!(
        "6b41203f7b331ec63d61823ddbc2f9bb5cb09d878e8ac0741bd8e7984c7b",
        "bd45037ab0e9ec8b7746724296e8fc440c9a315f885cf714d61652de9295",
        "317187903723530f9428f7a29f211da8"
    ));
    let decoded = decode_packet(&packet, 100).unwrap().unwrap();
    assert_eq!(decoded.offset, 10);
    assert_eq!(decoded.q0, 9);
    assert_eq!(decoded.dq, 5);
    assert_eq!(sample_counts(4, 10, 48000, 48000).unwrap(), (6480, 0));
    let payload = location_payload();
    let location = decode_payload(&payload, 0, 8, 100);
    assert_eq!(location.offset, -241);
    assert_eq!(
        sample_counts(3, -241, 48000, 48000).unwrap(),
        (34680, 28920)
    );
    assert_eq!(decode_payload(&payload, 1, 8, 100).offset, -233);
    assert_eq!(decode_payload(&payload, 3, 8, 100).offset, -217);
}

#[test]
fn discovery_ignores_bad_entries_only_after_valid_one() {
    let payload = location_payload();
    let mut good = vec![0x44, 0x0c];
    good.extend_from_slice(&payload);
    let mut area = long_entry(&good);
    // A long entry whose declared payload is cut short.
    area.extend_from_slice(&[0xfd, 20, 1, 2]);
    assert!(discover_extension_area(&area, 1).unwrap().is_some());

    let mut bad_first = vec![0xfd, 200, 1, 2];
    bad_first.extend_from_slice(&long_entry(&good));
    assert!(discover_extension_area(&bad_first, 1).is_err());

    let mut wrong_version = good.clone();
    wrong_version[1] = 0x0b;
    assert!(discover_extension_area(&long_entry(&wrong_version), 1)
        .unwrap()
        .is_none());
    let short = vec![0x44, 0x0c];
    assert!(discover_extension_area(&long_entry(&short), 1)
        .unwrap()
        .is_none());
}

fn weight_record(name: &str, kind: u32, data: &[u8]) -> Vec<u8> {
    let stored = (data.len() + 63) / 64 * 64;
    let mut out = vec![0u8; 64 + stored];
    out[0..4].copy_from_slice(b"DNNw");
    out[4..8].copy_from_slice(&0u32.to_le_bytes());
    out[8..12].copy_from_slice(&kind.to_le_bytes());
    out[12..16].copy_from_slice(&(data.len() as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(stored as u32).to_le_bytes());
    out[20..20 + name.len()].copy_from_slice(name.as_bytes());
    out[64..64 + data.len()].copy_from_slice(data);
    out
}

fn float_record(name: &str, values: &[f32]) -> Vec<u8> {
    let mut data = Vec::new();
    for value in values {
        data.extend_from_slice(&value.to_le_bytes());
    }
    weight_record(name, 0, &data)
}

fn int8_record(name: &str, values: &[i8]) -> Vec<u8> {
    weight_record(
        name,
        3,
        &values.iter().map(|v| *v as u8).collect::<Vec<_>>(),
    )
}

fn int32_record(name: &str, values: &[i32]) -> Vec<u8> {
    let mut data = Vec::new();
    for value in values {
        data.extend_from_slice(&value.to_le_bytes());
    }
    weight_record(name, 1, &data)
}

#[test]
fn float_linear_uses_file_matrix_order() {
    let mut bytes = float_record("m_weights_float", &[1.0, 2.0, 3.0, 4.0]);
    bytes.extend(float_record("m_bias", &[0.5, -1.0]));
    let file = WeightFile::parse(&bytes).unwrap();
    let layer = Linear::float_from_file(&file, "m", 2, 2).unwrap();
    let y = layer.run(&[5.0, 6.0]).unwrap();
    assert!((y[0] - 23.5).abs() < 1e-6);
    assert!((y[1] - 33.0).abs() < 1e-6);
}

#[test]
fn int8_linear_block_and_sparse_order() {
    let mut weights = vec![0i8; 16 * 8];
    // Output group 1, input group 1: output 8, input 4.
    weights[3 * 32] = 1;
    // Output group 0, input group 1: output 0, input 4.
    weights[32] = 1;
    let mut bytes = int8_record("m_weights_int8", &weights);
    bytes.extend(float_record("m_scale", &[1.0; 16]));
    let file = WeightFile::parse(&bytes).unwrap();
    let layer = Linear::int8_from_file(&file, "m", 8, 16).unwrap();
    let y = layer
        .run(&[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        .unwrap();
    assert_eq!(y[0], 127.0);
    assert_eq!(y[8], 127.0);

    let mut sparse_weights = vec![0i8; 64];
    sparse_weights[0] = 1;
    sparse_weights[32] = 1;
    let mut bytes = int8_record("s_weights_int8", &sparse_weights);
    bytes.extend(float_record("s_scale", &[1.0; 8]));
    bytes.extend(int32_record("s_weights_idx", &[2, 0, 4]));
    let file = WeightFile::parse(&bytes).unwrap();
    let layer = Linear::int8_from_file(&file, "s", 8, 8).unwrap();
    let y = layer
        .run(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        .unwrap();
    assert_eq!(y[0], 254.0);
}

#[test]
fn activations_gated_convolution_and_recurrent() {
    assert_eq!(tanh_approx(0.0), 0.0);
    assert!((tanh_approx(1.0) - 0.7615941559).abs() < 0.001);
    let zero = Linear::from_float(2, 2, vec![0.0; 4], vec![0.0; 2]).unwrap();
    assert_eq!(gated_unit(&zero, &[2.0, 4.0]).unwrap(), vec![1.0, 2.0]);

    let dense = Dense::new(
        Linear::from_float(4, 1, vec![1.0, 2.0, 3.0, 4.0], vec![0.0]).unwrap(),
        av_opus::nn::Activation::Linear,
    );
    let mut convolution = ConvolutionTime::new(dense, 1, 2);
    assert_eq!(convolution.run(&[3.0, 4.0]).unwrap(), vec![25.0]);
    assert_eq!(convolution.run(&[5.0, 6.0]).unwrap(), vec![50.0]);

    let input = Linear::from_float(1, 3, vec![0.0; 3], vec![0.0, 0.0, 2.0]).unwrap();
    let recurrent = Linear::from_float(1, 3, vec![0.0; 3], vec![0.0, 0.0, 1.0]).unwrap();
    let unit = RecurrentUnit::new(1, input, recurrent).unwrap();
    let next = unit.run(&[0.0], &[0.5]).unwrap();
    let expected = 0.25 + 0.5 * tanh_approx(2.5);
    assert!((next[0] - expected).abs() < 1e-6);
}

#[test]
fn weight_parser_validation() {
    assert!(WeightFile::parse(&[0u8; 63]).is_err());
    let mut no_data = weight_record("x", 3, &[1]);
    no_data[12..16].copy_from_slice(&0u32.to_le_bytes());
    assert!(WeightFile::parse(&no_data).is_err());
    let mut stored_small = weight_record("x", 3, &[1]);
    stored_small[16..20].copy_from_slice(&0u32.to_le_bytes());
    assert!(WeightFile::parse(&stored_small).is_err());
    let mut unterminated = weight_record("x", 3, &[1]);
    unterminated[20..64].fill(b'x');
    assert!(WeightFile::parse(&unterminated).is_err());
    let mut cut = weight_record("x", 3, &[1, 2, 3]);
    cut.pop();
    assert!(WeightFile::parse(&cut).is_err());

    let mut bad_sparse = int8_record("s_weights_int8", &vec![0; 32]);
    bad_sparse.extend(float_record("s_scale", &[1.0; 8]));
    bad_sparse.extend(int32_record("s_weights_idx", &[2, 0, 3]));
    let file = WeightFile::parse(&bad_sparse).unwrap();
    assert!(Linear::int8_from_file(&file, "s", 8, 8).is_err());
}

#[test]
fn neural_analysis_is_available_without_weights() {
    let mut plc = NeuralPlc::new();
    let block = [0.0f64; 160];
    let analysis = plc.analyze(&block);
    assert_eq!(analysis.features.len(), 20);
    assert_eq!(analysis.prediction_error.len(), 36);
    assert!(analysis.features.iter().all(|v| v.is_finite()));
    assert!(analysis.prediction_error.iter().all(|v| v.is_finite()));
    assert!(plc.feature_vector(&block).unwrap().is_none());
    assert!(plc.conceal().is_err());
}

#[test]
fn dsp_helpers_and_resampler_constants() {
    let mut values = [0.0f64; 160];
    values[0] = 1.0;
    values[159] = 2.0;
    let sums = band_sums(&values);
    assert!(sums.iter().all(|v| v.is_finite()));
    let c = cepstrum(&sums);
    assert!(c.iter().all(|v| v.is_finite()));
    let ac = [1.0, 0.5, 0.25, 0.125];
    let a = levinson_durbin(&ac, 3, 0.001);
    assert_eq!(a.len(), 3);
    assert!(a.iter().all(|v| v.is_finite()));
    for i in 0..49 {
        assert_eq!(RESAMPLER_TAPS[i], RESAMPLER_TAPS[48 - i]);
    }
    let history = [0i32; 2048];
    assert_eq!(dtx_convolution(&history), [0; 640]);
    let (out, rest) = neural_convolution_resample(&[0; 128], 120).unwrap();
    assert_eq!(out, [0; 240]);
    assert_eq!(rest.len(), 88);
}

#[test]
fn opus_decoder_dred_report() {
    let packet = hex(concat!(
        "6b41203f7b331ec63d61823ddbc2f9bb5cb09d878e8ac0741bd8e7984c7b",
        "bd45037ab0e9ec8b7746724296e8fc440c9a315f885cf714d61652de9295",
        "317187903723530f9428f7a29f211da8"
    ));
    let dec = av_opus::OpusDecoder::new(48000, 1).unwrap();
    let report = dec.dred_info(&packet, 48000).unwrap().unwrap();
    assert_eq!(report.latent_count(), 4);
    assert_eq!(report.offset, 10);
    assert_eq!(report.sample_counts(48000, 48000).unwrap(), (6480, 0));

    // A CELT-only packet with no padding has no DRED.
    let data = std::fs::read("tests/data/packets/tv01.bin").unwrap();
    let len = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let plain = &data[4..4 + len];
    assert!(dec.dred_info(plain, 48000).unwrap().is_none());
}

#[test]
fn real_weights_dred_features_and_neural_plc() {
    let path = match std::env::var("OPUS_NEURAL_WEIGHTS") {
        Ok(p) => p,
        Err(_) => return,
    };
    let cache = av_opus::neural_plc::WeightCache::from_path(&path).expect("WeightCache::from_path");
    assert_eq!(cache.file().records().count(), 419);
    let plc = av_opus::neural_plc::NeuralPlc::with_weights(cache.file())
        .expect("NeuralPlc::with_weights");
    let model = cache.dred_model().expect("DredModel from weight file");

    let packet = hex(concat!(
        "6b41203f7b331ec63d61823ddbc2f9bb5cb09d878e8ac0741bd8e7984c7b",
        "bd45037ab0e9ec8b7746724296e8fc440c9a315f885cf714d61652de9295",
        "317187903723530f9428f7a29f211da8"
    ));
    let decoded = decode_packet(&packet, 100).unwrap().unwrap();
    assert_eq!(decoded.latent_count(), 4);
    let features = model.features(&decoded).expect("DredModel::features");
    assert!(features.len() >= 1);
    let expected: [f32; 20] = [
        12.139, 0.324, 0.705, -0.858, -0.296, 0.562, -0.655, -2.144, -1.428, -0.286, 0.695, 1.181,
        0.337, -0.079, -0.116, 0.258, 0.008, 0.179, 1.209, -0.074,
    ];
    let mut max_diff = 0.0f32;
    for i in 0..20 {
        let diff = (features[0][i] - expected[i]).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        assert!(
            diff <= 0.01,
            "DRED feature 0[{i}]: got {}, want {}, diff {}",
            features[0][i],
            expected[i],
            diff
        );
    }
    println!("DRED feature 0 max diff: {max_diff}");

    let mut plc = plc;
    let concealed = plc.conceal().expect("NeuralPlc::conceal with weights");
    assert_eq!(concealed.len(), 160);
    println!("neural plc concealed first samples: {:?}", &concealed[..8]);
}
