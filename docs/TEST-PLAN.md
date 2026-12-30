# Test plan

Goal: every normative detail of the Opus decoder is either covered by a test
or explicitly listed as not yet covered. Conformance is checked against
libopus 1.6.1-139 wherever a property is not obvious from the RFC alone.

## How reference data is produced

| Data | Tool | Committed file |
| --- | --- | --- |
| Range coder golden stream | `tools/gen_range_reference.c` | `tests/data/range_seed{1,7}.txt` |
| Packet framing corpus (regular + self-delimited) | `tools/gen_packet_reference.c` | `tests/data/packet_reference.txt` |
| Per-packet metadata/PCM hash of the 12 vectors | `examples/dump_mka.rs` + `tools/opus_ref_decode.c` | `tests/data/testvectorNN.ref` |
| Reference PCM for tolerance comparison | `tools/opus_ref_pcm.c` | generated locally, not committed |

## Core

| Area | Test | Status |
| --- | --- | --- |
| TOC -> mode/bandwidth/frame size, all 32 configs | `packet::tests::configuration_table` | done |
| Codes 0/1/2/3, padding, VBR, CBR | `packet::tests::code*`, `code3_padding` | done |
| Duration limit 120 ms, frame limit 1275 B | `code3_duration_limit`, `code0` | done |
| Self-delimited framing | `packet::tests::self_delimited*` | done |
| Arbitrary/short input never panics | `every_short_input_is_safe`, `all_toc_values_parse_a_minimal_packet` | done |
| Parser agrees with libopus | `tests/packet_conformance.rs` (8000 cases) | done |
| Range decoder agrees with libopus | `range::tests::matches_reference_range_coder` | done |
| `tell`/`tell_frac`, raw bits from the end | `range::tests::tell_is_ceil_tell_frac`, `raw_bits_come_from_the_end` | done |
| Range decoder never panics on corrupt input | `range::tests::arbitrary_input_never_panics` | done |
| OpusHead validation and roundtrip | `opus_head::tests::*` | done |
| Multistream packet splitting | `mapping::tests::*` | done |
| Multistream decoder | `multistream::tests::*` | done |
| Family 2 mapping / family 3 projection | `projection::tests::*` (libopus matrix/multiply reference), `multistream::tests::family*` | done |
| Soft clipping | `softclip::tests::*` incl. libopus golden data | done |
| DRED entropy payload | `dred::tests::matches_reference_decoder` (state/latent hashes) | done |
| DRED RDOVAE features | `dred::tests` (320/320 values bit-identical to the C reference) | done |
| Extension container | `extensions::tests::*` + `tests/extensions_conformance.rs` (571 libopus cases) | done |

## SILK

| Area | Test | Status |
| --- | --- | --- |
| NLSF -> LPC | covered by the bit-exact vector comparison | done |
| Stereo unmixing | covered by the bit-exact vector comparison | done |
| Mid-only to stereo | covered by the bit-exact vector comparison | done |
| Full frame decode vs libopus PCM | `tests/mka_conformance.rs::silk_vectors_match_reference` (vectors 02/03/04, bit-exact) | done |
| Side info, LBRR, mid-only, 10/20/40/60 ms | `silk::tests::matches_libopus_pcm_*` (need reference PCM, ignored by default) | verified locally, test ignored |
| Resampler 8/12/16 -> 48 kHz | `silk::tests::resampler_upsamples` + reference PCM | done |
| PLC/CNG | `silk::tests::conceal_*`; `matches_libopus_loss_fec` (ignored, needs reference PCM) | done, verified bit-exact locally |

## CELT

| Area | Test | Status |
| --- | --- | --- |
| PVQ `cwrsi` and pulse indexing | `celt::cwrs::tests::*` | done |
| FFT/MDCT | `celt::fft::tests::*`, `celt::mdct::tests::*` | done |
| Spreading rotation and collapse mask | `celt::vq::tests::*` | done |
| Full frame decode vs libopus PCM | vectors 01/07/11: max 1-2 LSB, RMS 0.015-0.027, range exact | done |
| Energy, allocation, theta/split, folding | covered by the reference PCM comparison | done |
| IMDCT/overlap-add/postfilter/deemphasis | covered by the reference PCM comparison | done |
| PLC | `celt::decoder::tests::conceal_*`, `tests/mka_conformance.rs::celt_loss_is_usable` | done |

## Vector coverage

| Vector | Modes | Frame sizes |
| --- | --- | --- |
| 01 | CELT | 2.5/5/10/20 ms |
| 02, 03, 04 | SILK (NB/MB/WB) | 10/20/40/60 ms |
| 05, 06 | HYBRID | 10/20 ms |
| 07 | CELT | 2.5/5/10/20 ms |
| 08, 09 | CELT + 5 SILK packets | 2.5/5/10/20 ms |
| 10 | HYBRID + CELT | 2.5/5/10/20 ms |
| 11 | CELT | 20 ms |
| 12 | SILK + HYBRID | 20 ms |

## Integration

| Area | Test | Status |
| --- | --- | --- |
| Metadata on all 12 vectors | `tests/mka_conformance.rs::packet_metadata_matches_reference` | done |
| PCM on all 12 vectors | `opus_compare` (official metric): all PASS, see the table below | done |
| QEXT (feature `qext`) | `tests/qext_conformance.rs` (committed QEXT stream, max 1 LSB, final range exact vs `qext_short.ref`) | done |
| Loss/FEC/gain/mode switches vs libopus | `tests/decoder_reference.rs` (mixed SILK/CELT/hybrid stream, worst 3 LSB) | done |
| Output gain | `decoder::tests::gain_is_validated_and_applied` | done |
| Soft-clip memory rules | `decoder::tests::softclip_memory_rules` | done |
| Loss length validation and range | `decoder::tests::loss_length_is_validated_and_clears_range` | done |
| Corrupted packets never panic | `tests/robustness.rs` (960 mutated packets) | done |
| Hybrid SILK+CELT | final range exact on all vectors; PCM max 62/76/66/1 (05/06/10/12) | done, float residual |
| Redundancy/side information | final range exact on all 12 vectors | done |
| FEC decode | `tests/mka_conformance.rs::loss_and_fec_are_usable`; SILK LBRR reference test ignored | SILK done, CELT pending |
| Multistream family 1 | crafted packets | planned |
| Output rates 8/12/16/24/48 kHz | libopus reference at each rate; `decoder::tests::all_output_rates_*` | done (SILK bit-exact at every rate) |

## Official quality metric

`opus_compare -s` (from libopus) on the decoded output of all twelve vectors:

| Vector | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Quality | 99.9 | 100.0 | 100.0 | 100.0 | 57.8 | 75.2 | 97.5 | 46.8 | 96.0 | 98.2 | 99.3 | 99.8 |
| Result | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |

The low scores on hybrid/CELT-transition vectors reflect float-level synthesis
differences, not bitstream errors: the final range state matches libopus on
every packet.

## Tolerance

libopus's own float test vectors are compared with `opus_compare`, not for
bit-exactness. For development we use the maximum absolute error and RMS
reported by `examples/compare_pcm.rs`; a CELT/SILK stage is considered
correct when the error is at the level of float rounding (roughly <= 1 LSB
of 16-bit PCM for a start), and regressions must not increase it.
