# Optimization and SIMD plan

Optimization is the *second* step: first the scalar decoder must be correct
against libopus, then hot kernels are optimized one at a time, each gated by
the same conformance corpus.

## Principles

1. **One scalar reference.** Every kernel keeps a portable Rust
   implementation that is the definition of correct behaviour.
2. **Measured, not guessed.** Optimize only what a profile shows. The core
   baseline lives in `examples/bench_core.rs`; DSP benchmarks are added next
   to each module as it becomes complete.
3. **ABI-free dispatch.** Architecture code lives in `#[cfg(target_arch)]`
   submodules and is selected at runtime (`is_aarch64_feature_detected!`,
   `is_x86_feature_detected!`), never by changing the public API.
4. **Same output.** SIMD must be bit-identical where the algorithm is
   integer, and within the documented float tolerance where it is not. The
   conformance tests run both paths (`OPUS_FORCE_SCALAR=1` for the scalar
   build).
5. **No unsafe sprawl.** Intrinsics are isolated in small `unsafe` kernels
   with a safe wrapper; the rest of the decoder stays safe Rust.

## Where the time will go

| Layer | Kernel | Vectorizable | Notes |
| --- | --- | --- | --- |
| Range coder | `decode`/`update` | no | Serial dependency; focus on branch layout, no I/O abstraction |
| Packet | TOC/frame splitting | no | Already ~46 ns/packet, not a bottleneck |
| SILK | LPC synthesis, LTP, NLSF2A, resampler FIR/IIR | yes | i16/i32 dot products; NEON `vmlal`, AVX2 `_mm256_madd_epi16` |
| SILK | excitation/shell decoding | partly | Table lookups dominate |
| CELT | MDCT/FFT | yes | Biggest single win; keep a real FFT with a pre/post rotation |
| CELT | `haar1`, `exp_rotation`, spreading, deemphasis, comb filter | yes | Regular strided loops |
| CELT | PVQ `cwrs` / `cwrsi` | hard | Division-heavy integer code; consider reciprocal tables first |
| CELT | allocation/energy | partly | Mostly control flow and small tables |

## RISC-V RVV

The RVV port targets an RVV 1.0 machine (a SpacemiT K1 was used during
development: **VLEN=256**, 8 cores). Stable Rust has no RVV intrinsics, so kernels are
written with `core::arch::global_asm!`/`asm!` and must be strictly
vector-length agnostic (`vsetvli` with the remaining count in every loop).

Cross-build and run with the uninstalled rider:

```sh
just test-rvv                    # builds locally, scp to $RVV_HOST, runs natively
RVV_HOST=my-board just test-rvv  # any other RVV machine with ssh access
```

which expands to

```sh
triple=riscv64gc-unknown-linux-gnu
CARGO_TARGET_RISCV64GC_UNKNOWN_LINUX_GNU_LINKER=riscv64-unknown-linux-gnu-gcc \
RUSTFLAGS="-C target-feature=+v,+crt-static" \
    cargo test --target $triple --lib --no-run
```

Static glibc linking (`+crt-static`) avoids the local cross-glibc (2.43)
versus k1 glibc (2.40) mismatch.

Findings from the first RVV kernels:

* `cfg(target_feature = "v")` is always false on rustc 1.100 (the feature is
  unstable and not exposed in cfg). RVV code is therefore compiled for every
  `target_arch = "riscv64"` build and dispatched at runtime from the V bit of
  `AT_HWCAP` (`/proc/self/auxv`), with the scalar path as fallback. Vector
  instructions are wrapped in `.option arch, +v` / `.option pop`.
* The K1 traps **misaligned vector accesses as SIGILL**: loads and stores must
  be naturally aligned.
* VLEN independence is proven without qemu by sweeping every tail length
  across every residue class of VLMAX 4..64 (VLEN 64..1024) against a scalar
  model. The board itself is VLEN=256.
* Measured kernels (K1, same binary, explicit kernel vs scalar):
  * CELT output: comb filter 5.4x, overlap 5.3x, `decode_mem` shift 1.5x,
    +2.4% end-to-end. A 2-lane RVV de-emphasis measured 0.85x and was
    rejected.
  * FFT radix-5 butterfly 2.4-3.0x, MDCT post-rotation 1.6-1.8x, TDAC fold
    2.1-2.5x (bit-identical to scalar).
  * SILK: LPC analysis filter 27.9x, resampler quad dot 1.4x (resample
    16->48 kHz end-to-end 384x -> 545x realtime). The single 8-tap dot is
    0.57x but only runs in the <=3-sample remainder of a batch.
  * Spreading rotation was profiled (0.98% for the hottest vq symbol) and is
    a serial `stride == 1` recurrence; left scalar.
* Integration: `just test-rvv` runs the whole library suite natively on the
  K1 - **117 passed, 0 failed** - and the aarch64 suite is 112 passed.
* Cross-VLEN: qemu-user (local `qemu-riscv64` 11.1.3, RVV with VLEN 128..1024)
  runs the full decoder with identical PCM at VLEN 128/256/512/1024 for
  vectors 01 (CELT), 02 (SILK), 05 (hybrid) and 11 (CELT):
  `just test-rvv-qemu`.  The libtest harness itself cannot run under qemu
  (glibc thread-teardown segfault), so the sweep compares whole-decoder PCM
  hashes instead of individual tests.

## Layout

```
src/
  range.rs            scalar only
  silk/
    decoder.rs        scalar reference
    resampler.rs      scalar reference
    arch/             (future) aarch64.rs, x86.rs
  celt/
    mdct.rs, fft.rs   scalar reference
    vq.rs, bands.rs   scalar reference
    arch/             (future) aarch64.rs, x86.rs
```

Each `arch` module exposes the same function signatures as the scalar one.
A small dispatcher in the parent module chooses at runtime.

## Benchmarks

* `examples/bench_core.rs` - packet parsing and range decoding baseline
  (~46 ns/packet and ~17 ns per symbol mix on the development machine).
* `examples/bench_decode.rs` - whole-decoder baseline: **439.9x realtime**
  over the twelve vectors (SILK ~1000x, CELT ~300-500x) on the development
  aarch64 machine.
* Per-module DSP benchmarks to be added with the module completion:
  SILK synthesis and resampler, CELT MDCT and PVQ.
* Report throughput (samples/s) and cycles/sample, not just wall time.

### Measured optimizations

| Kernel | Change | Result |
| --- | --- | --- |
| FFT (n=60/120/240/480) | compile-time specialized stages, unchecked indexing, NEON radix-5 | **1.66-2.30x** per size |
| Inverse MDCT (shift 0-3) | unchecked rotations/TDAC, NEON post-rotation and fold | **1.89-2.29x** |
| Whole decoder | same | **439x -> 495-498x realtime (+13%)**, PCM unchanged (max 1/2/2 LSB on vectors 01/07/11) |
| SILK 8-tap resampler FIR | NEON dot product, scalar fallback | ~2% on SILK-only vectors, bit-exact |
| PVQ `cwrsi` | contiguous monotone row scan, exact u32 norm | **1.92x** microbench (up to 4.3x), +2.3% end-to-end |
| `alg_unquant` | stack pulse vector instead of per-band `Vec` | ~800k allocations removed per 12-vector run |
| Spreading rotation | fused `mul_add` on the serial sweep; hand-written NEON was measured **slower** (0.89-0.95x) and rejected | - |
| CELT de-emphasis | branch/scale hoisting, both channels in one loop (two independent IIR chains), unrolling | share ~11% -> ~5.6%, **+9.3% total** |
| CELT comb filter | NEON 3-tap FIR, window overlap and output, exact per-lane order | share ~4% -> ~1.2% |
| SILK resampler | folded 8-tap polyphase table, NEON pair/quad dot kernels, `iir_fir` write/skip split | `iir_fir` **-47%**, vector 02 +15.8% |
| SILK payload | LPC order monomorphization, NEON LPC analysis filter, interleave rewrite | SILK vectors **+11-14%**, total +2.9% |
| Rejected | 2-lane NEON `up2_hq`, NEON LPC synthesis dot | measured 20% / slower, reverted |

Final whole-decoder result after three optimization rounds: **588-592x
realtime** (439.8x at the start, **+34%**), with PCM output unchanged (CELT
1-2 LSB vs libopus, SILK bit-exact).

## Comparison with libopus

Same machine (aarch64), same packet streams, 48 kHz stereo f32 output, decode
loop only (packets preloaded, no demux).  Rust numbers are `bench_decode`; the
C numbers are `tools/opus_ref_bench.c` linked against either the portable
`Makefile.unix` build or a NEON-enabled meson build of libopus.

| Vector | Rust | libopus C | libopus NEON | Rust / NEON |
| --- | --- | --- | --- | --- |
| 01 | 352.6x | 311.6x | 348.5x | 1.01 |
| 02 | 1673.4x | 1087.6x | 1071.1x | 1.56 |
| 03 | 1343.7x | 916.6x | 900.5x | 1.49 |
| 04 | 1145.2x | 811.7x | 815.2x | 1.40 |
| 05 | 594.8x | 416.5x | 458.2x | 1.30 |
| 06 | 530.7x | 376.4x | 415.5x | 1.28 |
| 07 | 571.9x | 485.6x | 564.1x | 1.01 |
| 08 | 684.2x | 581.4x | 721.5x | 0.95 |
| 09 | 386.5x | 359.5x | 407.6x | 0.95 |
| 10 | 399.7x | 338.8x | 340.5x | 1.17 |
| 11 | 473.4x | 396.2x | 484.4x | 0.98 |
| 12 | 1457.2x | 1030.0x | 1084.4x | 1.34 |
| **total** | **590.6x** | **477.0x** | **525.4x** | **1.12** |

A later re-run after the DRED/extension work measured 577.7-579.7x for the
Rust decoder (vs 590.6x above); treat +/-2% as run-to-run and machine-load
variation.  The Rust decoder is 1.24x the portable C build and 1.12x the
NEON build overall.  The lead is driven by SILK and hybrid vectors; on CELT-heavy
streams libopus NEON is at parity or slightly ahead (08/09/11), which matches
the remaining CELT float residual.  Numbers are single-machine wall clock and
vary a few percent between runs.

### Same comparison on the K1

libopus was built natively on the SpacemiT K1 (portable C; no RVV assembly
exists upstream) and both decoders ran the same packet files
(`examples/bench_packets.rs` for Rust, `tools/opus_ref_bench.c` for C).

| Vector | Rust | libopus C | Rust / C |
| --- | --- | --- | --- |
| 01 | 54.3x | 58.2x | 0.93 |
| 02 | 184.7x | 201.7x | 0.92 |
| 03 | 149.0x | 166.5x | 0.89 |
| 04 | 133.8x | 140.1x | 0.95 |
| 05 | 73.7x | 75.3x | 0.98 |
| 06 | 68.2x | 68.7x | 0.99 |
| 07 | 81.9x | 81.9x | 1.00 |
| 08 | 102.0x | 98.3x | 1.04 |
| 09 | 63.7x | 66.6x | 0.96 |
| 10 | 57.2x | 58.3x | 0.98 |
| 11 | 81.8x | 81.3x | 1.01 |
| 12 | 175.0x | 183.2x | 0.96 |
| **total** | **~85.0x** | **~87.5x** | **0.97** |

On the K1 the decoders are close: Rust is about 3% behind the C reference
overall and ahead only on a few CELT-heavy vectors.  The RVV kernels help,
but the in-order K1 runs simple scalar C loops well, so they do not close the
gap by themselves.

## Acceptance gate for an optimization

1. Correctness: full `cargo test` plus the relevant reference PCM vectors
   unchanged.
2. Speed: benchmark improvement larger than noise, measured with
   `--release` and the same machine state.
3. Code: scalar path untouched (or improved), unsafe isolated, no new
   dependencies.
