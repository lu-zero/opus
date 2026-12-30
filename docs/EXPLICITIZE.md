# Explicitize report: implicit state machines

Scope: the whole crate (`src/`), with the decoder state machines as the main
subject. Produced with the `explicitize` skill. No behavior changes are made
here; the action list feeds the quality pass (item 5).

## Summary

Four real multi-state coordinations were found. Two deserve a light refactor,
one a small typed state, and one (the extension iterator) is already an
explicit machine and should be left alone.

| # | Machine | Location | Decision | Risk |
| --- | --- | --- | --- | --- |
| 1 | Frame decode flow | `src/decoder.rs`, `decode_float_inner` | Light refactor: extract a `FramePlan` + `PreviousFrame` | Medium |
| 2 | CELT packet config | `src/celt/decoder.rs`, `Celt::packet` | Light refactor: named struct instead of a 4-tuple | Low |
| 3 | SILK channel/stereo transitions | `src/silk/decoder.rs`, `configure_channels` + `StereoState` | Typed transition enum, keep logic | Medium |
| 4 | Extension container iterator | `src/extensions.rs` | No change (already explicit) | - |

---

## 1. Frame decode flow (`src/decoder.rs`)

**States and transitions**

```
new packet
  ├─ fec?          -> FEC path (SILK LBRR, CELT PLC)
  ├─ frame <= 1B?  -> DTX/PLC path
  └─ normal
       ├─ SILK decode
       ├─ redundancy header? -> celt_to_silk, redundancy_bytes
       ├─ transition?        -> PLC of previous mode, cross-fade
       ├─ CELT decode (adds)
       ├─ redundant CELT decode (before or after main decode!)
       └─ update prev_mode / prev_redundancy / last_range
```

**Coordinating state**: `mode`, `prev_mode`, `prev_redundancy`, `prev_end_band`,
`transition` buffer, `redundant` buffer, `last_range`, plus the SILK/CELT
internal state. The ordering is load-bearing (libopus decodes a CELT->SILK
redundant frame *before* the main CELT frame, and the reverse after it), and
the final range is a XOR of two decoder states.

**Problems**: the decision logic and the side effects are interleaved; a
reader cannot tell which branches are mutually exclusive; adding QEXT/DRED
extensions would add more flags to the same function. Testing a single branch
requires a full packet.

**Recommendation**: keep the decode calls but compute a plan first:

```rust
struct PreviousFrame {
    mode: Option<Mode>,
    redundancy: bool,
    end_band: usize,
}

enum Redundancy {
    None,
    CeltToSilk { bytes: usize },
    SilkToCelt { bytes: usize },
}

struct FramePlan {
    mode: Mode,
    dtx: bool,
    redundancy: Redundancy,
    transition: bool,
    /// Range decoder storage to hide from the main decode.
    redundant_bytes: usize,
}
```

`plan_frame(&self, packet, frame, rd) -> Result<FramePlan>` is pure except for
reading the redundancy header from the range decoder; `decode_float_inner`
then dispatches on the plan. This makes each path independently testable and
keeps the order visible in one place.

**Test approach**: keep the existing 12-vector range/PCM conformance as the
behavioral net, and add plan-level unit tests for crafted packets (redundancy
in both directions, transition in both directions, DTX, FEC).

## 2. CELT packet configuration (`src/celt/decoder.rs`)

**Current state**: `packet: Option<(bool, FrameDuration, Range<usize>, bool)>`,
later destructured as `(stereo, duration, band, celt_only)`.

**Problems**: four positional booleans/ranges are easy to swap; `celt_only` is
derivable from `band.start == 0`; the `Option` silently means "no setup yet"
and `decode_frame` returns `Ok(0)` in that case.

**Recommendation**: a named struct, no new machinery:

```rust
struct PacketConfig {
    stereo: bool,
    duration: FrameDuration,
    band: Range<usize>,
}

// setup() always stores a complete config:
packet: PacketConfig,
```

and make `decode_frame` an error (`Error::InvalidConfig`) if called before
`setup`, instead of silently returning 0.

**Risk**: low. Covered by the CELT conformance vectors.

## 3. SILK channel and stereo transitions (`src/silk/decoder.rs`)

**States**: `channels_api` (1/2), `channels_internal` (1/2),
`channels_internal_prev`, `stereo.pred_prev_q13`, `stereo.side`, mid-only,
stereo-to-mono and mono-to-stereo transitions, resampler handoff.

**Problems**: transitions are encoded as combinations of booleans computed at
different points (`stereo_to_mono` in `configure_channels`, then special cases
in `decode_frame`); the invariants ("side channel reset", "resampler cloned")
are scattered.

**Recommendation**: name the transition once:

```rust
enum ChannelTransition {
    None,
    MonoToStereo { api_stereo: bool },
    StereoToMono,
    ApiOnlyChange,
}
```

computed in one function and matched in `decode_frame`. The existing code is
already close (it computes `stereo_to_mono`), so this is a rename/extract, not
a rewrite.

**Risk**: medium, because it touches bit-exact code. The libopus PCM
comparison (max error 0) must stay green.

## 4. Extension iterator (`src/extensions.rs`)

The iterator is already an explicit machine: every field of libopus's
`OpusExtensionIterator` is named, the two repeat cursors are separate, and
invalid states are `Result` errors. An extra `enum` would only mirror the
reference less closely. **Decision: leave as-is.**

---

## Prioritized action list

1. **CELT `PacketConfig` struct** (low risk, clear DX/AX win).
2. **`FramePlan` extraction in `decoder.rs`** (medium risk, biggest
   readability win, needed before adding QEXT/DRED options).
3. **SILK `ChannelTransition` enum** (medium risk, do with the bit-exact
   comparison as the gate).
4. **No change** for the extension iterator, range coder and multistream
   wrapper.

All three changes are behavior-preserving and can land one at a time with the
full conformance suite after each.

## Implementation status

| # | Recommendation | Outcome |
| --- | --- | --- |
| 1 | CELT `PacketConfig` | **done**: the 4-tuple is a named struct; `decode_frame` returns `InvalidConfig` instead of silently returning 0 before `setup`. |
| 2 | `FramePlan` extraction | **done (light)**: `PreviousFrame`, `Redundancy`, `parse_redundancy()` and `PreviousFrame::needs_transition()` replace the scattered flags. The decode call order is unchanged (it is load-bearing). The missing final transition cross-fade was restored while doing this. |
| 3 | SILK `ChannelTransition` | **no change**: the existing `stereo_to_mono` result plus the documented mono->stereo reset branch already name the transitions; an enum would touch bit-exact code without removing any state. Revisit only if more transitions appear. |
| 4 | Extension iterator | **no change**, as recommended. |

Verification after 1 and 2: full `cargo test --workspace` and
`cargo test --features qext --lib`, plus the 12-vector range/PCM conformance
(all unchanged).

---

# Round 2 (after RVV, DRED audio, multistream/projection)

## Summary

The new code added one real wart, which was fixed, one candidate left for a
later touch, and two state machines that are already explicit enough.

| # | Machine | Location | Decision | Status |
| --- | --- | --- | --- | --- |
| 5 | RVV feature detection | `celt/fft.rs`, `celt/decoder.rs`, `silk/resampler.rs`, `silk/decoder.rs` | Light refactor: one shared detector | **done** |
| 6 | Projection layout | `multistream.rs` | Light refactor: a `Layout` enum instead of `mapping` mutation | proposed |
| 7 | Frame decode flow (round 2) | `decoder.rs` | Leave as-is; already has `PreviousFrame`/`Redundancy` | no change |
| 8 | DRED PLC state | `dred/audio.rs` | Leave as-is; mirrors the reference `LPCNetPLCState` with explicit frame types | no change |

## 5. RVV feature detection (fixed)

Four modules each had their own `AT_HWCAP` reader with a `OnceLock`: `fft.rs`
(`has_rvv`), `celt/decoder.rs` (`riscv_has_vector`), `silk/resampler.rs` and
`silk/decoder.rs` (`rvv_available`). They were behaviorally identical but could
drift, and three of them duplicated the auxv parsing.

Now there is one `crate::arch::has_rvv()` in `src/arch.rs`; all call sites use
it (including the MDCT tests). Verified: aarch64 110 lib tests pass, and the
k1 RVV comparison suite passes (115 tests) so runtime dispatch still selects
the vector kernels.

## 6. Projection layout (proposed)

`MultistreamDecoder` stores `projection: Option<ProjectionMatrix>` and, when a
projection is active, rewrites `mapping.mapping` to the identity. The same
field therefore means "channels from the OpusHead" or "trivial input order"
depending on another field - a classic implicit state.

Suggested shape (behavior preserving):

```rust
enum Layout {
    Direct(Mapping),
    Projection { mapping: Mapping, matrix: ProjectionMatrix },
}
```

Risk: low (covered by `multistream::tests::family2_*`, `family3_*` and
`projection::tests::matches_libopus_projection`). Not applied yet because it is
only a readability win.

## 7-8. Left as-is

`decode_float_inner` is long, but the round-1 extraction plus the
`Redundancy`/`PreviousFrame` types make the order readable, and a full
`FramePlan` rewrite is not worth the risk while it is conformance-exact.
`DredPlc` mirrors a reference C struct field by field with explicit frame
types; inventing a second state model would make the port harder to compare.

## Round 2 action list

1. ~~Consolidate RVV detection~~ (done).
2. `Layout` enum in `MultistreamDecoder` (low risk, when that file is next touched).
3. No change for the frame flow and DRED PLC.
