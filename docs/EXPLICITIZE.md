# Explicitize report

Scope: the clean-room `av-opus` decoder in this repository (`src/`).
Produced with the `explicitize` skill: find implicit state machines, decide
the smallest change that improves UX/DX/AX, never change behaviour.

All commands below run in this repository (Rust stable, no dependencies).

## 1. Summary

Five meaningful state coordinations were found:

| # | Machine | Location | Decision | Status |
| --- | --- | --- | --- | --- |
| 1 | Opus decoder frame/mode lifecycle | `src/opus_layer.rs` | Light refactor | done |
| 2 | CELT concealment frame kind | `src/celt/mod.rs`, `src/celt/plc.rs` | Leave as-is (already an enum) | no change |
| 3 | CELT phase-inversion setting | `src/celt/mod.rs` | Light refactor | done |
| 4 | SILK channel/rate/mid-only state | `src/silk/mod.rs`, `src/silk/state.rs`, `src/silk/plc.rs` | Leave as-is | no change |
| 5 | Neural PLC concealment state | `src/neural_plc.rs` | Leave as-is | no change |
| 6 | Extension container parser state | `src/extensions.rs` | Leave as-is (already explicit) | no change |

The two light refactors are behaviour-preserving and are covered by the full
conformance suite.

## 2. Per machine

### 1. Opus decoder frame/mode lifecycle

**Location:** `src/opus_layer.rs`
- state: `OpusDecoder` fields (`src/opus_layer.rs:129-160`)
- transition decision: `needs_transition()` (`src/opus_layer.rs:165`), added in
  this pass
- gain application: `apply_output_gain()` (`src/opus_layer.rs:178`), added in
  this pass
- decode paths: `decode_native_parsed()` (`:490`), `conceal_loss_generic()`
  (`:598`), `conceal_into()` (`:673`), `decode_fec_native_parsed()` (`:742`),
  `decode_frame_fec()` (`:829`), `decode_frame()` (`:968`)

**States and transitions**
- Per-packet state: `mode` (last packet mode), `last_config`,
  `last_stream_channels`, `last_frame_size_48k`, plus CELT settings
  (`celt_end_band`, `celt_stream_channels`).
- Per-frame state: `prev_mode`, `redundancy`.
- Transitions: good frame; DTX frame (0 or 1 byte); SILK->CELT redundant frame;
  CELT->SILK redundant frame; transition without redundancy (4 mode pairs);
  loss (`decode_loss_float`); FEC (`decode_float(..., true)`); `reset()`.

**Problems (before the refactor)**
1. The transition predicate was duplicated verbatim in `decode_frame()` and
   `decode_frame_fec()`.
2. `conceal_into()` cleared `self.redundancy` as a hidden side effect, even
   though every caller already managed that state (and `decode_frame` had
   snapshotted `old_red` before calling it).
3. Dead placeholder code (`let _ = idx;`, an empty `if has_red { }` block) and
   the output-gain loop repeated in three places.

**Recommended decision:** Light refactor for clarity (no new types, no
library).
- Extract `needs_transition(mode, prev_mode, redundancy) -> bool` and use it in
  both decode paths.
- Extract `apply_output_gain(gain, buf)`.
- Remove `self.redundancy = false` from `conceal_into()`; callers already set
  `prev_mode`/`redundancy` after the call.
- Remove the dead placeholder code.

**Status:** done.

**Risk:** low. All callers of `conceal_into()` already update `redundancy`
(`decode_frame` at `:1258`, `decode_frame_fec` at `:918`,
`conceal_loss_generic` at `:647`).

**Justification (UX/DX/AX):** the predicate is now defined once, the hidden
mutation is gone, and the state update is visible where it happens - easier to
verify that the four transition cases and redundancy override behave as
`opus-layer.md` section 4 describes.

**Test approach:** covered by the existing conformance tests:
- `tests/conformance.rs` (all 12 vectors, 20,075 final ranges; mixed
  loss/FEC/gain stream)
- `tests/celt.rs`, `tests/silk.rs`, `tests/multistream.rs`

### 2. CELT concealment frame kind

**Location:** `src/celt/mod.rs` (`FrameKind` at `:22`, `CeltDecoder` state at
`:31-51`, `decode()` and `conceal()` at `:437`), `src/celt/plc.rs`
(`conceal_step()` `:39`, `conceal_noise()` `:79`, `conceal_periodic()`
`:142`, `rebuild_overlap_tail()` `:9`).

**States and transitions**
- Explicit `enum FrameKind { None, Normal, Noise, Periodic }` (`last_kind`).
- Alongside it: `loss_duration`, `holdoff`, `rebuild_tail`, `last_frame_units`,
  `stored_period`, `stored_lpc`, `stored_decay`.
- `decode()` -> `Normal`, resets `loss_duration`, `rebuild_tail`, sets
  `last_frame_units = 1 << lm`.
- `conceal_step()` picks noise when `loss_duration >= 40 || start_band != 0 ||
  holdoff` (checked before adding this frame's units), then adds units.
  Noise sets `holdoff = true`, clears `rebuild_tail`; periodic sets
  `rebuild_tail = true`.

**Problems:** the flags are separate fields, but the state is already modelled by
an explicit enum and the transitions mirror `celt/08-plc.md` sections 2-3
exactly. Grouping them would add churn without removing any branch.

**Recommended decision:** Leave as-is.

**Risk:** any change is medium (bitstream-independent but affects concealed
output, covered only by reference hashes).

**Test approach if changed:** `tests/celt.rs` (PLC reset/post-frame test) and
the libopus reference stream in `tests/conformance.rs::loss_fec_gain_stream`.

### 3. CELT phase-inversion setting

**Location:** `src/celt/mod.rs` field at `:40`, `reset()` at `:85`,
`set_phase_inversion_disabled()` at `:104`, use at `:250`.

**States and transitions**
- Previously two booleans: `phase_inversion_configured` and
  `phase_inversion_disabled`.
- Unconfigured state meant "automatic: disabled for one output channel,
  enabled for two". `set_phase_inversion_disabled()` set both. `reset()`
  preserved both.

**Problems:** the pair allowed a meaningless combination and required readers to
know that `configured == false` overrides `disabled` with the channel-count
rule.

**Recommended decision:** Light refactor: replace the pair with
`phase_inversion_disabled: Option<bool>` where `None` = automatic. Reset keeps
the `Option`; the setter stores `Some(disabled)`; `decode()` uses
`unwrap_or(output_channels == 1)`.

**Status:** done.

**Risk:** low; same values in every reachable state.

**Test approach:** `tests/celt.rs` (CELT vectors, mono/stereo paths) and
`tests/conformance.rs` all pass.

### 4. SILK channel / rate / mid-only state

**Location:** `src/silk/mod.rs` (`SilkDecoder` at `:26`, `decode()` `:74`,
`decode_fec()` `:198`, `conceal()` `:345`, `begin_call()` around `:421`),
`src/silk/state.rs` (`PlcState::new_rate` `:80`, `ChannelState` `:107`),
`src/silk/plc.rs` (`after_good()` `:9`, `conceal()` `:126`).

**States and transitions**
- `SilkDecoder`: `stream_channels`, `output_channels`, `last_weights`,
  `last_mid`, `last_side`, `last_mid_only`.
- Per channel (`mid`, `side`): rate (`fs_khz`), `first` (first frame after
  reset), `SignalType`, `loss_count`, resampler state, PLC/CNG state.
- Transitions: mono<->stereo, mid-only resume (resets side channel signal),
  rate change (lazy reset when the channel is next used), loss/recovery,
  LBRR/FEC decode.

**Problems:** several flags must stay in sync (`first`, `last_mid_only`,
`last_weights`, `last_mid/side`, `ChannelState::fs_khz`), and `begin_call()`
does the channel/rate bookkeeping before `decode`/`decode_fec`/`conceal`.
However the state directly mirrors `silk/00-overview.md` sections 3-3.2 and
every transition is pinned by exact PCM hashes of vectors 02/03/04.

**Recommended decision:** Leave as-is. A refactor would be a large rewrite of
bit-exact code with low remaining benefit.

**Risk:** high if changed.

**Test approach:** `tests/silk.rs` (exact hashes), `tests/conformance.rs`
(SILK loss/FEC stream), plus the loss/FEC random-stream comparison against
libopus done during development.

### 5. Neural PLC concealment state

**Location:** `src/neural_plc.rs`:
- `ConcealmentState` (`:1444`): `todo`, `good`, `gap`, `fresh`, `lost`,
  `analyzer`, `pitch_network`, `prediction`, `vocoder`, `recent_features`,
  `dred_queue`, `missing_vectors`, `pending_blocks`.
- Transitions: `append_block()` `:1554`, `good_block()` `:1546`,
  `restart()` `:1531`, `conceal_block()` `:1600`, `NeuralPlc` `:1857`.

**States and transitions**
- `good_block`: append, `good = min(15, good + 1)`, `lost = 0`, `fresh = true`.
- `append_block`: appends a block and bumps `todo` (capped at 15, sets `gap`).
- `conceal_block`: when `fresh`, re-prime from pending blocks, restore or clear
  the prediction state based on `good == 15`, prime two vectors and start the
  vocoder; then one concealed block consumes DRED queue entries or predicted
  vectors and decays `feature[0]` based on `lost`.

**Problems:** five flags plus the optional network objects coordinate the
priming, DRED recovery and fade-in logic. The fields are named after the state
table in `docs/spec/neural-plc.md` section 4, and the transitions are exactly
those of that table.

**Recommended decision:** Leave as-is. If it grows more branches, the next
step would be a `Primed`/`NeedPriming` enum, but currently the spec table is
the clearest description and tests match it.

**Risk:** medium (neural output has no bit-exact oracle without external
weights).

**Test approach:** `tests/dred.rs` and the optional real-weight test with
`OPUS_NEURAL_WEIGHTS`.

### 6. Extension container parser state

**Location:** `src/extensions.rs`: `Kind` (`:31`), `GroupEntry` (`:39`),
`Parser` (`:47`), `parse_area()` (`:125`), `repeat_group()` (`:250`).

**States and transitions:** current frame index, `seen` and `inherited` flag
sets, current group entries, repeat cursor (implicit in the loop). All state is
local to `parse_area` and `repeat_group`; `Kind` is an enum.

**Problems:** none worth new machinery. (`Kind::Padding` and `Kind::Separator`
are never stored in a group, only matched; harmless.)

**Recommended decision:** Leave as-is.

## 3. Prioritized action list

1. **Done** - `OpusDecoder`: extract `needs_transition()`, extract
   `apply_output_gain()`, remove the hidden `redundancy` mutation in
   `conceal_into()`, remove dead placeholder code.
2. **Done** - `CeltDecoder`: replace the two phase-inversion booleans with
   `Option<bool>` (`None` = automatic).
3. **No change** - CELT `FrameKind`/PLC flags (already an explicit enum that
   mirrors the spec).
4. **No change** - SILK channel/rate/mid-only state (spec state table,
   bit-exact conformance).
5. **No change** - `NeuralPlc` concealment state (spec state table).
6. **Optional later** - bundle the 8-9 arguments of `decode_frame` /
   `decode_frame_fec` into a context struct (DX only).
