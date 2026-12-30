# CELT overview

| | |
| --- | --- |
| Status | normative (RFC 6716), updated by RFC 8251; concealment is not normative |
| RFC sections | 6716 section 4.3 (decoder), 4.4 (concealment); 8251 sections 8 (band energy cap), 9 (hybrid folding), 10 (mono downmix) |
| Reference | libopus v1.6.1-139-g02ba31e1, floating-point build, no QEXT, no deep PLC |

These specs describe behaviour only. They contain no reference source code.

| Spec | Covers |
| --- | --- |
| [01-mode-tables.md](01-mode-tables.md), [tables.json](tables.json) | constants and tables |
| [02-decoder-frame.md](02-decoder-frame.md) | order and conditions of every symbol, state updates |
| [03-energy.md](03-energy.md) | band energies, anti-collapse |
| [04-allocation.md](04-allocation.md) | bit allocation |
| [05-pvq.md](05-pvq.md) | pulse vectors and spreading |
| [06-bands.md](06-bands.md) | band splitting, stereo, folding |
| [07-synthesis.md](07-synthesis.md) | inverse MDCT, post-filter, de-emphasis |
| [08-plc.md](08-plc.md) | packet loss concealment |
| [09-qext.md](09-qext.md) | quality extension and 96 kHz output, experimental |

## 1. Conventions

**Tags.** `[reference]` marks behaviour taken from the reference decoder that
the RFC prose does not state, or states differently. All such items are needed
to match the reference. `[quality]` marks behaviour that affects only the
output of concealed or damaged frames.

**Two kinds of arithmetic.**

* *Exact*: everything that decides what is read from the bitstream. That
  covers the symbol conditions, 02 to 06 except sample values, and the noise
  generator. Use signed 32-bit integers unless told otherwise. One wrong unit
  desynchronises the rest of the frame.
* *Real*: energies, spectra and samples. The reference uses 32-bit floats.
  Results need not be bit-identical; RFC 6716 section 6 defines the accepted
  tolerance. No bitstream decision depends on a real value.

**Operators.** `/` truncates toward zero. `>>` is an arithmetic shift, so it
rounds toward minus infinity. `ilog` is defined in
[range-coder.md](../range-coder.md). `mulr(a, b)` = (a * b + 16384) >> 15, with
a and b taken as signed 16-bit values.

**Bit units.** Budgets are counted in eighths of a bit, written *e8*. 8 e8 is
one bit.

## 2. Glossary

| Term | Meaning |
| --- | --- |
| LM | frame size code: 0, 1, 2, 3 for 2.5, 5, 10, 20 ms |
| M | 2^LM, the number of 2.5 ms blocks in the frame |
| N (frame) | 120 * M, samples per channel at 48 kHz |
| N (band) | number of coefficients of one channel in the band or partition |
| C | channels coded in the stream, 1 or 2 |
| CC | channels output by the decoder, 1 or 2 |
| band | group of adjacent MDCT coefficients, 21 in total |
| start, end | first coded band, and one past the last coded band |
| B | number of interleaved time blocks in a band: M for transient frames, otherwise 1 |
| K | number of pulses in a PVQ vector |
| theta | angle that divides energy between two halves of a split |
| shape | the coefficients of a band, scaled to unit energy |
| folding | filling a band that got no pulses with a copy of a lower band |
| collapse mask | one bit per time block, set if the block has non-zero content |
| balance | bits not used by earlier bands, passed on to later ones |

## 3. Configuration from the Opus layer

| Packet mode and bandwidth | start | end |
| --- | --- | --- |
| CELT-only NB | 0 | 13 |
| CELT-only WB | 0 | 17 |
| CELT-only SWB | 0 | 19 |
| CELT-only FB | 0 | 21 |
| Hybrid SWB | 17 | 19 |
| Hybrid FB | 17 | 21 |

CELT always works at 48 kHz internally. The output rate divides by D = 1, 2,
3, 4 or 6 for 48, 24, 16, 12 or 8 kHz.

In hybrid mode, CELT continues with the range decoder that SILK has already
used, and its output is added to the SILK output. In CELT-only mode, CELT
starts the range decoder itself and overwrites the output.

## 4. Decoder state

| State | Size | Reset value |
| --- | --- | --- |
| output history | 2048 samples per output channel | 0 |
| overlap tail | 60 values per output channel (07 section 3) | 0 |
| energy E | 2 x 21 | 0 |
| energy one frame back, E1 | 2 x 21 | -28 |
| energy two frames back, E2 | 2 x 21 | -28 |
| background energy Ebg | 2 x 21 | 0 |
| post-filter period, gain, tapset: current and previous | 2 sets | 0 |
| de-emphasis memory | 1 per output channel | 0 |
| noise seed | unsigned 32-bit | 0 |
| concealment state | see 08 | see 08 |

Energies always exist for two channels, even in a mono decoder.

## 5. Order of work in a frame

1. Read the header symbols, coarse energy, time-frequency flags, spread,
   boosts and trim (02).
2. Compute the allocation, which also reads the skip, intensity and dual
   stereo symbols (04).
3. Read fine energy (03).
4. Read all band shapes (06, 05).
5. Read the anti-collapse bit and the final energy bits (02, 03).
6. Apply anti-collapse (03).
7. Synthesise: scale the bands, inverse MDCT, overlap-add (07).
8. Post-filter (07).
9. Update the energy history (02), and take the final range as the new seed.
10. De-emphasise and output (07).

## 6. Known problems in the RFC prose

The prose of RFC 6716 differs from its own tables and from the reference in
these places. The value in the last column is correct.

| Topic | RFC prose | Correct |
| --- | --- | --- |
| trim distribution, section 4.3.3 | 12 entries, starting 1, 1, 2 | {2, 2, 5, 10, 22, 46, 22, 10, 5, 2, 2}/128 |
| post-filter octave | "between 0 and 6" | 0 to 5 |
| post-filter equation | y(n-T+1) and y(n-T+2) each added twice | y(n-T+1) + y(n-T-1) and y(n-T+2) + y(n-T-2) |
| time-frequency flags, transient | {15, 1}/15 | {15, 1}/16 |
| intensity reservation | ilog2(end - start) bits | the table in 04 section 2 |
| skip and dual stereo reservations | total "greater than 8" | 8 or more |
