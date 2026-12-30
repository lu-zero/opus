# Packet framing

| | |
| --- | --- |
| Status | normative (RFC 6716) |
| RFC sections | RFC 6716 section 3 and Appendix B; RFC 8251 (padding-length fix) |
| Reference | libopus v1.6.1-139-g02ba31e1 |
| Conformance data | `tests/data/packet_reference.txt` |

This spec describes behaviour only. It contains no reference source code.
Where the RFC is silent and the behaviour comes from the reference decoder,
the text is tagged `[reference]`.

**RFC mapping.** Section 2: 3.1. Section 3: 3.2.1. Section 4.1: 3.2.2 to 3.2.4.
Section 4.2: 3.2.5. Section 6: Appendix B. Section 8: 3.4.

## 1. Terms

* **N**: number of bytes handed to the parser.
* **Packet**: TOC byte, optional header bytes, frame data, optional padding.
* **Frame**: the compressed data of one Opus frame, 0 to 1275 bytes.
* **Regular framing**: the packet is exactly the N bytes supplied.
* **Self-delimited framing**: the packet carries its own length and may be
  followed by unrelated bytes. N is then only an upper bound.

Bit numbers below count from the least significant bit (bit 0). The RFC
diagrams number bits from the most significant one.

The framing kind cannot be detected from the bytes. The caller selects it.

## 2. TOC byte

| Bits | Field | Meaning |
| --- | --- | --- |
| 7..3 | config | mode, bandwidth, frame duration (table below) |
| 2 | s | 0 = mono, 1 = stereo |
| 1..0 | c | frame count code, 0 to 3 |

| config | Mode | Bandwidth | Durations in ms, in config order |
| --- | --- | --- | --- |
| 0-3 | SILK-only | NB | 10, 20, 40, 60 |
| 4-7 | SILK-only | MB | 10, 20, 40, 60 |
| 8-11 | SILK-only | WB | 10, 20, 40, 60 |
| 12-13 | Hybrid | SWB | 10, 20 |
| 14-15 | Hybrid | FB | 10, 20 |
| 16-19 | CELT-only | NB | 2.5, 5, 10, 20 |
| 20-23 | CELT-only | WB | 2.5, 5, 10, 20 |
| 24-27 | CELT-only | SWB | 2.5, 5, 10, 20 |
| 28-31 | CELT-only | FB | 2.5, 5, 10, 20 |

CELT-only has no MB entry.

Samples per frame and channel at 48 kHz: 2.5 ms = 120, 5 ms = 240,
10 ms = 480, 20 ms = 960, 40 ms = 1920, 60 ms = 2880. Other output rates
(8, 12, 16, 24 kHz) scale exactly; every combination is an integer.

All frames of a packet share the TOC configuration.

## 3. Frame length field

A length field takes one or two bytes:

| First byte `a` | Field size | Length |
| --- | --- | --- |
| 0 | 1 | 0: no data for this frame (DTX or lost) |
| 1..251 | 1 | `a` |
| 252..255 | 2 | `a + 4*b`, where `b` is the second byte |

The largest value is 1275. A field that needs a byte that is not available
makes the packet invalid. A length of 0 is legal in every mode.

## 4. Header layout

The parser reads fields in this order. "Remaining" means bytes not yet
consumed and not reserved for padding.

1. TOC byte.
2. Code 3 only: the frame count byte.
3. Code 3 with the padding flag: the padding length bytes.
4. Code 2: one length field, for frame 1.
   Code 3 VBR: M-1 length fields, for frames 1 to M-1.
5. Self-delimited framing only: one more length field (section 6).
6. Frame data, all frames in order with no gaps.
7. Padding bytes.

### 4.1 Codes 0, 1 and 2 (regular framing)

* **Code 0**: one frame, using all remaining bytes. It may be empty.
* **Code 1**: two frames of equal size. The remaining byte count must be even;
  each frame gets half.
* **Code 2**: two frames. Frame 1 has the coded length, which must not exceed
  the bytes remaining after its length field. Frame 2 gets the rest and may be
  empty.

These codes have no padding.

### 4.2 Code 3

Frame count byte:

| Bits | Field | Meaning |
| --- | --- | --- |
| 7 | v | 1 = VBR, 0 = CBR |
| 6 | p | 1 = padding present |
| 5..0 | M | number of frames |

M must be at least 1, and M times the frame duration must not exceed 120 ms
(5760 samples at 48 kHz). M is therefore at most 48.

**Padding length.** When p = 1, read bytes until one is not 255. Each 255
adds 254 to the padding size and means that another byte follows. The final
byte (0..254) adds its own value. The length bytes are header bytes and are
not included in the padding size. The packet is invalid when:

* a padding length byte is needed and no byte remains, or
* the padding size exceeds the bytes remaining after the length bytes.

Subtract each contribution from the remaining count as it is read, and stop
once the count goes negative. Summing into a separate counter that can
overflow is the defect RFC 8251 corrects.

The padding is the last part of the packet. Its content must never make the
packet invalid: any byte values are accepted. It may hold extensions, see
[extensions.md](extensions.md).

**CBR (v = 0), regular framing.** The remaining bytes must be an exact
multiple of M. Each frame gets an equal share, which may be 0.

**VBR (v = 1).** Read M-1 length fields. After each one, the length just read
must not exceed the bytes then remaining. The total of all M-1 lengths must
not exceed the bytes remaining after the last length field. In regular
framing, frame M gets what is left and may be empty. With M = 1 there are no
length fields.

## 5. Size limit

No frame may exceed 1275 bytes. Coded lengths cannot exceed it. In regular
framing, check the implicit sizes too: code 0, both frames of code 1, the
second frame of code 2, every frame of code 3 CBR, and the last frame of
code 3 VBR.

## 6. Self-delimited framing

One extra length field (section 3) sits immediately before the frame data:

| Packet | The extra field gives |
| --- | --- |
| Code 0 | the size of the only frame |
| Code 1 | the size of each of the two frames |
| Code 2 | the size of frame 2 |
| Code 3 CBR | the size of every frame |
| Code 3 VBR | the size of frame M |

Differences from regular framing:

* The parity rule of code 1 and the multiple-of-M rule of code 3 CBR do not
  apply. Instead, frame count times coded size must fit in the bytes
  remaining after the extra field.
* For code 2 and code 3 VBR, the extra field and all frame sizes together
  must fit in the available bytes.
* The padding size is checked against, and reserved from, all N supplied
  bytes. This happens before the extra field is read.
* Bytes after the end of the packet are not an error. The caller needs the
  packet's total size to find what follows.

Total size = header bytes + sum of frame sizes + padding size. The padding
follows the last frame directly; it is not at the end of the N supplied bytes.

In a multistream packet, every stream except the last uses self-delimited
framing, and the last uses regular framing on the bytes that are left.

## 7. Parser results

| Result | Meaning |
| --- | --- |
| TOC | the raw byte |
| frame count | 1 to 48 |
| frame sizes | one per frame, 0 to 1275 |
| payload offset | offset of the first frame's data, equal to the header size |
| padding | position and size of the padding (size 0 when absent) |
| packet size | total size as defined in section 6 |

In regular framing the packet size always equals N.

## 8. Validity rules

RFC 6716 names the rules for regular framing R1 to R7. Breaking any of them
makes the whole packet invalid. No frame of an invalid packet is decoded, and
decoder state must not change `[reference]`.

| Rule | Requirement |
| --- | --- |
| R1 | N is at least 1 |
| R2 | no implicit frame size above 1275 |
| R3 | code 1: N is odd |
| R4 | code 2: complete length field, and frame 1 fits |
| R5 | code 3: M is at least 1 and the total duration is at most 120 ms |
| R6 | code 3 CBR: N is at least 2, padding fits, remainder is a multiple of M |
| R7 | code 3 VBR: all headers, the M-1 coded frames and the padding fit |

Parsing does not modify its input, and never reads beyond N bytes.

## 9. Queries that do not parse the whole packet

* **Frame count**: code 0 gives 1; codes 1 and 2 give 2; code 3 gives M from
  the second byte and is an error if N < 2. This query does not reject
  M = 0 or a packet that is otherwise malformed `[reference]`.
* **Duration**: frame count times samples per frame. More than 120 ms is an
  error.

## 10. Worked cases

Bytes are hexadecimal; `xx` is any data byte. Config 1 (TOC `08`..`0b`) is
SILK NB, 20 ms, mono.

| Bytes | Framing | Result |
| --- | --- | --- |
| (none) | either | invalid, R1 |
| `08` | regular | 1 frame: 0 |
| `08` | self-delimited | invalid, length field missing |
| `08 00 xx` | self-delimited | 1 frame: 0; packet size 2 |
| `09 xx` | regular | invalid, R3 |
| `09 01 xx xx xx` | self-delimited | 2 frames: 1, 1; packet size 4 |
| `0a` | regular | invalid, R4 |
| `0a 00` | regular | 2 frames: 0, 0 |
| `0a 01` | regular | invalid, R4 |
| `0a fc` | regular | invalid, R4 (second length byte missing) |
| `0b` | regular | invalid, R6/R7 |
| `0b 00` | regular | invalid, R5 (M = 0) |
| `0b 07` | regular | invalid, R5 (140 ms) |
| `0b 02 xx xx xx` | regular | invalid, R6 (3 is not a multiple of 2) |
| `0b 41 01 xx 00` | regular | 1 frame: 1; payload offset 3; padding 1 |
| `0b 41 ff` | regular | invalid, padding length unfinished |
| `0b 82 01 xx xx xx` | regular | 2 frames: 1, 2; payload offset 3 |

## 11. Test expectations

`packet_reference.txt` has two lines per input, `p` for regular and `s` for
self-delimited framing:

    p <hex> err
    p <hex> ok <toc> <payload offset> <count> <size>...
    s <hex> err
    s <hex> ok <toc> <payload offset> <count> <packet size> <padding size> <size>...

An empty packet leaves the hex field empty, so split on single spaces. Inputs
are at most 95 bytes, so the corpus does not reach the 1275-byte limit or
multi-byte padding lengths in valid packets. Add cases for:

* code 0 with N = 1276 (valid) and N = 1277 (invalid);
* code 1 with N = 2551 (valid) and N = 2553 (invalid);
* padding length bytes `ff 00` (254 bytes of padding) and `ff 01` (255);
* 48 frames of 2.5 ms (valid) and 49 (invalid).
