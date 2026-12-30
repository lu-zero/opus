# Extension container

| | |
| --- | --- |
| Status | experimental (not in RFC 6716) |
| Reference | libopus v1.6.1-139-g02ba31e1, `src/extensions.c` |
| Wire format | a list of entries in the padding of a code 3 packet |
| Conformance data | `tests/data/extension_reference.txt` |

This spec describes behaviour only. It contains no reference source code.

A decoder without extension support skips the padding and still decodes the
base audio. An error in the extension area must not make the packet invalid
or stop the base frames from being decoded.

**Setting.** Let the application turn off the extensions that change the decoded
audio (QEXT). RFC 6716 allows any value in the padding, so old or random padding
can look like an extension. This happens in the official test vectors: with QEXT
on, packets 1826 and 2082 (counted from 0) of vector 01 contain a payload with
id 124 by chance. Their final range then differs from the stored one, and the
16-bit output differs by up to 126 in 4 packets. The other vectors are not
affected.

* Run the official vectors with extensions off. All final ranges then match.
* The reference, when built with QEXT, has them on by default. `[reference]`
* This spec recommends off by default, since QEXT is experimental and its id is
  not in a published standard. An application that expects QEXT turns it on.
* The setting does not affect DRED, which the application asks for separately.

## 1. Input

* The padding bytes found by the packet parser, without the padding length
  bytes. See [packet-framing.md](packet-framing.md).
* F, the number of frames in the packet, 0 to 48.
* Optionally a frame limit X <= F. The caller does not want extensions for
  frames X and above. Without a limit, X = F.

Empty padding means no extensions. So does F = 0.

## 2. Entries

An entry starts with an ID byte: **id** = byte >> 1, **L** = byte & 1.

| id | L = 0 | L = 1 |
| --- | --- | --- |
| 0 | padding: this byte and all that follow are ignored | padding: only this byte |
| 1 | next frame | one more byte follows: the frame increment, 0..255 |
| 2 | repeat (section 5) | repeat (section 5) |
| 3..31 | short extension, no payload | short extension, 1 payload byte |
| 32..127 | long extension, payload is all bytes that follow | long extension with a coded length |

**Coded length.** Read bytes up to and including the first that is not 255.
The length is the sum of all bytes read, the 255s included. The payload
follows. Note the difference from the packet padding length, where 255 counts
as 254.

| Length bytes | Payload size |
| --- | --- |
| `00` | 0 |
| `fe` | 254 |
| `ff 00` | 255 |
| `ff 01` | 256 |

The area is invalid when a required byte is missing or a payload runs past the
end of the area.

Known payload ids:

| id | Name |
| --- | --- |
| 124 | QEXT, CELT quality extension |
| 126 | DRED, deep redundancy (temporary id) |

Report extensions with other ids to the caller, or ignore them. They are not
errors.

## 3. Output

Each extension has a frame index, an id and a payload. Padding, separators and
repeat entries are not reported. A repeated extension is reported once for
each frame it applies to.

The order is bitstream order. Because of repeats, this is not always frame
order.

Extensions found before an error stay valid. After an error nothing more is
reported, and asking again gives the same error.

## 4. Frame index and groups

The current frame starts at 0. A **group** is the run of entries that a repeat
entry copies. The first group starts at the beginning of the area.

A separator (id 1):

* with L = 0, adds 1 to the current frame;
* with L = 1, adds the increment. An increment of 0 does nothing at all: it
  does not start a new group.

After adding, a current frame of F or more is an error, even if a lower limit
X applies. If the current frame is X or more but below F, parsing ends
without an error. Otherwise a new group starts after the separator.

## 5. Repeat

A repeat entry in frame c applies the current group to every frame from c+1
to F-1. The entry is its ID byte only. The payloads for the repeated
extensions follow it, without ID bytes.

For each frame from c+1 to F-1, in order, go through the entries of the group
in order:

1. Skip padding entries and separators with increment 0. They have no bytes in
   the repeated data.
2. If the entry is a short extension with L = 0, apply the duplicate rule
   (section 6). It has no bytes in the repeated data either way.
3. Otherwise read a new payload, using the id and L of the original:
   * short with L = 1: one byte;
   * long: length bytes, then the payload, except as described below.
4. Report the extension for this frame. If the frame is X or more, consume the
   bytes but do not report it.

**Open-ended last payload.** If the repeat entry has L = 0, the last long
extension of the group, in frame F-1 only, has no length bytes. Its payload
is all remaining bytes except the last T. T is the number of short extensions
with L = 1 that come after that long extension in the group; their payload
bytes are the last T. If fewer than T bytes remain, the area is invalid.

If the repeat entry has L = 1, every long payload has length bytes.

The group never contains a long extension with L = 0, because such an
extension uses the rest of the area.

**After the repeat:**

* A new group starts after the repeated data.
* With L = 1, the current frame stays c.
* With L = 0, the current frame becomes c+1. If that is X or more, the rest of
  the area is ignored without an error. Otherwise parsing continues in
  frame c+1.

A repeat in the last frame has no frames to fill. The rules above still apply:
with L = 0 everything after it is ignored; with L = 1 only the group changes.

## 6. Duplicate short extensions

A short extension with L = 0 is only a flag. Within one frame, report each id
at most once and ignore later copies. Short extensions with L = 1 and long
extensions may appear several times, and each one is reported.

Keep two sets of ids:

* **seen**: flags seen in the current frame;
* **inherited**: flags that earlier repeats have already given to all later
  frames.

Both start empty.

* A directly coded flag is ignored if it is in *seen*. Otherwise report it and
  add it to *seen*.
* While repeating, each target frame starts with a fresh copy of *inherited*,
  as it was before this repeat. A flag in that copy is ignored. Otherwise
  report it and add it to the copy. For frames X and above, the flag still
  goes into the copy.
* When a repeat ends, *inherited* becomes equal to *seen*.
* When a separator changes the frame, *seen* becomes equal to *inherited*.

A repeat with L = 0 moves to the next frame without changing *seen*; it
already equals *inherited* at that point.

## 7. Worked cases

Bytes are hexadecimal. Results are `frame:id:payload`.

| F | Bytes | Result |
| --- | --- | --- |
| 1 | `41 02 aa bb` | 0:32:aabb |
| 1 | `40 aa bb` | 0:32:aabb |
| 1 | `41 03 aa bb` | error, payload too long |
| 1 | `06 06` | 0:3: (the second is a duplicate) |
| 1 | `07 11 07 22` | 0:3:11, 0:3:22 |
| 1 | `02 06` | error, frame 1 does not exist |
| 2 | `02 06` | 1:3: |
| 3 | `03 02 06` | 2:3: |
| 1 | `01 06 00 ff` | 0:3: |
| 3 | `06 04` | 0:3:, 1:3:, 2:3: |
| 2 | `07 11 05 22 08` | 0:3:11, 1:3:22, 0:4: |
| 2 | `41 01 aa 04 bb cc` | 0:32:aa, 1:32:bbcc |
| 2 | `41 01 aa 07 11 04 bb cc 22` | 0:32:aa, 0:3:11, 1:32:bbcc, 1:3:22 |
| 2 | `41 01 aa 05 01 bb` | 0:32:aa, 1:32:bb |

## 8. Test expectations

`extension_reference.txt` has one case per line:

    ok <F> <hex> | <frame>:<id>:<payload hex>,... ; count <n>
    bad <F> <hex> <code> | <extensions found before the error>

The generator only makes valid areas and areas cut short by 1 to 3 bytes.
Add tests for explicit padding entries, increments of 0, duplicate flags
across repeats, more than one repeat in an area, and a limit X below F.
