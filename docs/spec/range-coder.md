# Range decoder

| | |
| --- | --- |
| Status | normative (RFC 6716), except section 8.4 |
| RFC sections | RFC 6716 section 4.1; section 4.3.2.1 (Laplace); section 4.3.4.4 (split angle) |
| Reference | libopus v1.6.1-139-g02ba31e1 |
| Conformance data | `tests/data/range_seed1.txt`, `tests/data/range_seed7.txt` |

This spec describes behaviour only. It contains no reference source code.

All arithmetic is exact integer arithmetic. `/` is truncating division of
non-negative integers. `ilog(x)` is the number of bits needed to write x:
ilog(0) = 0, ilog(1) = 1, ilog(255) = 8, ilog(256) = 9.

**RFC mapping.** Sections 1 to 3: 4.1.1 and 4.1.2.1. Section 4: 4.1.2. Section 5: 4.1.3.
Section 6: 4.1.4 and 4.1.5. Section 7: 4.1.6. Section 8.1: 4.3.2.1.
Sections 8.2 and 8.3: 4.3.4.4, which does not give the distributions.

`[reference]` marks behaviour of the reference decoder that the RFC prose does
not state.

## 1. State

One decoder instance works on the bytes of one Opus frame, never on padding or
on neighbouring frames.

| Field | Meaning |
| --- | --- |
| storage | number of frame bytes visible to the decoder |
| front position | next byte for the range coder, counted from the start |
| back position | bytes already taken for raw bits, counted from the end |
| `rng` | size of the current range, unsigned 32-bit |
| `val` | top of the range minus the coded value, minus one, unsigned 32-bit |
| held byte | last byte read from the front; its low bit is still unused |
| raw window | raw bits fetched from the back but not yet returned |
| `total` | bit counter used by the usage queries (section 7) |
| error flag | set when a decoded integer is out of range |

After every operation, `rng` > 2^23 and `val` < `rng`.

Front and back reads are independent and may overlap. Overlap is normal and is
not an error. A read from either side beyond `storage` gives a zero byte and
does not set the error flag. A front read past the end leaves the front
position at `storage`.

## 2. Initialisation

1. Read the first front byte, b0 (zero for an empty frame).
2. `rng` = 128, `val` = 127 - (b0 >> 1), held byte = b0.
3. `total` = 9. Clear the raw window, the back position and the error flag.
4. Renormalise (section 3).

Step 4 always runs three rounds, so a new decoder has `rng` = 2^31 and
`total` = 33, and has read four front bytes.

## 3. Renormalisation

While `rng` <= 2^23:

1. Add 8 to `total`.
2. Multiply `rng` by 256.
3. Read the next front byte, b. Form an 8-bit value `sym` whose top bit is the
   low bit of the held byte and whose other seven bits are the top seven bits
   of b. The held byte becomes b.
4. `val` = (256 * `val` + (255 - `sym`)) mod 2^31.

## 4. Decoding one symbol

A context has total frequency ft, and gives symbol k the interval
[fl, fh), 0 <= fl < fh <= ft.

**Locate.** With `scale` = `rng` / ft:

    fs = ft - min(val / scale + 1, ft)

The symbol is the one with fl <= fs < fh.

**Update.** With the same `scale` (computed before `rng` changes):

* `val` decreases by scale * (ft - fh).
* `rng` becomes scale * (fh - fl) if fl > 0, and otherwise
  `rng` - scale * (ft - fh).

Then renormalise. The special case for fl = 0 gives the division remainder to
the first symbol. It is required for bit-exact decoding.

ft is at most 2^16 - 1 for this general form. Power-of-two totals up to 2^16
are also safe, because `rng` always exceeds 2^23.

## 5. Special forms

Each gives exactly the same result and the same final state as section 4.
They exist for speed, and an implementation may use section 4 throughout.

* **Power-of-two total**: ft = 2^b, so `scale` = `rng` >> b.
* **Single bit with parameter logp**: ft = 2^logp. Value 0 has the interval
  [0, ft - 1) and value 1 has [ft - 1, ft), so P(1) = 2^-logp. Equivalently,
  let s = `rng` >> logp. The bit is 1 when `val` < s, and then `rng` = s.
  Otherwise the bit is 0, and `val` and `rng` both decrease by s.
* **Inverse cumulative table with parameter ftb**: ft = 2^ftb. Entry k holds
  ft - fh for symbol k. Entries do not increase, and the last is 0. Symbol k
  is the first one for which `val` >= (`rng` >> ftb) * entry[k]. Entries are
  8-bit with ftb <= 8 in the normative codec. The DRED extension needs 16-bit
  entries with ftb = 15; the rule is the same.

The RFC lists contexts as frequencies, such as {f0, f1, ...}/ft. The table
entry k is ft minus the sum f0 + ... + fk. Do not reduce a context to lower
terms: {2, 2}/4 and {1, 1}/2 round differently.

## 6. Raw bits and uniform integers

### 6.1 Raw bits

`bits(n)` returns n bits taken from the end of the frame. The first bit
returned is the least significant bit of the last byte. Bits go upward through
that byte, then continue at the least significant bit of the byte before. The
first bit taken is the least significant bit of the result.

`total` increases by n, not by the number of bytes fetched. `rng` and `val` do
not change. `bits(0)` returns 0 and changes nothing visible. The codec never
needs more than 25 bits in one call.

### 6.2 Uniform integer

`uint(ft)` returns a value in 0..ft-1, for ft >= 2. Let m = ft - 1 and
b = ilog(m).

* **b <= 8**: decode one symbol with total ft where every value has
  frequency 1.
* **b > 8**: let r = b - 8.
  1. Decode a symbol h with total (m >> r) + 1, every value having
     frequency 1.
  2. The result is h * 2^r + bits(r).
  3. If the result exceeds m, the frame is corrupt. Set the error flag and
     return m.

The state after a corrupt value is the state after step 2. Decoding continues
`[reference]`; the caller examines the flag at the end of the frame.

## 7. Bits used

Allocation decisions depend on these values, so they must be exact.

* `tell()` = `total` - ilog(`rng`), in whole bits.
* `tell_frac()`, in 1/8 bit units:
  1. Let l = ilog(`rng`) and r = `rng` >> (l - 16), so 2^15 <= r < 2^16.
  2. Repeat three times: r = (r * r) >> 15; let c = r >> 16 (0 or 1);
     l = 2l + c; r = r >> c.
  3. The result is 8 * `total` - l.

r * r needs 32 unsigned bits.

`tell()` equals `tell_frac()` / 8 rounded up. For a new decoder, `tell()` is 1
and `tell_frac()` is 8.

Reading past the end of the frame keeps increasing both values, so they can
exceed 8 * `storage`. The caller compares them with its budget.

An equivalent form of `tell_frac()` replaces the loop with a threshold per
eighth of an octave. Any such shortcut must match the loop for all 2^15
values of r.

## 8. CELT helpers

### 8.1 Laplace-distributed integer

Used for coarse energy. Parameters: f0, the frequency of value 0, and `decay`,
both on a scale where the total is 2^15.

Every magnitude k >= 1 has a weight w(k). The values -k and +k each have the
frequency w(k) + 1.

    w(1)   = ((2^15 - 32 - f0) * (2^14 - decay)) >> 15
    w(k+1) = (2 * w(k) * decay) >> 15

When w reaches 0 it stays 0, so distant values have frequency 1 each.

The intervals are laid out from 0 upward in the order 0, -1, +1, -2, +2, and
so on. Therefore:

* value 0 occupies [0, f0);
* with L(1) = f0 and L(k+1) = L(k) + 2 * (w(k) + 1), value -k starts at L(k)
  and +k starts at L(k) + w(k) + 1.

Locate fs with ft = 2^15, find the value whose interval contains it, and
update with that interval. Clip the interval's upper end to 2^15.

In the tail, where w(k) = 0, the magnitude can be computed directly as
k + (fs - L(k)) / 2 instead of by stepping.

### 8.2 Split angle, triangular distribution

Values 0..q with q even; let h = q / 2. Value k has the frequency
min(k + 1, q + 1 - k). The total is (h + 1)^2. Lower interval ends:

* k <= h: k(k + 1) / 2
* k > h: (h + 1)^2 - (q + 1 - k)(q + 2 - k) / 2

A closed form for k uses an exact integer square root. With fs located:

* if fs < h(h + 1) / 2: k = (isqrt(8 fs + 1) - 1) / 2
* otherwise: k = (2(q + 1) - isqrt(8((h + 1)^2 - fs - 1) + 1)) / 2

isqrt rounds down. A floating-point square root is not acceptable unless it is
proven exact for the whole input range.

### 8.3 Split angle, step distribution

Values 0..q with q even; let h = q / 2. Values 0..h have frequency 3 and
values h+1..q have frequency 1. The total is 3(h + 1) + h. Lower interval ends:

* k <= h: 3k
* k > h: 3(h + 1) + (k - h - 1)

The CELT band spec says when each distribution applies. The third choice there
is `uint(q + 1)`.

### 8.4 Laplace variant with an explicit zero probability

Status: experimental, used only by DRED. Not in RFC 6716.

Parameters p0 and `decay`, both out of 2^15.

1. Decode a sign class with a 16-bit inverse table and ftb = 15. The entries
   are z, z / 2, 0, where z = 2^15 - p0. Class 0 is value 0 and ends the
   decode; class 1 is positive; class 2 is negative.
2. Build an 8-entry table with ftb = 15. Entry 0 is max(7, decay). Entry i for
   i = 1..6 is max(7 - i, (entry[i-1] * decay) >> 15). Entry 7 is 0.
3. Start the magnitude at 1. Decode a symbol with this table and add it.
   Repeat as long as the symbol is 7.

## 9. Operations on a live decoder

* **Shrink**: reduces `storage` by a number of bytes. Used when the end of an
  Opus frame holds a redundant CELT frame. Later raw bits come from the new
  end, and range-coder reads past the new end give zeros. It must happen
  before any raw bits are read. `total`, `rng` and `val` do not change.
* **Skip to end**: raises `total` so that `tell()` equals 8 * `storage`. CELT
  does this after a silence flag, so every later "is there room" test fails.
  `rng` does not change.
* **Final range**: the value of `rng` after the last symbol. Comparing it with
  the encoder's value checks that the whole frame was parsed identically.

## 10. Test expectations

Each `range_seed*.txt` file lists operations and then the bytes to decode:

| Line | Operation and expected result |
| --- | --- |
| `seed <n>` | generator seed, informative |
| `u <ft> <v>` | uint(ft) = v |
| `b <n> <v>` | bits(n) = v |
| `i <v>` | inverse table {2, 1, 0} with ftb = 2 gives v |
| `l <f0> <decay> <v>` | Laplace value v |
| `data <hex>` | the 4096-byte buffer |

The error flag must be clear at the end. The files do not cover the usage
queries, sections 8.2 to 8.4, section 9 or corrupt input. Add tests for:

* an empty frame: `rng` = 2^31, `val` = 2^31 - 1, tell() = 1, tell_frac() = 8;
* tell() = ceil(tell_frac() / 8) after every operation;
* each form in section 5 against section 4, including the final state;
* the closed forms in section 8.2 against a search, for every even q used;
* overlapping front and back reads in a 1-byte and a 2-byte frame.

## 11. Worked trace

Input: the 6 bytes `5a c3 91 e6 78 02`. Values are after each operation,
including renormalisation.

| Operation | Result | rng | val | total | tell | tell_frac |
| --- | --- | --- | --- | --- | --- | --- |
| initial state |  | 2147483648 | 1386100492 | 33 | 1 | 8 |
| Bit(1) | 0 | 1073741824 | 312358668 | 33 | 2 | 16 |
| table {25, 23, 2, 0}, ftb 5 | 2 | 704643072 | 245249804 | 33 | 3 | 21 |
| uint(6) | 3 | 117440512 | 10368780 | 33 | 6 | 42 |
| bits(3) | 2 | 117440512 | 10368780 | 36 | 9 | 66 |
| Laplace, f0 = 9216, decay = 8128 | -4 | 664272896 | 656084163 | 44 | 14 | 110 |
| uint(1000) | 12 | 680215296 | 624583166 | 54 | 24 | 190 |
| Bit(3) | 0 | 595188384 | 539556254 | 54 | 24 | 191 |
