# CELT constants and tables

| | |
| --- | --- |
| Status | normative (RFC 6716) |
| RFC sections | 6716 sections 4.3, 4.3.2.1, 4.3.3, 4.3.4 |
| Reference | libopus v1.6.1-139-g02ba31e1 |

Exact values are in [tables.json](tables.json). Each key named below is an
array in that file, stored in row order. Tables given by a formula here are
not in the file.

## 1. Constants

| Name | Value |
| --- | --- |
| short block size | 120 samples |
| overlap | 120 samples |
| bands | 21 |
| output history | 2048 samples |
| shortest post-filter period | 15 |
| most fine energy bits per band and channel | 8 |
| de-emphasis coefficient | 0.8500061035 (27853 / 32768) |

## 2. Tables in tables.json

| Key | Shape | Meaning |
| --- | --- | --- |
| `band_edges` | 22 | first coefficient of each band for LM = 0, and the end of the last band. Multiply by M for longer frames |
| `log_width` | 21 | log2 of the band width at LM = 0, in e8, rounded as the codec needs it |
| `alloc` | 11 x 21 | static allocation, 1/32 bit per coefficient. Row = quality, column = band |
| `caps` | 4 x 2 x 21 | allocation limit, indexed by LM, C - 1, band |
| `cost_index` | 5 x 21 | start of a cost list in `cost_data`, indexed by L + 1, band. -1 = none |
| `cost_data` | 392 | cost lists, see section 3 |
| `energy_model` | 4 x 2 x 42 | Laplace parameters, indexed by LM, intra flag, then pairs per band |
| `energy_mean` | 21 | mean log energy per band, in units of 1/16 |
| `tf_adjust` | 4 x 8 | time-frequency change, indexed by LM, then 4 * transient + 2 * tf_select + flag |
| `intensity_cost` | 24 | cost in e8 of coding a value among n + 1, indexed by n |

Coefficients from 100 * M up to the end of the frame belong to no band and are
always zero.

## 3. Pulse cost lists

A band partition has a level L from -1 to 3. A whole band has L = LM, and each
split lowers L by one. The partition size is width * 2^L, with the width taken
from `band_edges`; at L = -1 this is half the width.

The list for (L, band) starts at `cost_data[cost_index[L + 1][band]]`:

* element 0 is Q, the largest usable pulse index;
* element q, for q = 1..Q, is the cost of pulse index q in e8, minus 1.

Define cost(0) = 0 and cost(q) = element q + 1.

A pulse index q stands for this number of pulses:

    pulses(q) = q                                  for q < 8
    pulses(q) = (8 + (q mod 8)) * 2^(q / 8 - 1)    for q >= 8

So the usable counts are 0 to 8, 9, 10, ... 16, 18, 20, ... 32, 36 and so on.

The cost is 8 * log2(V(N, K)) rounded up to an integer, with V from
[05-pvq.md](05-pvq.md). There is one exception: N = 11, K = 9 costs 178, not 177.
Use the table values; this relation is a check on them.

## 4. Energy model

For band i, let j = min(i, 20). The pair at 2j and 2j + 1 gives the Laplace
parameters: f0 = first * 128, decay = second * 64.

## 5. Fixed distributions

| Symbol | Frequencies | Inverse table | ftb |
| --- | --- | --- | --- |
| spread | {7, 2, 21, 2}/32 | 25, 23, 2, 0 | 5 |
| trim | {2, 2, 5, 10, 22, 46, 22, 10, 5, 2, 2}/128 | 126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0 | 7 |
| tapset | {2, 1, 1}/4 | 2, 1, 0 | 2 |
| small energy | {2, 1, 1}/4 | 2, 1, 0 | 2 |

## 6. Post-filter taps

| Tapset | g0 | g1 | g2 |
| --- | --- | --- | --- |
| 0 | 0.3066406250 | 0.2170410156 | 0.1296386719 |
| 1 | 0.4638671875 | 0.2680664062 | 0 |
| 2 | 0.7998046875 | 0.1000976562 | 0 |

## 7. Window

For n = 0..119:

    w(n) = sin(pi/2 * sin(pi * (n + 1/2) / 240)^2)

It satisfies w(n)^2 + w(119 - n)^2 = 1. The falling half is the same values in
reverse.

## 8. Interleave orders

Used in 06 section 5 for time-frequency changes in long-block frames.

| Stride | Order |
| --- | --- |
| 2 | 1, 0 |
| 4 | 3, 0, 2, 1 |
| 8 | 7, 0, 4, 3, 6, 1, 5, 2 |
| 16 | 15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5 |
