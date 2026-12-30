# CELT band energy

| | |
| --- | --- |
| Status | normative (RFC 6716, RFC 8251) |
| RFC sections | 6716 sections 4.3.2, 4.3.5, 4.3.6; 8251 section 8 |
| Reference | libopus v1.6.1-139-g02ba31e1 |

## 1. Representation

E[c][i] is the log2 amplitude of band i in channel c, relative to a fixed mean.
1.0 is a factor of 2 in amplitude, about 6 dB. The amplitude used for synthesis
is

    amp = 2 ^ min(32, E[c][i] + energy_mean[i] / 16)

Values are real. Reading decisions never depend on them.

## 2. Coarse energy

Prediction factors:

| | LM 0 | LM 1 | LM 2 | LM 3 | intra |
| --- | --- | --- | --- | --- | --- |
| alpha * 32768 | 29440 | 26112 | 21248 | 16384 | 0 |
| beta * 32768 | 30147 | 22282 | 12124 | 6554 | 4915 |

Keep a running value prev[c], starting at 0. For each band from start to
end - 1, and for each coded channel within the band:

1. Let left = total - tell. Read the integer q:

   | left | Coding |
   | --- | --- |
   | 15 or more | Laplace value with the `energy_model` pair (01 section 4) |
   | 2 to 14 | small energy table: 0 gives 0, 1 gives -1, 2 gives +1 |
   | 1 | Bit(1): 0 gives 0, 1 gives -1 |
   | 0 or less | nothing read, q = -1 |

2. E = alpha * max(-9, E) + prev[c] + q.
3. prev[c] = prev[c] + q - beta * q.

## 3. Fine energy

The allocation gives f[i], the fine bits per channel. For each band from start
to end - 1 with f[i] > 0:

* If tell + C * f[i] > total, skip the band. `[reference]`
* Otherwise, for each coded channel, read v = bits(f[i]) and add
  (v + 1/2) / 2^f[i] - 1/2 to E.

## 4. Final energy bits

Let left = total - tell, taken once after the anti-collapse bit. For priority
0 and then 1, go through the bands from start to end - 1 while left >= C. For
each band with that priority and f[i] < 8, for each coded channel:

* read v = bits(1);
* add (v - 1/2) / 2^(f[i] + 1) to E;
* subtract 1 from left.

Any bits still left stay unread.

## 5. Scaling the bands

Each coefficient of band i in channel c is the shape value times amp. All
coefficients outside bands start to end - 1 are 0.

The limit of 32 in the exponent only matters for corrupt streams.

## 6. Anti-collapse

Runs only if the anti-collapse bit is 1, so only for transient frames with
LM >= 2. It fills time blocks that received no energy. It uses the collapse
masks from 06 and `pulse_bits[i]`, the shape allocation from 04.

For each band from start to end - 1, with w = band width at LM = 0:

    depth  = ((1 + pulse_bits[i]) / w) >> LM
    thresh = 0.5 * 2^(-depth / 8)

For each coded channel c:

1. p1 = E1[c][i] and p2 = E2[c][i]. If C = 1, use the larger of the two
   channels for each of them.
2. d = max(0, E[c][i] - min(p1, p2)).
3. r = 2 * 2^(-d). If LM = 3, multiply r by sqrt(2).
4. r = min(thresh, r) / sqrt(w * M).
5. For each block k from 0 to M - 1 whose bit is clear in the band's collapse
   mask for this channel, go through j = 0..w - 1: advance the noise generator
   and set coefficient j * M + k to +r if bit 15 of the seed (value 0x8000) is
   set, otherwise to -r.
6. If any block was filled, scale the band's coefficients in this channel to
   unit energy.

The noise generator is seed = (1664525 * seed + 1013904223) mod 2^32. It
continues from the seed left by band decoding. The result is not stored; the
seed is replaced at the end of the frame.
