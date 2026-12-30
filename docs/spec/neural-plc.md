# Neural concealment and DRED audio

| | |
| --- | --- |
| Status | experimental (not in RFC 6716) |
| Reference | libopus v1.6.1-139-g02ba31e1, `dnn/lpcnet_plc.c`, `dnn/lpcnet_enc.c`, `dnn/freq.c`, `dnn/burg.c`, `dnn/pitchdnn.c`, `dnn/fargan.c`, `celt/celt_decoder.c` |
| Wire format | none. DRED data comes from [dred.md](dred.md) |
| Conformance data | none in the repository, see section 9 |

This spec describes behaviour only. It contains no reference source code.

The concealment works at 16 kHz mono in blocks of 160 samples (10 ms). It has
three networks: one finds the pitch, one predicts feature vectors, one makes
audio from feature vectors. With DRED, received vectors replace predicted
ones. Layers and activations are defined in [nn-layers.md](nn-layers.md).

A decoder without the weights works as if this spec did not exist.

## 1. Constants

    window:   W[n] = sin(pi/2 * sin^2(pi * (n + 0.5) / 320)),  n = 0..159
              W[319 - n] = W[n]
    cosine:   Q[j][i] = sqrt(2/18) * cos(pi * i * (j + 0.5) / 18),
              times sqrt(1/2) for i = 0;   i, j = 0..17
    band edges, in bins of 50 Hz:
              0 4 8 12 16 20 24 28 32 40 48 56 64 80 96 112 136 160
    band gain correction:
              0.8 1 1 1 1 1 1 1 0.666667 0.5 0.5 0.5 0.333333 0.25 0.25 0.2
              0.166667 0.173913

**Spectrum:** X[k] = (1/320) * sum over n of x[n] * e^(-2 pi i k n / 320),
for k = 0..160.

**Band sums** of values v[0..159]: 18 sums. In the interval between edges b and
b+1, of width B, the value at position j counts (1 - j/B) for sum b and j/B for
sum b+1. Then double sums 0 and 17. Bin 160 is not used.

**Cepstrum** of 18 band energies e. Start with top = follow = -2. For each band
in order:

    y      = max(log10(0.01 + e), top - 8, follow - 2.5)
    top    = max(top, y)
    follow = max(follow - 2.5, y)

Then c[i] = sum over j of y[j] * Q[j][i], and c[0] -= 4.

## 2. Prediction-error spectrum

This gives 36 values from a block x of 160 samples in 16-bit scale. For each
half (80 samples h):

1. d[n] = h[n+1] - 0.85 * h[n], 79 samples.
2. Find a prediction filter of order 16 by the Burg method. Start with
   f = b = d, a = [1], G = 1, E = sum of d^2 and r0 = 1e-5 * E + 1e-9. For
   order m = 0..15, with sums over n = m+1..78:

       num = sum f[n] * b[n-1] + r0 * sum over k = 1..m of a[k] * a[m+1-k]
       den = sum (f[n]^2 + b[n-1]^2) + 2 * r0 * sum over k of a[k]^2
       r   = -2 * num / den

   If G * (1 - r^2) <= 0.001, use r = sqrt(1 - 0.001 / G) with the sign
   opposite to num, set G = 0.001, and stop after this order. Otherwise
   G = G * (1 - r^2). Update, from the old values:

       a[k] = a[k] + r * a[m+1-k],  k = 0..m+1  (a[m+1] starts at 0)
       f[n] = f[n] + r * b[n-1],    b[n] = b[n-1] + r * f[n]

3. Residual energy g. After all 16 orders: the sum of f[n]^2 for n = 16..78,
   plus 1e-9 * sum of a[k]^2. After an early stop:
   G * (E - sum of the first 16 d^2). Never below 0. Divide g by 50.
4. Spectrum X of a[k] * 0.995^k, k = 0..16, padded with zeros.
5. Band sums of 1 / (|X|^2 + 1e-9), times 0.45 * g / 320^3.
6. Cepstrum of the result.

With c0 from the first half and c1 from the second, the output is
(c0 + c1) / 2, then c0 - c1.

## 3. Feature vector

20 values from a block x of 160 samples in 16-bit scale. All state starts at 0.

**Cepstrum (0..17).**

1. y[n] = x[n] - 0.85 * x[n-1], continuing over blocks.
2. Spectrum X of the previous and the current block of y, times W.
3. Cepstrum of the band sums of |X|^2.

**Residual.**

1. From the cepstrum c make a prediction filter. Add 4 to c[0]. For each band,
   E[j] = 10^(sum over i of c[i] * Q[j][i]) * correction[j].
2. Interpolate E over bins 0..159 with the weights of section 1, without the
   doubling. Bin 160 is 0.
3. ac[n] = E[0] + 2 * sum over k = 1..159 of E[k] * cos(2 pi k n / 320),
   n = 0..16.
4. ac[0] += 0.0001 * ac[0] + 26/38. ac[n] *= 1 - 0.00006 * n^2.
5. Levinson-Durbin recursion, order 16, limit 0.001
   ([celt/08-plc.md](celt/08-plc.md) section 8), but stop only if
   err < limit * ac[0].
6. Take y delayed by 80 samples: z. Residual
   r[n] = z[n] + sum over k = 0..15 of a[k] * z[n-1-k]. The old samples of z
   carry over; the filter is the current one.
7. Excitation: e[n] = r[n] + 0.7 * r[n-1].
8. Low-pass of r, state m0, m1:

       l = r + m0
       m0 = m1 - 0.84946 * r + 1.54220 * l
       m1 = r - 0.70781 * l

   Keep the last 256 samples of e and of l from earlier blocks.

**Inputs of the pitch network.**

* 88 spectral values, from X[0..29], with X' the X of the previous block:
  * value 0 is lev(0). Values 3k-2, 3k-1, 3k for k = 1..29 are the real part and
    the imaginary part of p / sqrt(1e-15 + |p|^2), with
    p = X[k] * conj(X'[k]), and lev(k).
  * lev(k) = (10 * log10(1e-15 + |X[k]|^2) - 6) / 64, limited to -1..1.
* 224 correlations. For i = 0..223 let u be the current block of e and v the
  160 samples that start 256 - i samples earlier:
  2 * (u . v) / (1 + u . u + v . v).

**Pitch network.** Its array names have no prefix. Float weights: `conv2d_1`, `conv2d_2` (array suffix
`_weight_float`). All others are int8.

    s  = tanh(dense_if_upsampler_2(tanh(dense_if_upsampler_1(spectral))))
                                                         88 -> 64 -> 64
    c1 = tanh(conv2d_1(correlations))          1 -> 4 channels, 224 each
    c2 = tanh(conv2d_2(c1))                    4 -> 1 channel, 224
    d  = tanh(dense_downsampler(c2, s))        288 -> 64
    run recurrent unit gru_1 on d              64 cells
    o  = dense_final_upsampler(state), linear  64 -> 192

The 2-D convolutions cover 3 blocks in time (oldest first) and 3 positions.
Pad the positions with one zero on each side. Weight order is output channel,
input channel, time, position. For output position j the positions are j-1, j,
j+1.

Use o[0..179] only. Let m be the index of the first maximum (0 if no value is
above -1). Over i from max(0, m-2) to min(179, m+2):

    pitch = (sum of i * e^o[i]) / (sum of e^o[i]) / 60 - 1.5

**Period** of a pitch value: T = floor(0.5 + 256 / 2^(pitch + 1.5)).

**Values 18 and 19.** Value 18 is the pitch. For value 19 let u be the current
block of l and v the 160 samples T samples earlier:

    q = (u . v) / sqrt(1 + (u . u) * (v . v))
    value 19 = ln(1 + e^(5q)) / ln(1 + e^5) - 0.5

## 4. Concealment state

| State | Start |
| --- | --- |
| last 2400 output samples, divided by 32768 | 0 |
| todo: blocks at the end of these not analysed yet, 0..15 | 0 |
| good: blocks since the last concealed block, 0..15 | 0 |
| gap: the analysis missed something | set |
| fresh: the last operation was not a concealed block | set |
| lost: concealed blocks in a row without DRED | 0 |
| state of the feature analysis (section 3) | 0 |
| state of the prediction network, and two older copies | 0 |
| last five feature vectors | 0 |
| state of the vocoder (section 6) | 0 |
| DRED queue and count of missing vectors | empty, 0 |

The full reset of the decoder does all of this. The CELT layer also uses a
**restart**, which does all of it except the DRED queue and count.

The queue and the count belong to one decoder call. Clear them at the start of
every call, for good packets too. Then dred.md section 6 fills them.

**Append a block:** shift it into the 2400 samples. If todo is 15, set gap,
otherwise todo += 1.

**Good block:** append it, good = min(15, good + 1), lost = 0, set fresh.

## 5. Concealing one block

**Prediction network.** Array names start with `plc_`. Float weights:
`dense_in`, `dense_out`.

    out = dense_out(gru2(gru1(tanh(dense_in(input)))))
          57 -> 128 -> 192 cells -> 192 cells -> 20, last layer linear

Before each run, copy 0 = copy 1 and copy 1 = the current state. Input: 36
values from section 2, 20 features, and a flag.

**Next vector.** If the queue is not empty and the missing count is 0, take
the oldest queued vector. Also run the network with 36 zeros, the vector and
flag -1, for its state only. Otherwise run the network with 57 zeros and use
its output; if the missing count is above 0, subtract 1.

**First block after good audio** (fresh is set):

1. If gap is set, reset the feature analysis.
2. If good is 15, clear the prediction state. Otherwise set it to copy 0.
3. For each of the todo blocks, oldest first, in 16-bit scale: compute the
   feature vector f and the 36 values. If the block is one of the last `good`
   blocks, and it is not the first block analysed while gap is set: store f as
   the newest of the five vectors, and run the network with the 36 values, f
   and flag 1. Ignore the output.
4. todo = 0.
5. Two times: get the next vector and store it as the newest of the five.
6. Start the vocoder (section 6) from the last 320 samples and the five
   vectors.
7. Clear gap.

**Every block:**

1. Get the next vector f. If it came from the queue, lost = 0, else lost += 1.
2. Add to f[0], then limit it to at least -15:

   | lost | 0, 1 | 2, 3 | 4, 5 | 6, 7 | 8, 9 | 10 or more |
   | --- | --- | --- | --- | --- | --- | --- |
   | added | 0 | -0.2 | -0.4 | -0.8 | -1.6 | -1.6 - 2 * (lost - 9) |

3. Make 160 samples with the vocoder. Store f as the newest of the five.
4. Append the block. good = 0. Clear fresh.

The first block uses three vectors, later blocks one.

## 6. Vocoder

There are two networks. All names and sizes are in [nn-layers.md](nn-layers.md)
section 6.

* **Condition:** `pembed`, `fdense1`, `fconv1` and `fdense2`, with the prefix
  `cond_net_`. `pembed` and `fdense1` have float weights.
* **Subframe:** all other layers, with the prefix `sig_net_`. This includes
  `cond_gain_dense` (`sig_net_cond_gain_dense`). `cond_gain_dense` and
  `gain_dense_out` have float weights. The recurrent layers `gru1` to `gru3` have
  no bias array: b is 0.

State: 256 past samples s, one previous sample for de-emphasis, a period, the
memories of the two convolutions, three recurrent states.

**Condition** from a vector f:

1. T = period of f[18], limited to 32..256.
2. Input: f, then the 12 values of `pembed` at positions 12 * i to 12 * i + 11,
   with i = min(T - 32, 223). Copy them as they are: no bias, no activation.
3. tanh(fdense1) 32 -> 64; tanh(fconv1) over 3 inputs, 192 -> 128;
   tanh(fdense2) 128 -> 320. The output is four groups of 80, one for each
   subframe of 40 samples.

**Subframe** from 80 values c and a period T:

1. gain = e^(cond_gain_dense(c)). q = 1 / (0.00001 + gain).
2. Pitch prediction p[0..43]. Read s from position 254 - T (0 if negative; s[255]
   is the newest). After position 255, go back by T. Multiply by q and limit
   to -1..1.
3. v[0..39]: the last 40 samples of s, times q, limited to -1..1.
4. w = tanh(fwc0_conv) over 2 inputs of (c, p, v): 328 -> 192. Pass w through
   the gated unit `fwc0_glu_gate`.
5. Four gains k = sigmoid(gain_dense_out(w)). From here p means p[2..41].
6. Recurrent units with their gated units `gru1_glu_gate` and so on:

       g1 = gated(gru1(w,  k0 * p, v))     272 -> 160
       g2 = gated(gru2(g1, k1 * p, v))     240 -> 128
       g3 = gated(gru3(g2, k2 * p, v))     208 -> 128

7. y = tanh(skip_dense(g1, g2, g3, w, k3 * p, v)), 688 -> 128. Pass y through
   `skip_glu_gate`.
8. o = gain * tanh(sig_dense_out(y)), 128 -> 40. Shift o into s.
9. De-emphasis: out[n] = o[n] + 0.85 * out[n-1].

**One block:** compute the condition of f. Run four subframes with the *stored*
period, which is that of the vector before. Then store the period of f. Each
output sample is floor(0.5 + 32768 * out), with 32768 * out limited to
-32767..32767.

**Start** from 320 samples a[0..319] and five vectors:

1. Clear all state.
2. Compute the condition for each vector in order. Keep that of the fifth. The
   stored period is that of the *fourth*.
3. t[0] = 0, t[n] = a[n] - 0.85 * a[n-1]. The last 160 samples of s are
   t[0..159].
4. Run four subframes i = 0..3 on the kept condition. Ignore their output, and
   after each one replace the last 40 samples of s by
   t[160 + 40i .. 199 + 40i].
5. The previous sample for de-emphasis is a[319].

## 7. Use in the CELT layer

This adds to celt/08-plc.md. It applies only if the weights are loaded, start is
0, and the mode does not run at 96 kHz.

### 7.1 Method

Test in this order; a later line replaces an earlier one:

1. Noise or periodic, as in 08 section 3.
2. Neural, if the decoder complexity is 5 or more, the *method duration* is
   below 80 (200 ms), and the hold-off is not set.
3. DRED, if the DRED queue is not empty. Complexity does not matter.

The method duration is the second of the two loss durations in 08 section 2.
It selects the method and the periodic fade. Both grow by M in every concealed
frame. After a DRED frame, set the method duration to 0 and clear the hold-off.
The default complexity is 0. A decoder without a complexity setting can offer
a switch for the neural method instead.

A good CELT frame sets fresh. It does not append blocks.

### 7.2 A neural or DRED frame

"First" means that the last frame was neither neural nor DRED. The history here
is 08's, before this frame.

1. If first, take the last 2048 history samples x, the average of both channels
   for stereo. Then:
   * u[n] = x[n] + 0.85 * u[n-1], from 0 at the start. Keep the last u as `mem`.
   * For i = 0..639: z[i] = sum over j = 0..48 of u[3i + 82 + j] * h[j], limited
     to -32767..32767, and rounded to the nearest integer (even on a tie).
   * Restart the concealment (section 4), then append z as four good blocks.
   * Empty the 16 kHz buffer.
2. Run the periodic method completely (08 section 5). For its period and LPC
   steps, "first" is as above. If periodic follows a neural or DRED frame, it is
   a first frame.
3. Conceal blocks of 160 samples into the 16 kHz buffer until it has at least
   (N + 168) / 3 samples.
4. Let b be the buffer. For i = 0..(N + 120) / 3 - 1:

       o[3i]     = 3 * sum over j = 0..16 of b[i + j]     * h[3j]
       o[3i + 1] = 3 * sum over j = 0..15 of b[i + j + 1] * h[3j + 2]
       o[3i + 2] = 3 * sum over j = 0..15 of b[i + j + 1] * h[3j + 1]

   Remove N / 3 samples from the start of the buffer.
5. Pre-emphasis: o[n] - 0.85 * o[n-1], with `mem` before the first. `mem`
   becomes o[N-1] from before this step.
6. This replaces the N samples of the frame and the 120 raw tail samples.
7. For stereo, copy channel 0 to channel 1: the frame, the raw tail and also the
   whole history.
8. If first, in each channel mix the first 120 samples with those that the
   periodic method made for that channel:
   (1 - w[n]) * periodic + w[n] * neural. w is the CELT window.
9. Set "rebuild tail". Do not apply the post-filter. De-emphasis as usual, each
   channel with its own state.

The filter h has 49 taps and is symmetric. Taps 0 to 24:

    0.000042931 -0.000190293 -0.000816132 -0.000637162  0.00141662
    0.00354764   0.00184368  -0.00428274  -0.00856105  -0.0034003
    0.00930201   0.0159616    0.00489785  -0.0169649   -0.0259484
   -0.00596856   0.0286551    0.0405872    0.00649994  -0.0509284
   -0.0716655   -0.00665212   0.134336     0.278927     0.339995

A first frame of 20 ms makes three blocks, so it needs five vectors. DRED
queues only four for it (dred.md section 6), so the fifth is predicted.

## 8. Use in the SILK layer

Read from the reference, not tested. It replaces the output of
[silk/04-plc.md](silk/04-plc.md) section 3, before comfort noise. It applies
only when SILK runs at 16 kHz, and only to the first channel.

* A good SILK frame, after decoding, is appended as good blocks of 10 ms.
* In a lost frame, SILK's own concealment runs first. If complexity is 5 or
  more, or the DRED queue is not empty, concealed blocks replace its output.
  Otherwise its output is appended as good blocks.

## 9. Test expectations

There are no stored test files. An independent model of this spec was compared
with the reference:

| Part | Reference build | Result |
| --- | --- | --- |
| sections 2 to 6, random signals, losses and vectors | double precision | 1,768 streams, 106,080 blocks: all samples equal |
| feature vector | double precision | within 1e-11 |
| section 7, CELT packets through the public decoder calls | double precision | 6,874 streams: 97.8% agree to 1e-5 of the peak |

In the second test the 16 kHz input is rounded to integers. Of the streams with
a value within 0.0001 of a rounding step, 5.5% differed later. Of those that
stayed 0.0005 away or more, 0.4% did. For the first test, the model used the
window, cosine and FFT tables of the reference. The formulas above give values
that are equal to 3e-8.

**Single precision builds are not sample-exact references.** A rounded network
input that changes by one step changes the vocoder output, and the vocoder
feeds on its own output. Relative RMS difference to the model over all concealed
blocks of a stream, from 455 (C) and 767 (NEON) random streams:

| Reference build | Median | 90% | 99% |
| --- | --- | --- | --- |
| portable C | 0.02 to 0.04 | 0.2 to 0.3 | 0.7 to 0.9 |
| ARM NEON | 0.12 to 0.15 | 0.4 to 0.6 | 0.9 to 1.1 |

So test the parts separately, each from known inputs: feature vectors, network
outputs, and single vocoder subframes with given state. For whole streams check
levels and listen; do not compare samples. The state counters of section 4 can
be compared exactly.
