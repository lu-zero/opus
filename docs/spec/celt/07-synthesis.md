# CELT synthesis

| | |
| --- | --- |
| Status | normative (RFC 6716) within the tolerance of its section 6 |
| RFC sections | 6716 sections 4.3.6, 4.3.7, 4.3.7.1, 4.3.7.2; 8251 section 10 |
| Reference | libopus v1.6.1-139-g02ba31e1 |

All values here are real. Samples have a full scale of 32768 until the output
step.

## 1. Spectrum

Scale the shapes as in 03 section 5. For a silent frame the whole spectrum is
0. If the output rate is reduced by D, also clear every coefficient from
position 120 * M / D up. This is the only anti-aliasing filter. `[reference]`

Match the channels:

| C | CC | Spectrum to transform |
| --- | --- | --- |
| 1 | 2 | the same spectrum for both outputs |
| 2 | 1 | the average of the two scaled spectra |
| equal | equal | each channel's own |

## 2. Inverse MDCT

A frame has one block of size H = 120 * M, or, if transient, M blocks of size
H = 120. In the transient case the coefficients are interleaved: coefficient k
of block b is at position k * M + b.

For a block with coefficients X[0 .. H-1], compute for j = 0..H-1:

    r[j] = sum over k of X[k] * cos(pi / H * (j + 1/2 + H) * (k + 1/2))

There is no extra scale factor. Any fast algorithm may be used. A common one
is a complex FFT of size H / 2 with rotations before and after; H / 2 is 60,
120, 240 or 480, so it needs factors 2, 3, 4 and 5.

## 3. Overlap-add

Each output channel keeps a tail of 60 values from the block before. For each
block, in time order, produce H output samples. With w the window (01) and
i = 0..59:

    out[i]       = tail[i] * w[119 - i] - r[59 - i] * w[i]
    out[119 - i] = tail[i] * w[i]       + r[59 - i] * w[119 - i]

For H > 120, out[t] = r[t - 60] for t = 120..H-1. The new tail is
r[H - 60 .. H - 1].

The tail is not windowed when stored. This matters in 08, which builds a tail
from concealed samples.

## 4. Post-filter

Append the frame's output to the output history, then filter it in place, per
output channel. The filter has two parameter sets, *previous* and *current*,
from the state, and the *new* set from this frame's header.

| Samples | Changes from | Changes to |
| --- | --- | --- |
| 0 .. 119 | previous | current |
| 120 .. end | current | new |

The second row applies only if LM > 0. Each segment starts with a cross-fade of
120 samples. If both sets of a segment are equal there is no cross-fade, only
the constant filter.

With G the gain, T the period (raised to 15 if lower) and g0, g1, g2 the taps:

    comb(x, n) = G * ( g0 * x[n-T]
                     + g1 * (x[n-T+1] + x[n-T-1])
                     + g2 * (x[n-T+2] + x[n-T-2]) )

    y[n] = x[n] + (1 - f) * comb_from(y, n) + f * comb_to(y, n)

f = w[n]^2 during the cross-fade, with n counted from the start of the segment,
and f = 1 after it. The filter is recursive: it reads samples that are already
filtered, one at a time.

If both gains are 0, the segment is unchanged.

State update after the frame:

* LM = 0: previous = current, current = new.
* LM > 0: previous = current = new.

The history holds filtered samples, before de-emphasis.

## 5. De-emphasis and output

For each output channel, with memory m kept between frames and
a = 27853 / 32768:

    v = y[n] + m
    m = a * v

Run this for every 48 kHz sample. The output is v / 32768, taking only
positions 0, D, 2D, ... when the output rate is reduced. In hybrid mode, add it
to the SILK output instead of storing it.

Values are not clipped here. Conversion to integers and soft clipping happen
in the Opus layer.

## 6. Test expectations

Compare with the reference output within a tolerance. Exact equality of
16-bit output is not expected. Cases to cover: every LM with and without
transient, all C and CC pairs, a change of post-filter in LM = 0 and LM = 3
frames, and every output rate.
