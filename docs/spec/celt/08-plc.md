# CELT packet loss concealment

| | |
| --- | --- |
| Status | not normative. RFC 6716 section 4.4 lets decoders choose their own method |
| RFC sections | 6716 section 4.4 |
| Reference | libopus v1.6.1-139-g02ba31e1, without deep PLC or DRED |

Everything here is `[reference]` `[quality]`. A decoder that conceals
differently is still conformant, but its output after a loss will differ from
the reference for some frames.

All values are real except the noise generator and lengths. "History" is the
output history from 07 section 4, 2048 samples per output channel, newest last.

## 1. Frame sizes

The Opus layer ([../opus-layer.md](../opus-layer.md) section 7) asks for
concealment in sizes the CELT layer supports. Fill a
gap in steps. Let G be the smaller of what is left and the *frame duration of
the last packet*, in ms. The next step is:

* above 20: 20 ms;
* exactly 20 or 10, or 5 or less: G;
* more than 10 and less than 20: 10 ms;
* more than 5 and less than 10: 5 ms.

The limit matters. A 20 ms gap after packets with 2.5 ms frames is eight steps
of 2.5 ms, and the output differs from one step of 20 ms.

Before any packet has been decoded, the output is zeros.

## 2. State

| State | Reset | Good frame | Concealed frame |
| --- | --- | --- | --- |
| loss duration, in 2.5 ms units | 0 | 0 | + M, at most 10000 |
| last frame kind | none | normal | noise or periodic |
| hold-off | set | cleared at the start of the frame if loss duration is 0 | set by a noise frame |
| rebuild tail | clear | clear | set by a periodic frame, cleared by a noise frame |
| stored period, one for all channels | 0 | kept | set by the first periodic frame |
| stored LPC and decay, for each output channel | 0 | kept | set by the first periodic frame |

All rules below use the loss duration *before* the current frame. M is added at
the end of the frame.

The reference keeps two loss durations. One selects the method (section 3) and
the periodic fade (section 5.1), the other sets the noise decay (section 4) and
the energy corrections in 02 and 03. They differ only when DRED is in use
([../neural-plc.md](../neural-plc.md) section 7), so one value is enough here.

The hold-off means that after a noise frame, two good frames in a row are
needed before periodic concealment is used again.

## 3. Choice of method

Use noise if loss duration >= 40 (100 ms), or start is not 0 (hybrid), or the
hold-off is set. Otherwise use periodic. So the first 100 ms of a gap can be
periodic, and noise starts with the frame after that.

After either method, apply de-emphasis (07 section 5) as in a normal frame.

## 4. Noise method

1. If "rebuild tail" is set, build the tail (section 6).
2. decay = M / 16. If the last frame was not a noise frame, add
   max(1, min(160, loss duration) / 16).
3. For the output channels and bands start to end - 1:
   E = max(Ebg, E - decay).
4. For each output channel, each band, each coefficient: advance the noise
   generator (03 section 6) and take the seed as a signed 32-bit integer
   shifted right by 20. Scale each band to unit energy. Keep the seed.
5. Synthesise as one long block (07 sections 1 to 3).
6. Post-filter: samples 0..119 change from previous to current. The rest use
   current. Then previous = current.
7. Set the hold-off.

## 5. Periodic method

"First" means that the last frame was not periodic.

### 5.1 Period

If first, find the period P as in section 7, store it, and set fade = 1.
Otherwise use the stored P, with fade = 0.8 if
120 * loss duration >= P, else 1.

The rest is done for each output channel.

### 5.2 Excitation

Let X = max(1024, 2 * P).

If first, compute 24 LPC coefficients from the last 1024 history samples:

1. Multiply sample n by w[n] and sample 1023 - n by w[n], for n = 0..119. So the
   outermost samples on both sides get w[0].
2. Compute the autocorrelation ac[0..24].
3. ac[0] *= 1.0001. ac[i] -= ac[i] * (0.008 * i)^2 for i = 1..24.
4. Run the Levinson-Durbin recursion (section 8) with the limit 0.001.

The excitation for the last X history samples is
e[n] = x[n] + sum over j = 0..23 of a[j] * x[n-1-j].

### 5.3 Decay

If first, let e1 = 1 + energy of the last P excitation samples, and e2 = 1 +
energy of the P samples before them. decay = sqrt(min(e1, e2) / e2). Store it.
Otherwise use the stored value.

### 5.4 Longer period

Repeating a short period many times sounds artificial. Use the longest
multiple of P that is similar enough:

* z(k) = 1 + energy of excitation samples in the k-th period from the end;
* for k = 2, 3, ... up to X / P (truncated), stop at the first k with
  z(k) < z(1) / 4 or z(1) < z(k) / 4;
* P' = P * (k - 1) for the k where it stopped, or P * (X / P) if it did not.

### 5.5 Extrapolation

Let N be the frame size and Lx = N + 120. Take the last P' excitation samples
as one cycle. For n = 0..Lx-1, with j = n mod P':

    att   = fade * decay * decay^(n / P')         (n / P' truncated)
    s[n]  = att * e[X - P' + j]
    s1   += (att * x[X - P' + j])^2

where x is the history that matches the excitation. Then run s through the
synthesis filter s[n] = s[n] - sum over j of a[j] * s[n-1-j], starting from the
last 24 samples of the history.

### 5.6 Energy check

Let s2 be the energy of s after the filter.

* If s1 is not greater than 0.2 * s2, set all of s to 0. Write the test so
  that a NaN also gives zeros.
* Otherwise, if s1 < s2: ratio = sqrt((s1 + 1) / (s2 + 1)). Multiply s[n] by
  1 - w[n] * (1 - ratio) for n < 120, and by ratio after that.

### 5.7 Joining to the last good frame

Only if the last frame was normal. Let tail be the stored overlap tail, and
use the *previous* post-filter set for both filters below.

1. u[n] = s[n] - comb(s, n) for n = 0..119. This is not recursive: it reads s
   and the history before it.
2. For i = 0..59:

       v         = w[119-i] * u[119-i] - w[i] * u[i]
       s[i]      = w[119-i] * tail[i] - w[i] * v
       s[119-i]  = w[i] * tail[i]     + w[119-i] * v

3. s[n] += comb(s, n) for n = 0..119, recursively.

### 5.8 Finish

Append s[0..N-1] to the history as the frame's output. Keep s[N..N+119] as 120
raw tail samples, in place of older ones, and set "rebuild tail". The post-filter state does not
change, and no post-filter is applied to the rest of the frame.

## 6. Building the tail

A frame after a periodic frame needs an overlap tail of the kind in 07
section 3. Let z[0..119] be the raw tail samples, following the history.

1. u[n] = z[n] - comb(z, n) with the *current* post-filter set, not
   recursive.
2. tail[i] = w[i] * u[119 - i] + w[119 - i] * u[i], for i = 0..59.

A good frame does this just before synthesis (02 section 6, step 3), and a
noise frame at its start, if "rebuild tail" is set. Both then clear it. A
periodic frame never builds the tail: after another periodic frame it does not
need one (5.7 is skipped), and the flag stays set.

## 7. Period search

The result is between 100 and 720 samples.

**Low-pass and halve.** From the 2048 history samples x make 1024 samples:

    p[0] = x[1] / 4 + x[0] / 2
    p[n] = x[2n-1] / 4 + x[2n] / 2 + x[2n+1] / 4

With two output channels, add the results of both.

**Whiten.**

1. Autocorrelation of p for lags 0..4, no window. Then ac[0] *= 1.0001 and
   ac[i] -= ac[i] * (0.008 * i)^2.
2. Four LPC coefficients a[0..3] (section 8, limit 0.001). Multiply a[i] by
   0.9^(i+1).
3. Filter p, not recursively, with taps on the five samples before each one:
   a0 + 0.8, a1 + 0.8 a0, a2 + 0.8 a1, a3 + 0.8 a2, 0.8 a3. Samples before
   the start count as 0.

**Coarse search.** The target is q = p[360 ..], 664 samples long. For each
shift d = 0..154, correlate every second sample: 332 products
q[2j] * p[2j + 2d]. Find the two best shifts.

**Fine search.** For shifts d = 0..309 at full resolution of p, compute the sum
of q[j] * p[j + d] over 664 samples, only where d is within 2 of twice either
coarse result. Limit it to at least -1. Other shifts count as 0. Find the best
shift d0.

**Choosing the best.** Both searches use this rule. The coarse search takes the
best and the second best shift, the fine search only the best. For each shift, let c be the correlation and y the
energy of the samples of p it used (in the coarse search only every second
one), plus 1 and never below 1. Consider only
c > 0. The best shift has the largest c^2 / y. The first one wins a tie.
Initial results are 0 and 1.

**Refine.** If 0 < d0 < 309, let a, b, c be the fine correlations at d0 - 1,
d0 and d0 + 1. offset = 1 if c - a > 0.7 * (b - a); else -1 if
a - c > 0.7 * (b - c); else 0. Outside that range offset = 0.

P = 720 - (2 * d0 - offset).

## 8. Levinson-Durbin recursion

Input ac[0..p], a limit, and output a[0..p-1], all starting at 0. If ac[0] is
1e-10 or less, return zeros. err = ac[0]. For i = 0..p-1:

1. r = -(ac[i+1] + sum over j < i of a[j] * ac[i-j]) / err.
2. a[i] = r. For the earlier coefficients, all at once:
   a[j] = a[j] + r * a[i-1-j] for j = 0..i-1, using the old values.
3. err -= r^2 * err. Stop if err <= limit * ac[0].

## 9. Test expectations

Compare with the reference for: a single loss after steady tonal input; a loss
longer than 100 ms, which changes from periodic to noise; loss, one good
frame, loss (the second loss uses noise only if the first gap did); a loss
right after a reset; a loss during a transient; and mono and stereo output.

The LPC steps in 5.2 to 5.6 are sensitive to rounding. A double precision model
of this spec matches a double precision build of the reference to 1e-6 of the
peak. Against the normal single precision build, with random data and 35 percent
loss, half of the test streams stayed within 0.04 percent of the peak, about one
in eight went over 0.2 percent, and about one in a hundred differed by half the
peak or more. On the official vectors 01, 07 and 11 with every ninth frame lost,
the SNR was 81, 48 and 60 dB. So compare concealed audio by SNR over a whole
file, not sample by sample. The final range of the good frames must still match
exactly.

The LPC recursion stops on a yes/no comparison, so its constants matter. The
noise floor factor is the single precision value of 1.0001, which is
1.0001000166. Using exactly 1.0001 moves the stopping order in a few frames, and
those differ by several percent.
