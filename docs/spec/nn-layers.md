# Neural network layers and weight file

| | |
| --- | --- |
| Status | experimental (not in RFC 6716) |
| Reference | libopus v1.6.1-139-g02ba31e1, `dnn/nnet.c`, `dnn/vec.h`, `dnn/parse_lpcnet_weights.c` |
| Used by | [dred.md](dred.md), [neural-plc.md](neural-plc.md) |
| Weights | `opus_data-a5177ec6fb7d15058e99e57029746100121f68e4890b1467d4094aa336b6013e.tar.gz` |

This spec describes behaviour only. It contains no reference source code.

The hash in the archive name is its SHA-256. The archive is at
`https://media.xiph.org/opus/models/`. The networks work only with the weights
they were trained with. A different archive can need different dimensions.

## 1. Linear layer

A layer has I inputs, N outputs, a bias b (N floats) and one of these weight
forms:

* **Float:** `<name>_weights_float`, N * I values. W[n][i] is element i * N + n.
* **int8:** `<name>_weights_int8` and `<name>_scale` (N floats).

Section 6 lists all layers with their exact names and weight form. The 2-D
convolutions use `<name>_weight_float`, without the s. The archive also has float copies of the int8 weights,
for debugging. They give slightly different results. Do not use them.

**int8 layout.** N is a multiple of 8 and I a multiple of 4. Weights come in
blocks of 32: 8 outputs by 4 inputs. In a block, element 4 * r + c belongs to
output r and input c, relative to the start of the block. Blocks are ordered
by output group (0..7, 8..15, ...), then by input group.

**Sparse int8.** If `<name>_weights_idx` exists, only the listed blocks are
stored. For each output group the index array has a count, then that many
input positions, each the first input of a block. Blocks not listed are zero.

**Result.**

    float:  y[n] = b[n] + sum over i of W[n][i] * x[i]
    int8:   k[i] = floor(0.5 + 127 * x[i])
            y[n] = b[n] + scale[n] * sum over i of W[n][i] * k[i]

If a layer has no `<name>_bias` array, b is 0. The factor 127 is already part
of the scale. The inputs of int8 layers are
outputs of tanh, sigmoid or gated units, so |x| <= 1 and k fits in 8 bits.
The sum is an exact integer.

`<name>_subias` is for CPUs that multiply unsigned by signed bytes. It is
b[n] - 127 * scale[n] * (sum of row n), used with k[i] + 127. The result is
the same apart from rounding. A plain implementation ignores it.

## 2. Activations

    tanh:     t(x) = x * (a0 + a1 x^2 + a2 x^4) / (c0 + c1 x^2 + c2 x^4),
              limited to -1..1
    sigmoid:  0.5 + 0.5 * t(x / 2)
    linear:   no change

| a0 | a1 | a2 | c0 | c1 | c2 |
| --- | --- | --- | --- | --- | --- |
| 952.52801514 | 96.39235687 | 0.60863042 | 952.72399902 | 413.36801147 | 11.88600922 |

## 3. Composite layers

* **Dense:** linear layer, then an activation.
* **Gated unit:** output[i] = input[i] * sigmoid(linear(input)[i]). Input and
  output have the same size.
* **Convolution in time:** a dense layer whose input is the last inputs of the
  layer, oldest first, the new one last. The memory holds the earlier ones.
* **Recurrent unit** with N cells, state h, input x. Two linear layers with 3N
  outputs, `<name>_input` and `<name>_recurrent`:

      a = input(x),  r = recurrent(h)
      z = sigmoid(a[0..N] + r[0..N])
      g = sigmoid(a[N..2N] + r[N..2N])
      c = tanh(a[2N..3N] + g * r[2N..3N])
      new h = z * h + (1 - z) * c

  The state is the output. Note that g scales the recurrent term, not h.

## 4. Weight file

This is the reference's own format for loading a model. It is not part of the
bitstream, and a decoder can store its weights in another way.

The reference can load weights from one binary block. It is a list of records,
each a 64-byte header and then data:

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 4 | `DNNw` |
| 4 | 4 | version, 0 |
| 8 | 4 | type: 0 float32, 1 int32, 3 int8 |
| 12 | 4 | data size in bytes |
| 16 | 4 | stored size: data size rounded up to a multiple of 64 |
| 20 | 44 | name, zero-terminated |

Integers and floats have the byte order of the machine that wrote the file; in
practice little-endian. Data is followed by zero bytes up to the stored size.

Reject the file if a record is cut short, the data size is not positive, the
stored size is smaller than the data size, or the name has no terminator.
Reject a layer if an array is missing or has another size than its dimensions
give. For sparse layers check the index array before use: the groups must cover
exactly N outputs, a count is 0 to I / 4, a position is a multiple of 4 from 0
to I - 4, and the weights must have 32 bytes per block. The reference does not
check the first two header fields. Ignore records with names that you do not
use: a file can hold other models and the float copies too.

## 5. Precision

Networks are not bit-exact between CPUs, also in the reference.

* The rounding to k is a step. A tiny difference in x near a step changes k by
  one, and this can change an output by much more than float rounding.
* On ARM the reference divides in tanh and sigmoid by multiplying with a coarse
  reciprocal estimate, with an error of up to a few parts in a thousand.

Use tolerances in tests. The specs that use the networks give measured values.

## 6. Layer list

Every layer that the specs use. The layer name is the `<name>` of section 1,
without a suffix. The other specs write some names without their prefix (`dec_`,
`plc_`, `cond_net_`, `sig_net_`).

* Only a pair `<name>_input` and `<name>_recurrent` makes a recurrent unit. Its
  outputs are 3 times the number of cells. `dec_gru_init` is a plain dense
  layer in spite of its name.
* `cond_net_pembed` is a lookup table with 224 rows of 12 values. Its bias array
  exists but is not used.
* "Sparse int8" layers have a `_weights_idx` array.

| Network | Layer | Size | Weights | Bias |
| --- | --- | --- | --- | --- |
| DRED features | `dec_dense1` | 26 -> 96 | float | yes |
| DRED features | `dec_glu1` | 64 -> 64 | int8 | yes |
| DRED features | `dec_glu2` | 64 -> 64 | int8 | yes |
| DRED features | `dec_glu3` | 64 -> 64 | int8 | yes |
| DRED features | `dec_glu4` | 64 -> 64 | int8 | yes |
| DRED features | `dec_glu5` | 64 -> 64 | int8 | yes |
| DRED features | `dec_hidden_init` | 50 -> 128 | float | yes |
| DRED features | `dec_output` | 576 -> 80 | sparse int8 | yes |
| DRED features | `dec_conv_dense1` | 160 -> 32 | sparse int8 | yes |
| DRED features | `dec_conv_dense2` | 256 -> 32 | sparse int8 | yes |
| DRED features | `dec_conv_dense3` | 352 -> 32 | sparse int8 | yes |
| DRED features | `dec_conv_dense4` | 448 -> 32 | sparse int8 | yes |
| DRED features | `dec_conv_dense5` | 544 -> 32 | sparse int8 | yes |
| DRED features | `dec_gru_init` | 128 -> 320 | sparse int8 | yes |
| DRED features | `dec_gru1_input` | 96 -> 192 | sparse int8 | yes |
| DRED features | `dec_gru1_recurrent` | 64 -> 192 | int8 | yes |
| DRED features | `dec_gru2_input` | 192 -> 192 | sparse int8 | yes |
| DRED features | `dec_gru2_recurrent` | 64 -> 192 | int8 | yes |
| DRED features | `dec_gru3_input` | 288 -> 192 | sparse int8 | yes |
| DRED features | `dec_gru3_recurrent` | 64 -> 192 | int8 | yes |
| DRED features | `dec_gru4_input` | 384 -> 192 | sparse int8 | yes |
| DRED features | `dec_gru4_recurrent` | 64 -> 192 | int8 | yes |
| DRED features | `dec_gru5_input` | 480 -> 192 | sparse int8 | yes |
| DRED features | `dec_gru5_recurrent` | 64 -> 192 | int8 | yes |
| DRED features | `dec_conv1` | 64 -> 32 | int8 | yes |
| DRED features | `dec_conv2` | 64 -> 32 | int8 | yes |
| DRED features | `dec_conv3` | 64 -> 32 | int8 | yes |
| DRED features | `dec_conv4` | 64 -> 32 | int8 | yes |
| DRED features | `dec_conv5` | 64 -> 32 | int8 | yes |
| pitch | `dense_if_upsampler_1` | 88 -> 64 | int8 | yes |
| pitch | `dense_if_upsampler_2` | 64 -> 64 | int8 | yes |
| pitch | `dense_downsampler` | 288 -> 64 | int8 | yes |
| pitch | `dense_final_upsampler` | 64 -> 192 | int8 | yes |
| pitch | `conv2d_1` | 1 -> 4 channels | 2-D float | yes |
| pitch | `conv2d_2` | 4 -> 1 channels | 2-D float | yes |
| pitch | `gru_1_input` | 64 -> 192 | int8 | yes |
| pitch | `gru_1_recurrent` | 64 -> 192 | int8 | yes |
| prediction | `plc_dense_in` | 57 -> 128 | float | yes |
| prediction | `plc_dense_out` | 192 -> 20 | float | yes |
| prediction | `plc_gru1_input` | 128 -> 576 | int8 | yes |
| prediction | `plc_gru1_recurrent` | 192 -> 576 | int8 | yes |
| prediction | `plc_gru2_input` | 192 -> 576 | int8 | yes |
| prediction | `plc_gru2_recurrent` | 192 -> 576 | int8 | yes |
| vocoder | `cond_net_pembed` | 224 -> 12 | float | yes |
| vocoder | `cond_net_fdense1` | 32 -> 64 | float | yes |
| vocoder | `cond_net_fconv1` | 192 -> 128 | int8 | yes |
| vocoder | `cond_net_fdense2` | 128 -> 320 | int8 | yes |
| vocoder | `sig_net_cond_gain_dense` | 80 -> 1 | float | yes |
| vocoder | `sig_net_fwc0_conv` | 328 -> 192 | int8 | yes |
| vocoder | `sig_net_fwc0_glu_gate` | 192 -> 192 | int8 | yes |
| vocoder | `sig_net_gru1_input` | 272 -> 480 | int8 | no |
| vocoder | `sig_net_gru1_recurrent` | 160 -> 480 | int8 | no |
| vocoder | `sig_net_gru2_input` | 240 -> 384 | int8 | no |
| vocoder | `sig_net_gru2_recurrent` | 128 -> 384 | int8 | no |
| vocoder | `sig_net_gru3_input` | 208 -> 384 | int8 | no |
| vocoder | `sig_net_gru3_recurrent` | 128 -> 384 | int8 | no |
| vocoder | `sig_net_gru1_glu_gate` | 160 -> 160 | int8 | yes |
| vocoder | `sig_net_gru2_glu_gate` | 128 -> 128 | int8 | yes |
| vocoder | `sig_net_gru3_glu_gate` | 128 -> 128 | int8 | yes |
| vocoder | `sig_net_skip_glu_gate` | 128 -> 128 | int8 | yes |
| vocoder | `sig_net_skip_dense` | 688 -> 128 | int8 | yes |
| vocoder | `sig_net_sig_dense_out` | 128 -> 40 | int8 | yes |
| vocoder | `sig_net_gain_dense_out` | 192 -> 4 | float | yes |
