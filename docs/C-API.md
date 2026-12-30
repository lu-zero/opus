# C API

The crate can be built as a C library with [cargo-c].  The ABI is declared in
[`include/opus_rs.h`](../include/opus_rs.h) and is deliberately named
`opus_rs` so it can be installed next to the reference `libopus`.

## What the C API covers

| Function group | Functions |
| --- | --- |
| Single-stream decoder | `opus_rs_decoder_create/destroy`, `opus_rs_decode_float`, `opus_rs_decode` |
| Loss concealment | `opus_rs_decode_loss_float`, `opus_rs_decode_loss` |
| Decoder state | `opus_rs_decoder_set_ignore_extensions`, `opus_rs_decoder_last_range`, `opus_rs_decoder_reset`, `opus_rs_decoder_set_gain`, `opus_rs_decoder_get_gain` |
| Multistream / projection | `opus_rs_multistream_decoder_create`, `..._create_projection`, `..._decode_float`, `..._decode`, `..._destroy` |
| Header parsing | `opus_rs_head_parse` |

`frame_size` is always a capacity in **samples per channel**, except in FEC
mode (`fec != 0`), where it is the number of samples per channel to
reconstruct (H), like the `frame_size` argument of `opus_decode()` with
`decode_fec = 1`.  Functions return samples per channel on success or a
negative `OPUS_RS_*` code.
Handles are opaque and a decoder must not be used from two threads at once;
independent decoders are independent.

Not exposed in C yet: extension payload iteration, QEXT, DRED model loading
and DRED recovery (these stay on the Rust API for now).

## Using cargo-c directly

cargo-c 0.10 or newer is required.  cargo-c automatically enables the crate's
`capi` feature, so it must not be passed explicitly.

```sh
# Build the C library plus the uninstalled header/pkg-config tree.
cargo cbuild --release

# The artifacts land in target/<host-triple>/release/:
#   libopus_rs.so  libopus_rs.a
#   include/opus-rs/opus_rs.h
#   opus-rs.pc

# Install into a staging root (no privileges needed).
cargo cinstall --release \
    --prefix /usr --destdir /tmp/opus-capi

# Or straight into /usr/local.
cargo cinstall --release

# Run the Rust test suite through cargo-c's environment.
cargo ctest
```

A consumer then uses pkg-config:

```sh
cc app.c $(pkg-config --cflags --libs opus-rs)
```

For the uninstalled tree, point the compiler at it directly:

```sh
out=target/$(rustc -vV | sed -n 's/^host: //p')/release
cc -O2 -I "$out/include/opus-rs" app.c "$out/libopus_rs.a" -lm -lpthread -ldl
```

## Using just

The [justfile](../justfile) wraps the common cases:

```sh
just build            # cargo build --release
just build --capi     # cargo cbuild --release
just install          # installs the opus-tool CLI
just install --capi   # cargo cinstall, honours PREFIX and DESTDIR
just test-capi        # cbuild + compile/run tools/capi_smoke.c
```

Examples:

```sh
PREFIX=/usr DESTDIR=/tmp/pkg just install --capi
just test-capi
# decoded 2880 samples/channel, 5590 nonzero, rms 0.000332, range 50373c71
```

The smoke test's range matches libopus's reference value for the same packet.

## Minimal example

```c
#include <opus_rs.h>
#include <stdio.h>

int main(void) {
    int err;
    float pcm[5760 * 2];
    OpusRsDecoder *dec = opus_rs_decoder_create(48000, 2, &err);
    if (!dec) return 1;
    int n = opus_rs_decode_float(dec, packet, packet_len, pcm, 5760, 0);
    if (n > 0) printf("%d samples/channel, range %08x\n",
                     n, opus_rs_decoder_last_range(dec));
    opus_rs_decoder_destroy(dec);
    return 0;
}
```

## cargo-c metadata

The packaging metadata lives in `Cargo.toml`:

* `[lib] crate-type = ["rlib", "cdylib", "staticlib"]`
* `[package.metadata.capi.header]` - manual header, `generation = false`
* `[package.metadata.capi.library]` - installed name `opus_rs`
* `[package.metadata.capi.pkg_config]` - `opus-rs.pc`
* `[package.metadata.capi.install.include]` - installs `include/opus_rs.h`

[cargo-c]: https://github.com/lu-zero/cargo-c
