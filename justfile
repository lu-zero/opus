# Build the decoder: `just build` (Rust) or `just build --capi` (C API).
build capi="":
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{capi}}" in
        "")
            exec cargo build --release
            ;;
        --capi)
            exec cargo cbuild --release
            ;;
        *)
            echo "unknown option: {{capi}} (expected --capi)" >&2
            exit 2
            ;;
    esac

# Install: `just install` (opus-tool CLI) or `just install --capi` (C library).
# The C install honours PREFIX and DESTDIR, e.g.
#   PREFIX=/usr DESTDIR=/tmp/pkg just install --capi
install capi="":
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{capi}}" in
        "")
            exec cargo install --path cli
            ;;
        --capi)
            exec cargo cinstall --release \
                --prefix "${PREFIX:-/usr/local}" \
                ${DESTDIR:+--destdir "$DESTDIR"}
            ;;
        *)
            echo "unknown option: {{capi}} (expected --capi)" >&2
            exit 2
            ;;
    esac

# Build the C API and run the C smoke test.
test-capi:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo cbuild --release
    triple=$(rustc -vV | sed -n 's/^host: //p')
    out="target/$triple/release"
    cc -O2 -I "$out/include/opus-rs" -o /tmp/opus_rs_smoke tools/capi_smoke.c \
        "$out/libopus_rs.a" -lm -lpthread -ldl
    /tmp/opus_rs_smoke

# [maintainers only] Cross-build the library tests for RISC-V (RVV) and run
# them on an RVV machine.  Needs ssh access to the host, the riscv64 cross
# toolchain and the riscv64gc target; not part of a normal build.
# Host selection: `RVV_HOST=my-board just test-rvv` or `just test-rvv my-board`.
test-rvv host=env_var_or_default('RVV_HOST', ''):
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -z "{{host}}" ]; then
        echo "set RVV_HOST or pass a host: just test-rvv my-board" >&2
        exit 2
    fi
    triple=riscv64gc-unknown-linux-gnu
    out=/tmp/target-rvv
    CARGO_TARGET_DIR="$out" \
    CARGO_TARGET_RISCV64GC_UNKNOWN_LINUX_GNU_LINKER=riscv64-unknown-linux-gnu-gcc \
    RUSTFLAGS="-C target-feature=+v,+crt-static" \
        cargo test --target "$triple" --lib --no-run
    bin=$(find "$out/$triple/debug/build" -type f -name 'opus-*' -perm -u+x | head -1)
    scp -q "$bin" "{{host}}:/tmp/opus-tests-riscv"
    ssh -A "{{host}}" /tmp/opus-tests-riscv

# [maintainers only] Run the full decoder under qemu-user at VLEN 128/256/512/1024
# and check that the PCM is identical everywhere.  Needs qemu-riscv64 and the
# riscv64 cross toolchain; no RVV hardware required.
test-rvv-qemu:
    #!/usr/bin/env bash
    set -euo pipefail
    triple=riscv64gc-unknown-linux-gnu
    CARGO_TARGET_RISCV64GC_UNKNOWN_LINUX_GNU_LINKER=riscv64-unknown-linux-gnu-gcc \
    RUSTFLAGS="-C target-feature=+crt-static" \
        cargo build --release --target "$triple" --example dump_pcm
    bin="target/$triple/release/examples/dump_pcm"
    for vector in 01 02 05 11; do
        reference=
        for vlen in 128 256 512 1024; do
            hash=$(qemu-riscv64 -cpu "rv64,v=true,vlen=$vlen,elen=64" \
                "$bin" "assets/testvector$vector.mka" | sha256sum | cut -d' ' -f1)
            if [ -z "$reference" ]; then
                reference=$hash
            elif [ "$hash" != "$reference" ]; then
                echo "vector $vector: VLEN $vlen differs ($hash != $reference)" >&2
                exit 1
            fi
        done
        echo "vector $vector: identical at VLEN 128/256/512/1024 (${reference:0:16})"
    done

# Run the Rust test suite.
test:
    cargo test --workspace

# Run the Rust test suite with the QEXT feature.
test-qext:
    cargo test --features qext --lib

# Remove build artifacts.
clean:
    cargo clean
