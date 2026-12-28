#!/bin/sh
# Build the engine for the browser, with and without SIMD (older phones), into engine/web/. Needs Rust with the target wasm32-unknown-unknown.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
T=wasm32-unknown-unknown
RUSTFLAGS="" cargo build --release --target $T --target-dir target/plain -q
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target $T --target-dir target/simd -q
cp target/simd/$T/release/makhos_engine.wasm web/engine-simd.wasm
cp target/plain/$T/release/makhos_engine.wasm web/engine.wasm
ls -l web/*.wasm
# The network, and the endings if they are made: python -m makhos.engine.tablebase, then python -m makhos.engine.small_table 2
cd ..
${PYTHON:-python} engine/export_net.py
TABLE="${MAKHOS_DATA:-data}/small_table_5_step2.bin"
if [ -f "$TABLE" ]; then cp "$TABLE" engine/web/table.bin; fi
