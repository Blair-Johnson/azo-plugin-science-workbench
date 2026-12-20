#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "==> Building science_workbench_wasm (wasm32-unknown-unknown --release)..."
cargo build \
  --manifest-path "$ROOT_DIR/Cargo.toml" \
  -p science_workbench_wasm \
  --target wasm32-unknown-unknown \
  --release

cp "$ROOT_DIR/target/wasm32-unknown-unknown/release/science_workbench_wasm.wasm" \
   "$ROOT_DIR/science_workbench.wasm"

chmod +x "$ROOT_DIR/scripts/run-driver.sh"

echo "==> Built artifact:"
ls -lh "$ROOT_DIR/science_workbench.wasm"
