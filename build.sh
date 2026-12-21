#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

resolve_sdk() {
  local name="$1"
  local env_val="$2"
  for cand in \
    "$env_val" \
    "$HOME/.local/share/azo-rs/sdk/$name" \
    "$ROOT_DIR/../../azo-rs/sdk/$name" \
    "$ROOT_DIR/../azo-rs/sdk/$name"; do
    if [[ -n "$cand" && -f "$cand/Cargo.toml" ]]; then
      (cd "$cand" && pwd)
      return 0
    fi
  done
  echo "error: could not locate $name (set AZO_PLUGIN_SDK / AZO_DRIVER_SDK)" >&2
  return 1
}

PLUGIN_SDK="$(resolve_sdk azo-plugin-sdk "${AZO_PLUGIN_SDK:-}")"
DRIVER_SDK="$(resolve_sdk azo-driver-sdk "${AZO_DRIVER_SDK:-}")"

PATCH_ARGS=(
  --config "patch.crates-io.azo-plugin-sdk.path=\"$PLUGIN_SDK\""
  --config "patch.crates-io.azo-driver-sdk.path=\"$DRIVER_SDK\""
)

echo "==> Building science_workbench_wasm (wasm32-unknown-unknown --release)..."
cargo build \
  --manifest-path "$ROOT_DIR/Cargo.toml" \
  "${PATCH_ARGS[@]}" \
  -p science_workbench_wasm \
  --target wasm32-unknown-unknown \
  --release

rm -f "$ROOT_DIR/science_workbench.wasm.tmp"
cp "$ROOT_DIR/target/wasm32-unknown-unknown/release/science_workbench_wasm.wasm" \
   "$ROOT_DIR/science_workbench.wasm.tmp"
mv -f "$ROOT_DIR/science_workbench.wasm.tmp" "$ROOT_DIR/science_workbench.wasm"

echo "==> Building science-driver (--release)..."
cargo build \
  --manifest-path "$ROOT_DIR/Cargo.toml" \
  "${PATCH_ARGS[@]}" \
  -p science-driver \
  --bin science-driver \
  --release

mkdir -p "$ROOT_DIR/bin"
rm -f "$ROOT_DIR/bin/science-driver"
cp "$ROOT_DIR/target/release/science-driver" "$ROOT_DIR/bin/science-driver"
chmod +x "$ROOT_DIR/bin/science-driver"
if [[ "$(uname -s)" == "Darwin" ]] && command -v codesign >/dev/null 2>&1; then
  codesign --force -s - "$ROOT_DIR/bin/science-driver" >/dev/null 2>&1 || true
fi

echo "==> Built artifacts:"
ls -lh "$ROOT_DIR/science_workbench.wasm" "$ROOT_DIR/bin/science-driver"
