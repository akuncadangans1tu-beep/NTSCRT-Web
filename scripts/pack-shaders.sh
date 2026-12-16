#!/usr/bin/env bash
# Prepack NTSCRT's seven official CRT shader presets (.slangp -> .wgsl.slangpkg)
# using librashader-cli v0.12.1 so wasm32 can load them via wgsl_preset_pack
# without C++ glslang/SPIRV-Cross or std::fs.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LIBRASHADER_DIR="$ROOT/upstream/librashader"
SLANG_DIR="$ROOT/upstream/NTSCRT/Vendor/slang-shaders"
OUT_DIR="$ROOT/site/assets/shaders"
STRICT=0

if [[ "${1:-}" == "--strict" ]]; then
  STRICT=1
fi

if [[ ! -d "$LIBRASHADER_DIR" || ! -d "$SLANG_DIR" ]]; then
  echo "ERROR: run scripts/prepare-upstream.py first." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

echo "==> Building librashader-cli (linux, vulkan+wgpu features for WGSL packing)..."
cargo build --manifest-path "$LIBRASHADER_DIR/Cargo.toml" \
  --release -p librashader-cli --no-default-features --features "vulkan,wgpu"

CLI="$LIBRASHADER_DIR/target/release/librashader-cli"
if [[ ! -x "$CLI" ]]; then
  echo "ERROR: expected librashader-cli binary at $CLI" >&2
  exit 1
fi

SHADERS=(
  "aperture|CRT Aperture|crt/crt-aperture.slangp"
  "easymode|CRT Easymode|crt/crt-easymode.slangp"
  "glow_gauss|CRT Glow (Gaussian)|crt/crtglow_gauss.slangp"
  "glow_lanczos|CRT Glow (Lanczos)|crt/crtglow_lanczos.slangp"
  "hyllian|CRT Hyllian|crt/crt-hyllian.slangp"
  "royale|CRT Royale|crt/crt-royale.slangp"
  "sim|CRT Sim|crt/crtsim.slangp"
)

RESULTS_TMP="$(mktemp)"
trap 'rm -f "$RESULTS_TMP"' EXIT

FAILED=0
for entry in "${SHADERS[@]}"; do
  IFS='|' read -r id name rel <<< "$entry"
  preset_path="$SLANG_DIR/$rel"
  out_path="$OUT_DIR/${id}.wgsl.slangpkg"
  log_path="$OUT_DIR/${id}.pack.log"
  echo "==> Packing $id ($rel)..."
  if "$CLI" pack -p "$preset_path" -o "$out_path" -f msgpack -l wgsl >"$log_path" 2>&1; then
    size="$(wc -c < "$out_path" | tr -d ' ')"
    rm -f "$log_path"
    echo "    OK ($size bytes)"
    printf '%s|%s|%s|ok|%s|\n' "$id" "$name" "$rel" "$size" >> "$RESULTS_TMP"
  else
    err="$(tr '\n' ' ' < "$log_path" | sed 's/|/ /g' | cut -c1-400)"
    rm -f "$out_path"
    echo "    FAILED: $err" >&2
    printf '%s|%s|%s|failed|0|%s\n' "$id" "$name" "$rel" "$err" >> "$RESULTS_TMP"
    FAILED=$((FAILED + 1))
  fi
done

python3 - "$RESULTS_TMP" "$OUT_DIR/manifest.json" <<'PY'
import json, sys
from pathlib import Path

rows = []
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    if not line:
        continue
    sid, name, rel, status, size, error = line.split("|", 5)
    entry = {
        "id": sid,
        "name": name,
        "source": rel,
        "status": status,
        "size": int(size),
        "file": f"assets/shaders/{sid}.wgsl.slangpkg" if status == "ok" else None,
    }
    if error:
        entry["error"] = error
    rows.append(entry)

manifest = {
    "ntscrt_sha": "252d2c93c8fd9b032219638834dd107e0fa4283b",
    "librashader_tag": "librashader-v0.12.1",
    "format": "msgpack-wgsl-slangpkg",
    "shaders": rows,
}
Path(sys.argv[2]).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
ok = sum(1 for r in rows if r["status"] == "ok")
print(f"Wrote {sys.argv[2]}: {ok}/{len(rows)} CRT shaders packed.")
PY

if [[ "$STRICT" -eq 1 && "$FAILED" -gt 0 ]]; then
  exit 1
fi
if [[ "$FAILED" -eq "${#SHADERS[@]}" ]]; then
  echo "ERROR: all CRT shaders failed to pack." >&2
  exit 1
fi
