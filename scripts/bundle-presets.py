#!/usr/bin/env python3
"""Copy all official finnmckenty/NTSCRT presets/*.json and third-party license
notices into site/assets/ and emit site/assets/presets/index.json."""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NTSCRT_DIR = ROOT / "upstream/NTSCRT"
PRESETS_SRC = NTSCRT_DIR / "presets"
PRESETS_OUT = ROOT / "site/assets/presets"
LICENSES_OUT = ROOT / "site/assets/licenses"


def slugify(rel_stem: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", rel_stem.lower()).strip("-")


def bundle_presets() -> None:
    if not PRESETS_SRC.is_dir():
        raise FileNotFoundError(f"Missing {PRESETS_SRC}; run scripts/prepare-upstream.py first.")
    if PRESETS_OUT.exists():
        shutil.rmtree(PRESETS_OUT)
    PRESETS_OUT.mkdir(parents=True, exist_ok=True)

    entries = []
    for src in sorted(PRESETS_SRC.rglob("*.json")):
        rel = src.relative_to(PRESETS_SRC)
        dst = PRESETS_OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

        data = json.loads(src.read_text(encoding="utf-8"))
        category = rel.parent.as_posix() if rel.parent != Path(".") else "Looks"
        glitch = data.get("glitch") or {}
        glitch_values = glitch.get("values") or {}
        shader = data.get("shader") or {}
        downscale = data.get("downscale") or {}
        ntsc = data.get("ntsc") or {}
        digital = data.get("digital") or {}
        howl = data.get("howl") or {}
        uses_howl = category == "Screen Loop" or bool(howl.get("enabled"))

        entries.append(
            {
                "id": slugify(rel.with_suffix("").as_posix()),
                "name": rel.stem,
                "category": category,
                "description": (data.get("description") or "").strip(),
                "path": f"assets/presets/{rel.as_posix()}",
                "uses_howl": uses_howl,
                "shader_preset": shader.get("preset"),
                "shader_enabled": bool(shader.get("enabled", False)),
                "downscale_enabled": bool(downscale.get("enabled", False)),
                "ntsc_enabled": bool(ntsc.get("enabled", False)),
                "glitch_enabled": bool(glitch.get("enabled", False)),
                "vcr_enabled": bool(glitch.get("enabled", False)) and float(glitch_values.get("vcr", 0.0)) >= 0.5,
                "digital_enabled": bool(digital.get("enabled", False)),
            }
        )

    # Keep Looks first, then Screen Loop, sorted alphabetically inside each group.
    entries.sort(key=lambda e: (0 if e["category"] == "Looks" else 1, e["category"].lower(), e["name"].lower()))
    index = {
        "ntscrt_sha": "252d2c93c8fd9b032219638834dd107e0fa4283b",
        "count": len(entries),
        "presets": entries,
    }
    (PRESETS_OUT / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(f"Bundled {len(entries)} official NTSCRT presets into {PRESETS_OUT}.")


def bundle_licenses() -> None:
    if LICENSES_OUT.exists():
        shutil.rmtree(LICENSES_OUT)
    LICENSES_OUT.mkdir(parents=True, exist_ok=True)
    notices = NTSCRT_DIR / "THIRD_PARTY_NOTICES.md"
    if notices.exists():
        shutil.copy2(notices, LICENSES_OUT / "THIRD_PARTY_NOTICES.md")
    lic_dir = NTSCRT_DIR / "licenses"
    if lic_dir.is_dir():
        for f in sorted(lic_dir.iterdir()):
            if f.is_file():
                shutil.copy2(f, LICENSES_OUT / f.name)
    libra_lic = ROOT / "upstream/librashader/LICENSE.md"
    if libra_lic.exists():
        shutil.copy2(libra_lic, LICENSES_OUT / "librashader-LICENSE.md")
    print(f"Bundled licenses into {LICENSES_OUT}.")


def main() -> int:
    bundle_presets()
    bundle_licenses()
    return 0


if __name__ == "__main__":
    sys.exit(main())
