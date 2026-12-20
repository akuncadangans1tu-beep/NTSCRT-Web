# NTSCRT-Web — Session Memory (Tasks 1–30)

## Project
Fork of Finn McKenty's NTSCRT for the web: official presets + 7 CRT shader packs fetched from a pinned upstream commit at CI, NTSC/Digital/Glitch/VCR/Loop stages, export MP4/WebM/GIF/PNG, PWA offline. Demo: https://akuncadangans1tu-beep.github.io/NTSCRT-Web/ (Pages). MIT (upstream).

## Ship discipline (standing)
- Branch: session `arena/*` branch → PR → `gh pr merge N --merge` → watch CI (`gh run list/watch`, poll loop) → append memory → Indonesian reply with honest bounds.
- `node --check` via /tmp copy; python `py_compile`; YAML parse. No local rustc/browser → Rust verified by CI only; no screenshots.
- Sandbox allowlist for network: github.com, codeload.github.com, api.github.com, registry.npmjs.org, pypi.org, files.pythonhosted.org (raw.githubusercontent blocked → use `gh api repos/.../contents/... --jq .content | base64 -d`).
- gh cannot write to external repos (token own-repo scope, 403) → outreach Issue #18 = manual paste only.
- `.arena/` gets wiped by snapshots — reconstruct memory when missing.
- Deliberately skipped: `openVideoExportDialog` webcam guard; timeline webcam; boot pack prewarming; making shader compile async.

## Recent shipped tasks (full detail on older session branch memory if present)
- **Task 29 (PR #54 `b1ca9ba`, merge `24d720c`, CI `50459237590`)** — recurring effect-switch freeze: `shader_cache: HashMap<String, LoadedChain>` in engine.rs (revisit = pointer swap, params re-applied per render so cached chains safe); applyPreset digital → `base.frame = 0` (kills engine's named "changing a preset freezes the tab" 6-capture rerun burst); live cap 640→480 (`stage_cap: state.stageDragging ? 640 : liveStageCapActive() ? 480 : 0`); webcam pushes advance `config.frame` (30fps) + `glitch.time`.
- Tasks 28/27: `liveStageCapActive()` 640 cap for live+digital (exports full-res via exporting flag); coalesced source pushes, applyPreset repaint-before-load, ensureShaderLoaded supersession, 30ms webcam cap.
- Tasks 26–14: SW network-first app code (CACHE v2), live webcam source, paint-first boot, slider latency, offline SW, …

## Task 30 — SHIPPED: upstream sync v0.31.0 + auto-bump (PR #55 `049fa6b`, merge `a37e917`, PR CI `50559484817` success, deploy CI `50559828845` success)
- **Pin**: `252d2c93` → `9b505fe08a25013f849beb6a2b757548ef50f71d` (v0.31.0, 2026-12-19). Pin string replaced repo-wide in: `scripts/prepare-upstream.py` (NTSCRT_SHA + docstring), `scripts/bundle-presets.py`, `scripts/pack-shaders.sh`, `wasm-crate/src/meta.rs`, `README.md`, `site/index.html` short-form. Hardcoded preset counts dropped (README ×2, index.html placeholder) so future bumps = SHA swap only.
- **ENGINE_FILES += `glitch/rainbow.rs`** (new upstream module; mod.rs declares it; receiver.rs needs it). Local `prepare-upstream.py` run verified both vcr.rs patch anchors (`\nfn uniforms(`, `get_mapped_range_mut`) + stage.rs anchors at the new source → assembles 18 files. Upstream `GlitchSettings::get` defaults missing keys ✓ old presets safe. UI is metadata-driven (`meta.glitch_params`) → 3 new rainbow params auto-surface.
- **v0.31.0 content**: Rainbow noise VCR feature (RainbowNoise.rs + vcr.wgsl `oldBand` + magnet block), 2 new presets (Image to VHS, Sharp VHS RF video → 53), tuner smear SMEAR_STEPS 8→16 / SIG_LEFT 75→123 / SIG_SPAN 103→151, VcrU 336→352 B (+oldAmount/oldTime words 84/85), VcrLine 44→52 B (+old_shift/old_level pub).
- **CPU/WebGL2 parity port** (`wasm-crate/src/cpu_compute.rs`, user's device runs this path): VcrU fields + from_bytes words 84/85; `SIG_LEFT=123`, `SIG_SPAN=151`; `old_band()` 1:1 port of WGSL `oldBand` (helpers tuni/noise1/quarter/sstep/BURST_S/E/DIR/ACT_S/L pre-existed); rainbow block inserted in vcr_magnet before `mag[out_row+gx]` (guards `lines[y].old_level > 0`, uses `own * (y + b[3] as i32)` = WGSL `turns`). **Bug caught in self-review**: WGSL phase key = `key+8`, amp = `key+9` (initially wrote 9/10).
- **Automation**: new `.github/workflows/sync-upstream.yml` — daily cron `23 5 * * *` + workflow_dispatch; reads `NTSCRT_SHA` via grep, `gh api repos/finnmckenty/NTSCRT/releases/latest` + `commits/$TAG` (resolves annotated tags); if newer → branch `chore/upstream-<tag>`, `git grep -l -F $OLD | xargs sed`, commit, push, `gh pr create` (idempotent via `gh pr list --head`). PR body explains green=merge / red=fix patch anchors.
- **CI on PRs**: `build-and-deploy.yml` gained `pull_request: branches: [main]`; deploy job `if: github.event_name != 'pull_request'`; concurrency group `${{ github.workflow }}-${{ github.event.pull_request.number || github.ref }}` (PR builds never cancel live deploys). PR #55 itself validated the new trigger end-to-end.
- **Not enabled**: auto-merge of bump PRs (deliberate — upstream can break patch anchors; human merges green PRs). Can be added later (repo auto-merge setting + `gh pr merge --auto` in workflow).
