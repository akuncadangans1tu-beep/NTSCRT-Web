# NTSCRT-Web — Session Memory

## Standing rules (NEVER drop)
- **Outreach/pitches/media text must NOT mention Claude/AI assistance** (user chose drop_claude). MIT attribution line stays standalone. If asked directly about tooling, be honest — never volunteer it in promo material, never lie.
- `gh` CANNOT write to external repos (token own-repo scope → 403): no comments/PRs on `finnmckenty/NTSCRT`. External outreach = draft text for MANUAL PASTE. Do not retry.
- Ship discipline: branch `arena/*` → `node --check` (via /tmp) / `py_compile` / YAML parse → commit → PR → `gh pr merge N --merge` → poll CI (`gh run list` loop) → append memory → reply Indonesian with honest bounds.
- Sandbox network allowlist: github.com, codeload.github.com, api.github.com, registry.npmjs.org, pypi.org, files.pythonhosted.org (raw.githubusercontent blocked → `gh api .../contents/... --jq .content | base64 -d`).
- No local rustc/browser: Rust verified by CI only; no screenshots. `.arena/` may be wiped by snapshots — reconstruct when missing.
- Deliberately skipped: `openVideoExportDialog` webcam guard; timeline webcam; boot pack prewarming; async shader compile.

## Key state (as of Task 31)
- **main = `d78ef1e`** (PR #56). Pin: upstream NTSCRT **v0.31.0 = `9b505fe08a25013f849beb6a2b757548ef50f71d`** (synced Task 30, PR #55). `.github/workflows/sync-upstream.yml` auto-bumps daily + opens PR; `build-and-deploy.yml` runs on pull_request (deploy gated to non-PR; ref-scoped concurrency).
- Engine: single active `shader_cache: HashMap<String, LoadedChain>` (Task 29 — revisit = pointer swap); live cap `stage_cap: dragging?640 : live+digital?480 : 0`; webcam advances `config.frame`+`glitch.time`; applyPreset digital → `base.frame=0`. CPU port parity for v0.31 rainbow: SIG_LEFT 123/SIG_SPAN 151, VcrU old_amount/old_time words 84/85, `old_band()` + magnet block (WGSL keys: ph=`key+8`, amp=`key+9`).
- **Finn (upstream) declined** (Issue #18 closed 2026-12-20): *"I'll probably pass on linking to anything, but thank you! I can just build my own web app easily enough, but I appreciate it!"* — no link, no PR. Do not re-pitch. MIT means no permission was ever needed. His earlier *"If you're willing to PR it, that would be amazing!"* remains public as social proof for media pitches.
- **TikTok verification track**: form requires TWO links (`Tautan 1*` + `Tautan 2*`), professional news media only — ✗ blogs/social/video, ✗ sponsored, subject-or-author OK. Drafted pitches (no AI mention) sent to user: Hackaday (tips), InfoQ, Hackster, Fossbytes, + Indonesian media (Dailysocial/Kumparan/IDN Times/Tekno Kompas/Liputan6). Self-publish (Medium/dev.to) does NOT qualify. User sends manually; on publication, verify links before form entry.

## Task 31 — SHIPPED: clipboard paste image input (PR #56, merge `d78ef1e`, CI `50762964158` success)
- `document`-level `paste` listener in `site/app.js` (next to `file-input` change handler): walks `clipboardData.items` for `kind=file` && `image/*` → `getAsFile()` → existing `loadImageFile()` (same guards/1920 downscale/`_lastSource`/`reset_digital_state`).
- Semantics: image-only anywhere → load (preventDefault); text-only → default; focused text field (INPUT text-like / TEXTAREA / contenteditable) + text AND image both present → text wins.
- Info dialog scope note lists Ctrl/⌘+V alongside Open Media and drag & drop.
