# NTSCRT-Web — Session Memory (Tasks 1–29)

## Project
Fork of Finn McKenty's NTSCRT for the web: 51 look presets + 7 CRT shader packs (pinned upstream `252d2c93`), NTSC/Digital/Glitch/Loop stages, export MP4/WebM/GIF/PNG, PWA offline. Demo: https://akuncadangans1tu-beep.github.io/NTSCRT-Web/

## Task 27 — SHIPPED (PR #52 `b876b7f`, merge `c215cd0`, CI `50455042781` success)
- User report: "Kamera ngebug, pas ganti effect freeze". Diagnosis: 4 compounding costs.
- **Fixes**: (a) `pushSourceCoalesced` — one in-flight source push (drop stale frame, reschedule last); reset in `finishSessionRebuild`; (b) `applyPreset` — `renderNow()` BEFORE `await ensureShaderLoaded(...)` (instant repaint); (c) `ensureShaderLoaded` supersession — `loadingShader !== id` returns null; (d) webcam source push cap 30 ms.
- Honest bound given: pack compile duration itself unchanged (single worker, sync wasm).

## Task 28 — SHIPPED (PR #53 `530a978`, merge `ce81610`, CI `50456475655` success)
- User: "Yang digital. TERUS BUATIN LEBIH CEPAT!"
- `liveStageCapActive()` in site/app.js = `!state.exporting && (state.webcam || state.videoPlaying) && state.config?.digital?.enabled`; `stage_cap: state.stageDragging || liveStageCapActive() ? 640 : 0` (buildRenderPayload ~:585). Exports full-res verified (exportPng :3430 / runVideoExport :3207 set exporting=true before buildRenderPayload).

## Task 29 — SHIPPED (PR #54 `b1ca9ba`, merge `24d720c`, CI `50459237590` success)
- User "Tetap freeze" after 27+28 → evidence round: engine reads + upstream preset JSONs via `gh api`.
- **Preset evidence**: digital looks (Webcam/CD-ROM/MiniDV/Chunky) = `digital.enabled:true`, `shader.enabled:false`, `ntsc:false` → entering digital is NOT a pack compile.
- **Real causes found**: (a) `load_shader_pack` replaced the single `chain` → every CRT-pack switch = full librashader recompile blocking the worker for seconds; (b) frame index left over from clip/export → first Digital render re-coded ≤6 captures (engine comment literally: "changing a preset then freezes the tab"); (c) per-frame digital cost at 640 on pre-2015 CPUs.
- **Fixes**: `shader_cache: HashMap<String, LoadedChain>` in engine.rs (first visit compiles once, revisit = pointer swap; previous active moves into cache on replace; same-id early return; params re-applied every render `defaults.clone()`+overrides → cached chains safe; `load_shader_params` benefits too); applyPreset digital → `base.frame = 0` (kills rerun burst; live pushes overwrite next tick); live cap 640→**480** (`stage_cap: state.stageDragging ? 640 : liveStageCapActive() ? 480 : 0`; drag bar stays 640; stills full-res); webcam pushes advance `config.frame` (30 fps clock) + `glitch.time` (codec keyframe cadence + animated glitch on live looks).
- Memory bound: ≤7 packs retained; tune cap if an old iGPU complains.
- Verified: node --check OK; Rust compiled in CI (no local rustc/cargo; `insert(prev.id.clone(), prev)` avoids partial-move).

## Standing rules & environment
- Web search/fetch blocked in sandbox except allowlist: github.com, codeload.github.com, api.github.com, registry.npmjs.org, pypi.org, files.pythonhosted.org (use `gh api` for raw file content).
- Outreach Issue #18 = manual paste only (gh 403 on external repo; token scoped to own repo).
- Ship discipline: `node --check` via /tmp copy; single commit; PR; `gh pr merge N --merge`; watch CI (`gh run list`/`gh run view`); append memory; reply in Indonesian with honest bounds.
- No local rustc/browser: Rust verified by CI only; screenshots/preview impossible in sandbox.
