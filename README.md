# NTSCRT Web (Stage 1 — Still Images)

A standalone **WebAssembly + WebGPU** port of the real **[`finnmckenty/NTSCRT`](https://github.com/finnmckenty/NTSCRT)** pipeline, packaged to drop cleanly into its own GitHub repository and deploy automatically via GitHub Pages.

This is **not** standalone `ntsc-rs` and **not** a CSS/Canvas approximation. Every stage compiles and executes real upstream Rust and WGSL shader code in your browser on your GPU:

```text
Source (PNG / JPG / WebP)
  -> Crop                       (unmodified port/engine/src/crop.rs)
  -> Digital Video / Codec      (unmodified port/codec — real DCT + Video 1 + camera/sensor)
  -> NTSC                       (unmodified Vendor/ntsc-rs via YiqView + DeinterlaceMode::Bob)
  -> Downscale                  (unmodified port/engine/src/downscale.wgsl — 6 kernels)
  -> VCR Tape / Deck            (unmodified port/engine/src/glitch/vcr.{rs,wgsl} — 9 compute passes)
  -> Glitch / TV Receiver       (port/engine/src/glitch/stage.{rs,wgsl} — 3 compute passes)
  -> CRT Shaders                (librashader-runtime-wgpu v0.12.1 loading prepacked .wgsl.slangpkg)
  -> WebGPU <canvas> / Lossless PNG Export
```

All **51 official `presets/*.json`** and **7 CRT shader definitions** are fetched directly from the pinned upstream commit (`252d2c93c8fd9b032219638834dd107e0fa4283b`) during CI.

---

## Deploying to Your Own GitHub Repository

1. Create a **new empty GitHub repository** (for example, `ntscrt-web`).
2. Copy the contents of `web-ntscrt/` into the root of that repo and push to `main`:

```bash
cd web-ntscrt
git init -b main
git add .
git commit -m "Initial Stage 1 NTSCRT Web (WASM + WebGPU)"
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```

3. In GitHub, open **Settings -> Pages -> Build and deployment -> Source** and select **GitHub Actions**.
4. Wait for the **`Build & Deploy NTSCRT Web (WASM + WebGPU)`** workflow to finish (first build compiles `librashader-cli`, packs all 7 `.slangp` presets to `.wgsl.slangpkg`, compiles `ntscrt-web` to `wasm32-unknown-unknown`, and deploys `site/` to GitHub Pages).
5. Open your Pages URL from a WebGPU-capable browser (Chrome/Edge 113+ on desktop, supported Android Chrome devices, or Safari 26+).

> **Tip:** Check `assets/shaders/manifest.json` (or the **Info** dialog in the app) after the first CI run to verify which of the 7 CRT shaders packed cleanly into `.wgsl.slangpkg`. You can re-run the workflow manually with `strict_shaders: true` if you want CI to fail on any shader pack error.

---

## Stage 1 Scope & Honest Caveats

- **Included in Stage 1:**
  - PNG / JPEG / WebP image loading (drag-and-drop or file picker) + built-in SMPTE / convergence test patterns
  - Full CPU + WebGPU pipeline (Crop, Digital Video/Codec, NTSC, Downscale, VCR, Glitch/TV Receiver, CRT shaders)
  - All 51 official `presets/*.json` bundled in CI
  - Interactive Original / Processed split comparison and lossless PNG export (`Native Render`, `Max 1920px`, `Max 1280px`)
  - Real `ntsc-rs` JSON import/export
- **Deferred to Stage 2:**
  - Video import/export (WebCodecs / GIF) and timeline keyframes
  - Screen Loop / Howlaround multi-frame feedback pass (`Screen Loop/` presets still load and apply their Downscale, NTSC, VCR, Glitch, and CRT settings)
- **Browser / hardware requirements:**
  - Requires WebGPU (`navigator.gpu`) with at least 5 storage buffers and 1 storage texture per shader stage (guaranteed by the core WebGPU specification).
  - Browsers without WebGPU display an honest error notice instead of falling back to fake filters.
  - Because `librashader` `wasm32-unknown-unknown` support is relatively new (`v0.11.0+`, `v0.12.1` used here), multi-pass shaders such as `crt-royale` may hit WebGPU validation or adapter limits on some mobile GPUs.
  - On high-resolution images with Downscale OFF, the VCR stage enforces a memory safety check matching desktop NTSCRT and asks you to enable Downscale (e.g., `320`–`640 px`) or turn VCR off if it would exceed your GPU's buffer limit.

---

## What Changed From Upstream `NTSCRT`

`scripts/prepare-upstream.py` pulls pinned upstream commit `252d2c93c8fd9b032219638834dd107e0fa4283b` cleanly in CI without committing vendor forks. Only minimal targeted patches are applied to upstream source for `wgpu 30` and `wasm32`:

1. `port/engine/src/glitch/stage.rs`: `bind_group_layouts: &[&layout]` -> `bind_group_layouts: &[Some(&layout)]` for `wgpu 30`.
2. `port/engine/src/glitch/stage.rs`: `#[cfg(not(target_arch = "wasm32"))]` guard around `std::thread::spawn` in `start_rerun` (plus explicit `result` type annotation) so glitch runs synchronously in the browser.
3. `port/engine/src/glitch/vcr.rs`: unwrap `get_mapped_range_mut()` (`Result<BufferViewMut, MapRangeError>` in `wgpu 30`).

`ntsc-rs` is built with `default-features = false` to drop `rayon-core`/`num_cpus`, and `ntscrt-codec` runs automatically on Rayon's single-threaded `wasm32-unknown-unknown` fallback.

---

## Third-Party Notices & Licenses

Generated deployments copy `THIRD_PARTY_NOTICES.md`, `licenses/*`, and `librashader`'s `LICENSE.md` into `assets/licenses/`:

- **`finnmckenty/NTSCRT`** (`252d2c93c8fd9b032219638834dd107e0fa4283b`) — MIT License
- **`ntsc-rs`** (`valadaptive/ntsc-rs`) — MIT OR ISC OR Apache-2.0
- **`librashader` (`v0.12.1`)** — MPL-2.0 OR GPL-3.0-only
- **`libretro/slang-shaders`** — per-shader licenses (including GPL-2.0-or-later for `crt-royale`, GPL for `crt-aperture` & `crt-easymode`, MIT for `crt-hyllian`, public domain for `crtsim`)
