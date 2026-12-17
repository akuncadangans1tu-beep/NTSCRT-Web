# NTSCRT Web (Stage 1 — Still Images)

A standalone **WebAssembly + WebGPU** port of the real **[`finnmckenty/NTSCRT`](https://github.com/finnmckenty/NTSCRT)** pipeline, packaged to drop cleanly into its own GitHub repository and deploy automatically via GitHub Pages.

This is **not** standalone `ntsc-rs` and **not** a CSS/Canvas approximation. Every stage compiles and executes real upstream Rust and WGSL shader code in your browser on your GPU:

```text
Source (PNG / JPG / WebP)
  -> Crop                       (unmodified port/engine/src/crop.rs)
  -> Digital Video / Codec      (unmodified port/codec — real DCT + Video 1 + camera/sensor)
  -> NTSC                       (unmodified Vendor/ntsc-rs via YiqView + DeinterlaceMode::Bob)
  -> Downscale                  (downscale.wgsl on WebGPU; 1:1 CPU WASM port on WebGL2 fallback)
  -> VCR Tape / Deck            (vcr.{rs,wgsl} on WebGPU; 1:1 CPU WASM port on WebGL2 fallback)
  -> Glitch / TV Receiver       (glitch/stage.{rs,wgsl} on WebGPU; 1:1 CPU WASM port on WebGL2 fallback)
  -> CRT Shaders                (librashader-runtime-wgpu v0.12.1 — WebGPU or WebGL2)
  -> <canvas> / Lossless PNG Export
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
- **Dual backend & browser / hardware requirements:**
  - **Primary (WebGPU):** runs `downscale.wgsl`, `vcr.wgsl`, `glitch.wgsl`, and `librashader-runtime-wgpu` on the GPU. If hardware WebGPU is unavailable, it automatically retries with `force_fallback_adapter: true` (software WebGPU).
  - **Automatic Compatibility Fallback (WebGL2 + CPU WASM):** on older GPUs without WebGPU (for example, **Intel HD Graphics 3000**) or browsers without `navigator.gpu`, the app automatically falls back **with zero browser flags** to exact 1:1 Rust/WASM CPU ports of `downscale.wgsl`, `vcr.wgsl`, and `glitch.wgsl` (`wasm-crate/src/cpu_compute.rs`), fed verbatim by upstream `vcr::uniforms` / `vcr::bank` / `vcr::fm_band_taps` / `receiver::draw_constants` / `CompositeSignal::signal_taps`. CRT shaders run through `wgpu`'s `webgl` (`Backends::GL` / WebGL2) backend; if a heavy shader exceeds WebGL2 limits, lighter packed shaders (`easymode`, `aperture`, `sim`, `hyllian`, etc.) are tried automatically.
  - No fake CSS/Canvas filters are used in any mode.
  - Because `librashader` `wasm32-unknown-unknown` support is relatively new (`v0.11.0+`, `v0.12.1` used here), multi-pass shaders such as `crt-royale` may hit WebGPU or WebGL2 validation/adapter limits on older GPUs.
  - On high-resolution images with Downscale OFF, the VCR stage enforces a memory safety check matching desktop NTSCRT (capped at 192 MB in CPU compatibility mode) and asks you to enable Downscale (e.g., `256`–`480 px`) or turn VCR off if needed.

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
