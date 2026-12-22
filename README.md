# NTSCRT Web (Stage 2 — Images + Video)

A standalone **WebAssembly + WebGPU** (with automatic **WebGL2 + CPU WASM** fallback) port of the real **[`finnmckenty/NTSCRT`](https://github.com/finnmckenty/NTSCRT)** pipeline, packaged to drop cleanly into its own GitHub repository and deploy automatically via GitHub Pages. The live preview runs inside a **Web Worker** with automatic main-thread fallback, and the app installs as a **PWA** with an offline shell.

This is **not** standalone `ntsc-rs` and **not** a CSS/Canvas approximation. Every stage compiles and executes real upstream Rust and WGSL shader code in your browser:

```text
Source (PNG / JPG / WebP  OR  MP4 / WebM / MOV Video)
  -> Crop                       (unmodified port/engine/src/crop.rs)
  -> Digital Video / Codec      (unmodified port/codec — real DCT + Video 1 + camera/sensor)
  -> NTSC                       (unmodified Vendor/ntsc-rs via YiqView + DeinterlaceMode::Bob)
  -> Downscale                  (downscale.wgsl on WebGPU; 1:1 CPU WASM port on WebGL2 fallback)
  -> VCR Tape / Deck            (vcr.{rs,wgsl} on WebGPU; 1:1 CPU WASM port on WebGL2 fallback)
  -> Glitch / TV Receiver       (glitch/stage.{rs,wgsl} on WebGPU; 1:1 CPU WASM port on WebGL2 fallback)
  -> CRT Shaders                (librashader-runtime-wgpu v0.12.1 — WebGPU or WebGL2)
  -> <canvas> / PNG Export / Offline WebCodecs Video Export (WebM VP9/VP8+Opus, MP4 H.264+AAC)
```

All official `presets/*.json` (53 at the current pin) and **7 CRT shader definitions** are fetched directly from the pinned upstream commit (`d9c751d798a16631bded850f4b94f5dcbe9d9777`) during CI.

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

## Stage 2 Scope & Honest Caveats

- **Included (Stage 1 + Stage 2):**
  - PNG / JPEG / WebP image loading (drag-and-drop or file picker) + built-in SMPTE / convergence test patterns
  - **Live webcam source** (`getUserMedia`): the device camera runs through the full NTSCRT pipeline in real time (~30 fps preview; the Webcam button starts/stops it, and the camera releases on any source switch, page close, or unplug). A live stream can't be seeked, so the clip timeline and frame-by-frame video export stay file-only — **Export PNG** snapshots the current webcam frame
  - MP4 / WebM / MOV video import with native HTML5 `<video>` decode, live playback with audio, coalesced frame preview (caps at 960px on WebGL2 CPU mode to keep older GPUs responsive), frame-by-frame stepping (`←` / `→`), timeline scrub, Loop / Mute, FPS selector, In/Out trim (`I` / `O` or `[` / `]`), and keyboard `Space` play/pause
  - Deterministic offline frame-by-frame **Export Video** via WebCodecs + vendored pure-ESM MIT muxers (`site/vendor/webm-muxer.mjs` & `site/vendor/mp4-muxer.mjs`): exact constant-FPS output (never drops frames even on slow CPU compatibility mode), progress + ETA + Cancel, optional original audio muxing (Opus in WebM / AAC in MP4), and automatic `MediaRecorder` real-time fallback if WebCodecs is unavailable. Output resolution is shaped solely by the **Aspect Ratio** setting — Source (original, native size), 16:9 / 4:3 / 1:1 / 9:16 / 21:9 presets, or a custom W:H ratio — composited as a letterbox (black bars, nothing cropped, never upscaled: the box is the smallest of that ratio containing the native render). Frames render in parallel across an export worker pool sized to the device — `min(CPU cores, memory tier)` where the tier is 1 worker on ≤2 GB RAM, 2 on ≤4 GB, and up to 6 beyond that — one NTSCRT session per worker on a private OffscreenCanvas, modeled on [ntsc-rs-web](https://github.com/ntsc-rs/ntsc-rs-web)'s effect-worker pool — with SIMD-enabled wasm (`+simd128`)
  - Real `finnmckenty/NTSCRT` math across every video frame (advancing `frame` and `glitch.time` per frame)
  - All official `presets/*.json` bundled in CI, interactive Original / Processed split comparison, lossless PNG / Frame PNG export, and real `ntsc-rs` JSON import/export
  - Animated **GIF export** (vendored MIT `gifenc`; silent, with an honest size warning) alongside MP4/WebM
  - **Timeline keyframes** over video clips: whole-state snapshots (NTSC / Glitch / Digital / CRT params) at the playhead, interpolated with upstream `Timeline.swift` / `port/engine/src/timeline.rs` easing rules and applied to preview, WebCodecs exports, GIF, and the MediaRecorder fallback
  - **Screen Loop / Howlaround** multi-frame feedback (`wasm-crate/src/howl/`): upstream's 23 camera knobs, pose/screen geometry, and run-up plan, with the `howl.wgsl` camera + blur kernels ported to CPU (one path for WebGPU and WebGL2) and the TV ring fed through the same CRT chain every pass; `Screen Loop/` presets apply their camera settings
  - **Persistent inter-frame `DigitalVideoRenderer` state** across video frames and exports (a new source asset resets it)
  - **Live preview in a Web Worker with self-healing fallback** (`site/preview-worker.js`): the preview's entire NTSCRT session runs inside a module worker on a private `OffscreenCanvas` and reaches the screen through a CPU-mirror readback (`putImageData`), so heavy CRT frames never block the main thread — the WASM module is compiled once at boot and shared with the worker as a ready-to-instantiate handle (no second compile on the critical path). If module workers / `OffscreenCanvas` are missing, or the worker crashes, times out, or wedges (watchdogs: init 20 s, first frame 12 s, later renders 30 s), the app tears the worker down, rebuilds the session on the main thread, and re-seeds the current source (paused video frame re-grabbed from the element, stills replayed from cache) so the preview comes back instead of dying on `no source image loaded`. A CRT pack that won't load disables CRT with a notice carrying the root cause instead of deadlocking the preview.
  - **Installable PWA with an offline shell** (`site/sw.js` + `site/manifest.webmanifest`): app shell, wasm, preview worker, and manifests are precached for offline use; navigations are network-first (deploys appear immediately) with a cache fallback, all other same-origin assets stale-while-revalidate; 192/512 icons and `display: standalone`.
- **Future scope:**
  - Screen Loop's camcorder counter (wasm has no font files — upstream also burns in none without a font) and the preview's green-dot drag pad
  - `crt-easymode` on phones (see caveats below)
- **Dual backend & browser / hardware requirements:**
  - **Primary (WebGPU):** runs `downscale.wgsl`, `vcr.wgsl`, `glitch.wgsl`, and `librashader-runtime-wgpu` on the GPU. If hardware WebGPU is unavailable, it automatically retries with `force_fallback_adapter: true` (software WebGPU).
  - **Automatic Compatibility Fallback (WebGL2 + CPU WASM):** on older GPUs without WebGPU (for example, **Intel HD Graphics 3000**) or browsers without `navigator.gpu`, the app automatically falls back **with zero browser flags** to exact 1:1 Rust/WASM CPU ports of `downscale.wgsl`, `vcr.wgsl`, and `glitch.wgsl` (`wasm-crate/src/cpu_compute.rs`), fed verbatim by upstream `vcr::uniforms` / `vcr::bank` / `vcr::fm_band_taps` / `receiver::draw_constants` / `CompositeSignal::signal_taps`. CRT shaders run through `wgpu`'s `webgl` (`Backends::GL` / WebGL2) backend; if a heavy shader exceeds WebGL2 limits, lighter packed shaders (`easymode`, `aperture`, `hyllian`, `glow_gauss`, `glow_lanczos`, `royale`) are tried automatically (`sim` is excluded from auto-selection due to an upstream `librashader-reflect` `PassFeedback0_` limitation).
  - No fake CSS/Canvas filters are used in any mode.
  - Because `librashader` `wasm32-unknown-unknown` support is relatively new (`v0.11.0+`, `v0.12.1` used here), multi-pass shaders such as `crt-royale` may hit WebGPU or WebGL2 validation/adapter limits on older GPUs.
  - On high-resolution images/videos with Downscale OFF, the VCR stage enforces a memory safety check matching desktop NTSCRT (capped at 192 MB in CPU compatibility mode) and asks you to enable Downscale (e.g., `256`–`480 px`) or turn VCR off if needed.

---

## What Changed From Upstream `NTSCRT`

`scripts/prepare-upstream.py` pulls pinned upstream commit `d9c751d798a16631bded850f4b94f5dcbe9d9777` cleanly in CI without committing vendor forks. Only minimal targeted patches are applied to upstream source for `wgpu 30` and `wasm32`:

1. `port/engine/src/glitch/stage.rs`: `bind_group_layouts: &[&layout]` -> `bind_group_layouts: &[Some(&layout)]` for `wgpu 30`.
2. `port/engine/src/glitch/stage.rs`: `#[cfg(not(target_arch = "wasm32"))]` guard around `std::thread::spawn` in `start_rerun` (plus explicit `result` type annotation) so glitch runs synchronously in the browser.
3. `port/engine/src/glitch/vcr.rs`: unwrap `get_mapped_range_mut()` (`Result<BufferViewMut, MapRangeError>` in `wgpu 30`).
4. `librashader-runtime-wgpu/src/samplers.rs`: guard `border_color` behind `Features::ADDRESS_MODE_CLAMP_TO_BORDER` so `glow` / `hyllian` / `royale` samplers don't panic on WebGL2.

`ntsc-rs` is built with `default-features = false` to drop `rayon-core`/`num_cpus`, and `ntscrt-codec` runs automatically on Rayon's single-threaded `wasm32-unknown-unknown` fallback.

---

## Troubleshooting

- **Mobile preview black with no error:** the app force-reconfigures the
  WebGPU surface whenever the page regains focus or visibility (browsers can
  silently invalidate the swapchain on blur). The canvas draws a thin teal
  edge frame — if it is visible, the surface is presenting. Open **Info** and
  check *Renders* (must tick up), *Surface Fails*, *GPU Errors*, *Canvas
  Size*, and *Alpha Mode* to pinpoint a display-chain issue.
- **Export freezes or the page stops responding:** every export step now
  races the **Cancel** button, encoder flushes have hard timeouts, and a
  watchdog aborts automatically after 3 minutes without progress (you'll
  see *"Export stalled…"* instead of a dead page). If it happens:
  hard-refresh, start with **Quick Test (5s)** at **480/640 px**, and
  uncheck **Keep original audio** for large sources — files over 512 MB
  skip audio automatically to protect memory. Still misbehaving? Send the
  exact on-screen message.
- **Teal edge frame never appears (GPU canvas not compositing):** the app
  detects this automatically — it probes the canvas corner (which the blit
  always paints teal) after each render and, after three consecutive misses,
  switches to the **CPU mirror** on its own: the identical pipeline + blit
  read back into a 2D canvas, bypassing the WebGPU/WebGL swapchain entirely
  (slower preview, full feature parity including Compare). Returning to the
  tab retries the GPU canvas once, silently. Manual override lives in
  **Info → Present** (cycle: Auto → GPU canvas → CPU mirror).
- **Notice: "Preview worker problem (…) — switched to the built-in main-thread renderer":**
  this is the self-healing path, not an error. The preview worker didn't
  answer its watchdog (init 20 s, first frame 12 s, later renders 30 s —
  slow shader compile, lost context, crash, or a wedged RPC chain), so
  the app terminated it, rebuilt the session on the main thread, and
  re-seeded the source; the preview continues from there. A one-off
  appearance is fine (expect a short pause first). If it shows up on
  every load, send the exact notice text.
- **Notice: "CRT shader could not load (…)":** CRT is switched off for
  that session so the preview never deadlocks; the parenthesized text is
  the root cause (timeout, HTTP status, or wasm error). Crop / Digital /
  NTSC / Downscale / VCR / Glitch keep running — flip the CRT toggle
  back on after fixing the cause, or reload. On WebGL2 a timed-out load
  fails fast instead of retrying every fallback pack with the same
  timeout.

## Performance notes

- **Video/GIF export** pipelines one frame ahead: the next frame's video
  seek + grab runs while the current frame renders and encodes, which hides
  most of the per-frame seek latency (the dominant export cost on mobile).
- **GIF export** reuses its quantization palette across frames, refreshing
  only on a sampled scene-change signal or every 15 frames, instead of
  re-quantizing every frame.
- The WASM build targets baseline WebAssembly SIMD
  (`-C target-feature=+simd128` in `.cargo/config.toml`), which
  auto-vectorizes the CPU pixel pipelines (WebGL2/CPU compat mode, export
  readback paths) — typically 1.3–2.5× on CPU-bound stages. Browser floor:
  Chrome 84+, Firefox 89+, Safari 16.4+.
- **CPU-mirror present** (the fallback for browsers whose GPU canvas never
  composites) pools its surface-sized target texture, records the blit and
  the readback copy in one command-buffer submit (one sync point per frame
  instead of two), unpacks rows straight into the final buffer, and the JS
  side hands the returned bytes to `putImageData` with no extra full-frame
  copy — roughly halving the mirror's per-frame overhead.
- **WebGL2/CPU compat preview** no longer clones the full source frame per
  video frame when no CPU stage (crop/Digital/NTSC) touched it — the
  compat stage reads the source directly.
- **Per-frame UI chatter is throttled**: the stats line and chroma debug
  readout repaint at 4 Hz (`state.lastStats` stays per-frame), the canvas
  size syncs through a `ResizeObserver` dirty flag instead of a layout read
  on every render, and the chroma meter's full-frame scan runs every 3rd
  frame in integer math.
- **Slider drags render at interactive cost**: while any range slider is
  dragged the preview drops to DPR 1 (quarter pixels), and NTSC/Digital
  drags additionally cap the CPU stage at 640 px — the pointer-up settle
  render restores full resolution and quality. Exports are never capped
  by these limits.
- **The heavy lifting happens off the main thread**: preview renders run
  in the worker session (see the Scope section), keeping input, timeline
  scrubbing, and the UI responsive during full-resolution CRT frames —
  only the final `putImageData` blit runs on the main thread.

## Third-Party Notices & Licenses

Generated deployments copy `THIRD_PARTY_NOTICES.md`, `licenses/*`, and `librashader`'s `LICENSE.md` into `assets/licenses/`:

- **`finnmckenty/NTSCRT`** (`d9c751d798a16631bded850f4b94f5dcbe9d9777`) — MIT License
- **`ntsc-rs`** (`valadaptive/ntsc-rs`) — MIT OR ISC OR Apache-2.0
- **`librashader` (`v0.12.1`)** — MPL-2.0 OR GPL-3.0-only
- **`libretro/slang-shaders`** — per-shader licenses (including GPL-2.0-or-later for `crt-royale`, GPL for `crt-aperture` & `crt-easymode`, MIT for `crt-hyllian`, public domain for `crtsim`)
- **`webm-muxer` (`5.1.4`) & `mp4-muxer` (`5.2.2`)** (Vanilagy) — MIT License (vendored under `site/vendor/` with full license texts)
