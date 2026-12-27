// Frontend controller driving the real ntscrt-web WASM + WebGPU session.
// Zero fake CSS/Canvas approximations: every stage executes upstream NTSCRT code.

import { generatePattern } from "./sample.js";
import {
  createFrameGrabber,
  exportGifOffline,
  exportVideoMediaRecorder,
  exportVideoOffline,
  formatTime,
  isVideoFile,
  loadVideoElement,
  probeVideoExportSupport,
  seekVideo,
} from "./video.js";
import {
  el,
  makeSelectControl,
  makeSliderControl,
  makeToggleControl,
  shaderPresentation,
  shaderSections,
} from "./param-ui.js";
import { EASINGS, applyEval, evaluateTimeline } from "./timeline.js";
import { gateSession, sessionBusy, setSessionFlushHandler, resetSessionGate } from "./session-gate.js";

// Offline shell (works like ntsc-rs-web's Workbox PWA): sw.js precaches
// the app + wasm on install and serves stale-while-revalidate afterwards,
// so the site keeps opening without a network after the first visit.
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  });
}

const $ = (id) => document.getElementById(id);

const state = {
  wasm: null,
  // Compiled once at boot and shared with the preview worker (a
  // structured clone of WebAssembly.Module is a cheap handle copy).
  wasmModule: null,
  session: null,
  meta: null,
  shaderManifest: null,
  presetIndex: [],
  activePresetId: null,
  activePresetMeta: null,
  activeTab: "shader",
  sourcePatternIdx: 0,
  sourceSize: { width: 960, height: 720 },
  // Last still source pushed to the session (pattern / image bytes) —
  // replayed after any session swap, because a fresh session has no source
  // at all and Rust answers every render with "no source image loaded".
  // Video frames are NOT cached here (the grabber reuses its buffer);
  // finishSessionRebuild re-grabs those straight from the <video> element.
  _lastSource: null,
  croppedSize: { width: 960, height: 720 },
  compareEnabled: false,
  compareSplit: 0.5,
  shaderParamsMeta: {},
  shaderPacksCache: {},
  loadingShader: null,
  // Id of the CRT pack the CURRENT session has loaded, cached on the main
  // thread so slider-drag renders skip the per-frame loaded_shader_id RPC
  // round-trip. Set on every successful load; nulled on every session swap
  // (finishSessionRebuild) so a fresh session re-verifies authoritatively.
  loadedShaderId: null,
  renderQueued: false,
  exporting: false,
  sessionPoisoned: false,
  currentStep: "init",
  poisonStep: null,
  poisonCause: null,
  lastConsolePanic: null,
  stepLog: [],
  config: null,
  adapterInfo: null,

  // Stage 2 video state
  video: null, // { video, url, file, name, width, height, duration }
  videoGrabber: createFrameGrabber(),
  videoFps: 30,
  videoLoop: true,
  videoMuted: false,
  videoTrimIn: 0,
  videoTrimOut: 0,
  videoPlaying: false,
  videoLoopHandle: null,
  videoUseRvfc: false,
  videoFrameBusy: false,
  videoLastRenderedTime: -1,
  videoAbort: null,

  // Live camera source (getUserMedia) — deliberately separate from video
  // mode: a MediaStream can't be seeked, so clip/timeline/export paths
  // (all keyed on state.video) stay inert while it's active. PNG export
  // still works — it snapshots the current session frame.
  webcam: null, // { stream, video, handle, rvfc, lastPush }
  webcamFrameBusy: false,
  // Worker-mode source coalescing: at most ONE set_source_rgba in flight
  // (see pushSourceCoalesced) so a busy worker can't accumulate a frame
  // backlog.
  _srcPushInFlight: false,

  // Preview present policy: "auto" (default — probe the GPU canvas and fall
  // back to the CPU mirror when it isn't compositing), "gpu" or "cpu" forced
  // from the Info dialog. Legacy ntscrt-present values are ignored so old
  // installs re-detect automatically.
  presentMode: (() => {
    try {
      const v = localStorage.getItem("ntscrt-present-v2");
      return v === "gpu" || v === "cpu" ? v : "auto";
    } catch {
      return "auto";
    }
  })(),
  // Preview quality is separate from export quality. Auto adapts to measured
  // render latency; Fast caps CPU stages aggressively; Full disables the
  // persistent preview caps. Exports always remain full quality.
  previewQuality: (() => {
    try {
      const v = localStorage.getItem("ntscrt-preview-quality-v1");
      return ["auto", "fast", "full"].includes(v) ? v : "auto";
    } catch {
      return "auto";
    }
  })(),
  _autoPreviewTier: 0,
  _autoPreviewSlowCount: 0,
  _autoPreviewFastCount: 0,
  // Auto-mode present health: last probe result, consecutive-miss counter,
  // and a one-shot "try the GPU canvas again" request (armed on focus when
  // running on the mirror).
  _gpuHealthy: true,
  _gpuMisses: 0,
  _gpuRetry: false,
  // Canvas-vs-stage sync: ResizeObserver marks this dirty so renders don't
  // force a layout read (clientWidth) every frame.
  _stageDirty: true,
  // Interactive CPU-stage preview cap: true while an NTSC/Digital slider
  // is held (payload asks for a 640px input unless Fast preview is active),
  // and _stageCapUsed tracks whether a capped render actually went out.
  stageDragging: false,
  _stageCapUsed: false,
  _renderPending: false,
  _retryTimer: null,
  // Preview session placement: workerMode = the NtScrtSession lives in
  // preview-worker.js (ntsc-rs-web architecture — rendering + CRT off the
  // main thread) and presents through the CPU-mirror path; false = the
  // classic main-thread session (fallback).
  workerMode: false,
  _previewWorker: null,
  // Recovery bookkeeping: first successful worker frame, and a one-shot
  // latch so worker → main-thread fallback can never run twice.
  _workerRenderOk: false,
  _workerFallbackTried: false,
  // ANY slider drag drops the canvas DPR (quarter pixels for CRT, blit,
  // present, and mirror readback); stageDragging additionally arms a
  // CPU-stage cap for NTSC/Digital sliders (unless Fast is stricter).
  sliderDragging: false,
  _dprUsed: false,
};

// After deferred session calls (set_source_rgba, resize, force_reconfigure,
// …) flush once no async wasm call holds the borrow, re-render so the
// preview reflects them.
setSessionFlushHandler(() => scheduleRender());

// Capture Rust panic / WebGL2 / unhandled errors into `lastConsolePanic` so the
// UI banner shows the exact panic belonging to the step that actually trapped
// (never masked by an earlier non-fatal error like `sim`'s PassFeedback0_).
const _origConsoleError = console.error.bind(console);
console.error = (...args) => {
  const joined = args.map((a) => (a instanceof Error ? a.stack || a.message : String(a))).join(" ");
  if (/panicked|unreachable|out of bounds|wgpu|webgl|ntscrt-web|validation|invalid/i.test(joined)) {
    state.lastConsolePanic = joined.slice(0, 600);
  }
  _origConsoleError(...args);
};
window.addEventListener("error", (ev) => {
  if (!state.lastConsolePanic && ev.message) {
    state.lastConsolePanic = String(ev.message).slice(0, 600);
  }
});
window.addEventListener("unhandledrejection", (ev) => {
  if (!state.lastConsolePanic && ev.reason) {
    state.lastConsolePanic = String(ev.reason).slice(0, 600);
  }
});
window.addEventListener("pagehide", () => {
  // Leaving the page must release the camera track — the light goes off.
  stopWebcam();
});

function isWasmPoisonError(err) {
  const s = String(err || "");
  // NOTE: "recursive use of an object" is wasm-bindgen's re-entrancy guard —
  // a JS-side throw that leaves the wasm instance fully alive. It must NOT
  // poison the session (the session gate prevents it; if one slips through,
  // show it and keep working).
  return /RuntimeError:\s*unreachable|unreachable executed|panicked at/i.test(s);
}

function recordSessionFailure(step, err) {
  const msg = String(err || "").slice(0, 260);
  const poisoned = isWasmPoisonError(err);
  state.stepLog.push(`${step} [${poisoned ? "PANIC" : "err"}]: ${msg}`);
  if (state.stepLog.length > 6) state.stepLog.shift();

  if (poisoned) {
    state.sessionPoisoned = true;
    // Lock onto the FIRST fatal WASM trap (preferring console_error_panic_hook details).
    if (!state.poisonStep) state.poisonStep = step;
    if (!state.poisonCause) {
      if (state.lastConsolePanic) {
        state.poisonCause = state.lastConsolePanic;
      } else if (!/recursive use of an object/i.test(msg)) {
        state.poisonCause = String(err || "").slice(0, 600);
      } else {
        state.poisonCause = String(err || "").slice(0, 600);
      }
    }
  }
}

function formatPoisonBanner(fallbackMsg) {
  const where = state.poisonStep ? `Fatal step: ${state.poisonStep}. ` : "";
  const cause = state.poisonCause || state.lastConsolePanic || fallbackMsg;
  const trail = state.stepLog.length > 1 ? ` | History: ${state.stepLog.join(" -> ")}` : "";
  const safeUrl = `${location.pathname}?nocrt=1`;
  return `${where}${cause}${trail} — Refresh to reset WASM (or open ${safeUrl} to boot with CRT off).`;
}

function makeDefaultConfig(meta) {
  return {
    version: 4,
    frame: 0,
    compare_split: -1,
    crop: { enabled: false, ratio: "4:3", x: 0.5, y: 0.5, scale: 1.0 },
    digital: { enabled: false, values: { ...meta.digital_starting } },
    ntsc: { enabled: true, settings: structuredClone(meta.ntsc_defaults) },
    downscale: { enabled: true, width: 320, method: "area" },
    glitch: { enabled: true, values: { ...meta.glitch_defaults }, time: 0.0 },
    shader: { enabled: true, preset: null, params: {} },
    howl: { enabled: false, values: {}, seconds: 5 },
    timeline: { enabled: false, keys: [] },
  };
}

function showError(title, message) {
  const banner = $("error-banner");
  $("error-title").textContent = title;
  $("error-message").textContent = message;
  const copyBtn = $("error-copy");
  copyBtn.hidden = false;
  copyBtn.textContent = "Copy";
  copyBtn.onclick = async () => {
    const text = `${title}\n${message}`;
    let ok = false;
    try {
      await navigator.clipboard.writeText(text);
      ok = true;
    } catch {
      try {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        ok = document.execCommand("copy");
        ta.remove();
      } catch {
        ok = false;
      }
    }
    copyBtn.textContent = ok ? "Copied!" : "Copy failed";
    setTimeout(() => {
      copyBtn.textContent = "Copy";
    }, 1500);
  };
  banner.hidden = false;
}

function clearError() {
  if (state.sessionPoisoned) return;
  $("error-banner").hidden = true;
}

function showNotice(message) {
  $("notice-message").textContent = message;
  $("notice-banner").hidden = false;
}

function hideNotice() {
  $("notice-banner").hidden = true;
}

function setLoading(visible, text = "") {
  const overlay = $("loading-overlay");
  overlay.hidden = !visible;
  if (text) $("loading-text").textContent = text;
}

let lastTabDotsSignature = null;

function updateTabDots() {
  const c = state.config;
  if (!c) return;
  const vcrOn = Boolean(c.glitch.enabled && Number(c.glitch.values[state.meta.vcr_id] ?? 0) >= 0.5);
  const enabledMap = {
    crop: c.crop.enabled,
    digital: c.digital.enabled,
    ntsc: c.ntsc.enabled,
    downscale: c.downscale.enabled,
    vcr: vcrOn,
    glitch: c.glitch.enabled,
    shader: c.shader.enabled && Boolean(c.shader.preset),
    howl: Boolean(c.howl?.enabled),
    timeline: Boolean(c.timeline?.enabled && c.timeline.keys?.length),
  };
  const signature = Object.entries(enabledMap).map(([key, on]) => `${key}:${on ? 1 : 0}`).join("|");
  if (signature === lastTabDotsSignature) return;
  lastTabDotsSignature = signature;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const key = btn.dataset.tab;
    btn.classList.toggle("enabled", Boolean(enabledMap[key]));
  });
}

function updatePipelineStrip(stats) {
  const c = state.config;
  const vcrOn = Boolean(c.glitch.enabled && Number(c.glitch.values[state.meta.vcr_id] ?? 0) >= 0.5);
  const items = [
    ["Source", true],
    ["Crop", c.crop.enabled],
    ["Digital", c.digital.enabled],
    ["NTSC", c.ntsc.enabled],
    ["Scale", c.downscale.enabled],
    ["VCR", vcrOn],
    ["Glitch", c.glitch.enabled],
    ["CRT", c.shader.enabled && Boolean(c.shader.preset)],
  ];
  const stripKey = items.map(([, on]) => (on ? "1" : "0")).join("");
  if (state._lastStripKey !== stripKey) {
    state._lastStripKey = stripKey;
    const strip = $("pipeline-strip");
    strip.replaceChildren();
    items.forEach(([label, on], i) => {
      if (i > 0) strip.appendChild(el("span", { class: "pipe-arrow", text: "›" }));
      strip.appendChild(el("span", { class: on ? "pipe-chip on" : "pipe-chip", text: label }));
    });
  }
  if (stats) {
    state.lastStats = stats;
    // CPU ms / render count change every frame — repaint the stats text at
    // 4 Hz instead of per-frame (state.lastStats above stays fresh).
    const now = performance.now();
    if (now - (state._lastStatsUiAt || 0) < 250) return;
    state._lastStatsUiAt = now;
    const dimsText = `${stats.source_width}×${stats.source_height} → ${stats.input_width}×${stats.input_height} → ${stats.render_width}×${stats.render_height} (${stats.render_multiple}×)`;
    if (state._lastDimsText !== dimsText) {
      state._lastDimsText = dimsText;
      $("stat-dims").textContent = dimsText;
    }
    const modeTag =
      stats.mode === "webgl2-compat"
        ? "WebGL2+CPU"
        : stats.mode === "webgpu-software"
          ? "WebGPU SW"
          : "WebGPU";
    const wallText = Number.isFinite(state._lastRenderWallMs) ? ` · wall ${state._lastRenderWallMs.toFixed(1)}ms` : "";
    const perfText = `${modeTag} · CPU ${stats.cpu_ms}ms${wallText} · ${stats.renders} renders`;
    if (state._lastPerfText !== perfText) {
      state._lastPerfText = perfText;
      $("stat-perf").textContent = perfText;
    }
  }
}

function previewQualityLabel() {
  if (state.previewQuality === "auto" && state._autoPreviewTier > 0) {
    return `Auto · ${state._autoPreviewTier === 1 ? "Balanced" : "Fast"}`;
  }
  return state.previewQuality[0].toUpperCase() + state.previewQuality.slice(1);
}

// Auto quality responds to measured render latency rather than hardware
// labels. It lowers preview work after sustained slow frames and restores
// detail only after a longer run of fast frames to avoid quality oscillation.
function observeAutoPreviewLatency(renderMs) {
  if (state.previewQuality !== "auto" || state.exporting || !Number.isFinite(renderMs)) return;
  const previousTier = state._autoPreviewTier;
  if (renderMs >= 100) {
    state._autoPreviewTier = 2;
    state._autoPreviewSlowCount = 0;
    state._autoPreviewFastCount = 0;
  } else if (renderMs >= 55) {
    state._autoPreviewSlowCount += 1;
    state._autoPreviewFastCount = 0;
    if (state._autoPreviewSlowCount >= 3) {
      state._autoPreviewTier = Math.min(2, state._autoPreviewTier + 1);
      state._autoPreviewSlowCount = 0;
    }
  } else if (renderMs < 35) {
    state._autoPreviewSlowCount = 0;
    state._autoPreviewFastCount += 1;
    if (state._autoPreviewFastCount >= 60) {
      state._autoPreviewTier = Math.max(0, state._autoPreviewTier - 1);
      state._autoPreviewFastCount = 0;
    }
  } else {
    state._autoPreviewSlowCount = 0;
    state._autoPreviewFastCount = 0;
  }
  if (state._autoPreviewTier !== previousTier) {
    state._stageDirty = true;
    state._renderPending = true;
    updatePreviewQualityButton();
  }
}

function updatePreviewQualityButton() {
  const btn = $("btn-preview-quality");
  if (!btn) return;
  btn.textContent = `Preview: ${previewQualityLabel()}`;
  btn.setAttribute("aria-label", `Preview quality: ${previewQualityLabel()}`);
  btn.title = "Cycle Auto → Fast → Full. Auto adapts preview detail to measured render time; exports stay full quality.";
}

function syncCanvasSize() {
  if (!state.session) return;
  const stage = $("canvas-stage");
  const canvas = $("ntscrt-canvas");
  // While ANY slider is dragged, drop the DPR multiplier: the CRT pass,
  // blit, present, and mirror readback then run at a quarter of the
  // pixels — the dominant per-drag cost on weak GPUs. Releasing the slider
  // restores the selected preview-quality DPR.
  const dprLimit = state.sliderDragging || state.previewQuality === "fast" || (state.previewQuality === "auto" && state._autoPreviewTier > 0) ? 1 : 2;
  const dpr = Math.min(window.devicePixelRatio || 1, dprLimit);
  const w = Math.max(1, Math.round(stage.clientWidth * dpr));
  const h = Math.max(1, Math.round(stage.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    if (state.sliderDragging) state._dprUsed = true;
    state.session.resize(w, h);
  }
}

// Mobile browsers can invalidate the WebGPU swapchain on blur/visibility
// changes and leave the canvas black with no error at all. Force a fresh
// surface when the page becomes visible/focused again, then re-render.
function reconfigureSurface() {
  if (!state.session) return;
  try {
    state.session.force_reconfigure();
  } catch {
    /* session not ready yet */
  }
  // Coming back to the tab while running on the CPU mirror: give the GPU
  // canvas one hidden shot (reconfigure may have revived the swapchain) —
  // renderNow probes it and only swaps the UI over if it composites again.
  // Worker mode has no visible GPU canvas to probe — never arm the retry.
  if (!state.workerMode && state.presentMode === "auto" && effectivePresentCpu()) {
    state._gpuRetry = true;
  }
  scheduleRender();
}
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") reconfigureSurface();
});
window.addEventListener("focus", reconfigureSurface);

// ---- Present mode: auto GPU ⇄ CPU mirror ----
function effectivePresentCpu() {
  // Worker mode: the engine renders to its private OffscreenCanvas — the
  // only way pixels reach the screen is the mirror path (putImageData).
  if (state.workerMode) return true;
  if (state.presentMode === "cpu") return true;
  if (state.presentMode === "gpu") return false;
  return state._gpuHealthy === false; // auto: follow the probe
}

function presentModeLabel() {
  if (state.workerMode) return "Worker thread (mirror present)";
  if (state.presentMode === "auto") {
    return `Auto (${effectivePresentCpu() ? "CPU mirror" : "GPU canvas"})`;
  }
  return state.presentMode === "gpu" ? "GPU canvas (forced)" : "CPU mirror (forced)";
}

function applyPresentModeUI() {
  const cpu = effectivePresentCpu();
  const gpuCanvas = $("ntscrt-canvas");
  const mirrorCanvas = $("mirror-canvas");
  if (gpuCanvas) gpuCanvas.hidden = cpu;
  if (mirrorCanvas) mirrorCanvas.hidden = !cpu;
}

// Sample the GPU canvas's top-left corner: the blit always paints the teal
// edge frame (#58b4b0 ≈ rgb(88,180,176)) there first, so a present that
// reaches the bitmap shows it — a black/letterbox corner means the swapchain
// never composited. Returns true/false, or null when unreadable (no data).
function probeGpuCanvas() {
  try {
    const src = $("ntscrt-canvas");
    if (!src || !src.width || !src.height) return null;
    if (!state._probeCtx) {
      const c = document.createElement("canvas");
      c.width = 1;
      c.height = 1;
      state._probeCtx = c.getContext("2d", { willReadFrequently: true });
      if (!state._probeCtx) return null;
    }
    state._probeCtx.clearRect(0, 0, 1, 1);
    state._probeCtx.drawImage(src, 0, 0, 1, 1, 0, 0, 1, 1);
    const d = state._probeCtx.getImageData(0, 0, 1, 1).data;
    if (d[3] === 0) return false; // transparent — nothing presented
    return d[1] > 120 && d[2] > 110 && d[0] > 40 && d[0] < 150;
  } catch {
    return null;
  }
}

// Called after every successful GPU-path render while policy is "auto".
// Three consecutive non-teal probes → the canvas isn't compositing → switch
// to the CPU mirror (hidden UI change + one notice).
function trackAutoGpuRender() {
  const ok = probeGpuCanvas();
  if (ok === null) return; // unreadable probe — don't count it
  if (ok) {
    state._gpuMisses = 0;
    return;
  }
  state._gpuMisses += 1;
  if (state._gpuMisses >= 3) {
    state._gpuMisses = 0;
    state._gpuHealthy = false;
    applyPresentModeUI();
    showNotice(
      "Preview: this browser's GPU canvas isn't compositing — switched to CPU mirror automatically (same pipeline, a bit slower).",
    );
    scheduleRender();
  }
}

// CPU-mirror present: identical pipeline + blit (fit, compare split, edge
// frame), pixels read back and painted into a 2D canvas — bypasses the
// WebGPU/WebGL swapchain entirely. Returns the stats JSON so the readout,
// pipeline strip, and counters behave exactly like the GPU path.
async function renderMirrorFrame(payload) {
  const arr = await state.session.render_mirror(payload);
  const statsJson = arr[0];
  const w = Math.max(1, Number(arr[1]) | 0);
  const h = Math.max(1, Number(arr[2]) | 0);
  const bytes = arr[3];
  const canvas = $("mirror-canvas");
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  // View the returned bytes directly — no full-frame copy (the old
  // clamped.set() copied every mirror frame a second time). putImageData
  // below is synchronous, so the wasm buffer can't be recycled mid-use.
  const clamped =
    bytes instanceof Uint8Array
      ? new Uint8ClampedArray(bytes.buffer, bytes.byteOffset, bytes.byteLength)
      : new Uint8ClampedArray(bytes);
  const ctx = state._mirrorCtx || (state._mirrorCtx = canvas.getContext("2d"));
  ctx.putImageData(new ImageData(clamped, w, h), 0, 0);
  return statsJson;
}

function scheduleRender() {
  updateTabDots();
  if (!state.session || state.renderQueued) return;
  // Slider drag: start the render NOW instead of waiting for the next
  // animation frame — every avoided hop (up to ~16 ms) shows up directly
  // as slider latency. renderNowBusy coalesces ticks; the finishing
  // render's pending branch comes straight back here for the next frame.
  if (state.sliderDragging) {
    renderNow();
    return;
  }
  state.renderQueued = true;
  requestAnimationFrame(() => {
    state.renderQueued = false;
    renderNow();
  });
}

// Backoff for render retries while another session call is in flight:
// 8,16,32…400 ms; after ~75 attempts (~30 s) stop scheduling and tell the
// user — a permanently wedged session (e.g. an orphaned export readback)
// must not burn CPU on a timer for the rest of the session's life. The
// gate's flush handler re-triggers a render if the hold ever releases.
function scheduleSessionRetry() {
  state._busyRetries = (state._busyRetries || 0) + 1;
  if (state._busyRetries > 75) {
    if (!state._busyGaveUp) {
      state._busyGaveUp = true;
      // In worker mode "busy forever" means the worker's RPC chain is
      // wedged (a call that never answers) — recover by dropping to the
      // main-thread session instead of pausing the preview for good.
      if (state.workerMode) {
        void fallbackToMainThreadSession("session wedged (~30 s busy)");
        return;
      }
      showNotice(
        "Preview paused — the render session has been busy for ~30 s. It resumes automatically if the session frees up; reload the page if this persists.",
        10000,
      );
    }
    return;
  }
  // Track the timer so the finishing render can cancel it and start a
  // pending request immediately instead of waiting out the backoff — the
  // backoff stays as the wedge safety net for holds that never release.
  if (state._retryTimer) clearTimeout(state._retryTimer);
  state._retryTimer = setTimeout(() => {
    state._retryTimer = null;
    scheduleRender();
  }, Math.min(8 << Math.min(state._busyRetries - 1, 6), 400));
}

// Live-source CPU-stage cap: a playing video or the webcam can't skip
// frames, and the Digital stage (camera + codec simulation) is by far the
// heaviest per-frame CPU work — at 960–1280px input it turns a 30 fps
// camera into a slideshow on older hardware. Cap Crop→Digital→NTSC at
// 640px for those frames (~4× cheaper, the same quality bar NTSC/Digital
// slider drags already use) while Digital is on. Exports are excluded
// (they always want full resolution); stills are excluded (one render,
// no framerate to protect).
function liveStageCapActive() {
  return Boolean(
    !state.exporting && (state.webcam || state.videoPlaying) && state.config?.digital?.enabled,
  );
}

function buildRenderPayload() {
  const cfg = {
    ...state.config,
    compare_split: state.compareEnabled ? state.compareSplit : -1,
    // Interactive CPU-stage cap: Crop→Digital→NTSC may run at 640/480/320px
    // during slider drags, live video, or when Auto detects slow renders.
    // Export rendering ignores this (engine-side want_cpu_out guard).
    stage_cap: (() => {
      const caps = [];
      if (state.stageDragging) caps.push(640);
      if (liveStageCapActive()) caps.push(480);
      if (state.previewQuality === "fast" || (state.previewQuality === "auto" && state._autoPreviewTier >= 2)) {
        caps.push(320);
      } else if (state.previewQuality === "auto" && state._autoPreviewTier === 1) {
        caps.push(480);
      }
      return caps.length ? Math.min(...caps) : 0;
    })(),
  };
  // A pack that hasn't landed yet (background load) renders this frame
  // WITHOUT CRT instead of blocking the preview — the engine skips the
  // CRT stage whenever enabled=false (engine.rs `want_shader` filter).
  // Exports never take this branch: renderNow blocks them until loaded.
  if (cfg.shader?.enabled && cfg.shader.preset && !state.exporting && state.loadedShaderId !== cfg.shader.preset) {
    cfg.shader = { ...cfg.shader, enabled: false };
  }
  if (state.stageDragging) state._stageCapUsed = true;
  // Timeline keyframes overlay the animated values at the playhead
  // (stills have no playhead — state.timelineT stays null there).
  const tl = state.config.timeline;
  if (tl?.enabled && tl.keys?.length && state.timelineT != null) {
    applyEval(cfg, evaluateTimeline(tl.keys, state.timelineT, state));
  }
  return cfg;
}

// --- Interactive CPU-stage cap (NTSC / Digital slider drags) ---------------
// Those two stages run at source resolution inside the render, so on weak
// devices every slider tick costs the full YIQ/codec pass and the preview
// lags behind the handle. While such a slider is held, the payload asks the
// engine for a 640px stage input (Fast mode keeps its stricter 320px cap); on
// pointer-up one render settles back to the selected preview quality. Sliders
// that only touch the prepared
// cache (Glitch/Shader) are deliberately not tagged — a cap there would
// just thrash their cache entry.
const CPU_STAGE_SLIDER = 'input[type="range"][data-stage="cpu"]';

function endStageDrag() {
  if (!state.sliderDragging && !state.stageDragging) return;
  // One settle render restores everything the drag reduced: full
  // device-pixel-ratio (always) and the 640px CPU stage (NTSC/Digital) —
  // and repaints the stats strip / chroma readouts the drag skipped.
  state.sliderDragging = false;
  state.stageDragging = false;
  state._stageCapUsed = false;
  state._dprUsed = false;
  state._stageDirty = true;
  scheduleRender();
}

document.addEventListener(
  "pointerdown",
  (e) => {
    const t = e.target;
    if (!t || !t.matches || !t.matches('input[type="range"]')) return;
    // Every slider drag drops the canvas DPR — CRT, blit, present, and
    // mirror readback all run at a quarter of the pixels until release.
    state.sliderDragging = true;
    state._stageDirty = true;
    // NTSC/Digital sliders additionally ask the engine for the 640px
    // CPU stage (their YIQ/codec pass runs at stage resolution).
    if (t.matches(CPU_STAGE_SLIDER)) state.stageDragging = true;
  },
  true,
);
document.addEventListener("pointerup", endStageDrag, true);
document.addEventListener("pointercancel", endStageDrag, true);
window.addEventListener("blur", endStageDrag);

// The pack for `preset` couldn't load: turn CRT off so neither the
// preview nor exports ever deadlock on it, and say why — the notice
// carries the root cause because a successful later render's
// clearError() would wipe a banner. Guarded so a later preset switch
// (or an already-disabled CRT) isn't clobbered.
function disableCrtAfterLoadFailure(preset) {
  const sh = state.config?.shader;
  if (!sh?.enabled || (preset && sh.preset !== preset)) return;
  sh.enabled = false;
  sh.preset = null;
  updateTabDots();
  const cause = state.lastShaderError ? ` (${String(state.lastShaderError).slice(0, 180)})` : "";
  showNotice(
    `CRT shader could not load${cause} — the preview continues without it (Crop / Digital / NTSC / Downscale / VCR / Glitch unaffected).`,
    12000,
  );
}

async function renderNow(opts = {}) {
  const allowDuringExport = Boolean(opts.allowDuringExport);
  if (!state.session || !state.config || state.sessionPoisoned || (state.exporting && !allowDuringExport)) return;
  // The Screen Loop step awaits WASM — never let two renders overlap.
  if (state.renderNowBusy || sessionBusy()) {
    // A render or a gated async wasm call (mirror readback / export /
    // Screen Loop) owns the session — retry with backoff instead of
    // tripping wasm-bindgen's re-entrancy guard ("recursive use of an
    // object..."), but give up with a notice if it never frees: an
    // orphaned hold must not spin an 8 ms timer forever.
    state._renderPending = true;
    scheduleSessionRetry();
    return;
  }
  state._busyRetries = 0;
  state._busyGaveUp = false;
  // This run serves the request that was pending from a busy window.
  state._renderPending = false;
  state.renderNowBusy = true;
  try {
  // The CRT pack must be loaded before a frame can include it — but the
  // interactive preview never waits: an unloaded pack renders this frame
  // WITHOUT CRT (buildRenderPayload override) while the load runs in the
  // background, so first paint and slider response never block on a
  // shader fetch + compile. Exports are the exception: their output must
  // never ship CRT-less, so they block until the pack lands.
  if (state.config.shader.enabled && state.config.shader.preset) {
    const wanted = state.config.shader.preset;
    if (state.loadedShaderId !== wanted) {
      if (state.loadingShader) {
        if (opts.allowDuringExport) return; // export waits for the in-flight load
      } else if (opts.allowDuringExport) {
        const ok = await ensureShaderLoaded(wanted, { allowCompatFallback: true });
        if (ok) return; // success schedules the next render
        disableCrtAfterLoadFailure(wanted);
        // fall through and render without CRT
      } else {
        // Interactive: start the load in the background, paint this frame now.
        void ensureShaderLoaded(wanted, { allowCompatFallback: true })
          .then((ok) => {
            if (!ok) disableCrtAfterLoadFailure(wanted);
          })
          .catch(() => {});
        // fall through — the payload renders without CRT until the pack lands
      }
    }
  }
  if (state._stageDirty) {
    state._stageDirty = false;
    syncCanvasSize();
  }
  // Screen Loop (stills only): film the scene first — this rebuilds the
  // tunnel when a knob, the look, the size, or the source changed, then
  // sets the camera's picture as the pipeline's source.
  if (state.config.howl?.enabled && !state.video && !state.webcam && state.session.howl_frame) {
    try {
      state.currentStep = "howl_frame";
      const seconds = Number(state.config.howl.seconds);
      const span = Number.isFinite(seconds) && seconds >= 0.5 ? seconds : 5;
      const t = (performance.now() / 1000) % span;
      const rep = JSON.parse(await state.session.howl_frame(JSON.stringify(buildRenderPayload()), t));
      if (rep.rebuilt && Number(rep.ms) >= 500) {
        showNotice(`Screen Loop: tunnel built in ${Math.round(rep.ms)} ms`, 3000);
      }
    } catch (err) {
      recordSessionFailure(state.currentStep, err);
      showError("Screen Loop Error", String(err));
      return;
    }
  }
  try {
    state.currentStep = `render(${state.config.shader.enabled ? state.config.shader.preset : "nocrt"})`;
    if (sessionBusy()) {
      // An export / Screen Loop call grabbed the borrow during our earlier
      // await — retry rather than re-enter the wasm object.
      setTimeout(scheduleRender, 8);
      return;
    }
    const payload = JSON.stringify(buildRenderPayload());
    let cpuEff = effectivePresentCpu();
    const hasMirror = typeof state.session.render_mirror === "function";
    if (cpuEff && !hasMirror) {
      // Stale wasm without the mirror method — fall back to the GPU canvas
      // so nothing is left hidden with nothing painted.
      state._gpuHealthy = true;
      cpuEff = false;
      applyPresentModeUI();
    }
    // One-shot hidden GPU attempt while auto-running on the mirror (armed on
    // focus — the surface reconfigure may have revived the swapchain). The
    // mirror stays visible; we only swap the UI over if the probe passes.
    // Worker mode has no visible GPU canvas — the attempt can never pass.
    const attemptGpu = !state.workerMode && state._gpuRetry && state.presentMode === "auto";
    const useMirror = cpuEff && !attemptGpu;
    state._gpuRetry = false;
    let json;
    try {
      const renderStartedAt = performance.now();
      const renderP = useMirror ? renderMirrorFrame(payload) : state.session.render(payload);
      // A worker render that never answers would wedge renderNowBusy and
      // freeze every later input — time out and recover (catch below). The
      // FIRST frame gets a short leash: a worker that won't answer quickly
      // should bounce to the main-thread renderer in ~12 s, not sit black
      // for 30 s; once a frame has succeeded the budget opens back up.
      const renderTimeoutMs = state._workerRenderOk ? 30000 : 12000;
      json = state.workerMode ? await withTimeout(renderP, renderTimeoutMs, "preview render") : await renderP;
      state._lastRenderWallMs = performance.now() - renderStartedAt;
    } catch (err) {
      if (attemptGpu) {
        // The GPU attempt failed outright (e.g. dead swapchain) — stay on
        // the mirror silently; the next focus re-arms a retry.
        scheduleRender();
        return;
      }
      throw err;
    }
    await updateChromaMeter();
    const stats = JSON.parse(json);
    observeAutoPreviewLatency(state._lastRenderWallMs);
    state.croppedSize = { width: stats.cropped_width, height: stats.cropped_height };
    if (state.workerMode) state._workerRenderOk = true; // worker proved itself
    clearError();
    state._gpuSessionRebuilt = false;
    // Skip the per-render DOM write while a slider drag owns the thread —
    // the settle render repaints the strip with final numbers anyway.
    if (!state.sliderDragging && !state.stageDragging) updatePipelineStrip(stats);
    // Present-health tracking for auto mode.
    if (attemptGpu) {
      requestAnimationFrame(() => {
        const ok = probeGpuCanvas();
        if (ok) {
          state._gpuHealthy = true;
          applyPresentModeUI();
          showNotice("GPU canvas recovered — direct presentation resumed.");
        } else {
          // Still not compositing: refresh the mirror with the latest state.
          scheduleRender();
        }
      });
    } else if (!useMirror && state.presentMode === "auto") {
      trackAutoGpuRender();
    }
    // Keep the loop's camera running: its move plays over `seconds`.
    if (state.config.howl?.enabled && !state.video && !state.webcam && !state.exporting) {
      scheduleRender();
    }
  } catch (err) {
    // The worker's FIRST frame failed, the worker died before it, or a
    // render timed out (a wedged RPC chain) — fall back to the proven
    // main-thread session instead of leaving an error over a dead preview.
    // Other failures keep the normal recovery paths.
    if (state.workerMode && (!state._workerRenderOk || String(err).includes("timed out"))) {
      try {
        if (await fallbackToMainThreadSession(String(err).slice(0, 160))) return;
      } catch {
        /* fall through to the normal error handling */
      }
    }
    recordSessionFailure(state.currentStep, err);
    if (state.sessionPoisoned) {
      showError("Render Panic (WASM Reset Needed)", formatPoisonBanner(String(err)));
    } else if (!state._gpuSessionRebuilt && isSessionFatalGpuError(err)) {
      // Device lost / invalidated GPU objects — a fresh session on the same
      // canvas is the only recovery. One attempt per failure streak; a
      // successful render rearms it.
      state._gpuSessionRebuilt = true;
      try {
        await rebuildSessionAfterGpuFailure();
        clearError();
        scheduleRender();
        return;
      } catch (rebuildErr) {
        recordSessionFailure("rebuildSession", rebuildErr);
      }
      showError("Render Error", String(err));
    } else {
      showError("Render Error", String(err));
    }
  }
  } finally {
    state.renderNowBusy = false;
    // The slider kept moving while we rendered: cancel the pending backoff
    // timer and start the freshest request NOW — otherwise the next update
    // waits out up to ~400 ms of backoff even though the session is free
    // again (the classic "slider feels delayed" gap).
    if (state._retryTimer) {
      clearTimeout(state._retryTimer);
      state._retryTimer = null;
      state._busyRetries = 0;
    }
    if (state._renderPending) {
      state._renderPending = false;
      scheduleRender();
    }
  }
}

// GPU session death that only a rebuild can fix: the device was lost or its
// objects were invalidated (GPU-process OOM happens on low-RAM phones, and
// exports now run their own worker-pool devices alongside the preview).
function isSessionFatalGpuError(err) {
  const m = String(err || "");
  if (/device (has been )?lost|DeviceLost|out of memory|memory allocation failed/i.test(m)) return true;
  if (/invalid due to a previous error/i.test(m)) return true;
  if (/^(WebGPU|WebGL2) error:/i.test(m) && /invalid|lost|out of memory/i.test(m)) return true;
  if (/^GPU error during (mirror|export):/i.test(m) && /invalid|lost|out of memory/i.test(m)) return true;
  return false;
}

// ---- Preview session in a worker (ntsc-rs-web architecture) ---------------
// The engine, CRT compiles, and every render live in preview-worker.js; the
// main thread stays free for input, and frames return through the existing
// CPU-mirror present path (renderMirrorFrame → putImageData). All calls are
// async promises — `await` on a fallback (gate-wrapped) session still
// resolves to the same sync values, so both paths share every call site.

function createPreviewSessionProxy(worker) {
  let nextId = 1;
  const pending = new Map();
  worker.addEventListener("message", (ev) => {
    const { id, ok, value, error } = ev.data || {};
    const slot = pending.get(id);
    if (!slot) return;
    pending.delete(id);
    if (ok) slot.resolve(value);
    else slot.reject(new Error(error || "preview worker call failed"));
  });
  worker.addEventListener("error", (ev) => {
    const err = new Error(ev.message || "preview worker crashed");
    for (const slot of pending.values()) slot.reject(err);
    pending.clear();
  });
  return new Proxy(
    {},
    {
      get(_target, prop) {
        if (
          typeof prop !== "string" ||
          prop === "then" ||
          prop === "catch" ||
          prop === "toJSON"
        ) {
          return undefined;
        }
        return (...args) => {
          const promise = new Promise((resolve, reject) => {
            const id = nextId++;
            pending.set(id, { resolve, reject });
            try {
              // postMessage runs synchronously, so call order IS worker
              // order: set_source_rgba always lands before the render that
              // consumes it (the worker's strict chain does the rest).
              worker.postMessage({ id, method: prop, args });
            } catch (err) {
              pending.delete(id);
              reject(err);
            }
          });
          // Silence unhandled rejections from fire-and-forget calls
          // (resize, set_source_rgba, …); awaiters still receive errors.
          promise.catch(() => {});
          return promise;
        };
      },
    },
  );
}

// Reject if `p` hasn't settled within `ms` — a hung worker RPC must never
// wedge boot, a render, or a rebuild (the callers fall back to the
// main-thread session instead).
function withTimeout(p, ms, label) {
  // Sync session calls on the main-thread session (loaded_shader_id,
  // load_shader_pack, adapter_info_json return raw values, not promises) —
  // resolve them as-is instead of crashing on `p.then`. Thenables keep the
  // full timeout behavior (worker RPCs, init, renders).
  if (p == null || typeof p.then !== "function") return Promise.resolve(p);
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`${label} timed out after ${ms} ms`)), ms);
    p.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (e) => {
        clearTimeout(timer);
        reject(e);
      },
    );
  });
}

async function createWorkerSession() {
  const worker = new Worker(new URL("./preview-worker.js", import.meta.url), {
    type: "module",
  });
  try {
    // The wasm was compiled exactly once at boot (state.wasmModule) —
    // handing that module to the worker is a cheap structured-clone handle
    // copy, so boot pays for a single compilation, like before the worker
    // move. (This function used to fetch + compileStreaming the wasm a
    // SECOND time, serially after the main compile — the "loading is so
    // slow now" regression.)
    const module = state.wasmModule;
    if (!module) throw new Error("wasm module not compiled yet");
    const canvas = $("ntscrt-canvas");
    const width = Math.max(1, canvas?.width || 960);
    const height = Math.max(1, canvas?.height || 720);
    const proxy = createPreviewSessionProxy(worker);
    // A worker that never answers (script load stall, wedged init) must not
    // hang boot forever — time out and let the main-thread path take over.
    await withTimeout(proxy.__init(module, width, height), 20000, "preview worker init");
    state.workerMode = true;
    state._previewWorker = worker;
    worker.addEventListener("error", (ev) => {
      void fallbackToMainThreadSession(
        `worker crashed: ${ev.message || "script error"}`,
      );
    });
    return proxy;
  } catch (err) {
    try {
      worker.terminate();
    } catch {
      /* already gone */
    }
    throw err;
  }
}

// One-shot recovery: the preview worker misbehaved (init/render/crash/
// wedge) — tear it down and rebuild the proven main-thread session so the
// preview always comes back instead of leaving an error over a dead
// canvas. Runs at most once per page load.
async function fallbackToMainThreadSession(reason) {
  if (!state.workerMode || state._workerFallbackTried) return false;
  state._workerFallbackTried = true;
  console.warn("preview worker → main-thread fallback:", reason);
  try {
    state._previewWorker?.terminate();
  } catch {
    /* already gone */
  }
  state._previewWorker = null;
  state.workerMode = false;
  const wasmMod = state.wasm;
  if (!wasmMod?.NtScrtSession) return false;
  try {
    // Build first, swap second (same discipline as the GPU rebuild).
    const fresh = gateSession(await wasmMod.NtScrtSession.create("ntscrt-canvas"));
    state.session = fresh;
  } catch (err) {
    state._workerFallbackTried = false; // allow a later retry (e.g. rebuild path)
    showError("Preview Recovery Failed", String(err));
    return false;
  }
  applyPresentModeUI();
  try {
    await finishSessionRebuild();
  } catch (err) {
    // The session swap already succeeded — a failed adapter-info read or
    // pack reload here must not abort the fallback (the boot IIFE retries
    // the pack against the fresh session itself).
    console.warn("post-fallback rebuild step failed:", err);
  }
  // The main-thread session gets a clean wedge budget — without this the
  // old worker-side backoff counters would block every future retry.
  state._busyRetries = 0;
  state._busyGaveUp = false;
  state._renderPending = false;
  showNotice(
    `Preview worker problem (${String(reason).slice(0, 140)}) — switched to the built-in main-thread renderer.`,
    9000,
  );
  scheduleRender();
  return true;
}

// Shared tail of both rebuild paths: re-read adapter info, clear the poison
// bookkeeping, and reload the active CRT pack against the fresh session.
async function finishSessionRebuild() {
  // The old session object is gone: holds and deferred calls recorded
  // against it point at a borrow that will never release. Reset the gate
  // so a stuck hold can't brick the fresh session (stale releases from the
  // dead object are ignored via the generation counter).
  resetSessionGate();
  state.adapterInfo = JSON.parse(await state.session.adapter_info_json());
  // Fresh session object: whatever pack the OLD session held is gone —
  // drop the cache so renders re-verify (and the load below repopulates).
  state.loadedShaderId = null;
  // The old session's in-flight source RPC (if any) is dead with it —
  // a stuck flag would otherwise block every future coalesced push.
  state._srcPushInFlight = false;
  state.sessionPoisoned = false;
  state.poisonStep = null;
  state.poisonCause = null;
  // A swapped-in session has NO source image at all — Rust answers every
  // render with "no source image loaded" until one lands. Re-seed whatever
  // the preview was showing: video re-grabs straight from the <video>
  // element (the grabber buffer isn't safe to cache), stills replay the
  // bytes cached at their set_source_rgba sites. Same gap existed on the
  // old GPU-rebuild path — this fixes both at once.
  try {
    let seeded = false;
    if (state.video) seeded = pushCurrentVideoFrame(false);
    if (!seeded && state.webcam) seeded = pushWebcamFrame(false);
    if (!seeded && state._lastSource) {
      state.session.set_source_rgba(state._lastSource.width, state._lastSource.height, state._lastSource.rgba);
      state.session.reset_digital_state?.();
      seeded = true;
    }
  } catch (err) {
    console.warn("source re-seed after session swap failed:", err);
  }
  const preset = state.config?.shader?.preset;
  if (state.config?.shader?.enabled && preset) {
    await ensureShaderLoaded(preset, { allowCompatFallback: true });
  }
  return true;
}

// The old session's device is gone — drop it and build a fresh NtScrtSession
// on the same canvas (init swaps the canvas node when a prior GPU probe
// poisoned its context), then reload the active CRT pack.
async function rebuildSessionAfterGpuFailure() {
  if (state.workerMode) {
    // Build first, swap second — the worker only replaces its session
    // after create_offscreen succeeds (see preview-worker.js __rebuild).
    // A wedged worker chain (RPC that never answers) must not wedge the
    // rebuild: time out, then drop to the main-thread session.
    try {
      const canvas = $("ntscrt-canvas");
      await withTimeout(
        state.session.__rebuild(
          Math.max(1, canvas?.width || 960),
          Math.max(1, canvas?.height || 720),
        ),
        15000,
        "preview worker rebuild",
      );
      return await finishSessionRebuild();
    } catch (err) {
      try {
        if (await fallbackToMainThreadSession(`rebuild failed: ${String(err).slice(0, 120)}`)) {
          return true;
        }
      } catch {
        /* fall through */
      }
      return false;
    }
  }
  const wasmMod = state.wasm;
  if (!wasmMod?.NtScrtSession) return false;
  // Build first, swap second: if create() throws we keep the old session so
  // the app keeps erroring visibly instead of going silently dead on null.
  const fresh = gateSession(await wasmMod.NtScrtSession.create("ntscrt-canvas"));
  state.session = fresh;
  return await finishSessionRebuild();
}

function availableShaderIds() {
  if (!state.shaderManifest?.shaders) return [];
  return state.shaderManifest.shaders.filter((s) => s.status === "ok").map((s) => s.id);
}

function pickInitialShader() {
  const ok = availableShaderIds();
  const qp = new URLSearchParams(location.search);
  const forced = qp.get("shader");
  if (forced && ok.includes(forced)) return forced;
  // On WebGL2 compat mode, start with single-pass shaders (no feedback/LUT/sRGB).
  // `sim` currently hits librashader-v0.12.1's `PassFeedback0_` WGSL reflect bug.
  if (state.adapterInfo?.mode === "webgl2-compat") {
    for (const id of ["easymode", "aperture", "hyllian", "glow_gauss", "glow_lanczos", "royale"]) {
      if (ok.includes(id)) return id;
    }
  }
  if (ok.includes("royale")) return "royale";
  if (ok.includes("easymode")) return "easymode";
  return ok.find((id) => id !== "sim") || ok[0] || null;
}

function pickShaderFallbackOrder(excludeId) {
  const ok = availableShaderIds();
  const preferred = ["easymode", "aperture", "hyllian", "glow_gauss", "glow_lanczos", "royale"];
  const ordered = [
    ...preferred.filter((id) => ok.includes(id)),
    ...ok.filter((id) => id !== "sim" && !preferred.includes(id)),
  ];
  return ordered.filter((id) => id !== excludeId);
}

// Wait until no async wasm call holds the session borrow, then run `fn`
// synchronously inside that idle window. A sync wasm call must never start
// mid-hold — wasm-bindgen throws "recursive use of an object" and the
// caller's frame dies. The loop only ever falls through while the session
// IS idle (an expiring bounded wait used to fall through mid-hold), and
// because `fn` runs in the same synchronous stretch as the final idle
// check, no timer/rAF can slip a new hold in between.
// Returns:
//   { ok:false }                     — session gone / poisoned / exporting
//   { ok:true, recovered:true, value } — hold never freed: session rebuilt;
//                                      value = whether pack `id` is loaded
//   { ok:true, value }               — fn ran; value = fn's return (sync
//                                      value or promise — await it outside)
async function waitForIdleThenRun(id, fn, opts = {}) {
  const { recover = true } = opts;
  let busyMs = 0;
  while (sessionBusy()) {
    if (!state.session || state.sessionPoisoned || state.exporting) {
      if (state.loadingShader === id) state.loadingShader = null;
      return { ok: false };
    }
    if (busyMs >= 20000) {
      if (state.loadingShader === id) state.loadingShader = null;
      if (!recover) return { ok: false };
      // A hold that outlives 20 s is wedged (a live session shows idle
      // gaps between frames within milliseconds) — rebuild instead of
      // re-entering the borrowed object.
      recordSessionFailure("session idle wait", new Error("async wasm hold stuck >20 s"));
      showNotice("Preview renderer unresponsive — rebuilding the session…", 9000);
      try {
        await rebuildSessionAfterGpuFailure();
      } catch (err) {
        console.warn("session recovery rebuild failed:", err);
      }
      return { ok: true, recovered: true, value: state.loadedShaderId === id };
    }
    busyMs += 8;
    await new Promise((r) => setTimeout(r, 8));
  }
  if (!state.session || state.sessionPoisoned || state.exporting) {
    if (state.loadingShader === id) state.loadingShader = null;
    return { ok: false };
  }
  return { ok: true, value: fn() };
}

async function ensureShaderLoaded(id, opts = {}) {
  const { allowCompatFallback = false, silentError = false } = opts;
  if (!id || !state.session || state.sessionPoisoned || state.exporting) return false;
  // Same pack already loading elsewhere (boot's background kick vs an
  // export start): wait for that attempt instead of double-compiling.
  while (state.loadingShader === id && !state.sessionPoisoned && !state.exporting) {
    await new Promise((r) => setTimeout(r, 50));
  }
  // Register the load SYNCHRONOUSLY, before the first session await —
  // renderNow's background kick and boot's kick must never double-load
  // the same pack. Every clear below is ownership-checked (=== id) so a
  // newer registration for a different preset isn't wiped by this one.
  state.loadingShader = id;
  // The wasm session borrow may be held by a mirror readback / export /
  // Screen Loop frame — wait it out rather than tripping wasm-bindgen's
  // re-entrancy guard on loaded_shader_id (see waitForIdleThenRun).
  const pre = await waitForIdleThenRun(id, () => state.session.loaded_shader_id());
  if (!pre.ok) return false;
  if (pre.recovered) return pre.value;
  // A wedged worker chain gets a short leash (it's about to bounce to the
  // main thread anyway); the main-thread session keeps the generous budget.
  const loadTimeoutMs = state.workerMode ? 20000 : 45000;
  try {
    // Sync on the main-thread session (undefined = pack not loaded yet), a
    // worker RPC promise in worker mode — withTimeout resolves both.
    const curId = await withTimeout(pre.value, 15000, "loaded_shader_id");
    if (curId === id) {
      state.loadedShaderId = id;
      if (state.loadingShader === id) state.loadingShader = null;
      return true;
    }
  } catch (err) {
    if (state.loadingShader === id) state.loadingShader = null;
    state.lastShaderError = String(err);
    recordSessionFailure("loaded_shader_id", err);
    // Only a real wasm trap poisons the runtime; a re-entrancy throw is a
    // recoverable JS-side guard (see isWasmPoisonError) — don't tell the
    // user to refresh a session that still works.
    if (state.sessionPoisoned) {
      showError("Runtime Poisoned", formatPoisonBanner(String(err)));
    } else {
      console.warn("loaded_shader_id pre-check failed:", err);
    }
    return false;
  }
  const entry = state.shaderManifest?.shaders?.find((s) => s.id === id);
  if (!entry || entry.status !== "ok" || !entry.file) {
    if (state.loadingShader === id) state.loadingShader = null;
    state.lastShaderError = `missing from manifest (${entry?.error || "unavailable"})`;
    if (!silentError) {
      showError(
        "CRT Shader Unavailable",
        `Shader '${id}' was not packed cleanly in CI (${entry?.error || "missing from manifest"}). Disable CRT or pick another shader.`,
      );
    }
    return false;
  }
  try {
    let bytes = state.shaderPacksCache[id];
    if (!bytes) {
      const resp = await fetch(entry.file);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${entry.file}`);
      bytes = new Uint8Array(await resp.arrayBuffer());
      state.shaderPacksCache[id] = bytes;
    }
    const run = await waitForIdleThenRun(id, () => {
      // Rapid preset switching: a newer ensure owns the registration now —
      // don't compile a pack the user already switched away from (every
      // compile blocks the worker's render loop for seconds).
      if (state.loadingShader !== id) return null;
      state.currentStep = `load_shader_pack(${id})`;
      state.lastConsolePanic = null;
      return state.session.load_shader_pack(id, bytes);
    });
    if (!run.ok) return false;
    if (run.recovered) return run.value;
    if (run.value == null) return false; // superseded by a newer preset click
    const metaJson = await withTimeout(run.value, loadTimeoutMs, "load_shader_pack");
    state.shaderParamsMeta[id] = JSON.parse(metaJson);
    state.loadedShaderId = id;
    state.lastShaderError = null;
    if (state.loadingShader === id) state.loadingShader = null;
    clearError();
    if (state.activeTab === "shader") renderInspector();
    scheduleRender();
    return true;
  } catch (err) {
    if (state.loadingShader === id) state.loadingShader = null;
    state.lastShaderError = String(err);
    recordSessionFailure(`load_shader_pack(${id})`, err);
    // Never retry additional shader loads against a poisoned WASM RefCell.
    if (state.sessionPoisoned) {
      showError("CRT Shader Panic (WASM Reset Needed)", formatPoisonBanner(String(err)));
      return false;
    }
    // A timeout means the session/chain is wedged, not that this pack is
    // incompatible — retrying more packs against it would just burn the
    // same timeout per fallback (minutes of black screen). Fail fast with
    // the cause; the boot-time worker bounce / renderNow breaker recover.
    const wedged = String(err).includes("timed out");
    if (allowCompatFallback && !wedged && state.adapterInfo?.mode === "webgl2-compat") {
      const failures = [`${id}: ${String(err).slice(0, 260)}`];
      for (const alt of pickShaderFallbackOrder(id)) {
        const ok = await ensureShaderLoaded(alt, { allowCompatFallback: false, silentError: true });
        if (ok) {
          state.config.shader.preset = alt;
          if (state.activeTab === "shader") renderInspector();
          showNotice(
            `WebGL2 + CPU compatibility mode active (no Chrome flags needed). Shader '${id}' failed on WebGL2, switched to '${alt}'.`,
          );
          return true;
        }
        if (state.sessionPoisoned) return false;
        if (state.lastShaderError) failures.push(`${alt}: ${state.lastShaderError.slice(0, 220)}`);
      }
      state.config.shader.enabled = false;
      if (state.activeTab === "shader") renderInspector();
      showError(
        "CRT Shaders Unavailable on WebGL2",
        `Crop, Digital, NTSC, Downscale, VCR, and Glitch work 100% natively (CRT turned off). Root cause: ${failures[0]}`,
      );
      scheduleRender();
      return false;
    }
    if (!silentError) {
      showError("CRT Shader Load Failed", String(err));
    }
    return false;
  }
}

async function applyPreset(entry) {
  try {
    const resp = await fetch(entry.path);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const preset = await resp.json();

    if (entry.uses_howl || preset.kind === "ntscrt-video-feedback") {
      // Screen Loop preset: camera settings only — the look stays what you
      // have (upstream's Screen Loop renders with the Export settings).
      const values = { ...(state.meta.howl_defaults || {}), ...(preset.values || {}) };
      const seconds = Number.isFinite(preset.seconds)
        ? Math.min(60, Math.max(0.5, preset.seconds))
        : 5;
      state.config = { ...state.config, howl: { enabled: true, values, seconds } };
      state.activePresetId = entry.id;
      state.activePresetMeta = entry;
      state.activeTab = "howl";
      showNotice(
        `Screen Loop applied — “${entry.name}” (${Object.keys(preset.values || {}).length} camera settings); the feedback pass runs on every render.`,
      );
      renderPresetList();
      renderInspector();
      scheduleRender();
      return;
    }

    const base = makeDefaultConfig(state.meta);
    base.version = typeof preset.version === "number" ? preset.version : 4;
    base.frame = state.config.frame;

    if (preset.crop) {
      base.crop = {
        enabled: Boolean(preset.crop.enabled),
        ratio: preset.crop.ratio || "4:3",
        x: preset.crop.x ?? 0.5,
        y: preset.crop.y ?? 0.5,
        scale: preset.crop.scale ?? 1.0,
      };
    }
    if (preset.digital) {
      base.digital = {
        enabled: Boolean(preset.digital.enabled),
        values: { ...state.meta.digital_defaults, ...(preset.digital.values || {}) },
      };
      // A frame index left over from a clip/export makes the first
      // Digital render re-code up to 6 captures (the engine's named
      // "changing a preset then freezes the tab" burst) — restart digital
      // looks at 0. Live pushes overwrite this within a frame anyway.
      base.frame = 0;
    }
    if (preset.ntsc) {
      base.ntsc = {
        enabled: preset.ntsc.enabled !== false,
        settings: { ...structuredClone(state.meta.ntsc_defaults), ...(preset.ntsc.settings || {}) },
      };
    } else {
      base.ntsc.enabled = false;
    }
    if (preset.downscale) {
      base.downscale = {
        enabled: Boolean(preset.downscale.enabled),
        width: Number(preset.downscale.width || 320),
        method: preset.downscale.method || "area",
      };
    } else {
      base.downscale.enabled = false;
    }
    if (preset.glitch) {
      base.glitch = {
        enabled: Boolean(preset.glitch.enabled),
        values: { ...state.meta.glitch_defaults, ...(preset.glitch.values || {}) },
        time: 0.0,
      };
    } else {
      base.glitch.enabled = false;
    }

    const reqShader = preset.shader?.preset || pickInitialShader();
    const okSet = new Set(availableShaderIds());
    base.shader = {
      enabled: Boolean(preset.shader?.enabled),
      preset: okSet.has(reqShader) ? reqShader : pickInitialShader(),
      params: { ...(preset.shader?.params || {}) },
    };

    state.config = base;
    state.activePresetId = entry.id;
    state.activePresetMeta = entry;

    if (base.shader.enabled && reqShader && !okSet.has(reqShader)) {
      showNotice(
        `"${entry.name}" requested CRT shader '${reqShader}', which is unavailable in this build. Switched to '${base.shader.preset}'.`,
      );
    } else {
      hideNotice();
    }

    renderPresetList();
    renderInspector();
    // Repaint with the new look NOW: if the CRT pack differs it loads in
    // the background and frames render without CRT until it lands (same
    // contract as boot), so switching effects never waits out a compile.
    scheduleRender();
    if (base.shader.enabled && base.shader.preset) {
      await ensureShaderLoaded(base.shader.preset, { allowCompatFallback: true });
    }
  } catch (err) {
    showError("Preset Load Failed", `${entry.name}: ${err}`);
  }
}

function renderPresetList() {
  const listEl = $("preset-list");
  const query = $("preset-search").value.trim().toLowerCase();
  const cat = $("preset-category").value;
  listEl.replaceChildren();

  const filtered = state.presetIndex.filter((p) => {
    if (cat !== "all" && p.category !== cat) return false;
    if (query && !p.name.toLowerCase().includes(query) && !p.description.toLowerCase().includes(query)) return false;
    return true;
  });

  if (filtered.length === 0) {
    listEl.appendChild(el("div", { class: "panel-placeholder", text: "No matching presets" }));
    return;
  }

  for (const p of filtered) {
    const tags = [];
    if (p.digital_enabled) tags.push(el("span", { class: "tag", text: "D" }));
    if (p.ntsc_enabled) tags.push(el("span", { class: "tag", text: "N" }));
    if (p.vcr_enabled) tags.push(el("span", { class: "tag", text: "V" }));
    if (p.glitch_enabled) tags.push(el("span", { class: "tag", text: "G" }));
    if (p.shader_enabled) tags.push(el("span", { class: "tag", text: "CRT" }));
    if (p.uses_howl) tags.push(el("span", { class: "tag tag-warn", text: "Loop" }));

    listEl.appendChild(
      el(
        "button",
        {
          type: "button",
          class: p.id === state.activePresetId ? "preset-item active" : "preset-item",
          title: p.description || p.name,
          onclick: () => applyPreset(p),
        },
        [el("span", { class: "preset-name", text: p.name }), el("span", { class: "preset-tags" }, tags)],
      ),
    );
  }

  const metaEl = $("active-preset-meta");
  if (state.activePresetMeta?.description) {
    metaEl.hidden = false;
    metaEl.textContent = state.activePresetMeta.description;
  } else {
    metaEl.hidden = true;
  }
}

function makeStageHeader(title, enabled, onToggle, extra = []) {
  const input = el("input", { type: "checkbox" });
  input.checked = Boolean(enabled);
  input.addEventListener("change", () => onToggle(input.checked));
  return el("div", { class: "stage-header" }, [
    el("h2", { text: title }),
    el("div", { class: "stage-header-actions" }, [
      ...extra,
      el("label", { class: "switch" }, [input, el("span", { text: enabled ? "ON" : "OFF" })]),
    ]),
  ]);
}

function renderCropTab(root) {
  const c = state.config.crop;
  root.appendChild(
    makeStageHeader("Crop (Pre-Pipeline)", c.enabled, (on) => {
      c.enabled = on;
      renderInspector();
      scheduleRender();
    }),
  );
  root.appendChild(
    el("div", { class: "chip-grid" }, state.meta.crop_ratios.map((r) =>
      el("button", {
        type: "button",
        class: c.ratio === r.label ? "chip active" : "chip",
        text: r.label,
        onclick: () => {
          c.ratio = r.label;
          c.enabled = true;
          renderInspector();
          scheduleRender();
        },
      }),
    )),
  );
  root.appendChild(
    makeSliderControl({
      label: "Zoom scale",
      value: c.scale,
      min: 1,
      max: 4,
      step: 0.01,
      defaultValue: 1,
      unit: "×",
      onChange: (v) => { c.scale = v; scheduleRender(); },
    }),
  );
  root.appendChild(
    makeSliderControl({
      label: "Horizontal position",
      value: c.x,
      min: 0,
      max: 1,
      step: 0.01,
      defaultValue: 0.5,
      percent: true,
      onChange: (v) => { c.x = v; scheduleRender(); },
    }),
  );
  root.appendChild(
    makeSliderControl({
      label: "Vertical position",
      value: c.y,
      min: 0,
      max: 1,
      step: 0.01,
      defaultValue: 0.5,
      percent: true,
      onChange: (v) => { c.y = v; scheduleRender(); },
    }),
  );
}

function renderDownscaleTab(root) {
  const d = state.config.downscale;
  root.appendChild(
    makeStageHeader("Downscale (downscale.wgsl)", d.enabled, (on) => {
      d.enabled = on;
      renderInspector();
      scheduleRender();
    }),
  );
  root.appendChild(
    el("p", {
      class: "stage-note",
      text: "Lower widths create authentic 240p/VHS scanline thickness and bolder RF/chroma artifacts while keeping VCR GPU memory low.",
    }),
  );
  root.appendChild(
    el("div", { class: "chip-grid" }, state.meta.downscale_presets.map((p) =>
      el("button", {
        type: "button",
        class: d.width === p.width ? "chip active" : "chip",
        text: p.name,
        onclick: () => {
          d.width = p.width;
          d.enabled = true;
          renderInspector();
          scheduleRender();
        },
      }),
    )),
  );
  root.appendChild(
    makeSliderControl({
      label: "Target width",
      value: d.width,
      min: 64,
      max: 1920,
      step: 2,
      defaultValue: 320,
      unit: "px",
      onChange: (v) => { d.width = Math.round(v); scheduleRender(); },
    }),
  );
  root.appendChild(
    makeSelectControl({
      label: "Filter kernel",
      value: d.method,
      options: state.meta.downscale_methods.map((m) => ({ value: m.id, label: m.label })),
      onChange: (v) => { d.method = String(v); scheduleRender(); },
    }),
  );
}

function renderDigitalTab(root) {
  const d = state.config.digital;
  root.appendChild(
    makeStageHeader("Digital Video (Real DCT / Video 1)", d.enabled, (on) => {
      d.enabled = on;
      renderInspector();
      scheduleRender();
    }),
  );
  root.appendChild(el("div", { class: "section-title", text: "Camera Format Presets" }));
  root.appendChild(
    el("div", { class: "chip-grid" }, state.meta.digital_formats.map((fmt) =>
      el("button", {
        type: "button",
        class: "chip",
        title: fmt.blurb,
        text: fmt.name,
        onclick: () => {
          d.values = { ...state.meta.digital_defaults, ...fmt.values };
          d.enabled = true;
          state.config.downscale.enabled = true;
          state.config.downscale.width = fmt.width;
          renderInspector();
          scheduleRender();
        },
      }),
    )),
  );

  for (const grp of state.meta.digital_groups) {
    const params = state.meta.digital_params.filter((p) => p.group === grp.id);
    if (!params.length) continue;
    const fields = el("div", { class: "section-fields" });
    for (const p of params) {
      const val = d.values[p.id] ?? p.default_value;
      if (p.kind.type === "choice") {
        fields.appendChild(
          makeSelectControl({
            label: p.label,
            value: Math.round(val),
            options: p.kind.options.map((label, idx) => ({ value: idx, label })),
            help: p.help,
            onChange: (v) => { d.values[p.id] = Number(v); scheduleRender(); },
          }),
        );
      } else if (p.kind.type === "slider") {
        fields.appendChild(
          makeSliderControl({
            label: p.label,
            value: val,
            min: p.kind.min,
            max: p.kind.max,
            step: p.step || (p.kind.max - p.kind.min) / 200,
            defaultValue: p.default_value,
            percent: p.kind.percent,
            unit: p.kind.unit,
            cpuStage: true,
            help: p.help,
            onChange: (v) => { d.values[p.id] = v; scheduleRender(); },
          }),
        );
      }
    }
    const details = el("details", { class: "section-card", open: grp.id === "compression" || grp.id === "capture" }, [
      el("summary", { text: grp.label }),
      fields,
    ]);
    root.appendChild(details);
  }
}

function renderNtscNode(node, settings, hiddenSet) {
  if (hiddenSet.has(node.name)) return null;
  const k = node.kind;
  const val = settings[node.name];

  if (k.type === "section") {
    const body = el("div", { class: "section-fields" });
    for (const child of k.children) {
      const c = renderNtscNode(child, settings, hiddenSet);
      if (c) body.appendChild(c);
    }
    return el("details", { class: "section-card", open: true }, [
      el("summary", { text: node.label }),
      body,
    ]);
  }
  if (k.type === "group") {
    const body = el("div", { class: val ? "ntsc-group-body" : "ntsc-group-body disabled" });
    for (const child of k.children) {
      const c = renderNtscNode(child, settings, hiddenSet);
      if (c) body.appendChild(c);
    }
    const toggle = makeToggleControl({
      label: node.label,
      checked: Boolean(val),
      help: node.description,
      onChange: (on) => {
        settings[node.name] = on;
        body.classList.toggle("disabled", !on);
        scheduleRender();
      },
    });
    return el("div", { class: "ntsc-group" }, [toggle, body]);
  }
  if (k.type === "boolean") {
    return makeToggleControl({
      label: node.label,
      checked: Boolean(val),
      help: node.description,
      onChange: (on) => { settings[node.name] = on; scheduleRender(); },
    });
  }
  if (k.type === "percentage") {
    return makeSliderControl({
      label: node.label,
      value: Number(val ?? 0),
      min: 0,
      max: 1,
      step: 0.005,
      defaultValue: Number(state.meta.ntsc_defaults[node.name] ?? 0),
      percent: true,
      logarithmic: k.logarithmic,
      cpuStage: true,
      help: node.description,
      onChange: (v) => { settings[node.name] = v; scheduleRender(); },
    });
  }
  if (k.type === "int") {
    return makeSliderControl({
      label: node.label,
      value: Number(val ?? k.min),
      min: k.min,
      max: k.max,
      step: 1,
      defaultValue: Number(state.meta.ntsc_defaults[node.name] ?? k.min),
      cpuStage: true,
      help: node.description,
      onChange: (v) => { settings[node.name] = Math.round(v); scheduleRender(); },
    });
  }
  if (k.type === "float") {
    return makeSliderControl({
      label: node.label,
      value: Number(val ?? k.min),
      min: k.min,
      max: k.max,
      step: (k.max - k.min) / 200,
      defaultValue: Number(state.meta.ntsc_defaults[node.name] ?? k.min),
      logarithmic: k.logarithmic,
      cpuStage: true,
      help: node.description,
      onChange: (v) => { settings[node.name] = v; scheduleRender(); },
    });
  }
  if (k.type === "enumeration") {
    return makeSelectControl({
      label: node.label,
      value: Number(val ?? k.options[0]?.index ?? 0),
      options: k.options.map((o) => ({ value: o.index, label: o.label })),
      help: node.description,
      onChange: (v) => { settings[node.name] = Number(v); scheduleRender(); },
    });
  }
  return null;
}

function renderNtscTab(root) {
  const n = state.config.ntsc;
  const resetBtn = el("button", {
    type: "button",
    class: "btn-tiny",
    text: "House Defaults",
    onclick: () => {
      n.settings = structuredClone(state.meta.ntsc_defaults);
      renderInspector();
      scheduleRender();
    },
  });
  root.appendChild(
    makeStageHeader("NTSC Signal (ntsc-rs)", n.enabled, (on) => {
      n.enabled = on;
      renderInspector();
      scheduleRender();
    }, [resetBtn]),
  );

  // ntsc-rs's old VHS emulation is retired in favour of the VCR stage: the
  // desktop app hides these controls and warns when a look still carries them
  // (they silently change the picture, including draining its colour).
  const retiredVhs = ["head_switching", "tracking_noise", "vhs_settings"];
  const carried = retiredVhs.filter((k) => n.settings[k] === true);
  if (carried.length) {
    const labels = carried.map(
      (k) => state.meta.ntsc_schema.find((s) => s.name === k)?.label || k,
    );
    root.appendChild(
      el("div", { class: "section-card retired-vhs" }, [
        el("p", {
          class: "retired-vhs-text",
          text: `This look uses ntsc-rs's old VHS emulation (${labels.join(", ")}). The VCR section replaces it — it can also mute the picture's colour.`,
        }),
        el("button", {
          type: "button",
          class: "btn-tiny",
          text: "Turn it off",
          onclick: () => {
            for (const k of carried) n.settings[k] = false;
            clearError();
            renderInspector();
            scheduleRender();
          },
        }),
      ]),
    );
  }

  const hiddenSet = new Set(state.meta.ntsc_hidden);
  for (const node of state.meta.ntsc_schema) {
    if (retiredVhs.includes(node.name)) continue; // hidden like the desktop; warned above
    const rendered = renderNtscNode(node, n.settings, hiddenSet);
    if (rendered) root.appendChild(rendered);
  }

  // Interoperable ntsc-rs JSON import/export.
  const ta = el("textarea", {
    class: "ctrl-json",
    "aria-label": "ntsc-rs JSON settings",
  });
  ta.value = JSON.stringify(n.settings, null, 2);
  root.appendChild(
    el("details", { class: "section-card" }, [
      el("summary", { text: "ntsc-rs JSON (Import / Export)" }),
      el("div", { class: "section-fields" }, [
        ta,
        el("div", { class: "json-actions" }, [
          el("button", {
            type: "button",
            class: "btn-tiny",
            text: "Apply JSON",
            onclick: () => {
              try {
                const parsed = JSON.parse(ta.value);
                if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
                  throw new Error("Expected a JSON object.");
                }
                n.settings = { ...structuredClone(state.meta.ntsc_defaults), ...parsed };
                n.enabled = true;
                clearError();
                renderInspector();
                scheduleRender();
              } catch (err) {
                showError("Invalid NTSC JSON", String(err));
              }
            },
          }),
          el("button", {
            type: "button",
            class: "btn-tiny",
            text: "Copy JSON",
            onclick: () => navigator.clipboard?.writeText(ta.value).catch(() => {}),
          }),
        ]),
      ]),
    ]),
  );

  // Effective chroma-critical values, readable on-screen (mobile users can't paste JSON).
  const dbg = document.createElement("div");
  dbg.className = "ntsc-debug";
  const g = (k) => String(n.settings[k] ?? "-");
  dbg.textContent = `NTSC live: enabled=${n.enabled === true} · vhs=${g("vhs_settings")} · tape=${g("vhs_tape_speed")} · loss=${g("vhs_chroma_loss")} · useField=${g("use_field")} · bandwidth=${g("bandwidth_scale")} · demod=${g("chroma_demodulation")} · lowpass=${g("chroma_lowpass_in")}/${g("chroma_lowpass_out")} · filter=${g("filter_type")} · phase=${g("video_scanline_phase_shift_offset")} · snow=${g("snow_intensity")} · lumaNoise=${g("luma_noise")} · chromaNoise=${g("chroma_noise")}`;
  const meterSpan = document.createElement("span");
  meterSpan.id = "ntsc-debug-meter";
  dbg.appendChild(meterSpan);
  root.appendChild(dbg);
  void updateChromaMeter();

  root.appendChild(
    el("div", { class: "ctrl ctrl-row" }, [
      el("button", {
        type: "button",
        class: "btn-tiny",
        text: "Run stage bisect",
        title: "Re-runs the NTSC stage with each chroma-affecting stage disabled one at a time and shows which one restores color.",
        onclick: runNtscBisect,
      }),
    ])
  );
  const bisectOut = document.createElement("div");
  bisectOut.id = "ntsc-bisect";
  bisectOut.className = "ntsc-debug";
  root.appendChild(bisectOut);
}

async function updateChromaMeter() {
  const el = document.getElementById("ntsc-debug-meter");
  if (!el || !state.session) return;
  // Never hold renderNowBusy for debug readouts mid-drag: the settle
  // render repaints them the moment the pointer is released.
  if (state.sliderDragging || state.stageDragging) return;
  // The meter/probes are sync wasm reads — never fire them while an async
  // call holds the borrow (the re-entrancy guard would throw mid-read).
  if (sessionBusy()) return;
  // Debug readout — 4 Hz is plenty and saves two wasm calls + a DOM write
  // on every video frame.
  const now = performance.now();
  if (now - (state._lastChromaUiAt || 0) < 250) return;
  state._lastChromaUiAt = now;
  try {
    const parts = [];
    const v = await state.session.ntsc_chroma_meter?.();
    if (typeof v === "number" && v >= 0) parts.push(`out-chroma=${v.toFixed(1)}`);
    const p =
      typeof state.session.ntsc_chroma_probes === "function"
        ? await state.session.ntsc_chroma_probes()
        : null;
    if (p && p.length === 2 && p[0] >= 0) {
      parts.push(`iq-read=${p[0].toFixed(1)}`, `iq-effect=${p[1].toFixed(1)}`);
    }
    if (parts.length) el.textContent = " · " + parts.join(" · ");
  } catch { /* older wasm without the meter */ }
}

function runNtscBisect() {
  const out = document.getElementById("ntsc-bisect");
  if (!out || !state.session || typeof state.session.ntsc_bisect !== "function") return;
  out.style.whiteSpace = "pre";
  out.textContent = " running bisect (a few seconds)…";
  setTimeout(async () => {
    // Bisect is a long sync wasm call — never start it while an async call
    // holds the session borrow (re-entrancy guard would throw). Debug tool:
    // if the session never frees, skip instead of rebuilding it.
    const run = await waitForIdleThenRun(
      null,
      () =>
        state.session.ntsc_bisect(
          JSON.stringify(state.config.ntsc.settings),
          Number(state.config.frame ?? 0)
        ),
      { recover: false },
    );
    if (!run.ok) {
      out.textContent = "bisect skipped — the session is busy; try again in a moment.";
      return;
    }
    try {
      const json = await withTimeout(run.value, 60000, "ntsc bisect");
      const rows = JSON.parse(json);
      const base = rows.find((r) => r.label === "baseline")?.iq ?? 0;
      const threshold = Math.max(base * 2, 30);
      out.textContent = rows
        .map((r) => `${r.iq >= threshold && r.label !== "baseline" ? ">> " : "   "}${r.label}: ${r.iq.toFixed(1)}`)
        .join("\n");
    } catch (err) {
      out.textContent = "bisect failed: " + err;
    }
  }, 30);
}

function renderGlitchParamControl(p, values) {
  const val = values[p.id] ?? p.default_value;
  if (p.kind.type === "toggle") {
    return makeToggleControl({
      label: p.label,
      checked: Number(val) >= 0.5,
      help: p.help,
      onChange: (on) => { values[p.id] = on ? 1.0 : 0.0; scheduleRender(); },
    });
  }
  if (p.kind.type === "seed") {
    return el("div", { class: "ctrl ctrl-row", title: p.help }, [
      el("span", { class: "ctrl-label", text: `${p.label} (#${Math.round(val)})` }),
      el("button", {
        type: "button",
        class: "btn-tiny",
        text: "Next Tape",
        onclick: () => {
          values[p.id] = Math.round(val) + 1;
          renderInspector();
          scheduleRender();
        },
      }),
    ]);
  }
  if (p.kind.type === "choice") {
    return makeSelectControl({
      label: p.label,
      value: Math.round(val),
      options: p.kind.options.map((label, idx) => ({ value: idx, label })),
      help: p.help,
      onChange: (v) => { values[p.id] = Number(v); scheduleRender(); },
    });
  }
  return makeSliderControl({
    label: p.label,
    value: Number(val),
    min: p.kind.min,
    max: p.kind.max,
    step: (p.kind.max - p.kind.min) / 200,
    defaultValue: p.default_value,
    percent: p.kind.percent,
    unit: p.kind.unit,
    help: p.help,
    onChange: (v) => { values[p.id] = v; scheduleRender(); },
  });
}

function renderVcrTab(root) {
  const g = state.config.glitch;
  const vcrId = state.meta.vcr_id;
  const vcrOn = Number(g.values[vcrId] ?? 0) >= 0.5;

  root.appendChild(
    makeStageHeader("VCR Transport & Tape (vcr.wgsl)", vcrOn, (on) => {
      g.values[vcrId] = on ? 1.0 : 0.0;
      if (on) g.enabled = true;
      renderInspector();
      scheduleRender();
    }),
  );
  if (!g.enabled) {
    root.appendChild(
      el("p", {
        class: "stage-note warn",
        text: "Turn VCR (or Glitch) ON to run the 9-pass real tape/deck WGSL simulation.",
      }),
    );
  }
  if (!state.config.downscale.enabled && Math.max(state.sourceSize.width, state.sourceSize.height) > 960) {
    root.appendChild(
      el("p", {
        class: "stage-note warn",
        text: "Tip: Downscale is currently OFF on a large image. The VCR buffers scale with line count — enable Downscale (320–640px) if GPU memory limits trigger.",
      }),
    );
  }

  root.appendChild(el("div", { class: "section-title", text: "Tape Condition" }));
  root.appendChild(
    el("div", { class: "chip-grid" }, state.meta.vcr_tapes.map((cond) =>
      el("button", {
        type: "button",
        class: "chip",
        title: cond.help,
        text: cond.name,
        onclick: () => {
          for (const k of state.meta.vcr_tape_keys) {
            g.values[k] = state.meta.glitch_defaults[k] ?? 0;
          }
          Object.assign(g.values, cond.values);
          g.values[vcrId] = 1.0;
          g.enabled = true;
          renderInspector();
          scheduleRender();
        },
      }),
    )),
  );

  root.appendChild(el("div", { class: "section-title", text: "Deck Condition" }));
  root.appendChild(
    el("div", { class: "chip-grid" }, state.meta.vcr_decks.map((cond) =>
      el("button", {
        type: "button",
        class: "chip",
        title: cond.help,
        text: cond.name,
        onclick: () => {
          for (const k of state.meta.vcr_deck_keys) {
            g.values[k] = state.meta.glitch_defaults[k] ?? 0;
          }
          Object.assign(g.values, cond.values);
          g.values[vcrId] = 1.0;
          g.enabled = true;
          renderInspector();
          scheduleRender();
        },
      }),
    )),
  );

  for (const grpId of ["tape", "deck"]) {
    const grp = state.meta.glitch_groups.find((x) => x.id === grpId);
    const params = state.meta.glitch_params.filter((p) => p.group === grpId && p.id !== vcrId);
    const fields = el("div", { class: "section-fields" });
    let lastSec = null;
    for (const p of params) {
      if (p.section && p.section !== lastSec) {
        lastSec = p.section;
        fields.appendChild(el("div", { class: "section-title", text: p.section }));
      }
      fields.appendChild(renderGlitchParamControl(p, g.values));
    }
    root.appendChild(
      el("details", { class: "section-card", open: true }, [
        el("summary", { text: grp?.label || grpId }),
        fields,
      ]),
    );
  }
}

function renderGlitchTab(root) {
  const g = state.config.glitch;
  root.appendChild(
    makeStageHeader("TV Receiver / RF (glitch.wgsl)", g.enabled, (on) => {
      g.enabled = on;
      renderInspector();
      scheduleRender();
    }),
  );

  root.appendChild(el("div", { class: "section-title", text: "Connection" }));
  root.appendChild(
    el("div", { class: "chip-grid" }, state.meta.vcr_connections.map((cond) =>
      el("button", {
        type: "button",
        class: "chip",
        title: cond.help,
        text: cond.name,
        onclick: () => {
          for (const k of state.meta.vcr_connection_keys) {
            g.values[k] = state.meta.glitch_defaults[k] ?? 0;
          }
          Object.assign(g.values, cond.values);
          g.enabled = true;
          renderInspector();
          scheduleRender();
        },
      }),
    )),
  );

  const params = state.meta.glitch_params.filter((p) => p.group === "reception");
  const fields = el("div", { class: "section-fields" });
  let lastSec = null;
  for (const p of params) {
    if (p.section && p.section !== lastSec) {
      lastSec = p.section;
      fields.appendChild(el("div", { class: "section-title", text: p.section }));
    }
    fields.appendChild(renderGlitchParamControl(p, g.values));
  }
  root.appendChild(
    el("details", { class: "section-card", open: true }, [
      el("summary", { text: "Reception & Signal" }),
      fields,
    ]),
  );
}

// Screen Loop (Howlaround): the feedback pass's camera knobs, straight from
// upstream `howl::PARAMS` via WASM metadata.
function ensureHowlConfig() {
  const cfg =
    state.config.howl ||
    (state.config.howl = { enabled: false, values: {}, seconds: 5 });
  cfg.values = { ...(state.meta?.howl_defaults || {}), ...(cfg.values || {}) };
  if (!Number.isFinite(cfg.seconds)) cfg.seconds = 5;
  return cfg;
}

// A Screen Loop knob turn rebuilds the tunnel (upstream debounces its
// drafts too) — so dragging a slider rebuilds once when it settles.
let howlKnobTimer = 0;
function howlKnobChanged() {
  clearTimeout(howlKnobTimer);
  howlKnobTimer = setTimeout(() => scheduleRender(), 400);
}

function renderHowlTab(root) {
  const cfg = ensureHowlConfig();
  root.appendChild(
    makeStageHeader("Screen Loop (Howlaround)", cfg.enabled, (on) => {
      cfg.enabled = on;
      if (!on) state.session?.howl_end?.();
      renderInspector();
      scheduleRender();
    }),
  );
  root.appendChild(
    el("div", {
      class: "ctrl-caption",
      text: "A camcorder pointed at the TV that shows its own picture: every pass through the loop carries your current look. Screen Loop presets in the Preset menu apply these camera settings.",
    }),
  );
  root.appendChild(
    makeSliderControl({
      label: "Length (seconds)",
      value: cfg.seconds,
      min: 0.5,
      max: 60,
      step: 0.5,
      defaultValue: 5,
      help: "How long the camera's move runs on a still: a drift, push, or spin spans this much time, and a seamless loop repeats over it.",
      onChange: (v) => {
        cfg.seconds = v;
        howlKnobChanged();
      },
    }),
  );
  if (!state.meta?.howl_groups) return;
  for (const grp of state.meta.howl_groups) {
    const params = state.meta.howl_params.filter((p) => p.group === grp.label);
    if (!params.length) continue;
    const fields = el("div", { class: "section-fields" });
    for (const p of params) {
      const val = cfg.values[p.id] ?? p.default_value;
      if (p.kind.type === "toggle") {
        fields.appendChild(
          makeToggleControl({
            label: p.label,
            checked: val >= 0.5,
            help: p.help,
            onChange: (v) => {
              cfg.values[p.id] = v ? 1 : 0;
              howlKnobChanged();
            },
          }),
        );
      } else if (p.kind.type === "slider") {
        fields.appendChild(
          makeSliderControl({
            label: p.label,
            value: val,
            min: p.kind.min,
            max: p.kind.max,
            step: (p.kind.max - p.kind.min) / 200,
            defaultValue: p.default_value,
            percent: p.kind.percent,
            unit: p.kind.unit,
            help: p.help,
            onChange: (v) => {
              cfg.values[p.id] = v;
              howlKnobChanged();
            },
          }),
        );
      }
    }
    root.appendChild(
      el("details", { class: "section-card", open: true }, [
        el("summary", { text: grp.label }),
        fields,
      ]),
    );
  }
}

// Timeline: whole-state keyframes over a clip — upstream's
// Timeline.swift / port/engine/src/timeline.rs editor rules.
function timelinePlayhead() {
  const v = state.video?.video;
  if (!v) return null;
  const d = v.duration;
  return Number.isFinite(d) && d > 0 ? Math.min(1, Math.max(0, v.currentTime / d)) : null;
}

function ensureTimelineConfig() {
  const tl =
    state.config.timeline || (state.config.timeline = { enabled: false, keys: [] });
  if (!Array.isArray(tl.keys)) tl.keys = [];
  return tl;
}

function snapshotTimelineKey(t) {
  const c = state.config;
  return {
    t,
    easing: "Linear",
    ntsc: structuredClone(c.ntsc?.settings || {}),
    glitch: structuredClone(c.glitch?.values || {}),
    digital: structuredClone(c.digital?.values || {}),
    shader: structuredClone(c.shader?.params || {}),
  };
}

function setTimelineKeyAtPlayhead() {
  const tl = ensureTimelineConfig();
  const pt = timelinePlayhead();
  if (pt == null) return false;
  const snap = snapshotTimelineKey(pt);
  // Parked on an existing key? Update it (keeping its easing) — upstream
  // `set_key_at_playhead`.
  const i = tl.keys.findIndex((k) => Math.abs(k.t - pt) < 0.01);
  if (i >= 0) {
    snap.easing = tl.keys[i].easing;
    tl.keys[i] = snap;
  } else {
    tl.keys.push(snap);
    tl.keys.sort((a, b) => a.t - b.t);
  }
  return true;
}

function seekTimelineKey(k) {
  const v = state.video?.video;
  if (!v || !(v.duration > 0)) return;
  v.currentTime = k.t * v.duration;
  pushCurrentVideoFrame(true);
}

function renderTimelineTab(root) {
  const tl = ensureTimelineConfig();
  root.appendChild(
    makeStageHeader("Timeline (keyframes)", tl.enabled, (on) => {
      tl.enabled = on;
      renderInspector();
      scheduleRender();
    }),
  );
  root.appendChild(
    el("div", {
      class: "ctrl-caption",
      text: "Keys snapshot NTSC, Glitch, Digital, and CRT parameters at the video's playhead; playback and exports interpolate between them with upstream's easing rules. Load a video, scrub to a moment, and set a key.",
    }),
  );
  const t = timelinePlayhead();
  root.appendChild(
    el("div", { class: "chip-grid" }, [
      el("button", {
        type: "button",
        class: "chip",
        text: t == null ? "Set key (load a video first)" : `Set key at ${(t * 100).toFixed(1)}%`,
        title: "Snapshot every animatable value at the playhead; updates the key already parked there.",
        onclick: () => {
          if (setTimelineKeyAtPlayhead()) {
            renderInspector();
            scheduleRender();
          }
        },
      }),
    ]),
  );
  if (!tl.keys.length) return;
  tl.keys.forEach((k, idx) => {
    const body = el("div", { class: "section-fields" });
    body.appendChild(
      makeSelectControl({
        label: "Easing (segment leaving this key)",
        value: Math.max(0, EASINGS.indexOf(k.easing)),
        options: EASINGS.map((name, i) => ({ value: i, label: name })),
        help: "How the values move from this key toward the next; Hold stays at this key until the next one.",
        onChange: (v) => {
          k.easing = EASINGS[Number(v)] || "Linear";
          scheduleRender();
        },
      }),
    );
    body.appendChild(
      el("div", { class: "chip-grid" }, [
        el("button", {
          type: "button",
          class: "chip",
          text: "Go to playhead",
          onclick: () => seekTimelineKey(k),
        }),
        el("button", {
          type: "button",
          class: "chip",
          text: "Update from playhead",
          title: "Re-snapshot every value at the playhead into this key.",
          onclick: () => {
            const pt = timelinePlayhead();
            if (pt == null) return;
            const snap = snapshotTimelineKey(pt);
            snap.easing = k.easing;
            snap.t = k.t;
            tl.keys[idx] = snap;
            renderInspector();
            scheduleRender();
          },
        }),
        el("button", {
          type: "button",
          class: "chip",
          text: "Delete",
          onclick: () => {
            tl.keys.splice(idx, 1);
            renderInspector();
            scheduleRender();
          },
        }),
      ]),
    );
    root.appendChild(
      el("details", { class: "section-card", open: false }, [
        el("summary", { text: `Key ${idx + 1} — ${(k.t * 100).toFixed(1)}%` }),
        body,
      ]),
    );
  });
}

function renderShaderParamItem(item, s) {
  const { param: p, pres } = item;
  const cur = s.params[p.name] !== undefined ? s.params[p.name] : p.initial;

  if (pres.kind === "header") {
    return el("div", { class: "ctrl-caption", text: pres.title });
  }
  if (pres.kind === "toggle") {
    return makeToggleControl({
      label: pres.title,
      checked: cur >= 0.5,
      onChange: (on) => { s.params[p.name] = on ? 1 : 0; scheduleRender(); },
    });
  }
  if (pres.kind === "picker") {
    if (pres.segmented) {
      const seg = el("div", { class: "ctrl-segmented" });
      pres.values.forEach((v, i) => {
        const lbl = pres.labels ? pres.labels[i] : String(v);
        const btn = el("button", {
          type: "button",
          class: Math.abs(cur - v) < 1e-3 ? "active" : "",
          text: lbl,
          onclick: () => {
            s.params[p.name] = v;
            seg.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            scheduleRender();
          },
        });
        seg.appendChild(btn);
      });
      return el("div", { class: "ctrl" }, [
        el("div", { class: "ctrl-row" }, [el("span", { class: "ctrl-label", text: pres.title })]),
        seg,
        pres.caption ? el("div", { class: "ctrl-caption", text: pres.caption }) : null,
      ]);
    }
    return makeSelectControl({
      label: pres.title,
      value: cur,
      options: pres.values.map((v, i) => ({ value: v, label: pres.labels ? pres.labels[i] : String(v) })),
      onChange: (v) => { s.params[p.name] = Number(v); scheduleRender(); },
    });
  }
  if (pres.kind === "stepper") {
    const valEl = el("span", { text: String(Math.round(cur)) });
    return el("div", { class: "ctrl ctrl-row" }, [
      el("span", { class: "ctrl-label", text: pres.title }),
      el("div", { class: "ctrl-stepper" }, [
        el("button", {
          type: "button",
          text: "−",
          onclick: () => {
            const next = Math.max(p.minimum, Number(valEl.textContent) - pres.step);
            valEl.textContent = String(Math.round(next));
            s.params[p.name] = next;
            scheduleRender();
          },
        }),
        valEl,
        el("button", {
          type: "button",
          text: "+",
          onclick: () => {
            const next = Math.min(p.maximum, Number(valEl.textContent) + pres.step);
            valEl.textContent = String(Math.round(next));
            s.params[p.name] = next;
            scheduleRender();
          },
        }),
      ]),
    ]);
  }
  return makeSliderControl({
    label: pres.title,
    value: Number(cur),
    min: p.minimum,
    max: p.maximum,
    step: p.step || (p.maximum - p.minimum) / 200,
    defaultValue: p.initial,
    help: pres.caption || "",
    onChange: (v) => { s.params[p.name] = v; scheduleRender(); },
  });
}

function renderShaderTab(root) {
  const s = state.config.shader;
  const resetBtn = el("button", {
    type: "button",
    class: "btn-tiny",
    text: "Reset Params",
    onclick: () => {
      s.params = {};
      renderInspector();
      scheduleRender();
    },
  });
  root.appendChild(
    makeStageHeader("CRT Shader (librashader-wgpu)", s.enabled, (on) => {
      s.enabled = on;
      if (on && !s.preset) s.preset = pickInitialShader();
      renderInspector();
      if (on && s.preset) ensureShaderLoaded(s.preset);
      scheduleRender();
    }, [resetBtn]),
  );

  const manifestList = state.shaderManifest?.shaders || [];
  for (const entry of manifestList) {
    const ok = entry.status === "ok";
    const sizeKb = ok ? `${Math.round(entry.size / 1024)} KB` : "pack failed";
    root.appendChild(
      el(
        "button",
        {
          type: "button",
          class: s.preset === entry.id ? "shader-item active" : "shader-item",
          disabled: !ok,
          title: ok ? entry.source : entry.error || "Failed WGSL conversion in CI",
          onclick: async () => {
            s.preset = entry.id;
            s.enabled = true;
            s.params = {};
            renderInspector();
            await ensureShaderLoaded(entry.id);
            scheduleRender();
          },
        },
        [
          el("span", { text: entry.name }),
          el("span", { class: "mono", style: "font-size:10px;color:var(--text-muted)", text: sizeKb }),
        ],
      ),
    );
  }

  if (!s.preset) return;
  const params = state.shaderParamsMeta[s.preset];
  if (!params) {
    root.appendChild(
      el("p", {
        class: "stage-note",
        text: state.loadingShader === s.preset
          ? `Loading ${s.preset}.wgsl.slangpkg...`
          : "Select shader to load its real runtime parameters.",
      }),
    );
    return;
  }

  const { pre, sections } = shaderSections(params);
  if (pre.length) {
    const body = el("div", { class: "section-fields" });
    pre.forEach((item) => body.appendChild(renderShaderParamItem(item, s)));
    root.appendChild(el("details", { class: "section-card", open: true }, [
      el("summary", { text: "General" }),
      body,
    ]));
  }
  sections.forEach((sec, idx) => {
    const body = el("div", { class: "section-fields" });
    sec.params.forEach((item) => body.appendChild(renderShaderParamItem(item, s)));
    root.appendChild(el("details", { class: "section-card", open: idx < 2 }, [
      el("summary", { text: sec.title }),
      body,
    ]));
  });
}

function renderInspector() {
  const root = $("inspector-body");
  root.replaceChildren();
  if (!state.meta || !state.config) {
    root.appendChild(el("div", { class: "panel-placeholder", text: "Waiting for WASM metadata..." }));
    return;
  }
  switch (state.activeTab) {
    case "crop": renderCropTab(root); break;
    case "digital": renderDigitalTab(root); break;
    case "ntsc": renderNtscTab(root); break;
    case "downscale": renderDownscaleTab(root); break;
    case "vcr": renderVcrTab(root); break;
    case "glitch": renderGlitchTab(root); break;
    case "howl": renderHowlTab(root); break;
    case "timeline": renderTimelineTab(root); break;
    case "shader": renderShaderTab(root); break;
  }
}

function previewMaxEdgeForMode() {
  // Keep CPU compatibility mode snappy on older laptops (e.g. Intel HD 3000).
  return state.adapterInfo?.mode === "webgl2-compat" ? 960 : 1280;
}

function stopVideoLoop() {
  state.videoPlaying = false;
  if (state.video && state.videoLoopHandle != null) {
    if (state.videoUseRvfc && typeof state.video.video.cancelVideoFrameCallback === "function") {
      state.video.video.cancelVideoFrameCallback(state.videoLoopHandle);
    } else {
      cancelAnimationFrame(state.videoLoopHandle);
    }
  }
  state.videoLoopHandle = null;
  if (state.video) {
    state.video.video.pause();
  }
  updateVideoTransportUI();
}

function clearVideoMode() {
  // Every source switch (test pattern / image file / video file) also
  // releases the camera — the camera light must never stay on behind
  // another source. stopWebcam() is a no-op when no webcam is running.
  stopWebcam();
  stopVideoLoop();
  state.timelineT = null;
  if (state.video) {
    URL.revokeObjectURL(state.video.url);
    state.video.video.removeAttribute("src");
    state.video.video.load();
    state.video = null;
  }
  state.videoLastRenderedTime = -1;
  state._lastTrimKey = null;
  state._lastVidDur = -1;
  state._lastVidTime = null;
  state._lastVidName = null;
  state._lastVidPlaying = null;
  state._lastVidLoop = null;
  state._lastVidMuted = null;
  state._lastFrameInput = null;
  $("video-transport").hidden = true;
  $("btn-export-video").hidden = true;
  $("btn-export").textContent = "Export PNG";
  if (state.config) {
    state.config.glitch.time = 0.0;
  }
}

function updateTrimBarUI() {
  if (!state.video) return;
  const dur = Math.max(0.001, state.video.duration);
  const lo = Math.max(0, Math.min(dur, state.videoTrimIn));
  const hi = Math.max(lo, Math.min(dur, state.videoTrimOut || dur));
  const leftPct = ((lo / dur) * 100).toFixed(3);
  const widthPct = Math.max(0.5, ((hi - lo) / dur) * 100).toFixed(3);
  const isTrimmed = lo > 0.02 || hi < dur - 0.02;
  const trimKey = `${leftPct}|${widthPct}|${isTrimmed ? 1 : 0}`;
  if (state._lastTrimKey === trimKey) return;
  state._lastTrimKey = trimKey;
  const rangeEl = $("vid-trim-range");
  rangeEl.style.left = `${leftPct}%`;
  rangeEl.style.width = `${widthPct}%`;
  $("vid-clear-trim").hidden = !isTrimmed;
}

function updateVideoTransportUI() {
  const bar = $("video-transport");
  if (!state.video) {
    bar.hidden = true;
    return;
  }
  bar.hidden = false;
  const v = state.video;
  const cur = Math.max(0, v.video.currentTime || 0);
  const dur = v.duration || 0;
  const seek = $("vid-seek");
  if (state._lastVidDur !== dur) {
    state._lastVidDur = dur;
    seek.max = String(Math.max(0.01, dur));
  }
  if (document.activeElement !== seek) {
    seek.value = String(Math.min(dur || 0, cur));
  }
  const timeText = `${formatTime(cur)} / ${formatTime(dur)}`;
  if (state._lastVidTime !== timeText) {
    state._lastVidTime = timeText;
    $("vid-time").textContent = timeText;
  }
  const nameText = `${v.name} · ${v.width}×${v.height}`;
  if (state._lastVidName !== nameText) {
    state._lastVidName = nameText;
    $("vid-name").textContent = nameText;
  }
  if (state._lastVidPlaying !== state.videoPlaying) {
    state._lastVidPlaying = state.videoPlaying;
    const playBtn = $("vid-play");
    playBtn.textContent = state.videoPlaying ? "❚❚ Pause" : "▶ Play";
    playBtn.classList.toggle("playing", state.videoPlaying);
  }
  if (state._lastVidLoop !== state.videoLoop) {
    state._lastVidLoop = state.videoLoop;
    const loopBtn = $("vid-loop");
    loopBtn.classList.toggle("active", state.videoLoop);
    loopBtn.setAttribute("aria-pressed", String(state.videoLoop));
  }
  if (state._lastVidMuted !== state.videoMuted) {
    state._lastVidMuted = state.videoMuted;
    const muteBtn = $("vid-mute");
    muteBtn.textContent = state.videoMuted ? "Muted" : "Audio";
    muteBtn.classList.toggle("active", !state.videoMuted);
    muteBtn.setAttribute("aria-pressed", String(!state.videoMuted));
  }

  updateTrimBarUI();
}

// Worker-mode coalescing for per-frame source pushes: the worker's event
// loop blocks for seconds during a pack compile, and every posted frame
// piles up behind it — a 30 fps webcam would queue ~90 full RGBA frames
// and burst-decode them all when the worker wakes. Keep at most ONE push
// in flight: catch-up becomes latest-frame-wins instead of a backlog.
// Main-thread sessions push directly (they never queue).
function pushSourceCoalesced(w, h, rgba) {
  if (!state.workerMode) {
    state.session.set_source_rgba(w, h, rgba);
    return;
  }
  if (state._srcPushInFlight) return;
  state._srcPushInFlight = true;
  Promise.resolve(state.session.set_source_rgba(w, h, rgba)).then(
    () => {
      state._srcPushInFlight = false;
    },
    () => {
      state._srcPushInFlight = false;
    },
  );
}

function pushCurrentVideoFrame(renderImmediately = false) {
  if (!state.video || !state.session || state.sessionPoisoned || state.exporting) return false;
  const v = state.video.video;
  if (v.readyState < 2) return false;
  const grabbed = state.videoGrabber.grab(v, previewMaxEdgeForMode());
  if (!grabbed) return false;

  const t = Math.max(0, v.currentTime || 0);
  const frameIdx = Math.round(t * state.videoFps);
  // The timeline's playhead is the clip's position (upstream: on a clip
  // the timeline IS the clip).
  state.timelineT = v.duration > 0 ? Math.min(1, t / v.duration) : 0;
  state.sourceSize = { width: grabbed.width, height: grabbed.height };
  state.config.frame = frameIdx;
  state.config.glitch.time = t;
  if (state._lastFrameInput !== frameIdx) {
    state._lastFrameInput = frameIdx;
    $("frame-input").value = String(frameIdx);
  }

  try {
    state.currentStep = `set_source_rgba(video:${grabbed.width}x${grabbed.height}@f${frameIdx})`;
    pushSourceCoalesced(grabbed.width, grabbed.height, grabbed.rgba);
    state.videoLastRenderedTime = t;
    if (renderImmediately) {
      renderNow();
    } else {
      scheduleRender();
    }
    return true;
  } catch (err) {
    if (isWasmPoisonError(err)) {
      recordSessionFailure(state.currentStep, err);
      stopVideoLoop();
      showError("WASM Session Locked", formatPoisonBanner(String(err)));
    } else {
      showError("Video Frame Error", String(err));
    }
    return false;
  }
}

function scheduleVideoTick() {
  if (!state.videoPlaying || !state.video) return;
  const vid = state.video.video;
  const step = () => {
    if (!state.videoPlaying || !state.video) return;
    const endLimit = state.videoTrimOut > 0 ? state.videoTrimOut : state.video.duration;
    if (endLimit > 0 && vid.currentTime >= endLimit - 0.015) {
      if (state.videoLoop) {
        vid.currentTime = state.videoTrimIn || 0;
      } else {
        stopVideoLoop();
        return;
      }
    }
    updateVideoTransportUI();
    if (!state.videoFrameBusy && Math.abs(vid.currentTime - state.videoLastRenderedTime) > 0.008) {
      state.videoFrameBusy = true;
      pushCurrentVideoFrame(true);
      state.videoFrameBusy = false;
    }
    scheduleVideoTick();
  };

  if (typeof vid.requestVideoFrameCallback === "function") {
    state.videoUseRvfc = true;
    state.videoLoopHandle = vid.requestVideoFrameCallback(step);
  } else {
    state.videoUseRvfc = false;
    state.videoLoopHandle = requestAnimationFrame(step);
  }
}

async function toggleVideoPlay() {
  if (!state.video || state.exporting) return;
  if (state.videoPlaying) {
    stopVideoLoop();
    return;
  }
  const vid = state.video.video;
  vid.muted = state.videoMuted;
  const endLimit = state.videoTrimOut > 0 ? state.videoTrimOut : state.video.duration;
  if (endLimit > 0 && vid.currentTime >= endLimit - 0.04) {
    await seekVideo(vid, state.videoTrimIn || 0);
  }
  state.videoPlaying = true;
  try {
    await vid.play();
  } catch {
    // Autoplay/audio policy fallback: retry muted.
    state.videoMuted = true;
    vid.muted = true;
    await vid.play().catch(() => {});
    showNotice("Audio playback was blocked by browser autoplay policy — started muted (click Audio to unmute).");
  }
  updateVideoTransportUI();
  scheduleVideoTick();
}

// --- Webcam live source ------------------------------------------------------
// A MediaStream behind a hidden <video> reuses the video machinery's grabber
// without entering video mode: no transport, no trim, no timeline playhead,
// no frame-by-frame export (a live stream can't be seeked). The session just
// keeps receiving fresh frames — same set_source_rgba path video uses.

function pushWebcamFrame(renderImmediately = false) {
  if (!state.webcam || !state.session || state.sessionPoisoned || state.exporting) return false;
  const v = state.webcam.video;
  if (v.readyState < 2 || !v.videoWidth) return false;
  const grabbed = state.videoGrabber.grab(v, previewMaxEdgeForMode());
  if (!grabbed) return false;
  state.sourceSize = { width: grabbed.width, height: grabbed.height };
  // Advance the live clock like the video path does: the Digital codec
  // needs a moving frame index (keyframe cadence instead of a frozen
  // stream) and glitch.time drives time-based effects. Elapsed seconds
  // since the camera started; applyPreset's frame resets are overwritten
  // by the very next tick.
  const now = performance.now();
  if (state.webcam.startedAt == null) state.webcam.startedAt = now;
  const t = (now - state.webcam.startedAt) / 1000;
  state.config.frame = Math.round(t * 30);
  if (state.config.glitch) state.config.glitch.time = t;
  try {
    state.currentStep = `set_source_rgba(webcam:${grabbed.width}x${grabbed.height})`;
    pushSourceCoalesced(grabbed.width, grabbed.height, grabbed.rgba);
    if (renderImmediately) renderNow();
    else scheduleRender();
    return true;
  } catch (err) {
    if (isWasmPoisonError(err)) {
      recordSessionFailure(state.currentStep, err);
      stopWebcam();
      showError("WASM Session Locked", formatPoisonBanner(String(err)));
    } else {
      showError("Webcam Frame Error", String(err));
    }
    return false;
  }
}

function scheduleWebcamTick() {
  if (!state.webcam) return;
  const vid = state.webcam.video;
  const step = () => {
    if (!state.webcam) return;
    // ~30 fps cap — 30 ms sits safely under a 30 fps camera's 33.3 ms
    // frame spacing (no jitter drops) while still capping 60 fps sources.
    const now = performance.now();
    if (!state.webcamFrameBusy && !state.exporting && now - state.webcam.lastPush >= 30) {
      state.webcam.lastPush = now;
      state.webcamFrameBusy = true;
      pushWebcamFrame(true);
      state.webcamFrameBusy = false;
    }
    scheduleWebcamTick();
  };
  if (typeof vid.requestVideoFrameCallback === "function") {
    state.webcam.rvfc = true;
    state.webcam.handle = vid.requestVideoFrameCallback(step);
  } else {
    state.webcam.rvfc = false;
    state.webcam.handle = requestAnimationFrame(step);
  }
}

function stopWebcam() {
  if (!state.webcam) return;
  const { stream, video, handle, rvfc } = state.webcam;
  if (handle != null) {
    if (rvfc && typeof video.cancelVideoFrameCallback === "function") {
      video.cancelVideoFrameCallback(handle);
    } else {
      cancelAnimationFrame(handle);
    }
  }
  stream.getTracks().forEach((t) => t.stop());
  try {
    video.pause();
    video.srcObject = null;
  } catch {
    /* already detached */
  }
  state.webcam = null;
  const btn = $("btn-webcam");
  if (btn) {
    btn.setAttribute("aria-pressed", "false");
    btn.classList.remove("active");
    btn.textContent = "Webcam";
  }
}

async function toggleWebcam() {
  if (state.exporting) {
    showNotice("Wait for the current export to finish first.");
    return;
  }
  if (state.webcam) {
    stopWebcam();
    showNotice("Webcam stopped — the last camera frame stays as the source (Export PNG saves it).");
    scheduleRender();
    return;
  }
  if (!state.session || state.sessionPoisoned) {
    showError("Webcam Unavailable", "The render session isn't ready — refresh the page first.");
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    showError(
      "Webcam Unavailable",
      "This browser does not expose camera access here (needs HTTPS and a modern browser).",
    );
    return;
  }
  const btn = $("btn-webcam");
  btn.disabled = true;
  // Visible feedback while the permission prompt is up — a click must
  // never look like a no-op, even if the browser prompt is behind
  // another window.
  btn.textContent = "…";
  let stream = null;
  try {
    let requestTimedOut = false;
    const request = navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "user" }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    // If the race is lost to the timer and the prompt is answered later,
    // stop the late stream immediately so the camera light can't stick on.
    request.then(
      (s) => {
        if (requestTimedOut) s.getTracks().forEach((t) => t.stop());
      },
      () => {},
    );
    stream = await Promise.race([
      request,
      new Promise((_, reject) =>
        setTimeout(() => {
          requestTimedOut = true;
          reject(new Error("Camera request timed out — no response to the permission prompt."));
        }, 15000),
      ),
    ]);
    const video = document.createElement("video");
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await new Promise((resolve, reject) => {
      let done = false;
      const finish = (err) => {
        if (done) return;
        done = true;
        video.removeEventListener("loadeddata", onOk);
        video.removeEventListener("error", onErr);
        clearTimeout(timer);
        if (err) reject(err);
        else resolve();
      };
      const onOk = () => finish(null);
      const onErr = () => finish(new Error("The camera produced no frames."));
      const timer = setTimeout(() => finish(new Error("Timed out starting the camera.")), 10000);
      video.addEventListener("loadeddata", onOk);
      video.addEventListener("error", onErr);
      if (video.readyState >= 2) finish(null);
    });
    await video.play().catch(() => {}); // muted autoplay is allowed
    // Switch sources: release a playing file video first (no-op otherwise),
    // then the camera takes over as the session's live source.
    clearVideoMode();
    state.webcam = { stream, video, handle: null, rvfc: false, lastPush: 0 };
    // Camera unplugged / claimed by another app mid-session.
    stream.getVideoTracks()[0]?.addEventListener("ended", () => {
      if (state.webcam?.stream === stream) {
        stopWebcam();
        showNotice("Camera disconnected — webcam stopped (the last frame stays as the source).");
      }
    });
    if (!pushWebcamFrame(true)) throw new Error("Camera frames could not reach the renderer.");
    scheduleWebcamTick();
    btn.setAttribute("aria-pressed", "true");
    btn.classList.add("active");
    btn.textContent = "● Live";
    const label = stream.getVideoTracks()[0]?.label || "camera";
    showNotice(
      `Webcam live (${label}) — the full NTSCRT pipeline is running on your camera. Click Webcam to stop.`,
      9000,
    );
  } catch (err) {
    stream?.getTracks().forEach((t) => t.stop());
    btn.textContent = "Webcam";
    const s = String(err);
    const msg = /denied|permission|notallowed/i.test(s)
      ? "Camera permission denied — allow camera access for this site and try again."
      : /notfound|nodevices|no camera/i.test(s)
        ? "No camera found on this device."
        : /notreadable|inuse|abort|could not start/i.test(s)
          ? "The camera is in use by another app."
          : s;
    showError("Webcam Failed", msg);
  } finally {
    btn.disabled = false;
  }
}

async function stepVideoFrames(delta) {
  if (!state.video || state.exporting) return;
  stopVideoLoop();
  const cur = state.video.video.currentTime || 0;
  const next = Math.max(0, Math.min(state.video.duration || cur + 1, cur + delta / state.videoFps));
  await seekVideo(state.video.video, next);
  pushCurrentVideoFrame(true);
  updateVideoTransportUI();
}

async function loadMediaFile(file) {
  if (!file) return;
  if (isVideoFile(file)) {
    await loadVideoFile(file);
  } else {
    await loadImageFile(file);
  }
}

async function loadVideoFile(file) {
  if (!file || !state.session) return;
  if (state.sessionPoisoned) {
    showError("WASM Session Needs Refresh", formatPoisonBanner("Earlier Rust/WebGL2 panic locked the session."));
    return;
  }
  if (state.exporting) {
    showNotice("Please wait for the current export to finish before loading another file.");
    return;
  }
  setLoading(true, `Loading video: ${file.name}...`);
  try {
    clearVideoMode();
    const meta = await loadVideoElement(file);
    meta.video.muted = state.videoMuted;
    meta.video.addEventListener("ended", () => {
      if (!state.video || state.video !== meta) return;
      if (state.videoLoop && state.videoPlaying) {
        meta.video.currentTime = state.videoTrimIn || 0;
        meta.video.play().catch(() => {});
      } else {
        stopVideoLoop();
      }
    });

    state.video = meta;
    state.videoTrimIn = 0;
    state.videoTrimOut = meta.duration || 0;
    state.videoLastRenderedTime = -1;

    $("btn-export-video").hidden = false;
    $("btn-export").textContent = "Frame PNG";
    updateVideoTransportUI();

    clearError();
    if (state.adapterInfo?.mode === "webgl2-compat") {
      showNotice(
        `Video loaded (${meta.width}×${meta.height}, ${formatTime(meta.duration)}). In WebGL2 + CPU mode, preview caps frames at 960px and skips frames during playback to stay responsive — Export Video renders every exact frame offline with audio!`,
      );
    } else {
      showNotice(
        `Video loaded (${meta.width}×${meta.height}, ${formatTime(meta.duration)}). Space = Play/Pause, ←/→ = Step frame, [ / ] = Trim, Export Video = offline frame-by-frame render.`,
      );
    }
    state.session.reset_digital_state?.();
    pushCurrentVideoFrame(false);
  } catch (err) {
    clearVideoMode();
    showError("Video Load Failed", String(err));
  } finally {
    setLoading(false);
  }
}

function getExportClipBounds() {
  if (!state.video) return { inTime: 0, outTime: 0, dur: 0 };
  const total = state.video.duration || 0;
  const inTime = Math.max(0, Math.min(total, state.videoTrimIn));
  const rangeMode = $("vexp-range").value;
  let outTime = state.videoTrimOut > inTime ? Math.min(total, state.videoTrimOut) : total;
  if (rangeMode === "5s") {
    outTime = Math.min(total, inTime + 5.0);
  }
  return { inTime, outTime, dur: Math.max(0.05, outTime - inTime) };
}

// Output aspect ratio from the export dialog: null = keep the source
// shape, otherwise {w, h, label} — exporters letterbox the frame into an
// exact WxH box of that ratio (black bars, no content cropped).
function getExportRatio() {
  const v = $("vexp-ratio").value;
  if (v === "source") return null;
  if (v === "custom") {
    const w = Number($("vexp-ratio-w").value);
    const h = Number($("vexp-ratio-h").value);
    if (!(w > 0) || !(h > 0)) return null;
    const fmt = (n) => String(Math.round(n * 100) / 100);
    return {
      w: Math.min(200, Math.max(1, w)),
      h: Math.min(200, Math.max(1, h)),
      label: `${fmt(w)}:${fmt(h)}`,
    };
  }
  const m = /^(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)$/.exec(v);
  if (!m) return null;
  return { w: Number(m[1]), h: Number(m[2]), label: v };
}

function updateVideoExportSummary() {
  if (!state.video) return;
  const fps = Number($("vexp-fps").value || 30);
  const { inTime, outTime, dur } = getExportClipBounds();
  const frames = Math.max(1, Math.round(dur * fps));
  const isGif = $("vexp-format").value === "gif";
  const fmt = $("vexp-format").value.toUpperCase();
  $("vexp-ratio-custom").hidden = $("vexp-ratio").value !== "custom";
  const ratio = getExportRatio();
  const ratioTxt = ratio ? ` · ratio ${ratio.label} (letterboxed)` : " · native size";
  $("vexp-audio").disabled = isGif;
  $("vexp-summary").textContent =
    `${formatTime(inTime)} → ${formatTime(outTime)} (${dur.toFixed(2)}s) · ${frames} frames @ ${fps} fps · ${fmt}${ratioTxt}` +
    (isGif ? " · silent — keep clips short, GIFs get big" : "");
}

async function openVideoExportDialog() {
  if (!state.video || !state.session || state.exporting) return;
  stopVideoLoop();
  $("vexp-fps").value = String(state.videoFps);
  $("vexp-progress-wrap").hidden = true;
  $("vexp-cancel").hidden = true;
  $("vexp-start").hidden = false;
  $("vexp-start").disabled = false;
  $("vexp-close").disabled = false;

  const support = await probeVideoExportSupport(640, 480, Number($("vexp-fps").value || 30));
  const mp4Opt = $("vexp-format").querySelector('option[value="mp4"]');
  const webmOpt = $("vexp-format").querySelector('option[value="webm"]');
  if (mp4Opt) {
    mp4Opt.disabled = support.hasWebCodecs && !support.mp4Codec;
    mp4Opt.textContent = support.mp4Codec ? "MP4 (H.264)" : "MP4 (H.264 unavailable in browser)";
  }
  if (webmOpt) {
    webmOpt.textContent = support.webmCodec
      ? `WebM (${support.webmCodec.startsWith("vp09") ? "VP9" : "VP8"})`
      : "WebM (MediaRecorder fallback)";
  }
  if (mp4Opt?.disabled && $("vexp-format").value === "mp4") {
    $("vexp-format").value = "webm";
  }
  updateVideoExportSummary();
  $("video-export-dialog").showModal();
}

async function runVideoExport() {
  if (!state.video || !state.session || state.sessionPoisoned || state.exporting) return;
  if (state.config.howl?.enabled) {
    showNotice("Screen Loop runs on still previews; this video export renders the flat picture.", 6000);
  }
  const format = $("vexp-format").value;
  const ratio = getExportRatio();
  const fps = Number($("vexp-fps").value || 30);
  const keepAudio = $("vexp-audio").checked;
  const { inTime, outTime } = getExportClipBounds();

  // Exported frames render through the preview session as a fallback (and
  // the MediaRecorder path uses it directly) — never start CRT-less while
  // the pack is still loading in the background.
  if (state.config.shader.enabled && state.config.shader.preset && state.loadedShaderId !== state.config.shader.preset) {
    const ok = await ensureShaderLoaded(state.config.shader.preset, { allowCompatFallback: true });
    if (!ok) disableCrtAfterLoadFailure(state.config.shader.preset);
  }
  const abort = new AbortController();
  state.videoAbort = abort;
  state.exporting = true;

  $("vexp-progress-wrap").hidden = false;
  $("vexp-progress-bar").style.width = "0%";
  $("vexp-progress-text").textContent = "Preparing offline render...";
  $("vexp-start").disabled = true;
  $("vexp-close").disabled = true;
  $("vexp-cancel").hidden = false;

  // Watchdog: if the exporter stops making progress for 3 minutes (wedged
  // browser encoder, dead GPU readback, giant audio decode), abort it —
  // every await in the export path races this signal, so the dialog
  // recovers with a message instead of hanging until the machine is
  // restarted.
  let lastProgressAt = performance.now();
  let stalled = false;
  const stallTimer = setInterval(() => {
    if (state.exporting && performance.now() - lastProgressAt > 180_000) {
      stalled = true;
      abort.abort();
    }
  }, 5_000);

  const onProgress = (p) => {
    lastProgressAt = performance.now();
    $("vexp-progress-bar").style.width = `${p.pct}%`;
    if (p.phase === "audio") {
      $("vexp-progress-text").textContent = "Decoding audio track...";
    } else if (p.phase === "muxing") {
      $("vexp-progress-text").textContent = "Finalizing export...";
    } else {
      const etaTxt = p.etaSec != null && Number.isFinite(p.etaSec)
        ? ` · ETA ${Math.ceil(p.etaSec)}s`
        : "";
      $("vexp-progress-text").textContent = `Frame ${p.frame} / ${p.totalFrames} (${p.pct}%)${etaTxt}`;
    }
  };

  try {
    const support = format === "gif" ? null : await probeVideoExportSupport(640, 480, fps);
    const renderConfigBase = buildRenderPayload();
    // Timeline keyframes over the clip (upstream: on a clip the timeline
    // is the clip; t runs 0..1 over the exported frames).
    const tlKeys =
      state.config.timeline?.enabled && state.config.timeline.keys?.length
        ? state.config.timeline.keys
        : null;
    const configAt = tlKeys ? (normT) => evaluateTimeline(tlKeys, normT, state) : null;
    let result;
    if (format === "gif") {
      result = await exportGifOffline({
        videoMeta: state.video,
        fps,
        inTime,
        outTime,
        ratio,
        previewMaxEdge: previewMaxEdgeForMode(),
        renderConfigBase,
        configAt,
        session: state.session,
        onProgress,
        signal: abort.signal,
      });
    } else if (support.hasWebCodecs && (support.webmCodec || support.mp4Codec)) {
      result = await exportVideoOffline({
        videoMeta: state.video,
        format,
        fps,
        inTime,
        outTime,
        ratio,
        previewMaxEdge: previewMaxEdgeForMode(),
        keepAudio,
        renderConfigBase,
        configAt,
        session: state.session,
        onProgress,
        signal: abort.signal,
      });
    } else {
      result = await exportVideoMediaRecorder({
        videoMeta: state.video,
        canvas: $("ntscrt-canvas"),
        fps,
        inTime,
        outTime,
        ratio,
        renderAtTime: async (t) => {
          const grabbed = state.videoGrabber.grab(state.video.video, previewMaxEdgeForMode());
          if (!grabbed) return;
          const frameIdx = Math.round(t * fps);
          state.session.set_source_rgba(grabbed.width, grabbed.height, grabbed.rgba);
          state.config.frame = frameIdx;
          state.config.glitch.time = t;
          const dur = state.video?.video?.duration || 0;
          state.timelineT = dur > 0 ? Math.min(1, t / dur) : 0;
          renderNow({ allowDuringExport: true });
        },
        onProgress,
        signal: abort.signal,
      });
    }

    const url = URL.createObjectURL(result.blob);
    const a = document.createElement("a");
    const slug = (state.activePresetId || "ntscrt").replace(/[^a-z0-9-]+/gi, "-");
    a.href = url;
    a.download = `ntscrt-${slug}-${result.width}x${result.height}-${fps}fps.${result.ext}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 6000);

    const audioMsg = result.audioIncluded
      ? "with audio"
      : result.audioNote
        ? `(${result.audioNote})`
        : "(video only)";
    $("vexp-progress-text").textContent =
      `Done! Saved ${result.frames} frames (${result.width}×${result.height} ${result.ext.toUpperCase()}) ${audioMsg}.`;
    showNotice(
      `Exported ${result.frames} frames (${result.width}×${result.height} @ ${result.fps}fps, ${result.ext.toUpperCase()}) ${audioMsg}.`,
    );
  } catch (err) {
    if (err?.name === "AbortError") {
      $("vexp-progress-text").textContent = stalled
        ? "Export stalled — no progress for 3 minutes, cancelled. Try Quick Test (5s), a smaller Output Width, and uncheck audio for large sources; hard-refresh first if the preview misbehaves."
        : "Export cancelled.";
    } else if (isWasmPoisonError(err)) {
      recordSessionFailure("video_export", err);
      showError("Export Panic (WASM Reset Needed)", formatPoisonBanner(String(err)));
      $("video-export-dialog").close();
    } else {
      $("vexp-progress-text").textContent = `Export failed: ${String(err)}`;
      showError("Video Export Failed", String(err));
    }
  } finally {
    clearInterval(stallTimer);
    state.exporting = false;
    state.videoAbort = null;
    $("vexp-start").disabled = false;
    $("vexp-close").disabled = false;
    $("vexp-cancel").hidden = true;
    pushCurrentVideoFrame(false);
    updateVideoTransportUI();
  }
}

function loadSourcePattern(idx) {
  clearVideoMode();
  const pat = generatePattern(idx, 960, 720);
  state.sourceSize = { width: pat.width, height: pat.height };
  if (state.session && !state.sessionPoisoned && !state.exporting) {
    try {
      state.currentStep = `set_source_rgba(pattern:${idx})`;
      state._lastSource = { width: pat.width, height: pat.height, rgba: pat.rgba };
      state.session.set_source_rgba(pat.width, pat.height, pat.rgba);
      state.session.reset_digital_state?.();
      scheduleRender();
    } catch (err) {
      recordSessionFailure(state.currentStep, err);
      showError("Pattern Load Failed", formatPoisonBanner(String(err)));
    }
  }
}

async function loadImageFile(file) {
  if (!file || !state.session) return;
  if (state.sessionPoisoned) {
    showError("WASM Session Needs Refresh", formatPoisonBanner("Earlier Rust/WebGL2 panic locked the session."));
    return;
  }
  if (state.exporting) {
    showNotice("Please wait for the current export to finish before loading another image.");
    return;
  }
  try {
    clearVideoMode();
    const bitmap = await createImageBitmap(file);
    // Keep very huge mobile camera shots reasonable for CPU ntsc-rs in Stage 1.
    const maxEdge = 1920;
    let w = bitmap.width;
    let h = bitmap.height;
    if (Math.max(w, h) > maxEdge) {
      const s = maxEdge / Math.max(w, h);
      w = Math.round(w * s);
      h = Math.round(h * s);
      showNotice(`Scaled input image from ${bitmap.width}×${bitmap.height} to ${w}×${h} for responsive browser NTSC processing.`);
    }
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d");
    ctx.drawImage(bitmap, 0, 0, w, h);
    bitmap.close?.();
    const img = ctx.getImageData(0, 0, w, h);
    state.sourceSize = { width: w, height: h };
    state.currentStep = `set_source_rgba(file:${w}x${h})`;
    const rgba = new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength);
    state._lastSource = { width: w, height: h, rgba };
    state.session.set_source_rgba(w, h, rgba);
    state.session.reset_digital_state?.();
    clearError();
    scheduleRender();
  } catch (err) {
    if (isWasmPoisonError(err)) {
      recordSessionFailure(state.currentStep, err);
      showError("WASM Session Locked by Earlier Error", formatPoisonBanner(String(err)));
    } else {
      showError("Image Load Failed", String(err));
    }
  }
}

async function exportPng() {
  if (!state.session || !state.config || state.sessionPoisoned || state.exporting) return;
  // A PNG must never ship CRT-less while the pack is still loading —
  // wait for it (or disable CRT with a notice if it truly can't load).
  if (state.config.shader.enabled && state.config.shader.preset && state.loadedShaderId !== state.config.shader.preset) {
    const ok = await ensureShaderLoaded(state.config.shader.preset, { allowCompatFallback: true });
    if (!ok) disableCrtAfterLoadFailure(state.config.shader.preset);
  }
  const btn = $("btn-export");
  state.exporting = true;
  btn.disabled = true;
  btn.textContent = "Exporting...";
  try {
    const maxWidth = Number($("export-scale").value || 0);
    state.currentStep = "export_rgba";
    const out = await state.session.export_rgba(JSON.stringify(buildRenderPayload()), maxWidth);
    const c = document.createElement("canvas");
    c.width = out.width;
    c.height = out.height;
    const ctx = c.getContext("2d");
    const rgbaClamped = new Uint8ClampedArray(out.rgba.buffer, out.rgba.byteOffset, out.rgba.byteLength);
    ctx.putImageData(new ImageData(rgbaClamped, out.width, out.height), 0, 0);

    const blob = await new Promise((resolve, reject) =>
      c.toBlob((b) => (b ? resolve(b) : reject(new Error("canvas.toBlob returned null"))), "image/png"),
    );
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const slug = (state.activePresetId || "ntscrt").replace(/[^a-z0-9-]+/gi, "-");
    a.href = url;
    a.download = `ntscrt-${slug}-${out.width}x${out.height}.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  } catch (err) {
    recordSessionFailure("export_rgba", err);
    if (state.sessionPoisoned) {
      showError("Export Panic (WASM Reset Needed)", formatPoisonBanner(String(err)));
    } else {
      showError("Export Failed", String(err));
    }
  } finally {
    state.exporting = false;
    btn.disabled = false;
    btn.textContent = state.video ? "Frame PNG" : "Export PNG";
  }
}

function updateCompareUI() {
  const line = $("compare-line");
  const btn = $("btn-compare");
  btn.setAttribute("aria-pressed", String(state.compareEnabled));
  line.hidden = !state.compareEnabled;
  line.style.left = `${(state.compareSplit * 100).toFixed(2)}%`;
}

function bindEvents() {
  $("file-input").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) loadMediaFile(file);
    e.target.value = "";
  });

  // Paste an image from the clipboard (Ctrl/Cmd+V — or the phone keyboard's
  // paste) straight in as the source, through the same loader as Open Media.
  // Text-only pastes keep their default behavior (preset search and friends);
  // when a text field is focused AND the clipboard carries both text and an
  // image, the text wins so typing never loses its paste.
  document.addEventListener("paste", (e) => {
    const dt = e.clipboardData;
    if (!dt) return;
    let imageFile = null;
    for (const item of dt.items || []) {
      if (item.kind === "file" && item.type.startsWith("image/")) {
        imageFile = item.getAsFile();
        if (imageFile) break;
      }
    }
    if (!imageFile) return;
    const ae = document.activeElement;
    let typing = false;
    if (ae) {
      if (ae.tagName === "TEXTAREA" || ae.isContentEditable) typing = true;
      else if (ae.tagName === "INPUT" && /^(text|search|url|email|tel|password|number)$/i.test(ae.type || "text")) typing = true;
    }
    if (typing && dt.getData("text/plain")) return;
    e.preventDefault();
    loadImageFile(imageFile);
  });

  $("btn-pattern").addEventListener("click", () => {
    state.sourcePatternIdx = (state.sourcePatternIdx + 1) % 2;
    loadSourcePattern(state.sourcePatternIdx);
  });

  updatePreviewQualityButton();
  $("btn-preview-quality").addEventListener("click", () => {
    state.previewQuality =
      state.previewQuality === "auto" ? "fast" : state.previewQuality === "fast" ? "full" : "auto";
    state._autoPreviewTier = 0;
    state._autoPreviewSlowCount = 0;
    state._autoPreviewFastCount = 0;
    try {
      localStorage.setItem("ntscrt-preview-quality-v1", state.previewQuality);
    } catch {
      /* private mode — session-only */
    }
    updatePreviewQualityButton();
    state._stageDirty = true;
    scheduleRender();
  });

  $("btn-webcam").addEventListener("click", () => {
    // Never swallow a rejection silently — a dead click with no message
    // is indistinguishable from a broken button.
    toggleWebcam().catch((err) => showError("Webcam Failed", String(err)));
  });

  applyPresentModeUI();

  $("btn-compare").addEventListener("click", () => {
    state.compareEnabled = !state.compareEnabled;
    updateCompareUI();
    scheduleRender();
  });

  $("btn-export").addEventListener("click", exportPng);
  $("btn-export-video").addEventListener("click", openVideoExportDialog);
  $("notice-dismiss").addEventListener("click", hideNotice);

  // Stage 2 video transport controls.
  $("vid-play").addEventListener("click", toggleVideoPlay);
  $("vid-prev").addEventListener("click", () => stepVideoFrames(-1));
  $("vid-next").addEventListener("click", () => stepVideoFrames(1));

  $("vid-seek").addEventListener("input", async (e) => {
    if (!state.video || state.exporting) return;
    const wasPlaying = state.videoPlaying;
    if (wasPlaying) stopVideoLoop();
    const t = Number(e.target.value || 0);
    $("vid-time").textContent = `${formatTime(t)} / ${formatTime(state.video.duration)}`;
    await seekVideo(state.video.video, t);
    pushCurrentVideoFrame(true);
    updateVideoTransportUI();
  });

  $("vid-set-in").addEventListener("click", () => {
    if (!state.video) return;
    const t = state.video.video.currentTime || 0;
    state.videoTrimIn = Math.max(0, Math.min(t, (state.videoTrimOut || state.video.duration) - 0.1));
    updateTrimBarUI();
    updateVideoExportSummary();
  });

  $("vid-set-out").addEventListener("click", () => {
    if (!state.video) return;
    const t = state.video.video.currentTime || 0;
    state.videoTrimOut = Math.min(state.video.duration, Math.max(t, state.videoTrimIn + 0.1));
    updateTrimBarUI();
    updateVideoExportSummary();
  });

  $("vid-clear-trim").addEventListener("click", () => {
    if (!state.video) return;
    state.videoTrimIn = 0;
    state.videoTrimOut = state.video.duration || 0;
    updateTrimBarUI();
    updateVideoExportSummary();
  });

  $("vid-fps").addEventListener("change", (e) => {
    state.videoFps = Number(e.target.value || 30);
    if (state.video && state.config) {
      state.config.frame = Math.round((state.video.video.currentTime || 0) * state.videoFps);
      $("frame-input").value = String(state.config.frame);
      scheduleRender();
    }
  });

  $("vid-loop").addEventListener("click", () => {
    state.videoLoop = !state.videoLoop;
    updateVideoTransportUI();
  });

  $("vid-mute").addEventListener("click", () => {
    state.videoMuted = !state.videoMuted;
    if (state.video) state.video.video.muted = state.videoMuted;
    updateVideoTransportUI();
  });

  // Video export modal controls (the summary handler also toggles the
  // custom-ratio W:H inputs row).
  ["vexp-format", "vexp-fps", "vexp-range", "vexp-ratio"].forEach((id) => {
    $(id).addEventListener("change", updateVideoExportSummary);
  });
  ["vexp-ratio-w", "vexp-ratio-h"].forEach((id) => {
    $(id).addEventListener("input", updateVideoExportSummary);
  });
  $("vexp-start").addEventListener("click", runVideoExport);
  $("vexp-cancel").addEventListener("click", () => {
    state.videoAbort?.abort();
  });
  $("vexp-close").addEventListener("click", () => {
    if (!state.exporting) $("video-export-dialog").close();
  });
  $("video-export-dialog").addEventListener("cancel", (e) => {
    if (state.exporting) {
      e.preventDefault();
      state.videoAbort?.abort();
    }
  });

  // Keyboard shortcuts when video is loaded (ignore inside form fields).
  window.addEventListener("keydown", (e) => {
    if (!state.video || state.exporting) return;
    const tag = (e.target?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea") return;
    if ($("video-export-dialog").open || $("info-dialog").open) return;

    if (e.code === "Space") {
      e.preventDefault();
      toggleVideoPlay();
    } else if (e.code === "ArrowLeft") {
      e.preventDefault();
      stepVideoFrames(-1);
    } else if (e.code === "ArrowRight") {
      e.preventDefault();
      stepVideoFrames(1);
    } else if (e.key === "i" || e.key === "I" || e.key === "[") {
      $("vid-set-in").click();
    } else if (e.key === "o" || e.key === "O" || e.key === "]") {
      $("vid-set-out").click();
    }
  });

  $("btn-reset-look").addEventListener("click", async () => {
    if (!state.meta) return;
    state.config = makeDefaultConfig(state.meta);
    state.config.shader.preset = pickInitialShader();
    state.activePresetId = null;
    state.activePresetMeta = null;
    renderPresetList();
    renderInspector();
    if (state.config.shader.preset) {
      await ensureShaderLoaded(state.config.shader.preset, { allowCompatFallback: true });
    }
    scheduleRender();
  });

  $("frame-input").addEventListener("input", (e) => {
    if (!state.config) return;
    state.config.frame = Math.max(0, Math.floor(Number(e.target.value) || 0));
    state._lastFrameInput = state.config.frame;
    scheduleRender();
  });

  $("preset-search").addEventListener("input", renderPresetList);
  $("preset-category").addEventListener("change", renderPresetList);

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      state.activeTab = btn.dataset.tab;
      renderInspector();
    });
  });

  // Info dialog.
  $("btn-info").addEventListener("click", () => {
    const grid = $("diag-grid");
    grid.replaceChildren();
    const info = state.adapterInfo;
    if (info) {
      const storageLabel =
        info.mode === "webgl2-compat"
          ? `${info.max_storage_buffers_per_stage} (CPU fallback active)`
          : `${info.max_storage_buffers_per_stage} (needs ≥ 5)`;
      const texStorageLabel =
        info.mode === "webgl2-compat"
          ? `${info.max_storage_textures_per_stage} (CPU fallback active)`
          : `${info.max_storage_textures_per_stage} (needs ≥ 1)`;
      const rows = [
        ["Mode", info.mode],
        ["Compute Backend", info.compute_backend],
        ["Adapter", info.name],
        ["Backend", `${info.backend} (${info.device_type})`],
        ["Surface Format", info.surface_format],
        ["Max Texture", `${info.max_texture_dim} px`],
        ["Storage Buffers/Stage", storageLabel],
        ["Storage Textures/Stage", texStorageLabel],
        ["Shaders Packed", `${availableShaderIds().length} / ${(state.shaderManifest?.shaders || []).length}`],
        ["Presets Bundled", `${state.presetIndex.length}`],
        ["Alpha Mode", info.surface_alpha_mode || "—"],
        ["Renders", state.lastStats ? `${state.lastStats.renders}` : "—"],
        ["Surface Fails", state.lastStats ? `${state.lastStats.surface_fails}` : "—"],
        ["GPU Errors", state.lastStats ? `${state.lastStats.gpu_errors}` : "—"],
        ["Canvas Size", state.lastStats ? `${state.lastStats.surface_w}×${state.lastStats.surface_h}` : "—"],
        ...(info.fallback_reason ? [["Fallback Reason", info.fallback_reason]] : []),
      ];
      rows.forEach(([k, v]) => {
        grid.appendChild(el("div", { class: "diag-cell" }, [el("span", { text: k }), el("strong", { text: v })]));
      });
      // Present policy control (the stage pill is gone — auto-detection is
      // the default; this is the manual override): Auto → GPU → CPU.
      const presentBtn = el("button", {
        class: "btn-tiny",
        type: "button",
        text: presentModeLabel(),
        title: "Preview present mode — click to cycle Auto → GPU canvas → CPU mirror",
      });
      presentBtn.addEventListener("click", () => {
        state.presentMode =
          state.presentMode === "auto" ? "gpu" : state.presentMode === "gpu" ? "cpu" : "auto";
        state._gpuRetry = false;
        state._gpuMisses = 0;
        state._gpuHealthy = true; // auto re-probes from "healthy"
        try {
          localStorage.setItem("ntscrt-present-v2", state.presentMode);
        } catch {
          /* private mode — session-only */
        }
        presentBtn.textContent = presentModeLabel();
        applyPresentModeUI();
        scheduleRender();
      });
      grid.appendChild(
        el("div", { class: "diag-cell" }, [el("span", { text: "Present" }), presentBtn]),
      );
    }
    $("info-dialog").showModal();
  });
  $("btn-info-close").addEventListener("click", () => $("info-dialog").close());

  // Drag & drop image onto monitor pane.
  const dz = $("drop-zone");
  const ov = $("drop-overlay");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); ov.hidden = false; });
  dz.addEventListener("dragleave", (e) => {
    if (!dz.contains(e.relatedTarget)) ov.hidden = true;
  });
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    ov.hidden = true;
    const file = e.dataTransfer?.files?.[0];
    if (file) loadMediaFile(file);
  });

  // Compare split drag handle mapped directly into image UV x.
  const stage = $("canvas-stage");
  let dragging = false;
  const updateSplitFromPointer = (clientX) => {
    const rect = stage.getBoundingClientRect();
    const cw = rect.width;
    const ch = rect.height;
    const iw = state.croppedSize.width || state.sourceSize.width;
    const ih = state.croppedSize.height || state.sourceSize.height;
    const canvasAspect = cw / Math.max(1, ch);
    const imgAspect = iw / Math.max(1, ih);
    const drawnW = canvasAspect > imgAspect ? ch * imgAspect : cw;
    const leftEdge = (cw - drawnW) / 2;
    const frac = Math.max(0, Math.min(1, (clientX - rect.left - leftEdge) / Math.max(1, drawnW)));
    state.compareSplit = frac;
    $("compare-line").style.left = `${((leftEdge + frac * drawnW) / cw) * 100}%`;
    scheduleRender();
  };
  document.querySelector(".compare-handle").addEventListener("pointerdown", (e) => {
    dragging = true;
    e.target.setPointerCapture?.(e.pointerId);
  });
  window.addEventListener("pointermove", (e) => {
    if (dragging) updateSplitFromPointer(e.clientX);
  });
  window.addEventListener("pointerup", () => { dragging = false; });

  // Stage size can change without a window resize (layout shifts, zoom,
  // DPR changes) — mark the canvas sync dirty instead of reading layout
  // on every render; the next render applies it.
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => {
      state._stageDirty = true;
      scheduleRender();
    }).observe($("canvas-stage"));
  }
  window.addEventListener("resize", () => {
    syncCanvasSize();
    scheduleRender();
  });
}

async function boot() {
  bindEvents();

  // Kick off the wasm fetch+compile and the glue import immediately: they
  // overlap the manifest fetches below, and the wasm is compiled EXACTLY
  // ONCE for the whole app — the main thread instantiates it, the preview
  // worker receives the same WebAssembly.Module as a cheap handle copy.
  // (Compiling a second time inside createWorkerSession made "Loading
  // NTSCRT WebAssembly module..." visibly slower than before the worker
  // move.)
  const wasmReady = (async () => {
    const resp = await fetch(new URL("./pkg/ntscrt_web_bg.wasm", import.meta.url));
    if (!resp.ok) throw new Error(`wasm fetch failed (${resp.status})`);
    try {
      // Streaming compile (fast path) — clone so the buffered fallback
      // below still has the body if streaming rejects on MIME.
      return await WebAssembly.compileStreaming(resp.clone());
    } catch {
      return WebAssembly.compile(await resp.arrayBuffer());
    }
  })();
  wasmReady.catch(() => {}); // rejection surfaces at the awaited site below
  const glueReady = import("./pkg/ntscrt_web.js");
  glueReady.catch(() => {});

  // Always load preset index & shader manifest so users can inspect them even without WebGPU.
  try {
    const [pResp, sResp] = await Promise.all([
      fetch("assets/presets/index.json"),
      fetch("assets/shaders/manifest.json"),
    ]);
    if (pResp.ok) {
      const idx = await pResp.json();
      state.presetIndex = idx.presets || [];
      renderPresetList();
    }
    if (sResp.ok) {
      state.shaderManifest = await sResp.json();
    }
  } catch (err) {
    console.warn("Failed loading manifests:", err);
  }

  const hasWebGl2 = Boolean(document.createElement("canvas").getContext("webgl2"));
  if (!navigator.gpu && !hasWebGl2) {
    setLoading(false);
    showError(
      "WebGPU or WebGL2 Required",
      "This browser exposes neither WebGPU nor WebGL2. NTSCRT Web needs WebGPU (recommended) or WebGL2 + WebAssembly to run the real CRT shader pipeline.",
    );
    return;
  }

  try {
    setLoading(true, "Loading NTSCRT WebAssembly module...");
    const wasmMod = await glueReady;
    const wasmModule = await wasmReady;
    await wasmMod.default(wasmModule);
    state.wasm = wasmMod;
    state.wasmModule = wasmModule;
    state.meta = JSON.parse(wasmMod.get_metadata_json());
    $("info-sha").textContent = state.meta.ntscrt_sha.slice(0, 12);

    state.config = makeDefaultConfig(state.meta);
    const qp = new URLSearchParams(location.search);
    const safeNoCrt = qp.get("nocrt") === "1";

    setLoading(true, "Initializing graphics & NTSCRT pipelines (WebGPU or WebGL2 + CPU)...");
    // Prefer the ntsc-rs-web architecture: the engine lives in a worker
    // (renders + CRT off the main thread) and presents via the CPU-mirror
    // path. Fall back to the classic main-thread session where module
    // workers / OffscreenCanvas are unavailable or worker init fails.
    if (typeof Worker !== "undefined" && typeof OffscreenCanvas !== "undefined") {
      try {
        state.currentStep = "preview worker init";
        state.session = await createWorkerSession();
      } catch (err) {
        console.warn("preview worker unavailable, using main-thread session:", err);
        state.workerMode = false;
        state._previewWorker = null;
      }
    }
    if (!state.session) {
      // Gate every session call: wasm-bindgen holds the borrow across async
      // awaits, so unguarded re-entry throws "recursive use of an object...".
      state.currentStep = "NtScrtSession.create";
      state.session = gateSession(await wasmMod.NtScrtSession.create("ntscrt-canvas"));
    }
    try {
      state.adapterInfo = JSON.parse(
        await withTimeout(state.session.adapter_info_json(), 15000, "adapter info"),
      );
    } catch (infoErr) {
      // __init answered but a later worker RPC went silent — recover by
      // dropping to the main-thread session (finishSessionRebuild re-reads
      // adapter info there); otherwise this is a real init failure.
      if (!(state.workerMode && (await fallbackToMainThreadSession(`adapter info: ${String(infoErr).slice(0, 100)}`)))) {
        throw infoErr;
      }
    }
    // bindEvents() ran before the session existed and left the GPU canvas
    // visible — re-apply now that the present path is known (worker mode
    // flips to the mirror canvas here; idempotent on the fallback path).
    applyPresentModeUI();

    // Pick default shader AFTER adapter mode is known (lightest real shader on WebGL2).
    if (safeNoCrt) {
      state.config.shader.enabled = false;
      state.config.shader.preset = null;
    } else {
      state.config.shader.preset = pickInitialShader();
    }

    const badge = $("backend-badge");
    if (badge) {
      badge.textContent =
        state.adapterInfo.mode === "webgl2-compat"
          ? "WEBGL2+CPU · WASM"
          : state.adapterInfo.mode === "webgpu-software"
            ? "WEBGPU SW · WASM"
            : "WEBGPU · WASM";
    }

    if (safeNoCrt) {
      showNotice(
        `Safe Mode (?nocrt=1): CRT shaders disabled on boot. Crop, Digital, NTSC, Downscale, VCR, and Glitch remain 100% real NTSCRT on ${state.adapterInfo.mode}.`,
      );
    } else if (state.adapterInfo.mode === "webgl2-compat") {
      showNotice(
        `Compatibility mode active: WebGL2 (${state.adapterInfo.name}) + CPU WASM — 100% real NTSCRT math, no browser flags needed. Starting with '${state.config.shader.preset || "none"}' for best WebGL2 stability; keep Downscale at 256–320 px for faster previews.`,
      );
    } else if (state.adapterInfo.device_type === "Cpu" || state.adapterInfo.mode === "webgpu-software") {
      showNotice(
        `Running on software WebGPU (${state.adapterInfo.name}). Output is 100% real NTSCRT, just slower on CPU — keep Downscale at 256–320 px for faster previews.`,
      );
    }

    loadSourcePattern(0);
    renderPresetList();
    renderInspector();

    // FIRST PAINT NOW — the CRT pack compiles in the background. Frames
    // render without CRT until it lands (payload override), so the
    // preview appears immediately instead of waiting out the shader fetch
    // + librashader compile (the longest boot step after wasm itself).
    setLoading(false);
    updateTabDots();
    scheduleRender();

    const initialShader = state.config.shader.preset;
    if (state.config.shader.enabled && initialShader) {
      void (async () => {
        let crtOk = await ensureShaderLoaded(initialShader, { allowCompatFallback: true });
        if (!crtOk && state.workerMode) {
          // The worker's GL context refused or hung the pack — swap to the
          // main-thread renderer and load there (the proven path on this
          // machine), instead of limping CRT-less or burning minutes in
          // fallback-shader retries.
          if (await fallbackToMainThreadSession("shader load failed in worker")) {
            state.config.shader.enabled = true;
            state.config.shader.preset = initialShader;
            crtOk = await ensureShaderLoaded(initialShader, { allowCompatFallback: true });
          }
        }
        if (!crtOk) disableCrtAfterLoadFailure(initialShader);
      })().catch((err) => console.warn("background CRT load failed:", err));
    }
  } catch (err) {
    setLoading(false);
    showError("Initialization Failed", String(err));
    const body = $("inspector-body");
    if (body && !state.session) {
      body.replaceChildren(
        el("div", {
          class: "panel-placeholder",
          text: "Graphics initialization failed, so live controls are disabled. See the error banner above for details.",
        }),
      );
    }
    console.error(err);
  }
}

boot();
