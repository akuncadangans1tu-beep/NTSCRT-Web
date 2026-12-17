// Frontend controller driving the real ntscrt-web WASM + WebGPU session.
// Zero fake CSS/Canvas approximations: every stage executes upstream NTSCRT code.

import { generatePattern } from "./sample.js";
import {
  el,
  makeSelectControl,
  makeSliderControl,
  makeToggleControl,
  shaderPresentation,
  shaderSections,
} from "./param-ui.js";

const $ = (id) => document.getElementById(id);

const state = {
  wasm: null,
  session: null,
  meta: null,
  shaderManifest: null,
  presetIndex: [],
  activePresetId: null,
  activePresetMeta: null,
  activeTab: "shader",
  sourcePatternIdx: 0,
  sourceSize: { width: 960, height: 720 },
  croppedSize: { width: 960, height: 720 },
  compareEnabled: false,
  compareSplit: 0.5,
  shaderParamsMeta: {},
  shaderPacksCache: {},
  loadingShader: null,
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
};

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

function isWasmPoisonError(err) {
  const s = String(err || "");
  return /recursive use of an object|RuntimeError:\s*unreachable|unreachable executed|panicked at/i.test(s);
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
  };
}

function showError(title, message) {
  const banner = $("error-banner");
  $("error-title").textContent = title;
  $("error-message").textContent = message;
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
  };
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const key = btn.dataset.tab;
    btn.classList.toggle("enabled", Boolean(enabledMap[key]));
  });
}

function updatePipelineStrip(stats) {
  const strip = $("pipeline-strip");
  strip.replaceChildren();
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
  items.forEach(([label, on], i) => {
    if (i > 0) strip.appendChild(el("span", { class: "pipe-arrow", text: "›" }));
    strip.appendChild(el("span", { class: on ? "pipe-chip on" : "pipe-chip", text: label }));
  });
  if (stats) {
    $("stat-dims").textContent = `${stats.source_width}×${stats.source_height} → ${stats.input_width}×${stats.input_height} → ${stats.render_width}×${stats.render_height} (${stats.render_multiple}×)`;
    const modeTag =
      stats.mode === "webgl2-compat"
        ? "WebGL2+CPU"
        : stats.mode === "webgpu-software"
          ? "WebGPU SW"
          : "WebGPU";
    $("stat-perf").textContent = `${modeTag} · CPU ${stats.cpu_ms}ms`;
  }
}

function syncCanvasSize() {
  if (!state.session) return;
  const stage = $("canvas-stage");
  const canvas = $("ntscrt-canvas");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(stage.clientWidth * dpr));
  const h = Math.max(1, Math.round(stage.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    state.session.resize(w, h);
  }
}

function scheduleRender() {
  updateTabDots();
  if (!state.session || state.renderQueued) return;
  state.renderQueued = true;
  requestAnimationFrame(() => {
    state.renderQueued = false;
    renderNow();
  });
}

function buildRenderPayload() {
  return {
    ...state.config,
    compare_split: state.compareEnabled ? state.compareSplit : -1,
  };
}

function renderNow() {
  if (!state.session || !state.config || state.sessionPoisoned || state.exporting) return;
  // Wait briefly if the requested CRT shader pack is still downloading/compiling.
  if (state.config.shader.enabled && state.config.shader.preset) {
    let loadedId = null;
    try {
      state.currentStep = "loaded_shader_id";
      loadedId = state.session.loaded_shader_id();
    } catch (err) {
      recordSessionFailure(state.currentStep, err);
      showError("Runtime Poisoned", formatPoisonBanner(String(err)));
      return;
    }
    if (loadedId !== state.config.shader.preset) {
      if (!state.loadingShader) {
        ensureShaderLoaded(state.config.shader.preset, { allowCompatFallback: true });
      }
      return;
    }
  }
  syncCanvasSize();
  try {
    state.currentStep = `render(${state.config.shader.enabled ? state.config.shader.preset : "nocrt"})`;
    const json = state.session.render(JSON.stringify(buildRenderPayload()));
    const stats = JSON.parse(json);
    state.croppedSize = { width: stats.cropped_width, height: stats.cropped_height };
    clearError();
    updatePipelineStrip(stats);
  } catch (err) {
    recordSessionFailure(state.currentStep, err);
    if (state.sessionPoisoned) {
      showError("Render Panic (WASM Reset Needed)", formatPoisonBanner(String(err)));
    } else {
      showError("Render Error", String(err));
    }
  }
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

async function ensureShaderLoaded(id, opts = {}) {
  const { allowCompatFallback = false, silentError = false } = opts;
  if (!id || !state.session || state.sessionPoisoned || state.exporting) return false;
  try {
    if (state.session.loaded_shader_id() === id) return true;
  } catch (err) {
    recordSessionFailure("loaded_shader_id", err);
    showError("Runtime Poisoned", formatPoisonBanner(String(err)));
    return false;
  }
  const entry = state.shaderManifest?.shaders?.find((s) => s.id === id);
  if (!entry || entry.status !== "ok" || !entry.file) {
    state.lastShaderError = `missing from manifest (${entry?.error || "unavailable"})`;
    if (!silentError) {
      showError(
        "CRT Shader Unavailable",
        `Shader '${id}' was not packed cleanly in CI (${entry?.error || "missing from manifest"}). Disable CRT or pick another shader.`,
      );
    }
    return false;
  }
  state.loadingShader = id;
  try {
    let bytes = state.shaderPacksCache[id];
    if (!bytes) {
      const resp = await fetch(entry.file);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${entry.file}`);
      bytes = new Uint8Array(await resp.arrayBuffer());
      state.shaderPacksCache[id] = bytes;
    }
    if (state.sessionPoisoned || state.exporting) {
      state.loadingShader = null;
      return false;
    }
    state.currentStep = `load_shader_pack(${id})`;
    state.lastConsolePanic = null;
    const metaJson = state.session.load_shader_pack(id, bytes);
    state.shaderParamsMeta[id] = JSON.parse(metaJson);
    state.lastShaderError = null;
    state.loadingShader = null;
    clearError();
    if (state.activeTab === "shader") renderInspector();
    scheduleRender();
    return true;
  } catch (err) {
    state.loadingShader = null;
    state.lastShaderError = String(err);
    recordSessionFailure(`load_shader_pack(${id})`, err);
    // Never retry additional shader loads against a poisoned WASM RefCell.
    if (state.sessionPoisoned) {
      showError("CRT Shader Panic (WASM Reset Needed)", formatPoisonBanner(String(err)));
      return false;
    }
    if (allowCompatFallback && state.adapterInfo?.mode === "webgl2-compat") {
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

    if (entry.uses_howl) {
      showNotice(
        `"${entry.name}" uses Screen Loop (multi-frame Howlaround feedback), which is planned for Stage 2. Its Downscale, NTSC, VCR, Glitch, and CRT settings are applied.`,
      );
    } else if (base.shader.enabled && reqShader && !okSet.has(reqShader)) {
      showNotice(
        `"${entry.name}" requested CRT shader '${reqShader}', which is unavailable in this build. Switched to '${base.shader.preset}'.`,
      );
    } else {
      hideNotice();
    }

    renderPresetList();
    renderInspector();
    if (base.shader.enabled && base.shader.preset) {
      await ensureShaderLoaded(base.shader.preset, { allowCompatFallback: true });
    }
    scheduleRender();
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

  const hiddenSet = new Set(state.meta.ntsc_hidden);
  for (const node of state.meta.ntsc_schema) {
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
    case "shader": renderShaderTab(root); break;
  }
}

function loadSourcePattern(idx) {
  const pat = generatePattern(idx, 960, 720);
  state.sourceSize = { width: pat.width, height: pat.height };
  if (state.session && !state.sessionPoisoned && !state.exporting) {
    try {
      state.currentStep = `set_source_rgba(pattern:${idx})`;
      state.session.set_source_rgba(pat.width, pat.height, pat.rgba);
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
    showNotice("Please wait for the current PNG export to finish before loading another image.");
    return;
  }
  try {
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
    state.session.set_source_rgba(
      w,
      h,
      new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength),
    );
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
    btn.textContent = "Export PNG";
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
    if (file) loadImageFile(file);
    e.target.value = "";
  });

  $("btn-pattern").addEventListener("click", () => {
    state.sourcePatternIdx = (state.sourcePatternIdx + 1) % 2;
    loadSourcePattern(state.sourcePatternIdx);
  });

  $("btn-compare").addEventListener("click", () => {
    state.compareEnabled = !state.compareEnabled;
    updateCompareUI();
    scheduleRender();
  });

  $("btn-export").addEventListener("click", exportPng);
  $("notice-dismiss").addEventListener("click", hideNotice);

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
      ];
      rows.forEach(([k, v]) => {
        grid.appendChild(el("div", { class: "diag-cell" }, [el("span", { text: k }), el("strong", { text: v })]));
      });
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
    if (file) loadImageFile(file);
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

  window.addEventListener("resize", () => {
    syncCanvasSize();
    scheduleRender();
  });
}

async function boot() {
  bindEvents();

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
    const wasmMod = await import("./pkg/ntscrt_web.js");
    await wasmMod.default();
    state.wasm = wasmMod;
    state.meta = JSON.parse(wasmMod.get_metadata_json());
    $("info-sha").textContent = state.meta.ntscrt_sha.slice(0, 12);

    state.config = makeDefaultConfig(state.meta);
    const qp = new URLSearchParams(location.search);
    const safeNoCrt = qp.get("nocrt") === "1";

    setLoading(true, "Initializing graphics & NTSCRT pipelines (WebGPU or WebGL2 + CPU)...");
    state.currentStep = "NtScrtSession.create";
    state.session = await wasmMod.NtScrtSession.create("ntscrt-canvas");
    state.adapterInfo = JSON.parse(state.session.adapter_info_json());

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

    const initialShader = state.config.shader.preset;
    if (state.config.shader.enabled && initialShader) {
      setLoading(true, `Loading CRT shader pack (${initialShader})...`);
      await ensureShaderLoaded(initialShader, { allowCompatFallback: true });
    }

    setLoading(false);
    updateTabDots();
    scheduleRender();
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
