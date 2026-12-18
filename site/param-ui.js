// Faithful JavaScript port of NTSCRT's `port/app/src/shader_panel.rs`
// (`presentation(for:)` and `sections()`) plus schema-driven DOM helpers for
// the real NTSC, Digital Video, Glitch, and VCR metadata emitted by WASM.

export function extractLegend(desc) {
  const open = desc.indexOf("[");
  const close = desc.indexOf("]");
  if (open === -1 || close === -1 || close < open) {
    return { title: desc, legend: null };
  }
  const legend = desc.slice(open + 1, close);
  if (!legend.trim()) {
    return { title: desc, legend: null };
  }
  const title = (desc.slice(0, open) + desc.slice(close + 1)).replace(/\s{2,}/g, " ").trim();
  return { title, legend };
}

export function shaderPresentation(p) {
  const lo = Number(p.minimum);
  const hi = Number(p.maximum);
  const step = Number(p.step);
  const range = hi - lo;
  const desc = (p.description || "").trim();

  if (range <= 0) {
    return { kind: "header", title: desc, caption: null };
  }
  const fallback = desc || p.name;
  if (step <= 0) {
    return { kind: "slider", title: fallback, caption: null };
  }

  const { title: stripped, legend } = extractLegend(desc);
  const title = stripped || p.name;
  const steps = range / step;
  const discrete = Math.abs(steps - Math.round(steps)) < 1e-3;
  const count = Math.round(steps) + 1;
  const intStep = Number.isInteger(step) && Number.isInteger(lo) && Number.isInteger(hi);

  if (discrete && count >= 2 && count <= 8) {
    let labels = null;
    if (legend) {
      const parts = legend.split(",").map((s) => s.trim());
      if (parts.length === count && parts.every((s) => s.length > 0)) {
        labels = parts;
      }
    }
    if (count === 2 && lo === 0 && hi === 1 && intStep && !labels) {
      return { kind: "toggle", title, caption: legend };
    }
    const values = Array.from({ length: count }, (_, i) => lo + i * step);
    const combinedLen = labels ? labels.reduce((a, s) => a + s.length, 0) : 0;
    const segmented = count <= 4 && combinedLen <= 24;
    return { kind: "picker", title, values, labels, segmented, caption: labels ? null : legend };
  }

  if (intStep && discrete && count <= 32) {
    return { kind: "stepper", title, step, caption: legend };
  }
  return { kind: "slider", title, caption: legend };
}

export function shaderSections(allParams) {
  const pre = [];
  const sections = [];
  let current = null;
  for (const p of allParams) {
    const pres = shaderPresentation(p);
    if (pres.kind === "header") {
      if (pres.title.startsWith("//")) {
        // Inline comment header stays inside the current group.
        (current ? current.params : pre).push({ param: p, pres });
      } else {
        current = { title: pres.title.replace(/^[-=\s]+|[-=\s]+$/g, "") || pres.title, params: [] };
        sections.push(current);
      }
    } else {
      (current ? current.params : pre).push({ param: p, pres });
    }
  }
  return { pre, sections };
}

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else if (v === true) node.setAttribute(k, "");
    else node.setAttribute(k, String(v));
  }
  for (const child of children) {
    if (child !== null && child !== undefined && child !== false) {
      node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
    }
  }
  return node;
}

export function formatNum(val, { percent = false, unit = "", step = 0 } = {}) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  if (percent) return `${Math.round(n * 100)}%`;
  const absStep = Math.abs(step);
  let text;
  if (absStep >= 1 || Number.isInteger(n)) text = String(Math.round(n));
  else if (absStep >= 0.01) text = n.toFixed(2);
  else if (absStep > 0) text = n.toFixed(3);
  else text = Math.abs(n) >= 10 ? n.toFixed(1) : n.toFixed(3);
  return unit ? `${text} ${unit}` : text;
}

// Logarithmic slider mapping for ntsc-rs parameters flagged `logarithmic: true`.
function logToNorm(val, min, max) {
  const safeMin = Math.max(min, 0);
  const ratio = Math.max(0, Math.min(1, (val - safeMin) / Math.max(1e-6, max - safeMin)));
  return Math.sqrt(ratio);
}

function normToLog(t, min, max) {
  const safeMin = Math.max(min, 0);
  const r = Math.max(0, Math.min(1, t));
  return safeMin + r * r * (max - safeMin);
}

export function makeSliderControl({ label, value, min, max, step, defaultValue, help, percent = false, unit = "", logarithmic = false, cpuStage = false, onChange }) {
  const valSpan = el("span", { class: "ctrl-value", text: formatNum(value, { percent, unit, step }) });
  const rangeMin = logarithmic ? 0 : min;
  const rangeMax = logarithmic ? 1 : max;
  const rangeStep = logarithmic ? 0.002 : step || (max - min) / 200;
  const input = el("input", {
    type: "range",
    class: "ctrl-range",
    min: rangeMin,
    max: rangeMax,
    step: rangeStep,
    value: logarithmic ? logToNorm(value, min, max) : value,
    title: help || "Double-click label to reset",
  });
  // NTSC/Digital sliders drive the CPU stage at source resolution — the app
  // caps that stage to a preview-sized input while this slider is dragged
  // (see endStageDrag in app.js).
  if (cpuStage) input.dataset.stage = "cpu";

  input.addEventListener("input", () => {
    const raw = Number(input.value);
    const next = logarithmic ? normToLog(raw, min, max) : raw;
    valSpan.textContent = formatNum(next, { percent, unit, step });
    onChange(next);
  });

  const labelEl = el("span", {
    class: "ctrl-label",
    text: label,
    title: `${help ? help + "\n\n" : ""}Double-click to reset`,
    ondblclick: () => {
      if (defaultValue !== undefined) {
        input.value = String(logarithmic ? logToNorm(defaultValue, min, max) : defaultValue);
        valSpan.textContent = formatNum(defaultValue, { percent, unit, step });
        onChange(defaultValue);
      }
    },
  });

  return el("div", { class: "ctrl" }, [
    el("div", { class: "ctrl-row" }, [labelEl, valSpan]),
    input,
  ]);
}

export function makeToggleControl({ label, checked, help, onChange }) {
  const input = el("input", { type: "checkbox" });
  input.checked = Boolean(checked);
  input.addEventListener("change", () => onChange(input.checked));
  return el("label", { class: "ctrl ctrl-toggle", title: help || "" }, [
    el("span", { class: "ctrl-label", text: label }),
    input,
  ]);
}

export function makeSelectControl({ label, value, options, help, onChange }) {
  const select = el("select", { class: "ctrl-select", title: help || "" });
  for (const opt of options) {
    const o = el("option", { value: String(opt.value), text: opt.label });
    if (String(opt.value) === String(value)) o.selected = true;
    select.appendChild(o);
  }
  select.addEventListener("change", () => {
    const parsed = Number(select.value);
    onChange(Number.isNaN(parsed) ? select.value : parsed);
  });
  return el("div", { class: "ctrl" }, [
    el("div", { class: "ctrl-row" }, [el("span", { class: "ctrl-label", text: label })]),
    select,
  ]);
}
