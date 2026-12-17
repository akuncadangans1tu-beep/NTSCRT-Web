// Keyframes and their interpolation: a port of upstream NTSCRT's
// `port/engine/src/timeline.rs` (itself the Mac's `Timeline.swift` —
// `KeyEasing`, `Keyframe`, `TimelineEvaluator`), same rules:
//   - keys are whole-state snapshots (NTSC, Glitch, Digital, CRT params)
//     at a normalized position t in 0…1;
//   - the segment leaving a key uses THAT key's easing (Hold = stay);
//   - NTSC: percentage/float lerp, ints lerp then round, booleans and
//     enumerations hold (interpolated per the schema's kind tree);
//   - Glitch: sliders lerp, toggles/seeds/choices hold;
//   - Digital: structure controls (frame rate, keyframe interval, color
//     layout…) are left out — they hold for a whole render — choices
//     hold, the rest lerp;
//   - CRT params lerp on the shader's step grid, clamped to its range.

export const EASINGS = ["Linear", "Ease in", "Ease out", "Ease in-out", "Hold"];

/// Digital stage controls that hold for a whole render — upstream
/// `ntscrt_codec::STRUCTURE_IDS` (port/codec/src/params.rs).
const DIGITAL_STRUCTURE_IDS = new Set([
  "frame_rate",
  "keyframe_interval",
  "chroma",
  "fields",
  "aliasing",
  "codec",
  "sensor",
  "block_size",
]);

function easingApply(name, u) {
  switch (name) {
    case "Ease in":
      return u * u;
    case "Ease out":
      return 1.0 - (1.0 - u) * (1.0 - u);
    case "Ease in-out":
      return u < 0.5 ? 2.0 * u * u : 1.0 - Math.pow(-2.0 * u + 2.0, 2) / 2.0;
    case "Hold":
      return 0.0;
    default:
      return u; // Linear
  }
}

/// (a, b, eased progress), clamped outside the first and last keys —
/// upstream `Evaluator::segment`.
function segment(keys, t) {
  const first = keys[0];
  const last = keys[keys.length - 1];
  if (t <= first.t || keys.length === 1) return { a: first, b: first, u: 0 };
  if (t >= last.t) return { a: last, b: last, u: 0 };
  let a = first;
  let b = last;
  for (const k of keys) {
    if (k.t <= t) a = k;
    else {
      b = k;
      break;
    }
  }
  const span = b.t - a.t;
  const raw = span > 0 ? (t - a.t) / span : 0;
  return { a, b, u: easingApply(a.easing, Math.min(1, Math.max(0, raw))) };
}

const num = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);

/// NTSC name → "lerp" | "int" | "hold", walked from the schema's kind
/// tree (upstream `interp_table`). Cached on `state`.
function ntscInterpMap(state) {
  if (state._ntscInterp) return state._ntscInterp;
  const out = new Map();
  const walk = (list) => {
    for (const s of list || []) {
      const k = s.kind || {};
      if (k.type === "percentage" || k.type === "float") out.set(s.name, "lerp");
      else if (k.type === "int") out.set(s.name, "int");
      else {
        if (k.children) walk(k.children);
        out.set(s.name, "hold");
      }
    }
  };
  walk(state.meta?.ntsc_schema);
  state._ntscInterp = out;
  return out;
}

/// Glitch id → discrete (holds) — upstream `GlitchSettings` param
/// `is_discrete` = Toggle | Seed | Choice, i.e. everything but sliders.
function glitchDiscreteSet(state) {
  if (state._glitchDiscrete) return state._glitchDiscrete;
  const out = new Set();
  for (const p of state.meta?.glitch_params || []) {
    if (p.kind?.type !== "slider") out.add(p.id);
  }
  state._glitchDiscrete = out;
  return out;
}

function digitalChoiceSet(state) {
  if (state._digitalChoice) return state._digitalChoice;
  const out = new Set();
  for (const p of state.meta?.digital_params || []) {
    if (p.kind?.type === "choice") out.add(p.id);
  }
  state._digitalChoice = out;
  return out;
}

/// The loaded CRT pack's step grid (upstream `ShaderMeta`).
function shaderMetaFor(state) {
  const id = state.config?.shader?.preset;
  const list = id ? state.shaderParamsMeta?.[id] : null;
  if (!list) return null;
  const out = new Map();
  for (const p of list) out.set(p.name, p);
  return out;
}

/// The animated values at `t` — upstream `Evaluator::{ntsc, glitch,
/// digital, shader}`. Returns `{ ntsc, glitch, digital, shader }` (plain
/// maps of JSON values / shader floats), or null without keys.
export function evaluateTimeline(keys, t, state) {
  if (!keys || !keys.length) return null;
  const sorted = [...keys].sort((a, b) => a.t - b.t);
  const { a, b, u } = segment(sorted, t);
  if (u === 0) {
    return {
      ntsc: { ...a.ntsc },
      glitch: { ...a.glitch },
      digital: { ...a.digital },
      shader: { ...a.shader },
    };
  }

  const interp = ntscInterpMap(state);
  const ntsc = {};
  for (const [name, va] of Object.entries(a.ntsc || {})) {
    const kind = interp.get(name) || "hold";
    const x = num(va);
    const y = num(b.ntsc?.[name]);
    ntsc[name] =
      kind !== "hold" && x != null && y != null
        ? kind === "int"
          ? Math.round(x + (y - x) * u)
          : x + (y - x) * u
        : va;
  }

  const discrete = glitchDiscreteSet(state);
  const glitch = {};
  for (const [id, va] of Object.entries(a.glitch || {})) {
    const x = num(va);
    const y = num(b.glitch?.[id]);
    glitch[id] =
      !discrete.has(id) && x != null && y != null ? x + (y - x) * u : va;
  }

  const choices = digitalChoiceSet(state);
  const digital = {};
  for (const [id, va] of Object.entries(a.digital || {})) {
    if (DIGITAL_STRUCTURE_IDS.has(id)) continue;
    const x = num(va);
    const y = num(b.digital?.[id]);
    digital[id] = !choices.has(id) && x != null && y != null ? x + (y - x) * u : va;
  }

  const shaderMeta = shaderMetaFor(state);
  const shader = {};
  for (const [name, va] of Object.entries(a.shader || {})) {
    const x = num(va);
    const y = num(b.shader?.[name]);
    let v = x != null && y != null ? x + (y - x) * u : x ?? 0;
    const m = shaderMeta?.get(name);
    if (m) {
      if (m.step > 0) {
        v = m.minimum + Math.round((v - m.minimum) / m.step) * m.step;
      }
      v = Math.min(m.maximum, Math.max(m.minimum, v));
    }
    shader[name] = v;
  }

  return { ntsc, glitch, digital, shader };
}

/// Overlay an evaluation onto a render config (upstream `animate`: NTSC
/// replaces its whole map; Glitch/Digital/CRT merge over the base).
export function applyEval(cfg, ev) {
  if (!ev) return cfg;
  if (ev.ntsc) cfg.ntsc = { ...cfg.ntsc, settings: { ...ev.ntsc } };
  if (ev.glitch)
    cfg.glitch = { ...cfg.glitch, values: { ...(cfg.glitch?.values || {}), ...ev.glitch } };
  if (ev.digital)
    cfg.digital = {
      ...cfg.digital,
      values: { ...(cfg.digital?.values || {}), ...ev.digital },
    };
  if (ev.shader)
    cfg.shader = { ...cfg.shader, params: { ...(cfg.shader?.params || {}), ...ev.shader } };
  return cfg;
}
