// Preview effect worker — the ntsc-rs-web architecture applied to our
// preview: the whole NtScrtSession lives here (private OffscreenCanvas,
// WebGPU with WebGL2 + CPU fallback), so slider drags, video frames, CRT
// compiles, and Screen Loop runs never block the main thread. The main
// thread only handles input and paints the returned pixels through the
// existing CPU-mirror present path (renderMirrorFrame → putImageData) —
// the same battle-tested path the swapchain-fallback mode already uses.
//
// Concurrency: every message flows through a strict promise chain — one
// session call at a time, in arrival order. That replaces the
// main-thread session-gate for this path: wasm-bindgen's borrow can
// never be re-entered, side effects (set_source_rgba / resize) always
// land before the render that follows them, and no 8 ms polling is
// needed. Long calls (howl_frame run-up, export_rgba) simply hold the
// chain, exactly like a gate hold does today.
import init, { NtScrtSession } from "./pkg/ntscrt_web.js";

let session = null;
let chain = Promise.resolve();

// render_mirror / export_rgba return JS-owned pixel copies (wasm-bindgen
// Uint8Array::from) — hand exact-length buffers over without a second
// copy. Anything else falls back to a structured clone.
function transferFor(method, value) {
  try {
    let px = null;
    if (method === "render_mirror" && Array.isArray(value)) px = value[3];
    else if (method === "export_rgba" && value) px = value.rgba;
    if (
      px instanceof Uint8Array &&
      px.byteOffset === 0 &&
      px.byteLength === px.buffer.byteLength &&
      px.byteLength > 0
    ) {
      return [px.buffer];
    }
  } catch {
    /* structured clone fallback */
  }
  return [];
}

async function handle(msg) {
  const { id, method, args = [] } = msg || {};
  try {
    if (method === "__init") {
      const [module, width, height] = args;
      await init(module);
      session = await NtScrtSession.create_offscreen(width | 0 || 960, height | 0 || 720);
      postMessage({ id, ok: true, value: null });
      return;
    }
    if (method === "__rebuild") {
      const [width, height] = args;
      // Build first, swap second — the main thread's
      // rebuildSessionAfterGpuFailure keeps the same discipline: a failed
      // create leaves the old session in place so errors stay visible.
      const fresh = await NtScrtSession.create_offscreen(width | 0 || 960, height | 0 || 720);
      session = fresh;
      postMessage({ id, ok: true, value: null });
      return;
    }
    if (!session) throw new Error("preview worker: not initialized");
    const fn = session[method];
    if (typeof fn !== "function") {
      throw new Error(`preview worker: unknown session method '${method}'`);
    }
    const value = await fn.apply(session, args);
    postMessage(
      { id, ok: true, value: value === undefined ? null : value },
      transferFor(method, value),
    );
  } catch (err) {
    postMessage({ id, ok: false, error: String((err && err.stack) || err) });
  }
}

self.onmessage = (ev) => {
  chain = chain.then(() => handle(ev.data)).catch(() => {});
};
