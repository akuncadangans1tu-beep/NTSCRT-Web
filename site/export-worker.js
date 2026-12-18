// Export effect worker — one of N in the export pool (modeled on
// ntsc-rs-web's effect-worker.worker.ts). Each worker owns its own
// NtScrtSession on a private OffscreenCanvas, so frames render in parallel
// across CPU cores instead of one at a time on the main thread.
//
// The wasm module is compiled ONCE on the main thread (export-pool.js) and
// shared here via postMessage — a structured clone of WebAssembly.Module is
// cheap and skips N redundant fetch+compile round-trips.
import init, { NtScrtSession } from "./pkg/ntscrt_web.js";

let sessionPromise = null;

async function ensureSession(width, height) {
  if (!sessionPromise) {
    sessionPromise = NtScrtSession.create_offscreen(width, height);
  }
  return sessionPromise;
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  const { id, type } = msg;
  try {
    if (type === "init") {
      await init(msg.module);
      postMessage({ id, ok: true });
      return;
    }
    if (type === "frame") {
      const { width, height, rgba, cfgJson } = msg;
      const session = await ensureSession(width, height);
      session.set_source_rgba(width, height, rgba);
      const out = await session.export_rgba(cfgJson, 0);
      const pixels = out.rgba instanceof Uint8Array ? out.rgba : new Uint8Array(out.rgba);
      // Transfer the backing buffer when it is exactly the pixel data;
      // otherwise copy so we never transfer more (or wasm memory!) than the
      // frame itself. export_rgba returns a JS-owned Uint8Array, so this is
      // always safe to detach.
      const exact = pixels.byteOffset === 0 && pixels.byteLength === pixels.buffer.byteLength;
      const buffer = exact ? pixels.buffer : pixels.slice().buffer;
      postMessage(
        { id, ok: true, width: out.width, height: out.height, rgba: pixels },
        [buffer],
      );
      return;
    }
    postMessage({ id, ok: false, error: `unknown message type: ${type}` });
  } catch (err) {
    postMessage({ id, ok: false, error: String((err && err.stack) || err) });
  }
};
