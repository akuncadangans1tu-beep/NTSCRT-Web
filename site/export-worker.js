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
let shaderManifest = null;

async function ensureSession(width, height) {
  if (!sessionPromise) {
    sessionPromise = NtScrtSession.create_offscreen(width, height);
  }
  return sessionPromise;
}

// The main session loads its CRT pack at boot; a worker session starts with
// no chain, and encode_pipeline hard-errors on "not loaded yet" — without
// this, every CRT export frame would fail over to the main thread and the
// pool would buy nothing. Fetch the same pack bytes (HTTP-cached after the
// main thread's own load) once per worker.
async function ensureCrtPack(session, cfg) {
  const want = cfg?.shader?.enabled ? cfg.shader.preset : null;
  if (!want) return;
  if (session.loaded_shader_id() === want) return;
  if (!shaderManifest) {
    const resp = await fetch(new URL("./assets/shaders/manifest.json", import.meta.url));
    if (!resp.ok) throw new Error(`shader manifest: HTTP ${resp.status}`);
    shaderManifest = await resp.json();
  }
  const entry = (shaderManifest.shaders || []).find((s) => s.id === want && s.status === "ok");
  if (!entry) throw new Error(`CRT shader '${want}' not found in manifest`);
  const resp = await fetch(new URL(entry.file, import.meta.url));
  if (!resp.ok) throw new Error(`CRT pack '${want}': HTTP ${resp.status}`);
  const bytes = new Uint8Array(await resp.arrayBuffer());
  session.load_shader_pack(want, bytes);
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
      await ensureCrtPack(session, JSON.parse(cfgJson));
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
