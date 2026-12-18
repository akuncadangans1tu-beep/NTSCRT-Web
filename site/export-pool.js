// Parallel export frame pool — modeled on ntsc-rs-web's EffectWorkerPool
// (https://github.com/ntsc-rs/ntsc-rs-web): one worker per CPU core (capped
// for phone memory), a single compiled WebAssembly.Module shared with every
// worker, one frame in flight per worker, and results matched by id so the
// export loop can consume frames strictly in order.
//
// Each worker owns a NtScrtSession on a private OffscreenCanvas, so NTSCRT
// renders happen truly in parallel, off the main thread.

let poolPromise = null;

/** Cached singleton: compile the wasm once, spawn + init all workers once. */
export function getExportPool() {
  if (!poolPromise) {
    poolPromise = createPool().catch((err) => {
      poolPromise = null; // let the next export retry from scratch
      throw err;
    });
  }
  return poolPromise;
}

async function createPool() {
  if (typeof Worker === "undefined" || typeof OffscreenCanvas === "undefined") {
    throw new Error("module workers / OffscreenCanvas unavailable");
  }
  const resp = await fetch(new URL("./pkg/ntscrt_web_bg.wasm", import.meta.url));
  if (!resp.ok) throw new Error(`wasm fetch failed (${resp.status})`);
  const wasmModule = await WebAssembly.compileStreaming(resp);

  // hardwareConcurrency, capped — and never above the device's memory class:
  // every worker holds its own wasm instance + GPU device, which can push
  // low-RAM phones (2-3 GB) into GPU-process OOM / device-lost.
  // ntsc-rs-web sizes its (GPU-free) effect pool at hardwareConcurrency
  // unconditionally; our workers are heavier, so phones keep the strict
  // memory tiers while 5 GB+ devices get six workers (was four).
  const mem = Number(navigator.deviceMemory) || 4;
  const memCap = mem <= 2 ? 1 : mem <= 4 ? 2 : 6;
  const size = Math.max(1, Math.min(Number(navigator.hardwareConcurrency) || 2, memCap));
  const workers = [];
  const ready = [];
  for (let i = 0; i < size; i++) {
    const worker = new Worker(new URL("./export-worker.js", import.meta.url), {
      type: "module",
    });
    workers.push(worker);
    ready.push(initWorker(worker, wasmModule));
  }
  await Promise.all(ready);
  return new ExportPool(workers);
}

function initWorker(worker, wasmModule) {
  return new Promise((resolve, reject) => {
    const id = 0;
    const onMessage = (ev) => {
      if (!ev.data || ev.data.id !== id) return;
      worker.removeEventListener("message", onMessage);
      if (ev.data.ok) resolve();
      else reject(new Error(ev.data.error || "worker init failed"));
    };
    worker.addEventListener("message", onMessage);
    worker.addEventListener(
      "error",
      (ev) => reject(ev.error || new Error(ev.message || "export worker failed to start")),
      { once: true },
    );
    worker.postMessage({ type: "init", id, module: wasmModule });
  });
}

class ExportPool {
  constructor(workers) {
    this.workers = workers;
    this.idle = workers.slice();
    this.waiters = [];
    this.pending = new Map();
    this.nextId = 1;
    this.broken = null;
    for (const worker of workers) {
      worker.addEventListener("message", (ev) => this.onMessage(worker, ev.data));
      worker.addEventListener("error", (ev) => this.onBroken(worker, ev));
    }
  }

  get size() {
    return this.workers.length;
  }

  acquire() {
    if (this.broken) return Promise.reject(this.broken);
    if (this.workers.length === 0) {
      this.broken = this.broken || new Error("all export workers died");
      return Promise.reject(this.broken);
    }
    if (this.idle.length) return Promise.resolve(this.idle.pop());
    return new Promise((resolve, reject) => this.waiters.push({ resolve, reject }));
  }

  release(worker) {
    if (this.broken || !this.workers.includes(worker)) return; // dead — never recycle
    const next = this.waiters.shift();
    if (next) next.resolve(worker);
    else this.idle.push(worker);
  }

  onMessage(worker, msg) {
    if (!msg || msg.id == null) return;
    const slot = this.pending.get(msg.id);
    if (!slot) return; // late reply after cancel — just recycle the worker
    this.pending.delete(msg.id);
    this.release(worker);
    if (msg.ok) slot.resolve(msg);
    else slot.reject(new Error(msg.error || "export worker failed"));
  }

  onBroken(worker, ev) {
    const err = (ev && (ev.error || ev.message)) || new Error("export worker crashed");
    const failure = err instanceof Error ? err : new Error(String(err));
    // Fail everything still queued on the dead worker.
    for (const [id, slot] of [...this.pending]) {
      if (slot.worker === worker) {
        this.pending.delete(id);
        slot.reject(failure);
      }
    }
    this.workers = this.workers.filter((w) => w !== worker);
    this.idle = this.idle.filter((w) => w !== worker);
    try {
      worker.terminate();
    } catch {
      /* ignore */
    }
    if (this.workers.length === 0) {
      this.broken = failure;
      for (const waiter of this.waiters.splice(0)) waiter.reject(failure);
    }
  }

  /**
   * Render one frame on the next free worker. The rgba buffer is CLONED by
   * structured clone (not transferred) so the caller can still fall back to
   * the main-thread session if this worker dies mid-frame.
   */
  render(frame, cfgJson) {
    const id = this.nextId++;
    return this.acquire().then(
      (worker) =>
        new Promise((resolve, reject) => {
          this.pending.set(id, { resolve, reject, worker });
          try {
            worker.postMessage({
              type: "frame",
              id,
              width: frame.width,
              height: frame.height,
              rgba: frame.rgba,
              cfgJson,
            });
          } catch (err) {
            this.pending.delete(id);
            this.release(worker);
            reject(err);
          }
        }),
    );
  }
}
