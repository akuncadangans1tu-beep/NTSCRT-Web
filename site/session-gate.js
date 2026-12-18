// Serializes JS access to the wasm NtScrtSession.
//
// wasm-bindgen holds the wrapped object's borrow for the ENTIRE lifetime of
// an async method — including across its internal awaits (the mapAsync
// readbacks in render_mirror / export_rgba, Screen Loop camera reads). Any
// other session call in that window throws:
//
//   "recursive use of an object detected which would lead to unsafe aliasing"
//
// This proxy enforces three rules:
//   1. Async methods (render_mirror / export_rgba / howl_frame) are
//      serialized: if a hold is active, the call waits (8 ms polls) until
//      the session is idle, then runs. Deferred sync calls are drained
//      first so the async call sees the latest source/resize state.
//   2. Side-effect-only sync methods (set_source_rgba, resize, …) are
//      deferred until no hold is active; callers ignore their return value.
//   3. Value-returning sync methods pass through untouched — callers that
//      run them from event handlers must check sessionBusy() first
//      (renderNow, ensureShaderLoaded, ntsc_bisect do).

const ASYNC_METHODS = new Set(["render_mirror", "export_rgba", "howl_frame"]);

// Side-effect-only sync methods: callers ignore the return value, so they
// are safe to run a tick later.
const DEFER_METHODS = new Set([
  "set_source_rgba",
  "force_reconfigure",
  "resize",
  "howl_end",
  "reset_digital_state",
]);

let holds = 0;
const pending = [];
let flushScheduled = false;
let onFlush = null;

function flush() {
  flushScheduled = false;
  if (holds > 0) return; // restarted while waiting — retried when it ends
  let ran = false;
  while (pending.length > 0 && holds === 0) {
    const fn = pending.shift();
    ran = true;
    try {
      fn();
    } catch (err) {
      console.warn("deferred session call failed:", err);
    }
  }
  if (pending.length > 0 && !flushScheduled) {
    flushScheduled = true;
    setTimeout(flush, 0);
  }
  // Only notify when deferred work actually ran — notifying on every async
  // completion would make render → complete → flush → render loop forever.
  if (ran && onFlush) {
    try {
      onFlush();
    } catch {
      /* handler errors must not break the gate */
    }
  }
}

function scheduleFlush() {
  if (flushScheduled) return;
  flushScheduled = true;
  setTimeout(flush, 0);
}

function releaseHold() {
  holds--;
  if (holds === 0) scheduleFlush();
}

export function gateSession(raw) {
  return new Proxy(raw, {
    get(target, prop) {
      const value = target[prop];
      if (typeof value !== "function") return value;

      if (ASYNC_METHODS.has(prop)) {
        return (...args) =>
          new Promise((resolve, reject) => {
            const tryRun = () => {
              if (holds > 0) {
                // Another async call owns the borrow — poll until idle.
                setTimeout(tryRun, 8);
                return;
              }
              // Drain deferred sync calls first so this call observes the
              // latest source/resize state (e.g. the frame a queued export
              // is about to render).
              if (pending.length > 0) flush();
              holds++;
              let result;
              try {
                result = value.apply(target, args);
              } catch (err) {
                holds--;
                reject(err);
                return;
              }
              // Registered before the caller's await resumes, so the hold is
              // released first.
              Promise.resolve(result).then(
                (v) => {
                  releaseHold();
                  resolve(v);
                },
                (err) => {
                  releaseHold();
                  reject(err);
                },
              );
            };
            tryRun();
          });
      }

      if (DEFER_METHODS.has(prop)) {
        return (...args) => {
          if (holds > 0) {
            pending.push(() => value.apply(target, args));
            scheduleFlush();
            return undefined;
          }
          return value.apply(target, args);
        };
      }

      return value.bind(target);
    },
  });
}

export function sessionBusy() {
  return holds > 0;
}

/** App registers a callback that runs after deferred calls flush. */
export function setSessionFlushHandler(cb) {
  onFlush = cb;
}
