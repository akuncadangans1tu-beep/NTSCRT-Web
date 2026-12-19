/* NTSCRT Web service worker — offline shell.
 *
 * Same effect as ntsc-rs-web's vite-plugin-pwa/Workbox setup (its workbox
 * block precaches every js/css/html/woff2/png/svg/wasm/json file): after
 * one online visit the whole app opens offline. Strategy:
 *
 *  - install:  precache the shell (HTML/JS/CSS/icons/manifest) plus the
 *              build outputs whose names are fixed by the CI build
 *              (wasm pkg + shader manifest) with cache:"reload" so a
 *              stale HTTP cache can't pin an old copy. Individual misses
 *              are tolerated — one 404 must not fail the install.
 *  - fetch:    navigations are network-first (a deploy appears on the
 *              next visit; the cache only takes over when offline);
 *              APP CODE (html/js/css/webmanifest outside pkg/ and
 *              assets/) is network-first too — a fresh index.html must
 *              never point at a stale cached module (that's how the
 *              Webcam button once rendered without its click handler);
 *              everything else (wasm, shader packs, muxers, media) is
 *              stale-while-revalidate — served instantly from cache and
 *              refreshed in the background, so big files become
 *              offline-ready as soon as they are used once. pkg/ glue +
 *              wasm stay together on SWR: they are a version-locked pair
 *              and the wasm should answer from cache on repeat loads.
 *
 * Bump CACHE when this file's own logic changes (asset content updates
 * flow in through revalidation without a bump).
 */
const CACHE = "ntscrt-web-v2";

const SHELL = [
  "./",
  "index.html",
  "app.js",
  "param-ui.js",
  "session-gate.js",
  "export-pool.js",
  "export-worker.js",
  "video.js",
  "timeline.js",
  "sample.js",
  "preview-worker.js",
  "styles.css",
  "manifest.webmanifest",
  "icon-192.png",
  "icon-512.png",
  // Fixed-name build outputs (wasm-bindgen --out-dir site/pkg from
  // ntscrt_web.wasm; pack-shaders.sh manifest) — present by the time the
  // worker installs on a deployed build.
  "pkg/ntscrt_web.js",
  "pkg/ntscrt_web_bg.wasm",
  "assets/shaders/manifest.json",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE)
      .then((cache) =>
        Promise.all(
          SHELL.map((url) =>
            cache
              .add(new Request(url, { cache: "reload" }))
              .catch(() => null),
          ),
        ),
      )
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys.filter((key) => key !== CACHE).map((key) => caches.delete(key)),
        ),
      )
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  let url;
  try {
    url = new URL(req.url);
  } catch {
    return;
  }
  if (url.origin !== self.location.origin) return;

  if (req.mode === "navigate") {
    // Network-first: deploys show up immediately; cache is the offline
    // fallback (directory URL → "./" shell entry).
    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(CACHE).then((cache) => cache.put(req, copy));
          }
          return res;
        })
        .catch(() =>
          caches.match(req).then((hit) => hit || caches.match("./")),
        ),
    );
    return;
  }

  // App code is network-first: deploys must land atomically in the page —
  // no fresh HTML driving a stale cached module. Offline (or network
  // error) falls back to the cache, so the PWA still opens without a
  // connection. pkg/ and assets/ are excluded: the wasm glue + binary are
  // a version-locked pair and big files should answer from cache.
  const isAppCode =
    /\.(m?js|css|html|webmanifest)$/.test(url.pathname) &&
    !url.pathname.includes("/pkg/") &&
    !url.pathname.includes("/assets/");
  if (isAppCode) {
    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(CACHE).then((cache) => cache.put(req, copy));
          }
          return res;
        })
        .catch(() =>
          caches.match(req).then((hit) => hit || Response.error()),
        ),
    );
    return;
  }

  // Stale-while-revalidate for every other same-origin asset.
  event.respondWith(
    caches.open(CACHE).then(async (cache) => {
      const cached = await cache.match(req);
      const refresh = fetch(req)
        .then((res) => {
          if (res && res.ok) cache.put(req, res.clone());
          return res;
        })
        .catch(() => null);
      if (cached) {
        refresh; // background refresh, intentionally not awaited
        return cached;
      }
      const res = await refresh;
      return res || Response.error();
    }),
  );
});
