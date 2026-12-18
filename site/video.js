// Stage 2 video pipeline helper:
// - Native HTML5 <video> decode (MP4/H.264, WebM/VP8/VP9, MOV, etc.)
// - Deterministic seek & offscreen RGBA frame extraction into NtScrtSession
// - Offline frame-by-frame WebCodecs export via vendored MIT `webm-muxer` / `mp4-muxer`
//   with frame-accurate original audio muxing (Opus / AAC) and real-time MediaRecorder fallback.

import {
  ArrayBufferTarget as WebmArrayBufferTarget,
  Muxer as WebmMuxer,
} from "./vendor/webm-muxer.mjs";
import {
  ArrayBufferTarget as Mp4ArrayBufferTarget,
  Muxer as Mp4Muxer,
} from "./vendor/mp4-muxer.mjs";
import { GIFEncoder, applyPalette, quantize } from "./vendor/gifenc.mjs";
import { applyEval } from "./timeline.js";
import { getExportPool } from "./export-pool.js";

export function formatTime(seconds) {
  const s = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  const secs = Math.floor(rem);
  const cs = Math.floor((rem - secs) * 100);
  return `${mins}:${String(secs).padStart(2, "0")}.${String(cs).padStart(2, "0")}`;
}

export function isVideoFile(file) {
  if (!file) return false;
  if (file.type && file.type.startsWith("video/")) return true;
  return /\.(mp4|m4v|webm|mov|mkv|ogv|ogg|avi)$/i.test(file.name || "");
}

export function createFrameGrabber() {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d", { alpha: false, willReadFrequently: true });
  return {
    grab(video, maxEdge = 1280) {
      const vw = video.videoWidth || 0;
      const vh = video.videoHeight || 0;
      if (vw === 0 || vh === 0) return null;
      let w = vw;
      let h = vh;
      if (Math.max(w, h) > maxEdge) {
        const s = maxEdge / Math.max(w, h);
        w = Math.max(2, Math.round((w * s) / 2) * 2);
        h = Math.max(2, Math.round((h * s) / 2) * 2);
      } else {
        w = Math.max(2, w & ~1 || w);
        h = Math.max(2, h & ~1 || h);
      }
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      ctx.drawImage(video, 0, 0, w, h);
      const img = ctx.getImageData(0, 0, w, h);
      return {
        width: w,
        height: h,
        rgba: new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength),
      };
    },
  };
}

/**
 * Load a local video File into a hidden muted/unmuted <video> element and wait
 * until metadata + first frame pixels are ready to draw.
 */
export async function loadVideoElement(file) {
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.src = url;
  video.preload = "auto";
  video.playsInline = true;
  video.muted = false;

  await new Promise((resolve, reject) => {
    let done = false;
    const finish = (err) => {
      if (done) return;
      done = true;
      video.removeEventListener("loadeddata", onOk);
      video.removeEventListener("error", onErr);
      clearTimeout(timer);
      if (err) {
        URL.revokeObjectURL(url);
        reject(err);
      } else {
        resolve();
      }
    };
    const onOk = () => finish(null);
    const onErr = () =>
      finish(new Error(`Browser could not decode "${file.name}". Try H.264 MP4 or VP8/VP9 WebM.`));
    const timer = setTimeout(() => {
      if (video.readyState >= 2) finish(null);
      else finish(new Error(`Timed out loading "${file.name}".`));
    }, 15000);
    video.addEventListener("loadeddata", onOk);
    video.addEventListener("error", onErr);
    video.load();
  });

  if (video.videoWidth === 0 || video.videoHeight === 0) {
    URL.revokeObjectURL(url);
    throw new Error(`"${file.name}" has no decodable video track.`);
  }

  return {
    video,
    url,
    file,
    name: file.name,
    width: video.videoWidth,
    height: video.videoHeight,
    duration: Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0,
  };
}

export async function seekVideo(video, targetTime, timeoutMs = 4000) {
  const dur = Number.isFinite(video.duration) ? video.duration : targetTime;
  const clamped = Math.max(0, Math.min(dur > 0 ? Math.max(0, dur - 0.001) : 0, targetTime));
  if (Math.abs(video.currentTime - clamped) < 0.0008 && video.readyState >= 2) {
    return;
  }
  await new Promise((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      video.removeEventListener("seeked", finish);
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(finish, timeoutMs);
    video.addEventListener("seeked", finish, { once: true });
    video.currentTime = clamped;
  });
}

function pickVideoBitrate(width, height, fps) {
  return Math.round(Math.max(800_000, Math.min(16_000_000, width * height * fps * 0.16)));
}

// Smallest even-dimension box of the given ratio that CONTAINS the native
// render (no upscaling — content is letterboxed in with black bars),
// scaled down together (ratio preserved) only if it would exceed the
// encoder / texture budget.
function ratioBoxDims(srcW, srcH, ratio) {
  const k = Math.max(srcW / ratio.w, srcH / ratio.h);
  let w = Math.max(2, Math.ceil((k * ratio.w) / 2) * 2);
  let h = Math.max(2, Math.ceil((w * ratio.h) / ratio.w / 2) * 2);
  const maxPixels = 4096 * 4096;
  if (w * h > maxPixels) {
    const s = Math.sqrt(maxPixels / (w * h));
    w = Math.max(2, Math.floor((w * s) / 2) * 2);
    h = Math.max(2, Math.floor((h * s) / 2) * 2);
  }
  return { w, h };
}

// Letterbox `srcCanvas` (raw rendered frame) centered into `ctx`'s box
// with black bars — the shared aspect-ratio compositor for all exporters.
function letterboxInto(ctx, srcCanvas, boxW, boxH) {
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, boxW, boxH);
  const s = Math.min(boxW / srcCanvas.width, boxH / srcCanvas.height);
  const dw = Math.max(1, Math.round(srcCanvas.width * s));
  const dh = Math.max(1, Math.round(srcCanvas.height * s));
  ctx.drawImage(srcCanvas, Math.round((boxW - dw) / 2), Math.round((boxH - dh) / 2), dw, dh);
}

export async function probeVideoExportSupport(width = 640, height = 480, fps = 30) {
  const ew = Math.max(2, width & ~1);
  const eh = Math.max(2, height & ~1);
  const bitrate = pickVideoBitrate(ew, eh, fps);
  const result = {
    hasWebCodecs: typeof window.VideoEncoder === "function" && typeof window.VideoFrame === "function",
    webmCodec: null,
    webmMuxerCodec: null,
    mp4Codec: null,
    webmAudio: false,
    mp4Audio: false,
  };
  if (!result.hasWebCodecs) return result;

  for (const [codec, muxCodec] of [
    ["vp09.00.10.08", "V_VP9"],
    ["vp8", "V_VP8"],
  ]) {
    try {
      const s = await VideoEncoder.isConfigSupported({
        codec,
        width: ew,
        height: eh,
        bitrate,
        framerate: fps,
      });
      if (s.supported) {
        result.webmCodec = codec;
        result.webmMuxerCodec = muxCodec;
        break;
      }
    } catch {
      // ignore unsupported codec string
    }
  }

  for (const codec of ["avc1.4d002a", "avc1.42001f", "avc1.42E01E"]) {
    try {
      const s = await VideoEncoder.isConfigSupported({
        codec,
        width: ew,
        height: eh,
        bitrate,
        framerate: fps,
      });
      if (s.supported) {
        result.mp4Codec = codec;
        break;
      }
    } catch {
      // ignore
    }
  }

  if (typeof window.AudioEncoder === "function" && typeof window.AudioData === "function") {
    try {
      const opus = await AudioEncoder.isConfigSupported({
        codec: "opus",
        sampleRate: 48000,
        numberOfChannels: 2,
        bitrate: 128_000,
      });
      result.webmAudio = Boolean(opus.supported);
    } catch {
      result.webmAudio = false;
    }
    try {
      const aac = await AudioEncoder.isConfigSupported({
        codec: "mp4a.40.2",
        sampleRate: 48000,
        numberOfChannels: 2,
        bitrate: 128_000,
      });
      result.mp4Audio = Boolean(aac.supported);
    } catch {
      result.mp4Audio = false;
    }
  }

  return result;
}

/**
 * Race a promise against an AbortSignal and an optional hard timeout.
 * Used so a wedged browser encoder / dead GPU readback / giant audio decode
 * can never strand the export dialog: Cancel always wins, and a timeout turns
 * a silent hang into a visible error. The underlying promise keeps running
 * (its rejection stays handled — no unhandledrejection).
 */
function raceAbort(promise, signal, timeoutMs = 0) {
  if (!signal && !(timeoutMs > 0)) return promise;
  return new Promise((resolve, reject) => {
    let done = false;
    let timer = null;
    const onAbort = () => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      reject(new DOMException("Export cancelled", "AbortError"));
    };
    const settle = (fn, v) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      if (signal) signal.removeEventListener("abort", onAbort);
      fn(v);
    };
    if (signal) {
      if (signal.aborted) {
        onAbort();
      } else {
        signal.addEventListener("abort", onAbort, { once: true });
      }
    }
    if (timeoutMs > 0 && !done) {
      timer = setTimeout(() => {
        if (done) return;
        done = true;
        if (signal) signal.removeEventListener("abort", onAbort);
        reject(
          new Error(
            `Export step timed out after ${Math.round(timeoutMs / 1000)}s (browser encoder or readback stopped responding).`,
          ),
        );
      }, timeoutMs);
    }
    // ALWAYS attach handlers — even when we already rejected above — so the
    // underlying promise's later rejection stays handled.
    Promise.resolve(promise).then(
      (v) => settle(resolve, v),
      (e) => settle(reject, e),
    );
  });
}

async function decodeAndSliceAudio(file, inTime, outTime, targetRate = 48000) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return null;
  const ctx = new AudioCtx();
  try {
    const arr = await file.arrayBuffer();
    const decoded = await ctx.decodeAudioData(arr);
    const clipStart = Math.max(0, Math.min(decoded.duration, inTime));
    const clipEnd = Math.max(clipStart, Math.min(decoded.duration, outTime));
    const clipDur = clipEnd - clipStart;
    if (clipDur <= 0.02 || decoded.numberOfChannels === 0) return null;

    const channels = Math.min(2, decoded.numberOfChannels);
    const outFrames = Math.max(1, Math.ceil(clipDur * targetRate));
    if (decoded.sampleRate === targetRate && channels === decoded.numberOfChannels) {
      const startSample = Math.floor(clipStart * decoded.sampleRate);
      const endSample = Math.min(decoded.length, startSample + outFrames);
      const len = Math.max(0, endSample - startSample);
      if (len === 0) return null;
      const planes = [];
      for (let ch = 0; ch < channels; ch++) {
        planes.push(decoded.getChannelData(ch).slice(startSample, endSample));
      }
      return { sampleRate: targetRate, numberOfChannels: channels, length: len, planes };
    }

    const offline = new OfflineAudioContext(channels, outFrames, targetRate);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0, clipStart, clipDur);
    const rendered = await offline.startRendering();
    const planes = [];
    for (let ch = 0; ch < channels; ch++) {
      planes.push(rendered.getChannelData(ch).slice());
    }
    return { sampleRate: targetRate, numberOfChannels: channels, length: rendered.length, planes };
  } catch {
    return null;
  } finally {
    await ctx.close().catch(() => {});
  }
}

async function encodeAudioIntoMuxer(audioClip, codec, muxer, signal) {
  const { sampleRate, numberOfChannels, length, planes } = audioClip;
  let encodeError = null;
  const encoder = new AudioEncoder({
    output: (chunk, meta) => muxer.addAudioChunk(chunk, meta),
    error: (err) => { encodeError = err; },
  });
  encoder.configure({
    codec,
    sampleRate,
    numberOfChannels,
    bitrate: 128_000,
  });

  const block = 1024;
  for (let offset = 0; offset < length; offset += block) {
    if (signal?.aborted) {
      encoder.close();
      throw new DOMException("Export cancelled", "AbortError");
    }
    if (encodeError) throw encodeError;
    const frames = Math.min(block, length - offset);
    const planar = new Float32Array(frames * numberOfChannels);
    for (let ch = 0; ch < numberOfChannels; ch++) {
      planar.set(planes[ch].subarray(offset, offset + frames), ch * frames);
    }
    const data = new AudioData({
      format: "f32-planar",
      sampleRate,
      numberOfFrames: frames,
      numberOfChannels,
      timestamp: Math.round((offset / sampleRate) * 1_000_000),
      data: planar,
    });
    encoder.encode(data);
    data.close();
    if (encoder.encodeQueueSize > 16) {
      await new Promise((r) => setTimeout(r, 0));
    }
  }
  try {
    await raceAbort(encoder.flush(), signal, 60_000);
  } finally {
    try {
      encoder.close();
    } catch {
      /* already closed */
    }
  }
  if (encodeError) throw encodeError;
}

/**
 * Pooled per-frame renderer for the offline exporters: spreads NTSCRT work
 * across a worker pool (ntsc-rs-web-style — one NtScrtSession per CPU core
 * on a private OffscreenCanvas) when available, otherwise runs the exact
 * main-thread path on the preview session. Worker failures fall back to the
 * main-thread session per frame (the rgba buffer is cloned, not transferred,
 * so it survives a dead worker).
 */
async function createFrameProcessor({ session, signal }) {
  const direct = async (frame, cfgJson) => {
    session.set_source_rgba(frame.width, frame.height, frame.rgba);
    return await session.export_rgba(cfgJson, 0);
  };
  let pool = null;
  try {
    pool = await getExportPool();
  } catch {
    pool = null;
  }
  if (!pool || pool.size < 1) {
    return {
      poolSize: 1,
      process: (frame, cfgJson) => raceAbort(direct(frame, cfgJson), signal),
    };
  }
  return {
    poolSize: pool.size,
    process: async (frame, cfgJson) => {
      try {
        return await pool.render(frame, cfgJson);
      } catch (err) {
        if (signal?.aborted) throw err;
        return await direct(frame, cfgJson);
      }
    },
  };
}

/**
 * Ordered render window shared by both offline exporters: launches grab+config
 * jobs for frames 0..N (the seek chain stays strictly ordered on the single
 * video element; rendering spreads across the worker pool) and hands results
 * back strictly in frame order for the encoder. Job failures are latched and
 * rethrown by fill()/take() — never as unhandled rejections.
 */
function createOrderedRenderer({
  seekGrab,
  totalFrames,
  fps,
  renderConfigBase,
  configAt,
  processor,
  signal,
}) {
  const inflight = new Map();
  let grabChain = Promise.resolve();
  let grabIdx = 0;
  let failure = null;
  const launch = (idx) => {
    // The chain covers ONLY seek+grab (one video element — seeks must stay
    // serial and ordered). Rendering runs outside the chain so frame i's
    // worker job overlaps grab i+1 AND the other workers' jobs.
    const grabbed = grabChain.then(async () => {
      if (signal?.aborted) throw new DOMException("Export cancelled", "AbortError");
      if (failure) throw failure;
      return await seekGrab(idx);
    });
    grabChain = grabbed.then(
      () => {},
      () => {},
    );
    const job = grabbed.then(async (cur) => {
      if (!cur.frame) throw new Error(`Failed reading frame ${idx + 1} from video.`);
      const normT = totalFrames > 1 ? idx / (totalFrames - 1) : 0;
      const frameCfg = applyEval(
        {
          ...renderConfigBase,
          frame: Math.round(cur.tt * fps),
          compare_split: -1,
          glitch: {
            ...renderConfigBase.glitch,
            time: cur.tt,
          },
        },
        configAt ? configAt(normT) : null,
      );
      return await raceAbort(processor.process(cur.frame, JSON.stringify(frameCfg)), signal);
    });
    job.catch((err) => {
      failure = failure || err;
    });
    return job;
  };
  return {
    fill(windowSize) {
      while (inflight.size < windowSize && grabIdx < totalFrames && !failure) {
        const idx = grabIdx++;
        inflight.set(idx, launch(idx));
      }
    },
    async take(idx) {
      if (failure) throw failure;
      const out = await inflight.get(idx);
      inflight.delete(idx);
      return out;
    },
  };
}

/**
 * Deterministic offline frame-by-frame export through the real NtScrtSession.
 * Every single frame is seeked, extracted, processed through NTSCRT, and encoded
 * at exact constant FPS — zero dropped frames even on CPU compatibility mode.
 */
export async function exportVideoOffline({
  videoMeta,
  format,
  fps,
  inTime,
  outTime,
  ratio = null,
  previewMaxEdge,
  keepAudio,
  renderConfigBase,
  configAt,
  session,
  onProgress,
  signal,
}) {
  const duration = Math.max(0.05, outTime - inTime);
  const totalFrames = Math.max(1, Math.round(duration * fps));
  const grabber = createFrameGrabber();
  const prevTime = videoMeta.video.currentTime;
  const prevMuted = videoMeta.video.muted;
  videoMeta.video.pause();
  videoMeta.video.muted = true;

  const paintCanvas = document.createElement("canvas");
  const paintCtx = paintCanvas.getContext("2d");
  // Raw per-frame pixels land here first when an aspect-ratio box is active
  // (paintCanvas then holds the letterboxed output box instead).
  const frameCanvas = document.createElement("canvas");
  const frameCtx = frameCanvas.getContext("2d");

  let encoder = null;
  let muxer = null;
  let target = null;
  let audioIncluded = false;
  let audioNote = null;
  let videoEncodeErr = null;
  let encodedWidth = 0;
  let encodedHeight = 0;
  let chosenCodec = "";

  const startMs = performance.now();
  // Kick off worker-pool startup (wasm compile + worker/session init) NOW so
  // it overlaps the audio decode below; awaited just before the frame loop.
  const processorP = createFrameProcessor({ session, signal });

  try {
    // Decode audio up front (only if requested & supported).
    let audioClip = null;
    if (keepAudio && typeof window.AudioEncoder === "function" && typeof window.AudioData === "function") {
      // The whole source file lands in JS memory for decodeAudioData, then
      // again as PCM — on a modest laptop a big file can exhaust memory and
      // freeze the machine. Skip audio above this size with a clear note.
      const MAX_AUDIO_SRC = 512 * 1024 * 1024;
      if (videoMeta.file.size > MAX_AUDIO_SRC) {
        audioNote = `Source is ${Math.round(videoMeta.file.size / (1024 * 1024))} MB — audio skipped to keep memory safe (video only).`;
      } else {
        onProgress?.({ phase: "audio", frame: 0, totalFrames, pct: 0, etaSec: null });
        audioClip = await raceAbort(
          decodeAndSliceAudio(videoMeta.file, inTime, outTime, 48000),
          signal,
        );
        if (!audioClip) audioNote = "No decodable audio track found (exported video only).";
      }
    }

    const keyframeEvery = Math.max(1, Math.round(fps * 2));
    let lastYieldMs = performance.now();

    // Parallel render window (ntsc-rs-web-style): seek+grab of frames
    // i+1..i+N overlaps rendering on the worker pool — seeks stay strictly
    // ordered on one chain (a single video element), results are consumed
    // strictly in frame order for the encoder.
    const seekGrab = async (idx) => {
      const tt = inTime + idx / fps;
      try {
        await seekVideo(videoMeta.video, tt);
        return { tt, frame: grabber.grab(videoMeta.video, previewMaxEdge) };
      } catch {
        return { tt, frame: null };
      }
    };
    const processor = await processorP;
    const windowSize = processor.poolSize + 1;
    const renderer = createOrderedRenderer({
      seekGrab,
      totalFrames,
      fps,
      renderConfigBase,
      configAt,
      processor,
      signal,
    });

    for (let i = 0; i < totalFrames; i++) {
      if (signal?.aborted) throw new DOMException("Export cancelled", "AbortError");
      if (videoEncodeErr) throw videoEncodeErr;

      renderer.fill(windowSize);
      const out = await renderer.take(i);

      // Lazily configure muxer + encoder from the real first processed frame size (even dims required).
      if (!encoder) {
        encodedWidth = Math.max(2, out.width & ~1);
        encodedHeight = Math.max(2, out.height & ~1);
        if (ratio) {
          // Smallest box of the chosen ratio containing the native render
          // (no upscale); frames are letterboxed into it below.
          const box = ratioBoxDims(out.width, out.height, ratio);
          encodedWidth = box.w;
          encodedHeight = box.h;
        }
        paintCanvas.width = encodedWidth;
        paintCanvas.height = encodedHeight;

        const support = await probeVideoExportSupport(encodedWidth, encodedHeight, fps);
        if (!support.hasWebCodecs) {
          throw new Error("WebCodecs VideoEncoder is not available in this browser.");
        }

        const wantMp4 = format === "mp4" && Boolean(support.mp4Codec);
        const bitrate = pickVideoBitrate(encodedWidth, encodedHeight, fps);
        let audioCodecEnc = null;
        let audioMuxTrack = undefined;

        if (audioClip) {
          const candidateAudioCodec = wantMp4 ? "mp4a.40.2" : "opus";
          let audioOk = false;
          try {
            const sup = await AudioEncoder.isConfigSupported({
              codec: candidateAudioCodec,
              sampleRate: audioClip.sampleRate,
              numberOfChannels: audioClip.numberOfChannels,
              bitrate: 128_000,
            });
            audioOk = Boolean(sup.supported);
          } catch {
            audioOk = false;
          }
          if (audioOk) {
            audioCodecEnc = candidateAudioCodec;
            audioMuxTrack = wantMp4
              ? {
                  codec: "aac",
                  numberOfChannels: audioClip.numberOfChannels,
                  sampleRate: audioClip.sampleRate,
                }
              : {
                  codec: "A_OPUS",
                  numberOfChannels: audioClip.numberOfChannels,
                  sampleRate: audioClip.sampleRate,
                };
          } else {
            audioNote = wantMp4
              ? "AAC audio encoder unavailable for this channel layout (exported video only)."
              : "Opus audio encoder unavailable for this channel layout (exported video only).";
          }
        }

        if (wantMp4) {
          chosenCodec = support.mp4Codec;
          target = new Mp4ArrayBufferTarget();
          // mp4-muxer requires video.frameRate to be a positive integer (used as MP4 timescale).
          // Omit it for fractional rates like 29.97 so mp4-muxer uses timescale=57600 cleanly.
          const mp4Video = {
            codec: "avc",
            width: encodedWidth,
            height: encodedHeight,
          };
          if (Number.isInteger(fps) && fps > 0) {
            mp4Video.frameRate = fps;
          }
          muxer = new Mp4Muxer({
            target,
            video: mp4Video,
            audio: audioMuxTrack,
            fastStart: "in-memory",
            firstTimestampBehavior: "offset",
          });
        } else {
          if (!support.webmCodec) {
            throw new Error("Neither VP9, VP8, nor H.264 VideoEncoder is supported in this browser.");
          }
          chosenCodec = support.webmCodec;
          target = new WebmArrayBufferTarget();
          muxer = new WebmMuxer({
            target,
            video: {
              codec: support.webmMuxerCodec,
              width: encodedWidth,
              height: encodedHeight,
              frameRate: fps,
            },
            audio: audioMuxTrack,
          });
        }

        encoder = new VideoEncoder({
          output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
          error: (err) => { videoEncodeErr = err; },
        });
        encoder.configure({
          codec: chosenCodec,
          width: encodedWidth,
          height: encodedHeight,
          bitrate,
          framerate: fps,
          latencyMode: "quality",
        });

        audioIncluded = Boolean(audioCodecEnc);
        encoder._ntscrtAudioCodec = audioCodecEnc;
        encoder._ntscrtFormat = wantMp4 ? "mp4" : "webm";
      }

      const rgbaClamped = new Uint8ClampedArray(out.rgba.buffer, out.rgba.byteOffset, out.rgba.byteLength);

      const tsUs = Math.round((i * 1_000_000) / fps);
      const durUs = Math.max(1, Math.round(((i + 1) * 1_000_000) / fps) - tsUs);
      // Fast path: hand the raw RGBA straight to VideoFrame — skips the 2D
      // canvas putImageData round-trip. Falls back to the canvas path when
      // dimensions are odd (encoders want even) or the constructor rejects.
      let vf = null;
      if (!ratio && out.width === encodedWidth && out.height === encodedHeight) {
        try {
          vf = new VideoFrame(rgbaClamped, {
            format: "RGBA",
            codedWidth: out.width,
            codedHeight: out.height,
            timestamp: tsUs,
            duration: durUs,
          });
        } catch {
          vf = null;
        }
      }
      if (!vf) {
        // Raw frame → temp canvas, then scale/letterbox into the output box
        // (drawImage scales — a putImageData into a differently-sized canvas
        // would clip instead).
        if (frameCanvas.width !== out.width || frameCanvas.height !== out.height) {
          frameCanvas.width = out.width;
          frameCanvas.height = out.height;
        }
        frameCtx.putImageData(new ImageData(rgbaClamped, out.width, out.height), 0, 0);
        if (ratio) {
          letterboxInto(paintCtx, frameCanvas, encodedWidth, encodedHeight);
        } else {
          paintCtx.drawImage(frameCanvas, 0, 0, encodedWidth, encodedHeight);
        }
        vf = new VideoFrame(paintCanvas, {
          timestamp: tsUs,
          duration: durUs,
        });
      }
      encoder.encode(vf, { keyFrame: i % keyframeEvery === 0 });
      vf.close();

      while (encoder.encodeQueueSize > 6) {
        // A dead encoder never drains its queue — bail instead of spinning the
        // main thread forever (page-wide freeze).
        if (videoEncodeErr) throw videoEncodeErr;
        await new Promise((r) => setTimeout(r, 8));
        if (signal?.aborted) throw new DOMException("Export cancelled", "AbortError");
      }

      const elapsed = (performance.now() - startMs) / 1000;
      const done = i + 1;
      const rate = elapsed / done;
      const etaSec = done < totalFrames ? rate * (totalFrames - done) : 0;
      onProgress?.({
        phase: "video",
        frame: done,
        totalFrames,
        pct: Math.round((done / totalFrames) * 100),
        etaSec,
      });

      // Yield periodically (~40 Hz) so progress bar updates and Cancel responds
      // without paying Chromium's >=4ms clamped setTimeout penalty on every fast frame.
      const nowYield = performance.now();
      if (nowYield - lastYieldMs >= 25) {
        lastYieldMs = nowYield;
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    if (videoEncodeErr) throw videoEncodeErr;
    onProgress?.({ phase: "muxing", frame: totalFrames, totalFrames, pct: 100, etaSec: 0 });
    // Raced against Cancel + a hard timeout: a wedged browser encoder must
    // surface as an error instead of stranding the dialog at "Finalizing".
    await raceAbort(encoder.flush(), signal, 120_000);

    if (audioIncluded && audioClip && encoder._ntscrtAudioCodec) {
      await raceAbort(
        encodeAudioIntoMuxer(audioClip, encoder._ntscrtAudioCodec, muxer, signal),
        signal,
      );
    }

    const outFmt = encoder._ntscrtFormat || "webm";
    encoder.close();
    encoder = null;

    muxer.finalize();
    const mime = outFmt === "mp4" ? "video/mp4" : "video/webm";
    const blob = new Blob([target.buffer], { type: mime });
    return {
      blob,
      ext: outFmt,
      width: encodedWidth,
      height: encodedHeight,
      frames: totalFrames,
      fps,
      codec: chosenCodec,
      audioIncluded,
      audioNote,
    };
  } finally {
    if (encoder) {
      try {
        encoder.close();
      } catch {
        // ignore
      }
    }
    videoMeta.video.muted = prevMuted;
    await seekVideo(videoMeta.video, prevTime);
  }
}

/**
 * Offline animated-GIF export: the same seek/grab/render loop as the WebCodecs
 * path, but every frame is quantized (vendored MIT gifenc, per-frame local
 * palette) into a looping GIF89a. Needs no WebCodecs, carries no audio.
 */
export async function exportGifOffline({
  videoMeta,
  fps,
  inTime,
  outTime,
  ratio = null,
  previewMaxEdge,
  renderConfigBase,
  configAt,
  session,
  onProgress,
  signal,
}) {
  const duration = Math.max(0.05, outTime - inTime);
  const totalFrames = Math.max(1, Math.round(duration * fps));
  const grabber = createFrameGrabber();
  const prevTime = videoMeta.video.currentTime;
  const prevMuted = videoMeta.video.muted;
  videoMeta.video.pause();
  videoMeta.video.muted = true;

  const gif = GIFEncoder();
  const delayMs = 1000 / fps;
  // Letterbox canvases for aspect-ratio output: raw frame → box → gifenc.
  const frameCanvas = document.createElement("canvas");
  const frameCtx = frameCanvas.getContext("2d");
  const boxCanvas = document.createElement("canvas");
  const boxCtx = boxCanvas.getContext("2d", { willReadFrequently: true });
  let encodedWidth = 0;
  let encodedHeight = 0;
  const startMs = performance.now();
  let lastYieldMs = performance.now();

  // Palette reuse: quantize (the GIF loop's biggest CPU cost) only on the
  // first frame, a sampled scene-change signal, or a periodic safety pass —
  // applyPalette builds its LUT cheaply from the retained palette.
  let palette = null;
  let paletteSample = null;
  const sampleOf = (px) => {
    const n = px.length >>> 2;
    const step = Math.max(1, Math.floor(n / 1500));
    const out = new Uint8Array(Math.ceil(n / step) * 3);
    let k = 0;
    for (let p = 0; p < n; p += step) {
      const o = p << 2;
      out[k++] = px[o];
      out[k++] = px[o + 1];
      out[k++] = px[o + 2];
    }
    return out;
  };
  const sampleDrift = (px, ref) => {
    if (!ref) return 255;
    const n = px.length >>> 2;
    const step = Math.max(1, Math.floor(n / 1500));
    let sum = 0;
    let cnt = 0;
    let k = 0;
    for (let p = 0; p < n; p += step) {
      const o = p << 2;
      sum +=
        Math.abs(px[o] - ref[k]) +
        Math.abs(px[o + 1] - ref[k + 1]) +
        Math.abs(px[o + 2] - ref[k + 2]);
      k += 3;
      cnt++;
    }
    return cnt ? sum / (cnt * 3) : 0;
  };

  // Parallel render window (see exportVideoOffline): ordered seek chain on
  // one video element, rendering spread across the worker pool, results
  // consumed strictly in frame order for the GIF writer.
  const seekGrab = async (idx) => {
    const tt = inTime + idx / fps;
    try {
      await seekVideo(videoMeta.video, tt);
      return { tt, frame: grabber.grab(videoMeta.video, previewMaxEdge) };
    } catch {
      return { tt, frame: null };
    }
  };
  const processor = await createFrameProcessor({ session, signal });
  const windowSize = processor.poolSize + 1;
  const renderer = createOrderedRenderer({
    seekGrab,
    totalFrames,
    fps,
    renderConfigBase,
    configAt,
    processor,
    signal,
  });

  try {
    for (let i = 0; i < totalFrames; i++) {
      if (signal?.aborted) throw new DOMException("Export cancelled", "AbortError");

      renderer.fill(windowSize);
      const out = await renderer.take(i);
      encodedWidth = out.width;
      encodedHeight = out.height;
      if (ratio) {
        const box = ratioBoxDims(out.width, out.height, ratio);
        encodedWidth = box.w;
        encodedHeight = box.h;
        if (boxCanvas.width !== encodedWidth || boxCanvas.height !== encodedHeight) {
          boxCanvas.width = encodedWidth;
          boxCanvas.height = encodedHeight;
        }
      }

      // export_rgba returns a JS-owned Uint8Array (byteOffset 0, exact-length
      // buffer) — required by gifenc, which rebuilds typed views over
      // input.buffer without honoring byteOffset.
      const raw = out.rgba instanceof Uint8Array ? out.rgba : new Uint8Array(out.rgba);
      let pixels;
      if (ratio) {
        // Letterbox into the ratio box; gifenc indexes the composited pixels.
        if (frameCanvas.width !== out.width || frameCanvas.height !== out.height) {
          frameCanvas.width = out.width;
          frameCanvas.height = out.height;
        }
        frameCtx.putImageData(
          new ImageData(new Uint8ClampedArray(raw.buffer, raw.byteOffset, raw.byteLength), out.width, out.height),
          0,
          0,
        );
        letterboxInto(boxCtx, frameCanvas, encodedWidth, encodedHeight);
        const boxImg = boxCtx.getImageData(0, 0, encodedWidth, encodedHeight);
        pixels = new Uint8Array(boxImg.data.buffer, boxImg.data.byteOffset, boxImg.data.byteLength);
      } else {
        pixels = raw;
      }
      // Refresh the palette on scene change (sampled drift), every 15 frames
      // as a safety net, or when absent — otherwise reuse it (grain alone
      // averages ~20 mean-abs-diff; real cuts spike well past 40).
      if (!palette || i % 15 === 0 || sampleDrift(pixels, paletteSample) > 40) {
        palette = quantize(pixels, 256, { format: "rgb565" });
        paletteSample = sampleOf(pixels);
      }
      const index = applyPalette(pixels, palette, "rgb565");
      gif.writeFrame(index, encodedWidth, encodedHeight, { palette, delay: delayMs });

      const elapsed = (performance.now() - startMs) / 1000;
      const done = i + 1;
      const rate = elapsed / done;
      const etaSec = done < totalFrames ? rate * (totalFrames - done) : 0;
      onProgress?.({
        phase: "video",
        frame: done,
        totalFrames,
        pct: Math.round((done / totalFrames) * 100),
        etaSec,
      });

      const nowYield = performance.now();
      if (nowYield - lastYieldMs >= 25) {
        lastYieldMs = nowYield;
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    onProgress?.({ phase: "muxing", frame: totalFrames, totalFrames, pct: 100, etaSec: 0 });
    gif.finish();
    const blob = new Blob([gif.bytes()], { type: "image/gif" });
    return {
      blob,
      ext: "gif",
      width: encodedWidth,
      height: encodedHeight,
      frames: totalFrames,
      fps,
      codec: "gif",
      audioIncluded: false,
      audioNote: "GIF has no audio",
    };
  } finally {
    videoMeta.video.muted = prevMuted;
    await seekVideo(videoMeta.video, prevTime);
  }
}

/**
 * Fallback for browsers without WebCodecs (records the live preview canvas in real time).
 */
export async function exportVideoMediaRecorder({
  videoMeta,
  canvas,
  fps,
  inTime,
  outTime,
  ratio = null,
  renderAtTime,
  onProgress,
  signal,
}) {
  if (typeof MediaRecorder === "undefined" || typeof canvas.captureStream !== "function") {
    throw new Error("This browser supports neither WebCodecs nor MediaRecorder video export.");
  }
  const mime = [
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
    "video/mp4",
  ].find((m) => MediaRecorder.isTypeSupported?.(m)) || "";

  // Honor the Output Width select (the WebCodecs path scales export_rgba to
  // the exact chosen width; this fallback must match). Record an aspect-scaled
  // output canvas instead of the preview canvas whenever a width is chosen.
  let outCanvas = canvas;
  let blitToOut = null;
  if (ratio && canvas.width > 0 && canvas.height > 0) {
    // Smallest ratio box containing the preview frame (no upscale).
    const box = ratioBoxDims(canvas.width, canvas.height, ratio);
    const boxCanvas = document.createElement("canvas");
    boxCanvas.width = box.w;
    boxCanvas.height = box.h;
    const boxCtx = boxCanvas.getContext("2d");
    boxCtx.imageSmoothingEnabled = true;
    boxCtx.imageSmoothingQuality = "high";
    outCanvas = boxCanvas;
    blitToOut = () => letterboxInto(boxCtx, canvas, box.w, box.h);
  }
  const renderFrame = async (t) => {
    await renderAtTime(t);
    if (blitToOut) blitToOut();
  };

  const stream = outCanvas.captureStream(fps);
  const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
  const chunks = [];
  rec.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) chunks.push(ev.data);
  };
  const stopped = new Promise((resolve) => { rec.onstop = resolve; });

  const prevTime = videoMeta.video.currentTime;
  videoMeta.video.pause();
  await seekVideo(videoMeta.video, inTime);
  await renderFrame(inTime);

  const duration = Math.max(0.1, outTime - inTime);
  const start = performance.now();
  rec.start(250);
  try {
    while (true) {
      if (signal?.aborted) throw new DOMException("Export cancelled", "AbortError");
      const elapsed = (performance.now() - start) / 1000;
      const t = inTime + elapsed;
      if (t >= outTime) break;
      await seekVideo(videoMeta.video, t);
      await renderFrame(t);
      onProgress?.({
        phase: "video",
        frame: Math.round(elapsed * fps),
        totalFrames: Math.round(duration * fps),
        pct: Math.min(99, Math.round((elapsed / duration) * 100)),
        etaSec: Math.max(0, duration - elapsed),
      });
      await new Promise((r) => setTimeout(r, 10));
    }
  } finally {
    if (rec.state !== "inactive") rec.stop();
    await stopped;
    stream.getTracks().forEach((tr) => tr.stop());
    await seekVideo(videoMeta.video, prevTime);
  }

  const outMime = rec.mimeType || mime || "video/webm";
  const ext = outMime.includes("mp4") ? "mp4" : "webm";
  return {
    blob: new Blob(chunks, { type: outMime }),
    ext,
    width: outCanvas.width,
    height: outCanvas.height,
    frames: Math.round(duration * fps),
    fps,
    codec: outMime,
    audioIncluded: false,
    audioNote: "Exported with MediaRecorder fallback (no WebCodecs, video only).",
  };
}
