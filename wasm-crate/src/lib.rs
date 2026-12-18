//! `wasm-bindgen` entry points for the full Stage 1 finnmckenty/NTSCRT web app.

mod cpu_compute;
mod engine;
pub mod howl;
mod meta;

use engine::{RenderConfig, WebEngine};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// Returns real control metadata extracted directly from NTSCRT's Rust crates
/// (`ntsc_ui`, `ntscrt-codec`, `glitch/params`, `crop`, `CRT_SHADERS`).
#[wasm_bindgen]
pub fn get_metadata_json() -> Result<String, JsValue> {
    serde_json::to_string(&meta::build_metadata()).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub struct NtScrtSession {
    engine: WebEngine,
}

#[wasm_bindgen]
impl NtScrtSession {
    /// Initialize WebGPU (with automatic WebGL2 + CPU-WASM fallback for older GPUs
    /// such as Intel HD Graphics 3000) on the target `<canvas>` element.
    pub async fn create(canvas_id: String) -> Result<NtScrtSession, JsValue> {
        let engine = WebEngine::init(&canvas_id)
            .await
            .map_err(|e| JsValue::from_str(&format!("{e:#}")))?;
        Ok(NtScrtSession { engine })
    }

    /// Document-free session factory for export workers: builds a private
    /// `OffscreenCanvas` (WebGPU, WebGL2 fallback) instead of looking up a
    /// `<canvas>` — no window/document, so it runs inside a DedicatedWorker
    /// (ntsc-rs-web-style parallel frame export).
    pub async fn create_offscreen(width: u32, height: u32) -> Result<NtScrtSession, JsValue> {
        let engine = WebEngine::init_offscreen(width, height)
            .await
            .map_err(|e| JsValue::from_str(&format!("{e:#}")))?;
        Ok(NtScrtSession { engine })
    }

    pub fn adapter_info_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(self.engine.adapter_info())
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.engine.resize_surface(width, height);
    }

    /// Force a fresh WebGPU swapchain on the next render (mobile browsers can
    /// silently invalidate the surface on blur/visibility changes).
    pub fn force_reconfigure(&mut self) {
        self.engine.force_reconfigure();
    }

    pub fn set_source_rgba(&mut self, width: u32, height: u32, rgba: Vec<u8>) -> Result<(), JsValue> {
        self.engine
            .set_source_rgba(width, height, rgba)
            .map_err(|e| JsValue::from_str(&format!("{e:#}")))
    }

    /// Restart the Digital stage's inter-frame stream; call when a NEW source
    /// asset is loaded (never per video frame).
    pub fn reset_digital_state(&mut self) {
        self.engine.reset_digital_state();
    }

    /// Load a prepacked `.wgsl.slangpkg` CRT shader pack and return its parameter
    /// metadata JSON (matching `ShaderPresetPack.passes` + `slangp` + NTSCRT defaults).
    pub fn load_shader_pack(&mut self, id: String, bytes: &[u8]) -> Result<String, JsValue> {
        let params = self
            .engine
            .load_shader_pack(id, bytes)
            .map_err(|e| JsValue::from_str(&format!("{e:#}")))?;
        serde_json::to_string(&params).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn loaded_shader_id(&self) -> Option<String> {
        self.engine.loaded_shader_id().map(str::to_string)
    }

    /// Mean chroma span (max-min per pixel, 0..255) of the last CPU-processed
    /// frame; -1 until the first render. ~0 = the NTSC stage output is grayscale.
    pub fn ntsc_chroma_meter(&self) -> f64 {
        self.engine.ntsc_chroma_meter()
    }

    /// `[read, effect]` chroma probes (mean |i|+|q| x255) from the last NTSC
    /// apply; [-1,-1] when NTSC is off. read~0 = chroma never loaded;
    /// read ok + effect~0 = the effect zeroes chroma.
    pub fn ntsc_chroma_probes(&self) -> Vec<f64> {
        self.engine.ntsc_chroma_probes().to_vec()
    }

    /// Stage bisect: JSON array of `{ label, iq }` from running the NTSC apply
    /// with each chroma-affecting stage disabled one at a time.
    pub fn ntsc_bisect(&mut self, settings_json: &str, frame: u32) -> Result<String, JsValue> {
        self.engine
            .ntsc_bisect(settings_json, frame as usize)
            .map_err(|e| JsValue::from_str(&format!("{e:#}")))
    }

    /// Execute the full pipeline and present directly to the WebGPU `<canvas>`.
    pub fn render(&mut self, config_json: &str) -> Result<String, JsValue> {
        let cfg: RenderConfig = serde_json::from_str(config_json)
            .map_err(|e| JsValue::from_str(&format!("invalid render config: {e}")))?;
        let stats = self
            .engine
            .render_to_canvas(&cfg)
            .map_err(|e| JsValue::from_str(&format!("{e:#}")))?;
        serde_json::to_string(&stats).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Preview present fallback for browsers whose GPU canvas will not
    /// composite: same pipeline + blit, read back for a 2D canvas.
    /// Returns `[statsJson, width, height, rgbaUint8Array]`.
    pub async fn render_mirror(&mut self, config_json: String) -> Result<js_sys::Array, JsValue> {
        let cfg: RenderConfig = serde_json::from_str(&config_json)
            .map_err(|e| JsValue::from_str(&format!("invalid render config: {e}")))?;
        let (stats, w, h, rgba) = self
            .engine
            .render_mirror(&cfg)
            .await
            .map_err(|e| JsValue::from_str(&format!("{e:#}")))?;
        let stats_json =
            serde_json::to_string(&stats).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let arr = js_sys::Array::new();
        arr.push(&JsValue::from_str(&stats_json));
        arr.push(&JsValue::from_f64(w as f64));
        arr.push(&JsValue::from_f64(h as f64));
        arr.push(&js_sys::Uint8Array::from(rgba.as_slice()).into());
        Ok(arr)
    }

    /// Screen Loop (Howlaround): (re)build the feedback loop when its
    /// settings, look, size, or scene changed — running the tunnel build —
    /// then film the scene at `time` (seconds) and set the camera's picture
    /// as the pipeline's source. Call right before `render` each frame.
    /// Returns `{ rebuilt, ms }`.
    pub async fn howl_frame(&mut self, config_json: String, time: f64) -> Result<String, JsValue> {
        let report = self
            .engine
            .howl_frame(&config_json, time)
            .await
            .map_err(|e| JsValue::from_str(&format!("{e:#}")))?;
        serde_json::to_string(&report).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Stop the Screen Loop and restore the filmed scene as the source.
    pub fn howl_end(&mut self) {
        self.engine.howl_end();
    }

    /// Execute the full pipeline and return `{ width, height, rgba: Uint8Array }`
    /// for lossless PNG encoding in the browser.
    pub async fn export_rgba(&mut self, config_json: String, max_width: u32) -> Result<JsValue, JsValue> {
        let cfg: RenderConfig = serde_json::from_str(&config_json)
            .map_err(|e| JsValue::from_str(&format!("invalid render config: {e}")))?;
        let cap = if max_width > 0 { Some(max_width) } else { None };
        let (w, h, rgba) = self
            .engine
            .export_rgba(&cfg, cap)
            .await
            .map_err(|e| JsValue::from_str(&format!("{e:#}")))?;
        let obj = js_sys::Object::new();
        js_sys::Reflect::set(&obj, &"width".into(), &JsValue::from_f64(w as f64))?;
        js_sys::Reflect::set(&obj, &"height".into(), &JsValue::from_f64(h as f64))?;
        js_sys::Reflect::set(&obj, &"rgba".into(), &js_sys::Uint8Array::from(rgba.as_slice()))?;
        Ok(obj.into())
    }
}
