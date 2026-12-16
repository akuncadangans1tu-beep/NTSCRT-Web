//! `wasm-bindgen` entry points for the full Stage 1 finnmckenty/NTSCRT web app.

mod engine;
mod meta;

use engine::{RenderConfig, WebEngine};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::HtmlCanvasElement;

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
    /// Initialize WebGPU on the target `<canvas>` element and compile all
    /// built-in NTSCRT compute pipelines (`downscale.wgsl`, `vcr.wgsl`, `glitch.wgsl`).
    pub async fn create(canvas_id: String) -> Result<NtScrtSession, JsValue> {
        let window = web_sys::window().ok_or_else(|| JsValue::from_str("no browser window"))?;
        let document = window.document().ok_or_else(|| JsValue::from_str("no document"))?;
        let canvas: HtmlCanvasElement = document
            .get_element_by_id(&canvas_id)
            .ok_or_else(|| JsValue::from_str(&format!("canvas #{canvas_id} not found")))?
            .dyn_into()
            .map_err(|_| JsValue::from_str("target element is not a <canvas>"))?;

        let engine = WebEngine::init(canvas)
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

    pub fn set_source_rgba(&mut self, width: u32, height: u32, rgba: Vec<u8>) -> Result<(), JsValue> {
        self.engine
            .set_source_rgba(width, height, rgba)
            .map_err(|e| JsValue::from_str(&format!("{e:#}")))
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
