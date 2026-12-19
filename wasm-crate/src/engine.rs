//! Dual-backend implementation of the full Stage 1 finnmckenty/NTSCRT still-image
//! pipeline:
//! - Primary: **WebGPU** (`downscale.wgsl`, `vcr.wgsl`, `glitch.wgsl`, `librashader-runtime-wgpu`)
//! - Auto fallback: **WebGL2 + CPU WASM** (`cpu_compute.rs` 1:1 ports of the three WGSL
//!   compute shaders + `librashader-runtime-wgpu` on `wgpu::Backends::GL`), enabling the
//!   real NTSCRT pipeline with zero browser flags on GPUs without WebGPU (e.g. Intel HD 3000).

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Context, Result};
use futures_channel::oneshot;
use librashader_common::{Size, Viewport};
use librashader_pack::ShaderPresetPack;
use librashader_runtime::parameters::FilterChainParameters;
use librashader_runtime_wgpu::options::FilterChainOptionsWgpu;
use librashader_runtime_wgpu::{FilterChainWgpu, WgpuOutputView};
use ntsc_rs::settings::standard::NtscEffectFullSettings;
use ntsc_rs::settings::SettingsList;
use ntsc_rs::yiq_fielding::{BlitInfo, DeinterlaceMode, Rgbx, YiqView};
use ntsc_rs::NtscEffect;
use ntscrt_codec::{DigitalSettings, DigitalVideoRenderer, FieldMode};
use ntscrt_web_engine::crop::{Crop, Ratio};
use ntscrt_web_engine::glitch::params::GlitchSettings;
use ntscrt_web_engine::glitch::receiver::Raster;
use ntscrt_web_engine::glitch::stage::{GlitchFrame, Gpu as GlitchGpu, Renderer as GlitchRenderer};
use ntscrt_web_engine::glitch::vcr;
use ntscrt_web_engine::preview;
use ntscrt_web_engine::{
    app_shader_defaults, ntsc_default_values, ntsc_values_json, DownscaleMethod, DownscaleSpec,
    Image, DOWNSCALE_WGSL,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use wasm_bindgen::JsCast;
use web_sys::{Document, HtmlCanvasElement};

use crate::cpu_compute;
use crate::howl::{self, HowlSettings};
use crate::meta::ShaderParamMeta;

const BLIT_WGSL: &str = include_str!("blit.wgsl");
/// Safety ceiling matching desktop NTSCRT's VCR memory guard (capped further by device limits).
const VCR_LIMIT_BYTES: u64 = 384 << 20;
/// Stricter safety ceiling for CPU-WASM VCR buffers in browser linear memory.
const VCR_CPU_LIMIT_BYTES: u64 = 192 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackendKind {
    WebGpu,
    WebGl2Compat,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RenderConfig {
    pub version: Option<i64>,
    pub frame: Option<usize>,
    pub compare_split: Option<f32>,
    pub crop: Option<CropConfig>,
    pub digital: Option<DigitalConfig>,
    pub ntsc: Option<NtscConfig>,
    pub downscale: Option<DownscaleConfig>,
    pub glitch: Option<GlitchConfig>,
    pub shader: Option<ShaderConfig>,
    pub howl: Option<HowlConfig>,
    /// Interactive preview cap: longest edge (px) of the image fed to the
    /// CPU stage (Crop → Digital → NTSC). The JS UI sets it only while an
    /// NTSC/Digital slider is dragged, so a 1920px source does not re-run
    /// the full YIQ/codec pass on every tick; pointer-up settles back to
    /// full quality in one render. 0/absent = full resolution, and exports
    /// are guarded out via `want_cpu_out`.
    #[serde(default)]
    pub stage_cap: Option<u32>,
}

/// Screen Loop (Howlaround): the feedback pass's knobs and still length.
#[derive(Clone, Debug, Deserialize)]
pub struct HowlConfig {
    pub enabled: bool,
    pub values: Option<BTreeMap<String, f64>>,
    pub seconds: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CropConfig {
    pub enabled: bool,
    pub ratio: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub scale: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct DigitalConfig {
    pub enabled: bool,
    pub values: Option<BTreeMap<String, f64>>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct NtscConfig {
    pub enabled: bool,
    pub settings: Option<Map<String, Value>>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct DownscaleConfig {
    pub enabled: bool,
    pub width: Option<u32>,
    pub method: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct GlitchConfig {
    pub enabled: bool,
    pub values: Option<BTreeMap<String, f64>>,
    pub time: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ShaderConfig {
    pub enabled: bool,
    pub preset: Option<String>,
    pub params: Option<HashMap<String, f32>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RenderStats {
    pub adapter_name: String,
    pub adapter_backend: String,
    pub mode: String,
    pub compute_backend: String,
    pub source_width: u32,
    pub source_height: u32,
    pub cropped_width: u32,
    pub cropped_height: u32,
    pub input_width: u32,
    pub input_height: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub render_multiple: u32,
    pub max_texture_dim: u32,
    pub storage_buffers_per_stage: u32,
    pub cpu_ms: f64,
    pub active_stages: Vec<String>,
    /// Cumulative successful canvas presents (render liveness).
    pub renders: u64,
    /// Cumulative surface-acquire failures (self-heal retried once each).
    pub surface_fails: u64,
    /// Cumulative GPU validation errors captured after present.
    pub gpu_errors: u64,
    /// Canvas backing size the surface is currently configured with.
    pub surface_w: u32,
    pub surface_h: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct AdapterInfoSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub mode: String,
    pub compute_backend: String,
    pub fallback_reason: Option<String>,
    pub max_texture_dim: u32,
    pub max_buffer_size: u64,
    pub max_storage_buffers_per_stage: u32,
    pub max_storage_textures_per_stage: u32,
    pub surface_format: String,
    pub surface_alpha_mode: String,
}

#[derive(Clone, Debug, PartialEq)]
struct PreparedKey {
    source_id: u64,
    crop_key: String,
    digital_json: String,
    ntsc_json: Option<String>,
    frame: usize,
    /// Effective interactive stage cap (0 = full resolution). A capped
    /// drag preview and an uncapped export of the same source must not
    /// share a prepared entry.
    stage_cap: u32,
}

struct PreparedTextures {
    key: PreparedKey,
    /// Lazily uploaded only when Compare mode (`compare_split >= 0`) is active.
    cropped: Option<wgpu::Texture>,
    processed: wgpu::Texture,
    processed_cpu: Option<Image>,
    cropped_size: (u32, u32),
    same_as_source: bool,
}

struct TexSlot {
    tex: Option<wgpu::Texture>,
    size: (u32, u32),
    usage: wgpu::TextureUsages,
}

impl Default for TexSlot {
    fn default() -> Self {
        Self {
            tex: None,
            size: (0, 0),
            usage: wgpu::TextureUsages::empty(),
        }
    }
}

impl TexSlot {
    fn get_or_create(
        &mut self,
        device: &wgpu::Device,
        size: (u32, u32),
        usage: wgpu::TextureUsages,
        label: &str,
    ) -> wgpu::Texture {
        let want_size = (size.0.max(1), size.1.max(1));
        if self.tex.is_none() || self.size != want_size || self.usage != usage {
            self.tex = Some(make_texture(device, want_size, usage, label));
            self.size = want_size;
            self.usage = usage;
        }
        self.tex.as_ref().unwrap().clone()
    }
}

fn upload_rgba_into(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    slot: &mut TexSlot,
    image: &Image,
    usage: wgpu::TextureUsages,
    label: &str,
) -> wgpu::Texture {
    let tex = slot.get_or_create(device, (image.width, image.height), usage, label);
    queue.write_texture(
        tex.as_image_copy(),
        &image.rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(image.width * 4),
            rows_per_image: Some(image.height),
        },
        tex.size(),
    );
    tex
}

struct CompatStageCache {
    prepared_key: PreparedKey,
    downscale_key: String,
    glitch_key: String,
    result: Image,
    tex: wgpu::Texture,
    active_stages: Vec<String>,
    stage_ms: f64,
}

struct GpuCompute {
    nearest_pipe: wgpu::ComputePipeline,
    area_pipe: wgpu::ComputePipeline,
    separable_pipe: wgpu::ComputePipeline,
    glitch_gpu: GlitchGpu,
}

struct LoadedChain {
    id: String,
    chain: FilterChainWgpu,
    /// Baseline defaults (shader pack initial -> slangp override -> NTSCRT app_shader_defaults).
    defaults: HashMap<String, f32>,
    #[allow(dead_code)]
    params_meta: Vec<ShaderParamMeta>,
}

/// A Screen Loop render: the camera's settings and the whole render's length
/// in seconds (what a move spans and a loop repeats over). Upstream
/// `howl/feedback.rs::HowlRender`.
#[derive(Clone, Debug)]
struct HowlRender {
    settings: HowlSettings,
    length: f64,
}

/// The Screen Loop's live state: the ring of TV pictures plus the feed
/// pipeline (upstream `howl/feedback.rs::HowlState`, minus the compute
/// kernels — the camera runs on CPU — the loop's private chain copy, and
/// the burned-in counter, which needs font files wasm doesn't have).
struct HowlState {
    render: HowlRender,
    ring: Vec<wgpu::Texture>,
    feedback_size: (u32, u32),
    chain_input_size: (u32, u32),
    frame: usize,
    /// How many frames back the camera's TV picture is: the delay, or one
    /// while the run-up builds the tunnel.
    lag: usize,
    exposure: f64,
    /// The exposure meter's last reading: (the room's luma, the camera's).
    measured: Option<(f64, f64)>,
    /// The no-CRT feed: nearest-neighbour enlarge into the ring.
    blit_pipe: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
}

/// The feed when the CRT is off: a fullscreen-triangle copy, linear-clamp.
/// (The CRT-on feed renders through the main chain instead.)
const HOWL_BLIT_WGSL: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
@vertex fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    let xy = p[i];
    return VsOut(vec4<f32>(xy, 0.0, 1.0), vec2<f32>(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5));
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@fragment fn fs(v: VsOut) -> @location(0) vec4<f32> {
    return textureSample(src, samp, v.uv);
}
"#;

enum PipelineOut {
    Gpu(wgpu::Texture),
    CpuReady { tex: wgpu::Texture, cpu: Image },
}

pub struct WebEngine {
    backend_kind: BackendKind,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    surface_format: wgpu::TextureFormat,
    surface_alpha_mode: wgpu::CompositeAlphaMode,
    surface_linearize: bool,
    surface_size: (u32, u32),
    /// Present health: successful presents, surface-acquire failures, GPU
    /// validation errors, and a pending forced reconfigure (self-heal after a
    /// swapchain the browser invalidated — common on mobile blur/visibility).
    present_ok: u64,
    surface_fails: u64,
    gpu_errors: u64,
    need_reconfigure: bool,
    adapter_info: AdapterInfoSummary,
    last_gpu_error: Arc<Mutex<Option<String>>>,
    /// Previous render's uncaptured GPU error, archived by `clear_gpu_error`.
    /// Pipeline-creation failures arrive async (before the first render's
    /// clear), so without this the only thing ever reported would be the
    /// cascade they cause later ("invalid due to a previous error").
    prior_gpu_error: Arc<Mutex<Option<String>>>,
    /// Sticky: an archived root error showed the glitch compute pipelines are
    /// unusable on this device — Glitch/TV then routes through the exact CPU
    /// port (the same stage the WebGL2 compat path runs).
    glitch_gpu_broken: bool,

    // Present only on WebGPU backend (WebGL2 lacks compute shaders & storage buffers).
    gpu_compute: Option<GpuCompute>,

    // Blit pipeline for displaying rendered output + compare split onto `<canvas>`.
    blit_pipe: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    blit_ubuf: wgpu::Buffer,

    // Persistent texture & buffer pools (eliminates per-frame WebGL2 alloc/delete churn).
    tex_cropped: TexSlot,
    tex_processed: TexSlot,
    tex_compat: TexSlot,
    tex_shader_in: TexSlot,
    tex_crt_out: TexSlot,
    export_read_buf: Option<(u64, wgpu::Buffer)>,
    /// Surface-sized readback buffer for the CPU-mirror present fallback.
    mirror_read_buf: Option<(u64, wgpu::Buffer)>,
    /// Pool: the CPU-mirror present target (surface-sized, format =
    /// `surface_format`) — recreated only when the surface changes, instead
    /// of allocating a fresh texture every mirror frame.
    mirror_target: Option<wgpu::Texture>,
    yiq_scratch: Vec<f32>,
    cpu_scratch: cpu_compute::CpuScratch,

    glitch_renderer: GlitchRenderer,
    digital_renderer: DigitalVideoRenderer,
    /// Crop config of the last Digital run: a pan/zoom/ratio change re-crops
    /// the pixels feeding the stage, so the persisted stream must restart.
    digital_crop_key: String,

    // Loaded CRT shader pack (`librashader-runtime-wgpu` WGPU/WGSL).
    chain: Option<LoadedChain>,
    // Compiled packs retained across loads: switching back to a pack that
    // already compiled this session is a pointer swap instead of a full
    // librashader recompile — a recompile blocks the worker's render loop
    // for seconds and was the recurring cost of "switch effect → preview
    // freezes". The ACTIVE pack lives in `chain`; every other compiled
    // pack lives here (at most the 7 known packs). Shader parameters are
    // re-applied from config on every render, so a swapped-in chain is
    // safe.
    shader_cache: HashMap<String, LoadedChain>,

    // Screen Loop (Howlaround) feedback state; see the howl_* methods.
    howl: Option<HowlState>,
    /// The room the camera films: the source as it arrived (the pipeline's
    /// source becomes the camera's picture each frame while the loop runs).
    howl_scene: Option<Image>,
    howl_scene_id: u64,
    /// Settings/look/size key: changing it re-begins the loop and re-runs
    /// the tunnel build (upstream's draft re-render on knob turns).
    howl_key: String,

    // Source image & cached post-CPU textures.
    source_id: u64,
    source: Option<Image>,
    prepared: Option<PreparedTextures>,
    compat_cache: Option<CompatStageCache>,
    last_cpu_ms: f64,
    /// Mean per-pixel chroma span (max-min, 0..255) of the last CPU-processed
    /// frame; -1 until the first render. Powers the in-app NTSC debug readout.
    last_chroma_meter: f64,
    /// [mean|i|+|q| after read, after effect] of the last NTSC apply (YIQ
    /// units, x255 scale); [-1,-1] when NTSC is off. Localizes chroma loss.
    last_ntsc_probes: [f64; 2],
    /// Prepares since startup — gates the full-frame chroma meter scan to
    /// every 3rd prepare (it only feeds a debug readout).
    prepare_tick: u64,
}

fn now_ms() -> f64 {
    js_sys::Date::now()
}

fn has_webgpu_api() -> bool {
    // js_sys::global() is the Window on the main thread and the
    // WorkerGlobalScope inside a worker — web_sys::window() is None there,
    // which would silently skip the WebGPU attempt in export workers.
    let global = js_sys::global();
    let nav = js_sys::Reflect::get(&global, &"navigator".into()).unwrap_or_default();
    if nav.is_undefined() || nav.is_null() {
        return false;
    }
    let gpu = js_sys::Reflect::get(&nav, &"gpu".into()).unwrap_or_default();
    !gpu.is_undefined() && !gpu.is_null()
}

fn get_canvas(document: &Document, canvas_id: &str) -> Result<HtmlCanvasElement> {
    document
        .get_element_by_id(canvas_id)
        .ok_or_else(|| anyhow!("canvas #{canvas_id} not found"))?
        .dyn_into::<HtmlCanvasElement>()
        .map_err(|_| anyhow!("target element #{canvas_id} is not a <canvas>"))
}

/// Swap the `<canvas>` node with a fresh attribute-identical clone so a prior
/// WebGPU context probe can never block `getContext("webgl2")` on fallback.
fn replace_canvas(document: &Document, canvas_id: &str) -> Result<HtmlCanvasElement> {
    let old = get_canvas(document, canvas_id)?;
    let cloned = old
        .clone_node_with_deep(false)
        .map_err(|e| anyhow!("clone canvas failed: {e:?}"))?
        .dyn_into::<HtmlCanvasElement>()
        .map_err(|_| anyhow!("cloned node is not a <canvas>"))?;
    let parent = old
        .parent_node()
        .ok_or_else(|| anyhow!("canvas #{canvas_id} has no parent node"))?;
    parent
        .replace_child(&cloned, &old)
        .map_err(|e| anyhow!("replace canvas failed: {e:?}"))?;
    Ok(cloned)
}

fn make_texture(
    device: &wgpu::Device,
    size: (u32, u32),
    usage: wgpu::TextureUsages,
    label: &str,
) -> wgpu::Texture {
    let (w, h) = size;
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage,
        view_formats: &[],
    })
}

fn apply_ntsc_inplace(
    image: &mut Image,
    settings_json: &str,
    frame: usize,
    yiq_scratch: &mut Vec<f32>,
) -> Result<(f64, f64)> {
    // Remap the Notch demodulator to Box: on the wasm target the Notch arm's
    // IIR filter pass silently fails and recovers ~0 chroma (on-device stage
    // bisect: Notch 10.8 vs Box 80.6; 0.0 with chroma noise off). Covers every
    // settings source (defaults, presets, JSON import). Remove once the
    // upstream filter_plane/fearless_simd wasm issue is root-caused.
    let mut val: Value =
        serde_json::from_str(settings_json).map_err(|e| anyhow!("ntsc settings: {e}"))?;
    if val.get("chroma_demodulation").and_then(Value::as_u64) == Some(1) {
        val["chroma_demodulation"] = Value::from(0);
    }
    let normalized = serde_json::to_string(&val).map_err(|e| anyhow!("ntsc settings: {e}"))?;
    let full: NtscEffectFullSettings = SettingsList::<NtscEffectFullSettings>::new()
        .from_json(&normalized)
        .map_err(|e| anyhow!("ntsc settings: {e}"))?;
    let effect: NtscEffect = (&full).into();
    let (w, h) = (image.width as usize, image.height as usize);
    let field = effect.use_field.to_yiq_field(frame);
    let need = YiqView::buf_length_for((w, h), field);
    yiq_scratch.resize(need, 0.0);
    let mut view = YiqView::from_parts(&mut yiq_scratch[..need], (w, h), field);
    let blit = BlitInfo::from_full_frame(w, h, w * 4);
    view.set_from_strided_buffer::<Rgbx, u8, _>(&mut image.rgba, blit, ());
    let probe_read = mean_iq(&view);
    effect.apply_effect_to_yiq(&mut view, frame, [1.0, 1.0]);
    let probe_effect = mean_iq(&view);
    view.write_to_strided_buffer::<Rgbx, u8, _>(&mut image.rgba, blit, DeinterlaceMode::Bob, ());
    Ok((probe_read, probe_effect))
}

/// Mean (|i| + |q|) over the chroma planes of a YIQ view (0..~1 scale).
fn mean_iq(view: &YiqView) -> f64 {
    let n = view.i.len();
    if n == 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for k in 0..n {
        sum += (view.i[k] as f64).abs() + (view.q[k] as f64).abs();
    }
    sum / n as f64
}

/// Mean per-pixel chroma span (max(r,g,b) - min(r,g,b)) over an RGBA buffer.
/// ~0 means the image is grayscale; SMPTE-style content typically lands 30-80.
fn mean_chroma_span(rgba: &[u8]) -> f64 {
    // Integer max-min (identical result to the old f64 version) — auto-
    // vectorizes under +simd128 and avoids scalar f64 math per pixel.
    let mut sum = 0u64;
    let mut n = 0u64;
    for px in rgba.chunks_exact(4) {
        let (r, g, b) = (px[0], px[1], px[2]);
        sum += (r.max(g).max(b) - r.min(g).min(b)) as u64;
        n += 1;
    }
    if n == 0 { 0.0 } else { sum as f64 / n as f64 }
}

fn parse_crop(cfg: Option<&CropConfig>) -> Option<Crop> {
    let cfg = cfg?;
    if !cfg.enabled {
        return None;
    }
    let ratio = cfg.ratio.as_deref().and_then(Ratio::from_label).unwrap_or(Ratio::new(4, 3));
    let mut c = Crop::new(ratio);
    c.x = cfg.x.unwrap_or(0.5).clamp(0.0, 1.0);
    c.y = cfg.y.unwrap_or(0.5).clamp(0.0, 1.0);
    c.scale = cfg.scale.unwrap_or(1.0).clamp(1.0, 8.0);
    Some(c)
}

fn parse_downscale(cfg: Option<&DownscaleConfig>, source: (u32, u32), one_field: bool) -> Option<DownscaleSpec> {
    let cfg = cfg?;
    if !cfg.enabled {
        return None;
    }
    let width = cfg.width.unwrap_or(320);
    let method = cfg
        .method
        .as_deref()
        .and_then(DownscaleMethod::from_raw)
        .unwrap_or(DownscaleMethod::Area);
    let spec = DownscaleSpec::for_width(width, source, method);
    Some(if one_field { spec.one_field() } else { spec })
}

fn parse_digital(cfg: Option<&DigitalConfig>, version: i64) -> Option<DigitalSettings> {
    let cfg = cfg?;
    if !cfg.enabled {
        return None;
    }
    let raw = cfg.values.clone().unwrap_or_default();
    let migrated = DigitalSettings::migrated(&raw, version);
    Some(DigitalSettings::new(migrated))
}

fn parse_glitch(cfg: Option<&GlitchConfig>, version: i64) -> Option<(GlitchSettings, f64)> {
    let cfg = cfg?;
    if !cfg.enabled {
        return None;
    }
    let raw = cfg.values.clone().unwrap_or_default();
    let upgraded = GlitchSettings::upgraded(&raw, version);
    let migrated = GlitchSettings::migrated(&upgraded);
    let s = GlitchSettings::from_values(migrated.iter().map(|(k, v)| (k, *v)));
    Some((s, cfg.time.unwrap_or(0.0)))
}

fn extract_pack_params(pack: &ShaderPresetPack, shader_id: &str) -> (HashMap<String, f32>, Vec<ShaderParamMeta>) {
    // Collect unique parameter declarations in pass order, matching RuntimeParameters::new.
    let mut order: Vec<String> = Vec::new();
    let mut by_name: HashMap<String, ShaderParamMeta> = HashMap::new();
    for pass in &pack.passes {
        let mut names: Vec<_> = pass.data.parameters.keys().collect();
        names.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        for name in names {
            let p = &pass.data.parameters[name];
            let key = name.as_str().to_string();
            if !by_name.contains_key(&key) {
                order.push(key.clone());
                by_name.insert(
                    key.clone(),
                    ShaderParamMeta {
                        name: key,
                        description: p.description.clone(),
                        initial: p.initial,
                        minimum: p.minimum,
                        maximum: p.maximum,
                        step: p.step,
                    },
                );
            }
        }
    }
    // slangp preset overrides take precedence.
    for meta in &pack.parameters {
        if let Some(entry) = by_name.get_mut(meta.name.as_str()) {
            entry.initial = meta.value;
        }
    }
    // NTSCRT's own house defaults (glow_gauss / glow_lanczos).
    for (k, v) in app_shader_defaults(shader_id) {
        if let Some(entry) = by_name.get_mut(&k) {
            entry.initial = v;
        }
    }
    let defaults: HashMap<String, f32> = by_name.iter().map(|(k, v)| (k.clone(), v.initial)).collect();
    let list: Vec<ShaderParamMeta> = order.into_iter().filter_map(|k| by_name.remove(&k)).collect();
    (defaults, list)
}

async fn try_init_webgpu(
    document: &Document,
    canvas_id: &str,
) -> std::result::Result<(wgpu::Surface<'static>, wgpu::Adapter, (u32, u32), &'static str, Option<String>), String> {
    if !has_webgpu_api() {
        return Err("navigator.gpu is unavailable in this browser".into());
    }
    let canvas = get_canvas(document, canvas_id).map_err(|e| format!("{e:#}"))?;
    let width = canvas.width().max(1);
    let height = canvas.height().max(1);

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::BROWSER_WEBGPU,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
        .map_err(|e| format!("create_surface(WebGPU): {e:?}"))?;

    match instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
    {
        Ok(adapter) => Ok((surface, adapter, (width, height), "webgpu", None)),
        Err(first_err) => {
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: true,
                    apply_limit_buckets: false,
                })
                .await
                .map_err(|fallback_err| {
                    format!("hardware WebGPU: {first_err:?}; software fallback: {fallback_err:?}")
                })?;
            Ok((
                surface,
                adapter,
                (width, height),
                "webgpu-software",
                Some(format!("Hardware WebGPU unavailable ({first_err:?}); using software WebGPU.")),
            ))
        }
    }
}

async fn init_webgl2(
    document: &Document,
    canvas_id: &str,
    replace: bool,
) -> Result<(wgpu::Surface<'static>, wgpu::Adapter, (u32, u32))> {
    let canvas = if replace {
        replace_canvas(document, canvas_id)?
    } else {
        get_canvas(document, canvas_id)?
    };
    let width = canvas.width().max(1);
    let height = canvas.height().max(1);

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::GL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
        .map_err(|e| anyhow!("create_surface(WebGL2): {e:?}"))?;
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|e| anyhow!("WebGL2 adapter unavailable: {e:?}"))?;
    Ok((surface, adapter, (width, height)))
}

/// Worker-safe WebGPU probe: same adapter dance as `try_init_webgpu` but on a
/// private `OffscreenCanvas` — no window/document, so it runs in a worker.
async fn try_init_webgpu_offscreen(
    canvas: web_sys::OffscreenCanvas,
) -> std::result::Result<
    (wgpu::Surface<'static>, wgpu::Adapter, (u32, u32), &'static str, Option<String>),
    String,
> {
    let width = canvas.width().max(1);
    let height = canvas.height().max(1);

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::BROWSER_WEBGPU,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::OffscreenCanvas(canvas))
        .map_err(|e| format!("create_surface(WebGPU offscreen): {e:?}"))?;

    match instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
    {
        Ok(adapter) => Ok((surface, adapter, (width, height), "webgpu", None)),
        Err(first_err) => {
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: true,
                    apply_limit_buckets: false,
                })
                .await
                .map_err(|fallback_err| {
                    format!("hardware WebGPU: {first_err:?}; software fallback: {fallback_err:?}")
                })?;
            Ok((
                surface,
                adapter,
                (width, height),
                "webgpu-software",
                Some(format!(
                    "Hardware WebGPU unavailable ({first_err:?}); using software WebGPU."
                )),
            ))
        }
    }
}

/// Worker-safe WebGL2 fallback (mirror of `init_webgl2` for OffscreenCanvas).
async fn init_webgl2_offscreen(
    canvas: web_sys::OffscreenCanvas,
) -> Result<(wgpu::Surface<'static>, wgpu::Adapter, (u32, u32))> {
    let width = canvas.width().max(1);
    let height = canvas.height().max(1);

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::GL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::OffscreenCanvas(canvas))
        .map_err(|e| anyhow!("create_surface(WebGL2 offscreen): {e:?}"))?;
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|e| anyhow!("WebGL2 adapter unavailable: {e:?}"))?;
    Ok((surface, adapter, (width, height)))
}

impl WebEngine {
    pub async fn init(canvas_id: &str) -> Result<Self> {
        let window = web_sys::window().ok_or_else(|| anyhow!("no browser window"))?;
        let document = window.document().ok_or_else(|| anyhow!("no document"))?;

        let (backend_kind, surface, adapter, (width, height), mode, fallback_reason) =
            match try_init_webgpu(&document, canvas_id).await {
                Ok((surface, adapter, size, mode, reason)) => {
                    (BackendKind::WebGpu, surface, adapter, size, mode, reason)
                }
                Err(webgpu_err) => {
                    web_sys::console::warn_1(&wasm_bindgen::JsValue::from_str(&format!(
                        "[ntscrt-web] WebGPU unavailable ({webgpu_err}); falling back to WebGL2 + CPU WASM."
                    )));
                    let (surface, adapter, size) =
                        init_webgl2(&document, canvas_id, has_webgpu_api())
                            .await
                            .map_err(|gl_err| {
                                anyhow!(
                                    "Neither WebGPU nor WebGL2 could start (WebGPU: {webgpu_err}; WebGL2: {gl_err:#})."
                                )
                            })?;
                    (
                        BackendKind::WebGl2Compat,
                        surface,
                        adapter,
                        size,
                        "webgl2-compat",
                        Some(format!(
                            "WebGPU unavailable ({webgpu_err}). Running real NTSCRT in WebGL2 + CPU compatibility mode (no browser flags needed)."
                        )),
                    )
                }
            };

        Self::finish_init(
            backend_kind,
            surface,
            adapter,
            (width, height),
            mode,
            fallback_reason,
        )
        .await
    }

    /// Shared tail of `init` / `init_offscreen`: device limits → device →
    /// surface configure → compute/blit pipelines → `Self`. Canvas- and
    /// DOM-free — the surface already owns whatever canvas it came from.
    async fn finish_init(
        backend_kind: BackendKind,
        surface: wgpu::Surface<'static>,
        adapter: wgpu::Adapter,
        (width, height): (u32, u32),
        mode: &'static str,
        fallback_reason: Option<String>,
    ) -> Result<Self> {
        let al = adapter.limits();
        let limits = match backend_kind {
            BackendKind::WebGpu => {
                let mut l = wgpu::Limits::default().using_resolution(al.clone());
                l.max_inter_stage_shader_variables = al.max_inter_stage_shader_variables;
                l.max_storage_buffers_per_shader_stage = al.max_storage_buffers_per_shader_stage;
                l.max_storage_textures_per_shader_stage = al.max_storage_textures_per_shader_stage;
                l.max_buffer_size = al.max_buffer_size;
                l.max_storage_buffer_binding_size = al.max_storage_buffer_binding_size;
                if l.max_storage_buffers_per_shader_stage < 5 || l.max_storage_textures_per_shader_stage < 1 {
                    return Err(anyhow!(
                        "WebGPU device limits are too low for NTSCRT's VCR/Glitch compute shaders (storage buffers: {}, storage textures: {})",
                        l.max_storage_buffers_per_shader_stage,
                        l.max_storage_textures_per_shader_stage
                    ));
                }
                l
            }
            BackendKind::WebGl2Compat => {
                let mut l = wgpu::Limits::downlevel_webgl2_defaults().using_resolution(al.clone());
                l.max_inter_stage_shader_variables = al.max_inter_stage_shader_variables;
                l
            }
        };

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("ntscrt-web"),
                required_features: wgpu::Features::empty(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(|e| anyhow!("request_device: {e:?}"))?;

        let last_gpu_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let prior_gpu_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        {
            let err_slot = last_gpu_error.clone();
            let tag = if backend_kind == BackendKind::WebGpu { "ntscrt-webgpu" } else { "ntscrt-webgl2" };
            device.on_uncaptured_error(Arc::new(move |err: wgpu::Error| {
                let msg = format!("{err}");
                web_sys::console::error_1(&wasm_bindgen::JsValue::from_str(&format!("[{tag}] {msg}")));
                // Keep the FIRST root-cause error (e.g. shader/pipeline creation)
                // instead of overwriting it with cascading `set_pipeline ... is invalid` errors.
                if let Ok(mut guard) = err_slot.lock() {
                    if guard.is_none() {
                        *guard = Some(msg);
                    }
                }
            }));
        }

        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| anyhow!("surface reports no supported color formats"))?;
        let surface_linearize = surface_format.is_srgb();
        let surface_alpha_mode = caps.alpha_modes.first().copied().unwrap_or(wgpu::CompositeAlphaMode::Auto);

        surface.configure(
            &device,
            &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: surface_format,
                width,
                height,
                present_mode: wgpu::PresentMode::Fifo,
                desired_maximum_frame_latency: 2,
                alpha_mode: surface_alpha_mode,
                color_space: wgpu::SurfaceColorSpace::Auto,
                view_formats: vec![],
            },
        );

        let gpu_compute = match backend_kind {
            BackendKind::WebGpu => {
                let downscale_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("ntscrt downscale"),
                    source: wgpu::ShaderSource::Wgsl(DOWNSCALE_WGSL.into()),
                });
                let mk_pipe = |entry: &str| {
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(entry),
                        layout: None,
                        module: &downscale_mod,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        cache: None,
                    })
                };
                Some(GpuCompute {
                    nearest_pipe: mk_pipe("downscale_nearest"),
                    area_pipe: mk_pipe("downscale_area"),
                    separable_pipe: mk_pipe("downscale_separable"),
                    glitch_gpu: GlitchGpu::new(&device),
                })
            }
            BackendKind::WebGl2Compat => None,
        };

        // Fullscreen blit pipeline (vertex + fragment only, works on both WebGPU and WebGL2).
        let blit_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ntscrt blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit bgl"),
            entries: &[
                tex_entry(0),
                tex_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit pl"),
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        });
        let blit_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit"),
            layout: Some(&blit_pl),
            vertex: wgpu::VertexState {
                module: &blit_mod,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_mod,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("blit sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let blit_ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("blit uniforms"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let raw_info = adapter.get_info();
        let dev_limits = device.limits();
        let compute_backend = match backend_kind {
            BackendKind::WebGpu => "gpu-wgsl",
            BackendKind::WebGl2Compat => "cpu-wasm",
        };
        let adapter_info = AdapterInfoSummary {
            name: if raw_info.name.is_empty() {
                if backend_kind == BackendKind::WebGl2Compat {
                    "WebGL2 Adapter".into()
                } else {
                    "WebGPU Adapter".into()
                }
            } else {
                raw_info.name
            },
            backend: format!("{:?}", raw_info.backend),
            device_type: format!("{:?}", raw_info.device_type),
            driver: raw_info.driver,
            mode: mode.into(),
            compute_backend: compute_backend.into(),
            fallback_reason,
            max_texture_dim: dev_limits.max_texture_dimension_2d,
            max_buffer_size: dev_limits.max_buffer_size,
            max_storage_buffers_per_stage: dev_limits.max_storage_buffers_per_shader_stage,
            max_storage_textures_per_stage: dev_limits.max_storage_textures_per_shader_stage,
            surface_format: format!("{surface_format:?}"),
            surface_alpha_mode: format!("{surface_alpha_mode:?}"),
        };

        Ok(Self {
            backend_kind,
            device,
            queue,
            surface,
            surface_format,
            surface_alpha_mode,
            surface_linearize,
            surface_size: (width, height),
            present_ok: 0,
            surface_fails: 0,
            gpu_errors: 0,
            need_reconfigure: false,
            adapter_info,
            last_gpu_error,
            prior_gpu_error,
            glitch_gpu_broken: false,
            gpu_compute,
            blit_pipe,
            blit_bgl,
            blit_sampler,
            blit_ubuf,
            tex_cropped: TexSlot::default(),
            tex_processed: TexSlot::default(),
            tex_compat: TexSlot::default(),
            tex_shader_in: TexSlot::default(),
            tex_crt_out: TexSlot::default(),
            export_read_buf: None,
            mirror_read_buf: None,
            mirror_target: None,
            yiq_scratch: Vec::new(),
            cpu_scratch: cpu_compute::CpuScratch::default(),
            glitch_renderer: GlitchRenderer::default(),
            digital_renderer: DigitalVideoRenderer::new(),
            digital_crop_key: String::new(),
            chain: None,
            shader_cache: HashMap::new(),
            howl: None,
            howl_scene: None,
            howl_scene_id: 0,
            howl_key: String::new(),
            source_id: 0,
            source: None,
            prepared: None,
            compat_cache: None,
            last_cpu_ms: 0.0,
            last_chroma_meter: -1.0,
            last_ntsc_probes: [-1.0, -1.0],
            prepare_tick: 0,
        })
    }

    /// Document-free init for export workers: a private `OffscreenCanvas`
    /// (WebGPU, falling back to WebGL2 on a fresh canvas) — no window or
    /// document required, so it runs inside a DedicatedWorker the way
    /// ntsc-rs-web runs its effect-worker pool.
    pub async fn init_offscreen(width: u32, height: u32) -> Result<Self> {
        let (w, h) = (width.max(1), height.max(1));
        let mut webgpu_err = "navigator.gpu is unavailable in this browser".to_string();
        if has_webgpu_api() {
            // web-sys' OffscreenCanvas constructor is fallible (JsValue error).
            match web_sys::OffscreenCanvas::new(w, h) {
                Ok(canvas) => match try_init_webgpu_offscreen(canvas).await {
                    Ok((surface, adapter, size, mode, reason)) => {
                        return Self::finish_init(
                            BackendKind::WebGpu,
                            surface,
                            adapter,
                            size,
                            mode,
                            reason,
                        )
                        .await;
                    }
                    Err(err) => {
                        webgpu_err = err;
                        web_sys::console::warn_1(&wasm_bindgen::JsValue::from_str(&format!(
                            "[ntscrt-web] worker WebGPU unavailable ({webgpu_err}); falling back to WebGL2."
                        )));
                    }
                },
                Err(err) => {
                    webgpu_err = format!("OffscreenCanvas::new({w}x{h}) failed: {err:?}");
                }
            }
        }
        // Fresh canvas for the fallback: a failed WebGPU attempt can leave the
        // first canvas poisoned for getContext("webgl2") — the same reason the
        // on-screen path swaps in a clone.
        let fallback_canvas = web_sys::OffscreenCanvas::new(w, h)
            .map_err(|e| anyhow!("OffscreenCanvas::new({w}x{h}): {e:?}"))?;
        let (surface, adapter, size) = init_webgl2_offscreen(fallback_canvas)
            .await
            .map_err(|gl_err| anyhow!("worker WebGL2 could not start: {gl_err:#}"))?;
        Self::finish_init(
            BackendKind::WebGl2Compat,
            surface,
            adapter,
            size,
            "webgl2-compat",
            Some(format!(
                "WebGPU unavailable ({webgpu_err}); running real NTSCRT in WebGL2 + CPU compatibility mode."
            )),
        )
        .await
    }

    pub fn adapter_info(&self) -> &AdapterInfoSummary {
        &self.adapter_info
    }

    pub fn resize_surface(&mut self, width: u32, height: u32) {
        let (w, h) = (width.max(1), height.max(1));
        if self.surface_size == (w, h) && !self.need_reconfigure {
            return;
        }
        self.surface_size = (w, h);
        self.need_reconfigure = false;
        self.surface.configure(
            &self.device,
            &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: self.surface_format,
                width: w,
                height: h,
                present_mode: wgpu::PresentMode::Fifo,
                desired_maximum_frame_latency: 2,
                alpha_mode: self.surface_alpha_mode,
                color_space: wgpu::SurfaceColorSpace::Auto,
                view_formats: vec![],
            },
        );
    }

    /// Force a fresh swapchain on the next render even when the canvas size is
    /// unchanged. Mobile browsers can silently invalidate the surface on blur /
    /// visibility changes and leave the canvas black with no error; a
    /// reconfigure makes `get_current_texture` hand out a texture the
    /// compositor will actually show again.
    pub fn force_reconfigure(&mut self) {
        self.need_reconfigure = true;
    }

    pub fn set_source_rgba(&mut self, width: u32, height: u32, rgba: Vec<u8>) -> Result<()> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .context("image dimensions overflow")?;
        if rgba.len() != expected {
            return Err(anyhow!("expected {expected} RGBA bytes for {width}x{height}, got {}", rgba.len()));
        }
        if width == 0 || height == 0 {
            return Err(anyhow!("image dimensions must be positive"));
        }
        self.source_id = self.source_id.wrapping_add(1);
        self.source = Some(Image::new(width, height, rgba));
        self.prepared = None;
        self.compat_cache = None;
        // A NEW source is the room again (or a fresh one): any filmed scene
        // is stale, so the next howl_frame recaptures and rebuilds.
        self.howl_scene = None;
        Ok(())
    }

    /// Restart the Digital stage's persisted inter-frame stream. JS calls this
    /// when the source ASSET changes (new image / pattern / video file); the
    /// per-frame video uploads must NOT call it so codec history carries over.
    pub fn reset_digital_state(&mut self) {
        self.digital_renderer = DigitalVideoRenderer::new();
    }

    // ---------------- Screen Loop (Howlaround) ----------------
    // Port of upstream `port/engine/src/howl/feedback.rs` to WebEngine: the
    // TV-picture ring is fed by the same CRT chain the main render uses
    // (upstream keeps a copy; same preset + same parameters = same picture),
    // the camera and blur kernels run as exact CPU ports (`howl::cpu`), and
    // the burned-in counter is omitted (no font files on wasm — upstream
    // also burns in no counter when it finds no font).

    /// The ring's size: a whole, even multiple of the chain input (odd
    /// multiples make the glow shaders' scanlines jitter), about 1280 wide,
    /// at most ~2048. Verbatim from upstream `howl/feedback.rs`.
    fn feedback_size(chain_input: (u32, u32)) -> (u32, u32) {
        let (w, h) = (chain_input.0.max(1), chain_input.1.max(1));
        let mut k = 2u32.max(2 * (640.0 / w as f64).ceil() as u32);
        while k > 1 && w * k > 2048 {
            k -= 1;
        }
        (w * k, h * k)
    }

    /// The Mac reads its meter's mean as if it were BGRA (it's RGBA), so red
    /// and blue trade weights; kept for the same hunting. Verbatim from
    /// upstream `howl/feedback.rs`.
    fn meter_luma(rgba: &[u8]) -> f64 {
        let (mut r, mut g, mut b) = (0u64, 0u64, 0u64);
        for p in rgba.chunks_exact(4) {
            r += p[0] as u64;
            g += p[1] as u64;
            b += p[2] as u64;
        }
        let n = (rgba.len() / 4).max(1) as f64 * 255.0;
        0.299 * (b as f64 / n) + 0.587 * (g as f64 / n) + 0.114 * (r as f64 / n)
    }

    /// Start a Screen Loop: the ring of TV pictures and the feed pipelines.
    /// `chain_input` is the chain input's size (the Downscale's, else the
    /// picture's). Upstream `howl_begin`, minus the compute kernels (the
    /// camera runs on CPU) and the loop's private chain copy (we render the
    /// loop's CRT from the main chain — same preset, same parameters).
    fn howl_begin(&mut self, render: HowlRender, chain_input: (u32, u32)) -> Result<()> {
        let fb = Self::feedback_size(chain_input);
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        let ring: Vec<wgpu::Texture> = (0..=render.settings.delay())
            .map(|_| make_texture(&self.device, fb, usage, "screen loop"))
            .collect();
        // The TV starts dark: nothing has gone round the loop yet.
        let stride = (fb.0 * 4).div_ceil(256) * 256;
        let mut black = vec![0u8; (stride as usize) * fb.1 as usize];
        for line in black.chunks_exact_mut(stride as usize) {
            for px in line[..fb.0 as usize * 4].chunks_exact_mut(4) {
                px.copy_from_slice(&[0, 0, 0, 255]);
            }
        }
        for t in &ring {
            self.queue.write_texture(
                t.as_image_copy(),
                &black,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(fb.1),
                },
                t.size(),
            );
        }
        // The no-CRT feed: nearest-neighbour enlarge into the ring.
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("screen loop blit"),
            source: wgpu::ShaderSource::Wgsl(HOWL_BLIT_WGSL.into()),
        });
        let blit_bgl = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("screen loop blit bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("screen loop blit layout"),
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        });
        let blit_pipe = self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("screen loop blit"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let blit_sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("screen loop sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let lag = render.settings.delay();
        self.howl = Some(HowlState {
            render,
            ring,
            feedback_size: fb,
            chain_input_size: chain_input,
            frame: 0,
            lag,
            exposure: 1.0,
            measured: None,
            blit_pipe,
            blit_bgl,
            blit_sampler,
        });
        Ok(())
    }

    /// Tear the loop down without touching the scene.
    fn howl_drop(&mut self) {
        self.howl = None;
    }

    /// Stop the Screen Loop, restoring the room (the scene the camera was
    /// filming) as the pipeline's source — unless a NEW source arrived while
    /// it ran (then that source stands). JS calls this when the toggle or
    /// the preset turns the loop off.
    pub fn howl_end(&mut self) {
        self.howl_drop();
        self.howl_key.clear();
        if let Some(scene) = self.howl_scene.take() {
            self.source_id = self.source_id.wrapping_add(1);
            self.source = Some(scene);
            self.prepared = None;
            self.compat_cache = None;
        }
    }

    /// Read a texture back as RGBA8 pixels (the export's readback path).
    async fn read_texture_image(&mut self, tex: &wgpu::Texture) -> Result<Image> {
        let (w, h) = (tex.width(), tex.height());
        let row_bytes = w * 4;
        let stride = row_bytes.div_ceil(256) * 256;
        let need_bytes = (stride as u64) * (h as u64);
        if !self.export_read_buf.as_ref().is_some_and(|(sz, _)| *sz == need_bytes) {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("screen loop readback"),
                size: need_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            self.export_read_buf = Some((need_bytes, buf));
        }
        let read_buf = &self.export_read_buf.as_ref().unwrap().1;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("screen loop readback"),
        });
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: read_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(h),
                },
            },
            tex.size(),
        );
        self.queue.submit([enc.finish()]);

        let (tx, rx) = oneshot::channel();
        read_buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let map_res = rx.await.map_err(|_| anyhow!("readback channel cancelled"))?;
        map_res.map_err(|e| anyhow!("GPU buffer readback failed: {e:?}"))?;

        let data = read_buf
            .slice(..)
            .get_mapped_range()
            .map_err(|e| anyhow!("GPU buffer map failed: {e:?}"))?;
        let mut rgba = Vec::with_capacity((row_bytes * h) as usize);
        if stride == row_bytes {
            rgba.extend_from_slice(&data[..(row_bytes * h) as usize]);
        } else {
            for line in data.chunks(stride as usize) {
                rgba.extend_from_slice(&line[..row_bytes as usize]);
            }
        }
        drop(data);
        read_buf.unmap();
        Ok(Image::new(w, h, rgba))
    }

    /// What the camera sees `time` seconds into the render: the room with
    /// the TV in it, showing the picture from `lag` frames ago — the CPU
    /// port of upstream's `howl_camera` — set as the pipeline's source (its
    /// `set_source` in the run-up and per export frame).
    async fn howl_camera(&mut self, time: f64) -> Result<()> {
        let (fb, chain_h, ring_tex) = {
            let h = self.howl.as_ref().context("no Screen Loop running")?;
            let n = h.ring.len();
            let slot = ((h.frame as i64 - h.lag as i64).rem_euclid(n as i64)) as usize;
            (h.feedback_size, h.chain_input_size.1, h.ring[slot].clone())
        };
        let mut tv = self.read_texture_image(&ring_tex).await?;
        let scene = self.howl_scene.as_ref().context("Screen Loop scene missing")?;
        let (settings, length, exposure) = {
            let h = self.howl.as_ref().expect("running");
            (h.render.settings.clone(), h.render.length, h.exposure)
        };
        let aspect = scene.width as f64 / scene.height.max(1) as f64;
        // A render repeated in passes replays a one-way move each pass; a
        // seamless loop repeats by itself. Defined for negative `t` too
        // (the run-up films the motion that leads into the tunnel).
        let l = length.max(0.1);
        let t = if time >= 0.0 && !settings.looped() {
            time % l
        } else {
            time
        };
        let pose = settings.pose(t, l);
        // Defocus, in the TV picture's own pixels: a camera blur of `sigma`
        // chain-input lines is that over the screen's size in the frame.
        let sigma_lines = 2.5 * settings.get("focus");
        let k = fb.1 as f64 / chain_h.max(1) as f64;
        let sigma = (sigma_lines * k / pose.zoom.min(1.0).max(0.25)).min(24.0);
        if settings.tv_in_view() && sigma > 0.3 {
            howl::cpu::blur(&mut tv.rgba, fb.0, fb.1, sigma);
        }
        // White balance: red against blue, keeping luminance where it was.
        let wb = 0.07 * settings.get("color_drift");
        let (r, b) = (1.0 + wb, 1.0 - wb);
        let luma = 0.299 * r + 0.587 + 0.114 * b;
        let hue = settings.get("hue_drift") * std::f64::consts::PI / 180.0;
        let params = howl::cpu::CameraParams {
            screen: HowlSettings::screen(&pose, aspect),
            aspect,
            zoom: pose.zoom,
            brightness: settings.get("brightness"),
            contrast: settings.get("contrast"),
            balance: [r / luma, 1.0 / luma, b / luma],
            hue_cos: hue.cos(),
            hue_sin: hue.sin(),
            exposure,
            tv_in_view: settings.tv_in_view(),
            key: if settings.tv_in_view() { settings.get("key") } else { 0.0 },
            key_invert: settings.get("key_invert") >= 0.5,
        };
        let camera = howl::cpu::camera(scene, &tv, &params);
        let measured = if settings.get("auto_exposure") > 0.0 {
            Some((Self::meter_luma(&scene.rgba), Self::meter_luma(&camera.rgba)))
        } else {
            None
        };
        if let Some(h) = self.howl.as_mut() {
            h.measured = measured;
        }
        // What the whole pipeline now films (upstream's `set_source`).
        self.source_id = self.source_id.wrapping_add(1);
        self.source = Some(camera);
        self.prepared = None;
        self.compat_cache = None;
        Ok(())
    }

    /// One frame has gone round: rotate the loop, and let the auto exposure
    /// react to what it measured, a frame late (which is what makes it
    /// hunt). Upstream `howl_advance`.
    fn howl_advance(&mut self) {
        let Some(h) = self.howl.as_mut() else { return };
        if let Some((scene, seen)) = h.measured.take() {
            let rate = 0.6 * h.render.settings.get("auto_exposure");
            h.exposure = (h.exposure * (scene.max(0.02) / seen.max(0.02)).powf(rate)).clamp(0.25, 4.0);
        }
        h.frame += 1;
    }

    /// Draw this frame's TV picture (the chain input through the CRT chain,
    /// or enlarged with hard edges without it) into the ring, then advance —
    /// the side-tap upstream's `render_export` calls `howl_feed` for,
    /// inserted after Downscale + Glitch and before the main CRT pass.
    fn howl_feed(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        chain_input: &wgpu::Texture,
        cfg: &RenderConfig,
    ) -> Result<()> {
        let (target, size, blit_pipe, blit_bgl, blit_sampler) = {
            let Some(h) = self.howl.as_ref() else { return Ok(()) };
            let n = h.ring.len();
            let slot = (h.frame as i64).rem_euclid(n as i64) as usize;
            (
                h.ring[slot].clone(),
                h.feedback_size,
                h.blit_pipe.clone(),
                h.blit_bgl.clone(),
                h.blit_sampler.clone(),
            )
        };
        let shader = cfg
            .shader
            .as_ref()
            .filter(|s| s.enabled && s.preset.is_some());
        let mut fed = false;
        if let Some(scfg) = shader {
            if let Some(loaded) = self.chain.as_mut() {
                // Keyframed values reach the loop's picture too — the same
                // parameter update the main CRT pass does.
                let mut next = loaded.defaults.clone();
                if let Some(overrides) = &scfg.params {
                    for (k, v) in overrides {
                        if v.is_finite() {
                            next.insert(k.clone(), *v);
                        }
                    }
                }
                loaded.chain.parameters().update_parameters(|map| {
                    for (k, v) in &next {
                        map.insert(k.as_str().into(), *v);
                    }
                });
                let view = target.create_view(&Default::default());
                let sz = Size::new(size.0, size.1);
                loaded
                    .chain
                    .frame(
                        chain_input,
                        &Viewport {
                            x: 0.0,
                            y: 0.0,
                            mvp: None,
                            output: WgpuOutputView::new_from_raw(&view, sz, target.format()),
                            size: sz,
                        },
                        enc,
                        cfg.frame.unwrap_or(0),
                        None,
                    )
                    .map_err(|e| anyhow!("Screen Loop CRT: {e}"))?;
                fed = true;
            }
        }
        if !fed {
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("screen loop feed"),
                layout: &blit_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(
                            &chain_input.create_view(&Default::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&blit_sampler),
                    },
                ],
            });
            let view = target.create_view(&Default::default());
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("screen loop feed"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&blit_pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        self.howl_advance();
        Ok(())
    }

    /// Copy the latest TV picture into every slot of the ring — the run-up's
    /// switch to the real delay (upstream `howl_fill_history`).
    fn howl_fill_history(&mut self) {
        let Some(h) = self.howl.as_ref() else { return };
        let n = h.ring.len();
        let latest = (h.frame + n - 1) % n;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("screen loop fill"),
        });
        for (i, slot) in h.ring.iter().enumerate() {
            if i != latest {
                enc.copy_texture_to_texture(
                    h.ring[latest].as_image_copy(),
                    slot.as_image_copy(),
                    slot.size(),
                );
            }
        }
        self.queue.submit([enc.finish()]);
    }

    /// The run-up before the first frame: `build` trips round the loop at
    /// one frame each, then `settle` frames at the real delay (upstream
    /// `howl_run_up`; iteration counts capped for the browser's main
    /// thread — a desktop draft would run the full plan).
    async fn howl_run_up(&mut self, cfg: &RenderConfig) -> Result<()> {
        let (settings, aspect, chain_h) = {
            let h = self.howl.as_ref().context("no Screen Loop running")?;
            let scene = self
                .howl_scene
                .as_ref()
                .context("Screen Loop scene missing")?;
            (
                h.render.settings.clone(),
                scene.width as f64 / scene.height.max(1) as f64,
                h.chain_input_size.1,
            )
        };
        let (plan_build, plan_settle) = settings.run_up_plan(aspect, chain_h);
        let build = plan_build.min(72);
        let delay = settings.delay();
        let settle = plan_settle.min(96 - build);
        let frames = build + settle;
        for k in 0..frames {
            if k == build && build > 0 && delay > 1 {
                self.howl_fill_history();
            }
            if let Some(h) = self.howl.as_mut() {
                h.lag = if k < build { 1 } else { delay };
            }
            // Before the first frame, so the tunnel already carries the
            // motion that leads into it (upstream films at negative time).
            self.howl_camera((k as f64 - frames as f64) / 60.0).await?;
            let mut icfg = cfg.clone();
            icfg.frame = Some(100_000 + k);
            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("screen loop run-up"),
            });
            self.encode_pipeline(&mut enc, &icfg, false)?;
            self.queue.submit([enc.finish()]);
        }
        if let Some(h) = self.howl.as_mut() {
            h.lag = delay;
        }
        Ok(())
    }

    /// One JS call: (re)build the loop when its settings, look, size, or
    /// scene changed — running the tunnel build — then film the scene at
    /// `time` and set the camera's picture as the pipeline's source. The
    /// caller renders immediately after. Returns `{ rebuilt, ms }`.
    pub async fn howl_frame(&mut self, cfg_json: &str, time: f64) -> Result<serde_json::Value> {
        let cfg: RenderConfig = serde_json::from_str(cfg_json).context("Screen Loop config")?;
        // Clone so `cfg` stays whole for howl_run_up's own encode passes.
        let Some(hc) = cfg.howl.clone().filter(|h| h.enabled) else {
            if self.howl.is_some() {
                self.howl_end();
            }
            return Ok(serde_json::json!({ "rebuilt": false, "ms": 0 }));
        };
        if self.source.is_none() {
            anyhow::bail!("Screen Loop needs a source image");
        }
        if self.howl_scene.is_none() {
            // The room the camera films: the source as it arrived (the
            // pipeline's source becomes the camera's picture each frame).
            self.howl_scene = self.source.clone();
            self.howl_scene_id = self.source_id;
        }
        let values = howl::migrated(&hc.values.unwrap_or_default());
        let settings = HowlSettings::new(&values);
        let seconds = hc.seconds.unwrap_or(5.0).clamp(0.5, 60.0);
        // The chain input's size, mirroring encode_pipeline's own choice.
        let (src_w, src_h) = {
            let scene = self.howl_scene.as_ref().expect("scene");
            (scene.width, scene.height)
        };
        let crop = parse_crop(cfg.crop.as_ref());
        let cropped = match crop {
            Some(c) => {
                let (_, _, w, h) = c.rect(src_w, src_h);
                (w, h)
            }
            None => (src_w, src_h),
        };
        let version = cfg.version.unwrap_or(4);
        let digital = parse_digital(cfg.digital.as_ref(), version);
        let one_field = digital.as_ref().is_some_and(|d| d.fields() == FieldMode::OneField);
        let spec = parse_downscale(cfg.downscale.as_ref(), cropped, one_field);
        let chain_input = match spec {
            Some(s) => (s.width, s.height),
            None => cropped,
        };
        let shader_key = cfg
            .shader
            .as_ref()
            .filter(|s| s.enabled && s.preset.is_some())
            .map(|s| format!("{:?}|{:?}", s.preset, s.params))
            .unwrap_or_default();
        let key = format!(
            "{settings:?}|{shader_key}|{spec:?}|{chain_input:?}|{seconds}|{}",
            self.howl_scene_id
        );
        let t0 = now_ms();
        let mut rebuilt = false;
        if self.howl.is_none() || self.howl_key != key {
            self.howl_drop(); // the scene stays: it's the room, not a camera frame
            self.howl_begin(HowlRender { settings, length: seconds }, chain_input)?;
            self.howl_run_up(&cfg).await?;
            self.howl_key = key;
            rebuilt = true;
        }
        self.howl_camera(time).await?;
        Ok(serde_json::json!({ "rebuilt": rebuilt, "ms": (now_ms() - t0).round() }))
    }

    pub fn load_shader_pack(&mut self, id: String, bytes: &[u8]) -> Result<Vec<ShaderParamMeta>> {
        self.clear_gpu_error();
        // Already the active pack — nothing to compile (the JS pre-check
        // normally lands here; a racing double-load can too).
        if let Some(active) = self.chain.as_ref() {
            if active.id == id {
                return Ok(active.params_meta.clone());
            }
        }
        // Cache hit: swap the previously active pack back in (kept for
        // instant switches) and return — no decode, no compile.
        if let Some(cached) = self.shader_cache.remove(&id) {
            if let Some(prev) = self.chain.take() {
                self.shader_cache.insert(prev.id.clone(), prev);
            }
            let meta = cached.params_meta.clone();
            self.chain = Some(cached);
            return Ok(meta);
        }
        let pack: ShaderPresetPack =
            rmp_serde::from_slice(bytes).map_err(|e| anyhow!("decode {id}.wgsl.slangpkg: {e}"))?;
        let (defaults, params_meta) = extract_pack_params(&pack, &id);

        let mut cmd = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("librashader init"),
        });
        let chain = FilterChainWgpu::load_from_pack_deferred(
            pack,
            &self.device,
            &self.queue,
            &mut cmd,
            Some(&FilterChainOptionsWgpu {
                enable_cache: false,
                force_no_mipmaps: self.backend_kind == BackendKind::WebGl2Compat,
                adapter_info: None,
            }),
        )
        .map_err(|e| {
            self.chain = None;
            if self.backend_kind == BackendKind::WebGl2Compat {
                anyhow!("CRT shader '{id}' failed to compile on WebGL2 ({e}). Try a lighter shader or turn CRT off.")
            } else {
                anyhow!("load CRT shader '{id}': {e}")
            }
        })?;
        self.queue.submit([cmd.finish()]);

        // Catch validation errors raised during `create_shader_module` /
        // `create_render_pipeline` right away instead of keeping an invalid
        // pipeline that later fails with `set_pipeline ... is invalid`.
        if let Some(err) = self.take_gpu_error() {
            self.chain = None;
            let label = if self.backend_kind == BackendKind::WebGl2Compat { "WebGL2" } else { "WebGPU" };
            return Err(anyhow!("CRT shader '{id}' failed {label} pipeline validation: {err}"));
        }

        chain.parameters().update_parameters(|map| {
            for (k, v) in &defaults {
                map.insert(k.as_str().into(), *v);
            }
        });

        // Keep the pack we're replacing in the cache so switching back to
        // it later is an instant swap, not another multi-second compile.
        if let Some(prev) = self.chain.take() {
            if prev.id != id {
                self.shader_cache.insert(prev.id.clone(), prev);
            }
        }
        self.chain = Some(LoadedChain { id, chain, defaults, params_meta: params_meta.clone() });
        Ok(params_meta)
    }

    pub fn ntsc_chroma_meter(&self) -> f64 {
        self.last_chroma_meter
    }

    /// `[read, effect]` chroma probes (mean |i|+|q| x255) from the last NTSC
    /// apply; [-1,-1] when NTSC is off.
    pub fn ntsc_chroma_probes(&self) -> [f64; 2] {
        self.last_ntsc_probes
    }

    /// Stage bisect: run the NTSC apply once per stage-variant (each disables
    /// exactly one chroma-affecting stage) on the raw source image and return a
    /// JSON array of `{ label, iq }` where iq = mean |i|+|q| x255 after the
    /// effect. The variant whose iq jumps back up names the stage that eats
    /// chroma in the live pipeline.
    pub fn ntsc_bisect(&mut self, settings_json: &str, frame: usize) -> Result<String> {
        let src = self.source.clone().context("no source image loaded")?;
        let base: Value = serde_json::from_str(settings_json)
            .map_err(|e| anyhow!("ntsc settings: {e}"))?;

        let mut variants: Vec<(String, Value)> = Vec::new();
        variants.push(("baseline".into(), base.clone()));
        let mut push = |variants: &mut Vec<(String, Value)>, label: &str, edits: &[(&str, Value)]| {
            let mut v = base.clone();
            if let Some(obj) = v.as_object_mut() {
                for (k, val) in edits {
                    obj.insert((*k).into(), val.clone());
                }
            }
            variants.push((label.into(), v));
        };
        push(&mut variants, "lowpass-in off", &[("chroma_lowpass_in", Value::from(0))]);
        push(&mut variants, "lowpass-out off", &[("chroma_lowpass_out", Value::from(0))]);
        push(&mut variants, "vert-blend off", &[("vhs_chroma_vert_blend", Value::from(false))]);
        push(
            &mut variants,
            "delay off",
            &[
                ("chroma_delay_horizontal", Value::from(0.0)),
                ("chroma_delay_vertical", Value::from(0)),
            ],
        );
        push(
            &mut variants,
            "phase-err off",
            &[
                ("chroma_phase_error", Value::from(0.0)),
                ("chroma_phase_noise_intensity", Value::from(0.0)),
            ],
        );
        push(&mut variants, "demod=Box", &[("chroma_demodulation", Value::from(0))]);
        push(&mut variants, "demod=1line", &[("chroma_demodulation", Value::from(2))]);
        push(&mut variants, "demod=2line", &[("chroma_demodulation", Value::from(3))]);
        push(&mut variants, "phase=0deg", &[("video_scanline_phase_shift", Value::from(0))]);
        push(&mut variants, "luma-filter off", &[("input_luma_filter", Value::from(0))]);
        push(&mut variants, "filter=ConstK", &[("filter_type", Value::from(0))]);
        push(&mut variants, "field=Both", &[("use_field", Value::from(3))]);
        push(&mut variants, "field=Alternating", &[("use_field", Value::from(0))]);
        push(&mut variants, "chroma-noise off", &[("chroma_noise", Value::from(false))]);
        push(
            &mut variants,
            "all-reducers off",
            &[
                ("chroma_lowpass_in", Value::from(0)),
                ("chroma_lowpass_out", Value::from(0)),
                ("vhs_chroma_vert_blend", Value::from(false)),
                ("chroma_delay_horizontal", Value::from(0.0)),
                ("chroma_delay_vertical", Value::from(0)),
                ("chroma_phase_error", Value::from(0.0)),
                ("chroma_phase_noise_intensity", Value::from(0.0)),
            ],
        );

        let mut out = Vec::new();
        for (label, v) in variants {
            let json = serde_json::to_string(&v).map_err(|e| anyhow!("variant json: {e}"))?;
            let mut img = src.clone();
            let (_read, eff) = apply_ntsc_inplace(&mut img, &json, frame, &mut self.yiq_scratch)?;
            out.push(serde_json::json!({ "label": label, "iq": eff * 255.0 }));
        }
        serde_json::to_string(&out).map_err(|e| anyhow!("bisect result: {e}"))
    }

    pub fn loaded_shader_id(&self) -> Option<&str> {
        self.chain.as_ref().map(|c| c.id.as_str())
    }

    fn clear_gpu_error(&self) {
        if let Ok(mut g) = self.last_gpu_error.lock() {
            if let Some(msg) = g.take() {
                drop(g);
                if let Ok(mut p) = self.prior_gpu_error.lock() {
                    *p = Some(msg);
                }
            }
        }
    }

    fn take_gpu_error(&self) -> Option<String> {
        self.last_gpu_error.lock().ok().and_then(|mut g| g.take())
    }

    /// Consume the archived root cause (for error reports), when it differs
    /// from the error being reported.
    fn prior_note(&self, current: &str) -> String {
        match self.take_prior_gpu_error() {
            Some(p) if p != current => format!(" (earlier root cause: {p})"),
            _ => String::new(),
        }
    }

    fn take_prior_gpu_error(&self) -> Option<String> {
        self.prior_gpu_error.lock().ok().and_then(|mut g| g.take())
    }

    /// Sticky device-capability fallbacks, armed from the archived root error
    /// at the top of every pipeline encode (callers clear first, so the root
    /// sits in `prior` by then).
    fn arm_gpu_fallbacks(&mut self) {
        let msg = self
            .prior_gpu_error
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .or_else(|| self.last_gpu_error.lock().ok().and_then(|g| g.clone()));
        let Some(msg) = msg else { return };
        if !self.glitch_gpu_broken && msg.contains("glitch") {
            self.glitch_gpu_broken = true;
            web_sys::console::warn_1(&wasm_bindgen::JsValue::from_str(&format!(
                "[ntscrt-web] glitch compute pipelines unusable on this device ({msg}) — routing Glitch/TV through the CPU port."
            )));
        }
    }

    fn dispatch_downscale(
        &self,
        enc: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        src: &wgpu::Texture,
        dst: &wgpu::Texture,
        uniform: &[u32],
        grid: (u32, u32),
    ) {
        let bytes: Vec<u8> = uniform.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, &bytes);
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src.create_view(&Default::default())),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&dst.create_view(&Default::default())),
                },
                wgpu::BindGroupEntry { binding: 2, resource: buffer.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("downscale"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(grid.0.div_ceil(8), grid.1.div_ceil(8), 1);
    }

    fn run_downscale_gpu(
        &self,
        enc: &mut wgpu::CommandEncoder,
        gc: &GpuCompute,
        src: &wgpu::Texture,
        spec: DownscaleSpec,
    ) -> wgpu::Texture {
        let usage = wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let dst = make_texture(&self.device, (spec.width, spec.height), usage, "downscaled");
        let (sw, sh) = (src.width(), src.height());
        let sep = match spec.method {
            DownscaleMethod::NearestAA => Some(0),
            DownscaleMethod::Bilinear => Some(1),
            DownscaleMethod::Bicubic => Some(2),
            DownscaleMethod::Lanczos => Some(3),
            DownscaleMethod::Nearest | DownscaleMethod::Area => None,
        };
        match sep {
            None => {
                let pipe = if spec.method == DownscaleMethod::Nearest {
                    &gc.nearest_pipe
                } else {
                    &gc.area_pipe
                };
                self.dispatch_downscale(
                    enc,
                    pipe,
                    src,
                    &dst,
                    &[sw, sh, spec.width, spec.height],
                    (spec.width, spec.height),
                );
            }
            Some(kind) => {
                let mid = make_texture(&self.device, (spec.width, sh), usage, "downscale mid");
                self.dispatch_downscale(
                    enc,
                    &gc.separable_pipe,
                    src,
                    &mid,
                    &[sw, sh, spec.width, spec.height, kind, 0, 0, 0],
                    (spec.width, sh),
                );
                self.dispatch_downscale(
                    enc,
                    &gc.separable_pipe,
                    &mid,
                    &dst,
                    &[sw, sh, spec.width, spec.height, kind, 1, 0, 0],
                    (spec.width, spec.height),
                );
            }
        }
        dst
    }

    /// Execute the complete pipeline into `enc` and return:
    /// (rendered_output_tex_or_cpu, cropped_original_tex, stats).
    fn encode_pipeline(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        cfg: &RenderConfig,
        want_cpu_out: bool,
    ) -> Result<(PipelineOut, wgpu::Texture, RenderStats)> {
        self.arm_gpu_fallbacks();
        let (source_width, source_height) = {
            let src_ref = self.source.as_ref().context("no source image loaded")?;
            (src_ref.width, src_ref.height)
        };
        let version = cfg.version.unwrap_or(4);
        let frame = cfg.frame.unwrap_or(0);
        let need_compare = cfg.compare_split.unwrap_or(-1.0) >= 0.0;
        let max_dim = self.device.limits().max_texture_dimension_2d.min(4096);
        let is_compat = self.backend_kind == BackendKind::WebGl2Compat;

        let crop = parse_crop(cfg.crop.as_ref());
        let crop_key = format!("{crop:?}");

        let digital = parse_digital(cfg.digital.as_ref(), version);
        let one_field = digital.as_ref().is_some_and(|d| d.fields() == FieldMode::OneField);
        let digital_json = digital
            .as_ref()
            .map(|d| serde_json::to_string(&d.values).unwrap_or_default())
            .unwrap_or_default();

        let ntsc_json = cfg.ntsc.as_ref().and_then(|n| {
            if !n.enabled {
                return None;
            }
            let mut merged = ntsc_default_values();
            if let Some(overrides) = &n.settings {
                for (k, v) in overrides {
                    merged.insert(k.clone(), v.clone());
                }
            }
            Some(ntsc_values_json(&merged))
        });

        let key = PreparedKey {
            source_id: self.source_id,
            crop_key,
            digital_json,
            ntsc_json: ntsc_json.clone(),
            frame: if ntsc_json.is_some() || digital.is_some() { frame } else { 0 },
            stage_cap: if want_cpu_out { 0 } else { cfg.stage_cap.unwrap_or(0) },
        };

        let mut active_stages: Vec<String> = Vec::new();
        if crop.is_some() {
            active_stages.push("Crop".into());
        }
        if digital.is_some() {
            active_stages.push("Digital Video".into());
        }
        if ntsc_json.is_some() {
            active_stages.push("NTSC".into());
        }

        let tex_usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC;

        // Parsed before the prepare block: the CPU-copy decision below must
        // know whether the (possibly CPU-routed) glitch stage will need it.
        let glitch_parsed = parse_glitch(cfg.glitch.as_ref(), version);

        // Reuse cached CPU output unless source/crop/digital/ntsc/frame changed.
        if self.prepared.as_ref().map(|p| &p.key) != Some(&key) {
            let t0 = now_ms();
            let has_cpu_effect = digital.is_some() || ntsc_json.is_some();

            let (cropped_size, cropped_tex, processed_tex, processed_cpu, same_as_source) =
                if crop.is_none() && !has_cpu_effect {
                    let src_ref = self.source.as_ref().context("no source image loaded")?;
                    let processed_tex = upload_rgba_into(
                        &self.device,
                        &self.queue,
                        &mut self.tex_processed,
                        src_ref,
                        tex_usage,
                        "cpu processed",
                    );
                    let cropped_tex = if need_compare { Some(processed_tex.clone()) } else { None };
                    // No CPU copy in this branch: the compat stage reads the raw
                    // source directly (no crop/digital/ntsc here), so cloning the
                    // full frame on every video preview would be wasted work.
                    let cpu: Option<Image> = None;
                    if self.prepare_tick % 3 == 0 {
                        self.last_chroma_meter = mean_chroma_span(&src_ref.rgba);
                    }
                    self.last_ntsc_probes = [-1.0, -1.0];
                    ((source_width, source_height), cropped_tex, processed_tex, cpu, true)
                } else {
                    let mut processed_img = {
                        let src_ref = self.source.as_ref().context("no source image loaded")?;
                        match crop {
                            Some(ref c) => c.apply(src_ref),
                            None => src_ref.clone(),
                        }
                    };
                    // Interactive preview cap (RenderConfig::stage_cap): the
                    // Digital + NTSC stage runs at this image's resolution, so
                    // a 1920px source would re-run the whole YIQ pipeline on
                    // every slider tick. JS sets the cap only while an
                    // NTSC/Digital slider is dragged; exports never see it
                    // (want_cpu_out guard) and pointer-up re-renders full
                    // quality via the key's stage_cap field.
                    if let Some(cap) = cfg.stage_cap.filter(|&c| c > 0 && !want_cpu_out) {
                        let (mw, mh) = (processed_img.width, processed_img.height);
                        if mw > cap || mh > cap {
                            let k = f64::from(cap) / f64::from(mw.max(mh));
                            let nw = (((mw as f64 * k) as u32).max(2)) & !1;
                            let nh = (((mh as f64 * k) as u32).max(2)) & !1;
                            processed_img = cpu_compute::downscale_area(&processed_img, nw, nh);
                        }
                    }
                    let cropped_size = (processed_img.width, processed_img.height);
                    let pre_cropped_tex = if need_compare && has_cpu_effect {
                        Some(upload_rgba_into(
                            &self.device,
                            &self.queue,
                            &mut self.tex_cropped,
                            &processed_img,
                            tex_usage,
                            "cropped source",
                        ))
                    } else {
                        None
                    };

                    let downscale_for_cap = parse_downscale(cfg.downscale.as_ref(), cropped_size, one_field);
                    if let Some(ref d_settings) = digital {
                        let cap = match downscale_for_cap {
                            Some(ds) => (ds.width as usize, ds.picture_height() as usize),
                            None => DigitalVideoRenderer::capture_size(
                                processed_img.width as usize,
                                processed_img.height as usize,
                                (processed_img.width as usize).min(1280),
                            ),
                        };
                        // Persist the Digital stream across renders (inter-frame
                        // codec state — smear/datamosh history — like upstream's
                        // one renderer per consumer). Restart only when the pixels
                        // feeding the stage change identity: JS calls
                        // reset_digital_state() on a new asset, and a crop
                        // pan/zoom/ratio change shows up as a new crop_key.
                        // The interactive stage cap (slider drag) swaps the
                        // input resolution too — a codec stream cannot span
                        // two sizes — so it joins the key.
                        // Per-frame video uploads keep the stream alive.
                        let digital_input_key = format!("{}@{}", key.crop_key, key.stage_cap);
                        if self.digital_crop_key != digital_input_key {
                            self.digital_renderer = DigitalVideoRenderer::new();
                            self.digital_crop_key = digital_input_key;
                        }
                        // Upstream sends re-runs longer than 6 captures to a background
                        // thread (DIGITAL_BACKGROUND_ABOVE); wasm has none, so cap the
                        // synchronous re-run here. Without the cap a high Frame index
                        // (e.g. left over from a video export) makes every Digital
                        // render re-code up to `keyframe_every` captures on the main
                        // thread: changing a preset then freezes the tab and the whole
                        // browser. Past the cap the stage codes only this capture,
                        // exactly like upstream's interim preview. Stills at Frame 0
                        // stay on the full exact path (re-run length 0 <= 6).
                        self.digital_renderer.defer_rerun_above = Some(6);
                        self.digital_renderer.process(
                            frame as i64,
                            &mut processed_img.rgba,
                            processed_img.width as usize,
                            processed_img.height as usize,
                            processed_img.width as usize * 4,
                            cap,
                            30.0,
                            d_settings,
                            None,
                            None,
                        );
                    }

                    if let Some(ref json) = ntsc_json {
                        let (p_read, p_effect) =
                            apply_ntsc_inplace(&mut processed_img, json, frame, &mut self.yiq_scratch)?;
                        self.last_ntsc_probes = [p_read * 255.0, p_effect * 255.0];
                    } else {
                        self.last_ntsc_probes = [-1.0, -1.0];
                    }
                    if self.prepare_tick % 3 == 0 {
                        self.last_chroma_meter = mean_chroma_span(&processed_img.rgba);
                    }

                    let processed_tex = upload_rgba_into(
                        &self.device,
                        &self.queue,
                        &mut self.tex_processed,
                        &processed_img,
                        tex_usage,
                        "cpu processed",
                    );
                    let cropped_tex = if !has_cpu_effect && need_compare {
                        Some(processed_tex.clone())
                    } else {
                        pre_cropped_tex
                    };
                    // Keep a CPU copy when the glitch compute route is broken
                    // on this device — the compat stage below needs pixels.
                    let cpu = if is_compat || (self.glitch_gpu_broken && glitch_parsed.is_some()) {
                        Some(processed_img)
                    } else {
                        None
                    };
                    (cropped_size, cropped_tex, processed_tex, cpu, !has_cpu_effect)
                };

            self.last_cpu_ms = now_ms() - t0;
            self.prepared = Some(PreparedTextures {
                key: key.clone(),
                cropped: cropped_tex,
                processed: processed_tex,
                processed_cpu,
                cropped_size,
                same_as_source,
            });
            self.compat_cache = None;
            self.prepare_tick = self.prepare_tick.wrapping_add(1);
        }

        // Lazily upload the untouched cropped source only if Compare mode is turned on.
        if need_compare && self.prepared.as_ref().is_some_and(|p| p.cropped.is_none()) {
            let same = self.prepared.as_ref().unwrap().same_as_source;
            let tex = if same {
                self.prepared.as_ref().unwrap().processed.clone()
            } else {
                let src_ref = self.source.as_ref().context("no source image loaded")?;
                let tmp = crop.as_ref().map(|c| c.apply(src_ref));
                let img_ref = tmp.as_ref().unwrap_or(src_ref);
                upload_rgba_into(
                    &self.device,
                    &self.queue,
                    &mut self.tex_cropped,
                    img_ref,
                    tex_usage,
                    "cropped source",
                )
            };
            self.prepared.as_mut().unwrap().cropped = Some(tex);
        }

        let (cropped_size, cropped_tex, processed_tex) = {
            let prep = self.prepared.as_ref().expect("prepared");
            let orig = prep.cropped.as_ref().unwrap_or(&prep.processed).clone();
            (prep.cropped_size, orig, prep.processed.clone())
        };
        let downscale_spec = parse_downscale(cfg.downscale.as_ref(), cropped_size, one_field);

        let mut total_cpu_ms = self.last_cpu_ms;
        // Downscale + VCR + Glitch / TV Receiver stage:
        // GPU WGSL compute on WebGPU; exact 1:1 CPU WASM ports on WebGL2
        // compat mode — and on any device whose glitch compute pipelines
        // couldn't be built (armed from the root error at encode entry).
        let (chain_input_tex, input_size, chain_input_cpu): (wgpu::Texture, (u32, u32), Option<Image>) =
            if is_compat || (self.glitch_gpu_broken && glitch_parsed.is_some()) {
            let ds_key = format!("{downscale_spec:?}");
            let gl_key = glitch_parsed
                .as_ref()
                .map(|(s, t)| format!("{t}|{version}|{}", serde_json::to_string(&s.values).unwrap_or_default()))
                .unwrap_or_default();

            let cache_hit = self.compat_cache.as_ref().is_some_and(|c| {
                c.prepared_key == key && c.downscale_key == ds_key && c.glitch_key == gl_key
            });
            if !cache_hit {
                let t1 = now_ms();
                let mut img = match self.prepared.as_ref().and_then(|p| p.processed_cpu.as_ref()) {
                    Some(cpu) => cpu.clone(),
                    // A no-effect prepare stores no CPU copy — the raw source is
                    // the stage input (that branch is crop-free by construction).
                    None => self
                        .source
                        .as_ref()
                        .context("compat stage: no source image loaded")?
                        .clone(),
                };
                let mut stages = Vec::new();
                if let Some(spec) = downscale_spec {
                    stages.push("Downscale".into());
                    img = cpu_compute::downscale(&img, spec);
                }
                if let Some((glitch_settings, time)) = glitch_parsed {
                    let (w, h) = (img.width, img.height);
                    if glitch_settings.vcr() {
                        let generations = glitch_settings.get("tape_generation").round().clamp(0.0, 3.0) as u64;
                        let needs = vcr::stage_bytes(w as u64, h as u64, generations);
                        if needs > VCR_CPU_LIMIT_BYTES {
                            return Err(anyhow!(
                                "VCR needs ~{} MB in CPU compatibility mode at {w}x{h} (limit {} MB). Enable a smaller Downscale width (e.g. 256-480 px), reduce Tape generation, or turn VCR off.",
                                (needs >> 20).max(1),
                                VCR_CPU_LIMIT_BYTES >> 20
                            ));
                        }
                        stages.push("VCR".into());
                    }
                    stages.push("Glitch / TV".into());
                    self.glitch_renderer.background = false;
                    let plan = self.glitch_renderer.plan(
                        Raster::new(w as usize, h as usize),
                        &GlitchFrame { settings: glitch_settings, time, history: None },
                    );
                    img = cpu_compute::run_glitch_with_scratch(&img, &plan, &mut self.cpu_scratch);
                }
                let tex = upload_rgba_into(
                    &self.device,
                    &self.queue,
                    &mut self.tex_compat,
                    &img,
                    tex_usage,
                    "compat stage out",
                );
                let stage_ms = now_ms() - t1;
                self.compat_cache = Some(CompatStageCache {
                    prepared_key: key,
                    downscale_key: ds_key,
                    glitch_key: gl_key,
                    result: img,
                    tex,
                    active_stages: stages,
                    stage_ms,
                });
            }
            let cached = self.compat_cache.as_ref().expect("compat cache");
            active_stages.extend(cached.active_stages.iter().cloned());
            total_cpu_ms += cached.stage_ms;
            let cpu_out = if want_cpu_out { Some(cached.result.clone()) } else { None };
            (cached.tex.clone(), (cached.result.width, cached.result.height), cpu_out)
        } else {
            let mut chain_input = processed_tex;
            let gc = self.gpu_compute.as_ref().expect("webgpu compute");
            if let Some(spec) = downscale_spec {
                active_stages.push("Downscale".into());
                chain_input = self.run_downscale_gpu(enc, gc, &chain_input, spec);
            }
            if let Some((glitch_settings, time)) = glitch_parsed {
                let (w, h) = (chain_input.width(), chain_input.height());
                if glitch_settings.vcr() {
                    let generations = glitch_settings.get("tape_generation").round().clamp(0.0, 3.0) as u64;
                    let needs = vcr::stage_bytes(w as u64, h as u64, generations);
                    let one = vcr::largest_buffer(h as u64);
                    let lim = self.device.limits();
                    let limit_bytes = VCR_LIMIT_BYTES.min(lim.max_buffer_size);
                    if needs > limit_bytes
                        || one > lim.max_buffer_size
                        || one > lim.max_storage_buffer_binding_size as u64
                    {
                        return Err(anyhow!(
                            "VCR needs ~{} MB at {w}x{h} (exceeds this browser GPU's limit). Enable a smaller Downscale width (e.g. 320-640 px), reduce Tape generation, or turn VCR off.",
                            (needs >> 20).max(1)
                        ));
                    }
                    active_stages.push("VCR".into());
                }
                active_stages.push("Glitch / TV".into());
                self.glitch_renderer.background = false;
                let plan = self.glitch_renderer.plan(
                    Raster::new(w as usize, h as usize),
                    &GlitchFrame { settings: glitch_settings, time, history: None },
                );
                let out = make_texture(
                    &self.device,
                    (w, h),
                    wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    "glitch out",
                );
                gc.glitch_gpu.encode(&self.device, &self.queue, enc, &chain_input, &out, &plan);
                chain_input = out;
            }
            let sz = (chain_input.width(), chain_input.height());
            (chain_input, sz, None)
        };

        // Screen Loop side-tap: this frame's TV picture goes round the loop
        // (upstream `render_export`'s howl_feed, after Downscale + Glitch).
        if self.howl.is_some() {
            self.howl_feed(enc, &chain_input_tex, cfg)?;
        }

        // CRT Shader stage (`librashader-runtime-wgpu` WGPU/WGSL — runs on both WebGPU and WebGL2!).
        let want_shader = cfg.shader.as_ref().filter(|s| s.enabled && s.preset.is_some());
        let (out_val, render_size, render_multiple) = if let Some(scfg) = want_shader {
            let requested_id = scfg.preset.as_deref().unwrap_or("royale");
            match self.chain.as_ref() {
                None => return Err(anyhow!("CRT shader '{requested_id}' is not loaded yet")),
                Some(loaded) if loaded.id != requested_id => {
                    return Err(anyhow!(
                        "CRT shader '{requested_id}' must be loaded before rendering (currently '{}')",
                        loaded.id
                    ));
                }
                Some(_) => {}
            }

            let safe_in = preview::shader_input_within(input_size, max_dim);
            let shader_in = if safe_in != input_size {
                if is_compat {
                    let cpu_img = self.compat_cache.as_ref().expect("compat cache");
                    let scaled = cpu_compute::downscale_area(&cpu_img.result, safe_in.0, safe_in.1);
                    upload_rgba_into(
                        &self.device,
                        &self.queue,
                        &mut self.tex_shader_in,
                        &scaled,
                        tex_usage,
                        "shader input cpu",
                    )
                } else {
                    let gc = self.gpu_compute.as_ref().expect("webgpu compute");
                    let down = make_texture(
                        &self.device,
                        safe_in,
                        wgpu::TextureUsages::STORAGE_BINDING
                            | wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::COPY_SRC,
                        "shader input",
                    );
                    self.dispatch_downscale(
                        enc,
                        &gc.area_pipe,
                        &chain_input_tex,
                        &down,
                        &[input_size.0, input_size.1, safe_in.0, safe_in.1],
                        safe_in,
                    );
                    down
                }
            } else {
                chain_input_tex
            };

            let loaded = self.chain.as_mut().expect("checked loaded");
            let mut next = loaded.defaults.clone();
            if let Some(overrides) = &scfg.params {
                for (k, v) in overrides {
                    if v.is_finite() {
                        next.insert(k.clone(), *v);
                    }
                }
            }
            loaded.chain.parameters().update_parameters(|map| {
                for (k, v) in &next {
                    map.insert(k.as_str().into(), *v);
                }
            });

            let mult = preview::render_multiple_within(safe_in, preview::MIN_RENDER_MULTIPLE, max_dim);
            let render_size = (
                safe_in.0.saturating_mul(mult).min(max_dim),
                safe_in.1.saturating_mul(mult).min(max_dim),
            );
            let out = self.tex_crt_out.get_or_create(
                &self.device,
                render_size,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                "crt output",
            );
            let view = out.create_view(&Default::default());
            let sz = Size::new(render_size.0, render_size.1);
            loaded
                .chain
                .frame(
                    &shader_in,
                    &Viewport {
                        x: 0.0,
                        y: 0.0,
                        mvp: None,
                        output: WgpuOutputView::new_from_raw(&view, sz, out.format()),
                        size: sz,
                    },
                    enc,
                    frame,
                    None,
                )
                .map_err(|e| anyhow!("CRT shader render failed: {e}"))?;
            active_stages.push(format!("CRT ({})", loaded.id));
            (PipelineOut::Gpu(out), render_size, mult)
        } else {
            let out_val = match chain_input_cpu {
                Some(cpu) => PipelineOut::CpuReady { tex: chain_input_tex, cpu },
                None => PipelineOut::Gpu(chain_input_tex),
            };
            (out_val, input_size, 1)
        };

        let stats = RenderStats {
            adapter_name: self.adapter_info.name.clone(),
            adapter_backend: self.adapter_info.backend.clone(),
            mode: self.adapter_info.mode.clone(),
            compute_backend: self.adapter_info.compute_backend.clone(),
            source_width,
            source_height,
            cropped_width: cropped_size.0,
            cropped_height: cropped_size.1,
            input_width: input_size.0,
            input_height: input_size.1,
            render_width: render_size.0,
            render_height: render_size.1,
            render_multiple,
            max_texture_dim: max_dim,
            storage_buffers_per_stage: self.adapter_info.max_storage_buffers_per_stage,
            cpu_ms: (total_cpu_ms * 10.0).round() / 10.0,
            active_stages,
            renders: self.present_ok,
            surface_fails: self.surface_fails,
            gpu_errors: self.gpu_errors,
            surface_w: self.surface_size.0,
            surface_h: self.surface_size.1,
        };
        Ok((out_val, cropped_tex, stats))
    }

    pub fn render_to_canvas(&mut self, cfg: &RenderConfig) -> Result<RenderStats> {
        if self.need_reconfigure {
            let (w, h) = self.surface_size;
            self.resize_surface(w, h);
        }
        self.clear_gpu_error();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ntscrt preview"),
        });
        let (out_val, original, mut stats) = self.encode_pipeline(&mut enc, cfg, false)?;
        let rendered = match out_val {
            PipelineOut::Gpu(tex) | PipelineOut::CpuReady { tex, .. } => tex,
        };

        // Stage 1: acquire, converting to a fully owned result so no borrow of
        // `self.surface` can outlive this statement (the self-heal below needs
        // `&mut self`).
        let acquired: Result<wgpu::SurfaceTexture, String> = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                Ok(t)
            }
            other => Err(format!("{other:?}")),
        };
        let frame = match acquired {
            Ok(t) => t,
            Err(first_err) => {
                // Self-heal: a dead or browser-invalidated swapchain (common
                // after mobile blur/visibility reclaim) — reconfigure once and
                // retry before giving up with an error banner.
                self.surface_fails += 1;
                self.need_reconfigure = true;
                let (w, h) = self.surface_size;
                self.resize_surface(w, h);
                match self.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(t)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
                    retry => {
                        return Err(anyhow!(
                            "surface texture unavailable: {retry:?} (before reconfigure: {first_err})"
                        ))
                    }
                }
            }
        };
        let frame_view = frame.texture.create_view(&Default::default());

        let cw = self.surface_size.0 as f32;
        let ch = self.surface_size.1 as f32;
        let iw = stats.cropped_width.max(1) as f32;
        let ih = stats.cropped_height.max(1) as f32;
        let canvas_aspect = cw / ch.max(1.0);
        let img_aspect = iw / ih;
        let (fit_x, fit_y) = if canvas_aspect > img_aspect {
            (canvas_aspect / img_aspect, 1.0)
        } else {
            (1.0, img_aspect / canvas_aspect)
        };
        let split_x = cfg.compare_split.unwrap_or(-1.0);
        let u_data: [f32; 8] = [
            fit_x,
            fit_y,
            split_x,
            if self.surface_linearize { 1.0 } else { 0.0 },
            1.5 / cw.max(1.0),
            1.5 / ch.max(1.0),
            0.0,
            0.0,
        ];
        self.queue.write_buffer(&self.blit_ubuf, 0, bytemuck::cast_slice(&u_data));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit bg"),
            layout: &self.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&rendered.create_view(&Default::default())),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&original.create_view(&Default::default())),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
                wgpu::BindGroupEntry { binding: 3, resource: self.blit_ubuf.as_entire_binding() },
            ],
        });

        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blit pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.047,
                            g: 0.047,
                            b: 0.051,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.blit_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit([enc.finish()]);
        self.queue.present(frame);
        self.present_ok += 1;

        if let Some(err) = self.take_gpu_error() {
            self.gpu_errors += 1;
            let label = if self.backend_kind == BackendKind::WebGpu { "WebGPU" } else { "WebGL2" };
            return Err(anyhow!("{label} error: {err}{}", self.prior_note(&err)));
        }
        stats.renders = self.present_ok;
        stats.surface_fails = self.surface_fails;
        stats.gpu_errors = self.gpu_errors;
        stats.surface_w = self.surface_size.0;
        stats.surface_h = self.surface_size.1;
        Ok(stats)
    }

    /// Preview present fallback for browsers whose GPU canvas swapchain never
    /// composites (seen on Android WebGPU: renders succeed, canvas stays
    /// black). Runs the exact same pipeline + blit (aspect fit, compare
    /// split, teal edge frame) into an offscreen surface-sized texture and
    /// reads the pixels back for a 2D canvas.
    pub async fn render_mirror(&mut self, cfg: &RenderConfig) -> Result<(RenderStats, u32, u32, Vec<u8>)> {
        self.clear_gpu_error();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ntscrt mirror"),
        });
        let (out_val, original, mut stats) = self.encode_pipeline(&mut enc, cfg, false)?;
        let rendered = match out_val {
            PipelineOut::Gpu(tex) | PipelineOut::CpuReady { tex, .. } => tex,
        };

        let cw = self.surface_size.0.max(1);
        let ch = self.surface_size.1.max(1);
        // The blit pipeline's color target is `surface_format` (see its
        // creation above), so the mirror target must match it exactly.
        // Pool it — allocating a fresh GPU texture every mirror frame is
        // real churn on the WebGL2/CPU devices that use this path most.
        let target_stale = self.mirror_target.as_ref().map_or(true, |t| {
            t.size().width != cw || t.size().height != ch || t.format() != self.surface_format
        });
        if target_stale {
            self.mirror_target = Some(self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("mirror target"),
                size: wgpu::Extent3d {
                    width: cw,
                    height: ch,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.surface_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }));
        }
        let target = self.mirror_target.as_ref().expect("mirror target");
        let target_view = target.create_view(&Default::default());

        // Same blit math as render_to_canvas (fit + compare split + edge).
        let cw_f = cw as f32;
        let ch_f = ch as f32;
        let iw = stats.cropped_width.max(1) as f32;
        let ih = stats.cropped_height.max(1) as f32;
        let canvas_aspect = cw_f / ch_f.max(1.0);
        let img_aspect = iw / ih;
        let (fit_x, fit_y) = if canvas_aspect > img_aspect {
            (canvas_aspect / img_aspect, 1.0)
        } else {
            (1.0, img_aspect / canvas_aspect)
        };
        let split_x = cfg.compare_split.unwrap_or(-1.0);
        let u_data: [f32; 8] = [
            fit_x,
            fit_y,
            split_x,
            if self.surface_linearize { 1.0 } else { 0.0 },
            1.5 / cw_f.max(1.0),
            1.5 / ch_f.max(1.0),
            0.0,
            0.0,
        ];
        self.queue.write_buffer(&self.blit_ubuf, 0, bytemuck::cast_slice(&u_data));
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mirror blit bg"),
            layout: &self.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&rendered.create_view(&Default::default())),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&original.create_view(&Default::default())),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
                wgpu::BindGroupEntry { binding: 3, resource: self.blit_ubuf.as_entire_binding() },
            ],
        });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mirror blit pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.047,
                            g: 0.047,
                            b: 0.051,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.blit_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Read the surface-sized frame back (rows padded to 256 bytes).
        let (w, h) = (cw, ch);
        let row_bytes = w * 4;
        let stride = row_bytes.div_ceil(256) * 256;
        let need_bytes = (stride as u64) * (h as u64);
        if !self.mirror_read_buf.as_ref().is_some_and(|(sz, _)| *sz == need_bytes) {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mirror readback"),
                size: need_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            self.mirror_read_buf = Some((need_bytes, buf));
        }
        let read_buf = &self.mirror_read_buf.as_ref().unwrap().1;
        // One encoder, one submit: the readback copy rides the same command
        // stream as the blit (the second submit per frame was a needless
        // sync point, especially costly on the WebGL2 backend).
        enc.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: read_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(h),
                },
            },
            target.size(),
        );
        self.queue.submit([enc.finish()]);
        self.present_ok += 1;

        let (tx, rx) = oneshot::channel();
        read_buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let map_res = rx.await.map_err(|_| anyhow!("mirror readback channel cancelled"))?;
        map_res.map_err(|e| anyhow!("GPU mirror readback failed: {e:?}"))?;

        let data = read_buf
            .slice(..)
            .get_mapped_range()
            .map_err(|e| anyhow!("mirror readback map failed: {e:?}"))?;
        // Unpack rows into tight RGBA for ImageData: swap R/B when the
        // surface is BGRA (typical on Windows/mac), and force alpha = 255 —
        // an `opaque` composite alpha mode may leave the stored alpha
        // undefined, which would make a 2D canvas paint nothing.
        let swap_rb = matches!(
            self.surface_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        // Tight RGBA with alpha forced to 255 (an `opaque` composite alpha
        // mode may leave stored alpha undefined, which would make a 2D
        // canvas paint nothing). Write straight into the final buffer —
        // the old per-pixel extend ran once per pixel every mirror frame.
        let mut rgba = vec![0u8; (row_bytes as usize) * (h as usize)];
        for (row_i, line) in data.chunks(stride as usize).enumerate() {
            let row = &line[..row_bytes as usize];
            let dst = &mut rgba[row_i * (row_bytes as usize)..(row_i + 1) * (row_bytes as usize)];
            if swap_rb {
                for (px, four) in row.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
                    four[0] = px[2];
                    four[1] = px[1];
                    four[2] = px[0];
                    four[3] = 255;
                }
            } else {
                for (px, four) in row.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
                    four.copy_from_slice(&[px[0], px[1], px[2], 255]);
                }
            }
        }
        drop(data);
        read_buf.unmap();

        if let Some(err) = self.take_gpu_error() {
            self.gpu_errors += 1;
            return Err(anyhow!(
                "GPU error during mirror: {err}{}",
                self.prior_note(&err)
            ));
        }
        stats.renders = self.present_ok;
        stats.surface_fails = self.surface_fails;
        stats.gpu_errors = self.gpu_errors;
        stats.surface_w = self.surface_size.0;
        stats.surface_h = self.surface_size.1;
        Ok((stats, w, h, rgba))
    }

    /// Render the exact pipeline output and return RGBA8 pixels for lossless PNG export.
    pub async fn export_rgba(&mut self, cfg: &RenderConfig, max_width: Option<u32>) -> Result<(u32, u32, Vec<u8>)> {
        self.clear_gpu_error();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ntscrt export"),
        });
        let (out_val, _original, _stats) = self.encode_pipeline(&mut enc, cfg, true)?;

        // Fast zero-readback path in WebGL2 compat mode when CRT shader is off.
        if let PipelineOut::CpuReady { cpu, .. } = out_val {
            // Scale to the chosen width exactly (up or down), preserving aspect. A
            // small render (e.g. a 144p source with Downscale off) used to stay at
            // its native size because the cap only ever shrank; users picking
            // "640" expected a 640-wide file.
            let img = match max_width.filter(|&w| w > 0 && w != cpu.width) {
                Some(cap) => {
                    let nh = ((cpu.height as f64 * cap as f64 / cpu.width as f64).round() as u32).max(1);
                    cpu_compute::downscale_area(&cpu, cap, nh)
                }
                None => cpu,
            };
            return Ok((img.width, img.height, img.rgba));
        }

        let PipelineOut::Gpu(rendered) = out_val else { unreachable!() };
        let (rw, rh) = (rendered.width(), rendered.height());
        // Same exact-width rule as the CpuReady path: hit the chosen width even
        // when the render is smaller than it (both resamplers are generic
        // box-overlap and handle upscaling).
        let (final_tex, cpu_scale_to) = if let Some(cap) = max_width.filter(|&w| w > 0 && w != rw) {
            let nh = ((rh as f64 * cap as f64 / rw as f64).round() as u32).max(1);
            if let Some(ref gc) = self.gpu_compute {
                let out = make_texture(
                    &self.device,
                    (cap, nh),
                    wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    "export scaled",
                );
                self.dispatch_downscale(&mut enc, &gc.area_pipe, &rendered, &out, &[rw, rh, cap, nh], (cap, nh));
                (out, None)
            } else {
                (rendered, Some((cap, nh)))
            }
        } else {
            (rendered, None)
        };

        let (w, h) = (final_tex.width(), final_tex.height());
        let row_bytes = w * 4;
        let stride = row_bytes.div_ceil(256) * 256;
        let need_bytes = (stride as u64) * (h as u64);
        if !self.export_read_buf.as_ref().is_some_and(|(sz, _)| *sz == need_bytes) {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("export readback"),
                size: need_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            self.export_read_buf = Some((need_bytes, buf));
        }
        let read_buf = &self.export_read_buf.as_ref().unwrap().1;
        enc.copy_texture_to_buffer(
            final_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: read_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(h),
                },
            },
            final_tex.size(),
        );
        self.queue.submit([enc.finish()]);

        let (tx, rx) = oneshot::channel();
        read_buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let map_res = rx.await.map_err(|_| anyhow!("readback channel cancelled"))?;
        map_res.map_err(|e| anyhow!("GPU buffer readback failed: {e:?}"))?;

        let data = read_buf
            .slice(..)
            .get_mapped_range()
            .map_err(|e| anyhow!("GPU buffer map failed: {e:?}"))?;
        let mut rgba = Vec::with_capacity((row_bytes * h) as usize);
        if stride == row_bytes {
            rgba.extend_from_slice(&data[..(row_bytes * h) as usize]);
        } else {
            for line in data.chunks(stride as usize) {
                rgba.extend_from_slice(&line[..row_bytes as usize]);
            }
        }
        drop(data);
        read_buf.unmap();

        if let Some(err) = self.take_gpu_error() {
            return Err(anyhow!(
                "GPU error during export: {err}{}",
                self.prior_note(&err)
            ));
        }

        if let Some((tw, th)) = cpu_scale_to {
            let scaled = cpu_compute::downscale_area(&Image::new(w, h, rgba), tw, th);
            Ok((scaled.width, scaled.height, scaled.rgba))
        } else {
            Ok((w, h, rgba))
        }
    }
}
