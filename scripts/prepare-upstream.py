#!/usr/bin/env python3
"""Fetch pinned upstream finnmckenty/NTSCRT + librashader and assemble the
minimal `upstream/web-engine` crate reusing NTSCRT's unmodified engine modules.

Pins:
- NTSCRT:      9b505fe08a25013f849beb6a2b757548ef50f71d (incl. Vendor submodules)
- librashader: librashader-v0.12.1 (wgpu 30 + wasm32 wgsl_preset_pack)
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "upstream"
NTSCRT_DIR = UPSTREAM / "NTSCRT"
LIBRASHADER_DIR = UPSTREAM / "librashader"
WEB_ENGINE_DIR = UPSTREAM / "web-engine"

NTSCRT_REPO = "https://github.com/finnmckenty/NTSCRT.git"
NTSCRT_SHA = "9b505fe08a25013f849beb6a2b757548ef50f71d"

LIBRASHADER_REPO = "https://github.com/SnowflakePowered/librashader.git"
LIBRASHADER_TAG = "librashader-v0.12.1"

ENGINE_FILES = [
    "crop.rs",
    "downscale.wgsl",
    "look.rs",
    "ntsc_ui.rs",
    "preview.rs",
    "timeline.rs",
    "glitch/mod.rs",
    "glitch/composite.rs",
    "glitch/deck.rs",
    "glitch/glitch.wgsl",
    "glitch/params.rs",
    "glitch/rainbow.rs",
    "glitch/receiver.rs",
    "glitch/stage.rs",
    "glitch/tape.rs",
    "glitch/transport.rs",
    "glitch/vcr.rs",
    "glitch/vcr.wgsl",
]


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def clone_ntscrt() -> None:
    if (NTSCRT_DIR / ".git").exists():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=NTSCRT_DIR, text=True).strip()
        if head == NTSCRT_SHA and (NTSCRT_DIR / "Vendor/ntsc-rs/crates/ntscrs/Cargo.toml").exists():
            print(f"NTSCRT already pinned at {NTSCRT_SHA}")
            return
    if NTSCRT_DIR.exists():
        shutil.rmtree(NTSCRT_DIR)
    NTSCRT_DIR.mkdir(parents=True, exist_ok=True)
    run(["git", "init"], cwd=NTSCRT_DIR)
    run(["git", "remote", "add", "origin", NTSCRT_REPO], cwd=NTSCRT_DIR)
    run(["git", "fetch", "--depth", "1", "origin", NTSCRT_SHA], cwd=NTSCRT_DIR)
    run(["git", "checkout", "--detach", NTSCRT_SHA], cwd=NTSCRT_DIR)
    run(["git", "submodule", "update", "--init", "--depth", "1", "Vendor/ntsc-rs", "Vendor/slang-shaders"], cwd=NTSCRT_DIR)


def clone_librashader() -> None:
    if (LIBRASHADER_DIR / ".git").exists():
        tag = subprocess.check_output(
            ["git", "describe", "--tags", "--exact-match", "HEAD"],
            cwd=LIBRASHADER_DIR,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip() if subprocess.call(
            ["git", "describe", "--tags", "--exact-match", "HEAD"],
            cwd=LIBRASHADER_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) == 0 else ""
        if tag == LIBRASHADER_TAG:
            print(f"librashader already at {LIBRASHADER_TAG}")
            return
    if LIBRASHADER_DIR.exists():
        shutil.rmtree(LIBRASHADER_DIR)
    run(["git", "clone", "--depth", "1", "--branch", LIBRASHADER_TAG, LIBRASHADER_REPO, str(LIBRASHADER_DIR)])


def patch_glitch_stage(text: str) -> str:
    # 1) wgpu 30 wraps BindGroupLayout entries in Option<&BindGroupLayout>.
    old_layout = "bind_group_layouts: &[&layout]"
    new_layout = "bind_group_layouts: &[Some(&layout)]"
    if old_layout not in text:
        raise RuntimeError(f"Expected snippet not found in glitch/stage.rs: {old_layout}")
    text = text.replace(old_layout, new_layout, 1)

    # 2) std::thread::spawn panics on wasm32-unknown-unknown. The web engine
    # always keeps `background = false`, so start_rerun is never called on wasm32.
    # Give `result` an explicit type so it still infers when the spawn closure is cfg'd out.
    old_result = "        let result = Arc::new(Mutex::new(None));"
    new_result = "        let result: Arc<Mutex<Option<(Simulator, Vec<Snapshot>)>>> = Arc::new(Mutex::new(None));"
    if old_result not in text:
        raise RuntimeError(f"Expected snippet not found in glitch/stage.rs: {old_result}")
    text = text.replace(old_result, new_result, 1)

    old_spawn = "        std::thread::spawn(move || {"
    new_spawn = (
        "        #[cfg(target_arch = \"wasm32\")]\n"
        "        {\n"
        "            let _ = (stop, out, constant, resume, history, raster, time);\n"
        "            let _ = (key, kept, cancel, result);\n"
        "            unreachable!(\"background glitch reruns are disabled on wasm32\");\n"
        "        }\n"
        "        #[cfg(not(target_arch = \"wasm32\"))]\n"
        "        std::thread::spawn(move || {"
    )
    if old_spawn not in text:
        raise RuntimeError(f"Expected snippet not found in glitch/stage.rs: {old_spawn}")
    text = text.replace(old_spawn, new_spawn, 1)

    # Also guard `self.rerun = Some(...)` so unused locals/unreachable code stay clean.
    old_rerun = "        self.rerun = Some(Rerun { key, time, raster, settings: settings.clone(), kept, cancel, result });"
    new_rerun = (
        "        #[cfg(not(target_arch = \"wasm32\"))]\n"
        "        {\n"
        "            self.rerun = Some(Rerun { key, time, raster, settings: settings.clone(), kept, cancel, result });\n"
        "        }"
    )
    if old_rerun not in text:
        raise RuntimeError(f"Expected snippet not found in glitch/stage.rs: {old_rerun}")
    text = text.replace(old_rerun, new_rerun, 1)

    return text


def patch_glitch_vcr(text: str) -> str:
    # 1) wgpu 30 returns Result<BufferViewMut, MapRangeError> from get_mapped_range_mut().
    old_map = "fm_taps.slice(..).get_mapped_range_mut().copy_from_slice(bytemuck::cast_slice(&taps));"
    new_map = 'fm_taps.slice(..).get_mapped_range_mut().expect("vcr fm taps mapped").copy_from_slice(bytemuck::cast_slice(&taps));'
    if old_map not in text:
        raise RuntimeError(f"Expected snippet not found in glitch/vcr.rs: {old_map}")
    text = text.replace(old_map, new_map, 1)

    # 2) Expose `uniforms` so the WebGL2/CPU compatibility backend feeds the exact same
    # 352-byte VcrU buffer to its 1:1 Rust port of vcr.wgsl without duplicating math.
    old_uni = "\nfn uniforms("
    new_uni = "\npub fn uniforms("
    if old_uni not in text:
        raise RuntimeError(f"Expected snippet not found in glitch/vcr.rs: {old_uni.strip()}")
    return text.replace(old_uni, new_uni, 1)


WEB_ENGINE_CARGO_TOML = """\
[package]
name = "ntscrt-web-engine"
version = "0.1.0"
edition = "2021"
license = "MIT"
publish = false
description = "Thin wasm32-compatible wrapper around unmodified finnmckenty/NTSCRT engine modules"

[dependencies]
anyhow = "1"
bytemuck = { version = "1", features = ["derive"] }
libm = "0.2"
# Drop rayon/num_cpus on wasm32-unknown-unknown (Vendor/ntsc-rs at this pin has features: default, rayon).
ntsc-rs = { path = "../NTSCRT/Vendor/ntsc-rs/crates/ntscrs", default-features = false }
ntscrt-codec = { path = "../NTSCRT/port/codec" }
serde_json = { version = "1", features = ["float_roundtrip"] }
wgpu = { version = "30", default-features = false, features = ["wgsl"] }
"""

WEB_ENGINE_LIB_RS = """\
//! Thin wrapper re-exporting unmodified finnmckenty/NTSCRT engine modules
//! (crop, downscale.wgsl, ntsc_ui, timeline, look, preview, glitch/*) for WebAssembly.
//! Only the two desktop-only items in `glitch/stage.rs` (wgpu 30 &[Some(&layout)]
//! and cfg-guarding std::thread::spawn) are patched by scripts/prepare-upstream.py.

pub mod crop;
pub mod glitch;
pub mod look;
pub mod ntsc_ui;
pub mod preview;
pub mod timeline;

pub use look::{write_look, Look, LookState, TimelineState};
pub use ntsc_ui::{
    legacy_option, ntsc_default_values, ntsc_settings, ntsc_values_json, NtscKind, NtscSetting,
    HIDDEN_FROM_PANEL,
};
pub use ntscrt_codec as codec;
pub use serde_json;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;

/// Raw WGSL source of NTSCRT's unmodified `port/engine/src/downscale.wgsl`.
pub const DOWNSCALE_WGSL: &str = include_str!("downscale.wgsl");

/// RGBA8 pixels, rows packed.
#[derive(Clone, PartialEq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Image {
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Self {
        assert_eq!(rgba.len(), (width as usize) * (height as usize) * 4);
        Self { width, height, rgba }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum NtscSettings {
    Default,
    Json(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DownscaleMethod {
    Nearest,
    NearestAA,
    Bilinear,
    Bicubic,
    Lanczos,
    Area,
}

impl DownscaleMethod {
    pub const ALL: [DownscaleMethod; 6] = [
        Self::Nearest,
        Self::NearestAA,
        Self::Bilinear,
        Self::Bicubic,
        Self::Lanczos,
        Self::Area,
    ];

    pub fn raw(self) -> &'static str {
        match self {
            Self::Nearest => "nearest",
            Self::NearestAA => "nearest+",
            Self::Bilinear => "bilinear",
            Self::Bicubic => "bicubic",
            Self::Lanczos => "lanczos",
            Self::Area => "area",
        }
    }

    pub fn from_raw(raw: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.raw() == raw)
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Nearest => "Nearest",
            Self::NearestAA => "Nearest+",
            Self::Bilinear => "Bilinear",
            Self::Bicubic => "Bicubic",
            Self::Lanczos => "Lanczos",
            Self::Area => "Area",
        }
    }

    /// Filter index in NTSCRT's `downscale.wgsl`, if separable.
    pub fn separable(self) -> Option<u32> {
        match self {
            Self::NearestAA => Some(0),
            Self::Bilinear => Some(1),
            Self::Bicubic => Some(2),
            Self::Lanczos => Some(3),
            Self::Nearest | Self::Area => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DownscaleSpec {
    pub width: u32,
    pub height: u32,
    pub method: DownscaleMethod,
    pub line_height: u32,
}

impl DownscaleSpec {
    pub const WIDTHS: std::ops::RangeInclusive<u32> = 16..=4096;

    pub fn clamped_width(width: u32) -> u32 {
        width.clamp(*Self::WIDTHS.start(), *Self::WIDTHS.end())
    }

    pub fn for_width(width: u32, source: (u32, u32), method: DownscaleMethod) -> Self {
        let width = Self::clamped_width(width);
        let aspect = if source.0 == 0 || source.1 == 0 {
            4.0 / 3.0
        } else {
            (source.0 as f64 / source.1 as f64).max(0.05)
        };
        let height = (2.0 * (width as f64 / aspect / 2.0).round()).max(16.0) as u32;
        Self { width, height, method, line_height: 1 }
    }

    pub fn one_field(self) -> Self {
        Self { height: (self.height / 2).max(8), line_height: 2, ..self }
    }

    pub fn picture_height(&self) -> u32 {
        self.height * self.line_height.max(1)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShaderSpec {
    pub preset: PathBuf,
    pub params: Vec<(String, f32)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShaderParam {
    pub name: String,
    pub description: String,
    pub initial: f32,
    pub minimum: f32,
    pub maximum: f32,
    pub step: f32,
}

#[derive(Clone)]
pub struct DigitalHistoryRef(pub Arc<codec::DigitalHistory>);

impl std::fmt::Debug for DigitalHistoryRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DigitalHistory({})", self.0.id)
    }
}

impl PartialEq for DigitalHistoryRef {
    fn eq(&self, other: &Self) -> bool {
        self.0.id == other.0.id
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DigitalFrame {
    pub settings: codec::DigitalSettings,
    pub frame: i64,
    pub source_fps: f64,
    pub capture: (usize, usize),
    pub history: Option<DigitalHistoryRef>,
}

impl DigitalFrame {
    pub fn capture_size(picture: (u32, u32), downscale: Option<(u32, u32)>) -> (usize, usize) {
        match downscale {
            Some((w, h)) => (w as usize, h as usize),
            None => codec::DigitalVideoRenderer::capture_size(
                picture.0 as usize,
                picture.1 as usize,
                (picture.0 as usize).min(1280),
            ),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub ntsc: Option<NtscSettings>,
    pub downscale: Option<DownscaleSpec>,
    pub shader: Option<ShaderSpec>,
    pub frame: usize,
    pub glitch: Option<glitch::GlitchFrame>,
    pub digital: Option<DigitalFrame>,
}

/// NTSCRT's seven CRT shaders (`Presets.all`), in its exact order.
pub const CRT_SHADERS: [(&str, &str, &str); 7] = [
    ("aperture", "CRT Aperture", "crt/crt-aperture.slangp"),
    ("easymode", "CRT Easymode", "crt/crt-easymode.slangp"),
    ("glow_gauss", "CRT Glow (Gaussian)", "crt/crtglow_gauss.slangp"),
    ("glow_lanczos", "CRT Glow (Lanczos)", "crt/crtglow_lanczos.slangp"),
    ("hyllian", "CRT Hyllian", "crt/crt-hyllian.slangp"),
    ("royale", "CRT Royale", "crt/crt-royale.slangp"),
    ("sim", "CRT Sim", "crt/crtsim.slangp"),
];

/// NTSCRT's own starting overrides (`AppState.appShaderDefaults`).
pub fn app_shader_defaults(id: &str) -> Vec<(String, f32)> {
    match id {
        "glow_gauss" | "glow_lanczos" => vec![
            ("BOOST".into(), 1.1),
            ("GLOW_ROLLOFF".into(), 2.4),
            ("BLOOM_STRENGTH".into(), 0.1),
        ],
        _ => Vec::new(),
    }
}

/// Stub used only by `Look::render_settings`, which the web app replaces with
/// prepacked `.wgsl.slangpkg` metadata loaded directly from `ShaderPresetPack`.
pub fn preset_parameters(_preset: &Path) -> Result<Vec<ShaderParam>> {
    Ok(Vec::new())
}
"""


def build_web_engine() -> None:
    if WEB_ENGINE_DIR.exists():
        shutil.rmtree(WEB_ENGINE_DIR)
    src_root = WEB_ENGINE_DIR / "src"
    src_root.mkdir(parents=True, exist_ok=True)
    upstream_src = NTSCRT_DIR / "port/engine/src"

    for rel in ENGINE_FILES:
        src = upstream_src / rel
        if not src.exists():
            raise FileNotFoundError(f"Missing upstream file: {src}")
        dst = src_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel == "glitch/stage.rs":
            patched = patch_glitch_stage(src.read_text(encoding="utf-8"))
            dst.write_text(patched, encoding="utf-8")
        elif rel == "glitch/vcr.rs":
            patched = patch_glitch_vcr(src.read_text(encoding="utf-8"))
            dst.write_text(patched, encoding="utf-8")
        else:
            shutil.copy2(src, dst)

    (WEB_ENGINE_DIR / "Cargo.toml").write_text(WEB_ENGINE_CARGO_TOML, encoding="utf-8")
    (src_root / "lib.rs").write_text(WEB_ENGINE_LIB_RS, encoding="utf-8")
    print(f"Prepared {WEB_ENGINE_DIR} with {len(ENGINE_FILES)} real upstream files.")


def patch_librashader_samplers(text: str) -> str:
    # WebGL2 (glow 0.17 / wgpu-hal gles) panics in `sampler_parameter_f32_slice`
    # when `border_color` is `Some(...)`, even after `address_mode` was already
    # downgraded from ClampToBorder to ClampToEdge! Only set `border_color` when
    # `address_mode == AddressMode::ClampToBorder`.
    old = "border_color: Some(SamplerBorderColor::TransparentBlack),"
    new = (
        "border_color: if address_mode == AddressMode::ClampToBorder { "
        "Some(SamplerBorderColor::TransparentBlack) } else { None },"
    )
    if new in text:
        return text
    if old not in text:
        raise RuntimeError(f"Expected snippet not found in librashader samplers.rs: {old}")
    return text.replace(old, new, 1)


def patch_librashader() -> None:
    samplers_rs = LIBRASHADER_DIR / "librashader-runtime-wgpu" / "src" / "samplers.rs"
    text = samplers_rs.read_text(encoding="utf-8")
    patched = patch_librashader_samplers(text)
    if patched != text:
        samplers_rs.write_text(patched, encoding="utf-8")
        print(f"Patched {samplers_rs} (WebGL2 border_color guard)")
    else:
        print(f"{samplers_rs} already patched")


def main() -> int:
    UPSTREAM.mkdir(parents=True, exist_ok=True)
    clone_ntscrt()
    clone_librashader()
    patch_librashader()
    build_web_engine()
    return 0


if __name__ == "__main__":
    sys.exit(main())
