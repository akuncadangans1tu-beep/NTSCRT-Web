//! Exact 1:1 Rust/WASM CPU ports of NTSCRT's three WGSL compute shaders:
//! - `port/engine/src/downscale.wgsl`   (6 resampling kernels)
//! - `port/engine/src/glitch/vcr.wgsl`  (9 tape/deck/FM/color-under kernels)
//! - `port/engine/src/glitch/glitch.wgsl` (3 TV receiver/RF/chroma/compose kernels)
//!
//! Used automatically when a browser or GPU (e.g. Intel HD Graphics 3000) does
//! not support WebGPU compute shaders, allowing the full real NTSCRT pipeline to
//! run with zero browser flags while CRT shaders run via WebGL2 (`wgpu::Backends::GL`).
//! All filter coefficients, hashes, and uniform buffers are taken verbatim from
//! upstream `ntscrt-web-engine` (`vcr::uniforms`, `vcr::bank`, `vcr::fm_band_taps`,
//! `receiver::draw_constants`, `composite::CompositeSignal::signal_taps`).

use std::f64::consts::PI;

use ntscrt_web_engine::glitch::composite::{self, CompositeSignal};
use ntscrt_web_engine::glitch::params::GlitchSettings;
use ntscrt_web_engine::glitch::receiver::{draw_constants, timing as T, FieldPlan, Raster, Row};
use ntscrt_web_engine::glitch::vcr::{self, VcrFieldPlan, VcrLine};
use ntscrt_web_engine::{DownscaleMethod, DownscaleSpec, Image};

#[inline]
fn clamp_f(x: f32, lo: f32, hi: f32) -> f32 {
    x.clamp(lo, hi)
}

#[inline]
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)]
}

#[inline]
fn store_rgba_u8(dst: &mut [u8], width: usize, x: usize, y: usize, c: [f32; 4]) {
    let i = (y * width + x) * 4;
    dst[i] = (c[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    dst[i + 1] = (c[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    dst[i + 2] = (c[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    dst[i + 3] = (c[3].clamp(0.0, 1.0) * 255.0).round() as u8;
}

// ============================================================================
// 1. downscale.wgsl (1:1 port)
// ============================================================================

#[inline]
fn w_nearestaa(t: f32) -> f32 {
    (t * t * -4.0816).exp()
}

#[inline]
fn w_bilinear(t: f32) -> f32 {
    (1.0 - t.abs()).max(0.0)
}

#[inline]
fn w_bicubic(t: f32) -> f32 {
    let x = t.abs();
    let b = 1.0_f32 / 3.0;
    let c = 1.0_f32 / 3.0;
    let x2 = x * x;
    let x3 = x2 * x;
    if x < 1.0 {
        ((12.0 - 9.0 * b - 6.0 * c) * x3
            + (-18.0 + 12.0 * b + 6.0 * c) * x2
            + (6.0 - 2.0 * b))
            * (1.0 / 6.0)
    } else if x < 2.0 {
        ((-b - 6.0 * c) * x3
            + (6.0 * b + 30.0 * c) * x2
            + (-12.0 * b - 48.0 * c) * x
            + (8.0 * b + 24.0 * c))
            * (1.0 / 6.0)
    } else {
        0.0
    }
}

#[inline]
fn sinc(x: f32) -> f32 {
    if x.abs() < 1e-6 {
        return 1.0;
    }
    let xp = x * std::f32::consts::PI;
    xp.sin() / xp
}

#[inline]
fn w_lanczos(t: f32) -> f32 {
    if t.abs() >= 3.0 {
        0.0
    } else {
        sinc(t) * sinc(t / 3.0)
    }
}

#[inline]
fn filter_weight(kind: u32, t: f32) -> f32 {
    match kind {
        0 => w_nearestaa(t),
        1 => w_bilinear(t),
        2 => w_bicubic(t),
        _ => w_lanczos(t),
    }
}

#[inline]
fn filter_radius(kind: u32) -> f32 {
    match kind {
        2 => 2.0,
        3 => 3.0,
        _ => 1.0,
    }
}

/// Reusable heap buffers & filter caches for `cpu_compute` so video playback
/// and offline export never reallocate/zero multi-megabyte VCR/composite arrays
/// or recompute `sin_cos` / filter bank tables on every frame.
#[derive(Default)]
pub struct CpuScratch {
    // VCR scratch buffers
    rf: Vec<f32>,
    iq: Vec<[f32; 2]>,
    seg: Vec<[f32; 4]>,
    mag: Vec<[f32; 2]>,
    pb: Vec<f32>,
    zb: Vec<[f32; 2]>,
    luma: Vec<f32>,
    chroma: Vec<[f32; 2]>,
    combed: Vec<[f32; 2]>,
    burst: Vec<[f32; 2]>,
    color: Vec<[f32; 4]>,
    cu_sincos: Vec<(f32, f32)>,
    cu_sincos_key: (usize, u32),
    fm_taps: Vec<[f32; 2]>,
    bank_cache: [Option<(u32, Vec<f32>)>; 2],
    pic_a: Vec<[f32; 3]>,
    pic_b: Vec<[f32; 3]>,

    // Composite / noise per-line caches in `glitch_compose`
    comp_line_id: i32,
    comp_has_noise: bool,
    comp_n_lo: i32,
    comp_n_hi: i32,
    comp_buf: Vec<[f32; 3]>, // [c0, c1, gauss]
    row_ni: Vec<f32>,
    row_nq: Vec<f32>,
}

pub fn downscale_area(src: &Image, dw: u32, dh: u32) -> Image {
    let (sw, sh) = (src.width as usize, src.height as usize);
    let (dw_u, dh_u) = (dw as usize, dh as usize);
    let mut dst = vec![0u8; dw_u * dh_u * 4];
    if sw == 0 || sh == 0 || dw_u == 0 || dh_u == 0 {
        return Image::new(dw, dh, dst);
    }

    // Precompute X spans once (identical overlap weights, zero per-pixel clamp).
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    let mut x_taps: Vec<(usize, f32)> = Vec::with_capacity(dw_u * 4);
    let mut x_ranges: Vec<(usize, usize)> = Vec::with_capacity(dw_u);
    let mut x_wsums: Vec<f32> = Vec::with_capacity(dw_u);
    for gx in 0..dw {
        let sx0 = gx as f32 * sx_scale;
        let sx1 = (gx + 1) as f32 * sx_scale;
        let x0 = sx0.floor() as i32;
        let x1 = sx1.ceil() as i32;
        let start = x_taps.len();
        let mut wx_sum = 0.0_f32;
        for x in x0..x1 {
            let fx = ((x as f32 + 1.0).min(sx1) - (x as f32).max(sx0)).clamp(0.0, 1.0);
            let cx = x.clamp(0, sw as i32 - 1) as usize;
            x_taps.push((cx * 4, fx));
            wx_sum += fx;
        }
        x_ranges.push((start, x_taps.len()));
        x_wsums.push(wx_sum);
    }

    let mut y_taps: Vec<(usize, f32)> = Vec::with_capacity(8);
    let src_bytes = &src.rgba;
    for gy in 0..dh {
        let sy0 = gy as f32 * sy_scale;
        let sy1 = (gy + 1) as f32 * sy_scale;
        let y0 = sy0.floor() as i32;
        let y1 = sy1.ceil() as i32;
        y_taps.clear();
        let mut wy_sum = 0.0_f32;
        for y in y0..y1 {
            let fy = ((y as f32 + 1.0).min(sy1) - (y as f32).max(sy0)).clamp(0.0, 1.0);
            let cy = y.clamp(0, sh as i32 - 1) as usize;
            y_taps.push((cy * sw * 4, fy));
            wy_sum += fy;
        }
        let dst_row = gy as usize * dw_u * 4;
        for gx in 0..dw_u {
            let (xs, xe) = x_ranges[gx];
            let wsum = x_wsums[gx] * wy_sum;
            let inv = (1.0 / wsum.max(1e-6)) * (1.0 / 255.0);
            let mut r = 0.0_f32;
            let mut g = 0.0_f32;
            let mut b = 0.0_f32;
            let mut a = 0.0_f32;
            for &(row_off, fy) in &y_taps {
                let mut rr = 0.0_f32;
                let mut gg = 0.0_f32;
                let mut bb = 0.0_f32;
                let mut aa = 0.0_f32;
                for &(cx4, fx) in &x_taps[xs..xe] {
                    let p = &src_bytes[row_off + cx4..row_off + cx4 + 4];
                    rr += p[0] as f32 * fx;
                    gg += p[1] as f32 * fx;
                    bb += p[2] as f32 * fx;
                    aa += p[3] as f32 * fx;
                }
                r += rr * fy;
                g += gg * fy;
                b += bb * fy;
                a += aa * fy;
            }
            let d = dst_row + gx * 4;
            dst[d] = ((r * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[d + 1] = ((g * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[d + 2] = ((b * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[d + 3] = ((a * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Image::new(dw, dh, dst)
}

fn downscale_nearest(src: &Image, dw: u32, dh: u32) -> Image {
    let (sw, sh) = (src.width, src.height);
    let mut dst = vec![0u8; (dw as usize) * (dh as usize) * 4];
    for gy in 0..dh {
        let v = (gy as f32 + 0.5) / dh as f32;
        let ty = ((v * sh as f32).floor() as i32).clamp(0, sh as i32 - 1);
        for gx in 0..dw {
            let u = (gx as f32 + 0.5) / dw as f32;
            let tx = ((u * sw as f32).floor() as i32).clamp(0, sw as i32 - 1);
            let s = ((ty as usize) * sw as usize + tx as usize) * 4;
            let d = ((gy as usize) * dw as usize + gx as usize) * 4;
            dst[d..d + 4].copy_from_slice(&src.rgba[s..s + 4]);
        }
    }
    Image::new(dw, dh, dst)
}

fn downscale_separable_pass(src: &Image, dw: u32, dh: u32, kind: u32, vertical: bool) -> Image {
    let (sw, sh) = (src.width as usize, src.height as usize);
    let (out_w, out_h) = if vertical { (dw as usize, dh as usize) } else { (dw as usize, sh) };
    let (n_src, n_dst) = if vertical { (src.height, dh) } else { (src.width, dw) };
    let scale = 1.0_f32.max(n_src as f32 / n_dst as f32);
    let support = filter_radius(kind) * scale;
    let mut dst = vec![0u8; out_w * out_h * 4];
    let src_bytes = &src.rgba;

    if !vertical {
        // Precompute horizontal taps once across all rows; iterate row-major for cache locality.
        let mut x_taps: Vec<(usize, f32)> = Vec::new();
        let mut x_ranges: Vec<(usize, usize, f32)> = Vec::with_capacity(out_w);
        for gx in 0..out_w {
            let center = (gx as f32 + 0.5) * n_src as f32 / n_dst as f32 - 0.5;
            let lo = (center - support).ceil() as i32;
            let hi = (center + support).floor() as i32;
            let start = x_taps.len();
            let mut wsum = 0.0_f32;
            for i in lo..=hi {
                let w = filter_weight(kind, (i as f32 - center) / scale);
                let cx = i.clamp(0, n_src as i32 - 1) as usize;
                x_taps.push((cx * 4, w));
                wsum += w;
            }
            let inv = (1.0 / wsum.max(1e-6)) * (1.0 / 255.0);
            x_ranges.push((start, x_taps.len(), inv));
        }
        for gy in 0..out_h {
            let src_row = gy * sw * 4;
            let dst_row = gy * out_w * 4;
            for (gx, &(xs, xe, inv)) in x_ranges.iter().enumerate() {
                let mut r = 0.0_f32;
                let mut g = 0.0_f32;
                let mut b = 0.0_f32;
                let mut a = 0.0_f32;
                for &(cx4, w) in &x_taps[xs..xe] {
                    let p = &src_bytes[src_row + cx4..src_row + cx4 + 4];
                    r += p[0] as f32 * w;
                    g += p[1] as f32 * w;
                    b += p[2] as f32 * w;
                    a += p[3] as f32 * w;
                }
                let d = dst_row + gx * 4;
                dst[d] = ((r * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
                dst[d + 1] = ((g * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
                dst[d + 2] = ((b * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
                dst[d + 3] = ((a * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    } else {
        // Row-major vertical pass: accumulate weighted source rows into a single f32 row buffer.
        let mut taps_buf: Vec<(usize, f32)> = Vec::new();
        let mut row_acc = vec![0.0_f32; out_w * 4];
        for gy in 0..out_h {
            let center = (gy as f32 + 0.5) * n_src as f32 / n_dst as f32 - 0.5;
            let lo = (center - support).ceil() as i32;
            let hi = (center + support).floor() as i32;
            taps_buf.clear();
            let mut wsum = 0.0_f32;
            for i in lo..=hi {
                let w = filter_weight(kind, (i as f32 - center) / scale);
                let cy = i.clamp(0, n_src as i32 - 1) as usize;
                taps_buf.push((cy * sw * 4, w));
                wsum += w;
            }
            let inv = (1.0 / wsum.max(1e-6)) * (1.0 / 255.0);
            row_acc.fill(0.0);
            for &(srow, w) in &taps_buf {
                let sline = &src_bytes[srow..srow + out_w * 4];
                for (acc, &px) in row_acc.iter_mut().zip(sline.iter()) {
                    *acc += px as f32 * w;
                }
            }
            let drow = gy * out_w * 4;
            for (d, &acc) in dst[drow..drow + out_w * 4].iter_mut().zip(row_acc.iter()) {
                *d = ((acc * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    Image::new(out_w as u32, out_h as u32, dst)
}

pub fn downscale(src: &Image, spec: DownscaleSpec) -> Image {
    let sep = match spec.method {
        DownscaleMethod::NearestAA => Some(0),
        DownscaleMethod::Bilinear => Some(1),
        DownscaleMethod::Bicubic => Some(2),
        DownscaleMethod::Lanczos => Some(3),
        DownscaleMethod::Nearest | DownscaleMethod::Area => None,
    };
    match sep {
        None if spec.method == DownscaleMethod::Nearest => downscale_nearest(src, spec.width, spec.height),
        None => downscale_area(src, spec.width, spec.height),
        Some(kind) => {
            let mid = downscale_separable_pass(src, spec.width, spec.height, kind, false);
            downscale_separable_pass(&mid, spec.width, spec.height, kind, true)
        }
    }
}

// ============================================================================
// Shared NTSC / Glitch / VCR helpers
// ============================================================================

const SYNC_END: f32 = 4.7;
const BURST_S: f32 = 5.3;
const BURST_E: f32 = 7.8;
const GATE_S: f32 = 4.55;
const GATE_E: f32 = 8.55;
const ACT_S: f32 = 9.4;
const ACT_L: f32 = 52.656;
const EQ_PULSE: f32 = 2.3;
const BROAD: f32 = 27.1;
const TAPE_W: f32 = 12.65;
const TAU: f32 = 6.283_185_3;
const BURST_DIR: [f32; 2] = [0.544_639_035, -0.838_670_568];

#[inline]
fn rgb2yiq(c: [f32; 3]) -> [f32; 3] {
    [
        0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2],
        0.596 * c[0] - 0.274 * c[1] - 0.322 * c[2],
        0.211 * c[0] - 0.523 * c[1] + 0.312 * c[2],
    ]
}

#[inline]
fn yiq2rgb(y: [f32; 3]) -> [f32; 3] {
    [
        y[0] + 0.956_170_7 * y[1] + 0.621_432_57 * y[2],
        y[0] - 0.272_688_6 * y[1] - 0.646_813_24 * y[2],
        y[0] - 1.103_744_1 * y[1] + 1.700_623_1 * y[2],
    ]
}

#[inline]
fn ire2y(ire: f32) -> f32 {
    (ire - 7.5) / 92.5
}

#[inline]
fn hash4(a: u32, b: u32, c: u32, d: u32) -> u32 {
    let mut h = a.wrapping_mul(0x8DA6_B343)
        ^ b.wrapping_mul(0xD816_3841)
        ^ c.wrapping_mul(0xCB1A_B31F)
        ^ d.wrapping_mul(0x1656_67B1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    h
}

#[inline]
fn uni_u32(a: u32, b: u32, c: u32, d: u32) -> f32 {
    ((hash4(a, b, c, d) >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0)
}

#[inline]
fn gauss_u32(a: u32, b: u32, c: u32, d: u32) -> f32 {
    let u1 = uni_u32(a, b, c, d);
    let u2 = uni_u32(a ^ 0x5bd1_e995, b, c, d.wrapping_add(7));
    (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
}

#[inline]
fn tuni(a: u32, b: u32, c: i32, d: i32) -> f32 {
    uni_u32(a, b, c as u32, d as u32)
}

#[inline]
fn gaussn(a: u32, b: u32, c: i32, d: i32) -> f32 {
    let u1 = tuni(a, b, c, d);
    let u2 = tuni(a ^ 0x5bd1_e995, b, c, d.wrapping_add(7));
    (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
}

#[inline]
fn quarter(c: f32, s: f32, q: i32) -> [f32; 2] {
    match q & 3 {
        0 => [c, s],
        1 => [-s, c],
        2 => [-c, -s],
        _ => [s, -c],
    }
}

#[inline]
fn sincf(x: f32) -> f32 {
    if x.abs() < 1e-4 {
        1.0
    } else {
        x.sin() / x
    }
}

#[inline]
fn sm(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp_f((x - e0) / (e1 - e0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn biquad(s: &mut [f32; 4], x: f32, b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) -> f32 {
    let v = *s;
    let y = b0 * x + b1 * v[0] + b2 * v[1] - a1 * v[2] - a2 * v[3];
    *s = [x, v[0], y, v[2]];
    y
}

#[inline]
fn read_u32(bytes: &[u8], idx: usize) -> u32 {
    let o = idx * 4;
    u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
}

#[inline]
fn read_f32(bytes: &[u8], idx: usize) -> f32 {
    f32::from_bits(read_u32(bytes, idx))
}

// ============================================================================
// 2. glitch/vcr.wgsl (1:1 port, fed verbatim by `vcr::uniforms`)
// ============================================================================

#[derive(Clone, Copy)]
struct VcrU {
    rows: usize,
    n: usize,
    segs: usize,
    width: usize,
    seed: u32,
    field: u32,
    doc: bool,
    fm_reach: i32,
    levels: usize,
    reach: i32,
    us_per_pixel: f32,
    dt: f32,
    line_us: f32,
    line_length: f32,
    pitch: f32,
    cos_a: f32,
    sin_a: f32,
    track_start: f32,
    noise: f32,
    chroma_level: f32,
    cu_step: f32,
    max_spacing: f32,
    em_b0: f32,
    em_b1: f32,
    em_a1: f32,
    white_clip: f32,
    de_b0: f32,
    de_b1: f32,
    de_a1: f32,
    dark_clip: f32,
    lb0: f32,
    lb1: f32,
    lb2: f32,
    la1: f32,
    la2: f32,
    cb0: f32,
    cb1: f32,
    cb2: f32,
    ca1: f32,
    ca2: f32,
    doc_on: f32,
    doc_off: f32,
    wear: f32,
    scratches: f32,
    creases: f32,
    edge: f32,
    mold: f32,
    vaseline: f32,
    remanence: f32,
    roughness: f32,
    pinhole: f32,
    flake: f32,
    burst_amp: f32,
    pitch_um: f32,
    head_um: f32,
    track_um: f32,
    rows_per_track: f32,
    az_f: f32,
    az_c: f32,
    head_w: f32,
    link: bool,
    luma_delay: usize,
    nb0: f32,
    nb1: f32,
    nb2: f32,
    na1: f32,
    na2: f32,
    kb0: f32,
    kb1: f32,
    kb2: f32,
    ka1: f32,
    ka2: f32,
    l2b0: f32,
    l2b1: f32,
    l2b2: f32,
    l2a1: f32,
    l2a2: f32,
    doc_step: f32,
    nc_clip: f32,
    nc_step: f32,
    // Rainbow noise (rainbow.rs): Intensity, and seconds since it began.
    old_amount: f32,
    old_time: f32,
}

impl VcrU {
    fn from_bytes(b: &[u8]) -> Self {
        Self {
            rows: read_u32(b, 0) as usize,
            n: read_u32(b, 1) as usize,
            segs: read_u32(b, 2) as usize,
            width: read_u32(b, 3) as usize,
            seed: read_u32(b, 4),
            field: read_u32(b, 5),
            doc: read_u32(b, 6) != 0,
            fm_reach: read_u32(b, 7) as i32,
            levels: read_u32(b, 8) as usize,
            reach: read_u32(b, 9) as i32,
            us_per_pixel: read_f32(b, 12),
            dt: read_f32(b, 13),
            line_us: read_f32(b, 14),
            line_length: read_f32(b, 15),
            pitch: read_f32(b, 16),
            cos_a: read_f32(b, 17),
            sin_a: read_f32(b, 18),
            track_start: read_f32(b, 19),
            noise: read_f32(b, 20),
            chroma_level: read_f32(b, 21),
            cu_step: read_f32(b, 22),
            max_spacing: read_f32(b, 23),
            em_b0: read_f32(b, 24),
            em_b1: read_f32(b, 25),
            em_a1: read_f32(b, 26),
            white_clip: read_f32(b, 27),
            de_b0: read_f32(b, 28),
            de_b1: read_f32(b, 29),
            de_a1: read_f32(b, 30),
            dark_clip: read_f32(b, 31),
            lb0: read_f32(b, 32),
            lb1: read_f32(b, 33),
            lb2: read_f32(b, 34),
            la1: read_f32(b, 35),
            la2: read_f32(b, 36),
            cb0: read_f32(b, 37),
            cb1: read_f32(b, 38),
            cb2: read_f32(b, 39),
            ca1: read_f32(b, 40),
            ca2: read_f32(b, 41),
            doc_on: read_f32(b, 42),
            doc_off: read_f32(b, 43),
            wear: read_f32(b, 44),
            scratches: read_f32(b, 46),
            creases: read_f32(b, 47),
            edge: read_f32(b, 48),
            mold: read_f32(b, 49),
            vaseline: read_f32(b, 50),
            remanence: read_f32(b, 51),
            roughness: read_f32(b, 52),
            pinhole: read_f32(b, 53),
            flake: read_f32(b, 54),
            burst_amp: read_f32(b, 55),
            pitch_um: read_f32(b, 56),
            head_um: read_f32(b, 57),
            track_um: read_f32(b, 58),
            rows_per_track: read_f32(b, 59),
            az_f: read_f32(b, 60),
            az_c: read_f32(b, 61),
            head_w: read_f32(b, 62),
            link: read_u32(b, 64) != 0,
            luma_delay: read_u32(b, 65) as usize,
            nb0: read_f32(b, 66),
            nb1: read_f32(b, 67),
            nb2: read_f32(b, 68),
            na1: read_f32(b, 69),
            na2: read_f32(b, 70),
            kb0: read_f32(b, 71),
            kb1: read_f32(b, 72),
            kb2: read_f32(b, 73),
            ka1: read_f32(b, 74),
            ka2: read_f32(b, 75),
            l2b0: read_f32(b, 76),
            l2b1: read_f32(b, 77),
            l2b2: read_f32(b, 78),
            l2a1: read_f32(b, 79),
            l2a2: read_f32(b, 80),
            doc_step: read_f32(b, 81),
            nc_clip: read_f32(b, 82),
            nc_step: read_f32(b, 83),
            old_amount: read_f32(b, 84),
            old_time: read_f32(b, 85),
        }
    }
}

#[derive(Clone, Copy)]
struct TPos {
    base: i32,
    off: f32,
    y: f32,
}

#[derive(Clone, Copy)]
struct Cell {
    c: i32,
    f: f32,
}

#[inline]
fn tcell(p: TPos, q: i32) -> Cell {
    let whole = p.off.floor();
    let t = p.base.wrapping_add(whole as i32);
    let c = t.div_euclid(q);
    Cell { c, f: ((t - c * q) as f32 + (p.off - whole)) / q as f32 }
}

#[inline]
fn tdx(p: TPos, c: i32, q: i32, frac: f32) -> f32 {
    (c * q - p.base) as f32 + frac * q as f32 - p.off
}

#[inline]
fn noise1(s: u32, k: u32, i: i32, f: f32) -> f32 {
    let a = tuni(s, k, i, 0);
    let b = tuni(s, k, i + 1, 0);
    a + (b - a) * sm(f)
}

#[inline]
fn noise2(s: u32, k: u32, i: i32, fi: f32, j: i32, fj: f32) -> f32 {
    let a = tuni(s, k, i, j);
    let b = tuni(s, k, i + 1, j);
    let c = tuni(s, k, i, j + 1);
    let d = tuni(s, k, i + 1, j + 1);
    let u = sm(fi);
    let v = sm(fj);
    let lo = a + (b - a) * u;
    let hi = c + (d - c) * u;
    lo + (hi - lo) * v
}

fn tape_at(u: &VcrU, p: TPos) -> (f32, f32, f32) {
    let s = u.seed;
    let y = p.y;
    let mut lift = u.roughness;
    let mut outp = u.remanence;
    let mut film = 0.0_f32;
    {
        let c = tcell(p, 5);
        let yy = y * 10.0;
        let cy = yy.floor() as i32;
        outp *= 1.0 + (0.04 + 0.1 * u.wear) * (2.0 * noise2(s, 1, c.c, c.f, cy, yy - cy as f32) - 1.0);
    }
    if u.pinhole > 0.0 {
        let c = tcell(p, 1);
        let cy = (y * 10.0).floor() as i32;
        for j in -1..=1 {
            for i in -1..=1 {
                let ci = c.c + i;
                let cj = cy + j;
                if tuni(s, 11, ci, cj) >= u.pinhole {
                    continue;
                }
                let ddx = tdx(p, ci, 1, tuni(s, 12, ci, cj)) * 0.1;
                let ddy = (cj as f32 + tuni(s, 13, ci, cj)) * 0.1 - y;
                let rv = tuni(s, 14, ci, cj);
                let r = 0.003 * 15.0_f32.powf(rv * rv);
                let d = (ddx * ddx + ddy * ddy).sqrt();
                if d < r {
                    outp *= sstep(r * 0.6, r, d);
                }
            }
        }
    }
    if u.flake > 0.0 {
        let c = tcell(p, 3);
        let cy = (y * 3.0).floor() as i32;
        let most = u.flake.ceil() as i32;
        for j in -1..=1 {
            for i in -1..=1 {
                let ci = c.c + i;
                let cj = cy + j;
                for k in 0..most {
                    let sk = s.wrapping_add((k as u32).wrapping_mul(0x9E37_79B9));
                    if tuni(sk, 21, ci, cj) >= u.flake - k as f32 {
                        continue;
                    }
                    let ddx = tdx(p, ci, 3, tuni(sk, 22, ci, cj)) * 0.1;
                    let ddy = (cj as f32 + tuni(sk, 23, ci, cj)) * 0.333_333_34 - y;
                    let rv = tuni(sk, 24, ci, cj);
                    let r = 0.018 * 9.0_f32.powf(rv * rv);
                    let e = 0.5 + 0.6 * tuni(sk, 25, ci, cj);
                    let d = ((ddx / e) * (ddx / e) + (ddy * e) * (ddy * e)).sqrt();
                    if d < r * 1.5 {
                        let depth = (0.55 + 0.9 * tuni(sk, 26, ci, cj)).min(1.0);
                        outp *= 1.0 - depth * (1.0 - sstep(r * 0.8, r, d));
                    }
                }
            }
        }
    }
    if u.scratches > 0.0 {
        let strong = u.scratches.min(1.0);
        let lane = (y * 4.0).floor() as i32;
        let sx = tcell(p, 3000);
        let c80 = tcell(p, 80);
        let c15 = tcell(p, 15);
        let c200 = tcell(p, 200);
        let c120 = tcell(p, 120);
        for l in -1..=1 {
            let li = lane + l;
            if tuni(s, 31, li, sx.c) >= u.scratches * 0.3 {
                continue;
            }
            let a = tuni(s, 32, li, sx.c);
            let b = tuni(s, 33, li, sx.c);
            if sx.f < a.min(b) * 0.6 || sx.f > 0.4 + a.max(b) * 0.6 {
                continue;
            }
            let ss = s
                ^ (li as u32).wrapping_mul(0x9E37_79B9)
                ^ (sx.c as u32).wrapping_mul(0x85EB_CA6B);
            let weave = 0.03 * (2.0 * noise1(ss, 37, c80.c, c80.f) - 1.0)
                + 0.012 * (2.0 * noise1(ss, 38, c15.c, c15.f) - 1.0);
            let yc = (li as f32 + 0.15 + 0.7 * tuni(s, 34, li, sx.c)) * 0.25 + weave;
            let su = tuni(s, 35, li, sx.c);
            let w = (0.006 + 0.074 * su.powf(3.0 - 0.6667 * (u.scratches - strong)))
                * (0.6 + 0.4 * strong + 0.15 * (u.scratches - strong))
                * (0.5 + noise1(ss, 39, c200.c, c200.f));
            let depth = sstep(0.3, 0.55, noise1(ss, 40, c120.c, c120.f));
            if depth <= 0.0 {
                continue;
            }
            let dy = (y - yc).abs();
            if dy < w * 0.5 {
                outp *= 1.0 - 0.95 * depth;
                lift += 0.15 * depth * strong;
            } else if dy < w * 1.5 {
                lift += 0.35 * depth * strong * (1.0 - (dy - w * 0.5) / w);
            }
        }
    }
    if u.creases > 0.0 {
        let sx = tcell(p, 400);
        for k in -1..=1 {
            let ci = sx.c + k;
            if tuni(s, 41, ci, 0) >= u.creases * 0.9 {
                continue;
            }
            let off = tdx(p, ci, 400, tuni(s, 42, ci, 0)) * 0.1;
            let slant = ((tuni(s, 43, ci, 0) - 0.5) * 0.7).tan();
            let from_bottom = tuni(s, 44, ci, 0) < 0.5;
            let extent = TAPE_W * (0.25 + 0.75 * tuni(s, 45, ci, 0));
            let yy = if from_bottom { y } else { TAPE_W - y };
            if yy >= extent {
                continue;
            }
            let reach = sstep(extent, extent * 0.8, yy);
            let w = 0.3 + 2.7 * tuni(s, 46, ci, 0).powf(1.5);
            let peak = (0.5 + 3.5 * tuni(s, 47, ci, 0).powf(1.5)) * (0.4 + 0.6 * u.creases);
            let dd = (off + yy * slant) / w;
            if dd.abs() >= 4.0 {
                continue;
            }
            let profile = (-dd * dd).exp() * (0.75 + 0.25 * (dd * 9.0).cos());
            lift += peak * profile * reach;
            outp *= 1.0 - 0.3 * profile * reach;
        }
    }
    if u.edge > 0.0 {
        for side in 0..2 {
            let k = (51 + side * 4) as u32;
            let yy = if side == 0 { y } else { TAPE_W - y };
            let c60 = tcell(p, 600);
            let stretch = noise1(s, k, c60.c, c60.f);
            let damaged = sstep(u.edge * 0.85, u.edge * 0.85 - 0.1, stretch);
            if damaged <= 0.0 {
                continue;
            }
            let c20 = tcell(p, 200);
            let reach = 0.3 + 1.9 * u.edge * (0.5 + 0.5 * noise1(s, k + 1, c20.c, c20.f));
            if yy >= reach {
                continue;
            }
            let c1 = tcell(p, 12);
            let crinkle = noise1(s, k + 2, c1.c, c1.f);
            lift += damaged * u.edge * (1.0 + 2.5 * crinkle * crinkle) * (1.0 - yy / reach).powf(0.7);
        }
    }
    if u.mold > 0.0 {
        let c = tcell(p, 40);
        let cy = (y / 4.0).floor() as i32;
        for j in -1..=1 {
            for i in -1..=1 {
                let ci = c.c + i;
                let cj = cy + j;
                let ycen = (cj as f32 + tuni(s, 63, ci, cj)) * 4.0;
                if ycen <= -1.0 || ycen >= TAPE_W + 1.0 {
                    continue;
                }
                let edge_near = 1.0 - (ycen.abs().min((TAPE_W - ycen).abs()) / 6.3).min(1.0);
                if tuni(s, 61, ci, cj) >= (u.mold * (0.3 + 1.3 * edge_near)).min(0.95) {
                    continue;
                }
                let ddx = tdx(p, ci, 40, tuni(s, 62, ci, cj)) * 0.1;
                let ddy = ycen - y;
                let d = (ddx * ddx + ddy * ddy).sqrt();
                let big = (0.35 + 2.0 * tuni(s, 64, ci, cj).powf(1.3)) * (0.6 + 0.4 * u.mold);
                if d >= big * 1.4 {
                    continue;
                }
                let turn = (ddy.atan2(ddx) / TAU + 0.5) * 6.0;
                let ti = turn.floor() as i32;
                let a0 = tuni(s, 65, ci * 7 + (ti % 6), cj);
                let a1 = tuni(s, 65, ci * 7 + ((ti + 1) % 6), cj);
                let rr = big * (0.7 + 0.6 * (a0 + (a1 - a0) * sm(turn - ti as f32)));
                let mut dens = 1.0 - sstep(rr * 0.35, rr, d);
                if dens <= 0.0 {
                    continue;
                }
                let f3 = tcell(p, 3);
                let fy3 = y * 0.33 * 10.0;
                let gy = fy3.floor() as i32;
                dens *= 0.55 + 0.45 * noise2(s, 66, f3.c, f3.f, gy, fy3 - gy as f32);
                lift += dens * (0.5 + 2.5 * u.mold);
                outp *= 1.0 - 0.55 * dens;
            }
        }
    }
    if u.vaseline > 0.0 {
        let sx = tcell(p, 600);
        if tuni(s, 71, sx.c, 0) < 0.2 + 0.8 * u.vaseline {
            let a = 0.4 * tuni(s, 72, sx.c, 0);
            let b = 0.6 + 0.4 * tuni(s, 73, sx.c, 0);
            let taper = sstep(a, a + 0.05, sx.f) * sstep(b, b - 0.05, sx.f);
            if taper > 0.0 {
                let c8 = tcell(p, 80);
                let yy = y * 5.0;
                let cy = yy.floor() as i32;
                let streak = noise2(s, 74, c8.c, c8.f, cy, yy - cy as f32).powf(1.5);
                film = u.vaseline * 1.8 * (0.25 + 0.75 * streak) * taper;
            }
        }
    }
    (lift, film, outp.max(0.0))
}

// ---- rainbow noise: the recordings that were there before ----
// vcr.wgsl's `oldBand` (1:1): band `k`'s color at the old timing `tx` (µs),
// `v` of the way down the picture. As Intensity (U.oldAmount) rises more of
// the old recordings are there; `t` (U.oldTime) is seconds since the
// recording with rainbow noise started.
const OLD_BANDS: u32 = 8;
fn old_band(k: u32, tx: f32, v: f32, u: &VcrU) -> [f32; 4] {
    let s = u.seed ^ 0x0052_414e;
    let key = 300 + 16 * k;
    let amt = u.old_amount;
    let t = u.old_time;
    let mut start = BURST_S;
    let mut width = BURST_E - BURST_S;
    let mut off = 0.0;
    let mut soft = 0.0;
    let mut gate = 0.0;
    let mut c = [BURST_DIR[0] * u.burst_amp, BURST_DIR[1] * u.burst_amp];
    if k == 0 {
        gate = (amt / 0.08).clamp(0.0, 1.0);
    } else if k < 4 {
        gate = ((amt - (0.2 + 0.25 * (k - 1) as f32)) / 0.12).clamp(0.0, 1.0);
        if gate <= 0.0 {
            return [0.0; 4];
        }
        gate *= 0.35 + 0.45 * tuni(s, key, 0, 0);
        let tw = t * 0.35;
        let ti = tw.floor() as i32;
        off = u.line_us * tuni(s, key + 1, 0, 0)
            + t * 90.0 * (tuni(s, key + 2, 0, 0) - 0.5)
            + 8.0 * (2.0 * noise1(s, key + 3, ti, tw - ti as f32) - 1.0);
    } else {
        let wide = k >= 6;
        let mut th = 0.35;
        if k == 5 {
            th = 0.6;
        }
        if k == 6 {
            th = 0.78;
        }
        if k == 7 {
            th = 0.9;
        }
        gate = ((amt - th) / 0.12).clamp(0.0, 1.0);
        if gate <= 0.0 {
            return [0.0; 4];
        }
        let te = t / (1.5 + 3.5 * tuni(s, key, 0, 0)) + tuni(s, key + 1, 0, 0);
        let e = te.floor() as i32;
        width = if wide {
            9.0 + 11.0 * tuni(s, key + 2, e, 0)
        } else {
            3.5 + 4.5 * tuni(s, key + 2, e, 0)
        };
        let tw = t * 0.5;
        let ti = tw.floor() as i32;
        let y1 = v * 3.0;
        let y2 = v * 9.0;
        let y3 = v * 2.5;
        let i1 = y1.floor() as i32;
        let i2 = y2.floor() as i32;
        let i3 = y3.floor() as i32;
        let wob = (2.0 * noise1(s, key + 5, i1 + e * 37, y1 - i1 as f32) - 1.0)
            + 0.5 * (2.0 * noise1(s, key + 6, i2 + e * 53, y2 - i2 as f32) - 1.0);
        start = ACT_S
            + (ACT_L - width) * tuni(s, key + 3, e, 0)
            + (if wide { 3.0 } else { 1.5 }) * (2.0 * noise1(s, key + 4, ti, tw - ti as f32) - 1.0)
            + (if wide { 2.5 } else { 1.0 }) * wob;
        gate *= sstep(0.3, 0.5, noise1(s, key + 7, i3 + e * 71, y3 - i3 as f32));
        let ph = 6.2831853 * tuni(s, key + 8, e, 0);
        let amp = (1.1 + 0.7 * tuni(s, key + 9, e, 0)) * u.burst_amp;
        c = [amp * ph.cos(), amp * ph.sin()];
        soft = 0.6;
    }
    let w = (tx + off) / u.line_us;
    let wl = w.floor();
    let uo = (w - wl) * u.line_us;
    let mut inside = if uo >= start && uo < start + width { 1.0 } else { 0.0 };
    if soft > 0.0 {
        inside = sstep(start - soft, start + soft, uo)
            * (1.0 - sstep(start + width - soft, start + width + soft, uo));
    }
    [c[0] * (gate * inside), c[1] * (gate * inside), uo, wl]
}

fn vcr_pass(
    src_w: usize,
    src_h: usize,
    src_rgb: &[[f32; 3]],
    out_rgb: &mut Vec<[f32; 3]>,
    plan: &VcrFieldPlan,
    compensate: bool,
    raster: &Raster,
    field: u32,
    scratch: &mut CpuScratch,
) {
    let rows = plan.lines.len().min(src_h);
    if rows == 0 {
        out_rgb.clear();
        out_rgb.extend_from_slice(src_rgb);
        return;
    }
    let u_bytes = vcr::uniforms(plan, compensate, raster, src_w as u32, rows as u32, field);
    let u = VcrU::from_bytes(&u_bytes);
    let lines: &[VcrLine] = &plan.lines[..rows];
    let n = u.n;
    let total = rows * n;

    // Populate cached filter bank & FM band taps once per unique head gap.
    let gap0_bits = plan.deck.gap(0).to_bits();
    if !scratch.bank_cache[0].as_ref().is_some_and(|(b, _)| *b == gap0_bits) {
        scratch.bank_cache[0] = Some((gap0_bits, vcr::bank(plan.deck.gap(0))));
    }
    let gap1_bits = plan.deck.gap(1).to_bits();
    if !scratch.bank_cache[1].as_ref().is_some_and(|(b, _)| *b == gap1_bits) {
        scratch.bank_cache[1] = Some((gap1_bits, vcr::bank(plan.deck.gap(1))));
    }
    if scratch.fm_taps.is_empty() {
        scratch.fm_taps = vcr::fm_band_taps();
    }

    // Precompute color-under sin/cos once per (n, cu_step) instead of 2*rows*n trig calls.
    let cu_key = (n, u.cu_step.to_bits());
    if scratch.cu_sincos_key != cu_key {
        scratch.cu_sincos.clear();
        scratch.cu_sincos.reserve(n);
        for i in 0..n {
            scratch.cu_sincos.push((u.cu_step * i as f32).sin_cos());
        }
        scratch.cu_sincos_key = cu_key;
    }

    // Reuse VCR working buffers across frames (zero multi-MB malloc/free churn).
    scratch.rf.resize(total, 0.0);
    scratch.iq.resize(total, [0.0; 2]);
    scratch.seg.resize(rows * u.segs * 2, [0.0; 4]);
    scratch.mag.resize(total, [0.0; 2]);
    scratch.pb.resize(total, 0.0);
    scratch.zb.resize(total, [0.0; 2]);
    scratch.luma.resize(total, 0.0);
    scratch.chroma.resize(total, [0.0; 2]);
    scratch.combed.resize(total, [0.0; 2]);
    scratch.burst.resize(rows, [0.0; 2]);
    scratch.color.resize(rows, [0.0; 4]);

    let rf = &mut scratch.rf[..total];
    let iq = &mut scratch.iq[..total];
    let seg = &mut scratch.seg[..rows * u.segs * 2];
    let mag = &mut scratch.mag[..total];
    let pb = &mut scratch.pb[..total];
    let zb = &mut scratch.zb[..total];
    let luma = &mut scratch.luma[..total];
    let chroma = &mut scratch.chroma[..total];
    let combed = &mut scratch.combed[..total];
    let burst = &mut scratch.burst[..rows];
    let color = &mut scratch.color[..rows];
    let cu_sincos = &scratch.cu_sincos[..n];
    let fm_taps = scratch.fm_taps.as_slice();
    let bank0 = scratch.bank_cache[0].as_ref().unwrap().1.as_slice();
    let bank1 = scratch.bank_cache[1].as_ref().unwrap().1.as_slice();

    // Pass 1: vcr_record (8-entry LUT eliminates rows*n trig calls when link is enabled).
    let lag = if u.link { 13 } else { 0 };
    let mut link_cs = [(0.0_f32, 0.0_f32); 8];
    for k in 0..8 {
        let th = 0.785_398_16 * k as f32;
        link_cs[k] = (th.cos(), th.sin());
    }
    let inv_us_pp = 1.0 / u.us_per_pixel;
    let act_end = ACT_S + ACT_L;
    let src_last = src_w as i32 - 1;
    let inv_140 = 1.0 / 140.0;
    let tau_dt = TAU * u.dt;
    for y in 0..rows {
        let row = y * n;
        let src_row = y * src_w;
        let flip = if (y & 1) != 0 { -1.0_f32 } else { 1.0_f32 };
        let mut s_trap = [-40.0_f32; 4];
        let mut s_i1 = [0.0_f32; 4];
        let mut s_i2 = [0.0_f32; 4];
        let mut s_q1 = [0.0_f32; 4];
        let mut s_q2 = [0.0_f32; 4];
        let mut ring = [-40.0_f32; 32];
        for i in 0..(n + lag) {
            let tm = (i.min(n - 1) as f32 + 0.5) * u.dt;
            let mut ire = 0.0_f32;
            let mut c = [0.0_f32; 2];
            if tm < SYNC_END {
                ire = -40.0;
            } else if tm < ACT_S {
                if tm >= BURST_S && tm < BURST_E {
                    c = [BURST_DIR[0] * u.burst_amp, BURST_DIR[1] * u.burst_amp];
                }
            } else if tm < act_end {
                let xs = (tm - ACT_S) * inv_us_pp - 0.5;
                let x0 = xs.floor();
                let f = xs - x0;
                let ix = x0 as i32;
                let a = src_rgb[src_row + ix.clamp(0, src_last) as usize];
                let b = src_rgb[src_row + (ix + 1).clamp(0, src_last) as usize];
                let q = rgb2yiq(mix3(a, b, f));
                ire = 7.5 + 92.5 * q[0];
                c = [q[1], q[2]];
            }
            if u.link {
                let (cs0, sn0) = link_cs[i & 7];
                let cs = cs0 * flip;
                let sn = sn0 * flip;
                let comp = ire + 92.5 * (c[0] * cs + c[1] * sn);
                let l = biquad(&mut s_trap, comp, u.nb0, u.nb1, u.nb2, u.na1, u.na2);
                let dx = (2.0 / 92.5) * comp * cs;
                let dy = (2.0 / 92.5) * comp * sn;
                let di = biquad(
                    &mut s_i2,
                    biquad(&mut s_i1, dx, u.kb0, u.kb1, u.kb2, u.ka1, u.ka2),
                    u.kb0,
                    u.kb1,
                    u.kb2,
                    u.ka1,
                    u.ka2,
                );
                let dq = biquad(
                    &mut s_q2,
                    biquad(&mut s_q1, dy, u.kb0, u.kb1, u.kb2, u.ka1, u.ka2),
                    u.kb0,
                    u.kb1,
                    u.kb2,
                    u.ka1,
                    u.ka2,
                );
                ring[i & 31] = l;
                if i < lag {
                    continue;
                }
                rf[row + i - lag] = ring[(i + 32 - u.luma_delay) & 31];
                iq[row + i - lag] = [di, dq];
            } else {
                rf[row + i] = ire;
                iq[row + i] = c;
            }
        }
        let mut phase = TAU * tuni(u.seed ^ 0xA5A5, u.field, y as i32, 1);
        let mut x_prev = rf[row];
        let mut e_prev = rf[row];
        for i in 0..n {
            let ire = rf[row + i];
            let e = u.em_b0 * ire + u.em_b1 * x_prev - u.em_a1 * e_prev;
            x_prev = ire;
            e_prev = e;
            let ec = clamp_f(e, u.dark_clip, u.white_clip);
            let mhz = 3.4 + (ec + 40.0) * inv_140;
            phase += mhz * tau_dt;
            phase -= TAU * (phase * (1.0 / TAU)).floor();
            rf[row + i] = phase.cos();
        }
    }

    // Pass 2: vcr_tape
    for y in 0..rows {
        let ll = &lines[y];
        for gx in 0..u.segs {
            let tm = (gx as f32 + 0.5) * 16.0 * u.dt;
            let along = ll.along0 + tm / u.line_us * u.line_length;
            let delta = ll.delta0 + ll.delta_slope * (along - ll.along0);
            let mut lift = 0.0_f32;
            let mut film = 0.0_f32;
            let mut outp = 0.0_f32;
            for k in 0..4 {
                let across = -delta * u.pitch + (k as f32 - 1.5) * 0.25 * u.head_w;
                let p = TPos {
                    base: ll.origin_base,
                    off: ll.origin_offset + (along * u.cos_a - across * u.sin_a) * 10.0,
                    y: u.track_start + along * u.sin_a + across * u.cos_a,
                };
                let (tl, tf, to) = tape_at(&u, p);
                lift += tl;
                film += tf;
                outp += to;
            }
            let d = lift * 0.25 + ll.spacing + (film * 0.25).max(ll.grease);
            let g = (outp * 0.25) * ll.gain;
            let kc = (delta + 0.5).floor() as i32;
            let lo = delta * u.pitch_um - 0.5 * u.head_um;
            let hi = delta * u.pitch_um + 0.5 * u.head_um;
            let mut gf = [0.0_f32; 3];
            let mut gc = [0.0_f32; 3];
            for t in 0..3 {
                let k = kc - 1 + t as i32;
                let c = k as f32 * u.pitch_um;
                let o = ((hi.min(c + 0.5 * u.track_um)) - (lo.max(c - 0.5 * u.track_um))).max(0.0);
                let share = o / 58.0 * g;
                let same = (k & 1) == 0;
                gf[t] = if same { share } else { share * sincf(u.az_f * o) };
                gc[t] = if same { share } else { share * sincf(u.az_c * o) };
            }
            let idx = (y * u.segs + gx) * 2;
            seg[idx] = [d, kc as f32, gf[0], gc[0]];
            seg[idx + 1] = [gf[1], gc[1], gf[2], gc[2]];
        }
    }

    // Pass 3: vcr_magnet (reuses precomputed `cu_sincos`).
    for y in 0..rows {
        let own = if lines[y].head == 0 { 1 } else { -1 };
        let seg_row = y * u.segs;
        let out_row = y * n;
        for gx in 0..n {
            let sf = (gx as f32 + 0.5) * (1.0 / 16.0) - 0.5;
            let i0 = (sf.floor() as i32).clamp(0, u.segs as i32 - 1) as usize;
            let i1 = (i0 + 1).min(u.segs - 1);
            let mut t = clamp_f(sf - i0 as f32, 0.0, 1.0);
            let b0 = (seg_row + i0) * 2;
            let b1 = (seg_row + i1) * 2;
            let a0 = seg[b0];
            let c0 = seg[b0 + 1];
            let a1 = seg[b1];
            let c1 = seg[b1 + 1];
            if a0[1] != a1[1] {
                t = if t < 0.5 { 0.0 } else { 1.0 };
            }
            let a = [
                mix(a0[0], a1[0], t),
                mix(a0[1], a1[1], t),
                mix(a0[2], a1[2], t),
                mix(a0[3], a1[3], t),
            ];
            let c = [
                mix(c0[0], c1[0], t),
                mix(c0[1], c1[1], t),
                mix(c0[2], c1[2], t),
                mix(c0[3], c1[3], t),
            ];
            let kc = (if t < 0.5 { a0[1] } else { a1[1] }) as i32;
            let gf = [a[2], c[0], c[2]];
            let gc = [a[3], c[1], c[3]];
            let (sa, ca) = cu_sincos[gx];
            let mut acc = 0.0_f32;
            for k3 in 0..3 {
                if gf[k3] == 0.0 && gc[k3] == 0.0 {
                    continue;
                }
                let k = kc - 1 + k3 as i32;
                let m = (((kc - k) as f32 * u.rows_per_track) + 0.5).floor() as i32;
                let row = (y as i32 + m).clamp(0, rows as i32 - 1) as usize;
                let s = row * n + gx;
                let sense = if (k & 1) == 0 { own } else { -own };
                let cs = quarter(ca, sa, sense * row as i32);
                let c2 = iq[s];
                let under = u.chroma_level * (c2[0] * cs[0] - c2[1] * cs[1]);
                acc += gf[k3] * rf[s] + gc[k3] * under;
            }
            // Rainbow noise: what is left of the recordings before this one
            // (vcr.wgsl's old block — the same carrier at their own timing).
            let old_level = lines[y].old_level;
            if old_level > 0.0 {
                let tx = (gx as f32 + 0.5) * u.dt + lines[y].old_shift;
                let v = y as f32 / u.rows as f32;
                let mut sum = 0.0_f32;
                for kb in 0..OLD_BANDS {
                    let b = old_band(kb, tx, v, &u);
                    if b[0] != 0.0 || b[1] != 0.0 {
                        let ao = u.cu_step * b[2] / u.dt;
                        let cs = quarter(ao.cos(), ao.sin(), own * (y as i32 + b[3] as i32));
                        sum += b[0] * cs[0] - b[1] * cs[1];
                    }
                }
                acc += (gc[0] + gc[1] + gc[2]) * old_level * u.chroma_level * sum;
            }
            mag[out_row + gx] = [acc, a[0]];
        }
    }

    // Pass 4: vcr_play (clamp-free interior loop, zero-noise skip, zero-lerp skip).
    let r = u.reach;
    let ru = r.max(0) as usize;
    let taps_len = (2 * r + 1) as usize;
    let last = n as i32 - 1;
    let inv_max_spacing = 1.0 / u.max_spacing;
    let lv_max = (u.levels - 1) as f32;
    let l0_max = u.levels - 2;
    let has_noise = u.noise != 0.0;
    for y in 0..rows {
        let row = y * n;
        let head_bank = if lines[y].head == 0 { bank0 } else { bank1 };
        let mag_row = &mag[row..row + n];
        for i in 0..n {
            let d = mag_row[i][1];
            let lv = clamp_f(d * inv_max_spacing, 0.0, 1.0).sqrt() * lv_max;
            let l0 = (lv.floor() as usize).min(l0_max);
            let t = lv - l0 as f32;
            let k0 = l0 * taps_len;
            let w0 = &head_bank[k0..k0 + taps_len];
            let mut acc = 0.0_f32;
            if i >= ru && i + ru < n {
                let base = i + ru;
                if t == 0.0 {
                    for idx in 0..taps_len {
                        acc += w0[idx] * mag_row[base - idx][0];
                    }
                } else {
                    let w1 = &head_bank[k0 + taps_len..k0 + 2 * taps_len];
                    for idx in 0..taps_len {
                        let w = w0[idx] + (w1[idx] - w0[idx]) * t;
                        acc += w * mag_row[base - idx][0];
                    }
                }
            } else {
                let w1 = &head_bank[k0 + taps_len..k0 + 2 * taps_len];
                for k in -r..=r {
                    let j = (i as i32 - k).clamp(0, last) as usize;
                    let idx = (k + r) as usize;
                    let w = mix(w0[idx], w1[idx], t);
                    acc += w * mag_row[j][0];
                }
            }
            if has_noise {
                acc += u.noise * gaussn(u.seed ^ 0x51, u.field, i as i32, y as i32);
            }
            pb[row + i] = acc;
        }
    }

    // Pass 5: vcr_fmband (clamp-free interior slice loop).
    let fm_r = u.fm_reach;
    let fm_ru = fm_r.max(0) as usize;
    let fm_len = (2 * fm_r + 1) as usize;
    let fm_slice = &fm_taps[..fm_len];
    for y in 0..rows {
        let row = y * n;
        let pb_row = &pb[row..row + n];
        let zb_row = &mut zb[row..row + n];
        for i in 0..n {
            let mut ar = 0.0_f32;
            let mut ai = 0.0_f32;
            if i >= fm_ru && i + fm_ru < n {
                let base = i + fm_ru;
                for idx in 0..fm_len {
                    let tp = fm_slice[idx];
                    let p = pb_row[base - idx];
                    ar += tp[0] * p;
                    ai += tp[1] * p;
                }
            } else {
                for k in -fm_r..=fm_r {
                    let j = (i as i32 - k).clamp(0, last) as usize;
                    let tp = fm_slice[(k + fm_r) as usize];
                    let p = pb_row[j];
                    ar += tp[0] * p;
                    ai += tp[1] * p;
                }
            }
            zb_row[i] = [ar, ai];
        }
    }

    // Pass 6: vcr_line (reuses precomputed `cu_sincos`).
    let inv_tau_dt = 1.0 / tau_dt;
    for y in 0..rows {
        let row = y * n;
        let mut prev = zb[row];
        let mut env = (prev[0] * prev[0] + prev[1] * prev[1]).sqrt();
        let mut refl = env;
        for i in 0..n.min(120) {
            let c = zb[row + i];
            refl = refl.max((c[0] * c[0] + c[1] * c[1]).sqrt());
        }
        let mut flagged = false;
        let mut hold = 0_i32;
        for i in 0..n {
            let c = zb[row + i];
            let dphi = (prev[0] * c[1] - prev[1] * c[0]).atan2(prev[0] * c[0] + prev[1] * c[1]);
            prev = c;
            let mhz = clamp_f(dphi * inv_tau_dt, 1.0, 7.5);
            luma[row + i] = (mhz - 3.4) * 140.0 - 40.0;
            let mag_c = (c[0] * c[0] + c[1] * c[1]).sqrt();
            env += u.doc_step * (mag_c - env);
            refl = if env > refl {
                refl + 0.05 * (env - refl)
            } else {
                refl * 0.998_85
            };
            let on = (0.9 * u.noise).max(u.doc_on * refl);
            let off = (1.36 * u.noise).max(u.doc_off * refl);
            if flagged {
                if env > off {
                    hold -= 1;
                    if hold <= 0 {
                        flagged = false;
                    }
                } else {
                    hold = 14;
                }
            } else if env < on {
                flagged = true;
                hold = 14;
            }
            chroma[row + i] = [if flagged { 1.0 } else { 0.0 }, 0.0];
        }
        let mut s = [luma[row]; 4];
        let mut s2 = [luma[row]; 4];
        for i in 0..n {
            let x = luma[row + i];
            luma[row + i] = biquad(
                &mut s2,
                biquad(&mut s, x, u.lb0, u.lb1, u.lb2, u.la1, u.la2),
                u.l2b0,
                u.l2b1,
                u.l2b2,
                u.l2a1,
                u.l2a2,
            );
        }
        s = [luma[row + n - 1]; 4];
        s2 = s;
        for i in (0..n).rev() {
            let x = luma[row + i];
            luma[row + i] = biquad(
                &mut s2,
                biquad(&mut s, x, u.lb0, u.lb1, u.lb2, u.la1, u.la2),
                u.l2b0,
                u.l2b1,
                u.l2b2,
                u.l2a1,
                u.l2a2,
            );
        }
        let mut xp = luma[row];
        let mut yp = luma[row];
        let mut low = luma[row];
        for i in 0..n {
            let x = luma[row + i];
            let v = u.de_b0 * x + u.de_b1 * xp - u.de_a1 * yp;
            xp = x;
            yp = v;
            luma[row + i] = v;
            low += u.nc_step * (v - low);
            chroma[row + i][1] = low;
        }
        low = chroma[row + n - 1][1];
        for i in (0..n).rev() {
            low += u.nc_step * (chroma[row + i][1] - low);
            let mut v = luma[row + i];
            v -= clamp_f(v - low, -u.nc_clip, u.nc_clip);
            luma[row + i] = if chroma[row + i][0] > 0.5 { v + 10_000.0 } else { v };
        }
        let q = (if lines[y].head == 0 { 1 } else { -1 }) * y as i32;
        let boost = lines[y].color_boost;
        let rise = lines[y].color_noise;
        for i in 0..n {
            let (sa, ca) = cu_sincos[i];
            let cs = quarter(ca, sa, q);
            let mut x = pb[row + i];
            if boost != 1.0 && has_noise {
                x = boost * x - (boost - rise) * u.noise * gaussn(u.seed ^ 0x51, u.field, i as i32, y as i32);
            } else if boost != 1.0 {
                x = boost * x;
            }
            chroma[row + i] = [x * cs[0], -x * cs[1]];
        }
        for _ in 0..2 {
            let mut sr = [0.0_f32; 4];
            let mut si = [0.0_f32; 4];
            for i in 0..n {
                let c = chroma[row + i];
                chroma[row + i] = [
                    biquad(&mut sr, c[0], u.cb0, u.cb1, u.cb2, u.ca1, u.ca2),
                    biquad(&mut si, c[1], u.cb0, u.cb1, u.cb2, u.ca1, u.ca2),
                ];
            }
            sr = [0.0_f32; 4];
            si = [0.0_f32; 4];
            for i in (0..n).rev() {
                let c = chroma[row + i];
                chroma[row + i] = [
                    biquad(&mut sr, c[0], u.cb0, u.cb1, u.cb2, u.ca1, u.ca2),
                    biquad(&mut si, c[1], u.cb0, u.cb1, u.cb2, u.ca1, u.ca2),
                ];
            }
        }
        let k = 2.0 / u.chroma_level;
        for i in 0..n {
            chroma[row + i][0] *= k;
            chroma[row + i][1] *= k;
        }
    }

    // Pass 6b: vcr_comb
    for y in 0..rows {
        let row = y * n;
        let prev = if y > 0 { y - 1 } else { y } * n;
        let mut bx = 0.0_f32;
        let mut by = 0.0_f32;
        let mut cnt = 0_i32;
        for i in 0..n {
            let cx = 0.5 * (chroma[row + i][0] + chroma[prev + i][0]);
            let cy = 0.5 * (chroma[row + i][1] + chroma[prev + i][1]);
            combed[row + i] = [cx, cy];
            let tm = (i as f32 + 0.5) * u.dt;
            if tm >= BURST_S + 0.3 && tm < BURST_E - 0.3 {
                bx += cx;
                by += cy;
                cnt += 1;
            }
        }
        let inv = 1.0 / cnt.max(1) as f32;
        burst[y] = [bx * inv, by * inv];
    }

    // Pass 7: vcr_acc
    let refb = [BURST_DIR[0] * u.burst_amp, BURST_DIR[1] * u.burst_amp];
    let nominal = u.burst_amp;
    let mut gain = 1.0_f32;
    let mut phase = 0.0_f32;
    let mut killer = 1.0_f32;
    let mut level = -1.0_f32;
    let mut on = true;
    let b0 = ((BURST_S + 0.3) / u.dt) as usize;
    let b1 = n.min(((BURST_E - 0.3) / u.dt) as usize + 1);
    for y in 0..rows {
        let mut lost = false;
        let prev = if y > 0 { y - 1 } else { y };
        for i in b0..b1 {
            if luma[y * n + i] > 5000.0 || luma[prev * n + i] > 5000.0 {
                lost = true;
                break;
            }
        }
        let b = burst[y];
        let m = (b[0] * b[0] + b[1] * b[1]).sqrt();
        if !lost {
            if level < 0.0 {
                level = m;
            }
            let dip = m < 0.6 * level;
            level += if dip { 0.12 } else { 0.5 } * (m - level);
            lost = dip;
        }
        if !lost {
            let err = (refb[0] * b[1] - refb[1] * b[0]).atan2(refb[0] * b[0] + refb[1] * b[1]);
            if m > 0.08 * nominal {
                phase += 0.35 * (err - phase);
            }
            gain += 0.3 * (nominal / m.max(0.05 * nominal) - gain);
            gain = clamp_f(gain, 0.3, 20.0);
            killer += 0.2 * (clamp_f(m / nominal, 0.0, 1.0) - killer);
            if on && killer < 0.05 {
                on = false;
            } else if !on && killer > 0.08 {
                on = true;
            }
        }
        let (sn, cs) = (-phase).sin_cos();
        color[y] = [cs, sn, if on { gain } else { 0.0 }, 0.0];
    }

    // Pass 8: vcr_out
    out_rgb.resize(src_w * src_h, [0.0; 3]);
    if rows < src_h {
        out_rgb[rows * src_w..src_w * src_h].fill([0.0; 3]);
    }
    let inv_dt = 1.0 / u.dt;
    for y in 0..rows {
        let rc = color[y];
        let luma_row = y * n;
        let out_row = y * src_w;
        for gx in 0..src_w {
            let tm0 = ACT_S + gx as f32 * u.us_per_pixel;
            let n0 = (tm0 * inv_dt).floor() as i32;
            let mut n1 = (n0 + 1).max(((tm0 + u.us_per_pixel) * inv_dt).floor() as i32);
            n1 = n1.min(n as i32);
            let mut ire = 0.0_f32;
            let mut cx = 0.0_f32;
            let mut cy = 0.0_f32;
            for i in n0..n1 {
                let ii = i.max(0) as usize;
                let mut v = luma[luma_row + ii];
                if v > 5000.0 {
                    v -= 10_000.0;
                    if u.doc {
                        for k in 1..=64 {
                            if (y as i32) - k < 0 {
                                break;
                            }
                            let w = luma[(y - k as usize) * n + ii];
                            if w < 5000.0 {
                                v = w;
                                break;
                            }
                            v = w - 10_000.0;
                        }
                    }
                }
                ire += v;
                cx += combed[luma_row + ii][0];
                cy += combed[luma_row + ii][1];
            }
            let cnt = (n1 - n0).max(1) as f32;
            let inv_cnt = 1.0 / cnt;
            ire *= inv_cnt;
            cx *= inv_cnt;
            cy *= inv_cnt;
            let iq0 = (cx * rc[0] - cy * rc[1]) * rc[2];
            let iq1 = (cx * rc[1] + cy * rc[0]) * rc[2];
            let rgb = yiq2rgb([(ire - 7.5) * (1.0 / 92.5), iq0, iq1]);
            out_rgb[out_row + gx] = [
                rgb[0].clamp(0.0, 1.0),
                rgb[1].clamp(0.0, 1.0),
                rgb[2].clamp(0.0, 1.0),
            ];
        }
    }
}

fn fill_pic_from_src(dst: &mut Vec<[f32; 3]>, src: &Image) {
    dst.clear();
    dst.reserve(src.rgba.len() / 4);
    for p in src.rgba.chunks_exact(4) {
        dst.push([
            p[0] as f32 * (1.0 / 255.0),
            p[1] as f32 * (1.0 / 255.0),
            p[2] as f32 * (1.0 / 255.0),
        ]);
    }
}

fn run_vcr_chain_into(
    src: &Image,
    plan: &VcrFieldPlan,
    settings: &GlitchSettings,
    raster: &Raster,
    field: u32,
    scratch: &mut CpuScratch,
) {
    let mut cur = std::mem::take(&mut scratch.pic_a);
    let mut nxt = std::mem::take(&mut scratch.pic_b);
    fill_pic_from_src(&mut cur, src);
    let (w, h) = (src.width as usize, src.height as usize);
    for generation in &plan.earlier {
        vcr_pass(w, h, &cur, &mut nxt, generation, true, raster, field, scratch);
        std::mem::swap(&mut cur, &mut nxt);
    }
    vcr_pass(
        w,
        h,
        &cur,
        &mut nxt,
        plan,
        settings.flag("dropout_compensation"),
        raster,
        field,
        scratch,
    );
    // Leave final image in `scratch.pic_a` and reusable spare in `scratch.pic_b`.
    scratch.pic_a = nxt;
    scratch.pic_b = cur;
}

// ============================================================================
// 3. glitch/glitch.wgsl (1:1 port, fed verbatim by `draw_constants` & `CompositeSignal`)
// ============================================================================

struct GlitchU {
    width: usize,
    active_lines: usize,
    vbi_lines: i32,
    total_lines: i32,
    pre_eq_end: i32,
    vsync_end: i32,
    post_eq_end: i32,
    cc_enabled: bool,
    cc_bits: u32,
    field_index: u32,
    seed: u32,
    tv_input: bool,
    field_number: u32,
    taps_i: usize,
    taps_q: usize,
    color_on_init: bool,
    us_per_pixel: f32,
    line_us: f32,
    ghost_level: f32,
    ghost_delay: f32,
    ghost_cos: f32,
    ghost_sin: f32,
    brightness: f32,
    picture_gain: f32,
    burst_amp: f32,
    chroma_alpha: f32,
    acc_gamma: f32,
    killer_kappa: f32,
    phase_init: f32,
    gain_init: f32,
    killer_init: f32,
    gate_noise: f32,
    sample_us: f32,
    sig_noise: f32,
    sig_color: f32,
    sig_burst: f32,
    sig_before: i32,
}

#[inline]
fn locate(rw: &Row, u_in: f32, total_lines: i32) -> (i32, f32) {
    let mut line = rw.field_line;
    let mut u = u_in;
    if u < 0.0 {
        u += rw.len_prev;
        line -= 1;
    } else if u >= rw.len_cur {
        u -= rw.len_cur;
        line += 1;
        if u >= rw.len_next {
            u -= rw.len_next;
            line += 1;
        }
    }
    line = line.rem_euclid(total_lines);
    (line, u)
}

#[inline]
fn caption_ire(u: f32, bits: u32) -> f32 {
    let t = u - 10.5;
    let period = 1.986_f32;
    if t < 0.0 {
        return 0.0;
    }
    if t < 7.0 * period {
        return 25.0 - 25.0 * (TAU * t / period).cos();
    }
    let b = (t - 7.0 * period) / period;
    let k = b.floor() as i32;
    if k < 0 || k >= 19 {
        return 0.0;
    }
    let on = ((bits >> k as u32) & 1) as f32;
    let prev = if k > 0 { ((bits >> (k - 1) as u32) & 1) as f32 } else { 0.0 };
    let edge = sstep(0.0, 0.25, b - k as f32);
    50.0 * mix(prev, on, edge)
}

#[inline]
fn signal_at(u: &GlitchU, pic: &[[f32; 3]], line: i32, u_pos: f32) -> ([f32; 3], [f32; 3], bool, bool) {
    let half_line = u.line_us * 0.5;
    if line < u.vbi_lines {
        let mut ire = 0.0_f32;
        if line < u.pre_eq_end || (line >= u.vsync_end && line < u.post_eq_end) {
            if u_pos < EQ_PULSE || (u_pos >= half_line && u_pos < half_line + EQ_PULSE) {
                ire = -40.0;
            }
        } else if line < u.vsync_end {
            if u_pos < BROAD || (u_pos >= half_line && u_pos < half_line + BROAD) {
                ire = -40.0;
            }
        } else if u_pos < SYNC_END {
            ire = -40.0;
        } else if line == u.vbi_lines - 1 && u.cc_enabled && u_pos >= ACT_S && u_pos < ACT_S + ACT_L {
            ire = caption_ire(u_pos, u.cc_bits);
        }
        return ([ire2y(ire), 0.0, 0.0], [0.0; 3], false, false);
    }
    if u_pos < SYNC_END {
        return ([ire2y(-40.0), 0.0, 0.0], [0.0; 3], false, false);
    }
    if u_pos < ACT_S || u_pos >= ACT_S + ACT_L {
        return ([ire2y(0.0), 0.0, 0.0], [0.0; 3], false, false);
    }
    let row = (line - u.vbi_lines) as usize;
    let xs = (u_pos - ACT_S) / u.us_per_pixel - 0.5;
    let x0 = xs.floor();
    let f = xs - x0;
    let w = u.width as i32;
    let ix = x0 as i32;
    let (rgb, exact) = if f < 1e-3 || f > 1.0 - 1e-3 {
        let xi = (if f >= 0.5 { ix + 1 } else { ix }).clamp(0, w - 1) as usize;
        (pic[row * u.width + xi], true)
    } else {
        let a = pic[row * u.width + ix.clamp(0, w - 1) as usize];
        let b = pic[row * u.width + (ix + 1).clamp(0, w - 1) as usize];
        (mix3(a, b, f), false)
    };
    (rgb2yiq(rgb), rgb, true, exact)
}

const SIG_AFTER: i32 = 27;
const SIG_LEFT: i32 = 123;
const SIG_SPAN: usize = 151;
const SIG_CYCLE: i32 = 6;

#[inline]
fn composite_at(u: &GlitchU, pic: &[[f32; 3]], line: i32, t_in: f32, cs: [f32; 2]) -> [f32; 2] {
    let mut t = t_in;
    let xs = (t - ACT_S) / u.us_per_pixel;
    if xs >= 0.0 && xs < u.width as f32 {
        t = ACT_S + (xs.floor() + 0.5) * u.us_per_pixel;
    }
    let (yiq, _, _, _) = signal_at(u, pic, line, t);
    [yiq[0], u.sig_color * (yiq[1] * cs[0] + yiq[2] * cs[1])]
}

#[inline]
fn eval_composite_sample(
    u: &GlitchU,
    pic: &[[f32; 3]],
    line: i32,
    n: i32,
    cs: [f32; 2],
    need_noise: bool,
) -> [f32; 3] {
    let t = (n as f32 + 0.5) * u.sample_us;
    let mut c = composite_at(u, pic, line, t, cs);
    if u.ghost_level != 0.0 {
        let mut tg = t - u.ghost_delay;
        let mut ghost_line = line;
        if tg < 0.0 {
            tg += u.line_us;
            ghost_line = (ghost_line - 1 + u.total_lines) % u.total_lines;
        }
        let gcs = [
            cs[0] * u.ghost_cos - cs[1] * u.ghost_sin,
            cs[1] * u.ghost_cos + cs[0] * u.ghost_sin,
        ];
        let g = composite_at(u, pic, ghost_line, tg, gcs);
        c[0] += u.ghost_level * (g[0] - ire2y(0.0));
        c[1] += u.ghost_level * g[1];
    }
    let g_nz = if need_noise {
        gauss_u32(u.seed ^ 0x51ab3, u.field_index, n as u32, line as u32)
    } else {
        0.0
    };
    [c[0], c[1], g_nz]
}

fn ensure_composite_line(
    u: &GlitchU,
    pic: &[[f32; 3]],
    phase_lut: &[[[f32; 2]; 6]; 3],
    line: i32,
    need_noise: bool,
    scratch: &mut CpuScratch,
) {
    if scratch.comp_line_id == line && (scratch.comp_has_noise || !need_noise) {
        return;
    }
    let n_lo = ((ACT_S / u.sample_us).floor() as i32) - u.sig_before - 2;
    let n_hi = (((ACT_S + ACT_L) / u.sample_us).floor() as i32) + SIG_AFTER + 2;
    let span = (n_hi - n_lo + 1).max(0) as usize;
    let p_row = ((line + (u.field_number % 3) as i32).rem_euclid(3)) as usize;
    let phase = &phase_lut[p_row];

    scratch.comp_buf.resize(span, [0.0; 3]);
    for idx in 0..span {
        let n = n_lo + idx as i32;
        let cs = phase[n.rem_euclid(SIG_CYCLE) as usize];
        scratch.comp_buf[idx] = eval_composite_sample(u, pic, line, n, cs, need_noise);
    }
    scratch.comp_line_id = line;
    scratch.comp_has_noise = need_noise;
    scratch.comp_n_lo = n_lo;
    scratch.comp_n_hi = n_hi;
}

fn decode_composite_cached(
    u: &GlitchU,
    pic: &[[f32; 3]],
    sig_taps: &[f32],
    phase_lut: &[[[f32; 2]; 6]; 3],
    noise: f32,
    line: i32,
    u_pos: f32,
    scratch: &mut CpuScratch,
) -> [f32; 3] {
    let need_noise = noise > 0.0;
    ensure_composite_line(u, pic, phase_lut, line, need_noise, scratch);

    let n0 = (u_pos / u.sample_us).floor() as i32;
    let p_row = ((line + (u.field_number % 3) as i32).rem_euclid(3)) as usize;
    let phase = &phase_lut[p_row];
    let n_lo = scratch.comp_n_lo;
    let n_hi = scratch.comp_n_hi;
    let comp_buf = &scratch.comp_buf;
    let mut sum = [0.0_f32; 3];
    for m in -u.sig_before..=SIG_AFTER {
        let n = n0 + m;
        let cs = phase[n.rem_euclid(SIG_CYCLE) as usize];
        let s = if n >= n_lo && n <= n_hi {
            comp_buf[(n - n_lo) as usize]
        } else {
            eval_composite_sample(u, pic, line, n, cs, need_noise)
        };
        let nz = if need_noise { noise * s[2] } else { 0.0 };
        let i = (m + SIG_LEFT) as usize;
        let luma_y = sig_taps[i];
        let chroma_y = sig_taps[i + SIG_SPAN];
        let luma_c = sig_taps[i + 2 * SIG_SPAN];
        let chroma_c = sig_taps[i + 3 * SIG_SPAN];
        sum[0] += (s[0] + nz) * luma_y + u.sig_burst * s[1] * luma_c;
        let col_s = 2.0 * (u.sig_burst * (s[0] * chroma_y + s[1] * chroma_c) + nz * chroma_y);
        sum[1] += cs[0] * col_s;
        sum[2] += cs[1] * col_s;
    }
    sum
}

/// Run the real VCR (if enabled in `plan`) + TV Receiver (`glitch.wgsl`) on CPU.
#[allow(dead_code)]
pub fn run_glitch(src: &Image, plan: &FieldPlan) -> Image {
    let mut scratch = CpuScratch::default();
    run_glitch_with_scratch(src, plan, &mut scratch)
}

/// Reusable-scratch entry point for `run_glitch` (zero per-frame VCR/composite heap churn).
pub fn run_glitch_with_scratch(src: &Image, plan: &FieldPlan, scratch: &mut CpuScratch) -> Image {
    let raster = plan.raster;
    let rows = &plan.rows;
    if rows.len() != src.height as usize || rows.is_empty() {
        return src.clone();
    }
    scratch.comp_line_id = -1;
    scratch.comp_has_noise = false;

    let s = &plan.settings;
    match &plan.vcr {
        Some(vp) => run_vcr_chain_into(src, vp, s, &raster, plan.field_index, scratch),
        None => {
            let mut buf = std::mem::take(&mut scratch.pic_a);
            fill_pic_from_src(&mut buf, src);
            scratch.pic_a = buf;
        }
    }

    let width = src.width;
    let k = draw_constants(s, &raster);
    let signal = CompositeSignal::new(s);
    let sig_taps = signal.signal_taps();
    let us_per_pixel = T::ACTIVE_LENGTH / width as f64;
    let ghost_delay = s.get("ghost_delay");
    let ghost_angle = -2.0 * PI * T::SUBCARRIER_MHZ * ghost_delay;
    let snap = |v: f32, target: f32| if (v - target).abs() < 1e-6 { target } else { v };

    let u = GlitchU {
        width: width as usize,
        active_lines: raster.active_lines,
        vbi_lines: raster.vbi_lines as i32,
        total_lines: raster.total_lines() as i32,
        pre_eq_end: raster.pre_eq_end as i32,
        vsync_end: raster.vsync_end as i32,
        post_eq_end: raster.post_eq_end as i32,
        cc_enabled: s.flag("closed_captions"),
        cc_bits: plan.cc_bits,
        field_index: plan.field_index,
        seed: 0x9E37_79B9,
        tv_input: signal.on,
        field_number: (plan.field_index as f64 / (raster.total_lines() as f64).max(1.0)).round() as u32,
        taps_i: ((0.38 / us_per_pixel).round() as usize).max(1),
        taps_q: ((0.83 / us_per_pixel).round() as usize).max(1),
        color_on_init: plan.color_on,
        us_per_pixel: us_per_pixel as f32,
        line_us: T::LINE as f32,
        ghost_level: s.get("ghost_level") as f32,
        ghost_delay: ghost_delay as f32,
        ghost_cos: ghost_angle.cos() as f32,
        ghost_sin: ghost_angle.sin() as f32,
        brightness: s.get("brightness").clamp(0.0, 1.0) as f32,
        picture_gain: snap(plan.picture_gain, 1.0),
        burst_amp: (T::BURST_AMPLITUDE * k.agc) as f32,
        chroma_alpha: k.chroma_alpha as f32,
        acc_gamma: k.acc_gamma as f32,
        killer_kappa: k.killer_kappa as f32,
        phase_init: snap(plan.chroma_phase, 0.0),
        gain_init: snap(plan.chroma_gain, 1.0),
        killer_init: snap(plan.killer, 1.0),
        gate_noise: 0.45,
        sample_us: composite::SAMPLE_US as f32,
        sig_noise: composite::noise_per_sample() as f32,
        sig_color: signal.color_in_signal() as f32,
        sig_burst: signal.burst_gain() as f32,
        sig_before: signal.taps_before() as i32,
    };

    // Precompute the 3×6 subcarrier phase LUT once per frame (replaces width*height*6 trig calls).
    let mut phase_lut = [[[0.0_f32; 2]; 6]; 3];
    for r in 0..3 {
        let base = TAU * r as f32 / 3.0;
        for c in 0..6 {
            let (sn, cs) = (base + TAU * c as f32 / 6.0).sin_cos();
            phase_lut[r][c] = [cs, sn];
        }
    }

    // Move `pic_a` out temporarily so `scratch` can be mutably borrowed by composite/noise caches.
    let pic = std::mem::take(&mut scratch.pic_a);

    // Pass 1: glitch_gate
    let mut gate = vec![[0.0_f32; 2]; u.active_lines];
    let gate_scale = (GATE_E - GATE_S) / ((BURST_E - BURST_S) * 16.0);
    for (y, rw) in rows.iter().enumerate().take(u.active_lines) {
        let mut gx = 0.0_f32;
        let mut gy = 0.0_f32;
        for i in 0..16 {
            let tm = rw.u0 + rw.gate_shift + GATE_S + (i as f32 + 0.5) / 16.0 * (GATE_E - GATE_S);
            let (line, u_pos) = locate(rw, tm, u.total_lines);
            if line >= u.post_eq_end && u_pos >= BURST_S && u_pos < BURST_E {
                gx += BURST_DIR[0] * u.burst_amp * rw.burst_scale;
                gy += BURST_DIR[1] * u.burst_amp * rw.burst_scale;
            } else if line >= u.vbi_lines && u_pos >= ACT_S && u_pos < ACT_S + ACT_L {
                let (yiq, _, _, _) = signal_at(&u, &pic, line, u_pos);
                gx += yiq[1] * u.picture_gain;
                gy += yiq[2] * u.picture_gain;
            }
        }
        gx *= gate_scale;
        gy *= gate_scale;
        let n = rw.noise_ire * (1.0 / 92.5) * u.gate_noise;
        if n > 0.0 {
            gx += gauss_u32(u.seed, u.field_index, y as u32, 101) * n;
            gy += gauss_u32(u.seed, u.field_index, y as u32, 102) * n;
        }
        gate[y] = [gx, gy];
    }

    // Pass 2: glitch_chroma
    let mut color = vec![[0.0_f32; 3]; u.active_lines];
    let mut phase = u.phase_init;
    let mut gain = u.gain_init;
    let mut killer = u.killer_init;
    let mut on = u.color_on_init;
    let b0 = 0.216_216_22_f32;
    for y in 0..u.active_lines {
        let g = gate[y];
        let mag = (g[0] * g[0] + g[1] * g[1]).sqrt();
        let (s1, c1) = (-phase).sin_cos();
        let rx = g[0] * c1 - g[1] * s1;
        let ry = g[0] * s1 + g[1] * c1;
        let d = rx * BURST_DIR[0] + ry * BURST_DIR[1];
        let x = BURST_DIR[0] * ry - BURST_DIR[1] * rx;
        if mag > 0.0 {
            phase += u.chroma_alpha * (mag / b0).min(1.0) * x.atan2(d);
        }
        let (s2, c2) = (-phase).sin_cos();
        let in_phase = (g[0] * c2 - g[1] * s2) * BURST_DIR[0] + (g[0] * s2 + g[1] * c2) * BURST_DIR[1];
        gain += u.acc_gamma * (b0 / in_phase.max(0.25 * b0) - gain);
        gain = clamp_f(gain, 0.3, 3.0);
        killer += u.killer_kappa * (clamp_f(in_phase / b0, -1.0, 1.0) - killer);
        if on && killer < 0.3 {
            on = false;
        } else if !on && killer > 0.5 {
            on = true;
        }
        let ph = if phase.abs() < 1e-4 { 0.0 } else { phase };
        let gn = if (gain - 1.0).abs() < 1e-4 { 1.0 } else { gain };
        let (sn, cs) = (-ph).sin_cos();
        color[y] = [cs, sn, if on { gn } else { 0.0 }];
    }

    // Pass 3: glitch_compose
    let inv_sqrt_ti = 1.0 / (u.taps_i as f32).sqrt();
    let inv_sqrt_tq = 1.0 / (u.taps_q as f32).sqrt();
    let mut dst = vec![0u8; u.width * u.active_lines * 4];
    for gy in 0..u.active_lines {
        let rw = &rows[gy];
        let rc = color[gy];
        let row_n = rw.noise_ire * (1.0 / 92.5);
        let row_sig_n = row_n * u.sig_noise;

        // Precompute chroma noise taps once per row (eliminates (taps_i+taps_q) duplicate gauss_u32 calls/px).
        // Must run for every noisy row, including `tv_input`: the use site below is gated
        // per-pixel on `!composite` (`tv_input && is_picture`), so blanking/sync/VBI pixels
        // still read these buffers while the signal is on (same as upstream glitch.wgsl's
        // `rw.noiseIRE > 0.0 && !composite`). Gating precompute on `!u.tv_input` left
        // `row_ni`/`row_nq` empty and panicked with "range start index … out of range for
        // slice of length 0" on the first non-picture pixel.
        if rw.noise_ire > 0.0 {
            let ni_len = u.width + u.taps_i;
            let nq_len = u.width + u.taps_q;
            scratch.row_ni.resize(ni_len, 0.0);
            scratch.row_nq.resize(nq_len, 0.0);
            let gy_i = (gy * 3 + 1) as u32;
            let gy_q = (gy * 3 + 2) as u32;
            for x in 0..ni_len {
                scratch.row_ni[x] = gauss_u32(u.seed ^ 0x1234, u.field_index, x as u32, gy_i);
            }
            for x in 0..nq_len {
                scratch.row_nq[x] = gauss_u32(u.seed ^ 0x4321, u.field_index, x as u32, gy_q);
            }
        }

        for gx in 0..u.width {
            let tm = rw.u0 + ACT_S + (gx as f32 + 0.5) * u.us_per_pixel;
            let (line, u_pos) = locate(rw, tm, u.total_lines);
            let (mut yiq, s_rgb, is_picture, is_exact) = signal_at(&u, &pic, line, u_pos);

            let plain = is_picture
                && is_exact
                && !u.tv_input
                && u.ghost_level == 0.0
                && rw.noise_ire == 0.0
                && rw.hum_ire == 0.0
                && u.picture_gain == 1.0
                && u.brightness == 0.0
                && rc[0] == 1.0
                && rc[1] == 0.0
                && rc[2] == 1.0;
            if plain {
                store_rgba_u8(&mut dst, u.width, gx, gy, [s_rgb[0], s_rgb[1], s_rgb[2], 1.0]);
                continue;
            }

            let composite = u.tv_input && is_picture;
            if composite {
                yiq = decode_composite_cached(
                    &u,
                    &pic,
                    &sig_taps,
                    &phase_lut,
                    row_sig_n,
                    line,
                    u_pos,
                    scratch,
                );
            }

            if u.ghost_level != 0.0 && !composite {
                let mut ug = u_pos - u.ghost_delay;
                let mut ghost_line = line;
                if ug < 0.0 {
                    ug += u.line_us;
                    ghost_line = (ghost_line - 1 + u.total_lines) % u.total_lines;
                }
                let (g, _, _, _) = signal_at(&u, &pic, ghost_line, ug);
                let gi = g[1] * u.ghost_cos - g[2] * u.ghost_sin;
                let gq = g[1] * u.ghost_sin + g[2] * u.ghost_cos;
                yiq[0] += u.ghost_level * (g[0] - ire2y(0.0));
                yiq[1] += u.ghost_level * gi;
                yiq[2] += u.ghost_level * gq;
            }

            if u.picture_gain != 1.0 {
                let ire = 7.5 + 92.5 * yiq[0];
                yiq[0] = ire2y(ire * u.picture_gain);
                yiq[1] *= u.picture_gain;
                yiq[2] *= u.picture_gain;
            }

            yiq[0] += rw.hum_ire * (1.0 / 92.5);

            if rw.noise_ire > 0.0 && !composite {
                yiq[0] += gauss_u32(u.seed, u.field_index, gx as u32, (gy * 3) as u32) * row_n;
                let mut ni = 0.0_f32;
                for &v in &scratch.row_ni[gx..gx + u.taps_i] {
                    ni += v;
                }
                let mut nq = 0.0_f32;
                for &v in &scratch.row_nq[gx..gx + u.taps_q] {
                    nq += v;
                }
                yiq[1] += ni * inv_sqrt_ti * row_n * 0.35;
                yiq[2] += nq * inv_sqrt_tq * row_n * 0.25;
            }

            let iq0 = (yiq[1] * rc[0] - yiq[2] * rc[1]) * rc[2];
            let iq1 = (yiq[1] * rc[1] + yiq[2] * rc[0]) * rc[2];
            yiq[1] = iq0;
            yiq[2] = iq1;

            if u.brightness > 0.0 {
                let cutoff = 7.5 - 47.5 * u.brightness;
                let ire = 7.5 + 92.5 * yiq[0];
                yiq[0] = (ire - cutoff) / (100.0 - cutoff);
                let cs = 92.5 / (100.0 - cutoff);
                yiq[1] *= cs;
                yiq[2] *= cs;
            }

            let rgb = yiq2rgb(yiq);
            store_rgba_u8(&mut dst, u.width, gx, gy, [rgb[0], rgb[1], rgb[2], 1.0]);
        }
    }

    // Return `pic` buffer to scratch for reuse next frame.
    scratch.pic_a = pic;
    Image::new(width, raster.active_lines as u32, dst)
}
