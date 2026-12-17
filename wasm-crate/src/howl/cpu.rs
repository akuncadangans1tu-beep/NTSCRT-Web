//! 1:1 CPU ports of upstream's `port/engine/src/howl/howl.wgsl` kernels
//! (which are themselves ports of the Mac's `Howlaround.swift` Metal
//! source): the camera pass and the TV picture's defocus blur. One code path
//! serves WebGPU and WebGL2 compat mode, matching the other stages' CPU
//! ports — and since the camera pass must land back in Rust as the pipeline's
//! source anyway, it runs here for both backends.

use ntscrt_web_engine::Image;

use crate::howl::Screen;

/// The camera pass's uniforms (`CameraUniforms` in `howl.wgsl`), the derived
/// quantities assembled by upstream `feedback.rs::howl_camera`.
pub struct CameraParams {
    pub screen: Screen,
    pub aspect: f64,
    pub zoom: f64,
    pub brightness: f64,
    pub contrast: f64,
    /// `[r, g, b]` white-balance weights, luminance-normalized (upstream
    /// builds `(r / luma, 1 / luma, b / luma)` from `0.07 * color_drift`).
    pub balance: [f64; 3],
    pub hue_cos: f64,
    pub hue_sin: f64,
    pub exposure: f64,
    pub tv_in_view: bool,
    pub key: f64,
    pub key_invert: bool,
}

/// The camera blur of `sigma` lines over the TV picture: the separable
/// gaussian of `howl_blur`, run horizontal then vertical. `sigma` is the
/// already-scaled value upstream passes to the blur uniform.
pub fn blur(tv: &mut [u8], w: u32, h: u32, sigma: f64) {
    if sigma <= 0.3 || w == 0 || h == 0 {
        return;
    }
    // Upstream: uniform `radius = ceil(2.5 * sigma).min(64)`.
    let radius = (2.5 * sigma).ceil().min(64.0) as i32;
    if radius < 1 {
        return;
    }
    let sigma2 = (sigma * sigma) as f32;
    let mut tmp = vec![0u8; tv.len()];
    // Two sequential passes (an array of both would hold overlapping
    // borrows of tv and tmp at once).
    blur_pass(tv, &mut tmp, w, h, sigma2, radius, 1, 0);
    blur_pass(&tmp, tv, w, h, sigma2, radius, 0, 1);
}

/// One separable gaussian pass of `howl_blur`: `dir` `(dx, dy)` steps the
/// source; the alpha channel passes through untouched.
fn blur_pass(
    src: &[u8],
    dst: &mut [u8],
    w: u32,
    h: u32,
    sigma2: f32,
    radius: i32,
    dx: i32,
    dy: i32,
) {
    let (wi, hi) = (w as usize, h as usize);
    for y in 0..hi {
        for x in 0..wi {
            let (mut ar, mut ag, mut ab, mut aw) = (0f32, 0f32, 0f32, 0f32);
            for k in -radius..=radius {
                let wk = (-0.5f32 * (k * k) as f32 / sigma2).exp();
                let px = (x as i32 + dx * k).clamp(0, w as i32 - 1) as usize;
                let py = (y as i32 + dy * k).clamp(0, h as i32 - 1) as usize;
                let i = (py * wi + px) * 4;
                ar += src[i] as f32 * wk;
                ag += src[i + 1] as f32 * wk;
                ab += src[i + 2] as f32 * wk;
                aw += wk;
            }
            let o = (y * wi + x) * 4;
            dst[o] = (ar / aw).round().clamp(0.0, 255.0) as u8;
            dst[o + 1] = (ag / aw).round().clamp(0.0, 255.0) as u8;
            dst[o + 2] = (ab / aw).round().clamp(0.0, 255.0) as u8;
            dst[o + 3] = src[o + 3];
        }
    }
}

/// Linear, clamp-to-edge sampling of the TV picture, matching the WGSL
/// `textureSampleLevel` of a linear sampler at level 0.
fn sample_tv(tv: &Image, sx: f32, sy: f32) -> [f32; 3] {
    let (tw, th) = (tv.width as f32, tv.height as f32);
    let cx = (sx * tw - 0.5).clamp(0.0, tw - 1.0);
    let cy = (sy * th - 0.5).clamp(0.0, th - 1.0);
    let x0 = cx.floor() as u32;
    let y0 = cy.floor() as u32;
    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;
    let x1 = (x0 + 1).min(tv.width - 1);
    let y1 = (y0 + 1).min(tv.height - 1);
    let at = |x: u32, y: u32| -> [f32; 3] {
        let i = ((y as usize * tv.width as usize + x as usize) * 4) as usize;
        [
            tv.rgba[i] as f32 / 255.0,
            tv.rgba[i + 1] as f32 / 255.0,
            tv.rgba[i + 2] as f32 / 255.0,
        ]
    };
    let (p00, p10, p01, p11) = (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1));
    let mix = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };
    mix(mix(p00, p10, fx), mix(p01, p11, fx), fy)
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// What the camera sees at each pixel: the room, or (where the ray hits the
/// TV's screen) the TV's picture, as bright and as tinted as the camera sees
/// it — then the mixer's luma key and the exposure. Port of `howl_camera`
/// in `howl.wgsl`; the camcorder counter overlay is omitted (wasm has no
/// font files — upstream also burns in no counter without a font).
pub fn camera(scene: &Image, tv: &Image, p: &CameraParams) -> Image {
    let (w, h) = (scene.width, scene.height);
    let mut out = vec![0u8; scene.rgba.len()];
    for y in 0..h {
        for x in 0..w {
            let si = ((y as usize * w as usize + x as usize) * 4) as usize;
            let src = [
                scene.rgba[si] as f64 / 255.0,
                scene.rgba[si + 1] as f64 / 255.0,
                scene.rgba[si + 2] as f64 / 255.0,
            ];
            let mut c = src;
            let uvx = (x as f64 + 0.5) / w as f64;
            let uvy = (y as f64 + 0.5) / h as f64;
            if p.tv_in_view {
                let d = [(uvx - 0.5) * p.aspect, uvy - 0.5, 1.0];
                let n = p.screen.n;
                let denom = d[0] * n[0] + d[1] * n[1] + d[2] * n[2];
                if denom.abs() > 1e-6 {
                    let cc = p.screen.c;
                    let t = (cc[0] * n[0] + cc[1] * n[1] + cc[2] * n[2]) / denom;
                    if t > 0.0 {
                        let pp = [d[0] * t - cc[0], d[1] * t - cc[1], d[2] * t - cc[2]];
                        let ax = p.screen.ax;
                        let ay = p.screen.ay;
                        let sx = (pp[0] * ax[0] + pp[1] * ax[1] + pp[2] * ax[2]) / (p.zoom * p.aspect) + 0.5;
                        let sy = (pp[0] * ay[0] + pp[1] * ay[1] + pp[2] * ay[2]) / p.zoom + 0.5;
                        // Anti-aliased screen edge, about a pixel wide.
                        let ex = sx.min(1.0 - sx) * p.zoom * w as f64;
                        let ey = sy.min(1.0 - sy) * p.zoom * h as f64;
                        let cover = (ex.min(ey) + 0.5).clamp(0.0, 1.0);
                        if cover > 0.0 {
                            let s = sample_tv(tv, sx as f32, sy as f32);
                            let mut s64 = [s[0] as f64, s[1] as f64, s[2] as f64];
                            for v in s64.iter_mut() {
                                *v = (*v * p.brightness - 0.5) * p.contrast + 0.5;
                            }
                            s64[0] *= p.balance[0];
                            s64[1] *= p.balance[1];
                            s64[2] *= p.balance[2];
                            // YIQ hue rotation (howl.wgsl's exact matrix).
                            let y = 0.299 * s64[0] + 0.587 * s64[1] + 0.114 * s64[2];
                            let i = 0.596 * s64[0] - 0.274 * s64[1] - 0.322 * s64[2];
                            let q = 0.211 * s64[0] - 0.523 * s64[1] + 0.312 * s64[2];
                            let i2 = i * p.hue_cos - q * p.hue_sin;
                            let q2 = i * p.hue_sin + q * p.hue_cos;
                            let rgb = [
                                y + 0.956 * i2 + 0.621 * q2,
                                y - 0.272 * i2 - 0.647 * q2,
                                y - 1.106 * i2 + 1.703 * q2,
                            ];
                            for k in 0..3 {
                                c[k] += (rgb[k].clamp(0.0, 1.0) - c[k]) * cover;
                            }
                        }
                    }
                }
            }
            // The mixer's luma key: your picture over the camera's wherever
            // it's brighter than the key level (darker, inverted), soft edge.
            if p.key > 0.0 {
                let mut ky = 0.299 * src[0] + 0.587 * src[1] + 0.114 * src[2];
                if p.key_invert {
                    ky = 1.0 - ky;
                }
                let level = 1.0 - p.key;
                let m = smoothstep(level - 0.06, level + 0.06, ky);
                for k in 0..3 {
                    c[k] += (src[k] - c[k]) * m;
                }
            }
            for k in 0..3 {
                let v = (c[k] * p.exposure).clamp(0.0, 1.0);
                out[si + k] = (v * 255.0).round() as u8;
            }
            out[si + 3] = 255;
        }
    }
    Image::new(w, h, out)
}
