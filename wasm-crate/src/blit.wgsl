// Fullscreen aspect-fit blit with optional side-by-side original/processed split
// and optional sRGB-to-linear conversion if the browser only exposes an sRGB
// canvas surface format.

struct Uniforms {
    // (scale_x, scale_y) in UV space so the picture fits inside the canvas
    // preserving aspect ratio without stretching.
    fit: vec2<f32>,
    // Split line position in image UV x [0..1]; negative disables compare split.
    split_x: f32,
    // 1.0 if the surface format is sRGB (convert sRGB-encoded bytes to linear),
    // 0.0 for linear/UNORM pass-through surfaces matching NTSCRT's Rgba8Unorm.
    linearize: f32,
    // Half-thickness of the canvas edge frame in UV (1.5 px / surface size).
    // The accent border doubles as a present-health probe: if the surface is
    // presenting at all, this frame is visible even when the picture is black.
    edge: vec4<f32>,
};

@group(0) @binding(0) var processed_tex: texture_2d<f32>;
@group(0) @binding(1) var original_tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 3.0,  1.0),
    );
    let p = positions[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Accent edge frame (UI border + present-health probe — see u.edge).
    if (in.uv.x < u.edge.x || in.uv.x > 1.0 - u.edge.x
        || in.uv.y < u.edge.y || in.uv.y > 1.0 - u.edge.y) {
        return vec4<f32>(0.345, 0.706, 0.690, 1.0);
    }

    // Map canvas UV [0..1] into image UV [0..1] centered with letterbox bars.
    let img_uv = (in.uv - vec2<f32>(0.5, 0.5)) * u.fit + vec2<f32>(0.5, 0.5);
    if (img_uv.x < 0.0 || img_uv.x > 1.0 || img_uv.y < 0.0 || img_uv.y > 1.0) {
        return vec4<f32>(0.047, 0.047, 0.051, 1.0);
    }

    var color: vec4<f32>;
    if (u.split_x >= 0.0 && img_uv.x < u.split_x) {
        color = textureSampleLevel(original_tex, samp, img_uv, 0.0);
    } else {
        color = textureSampleLevel(processed_tex, samp, img_uv, 0.0);
    }

    var rgb = clamp(color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (u.linearize > 0.5) {
        rgb = srgb_to_linear(rgb);
    }
    return vec4<f32>(rgb, 1.0);
}
