"""
An animated fullscreen fragment-shader example.

The lowest-friction way to play with GPU fragment shaders in wgpu-mojo: the Mojo
side just opens a window, owns a tiny uniform buffer, and draws one fullscreen
triangle pair every frame. ALL the visuals live in the WGSL string below — to
make your own effect you only edit the `shade` function.

Uniforms handed to the shader (see the `Uniforms` struct in WGSL):
    resolution : vec3<f32>   viewport size in pixels (z = 1.0)
    time       : f32         seconds since start
    mouse      : vec4<f32>   mouse (xy = current, zw = click) — 0 here (no input wired)
    frame      : f32         frame counter

This file is the simplest of the fragment-shader examples (a classic plasma);
see examples/metaballs.mojo for a 2D signed-distance-field scene.

Run:
    pixi run example-plasma
"""

from wgpu import (
    Instance,
    WGPUBufferUsage, WGPUShaderStage, WGPU_WHOLE_SIZE,
    WGPUBindGroupLayoutEntry, WGPUBindGroupEntry,
    WGPUColor, BGL,
)
from wgpu.rendercanvas import RenderCanvas
from wgpu._backend.wgpu_native.nulls import null_opaque
from std import io

comptime WIN_W = 960
comptime WIN_H = 540

# ---------------------------------------------------------------------------
# WGSL — the only part you edit to make a new effect.
#
# `shade` returns the colour for one pixel. `frag_coord` is in pixels with the
# origin at the bottom-left; the host fragment entry flips Y and calls it once
# per pixel.
# ---------------------------------------------------------------------------
comptime PLASMA_WGSL = """
struct Uniforms {
    resolution: vec3<f32>,
    time: f32,
    mouse: vec4<f32>,
    frame: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}
@group(0) @binding(0) var<uniform> U: Uniforms;

// ---- fullscreen triangle pair (no vertex buffer needed) -------------------
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    return vec4<f32>(p[idx], 0.0, 1.0);
}

// ===========================================================================
// EDIT BELOW — return the colour for one pixel.
// ===========================================================================
fn shade(frag_coord: vec2<f32>) -> vec3<f32> {
    let uv = frag_coord / U.resolution.xy;
    let t = U.time;

    // Classic summed-sine plasma.
    var v = 0.0;
    v += sin((uv.x * 10.0) + t);
    v += sin((uv.y * 10.0 + t) * 0.5);
    v += sin((uv.x * 10.0 + uv.y * 10.0 + t) * 0.5);
    let cx = uv.x + 0.5 * sin(t * 0.2);
    let cy = uv.y + 0.5 * cos(t * 0.3);
    v += sin(sqrt(cx * cx + cy * cy) * 20.0 + t);
    v = v * 0.5;

    return vec3<f32>(
        sin(v * 3.14159),
        sin(v * 3.14159 + 2.09440),
        sin(v * 3.14159 + 4.18879),
    ) * 0.5 + vec3<f32>(0.5);
}
// ===========================================================================
fn sdCylinder(p: vec3<f32>, r: f32, h: f32) -> f32 {
    let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}

fn sdCappedCone(p: vec3<f32>, h: f32, r1: f32, r2: f32) -> f32 {
    let q = vec2<f32>(length(p.xz), p.y);
    let k1 = vec2<f32>(r2, h);
    let k2 = vec2<f32>(r2 - r1, 2.0 * h);
    let ca = vec2<f32>(q.x - min(q.x, select(r2, r1, q.y < 0.0)), abs(q.y) - h);
    let cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
    let s = select(1.0, -1.0, cb.x < 0.0 && ca.y < 0.0);
    return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}

fn sdBox(p: vec3<f32>, b: vec3<f32>) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn opSmoothUnion(d1: f32, d2: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return mix(d2, d1, h) - k * h * (1.0 - h);
}

fn opSubtraction(d1: f32, d2: f32) -> f32 {
    return max(-d1, d2);
}

// --- Chess Rook Scene SDF ---

fn mapRook(p: vec3<f32>) -> f32 {
    // 1. Base tiers
    let base1 = sdCylinder(p - vec3<f32>(0.0, -1.10, 0.0), 0.55, 0.08);
    let base2 = sdCappedCone(p - vec3<f32>(0.0, -0.96, 0.0), 0.07, 0.52, 0.42);
    let collarLow = sdCylinder(p - vec3<f32>(0.0, -0.86, 0.0), 0.44, 0.03);
    var d = opSmoothUnion(base1, base2, 0.02);
    d = opSmoothUnion(d, collarLow, 0.015);

    // 2. Tapered tower shaft
    let shaft = sdCappedCone(p - vec3<f32>(0.0, -0.15, 0.0), 0.68, 0.39, 0.28);
    d = opSmoothUnion(d, shaft, 0.03);

    // 3. Neck collar
    let neck1 = sdCylinder(p - vec3<f32>(0.0, 0.55, 0.0), 0.35, 0.03);
    let neck2 = sdCappedCone(p - vec3<f32>(0.0, 0.63, 0.0), 0.05, 0.31, 0.41);
    d = opSmoothUnion(d, neck1, 0.015);
    d = opSmoothUnion(d, neck2, 0.02);

    // 4. Turret crown (outer cylinder minus inner cup & crenellation slots)
    var crown = sdCylinder(p - vec3<f32>(0.0, 0.82, 0.0), 0.42, 0.14);
    let innerCup = sdCylinder(p - vec3<f32>(0.0, 0.88, 0.0), 0.27, 0.12);
    crown = opSubtraction(innerCup, crown);

    // Carve 4 battlements (2 perpendicular cross-cuts)
    let slotA = sdBox(p - vec3<f32>(0.0, 0.93, 0.0), vec3<f32>(0.50, 0.06, 0.09));
    let slotB = sdBox(p - vec3<f32>(0.0, 0.93, 0.0), vec3<f32>(0.09, 0.06, 0.50));
    crown = opSubtraction(slotA, crown);
    crown = opSubtraction(slotB, crown);

    // Slight rounding on the crown edges
    d = opSmoothUnion(d, crown - 0.008, 0.01);

    return d;
}

fn mapScene(p: vec3<f32>) -> f32 {
    // Rotate rook slowly around Y
    let c = cos(U.time * 0.7);
    let s = sin(U.time * 0.7);
    let rp = vec3<f32>(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);

    let rook = mapRook(rp);
    let floorPlane = p.y + 1.18;
    return min(rook, floorPlane);
}

fn calcNormal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, 0.0);
    return normalize(vec3<f32>(
        mapScene(p + e.xyy) - mapScene(p - e.xyy),
        mapScene(p + e.yxy) - mapScene(p - e.yxy),
        mapScene(p + e.yyx) - mapScene(p - e.yyx)
    ));
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    // @builtin(position) is top-left origin; flip Y to bottom-left.
    let frag_coord = vec2<f32>(frag.x, U.resolution.y - frag.y);
    var uv = -(frag_coord - 0.5 * U.resolution.xy) / U.resolution.y;
    uv.y = -uv.y;
    
        // Camera setup
    let ro = vec3<f32>(0.0, 0.35, 4.1);
    let target1 = vec3<f32>(0.0, -0.1, 0.0);
    let fwd = normalize(target1 - ro);
    let right = normalize(cross(fwd, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, fwd);
    let rd = normalize(fwd * 1.6 + right * uv.x + up * uv.y);

    // Raymarching loop
    var t = 0.0;
    var hit = false;
    for (var i = 0; i < 128; i++) {
        let p = ro + rd * t;
        let d = mapScene(p);
        if (d < 0.001) {
            hit = true;
            break;
        }
        t += d;
        if (t > 15.0) { break; }
    }

    var col = vec3<f32>(0.08, 0.09, 0.12); // Background
    if (hit) {
        let p = ro + rd * t;
        let n = calcNormal(p);
        let lightDir = normalize(vec3<f32>(0.6, 0.8, 0.5));
        let diff = max(dot(n, lightDir), 0.0);
        let spec = pow(max(dot(reflect(-lightDir, n), -rd), 0.0), 32.0);

        // Checkerboard floor vs. ivory rook material
        var baseCol = vec3<f32>(0.88, 0.84, 0.76);
        if (p.y < -1.175) {
            let checker = (floor(p.x * 1.5) + floor(p.z * 1.5)) % 2.0;
            baseCol = mix(vec3<f32>(0.18, 0.20, 0.24), vec3<f32>(0.45, 0.48, 0.52), abs(checker));
        }

        col = baseCol * (0.2 + 0.8 * diff) + vec3<f32>(0.35) * spec;
    }

    // Gamma correction
    col = pow(col, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(col, 1.0);
}
"""


def main() raises:
    print("=== wgpu-mojo: plasma (fullscreen fragment shader) ===")
    var instance = Instance()
    var adapter = instance.request_adapter()
    var device = adapter.request_device()
    var canvas = RenderCanvas(adapter, device, WIN_W, WIN_H, "wgpu-mojo · plasma")

    # Uniform buffer: 12 × f32 = 48 bytes (std140-safe layout).
    var uniforms = device.create_buffer(
        UInt64(48),
        WGPUBufferUsage.UNIFORM | WGPUBufferUsage.COPY_DST,
        label="plasma_uniforms",
    )

    var bgl = device.create_bind_group_layout(
        [BGL.buffer_uniform(UInt32(0), WGPUShaderStage.FRAGMENT.value)],
        "plasma_bgl",
    )
    var pl = device.create_pipeline_layout(bgl, "plasma_pl")
    var shader = device.create_shader_module_wgsl(PLASMA_WGSL, "plasma")
    var pipeline = device.create_render_pipeline(
        shader, "vs_main", "fs_main", canvas.surface_format(), pl,
        label="plasma_pipeline",
    )
    _ = shader^
    _ = pl^

    var bind_group = device.create_bind_group(
        bgl,
        [
            WGPUBindGroupEntry(
                null_opaque(), UInt32(0), uniforms.handle().raw,
                UInt64(0), WGPU_WHOLE_SIZE, null_opaque(), null_opaque(),
            )
        ],
        "plasma_bg",
    )
    _ = bgl^

    print("Rendering — close the window to quit.")
    var start_time = io.time.perf_counter()
    var frame_idx = 0

    while canvas.is_open():
        var elapsed = Float32((io.time.perf_counter() - start_time) / 1e9)
        canvas.poll()

        var frame = canvas.next_frame()
        if not frame.is_renderable():
            continue

        # resolution, time, mouse(0), frame, padding → 48 bytes.
        var u = List[Float32](capacity=12)
        u.append(Float32(WIN_W))   # resolution.x
        u.append(Float32(WIN_H))   # resolution.y
        u.append(Float32(1.0))     # resolution.z
        u.append(elapsed)          # time
        u.append(Float32(0.0))     # mouse.x
        u.append(Float32(0.0))     # mouse.y
        u.append(Float32(0.0))     # mouse.z
        u.append(Float32(0.0))     # mouse.w
        u.append(Float32(frame_idx))  # frame
        u.append(Float32(0.0))
        u.append(Float32(0.0))
        u.append(Float32(0.0))
        device.queue_write_data(uniforms, UInt64(0), u)

        var enc = device.create_command_encoder("plasma_frame")
        var rpass = enc.begin_surface_clear_pass(
            frame.texture,
            WGPUColor(Float64(0), Float64(0), Float64(0), Float64(1)),
            "plasma_pass",
        )
        rpass.set_pipeline(pipeline)
        rpass.set_bind_group(UInt32(0), bind_group)
        rpass.draw(UInt32(6), UInt32(1), UInt32(0), UInt32(0))
        rpass^.end()

        device.queue_submit(enc^.finish())
        canvas.present()
        frame_idx += 1

    print("Done. Rendered", frame_idx, "frames.")
    _ = uniforms^
