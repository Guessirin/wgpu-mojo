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
fn opSmoothUnion(d1: f32, d2: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return mix(d2, d1, h) - k * h * (1.0 - h);
}

fn opSmoothSubtraction(d1: f32, d2: f32, k: f32) -> f32 {
    let h = clamp(0.5 - 0.5 * (d2 + d1) / k, 0.0, 1.0);
    return mix(d2, -d1, h) + k * h * (1.0 - h);
}

fn sdSphere(p: vec3<f32>, r: f32) -> f32 {
    return length(p) - r;
}

fn sdTorus(p: vec3<f32>, t: vec2<f32>) -> f32 {
    let q = vec2<f32>(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

fn sdRoundCylinder(p: vec3<f32>, ra: f32, rb: f32, h: f32) -> f32 {
    let d = vec2<f32>(length(p.xz) - 2.0 * ra + rb, abs(p.y) - h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0))) - rb;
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

// --- Chess Queen 3D SDF ---

fn sdChessQueen(pos: vec3<f32>) -> f32 {
    // 1. Plinth & Base Moldings (y: 0.0 -> 0.45)
    var d = sdRoundCylinder(pos - vec3<f32>(0.0, 0.08, 0.0), 0.34, 0.04, 0.08);
    let baseStep = sdRoundCylinder(pos - vec3<f32>(0.0, 0.22, 0.0), 0.29, 0.04, 0.07);
    d = opSmoothUnion(d, baseStep, 0.03);
    
    let baseTorus = sdTorus(pos - vec3<f32>(0.0, 0.34, 0.0), vec2<f32>(0.50, 0.06));
    d = opSmoothUnion(d, baseTorus, 0.04);

    // 2. Concave Tapered Stem (y: 0.35 -> 1.55)
    // Pinch the radius slightly in the middle for an elegant silhouette
    let pinch = 0.06 * sin(clamp((pos.y - 0.35) / 1.2, 0.0, 1.0) * 3.14159);
    let stem = sdCappedCone(pos - vec3<f32>(0.0, 0.95, 0.0), 0.60, 0.46 - pinch, 0.25 - pinch);
    d = opSmoothUnion(d, stem, 0.06);

    // 3. Collar Rings (y: 1.55 -> 1.72)
    let collarLower = sdTorus(pos - vec3<f32>(0.0, 1.56, 0.0), vec2<f32>(0.34, 0.045));
    let collarUpper = sdTorus(pos - vec3<f32>(0.0, 1.66, 0.0), vec2<f32>(0.30, 0.035));
    d = opSmoothUnion(d, collarLower, 0.02);
    d = opSmoothUnion(d, collarUpper, 0.02);

    // 4. Flared Coronet / Crown (y: 1.70 -> 2.10)
    var crown = sdCappedCone(pos - vec3<f32>(0.0, 1.90, 0.0), 0.20, 0.26, 0.38);
    // Hollow out the top inside of the crown
    let crownHollow = sdCappedCone(pos - vec3<f32>(0.0, 1.98, 0.0), 0.16, 0.16, 0.30);
    crown = opSmoothSubtraction(crownHollow, crown, 0.02);

    // Carve 10 notches around the crown rim using polar repetition
    let sectors = 10.0;
    let angle = atan2(pos.z, pos.x);
    let sectorAngle = 6.2831853 / sectors;
    let repeatedAngle = ((angle + 3.14159265) % sectorAngle) - (sectorAngle * 0.5);
    let r = length(pos.xz);
    let pRep = vec3<f32>(r * cos(repeatedAngle), pos.y, r * sin(repeatedAngle));
    
    let notch = sdSphere(pRep - vec3<f32>(0.36, 2.12, 0.0), 0.085);
    crown = opSmoothSubtraction(notch, crown, 0.015);
    d = opSmoothUnion(d, crown, 0.03);

    // 5. Center Dome & Finial Bead (y: 1.95 -> 2.32)
    let dome = sdSphere(pos - vec3<f32>(0.0, 2.02, 0.0), 0.22);
    let finial = sdSphere(pos - vec3<f32>(0.0, 2.28, 0.0), 0.075);
    d = opSmoothUnion(d, dome, 0.03);
    d = opSmoothUnion(d, finial, 0.02);

    return d;
}

// --- Raymarching & Shading ---

fn map(p: vec3<f32>) -> f32 {
    // Rotate the queen slowly around Y
    let c = cos(U.time * 0.6);
    let s = sin(U.time * 0.6);
    let q = vec3<f32>(c * p.x + s * p.z, p.y + 1.1, -s * p.x + c * p.z);
    
    let queenDist = sdChessQueen(q);
    let floorDist = p.y + 1.1; // Board surface at y = -1.1
    return min(queenDist, floorDist);
}

fn calcNormal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, 0.0);
    return normalize(vec3<f32>(
        map(p + e.xyy) - map(p - e.xyy),
        map(p + e.yxy) - map(p - e.yxy),
        map(p + e.yyx) - map(p - e.yyx)
    ));
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    // @builtin(position) is top-left origin; flip Y to bottom-left.
    let frag_coord = vec2<f32>(frag.x, U.resolution.y - frag.y);
    
    var uv = -(frag_coord - 0.5 * U.resolution.xy) / U.resolution.y;
    uv.y = -uv.y;
    
    // Camera setup
    let ro = vec3<f32>(0.0, 0.6, 4.6);
    let ta = vec3<f32>(0.0, 0.05, 0.0);
    let ww = normalize(ta - ro);
    let uu = normalize(cross(ww, vec3<f32>(0.0, 1.0, 0.0)));
    let vv = cross(uu, ww);
    let rd = normalize(uv.x * uu + uv.y * vv + 1.6 * ww);

    // Raymarch loop
    var t = 0.0;
    var hit = false;
    for (var i = 0; i < 96; i++) {
        let d = map(ro + rd * t);
        if (d < 0.001) {
            hit = true;
            break;
        }
        t += d;
        if (t > 20.0) { break; }
    }

    var col = vec3<f32>(0.08, 0.09, 0.11); // Dark studio background
    if (hit) {
        let p = ro + rd * t;
        let n = calcNormal(p);
        let lightDir = normalize(vec3<f32>(0.6, 0.8, 0.5));
        
        // Simple PBR-style studio lighting
        let diff = max(dot(n, lightDir), 0.0);
        let halfVec = normalize(lightDir - rd);
        let spec = pow(max(dot(n, halfVec), 0.0), 48.0);
        let rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);

        // Distinguish floor vs. queen piece
        let isFloor = step(p.y, -1.098);
        let checker = abs(floor(p.x * 1.5) + floor(p.z * 1.5)) % 2.0;
        let floorCol = mix(vec3<f32>(0.18, 0.19, 0.21), vec3<f32>(0.75, 0.73, 0.68), checker);
        let queenCol = vec3<f32>(0.88, 0.84, 0.76); // Ivory / Boxwood finish

        let baseColor = mix(queenCol, floorCol, isFloor);
        col = baseColor * (0.2 + 0.8 * diff) + vec3<f32>(0.4) * spec + vec3<f32>(0.15) * rim;
    }

    // Gamma correction
    col = pow(col, vec3<f32>(0.4545));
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
