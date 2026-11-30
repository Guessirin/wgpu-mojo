from memory import UnsafePointer
from time import perf_counter_ns
from wgpu.instance import Instance
from wgpu.rendercanvas import RenderCanvas
from wgpu._ffi.structs import WGPUColor
from wgpu._ffi.enums import WGPUBufferUsage, WGPUShaderStage

# 16-byte aligned uniform block matching WGSL `Uniforms`
@register_passable("trivial")
struct Uniforms:
    var res_x: Float32
    var res_y: Float32
    var time: Float32
    var _pad: Float32

comptime RAYMARCH_WGSL = """
struct Uniforms {
    resolution: vec2<f32>,
    time: f32,
};

@group(0) @binding(0) var<uniform> U: Uniforms;

struct VertexOut {
    @builtin(position) pos: vec4<f32>,
};

// Fullscreen triangle (3 vertices cover [-1, 1] clip space without vertex buffers)
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    var out: VertexOut;
    out.pos = vec4<f32>(pos[vid], 0.0, 1.0);
    return out;
}

// Smooth minimum (polynomial smin) for organic SDF blending
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// Scene Signed Distance Function
fn map(p: vec3<f32>) -> f32 {
    let d_sphere = length(p - vec3<f32>(sin(U.time) * 0.8, 0.0, 0.0)) - 0.75;
    let d_orbit  = length(p - vec3<f32>(-sin(U.time) * 0.8, cos(U.time) * 0.4, 0.0)) - 0.55;
    return smin(d_sphere, d_orbit, 0.45);
}

// Tetrahedron normal estimation
fn calc_normal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(1.0, -1.0) * 0.0005;
    return normalize(
        e.xyy * map(p + e.xyy) +
        e.yyx * map(p + e.yyx) +
        e.yxy * map(p + e.yxy) +
        e.xxx * map(p + e.xxx)
    );
}

@fragment
fn fs_main(@builtin(position) frag_coord: vec4<f32>) -> @location(0) vec4<f32> {
    // Aspect-ratio-corrected normalized screen coordinates [-1, 1]
    // Flip Y so +Y points up in world space
    let uv = (frag_coord.xy * 2.0 - U.resolution) / U.resolution.y;
    let screen_uv = vec2<f32>(uv.x, -uv.y);

    // Ray Origin (ro) and normalized Ray Direction (rd)
    let ro = vec3<f32>(0.0, 0.0, 3.0);
    let rd = normalize(vec3<f32>(screen_uv, -1.5));

    // Raymarching loop
    var t: f32 = 0.0;
    var hit = false;
    for (var i = 0; i < 96; i++) {
        let p = ro + rd * t;
        let d = map(p);
        if (d < 0.001) {
            hit = true;
            break;
        }
        t += d;
        if (t > 20.0) {
            break;
        }
    }

    // Smooth background gradient
    var col = mix(vec3<f32>(0.06, 0.08, 0.12), vec3<f32>(0.15, 0.20, 0.28), frag_coord.y / U.resolution.y);

    if (hit) {
        let p = ro + rd * t;
        let n = calc_normal(p);
        let light_dir = normalize(vec3<f32>(0.6, 0.8, 0.7));
        
        // Smooth diffuse + rim lighting
        let diff = max(dot(n, light_dir), 0.0);
        let rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
        col = vec3<f32>(0.2, 0.65, 0.95) * diff + vec3<f32>(0.9, 0.95, 1.0) * rim * 0.5 + 0.08;
    }

    // Gamma correction
    col = pow(col, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(col, 1.0);
}
"""

def main() raises:
    var instance = Instance()
    var adapter = instance.request_adapter()
    var device = adapter.request_device()
    var canvas = RenderCanvas(adapter, device, 1280, 720, "wgpu-mojo: Smooth Raymarch")

    # Uniform buffer (16 bytes)
    var uniform_buf = device.create_buffer(
        size=16,
        usage=WGPUBufferUsage.UNIFORM | WGPUBufferUsage.COPY_DST,
        label="uniforms",
    )

    # Bind group layout & bind group for @group(0) @binding(0)
    var bgl = device.create_bind_group_layout_uniform(binding=0, visibility=WGPUShaderStage.FRAGMENT)
    var bind_group = device.create_bind_group_buffer(bgl, binding=0, buffer=uniform_buf, offset=0, size=16)
    var pl = device.create_pipeline_layout_single(bgl, "raymarch_pl")

    var shader = device.create_shader_module_wgsl(RAYMARCH_WGSL, "raymarch_shader")
    var pipeline = device.create_render_pipeline(
        shader,
        "vs_main",
        "fs_main",
        canvas.surface_format(),
        pl,
    )

    var start_ns = perf_counter_ns()

    while canvas.is_open():
        canvas.poll()
        var frame = canvas.next_frame()
        if not frame.is_renderable():
            continue

        # Read current surface/framebuffer resolution dynamically each frame
        var w = Float32(frame.width)
        var h = Float32(frame.height)
        var elapsed = Float32(perf_counter_ns() - start_ns) / 1e9

        var u = Uniforms(res_x=w, res_y=h, time=elapsed, _pad=0.0)
        device.queue_write_buffer(uniform_buf, 0, UnsafePointer(to=u).bitcast[UInt8](), 16)

        var enc = device.create_command_encoder("frame")
        var rpass = enc.begin_surface_clear_pass(
            frame.texture,
            WGPUColor(0.0, 0.0, 0.0, 1.0),
            "raymarch_pass",
        )
        rpass.set_pipeline(pipeline)
        rpass.set_bind_group(0, bind_group)
        rpass.draw(UInt32(3), UInt32(1), UInt32(0), UInt32(0))
        rpass^.end()

        device.queue_submit(enc^.finish())
        canvas.present()
