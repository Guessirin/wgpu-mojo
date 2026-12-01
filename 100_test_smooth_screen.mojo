from memory import UnsafePointer
from wgpu.instance import Instance
from wgpu.rendercanvas import RenderCanvas
from wgpu._ffi.structs import WGPUColor
from wgpu import WGPUBufferUsage

comptime SHADER_WGSL = """
struct Uniforms {
    resolution: vec2<f32>,
    time: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VSOut {
    @builtin(position) pos: vec4<f32>,
};

// Fullscreen triangle covering clip space (-1..1) with 3 vertices
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
    var out: VSOut;
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

// Smooth 3D SDF sphere
fn map_scene(p: vec3<f32>) -> f32 {
    let offset = vec3<f32>(sin(u.time) * 0.6, cos(u.time * 0.8) * 0.3, 0.0);
    return length(p - offset) - 0.85;
}

fn calc_normal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, 0.0);
    return normalize(vec3<f32>(
        map_scene(p + e.xyy) - map_scene(p - e.xyy),
        map_scene(p + e.yxy) - map_scene(p - e.yxy),
        map_scene(p + e.yyx) - map_scene(p - e.yyx)
    ));
}

@fragment
fn fs_main(@builtin(position) frag_coord: vec4<f32>) -> @location(0) vec4<f32> {
    // Center UVs and correct aspect ratio for smooth isotropic pixels
    let uv = (frag_coord.xy - 0.5 * u.resolution) / u.resolution.y;

    // Camera setup
    let ro = vec3<f32>(0.0, 0.0, 2.5);
    let rd = normalize(vec3<f32>(uv.x, -uv.y, -1.2));

    // Raymarch loop
    var t = 0.0;
    var hit = false;
    var min_dist = 100.0;

    for (var i = 0; i < 64; i++) {
        let p = ro + rd * t;
        let d = map_scene(p);
        min_dist = min(min_dist, d);
        if (d < 0.001) {
            hit = true;
            break;
        }
        t += d;
        if (t > 10.0) { break; }
    }

    // Smooth background gradient
    var col = mix(vec3<f32>(0.05, 0.07, 0.12), vec3<f32>(0.12, 0.16, 0.25), uv.y + 0.5);

    if (hit) {
        let p = ro + rd * t;
        let n = calc_normal(p);
        let light_dir = normalize(vec3<f32>(0.6, 0.8, 0.5));
        let diff = max(dot(n, light_dir), 0.0);
        let rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
        col = vec3<f32>(0.2, 0.65, 0.95) * (diff + 0.15) + vec3<f32>(0.4, 0.8, 1.0) * rim * 0.5;
    } else {
        // Soft anti-aliased edge glow
        let glow = smoothstep(0.03, 0.0, min_dist);
        col = mix(col, vec3<f32>(0.4, 0.8, 1.0), glow * 0.6);
    }

    // Gamma correction for smooth perceptual gradients
    col = pow(col, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(col, 1.0);
}
"""

def main() raises:
    var instance = Instance()
    var adapter = instance.request_adapter()
    var device = adapter.request_device()
    var canvas = RenderCanvas(adapter, device, 800, 600, "wgpu-mojo: smooth 3D pixel shader")

    # Uniform buffer: [width, height, time, pad] (16 bytes)
    var uniform_data = InlineArray[Float32, 4](800.0, 600.0, 0.0, 0.0)
    var uniform_buf = device.create_buffer(16, WGPUBufferUsage.UNIFORM | WGPUBufferUsage.COPY_DST, "uniforms")

    var shader = device.create_shader_module_wgsl(SHADER_WGSL, "raymarch")
    var pipeline = device.create_render_pipeline(
        shader,
        "vs_main",
        "fs_main",
        canvas.surface_format(),
    )

    var bind_group = device.create_bind_group(
        pipeline.get_bind_group_layout(0),
        uniform_buf,
        0,
        16,
    )

    var t = Float32(0.0)
    while canvas.is_open():
        canvas.poll()
        var frame = canvas.next_frame()
        if not frame.is_renderable():
            continue

        t += 0.016
        uniform_data[0] = Float32(canvas.width())
        uniform_data[1] = Float32(canvas.height())
        uniform_data[2] = t
        device.queue_write_buffer(uniform_buf, 0, UnsafePointer.address_of(uniform_data).bitcast[UInt8](), 16)

        var enc = device.create_command_encoder("frame")
        var rpass = enc.begin_surface_clear_pass(
            frame.texture,
            WGPUColor(0.0, 0.0, 0.0, 1.0),
            "pass",
        )
        rpass.set_pipeline(pipeline)
        rpass.set_bind_group(0, bind_group)
        rpass.draw(3, 1, 0, 0)
        rpass^.end()

        device.queue_submit(enc^.finish())
        canvas.present()
