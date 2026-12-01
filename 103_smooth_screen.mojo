from wgpu import (
    Instance,
    RenderCanvas,
    WGPUBufferUsage,
    WGPUShaderStage,
    WGPUColor,
    BindGroupLayoutEntry,
    BindGroupEntry,
)
from memory import UnsafePointer

comptime SDF_3D_WGSL = """
struct Uniforms {
    resolution: vec2<f32>,
    time: f32,
    _pad0: f32,
    cam_pos: vec3<f32>,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VertexOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
    // Fullscreen triangle
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var out: VertexOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = positions[vid];
    return out;
}

// 3D Signed Distance Function: smooth union of a sphere and a box
fn sd_sphere(p: vec3<f32>, r: f32) -> f32 {
    return length(p) - r;
}

fn sd_box(p: vec3<f32>, b: vec3<f32>) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn map_scene(p: vec3<f32>) -> f32 {
    let sphere_pos = p - vec3<f32>(sin(u.time) * 0.9, 0.0, 0.0);
    let d1 = sd_sphere(sphere_pos, 0.65);
    let d2 = sd_box(p, vec3<f32>(0.5, 0.5, 0.5));
    // Smooth minimum (k = 0.25)
    let h = clamp(0.5 + 0.5 * (d2 - d1) / 0.25, 0.0, 1.0);
    return mix(d2, d1, h) - 0.25 * h * (1.0 - h);
}

fn calc_normal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, 0.0);
    return normalize(vec3<f32>(
        map_scene(p + e.xyy) - map_scene(p - e.xyy),
        map_scene(p + e.yxy) - map_scene(p - e.yxy),
        map_scene(p + e.yyx) - map_scene(p - e.yyx),
    ));
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let aspect = u.resolution.x / u.resolution.y;
    let uv = vec2<f32>(in.uv.x * aspect, in.uv.y);

    let ro = u.cam_pos;
    let rd = normalize(vec3<f32>(uv, -1.5));

    var t = 0.0;
    for (var i = 0; i < 64; i++) {
        let p = ro + rd * t;
        let d = map_scene(p);
        if d < 0.001 {
            let n = calc_normal(p);
            let light_dir = normalize(vec3<f32>(0.6, 0.8, 0.5));
            let diff = max(dot(n, light_dir), 0.1);
            return vec4<f32>(vec3<f32>(0.2, 0.7, 0.9) * diff, 1.0);
        }
        t += d;
        if t > 20.0 { break; }
    }
    return vec4<f32>(0.05, 0.06, 0.09, 1.0);
}
"""

def main() raises:
    var instance = Instance()
    var adapter = instance.request_adapter()
    var device = adapter.request_device()
    var canvas = RenderCanvas(adapter, device, 800, 600, "3D SDF Raymarch")

    # 8 floats = 32 bytes (16-byte aligned for WGSL uniform block)
    var uniform_buf = device.create_buffer(
        size=UInt64(32),
        usage=WGPUBufferUsage.UNIFORM | WGPUBufferUsage.COPY_DST,
        label="sdf_uniforms",
    )

    var bgl = device.create_bind_group_layout(
        [BindGroupLayoutEntry.uniform_buffer(0, WGPUShaderStage.FRAGMENT)],
        "sdf_bgl",
    )
    var bind_group = device.create_bind_group(
        bgl,
        [BindGroupEntry.buffer(0, uniform_buf, UInt64(0), UInt64(32))],
        "sdf_bg",
    )

    var shader = device.create_shader_module_wgsl(SDF_3D_WGSL, "sdf_shader")
    var pl = device.create_pipeline_layout([bgl.handle()], "sdf_pl")
    var pipeline = device.create_render_pipeline(
        shader, "vs_main", "fs_main", canvas.surface_format(), pl
    )

    var t = Float32(0.0)
    while canvas.is_open():
        canvas.poll()
        var frame = canvas.next_frame()
        if not frame.is_renderable():
            continue

        t += 0.016

        # Pack uniform data matching WGSL struct layout (8 x Float32 = 32 bytes)
        var u_data = List[Float32](capacity=8)
        u_data.append(Float32(800.0))  # resolution.x
        u_data.append(Float32(600.0))  # resolution.y
        u_data.append(t)               # time
        u_data.append(Float32(0.0))    # _pad0
        u_data.append(Float32(0.0))    # cam_pos.x
        u_data.append(Float32(0.0))    # cam_pos.y
        u_data.append(Float32(2.8))    # cam_pos.z
        u_data.append(Float32(0.0))    # _pad1

        # Upload uniform data to the GPU queue at byte offset 0
        device.queue_write_data(uniform_buf, UInt64(0), u_data)

        var enc = device.create_command_encoder("sdf_frame")
        var rpass = enc.begin_surface_clear_pass(
            frame.texture,
            WGPUColor(0.05, 0.06, 0.09, 1.0),
            "sdf_pass",
        )
        rpass.set_pipeline(pipeline)
        rpass.set_bind_group(UInt32(0), bind_group)
        rpass.draw(UInt32(3), UInt32(1), UInt32(0), UInt32(0))
        rpass^.end()

        device.queue_submit(enc^.finish())
        canvas.present()
