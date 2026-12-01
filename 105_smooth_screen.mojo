from time import perf_counter_ns
from memory import UnsafePointer
from wgpu import (
    Instance,
    WGPUBufferUsage,
    WGPUColor,
    WGPUShaderStage,
    BindGroupLayoutEntry,
    BindGroupEntry,
)
from wgpu.rendercanvas import RenderCanvas


# Must match WGSL uniform alignment (multiples of 16 bytes)
@register_passable("trivial")
struct SceneUniforms:
    var resolution_x: Float32
    var resolution_y: Float32
    var time: Float32
    var cam_yaw: Float32


comptime SDF_3D_WGSL = """
struct Uniforms {
    resolution: vec2<f32>,
    time: f32,
    cam_yaw: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    // Fullscreen triangle
    let uv = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

fn sd_torus(p: vec3<f32>, t: vec2<f32>) -> f32 {
    let q = vec2<f32>(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

fn scene_sdf(p: vec3<f32>) -> f32 {
    let sphere = length(p) - 0.65;
    let torus = sd_torus(p, vec2<f32>(1.0, 0.25));
    // Smooth blend between 3D sphere and torus
    let k = 0.25;
    let h = clamp(0.5 + 0.5 * (torus - sphere) / k, 0.0, 1.0);
    return mix(torus, sphere, h) - k * h * (1.0 - h);
}

fn calc_normal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, 0.0);
    return normalize(vec3<f32>(
        scene_sdf(p + e.xyy) - scene_sdf(p - e.xyy),
        scene_sdf(p + e.yxy) - scene_sdf(p - e.yxy),
        scene_sdf(p + e.yyx) - scene_sdf(p - e.yyx),
    ));
}

@fragment
fn fs_main(@builtin(position) frag_coord: vec4<f32>) -> @builtin(location(0)) vec4<f32> {
    var uv = (frag_coord.xy - 0.5 * u.resolution) / u.resolution.y;
    uv.y = -uv.y;

    // Orbit camera driven by uniform
    let angle = u.cam_yaw + u.time * 0.6;
    let ro = vec3<f32>(sin(angle) * 3.0, 1.1, cos(angle) * 3.0);
    let forward = normalize(-ro);
    let right = normalize(cross(forward, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, forward);
    let rd = normalize(forward + uv.x * right + uv.y * up);

    // Raymarch loop
    var t = 0.0;
    for (var i = 0; i < 64; i++) {
        let d = scene_sdf(ro + rd * t);
        if d < 0.001 || t > 10.0 {
            break;
        }
        t += d;
    }

    if t < 10.0 {
        let hit = ro + rd * t;
        let n = calc_normal(hit);
        let light_dir = normalize(vec3<f32>(0.6, 0.8, 0.5));
        let diff = max(dot(n, light_dir), 0.12);
        return vec4<f32>(vec3<f32>(0.25, 0.65, 0.95) * diff, 1.0);
    }

    return vec4<f32>(0.06, 0.07, 0.1, 1.0);
}
"""


def main() raises:
    var instance = Instance()
    var adapter = instance.request_adapter()
    var device = adapter.request_device()
    var canvas = RenderCanvas(adapter, device, 800, 600, "wgpu-mojo 3D SDF")

    # 1. Create 16-byte uniform buffer with COPY_DST so queue_write_data can update it
    var uniform_buf = device.create_buffer(
        size=UInt64(16),
        usage=WGPUBufferUsage.UNIFORM | WGPUBufferUsage.COPY_DST,
        label="sdf_uniforms",
    )

    # 2. Bind group layout & bind group for @group(0) @binding(0)
    var bgl_entries = List[BindGroupLayoutEntry]()
    bgl_entries.append(
        BindGroupLayoutEntry.uniform_buffer(
            binding=0, visibility=WGPUShaderStage.FRAGMENT
        )
    )
    var bgl = device.create_bind_group_layout(bgl_entries, "sdf_bgl")

    var bg_entries = List[BindGroupEntry]()
    bg_entries.append(
        BindGroupEntry.buffer(binding=0, buffer=uniform_buf, offset=0, size=16)
    )
    var bind_group = device.create_bind_group(bgl, bg_entries, "sdf_bg")

    # 3. Shader and render pipeline
    var shader = device.create_shader_module_wgsl(SDF_3D_WGSL, "sdf_3d")
    var layouts = List[OpaquePointer[MutUntrackedOrigin]]()
    layouts.append(bgl.handle())
    var pl = device.create_pipeline_layout(layouts, "sdf_pl")
    var pipeline = device.create_render_pipeline(
        shader, "vs_main", "fs_main", canvas.surface_format(), pl
    )

    var t0 = perf_counter_ns()

    while canvas.is_open():
        canvas.poll()
        var frame = canvas.next_frame()
        if not frame.is_renderable():
            continue

        var elapsed = Float32(perf_counter_ns() - t0) / 1_000_000_000.0
        var u = SceneUniforms(
            resolution_x=Float32(800.0),
            resolution_y=Float32(600.0),
            time=elapsed,
            cam_yaw=Float32(0.0),
        )

        # Upload uniform struct to GPU queue
        device.queue_write_data(uniform_buf, UInt64(0), u)

        var enc = device.create_command_encoder("sdf_frame")
        var rpass = enc.begin_surface_clear_pass(
            frame.texture,
            WGPUColor(Float64(0), Float64(0), Float64(0), Float64(1)),
            "sdf_pass",
        )
        rpass.set_pipeline(pipeline)
        rpass.set_bind_group(0, bind_group)
        rpass.draw(UInt32(3), UInt32(1), UInt32(0), UInt32(0))
        rpass^.end()

        device.queue_submit(enc^.finish())
        canvas.present()
