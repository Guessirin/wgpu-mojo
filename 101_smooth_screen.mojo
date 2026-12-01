from wgpu.instance import Instance
from wgpu.rendercanvas import RenderCanvas
from wgpu import WGPUColor

comptime SMOOTH_3D_WGSL = """
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// Fullscreen triangle trick: 3 vertices cover the entire [-1, 1] screen
// without needing a vertex buffer.
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = f32(i32(vid) / 2) * 4.0 - 1.0;
    let y = f32(i32(vid) % 2) * 4.0 - 1.0;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    // Normalized UV coordinates with aspect ratio correction (800x600)
    out.uv = vec2<f32>(x * (800.0 / 600.0), y);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // 1. Setup 3D camera ray per screen pixel
    let ro = vec3<f32>(0.0, 0.0, 2.5);               // Ray origin
    let rd = normalize(vec3<f32>(in.uv, -1.5));      // Ray direction

    // 2. Analytic ray-sphere intersection (radius = 1.0 at origin)
    let b = dot(ro, rd);
    let c = dot(ro, ro) - 1.0;
    let h = b * b - c;

    // Smooth background gradient
    let bg = mix(vec3<f32>(0.05, 0.07, 0.12), vec3<f32>(0.15, 0.22, 0.35), in.uv.y * 0.5 + 0.5);

    if (h < 0.0) {
        return vec4<f32>(bg, 1.0);
    }

    // 3. Hit point, smooth surface normal, and diffuse + specular lighting
    let t = -b - sqrt(h);
    let hit_pos = ro + rd * t;
    let normal = normalize(hit_pos);

    let light_dir = normalize(vec3<f32>(0.6, 0.8, 0.7));
    let diff = max(dot(normal, light_dir), 0.0);
    let view_dir = -rd;
    let half_vec = normalize(light_dir + view_dir);
    let spec = pow(max(dot(normal, half_vec), 0.0), 48.0);

    // Smoothly blend surface color and anti-alias the silhouette edge
    let base_color = 0.5 + 0.5 * normal; // Smooth RGB normal shading
    let lit_color = base_color * (0.15 + 0.85 * diff) + vec3<f32>(0.9) * spec;
    let edge_alpha = smoothstep(0.0, 0.04, h); // Smooth pixel edge

    let final_rgb = mix(bg, lit_color, edge_alpha);
    return vec4<f32>(final_rgb, 1.0);
}
"""

def main() raises:
    var instance = Instance()
    var adapter = instance.request_adapter()
    var device = adapter.request_device()

    var canvas = RenderCanvas(adapter, device, 800, 600, "wgpu-mojo: Smooth 3D Pixel Shader")
    var shader = device.create_shader_module_wgsl(SMOOTH_3D_WGSL, "smooth_3d")

    var empty_bgls = List[OpaquePointer[MutUntrackedOrigin]]()
    var pipeline_layout = device.create_pipeline_layout(empty_bgls, "layout")

    var pipeline = device.create_render_pipeline(
        shader,
        "vs_main",
        "fs_main",
        canvas.surface_format(),
        pipeline_layout,
        primitive_topology=UInt32(3), # TriangleList
    )

    while canvas.is_open():
        canvas.poll()
        var frame = canvas.next_frame()
        if not frame.is_renderable():
            continue

        var enc = device.create_command_encoder("frame")
        var rpass = enc.begin_surface_clear_pass(
            frame.texture,
            WGPUColor(Float64(0.05), Float64(0.07), Float64(0.12), Float64(1.0)),
            "pass",
        )
        rpass.set_pipeline(pipeline)
        rpass.draw(UInt32(3), UInt32(1), UInt32(0), UInt32(0))
        rpass^.end()

        device.queue_submit(enc^.finish())
        canvas.present()
