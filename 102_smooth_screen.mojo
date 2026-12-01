from wgpu.instance import Instance
from wgpu.rendercanvas import RenderCanvas
from wgpu import WGPUColor

comptime RAYMARCH_3D_WGSL = """
struct VertexOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// Generates a single fullscreen triangle covering [-1, 1] NDC without a vertex buffer
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    var out: VertexOut;
    out.pos = vec4<f32>(pos[idx], 0.0, 1.0);
    out.uv = pos[idx];
    return out;
}

// Signed Distance Function for a smooth 3D sphere
fn map_scene(p: vec3<f32>) -> f32 {
    return length(p) - 1.0;
}

// Smooth surface normal via central differences
fn calc_normal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, 0.0);
    return normalize(vec3<f32>(
        map_scene(p + e.xyy) - map_scene(p - e.xyy),
        map_scene(p + e.yxy) - map_scene(p - e.yxy),
        map_scene(p + e.yyx) - map_scene(p - e.yyx)
    ));
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Aspect-corrected screen UV
    let aspect = 800.0 / 600.0;
    let uv = vec2<f32>(in.uv.x * aspect, in.uv.y);

    // Camera setup
    let ro = vec3<f32>(0.0, 0.0, 2.8);
    let rd = normalize(vec3<f32>(uv, -1.5));

    // Raymarch loop
    var t: f32 = 0.0;
    var hit = false;
    for (var i = 0; i < 64; i++) {
        let p = ro + rd * t;
        let d = map_scene(p);
        if (d < 0.001) {
            hit = true;
            break;
        }
        t += d;
        if (t > 10.0) { break; }
    }

    if (hit) {
        let p = ro + rd * t;
        let n = calc_normal(p);
        let light_dir = normalize(vec3<f32>(0.6, 0.8, 1.0));
        let diff = max(dot(n, light_dir), 0.08);
        let rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0) * 0.35;
        let col = vec3<f32>(0.2, 0.65, 1.0) * diff + vec3<f32>(rim);
        // Gamma correction for smooth visual gradients
        return vec4<f32>(pow(col, vec3<f32>(1.0 / 2.2)), 1.0);
    }

    // Smooth background gradient
    let bg = mix(vec3<f32>(0.04, 0.05, 0.08), vec3<f32>(0.12, 0.16, 0.24), in.uv.y * 0.5 + 0.5);
    return vec4<f32>(bg, 1.0);
}
"""

def main() raises:
    var instance = Instance()
    var adapter = instance.request_adapter()
    var device = adapter.request_device()

    var canvas = RenderCanvas(adapter, device, 800, 600, "wgpu-mojo: Smooth 3D Pixel Shader")
    var shader = device.create_shader_module_wgsl(RAYMARCH_3D_WGSL, "raymarch3d")
    var layout = device.create_pipeline_layout(List[OpaquePointer[MutUntrackedOrigin]](), "layout")

    var pipeline = device.create_render_pipeline(
        shader,
        "vs_main",
        "fs_main",
        canvas.surface_format(),
        layout,
        primitive_topology=UInt32(3),  # TriangleList
    )

    while canvas.is_open():
        canvas.poll()
        var frame = canvas.next_frame()
        if not frame.is_renderable():
            continue

        var enc = device.create_command_encoder("frame")
        var rpass = enc.begin_surface_clear_pass(
            frame.texture,
            WGPUColor(Float64(0.05), Float64(0.05), Float64(0.08), Float64(1.0)),
            "pass",
        )
        rpass.set_pipeline(pipeline)
        rpass.draw(UInt32(3), UInt32(1), UInt32(0), UInt32(0))
        rpass^.end()

        device.queue_submit(enc^.finish())
        canvas.present()

    # Keep pipeline and layout alive until loop exits (prevents Mojo ASAP destruction)
    _ = pipeline^
    _ = layout^
    _ = shader^
