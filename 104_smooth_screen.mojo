from math import sin, cos
from wgpu.instance import Instance
from wgpu.rendercanvas import RenderCanvas
from wgpu import WGPUBufferUsage, WGPUColor

comptime SDF_WGSL = """
struct Uniforms {
    resolution : vec2<f32>,
    time       : f32,
    cam_dist   : f32,
    cam_yaw    : f32,
    cam_pitch  : f32,
    _pad0      : f32,
    _pad1      : f32,
};

@group(0) @binding(0) var<uniform> U : Uniforms;

@vertex
fn vs_main(@builtin(vertex_index) vid : u32) -> @builtin(position) vec4<f32> {
    // Fullscreen triangle
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn sd_sphere(p : vec3<f32>, r : f32) -> f32 {
    return length(p) - r;
}

@fragment
fn fs_main(@builtin(position) frag_coord : vec4<f32>) -> @builtin(location(0)) vec4<f32> {
    let uv = (frag_coord.xy * 2.0 - U.resolution) / U.resolution.y;

    // Orbit camera from uploaded uniforms
    let ro = vec3<f32>(
        U.cam_dist * cos(U.cam_pitch) * sin(U.cam_yaw),
        U.cam_dist * sin(U.cam_pitch),
        U.cam_dist * cos(U.cam_pitch) * cos(U.cam_yaw)
    );
    let forward = normalize(-ro);
    let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), forward));
    let up = cross(forward, right);
    let rd = normalize(forward + uv.x * right - uv.y * up);

    // Raymarch 3D SDF
    var t = 0.0;
    for (var i = 0; i < 64; i++) {
        let p = ro + rd * t;
        let d = sd_sphere(p, 1.0 + 0.15 * sin(U.time * 3.0));
        if d < 0.001 {
            let n = normalize(p);
            let light = max(dot(n, normalize(vec3<f32>(1.0, 2.0, 1.5))), 0.1);
            return vec4<f32>(vec3<f32>(0.2, 0.7, 1.0) * light, 1.0);
        }
        t += d;
        if t > 20.0 { break; }
    }
    return vec4<f32>(0.05, 0.05, 0.08, 1.0);
}
"""

def main() raises:
    var instance = Instance()
    var adapter = instance.request_adapter()
    var device = adapter.request_device()
    var canvas = RenderCanvas(adapter, device, 800, 600, "3D SDF queue_write_data")

    # 8 floats * 4 bytes = 32 bytes (16-byte aligned for WGSL uniform block)
    var uniform_buf = device.create_buffer(
        size=UInt64(32),
        usage=WGPUBufferUsage.UNIFORM | WGPUBufferUsage.COPY_DST,
        label="sdf_uniforms",
    )

    var shader = device.create_shader_module_wgsl(SDF_WGSL, "sdf_shader")
    var bgl = device.create_bind_group_layout_uniform(binding=0, visibility=0x2) # Fragment
    var bind_group = device.create_bind_group_buffer(bgl, binding=0, buffer=uniform_buf, offset=0, size=32)
    var pl = device.create_pipeline_layout_single(bgl, "sdf_pl")
    var pipeline = device.create_render_pipeline(
        shader, "vs_main", "fs_main", canvas.surface_format(), pl
    )

    var t: Float32 = 0.0
    var u_data = List[Float32](capacity=8)
    for _ in range(8):
        u_data.append(0.0)

    while canvas.is_open():
        canvas.poll()
        var frame = canvas.next_frame()
        if not frame.is_renderable():
            continue

        # Update uniform values on CPU
        u_data[0] = Float32(canvas.width())
        u_data[1] = Float32(canvas.height())
        u_data[2] = t                  # time
        u_data[3] = 3.5                # cam_dist
        u_data[4] = t * 0.6            # cam_yaw
        u_data[5] = 0.35               # cam_pitch

        # Upload uniform data to GPU queue at byte offset 0
        device.queue_write_data(uniform_buf, UInt64(0), u_data)

        var enc = device.create_command_encoder("frame")
        var rpass = enc.begin_surface_clear_pass(
            frame.texture,
            WGPUColor(0.0, 0.0, 0.0, 1.0),
            "sdf_pass",
        )
        rpass.set_pipeline(pipeline)
        rpass.set_bind_group(0, bind_group)
        rpass.draw(UInt32(3), UInt32(1), UInt32(0), UInt32(0))
        rpass^.end()

        device.queue_submit(enc^.finish())
        canvas.present()
        t += 0.016
