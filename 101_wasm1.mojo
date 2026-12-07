from memory import UnsafePointer
from wgpu import WGPUColor, WGPUTextureUsage
from wgpu.instance import Instance
from wgpu.surface import create_surface_canvas, Surface
from wgpu.web.boot import GPUBoot

comptime CLEAR_WGSL = """
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 0.5),
        vec2<f32>(-0.5, -0.5),
        vec2<f32>(0.5, -0.5)
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.2, 0.7, 0.9, 1.0);
}
"""

struct AppState:
    var instance: Instance
    var surface: Surface
    var boot: GPUBoot
    var initialized: Bool

    fn __init__(out self):
        self.instance = Instance()
        self.surface = create_surface_canvas(self.instance._lib, self.instance, "#canvas")
        self.boot = GPUBoot(self.instance, self.surface)
        self.initialized = False

@export("init", ABI="C")
fn init() -> UnsafePointer[AppState]:
    var ptr = UnsafePointer[AppState].alloc(1)
    ptr.init_pointee_move(AppState())
    return ptr

@export("frame", ABI="C")
fn frame(state: UnsafePointer[AppState], dt: Float64):
    # Step async adapter/device initialization one frame at a time
    if not state[].boot.step():
        return

    var device = state[].boot.device()
    if not state[].initialized:
        state[].surface.configure(device, 800, 600)
        state[].initialized = True

    var tex = state[].surface.get_current_texture()
    var view = tex.create_view()
    var enc = device.create_command_encoder("frame")
    var rpass = enc.begin_render_pass_clear(
        view,
        WGPUColor(0.1, 0.1, 0.15, 1.0),
        "clear_pass",
    )
    rpass^.end()
    device.queue_submit(enc^.finish())
    # Note: surface.present() is a no-op on web; browser presents automatically
