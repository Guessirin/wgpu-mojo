from wgpu import Instance, RequestAdapterOptions

# Exported function callable from JavaScript / PixiJS host
@export
fn init_gpu() -> Int32:
    var instance = Instance()
    # Initialize adapter, device, and render pipeline...
    return 0
