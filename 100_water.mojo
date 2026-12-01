from wgpu import Instance, RenderCanvas

comptime WATER_POOL_WGSL = """
struct Uniforms {
    time: f32,
    aspect: f32,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0),
    );
    var out: VsOut;
    let p = quad[vid];
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = p * 0.5 + 0.5;
    return out;
}

fn wave_height(p: vec2<f32>, t: f32) -> f32 {
    let r1 = length(p - vec2<f32>(0.35, 0.45));
    let r2 = length(p - vec2<f32>(0.70, 0.65));
    return sin(r1 * 28.0 - t * 3.5) * 0.015 + cos(r2 * 22.0 - t * 2.7) * 0.012;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let h = wave_height(in.uv, u.time);
    let eps = 0.004;
    let hx = wave_height(in.uv + vec2<f32>(eps, 0.0), u.time) - h;
    let hy = wave_height(in.uv + vec2<f32>(0.0, eps), u.time) - h;
    let normal = normalize(vec3<f32>(-hx * 18.0, 1.0, -hy * 18.0));

    let light_dir = normalize(vec3<f32>(0.4, 0.85, 0.35));
    let diff = max(dot(normal, light_dir), 0.0);
    let spec = pow(max(dot(reflect(-light_dir, normal), vec3<f32>(0.0, 0.0, 1.0)), 0.0), 48.0);

    // Simple pool tile grid approximation under refracted UVs
    let refracted_uv = in.uv + normal.xz * 0.06;
    let tile = step(0.06, fract(refracted_uv * 10.0));
    let pool_floor = mix(vec3<f32>(0.12, 0.35, 0.50), vec3<f32>(0.22, 0.65, 0.78), tile.x * tile.y);

    let water_col = pool_floor * (0.55 + 0.45 * diff) + vec3<f32>(0.9, 0.96, 1.0) * spec * 0.65;
    return vec4<f32>(water_col, 1.0);
}
"""
