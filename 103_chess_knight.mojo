comptime KNIGHT_SNOW_WGSL = """
struct VertexOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOut {
    var quad = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0,  1.0)
    );
    var out: VertexOut;
    out.pos = vec4<f32>(quad[idx], 0.0, 1.0);
    out.uv = quad[idx];
    return out;
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

fn sdCapsule(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

// Returns vec2(distance, material_id: 0 = stone/wood body, 1 = snow mane)
fn map_scene(p: vec3<f32>) -> vec2<f32> {
    // Pedestal base
    let base = length(max(abs(vec2<f32>(length(p.xz), p.y + 0.85)) - vec2<f32>(0.55, 0.12), vec2<f32>(0.0))) - 0.04;
    // Neck & head
    let neck = sdCapsule(p, vec3<f32>(0.0, -0.7, 0.05), vec3<f32>(0.0, 0.35, -0.1), 0.26);
    let snout = sdCapsule(p, vec3<f32>(0.0, 0.32, -0.05), vec3<f32>(0.0, 0.15, 0.42), 0.17);
    let knight = smin(base, smin(neck, snout, 0.12), 0.1);

    // Snow mane along the back of the neck (-Z side) with ridged noise
    let ridge = sin(p.y * 28.0) * 0.025 + cos(p.x * 20.0) * 0.015;
    let mane = sdCapsule(p, vec3<f32>(0.0, -0.55, -0.22), vec3<f32>(0.0, 0.42, -0.28), 0.14) + ridge;

    if (mane < knight) {
        return vec2<f32>(mane, 1.0);
    }
    return vec2<f32>(knight, 0.0);
}

fn calc_normal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, 0.0);
    return normalize(vec3<f32>(
        map_scene(p + e.xyy).x - map_scene(p - e.xyy).x,
        map_scene(p + e.yxy).x - map_scene(p - e.yxy).x,
        map_scene(p + e.yyx).x - map_scene(p - e.yyx).x
    ));
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let ro = vec3<f32>(1.6, 0.1, 1.8);
    let target = vec3<f32>(0.0, -0.15, 0.0);
    let fwd = normalize(target - ro);
    let right = normalize(cross(fwd, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, fwd);
    let rd = normalize(fwd + (in.uv.x * 1.33) * right + in.uv.y * up);

    var t = 0.0;
    var mat = 0.0;
    for (var i = 0; i < 80; i++) {
        let res = map_scene(ro + rd * t);
        if (res.x < 0.001 || t > 8.0) {
            mat = res.y;
            break;
        }
        t += res.x;
    }

    var col = vec3<f32>(0.06, 0.09, 0.14); // Winter night sky
    if (t < 8.0) {
        let p = ro + rd * t;
        let n = calc_normal(p);
        let light = normalize(vec3<f32>(0.6, 0.9, 0.5));
        let diff = max(dot(n, light), 0.15);
        // Material 1 = bright snow mane, Material 0 = dark slate knight with snow-dusted top
        let snow_cap = smoothstep(0.4, 0.85, n.y);
        let base_col = mix(vec3<f32>(0.18, 0.22, 0.28), vec3<f32>(0.92, 0.96, 1.0), snow_cap);
        let mane_col = vec3<f32>(0.95, 0.98, 1.0);
        col = mix(base_col, mane_col, mat) * diff;
    }
    return vec4<f32>(col, 1.0);
}
"""
