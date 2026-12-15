struct Uniforms {
    resolution: vec2<f32>,
    time: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOutput {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    var out: VertexOutput;
    out.pos = vec4<f32>(pos[idx], 0.0, 1.0);
    out.uv = pos[idx];
    return out;
}

// Smooth minimum for organic blending
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

fn sdCylinder(p: vec3<f32>, h: f32, r: f32) -> f32 {
    let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}

fn sdCapsule(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

// 3D Chess Knight SDF with segmented mane
fn map_knight(p_in: vec3<f32>) -> f32 {
    // Rotate knight around Y axis
    let c = cos(u.time * 0.8);
    let s = sin(u.time * 0.8);
    let p = vec3<f32>(c * p_in.x + s * p_in.z, p_in.y, -s * p_in.x + c * p_in.z);

    // 1. Turned Pedestal Base
    let base1 = sdCylinder(p - vec3<f32>(0.0, -0.85, 0.0), 0.12, 0.55);
    let base2 = sdCylinder(p - vec3<f32>(0.0, -0.68, 0.0), 0.08, 0.44);
    let collar = sdCylinder(p - vec3<f32>(0.0, -0.55, 0.0), 0.05, 0.36);
    var d = smin(base1, base2, 0.05);
    d = smin(d, collar, 0.04);

    // 2. Arched Neck & Chest
    let neck = sdCapsule(p, vec3<f32>(0.0, -0.5, 0.05), vec3<f32>(0.0, 0.35, -0.12), 0.25);
    d = smin(d, neck, 0.12);

    // 3. Head & Snout
    let snout = sdCapsule(p, vec3<f32>(0.0, 0.38, -0.05), vec3<f32>(0.0, 0.22, 0.42), 0.16);
    d = smin(d, snout, 0.1);

    // 4. Ears
    let ear_l = sdCapsule(p, vec3<f32>(-0.1, 0.45, -0.12), vec3<f32>(-0.12, 0.68, -0.18), 0.045);
    let ear_r = sdCapsule(p, vec3<f32>( 0.1, 0.45, -0.12), vec3<f32>( 0.12, 0.68, -0.18), 0.045);
    d = smin(d, min(ear_l, ear_r), 0.04);

    // 5. Sculpted Mane Ridge (layered overlapping capsules along the back of the neck)
    var mane = 1e5;
    for (var i = 0; i < 6; i++) {
        let t = f32(i) / 5.0;
        let y_pos = mix(0.45, -0.35, t);
        let z_pos = -0.24 - sin(t * 3.14159) * 0.12;
        let crest = sdCapsule(
            p,
            vec3<f32>(0.0, y_pos, z_pos + 0.08),
            vec3<f32>(0.0, y_pos - 0.06, z_pos - 0.08),
            0.065
        );
        mane = smin(mane, crest, 0.03);
    }
    d = smin(d, mane, 0.04);

    return d;
}

fn calc_normal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, 0.0);
    return normalize(vec3<f32>(
        map_knight(p + e.xyy) - map_knight(p - e.xyy),
        map_knight(p + e.yxy) - map_knight(p - e.yxy),
        map_knight(p + e.yyx) - map_knight(p - e.yyx)
    ));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let aspect = u.resolution.x / u.resolution.y;
    let uv = vec2<f32>(in.uv.x * aspect, in.uv.y);

    let ro = vec3<f32>(0.0, 0.0, 2.4);
    let rd = normalize(vec3<f32>(uv, -1.5));

    var t = 0.0;
    var hit = false;
    for (var i = 0; i < 96; i++) {
        let p = ro + rd * t;
        let d = map_knight(p);
        if (d < 0.001) {
            hit = true;
            break;
        }
        t += d;
        if (t > 6.0) { break; }
    }

    if (!hit) {
        return vec4<f32>(0.08, 0.09, 0.12, 1.0);
    }

    let p = ro + rd * t;
    let n = calc_normal(p);
    let light_dir = normalize(vec3<f32>(0.6, 0.8, 0.7));
    let diff = max(dot(n, light_dir), 0.0);
    let rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);

    // Ivory chess piece shading
    let base_col = vec3<f32>(0.92, 0.88, 0.80);
    let color = base_col * (0.2 + 0.8 * diff) + vec3<f32>(0.25, 0.28, 0.35) * rim;
    return vec4<f32>(color, 1.0);
}
