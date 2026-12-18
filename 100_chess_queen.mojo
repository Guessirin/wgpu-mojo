struct VSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VSOut {
    // Fullscreen triangle covering clip space [-1, 1]
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    var out: VSOut;
    out.pos = vec4<f32>(positions[idx], 0.0, 1.0);
    out.uv = positions[idx];
    return out;
}

// --- SDF Primitives & Operators ---
fn sd_sphere(p: vec3<f32>, r: f32) -> f32 {
    return length(p) - r;
}

fn sd_torus(p: vec3<f32>, t: vec2<f32>) -> f32 {
    let q = vec2<f32>(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

fn sd_capped_cone(p: vec3<f32>, h: f32, r1: f32, r2: f32) -> f32 {
    let q = vec2<f32>(length(p.xz), p.y);
    let k1 = vec2<f32>(r2, h);
    let k2 = vec2<f32>(r2 - r1, 2.0 * h);
    let ca = vec2<f32>(q.x - min(q.x, select(r2, r1, q.y < 0.0)), abs(q.y) - h);
    let cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
    let s = select(1.0, -1.0, cb.x < 0.0 && ca.y < 0.0);
    return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}

fn op_smooth_union(d1: f32, d2: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return mix(d2, d1, h) - k * h * (1.0 - h);
}

// --- 3D Chess Queen SDF ---
fn sd_queen(p: vec3<f32>) -> f32 {
    // 1. Base pedestal
    var d = sd_capped_cone(p - vec3<f32>(0.0, -1.05, 0.0), 0.12, 0.52, 0.48);
    d = op_smooth_union(d, sd_torus(p - vec3<f32>(0.0, -0.92, 0.0), vec2<f32>(0.44, 0.06)), 0.03);
    d = op_smooth_union(d, sd_capped_cone(p - vec3<f32>(0.0, -0.80, 0.0), 0.10, 0.43, 0.34), 0.03);

    // 2. Slender tapered stem
    d = op_smooth_union(d, sd_capped_cone(p - vec3<f32>(0.0, -0.10, 0.0), 0.62, 0.32, 0.16), 0.06);

    // 3. Double neck collar rings
    d = op_smooth_union(d, sd_torus(p - vec3<f32>(0.0, 0.52, 0.0), vec2<f32>(0.24, 0.04)), 0.02);
    d = op_smooth_union(d, sd_torus(p - vec3<f32>(0.0, 0.60, 0.0), vec2<f32>(0.21, 0.035)), 0.02);

    // 4. Flared coronet cup
    let cup = sd_capped_cone(p - vec3<f32>(0.0, 0.78, 0.0), 0.16, 0.17, 0.27);
    let hollow = sd_capped_cone(p - vec3<f32>(0.0, 0.84, 0.0), 0.14, 0.12, 0.22);
    var coronet = max(cup, -hollow);

    // 8-point crown scallops cut around the rim
    let angle = atan2(p.z, p.x);
    let teeth = cos(angle * 8.0) * 0.035;
    coronet = max(coronet, p.y - (0.91 + teeth));
    d = op_smooth_union(d, coronet, 0.02);

    // 5. Central dome & spherical finial
    d = op_smooth_union(d, sd_sphere(p - vec3<f32>(0.0, 0.88, 0.0), 0.14), 0.02);
    d = op_smooth_union(d, sd_sphere(p - vec3<f32>(0.0, 1.05, 0.0), 0.055), 0.015);

    return d;
}

fn map_scene(p: vec3<f32>) -> f32 {
    let floor_d = p.y + 1.17;
    return min(sd_queen(p), floor_d);
}

fn calc_normal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, 0.0);
    return normalize(vec3<f32>(
        map_scene(p + e.xyy) - map_scene(p - e.xyy),
        map_scene(p + e.yxy) - map_scene(p - e.yxy),
        map_scene(p + e.yyx) - map_scene(p - e.yyx)
    ));
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let aspect = 800.0 / 600.0;
    let uv = vec2<f32>(in.uv.x * aspect, in.uv.y);

    // Camera setup
    let ro = vec3<f32>(0.0, 0.25, 3.1);
    let target = vec3<f32>(0.0, -0.05, 0.0);
    let fwd = normalize(target - ro);
    let right = normalize(cross(fwd, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, fwd);
    let rd = normalize(fwd * 1.6 + right * uv.x + up * uv.y);

    // Raymarching loop
    var t = 0.0;
    var hit = false;
    for (var i = 0; i < 96; i++) {
        let p = ro + rd * t;
        let d = map_scene(p);
        if (d < 0.001) {
            hit = true;
            break;
        }
        t += d;
        if (t > 12.0) { break; }
    }

    var col = vec3<f32>(0.07, 0.08, 0.11); // Dark studio background
    if (hit) {
        let p = ro + rd * t;
        let n = calc_normal(p);
        let light_dir = normalize(vec3<f32>(0.6, 0.85, 0.7));
        let diff = max(dot(n, light_dir), 0.0);
        let rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);

        // Distinguish floor vs ivory queen
        let is_floor = (p.y + 1.17) < 0.005;
        let base_albedo = select(vec3<f32>(0.92, 0.88, 0.80), vec3<f32>(0.18, 0.20, 0.24), is_floor);
        col = base_albedo * (0.18 + 0.82 * diff) + vec3<f32>(0.25, 0.28, 0.35) * rim * 0.4;
    }

    return vec4<f32>(pow(col, vec3<f32>(1.0 / 2.2)), 1.0);
}
