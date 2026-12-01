struct Uniforms {
    resolution: vec2<f32>,
    time: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VertexOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
    // Fullscreen triangle
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    var out: VertexOut;
    out.pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = pos[vid];
    return out;
}

// --- SDF Primitives & Operators ---

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

fn sdSphere(p: vec3<f32>, r: f32) -> f32 {
    return length(p) - r;
}

fn sdCappedCylinder(p: vec3<f32>, h: f32, r: f32) -> f32 {
    let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}

fn sdCapsule(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

fn sdRoundBox(p: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

fn rotZ(p: vec3<f32>, a: f32) -> vec3<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec3<f32>(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}

fn rotY(p: vec3<f32>, a: f32) -> vec3<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec3<f32>(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
}

// --- Procedural 3D Chess Knight SDF ---
fn sdKnight(p_in: vec3<f32>) -> f32 {
    let p = p_in - vec3<f32>(-0.55, -0.5, 0.0);

    // 1. Stepped circular pedestal base
    let base1 = sdCappedCylinder(p - vec3<f32>(0.0, 0.08, 0.0), 0.08, 0.48);
    let base2 = sdCappedCylinder(p - vec3<f32>(0.0, 0.22, 0.0), 0.07, 0.38);
    let collar = sdCappedCylinder(p - vec3<f32>(0.0, 0.34, 0.0), 0.04, 0.31);
    var d = smin(base1, base2, 0.04);
    d = smin(d, collar, 0.03);

    // 2. Arched torso & neck
    let chest = sdCapsule(p, vec3<f32>(-0.04, 0.36, 0.0), vec3<f32>(0.08, 0.85, 0.0), 0.23);
    let neck  = sdCapsule(p, vec3<f32>(0.08, 0.80, 0.0), vec3<f32>(-0.02, 1.25, 0.0), 0.19);
    d = smin(d, chest, 0.08);
    d = smin(d, neck, 0.08);

    // 3. Horse head & angled muzzle
    var head_p = p - vec3<f32>(0.14, 1.18, 0.0);
    head_p = rotZ(head_p, -0.45);
    // Taper the snout slightly along X
    let taper = clamp(1.0 - head_p.x * 0.6, 0.65, 1.15);
    let snout = sdRoundBox(
        vec3<f32>(head_p.x, head_p.y / taper, head_p.z / taper),
        vec3<f32>(0.26, 0.11, 0.10),
        0.05
    );
    d = smin(d, snout, 0.06);

    // 4. Mane ridge along the back of the neck
    let mane = sdCapsule(p, vec3<f32>(-0.18, 0.45, 0.0), vec3<f32>(-0.16, 1.32, 0.0), 0.07);
    d = smin(d, mane, 0.05);

    // 5. Pair of pointed ears (mirrored across Z)
    let ear_p = vec3<f32>(p.x, p.y, abs(p.z));
    let ear = sdCapsule(ear_p, vec3<f32>(-0.04, 1.32, 0.07), vec3<f32>(-0.08, 1.50, 0.09), 0.035);
    d = smin(d, ear, 0.03);

    return d;
}

// --- Procedural 3D Snowflake SDF ---
fn sdFlake(p_in: vec3<f32>) -> f32 {
    var p = p_in - vec3<f32>(0.65, 0.25 + 0.06 * sin(u.time * 2.0), 0.0);
    p = rotY(p, u.time * 0.7);

    // 6-fold rotational symmetry in the XY plane
    let sector = 3.14159265 / 3.0;
    let angle = atan2(p.y, p.x);
    let folded_angle = abs(((angle + sector * 0.5) % sector + sector) % sector - sector * 0.5);
    let r = length(p.xy);
    var q = vec3<f32>(r * cos(folded_angle), r * sin(folded_angle), p.z);

    // Main central spoke
    var d = sdCapsule(q, vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(0.55, 0.0, 0.0), 0.022);

    // Inner V-branches
    let b1 = sdCapsule(q, vec3<f32>(0.20, 0.0, 0.0), vec3<f32>(0.34, 0.14, 0.0), 0.016);
    // Outer V-branches
    let b2 = sdCapsule(q, vec3<f32>(0.36, 0.0, 0.0), vec3<f32>(0.48, 0.11, 0.0), 0.014);
    // Center hexagonal hub
    let hub = sdCappedCylinder(p.xzy, 0.025, 0.09);

    d = smin(d, b1, 0.015);
    d = smin(d, b2, 0.015);
    d = smin(d, hub, 0.02);

    return d;
}

// Returns vec2(distance, material_id): 0 = floor, 1 = knight, 2 = snowflake
fn mapScene(p: vec3<f32>) -> vec2<f32> {
    let d_floor = p.y + 0.5;
    let d_knight = sdKnight(p);
    let d_flake = sdFlake(p);

    var res = vec2<f32>(d_floor, 0.0);
    if (d_knight < res.x) { res = vec2<f32>(d_knight, 1.0); }
    if (d_flake  < res.x) { res = vec2<f32>(d_flake,  2.0); }
    return res;
}

fn calcNormal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, -0.001);
    return normalize(
        e.xyy * mapScene(p + e.xyy).x +
        e.yyx * mapScene(p + e.yyx).x +
        e.yxy * mapScene(p + e.yxy).x +
        e.xxx * mapScene(p + e.xxx).x
    );
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let aspect = u.resolution.x / u.resolution.y;
    let uv = vec2<f32>(in.uv.x * aspect, in.uv.y);

    // Orbiting camera
    let cam_angle = u.time * 0.35;
    let ro = vec3<f32>(sin(cam_angle) * 2.6, 0.65, cos(cam_angle) * 2.6);
    let ta = vec3<f32>(0.05, 0.25, 0.0);

    let ww = normalize(ta - ro);
    let uu = normalize(cross(ww, vec3<f32>(0.0, 1.0, 0.0)));
    let vv = cross(uu, ww);
    let rd = normalize(uv.x * uu + uv.y * vv + 1.6 * ww);

    // Raymarch loop
    var t = 0.0;
    var mat = -1.0;
    for (var i = 0; i < 96; i++) {
        let hit = mapScene(ro + rd * t);
        if (hit.x < 0.001) {
            mat = hit.y;
            break;
        }
        t += hit.x;
        if (t > 20.0) { break; }
    }

    var col = vec3<f32>(0.06, 0.08, 0.12); // Background sky
    if (mat >= 0.0) {
        let p = ro + rd * t;
        let n = calcNormal(p);
        let light_dir = normalize(vec3<f32>(0.6, 0.85, 0.5));
        let diff = max(dot(n, light_dir), 0.0);
        let spec = pow(max(dot(reflect(-light_dir, n), -rd), 0.0), 32.0);

        var albedo = vec3<f32>(0.2);
        if (mat < 0.5) {
            // Checkerboard floor
            let chk = (floor(p.x * 2.0) + floor(p.z * 2.0)) % 2.0;
            albedo = mix(vec3<f32>(0.15, 0.17, 0.20), vec3<f32>(0.35, 0.38, 0.42), abs(chk));
        } else if (mat < 1.5) {
            // Marble chess knight
            albedo = vec3<f32>(0.90, 0.87, 0.80);
        } else {
            // Icy cyan snowflake
            albedo = vec3<f32>(0.55, 0.85, 1.0);
        }

        col = albedo * (0.2 + 0.8 * diff) + vec3<f32>(0.4) * spec;
    }

    // Gamma correction
    col = pow(col, vec3<f32>(0.4545));
    return vec4<f32>(col, 1.0);
}
