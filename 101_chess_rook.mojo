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
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
    // Fullscreen triangle
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    var out: VertexOutput;
    out.pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = pos[vid];
    return out;
}

// --- SDF Primitives & Operators ---

fn sdCylinder(p: vec3<f32>, r: f32, h: f32) -> f32 {
    let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}

fn sdCappedCone(p: vec3<f32>, h: f32, r1: f32, r2: f32) -> f32 {
    let q = vec2<f32>(length(p.xz), p.y);
    let k1 = vec2<f32>(r2, h);
    let k2 = vec2<f32>(r2 - r1, 2.0 * h);
    let ca = vec2<f32>(q.x - min(q.x, select(r2, r1, q.y < 0.0)), abs(q.y) - h);
    let cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
    let s = select(1.0, -1.0, cb.x < 0.0 && ca.y < 0.0);
    return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}

fn sdBox(p: vec3<f32>, b: vec3<f32>) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn opSmoothUnion(d1: f32, d2: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return mix(d2, d1, h) - k * h * (1.0 - h);
}

fn opSubtraction(d1: f32, d2: f32) -> f32 {
    return max(-d1, d2);
}

// --- Chess Rook Scene SDF ---

fn mapRook(p: vec3<f32>) -> f32 {
    // 1. Base tiers
    let base1 = sdCylinder(p - vec3<f32>(0.0, -1.10, 0.0), 0.55, 0.08);
    let base2 = sdCappedCone(p - vec3<f32>(0.0, -0.96, 0.0), 0.07, 0.52, 0.42);
    let collarLow = sdCylinder(p - vec3<f32>(0.0, -0.86, 0.0), 0.44, 0.03);
    var d = opSmoothUnion(base1, base2, 0.02);
    d = opSmoothUnion(d, collarLow, 0.015);

    // 2. Tapered tower shaft
    let shaft = sdCappedCone(p - vec3<f32>(0.0, -0.15, 0.0), 0.68, 0.39, 0.28);
    d = opSmoothUnion(d, shaft, 0.03);

    // 3. Neck collar
    let neck1 = sdCylinder(p - vec3<f32>(0.0, 0.55, 0.0), 0.35, 0.03);
    let neck2 = sdCappedCone(p - vec3<f32>(0.0, 0.63, 0.0), 0.05, 0.31, 0.41);
    d = opSmoothUnion(d, neck1, 0.015);
    d = opSmoothUnion(d, neck2, 0.02);

    // 4. Turret crown (outer cylinder minus inner cup & crenellation slots)
    var crown = sdCylinder(p - vec3<f32>(0.0, 0.82, 0.0), 0.42, 0.14);
    let innerCup = sdCylinder(p - vec3<f32>(0.0, 0.88, 0.0), 0.27, 0.12);
    crown = opSubtraction(innerCup, crown);

    // Carve 4 battlements (2 perpendicular cross-cuts)
    let slotA = sdBox(p - vec3<f32>(0.0, 0.93, 0.0), vec3<f32>(0.50, 0.06, 0.09));
    let slotB = sdBox(p - vec3<f32>(0.0, 0.93, 0.0), vec3<f32>(0.09, 0.06, 0.50));
    crown = opSubtraction(slotA, crown);
    crown = opSubtraction(slotB, crown);

    // Slight rounding on the crown edges
    d = opSmoothUnion(d, crown - 0.008, 0.01);

    return d;
}

fn mapScene(p: vec3<f32>) -> f32 {
    // Rotate rook slowly around Y
    let c = cos(u.time * 0.7);
    let s = sin(u.time * 0.7);
    let rp = vec3<f32>(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);

    let rook = mapRook(rp);
    let floorPlane = p.y + 1.18;
    return min(rook, floorPlane);
}

fn calcNormal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, 0.0);
    return normalize(vec3<f32>(
        mapScene(p + e.xyy) - mapScene(p - e.xyy),
        mapScene(p + e.yxy) - mapScene(p - e.yxy),
        mapScene(p + e.yyx) - mapScene(p - e.yyx)
    ));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let aspect = u.resolution.x / u.resolution.y;
    let uv = vec2<f32>(in.uv.x * aspect, in.uv.y);

    // Camera setup
    let ro = vec3<f32>(0.0, 0.35, 3.1);
    let target = vec3<f32>(0.0, -0.1, 0.0);
    let fwd = normalize(target - ro);
    let right = normalize(cross(fwd, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, fwd);
    let rd = normalize(fwd * 1.6 + right * uv.x + up * uv.y);

    // Raymarching loop
    var t = 0.0;
    var hit = false;
    for (var i = 0; i < 128; i++) {
        let p = ro + rd * t;
        let d = mapScene(p);
        if (d < 0.001) {
            hit = true;
            break;
        }
        t += d;
        if (t > 15.0) { break; }
    }

    var col = vec3<f32>(0.08, 0.09, 0.12); // Background
    if (hit) {
        let p = ro + rd * t;
        let n = calcNormal(p);
        let lightDir = normalize(vec3<f32>(0.6, 0.8, 0.5));
        let diff = max(dot(n, lightDir), 0.0);
        let spec = pow(max(dot(reflect(-lightDir, n), -rd), 0.0), 32.0);

        // Checkerboard floor vs. ivory rook material
        var baseCol = vec3<f32>(0.88, 0.84, 0.76);
        if (p.y < -1.175) {
            let checker = (floor(p.x * 1.5) + floor(p.z * 1.5)) % 2.0;
            baseCol = mix(vec3<f32>(0.18, 0.20, 0.24), vec3<f32>(0.45, 0.48, 0.52), abs(checker));
        }

        col = baseCol * (0.2 + 0.8 * diff) + vec3<f32>(0.35) * spec;
    }

    // Gamma correction
    col = pow(col, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(col, 1.0);
}
