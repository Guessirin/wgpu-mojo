struct Uniforms {
    resolution: vec2<f32>,
    time: f32,
    frame: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct Hit {
    dist: f32,
    mat: f32, // 1.0 = marble/wood body, 2.0 = dark eye, 3.0 = accent/mane
};

fn rotY(p: vec3<f32>, a: f32) -> vec3<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec3<f32>(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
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

fn sdCappedCylinder(p: vec3<f32>, h: f32, r: f32) -> f32 {
    let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}

fn sdEllipsoid(p: vec3<f32>, r: vec3<f32>) -> f32 {
    let k0 = length(p / r);
    let k1 = length(p / (r * r));
    return k0 * (k0 - 1.0) / k1;
}

fn mapKnight(pos: vec3<f32>) -> Hit {
    let p = rotY(pos, u.time * 0.7);

    // 1. Pedestal Base
    let base1 = sdCappedCylinder(p - vec3<f32>(0.0, -0.85, 0.0), 0.08, 0.52);
    let base2 = sdCappedCylinder(p - vec3<f32>(0.0, -0.72, 0.0), 0.07, 0.42);
    var body = smin(base1, base2, 0.04);

    // 2. Arched Neck & Chest
    let neck = sdCapsule(p, vec3<f32>(0.0, -0.65, -0.05), vec3<f32>(0.0, 0.28, -0.14), 0.24);
    let chest = sdEllipsoid(p - vec3<f32>(0.0, -0.35, 0.08), vec3<f32>(0.26, 0.34, 0.30));
    body = smin(body, neck, 0.12);
    body = smin(body, chest, 0.14);

    // 3. Head & Snout
    let cranium = sdEllipsoid(p - vec3<f32>(0.0, 0.34, -0.02), vec3<f32>(0.19, 0.22, 0.24));
    let snout = sdCapsule(p, vec3<f32>(0.0, 0.32, 0.05), vec3<f32>(0.0, 0.14, 0.44), 0.12);
    body = smin(body, cranium, 0.08);
    body = smin(body, snout, 0.08);

    // 4. Ears (Symmetrical)
    let ep = vec3<f32>(abs(p.x), p.y, p.z);
    let ear = sdCapsule(ep, vec3<f32>(0.11, 0.48, -0.10), vec3<f32>(0.14, 0.66, -0.14), 0.035);
    body = smin(body, ear, 0.03);

    // 5. Sculpted Mane (Fin + Notches along the back of the neck)
    var mane = sdCapsule(p, vec3<f32>(0.0, -0.55, -0.25), vec3<f32>(0.0, 0.46, -0.26), 0.065);
    let notchWave = sin(p.y * 28.0) * 0.015;
    mane += notchWave;
    let dBodyMane = smin(body, mane, 0.04);

    // 6. Symmetrical Eyes (Carved socket + protruding eyeball)
    let eyeCenter = vec3<f32>(0.155, 0.35, 0.11);
    let socket = length(ep - (eyeCenter + vec3<f32>(0.02, 0.0, 0.0))) - 0.055;
    let carvedBody = max(dBodyMane, -socket); // Boolean subtraction for eye socket
    let eyeball = length(ep - eyeCenter) - 0.042;

    var res = Hit(carvedBody, 1.0);
    if (mane < body - 0.01) {
        res.mat = 3.0;
    }
    if (eyeball < res.dist) {
        res = Hit(eyeball, 2.0);
    }
    return res;
}

fn calcNormal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, 0.0);
    return normalize(vec3<f32>(
        mapKnight(p + e.xyy).dist - mapKnight(p - e.xyy).dist,
        mapKnight(p + e.yxy).dist - mapKnight(p - e.yxy).dist,
        mapKnight(p + e.yyx).dist - mapKnight(p - e.yyx).dist
    ));
}

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>( 3.0,  1.0),
        vec2<f32>(-1.0,  1.0)
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = (fragCoord.xy - 0.5 * u.resolution) / u.resolution.y;
    let ro = vec3<f32>(0.0, 0.05, 2.2);
    let rd = normalize(vec3<f32>(uv.x, -uv.y, -1.4));

    var t = 0.0;
    var hit = Hit(100.0, 0.0);
    for (var i = 0; i < 96; i++) {
        let p = ro + rd * t;
        hit = mapKnight(p);
        if (hit.dist < 0.001 || t > 6.0) { break; }
        t += hit.dist;
    }

    var col = vec3<f32>(0.08, 0.09, 0.12);
    if (t < 6.0) {
        let p = ro + rd * t;
        let n = calcNormal(p);
        let lightDir = normalize(vec3<f32>(0.6, 0.8, 0.7));
        let diff = max(dot(n, lightDir), 0.0);
        let spec = pow(max(dot(reflect(-lightDir, n), -rd), 0.0), 32.0);

        var baseCol = vec3<f32>(0.90, 0.86, 0.78); // Ivory body
        if (hit.mat == 2.0) {
            baseCol = vec3<f32>(0.05, 0.05, 0.07); // Glossy dark eye
        } else if (hit.mat == 3.0) {
            baseCol = vec3<f32>(0.78, 0.72, 0.62); // Shaded mane ridge
        }

        col = baseCol * (0.2 + 0.8 * diff) + vec3<f32>(0.4) * spec;
    }
    return vec4<f32>(pow(col, vec3<f32>(1.0 / 2.2)), 1.0);
}
