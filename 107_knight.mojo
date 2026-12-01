struct Uniforms {
    resolution: vec2<f32>,
    time: f32,
    frame: u32,
};

@group(0) @binding(0) var<uniform> U: Uniforms;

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

// Overlapping shingle / flake scale displacement in 3D space
fn flakeScaleDisp(p: vec3<f32>, scaleFreq: f32, flakeDepth: f32) -> f32 {
    let q = p * scaleFreq;
    // Stagger alternate rows to create overlapping scale/flake tiles
    let row = floor(q.y);
    let staggered = vec2<f32>(q.x + 0.5 * (row % 2.0), q.y);
    let cell = fract(staggered) - 0.5;
    let radial = length(cell);
    // Angled tilt creates the raised lip of a flake/scale
    let lip = clamp(1.0 - radial * 1.4, 0.0, 1.0) * (0.5 - cell.y);
    return -lip * flakeDepth;
}

// Combined 3D SDF for the Chess Knight
fn mapKnight(pos: vec3<f32>) -> f32 {
    // 1. Circular Pedestal Base
    let base1 = sdCappedCylinder(pos - vec3<f32>(0.0, -0.85, 0.0), 0.12, 0.55);
    let base2 = sdCappedCylinder(pos - vec3<f32>(0.0, -0.68, 0.0), 0.08, 0.44);
    var d = smin(base1, base2, 0.05);

    // 2. Arched Neck & Chest
    let chest = sdCapsule(pos, vec3<f32>(0.0, -0.60, -0.05), vec3<f32>(0.0, 0.15, -0.15), 0.30);
    let neck  = sdCapsule(pos, vec3<f32>(0.0, 0.10, -0.15), vec3<f32>(0.0, 0.65, 0.05), 0.22);
    d = smin(d, chest, 0.14);
    d = smin(d, neck, 0.12);

    // 3. Head & Snout
    let head  = sdCapsule(pos, vec3<f32>(0.0, 0.62, 0.05), vec3<f32>(0.0, 0.42, 0.48), 0.16);
    d = smin(d, head, 0.10);

    // 4. Symmetric Ears
    let earP = vec3<f32>(abs(pos.x), pos.y, pos.z);
    let ear = sdCapsule(earP, vec3<f32>(0.10, 0.72, -0.02), vec3<f32>(0.12, 0.94, -0.08), 0.045);
    d = smin(d, ear, 0.05);

    // 5. Apply Flake Scale detail above the base
    if (pos.y > -0.55) {
        // Conservative Lipschitz factor (0.5) prevents raymarching overstepping
        d += flakeScaleDisp(pos, 18.0, 0.025) * 0.5;
    }
    return d;
}

fn calcNormal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, -0.001);
    return normalize(
        e.xyy * mapKnight(p + e.xyy) +
        e.yyx * mapKnight(p + e.yyx) +
        e.yxy * mapKnight(p + e.yxy) +
        e.xxx * mapKnight(p + e.xxx)
    );
}

@fragment
fn fs_main(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = (fragCoord.xy - 0.5 * U.resolution) / U.resolution.y;
    
    // Orbiting camera
    let angle = U.time * 0.6;
    let ro = vec3<f32>(sin(angle) * 2.4, 0.15, cos(angle) * 2.4);
    let ta = vec3<f32>(0.0, -0.05, 0.0);
    let cw = normalize(ta - ro);
    let cu = normalize(cross(cw, vec3<f32>(0.0, 1.0, 0.0)));
    let cv = cross(cu, cw);
    let rd = normalize(uv.x * cu + uv.y * cv + 1.5 * cw);

    // Sphere tracing loop
    var t = 0.0;
    var hit = false;
    for (var i = 0; i < 128; i++) {
        let p = ro + rd * t;
        let h = mapKnight(p);
        if (h < 0.001) {
            hit = true;
            break;
        }
        if (t > 10.0) { break; }
        t += h;
    }

    if (!hit) {
        return vec4<f32>(0.06, 0.07, 0.09, 1.0);
    }

    let p = ro + rd * t;
    let n = calcNormal(p);
    let lightDir = normalize(vec3<f32>(0.7, 0.9, 0.5));
    let diff = max(dot(n, lightDir), 0.0);
    let spec = pow(max(dot(reflect(-lightDir, n), -rd), 0.0), 32.0);
    
    // Metallic flake tint
    let baseCol = vec3<f32>(0.78, 0.72, 0.62);
    let col = baseCol * (0.15 + 0.85 * diff) + vec3<f32>(1.0) * spec * 0.45;
    return vec4<f32>(pow(col, vec3<f32>(1.0 / 2.2)), 1.0);
}
