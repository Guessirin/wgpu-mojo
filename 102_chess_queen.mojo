struct Uniforms {
    resolution: vec2<f32>,
    time: f32,
};
@group(0) @binding(0) var<uniform> u: Uniforms;

// --- SDF Primitives & Operations ---

fn opSmoothUnion(d1: f32, d2: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return mix(d2, d1, h) - k * h * (1.0 - h);
}

fn opSmoothSubtraction(d1: f32, d2: f32, k: f32) -> f32 {
    let h = clamp(0.5 - 0.5 * (d2 + d1) / k, 0.0, 1.0);
    return mix(d2, -d1, h) + k * h * (1.0 - h);
}

fn sdSphere(p: vec3<f32>, r: f32) -> f32 {
    return length(p) - r;
}

fn sdTorus(p: vec3<f32>, t: vec2<f32>) -> f32 {
    let q = vec2<f32>(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

fn sdRoundCylinder(p: vec3<f32>, ra: f32, rb: f32, h: f32) -> f32 {
    let d = vec2<f32>(length(p.xz) - 2.0 * ra + rb, abs(p.y) - h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0))) - rb;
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

// --- Chess Queen 3D SDF ---

fn sdChessQueen(pos: vec3<f32>) -> f32 {
    // 1. Plinth & Base Moldings (y: 0.0 -> 0.45)
    var d = sdRoundCylinder(pos - vec3<f32>(0.0, 0.08, 0.0), 0.34, 0.04, 0.08);
    let baseStep = sdRoundCylinder(pos - vec3<f32>(0.0, 0.22, 0.0), 0.29, 0.04, 0.07);
    d = opSmoothUnion(d, baseStep, 0.03);
    
    let baseTorus = sdTorus(pos - vec3<f32>(0.0, 0.34, 0.0), vec2<f32>(0.50, 0.06));
    d = opSmoothUnion(d, baseTorus, 0.04);

    // 2. Concave Tapered Stem (y: 0.35 -> 1.55)
    // Pinch the radius slightly in the middle for an elegant silhouette
    let pinch = 0.06 * sin(clamp((pos.y - 0.35) / 1.2, 0.0, 1.0) * 3.14159);
    let stem = sdCappedCone(pos - vec3<f32>(0.0, 0.95, 0.0), 0.60, 0.46 - pinch, 0.25 - pinch);
    d = opSmoothUnion(d, stem, 0.06);

    // 3. Collar Rings (y: 1.55 -> 1.72)
    let collarLower = sdTorus(pos - vec3<f32>(0.0, 1.56, 0.0), vec2<f32>(0.34, 0.045));
    let collarUpper = sdTorus(pos - vec3<f32>(0.0, 1.66, 0.0), vec2<f32>(0.30, 0.035));
    d = opSmoothUnion(d, collarLower, 0.02);
    d = opSmoothUnion(d, collarUpper, 0.02);

    // 4. Flared Coronet / Crown (y: 1.70 -> 2.10)
    var crown = sdCappedCone(pos - vec3<f32>(0.0, 1.90, 0.0), 0.20, 0.26, 0.38);
    // Hollow out the top inside of the crown
    let crownHollow = sdCappedCone(pos - vec3<f32>(0.0, 1.98, 0.0), 0.16, 0.16, 0.30);
    crown = opSmoothSubtraction(crownHollow, crown, 0.02);

    // Carve 10 notches around the crown rim using polar repetition
    let sectors = 10.0;
    let angle = atan2(pos.z, pos.x);
    let sectorAngle = 6.2831853 / sectors;
    let repeatedAngle = ((angle + 3.14159265) % sectorAngle) - (sectorAngle * 0.5);
    let r = length(pos.xz);
    let pRep = vec3<f32>(r * cos(repeatedAngle), pos.y, r * sin(repeatedAngle));
    
    let notch = sdSphere(pRep - vec3<f32>(0.36, 2.12, 0.0), 0.085);
    crown = opSmoothSubtraction(notch, crown, 0.015);
    d = opSmoothUnion(d, crown, 0.03);

    // 5. Center Dome & Finial Bead (y: 1.95 -> 2.32)
    let dome = sdSphere(pos - vec3<f32>(0.0, 2.02, 0.0), 0.22);
    let finial = sdSphere(pos - vec3<f32>(0.0, 2.28, 0.0), 0.075);
    d = opSmoothUnion(d, dome, 0.03);
    d = opSmoothUnion(d, finial, 0.02);

    return d;
}

// --- Raymarching & Shading ---

fn map(p: vec3<f32>) -> f32 {
    // Rotate the queen slowly around Y
    let c = cos(u.time * 0.6);
    let s = sin(u.time * 0.6);
    let q = vec3<f32>(c * p.x + s * p.z, p.y + 1.1, -s * p.x + c * p.z);
    
    let queenDist = sdChessQueen(q);
    let floorDist = p.y + 1.1; // Board surface at y = -1.1
    return min(queenDist, floorDist);
}

fn calcNormal(p: vec3<f32>) -> vec3<f32> {
    let e = vec2<f32>(0.001, 0.0);
    return normalize(vec3<f32>(
        map(p + e.xyy) - map(p - e.xyy),
        map(p + e.yxy) - map(p - e.yxy),
        map(p + e.yyx) - map(p - e.yyx)
    ));
}

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    // Fullscreen triangle
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = (fragCoord.xy * 2.0 - u.resolution) / min(u.resolution.x, u.resolution.y);
    
    // Camera setup
    let ro = vec3<f32>(0.0, 0.6, 3.6);
    let ta = vec3<f32>(0.0, 0.05, 0.0);
    let ww = normalize(ta - ro);
    let uu = normalize(cross(ww, vec3<f32>(0.0, 1.0, 0.0)));
    let vv = cross(uu, ww);
    let rd = normalize(uv.x * uu + uv.y * vv + 1.6 * ww);

    // Raymarch loop
    var t = 0.0;
    var hit = false;
    for (var i = 0; i < 96; i++) {
        let d = map(ro + rd * t);
        if (d < 0.001) {
            hit = true;
            break;
        }
        t += d;
        if (t > 20.0) { break; }
    }

    var col = vec3<f32>(0.08, 0.09, 0.11); // Dark studio background
    if (hit) {
        let p = ro + rd * t;
        let n = calcNormal(p);
        let lightDir = normalize(vec3<f32>(0.6, 0.8, 0.5));
        
        // Simple PBR-style studio lighting
        let diff = max(dot(n, lightDir), 0.0);
        let halfVec = normalize(lightDir - rd);
        let spec = pow(max(dot(n, halfVec), 0.0), 48.0);
        let rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);

        // Distinguish floor vs. queen piece
        let isFloor = step(p.y, -1.098);
        let checker = abs(floor(p.x * 1.5) + floor(p.z * 1.5)) % 2.0;
        let floorCol = mix(vec3<f32>(0.18, 0.19, 0.21), vec3<f32>(0.75, 0.73, 0.68), checker);
        let queenCol = vec3<f32>(0.88, 0.84, 0.76); // Ivory / Boxwood finish

        let baseColor = mix(queenCol, floorCol, isFloor);
        col = baseColor * (0.2 + 0.8 * diff) + vec3<f32>(0.4) * spec + vec3<f32>(0.15) * rim;
    }

    // Gamma correction
    col = pow(col, vec3<f32>(0.4545));
    return vec4<f32>(col, 1.0);
}
