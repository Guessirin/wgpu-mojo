// Smooth minimum for organic blending between shapes
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// Capsule SDF between points a and b
fn sdCapsule(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r1: f32, r2: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h) - mix(r1, r2, h);
}

// Capped cylinder SDF for the chess piece base
fn sdCylinder(p: vec3<f32>, h: f32, r: f32) -> f32 {
    let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}

// Main 3D SDF scene for the Chess Knight
fn mapKnight(p: vec3<f32>) -> vec2<f32> {
    // 1. Pedestal Base (material ID 1.0)
    var base = sdCylinder(p - vec3<f32>(0.0, -1.1, 0.0), 0.12, 0.65);
    let collar = sdCylinder(p - vec3<f32>(0.0, -0.92, 0.0), 0.08, 0.52);
    base = smin(base, collar, 0.05);

    // 2. Arched Neck & Chest
    let chest = sdCapsule(p, vec3<f32>(0.0, -0.85, 0.05), vec3<f32>(0.0, -0.1, -0.15), 0.42, 0.28);
    let upperNeck = sdCapsule(p, vec3<f32>(0.0, -0.1, -0.15), vec3<f32>(0.0, 0.55, -0.05), 0.28, 0.22);
    var body = smin(chest, upperNeck, 0.15);

    // 3. Head & Muzzle
    let cranium = length(p - vec3<f32>(0.0, 0.62, 0.05)) - 0.23;
    let muzzle = sdCapsule(p, vec3<f32>(0.0, 0.58, 0.10), vec3<f32>(0.0, 0.35, 0.52), 0.20, 0.13);
    var head = smin(cranium, muzzle, 0.10);

    // 4. Ears (mirrored across X)
    let ep = vec3<f32>(abs(p.x), p.y, p.z);
    let ear = sdCapsule(ep, vec3<f32>(0.11, 0.78, -0.04), vec3<f32>(0.14, 1.02, -0.10), 0.06, 0.015);
    head = smin(head, ear, 0.04);

    var knight = smin(body, head, 0.12);
    knight = smin(knight, base, 0.08);

    // 5. Hair / Flowing Mane along the back of the neck (material ID 2.0)
    // Tapered ridge running down the spine with sine-wave hair locks
    var mane = sdCapsule(p, vec3<f32>(0.0, 0.75, -0.16), vec3<f32>(0.0, -0.75, -0.32), 0.12, 0.16);
    // Flatten along X to make a sharp crest, then add flowing wave ridges
    let crestWidth = abs(p.x) - (0.06 + 0.03 * sin(p.y * 14.0 + p.z * 6.0));
    let hairStrands = sin(p.y * 28.0 - p.z * 10.0) * 0.015 + sin(p.x * 35.0) * 0.008;
    mane = max(mane, crestWidth) + hairStrands;

    // Combine knight body and mane, tracking material ID
    if (mane < knight) {
        return vec2<f32>(mane, 2.0);
    }
    return vec2<f32>(knight, 1.0);
}
