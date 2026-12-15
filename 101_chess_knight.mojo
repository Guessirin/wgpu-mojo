// Smooth minimum for organic blending between shapes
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

// 3D SDF Chess Knight with pedestal, neck, muzzle, ears, and layered mane
fn sdKnight(p: vec3<f32>) -> f32 {
    // 1. Circular Pedestal Base
    let base1 = sdCappedCylinder(p - vec3<f32>(0.0, -1.1, 0.0), 0.12, 0.72);
    let base2 = sdCappedCylinder(p - vec3<f32>(0.0, -0.92, 0.0), 0.08, 0.58);
    let collar = length(vec2<f32>(length(p.xz) - 0.52, p.y + 0.80)) - 0.07;
    var d = smin(base1, base2, 0.04);
    d = smin(d, collar, 0.04);

    // 2. Arched Neck & Head
    let neck = sdCapsule(p, vec3<f32>(0.0, -0.8, -0.05), vec3<f32>(0.0, 0.35, -0.15), 0.34);
    let head = sdCapsule(p, vec3<f32>(0.0, 0.35, -0.10), vec3<f32>(0.0, 0.12, 0.55), 0.22);
    d = smin(d, neck, 0.15);
    d = smin(d, head, 0.12);

    // 3. Symmetric Ears (mirror X)
    let p_ear = vec3<f32>(abs(p.x), p.y, p.z);
    let ear = sdCapsule(p_ear, vec3<f32>(0.14, 0.48, -0.15), vec3<f32>(0.18, 0.78, -0.22), 0.05);
    d = smin(d, ear, 0.04);

    // 4. Sculpted Mane (ridge + serrated hair tufts down the back of the neck)
    let mane_spine = sdCapsule(p, vec3<f32>(0.0, 0.58, -0.25), vec3<f32>(0.0, -0.65, -0.35), 0.10);
    // Modulate the spine radius along Y to create carved mane ridges
    let ridges = sin(p.y * 28.0 + p.z * 10.0) * 0.025;
    let mane = mane_spine + ridges;
    d = smin(d, mane, 0.06);

    // 5. Carve Eye Sockets (smooth subtraction)
    let eye = length(p_ear - vec3<f32>(0.21, 0.34, 0.14)) - 0.055;
    d = max(d, -eye);

    return d;
}
