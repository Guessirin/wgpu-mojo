// Core SDF building blocks for the Chess Knight
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

fn sdCapsule(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
    let pa = p - a; let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

// Returns vec2(signed_distance, material_id)
// material_id: 1.0 = piece body/mane, 2.0 = glossy eye
fn mapKnight(p: vec3<f32>) -> vec2<f32> {
    // 1. Base pedestal (stacked cylinders)
    let base = length(vec2<f32>(length(p.xz) - 0.52, max(abs(p.y + 0.85) - 0.14, 0.0))) - 0.03;

    // 2. Arched neck & tapered snout
    let neck = sdCapsule(p, vec3<f32>(0.0, -0.7, 0.05), vec3<f32>(0.0, 0.35, -0.12), 0.26);
    let head = sdCapsule(p, vec3<f32>(0.0, 0.38, -0.10), vec3<f32>(0.0, 0.18, 0.36), 0.17);
    var body = smin(base, smin(neck, head, 0.14), 0.12);

    // 3. Sculpted Mane (ridged spine along the back of the neck)
    let maneCurve = sdCapsule(p, vec3<f32>(0.0, -0.55, -0.24), vec3<f32>(0.0, 0.48, -0.34), 0.10);
    let ridges = 0.025 * sin(p.y * 32.0); // notched hair ridges
    let mane = maneCurve + ridges - 0.03 * smoothstep(-0.1, 0.4, p.y);
    body = smin(body, mane, 0.06);

    // 4. Symmetric Ears (mirror X)
    let q = vec3<f32>(abs(p.x), p.y, p.z);
    let ear = sdCapsule(q, vec3<f32>(0.11, 0.42, -0.16), vec3<f32>(0.14, 0.64, -0.12), 0.045);
    body = smin(body, ear, 0.05);

    // 5. Eyes (mirrored spheres recessed slightly into the head)
    let eyePos = vec3<f32>(0.155, 0.34, 0.08);
    let eyes = length(q - eyePos) - 0.042;

    if (eyes < body) {
        return vec2<f32>(eyes, 2.0);
    }
    return vec2<f32>(body, 1.0);
}
