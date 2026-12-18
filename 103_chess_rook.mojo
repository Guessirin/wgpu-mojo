// Rook SDF primitives & CSG
fn sd_cylinder(p: vec3<f32>, h: f32, r: f32) -> f32 {
    let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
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

fn sd_box(p: vec3<f32>, b: vec3<f32>) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn sd_torus(p: vec3<f32>, t: vec2<f32>) -> f32 {
    let q = vec2<f32>(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

fn sd_rook(p: vec3<f32>) -> f32 {
    // 1. Stepped base
    var d = sd_cylinder(p - vec3<f32>(0.0, -1.15, 0.0), 0.12, 0.72);
    d = min(d, sd_cylinder(p - vec3<f32>(0.0, -0.98, 0.0), 0.08, 0.62));
    d = min(d, sd_torus(p - vec3<f32>(0.0, -0.88, 0.0), vec2<f32>(0.54, 0.06)));

    // 2. Tapered tower shaft
    d = min(d, sd_capped_cone(p - vec3<f32>(0.0, -0.10, 0.0), 0.72, 0.48, 0.34));

    // 3. Neck collar & crown rim
    d = min(d, sd_torus(p - vec3<f32>(0.0, 0.64, 0.0), vec2<f32>(0.38, 0.05)));
    let head = sd_cylinder(p - vec3<f32>(0.0, 0.90, 0.0), 0.22, 0.46);
    d = min(d, head);

    // 4. Carve hollow interior & battlements (crenellations)
    let hollow = sd_cylinder(p - vec3<f32>(0.0, 1.02, 0.0), 0.16, 0.30);
    // Crossed boxes cut 4 evenly spaced notches into the crown
    let notch_x = sd_box(p - vec3<f32>(0.0, 1.06, 0.0), vec3<f32>(0.60, 0.10, 0.11));
    let notch_z = sd_box(p - vec3<f32>(0.0, 1.06, 0.0), vec3<f32>(0.11, 0.10, 0.60));
    let cutouts = min(hollow, min(notch_x, notch_z));

    return max(d, -cutouts);
}
