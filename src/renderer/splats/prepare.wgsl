// GPU Gaussian projection and radiance preparation.
// All matrix/covariance columns use the same column-major convention as glam.
// Source stride: 272 bytes. SH is coefficient-major interleaved RGB, 16 * 3 f32.
struct Source {
    mean: vec4<f32>,
    covariance0: vec4<f32>,
    covariance1: vec4<f32>,
    covariance2: vec4<f32>,
    color: vec4<f32>,
    sh: array<f32, 48>,
}

// 192 bytes; every member starts on a 16-byte boundary.
struct PrepFrame {
    view_local: mat4x4<f32>,
    projection: mat4x4<f32>,
    local_eye: vec4<f32>,
    // Physical width, physical height, minimum pixel variance, sigma extent.
    viewport_settings: vec4<f32>,
    // Peak-opacity cutoff, followed by reserved zeros.
    thresholds: vec4<f32>,
    // Chunk count, global output offset, SH degree + 1 (0 = constant), color space.
    // Color space: 0 = linear, 1 = sRGB.
    metadata: vec4<u32>,
}

// 32 bytes: original homogeneous mean and two one-sigma NDC basis vectors.
struct Projected {
    clip: vec4<f32>,
    axes: vec4<f32>,
}

// Standard 16-byte non-indexed draw-indirect arguments.
struct DrawIndirect {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
}

@group(0) @binding(0) var<uniform> frame: PrepFrame;
@group(0) @binding(1) var<storage, read> sources: array<Source>;
@group(0) @binding(2) var<storage, read_write> positions: array<Projected>;
@group(0) @binding(3) var<storage, read_write> colors: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> pairs: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> draw: DrawIndirect;

fn finite_scalar(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn finite3(value: vec3<f32>) -> bool {
    return all((bitcast<vec3<u32>>(value) & vec3(0x7f800000u)) != vec3(0x7f800000u));
}

fn finite4(value: vec4<f32>) -> bool {
    return all((bitcast<vec4<u32>>(value) & vec4(0x7f800000u)) != vec4(0x7f800000u));
}

fn coefficient(index: u32, term: u32) -> vec3<f32> {
    let offset = term * 3u;
    return vec3(sources[index].sh[offset], sources[index].sh[offset + 1u], sources[index].sh[offset + 2u]);
}

// Expanded associated-Legendre basis, including Condon-Shortley signs and
// l*l+l+m ordering. Constants and degree branches match the CPU reference.
fn radiance(index: u32, mean: vec3<f32>) -> vec3<f32> {
    if frame.metadata.z == 0u {
        return sources[index].color.rgb;
    }
    var result = vec3(0.5) + coefficient(index, 0u) * 0.2820948;
    if frame.metadata.z == 1u {
        return max(result, vec3(0.0));
    }
    let direction = mean - frame.local_eye.xyz;
    let squared_length = dot(direction, direction);
    var d = vec3(0.0, 0.0, 1.0);
    if squared_length > 0.0 && finite_scalar(squared_length) {
        d = direction * inverseSqrt(squared_length);
    }
    let x = d.x;
    let y = d.y;
    let z = clamp(d.z, -1.0, 1.0);
    result += coefficient(index, 1u) * (-0.48860252 * y)
        + coefficient(index, 2u) * (0.48860252 * z)
        + coefficient(index, 3u) * (-0.48860252 * x);
    if frame.metadata.z >= 3u {
        result += coefficient(index, 4u) * (1.0925485 * x * y)
            + coefficient(index, 5u) * (-1.0925485 * y * z)
            + coefficient(index, 6u) * (0.31539157 * (3.0 * z * z - 1.0))
            + coefficient(index, 7u) * (-1.0925485 * x * z)
            + coefficient(index, 8u) * (0.54627424 * (x * x - y * y));
    }
    if frame.metadata.z >= 4u {
        result += coefficient(index, 9u) * (-0.5900436 * y * (3.0 * x * x - y * y))
            + coefficient(index, 10u) * (2.8906114 * x * y * z)
            + coefficient(index, 11u) * (-0.4570458 * y * (5.0 * z * z - 1.0))
            + coefficient(index, 12u) * (0.37317634 * z * (5.0 * z * z - 3.0))
            + coefficient(index, 13u) * (-0.4570458 * x * (5.0 * z * z - 1.0))
            + coefficient(index, 14u) * (1.4453057 * z * (x * x - y * y))
            + coefficient(index, 15u) * (-0.5900436 * x * (x * x - 3.0 * y * y));
    }
    return max(result, vec3(0.0));
}

fn linear_component(value: f32) -> f32 {
    if value <= 0.04045 {
        return value / 12.92;
    }
    return pow((value + 0.055) / 1.055, 2.4);
}

// Monotone finite-float encoding, including -0 before +0, matching total_cmp.
// Ascending negative camera Z draws far-to-near. 0xffffffff is reserved invalid.
fn depth_key(depth: f32) -> u32 {
    let bits = bitcast<u32>(depth);
    return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

fn safe_length2(value: vec2<f32>) -> f32 {
    let scale = max(abs(value.x), abs(value.y));
    if scale == 0.0 {
        return 0.0;
    }
    return scale * length(value / scale);
}

@compute @workgroup_size(256)
fn prepare(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if index >= frame.metadata.x {
        return;
    }
    let global_index = frame.metadata.y + index;
    // Every active input slot always receives a key, including rejected splats.
    // Sort padding beyond the input count must also be initialized to invalid.
    pairs[global_index] = vec2(0xffffffffu, global_index);
    if global_index == 0u {
        draw.vertex_count = 6u;
        draw.first_vertex = 0u;
        draw.first_instance = 0u;
    }

    let mean = sources[index].mean.xyz;
    let alpha = sources[index].color.a;
    if !finite3(mean) || !finite_scalar(alpha) || alpha < frame.thresholds.x || alpha < 0.0 || alpha > 1.0 {
        return;
    }
    let camera = frame.view_local * vec4(mean, 1.0);
    let clip = frame.projection * camera;
    if !finite4(camera) || !finite4(clip) || clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
        return;
    }
    let ndc = clip.xy / clip.w;
    if !finite_scalar(ndc.x) || !finite_scalar(ndc.y) {
        return;
    }
    let linear = mat3x3(frame.view_local[0].xyz, frame.view_local[1].xyz, frame.view_local[2].xyz);
    let local_covariance = mat3x3(sources[index].covariance0.xyz, sources[index].covariance1.xyz, sources[index].covariance2.xyz);
    let covariance = linear * local_covariance * transpose(linear);
    if !finite3(covariance[0]) || !finite3(covariance[1]) || !finite3(covariance[2]) {
        return;
    }

    // Same 1.3-NDC Jacobian guard as the raster reference. Only its evaluation
    // point is clamped; the actual mean and overlapping offscreen support stay.
    let pw = vec3(frame.projection[0].w, frame.projection[1].w, frame.projection[2].w);
    let px = vec3(frame.projection[0].x, frame.projection[1].x, frame.projection[2].x);
    let py = vec3(frame.projection[0].y, frame.projection[1].y, frame.projection[2].y);
    let derivative_ndc = clamp(ndc, vec2(-1.3), vec2(1.3));
    let jx = (px - pw * derivative_ndc.x) / clip.w * (frame.viewport_settings.x * 0.5);
    let jy = (py - pw * derivative_ndc.y) / clip.w * (-frame.viewport_settings.y * 0.5);
    let a = dot(jx, covariance * jx) + frame.viewport_settings.z;
    let b = dot(jx, covariance * jy);
    let c = dot(jy, covariance * jy) + frame.viewport_settings.z;
    if !finite_scalar(a) || !finite_scalar(b) || !finite_scalar(c) {
        return;
    }

    // Scale the 2x2 eigenproblem to avoid squaring huge finite pixel variances.
    let scale = max(max(abs(a), abs(b)), max(abs(c), 1e-30));
    let aa = a / scale;
    let bb = b / scale;
    let cc = c / scale;
    let middle = (aa + cc) * 0.5;
    let radius = length(vec2((aa - cc) * 0.5, bb));
    let large = middle + radius;
    let eigen1 = max(1e-8, large * scale);
    let eigen2 = max(1e-8, (middle - radius) * scale);
    if !finite_scalar(eigen1) || !finite_scalar(eigen2) {
        return;
    }
    var axis = vec2(1.0, 0.0);
    if abs(b) > 1e-8 {
        var candidate = vec2(bb, large - aa);
        if aa > cc {
            candidate = vec2(large - cc, bb);
        }
        let magnitude = safe_length2(candidate);
        if magnitude > 0.0 {
            axis = candidate / magnitude;
        }
    } else if c > a {
        axis = vec2(0.0, 1.0);
    }
    let pixel_to_ndc = vec2(2.0 / frame.viewport_settings.x, -2.0 / frame.viewport_settings.y);
    let first = axis * sqrt(eigen1) * pixel_to_ndc;
    let second = vec2(-axis.y, axis.x) * sqrt(eigen2) * pixel_to_ndc;
    let axes = vec4(first, second);
    if !finite4(axes) {
        return;
    }
    // The exact axis-aligned bounds of the projected support ellipse. One pixel
    // of padding makes floating-point boundary decisions conservative.
    let extent = frame.viewport_settings.w * vec2(safe_length2(vec2(first.x, second.x)), safe_length2(vec2(first.y, second.y)))
        + abs(pixel_to_ndc);
    if ndc.x + extent.x < -1.0 || ndc.x - extent.x > 1.0 || ndc.y + extent.y < -1.0 || ndc.y - extent.y > 1.0 {
        return;
    }

    var rgb = radiance(index, mean);
    if frame.metadata.w == 1u {
        rgb = vec3(linear_component(rgb.r), linear_component(rgb.g), linear_component(rgb.b));
    }
    if !finite3(rgb) {
        return;
    }
    positions[global_index] = Projected(clip, axes);
    colors[global_index] = vec4(rgb, alpha);
    pairs[global_index] = vec2(depth_key(camera.z), global_index);
    atomicAdd(&draw.instance_count, 1u);
}
