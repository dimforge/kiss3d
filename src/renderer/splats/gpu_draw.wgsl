// Draw sorted projected Gaussians without per-frame CPU vertex packing.
// Must match prepare.wgsl and the non-indexed indirect argument buffer.
struct DrawFrame {
    // Sigma extent, opacity threshold, reserved, reserved.
    settings: vec4<f32>,
}
struct Projected {
    clip: vec4<f32>,
    axes: vec4<f32>,
}
@group(0) @binding(0) var<uniform> frame: DrawFrame;
@group(0) @binding(1) var<storage, read> positions: array<Projected>;
@group(0) @binding(2) var<storage, read> colors: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> pairs: array<vec2<u32>>;

struct Output {
    @builtin(position) position: vec4<f32>,
    @location(0) sigma: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Output {
    let quad = array<vec2<f32>, 6>(
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0),
    );
    let index = pairs[instance].y;
    let projected = positions[index];
    let sigma = quad[vertex] * frame.settings.x;
    let offset = projected.axes.xy * sigma.x + projected.axes.zw * sigma.y;
    var output: Output;
    output.position = projected.clip + vec4(offset * projected.clip.w, 0.0, 0.0);
    output.sigma = sigma;
    output.color = colors[index];
    return output;
}

fn opacity(input: Output) -> f32 {
    let exponent = dot(input.sigma, input.sigma);
    if exponent > frame.settings.x * frame.settings.x {
        return 0.0;
    }
    let alpha = min(0.999, input.color.a * exp(-0.5 * exponent));
    if alpha < frame.settings.y {
        return 0.0;
    }
    return alpha;
}

@fragment
fn fs_main(input: Output) -> @location(0) vec4<f32> {
    let alpha = opacity(input);
    if alpha == 0.0 {
        discard;
    }
    return vec4(input.color.rgb * alpha, alpha);
}

@fragment
fn fs_coverage(input: Output) -> @location(0) vec4<f32> {
    let alpha = opacity(input);
    if alpha == 0.0 {
        discard;
    }
    return vec4(alpha, 0.0, 0.0, alpha);
}
