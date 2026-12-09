// Default material shader for kiss3d
// Implements Cook-Torrance PBR with texture support, instancing, and multi-light

// Shared equirectangular mapping + analytic env-BRDF (single source of truth,
// also used by SSR, the skybox and the path tracer).
import package::pbr_env::{equirect_dir_to_uv, env_brdf_approx};

const PI: f32 = 3.14159265359;
const MAX_LIGHTS: u32 = 8u;

// Light type constants
const LIGHT_TYPE_POINT: u32 = 0u;
const LIGHT_TYPE_DIRECTIONAL: u32 = 1u;
const LIGHT_TYPE_SPOT: u32 = 2u;

// Single light data structure
struct LightData {
    position: vec3<f32>,
    light_type: u32,
    direction: vec3<f32>,
    intensity: f32,
    color: vec3<f32>,
    inner_cone_cos: f32,
    outer_cone_cos: f32,
    attenuation_radius: f32,
    // Index into ShadowUniforms.lights, or 0xffffffff when the light casts no
    // shadow. Used by the clustered tier (the primary tier uses its slot index).
    shadow_slot: u32,
    // Light-layer bitmask (lighting channels). The fragment skips this light when
    // `(object.light_layers & layers) == 0`. `0xffffffff` affects every object.
    layers: u32,
}

// Maximum reflection probes (must match object_material.rs / reflection_probe.rs).
const MAX_PROBES: u32 = 8u;

// A single reflection probe (mirrors GpuProbe in builtin/object_material.rs).
struct Probe {
    // xyz: world center; w: 1.0 if active.
    center_active: vec4<f32>,
    // xyz: parallax-box half extents; w: array layer.
    half_layer: vec4<f32>,
    // Parallax-box orientation, a unit quaternion (xyz, w).
    orientation: vec4<f32>,
    // x: rotation; y: falloff; z: max LOD; w: intensity.
    params: vec4<f32>,
}

// Bind group 0: Frame uniforms (view, projection, lights)
struct FrameUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    lights: array<LightData, MAX_LIGHTS>,
    num_lights: u32,
    ambient_intensity: f32,
    // The transmission background's coarsest mip; GLES has no `textureNumLevels`.
    transmission_max_lod: f32,
    _padding: f32,
    ambient_color: vec4<f32>,
    fog_color: vec4<f32>,
    // (mode, param_a, param_b, height_falloff): mode 0 off / 1 linear / 2 exp / 3 exp2.
    fog_params: vec4<f32>,
    // Camera world position (xyz) for image-based lighting.
    camera_pos: vec4<f32>,
    // (has_ibl, max_lod, intensity, env_rotation_radians).
    ibl_params: vec4<f32>,
    // Clustered forward+ grid: (grid_x, grid_y, grid_z, num_clustered_lights).
    cluster_grid_dims: vec4<f32>,
    // Clustered depth slicing: (z_near, z_far, ln(z_far/z_near), unused).
    cluster_depth: vec4<f32>,
    // Clustered tile size in pixels: (tile_w, tile_h, unused, unused).
    cluster_tile: vec4<f32>,
    // Reflection probes: x = active probe count (rest unused).
    probe_count: vec4<u32>,
    // World-space clip plane (a,b,c,d): when xyz != 0, fragments with
    // dot(xyz, world_pos) + w < 0 are discarded. Used by reflector capture to clip
    // geometry behind the mirror. All-zero = inactive.
    clip_plane: vec4<f32>,
    // Fixed-size reflection-probe array (first `probe_count.x` are live).
    probes: array<Probe, MAX_PROBES>,
}

// Blends `color` toward the fog color by an amount derived from the fragment's
// view-space distance and (optionally) its world height.
fn apply_fog(color: vec3<f32>, view_dist: f32, world_y: f32) -> vec3<f32> {
    let mode = frame.fog_params.x;
    if mode < 0.5 {
        return color;
    }
    var f = 0.0;
    if mode < 1.5 {
        // Linear: param_a = start, param_b = end.
        let start = frame.fog_params.y;
        let end = frame.fog_params.z;
        f = clamp((view_dist - start) / max(end - start, 1e-4), 0.0, 1.0);
    } else if mode < 2.5 {
        // Exponential: param_a = density.
        f = 1.0 - exp(-frame.fog_params.y * view_dist);
    } else {
        // Exponential squared.
        let d = frame.fog_params.y * view_dist;
        f = 1.0 - exp(-d * d);
    }
    // Optional height thinning: less fog higher up.
    let hf = frame.fog_params.w;
    if hf > 0.0 {
        f *= exp(-max(world_y, 0.0) * hf);
    }
    return mix(color, frame.fog_color.rgb, clamp(f, 0.0, 1.0) * frame.fog_color.a);
}

// Code-only features, set per pipeline from `ShaderFeatures`; the layout ones
// (`clustered`, `deform`, `vertex_colors`) stay `@if` and pick the module.
override has_shadows: bool = false;
override has_ibl: bool = false;
override has_probes: bool = false;
override has_fog: bool = false;
override has_ssao: bool = false;
override has_normal_map: bool = false;
override has_mr_map: bool = false;
override has_ao_map: bool = false;
override has_emissive_map: bool = false;
override has_parallax: bool = false;
override has_clearcoat: bool = false;
override has_anisotropy: bool = false;
override has_transmission: bool = false;
override has_reflector: bool = false;

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

// Image-based lighting environment (mip-chained equirectangular). Sampled for
// ambient diffuse (coarsest mip) and specular reflections (mip by roughness).
@group(0) @binding(1)
var ibl_env: texture_2d<f32>;
@group(0) @binding(2)
var ibl_samp: sampler;
// Screen-space ambient occlusion (full-res, sampled by framebuffer texel).
@group(0) @binding(3)
var ibl_ssao: texture_2d<f32>;

// Clustered forward+ storage buffers (bindings 4..6). Present only in the
// clustered variant (`@if(clustered)`); omitted on the fixed-light fallback so
// the shader has no storage bindings and still compiles on WebGL2. (When the
// feature is off these declarations are removed by conditional translation, and
// the unused bindings are stripped from the final module.)
@if(clustered) @group(0) @binding(4) var<storage, read> clustered_lights: array<LightData>;
@if(clustered) @group(0) @binding(5) var<storage, read> cluster_light_grid: array<vec2<u32>>;
@if(clustered) @group(0) @binding(6) var<storage, read> cluster_light_index: array<u32>;

// Reflection-probe equirectangular array (one layer per probe, mip-chained).
// Sampled with `ibl_samp` (binding 2). Always bound (a 1x1 fallback when empty).
@group(0) @binding(7)
var ibl_probes: texture_2d_array<f32>;

// Transmission background: the resolved opaque scene color with a blurred mip
// chain, sampled in screen space by refractive (glass) objects to refract the
// scene behind them (mip selected by roughness). Always bound (1x1 fallback when
// no glass is in the scene); only read in the `transmission` variant.
@group(0) @binding(8)
var transmission_bg: texture_2d<f32>;
@group(0) @binding(9)
var transmission_bg_samp: sampler;

// Rotates a direction about Y by the environment rotation (matches the skybox).
fn ibl_rotate(rd: vec3<f32>) -> vec3<f32> {
    let rot = frame.ibl_params.w;
    let c = cos(rot);
    let s = sin(rot);
    return vec3<f32>(c * rd.x + s * rd.z, rd.y, -s * rd.x + c * rd.z);
}

// Samples the environment in `dir` at the given mip LOD.
fn ibl_sample(dir: vec3<f32>, lod: f32) -> vec3<f32> {
    return textureSampleLevel(ibl_env, ibl_samp, equirect_dir_to_uv(ibl_rotate(dir)), lod).rgb;
}

// === Reflection probes ===

// Rotates `v` by the unit quaternion `q`.
fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// `v` in probe `i`'s box frame: centered on the probe, its axes the box's.
fn probe_local(i: u32, v: vec3<f32>) -> vec3<f32> {
    let q = frame.probes[i].orientation;
    return quat_rotate(vec4<f32>(-q.xyz, q.w), v);
}

// Influence weight of probe `i` at world position `P`: 1 well inside the box,
// ramping to 0 over `falloff` world units at the boundary (0 outside).
fn probe_weight(i: u32, p: vec3<f32>) -> f32 {
    let half = frame.probes[i].half_layer.xyz;
    let falloff = frame.probes[i].params.y;
    let local = probe_local(i, p - frame.probes[i].center_active.xyz);
    let d = half - abs(local); // per-axis distance to the nearer face
    let edge = min(d.x, min(d.y, d.z));
    return clamp(edge / falloff, 0.0, 1.0);
}

// Parallax-corrects direction `dir` against probe `i`'s box: intersect the ray
// from `P` with the box, then re-aim from the probe center to the hit point so the
// reflection tracks local geometry instead of a distant environment.
fn probe_parallax(i: u32, p: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let half = frame.probes[i].half_layer.xyz;
    let local_p = probe_local(i, p - frame.probes[i].center_active.xyz);
    let local_d = probe_local(i, dir);
    let invd = 1.0 / local_d;
    let t1 = (-half - local_p) * invd;
    let t2 = (half - local_p) * invd;
    let tmax = max(t1, t2);
    let t = min(min(tmax.x, tmax.y), tmax.z);
    let hit = local_p + local_d * max(t, 0.0);
    return normalize(quat_rotate(frame.probes[i].orientation, hit));
}

// Samples probe `i`'s equirectangular layer in `dir` at the given mip LOD.
fn probe_sample(i: u32, dir: vec3<f32>, lod: f32) -> vec3<f32> {
    let rot = frame.probes[i].params.x;
    let c = cos(rot);
    let s = sin(rot);
    let rd = vec3<f32>(c * dir.x + s * dir.z, dir.y, -s * dir.x + c * dir.z);
    let layer = i32(frame.probes[i].half_layer.w + 0.5);
    return textureSampleLevel(ibl_probes, ibl_samp, equirect_dir_to_uv(rd), layer, lod).rgb;
}

// Picks the highest-weight probe influencing `P`. Returns its index (-1 if none)
// packed in `.x` and the blend weight in `.y`.
fn select_probe(p: vec3<f32>) -> vec2<f32> {
    var best_idx = -1.0;
    var best_w = 0.0;
    let n = min(frame.probe_count.x, MAX_PROBES);
    for (var i = 0u; i < n; i = i + 1u) {
        if frame.probes[i].center_active.w < 0.5 {
            continue;
        }
        let w = probe_weight(i, p);
        if w > best_w {
            best_w = w;
            best_idx = f32(i);
        }
    }
    return vec2<f32>(best_idx, best_w);
}

// Roughness-aware Fresnel for the IBL ambient term.
fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let fr = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (fr - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// Bind group 1: Object uniforms (transform, scale, color, PBR properties)
struct ObjectUniforms {
    transform: mat4x4<f32>,
    ntransform: mat3x3<f32>,
    scale: mat3x3<f32>,
    color: vec4<f32>,
    metallic: f32,
    roughness: f32,
    // Light-layer bitmask (lighting channels): a light affects this object only
    // when `(light_layers & light.layers) != 0`.
    light_layers: u32,
    // Index of refraction for refractive transmission (glass).
    ior: f32,
    emissive: vec4<f32>,
    has_normal_map: f32,
    has_metallic_roughness_map: f32,
    has_ao_map: f32,
    has_emissive_map: f32,
    reflectance: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    anisotropy: f32,
    anisotropy_rotation: f32,
    transmission: f32,
    // Alpha mode (0 opaque / 1 mask / 2 blend / 3 premultiplied) + mask cutoff.
    alpha_mode: f32,
    alpha_cutoff: f32,
    specular_tint: vec4<f32>,
    // (has_height_map, parallax_scale, unused, unused).
    parallax: vec4<f32>,
    // Per-object SSR: (intensity, infinite_thick, distance_attenuation, fresnel).
    ssr: vec4<f32>,
    // Per-object planar reflector: world -> reflection-texture clip transform.
    reflector_view_proj: mat4x4<f32>,
    // (reflection_intensity, has_reflector, normal_falloff, unused).
    reflection_params: vec4<f32>,
    // Reflector world-space plane normal (xyz); w unused.
    reflector_normal: vec4<f32>,
    // Refractive transmission (glass) volume attenuation color (rgb); a unused.
    attenuation_color: vec4<f32>,
    // Volume params: (thickness, attenuation_distance, unused, unused).
    // attenuation_distance < 0 means infinite (no tint).
    volume: vec4<f32>,
}

@group(1) @binding(0)
var<uniform> object: ObjectUniforms;

// Bind group 2: material textures — albedo plus the PBR maps. Albedo and the PBR
// maps are merged into a single group so the pipeline uses only 4 bind groups,
// staying within WebGPU's `maxBindGroups` limit of 4 (browsers expose exactly 4).
@group(2) @binding(0)
var t_diffuse: texture_2d<f32>;
@group(2) @binding(1)
var s_diffuse: sampler;
@group(2) @binding(2)
var t_normal: texture_2d<f32>;
@group(2) @binding(3)
var s_normal: sampler;
@group(2) @binding(4)
var t_metallic_roughness: texture_2d<f32>;
@group(2) @binding(5)
var s_metallic_roughness: sampler;
@group(2) @binding(6)
var t_ao: texture_2d<f32>;
@group(2) @binding(7)
var s_ao: sampler;
@group(2) @binding(8)
var t_emissive: texture_2d<f32>;
@group(2) @binding(9)
var s_emissive: sampler;
@group(2) @binding(10)
var t_height: texture_2d<f32>;
@group(2) @binding(11)
var s_height: sampler;
// Per-object planar reflection (the reflector's mirror-rendered scene; a 1x1
// fallback when the object isn't a reflector).
@group(2) @binding(12)
var t_reflection: texture_2d<f32>;
@group(2) @binding(13)
var s_reflection: sampler;

// === SHADOW MAPPING (group 3) — localized block for easy merging ===
// Maximum number of atlas views (must match builtin/shadow.rs MAX_SHADOW_VIEWS).
const MAX_SHADOW_VIEWS: u32 = 64u;
// Per-light shadow-metadata slots (must match shadow.rs MAX_SHADOW_LIGHTS =
// MAX_LIGHTS + MAX_SHADOW_VIEWS). Primary tier in 0..MAX_LIGHTS, clustered above.
const MAX_SHADOW_LIGHTS: u32 = 72u;

// Per-light shadow metadata (mirrors GpuLightShadow in builtin/shadow.rs).
struct LightShadow {
    base_view: u32,
    num_views: u32,
    light_type: u32,
    enabled: f32,
    light_pos: vec3<f32>,
    far_plane: f32,
}

struct ShadowUniforms {
    view_proj: array<mat4x4<f32>, MAX_SHADOW_VIEWS>,
    lights: array<LightShadow, MAX_SHADOW_LIGHTS>,
    shadows_enabled: f32,
    texel_size: f32,
    depth_bias: f32,
    // 1.0 when translucent casters tinted the colored transmittance atlas.
    transmittance_enabled: f32,
    // PCF kernel scale (shadow softness/blur): 1.0 = default, larger = softer.
    softness: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    // Far view-space distance of each directional cascade (0..num_cascades).
    cascade_splits: vec4<f32>,
}

// Shadow bindings live in the view/frame group (group 0, bindings 10-14) rather
// than a dedicated group, so the per-object deform group fits within WebGPU's
// 4-bind-group cap (deform is group 3).
@group(0) @binding(10)
var t_shadow_atlas: texture_depth_2d_array;
@group(0) @binding(11)
var s_shadow: sampler_comparison;
@group(0) @binding(12)
var<uniform> shadow: ShadowUniforms;
// Colored transmittance atlas: RGB transmittance of translucent occluders in
// front of the nearest opaque surface (white where nothing translucent occludes).
@group(0) @binding(13)
var t_shadow_transmittance: texture_2d_array<f32>;
@group(0) @binding(14)
var s_shadow_color: sampler;

// Colored visibility of a light at a shadow texel: the opaque PCF visibility
// (`vis`, in [0,1]) and the RGB transmittance of any translucent occluders.
struct ShadowSample {
    vis: f32,
    transmit: vec3<f32>,
}

// Samples the colored transmittance atlas at `uv` of `layer` (white when no
// translucent caster contributed this frame).
fn sample_transmittance(layer: u32, uv: vec2<f32>) -> vec3<f32> {
    if shadow.transmittance_enabled < 0.5 {
        return vec3<f32>(1.0);
    }
    return textureSampleLevel(t_shadow_transmittance, s_shadow_color, uv, i32(layer), 0.0).rgb;
}

// One tap, with the receiver-plane depth bias applied: the compare depth follows
// the receiver's own plane at the tap (`base_z + grad . (tap_uv - ref_uv)`), so a
// wide kernel tests against the surface's actual depth there instead of the flat
// center depth — eliminating self-shadow acne without flattening contacts.
fn shadow_tap_rpdb(
    layer: u32, tap_uv: vec2<f32>, ref_uv: vec2<f32>, base_z: f32, grad: vec2<f32>,
) -> f32 {
    let compare = base_z + dot(grad, tap_uv - ref_uv);
    return textureSampleCompareLevel(t_shadow_atlas, s_shadow, tap_uv, i32(layer), compare);
}

// Castaño 2013 ("Shadow Mapping Summary Part 1") optimized PCF: a tent-weighted
// 3x3 grid of hardware bilinear comparison taps. Each tap is placed at a fractional
// offset so the GPU's 2x2 bilinear comparison, combined with the tent weights,
// reproduces a smooth ~5x5 PCF using only 9 taps — smoother AND crisper than a
// naive box PCF for the same cost. Returns visibility in [0,1].
//
// `base_z` is the receiver depth at `uv` (already nudged by the small constant
// bias) and `grad = (dz/du, dz/dv)` is the receiver-plane depth gradient, so each
// tap is compared against the plane depth at its own position (receiver-plane
// depth bias). This is what keeps wide/soft kernels free of acne.
fn shadow_pcf(layer: u32, uv: vec2<f32>, base_z: f32, grad: vec2<f32>) -> f32 {
    let map_size = vec2<f32>(textureDimensions(t_shadow_atlas));
    let inv_size = 1.0 / map_size;

    let coord = uv * map_size;
    var base_uv = floor(coord + 0.5);
    let s = coord.x + 0.5 - base_uv.x;
    let t = coord.y + 0.5 - base_uv.y;
    base_uv = (base_uv - 0.5) * inv_size;

    // `softness` scales the tap spacing about the kernel center: 1.0 is the
    // default penumbra, larger blurs the edge, 0.0 collapses to a hard edge.
    let spread = inv_size * shadow.softness;

    let uw0 = 4.0 - 3.0 * s;
    let uw1 = 7.0;
    let uw2 = 1.0 + 3.0 * s;
    let u0 = (3.0 - 2.0 * s) / uw0 - 2.0;
    let u1 = (3.0 + s) / uw1;
    let u2 = s / uw2 + 2.0;

    let vw0 = 4.0 - 3.0 * t;
    let vw1 = 7.0;
    let vw2 = 1.0 + 3.0 * t;
    let v0 = (3.0 - 2.0 * t) / vw0 - 2.0;
    let v1 = (3.0 + t) / vw1;
    let v2 = t / vw2 + 2.0;

    let p00 = base_uv + vec2<f32>(u0, v0) * spread;
    let p10 = base_uv + vec2<f32>(u1, v0) * spread;
    let p20 = base_uv + vec2<f32>(u2, v0) * spread;
    let p01 = base_uv + vec2<f32>(u0, v1) * spread;
    let p11 = base_uv + vec2<f32>(u1, v1) * spread;
    let p21 = base_uv + vec2<f32>(u2, v1) * spread;
    let p02 = base_uv + vec2<f32>(u0, v2) * spread;
    let p12 = base_uv + vec2<f32>(u1, v2) * spread;
    let p22 = base_uv + vec2<f32>(u2, v2) * spread;

    var sum = 0.0;
    sum += uw0 * vw0 * shadow_tap_rpdb(layer, p00, uv, base_z, grad);
    sum += uw1 * vw0 * shadow_tap_rpdb(layer, p10, uv, base_z, grad);
    sum += uw2 * vw0 * shadow_tap_rpdb(layer, p20, uv, base_z, grad);

    sum += uw0 * vw1 * shadow_tap_rpdb(layer, p01, uv, base_z, grad);
    sum += uw1 * vw1 * shadow_tap_rpdb(layer, p11, uv, base_z, grad);
    sum += uw2 * vw1 * shadow_tap_rpdb(layer, p21, uv, base_z, grad);

    sum += uw0 * vw2 * shadow_tap_rpdb(layer, p02, uv, base_z, grad);
    sum += uw1 * vw2 * shadow_tap_rpdb(layer, p12, uv, base_z, grad);
    sum += uw2 * vw2 * shadow_tap_rpdb(layer, p22, uv, base_z, grad);

    return sum * (1.0 / 144.0);
}

// Out-of-map default: fully lit, no tint.
fn shadow_sample_lit() -> ShadowSample {
    return ShadowSample(1.0, vec3<f32>(1.0));
}

// Receiver-plane depth gradient `(dz/du, dz/dv)` for `layer`: how the receiver's
// light-space depth changes per unit of shadow-map UV, so PCF can bias each tap
// onto the actual receiver plane (option 3).
//
// `dpos_dx/dpos_dy` are the screen-space derivatives of the world position
// (taken once in uniform control flow, in `shade`). Projecting them through this
// layer's `view_proj` gives the screen-space derivatives of `(uv, depth)`; we
// then invert the 2x2 UV Jacobian to change basis from screen space to UV space.
// Computing it from the world derivatives (rather than `dpdx` of the per-layer
// uv) keeps it valid in non-uniform control flow and consistent across cascade /
// cube-face seams. `det == 0` (degenerate, e.g. edge-on) falls back to no slope.
fn receiver_plane_grad(
    layer: u32, clip: vec4<f32>, ndc: vec3<f32>, dpos_dx: vec3<f32>, dpos_dy: vec3<f32>,
) -> vec2<f32> {
    let m = shadow.view_proj[layer];
    // d(clip)/d(screen) = (columns 0..2 of view_proj) . d(world)/d(screen).
    let dclip_dx = m[0] * dpos_dx.x + m[1] * dpos_dx.y + m[2] * dpos_dx.z;
    let dclip_dy = m[0] * dpos_dy.x + m[1] * dpos_dy.y + m[2] * dpos_dy.z;

    // Through the perspective divide: d(ndc) = (d(clip).xyz - ndc * d(clip).w) / w.
    let inv_w = 1.0 / clip.w;
    let dndc_dx = (dclip_dx.xyz - ndc * dclip_dx.w) * inv_w;
    let dndc_dy = (dclip_dy.xyz - ndc * dclip_dy.w) * inv_w;

    // uv = (ndc.x*0.5+0.5, -ndc.y*0.5+0.5); depth compared = ndc.z.
    let du_dx = dndc_dx.x * 0.5;
    let dv_dx = -dndc_dx.y * 0.5;
    let du_dy = dndc_dy.x * 0.5;
    let dv_dy = -dndc_dy.y * 0.5;

    let det = du_dx * dv_dy - dv_dx * du_dy;
    if abs(det) < 1e-12 {
        return vec2<f32>(0.0);
    }
    let inv_det = 1.0 / det;
    // Solve [du_dx dv_dx; du_dy dv_dy] * [dz/du; dz/dv] = [dz/dx; dz/dy].
    let dz_du = (dv_dy * dndc_dx.z - dv_dx * dndc_dy.z) * inv_det;
    let dz_dv = (du_dx * dndc_dy.z - du_dy * dndc_dx.z) * inv_det;

    // Clamp the slope so a degenerate gradient (silhouette edge, grazing angle)
    // can't over-bias into light leaking: cap the depth change to `MAX` per texel.
    let res = f32(textureDimensions(t_shadow_atlas).x);
    let per_texel = max(abs(dz_du), abs(dz_dv)) / res;
    let grad = vec2<f32>(dz_du, dz_dv);
    // Generous cap: only rein in truly degenerate gradients (near edge-on faces,
    // silhouette spikes) that would over-bias into light leaking. Legitimate
    // grazing slopes are large, so clamping too low reintroduces acne.
    let max_per_texel = 0.5;
    if per_texel > max_per_texel {
        return grad * (max_per_texel / per_texel);
    }
    return grad;
}

// Samples one atlas layer at a world position (project + bounds-check + PCF +
// transmittance), used by spot and point lights. Fully lit when out of the map.
fn sample_shadow_layer(
    layer: u32, world_pos: vec3<f32>, dpos_dx: vec3<f32>, dpos_dy: vec3<f32>,
) -> ShadowSample {
    let light_clip = shadow.view_proj[layer] * vec4<f32>(world_pos, 1.0);
    if light_clip.w <= 0.0 {
        return shadow_sample_lit();
    }
    let ndc = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5);
    if uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0 || ndc.z < 0.0 {
        return shadow_sample_lit();
    }
    let grad = receiver_plane_grad(layer, light_clip, ndc, dpos_dx, dpos_dy);
    return ShadowSample(
        shadow_pcf(layer, uv, ndc.z - shadow.depth_bias, grad),
        sample_transmittance(layer, uv),
    );
}

// Projects `world_pos` into one cascade's atlas layer and samples it.
// Fully lit if the fragment falls outside that layer's map.
fn sample_one_cascade(
    layer: u32, world_pos: vec3<f32>, dpos_dx: vec3<f32>, dpos_dy: vec3<f32>,
) -> ShadowSample {
    return sample_shadow_layer(layer, world_pos, dpos_dx, dpos_dy);
}

// Cascaded shadow maps for a directional light: the `num_cascades` layers from
// `base_view` are nested frustum slices ordered near -> far. Select the cascade by
// the fragment's view-space depth, and cross-fade into the next cascade over a band
// before each boundary so the resolution change isn't a hard seam.
fn sample_directional_cascades(
    base_view: u32, num_cascades: u32, view_depth: f32, world_pos: vec3<f32>,
    dpos_dx: vec3<f32>, dpos_dy: vec3<f32>,
) -> ShadowSample {
    // Pick the first cascade whose far bound is beyond the fragment depth.
    var c = num_cascades - 1u;
    for (var i = 0u; i < num_cascades; i = i + 1u) {
        if view_depth < shadow.cascade_splits[i] {
            c = i;
            break;
        }
    }

    let s = sample_one_cascade(base_view + c, world_pos, dpos_dx, dpos_dy);

    // Blend into the next cascade across a band before this cascade's far split.
    if c + 1u < num_cascades {
        let split = shadow.cascade_splits[c];
        let band = split * 0.2;
        if view_depth > split - band {
            let s_next = sample_one_cascade(base_view + c + 1u, world_pos, dpos_dx, dpos_dy);
            let t = clamp((view_depth - (split - band)) / band, 0.0, 1.0);
            return ShadowSample(
                mix(s.vis, s_next.vis, t),
                mix(s.transmit, s_next.transmit, t),
            );
        }
    }
    return s;
}

// Selects the point-light cube face (atlas layer) for a light->fragment vector.
// Face order matches builtin/shadow.rs: +X,-X,+Y,-Y,+Z,-Z.
fn point_cube_face(dir: vec3<f32>) -> u32 {
    let a = abs(dir);
    if a.x >= a.y && a.x >= a.z {
        if dir.x > 0.0 { return 0u; } else { return 1u; }
    } else if a.y >= a.z {
        if dir.y > 0.0 { return 2u; } else { return 3u; }
    } else {
        if dir.z > 0.0 { return 4u; } else { return 5u; }
    }
}

// Returns the colored light visibility for light `light_index` at `world_pos`:
// the opaque-shadow visibility in [0,1] tinted by any translucent occluders.
// `vec3(1.0)` means fully lit.
fn compute_shadow(
    light_index: u32, world_pos: vec3<f32>, dpos_dx: vec3<f32>, dpos_dy: vec3<f32>,
    receive_transmit: bool,
) -> vec3<f32> {
    if shadow.shadows_enabled < 0.5 {
        return vec3<f32>(1.0);
    }
    let ls = shadow.lights[light_index];
    if ls.enabled < 0.5 {
        return vec3<f32>(1.0);
    }

    var s: ShadowSample;
    if ls.light_type == LIGHT_TYPE_POINT {
        let face = point_cube_face(world_pos - ls.light_pos);
        s = sample_shadow_layer(ls.base_view + face, world_pos, dpos_dx, dpos_dy);
    } else if ls.light_type == LIGHT_TYPE_DIRECTIONAL {
        // Cascaded shadow maps: select/blend cascades by view-space depth (the
        // distance in front of the camera; view -z is forward).
        let view_depth = -(frame.view * vec4<f32>(world_pos, 1.0)).z;
        s = sample_directional_cascades(
            ls.base_view, ls.num_views, view_depth, world_pos, dpos_dx, dpos_dy,
        );
    } else {
        // Spot lights use a single perspective view.
        s = sample_shadow_layer(ls.base_view, world_pos, dpos_dx, dpos_dy);
    }

    // Opaque visibility scales the (colored) translucent transmittance — but only
    // for receivers that should be tinted (opaque ones). A translucent receiver
    // passes `receive_transmit = false` so it isn't tinted by the transmittance
    // atlas it itself wrote.
    let transmit = select(vec3<f32>(1.0), s.transmit, receive_transmit);
    return vec3<f32>(s.vis) * transmit;
}
// === END SHADOW MAPPING block ===

// Vertex input. The attribute layout is identical for the plain and deformed
// (skinning + morph) variants — deform data is read from the group-4 storage
// buffers by vertex index, not as vertex attributes. The group-4 bindings and the
// deformed `vs_main` are gated `@if(deform)`.
struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) tex_coord: vec2<f32>,
    @location(2) normal: vec3<f32>,
    // Only on a mesh that carries them (glTF COLOR_0, `GpuMesh3d::set_colors`);
    // the vertex layout leaves the slot out otherwise.
    @if(vertex_colors) @location(8) color: vec4<f32>,
}

// === GPU vertex deformation: skinning + morph targets (deform variant only) ===
@if(deform) struct DeformControl {
    num_targets: u32,
    num_vertices: u32,
    has_skin: u32,
    has_morph_normals: u32,
    weights: array<vec4<f32>, 64>,
}
@if(deform) @group(3) @binding(0) var<storage, read> joint_palette: array<mat4x4<f32>>;
@if(deform) @group(3) @binding(1) var<storage, read> skin_joints: array<vec4<u32>>;
@if(deform) @group(3) @binding(2) var<storage, read> skin_weights: array<vec4<f32>>;
@if(deform) @group(3) @binding(3) var<storage, read> morph_pos: array<vec4<f32>>;
@if(deform) @group(3) @binding(4) var<storage, read> morph_nrm: array<vec4<f32>>;
@if(deform) @group(3) @binding(5) var<uniform> deform: DeformControl;

// Instance input
struct InstanceInput {
    @location(3) inst_tra: vec3<f32>,
    @location(4) inst_color: vec4<f32>,
    @location(5) inst_def_0: vec3<f32>,
    @location(6) inst_def_1: vec3<f32>,
    @location(7) inst_def_2: vec3<f32>,
}

// Vertex output / Fragment input
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) vert_color: vec4<f32>,
    @location(4) view_pos: vec3<f32>,
}

// === PBR BRDF Functions ===

// Normal Distribution Function (GGX/Trowbridge-Reitz)
fn distribution_ggx(N: vec3<f32>, H: vec3<f32>, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let NdotH = max(dot(N, H), 0.0);
    let NdotH2 = NdotH * NdotH;

    var denom = (NdotH2 * (a2 - 1.0) + 1.0);
    denom = PI * denom * denom;

    return a2 / max(denom, 0.0001);
}

// Geometry function (Smith's Schlick-GGX)
fn geometry_schlick_ggx(NdotV: f32, roughness: f32) -> f32 {
    let r = (roughness + 1.0);
    let k = (r * r) / 8.0;  // Direct lighting

    return NdotV / (NdotV * (1.0 - k) + k);
}

fn geometry_smith(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, roughness: f32) -> f32 {
    let NdotV = max(dot(N, V), 0.0);
    let NdotL = max(dot(N, L), 0.0);
    let ggx2 = geometry_schlick_ggx(NdotV, roughness);
    let ggx1 = geometry_schlick_ggx(NdotL, roughness);

    return ggx1 * ggx2;
}

// Fresnel (Schlick approximation)
fn fresnel_schlick(cos_theta: f32, F0: vec3<f32>) -> vec3<f32> {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// Scalar Schlick Fresnel (used by the dielectric clearcoat lobe).
fn fresnel_schlick_scalar(cos_theta: f32, f0: f32) -> f32 {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// Isotropic GGX/Trowbridge-Reitz NDF parameterized by linear roughness `alpha`.
fn d_ggx_alpha(NoH: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = (NoH * a2 - NoH) * NoH + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

// Anisotropic GGX NDF. `at`/`ab` are the tangent/bitangent roughnesses.
fn d_ggx_aniso(at: f32, ab: f32, ToH: f32, BoH: f32, NoH: f32) -> f32 {
    let a2 = at * ab;
    let v = vec3<f32>(ab * ToH, at * BoH, a2 * NoH);
    let v2 = dot(v, v);
    let w2 = a2 / max(v2, 1e-7);
    return a2 * w2 * w2 * (1.0 / PI);
}

// Height-correlated Smith visibility (includes the 1/(4·NoV·NoL) term).
fn v_smith_correlated(NoV: f32, NoL: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let lv = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    let ll = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / max(lv + ll, 1e-7);
}

// Anisotropic height-correlated Smith visibility.
fn v_smith_correlated_aniso(
    at: f32, ab: f32, ToV: f32, BoV: f32, ToL: f32, BoL: f32, NoV: f32, NoL: f32,
) -> f32 {
    let lv = NoL * length(vec3<f32>(at * ToV, ab * BoV, NoV));
    let ll = NoV * length(vec3<f32>(at * ToL, ab * BoL, NoL));
    return 0.5 / max(lv + ll, 1e-7);
}

// Kelemen visibility for the clearcoat lobe.
fn v_kelemen(LoH: f32) -> f32 {
    return 0.25 / max(LoH * LoH, 1e-7);
}

// Attenuation functions
fn calculate_point_attenuation(dist: f32, radius: f32) -> f32 {
    // Smooth falloff that reaches zero at the attenuation radius
    let normalized_dist = clamp(dist / radius, 0.0, 1.0);
    let attenuation = 1.0 - normalized_dist * normalized_dist;
    return attenuation * attenuation;
}

fn calculate_spot_attenuation(
    L: vec3<f32>,
    spot_direction: vec3<f32>,
    dist: f32,
    inner_cone_cos: f32,
    outer_cone_cos: f32,
    radius: f32
) -> f32 {
    // Angular attenuation
    let cos_angle = dot(-L, spot_direction);
    let angular_attenuation = clamp(
        (cos_angle - outer_cone_cos) / max(inner_cone_cos - outer_cone_cos, 0.0001),
        0.0,
        1.0
    );

    // Distance attenuation
    let dist_attenuation = calculate_point_attenuation(dist, radius);

    return angular_attenuation * angular_attenuation * dist_attenuation;
}

// === Vertex Shader ===
// Two `vs_main` variants gated by the `deform` feature; conditional translation
// keeps exactly one. The plain variant applies the instance/object transform; the
// deformed variant applies morph targets then a joint-palette skin (or the rigid
// path when not skinned), reading skin/morph streams from the group-4 buffers.

@if(!deform)
@vertex
fn vs_main(vertex: VertexInput, instance: InstanceInput) -> VertexOutput {
    var out: VertexOutput;

    // Build deformation matrix from instance data
    let deformation = mat3x3<f32>(
        instance.inst_def_0,
        instance.inst_def_1,
        instance.inst_def_2
    );

    // Transform position
    let scaled_pos = object.scale * vertex.position;
    let deformed_pos = deformation * scaled_pos;
    let model_pos = object.transform * vec4<f32>(deformed_pos, 1.0);
    let world_pos = vec4<f32>(instance.inst_tra, 0.0) + model_pos;

    out.clip_position = frame.proj * frame.view * world_pos;
    out.world_pos = world_pos.xyz;

    // Transform normal to world space
    out.world_normal = normalize(deformation * object.ntransform * vertex.normal);

    // View-space position for lighting calculations
    let view_pos = frame.view * world_pos;
    out.view_pos = view_pos.xyz / view_pos.w;

    out.tex_coord = vertex.tex_coord;
    // Per-vertex colour tints the instance colour, which the fragment stage
    // already multiplies into the base colour.
    @if(vertex_colors)  out.vert_color = instance.inst_color * vertex.color;
    @if(!vertex_colors) out.vert_color = instance.inst_color;

    return out;
}

@if(deform)
@vertex
fn vs_main(vertex: VertexInput, instance: InstanceInput, @builtin(vertex_index) vid: u32) -> VertexOutput {
    var out: VertexOutput;

    // Morph: accumulate weighted position (and optional normal) deltas.
    var pos = vertex.position;
    var nrm = vertex.normal;
    if (deform.num_targets > 0u) {
        for (var t = 0u; t < deform.num_targets; t = t + 1u) {
            let wgt = deform.weights[t >> 2u][t & 3u];
            if (wgt != 0.0) {
                let idx = t * deform.num_vertices + vid;
                pos = pos + wgt * morph_pos[idx].xyz;
                if (deform.has_morph_normals != 0u) {
                    nrm = nrm + wgt * morph_nrm[idx].xyz;
                }
            }
        }
    }

    if (deform.has_skin != 0u) {
        // Skin: blend the joint matrices by their (renormalized) weights.
        var w = skin_weights[vid];
        let j = skin_joints[vid];
        let wsum = w.x + w.y + w.z + w.w;
        if (wsum > 0.0) { w = w / wsum; }
        let skin =
            w.x * joint_palette[j.x] +
            w.y * joint_palette[j.y] +
            w.z * joint_palette[j.z] +
            w.w * joint_palette[j.w];

        let world_pos = skin * vec4<f32>(pos, 1.0);
        out.clip_position = frame.proj * frame.view * world_pos;
        out.world_pos = world_pos.xyz;
        let skin3 = mat3x3<f32>(skin[0].xyz, skin[1].xyz, skin[2].xyz);
        out.world_normal = normalize(skin3 * nrm);
        let view_pos = frame.view * world_pos;
        out.view_pos = view_pos.xyz / view_pos.w;
    } else {
        // Morph-only (or rigid): the usual instance/object-transform path.
        let deformation = mat3x3<f32>(
            instance.inst_def_0,
            instance.inst_def_1,
            instance.inst_def_2
        );
        let scaled_pos = object.scale * pos;
        let deformed_pos = deformation * scaled_pos;
        let model_pos = object.transform * vec4<f32>(deformed_pos, 1.0);
        let world_pos = vec4<f32>(instance.inst_tra, 0.0) + model_pos;

        out.clip_position = frame.proj * frame.view * world_pos;
        out.world_pos = world_pos.xyz;
        out.world_normal = normalize(deformation * object.ntransform * nrm);
        let view_pos = frame.view * world_pos;
        out.view_pos = view_pos.xyz / view_pos.w;
    }

    out.tex_coord = vertex.tex_coord;
    // Per-vertex colour tints the instance colour, which the fragment stage
    // already multiplies into the base colour.
    @if(vertex_colors)  out.vert_color = instance.inst_color * vertex.color;
    @if(!vertex_colors) out.vert_color = instance.inst_color;

    return out;
}

// === Fragment Shader ===

// Builds a world-space tangent frame (TBN) from screen-space derivatives of the
// world position and texture coordinates (Mikkelsen's cotangent frame), so no
// per-vertex tangents are needed. Columns are (T, B, N).
fn cotangent_frame(
    n: vec3<f32>, dp_dx: vec3<f32>, dp_dy: vec3<f32>, duv_dx: vec2<f32>, duv_dy: vec2<f32>,
) -> mat3x3<f32> {
    let dp2perp = cross(dp_dy, n);
    let dp1perp = cross(n, dp_dx);
    let t = dp2perp * duv_dx.x + dp1perp * duv_dy.x;
    let b = dp2perp * duv_dx.y + dp1perp * duv_dy.y;
    let invmax = inverseSqrt(max(dot(t, t), dot(b, b)));
    return mat3x3<f32>(t * invmax, b * invmax, n);
}

// Parallax mapping: marches the tangent-space view ray against the height field
// and returns the displaced texture coordinate, so depth behaves consistently
// across the whole view-angle range.
//
// `ts_view` is the fragment->camera direction in tangent space. The height map is
// grayscale; we treat `depth = 1 - height` (brighter = at the surface) as the
// sampled depth. As the ray sinks deeper the sampled UV walks along
// +ts_view.xy — toward the viewer's lateral direction — so raised relief leans
// toward the camera (the sign is set for this engine's cotangent frame; the
// opposite walk would invert perceived depth and fight the normal-map shading).
fn parallax_uv(uv0: vec2<f32>, ts_view: vec3<f32>) -> vec2<f32> {
    let scale = object.parallax.y;
    if scale <= 0.0 {
        return uv0;
    }
    // Layer count: most layers at grazing angles (steepness → 0), one when
    // looking head-on. Clamped to the loop's hard cap.
    let max_layers = clamp(object.parallax.z, 1.0, 64.0);
    let steepness = abs(ts_view.z);
    let num_layers = clamp(mix(max_layers, 1.0, steepness), 1.0, 64.0);
    let layer_depth = 1.0 / num_layers;
    // delta_uv = depth_scale * layer_depth * Vt.xy / steepness.
    // We divide by the raw steepness (no offset-limiting floor) so depth keeps
    // growing toward grazing angles; the tiny epsilon only guards
    // against a division by zero on fragments that are essentially edge-on.
    var delta_uv = scale * layer_depth * ts_view.xy / max(steepness, 1e-4);

    var cur_layer_depth = 0.0;
    var cur_uv = uv0;
    var cur_depth = 1.0 - textureSampleLevel(t_height, s_height, cur_uv, 0.0).r;

    // Steep parallax: march until the ray crosses the height field. Hard
    // 64-iteration cap (WGSL needs a bounded loop); also stops at `num_layers`.
    let n = i32(num_layers);
    for (var i = 0; i < 64; i = i + 1) {
        if i > n || cur_depth <= cur_layer_depth {
            break;
        }
        cur_layer_depth += layer_depth;
        cur_uv += delta_uv;
        cur_depth = 1.0 - textureSampleLevel(t_height, s_height, cur_uv, 0.0).r;
    }

    // Relief mapping (parallax.w >= 1): binary-search refinement around the
    // crossing for a sharper, more accurate intersection (relief mapping).
    if object.parallax.w > 0.5 {
        // parallax.w carries the relief search-step count (max_steps).
        let relief_steps = i32(object.parallax.w);
        var d_uv = delta_uv * 0.5;
        var d_depth = layer_depth * 0.5;
        cur_uv -= d_uv;
        cur_layer_depth -= d_depth;
        // Hard 64-iteration cap (WGSL needs a statically bounded loop).
        for (var k = 0; k < 64; k = k + 1) {
            if k >= relief_steps {
                break;
            }
            let td = 1.0 - textureSampleLevel(t_height, s_height, cur_uv, 0.0).r;
            d_uv *= 0.5;
            d_depth *= 0.5;
            if td > cur_layer_depth {
                cur_uv += d_uv;
                cur_layer_depth += d_depth;
            } else {
                cur_uv -= d_uv;
                cur_layer_depth -= d_depth;
            }
        }
        return cur_uv;
    }

    // Parallax-occlusion mapping: interpolate between the last two samples.
    let prev_uv = cur_uv - delta_uv;
    let next_depth = cur_depth - cur_layer_depth;
    let prev_depth =
        (1.0 - textureSampleLevel(t_height, s_height, prev_uv, 0.0).r) - cur_layer_depth + layer_depth;
    let weight = next_depth / (next_depth - prev_depth);
    return mix(cur_uv, prev_uv, weight);
}

// Shades the fragment, returning (linear HDR color, alpha). Shared by the opaque
// pass (`fs_main`) and the weighted-blended OIT pass (`fs_oit`).
// Evaluates a single light's (un-shadowed) contribution with the full Cook-Torrance
// BRDF. Shared by the fixed primary-light loop and the clustered forward+ loop so
// both stay in lockstep; the primary loop additionally multiplies in the shadow
// factor. Reads the `object`/`frame` globals directly; the rest of the surface
// state is passed in.
// One light's contribution, split so callers can keep the specular (reflection)
// term separate from the diffuse — refractive glass layers specular on top of the
// refracted background while the diffuse fades with transmission.
struct LightShade {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
}

fn shade_light(
    light: LightData,
    view_pos: vec3<f32>,
    V: vec3<f32>,
    N_view: vec3<f32>,
    F0: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    alpha: f32,
    aniso: f32,
    at: f32,
    ab: f32,
    aniso_t: vec3<f32>,
    aniso_b: vec3<f32>,
    cc_alpha: f32,
) -> LightShade {
    let view_mat3 = mat3x3<f32>(frame.view[0].xyz, frame.view[1].xyz, frame.view[2].xyz);

    var L: vec3<f32>;
    var attenuation: f32 = 1.0;
    let light_intensity = light.intensity;

    if light.light_type == LIGHT_TYPE_POINT {
        let light_pos_view = (frame.view * vec4<f32>(light.position, 1.0)).xyz;
        let light_vec = light_pos_view - view_pos;
        let dist = length(light_vec);
        L = normalize(light_vec);
        attenuation = calculate_point_attenuation(dist, light.attenuation_radius);
    } else if light.light_type == LIGHT_TYPE_DIRECTIONAL {
        let light_dir_view = normalize(view_mat3 * light.direction);
        L = -light_dir_view;
    } else {
        let light_pos_view = (frame.view * vec4<f32>(light.position, 1.0)).xyz;
        let light_dir_view = normalize(view_mat3 * light.direction);
        let light_vec = light_pos_view - view_pos;
        let dist = length(light_vec);
        L = normalize(light_vec);
        attenuation = calculate_spot_attenuation(
            L,
            light_dir_view,
            dist,
            light.inner_cone_cos,
            light.outer_cone_cos,
            light.attenuation_radius
        );
    }

    if attenuation <= 0.0 {
        return LightShade(vec3<f32>(0.0), vec3<f32>(0.0));
    }

    let H = normalize(V + L);
    let NoV = max(dot(N_view, V), 1e-4);
    let NdotL_raw = dot(N_view, L);
    let NoL = max(NdotL_raw, 0.0);
    let NoH = clamp(dot(N_view, H), 0.0, 1.0);
    let LoH = clamp(dot(L, H), 0.0, 1.0);

    let F = fresnel_schlick(max(dot(H, V), 0.0), F0);

    // Specular NDF + visibility: anisotropic lobe only in the `anisotropy` variant,
    // isotropic otherwise (the aniso_t/aniso_b/at/ab params go unused when off).
    var D: f32;
    var Vis: f32;
    if has_anisotropy {
        let ToV = dot(aniso_t, V);
        let BoV = dot(aniso_b, V);
        let ToL = dot(aniso_t, L);
        let BoL = dot(aniso_b, L);
        let ToH = dot(aniso_t, H);
        let BoH = dot(aniso_b, H);
        D = d_ggx_aniso(at, ab, ToH, BoH, NoH);
        Vis = v_smith_correlated_aniso(at, ab, ToV, BoV, ToL, BoL, NoV, NoL);
    }
    if !has_anisotropy {
        D = d_ggx_alpha(NoH, alpha);
        Vis = v_smith_correlated(NoV, NoL, alpha);
    }
    var specular = D * Vis * F;

    // Clearcoat lobe (only in the `clearcoat` variant).
    var cc_atten = 1.0;
    if has_clearcoat {
        let dc = d_ggx_alpha(NoH, cc_alpha);
        let vc = v_kelemen(LoH);
        let fc = fresnel_schlick_scalar(LoH, 0.04) * object.clearcoat;
        specular = specular * (1.0 - fc) + vec3<f32>(dc * vc * fc);
        cc_atten = 1.0 - fc;
    }

    let kD = (vec3<f32>(1.0) - F) * (1.0 - metallic) * cc_atten;

    // True Lambert (cosine) diffuse, matching the path tracer. (Previously a 0.2
    // half-Lambert wrap, `NdotL*0.8 + 0.2`, brightened the terminator/dark side —
    // a softer but non-physical look that made the rasterizer disagree with the PT.)
    let wrap = 0.0;
    let diffuse_wrap = max(NdotL_raw * (1.0 - wrap) + wrap, 0.0);

    let radiance = light.color * light_intensity * attenuation;

    // Diffuse. Refractive (glass) surfaces lose diffuse in proportion to their
    // transmission (a clear dielectric scatters almost none); the transmitted light
    // is reconstructed as screen-space refraction in `shade()`. The direct specular
    // highlight is kept (glass still glints under lights).
    let diffuse_contrib = select(kD * albedo / PI * diffuse_wrap, kD * albedo / PI * diffuse_wrap * (1.0 - object.transmission), has_transmission);
    let specular_contrib = specular * NoL;
    return LightShade(diffuse_contrib * radiance, specular_contrib * radiance);
}

fn shade(in: VertexOutput) -> vec4<f32> {
    // Screen-space derivatives of the world position, taken here in uniform
    // control flow (before any branching) so they are valid. The shadow code
    // projects these per light to derive the receiver-plane depth bias.
    let dpos_dx = dpdx(in.world_pos);
    let dpos_dy = dpdy(in.world_pos);
    // UV derivatives (taken in uniform control flow) for the parallax tangent frame.
    let duv_dx = dpdx(in.tex_coord);
    let duv_dy = dpdy(in.tex_coord);

    // Parallax-occlusion mapping: offset the texture coordinate along the
    // tangent-space view direction so a height map fakes surface relief. All
    // subsequent maps are sampled at the displaced `uv`.
    var uv = in.tex_coord;
    if has_parallax {
        let n_geo = normalize(in.world_normal);
        let parallax_tbn = cotangent_frame(n_geo, dpos_dx, dpos_dy, duv_dx, duv_dy);
        // World-space view direction (inverse of the view rotation applied to the
        // view-space view vector).
        let view_rot = mat3x3<f32>(frame.view[0].xyz, frame.view[1].xyz, frame.view[2].xyz);
        let parallax_world_v = transpose(view_rot) * normalize(-in.view_pos);
        let ts_view = vec3<f32>(
            dot(parallax_tbn[0], parallax_world_v),
            dot(parallax_tbn[1], parallax_world_v),
            dot(parallax_tbn[2], parallax_world_v)
        );
        uv = parallax_uv(in.tex_coord, ts_view);
    }

    // Sample albedo texture and combine with vertex/object color
    let albedo_tex = textureSample(t_diffuse, s_diffuse, uv);
    let base_color = in.vert_color * object.color;
    let albedo = (albedo_tex * base_color).rgb;

    // A translucent surface (Blend/Premultiplied with alpha < 1) should NOT receive
    // the colored transmittance term: it itself writes the transmittance atlas, so
    // tinting its own shading by it would over-saturate it relative to its opaque
    // appearance. The colored shadow still lands on opaque receivers. Opaque/Mask
    // surfaces receive the full (tinted) shadow.
    let amode = u32(object.alpha_mode + 0.5);
    let receives_transmit = !((amode == 2u || amode == 3u) && base_color.a < 1.0);

    // Get PBR parameters - either from textures or uniforms
    var metallic = object.metallic;
    var roughness = object.roughness;

    if has_mr_map {
        let mr = textureSample(t_metallic_roughness, s_metallic_roughness, uv);
        // glTF convention: B = metallic, G = roughness
        metallic = mr.b;
        roughness = mr.g;
    }

    // Clamp roughness to prevent artifacts
    roughness = clamp(roughness, 0.04, 1.0);

    // Get normal - either from normal map or geometry
    var N = normalize(in.world_normal);

    if has_normal_map {
        let normal_sample = textureSample(t_normal, s_normal, uv).rgb;
        var tangent_normal = normal_sample * 2.0 - 1.0;
        // Normal maps use the OpenGL convention (green = +Y pointing "up" in the
        // image), but our texture V increases downward (V=0 at the top) and the
        // cotangent frame's bitangent follows +V — so the green channel must be
        // negated, otherwise all relief reads inverted (bumps look like dents).
        tangent_normal.y = -tangent_normal.y;
        // UV-aligned cotangent frame (same basis parallax uses), so tangent-space
        // normals are oriented consistently with the texture coordinates.
        let tbn = cotangent_frame(N, dpos_dx, dpos_dy, duv_dx, duv_dy);
        N = normalize(tbn * tangent_normal);
    }

    // Transform normal to view space for lighting
    let view_mat3 = mat3x3<f32>(
        frame.view[0].xyz,
        frame.view[1].xyz,
        frame.view[2].xyz
    );
    let N_view = normalize(view_mat3 * N);

    // Sample ambient occlusion (texture map × screen-space SSAO).
    var ao = 1.0;
    if has_ao_map {
        ao = textureSample(t_ao, s_ao, uv).r;
    }
    // Screen-space AO (present only in the `ssao` variant — the feature mirrors the
    // per-frame SSAO-enabled flag), sampled by framebuffer texel.
    if has_ssao {
        let px = vec2<i32>(in.clip_position.xy);
        ao = ao * textureLoad(ibl_ssao, px, 0).r;
    }

    // Sample emissive
    var emissive = object.emissive.rgb;
    if has_emissive_map {
        let emissive_sample = textureSample(t_emissive, s_emissive, uv).rgb;
        emissive = emissive * emissive_sample;
    }

    // View vector (in view space)
    let V = normalize(-in.view_pos);

    // Linear (alpha) roughness for the analytic lobes.
    let alpha = max(roughness * roughness, 1e-4);

    // Reflectance at normal incidence (F0). Dielectrics use the reflectance
    // remap `0.16·reflectance²` (0.04 at the default 0.5) tinted by specular_tint;
    // metals use the albedo.
    let dielectric_f0 = 0.16 * object.reflectance * object.reflectance * object.specular_tint.rgb;
    let F0 = mix(dielectric_f0, albedo, metallic);

    // Anisotropy basis: a UV-aligned tangent (from the cotangent frame, so it is
    // continuous and free of the pole singularity an arbitrary up-cross basis
    // has), brought into view space and rotated about the normal. Built only in the
    // `anisotropy` variant — this tangent frame (screen-space derivatives + a couple
    // of normalizations) is otherwise pure dead weight every fragment. When off,
    // `shade_light` reads the isotropic path and these values go unused.
    let aniso = select(0.0, object.anisotropy, has_anisotropy);
    var aniso_t = vec3<f32>(1.0, 0.0, 0.0);
    var aniso_b = vec3<f32>(0.0, 1.0, 0.0);
    var at = alpha;
    var ab = alpha;
    if has_anisotropy {
        let aniso_tbn_w = cotangent_frame(normalize(in.world_normal), dpos_dx, dpos_dy, duv_dx, duv_dy);
        aniso_t = normalize(view_mat3 * aniso_tbn_w[0]);
        let ar = object.anisotropy_rotation;
        aniso_t = normalize(aniso_t * cos(ar) + cross(N_view, aniso_t) * sin(ar));
        aniso_b = cross(N_view, aniso_t);
        at = max(alpha * (1.0 + aniso), 1e-4);
        ab = max(alpha * (1.0 - aniso), 1e-4);
    }

    // Clearcoat linear roughness (only used by the `clearcoat` lobe).
    let cc_alpha = select(0.0, max(object.clearcoat_roughness * object.clearcoat_roughness, 1e-4), has_clearcoat);

    // Accumulate lighting from all lights. `Lo_specular` tracks just the direct
    // specular (reflection) term so refractive glass can keep highlights on top of
    // the refracted background while the diffuse fades with transmission.
    var Lo = vec3<f32>(0.0);
    var Lo_specular = vec3<f32>(0.0);

    // Primary lights: the fixed uniform array, with shadow-map attenuation (the
    // shadow factor is present only in the `shadows` variant — when off, the whole
    // shadow-mapping block and its group-3 bindings strip away).
    for (var i = 0u; i < frame.num_lights; i++) {
        // Lighting channels: skip lights this object doesn't share a layer with.
        if (object.light_layers & frame.lights[i].layers) == 0u {
            continue;
        }
        let contrib = shade_light(
            frame.lights[i], in.view_pos, V, N_view, F0, albedo, metallic,
            alpha, aniso, at, ab, aniso_t, aniso_b, cc_alpha
        );
        var sh = vec3<f32>(1.0);
        if has_shadows {
            // Shadow factor is per-light (indexed by uniform slot; vec3 = colored
            // translucent-occluder transmittance). Derivatives are taken in uniform
            // control flow above and passed in for the depth bias.
            sh = compute_shadow(i, in.world_pos, dpos_dx, dpos_dy, receives_transmit);
        }
        Lo += (contrib.diffuse + contrib.specular) * sh;
        Lo_specular += contrib.specular * sh;
    }

    // Clustered forward+ overflow lights (shadowless except where a clustered light
    // also has a shadow slot). Present only in the `clustered` variant.
    @if(clustered) {
        if frame.cluster_grid_dims.w > 0.5 {
            let near = frame.cluster_depth.x;
            let log_ratio = frame.cluster_depth.z;
            let gz = frame.cluster_grid_dims.z;
            let zv = max(-in.view_pos.z, near);
            var fslice = floor(log(zv / near) / log_ratio * gz);
            fslice = clamp(fslice, 0.0, gz - 1.0);
            let slice = u32(fslice);
            let gx = u32(frame.cluster_grid_dims.x);
            let gy = u32(frame.cluster_grid_dims.y);
            let tx = min(u32(in.clip_position.x / frame.cluster_tile.x), gx - 1u);
            let ty = min(u32(in.clip_position.y / frame.cluster_tile.y), gy - 1u);
            let cluster = tx + ty * gx + slice * gx * gy;
            let cell = cluster_light_grid[cluster];
            for (var k = 0u; k < cell.y; k = k + 1u) {
                let li = cluster_light_index[cell.x + k];
                let cl = clustered_lights[li];
                // Lighting channels: skip lights this object doesn't share a layer with.
                if (object.light_layers & cl.layers) == 0u {
                    continue;
                }
                let contrib = shade_light(
                    cl, in.view_pos, V, N_view, F0, albedo, metallic,
                    alpha, aniso, at, ab, aniso_t, aniso_b, cc_alpha
                );
                var sh = vec3<f32>(1.0);
                // A clustered light with an allocated shadow slot is shadow-mapped too.
                if has_shadows {
                    if cl.shadow_slot != 0xffffffffu {
                        sh = compute_shadow(cl.shadow_slot, in.world_pos, dpos_dx, dpos_dy, receives_transmit);
                    }
                }
                Lo += (contrib.diffuse + contrib.specular) * sh;
                Lo_specular += contrib.specular * sh;
            }
        }
    }

    // Ambient lighting: image-based when an environment and/or reflection probes are
    // set, else the flat colored ambient term. The IBL and probe paths are present
    // only in their respective variants (`ibl`, `probes`); with both off only the
    // flat term remains and the env/probe sampling helpers + bindings strip away.
    var ambient = frame.ambient_color.rgb * frame.ambient_intensity * albedo * ao;
    // The environment specular reflection (the skybox mirrored on the surface),
    // kept separate so refractive glass can layer it ON TOP of the refracted
    // background instead of mixing it away — this is what makes `reflectance` grow
    // the visible skybox reflection on glass. Stays 0 without IBL/probes.
    var env_reflection = vec3<f32>(0.0);
    if has_ibl || has_probes {
        let world_v = normalize(frame.camera_pos.xyz - in.world_pos);
        let nov = max(dot(N, world_v), 1e-4);
        let r_dir = reflect(-world_v, N);
        // Global environment (fallback / blend base). Diffuse irradiance ≈ coarsest
        // mip in the normal direction; specular ≈ env at the reflection direction,
        // mip by roughness.
        var irradiance = vec3<f32>(0.0);
        var prefiltered = vec3<f32>(0.0);
        // Clearcoat env reflection (sampled at the coat's own, typically sharper,
        // roughness). Parallel to `prefiltered`; only built in the `clearcoat` variant.
        var cc_prefiltered = vec3<f32>(0.0);
        var has_env = false;
        if has_ibl {
            if frame.ibl_params.x > 0.5 {
                let intensity = frame.ibl_params.z;
                let max_lod = frame.ibl_params.y;
                irradiance = ibl_sample(N, max_lod) * intensity;
                prefiltered = ibl_sample(r_dir, roughness * max_lod) * intensity;
                if has_clearcoat {
                    cc_prefiltered = ibl_sample(r_dir, object.clearcoat_roughness * max_lod) * intensity;
                }
                has_env = true;
            }
        }
        // Blend in the best-matching reflection probe (parallax-corrected).
        var has_probe = false;
        if has_probes {
            let probe = select_probe(in.world_pos); // (.x = index or -1, .y = weight)
            if probe.x >= 0.0 {
                let pi = u32(probe.x);
                let p_lod = frame.probes[pi].params.z;
                let p_int = frame.probes[pi].params.w;
                let p_spec = probe_sample(pi, probe_parallax(pi, in.world_pos, r_dir), roughness * p_lod) * p_int;
                let p_irr = probe_sample(pi, probe_parallax(pi, in.world_pos, N), p_lod) * p_int;
                if has_clearcoat {
                    let p_cc = probe_sample(pi, probe_parallax(pi, in.world_pos, r_dir), object.clearcoat_roughness * p_lod) * p_int;
                    if has_env {
                        cc_prefiltered = mix(cc_prefiltered, p_cc, probe.y);
                    } else {
                        cc_prefiltered = p_cc * probe.y;
                    }
                }
                if has_env {
                    prefiltered = mix(prefiltered, p_spec, probe.y);
                    irradiance = mix(irradiance, p_irr, probe.y);
                } else {
                    // No global env: the probe alone, fading out to black at the edge.
                    prefiltered = p_spec * probe.y;
                    irradiance = p_irr * probe.y;
                }
                has_probe = true;
            }
        }
        if has_env || has_probe {
            let f = fresnel_schlick_roughness(nov, F0, roughness);
            let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
            let spec_env = prefiltered * env_brdf_approx(F0, roughness, nov);
            ambient = (kd * irradiance * albedo + spec_env) * ao;
            env_reflection = spec_env * ao;
            // Clearcoat: a sharp dielectric (F0 = 0.04) env-reflection lobe layered on
            // top. Its directional Fresnel attenuates the base layer beneath it, and the
            // coat's own env BRDF (scaled by the coat strength) is added — mirroring the
            // energy split the analytic `shade_light` clearcoat lobe applies.
            if has_clearcoat {
                let cc_f = fresnel_schlick_roughness(nov, vec3<f32>(0.04), object.clearcoat_roughness).x * object.clearcoat;
                let cc_spec = cc_prefiltered * env_brdf_approx(vec3<f32>(0.04), object.clearcoat_roughness, nov) * object.clearcoat;
                ambient = ambient * (1.0 - cc_f) + cc_spec * ao;
            }
        }
    }

    // Final color
    var color = ambient + Lo + emissive;

    // Refractive transmission (glass). Sample the resolved opaque scene behind this
    // fragment — offset by the refracted view ray (Snell's law via `ior`/thickness),
    // blurred by roughness (frosted), tinted by Beer-Lambert volume absorption — and
    // blend it in by how transmissive and head-on the surface is. At grazing angles
    // Fresnel keeps the surface's own reflection/specular (already in `color`); head-on
    // the background shows through. Only compiled in the `transmission` variant.
    if has_transmission {
        let t_view = normalize(frame.camera_pos.xyz - in.world_pos);
        let t_nov = max(dot(N, t_view), 1e-4);
        let eta = 1.0 / max(object.ior, 1.0);
        var refr = refract(-t_view, N, eta);
        if dot(refr, refr) < 1e-6 {
            refr = -t_view; // total internal reflection: look straight back
        }
        let thickness = object.volume.x;
        // Sample the background at this fragment's OWN screen position, offset by the
        // screen-space displacement of the refracted exit point. Anchoring on the
        // fragment's real framebuffer coordinate (`clip_position`) — rather than
        // reprojecting the surface point — makes `thickness == 0` an exact pass-through
        // and keeps the refraction registered with the scene at any camera angle.
        let bg_dims = vec2<f32>(textureDimensions(transmission_bg, 0));
        let base_uv = in.clip_position.xy / bg_dims;
        let surf_clip = frame.proj * (frame.view * vec4<f32>(in.world_pos, 1.0));
        let exit_clip = frame.proj * (frame.view * vec4<f32>(in.world_pos + refr * thickness, 1.0));
        let surf_ndc = surf_clip.xy / max(surf_clip.w, 1e-4);
        let exit_ndc = exit_clip.xy / max(exit_clip.w, 1e-4);
        // NDC delta -> UV delta (x keeps sign, y flips for the top-left texture origin).
        let uv_delta = vec2<f32>(exit_ndc.x - surf_ndc.x, surf_ndc.y - exit_ndc.y) * 0.5;
        let t_uv = clamp(base_uv + uv_delta, vec2<f32>(0.0), vec2<f32>(1.0));
        let t_max_lod = frame.transmission_max_lod;
        var transmitted = textureSampleLevel(
            transmission_bg, transmission_bg_samp, t_uv, roughness * t_max_lod
        ).rgb;
        // Beer-Lambert volume absorption (skipped when distance is infinite, encoded < 0).
        let atten_dist = object.volume.y;
        if atten_dist >= 0.0 {
            let ac = max(object.attenuation_color.rgb, vec3<f32>(1e-3));
            let sigma = -log(ac) / max(atten_dist, 1e-4);
            transmitted *= exp(-sigma * thickness);
        }
        let t_f = fresnel_schlick_roughness(t_nov, F0, roughness);
        let t_fr = clamp(max(t_f.r, max(t_f.g, t_f.b)), 0.0, 1.0);
        // Split off ALL specular reflection (environment + direct light highlights)
        // plus self-emission so they survive on top of the glass. The lit/diffuse base
        // fades to the refracted background as transmission rises; the background is
        // Fresnel-attenuated (1 - t_fr) so it gives way to reflection at grazing angles;
        // then the reflection (and emission) are added back. Raising `reflectance`
        // brightens the reflection, so the skybox/highlights show through more — and
        // glass keeps its specular glints.
        let reflection = env_reflection + Lo_specular;
        let t_base = color - reflection - emissive;
        color = mix(t_base, transmitted * (1.0 - t_fr), object.transmission) + reflection + emissive;
    }

    // Per-object planar reflection (mirror). Composited as an additive delta over
    // the environment specular the forward pass already wrote — the crisp planar
    // reflection replaces the env reflection where the reflection texture has data —
    // so it combines with the surface's regular PBR shading (base color, textures,
    // roughness). `reflection_params` = (intensity, has_reflector, ...).
    if has_reflector {
        let rc = object.reflector_view_proj * vec4<f32>(in.world_pos, 1.0);
        if rc.w > 0.0 {
            let rndc = rc.xy / rc.w;
            let ruv = vec2<f32>(rndc.x * 0.5 + 0.5, 0.5 - rndc.y * 0.5);
            if all(ruv >= vec2<f32>(0.0)) && all(ruv <= vec2<f32>(1.0)) {
                let refl_col = textureSampleLevel(t_reflection, s_reflection, ruv, 0.0).rgb;
                let world_v = normalize(frame.camera_pos.xyz - in.world_pos);
                let nov = max(dot(N, world_v), 1e-4);
                let r_dir = reflect(-world_v, N);
                var env_col = vec3<f32>(0.0);
                if has_ibl {
                    if frame.ibl_params.x > 0.5 {
                        env_col = ibl_sample(r_dir, roughness * frame.ibl_params.y) * frame.ibl_params.z;
                    }
                }
                let brdf = env_brdf_approx(F0, roughness, nov);
                // Normal-alignment falloff: fade the reflection where the surface
                // normal diverges from the reflector's plane normal (so a curved
                // reflector only reflects on the cap facing the plane normal). A
                // falloff of 0 keeps it uniform.
                let falloff = object.reflection_params.z;
                var fade = 1.0;
                if falloff > 0.0 {
                    let align = max(dot(N, normalize(object.reflector_normal.xyz)), 0.0);
                    fade = pow(align, falloff);
                }
                color += (refl_col - env_col) * brdf * ao * object.reflection_params.x * fade;
            }
        }
    }

    // Distance fog (applied to the lit color; uses view distance + world height).
    // Present only in the `fog` variant; `apply_fog` strips away when off.
    if has_fog { color = apply_fog(color, length(in.view_pos), in.world_pos.y); }

    return vec4<f32>(color, albedo_tex.a * base_color.a);
}

// Depth/view-position + lightweight G-buffer prepass. Writes the data the
// screen-space effects need: view-space position (for SSAO + SSR ray marching),
// world-space geometric normal + linear roughness, and F0 + metallic (for the SSR
// BRDF weighting). Uses object uniforms only (no texture maps / tangent frame), so
// it stays cheap and binding-light. Depth is written by the pipeline. SSAO reads
// positions and normals; SSR also uses the material and reflection parameters.
struct PrepassOutput {
    @location(0) viewpos: vec4<f32>,
    @location(1) normal_roughness: vec4<f32>,
    @location(2) f0_metallic: vec4<f32>,
    // Per-object SSR params, consumed by the SSR pass.
    @location(3) ssr: vec4<f32>,
}

@fragment
fn fs_prepass(in: VertexOutput) -> PrepassOutput {
    var out: PrepassOutput;
    out.viewpos = vec4<f32>(in.view_pos, 1.0);

    let n = normalize(in.world_normal);
    let rough = clamp(object.roughness, 0.04, 1.0);
    let metal = object.metallic;
    let albedo = object.color.rgb;
    let dielectric_f0 = 0.16 * object.reflectance * object.reflectance * object.specular_tint.rgb;
    let f0 = mix(dielectric_f0, albedo, metal);

    out.normal_roughness = vec4<f32>(n, rough);
    out.f0_metallic = vec4<f32>(f0, metal);
    out.ssr = object.ssr;
    return out;
}

// Opaque pass: write the shaded color straight into the HDR film. Handles the
// opaque-phase alpha modes: Opaque (alpha forced to 1) and Mask (cutout discard).
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Reflector capture: clip geometry behind the mirror plane.
    if dot(frame.clip_plane.xyz, frame.clip_plane.xyz) > 0.0
        && dot(frame.clip_plane.xyz, in.world_pos) + frame.clip_plane.w < 0.0 {
        discard;
    }
    let c = shade(in);
    let mode = u32(object.alpha_mode + 0.5);
    // Mask: discard fragments below the cutoff.
    if mode == 1u && c.a < object.alpha_cutoff {
        discard;
    }
    // Opaque and Mask write a fully opaque pixel.
    if mode == 0u || mode == 1u {
        return vec4<f32>(c.rgb, 1.0);
    }
    return c;
}

// Weighted-Blended OIT output (McGuire & Bavoil 2013): an additive
// premultiplied-weighted color accumulator and a multiplicative revealage.
struct OitOutput {
    @location(0) accum: vec4<f32>,
    @location(1) reveal: f32,
}

// Transparent pass: emit the weighted-blended OIT contributions instead of
// blending directly, so transparency is order-independent (no sorting).
@fragment
fn fs_oit(in: VertexOutput) -> OitOutput {
    // Reflector capture: clip geometry behind the mirror plane (the plane is
    // zeroed — a no-op — outside captures), same as `fs_main`.
    if dot(frame.clip_plane.xyz, frame.clip_plane.xyz) > 0.0
        && dot(frame.clip_plane.xyz, in.world_pos) + frame.clip_plane.w < 0.0 {
        discard;
    }
    let c = shade(in);
    let a = c.a;
    // Depth-based weight: nearer fragments dominate (McGuire eq. 9). `view_pos.z`
    // is negative in front of the camera, so use its magnitude.
    let z = abs(in.view_pos.z);
    let w = clamp(10.0 / (1e-5 + pow(z / 5.0, 2.0) + pow(z / 200.0, 6.0)), 1e-2, 3e3);

    // Premultiplied-alpha surfaces already carry color * alpha; straight-alpha
    // (Blend) surfaces are premultiplied here for the weighted accumulation.
    let mode = u32(object.alpha_mode + 0.5);
    var premult = c.rgb * a;
    if mode == 3u {
        premult = c.rgb;
    }

    var out: OitOutput;
    out.accum = vec4<f32>(premult, a) * w;
    out.reveal = a;
    return out;
}
