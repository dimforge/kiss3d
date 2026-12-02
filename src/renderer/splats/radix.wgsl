// Stable least-significant-digit radix sorting of interleaved [key, index] u32s.
// All data dependencies stay on the GPU. The same small binding layout is used
// for histograms, hierarchical scans, prefix addition and stable scattering.
struct Parameters {
    count: u32,
    shift: u32,
    groups: u32,
    dispatch_width: u32,
}
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> destination: array<u32>;
@group(0) @binding(2) var<storage, read_write> auxiliary: array<u32>;
@group(0) @binding(3) var<uniform> params: Parameters;

var<workgroup> histogram: array<atomic<u32>, 16>;
var<workgroup> scan_values: array<u32, 256>;
var<workgroup> digits: array<u32, 256>;
var<workgroup> block_histograms: array<atomic<u32>, 256>;

fn group_index(id: vec3<u32>) -> u32 {
    return id.x + id.y * params.dispatch_width;
}

@compute @workgroup_size(256)
fn build_histogram(@builtin(workgroup_id) id: vec3<u32>,
                   @builtin(local_invocation_index) lane: u32) {
    let group = group_index(id);
    if group >= params.groups { return; }
    if lane < 16u { atomicStore(&histogram[lane], 0u); }
    workgroupBarrier();
    let index = group * 256u + lane;
    if index < params.count {
        let digit = (source[index * 2u] >> params.shift) & 15u;
        atomicAdd(&histogram[digit], 1u);
    }
    workgroupBarrier();
    if lane < 16u {
        // Bucket-major layout lets one flat exclusive scan compute both the
        // bucket's global starting position and all preceding workgroup counts.
        destination[lane * params.groups + group] = atomicLoad(&histogram[lane]);
    }
}

@compute @workgroup_size(256)
fn exclusive_scan(@builtin(workgroup_id) id: vec3<u32>,
                  @builtin(local_invocation_index) lane: u32) {
    let group = group_index(id);
    if group >= params.groups { return; }
    let index = group * 256u + lane;
    var value = 0u;
    if index < params.count { value = source[index]; }
    scan_values[lane] = value;
    workgroupBarrier();
    // Work-efficient Blelloch up-sweep and down-sweep, with explicit barriers
    // and no subgroup-size assumptions. Trailing partial workgroups add zeros.
    for (var stride = 1u; stride < 256u; stride *= 2u) {
        let right = (lane + 1u) * stride * 2u - 1u;
        if right < 256u {
            scan_values[right] += scan_values[right - stride];
        }
        workgroupBarrier();
    }
    if lane == 0u {
        auxiliary[group] = scan_values[255];
        scan_values[255] = 0u;
    }
    workgroupBarrier();
    var stride = 128u;
    loop {
        let right = (lane + 1u) * stride * 2u - 1u;
        if right < 256u {
            let left = scan_values[right - stride];
            scan_values[right - stride] = scan_values[right];
            scan_values[right] += left;
        }
        workgroupBarrier();
        if stride == 1u { break; }
        stride /= 2u;
    }
    if index < params.count { destination[index] = scan_values[lane]; }
}

@compute @workgroup_size(256)
fn add_block_prefix(@builtin(workgroup_id) id: vec3<u32>,
                    @builtin(local_invocation_index) lane: u32) {
    let group = group_index(id);
    let index = group * 256u + lane;
    if group < params.groups && index < params.count {
        destination[index] += source[group];
    }
}

@compute @workgroup_size(256)
fn stable_scatter(@builtin(workgroup_id) id: vec3<u32>,
                  @builtin(local_invocation_index) lane: u32) {
    let group = group_index(id);
    if group >= params.groups { return; }
    let index = group * 256u + lane;
    atomicStore(&block_histograms[lane], 0u);
    var digit = 16u;
    var key = 0u;
    var original_index = 0u;
    if index < params.count {
        key = source[index * 2u];
        original_index = source[index * 2u + 1u];
        digit = (key >> params.shift) & 15u;
    }
    digits[lane] = digit;
    workgroupBarrier();
    let block = lane / 16u;
    if index < params.count {
        atomicAdd(&block_histograms[block * 16u + digit], 1u);
    }
    workgroupBarrier();
    if index >= params.count { return; }
    // Stable rank needs at most 15 preceding lanes and 15 block counts,
    // instead of comparing against all 255 preceding workgroup lanes.
    var rank = 0u;
    for (var previous_block = 0u; previous_block < block; previous_block++) {
        rank += atomicLoad(&block_histograms[previous_block * 16u + digit]);
    }
    for (var previous_lane = block * 16u; previous_lane < lane; previous_lane++) {
        rank += select(0u, 1u, digits[previous_lane] == digit);
    }
    let output_index = auxiliary[digit * params.groups + group] + rank;
    destination[output_index * 2u] = key;
    destination[output_index * 2u + 1u] = original_index;
}
