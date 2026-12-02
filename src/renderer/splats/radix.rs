//! Portable, stable GPU radix sorting for Gaussian depth/index pairs.
//!
//! Eight 4-bit passes sort all 32 key bits without readback or subgroups. Each
//! pass builds a bucket-major workgroup histogram, hierarchically scans it, then
//! scatters with a stable rank from sixteen-lane blocks. Scratch and bind groups
//! are reused; uniforms are immutable so multiple encoded sorts remain ordered.

use super::GaussianSplatError;
use crate::context::Context;
use std::num::NonZeroU64;
use wgpu::util::DeviceExt;

const WORKGROUP: u32 = 256;
const BUCKETS: u32 = 16;
const PAIR_BYTES: u64 = 8;

struct ScanLevel {
    prefix: wgpu::Buffer,
    sums: wgpu::Buffer,
}
struct Workspace {
    capacity: u32,
    ping: wgpu::Buffer,
    histogram: wgpu::Buffer,
    levels: Vec<ScanLevel>,
    bytes: u64,
}
#[derive(Clone, Copy)]
enum Kernel {
    Histogram,
    Scan,
    AddPrefix,
    Scatter,
}
struct Stage {
    kernel: Kernel,
    bind: wgpu::BindGroup,
    dispatch: [u32; 2],
}
struct Plan {
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    count: u32,
    stages: Vec<Stage>,
    uniform_bytes: u64,
}

/// Reusable sorter for interleaved `[u32 key, u32 source_index]` records.
///
/// Requires a WebGPU-capable compute device with 256-lane workgroups. The input
/// is preserved. The output is ascending by unsigned key, and equal keys retain
/// their input order (the index payload is never used as a tie-break).
pub(super) struct RadixSorter {
    layout: wgpu::BindGroupLayout,
    histogram_pipeline: wgpu::ComputePipeline,
    scan_pipeline: wgpu::ComputePipeline,
    add_prefix_pipeline: wgpu::ComputePipeline,
    scatter_pipeline: wgpu::ComputePipeline,
    dummy: wgpu::Buffer,
    workspace: Option<Workspace>,
    plan: Option<Plan>,
    dispatch_width_limit: u32,
}
impl RadixSorter {
    pub(super) fn new() -> Self {
        let ctxt = Context::get();
        let device = &ctxt.device;
        let entries: Vec<_> = (0..4)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 3 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: binding == 0,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Gaussian radix layout"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Gaussian radix pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Gaussian stable radix sort"),
            source: wgpu::ShaderSource::Wgsl(include_str!("radix.wgsl").into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            histogram_pipeline: pipeline("build_histogram"),
            scan_pipeline: pipeline("exclusive_scan"),
            add_prefix_pipeline: pipeline("add_block_prefix"),
            scatter_pipeline: pipeline("stable_scatter"),
            layout,
            dummy: storage(device, "Gaussian radix unused binding", 4),
            workspace: None,
            plan: None,
            dispatch_width_limit: device.limits().max_compute_workgroups_per_dimension,
        }
    }

    /// Encodes sorting into the caller's command encoder, with no queue writes.
    /// Both distinct buffers need STORAGE usage and at least `8 * count` bytes.
    /// An empty input is a no-op. Subsequent calls may reuse this sorter's scratch
    /// in the same encoder/submission; each dispatch sees its immutable uniforms.
    pub(super) fn sort(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        count: u32,
    ) -> Result<(), GaussianSplatError> {
        if count == 0 {
            return Ok(());
        }
        let ctxt = Context::get();
        let limits = ctxt.device.limits();
        let bytes = count as u64 * PAIR_BYTES;
        let binding_limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        if input == output {
            return Err(error("radix input and output buffers must be distinct"));
        }
        if !input.usage().contains(wgpu::BufferUsages::STORAGE)
            || !output.usage().contains(wgpu::BufferUsages::STORAGE)
            || input.size() < bytes
            || output.size() < bytes
        {
            return Err(error(
                "radix buffers need STORAGE usage and 8 * count bytes",
            ));
        }
        // WGSL interleaved u32 indexing also has to represent 2 * count.
        if bytes > binding_limit || count > u32::MAX / 2 {
            return Err(error(
                "radix record count exceeds device storage-buffer limits",
            ));
        }
        if self.workspace.as_ref().is_none_or(|w| w.capacity < count) {
            let maximum = (binding_limit / PAIR_BYTES).min((u32::MAX / 2) as u64) as u32;
            let capacity = count
                .checked_next_power_of_two()
                .unwrap_or(maximum)
                .min(maximum);
            self.workspace = Some(Workspace::new(&ctxt.device, capacity));
            self.plan = None;
        }
        if self
            .plan
            .as_ref()
            .is_none_or(|p| p.count != count || p.input != *input || p.output != *output)
        {
            self.plan = Some(self.make_plan(input, output, count)?);
        }
        let plan = self.plan.as_ref().unwrap();
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Gaussian stable radix sort"),
            timestamp_writes: None,
        });
        for stage in &plan.stages {
            pass.set_pipeline(match stage.kernel {
                Kernel::Histogram => &self.histogram_pipeline,
                Kernel::Scan => &self.scan_pipeline,
                Kernel::AddPrefix => &self.add_prefix_pipeline,
                Kernel::Scatter => &self.scatter_pipeline,
            });
            pass.set_bind_group(0, &stage.bind, &[]);
            pass.dispatch_workgroups(stage.dispatch[0], stage.dispatch[1], 1);
        }
        Ok(())
    }

    /// Internal scratch and immutable parameter bytes, excluding caller-owned
    /// input/output buffers, pipeline state, and driver-internal allocations.
    pub(super) fn resident_bytes(&self) -> u64 {
        4 + self.workspace.as_ref().map_or(0, |w| w.bytes)
            + self.plan.as_ref().map_or(0, |p| p.uniform_bytes)
    }

    fn make_plan(
        &self,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        count: u32,
    ) -> Result<Plan, GaussianSplatError> {
        let workspace = self.workspace.as_ref().unwrap();
        let groups = count.div_ceil(WORKGROUP);
        let histogram_len = groups * BUCKETS;
        let mut scan_lengths = vec![histogram_len];
        while *scan_lengths.last().unwrap() > WORKGROUP {
            scan_lengths.push(scan_lengths.last().unwrap().div_ceil(WORKGROUP));
        }
        let mut stages = Vec::new();
        for digit in 0..8 {
            // Eight passes: ping, output, ping, output, ... final output.
            let source = if digit == 0 {
                input
            } else if digit % 2 == 1 {
                &workspace.ping
            } else {
                output
            };
            let target = if digit % 2 == 0 {
                &workspace.ping
            } else {
                output
            };
            stages.push(self.stage(
                Kernel::Histogram,
                source,
                count as u64 * PAIR_BYTES,
                &workspace.histogram,
                histogram_len as u64 * 4,
                &self.dummy,
                4,
                count,
                digit * 4,
                groups,
            )?);
            for (level, &len) in scan_lengths.iter().enumerate() {
                let source = if level == 0 {
                    &workspace.histogram
                } else {
                    &workspace.levels[level - 1].sums
                };
                let scan_groups = len.div_ceil(WORKGROUP);
                stages.push(self.stage(
                    Kernel::Scan,
                    source,
                    len as u64 * 4,
                    &workspace.levels[level].prefix,
                    len as u64 * 4,
                    &workspace.levels[level].sums,
                    scan_groups as u64 * 4,
                    len,
                    0,
                    scan_groups,
                )?);
            }
            for level in (0..scan_lengths.len() - 1).rev() {
                let len = scan_lengths[level];
                let scan_groups = len.div_ceil(WORKGROUP);
                stages.push(self.stage(
                    Kernel::AddPrefix,
                    &workspace.levels[level + 1].prefix,
                    scan_groups as u64 * 4,
                    &workspace.levels[level].prefix,
                    len as u64 * 4,
                    &self.dummy,
                    4,
                    len,
                    0,
                    scan_groups,
                )?);
            }
            stages.push(self.stage(
                Kernel::Scatter,
                source,
                count as u64 * PAIR_BYTES,
                target,
                count as u64 * PAIR_BYTES,
                &workspace.levels[0].prefix,
                histogram_len as u64 * 4,
                count,
                digit * 4,
                groups,
            )?);
        }
        Ok(Plan {
            input: input.clone(),
            output: output.clone(),
            count,
            uniform_bytes: stages.len() as u64 * 16,
            stages,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn stage(
        &self,
        kernel: Kernel,
        source: &wgpu::Buffer,
        source_bytes: u64,
        target: &wgpu::Buffer,
        target_bytes: u64,
        auxiliary: &wgpu::Buffer,
        auxiliary_bytes: u64,
        count: u32,
        shift: u32,
        groups: u32,
    ) -> Result<Stage, GaussianSplatError> {
        let ctxt = Context::get();
        let x = groups.min(self.dispatch_width_limit);
        let y = groups.div_ceil(x);
        if y > ctxt.device.limits().max_compute_workgroups_per_dimension {
            return Err(error("radix dispatch exceeds device workgroup limits"));
        }
        let uniforms = ctxt
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Gaussian radix immutable parameters"),
                contents: bytemuck::cast_slice(&[count, shift, groups, x]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bind = ctxt.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Gaussian radix stage"),
            layout: &self.layout,
            entries: &[
                buffer_entry(0, source, source_bytes),
                buffer_entry(1, target, target_bytes),
                buffer_entry(2, auxiliary, auxiliary_bytes),
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniforms.as_entire_binding(),
                },
            ],
        });
        Ok(Stage {
            kernel,
            bind,
            dispatch: [x, y],
        })
    }
}
fn error(message: &str) -> GaussianSplatError {
    GaussianSplatError(message.into())
}
fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}
fn buffer_entry(binding: u32, buffer: &wgpu::Buffer, bytes: u64) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: NonZeroU64::new(bytes),
        }),
    }
}
impl Workspace {
    fn new(device: &wgpu::Device, capacity: u32) -> Self {
        let pair_bytes = capacity as u64 * PAIR_BYTES;
        let histogram_len = capacity.div_ceil(WORKGROUP) * BUCKETS;
        let mut len = histogram_len;
        let mut bytes = pair_bytes + histogram_len as u64 * 4;
        let mut levels = Vec::new();
        loop {
            let groups = len.div_ceil(WORKGROUP);
            let level = ScanLevel {
                prefix: storage(device, "Gaussian radix prefix", len as u64 * 4),
                sums: storage(device, "Gaussian radix block sums", groups as u64 * 4),
            };
            bytes += (len as u64 + groups as u64) * 4;
            levels.push(level);
            if groups == 1 {
                break;
            }
            len = groups;
        }
        Self {
            capacity,
            bytes,
            levels,
            ping: storage(device, "Gaussian radix ping-pong", pair_bytes),
            histogram: storage(
                device,
                "Gaussian radix histograms",
                histogram_len as u64 * 4,
            ),
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::window::OffscreenSurface;

    async fn surface() -> Option<OffscreenSurface> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        if instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .is_err()
        {
            eprintln!("Gaussian radix GPU tests skipped: no adapter");
            return None;
        }
        Some(OffscreenSurface::new(1, 1).await)
    }
    fn records(count: usize) -> Vec<[u32; 2]> {
        let mut random = 0xc83a_14b9_u32;
        (0..count)
            .map(|index| {
                random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let key = match index % 9 {
                    0 => 0,
                    1 => u32::MAX,
                    2 => 0x8000_0000,
                    3 => 0x7fff_ffff,
                    4 => 0x0101_0101,
                    _ => random,
                };
                // Deliberately nonmonotonic payloads: stability must preserve input
                // order, not secretly use the u32 payload as a secondary sort key.
                [key, (index as u32).wrapping_mul(747_796_405) ^ 0x92e1_a837]
            })
            .collect()
    }
    fn expected(records: &[[u32; 2]]) -> Vec<[u32; 2]> {
        let mut result = records.to_vec();
        result.sort_by_key(|record| record[0]);
        result
    }
    fn input(records: &[[u32; 2]]) -> wgpu::Buffer {
        let empty = [[0u32; 2]];
        Context::get()
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("radix regression input"),
                contents: bytemuck::cast_slice(if records.is_empty() { &empty } else { records }),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
    }
    fn output(count: usize) -> wgpu::Buffer {
        Context::get()
            .device
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("radix regression output"),
                size: (count.max(1) * 8) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
    }
    fn copy_for_readback(
        encoder: &mut wgpu::CommandEncoder,
        buffer: &wgpu::Buffer,
        count: usize,
    ) -> wgpu::Buffer {
        let size = (count.max(1) * 8) as u64;
        let readback = Context::get()
            .device
            .create_buffer(&wgpu::BufferDescriptor {
                label: Some("radix regression readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        if count != 0 {
            encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, size);
        }
        readback
    }
    fn read(buffer: &wgpu::Buffer, count: usize) -> Vec<[u32; 2]> {
        let (tx, rx) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        Context::get()
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        rx.recv().unwrap().unwrap();
        let mapped = buffer.slice(..).get_mapped_range().unwrap();
        let result = bytemuck::cast_slice::<u8, [u32; 2]>(&mapped)[..count].to_vec();
        drop(mapped);
        buffer.unmap();
        result
    }
    fn verify(sorter: &mut RadixSorter, values: &[[u32; 2]]) {
        let source = input(values);
        let target = output(values.len());
        let mut encoder = Context::get().create_command_encoder(None);
        sorter
            .sort(&mut encoder, &source, &target, values.len() as u32)
            .unwrap();
        let result = copy_for_readback(&mut encoder, &target, values.len());
        let preserved = copy_for_readback(&mut encoder, &source, values.len());
        Context::get().queue.submit([encoder.finish()]);
        assert_eq!(read(&result, values.len()), expected(values));
        assert_eq!(
            read(&preserved, values.len()),
            values,
            "sort must preserve its input"
        );
    }

    #[test]
    fn radix_matches_stable_cpu_and_preserves_encoded_sort_snapshots() {
        crate::pollster::block_on(async {
            let Some(_surface) = surface().await else {
                return;
            };
            let mut sorter = RadixSorter::new();
            // Force two-dimensional dispatches without allocating tens of millions
            // of records. The shader must flatten workgroup IDs consistently.
            sorter.dispatch_width_limit = 7;
            for count in [
                0, 1, 2, 15, 16, 17, 255, 256, 257, 4095, 4096, 4097, 65_537, 1_048_577, 128,
            ] {
                verify(&mut sorter, &records(count));
            }
            let identical: Vec<_> = (0..513).rev().map(|i| [u32::MAX, i]).collect();
            verify(&mut sorter, &identical);
            let sorted: Vec<_> = (0..8193).map(|i| [i / 11, 8193 - i]).collect();
            verify(&mut sorter, &sorted);
            let descending: Vec<_> = (0..8193).rev().map(|i| [i / 11, i]).collect();
            verify(&mut sorter, &descending);

            // Reuse the exact same plan after an encoder-ordered input update;
            // a queued write or a stale snapshot must not change the first result.
            let first = records(257);
            let mut second = first.clone();
            second.reverse();
            let source = input(&first);
            let replacement = input(&second);
            let target = output(first.len());
            let mut encoder = Context::get().create_command_encoder(None);
            sorter
                .sort(&mut encoder, &source, &target, first.len() as u32)
                .unwrap();
            let allocation = sorter.resident_bytes();
            let first_result = copy_for_readback(&mut encoder, &target, first.len());
            encoder.copy_buffer_to_buffer(&replacement, 0, &source, 0, first.len() as u64 * 8);
            sorter
                .sort(&mut encoder, &source, &target, second.len() as u32)
                .unwrap();
            assert_eq!(sorter.resident_bytes(), allocation);
            let second_result = copy_for_readback(&mut encoder, &target, second.len());
            // Change the count/immutable parameters before the same submission.
            let third = records(19);
            let third_source = input(&third);
            let third_target = output(third.len());
            sorter
                .sort(
                    &mut encoder,
                    &third_source,
                    &third_target,
                    third.len() as u32,
                )
                .unwrap();
            let third_result = copy_for_readback(&mut encoder, &third_target, third.len());
            Context::get().queue.submit([encoder.finish()]);
            assert_eq!(read(&first_result, first.len()), expected(&first));
            assert_eq!(read(&second_result, second.len()), expected(&second));
            assert_eq!(read(&third_result, third.len()), expected(&third));

            let mut encoder = Context::get().create_command_encoder(None);
            assert!(sorter.sort(&mut encoder, &source, &source, 1).is_err());
            assert!(sorter
                .sort(&mut encoder, &source, &target, first.len() as u32 + 1)
                .is_err());
        });
    }

    #[test]
    #[ignore = "three-million-record GPU stress and timing; reserve an uncontended GPU slot"]
    fn radix_three_million_exact_stress() {
        crate::pollster::block_on(async {
            let Some(_surface) = surface().await else {
                return;
            };
            let ctxt = Context::get();
            let mut sorter = RadixSorter::new();
            let values = records(3_000_000);
            let source = input(&values);
            let target = output(values.len());
            let mut times = Vec::new();
            for iteration in 0..6 {
                let start = std::time::Instant::now();
                let mut encoder = ctxt.create_command_encoder(None);
                sorter
                    .sort(&mut encoder, &source, &target, values.len() as u32)
                    .unwrap();
                ctxt.queue.submit([encoder.finish()]);
                ctxt.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                if iteration != 0 {
                    times.push(start.elapsed().as_secs_f64() * 1000.0);
                }
            }
            let mut encoder = ctxt.create_command_encoder(None);
            let result = copy_for_readback(&mut encoder, &target, values.len());
            ctxt.queue.submit([encoder.finish()]);
            assert_eq!(read(&result, values.len()), expected(&values));
            eprintln!("radix adapter={} records={} exact_cpu_match=true scratch_bytes={} warmed_sort_completion_ms={times:?}",
                ctxt.adapter.get_info().name, values.len(), sorter.resident_bytes());
        });
    }
}
