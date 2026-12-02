//! Resident assets and encoder-ordered WebGPU preparation. No queue writes to
//! shared view state: each compute/draw pair is self-contained in its encoder.
use super::radix::RadixSorter;
use super::render::GpuSplat;
use super::*;
use crate::context::Context;
use crate::resource::{multisample_state, PipelineCache};
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Source {
    geometry: GpuSplat,
    sh: [f32; 48],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrepFrame {
    view_local: [[f32; 4]; 4],
    projection: [[f32; 4]; 4],
    local_eye: [f32; 4],
    viewport_settings: [f32; 4],
    thresholds: [f32; 4],
    metadata: [u32; 4],
}
struct AssetChunk {
    buffer: wgpu::Buffer,
    count: u32,
}
struct Asset {
    cloud: Arc<GaussianSplatCloud>,
    chunks: Vec<AssetChunk>,
}
struct Workspace {
    capacity: u32,
    positions: wgpu::Buffer,
    colors: wgpu::Buffer,
    pairs: wgpu::Buffer,
    sorted: wgpu::Buffer,
    indirect: wgpu::Buffer,
}

pub(super) struct GpuPreparation {
    prep_layout: wgpu::BindGroupLayout,
    prep: wgpu::ComputePipeline,
    draw_layout: wgpu::BindGroupLayout,
    draw: PipelineCache,
    coverage: PipelineCache,
    assets: HashMap<usize, Asset>,
    workspace: Option<Workspace>,
    sorter: RadixSorter,
    draw_bind: Option<wgpu::BindGroup>,
    ready: bool,
}

fn layout_entry(
    binding: u32,
    uniform: bool,
    read_only: bool,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: if uniform {
                wgpu::BufferBindingType::Uniform
            } else {
                wgpu::BufferBindingType::Storage { read_only }
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
fn storage(label: &str, size: u64, extra: wgpu::BufferUsages) -> wgpu::Buffer {
    Context::get().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE | extra,
        mapped_at_creation: false,
    })
}
impl GpuPreparation {
    pub fn supported(count: usize) -> bool {
        let limits = Context::get().device.limits();
        let bytes = (count as u64).saturating_mul(32).max(32);
        limits.max_compute_invocations_per_workgroup >= 256
            && limits.max_compute_workgroup_size_x >= 256
            && limits.max_compute_workgroup_storage_size >= 4096
            && limits.max_storage_buffers_per_shader_stage >= 5
            && count <= u32::MAX as usize
            && bytes <= limits.max_storage_buffer_binding_size
            && bytes <= limits.max_buffer_size
            && (count as u64).div_ceil(256)
                <= u64::from(limits.max_compute_workgroups_per_dimension)
    }
    pub fn new() -> Self {
        let ctxt = Context::get();
        let prep_entries: Vec<_> = (0..6)
            .map(|i| layout_entry(i, i == 0, i == 1, wgpu::ShaderStages::COMPUTE))
            .collect();
        let prep_layout = ctxt.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat preparation"),
            entries: &prep_entries,
        });
        let pipeline_layout = ctxt.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splat preparation"),
            bind_group_layouts: &[Some(&prep_layout)],
            immediate_size: 0,
        });
        let shader =
            ctxt.create_shader_module(Some("splat preparation"), include_str!("prepare.wgsl"));
        let prep = ctxt
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("splat preparation"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("prepare"),
                compilation_options: Default::default(),
                cache: None,
            });
        let draw_entries: Vec<_> = (0..4)
            .map(|i| {
                layout_entry(
                    i,
                    i == 0,
                    true,
                    if i == 0 {
                        wgpu::ShaderStages::VERTEX_FRAGMENT
                    } else {
                        wgpu::ShaderStages::VERTEX
                    },
                )
            })
            .collect();
        let draw_layout = ctxt.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prepared splat draw"),
            entries: &draw_entries,
        });
        let pipeline_layout = ctxt.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prepared splat draw"),
            bind_group_layouts: &[Some(&draw_layout)],
            immediate_size: 0,
        });
        let shader =
            ctxt.create_shader_module(Some("prepared splat draw"), include_str!("gpu_draw.wgsl"));
        let make = |coverage| {
            let layout = pipeline_layout.clone();
            let shader = shader.clone();
            PipelineCache::new(move |samples| {
                Context::get().create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("GPU prepared Gaussians"),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(if coverage { "fs_coverage" } else { "fs_main" }),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: if coverage {
                                SPLAT_COVERAGE_FORMAT
                            } else {
                                Context::render_format()
                            },
                            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: (!coverage).then_some(wgpu::DepthStencilState {
                        format: Context::depth_format(),
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: multisample_state(samples),
                    multiview_mask: None,
                    cache: None,
                })
            })
        };
        Self {
            prep_layout,
            prep,
            draw_layout,
            draw: make(false),
            coverage: make(true),
            assets: HashMap::new(),
            workspace: None,
            sorter: RadixSorter::new(),
            draw_bind: None,
            ready: false,
        }
    }
    fn asset(&mut self, cloud: &Arc<GaussianSplatCloud>) -> usize {
        let id = Arc::as_ptr(cloud) as usize;
        if self.assets.contains_key(&id) {
            return 0;
        }
        let ctxt = Context::get();
        let capacity = (ctxt
            .device
            .limits()
            .max_storage_buffer_binding_size
            .min(ctxt.device.limits().max_buffer_size)
            / 272) as usize;
        let mut chunks = Vec::new();
        for (chunk_index, splats) in cloud.splats.chunks(capacity).enumerate() {
            let buffer = ctxt.create_buffer(&wgpu::BufferDescriptor {
                label: Some("resident Gaussian asset"),
                size: splats.len() as u64 * 272,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: true,
            });
            {
                let mut mapping = buffer
                    .slice(..)
                    .get_mapped_range_mut()
                    .expect("new asset mapping");
                mapping
                    .slice(..)
                    .into_chunks::<272>()
                    .0
                    .write_iter(splats.iter().enumerate().map(|(local, splat)| {
                        let mut sh = [0.0; 48];
                        if let Some((degree, coefficients)) = &cloud.harmonics {
                            let n = (*degree as usize + 1).pow(2);
                            let first = (chunk_index * capacity + local) * n;
                            for (i, coefficient) in
                                coefficients[first..first + n].iter().enumerate()
                            {
                                sh[i * 3..i * 3 + 3].copy_from_slice(&coefficient.to_array());
                            }
                        }
                        bytemuck::cast::<Source, [u8; 272]>(Source {
                            geometry: GpuSplat {
                                mean: splat.mean.extend(1.0).to_array(),
                                covariance: splat
                                    .covariance
                                    .to_cols_array_2d()
                                    .map(|c| [c[0], c[1], c[2], 0.0]),
                                color: [splat.color.r, splat.color.g, splat.color.b, splat.color.a],
                            },
                            sh,
                        })
                    }));
            }
            buffer.unmap();
            chunks.push(AssetChunk {
                buffer,
                count: splats.len() as u32,
            });
        }
        self.assets.insert(
            id,
            Asset {
                cloud: cloud.clone(),
                chunks,
            },
        );
        cloud.len() * 272
    }
    fn resident_bytes(&self) -> usize {
        self.assets
            .values()
            .map(|a| a.cloud.len() * 272)
            .sum::<usize>()
            + self
                .workspace
                .as_ref()
                .map_or(0, |w| w.capacity as usize * 64 + 16)
            + self.sorter.resident_bytes() as usize
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        scene: &GaussianSplatScene,
        view: Mat4,
        projection: Mat4,
        layers: u32,
        width: u32,
        height: u32,
        settings: GaussianSplatSettings,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<GaussianSplatStats, GaussianSplatError> {
        let start = web_time::Instant::now();
        let visible = |instance: &&GaussianSplatInstance| {
            instance.visible && instance.render_layers & layers != 0
        };
        let count: usize = scene
            .instances
            .iter()
            .filter(visible)
            .map(|i| i.cloud.len())
            .sum();
        self.ready = false;
        if !Self::supported(count) {
            return Err(GaussianSplatError(
                "scene exceeds WebGPU preparation limits".into(),
            ));
        }
        self.assets.retain(|_, asset| {
            scene
                .instances
                .iter()
                .any(|i| Arc::ptr_eq(&asset.cloud, &i.cloud))
        });
        if count == 0 {
            return Ok(GaussianSplatStats {
                gpu_preparation: true,
                submitted_splats_exact: true,
                resident_gpu_bytes: self.resident_bytes(),
                ..Default::default()
            });
        }
        let upload_start = web_time::Instant::now();
        let mut uploaded_bytes = 0;
        for instance in scene.instances.iter().filter(visible) {
            uploaded_bytes += self.asset(&instance.cloud);
        }
        let upload_ms = upload_start.elapsed().as_secs_f64() * 1000.0;
        let count = count as u32;
        if self.workspace.as_ref().is_none_or(|w| w.capacity < count) {
            self.workspace = Some(Workspace {
                capacity: count,
                positions: storage(
                    "projected Gaussian axes",
                    count as u64 * 32,
                    wgpu::BufferUsages::COPY_SRC,
                ),
                colors: storage(
                    "evaluated Gaussian radiance",
                    count as u64 * 16,
                    wgpu::BufferUsages::COPY_SRC,
                ),
                pairs: storage(
                    "Gaussian depth keys",
                    count as u64 * 8,
                    wgpu::BufferUsages::COPY_SRC,
                ),
                sorted: storage(
                    "sorted Gaussian indices",
                    count as u64 * 8,
                    wgpu::BufferUsages::COPY_SRC,
                ),
                indirect: storage(
                    "Gaussian indirect count",
                    16,
                    wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                ),
            });
        }
        let ctxt = Context::get();
        let workspace = self.workspace.as_ref().unwrap();
        encoder.clear_buffer(&workspace.indirect, 0, None);
        let eye = view.inverse().transform_point3(Vec3::ZERO);
        let mut offset = 0;
        for instance in scene.instances.iter().filter(visible) {
            let asset = &self.assets[&(Arc::as_ptr(&instance.cloud) as usize)];
            for chunk in &asset.chunks {
                let frame = PrepFrame {
                    view_local: (view * instance.transform).to_cols_array_2d(),
                    projection: projection.to_cols_array_2d(),
                    local_eye: instance
                        .transform
                        .inverse()
                        .transform_point3(eye)
                        .extend(0.0)
                        .to_array(),
                    viewport_settings: [
                        width as f32,
                        height as f32,
                        settings.minimum_variance,
                        settings.sigma_extent,
                    ],
                    thresholds: [settings.opacity_threshold, 0.0, 0.0, 0.0],
                    metadata: [
                        chunk.count,
                        offset,
                        instance
                            .cloud
                            .harmonics
                            .as_ref()
                            .map_or(0, |h| h.0 as u32 + 1),
                        u32::from(instance.cloud.color_space == SplatColorSpace::Srgb),
                    ],
                };
                let uniform = ctxt.create_buffer_init(
                    Some("Gaussian instance view"),
                    bytemuck::bytes_of(&frame),
                    wgpu::BufferUsages::UNIFORM,
                );
                let entries: Vec<_> = [
                    &uniform,
                    &chunk.buffer,
                    &workspace.positions,
                    &workspace.colors,
                    &workspace.pairs,
                    &workspace.indirect,
                ]
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
                let bind = ctxt.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Gaussian instance preparation"),
                    layout: &self.prep_layout,
                    entries: &entries,
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("project and shade Gaussians"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.prep);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(chunk.count.div_ceil(256), 1, 1);
                drop(pass);
                offset += chunk.count;
            }
        }
        self.sorter
            .sort(encoder, &workspace.pairs, &workspace.sorted, count)?;
        let uniform = ctxt.create_buffer_init(
            Some("Gaussian draw settings"),
            bytemuck::cast_slice(&[settings.sigma_extent, settings.opacity_threshold, 0.0, 0.0]),
            wgpu::BufferUsages::UNIFORM,
        );
        let entries: Vec<_> = [
            &uniform,
            &workspace.positions,
            &workspace.colors,
            &workspace.sorted,
        ]
        .iter()
        .enumerate()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect();
        self.draw_bind = Some(ctxt.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prepared Gaussian draw"),
            layout: &self.draw_layout,
            entries: &entries,
        }));
        self.ready = true;
        Ok(GaussianSplatStats {
            submitted_splats: count as usize,
            submitted_splats_exact: false,
            gpu_preparation: true,
            prepare_ms: start.elapsed().as_secs_f64() * 1000.0 - upload_ms,
            upload_ms,
            uploaded_bytes,
            resident_gpu_bytes: self.resident_bytes(),
            gpu_chunks: 1,
            ..Default::default()
        })
    }
    pub fn render(&mut self, pass: &mut wgpu::RenderPass<'_>, samples: u32, coverage: bool) {
        if !self.ready {
            return;
        }
        let pipeline = if coverage {
            self.coverage.get(1)
        } else {
            self.draw.get(samples)
        };
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, self.draw_bind.as_ref().unwrap(), &[]);
        pass.draw_indirect(&self.workspace.as_ref().unwrap().indirect, 0);
    }
}
