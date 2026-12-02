use super::*;
use crate::camera::Camera3d;
use crate::context::Context;
use crate::renderer::Renderer3d;
use crate::resource::{multisample_state, PipelineCache, RenderContext};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct GpuSplat {
    pub mean: [f32; 4],
    pub covariance: [[f32; 4]; 3],
    pub color: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Frame {
    view: [[f32; 4]; 4],
    projection: [[f32; 4]; 4],
    viewport: [f32; 4],
    settings: [f32; 4],
}

// Holding the asset Arc makes the exact identity key safe: mutation through
// Arc::make_mut creates a distinct asset, and an address cannot be recycled while
// this key retains it. No content hashes or collision-prone revision shortcuts.
struct InstanceKey {
    cloud: Arc<GaussianSplatCloud>,
    transform: [u32; 16],
    layers: u32,
    visible: bool,
}
struct ViewKey {
    view: [u32; 16],
    projection: [u32; 16],
    dimensions: [u32; 2],
    layers: u32,
    settings: [u32; 3],
    instances: Vec<InstanceKey>,
}
fn matrix_bits(matrix: Mat4) -> [u32; 16] {
    matrix.to_cols_array().map(f32::to_bits)
}
fn setting_bits(settings: GaussianSplatSettings) -> [u32; 3] {
    [
        settings.sigma_extent,
        settings.minimum_variance,
        settings.opacity_threshold,
    ]
    .map(f32::to_bits)
}
impl ViewKey {
    fn new(
        scene: &GaussianSplatScene,
        view: Mat4,
        projection: Mat4,
        layers: u32,
        width: u32,
        height: u32,
        settings: GaussianSplatSettings,
    ) -> Self {
        Self {
            view: matrix_bits(view),
            projection: matrix_bits(projection),
            dimensions: [width, height],
            layers,
            settings: setting_bits(settings),
            instances: scene
                .instances
                .iter()
                .map(|instance| InstanceKey {
                    cloud: instance.cloud.clone(),
                    transform: matrix_bits(instance.transform),
                    layers: instance.render_layers,
                    visible: instance.visible,
                })
                .collect(),
        }
    }
    fn matches(
        &self,
        scene: &GaussianSplatScene,
        view: Mat4,
        projection: Mat4,
        layers: u32,
        width: u32,
        height: u32,
        settings: GaussianSplatSettings,
    ) -> bool {
        self.view == matrix_bits(view)
            && self.projection == matrix_bits(projection)
            && self.dimensions == [width, height]
            && self.layers == layers
            && self.settings == setting_bits(settings)
            && self.instances.len() == scene.instances.len()
            && self
                .instances
                .iter()
                .zip(&scene.instances)
                .all(|(key, instance)| {
                    Arc::ptr_eq(&key.cloud, &instance.cloud)
                        && key.transform == matrix_bits(instance.transform)
                        && key.layers == instance.render_layers
                        && key.visible == instance.visible
                })
    }
}
struct GpuChunk {
    vertices: wgpu::Buffer,
    count: u32,
}
pub(super) struct PreparedView {
    key: ViewKey,
    chunks: Vec<GpuChunk>,
    bind: wgpu::BindGroup,
    count: usize,
}

/// Covariance-projecting Gaussian renderer, usable as [`Renderer3d`] in
/// [`Window::render`](crate::window::Window::render). Requires an active context.
/// Compute preparation and draws are ordered in the caller's encoder, so multiple
/// cameras can share reusable buffers safely. CPU fallback views are immutable.
/// Color composition writes no depth or sensor labels.
pub struct GaussianSplatRenderer {
    /// Appearance scene, independent from the ordinary proxy/physics mesh scene.
    pub scene: GaussianSplatScene,
    layout: wgpu::BindGroupLayout,
    pipeline: PipelineCache,
    coverage_pipeline: PipelineCache,
    settings: GaussianSplatSettings,
    stats: GaussianSplatStats,
    cached_view: Option<Arc<PreparedView>>,
    chunk_capacity: usize,
    gpu_enabled: bool,
    gpu: Option<super::gpu::GpuPreparation>,
    gpu_key: Option<ViewKey>,
}
impl GaussianSplatRenderer {
    /// Creates a renderer for a scene. Pipelines are built lazily per MSAA count.
    pub fn new(scene: GaussianSplatScene) -> Self {
        let ctxt = Context::get();
        let layout = ctxt.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Gaussian splat frame"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = ctxt.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Gaussian splat pipeline"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader =
            ctxt.create_shader_module(Some("Gaussian splats"), include_str!("splats.wgsl"));
        let make_pipeline = |coverage: bool| {
            let pipeline_layout = pipeline_layout.clone();
            let shader = shader.clone();
            PipelineCache::new(move |samples| {
                const ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![0=>Float32x4,1=>Float32x4,2=>Float32x4,3=>Float32x4,4=>Float32x4];
                Context::get().create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("Gaussian splat pipeline"),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: 80,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &ATTRIBUTES,
                        })],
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
        let pipeline = make_pipeline(false);
        let coverage_pipeline = make_pipeline(true);
        Self {
            scene,
            layout,
            pipeline,
            coverage_pipeline,
            settings: Default::default(),
            stats: Default::default(),
            cached_view: None,
            gpu_enabled: true,
            gpu: None,
            gpu_key: None,
            // Vertex buffers are bounded by max_buffer_size, not the usually
            // smaller storage-binding limit. Every draw count also fits u32.
            chunk_capacity: (ctxt.device.limits().max_buffer_size
                / std::mem::size_of::<GpuSplat>() as u64)
                .min(u32::MAX as u64) as usize,
        }
    }
    /// Changes validated screen-space filtering controls.
    pub fn set_settings(
        &mut self,
        settings: GaussianSplatSettings,
    ) -> Result<(), GaussianSplatError> {
        settings.validate()?;
        self.settings = settings;
        Ok(())
    }
    /// Current filtering controls.
    pub fn settings(&self) -> GaussianSplatSettings {
        self.settings
    }
    /// Drops the retained immutable view and its asset references. Useful before
    /// editing a uniquely-owned cloud with `Arc::get_mut`, or releasing memory.
    /// Already encoded GPU work remains valid through wgpu's resource ownership.
    pub fn clear_cache(&mut self) {
        self.cached_view = None;
        self.gpu_key = None;
        self.gpu = None;
    }
    /// Enables GPU preparation (the default), or selects the CPU reference path.
    /// WebGPU compute and storage limits are checked per view; unsupported scenes
    /// fall back to CPU. Inspect `stats().gpu_preparation` for the actual path.
    /// Direct callers of Renderer3d must call `prepare` before opening the pass.
    pub fn set_gpu_preparation_enabled(&mut self, enabled: bool) {
        if self.gpu_enabled != enabled {
            self.gpu_enabled = enabled;
            self.clear_cache();
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn prepare_gpu(
        &mut self,
        view: Mat4,
        projection: Mat4,
        layers: u32,
        width: u32,
        height: u32,
        encoder: &mut wgpu::CommandEncoder,
    ) -> bool {
        self.gpu_key = None;
        let count = self
            .scene
            .instances
            .iter()
            .filter(|i| i.visible && i.render_layers & layers != 0)
            .fold(0usize, |n, i| n.saturating_add(i.cloud.len()));
        if !self.gpu_enabled || !super::gpu::GpuPreparation::supported(count) {
            return false;
        }
        let gpu = self.gpu.get_or_insert_with(super::gpu::GpuPreparation::new);
        match gpu.prepare(
            &self.scene,
            view,
            projection,
            layers,
            width,
            height,
            self.settings,
            encoder,
        ) {
            Ok(stats) => {
                self.stats = stats;
                self.cached_view = None;
                self.gpu_key = Some(ViewKey::new(
                    &self.scene,
                    view,
                    projection,
                    layers,
                    width,
                    height,
                    self.settings,
                ));
                true
            }
            Err(_) => false,
        }
    }
    #[cfg(test)]
    pub(super) fn set_chunk_capacity_for_test(&mut self, capacity: usize) {
        assert!(capacity > 0);
        self.chunk_capacity = self.chunk_capacity.min(capacity);
        self.clear_cache();
    }
    /// Statistics for the most recently rendered view.
    pub fn stats(&self) -> GaussianSplatStats {
        self.stats
    }
    /// Renders conservative projected opacity coverage into a single-sampled
    /// [`SPLAT_COVERAGE_FORMAT`] target, cleared to zero. Output is
    /// `1 - product(1 - alpha)` over all visible/layer-matching splats.
    ///
    /// This is an **appearance mask**, not depth or geometric validity. It ignores
    /// opaque-mesh occlusion conservatively, so it may exclude extra pixels when
    /// used to invalidate observations without proxies. Match the RGB camera pose,
    /// projection, viewport and appearance layers; choose an application-specific
    /// coverage threshold (e.g. 0.1). It does not detect proxy-registration errors.
    /// Camera projection must already have been updated for this viewport.
    pub fn render_coverage(
        &mut self,
        camera: &mut dyn Camera3d,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) -> Result<(), GaussianSplatError> {
        if width == 0 || height == 0 {
            return Err(GaussianSplatError(
                "coverage dimensions must be nonzero".into(),
            ));
        }
        let (view, projection) = camera.view_transform_pair(0);
        if self.prepare_gpu(
            view.to_mat4(),
            projection,
            camera.render_layers(),
            width,
            height,
            encoder,
        ) {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("GPU Gaussian appearance coverage"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.gpu.as_mut().unwrap().render(&mut pass, 1, true);
            self.gpu_key = None;
            return Ok(());
        }
        let uploaded = self.upload(
            view.to_mat4(),
            projection,
            camera.render_layers(),
            width,
            height,
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Gaussian appearance coverage"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if uploaded.count != 0 {
            let pipeline = self.coverage_pipeline.get(1);
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &uploaded.bind, &[]);
            for chunk in &uploaded.chunks {
                pass.set_vertex_buffer(0, chunk.vertices.slice(..));
                pass.draw(0..6, 0..chunk.count);
            }
        }
        Ok(())
    }
    pub(super) fn upload(
        &mut self,
        view: Mat4,
        projection: Mat4,
        layers: u32,
        width: u32,
        height: u32,
    ) -> Arc<PreparedView> {
        let lookup_start = web_time::Instant::now();
        if let Some(cached) = &self.cached_view {
            if cached.key.matches(
                &self.scene,
                view,
                projection,
                layers,
                width,
                height,
                self.settings,
            ) {
                self.stats = GaussianSplatStats {
                    submitted_splats: cached.count,
                    submitted_splats_exact: true,
                    cache_hit: true,
                    cache_lookup_ms: lookup_start.elapsed().as_secs_f64() * 1000.0,
                    gpu_chunks: cached.chunks.len(),
                    resident_gpu_bytes: cached.count * std::mem::size_of::<GpuSplat>(),
                    ..Default::default()
                };
                return cached.clone();
            }
        }
        // A single cached view bounds retained memory. Pending command encoders
        // retain their old buffers; replacing this cache never writes over them.
        self.cached_view = None;
        let key = ViewKey::new(
            &self.scene,
            view,
            projection,
            layers,
            width,
            height,
            self.settings,
        );
        let lookup_ms = lookup_start.elapsed().as_secs_f64() * 1000.0;
        let start = web_time::Instant::now();
        let sorted = prepare_ordered(
            &self.scene,
            view,
            projection,
            layers,
            self.settings.opacity_threshold,
        );
        let mut prepare_ms = start.elapsed().as_secs_f64() * 1000.0;
        let ctxt = Context::get();
        let mut chunks = Vec::new();
        let mut upload_ms = 0.0;
        for entries in sorted.order.chunks(self.chunk_capacity) {
            let start = web_time::Instant::now();
            let vertices = ctxt.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sorted Gaussian splat chunk"),
                size: entries.len() as u64 * std::mem::size_of::<GpuSplat>() as u64,
                usage: wgpu::BufferUsages::VERTEX,
                mapped_at_creation: true,
            });
            let mut mapping = vertices
                .slice(..)
                .get_mapped_range_mut()
                .expect("new mapped splat buffer");
            upload_ms += start.elapsed().as_secs_f64() * 1000.0;
            let start = web_time::Instant::now();
            // Pack directly into mapped GPU storage: no second full-size CPU
            // array of 80-byte records, and only compact keys move during sorting.
            mapping.slice(..).into_chunks::<80>().0.write_iter(
                entries
                    .iter()
                    .map(|entry| bytemuck::cast::<GpuSplat, [u8; 80]>(sorted.record(entry))),
            );
            prepare_ms += start.elapsed().as_secs_f64() * 1000.0;
            let start = web_time::Instant::now();
            drop(mapping);
            vertices.unmap();
            chunks.push(GpuChunk {
                vertices,
                count: entries.len() as u32,
            });
            upload_ms += start.elapsed().as_secs_f64() * 1000.0;
        }
        let start = web_time::Instant::now();
        let uniforms = ctxt.create_buffer_init(
            Some("Gaussian splat view"),
            bytemuck::bytes_of(&Frame {
                view: view.to_cols_array_2d(),
                projection: projection.to_cols_array_2d(),
                viewport: [width as f32, height as f32, 0.0, 0.0],
                settings: [
                    self.settings.sigma_extent,
                    self.settings.minimum_variance,
                    self.settings.opacity_threshold,
                    0.0,
                ],
            }),
            wgpu::BufferUsages::UNIFORM,
        );
        let bind = ctxt.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Gaussian splat view"),
            layout: &self.layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        upload_ms += start.elapsed().as_secs_f64() * 1000.0;
        let count = sorted.order.len();
        self.stats = GaussianSplatStats {
            submitted_splats: count,
            submitted_splats_exact: true,
            gpu_preparation: false,
            prepare_ms,
            upload_ms,
            uploaded_bytes: count * std::mem::size_of::<GpuSplat>(),
            resident_gpu_bytes: count * std::mem::size_of::<GpuSplat>(),
            cache_hit: false,
            cache_lookup_ms: lookup_ms,
            gpu_chunks: chunks.len(),
        };
        let result = Arc::new(PreparedView {
            key,
            chunks,
            bind,
            count,
        });
        self.cached_view = Some(result.clone());
        result
    }
}

// A compact key is sorted instead of moving full 80-byte GPU records. The
// original (instance, splat) order breaks equal-depth ties explicitly, preserving
// the old global stable sort while allowing an allocation-free unstable sort.
struct SortEntry {
    depth: f32,
    instance: usize,
    splat: usize,
}
struct PreparedInstance<'a> {
    cloud: &'a GaussianSplatCloud,
    transform: Mat4,
    linear: Mat3,
    inverse: Mat3,
}
struct SortedSplats<'a> {
    instances: Vec<PreparedInstance<'a>>,
    order: Vec<SortEntry>,
    eye: Vec3,
}
impl SortedSplats<'_> {
    fn record(&self, entry: &SortEntry) -> GpuSplat {
        let instance = &self.instances[entry.instance];
        let splat = &instance.cloud.splats[entry.splat];
        let mean = instance.transform.transform_point3(splat.mean);
        let covariance = instance.linear * splat.covariance * instance.linear.transpose();
        let rgb = instance
            .cloud
            .radiance(entry.splat, instance.inverse * (mean - self.eye));
        GpuSplat {
            mean: mean.extend(1.0).to_array(),
            covariance: covariance
                .to_cols_array_2d()
                .map(|c| [c[0], c[1], c[2], 0.0]),
            color: [rgb.x, rgb.y, rgb.z, splat.color.a],
        }
    }
}
fn prepare_ordered(
    scene: &GaussianSplatScene,
    view: Mat4,
    projection: Mat4,
    layers: u32,
    threshold: f32,
) -> SortedSplats<'_> {
    let mut result = SortedSplats {
        instances: Vec::new(),
        order: Vec::new(),
        eye: view.inverse().transform_point3(Vec3::ZERO),
    };
    for instance in &scene.instances {
        if !instance.visible || instance.render_layers & layers == 0 {
            continue;
        }
        let m = instance.transform;
        let linear = Mat3::from_mat4(m);
        let prepared_index = result.instances.len();
        result.instances.push(PreparedInstance {
            cloud: &instance.cloud,
            transform: m,
            linear,
            inverse: linear.inverse(),
        });
        for (index, splat) in instance.cloud.splats.iter().enumerate() {
            if splat.color.a < threshold {
                continue;
            }
            let mean = m.transform_point3(splat.mean);
            let camera = view.transform_point3(mean);
            let clip = projection * camera.extend(1.0);
            if clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
                continue;
            }
            // Preserve the finite-covariance rejection for extreme affine scales.
            // Recomputing this small matrix during packing avoids retaining a
            // second full-size attribute array just to sort its indices.
            let covariance = linear * splat.covariance * linear.transpose();
            if !mean.is_finite() || !covariance.is_finite() {
                continue;
            }
            result.order.push(SortEntry {
                depth: camera.z,
                instance: prepared_index,
                splat: index,
            });
        }
    }
    result.order.sort_unstable_by(|a, b| {
        a.depth
            .total_cmp(&b.depth)
            .then_with(|| a.instance.cmp(&b.instance))
            .then_with(|| a.splat.cmp(&b.splat))
    });
    result
}
#[cfg(test)]
pub(super) fn prepare(
    scene: &GaussianSplatScene,
    view: Mat4,
    projection: Mat4,
    layers: u32,
    threshold: f32,
) -> Vec<GpuSplat> {
    let sorted = prepare_ordered(scene, view, projection, layers, threshold);
    sorted
        .order
        .iter()
        .map(|entry| sorted.record(entry))
        .collect()
}

impl Renderer3d for GaussianSplatRenderer {
    fn prepare(
        &mut self,
        pass: usize,
        camera: &mut dyn Camera3d,
        encoder: &mut wgpu::CommandEncoder,
        context: &RenderContext,
    ) {
        let (view, projection) = camera.view_transform_pair(pass);
        self.prepare_gpu(
            view.to_mat4(),
            projection,
            context.render_layers,
            context.viewport_width,
            context.viewport_height,
            encoder,
        );
    }
    fn render(
        &mut self,
        pass: usize,
        camera: &mut dyn Camera3d,
        render_pass: &mut wgpu::RenderPass<'_>,
        context: &RenderContext,
    ) {
        let (view, projection) = camera.view_transform_pair(pass);
        if self.gpu_key.as_ref().is_some_and(|key| {
            key.matches(
                &self.scene,
                view.to_mat4(),
                projection,
                context.render_layers,
                context.viewport_width,
                context.viewport_height,
                self.settings,
            )
        }) {
            self.gpu
                .as_mut()
                .unwrap()
                .render(render_pass, context.sample_count, false);
            self.gpu_key = None;
            return;
        }
        let uploaded = self.upload(
            view.to_mat4(),
            projection,
            context.render_layers,
            context.viewport_width,
            context.viewport_height,
        );
        if uploaded.count == 0 {
            return;
        }
        let pipeline = self.pipeline.get(context.sample_count);
        render_pass.set_pipeline(&pipeline);
        render_pass.set_bind_group(0, &uploaded.bind, &[]);
        for chunk in &uploaded.chunks {
            render_pass.set_vertex_buffer(0, chunk.vertices.slice(..));
            render_pass.draw(0..6, 0..chunk.count);
        }
    }
}
