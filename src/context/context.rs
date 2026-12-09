//! wgpu rendering context management.
//!
//! This module provides a global wgpu context that can be initialized and reset
//! across window recreations.

use std::cell::{Cell, RefCell};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::uploads::Uploads;

// The global wgpu context singleton.
// We use RefCell<Option<>> instead of OnceLock to allow resetting the context
// when creating new windows (required for multi-window support).
thread_local! {
    static CONTEXT_SINGLETON: RefCell<Option<Context>> = const { RefCell::new(None) };
    // Track number of active windows to know when to reset the context
    static WINDOW_COUNT: Cell<usize> = const { Cell::new(0) };
    // What building shaders has cost this thread since `take_shader_builds` last looked.
    static SHADER_BUILDS: Cell<ShaderBuilds> = const { Cell::new(ShaderBuilds::NONE) };
    // How long asking for the adapter and the device took.
    static DEVICE_WAIT: Cell<Duration> = const { Cell::new(Duration::ZERO) };
    // The pipelines built since a test last looked, by label.
    #[cfg(test)]
    static BUILT_PIPELINES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// What building shaders cost: a driver compiling a pipeline it has not seen takes
/// hundreds of milliseconds, on the thread that asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderBuilds {
    /// Shader modules parsed.
    pub modules: u32,
    /// Render and compute pipelines built.
    pub pipelines: u32,
    /// Time spent on both.
    pub time: Duration,
}

impl ShaderBuilds {
    const NONE: Self = Self {
        modules: 0,
        pipelines: 0,
        time: Duration::ZERO,
    };
}

/// The wgpu rendering context containing all GPU resources needed for rendering.
///
/// This struct is cloneable and thread-safe. It wraps wgpu resources in Arc
/// to allow sharing across the application.
#[derive(Clone)]
pub struct Context {
    /// The wgpu instance used for creating surfaces.
    pub instance: Arc<wgpu::Instance>,
    /// The wgpu device used for creating GPU resources.
    pub device: Arc<wgpu::Device>,
    /// The wgpu queue used for submitting commands.
    pub queue: Arc<wgpu::Queue>,
    /// The wgpu adapter information.
    pub adapter: Arc<wgpu::Adapter>,
    /// The preferred texture format for the surface.
    pub surface_format: wgpu::TextureFormat,
    /// What [`Self::write_buffer`] crosses to the GPU through.
    uploads: Arc<Mutex<Uploads>>,
}

impl Context {
    /// Initializes or reinitializes the global wgpu context.
    ///
    /// This function is called when creating a window. For multi-window support,
    /// this will replace the existing context with a new one.
    ///
    /// # Arguments
    /// * `instance` - The wgpu instance
    /// * `device` - The wgpu device
    /// * `queue` - The wgpu queue
    /// * `adapter` - The wgpu adapter
    /// * `surface_format` - The preferred surface texture format
    pub fn init(
        instance: wgpu::Instance,
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter: wgpu::Adapter,
        surface_format: wgpu::TextureFormat,
    ) {
        let uploads = Uploads::new(&device, adapter.get_info().backend);
        CONTEXT_SINGLETON.with(|cell| {
            *cell.borrow_mut() = Some(Context {
                uploads: Arc::new(Mutex::new(uploads)),
                instance: Arc::new(instance),
                device: Arc::new(device),
                queue: Arc::new(queue),
                adapter: Arc::new(adapter),
                surface_format,
            });
        });
    }

    /// Gets a clone of the global wgpu context.
    ///
    /// # Panics
    /// Panics if the context has not been initialized via `init()`.
    pub fn get() -> Context {
        CONTEXT_SINGLETON.with(|cell| {
            cell.borrow()
                .as_ref()
                .expect("wgpu context not initialized. Call Context::init() first.")
                .clone()
        })
    }

    /// What building shaders has cost this thread since the last call, or since
    /// it started. Pipelines egui builds count too.
    pub fn take_shader_builds() -> ShaderBuilds {
        SHADER_BUILDS.with(|builds| builds.replace(ShaderBuilds::NONE))
    }

    /// [`take_shader_builds`](Self::take_shader_builds) without resetting it.
    pub fn shader_builds() -> ShaderBuilds {
        SHADER_BUILDS.with(Cell::get)
    }

    /// How long asking for the adapter and the device took, the part of opening a
    /// window that is the driver's. On a first launch it is seconds.
    pub fn device_wait() -> Duration {
        DEVICE_WAIT.with(Cell::get)
    }

    pub(crate) fn note_shader_build(modules: u32, pipelines: u32, time: Duration) {
        SHADER_BUILDS.with(|builds| {
            let so_far = builds.get();
            builds.set(ShaderBuilds {
                modules: so_far.modules + modules,
                pipelines: so_far.pipelines + pipelines,
                time: so_far.time + time,
            });
        });
    }

    #[cfg(test)]
    pub(crate) fn take_built_pipelines() -> Vec<String> {
        BUILT_PIPELINES.with(|built| std::mem::take(&mut *built.borrow_mut()))
    }

    #[cfg(test)]
    fn note_built_pipeline(label: Option<&str>) {
        BUILT_PIPELINES.with(|built| built.borrow_mut().push(label.unwrap_or("").to_string()));
    }

    pub(crate) fn note_device_wait(time: Duration) {
        DEVICE_WAIT.with(|wait| wait.set(time));
    }

    /// Checks if the context has been initialized.
    pub fn is_initialized() -> bool {
        CONTEXT_SINGLETON.with(|cell| cell.borrow().is_some())
    }

    /// Resets the global wgpu context, dropping all GPU resources.
    ///
    /// This should be called before thread-local storage destruction begins
    /// to avoid TLS access order issues with wgpu internals.
    ///
    /// After calling this, `is_initialized()` will return `false` and
    /// `get()` will panic until `init()` is called again.
    pub fn reset() {
        crate::builtin::deform::reset_globals();
        CONTEXT_SINGLETON.with(|cell| {
            // Explicitly destroy the device before dropping the context.
            // This ensures WebGPU resources are released immediately rather than
            // waiting for garbage collection, which is important for browsers
            // that limit the number of concurrent WebGPU contexts.
            if let Some(ctx) = cell.borrow().as_ref() {
                ctx.device.destroy();
            }
            *cell.borrow_mut() = None;
        });
    }

    /// Increments the window reference count.
    ///
    /// Called when a new window is created to track how many windows
    /// are using the context.
    pub fn increment_window_count() {
        WINDOW_COUNT.with(|count| {
            count.set(count.get() + 1);
        });
    }

    /// Decrements the window reference count and returns true if this was the last window.
    ///
    /// Called when a window is dropped. Returns true if all windows have been closed
    /// and it's safe to reset the context.
    pub fn decrement_window_count() -> bool {
        WINDOW_COUNT.with(|count| {
            let current = count.get();
            if current > 0 {
                count.set(current - 1);
                current == 1 // Was this the last window?
            } else {
                false
            }
        })
    }

    /// Returns the current number of active windows.
    pub fn window_count() -> usize {
        WINDOW_COUNT.with(|count| count.get())
    }

    /// Creates a new buffer on the GPU using a descriptor.
    ///
    /// # Arguments
    /// * `desc` - Buffer descriptor
    pub fn create_buffer(&self, desc: &wgpu::BufferDescriptor) -> wgpu::Buffer {
        self.device.create_buffer(desc)
    }

    /// Creates a new buffer on the GPU with specified parameters.
    ///
    /// # Arguments
    /// * `label` - Debug label for the buffer
    /// * `size` - Size of the buffer in bytes
    /// * `usage` - Buffer usage flags
    pub fn create_buffer_simple(
        &self,
        label: Option<&str>,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label,
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    /// Creates a new buffer initialized with data.
    ///
    /// # Arguments
    /// * `label` - Debug label for the buffer
    /// * `contents` - The data to initialize the buffer with
    /// * `usage` - Buffer usage flags
    pub fn create_buffer_init(
        &self,
        label: Option<&str>,
        contents: &[u8],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label,
                contents,
                usage,
            })
    }

    /// Writes data to a buffer.
    ///
    /// # Arguments
    /// * `buffer` - The buffer to write to
    /// * `offset` - Byte offset into the buffer
    /// * `data` - The data to write
    pub fn write_buffer(&self, buffer: &wgpu::Buffer, offset: u64, data: &[u8]) {
        self.uploads().write(&self.queue, buffer, offset, data);
    }

    pub(super) fn uploads(&self) -> std::sync::MutexGuard<'_, Uploads> {
        self.uploads
            .lock()
            .expect("a write panicking is a validation error, and that ends the program")
    }

    /// Creates a new texture on the GPU.
    ///
    /// # Arguments
    /// * `desc` - Texture descriptor
    pub fn create_texture(&self, desc: &wgpu::TextureDescriptor) -> wgpu::Texture {
        self.device.create_texture(desc)
    }

    /// Creates a new sampler.
    ///
    /// # Arguments
    /// * `desc` - Sampler descriptor
    pub fn create_sampler(&self, desc: &wgpu::SamplerDescriptor) -> wgpu::Sampler {
        self.device.create_sampler(desc)
    }

    /// Creates a new bind group layout.
    ///
    /// # Arguments
    /// * `desc` - Bind group layout descriptor
    pub fn create_bind_group_layout(
        &self,
        desc: &wgpu::BindGroupLayoutDescriptor,
    ) -> wgpu::BindGroupLayout {
        self.device.create_bind_group_layout(desc)
    }

    /// Creates a new bind group.
    ///
    /// # Arguments
    /// * `desc` - Bind group descriptor
    pub fn create_bind_group(&self, desc: &wgpu::BindGroupDescriptor) -> wgpu::BindGroup {
        self.device.create_bind_group(desc)
    }

    /// Creates a new pipeline layout.
    ///
    /// # Arguments
    /// * `desc` - Pipeline layout descriptor
    pub fn create_pipeline_layout(
        &self,
        desc: &wgpu::PipelineLayoutDescriptor,
    ) -> wgpu::PipelineLayout {
        self.device.create_pipeline_layout(desc)
    }

    /// Creates a new render pipeline.
    ///
    /// # Arguments
    /// * `desc` - Render pipeline descriptor
    pub fn create_render_pipeline(
        &self,
        desc: &wgpu::RenderPipelineDescriptor,
    ) -> wgpu::RenderPipeline {
        let started = web_time::Instant::now();
        let pipeline = self.device.create_render_pipeline(desc);
        Self::note_shader_build(0, 1, started.elapsed());
        #[cfg(test)]
        Self::note_built_pipeline(desc.label);
        pipeline
    }

    /// Creates a new compute pipeline.
    pub fn create_compute_pipeline(
        &self,
        desc: &wgpu::ComputePipelineDescriptor,
    ) -> wgpu::ComputePipeline {
        let started = web_time::Instant::now();
        let pipeline = self.device.create_compute_pipeline(desc);
        Self::note_shader_build(0, 1, started.elapsed());
        #[cfg(test)]
        Self::note_built_pipeline(desc.label);
        pipeline
    }

    /// Creates a new shader module from WGSL source.
    ///
    /// # Arguments
    /// * `label` - Debug label for the shader
    /// * `source` - WGSL shader source code
    pub fn create_shader_module(&self, label: Option<&str>, source: &str) -> wgpu::ShaderModule {
        let started = web_time::Instant::now();
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        Self::note_shader_build(1, 0, started.elapsed());
        module
    }

    /// Creates a new command encoder.
    ///
    /// # Arguments
    /// * `label` - Debug label for the encoder
    pub fn create_command_encoder(&self, label: Option<&str>) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label })
    }

    /// Submits command buffers to the GPU queue.
    ///
    /// # Arguments
    /// * `command_buffers` - Iterator of command buffers to submit
    pub fn submit<I: IntoIterator<Item = wgpu::CommandBuffer>>(&self, command_buffers: I) {
        self.submit_indexed(command_buffers);
    }

    /// Submits command buffers to the GPU queue, returning the submission
    /// index so callers can wait for exactly this submission (rather than the
    /// whole device).
    pub fn submit_indexed<I: IntoIterator<Item = wgpu::CommandBuffer>>(
        &self,
        command_buffers: I,
    ) -> wgpu::SubmissionIndex {
        let copies = self.uploads().take_copies();
        self.queue.submit(copies.into_iter().chain(command_buffers))
    }

    /// Writes texture data to the GPU.
    ///
    /// # Arguments
    /// * `texture` - The texture to write to
    /// * `data` - The pixel data
    /// * `data_layout` - Layout of the pixel data
    /// * `size` - Size of the region to write
    pub fn write_texture(
        &self,
        texture: wgpu::TexelCopyTextureInfo,
        data: &[u8],
        data_layout: wgpu::TexelCopyBufferLayout,
        size: wgpu::Extent3d,
    ) {
        self.queue.write_texture(texture, data, data_layout, size);
    }

    /// Gets the depth texture format used for depth attachments.
    pub fn depth_format() -> wgpu::TextureFormat {
        wgpu::TextureFormat::Depth32Float
    }

    /// Whether this device can run clustered (forward+) lighting.
    ///
    /// Clustered lighting needs compute shaders (for light culling) and at least three
    /// read-only storage buffers visible to the fragment stage (the light list, the
    /// per-cluster light grid and the global light-index list). Native and WebGPU
    /// browsers satisfy this; WebGL2 reports no compute shaders and zero storage buffers,
    /// so it transparently falls back to the legacy fixed 8-light uniform path.
    ///
    /// This is a runtime check on purpose: WebGPU and WebGL2 both build as `wasm32`, so a
    /// compile-time `cfg(target_arch = "wasm32")` gate would wrongly disable clustering on
    /// WebGPU.
    pub fn supports_clustered_lighting(&self) -> bool {
        let downlevel = self.adapter.get_downlevel_capabilities().flags;
        downlevel.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
            // The cluster light grid is an array<vec2<u32>> — an 8-byte stride.
            // Downlevel GL (Android GLES; WebGL2 fails the compute check first)
            // requires buffer bindings sized in multiples of 16 bytes, so a
            // device without this flag cannot bind the grid at all.
            && downlevel.contains(wgpu::DownlevelFlags::BUFFER_BINDINGS_NOT_16_BYTE_ALIGNED)
            && self.device.limits().max_storage_buffers_per_shader_stage >= 3
    }

    /// Whether this device can run GPU skinning and morph targets.
    ///
    /// The deform bind group is five read-only storage buffers in the vertex
    /// stage (palette, joints, weights, morph positions, morph normals).
    /// WebGL2 has no vertex storage buffers at all and Android's GLES tops out
    /// at four, so on those targets the deform pipelines are never built and
    /// skinned/morphed meshes draw in their rest pose. A runtime check for the
    /// same reason as clustered lighting: the capable and incapable backends
    /// share compile targets.
    pub fn supports_deform(&self) -> bool {
        self.device.limits().max_storage_buffers_per_shader_stage >= 5
    }

    /// The internal floating-point color format the rasterizer renders into.
    ///
    /// The rasterized scene (3D + 2D + points/polylines) is drawn into an HDR
    /// `Rgba16Float` target so emissive values and bright highlights survive
    /// `> 1.0`. A final tonemap pass (see [`HdrPipeline`](crate::post_processing::HdrPipeline))
    /// converts this to the LDR [`surface_format`](Self::surface_format) for
    /// presentation. Material and renderer color pipelines must use this format,
    /// while the swapchain, post-processing, text and egui keep using the LDR
    /// surface format.
    pub fn render_format() -> wgpu::TextureFormat {
        crate::post_processing::HDR_FORMAT
    }
}
