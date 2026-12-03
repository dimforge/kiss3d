//! Gaussian appearance fields for native and WebGPU rendering.
//!
//! Splats are radiance primitives, not measured surfaces. This renderer never
//! writes geometric depth, normals, segmentation or collision geometry. Supply
//! a separate, calibrated proxy mesh when those observations are needed.
//!
//! Portable WebGPU compute prepares and stably sorts means back-to-front; the GPU
//! projects covariance through the camera Jacobian and alpha-composites elliptical
//! Gaussians. Outside a 1.3-NDC guard band the projection derivative is bounded
//! to prevent off-screen, near-eye means from producing unbounded footprints.
//! This is an approximation near the camera and for intersecting
//! Gaussians, not an order-independent volume integrator. Opaque meshes occlude
//! splats at their mean depth. Mesh OIT transparency is composited afterward.
//! Assets stay resident across camera changes. A CPU reference/fallback path is
//! available for devices or scenes exceeding compute/storage limits. No CUDA or
//! subgroup extension is required. Splats supply appearance, never sensor depth.

mod gpu;
mod radix;
mod render;
mod spherical_harmonics;
#[cfg(test)]
mod tests;
pub use render::GaussianSplatRenderer;

/// Single-channel normalized opacity coverage, 0 uncovered and 1 fully covered.
pub const SPLAT_COVERAGE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

use crate::color::Color;
use glamx::{Mat3, Mat4, Quat, Vec3};
use std::sync::Arc;

/// Invalid splat geometry, appearance, or import data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GaussianSplatError(pub(crate) String);
impl std::fmt::Display for GaussianSplatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for GaussianSplatError {}

/// An anisotropic Gaussian in cloud-local coordinates. RGB is unpremultiplied;
/// alpha is peak opacity. Covariance entries have squared-world-unit dimensions.
#[derive(Clone, Debug)]
pub struct GaussianSplat {
    mean: Vec3,
    covariance: Mat3,
    color: Color,
}
impl GaussianSplat {
    /// Validates a finite mean, symmetric positive-definite covariance and color.
    pub fn new(mean: Vec3, covariance: Mat3, color: Color) -> Result<Self, GaussianSplatError> {
        if !mean.is_finite()
            || !covariance.is_finite()
            || ![color.r, color.g, color.b, color.a]
                .iter()
                .all(|x| x.is_finite())
            || color.r < 0.0
            || color.g < 0.0
            || color.b < 0.0
            || !(0.0..=1.0).contains(&color.a)
        {
            return Err(GaussianSplatError("splat position/covariance/color must be finite; RGB nonnegative and alpha in [0,1]".into()));
        }
        let c = covariance.to_cols_array_2d();
        let tolerance = covariance
            .x_axis
            .x
            .abs()
            .max(covariance.y_axis.y.abs())
            .max(covariance.z_axis.z.abs())
            * 1e-5;
        if (c[0][1] - c[1][0]).abs() > tolerance
            || (c[0][2] - c[2][0]).abs() > tolerance
            || (c[1][2] - c[2][1]).abs() > tolerance
        {
            return Err(GaussianSplatError(
                "splat covariance must be symmetric".into(),
            ));
        }
        let covariance = covariance * 0.5 + covariance.transpose() * 0.5;
        let c = covariance.to_cols_array_2d();
        // Cholesky in f64 accepts tiny, valid Gaussian scales without f32
        // determinant underflow, while rejecting singular/indefinite ellipsoids.
        let a = c[0][0] as f64;
        let b = c[1][0] as f64;
        let d = c[1][1] as f64;
        let e = c[2][0] as f64;
        let f = c[2][1] as f64;
        let g = c[2][2] as f64;
        if a <= 0.0
            || d - b * b / a <= 0.0
            || g - e * e / a - (f - b * e / a).powi(2) / (d - b * b / a) <= 0.0
        {
            return Err(GaussianSplatError(
                "splat covariance must be positive definite".into(),
            ));
        }
        Ok(Self {
            mean,
            covariance,
            color,
        })
    }
    /// Builds `R diag(sigma²) Rᵀ`; scales are one-standard-deviation radii.
    /// Construction uses f64 intermediates. Extremely thin valid ellipsoids can
    /// lose positive definiteness when rounded to f32; only this scale-based
    /// constructor may raise each stored diagonal by at most 16 representable
    /// f32 steps to restore it. Arbitrary covariances passed to [`Self::new`]
    /// retain strict validation. Overflow/zero diagonal underflow is rejected.
    pub fn from_scale_rotation(
        mean: Vec3,
        sigma: Vec3,
        rotation: Quat,
        color: Color,
    ) -> Result<Self, GaussianSplatError> {
        if !sigma.is_finite()
            || sigma.min_element() <= 0.0
            || !rotation.is_finite()
            || rotation.length_squared() < 1e-12
        {
            return Err(GaussianSplatError(
                "splat radii must be positive and quaternion finite/nonzero".into(),
            ));
        }
        let rotation = glamx::DQuat::from_xyzw(
            rotation.x as f64,
            rotation.y as f64,
            rotation.z as f64,
            rotation.w as f64,
        )
        .normalize();
        let r = glamx::DMat3::from_quat(rotation);
        let scales = glamx::DVec3::new(sigma.x as f64, sigma.y as f64, sigma.z as f64);
        let precise = r * glamx::DMat3::from_diagonal(scales * scales) * r.transpose();
        let mut covariance = Mat3::from_cols_array_2d(
            &precise
                .to_cols_array_2d()
                .map(|column| column.map(|value| value as f32)),
        );
        let original = Self::new(mean, covariance, color);
        if original.is_ok()
            || !covariance.is_finite()
            || covariance.x_axis.x <= 0.0
            || covariance.y_axis.y <= 0.0
            || covariance.z_axis.z <= 0.0
        {
            return original;
        }
        // Positive input radii establish that the mathematical covariance is SPD.
        // f32 rounding may erase the smallest eigenvalue for trained thin splats.
        // Bound the correction tightly to local diagonal ULPs; never relax the
        // generic constructor or silently replace invalid input with a sphere.
        for _ in 0..16 {
            covariance.x_axis.x = covariance.x_axis.x.next_up();
            covariance.y_axis.y = covariance.y_axis.y.next_up();
            covariance.z_axis.z = covariance.z_axis.z.next_up();
            if let Ok(splat) = Self::new(mean, covariance, color) {
                return Ok(splat);
            }
        }
        original
    }
    /// Local mean.
    pub fn mean(&self) -> Vec3 {
        self.mean
    }
    /// Local covariance.
    pub fn covariance(&self) -> Mat3 {
        self.covariance
    }
    /// Constant unpremultiplied color; harmonics, if present, override RGB.
    pub fn color(&self) -> Color {
        self.color
    }
}

/// Encoding of radiance coefficients before conversion into the HDR renderer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SplatColorSpace {
    /// Already linear radiance.
    #[default]
    Linear,
    /// Display-referred sRGB (the usual trained 3DGS PLY convention).
    Srgb,
}

/// CPU-side asset shared by any number of scene instances.
#[derive(Clone, Debug)]
pub struct GaussianSplatCloud {
    splats: Vec<GaussianSplat>,
    harmonics: Option<(u8, Vec<Vec3>)>,
    color_space: SplatColorSpace,
}
impl GaussianSplatCloud {
    /// Creates a constant-color cloud. Empty clouds are valid.
    pub fn new(splats: Vec<GaussianSplat>) -> Self {
        Self {
            splats,
            harmonics: None,
            color_space: SplatColorSpace::Linear,
        }
    }
    /// All validated local-space splats.
    pub fn splats(&self) -> &[GaussianSplat] {
        &self.splats
    }
    /// Number of splats.
    pub fn len(&self) -> usize {
        self.splats.len()
    }
    /// Whether the cloud is empty.
    pub fn is_empty(&self) -> bool {
        self.splats.is_empty()
    }
    /// Sets RGB encoding, leaving opacity unchanged.
    pub fn set_color_space(&mut self, color_space: SplatColorSpace) {
        self.color_space = color_space;
    }
    /// Current RGB encoding.
    pub fn color_space(&self) -> SplatColorSpace {
        self.color_space
    }
    /// Assigns real spherical harmonics in splat-major order, then `l²+l+m`.
    /// Each RGB coefficient uses the Condon–Shortley convention. Degrees 0–3
    /// are supported. Radiance is `max(0, 0.5 + Σ coefficient * basis)`.
    pub fn set_spherical_harmonics(
        &mut self,
        degree: u8,
        coefficients: Vec<Vec3>,
    ) -> Result<(), GaussianSplatError> {
        let count = (degree as usize + 1).pow(2);
        if degree > 3
            || self.len().checked_mul(count) != Some(coefficients.len())
            || coefficients.iter().any(|c| !c.is_finite())
        {
            return Err(GaussianSplatError(
                "SH degree must be 0..3 with (degree+1)^2 finite RGB coefficients per splat".into(),
            ));
        }
        self.harmonics = Some((degree, coefficients));
        Ok(())
    }
    /// SH degree, or `None` for constant RGB.
    pub fn spherical_harmonics_degree(&self) -> Option<u8> {
        self.harmonics.as_ref().map(|h| h.0)
    }
    pub(crate) fn radiance(&self, index: usize, direction: Vec3) -> Vec3 {
        let c = self.splats[index].color;
        let rgb = if let Some((degree, coefficients)) = &self.harmonics {
            let count = (*degree as usize + 1).pow(2);
            spherical_harmonics::evaluate(
                *degree,
                &coefficients[index * count..(index + 1) * count],
                direction,
            )
        } else {
            Vec3::new(c.r, c.g, c.b)
        };
        match self.color_space {
            SplatColorSpace::Linear => rgb,
            SplatColorSpace::Srgb => rgb.map(|v| {
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            }),
        }
    }
}

/// Declares how geometry observations are supplied for a splat scene.
/// This declaration never synthesizes depth, normals, labels, or collisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SplatObservationPolicy {
    /// Splats contribute only appearance. All geometry comes from other scene
    /// meshes; absent proxy geometry is invalid/background, not splat depth.
    #[default]
    AppearanceOnly,
    /// The application supplies separate calibrated meshes for observations.
    /// Their depth/labels describe those proxies, not the learned appearance.
    SeparateProxyGeometry,
}

/// One affine instance of a cloud; nonuniform scale/shear transforms covariance.
#[derive(Clone, Debug)]
pub struct GaussianSplatInstance {
    /// Shared appearance asset.
    pub cloud: Arc<GaussianSplatCloud>,
    /// Camera layer membership.
    pub render_layers: u32,
    /// Visibility switch.
    pub visible: bool,
    transform: Mat4,
}
impl GaussianSplatInstance {
    /// Identity instance, visible on every layer.
    pub fn new(cloud: Arc<GaussianSplatCloud>) -> Self {
        Self {
            cloud,
            render_layers: u32::MAX,
            visible: true,
            transform: Mat4::IDENTITY,
        }
    }
    /// Current cloud-to-world affine transform.
    pub fn transform(&self) -> Mat4 {
        self.transform
    }
    /// Sets a finite invertible affine transform. Covariance becomes `A Σ Aᵀ`.
    pub fn set_transform(&mut self, transform: Mat4) -> Result<(), GaussianSplatError> {
        if !transform.is_finite()
            || transform.x_axis.w != 0.0
            || transform.y_axis.w != 0.0
            || transform.z_axis.w != 0.0
            || transform.w_axis.w != 1.0
            || !transform.determinant().is_finite()
            || transform.determinant() == 0.0
            || !transform.inverse().is_finite()
        {
            return Err(GaussianSplatError(
                "splat instance transform must be finite, affine and invertible".into(),
            ));
        }
        self.transform = transform;
        Ok(())
    }
}

/// Appearance assets/instances rendered alongside a regular mesh scene.
#[derive(Default)]
pub struct GaussianSplatScene {
    /// All splat instances, sorted together per view (including across clouds).
    pub instances: Vec<GaussianSplatInstance>,
    /// Explicit application declaration of geometry provenance.
    pub observation_policy: SplatObservationPolicy,
}
impl GaussianSplatScene {
    /// Adds a shared cloud and returns the new instance index.
    pub fn add(&mut self, cloud: Arc<GaussianSplatCloud>) -> usize {
        let id = self.instances.len();
        self.instances.push(GaussianSplatInstance::new(cloud));
        id
    }
}

/// Portable renderer controls. Extent/filter change appearance, never geometry.
#[derive(Clone, Copy, Debug)]
pub struct GaussianSplatSettings {
    /// Quad radius in standard deviations (default 3; range 1..6).
    pub sigma_extent: f32,
    /// Isotropic screen-space variance in pixels², for antialiasing (default 0.3).
    pub minimum_variance: f32,
    /// Discard alpha below this threshold (default 1/255).
    pub opacity_threshold: f32,
}
impl Default for GaussianSplatSettings {
    fn default() -> Self {
        Self {
            sigma_extent: 3.0,
            minimum_variance: 0.3,
            opacity_threshold: 1.0 / 255.0,
        }
    }
}
impl GaussianSplatSettings {
    pub(crate) fn validate(self) -> Result<(), GaussianSplatError> {
        if !self.sigma_extent.is_finite()
            || !(1.0..=6.0).contains(&self.sigma_extent)
            || !self.minimum_variance.is_finite()
            || !(0.0..=64.0).contains(&self.minimum_variance)
            || !self.opacity_threshold.is_finite()
            || !(0.0..1.0).contains(&self.opacity_threshold)
        {
            return Err(GaussianSplatError(
                "invalid splat extent, screen variance, or opacity threshold".into(),
            ));
        }
        Ok(())
    }
}

/// Last view's CPU preparation statistics; not an end-to-end GPU benchmark.
#[derive(Clone, Copy, Debug, Default)]
pub struct GaussianSplatStats {
    /// CPU path: surviving splats. GPU path: input count, an upper bound; the
    /// exact culled draw count stays GPU-resident without a blocking readback.
    pub submitted_splats: usize,
    /// Whether submitted_splats is the exact post-culling count.
    pub submitted_splats_exact: bool,
    /// Whether preparation, culling, radiance evaluation and sorting ran on GPU.
    pub gpu_preparation: bool,
    /// Host milliseconds: gathering/sorting/packing on CPU, or command encoding
    /// and resource setup on the GPU path, excluding asset upload setup.
    /// This is never GPU execution time. Zero on CPU view-cache hits.
    pub prepare_ms: f64,
    /// New splat data bytes: CPU path vertices, GPU path resident source assets.
    /// Camera-only changes on the GPU path upload no splat data.
    /// Excludes the small camera uniform and driver-internal allocations.
    pub uploaded_bytes: usize,
    /// Whether the CPU path reused the most recent immutable view. GPU compute
    /// is encoded per view so unsubmitted encoders never cause false cache hits.
    pub cache_hit: bool,
    /// Exact-key validation/construction time, in milliseconds.
    pub cache_lookup_ms: f64,
    /// CPU time in buffer creation/mapping/unmapping and bind-group creation.
    /// This is not GPU transfer/completion time; zero on cache hits.
    pub upload_ms: f64,
    /// Ordered vertex-buffer chunks/draw calls for the current view.
    pub gpu_chunks: usize,
    /// CPU path: retained vertex bytes. GPU path: resident sources, projected
    /// data, sort workspace and indirect arguments. Excludes CPU cloud storage,
    /// driver allocations and resources still held by pending older commands.
    pub resident_gpu_bytes: usize,
}
