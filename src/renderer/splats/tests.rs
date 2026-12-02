use super::*;
use crate::color::WHITE;
use crate::loader::ply_splats::{load_gaussian_splats, PlySplatOptions};

fn splat(mean: Vec3, sigma: Vec3, color: Color) -> GaussianSplat {
    GaussianSplat::from_scale_rotation(mean, sigma, Quat::IDENTITY, color).unwrap()
}
#[test]
fn covariance_and_affine_instance_are_validated() {
    let rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    let s =
        GaussianSplat::from_scale_rotation(Vec3::ZERO, Vec3::new(2.0, 1.0, 0.5), rotation, WHITE)
            .unwrap();
    assert!((s.covariance().x_axis.x - 1.0).abs() < 1e-5);
    assert!((s.covariance().y_axis.y - 4.0).abs() < 1e-5);
    assert!(GaussianSplat::new(
        Vec3::ZERO,
        Mat3::from_diagonal(Vec3::new(1.0, -1.0, 1.0)),
        WHITE
    )
    .is_err());
    assert!(GaussianSplat::new(Vec3::ZERO, Mat3::ZERO, WHITE).is_err());
    let almost_symmetric = Mat3::from_cols(
        Vec3::new(1.0, 1.000007, 0.0),
        Vec3::new(0.999999, 1.0, 0.0),
        Vec3::Z,
    );
    assert!(GaussianSplat::new(Vec3::ZERO, almost_symmetric, WHITE).is_err());
    assert!(GaussianSplat::from_scale_rotation(
        Vec3::ZERO,
        Vec3::splat(1e-9),
        Quat::IDENTITY,
        WHITE
    )
    .is_ok());
    let mut instance = GaussianSplatInstance::new(Arc::new(GaussianSplatCloud::new(vec![s])));
    assert!(instance.set_transform(Mat4::ZERO).is_err());
    instance
        .set_transform(Mat4::from_scale(Vec3::new(2.0, 3.0, 1.0)))
        .unwrap();
    let scene = GaussianSplatScene {
        instances: vec![instance],
        ..Default::default()
    };
    let data = render::prepare(
        &scene,
        Mat4::from_translation(Vec3::new(0.0, 0.0, -4.0)),
        projection(),
        u32::MAX,
        0.0,
    );
    assert!((data[0].covariance[0][0] - 4.0).abs() < 1e-4);
    assert!((data[0].covariance[1][1] - 36.0).abs() < 1e-4);
}
fn projection() -> Mat4 {
    glamx::glam::camera::rh::proj::directx::perspective(std::f32::consts::FRAC_PI_2, 1.0, 0.1, 20.0)
}
#[test]
fn harmonics_match_orthonormal_basis_and_view_direction() {
    let mut c = vec![Vec3::ZERO; 16];
    c[0] = Vec3::X;
    assert!(
        (spherical_harmonics::evaluate(3, &c, Vec3::Z).x
            - (0.5 + (1.0 / (4.0 * std::f32::consts::PI)).sqrt()))
        .abs()
            < 1e-6
    );
    c[0] = Vec3::ZERO;
    c[1] = Vec3::Y;
    assert!(
        (spherical_harmonics::evaluate(3, &c, Vec3::Y).y
            - (0.5 - (3.0 / (4.0 * std::f32::consts::PI)).sqrt()))
        .abs()
            < 1e-6
    );
    c[1] = Vec3::ZERO;
    c[6] = Vec3::X;
    assert!(
        (spherical_harmonics::evaluate(3, &c, Vec3::Z).x
            - (0.5 + (5.0 / (4.0 * std::f32::consts::PI)).sqrt()))
        .abs()
            < 1e-6
    );
    c[6] = Vec3::ZERO;
    c[12] = Vec3::Z;
    assert!(
        (spherical_harmonics::evaluate(3, &c, Vec3::Z).z
            - (0.5 + (7.0 / (4.0 * std::f32::consts::PI)).sqrt()))
        .abs()
            < 1e-6
    );
}
#[test]
fn polynomial_harmonics_match_independent_legendre_recurrence() {
    let mut directions = vec![
        Vec3::ZERO,
        Vec3::X,
        -Vec3::X,
        Vec3::Y,
        -Vec3::Y,
        Vec3::Z,
        -Vec3::Z,
    ];
    let mut seed = 0x7a31_42c9_u32;
    let mut random = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((seed >> 8) as f32 / 16_777_215.0) * 2.0 - 1.0
    };
    for _ in 0..1024 {
        directions.push(Vec3::new(random(), random(), random()) * 7.0);
    }
    for degree in 0..=3 {
        let count = (degree as usize + 1).pow(2);
        for basis in 0..count {
            let mut coefficients = vec![Vec3::ZERO; count];
            // Keep every single basis unclamped so sign/order errors are visible.
            coefficients[basis] = Vec3::new(0.2, -0.3, 0.1);
            for &direction in &directions {
                let actual = spherical_harmonics::evaluate(degree, &coefficients, direction);
                let expected =
                    spherical_harmonics::evaluate_reference(degree, &coefficients, direction);
                assert!(
                    (actual - expected).abs().max_element() < 2e-6,
                    "degree {}, basis {}, direction {:?}: {:?} vs {:?}",
                    degree,
                    basis,
                    direction,
                    actual,
                    expected
                );
            }
        }
        let coefficients: Vec<_> = (0..count)
            .map(|_| Vec3::new(random(), random(), random()))
            .collect();
        for &direction in &directions {
            let actual = spherical_harmonics::evaluate(degree, &coefficients, direction);
            let expected =
                spherical_harmonics::evaluate_reference(degree, &coefficients, direction);
            assert!((actual - expected).abs().max_element() < 1e-5);
        }
    }
    // Polynomial evaluation also preserves the small nonzero x/y components
    // near a pole, where sqrt(1-z²) in f32 loses them when rounded z becomes 1.
    let mut coefficients = vec![Vec3::ZERO; 4];
    coefficients[3] = Vec3::X;
    let direction = Vec3::new(1e-5, 0.0, 1.0);
    assert!(
        (spherical_harmonics::evaluate(1, &coefficients, direction).x
            - (0.5 - 0.488_602_52 * direction.normalize().x))
            .abs()
            < 1e-7
    );
}

#[test]
fn sort_is_global_and_respects_camera_layers() {
    let mut scene = GaussianSplatScene::default();
    for (z, r) in [(-2.0, 0.2), (-6.0, 0.6), (-4.0, 0.4)] {
        scene.add(Arc::new(GaussianSplatCloud::new(vec![splat(
            Vec3::new(0.0, 0.0, z),
            Vec3::ONE,
            Color::new(r, 0.0, 0.0, 1.0),
        )])));
    }
    scene.instances[2].render_layers = 2;
    scene.instances[0].render_layers = 1;
    scene.instances[1].render_layers = 1;
    let values = render::prepare(&scene, Mat4::IDENTITY, projection(), 1, 0.0);
    assert_eq!(
        values.iter().map(|s| s.mean[2]).collect::<Vec<_>>(),
        vec![-6.0, -2.0]
    );
    assert_eq!(
        scene.observation_policy,
        SplatObservationPolicy::AppearanceOnly
    );
}
#[test]
fn equal_depth_sort_preserves_instance_and_source_order() {
    let mut scene = GaussianSplatScene::default();
    for colors in [[0.1, 0.2], [0.3, 0.4]] {
        scene.add(Arc::new(GaussianSplatCloud::new(
            colors
                .map(|red| {
                    splat(
                        Vec3::new(0.0, 0.0, -3.0),
                        Vec3::ONE,
                        Color::new(red, 0.0, 0.0, 0.5),
                    )
                })
                .to_vec(),
        )));
    }
    let data = render::prepare(&scene, Mat4::IDENTITY, projection(), u32::MAX, 0.0);
    assert_eq!(
        data.iter().map(|s| s.color[0]).collect::<Vec<_>>(),
        vec![0.1, 0.2, 0.3, 0.4]
    );
}

#[test]
fn ply_ascii_points_and_binary_gaussians() {
    let bytes=b"ply\nformat ascii 1.0\nelement vertex 1\nproperty uchar red\nproperty float z\nproperty float y\nproperty float x\nproperty uchar green\nproperty uchar blue\nproperty list uchar int neighbors\nend_header\n255 -2 0 1 128 0 2 8 9\n";
    let cloud = load_gaussian_splats(bytes, PlySplatOptions::default()).unwrap();
    assert_eq!(cloud.len(), 1);
    assert_eq!(cloud.splats()[0].mean(), Vec3::new(1.0, 0.0, -2.0));
    assert!((cloud.splats()[0].color().g - 128.0 / 255.0).abs() < 1e-6);
    for little in [true, false] {
        let format = if little {
            "binary_little_endian"
        } else {
            "binary_big_endian"
        };
        let mut bytes = format!("ply\nformat {format} 1.0\nelement vertex 1\n").into_bytes();
        for name in [
            "x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
            "opacity", "f_dc_0", "f_dc_1", "f_dc_2",
        ] {
            bytes.extend(format!("property float {name}\n").bytes());
        }
        bytes.extend(b"end_header\n");
        for value in [
            1.0f32,
            2.0,
            3.0,
            2.0f32.ln(),
            0.0,
            0.5f32.ln(),
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ] {
            bytes.extend(if little {
                value.to_le_bytes()
            } else {
                value.to_be_bytes()
            });
        }
        let cloud = load_gaussian_splats(&bytes, PlySplatOptions::default()).unwrap();
        assert_eq!(cloud.spherical_harmonics_degree(), Some(0));
        assert_eq!(cloud.splats()[0].color().a, 0.5);
        assert!((cloud.splats()[0].covariance().x_axis.x - 4.0).abs() < 1e-5);
        assert!(
            load_gaussian_splats(&bytes[..bytes.len() - 1], PlySplatOptions::default()).is_err()
        );
    }
    assert!(load_gaussian_splats(
        bytes,
        PlySplatOptions {
            max_splats: 0,
            ..Default::default()
        }
    )
    .is_err());
    let invalid = String::from_utf8(bytes.to_vec())
        .unwrap()
        .replace("255 -2 0 1", "255 NaN 0 1");
    assert!(load_gaussian_splats(invalid.as_bytes(), PlySplatOptions::default()).is_err());
}

#[test]
fn ply_harmonics_preserve_channel_major_layout() {
    let mut ply = String::from("ply\nformat ascii 1.0\nelement vertex 1\n");
    for name in ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"] {
        ply.push_str(&format!("property float {name}\n"));
    }
    for i in 0..9 {
        ply.push_str(&format!("property float f_rest_{i}\n"));
    }
    ply.push_str("end_header\n0 0 -4 0 0 0 1 0 0 0 0 0 0 0 0\n");
    let cloud = load_gaussian_splats(
        ply.as_bytes(),
        PlySplatOptions {
            color_space: SplatColorSpace::Linear,
            ..Default::default()
        },
    )
    .unwrap();
    let rgb = cloud.radiance(0, Vec3::Y);
    assert!((rgb.x - (0.5 - 0.48860252)).abs() < 1e-6);
    assert_eq!(rgb.y, 0.5);
    assert_eq!(rgb.z, 0.5);
    let invalid = ply.replace("property float f_rest_8", "property float f_rest_10");
    assert!(load_gaussian_splats(invalid.as_bytes(), PlySplatOptions::default()).is_err());
}

#[cfg(not(target_arch = "wasm32"))]
mod gpu {
    use super::*;
    use crate::camera::Camera3d;
    use crate::context::Context;
    use crate::event::WindowEvent;
    use crate::renderer::Renderer3d;
    use crate::resource::{RenderContext, RenderPhase};
    use crate::window::{Canvas, OffscreenSurface};
    use glamx::Pose3;
    struct Camera;
    impl Camera3d for Camera {
        fn handle_event(&mut self, _: &Canvas, _: &WindowEvent) {}
        fn render_layers(&self) -> u32 {
            1
        }
        fn eye(&self) -> Vec3 {
            Vec3::ZERO
        }
        fn view_transform(&self) -> Pose3 {
            Pose3::IDENTITY
        }
        fn transformation(&self) -> Mat4 {
            projection()
        }
        fn inverse_transformation(&self) -> Mat4 {
            projection().inverse()
        }
        fn clip_planes(&self) -> (f32, f32) {
            (0.1, 20.0)
        }
        fn update(&mut self, _: &Canvas) {}
        fn view_transform_pair(&self, _: usize) -> (Pose3, Mat4) {
            (Pose3::IDENTITY, projection())
        }
    }
    fn half(h: u16) -> f32 {
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let e = ((h >> 10) & 31) as i32;
        let m = (h & 1023) as f32;
        sign * if e == 0 {
            m * 2.0f32.powi(-24)
        } else {
            (1.0 + m / 1024.0) * 2.0f32.powi(e - 15)
        }
    }
    fn render(renderer: &mut GaussianSplatRenderer, depth: f32) -> Vec<[f32; 4]> {
        render_path(renderer, depth, false)
    }
    fn render_path(renderer: &mut GaussianSplatRenderer, depth: f32, gpu: bool) -> Vec<[f32; 4]> {
        render_camera_path(renderer, depth, gpu, &mut Camera)
    }
    fn render_camera_path(
        renderer: &mut GaussianSplatRenderer,
        depth: f32,
        gpu: bool,
        camera: &mut dyn Camera3d,
    ) -> Vec<[f32; 4]> {
        let ctxt = Context::get();
        let mut encoder = ctxt.create_command_encoder(None);
        let buffer = encode_color(renderer, depth, gpu, camera, &mut encoder);
        ctxt.submit([encoder.finish()]);
        read_color(&buffer)
    }
    fn encode_color(
        renderer: &mut GaussianSplatRenderer,
        depth: f32,
        gpu: bool,
        camera: &mut dyn Camera3d,
        encoder: &mut wgpu::CommandEncoder,
    ) -> wgpu::Buffer {
        renderer.set_gpu_preparation_enabled(gpu);
        let ctxt = Context::get();
        let make = |format| {
            ctxt.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 128,
                    height: 128,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let color = make(Context::render_format());
        let z = make(Context::depth_format());
        let cv = color.create_view(&Default::default());
        let zv = z.create_view(&Default::default());
        let context = RenderContext {
            surface_format: Context::render_format(),
            sample_count: 1,
            viewport_width: 128,
            viewport_height: 128,
            render_layers: camera.render_layers(),
            force_no_cull: false,
            shadow: None,
            phase: RenderPhase::Opaque,
        };
        if gpu {
            Renderer3d::prepare(renderer, 0, camera, encoder, &context);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &cv,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &zv,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(depth),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            renderer.render(0, camera, &mut pass, &context);
        }
        let buffer = ctxt.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 128 * 128 * 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(128 * 8),
                    rows_per_image: Some(128),
                },
            },
            wgpu::Extent3d {
                width: 128,
                height: 128,
                depth_or_array_layers: 1,
            },
        );
        buffer
    }
    fn read_color(buffer: &wgpu::Buffer) -> Vec<[f32; 4]> {
        let ctxt = Context::get();
        let (tx, rx) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        ctxt.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        rx.recv().unwrap().unwrap();
        let data = buffer.slice(..).get_mapped_range().unwrap();
        let pixels = data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|p| std::array::from_fn(|i| half(u16::from_le_bytes([p[i * 2], p[i * 2 + 1]]))))
            .collect();
        drop(data);
        buffer.unmap();
        pixels
    }
    fn coverage(renderer: &mut GaussianSplatRenderer) -> Vec<u8> {
        let ctxt = Context::get();
        let texture = ctxt.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 128,
                height: 128,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SPLAT_COVERAGE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut encoder = ctxt.create_command_encoder(None);
        renderer
            .render_coverage(
                &mut Camera,
                &mut encoder,
                &texture.create_view(&Default::default()),
                128,
                128,
            )
            .unwrap();
        let buffer = ctxt.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256 * 128,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(128),
                },
            },
            wgpu::Extent3d {
                width: 128,
                height: 128,
                depth_or_array_layers: 1,
            },
        );
        ctxt.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        ctxt.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        rx.recv().unwrap().unwrap();
        let data = buffer.slice(..).get_mapped_range().unwrap();
        let out = data
            .as_chunks::<256>()
            .0
            .iter()
            .flat_map(|row| row[..128].iter().copied())
            .collect();
        drop(data);
        buffer.unmap();
        out
    }
    #[derive(Clone, Copy)]
    struct ViewCamera {
        view: Pose3,
        projection: Mat4,
    }
    impl Camera3d for ViewCamera {
        fn handle_event(&mut self, _: &Canvas, _: &WindowEvent) {}
        fn render_layers(&self) -> u32 {
            1
        }
        fn eye(&self) -> Vec3 {
            self.view.inverse().translation
        }
        fn view_transform(&self) -> Pose3 {
            self.view
        }
        fn transformation(&self) -> Mat4 {
            self.projection * self.view.to_mat4()
        }
        fn inverse_transformation(&self) -> Mat4 {
            self.transformation().inverse()
        }
        fn clip_planes(&self) -> (f32, f32) {
            (0.1, 20.0)
        }
        fn update(&mut self, _: &Canvas) {}
        fn view_transform_pair(&self, _: usize) -> (Pose3, Mat4) {
            (self.view, self.projection)
        }
    }

    fn assert_images_close(reference: &[[f32; 4]], actual: &[[f32; 4]]) {
        assert_eq!(reference.len(), actual.len());
        let mut worst = 0.0_f32;
        for (expected, pixel) in reference.iter().zip(actual) {
            for (a, b) in expected.iter().zip(pixel) {
                assert!(b.is_finite(), "nonfinite GPU color");
                worst = worst.max((a - b).abs());
            }
        }
        // Half-float rendering, shader arithmetic, and Gaussian edge cutoffs.
        assert!(worst <= 0.006, "CPU/GPU image difference: {}", worst);
    }

    fn gpu_preparation_parity() {
        let mut scene = GaussianSplatScene::default();
        for degree in 0..=3_u8 {
            let mut cloud = GaussianSplatCloud::new(vec![GaussianSplat::from_scale_rotation(
                Vec3::new(0.15, -0.1, -4.0),
                Vec3::new(0.35, 0.18, 0.12),
                Quat::from_rotation_z(0.4),
                Color::new(1.0, 1.0, 1.0, 0.65),
            )
            .unwrap()]);
            let count = (degree as usize + 1).pow(2);
            let coefficients = (0..count)
                .map(|i| {
                    if i == 0 {
                        Vec3::new(0.4, 0.3, 0.2)
                    } else {
                        Vec3::new(
                            (i as f32 * 1.1).sin() * 0.08,
                            (i as f32 * 0.7).cos() * 0.11,
                            (i as f32 + 1.0).sin() * 0.07,
                        )
                    }
                })
                .collect();
            cloud.set_spherical_harmonics(degree, coefficients).unwrap();
            cloud.set_color_space(if degree % 2 == 0 {
                SplatColorSpace::Linear
            } else {
                SplatColorSpace::Srgb
            });
            let index = scene.add(Arc::new(cloud));
            scene.instances[index]
                .set_transform(
                    Mat4::from_translation(Vec3::new(-1.5 + degree as f32, 0.4, 0.0))
                        * Mat4::from_rotation_z(degree as f32 * 0.1)
                        * Mat4::from_scale(Vec3::new(1.0 + degree as f32 * 0.1, 0.8, 1.0)),
                )
                .unwrap();
        }
        // Equal depths in separate instances make stable global ordering visible.
        for color in [
            Color::new(1.0, 0.0, 0.0, 0.7),
            Color::new(0.0, 0.0, 1.0, 0.7),
        ] {
            scene.add(Arc::new(GaussianSplatCloud::new(vec![splat(
                Vec3::new(0.0, -0.6, -3.0),
                Vec3::splat(0.45),
                color,
            )])));
        }
        // Kept because its ellipse overlaps, despite its offscreen mean.
        scene.add(Arc::new(GaussianSplatCloud::new(vec![splat(
            Vec3::new(4.4, 0.0, -4.0),
            Vec3::new(1.0, 0.3, 0.1),
            WHITE,
        )])));
        for (mean, alpha) in [
            (Vec3::new(0.0, 0.0, 1.0), 1.0),
            (Vec3::new(0.0, 0.0, -30.0), 1.0),
            (Vec3::new(0.0, 0.0, -2.0), 0.001),
        ] {
            scene.add(Arc::new(GaussianSplatCloud::new(vec![splat(
                mean,
                Vec3::ONE,
                Color::new(0.0, 1.0, 0.0, alpha),
            )])));
        }
        let hidden = scene.add(Arc::new(GaussianSplatCloud::new(vec![splat(
            Vec3::new(0.0, 0.0, -2.0),
            Vec3::ONE,
            WHITE,
        )])));
        scene.instances[hidden].visible = false;
        let layer_hidden = scene.add(scene.instances[hidden].cloud.clone());
        scene.instances[layer_hidden].render_layers = 2;
        let mut cpu = GaussianSplatRenderer::new(GaussianSplatScene {
            instances: scene.instances.clone(),
            ..Default::default()
        });
        cpu.set_gpu_preparation_enabled(false);
        let mut gpu = GaussianSplatRenderer::new(scene);
        let reference = render(&mut cpu, 1.0);
        let actual = render_path(&mut gpu, 1.0, true);
        assert_images_close(&reference, &actual);
        assert!(
            actual[64 * 128 + 126][3] > 0.5,
            "offscreen overlapping ellipse was culled"
        );
        assert!(
            gpu.stats().gpu_preparation,
            "test must exercise GPU preparation"
        );
        assert!(gpu.stats().uploaded_bytes > 0);

        let mut off_axis = projection();
        off_axis.z_axis.x += 0.08;
        let mut moved = ViewCamera {
            view: Pose3::from_parts(Vec3::new(0.35, -0.1, 0.0), Quat::from_rotation_y(0.1)),
            projection: off_axis,
        };
        let shifted_reference = render_camera_path(&mut cpu, 1.0, false, &mut moved);
        let shifted_actual = render_camera_path(&mut gpu, 1.0, true, &mut moved);
        assert_images_close(&shifted_reference, &shifted_actual);
        assert_eq!(
            gpu.stats().uploaded_bytes,
            0,
            "camera motion must reuse resident assets"
        );
        assert!(render_path(&mut gpu, 0.1, true).iter().all(|p| p[3] == 0.0));

        for renderer in [&mut cpu, &mut gpu] {
            renderer
                .set_settings(GaussianSplatSettings {
                    sigma_extent: 2.4,
                    minimum_variance: 0.7,
                    opacity_threshold: 0.02,
                })
                .unwrap();
        }
        let reference = render(&mut cpu, 1.0);
        assert_images_close(&reference, &render_path(&mut gpu, 1.0, true));
        assert_eq!(
            gpu.stats().uploaded_bytes,
            0,
            "settings changes must reuse resident assets"
        );
        let cpu_mask = coverage(&mut cpu);
        let gpu_mask = coverage(&mut gpu);
        assert!(cpu_mask
            .iter()
            .zip(gpu_mask)
            .all(|(a, b)| (*a as i16 - b as i16).abs() <= 2));

        // Both views are encoded before submission; later compute writes must
        // not overwrite the first already-recorded draw's inputs or uniforms.
        let second_reference = render_camera_path(&mut cpu, 1.0, false, &mut moved);
        assert_ne!(reference, second_reference);
        let ctxt = Context::get();
        let mut encoder = ctxt.create_command_encoder(None);
        let first = encode_color(&mut gpu, 1.0, true, &mut Camera, &mut encoder);
        let second = encode_color(&mut gpu, 1.0, true, &mut moved, &mut encoder);
        ctxt.submit([encoder.finish()]);
        assert_images_close(&reference, &read_color(&first));
        assert_images_close(&second_reference, &read_color(&second));

        let retained_bytes = gpu.stats().resident_gpu_bytes;
        assert!(retained_bytes > 0);
        for instance in &mut gpu.scene.instances {
            instance.visible = false;
        }
        assert!(render_path(&mut gpu, 1.0, true)
            .iter()
            .all(|p| *p == [0.0; 4]));
        assert!(coverage(&mut gpu).iter().all(|a| *a == 0));
        assert_eq!(gpu.stats().resident_gpu_bytes, retained_bytes);
        gpu.scene.instances.clear();
        assert!(render_path(&mut gpu, 1.0, true)
            .iter()
            .all(|p| *p == [0.0; 4]));
        assert!(
            gpu.stats().resident_gpu_bytes > 0,
            "workspace remains reusable"
        );
        assert!(
            gpu.stats().resident_gpu_bytes < retained_bytes,
            "removed assets are released"
        );
    }

    fn cache_and_chunk_regressions() {
        let mut scene = GaussianSplatScene::default();
        for values in [
            [
                (-2.0, Color::new(1.0, 0.0, 0.0, 0.4)),
                (-4.0, Color::new(0.0, 1.0, 0.0, 0.3)),
            ],
            [
                (-2.0, Color::new(0.0, 0.0, 1.0, 0.5)),
                (-6.0, Color::new(1.0, 1.0, 0.0, 0.25)),
            ],
        ] {
            scene.add(Arc::new(GaussianSplatCloud::new(
                values
                    .map(|(z, color)| splat(Vec3::new(0.0, 0.0, z), Vec3::splat(0.5), color))
                    .to_vec(),
            )));
        }
        let mut renderer = GaussianSplatRenderer::new(scene);
        renderer.set_gpu_preparation_enabled(false);
        let reference = render(&mut renderer, 1.0);
        assert!(!renderer.stats().cache_hit);
        assert_eq!(renderer.stats().gpu_chunks, 1);
        assert_eq!(renderer.stats().uploaded_bytes, 4 * 80);
        assert_eq!(reference, render(&mut renderer, 1.0));
        assert!(renderer.stats().cache_hit);
        assert_eq!(renderer.stats().uploaded_bytes, 0);
        assert_eq!(renderer.stats().prepare_ms, 0.0);
        assert_eq!(renderer.stats().upload_ms, 0.0);
        coverage(&mut renderer);
        assert!(
            renderer.stats().cache_hit,
            "coverage shares the exact color view"
        );
        renderer.set_chunk_capacity_for_test(1);
        assert_eq!(
            reference,
            render(&mut renderer, 1.0),
            "chunk boundaries cannot change global order or equal-depth ties"
        );
        assert_eq!(renderer.stats().gpu_chunks, 4);
        assert_eq!(renderer.stats().resident_gpu_bytes, 4 * 80);

        // Every exact-key dimension invalidates. Repeating that state then hits.
        fn check(
            renderer: &mut GaussianSplatRenderer,
            view: Mat4,
            proj: Mat4,
            layers: u32,
            width: u32,
            height: u32,
        ) {
            let old = renderer.upload(view, proj, layers, width, height);
            assert!(!renderer.stats().cache_hit);
            let same = renderer.upload(view, proj, layers, width, height);
            assert!(renderer.stats().cache_hit);
            assert!(Arc::ptr_eq(&old, &same));
        }
        let shifted = Mat4::from_translation(Vec3::new(0.1, 0.0, 0.0));
        check(&mut renderer, shifted, projection(), 1, 128, 128);
        let off_axis = Mat4::from_cols_array(&{
            let mut values = projection().to_cols_array();
            values[8] += 0.05;
            values
        });
        check(&mut renderer, shifted, off_axis, 1, 128, 128);
        check(&mut renderer, shifted, off_axis, 2, 128, 128);
        check(&mut renderer, shifted, off_axis, 2, 64, 128);
        check(&mut renderer, shifted, off_axis, 2, 64, 64);
        renderer.scene.instances[0]
            .set_transform(Mat4::from_scale(Vec3::new(1.1, 1.0, 1.0)))
            .unwrap();
        check(&mut renderer, shifted, off_axis, 2, 64, 64);
        renderer.scene.instances[0].visible = false;
        check(&mut renderer, shifted, off_axis, 2, 64, 64);
        renderer.scene.instances[0].render_layers = 4;
        check(&mut renderer, shifted, off_axis, 2, 64, 64);
        renderer.scene.instances.swap(0, 1);
        check(&mut renderer, shifted, off_axis, 2, 64, 64);
        renderer
            .set_settings(GaussianSplatSettings {
                sigma_extent: 2.5,
                ..renderer.settings()
            })
            .unwrap();
        check(&mut renderer, shifted, off_axis, 2, 64, 64);
        renderer
            .set_settings(GaussianSplatSettings {
                minimum_variance: 0.5,
                ..renderer.settings()
            })
            .unwrap();
        check(&mut renderer, shifted, off_axis, 2, 64, 64);
        renderer
            .set_settings(GaussianSplatSettings {
                opacity_threshold: 0.01,
                ..renderer.settings()
            })
            .unwrap();
        check(&mut renderer, shifted, off_axis, 2, 64, 64);
        // Cache-held Arc prevents in-place mutation of its immutable snapshot.
        // Arc::make_mut must fork identity; the next render detects it exactly.
        assert!(Arc::get_mut(&mut renderer.scene.instances[0].cloud).is_none());
        Arc::make_mut(&mut renderer.scene.instances[0].cloud)
            .set_color_space(SplatColorSpace::Srgb);
        check(&mut renderer, shifted, off_axis, 2, 64, 64);
        let replacement = Arc::new(GaussianSplatCloud::new(vec![splat(
            Vec3::new(0.0, 0.0, -3.0),
            Vec3::ONE,
            WHITE,
        )]));
        renderer.scene.add(replacement);
        check(&mut renderer, shifted, off_axis, 2, 64, 64);
        renderer.scene.instances.pop();
        check(&mut renderer, shifted, off_axis, 2, 64, 64);
        renderer.clear_cache();
        assert!(Arc::get_mut(&mut renderer.scene.instances[0].cloud).is_some());
        check(&mut renderer, shifted, off_axis, 2, 64, 64);
        renderer.scene.instances.clear();
        check(&mut renderer, shifted, off_axis, 2, 64, 64);
        assert_eq!(renderer.stats().submitted_splats, 0);
        assert_eq!(renderer.stats().gpu_chunks, 0);
    }
    #[test]
    fn gaussian_covariance_compositing_and_occlusion() {
        crate::pollster::block_on(async {
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            if instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .is_err()
            {
                eprintln!("Gaussian GPU regression skipped: no adapter");
                return;
            }
            let _surface = OffscreenSurface::new(128, 128).await;
            cache_and_chunk_regressions();
            gpu_preparation_parity();
            let mut scene = GaussianSplatScene::default();
            scene.add(Arc::new(GaussianSplatCloud::new(vec![splat(
                Vec3::new(0.0, 0.0, -4.0),
                Vec3::new(0.4, 0.1, 0.1),
                WHITE,
            )])));
            let mut renderer = GaussianSplatRenderer::new(scene);
            renderer
                .set_settings(GaussianSplatSettings {
                    minimum_variance: 0.0,
                    opacity_threshold: 0.0,
                    ..Default::default()
                })
                .unwrap();
            let pixels = render(&mut renderer, 1.0);
            for (x, y) in [(64, 64), (70, 64), (64, 66)] {
                let dx = (x as f32 + 0.5 - 64.0) / 6.4;
                let dy = (y as f32 + 0.5 - 64.0) / 1.6;
                let expected = (-0.5 * (dx * dx + dy * dy)).exp();
                assert!(
                    (pixels[y * 128 + x][0] - expected).abs() < 0.003,
                    "{x},{y}: {:?} vs {expected}",
                    pixels[y * 128 + x]
                );
            }
            assert_eq!(pixels[0], [0.0; 4]);
            // Near-eye depth variance of a far-offscreen mean must not expand
            // its linearized ellipse over the entire image. Keep the center
            // projection unchanged and stabilize only the derivative location.
            renderer
                .scene
                .add(Arc::new(GaussianSplatCloud::new(vec![splat(
                    Vec3::new(100.0, 40.0, -0.11),
                    Vec3::new(0.1, 0.1, 0.2),
                    Color::new(0.0, 1.0, 0.0, 1.0),
                )])));
            assert_eq!(pixels, render(&mut renderer, 1.0));
            renderer.scene.instances.pop();
            // Centers just outside the viewport still contribute their valid
            // overlapping support; this is not a center-frustum rejection.
            renderer
                .scene
                .add(Arc::new(GaussianSplatCloud::new(vec![splat(
                    Vec3::new(4.4, 0.0, -4.0),
                    Vec3::new(1.0, 0.3, 0.1),
                    WHITE,
                )])));
            assert!(render(&mut renderer, 1.0)[64 * 128 + 126][3] > 0.5);
            renderer.scene.instances.pop();
            assert!(render(&mut renderer, 0.1).iter().all(|p| p[3] == 0.0));
            renderer.scene.instances[0]
                .set_transform(Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2))
                .unwrap();
            let pixels = render(&mut renderer, 1.0);
            assert!(pixels[70 * 128 + 64][0] > pixels[64 * 128 + 70][0]);
            // Off-axis depth variance contributes to the projected horizontal
            // footprint through the perspective Jacobian's z derivative.
            renderer.scene.instances.clear();
            renderer
                .scene
                .add(Arc::new(GaussianSplatCloud::new(vec![splat(
                    Vec3::new(1.0, 0.0, -4.0),
                    Vec3::new(0.1, 0.1, 1.0),
                    WHITE,
                )])));
            let pixels = render(&mut renderer, 1.0);
            let expected = (-0.5f32 * (4.5 * 4.5 / 18.56 + 0.5 * 0.5 / 2.56)).exp();
            assert!((pixels[64 * 128 + 84][0] - expected).abs() < 0.003);
            renderer.scene.instances.clear();
            for (z, color) in [
                (-2.0, Color::new(1.0, 0.0, 0.0, 0.5)),
                (-4.0, Color::new(0.0, 0.0, 1.0, 0.5)),
            ] {
                renderer
                    .scene
                    .add(Arc::new(GaussianSplatCloud::new(vec![splat(
                        Vec3::new(0.0, 0.0, z),
                        Vec3::splat(1.0),
                        color,
                    )])));
            }
            let pixels = render(&mut renderer, 1.0);
            let center = pixels[64 * 128 + 64];
            assert!((center[0] - 0.5).abs() < 0.003);
            assert!((center[2] - 0.25).abs() < 0.003);
            assert!((center[3] - 0.75).abs() < 0.003);
            let mask = coverage(&mut renderer);
            assert!((mask[64 * 128 + 64] as i32 - 191).abs() <= 1);
            assert!(mask[0] <= 3); // the large near Gaussian still reaches this corner.
            for instance in &mut renderer.scene.instances {
                instance.visible = false;
            }
            assert!(coverage(&mut renderer).iter().all(|x| *x == 0));
            for instance in &mut renderer.scene.instances {
                instance.visible = true;
            }

        });
    }
}
