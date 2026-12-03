//! Gaussian splats with a built-in scene and an optional PLY file picker.
//!
//! cargo run --release --example gaussian_splats --features egui
//! cargo run --release --example gaussian_splats -- --snapshot /tmp/splats.png
//!
//! Open a standard 3DGS or xyz/RGB PLY with the egui panel. File selection works
//! on desktop and WebGPU browsers; files are read locally, without uploading.

use kiss3d::loader::ply_splats::{load_gaussian_splats, PlySplatOptions};
use kiss3d::post_processing::Tonemap;
use kiss3d::prelude::*;
use kiss3d::window::NumSamples;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

fn ceramic_ply() -> Vec<u8> {
    use std::fmt::Write;
    let mut rows = String::new();
    let mut count = 0;
    for lat in 1..60 {
        let theta = PI * lat as f32 / 60.0;
        for lon in 0..120 {
            let phi = TAU * lon as f32 / 120.0;
            let n = Vec3::new(
                theta.sin() * phi.cos(),
                theta.cos(),
                theta.sin() * phi.sin(),
            );
            let q = Quat::from_rotation_arc(Vec3::Z, n);
            let stripe = ((phi * 8.0 + theta * 5.0).sin() * 0.5 + 0.5).powf(0.4);
            let light = 0.38 + 0.62 * n.dot(Vec3::new(-0.4, 0.7, 0.6).normalize()).max(0.0);
            let base =
                Vec3::new(0.1, 0.65, 0.72).lerp(Vec3::new(0.9, 0.8, 0.51), stripe * 0.78) * light;
            let dc = (base - Vec3::splat(0.5)) / 0.2820948;
            writeln!(
                rows,
                "{} {} {} {} {} {} {} {} {} {} 2.4 {} {} {}",
                n.x,
                n.y,
                n.z,
                0.042f32.ln(),
                0.024f32.ln(),
                0.009f32.ln(),
                q.w,
                q.x,
                q.y,
                q.z,
                dc.x,
                dc.y,
                dc.z
            )
            .unwrap();
            count += 1;
        }
    }
    let mut header=format!("ply\nformat ascii 1.0\ncomment Procedural kiss3d ceramic appearance\nelement vertex {count}\n");
    for name in [
        "x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
        "opacity", "f_dc_0", "f_dc_1", "f_dc_2",
    ] {
        writeln!(header, "property float {name}").unwrap();
    }
    header.push_str("end_header\n");
    header.push_str(&rows);
    header.into_bytes()
}
struct Lab {
    scene: SceneNode3d,
    splats: GaussianSplatRenderer,
}
fn lab() -> Lab {
    let cloud = Arc::new(load_gaussian_splats(&ceramic_ply(), PlySplatOptions::default()).unwrap());
    let mut appearance = GaussianSplatScene::default();
    appearance.add(cloud);
    appearance.instances[0].render_layers = 1;
    let mut halo = Vec::new();
    for ring in 0..3 {
        for i in 0..320 {
            let a = TAU * i as f32 / 320.0;
            let r = 1.55 + 0.11 * ring as f32;
            let p = Vec3::new(
                r * a.cos(),
                0.22 * (a * 3.0 + ring as f32).sin(),
                r * a.sin(),
            );
            let q = Quat::from_rotation_y(-a);
            halo.push(
                GaussianSplat::from_scale_rotation(
                    p,
                    Vec3::new(0.025, 0.025, 0.09),
                    q,
                    Color::new(0.9, 0.24 + ring as f32 * 0.12, 0.06, 0.65),
                )
                .unwrap(),
            );
        }
    }
    appearance.add(Arc::new(GaussianSplatCloud::new(halo)));
    appearance.instances[1].render_layers = 1;
    let mut scene = SceneNode3d::empty();
    scene.add_light(Light::directional(Vec3::new(-0.4, -1.0, -0.3)).with_intensity(3.0));
    let _floor = scene
        .add_cube(8.0, 0.1, 6.0)
        .set_position(Vec3::new(0.0, -0.1, 0.0))
        .set_color(Color::new(0.07, 0.1, 0.15, 1.0))
        .set_roughness(0.6);
    let _podium = scene
        .add_cylinder(1.25, 0.25)
        .set_position(Vec3::new(0.0, 0.075, 0.0))
        .set_color(Color::new(0.16, 0.21, 0.28, 1.0))
        .set_roughness(0.3);
    let mut out = Lab {
        scene,
        splats: GaussianSplatRenderer::new(appearance),
    };
    out.animate(0.4, 1.25);
    out
}
impl Lab {
    fn animate(&mut self, time: f32, stretch: f32) {
        let q = Quat::from_rotation_y(time * 0.25);
        let p = Vec3::new(0.0, 1.52, 0.0);
        let scale = Vec3::new(1.0, stretch, 1.0);
        self.splats.scene.instances[0]
            .set_transform(glamx::Mat4::from_scale_rotation_translation(scale, q, p))
            .unwrap();
        self.splats.scene.instances[1]
            .set_transform(glamx::Mat4::from_rotation_translation(
                Quat::from_rotation_z(0.25) * Quat::from_rotation_y(-time * 0.15),
                p,
            ))
            .unwrap();
    }
}

fn camera() -> OrbitCamera3d {
    OrbitCamera3d::new(Vec3::new(4.2, 3.1, 6.1), Vec3::new(0.0, 1.1, 0.0))
}

fn configure(window: &mut Window, imported: bool) {
    window.set_samples(NumSamples::One);
    window.set_tonemap(if imported {
        Tonemap::None
    } else {
        Tonemap::default()
    });
    window.set_exposure(1.0);
    window.set_shadows_enabled(!imported);
    window.set_background_color(Color::new(0.025, 0.035, 0.055, 1.0));
    window.set_ambient(0.25);
}

// Ignore sparse outliers only when framing the view, never when rendering.
#[cfg(feature = "egui")]
fn fit_camera(cloud: &GaussianSplatCloud, up: Vec3, aspect: f32) -> OrbitCamera3d {
    let mut axes = [Vec::new(), Vec::new(), Vec::new()];
    let stride = (cloud.len() / 30_000).max(1);
    for splat in cloud.splats().iter().step_by(stride) {
        for (axis, coordinate) in axes.iter_mut().zip(splat.mean().to_array()) {
            axis.push(coordinate);
        }
    }
    let mut low = Vec3::ZERO;
    let mut high = Vec3::ZERO;
    for (i, values) in axes.iter_mut().enumerate() {
        values.sort_unstable_by(f32::total_cmp);
        low[i] = values[values.len() / 50];
        high[i] = values[(values.len() - 1) * 49 / 50];
    }
    let center = low * 0.5 + high * 0.5;
    let radius = ((high - low).length() * 0.5).max(0.01);
    let fov = 45.0_f32.to_radians();
    let half_fov = (fov * 0.5).min(((fov * 0.5).tan() * aspect).atan());
    let distance = radius / half_fov.sin();
    let forward = if up.z.abs() < 0.9 { Vec3::Z } else { -Vec3::Y };
    let eye = center + (forward + up.cross(forward) * 0.35 + up * 0.2).normalize() * distance;
    let mut camera = OrbitCamera3d::new_with_frustum(
        fov,
        (radius * 0.0005).max(0.0001),
        (distance + radius) * 500.0,
        eye,
        center,
    );
    camera.set_up_axis(up);
    camera
}

#[cfg(all(feature = "egui", not(any(target_os = "ios", target_os = "android"))))]
async fn open_cloud() -> Option<Result<(String, GaussianSplatCloud), String>> {
    let file = rfd::AsyncFileDialog::new()
        .set_title("Open Gaussian splats")
        .add_filter("Gaussian splats (PLY)", &["ply"])
        .pick_file()
        .await?;
    #[cfg(not(target_arch = "wasm32"))]
    let bytes = match std::fs::read(file.path()) {
        Ok(bytes) => bytes,
        Err(error) => return Some(Err(error.to_string())),
    };
    #[cfg(target_arch = "wasm32")]
    let bytes = file.read().await;
    Some(
        load_gaussian_splats(
            &bytes,
            PlySplatOptions {
                // Allow larger research scenes such as the 6.1M-splat Bicycle.
                max_splats: 10_000_000,
                ..PlySplatOptions::default()
            },
        )
        .map_err(|error| error.to_string())
        .and_then(|cloud| {
            if cloud.is_empty() {
                Err("The PLY file contains no splats.".into())
            } else {
                Ok((file.file_name(), cloud))
            }
        }),
    )
}

// Average frame periods, rather than averaging their reciprocal FPS values.
// This measures interactive frame cadence, including UI and presentation pacing.
#[cfg(feature = "egui")]
#[derive(Default)]
struct FrameRate {
    seconds: f64,
    frames: u32,
    average_seconds: Option<f64>,
    skip_next: bool,
}

#[cfg(feature = "egui")]
impl FrameRate {
    fn record(&mut self, period: std::time::Duration) {
        if self.skip_next {
            self.skip_next = false;
            return;
        }
        let seconds = period.as_secs_f64();
        if seconds == 0.0 {
            return;
        }
        self.seconds += seconds;
        self.frames += 1;
        if self.seconds >= 0.5 {
            self.average_seconds = Some(self.seconds / self.frames as f64);
            self.seconds = 0.0;
            self.frames = 0;
        }
    }

    fn reset(&mut self) {
        // The next render-to-render period can include file selection/loading
        // or a backend change. Start a fresh window after that transition.
        *self = Self {
            skip_next: true,
            ..Default::default()
        };
    }
}

#[kiss3d::main]
async fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let args: Vec<_> = std::env::args().collect();
        if let Some(i) = args.iter().position(|s| s == "--snapshot") {
            let path = args
                .get(i + 1)
                .map(String::as_str)
                .unwrap_or("gaussian_splats.png");
            let mut surface = OffscreenSurface::new(1280, 800).await;
            configure(surface.window_mut(), false);
            let mut lab = lab();
            surface
                .window_mut()
                .render(
                    Some(&mut lab.scene),
                    None,
                    Some(&mut camera()),
                    None,
                    Some(&mut lab.splats),
                    None,
                )
                .await;
            surface
                .snap_image()
                .save(path)
                .expect("save Gaussian snapshot");
            return;
        }
    }
    let mut window = Window::new_with_size("Gaussian splats", 1280, 800).await;
    configure(&mut window, false);
    let mut lab = lab();
    let mut camera = camera();
    let mut time = 0.4;
    #[allow(unused_mut)]
    let mut paused = false;
    #[allow(unused_mut)]
    let mut stretch = 1.25;
    #[allow(unused_mut)]
    let mut imported = false;
    #[cfg(feature = "egui")]
    let mut gpu = true;
    #[cfg(feature = "egui")]
    let mut frame_rate = FrameRate::default();
    #[cfg(feature = "egui")]
    let mut name = String::from("Built-in ceramic and halo");
    #[cfg(feature = "egui")]
    let mut error: Option<String> = None;
    #[cfg(feature = "egui")]
    let mut up = 0;
    #[cfg(feature = "egui")]
    let axes = [
        ("+Y", Vec3::Y),
        ("-Y", -Vec3::Y),
        ("+Z", Vec3::Z),
        ("-Z", -Vec3::Z),
        ("+X", Vec3::X),
        ("-X", -Vec3::X),
    ];
    loop {
        #[cfg(feature = "egui")]
        {
            let has_frame = window.render_timings().is_some();
            if let Some(timings) = window.render_timings() {
                frame_rate.record(timings.frame_wall);
            }
            let mut open = false;
            let mut builtin = false;
            let mut fit = false;
            window.draw_ui(|ctx| {
                ctx.set_visuals(egui::Visuals::dark());
                egui::Window::new("GAUSSIAN SPLATS")
                    .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-16.0, 16.0))
                    .default_width(310.0)
                    .show(ctx, |ui| {
                        ui.colored_label(egui::Color32::from_rgb(96, 222, 210), &name);
                        ui.horizontal(|ui| {
                            open = ui
                                .add_enabled(
                                    !cfg!(any(target_os = "ios", target_os = "android")),
                                    egui::Button::new("Open PLY…"),
                                )
                                .clicked();
                            builtin = ui.button("Built-in scene").clicked();
                        });
                        if let Some(error) = &error {
                            ui.colored_label(egui::Color32::LIGHT_RED, error);
                        }
                        ui.separator();
                        if imported {
                            let before = up;
                            egui::ComboBox::from_label("Up axis")
                                .selected_text(axes[up].0)
                                .show_ui(ui, |ui| {
                                    for (index, (label, _)) in axes.iter().enumerate() {
                                        ui.selectable_value(&mut up, index, *label);
                                    }
                                });
                            fit = ui.button("Fit scene").clicked() || up != before;
                        } else {
                            ui.checkbox(&mut paused, "Pause animation");
                            ui.add(
                                egui::Slider::new(&mut stretch, 0.7..=1.6)
                                    .text("Covariance stretch"),
                            );
                        }
                        if ui
                            .checkbox(&mut gpu, "GPU preparation and sorting")
                            .on_hover_text("Recommended for large scenes and moving cameras. Turn off to compare the CPU reference path; unchanged CPU views reuse cached preparation. Unsupported devices fall back automatically.")
                            .changed()
                        {
                            lab.splats.set_gpu_preparation_enabled(gpu);
                            frame_rate.reset();
                        }
                        let count: usize = lab
                            .splats
                            .scene
                            .instances
                            .iter()
                            .map(|instance| instance.cloud.len())
                            .sum();
                        ui.label(format!("{count} splats"));
                        ui.separator();
                        if let Some(seconds) = frame_rate.average_seconds {
                            ui.label(egui::RichText::new(format!(
                                "{:.1} FPS · {:.2} ms/frame", 1.0 / seconds, seconds * 1000.0,
                            )).strong()).on_hover_text(
                                "Frame cadence averaged over about 0.5 seconds, including UI and presentation pacing. This is not isolated GPU execution time.",
                            );
                        } else {
                            ui.label("FPS / frame time: measuring…");
                        }
                        if has_frame {
                            let stats = lab.splats.stats();
                            let backend = if stats.gpu_preparation {
                                "GPU compute"
                            } else if gpu {
                                "CPU fallback"
                            } else {
                                "CPU reference"
                            };
                            ui.small(format!("Last frame: {backend}{}",
                                if stats.cache_hit { " (cached view)" } else { "" }));
                            ui.small(format!("CPU prepare: {:.3} ms · upload setup: {:.3} ms",
                                stats.prepare_ms, stats.upload_ms))
                                .on_hover_text("Host-side preparation/command encoding and upload setup, not GPU compute or transfer duration.");
                        }
                        ui.small("Drag to orbit · right-drag to pan · scroll to zoom");
                    });
            });
            if builtin {
                frame_rate.reset();
                lab = self::lab();
                lab.splats.set_gpu_preparation_enabled(gpu);
                camera = self::camera();
                imported = false;
                name = "Built-in ceramic and halo".into();
                error = None;
                configure(&mut window, false);
            }
            #[cfg(not(any(target_os = "ios", target_os = "android")))]
            if open {
                match open_cloud().await {
                    Some(Ok((filename, cloud))) => {
                        camera = fit_camera(
                            &cloud,
                            axes[up].1,
                            window.width() as f32 / window.height().max(1) as f32,
                        );
                        let mut scene = GaussianSplatScene::default();
                        scene.add(Arc::new(cloud));
                        lab = Lab {
                            scene: SceneNode3d::empty(),
                            splats: GaussianSplatRenderer::new(scene),
                        };
                        lab.splats.set_gpu_preparation_enabled(gpu);
                        imported = true;
                        name = filename;
                        error = None;
                        configure(&mut window, true);
                    }
                    Some(Err(message)) => error = Some(message),
                    None => {} // Cancellation preserves the current scene.
                }
                frame_rate.reset();
            }
            if fit && imported {
                camera = fit_camera(
                    &lab.splats.scene.instances[0].cloud,
                    axes[up].1,
                    window.width() as f32 / window.height().max(1) as f32,
                );
            }
        }
        if !imported {
            if !paused {
                time += 1.0 / 60.0;
            }
            lab.animate(time, stretch);
        }
        if !window
            .render(
                Some(&mut lab.scene),
                None,
                Some(&mut camera),
                None,
                Some(&mut lab.splats),
                None,
            )
            .await
        {
            break;
        }
    }
}
