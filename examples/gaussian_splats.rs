//! Anisotropic Gaussian splats, on native and WebGPU.
//!
//! cargo run --release --example gaussian_splats --features egui
//! cargo run --release --example gaussian_splats -- --snapshot /tmp/splats.png
//! python3 examples/download_splat_scenes.py flowers fountain
//! cargo run --release --example gaussian_splats --features egui -- --scene flowers
//! WebGPU: ?ply=/path/to/scene.ply (same-origin or CORS).
//!
//! The procedural ceramic globe uses the in-memory 3DGS PLY loader. Its halo
//! demonstrates a second anisotropic cloud and globally sorted instances.

use kiss3d::loader::ply_splats::{load_gaussian_splats, PlySplatOptions};
use kiss3d::prelude::*;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;
#[path = "support/gaussian_scene_viewer.rs"]
mod scene_viewer;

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

fn configure(window: &mut Window) {
    window.set_background_color(Color::new(0.025, 0.035, 0.055, 1.0));
    window.set_ambient(0.25);
}

#[kiss3d::main]
async fn main() {
    match scene_viewer::run_if_requested().await {
        Ok(true) => return,
        Ok(false) => {}
        Err(error) => {
            eprintln!("Gaussian scene: {error}");
            #[cfg(target_arch = "wasm32")]
            {
                if let Some(document) = web_sys::window().and_then(|window| window.document()) {
                    if let Some(message) = document.get_element_by_id("message") {
                        message.set_text_content(Some(&format!("Gaussian scene: {error}")));
                    }
                }
                web_sys::console::error_1(&error.into());
                return;
            }
            #[cfg(not(target_arch = "wasm32"))]
            std::process::exit(1);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let args: Vec<_> = std::env::args().collect();
        if let Some(i) = args.iter().position(|s| s == "--snapshot") {
            let path = args
                .get(i + 1)
                .map(String::as_str)
                .unwrap_or("gaussian_splats.png");
            let mut surface = OffscreenSurface::new(1280, 800).await;
            configure(surface.window_mut());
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
    let mut window = Window::new_with_size("Gaussian fields", 1280, 800).await;
    configure(&mut window);
    let mut lab = lab();
    let mut camera = camera();
    let mut time = 0.4;
    #[allow(unused_mut)]
    let mut paused = false;
    #[allow(unused_mut)]
    let mut stretch = 1.25;
    #[cfg(feature = "egui")]
    let mut gpu = true;
    loop {
        #[cfg(feature = "egui")]
        window.draw_ui(|ctx| {
            ctx.set_visuals(egui::Visuals::dark());
            egui::Window::new("GAUSSIAN FIELDS")
                .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-16.0, 16.0))
                .default_width(310.0)
                .show(ctx, |ui| {
                    ui.colored_label(
                        egui::Color32::from_rgb(96, 222, 210),
                        "Anisotropic ceramic + particle halo",
                    );
                    ui.label("In-memory 3DGS PLY · spherical harmonics");
                    ui.checkbox(&mut paused, "Pause animation");
                    ui.add(egui::Slider::new(&mut stretch, 0.7..=1.6).text("Covariance stretch"));
                    if ui
                        .checkbox(&mut gpu, "GPU preparation and sorting")
                        .changed()
                    {
                        lab.splats.set_gpu_preparation_enabled(gpu);
                    }
                    let stats = lab.splats.stats();
                    ui.label(format!(
                        "{} input splats · {:.2} ms host preparation",
                        stats.submitted_splats, stats.prepare_ms
                    ));
                    ui.small("Drag to orbit · right-drag to pan · scroll to zoom");
                    ui.small(
                        "Appearance only: splats do not supply metric surfaces or cast shadows.",
                    );
                });
        });
        if !paused {
            time += 1.0 / 60.0;
        }
        lab.animate(time, stretch);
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
