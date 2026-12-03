//! Screen-space ambient occlusion: contact shading and grazing-angle flat surfaces.
//!
//! Run: `cargo run --features egui --example ssao`.
//! Use the panel to toggle SSAO, tune its settings, choose a scene, or animate and
//! reset the camera. Drag/scroll outside the panel to orbit/zoom.
//!
//! The flat views reproduce the position-derived-normal banding regression. With
//! G-buffer normals they stay smooth while SSAO still shades real contact edges.
//! SSAO off is a lighting reference, not the old SSAO implementation.
//!
//! Native headless captures: `cargo run --example ssao -- --capture /tmp/ssao-demo`.

use kiss3d::prelude::*;

const VIEW_NAMES: [&str; 3] = ["Grazing floor", "Contacts and thin edges", "Tilted floor"];

fn make_scene(view: usize) -> (SceneNode3d, OrbitCamera3d) {
    let mut scene = SceneNode3d::empty();
    scene
        .add_cube(300.0, 0.1, 300.0)
        .set_position(Vec3::new(0.0, -0.05, 0.0))
        .set_color(WHITE);

    let (eye, at) = if view == 1 {
        scene
            .add_cube(1.0, 1.0, 1.0)
            .set_position(Vec3::new(-1.0, 0.5, 0.0))
            .set_color(Color::new(0.45, 0.65, 0.85, 1.0));
        scene
            .add_sphere(0.6)
            .set_position(Vec3::new(0.5, 0.6, 0.0))
            .set_color(Color::new(0.85, 0.55, 0.3, 1.0));
        scene
            .add_cube(0.04, 1.0, 2.0)
            .set_position(Vec3::new(1.6, 0.5, 0.0))
            .set_color(Color::new(0.55, 0.75, 0.6, 1.0));
        scene
            .add_cube(5.0, 2.0, 0.1)
            .set_position(Vec3::new(0.0, 1.0, -1.2))
            .set_color(Color::new(0.8, 0.8, 0.8, 1.0));
        scene.add_light(Light::directional(Vec3::new(-0.4, -0.8, -0.3)).with_intensity(0.6));
        (Vec3::new(4.0, 3.0, 6.0), Vec3::new(0.0, 0.4, 0.0))
    } else {
        let rotation = if view == 2 {
            Quat::from_rotation_z(1.1)
        } else {
            Quat::IDENTITY
        };
        scene.set_rotation(rotation);
        (rotation * Vec3::new(0.0, 1.2, 25.0), Vec3::ZERO)
    };
    (scene, OrbitCamera3d::new(eye, at))
}

fn configure(window: &mut Window) {
    window.set_background_color(Color::new(0.04, 0.05, 0.07, 1.0));
    window.set_ambient(1.0);
    // Keep shadow maps out of the comparison: the soft contact shading is SSAO.
    window.set_shadows_enabled(false);
    window.set_ssao_enabled(true);
}

#[cfg(not(target_arch = "wasm32"))]
async fn capture(directory: &std::path::Path) {
    std::fs::create_dir_all(directory).unwrap();
    let mut surface = OffscreenSurface::new(641, 479).await;
    configure(surface.window_mut());
    for (view, name) in VIEW_NAMES.iter().enumerate() {
        let (mut scene, mut camera) = make_scene(view);
        for enabled in [false, true] {
            surface.window_mut().set_ssao_enabled(enabled);
            let image = surface.render_image_3d(&mut scene, &mut camera).await;
            let state = if enabled { "enabled" } else { "disabled" };
            let path = directory.join(format!("view-{}-{state}.png", view + 1));
            image.save(&path).unwrap();
            println!("{name}, SSAO {state}: {}", path.display());
        }
    }
}

#[kiss3d::main]
async fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut args = std::env::args_os().skip(1);
        if let Some(flag) = args.next() {
            assert_eq!(flag, "--capture", "expected --capture <directory>");
            let directory = args.next().expect("expected a capture directory");
            capture(std::path::Path::new(&directory)).await;
            return;
        }
    }

    #[cfg(feature = "egui")]
    interactive().await;
    #[cfg(not(feature = "egui"))]
    panic!("The 'egui' feature must be enabled: cargo run --features egui --example ssao");
}

#[cfg(feature = "egui")]
async fn interactive() {
    use kiss3d::renderer::SsaoSettings;

    let mut window = Window::new("Kiss3d: SSAO").await;
    configure(&mut window);
    let mut view = 1;
    let (mut scene, mut camera) = make_scene(view);
    let mut enabled = true;
    let mut moving = false;
    let mut settings = SsaoSettings::default();
    let mut previous_frame = web_time::Instant::now();

    while window.render_3d(&mut scene, &mut camera).await {
        let now = web_time::Instant::now();
        let dt = (now - previous_frame).as_secs_f32().min(0.1);
        previous_frame = now;
        let previous_view = view;
        let mut reset_view = false;
        window.draw_ui(|ctx| {
            egui::Window::new("Screen-space ambient occlusion")
                .default_width(310.0)
                .show(ctx, |ui| {
                    ui.checkbox(&mut enabled, "Enable SSAO");
                    ui.add_enabled_ui(enabled, |ui| {
                        ui.add(egui::Slider::new(&mut settings.radius, 0.05..=2.0).text("Radius"));
                        ui.add(
                            egui::Slider::new(&mut settings.bias, 0.001..=0.1)
                                .logarithmic(true)
                                .text("Depth bias"),
                        );
                        ui.add(egui::Slider::new(&mut settings.intensity, 0.0..=3.0).text("Intensity"));
                        ui.add(egui::Slider::new(&mut settings.power, 0.1..=4.0).text("Contrast"));
                        if ui.button("Reset SSAO settings").clicked() {
                            settings = SsaoSettings::default();
                        }
                    });
                    ui.separator();
                    egui::ComboBox::from_label("Scene")
                        .selected_text(VIEW_NAMES[view])
                        .show_ui(ui, |ui| {
                            for (index, name) in VIEW_NAMES.iter().enumerate() {
                                ui.selectable_value(&mut view, index, *name);
                            }
                        });
                    ui.checkbox(&mut moving, "Animate camera");
                    reset_view = ui.button("Reset view").clicked();
                    ui.label("Drag and scroll outside the panel to orbit and zoom.");
                    ui.separator();
                    ui.label(if view == 1 {
                        "Toggle SSAO to compare shading around contact edges."
                    } else {
                        "With SSAO enabled, the flat surface should stay smooth as the camera moves."
                    });
                });
        });
        if reset_view || view != previous_view {
            (scene, camera) = make_scene(view);
            moving = false;
        }
        if moving {
            camera.set_yaw(camera.yaw() + 0.2 * dt);
        }
        window.set_ssao_enabled(enabled);
        *window.ssao_settings_mut() = settings;
    }
}
