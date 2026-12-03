//! GPU regression for grazing-angle flat surfaces and SSAO silhouettes.
//! Run with `cargo test --test ssao -- --ignored --nocapture`.
//! Set KISS3D_SSAO_OUTPUT to an existing directory to save comparison images.
#![cfg(not(target_arch = "wasm32"))]

use kiss3d::prelude::*;

fn save(image: &image::RgbImage, name: &str) {
    if let Some(dir) = std::env::var_os("KISS3D_SSAO_OUTPUT") {
        image
            .save(std::path::Path::new(&dir).join(format!("{name}.png")))
            .unwrap();
    }
}

#[test]
#[ignore = "requires a GPU device"]
fn flat_surfaces_remain_unoccluded_as_camera_moves_and_targets_resize() {
    pollster::block_on(async {
        let mut surface = OffscreenSurface::new(640, 480).await;
        surface.window_mut().set_shadows_enabled(false);
        surface.window_mut().set_ambient(1.0);
        surface.set_background_color(BLACK);
        let mut scene = SceneNode3d::empty();
        scene
            .add_cube(300.0, 0.1, 300.0)
            .set_position(Vec3::new(0.0, -0.05, 0.0))
            .set_color(WHITE);
        let mut camera = OrbitCamera3d::new(Vec3::new(0.0, 1.2, 25.0), Vec3::ZERO);
        for (case, (width, height, eye, rotation)) in [
            (640, 480, Vec3::new(0.0, 1.2, 25.0), Quat::IDENTITY),
            (641, 479, Vec3::new(0.7, 1.2, 25.0), Quat::IDENTITY),
            (
                257,
                193,
                Vec3::new(1.4, 1.2, 25.0),
                Quat::from_rotation_z(1.1),
            ),
        ]
        .iter()
        .enumerate()
        {
            surface.resize(*width, *height);
            scene.set_rotation(*rotation);
            camera.look_at(*rotation * *eye, Vec3::ZERO);
            surface.window_mut().set_ssao_enabled(false);
            let reference = surface.render_image_3d(&mut scene, &mut camera).await;
            surface.window_mut().set_ssao_enabled(true);
            let actual = surface.render_image_3d(&mut scene, &mut camera).await;
            save(&reference, &format!("flat-{case}-disabled"));
            save(&actual, &format!("flat-{case}-enabled"));
            let differences: Vec<_> = reference.pixels().zip(actual.pixels())
                // Exclude the silhouette and background by requiring a fully lit
                // 5x5 neighborhood below. The floor is uniformly ambient-lit.
                .enumerate()
                .filter(|(index, (a, _))| {
                    let x = *index as u32 % width;
                    let y = *index as u32 / width;
                    a[0] > 100 && x >= 2 && y >= 2 && x + 2 < *width && y + 2 < *height
                        && (y-2..=y+2).all(|ny| (x-2..=x+2).all(|nx| reference.get_pixel(nx, ny) == *a))
                })
                .map(|(_, (a, b))| a[0].saturating_sub(b[0]) as f64)
                .collect();
            assert!(differences.len() > (width * height / 4) as usize);
            let mean = differences.iter().sum::<f64>() / differences.len() as f64;
            let max = differences.iter().copied().fold(0.0, f64::max);
            println!("flat case {case}: mean darkening {mean:.4}/255, max {max}/255");
            assert!(mean < 1.0, "flat surface self-occlusion: {}", mean);
        }

        // The effect must still darken real contact areas around thin geometry.
        scene.set_rotation(Quat::IDENTITY);
        scene
            .add_cube(0.04, 1.0, 2.0)
            .set_position(Vec3::new(0.0, 0.5, 0.0));
        camera.look_at(Vec3::new(2.0, 1.5, 3.0), Vec3::new(0.0, 0.3, 0.0));
        surface.window_mut().set_ssao_enabled(false);
        let reference = surface.render_image_3d(&mut scene, &mut camera).await;
        surface.window_mut().set_ssao_enabled(true);
        let actual = surface.render_image_3d(&mut scene, &mut camera).await;
        save(&reference, "thin-edge-disabled");
        save(&actual, "thin-edge-enabled");
        let occluded = reference
            .pixels()
            .zip(actual.pixels())
            .filter(|(a, b)| a[0].saturating_sub(b[0]) > 5)
            .count();
        println!("thin edge: {occluded} occluded pixels");
        assert!(occluded > 100);

        // Completed-frame wall time (includes RGB readback), plus the existing
        // SSAO GPU timestamp scopes; use this same harness on the baseline.
        let mut completed = Vec::new();
        let mut ssao_gpu = Vec::new();
        for frame in 0..40 {
            let start = std::time::Instant::now();
            surface.render_image_3d(&mut scene, &mut camera).await;
            if frame >= 10 {
                completed.push(start.elapsed().as_secs_f64() * 1000.0);
                if let Some(steps) = surface
                    .window()
                    .render_timings()
                    .and_then(|t| t.gpu_steps.as_ref())
                {
                    ssao_gpu.push(
                        steps
                            .iter()
                            .filter(|(name, _)| *name == "ssao")
                            .map(|(_, time)| time.as_secs_f64() * 1000.0)
                            .sum::<f64>(),
                    );
                }
            }
        }
        completed.sort_by(f64::total_cmp);
        ssao_gpu.sort_by(f64::total_cmp);
        println!(
            "257x193 completed-frame median {:.3} ms; SSAO + blur GPU median {:?} ms",
            completed[completed.len() / 2],
            ssao_gpu.get(ssao_gpu.len() / 2)
        );
    });
}
