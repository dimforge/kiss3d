//! Full-size PLY scenes. Shared renderer/camera path on native and WebGPU.
use kiss3d::loader::ply_splats::{load_gaussian_splats, PlySplatOptions};
use kiss3d::post_processing::Tonemap;
use kiss3d::prelude::*;
use kiss3d::window::NumSamples;
use std::sync::Arc;
use web_time::Instant;

const HELP: &str = "Gaussian scenes:
  python3 examples/download_splat_scenes.py flowers fountain
  cargo run --release --example gaussian_splats --features egui -- --scene flowers
  cargo run --release --example gaussian_splats --features egui -- --ply capture.ply
Options: --up y|-y|z|-z|x|-x  --eye x,y,z  --at x,y,z  --fov 45
         --width 1280 --height 800 --snapshot image.png
         --frames 60 --warmup 5 --orbit 0.35 --report timings.csv
         --backend cpu|gpu (default: gpu; unsupported devices use CPU)
Snapshots and frame benchmarks run headlessly. Orbit is radians over the measured
run (0 tests a stationary camera). Timings include CPU work and GPU completion;
PNG readback is excluded. mean_prepare_ms measures CPU preparation or GPU command
encoding; mean_upload_cpu_ms measures CPU resource setup. Neither is GPU timing.
CSV backend is the requested path; gpu_preparation reports the actual last-frame
path. submitted_splats is an input upper bound when submitted_splats_exact=false;
the exact GPU indirect draw count stays on-device without a blocking readback.
Interactive controls: drag to orbit, right-drag to pan, wheel to zoom.
Browser: ?scene=flowers&backend=gpu or ?ply=/scene.ply&up=-y&backend=cpu.
Browser presets fetch flowers.ply / fountain.ply beside the page; custom URLs
must be same-origin or CORS-enabled.";

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct Options {
    source: String,
    name: String,
    up: Vec3,
    eye: Option<Vec3>,
    at: Option<Vec3>,
    width: u32,
    height: u32,
    fov: f32,
    snapshot: Option<String>,
    frames: usize,
    warmup: usize,
    orbit: f32,
    report: Option<String>,
    gpu_preparation: bool,
}

fn backend_name(gpu_preparation: bool) -> &'static str {
    if gpu_preparation {
        "gpu"
    } else {
        "cpu"
    }
}

fn vector(value: &str) -> Result<Vec3, String> {
    let parts: Vec<_> = value.split(',').map(str::parse::<f32>).collect();
    if let [Ok(x), Ok(y), Ok(z)] = parts.as_slice() {
        let v = Vec3::new(*x, *y, *z);
        if v.is_finite() {
            return Ok(v);
        }
    }
    Err(format!(
        "expected three finite comma-separated numbers, got {value:?}"
    ))
}

fn parse(args: &[String]) -> Result<Option<Options>, String> {
    if !args.iter().any(|a| a == "--ply" || a == "--scene") {
        return Ok(None);
    }
    let mut values = std::collections::BTreeMap::new();
    for pair in args.chunks(2) {
        if pair.len() != 2 {
            return Err(format!("missing value after {}", pair[0]));
        }
        if ![
            "--ply",
            "--scene",
            "--up",
            "--eye",
            "--at",
            "--fov",
            "--width",
            "--height",
            "--snapshot",
            "--frames",
            "--warmup",
            "--orbit",
            "--report",
            "--backend",
        ]
        .contains(&pair[0].as_str())
        {
            return Err(format!("unknown option {}", pair[0]));
        }
        if values.insert(pair[0].as_str(), pair[1].as_str()).is_some() {
            return Err(format!("duplicate option {}", pair[0]));
        }
    }
    if values.contains_key("--scene") && values.contains_key("--ply") {
        return Err("choose --scene or --ply".into());
    }
    let (source, name) = if let Some(name) = values.get("--scene") {
        if !["flowers", "fountain"].contains(name) {
            return Err("scene must be flowers or fountain".into());
        }
        #[cfg(not(target_arch = "wasm32"))]
        let source = format!(
            "{}/target/splat-scenes/{name}/scene.ply",
            env!("CARGO_MANIFEST_DIR")
        );
        #[cfg(target_arch = "wasm32")]
        let source = format!("./{name}.ply");
        (source, (*name).to_owned())
    } else {
        let path = values["--ply"].to_owned();
        let name = path.rsplit('/').next().unwrap_or("PLY scene").to_owned();
        (path, name)
    };
    let number = |key, default: &str| -> Result<f64, String> {
        values
            .get(key)
            .copied()
            .unwrap_or(default)
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("invalid {key}"))
    };
    let integer = |key, default, min, max| -> Result<usize, String> {
        let n = number(key, default)?;
        if n.fract() != 0.0 || n < min as f64 || n > max as f64 {
            return Err(format!("{key} must be {min}..{max}"));
        }
        Ok(n as usize)
    };
    // Presentation poses, not recovered sensor calibration. User overrides win.
    let (default_up, default_eye, default_at, default_fov) = match values.get("--scene").copied() {
        Some("flowers") => (
            "z",
            Some(Vec3::new(0.1, -3.7, 0.8)),
            Some(Vec3::new(0.1, 0.1, 0.3)),
            "45",
        ),
        Some("fountain") => (
            "-y",
            Some(Vec3::new(8.0, -2.5, 15.0)),
            Some(Vec3::new(-3.0, 3.0, 3.0)),
            "55",
        ),
        _ => ("y", None, None, "45"),
    };
    let up = match values.get("--up").copied().unwrap_or(default_up) {
        "y" => Vec3::Y,
        "-y" => -Vec3::Y,
        "z" => Vec3::Z,
        "-z" => -Vec3::Z,
        "x" => Vec3::X,
        "-x" => -Vec3::X,
        _ => return Err("invalid --up axis".into()),
    };
    let fov = number("--fov", default_fov)? as f32;
    if !(5.0..=150.0).contains(&fov) {
        return Err("--fov must be 5..150 degrees".into());
    }
    let orbit = number("--orbit", "0.35")? as f32;
    if !orbit.is_finite() || orbit.abs() > 100.0 {
        return Err("--orbit must be within -100..100 radians".into());
    }
    let gpu_preparation = match values.get("--backend").copied().unwrap_or("gpu") {
        "cpu" => false,
        "gpu" => true,
        _ => return Err("--backend must be cpu or gpu".into()),
    };
    Ok(Some(Options {
        source,
        name,
        up,
        eye: values
            .get("--eye")
            .map(|s| vector(s))
            .transpose()?
            .or(default_eye),
        at: values
            .get("--at")
            .map(|s| vector(s))
            .transpose()?
            .or(default_at),
        width: integer("--width", "1280", 32, 8192)? as u32,
        height: integer("--height", "800", 32, 8192)? as u32,
        fov: fov.to_radians(),
        snapshot: values.get("--snapshot").map(|s| (*s).into()),
        frames: integer("--frames", "0", 0, 10_000)?,
        warmup: integer("--warmup", "5", 0, 1000)?,
        orbit,
        report: values.get("--report").map(|s| (*s).into()),
        gpu_preparation,
    }))
}

#[cfg(not(target_arch = "wasm32"))]
async fn bytes(source: &str) -> Result<Vec<u8>, String> {
    let size = std::fs::metadata(source)
        .map_err(|e| format!("{source}: {e}. Run the download command in --help first."))?
        .len();
    if size > 2_000_000_000 {
        return Err("PLY exceeds this viewer's 2 GB file limit".into());
    }
    std::fs::read(source).map_err(|e| e.to_string())
}

#[cfg(target_arch = "wasm32")]
async fn bytes(source: &str) -> Result<Vec<u8>, String> {
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::JsFuture;
    let window = web_sys::window().ok_or("browser window unavailable")?;
    let response = JsFuture::from(window.fetch_with_str(source))
        .await
        .map_err(|e| format!("fetch failed (check URL and CORS): {e:?}"))?
        .dyn_into::<web_sys::Response>()
        .map_err(|_| "invalid fetch response")?;
    if !response.ok() {
        return Err(format!("PLY HTTP status {}", response.status()));
    }
    let data = JsFuture::from(response.array_buffer().map_err(|e| format!("{e:?}"))?)
        .await
        .map_err(|e| format!("reading PLY failed: {e:?}"))?;
    let array = js_sys::Uint8Array::new(&data);
    if array.length() > 2_000_000_000 {
        return Err("PLY exceeds this viewer's 2 GB file limit".into());
    }
    Ok(array.to_vec())
}

pub async fn run_if_requested() -> Result<bool, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let args: Vec<_> = std::env::args().skip(1).collect();
    #[cfg(target_arch = "wasm32")]
    let args = {
        let window = web_sys::window().ok_or("browser window unavailable")?;
        let query =
            web_sys::UrlSearchParams::new_with_str(&window.location().search().unwrap_or_default())
                .map_err(|e| format!("invalid query: {e:?}"))?;
        let mut args = Vec::new();
        for key in [
            "scene", "ply", "up", "eye", "at", "width", "height", "fov", "backend",
        ] {
            if let Some(value) = query.get(key) {
                args.extend([format!("--{key}"), value]);
            }
        }
        args
    };
    if args.iter().any(|a| a == "--help") {
        println!("{HELP}");
        return Ok(true);
    }
    let Some(options) = parse(&args)? else {
        return Ok(false);
    };
    let start = Instant::now();
    let data = bytes(&options.source).await?;
    let file_bytes = data.len();
    let cloud = load_gaussian_splats(
        &data,
        PlySplatOptions {
            max_splats: 10_000_000,
            ..Default::default()
        },
    )
    .map_err(|e| e.to_string())?;
    drop(data);
    if cloud.is_empty() {
        return Err("the PLY contains no splats".into());
    }
    let load_seconds = start.elapsed().as_secs_f64();
    println!(
        "Loaded {}: {} splats, {} bytes, SH degree {:?}, {:.3}s",
        options.source,
        cloud.len(),
        file_bytes,
        cloud.spherical_harmonics_degree(),
        load_seconds
    );
    println!(
        "Requested preparation backend: {}",
        backend_name(options.gpu_preparation)
    );
    let cloud = Arc::new(cloud);
    #[cfg(not(target_arch = "wasm32"))]
    if options.snapshot.is_some() || options.frames > 0 {
        headless(&options, cloud).await?;
        return Ok(true);
    }
    interactive(&options, cloud, load_seconds).await?;
    Ok(true)
}

// Only framing ignores distant low-opacity floaters; every splat still renders.
fn fitted_camera(options: &Options, cloud: &GaussianSplatCloud) -> Result<OrbitCamera3d, String> {
    let stride = (cloud.len() / 30_000).max(1);
    let mut axes = [Vec::new(), Vec::new(), Vec::new()];
    for splat in cloud.splats().iter().step_by(stride) {
        if splat.color().a > 0.05 {
            for (axis, value) in axes.iter_mut().zip(splat.mean().to_array()) {
                axis.push(value);
            }
        }
    }
    let mut low = Vec3::ZERO;
    let mut high = Vec3::ONE;
    for (i, values) in axes.iter_mut().enumerate() {
        values.sort_unstable_by(f32::total_cmp);
        if !values.is_empty() {
            low[i] = values[values.len() / 50];
            high[i] = values[(values.len() - 1) * 49 / 50];
        }
    }
    let center = options.at.unwrap_or((low + high) * 0.5);
    let radius = ((high - low).length() * 0.5).max(0.01);
    let forward = if options.up.z.abs() < 0.9 {
        Vec3::Z
    } else {
        -Vec3::Y
    };
    let right = options.up.cross(forward);
    let aspect = options.width as f32 / options.height as f32;
    let half_fov = (options.fov * 0.5).min(((options.fov * 0.5).tan() * aspect).atan());
    let distance = radius / half_fov.sin();
    let eye = options
        .eye
        .unwrap_or(center + (forward + right * 0.35 + options.up * 0.2).normalize() * distance);
    if eye.distance(center) < 1e-5 || (eye - center).normalize().cross(options.up).length() < 1e-4 {
        return Err(
            "camera eye/target must differ and view direction must not parallel --up".into(),
        );
    }
    let mut camera = OrbitCamera3d::new_with_frustum(
        options.fov,
        (radius * 0.0005).max(0.0001),
        (distance + radius) * 500.0,
        eye,
        center,
    );
    camera.set_up_axis(options.up);
    println!(
        "Camera eye {:?}, at {:?}, up {:?}",
        camera.eye().to_array(),
        camera.at().to_array(),
        options.up.to_array()
    );
    Ok(camera)
}

fn configure(window: &mut Window) {
    window.set_samples(NumSamples::One);
    window.set_background_color(Color::new(0.012, 0.018, 0.025, 1.0));
    window.set_tonemap(Tonemap::None);
    window.set_exposure(1.0);
    window.set_shadows_enabled(false);
}
fn renderer(cloud: Arc<GaussianSplatCloud>, gpu_preparation: bool) -> GaussianSplatRenderer {
    let mut scene = GaussianSplatScene::default();
    scene.add(cloud);
    let mut renderer = GaussianSplatRenderer::new(scene);
    renderer.set_gpu_preparation_enabled(gpu_preparation);
    renderer
}

async fn interactive(
    options: &Options,
    cloud: Arc<GaussianSplatCloud>,
    load_seconds: f64,
) -> Result<(), String> {
    let mut window = Window::new_with_size(
        &format!("Gaussian scene / {}", options.name),
        options.width,
        options.height,
    )
    .await;
    configure(&mut window);
    let mut camera = fitted_camera(options, &cloud)?;
    let home = (camera.eye(), camera.at());
    let count = cloud.len();
    let mut splats = renderer(cloud, options.gpu_preparation);
    let mut meshes = SceneNode3d::empty();
    let mut rotate = false;
    let mut exposure = 1.0;
    let mut elapsed: f64 = 1.0 / 60.0;
    #[cfg(feature = "egui")]
    let mut gpu_preparation = options.gpu_preparation;
    #[cfg(feature = "egui")]
    let mut has_frame = false;
    loop {
        let start = Instant::now();
        if rotate {
            camera.set_yaw(camera.yaw() + 0.12 * elapsed as f32);
        }
        #[cfg(feature = "egui")]
        window.draw_ui(|ctx| {
            ctx.set_visuals(egui::Visuals::dark());
            egui::Window::new(format!("GAUSSIAN SCENE / {}", options.name))
                .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-14.0, 14.0))
                .default_width(325.0).show(ctx, |ui| {
                    let stats = splats.stats();
                    ui.colored_label(egui::Color32::from_rgb(96, 222, 210), format!("{count} full-resolution splats"));
                    if has_frame {
                        ui.label(format!("Last frame: {} preparation", backend_name(stats.gpu_preparation).to_uppercase()));
                        if stats.submitted_splats_exact {
                            ui.label(format!("{} submitted after culling (exact)", stats.submitted_splats));
                        } else {
                            ui.label(format!("{} input splats (upper bound)", stats.submitted_splats));
                            ui.small("Culled draw count stays on GPU; indirect draw, no count readback.");
                        }
                        ui.label(format!("{:.1} ms {}", stats.prepare_ms,
                            if stats.gpu_preparation { "CPU command encoding" } else { "CPU preparation" }));
                        ui.label(format!("{:.1} ms CPU resource setup", stats.upload_ms));
                        ui.label(format!("{:.1} MiB uploaded · {:.1} frames/s", stats.uploaded_bytes as f64 / 1048576.0, 1.0 / elapsed.max(1e-6)));
                        ui.label(format!("{} · {} GPU chunks", if stats.cache_hit { "Reusing prepared view" } else { "Newly prepared view" }, stats.gpu_chunks));
                        ui.label(format!("{:.1} MiB resident GPU {}", stats.resident_gpu_bytes as f64 / 1048576.0,
                            if stats.gpu_preparation { "assets + workspace" } else { "vertices" }));
                        if gpu_preparation && !stats.gpu_preparation {
                            ui.small("GPU requested; last frame used the CPU fallback.");
                        }
                    }
                    ui.label(format!("PLY load + decode: {load_seconds:.2} s"));
                    ui.separator();
                    if ui.checkbox(&mut gpu_preparation, "GPU preparation and sorting").changed() {
                        // The renderer invalidates preparation caches when changing paths.
                        splats.set_gpu_preparation_enabled(gpu_preparation);
                    }
                    ui.small("Preparation / setup times measure host work, not GPU execution.");
                    ui.checkbox(&mut rotate, "Orbit automatically");
                    ui.add(egui::Slider::new(&mut exposure, 0.25..=2.0).text("Exposure"));
                    if ui.button("Reset view").clicked() { camera.look_at(home.0, home.1); }
                    if ui.button("Print camera pose").clicked() {
                        println!("--eye {},{},{} --at {},{},{}", camera.eye().x, camera.eye().y, camera.eye().z, camera.at().x, camera.at().y, camera.at().z);
                    }
                    ui.label("Drag: orbit · right drag: pan · wheel: zoom");
                    match options.name.as_str() {
                        "flowers" => { ui.hyperlink_to("Scan: Jean-Eudes Marvie", "https://jmarvie.com/"); }
                        "fountain" => { ui.hyperlink_to("Scan: Christian Rochner / 3ds-scan", "https://3ds-scan.de/"); }
                        _ => {}
                    }
                    ui.small("Appearance only. This scan supplies no metric depth, labels or collision proxy.");
                });
        });
        #[cfg(not(feature = "egui"))]
        let _ = (home, count, load_seconds, &mut exposure, &mut rotate);
        window.set_exposure(exposure);
        if !window
            .render(
                Some(&mut meshes),
                None,
                Some(&mut camera),
                None,
                Some(&mut splats),
                None,
            )
            .await
        {
            break;
        }
        #[cfg(feature = "egui")]
        {
            has_frame = true;
        }
        elapsed = elapsed * 0.85 + start.elapsed().as_secs_f64() * 0.15;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
async fn headless(options: &Options, cloud: Arc<GaussianSplatCloud>) -> Result<(), String> {
    let mut surface = OffscreenSurface::new(options.width, options.height).await;
    configure(surface.window_mut());
    let mut camera = fitted_camera(options, &cloud)?;
    let count = cloud.len();
    let mut splats = renderer(cloud, options.gpu_preparation);
    let mut meshes = SceneNode3d::empty();
    let ctxt = Context::get();
    let info = ctxt.adapter.get_info();
    println!(
        "Device: {} / {:?}; max_buffer_size={}",
        info.name,
        info.backend,
        ctxt.device.limits().max_buffer_size
    );
    let frames = options.frames.max(1);
    let base_yaw = camera.yaw();
    let mut times = Vec::new();
    let mut prepare = 0.0;
    let mut upload_ms = 0.0;
    let mut cache_hits = 0;
    let mut upload = 0usize;
    for frame in 0..options.warmup + frames {
        if options.frames > 1 {
            camera.set_yaw(
                base_yaw
                    + options.orbit * (frame as f32 + 1.0 - options.warmup as f32) / frames as f32,
            );
        }
        let start = Instant::now();
        surface
            .window_mut()
            .render(
                Some(&mut meshes),
                None,
                Some(&mut camera),
                None,
                Some(&mut splats),
                None,
            )
            .await;
        ctxt.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU completion failed: {e:?}"))?;
        if frame >= options.warmup {
            times.push(start.elapsed().as_secs_f64() * 1000.0);
            prepare += splats.stats().prepare_ms;
            upload_ms += splats.stats().upload_ms;
            cache_hits += usize::from(splats.stats().cache_hit);
            upload += splats.stats().uploaded_bytes;
        }
    }
    let mean = times.iter().sum::<f64>() / frames as f64;
    times.sort_by(f64::total_cmp);
    let p95 = times[((frames as f64 * 0.95).ceil() as usize - 1).min(frames - 1)];
    let report = format!("splats,submitted_splats,width,height,frames,orbit_radians,mean_ms,p95_ms,frames_per_second,mean_prepare_ms,mean_uploaded_bytes,mean_upload_cpu_ms,cache_hits,gpu_chunks,resident_gpu_bytes,backend,gpu_preparation,submitted_splats_exact\n{count},{},{},{},{frames},{},{mean:.4},{p95:.4},{:.4},{:.4},{:.1},{:.4},{cache_hits},{},{},{},{},{}\n",
        splats.stats().submitted_splats, options.width, options.height, if frames > 1 { options.orbit } else { 0.0 },
        1000.0 / mean, prepare / frames as f64, upload as f64 / frames as f64, upload_ms / frames as f64, splats.stats().gpu_chunks, splats.stats().resident_gpu_bytes,
        backend_name(options.gpu_preparation), splats.stats().gpu_preparation, splats.stats().submitted_splats_exact);
    print!("{report}");
    if let Some(path) = &options.report {
        std::fs::write(path, report).map_err(|e| e.to_string())?;
    }
    if let Some(path) = &options.snapshot {
        surface.snap_image().save(path).map_err(|e| e.to_string())?;
        println!("Saved {path}");
    }
    Ok(())
}
