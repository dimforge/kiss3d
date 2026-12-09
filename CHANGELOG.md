# Unreleased

## Breaking Changes

- `Window::draw_ui` (and `OffscreenSurface::draw_ui`) takes an `FnMut` rather than an `FnOnce`, and
  may run it more than once per frame: egui discards and re-runs a pass that only measured
  something, so a closure that mutates state has to tolerate being replayed.
- `PostProcessingContext` gained an `output_format` field, and the built-in effects now build their
  pipelines per format. A custom effect that constructs the context itself, or that built one
  pipeline against the surface format, has to follow; `FormatPipelines` does the caching.
- `RenderContext2d` gained `screen` and `screen_generation` fields, and `OffscreenBuffers` a
  `format` field.
- The `serde` feature now also enables `wgpu/serde`, which `TextureSampling` needs to derive over
  wgpu's own types.
- `Projection::Orthographic` carries `{ height }`, the world units the view spans vertically.
- `ReflectionProbe` has new fields (orientation, clip planes, capture layers), so a struct literal
  needs `..Default::default()`. `Window::set_reflection_capture_layers` is removed: set
  `capture_layers` on each probe.
- `PROBE_WIDTH` and `PROBE_HEIGHT` are replaced by `DEFAULT_PROBE_SIZE`; the size is now set with
  `Window::set_reflection_probe_size`.
- `Light2dKind` has a `Directional` variant, and `InstanceData2d` a `uv` field (`UV_WHOLE_2D` draws
  the whole texture).
- `MIN_SEGMENT_RADIUS` is removed: the thinnest 2D GI segment occluder follows the field's pixel
  size, so it holds at any world scale.
- egui 0.37 and rfd 0.18.
- `Context::write_buffer` goes through a staging belt: its copies are submitted with
  `Context::submit`, so code that submits on the queue directly has to call that instead.
- `text`, `egui-default-fonts`, `image-formats`, `webgl` and `tony-lut` are cargo features, on by
  default; a build with `default-features = false` loses them.

## New Features

- `Window::render_chains` (and `OffscreenSurface::render_chains`) runs a second post-processing
  chain on the HDR film, before bloom and the tonemap, so an effect works in linear light and what
  it writes is what blooms. `PostProcessingContext::output_format` says which format an effect
  draws into, and `FormatPipelines` keeps one pipeline per format, so the same effect can be handed
  to either chain. Added the `film_chain` example.
- `Material2d::reads_screen`: a 2D material can sample the frame drawn so far. The 2D pass is split
  around each object that asks, with the film copied into `RenderContext2d::screen` first;
  `screen_generation` changes when that copy is a new texture, so a bind group over it is rebuilt.
  Added the `screen_read2d` example.
- Per-vertex colours: `GpuMesh3d::set_colors` / `colors` / `has_colors`, which the default material
  multiplies into its base colour and the glTF loader fills in from `COLOR_0`. A mesh that carries
  none is unaffected and allocates no buffer. Added the `vertex_colors` example.
- `TextureSampling`, with `TextureManager::add_image_sampled` and `Texture::sampled`, states a
  texture's whole sampler at once: wrapping per axis, the magnification, minification and mip
  filters, anisotropy, the colour space and premultiplied alpha. `TextureSampling::sane` drops what
  the device would refuse rather than aborting the process, and `Texture::premultiplied` says which
  blend mode the result wants.
- Input-method text: `ImeEvent`, `Window::ime_events` and `Window::set_ime_allowed`. egui's text
  fields consume the same events on their own.
- `Window::safe_area` reports the display's insets in pixels, non-zero on iOS.
- `kiss3d::window::take_launch_url` (iOS) returns the URL the app was opened from, once.
- `Window::set_ui_retained` / `ui_retained` / `clear_ui` redraw the last egui pass on the frames
  that build none, so a host can run its widgets only when something changed. Off by default: an
  app that draws its UI conditionally expects a frame that draws none to show none.
- egui's pointer shape is applied to the window, and a pass egui asks to discard (a new `Area`, a
  `Grid`, a `Resize`) is re-run before the frame is shown rather than showing the gap.
- `Canvas::set_cursor_icon` and `HdrPipeline::scene_texture`.
- `Window::keyboard_height` reports how many pixels of the window the on-screen keyboard covers,
  from the bottom. Non-zero on Android and iOS, so a mobile app can lift what the keyboard would
  bury.
- `Window::set_exclusive_fullscreen` takes the current monitor's largest video mode at its highest
  refresh rate, and `set_maximized` / `is_maximized` join the existing `set_fullscreen` /
  `is_fullscreen`.
- `kiss3d::wgpu` re-exports the wgpu the crate itself was built against. The material traits are
  written in wgpu types, so an implementor naming them through this cannot drift to another
  version.
- egui now hears punctuation, digits, the numpad, the function keys and the clipboard keys, not
  only the letters and the navigation keys, so an app can bind a chord to any of them.
- Phone text input: `Window::set_text_input` raises the on-screen keyboard for a `TextInput`
  (kind, enter key, secret), through UIKit's `UITextInput` on iOS, the soft keyboard on Android
  (`set_android_text_input`) and a hidden input on the web.
- Screen readers: with the `egui` feature, egui's widgets reach VoiceOver, TalkBack and desktop
  readers through accesskit; `Window::take_access_events` hands over the actions they request.
- Window loop: `Window::wait_events` sleeps until an event arrives, `Window::waker` returns a
  `Waker` another thread can wake it with, and `Window::wait_events_drawing` draws a frame each
  time the size changes while a macOS edge drag holds the loop. Focus, visibility,
  suspend/resume, low memory, theme and scale changes, every W3C key and the Back/Forward mouse
  buttons arrive as events. Window changes (size, fullscreen, maximize) run inside a turn of
  winit's loop, so their resize is not lost.
- egui: `set_ui_zoom` / `ui_zoom` and `text_scale`, and opt-in retained shapes.
- 2D: sprites batch into one draw with a texture rectangle per instance, and `nine_slice_mesh`
  builds a stretchable panel. Up to `MAX_LIGHTS_2D` (64) lights, including directional ones. 2D
  GI takes segment occluders (`set_segment_occluders`, `GiSegmentOccluder2d`) and a resolution
  scale.
- Post-processing: every pass is handed the scene depth; bloom and auto-exposure are optional and
  built the first time they are used; `HdrPipeline::set_tony_lut` swaps the tonemap LUT.
- Shadows: `Window::set_shadow_cascades`, `set_shadow_depth_bias`, `set_shadow_raster_bias`, a
  view budget (`DEFAULT_SHADOW_VIEWS`), and casters whose material discards pixels cast shaped
  shadows.
- Cameras and probes: stereo eyes render into their own halves and keep render layers;
  reflectors take a resolution scale and render layers.
- Lighting: `Window::set_sky_lighting_image` / `set_sky_lighting_intensity`,
  `Window::set_cluster_grid` and `set_max_lights_per_cluster`.
- Per object: `set_depth_test`, `set_receives_shadows`, translucent instances, and morph weights
  on any mesh (up to `MAX_MORPH_TARGETS`).
- Built-in shaders are linked at build time (`wesl` is now a build dependency only) and validate
  on GLES.

## Bug Fixes

- Window: the first frame's wait for a presentable surface waits for the window's events (up to 16 ms a turn) instead of sleeping and polling between attempts.
- Web: the first frame no longer goes to a 1×1 surface. Winit reports the canvas 0×0 until its
  `ResizeObserver` runs, which a browser does only when it next paints the page, so the surface was
  configured at 1×1 and the first frame drawn there; `measured_size` reads the canvas's own layout
  (`client_width` × scale factor) while winit still says 0×0, at open and in the event pump.
- Web: a pass that egui discards and reruns within a frame is given the screen rect again. egui's
  `RawInput::take` leaves none for the rerun, and that pass laid out on egui's 10000 by 10000
  placeholder viewport, so the frame after a font install drew nothing it could show.
- On the web, the surface is presented opaque wherever the platform offers it: a WebGPU canvas
  lists premultiplied alpha first, and the page showed through every pixel left at alpha 0.
- A canvas the page supplies keeps the layout and the scrolling the page gave it; only a canvas
  kiss3d had to create still sizes the document around itself.
- egui reads an event's own modifiers rather than the polled key states, so a chord tapped and
  released inside one frame is no longer seen unmodified. ⌘ is the command modifier on an Apple
  platform reached through a browser too, not only on native macOS.
- On the web on macOS, a key pressed while ⌘ is held is released when ⌘ is, rather than staying
  pressed for good: macOS sends no keyup of its own for it.
- A render target reused at another colour format is remade rather than only resized.
- Auto-exposure meters what the film-stage chain wrote, not the film it started from.
- On macOS a window that is zoomed or resized by an edge drag redraws at its new size instead of
  stretching the last frame until the mouse comes up.
- 2D backface culling honours the object's flag, and defaults to off; the rectangle and tilemap
  wind counter-clockwise like the other shapes.
- 2D GI in a world of large units lights the ground beside an emitter.
- A stereo camera's eyes converge at the distance `look_at` was given.
- The film's last step uses the sRGB curve rather than a 2.2 power, which brightens the darkest
  tones slightly.
- On Android, `safe_area` no longer counts the keyboard as an inset.

## Performance

- The screenshot read-back texture is built on the first capture instead of with every window, and
  a resize drops it rather than rebuilding one nothing has asked for.
- The film-stage render targets are allocated on the first frame a film chain is passed, so a run
  that never passes one costs nothing.
- Buffer writes reuse staging buffers instead of allocating each time.
- A frame that draws nothing skips the film.

# v0.47.0

## Breaking Changes

- `GpuMesh3d::coords_buffer` / `faces_buffer` / `normals_buffer` / `uvs_buffer` now return `Option<wgpu::Buffer>` (a cloned handle) instead of `Option<&wgpu::Buffer>`; they previously always returned `None` ([#408](https://github.com/dimforge/kiss3d/pull/408)).

## New Features

- Android and iOS support: `#[kiss3d::main]` generates the platform entry points (`android_main`, `window::run_ios`), the Android surface is dropped and recreated across suspend/resume, and touches drive egui. See `examples/android` and `examples/ios` ([#408](https://github.com/dimforge/kiss3d/pull/408)).
- `Window::set_keyboard_visible` shows the on-screen keyboard on Android and iOS (no-op elsewhere) ([#408](https://github.com/dimforge/kiss3d/pull/408)).
- `Window::set_fullscreen` / `is_fullscreen` and `Window::dropped_files` (also on `Canvas`) ([#408](https://github.com/dimforge/kiss3d/pull/408)).
- `MaterialManager3d::for_each`; per-frame inputs (IBL, reflection probes, SSAO, transmission background, clustered lights, clip plane) now reach every registered material, not just the default one ([#408](https://github.com/dimforge/kiss3d/pull/408)).
- `Context::supports_deform`: skinning/morph targets are disabled on devices with fewer than 5 vertex storage buffers (WebGL2, Android GLES), whose meshes now draw in rest pose instead of failing validation ([#408](https://github.com/dimforge/kiss3d/pull/408)).
- `OffscreenSurface` supports MSAA via `set_samples` / `samples` or `CanvasSetup::samples` (previously always single-sampled) ([#413](https://github.com/dimforge/kiss3d/pull/413)).
- `OffscreenSurface` gains `set_shadow_softness` / `set_shadows_enabled` and their getters, mirroring `Window` ([#413](https://github.com/dimforge/kiss3d/pull/413)).
- `set_shadow_atlas_layers` (`Window`, `OffscreenSurface`, `ShadowMapper::set_atlas_layers`) to allocate fewer than 16 shadow atlas layers ([#413](https://github.com/dimforge/kiss3d/pull/413)).
- `set_shadow_distance` / `set_first_cascade_far_bound` and getters on `Window` and `OffscreenSurface` ([#413](https://github.com/dimforge/kiss3d/pull/413)).
- `TextureManager::set_anisotropy`: anisotropic filtering (up to 16x) for mipmapped, linearly filtered textures ([#413](https://github.com/dimforge/kiss3d/pull/413)).
- New `offscreen_msaa` example ([#413](https://github.com/dimforge/kiss3d/pull/413)).

## Bug Fixes

- Creating a second `Window` or `OffscreenSurface` on the same thread no longer replaces the global mesh/texture/material managers, which caused a wgpu validation error after 256 draws of objects created earlier. New `offscreen_shared_managers` example ([#413](https://github.com/dimforge/kiss3d/pull/413)).
- Downlevel GL (Android GLES): clustered lighting now also requires `BUFFER_BINDINGS_NOT_16_BYTE_ALIGNED`, and the surface only requests `COPY_SRC` when supported ([#408](https://github.com/dimforge/kiss3d/pull/408)).
- On macOS, egui now receives ⌘ as its `command` modifier instead of Ctrl.

# v0.46.0

## Breaking Changes

- Updated to **wgpu 30**, **egui 0.36** (re-exported as `kiss3d::egui`) and **pollster 1** (re-exported as `kiss3d::pollster`); downstream code must move with them.
- wgpu 30's `VertexState::buffers` is now `&[Option<VertexBufferLayout>]`: custom `Material` implementations must wrap each layout in `Some(...)` (see the `custom_material` example).
- egui no longer captures the pointer over `SidePanel` / `CentralPanel` drawn in `draw_ui`; those panels now pass clicks through to the camera. Windows, popups, menus and tooltips are unaffected.

## New Features

- Modifier keys are now reported on `MouseButton`, `CursorPos`, `Scroll`, `Key`, `CharModifiers` and `Touch` events, on native and web alike; previously every event carried an empty mask.
- `WindowEvent::modifiers()` and `WindowEvent::with_modifiers()`.
- The `ui` example gained a multi-line text field and a live event log.

## Bug Fixes

- Modifier-gated bindings could never match, since events reported no modifiers: `OrbitCamera3d::set_rotate_modifiers` / `set_drag_modifiers`, `Sidescroll2d::rebind_drag_modifier` / `rebind_zoom_modifier` and `Window::rebind_close_modifiers` were dead when set to `Some(..)`.
- Fixed a shader compilation failure (`redefinition of 'world_v'`) with `wesl` 0.4.3 when parallax mapping combined with a normal map or IBL/reflection probes.
- On the web, text input for shortcuts is now suppressed based on the full modifier mask, not just Ctrl and Meta.

# v0.45.1

## New Features

- Public headless `Window::new_headless_with_setup`: a full `Window` (custom renderers, ray tracer, `snap*`) rendering off-screen with no OS window or swapchain ([#398](https://github.com/dimforge/kiss3d/pull/398)).
- Non-blocking pixel read-back: `Window::snap_begin` / `snap_finish` (and `Canvas::begin_read_pixels` / `finish_read_pixels`) overlap the framebuffer copy with GPU work instead of stalling like the blocking `snap` ([#398](https://github.com/dimforge/kiss3d/pull/398)).

## Performance

- ~18× faster `read_pixels` / `snap*`: convert rows from a cached copy of the write-combined mapped buffer, and reuse the read-back staging buffer across calls instead of reallocating each frame ([#397](https://github.com/dimforge/kiss3d/pull/397)).

# v0.45.0

## Breaking Changes

- The window no longer closes on <kbd>Escape</kbd> by default (`close_key` now defaults to `None` instead of `Some(Key::Escape)`). Call `Window::rebind_close_key(Some(Key::Escape))` to restore the previous behavior.

## New Features

### 2D rendering

A suite of new 2D features, all sharing the existing `SceneNode2d` scene graph, `Camera2d` and HDR film (so bloom and tonemapping already apply to 2D content):

- **Sprites, sprite sheets & 9-slice**: `SceneNode2d::sprite` / `add_sprite` (textured quads), `set_uv_rect`, and animation-frame selection via `SpriteSheet` (`SpriteSheet::new`, `frame_uv`) with `set_sprite_frame`. Nine-slice scaling through `nine_slice` / `add_nine_slice` and `Border` (`Border::uniform` / `symmetric`). Example: `sprites2d`.
- **Per-object blend modes**: `Object2d::set_blend` and `SceneNode2d::set_blend` / `set_blend_recursive` with `Blend2d` (`Alpha`, `PremultipliedAlpha`, `Additive`, `Multiply`, `Screen`, `Opaque`). Example: `blend_modes2d`.
- **Dynamic 2D lighting & normal-mapped sprites**: a new `light2d` module with up to `MAX_LIGHTS_2D` (16) point/spot `Light2d`s (`Light2d::point` / `spot` / `with_height`, `Light2dKind`) plus ambient, managed by the thread-local `Light2dManager`. `LitMaterial2d` shades sprites with per-pixel diffuse + Blinn-Phong specular from a normal map (flat sprites still pick up radial falloff and spot cones): `SceneNode2d::lit_sprite` / `add_lit_sprite`, `set_normal_map_from_file`, `set_lit_params` (`LitParams`). Example: `lighting2d`.
- **Tilemaps**: `Tilemap` bakes a grid of `SpriteSheet` frames into a single-draw-call mesh (`Tilemap::new`, `set_tile`, `fill`, `node`; `Tilemap::EMPTY` cells are skipped/transparent). Example: `tilemap2d`.
- **Skeletal mesh deformation (2D GPU skinning)**: `SkinnedMesh2d` binds vertices (`SkinVertex2d`) to up to `MAX_JOINTS_2D` (32) bones (`Bone2d`) with up to four weights each, blending per-bone joint matrices on the GPU (Spine/DragonBones-style). Pose with `set_bone_local` / `set_transform`, then `update()` once per frame. Example: `skinning2d`.
- **Screen-space 2D global illumination**: `Gi2d`, a post-processing effect that ray-marches per-pixel irradiance against analytic emitter/occluder discs (`GiEmitter2d`, `GiOccluder2d`) for soft shadows and colored light bleed with no light/shadow bookkeeping. Configurable rays, resolution scale and temporal blend, with an optional radiance-cascade solver (`set_radiance_cascades`) and jump-flood SDF occluders (`set_sdf_occluders`). Applied via `Window::render_2d_with`. Example: `global_illumination2d`.
- **CRT post-processing**: `post_processing::Crt` (screen curvature, chromatic aberration, scanlines, vignette), run over a 2D scene with the new `Window::render_2d_with`. Example: `post_processing2d`. Chain it with other effects (e.g. `Gi2d` → `Crt`) via `render_2d_with_chain`; example: `effect_chain2d`.
- Über-shader specialization now also covers the 2D object material (`ObjectMaterial2d`): objects using the default white texture automatically get an untextured shader variant (higher GPU occupancy), textured objects get the textured variant — no API change.

### Off-screen rendering on the web + zero-copy egui display

- `OffscreenSurface` now exists on wasm: creation and all GPU-side rendering (`render_3d`, `raytrace_3d`, ...) work in the browser. Only the CPU read-backs (`snap_*`, `render_image_*`) remain native-only (they must block on the GPU).
- `OffscreenSurface::output_view` exposes the surface's final (post-tonemap) texture, and `Window::register_egui_texture` / `unregister_egui_texture` register any wgpu texture view with the window's egui renderer — so an offscreen surface can be displayed live in an egui UI with zero GPU→CPU copies, on native and web alike.
- GPU-only AOV visualization: `Window::render_aov_3d` / `OffscreenSurface::render_aov_3d` render depth (fixed-range grayscale), normals or colorized segmentation as a display-ready image into the surface's output texture, with no read-back. The `robot_view` example uses all of the above.

### Rendering & platform

- Chain multiple post-processing effects (ping-pong): `Window::render_chain` / `render_3d_with_chain` / `render_2d_with_chain` and `OffscreenSurface::render_chain` take a slice of effects applied in order. The existing single-effect `render` / `render_2d_with` are retained as thin wrappers (an empty slice is the no-effect path).
- Reflector captures render every phase, not just opaque surfaces: transparent (alpha < 1) objects are drawn into mirrors with the same weighted-blended OIT as the main pass, and refractive glass is drawn refracting the mirrored scene behind it (one snapshot layer).
- `CanvasSetup::required_features` (a `wgpu::Features`) requests extra GPU device features on top of the ones kiss3d enables by default. Unsupported features are silently dropped (masked against the adapter) so device creation never fails on an unavailable one.

## Bug Fixes

- Fixed rendered content appearing see-through against the page (a white background) on browsers that composite the canvas with the page (Firefox): the on-screen surface now forces opaque output alpha, while offscreen / snapshot / embedding targets keep the scene's real alpha.
- Fixed `GpuVector` not reallocating its buffer when an existing allocation lacked a newly-required usage flag.
- Fixed egui text inputs on wasm ([#https://github.com/dimforge/kiss3d/pull/394]).

# v0.44.0

## Breaking Changes

- Removed the `hw_raytracer` cargo feature. The hardware ray-query backend is now selected automatically at runtime when the GPU supports it, otherwise the compute backend is used.
- `Light` gained a public `layers: u32` field (lighting channels). Code that builds a `Light` with a struct literal must set it (defaults to `u32::MAX`); the `Light::point(..)` / `with_layers(..)` builders are unaffected.
- The `egui` feature now also enables the `rfd` dependency (native file dialogs used by the inspector).
- New dependencies: `gltf` 1.4 and `wesl` 0.4.

## New Features

### glTF, skinning & animation

- Load glTF/GLB models with `SceneNode3d::add_gltf` / `add_gltf_from_memory` (or `loader::gltf::load` / `load_from_slice`), returning a `GltfModel` (a scene node plus an `AnimationPlayer` holding every clip in the file).
- GPU vertex skinning (`Skin3d`) and morph targets (`Object3d::set_morph_weights`, up to 64 targets) — both run on the web backend too.
- Keyframe animation playback: `AnimationPlayer`, `AnimationClip`, `AnimationChannel`, `Interpolation`.
- Example: `gltf`.

### Materials

- Extended PBR StandardMaterial parameters on `Object3d`/`SceneNode3d`: `set_clearcoat`, `set_anisotropy`, `set_reflectance`, and volumetric `set_attenuation` / `set_thickness`.
- `AlphaMode` (`Opaque` / `Mask` / `Blend` / `Premultiplied`) via `set_alpha_mode`.
- Parallax-occlusion and relief mapping from a height map: `set_height_map` / `set_height_map_from_file`, `set_parallax_scale`, `set_parallax_layers`, `set_parallax_method` (`ParallaxMethod`).
- Examples: `material_pbr`, `parallax`, `fog`, `transmission`.

### Lighting & shadows

- Clustered (forward+) light culling, lifting the previous fixed light cap; enabled automatically when the GPU exposes compute/storage, with a fixed-light fallback otherwise.
- Lighting channels: per-light `Light::with_layers` / `Light.layers` and per-object `Object3d::set_light_layers`, to confine a light to a subset of objects.
- Per-object shadow opt-out via `set_casts_shadows(false)`.
- Configurable soft shadows: `Window::set_shadow_softness`.
- Colored ambient light (`Window::set_ambient_color`) and distance fog (`Window::set_fog`, `light::Fog` / `FogMode`).
- Example: `clustered_lights`.

### Reflections & screen-space effects

- Reflection probes (baked image or runtime cube capture), parallax-corrected: `Window::add_reflection_probe`, `capture_reflection_probe`, `set_reflection_probe_image`, `set_reflection_capture_layers`.
- Screen-space reflections: `Window::set_ssr_enabled` / `ssr_settings_mut`, with per-object `Object3d::set_ssr(SsrMaterial)`.
- Planar mirror reflectors integrated into the default PBR material: `SceneNode3d::add_reflector`, `Object3d::set_reflector` and `set_reflector_*`.
- Screen-space ambient occlusion: `Window::set_ssao_enabled` / `ssao_settings_mut`.
- Screen-space refractive transmission (glass): `Window::set_transmission_enabled` / `transmission_settings_mut`.
- Examples: `reflections`, `mirror`, `mirror_sphere`.

### Camera, exposure & post-processing

- Orthographic 3D projection: `camera::Projection`, `OrbitCamera3d::set_projection` / `projection`.
- Physical camera exposure: `camera::Exposure` (`from_physical` / `from_exposure`), applied with `Window::set_exposure_value`.
- Equirectangular skybox + image-based lighting: `Window::set_skybox_from_file` / `set_skybox_from_memory` / `set_skybox_image` / `set_skybox_orientation` / `clear_skybox`.
- Color grading and auto-exposure (eye adaptation) on the HDR resolve, via `Window::hdr_settings_mut` (`ColorGrading`, `auto_exposure*` fields).
- Thin-lens depth of field: `Window::set_dof_enabled` / `dof_settings_mut` (`DofSettings`, `DepthOfFieldMode`).
- MSAA: `Window::set_samples(NumSamples)`.
- FXAA and CAS post-processing (`post_processing::Fxaa`, `Cas`) plus a pixel-inspection `Loupe` (`LoupeCorner`).
- Render layers (per-object and per-camera masks): `Object3d::set_render_layers`, `OrbitCamera3d::set_render_layers`.
- Runtime vsync toggle: `Window::set_vsync`.
- Examples: `camera_modes`, `skybox`, `color_grading`, `depth_of_field`, `antialiasing`.

### Tooling & internals

- Built-in egui scene inspector: `window::Inspector` + `Window::draw_inspector` (toggle effects, edit materials/lights/cameras, switch between the rasterizer and path tracer). Example: `inspector`.
- GPU render timings: `Window::render_timings` (`RenderTimings`).
- Optional `rt_switcher` feature: drive both backends through `render_3d` for side-by-side rasterizer/ray-tracer comparison.
- WGSL shaders refactored with WESL conditional compilation behind a pipeline cache, plus a shader-variant validity test.

# v0.43.0

## Breaking Changes

- The rasterizer now renders into a linear HDR film that is tonemapped on resolve, with **Khronos PBR Neutral as the default tonemap operator**. Existing scenes therefore look different (more filmic highlight roll-off, less hard clipping). Call `Window::set_tonemap(Tonemap::None)` to restore the previous look.
- **Shadows are enabled by default.** Lights now cast shadows (`Light::casts_shadows` defaults to `true`) whenever shadows are globally enabled, and the default shadow atlas is 4096² across 16 layers (~1 GB of GPU memory). Use `Window::set_shadows_enabled(false)` and/or `set_shadow_resolution(2048)` to reduce this.
- **Custom `Material3d` implementations** must target `Context::render_format()` (the `Rgba16Float` HDR film) instead of the surface format for their color attachment, or they fail with a render-pass-incompatibility validation error. A material is only invoked in the new transparent (order-independent-transparency) pass if it returns `true` from the new `Material3d::renders_in_transparent_phase()` (default `false`), so opaque custom materials need no other change.
- `RenderContext` gained `phase: RenderPhase` and `shadow_bind_group: Option<wgpu::BindGroup>` fields; `Light` gained `radius: f32` and `casts_shadows: bool` fields. Code that builds or exhaustively destructures these structs with a struct literal must be updated (builder usage such as `Light::point(..).with_intensity(..)` is unaffected).

## New Features

### GPU path tracer

- Added a progressive Monte-Carlo **path tracer** (`RayTracer`) that renders the existing scene graph as an alternative to the rasterizer, via `Window::raytrace_3d` and `OffscreenSurface::render_image_raytraced`.
  - Two backends sharing one WGSL kernel: a software compute-shader BVH traversal and a hardware ray-query path, selected automatically at runtime (the hardware path is used when the GPU supports it, otherwise it falls back to the compute backend).
  - Two-level (instanced) BVH so instanced scene nodes are traced once per mesh.
  - Unified PBR/BSDF surface model (diffuse / metal / glass), per-object materials and textures, area-light next-event estimation with multiple-importance sampling, thin-lens depth of field, and image-based lighting from an equirectangular HDRI.
  - Alpha (coverage) transparency; ambient acts as a uniform fill light; the window background color is shown on directly-seen ray misses without lighting the scene.
  - Edge-aware à-trous denoiser with first-hit albedo/normal guides (`RayTracer::set_denoise`).
  - BSDF setters on `SceneNode3d` (`set_metallic`, `set_roughness`, `set_emissive`, …).
  - Examples: `raytracing`, `raytracing_bsdf`, `raytracing_denoise`, `raytracing_offscreen`, `raytracing_transparency`.

### HDR rendering pipeline

- The rasterizer now renders into a linear `Rgba16Float` **HDR film** and resolves it with a configurable tonemap operator (`Window::set_tonemap` / `set_exposure`).
  - Operators: `None`, `Aces`, `Reinhard`, `AgX`, `Neutral` (Khronos PBR Neutral, the default), and `TonyMcMapface` (baked CC0 LUT). The same operator applies to the path tracer's resolve.
  - Physically-weighted **bloom** on the HDR film (`Window::set_bloom_enabled` and related settings).
  - Weighted-blended **order-independent transparency** for the rasterizer (correct blending of overlapping transparent surfaces without sorting).
  - Examples: `hdr_bloom`, `tonemapping`, `transparency`.

### Real-time shadows

- Added real-time **shadow mapping** for directional, spot and point lights, applied in the PBR lighting pass.
  - Directional lights use **cascaded shadow maps** (the camera frustum is split logarithmically, each cascade fit with a rotation-invariant, texel-snapped projection derived from the camera so shadows don't shimmer or degrade with scene size, and cascades are cross-faded across boundaries) for crisp near shadows with bounded far coverage.
  - Spot lights use a perspective map; point lights an unrolled cube map.
  - Castaño 2013 optimized PCF (tent-weighted 9-tap) for smooth, crisp edges.
  - Configurable: `Window::set_shadows_enabled` / `set_shadow_resolution`, plus cascade count, shadow distance, first-cascade bound and depth bias on the shadow mapper. Per-light `Light::with_casts_shadows`.
  - Example: `shadows`.

### Auxiliary render outputs (AOVs)

- Added auxiliary render outputs produced by re-rendering the scene with dedicated materials (no path tracer required): linear **depth**, surface **normals**, and per-object **segmentation** ids (with a colorized variant).
  - `Window::snap_depth` / `snap_normals` / `snap_segmentation` / `snap_segmentation_colored`, a per-object segmentation id on `Object3d`, and an `aov` example.

# v0.42.0

## Breaking Changes

- Bumped `glamx` dependency: 0.2 → 0.3. ([#384](https://github.com/dimforge/kiss3d/pull/384))

## New Features

### Off-screen Rendering ([#382](https://github.com/dimforge/kiss3d/pull/382))

- Added `OffscreenSurface`: a truly headless render target with no window and no event loop — works on CI, servers and other environments without a display server (native only).
  - `OffscreenSurface::new(width, height)` / `with_setup(width, height, CanvasSetup)`
  - `render_3d` / `render_2d` / `render` — share the same scene graph, cameras, lights and materials as `Window`
  - `render_image_3d` — render a frame and capture it in one call
  - `snap`, `snap_rect`, `snap_image`, `resize`, `size`, `width`, `height`, `set_background_color`
- Hidden windows (`Window::new_hidden*`) now render into an off-screen texture, so `snap*` and the `recording` feature work on them too. ([#381](https://github.com/dimforge/kiss3d/pull/381))
- Added the `offscreen` example.

## Bug Fixes

- Fixed the first frame occasionally failing to render. A freshly created window — particularly on macOS — may need the event loop to be pumped a few times before its surface becomes presentable; surface acquisition now retries during a short startup grace period before giving up, then skips transient failures immediately on subsequent frames. ([#381](https://github.com/dimforge/kiss3d/pull/381))
- Ensured the selected surface format is supported by the device features. ([#379](https://github.com/dimforge/kiss3d/pull/379))
- Replaced stray `println!` / `eprintln!` calls in the rendering path and the OBJ/MTL loaders with `log` macros. ([#381](https://github.com/dimforge/kiss3d/pull/381))

# v0.41.0

## Breaking Changes

- Removed the `parry` feature flag and `parry3d` dependency to avoid circular dependencies when publishing.
  `SceneNode3d::trimesh`/`add_trimesh` and `MeshManager3d::add_trimesh` now take `(Vec<Vec3>, Vec<[u32; 3]>, ...)` instead of a `parry3d::shape::TriMesh`. The `From<TriMesh> for RenderMesh` conversion and the `parry3d` re-export are removed.
- `CanvasSetup` no longer implements `Copy` (now contains a `String` field) and has a new required field `canvas_id: String`. Use `..Default::default()` to fill it in. ([#372](https://github.com/dimforge/kiss3d/pull/372))
- `FixedView2d::new()` now takes `(CoordinateSystem2d, bool)` parameters instead of no arguments. Use `FixedView2d::default()` for the previous behavior. ([#354](https://github.com/dimforge/kiss3d/pull/354))
- Removed the `decomp` example (depended on `parry`).
- Bumped dependencies: `wgpu` 27 → 29, `glamx` 0.1 → 0.2, `egui`/`egui-wgpu` 0.33 → 0.34, `getrandom` 0.3 → 0.4, `oneshot` 0.1 → 0.2, `rand` (dev) 0.9 → 0.10.

## New Features

- `FixedView2d`: added `CoordinateSystem2d` enum with `CenterUp` (default, unchanged) and `TopLeftDown` (top-left origin, Y-down) coordinate systems, and a configurable `apply_hidpi` flag. ([#354](https://github.com/dimforge/kiss3d/pull/354))
- Added new `dda_raycast2d` example demonstrating 2D ray casting with the top-left coordinate system. ([#354](https://github.com/dimforge/kiss3d/pull/354))
- `Window::new_with_window_attributes()`: create a window from a `winit::window::WindowAttributes` for fine-grained control. ([#364](https://github.com/dimforge/kiss3d/pull/364))
- `Window::new_hidden_with_size()`: create a hidden window with custom dimensions. ([#365](https://github.com/dimforge/kiss3d/pull/365))
- `Window::rebind_close_key()` / `rebind_close_modifiers()`: customize or disable the window-close keybinding (default: Escape). ([#367](https://github.com/dimforge/kiss3d/pull/367))
- `PanZoomCamera2d`: added `zoom_step()` / `set_zoom_step()` ([#362](https://github.com/dimforge/kiss3d/pull/362)), and `rebind_drag_modifier()` / `rebind_zoom_modifier()` for modifier-gated drag and zoom. ([#360](https://github.com/dimforge/kiss3d/pull/360))
- `OrbitCamera3d`: added `fov()` / `set_fov()`. ([#361](https://github.com/dimforge/kiss3d/pull/361))
- Implemented `Default` for `CanvasSetup`. ([#372](https://github.com/dimforge/kiss3d/pull/372))

# v0.40.0

## Breaking Changes

- Switched to parry 0.26.0.

### SceneNode3d and SceneNode2d: Recursive vs Non-Recursive Methods

Methods that previously modified both a node and all its descendants now only modify the current node.
Use the new `_recursive` suffix variants for the previous behavior.

**Renamed methods (now non-recursive by default):**

`SceneNode3d`:
- `set_material`, `set_material_with_name`
- `set_color`, `set_texture`, `set_texture_from_file`, `set_texture_from_memory`, `set_texture_with_name`
- `set_lines_width`, `set_lines_color`, `set_points_size`, `set_points_color`
- `set_surface_rendering_activation`, `enable_backface_culling`
- `set_local_scale`, `set_visible`
- `set_metallic`, `set_roughness`, `set_emissive`
- `set_normal_map`, `set_normal_map_from_file`, `set_normal_map_from_memory`, `set_normal_map_with_name`
- `set_ao_map`, `set_ao_map_from_file`, `set_ao_map_from_memory`, `set_ao_map_with_name`
- `set_emissive_map`, `set_emissive_map_from_file`, `set_emissive_map_from_memory`, `set_emissive_map_with_name`
- `modify_vertices`, `read_vertices`, `recompute_normals`, `modify_normals`, `read_normals`
- `modify_uvs`, `read_uvs`, `modify_faces`, `read_faces`

`SceneNode2d`:
- `set_material`, `set_material_with_name`
- `set_color`, `set_texture`, `set_texture_from_file`, `set_texture_from_memory`, `set_texture_with_name`
- `set_lines_width`, `set_lines_color`, `set_points_size`, `set_points_color`
- `set_surface_rendering_activation`
- `set_local_scale`, `set_visible`
- `modify_vertices`, `read_vertices`, `modify_uvs`, `read_uvs`, `modify_faces`, `read_faces`

**New recursive variants:**
All the above methods now have `_recursive` suffix versions (e.g., `set_color_recursive`) that apply to the node and all descendants.

**Helper method renames:**
- `apply_to_objects_mut` → `apply_to_objects_mut_recursive` / `apply_to_object_mut` (new)
- `apply_to_objects` → `apply_to_objects_recursive` / `apply_to_object` (new)
- `apply_to_scene_nodes_mut` → `apply_to_scene_nodes_mut_recursive`
- `apply_to_scene_nodes` → `apply_to_scene_nodes_recursive`

# v0.39.1

Update website links in documentations.

# v0.39.0

Major API overhaul: scene separation from window, glam math library, simplified transform API, and 2D/3D naming conventions.

## Breaking Changes

### Scene Separation from Window
- **Scenes are no longer owned by the Window** - Create scenes independently and pass them to render
- **New render methods**: `window.render_3d(&mut scene, &mut camera)` and `window.render_2d(&mut scene, &mut camera)`
- **Removed**: `window.add_cube()`, `window.add_sphere()`, etc. - use `scene.add_cube()` instead
- **Removed**: `window.scene()` and `window.scene_mut()` - manage scenes directly
- Cameras must now be created and managed by user code

### 3D Type Renaming
- `SceneNode` → `SceneNode3d`
- `Object` → `Object3d`
- `GpuMesh` → `GpuMesh3d`
- `MeshManager` → `MeshManager3d`
- `MaterialManager` → `MaterialManager3d`
- `PointRenderer` → `PointRenderer3d`
- `PolylineRenderer` → `PolylineRenderer3d`
- `Camera` trait → `Camera3d` trait

### Math Library: nalgebra → glam
- **Switched** from `nalgebra` to `glamx` (glam wrapper) for all public APIs
- Key type changes:
  - `Point3<f32>` → `Vec3`
  - `Vector3<f32>` → `Vec3`
  - `UnitQuaternion<f32>` → `Quat`
  - `Translation3<f32>` → `Vec3`
  - `Isometry3<f32>` → `Pose3`
  - `Point2<f32>` / `Vector2<f32>` → `Vec2`
  - `UnitComplex<f32>` → `f32` (just use angle in radians directly)
- Common conversions:
  - `Vector3::y_axis()` → `Vec3::Y`
  - `Point3::origin()` → `Vec3::ZERO`
  - `UnitQuaternion::from_axis_angle(&Vector3::y_axis(), angle)` → `Quat::from_axis_angle(Vec3::Y, angle)`

### Simplified Transform API
- `prepend_to_local_rotation(&rot)` → `rotate(rot)`
- `prepend_to_local_translation(&t)` → `translate(t)`
- `set_local_rotation(r)` → `set_rotation(r)`
- `set_local_translation(t)` → `set_position(t)`
- `local_rotation()` → `rotation()`
- `local_translation()` → `position()`
- Rotation values passed by value, not reference

### 2D API Renaming ("planar" → "2d")
- `PlanarSceneNode` → `SceneNode2d`
- `PlanarCamera` → `Camera2d`
- `FixedView` (planar) → `FixedView2d`
- `Sidescroll` → `PanZoomCamera2d`
- `draw_planar_line()` → `draw_line_2d()`
- `draw_planar_point()` → `draw_point_2d()`
- `add_rectangle()` / `add_circle()` now on `SceneNode2d`
- Modules renamed: `planar_camera` → `camera2d`, `planar_polyline_renderer` → `polyline_renderer2d`

### Camera Renaming
- `ArcBall` → `OrbitCamera3d`
- `FirstPerson` → `FirstPersonCamera3d`
- `FirstPersonStereo` → `FirstPersonStereoCamera3d`
- `FixedView` → `FixedViewCamera3d`

### Color API
- Colors now use `[f32; 3]` arrays instead of `Point3<f32>`
- `set_color(r, g, b)` now takes a `[f32; 3]` and you can use color constants directly: `set_color(RED)`
- `set_lines_color(Some(Point3::new(1.0, 0.0, 0.0)))` → `set_lines_color(Some(RED))`
- New `color` module with CSS named color constants (re-exported in prelude)

### parry3d Now Optional
- `parry3d` moved behind `parry` feature flag
- `parry3d` now uses glam directly (no nalgebra conversion needed)
- `add_trimesh()` requires `parry` feature
- Examples `procedural` and `decomp` require `--features parry`

### Lighting API
- **Replaced** `Light::Absolute(Point3)` and `Light::StickToCamera` enum with new `Light` struct
- **Removed** `window.set_light()` - use `scene.add_light()` instead
- Lights are now scene nodes, not window-level configuration

### Other Breaking Changes
- `SceneNode::new_empty()` → `SceneNode3d::empty()`
- `SceneNode::unlink()` → `SceneNode3d::detach()`
- Index buffers always use `u32` (removed `vertex_index_u32` feature)
- `instant` crate replaced with `web_time`
- Camera modules merged: `camera2d` and `camera3d` now under single `camera` module
- **Removed** `Window::set_frame_limit()` method
- `set_background_color(r, g, b)` → `set_background_color(Color)`
- `draw_line(a, b, color, width)` → `draw_line(a, b, color, width, perspective)`

## Migration Guide

### Basic 3D scene (before):
```rust
use kiss3d::window::Window;
use nalgebra::{UnitQuaternion, Vector3};

#[kiss3d::main]
async fn main() {
    let mut window = Window::new("Example").await;
    let mut cube = window.add_cube(1.0, 1.0, 1.0);
    cube.set_color(1.0, 0.0, 0.0);

    let rot = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 0.01);
    while window.render().await {
        cube.prepend_to_local_rotation(&rot);
    }
}
```

### Basic 3D scene (after):
```rust
use kiss3d::prelude::*;

#[kiss3d::main]
async fn main() {
    let mut window = Window::new("Example").await;
    let mut camera = OrbitCamera3d::default();
    let mut scene = SceneNode3d::empty();

    let mut cube = scene.add_cube(1.0, 1.0, 1.0);
    cube.set_color(RED);

    let rot = Quat::from_axis_angle(Vec3::Y, 0.01);
    while window.render_3d(&mut scene, &mut camera).await {
        cube.rotate(rot);
    }
}
```

### Basic 2D scene (before):
```rust
use kiss3d::window::Window;
use nalgebra::UnitComplex;

let mut window = Window::new("2D").await;
let mut rect = window.add_rectangle(50.0, 100.0);
let rot = UnitComplex::new(0.01);
while window.render().await {
    rect.prepend_to_local_rotation(&rot);
}
```

### Basic 2D scene (after):
```rust
use kiss3d::prelude::*;

let mut window = Window::new("2D").await;
let mut camera = PanZoomCamera2d::default();
let mut scene = SceneNode2d::empty();

let mut rect = scene.add_rectangle(50.0, 100.0);
while window.render_2d(&mut scene, &mut camera).await {
    rect.rotate(0.01);
}
```

## New Features

### Multiple Lights Support
- Scene now supports up to 8 lights (instead of just one)
- **New light types**: `Light::point()`, `Light::directional()`, `Light::spot()`
- Lights attach to scene nodes via `scene.add_light(light)`
- Convenience methods: `add_point_light()`, `add_directional_light()`, `add_spot_light()`
- Lights inherit transforms from parent scene nodes
- Light properties: `color`, `intensity`, `enabled`, `attenuation_radius`
- Builder pattern: `Light::point(100.0).with_color(RED).with_intensity(5.0)`

### Ambient Light Control
- `window.set_ambient(f32)` - set ambient light intensity
- `window.ambient()` - get current ambient light intensity

### Color Module
- New `kiss3d::color` module with all CSS named colors
- Example: `color::RED`, `color::LIME_GREEN`, `color::STEEL_BLUE`
- New `Color` struct (alias of `Rgba<f32>`) for colors with alpha channel

### Subdivision Control for Primitives
- `add_sphere_with_subdiv(r, ntheta, nphi)` - control sphere tessellation
- `add_cone_with_subdiv(r, h, nsubdiv)` - control cone segments
- `add_cylinder_with_subdiv(r, h, nsubdiv)` - control cylinder segments
- `add_capsule_with_subdiv(r, h, ntheta, nphi)` - control capsule tessellation

### Optional Serde Support
- New `serde` feature flag for serialization support
- Enable with: `kiss3d = { version = "0.39", features = ["serde"] }`

### Default Cameras
- `OrbitCamera3d::default()` - starts at (0, 0, -2) looking at origin
- `PanZoomCamera2d::default()` - centered at origin with 2x zoom

### Multi-Window Support Improvements
- Better handling of multiple windows in the same application

### Line Rendering
- `draw_line()` now takes a `perspective` parameter to control size scaling with distance
- 2D lines now render on top of 2D surfaces

---

# v0.38.0

Switch from OpenGL (glow/glutin) to wgpu for cross-platform GPU support.

## Breaking Changes

### Graphics Backend
- **Replaced** OpenGL backend (glow/glutin) with wgpu
- `Window::new()` is now async: `Window::new("Title").await`
- Shaders switched from GLSL to WGSL (`.vert`/`.frag` → `.wgsl`)

### Line Rendering API
- **Replaced** `LineRenderer` with `PolylineRenderer`
- **Replaced** `PlanarLineRenderer` with `PlanarPolylineRenderer`
- **Removed** `set_line_width()` - width is now per-line
- **Changed** `draw_line(a, b, color)` → `draw_line(a, b, color, width)`
- **Changed** `draw_planar_line(a, b, color)` → `draw_planar_line(a, b, color, width)`
- **Added** `Polyline` struct with builder pattern for multi-segment lines
- **Added** `PlanarPolyline` struct for 2D multi-segment lines
- **Added** `draw_polyline(&Polyline)` and `draw_planar_polyline(&PlanarPolyline)`

### Point Rendering API
- **Removed** `set_point_size()` - size is now per-point via `draw_point(pt, color, size)`

### Removed Types
- `Effect` (shader programs now use wgpu pipelines)
- `GLPrimitive`, `gl_context` module
- `line_renderer` module (use `polyline_renderer`)
- `planar_line_renderer` module (use `planar_polyline_renderer`)

### Dependencies
- **Removed**: `glow`, `glutin`, `glutin-winit`, `egui_glow`
- **Added**: `wgpu`, `bytemuck`, `log`
- **Changed**: `egui_glow` → `egui-wgpu`

## New Features

### Video Recording (`recording` feature)
- `begin_recording()` / `begin_recording_with_config(RecordingConfig)`
- `end_recording(path, fps)` - encodes to MP4
- `pause_recording()` / `resume_recording()`
- `is_recording()` / `is_recording_paused()`
- `RecordingConfig` with `frame_skip` option
- Requires ffmpeg libraries at runtime

### Polyline Rendering
- `Polyline::new(vertices)` with builder methods:
  - `.with_color(r, g, b)`
  - `.with_width(width)`
  - `.with_perspective(bool)`
  - `.with_depth_bias(bias)`
  - `.with_transform(Isometry3)`
- `PlanarPolyline::new(vertices)` with similar builder API

### Other
- `snap_image()` returns `ImageBuffer<Rgb<u8>, Vec<u8>>` directly

---

# v0.37.2

- Fix the egui UI not rendering if the display's hidpi factor is exactly 1.0.

# v0.37.1

- Improved documentations.
- Fix issue where lighting would not behave properly when an object is rotated through the instancing deformation matrix.
- Implement `Default` for `ArcBall`.

# v0.37.0

This release introduces async rendering support for better cross-platform compatibility (especially WASM), replaces the deprecated conrod UI library with egui, and updates several key dependencies.

## Breaking Changes

### Async Rendering API
- **Removed** `State` trait and `render_loop` methods
- **Introduced** `#[kiss3d::main]` procedural macro for platform-agnostic entry points
- **Changed** `window.render()` to async `window.render().await`
- The async API automatically handles platform differences:
  - **Native**: Uses `pollster::block_on` (re-exported by kiss3d)
  - **WASM**: Uses `wasm_bindgen_futures::spawn_local` and integrates with browser's `requestAnimationFrame`

**Migration example**:
```rust
// Old (v0.36.0)
fn main() {
    let mut window = Window::new("Title");
    while window.render() {
        // render loop
    }
}

// New (v0.37.0)
#[kiss3d::main]
async fn main() {
    let mut window = Window::new("Title");
    while window.render().await {
        // render loop
    }
}
```

### UI Library Changes
- **Replaced** conrod with egui for UI rendering
- egui is now an optional feature (enabled with `features = ["egui"]`)
- UI examples require the `egui` feature flag: `cargo run --example ui --features egui`

### Dependency Updates
- **glutin**: Updated to 0.32 (native only)
- **glow**: Updated to 0.16
- **image**: Updated to 0.25
- **egui**: 0.32 (optional feature)
- **bitflags**: Updated to 2.x
- **rusttype**, **env_logger**: Version bumps

## New Features

### Async Rendering Support (#339)
- Cross-platform async rendering with `#[kiss3d::main]` macro
- Better WASM integration with browser event loop
- Automatic platform-specific runtime management
- No need to manually add `pollster` or `wasm-bindgen-futures` dependencies

### egui Integration (#340)
- Modern immediate mode GUI library replaces deprecated conrod
- Optional feature flag for users who don't need UI
- Updated UI examples demonstrating egui integration
- Better rendering performance and maintenance

### WASM Improvements
- Auto-create canvas element if it doesn't exist (WASM targets)
- Improved instancing examples compatible with WASM
- Better async integration with browser APIs

### New Examples
- `instancing2d.rs`: Demonstrates 2D instancing with multiple shapes
- `instancing3d.rs`: Demonstrates 3D instancing with transformations and colors

## Bug Fixes
- Fixed obj.rs example file not found error (#327)
- Adjusted arcball camera near/far clipping planes for better depth precision
- Fixed various warnings and compatibility issues

## Migration Guide

### Update your main function:
1. Add `#[kiss3d::main]` attribute
2. Make the function `async`
3. Add `.await` to `window.render()`

### If using UI features:
1. Enable the `egui` feature in Cargo.toml
2. Update UI code to use egui instead of conrod (if you were using conrod)

### Dependencies:
No changes needed to your Cargo.toml if you're only using kiss3d's public API. The async runtime dependencies are re-exported by kiss3d.

---

# v0.36.0

This changelog documents the changes between the `master` branch and the `nalgebra-parry` branch.

## Overview

This branch updates kiss3d to use the latest versions of nalgebra and parry3d, replacing the deprecated ncollide3d library. Additionally, it incorporates the procedural mesh generation capabilities directly into kiss3d.

## Breaking Changes

### Dependency Updates

**nalgebra: 0.30 → 0.33**
- Updated from nalgebra 0.30 to 0.33 for both main and dev dependencies
- This is a major version update that may affect user code depending on nalgebra types

**ncollide3d → parry3d**
- `ncollide3d 0.33` has been replaced by `parry3d 0.17`
- `ncollide2d 0.33` has been replaced by `parry2d 0.17` (dev dependency)
- parry3d is the successor to ncollide3d with improved APIs and maintenance

### API Changes

#### Type Renames
- `Mesh` → `GpuMesh`: The internal mesh type has been renamed to better reflect its purpose
- Methods now use `GpuMesh` instead of `Mesh` in return types and parameters

#### Procedural Module
- The procedural mesh generation module has been copied from ncollide3d into kiss3d at `src/procedural/`
- New types introduced:
  - `RenderMesh`: High-level mesh descriptor for procedural generation
  - `RenderPolyline`: Descriptor for polyline generation
  - `IndexBuffer`: Enum for unified or split index buffers

#### MeshManager Changes
- `MeshManager::add_trimesh()` now accepts `parry3d::shape::TriMesh` instead of `ncollide3d::procedural::TriMesh`
- New method: `MeshManager::add_render_mesh()` for adding `RenderMesh` objects
- Default shapes (sphere, cube, cone, cylinder) now use `add_render_mesh()` instead of `add_trimesh()`

#### SceneNode Changes
- `add_render_mesh()`: New method to add procedurally generated meshes
- `add_trimesh()`: Updated to accept `parry3d::shape::TriMesh`
- All geometry addition methods internally use the new `RenderMesh` type

## New Features

### Procedural Mesh Generation Module

A complete procedural mesh generation module has been added at `src/procedural/` (copied from ncollide):

#### Basic Shapes
- **Cuboids**: `unit_cuboid()`, `cuboid()`, `unit_rectangle()`, `rectangle()`
- **Spheres**: `unit_sphere()`, `sphere()`, `unit_hemisphere()`, `unit_circle()`, `circle()`
- **Cones**: `unit_cone()`, `cone()`
- **Cylinders**: `unit_cylinder()`, `cylinder()`
- **Capsules**: `capsule()`
- **Quads**: `unit_quad()`, `quad()`, `quad_with_vertices()`

#### Path Generation
- Path extrusion system for creating shapes from 2D paths
- Path caps: `ArrowheadCap`, `NoCap`
- `PolylinePath` and `PolylinePattern` for complex path-based shapes

#### Utilities
- Bézier curve and surface generation
- Mesh manipulation utilities
- Normal and tangent computation

#### RenderMesh Type
The new `RenderMesh` type provides:
- Vertex coordinates, normals, UVs
- Flexible index buffers (unified or split per-primitive type)
- Conversion to/from `parry3d::shape::TriMesh`
- Direct addition to scenes via `SceneNode::add_render_mesh()`

## Migration Guide

### For Library Users

1. **Update Cargo.toml dependencies**:
```toml
[dependencies]
nalgebra = "0.33"
parry3d = "0.17"  # if using directly
```

2. **Update imports**:
```rust
// Replace ncollide3d with parry3d
use parry3d::shape::TriMesh;
use parry3d::transformation;

// Use kiss3d's procedural module
use kiss3d::procedural;
```

3. **Update mesh creation**:
```rust
// Old approach
use ncollide3d::procedural;
let mesh = procedural::unit_sphere(50, 50, true);

// New approach
use kiss3d::procedural;
let mesh = procedural::unit_sphere(50, 50, true);
window.add_render_mesh(mesh, scale);
```

4. **Update decomposition code** (if using VHACD):
```rust
// Old
use ncollide3d::transformation::HACD;

// New
use parry3d::transformation;
use parry3d::transformation::vhacd::VHACDParameters;
```

### Internal Changes

- Shader version pragma updated in vertex shaders
- Matrix and vector types now use nalgebra 0.33 conventions
- Material trait implementations updated for new type signatures
- OBJ loader updated to work with `GpuMesh` instead of `Mesh`

## File Changes Summary

- **41 files changed**: 2,423 insertions(+), 176 deletions(-)
- **New files**: Entire `src/procedural/` module (~2,000 lines)
- **Modified core files**:
  - `Cargo.toml`: Dependency updates
  - `src/lib.rs`: Re-export parry3d instead of ncollide3d
  - `src/resource/mesh_manager.rs`: Updated for `GpuMesh` and new procedural module
  - `src/scene/scene_node.rs`: New methods for `RenderMesh`
  - Multiple example files updated to demonstrate new API

## Examples Updated

- `custom_material.rs`: Updated imports and mesh handling
- `custom_mesh.rs`: Updated to use new mesh types
- `custom_mesh_shared.rs`: Updated to use new mesh types
- `decomp.rs`: Updated to use parry3d's VHACD implementation
- `procedural.rs`: Updated to demonstrate procedural module usage

## Compatibility Notes

- This is a breaking change that requires updating user code
- The API surface is similar but not identical to the ncollide-based version
- parry3d has better maintained and more feature-rich than ncollide3d
- The procedural module is now part of kiss3d, eliminating a dependency

## Benefits

1. **Up-to-date dependencies**: Latest nalgebra and parry3d versions with bug fixes and improvements
2. **Simplified dependency tree**: Procedural generation now built-in to kiss3d
3. **Better maintenance**: parry3d is actively maintained, unlike ncollide3d
4. **More control**: Having procedural generation in-tree allows for kiss3d-specific optimizations

## Testing

All existing tests pass with the new dependencies. Examples have been updated and verified to work correctly.
