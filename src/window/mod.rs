//! The window, and things to handle the rendering loop and events.

mod access;
mod aov;
mod canvas;
mod drawing;
#[cfg(feature = "egui")]
mod egui_integration;
mod events;
#[cfg(feature = "egui")]
mod inspector;
#[cfg(target_os = "ios")]
mod ios;
#[cfg(target_os = "ios")]
mod ios_text;
mod offscreen;
#[cfg(feature = "recording")]
mod recording;
mod rendering;
mod screenshot;
#[cfg(any(target_os = "ios", test))]
mod text_document;
#[cfg(target_arch = "wasm32")]
mod web_text;
mod wgpu_canvas;
mod window;
mod window_cache;

#[cfg(feature = "egui")]
pub use access::AccessEvent;
pub use canvas::{Canvas, CanvasSetup, NumSamples};
#[cfg(feature = "egui")]
pub use inspector::{Inspector, InspectorTab};
#[cfg(target_os = "ios")]
pub use ios::{run_ios, take_launch_url};
pub use offscreen::OffscreenSurface;
#[cfg(feature = "recording")]
pub use recording::RecordingConfig;
#[cfg(target_os = "android")]
pub use wgpu_canvas::{init_android, set_android_text_input};
pub use wgpu_canvas::{Waker, WgpuCanvas};
pub use window::Window;
pub(crate) use window_cache::WINDOW_CACHE;
