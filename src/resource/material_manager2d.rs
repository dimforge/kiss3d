//! A resource manager to load materials.

use crate::builtin::ObjectMaterial2d;
use crate::resource::Material2d;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

// Built on first use rather than by the thread-local itself, so a reset that
// finds none has nothing to build: its default material needs a live window.
thread_local!(static KEY_MATERIAL_MANAGER: RefCell<Option<MaterialManager2d>> = const { RefCell::new(None) });

/// The material manager.
///
/// Upon construction, it contains:
/// * the `object` material, used as the default to render objects.
/// * the `normals` material, used do display an object normals.
///
/// It keeps a cache of already-loaded materials. Note that this is only a cache, nothing more.
/// Thus, its usage is not required to load materials.
pub struct MaterialManager2d {
    default_material: Rc<RefCell<Box<dyn Material2d + 'static>>>,
    materials: HashMap<String, Rc<RefCell<Box<dyn Material2d + 'static>>>>,
}

impl Default for MaterialManager2d {
    fn default() -> Self {
        Self::new()
    }
}

impl MaterialManager2d {
    /// Creates a new material manager.
    pub fn new() -> MaterialManager2d {
        // load the default ObjectMaterial and the LineMaterial
        let mut materials = HashMap::new();

        let om = Rc::new(RefCell::new(
            Box::new(ObjectMaterial2d::new()) as Box<dyn Material2d + 'static>
        ));
        let _ = materials.insert("object".to_string(), om.clone());

        MaterialManager2d {
            default_material: om,
            materials,
        }
    }

    /// Mutably applies a function to the material manager.
    pub fn get_global_manager<T, F: FnMut(&mut MaterialManager2d) -> T>(mut f: F) -> T {
        KEY_MATERIAL_MANAGER.with(|manager| {
            f(manager
                .borrow_mut()
                .get_or_insert_with(MaterialManager2d::new))
        })
    }

    /// Gets the default material to draw objects.
    pub fn get_default(&self) -> Rc<RefCell<Box<dyn Material2d + 'static>>> {
        self.default_material.clone()
    }

    /// Get a material with the specified name. Returns `None` if the material is not registered.
    pub fn get(&mut self, name: &str) -> Option<Rc<RefCell<Box<dyn Material2d + 'static>>>> {
        self.materials.get(name).cloned()
    }

    /// Adds a material with the specified name to this cache.
    pub fn add(&mut self, material: Rc<RefCell<Box<dyn Material2d + 'static>>>, name: &str) {
        let _ = self.materials.insert(name.to_string(), material);
    }

    /// Removes a mesh from this cache.
    pub fn remove(&mut self, name: &str) {
        let _ = self.materials.remove(name);
    }

    /// Prepares all materials for a new frame.
    ///
    /// This clears internal buffers and prepares for accumulating new uniform data.
    /// Should be called at the start of each frame before any objects are prepared.
    pub fn begin_frame(&mut self) {
        for material in self.materials.values() {
            material.borrow_mut().begin_frame();
        }
    }

    /// Flushes all accumulated uniform data to the GPU.
    ///
    /// This should be called after all objects have been prepared (via
    /// `Material2d::prepare()`) and before rendering. It uploads the batched
    /// uniform data in a single operation.
    pub fn flush(&mut self) {
        for material in self.materials.values() {
            material.borrow_mut().flush();
        }
    }

    /// Resets the global material manager, releasing all GPU resources. The
    /// next use builds a fresh one.
    ///
    /// This should be called before thread-local storage destruction begins
    /// to avoid TLS access order issues with wgpu internals.
    pub fn reset_global_manager() {
        // Do not initialize an unused GPU manager while tearing down the context.
        // Taking the whole manager also releases its default material and allows
        // a later window on this thread to recreate resources on its new device.
        // Release the TLS borrow before running resource destructors.
        let resources = KEY_MATERIAL_MANAGER.with(|manager| manager.borrow_mut().take());
        drop(resources);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_releases_default_material_after_ending_tls_borrow() {
        use crate::camera::Camera2d;
        use crate::resource::{GpuData, GpuMesh2d, RenderContext2d};
        use crate::scene::{InstancesBuffer2d, ObjectData2d};
        use glamx::{Pose2, Vec2};
        use std::cell::Cell;

        struct DropProbe(Rc<Cell<bool>>);
        impl Drop for DropProbe {
            fn drop(&mut self) {
                // Custom materials may inspect the manager from their destructor.
                KEY_MATERIAL_MANAGER.with(|manager| assert!(manager.borrow_mut().is_none()));
                self.0.set(true);
            }
        }
        impl Material2d for DropProbe {
            fn create_gpu_data(&self) -> Box<dyn GpuData> {
                unreachable!()
            }
            fn render(
                &mut self,
                _: Pose2,
                _: Vec2,
                _: &mut dyn Camera2d,
                _: &ObjectData2d,
                _: &mut GpuMesh2d,
                _: &mut InstancesBuffer2d,
                _: &mut dyn GpuData,
                _: &mut wgpu::RenderPass<'_>,
                _: &RenderContext2d,
            ) {
                unreachable!()
            }
        }

        let dropped = Rc::new(Cell::new(false));
        KEY_MATERIAL_MANAGER.with(|manager| {
            *manager.borrow_mut() = Some(MaterialManager2d {
                default_material: Rc::new(RefCell::new(Box::new(DropProbe(dropped.clone())))),
                materials: HashMap::new(),
            });
        });
        MaterialManager2d::reset_global_manager();
        assert!(dropped.get());
        MaterialManager2d::reset_global_manager();
    }

    #[test]
    fn resetting_unused_manager_does_not_initialize_gpu_resources() {
        std::thread::spawn(|| {
            assert!(!crate::context::Context::is_initialized());
            MaterialManager2d::reset_global_manager();
            MaterialManager2d::reset_global_manager();
            KEY_MATERIAL_MANAGER.with(|manager| assert!(manager.borrow().is_none()));
            assert!(!crate::context::Context::is_initialized());
        })
        .join()
        .unwrap();
    }
}
