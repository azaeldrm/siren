// SPDX-License-Identifier: MIT

//! Dynamic Vulkan loader (`dlopen`) and fast GPU availability probe.

use std::ffi::{CStr, CString, c_void};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use siren_core::{SirenError, SirenResult};

#[cfg(all(not(target_os = "android"), target_os = "linux"))]
use crate::ffi::RTLD_NODELETE;
#[cfg(target_os = "android")]
use crate::ffi::dlclose;
use crate::ffi::{
    PfnCreateInstance, PfnDestroyInstance, PfnEnumeratePhysicalDevices, PfnGetInstanceProcAddr,
    PfnGetPhysicalDeviceProperties, PfnGetPhysicalDeviceQueueFamilyProperties, RTLD_LOCAL,
    RTLD_NOW, VK_PHYSICAL_DEVICE_TYPE_CPU, VK_QUEUE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_APPLICATION_INFO, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, VK_SUCCESS,
    VkApplicationInfo, VkInstance, VkInstanceCreateInfo, VkPhysicalDeviceProperties,
    VkQueueFamilyProperties, dlerror, dlopen, dlsym, load_vk_proc, vk_make_api_version,
};

#[cfg(target_os = "android")]
const VULKAN_LIB_CANDIDATES: &[&str] = &["libvulkan.so"];
#[cfg(not(target_os = "android"))]
const VULKAN_LIB_CANDIDATES: &[&str] = &["libvulkan.so", "libvulkan.so.1"];

static VULKAN_LIB_OPEN_ATTEMPTS: AtomicUsize = AtomicUsize::new(0);

/// Returns the total number of Vulkan shared-library `dlopen` attempts in this process.
///
/// Useful in tests verifying that non-GPU routes and GPU-skipped loads never touch the driver.
pub fn library_open_count() -> usize {
    VULKAN_LIB_OPEN_ATTEMPTS.load(Ordering::Acquire)
}

/// Loaded Vulkan loader library handle exposing `vkGetInstanceProcAddr`.
pub struct VulkanLibrary {
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    handle: *mut c_void,
    pub(crate) get_instance_proc_addr: PfnGetInstanceProcAddr,
}

// SAFETY: `dlopen` handles and `vkGetInstanceProcAddr` are process-global and thread-safe.
unsafe impl Send for VulkanLibrary {}
// SAFETY: `dlopen` handles and `vkGetInstanceProcAddr` are process-global and thread-safe.
unsafe impl Sync for VulkanLibrary {}

impl Drop for VulkanLibrary {
    fn drop(&mut self) {
        #[cfg(target_os = "android")]
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `dlopen` and is dropped once.
            unsafe {
                let _ = dlclose(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

fn dlopen_flags() -> std::ffi::c_int {
    #[cfg(all(not(target_os = "android"), target_os = "linux"))]
    {
        // Keep the Vulkan loader and ICD mapped on desktop Linux to avoid
        // teardown crashes across repeated context lifecycles.
        RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE
    }
    #[cfg(not(all(not(target_os = "android"), target_os = "linux")))]
    {
        RTLD_NOW | RTLD_LOCAL
    }
}

fn last_dlerror() -> String {
    // SAFETY: `dlerror` returns either null or a NUL-terminated C string.
    let ptr = unsafe { dlerror() };
    if ptr.is_null() {
        return "unknown error".to_string();
    }
    // SAFETY: `ptr` is non-null and NUL-terminated per POSIX `dlerror` contract.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

/// Opens a specific Vulkan shared library by name.
///
/// Returns `SirenStatus::HardwareFailed` if the library or `vkGetInstanceProcAddr` cannot be loaded.
pub fn open_library_named(name: &str) -> SirenResult<VulkanLibrary> {
    VULKAN_LIB_OPEN_ATTEMPTS.fetch_add(1, Ordering::AcqRel);
    let c_name = CString::new(name)
        .map_err(|_| SirenError::invalid_use(format!("vulkan: invalid library name '{name}'")))?;
    // SAFETY: `c_name` is a valid NUL-terminated string.
    let handle = unsafe { dlopen(c_name.as_ptr(), dlopen_flags()) };
    if handle.is_null() {
        return Err(SirenError::hardware_failed(format!(
            "vulkan: dlopen('{name}') failed: {}",
            last_dlerror()
        )));
    }

    let sym = c"vkGetInstanceProcAddr";
    // SAFETY: `handle` is a valid handle returned by `dlopen`; `sym` is NUL-terminated.
    let gipa_ptr = unsafe { dlsym(handle, sym.as_ptr()) };
    if gipa_ptr.is_null() {
        #[cfg(target_os = "android")]
        // SAFETY: `handle` was returned by `dlopen` and will not be used again.
        unsafe {
            let _ = dlclose(handle);
        }
        return Err(SirenError::hardware_failed(format!(
            "vulkan: dlsym('vkGetInstanceProcAddr') failed in '{name}': {}",
            last_dlerror()
        )));
    }

    // SAFETY: `vkGetInstanceProcAddr` matches `PfnGetInstanceProcAddr` per Vulkan C ABI.
    let get_instance_proc_addr: PfnGetInstanceProcAddr = unsafe { std::mem::transmute(gipa_ptr) };

    Ok(VulkanLibrary {
        handle,
        get_instance_proc_addr,
    })
}

/// Opens the platform Vulkan loader library (`libvulkan.so`, plus `libvulkan.so.1` off Android).
pub fn open_library() -> SirenResult<VulkanLibrary> {
    let mut last_err = None;
    for candidate in VULKAN_LIB_CANDIDATES {
        match open_library_named(candidate) {
            Ok(lib) => return Ok(lib),
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err
        .unwrap_or_else(|| SirenError::hardware_failed("vulkan: no loader library candidate")))
}

struct InstanceGuard {
    instance: VkInstance,
    destroy: PfnDestroyInstance,
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        if !self.instance.is_null() {
            // SAFETY: `self.instance` was created by `vkCreateInstance` and is destroyed once.
            unsafe { (self.destroy)(self.instance, ptr::null()) };
            self.instance = ptr::null_mut();
        }
    }
}

/// Returns `true` for non-CPU Vulkan >= 1.1 physical devices with a compute queue family.
pub(crate) fn is_eligible_gpu_device(
    device_type: u32,
    api_version: u32,
    has_compute_queue: bool,
) -> bool {
    has_compute_queue
        && device_type != VK_PHYSICAL_DEVICE_TYPE_CPU
        && api_version >= vk_make_api_version(0, 1, 1, 0)
}

/// Fast, panic-free check that a Vulkan runtime with at least one compute-capable non-CPU GPU exists.
pub fn probe_gpu() -> bool {
    let Ok(lib) = open_library() else {
        return false;
    };
    let get_proc = lib.get_instance_proc_addr;

    // SAFETY: `vkCreateInstance` signature matches `PfnCreateInstance`.
    let Ok(create_instance) = (unsafe {
        load_vk_proc::<PfnCreateInstance>(get_proc, ptr::null_mut(), "vkCreateInstance")
    }) else {
        return false;
    };

    let app_name = c"siren-probe";
    let app_info = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: ptr::null(),
        p_application_name: app_name.as_ptr(),
        application_version: 1,
        p_engine_name: app_name.as_ptr(),
        engine_version: 1,
        api_version: vk_make_api_version(0, 1, 1, 0),
    };
    let ici = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        p_application_info: &app_info,
        enabled_layer_count: 0,
        pp_enabled_layer_names: ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: ptr::null(),
    };

    let mut instance: VkInstance = ptr::null_mut();
    // SAFETY: `ici` and `instance` are valid pointers for the duration of the call.
    let rc = unsafe { create_instance(&ici, ptr::null(), &mut instance) };
    if rc != VK_SUCCESS || instance.is_null() {
        return false;
    }

    // SAFETY: `vkDestroyInstance` signature matches `PfnDestroyInstance`.
    let Ok(destroy_instance) =
        (unsafe { load_vk_proc::<PfnDestroyInstance>(get_proc, instance, "vkDestroyInstance") })
    else {
        return false;
    };
    let _guard = InstanceGuard {
        instance,
        destroy: destroy_instance,
    };

    // SAFETY: Function signatures match Vulkan C ABI.
    let Ok(enum_phys) = (unsafe {
        load_vk_proc::<PfnEnumeratePhysicalDevices>(
            get_proc,
            instance,
            "vkEnumeratePhysicalDevices",
        )
    }) else {
        return false;
    };
    // SAFETY: Function signatures match Vulkan C ABI.
    let Ok(get_phys_props) = (unsafe {
        load_vk_proc::<PfnGetPhysicalDeviceProperties>(
            get_proc,
            instance,
            "vkGetPhysicalDeviceProperties",
        )
    }) else {
        return false;
    };
    // SAFETY: Function signatures match Vulkan C ABI.
    let Ok(get_qf_props) = (unsafe {
        load_vk_proc::<PfnGetPhysicalDeviceQueueFamilyProperties>(
            get_proc,
            instance,
            "vkGetPhysicalDeviceQueueFamilyProperties",
        )
    }) else {
        return false;
    };

    let mut dev_count = 0u32;
    // SAFETY: Valid instance; null array queries the count.
    if unsafe { enum_phys(instance, &mut dev_count, ptr::null_mut()) } != VK_SUCCESS
        || dev_count == 0
    {
        return false;
    }
    let mut devices = vec![ptr::null_mut(); dev_count as usize];
    // SAFETY: `devices` has space for `dev_count` elements.
    if unsafe { enum_phys(instance, &mut dev_count, devices.as_mut_ptr()) } != VK_SUCCESS {
        return false;
    }

    for &pd in &devices[..dev_count as usize] {
        let mut qf_count = 0u32;
        // SAFETY: Valid physical device; null array queries queue family count.
        unsafe { get_qf_props(pd, &mut qf_count, ptr::null_mut()) };
        if qf_count == 0 {
            continue;
        }
        let mut qfs = vec![VkQueueFamilyProperties::default(); qf_count as usize];
        // SAFETY: `qfs` has space for `qf_count` elements.
        unsafe { get_qf_props(pd, &mut qf_count, qfs.as_mut_ptr()) };
        let has_compute = qfs[..qf_count as usize]
            .iter()
            .any(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0);
        if !has_compute {
            continue;
        }
        // SAFETY: `VkPhysicalDeviceProperties` is a plain-old-data C struct.
        let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
        // SAFETY: Valid physical device and output struct pointer.
        unsafe { get_phys_props(pd, &mut props) };
        if is_eligible_gpu_device(props.device_type, props.api_version, has_compute) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::is_eligible_gpu_device;
    use crate::ffi::{
        VK_PHYSICAL_DEVICE_TYPE_CPU, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
        VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, VK_PHYSICAL_DEVICE_TYPE_OTHER,
        VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU, vk_make_api_version,
    };

    #[test]
    fn eligible_gpu_device_filters_cpu_and_vk10_and_no_compute() {
        let vk10 = vk_make_api_version(0, 1, 0, 99);
        let vk11 = vk_make_api_version(0, 1, 1, 0);
        let vk12 = vk_make_api_version(0, 1, 2, 0);
        let vk13 = vk_make_api_version(0, 1, 3, 0);

        // Software / CPU emulators must always be skipped.
        assert!(!is_eligible_gpu_device(
            VK_PHYSICAL_DEVICE_TYPE_CPU,
            vk13,
            true
        ));
        assert!(!is_eligible_gpu_device(
            VK_PHYSICAL_DEVICE_TYPE_CPU,
            vk11,
            true
        ));

        // Vulkan 1.0 devices must be skipped.
        assert!(!is_eligible_gpu_device(
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            vk10,
            true
        ));
        assert!(!is_eligible_gpu_device(
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
            vk10,
            true
        ));

        // Devices without a compute queue must be skipped.
        assert!(!is_eligible_gpu_device(
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            vk13,
            false
        ));

        // Real GPU types with Vulkan >= 1.1 + compute queue pass.
        assert!(is_eligible_gpu_device(
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            vk11,
            true
        ));
        assert!(is_eligible_gpu_device(
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
            vk12,
            true
        ));
        assert!(is_eligible_gpu_device(
            VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU,
            vk13,
            true
        ));
        assert!(is_eligible_gpu_device(
            VK_PHYSICAL_DEVICE_TYPE_OTHER,
            vk11,
            true
        ));
    }
}
