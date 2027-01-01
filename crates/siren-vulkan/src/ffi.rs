// SPDX-License-Identifier: MIT
// Adapted from Aegon (MIT)

//! Minimal Vulkan 1.1/1.2 C ABI types, constants, and dynamic loader primitives.

use std::ffi::{CString, c_char, c_int, c_void};

use siren_core::{SirenError, SirenResult};

pub(crate) const RTLD_NOW: c_int = 2;
pub(crate) const RTLD_LOCAL: c_int = 0;
#[cfg(all(not(target_os = "android"), target_os = "linux"))]
pub(crate) const RTLD_NODELETE: c_int = 0x1000;

// SAFETY: Standard POSIX dynamic loader entry points linked via libc.
unsafe extern "C" {
    pub(crate) fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    pub(crate) fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    pub(crate) fn dlerror() -> *const c_char;
    #[cfg(target_os = "android")]
    pub(crate) fn dlclose(handle: *mut c_void) -> c_int;
}

pub type VkResult = i32;
pub type VkBool32 = u32;
pub type VkFlags = u32;
pub type VkDeviceSize = u64;
pub type VkInstance = *mut c_void;
pub type VkPhysicalDevice = *mut c_void;
pub type VkDevice = *mut c_void;
pub type VkQueue = *mut c_void;
pub type VkCommandPool = u64;
pub type VkCommandBuffer = *mut c_void;
pub type VkBuffer = u64;
pub type VkBufferView = u64;
pub type VkDeviceMemory = u64;
pub type VkDescriptorSetLayout = u64;
pub type VkDescriptorPool = u64;
pub type VkDescriptorSet = u64;
pub type VkPipelineLayout = u64;
pub type VkShaderModule = u64;
pub type VkPipelineHandle = u64;
pub type VkPipelineCache = u64;
pub type VkFence = u64;
pub type VkQueryPool = u64;

// Vulkan result codes.
pub(crate) const VK_SUCCESS: VkResult = 0;
pub(crate) const VK_TIMEOUT: VkResult = 2;
pub(crate) const VK_ERROR_OUT_OF_HOST_MEMORY: VkResult = -1;
pub(crate) const VK_ERROR_OUT_OF_DEVICE_MEMORY: VkResult = -2;
pub(crate) const VK_ERROR_INITIALIZATION_FAILED: VkResult = -3;
pub(crate) const VK_ERROR_DEVICE_LOST: VkResult = -4;
pub(crate) const VK_ERROR_MEMORY_MAP_FAILED: VkResult = -5;
pub(crate) const VK_ERROR_EXTENSION_NOT_PRESENT: VkResult = -7;
pub(crate) const VK_ERROR_FEATURE_NOT_PRESENT: VkResult = -8;
pub(crate) const VK_ERROR_NOT_PERMITTED: VkResult = -1_000_174_001;

// Physical device types.
pub const VK_PHYSICAL_DEVICE_TYPE_OTHER: u32 = 0;
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub const VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: u32 = 3;
pub const VK_PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

// Structure types.
pub(crate) const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub(crate) const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub(crate) const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub(crate) const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub(crate) const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub(crate) const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub(crate) const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE: u32 = 6;
pub(crate) const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub(crate) const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
pub(crate) const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub(crate) const VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO: u32 = 13;
pub(crate) const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO: u32 = 17;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub(crate) const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub(crate) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub(crate) const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub(crate) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub(crate) const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub(crate) const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub(crate) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub(crate) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub(crate) const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1_000_059_001;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 =
    1_000_082_000;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: u32 = 1_000_083_000;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1_000_094_000;
pub(crate) const VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO: u32 = 1_000_174_000;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: u32 = 1_000_177_000;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: u32 =
    1_000_225_000;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO: u32 =
    1_000_225_001;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: u32 =
    1_000_225_002;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: u32 =
    1_000_280_000;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES: u32 =
    1_000_280_001;
pub(crate) const VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR: u32 = 1_000_506_001;

// Queue global priority values.
pub(crate) const VK_QUEUE_GLOBAL_PRIORITY_LOW: u32 = 128;
pub(crate) const VK_QUEUE_GLOBAL_PRIORITY_MEDIUM: u32 = 256;

// Query pool constants.
pub(crate) const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
pub(crate) const VK_QUERY_RESULT_64_BIT: VkFlags = 0x1;
pub(crate) const VK_QUERY_RESULT_WAIT_BIT: VkFlags = 0x2;

// Queue, buffer, memory, descriptor, pipeline, and sync flags.
pub(crate) const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x2;
pub(crate) const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x1;
pub(crate) const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x2;
pub(crate) const VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT: VkFlags = 0x4;
pub(crate) const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x20;
pub(crate) const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x1;
pub(crate) const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x2;
pub(crate) const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x4;
pub(crate) const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkFlags = 0x8;
pub(crate) const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x20;
pub const VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT: VkFlags = 0x2;
pub(crate) const VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: u32 = 4;
pub(crate) const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub(crate) const VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT: VkFlags = 0x0000_0010;
pub const VK_FORMAT_R16G16B16A16_SFLOAT: u32 = 97;
pub const VK_FORMAT_R32G32B32A32_UINT: u32 = 107;
pub const VK_FORMAT_R32G32B32A32_SFLOAT: u32 = 109;
pub(crate) const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub(crate) const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub(crate) const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 1;
pub(crate) const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 2;
pub(crate) const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: VkFlags = 0x0000_0001;
pub(crate) const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
pub(crate) const VK_PIPELINE_STAGE_TRANSFER_BIT: VkFlags = 0x0000_1000;
pub(crate) const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: VkFlags = 0x0000_2000;
pub(crate) const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
pub(crate) const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
pub(crate) const VK_ACCESS_TRANSFER_READ_BIT: VkFlags = 0x0000_0800;
pub(crate) const VK_ACCESS_TRANSFER_WRITE_BIT: VkFlags = 0x0000_1000;
pub(crate) const VK_WHOLE_SIZE: VkDeviceSize = !0u64;

pub const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

pub(crate) const fn vk_version_major(version: u32) -> u32 {
    (version >> 22) & 0x7f
}

pub(crate) const fn vk_version_minor(version: u32) -> u32 {
    (version >> 12) & 0x3ff
}

pub(crate) const fn vk_version_patch(version: u32) -> u32 {
    version & 0xfff
}

pub(crate) fn vk_result_name(rc: VkResult) -> &'static str {
    match rc {
        VK_SUCCESS => "VK_SUCCESS",
        VK_TIMEOUT => "VK_TIMEOUT",
        VK_ERROR_OUT_OF_HOST_MEMORY => "VK_ERROR_OUT_OF_HOST_MEMORY",
        VK_ERROR_OUT_OF_DEVICE_MEMORY => "VK_ERROR_OUT_OF_DEVICE_MEMORY",
        VK_ERROR_INITIALIZATION_FAILED => "VK_ERROR_INITIALIZATION_FAILED",
        VK_ERROR_DEVICE_LOST => "VK_ERROR_DEVICE_LOST",
        VK_ERROR_MEMORY_MAP_FAILED => "VK_ERROR_MEMORY_MAP_FAILED",
        VK_ERROR_EXTENSION_NOT_PRESENT => "VK_ERROR_EXTENSION_NOT_PRESENT",
        VK_ERROR_FEATURE_NOT_PRESENT => "VK_ERROR_FEATURE_NOT_PRESENT",
        VK_ERROR_NOT_PERMITTED => "VK_ERROR_NOT_PERMITTED",
        _ => "VK_ERROR_UNKNOWN",
    }
}

pub(crate) fn vk_result_to_error(rc: VkResult, op: &str) -> SirenError {
    let name = vk_result_name(rc);
    match rc {
        VK_ERROR_OUT_OF_HOST_MEMORY | VK_ERROR_OUT_OF_DEVICE_MEMORY => {
            SirenError::out_of_memory(format!("vulkan: {op} out of memory ({name}, rc={rc})"))
        }
        VK_ERROR_DEVICE_LOST => SirenError::hardware_failed(format!(
            "vulkan: device lost during {op} ({name}, rc={rc})"
        )),
        VK_TIMEOUT => SirenError::timeout(format!("vulkan: {op} timed out ({name}, rc={rc})")),
        _ => SirenError::hardware_failed(format!("vulkan: {op} failed ({name}, rc={rc})")),
    }
}

#[repr(C)]
pub(crate) struct VkApplicationInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) p_application_name: *const c_char,
    pub(crate) application_version: u32,
    pub(crate) p_engine_name: *const c_char,
    pub(crate) engine_version: u32,
    pub(crate) api_version: u32,
}

#[repr(C)]
pub(crate) struct VkInstanceCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) p_application_info: *const VkApplicationInfo,
    pub(crate) enabled_layer_count: u32,
    pub(crate) pp_enabled_layer_names: *const *const c_char,
    pub(crate) enabled_extension_count: u32,
    pub(crate) pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceProperties {
    pub(crate) api_version: u32,
    pub(crate) driver_version: u32,
    pub(crate) vendor_id: u32,
    pub(crate) device_id: u32,
    pub(crate) device_type: u32,
    pub(crate) device_name: [c_char; 256],
    pub(crate) pipeline_cache_uuid: [u8; 16],
    pub(crate) limits_raw: [u64; 63],
    pub(crate) sparse_raw: [u8; 20],
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceProperties2 {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) properties: VkPhysicalDeviceProperties,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceSubgroupProperties {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) subgroup_size: u32,
    pub(crate) supported_stages: VkFlags,
    pub(crate) supported_operations: VkFlags,
    pub(crate) quad_operations_in_all_stages: VkBool32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceSubgroupSizeControlProperties {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) min_subgroup_size: u32,
    pub(crate) max_subgroup_size: u32,
    pub(crate) max_compute_workgroup_subgroups: u32,
    pub(crate) required_subgroup_size_stages: VkFlags,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceSubgroupSizeControlFeatures {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) subgroup_size_control: VkBool32,
    pub(crate) compute_full_subgroups: VkBool32,
}

#[repr(C)]
pub(crate) struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) required_subgroup_size: u32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceShaderIntegerDotProductProperties {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) integer_dot_product_8bit_unsigned_accelerated: VkBool32,
    pub(crate) integer_dot_product_8bit_signed_accelerated: VkBool32,
    pub(crate) integer_dot_product_8bit_mixed_signedness_accelerated: VkBool32,
    pub(crate) integer_dot_product_4x8bit_packed_unsigned_accelerated: VkBool32,
    pub(crate) integer_dot_product_4x8bit_packed_signed_accelerated: VkBool32,
    pub(crate) integer_dot_product_4x8bit_packed_mixed_signedness_accelerated: VkBool32,
    pub(crate) rest: [VkBool32; 24],
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceFeatures2 {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) features: [VkBool32; 55],
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceShaderFloat16Int8Features {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) shader_float16: VkBool32,
    pub(crate) shader_int8: VkBool32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDevice16BitStorageFeatures {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) storage_buffer_16bit_access: VkBool32,
    pub(crate) uniform_and_storage_buffer_16bit_access: VkBool32,
    pub(crate) storage_push_constant_16: VkBool32,
    pub(crate) storage_input_output_16: VkBool32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDevice8BitStorageFeatures {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) storage_buffer_8bit_access: VkBool32,
    pub(crate) uniform_and_storage_buffer_8bit_access: VkBool32,
    pub(crate) storage_push_constant_8: VkBool32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) shader_integer_dot_product: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkCooperativeMatrixPropertiesKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) m_size: u32,
    pub(crate) n_size: u32,
    pub(crate) k_size: u32,
    pub(crate) a_type: u32,
    pub(crate) b_type: u32,
    pub(crate) c_type: u32,
    pub(crate) result_type: u32,
    pub(crate) saturating_accumulation: VkBool32,
    pub(crate) scope: u32,
}

#[repr(C)]
pub(crate) struct VkQueryPoolCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) query_type: u32,
    pub(crate) query_count: u32,
    pub(crate) pipeline_statistics: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkExtensionProperties {
    pub(crate) extension_name: [c_char; 256],
    pub(crate) spec_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct VkQueueFamilyProperties {
    pub(crate) queue_flags: VkFlags,
    pub(crate) queue_count: u32,
    pub(crate) timestamp_valid_bits: u32,
    pub(crate) min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct VkMemoryType {
    pub(crate) property_flags: VkFlags,
    pub(crate) heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct VkMemoryHeap {
    pub(crate) size: VkDeviceSize,
    pub(crate) flags: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct VkFormatProperties {
    pub(crate) linear_tiling_features: VkFlags,
    pub(crate) optimal_tiling_features: VkFlags,
    pub(crate) buffer_features: VkFlags,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceMemoryProperties {
    pub(crate) memory_type_count: u32,
    pub(crate) memory_types: [VkMemoryType; 32],
    pub(crate) memory_heap_count: u32,
    pub(crate) memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
pub(crate) struct VkDeviceQueueCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) queue_family_index: u32,
    pub(crate) queue_count: u32,
    pub(crate) p_queue_priorities: *const f32,
}

#[repr(C)]
pub(crate) struct VkDeviceQueueGlobalPriorityCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) global_priority: u32,
}

#[repr(C)]
pub(crate) struct VkDeviceCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) queue_create_info_count: u32,
    pub(crate) p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    pub(crate) enabled_layer_count: u32,
    pub(crate) pp_enabled_layer_names: *const *const c_char,
    pub(crate) enabled_extension_count: u32,
    pub(crate) pp_enabled_extension_names: *const *const c_char,
    pub(crate) p_enabled_features: *const c_void,
}

#[repr(C)]
pub(crate) struct VkBufferCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) size: VkDeviceSize,
    pub(crate) usage: VkFlags,
    pub(crate) sharing_mode: u32,
    pub(crate) queue_family_index_count: u32,
    pub(crate) p_queue_family_indices: *const u32,
}

#[repr(C)]
pub(crate) struct VkBufferViewCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) buffer: VkBuffer,
    pub(crate) format: u32,
    pub(crate) offset: VkDeviceSize,
    pub(crate) range: VkDeviceSize,
}

#[repr(C)]
#[derive(Default)]
pub(crate) struct VkMemoryRequirements {
    pub(crate) size: VkDeviceSize,
    pub(crate) alignment: VkDeviceSize,
    pub(crate) memory_type_bits: u32,
}

#[repr(C)]
pub(crate) struct VkMemoryAllocateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) allocation_size: VkDeviceSize,
    pub(crate) memory_type_index: u32,
}

#[repr(C)]
pub(crate) struct VkMappedMemoryRange {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) memory: VkDeviceMemory,
    pub(crate) offset: VkDeviceSize,
    pub(crate) size: VkDeviceSize,
}

#[repr(C)]
pub(crate) struct VkBufferCopy {
    pub(crate) src_offset: VkDeviceSize,
    pub(crate) dst_offset: VkDeviceSize,
    pub(crate) size: VkDeviceSize,
}

#[repr(C)]
pub(crate) struct VkShaderModuleCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) code_size: usize,
    pub(crate) p_code: *const u32,
}

#[repr(C)]
pub(crate) struct VkPipelineCacheCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) initial_data_size: usize,
    pub(crate) p_initial_data: *const c_void,
}

#[repr(C)]
pub(crate) struct VkDescriptorSetLayoutBinding {
    pub(crate) binding: u32,
    pub(crate) descriptor_type: u32,
    pub(crate) descriptor_count: u32,
    pub(crate) stage_flags: VkFlags,
    pub(crate) p_immutable_samplers: *const c_void,
}

#[repr(C)]
pub(crate) struct VkDescriptorSetLayoutCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) binding_count: u32,
    pub(crate) p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
pub(crate) struct VkPushConstantRange {
    pub(crate) stage_flags: VkFlags,
    pub(crate) offset: u32,
    pub(crate) size: u32,
}

#[repr(C)]
pub(crate) struct VkPipelineLayoutCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) set_layout_count: u32,
    pub(crate) p_set_layouts: *const VkDescriptorSetLayout,
    pub(crate) push_constant_range_count: u32,
    pub(crate) p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkSpecializationMapEntry {
    pub(crate) constant_id: u32,
    pub(crate) offset: u32,
    pub(crate) size: usize,
}

#[repr(C)]
pub(crate) struct VkSpecializationInfo {
    pub(crate) map_entry_count: u32,
    pub(crate) p_map_entries: *const VkSpecializationMapEntry,
    pub(crate) data_size: usize,
    pub(crate) p_data: *const c_void,
}

#[repr(C)]
pub(crate) struct VkPipelineShaderStageCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) stage: VkFlags,
    pub(crate) module: VkShaderModule,
    pub(crate) p_name: *const c_char,
    pub(crate) p_specialization_info: *const VkSpecializationInfo,
}

#[repr(C)]
pub(crate) struct VkComputePipelineCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) stage: VkPipelineShaderStageCreateInfo,
    pub(crate) layout: VkPipelineLayout,
    pub(crate) base_pipeline_handle: VkPipelineHandle,
    pub(crate) base_pipeline_index: i32,
}

#[repr(C)]
pub(crate) struct VkDescriptorPoolSize {
    pub(crate) ty: u32,
    pub(crate) descriptor_count: u32,
}

#[repr(C)]
pub(crate) struct VkDescriptorPoolCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) max_sets: u32,
    pub(crate) pool_size_count: u32,
    pub(crate) p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub(crate) struct VkDescriptorSetAllocateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) descriptor_pool: VkDescriptorPool,
    pub(crate) descriptor_set_count: u32,
    pub(crate) p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkDescriptorBufferInfo {
    pub(crate) buffer: VkBuffer,
    pub(crate) offset: VkDeviceSize,
    pub(crate) range: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkWriteDescriptorSet {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) dst_set: VkDescriptorSet,
    pub(crate) dst_binding: u32,
    pub(crate) dst_array_element: u32,
    pub(crate) descriptor_count: u32,
    pub(crate) descriptor_type: u32,
    pub(crate) p_image_info: *const c_void,
    pub(crate) p_buffer_info: *const VkDescriptorBufferInfo,
    pub(crate) p_texel_buffer_view: *const VkBufferView,
}

#[repr(C)]
pub(crate) struct VkCommandPoolCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) queue_family_index: u32,
}

#[repr(C)]
pub(crate) struct VkCommandBufferAllocateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) command_pool: VkCommandPool,
    pub(crate) level: u32,
    pub(crate) command_buffer_count: u32,
}

#[repr(C)]
pub(crate) struct VkCommandBufferBeginInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) p_inheritance_info: *const c_void,
}

#[repr(C)]
pub(crate) struct VkMemoryBarrier {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) src_access_mask: VkFlags,
    pub(crate) dst_access_mask: VkFlags,
}

#[repr(C)]
pub(crate) struct VkSubmitInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) wait_semaphore_count: u32,
    pub(crate) p_wait_semaphores: *const u64,
    pub(crate) p_wait_dst_stage_mask: *const VkFlags,
    pub(crate) command_buffer_count: u32,
    pub(crate) p_command_buffers: *const VkCommandBuffer,
    pub(crate) signal_semaphore_count: u32,
    pub(crate) p_signal_semaphores: *const u64,
}

#[repr(C)]
pub(crate) struct VkFenceCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
}

// Compile-time Vulkan C ABI layout assertions.
const _: () = {
    assert!(
        std::mem::offset_of!(VkPhysicalDeviceProperties, limits_raw) == 296,
        "VkPhysicalDeviceProperties::limits_raw must sit at offset 296"
    );
    assert!(
        std::mem::offset_of!(VkPhysicalDeviceProperties, sparse_raw)
            - std::mem::offset_of!(VkPhysicalDeviceProperties, limits_raw)
            == 504,
        "VkPhysicalDeviceLimits raw region must be 504 bytes"
    );
    assert!(
        std::mem::align_of::<VkPhysicalDeviceProperties>() == 8,
        "VkPhysicalDeviceProperties must be 8-byte aligned"
    );
    assert!(
        std::mem::size_of::<VkPhysicalDeviceProperties>() == 824,
        "VkPhysicalDeviceProperties must match Vulkan C ABI size (824 bytes)"
    );
    assert!(
        std::mem::size_of::<VkPhysicalDeviceProperties2>() == 840,
        "VkPhysicalDeviceProperties2 must be 840 bytes"
    );
    assert!(
        std::mem::size_of::<VkPhysicalDeviceSubgroupProperties>() == 32,
        "VkPhysicalDeviceSubgroupProperties must be 32 bytes"
    );
    assert!(
        std::mem::size_of::<VkPhysicalDevice16BitStorageFeatures>() == 32,
        "VkPhysicalDevice16BitStorageFeatures must be 32 bytes"
    );
    assert!(
        std::mem::size_of::<VkDeviceQueueGlobalPriorityCreateInfo>() == 24,
        "VkDeviceQueueGlobalPriorityCreateInfo must be 24 bytes"
    );
    assert!(
        std::mem::size_of::<VkDescriptorBufferInfo>() == 24,
        "VkDescriptorBufferInfo must be 24 bytes"
    );
    assert!(
        std::mem::size_of::<VkBufferCopy>() == 24,
        "VkBufferCopy must be 24 bytes"
    );
    assert!(
        std::mem::size_of::<VkMemoryRequirements>() == 24,
        "VkMemoryRequirements must be 24 bytes"
    );
    assert!(
        std::mem::size_of::<VkPhysicalDeviceSubgroupSizeControlProperties>() == 32,
        "VkPhysicalDeviceSubgroupSizeControlProperties must be 32 bytes"
    );
    assert!(
        std::mem::size_of::<VkPhysicalDevice8BitStorageFeatures>() == 32,
        "VkPhysicalDevice8BitStorageFeatures must be 32 bytes"
    );
    assert!(
        std::mem::size_of::<VkPhysicalDeviceShaderIntegerDotProductFeatures>() == 24,
        "VkPhysicalDeviceShaderIntegerDotProductFeatures must be 24 bytes"
    );
    assert!(
        std::mem::size_of::<VkPhysicalDeviceShaderIntegerDotProductProperties>() == 136,
        "VkPhysicalDeviceShaderIntegerDotProductProperties must be 136 bytes"
    );
    assert!(
        std::mem::size_of::<VkCooperativeMatrixPropertiesKHR>() == 56,
        "VkCooperativeMatrixPropertiesKHR must be 56 bytes"
    );
    assert!(
        std::mem::size_of::<VkQueryPoolCreateInfo>() == 32,
        "VkQueryPoolCreateInfo must be 32 bytes"
    );
    assert!(
        std::mem::size_of::<VkBufferViewCreateInfo>() == 56,
        "VkBufferViewCreateInfo must be 56 bytes"
    );
    assert!(
        std::mem::size_of::<VkPhysicalDeviceSubgroupSizeControlFeatures>() == 24,
        "VkPhysicalDeviceSubgroupSizeControlFeatures must be 24 bytes"
    );
    assert!(
        std::mem::size_of::<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo>() == 24,
        "VkPipelineShaderStageRequiredSubgroupSizeCreateInfo must be 24 bytes"
    );
    assert!(
        std::mem::size_of::<VkSpecializationMapEntry>() == 16,
        "VkSpecializationMapEntry must be 16 bytes"
    );
    assert!(
        std::mem::size_of::<VkSpecializationInfo>() == 32,
        "VkSpecializationInfo must be 32 bytes"
    );
    assert!(
        std::mem::size_of::<VkFormatProperties>() == 12,
        "VkFormatProperties must be 12 bytes"
    );
};

// Vulkan function pointer types.
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnGetInstanceProcAddr =
    unsafe extern "C" fn(VkInstance, *const c_char) -> *mut c_void;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnEnumerateInstanceVersion = unsafe extern "C" fn(*mut u32) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCreateInstance =
    unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnEnumeratePhysicalDevices =
    unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnGetPhysicalDeviceProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnGetPhysicalDeviceProperties2 =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnGetPhysicalDeviceFeatures2 =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnGetPhysicalDeviceMemoryProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
// SAFETY: Vulkan 1.0+ C ABI function pointer signature.
pub(crate) type PfnGetPhysicalDeviceFormatProperties =
    unsafe extern "C" fn(VkPhysicalDevice, u32, *mut VkFormatProperties);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnEnumerateDeviceExtensionProperties = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const c_char,
    *mut u32,
    *mut VkExtensionProperties,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCreateDevice = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDeviceWaitIdle = unsafe extern "C" fn(VkDevice) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCreateBuffer = unsafe extern "C" fn(
    VkDevice,
    *const VkBufferCreateInfo,
    *const c_void,
    *mut VkBuffer,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCreateBufferView = unsafe extern "C" fn(
    VkDevice,
    *const VkBufferViewCreateInfo,
    *const c_void,
    *mut VkBufferView,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDestroyBufferView = unsafe extern "C" fn(VkDevice, VkBufferView, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnGetBufferMemoryRequirements =
    unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnAllocateMemory = unsafe extern "C" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnBindBufferMemory =
    unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnMapMemory = unsafe extern "C" fn(
    VkDevice,
    VkDeviceMemory,
    VkDeviceSize,
    VkDeviceSize,
    VkFlags,
    *mut *mut c_void,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnFlushMappedMemoryRanges =
    unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnInvalidateMappedMemoryRanges =
    unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCreateShaderModule = unsafe extern "C" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDestroyShaderModule =
    unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCreatePipelineCache = unsafe extern "C" fn(
    VkDevice,
    *const VkPipelineCacheCreateInfo,
    *const c_void,
    *mut VkPipelineCache,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnGetPipelineCacheData =
    unsafe extern "C" fn(VkDevice, VkPipelineCache, *mut usize, *mut c_void) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDestroyPipelineCache =
    unsafe extern "C" fn(VkDevice, VkPipelineCache, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCreateDescriptorSetLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDestroyDescriptorSetLayout =
    unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCreatePipelineLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDestroyPipelineLayout =
    unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCreateComputePipelines = unsafe extern "C" fn(
    VkDevice,
    VkPipelineCache,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipelineHandle,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDestroyPipeline =
    unsafe extern "C" fn(VkDevice, VkPipelineHandle, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCreateDescriptorPool = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDestroyDescriptorPool =
    unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnAllocateDescriptorSets = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorSetAllocateInfo,
    *mut VkDescriptorSet,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnResetDescriptorPool =
    unsafe extern "C" fn(VkDevice, VkDescriptorPool, VkFlags) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnUpdateDescriptorSets =
    unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCreateCommandPool = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDestroyCommandPool =
    unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnAllocateCommandBuffers = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnResetCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnBeginCommandBuffer =
    unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCmdBindPipeline = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipelineHandle);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCmdBindDescriptorSets = unsafe extern "C" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCmdPushConstants =
    unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCmdDispatch = unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCmdPipelineBarrier = unsafe extern "C" fn(
    VkCommandBuffer,
    VkFlags,
    VkFlags,
    VkFlags,
    u32,
    *const VkMemoryBarrier,
    u32,
    *const c_void,
    u32,
    *const c_void,
);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCmdCopyBuffer =
    unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCmdFillBuffer =
    unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, u32);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCreateFence = unsafe extern "C" fn(
    VkDevice,
    *const VkFenceCreateInfo,
    *const c_void,
    *mut VkFence,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDestroyFence = unsafe extern "C" fn(VkDevice, VkFence, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnWaitForFences =
    unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnResetFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnQueueSubmit =
    unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
// SAFETY: Vulkan KHR extension C ABI function pointer signature.
pub(crate) type PfnGetPhysicalDeviceCooperativeMatrixPropertiesKHR =
    unsafe extern "C" fn(
        VkPhysicalDevice,
        *mut u32,
        *mut VkCooperativeMatrixPropertiesKHR,
    ) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCreateQueryPool = unsafe extern "C" fn(
    VkDevice,
    *const VkQueryPoolCreateInfo,
    *const c_void,
    *mut VkQueryPool,
) -> VkResult;
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnDestroyQueryPool = unsafe extern "C" fn(VkDevice, VkQueryPool, *const c_void);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCmdResetQueryPool = unsafe extern "C" fn(VkCommandBuffer, VkQueryPool, u32, u32);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnCmdWriteTimestamp =
    unsafe extern "C" fn(VkCommandBuffer, VkFlags, VkQueryPool, u32);
// SAFETY: Vulkan 1.1/1.2 C ABI function pointer signature.
pub(crate) type PfnGetQueryPoolResults = unsafe extern "C" fn(
    VkDevice,
    VkQueryPool,
    u32,
    u32,
    usize,
    *mut c_void,
    VkDeviceSize,
    VkFlags,
) -> VkResult;

/// Loads a Vulkan instance or global entry point by name.
///
/// # Safety
/// `T` must be the exact `unsafe extern "C" fn(...)` signature for `name`.
// SAFETY: Caller guarantees `T` matches the C ABI signature for `name`.
pub(crate) unsafe fn load_vk_proc<T: Copy>(
    get_proc: PfnGetInstanceProcAddr,
    inst: VkInstance,
    name: &str,
) -> SirenResult<T> {
    let c = CString::new(name)
        .map_err(|_| SirenError::invalid_use(format!("vulkan: invalid symbol name '{name}'")))?;
    // SAFETY: `inst` is null for global functions or a valid VkInstance; `c` is NUL-terminated.
    let ptr = unsafe { get_proc(inst, c.as_ptr()) };
    if ptr.is_null() {
        return Err(SirenError::hardware_failed(format!(
            "vulkan: vkGetInstanceProcAddr({name}) returned null"
        )));
    }
    const { assert!(std::mem::size_of::<T>() == std::mem::size_of::<*mut c_void>()) };
    // SAFETY: Caller guarantees `T` matches the C ABI function pointer type for `name`.
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}
