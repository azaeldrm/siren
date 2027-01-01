// SPDX-License-Identifier: MIT
// Adapted from Aegon (MIT)

//! Vulkan context initialization, device capability queries, pipelines, and lifecycle.

use std::ffi::{CStr, c_char, c_void};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use siren_core::family::RouteAbortSignal;
use siren_core::{SirenError, SirenResult};

use crate::buffer::MAX_GPU_BUFFER_BYTES;
use crate::cache::{self, CacheIdentity, CacheLoadOutcome};
use crate::command::VkBatch;
use crate::ffi::{
    PfnAllocateCommandBuffers, PfnAllocateDescriptorSets, PfnAllocateMemory, PfnBeginCommandBuffer,
    PfnBindBufferMemory, PfnCmdBindDescriptorSets, PfnCmdBindPipeline, PfnCmdCopyBuffer,
    PfnCmdDispatch, PfnCmdFillBuffer, PfnCmdPipelineBarrier, PfnCmdPushConstants,
    PfnCmdResetQueryPool, PfnCmdWriteTimestamp, PfnCreateBuffer, PfnCreateBufferView,
    PfnCreateCommandPool, PfnCreateComputePipelines, PfnCreateDescriptorPool,
    PfnCreateDescriptorSetLayout, PfnCreateDevice, PfnCreateFence, PfnCreateInstance,
    PfnCreatePipelineCache, PfnCreatePipelineLayout, PfnCreateQueryPool, PfnCreateShaderModule,
    PfnDestroyBuffer, PfnDestroyBufferView, PfnDestroyCommandPool, PfnDestroyDescriptorPool,
    PfnDestroyDescriptorSetLayout, PfnDestroyDevice, PfnDestroyFence, PfnDestroyInstance,
    PfnDestroyPipeline, PfnDestroyPipelineCache, PfnDestroyPipelineLayout, PfnDestroyQueryPool,
    PfnDestroyShaderModule, PfnDeviceWaitIdle, PfnEndCommandBuffer,
    PfnEnumerateDeviceExtensionProperties, PfnEnumerateInstanceVersion,
    PfnEnumeratePhysicalDevices, PfnFlushMappedMemoryRanges, PfnFreeMemory,
    PfnGetBufferMemoryRequirements, PfnGetDeviceQueue,
    PfnGetPhysicalDeviceCooperativeMatrixPropertiesKHR, PfnGetPhysicalDeviceFeatures2,
    PfnGetPhysicalDeviceFormatProperties, PfnGetPhysicalDeviceMemoryProperties,
    PfnGetPhysicalDeviceProperties, PfnGetPhysicalDeviceProperties2,
    PfnGetPhysicalDeviceQueueFamilyProperties, PfnGetPipelineCacheData, PfnGetQueryPoolResults,
    PfnInvalidateMappedMemoryRanges, PfnMapMemory, PfnQueueSubmit, PfnResetCommandBuffer,
    PfnResetDescriptorPool, PfnResetFences, PfnUnmapMemory, PfnUpdateDescriptorSets,
    PfnWaitForFences, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, VK_ERROR_DEVICE_LOST,
    VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT, VK_FORMAT_R16G16B16A16_SFLOAT,
    VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_UINT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
    VK_PHYSICAL_DEVICE_TYPE_CPU, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU,
    VK_QUERY_TYPE_TIMESTAMP, VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GLOBAL_PRIORITY_LOW,
    VK_QUEUE_GLOBAL_PRIORITY_MEDIUM, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_APPLICATION_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
    VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
    VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    VK_SUCCESS, VkApplicationInfo, VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandPool,
    VkCommandPoolCreateInfo, VkComputePipelineCreateInfo, VkCooperativeMatrixPropertiesKHR,
    VkDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkDevice, VkDeviceCreateInfo,
    VkDeviceQueueCreateInfo, VkDeviceQueueGlobalPriorityCreateInfo, VkExtensionProperties, VkFence,
    VkFenceCreateInfo, VkFormatProperties, VkInstance, VkInstanceCreateInfo, VkPhysicalDevice,
    VkPhysicalDevice8BitStorageFeatures, VkPhysicalDevice16BitStorageFeatures,
    VkPhysicalDeviceFeatures2, VkPhysicalDeviceMemoryProperties, VkPhysicalDeviceProperties,
    VkPhysicalDeviceProperties2, VkPhysicalDeviceShaderFloat16Int8Features,
    VkPhysicalDeviceShaderIntegerDotProductFeatures,
    VkPhysicalDeviceShaderIntegerDotProductProperties, VkPhysicalDeviceSubgroupProperties,
    VkPhysicalDeviceSubgroupSizeControlFeatures, VkPhysicalDeviceSubgroupSizeControlProperties,
    VkPipelineCache, VkPipelineCacheCreateInfo, VkPipelineHandle, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineShaderStageCreateInfo,
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo, VkPushConstantRange, VkQueryPool,
    VkQueryPoolCreateInfo, VkQueue, VkQueueFamilyProperties, VkShaderModule,
    VkShaderModuleCreateInfo, VkSpecializationInfo, VkSpecializationMapEntry, load_vk_proc,
    vk_make_api_version, vk_result_to_error, vk_version_major, vk_version_minor, vk_version_patch,
};
use crate::loader::{self, VulkanLibrary};
use crate::{ALL_SHADER_SPVS, ElemOp, SPV_ELEM_1D};

/// Number of timestamp queries in the reusable per-context query pool (2048 op spans).
pub(crate) const TIMESTAMP_QUERY_POOL_SIZE: u32 = 4096;

/// Requested Vulkan queue global priority mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VkQueuePriorityMode {
    /// Request `VK_QUEUE_GLOBAL_PRIORITY_LOW` (128).
    Low,
    /// Request `VK_QUEUE_GLOBAL_PRIORITY_MEDIUM` (256).
    Default,
    /// Do not enable global priority extension or chain `VkDeviceQueueGlobalPriorityCreateInfo`.
    None,
}

impl VkQueuePriorityMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Default => "default",
            Self::None => "none",
        }
    }
}

/// Snapshot of cumulative profiling counters and memory gauges for a [`VkContext`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VkProfileSnapshot {
    pub submits: u64,
    pub dispatches: u64,
    pub barriers: u64,
    pub copies: u64,
    pub fills: u64,
    pub alloc_calls: u64,
    pub alloc_bytes: u64,
    pub alloc_us: u64,
    pub free_calls: u64,
    pub free_us: u64,
    pub upload_calls: u64,
    pub upload_bytes: u64,
    pub upload_us: u64,
    pub download_calls: u64,
    pub download_bytes: u64,
    pub download_us: u64,
    pub record_us: u64,
    pub submit_us: u64,
    pub wait_fence_us: u64,
    pub desc_reset_us: u64,
    pub gpu_batch_us: u64,
    pub live_buffer_bytes: usize,
    pub peak_live_buffer_bytes: usize,
    pub max_single_buffer_bytes: usize,
}

impl VkProfileSnapshot {
    /// Computes the counter deltas from `earlier` to `self`, keeping `self`'s gauge values.
    pub fn delta_since(&self, earlier: &Self) -> Self {
        Self {
            submits: self.submits.saturating_sub(earlier.submits),
            dispatches: self.dispatches.saturating_sub(earlier.dispatches),
            barriers: self.barriers.saturating_sub(earlier.barriers),
            copies: self.copies.saturating_sub(earlier.copies),
            fills: self.fills.saturating_sub(earlier.fills),
            alloc_calls: self.alloc_calls.saturating_sub(earlier.alloc_calls),
            alloc_bytes: self.alloc_bytes.saturating_sub(earlier.alloc_bytes),
            alloc_us: self.alloc_us.saturating_sub(earlier.alloc_us),
            free_calls: self.free_calls.saturating_sub(earlier.free_calls),
            free_us: self.free_us.saturating_sub(earlier.free_us),
            upload_calls: self.upload_calls.saturating_sub(earlier.upload_calls),
            upload_bytes: self.upload_bytes.saturating_sub(earlier.upload_bytes),
            upload_us: self.upload_us.saturating_sub(earlier.upload_us),
            download_calls: self.download_calls.saturating_sub(earlier.download_calls),
            download_bytes: self.download_bytes.saturating_sub(earlier.download_bytes),
            download_us: self.download_us.saturating_sub(earlier.download_us),
            record_us: self.record_us.saturating_sub(earlier.record_us),
            submit_us: self.submit_us.saturating_sub(earlier.submit_us),
            wait_fence_us: self.wait_fence_us.saturating_sub(earlier.wait_fence_us),
            desc_reset_us: self.desc_reset_us.saturating_sub(earlier.desc_reset_us),
            gpu_batch_us: self.gpu_batch_us.saturating_sub(earlier.gpu_batch_us),
            live_buffer_bytes: self.live_buffer_bytes,
            peak_live_buffer_bytes: self.peak_live_buffer_bytes,
            max_single_buffer_bytes: self.max_single_buffer_bytes,
        }
    }

    #[inline]
    pub fn alloc_ms(&self) -> f64 {
        self.alloc_us as f64 / 1000.0
    }

    #[inline]
    pub fn free_ms(&self) -> f64 {
        self.free_us as f64 / 1000.0
    }

    #[inline]
    pub fn upload_ms(&self) -> f64 {
        self.upload_us as f64 / 1000.0
    }

    #[inline]
    pub fn download_ms(&self) -> f64 {
        self.download_us as f64 / 1000.0
    }

    #[inline]
    pub fn record_ms(&self) -> f64 {
        self.record_us as f64 / 1000.0
    }

    #[inline]
    pub fn submit_ms(&self) -> f64 {
        self.submit_us as f64 / 1000.0
    }

    #[inline]
    pub fn wait_fence_ms(&self) -> f64 {
        self.wait_fence_us as f64 / 1000.0
    }

    #[inline]
    pub fn desc_reset_ms(&self) -> f64 {
        self.desc_reset_us as f64 / 1000.0
    }

    #[inline]
    pub fn gpu_batch_ms(&self) -> f64 {
        self.gpu_batch_us as f64 / 1000.0
    }
}

#[derive(Default)]
pub(crate) struct VkProfileCounters {
    pub(crate) submits: AtomicU64,
    pub(crate) dispatches: AtomicU64,
    pub(crate) barriers: AtomicU64,
    pub(crate) copies: AtomicU64,
    pub(crate) fills: AtomicU64,
    pub(crate) alloc_calls: AtomicU64,
    pub(crate) alloc_bytes: AtomicU64,
    pub(crate) alloc_us: AtomicU64,
    pub(crate) free_calls: AtomicU64,
    pub(crate) free_us: AtomicU64,
    pub(crate) upload_calls: AtomicU64,
    pub(crate) upload_bytes: AtomicU64,
    pub(crate) upload_us: AtomicU64,
    pub(crate) download_calls: AtomicU64,
    pub(crate) download_bytes: AtomicU64,
    pub(crate) download_us: AtomicU64,
    pub(crate) record_us: AtomicU64,
    pub(crate) submit_us: AtomicU64,
    pub(crate) wait_fence_us: AtomicU64,
    pub(crate) desc_reset_us: AtomicU64,
    pub(crate) gpu_batch_us: AtomicU64,
    pub(crate) peak_live_buffer_bytes: AtomicUsize,
}

/// Configuration for creating a [`VkContext`].
#[derive(Clone, Debug)]
pub struct VkConfig {
    pub low_priority: bool,
    pub priority_mode: Option<VkQueuePriorityMode>,
    pub pipeline_cache_dir: Option<PathBuf>,
    pub prefer_fp16: bool,
    pub max_buffer_bytes: usize,
    pub fence_timeout: Duration,
    pub abort_signal: Option<Arc<RouteAbortSignal>>,
}

impl Default for VkConfig {
    fn default() -> Self {
        Self {
            low_priority: true,
            priority_mode: None,
            pipeline_cache_dir: None,
            prefer_fp16: true,
            max_buffer_bytes: MAX_GPU_BUFFER_BYTES,
            fence_timeout: Duration::from_secs(5),
            abort_signal: None,
        }
    }
}

/// Queried Vulkan physical device properties, limits, subgroup info, and features.
#[derive(Clone, Debug)]
pub struct VkDeviceInfo {
    pub device_name: String,
    pub device_type: u32,
    pub api_version: u32,
    pub api_major: u32,
    pub api_minor: u32,
    pub api_patch: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub pipeline_cache_uuid: [u8; 16],
    pub is_uma: bool,
    pub queue_family_index: u32,
    pub requested_priority_mode: VkQueuePriorityMode,
    pub active_priority_mode: VkQueuePriorityMode,
    pub timestamp_valid_bits: u32,
    pub max_image_dimension_2d: u32,
    pub max_texel_buffer_elements: u32,
    pub max_storage_buffer_range: u32,
    pub max_push_constants_size: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_workgroup_count: [u32; 3],
    pub max_compute_workgroup_invocations: u32,
    pub max_compute_workgroup_size: [u32; 3],
    pub min_storage_buffer_offset_alignment: u64,
    pub non_coherent_atom_size: u64,
    pub timestamp_period_ns: f64,
    pub subgroup_size: u32,
    pub subgroup_supported_stages: u32,
    pub subgroup_supported_operations: u32,
    pub has_subgroup_size_control: bool,
    pub has_subgroup_size_control_enabled: bool,
    pub has_compute_full_subgroups_enabled: bool,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_compute_workgroup_subgroups: u32,
    pub required_subgroup_size_stages: u32,
    pub has_fp16_compute: bool,
    pub has_16bit_storage: bool,
    pub has_texel_rgba16f: bool,
    pub has_texel_rgba32f: bool,
    pub has_texel_rgba32u: bool,
    pub has_int8_dot_product: bool,
    pub has_int8_dot_product_4x8: bool,
    pub has_8bit_storage: bool,
    pub has_buffer_device_address: bool,
    pub has_push_descriptor: bool,
    pub has_cooperative_matrix: bool,
    pub cooperative_matrix_shapes: Vec<String>,
    pub memory_types: Vec<String>,
    pub has_low_priority: bool,
    pub cache_outcome: CacheLoadOutcome,
}

/// Minimum Vulkan device capabilities and limits required before compiling pipelines or
/// allocating model weight slabs.
#[derive(Clone, Copy, Debug)]
pub struct VkDeviceRequirements {
    pub min_api_version: u32,
    pub require_fp16_compute: bool,
    pub require_16bit_storage: bool,
    pub require_texel_rgba16f: bool,
    pub require_texel_rgba32f: bool,
    pub require_texel_rgba32u: bool,
    pub min_storage_buffer_range: u32,
    pub min_texel_buffer_elements: u32,
    pub min_compute_shared_memory: u32,
    pub min_compute_workgroup_invocations: u32,
    pub min_compute_workgroup_size: [u32; 3],
    pub min_compute_workgroup_count: [u32; 3],
    pub min_push_constants_size: u32,
}

impl VkDeviceInfo {
    /// Checks all pre-flight requirements before creating pipelines or allocating slabs.
    pub fn check_requirements(&self, req: &VkDeviceRequirements) -> SirenResult<()> {
        if self.device_type == VK_PHYSICAL_DEVICE_TYPE_CPU {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: refusing CPU/software physical device '{}'",
                self.device_name
            )));
        }
        if self.api_version < req.min_api_version {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: device '{}' API {}.{}.{} is below required {}.{}.{}",
                self.device_name,
                self.api_major,
                self.api_minor,
                self.api_patch,
                vk_version_major(req.min_api_version),
                vk_version_minor(req.min_api_version),
                vk_version_patch(req.min_api_version),
            )));
        }
        if req.require_fp16_compute && !self.has_fp16_compute {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: device '{}' lacks required shaderFloat16 compute support",
                self.device_name
            )));
        }
        if req.require_16bit_storage && !self.has_16bit_storage {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: device '{}' lacks required storageBuffer16BitAccess support",
                self.device_name
            )));
        }
        if req.require_texel_rgba16f && !self.has_texel_rgba16f {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: device '{}' lacks UNIFORM_TEXEL_BUFFER support for R16G16B16A16_SFLOAT",
                self.device_name
            )));
        }
        if req.require_texel_rgba32f && !self.has_texel_rgba32f {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: device '{}' lacks UNIFORM_TEXEL_BUFFER support for R32G32B32A32_SFLOAT",
                self.device_name
            )));
        }
        if req.require_texel_rgba32u && !self.has_texel_rgba32u {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: device '{}' lacks UNIFORM_TEXEL_BUFFER support for R32G32B32A32_UINT",
                self.device_name
            )));
        }
        if self.max_storage_buffer_range < req.min_storage_buffer_range {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: device '{}' maxStorageBufferRange {} < required {}",
                self.device_name, self.max_storage_buffer_range, req.min_storage_buffer_range
            )));
        }
        if self.max_texel_buffer_elements < req.min_texel_buffer_elements {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: device '{}' maxTexelBufferElements {} < required {}",
                self.device_name, self.max_texel_buffer_elements, req.min_texel_buffer_elements
            )));
        }
        if self.max_compute_shared_memory_size < req.min_compute_shared_memory {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: device '{}' maxComputeSharedMemorySize {} < required {}",
                self.device_name,
                self.max_compute_shared_memory_size,
                req.min_compute_shared_memory
            )));
        }
        if self.max_compute_workgroup_invocations < req.min_compute_workgroup_invocations {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: device '{}' maxComputeWorkGroupInvocations {} < required {}",
                self.device_name,
                self.max_compute_workgroup_invocations,
                req.min_compute_workgroup_invocations
            )));
        }
        for (axis, name) in [(0usize, "x"), (1, "y"), (2, "z")] {
            if self.max_compute_workgroup_size[axis] < req.min_compute_workgroup_size[axis] {
                return Err(SirenError::hardware_failed(format!(
                    "vulkan: device '{}' maxComputeWorkGroupSize.{name} {} < required {}",
                    self.device_name,
                    self.max_compute_workgroup_size[axis],
                    req.min_compute_workgroup_size[axis]
                )));
            }
        }
        for (axis, name) in [(0usize, "x"), (1, "y"), (2, "z")] {
            if self.max_compute_workgroup_count[axis] < req.min_compute_workgroup_count[axis] {
                return Err(SirenError::hardware_failed(format!(
                    "vulkan: device '{}' maxComputeWorkGroupCount.{name} {} < required {}",
                    self.device_name,
                    self.max_compute_workgroup_count[axis],
                    req.min_compute_workgroup_count[axis]
                )));
            }
        }
        if self.max_push_constants_size < req.min_push_constants_size {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: device '{}' maxPushConstantsSize {} < required {}",
                self.device_name, self.max_push_constants_size, req.min_push_constants_size
            )));
        }
        Ok(())
    }
}

/// Validates a uniform texel buffer view request against device format support and element cap,
/// returning the aligned byte range on success.
pub fn validate_buffer_view_request(
    info: &VkDeviceInfo,
    buf_size: usize,
    format: u32,
) -> SirenResult<u64> {
    let (texel_bytes, supported, fmt_name): (u64, bool, &str) = match format {
        VK_FORMAT_R16G16B16A16_SFLOAT => (8, info.has_texel_rgba16f, "R16G16B16A16_SFLOAT"),
        VK_FORMAT_R32G32B32A32_SFLOAT => (16, info.has_texel_rgba32f, "R32G32B32A32_SFLOAT"),
        VK_FORMAT_R32G32B32A32_UINT => (16, info.has_texel_rgba32u, "R32G32B32A32_UINT"),
        other => {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: unsupported texel buffer view format {other}"
            )));
        }
    };
    if !supported {
        return Err(SirenError::hardware_failed(format!(
            "vulkan: device '{}' lacks UNIFORM_TEXEL_BUFFER support for {fmt_name}",
            info.device_name
        )));
    }
    let aligned_range = (buf_size as u64) - ((buf_size as u64) % texel_bytes);
    let elements = aligned_range / texel_bytes;
    if elements == 0 {
        return Err(SirenError::hardware_failed(format!(
            "vulkan: buffer size {buf_size} too small for texel format {fmt_name} ({texel_bytes} B/texel)"
        )));
    }
    if elements > info.max_texel_buffer_elements as u64 {
        return Err(SirenError::hardware_failed(format!(
            "vulkan: texel buffer elements {elements} exceeds device limit {}",
            info.max_texel_buffer_elements
        )));
    }
    Ok(aligned_range)
}

/// Descriptor binding kind for [`VkPipelineSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VkBindingKind {
    StorageBuffer,
    UniformTexelBuffer,
}

/// Extended compute pipeline specification supporting mixed descriptors, specialization
/// constants, and optional required subgroup size control.
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineSpec {
    pub spv: &'static [u8],
    pub bindings: &'static [VkBindingKind],
    pub push_bytes: u32,
    pub required_subgroup_size: Option<u32>,
    pub spec_u32: &'static [(u32, u32)],
}

/// Compiled Vulkan compute pipeline and its dedicated descriptor/pipeline layout.
#[derive(Clone, Copy, Debug)]
pub struct VkPipeline {
    pub(crate) dsl: VkDescriptorSetLayout,
    pub(crate) layout: VkPipelineLayout,
    pub(crate) pipeline: VkPipelineHandle,
    pub num_bindings: u32,
    pub push_bytes: u32,
}

/// Active Vulkan compute context owning the instance, device, queue, pool, and pipeline cache.
pub struct VkContext {
    _lib: VulkanLibrary,
    pub info: VkDeviceInfo,
    pub(crate) effective_max_buffer_bytes: usize,
    pub(crate) fence_timeout: Duration,
    pub(crate) abort_signal: Option<Arc<RouteAbortSignal>>,
    cache_dir: Option<PathBuf>,
    cache_identity: CacheIdentity,
    pub(crate) mem_props: VkPhysicalDeviceMemoryProperties,
    pub(crate) instance: VkInstance,
    pub(crate) device: VkDevice,
    pub(crate) queue: VkQueue,
    pub(crate) cmd_pool: VkCommandPool,
    pub(crate) cmd_buf: VkCommandBuffer,
    pub(crate) fence: VkFence,
    pub(crate) desc_pool: VkDescriptorPool,
    pub(crate) pipe_cache: VkPipelineCache,
    pub(crate) query_pool: VkQueryPool,
    pub(crate) query_pool_size: u32,
    pub(crate) submit_lock: Mutex<()>,
    device_lost: AtomicBool,
    pub(crate) submission_in_flight: AtomicBool,
    pub(crate) live_buffer_bytes: AtomicUsize,
    pub(crate) max_buffer_bytes_seen: AtomicUsize,
    pub(crate) profile: VkProfileCounters,
    elem_1d_pipe: Mutex<Option<VkPipeline>>,

    destroy_instance: PfnDestroyInstance,
    destroy_device: PfnDestroyDevice,
    device_wait_idle: PfnDeviceWaitIdle,
    pub(crate) create_buffer: PfnCreateBuffer,
    pub(crate) destroy_buffer: PfnDestroyBuffer,
    pub(crate) create_buffer_view: PfnCreateBufferView,
    pub(crate) destroy_buffer_view: PfnDestroyBufferView,
    pub(crate) get_buf_mem_reqs: PfnGetBufferMemoryRequirements,
    pub(crate) alloc_memory: PfnAllocateMemory,
    pub(crate) free_memory: PfnFreeMemory,
    pub(crate) bind_buf_mem: PfnBindBufferMemory,
    pub(crate) map_memory: PfnMapMemory,
    pub(crate) unmap_memory: PfnUnmapMemory,
    pub(crate) flush_mapped_mem: PfnFlushMappedMemoryRanges,
    pub(crate) invalidate_mapped_mem: PfnInvalidateMappedMemoryRanges,
    create_shader: PfnCreateShaderModule,
    destroy_shader: PfnDestroyShaderModule,
    get_pipe_cache_data: PfnGetPipelineCacheData,
    destroy_pipe_cache: PfnDestroyPipelineCache,
    create_dsl: PfnCreateDescriptorSetLayout,
    destroy_dsl: PfnDestroyDescriptorSetLayout,
    create_pipe_layout: PfnCreatePipelineLayout,
    destroy_pipe_layout: PfnDestroyPipelineLayout,
    create_compute_pipes: PfnCreateComputePipelines,
    destroy_pipeline: PfnDestroyPipeline,
    destroy_desc_pool: PfnDestroyDescriptorPool,
    pub(crate) alloc_desc_sets: PfnAllocateDescriptorSets,
    pub(crate) reset_desc_pool: PfnResetDescriptorPool,
    pub(crate) update_desc_sets: PfnUpdateDescriptorSets,
    destroy_cmd_pool: PfnDestroyCommandPool,
    pub(crate) reset_cmd_buf: PfnResetCommandBuffer,
    pub(crate) begin_cmd_buf: PfnBeginCommandBuffer,
    pub(crate) end_cmd_buf: PfnEndCommandBuffer,
    pub(crate) cmd_bind_pipeline: PfnCmdBindPipeline,
    pub(crate) cmd_bind_desc_sets: PfnCmdBindDescriptorSets,
    pub(crate) cmd_push_constants: PfnCmdPushConstants,
    pub(crate) cmd_dispatch: PfnCmdDispatch,
    pub(crate) cmd_pipeline_barrier: PfnCmdPipelineBarrier,
    pub(crate) cmd_copy_buffer: PfnCmdCopyBuffer,
    pub(crate) cmd_fill_buffer: PfnCmdFillBuffer,
    destroy_fence: PfnDestroyFence,
    pub(crate) wait_for_fences: PfnWaitForFences,
    pub(crate) reset_fences: PfnResetFences,
    pub(crate) queue_submit: PfnQueueSubmit,
    destroy_query_pool: Option<PfnDestroyQueryPool>,
    pub(crate) cmd_reset_query_pool: Option<PfnCmdResetQueryPool>,
    pub(crate) cmd_write_timestamp: Option<PfnCmdWriteTimestamp>,
    pub(crate) get_query_pool_results: Option<PfnGetQueryPoolResults>,
}

// SAFETY: Vulkan object access is synchronized by `submit_lock` and atomic state flags.
unsafe impl Send for VkContext {}
// SAFETY: Vulkan object access is synchronized by `submit_lock` and atomic state flags.
unsafe impl Sync for VkContext {}

struct InitInstanceGuard {
    instance: VkInstance,
    destroy: PfnDestroyInstance,
}

impl Drop for InitInstanceGuard {
    fn drop(&mut self) {
        if !self.instance.is_null() {
            // SAFETY: Instance belongs to this guard and is destroyed once on error paths.
            unsafe { (self.destroy)(self.instance, ptr::null()) };
        }
    }
}

struct InitDeviceGuard {
    device: VkDevice,
    destroy: PfnDestroyDevice,
}

impl Drop for InitDeviceGuard {
    fn drop(&mut self) {
        if !self.device.is_null() {
            // SAFETY: Device belongs to this guard and is destroyed once on error paths.
            unsafe { (self.destroy)(self.device, ptr::null()) };
        }
    }
}

fn c_str_to_string(buf: &[c_char]) -> String {
    // SAFETY: Caller supplies a fixed-size Vulkan character buffer containing a NUL byte or
    // we bound the scan to `buf.len()`.
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn device_type_rank(device_type: u32) -> u32 {
    match device_type {
        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 40,
        VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 30,
        VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 20,
        VK_PHYSICAL_DEVICE_TYPE_CPU => 0,
        _ => 1,
    }
}

fn component_type_str(ty: u32) -> String {
    match ty {
        0 => "f16".to_string(),
        1 => "f32".to_string(),
        2 => "f64".to_string(),
        3 => "i8".to_string(),
        4 => "i16".to_string(),
        5 => "i32".to_string(),
        6 => "i64".to_string(),
        7 => "u8".to_string(),
        8 => "u16".to_string(),
        9 => "u32".to_string(),
        10 => "u64".to_string(),
        1_000_141_000 => "bf16".to_string(),
        other => format!("t{other}"),
    }
}

fn scope_str(scope: u32) -> String {
    match scope {
        1 => "dev".to_string(),
        2 => "wg".to_string(),
        3 => "sg".to_string(),
        5 => "qf".to_string(),
        other => format!("s{other}"),
    }
}

impl VkContext {
    /// Initializes a Vulkan compute context according to `config`.
    pub fn new(config: VkConfig) -> SirenResult<Self> {
        let lib = loader::open_library()?;
        let get_proc = lib.get_instance_proc_addr;

        // SAFETY: `vkCreateInstance` signature matches `PfnCreateInstance`.
        let create_instance: PfnCreateInstance =
            unsafe { load_vk_proc(get_proc, ptr::null_mut(), "vkCreateInstance")? };

        let inst_api_ver = if let Ok(enum_ver) =
            // SAFETY: `vkEnumerateInstanceVersion` signature matches `PfnEnumerateInstanceVersion`.
            unsafe {
                load_vk_proc::<PfnEnumerateInstanceVersion>(
                    get_proc,
                    ptr::null_mut(),
                    "vkEnumerateInstanceVersion",
                )
            } {
            let mut v = vk_make_api_version(0, 1, 1, 0);
            // SAFETY: `v` is a valid mutable `u32`.
            if unsafe { enum_ver(&mut v) } == VK_SUCCESS {
                if v >= vk_make_api_version(0, 1, 3, 0) {
                    vk_make_api_version(0, 1, 3, 0)
                } else if v >= vk_make_api_version(0, 1, 2, 0) {
                    vk_make_api_version(0, 1, 2, 0)
                } else {
                    vk_make_api_version(0, 1, 1, 0)
                }
            } else {
                vk_make_api_version(0, 1, 1, 0)
            }
        } else {
            vk_make_api_version(0, 1, 1, 0)
        };

        let app_name = c"siren";
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: app_name.as_ptr(),
            application_version: 1,
            p_engine_name: app_name.as_ptr(),
            engine_version: 1,
            api_version: inst_api_ver,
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
        // SAFETY: `ici` and `instance` are valid pointers.
        let rc = unsafe { create_instance(&ici, ptr::null(), &mut instance) };
        if rc != VK_SUCCESS || instance.is_null() {
            return Err(vk_result_to_error(rc, "vkCreateInstance"));
        }

        // SAFETY: Function signatures match Vulkan C ABI.
        let destroy_instance: PfnDestroyInstance =
            unsafe { load_vk_proc(get_proc, instance, "vkDestroyInstance")? };
        let mut inst_guard = InitInstanceGuard {
            instance,
            destroy: destroy_instance,
        };

        // SAFETY: Function signatures match Vulkan C ABI.
        let enum_phys: PfnEnumeratePhysicalDevices =
            unsafe { load_vk_proc(get_proc, instance, "vkEnumeratePhysicalDevices")? };
        // SAFETY: Function signatures match Vulkan C ABI.
        let get_phys_props: PfnGetPhysicalDeviceProperties =
            unsafe { load_vk_proc(get_proc, instance, "vkGetPhysicalDeviceProperties")? };
        // SAFETY: Function signatures match Vulkan C ABI.
        let get_phys_mem: PfnGetPhysicalDeviceMemoryProperties =
            unsafe { load_vk_proc(get_proc, instance, "vkGetPhysicalDeviceMemoryProperties")? };
        // SAFETY: Function signatures match Vulkan C ABI.
        let get_phys_fmt_props: PfnGetPhysicalDeviceFormatProperties =
            unsafe { load_vk_proc(get_proc, instance, "vkGetPhysicalDeviceFormatProperties")? };
        // SAFETY: Function signatures match Vulkan C ABI.
        let get_qf_props: PfnGetPhysicalDeviceQueueFamilyProperties = unsafe {
            load_vk_proc(
                get_proc,
                instance,
                "vkGetPhysicalDeviceQueueFamilyProperties",
            )?
        };
        // SAFETY: Function signatures match Vulkan C ABI.
        let create_device: PfnCreateDevice =
            unsafe { load_vk_proc(get_proc, instance, "vkCreateDevice")? };

        let mut dev_cnt = 0u32;
        // SAFETY: Querying count with null output buffer.
        let rc = unsafe { enum_phys(instance, &mut dev_cnt, ptr::null_mut()) };
        if rc != VK_SUCCESS {
            return Err(vk_result_to_error(rc, "vkEnumeratePhysicalDevices(count)"));
        }
        if dev_cnt == 0 {
            return Err(SirenError::hardware_failed(
                "vulkan: no physical devices found",
            ));
        }
        let mut phys_devs = vec![ptr::null_mut(); dev_cnt as usize];
        // SAFETY: `phys_devs` has space for `dev_cnt` elements.
        let rc = unsafe { enum_phys(instance, &mut dev_cnt, phys_devs.as_mut_ptr()) };
        if rc != VK_SUCCESS {
            return Err(vk_result_to_error(rc, "vkEnumeratePhysicalDevices"));
        }

        // Select the best compute-capable non-CPU device (discrete > integrated > virtual > other).
        let mut selected: Option<(VkPhysicalDevice, VkPhysicalDeviceProperties, u32, u32, u32)> =
            None;
        let mut saw_cpu_compute = false;
        for &pd in &phys_devs[..dev_cnt as usize] {
            let mut qf_cnt = 0u32;
            // SAFETY: Valid physical device; null output queries queue family count.
            unsafe { get_qf_props(pd, &mut qf_cnt, ptr::null_mut()) };
            if qf_cnt == 0 {
                continue;
            }
            let mut qfs = vec![VkQueueFamilyProperties::default(); qf_cnt as usize];
            // SAFETY: `qfs` has space for `qf_cnt` elements.
            unsafe { get_qf_props(pd, &mut qf_cnt, qfs.as_mut_ptr()) };
            let Some(qf_idx) = qfs[..qf_cnt as usize]
                .iter()
                .position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
            else {
                continue;
            };
            let ts_bits = qfs[qf_idx].timestamp_valid_bits;

            // SAFETY: `VkPhysicalDeviceProperties` is plain-old-data C struct.
            let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
            // SAFETY: Valid physical device and output struct pointer.
            unsafe { get_phys_props(pd, &mut props) };
            if props.device_type == VK_PHYSICAL_DEVICE_TYPE_CPU {
                saw_cpu_compute = true;
            }
            // Skip CPU/software devices and Vulkan 1.0-only devices cleanly.
            if !loader::is_eligible_gpu_device(props.device_type, props.api_version, true) {
                continue;
            }
            let rank = device_type_rank(props.device_type);
            if selected
                .as_ref()
                .is_none_or(|(_, _, best_r, _, _)| rank > *best_r)
            {
                selected = Some((pd, props, rank, qf_idx as u32, ts_bits));
            }
        }

        let Some((phys_dev, mut props, _rank, qf_idx, timestamp_valid_bits)) = selected else {
            let msg = if saw_cpu_compute {
                "vulkan: no non-CPU compute-capable physical device found"
            } else {
                "vulkan: no compute-capable physical device found"
            };
            return Err(SirenError::hardware_failed(msg));
        };

        let can_vk11 = inst_api_ver >= vk_make_api_version(0, 1, 1, 0)
            && props.api_version >= vk_make_api_version(0, 1, 1, 0);
        let can_vk12 = inst_api_ver >= vk_make_api_version(0, 1, 2, 0)
            && props.api_version >= vk_make_api_version(0, 1, 2, 0);
        let can_vk13 = inst_api_ver >= vk_make_api_version(0, 1, 3, 0)
            && props.api_version >= vk_make_api_version(0, 1, 3, 0);

        // Enumerate device extensions for priority and capability probing.
        let mut ext_priority: Option<&CStr> = None;
        let mut ext_subgroup_size_control = false;
        let mut ext_int8_dot_product = false;
        let mut ext_8bit_storage = false;
        let mut ext_buffer_device_address = false;
        let mut has_push_descriptor = false;
        let mut has_cooperative_matrix = false;
        if let Ok(enum_exts) =
            // SAFETY: Function signature matches Vulkan C ABI.
            unsafe {
                load_vk_proc::<PfnEnumerateDeviceExtensionProperties>(
                    get_proc,
                    instance,
                    "vkEnumerateDeviceExtensionProperties",
                )
            }
        {
            let mut ext_cnt = 0u32;
            // SAFETY: Querying extension count with null output array.
            if unsafe { enum_exts(phys_dev, ptr::null(), &mut ext_cnt, ptr::null_mut()) }
                == VK_SUCCESS
                && ext_cnt > 0
            {
                // SAFETY: `VkExtensionProperties` is plain-old-data.
                let mut exts: Vec<VkExtensionProperties> =
                    vec![unsafe { std::mem::zeroed() }; ext_cnt as usize];
                // SAFETY: `exts` has space for `ext_cnt` elements.
                if unsafe { enum_exts(phys_dev, ptr::null(), &mut ext_cnt, exts.as_mut_ptr()) }
                    == VK_SUCCESS
                {
                    for ext in &exts[..ext_cnt as usize] {
                        let name = c_str_to_string(&ext.extension_name);
                        match name.as_str() {
                            "VK_KHR_global_priority" => {
                                ext_priority = Some(c"VK_KHR_global_priority");
                            }
                            "VK_EXT_global_priority" if ext_priority.is_none() => {
                                ext_priority = Some(c"VK_EXT_global_priority");
                            }
                            "VK_EXT_subgroup_size_control" => ext_subgroup_size_control = true,
                            "VK_KHR_shader_integer_dot_product" => ext_int8_dot_product = true,
                            "VK_KHR_8bit_storage" => ext_8bit_storage = true,
                            "VK_KHR_buffer_device_address" => ext_buffer_device_address = true,
                            "VK_KHR_push_descriptor" => has_push_descriptor = true,
                            "VK_KHR_cooperative_matrix" => has_cooperative_matrix = true,
                            _ => {}
                        }
                    }
                }
            }
        }

        let has_subgroup_size_control = can_vk13 || ext_subgroup_size_control;
        let query_int8_dot = can_vk13 || ext_int8_dot_product;
        let query_8bit_storage = can_vk12 || ext_8bit_storage;
        let has_buffer_device_address = can_vk12 || ext_buffer_device_address;

        let mut subgroup_size = 0u32;
        let mut subgroup_supported_stages = 0u32;
        let mut subgroup_supported_operations = 0u32;
        let mut min_subgroup_size = 0u32;
        let mut max_subgroup_size = 0u32;
        let mut max_compute_workgroup_subgroups = 0u32;
        let mut required_subgroup_size_stages = 0u32;
        let mut has_int8_dot_product_4x8 = false;
        if can_vk11
            // SAFETY: Function signature matches Vulkan 1.1 C ABI.
            && let Ok(get_props2) = unsafe {
                load_vk_proc::<PfnGetPhysicalDeviceProperties2>(
                    get_proc,
                    instance,
                    "vkGetPhysicalDeviceProperties2",
                )
            }
        {
            let mut sg = VkPhysicalDeviceSubgroupProperties {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                p_next: ptr::null_mut(),
                subgroup_size: 0,
                supported_stages: 0,
                supported_operations: 0,
                quad_operations_in_all_stages: 0,
            };
            let mut sg_ctrl = VkPhysicalDeviceSubgroupSizeControlProperties {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
                p_next: ptr::null_mut(),
                min_subgroup_size: 0,
                max_subgroup_size: 0,
                max_compute_workgroup_subgroups: 0,
                required_subgroup_size_stages: 0,
            };
            // SAFETY: `VkPhysicalDeviceShaderIntegerDotProductProperties` is plain-old-data.
            let mut dot_props: VkPhysicalDeviceShaderIntegerDotProductProperties =
                unsafe { std::mem::zeroed() };
            dot_props.s_type =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;

            let mut pnext: *mut c_void = ptr::null_mut();
            if query_int8_dot {
                dot_props.p_next = pnext;
                pnext = (&mut dot_props as *mut VkPhysicalDeviceShaderIntegerDotProductProperties)
                    .cast();
            }
            if has_subgroup_size_control {
                sg_ctrl.p_next = pnext;
                pnext = (&mut sg_ctrl as *mut VkPhysicalDeviceSubgroupSizeControlProperties).cast();
            }
            sg.p_next = pnext;

            // SAFETY: `VkPhysicalDeviceProperties2` is a plain-old-data C struct.
            let mut p2: VkPhysicalDeviceProperties2 = unsafe { std::mem::zeroed() };
            p2.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.p_next = (&mut sg as *mut VkPhysicalDeviceSubgroupProperties).cast();
            // SAFETY: `p2` and chained structs remain valid for the duration of the call.
            unsafe { get_props2(phys_dev, &mut p2) };
            props = p2.properties;
            subgroup_size = sg.subgroup_size;
            subgroup_supported_stages = sg.supported_stages;
            subgroup_supported_operations = sg.supported_operations;
            if has_subgroup_size_control {
                min_subgroup_size = sg_ctrl.min_subgroup_size;
                max_subgroup_size = sg_ctrl.max_subgroup_size;
                max_compute_workgroup_subgroups = sg_ctrl.max_compute_workgroup_subgroups;
                required_subgroup_size_stages = sg_ctrl.required_subgroup_size_stages;
            }
            if query_int8_dot {
                has_int8_dot_product_4x8 =
                    dot_props.integer_dot_product_4x8bit_packed_signed_accelerated != 0
                        || dot_props.integer_dot_product_4x8bit_packed_unsigned_accelerated != 0
                        || dot_props.integer_dot_product_4x8bit_packed_mixed_signedness_accelerated
                            != 0;
            }
        }

        // Read all limits honestly from `VkPhysicalDeviceProperties::limits_raw` (504 bytes).
        // SAFETY: `limits_raw` is `[u64; 63]` = 504 contiguous initialized bytes.
        let lim_bytes =
            unsafe { std::slice::from_raw_parts(props.limits_raw.as_ptr().cast::<u8>(), 504) };
        let lim_u32 = |off: usize| -> u32 {
            u32::from_ne_bytes([
                lim_bytes[off],
                lim_bytes[off + 1],
                lim_bytes[off + 2],
                lim_bytes[off + 3],
            ])
        };
        let lim_u64 = |off: usize| -> u64 {
            u64::from_ne_bytes([
                lim_bytes[off],
                lim_bytes[off + 1],
                lim_bytes[off + 2],
                lim_bytes[off + 3],
                lim_bytes[off + 4],
                lim_bytes[off + 5],
                lim_bytes[off + 6],
                lim_bytes[off + 7],
            ])
        };
        let lim_f32 = |off: usize| -> f32 {
            f32::from_ne_bytes([
                lim_bytes[off],
                lim_bytes[off + 1],
                lim_bytes[off + 2],
                lim_bytes[off + 3],
            ])
        };

        let max_image_dimension_2d = lim_u32(4);
        let max_texel_buffer_elements = lim_u32(20);
        let max_storage_buffer_range = lim_u32(28);
        let max_push_constants_size = lim_u32(32);
        let max_compute_shared_memory_size = lim_u32(216);
        let max_compute_workgroup_count = [lim_u32(220), lim_u32(224), lim_u32(228)];
        let max_compute_workgroup_invocations = lim_u32(232);
        let max_compute_workgroup_size = [lim_u32(236), lim_u32(240), lim_u32(244)];
        let min_storage_buffer_offset_alignment = lim_u64(328).max(1);
        let timestamp_period_ns = lim_f32(424) as f64;
        let non_coherent_atom_size = lim_u64(496).max(1);

        let query_texel_support = |fmt: u32| -> bool {
            let mut fp = VkFormatProperties::default();
            // SAFETY: Valid physical device and output struct pointer.
            unsafe { get_phys_fmt_props(phys_dev, fmt, &mut fp) };
            (fp.buffer_features & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT) != 0
        };
        let has_texel_rgba16f = query_texel_support(VK_FORMAT_R16G16B16A16_SFLOAT);
        let has_texel_rgba32f = query_texel_support(VK_FORMAT_R32G32B32A32_SFLOAT);
        let has_texel_rgba32u = query_texel_support(VK_FORMAT_R32G32B32A32_UINT);

        // SAFETY: `VkPhysicalDeviceMemoryProperties` is plain-old-data.
        let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
        // SAFETY: Valid physical device and output pointer.
        unsafe { get_phys_mem(phys_dev, &mut mem_props) };
        let mem_count = (mem_props.memory_type_count as usize).min(32);
        let has_unified_mem = (0..mem_count).any(|i| {
            let f = mem_props.memory_types[i].property_flags;
            let req = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            (f & req) == req
        });
        let is_uma = props.device_type != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && has_unified_mem;
        let mut memory_types = Vec::with_capacity(mem_count);
        for i in 0..mem_count {
            let mt = mem_props.memory_types[i];
            let f = mt.property_flags;
            let mut flags = Vec::with_capacity(4);
            if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 {
                flags.push("DL");
            }
            if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 {
                flags.push("HV");
            }
            if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0 {
                flags.push("COH");
            }
            if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0 {
                flags.push("HC");
            }
            let flag_str = if flags.is_empty() {
                "NONE".to_string()
            } else {
                flags.join("|")
            };
            let heap_mb = mem_props
                .memory_heaps
                .get(mt.heap_index as usize)
                .map_or(0, |h| h.size / (1024 * 1024));
            memory_types.push(format!("mt{i}:{flag_str}({heap_mb}MB)"));
        }

        // Query cooperative matrix shapes when extension is advertised.
        let mut cooperative_matrix_shapes = Vec::new();
        if has_cooperative_matrix
            // SAFETY: Signature matches `VK_KHR_cooperative_matrix` C ABI.
            && let Ok(get_coop_props) = unsafe {
                load_vk_proc::<PfnGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                    get_proc,
                    instance,
                    "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR",
                )
            }
        {
            let mut count = 0u32;
            // SAFETY: Querying cooperative matrix property count with null output array.
            if unsafe { get_coop_props(phys_dev, &mut count, ptr::null_mut()) } == VK_SUCCESS
                && count > 0
            {
                // SAFETY: `VkCooperativeMatrixPropertiesKHR` is plain-old-data.
                let mut shapes = vec![
                    VkCooperativeMatrixPropertiesKHR {
                        s_type: VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
                        p_next: ptr::null_mut(),
                        m_size: 0,
                        n_size: 0,
                        k_size: 0,
                        a_type: 0,
                        b_type: 0,
                        c_type: 0,
                        result_type: 0,
                        saturating_accumulation: 0,
                        scope: 0,
                    };
                    count as usize
                ];
                // SAFETY: `shapes` has capacity for `count` elements.
                if unsafe { get_coop_props(phys_dev, &mut count, shapes.as_mut_ptr()) }
                    == VK_SUCCESS
                {
                    cooperative_matrix_shapes.reserve(count as usize);
                    for s in &shapes[..count as usize] {
                        let sat = if s.saturating_accumulation != 0 {
                            "_sat"
                        } else {
                            ""
                        };
                        cooperative_matrix_shapes.push(format!(
                            "{}x{}x{}_{}_{}_{}_{}_{}{sat}",
                            s.m_size,
                            s.n_size,
                            s.k_size,
                            component_type_str(s.a_type),
                            component_type_str(s.b_type),
                            component_type_str(s.c_type),
                            component_type_str(s.result_type),
                            scope_str(s.scope),
                        ));
                    }
                }
            }
        }

        // Query Vulkan 1.2/1.3 features (do NOT enable extra features beyond FP16/16-bit storage).
        let mut f16_feat = VkPhysicalDeviceShaderFloat16Int8Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            p_next: ptr::null_mut(),
            shader_float16: 0,
            shader_int8: 0,
        };
        let mut stor16_feat = VkPhysicalDevice16BitStorageFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            p_next: ptr::null_mut(),
            storage_buffer_16bit_access: 0,
            uniform_and_storage_buffer_16bit_access: 0,
            storage_push_constant_16: 0,
            storage_input_output_16: 0,
        };
        let mut stor8_feat = VkPhysicalDevice8BitStorageFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
            p_next: ptr::null_mut(),
            storage_buffer_8bit_access: 0,
            uniform_and_storage_buffer_8bit_access: 0,
            storage_push_constant_8: 0,
        };
        let mut dot_feat = VkPhysicalDeviceShaderIntegerDotProductFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
            p_next: ptr::null_mut(),
            shader_integer_dot_product: 0,
        };
        let mut sg_ctrl_feat = VkPhysicalDeviceSubgroupSizeControlFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
            p_next: ptr::null_mut(),
            subgroup_size_control: 0,
            compute_full_subgroups: 0,
        };
        let mut has_fp16_compute = false;
        let mut has_16bit_storage = false;
        let mut has_8bit_storage = false;
        let mut has_int8_dot_product = false;
        let mut want_subgroup_size_control = false;
        let mut want_compute_full_subgroups = false;
        if can_vk11
            // SAFETY: Function signature matches Vulkan 1.1/1.2 C ABI.
            && let Ok(get_feat2) = unsafe {
                load_vk_proc::<PfnGetPhysicalDeviceFeatures2>(
                    get_proc,
                    instance,
                    "vkGetPhysicalDeviceFeatures2",
                )
            }
        {
            let mut feat_pnext: *mut c_void = ptr::null_mut();
            if has_subgroup_size_control {
                sg_ctrl_feat.p_next = feat_pnext;
                feat_pnext =
                    (&mut sg_ctrl_feat as *mut VkPhysicalDeviceSubgroupSizeControlFeatures).cast();
            }
            if query_int8_dot {
                dot_feat.p_next = feat_pnext;
                feat_pnext =
                    (&mut dot_feat as *mut VkPhysicalDeviceShaderIntegerDotProductFeatures).cast();
            }
            if query_8bit_storage {
                stor8_feat.p_next = feat_pnext;
                feat_pnext = (&mut stor8_feat as *mut VkPhysicalDevice8BitStorageFeatures).cast();
            }
            if can_vk12 {
                stor16_feat.p_next = feat_pnext;
                feat_pnext = (&mut stor16_feat as *mut VkPhysicalDevice16BitStorageFeatures).cast();
                f16_feat.p_next = feat_pnext;
                feat_pnext =
                    (&mut f16_feat as *mut VkPhysicalDeviceShaderFloat16Int8Features).cast();
            }
            let mut f2 = VkPhysicalDeviceFeatures2 {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                p_next: feat_pnext,
                features: [0; 55],
            };
            // SAFETY: `f2` and chained feature structs remain valid for the call.
            unsafe { get_feat2(phys_dev, &mut f2) };
            if can_vk12 {
                has_fp16_compute = config.prefer_fp16 && f16_feat.shader_float16 != 0;
                has_16bit_storage =
                    config.prefer_fp16 && stor16_feat.storage_buffer_16bit_access != 0;
            }
            if query_8bit_storage {
                has_8bit_storage = stor8_feat.storage_buffer_8bit_access != 0;
            }
            if query_int8_dot {
                has_int8_dot_product = dot_feat.shader_integer_dot_product != 0;
            }
            if has_subgroup_size_control && sg_ctrl_feat.subgroup_size_control != 0 {
                want_subgroup_size_control = true;
                want_compute_full_subgroups = sg_ctrl_feat.compute_full_subgroups != 0;
            }
        }

        // Enable queried FP16 / 16-bit storage features only when requested and supported.
        let mut dev_pnext_base: *mut c_void = ptr::null_mut();
        if has_16bit_storage {
            stor16_feat.storage_buffer_16bit_access = 1;
            stor16_feat.uniform_and_storage_buffer_16bit_access = 0;
            stor16_feat.storage_push_constant_16 = 0;
            stor16_feat.storage_input_output_16 = 0;
            stor16_feat.p_next = dev_pnext_base;
            dev_pnext_base = (&mut stor16_feat as *mut VkPhysicalDevice16BitStorageFeatures).cast();
        }
        if has_fp16_compute {
            f16_feat.shader_float16 = 1;
            f16_feat.shader_int8 = 0;
            f16_feat.p_next = dev_pnext_base;
            dev_pnext_base =
                (&mut f16_feat as *mut VkPhysicalDeviceShaderFloat16Int8Features).cast();
        }
        let dev_pnext_with_sg: *mut c_void = if want_subgroup_size_control {
            sg_ctrl_feat.subgroup_size_control = 1;
            sg_ctrl_feat.compute_full_subgroups = want_compute_full_subgroups as u32;
            sg_ctrl_feat.p_next = dev_pnext_base;
            (&mut sg_ctrl_feat as *mut VkPhysicalDeviceSubgroupSizeControlFeatures).cast()
        } else {
            dev_pnext_base
        };

        let try_create_device = |exts: &[*const c_char],
                                 queue_pnext: *const c_void,
                                 dev_pnext_ptr: *const c_void|
         -> Result<VkDevice, i32> {
            let prio = 1.0f32;
            let qci = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: queue_pnext,
                flags: 0,
                queue_family_index: qf_idx,
                queue_count: 1,
                p_queue_priorities: &prio,
            };
            let dci = VkDeviceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                p_next: dev_pnext_ptr,
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &qci,
                enabled_layer_count: 0,
                pp_enabled_layer_names: ptr::null(),
                enabled_extension_count: exts.len() as u32,
                pp_enabled_extension_names: if exts.is_empty() {
                    ptr::null()
                } else {
                    exts.as_ptr()
                },
                p_enabled_features: ptr::null(),
            };
            let mut dev: VkDevice = ptr::null_mut();
            // SAFETY: `phys_dev`, `dci`, and `dev` are valid pointers.
            let rc = unsafe { create_device(phys_dev, &dci, ptr::null(), &mut dev) };
            if rc == VK_SUCCESS && !dev.is_null() {
                Ok(dev)
            } else {
                Err(rc)
            }
        };

        let mut dev_exts_sg: Vec<*const c_char> = Vec::with_capacity(2);
        if ext_subgroup_size_control && !can_vk13 && want_subgroup_size_control {
            dev_exts_sg.push(c"VK_EXT_subgroup_size_control".as_ptr());
        }

        let requested_priority_mode = config.priority_mode.unwrap_or(if config.low_priority {
            VkQueuePriorityMode::Low
        } else {
            VkQueuePriorityMode::None
        });
        let mut active_priority_mode = VkQueuePriorityMode::None;
        let try_with_sg_fallback = |base_exts: &[*const c_char],
                                    queue_pnext: *const c_void|
         -> Result<(VkDevice, bool, bool), i32> {
            if want_subgroup_size_control {
                let mut exts = Vec::with_capacity(base_exts.len() + dev_exts_sg.len());
                exts.extend_from_slice(base_exts);
                exts.extend_from_slice(&dev_exts_sg);
                if let Ok(dev) = try_create_device(&exts, queue_pnext, dev_pnext_with_sg) {
                    return Ok((dev, true, want_compute_full_subgroups));
                }
            }
            let dev = try_create_device(base_exts, queue_pnext, dev_pnext_base)?;
            Ok((dev, false, false))
        };
        let (device, has_subgroup_size_control_enabled, has_compute_full_subgroups_enabled) =
            match (requested_priority_mode, ext_priority) {
                (VkQueuePriorityMode::Low, Some(ext)) => {
                    let gp = VkDeviceQueueGlobalPriorityCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO,
                        p_next: ptr::null(),
                        global_priority: VK_QUEUE_GLOBAL_PRIORITY_LOW,
                    };
                    match try_with_sg_fallback(
                        &[ext.as_ptr()],
                        (&gp as *const VkDeviceQueueGlobalPriorityCreateInfo).cast(),
                    ) {
                        Ok(res) => {
                            active_priority_mode = VkQueuePriorityMode::Low;
                            res
                        }
                        Err(_) => try_with_sg_fallback(&[], ptr::null())
                            .map_err(|rc| vk_result_to_error(rc, "vkCreateDevice"))?,
                    }
                }
                (VkQueuePriorityMode::Default, Some(ext)) => {
                    let gp = VkDeviceQueueGlobalPriorityCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO,
                        p_next: ptr::null(),
                        global_priority: VK_QUEUE_GLOBAL_PRIORITY_MEDIUM,
                    };
                    match try_with_sg_fallback(
                        &[ext.as_ptr()],
                        (&gp as *const VkDeviceQueueGlobalPriorityCreateInfo).cast(),
                    ) {
                        Ok(res) => {
                            active_priority_mode = VkQueuePriorityMode::Default;
                            res
                        }
                        Err(_) => try_with_sg_fallback(&[], ptr::null())
                            .map_err(|rc| vk_result_to_error(rc, "vkCreateDevice"))?,
                    }
                }
                _ => try_with_sg_fallback(&[], ptr::null())
                    .map_err(|rc| vk_result_to_error(rc, "vkCreateDevice"))?,
            };
        let has_low_priority = active_priority_mode == VkQueuePriorityMode::Low;

        // SAFETY: All loaded Vulkan entry point signatures match the Vulkan 1.1/1.2 C ABI.
        let destroy_device: PfnDestroyDevice =
            unsafe { load_vk_proc(get_proc, instance, "vkDestroyDevice")? };
        let mut dev_guard = InitDeviceGuard {
            device,
            destroy: destroy_device,
        };

        macro_rules! load {
            ($name:literal, $ty:ty) => {
                // SAFETY: Signature `$ty` matches the Vulkan C ABI entry point `$name`.
                unsafe { load_vk_proc::<$ty>(get_proc, instance, $name)? }
            };
        }

        let device_wait_idle = load!("vkDeviceWaitIdle", PfnDeviceWaitIdle);
        let get_device_queue = load!("vkGetDeviceQueue", PfnGetDeviceQueue);
        let create_buffer = load!("vkCreateBuffer", PfnCreateBuffer);
        let destroy_buffer = load!("vkDestroyBuffer", PfnDestroyBuffer);
        let create_buffer_view = load!("vkCreateBufferView", PfnCreateBufferView);
        let destroy_buffer_view = load!("vkDestroyBufferView", PfnDestroyBufferView);
        let get_buf_mem_reqs = load!(
            "vkGetBufferMemoryRequirements",
            PfnGetBufferMemoryRequirements
        );
        let alloc_memory = load!("vkAllocateMemory", PfnAllocateMemory);
        let free_memory = load!("vkFreeMemory", PfnFreeMemory);
        let bind_buf_mem = load!("vkBindBufferMemory", PfnBindBufferMemory);
        let map_memory = load!("vkMapMemory", PfnMapMemory);
        let unmap_memory = load!("vkUnmapMemory", PfnUnmapMemory);
        let flush_mapped_mem = load!("vkFlushMappedMemoryRanges", PfnFlushMappedMemoryRanges);
        let invalidate_mapped_mem = load!(
            "vkInvalidateMappedMemoryRanges",
            PfnInvalidateMappedMemoryRanges
        );
        let create_shader = load!("vkCreateShaderModule", PfnCreateShaderModule);
        let destroy_shader = load!("vkDestroyShaderModule", PfnDestroyShaderModule);
        let create_pipe_cache = load!("vkCreatePipelineCache", PfnCreatePipelineCache);
        let get_pipe_cache_data = load!("vkGetPipelineCacheData", PfnGetPipelineCacheData);
        let destroy_pipe_cache = load!("vkDestroyPipelineCache", PfnDestroyPipelineCache);
        let create_dsl = load!("vkCreateDescriptorSetLayout", PfnCreateDescriptorSetLayout);
        let destroy_dsl = load!(
            "vkDestroyDescriptorSetLayout",
            PfnDestroyDescriptorSetLayout
        );
        let create_pipe_layout = load!("vkCreatePipelineLayout", PfnCreatePipelineLayout);
        let destroy_pipe_layout = load!("vkDestroyPipelineLayout", PfnDestroyPipelineLayout);
        let create_compute_pipes = load!("vkCreateComputePipelines", PfnCreateComputePipelines);
        let destroy_pipeline = load!("vkDestroyPipeline", PfnDestroyPipeline);
        let create_desc_pool = load!("vkCreateDescriptorPool", PfnCreateDescriptorPool);
        let destroy_desc_pool = load!("vkDestroyDescriptorPool", PfnDestroyDescriptorPool);
        let alloc_desc_sets = load!("vkAllocateDescriptorSets", PfnAllocateDescriptorSets);
        let reset_desc_pool = load!("vkResetDescriptorPool", PfnResetDescriptorPool);
        let update_desc_sets = load!("vkUpdateDescriptorSets", PfnUpdateDescriptorSets);
        let create_cmd_pool = load!("vkCreateCommandPool", PfnCreateCommandPool);
        let destroy_cmd_pool = load!("vkDestroyCommandPool", PfnDestroyCommandPool);
        let alloc_cmd_bufs = load!("vkAllocateCommandBuffers", PfnAllocateCommandBuffers);
        let reset_cmd_buf = load!("vkResetCommandBuffer", PfnResetCommandBuffer);
        let begin_cmd_buf = load!("vkBeginCommandBuffer", PfnBeginCommandBuffer);
        let end_cmd_buf = load!("vkEndCommandBuffer", PfnEndCommandBuffer);
        let cmd_bind_pipeline = load!("vkCmdBindPipeline", PfnCmdBindPipeline);
        let cmd_bind_desc_sets = load!("vkCmdBindDescriptorSets", PfnCmdBindDescriptorSets);
        let cmd_push_constants = load!("vkCmdPushConstants", PfnCmdPushConstants);
        let cmd_dispatch = load!("vkCmdDispatch", PfnCmdDispatch);
        let cmd_pipeline_barrier = load!("vkCmdPipelineBarrier", PfnCmdPipelineBarrier);
        let cmd_copy_buffer = load!("vkCmdCopyBuffer", PfnCmdCopyBuffer);
        let cmd_fill_buffer = load!("vkCmdFillBuffer", PfnCmdFillBuffer);
        let create_fence = load!("vkCreateFence", PfnCreateFence);
        let destroy_fence = load!("vkDestroyFence", PfnDestroyFence);
        let wait_for_fences = load!("vkWaitForFences", PfnWaitForFences);
        let reset_fences = load!("vkResetFences", PfnResetFences);
        let queue_submit = load!("vkQueueSubmit", PfnQueueSubmit);

        // Optional timestamp query pool support (degrades gracefully if unsupported).
        let (
            destroy_query_pool,
            cmd_reset_query_pool,
            cmd_write_timestamp,
            get_query_pool_results,
            query_pool,
            query_pool_size,
        ) = if timestamp_valid_bits > 0 && timestamp_period_ns > 0.0 {
            // SAFETY: Function signatures match Vulkan 1.1 C ABI.
            let opt_procs = unsafe {
                (
                    load_vk_proc::<PfnCreateQueryPool>(get_proc, instance, "vkCreateQueryPool")
                        .ok(),
                    load_vk_proc::<PfnDestroyQueryPool>(get_proc, instance, "vkDestroyQueryPool")
                        .ok(),
                    load_vk_proc::<PfnCmdResetQueryPool>(get_proc, instance, "vkCmdResetQueryPool")
                        .ok(),
                    load_vk_proc::<PfnCmdWriteTimestamp>(get_proc, instance, "vkCmdWriteTimestamp")
                        .ok(),
                    load_vk_proc::<PfnGetQueryPoolResults>(
                        get_proc,
                        instance,
                        "vkGetQueryPoolResults",
                    )
                    .ok(),
                )
            };
            if let (
                Some(create_qp),
                Some(destroy_qp),
                Some(reset_qp),
                Some(write_ts),
                Some(get_qp),
            ) = opt_procs
            {
                let qpci = VkQueryPoolCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    query_type: VK_QUERY_TYPE_TIMESTAMP,
                    query_count: TIMESTAMP_QUERY_POOL_SIZE,
                    pipeline_statistics: 0,
                };
                let mut qp: VkQueryPool = 0;
                // SAFETY: Valid device and query pool create info.
                let rc = unsafe { create_qp(device, &qpci, ptr::null(), &mut qp) };
                if rc == VK_SUCCESS && qp != 0 {
                    (
                        Some(destroy_qp),
                        Some(reset_qp),
                        Some(write_ts),
                        Some(get_qp),
                        qp,
                        TIMESTAMP_QUERY_POOL_SIZE,
                    )
                } else {
                    (None, None, None, None, 0, 0)
                }
            } else {
                (None, None, None, None, 0, 0)
            }
        } else {
            (None, None, None, None, 0, 0)
        };

        let destroy_qp_if_created = || {
            if query_pool != 0
                && let Some(destroy_qp) = destroy_query_pool
            {
                // SAFETY: `device` and `query_pool` are valid and not yet owned by `VkContext`.
                unsafe { destroy_qp(device, query_pool, ptr::null()) };
            }
        };

        let mut queue: VkQueue = ptr::null_mut();
        // SAFETY: `device` and `qf_idx` are valid and queue count is 1.
        unsafe { get_device_queue(device, qf_idx, 0, &mut queue) };

        let cpci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: qf_idx,
        };
        let mut cmd_pool: VkCommandPool = 0;
        // SAFETY: Valid device and create info pointer.
        let rc = unsafe { create_cmd_pool(device, &cpci, ptr::null(), &mut cmd_pool) };
        if rc != VK_SUCCESS {
            destroy_qp_if_created();
            return Err(vk_result_to_error(rc, "vkCreateCommandPool"));
        }

        let cbai = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: cmd_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
        // SAFETY: Valid device, pool, and output pointer.
        let rc = unsafe { alloc_cmd_bufs(device, &cbai, &mut cmd_buf) };
        if rc != VK_SUCCESS {
            // SAFETY: Cleaning up pool created above.
            unsafe { destroy_cmd_pool(device, cmd_pool, ptr::null()) };
            destroy_qp_if_created();
            return Err(vk_result_to_error(rc, "vkAllocateCommandBuffers"));
        }

        let fci = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut fence: VkFence = 0;
        // SAFETY: Valid device and fence create info.
        let rc = unsafe { create_fence(device, &fci, ptr::null(), &mut fence) };
        if rc != VK_SUCCESS {
            // SAFETY: Cleaning up pool created above.
            unsafe { destroy_cmd_pool(device, cmd_pool, ptr::null()) };
            destroy_qp_if_created();
            return Err(vk_result_to_error(rc, "vkCreateFence"));
        }

        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 16384,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                descriptor_count: 4096,
            },
        ];
        let dpci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 4096,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool: VkDescriptorPool = 0;
        // SAFETY: Valid device and descriptor pool create info.
        let rc = unsafe { create_desc_pool(device, &dpci, ptr::null(), &mut desc_pool) };
        if rc != VK_SUCCESS {
            // SAFETY: Cleaning up resources created above.
            unsafe {
                destroy_fence(device, fence, ptr::null());
                destroy_cmd_pool(device, cmd_pool, ptr::null());
            }
            destroy_qp_if_created();
            return Err(vk_result_to_error(rc, "vkCreateDescriptorPool"));
        }

        let shader_hash = cache::compute_shader_hash(ALL_SHADER_SPVS);
        let cache_identity = CacheIdentity {
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            driver_version: props.driver_version,
            pipeline_cache_uuid: props.pipeline_cache_uuid,
            shader_hash,
        };

        let (initial_cache, mut cache_outcome) = match &config.pipeline_cache_dir {
            Some(dir) => cache::load_cache_file(dir, &cache_identity),
            None => (Vec::new(), CacheLoadOutcome::Disabled),
        };

        let mut pipe_cache: VkPipelineCache = 0;
        let pcci = VkPipelineCacheCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            initial_data_size: initial_cache.len(),
            p_initial_data: if initial_cache.is_empty() {
                ptr::null()
            } else {
                initial_cache.as_ptr().cast()
            },
        };
        // SAFETY: Valid device and cache create info.
        let mut rc = unsafe { create_pipe_cache(device, &pcci, ptr::null(), &mut pipe_cache) };
        if rc != VK_SUCCESS && !initial_cache.is_empty() {
            // Retry with an empty cache if the driver rejected the loaded blob.
            cache_outcome = CacheLoadOutcome::RebuiltCorrupt;
            let empty_pcci = VkPipelineCacheCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                initial_data_size: 0,
                p_initial_data: ptr::null(),
            };
            // SAFETY: Valid device and empty cache create info.
            rc = unsafe { create_pipe_cache(device, &empty_pcci, ptr::null(), &mut pipe_cache) };
        }
        if rc != VK_SUCCESS {
            // SAFETY: Cleaning up resources created above.
            unsafe {
                if query_pool != 0
                    && let Some(destroy_qp) = destroy_query_pool
                {
                    destroy_qp(device, query_pool, ptr::null());
                }
                destroy_desc_pool(device, desc_pool, ptr::null());
                destroy_fence(device, fence, ptr::null());
                destroy_cmd_pool(device, cmd_pool, ptr::null());
            }
            return Err(vk_result_to_error(rc, "vkCreatePipelineCache"));
        }

        let ssbo_cap = if max_storage_buffer_range > 0 {
            max_storage_buffer_range as usize
        } else {
            MAX_GPU_BUFFER_BYTES
        };
        let effective_max_buffer_bytes = config
            .max_buffer_bytes
            .min(MAX_GPU_BUFFER_BYTES)
            .min(ssbo_cap);
        let device_name = c_str_to_string(&props.device_name);

        let info = VkDeviceInfo {
            device_name,
            device_type: props.device_type,
            api_version: props.api_version,
            api_major: vk_version_major(props.api_version),
            api_minor: vk_version_minor(props.api_version),
            api_patch: vk_version_patch(props.api_version),
            driver_version: props.driver_version,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            pipeline_cache_uuid: props.pipeline_cache_uuid,
            is_uma,
            queue_family_index: qf_idx,
            requested_priority_mode,
            active_priority_mode,
            timestamp_valid_bits,
            max_image_dimension_2d,
            max_texel_buffer_elements,
            max_storage_buffer_range,
            max_push_constants_size,
            max_compute_shared_memory_size,
            max_compute_workgroup_count,
            max_compute_workgroup_invocations,
            max_compute_workgroup_size,
            min_storage_buffer_offset_alignment,
            non_coherent_atom_size,
            timestamp_period_ns,
            subgroup_size,
            subgroup_supported_stages,
            subgroup_supported_operations,
            has_subgroup_size_control,
            has_subgroup_size_control_enabled,
            has_compute_full_subgroups_enabled,
            min_subgroup_size,
            max_subgroup_size,
            max_compute_workgroup_subgroups,
            required_subgroup_size_stages,
            has_fp16_compute,
            has_16bit_storage,
            has_texel_rgba16f,
            has_texel_rgba32f,
            has_texel_rgba32u,
            has_int8_dot_product,
            has_int8_dot_product_4x8,
            has_8bit_storage,
            has_buffer_device_address,
            has_push_descriptor,
            has_cooperative_matrix,
            cooperative_matrix_shapes,
            memory_types,
            has_low_priority,
            cache_outcome,
        };

        // Transfer ownership out of initialization guards.
        dev_guard.device = ptr::null_mut();
        inst_guard.instance = ptr::null_mut();

        Ok(Self {
            _lib: lib,
            info,
            effective_max_buffer_bytes,
            fence_timeout: config.fence_timeout,
            abort_signal: config.abort_signal,
            cache_dir: config.pipeline_cache_dir,
            cache_identity,
            mem_props,
            instance,
            device,
            queue,
            cmd_pool,
            cmd_buf,
            fence,
            desc_pool,
            pipe_cache,
            query_pool,
            query_pool_size,
            submit_lock: Mutex::new(()),
            device_lost: AtomicBool::new(false),
            submission_in_flight: AtomicBool::new(false),
            live_buffer_bytes: AtomicUsize::new(0),
            max_buffer_bytes_seen: AtomicUsize::new(0),
            profile: VkProfileCounters::default(),
            elem_1d_pipe: Mutex::new(None),
            destroy_instance,
            destroy_device,
            device_wait_idle,
            create_buffer,
            destroy_buffer,
            create_buffer_view,
            destroy_buffer_view,
            get_buf_mem_reqs,
            alloc_memory,
            free_memory,
            bind_buf_mem,
            map_memory,
            unmap_memory,
            flush_mapped_mem,
            invalidate_mapped_mem,
            create_shader,
            destroy_shader,
            get_pipe_cache_data,
            destroy_pipe_cache,
            create_dsl,
            destroy_dsl,
            create_pipe_layout,
            destroy_pipe_layout,
            create_compute_pipes,
            destroy_pipeline,
            destroy_desc_pool,
            alloc_desc_sets,
            reset_desc_pool,
            update_desc_sets,
            destroy_cmd_pool,
            reset_cmd_buf,
            begin_cmd_buf,
            end_cmd_buf,
            cmd_bind_pipeline,
            cmd_bind_desc_sets,
            cmd_push_constants,
            cmd_dispatch,
            cmd_pipeline_barrier,
            cmd_copy_buffer,
            cmd_fill_buffer,
            destroy_fence,
            wait_for_fences,
            reset_fences,
            queue_submit,
            destroy_query_pool,
            cmd_reset_query_pool,
            cmd_write_timestamp,
            get_query_pool_results,
        })
    }

    pub(crate) fn check_not_lost(&self) -> SirenResult<()> {
        if self.is_device_lost() {
            return Err(SirenError::hardware_failed("vulkan: device lost"));
        }
        Ok(())
    }

    pub(crate) fn mark_device_lost(&self) {
        self.device_lost.store(true, Ordering::Release);
    }

    /// Simulates a sticky device-lost condition for fault-injection tests.
    pub fn simulate_device_lost(&self) {
        self.mark_device_lost();
    }

    /// Returns `true` if the device has entered a sticky lost state.
    pub fn is_device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Acquire)
    }

    /// Attempts a bounded wait for an abandoned in-flight submission to finish.
    ///
    /// Returns `true` when it is safe to destroy Vulkan resources (`!submission_in_flight`
    /// or the fence signaled / device reported lost), or `false` if GPU work is still
    /// executing and destroying referenced handles would cause a use-after-free.
    pub(crate) fn try_quiesce_in_flight(&self, wait: Duration) -> bool {
        if !self.submission_in_flight.load(Ordering::Acquire) {
            return true;
        }
        let ns = wait.as_nanos().min(u64::MAX as u128) as u64;
        // SAFETY: `self.fence` is valid and owned by `self.device`.
        let rc = unsafe { (self.wait_for_fences)(self.device, 1, &self.fence, 1, ns) };
        if rc == VK_SUCCESS || rc == VK_ERROR_DEVICE_LOST {
            self.submission_in_flight.store(false, Ordering::Release);
            true
        } else {
            false
        }
    }

    /// Peak single-buffer allocation size observed on this context (bytes).
    pub fn max_buffer_allocated_bytes(&self) -> usize {
        self.max_buffer_bytes_seen.load(Ordering::Relaxed)
    }

    /// Currently live total allocated buffer memory tracked by this context (bytes).
    pub fn live_buffer_allocated_bytes(&self) -> usize {
        self.live_buffer_bytes.load(Ordering::Relaxed)
    }

    /// Returns a snapshot of cumulative profiling counters and memory gauges.
    pub fn profile_snapshot(&self) -> VkProfileSnapshot {
        let p = &self.profile;
        VkProfileSnapshot {
            submits: p.submits.load(Ordering::Relaxed),
            dispatches: p.dispatches.load(Ordering::Relaxed),
            barriers: p.barriers.load(Ordering::Relaxed),
            copies: p.copies.load(Ordering::Relaxed),
            fills: p.fills.load(Ordering::Relaxed),
            alloc_calls: p.alloc_calls.load(Ordering::Relaxed),
            alloc_bytes: p.alloc_bytes.load(Ordering::Relaxed),
            alloc_us: p.alloc_us.load(Ordering::Relaxed),
            free_calls: p.free_calls.load(Ordering::Relaxed),
            free_us: p.free_us.load(Ordering::Relaxed),
            upload_calls: p.upload_calls.load(Ordering::Relaxed),
            upload_bytes: p.upload_bytes.load(Ordering::Relaxed),
            upload_us: p.upload_us.load(Ordering::Relaxed),
            download_calls: p.download_calls.load(Ordering::Relaxed),
            download_bytes: p.download_bytes.load(Ordering::Relaxed),
            download_us: p.download_us.load(Ordering::Relaxed),
            record_us: p.record_us.load(Ordering::Relaxed),
            submit_us: p.submit_us.load(Ordering::Relaxed),
            wait_fence_us: p.wait_fence_us.load(Ordering::Relaxed),
            desc_reset_us: p.desc_reset_us.load(Ordering::Relaxed),
            gpu_batch_us: p.gpu_batch_us.load(Ordering::Relaxed),
            live_buffer_bytes: self.live_buffer_bytes.load(Ordering::Relaxed),
            peak_live_buffer_bytes: p.peak_live_buffer_bytes.load(Ordering::Relaxed),
            max_single_buffer_bytes: self.max_buffer_bytes_seen.load(Ordering::Relaxed),
        }
    }

    #[inline]
    pub(crate) fn elapsed_us(t0: Option<Instant>) -> u64 {
        t0.map_or(0, |t| t.elapsed().as_micros().min(u64::MAX as u128) as u64)
    }

    /// Waits for all queued device work to complete (e.g., on `on_yield`).
    pub fn wait_idle(&self) -> SirenResult<()> {
        let _guard = self
            .submit_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.check_not_lost()?;
        // SAFETY: Valid device handle under submission lock.
        let rc = unsafe { (self.device_wait_idle)(self.device) };
        if rc != VK_SUCCESS {
            return Err(self.handle_vk_err(rc, "vkDeviceWaitIdle"));
        }
        Ok(())
    }

    /// Starts a command buffer recording batch holding the submission lock.
    pub fn begin_batch(&self) -> SirenResult<VkBatch<'_>> {
        VkBatch::begin_labeled(self, "batch")
    }

    /// Starts a labeled command buffer recording batch holding the submission lock.
    pub fn begin_batch_labeled(&self, stage: &'static str) -> SirenResult<VkBatch<'_>> {
        VkBatch::begin_labeled(self, stage)
    }

    /// Starts a labeled command buffer recording batch with hardware timestamp queries
    /// enabled whenever the device supports them, regardless of global timing observers.
    pub fn begin_batch_timed(&self, stage: &'static str) -> SirenResult<VkBatch<'_>> {
        VkBatch::begin_timed(self, stage)
    }

    /// Returns `true` if the context's cooperative abort signal has been triggered.
    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.abort_signal.as_ref().is_some_and(|s| s.is_aborted())
    }

    /// Returns `true` if `sg` can be enforced via `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`.
    pub fn can_require_subgroup_size(&self, sg: u32) -> bool {
        self.info.has_subgroup_size_control_enabled
            && sg >= self.info.min_subgroup_size
            && sg <= self.info.max_subgroup_size
            && (self.info.required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0
    }

    /// Creates a compute pipeline backed by the context's pipeline cache.
    pub fn create_compute_pipeline(
        &self,
        spv: &[u8],
        num_bindings: u32,
        push_bytes: u32,
    ) -> SirenResult<VkPipeline> {
        self.create_compute_pipeline_inner(spv, None, num_bindings, push_bytes, None, &[])
    }

    /// Creates a compute pipeline from an extended [`VkPipelineSpec`] supporting mixed descriptor
    /// types, specialization constants, and optional required subgroup size control.
    pub fn create_compute_pipeline_ex(&self, spec: &VkPipelineSpec) -> SirenResult<VkPipeline> {
        if let Some(sg) = spec.required_subgroup_size
            && !self.can_require_subgroup_size(sg)
        {
            return Err(SirenError::invalid_use(format!(
                "vulkan: required subgroup size {sg} unsupported on {} (enabled={}, range={}..={}, stages=0x{:x})",
                self.info.device_name,
                self.info.has_subgroup_size_control_enabled,
                self.info.min_subgroup_size,
                self.info.max_subgroup_size,
                self.info.required_subgroup_size_stages,
            )));
        }
        self.create_compute_pipeline_inner(
            spec.spv,
            Some(spec.bindings),
            spec.bindings.len() as u32,
            spec.push_bytes,
            spec.required_subgroup_size,
            spec.spec_u32,
        )
    }

    fn create_compute_pipeline_inner(
        &self,
        spv: &[u8],
        binding_kinds: Option<&[VkBindingKind]>,
        num_bindings: u32,
        push_bytes: u32,
        required_subgroup_size: Option<u32>,
        spec_u32: &[(u32, u32)],
    ) -> SirenResult<VkPipeline> {
        self.check_not_lost()?;
        if spv.is_empty() || !spv.len().is_multiple_of(4) {
            return Err(SirenError::invalid_use(format!(
                "vulkan: invalid SPIR-V byte length {}",
                spv.len()
            )));
        }
        if push_bytes > self.info.max_push_constants_size {
            return Err(SirenError::invalid_use(format!(
                "vulkan: push constant size {push_bytes} exceeds device limit {}",
                self.info.max_push_constants_size
            )));
        }

        let words: Vec<u32> = spv
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let smci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: spv.len(),
            p_code: words.as_ptr(),
        };
        let mut sm: VkShaderModule = 0;
        // SAFETY: `words` is 4-byte aligned and outlives the call.
        let rc = unsafe { (self.create_shader)(self.device, &smci, ptr::null(), &mut sm) };
        if rc != VK_SUCCESS {
            return Err(self.handle_vk_err(rc, "vkCreateShaderModule"));
        }

        let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..num_bindings)
            .map(|binding| {
                let descriptor_type = match binding_kinds.and_then(|k| k.get(binding as usize)) {
                    Some(VkBindingKind::UniformTexelBuffer) => {
                        VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                    }
                    _ => VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                };
                VkDescriptorSetLayoutBinding {
                    binding,
                    descriptor_type,
                    descriptor_count: 1,
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    p_immutable_samplers: ptr::null(),
                }
            })
            .collect();
        let dslci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: num_bindings,
            p_bindings: if bindings.is_empty() {
                ptr::null()
            } else {
                bindings.as_ptr()
            },
        };
        let mut dsl: VkDescriptorSetLayout = 0;
        // SAFETY: Valid device and descriptor set layout info.
        let rc = unsafe { (self.create_dsl)(self.device, &dslci, ptr::null(), &mut dsl) };
        if rc != VK_SUCCESS {
            // SAFETY: Cleaning up shader module on failure.
            unsafe { (self.destroy_shader)(self.device, sm, ptr::null()) };
            return Err(self.handle_vk_err(rc, "vkCreateDescriptorSetLayout"));
        }

        let pcr = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: push_bytes,
        };
        let plci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &dsl,
            push_constant_range_count: if push_bytes > 0 { 1 } else { 0 },
            p_push_constant_ranges: if push_bytes > 0 { &pcr } else { ptr::null() },
        };
        let mut layout: VkPipelineLayout = 0;
        // SAFETY: Valid device and pipeline layout info.
        let rc = unsafe { (self.create_pipe_layout)(self.device, &plci, ptr::null(), &mut layout) };
        if rc != VK_SUCCESS {
            // SAFETY: Cleaning up handles on failure.
            unsafe {
                (self.destroy_dsl)(self.device, dsl, ptr::null());
                (self.destroy_shader)(self.device, sm, ptr::null());
            }
            return Err(self.handle_vk_err(rc, "vkCreatePipelineLayout"));
        }

        let mut map_entries = Vec::with_capacity(spec_u32.len());
        let mut spec_data = Vec::with_capacity(spec_u32.len());
        for (idx, &(id, val)) in spec_u32.iter().enumerate() {
            map_entries.push(VkSpecializationMapEntry {
                constant_id: id,
                offset: (idx * std::mem::size_of::<u32>()) as u32,
                size: std::mem::size_of::<u32>(),
            });
            spec_data.push(val);
        }
        let spec_info = VkSpecializationInfo {
            map_entry_count: map_entries.len() as u32,
            p_map_entries: if map_entries.is_empty() {
                ptr::null()
            } else {
                map_entries.as_ptr()
            },
            data_size: spec_data.len() * std::mem::size_of::<u32>(),
            p_data: if spec_data.is_empty() {
                ptr::null()
            } else {
                spec_data.as_ptr().cast()
            },
        };

        let req_sg_info = VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
            p_next: ptr::null(),
            required_subgroup_size: required_subgroup_size.unwrap_or(0),
        };
        let stage_pnext = if required_subgroup_size.is_some() {
            (&req_sg_info as *const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo).cast()
        } else {
            ptr::null()
        };

        let entry = c"main";
        let cpci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: stage_pnext,
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: sm,
                p_name: entry.as_ptr(),
                p_specialization_info: if spec_u32.is_empty() {
                    ptr::null()
                } else {
                    &spec_info
                },
            },
            layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipelineHandle = 0;
        // SAFETY: Valid device, pipeline cache, and create info.
        let rc = unsafe {
            (self.create_compute_pipes)(
                self.device,
                self.pipe_cache,
                1,
                &cpci,
                ptr::null(),
                &mut pipeline,
            )
        };
        // SAFETY: Shader module can be destroyed immediately after pipeline creation.
        unsafe { (self.destroy_shader)(self.device, sm, ptr::null()) };
        if rc != VK_SUCCESS {
            // SAFETY: Cleaning up layout and DSL on failure.
            unsafe {
                (self.destroy_pipe_layout)(self.device, layout, ptr::null());
                (self.destroy_dsl)(self.device, dsl, ptr::null());
            }
            return Err(self.handle_vk_err(rc, "vkCreateComputePipelines"));
        }

        Ok(VkPipeline {
            dsl,
            layout,
            pipeline,
            num_bindings,
            push_bytes,
        })
    }

    /// Destroys a compute pipeline and its layout/descriptor set layout.
    pub fn destroy_compute_pipeline(&self, pipe: VkPipeline) {
        if !self.try_quiesce_in_flight(Duration::from_millis(50)) {
            return;
        }
        // SAFETY: Pipeline handles belong to `self.device`, are idle, and are destroyed once.
        unsafe {
            if pipe.pipeline != 0 {
                (self.destroy_pipeline)(self.device, pipe.pipeline, ptr::null());
            }
            if pipe.layout != 0 {
                (self.destroy_pipe_layout)(self.device, pipe.layout, ptr::null());
            }
            if pipe.dsl != 0 {
                (self.destroy_dsl)(self.device, pipe.dsl, ptr::null());
            }
        }
    }

    /// Serializes the active Vulkan pipeline cache to disk if `pipeline_cache_dir` was configured.
    ///
    /// Returns `Ok(true)` when a cache file was written, or `Ok(false)` when caching is disabled.
    pub fn save_pipeline_cache(&self) -> SirenResult<bool> {
        self.check_not_lost()?;
        let Some(dir) = &self.cache_dir else {
            return Ok(false);
        };
        let mut size = 0usize;
        // SAFETY: Null output pointer queries required byte length.
        let rc = unsafe {
            (self.get_pipe_cache_data)(self.device, self.pipe_cache, &mut size, ptr::null_mut())
        };
        if rc != VK_SUCCESS {
            return Err(self.handle_vk_err(rc, "vkGetPipelineCacheData(size)"));
        }
        let mut blob = vec![0u8; size];
        if size > 0 {
            // SAFETY: `blob` has space for `size` bytes.
            let rc = unsafe {
                (self.get_pipe_cache_data)(
                    self.device,
                    self.pipe_cache,
                    &mut size,
                    blob.as_mut_ptr().cast(),
                )
            };
            if rc != VK_SUCCESS {
                return Err(self.handle_vk_err(rc, "vkGetPipelineCacheData"));
            }
            blob.truncate(size);
        }
        cache::save_cache_file(dir, &self.cache_identity, &blob)?;
        Ok(true)
    }

    fn get_or_create_elem_1d_pipe(&self) -> SirenResult<VkPipeline> {
        let mut guard = self
            .elem_1d_pipe
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(pipe) = *guard {
            return Ok(pipe);
        }
        let pipe = self.create_compute_pipeline(SPV_ELEM_1D, 3, 32)?;
        *guard = Some(pipe);
        Ok(pipe)
    }

    /// Runs a single `vk_elem_1d` compute shader operation end-to-end on the GPU.
    pub fn run_elem_1d(
        &self,
        op: ElemOp,
        a: &[f32],
        b: &[f32],
        d0: u32,
        d1: u32,
        d2: u32,
        param0: f32,
        param1: f32,
        out_len: usize,
    ) -> SirenResult<Vec<f32>> {
        self.check_not_lost()?;
        if out_len == 0 {
            return Ok(Vec::new());
        }
        let n_u32 = u32::try_from(out_len)
            .map_err(|_| SirenError::invalid_use("vulkan: elem_1d out_len exceeds u32::MAX"))?;
        let pipe = self.get_or_create_elem_1d_pipe()?;

        let a_data: &[f32] = if a.is_empty() { &[0.0] } else { a };
        let b_data: &[f32] = if b.is_empty() { &[0.0] } else { b };
        let out_bytes = out_len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| SirenError::out_of_memory("vulkan: elem_1d output size overflow"))?;

        let buf_a = self.upload_f32(a_data)?;
        let buf_b = match self.upload_f32(b_data) {
            Ok(buf) => buf,
            Err(err) => {
                self.free_buffer(buf_a);
                return Err(err);
            }
        };
        let buf_out = match self.alloc_device_buffer(out_bytes) {
            Ok(buf) => buf,
            Err(err) => {
                self.free_buffer(buf_b);
                self.free_buffer(buf_a);
                return Err(err);
            }
        };

        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(op as u32).to_le_bytes());
        push[4..8].copy_from_slice(&n_u32.to_le_bytes());
        push[8..12].copy_from_slice(&d0.to_le_bytes());
        push[12..16].copy_from_slice(&d1.to_le_bytes());
        push[16..20].copy_from_slice(&d2.to_le_bytes());
        push[20..24].copy_from_slice(&0u32.to_le_bytes());
        push[24..28].copy_from_slice(&param0.to_le_bytes());
        push[28..32].copy_from_slice(&param1.to_le_bytes());

        let gx = n_u32.div_ceil(128);
        let run_res = (|| -> SirenResult<Vec<f32>> {
            let mut batch = self.begin_batch()?;
            batch.barrier_transfer_to_compute();
            batch.dispatch(&pipe, &[&buf_a, &buf_b, &buf_out], &push, gx, 1, 1)?;
            batch.barrier_compute_to_transfer();
            batch.submit_and_wait()?;
            self.download_f32(&buf_out, out_len)
        })();

        self.free_buffer(buf_out);
        self.free_buffer(buf_b);
        self.free_buffer(buf_a);
        run_res
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        if !self.try_quiesce_in_flight(Duration::from_millis(250)) {
            // An abandoned GPU submission is still executing after timeout/abort.
            // Skip destroying in-flight Vulkan handles rather than triggering a GPU UAF.
            return;
        }
        if !self.is_device_lost() {
            // SAFETY: Best-effort wait before destroying owned resources.
            unsafe {
                let _ = (self.device_wait_idle)(self.device);
            }
        }
        if let Some(pipe) = self
            .elem_1d_pipe
            .get_mut()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            self.destroy_compute_pipeline(pipe);
        }
        // SAFETY: Destroying all Vulkan objects owned by this context in reverse creation order.
        unsafe {
            if self.query_pool != 0
                && let Some(destroy_qp) = self.destroy_query_pool
            {
                destroy_qp(self.device, self.query_pool, ptr::null());
            }
            if self.pipe_cache != 0 {
                (self.destroy_pipe_cache)(self.device, self.pipe_cache, ptr::null());
            }
            if self.desc_pool != 0 {
                (self.destroy_desc_pool)(self.device, self.desc_pool, ptr::null());
            }
            if self.fence != 0 {
                (self.destroy_fence)(self.device, self.fence, ptr::null());
            }
            if self.cmd_pool != 0 {
                (self.destroy_cmd_pool)(self.device, self.cmd_pool, ptr::null());
            }
            if !self.device.is_null() {
                (self.destroy_device)(self.device, ptr::null());
            }
            if !self.instance.is_null() {
                (self.destroy_instance)(self.instance, ptr::null());
            }
        }
    }
}
