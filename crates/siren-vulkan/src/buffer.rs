// SPDX-License-Identifier: MIT
// Adapted from Aegon (MIT)

//! Vulkan buffer allocation, UMA/discrete memory placement, and host/device transfers.

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::Ordering;
use std::time::Instant;

use siren_core::timing;
use siren_core::{SirenError, SirenResult};

use crate::context::{VkContext, validate_buffer_view_request};
use crate::ffi::{
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
    VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, VK_SUCCESS,
    VK_WHOLE_SIZE, VkBuffer, VkBufferCreateInfo, VkBufferView, VkBufferViewCreateInfo,
    VkDeviceMemory, VkDeviceSize, VkFlags, VkMappedMemoryRange, VkMemoryAllocateInfo,
    VkMemoryRequirements, vk_result_to_error,
};

/// A Vulkan buffer view for `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER` bindings.
#[derive(Clone, Copy, Debug)]
pub struct VkBufferViewHandle {
    pub(crate) view: VkBufferView,
    pub format: u32,
    pub range: u64,
}

/// Hard single-buffer allocation cap (128 MiB).
pub const MAX_GPU_BUFFER_BYTES: usize = 128 * 1024 * 1024;

/// A Vulkan buffer paired with its dedicated device memory allocation.
pub struct VkBufferAlloc {
    pub(crate) buffer: VkBuffer,
    pub(crate) memory: VkDeviceMemory,
    pub size: usize,
    pub alloc_size: u64,
    pub is_host_visible: bool,
    pub is_coherent: bool,
    pub is_cached: bool,
    pub(crate) mapped: *mut u8,
}

// SAFETY: Vulkan buffer/memory handles and persistent mappings are synchronized externally
// by callers and `VkContext`'s command submission mutex.
unsafe impl Send for VkBufferAlloc {}
// SAFETY: Vulkan buffer/memory handles and persistent mappings are synchronized externally
// by callers and `VkContext`'s command submission mutex.
unsafe impl Sync for VkBufferAlloc {}

impl VkBufferAlloc {
    pub fn len(&self) -> usize {
        self.size
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    pub fn is_mapped(&self) -> bool {
        !self.mapped.is_null()
    }

    /// Returns a read-only pointer to mapped host-visible memory, or null if not mapped.
    pub fn as_ptr(&self) -> *const u8 {
        self.mapped
    }

    /// Returns a mutable pointer to mapped host-visible memory, or null if not mapped.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.mapped
    }
}

impl VkContext {
    fn validate_alloc_size(&self, size: usize) -> SirenResult<()> {
        self.check_not_lost()?;
        if size == 0 {
            return Err(SirenError::invalid_use("vulkan: buffer size must be > 0"));
        }
        if size > self.effective_max_buffer_bytes {
            return Err(SirenError::out_of_memory(format!(
                "vulkan: requested buffer size {size} exceeds limit {}",
                self.effective_max_buffer_bytes
            )));
        }
        Ok(())
    }

    fn find_mem_type(
        &self,
        type_bits: u32,
        required: VkFlags,
        forbidden: VkFlags,
        min_size: VkDeviceSize,
    ) -> Option<u32> {
        let count = self.mem_props.memory_type_count.min(32);
        for i in 0..count {
            if (type_bits & (1u32 << i)) == 0 {
                continue;
            }
            let mt = self.mem_props.memory_types[i as usize];
            let heap_idx = mt.heap_index as usize;
            if heap_idx >= self.mem_props.memory_heaps.len() {
                continue;
            }
            let heap_sz = self.mem_props.memory_heaps[heap_idx].size;
            let f = mt.property_flags;
            if (f & required) == required && (f & forbidden) == 0 && heap_sz >= min_size {
                return Some(i);
            }
        }
        None
    }

    fn record_alloc_bytes(&self, bytes: u64) {
        let b = bytes.min(usize::MAX as u64) as usize;
        let live_after = self.live_buffer_bytes.fetch_add(b, Ordering::Relaxed) + b;
        let mut cur_peak = self.profile.peak_live_buffer_bytes.load(Ordering::Relaxed);
        while live_after > cur_peak {
            match self.profile.peak_live_buffer_bytes.compare_exchange_weak(
                cur_peak,
                live_after,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur_peak = actual,
            }
        }
        let mut cur_max = self.max_buffer_bytes_seen.load(Ordering::Relaxed);
        while b > cur_max {
            match self.max_buffer_bytes_seen.compare_exchange_weak(
                cur_max,
                b,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur_max = actual,
            }
        }
    }

    fn alloc_buffer_with_mem_choice(
        &self,
        size: usize,
        host_visible: bool,
        prefer_cached: bool,
        device_only: bool,
    ) -> SirenResult<VkBufferAlloc> {
        self.validate_alloc_size(size)?;
        let profiling = timing::is_enabled() || timing::is_op_enabled();
        let alloc_t0 = profiling.then(Instant::now);

        let bci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: size as VkDeviceSize,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        // SAFETY: `self.device`, `bci`, and `buffer` are valid pointers.
        let rc = unsafe { (self.create_buffer)(self.device, &bci, ptr::null(), &mut buffer) };
        if rc != VK_SUCCESS {
            return Err(self.handle_vk_err(rc, &format!("vkCreateBuffer({size})")));
        }

        let mut reqs = VkMemoryRequirements::default();
        // SAFETY: `self.device`, `buffer`, and `reqs` are valid.
        unsafe { (self.get_buf_mem_reqs)(self.device, buffer, &mut reqs) };

        let dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        let hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        let coh = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let hc = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

        let mem_idx = if host_visible {
            if self.info.is_uma {
                if prefer_cached {
                    self.find_mem_type(reqs.memory_type_bits, dl | hv | hc | coh, 0, reqs.size)
                        .or_else(|| {
                            self.find_mem_type(reqs.memory_type_bits, dl | hv | hc, 0, reqs.size)
                        })
                } else {
                    None
                }
                .or_else(|| self.find_mem_type(reqs.memory_type_bits, dl | hv | coh, 0, reqs.size))
                .or_else(|| self.find_mem_type(reqs.memory_type_bits, hv | coh, 0, reqs.size))
                .or_else(|| self.find_mem_type(reqs.memory_type_bits, hv, 0, reqs.size))
            } else {
                if prefer_cached {
                    self.find_mem_type(reqs.memory_type_bits, hv | hc | coh, dl, reqs.size)
                        .or_else(|| {
                            self.find_mem_type(reqs.memory_type_bits, hv | hc, dl, reqs.size)
                        })
                } else {
                    None
                }
                .or_else(|| self.find_mem_type(reqs.memory_type_bits, hv | coh, dl, reqs.size))
                .or_else(|| {
                    if prefer_cached {
                        self.find_mem_type(reqs.memory_type_bits, hv | hc | coh, 0, reqs.size)
                            .or_else(|| {
                                self.find_mem_type(reqs.memory_type_bits, hv | hc, 0, reqs.size)
                            })
                    } else {
                        None
                    }
                })
                .or_else(|| self.find_mem_type(reqs.memory_type_bits, hv | coh, 0, reqs.size))
                .or_else(|| self.find_mem_type(reqs.memory_type_bits, hv, 0, reqs.size))
            }
        } else if self.info.is_uma {
            if device_only {
                self.find_mem_type(reqs.memory_type_bits, dl, hv, reqs.size)
                    .or_else(|| {
                        self.find_mem_type(reqs.memory_type_bits, dl | hv | coh, 0, reqs.size)
                    })
                    .or_else(|| self.find_mem_type(reqs.memory_type_bits, dl, 0, reqs.size))
                    .or_else(|| self.find_mem_type(reqs.memory_type_bits, hv | coh, 0, reqs.size))
                    .or_else(|| self.find_mem_type(reqs.memory_type_bits, 0, 0, reqs.size))
            } else {
                self.find_mem_type(reqs.memory_type_bits, dl | hv | coh, 0, reqs.size)
                    .or_else(|| self.find_mem_type(reqs.memory_type_bits, dl, 0, reqs.size))
                    .or_else(|| self.find_mem_type(reqs.memory_type_bits, hv | coh, 0, reqs.size))
                    .or_else(|| self.find_mem_type(reqs.memory_type_bits, 0, 0, reqs.size))
            }
        } else {
            self.find_mem_type(reqs.memory_type_bits, dl, hv, reqs.size)
                .or_else(|| self.find_mem_type(reqs.memory_type_bits, dl, 0, reqs.size))
                .or_else(|| self.find_mem_type(reqs.memory_type_bits, 0, 0, reqs.size))
        };

        let Some(mem_idx) = mem_idx else {
            // SAFETY: `buffer` was just created and has no bound memory.
            unsafe { (self.destroy_buffer)(self.device, buffer, ptr::null()) };
            return Err(SirenError::out_of_memory(format!(
                "vulkan: no suitable memory type for buffer of size {size}"
            )));
        };

        let mai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: reqs.size,
            memory_type_index: mem_idx,
        };
        let mut memory: VkDeviceMemory = 0;
        // SAFETY: `self.device`, `mai`, and `memory` are valid.
        let rc = unsafe { (self.alloc_memory)(self.device, &mai, ptr::null(), &mut memory) };
        if rc != VK_SUCCESS {
            // SAFETY: `buffer` was created on this device and failed to get memory.
            unsafe { (self.destroy_buffer)(self.device, buffer, ptr::null()) };
            return Err(self.handle_vk_err(rc, &format!("vkAllocateMemory({})", reqs.size)));
        }

        // SAFETY: `buffer` and `memory` are valid handles from this device.
        let rc = unsafe { (self.bind_buf_mem)(self.device, buffer, memory, 0) };
        if rc != VK_SUCCESS {
            // SAFETY: Cleaning up freshly created handles after bind failure.
            unsafe {
                (self.free_memory)(self.device, memory, ptr::null());
                (self.destroy_buffer)(self.device, buffer, ptr::null());
            }
            return Err(self.handle_vk_err(rc, "vkBindBufferMemory"));
        }

        let props = self.mem_props.memory_types[mem_idx as usize].property_flags;
        let is_hv = (props & hv) != 0;
        let is_coherent = (props & coh) != 0;
        let is_cached = (props & hc) != 0;

        let mapped = if !device_only && (host_visible || (self.info.is_uma && is_hv)) {
            let mut p: *mut c_void = ptr::null_mut();
            // SAFETY: `memory` is host-visible and not currently mapped.
            let rc = unsafe { (self.map_memory)(self.device, memory, 0, VK_WHOLE_SIZE, 0, &mut p) };
            if rc != VK_SUCCESS || p.is_null() {
                // SAFETY: Cleaning up handles after map failure.
                unsafe {
                    (self.free_memory)(self.device, memory, ptr::null());
                    (self.destroy_buffer)(self.device, buffer, ptr::null());
                }
                if rc != VK_SUCCESS {
                    return Err(self.handle_vk_err(rc, "vkMapMemory"));
                }
                return Err(SirenError::hardware_failed(
                    "vulkan: vkMapMemory returned null pointer",
                ));
            }
            p.cast::<u8>()
        } else {
            ptr::null_mut()
        };

        self.record_alloc_bytes(reqs.size);
        self.profile.alloc_calls.fetch_add(1, Ordering::Relaxed);
        self.profile
            .alloc_bytes
            .fetch_add(reqs.size, Ordering::Relaxed);
        if profiling {
            self.profile
                .alloc_us
                .fetch_add(Self::elapsed_us(alloc_t0), Ordering::Relaxed);
        }

        Ok(VkBufferAlloc {
            buffer,
            memory,
            size,
            alloc_size: reqs.size,
            is_host_visible: is_hv,
            is_coherent,
            is_cached,
            mapped,
        })
    }

    /// Allocates a device-local buffer (also host-mapped on UMA when available).
    pub fn alloc_device_buffer(&self, size: usize) -> SirenResult<VkBufferAlloc> {
        self.alloc_buffer_with_mem_choice(size, false, false, false)
    }

    /// Allocates a GPU-only device-local buffer. On UMA, prefers pure `DEVICE_LOCAL`
    /// memory (excluding `HOST_VISIBLE`) and skips `vkMapMemory` to avoid CPU page-table
    /// overhead; falls back to `DL|HV|COH` if no pure `DEVICE_LOCAL` type exists.
    pub fn alloc_device_only_buffer(&self, size: usize) -> SirenResult<VkBufferAlloc> {
        self.alloc_buffer_with_mem_choice(size, false, false, true)
    }

    /// Allocates a host-visible staging buffer suitable for CPU upload or download.
    pub fn alloc_host_buffer(&self, size: usize) -> SirenResult<VkBufferAlloc> {
        self.alloc_buffer_with_mem_choice(size, true, true, false)
    }

    /// Allocates a persistent CPU-cached transfer buffer (`DL|HV|COH|HC` first on UMA).
    pub fn alloc_transfer_buffer(&self, size: usize) -> SirenResult<VkBufferAlloc> {
        self.alloc_buffer_with_mem_choice(size, true, true, false)
    }

    /// Flushes a host-written range to the device if memory is not `HOST_COHERENT`.
    pub fn flush_mapped(&self, buf: &VkBufferAlloc, offset: usize, len: usize) -> SirenResult<()> {
        self.check_not_lost()?;
        if buf.is_coherent || !buf.is_mapped() || len == 0 {
            return Ok(());
        }
        let atom = self.info.non_coherent_atom_size.max(1);
        let start = (offset as u64) & !(atom - 1);
        let raw_end = (offset as u64).saturating_add(len as u64);
        let end = raw_end
            .saturating_add(atom - 1)
            .checked_div(atom)
            .map_or(buf.alloc_size, |q| q.saturating_mul(atom))
            .min(buf.alloc_size);
        let range_size = if end >= buf.alloc_size {
            VK_WHOLE_SIZE
        } else {
            end.saturating_sub(start)
        };
        if range_size == 0 {
            return Ok(());
        }
        let range = VkMappedMemoryRange {
            s_type: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            p_next: ptr::null(),
            memory: buf.memory,
            offset: start,
            size: range_size,
        };
        // SAFETY: `buf.memory` is mapped and `range` respects `non_coherent_atom_size`.
        let rc = unsafe { (self.flush_mapped_mem)(self.device, 1, &range) };
        if rc != VK_SUCCESS {
            return Err(self.handle_vk_err(rc, "vkFlushMappedMemoryRanges"));
        }
        Ok(())
    }

    /// Invalidates a mapped range before CPU readback if memory is not `HOST_COHERENT`.
    pub fn invalidate_mapped(
        &self,
        buf: &VkBufferAlloc,
        offset: usize,
        len: usize,
    ) -> SirenResult<()> {
        self.check_not_lost()?;
        if buf.is_coherent || !buf.is_mapped() || len == 0 {
            return Ok(());
        }
        let atom = self.info.non_coherent_atom_size.max(1);
        let start = (offset as u64) & !(atom - 1);
        let raw_end = (offset as u64).saturating_add(len as u64);
        let end = raw_end
            .saturating_add(atom - 1)
            .checked_div(atom)
            .map_or(buf.alloc_size, |q| q.saturating_mul(atom))
            .min(buf.alloc_size);
        let range_size = if end >= buf.alloc_size {
            VK_WHOLE_SIZE
        } else {
            end.saturating_sub(start)
        };
        if range_size == 0 {
            return Ok(());
        }
        let range = VkMappedMemoryRange {
            s_type: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            p_next: ptr::null(),
            memory: buf.memory,
            offset: start,
            size: range_size,
        };
        // SAFETY: `buf.memory` is mapped and `range` respects `non_coherent_atom_size`.
        let rc = unsafe { (self.invalidate_mapped_mem)(self.device, 1, &range) };
        if rc != VK_SUCCESS {
            return Err(self.handle_vk_err(rc, "vkInvalidateMappedMemoryRanges"));
        }
        Ok(())
    }

    /// Overwrites an existing buffer in place with `data`, avoiding buffer allocation
    /// when `dst` is host-mapped (persistent transfer buffer on UMA or discrete GPUs).
    pub fn upload_into_buffer(&self, dst: &VkBufferAlloc, data: &[u8]) -> SirenResult<()> {
        self.check_not_lost()?;
        if data.is_empty() {
            return Ok(());
        }
        if data.len() > dst.size {
            return Err(SirenError::invalid_use(format!(
                "vulkan: upload length {} exceeds destination buffer size {}",
                data.len(),
                dst.size
            )));
        }
        let profiling = timing::is_enabled() || timing::is_op_enabled();
        let xfer_t0 = profiling.then(Instant::now);

        if dst.is_mapped() {
            // SAFETY: `dst.mapped` is valid for at least `data.len() <= dst.size` bytes.
            unsafe { ptr::copy_nonoverlapping(data.as_ptr(), dst.mapped, data.len()) };
            self.flush_mapped(dst, 0, data.len())?;
            self.profile.upload_calls.fetch_add(1, Ordering::Relaxed);
            self.profile
                .upload_bytes
                .fetch_add(data.len() as u64, Ordering::Relaxed);
            if profiling {
                self.profile
                    .upload_us
                    .fetch_add(Self::elapsed_us(xfer_t0), Ordering::Relaxed);
            }
            return Ok(());
        }

        let staging = self.alloc_host_buffer(data.len())?;
        // SAFETY: `staging.mapped` is valid for at least `data.len()` bytes.
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), staging.mapped, data.len()) };
        if let Err(err) = self.flush_mapped(&staging, 0, data.len()) {
            self.free_buffer(staging);
            return Err(err);
        }
        let copy_res = (|| -> SirenResult<()> {
            let mut batch = self.begin_batch()?;
            batch.copy_buffer(&staging, 0, dst, 0, data.len() as u64)?;
            batch.submit_and_wait()
        })();
        self.free_buffer(staging);
        copy_res?;
        self.profile.upload_calls.fetch_add(1, Ordering::Relaxed);
        self.profile
            .upload_bytes
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        if profiling {
            self.profile
                .upload_us
                .fetch_add(Self::elapsed_us(xfer_t0), Ordering::Relaxed);
        }
        Ok(())
    }

    /// Overwrites an existing buffer in place with an `f32` slice.
    pub fn upload_f32_into(&self, dst: &VkBufferAlloc, data: &[f32]) -> SirenResult<()> {
        let bytes_len = data
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                SirenError::out_of_memory("vulkan: upload_f32_into byte length overflow")
            })?;
        // SAFETY: `f32` has no padding or invalid bit patterns for `&[u8]`.
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), bytes_len) };
        self.upload_into_buffer(dst, bytes)
    }

    /// Uploads raw bytes into a newly allocated device buffer.
    pub fn upload_bytes(&self, data: &[u8]) -> SirenResult<VkBufferAlloc> {
        self.validate_alloc_size(data.len())?;
        let profiling = timing::is_enabled() || timing::is_op_enabled();
        let xfer_t0 = profiling.then(Instant::now);

        if self.info.is_uma {
            let buf = self.alloc_transfer_buffer(data.len())?;
            if buf.is_mapped() {
                // SAFETY: `buf.mapped` is valid for at least `buf.size == data.len()` bytes.
                unsafe { ptr::copy_nonoverlapping(data.as_ptr(), buf.mapped, data.len()) };
                self.flush_mapped(&buf, 0, data.len())?;
                self.profile.upload_calls.fetch_add(1, Ordering::Relaxed);
                self.profile
                    .upload_bytes
                    .fetch_add(data.len() as u64, Ordering::Relaxed);
                if profiling {
                    self.profile
                        .upload_us
                        .fetch_add(Self::elapsed_us(xfer_t0), Ordering::Relaxed);
                }
                return Ok(buf);
            }
            self.free_buffer(buf);
        }

        let staging = self.alloc_host_buffer(data.len())?;
        // SAFETY: `staging.mapped` is valid for at least `data.len()` bytes.
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), staging.mapped, data.len()) };
        if let Err(err) = self.flush_mapped(&staging, 0, data.len()) {
            self.free_buffer(staging);
            return Err(err);
        }

        let dev = match self.alloc_device_buffer(data.len()) {
            Ok(b) => b,
            Err(err) => {
                self.free_buffer(staging);
                return Err(err);
            }
        };

        let copy_res = (|| -> SirenResult<()> {
            let mut batch = self.begin_batch()?;
            batch.copy_buffer(&staging, 0, &dev, 0, data.len() as u64)?;
            batch.submit_and_wait()
        })();

        self.free_buffer(staging);
        if let Err(err) = copy_res {
            self.free_buffer(dev);
            return Err(err);
        }
        self.profile.upload_calls.fetch_add(1, Ordering::Relaxed);
        self.profile
            .upload_bytes
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        if profiling {
            self.profile
                .upload_us
                .fetch_add(Self::elapsed_us(xfer_t0), Ordering::Relaxed);
        }
        Ok(dev)
    }

    /// Uploads an `f32` slice into a newly allocated device buffer.
    pub fn upload_f32(&self, data: &[f32]) -> SirenResult<VkBufferAlloc> {
        let bytes_len = data
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| SirenError::out_of_memory("vulkan: upload_f32 byte length overflow"))?;
        // SAFETY: `f32` has no padding or invalid bit patterns for `&[u8]`.
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), bytes_len) };
        self.upload_bytes(bytes)
    }

    /// Downloads `len` bytes from a device buffer to host memory.
    pub fn download_bytes(&self, buf: &VkBufferAlloc, len: usize) -> SirenResult<Vec<u8>> {
        self.check_not_lost()?;
        if len == 0 {
            return Ok(Vec::new());
        }
        if len > buf.size {
            return Err(SirenError::invalid_use(format!(
                "vulkan: download length {len} exceeds buffer size {}",
                buf.size
            )));
        }
        let profiling = timing::is_enabled() || timing::is_op_enabled();
        let xfer_t0 = profiling.then(Instant::now);

        if buf.is_mapped() {
            self.invalidate_mapped(buf, 0, len)?;
            let mut out = vec![0u8; len];
            // SAFETY: `buf.mapped` is valid for at least `len <= buf.size` bytes.
            unsafe { ptr::copy_nonoverlapping(buf.mapped, out.as_mut_ptr(), len) };
            self.profile.download_calls.fetch_add(1, Ordering::Relaxed);
            self.profile
                .download_bytes
                .fetch_add(len as u64, Ordering::Relaxed);
            if profiling {
                self.profile
                    .download_us
                    .fetch_add(Self::elapsed_us(xfer_t0), Ordering::Relaxed);
            }
            return Ok(out);
        }

        let staging = self.alloc_host_buffer(len)?;
        let copy_res = (|| -> SirenResult<()> {
            let mut batch = self.begin_batch()?;
            batch.copy_buffer(buf, 0, &staging, 0, len as u64)?;
            batch.submit_and_wait()
        })();

        if let Err(err) = copy_res {
            self.free_buffer(staging);
            return Err(err);
        }

        if let Err(err) = self.invalidate_mapped(&staging, 0, len) {
            self.free_buffer(staging);
            return Err(err);
        }

        let mut out = vec![0u8; len];
        // SAFETY: `staging.mapped` is valid for at least `len` bytes.
        unsafe { ptr::copy_nonoverlapping(staging.mapped, out.as_mut_ptr(), len) };
        self.free_buffer(staging);
        self.profile.download_calls.fetch_add(1, Ordering::Relaxed);
        self.profile
            .download_bytes
            .fetch_add(len as u64, Ordering::Relaxed);
        if profiling {
            self.profile
                .download_us
                .fetch_add(Self::elapsed_us(xfer_t0), Ordering::Relaxed);
        }
        Ok(out)
    }

    /// Downloads `count` `f32` values from a device buffer to host memory.
    pub fn download_f32(&self, buf: &VkBufferAlloc, count: usize) -> SirenResult<Vec<f32>> {
        let bytes_len = count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| SirenError::invalid_use("vulkan: download_f32 byte length overflow"))?;
        let bytes = self.download_bytes(buf, bytes_len)?;
        let mut out = Vec::with_capacity(count);
        for chunk in bytes.as_chunks::<4>().0 {
            out.push(f32::from_ne_bytes(*chunk));
        }
        Ok(out)
    }

    /// Creates a uniform texel buffer view covering the full aligned extent of `buf`.
    pub fn create_buffer_view(
        &self,
        buf: &VkBufferAlloc,
        format: u32,
    ) -> SirenResult<VkBufferViewHandle> {
        self.check_not_lost()?;
        let aligned_range = validate_buffer_view_request(&self.info, buf.size, format)?;
        let bvci = VkBufferViewCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            buffer: buf.buffer,
            format,
            offset: 0,
            range: aligned_range,
        };
        let mut view: VkBufferView = 0;
        // SAFETY: `self.device`, `bvci`, and `view` are valid pointers; `buf.buffer` carries
        // `VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT`.
        let rc = unsafe { (self.create_buffer_view)(self.device, &bvci, ptr::null(), &mut view) };
        if rc != VK_SUCCESS {
            return Err(self.handle_vk_err(rc, "vkCreateBufferView"));
        }
        Ok(VkBufferViewHandle {
            view,
            format,
            range: aligned_range,
        })
    }

    /// Destroys a previously created [`VkBufferViewHandle`].
    pub fn destroy_buffer_view(&self, view: VkBufferViewHandle) {
        if view.view == 0 || !self.try_quiesce_in_flight(std::time::Duration::from_millis(50)) {
            return;
        }
        // SAFETY: Caller hands ownership back once; handle belongs to `self.device` and is idle.
        unsafe { (self.destroy_buffer_view)(self.device, view.view, ptr::null()) };
    }

    /// Frees a buffer allocation and its backing memory.
    pub fn free_buffer(&self, buf: VkBufferAlloc) {
        let profiling = timing::is_enabled() || timing::is_op_enabled();
        let free_t0 = profiling.then(Instant::now);
        if !self.try_quiesce_in_flight(std::time::Duration::from_millis(50)) {
            return;
        }
        let b = buf.alloc_size.min(usize::MAX as u64) as usize;
        // SAFETY: Caller hands ownership back once; handles belong to `self.device` and are idle.
        unsafe {
            if !buf.mapped.is_null() {
                (self.unmap_memory)(self.device, buf.memory);
            }
            if buf.buffer != 0 {
                (self.destroy_buffer)(self.device, buf.buffer, ptr::null());
            }
            if buf.memory != 0 {
                (self.free_memory)(self.device, buf.memory, ptr::null());
            }
        }
        self.live_buffer_bytes.fetch_sub(b, Ordering::Relaxed);
        self.profile.free_calls.fetch_add(1, Ordering::Relaxed);
        if profiling {
            self.profile
                .free_us
                .fetch_add(Self::elapsed_us(free_t0), Ordering::Relaxed);
        }
    }

    pub(crate) fn handle_vk_err(&self, rc: i32, op: &str) -> SirenError {
        if rc == crate::ffi::VK_ERROR_DEVICE_LOST {
            self.mark_device_lost();
        }
        vk_result_to_error(rc, op)
    }
}
