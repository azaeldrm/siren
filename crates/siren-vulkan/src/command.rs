// SPDX-License-Identifier: MIT
// Adapted from Aegon (MIT)

//! Command buffer batching, descriptor allocation, barriers, and fence waiting.

use std::ptr;
use std::sync::MutexGuard;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use siren_core::timing::{self, OpTimingRecord, TimelineSpan};
use siren_core::{SirenError, SirenResult};

use crate::buffer::{VkBufferAlloc, VkBufferViewHandle};
use crate::context::{VkContext, VkPipeline};
use crate::ffi::{
    VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
    VK_ERROR_DEVICE_LOST, VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUERY_RESULT_64_BIT, VK_QUERY_RESULT_WAIT_BIT,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, VK_SUCCESS, VK_TIMEOUT,
    VkBufferCopy, VkBufferView, VkCommandBufferBeginInfo, VkDescriptorBufferInfo, VkDescriptorSet,
    VkDescriptorSetAllocateInfo, VkMemoryBarrier, VkSubmitInfo, VkWriteDescriptorSet,
};

const FENCE_POLL_SLICE: Duration = Duration::from_millis(10);
const MAX_BINDINGS: usize = 8;

/// Descriptor binding passed to [`VkBatch::dispatch_ex`].
#[derive(Clone, Copy)]
pub enum VkDescriptorBinding<'a> {
    StorageBuffer(&'a VkBufferAlloc),
    UniformTexelBuffer(&'a VkBufferViewHandle),
}

/// Metadata describing a single recorded GPU command for op-level hardware timestamping.
#[derive(Clone, Copy, Debug)]
pub struct VkOpMeta {
    pub op: u32,
    pub op_name: &'static str,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub kernel: u32,
    pub stride: u32,
    pub dilation: u32,
    pub flags: u32,
}

impl Default for VkOpMeta {
    fn default() -> Self {
        Self {
            op: 0,
            op_name: "dispatch",
            m: 0,
            n: 0,
            k: 0,
            kernel: 0,
            stride: 0,
            dilation: 0,
            flags: 0,
        }
    }
}

struct OpQuerySpan {
    meta: VkOpMeta,
    index: usize,
    q_start: u32,
    q_end: u32,
}

/// Scoped command buffer recording batch holding `VkContext`'s submission lock.
pub struct VkBatch<'a> {
    ctx: &'a VkContext,
    _guard: MutexGuard<'a, ()>,
    active: bool,
    submitted: bool,
    stage_name: &'static str,
    profiling: bool,
    op_profiling: bool,
    record_start: Option<Instant>,
    use_queries: bool,
    batch_start_query: Option<u32>,
    next_query: u32,
    op_index: usize,
    op_spans: Vec<OpQuerySpan>,
}

impl<'a> VkBatch<'a> {
    pub(crate) fn begin_labeled(ctx: &'a VkContext, stage_name: &'static str) -> SirenResult<Self> {
        let op_profiling = timing::is_op_enabled();
        let profiling = timing::is_enabled() || op_profiling || timing::is_timeline_enabled();
        Self::begin_internal(ctx, stage_name, profiling, op_profiling)
    }

    pub(crate) fn begin_timed(ctx: &'a VkContext, stage_name: &'static str) -> SirenResult<Self> {
        Self::begin_internal(ctx, stage_name, true, false)
    }

    fn begin_internal(
        ctx: &'a VkContext,
        stage_name: &'static str,
        profiling: bool,
        op_profiling: bool,
    ) -> SirenResult<Self> {
        let guard = ctx
            .submit_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        ctx.check_not_lost()?;
        if ctx.submission_in_flight.load(Ordering::Acquire) {
            return Err(SirenError::hardware_failed(
                "vulkan: previous submission still in flight",
            ));
        }

        let record_start = profiling.then(Instant::now);

        // SAFETY: Submission lock is held, so `ctx.cmd_buf` is idle and exclusive.
        let rc = unsafe { (ctx.reset_cmd_buf)(ctx.cmd_buf, 0) };
        if rc != VK_SUCCESS {
            return Err(ctx.handle_vk_err(rc, "vkResetCommandBuffer"));
        }

        let begin = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        // SAFETY: `ctx.cmd_buf` is in initial state and `begin` is valid.
        let rc = unsafe { (ctx.begin_cmd_buf)(ctx.cmd_buf, &begin) };
        if rc != VK_SUCCESS {
            return Err(ctx.handle_vk_err(rc, "vkBeginCommandBuffer"));
        }

        let mut batch_start_query = None;
        let mut next_query = 0u32;
        let use_queries = profiling
            && ctx.query_pool != 0
            && ctx.query_pool_size >= 2
            && ctx.cmd_reset_query_pool.is_some()
            && ctx.cmd_write_timestamp.is_some()
            && ctx.get_query_pool_results.is_some();
        if use_queries
            && let (Some(reset_qp), Some(write_ts)) =
                (ctx.cmd_reset_query_pool, ctx.cmd_write_timestamp)
        {
            // SAFETY: Command buffer is recording under lock and query pool belongs to `ctx.device`.
            unsafe {
                reset_qp(ctx.cmd_buf, ctx.query_pool, 0, ctx.query_pool_size);
                write_ts(
                    ctx.cmd_buf,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    ctx.query_pool,
                    0,
                );
            }
            batch_start_query = Some(0);
            next_query = 1;
        }

        Ok(Self {
            ctx,
            _guard: guard,
            active: true,
            submitted: false,
            stage_name,
            profiling,
            op_profiling,
            record_start,
            use_queries,
            batch_start_query,
            next_query,
            op_index: 0,
            op_spans: Vec::new(),
        })
    }

    /// Updates the static stage label used for emitted per-op timing records.
    pub fn set_stage(&mut self, stage_name: &'static str) {
        self.stage_name = stage_name;
    }

    fn begin_op_query(&mut self) -> Option<u32> {
        if !self.use_queries || !self.op_profiling {
            return None;
        }
        // Reserve the final slot for `batch_end_query`.
        if self.next_query + 2 > self.ctx.query_pool_size - 1 {
            return None;
        }
        let write_ts = self.ctx.cmd_write_timestamp?;
        let q_start = self.next_query;
        let stage = if self.op_spans.is_empty() {
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
        } else {
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
        };
        // SAFETY: Recording is active and `q_start < query_pool_size`.
        unsafe {
            write_ts(self.ctx.cmd_buf, stage, self.ctx.query_pool, q_start);
        }
        self.next_query += 1;
        Some(q_start)
    }

    fn end_op_query(&mut self, q_start: Option<u32>, meta: VkOpMeta) {
        let index = self.op_index;
        self.op_index += 1;
        let Some(q_start) = q_start else {
            return;
        };
        let Some(write_ts) = self.ctx.cmd_write_timestamp else {
            return;
        };
        let q_end = self.next_query;
        // SAFETY: Recording is active and `q_end < query_pool_size` was checked in `begin_op_query`.
        unsafe {
            write_ts(
                self.ctx.cmd_buf,
                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                self.ctx.query_pool,
                q_end,
            );
        }
        self.next_query += 1;
        self.op_spans.push(OpQuerySpan {
            meta,
            index,
            q_start,
            q_end,
        });
    }

    /// Inserts a compute-to-compute memory barrier (`SHADER_WRITE -> SHADER_READ | SHADER_WRITE`).
    pub fn barrier_compute(&mut self) {
        self.ctx.profile.barriers.fetch_add(1, Ordering::Relaxed);
        let barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        // SAFETY: Recording is active under the submission lock.
        unsafe {
            (self.ctx.cmd_pipeline_barrier)(
                self.ctx.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    /// Inserts a transfer-write to compute-read/write memory barrier.
    pub fn barrier_transfer_to_compute(&mut self) {
        self.ctx.profile.barriers.fetch_add(1, Ordering::Relaxed);
        let barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        // SAFETY: Recording is active under the submission lock.
        unsafe {
            (self.ctx.cmd_pipeline_barrier)(
                self.ctx.cmd_buf,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    /// Inserts a compute-write to transfer-read memory barrier.
    pub fn barrier_compute_to_transfer(&mut self) {
        self.ctx.profile.barriers.fetch_add(1, Ordering::Relaxed);
        let barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
        };
        // SAFETY: Recording is active under the submission lock.
        unsafe {
            (self.ctx.cmd_pipeline_barrier)(
                self.ctx.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                &barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
    }

    /// Records a buffer-to-buffer copy command.
    pub fn copy_buffer(
        &mut self,
        src: &VkBufferAlloc,
        src_off: u64,
        dst: &VkBufferAlloc,
        dst_off: u64,
        size: u64,
    ) -> SirenResult<()> {
        if size == 0 {
            return Ok(());
        }
        let src_end = src_off
            .checked_add(size)
            .ok_or_else(|| SirenError::invalid_use("vulkan: copy source range overflow"))?;
        let dst_end = dst_off
            .checked_add(size)
            .ok_or_else(|| SirenError::invalid_use("vulkan: copy destination range overflow"))?;
        if src_end > src.size as u64 || dst_end > dst.size as u64 {
            return Err(SirenError::invalid_use(format!(
                "vulkan: copy range out of bounds (src_end={src_end}/{}, dst_end={dst_end}/{})",
                src.size, dst.size
            )));
        }
        let region = VkBufferCopy {
            src_offset: src_off,
            dst_offset: dst_off,
            size,
        };
        let q_start = self.begin_op_query();
        // SAFETY: Recording is active and source/destination buffer bounds were validated.
        unsafe {
            (self.ctx.cmd_copy_buffer)(self.ctx.cmd_buf, src.buffer, dst.buffer, 1, &region);
        }
        self.end_op_query(
            q_start,
            VkOpMeta {
                op: 20,
                op_name: "copy_buffer",
                m: size.min(u32::MAX as u64) as u32,
                ..VkOpMeta::default()
            },
        );
        self.ctx.profile.copies.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Records a 32-bit pattern fill command.
    pub fn fill_buffer(
        &mut self,
        dst: &VkBufferAlloc,
        dst_off: u64,
        size: u64,
        value: u32,
    ) -> SirenResult<()> {
        if size == 0 {
            return Ok(());
        }
        if !dst_off.is_multiple_of(4) || !size.is_multiple_of(4) {
            return Err(SirenError::invalid_use(
                "vulkan: fill_buffer offset and size must be 4-byte aligned",
            ));
        }
        let dst_end = dst_off
            .checked_add(size)
            .ok_or_else(|| SirenError::invalid_use("vulkan: fill range overflow"))?;
        if dst_end > dst.size as u64 {
            return Err(SirenError::invalid_use(
                "vulkan: fill range exceeds buffer size",
            ));
        }
        let q_start = self.begin_op_query();
        // SAFETY: Recording is active and alignment/bounds were validated.
        unsafe {
            (self.ctx.cmd_fill_buffer)(self.ctx.cmd_buf, dst.buffer, dst_off, size, value);
        }
        self.end_op_query(
            q_start,
            VkOpMeta {
                op: 21,
                op_name: "fill_buffer",
                m: size.min(u32::MAX as u64) as u32,
                ..VkOpMeta::default()
            },
        );
        self.ctx.profile.fills.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Allocates a descriptor set, binds storage buffers and push constants, and records `vkCmdDispatch`.
    pub fn dispatch(
        &mut self,
        pipe: &VkPipeline,
        buffers: &[&VkBufferAlloc],
        push_bytes: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> SirenResult<()> {
        self.dispatch_labeled(VkOpMeta::default(), pipe, buffers, push_bytes, gx, gy, gz)
    }

    /// Allocates a descriptor set, binds storage buffers and push constants, records `vkCmdDispatch`,
    /// and optionally brackets the dispatch with hardware timestamp queries.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_labeled(
        &mut self,
        meta: VkOpMeta,
        pipe: &VkPipeline,
        buffers: &[&VkBufferAlloc],
        push_bytes: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> SirenResult<()> {
        self.ctx.check_not_lost()?;
        if buffers.len() > MAX_BINDINGS {
            return Err(SirenError::invalid_use(format!(
                "vulkan: binding count {} exceeds MAX_BINDINGS ({MAX_BINDINGS})",
                buffers.len()
            )));
        }
        if buffers.len() != pipe.num_bindings as usize {
            return Err(SirenError::invalid_use(format!(
                "vulkan: expected {} storage buffer bindings, got {}",
                pipe.num_bindings,
                buffers.len()
            )));
        }
        if push_bytes.len() > pipe.push_bytes as usize {
            return Err(SirenError::invalid_use(format!(
                "vulkan: push constant size {} exceeds pipeline range {}",
                push_bytes.len(),
                pipe.push_bytes
            )));
        }
        let max_wg = self.ctx.info.max_compute_workgroup_count;
        if gx == 0 || gy == 0 || gz == 0 || gx > max_wg[0] || gy > max_wg[1] || gz > max_wg[2] {
            return Err(SirenError::invalid_use(format!(
                "vulkan: dispatch ({gx}, {gy}, {gz}) out of device range ({}, {}, {})",
                max_wg[0], max_wg[1], max_wg[2]
            )));
        }

        let dsai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: self.ctx.desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &pipe.dsl,
        };
        let mut set: VkDescriptorSet = 0;
        // SAFETY: Pool and descriptor set layout belong to `self.ctx.device` under lock.
        let rc = unsafe { (self.ctx.alloc_desc_sets)(self.ctx.device, &dsai, &mut set) };
        if rc != VK_SUCCESS {
            return Err(self.ctx.handle_vk_err(rc, "vkAllocateDescriptorSets"));
        }

        let mut buf_infos = [VkDescriptorBufferInfo {
            buffer: 0,
            offset: 0,
            range: 0,
        }; MAX_BINDINGS];
        for (idx, b) in buffers.iter().enumerate() {
            buf_infos[idx] = VkDescriptorBufferInfo {
                buffer: b.buffer,
                offset: 0,
                range: b.size as u64,
            };
        }
        let mut writes = [VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set: set,
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            p_image_info: ptr::null(),
            p_buffer_info: ptr::null(),
            p_texel_buffer_view: ptr::null(),
        }; MAX_BINDINGS];
        for (idx, w) in writes.iter_mut().enumerate().take(buffers.len()) {
            w.dst_binding = idx as u32;
            w.p_buffer_info = &buf_infos[idx];
        }

        let q_start = self.begin_op_query();
        // SAFETY: `writes` and `buf_infos` remain valid for the duration of the call.
        unsafe {
            (self.ctx.update_desc_sets)(
                self.ctx.device,
                buffers.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
            (self.ctx.cmd_bind_pipeline)(
                self.ctx.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe.pipeline,
            );
            (self.ctx.cmd_bind_desc_sets)(
                self.ctx.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe.layout,
                0,
                1,
                &set,
                0,
                ptr::null(),
            );
            if !push_bytes.is_empty() {
                (self.ctx.cmd_push_constants)(
                    self.ctx.cmd_buf,
                    pipe.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    push_bytes.len() as u32,
                    push_bytes.as_ptr().cast(),
                );
            }
            (self.ctx.cmd_dispatch)(self.ctx.cmd_buf, gx, gy, gz);
        }
        self.end_op_query(q_start, meta);
        self.ctx.profile.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Allocates a descriptor set, binds mixed storage/texel-buffer descriptors and push
    /// constants, and records `vkCmdDispatch` using fixed stack arrays (zero heap allocations).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_ex(
        &mut self,
        meta: VkOpMeta,
        pipe: &VkPipeline,
        bindings: &[VkDescriptorBinding<'_>],
        push_bytes: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> SirenResult<()> {
        self.ctx.check_not_lost()?;
        if bindings.len() > MAX_BINDINGS {
            return Err(SirenError::invalid_use(format!(
                "vulkan: binding count {} exceeds MAX_BINDINGS ({MAX_BINDINGS})",
                bindings.len()
            )));
        }
        if bindings.len() != pipe.num_bindings as usize {
            return Err(SirenError::invalid_use(format!(
                "vulkan: expected {} descriptor bindings, got {}",
                pipe.num_bindings,
                bindings.len()
            )));
        }
        if push_bytes.len() > pipe.push_bytes as usize {
            return Err(SirenError::invalid_use(format!(
                "vulkan: push constant size {} exceeds pipeline range {}",
                push_bytes.len(),
                pipe.push_bytes
            )));
        }
        let max_wg = self.ctx.info.max_compute_workgroup_count;
        if gx == 0 || gy == 0 || gz == 0 || gx > max_wg[0] || gy > max_wg[1] || gz > max_wg[2] {
            return Err(SirenError::invalid_use(format!(
                "vulkan: dispatch ({gx}, {gy}, {gz}) out of device range ({}, {}, {})",
                max_wg[0], max_wg[1], max_wg[2]
            )));
        }

        let dsai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: self.ctx.desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &pipe.dsl,
        };
        let mut set: VkDescriptorSet = 0;
        // SAFETY: Pool and descriptor set layout belong to `self.ctx.device` under lock.
        let rc = unsafe { (self.ctx.alloc_desc_sets)(self.ctx.device, &dsai, &mut set) };
        if rc != VK_SUCCESS {
            return Err(self.ctx.handle_vk_err(rc, "vkAllocateDescriptorSets"));
        }

        let mut buf_infos = [VkDescriptorBufferInfo {
            buffer: 0,
            offset: 0,
            range: 0,
        }; MAX_BINDINGS];
        let mut texel_views = [0u64 as VkBufferView; MAX_BINDINGS];
        let mut writes = [VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set: set,
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            p_image_info: ptr::null(),
            p_buffer_info: ptr::null(),
            p_texel_buffer_view: ptr::null(),
        }; MAX_BINDINGS];
        for (idx, binding) in bindings.iter().enumerate() {
            writes[idx].dst_binding = idx as u32;
            match binding {
                VkDescriptorBinding::StorageBuffer(b) => {
                    buf_infos[idx] = VkDescriptorBufferInfo {
                        buffer: b.buffer,
                        offset: 0,
                        range: b.size as u64,
                    };
                    writes[idx].descriptor_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    writes[idx].p_buffer_info = &buf_infos[idx];
                }
                VkDescriptorBinding::UniformTexelBuffer(v) => {
                    texel_views[idx] = v.view;
                    writes[idx].descriptor_type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
                    writes[idx].p_texel_buffer_view = &texel_views[idx];
                }
            }
        }

        let q_start = self.begin_op_query();
        // SAFETY: `writes`, `buf_infos`, and `texel_views` remain valid for the duration of the call.
        unsafe {
            (self.ctx.update_desc_sets)(
                self.ctx.device,
                bindings.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
            (self.ctx.cmd_bind_pipeline)(
                self.ctx.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe.pipeline,
            );
            (self.ctx.cmd_bind_desc_sets)(
                self.ctx.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe.layout,
                0,
                1,
                &set,
                0,
                ptr::null(),
            );
            if !push_bytes.is_empty() {
                (self.ctx.cmd_push_constants)(
                    self.ctx.cmd_buf,
                    pipe.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    push_bytes.len() as u32,
                    push_bytes.as_ptr().cast(),
                );
            }
            (self.ctx.cmd_dispatch)(self.ctx.cmd_buf, gx, gy, gz);
        }
        self.end_op_query(q_start, meta);
        self.ctx.profile.dispatches.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Ends the command buffer, submits it to the compute queue, waits on the fence, resolves
    /// hardware timestamps if enabled, and resets the descriptor pool.
    pub fn submit_and_wait(self) -> SirenResult<()> {
        let _ = self.submit_and_wait_timed()?;
        Ok(())
    }

    /// Same as [`submit_and_wait`](Self::submit_and_wait), returning the hardware-timestamped
    /// GPU batch duration in milliseconds when timestamp queries are enabled and available.
    pub fn submit_and_wait_timed(mut self) -> SirenResult<Option<f64>> {
        self.ctx.check_not_lost()?;

        let mut batch_end_query = None;
        if self.use_queries
            && self.batch_start_query.is_some()
            && self.next_query < self.ctx.query_pool_size
            && let Some(write_ts) = self.ctx.cmd_write_timestamp
        {
            let q_end = self.next_query;
            // SAFETY: Command buffer is recording under lock and `q_end < query_pool_size`.
            unsafe {
                write_ts(
                    self.ctx.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.ctx.query_pool,
                    q_end,
                );
            }
            batch_end_query = Some(q_end);
            self.next_query += 1;
        }

        // SAFETY: Recording is active under the submission lock.
        let rc = unsafe { (self.ctx.end_cmd_buf)(self.ctx.cmd_buf) };
        if self.profiling {
            let rec_us = VkContext::elapsed_us(self.record_start);
            self.ctx
                .profile
                .record_us
                .fetch_add(rec_us, Ordering::Relaxed);
        }
        if rc != VK_SUCCESS {
            return Err(self.ctx.handle_vk_err(rc, "vkEndCommandBuffer"));
        }

        // SAFETY: Fence is not signaled or in flight under the submission lock.
        let rc = unsafe { (self.ctx.reset_fences)(self.ctx.device, 1, &self.ctx.fence) };
        if rc != VK_SUCCESS {
            return Err(self.ctx.handle_vk_err(rc, "vkResetFences"));
        }

        let si = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &self.ctx.cmd_buf,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        let timeline_on = timing::is_timeline_enabled();
        let submit_tl_t0 = timeline_on.then(timing::timeline_now_ms);
        let submit_t0 = self.profiling.then(Instant::now);
        self.ctx.submission_in_flight.store(true, Ordering::Release);
        // SAFETY: `self.ctx.cmd_buf` is executable and `self.ctx.fence` is unsignaled.
        let rc = unsafe { (self.ctx.queue_submit)(self.ctx.queue, 1, &si, self.ctx.fence) };
        if self.profiling {
            self.ctx
                .profile
                .submit_us
                .fetch_add(VkContext::elapsed_us(submit_t0), Ordering::Relaxed);
        }
        if rc != VK_SUCCESS {
            self.ctx
                .submission_in_flight
                .store(false, Ordering::Release);
            return Err(self.ctx.handle_vk_err(rc, "vkQueueSubmit"));
        }
        self.ctx.profile.submits.fetch_add(1, Ordering::Relaxed);

        self.submitted = true;
        let wait_t0 = self.profiling.then(Instant::now);
        let wait_res = self.wait_fence();
        let submit_tl_t1 = submit_tl_t0.map(|_| timing::timeline_now_ms());
        if self.profiling {
            self.ctx
                .profile
                .wait_fence_us
                .fetch_add(VkContext::elapsed_us(wait_t0), Ordering::Relaxed);
        }
        let mut gpu_ms = None;
        if wait_res.is_ok() {
            if self.use_queries && self.next_query > 1 {
                gpu_ms = self.collect_timestamps(batch_end_query);
            }
            let reset_t0 = self.profiling.then(Instant::now);
            // SAFETY: Fence signaled, so all descriptor sets in `desc_pool` are idle.
            let _ = unsafe { (self.ctx.reset_desc_pool)(self.ctx.device, self.ctx.desc_pool, 0) };
            if self.profiling {
                self.ctx
                    .profile
                    .desc_reset_us
                    .fetch_add(VkContext::elapsed_us(reset_t0), Ordering::Relaxed);
            }
        }
        if let (Some(t0_ms), Some(t1_ms)) = (submit_tl_t0, submit_tl_t1) {
            timing::record_timeline(&TimelineSpan {
                label: self.stage_name,
                track: "gpu_submit",
                t0_ms,
                t1_ms,
                hw_ms: gpu_ms.unwrap_or(0.0),
                count: self.op_index,
            });
        }
        self.active = false;
        wait_res.map(|()| gpu_ms)
    }

    fn collect_timestamps(&self, batch_end_query: Option<u32>) -> Option<f64> {
        let get_qp = self.ctx.get_query_pool_results?;
        let count = self.next_query as usize;
        if count < 2 {
            return None;
        }
        let mut results = vec![0u64; count];
        let byte_len = count * std::mem::size_of::<u64>();
        // SAFETY: Fence has signaled, query pool has `count <= query_pool_size` written queries,
        // and `results` is sized for `count` `u64` entries with stride 8.
        let rc = unsafe {
            get_qp(
                self.ctx.device,
                self.ctx.query_pool,
                0,
                self.next_query,
                byte_len,
                results.as_mut_ptr().cast(),
                8,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            )
        };
        if rc != VK_SUCCESS {
            return None;
        }

        let valid_bits = self.ctx.info.timestamp_valid_bits;
        let mask = if valid_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << valid_bits) - 1
        };
        let ns_to_us = self.ctx.info.timestamp_period_ns / 1000.0;
        let delta_us = |q_start: u32, q_end: u32| -> f64 {
            let s = results[q_start as usize];
            let e = results[q_end as usize];
            let ticks = e.wrapping_sub(s) & mask;
            ticks as f64 * ns_to_us
        };

        let mut batch_ms = None;
        if let (Some(q0), Some(q1)) = (self.batch_start_query, batch_end_query) {
            let us = delta_us(q0, q1).max(0.0);
            self.ctx
                .profile
                .gpu_batch_us
                .fetch_add(us.round() as u64, Ordering::Relaxed);
            batch_ms = Some(us / 1000.0);
        }

        if self.op_profiling {
            for span in &self.op_spans {
                let elapsed_us = delta_us(span.q_start, span.q_end)
                    .round()
                    .clamp(0.0, u32::MAX as f64) as u32;
                timing::record_op(&OpTimingRecord {
                    stage: self.stage_name,
                    index: span.index,
                    op: span.meta.op,
                    op_name: span.meta.op_name,
                    m: span.meta.m,
                    n: span.meta.n,
                    k: span.meta.k,
                    kernel: span.meta.kernel,
                    stride: span.meta.stride,
                    dilation: span.meta.dilation,
                    flags: span.meta.flags,
                    elapsed_us,
                });
            }
        }
        batch_ms
    }

    fn wait_fence(&self) -> SirenResult<()> {
        let timeout = self.ctx.fence_timeout;
        let start = Instant::now();
        let abort = self.ctx.abort_signal.as_deref();

        loop {
            if let Some(signal) = abort
                && signal.is_aborted()
            {
                self.ctx.mark_device_lost();
                return Err(SirenError::cancelled());
            }

            let elapsed = start.elapsed();
            if elapsed >= timeout {
                self.ctx.mark_device_lost();
                return Err(SirenError::timeout(format!(
                    "vulkan: fence wait timed out after {} ms",
                    timeout.as_millis()
                )));
            }

            let remaining = timeout - elapsed;
            let slice = if abort.is_some() {
                remaining.min(FENCE_POLL_SLICE)
            } else {
                remaining
            };
            let slice_ns = slice.as_nanos().min(u64::MAX as u128) as u64;

            // SAFETY: `self.ctx.fence` is valid and submission lock is held.
            let rc = unsafe {
                (self.ctx.wait_for_fences)(self.ctx.device, 1, &self.ctx.fence, 1, slice_ns)
            };
            match rc {
                VK_SUCCESS => {
                    self.ctx
                        .submission_in_flight
                        .store(false, Ordering::Release);
                    return Ok(());
                }
                VK_TIMEOUT => continue,
                VK_ERROR_DEVICE_LOST => {
                    self.ctx
                        .submission_in_flight
                        .store(false, Ordering::Release);
                    self.ctx.mark_device_lost();
                    return Err(SirenError::hardware_failed(
                        "vulkan: device lost while waiting for fence",
                    ));
                }
                other => {
                    self.ctx.mark_device_lost();
                    return Err(self.ctx.handle_vk_err(other, "vkWaitForFences"));
                }
            }
        }
    }
}

impl Drop for VkBatch<'_> {
    fn drop(&mut self) {
        if self.active && !self.submitted && !self.ctx.is_device_lost() {
            // SAFETY: Batch was never submitted, so resetting pool and command buffer is safe.
            unsafe {
                let _ = (self.ctx.reset_desc_pool)(self.ctx.device, self.ctx.desc_pool, 0);
                let _ = (self.ctx.reset_cmd_buf)(self.ctx.cmd_buf, 0);
            }
        }
    }
}
