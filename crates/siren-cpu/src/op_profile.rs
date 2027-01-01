// SPDX-License-Identifier: MIT

//! Zero-overhead-when-disabled per-op timing helper for CPU kernels.
//!
//! Calls into [`siren_core::timing::record_op`] only when an op observer is
//! installed (`--op-timings` or `--op-summary`). Emits only static op names,
//! numeric tensor dimensions, and elapsed microseconds.

use std::time::Instant;

use siren_core::timing::{self, OpTimingRecord};

/// RAII scope guard that records elapsed microseconds on drop when op timing is enabled.
pub(crate) struct OpScope {
    start: Option<Instant>,
    op_name: &'static str,
    m: u32,
    n: u32,
    k: u32,
    kernel: u32,
    stride: u32,
    dilation: u32,
}

impl OpScope {
    #[inline]
    pub(crate) fn new(
        op_name: &'static str,
        m: usize,
        n: usize,
        k: usize,
        kernel: usize,
        stride: usize,
        dilation: usize,
    ) -> Self {
        let start = if timing::is_op_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        Self {
            start,
            op_name,
            m: m.min(u32::MAX as usize) as u32,
            n: n.min(u32::MAX as usize) as u32,
            k: k.min(u32::MAX as usize) as u32,
            kernel: kernel.min(u32::MAX as usize) as u32,
            stride: stride.min(u32::MAX as usize) as u32,
            dilation: dilation.min(u32::MAX as usize) as u32,
        }
    }
}

impl Drop for OpScope {
    #[inline]
    fn drop(&mut self) {
        if let Some(t0) = self.start {
            let elapsed_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
            let rec = OpTimingRecord {
                stage: "cpu",
                index: 0,
                op: 0,
                op_name: self.op_name,
                m: self.m,
                n: self.n,
                k: self.k,
                kernel: self.kernel,
                stride: self.stride,
                dilation: self.dilation,
                flags: 0,
                elapsed_us,
            };
            timing::record_op(&rec);
        }
    }
}

#[inline]
pub(crate) fn scope(op_name: &'static str, m: usize, n: usize, k: usize) -> OpScope {
    OpScope::new(op_name, m, n, k, 0, 0, 0)
}

#[inline]
pub(crate) fn scope_conv(
    op_name: &'static str,
    c_out: usize,
    c_in: usize,
    t_out: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
) -> OpScope {
    OpScope::new(op_name, c_out, c_in, t_out, kernel, stride, dilation)
}
