// SPDX-License-Identifier: MIT

//! Adreno-tuned direct Conv1d / ConvTranspose1d / GEMM benchmark and accuracy sweep.

use std::path::PathBuf;
use std::time::Instant;

use siren_core::SirenResult;
use siren_core::gguf::quant::{f16_to_f32, f32_to_f16};

use crate::buffer::{MAX_GPU_BUFFER_BYTES, VkBufferAlloc};
use crate::command::{VkDescriptorBinding, VkOpMeta};
use crate::context::{
    VkBindingKind, VkConfig, VkContext, VkDeviceInfo, VkPipelineSpec, VkQueuePriorityMode,
};
use crate::ffi::{VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT};
use crate::ops::{
    Conv1dGemmArgs, GEMM_FLAG_BIAS, GemmArgs, MAX_SCRATCH_CHUNK_BYTES, VkComputePipelines,
    WeightSlabBuilder,
};
use crate::shaders::{
    SPV_CONV1D_DIRECT_SSBO, SPV_CONV1D_DIRECT_TEXEL, SPV_CONVT1D_DIRECT_SSBO, SPV_GEMM_F16_V2_SSBO,
    SPV_GEMM_F16_V2_TEXEL,
};

const F32_ACC_MAX_ABS_TOL: f64 = 2e-2;
const F16_ACC_MAX_ABS_TOL: f64 = 5e-2;
const MIN_PEARSON_R: f64 = 0.9999;

const SSBO_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];

const TEXEL_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];

/// Configuration for [`run_gpu_bench`].
#[derive(Clone, Debug)]
pub struct GpuBenchConfig {
    pub pipeline_cache_dir: Option<PathBuf>,
    pub prefer_fp16: bool,
    pub low_priority: bool,
    pub priority_mode: Option<VkQueuePriorityMode>,
    pub quick: bool,
}

impl Default for GpuBenchConfig {
    fn default() -> Self {
        Self {
            pipeline_cache_dir: None,
            prefer_fp16: true,
            low_priority: true,
            priority_mode: None,
            quick: false,
        }
    }
}

/// One measured benchmark row emitted by [`run_gpu_bench`].
#[derive(Clone, Debug)]
pub struct GpuBenchRow {
    pub case: &'static str,
    pub shape: &'static str,
    pub kernel: &'static str,
    pub tile: &'static str,
    pub act: &'static str,
    pub acc: &'static str,
    pub sg_req: Option<u32>,
    pub sg_active: Option<u32>,
    pub sg_note: &'static str,
    pub iters: u32,
    pub gmac_per_iter: f64,
    pub hw_gpu_ms: Option<f64>,
    pub wall_ms: f64,
    pub gmac_per_s: f64,
    pub eff_gb_per_s: f64,
    pub max_abs_err: f64,
    pub pearson_r: f64,
    pub pass: bool,
    pub skipped: bool,
    pub detail: String,
}

/// Summary report returned by [`run_gpu_bench`].
#[derive(Clone, Debug)]
pub struct GpuBenchReport {
    pub info: VkDeviceInfo,
    pub rows: Vec<GpuBenchRow>,
    pub peak_buffer_bytes: usize,
    pub live_buffer_bytes: usize,
    pub all_passed: bool,
}

#[derive(Clone, Copy)]
struct Conv1dShape {
    name: &'static str,
    t_in: usize,
    t_out: usize,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
}

impl Conv1dShape {
    fn gmac(&self) -> f64 {
        (self.t_out as f64) * (self.c_out as f64) * (self.c_in as f64) * (self.kernel as f64) / 1e9
    }

    fn traffic_bytes(&self, act_f16: bool) -> f64 {
        let act_b = if act_f16 { 2.0 } else { 4.0 };
        let w = (self.kernel * self.c_out * self.c_in) as f64 * 2.0;
        let x = (self.t_in * self.c_in) as f64 * act_b;
        let y = (self.t_out * self.c_out) as f64 * act_b;
        w + x + y
    }
}

#[derive(Clone, Copy)]
struct ConvT1dShape {
    name: &'static str,
    t_in: usize,
    t_out: usize,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
}

impl ConvT1dShape {
    fn gmac(&self) -> f64 {
        (self.t_in as f64) * (self.c_in as f64) * (self.c_out as f64) * (self.kernel as f64) / 1e9
    }

    fn traffic_bytes(&self, act_f16: bool) -> f64 {
        let act_b = if act_f16 { 2.0 } else { 4.0 };
        let w = (self.kernel * self.c_out * self.c_in) as f64 * 2.0;
        let x = (self.t_in * self.c_in) as f64 * act_b;
        let y = (self.t_out * self.c_out) as f64 * act_b;
        w + x + y
    }
}

#[derive(Clone, Copy)]
struct GemmShape {
    name: &'static str,
    m: usize,
    n: usize,
    k: usize,
    iters: u32,
}

impl GemmShape {
    fn gmac_per_iter(&self) -> f64 {
        (self.m as f64) * (self.n as f64) * (self.k as f64) / 1e9
    }

    fn traffic_bytes_per_iter(&self, act_f16: bool) -> f64 {
        let act_b = if act_f16 { 2.0 } else { 4.0 };
        let w = (self.n * self.k) as f64 * 2.0;
        let x = (self.m * self.k) as f64 * act_b;
        let y = (self.m * self.n) as f64 * act_b;
        w + x + y
    }
}

#[derive(Clone, Copy)]
struct VariantSpec {
    label: &'static str,
    tile: &'static str,
    tile_co: u32,
    acc_fp16: bool,
    act_fp16: bool,
    wg_x: u32,
    wg_y: u32,
    req_sg: Option<u32>,
    texel: bool,
}

const C128_K11_D1: Conv1dShape = Conv1dShape {
    name: "c128_k11_d1",
    t_in: 44161,
    t_out: 44161,
    c_in: 128,
    c_out: 128,
    kernel: 11,
    stride: 1,
    padding: 5,
    dilation: 1,
};

const C128_K11_D5: Conv1dShape = Conv1dShape {
    name: "c128_k11_d5",
    t_in: 44161,
    t_out: 44161,
    c_in: 128,
    c_out: 128,
    kernel: 11,
    stride: 1,
    padding: 25,
    dilation: 5,
};

const C256_K7_D3: Conv1dShape = Conv1dShape {
    name: "c256_k7_d3",
    t_in: 22140,
    t_out: 22140,
    c_in: 256,
    c_out: 256,
    kernel: 7,
    stride: 1,
    padding: 9,
    dilation: 3,
};

const C128_K3_D1: Conv1dShape = Conv1dShape {
    name: "c128_k3_d1",
    t_in: 44161,
    t_out: 44161,
    c_in: 128,
    c_out: 128,
    kernel: 3,
    stride: 1,
    padding: 1,
    dilation: 1,
};

const CONVT_256_128_K12_S6: ConvT1dShape = ConvT1dShape {
    name: "convt_256_128_k12_s6",
    t_in: 7360,
    t_out: 44160,
    c_in: 256,
    c_out: 128,
    kernel: 12,
    stride: 6,
    padding: 3,
};

const GEMM_144_768_768: GemmShape = GemmShape {
    name: "gemm_144_768_768",
    m: 144,
    n: 768,
    k: 768,
    iters: 16,
};

const GEMM_144_2048_768: GemmShape = GemmShape {
    name: "gemm_144_2048_768",
    m: 144,
    n: 2048,
    k: 768,
    iters: 8,
};

const CONV1D_SWEEP_VARIANTS: &[VariantSpec] = &[
    VariantSpec {
        label: "ssbo_t4x4_f32act_f32acc_sg64",
        tile: "4x4",
        tile_co: 1,
        acc_fp16: false,
        act_fp16: false,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
    VariantSpec {
        label: "ssbo_t4x8_f32act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: false,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
    VariantSpec {
        label: "ssbo_t4x4_f16act_f32acc_sg64",
        tile: "4x4",
        tile_co: 1,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
    VariantSpec {
        label: "ssbo_t4x8_f16act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
    VariantSpec {
        label: "ssbo_t4x8_f16act_f32acc_sg128",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 8,
        req_sg: Some(128),
        texel: false,
    },
    VariantSpec {
        label: "ssbo_t4x8_f16act_f16acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: true,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
    VariantSpec {
        label: "texel_t4x4_f16act_f32acc_sg64",
        tile: "4x4",
        tile_co: 1,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: true,
    },
    VariantSpec {
        label: "texel_t4x8_f16act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: true,
    },
    VariantSpec {
        label: "texel_t4x8_f16act_f32acc_sg128",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 8,
        req_sg: Some(128),
        texel: true,
    },
    VariantSpec {
        label: "texel_t4x8_f32act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: false,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: true,
    },
    VariantSpec {
        label: "texel_t4x8_f16act_f16acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: true,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: true,
    },
    VariantSpec {
        label: "texel_t4x8_f16act_f32acc_sgdef",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: None,
        texel: true,
    },
];

const HOT_CONV_VARIANTS: &[VariantSpec] = &[
    VariantSpec {
        label: "ssbo_t4x8_f16act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
    VariantSpec {
        label: "ssbo_t4x8_f32act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: false,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
    VariantSpec {
        label: "texel_t4x8_f16act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: true,
    },
    VariantSpec {
        label: "texel_t4x8_f32act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: false,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: true,
    },
];

const CONVT_VARIANTS: &[VariantSpec] = &[
    VariantSpec {
        label: "ssbo_t4x8_f16act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
    VariantSpec {
        label: "ssbo_t4x8_f32act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: false,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
];

const GEMM_768_VARIANTS: &[VariantSpec] = &[
    VariantSpec {
        label: "ssbo_t4x8_f32act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: false,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
    VariantSpec {
        label: "ssbo_t4x8_f16act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
    VariantSpec {
        label: "ssbo_t4x8_f16act_f16acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: true,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
    VariantSpec {
        label: "ssbo_t4x8_f16act_f32acc_sg128",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 8,
        req_sg: Some(128),
        texel: false,
    },
    VariantSpec {
        label: "texel_t4x8_f32act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: false,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: true,
    },
    VariantSpec {
        label: "texel_t4x8_f16act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: true,
    },
    VariantSpec {
        label: "texel_t4x8_f16act_f16acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: true,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: true,
    },
    VariantSpec {
        label: "texel_t4x8_f16act_f32acc_sg128",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 8,
        req_sg: Some(128),
        texel: true,
    },
];

const GEMM_2048_VARIANTS: &[VariantSpec] = &[
    VariantSpec {
        label: "ssbo_t4x8_f32act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: false,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
    VariantSpec {
        label: "ssbo_t4x8_f16act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: false,
    },
    VariantSpec {
        label: "texel_t4x8_f32act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: false,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: true,
    },
    VariantSpec {
        label: "texel_t4x8_f16act_f32acc_sg64",
        tile: "4x8",
        tile_co: 2,
        acc_fp16: false,
        act_fp16: true,
        wg_x: 16,
        wg_y: 4,
        req_sg: Some(64),
        texel: true,
    },
];

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        let u = (bits as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

#[derive(Clone, Copy)]
struct Metrics {
    finite: bool,
    max_abs_err: f64,
    pearson_r: f64,
}

fn compare_vectors(got: &[f32], expected: &[f32]) -> Metrics {
    if got.len() != expected.len() || got.is_empty() {
        return Metrics {
            finite: false,
            max_abs_err: f64::INFINITY,
            pearson_r: 0.0,
        };
    }

    let mut max_abs = 0.0f64;
    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;
    for (&x, &y) in got.iter().zip(expected.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Metrics {
                finite: false,
                max_abs_err: f64::INFINITY,
                pearson_r: 0.0,
            };
        }
        let d = ((x as f64) - (y as f64)).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_a += x as f64;
        sum_b += y as f64;
    }

    let n = got.len() as f64;
    let mean_a = sum_a / n;
    let mean_b = sum_b / n;
    let mut num = 0.0f64;
    let mut da2 = 0.0f64;
    let mut db2 = 0.0f64;
    for (&x, &y) in got.iter().zip(expected.iter()) {
        let da = x as f64 - mean_a;
        let db = y as f64 - mean_b;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }
    let denom = (da2 * db2).sqrt();
    let r = if denom == 0.0 { 1.0 } else { num / denom };
    Metrics {
        finite: true,
        max_abs_err: max_abs,
        pearson_r: r,
    }
}

fn median(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len().is_multiple_of(2) && !vals.is_empty() {
        0.5 * (vals[mid - 1] + vals[mid])
    } else {
        vals[mid]
    }
}

fn sample_positions(len: usize) -> Vec<usize> {
    if len <= 64 {
        return (0..len).collect();
    }
    let mut out = Vec::with_capacity(64);
    for t in 0..16 {
        out.push(t);
    }
    let mid_start = 16usize;
    let mid_end = len - 16;
    let span = mid_end - mid_start;
    for i in 0..32 {
        out.push(mid_start + (i * span) / 32);
    }
    for t in (len - 16)..len {
        out.push(t);
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn f32_slice_to_f16_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

fn f16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.as_chunks::<2>().0 {
        out.push(f16_to_f32(u16::from_le_bytes(*chunk)));
    }
    out
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_ne_bytes(*chunk));
    }
    out
}

fn ct_to_tc(src_ct: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; t * c];
    for ch in 0..c {
        let base = ch * t;
        for pos in 0..t {
            dst[pos * c + ch] = src_ct[base + pos];
        }
    }
    dst
}

/// Packs Conv1d weight `[C_out, C_in, K]` (F32) into `[K, C_out/4, C_in/4, 4]` of `f16vec4`.
pub fn pack_conv1d_direct_f16(w_f32: &[f32], c_out: usize, c_in: usize, kernel: usize) -> Vec<u8> {
    assert_eq!(c_out % 4, 0);
    assert_eq!(c_in % 4, 0);
    let co4_cnt = c_out / 4;
    let ci4_cnt = c_in / 4;
    let mut out = Vec::with_capacity(kernel * co4_cnt * ci4_cnt * 4 * 8);
    for k in 0..kernel {
        for co4 in 0..co4_cnt {
            for ci4 in 0..ci4_cnt {
                for r in 0..4 {
                    let ci = ci4 * 4 + r;
                    for lane in 0..4 {
                        let co = co4 * 4 + lane;
                        let val = w_f32[(co * c_in + ci) * kernel + k];
                        out.extend_from_slice(&f32_to_f16(val).to_le_bytes());
                    }
                }
            }
        }
    }
    out
}

/// Packs ConvTranspose1d weight `[C_in, C_out, K]` (F32) into `[K, C_out/4, C_in/4, 4]` of `f16vec4`.
pub fn pack_convt1d_direct_f16(w_f32: &[f32], c_in: usize, c_out: usize, kernel: usize) -> Vec<u8> {
    assert_eq!(c_out % 4, 0);
    assert_eq!(c_in % 4, 0);
    let co4_cnt = c_out / 4;
    let ci4_cnt = c_in / 4;
    let mut out = Vec::with_capacity(kernel * co4_cnt * ci4_cnt * 4 * 8);
    for k in 0..kernel {
        for co4 in 0..co4_cnt {
            for ci4 in 0..ci4_cnt {
                for r in 0..4 {
                    let ci = ci4 * 4 + r;
                    for lane in 0..4 {
                        let co = co4 * 4 + lane;
                        let val = w_f32[(ci * c_out + co) * kernel + k];
                        out.extend_from_slice(&f32_to_f16(val).to_le_bytes());
                    }
                }
            }
        }
    }
    out
}

/// Packs GEMM weight `[N, K]` (F32) into `[N/4, K/4, 4]` of `f16vec4`.
pub fn pack_gemm_v2_f16(w_f32: &[f32], n: usize, k: usize) -> Vec<u8> {
    assert_eq!(n % 4, 0);
    assert_eq!(k % 4, 0);
    let n4_cnt = n / 4;
    let k4_cnt = k / 4;
    let mut out = Vec::with_capacity(n4_cnt * k4_cnt * 4 * 8);
    for n4 in 0..n4_cnt {
        for k4 in 0..k4_cnt {
            for r in 0..4 {
                let kk = k4 * 4 + r;
                for lane in 0..4 {
                    let nn = n4 * 4 + lane;
                    let val = w_f32[nn * k + kk];
                    out.extend_from_slice(&f32_to_f16(val).to_le_bytes());
                }
            }
        }
    }
    out
}

fn ref_conv1d_samples(
    x_tc: &[f32],
    w: &[f32],
    bias: &[f32],
    s: Conv1dShape,
    positions: &[usize],
) -> Vec<f32> {
    let mut out = vec![0.0f32; positions.len() * s.c_out];
    for (pi, &t_out) in positions.iter().enumerate() {
        for co in 0..s.c_out {
            let mut acc = bias[co];
            for k in 0..s.kernel {
                let t_in = (t_out * s.stride + k * s.dilation) as isize - s.padding as isize;
                if t_in < 0 || t_in >= s.t_in as isize {
                    continue;
                }
                let x_row = &x_tc[t_in as usize * s.c_in..(t_in as usize + 1) * s.c_in];
                for (ci, &xv) in x_row.iter().enumerate() {
                    acc += xv * w[(co * s.c_in + ci) * s.kernel + k];
                }
            }
            out[pi * s.c_out + co] = acc;
        }
    }
    out
}

fn ref_convt1d_samples(
    x_tc: &[f32],
    w: &[f32],
    bias: &[f32],
    s: ConvT1dShape,
    positions: &[usize],
) -> Vec<f32> {
    let mut out = vec![0.0f32; positions.len() * s.c_out];
    for (pi, &t_out) in positions.iter().enumerate() {
        let sum = t_out + s.padding;
        let phase = sum % s.stride;
        for co in 0..s.c_out {
            let mut acc = bias[co];
            let mut k = phase;
            while k < s.kernel {
                if sum >= k {
                    let ti = (sum - k) / s.stride;
                    if ti < s.t_in {
                        let x_row = &x_tc[ti * s.c_in..(ti + 1) * s.c_in];
                        for (ci, &xv) in x_row.iter().enumerate() {
                            acc += xv * w[(ci * s.c_out + co) * s.kernel + k];
                        }
                    }
                }
                k += s.stride;
            }
            out[pi * s.c_out + co] = acc;
        }
    }
    out
}

fn ref_gemm_samples(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    s: GemmShape,
    positions: &[usize],
) -> Vec<f32> {
    let mut out = vec![0.0f32; positions.len() * s.n];
    for (pi, &row) in positions.iter().enumerate() {
        let x_row = &x[row * s.k..(row + 1) * s.k];
        for col in 0..s.n {
            let w_row = &w[col * s.k..(col + 1) * s.k];
            let mut acc = bias[col];
            for (&xv, &wv) in x_row.iter().zip(w_row.iter()) {
                acc += xv * wv;
            }
            out[pi * s.n + col] = acc;
        }
    }
    out
}

fn resolve_sg(ctx: &VkContext, req_sg: Option<u32>) -> (Option<u32>, Option<u32>, &'static str) {
    match req_sg {
        Some(sg) if ctx.can_require_subgroup_size(sg) => (Some(sg), Some(sg), "enforced"),
        Some(_) => {
            let active = (ctx.info.subgroup_size > 0).then_some(ctx.info.subgroup_size);
            (None, active, "fallback_default")
        }
        None => {
            let active = (ctx.info.subgroup_size > 0).then_some(ctx.info.subgroup_size);
            (None, active, "default")
        }
    }
}

fn spec_slice_for(v: &VariantSpec) -> &'static [(u32, u32)] {
    match (v.tile_co, v.acc_fp16, v.act_fp16, v.wg_x, v.wg_y) {
        (1, false, false, 16, 4) => &[(0, 1), (1, 0), (2, 0), (3, 16), (4, 4)],
        (2, false, false, 16, 4) => &[(0, 2), (1, 0), (2, 0), (3, 16), (4, 4)],
        (1, false, true, 16, 4) => &[(0, 1), (1, 0), (2, 1), (3, 16), (4, 4)],
        (2, false, true, 16, 4) => &[(0, 2), (1, 0), (2, 1), (3, 16), (4, 4)],
        (2, false, true, 16, 8) => &[(0, 2), (1, 0), (2, 1), (3, 16), (4, 8)],
        (2, true, true, 16, 4) => &[(0, 2), (1, 1), (2, 1), (3, 16), (4, 4)],
        _ => panic!(
            "unsupported bench specialization: tile_co={} acc_fp16={} act_fp16={} wg={}x{}",
            v.tile_co, v.acc_fp16, v.act_fp16, v.wg_x, v.wg_y
        ),
    }
}

fn create_variant_pipe(
    ctx: &VkContext,
    spv: &'static [u8],
    bindings: &'static [VkBindingKind],
    push_bytes: u32,
    v: &VariantSpec,
    effective_sg: Option<u32>,
) -> SirenResult<crate::context::VkPipeline> {
    ctx.create_compute_pipeline_ex(&VkPipelineSpec {
        spv,
        bindings,
        push_bytes,
        required_subgroup_size: effective_sg,
        spec_u32: spec_slice_for(v),
    })
}

fn time_dispatch<F>(
    ctx: &VkContext,
    repeats: usize,
    mut record: F,
) -> SirenResult<(Option<f64>, f64)>
where
    F: FnMut(&mut crate::command::VkBatch<'_>) -> SirenResult<()>,
{
    // 1 untimed warmup submit.
    {
        let mut batch = ctx.begin_batch_timed("gpu_bench_warmup")?;
        batch.barrier_transfer_to_compute();
        record(&mut batch)?;
        batch.barrier_compute_to_transfer();
        let _ = batch.submit_and_wait_timed()?;
    }

    let mut hw_times = Vec::with_capacity(repeats);
    let mut wall_times = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let t0 = Instant::now();
        let mut batch = ctx.begin_batch_timed("gpu_bench")?;
        batch.barrier_transfer_to_compute();
        record(&mut batch)?;
        batch.barrier_compute_to_transfer();
        let gpu_ms = batch.submit_and_wait_timed()?;
        wall_times.push(t0.elapsed().as_secs_f64() * 1000.0);
        if let Some(ms) = gpu_ms {
            hw_times.push(ms);
        }
    }
    let med_wall = median(wall_times);
    let med_hw = if hw_times.is_empty() {
        None
    } else {
        Some(median(hw_times))
    };
    Ok((med_hw, med_wall))
}

fn build_row(
    case: &'static str,
    shape: &'static str,
    kernel: &'static str,
    tile: &'static str,
    act: &'static str,
    acc: &'static str,
    sg_req: Option<u32>,
    sg_active: Option<u32>,
    sg_note: &'static str,
    iters: u32,
    gmac_per_iter: f64,
    traffic_bytes_per_iter: f64,
    hw_gpu_ms: Option<f64>,
    wall_ms: f64,
    metrics: Metrics,
    acc_fp16: bool,
) -> GpuBenchRow {
    let eff_ms = hw_gpu_ms.unwrap_or(wall_ms).max(1e-6);
    let total_gmac = gmac_per_iter * iters as f64;
    let total_bytes = traffic_bytes_per_iter * iters as f64;
    let gmac_per_s = total_gmac / (eff_ms / 1000.0);
    let eff_gb_per_s = total_bytes / (eff_ms * 1e6);
    let tol = if acc_fp16 {
        F16_ACC_MAX_ABS_TOL
    } else {
        F32_ACC_MAX_ABS_TOL
    };
    let pass = metrics.finite && metrics.max_abs_err <= tol && metrics.pearson_r >= MIN_PEARSON_R;
    let detail = if pass {
        "ok".to_string()
    } else if !metrics.finite {
        "non-finite output".to_string()
    } else {
        format!(
            "tol exceeded (max_abs_err={:.3e} <= {tol:.3e}, pearson_r={:.6} >= {MIN_PEARSON_R})",
            metrics.max_abs_err, metrics.pearson_r
        )
    };
    GpuBenchRow {
        case,
        shape,
        kernel,
        tile,
        act,
        acc,
        sg_req,
        sg_active,
        sg_note,
        iters,
        gmac_per_iter,
        hw_gpu_ms,
        wall_ms,
        gmac_per_s,
        eff_gb_per_s,
        max_abs_err: metrics.max_abs_err,
        pearson_r: metrics.pearson_r,
        pass,
        skipped: false,
        detail,
    }
}

fn skipped_row(
    case: &'static str,
    shape: &'static str,
    kernel: &'static str,
    v: &VariantSpec,
    reason: String,
) -> GpuBenchRow {
    GpuBenchRow {
        case,
        shape,
        kernel,
        tile: v.tile,
        act: if v.act_fp16 { "f16" } else { "f32" },
        acc: if v.acc_fp16 { "f16" } else { "f32" },
        sg_req: v.req_sg,
        sg_active: None,
        sg_note: "skipped",
        iters: 1,
        gmac_per_iter: 0.0,
        hw_gpu_ms: None,
        wall_ms: 0.0,
        gmac_per_s: 0.0,
        eff_gb_per_s: 0.0,
        max_abs_err: 0.0,
        pearson_r: 0.0,
        pass: true,
        skipped: true,
        detail: reason,
    }
}

fn sample_tc_output(
    ctx: &VkContext,
    y_buf: &VkBufferAlloc,
    c_out: usize,
    positions: &[usize],
    act_fp16: bool,
) -> SirenResult<Vec<f32>> {
    let raw = if act_fp16 {
        f16_bytes_to_f32(&ctx.download_bytes(y_buf, y_buf.size)?)
    } else {
        bytes_to_f32(&ctx.download_bytes(y_buf, y_buf.size)?)
    };
    let mut out = Vec::with_capacity(positions.len() * c_out);
    for &t in positions {
        out.extend_from_slice(&raw[t * c_out..(t + 1) * c_out]);
    }
    Ok(out)
}

fn sample_ct_output(
    ctx: &VkContext,
    y_ct_buf: &VkBufferAlloc,
    c_out: usize,
    t_out: usize,
    positions: &[usize],
) -> SirenResult<Vec<f32>> {
    let raw = ctx.download_f32(y_ct_buf, c_out * t_out)?;
    let mut out = Vec::with_capacity(positions.len() * c_out);
    for &t in positions {
        for co in 0..c_out {
            out.push(raw[co * t_out + t]);
        }
    }
    Ok(out)
}

struct BufGuard<'a> {
    ctx: &'a VkContext,
    buf: Option<VkBufferAlloc>,
}

impl<'a> BufGuard<'a> {
    fn new(ctx: &'a VkContext, buf: VkBufferAlloc) -> Self {
        Self {
            ctx,
            buf: Some(buf),
        }
    }

    fn get(&self) -> &VkBufferAlloc {
        self.buf.as_ref().expect("buffer guard active")
    }
}

impl Drop for BufGuard<'_> {
    fn drop(&mut self) {
        if let Some(b) = self.buf.take() {
            self.ctx.free_buffer(b);
        }
    }
}

struct ViewGuard<'a> {
    ctx: &'a VkContext,
    view: Option<crate::buffer::VkBufferViewHandle>,
}

impl<'a> ViewGuard<'a> {
    fn new(ctx: &'a VkContext, view: crate::buffer::VkBufferViewHandle) -> Self {
        Self {
            ctx,
            view: Some(view),
        }
    }

    fn get(&self) -> &crate::buffer::VkBufferViewHandle {
        self.view.as_ref().expect("view guard active")
    }
}

impl Drop for ViewGuard<'_> {
    fn drop(&mut self) {
        if let Some(v) = self.view.take() {
            self.ctx.destroy_buffer_view(v);
        }
    }
}

struct SlabGuard<'a> {
    ctx: &'a VkContext,
    slab: Option<crate::ops::WeightSlab>,
}

impl<'a> SlabGuard<'a> {
    fn new(ctx: &'a VkContext, slab: crate::ops::WeightSlab) -> Self {
        Self {
            ctx,
            slab: Some(slab),
        }
    }

    fn get(&self) -> &crate::ops::WeightSlab {
        self.slab.as_ref().expect("slab guard active")
    }
}

impl Drop for SlabGuard<'_> {
    fn drop(&mut self) {
        if let Some(s) = self.slab.take() {
            s.free(self.ctx);
        }
    }
}

struct PipeGuard<'a> {
    ctx: &'a VkContext,
    pipe: Option<crate::context::VkPipeline>,
}

impl<'a> PipeGuard<'a> {
    fn new(ctx: &'a VkContext, pipe: crate::context::VkPipeline) -> Self {
        Self {
            ctx,
            pipe: Some(pipe),
        }
    }

    fn get(&self) -> &crate::context::VkPipeline {
        self.pipe.as_ref().expect("pipe guard active")
    }
}

impl Drop for PipeGuard<'_> {
    fn drop(&mut self) {
        if let Some(p) = self.pipe.take() {
            self.ctx.destroy_compute_pipeline(p);
        }
    }
}

fn run_old_conv1d_baseline(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    rng: &mut SplitMix64,
    s: Conv1dShape,
    repeats: usize,
) -> SirenResult<GpuBenchRow> {
    let x_ct = rng.vec(s.c_in * s.t_in, 1.0);
    let x_tc = ct_to_tc(&x_ct, s.c_in, s.t_in);
    let w_scale = 1.0 / ((s.c_in * s.kernel) as f32).sqrt();
    let w = rng.vec(s.c_out * s.c_in * s.kernel, w_scale);
    let bias = rng.vec(s.c_out, 0.25);

    let positions = sample_positions(s.t_out);
    let expected = ref_conv1d_samples(&x_tc, &w, &bias, s, &positions);

    let mut sb = WeightSlabBuilder::new();
    let w_ref = sb.push_conv1d_f16(&w, s.c_out, s.c_in, s.kernel)?;
    let b_ref = sb.push_f32(&bias)?;
    let slab = SlabGuard::new(ctx, sb.upload(ctx)?);

    let x_ct_buf = BufGuard::new(ctx, ctx.upload_f32(&x_ct)?);
    let y_ct_buf = BufGuard::new(ctx, ctx.alloc_device_buffer(s.c_out * s.t_out * 4)?);
    let im2col_buf = BufGuard::new(ctx, ctx.alloc_device_only_buffer(MAX_SCRATCH_CHUNK_BYTES)?);
    let y_chunk_buf = BufGuard::new(ctx, ctx.alloc_device_only_buffer(MAX_SCRATCH_CHUNK_BYTES)?);

    let use_fp16 = ctx.info.has_fp16_compute;
    let (hw_gpu_ms, wall_ms) = time_dispatch(ctx, repeats, |batch| {
        pipes.record_conv1d_via_gemm(
            batch,
            &slab.get().w_buf,
            x_ct_buf.get(),
            im2col_buf.get(),
            y_chunk_buf.get(),
            &slab.get().p_buf,
            y_ct_buf.get(),
            Conv1dGemmArgs {
                c_in: s.c_in as u32,
                c_out: s.c_out as u32,
                t_in: s.t_in as u32,
                t_out: s.t_out as u32,
                kernel: s.kernel as u32,
                stride: s.stride as u32,
                padding: s.padding as u32,
                dilation: s.dilation as u32,
                w_ref,
                b_f32_off: Some(b_ref.f32_off),
                use_fp16,
            },
        )
    })?;
    let got = sample_ct_output(ctx, y_ct_buf.get(), s.c_out, s.t_out, &positions)?;
    let metrics = compare_vectors(&got, &expected);
    let active_sg = (ctx.info.subgroup_size > 0).then_some(ctx.info.subgroup_size);
    Ok(build_row(
        "old_im2col_gemm_c128_k11_d1",
        s.name,
        "old_im2col_gemm_f16",
        "64x64_smem",
        "f32",
        "f32_flush4",
        None,
        active_sg,
        "default",
        1,
        s.gmac(),
        s.traffic_bytes(false),
        hw_gpu_ms,
        wall_ms,
        metrics,
        use_fp16,
    ))
}

fn run_old_gemm_baseline(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    rng: &mut SplitMix64,
    s: GemmShape,
    repeats: usize,
) -> SirenResult<GpuBenchRow> {
    let x = rng.vec(s.m * s.k, 1.0);
    let w_scale = 1.0 / (s.k as f32).sqrt();
    let w = rng.vec(s.n * s.k, w_scale);
    let bias = rng.vec(s.n, 0.25);

    let positions = sample_positions(s.m);
    let expected = ref_gemm_samples(&x, &w, &bias, s, &positions);

    let mut sb = WeightSlabBuilder::new();
    let w_ref = sb.push_linear_f16(&w, s.n, s.k)?;
    let b_ref = sb.push_f32(&bias)?;
    let slab = SlabGuard::new(ctx, sb.upload(ctx)?);

    let x_buf = BufGuard::new(ctx, ctx.upload_f32(&x)?);
    let y_buf = BufGuard::new(ctx, ctx.alloc_device_buffer(s.m * s.n * 4)?);
    let use_fp16 = ctx.info.has_fp16_compute;

    let (hw_gpu_ms, wall_ms) = time_dispatch(ctx, repeats, |batch| {
        for iter in 0..s.iters {
            pipes.record_gemm(
                batch,
                &slab.get().w_buf,
                x_buf.get(),
                &slab.get().p_buf,
                y_buf.get(),
                GemmArgs {
                    m: s.m as u32,
                    n: s.n as u32,
                    k_pad: w_ref.k_pad,
                    w_row_u4: w_ref.w_row_u4,
                    w_u4_off: w_ref.w_u4_off,
                    x_v4_off: 0,
                    y_f32_off: 0,
                    b_f32_off: b_ref.f32_off,
                    flags: GEMM_FLAG_BIAS,
                    use_fp16,
                },
            )?;
            if iter + 1 < s.iters {
                batch.barrier_compute();
            }
        }
        Ok(())
    })?;
    let got = sample_tc_output(ctx, y_buf.get(), s.n, &positions, false)?;
    let metrics = compare_vectors(&got, &expected);
    let active_sg = (ctx.info.subgroup_size > 0).then_some(ctx.info.subgroup_size);
    Ok(build_row(
        "old_gemm_f16_bert_144_768_768",
        s.name,
        "old_gemm_f16",
        "64x64_smem",
        "f32",
        "f32_flush4",
        None,
        active_sg,
        "default",
        s.iters,
        s.gmac_per_iter(),
        s.traffic_bytes_per_iter(false),
        hw_gpu_ms,
        wall_ms,
        metrics,
        use_fp16,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_conv1d_variants(
    ctx: &VkContext,
    rng: &mut SplitMix64,
    s: Conv1dShape,
    variants: &[VariantSpec],
    repeats: usize,
    on_row: &mut impl FnMut(&GpuBenchRow),
    rows: &mut Vec<GpuBenchRow>,
) -> SirenResult<()> {
    let x_tc = rng.vec(s.t_in * s.c_in, 1.0);
    let w_scale = 1.0 / ((s.c_in * s.kernel) as f32).sqrt();
    let w = rng.vec(s.c_out * s.c_in * s.kernel, w_scale);
    let bias = rng.vec(s.c_out, 0.25);

    let positions = sample_positions(s.t_out);
    let expected = ref_conv1d_samples(&x_tc, &w, &bias, s, &positions);

    let w_packed = pack_conv1d_direct_f16(&w, s.c_out, s.c_in, s.kernel);
    let x_f16_bytes = f32_slice_to_f16_bytes(&x_tc);

    let w_buf = BufGuard::new(ctx, ctx.upload_bytes(&w_packed)?);
    let x16_buf = BufGuard::new(ctx, ctx.upload_bytes(&x_f16_bytes)?);
    let x32_buf = BufGuard::new(ctx, ctx.upload_f32(&x_tc)?);
    let b_buf = BufGuard::new(ctx, ctx.upload_f32(&bias)?);
    let y16_buf = BufGuard::new(ctx, ctx.alloc_device_buffer(s.t_out * s.c_out * 2)?);
    let y32_buf = BufGuard::new(ctx, ctx.alloc_device_buffer(s.t_out * s.c_out * 4)?);
    let dummy_buf = BufGuard::new(ctx, ctx.alloc_device_buffer(16)?);

    let w_view = ViewGuard::new(
        ctx,
        ctx.create_buffer_view(w_buf.get(), VK_FORMAT_R16G16B16A16_SFLOAT)?,
    );
    let x16_view = ViewGuard::new(
        ctx,
        ctx.create_buffer_view(x16_buf.get(), VK_FORMAT_R16G16B16A16_SFLOAT)?,
    );
    let x32_view = ViewGuard::new(
        ctx,
        ctx.create_buffer_view(x32_buf.get(), VK_FORMAT_R32G32B32A32_SFLOAT)?,
    );

    let mut push = [0u8; 44];
    push[0..4].copy_from_slice(&(s.t_in as u32).to_le_bytes());
    push[4..8].copy_from_slice(&(s.t_out as u32).to_le_bytes());
    push[8..12].copy_from_slice(&((s.c_in / 4) as u32).to_le_bytes());
    push[12..16].copy_from_slice(&((s.c_out / 4) as u32).to_le_bytes());
    push[16..20].copy_from_slice(&(s.kernel as u32).to_le_bytes());
    push[20..24].copy_from_slice(&(s.stride as u32).to_le_bytes());
    push[24..28].copy_from_slice(&(s.padding as u32).to_le_bytes());
    push[28..32].copy_from_slice(&(s.dilation as u32).to_le_bytes());
    push[32..36].copy_from_slice(&1u32.to_le_bytes()); // flags = bias
    // push[36..44] = w_off=0, b_off=0

    for v in variants {
        if (v.act_fp16 || v.acc_fp16) && (!ctx.info.has_fp16_compute || !ctx.info.has_16bit_storage)
        {
            let row = skipped_row(
                v.label,
                s.name,
                if v.texel {
                    "conv1d_direct_texel"
                } else {
                    "conv1d_direct_ssbo"
                },
                v,
                "fp16 compute/16bit storage unavailable".to_string(),
            );
            on_row(&row);
            rows.push(row);
            continue;
        }
        let (eff_sg, active_sg, sg_note) = resolve_sg(ctx, v.req_sg);
        let (spv, bindings, kernel_name) = if v.texel {
            (
                SPV_CONV1D_DIRECT_TEXEL,
                TEXEL_BINDINGS,
                "conv1d_direct_texel",
            )
        } else {
            (SPV_CONV1D_DIRECT_SSBO, SSBO_BINDINGS, "conv1d_direct_ssbo")
        };
        let pipe = PipeGuard::new(ctx, create_variant_pipe(ctx, spv, bindings, 44, v, eff_sg)?);
        let gx = (s.t_out as u32).div_ceil(v.wg_x * 4);
        let gy = ((s.c_out / 4) as u32).div_ceil(v.wg_y * v.tile_co);

        let (hw_gpu_ms, wall_ms) = time_dispatch(ctx, repeats, |batch| {
            let meta = VkOpMeta {
                op: 30,
                op_name: kernel_name,
                m: s.t_out as u32,
                n: s.c_out as u32,
                k: s.c_in as u32,
                kernel: s.kernel as u32,
                stride: s.stride as u32,
                dilation: s.dilation as u32,
                flags: 1,
            };
            if v.texel {
                let x_v = if v.act_fp16 {
                    x16_view.get()
                } else {
                    x32_view.get()
                };
                let y16 = if v.act_fp16 {
                    y16_buf.get()
                } else {
                    dummy_buf.get()
                };
                let y32 = if v.act_fp16 {
                    dummy_buf.get()
                } else {
                    y32_buf.get()
                };
                batch.dispatch_ex(
                    meta,
                    pipe.get(),
                    &[
                        VkDescriptorBinding::UniformTexelBuffer(w_view.get()),
                        VkDescriptorBinding::UniformTexelBuffer(x_v),
                        VkDescriptorBinding::StorageBuffer(b_buf.get()),
                        VkDescriptorBinding::StorageBuffer(y16),
                        VkDescriptorBinding::StorageBuffer(y32),
                    ],
                    &push,
                    gx,
                    gy,
                    1,
                )
            } else {
                let x16 = if v.act_fp16 {
                    x16_buf.get()
                } else {
                    dummy_buf.get()
                };
                let x32 = if v.act_fp16 {
                    dummy_buf.get()
                } else {
                    x32_buf.get()
                };
                let y16 = if v.act_fp16 {
                    y16_buf.get()
                } else {
                    dummy_buf.get()
                };
                let y32 = if v.act_fp16 {
                    dummy_buf.get()
                } else {
                    y32_buf.get()
                };
                batch.dispatch_ex(
                    meta,
                    pipe.get(),
                    &[
                        VkDescriptorBinding::StorageBuffer(w_buf.get()),
                        VkDescriptorBinding::StorageBuffer(x16),
                        VkDescriptorBinding::StorageBuffer(x32),
                        VkDescriptorBinding::StorageBuffer(b_buf.get()),
                        VkDescriptorBinding::StorageBuffer(y16),
                        VkDescriptorBinding::StorageBuffer(y32),
                    ],
                    &push,
                    gx,
                    gy,
                    1,
                )
            }
        })?;

        let y_out = if v.act_fp16 {
            y16_buf.get()
        } else {
            y32_buf.get()
        };
        let got = sample_tc_output(ctx, y_out, s.c_out, &positions, v.act_fp16)?;
        let metrics = compare_vectors(&got, &expected);
        let row = build_row(
            v.label,
            s.name,
            kernel_name,
            v.tile,
            if v.act_fp16 { "f16" } else { "f32" },
            if v.acc_fp16 { "f16" } else { "f32" },
            v.req_sg,
            active_sg,
            sg_note,
            1,
            s.gmac(),
            s.traffic_bytes(v.act_fp16),
            hw_gpu_ms,
            wall_ms,
            metrics,
            v.acc_fp16,
        );
        on_row(&row);
        rows.push(row);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_convt1d_variants(
    ctx: &VkContext,
    rng: &mut SplitMix64,
    s: ConvT1dShape,
    variants: &[VariantSpec],
    repeats: usize,
    on_row: &mut impl FnMut(&GpuBenchRow),
    rows: &mut Vec<GpuBenchRow>,
) -> SirenResult<()> {
    let x_tc = rng.vec(s.t_in * s.c_in, 1.0);
    let w_scale = 1.0 / (((s.c_in * s.kernel) as f32) / (s.stride as f32)).sqrt();
    let w = rng.vec(s.c_in * s.c_out * s.kernel, w_scale);
    let bias = rng.vec(s.c_out, 0.25);

    let positions = sample_positions(s.t_out);
    let expected = ref_convt1d_samples(&x_tc, &w, &bias, s, &positions);

    let w_packed = pack_convt1d_direct_f16(&w, s.c_in, s.c_out, s.kernel);
    let x_f16_bytes = f32_slice_to_f16_bytes(&x_tc);

    let w_buf = BufGuard::new(ctx, ctx.upload_bytes(&w_packed)?);
    let x16_buf = BufGuard::new(ctx, ctx.upload_bytes(&x_f16_bytes)?);
    let x32_buf = BufGuard::new(ctx, ctx.upload_f32(&x_tc)?);
    let b_buf = BufGuard::new(ctx, ctx.upload_f32(&bias)?);
    let y16_buf = BufGuard::new(ctx, ctx.alloc_device_buffer(s.t_out * s.c_out * 2)?);
    let y32_buf = BufGuard::new(ctx, ctx.alloc_device_buffer(s.t_out * s.c_out * 4)?);
    let dummy_buf = BufGuard::new(ctx, ctx.alloc_device_buffer(16)?);

    let mut push = [0u8; 40];
    push[0..4].copy_from_slice(&(s.t_in as u32).to_le_bytes());
    push[4..8].copy_from_slice(&(s.t_out as u32).to_le_bytes());
    push[8..12].copy_from_slice(&((s.c_in / 4) as u32).to_le_bytes());
    push[12..16].copy_from_slice(&((s.c_out / 4) as u32).to_le_bytes());
    push[16..20].copy_from_slice(&(s.kernel as u32).to_le_bytes());
    push[20..24].copy_from_slice(&(s.stride as u32).to_le_bytes());
    push[24..28].copy_from_slice(&(s.padding as u32).to_le_bytes());
    push[28..32].copy_from_slice(&1u32.to_le_bytes()); // flags = bias
    // push[32..40] = w_off=0, b_off=0

    let q_count = (s.t_out + s.padding).div_ceil(s.stride) as u32;
    for v in variants {
        if (v.act_fp16 || v.acc_fp16) && (!ctx.info.has_fp16_compute || !ctx.info.has_16bit_storage)
        {
            let row = skipped_row(
                v.label,
                s.name,
                "convt1d_direct_ssbo",
                v,
                "fp16 compute/16bit storage unavailable".to_string(),
            );
            on_row(&row);
            rows.push(row);
            continue;
        }
        let (eff_sg, active_sg, sg_note) = resolve_sg(ctx, v.req_sg);
        let pipe = PipeGuard::new(
            ctx,
            create_variant_pipe(ctx, SPV_CONVT1D_DIRECT_SSBO, SSBO_BINDINGS, 40, v, eff_sg)?,
        );
        let gx = q_count.div_ceil(v.wg_x * 4);
        let gy = ((s.c_out / 4) as u32).div_ceil(v.wg_y * v.tile_co);
        let gz = s.stride as u32;

        let (hw_gpu_ms, wall_ms) = time_dispatch(ctx, repeats, |batch| {
            let x16 = if v.act_fp16 {
                x16_buf.get()
            } else {
                dummy_buf.get()
            };
            let x32 = if v.act_fp16 {
                dummy_buf.get()
            } else {
                x32_buf.get()
            };
            let y16 = if v.act_fp16 {
                y16_buf.get()
            } else {
                dummy_buf.get()
            };
            let y32 = if v.act_fp16 {
                dummy_buf.get()
            } else {
                y32_buf.get()
            };
            batch.dispatch_ex(
                VkOpMeta {
                    op: 32,
                    op_name: "convt1d_direct_ssbo",
                    m: s.t_out as u32,
                    n: s.c_out as u32,
                    k: s.c_in as u32,
                    kernel: s.kernel as u32,
                    stride: s.stride as u32,
                    dilation: 1,
                    flags: 1,
                },
                pipe.get(),
                &[
                    VkDescriptorBinding::StorageBuffer(w_buf.get()),
                    VkDescriptorBinding::StorageBuffer(x16),
                    VkDescriptorBinding::StorageBuffer(x32),
                    VkDescriptorBinding::StorageBuffer(b_buf.get()),
                    VkDescriptorBinding::StorageBuffer(y16),
                    VkDescriptorBinding::StorageBuffer(y32),
                ],
                &push,
                gx,
                gy,
                gz,
            )
        })?;

        let y_out = if v.act_fp16 {
            y16_buf.get()
        } else {
            y32_buf.get()
        };
        let got = sample_tc_output(ctx, y_out, s.c_out, &positions, v.act_fp16)?;
        let metrics = compare_vectors(&got, &expected);
        let row = build_row(
            v.label,
            s.name,
            "convt1d_direct_ssbo",
            v.tile,
            if v.act_fp16 { "f16" } else { "f32" },
            if v.acc_fp16 { "f16" } else { "f32" },
            v.req_sg,
            active_sg,
            sg_note,
            1,
            s.gmac(),
            s.traffic_bytes(v.act_fp16),
            hw_gpu_ms,
            wall_ms,
            metrics,
            v.acc_fp16,
        );
        on_row(&row);
        rows.push(row);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_gemm_variants(
    ctx: &VkContext,
    rng: &mut SplitMix64,
    s: GemmShape,
    variants: &[VariantSpec],
    repeats: usize,
    on_row: &mut impl FnMut(&GpuBenchRow),
    rows: &mut Vec<GpuBenchRow>,
) -> SirenResult<()> {
    let x = rng.vec(s.m * s.k, 1.0);
    let w_scale = 1.0 / (s.k as f32).sqrt();
    let w = rng.vec(s.n * s.k, w_scale);
    let bias = rng.vec(s.n, 0.25);

    let positions = sample_positions(s.m);
    let expected = ref_gemm_samples(&x, &w, &bias, s, &positions);

    let w_packed = pack_gemm_v2_f16(&w, s.n, s.k);
    let x_f16_bytes = f32_slice_to_f16_bytes(&x);

    let w_buf = BufGuard::new(ctx, ctx.upload_bytes(&w_packed)?);
    let x16_buf = BufGuard::new(ctx, ctx.upload_bytes(&x_f16_bytes)?);
    let x32_buf = BufGuard::new(ctx, ctx.upload_f32(&x)?);
    let b_buf = BufGuard::new(ctx, ctx.upload_f32(&bias)?);
    let y16_buf = BufGuard::new(ctx, ctx.alloc_device_buffer(s.m * s.n * 2)?);
    let y32_buf = BufGuard::new(ctx, ctx.alloc_device_buffer(s.m * s.n * 4)?);
    let dummy_buf = BufGuard::new(ctx, ctx.alloc_device_buffer(16)?);

    let w_view = ViewGuard::new(
        ctx,
        ctx.create_buffer_view(w_buf.get(), VK_FORMAT_R16G16B16A16_SFLOAT)?,
    );
    let x16_view = ViewGuard::new(
        ctx,
        ctx.create_buffer_view(x16_buf.get(), VK_FORMAT_R16G16B16A16_SFLOAT)?,
    );
    let x32_view = ViewGuard::new(
        ctx,
        ctx.create_buffer_view(x32_buf.get(), VK_FORMAT_R32G32B32A32_SFLOAT)?,
    );

    let mut push = [0u8; 24];
    push[0..4].copy_from_slice(&(s.m as u32).to_le_bytes());
    push[4..8].copy_from_slice(&((s.n / 4) as u32).to_le_bytes());
    push[8..12].copy_from_slice(&((s.k / 4) as u32).to_le_bytes());
    push[12..16].copy_from_slice(&1u32.to_le_bytes()); // flags = bias
    // push[16..24] = w_off=0, b_off=0

    for v in variants {
        if (v.act_fp16 || v.acc_fp16) && (!ctx.info.has_fp16_compute || !ctx.info.has_16bit_storage)
        {
            let row = skipped_row(
                v.label,
                s.name,
                if v.texel {
                    "gemm_f16_v2_texel"
                } else {
                    "gemm_f16_v2_ssbo"
                },
                v,
                "fp16 compute/16bit storage unavailable".to_string(),
            );
            on_row(&row);
            rows.push(row);
            continue;
        }
        let (eff_sg, active_sg, sg_note) = resolve_sg(ctx, v.req_sg);
        let (spv, bindings, kernel_name) = if v.texel {
            (SPV_GEMM_F16_V2_TEXEL, TEXEL_BINDINGS, "gemm_f16_v2_texel")
        } else {
            (SPV_GEMM_F16_V2_SSBO, SSBO_BINDINGS, "gemm_f16_v2_ssbo")
        };
        let pipe = PipeGuard::new(ctx, create_variant_pipe(ctx, spv, bindings, 24, v, eff_sg)?);
        let gx = (s.m as u32).div_ceil(v.wg_x * 4);
        let gy = ((s.n / 4) as u32).div_ceil(v.wg_y * v.tile_co);

        let (hw_gpu_ms, wall_ms) = time_dispatch(ctx, repeats, |batch| {
            for iter in 0..s.iters {
                let meta = VkOpMeta {
                    op: 31,
                    op_name: kernel_name,
                    m: s.m as u32,
                    n: s.n as u32,
                    k: s.k as u32,
                    flags: 1,
                    ..VkOpMeta::default()
                };
                if v.texel {
                    let x_v = if v.act_fp16 {
                        x16_view.get()
                    } else {
                        x32_view.get()
                    };
                    let y16 = if v.act_fp16 {
                        y16_buf.get()
                    } else {
                        dummy_buf.get()
                    };
                    let y32 = if v.act_fp16 {
                        dummy_buf.get()
                    } else {
                        y32_buf.get()
                    };
                    batch.dispatch_ex(
                        meta,
                        pipe.get(),
                        &[
                            VkDescriptorBinding::UniformTexelBuffer(w_view.get()),
                            VkDescriptorBinding::UniformTexelBuffer(x_v),
                            VkDescriptorBinding::StorageBuffer(b_buf.get()),
                            VkDescriptorBinding::StorageBuffer(y16),
                            VkDescriptorBinding::StorageBuffer(y32),
                        ],
                        &push,
                        gx,
                        gy,
                        1,
                    )?;
                } else {
                    let x16 = if v.act_fp16 {
                        x16_buf.get()
                    } else {
                        dummy_buf.get()
                    };
                    let x32 = if v.act_fp16 {
                        dummy_buf.get()
                    } else {
                        x32_buf.get()
                    };
                    let y16 = if v.act_fp16 {
                        y16_buf.get()
                    } else {
                        dummy_buf.get()
                    };
                    let y32 = if v.act_fp16 {
                        dummy_buf.get()
                    } else {
                        y32_buf.get()
                    };
                    batch.dispatch_ex(
                        meta,
                        pipe.get(),
                        &[
                            VkDescriptorBinding::StorageBuffer(w_buf.get()),
                            VkDescriptorBinding::StorageBuffer(x16),
                            VkDescriptorBinding::StorageBuffer(x32),
                            VkDescriptorBinding::StorageBuffer(b_buf.get()),
                            VkDescriptorBinding::StorageBuffer(y16),
                            VkDescriptorBinding::StorageBuffer(y32),
                        ],
                        &push,
                        gx,
                        gy,
                        1,
                    )?;
                }
                if iter + 1 < s.iters {
                    batch.barrier_compute();
                }
            }
            Ok(())
        })?;

        let y_out = if v.act_fp16 {
            y16_buf.get()
        } else {
            y32_buf.get()
        };
        let got = sample_tc_output(ctx, y_out, s.n, &positions, v.act_fp16)?;
        let metrics = compare_vectors(&got, &expected);
        let row = build_row(
            v.label,
            s.name,
            kernel_name,
            v.tile,
            if v.act_fp16 { "f16" } else { "f32" },
            if v.acc_fp16 { "f16" } else { "f32" },
            v.req_sg,
            active_sg,
            sg_note,
            s.iters,
            s.gmac_per_iter(),
            s.traffic_bytes_per_iter(v.act_fp16),
            hw_gpu_ms,
            wall_ms,
            metrics,
            v.acc_fp16,
        );
        on_row(&row);
        rows.push(row);
    }
    Ok(())
}

/// Runs the Adreno-tuned Conv1d / ConvTranspose1d / GEMM benchmark suite and accuracy verification.
pub fn run_gpu_bench<FI, FR>(
    cfg: &GpuBenchConfig,
    on_info: FI,
    mut on_row: FR,
) -> SirenResult<GpuBenchReport>
where
    FI: FnOnce(&VkDeviceInfo),
    FR: FnMut(&GpuBenchRow),
{
    let vk_cfg = VkConfig {
        pipeline_cache_dir: cfg.pipeline_cache_dir.clone(),
        prefer_fp16: cfg.prefer_fp16,
        low_priority: cfg.low_priority,
        priority_mode: cfg.priority_mode,
        max_buffer_bytes: MAX_GPU_BUFFER_BYTES,
        ..VkConfig::default()
    };
    let ctx = VkContext::new(vk_cfg)?;
    let info = ctx.info.clone();
    on_info(&info);

    let pipes = VkComputePipelines::new(&ctx)?;
    let repeats = if cfg.quick { 1 } else { 3 };
    let mut rng = SplitMix64::new(0x51a7_be9c_0d1f_a5e7);
    let mut rows = Vec::with_capacity(48);

    let run_res: SirenResult<()> = (|| {
        // 1. Baselines (old im2col+GEMM and old GEMM).
        let r0 = run_old_conv1d_baseline(&ctx, &pipes, &mut rng, C128_K11_D1, repeats)?;
        on_row(&r0);
        rows.push(r0);

        let r1 = run_old_gemm_baseline(&ctx, &pipes, &mut rng, GEMM_144_768_768, repeats)?;
        on_row(&r1);
        rows.push(r1);

        // 2. Full axis sweep on primary hotspot c128_k11_d1.
        run_conv1d_variants(
            &ctx,
            &mut rng,
            C128_K11_D1,
            CONV1D_SWEEP_VARIANTS,
            repeats,
            &mut on_row,
            &mut rows,
        )?;

        // 3. Other hot decoder/encoder shapes.
        run_conv1d_variants(
            &ctx,
            &mut rng,
            C128_K11_D5,
            HOT_CONV_VARIANTS,
            repeats,
            &mut on_row,
            &mut rows,
        )?;
        run_conv1d_variants(
            &ctx,
            &mut rng,
            C256_K7_D3,
            HOT_CONV_VARIANTS,
            repeats,
            &mut on_row,
            &mut rows,
        )?;
        run_conv1d_variants(
            &ctx,
            &mut rng,
            C128_K3_D1,
            HOT_CONV_VARIANTS,
            repeats,
            &mut on_row,
            &mut rows,
        )?;
        run_convt1d_variants(
            &ctx,
            &mut rng,
            CONVT_256_128_K12_S6,
            CONVT_VARIANTS,
            repeats,
            &mut on_row,
            &mut rows,
        )?;
        run_gemm_variants(
            &ctx,
            &mut rng,
            GEMM_144_768_768,
            GEMM_768_VARIANTS,
            repeats,
            &mut on_row,
            &mut rows,
        )?;
        run_gemm_variants(
            &ctx,
            &mut rng,
            GEMM_144_2048_768,
            GEMM_2048_VARIANTS,
            repeats,
            &mut on_row,
            &mut rows,
        )?;
        Ok(())
    })();

    if cfg.pipeline_cache_dir.is_some() && !ctx.is_device_lost() {
        let _ = ctx.save_pipeline_cache();
    }
    pipes.destroy(&ctx);
    run_res?;

    let peak_buffer_bytes = ctx.max_buffer_allocated_bytes();
    let live_buffer_bytes = ctx.live_buffer_allocated_bytes();
    let all_passed = rows.iter().all(|r| r.skipped || r.pass)
        && !ctx.is_device_lost()
        && peak_buffer_bytes <= MAX_GPU_BUFFER_BYTES
        && live_buffer_bytes == 0;

    Ok(GpuBenchReport {
        info,
        rows,
        peak_buffer_bytes,
        live_buffer_bytes,
        all_passed,
    })
}
