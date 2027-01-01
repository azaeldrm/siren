//! Windowed ConvNeXt/Vocos neural audio decoder for the Soprano family.
//!
//! Computes exact receptive-field overlap from [`VocosWeights`] so streaming
//! windowed decoding matches whole-sentence decoding with zero boundary drift.

use std::time::Instant;

use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::activations::gelu_erf_inplace;
use siren_cpu::conv::{Conv1dParams, conv1d_f32, conv1d_out_len};
use siren_cpu::dwconv_tm::{
    dwconv1d_k3_tm_f32_par, interpolate_linear_1d_tm_f32, residual_scale_add_inplace_f32,
};
use siren_cpu::ops::layer_norm_inplace;
use siren_cpu::streaming_istft::StreamingIstft;

use super::weights::{VocosInputWeight, VocosLinearStorage, VocosWeights};

/// Magnitude clamp applied to `exp(log_mag)` before ISTFT synthesis.
pub const SOPRANO_STFT_MAG_CLAMP_MAX: f32 = 100.0;
/// Maximum input hidden-state frames evaluated in one Vocos forward pass.
pub const SOPRANO_VOCOS_MAX_CHUNK_FRAMES: usize = 128;

/// Options controlling Vocos spectral-to-waveform decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocosDecodeOptions {
    /// Zero out DC (bin 0) and Nyquist (last bin) before inverse FFT.
    /// Defaults to `true` to suppress the constant 16 kHz Nyquist tone (~-64 dBFS)
    /// produced by Vocos's positive `exp(log_mag)` Nyquist bin coherently summing
    /// across even-hop (512) overlap-add frames.
    pub zero_dc_nyquist: bool,
}

impl Default for VocosDecodeOptions {
    fn default() -> Self {
        Self {
            zero_dc_nyquist: true,
        }
    }
}

/// Accumulated stage timings and work counters for Vocos decoding.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VocosTimings {
    pub upsample_ms: f64,
    pub input_ms: f64,
    pub dwconv_ms: f64,
    pub norm_ms: f64,
    pub pw_gelu_ms: f64,
    pub head_ms: f64,
    pub istft_ms: f64,
    pub total_ms: f64,
    pub windows_run: usize,
    pub input_steps_decoded: usize,
    pub up_frames_computed: usize,
}

impl VocosTimings {
    /// Resets all timings and counters to zero.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Output of a whole-sentence [`VocosDecoder::decode_all`] call.
#[derive(Debug, Clone)]
pub struct VocosOutput {
    pub pcm: Vec<f32>,
    /// Optional stitched raw network output `[n_up, 2 * n_bins]` (`[log_mag, phase]`).
    pub raw_spec: Option<Vec<f32>>,
    pub timings: VocosTimings,
}

/// One-sided receptive field in upsampled frames derived directly from the decoder layers.
///
/// The input projection contributes `input_kernel_size / 2` frames and each ConvNeXt block
/// (`dwconv K=3`) contributes `1` frame on each side.
#[inline]
pub fn receptive_field_up(w: &VocosWeights) -> usize {
    let input_half_rf = w.config.input_kernel_size / 2;
    let blocks_half_rf = w.blocks.len();
    input_half_rf + blocks_half_rf
}

/// One-sided context window in input (LM) frames needed so zero padding never leaks into
/// kept STFT rows of an interior window.
#[inline]
pub fn context_input_frames(w: &VocosWeights) -> usize {
    receptive_field_up(w).div_ceil(w.config.upscale.max(1))
}

/// Converts raw Vocos output `[n_up, 2 * n_bins]` (`[log_mag, phase]` per row) into
/// interleaved complex STFT bins `[n_up, n_bins, 2]` `(re, im)`.
pub fn decode_raw_spectrum_to_complex(
    raw_spec: &[f32],
    n_up: usize,
    n_bins: usize,
    zero_dc_nyquist: bool,
) -> SirenResult<Vec<f32>> {
    let row_len = n_bins
        .checked_mul(2)
        .ok_or_else(|| SirenError::invalid_use("soprano vocos: spectrum row length overflow"))?;
    let expected = n_up
        .checked_mul(row_len)
        .ok_or_else(|| SirenError::invalid_use("soprano vocos: spectrum size overflow"))?;
    if raw_spec.len() < expected {
        return Err(SirenError::invalid_use(format!(
            "soprano vocos: raw_spec too short ({} < {expected})",
            raw_spec.len()
        )));
    }
    let mut out = vec![0.0f32; expected];
    for t in 0..n_up {
        let src = &raw_spec[t * row_len..(t + 1) * row_len];
        let dst = &mut out[t * row_len..(t + 1) * row_len];
        for k in 0..n_bins {
            if zero_dc_nyquist && (k == 0 || k + 1 == n_bins) {
                dst[2 * k] = 0.0;
                dst[2 * k + 1] = 0.0;
                continue;
            }
            let mag = src[k].exp().clamp(0.0, SOPRANO_STFT_MAG_CLAMP_MAX);
            let (s, c) = src[n_bins + k].sin_cos();
            dst[2 * k] = mag * c;
            dst[2 * k + 1] = mag * s;
        }
    }
    Ok(out)
}

#[derive(Default)]
struct VocosScratch {
    up_buf: Vec<f32>,
    cur: Vec<f32>,
    tmp_dim: Vec<f32>,
    tmp_ffn: Vec<f32>,
    raw_spec: Vec<f32>,
    conv_in_cm: Vec<f32>,
    conv_out_cm: Vec<f32>,
    conv_w_f32: Vec<f32>,
    conv_w_ptr: usize,
}

impl VocosScratch {
    fn ensure(
        &mut self,
        n_up: usize,
        weights: &VocosWeights,
    ) -> SirenResult<(usize, usize, usize, usize)> {
        let p_dim = weights.config.projection_dim;
        let dim = weights.config.dim;
        let ffn_dim = weights.config.ffn_dim;
        let row_len = weights
            .config
            .n_bins
            .checked_mul(2)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: spectrum row overflow"))?;

        let n_up_p = n_up
            .checked_mul(p_dim)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: up_buf size overflow"))?;
        let n_up_dim = n_up
            .checked_mul(dim)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: hidden buffer overflow"))?;
        let n_up_ffn = n_up
            .checked_mul(ffn_dim)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: ffn buffer overflow"))?;
        let n_up_row = n_up
            .checked_mul(row_len)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: raw_spec buffer overflow"))?;

        if self.up_buf.len() < n_up_p {
            self.up_buf.resize(n_up_p, 0.0);
        }
        if self.cur.len() < n_up_dim {
            self.cur.resize(n_up_dim, 0.0);
        }
        if self.tmp_dim.len() < n_up_dim {
            self.tmp_dim.resize(n_up_dim, 0.0);
        }
        if self.tmp_ffn.len() < n_up_ffn {
            self.tmp_ffn.resize(n_up_ffn, 0.0);
        }
        if self.raw_spec.len() < n_up_row {
            self.raw_spec.resize(n_up_row, 0.0);
        }
        Ok((n_up_p, n_up_dim, n_up_ffn, n_up_row))
    }

    fn ensure_conv_buffers(&mut self, n_up: usize, in_c: usize, out_c: usize) -> SirenResult<()> {
        let in_len = n_up
            .checked_mul(in_c)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: conv_in buffer overflow"))?;
        let out_len = n_up
            .checked_mul(out_c)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: conv_out buffer overflow"))?;
        if self.conv_in_cm.len() < in_len {
            self.conv_in_cm.resize(in_len, 0.0);
        }
        if self.conv_out_cm.len() < out_len {
            self.conv_out_cm.resize(out_len, 0.0);
        }
        Ok(())
    }
}

fn run_vocos_window(
    weights: &VocosWeights,
    pool: &CpuPool,
    feats: &[f32],
    n_frames: usize,
    scratch: &mut VocosScratch,
    timings: &mut VocosTimings,
) -> SirenResult<usize> {
    if n_frames < 2 {
        return Err(SirenError::invalid_use(format!(
            "soprano vocos: window requires >= 2 frames, got {n_frames}"
        )));
    }
    let cfg = &weights.config;
    let p_dim = cfg.projection_dim;
    let dim = cfg.dim;
    let upscale = cfg.upscale;
    let eps = cfg.norm_eps;
    let needed = n_frames
        .checked_mul(p_dim)
        .ok_or_else(|| SirenError::invalid_use("soprano vocos: input frame size overflow"))?;
    if feats.len() < needed {
        return Err(SirenError::invalid_use(format!(
            "soprano vocos: input buffer too short ({} < {needed})",
            feats.len()
        )));
    }

    let n_up = (n_frames - 1)
        .checked_mul(upscale)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| SirenError::invalid_use("soprano vocos: upsampled length overflow"))?;
    let (n_up_p, n_up_dim, n_up_ffn, n_up_row) = scratch.ensure(n_up, weights)?;

    // 1. Linear 1D upsampling (`align_corners = true`).
    let t0 = Instant::now();
    interpolate_linear_1d_tm_f32(
        &feats[..needed],
        n_frames,
        p_dim,
        n_up,
        &mut scratch.up_buf[..n_up_p],
    )?;
    timings.upsample_ms += t0.elapsed().as_secs_f64() * 1000.0;

    // 2. Input projection (`Linear` fast path or odd-kernel `Conv1d` fallback).
    let t0 = Instant::now();
    match &weights.input {
        VocosInputWeight::Linear(lin) => {
            lin.linear(
                pool,
                &scratch.up_buf[..n_up_p],
                n_up,
                &mut scratch.cur[..n_up_dim],
            );
        }
        VocosInputWeight::Conv1d {
            kernel_size,
            in_channels,
            out_channels,
            weight,
            bias,
        } => {
            if *in_channels != p_dim || *out_channels != dim {
                return Err(SirenError::invalid_use(
                    "soprano vocos: input conv1d channel dimensions mismatch config",
                ));
            }
            let params = Conv1dParams {
                stride: 1,
                padding: kernel_size / 2,
                dilation: 1,
                groups: 1,
            };
            let t_out =
                conv1d_out_len(n_up, *kernel_size, 1, params.padding, 1).ok_or_else(|| {
                    SirenError::invalid_use("soprano vocos: invalid input conv1d geometry")
                })?;
            if t_out != n_up {
                return Err(SirenError::invalid_use(
                    "soprano vocos: input conv1d must preserve time length",
                ));
            }
            scratch.ensure_conv_buffers(n_up, p_dim, dim)?;
            // Transpose [n_up, p_dim] -> [p_dim, n_up].
            for t in 0..n_up {
                let row = &scratch.up_buf[t * p_dim..(t + 1) * p_dim];
                for c in 0..p_dim {
                    scratch.conv_in_cm[c * n_up + t] = row[c];
                }
            }
            let w_f32: &[f32] = match weight {
                VocosLinearStorage::F32(v) => v.as_slice(),
                VocosLinearStorage::F16(v) => {
                    let ptr = v.as_ptr() as usize;
                    if scratch.conv_w_ptr != ptr || scratch.conv_w_f32.len() != v.len() {
                        scratch.conv_w_f32.resize(v.len(), 0.0);
                        for (dst, &bits) in scratch.conv_w_f32.iter_mut().zip(v.iter()) {
                            *dst = siren_core::gguf::quant::f16_to_f32(bits);
                        }
                        scratch.conv_w_ptr = ptr;
                    }
                    scratch.conv_w_f32.as_slice()
                }
            };
            conv1d_f32(
                pool,
                &scratch.conv_in_cm[..n_up_p],
                p_dim,
                n_up,
                w_f32,
                Some(bias.as_slice()),
                dim,
                *kernel_size,
                params,
                &mut scratch.conv_out_cm[..n_up_dim],
            );
            // Transpose [dim, n_up] -> [n_up, dim].
            for t in 0..n_up {
                let dst = &mut scratch.cur[t * dim..(t + 1) * dim];
                for c in 0..dim {
                    dst[c] = scratch.conv_out_cm[c * n_up + t];
                }
            }
        }
    }
    timings.input_ms += t0.elapsed().as_secs_f64() * 1000.0;

    // 3. Input LayerNorm.
    let t0 = Instant::now();
    layer_norm_inplace(
        &mut scratch.cur[..n_up_dim],
        Some(&weights.norm_weight),
        Some(&weights.norm_bias),
        n_up,
        dim,
        eps,
    );
    timings.norm_ms += t0.elapsed().as_secs_f64() * 1000.0;

    // 4. ConvNeXt residual stack.
    for blk in &weights.blocks {
        let t0 = Instant::now();
        dwconv1d_k3_tm_f32_par(
            pool,
            &scratch.cur[..n_up_dim],
            n_up,
            &blk.dwconv,
            &mut scratch.tmp_dim[..n_up_dim],
        )?;
        timings.dwconv_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        layer_norm_inplace(
            &mut scratch.tmp_dim[..n_up_dim],
            Some(&blk.norm_weight),
            Some(&blk.norm_bias),
            n_up,
            dim,
            eps,
        );
        timings.norm_ms += t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        blk.pw1.linear(
            pool,
            &scratch.tmp_dim[..n_up_dim],
            n_up,
            &mut scratch.tmp_ffn[..n_up_ffn],
        );
        gelu_erf_inplace(&mut scratch.tmp_ffn[..n_up_ffn]);
        blk.pw2.linear(
            pool,
            &scratch.tmp_ffn[..n_up_ffn],
            n_up,
            &mut scratch.tmp_dim[..n_up_dim],
        );
        residual_scale_add_inplace_f32(
            &mut scratch.cur[..n_up_dim],
            &scratch.tmp_dim[..n_up_dim],
            &blk.gamma,
            n_up,
            dim,
        )?;
        timings.pw_gelu_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }

    // 5. Output LayerNorm + output head projection.
    let t0 = Instant::now();
    layer_norm_inplace(
        &mut scratch.cur[..n_up_dim],
        Some(&weights.output_norm_weight),
        Some(&weights.output_norm_bias),
        n_up,
        dim,
        eps,
    );
    timings.norm_ms += t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    weights.output.linear(
        pool,
        &scratch.cur[..n_up_dim],
        n_up,
        &mut scratch.raw_spec[..n_up_row],
    );
    timings.head_ms += t0.elapsed().as_secs_f64() * 1000.0;

    timings.windows_run += 1;
    timings.up_frames_computed += n_up;
    Ok(n_up)
}

/// Whole-sentence Vocos decoder helper.
pub struct VocosDecoder;

impl VocosDecoder {
    /// Decodes a complete `[n_frames, projection_dim]` sequence into PCM audio
    /// (and optionally returns the stitched raw `[n_up, 2 * n_bins]` spectrum).
    ///
    /// Sequences longer than [`SOPRANO_VOCOS_MAX_CHUNK_FRAMES`] are evaluated in
    /// bounded overlapping windows with exact receptive-field context.
    pub fn decode_all(
        weights: &VocosWeights,
        pool: &CpuPool,
        hidden_states: &[f32],
        n_frames: usize,
        options: VocosDecodeOptions,
        capture_raw_spec: bool,
    ) -> SirenResult<VocosOutput> {
        if n_frames < 2 {
            return Err(SirenError::invalid_use(format!(
                "soprano vocos: decode_all requires >= 2 frames, got {n_frames}"
            )));
        }
        let p_dim = weights.config.projection_dim;
        let expected = n_frames
            .checked_mul(p_dim)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: hidden_states overflow"))?;
        if hidden_states.len() < expected {
            return Err(SirenError::invalid_use(format!(
                "soprano vocos: hidden_states too short ({} < {expected})",
                hidden_states.len()
            )));
        }

        let cfg = &weights.config;
        let upscale = cfg.upscale;
        let row_len = cfg
            .n_bins
            .checked_mul(2)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: spectrum row overflow"))?;
        let n_up_steps = (n_frames - 1)
            .checked_mul(upscale)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: upsampled steps overflow"))?;
        let n_up_total = n_up_steps
            .checked_add(1)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: upsampled frames overflow"))?;
        let n_ctx = context_input_frames(weights);
        let min_chunk = n_ctx
            .checked_mul(2)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: context window overflow"))?;
        let max_chunk = SOPRANO_VOCOS_MAX_CHUNK_FRAMES.max(min_chunk);
        let expected_pcm = n_up_steps
            .checked_mul(cfg.hop_length)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: pcm length overflow"))?;
        let expected_spec = if capture_raw_spec {
            Some(
                n_up_total
                    .checked_mul(row_len)
                    .ok_or_else(|| SirenError::invalid_use("soprano vocos: raw_spec overflow"))?,
            )
        } else {
            None
        };

        let mut istft = StreamingIstft::new(cfg.n_fft, cfg.hop_length)?;
        let mut scratch = VocosScratch::default();
        let mut timings = VocosTimings::default();
        let mut pcm = Vec::with_capacity(expected_pcm);
        let mut raw_spec_out = expected_spec.map(Vec::with_capacity);

        let t_total = Instant::now();
        let mut s = 0usize;
        while s < n_frames - 1 {
            let a = s.saturating_sub(n_ctx);
            let fits_last = n_frames - a <= max_chunk;
            let e = if fits_last {
                n_frames - 1
            } else {
                let max_step = max_chunk.saturating_sub(2 * n_ctx + 1).max(1);
                (s + max_step).min(n_frames - 1)
            };
            let b = (e + n_ctx).min(n_frames - 1);
            let is_last_emit = e == n_frames - 1;
            let n_win = b - a + 1;
            let r0 = upscale * (s - a);
            let r1 = upscale * (e - a) + usize::from(is_last_emit);

            run_vocos_window(
                weights,
                pool,
                &hidden_states[a * p_dim..(b + 1) * p_dim],
                n_win,
                &mut scratch,
                &mut timings,
            )?;

            let spec_slice = &scratch.raw_spec[r0 * row_len..r1 * row_len];
            if let Some(ref mut dst) = raw_spec_out {
                dst.extend_from_slice(spec_slice);
            }

            let t0 = Instant::now();
            istft.push_frames_logmag_phase_par(
                pool,
                spec_slice,
                r1 - r0,
                SOPRANO_STFT_MAG_CLAMP_MAX,
                options.zero_dc_nyquist,
                &mut pcm,
            )?;
            timings.istft_ms += t0.elapsed().as_secs_f64() * 1000.0;
            timings.input_steps_decoded += e - s;
            s = e;
        }

        let t0 = Instant::now();
        istft.flush(&mut pcm);
        timings.istft_ms += t0.elapsed().as_secs_f64() * 1000.0;
        timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        Ok(VocosOutput {
            pcm,
            raw_spec: raw_spec_out,
            timings,
        })
    }
}

/// Incremental streaming Vocos decoder with exact receptive-field overlap and reusable scratch.
pub struct WindowedVocosDecoder {
    projection_dim: usize,
    upscale: usize,
    n_bins: usize,
    n_ctx: usize,
    first_window_steps: usize,
    window_steps: usize,
    first_window_done: bool,
    options: VocosDecodeOptions,
    hidden_states: Vec<f32>,
    emitted_input_steps: usize,
    istft: StreamingIstft,
    scratch: VocosScratch,
    timings: VocosTimings,
}

impl WindowedVocosDecoder {
    /// Creates a streaming decoder configured from `weights`.
    pub fn new(
        weights: &VocosWeights,
        first_window_steps: usize,
        window_steps: usize,
        options: VocosDecodeOptions,
    ) -> SirenResult<Self> {
        if first_window_steps == 0 || window_steps == 0 {
            return Err(SirenError::invalid_use(
                "soprano vocos: window sizes must be >= 1",
            ));
        }
        let cfg = &weights.config;
        let istft = StreamingIstft::new(cfg.n_fft, cfg.hop_length)?;
        Ok(Self {
            projection_dim: cfg.projection_dim,
            upscale: cfg.upscale,
            n_bins: cfg.n_bins,
            n_ctx: context_input_frames(weights),
            first_window_steps,
            window_steps,
            first_window_done: false,
            options,
            hidden_states: Vec::new(),
            emitted_input_steps: 0,
            istft,
            scratch: VocosScratch::default(),
            timings: VocosTimings::default(),
        })
    }

    /// Clears per-chunk streaming state while keeping allocated scratch buffers.
    pub fn reset(&mut self) {
        self.hidden_states.clear();
        self.emitted_input_steps = 0;
        self.first_window_done = false;
        self.istft.reset();
    }

    /// Resets accumulated timings and counters across chunks.
    pub fn reset_timings(&mut self) {
        self.timings.reset();
    }

    /// Returns accumulated timings and counters across all decoded windows.
    #[inline]
    pub fn timings(&self) -> VocosTimings {
        self.timings
    }

    /// Returns the number of hidden-state frames pushed in the current chunk.
    #[inline]
    pub fn hidden_frames(&self) -> usize {
        self.hidden_states.len() / self.projection_dim
    }

    /// Returns the number of input steps already pushed through the ISTFT in the current chunk.
    #[inline]
    pub fn emitted_input_steps(&self) -> usize {
        self.emitted_input_steps
    }

    #[inline]
    fn next_target_window(&self) -> usize {
        if self.first_window_done {
            self.window_steps
        } else {
            self.first_window_steps
        }
    }

    /// Appends one `[projection_dim]` hidden-state frame for the current chunk.
    pub fn push_hidden_state(&mut self, h: &[f32]) -> SirenResult<()> {
        if h.len() != self.projection_dim {
            return Err(SirenError::invalid_use(format!(
                "soprano vocos: hidden state length {} != expected {}",
                h.len(),
                self.projection_dim
            )));
        }
        self.hidden_states.extend_from_slice(h);
        Ok(())
    }

    /// Decodes every full window that has sufficient right-side receptive-field context
    /// and appends finalized PCM samples to `out_pcm`. Returns samples appended.
    pub fn decode_ready(
        &mut self,
        weights: &VocosWeights,
        pool: &CpuPool,
        out_pcm: &mut Vec<f32>,
    ) -> SirenResult<usize> {
        let n_so_far = self.hidden_frames();
        let n_ctx = self.n_ctx;
        let upscale = self.upscale;
        let p_dim = self.projection_dim;
        let row_len = self
            .n_bins
            .checked_mul(2)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: spectrum row overflow"))?;
        let mut appended = 0usize;

        loop {
            let target_win = self.next_target_window();
            let s = self.emitted_input_steps;
            let Some(e) = s.checked_add(target_win) else {
                break;
            };
            let Some(b) = e.checked_add(n_ctx) else {
                break;
            };
            if n_so_far <= b {
                break;
            }
            let t_win = Instant::now();
            let a = s.saturating_sub(n_ctx);
            let n_win = b - a + 1;

            run_vocos_window(
                weights,
                pool,
                &self.hidden_states[a * p_dim..(b + 1) * p_dim],
                n_win,
                &mut self.scratch,
                &mut self.timings,
            )?;

            let r0 = upscale * (s - a);
            let r1 = upscale * (e - a);
            let t0 = Instant::now();
            appended += self.istft.push_frames_logmag_phase_par(
                pool,
                &self.scratch.raw_spec[r0 * row_len..r1 * row_len],
                r1 - r0,
                SOPRANO_STFT_MAG_CLAMP_MAX,
                self.options.zero_dc_nyquist,
                out_pcm,
            )?;
            self.timings.istft_ms += t0.elapsed().as_secs_f64() * 1000.0;
            self.timings.total_ms += t_win.elapsed().as_secs_f64() * 1000.0;
            self.timings.input_steps_decoded += target_win;

            self.emitted_input_steps = e;
            self.first_window_done = true;
        }

        Ok(appended)
    }

    /// Decodes all remaining frames of the current chunk, flushes the streaming ISTFT,
    /// and resets per-chunk streaming state (keeping allocated scratch buffers and timings).
    /// Returns the number of PCM samples appended.
    pub fn finish(
        &mut self,
        weights: &VocosWeights,
        pool: &CpuPool,
        out_pcm: &mut Vec<f32>,
    ) -> SirenResult<usize> {
        let n_so_far = self.hidden_frames();
        if n_so_far < 2 {
            self.reset();
            return Ok(0);
        }

        let n_ctx = self.n_ctx;
        let upscale = self.upscale;
        let p_dim = self.projection_dim;
        let row_len = self
            .n_bins
            .checked_mul(2)
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: spectrum row overflow"))?;
        let min_chunk = n_ctx
            .checked_mul(2)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| SirenError::invalid_use("soprano vocos: context window overflow"))?;
        let max_chunk = SOPRANO_VOCOS_MAX_CHUNK_FRAMES.max(min_chunk);
        let mut appended = 0usize;

        while self.emitted_input_steps < n_so_far - 1 {
            let t_win = Instant::now();
            let s = self.emitted_input_steps;
            let a = s.saturating_sub(n_ctx);
            let fits_last = n_so_far - a <= max_chunk;
            let e = if fits_last {
                n_so_far - 1
            } else {
                let max_step = max_chunk.saturating_sub(2 * n_ctx + 1).max(1);
                (s + max_step).min(n_so_far - 1)
            };
            let b = (e + n_ctx).min(n_so_far - 1);
            let is_last_emit = e == n_so_far - 1;
            let n_win = b - a + 1;

            run_vocos_window(
                weights,
                pool,
                &self.hidden_states[a * p_dim..(b + 1) * p_dim],
                n_win,
                &mut self.scratch,
                &mut self.timings,
            )?;

            let r0 = upscale * (s - a);
            let r1 = upscale * (e - a) + usize::from(is_last_emit);
            let t0 = Instant::now();
            appended += self.istft.push_frames_logmag_phase_par(
                pool,
                &self.scratch.raw_spec[r0 * row_len..r1 * row_len],
                r1 - r0,
                SOPRANO_STFT_MAG_CLAMP_MAX,
                self.options.zero_dc_nyquist,
                out_pcm,
            )?;
            self.timings.istft_ms += t0.elapsed().as_secs_f64() * 1000.0;
            self.timings.total_ms += t_win.elapsed().as_secs_f64() * 1000.0;
            self.timings.input_steps_decoded += e - s;

            self.emitted_input_steps = e;
            self.first_window_done = true;
        }

        let t0 = Instant::now();
        appended += self.istft.flush(out_pcm);
        let flush_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.timings.istft_ms += flush_ms;
        self.timings.total_ms += flush_ms;
        self.reset();

        Ok(appended)
    }
}
