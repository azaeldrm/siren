//! Teacher-forced per-layer and output diagnostics for Soprano.
//!
//! Privacy: never logs spoken text, normalized text, or phonemes — only
//! numeric indices, shapes, counts, timings, and error metrics.

use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use siren_core::package::Package;
use siren_core::sentences::split_sentences;
use siren_core::wav::{float_to_pcm16, write_pcm16_wav_file};
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::kernels::QuantizedMatrix;

use crate::teacher_trace::{
    TraceReader, TraceWriter, compare_vecs, emit_stage_metrics, fmt_f64, fmt_opt_f64,
};
use crate::{TeacherDiagConfig, TeacherDiagMode};

use super::lm::{
    SOPRANO_MAX_CHUNK_CHARS, SOPRANO_MAX_PROMPT_TEXT_TOKENS, SopranoLmSession,
    SopranoSamplingConfig, build_prompt_tokens, normalize_for_soprano, split_soprano_chunks,
    step_budget,
};
use super::vocos::{VocosDecodeOptions, VocosDecoder};
use super::weights::{SOPRANO_SAMPLE_RATE, SOPRANO_SAMPLES_PER_STEP, SopranoAssets};

const FAMILY_TAG_SOPRANO: u32 = 2;
const MAX_REPORTED_FLIPS: usize = 20;

/// Applies the exact repetition penalty used by `SopranoLmSession::sample_next_token`
/// and returns `(top1_id, top1_val, top2_id, top2_val)` with strict-`>` tie-breaking.
fn apply_rep_penalty_and_top2(
    raw_logits: &[f32],
    prompt_tokens: &[i32],
    gen_tokens: &[i32],
    cfg: SopranoSamplingConfig,
    penalty_buf: &mut [f32],
    seen_stamp: &mut [u32],
    stamp_gen: &mut u32,
) -> (i32, f32, i32, f32) {
    let vocab_size = raw_logits.len();
    let use_penalty = cfg.repetition_penalty.is_finite()
        && cfg.repetition_penalty > 0.0
        && (cfg.repetition_penalty - 1.0).abs() > f32::EPSILON;

    let logits: &[f32] = if use_penalty {
        penalty_buf[..vocab_size].copy_from_slice(raw_logits);
        *stamp_gen = stamp_gen.wrapping_add(1);
        if *stamp_gen == 0 {
            seen_stamp.fill(0);
            *stamp_gen = 1;
        }
        let stamp = *stamp_gen;
        let penalty = cfg.repetition_penalty;
        let prompt_len = if cfg.penalty_include_prompt {
            prompt_tokens.len()
        } else {
            0
        };
        let gen_len = gen_tokens.len();
        let total = prompt_len + gen_len;
        let skip = if cfg.penalty_last_n == 0 || cfg.penalty_last_n >= total {
            0
        } else {
            total - cfg.penalty_last_n
        };

        if cfg.penalty_include_prompt && skip < prompt_len {
            for &tok in &prompt_tokens[skip..] {
                let idx = tok as usize;
                if idx < vocab_size && seen_stamp[idx] != stamp {
                    seen_stamp[idx] = stamp;
                    let v = &mut penalty_buf[idx];
                    if *v > 0.0 {
                        *v /= penalty;
                    } else {
                        *v *= penalty;
                    }
                }
            }
        }
        let gen_skip = skip.saturating_sub(prompt_len);
        if gen_skip < gen_len {
            for &tok in &gen_tokens[gen_skip..] {
                let idx = tok as usize;
                if idx < vocab_size && seen_stamp[idx] != stamp {
                    seen_stamp[idx] = stamp;
                    let v = &mut penalty_buf[idx];
                    if *v > 0.0 {
                        *v /= penalty;
                    } else {
                        *v *= penalty;
                    }
                }
            }
        }
        &penalty_buf[..vocab_size]
    } else {
        raw_logits
    };

    let mut top1_id = 0usize;
    let mut top1_val = f32::NEG_INFINITY;
    let mut top2_id = 0usize;
    let mut top2_val = f32::NEG_INFINITY;
    for (i, &val) in logits.iter().enumerate() {
        if val > top1_val {
            top2_val = top1_val;
            top2_id = top1_id;
            top1_val = val;
            top1_id = i;
        } else if val > top2_val {
            top2_val = val;
            top2_id = i;
        }
    }
    (top1_id as i32, top1_val, top2_id as i32, top2_val)
}

struct SopranoTrace {
    sample_rate: u32,
    n_layers: u32,
    d_model: u32,
    vocab_size: u32,
    stop_id: i32,
    n_hid: u32,
    prompt_tokens: Vec<i32>,
    gen_tokens: Vec<i32>,
    prefill_layers: Vec<f32>,
    step0_layers: Vec<f32>,
    pc_top1_id: Vec<i32>,
    pc_top1_val: Vec<f32>,
    pc_top2_id: Vec<i32>,
    pc_top2_val: Vec<f32>,
    step0_logits: Vec<f32>,
    audio_hidden: Vec<f32>,
    pcm_f32: Vec<f32>,
}

impl SopranoTrace {
    fn write_to(&self, path: &Path) -> SirenResult<()> {
        let mut w = TraceWriter::new(FAMILY_TAG_SOPRANO);
        w.write_u32(self.sample_rate);
        w.write_u32(self.n_layers);
        w.write_u32(self.d_model);
        w.write_u32(self.vocab_size);
        w.write_i32(self.stop_id);
        w.write_u32(self.n_hid);
        w.write_i32_slice(&self.prompt_tokens);
        w.write_i32_slice(&self.gen_tokens);
        w.write_f32_slice(&self.prefill_layers);
        w.write_f32_slice(&self.step0_layers);
        w.write_i32_slice(&self.pc_top1_id);
        w.write_f32_slice(&self.pc_top1_val);
        w.write_i32_slice(&self.pc_top2_id);
        w.write_f32_slice(&self.pc_top2_val);
        w.write_f32_slice(&self.step0_logits);
        w.write_f32_slice(&self.audio_hidden);
        w.write_f32_slice(&self.pcm_f32);
        w.finish_to_file(path)
    }

    fn read_from(path: &Path) -> SirenResult<Self> {
        let bytes = fs::read(path).map_err(|e| {
            SirenError::model_invalid(format!("failed to read {}: {e}", path.display()))
        })?;
        let mut r = TraceReader::new(&bytes, FAMILY_TAG_SOPRANO)?;
        let sample_rate = r.read_u32()?;
        let n_layers = r.read_u32()?;
        let d_model = r.read_u32()?;
        let vocab_size = r.read_u32()?;
        let stop_id = r.read_i32()?;
        let n_hid = r.read_u32()?;
        let prompt_tokens = r.read_i32_vec()?;
        let gen_tokens = r.read_i32_vec()?;
        let prefill_layers = r.read_f32_vec()?;
        let step0_layers = r.read_f32_vec()?;
        let pc_top1_id = r.read_i32_vec()?;
        let pc_top1_val = r.read_f32_vec()?;
        let pc_top2_id = r.read_i32_vec()?;
        let pc_top2_val = r.read_f32_vec()?;
        let step0_logits = r.read_f32_vec()?;
        let audio_hidden = r.read_f32_vec()?;
        let pcm_f32 = r.read_f32_vec()?;
        r.finish()?;
        let check_len = |name: &str, actual: usize, expected: u64| -> SirenResult<()> {
            if (actual as u64) != expected {
                return Err(SirenError::invalid_use(format!(
                    "soprano teacher-check: malformed trace {name} len {actual} != expected {expected}"
                )));
            }
            Ok(())
        };
        let mul = |a: u32, b: u32| u64::from(a).saturating_mul(u64::from(b));
        let n_gen = gen_tokens.len() as u64;
        check_len(
            "prefill_layers",
            prefill_layers.len(),
            mul(n_layers, d_model),
        )?;
        if !step0_layers.is_empty() {
            check_len("step0_layers", step0_layers.len(), mul(n_layers, d_model))?;
        }
        check_len("pc_top1_id", pc_top1_id.len(), n_gen)?;
        check_len("pc_top1_val", pc_top1_val.len(), n_gen)?;
        check_len("pc_top2_id", pc_top2_id.len(), n_gen)?;
        check_len("pc_top2_val", pc_top2_val.len(), n_gen)?;
        check_len("step0_logits", step0_logits.len(), u64::from(vocab_size))?;
        check_len("audio_hidden", audio_hidden.len(), mul(n_hid, d_model))?;

        Ok(Self {
            sample_rate,
            n_layers,
            d_model,
            vocab_size,
            stop_id,
            n_hid,
            prompt_tokens,
            gen_tokens,
            prefill_layers,
            step0_layers,
            pc_top1_id,
            pc_top1_val,
            pc_top2_id,
            pc_top2_val,
            step0_logits,
            audio_hidden,
            pcm_f32,
        })
    }
}

fn first_prompt_from_text_file(assets: &SopranoAssets, text_file: &Path) -> SirenResult<Vec<i32>> {
    let raw = fs::read_to_string(text_file).map_err(|e| {
        SirenError::model_invalid(format!("failed to read {}: {e}", text_file.display()))
    })?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SirenError::invalid_use("teacher-check: empty text file"));
    }
    let spans = split_sentences(trimmed);
    let first_sent = spans
        .into_iter()
        .map(|sp| sp.slice(trimmed).trim())
        .find(|s| !s.is_empty())
        .unwrap_or(trimmed);
    let (prepared, _) = normalize_for_soprano(first_sent);
    if prepared.is_empty() {
        return Err(SirenError::input("teacher-check: no speakable text"));
    }
    let chunks = split_soprano_chunks(
        &prepared,
        &assets.tokenizer,
        SOPRANO_MAX_CHUNK_CHARS,
        SOPRANO_MAX_PROMPT_TEXT_TOKENS,
    );
    let first_chunk = chunks
        .into_iter()
        .find(|c| !c.trim().is_empty())
        .ok_or_else(|| SirenError::input("teacher-check: empty chunk"))?;
    build_prompt_tokens(assets, &first_chunk)
}

fn run_dump(
    assets: &SopranoAssets,
    pool: &CpuPool,
    trace_path: &Path,
    text_file: &Path,
) -> SirenResult<()> {
    let t0 = Instant::now();
    let prompt_tokens = first_prompt_from_text_file(assets, text_file)?;
    let sampling = SopranoSamplingConfig::publisher_default();
    let cfg = &assets.backbone_config;
    let d = cfg.d_model;
    let vocab = cfg.vocab_size;
    let ctx_len = cfg.context_length;
    let n_layers = assets.backbone.n_layers();

    let text_tok_len = prompt_tokens.len().saturating_sub(3);
    let max_steps = step_budget(text_tok_len, prompt_tokens.len(), ctx_len);
    let kv_cap = prompt_tokens.len().saturating_add(max_steps).min(ctx_len);

    let mut cache = assets.backbone.new_kv_cache_with_capacity(kv_cap);
    let mut scratch = assets.backbone.new_scratch(prompt_tokens.len());
    let mut q8_act = QuantizedMatrix::new();
    let mut emb_buf = vec![0.0f32; prompt_tokens.len() * d];
    for (i, &tok) in prompt_tokens.iter().enumerate() {
        assets
            .token_embd
            .lookup_row(tok as usize, &mut emb_buf[i * d..(i + 1) * d])?;
    }

    let mut h_next = vec![0.0f32; d];
    let mut prefill_layers = Vec::with_capacity(n_layers * d);
    {
        let mut hook = |_layer_idx: usize, last_h: &[f32]| {
            prefill_layers.extend_from_slice(last_h);
        };
        assets.backbone.forward_last_with_layer_hook(
            pool,
            &emb_buf,
            prompt_tokens.len(),
            &mut cache,
            &mut scratch,
            &mut h_next,
            &mut hook,
        )?;
    }

    let mut logits_buf = vec![0.0f32; vocab];
    assets.output_proj().linear_with_bias_scratch(
        pool,
        &h_next,
        None,
        1,
        &mut logits_buf,
        &mut q8_act,
    )?;
    let step0_logits = logits_buf.clone();

    let mut penalty_buf = vec![0.0f32; vocab];
    let mut seen_stamp = vec![0u32; vocab];
    let mut stamp_gen = 0u32;

    let mut gen_tokens = Vec::with_capacity(max_steps);
    let mut pc_top1_id = Vec::with_capacity(max_steps);
    let mut pc_top1_val = Vec::with_capacity(max_steps);
    let mut pc_top2_id = Vec::with_capacity(max_steps);
    let mut pc_top2_val = Vec::with_capacity(max_steps);
    let mut audio_hidden = Vec::with_capacity(max_steps * d);
    let mut step0_layers = Vec::with_capacity(n_layers * d);

    for step_idx in 0..max_steps {
        let (t1_id, t1_val, t2_id, t2_val) = apply_rep_penalty_and_top2(
            &logits_buf,
            &prompt_tokens,
            &gen_tokens,
            sampling,
            &mut penalty_buf,
            &mut seen_stamp,
            &mut stamp_gen,
        );
        pc_top1_id.push(t1_id);
        pc_top1_val.push(t1_val);
        pc_top2_id.push(t2_id);
        pc_top2_val.push(t2_val);
        gen_tokens.push(t1_id);

        if t1_id == assets.special_tokens.stop_id || cache.pos() >= kv_cap {
            break;
        }
        audio_hidden.extend_from_slice(&h_next);

        assets
            .token_embd
            .lookup_row(t1_id as usize, &mut emb_buf[..d])?;
        if step_idx == 0 {
            let mut hook = |_layer_idx: usize, last_h: &[f32]| {
                step0_layers.extend_from_slice(last_h);
            };
            assets.backbone.forward_last_with_layer_hook(
                pool,
                &emb_buf[..d],
                1,
                &mut cache,
                &mut scratch,
                &mut h_next,
                &mut hook,
            )?;
        } else {
            assets.backbone.forward_last(
                pool,
                &emb_buf[..d],
                1,
                &mut cache,
                &mut scratch,
                &mut h_next,
            )?;
        }
        assets.output_proj().linear_with_bias_scratch(
            pool,
            &h_next,
            None,
            1,
            &mut logits_buf,
            &mut q8_act,
        )?;
    }

    let n_hid = audio_hidden.len() / d;
    let pcm_f32 = if n_hid >= 2 {
        VocosDecoder::decode_all(
            &assets.vocos,
            pool,
            &audio_hidden,
            n_hid,
            VocosDecodeOptions::default(),
            false,
        )?
        .pcm
    } else {
        Vec::new()
    };

    let trace = SopranoTrace {
        sample_rate: SOPRANO_SAMPLE_RATE as u32,
        n_layers: n_layers as u32,
        d_model: d as u32,
        vocab_size: vocab as u32,
        stop_id: assets.special_tokens.stop_id,
        n_hid: n_hid as u32,
        prompt_tokens,
        gen_tokens,
        prefill_layers,
        step0_layers,
        pc_top1_id,
        pc_top1_val,
        pc_top2_id,
        pc_top2_val,
        step0_logits,
        audio_hidden,
        pcm_f32,
    };
    trace.write_to(trace_path)?;

    println!(
        "{{\"teacher_check\":true,\"mode\":\"dump\",\"family\":\"soprano\",\"prompt_tokens\":{},\"gen_tokens\":{},\"n_hid\":{},\"pcm_samples\":{},\"sample_rate\":{},\"elapsed_ms\":{:.3}}}",
        trace.prompt_tokens.len(),
        trace.gen_tokens.len(),
        trace.n_hid,
        trace.pcm_f32.len(),
        trace.sample_rate,
        t0.elapsed().as_secs_f64() * 1000.0,
    );
    let _ = io::stdout().flush();
    Ok(())
}

fn run_verify(
    assets: &SopranoAssets,
    pool: &CpuPool,
    trace_path: &Path,
    out_wav: Option<&Path>,
) -> SirenResult<()> {
    let t0 = Instant::now();
    let trace = SopranoTrace::read_from(trace_path)?;
    let cfg = &assets.backbone_config;
    let d = cfg.d_model;
    let vocab = cfg.vocab_size;
    let n_layers = assets.backbone.n_layers();

    if trace.d_model as usize != d
        || trace.vocab_size as usize != vocab
        || trace.n_layers as usize != n_layers
        || trace.sample_rate as i32 != SOPRANO_SAMPLE_RATE
    {
        return Err(SirenError::bad_file(
            "soprano teacher-check: trace dimensions do not match loaded model",
        ));
    }

    let sampling = SopranoSamplingConfig::publisher_default();
    let total_steps = trace.gen_tokens.len();
    let n_hid = trace.n_hid as usize;
    let kv_cap = trace
        .prompt_tokens
        .len()
        .saturating_add(total_steps)
        .max(trace.prompt_tokens.len())
        .min(cfg.context_length);

    let mut cache = assets.backbone.new_kv_cache_with_capacity(kv_cap);
    let mut scratch = assets.backbone.new_scratch(trace.prompt_tokens.len());
    let mut q8_act = QuantizedMatrix::new();
    let mut emb_buf = vec![0.0f32; trace.prompt_tokens.len() * d];
    for (i, &tok) in trace.prompt_tokens.iter().enumerate() {
        assets
            .token_embd
            .lookup_row(tok as usize, &mut emb_buf[i * d..(i + 1) * d])?;
    }

    // 1. Prefill per-layer check.
    let mut h_next = vec![0.0f32; d];
    let mut prefill_layers = Vec::with_capacity(n_layers * d);
    {
        let mut hook = |_layer_idx: usize, last_h: &[f32]| {
            prefill_layers.extend_from_slice(last_h);
        };
        assets.backbone.forward_last_with_layer_hook(
            pool,
            &emb_buf,
            trace.prompt_tokens.len(),
            &mut cache,
            &mut scratch,
            &mut h_next,
            &mut hook,
        )?;
    }
    for il in 0..n_layers {
        let m = compare_vecs(
            &trace.prefill_layers[il * d..(il + 1) * d],
            &prefill_layers[il * d..(il + 1) * d],
        )?;
        emit_stage_metrics(&format!("prefill_layer_{il}"), &m, false);
    }

    let mut logits_buf = vec![0.0f32; vocab];
    assets.output_proj().linear_with_bias_scratch(
        pool,
        &h_next,
        None,
        1,
        &mut logits_buf,
        &mut q8_act,
    )?;
    let s0_m = compare_vecs(&trace.step0_logits, &logits_buf)?;
    emit_stage_metrics("step0_logits", &s0_m, false);

    // 2. Teacher-forced LM decode loop.
    let mut penalty_buf = vec![0.0f32; vocab];
    let mut seen_stamp = vec![0u32; vocab];
    let mut stamp_gen = 0u32;
    let mut step0_layers = Vec::with_capacity(n_layers * d);
    let mut dev_hidden = Vec::with_capacity(n_hid * d);

    let mut argmax_matches = 0usize;
    let mut max_top1_val_err = 0.0f64;
    let mut min_pc_margin = f64::INFINITY;
    let mut flips_count = 0usize;
    let mut flips_json: Vec<String> = Vec::new();

    for t in 0..total_steps {
        let (dev_t1_id, dev_t1_val, _dev_t2_id, dev_t2_val) = apply_rep_penalty_and_top2(
            &logits_buf,
            &trace.prompt_tokens,
            &trace.gen_tokens[..t],
            sampling,
            &mut penalty_buf,
            &mut seen_stamp,
            &mut stamp_gen,
        );
        let pc_t1_id = trace.pc_top1_id[t];
        let pc_t1_val = trace.pc_top1_val[t];
        let pc_t2_val = trace.pc_top2_val[t];
        let pc_margin = f64::from(pc_t1_val) - f64::from(pc_t2_val);
        if pc_margin < min_pc_margin {
            min_pc_margin = pc_margin;
        }
        let val_err = (f64::from(dev_t1_val) - f64::from(pc_t1_val)).abs();
        if val_err > max_top1_val_err {
            max_top1_val_err = val_err;
        }
        if dev_t1_id == pc_t1_id {
            argmax_matches += 1;
        } else {
            flips_count += 1;
            if flips_json.len() < MAX_REPORTED_FLIPS {
                let dev_diff = f64::from(dev_t1_val) - f64::from(dev_t2_val);
                flips_json.push(format!(
                    "{{\"step\":{},\"pc_margin\":{},\"dev_diff\":{}}}",
                    t,
                    fmt_f64(pc_margin, true),
                    fmt_f64(dev_diff, true),
                ));
            }
        }

        let tf_tok = trace.gen_tokens[t];
        if tf_tok == trace.stop_id || cache.pos() >= kv_cap {
            break;
        }
        if dev_hidden.len() / d < n_hid {
            dev_hidden.extend_from_slice(&h_next);
        }

        assets
            .token_embd
            .lookup_row(tf_tok as usize, &mut emb_buf[..d])?;
        if t == 0 {
            let mut hook = |_layer_idx: usize, last_h: &[f32]| {
                step0_layers.extend_from_slice(last_h);
            };
            assets.backbone.forward_last_with_layer_hook(
                pool,
                &emb_buf[..d],
                1,
                &mut cache,
                &mut scratch,
                &mut h_next,
                &mut hook,
            )?;
        } else {
            assets.backbone.forward_last(
                pool,
                &emb_buf[..d],
                1,
                &mut cache,
                &mut scratch,
                &mut h_next,
            )?;
        }
        assets.output_proj().linear_with_bias_scratch(
            pool,
            &h_next,
            None,
            1,
            &mut logits_buf,
            &mut q8_act,
        )?;
    }

    if !trace.step0_layers.is_empty() && !step0_layers.is_empty() {
        for il in 0..n_layers {
            let m = compare_vecs(
                &trace.step0_layers[il * d..(il + 1) * d],
                &step0_layers[il * d..(il + 1) * d],
            )?;
            emit_stage_metrics(&format!("step0_layer_{il}"), &m, false);
        }
    }

    if dev_hidden.len() == trace.audio_hidden.len() {
        let hm = compare_vecs(&trace.audio_hidden, &dev_hidden)?;
        emit_stage_metrics("lm_hidden", &hm, false);
    }

    println!(
        "{{\"teacher_check\":true,\"stage\":\"lm_teacher_forced\",\"argmax_matches\":{},\"total_steps\":{},\"flips_count\":{},\"max_top1_val_err\":{},\"min_pc_margin\":{},\"flips\":[{}]}}",
        argmax_matches,
        total_steps,
        flips_count,
        fmt_f64(max_top1_val_err, true),
        fmt_f64(min_pc_margin, true),
        flips_json.join(","),
    );

    // 3. Teacher-forced Vocos check (feeding PC's exact audio_hidden).
    let dev_pcm = if n_hid >= 2 {
        VocosDecoder::decode_all(
            &assets.vocos,
            pool,
            &trace.audio_hidden,
            n_hid,
            VocosDecodeOptions::default(),
            false,
        )?
        .pcm
    } else {
        Vec::new()
    };
    let am = compare_vecs(&trace.pcm_f32, &dev_pcm)?;
    emit_stage_metrics("vocos_audio", &am, true);

    if let Some(wav_path) = out_wav {
        if let Some(parent) = wav_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                SirenError::internal(format!("failed to create {}: {e}", parent.display()))
            })?;
        }
        let pcm16: Vec<i16> = dev_pcm.iter().map(|&s| float_to_pcm16(s)).collect();
        write_pcm16_wav_file(wav_path, &pcm16, trace.sample_rate as i32)?;
    }

    // 4. Free-running diagnostic.
    let text_tok_len = trace.prompt_tokens.len().saturating_sub(3);
    let max_steps = step_budget(text_tok_len, trace.prompt_tokens.len(), cfg.context_length);
    let fr_kv_cap = trace
        .prompt_tokens
        .len()
        .saturating_add(max_steps)
        .min(cfg.context_length);
    let mut fr_session = SopranoLmSession::prefill_with_capacity(
        assets,
        pool,
        &trace.prompt_tokens,
        sampling,
        fr_kv_cap,
    )?;
    let mut fr_h = vec![0.0f32; d];
    let mut fr_n_hid = 0usize;
    for _ in 0..max_steps {
        match fr_session.step_into(assets, pool, &mut fr_h)? {
            Some(_) => fr_n_hid += 1,
            None => break,
        }
    }
    let fr_tokens = fr_session.gen_tokens();
    let overlap = fr_tokens.len().min(total_steps);
    let mut first_diff: i32 = -1;
    for t in 0..overlap {
        if fr_tokens[t] != trace.gen_tokens[t] {
            first_diff = t as i32;
            break;
        }
    }
    if first_diff < 0 && fr_tokens.len() != total_steps {
        first_diff = overlap as i32;
    }
    let pc_margin_at_diff = if first_diff >= 0 && (first_diff as usize) < total_steps {
        let idx = first_diff as usize;
        Some(f64::from(trace.pc_top1_val[idx]) - f64::from(trace.pc_top2_val[idx]))
    } else {
        None
    };
    let len_diff_ms = (fr_n_hid as f64 - n_hid as f64)
        * (SOPRANO_SAMPLES_PER_STEP as f64 * 1000.0 / f64::from(trace.sample_rate));
    println!(
        "{{\"teacher_check\":true,\"stage\":\"free_running\",\"pc_tokens\":{},\"dev_tokens\":{},\"first_token_diff_step\":{},\"pc_margin_at_first_diff\":{},\"len_diff_ms\":{:.3}}}",
        total_steps,
        fr_tokens.len(),
        first_diff,
        fmt_opt_f64(pc_margin_at_diff, true),
        len_diff_ms,
    );

    println!(
        "{{\"teacher_check\":true,\"stage\":\"summary\",\"family\":\"soprano\",\"total_steps\":{},\"n_hid\":{},\"sample_rate\":{},\"elapsed_ms\":{:.3}}}",
        total_steps,
        n_hid,
        trace.sample_rate,
        t0.elapsed().as_secs_f64() * 1000.0,
    );
    let _ = io::stdout().flush();
    Ok(())
}

/// Entry point for `siren-cli teacher-check` on this model family.
pub fn run_teacher_diag(cfg: &TeacherDiagConfig, package: &Package) -> SirenResult<()> {
    let assets = SopranoAssets::load_package(package)?;
    let threads = cfg.threads.clamp(1, 8) as usize;
    let pool = CpuPool::new(threads);
    match &cfg.mode {
        TeacherDiagMode::Dump {
            trace_path,
            text_file,
        } => run_dump(&assets, &pool, trace_path, text_file),
        TeacherDiagMode::Verify {
            trace_path,
            out_wav,
        } => run_verify(&assets, &pool, trace_path, out_wav.as_deref()),
    }
}
