//! Teacher-forced per-layer and output diagnostics for Phonon.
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
use siren_cpu::transformer::KvCache;

use crate::teacher_trace::{
    TraceReader, TraceWriter, compare_vecs, emit_stage_metrics, fmt_f64, fmt_opt_f64,
};
use crate::{TeacherDiagConfig, TeacherDiagMode};

use super::mimi::MimiState;
use super::model::{
    PHONON_DEFAULT_SEED, PHONON_DEFAULT_TEMP, PHONON_FRAME_RATE, PHONON_MAX_CHUNK_TOKENS,
    chunk_budget, count_words, decode_tokens_text, frames_after_eos, normalize_for_phonon,
    sample_gaussian_noise, split_chunks,
};
use super::seanet::{transpose_ct_to_tc, transpose_tc_to_ct};
use super::weights::PhononAssets;

const FAMILY_TAG_PHONON: u32 = 1;

struct PhononTrace {
    sample_rate: u32,
    n_layers: u32,
    d_model: u32,
    latent_dim: u32,
    n_mimi_layers: u32,
    d_mimi: u32,
    n_voice: u32,
    n_steps_gen: u32,
    n_frames_kept: u32,
    frames_after: u32,
    seed: u64,
    noise_std: f32,
    eos_threshold: f32,
    eos_step: i32,
    voice_emb: Vec<f32>,
    prompt_tokens: Vec<i32>,
    prefill_layers: Vec<f32>,
    step0_layers: Vec<f32>,
    backbone_h: Vec<f32>,
    eos_scores: Vec<f32>,
    flow_noise: Vec<f32>,
    latents: Vec<f32>,
    mimi_tfm_layers: Vec<f32>,
    pcm_f32: Vec<f32>,
}

impl PhononTrace {
    fn write_to(&self, path: &Path) -> SirenResult<()> {
        let mut w = TraceWriter::new(FAMILY_TAG_PHONON);
        w.write_u32(self.sample_rate);
        w.write_u32(self.n_layers);
        w.write_u32(self.d_model);
        w.write_u32(self.latent_dim);
        w.write_u32(self.n_mimi_layers);
        w.write_u32(self.d_mimi);
        w.write_u32(self.n_voice);
        w.write_u32(self.n_steps_gen);
        w.write_u32(self.n_frames_kept);
        w.write_u32(self.frames_after);
        w.write_u64(self.seed);
        w.write_f32(self.noise_std);
        w.write_f32(self.eos_threshold);
        w.write_u32(self.eos_step as u32);
        w.write_f32_slice(&self.voice_emb);
        w.write_i32_slice(&self.prompt_tokens);
        w.write_f32_slice(&self.prefill_layers);
        w.write_f32_slice(&self.step0_layers);
        w.write_f32_slice(&self.backbone_h);
        w.write_f32_slice(&self.eos_scores);
        w.write_f32_slice(&self.flow_noise);
        w.write_f32_slice(&self.latents);
        w.write_f32_slice(&self.mimi_tfm_layers);
        w.write_f32_slice(&self.pcm_f32);
        w.finish_to_file(path)
    }

    fn read_from(path: &Path) -> SirenResult<Self> {
        let bytes = fs::read(path).map_err(|e| {
            SirenError::model_invalid(format!("failed to read {}: {e}", path.display()))
        })?;
        let mut r = TraceReader::new(&bytes, FAMILY_TAG_PHONON)?;
        let sample_rate = r.read_u32()?;
        let n_layers = r.read_u32()?;
        let d_model = r.read_u32()?;
        let latent_dim = r.read_u32()?;
        let n_mimi_layers = r.read_u32()?;
        let d_mimi = r.read_u32()?;
        let n_voice = r.read_u32()?;
        let n_steps_gen = r.read_u32()?;
        let n_frames_kept = r.read_u32()?;
        let frames_after = r.read_u32()?;
        let seed = r.read_u64()?;
        let noise_std = r.read_f32()?;
        let eos_threshold = r.read_f32()?;
        let eos_step = r.read_u32()? as i32;
        let voice_emb = r.read_f32_vec()?;
        let prompt_tokens = r.read_i32_vec()?;
        let prefill_layers = r.read_f32_vec()?;
        let step0_layers = r.read_f32_vec()?;
        let backbone_h = r.read_f32_vec()?;
        let eos_scores = r.read_f32_vec()?;
        let flow_noise = r.read_f32_vec()?;
        let latents = r.read_f32_vec()?;
        let mimi_tfm_layers = r.read_f32_vec()?;
        let pcm_f32 = r.read_f32_vec()?;
        r.finish()?;
        let check_len = |name: &str, actual: usize, expected: u64| -> SirenResult<()> {
            if (actual as u64) != expected {
                return Err(SirenError::invalid_use(format!(
                    "phonon teacher-check: malformed trace {name} len {actual} != expected {expected}"
                )));
            }
            Ok(())
        };
        let mul = |a: u32, b: u32| u64::from(a).saturating_mul(u64::from(b));
        check_len("voice_emb", voice_emb.len(), mul(n_voice, d_model))?;
        check_len(
            "prefill_layers",
            prefill_layers.len(),
            mul(n_layers, d_model),
        )?;
        if n_steps_gen > 1 {
            check_len("step0_layers", step0_layers.len(), mul(n_layers, d_model))?;
        }
        check_len("backbone_h", backbone_h.len(), mul(n_steps_gen, d_model))?;
        check_len("eos_scores", eos_scores.len(), u64::from(n_steps_gen))?;
        check_len("flow_noise", flow_noise.len(), mul(n_steps_gen, latent_dim))?;
        check_len("latents", latents.len(), mul(n_steps_gen, latent_dim))?;
        if n_frames_kept > 0 {
            check_len(
                "mimi_tfm_layers",
                mimi_tfm_layers.len(),
                mul(n_mimi_layers, d_mimi),
            )?;
        }
        if n_frames_kept > n_steps_gen {
            return Err(SirenError::invalid_use(format!(
                "phonon teacher-check: malformed trace n_frames_kept {n_frames_kept} > n_steps_gen {n_steps_gen}"
            )));
        }

        Ok(Self {
            sample_rate,
            n_layers,
            d_model,
            latent_dim,
            n_mimi_layers,
            d_mimi,
            n_voice,
            n_steps_gen,
            n_frames_kept,
            frames_after,
            seed,
            noise_std,
            eos_threshold,
            eos_step,
            voice_emb,
            prompt_tokens,
            prefill_layers,
            step0_layers,
            backbone_h,
            eos_scores,
            flow_noise,
            latents,
            mimi_tfm_layers,
            pcm_f32,
        })
    }
}

fn lookup_text_bos(assets: &PhononAssets, tokens: &[i32]) -> SirenResult<Vec<f32>> {
    let d = assets.config.d_model;
    let mut buf = Vec::with_capacity((tokens.len() + 1) * d);
    for &id in tokens {
        if id < 0 || (id as usize) >= assets.vocab_size {
            return Err(SirenError::invalid_use(format!(
                "phonon teacher-check: token id {id} out of vocab range {}",
                assets.vocab_size
            )));
        }
        let off = (id as usize) * d;
        buf.extend_from_slice(&assets.token_embd[off..off + d]);
    }
    buf.extend_from_slice(&assets.audio_bos);
    Ok(buf)
}

fn prefill_voice_kv(
    assets: &PhononAssets,
    pool: &CpuPool,
    voice_data: &[f32],
    n_voice: usize,
) -> SirenResult<KvCache> {
    let mut kv = assets.backbone.new_kv_cache();
    let mut scratch = assets.backbone.new_scratch(n_voice.max(1));
    let mut dummy = vec![0.0f32; assets.config.d_model];
    assets
        .backbone
        .forward_last(pool, voice_data, n_voice, &mut kv, &mut scratch, &mut dummy)?;
    Ok(kv)
}

fn decode_mimi_with_hook(
    assets: &PhononAssets,
    pool: &CpuPool,
    latents_kept: &[f32],
    n_frames_kept: usize,
) -> SirenResult<(Vec<f32>, Vec<f32>)> {
    let ldim = assets.config.latent_dim;
    let d_mimi = assets.mimi.d_model();
    let n_mimi_layers = assets.mimi.transformer().n_layers();
    let mut mimi_state: MimiState = assets.mimi.new_state();
    let mut audio = Vec::with_capacity(n_frames_kept * assets.mimi.samples_per_frame());
    let mut mimi_tfm_layers = Vec::with_capacity(n_mimi_layers * d_mimi);

    let (first_frames, later_frames) = super::family::effective_group_sizes();
    let mut off = 0usize;
    let mut first_group = true;
    while off < n_frames_kept {
        let group = if first_group {
            first_frames
        } else {
            later_frames
        };
        let take = (n_frames_kept - off).min(group);
        let feats = &latents_kept[off * ldim..(off + take) * ldim];
        if first_group {
            let seanet = assets.mimi.seanet();
            let q_tc = seanet.denorm_and_quant_out(pool, feats, take)?;
            let q_elems = take * d_mimi;
            let mut q_ct = vec![0.0f32; q_elems];
            transpose_tc_to_ct(&q_tc, take, d_mimi, &mut q_ct);

            let t_up = take * seanet.upsample_stride();
            let up_elems = t_up * d_mimi;
            let mut up_ct = vec![0.0f32; up_elems];
            seanet.upsample_step_into(pool, &q_ct, take, &mut mimi_state.upsample, &mut up_ct)?;
            let mut up_tc = vec![0.0f32; up_elems];
            transpose_ct_to_tc(&up_ct, d_mimi, t_up, &mut up_tc);

            let mut tfm_out_tc = vec![0.0f32; up_elems];
            let last_off = (t_up - 1) * d_mimi;
            let mut hook = |_layer_idx: usize, h: &[f32]| {
                mimi_tfm_layers.extend_from_slice(&h[last_off..last_off + d_mimi]);
            };
            assets.mimi.transformer().forward_with_layer_hook(
                pool,
                &up_tc,
                t_up,
                &mut mimi_state.tfm_kv,
                &mut mimi_state.tfm_scratch,
                &mut tfm_out_tc,
                &mut hook,
            )?;

            let mut tfm_out_ct = vec![0.0f32; up_elems];
            transpose_tc_to_ct(&tfm_out_tc, t_up, d_mimi, &mut tfm_out_ct);
            let chunk_pcm =
                seanet.seanet_decode(pool, &tfm_out_ct, t_up, &mut mimi_state.seanet)?;
            audio.extend_from_slice(&chunk_pcm);
        } else {
            let chunk_pcm = assets
                .mimi
                .decode_frames(pool, feats, take, &mut mimi_state)?;
            audio.extend_from_slice(&chunk_pcm);
        }
        off += take;
        first_group = false;
    }
    Ok((audio, mimi_tfm_layers))
}

fn first_eos_step(scores: &[f32], threshold: f32) -> Option<usize> {
    scores.iter().position(|&s| s > threshold)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).abs())
        .fold(0.0f64, f64::max)
}

fn first_chunk_from_text_file(
    assets: &PhononAssets,
    text_file: &Path,
) -> SirenResult<(Vec<i32>, usize)> {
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
    let (prepared, _) = normalize_for_phonon(first_sent);
    if prepared.is_empty() {
        return Err(SirenError::input("teacher-check: no speakable text"));
    }
    let (ids, _) = assets.tokenizer.encode_with_unknowns(&prepared);
    let chunks = split_chunks(&assets.tokenizer, &ids, PHONON_MAX_CHUNK_TOKENS);
    let prompt_tokens = chunks
        .into_iter()
        .find(|c| !c.is_empty())
        .ok_or_else(|| SirenError::input("teacher-check: empty tokenized chunk"))?;
    let chunk_text = decode_tokens_text(&assets.tokenizer, &prompt_tokens);
    let frames_after = frames_after_eos(count_words(&chunk_text));
    Ok((prompt_tokens, frames_after))
}

fn run_dump(
    assets: &PhononAssets,
    pool: &CpuPool,
    voice_id: &str,
    trace_path: &Path,
    text_file: &Path,
) -> SirenResult<()> {
    let t0 = Instant::now();
    let voice = assets
        .voices
        .get(voice_id)
        .ok_or_else(|| SirenError::invalid_use(format!("phonon: unknown voice '{voice_id}'")))?;
    let (prompt_tokens, frames_after) = first_chunk_from_text_file(assets, text_file)?;

    let d = assets.config.d_model;
    let ldim = assets.config.latent_dim;
    let n_layers = assets.backbone.n_layers();
    let seed = PHONON_DEFAULT_SEED;
    let noise_std = PHONON_DEFAULT_TEMP.max(0.0).sqrt();
    let eos_threshold = assets.config.eos_threshold;
    let max_steps = chunk_budget(prompt_tokens.len());

    let mut kv = prefill_voice_kv(assets, pool, &voice.data, voice.n_frames)?;
    let text_bos = lookup_text_bos(assets, &prompt_tokens)?;
    let seq_len = prompt_tokens.len() + 1;
    let mut tfm_scratch = assets.backbone.new_scratch(seq_len.max(1));
    let mut h_cur = vec![0.0f32; d];
    let mut prefill_layers = Vec::with_capacity(n_layers * d);
    {
        let mut hook = |_layer_idx: usize, last_h: &[f32]| {
            prefill_layers.extend_from_slice(last_h);
        };
        assets.backbone.forward_last_with_layer_hook(
            pool,
            &text_bos,
            seq_len,
            &mut kv,
            &mut tfm_scratch,
            &mut h_cur,
            &mut hook,
        )?;
    }

    let mut flow_scratch = assets.flow.new_scratch();
    let mut noise = vec![0.0f32; ldim];
    let mut latent = vec![0.0f32; ldim];
    let mut next_embd = vec![0.0f32; d];
    let mut step0_layers = Vec::with_capacity(n_layers * d);
    let mut backbone_h = Vec::with_capacity(max_steps * d);
    let mut eos_scores = Vec::with_capacity(max_steps);
    let mut flow_noise = Vec::with_capacity(max_steps * ldim);
    let mut latents = Vec::with_capacity(max_steps * ldim);
    let mut eos_step: Option<usize> = None;
    let mut n_frames_kept = 0usize;

    for step_idx in 0..max_steps {
        backbone_h.extend_from_slice(&h_cur);
        sample_gaussian_noise(seed, 0, step_idx, noise_std, &mut noise);
        flow_noise.extend_from_slice(&noise);

        let eos = assets.flow.step(
            pool,
            &h_cur,
            &noise,
            &mut flow_scratch,
            &mut latent,
            &mut next_embd,
        )?;
        eos_scores.push(eos);
        latents.extend_from_slice(&latent);

        if eos_step.is_none() && eos > eos_threshold {
            eos_step = Some(step_idx);
        }
        if let Some(es) = eos_step
            && step_idx >= es + frames_after
        {
            break;
        }
        n_frames_kept += 1;

        if step_idx + 1 < max_steps {
            if step_idx == 0 {
                let mut hook = |_layer_idx: usize, last_h: &[f32]| {
                    step0_layers.extend_from_slice(last_h);
                };
                assets.backbone.forward_last_with_layer_hook(
                    pool,
                    &next_embd,
                    1,
                    &mut kv,
                    &mut tfm_scratch,
                    &mut h_cur,
                    &mut hook,
                )?;
            } else {
                assets.backbone.forward_last(
                    pool,
                    &next_embd,
                    1,
                    &mut kv,
                    &mut tfm_scratch,
                    &mut h_cur,
                )?;
            }
        }
    }

    let n_steps_gen = eos_scores.len();
    let (pcm_f32, mimi_tfm_layers) = decode_mimi_with_hook(
        assets,
        pool,
        &latents[..n_frames_kept * ldim],
        n_frames_kept,
    )?;

    let trace = PhononTrace {
        sample_rate: assets.config.sample_rate as u32,
        n_layers: n_layers as u32,
        d_model: d as u32,
        latent_dim: ldim as u32,
        n_mimi_layers: assets.mimi.transformer().n_layers() as u32,
        d_mimi: assets.mimi.d_model() as u32,
        n_voice: voice.n_frames as u32,
        n_steps_gen: n_steps_gen as u32,
        n_frames_kept: n_frames_kept as u32,
        frames_after: frames_after as u32,
        seed,
        noise_std,
        eos_threshold,
        eos_step: eos_step.map_or(-1, |s| s as i32),
        voice_emb: voice.data.clone(),
        prompt_tokens,
        prefill_layers,
        step0_layers,
        backbone_h,
        eos_scores,
        flow_noise,
        latents,
        mimi_tfm_layers,
        pcm_f32,
    };
    trace.write_to(trace_path)?;

    println!(
        "{{\"teacher_check\":true,\"mode\":\"dump\",\"family\":\"phonon\",\"prompt_tokens\":{},\"n_steps_gen\":{},\"n_frames_kept\":{},\"eos_step\":{},\"pcm_samples\":{},\"sample_rate\":{},\"elapsed_ms\":{:.3}}}",
        trace.prompt_tokens.len(),
        trace.n_steps_gen,
        trace.n_frames_kept,
        trace.eos_step,
        trace.pcm_f32.len(),
        trace.sample_rate,
        t0.elapsed().as_secs_f64() * 1000.0,
    );
    let _ = io::stdout().flush();
    Ok(())
}

fn run_verify(
    assets: &PhononAssets,
    pool: &CpuPool,
    voice_id: &str,
    trace_path: &Path,
    out_wav: Option<&Path>,
) -> SirenResult<()> {
    let t0 = Instant::now();
    let trace = PhononTrace::read_from(trace_path)?;

    let d = assets.config.d_model;
    let ldim = assets.config.latent_dim;
    let n_layers = assets.backbone.n_layers();
    let n_mimi_layers = assets.mimi.transformer().n_layers();
    let d_mimi = assets.mimi.d_model();

    if trace.d_model as usize != d
        || trace.latent_dim as usize != ldim
        || trace.n_layers as usize != n_layers
        || trace.n_mimi_layers as usize != n_mimi_layers
        || trace.d_mimi as usize != d_mimi
        || trace.sample_rate as usize != assets.config.sample_rate
    {
        return Err(SirenError::bad_file(
            "phonon teacher-check: trace dimensions do not match loaded model",
        ));
    }

    let n_steps_gen = trace.n_steps_gen as usize;
    let n_frames_kept = trace.n_frames_kept as usize;
    let n_voice = trace.n_voice as usize;

    // 1. Voice projection check.
    let voice = assets
        .voices
        .get(voice_id)
        .ok_or_else(|| SirenError::invalid_use(format!("phonon: unknown voice '{voice_id}'")))?;
    let vp = compare_vecs(&trace.voice_emb, &voice.data)?;
    emit_stage_metrics("voice_proj", &vp, false);

    // 2. Teacher-forced backbone (prefill using PC's exact voice_emb).
    let mut kv = prefill_voice_kv(assets, pool, &trace.voice_emb, n_voice)?;
    let text_bos = lookup_text_bos(assets, &trace.prompt_tokens)?;
    let seq_len = trace.prompt_tokens.len() + 1;
    let mut tfm_scratch = assets.backbone.new_scratch(seq_len.max(1));
    let mut h_cur = vec![0.0f32; d];
    let mut prefill_layers = Vec::with_capacity(n_layers * d);
    {
        let mut hook = |_layer_idx: usize, last_h: &[f32]| {
            prefill_layers.extend_from_slice(last_h);
        };
        assets.backbone.forward_last_with_layer_hook(
            pool,
            &text_bos,
            seq_len,
            &mut kv,
            &mut tfm_scratch,
            &mut h_cur,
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

    let mut dev_backbone_h = Vec::with_capacity(n_steps_gen * d);
    let mut dev_eos_scores = Vec::with_capacity(n_steps_gen);
    let mut step0_layers = Vec::with_capacity(n_layers * d);
    let mut next_embd = vec![0.0f32; d];

    for t in 0..n_steps_gen {
        dev_backbone_h.extend_from_slice(&h_cur);
        dev_eos_scores.push(assets.flow.eos_score(&h_cur)?);
        if t + 1 < n_steps_gen {
            assets.flow.project_latent(
                pool,
                &trace.latents[t * ldim..(t + 1) * ldim],
                &mut next_embd,
            )?;
            if t == 0 {
                let mut hook = |_layer_idx: usize, last_h: &[f32]| {
                    step0_layers.extend_from_slice(last_h);
                };
                assets.backbone.forward_last_with_layer_hook(
                    pool,
                    &next_embd,
                    1,
                    &mut kv,
                    &mut tfm_scratch,
                    &mut h_cur,
                    &mut hook,
                )?;
            } else {
                assets.backbone.forward_last(
                    pool,
                    &next_embd,
                    1,
                    &mut kv,
                    &mut tfm_scratch,
                    &mut h_cur,
                )?;
            }
        }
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

    let bh = compare_vecs(&trace.backbone_h, &dev_backbone_h)?;
    emit_stage_metrics("backbone_h", &bh, false);

    let eos_m = compare_vecs(&trace.eos_scores, &dev_eos_scores)?;
    let pc_eos_step = first_eos_step(&trace.eos_scores, trace.eos_threshold);
    let dev_eos_step = first_eos_step(&dev_eos_scores, trace.eos_threshold);
    let min_eos_margin = trace
        .eos_scores
        .iter()
        .map(|&s| (f64::from(s) - f64::from(trace.eos_threshold)).abs())
        .fold(f64::INFINITY, f64::min);
    println!(
        "{{\"teacher_check\":true,\"stage\":\"eos_scores\",\"max_abs_err\":{},\"rmse\":{},\"pc_eos_step\":{},\"dev_eos_step\":{},\"eos_step_match\":{},\"min_eos_margin\":{}}}",
        fmt_f64(eos_m.max_abs_err, true),
        fmt_f64(eos_m.rmse, true),
        pc_eos_step.map_or(-1, |s| s as i32),
        dev_eos_step.map_or(-1, |s| s as i32),
        pc_eos_step == dev_eos_step,
        fmt_f64(min_eos_margin, true),
    );

    // 3. Teacher-forced FlowNet check (feeding PC's backbone_h + flow_noise).
    let mut flow_scratch = assets.flow.new_scratch();
    let mut dev_latents = vec![0.0f32; n_steps_gen * ldim];
    for t in 0..n_steps_gen {
        assets.flow.decode_latent(
            pool,
            &trace.backbone_h[t * d..(t + 1) * d],
            &trace.flow_noise[t * ldim..(t + 1) * ldim],
            &mut flow_scratch,
            &mut dev_latents[t * ldim..(t + 1) * ldim],
        )?;
    }
    let fm = compare_vecs(&trace.latents, &dev_latents)?;
    emit_stage_metrics("flow_latents", &fm, false);

    // 4. Teacher-forced Mimi decoder check (feeding PC's exact latents).
    let (dev_pcm, dev_mimi_layers) = decode_mimi_with_hook(
        assets,
        pool,
        &trace.latents[..n_frames_kept * ldim],
        n_frames_kept,
    )?;
    if !trace.mimi_tfm_layers.is_empty() && !dev_mimi_layers.is_empty() {
        for il in 0..n_mimi_layers {
            let m = compare_vecs(
                &trace.mimi_tfm_layers[il * d_mimi..(il + 1) * d_mimi],
                &dev_mimi_layers[il * d_mimi..(il + 1) * d_mimi],
            )?;
            emit_stage_metrics(&format!("mimi_layer_{il}"), &m, false);
        }
    }
    let am = compare_vecs(&trace.pcm_f32, &dev_pcm)?;
    emit_stage_metrics("mimi_audio", &am, true);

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

    // 5. Free-running divergence diagnostic (using device's own voice_emb).
    let max_steps = chunk_budget(trace.prompt_tokens.len());
    let mut fr_kv = prefill_voice_kv(assets, pool, &voice.data, voice.n_frames)?;
    let mut fr_scratch = assets.backbone.new_scratch(seq_len.max(1));
    let mut fr_h = vec![0.0f32; d];
    assets.backbone.forward_last(
        pool,
        &text_bos,
        seq_len,
        &mut fr_kv,
        &mut fr_scratch,
        &mut fr_h,
    )?;
    let mut fr_flow_scratch = assets.flow.new_scratch();
    let mut fr_noise = vec![0.0f32; ldim];
    let mut fr_latent = vec![0.0f32; ldim];
    let mut fr_embd = vec![0.0f32; d];
    let mut fr_latents = Vec::with_capacity(max_steps * ldim);
    let mut fr_eos_step: Option<usize> = None;
    let mut fr_kept = 0usize;
    for step_idx in 0..max_steps {
        sample_gaussian_noise(trace.seed, 0, step_idx, trace.noise_std, &mut fr_noise);
        let eos = assets.flow.step(
            pool,
            &fr_h,
            &fr_noise,
            &mut fr_flow_scratch,
            &mut fr_latent,
            &mut fr_embd,
        )?;
        fr_latents.extend_from_slice(&fr_latent);
        if fr_eos_step.is_none() && eos > trace.eos_threshold {
            fr_eos_step = Some(step_idx);
        }
        if let Some(es) = fr_eos_step
            && step_idx >= es + trace.frames_after as usize
        {
            break;
        }
        fr_kept += 1;
        if step_idx + 1 < max_steps {
            assets.backbone.forward_last(
                pool,
                &fr_embd,
                1,
                &mut fr_kv,
                &mut fr_scratch,
                &mut fr_h,
            )?;
        }
    }

    let fr_steps = fr_latents.len() / ldim;
    let overlap = fr_steps.min(n_steps_gen);
    let mut first_div: i32 = -1;
    for t in 0..overlap {
        let err = max_abs_diff(
            &trace.latents[t * ldim..(t + 1) * ldim],
            &fr_latents[t * ldim..(t + 1) * ldim],
        );
        if err > 1e-3 {
            first_div = t as i32;
            break;
        }
    }
    if first_div < 0 && fr_kept != n_frames_kept {
        first_div = overlap as i32;
    }
    let step0_err =
        (overlap >= 1).then(|| max_abs_diff(&trace.latents[..ldim], &fr_latents[..ldim]));
    let step1_err = (overlap >= 2)
        .then(|| max_abs_diff(&trace.latents[ldim..2 * ldim], &fr_latents[ldim..2 * ldim]));
    let eos_len_diff_ms = (fr_kept as f64 - n_frames_kept as f64) * 1000.0 / PHONON_FRAME_RATE;
    println!(
        "{{\"teacher_check\":true,\"stage\":\"free_running\",\"pc_frames\":{},\"dev_frames\":{},\"first_latent_diverge_step\":{},\"latent_step0_err\":{},\"latent_step1_err\":{},\"eos_len_diff_ms\":{:.3}}}",
        n_frames_kept,
        fr_kept,
        first_div,
        fmt_opt_f64(step0_err, true),
        fmt_opt_f64(step1_err, true),
        eos_len_diff_ms,
    );

    println!(
        "{{\"teacher_check\":true,\"stage\":\"summary\",\"family\":\"phonon\",\"n_steps_gen\":{},\"n_frames_kept\":{},\"sample_rate\":{},\"elapsed_ms\":{:.3}}}",
        n_steps_gen,
        n_frames_kept,
        trace.sample_rate,
        t0.elapsed().as_secs_f64() * 1000.0,
    );
    let _ = io::stdout().flush();
    Ok(())
}

/// Entry point for `siren-cli teacher-check` on this model family.
pub fn run_teacher_diag(cfg: &TeacherDiagConfig, package: &Package) -> SirenResult<()> {
    let assets = PhononAssets::load_package(package)?;
    let threads = cfg.threads.clamp(1, 8) as usize;
    let pool = CpuPool::new(threads);
    let voice_id = cfg.voice.as_deref().unwrap_or(&package.default_voice);
    match &cfg.mode {
        TeacherDiagMode::Dump {
            trace_path,
            text_file,
        } => run_dump(&assets, &pool, voice_id, trace_path, text_file),
        TeacherDiagMode::Verify {
            trace_path,
            out_wav,
        } => run_verify(&assets, &pool, voice_id, trace_path, out_wav.as_deref()),
    }
}
