// SPDX-License-Identifier: MIT

#![cfg(all(feature = "kokoro", feature = "phonon"))]

#[path = "../../siren-engine/src/sanity.rs"]
mod sanity;

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use sanity::{
    MAX_CLIP_FRAC, MAX_CLIP_RUN, MAX_RMS_NORM, MIN_NON_SILENCE_PEAK, SegmentSanityTracker,
    check_pcm_sanity,
};
use siren_core::family::{AudioSink, Model, Sentence, StepKind};
use siren_core::package::load_package;
use siren_core::wav::float_to_pcm16;
use siren_cpu::CpuPool;
use siren_families::kokoro::KokoroModel;
use siren_families::phonon::family::PhononEngineModel;
use siren_families::phonon::model::{CpuPhononRunner, PhononRunner};
use siren_families::phonon::weights::PhononAssets;

const KOKORO_TEST_PHONEMES: &str = "ðə kwˈɪk bɹˈWn fˈɑks ʤˈʌmps ˈOvəɹ ðə lˈAzɪ dˈɔɡ.";
const PHONON_TEST_TEXT: &str = "The quick brown fox jumps over the lazy dog.";

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn find_kokoro_gguf() -> PathBuf {
    for rel in [
        ".local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf",
        "../../../.local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf",
    ] {
        let p = workspace_root().join(rel);
        if p.is_file() {
            return p;
        }
    }
    workspace_root().join(".local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf")
}

fn find_phonon_dir() -> PathBuf {
    for rel in [
        ".local/scratch/phonon-model",
        "../../../.local/scratch/phonon-model",
    ] {
        let p = workspace_root().join(rel);
        if p.join("model.q8.gguf").is_file() {
            return p;
        }
    }
    workspace_root().join(".local/scratch/phonon-model")
}

fn read_wav_pcm16(path: &Path) -> Vec<i16> {
    let data = fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert!(data.len() >= 44 && &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE");
    let mut off = 12usize;
    while off + 8 <= data.len() {
        let id = &data[off..off + 4];
        let size = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()) as usize;
        let body_start = off + 8;
        let body_end = (body_start + size).min(data.len());
        if id == b"data" {
            return data[body_start..body_end]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| i16::from_le_bytes(b))
                .collect();
        }
        off = body_end + (size & 1);
    }
    panic!("no data chunk in {}", path.display());
}

fn build_phonon_temp_pkg(src_dir: &Path, voice_ids: &[(String, String)]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("siren-sanity-phonon-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("voices")).unwrap();
    let zeros_sha = "0".repeat(64);
    let mut files = Vec::new();
    let mut voices = Vec::new();

    for (role, rel) in [
        ("model", "model.q8.gguf"),
        ("config", "config.json"),
        ("tokenizer", "tokenizer.json"),
    ] {
        let src = src_dir.join(rel);
        let dst = dir.join(rel);
        if fs::hard_link(&src, &dst).is_err() {
            fs::copy(&src, &dst).unwrap();
        }
        let size = fs::metadata(&src).unwrap().len();
        files.push(format!(
            r#""{role}": {{"path": "{rel}", "size": {size}, "sha256": "{zeros_sha}"}}"#
        ));
    }

    for (id, rel) in voice_ids {
        let src = src_dir.join(rel);
        let dst = dir.join(rel);
        if fs::hard_link(&src, &dst).is_err() {
            fs::copy(&src, &dst).unwrap();
        }
        let size = fs::metadata(&src).unwrap().len();
        let role = format!("voice.{id}");
        files.push(format!(
            r#""{role}": {{"path": "{rel}", "size": {size}, "sha256": "{zeros_sha}"}}"#
        ));
        voices.push(format!(
            r#"{{"id": "{id}", "name": "{id}", "language": "en", "file": "{role}"}}"#
        ));
    }

    let manifest = format!(
        r#"{{
  "format": 1,
  "id": "phonon-31m-en",
  "family": "phonon",
  "name": "Phonon 31M EN",
  "license": "Apache-2.0",
  "languages": ["en"],
  "default_voice": "default",
  "files": {{{}}},
  "voices": [{}]
}}"#,
        files.join(","),
        voices.join(",")
    );
    let mut f = File::create(dir.join("siren.json")).unwrap();
    f.write_all(manifest.as_bytes()).unwrap();
    dir
}

struct ChunkCheckingSink {
    all: Vec<i16>,
    tracker: SegmentSanityTracker,
    chunks: usize,
    worst_chunk_clip_frac: f64,
    worst_chunk_clip_run: usize,
    worst_chunk_rms: f64,
    voice_id: String,
}

impl AudioSink for ChunkCheckingSink {
    fn emit(&mut self, samples: &[i16]) {
        if !samples.is_empty() {
            self.chunks += 1;
            let st = check_pcm_sanity(samples, false).unwrap_or_else(|err| {
                panic!(
                    "phonon voice={} chunk={} len={} FALSE ALARM: {err}",
                    self.voice_id,
                    self.chunks,
                    samples.len()
                )
            });
            self.worst_chunk_clip_frac = self.worst_chunk_clip_frac.max(st.clipped_frac);
            self.worst_chunk_clip_run = self.worst_chunk_clip_run.max(st.max_clip_run);
            self.worst_chunk_rms = self.worst_chunk_rms.max(st.rms_norm);
            self.tracker
                .check_chunk(samples, false)
                .unwrap_or_else(|err| {
                    panic!(
                        "phonon voice={} tracker chunk={} len={} FALSE ALARM: {err}",
                        self.voice_id,
                        self.chunks,
                        samples.len()
                    )
                });
            self.all.extend_from_slice(samples);
        }
    }
}

#[test]
#[ignore = "requires local scratch Kokoro model"]
fn verify_all_kokoro_voices() {
    let gguf = find_kokoro_gguf();
    assert!(gguf.is_file(), "missing {}", gguf.display());
    let t_load = Instant::now();
    let model = KokoroModel::load(&gguf).expect("load kokoro model");
    let pool = CpuPool::new(8);
    let voices = model.voices().to_vec();
    println!(
        "[kokoro] loaded {} voices in {:.2}s",
        voices.len(),
        t_load.elapsed().as_secs_f64()
    );

    let mut worst_clip_frac = 0.0f64;
    let mut worst_clip_frac_voice = String::new();
    let mut worst_clip_run = 0usize;
    let mut worst_clip_run_voice = String::new();
    let mut worst_rms = 0.0f64;
    let mut worst_rms_voice = String::new();
    let mut min_peak = u16::MAX;
    let mut min_peak_voice = String::new();

    let t_all = Instant::now();
    for (idx, voice) in voices.iter().enumerate() {
        let syn = model
            .synthesize_phonemes(&pool, KOKORO_TEST_PHONEMES, voice, 1.0, 42)
            .unwrap_or_else(|e| panic!("kokoro voice={voice} failed: {e}"));
        let pcm: Vec<i16> = syn.audio.iter().copied().map(float_to_pcm16).collect();
        let stats = check_pcm_sanity(&pcm, true)
            .unwrap_or_else(|e| panic!("kokoro voice={voice} FALSE ALARM: {e}"));

        // Also verify streaming chunked pass (2400-sample chunks = 100 ms).
        let mut tracker = SegmentSanityTracker::new(model.sample_rate() as i32);
        let chunks: Vec<&[i16]> = pcm.chunks(2_400).collect();
        for (ci, ch) in chunks.iter().enumerate() {
            let is_done = ci + 1 == chunks.len();
            tracker
                .check_chunk(ch, is_done)
                .unwrap_or_else(|e| panic!("kokoro voice={voice} chunk={ci} FALSE ALARM: {e}"));
        }

        if stats.clipped_frac >= worst_clip_frac {
            worst_clip_frac = stats.clipped_frac;
            worst_clip_frac_voice = voice.clone();
        }
        if stats.max_clip_run >= worst_clip_run {
            worst_clip_run = stats.max_clip_run;
            worst_clip_run_voice = voice.clone();
        }
        if stats.rms_norm >= worst_rms {
            worst_rms = stats.rms_norm;
            worst_rms_voice = voice.clone();
        }
        if stats.peak_abs <= min_peak {
            min_peak = stats.peak_abs;
            min_peak_voice = voice.clone();
        }

        if (idx + 1) % 10 == 0 || idx + 1 == voices.len() {
            println!(
                "[kokoro] progress {}/{} ({:.1}s)",
                idx + 1,
                voices.len(),
                t_all.elapsed().as_secs_f64()
            );
        }
    }

    println!(
        "[kokoro] ALL {} voices PASSED (0 false alarms) in {:.1}s\n  \
         worst clipped_frac={:.5} ({worst_clip_frac_voice}) vs limit {MAX_CLIP_FRAC}\n  \
         worst max_clip_run={worst_clip_run} ({worst_clip_run_voice}) vs limit {MAX_CLIP_RUN}\n  \
         worst rms_norm={worst_rms:.4} ({worst_rms_voice}) vs limit {MAX_RMS_NORM}\n  \
         min   peak_abs={min_peak} ({min_peak_voice}) vs limit {MIN_NON_SILENCE_PEAK}",
        voices.len(),
        t_all.elapsed().as_secs_f64(),
        worst_clip_frac,
    );
}

#[test]
#[ignore = "requires local scratch Phonon model"]
fn verify_phonon_voices_streamed_and_full() {
    let src_dir = find_phonon_dir();
    assert!(
        src_dir.join("model.q8.gguf").is_file(),
        "missing {}",
        src_dir.display()
    );

    let mut voice_entries = vec![(
        "default".to_string(),
        "default-voice.safetensors".to_string(),
    )];
    let voices_dir = src_dir.join("voices");
    let mut extra_files: Vec<String> = fs::read_dir(&voices_dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.ok()?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                Some(p.file_stem()?.to_str()?.to_string())
            } else {
                None
            }
        })
        .collect();
    extra_files.sort();
    for id in extra_files {
        voice_entries.push((id.clone(), format!("voices/{id}.safetensors")));
    }

    // Time 1 voice first, then run all or selected diverse set cleanly.
    let pkg_dir = build_phonon_temp_pkg(&src_dir, &voice_entries);
    let pkg = load_package(&pkg_dir).unwrap();
    let t_load = Instant::now();
    let assets = Arc::new(PhononAssets::load_package(&pkg).unwrap());
    println!(
        "[phonon] loaded {} voices in {:.2}s",
        voice_entries.len(),
        t_load.elapsed().as_secs_f64()
    );
    let runner = Arc::new(CpuPhononRunner::new(assets, 8));
    let info = siren_core::family::ModelInfo {
        id: pkg.id.clone(),
        name: pkg.name.clone(),
        family: pkg.family.clone(),
        license: pkg.license.clone(),
        sample_rate: 24_000,
        min_speed: 1.0,
        max_speed: 1.0,
        default_voice: "default".to_string(),
        memory_bytes: 0,
        voices: pkg
            .voices
            .iter()
            .map(|v| siren_core::family::Voice {
                id: v.id.clone(),
                name: v.name.clone(),
                language: v.language.clone(),
            })
            .collect(),
    };
    let mut model = PhononEngineModel::from_runner(info, runner as Arc<dyn PhononRunner>);
    let sent = Sentence {
        text: PHONON_TEST_TEXT.to_string(),
        text_start: 0,
        text_end: PHONON_TEST_TEXT.len(),
        segment: 0,
    };

    let priority_voices = [
        "default",
        "azgorath",
        "grub_the_ogre",
        "captain_silas_blackwater",
        "fairy_godmother",
        "alfie",
        "delia",
        "easton",
        "freya",
        "maeve",
        "zoey",
    ];

    // Probe speed on "default".
    let t_first = Instant::now();
    let mut tested_voices: Vec<String> = Vec::new();
    let mut worst_full_clip_frac = 0.0f64;
    let mut worst_full_clip_frac_voice = String::new();
    let mut worst_full_clip_run = 0usize;
    let mut worst_full_clip_run_voice = String::new();
    let mut worst_full_rms = 0.0f64;
    let mut worst_full_rms_voice = String::new();
    let mut min_full_peak = u16::MAX;
    let mut min_full_peak_voice = String::new();
    let mut worst_chunk_clip_frac = 0.0f64;
    let mut worst_chunk_clip_run = 0usize;
    let mut worst_chunk_rms = 0.0f64;

    let all_ids: Vec<String> = voice_entries.iter().map(|(id, _)| id.clone()).collect();
    let mut run_list: Vec<String> = priority_voices
        .iter()
        .filter(|id| all_ids.iter().any(|v| v == **id))
        .map(|s| s.to_string())
        .collect();
    for id in &all_ids {
        if !run_list.contains(id) {
            run_list.push(id.clone());
        }
    }

    let mut run_all = true;
    let t_all = Instant::now();
    for (i, vid) in run_list.iter().enumerate() {
        if !run_all && i >= priority_voices.len() {
            break;
        }
        let voice = siren_core::family::Voice {
            id: vid.clone(),
            name: vid.clone(),
            language: "en".to_string(),
        };
        let mut speech = model.start(&sent, &voice, 1.0).unwrap();
        let mut sink = ChunkCheckingSink {
            all: Vec::new(),
            tracker: SegmentSanityTracker::new(model.info().sample_rate),
            chunks: 0,
            worst_chunk_clip_frac: 0.0,
            worst_chunk_clip_run: 0,
            worst_chunk_rms: 0.0,
            voice_id: vid.clone(),
        };
        loop {
            let step = speech.next(&mut sink).unwrap();
            if step.kind == StepKind::Done {
                break;
            }
        }
        sink.tracker
            .check_chunk(&[], true)
            .unwrap_or_else(|e| panic!("phonon voice={vid} done check FALSE ALARM: {e}"));
        let st = check_pcm_sanity(&sink.all, true)
            .unwrap_or_else(|e| panic!("phonon voice={vid} full segment FALSE ALARM: {e}"));

        if i == 0 {
            let first_s = t_first.elapsed().as_secs_f64();
            let est_all = first_s * (run_list.len() as f64);
            println!(
                "[phonon] first voice ({vid}) took {first_s:.2}s ({} samples, {} chunks); est all {} = {est_all:.1}s",
                sink.all.len(),
                sink.chunks,
                run_list.len()
            );
            if est_all > 180.0 {
                run_all = false;
                println!(
                    "[phonon] running priority set of {} voices (full set exceeds 180s budget)",
                    priority_voices.len()
                );
            }
        }

        if st.clipped_frac >= worst_full_clip_frac {
            worst_full_clip_frac = st.clipped_frac;
            worst_full_clip_frac_voice = vid.clone();
        }
        if st.max_clip_run >= worst_full_clip_run {
            worst_full_clip_run = st.max_clip_run;
            worst_full_clip_run_voice = vid.clone();
        }
        if st.rms_norm >= worst_full_rms {
            worst_full_rms = st.rms_norm;
            worst_full_rms_voice = vid.clone();
        }
        if st.peak_abs <= min_full_peak {
            min_full_peak = st.peak_abs;
            min_full_peak_voice = vid.clone();
        }
        worst_chunk_clip_frac = worst_chunk_clip_frac.max(sink.worst_chunk_clip_frac);
        worst_chunk_clip_run = worst_chunk_clip_run.max(sink.worst_chunk_clip_run);
        worst_chunk_rms = worst_chunk_rms.max(sink.worst_chunk_rms);
        tested_voices.push(vid.clone());

        if (i + 1) % 10 == 0
            || (run_all && i + 1 == run_list.len())
            || (!run_all && i + 1 == priority_voices.len())
        {
            println!(
                "[phonon] progress {} voices ({:.1}s)",
                tested_voices.len(),
                t_all.elapsed().as_secs_f64()
            );
        }
    }

    let _ = fs::remove_dir_all(&pkg_dir);
    println!(
        "[phonon] {} voices PASSED (0 false alarms, streamed + full) in {:.1}s\n  \
         full worst clipped_frac={worst_full_clip_frac:.5} ({worst_full_clip_frac_voice}) vs limit {MAX_CLIP_FRAC}\n  \
         full worst max_clip_run={worst_full_clip_run} ({worst_full_clip_run_voice}) vs limit {MAX_CLIP_RUN}\n  \
         full worst rms_norm={worst_full_rms:.4} ({worst_full_rms_voice}) vs limit {MAX_RMS_NORM}\n  \
         full min   peak_abs={min_full_peak} ({min_full_peak_voice}) vs limit {MIN_NON_SILENCE_PEAK}\n  \
         chunk worst clipped_frac={worst_chunk_clip_frac:.5} max_clip_run={worst_chunk_clip_run} rms_norm={worst_chunk_rms:.4}\n  \
         voices={}",
        tested_voices.len(),
        t_all.elapsed().as_secs_f64(),
        tested_voices.join(","),
    );
}

#[test]
#[ignore = "requires local Session 2 WAV files"]
fn verify_session2_wavs() {
    let base = workspace_root().join(".local/missions/rust-npu/phone/out-session2");
    let bad_path = base.join("siren_npu_paragraph.wav");
    let good_path = base.join("proto_npu_paragraph.wav");

    let bad_pcm = read_wav_pcm16(&bad_path);
    let bad_res = check_pcm_sanity(&bad_pcm, true);
    println!(
        "[session2] siren_npu_paragraph.wav len={} -> {bad_res:?}",
        bad_pcm.len()
    );
    assert!(bad_res.is_err(), "siren_npu_paragraph.wav MUST be rejected");

    let good_pcm = read_wav_pcm16(&good_path);
    let good_stats = check_pcm_sanity(&good_pcm, true).expect("proto_npu_paragraph.wav MUST pass");
    println!(
        "[session2] proto_npu_paragraph.wav len={} -> ACCEPTED stats={good_stats:?}",
        good_pcm.len()
    );
}

#[test]
#[ignore = "benchmark test"]
fn bench_sanity_check_cpu_cost() {
    let iters = 1_000usize;
    for (label, len) in [
        ("sentence_7s", 168_000usize),
        ("paragraph_27.775s", 666_600usize),
    ] {
        let mut pcm = Vec::with_capacity(len);
        for i in 0..len {
            let t = i as f64 / 24_000.0;
            pcm.push((0.20 * (std::f64::consts::TAU * 180.0 * t).sin() * 32_767.0) as i16);
        }
        // Warmup
        std::hint::black_box(check_pcm_sanity(&pcm, true).unwrap());
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..iters {
            let st = check_pcm_sanity(std::hint::black_box(&pcm), true).unwrap();
            acc = acc.wrapping_add(st.clipped_count);
        }
        std::hint::black_box(acc);
        let elapsed = t0.elapsed();
        let us_per_call = (elapsed.as_secs_f64() * 1e6) / (iters as f64);
        let ns_per_sample = (elapsed.as_secs_f64() * 1e9) / ((iters * len) as f64);
        println!(
            "[bench] {label} ({len} samples x {iters}): {us_per_call:.2} us/call, {ns_per_sample:.3} ns/sample"
        );
    }
}
