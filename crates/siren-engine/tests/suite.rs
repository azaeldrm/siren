// SPDX-License-Identifier: MIT

use std::sync::Arc;

use siren_core::family::{Phone, Route};
use siren_engine::fake_family::{
    FakeModelConfig, FakeModelDir, FakeRouteBehavior, expected_fake_audio, make_unique_model_id,
};
use siren_engine::suite::{FamilySuiteSpec, check_family_suite};

fn full_phone() -> Phone {
    Phone {
        has_cpu: true,
        has_gpu: true,
        has_npu: true,
        npu_arch: 75,
    }
}

struct FakeSuiteFixture {
    spec: FamilySuiteSpec,
    _dirs: Vec<FakeModelDir>,
}

impl AsRef<FamilySuiteSpec> for FakeSuiteFixture {
    fn as_ref(&self) -> &FamilySuiteSpec {
        &self.spec
    }
}

fn fake_suite_spec() -> FakeSuiteFixture {
    let healthy_cfg = FakeModelConfig {
        model_id: make_unique_model_id("suite-fake-healthy"),
        ..Default::default()
    };
    let sample_rate = healthy_cfg.sample_rate;
    let samples_per_word = healthy_cfg.samples_per_word;
    let default_voice = healthy_cfg.default_voice.clone();
    let healthy_dir = FakeModelDir::new(&healthy_cfg, "suite_fake_healthy");

    let mut fallback_cfg = FakeModelConfig {
        model_id: make_unique_model_id("suite-fake-fallback"),
        route_order: vec![Route::Npu, Route::Cpu],
        ..Default::default()
    };
    fallback_cfg.route_behaviors.insert(
        Route::Npu,
        FakeRouteBehavior {
            fail_at_step: 2,
            ..Default::default()
        },
    );
    let fallback_dir = FakeModelDir::new(&fallback_cfg, "suite_fake_fallback");

    let reference_audio = Arc::new(move |text: &str, voice: Option<&str>, speed: f32| {
        let vid = voice.unwrap_or(&default_voice);
        expected_fake_audio(text, vid, speed, sample_rate, samples_per_word)
    });

    let spec = FamilySuiteSpec {
        family_id: "fake",
        model_dir: healthy_dir.path.clone(),
        route: Route::Cpu,
        phone: Some(full_phone()),
        reference_audio: Some(reference_audio),
        fallback_model_dir: Some(fallback_dir.path.clone()),
        non_default_voice: Some("v2".to_string()),
        long_text: None,
    };

    FakeSuiteFixture {
        spec,
        _dirs: vec![healthy_dir, fallback_dir],
    }
}

siren_engine::siren_family_suite!(suite_passes_for_fake_family, fake_suite_spec);

#[test]
fn suite_fails_for_audio_dropping_family_variant() {
    // (a) With reference_audio: dropping word index 1 in multi-word sentences must fail.
    {
        let broken_cfg = FakeModelConfig {
            model_id: make_unique_model_id("suite-fake-drop-word"),
            drop_word_index: 1,
            ..Default::default()
        };
        let sample_rate = broken_cfg.sample_rate;
        let samples_per_word = broken_cfg.samples_per_word;
        let default_voice = broken_cfg.default_voice.clone();
        let broken_dir = FakeModelDir::new(&broken_cfg, "suite_fake_drop_word");

        let reference_audio = Arc::new(move |text: &str, voice: Option<&str>, speed: f32| {
            let vid = voice.unwrap_or(&default_voice);
            expected_fake_audio(text, vid, speed, sample_rate, samples_per_word)
        });

        let broken_spec = FamilySuiteSpec {
            family_id: "fake",
            model_dir: broken_dir.path.clone(),
            route: Route::Cpu,
            phone: Some(full_phone()),
            reference_audio: Some(reference_audio),
            fallback_model_dir: None,
            non_default_voice: Some("v2".to_string()),
            long_text: None,
        };

        let failure = check_family_suite(&broken_spec)
            .expect_err("broken family dropping word 1 must fail conformance suite");
        assert_eq!(failure.check, "streaming_order_and_text_ranges");
        assert!(
            failure.detail.contains("does not match reference audio"),
            "unexpected failure detail: {failure}"
        );
    }

    // (b) Without reference_audio: dropping word index 0 drops the entire single-word final
    // sentence ("Done.") and must fail via the per-sentence non-empty audio invariant.
    {
        let drop_sent_cfg = FakeModelConfig {
            model_id: make_unique_model_id("suite-fake-drop-sentence"),
            drop_word_index: 0,
            ..Default::default()
        };
        let drop_sent_dir = FakeModelDir::new(&drop_sent_cfg, "suite_fake_drop_sentence");

        let broken_spec_no_ref = FamilySuiteSpec {
            family_id: "fake",
            model_dir: drop_sent_dir.path.clone(),
            route: Route::Cpu,
            phone: Some(full_phone()),
            reference_audio: None,
            fallback_model_dir: None,
            non_default_voice: None,
            long_text: None,
        };

        let failure = check_family_suite(&broken_spec_no_ref)
            .expect_err("broken family dropping an entire sentence must fail without reference");
        assert_eq!(failure.check, "streaming_order_and_text_ranges");
        assert!(
            failure.detail.contains("segments seen") || failure.detail.contains("0 audio samples"),
            "unexpected failure detail: {failure}"
        );
    }
}

#[cfg(feature = "kokoro")]
mod kokoro_suite {
    use std::collections::HashMap;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    use siren_core::SirenStatus;
    use siren_core::error::{SirenError, SirenResult};
    use siren_core::family::{Family, Model, ModelInfo, Phone, Route, RouteContext, Voice};
    use siren_core::package::Package;
    use siren_core::phonemes::{EnglishAccent, EnglishPhonemizer, Lexicon};
    use siren_core::sentences::split_sentences;
    use siren_core::sha256::sha256_hex;
    use siren_core::wav::float_to_pcm16;
    use siren_engine::engine::{Engine, EngineConfig, SpeakRequest};
    use siren_engine::registry::register_test_family;
    use siren_engine::suite::{FamilySuiteSpec, run_family_suite};
    use siren_families::CliPhonemeRunner;
    use siren_families::kokoro::KokoroModel;
    use siren_families::kokoro::family::{
        KOKORO_DEFAULT_SEED, KOKORO_MAX_SPEED, KOKORO_MIN_SPEED, KokoroEngineModel,
        KokoroTextFrontend,
    };
    use siren_families::kokoro::runner::{
        CpuStageRunner, HarSourceOutput, KokoroStageRunner, ProsodyOutput,
    };
    use siren_families::kokoro::weights::{
        KOKORO_SAMPLE_RATE, KOKORO_STYLE_FULL_DIM, KOKORO_STYLE_ROWS, KokoroAssets, KokoroWeights,
    };

    static TMP_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "siren-suite-kokoro-{}-{}-{tag}",
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_mock_model_dir(dir: &Path, family_id: &str, model_id: &str, payload: &[u8]) {
        fs::write(dir.join("model.bin"), payload).expect("write mock model.bin");
        let sha = sha256_hex(payload);
        let manifest = format!(
            r#"{{
  "format": 1,
  "id": "{model_id}",
  "family": "{family_id}",
  "name": "Kokoro Mock Suite",
  "license": "Apache-2.0",
  "languages": ["en-US"],
  "default_voice": "af_heart",
  "files": {{
    "model": {{ "path": "model.bin", "size": {}, "sha256": "{sha}" }}
  }},
  "voices": [
    {{ "id": "af_heart", "name": "Heart", "language": "en-US" }},
    {{ "id": "am_adam", "name": "Adam", "language": "en-US" }}
  ]
}}"#,
            payload.len()
        );
        fs::write(dir.join("siren.json"), manifest).expect("write siren.json");
    }

    fn mock_assets() -> KokoroAssets {
        let mut vocab_map = HashMap::new();
        for (id, ch) in (1i32..).zip(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ɡ.,;:!?ˈˌːɑæɔəɛɪʊʌʃʒθðŋɹɾʔ-"
                .chars(),
        ) {
            vocab_map.insert(ch, id);
        }
        let mut voices = HashMap::new();
        for (v_idx, name) in ["af_heart", "am_adam"].into_iter().enumerate() {
            let mut table = vec![0.0f32; KOKORO_STYLE_ROWS * KOKORO_STYLE_FULL_DIM];
            for row in 0..KOKORO_STYLE_ROWS {
                let base = row * KOKORO_STYLE_FULL_DIM;
                table[base] = (v_idx + 1) as f32 * 0.01;
                table[base + 1] = row as f32 * 0.0001;
            }
            voices.insert(name.to_string(), table);
        }
        KokoroAssets {
            sample_rate: KOKORO_SAMPLE_RATE,
            default_voice: "af_heart".to_string(),
            voice_names: vec!["af_heart".to_string(), "am_adam".to_string()],
            voices,
            vocab_map,
        }
    }

    fn mock_suite_frontend() -> KokoroTextFrontend {
        let words = [
            "a",
            "alpha",
            "and",
            "at",
            "beta",
            "brown",
            "cafe",
            "delta",
            "done",
            "eight",
            "eighteen",
            "eleven",
            "epsilon",
            "fifteen",
            "fifty",
            "five",
            "forty",
            "four",
            "fourteen",
            "fox",
            "gamma",
            "hello",
            "jumps",
            "nine",
            "nineteen",
            "one",
            "quick",
            "second",
            "sentence",
            "seven",
            "seventeen",
            "six",
            "sixteen",
            "sixty",
            "ten",
            "the",
            "thirteen",
            "thirty",
            "three",
            "twelve",
            "twenty",
            "two",
            "world",
            "zero",
        ];
        let mut json = String::from("{");
        for (i, w) in words.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push_str(&format!("\"{w}\":\"{w}\""));
        }
        json.push('}');
        let lex = Lexicon::from_json_bytes(json.as_bytes()).expect("mock suite lexicon");
        let ph = Arc::new(EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None));
        KokoroTextFrontend::new(Some(ph), None)
    }

    struct SuiteMockRunner {
        route: Route,
        assets: KokoroAssets,
        fail_decoder_once: AtomicBool,
        prepare_calls: Arc<AtomicUsize>,
    }

    impl KokoroStageRunner for SuiteMockRunner {
        fn route(&self) -> Route {
            self.route
        }

        fn assets(&self) -> &KokoroAssets {
            &self.assets
        }

        fn run_bert(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
            self.prepare_calls.fetch_add(1, Ordering::Relaxed);
            Ok(tokens.iter().map(|&t| t as f32).collect())
        }

        fn run_text_cnn(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
            Ok(vec![tokens.len() as f32])
        }

        fn run_prosody(
            &self,
            bert: &[f32],
            _text_cnn: &[f32],
            n_tok: usize,
            _style_pred: &[f32],
            _speed: f32,
        ) -> SirenResult<ProsodyOutput> {
            Ok(ProsodyOutput {
                durations: vec![2; n_tok],
                n_frames: n_tok.saturating_sub(2) * 2,
                shared: bert.to_vec(),
                asr: bert.to_vec(),
            })
        }

        fn run_f0n(
            &self,
            shared: &[f32],
            n_frames: usize,
            _style_pred: &[f32],
        ) -> SirenResult<(Vec<f32>, Vec<f32>)> {
            let sum: f32 = shared.iter().sum();
            Ok((vec![sum; n_frames.max(1)], vec![1.0; n_frames.max(1)]))
        }

        fn run_har_source(
            &self,
            f0: &[f32],
            _external_noise: Option<&[f32]>,
            _seed: u64,
        ) -> SirenResult<HarSourceOutput> {
            Ok(HarSourceOutput {
                har_src: f0.to_vec(),
                har: vec![f0.first().copied().unwrap_or(0.0)],
                n_har: f0.len(),
            })
        }

        fn run_decoder_to_spec(
            &self,
            asr: &[f32],
            n_frames: usize,
            f0: &[f32],
            _n: &[f32],
            _har: &[f32],
            _n_har: usize,
            style_dec: &[f32],
        ) -> SirenResult<Vec<f32>> {
            if self.fail_decoder_once.swap(false, Ordering::AcqRel) {
                return Err(SirenError::hardware_failed("mock npu decode failure"));
            }
            let st = style_dec.first().copied().unwrap_or(0.0);
            let f0_tag = f0.first().copied().unwrap_or(0.0);
            // Emit realistic 24 kHz frame length (600 samples/frame = 25 ms/frame) so
            // engine speed tests measure real audio duration (~1 s) and never flake under load.
            let total_samples = n_frames.max(1) * 600;
            let mut spec = Vec::with_capacity(total_samples);
            let asr_len = asr.len().max(1);
            for i in 0..total_samples {
                let t = asr.get(i % asr_len).copied().unwrap_or(0.0);
                spec.push((t * 0.017 + st + f0_tag * 0.0003 + (i % 97) as f32 * 0.002).sin() * 0.4);
            }
            Ok(spec)
        }

        fn run_istft(&self, spec: &[f32], _n_har: usize) -> SirenResult<Vec<f32>> {
            Ok(spec.to_vec())
        }
    }

    struct MockKokoroSuiteFamily {
        id: &'static str,
        cpu_prepare_calls: Arc<AtomicUsize>,
    }

    impl Family for MockKokoroSuiteFamily {
        fn id(&self) -> &'static str {
            self.id
        }

        fn check(&self, _package: &Package) -> SirenResult<()> {
            Ok(())
        }

        fn routes(&self, package: &Package, phone: &Phone) -> Vec<Route> {
            let mut out = Vec::new();
            if package.id.contains("fallback") && phone.has_npu {
                out.push(Route::Npu);
            }
            if phone.has_cpu {
                out.push(Route::Cpu);
            }
            out
        }

        fn open(&self, package: &Package, ctx: &RouteContext) -> SirenResult<Box<dyn Model>> {
            let info = ModelInfo {
                id: package.id.clone(),
                name: package.name.clone(),
                family: package.family.clone(),
                license: package.license.clone(),
                sample_rate: KOKORO_SAMPLE_RATE as i32,
                min_speed: KOKORO_MIN_SPEED,
                max_speed: KOKORO_MAX_SPEED,
                default_voice: package.default_voice.clone(),
                memory_bytes: 0,
                voices: package
                    .voices
                    .iter()
                    .map(|v| Voice {
                        id: v.id.clone(),
                        name: v.name.clone(),
                        language: v.language.clone(),
                    })
                    .collect(),
            };
            let fail_once = ctx.route == Route::Npu && package.id.contains("fallback");
            let prepare_calls = if ctx.route == Route::Cpu {
                Arc::clone(&self.cpu_prepare_calls)
            } else {
                Arc::new(AtomicUsize::new(0))
            };
            let runner = Arc::new(SuiteMockRunner {
                route: ctx.route,
                assets: mock_assets(),
                fail_decoder_once: AtomicBool::new(fail_once),
                prepare_calls,
            });
            Ok(Box::new(KokoroEngineModel::new(
                info,
                runner,
                mock_suite_frontend(),
            )))
        }
    }

    #[test]
    fn suite_kokoro_mock_runner() {
        let fam_id = "kokoro-mock-suite";
        let _reg = register_test_family(Arc::new(MockKokoroSuiteFamily {
            id: fam_id,
            cpu_prepare_calls: Arc::new(AtomicUsize::new(0)),
        }));

        let healthy = TempDir::new("mock-healthy");
        write_mock_model_dir(&healthy.0, fam_id, "kokoro-mock-healthy", b"healthy");
        let fallback = TempDir::new("mock-fallback");
        write_mock_model_dir(&fallback.0, fam_id, "kokoro-mock-fallback", b"fallback");

        let spec = FamilySuiteSpec {
            family_id: fam_id,
            model_dir: healthy.0.clone(),
            route: Route::Cpu,
            phone: Some(Phone {
                has_cpu: true,
                has_gpu: true,
                has_npu: true,
                npu_arch: 75,
            }),
            reference_audio: None,
            fallback_model_dir: Some(fallback.0.clone()),
            non_default_voice: Some("am_adam".to_string()),
            long_text: None,
        };
        run_family_suite(&spec);
    }

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn prepare_real_model_dir(gguf_path: &Path) -> (PathBuf, Option<TempDir>) {
        let parent = gguf_path.parent().expect("gguf parent");
        if parent.join("siren.json").is_file() {
            return (parent.to_path_buf(), None);
        }
        let tmp = TempDir::new("real-model-dir");
        let manifest_src = repo_root().join("models/kokoro/siren.json");
        fs::copy(&manifest_src, tmp.0.join("siren.json")).expect("copy siren.json");
        fs::hard_link(gguf_path, tmp.0.join("siren-kokoro-82m-f16.gguf"))
            .expect("hardlink model gguf");
        let path = tmp.0.clone();
        (path, Some(tmp))
    }

    struct RealFallbackFamily {
        id: &'static str,
        shared_cpu: Arc<CpuStageRunner>,
        frontend: KokoroTextFrontend,
        cpu_bert_lens: Arc<std::sync::Mutex<Vec<usize>>>,
        info: ModelInfo,
    }

    struct CountingRunner {
        inner: Arc<CpuStageRunner>,
        route: Route,
        fail_decoder_once: AtomicBool,
        bert_lens: Arc<std::sync::Mutex<Vec<usize>>>,
    }

    impl KokoroStageRunner for CountingRunner {
        fn route(&self) -> Route {
            self.route
        }

        fn assets(&self) -> &KokoroAssets {
            self.inner.assets()
        }

        fn run_bert(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
            self.bert_lens
                .lock()
                .expect("bert_lens lock")
                .push(tokens.len());
            self.inner.run_bert(tokens)
        }

        fn run_text_cnn(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
            self.inner.run_text_cnn(tokens)
        }

        fn run_prosody(
            &self,
            bert: &[f32],
            text_cnn: &[f32],
            n_tok: usize,
            style_pred: &[f32],
            speed: f32,
        ) -> SirenResult<ProsodyOutput> {
            self.inner
                .run_prosody(bert, text_cnn, n_tok, style_pred, speed)
        }

        fn run_f0n(
            &self,
            shared: &[f32],
            n_frames: usize,
            style_pred: &[f32],
        ) -> SirenResult<(Vec<f32>, Vec<f32>)> {
            self.inner.run_f0n(shared, n_frames, style_pred)
        }

        fn run_har_source(
            &self,
            f0: &[f32],
            external_noise: Option<&[f32]>,
            seed: u64,
        ) -> SirenResult<HarSourceOutput> {
            self.inner.run_har_source(f0, external_noise, seed)
        }

        fn run_decoder_to_spec(
            &self,
            asr: &[f32],
            n_frames: usize,
            f0: &[f32],
            n: &[f32],
            har: &[f32],
            n_har: usize,
            style_dec: &[f32],
        ) -> SirenResult<Vec<f32>> {
            if self.fail_decoder_once.swap(false, Ordering::AcqRel) {
                return Err(SirenError::hardware_failed("simulated npu decode failure"));
            }
            self.inner
                .run_decoder_to_spec(asr, n_frames, f0, n, har, n_har, style_dec)
        }

        fn run_istft(&self, spec: &[f32], n_har: usize) -> SirenResult<Vec<f32>> {
            self.inner.run_istft(spec, n_har)
        }
    }

    impl Family for RealFallbackFamily {
        fn id(&self) -> &'static str {
            self.id
        }

        fn check(&self, _package: &Package) -> SirenResult<()> {
            Ok(())
        }

        fn routes(&self, _package: &Package, phone: &Phone) -> Vec<Route> {
            let mut out = Vec::new();
            if phone.has_npu {
                out.push(Route::Npu);
            }
            if phone.has_cpu {
                out.push(Route::Cpu);
            }
            out
        }

        fn open(&self, _package: &Package, ctx: &RouteContext) -> SirenResult<Box<dyn Model>> {
            let fail_once = ctx.route == Route::Npu;
            let bert_lens = if ctx.route == Route::Cpu {
                Arc::clone(&self.cpu_bert_lens)
            } else {
                Arc::new(std::sync::Mutex::new(Vec::new()))
            };
            let runner = Arc::new(CountingRunner {
                inner: Arc::clone(&self.shared_cpu),
                route: ctx.route,
                fail_decoder_once: AtomicBool::new(fail_once),
                bert_lens,
            });
            Ok(Box::new(KokoroEngineModel::new(
                self.info.clone(),
                runner,
                self.frontend.clone(),
            )))
        }
    }

    #[test]
    fn suite_kokoro() {
        let root = repo_root();
        let Some(gguf_path) = [
            root.join(".local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf"),
            root.join("../../scratch/kokoro-model/siren-kokoro-82m-f16.gguf"),
        ]
        .into_iter()
        .find(|p| p.is_file()) else {
            eprintln!("SKIP: suite_kokoro (siren-kokoro-82m-f16.gguf not found)");
            return;
        };

        let (model_dir, _tmp_dir) = prepare_real_model_dir(&gguf_path);
        let pkg = siren_core::package::load_package(&model_dir).expect("load kokoro package");
        let frontend = KokoroTextFrontend::load_package(&pkg).expect("load kokoro frontend");

        // Reference oracle backed by KokoroTextFrontend + direct KokoroModel.
        let oracle_model = Arc::new(KokoroModel::load(&gguf_path).expect("load oracle model"));
        let ref_frontend = frontend.clone();
        let ref_pkg_voices = pkg.voices.clone();
        let ref_default_voice = pkg.default_voice.clone();
        let ref_fn = {
            let m = Arc::clone(&oracle_model);
            Arc::new(move |text: &str, voice: Option<&str>, speed: f32| {
                let vid = voice.unwrap_or(&ref_default_voice);
                let lang = ref_pkg_voices
                    .iter()
                    .find(|v| v.id == vid)
                    .map(|v| v.language.as_str())
                    .unwrap_or("en-US");
                let mut pcm = Vec::new();
                for span in split_sentences(text) {
                    let (phonemes, _unk) = ref_frontend
                        .phonemize_for_language(span.slice(text), lang)
                        .expect("oracle phonemize failed");
                    if !siren_families::kokoro::family::has_spoken_phoneme(&phonemes) {
                        continue;
                    }
                    let syn = m
                        .synthesize_phonemes_with_threads(
                            2,
                            &phonemes,
                            vid,
                            speed,
                            KOKORO_DEFAULT_SEED,
                        )
                        .expect("oracle synthesis failed");
                    pcm.extend(syn.audio.into_iter().map(float_to_pcm16));
                }
                pcm
            })
        };

        // 1. Run shared conformance suite on real registered "kokoro" family.
        let spec = FamilySuiteSpec {
            family_id: "kokoro",
            model_dir: model_dir.clone(),
            route: Route::Cpu,
            phone: Some(Phone {
                has_cpu: true,
                has_gpu: false,
                has_npu: false,
                npu_arch: 0,
            }),
            reference_audio: Some(ref_fn),
            fallback_model_dir: None,
            non_default_voice: Some("am_adam".to_string()),
            long_text: None,
        };
        run_family_suite(&spec);

        // 1b. Verify plain-text normalization ("$5 on 3 May.") works end-to-end for US and UK.
        let norm_loaded = Engine::load(EngineConfig {
            model_dir: model_dir.clone(),
            route: Route::Cpu,
            threads: 2,
            ..Default::default()
        })
        .expect("load kokoro for plain-text check");
        for voice in ["af_heart", "bf_emma"] {
            let mut pcm = Vec::new();
            let req = SpeakRequest {
                text: "$5 on 3 May.",
                voice: Some(voice),
                speed: 1.0,
                job: 1,
                route: Route::Auto,
                pronunciation_rules: true,
            };
            let (st, res) = norm_loaded.engine.speak(&req, |chunk| {
                pcm.extend_from_slice(chunk.samples);
                1
            });
            assert_eq!(st, SirenStatus::Ok, "voice {voice} failed");
            assert!(res.samples > 0, "voice {voice} produced empty audio");
            assert_eq!(res.unknown_symbols, 0, "voice {voice} had unknown symbols");
        }
        norm_loaded.engine.shutdown();

        // 2. Verify Route::Auto speed check executes cleanly (non-flaky under shared host load)
        //    and rejects when the RTF threshold is tighter than achievable.
        let has_real_gpu = siren_vulkan::probe_gpu();
        let auto_cfg = EngineConfig {
            model_dir: model_dir.clone(),
            route: Route::Auto,
            threads: 4,
            max_realtime_factor: 20.0,
            ..Default::default()
        };
        let auto_loaded = Engine::load(auto_cfg).expect("Route::Auto load failed");
        let expected_auto_route = if has_real_gpu { Route::Gpu } else { Route::Cpu };
        assert_eq!(auto_loaded.engine.active_route(), expected_auto_route);
        auto_loaded.engine.shutdown();

        let too_slow_err = match Engine::load(EngineConfig {
            model_dir: model_dir.clone(),
            route: Route::Auto,
            threads: 2,
            max_realtime_factor: 0.0001,
            ..Default::default()
        }) {
            Ok(_) => panic!("Route::Auto with impossible RTF threshold must fail"),
            Err(e) => e,
        };
        assert_eq!(too_slow_err.status, SirenStatus::HardwareFailed);

        // 3. Verify real-model mid-sentence fallback via Progress -> resume() is bit-for-bit identical.
        let weights = KokoroWeights::load(&gguf_path).expect("load weights for fallback");
        let shared_cpu = Arc::new(CpuStageRunner::new(weights, 2));
        let cpu_bert_lens = Arc::new(std::sync::Mutex::new(Vec::new()));
        let fb_fam_id = "kokoro-real-fallback-test";
        let fb_dir = TempDir::new("real-fallback");
        write_mock_model_dir(&fb_dir.0, fb_fam_id, "kokoro-real-fallback", b"fb");
        let info = ModelInfo {
            id: "kokoro-real-fallback".to_string(),
            name: "Kokoro Real Fallback".to_string(),
            family: fb_fam_id.to_string(),
            license: "Apache-2.0".to_string(),
            sample_rate: KOKORO_SAMPLE_RATE as i32,
            min_speed: KOKORO_MIN_SPEED,
            max_speed: KOKORO_MAX_SPEED,
            default_voice: "af_heart".to_string(),
            memory_bytes: 0,
            voices: vec![
                Voice {
                    id: "af_heart".to_string(),
                    name: "Heart".to_string(),
                    language: "en-US".to_string(),
                },
                Voice {
                    id: "am_adam".to_string(),
                    name: "Adam".to_string(),
                    language: "en-US".to_string(),
                },
            ],
        };
        let _reg = register_test_family(Arc::new(RealFallbackFamily {
            id: fb_fam_id,
            shared_cpu,
            frontend: frontend.clone(),
            cpu_bert_lens: Arc::clone(&cpu_bert_lens),
            info,
        }));

        let fb_loaded = Engine::load(EngineConfig {
            model_dir: fb_dir.0.clone(),
            route: Route::Auto,
            threads: 4,
            max_realtime_factor: 20.0,
            phone_override: Some(Phone {
                has_cpu: true,
                has_gpu: false,
                has_npu: true,
                npu_arch: 75,
            }),
            ..Default::default()
        })
        .expect("real fallback load");
        let mut fb_pcm = Vec::new();
        let (fb_status, fb_res) =
            fb_loaded
                .engine
                .speak(&SpeakRequest::new("hello world", 1), |chunk| {
                    fb_pcm.extend_from_slice(chunk.samples);
                    1
                });
        fb_loaded.engine.shutdown();
        assert_eq!(fb_status, SirenStatus::Ok);
        assert!(fb_res.fallbacks >= 1);
        let (fb_ph, _) = frontend
            .phonemize_for_language("hello world", "en-US")
            .expect("phonemize hello world");
        let fb_n_tok = oracle_model
            .tokenize_phonemes(&fb_ph)
            .expect("tokenize hello world")
            .0
            .len();
        let recorded_lens = cpu_bert_lens.lock().expect("bert_lens lock").clone();
        assert_eq!(
            recorded_lens.len(),
            1,
            "expected only fallback speed test prepare call on CPU, got {recorded_lens:?}"
        );
        assert_ne!(
            recorded_lens[0], fb_n_tok,
            "CPU unexpectedly re-prepared the resumed sentence"
        );

        let direct_fb = oracle_model
            .synthesize_phonemes_with_threads(
                2,
                &fb_ph,
                oracle_model.default_voice(),
                1.0,
                KOKORO_DEFAULT_SEED,
            )
            .expect("direct fallback baseline");
        let direct_fb_pcm: Vec<i16> = direct_fb.audio.into_iter().map(float_to_pcm16).collect();
        assert_eq!(fb_pcm, direct_fb_pcm);

        // 4. Verify sents_ph.txt direct parity through CliPhonemeRunner matches direct KokoroModel
        //    bit-for-bit.
        let sents_path = [
            repo_root().join(".local/scratch/phone-gate/ref/dist/inputs/sents_ph.txt"),
            repo_root().join("../../scratch/phone-gate/ref/dist/inputs/sents_ph.txt"),
        ]
        .into_iter()
        .find(|p| p.is_file());
        if let Some(sents_path) = sents_path {
            use std::time::Instant;

            let text = fs::read_to_string(&sents_path).expect("read sents_ph.txt");
            let lines: Vec<String> = text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(ToOwned::to_owned)
                .collect();

            let cli_runner =
                CliPhonemeRunner::load(&model_dir, Some("kokoro"), 2).expect("load cli runner");
            let t_cli = Instant::now();
            let cli_run = cli_runner
                .run_lines(&lines, Some(oracle_model.default_voice()), 1.0, false)
                .expect("cli phoneme run");
            let cli_ms = t_cli.elapsed().as_secs_f64() * 1000.0;

            let t_dir = Instant::now();
            let mut direct_pcm = Vec::new();
            for line in &lines {
                let syn = oracle_model
                    .synthesize_phonemes_with_threads(
                        2,
                        line,
                        oracle_model.default_voice(),
                        1.0,
                        KOKORO_DEFAULT_SEED,
                    )
                    .expect("direct sents_ph");
                direct_pcm.extend(syn.audio.into_iter().map(float_to_pcm16));
            }
            let direct_ms = t_dir.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[suite_kokoro] sents_ph parity: samples={} direct_ms={direct_ms:.1} cli_ms={cli_ms:.1} first_audio_ms={:.1}",
                cli_run.pcm_all.len(),
                cli_run.first_audio_ms
            );
            assert_eq!(cli_run.pcm_all, direct_pcm);
        }
    }

    #[test]
    fn kokoro_auto_route_order_gpu_skip_and_fallbacks() {
        use siren_engine::GpuProbe;
        use siren_engine::engine::route_skip_bit;

        let root = repo_root();
        let Some(gguf_path) = [
            root.join(".local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf"),
            root.join("../../scratch/kokoro-model/siren-kokoro-82m-f16.gguf"),
        ]
        .into_iter()
        .find(|p| p.is_file()) else {
            eprintln!(
                "SKIP: kokoro_auto_route_order_gpu_skip_and_fallbacks (siren-kokoro-82m-f16.gguf not found)"
            );
            return;
        };

        let (model_dir, _tmp_dir) = prepare_real_model_dir(&gguf_path);
        let make_probe = |result: bool| -> (Arc<AtomicUsize>, GpuProbe) {
            let count = Arc::new(AtomicUsize::new(0));
            let count_c = Arc::clone(&count);
            let probe = GpuProbe::new(move || {
                count_c.fetch_add(1, Ordering::AcqRel);
                result
            });
            (count, probe)
        };
        let has_real_gpu = siren_vulkan::probe_gpu();
        let host_phone = siren_engine::routes::detect_phone_with(None);

        // 1. No NPU + GPU available -> AUTO selects Route::Gpu and speaks cleanly.
        if has_real_gpu {
            let loaded = Engine::load(EngineConfig {
                model_dir: model_dir.clone(),
                route: Route::Auto,
                threads: 4,
                phone_override: Some(Phone {
                    has_cpu: true,
                    has_gpu: true,
                    has_npu: false,
                    npu_arch: 0,
                }),
                max_realtime_factor: 20.0,
                ..Default::default()
            })
            .expect("AUTO load with GPU+CPU should select Route::Gpu");
            assert_eq!(loaded.engine.active_route(), Route::Gpu);

            let mut pcm = Vec::new();
            let (st, res) = loaded
                .engine
                .speak(&SpeakRequest::new("Hello world.", 1), |chunk| {
                    pcm.extend_from_slice(chunk.samples);
                    1
                });
            assert_eq!(st, SirenStatus::Ok);
            assert_eq!(res.route, Route::Gpu);
            assert!(res.samples > 0 && !pcm.is_empty());
            let peak = pcm.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
            assert!(peak > 100, "expected audible GPU PCM, peak={peak}");
            loaded.engine.shutdown();
        } else {
            eprintln!(
                "[suite_kokoro] NOTE: no Vulkan GPU on host; skipping real Route::Gpu selection assertions"
            );
        }

        // 2. skip_routes = SKIP_GPU with phone_override -> selects Route::Cpu without GPU failure.
        {
            let loaded = Engine::load(EngineConfig {
                model_dir: model_dir.clone(),
                route: Route::Auto,
                threads: 4,
                skip_routes: route_skip_bit(Route::Gpu),
                phone_override: Some(Phone {
                    has_cpu: true,
                    has_gpu: true,
                    has_npu: false,
                    npu_arch: 0,
                }),
                max_realtime_factor: 20.0,
                ..Default::default()
            })
            .expect("AUTO load with SKIP_GPU should select Route::Cpu");
            assert_eq!(loaded.engine.active_route(), Route::Cpu);
            assert!(
                !loaded.detail.to_ascii_lowercase().contains("gpu:"),
                "unexpected gpu detail when skipped: {}",
                loaded.detail
            );
            loaded.engine.shutdown();
        }

        // 3. skip_routes = SKIP_GPU without phone_override -> does NOT even probe Vulkan.
        {
            let (probe_calls, probe) = make_probe(true);
            let loaded = Engine::load(EngineConfig {
                model_dir: model_dir.clone(),
                route: Route::Auto,
                threads: 4,
                skip_routes: route_skip_bit(Route::Gpu),
                gpu_probe: Some(probe),
                max_realtime_factor: 20.0,
                ..Default::default()
            })
            .expect("AUTO load with SKIP_GPU and counting probe should select Route::Cpu");
            assert_eq!(loaded.engine.active_route(), Route::Cpu);
            assert_eq!(
                probe_calls.load(Ordering::Acquire),
                0,
                "SKIP_GPU must not probe Vulkan"
            );
            loaded.engine.shutdown();
        }

        // 4. has_gpu=false -> falls back cleanly to Route::Cpu.
        {
            let loaded = Engine::load(EngineConfig {
                model_dir: model_dir.clone(),
                route: Route::Auto,
                threads: 4,
                phone_override: Some(Phone {
                    has_cpu: true,
                    has_gpu: false,
                    has_npu: false,
                    npu_arch: 0,
                }),
                max_realtime_factor: 20.0,
                ..Default::default()
            })
            .expect("AUTO load with has_gpu=false should select Route::Cpu");
            assert_eq!(loaded.engine.active_route(), Route::Cpu);
            loaded.engine.shutdown();
        }

        // 5. gpu_probe returning false (without phone_override) -> probes once, falls back to Route::Cpu.
        if !host_phone.has_npu {
            let (probe_calls, probe) = make_probe(false);
            let loaded = Engine::load(EngineConfig {
                model_dir: model_dir.clone(),
                route: Route::Auto,
                threads: 4,
                gpu_probe: Some(probe),
                max_realtime_factor: 20.0,
                ..Default::default()
            })
            .expect("AUTO load with gpu_probe=false should fall back to Route::Cpu");
            assert_eq!(loaded.engine.active_route(), Route::Cpu);
            assert_eq!(probe_calls.load(Ordering::Acquire), 1);
            assert!(
                loaded.detail.contains("gpu: unavailable"),
                "expected 'gpu: unavailable' in detail, got '{}'",
                loaded.detail
            );
            loaded.engine.shutdown();
        }

        // 6. has_npu=true (arch 75) on a host without Hexagon DSP -> tries NPU first,
        //    falls back to GPU (if available), and to CPU if GPU is skipped.
        if !host_phone.has_npu {
            let all_phone = Phone {
                has_cpu: true,
                has_gpu: true,
                has_npu: true,
                npu_arch: 75,
            };

            let loaded = Engine::load(EngineConfig {
                model_dir: model_dir.clone(),
                route: Route::Auto,
                threads: 4,
                phone_override: Some(all_phone),
                max_realtime_factor: 20.0,
                ..Default::default()
            })
            .expect("AUTO load with unavailable NPU should fall back cleanly");
            let expected = if has_real_gpu { Route::Gpu } else { Route::Cpu };
            assert_eq!(loaded.engine.active_route(), expected);
            assert!(
                loaded.detail.to_ascii_lowercase().contains("npu"),
                "expected NPU attempt recorded in detail, got '{}'",
                loaded.detail
            );
            loaded.engine.shutdown();

            let loaded_cpu = Engine::load(EngineConfig {
                model_dir: model_dir.clone(),
                route: Route::Auto,
                threads: 4,
                skip_routes: route_skip_bit(Route::Gpu),
                phone_override: Some(all_phone),
                max_realtime_factor: 20.0,
                ..Default::default()
            })
            .expect("AUTO load with unavailable NPU and SKIP_GPU should fall back to Route::Cpu");
            assert_eq!(loaded_cpu.engine.active_route(), Route::Cpu);
            assert!(
                loaded_cpu.detail.to_ascii_lowercase().contains("npu"),
                "expected NPU attempt recorded in detail, got '{}'",
                loaded_cpu.detail
            );
            assert!(
                !loaded_cpu.detail.to_ascii_lowercase().contains("gpu:"),
                "unexpected gpu detail when skipped: {}",
                loaded_cpu.detail
            );
            loaded_cpu.engine.shutdown();
        }
    }
}

#[cfg(feature = "phonon")]
mod phonon_suite {
    use std::fs::{self, File};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use siren_core::error::{SirenError, SirenResult, SirenStatus};
    use siren_core::family::{
        AudioSink, Family, Model, ModelInfo, Phone, Progress, Route, RouteAbortSignal,
        RouteContext, Sentence, Speech, Step, StepKind, Voice,
    };
    use siren_core::package::Package;
    use siren_engine::engine::{Engine, EngineConfig, SpeakRequest};
    use siren_engine::registry::register_test_family;
    use siren_engine::suite::{FamilySuiteSpec, check_family_suite};

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
    }

    fn find_publisher_dir() -> Option<PathBuf> {
        let root = repo_root();
        let candidates = [
            root.join(".local/scratch/phonon-model"),
            root.join("../../scratch/phonon-model"),
        ];
        candidates
            .into_iter()
            .find(|p| p.join("model.q8.gguf").is_file())
    }

    fn build_temp_package(src_dir: &Path, tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "siren-engine-phonon-suite-{}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let zeros_sha = "0".repeat(64);
        let mut entries = Vec::new();
        for (role, rel) in [
            ("model", "model.q8.gguf"),
            ("config", "config.json"),
            ("tokenizer", "tokenizer.json"),
            ("voice.default", "default-voice.safetensors"),
            ("voice.easton", "voices/easton.safetensors"),
        ] {
            let src = src_dir.join(rel);
            let dst = dir.join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            if fs::hard_link(&src, &dst).is_err() {
                fs::copy(&src, &dst).unwrap();
            }
            let size = fs::metadata(&src).unwrap().len();
            entries.push(format!(
                r#""{role}": {{"path": "{rel}", "size": {size}, "sha256": "{zeros_sha}"}}"#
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
                "voices": [
                    {{"id": "default", "name": "Default", "language": "en", "file": "voice.default"}},
                    {{"id": "easton", "name": "Easton", "language": "en", "file": "voice.easton"}}
                ]
            }}"#,
            entries.join(",")
        );
        let mut f = File::create(dir.join("siren.json")).unwrap();
        f.write_all(manifest.as_bytes()).unwrap();
        dir
    }

    struct FailingFirstRouteFamily {
        inner: Arc<dyn Family>,
        fail_npu_at_step: usize,
        npu_failed: Arc<AtomicBool>,
    }

    struct FailingSpeech {
        inner: Box<dyn Speech>,
        step: usize,
        fail_at: usize,
        failed: Arc<AtomicBool>,
    }

    impl Speech for FailingSpeech {
        fn next(&mut self, sink: &mut dyn AudioSink) -> SirenResult<Step> {
            self.step += 1;
            if self.step == self.fail_at && !self.failed.swap(true, Ordering::SeqCst) {
                return Err(SirenError::hardware_failed(
                    "injected phonon NPU mid-sentence fail",
                ));
            }
            self.inner.next(sink)
        }
        fn progress(&self) -> Progress {
            self.inner.progress()
        }
    }

    struct FailingModel {
        inner: Box<dyn Model>,
        fail_at: usize,
        failed: Arc<AtomicBool>,
    }

    impl Model for FailingModel {
        fn info(&self) -> &ModelInfo {
            self.inner.info()
        }
        fn start(
            &mut self,
            sentence: &Sentence,
            voice: &Voice,
            speed: f32,
        ) -> SirenResult<Box<dyn Speech>> {
            let s = self.inner.start(sentence, voice, speed)?;
            Ok(Box::new(FailingSpeech {
                inner: s,
                step: 0,
                fail_at: self.fail_at,
                failed: Arc::clone(&self.failed),
            }))
        }
        fn resume(&mut self, progress: &Progress) -> SirenResult<Box<dyn Speech>> {
            self.inner.resume(progress)
        }
    }

    impl Family for FailingFirstRouteFamily {
        fn id(&self) -> &'static str {
            "phonon"
        }
        fn check(&self, package: &Package) -> SirenResult<()> {
            self.inner.check(package)
        }
        fn routes(&self, _package: &Package, phone: &Phone) -> Vec<Route> {
            let mut r = Vec::new();
            if phone.has_npu {
                r.push(Route::Npu);
            }
            if phone.has_cpu {
                r.push(Route::Cpu);
            }
            r
        }
        fn open(&self, package: &Package, ctx: &RouteContext) -> SirenResult<Box<dyn Model>> {
            let mut cpu_ctx = ctx.clone();
            cpu_ctx.route = Route::Cpu;
            let inner = self.inner.open(package, &cpu_ctx)?;
            if ctx.route == Route::Npu {
                Ok(Box::new(FailingModel {
                    inner,
                    fail_at: self.fail_npu_at_step,
                    failed: Arc::clone(&self.npu_failed),
                }))
            } else {
                Ok(inner)
            }
        }
    }

    #[test]
    fn suite_phonon() {
        let Some(src_dir) = find_publisher_dir() else {
            eprintln!("[suite_phonon] skipping: publisher model dir not found");
            return;
        };
        let pkg_dir = build_temp_package(&src_dir, "real");

        // 1. Standard conformance suite on CPU.
        let spec = FamilySuiteSpec {
            family_id: "phonon",
            model_dir: pkg_dir.clone(),
            route: Route::Cpu,
            phone: Some(Phone {
                has_cpu: true,
                has_gpu: false,
                has_npu: false,
                npu_arch: 0,
            }),
            reference_audio: None,
            fallback_model_dir: None,
            non_default_voice: Some("easton".to_owned()),
            long_text: None,
        };
        check_family_suite(&spec).expect("phonon conformance suite should pass");

        // 2. Direct baseline PCM vs Route::Auto mid-sentence NPU->CPU fallback PCM must be bit-identical.
        let sent_text = "Hello world, this is a continuity test.";
        let loaded_ref = Engine::load(EngineConfig {
            model_dir: pkg_dir.clone(),
            route: Route::Cpu,
            threads: 2,
            ..Default::default()
        })
        .expect("load ref engine");
        let mut ref_pcm = Vec::new();
        let (st, res) = loaded_ref
            .engine
            .speak(&SpeakRequest::new(sent_text, 1), |chunk| {
                ref_pcm.extend_from_slice(chunk.samples);
                1
            });
        assert_eq!(st, SirenStatus::Ok);
        assert!(res.samples > 0);
        eprintln!(
            "[suite_phonon] single sentence: samples={} first_audio_ms={:.1} total_ms={:.1}",
            res.samples, res.first_output_ms, res.total_ms
        );

        // 2b. Plain-text normalization ("$5 on 3 May.") works end-to-end.
        let (norm_st, norm_res) = loaded_ref
            .engine
            .speak(&SpeakRequest::new("$5 on 3 May.", 2), |_| 1);
        loaded_ref.engine.shutdown();
        assert_eq!(norm_st, SirenStatus::Ok);
        assert!(norm_res.samples > 0);
        assert_eq!(norm_res.unknown_symbols, 0);

        let npu_failed = Arc::new(AtomicBool::new(false));
        let _guard = register_test_family(Arc::new(FailingFirstRouteFamily {
            inner: siren_families::phonon::family(),
            fail_npu_at_step: 2,
            npu_failed: Arc::clone(&npu_failed),
        }));
        let loaded_fb = Engine::load(EngineConfig {
            model_dir: pkg_dir.clone(),
            route: Route::Auto,
            threads: 2,
            phone_override: Some(Phone {
                has_cpu: true,
                has_gpu: false,
                has_npu: true,
                npu_arch: 75,
            }),
            ..Default::default()
        })
        .expect("load fallback engine");
        let mut fb_pcm = Vec::new();
        let (st_fb, res_fb) = loaded_fb
            .engine
            .speak(&SpeakRequest::new(sent_text, 1), |chunk| {
                fb_pcm.extend_from_slice(chunk.samples);
                1
            });
        loaded_fb.engine.shutdown();
        assert_eq!(st_fb, SirenStatus::Ok);
        assert!(
            npu_failed.load(Ordering::SeqCst),
            "NPU failure should have fired"
        );
        assert_eq!(res_fb.route, Route::Cpu);
        assert_eq!(
            fb_pcm, ref_pcm,
            "mid-sentence fallback PCM must be bit-identical to uninterrupted CPU run"
        );

        // 3. Direct speed check via Model::start -> Speech::next on 2 threads.
        let fam = siren_families::phonon::family();
        let pkg = siren_core::package::load_package(&pkg_dir).unwrap();
        let mut m = fam
            .open(
                &pkg,
                &RouteContext {
                    route: Route::Cpu,
                    threads: 2,
                    dsp_lib_dir: None,
                    pipeline_cache_dir: None,
                    low_priority: true,
                    call_timeout: Duration::ZERO,
                    npu_wait_limit: Duration::from_millis(1000),
                    on_npu_waiting: None,
                    abort_signal: RouteAbortSignal::new(),
                },
            )
            .unwrap();
        let v = m.info().find_voice("default").unwrap().clone();
        let speed_text = m.speed_test_text().to_owned();
        let sent = Sentence {
            text_end: speed_text.len(),
            text: speed_text,
            text_start: 0,
            segment: 0,
        };
        let mut speech = m.start(&sent, &v, 1.0).unwrap();
        struct CountSink(usize);
        impl AudioSink for CountSink {
            fn emit(&mut self, s: &[i16]) {
                self.0 += s.len();
            }
        }
        let mut sink = CountSink(0);
        let t0 = std::time::Instant::now();
        let mut steps = 0usize;
        loop {
            steps += 1;
            if speech.next(&mut sink).unwrap().kind == StepKind::Done {
                break;
            }
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        let audio_s = sink.0 as f64 / 24_000.0;
        eprintln!(
            "[suite_phonon] speed test (2t): audio_s={audio_s:.3} elapsed_s={elapsed_s:.3} rtf={:.3} steps={steps}",
            elapsed_s / audio_s.max(1e-6)
        );

        let _ = fs::remove_dir_all(&pkg_dir);
    }
}

#[cfg(feature = "soprano")]
mod soprano_suite {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use siren_core::error::{SirenError, SirenResult, SirenStatus};
    use siren_core::family::{
        AudioSink, Family, Model, ModelInfo, Phone, Progress, Route, RouteAbortSignal,
        RouteContext, Sentence, Speech, Step, StepKind, Voice,
    };
    use siren_core::package::Package;
    use siren_core::wav::write_pcm16_wav;
    use siren_engine::engine::{Engine, EngineConfig, SpeakRequest};
    use siren_engine::registry::register_test_family;
    use siren_engine::suite::{FamilySuiteSpec, check_family_suite};

    const SOPRANO_SAMPLE_RATE: i32 = 32_000;

    struct CleanupDir(PathBuf);

    impl Drop for CleanupDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
    }

    fn find_soprano_dir() -> Option<PathBuf> {
        let root = repo_root();
        let candidates = [
            root.join(".local/scratch/soprano"),
            root.join("../../scratch/soprano"),
        ];
        candidates.into_iter().find(|p| {
            p.join("Soprano-1.1-80M-Q8_0.gguf").is_file()
                && p.join("mmproj-Soprano-1.1-80M-F16.gguf").is_file()
        })
    }

    fn find_listen_wav_17() -> Option<PathBuf> {
        let root = repo_root();
        let candidates = [
            root.join(".local/listen/17-soprano-rust.wav"),
            root.join("../../listen/17-soprano-rust.wav"),
        ];
        candidates.into_iter().find(|p| p.is_file())
    }

    fn build_temp_package(src_dir: &Path, tag: &str) -> CleanupDir {
        let dir = std::env::temp_dir().join(format!(
            "siren-engine-soprano-suite-{}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp soprano package dir");

        for fname in [
            "Soprano-1.1-80M-Q8_0.gguf",
            "mmproj-Soprano-1.1-80M-F16.gguf",
        ] {
            let src = src_dir.join(fname);
            let dst = dir.join(fname);
            if fs::hard_link(&src, &dst).is_err() {
                fs::copy(&src, &dst).expect("copy soprano gguf");
            }
        }
        let manifest_src = repo_root().join("models/soprano/siren.json");
        fs::copy(&manifest_src, dir.join("siren.json")).expect("copy models/soprano/siren.json");
        CleanupDir(dir)
    }

    struct FailingFirstRouteFamily {
        inner: Arc<dyn Family>,
        fail_npu_at_step: usize,
        npu_failed: Arc<AtomicBool>,
    }

    struct FailingSpeech {
        inner: Box<dyn Speech>,
        step: usize,
        fail_at: usize,
        failed: Arc<AtomicBool>,
    }

    impl Speech for FailingSpeech {
        fn next(&mut self, sink: &mut dyn AudioSink) -> SirenResult<Step> {
            self.step += 1;
            if self.step == self.fail_at && !self.failed.swap(true, Ordering::SeqCst) {
                return Err(SirenError::hardware_failed(
                    "injected soprano NPU mid-sentence fail",
                ));
            }
            self.inner.next(sink)
        }

        fn progress(&self) -> Progress {
            self.inner.progress()
        }
    }

    struct FailingModel {
        inner: Box<dyn Model>,
        fail_at: usize,
        failed: Arc<AtomicBool>,
    }

    impl Model for FailingModel {
        fn info(&self) -> &ModelInfo {
            self.inner.info()
        }

        fn start(
            &mut self,
            sentence: &Sentence,
            voice: &Voice,
            speed: f32,
        ) -> SirenResult<Box<dyn Speech>> {
            let s = self.inner.start(sentence, voice, speed)?;
            Ok(Box::new(FailingSpeech {
                inner: s,
                step: 0,
                fail_at: self.fail_at,
                failed: Arc::clone(&self.failed),
            }))
        }

        fn resume(&mut self, progress: &Progress) -> SirenResult<Box<dyn Speech>> {
            self.inner.resume(progress)
        }
    }

    impl Family for FailingFirstRouteFamily {
        fn id(&self) -> &'static str {
            "soprano"
        }

        fn check(&self, package: &Package) -> SirenResult<()> {
            self.inner.check(package)
        }

        fn routes(&self, _package: &Package, phone: &Phone) -> Vec<Route> {
            let mut r = Vec::new();
            if phone.has_npu {
                r.push(Route::Npu);
            }
            if phone.has_cpu {
                r.push(Route::Cpu);
            }
            r
        }

        fn open(&self, package: &Package, ctx: &RouteContext) -> SirenResult<Box<dyn Model>> {
            let mut cpu_ctx = ctx.clone();
            cpu_ctx.route = Route::Cpu;
            let inner = self.inner.open(package, &cpu_ctx)?;
            if ctx.route == Route::Npu {
                Ok(Box::new(FailingModel {
                    inner,
                    fail_at: self.fail_npu_at_step,
                    failed: Arc::clone(&self.npu_failed),
                }))
            } else {
                Ok(inner)
            }
        }
    }

    #[test]
    fn suite_soprano() {
        let Some(src_dir) = find_soprano_dir() else {
            eprintln!("[suite_soprano] skipping: soprano model dir not found");
            return;
        };
        let pkg_guard = build_temp_package(&src_dir, "real");
        let pkg_dir = &pkg_guard.0;

        // 1. Standard conformance suite on CPU.
        let spec = FamilySuiteSpec {
            family_id: "soprano",
            model_dir: pkg_dir.clone(),
            route: Route::Cpu,
            phone: Some(Phone {
                has_cpu: true,
                has_gpu: false,
                has_npu: false,
                npu_arch: 0,
            }),
            reference_audio: None,
            fallback_model_dir: None,
            non_default_voice: None,
            long_text: None,
        };
        check_family_suite(&spec).expect("soprano conformance suite should pass");

        // 2. Verify 32 kHz reaches the caller on ModelInfo and every delivered chunk,
        //    plus plain-text normalization ("$5 on 3 May.").
        let sent_text = "The quick brown fox jumps over the lazy dog.";
        let loaded_ref = Engine::load(EngineConfig {
            model_dir: pkg_dir.clone(),
            route: Route::Cpu,
            threads: 2,
            ..Default::default()
        })
        .expect("load ref soprano engine");
        assert_eq!(
            loaded_ref.engine.model_info().sample_rate,
            SOPRANO_SAMPLE_RATE,
            "Soprano ModelInfo must report 32 kHz"
        );
        assert!(loaded_ref.engine.model_info().is_fixed_speed());

        let mut ref_pcm = Vec::new();
        let mut saw_chunks = 0usize;
        let (st, res) = loaded_ref
            .engine
            .speak(&SpeakRequest::new(sent_text, 1), |chunk| {
                assert_eq!(
                    chunk.sample_rate, SOPRANO_SAMPLE_RATE,
                    "every Soprano chunk must deliver 32 kHz to caller"
                );
                saw_chunks += 1;
                ref_pcm.extend_from_slice(chunk.samples);
                1
            });
        assert_eq!(st, SirenStatus::Ok);
        assert!(res.samples > 0);
        assert!(saw_chunks >= 2, "expected streaming multi-chunk delivery");
        eprintln!(
            "[suite_soprano] single sentence: samples={} chunks={saw_chunks} sr={} first_audio_ms={:.1} total_ms={:.1}",
            res.samples, SOPRANO_SAMPLE_RATE, res.first_output_ms, res.total_ms
        );

        let (norm_st, norm_res) =
            loaded_ref
                .engine
                .speak(&SpeakRequest::new("$5 on 3 May.", 2), |chunk| {
                    assert_eq!(chunk.sample_rate, SOPRANO_SAMPLE_RATE);
                    1
                });
        assert_eq!(norm_st, SirenStatus::Ok);
        assert!(norm_res.samples > 0);
        assert_eq!(norm_res.unknown_symbols, 0);

        // 2b. Verify para.txt through Engine::speak matches 17-soprano-rust.wav across the speech
        //     waveform while removing its ~-64 dBFS 16 kHz Nyquist tone (zero_dc_nyquist=true).
        if cfg!(not(debug_assertions))
            && let Some(ref_wav_path) = find_listen_wav_17()
            && src_dir.join("para.txt").is_file()
        {
            let para_text = fs::read_to_string(src_dir.join("para.txt")).expect("read para.txt");
            let mut para_pcm = Vec::new();
            let (para_st, para_res) =
                loaded_ref
                    .engine
                    .speak(&SpeakRequest::new(&para_text, 3), |chunk| {
                        assert_eq!(chunk.sample_rate, SOPRANO_SAMPLE_RATE);
                        para_pcm.extend_from_slice(chunk.samples);
                        1
                    });
            assert_eq!(para_st, SirenStatus::Ok);
            assert_eq!(para_res.samples as usize, para_pcm.len());
            let engine_wav = write_pcm16_wav(&para_pcm, SOPRANO_SAMPLE_RATE).expect("encode wav");
            let expected_wav = fs::read(&ref_wav_path).expect("read 17-soprano-rust.wav");
            assert_eq!(
                engine_wav.len(),
                expected_wav.len(),
                "Engine::speak output length for para.txt must match 17-soprano-rust.wav"
            );
            assert_eq!(
                &engine_wav[..44],
                &expected_wav[..44],
                "WAV header for para.txt must match 17-soprano-rust.wav"
            );
            let ref_pcm: Vec<i16> = expected_wav[44..]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| i16::from_le_bytes(c))
                .collect();
            assert_eq!(para_pcm.len(), ref_pcm.len());
            let nyq_dbfs = |samples: &[i16]| -> f64 {
                let acc: f64 = samples
                    .iter()
                    .enumerate()
                    .map(|(i, &s)| {
                        let v = f64::from(s) / 32768.0;
                        if (i & 1) == 0 { v } else { -v }
                    })
                    .sum();
                20.0 * (acc.abs() / samples.len() as f64).max(1e-12).log10()
            };
            let ref_nyq_db = nyq_dbfs(&ref_pcm);
            let new_nyq_db = nyq_dbfs(&para_pcm);
            let mut max_abs_diff = 0i32;
            let (mut sum_xy, mut sum_xx, mut sum_yy) = (0.0f64, 0.0f64, 0.0f64);
            for (&a, &b) in para_pcm.iter().zip(ref_pcm.iter()) {
                let d = (i32::from(a) - i32::from(b)).abs();
                if d > max_abs_diff {
                    max_abs_diff = d;
                }
                let fa = f64::from(a);
                let fb = f64::from(b);
                sum_xy += fa * fb;
                sum_xx += fa * fa;
                sum_yy += fb * fb;
            }
            let corr = sum_xy / (sum_xx * sum_yy).sqrt();
            assert!(
                ref_nyq_db > -70.0,
                "expected legacy 17-soprano-rust.wav to contain ~-64 dBFS Nyquist tone, got {ref_nyq_db:.1} dBFS"
            );
            assert!(
                new_nyq_db < -100.0,
                "Engine::speak para.txt Nyquist tone must be suppressed (< -100 dBFS), got {new_nyq_db:.1} dBFS"
            );
            assert!(
                corr > 0.9999 && max_abs_diff <= 80,
                "Engine::speak para.txt speech drifted from 17-soprano-rust.wav: corr={corr:.6} max_abs_diff={max_abs_diff}"
            );
            eprintln!(
                "[suite_soprano] para.txt matches 17-soprano-rust.wav (corr={corr:.6}, max_diff={max_abs_diff} LSB) with Nyquist suppressed ({ref_nyq_db:.1} -> {new_nyq_db:.1} dBFS): samples={} first_audio_ms={:.1} total_ms={:.1}",
                para_pcm.len(),
                para_res.first_output_ms,
                para_res.total_ms
            );
        }
        loaded_ref.engine.shutdown();

        // 3. Direct baseline PCM vs Route::Auto mid-sentence NPU->CPU fallback must be bit-identical.
        let npu_failed = Arc::new(AtomicBool::new(false));
        let _guard = register_test_family(Arc::new(FailingFirstRouteFamily {
            inner: siren_families::soprano::family(),
            fail_npu_at_step: 2,
            npu_failed: Arc::clone(&npu_failed),
        }));
        let loaded_fb = Engine::load(EngineConfig {
            model_dir: pkg_dir.clone(),
            route: Route::Auto,
            threads: 2,
            max_realtime_factor: 20.0,
            phone_override: Some(Phone {
                has_cpu: true,
                has_gpu: false,
                has_npu: true,
                npu_arch: 75,
            }),
            ..Default::default()
        })
        .expect("load fallback soprano engine");
        let mut fb_pcm = Vec::new();
        let (st_fb, res_fb) = loaded_fb
            .engine
            .speak(&SpeakRequest::new(sent_text, 1), |chunk| {
                assert_eq!(chunk.sample_rate, SOPRANO_SAMPLE_RATE);
                fb_pcm.extend_from_slice(chunk.samples);
                1
            });
        loaded_fb.engine.shutdown();
        assert_eq!(st_fb, SirenStatus::Ok);
        assert!(
            npu_failed.load(Ordering::SeqCst),
            "NPU failure should have fired"
        );
        assert_eq!(res_fb.route, Route::Cpu);
        assert!(res_fb.fallbacks >= 1);
        assert_eq!(
            fb_pcm, ref_pcm,
            "mid-sentence fallback PCM must be bit-identical to uninterrupted CPU run"
        );

        // 4. Direct speed check via Model::start -> Speech::next on 2 threads at 32 kHz.
        let fam = siren_families::soprano::family();
        let pkg = siren_core::package::load_package(pkg_dir).unwrap();
        let mut m = fam
            .open(
                &pkg,
                &RouteContext {
                    route: Route::Cpu,
                    threads: 2,
                    dsp_lib_dir: None,
                    pipeline_cache_dir: None,
                    low_priority: true,
                    call_timeout: Duration::ZERO,
                    npu_wait_limit: Duration::from_millis(1000),
                    on_npu_waiting: None,
                    abort_signal: RouteAbortSignal::new(),
                },
            )
            .unwrap();
        let v = m.info().find_voice("default").unwrap().clone();
        let speed_text = m.speed_test_text().to_owned();
        let sent = Sentence {
            text_end: speed_text.len(),
            text: speed_text,
            text_start: 0,
            segment: 0,
        };
        let mut speech = m.start(&sent, &v, 1.0).unwrap();
        struct CountSink(usize);
        impl AudioSink for CountSink {
            fn emit(&mut self, s: &[i16]) {
                self.0 += s.len();
            }
        }
        let mut sink = CountSink(0);
        let t0 = std::time::Instant::now();
        let mut steps = 0usize;
        loop {
            steps += 1;
            if speech.next(&mut sink).unwrap().kind == StepKind::Done {
                break;
            }
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        let audio_s = sink.0 as f64 / SOPRANO_SAMPLE_RATE as f64;
        eprintln!(
            "[suite_soprano] speed test (2t, 32 kHz): audio_s={audio_s:.3} elapsed_s={elapsed_s:.3} rtf={:.3} steps={steps}",
            elapsed_s / audio_s.max(1e-6)
        );
    }
}
