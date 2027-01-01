//! Soprano Qwen3 LM fixture parity, repetition penalty, resume, normalization, and chunking tests.

#![cfg(feature = "soprano")]

use std::fs;
use std::path::{Path, PathBuf};

use siren_core::json::{JsonValue, parse_json_bytes};
use siren_core::tokenizer_bpe::{BpeOptions, BpePreTokenizer, BpeTokenizer};
use siren_cpu::CpuPool;
use siren_families::soprano::{
    SOPRANO_MAX_CHUNK_CHARS, SOPRANO_MAX_PROMPT_TEXT_TOKENS, SopranoAssets, SopranoLmSession,
    SopranoSamplingConfig, build_prompt_tokens, detect_hidden_state_loop, normalize_for_soprano,
    split_soprano_chunks, step_budget,
};

fn find_scratch_dir() -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "../../.local/scratch/soprano",
        "../../../../../.local/scratch/soprano",
    ] {
        let candidate = manifest.join(rel);
        if candidate.join("Soprano-1.1-80M-Q8_0.gguf").is_file()
            && candidate.join("mmproj-Soprano-1.1-80M-F16.gguf").is_file()
        {
            return Some(candidate);
        }
    }
    None
}

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/soprano")
        .join(name)
}

fn read_i32_fixture(name: &str) -> Vec<i32> {
    let bytes = fs::read(fixture_path(name)).expect("read i32 fixture");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(i32::from_le_bytes)
        .collect()
}

fn read_f32_fixture(name: &str) -> Vec<f32> {
    let bytes = fs::read(fixture_path(name)).expect("read f32 fixture");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

fn compare_f32(actual: &[f32], expected: &[f32]) -> (f32, f32, f64) {
    assert_eq!(actual.len(), expected.len());
    let n = actual.len() as f64;
    let mut max_abs = 0.0f32;
    let mut max_ref = 0.0f32;
    let mut sum_a = 0.0f64;
    let mut sum_e = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let diff = (a - e).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        if e.abs() > max_ref {
            max_ref = e.abs();
        }
        sum_a += f64::from(a);
        sum_e += f64::from(e);
    }
    let mean_a = sum_a / n;
    let mean_e = sum_e / n;
    let mut num = 0.0f64;
    let mut den_a = 0.0f64;
    let mut den_e = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let da = f64::from(a) - mean_a;
        let de = f64::from(e) - mean_e;
        num += da * de;
        den_a += da * da;
        den_e += de * de;
    }
    let r = if den_a > 0.0 && den_e > 0.0 {
        num / (den_a * den_e).sqrt()
    } else {
        0.0
    };
    (max_abs, max_ref, r)
}

fn argmax_lowest_tie(logits: &[f32]) -> i32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as i32
}

fn first_diff_idx(a: &[i32], b: &[i32]) -> Option<usize> {
    let n = a.len().min(b.len());
    for i in 0..n {
        if a[i] != b[i] {
            return Some(i);
        }
    }
    if a.len() != b.len() { Some(n) } else { None }
}

/// Runs teacher-forced hidden-state verification across all non-EOS frames.
fn teacher_force_h(
    assets: &SopranoAssets,
    pool: &CpuPool,
    prompt: &[i32],
    expected_gen: &[i32],
    expected_h: &[f32],
) -> (f32, f32, f64, Vec<(usize, i32, i32, f32)>) {
    let d = assets.backbone_config.d_model;
    let n_frames = expected_gen.len() - 1;
    assert_eq!(expected_h.len(), n_frames * d);
    let mut tf_h = Vec::with_capacity(n_frames * d);
    let mut close_flips = Vec::new();
    for step in 0..n_frames {
        let sess = SopranoLmSession::rebuild_from_tokens(
            assets,
            pool,
            prompt,
            &expected_gen[..step],
            SopranoSamplingConfig::greedy(),
        )
        .expect("teacher-force step");
        tf_h.extend_from_slice(sess.current_hidden());
        let logits = sess.current_logits();
        let got = argmax_lowest_tie(logits);
        let exp = expected_gen[step];
        if got != exp {
            let margin = logits[got as usize] - logits[exp as usize];
            close_flips.push((step, got, exp, margin));
        }
    }
    let (err, max_ref, r) = compare_f32(&tf_h, expected_h);
    (err, max_ref, r, close_flips)
}

#[test]
fn normalize_and_chunking_unit_tests() {
    let (money, unk) = normalize_for_soprano("$5 on 3 May");
    assert_eq!(unk, 0);
    assert!(
        money.contains("five") && money.contains("dollars"),
        "{money}"
    );
    assert!(!money.contains('$') && !money.contains('3'), "{money}");

    let (abbr, unk) = normalize_for_soprano("Dr. Smith met Mr. Jones.");
    assert_eq!(unk, 0);
    assert!(abbr.to_ascii_lowercase().contains("doctor"), "{abbr}");

    let (rough, unk) = normalize_for_soprano("Soooo good... really?? yes,, no!! 👍 日本");
    assert!(unk >= 3, "expected unknown symbols >= 3, got {unk}");
    assert!(rough.contains("Soo"), "{rough}");
    assert!(rough.contains("..."), "{rough}");
    assert!(
        !rough.contains("??") && !rough.contains(",,") && !rough.contains("!!"),
        "{rough}"
    );
    assert!(!rough.contains("  "), "{rough}");

    let (punct_dedup, _) = normalize_for_soprano("Hello.. world.");
    assert_eq!(punct_dedup, "Hello. world.");

    let (empty, unk) = normalize_for_soprano("!!! ??? 👍");
    assert!(empty.is_empty());
    assert!(unk >= 1);

    let (semi, unk) = normalize_for_soprano("first clause; second: third (note)");
    assert_eq!(unk, 0);
    assert!(
        !semi.contains(';') && !semi.contains(':') && !semi.contains('('),
        "{semi}"
    );

    // Tiny char tokenizer for deterministic chunking tests.
    let mut vocab = vec![
        "[UNK]".into(),
        "[TEXT]".into(),
        "[START]".into(),
        "[STOP]".into(),
    ];
    for ch in [' ', '.', ',', ';', '!', '?'].into_iter().chain('a'..='z') {
        vocab.push(ch.to_string());
    }
    let tok = BpeTokenizer::from_parts(
        vocab,
        &[],
        BpePreTokenizer::LowercaseDigitWordPunct,
        BpeOptions {
            pre_tokenizer_name: Some("soprano".into()),
            unk_id: Some(0),
            ..BpeOptions::default()
        },
    )
    .expect("tiny tokenizer");

    let whole_clause = "When the log file was rotated, the reader compared sizes instead of the first bytes, so it started over.";
    assert!(whole_clause.len() < SOPRANO_MAX_CHUNK_CHARS);
    let chunks = split_soprano_chunks(
        whole_clause,
        &tok,
        SOPRANO_MAX_CHUNK_CHARS,
        SOPRANO_MAX_PROMPT_TEXT_TOKENS,
    );
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0], whole_clause);

    let long_text = format!("{whole_clause}, {whole_clause}, {whole_clause}, {whole_clause}");
    let split = split_soprano_chunks(
        &long_text,
        &tok,
        SOPRANO_MAX_CHUNK_CHARS,
        SOPRANO_MAX_PROMPT_TEXT_TOKENS,
    );
    assert!(split.len() >= 2);
    for c in &split {
        assert!(c.chars().count() <= SOPRANO_MAX_CHUNK_CHARS);
        assert!(tok.encode(c).len() <= SOPRANO_MAX_PROMPT_TEXT_TOKENS);
    }

    assert_eq!(step_budget(8, 11, 1024), 96);
    assert_eq!(step_budget(200, 203, 1024), 512);
    assert_eq!(step_budget(200, 900, 1024), 124);

    // Loop detector: 18 identical frames -> true, 16 identical -> false.
    let d = 16;
    assert!(!detect_hidden_state_loop(&vec![1.0f32; 17 * d], d));
    assert!(detect_hidden_state_loop(&vec![1.0f32; 18 * d], d));
    let mut varied = vec![0.0f32; 25 * d];
    for t in 0..25 {
        for j in 0..d {
            varied[t * d + j] = (t as f32) * 30.0;
        }
    }
    assert!(!detect_hidden_state_loop(&varied, d));
}

#[test]
fn real_model_lm_fixture_parity_and_resume() {
    let Some(scratch) = find_scratch_dir() else {
        eprintln!("skipping real_model_lm_fixture_parity_and_resume: scratch models missing");
        return;
    };
    let assets = SopranoAssets::load_files(
        &scratch.join("Soprano-1.1-80M-Q8_0.gguf"),
        &scratch.join("mmproj-Soprano-1.1-80M-F16.gguf"),
    )
    .expect("load soprano assets");
    let pool = CpuPool::new(2);
    let d = assets.backbone_config.d_model;

    // --- Case 1: hello (greedy, rp=1.0) ---
    let hello_prompt_expected = read_i32_fixture("hello_prompt_tokens.i32");
    let hello_prompt = build_prompt_tokens(&assets, "Hello world.").expect("hello prompt");
    assert_eq!(hello_prompt, hello_prompt_expected);

    let hello_prefill_h_expected = read_f32_fixture("hello_prefill_h.f32");
    let hello_session = SopranoLmSession::prefill(
        &assets,
        &pool,
        &hello_prompt,
        SopranoSamplingConfig::greedy(),
    )
    .expect("hello prefill");

    // Verify Debug omits text/tokens.
    let dbg = format!("{hello_session:?}");
    assert!(
        !dbg.contains("6136"),
        "Debug must not leak token IDs: {dbg}"
    );
    assert!(!dbg.contains("Hello"), "Debug must not leak text: {dbg}");

    let (ph_err, ph_max, ph_r) =
        compare_f32(hello_session.current_hidden(), &hello_prefill_h_expected);
    println!(
        "hello prefill_h: max_abs_err={ph_err:.6e} max_ref={ph_max:.3} pearson_r={ph_r:.8} prefill_ms={:.2}",
        hello_session.prefill_ms()
    );
    assert!(ph_r > 0.9999, "hello prefill_h r={ph_r}");

    let top16_bytes =
        fs::read(fixture_path("hello_prefill_logits_top16.json")).expect("read top16");
    let top16_json = parse_json_bytes(&top16_bytes).expect("parse top16");
    let expected_argmax = top16_json
        .get("argmax_token")
        .and_then(JsonValue::as_i64)
        .expect("argmax") as i32;
    let logits = hello_session.prefill_logits();
    assert_eq!(argmax_lowest_tie(logits), expected_argmax);
    let mut max_logit_err = 0.0f32;
    for entry in top16_json
        .get("top16")
        .and_then(JsonValue::as_array)
        .expect("top16 array")
    {
        let tid = entry
            .get("token_id")
            .and_then(JsonValue::as_i64)
            .expect("tid") as usize;
        let expected_logit = entry
            .get("logit")
            .and_then(JsonValue::as_f64)
            .expect("logit") as f32;
        let diff = (logits[tid] - expected_logit).abs();
        if diff > max_logit_err {
            max_logit_err = diff;
        }
    }
    println!("hello prefill top16 logits max_abs_err={max_logit_err:.6e}");
    assert!(
        max_logit_err < 0.15,
        "top16 logit max_abs_err={max_logit_err}"
    );

    let hello_gen_expected = read_i32_fixture("hello_gen_tokens.i32");
    let hello_h_expected = read_f32_fixture("hello_h_states.f32");
    let (htf_err, htf_max, htf_r, h_flips) = teacher_force_h(
        &assets,
        &pool,
        &hello_prompt,
        &hello_gen_expected,
        &hello_h_expected,
    );
    println!(
        "hello teacher-forced (all 23 frames): max_abs_err={htf_err:.6e} max_ref={htf_max:.3} r={htf_r:.8} flips={h_flips:?}"
    );
    assert!(htf_r > 0.9995, "hello teacher-forced r={htf_r}");

    let hello_out = SopranoLmSession::generate_all(
        &assets,
        &pool,
        &hello_prompt,
        SopranoSamplingConfig::greedy(),
        128,
    )
    .expect("hello generate_all");
    let h_diff = first_diff_idx(&hello_out.gen_tokens, &hello_gen_expected);
    println!(
        "hello free-run: {} tok (exp {}), {} frames (exp 23), stopped={}, prefill_ms={:.2}, decode_ms={:.2} ({:.2} ms/step), first_diff={h_diff:?}",
        hello_out.gen_tokens.len(),
        hello_gen_expected.len(),
        hello_out.n_frames,
        hello_out.stopped_by_eos,
        hello_out.prefill_ms,
        hello_out.decode_ms,
        hello_out.decode_ms / hello_out.gen_tokens.len().max(1) as f64,
    );
    assert!(hello_out.stopped_by_eos);
    assert!(
        !detect_hidden_state_loop(&hello_h_expected, d),
        "real reference hidden states must not trip loop guard"
    );
    assert!(
        !detect_hidden_state_loop(&hello_out.h_states, d),
        "real free-run hidden states must not trip loop guard"
    );
    assert!(
        hello_out.n_frames.abs_diff(23) <= 2,
        "hello frame count drift too large: {}",
        hello_out.n_frames
    );

    // --- Case 2: fox (greedy, rp=1.0) ---
    let fox_prompt_expected = read_i32_fixture("fox_prompt_tokens.i32");
    let fox_prompt = build_prompt_tokens(&assets, "The quick brown fox jumps over the lazy dog.")
        .expect("fox prompt");
    assert_eq!(fox_prompt, fox_prompt_expected);

    let fox_prefill_h_expected = read_f32_fixture("fox_prefill_h.f32");
    let fox_session =
        SopranoLmSession::prefill(&assets, &pool, &fox_prompt, SopranoSamplingConfig::greedy())
            .expect("fox prefill");
    let (fph_err, fph_max, fph_r) =
        compare_f32(fox_session.current_hidden(), &fox_prefill_h_expected);
    println!(
        "fox prefill_h: max_abs_err={fph_err:.6e} max_ref={fph_max:.3} pearson_r={fph_r:.8} prefill_ms={:.2}",
        fox_session.prefill_ms()
    );
    assert!(fph_r > 0.9999, "fox prefill_h r={fph_r}");

    let fox_gen_expected = read_i32_fixture("fox_gen_tokens.i32");
    let fox_h_expected = read_f32_fixture("fox_h_states.f32");
    let (ftf_err, ftf_max, ftf_r, f_flips) = teacher_force_h(
        &assets,
        &pool,
        &fox_prompt,
        &fox_gen_expected,
        &fox_h_expected,
    );
    println!(
        "fox teacher-forced (all 42 frames): max_abs_err={ftf_err:.6e} max_ref={ftf_max:.3} r={ftf_r:.8} flips={f_flips:?}"
    );
    assert!(ftf_r > 0.9995, "fox teacher-forced r={ftf_r}");

    let fox_out = SopranoLmSession::generate_all(
        &assets,
        &pool,
        &fox_prompt,
        SopranoSamplingConfig::greedy(),
        128,
    )
    .expect("fox generate_all");
    let f_diff = first_diff_idx(&fox_out.gen_tokens, &fox_gen_expected);
    println!(
        "fox free-run: {} tok (exp {}), {} frames (exp 42), stopped={}, prefill_ms={:.2}, decode_ms={:.2} ({:.2} ms/step), first_diff={f_diff:?}",
        fox_out.gen_tokens.len(),
        fox_gen_expected.len(),
        fox_out.n_frames,
        fox_out.stopped_by_eos,
        fox_out.prefill_ms,
        fox_out.decode_ms,
        fox_out.decode_ms / fox_out.gen_tokens.len().max(1) as f64,
    );
    assert!(fox_out.stopped_by_eos);
    assert_eq!(fox_out.n_frames, 42);
    assert_eq!(&fox_out.gen_tokens[..24], &fox_gen_expected[..24]);

    // --- Case 3: repetition_penalty = 1.2, penalty_last_n = 64, generated only ---
    let rp12 = SopranoSamplingConfig {
        temperature: 0.0,
        top_p: 1.0,
        repetition_penalty: 1.2,
        penalty_last_n: 64,
        penalty_include_prompt: false,
        seed: 0,
    };
    let hello_rp12_expected = read_i32_fixture("hello_rp12_gen_tokens.i32");
    let hello_rp12 = SopranoLmSession::generate_all(&assets, &pool, &hello_prompt, rp12, 128)
        .expect("hello_rp12");
    assert!(hello_rp12.stopped_by_eos);
    println!(
        "hello_rp12 free-run: {} tok (exp {}), stopped={}, first_diff={:?}",
        hello_rp12.gen_tokens.len(),
        hello_rp12_expected.len(),
        hello_rp12.stopped_by_eos,
        first_diff_idx(&hello_rp12.gen_tokens, &hello_rp12_expected),
    );

    let fox_rp12_expected = read_i32_fixture("fox_rp12_gen_tokens.i32");
    let fox_rp12_h_expected = read_f32_fixture("fox_rp12_h_states.f32");
    let fox_rp12 =
        SopranoLmSession::generate_all(&assets, &pool, &fox_prompt, rp12, 128).expect("fox_rp12");
    let (frp_err, frp_max, frp_r) = compare_f32(&fox_rp12.h_states, &fox_rp12_h_expected);
    println!(
        "fox_rp12 free-run: {} tok (exp {}), {} frames (exp 41), stopped={}, step15={} (rp1.0={}), h_max_abs_err={frp_err:.6e}, h_max_ref={frp_max:.3}, h_r={frp_r:.8}, first_diff={:?}",
        fox_rp12.gen_tokens.len(),
        fox_rp12_expected.len(),
        fox_rp12.n_frames,
        fox_rp12.stopped_by_eos,
        fox_rp12.gen_tokens[15],
        fox_out.gen_tokens[15],
        first_diff_idx(&fox_rp12.gen_tokens, &fox_rp12_expected),
    );
    assert!(fox_rp12.stopped_by_eos);
    assert_eq!(fox_rp12.n_frames, 41);
    assert_eq!(fox_rp12.gen_tokens[15], 6525);
    assert_eq!(fox_out.gen_tokens[15], 6588);
    assert!(frp_r > 0.999, "fox_rp12 h_states r={frp_r}");

    // --- Case 4: rebuild_from_tokens mid-sentence at step 10 matches bit-for-bit ---
    let split = 10usize;
    let prior = &fox_out.gen_tokens[..split];
    let mut resumed = SopranoLmSession::rebuild_from_tokens(
        &assets,
        &pool,
        &fox_prompt,
        prior,
        SopranoSamplingConfig::greedy(),
    )
    .expect("rebuild_from_tokens");
    assert_eq!(resumed.kv_pos(), fox_prompt.len() + split);

    let mut rem_tokens = Vec::new();
    let mut rem_h = Vec::new();
    let mut h_buf = vec![0.0f32; d];
    while let Some(tok) = resumed
        .step_into(&assets, &pool, &mut h_buf)
        .expect("resumed step")
    {
        rem_tokens.push(tok);
        rem_h.extend_from_slice(&h_buf);
    }
    assert_eq!(resumed.gen_tokens(), fox_out.gen_tokens.as_slice());
    assert_eq!(
        rem_tokens,
        &fox_out.gen_tokens[split..fox_out.gen_tokens.len() - 1]
    );
    let (rh_err, rh_max, rh_r) = compare_f32(&rem_h, &fox_out.h_states[split * d..]);
    println!(
        "rebuild_from_tokens at step {split}: rem_h max_abs_err={rh_err:.6e} max_ref={rh_max:.3} r={rh_r:.8}"
    );
    assert!(rh_r > 0.999999, "resumed h_states r={rh_r}");
    assert!(rh_err < 1e-6, "resumed h_states max_abs_err={rh_err}");
}

#[test]
fn sampling_config_validation_rejects_invalid_values() {
    assert!(SopranoSamplingConfig::greedy().validate().is_ok());
    assert!(
        SopranoSamplingConfig::publisher_default()
            .validate()
            .is_ok()
    );
    assert!(SopranoSamplingConfig::stochastic(1).validate().is_ok());

    for bad_temp in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 1e-45] {
        let cfg = SopranoSamplingConfig {
            temperature: bad_temp,
            ..SopranoSamplingConfig::greedy()
        };
        assert!(
            cfg.validate().is_err(),
            "expected error for temp={bad_temp}"
        );
    }
    for bad_top_p in [f32::NAN, f32::INFINITY, 0.0, -0.5, 1.01] {
        let cfg = SopranoSamplingConfig {
            top_p: bad_top_p,
            ..SopranoSamplingConfig::greedy()
        };
        assert!(
            cfg.validate().is_err(),
            "expected error for top_p={bad_top_p}"
        );
    }
    for bad_rp in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0, 1e-12] {
        let cfg = SopranoSamplingConfig {
            repetition_penalty: bad_rp,
            ..SopranoSamplingConfig::greedy()
        };
        assert!(
            cfg.validate().is_err(),
            "expected error for repetition_penalty={bad_rp}"
        );
    }
}

#[test]
fn soprano_diacritics_titles_time_initialisms_and_markdown() {
    // 1. Latin diacritic folding happens before unknown-symbol counting.
    assert_eq!(normalize_for_soprano("café"), ("cafe".into(), 0));
    assert_eq!(normalize_for_soprano("naïve"), ("naive".into(), 0));
    assert_eq!(normalize_for_soprano("résumé"), ("resume".into(), 0));
    assert_eq!(normalize_for_soprano("École"), ("Ecole".into(), 0));
    assert_eq!(normalize_for_soprano("Straße"), ("Strasse".into(), 0));

    // 2. Title abbreviations (case-sensitive).
    let titles = [
        ("Prof. Lee", "Professor Lee"),
        ("Capt. Hook", "Captain Hook"),
        ("Ms. Smith", "Mizz Smith"),
        ("Gen. Grant", "General Grant"),
        ("Col. Mustard", "Colonel Mustard"),
        ("Lt. Uhura", "Lieutenant Uhura"),
        ("Sgt. Pepper", "Sergeant Pepper"),
        ("Rev. King", "Reverend King"),
        ("Sen. Doe", "Senator Doe"),
        ("Gov. Roe", "Governor Roe"),
        ("Rep. Wu", "Representative Wu"),
        ("Hon. Ray", "Honorable Ray"),
        ("Jr.", "Junior"),
        ("Sr.", "Senior"),
    ];
    for (raw, want) in titles {
        assert_eq!(
            normalize_for_soprano(raw),
            (want.into(), 0),
            "title={raw:?}"
        );
    }
    assert_eq!(normalize_for_soprano("prof. lee"), ("prof. lee".into(), 0));

    // 3. Time suffixes and dotted acronyms.
    assert_eq!(
        normalize_for_soprano("five fifteen a.m."),
        ("five fifteen a m.".into(), 0)
    );
    assert_eq!(
        normalize_for_soprano("five fifteen a.m. and"),
        ("five fifteen a m and".into(), 0)
    );
    assert_eq!(
        normalize_for_soprano("five fifteen a.m. Next"),
        ("five fifteen a m. Next".into(), 0)
    );
    assert_eq!(
        normalize_for_soprano("seven p.m.,"),
        ("seven p m,".into(), 0)
    );
    assert_eq!(
        normalize_for_soprano("3:05 PM"),
        ("three oh five p m".into(), 0)
    );
    let (noon_am, noon_unk) = normalize_for_soprano("12:00 AM");
    assert_eq!(noon_unk, 0);
    assert!(noon_am.ends_with("a m"), "got {noon_am:?}");
    assert_eq!(
        normalize_for_soprano("USD 50"),
        ("fifty u s dollars".into(), 0)
    );
    assert_eq!(
        normalize_for_soprano("in the U.S. today"),
        ("in the u s today".into(), 0)
    );
    assert_eq!(
        normalize_for_soprano("in the U.S."),
        ("in the u s.".into(), 0)
    );
    assert_eq!(
        normalize_for_soprano("U.S. Congress met"),
        ("u s Congress met".into(), 0)
    );
    assert_eq!(normalize_for_soprano("U.S.A."), ("U.S.A.".into(), 0));

    // 4. Exact ALL-CAPS initialisms (never touch lowercase words).
    let caps = [
        ("AM", "a m"),
        ("PM", "p m"),
        ("US", "u s"),
        ("UK", "u k"),
        ("EU", "e u"),
        ("UN", "u n"),
        ("U.K.", "u k."),
        ("E.U.", "e u."),
        ("U.N.", "u n."),
        ("EST", "e s t"),
        ("EDT", "e d t"),
        ("CST", "c s t"),
        ("CDT", "c d t"),
        ("MST", "m s t"),
        ("MDT", "m d t"),
        ("PST", "p s t"),
        ("PDT", "p d t"),
        ("UTC", "u t c"),
        ("GMT", "g m t"),
        ("BST", "b s t"),
        ("CET", "c e t"),
        ("CEST", "c e s t"),
        ("IST", "i s t"),
        ("JST", "j s t"),
        ("BC", "b c"),
        ("BCE", "b c e"),
        ("AD", "a d"),
        ("CE", "c e"),
        ("AA", "a a"),
        ("AAA", "a a a"),
    ];
    for (raw, want) in caps {
        assert_eq!(normalize_for_soprano(raw), (want.into(), 0), "init={raw:?}");
    }
    for plain in [
        "join us",
        "I am",
        "an ad",
        "it is",
        "in the",
        "I AM SURE",
        "I AM going",
        "TELL US NOW",
        "AN AD FOR SALE",
    ] {
        assert_eq!(
            normalize_for_soprano(plain),
            (plain.into(), 0),
            "ordinary words and ALL-CAPS prose must not be spaced out: {plain:?}"
        );
    }
    assert_eq!(
        normalize_for_soprano("in the u.s. and u.k."),
        ("in the u s and u k.".into(), 0)
    );
    assert_eq!(
        normalize_for_soprano("340 AD and 500 BC"),
        ("three forty a d and five hundred b c".into(), 0)
    );

    // 5. Markdown '*' is silent whitespace, not an unknown symbol.
    assert_eq!(normalize_for_soprano("**bold**"), ("bold".into(), 0));
    assert_eq!(normalize_for_soprano("*italic*"), ("italic".into(), 0));
}
