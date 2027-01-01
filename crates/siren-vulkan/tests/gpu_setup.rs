// SPDX-License-Identifier: MIT

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Keeps one idle `VkContext` alive for the lifetime of the test binary so the desktop
/// NVIDIA Vulkan ICD (`libGLX_nvidia.so.0`) is not repeatedly loaded/unloaded across
/// tests (which exhausts glibc static TLS slots after ~9 `VkInstance` lifecycles).
fn gpu_available() -> bool {
    static ICD_PIN: OnceLock<Option<VkContext>> = OnceLock::new();
    if cfg!(all(not(target_os = "android"), target_os = "linux")) {
        return ICD_PIN
            .get_or_init(|| {
                if !probe_gpu() {
                    return None;
                }
                VkContext::new(VkConfig::default()).ok()
            })
            .is_some();
    }
    probe_gpu()
}

use siren_core::SirenStatus;
use siren_core::timing::{self, OpTimingRecord};
use siren_vulkan::{
    CACHE_FILE_NAME, CacheIdentity, CacheLoadOutcome, ElemOp, MAX_GPU_BUFFER_BYTES, MAX_SLAB_BYTES,
    VK_FORMAT_R16G16B16A16_SFLOAT, VK_PHYSICAL_DEVICE_TYPE_CPU,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, VkConfig, VkContext, VkDeviceInfo,
    VkDeviceRequirements, VkQueuePriorityMode, compute_shader_hash, decode_and_verify_cache_blob,
    encode_cache_blob, open_library_named, probe_gpu, save_cache_file,
    validate_buffer_view_request, vk_make_api_version,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn create(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "siren-vulkan-gpu-setup-{}-{}-{tag}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn verify_add_scale(ctx: &VkContext) {
    let n = 256usize;
    let a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 10.0).collect();
    let b: Vec<f32> = (0..n).map(|i| ((n - i) as f32) * 0.125).collect();
    let scale = 1.5f32;
    let out = ctx
        .run_elem_1d(ElemOp::AddScale, &a, &b, 0, 0, 0, scale, 0.0, n)
        .expect("run_elem_1d AddScale should succeed");
    assert_eq!(out.len(), n);
    for i in 0..n {
        let expected = (a[i] + b[i]) * scale;
        assert!(
            (out[i] - expected).abs() <= 1e-5,
            "index {i}: got {}, expected {expected}",
            out[i]
        );
    }
}

#[test]
fn gpu_setup_missing_library_returns_backend_error() {
    let err = open_library_named("libnonexistent_vulkan_test.so")
        .err()
        .expect("missing Vulkan library must return an error");
    assert_eq!(
        err.status,
        SirenStatus::HardwareFailed,
        "unexpected error: {err}"
    );
}

#[test]
fn gpu_setup_cache_format_validation_and_corruption_recovery() {
    let id = CacheIdentity {
        vendor_id: 0x10de,
        device_id: 0x2204,
        driver_version: 0x0001_0203,
        pipeline_cache_uuid: [0x11; 16],
        shader_hash: compute_shader_hash(&[b"demo-spirv"]),
    };
    let payload = b"raw-driver-pipeline-cache-payload";
    let blob = encode_cache_blob(&id, payload);

    assert_eq!(
        decode_and_verify_cache_blob(&blob, &id),
        Ok(payload.as_slice())
    );

    // Truncated file -> RebuiltCorrupt.
    assert_eq!(
        decode_and_verify_cache_blob(&blob[..blob.len() - 5], &id),
        Err(CacheLoadOutcome::RebuiltCorrupt)
    );

    // Flipped payload byte -> RebuiltCorrupt.
    let mut flipped = blob.clone();
    *flipped.last_mut().unwrap() ^= 0x55;
    assert_eq!(
        decode_and_verify_cache_blob(&flipped, &id),
        Err(CacheLoadOutcome::RebuiltCorrupt)
    );

    // Wrong magic -> RebuiltCorrupt.
    let mut bad_magic = blob.clone();
    bad_magic[0] ^= 0xff;
    assert_eq!(
        decode_and_verify_cache_blob(&bad_magic, &id),
        Err(CacheLoadOutcome::RebuiltCorrupt)
    );

    // Wrong UUID -> RebuiltMismatch.
    let mut wrong_uuid = id;
    wrong_uuid.pipeline_cache_uuid[0] ^= 0x01;
    assert_eq!(
        decode_and_verify_cache_blob(&blob, &wrong_uuid),
        Err(CacheLoadOutcome::RebuiltMismatch)
    );

    // Wrong shader hash -> RebuiltMismatch.
    let mut wrong_shader = id;
    wrong_shader.shader_hash[0] ^= 0x80;
    assert_eq!(
        decode_and_verify_cache_blob(&blob, &wrong_shader),
        Err(CacheLoadOutcome::RebuiltMismatch)
    );

    // Save helper smoke check.
    let pure_tmp = TempDir::create("cache-pure");
    save_cache_file(pure_tmp.path(), &id, payload).expect("save_cache_file");
    assert!(pure_tmp.path().join(CACHE_FILE_NAME).is_file());

    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_available() {
        eprintln!("[gpu_setup] SKIP: no Vulkan GPU available (cache GPU roundtrip)");
        return;
    }

    let tmp = TempDir::create("cache-gpu");
    let cfg = VkConfig {
        pipeline_cache_dir: Some(tmp.path().to_path_buf()),
        ..VkConfig::default()
    };

    // First run creates fresh cache, compiles vk_elem_1d, dispatches, and saves cache.
    {
        let ctx = VkContext::new(cfg.clone()).expect("VkContext::new fresh");
        assert_eq!(ctx.info.cache_outcome, CacheLoadOutcome::CreatedFresh);
        verify_add_scale(&ctx);
        assert!(ctx.save_pipeline_cache().expect("save_pipeline_cache"));
    }

    // Second run loads the saved cache cleanly.
    {
        let ctx = VkContext::new(cfg.clone()).expect("VkContext::new reload");
        assert_eq!(ctx.info.cache_outcome, CacheLoadOutcome::Loaded);
        verify_add_scale(&ctx);
    }

    // Corrupt the cache file on disk -> RebuiltCorrupt, pipeline still works.
    let cache_path = tmp.path().join(CACHE_FILE_NAME);
    let mut disk = fs::read(&cache_path).expect("read saved cache");
    let last = disk.len() - 1;
    disk[last] ^= 0xff;
    fs::write(&cache_path, &disk).expect("write corrupted cache");

    {
        let ctx = VkContext::new(cfg).expect("VkContext::new after corruption");
        assert_eq!(ctx.info.cache_outcome, CacheLoadOutcome::RebuiltCorrupt);
        verify_add_scale(&ctx);
    }
}

#[test]
fn gpu_setup_oom_rejects_oversized_buffer() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_available() {
        eprintln!("[gpu_setup] SKIP: no Vulkan GPU available (oom)");
        return;
    }

    let ctx = VkContext::new(VkConfig::default()).expect("VkContext::new default");
    let err = ctx
        .alloc_device_buffer(MAX_GPU_BUFFER_BYTES + 4096)
        .err()
        .expect("buffer above 128 MiB cap must fail");
    assert_eq!(
        err.status,
        SirenStatus::OutOfMemory,
        "unexpected error: {err}"
    );
    drop(ctx);

    let tiny_ctx = VkContext::new(VkConfig {
        max_buffer_bytes: 1024,
        ..VkConfig::default()
    })
    .expect("VkContext::new tiny cap");
    let err_tiny = tiny_ctx
        .alloc_device_buffer(2048)
        .err()
        .expect("buffer above custom cap must fail");
    assert_eq!(
        err_tiny.status,
        SirenStatus::OutOfMemory,
        "unexpected error: {err_tiny}"
    );

    let ok_buf = tiny_ctx
        .alloc_device_buffer(512)
        .expect("buffer within custom cap must succeed");
    tiny_ctx.free_buffer(ok_buf);
}

#[test]
fn gpu_setup_device_lost_returns_backend_error_and_drops_cleanly() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_available() {
        eprintln!("[gpu_setup] SKIP: no Vulkan GPU available (device lost)");
        return;
    }

    let ctx = VkContext::new(VkConfig::default()).expect("VkContext::new");
    ctx.simulate_device_lost();
    assert!(ctx.is_device_lost());

    let err_dev = ctx
        .alloc_device_buffer(256)
        .err()
        .expect("alloc_device_buffer on lost device must fail");
    assert_eq!(err_dev.status, SirenStatus::HardwareFailed);

    let err_host = ctx
        .alloc_host_buffer(256)
        .err()
        .expect("alloc_host_buffer on lost device must fail");
    assert_eq!(err_host.status, SirenStatus::HardwareFailed);

    let err_run = ctx
        .run_elem_1d(ElemOp::AddScale, &[1.0], &[2.0], 0, 0, 0, 1.0, 0.0, 1)
        .expect_err("dispatch on lost device must fail");
    assert_eq!(err_run.status, SirenStatus::HardwareFailed);

    drop(ctx);
}

#[test]
fn gpu_setup_queries_real_limits_and_low_priority() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_available() {
        eprintln!("[gpu_setup] SKIP: no Vulkan GPU available (limits)");
        return;
    }

    let ctx = VkContext::new(VkConfig {
        low_priority: true,
        ..VkConfig::default()
    })
    .expect("VkContext::new");
    let info = &ctx.info;
    eprintln!(
        "[gpu_setup] device='{}' api={}.{}.{} is_uma={} max_ssbo={} max_shmem={} subgroup={} fp16={} stor16={} low_prio={}",
        info.device_name,
        info.api_major,
        info.api_minor,
        info.api_patch,
        info.is_uma,
        info.max_storage_buffer_range,
        info.max_compute_shared_memory_size,
        info.subgroup_size,
        info.has_fp16_compute,
        info.has_16bit_storage,
        info.has_low_priority,
    );

    assert!(info.device_type != VK_PHYSICAL_DEVICE_TYPE_CPU);
    assert!(info.has_texel_rgba16f);
    assert!(info.has_texel_rgba32f);
    assert!(info.has_texel_rgba32u);
    assert!(info.max_storage_buffer_range >= 128 * 1024 * 1024);
    assert!(info.max_compute_shared_memory_size >= 16_384);

    // Run a tiny dispatch so allocation tracking is exercised too.
    verify_add_scale(&ctx);
    assert!(ctx.max_buffer_allocated_bytes() <= MAX_GPU_BUFFER_BYTES);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    drop(ctx);

    // Verify `prefer_fp16: false` disables FP16 compute/storage features and skips `gemm_f16`.
    let f32_ctx = VkContext::new(VkConfig {
        prefer_fp16: false,
        ..VkConfig::default()
    })
    .expect("VkContext::new prefer_fp16=false");
    assert!(!f32_ctx.info.has_fp16_compute);
    assert!(!f32_ctx.info.has_16bit_storage);
    let f32_pipes = siren_vulkan::VkComputePipelines::new(&f32_ctx)
        .expect("VkComputePipelines::new prefer_fp16=false");
    assert!(f32_pipes.gemm_f16.is_none());
    f32_pipes.destroy(&f32_ctx);
}

#[test]
fn gpu_setup_run_gpu_check_passes_and_cleans_up() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_available() {
        eprintln!("[gpu_setup] SKIP: no Vulkan GPU available (run_gpu_check)");
        return;
    }

    let tmp = TempDir::create("gpu-check");
    let cfg = siren_vulkan::GpuCheckConfig {
        pipeline_cache_dir: Some(tmp.path().to_path_buf()),
        prefer_fp16: true,
        low_priority: true,
        priority_mode: None,
    };

    let first = siren_vulkan::run_gpu_check(&cfg).expect("run_gpu_check first");
    assert_eq!(first.info.cache_outcome, CacheLoadOutcome::CreatedFresh);
    assert!(
        first.all_passed,
        "first gpu check failed: {:?}",
        first.kernels
    );
    assert!(first.peak_buffer_bytes <= MAX_GPU_BUFFER_BYTES);
    assert_eq!(first.live_buffer_bytes, 0);
    let expected_kernels = if first.info.has_fp16_compute { 9 } else { 8 };
    assert_eq!(first.kernels.len(), expected_kernels);

    let second = siren_vulkan::run_gpu_check(&cfg).expect("run_gpu_check second");
    assert_eq!(second.info.cache_outcome, CacheLoadOutcome::Loaded);
    assert!(
        second.all_passed,
        "second gpu check failed: {:?}",
        second.kernels
    );
    assert!(second.peak_buffer_bytes <= MAX_GPU_BUFFER_BYTES);
    assert_eq!(second.live_buffer_bytes, 0);
}

#[test]
fn gpu_setup_priority_modes_and_capabilities() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_available() {
        eprintln!("[gpu_setup] SKIP: no Vulkan GPU available (priority modes)");
        return;
    }

    for mode in [
        VkQueuePriorityMode::Low,
        VkQueuePriorityMode::Default,
        VkQueuePriorityMode::None,
    ] {
        let ctx = VkContext::new(VkConfig {
            priority_mode: Some(mode),
            ..VkConfig::default()
        })
        .expect("VkContext::new with priority mode");
        let info = &ctx.info;
        assert_eq!(info.requested_priority_mode, mode);
        assert_eq!(
            info.has_low_priority,
            info.active_priority_mode == VkQueuePriorityMode::Low
        );
        if mode == VkQueuePriorityMode::None {
            assert_eq!(info.active_priority_mode, VkQueuePriorityMode::None);
        } else {
            assert!(
                info.active_priority_mode == mode
                    || info.active_priority_mode == VkQueuePriorityMode::None
            );
        }
        assert!(info.max_image_dimension_2d >= 1024);
        assert!(info.max_texel_buffer_elements > 0);
        assert!(!info.memory_types.is_empty());
        if info.has_subgroup_size_control {
            assert!(info.min_subgroup_size > 0);
            assert!(info.max_subgroup_size >= info.min_subgroup_size);
        }
        if info.has_cooperative_matrix {
            assert!(!info.cooperative_matrix_shapes.is_empty());
        }
        verify_add_scale(&ctx);
    }
}

#[test]
fn gpu_setup_timestamps_and_profile_counters() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_available() {
        eprintln!("[gpu_setup] SKIP: no Vulkan GPU available (timestamps)");
        return;
    }

    struct ObserverGuard;
    impl Drop for ObserverGuard {
        fn drop(&mut self) {
            timing::set_op_observer(None);
            timing::set_observer(None);
        }
    }

    static OP_COUNT: AtomicU64 = AtomicU64::new(0);
    static SAW_ELEM_ADD: AtomicU64 = AtomicU64::new(0);
    fn noop_stage(_stage: &str, _wall_ms: f64, _dsp_ms: f64, _count: usize) {}
    fn record_op(rec: &OpTimingRecord<'_>) {
        OP_COUNT.fetch_add(1, Ordering::Relaxed);
        if rec.stage == "test_ts" && rec.op_name == "elem_add_scale" {
            SAW_ELEM_ADD.fetch_add(1, Ordering::Relaxed);
        }
    }

    OP_COUNT.store(0, Ordering::Relaxed);
    SAW_ELEM_ADD.store(0, Ordering::Relaxed);

    let ctx = VkContext::new(VkConfig::default()).expect("VkContext::new");
    let pipes = siren_vulkan::VkComputePipelines::new(&ctx).expect("VkComputePipelines::new");
    assert!(pipes.build_ms >= 0.0);

    let _obs_guard = ObserverGuard;
    timing::set_observer(Some(noop_stage));
    timing::set_op_observer(Some(record_op));

    let before = ctx.profile_snapshot();
    let n = 4096usize;
    let a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();
    let b: Vec<f32> = (0..n).map(|i| ((n - i) as f32) * 0.01).collect();
    let ba = ctx.upload_f32(&a).expect("upload a");
    let bb = ctx.upload_f32(&b).expect("upload b");
    let bout = ctx.alloc_device_buffer(n * 4).expect("alloc out");

    let mut batch = ctx
        .begin_batch_labeled("test_ts")
        .expect("begin_batch_labeled");
    batch.barrier_transfer_to_compute();
    pipes
        .record_elem_1d(
            &mut batch,
            &ba,
            &bb,
            &bout,
            siren_vulkan::Elem1dArgs {
                op: ElemOp::AddScale,
                n: n as u32,
                d0: 0,
                d1: 0,
                d2: 0,
                d3: 0,
                param0: 1.0,
                param1: 0.0,
            },
        )
        .expect("record_elem_1d");
    batch.barrier_compute_to_transfer();
    batch.submit_and_wait().expect("submit_and_wait");

    let out = ctx.download_f32(&bout, n).expect("download_f32");
    assert_eq!(out.len(), n);
    ctx.free_buffer(bout);
    ctx.free_buffer(bb);
    ctx.free_buffer(ba);
    pipes.destroy(&ctx);

    let after = ctx.profile_snapshot();
    let delta = after.delta_since(&before);
    assert!(delta.submits >= 1);
    assert!(delta.dispatches >= 1);
    assert!(delta.barriers >= 2);
    assert!(delta.alloc_calls >= 3);
    assert!(delta.free_calls >= 3);
    assert!(delta.upload_bytes >= (n * 8) as u64);
    assert!(delta.download_bytes >= (n * 4) as u64);
    assert!(after.peak_live_buffer_bytes >= n * 12);
    assert_eq!(after.live_buffer_bytes, 0);

    if ctx.info.timestamp_valid_bits > 0 && ctx.info.timestamp_period_ns > 0.0 {
        assert!(
            OP_COUNT.load(Ordering::Relaxed) >= 1,
            "expected op timing records when timestamps supported"
        );
        assert!(
            SAW_ELEM_ADD.load(Ordering::Relaxed) >= 1,
            "expected labeled elem_add_scale op timing record"
        );
        eprintln!(
            "[gpu_setup] ts_bits={} period_ns={:.3} gpu_batch_us={} ops={} peak_live={}",
            ctx.info.timestamp_valid_bits,
            ctx.info.timestamp_period_ns,
            delta.gpu_batch_us,
            OP_COUNT.load(Ordering::Relaxed),
            after.peak_live_buffer_bytes,
        );
    }
}

fn sample_valid_device_info() -> VkDeviceInfo {
    VkDeviceInfo {
        device_name: "Adreno (TM) 750".to_string(),
        device_type: VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
        api_version: vk_make_api_version(0, 1, 3, 275),
        api_major: 1,
        api_minor: 3,
        api_patch: 275,
        driver_version: 1,
        vendor_id: 0x5143,
        device_id: 0x4305_0a01,
        pipeline_cache_uuid: [0; 16],
        is_uma: true,
        queue_family_index: 0,
        requested_priority_mode: VkQueuePriorityMode::Low,
        active_priority_mode: VkQueuePriorityMode::Low,
        timestamp_valid_bits: 48,
        max_image_dimension_2d: 16_384,
        max_texel_buffer_elements: 134_217_728,
        max_storage_buffer_range: 134_217_728,
        max_push_constants_size: 128,
        max_compute_shared_memory_size: 32_768,
        max_compute_workgroup_count: [65_535, 65_535, 65_535],
        max_compute_workgroup_invocations: 1024,
        max_compute_workgroup_size: [1024, 1024, 64],
        min_storage_buffer_offset_alignment: 64,
        non_coherent_atom_size: 1,
        timestamp_period_ns: 52.083,
        subgroup_size: 64,
        subgroup_supported_stages: 0x20,
        subgroup_supported_operations: 0xff,
        has_subgroup_size_control: true,
        has_subgroup_size_control_enabled: true,
        has_compute_full_subgroups_enabled: true,
        min_subgroup_size: 64,
        max_subgroup_size: 128,
        max_compute_workgroup_subgroups: 16,
        required_subgroup_size_stages: 0x20,
        has_fp16_compute: true,
        has_16bit_storage: true,
        has_texel_rgba16f: true,
        has_texel_rgba32f: true,
        has_texel_rgba32u: true,
        has_int8_dot_product: true,
        has_int8_dot_product_4x8: true,
        has_8bit_storage: true,
        has_buffer_device_address: true,
        has_push_descriptor: true,
        has_cooperative_matrix: false,
        cooperative_matrix_shapes: Vec::new(),
        memory_types: vec!["mt0:DL|HV|COH(8192MB)".to_string()],
        has_low_priority: true,
        cache_outcome: CacheLoadOutcome::Disabled,
    }
}

fn kokoro_reqs() -> VkDeviceRequirements {
    VkDeviceRequirements {
        min_api_version: vk_make_api_version(0, 1, 2, 0),
        require_fp16_compute: true,
        require_16bit_storage: true,
        require_texel_rgba16f: true,
        require_texel_rgba32f: true,
        require_texel_rgba32u: true,
        min_storage_buffer_range: MAX_SLAB_BYTES as u32,
        min_texel_buffer_elements: (MAX_SLAB_BYTES / 8) as u32,
        min_compute_shared_memory: 16_384,
        min_compute_workgroup_invocations: 256,
        min_compute_workgroup_size: [256, 16, 1],
        min_compute_workgroup_count: [65_535, 65_535, 1],
        min_push_constants_size: 64,
    }
}

#[test]
fn gpu_setup_check_requirements_rejects_every_violation() {
    let req = kokoro_reqs();
    let valid = sample_valid_device_info();
    valid
        .check_requirements(&req)
        .expect("valid Adreno 750-like device must pass");

    let cases: &[(&str, fn(&mut VkDeviceInfo))] = &[
        ("cpu device", |i| {
            i.device_type = VK_PHYSICAL_DEVICE_TYPE_CPU
        }),
        ("api 1.1", |i| {
            i.api_version = vk_make_api_version(0, 1, 1, 0);
            i.api_minor = 1;
        }),
        ("no fp16 compute", |i| i.has_fp16_compute = false),
        ("no 16bit storage", |i| i.has_16bit_storage = false),
        ("no texel rgba16f", |i| i.has_texel_rgba16f = false),
        ("no texel rgba32f", |i| i.has_texel_rgba32f = false),
        ("no texel rgba32u", |i| i.has_texel_rgba32u = false),
        ("ssbo range < 64 MiB", |i| {
            i.max_storage_buffer_range = (MAX_SLAB_BYTES - 1) as u32
        }),
        ("texel elements < 8M", |i| {
            i.max_texel_buffer_elements = (MAX_SLAB_BYTES / 8 - 1) as u32
        }),
        ("shmem < 16 KiB", |i| {
            i.max_compute_shared_memory_size = 16_383
        }),
        ("wg invocations < 256", |i| {
            i.max_compute_workgroup_invocations = 128
        }),
        ("wg size x", |i| i.max_compute_workgroup_size[0] = 128),
        ("wg size y", |i| i.max_compute_workgroup_size[1] = 8),
        ("wg size z", |i| i.max_compute_workgroup_size[2] = 0),
        ("wg count x", |i| i.max_compute_workgroup_count[0] = 32_768),
        ("wg count y", |i| i.max_compute_workgroup_count[1] = 1024),
        ("wg count z", |i| i.max_compute_workgroup_count[2] = 0),
        ("push constants < 64", |i| i.max_push_constants_size = 60),
    ];

    for &(label, mutate) in cases {
        let mut bad = sample_valid_device_info();
        mutate(&mut bad);
        let err = bad
            .check_requirements(&req)
            .expect_err(&format!("expected violation '{label}' to fail"));
        assert_eq!(err.status, SirenStatus::HardwareFailed, "{label}: {err}");
    }

    // Pure buffer view validation checks.
    let mut no_f16_tex = sample_valid_device_info();
    no_f16_tex.has_texel_rgba16f = false;
    assert_eq!(
        validate_buffer_view_request(&no_f16_tex, 64, VK_FORMAT_R16G16B16A16_SFLOAT)
            .unwrap_err()
            .status,
        SirenStatus::HardwareFailed
    );
    assert_eq!(
        validate_buffer_view_request(&valid, 4, VK_FORMAT_R16G16B16A16_SFLOAT)
            .unwrap_err()
            .status,
        SirenStatus::HardwareFailed
    );
    assert_eq!(
        validate_buffer_view_request(&valid, 64, 9999)
            .unwrap_err()
            .status,
        SirenStatus::HardwareFailed
    );
}

#[test]
fn gpu_setup_buffer_view_rejects_oversized_and_invalid_without_leak() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_available() {
        eprintln!("[gpu_setup] SKIP: no Vulkan GPU available (buffer view limits)");
        return;
    }

    let mut ctx = VkContext::new(VkConfig::default()).expect("VkContext::new");
    let baseline = ctx.live_buffer_allocated_bytes();

    // Too small for RGBA16F (8 B/texel).
    let tiny = ctx.alloc_device_buffer(4).expect("alloc 4 bytes");
    let err_small = ctx
        .create_buffer_view(&tiny, VK_FORMAT_R16G16B16A16_SFLOAT)
        .expect_err("4B buffer must fail RGBA16F view");
    assert_eq!(err_small.status, SirenStatus::HardwareFailed);
    ctx.free_buffer(tiny);

    // Unknown format.
    let buf64 = ctx.alloc_device_buffer(64).expect("alloc 64 bytes");
    let err_fmt = ctx
        .create_buffer_view(&buf64, 9999)
        .expect_err("unknown format must fail");
    assert_eq!(err_fmt.status, SirenStatus::HardwareFailed);

    // Element count exceeding max_texel_buffer_elements (8 elements > 4 limit).
    let orig_limit = ctx.info.max_texel_buffer_elements;
    ctx.info.max_texel_buffer_elements = 4;
    let err_cap = ctx
        .create_buffer_view(&buf64, VK_FORMAT_R16G16B16A16_SFLOAT)
        .expect_err("elements > max_texel_buffer_elements must fail");
    assert_eq!(err_cap.status, SirenStatus::HardwareFailed);
    ctx.info.max_texel_buffer_elements = orig_limit;

    // Missing format feature flag.
    let orig_f16 = ctx.info.has_texel_rgba16f;
    ctx.info.has_texel_rgba16f = false;
    let err_feat = ctx
        .create_buffer_view(&buf64, VK_FORMAT_R16G16B16A16_SFLOAT)
        .expect_err("missing RGBA16F texel support must fail");
    assert_eq!(err_feat.status, SirenStatus::HardwareFailed);
    ctx.info.has_texel_rgba16f = orig_f16;

    ctx.free_buffer(buf64);
    assert_eq!(ctx.live_buffer_allocated_bytes(), baseline);
}
