// Adapted from Roar (MIT)

//! Hexagon NPU session, wire contract, weight packing, owner thread, host simulator,
//! and micro-benchmark suite.

pub mod bench;
pub mod fastrpc;
pub mod host_sim;
pub mod owner;
pub mod pack;
pub mod wire;

pub use bench::{BenchConfig, BenchSuite, run_npu_bench};
#[cfg(unix)]
pub use fastrpc::ensure_dsp_library_path;
pub use fastrpc::{
    DspSlab, DspTransport, FastRpcTransport, MIN_VTCM_BYTES, SUPPORTED_ARCHES, SlabMapMode,
    decode_arch_ver_bcd, is_supported_dsp_arch, merge_dsp_library_path, probe_call_count,
    probe_npu_arch, remote_scalars_make, skeleton_filename, skeleton_uri, validate_dsp_arch,
};
#[cfg(all(unix, not(target_os = "android")))]
pub use host_sim::{HostSimTransport, SimExternalVtcmLease, is_sim_vtcm_held};
pub use owner::{
    ALL_FREE_BUSY_BROKEN_JOBS, DEFAULT_NPU_CALL_TIMEOUT, NpuClientId, NpuOwner,
    QUICK_NPU_PROBE_DEADLINE, QUICK_NPU_PROBE_WAIT, RESUME_VTCM_WAIT_LIMIT,
    acquire_global_npu_owner, acquire_global_npu_owner_with_abort,
    set_global_test_disable_auto_dcache,
};
