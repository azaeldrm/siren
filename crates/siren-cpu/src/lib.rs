// Adapted from Roar (MIT)

//! CPU thread pool and general numeric kernels with scalar, AVX2, and NEON paths.

pub mod activations;
pub mod conv;
pub mod dwconv_tm;
pub mod kernels;
pub mod linear_f16_fast;
pub mod lstm;
pub(crate) mod op_profile;
pub mod ops;
pub mod pool;
pub mod self_check;
pub mod stft;
pub mod streaming_istft;
pub mod transformer;

pub use pool::CpuPool;
