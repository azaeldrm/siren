// Adapted from Roar (MIT)

//! Core types, error codes, cancellation primitives, WAV I/O, and GGUF reader.

pub mod cancel;
pub mod cpu_time;
pub mod error;
pub mod family;
pub mod gguf;
pub mod json;
pub mod normalize;
pub mod package;
pub mod phonemes;
pub mod rng;
pub mod safetensors;
pub mod sentences;
pub mod sha256;
pub mod split;
pub mod timing;
pub mod tokenizer_bpe;
pub mod tokenizer_unigram;
pub mod wav;

pub use cancel::{CancelCheck, Canceller};
pub use error::{SirenError, SirenResult, SirenStatus};
