//! Phonon text-to-speech model family modules.

pub mod family;
pub mod flow;
pub mod mimi;
pub mod model;
pub mod seanet;
pub mod teacher_diag;
pub mod weights;

pub use family::{
    PHONON_FIXED_SPEED, PhononEngineModel, PhononFamily, PhononProgressState, family,
};
pub use flow::{FlowBlock, FlowHead, FlowScratch, FlowWeights, TimeEmbedder};
pub use mimi::{MimiDecoder, MimiState, MimiTimings, MimiTransformerConfig};
pub use model::{
    CpuPhononRunner, FrameStepOutput, PHONON_DEFAULT_SEED, PHONON_DEFAULT_TEMP, PHONON_FRAME_RATE,
    PHONON_FRAMES_AFTER_EOS, PHONON_FRAMES_AFTER_EOS_SHORT, PHONON_LATENT_DIM,
    PHONON_MAX_CHUNK_TOKENS, PHONON_SAMPLE_RATE, PHONON_SAMPLES_PER_FRAME, PHONON_SHORT_MAX_WORDS,
    PhononChunk, PhononChunkSession, PhononRunner, SynthesisDebugOutput, SynthesisTimings,
    chunk_budget, count_words, frames_after_eos, prepare_text, sample_gaussian_noise, split_chunks,
};
pub use seanet::{SeanetDecoder, SeanetStageWeights, SeanetState, SeanetWeights, UpsampleState};
pub use weights::{PhononAssets, PhononConfig, VoiceEmbedding};
