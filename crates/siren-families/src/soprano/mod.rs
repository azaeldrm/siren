//! Soprano model family: loader, causal LM, sampler, text preparation, decoder, and pipeline.
//!
//! Deliberate difference from upstream Soprano: [`VocosDecodeOptions::default`] sets
//! `zero_dc_nyquist = true`, zeroing STFT DC (bin 0) and Nyquist (bin 1024, 16 kHz at 32 kHz)
//! before ISTFT to eliminate the constant ~-64 dBFS 16 kHz tone produced by upstream Vocos
//! while leaving audible speech (`47 Hz..15 kHz`) unchanged (`< -112 dBFS` diff).

pub mod family;
pub mod lm;
pub mod pipeline;
pub mod teacher_diag;
pub mod vocos;
pub mod weights;

pub use family::{
    CpuSopranoRunner, SopranoChunk, SopranoChunkSession, SopranoEngineModel, SopranoFamily,
    SopranoProgressState, SopranoRunner, family,
};

pub use lm::{
    LmGenerationOutput, SOPRANO_DEFAULT_MAX_STEPS, SOPRANO_MAX_CHUNK_CHARS,
    SOPRANO_MAX_PROMPT_TEXT_TOKENS, SopranoLmSession, SopranoSamplingConfig, build_prompt_tokens,
    detect_hidden_state_loop, normalize_for_soprano, split_soprano_chunks, step_budget,
};
pub use pipeline::{
    SOPRANO_DEFAULT_FIRST_WINDOW_STEPS, SOPRANO_DEFAULT_WINDOW_STEPS, SopranoPipelineTimings,
    SopranoSynthesisConfig, synthesize_streaming, synthesize_to_pcm16,
};
pub use vocos::{
    SOPRANO_STFT_MAG_CLAMP_MAX, SOPRANO_VOCOS_MAX_CHUNK_FRAMES, VocosDecodeOptions, VocosDecoder,
    VocosOutput, VocosTimings, WindowedVocosDecoder, context_input_frames,
    decode_raw_spectrum_to_complex, receptive_field_up,
};
pub use weights::{
    SOPRANO_BACKBONE_ROLE, SOPRANO_DECODER_ROLE, SOPRANO_FIXED_SPEED, SOPRANO_HOP_LENGTH,
    SOPRANO_SAMPLE_RATE, SOPRANO_SAMPLES_PER_STEP, SOPRANO_UPSCALING_FACTOR, SopranoAssets,
    SopranoBackboneConfig, SopranoDecoderConfig, SopranoSpecialTokens, TokenEmbedding,
    VocosBlockWeights, VocosInputWeight, VocosLinear, VocosLinearStorage, VocosWeightMode,
    VocosWeights, resolve_special_tokens,
};
