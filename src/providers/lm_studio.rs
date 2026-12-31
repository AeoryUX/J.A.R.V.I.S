//! Backwards-compatible LM Studio provider exports backed by the generalized
//! OpenAI-compatible HTTP client in [`crate::providers::openai_compat`].

pub use crate::providers::openai_compat::{
    build_request_json, parse_models_response, parse_response, strip_thought_blocks,
    ConnectionConfig, OpenAiCompatProvider as LmStudioProvider, ProviderPreset,
    DEFAULT_LM_STUDIO_BASE_URL, DEFAULT_LM_STUDIO_URL, DEFAULT_OLLAMA_BASE_URL,
};
