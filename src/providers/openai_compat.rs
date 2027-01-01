//! Generalized OpenAI-compatible HTTP chat provider implemented with `std` only.
//!
//! Supports LM Studio, Ollama, and any local or HTTP OpenAI-compatible server
//! exposing `/v1/chat/completions` and `/v1/models`.

use std::env;
use std::fmt;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::net::ToSocketAddrs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::core::chat::{ChatError, ChatProvider, Message, StreamCompletion};

pub const DEFAULT_LM_STUDIO_URL: &str = "http://localhost:1234";
pub const DEFAULT_LM_STUDIO_BASE_URL: &str = "http://localhost:1234/v1";
pub const DEFAULT_OLLAMA_BASE_URL: &str = "http://localhost:11434/v1";
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are J.A.R.V.I.S., a helpful local assistant.";
const DEFAULT_PROVIDER_NAME: &str = "OpenAI-Compatible";
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Built-in provider presets offered in the desktop Connections view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProviderPreset {
    LmStudio,
    Ollama,
    Custom,
    OfflineEcho,
}

impl ProviderPreset {
    pub const ALL: [Self; 4] = [
        Self::LmStudio,
        Self::Ollama,
        Self::Custom,
        Self::OfflineEcho,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::LmStudio => "LM Studio",
            Self::Ollama => "Ollama",
            Self::Custom => "Custom OpenAI-Compatible",
            Self::OfflineEcho => "Offline Echo",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::LmStudio => "LM Studio",
            Self::Ollama => "Ollama",
            Self::Custom => "Custom API",
            Self::OfflineEcho => "Offline Echo",
        }
    }

    pub fn default_base_url(self) -> &'static str {
        match self {
            Self::LmStudio => DEFAULT_LM_STUDIO_BASE_URL,
            Self::Ollama => DEFAULT_OLLAMA_BASE_URL,
            Self::Custom => DEFAULT_LM_STUDIO_BASE_URL,
            Self::OfflineEcho => "",
        }
    }

    pub fn is_offline(self) -> bool {
        matches!(self, Self::OfflineEcho)
    }
}

/// Optional OpenAI-compatible reasoning effort. `Default` omits the field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    Default,
    Low,
    Medium,
    High,
    ExtraHigh,
    Max,
}

impl ReasoningEffort {
    pub const ALL: [Self; 6] = [
        Self::Default,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::ExtraHigh,
        Self::Max,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::ExtraHigh => "Extra High",
            Self::Max => "Max",
        }
    }

    pub fn value(self) -> Option<&'static str> {
        match self {
            Self::Default => None,
            Self::Low => Some("low"),
            Self::Medium => Some("medium"),
            Self::High => Some("high"),
            Self::ExtraHigh => Some("xhigh"),
            Self::Max => Some("max"),
        }
    }
}

impl Default for ReasoningEffort {
    fn default() -> Self {
        Self::Default
    }
}

/// User-facing result of a lightweight provider capability probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompatibilityStatus {
    Supported,
    Unsupported,
    PartialIgnored,
    Untested,
}

impl CompatibilityStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Supported => "Supported",
            Self::Unsupported => "Unsupported",
            Self::PartialIgnored => "Partial / Ignored",
            Self::Untested => "Untested",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompatibilityProbe {
    pub status: CompatibilityStatus,
    pub explanation: String,
}

impl CompatibilityProbe {
    pub fn new(status: CompatibilityStatus, explanation: impl Into<String>) -> Self {
        Self {
            status,
            explanation: explanation.into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompatibilityReport {
    pub models: CompatibilityProbe,
    pub streaming: CompatibilityProbe,
    pub reasoning: CompatibilityProbe,
}

impl CompatibilityReport {
    pub fn offline() -> Self {
        Self {
            models: CompatibilityProbe::new(
                CompatibilityStatus::Supported,
                "Offline Echo needs no /v1/models request.",
            ),
            streaming: CompatibilityProbe::new(
                CompatibilityStatus::Supported,
                "Offline Echo uses the local single-chunk path.",
            ),
            reasoning: CompatibilityProbe::new(
                CompatibilityStatus::PartialIgnored,
                "Offline Echo does not perform model reasoning.",
            ),
        }
    }
}

/// Map an optional probe to a stable badge. `None` means the probe was not run;
/// `Ok(false)` means the endpoint responded but did not provide the capability.
pub fn compatibility_status_for_probe(
    result: Option<Result<bool, String>>,
) -> CompatibilityStatus {
    match result {
        None => CompatibilityStatus::Untested,
        Some(Ok(true)) => CompatibilityStatus::Supported,
        Some(Ok(false)) => CompatibilityStatus::PartialIgnored,
        Some(Err(_)) => CompatibilityStatus::Unsupported,
    }
}

/// Editable connection settings for switching providers at runtime.
///
/// The API key is intentionally redacted in `Debug` output.
#[derive(Clone, PartialEq, Eq)]
pub struct ConnectionConfig {
    pub preset: ProviderPreset,
    pub base_url: String,
    pub model: String,
    pub api_key: String,
    pub thinking: bool,
    pub reasoning_effort: ReasoningEffort,
}

impl ConnectionConfig {
    pub fn lm_studio_default() -> Self {
        Self {
            preset: ProviderPreset::LmStudio,
            base_url: DEFAULT_LM_STUDIO_BASE_URL.to_owned(),
            model: String::new(),
            api_key: String::new(),
            thinking: false,
            reasoning_effort: ReasoningEffort::Default,
        }
    }

    pub fn offline() -> Self {
        Self {
            preset: ProviderPreset::OfflineEcho,
            base_url: DEFAULT_LM_STUDIO_BASE_URL.to_owned(),
            model: String::new(),
            api_key: String::new(),
            thinking: false,
            reasoning_effort: ReasoningEffort::Default,
        }
    }

    pub fn from_provider(provider: &OpenAiCompatProvider) -> Self {
        let base_url = if provider.base_url().trim().is_empty() {
            DEFAULT_LM_STUDIO_BASE_URL.to_owned()
        } else {
            provider.base_url().to_owned()
        };
        let preset = infer_preset(&base_url, provider.provider_name());
        Self {
            preset,
            base_url,
            model: provider.model().unwrap_or_default().to_owned(),
            api_key: provider.api_key.clone().unwrap_or_default(),
            thinking: provider.thinking(),
            reasoning_effort: provider.reasoning_effort(),
        }
    }

    /// Concise status pill label combining active provider and optional model override.
    pub fn display_label(&self) -> String {
        let model = self.model.trim();
        if self.preset.is_offline() {
            "Offline Echo".to_owned()
        } else if model.is_empty() {
            self.preset.short_label().to_owned()
        } else {
            format!("{} · {}", self.preset.short_label(), model)
        }
    }

    /// Secondary detail line describing the active endpoint without exposing secrets.
    pub fn status_detail(&self) -> String {
        if self.preset.is_offline() {
            "no network or API key required".to_owned()
        } else {
            let base = self.base_url.trim();
            let base = if base.is_empty() {
                DEFAULT_LM_STUDIO_BASE_URL
            } else {
                base
            };
            if self.api_key.trim().is_empty() {
                base.to_owned()
            } else {
                format!("{base} · Bearer auth")
            }
        }
    }

    pub fn validate(&self) -> Result<(), ChatError> {
        if self.preset.is_offline() {
            return Ok(());
        }
        let base_url = self.base_url.trim();
        if base_url.is_empty() {
            return Err(provider_error("Base URL cannot be empty."));
        }
        HttpUrl::parse(base_url, Endpoint::Models)?;
        validate_api_key(&self.api_key)?;
        Ok(())
    }
}

impl Default for ConnectionConfig {
    fn default() -> Self {
        Self::lm_studio_default()
    }
}

impl fmt::Debug for ConnectionConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConnectionConfig")
            .field("preset", &self.preset)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key_set", &!self.api_key.trim().is_empty())
            .field("thinking", &self.thinking)
            .field("reasoning_effort", &self.reasoning_effort)
            .finish()
    }
}

fn infer_preset(base_url: &str, provider_name: &str) -> ProviderPreset {
    let lower_name = provider_name.to_ascii_lowercase();
    let lower_url = base_url.to_ascii_lowercase();
    if lower_name.contains("ollama") || lower_url.contains(":11434") {
        ProviderPreset::Ollama
    } else if lower_name.contains("lm studio") || lower_url.contains(":1234") {
        ProviderPreset::LmStudio
    } else {
        ProviderPreset::Custom
    }
}

/// Chat provider for any HTTP OpenAI-compatible endpoint.
#[derive(Clone)]
pub struct OpenAiCompatProvider {
    provider_name: String,
    base_url: String,
    model: Option<String>,
    api_key: Option<String>,
    thinking: bool,
    reasoning_effort: ReasoningEffort,
    timeout: Duration,
}

impl fmt::Debug for OpenAiCompatProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCompatProvider")
            .field("provider_name", &self.provider_name)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key_set", &self.api_key.is_some())
            .field("thinking", &self.thinking)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl OpenAiCompatProvider {
    /// Build a provider from explicit configuration values.
    pub fn new(
        base_url: impl Into<String>,
        model: Option<String>,
        thinking: bool,
    ) -> Self {
        let base_url = base_url.into();
        let model = model
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty());
        Self {
            provider_name: "LM Studio".to_owned(),
            base_url: base_url.trim().to_owned(),
            model,
            api_key: None,
            thinking,
            reasoning_effort: ReasoningEffort::Default,
            timeout: DEFAULT_TIMEOUT,
        }
    }

    /// Build a provider from an editable `ConnectionConfig`.
    pub fn from_config(config: &ConnectionConfig) -> Self {
        let base_url = if config.base_url.trim().is_empty() {
            DEFAULT_LM_STUDIO_BASE_URL
        } else {
            config.base_url.trim()
        };
        let model = Some(config.model.clone());
        let api_key = Some(config.api_key.clone());
        Self::new(base_url, model, config.thinking)
            .with_provider_name(config.preset.short_label())
            .with_api_key(api_key)
            .with_reasoning_effort(config.reasoning_effort)
    }

    /// Read LM Studio / OpenAI-compatible configuration from the process environment.
    pub fn from_env() -> Self {
        let base_url = env::var("LM_STUDIO_URL")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_LM_STUDIO_BASE_URL.to_owned());
        let model = env::var("LM_STUDIO_MODEL").ok();
        let api_key = env::var("LM_STUDIO_API_KEY").ok();
        let thinking = env::var("JARVIS_THINKING")
            .map(|value| thinking_flag(&value))
            .unwrap_or(false);
        Self::new(base_url, model, thinking)
            .with_provider_name("LM Studio")
            .with_api_key(api_key)
    }

    /// Set an optional bearer API key. Blank values clear the key.
    pub fn with_api_key(mut self, api_key: Option<String>) -> Self {
        self.api_key = api_key
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty());
        self
    }

    /// Set the optional reasoning effort sent when thinking is enabled.
    pub fn with_reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.reasoning_effort = effort;
        self
    }

    /// Set the display name used in user-facing error messages.
    pub fn with_provider_name(mut self, name: impl Into<String>) -> Self {
        let name = name.into();
        let trimmed = name.trim();
        self.provider_name = if trimmed.is_empty() {
            DEFAULT_PROVIDER_NAME.to_owned()
        } else {
            trimmed.to_owned()
        };
        self
    }

    /// Override the connect/read/write timeout, primarily for embedding, probes, and tests.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn provider_name(&self) -> &str {
        &self.provider_name
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    pub fn has_api_key(&self) -> bool {
        self.api_key.is_some()
    }

    pub fn thinking(&self) -> bool {
        self.thinking
    }

    pub fn reasoning_effort(&self) -> ReasoningEffort {
        self.reasoning_effort
    }

    fn effective_reasoning_effort(&self) -> ReasoningEffort {
        if self.thinking {
            self.reasoning_effort
        } else {
            ReasoningEffort::Default
        }
    }

    /// Hit `GET /v1/models` on the configured endpoint and return listed model IDs.
    pub fn list_models(&self) -> Result<Vec<String>, ChatError> {
        let response = self.send_request("GET", Endpoint::Models, None)?;
        parse_models_response(&response)
    }

    /// Run lightweight, non-destructive provider probes for the Skills tab.
    /// Each probe returns a badge and an explanation instead of panicking.
    pub fn check_compatibility(config: &ConnectionConfig) -> CompatibilityReport {
        if config.preset.is_offline() {
            return CompatibilityReport::offline();
        }

        let provider = Self::from_config(config).with_timeout(Duration::from_secs(5));
        let models = match provider.list_models() {
            Ok(models) if models.is_empty() => CompatibilityProbe::new(
                CompatibilityStatus::PartialIgnored,
                "The /v1/models endpoint responded with no model IDs.",
            ),
            Ok(models) => CompatibilityProbe::new(
                CompatibilityStatus::Supported,
                format!("The /v1/models endpoint returned {} model(s).", models.len()),
            ),
            Err(error) => CompatibilityProbe::new(
                CompatibilityStatus::Unsupported,
                format!("The /v1/models probe failed: {error}"),
            ),
        };

        let mut streaming_config = config.clone();
        streaming_config.thinking = false;
        streaming_config.reasoning_effort = ReasoningEffort::Default;
        let mut streaming_provider =
            Self::from_config(&streaming_config).with_timeout(Duration::from_secs(5));
        let streaming = Self::probe_streaming(&mut streaming_provider);
        let mut reasoning_config = config.clone();
        reasoning_config.thinking = true;
        reasoning_config.reasoning_effort = ReasoningEffort::Low;
        let mut reasoning_provider =
            Self::from_config(&reasoning_config).with_timeout(Duration::from_secs(5));
        let reasoning = Self::probe_reasoning(&mut reasoning_provider);

        CompatibilityReport {
            models,
            streaming,
            reasoning,
        }
    }

    fn probe_streaming(provider: &mut Self) -> CompatibilityProbe {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut received = false;
        let mut callback = |_text: String| {
            received = true;
        };
        let result = provider.chat_stream_detailed(
            vec![Message::user("Reply with OK.")],
            &mut callback,
            cancel,
        );
        match result {
            Ok((completion, _)) if completion.cancelled => CompatibilityProbe::new(
                CompatibilityStatus::Untested,
                "The streaming probe was cancelled before completion.",
            ),
            Ok((_, true)) if received => CompatibilityProbe::new(
                CompatibilityStatus::Supported,
                "Native SSE delta content was received.",
            ),
            Ok((_, false)) if received => CompatibilityProbe::new(
                CompatibilityStatus::PartialIgnored,
                "A JSON response arrived instead of native SSE deltas.",
            ),
            Ok(_) => CompatibilityProbe::new(
                CompatibilityStatus::PartialIgnored,
                "The probe returned no visible delta content.",
            ),
            Err(error) => CompatibilityProbe::new(
                CompatibilityStatus::Unsupported,
                format!("The streaming probe failed: {error}"),
            ),
        }
    }

    fn probe_reasoning(provider: &mut Self) -> CompatibilityProbe {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut transcript = String::new();
        let mut callback = |text: String| {
            transcript.push_str(&text);
        };
        let result = provider.chat_stream_detailed(
            vec![Message::user("Reply with OK.")],
            &mut callback,
            cancel,
        );
        match result {
            Ok((completion, _)) if completion.cancelled => CompatibilityProbe::new(
                CompatibilityStatus::Untested,
                "The reasoning probe was cancelled before completion.",
            ),
            Ok(_) => {
                let lower = transcript.to_ascii_lowercase();
                if lower.contains("<think>")
                    || lower.contains("<|think|>")
                    || lower.contains("<|channel")
                {
                    CompatibilityProbe::new(
                        CompatibilityStatus::Supported,
                        "Reasoning tags were visible in the tiny probe response.",
                    )
                } else {
                    CompatibilityProbe::new(
                        CompatibilityStatus::PartialIgnored,
                        "No reasoning tags were visible; thinking or reasoning_effort may be ignored.",
                    )
                }
            }
            Err(error) => {
                let message = error.to_string();
                if message.contains("HTTP 400") || message.contains("HTTP 404") {
                    CompatibilityProbe::new(
                        CompatibilityStatus::Unsupported,
                        format!("The reasoning probe was rejected: {message}"),
                    )
                } else {
                    CompatibilityProbe::new(
                        CompatibilityStatus::Untested,
                        format!("The reasoning probe could not be completed: {message}"),
                    )
                }
            }
        }
    }

    /// Stream a chat completion through `on_delta` using SSE when available.
    /// Cancellation is cooperative and is checked between socket reads and events.
    pub fn chat_stream(
        &mut self,
        messages: Vec<Message>,
        on_delta: &mut dyn FnMut(String),
        cancel: Arc<AtomicBool>,
    ) -> Result<StreamCompletion, ChatError> {
        self.chat_stream_detailed(messages, on_delta, cancel)
            .map(|(completion, _)| completion)
    }

    /// Internal probe-friendly result that also records whether the server
    /// actually used SSE rather than the single-chunk JSON fallback.
    fn chat_stream_detailed(
        &mut self,
        messages: Vec<Message>,
        on_delta: &mut dyn FnMut(String),
        cancel: Arc<AtomicBool>,
    ) -> Result<(StreamCompletion, bool), ChatError> {
        if messages.is_empty() {
            return Err(provider_error(format!(
                "No messages were provided to {}.",
                self.provider_name
            )));
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok((StreamCompletion { cancelled: true }, false));
        }
        let request = build_streaming_request_json_with_reasoning_effort(
            &messages,
            self.model.as_deref(),
            self.thinking,
            self.effective_reasoning_effort(),
        );
        let mut native_stream = false;
        match self.stream_request(&request, on_delta, cancel, &mut native_stream) {
            Ok(completion) => Ok((completion, native_stream)),
            Err(StreamError::Cancelled) => {
                Ok((StreamCompletion { cancelled: true }, native_stream))
            }
            Err(StreamError::Failed(error)) => Err(error),
        }
    }

    /// Alias for callers that prefer the verb-first streaming name.
    pub fn stream_chat(
        &mut self,
        messages: Vec<Message>,
        on_delta: &mut dyn FnMut(String),
        cancel: Arc<AtomicBool>,
    ) -> Result<StreamCompletion, ChatError> {
        self.chat_stream(messages, on_delta, cancel)
    }

    fn stream_request(
        &self,
        request: &str,
        on_delta: &mut dyn FnMut(String),
        cancel: Arc<AtomicBool>,
        native_stream: &mut bool,
    ) -> Result<StreamCompletion, StreamError> {
        let started = Instant::now();
        let url = HttpUrl::parse(&self.base_url, Endpoint::ChatCompletions)?;
        let auth_header = match &self.api_key {
            Some(key) => {
                validate_api_key(key)?;
                format!("Authorization: Bearer {}\r\n", key)
            }
            None => String::new(),
        };
        let mut stream = self.open_stream(&url)?;
        let request_head = format!(
            "POST {} HTTP/1.1\r\nHost: {}\r\n{}Content-Type: application/json\r\nAccept: text/event-stream, application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            url.path,
            url.host_header,
            auth_header,
            request.len(),
            request,
        );
        stream
            .write_all(request_head.as_bytes())
            .map_err(|error| StreamError::Failed(self.io_error("write", error)))?;

        let mut raw = StreamingReader::new(
            &mut stream,
            &self.provider_name,
            self.timeout,
            started,
            cancel.clone(),
        );
        let header_bytes = raw.read_until(b"\r\n\r\n", 16 * 1024)?;
        let head = parse_stream_head(&header_bytes, &self.provider_name)?;
        *native_stream = head.content_type == ResponseContentType::EventStream;
        let response = head.response;
        let mut body = DecodedBodyReader::new(raw, response);

        if response.status < 200 || response.status >= 300 {
            let body_bytes = body.read_to_end()?;
            return Err(StreamError::Failed(http_status_error(
                &self.provider_name,
                response,
                &body_bytes,
            )));
        }

        if head.content_type == ResponseContentType::Json {
            let body_bytes = body.read_to_end()?;
            if cancel.load(Ordering::Relaxed) {
                return Err(StreamError::Cancelled);
            }
            let text = String::from_utf8(body_bytes).map_err(|_| {
                StreamError::Failed(provider_error(format!(
                    "{} response was not UTF-8",
                    self.provider_name
                )))
            })?;
            let content = parse_response(&text)?;
            let mut sanitizer = StreamingSanitizer::new(self.thinking);
            if cancel.load(Ordering::Relaxed) {
                return Err(StreamError::Cancelled);
            }
            let visible = sanitizer.push(&content);
            if !visible.is_empty() {
                on_delta(visible);
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(StreamError::Cancelled);
            }
            let tail = sanitizer.finish();
            if !tail.is_empty() {
                on_delta(tail);
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(StreamError::Cancelled);
            }
            return Ok(StreamCompletion::default());
        }

        let mut sanitizer = StreamingSanitizer::new(self.thinking);
        while let Some(line_bytes) = body.read_line()? {
            if cancel.load(Ordering::Relaxed) {
                return Err(StreamError::Cancelled);
            }
            let line = std::str::from_utf8(&line_bytes).map_err(|_| {
                StreamError::Failed(provider_error(format!(
                    "{} returned a non-UTF-8 SSE line",
                    self.provider_name
                )))
            })?;
            if line.is_empty() || line.starts_with(':') {
                continue;
            }
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.strip_prefix(' ').unwrap_or(data);
            if data.trim().is_empty() {
                continue;
            }
            if data.trim() == "[DONE]" {
                break;
            }
            match parse_stream_event(data, &self.provider_name)? {
                StreamEvent::Delta(Some(content)) if !content.is_empty() => {
                    let visible = sanitizer.push(&content);
                    if !visible.is_empty() {
                        on_delta(visible);
                    }
                }
                StreamEvent::Delta(_) => {}
                StreamEvent::Error(message) => {
                    return Err(StreamError::Failed(provider_error(format!(
                        "{} returned an error: {}",
                        self.provider_name, message
                    ))));
                }
            }
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(StreamError::Cancelled);
        }
        let tail = sanitizer.finish();
        if !tail.is_empty() {
            on_delta(tail);
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(StreamError::Cancelled);
        }
        Ok(StreamCompletion::default())
    }

    fn open_stream(&self, url: &HttpUrl) -> Result<TcpStream, StreamError> {
        let addresses = (url.host.as_str(), url.port)
            .to_socket_addrs()
            .map_err(|error| {
                StreamError::Failed(provider_error(format!(
                    "Could not resolve {} host '{}': {}",
                    self.provider_name, url.host, error
                )))
            })?;
        let mut last_error = None;
        let mut stream = None;
        for address in addresses {
            match TcpStream::connect_timeout(&address, self.timeout) {
                Ok(connected) => {
                    stream = Some(connected);
                    break;
                }
                Err(error) => last_error = Some(error),
            }
        }
        let stream = stream.ok_or_else(|| {
            let detail = last_error
                .map(|error| error.to_string())
                .unwrap_or_else(|| "no addresses resolved".to_owned());
            StreamError::Failed(provider_error(format!(
                "Could not connect to {} at {}. Is the server running? ({})",
                self.provider_name, self.base_url, detail
            )))
        })?;
        stream
            .set_read_timeout(Some(stream_read_timeout(self.timeout)))
            .map_err(|error| StreamError::Failed(self.io_error("timeout configuration", error)))?;
        stream
            .set_write_timeout(Some(self.timeout))
            .map_err(|error| StreamError::Failed(self.io_error("timeout configuration", error)))?;
        Ok(stream)
    }

    fn send_request(
        &self,
        method: &str,
        endpoint: Endpoint,
        body: Option<&str>,
    ) -> Result<String, ChatError> {
        let url = HttpUrl::parse(&self.base_url, endpoint)?;
        let auth_header = match &self.api_key {
            Some(key) => {
                validate_api_key(key)?;
                format!("Authorization: Bearer {}\r\n", key)
            }
            None => String::new(),
        };

        let addresses = (url.host.as_str(), url.port)
            .to_socket_addrs()
            .map_err(|error| {
                provider_error(format!(
                    "Could not resolve {} host '{}': {}",
                    self.provider_name, url.host, error
                ))
            })?;

        let mut last_error = None;
        let mut stream = None;
        for address in addresses {
            match TcpStream::connect_timeout(&address, self.timeout) {
                Ok(connected) => {
                    stream = Some(connected);
                    break;
                }
                Err(error) => last_error = Some(error),
            }
        }
        let mut stream = stream.ok_or_else(|| {
            let detail = last_error
                .map(|error| error.to_string())
                .unwrap_or_else(|| "no addresses resolved".to_owned());
            provider_error(format!(
                "Could not connect to {} at {}. Is the server running? ({})",
                self.provider_name, self.base_url, detail
            ))
        })?;
        stream
            .set_read_timeout(Some(self.timeout))
            .map_err(|error| self.io_error("timeout configuration", error))?;
        stream
            .set_write_timeout(Some(self.timeout))
            .map_err(|error| self.io_error("timeout configuration", error))?;

        let request = match body {
            Some(payload) => format!(
                "{method} {path} HTTP/1.1\r\nHost: {host}\r\n{auth}Content-Type: application/json\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n{payload}",
                method = method,
                path = url.path,
                host = url.host_header,
                auth = auth_header,
                len = payload.len(),
                payload = payload,
            ),
            None => format!(
                "{method} {path} HTTP/1.1\r\nHost: {host}\r\n{auth}Accept: application/json\r\nConnection: close\r\n\r\n",
                method = method,
                path = url.path,
                host = url.host_header,
                auth = auth_header,
            ),
        };
        stream
            .write_all(request.as_bytes())
            .map_err(|error| self.io_error("write", error))?;
        read_http_response(&mut stream, &self.provider_name)
    }

    fn io_error(&self, context: &str, error: io::Error) -> ChatError {
        match error.kind() {
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => provider_error(format!(
                "{} {} timed out. Check that the server is running and try again.",
                self.provider_name, context
            )),
            io::ErrorKind::ConnectionRefused => provider_error(format!(
                "Could not connect to {}. Is the server running?",
                self.provider_name
            )),
            _ => provider_error(format!(
                "{} {} failed: {}",
                self.provider_name, context, error
            )),
        }
    }
}

impl ChatProvider for OpenAiCompatProvider {
    fn chat(&mut self, messages: Vec<Message>) -> Result<String, ChatError> {
        if messages.is_empty() {
            return Err(provider_error(format!(
                "No messages were provided to {}.",
                self.provider_name
            )));
        }
        let request = build_request_json_with_reasoning_effort(
            &messages,
            self.model.as_deref(),
            self.thinking,
            self.effective_reasoning_effort(),
        );
        let response = self.send_request("POST", Endpoint::ChatCompletions, Some(&request))?;
        let content = parse_response(&response)?;
        Ok(strip_thought_blocks(&content))
    }

    fn chat_stream(
        &mut self,
        messages: Vec<Message>,
        on_delta: &mut dyn FnMut(String),
        cancel: Arc<AtomicBool>,
    ) -> Result<StreamCompletion, ChatError> {
        OpenAiCompatProvider::chat_stream(self, messages, on_delta, cancel)
    }
}

fn validate_api_key(api_key: &str) -> Result<(), ChatError> {
    if api_key.contains('\r') || api_key.contains('\n') {
        return Err(provider_error("API key must not contain newline characters."));
    }
    Ok(())
}

fn thinking_flag(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Build an OpenAI-compatible chat-completions request body.
pub fn build_request_json(
    messages: &[Message],
    model: Option<&str>,
    thinking: bool,
) -> String {
    build_request_json_with_stream(
        messages,
        model,
        thinking,
        false,
        ReasoningEffort::Default,
    )
}

/// Build a non-streaming request with an explicit reasoning-effort selection.
pub fn build_request_json_with_reasoning_effort(
    messages: &[Message],
    model: Option<&str>,
    thinking: bool,
    reasoning_effort: ReasoningEffort,
) -> String {
    build_request_json_with_stream(messages, model, thinking, false, reasoning_effort)
}

/// Build a request body that asks the compatible endpoint for SSE deltas.
pub fn build_streaming_request_json(
    messages: &[Message],
    model: Option<&str>,
    thinking: bool,
) -> String {
    build_request_json_with_stream(
        messages,
        model,
        thinking,
        true,
        ReasoningEffort::Default,
    )
}

/// Build a streaming request with an explicit reasoning-effort selection.
pub fn build_streaming_request_json_with_reasoning_effort(
    messages: &[Message],
    model: Option<&str>,
    thinking: bool,
    reasoning_effort: ReasoningEffort,
) -> String {
    build_request_json_with_stream(messages, model, thinking, true, reasoning_effort)
}

fn build_request_json_with_stream(
    messages: &[Message],
    model: Option<&str>,
    thinking: bool,
    stream: bool,
    reasoning_effort: ReasoningEffort,
) -> String {
    let prepared = prepare_messages(messages, thinking);
    let mut output = String::from("{\"messages\":[");
    for (index, message) in prepared.iter().enumerate() {
        if index > 0 {
            output.push(',');
        }
        output.push_str("{\"role\":");
        output.push_str(&json_string(&message.role));
        output.push_str(",\"content\":");
        output.push_str(&json_string(&message.content));
        output.push('}');
    }
    output.push_str(if stream {
        "],\"stream\":true"
    } else {
        "],\"stream\":false"
    });
    if let Some(model) = model.map(str::trim).filter(|value| !value.is_empty()) {
        output.push_str(",\"model\":");
        output.push_str(&json_string(model));
    }
    if let Some(effort) = reasoning_effort.value() {
        output.push_str(",\"reasoning_effort\":");
        output.push_str(&json_string(effort));
    }
    output.push('}');
    output
}

fn prepare_messages(messages: &[Message], thinking: bool) -> Vec<Message> {
    let mut prepared: Vec<Message> = messages
        .iter()
        .map(|message| Message {
            role: message.role.clone(),
            content: if message.role.eq_ignore_ascii_case("assistant") {
                strip_thought_blocks(&message.content)
            } else {
                message.content.clone()
            },
        })
        .collect();

    if thinking {
        const MARKER: &str = "<|think|>";
        if let Some(system) = prepared
            .iter_mut()
            .find(|message| message.role.eq_ignore_ascii_case("system"))
        {
            if !system.content.trim_start().starts_with(MARKER) {
                if system.content.trim().is_empty() {
                    system.content = format!("{}{}", MARKER, DEFAULT_SYSTEM_PROMPT);
                } else {
                    system.content = format!("{}{}", MARKER, system.content);
                }
            }
        } else {
            prepared.insert(
                0,
                Message {
                    role: "system".to_owned(),
                    content: format!("{}{}", MARKER, DEFAULT_SYSTEM_PROMPT),
                },
            );
        }
    }
    prepared
}

/// Remove common thought/reasoning blocks from assistant text.
pub fn strip_thought_blocks(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut remaining = input;
    while let Some((start, end)) = next_thought_block(remaining) {
        output.push_str(&remaining[..start]);
        remaining = &remaining[end..];
    }
    output.push_str(remaining);
    output.trim().to_owned()
}

fn next_thought_block(input: &str) -> Option<(usize, usize)> {
    let lower = input.to_ascii_lowercase();
    let tag_start = lower.find("<think>");
    let marker_start = lower.find("<|think|>");
    let channel_start = find_channel_thought_start(&lower);
    let (start, kind) = [
        tag_start.map(|position| (position, "tag")),
        marker_start.map(|position| (position, "marker")),
        channel_start.map(|position| (position, "channel")),
    ]
    .into_iter()
    .flatten()
    .min_by_key(|candidate| candidate.0)?;

    match kind {
        "tag" => {
            let content_start = start + "<think>".len();
            let end = lower[content_start..]
                .find("</think>")
                .map(|position| content_start + position + "</think>".len())
                .unwrap_or(input.len());
            Some((start, end))
        }
        "marker" => {
            let content_start = start + "<|think|>".len();
            let end = find_channel_end(&lower, content_start).unwrap_or(input.len());
            Some((start, end))
        }
        _ => {
            let end = find_channel_end(&lower, start + "<|channel".len())
                .unwrap_or(input.len());
            Some((start, end))
        }
    }
}

fn find_channel_thought_start(lower: &str) -> Option<usize> {
    let marker = "<|channel";
    let mut search_start = 0;
    while let Some(relative) = lower[search_start..].find(marker) {
        let start = search_start + relative;
        let mut cursor = start + marker.len();
        while lower
            .as_bytes()
            .get(cursor)
            .map(|byte| byte.is_ascii_whitespace())
            .unwrap_or(false)
        {
            cursor += 1;
        }
        match lower.as_bytes().get(cursor).copied() {
            Some(b'|') => {
                cursor += 1;
                if lower.as_bytes().get(cursor).copied() == Some(b'>') {
                    cursor += 1;
                }
            }
            Some(b'>') => cursor += 1,
            _ => {}
        }
        while lower
            .as_bytes()
            .get(cursor)
            .map(|byte| byte.is_ascii_whitespace())
            .unwrap_or(false)
        {
            cursor += 1;
        }
        if ["thought", "analysis", "reasoning"]
            .iter()
            .any(|kind| lower[cursor..].starts_with(kind))
        {
            return Some(start);
        }
        search_start = start + marker.len();
    }
    None
}

fn find_channel_end(lower: &str, from: usize) -> Option<usize> {
    ["<|end|>", "<|end>", "<|end_of_text|>"]
        .iter()
        .filter_map(|marker| {
            lower[from..]
                .find(marker)
                .map(|position| from + position + marker.len())
        })
        .min()
}

/// Parse the first chat-completion message content from an OpenAI-compatible response.
pub fn parse_response(body: &str) -> Result<String, ChatError> {
    let mut parser = JsonParser::new(body);
    parser.skip_whitespace();
    let content = parse_response_object(&mut parser)
        .map_err(|error| provider_error(format!("Could not parse response: {}", error)))?;
    parser
        .finish()
        .map_err(|error| provider_error(format!("Could not parse response: {}", error)))?;
    content.ok_or_else(|| {
        provider_error("Response did not contain choices[0].message.content")
    })
}

/// Parse model IDs from an OpenAI-compatible `GET /v1/models` JSON response.
pub fn parse_models_response(body: &str) -> Result<Vec<String>, ChatError> {
    let mut parser = JsonParser::new(body);
    parser.skip_whitespace();
    let models = parser
        .parse_models_object()
        .map_err(|error| provider_error(format!("Could not parse /v1/models response: {}", error)))?;
    parser
        .finish()
        .map_err(|error| provider_error(format!("Could not parse /v1/models response: {}", error)))?;
    Ok(models)
}

fn parse_response_object(parser: &mut JsonParser<'_>) -> Result<Option<String>, String> {
    parser.expect(b'{')?;
    parser.skip_whitespace();
    let mut content = None;
    if !parser.consume(b'}') {
        loop {
            parser.skip_whitespace();
            let key = parser.parse_string()?;
            parser.skip_whitespace();
            parser.expect(b':')?;
            parser.skip_whitespace();
            if key == "choices" {
                if content.is_none() {
                    content = parser.parse_choices()?;
                } else {
                    parser.skip_value()?;
                }
            } else {
                parser.skip_value()?;
            }
            parser.skip_whitespace();
            if parser.consume(b',') {
                continue;
            }
            parser.expect(b'}')?;
            break;
        }
    }
    Ok(content)
}

impl<'a> JsonParser<'a> {
    fn parse_models_object(&mut self) -> Result<Vec<String>, String> {
        self.expect(b'{')?;
        self.skip_whitespace();
        let mut models = Vec::new();
        if !self.consume(b'}') {
            loop {
                self.skip_whitespace();
                let key = self.parse_string()?;
                self.skip_whitespace();
                self.expect(b':')?;
                self.skip_whitespace();
                if key == "data" && models.is_empty() {
                    models = self.parse_models_array()?;
                } else {
                    self.skip_value()?;
                }
                self.skip_whitespace();
                if self.consume(b',') {
                    continue;
                }
                self.expect(b'}')?;
                break;
            }
        }
        Ok(models)
    }

    fn parse_models_array(&mut self) -> Result<Vec<String>, String> {
        self.expect(b'[')?;
        self.skip_whitespace();
        let mut models = Vec::new();
        if self.consume(b']') {
            return Ok(models);
        }
        loop {
            self.skip_whitespace();
            if self.peek() == Some(b'{') {
                if let Some(id) = self.parse_model_entry()? {
                    models.push(id);
                }
            } else {
                self.skip_value()?;
            }
            self.skip_whitespace();
            if self.consume(b',') {
                continue;
            }
            self.expect(b']')?;
            break;
        }
        Ok(models)
    }

    fn parse_model_entry(&mut self) -> Result<Option<String>, String> {
        self.expect(b'{')?;
        self.skip_whitespace();
        let mut id = None;
        if !self.consume(b'}') {
            loop {
                self.skip_whitespace();
                let key = self.parse_string()?;
                self.skip_whitespace();
                self.expect(b':')?;
                self.skip_whitespace();
                if key == "id" && self.peek() == Some(b'"') {
                    let parsed = self.parse_string()?;
                    if !parsed.trim().is_empty() && id.is_none() {
                        id = Some(parsed);
                    }
                } else {
                    self.skip_value()?;
                }
                self.skip_whitespace();
                if self.consume(b',') {
                    continue;
                }
                self.expect(b'}')?;
                break;
            }
        }
        Ok(id)
    }

    fn parse_choices(&mut self) -> Result<Option<String>, String> {
        self.expect(b'[')?;
        self.skip_whitespace();
        let mut content = None;
        if self.consume(b']') {
            return Ok(content);
        }
        loop {
            self.skip_whitespace();
            let choice = self.parse_choice()?;
            if content.is_none() {
                content = choice;
            }
            self.skip_whitespace();
            if self.consume(b',') {
                continue;
            }
            self.expect(b']')?;
            break;
        }
        Ok(content)
    }

    fn parse_choice(&mut self) -> Result<Option<String>, String> {
        self.expect(b'{')?;
        self.skip_whitespace();
        let mut content = None;
        if !self.consume(b'}') {
            loop {
                self.skip_whitespace();
                let key = self.parse_string()?;
                self.skip_whitespace();
                self.expect(b':')?;
                self.skip_whitespace();
                if key == "message" {
                    let message_content = self.parse_message_object()?;
                    if content.is_none() {
                        content = message_content;
                    }
                } else {
                    self.skip_value()?;
                }
                self.skip_whitespace();
                if self.consume(b',') {
                    continue;
                }
                self.expect(b'}')?;
                break;
            }
        }
        Ok(content)
    }

    fn parse_message_object(&mut self) -> Result<Option<String>, String> {
        self.expect(b'{')?;
        self.skip_whitespace();
        let mut content = None;
        if !self.consume(b'}') {
            loop {
                self.skip_whitespace();
                let key = self.parse_string()?;
                self.skip_whitespace();
                self.expect(b':')?;
                self.skip_whitespace();
                if key == "content" {
                    if self.peek() == Some(b'n') {
                        self.consume_literal(b"null")?;
                        content = None;
                    } else {
                        content = Some(self.parse_string()?);
                    }
                } else {
                    self.skip_value()?;
                }
                self.skip_whitespace();
                if self.consume(b',') {
                    continue;
                }
                self.expect(b'}')?;
                break;
            }
        }
        Ok(content)
    }
}

/// Encode a string as JSON, including control characters and quotes.
fn json_string(value: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(value.len() + 2);
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{08}' => output.push_str("\\b"),
            '\u{0C}' => output.push_str("\\f"),
            c if c <= '\u{1F}' => {
                let code = c as u32;
                output.push_str("\\u");
                output.push(HEX[((code >> 12) & 0xF) as usize] as char);
                output.push(HEX[((code >> 8) & 0xF) as usize] as char);
                output.push(HEX[((code >> 4) & 0xF) as usize] as char);
                output.push(HEX[(code & 0xF) as usize] as char);
            }
            c => output.push(c),
        }
    }
    output.push('"');
    output
}

struct JsonParser<'a> {
    input: &'a [u8],
    position: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input: input.as_bytes(),
            position: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.input.get(self.position).copied()
    }

    fn skip_whitespace(&mut self) {
        while let Some(byte) = self.peek() {
            if matches!(byte, b' ' | b'\n' | b'\r' | b'\t') {
                self.position += 1;
            } else {
                break;
            }
        }
    }

    fn consume(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: u8) -> Result<(), String> {
        if self.consume(expected) {
            Ok(())
        } else {
            Err(format!("Expected byte {}", expected))
        }
    }

    fn finish(&mut self) -> Result<(), String> {
        self.skip_whitespace();
        if self.position == self.input.len() {
            Ok(())
        } else {
            Err("Trailing data after JSON value".to_owned())
        }
    }

    fn consume_literal(&mut self, literal: &[u8]) -> Result<(), String> {
        let end = self.position.saturating_add(literal.len());
        if self.input.get(self.position..end) == Some(literal) {
            self.position = end;
            Ok(())
        } else {
            Err("Invalid JSON literal".to_owned())
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut output = String::new();
        let mut segment_start = self.position;
        loop {
            let byte = self
                .peek()
                .ok_or_else(|| "Unterminated JSON string".to_owned())?;
            match byte {
                b'"' => {
                    let segment = std::str::from_utf8(
                        &self.input[segment_start..self.position],
                    )
                    .map_err(|_| "Invalid UTF-8 in JSON string".to_owned())?;
                    output.push_str(segment);
                    self.position += 1;
                    return Ok(output);
                }
                b'\\' => {
                    let segment = std::str::from_utf8(
                        &self.input[segment_start..self.position],
                    )
                    .map_err(|_| "Invalid UTF-8 in JSON string".to_owned())?;
                    output.push_str(segment);
                    self.position += 1;
                    let escape = self
                        .peek()
                        .ok_or_else(|| "Unterminated JSON escape".to_owned())?;
                    self.position += 1;
                    match escape {
                        b'"' => output.push('"'),
                        b'\\' => output.push('\\'),
                        b'/' => output.push('/'),
                        b'b' => output.push('\u{08}'),
                        b'f' => output.push('\u{0C}'),
                        b'n' => output.push('\n'),
                        b'r' => output.push('\r'),
                        b't' => output.push('\t'),
                        b'u' => output.push(self.parse_unicode_escape()?),
                        _ => return Err("Invalid JSON escape".to_owned()),
                    }
                    segment_start = self.position;
                }
                0x00..=0x1F => {
                    return Err("Control character in JSON string".to_owned());
                }
                _ => self.position += 1,
            }
        }
    }

    fn parse_unicode_escape(&mut self) -> Result<char, String> {
        let first = self.parse_hex_quad()?;
        let code = if (0xD800..=0xDBFF).contains(&first) {
            if self.peek() != Some(b'\\')
                || self.input.get(self.position + 1).copied() != Some(b'u')
            {
                return Err("Missing low surrogate".to_owned());
            }
            self.position += 2;
            let second = self.parse_hex_quad()?;
            if !(0xDC00..=0xDFFF).contains(&second) {
                return Err("Invalid low surrogate".to_owned());
            }
            0x10000 + (((first as u32 - 0xD800) << 10) | (second as u32 - 0xDC00))
        } else if (0xDC00..=0xDFFF).contains(&first) {
            return Err("Unexpected low surrogate".to_owned());
        } else {
            first as u32
        };
        char::from_u32(code).ok_or_else(|| "Invalid Unicode escape".to_owned())
    }

    fn parse_hex_quad(&mut self) -> Result<u16, String> {
        let mut value = 0u16;
        for _ in 0..4 {
            let byte = self
                .peek()
                .ok_or_else(|| "Incomplete Unicode escape".to_owned())?;
            let digit = match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                b'A'..=b'F' => byte - b'A' + 10,
                _ => return Err("Invalid Unicode escape".to_owned()),
            };
            value = value * 16 + digit as u16;
            self.position += 1;
        }
        Ok(value)
    }

    fn skip_value(&mut self) -> Result<(), String> {
        self.skip_whitespace();
        match self.peek() {
            Some(b'"') => self.parse_string().map(|_| ()),
            Some(b'{') => self.skip_object(),
            Some(b'[') => self.skip_array(),
            Some(b't') => self.consume_literal(b"true"),
            Some(b'f') => self.consume_literal(b"false"),
            Some(b'n') => self.consume_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.skip_number(),
            _ => Err("Expected JSON value".to_owned()),
        }
    }

    fn skip_object(&mut self) -> Result<(), String> {
        self.expect(b'{')?;
        self.skip_whitespace();
        if self.consume(b'}') {
            return Ok(());
        }
        loop {
            self.skip_whitespace();
            self.parse_string()?;
            self.skip_whitespace();
            self.expect(b':')?;
            self.skip_value()?;
            self.skip_whitespace();
            if self.consume(b',') {
                continue;
            }
            self.expect(b'}')?;
            return Ok(());
        }
    }

    fn skip_array(&mut self) -> Result<(), String> {
        self.expect(b'[')?;
        self.skip_whitespace();
        if self.consume(b']') {
            return Ok(());
        }
        loop {
            self.skip_value()?;
            self.skip_whitespace();
            if self.consume(b',') {
                continue;
            }
            self.expect(b']')?;
            return Ok(());
        }
    }

    fn skip_number(&mut self) -> Result<(), String> {
        let start = self.position;
        while let Some(byte) = self.peek() {
            if matches!(byte, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                self.position += 1;
            } else {
                break;
            }
        }
        if self.position == start {
            Err("Invalid JSON number".to_owned())
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Copy)]
enum Endpoint {
    ChatCompletions,
    Models,
}

struct HttpUrl {
    host: String,
    port: u16,
    host_header: String,
    path: String,
}

impl HttpUrl {
    fn parse(base_url: &str, endpoint: Endpoint) -> Result<Self, ChatError> {
        let base_url = base_url.trim();
        let rest = base_url.strip_prefix("http://").ok_or_else(|| {
            if base_url.starts_with("https://") {
                provider_error(
                    "HTTPS URLs are not supported by the std-only HTTP client. Use http:// or a local HTTP proxy.",
                )
            } else {
                provider_error(
                    "Base URL must start with http:// (e.g. http://localhost:1234/v1).",
                )
            }
        })?;
        if rest.contains(['\r', '\n']) {
            return Err(provider_error("Base URL must not contain newline characters."));
        }
        let (authority, base_path) = match rest.find('/') {
            Some(position) => (&rest[..position], &rest[position..]),
            None => (rest, ""),
        };
        if authority.is_empty() {
            return Err(provider_error("Base URL is missing a host."));
        }
        let (host, port) = parse_authority(authority)?;
        if host.is_empty() {
            return Err(provider_error("Base URL is missing a host."));
        }
        let base_path = base_path.trim_end_matches('/');
        let path = resolve_endpoint_path(base_path, endpoint);
        Ok(Self {
            host: host.to_owned(),
            port,
            host_header: authority.to_owned(),
            path,
        })
    }
}

fn parse_authority(authority: &str) -> Result<(&str, u16), ChatError> {
    if let Some(rest) = authority.strip_prefix('[') {
        let end = rest
            .find(']')
            .ok_or_else(|| provider_error("Base URL has an unclosed IPv6 host."))?;
        let host = &rest[..end];
        let after = &rest[end + 1..];
        let port = if after.is_empty() {
            80
        } else if let Some(port_text) = after.strip_prefix(':') {
            port_text
                .parse::<u16>()
                .map_err(|_| provider_error("Base URL contains an invalid port."))?
        } else {
            return Err(provider_error("Base URL contains an invalid host/port."));
        };
        Ok((host, port))
    } else {
        match authority.rsplit_once(':') {
            Some((host, port_text)) => {
                let port = port_text
                    .parse::<u16>()
                    .map_err(|_| provider_error("Base URL contains an invalid port."))?;
                Ok((host, port))
            }
            None => Ok((authority, 80)),
        }
    }
}

fn resolve_endpoint_path(base_path: &str, endpoint: Endpoint) -> String {
    match endpoint {
        Endpoint::ChatCompletions => {
            if base_path.is_empty() {
                "/v1/chat/completions".to_owned()
            } else if base_path.ends_with("/v1/chat/completions")
                || base_path.ends_with("/chat/completions")
            {
                base_path.to_owned()
            } else if base_path.ends_with("/v1") {
                format!("{}/chat/completions", base_path)
            } else if let Some(prefix) = base_path.strip_suffix("/models") {
                format!("{}/chat/completions", prefix)
            } else {
                format!("{}/v1/chat/completions", base_path)
            }
        }
        Endpoint::Models => {
            if base_path.is_empty() {
                "/v1/models".to_owned()
            } else if base_path.ends_with("/v1/models") || base_path.ends_with("/models") {
                base_path.to_owned()
            } else if let Some(prefix) = base_path.strip_suffix("/chat/completions") {
                format!("{}/models", prefix)
            } else if base_path.ends_with("/v1") {
                format!("{}/models", base_path)
            } else {
                format!("{}/v1/models", base_path)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct ResponseHead {
    status: u16,
    content_length: Option<usize>,
    chunked: bool,
}

fn read_http_response(stream: &mut TcpStream, provider_name: &str) -> Result<String, ChatError> {
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut header_end = None;
    let mut head = None;
    loop {
        if header_end.is_none() {
            if let Some(position) = find_bytes(&bytes, b"\r\n\r\n") {
                let end = position + 4;
                let parsed = parse_response_head(&bytes[..end], provider_name)?;
                header_end = Some(end);
                head = Some(parsed);
            }
        }
        if let (Some(end), Some(head)) = (header_end, head) {
            if head.chunked {
                if decode_chunked(&bytes[end..], provider_name).is_ok() {
                    break;
                }
            } else if let Some(length) = head.content_length {
                if bytes.len().saturating_sub(end) >= length {
                    break;
                }
            }
        }
        if bytes.len() > MAX_RESPONSE_BYTES {
            return Err(provider_error(format!(
                "{} response was too large",
                provider_name
            )));
        }
        let count = stream.read(&mut chunk).map_err(|error| match error.kind() {
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => provider_error(format!(
                "{} read timed out. Check that the server is running and try again.",
                provider_name
            )),
            _ => provider_error(format!("{} read failed: {}", provider_name, error)),
        })?;
        if count == 0 {
            break;
        }
        bytes.extend_from_slice(&chunk[..count]);
    }

    let end = header_end.ok_or_else(|| {
        provider_error(format!(
            "{} returned an incomplete HTTP response",
            provider_name
        ))
    })?;
    let head = head.ok_or_else(|| {
        provider_error(format!(
            "{} returned an incomplete HTTP response",
            provider_name
        ))
    })?;
    let mut body = bytes[end..].to_vec();
    if !head.chunked {
        if let Some(length) = head.content_length {
            if body.len() < length {
                return Err(provider_error(format!(
                    "{} returned a truncated response",
                    provider_name
                )));
            }
            body.truncate(length);
        }
    }
    let body = if head.chunked {
        decode_chunked(&body, provider_name)?
    } else {
        body
    };
    if head.status < 200 || head.status >= 300 {
        let detail = String::from_utf8_lossy(&body);
        let detail = detail.trim();
        if detail.is_empty() {
            return Err(provider_error(format!(
                "{} returned HTTP {}",
                provider_name, head.status
            )));
        }
        return Err(provider_error(format!(
            "{} returned HTTP {}: {}",
            provider_name, head.status, detail
        )));
    }
    String::from_utf8(body).map_err(|_| {
        provider_error(format!("{} response was not UTF-8", provider_name))
    })
}

fn parse_response_head(bytes: &[u8], provider_name: &str) -> Result<ResponseHead, ChatError> {
    let text = std::str::from_utf8(bytes).map_err(|_| {
        provider_error(format!("{} returned non-UTF-8 HTTP headers", provider_name))
    })?;
    let mut lines = text.split("\r\n");
    let status_line = lines.next().unwrap_or_default();
    let mut parts = status_line.split_whitespace();
    let _version = parts.next();
    let status = parts
        .next()
        .and_then(|value| value.parse::<u16>().ok())
        .ok_or_else(|| {
            provider_error(format!("{} returned a malformed HTTP status", provider_name))
        })?;
    let mut content_length = None;
    let mut chunked = false;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = Some(value.trim().parse::<usize>().map_err(|_| {
                    provider_error(format!(
                        "{} returned an invalid Content-Length",
                        provider_name
                    ))
                })?);
            }
            if name.trim().eq_ignore_ascii_case("transfer-encoding")
                && value.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
        }
    }
    Ok(ResponseHead {
        status,
        content_length,
        chunked,
    })
}

fn decode_chunked(input: &[u8], provider_name: &str) -> Result<Vec<u8>, ChatError> {
    let mut output = Vec::new();
    let mut position = 0;
    loop {
        let line_end = find_bytes(&input[position..], b"\r\n").ok_or_else(|| {
            provider_error(format!(
                "{} returned an incomplete chunked response",
                provider_name
            ))
        })?;
        let line = std::str::from_utf8(&input[position..position + line_end]).map_err(|_| {
            provider_error(format!("{} returned invalid chunk headers", provider_name))
        })?;
        let size_text = line.split(';').next().unwrap_or_default().trim();
        let size = usize::from_str_radix(size_text, 16).map_err(|_| {
            provider_error(format!("{} returned an invalid chunk size", provider_name))
        })?;
        position += line_end + 2;
        if size == 0 {
            return Ok(output);
        }
        let data_end = position.checked_add(size).ok_or_else(|| {
            provider_error(format!("{} chunk size was too large", provider_name))
        })?;
        let chunk_end = data_end.checked_add(2).ok_or_else(|| {
            provider_error(format!("{} chunk size was too large", provider_name))
        })?;
        if chunk_end > input.len() {
            return Err(provider_error(format!(
                "{} returned an incomplete chunk",
                provider_name
            )));
        }
        output.extend_from_slice(&input[position..data_end]);
        if &input[data_end..chunk_end] != b"\r\n" {
            return Err(provider_error(format!(
                "{} returned malformed chunk data",
                provider_name
            )));
        }
        position = chunk_end;
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn provider_error(message: impl Into<String>) -> ChatError {
    ChatError::Provider(message.into())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResponseContentType {
    Json,
    EventStream,
    Other,
}

struct StreamHead {
    response: ResponseHead,
    content_type: ResponseContentType,
}

fn parse_stream_head(bytes: &[u8], provider_name: &str) -> Result<StreamHead, ChatError> {
    let response = parse_response_head(bytes, provider_name)?;
    let text = std::str::from_utf8(bytes).map_err(|_| {
        provider_error(format!("{} returned non-UTF-8 HTTP headers", provider_name))
    })?;
    let mut content_type = ResponseContentType::Other;
    for line in text.split("\r\n").skip(1) {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-type") {
                let value = value.trim().to_ascii_lowercase();
                content_type = if value.starts_with("application/json") {
                    ResponseContentType::Json
                } else if value.starts_with("text/event-stream") {
                    ResponseContentType::EventStream
                } else {
                    ResponseContentType::Other
                };
            }
        }
    }
    Ok(StreamHead {
        response,
        content_type,
    })
}

#[derive(Debug)]
enum StreamError {
    Cancelled,
    Failed(ChatError),
}

impl From<ChatError> for StreamError {
    fn from(error: ChatError) -> Self {
        Self::Failed(error)
    }
}

fn stream_read_timeout(timeout: Duration) -> Duration {
    timeout
        .min(Duration::from_millis(100))
        .max(Duration::from_millis(1))
}

/// Raw socket buffer with a total deadline and cooperative cancellation.
struct StreamingReader<'a> {
    stream: &'a mut TcpStream,
    buffer: Vec<u8>,
    eof: bool,
    provider_name: String,
    timeout: Duration,
    started: Instant,
    cancel: Arc<AtomicBool>,
}

impl<'a> StreamingReader<'a> {
    fn new(
        stream: &'a mut TcpStream,
        provider_name: &str,
        timeout: Duration,
        started: Instant,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        Self {
            stream,
            buffer: Vec::new(),
            eof: false,
            provider_name: provider_name.to_owned(),
            timeout,
            started,
            cancel,
        }
    }

    fn check_cancel(&self) -> Result<(), StreamError> {
        if self.cancel.load(Ordering::Relaxed) {
            Err(StreamError::Cancelled)
        } else {
            Ok(())
        }
    }

    fn read_more(&mut self) -> Result<usize, StreamError> {
        loop {
            self.check_cancel()?;
            if self.started.elapsed() >= self.timeout {
                return Err(StreamError::Failed(provider_error(format!(
                    "{} read timed out. Check that the server is running and try again.",
                    self.provider_name
                ))));
            }
            let mut chunk = [0u8; 4096];
            match self.stream.read(&mut chunk) {
                Ok(0) => {
                    self.eof = true;
                    return Ok(0);
                }
                Ok(count) => {
                    self.buffer.extend_from_slice(&chunk[..count]);
                    return Ok(count);
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    continue;
                }
                Err(error) => {
                    return Err(StreamError::Failed(provider_error(format!(
                        "{} read failed: {}",
                        self.provider_name, error
                    ))));
                }
            }
        }
    }

    fn read_until(&mut self, delimiter: &[u8], max_bytes: usize) -> Result<Vec<u8>, StreamError> {
        loop {
            self.check_cancel()?;
            if let Some(position) = find_bytes(&self.buffer, delimiter) {
                let end = position + delimiter.len();
                if end > max_bytes {
                    return Err(StreamError::Failed(provider_error(format!(
                        "{} HTTP headers were too large",
                        self.provider_name
                    ))));
                }
                return Ok(self.buffer.drain(..end).collect());
            }
            if self.buffer.len() > max_bytes {
                return Err(StreamError::Failed(provider_error(format!(
                    "{} HTTP headers were too large",
                    self.provider_name
                ))));
            }
            if self.eof {
                return Err(StreamError::Failed(provider_error(format!(
                    "{} returned an incomplete HTTP response",
                    self.provider_name
                ))));
            }
            self.read_more()?;
        }
    }

    fn read_crlf_line(&mut self) -> Result<Vec<u8>, StreamError> {
        loop {
            self.check_cancel()?;
            if let Some(position) = self.buffer.iter().position(|byte| *byte == b'\n') {
                if position == 0 || self.buffer[position - 1] != b'\r' {
                    return Err(StreamError::Failed(provider_error(format!(
                        "{} returned a malformed chunk header",
                        self.provider_name
                    ))));
                }
                let line = self.buffer[..position - 1].to_vec();
                self.buffer.drain(..=position);
                return Ok(line);
            }
            if self.eof {
                return Err(StreamError::Failed(provider_error(format!(
                    "{} returned an incomplete chunked response",
                    self.provider_name
                ))));
            }
            self.read_more()?;
        }
    }

    fn read_exact_raw(&mut self, length: usize) -> Result<Vec<u8>, StreamError> {
        while self.buffer.len() < length {
            self.check_cancel()?;
            if self.eof {
                return Err(StreamError::Failed(provider_error(format!(
                    "{} returned a truncated chunked response",
                    self.provider_name
                ))));
            }
            self.read_more()?;
        }
        Ok(self.buffer.drain(..length).collect())
    }

    fn take_buffered(&mut self, maximum: usize) -> Vec<u8> {
        let count = maximum.min(self.buffer.len());
        self.buffer.drain(..count).collect()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChunkState {
    Size,
    Data,
    Terminator,
    Done,
}

/// Converts HTTP framing to a byte stream without splitting UTF-8 at chunk edges.
struct DecodedBodyReader<'a> {
    raw: StreamingReader<'a>,
    head: ResponseHead,
    decoded: Vec<u8>,
    finished: bool,
    chunk_state: ChunkState,
    chunk_remaining: usize,
    raw_remaining: Option<usize>,
    received: usize,
}

impl<'a> DecodedBodyReader<'a> {
    fn new(raw: StreamingReader<'a>, head: ResponseHead) -> Self {
        let raw_remaining = if head.chunked {
            None
        } else {
            head.content_length
        };
        let finished = matches!(raw_remaining, Some(0));
        Self {
            raw,
            head,
            decoded: Vec::new(),
            finished,
            chunk_state: ChunkState::Size,
            chunk_remaining: 0,
            raw_remaining,
            received: 0,
        }
    }

    fn append_decoded(&mut self, bytes: &[u8]) -> Result<(), StreamError> {
        self.received = self.received.saturating_add(bytes.len());
        if self.received > MAX_RESPONSE_BYTES {
            return Err(StreamError::Failed(provider_error(format!(
                "{} response was too large",
                self.raw.provider_name
            ))));
        }
        self.decoded.extend_from_slice(bytes);
        Ok(())
    }

    fn fill(&mut self) -> Result<bool, StreamError> {
        self.raw.check_cancel()?;
        if self.finished {
            return Ok(false);
        }
        if self.head.chunked {
            self.fill_chunked()
        } else {
            self.fill_raw()
        }
    }

    fn fill_raw(&mut self) -> Result<bool, StreamError> {
        loop {
            if self.finished {
                return Ok(false);
            }
            if let Some(remaining) = self.raw_remaining {
                if remaining > MAX_RESPONSE_BYTES {
                    return Err(StreamError::Failed(provider_error(format!(
                        "{} response was too large",
                        self.raw.provider_name
                    ))));
                }
                if remaining == 0 {
                    self.finished = true;
                    return Ok(false);
                }
            }
            if !self.raw.buffer.is_empty() {
                let count = self
                    .raw_remaining
                    .map(|remaining| remaining.min(self.raw.buffer.len()))
                    .unwrap_or(self.raw.buffer.len());
                let bytes = self.raw.take_buffered(count);
                if let Some(remaining) = self.raw_remaining.as_mut() {
                    *remaining = remaining.saturating_sub(count);
                    if *remaining == 0 {
                        self.finished = true;
                    }
                }
                self.append_decoded(&bytes)?;
                return Ok(true);
            }
            if self.raw.eof {
                if self.raw_remaining.unwrap_or(0) > 0 {
                    return Err(StreamError::Failed(provider_error(format!(
                        "{} returned a truncated response",
                        self.raw.provider_name
                    ))));
                }
                self.finished = true;
                return Ok(false);
            }
            self.raw.read_more()?;
        }
    }

    fn fill_chunked(&mut self) -> Result<bool, StreamError> {
        loop {
            match self.chunk_state {
                ChunkState::Size => {
                    let line = self.raw.read_crlf_line()?;
                    let line = std::str::from_utf8(&line).map_err(|_| {
                        StreamError::Failed(provider_error(format!(
                            "{} returned invalid chunk headers",
                            self.raw.provider_name
                        )))
                    })?;
                    let size_text = line.split(';').next().unwrap_or_default().trim();
                    let size = usize::from_str_radix(size_text, 16).map_err(|_| {
                        StreamError::Failed(provider_error(format!(
                            "{} returned an invalid chunk size",
                            self.raw.provider_name
                        )))
                    })?;
                    if size > MAX_RESPONSE_BYTES {
                        return Err(StreamError::Failed(provider_error(format!(
                            "{} chunk was too large",
                            self.raw.provider_name
                        ))));
                    }
                    if size == 0 {
                        self.chunk_state = ChunkState::Done;
                        self.finished = true;
                        return Ok(false);
                    }
                    self.chunk_remaining = size;
                    self.chunk_state = ChunkState::Data;
                }
                ChunkState::Data => {
                    if self.chunk_remaining == 0 {
                        self.chunk_state = ChunkState::Terminator;
                        continue;
                    }
                    if self.raw.buffer.is_empty() {
                        if self.raw.eof {
                            return Err(StreamError::Failed(provider_error(format!(
                                "{} returned an incomplete chunk",
                                self.raw.provider_name
                            ))));
                        }
                        self.raw.read_more()?;
                        continue;
                    }
                    let count = self.chunk_remaining.min(self.raw.buffer.len());
                    let bytes = self.raw.take_buffered(count);
                    self.chunk_remaining -= count;
                    self.append_decoded(&bytes)?;
                    if self.chunk_remaining == 0 {
                        self.chunk_state = ChunkState::Terminator;
                    }
                    return Ok(true);
                }
                ChunkState::Terminator => {
                    let terminator = self.raw.read_exact_raw(2)?;
                    if terminator != b"\r\n" {
                        return Err(StreamError::Failed(provider_error(format!(
                            "{} returned malformed chunk data",
                            self.raw.provider_name
                        ))));
                    }
                    self.chunk_state = ChunkState::Size;
                }
                ChunkState::Done => {
                    self.finished = true;
                    return Ok(false);
                }
            }
        }
    }

    fn read_line(&mut self) -> Result<Option<Vec<u8>>, StreamError> {
        loop {
            self.raw.check_cancel()?;
            if let Some(position) = self.decoded.iter().position(|byte| *byte == b'\n') {
                let mut line: Vec<u8> = self.decoded.drain(..=position).collect();
                line.pop();
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
                return Ok(Some(line));
            }
            if self.finished {
                if self.decoded.is_empty() {
                    return Ok(None);
                }
                return Ok(Some(std::mem::take(&mut self.decoded)));
            }
            self.fill()?;
        }
    }

    fn read_to_end(&mut self) -> Result<Vec<u8>, StreamError> {
        while !self.finished {
            self.fill()?;
        }
        Ok(std::mem::take(&mut self.decoded))
    }
}

fn http_status_error(provider_name: &str, head: ResponseHead, body: &[u8]) -> ChatError {
    let detail = String::from_utf8_lossy(body);
    let detail = detail.trim();
    let mut snippet: String = detail.chars().take(240).collect();
    if detail.chars().count() > 240 {
        snippet.push('…');
    }
    if snippet.is_empty() {
        provider_error(format!("{} returned HTTP {}", provider_name, head.status))
    } else {
        provider_error(format!(
            "{} returned HTTP {}: {}",
            provider_name, head.status, snippet
        ))
    }
}

const OPENING_THINK_TAGS: &[&str] = &[
    "<think>",
    "<|think|>",
    "<|channel|>thought",
    "<|channel>thought",
    "<|channel|>analysis",
    "<|channel>analysis",
    "<|channel|>reasoning",
    "<|channel>reasoning",
];
const TAG_THINK_CLOSE: &[&str] = &["</think>"];
const MARKER_THINK_CLOSE: &[&str] = &["<|end|>", "<|end>", "<|end_of_text|>"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum ThoughtKind {
    Tag,
    Marker,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SanitizeMode {
    Visible,
    Thinking(ThoughtKind),
}

/// Stateful filter that holds only tag-prefix suffixes between deltas.
pub struct StreamingSanitizer {
    thinking_enabled: bool,
    mode: SanitizeMode,
    buffer: String,
}

impl StreamingSanitizer {
    pub fn new(thinking_enabled: bool) -> Self {
        Self {
            thinking_enabled,
            mode: SanitizeMode::Visible,
            buffer: String::new(),
        }
    }

    /// Return visible text from one delta. Empty output means more context is needed.
    pub fn push(&mut self, chunk: &str) -> String {
        if self.thinking_enabled {
            return chunk.to_owned();
        }
        self.buffer.push_str(chunk);
        let mut output = String::new();
        loop {
            match self.mode {
                SanitizeMode::Visible => {
                    if let Some((start, tag_length, kind)) = find_opening_tag(&self.buffer) {
                        output.push_str(&self.buffer[..start]);
                        self.buffer.drain(..start + tag_length);
                        self.mode = SanitizeMode::Thinking(kind);
                        continue;
                    }
                    let hold = ambiguous_suffix_len(&self.buffer, OPENING_THINK_TAGS);
                    let emit = self.buffer.len() - hold;
                    output.push_str(&self.buffer[..emit]);
                    self.buffer.drain(..emit);
                    break;
                }
                SanitizeMode::Thinking(kind) => {
                    if let Some((start, tag_length)) = find_closing_tag(&self.buffer, kind) {
                        self.buffer.drain(..start + tag_length);
                        self.mode = SanitizeMode::Visible;
                        continue;
                    }
                    let hold = ambiguous_suffix_len(&self.buffer, closing_tags(kind));
                    let discard = self.buffer.len() - hold;
                    self.buffer.drain(..discard);
                    break;
                }
            }
        }
        output
    }

    /// Flush a normal non-tag tail; an unclosed thought block stays hidden.
    pub fn finish(mut self) -> String {
        if self.thinking_enabled {
            return String::new();
        }
        match self.mode {
            SanitizeMode::Visible => std::mem::take(&mut self.buffer),
            SanitizeMode::Thinking(_) => String::new(),
        }
    }
}

fn opening_kind(tag: &str) -> ThoughtKind {
    if tag == "<think>" {
        ThoughtKind::Tag
    } else {
        ThoughtKind::Marker
    }
}

fn closing_tags(kind: ThoughtKind) -> &'static [&'static str] {
    match kind {
        ThoughtKind::Tag => TAG_THINK_CLOSE,
        ThoughtKind::Marker => MARKER_THINK_CLOSE,
    }
}

fn find_opening_tag(input: &str) -> Option<(usize, usize, ThoughtKind)> {
    let lower = input.to_ascii_lowercase();
    let mut best: Option<(usize, usize, ThoughtKind)> = None;
    for tag in OPENING_THINK_TAGS {
        if let Some(position) = lower.find(tag) {
            if best
                .map(|(best_position, _, _)| position < best_position)
                .unwrap_or(true)
            {
                best = Some((position, tag.len(), opening_kind(tag)));
            }
        }
    }
    best
}

fn find_closing_tag(input: &str, kind: ThoughtKind) -> Option<(usize, usize)> {
    let lower = input.to_ascii_lowercase();
    let mut best: Option<(usize, usize)> = None;
    for tag in closing_tags(kind) {
        if let Some(position) = lower.find(tag) {
            if best
                .map(|(best_position, _)| position < best_position)
                .unwrap_or(true)
            {
                best = Some((position, tag.len()));
            }
        }
    }
    best
}

fn ambiguous_suffix_len(input: &str, tags: &[&str]) -> usize {
    let max_tag_length = tags.iter().map(|tag| tag.len()).max().unwrap_or(0);
    let max_length = input.len().min(max_tag_length.saturating_sub(1));
    for length in (1..=max_length).rev() {
        let start = input.len() - length;
        if !input.is_char_boundary(start) {
            continue;
        }
        let suffix = &input[start..];
        if tags.iter().any(|tag| {
            tag.len() >= length
                && tag.as_bytes()[..length].eq_ignore_ascii_case(suffix.as_bytes())
        }) {
            return length;
        }
    }
    0
}

enum StreamEvent {
    Delta(Option<String>),
    Error(String),
}

fn parse_stream_event(data: &str, provider_name: &str) -> Result<StreamEvent, ChatError> {
    let mut parser = JsonParser::new(data);
    parser.skip_whitespace();
    let event = parser.parse_stream_event_object().map_err(|error| {
        provider_error(format!("{} streaming event: {}", provider_name, error))
    })?;
    parser.finish().map_err(|error| {
        provider_error(format!("{} streaming event: {}", provider_name, error))
    })?;
    Ok(event)
}

impl<'a> JsonParser<'a> {
    fn parse_stream_event_object(&mut self) -> Result<StreamEvent, String> {
        self.expect(b'{')?;
        self.skip_whitespace();
        let mut delta = None;
        let mut error = None;
        if !self.consume(b'}') {
            loop {
                self.skip_whitespace();
                let key = self.parse_string()?;
                self.skip_whitespace();
                self.expect(b':')?;
                self.skip_whitespace();
                match key.as_str() {
                    "choices" if delta.is_none() && error.is_none() => {
                        delta = self.parse_delta_choices()?;
                    }
                    "error" => {
                        error = Some(self.parse_error_value()?);
                    }
                    _ => self.skip_value()?,
                }
                self.skip_whitespace();
                if self.consume(b',') {
                    continue;
                }
                self.expect(b'}')?;
                break;
            }
        }
        if let Some(error) = error {
            return Ok(StreamEvent::Error(error));
        }
        Ok(StreamEvent::Delta(delta))
    }

    fn parse_delta_choices(&mut self) -> Result<Option<String>, String> {
        self.expect(b'[')?;
        self.skip_whitespace();
        let mut content = None;
        let mut choice_index = 0usize;
        if self.consume(b']') {
            return Ok(content);
        }
        loop {
            self.skip_whitespace();
            let choice = self.parse_delta_choice()?;
            if choice_index == 0 && content.is_none() {
                content = choice;
            }
            choice_index += 1;
            self.skip_whitespace();
            if self.consume(b',') {
                continue;
            }
            self.expect(b']')?;
            break;
        }
        Ok(content)
    }

    fn parse_delta_choice(&mut self) -> Result<Option<String>, String> {
        self.expect(b'{')?;
        self.skip_whitespace();
        let mut content = None;
        if !self.consume(b'}') {
            loop {
                self.skip_whitespace();
                let key = self.parse_string()?;
                self.skip_whitespace();
                self.expect(b':')?;
                self.skip_whitespace();
                if key == "delta" {
                    content = self.parse_delta_object()?;
                } else {
                    self.skip_value()?;
                }
                self.skip_whitespace();
                if self.consume(b',') {
                    continue;
                }
                self.expect(b'}')?;
                break;
            }
        }
        Ok(content)
    }

    fn parse_delta_object(&mut self) -> Result<Option<String>, String> {
        self.expect(b'{')?;
        self.skip_whitespace();
        let mut content = None;
        if !self.consume(b'}') {
            loop {
                self.skip_whitespace();
                let key = self.parse_string()?;
                self.skip_whitespace();
                self.expect(b':')?;
                self.skip_whitespace();
                if key == "content" {
                    if self.peek() == Some(b'n') {
                        self.consume_literal(b"null")?;
                        content = None;
                    } else if self.peek() == Some(b'"') {
                        content = Some(self.parse_string()?);
                    } else {
                        self.skip_value()?;
                        content = None;
                    }
                } else {
                    self.skip_value()?;
                }
                self.skip_whitespace();
                if self.consume(b',') {
                    continue;
                }
                self.expect(b'}')?;
                break;
            }
        }
        Ok(content)
    }

    fn parse_error_value(&mut self) -> Result<String, String> {
        if self.peek() == Some(b'"') {
            return self.parse_string();
        }
        if self.peek() == Some(b'{') {
            self.expect(b'{')?;
            self.skip_whitespace();
            let mut message = None;
            if !self.consume(b'}') {
                loop {
                    self.skip_whitespace();
                    let key = self.parse_string()?;
                    self.skip_whitespace();
                    self.expect(b':')?;
                    self.skip_whitespace();
                    if key == "message" && self.peek() == Some(b'"') {
                        message = Some(self.parse_string()?);
                    } else {
                        self.skip_value()?;
                    }
                    self.skip_whitespace();
                    if self.consume(b',') {
                        continue;
                    }
                    self.expect(b'}')?;
                    break;
                }
            }
            return Ok(message.unwrap_or_else(|| "Unknown provider error".to_owned()));
        }
        self.skip_value()?;
        Ok("Provider returned an error".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn request_json_builds_model_and_escapes_content() {
        let messages = vec![Message::user("Hello \"local\"")];
        let json = build_request_json(&messages, Some("test-model"), false);

        assert!(json.contains("\"role\":\"user\""));
        assert!(json.contains("Hello \\\"local\\\""));
        assert!(json.contains("\"model\":\"test-model\""));
        assert!(json.contains("\"stream\":false"));
    }

    #[test]
    fn request_json_omits_model_and_adds_thinking_only_when_enabled() {
        let messages = vec![Message::user("Hello")];
        let without_thinking = build_request_json(&messages, None, false);
        let with_thinking = build_request_json(&messages, None, true);

        assert!(!without_thinking.contains("\"model\""));
        assert!(!without_thinking.contains("\"role\":\"system\""));
        assert!(!with_thinking.contains("\"model\""));
        assert!(with_thinking.contains("\"role\":\"system\""));
        assert!(with_thinking.contains("<|think|>"));
    }

    #[test]
    fn reasoning_effort_json_serialization_matches_contract() {
        let messages = vec![Message::user("Hello")];
        let cases = [
            (ReasoningEffort::Default, None),
            (ReasoningEffort::Low, Some("low")),
            (ReasoningEffort::Medium, Some("medium")),
            (ReasoningEffort::High, Some("high")),
            (ReasoningEffort::ExtraHigh, Some("xhigh")),
            (ReasoningEffort::Max, Some("max")),
        ];
        for (effort, expected) in cases {
            let json = build_request_json_with_reasoning_effort(
                &messages,
                None,
                true,
                effort,
            );
            match expected {
                Some(value) => assert!(json.contains(&format!(
                    "\"reasoning_effort\":\"{value}\""
                ))),
                None => assert!(!json.contains("reasoning_effort")),
            }
        }

        let provider = OpenAiCompatProvider::new("http://localhost:1234/v1", None, false)
            .with_reasoning_effort(ReasoningEffort::Low);
        assert_eq!(provider.effective_reasoning_effort(), ReasoningEffort::Default);
    }

    #[test]
    fn compatibility_status_mapping_covers_all_badges() {
        assert_eq!(
            compatibility_status_for_probe(None),
            CompatibilityStatus::Untested
        );
        assert_eq!(
            compatibility_status_for_probe(Some(Ok(true))),
            CompatibilityStatus::Supported
        );
        assert_eq!(
            compatibility_status_for_probe(Some(Ok(false))),
            CompatibilityStatus::PartialIgnored
        );
        assert_eq!(
            compatibility_status_for_probe(Some(Err("probe failed".to_owned()))),
            CompatibilityStatus::Unsupported
        );
    }

    #[test]
    fn response_parser_extracts_and_unescapes_content() {
        let body = r#"{ "id": "local", "choices": [ { "index": 0, "message": { "role": "assistant", "content": "Hello \u263A\n\"world\"" } } ] }"#;

        assert_eq!(parse_response(body).unwrap(), "Hello ☺\n\"world\"");
    }

    #[test]
    fn models_parser_extracts_ids() {
        let body = r#"{"object":"list","data":[{"id":"qwen2.5-coder","object":"model"},{"id":"llama3.2","owned_by":"local"}]}"#;
        assert_eq!(
            parse_models_response(body).unwrap(),
            vec!["qwen2.5-coder".to_owned(), "llama3.2".to_owned()]
        );
    }

    #[test]
    fn thought_blocks_are_stripped_from_assistant_text() {
        assert_eq!(
            strip_thought_blocks("Hello <think>secret</think> world"),
            "Hello  world"
        );
        assert_eq!(
            strip_thought_blocks("<|channel|>thought<|message|>secret<|end|>Visible"),
            "Visible"
        );
        assert_eq!(
            strip_thought_blocks("<|channel>thought secret<|end|>Visible"),
            "Visible"
        );
        assert_eq!(
            strip_thought_blocks("Hello <|think|>secret<|end|> world"),
            "Hello  world"
        );
    }

    #[test]
    fn history_cleanup_only_changes_assistant_messages() {
        let messages = vec![
            Message {
                role: "assistant".to_owned(),
                content: "<think>secret</think>Visible".to_owned(),
            },
            Message::user("Keep <think>user text</think>"),
        ];

        let prepared = prepare_messages(&messages, false);

        assert_eq!(prepared[0].content, "Visible");
        assert_eq!(prepared[1].content, "Keep <think>user text</think>");
    }

    #[test]
    fn url_resolution_supports_chat_and_models_endpoints() {
        let cases = [
            ("http://localhost:1234", "/v1/chat/completions", "/v1/models"),
            ("http://localhost:1234/v1", "/v1/chat/completions", "/v1/models"),
            ("http://localhost:1234/v1/", "/v1/chat/completions", "/v1/models"),
            (
                "http://localhost:1234/v1/chat/completions",
                "/v1/chat/completions",
                "/v1/models",
            ),
            (
                "http://localhost:8080/proxy/v1",
                "/proxy/v1/chat/completions",
                "/proxy/v1/models",
            ),
            (
                "http://[::1]:11434/v1",
                "/v1/chat/completions",
                "/v1/models",
            ),
        ];
        for (url, expected_chat, expected_models) in cases {
            let chat = HttpUrl::parse(url, Endpoint::ChatCompletions).unwrap();
            let models = HttpUrl::parse(url, Endpoint::Models).unwrap();
            assert_eq!(chat.path, expected_chat, "chat path for {url}");
            assert_eq!(models.path, expected_models, "models path for {url}");
        }
    }

    #[test]
    fn debug_redacts_api_key() {
        let secret = "sk-super-secret-value";
        let config = ConnectionConfig {
            preset: ProviderPreset::Custom,
            base_url: "http://localhost:1234/v1".to_owned(),
            model: "demo".to_owned(),
            api_key: secret.to_owned(),
            thinking: false,
            reasoning_effort: ReasoningEffort::Default,
        };
        let provider = OpenAiCompatProvider::from_config(&config);
        assert!(!format!("{config:?}").contains(secret));
        assert!(!format!("{provider:?}").contains(secret));
        assert!(provider.has_api_key());
    }

    #[test]
    fn list_models_and_chat_send_bearer_token_when_configured() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            let mut captured = Vec::new();
            for response_body in [
                r#"{"object":"list","data":[{"id":"mock-model"}]}"#,
                r#"{"choices":[{"message":{"role":"assistant","content":"hello from mock"}}]}"#,
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap();
                captured.push(String::from_utf8_lossy(&buf[..n]).into_owned());
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    response_body.len(),
                    response_body
                );
                stream.write_all(resp.as_bytes()).unwrap();
            }
            captured
        });

        let mut provider = OpenAiCompatProvider::new(
            format!("http://{}/v1", addr),
            Some("mock-model".to_owned()),
            false,
        )
        .with_provider_name("Custom")
        .with_api_key(Some("secret-token-123".to_owned()))
        .with_timeout(Duration::from_secs(5));

        let models = provider.list_models().unwrap();
        assert_eq!(models, vec!["mock-model".to_owned()]);

        let reply = provider.chat(vec![Message::user("hi")]).unwrap();
        assert_eq!(reply, "hello from mock");

        let captured = server.join().unwrap();
        assert!(captured[0].starts_with("GET /v1/models HTTP/1.1\r\n"));
        assert!(captured[0].contains("Authorization: Bearer secret-token-123\r\n"));
        assert!(captured[1].starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
        assert!(captured[1].contains("Authorization: Bearer secret-token-123\r\n"));
    }

    #[test]
    fn omits_authorization_header_when_api_key_is_blank() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
            let body = r#"{"data":[]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).unwrap();
            req
        });

        let provider = OpenAiCompatProvider::new(format!("http://{}/v1", addr), None, false)
            .with_api_key(Some("   ".to_owned()))
            .with_timeout(Duration::from_secs(5));

        let models = provider.list_models().unwrap();
        assert!(models.is_empty());

        let req = server.join().unwrap();
        assert!(!req.to_ascii_lowercase().contains("authorization:"));
    }

    fn spawn_stream_server(parts: Vec<Vec<u8>>) -> (String, thread::JoinHandle<Vec<u8>>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut buffer = [0u8; 4096];
            let count = stream.read(&mut buffer).unwrap();
            request.extend_from_slice(&buffer[..count]);
            for part in parts {
                if stream.write_all(&part).is_err() {
                    break;
                }
                let _ = stream.flush();
                thread::sleep(Duration::from_millis(2));
            }
            request
        });
        (format!("http://{}/v1", address), server)
    }

    fn byte_parts(bytes: &[u8], size: usize) -> Vec<Vec<u8>> {
        bytes.chunks(size).map(|part| part.to_vec()).collect()
    }

    fn response_with_length(content_type: &str, body: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            content_type,
            body.len(),
            body
        )
        .into_bytes()
    }

    fn chunked_response_parts(content_type: &str, body_parts: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
        let mut parts = vec![format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            content_type
        )
        .into_bytes()];
        for body in body_parts {
            let mut frame = format!("{:X};ext=test\r\n", body.len()).into_bytes();
            frame.extend_from_slice(&body);
            frame.extend_from_slice(b"\r\n");
            parts.push(frame);
        }
        parts.push(b"0\r\n\r\n".to_vec());
        parts
    }

    #[test]
    fn sse_streaming_emits_delta_content_and_stops_at_done() {
        let whitespace_event = parse_stream_event(
            r#"{"choices":[ {"delta":{"content":"first"}}, {"delta":{"content":"ignored"}} ]}"#,
            "Test",
        )
        .unwrap();
        assert!(matches!(
            whitespace_event,
            StreamEvent::Delta(Some(content)) if content == "first"
        ));
        let error_event = parse_stream_event(r#"{"error":{"message":"bad"}}"#, "Test").unwrap();
        assert!(matches!(
            error_event,
            StreamEvent::Error(message) if message == "bad"
        ));

        let body = concat!(
            ": comment\n",
            "event: message\n",
            "data:\n\n",
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        let response = response_with_length("text/event-stream", body);
        let (url, server) = spawn_stream_server(byte_parts(&response, 11));
        let mut provider = OpenAiCompatProvider::new(url, None, false)
            .with_timeout(Duration::from_secs(5));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut chunks = Vec::new();

        let completion = provider
            .chat_stream(
                vec![Message::user("hello")],
                &mut |text| chunks.push(text),
                cancel,
            )
            .unwrap();

        assert!(!completion.cancelled);
        assert_eq!(chunks.concat(), "Hello world");
        let request = server.join().unwrap();
        let request = String::from_utf8_lossy(&request);
        assert!(request.contains("\"stream\":true"));
    }

    #[test]
    fn chunked_sse_preserves_utf8_across_chunk_boundaries() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"A☺B\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        let bytes = body.as_bytes();
        let unicode = body.find('☺').unwrap();
        let body_parts = vec![
            bytes[..10].to_vec(),
            bytes[10..unicode + 1].to_vec(),
            bytes[unicode + 1..unicode + 2].to_vec(),
            bytes[unicode + 2..].to_vec(),
        ];
        let (url, server) = spawn_stream_server(chunked_response_parts(
            "text/event-stream; charset=utf-8",
            body_parts,
        ));
        let mut provider = OpenAiCompatProvider::new(url, None, false)
            .with_timeout(Duration::from_secs(5));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut chunks = Vec::new();

        provider
            .chat_stream(
                vec![Message::user("hello")],
                &mut |text| chunks.push(text),
                cancel,
            )
            .unwrap();

        assert_eq!(chunks.concat(), "A☺B");
        server.join().unwrap();
    }

    #[test]
    fn streaming_sanitizer_filters_split_think_blocks_when_disabled() {
        let chunks = [
            "Hello <th",
            "ink>secret</th",
            "ink> world",
            "<|thin",
            "k|>hidden<|end",
            "|>",
            " tail",
            " <",
        ];
        let mut sanitizer = StreamingSanitizer::new(false);
        let mut output = String::new();
        for chunk in chunks {
            output.push_str(&sanitizer.push(chunk));
        }
        output.push_str(&sanitizer.finish());

        assert_eq!(output, "Hello  world tail <");
    }

    #[test]
    fn streaming_sanitizer_preserves_tags_when_thinking_enabled() {
        let mut sanitizer = StreamingSanitizer::new(true);
        let input = "<think>visible</think><|think|>also visible";
        assert_eq!(sanitizer.push(input), input);
        assert_eq!(sanitizer.finish(), "");
    }

    #[test]
    fn non_sse_json_fallback_emits_one_chunk() {
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"fallback"}}]}"#;
        let response = response_with_length("application/json; charset=utf-8", body);
        let (url, server) = spawn_stream_server(byte_parts(&response, 13));
        let mut provider = OpenAiCompatProvider::new(url, None, false)
            .with_timeout(Duration::from_secs(5));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut chunks = Vec::new();

        provider
            .chat_stream(
                vec![Message::user("hello")],
                &mut |text| chunks.push(text),
                cancel,
            )
            .unwrap();

        assert_eq!(chunks, vec!["fallback".to_owned()]);
        server.join().unwrap();
    }

    #[test]
    fn streaming_cancellation_is_cooperative() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"second\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        let first_event_end = body.find("data: [DONE]").unwrap();
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buffer = [0u8; 4096];
            let _ = stream.read(&mut buffer).unwrap();
            stream
                .write_all(format!("{}{}", header, &body[..first_event_end]).as_bytes())
                .unwrap();
            thread::sleep(Duration::from_millis(250));
            let _ = stream.write_all(body[first_event_end..].as_bytes());
        });
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_thread = {
            let cancel = cancel.clone();
            thread::spawn(move || {
                thread::sleep(Duration::from_millis(50));
                cancel.store(true, Ordering::Relaxed);
            })
        };
        let mut provider = OpenAiCompatProvider::new(format!("http://{}/v1", address), None, false)
            .with_timeout(Duration::from_secs(5));
        let mut chunks = Vec::new();

        let completion = provider
            .chat_stream(
                vec![Message::user("hello")],
                &mut |text| chunks.push(text),
                cancel,
            )
            .unwrap();

        assert!(completion.cancelled);
        cancel_thread.join().unwrap();
        server.join().unwrap();
    }
}
