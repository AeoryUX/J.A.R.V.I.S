//! Generalized OpenAI-compatible HTTP chat provider implemented with `std` only.
//!
//! Supports LM Studio, Ollama, and any local or HTTP OpenAI-compatible server
//! exposing `/v1/chat/completions` and `/v1/models`.

use std::env;
use std::fmt;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::net::ToSocketAddrs;
use std::time::Duration;

use crate::core::chat::{ChatError, ChatProvider, Message};

pub const DEFAULT_LM_STUDIO_URL: &str = "http://localhost:1234";
pub const DEFAULT_LM_STUDIO_BASE_URL: &str = "http://localhost:1234/v1";
pub const DEFAULT_OLLAMA_BASE_URL: &str = "http://localhost:11434/v1";
const DEFAULT_SYSTEM_PROMPT: &str = "You are J.A.R.V.I.S., a helpful local assistant.";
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
}

impl ConnectionConfig {
    pub fn lm_studio_default() -> Self {
        Self {
            preset: ProviderPreset::LmStudio,
            base_url: DEFAULT_LM_STUDIO_BASE_URL.to_owned(),
            model: String::new(),
            api_key: String::new(),
            thinking: false,
        }
    }

    pub fn offline() -> Self {
        Self {
            preset: ProviderPreset::OfflineEcho,
            base_url: DEFAULT_LM_STUDIO_BASE_URL.to_owned(),
            model: String::new(),
            api_key: String::new(),
            thinking: false,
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

    /// Hit `GET /v1/models` on the configured endpoint and return listed model IDs.
    pub fn list_models(&self) -> Result<Vec<String>, ChatError> {
        let response = self.send_request("GET", Endpoint::Models, None)?;
        parse_models_response(&response)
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
        let request = build_request_json(&messages, self.model.as_deref(), self.thinking);
        let response = self.send_request("POST", Endpoint::ChatCompletions, Some(&request))?;
        let content = parse_response(&response)?;
        Ok(strip_thought_blocks(&content))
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
    output.push_str("],\"stream\":false");
    if let Some(model) = model.map(str::trim).filter(|value| !value.is_empty()) {
        output.push_str(",\"model\":");
        output.push_str(&json_string(model));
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
    let channel_start = find_channel_thought_start(&lower);
    let (start, is_tag) = match (tag_start, channel_start) {
        (Some(tag), Some(channel)) if tag <= channel => (tag, true),
        (Some(_), Some(channel)) => (channel, false),
        (Some(tag), None) => (tag, true),
        (None, Some(channel)) => (channel, false),
        (None, None) => return None,
    };

    if is_tag {
        let content_start = start + "<think>".len();
        let end = lower[content_start..]
            .find("</think>")
            .map(|position| content_start + position + "</think>".len())
            .unwrap_or(input.len());
        Some((start, end))
    } else {
        let end = find_channel_end(&lower, start + "<|channel".len())
            .unwrap_or(input.len());
        Some((start, end))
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
}
