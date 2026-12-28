//! OpenAI-compatible LM Studio provider implemented with `std` only.

use std::env;
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use crate::core::chat::{ChatError, ChatProvider, Message};

pub const DEFAULT_LM_STUDIO_URL: &str = "http://localhost:1234";
const DEFAULT_SYSTEM_PROMPT: &str = "You are J.A.R.V.I.S., a helpful local assistant.";
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Chat provider for a local LM Studio OpenAI-compatible endpoint.
#[derive(Clone, Debug)]
pub struct LmStudioProvider {
    base_url: String,
    model: Option<String>,
    thinking: bool,
    timeout: Duration,
}

impl LmStudioProvider {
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
            base_url: base_url.trim().to_owned(),
            model,
            thinking,
            timeout: DEFAULT_TIMEOUT,
        }
    }

    /// Read LM Studio configuration from the process environment.
    pub fn from_env() -> Self {
        let base_url = env::var("LM_STUDIO_URL")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_LM_STUDIO_URL.to_owned());
        let model = env::var("LM_STUDIO_MODEL").ok();
        let thinking = env::var("JARVIS_THINKING")
            .map(|value| thinking_flag(&value))
            .unwrap_or(false);
        Self::new(base_url, model, thinking)
    }

    /// Override the connect/read/write timeout, primarily for embedding and tests.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    pub fn thinking(&self) -> bool {
        self.thinking
    }

    fn post(&self, body: &str) -> Result<String, ChatError> {
        let url = HttpUrl::parse(&self.base_url)?;
        let address = format!("{}:{}", url.host, url.port);
        let addresses = address.to_socket_addrs().map_err(|error| {
            provider_error(format!(
                "Could not resolve LM Studio host '{}': {}",
                url.host, error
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
                "Could not connect to LM Studio at {}. Is LM Studio running? ({})",
                self.base_url, detail
            ))
        })?;
        stream
            .set_read_timeout(Some(self.timeout))
            .map_err(|error| lm_io_error("timeout configuration", error))?;
        stream
            .set_write_timeout(Some(self.timeout))
            .map_err(|error| lm_io_error("timeout configuration", error))?;

        let request = format!(
            "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            url.path,
            url.host_header,
            body.len(),
            body
        );
        stream
            .write_all(request.as_bytes())
            .map_err(|error| lm_io_error("write", error))?;
        read_http_response(&mut stream)
    }
}

impl ChatProvider for LmStudioProvider {
    fn chat(&mut self, messages: Vec<Message>) -> Result<String, ChatError> {
        if messages.is_empty() {
            return Err(provider_error("No messages were provided to LM Studio."));
        }
        let request = build_request_json(&messages, self.model.as_deref(), self.thinking);
        let response = self.post(&request)?;
        let content = parse_response(&response)?;
        Ok(strip_thought_blocks(&content))
    }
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

/// Parse the first chat-completion message content from an LM Studio response.
pub fn parse_response(body: &str) -> Result<String, ChatError> {
    let mut parser = JsonParser::new(body);
    let content = parse_response_object(&mut parser)
        .map_err(|error| provider_error(format!("Could not parse LM Studio response: {}", error)))?;
    parser
        .finish()
        .map_err(|error| provider_error(format!("Could not parse LM Studio response: {}", error)))?;
    content.ok_or_else(|| {
        provider_error("LM Studio response did not contain choices[0].message.content")
    })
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

struct HttpUrl {
    host: String,
    port: u16,
    host_header: String,
    path: String,
}

impl HttpUrl {
    fn parse(base_url: &str) -> Result<Self, ChatError> {
        let base_url = base_url.trim();
        let rest = base_url.strip_prefix("http://").ok_or_else(|| {
            provider_error("LM Studio URL must use http://; the std-only client does not support HTTPS")
        })?;
        let (authority, base_path) = match rest.find('/') {
            Some(position) => (&rest[..position], &rest[position..]),
            None => (rest, ""),
        };
        if authority.is_empty() {
            return Err(provider_error("LM Studio URL is missing a host"));
        }
        let (host, port) = match authority.rsplit_once(':') {
            Some((host, port)) => {
                let port = port.parse::<u16>().map_err(|_| {
                    provider_error("LM Studio URL contains an invalid port")
                })?;
                (host, port)
            }
            None => (authority, 80),
        };
        if host.is_empty() {
            return Err(provider_error("LM Studio URL is missing a host"));
        }
        let base_path = base_path.trim_end_matches('/');
        let path = if base_path.is_empty() {
            "/v1/chat/completions".to_owned()
        } else if base_path.ends_with("/v1/chat/completions") {
            base_path.to_owned()
        } else if base_path.ends_with("/v1") {
            format!("{}/chat/completions", base_path)
        } else {
            format!("{}/v1/chat/completions", base_path)
        };
        Ok(Self {
            host: host.to_owned(),
            port,
            host_header: authority.to_owned(),
            path,
        })
    }
}

#[derive(Clone, Copy)]
struct ResponseHead {
    status: u16,
    content_length: Option<usize>,
    chunked: bool,
}

fn read_http_response(stream: &mut TcpStream) -> Result<String, ChatError> {
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut header_end = None;
    let mut head = None;
    loop {
        if header_end.is_none() {
            if let Some(position) = find_bytes(&bytes, b"\r\n\r\n") {
                let end = position + 4;
                let parsed = parse_response_head(&bytes[..end])?;
                header_end = Some(end);
                head = Some(parsed);
            }
        }
        if let (Some(end), Some(head)) = (header_end, head) {
            if head.chunked {
                if decode_chunked(&bytes[end..]).is_ok() {
                    break;
                }
            } else if let Some(length) = head.content_length {
                if bytes.len().saturating_sub(end) >= length {
                    break;
                }
            }
        }
        if bytes.len() > MAX_RESPONSE_BYTES {
            return Err(provider_error("LM Studio response was too large"));
        }
        let count = stream
            .read(&mut chunk)
            .map_err(|error| lm_io_error("read", error))?;
        if count == 0 {
            break;
        }
        bytes.extend_from_slice(&chunk[..count]);
    }

    let end = header_end.ok_or_else(|| {
        provider_error("LM Studio returned an incomplete HTTP response")
    })?;
    let head = head.ok_or_else(|| {
        provider_error("LM Studio returned an incomplete HTTP response")
    })?;
    let mut body = bytes[end..].to_vec();
    if !head.chunked {
        if let Some(length) = head.content_length {
            if body.len() < length {
                return Err(provider_error("LM Studio returned a truncated response"));
            }
            body.truncate(length);
        }
    }
    let body = if head.chunked {
        decode_chunked(&body)?
    } else {
        body
    };
    if head.status < 200 || head.status >= 300 {
        let detail = String::from_utf8_lossy(&body);
        return Err(provider_error(format!(
            "LM Studio returned HTTP {}: {}",
            head.status, detail
        )));
    }
    String::from_utf8(body)
        .map_err(|_| provider_error("LM Studio response was not UTF-8"))
}

fn parse_response_head(bytes: &[u8]) -> Result<ResponseHead, ChatError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| provider_error("LM Studio returned non-UTF-8 HTTP headers"))?;
    let mut lines = text.split("\r\n");
    let status_line = lines.next().unwrap_or_default();
    let mut parts = status_line.split_whitespace();
    let _version = parts.next();
    let status = parts
        .next()
        .and_then(|value| value.parse::<u16>().ok())
        .ok_or_else(|| provider_error("LM Studio returned a malformed HTTP status"))?;
    let mut content_length = None;
    let mut chunked = false;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = Some(value.trim().parse::<usize>().map_err(|_| {
                    provider_error("LM Studio returned an invalid Content-Length")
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

fn decode_chunked(input: &[u8]) -> Result<Vec<u8>, ChatError> {
    let mut output = Vec::new();
    let mut position = 0;
    loop {
        let line_end = find_bytes(&input[position..], b"\r\n").ok_or_else(|| {
            provider_error("LM Studio returned an incomplete chunked response")
        })?;
        let line = std::str::from_utf8(&input[position..position + line_end])
            .map_err(|_| provider_error("LM Studio returned invalid chunk headers"))?;
        let size_text = line.split(';').next().unwrap_or_default().trim();
        let size = usize::from_str_radix(size_text, 16)
            .map_err(|_| provider_error("LM Studio returned an invalid chunk size"))?;
        position += line_end + 2;
        if size == 0 {
            return Ok(output);
        }
        let data_end = position
            .checked_add(size)
            .ok_or_else(|| provider_error("LM Studio chunk size was too large"))?;
        let chunk_end = data_end
            .checked_add(2)
            .ok_or_else(|| provider_error("LM Studio chunk size was too large"))?;
        if chunk_end > input.len() {
            return Err(provider_error("LM Studio returned an incomplete chunk"));
        }
        output.extend_from_slice(&input[position..data_end]);
        if &input[data_end..chunk_end] != b"\r\n" {
            return Err(provider_error("LM Studio returned malformed chunk data"));
        }
        position = chunk_end;
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn lm_io_error(context: &str, error: io::Error) -> ChatError {
    match error.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => provider_error(format!(
            "LM Studio {} timed out. Check that LM Studio is running and try again.",
            context
        )),
        io::ErrorKind::ConnectionRefused => {
            provider_error("Could not connect to LM Studio. Is LM Studio running?")
        }
        _ => provider_error(format!("LM Studio {} failed: {}", context, error)),
    }
}

fn provider_error(message: impl Into<String>) -> ChatError {
    ChatError::Provider(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
