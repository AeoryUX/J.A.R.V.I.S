//! Lightweight local web UI and HTTP endpoint using only `std`.

use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};

use crate::core::chat::{ChatError, ChatProvider, ChatService, Message};
use crate::core::config;

const HOST: &str = "127.0.0.1";
const PORT: u16 = 8080;
const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024;

struct WebHistory {
    messages: Vec<Message>,
    max_messages: usize,
}

impl Default for WebHistory {
    fn default() -> Self {
        Self::with_limit(config::DEFAULT_MAX_HISTORY_MESSAGES)
    }
}

impl WebHistory {
    fn with_limit(max_messages: usize) -> Self {
        Self {
            messages: Vec::new(),
            max_messages,
        }
    }

    fn request_messages(&self, message: &str) -> Vec<Message> {
        let mut messages = self.messages.clone();
        messages.push(Message::user(message));
        trim_history(&mut messages, self.max_messages);
        messages
    }

    fn record_exchange(&mut self, user: &str, assistant: &str) {
        self.messages.push(Message::user(user));
        self.messages.push(Message::assistant(assistant));
        trim_history(&mut self.messages, self.max_messages);
    }

    fn clear(&mut self) {
        self.messages.clear();
    }
}

fn trim_history(messages: &mut Vec<Message>, limit: usize) {
    if messages.len() > limit {
        messages.drain(..messages.len() - limit);
    }
}

/// Serve the local single-page UI and chat API on 127.0.0.1:8080.
pub fn run<P: ChatProvider>(
    mut service: ChatService<P>,
    status_label: &str,
    status_detail: &str,
) -> io::Result<()> {
    let listener = TcpListener::bind((HOST, PORT))?;
    let html = render_index_html(status_label, status_detail);
    let mut history = WebHistory::with_limit(config::max_history_messages());
    println!("J.A.R.V.I.S. web UI: http://{}:{}", HOST, PORT);
    io::stdout().flush()?;

    for connection in listener.incoming() {
        let mut stream = connection?;
        if let Err(error) = handle_connection(&mut stream, &mut service, &mut history, &html) {
            eprintln!("Request error: {}", error);
        }
    }
    Ok(())
}

struct Request {
    method: String,
    path: String,
    body: String,
}

fn handle_connection<P: ChatProvider>(
    stream: &mut TcpStream,
    service: &mut ChatService<P>,
    history: &mut WebHistory,
    html: &str,
) -> io::Result<()> {
    let request = match read_request(stream) {
        Ok(request) => request,
        Err(error) => {
            let _ = write_response(
                stream,
                "400 Bad Request",
                "text/plain",
                "Bad request\n",
            );
            return Err(error);
        }
    };
    let path = request
        .path
        .split('?')
        .next()
        .unwrap_or(request.path.as_str());

    match (request.method.as_str(), path) {
        ("GET", "/") => write_response(stream, "200 OK", "text/html", html),
        ("POST", "/api/chat") => handle_chat(&request.body, service, history, stream),
        ("POST", "/api/clear") => handle_clear(history, stream),
        (_, "/") | (_, "/api/chat") | (_, "/api/clear") => write_response(
            stream,
            "405 Method Not Allowed",
            "text/plain",
            "Method not allowed\n",
        ),
        _ => write_response(stream, "404 Not Found", "text/plain", "Not found\n"),
    }
}

struct ChatResponse {
    status: &'static str,
    body: String,
}

fn handle_chat<P: ChatProvider>(
    body: &str,
    service: &mut ChatService<P>,
    history: &mut WebHistory,
    stream: &mut TcpStream,
) -> io::Result<()> {
    let response = respond_chat(body, service, history);
    write_response(stream, response.status, "application/json", &response.body)
}

fn respond_chat<P: ChatProvider>(
    body: &str,
    service: &mut ChatService<P>,
    history: &mut WebHistory,
) -> ChatResponse {
    let message = match parse_message(body) {
        Ok(message) => message,
        Err(error) => {
            return ChatResponse {
                status: "400 Bad Request",
                body: format!("{{\"error\":{}}}", json_string(&error)),
            };
        }
    };

    if message.trim().is_empty() {
        return match service.chat(&message) {
            Ok(response) => ChatResponse {
                status: "200 OK",
                body: format!("{{\"response\":{}}}", json_string(&response)),
            },
            Err(error) => chat_error_response(&error),
        };
    }

    match service.chat_with_messages(history.request_messages(&message)) {
        Ok(response) => {
            history.record_exchange(&message, &response);
            ChatResponse {
                status: "200 OK",
                body: format!("{{\"response\":{}}}", json_string(&response)),
            }
        }
        Err(error) => chat_error_response(&error),
    }
}

fn chat_error_response(error: &ChatError) -> ChatResponse {
    let status = match error {
        ChatError::BlankMessage => "400 Bad Request",
        _ => "500 Internal Server Error",
    };
    ChatResponse {
        status,
        body: format!("{{\"error\":{}}}", json_string(&error.to_string())),
    }
}

fn handle_clear(history: &mut WebHistory, stream: &mut TcpStream) -> io::Result<()> {
    history.clear();
    write_response(
        stream,
        "200 OK",
        "application/json",
        "{\"status\":\"cleared\"}",
    )
}

fn read_request(stream: &mut TcpStream) -> io::Result<Request> {
    let mut received = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(position) = find_bytes(&received, b"\r\n\r\n") {
            break position + 4;
        }
        if received.len() >= MAX_HEADER_BYTES {
            return Err(invalid_input("Request headers too large"));
        }
        let count = stream.read(&mut chunk)?;
        if count == 0 {
            return Err(invalid_input("Connection closed before request headers"));
        }
        received.extend_from_slice(&chunk[..count]);
    };
    if header_end > MAX_HEADER_BYTES {
        return Err(invalid_input("Request headers too large"));
    }

    let header_text = std::str::from_utf8(&received[..header_end])
        .map_err(|_| invalid_input("Request headers are not UTF-8"))?;
    let mut lines = header_text.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default();
    let path = parts.next().unwrap_or_default();
    let version = parts.next().unwrap_or_default();
    if method.is_empty() || path.is_empty() || version.is_empty() || parts.next().is_some() {
        return Err(invalid_input("Malformed HTTP request line"));
    }

    let mut content_length = 0usize;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| invalid_input("Invalid Content-Length"))?;
            }
        }
    }
    if content_length > MAX_BODY_BYTES {
        return Err(invalid_input("Request body too large"));
    }

    let mut body = received[header_end..].to_vec();
    while body.len() < content_length {
        let count = stream.read(&mut chunk)?;
        if count == 0 {
            return Err(invalid_input("Connection closed before request body"));
        }
        body.extend_from_slice(&chunk[..count]);
    }
    body.truncate(content_length);
    let body = String::from_utf8(body)
        .map_err(|_| invalid_input("Request body is not UTF-8"))?;

    Ok(Request {
        method: method.to_owned(),
        path: path.to_owned(),
        body,
    })
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn invalid_input(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.to_owned())
}

fn render_index_html(status_label: &str, status_detail: &str) -> String {
    INDEX_HTML
        .replace("__JARVIS_STATUS__", &html_escape(status_label))
        .replace("__JARVIS_PROVIDER_DETAIL__", &html_escape(status_detail))
}

fn html_escape(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '&' => output.push_str("&amp;"),
            '<' => output.push_str("&lt;"),
            '>' => output.push_str("&gt;"),
            '"' => output.push_str("&quot;"),
            '\'' => output.push_str("&#39;"),
            c => output.push(c),
        }
    }
    output
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) -> io::Result<()> {
    let headers = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n",
        status,
        content_type,
        body.len()
    );
    stream.write_all(headers.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

/// Parse the small JSON contract accepted by the local endpoint:
/// `{"message":"text"}`. String escapes and Unicode escapes are supported.
fn parse_message(body: &str) -> Result<String, String> {
    let mut parser = JsonParser::new(body);
    parser.skip_whitespace();
    parser.expect(b'{')?;
    parser.skip_whitespace();

    let mut message = None;
    if !parser.consume(b'}') {
        loop {
            parser.skip_whitespace();
            let key = parser.parse_string()?;
            parser.skip_whitespace();
            parser.expect(b':')?;
            parser.skip_whitespace();
            if key != "message" {
                return Err("Unsupported JSON field".to_owned());
            }
            if message.is_some() {
                return Err("Duplicate message field".to_owned());
            }
            message = Some(parser.parse_string()?);
            parser.skip_whitespace();
            if parser.consume(b',') {
                continue;
            }
            parser.expect(b'}')?;
            break;
        }
    }

    parser.skip_whitespace();
    if parser.position != parser.input.len() {
        return Err("Trailing data after JSON object".to_owned());
    }
    message.ok_or_else(|| "Missing message field".to_owned())
}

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
}

// The complete interface is inline so the server has no asset or crate dependencies.
const INDEX_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>J.A.R.V.I.S. Local</title>
<style>
:root {
  color-scheme: dark;
  --bg: #090e1a;
  --panel: #111a2b;
  --panel-2: #162238;
  --line: #26364f;
  --text: #e7edf7;
  --muted: #91a0b8;
  --accent: #7dd3fc;
  --accent-2: #38bdf8;
  --danger: #fda4af;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  min-height: 100vh;
  background: radial-gradient(circle at top right, #12213a, var(--bg) 48%);
  color: var(--text);
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
button, input { font: inherit; }
button { cursor: pointer; }
.shell { display: grid; grid-template-columns: 250px minmax(0, 1fr); min-height: 100vh; }
.sidebar {
  display: flex;
  flex-direction: column;
  gap: 28px;
  padding: 28px 18px;
  background: rgba(9, 14, 26, .88);
  border-right: 1px solid var(--line);
}
.brand { padding: 0 10px; font-size: 20px; font-weight: 750; letter-spacing: .04em; }
.brand span { display: block; margin-top: 6px; color: var(--muted); font-size: 12px; font-weight: 400; letter-spacing: 0; }
.nav { display: grid; gap: 8px; }
.nav-button {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  padding: 12px 14px;
  color: var(--muted);
  text-align: left;
  background: transparent;
  border: 1px solid transparent;
  border-radius: 10px;
}
.nav-button:hover { color: var(--text); background: var(--panel); }
.nav-button.active { color: var(--text); background: var(--panel-2); border-color: var(--line); }
.nav-button span { color: var(--muted); font-size: 11px; }
.sidebar-footer { margin-top: auto; padding: 0 10px; color: var(--muted); font-size: 12px; }
.main { display: flex; flex-direction: column; min-width: 0; padding: 30px clamp(20px, 5vw, 64px); }
.topbar { display: flex; align-items: center; justify-content: space-between; gap: 16px; margin-bottom: 28px; }
.eyebrow { margin: 0 0 6px; color: var(--accent); font-size: 11px; font-weight: 700; letter-spacing: .14em; }
h1, h2, p { margin-top: 0; }
h1 { margin-bottom: 0; font-size: clamp(24px, 4vw, 34px); }
h2 { margin-bottom: 6px; font-size: 18px; }
.badge { display: inline-flex; align-items: center; gap: 8px; padding: 8px 12px; color: #bbf7d0; background: #12291f; border: 1px solid #245b3c; border-radius: 999px; font-size: 12px; white-space: nowrap; }
.dot { width: 8px; height: 8px; background: #4ade80; border-radius: 50%; box-shadow: 0 0 12px #4ade80; }
.view { width: min(100%, 920px); margin: 0 auto; }
.view[hidden] { display: none; }
.assistant-card, .placeholder { background: rgba(17, 26, 43, .92); border: 1px solid var(--line); border-radius: 16px; box-shadow: 0 20px 60px rgba(0, 0, 0, .22); }
.assistant-card { overflow: hidden; }
.card-header { display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 20px 22px; border-bottom: 1px solid var(--line); }
.card-header p { margin-bottom: 0; color: var(--muted); font-size: 13px; }
button.secondary { padding: 9px 12px; color: var(--muted); background: transparent; border: 1px solid var(--line); border-radius: 8px; }
button.secondary:hover { color: var(--danger); border-color: var(--danger); }
.messages { display: flex; flex-direction: column; gap: 12px; height: min(52vh, 480px); min-height: 260px; overflow-y: auto; padding: 22px; }
.message { max-width: 82%; padding: 12px 14px; border-radius: 12px; line-height: 1.5; white-space: pre-wrap; overflow-wrap: anywhere; }
.message.user { align-self: flex-end; color: #06121d; background: var(--accent); }
.message.assistant { align-self: flex-start; color: var(--text); background: var(--panel-2); border: 1px solid var(--line); }
.composer { padding: 18px 22px 22px; border-top: 1px solid var(--line); }
.composer label { display: block; margin-bottom: 8px; color: var(--muted); font-size: 12px; }
.input-row { display: flex; gap: 10px; }
.input-row input { flex: 1; min-width: 0; padding: 12px 14px; color: var(--text); background: #0b1422; border: 1px solid var(--line); border-radius: 9px; outline: none; }
.input-row input:focus { border-color: var(--accent-2); box-shadow: 0 0 0 3px rgba(56, 189, 248, .15); }
.input-row button { padding: 12px 20px; color: #06121d; font-weight: 700; background: var(--accent); border: 0; border-radius: 9px; }
.input-row button:disabled { cursor: wait; opacity: .65; }
.placeholder { padding: clamp(28px, 7vw, 72px); text-align: center; }
.placeholder h2 { font-size: 28px; }
.placeholder p:last-child { margin-bottom: 0; color: var(--muted); }
@media (max-width: 700px) {
  .shell { grid-template-columns: 1fr; }
  .sidebar { flex-direction: row; align-items: center; gap: 14px; padding: 14px; border-right: 0; border-bottom: 1px solid var(--line); }
  .brand { padding: 0; font-size: 16px; }
  .brand span, .sidebar-footer { display: none; }
  .nav { display: flex; margin-left: auto; }
  .nav-button { width: auto; padding: 9px 10px; }
  .nav-button span { display: none; }
  .main { padding: 22px 14px; }
  .topbar { margin-bottom: 18px; }
  .card-header { align-items: flex-start; padding: 16px; }
  .messages { padding: 16px; }
  .composer { padding: 14px 16px 18px; }
  .input-row { flex-direction: column; }
  .message { max-width: 94%; }
}
</style>
</head>
<body>
<div class="shell">
  <aside class="sidebar">
    <div class="brand">J.A.R.V.I.S.<span>local workspace</span></div>
    <nav class="nav" aria-label="Workspaces">
      <button class="nav-button active" data-view="assistant">Assistant</button>
      <button class="nav-button" data-view="coding">Coding <span>Coming next</span></button>
    </nav>
    <div class="sidebar-footer">Pure Rust / std only</div>
  </aside>
  <main class="main">
    <header class="topbar">
      <div><p class="eyebrow">LOCAL WORKSPACE</p><h1 id="view-title">Assistant</h1></div>
      <span class="badge" id="status-badge"><span class="dot"></span>__JARVIS_STATUS__</span>
    </header>
    <section id="assistant-view" class="view">
      <div class="assistant-card">
        <div class="card-header">
          <div><h2>Chat history</h2><p>__JARVIS_PROVIDER_DETAIL__</p></div>
          <button id="clear-chat" class="secondary" type="button">Clear chat</button>
        </div>
        <div id="messages" class="messages" aria-live="polite">
          <div class="message assistant">Hello! I am ready.</div>
        </div>
        <form id="chat-form" class="composer">
          <label for="message-input">Message</label>
          <div class="input-row">
            <input id="message-input" type="text" autocomplete="off" placeholder="Type a message" required>
            <button id="send-button" type="submit">Send</button>
          </div>
        </form>
      </div>
    </section>
    <section id="coding-view" class="view" hidden>
      <div class="placeholder">
        <p class="eyebrow">CODING WORKSPACE</p>
        <h2>Coming next</h2>
        <p>This workspace is reserved for a future coding assistant.</p>
      </div>
    </section>
  </main>
</div>
<script>
const navButtons = document.querySelectorAll('[data-view]');
const views = {
  assistant: document.getElementById('assistant-view'),
  coding: document.getElementById('coding-view')
};
const titles = { assistant: 'Assistant', coding: 'Coding' };
navButtons.forEach(button => button.addEventListener('click', () => {
  navButtons.forEach(item => item.classList.toggle('active', item === button));
  Object.entries(views).forEach(([name, view]) => { view.hidden = name !== button.dataset.view; });
  document.getElementById('view-title').textContent = titles[button.dataset.view];
}));

const messages = document.getElementById('messages');
const form = document.getElementById('chat-form');
const input = document.getElementById('message-input');
const sendButton = document.getElementById('send-button');

function addMessage(text, role) {
  const item = document.createElement('div');
  item.className = 'message ' + role;
  item.textContent = text;
  messages.appendChild(item);
  messages.scrollTop = messages.scrollHeight;
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text || sendButton.disabled) return;
  addMessage(text, 'user');
  input.value = '';
  sendButton.disabled = true;
  sendButton.textContent = 'Sending...';
  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Request failed');
    addMessage(data.response, 'assistant');
  } catch (error) {
    addMessage(error.message || 'Request failed', 'assistant');
  } finally {
    sendButton.disabled = false;
    sendButton.textContent = 'Send';
    input.focus();
  }
});

document.getElementById('clear-chat').addEventListener('click', async () => {
  try {
    const response = await fetch('/api/clear', { method: 'POST' });
    if (!response.ok) throw new Error('Clear failed');
    messages.replaceChildren();
    input.value = '';
    addMessage('Chat cleared. Ready offline.', 'assistant');
  } catch (error) {
    addMessage(error.message || 'Clear failed', 'assistant');
  }
});
input.focus();
</script>
</body>
</html>
"##;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::cli::EchoProvider;

    #[test]
    fn web_history_passes_prior_turns_with_current_message() {
        let mut history = WebHistory::default();
        assert_eq!(
            history.request_messages("first"),
            vec![Message::user("first")]
        );

        history.record_exchange("first", "reply one");
        assert_eq!(
            history.request_messages("second"),
            vec![
                Message::user("first"),
                Message::assistant("reply one"),
                Message::user("second"),
            ]
        );
    }

    #[test]
    fn web_history_caps_replayed_messages() {
        let mut history = WebHistory::default();
        for index in 0..10 {
            history.record_exchange(&format!("u{index}"), &format!("a{index}"));
        }
        assert_eq!(history.messages.len(), config::DEFAULT_MAX_HISTORY_MESSAGES);

        let request = history.request_messages("latest");
        assert_eq!(request.len(), config::DEFAULT_MAX_HISTORY_MESSAGES);
        assert_eq!(request.last(), Some(&Message::user("latest")));
        assert!(request.contains(&Message::user("u9")));
        assert!(!request.contains(&Message::user("u0")));
    }

    #[test]
    fn web_history_respects_a_configured_limit() {
        let mut history = WebHistory::with_limit(4);
        for index in 0..5 {
            history.record_exchange(&format!("u{index}"), &format!("a{index}"));
        }
        assert_eq!(history.messages.len(), 4);
        assert_eq!(
            history.request_messages("latest"),
            vec![
                Message::assistant("a3"),
                Message::user("u4"),
                Message::assistant("a4"),
                Message::user("latest"),
            ]
        );
    }

    #[test]
    fn web_history_clear_drops_prior_turns() {
        let mut history = WebHistory::default();
        history.record_exchange("old", "reply");
        history.clear();
        assert_eq!(
            history.request_messages("fresh"),
            vec![Message::user("fresh")]
        );
    }

    #[test]
    fn invalid_and_blank_requests_do_not_mutate_history() {
        let mut service = ChatService::new(EchoProvider);
        let mut history = WebHistory::default();
        history.record_exchange("old", "reply");
        let before = history.messages.clone();

        for body in [
            "",
            "{}",
            "{\"message\":\"   \"}",
            "{\"message\":123}",
            "{\"other\":\"value\"}",
            "{\"message\":\"hi\"} trailing",
        ] {
            let response = respond_chat(body, &mut service, &mut history);
            assert_eq!(response.status, "400 Bad Request", "body: {body:?}");
            assert_eq!(history.messages, before, "body: {body:?}");
        }

        let response = respond_chat(
            "{\"message\":\"second\"}",
            &mut service,
            &mut history,
        );
        assert_eq!(response.status, "200 OK");
        assert_eq!(history.messages.len(), before.len() + 2);
        assert!(history.messages.contains(&Message::user("second")));
    }
}
