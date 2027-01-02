# J.A.R.V.I.S.
AI Integrated with human life

A lightweight local assistant shell written in Rust. The core, LM Studio provider, and local web server use only `std`; the native desktop interface uses `eframe` and `egui` 0.38.1. J.A.R.V.I.S. supports a local LM Studio model through an OpenAI-compatible HTTP endpoint and an offline echo provider for demos and tests.

## Configuration

Set these variables in your shell or operating-system environment; they are not loaded from a `.env` file automatically.

| Variable | Default | Purpose |
| --- | --- | --- |
| `LM_STUDIO_URL` | `http://localhost:1234` | LM Studio base URL. `/v1/chat/completions` is appended automatically. |
| `LM_STUDIO_MODEL` | unset | Optional model ID. When unset, LM Studio uses its currently loaded model. |
| `JARVIS_THINKING` | unset / false | Set to `1`, `true`, `yes`, or `on` to prepend `<|think|>` to the system prompt. |
| `JARVIS_MAX_HISTORY_MESSAGES` | `12` | Rolling Assistant history window (shared by the desktop and web UIs). Blank, invalid, or zero values use the default; values above `100` are clamped to `100`. |
| `JARVIS_MAX_CODING_HISTORY_MESSAGES` | `6` | Rolling Coding history window for the desktop UI. Same validation and `100` cap as above. |

Previous `<think>...</think>` and channel-thought blocks are removed from assistant responses and assistant history before they are returned or sent back to the model.

## Run the tests

```text
cargo test
```

## Run the native desktop UI

Start LM Studio with a model loaded, then run either command; the native window is the default when no UI flag is supplied:

```text
cargo run -- --gui
cargo run
```

Use offline echo mode without a running LM Studio server:

```text
cargo run -- --gui --offline
```

The dark desktop interface includes Assistant and Coding tabs, message history, Enter-to-send, Clear, and a provider status indicator. AI requests run on a background thread so the window remains responsive while LM Studio is generating a reply.

## Run the LM Studio web UI

```text
cargo run -- --web --lm-studio
```

Open <http://127.0.0.1:8080>. The server uses only `std::net::TcpListener` and serves the single-page HTML/CSS/JS interface and the `POST /api/chat` endpoint.

Example PowerShell configuration:

```powershell
$env:LM_STUDIO_URL = "http://localhost:1234"
$env:LM_STUDIO_MODEL = "your-model-id-here" # optional
$env:JARVIS_THINKING = "true"               # optional
$env:JARVIS_MAX_HISTORY_MESSAGES = "12"     # optional
cargo run -- --web
```

The chat endpoint accepts `{"message":"Hello"}` and returns `{"response":"..."}`. Connection and timeout errors are returned as readable chat errors rather than panics.

## Run the offline web UI

Use the built-in `EchoProvider` without a running LM Studio server:

```text
cargo run -- --web --offline
```

## Run the terminal UI

LM Studio mode:

```text
cargo run -- --cli --lm-studio
```

Offline echo mode:

```text
cargo run -- --cli --offline
```

The terminal interface supports `/help`, `/status`, `/clear`, `exit`, and `quit`.

## Project layout

- `src/core/` — UI-independent configuration and chat orchestration.
- `src/providers/lm_studio.rs` — std-only LM Studio HTTP/JSON provider.
- `src/ui/desktop.rs` — native eframe/egui desktop presentation and background request worker.
- `src/ui/cli.rs` — terminal presentation and offline echo adapter.
- `src/ui/web.rs` — local web presentation and HTTP endpoint.
- `src/main.rs` — provider and desktop/web/CLI mode selection.
