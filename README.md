# J.A.R.V.I.S.
AI Integrated with human life

A lightweight local assistant shell written in pure Rust with zero external crates. It supports a local LM Studio model through an OpenAI-compatible HTTP endpoint and an offline echo provider for demos and tests.

## Configuration

Set these variables in your shell or operating-system environment; they are not loaded from a `.env` file automatically.

| Variable | Default | Purpose |
| --- | --- | --- |
| `LM_STUDIO_URL` | `http://localhost:1234` | LM Studio base URL. `/v1/chat/completions` is appended automatically. |
| `LM_STUDIO_MODEL` | unset | Optional model ID. When unset, LM Studio uses its currently loaded model. |
| `JARVIS_THINKING` | unset / false | Set to `1`, `true`, `yes`, or `on` to prepend `<|think|>` to the system prompt. |

Previous `<think>...</think>` and channel-thought blocks are removed from assistant responses and assistant history before they are returned or sent back to the model.

## Run the tests

```text
cargo test
```

## Run the LM Studio web UI

Start LM Studio with a model loaded, then run:

```text
cargo run
```

`cargo run -- --lm-studio` explicitly selects the same LM Studio mode. Open <http://127.0.0.1:8080>. The server uses only `std::net::TcpListener` and serves the single-page HTML/CSS/JS interface and the `POST /api/chat` endpoint.

Example PowerShell configuration:

```powershell
$env:LM_STUDIO_URL = "http://localhost:1234"
$env:LM_STUDIO_MODEL = "your-model-id-here" # optional
$env:JARVIS_THINKING = "true"               # optional
cargo run
```

The chat endpoint accepts `{"message":"Hello"}` and returns `{"response":"..."}`. Connection and timeout errors are returned as readable chat errors rather than panics.

## Run the offline web UI

Use the built-in `EchoProvider` without a running LM Studio server:

```text
cargo run -- --offline
```

## Run the terminal UI

LM Studio mode (the default):

```text
cargo run -- --cli
```

Offline echo mode:

```text
cargo run -- --cli --offline
```

You can also explicitly select LM Studio with `cargo run -- --cli --lm-studio`. The terminal interface supports `/help`, `/status`, `/clear`, `exit`, and `quit`.

## Project layout

- `src/core/` — UI-independent configuration and chat orchestration.
- `src/providers/lm_studio.rs` — std-only LM Studio HTTP/JSON provider.
- `src/ui/cli.rs` — terminal presentation and offline echo adapter.
- `src/ui/web.rs` — local web presentation and HTTP endpoint.
- `src/main.rs` — provider and web/CLI mode selection.
