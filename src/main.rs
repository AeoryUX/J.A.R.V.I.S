use std::io;

use jarvis::core::chat::{ChatProvider, ChatService};
use jarvis::providers::lm_studio::{ConnectionConfig, LmStudioProvider};
use jarvis::ui::cli::{run_cli_with_status, EchoProvider};
use jarvis::ui::{desktop, web};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Desktop,
    Web,
    Cli,
}

fn main() -> io::Result<()> {
    let mut mode = None;
    let mut offline = false;
    for argument in std::env::args().skip(1) {
        match argument.as_str() {
            "--gui" => set_mode(&mut mode, Mode::Desktop)?,
            "--web" => set_mode(&mut mode, Mode::Web)?,
            "--cli" => set_mode(&mut mode, Mode::Cli)?,
            "--offline" => offline = true,
            "--lm-studio" => offline = false,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "Unknown argument: {}. Use --gui, --web, --cli, --offline, or --lm-studio.",
                        argument
                    ),
                ));
            }
        }
    }

    // The native desktop is the default; explicit flags retain the other UIs.
    let mode = mode.unwrap_or(Mode::Desktop);
    if offline {
        run_with_provider(
            mode,
            EchoProvider,
            ConnectionConfig::offline(),
            "offline",
            "no network or API key required",
        )
    } else {
        let provider = LmStudioProvider::from_env();
        let config = ConnectionConfig::from_provider(&provider);
        run_with_provider(
            mode,
            provider,
            config,
            "LM Studio",
            "local model provider",
        )
    }
}

fn set_mode(mode: &mut Option<Mode>, requested: Mode) -> io::Result<()> {
    if let Some(current) = *mode {
        if current != requested {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Choose only one of --gui, --web, or --cli.",
            ));
        }
    } else {
        *mode = Some(requested);
    }
    Ok(())
}

fn run_with_provider<P: ChatProvider + Send + 'static>(
    mode: Mode,
    provider: P,
    initial_config: ConnectionConfig,
    status_label: &str,
    status_detail: &str,
) -> io::Result<()> {
    let service = ChatService::new(provider);
    match mode {
        Mode::Desktop => {
            desktop::run_with_config(service, initial_config, status_label, status_detail)
        }
        Mode::Web => web::run(service, status_label, status_detail),
        Mode::Cli => run_terminal(service, status_label, status_detail),
    }
}

fn run_terminal<P: ChatProvider>(
    mut service: ChatService<P>,
    status_label: &str,
    status_detail: &str,
) -> io::Result<()> {
    let stdin = io::stdin();
    let input = stdin.lock();
    let output = io::stdout();

    run_cli_with_status(
        &mut service,
        input,
        output,
        status_label,
        status_detail,
    )
}
