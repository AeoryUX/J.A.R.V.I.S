use std::io;

use jarvis::core::chat::{ChatProvider, ChatService};
use jarvis::providers::lm_studio::LmStudioProvider;
use jarvis::ui::cli::{run_cli_with_status, EchoProvider};
use jarvis::ui::web;

#[derive(Clone, Copy)]
enum Mode {
    Web,
    Cli,
}

fn main() -> io::Result<()> {
    let mut cli = false;
    let mut offline = false;
    for argument in std::env::args().skip(1) {
        match argument.as_str() {
            "--cli" => cli = true,
            "--offline" => offline = true,
            "--lm-studio" => offline = false,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "Unknown argument: {}. Use --cli, --offline, or --lm-studio.",
                        argument
                    ),
                ));
            }
        }
    }

    let mode = if cli { Mode::Cli } else { Mode::Web };
    if offline {
        run_with_provider(
            mode,
            EchoProvider,
            "offline",
            "no network or API key required",
        )
    } else {
        run_with_provider(
            mode,
            LmStudioProvider::from_env(),
            "LM Studio",
            "local model provider",
        )
    }
}

fn run_with_provider<P: ChatProvider>(
    mode: Mode,
    provider: P,
    status_label: &str,
    status_detail: &str,
) -> io::Result<()> {
    let service = ChatService::new(provider);
    match mode {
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
