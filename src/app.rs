//! Shared launch setup for the console and desktop binaries.

use std::io;

use crate::core::chat::{ChatProvider, ChatService};
use crate::providers::lm_studio::{ConnectionConfig, LmStudioProvider};
use crate::ui::cli::{run_cli_with_status, EchoProvider};
use crate::ui::{desktop, web};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Desktop,
    Web,
    Cli,
}

/// Launch the selected interface with the offline or LM Studio provider.
pub fn run(mode: Mode, offline: bool) -> io::Result<()> {
    if offline {
        dispatch(
            mode,
            ChatService::new(EchoProvider),
            ConnectionConfig::offline(),
            "offline",
            "no network or API key required",
        )
    } else {
        let provider = LmStudioProvider::from_env();
        let initial_config = ConnectionConfig::from_provider(&provider);
        dispatch(
            mode,
            ChatService::new(provider),
            initial_config,
            "LM Studio",
            "local model provider",
        )
    }
}

/// Launch the native desktop interface with either provider mode.
pub fn run_desktop(offline: bool) -> io::Result<()> {
    run(Mode::Desktop, offline)
}

fn dispatch<P: ChatProvider + Send + 'static>(
    mode: Mode,
    service: ChatService<P>,
    initial_config: ConnectionConfig,
    status_label: &str,
    status_detail: &str,
) -> io::Result<()> {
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
