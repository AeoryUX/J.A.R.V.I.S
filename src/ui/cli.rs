//! Thin terminal presentation for the J.A.R.V.I.S. chat service.

use std::io::{self, BufRead, Write};

use crate::core::chat::{ChatError, ChatProvider, ChatService, Message};

pub const STARTUP_BANNER: &str =
    "J.A.R.V.I.S. starter UI | Status: offline\nType /help for commands; exit or quit to stop.\n";
pub const HELP_TEXT: &str = "Commands:\n  /help   Show this help\n  /status Show offline status\n  /clear  Clear the terminal\n  exit    Stop the chat\n  quit    Stop the chat\n";
pub const STATUS_TEXT: &str = "Status: offline; no network or API key required.\n";
// ANSI clear-screen and cursor-home sequences need no subprocess or crate.
pub const CLEAR_SCREEN: &str = "\x1b[2J\x1b[H";

/// Offline demo provider that echoes the latest user message.
#[derive(Clone, Copy, Debug, Default)]
pub struct EchoProvider;

impl ChatProvider for EchoProvider {
    fn chat(&mut self, messages: Vec<Message>) -> Result<String, ChatError> {
        match messages.last() {
            Some(message) => Ok(message.content.clone()),
            None => Ok(String::new()),
        }
    }
}

/// Run the terminal loop with the original offline presentation defaults.
pub fn run_cli<P, R, W>(
    service: &mut ChatService<P>,
    input_stream: R,
    output_stream: W,
) -> io::Result<()>
where
    P: ChatProvider,
    R: BufRead,
    W: Write,
{
    run_cli_inner(service, input_stream, output_stream, STARTUP_BANNER, STATUS_TEXT)
}

/// Run the terminal loop with provider-specific status text.
pub fn run_cli_with_status<P, R, W>(
    service: &mut ChatService<P>,
    input_stream: R,
    output_stream: W,
    status_label: &str,
    status_detail: &str,
) -> io::Result<()>
where
    P: ChatProvider,
    R: BufRead,
    W: Write,
{
    let startup_banner = format!(
        "J.A.R.V.I.S. starter UI | Status: {}\nType /help for commands; exit or quit to stop.\n",
        status_label
    );
    let status_text = format!("Status: {}; {}\n", status_label, status_detail);
    run_cli_inner(
        service,
        input_stream,
        output_stream,
        &startup_banner,
        &status_text,
    )
}

fn run_cli_inner<P, R, W>(
    service: &mut ChatService<P>,
    mut input_stream: R,
    mut output_stream: W,
    startup_banner: &str,
    status_text: &str,
) -> io::Result<()>
where
    P: ChatProvider,
    R: BufRead,
    W: Write,
{
    output_stream.write_all(startup_banner.as_bytes())?;
    loop {
        output_stream.write_all(b"You > ")?;
        output_stream.flush()?;

        let mut line = String::new();
        if input_stream.read_line(&mut line)? == 0 {
            output_stream.write_all(b"\n")?;
            output_stream.flush()?;
            return Ok(());
        }

        let message = line.trim();
        let command = message.to_lowercase();
        if command == "exit" || command == "quit" {
            return Ok(());
        }
        if message.is_empty() {
            output_stream.write_all(b"Please enter a non-blank message.\n")?;
            output_stream.flush()?;
            continue;
        }

        match command.as_str() {
            "/help" => {
                output_stream.write_all(HELP_TEXT.as_bytes())?;
                output_stream.flush()?;
                continue;
            }
            "/status" => {
                output_stream.write_all(status_text.as_bytes())?;
                output_stream.flush()?;
                continue;
            }
            "/clear" => {
                output_stream.write_all(CLEAR_SCREEN.as_bytes())?;
                output_stream.flush()?;
                continue;
            }
            _ => {}
        }

        let response = match service.chat(message) {
            Ok(response) => response,
            Err(error) => {
                write!(output_stream, "J.A.R.V.I.S. > Error: {}\n", error)?;
                output_stream.flush()?;
                continue;
            }
        };
        write!(output_stream, "J.A.R.V.I.S. > {}\n", response)?;
        output_stream.flush()?;
    }
}

#[cfg(test)]
mod tests {
    use super::{run_cli, EchoProvider};
    use crate::core::chat::{ChatError, ChatProvider, ChatService, Message};
    use std::io::{Cursor, Read};

    struct FakeProvider {
        response: String,
        calls: Vec<Vec<Message>>,
    }

    impl FakeProvider {
        fn new(response: &str) -> Self {
            Self {
                response: response.to_owned(),
                calls: Vec::new(),
            }
        }
    }

    impl ChatProvider for FakeProvider {
        fn chat(&mut self, messages: Vec<Message>) -> Result<String, ChatError> {
            self.calls.push(messages);
            Ok(self.response.clone())
        }
    }

    fn run_with_input<P: ChatProvider>(
        service: &mut ChatService<P>,
        input_text: &str,
    ) -> String {
        let mut input = Cursor::new(input_text.as_bytes().to_vec());
        let mut output = Vec::new();
        run_cli(service, &mut input, &mut output).unwrap();
        String::from_utf8(output).unwrap()
    }

    #[test]
    fn message_is_sent_and_quit_exits() {
        let mut service = ChatService::new(FakeProvider::new("fake response"));
        let mut input = Cursor::new(b"Hello\nquit\nnot sent\n".to_vec());
        let mut output = Vec::new();

        run_cli(&mut service, &mut input, &mut output).unwrap();

        assert_eq!(
            service.provider().calls,
            vec![vec![Message::user("Hello")]]
        );
        let output = String::from_utf8(output).unwrap();
        assert!(output.contains("fake response\n"));
        let mut remaining = String::new();
        input.read_to_string(&mut remaining).unwrap();
        assert_eq!(remaining, "not sent\n");
    }

    #[test]
    fn blank_input_is_handled_and_exit_stops() {
        let mut service = ChatService::new(FakeProvider::new("fake response"));

        let output = run_with_input(&mut service, "\n  \t \nexit\n");

        assert!(service.provider().calls.is_empty());
        assert_eq!(
            output
                .matches("Please enter a non-blank message.")
                .count(),
            2
        );
    }

    #[test]
    fn help_command_lists_commands_without_calling_provider() {
        let mut service = ChatService::new(FakeProvider::new("fake response"));

        let output = run_with_input(&mut service, "/help\nquit\n");

        assert!(service.provider().calls.is_empty());
        assert!(output.contains("J.A.R.V.I.S. starter UI"));
        assert!(output.contains("Status: offline"));
        assert!(output.contains("You > "));
        for command in ["/help", "/status", "/clear", "exit", "quit"] {
            assert!(output.contains(command));
        }
    }

    #[test]
    fn status_command_reports_offline_without_calling_provider() {
        let mut service = ChatService::new(FakeProvider::new("fake response"));

        let output = run_with_input(&mut service, "/status\nquit\n");

        assert!(service.provider().calls.is_empty());
        assert!(output.contains("Status: offline"));
        assert!(output.contains("no network or API key required"));
    }

    #[test]
    fn offline_echo_provider_handles_message() {
        let mut service = ChatService::new(EchoProvider);

        let output = run_with_input(&mut service, "Hello offline\nquit\n");

        assert!(output.contains("J.A.R.V.I.S. > Hello offline\n"));
    }
}
