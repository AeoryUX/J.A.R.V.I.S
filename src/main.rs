use std::io;

use jarvis::core::chat::ChatService;
use jarvis::ui::cli::{run_cli, EchoProvider};

fn main() -> io::Result<()> {
    let mut service = ChatService::new(EchoProvider);
    let stdin = io::stdin();
    let input = stdin.lock();
    let output = io::stdout();

    run_cli(&mut service, input, output)
}
