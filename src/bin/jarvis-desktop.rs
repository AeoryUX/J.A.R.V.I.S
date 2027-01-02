#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

use std::io;

use jarvis::app;

fn main() -> io::Result<()> {
    let mut offline = false;
    for argument in std::env::args().skip(1) {
        match argument.as_str() {
            "--offline" => offline = true,
            "--lm-studio" => offline = false,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "Unknown argument: {}. Use --offline or --lm-studio.",
                        argument
                    ),
                ));
            }
        }
    }
    app::run_desktop(offline)
}
