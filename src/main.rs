use std::io;

use jarvis::app::{self, Mode};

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
    app::run(mode, offline)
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
