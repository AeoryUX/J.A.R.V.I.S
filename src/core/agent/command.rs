//! Closed command vocabulary. Nothing here launches a shell, resolves PATH,
//! inherits credentials or runs project code. Every I/O operation goes through
//! ProjectRoot, even after approval.
use super::workspace::ProjectRoot;
use std::sync::atomic::{AtomicBool, Ordering};

pub fn validate(program: &str, args: &[String]) -> Result<(), String> {
    let valid = match program {
        "ls" => args.len() <= 1,
        "cat" | "wc" => args.len() == 1,
        "grep" => (1..=2).contains(&args.len()),
        _ => false,
    };
    if !valid
        || args
            .iter()
            .any(|s| s.is_empty() || s.len() > 1024 || s.chars().any(char::is_control))
    {
        return Err("Blocked. Only built-in ls [directory], cat file, wc file and grep literal [directory] are available. No external programs or shell.".into());
    }
    if let Some(path) = args.get(usize::from(program == "grep")) {
        super::workspace::parts(path)?;
    }
    Ok(())
}

pub fn run(
    root: &ProjectRoot,
    program: &str,
    args: &[String],
    cancel: &AtomicBool,
    emit: &mut dyn FnMut(&str),
) -> Result<(), String> {
    validate(program, args)?;
    if cancel.load(Ordering::Acquire) {
        return Err("Cancelled.".into());
    }
    match program {
        "ls" => root.scan(args.first().map_or(".", String::as_str), None, cancel, emit),
        "grep" => root.scan(
            args.get(1).map_or(".", String::as_str),
            Some(&args[0]),
            cancel,
            emit,
        ),
        "cat" | "wc" => {
            let text = root.read(&args[0])?;
            if program == "wc" {
                emit(&format!(
                    "{} lines · {} words · {} bytes",
                    text.lines().count(),
                    text.split_whitespace().count(),
                    text.len()
                ));
            } else {
                for line in text.split_inclusive('\n') {
                    if cancel.load(Ordering::Acquire) {
                        return Err("Cancelled.".into());
                    }
                    emit(line);
                }
            }
            Ok(())
        }
        _ => Err("Blocked.".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn command_allowlist_is_exact() {
        for name in ["cargo", "cmd.exe", "powershell", "ls;echo", "C:\\ls", ""] {
            assert!(validate(name, &[]).is_err());
        }
        assert!(validate("cat", &[]).is_err());
        assert!(validate("cat", &["../other".into()]).is_err());
        assert!(validate("grep", &["literal with spaces".into(), "src".into()]).is_ok());
    }
}
