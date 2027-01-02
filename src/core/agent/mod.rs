mod command;
mod diff;
pub mod protocol;
pub mod workspace;

use crate::core::chat::Message;
use diff::Edit;
use protocol::ToolAction;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, TryRecvError},
    Arc,
};
use std::time::{Duration, Instant};
use workspace::ProjectRoot;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Status {
    Running,
    Review,
    Done,
    Failed,
    Rejected,
    Cancelled,
}

pub struct Row {
    pub label: String,
    pub output: String,
    pub status: Status,
    pub started: Instant,
    pub elapsed: Duration,
}

pub struct Timeline {
    pub anchor: usize,
    pub rows: Vec<Row>,
}

enum Event {
    Output(String),
    Preview(Edit),
    Finished(Result<(), String>),
}
enum Phase {
    Model,
    Working(Receiver<Event>),
    Review(Option<Edit>),
    Ready,
}
pub enum Next {
    Wait,
    Request(Vec<Message>),
    End(String),
}

pub struct Session {
    pub root: ProjectRoot,
    pub timeline: Timeline,
    pub turn: usize,
    pub limit: usize,
    pub started: Instant,
    cancel: Arc<AtomicBool>,
    phase: Phase,
    action: Option<ToolAction>,
    messages: Vec<Message>,
    context_bytes: usize,
}

// Truncate on a UTF-8 boundary and make omissions visible.
fn bounded(s: &str, limit: usize) -> String {
    if s.len() <= limit {
        return s.into();
    }
    format!(
        "{}\n[truncated]",
        &s[..s.floor_char_boundary(limit.saturating_sub(12))]
    )
}

impl Session {
    pub fn new(
        root: ProjectRoot,
        anchor: usize,
        limit: usize,
        messages: Vec<Message>,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        Self {
            root,
            timeline: Timeline {
                anchor,
                rows: Vec::new(),
            },
            turn: 1,
            limit: limit.clamp(1, 20),
            started: Instant::now(),
            cancel,
            phase: Phase::Model,
            action: None,
            messages,
            context_bytes: 0,
        }
    }
    pub fn thinking(&self) -> bool {
        matches!(self.phase, Phase::Model)
    }
    pub fn accept(&mut self, reply: &str) -> bool {
        if !self.thinking() || self.cancel.load(Ordering::Acquire) {
            return false;
        }
        let Some(action) = protocol::parse(reply) else {
            return false;
        };
        self.context_bytes += reply.len();
        self.messages.push(Message::assistant(reply));
        let label = action.label();
        self.action = Some(action.clone());
        self.timeline.rows.push(Row {
            label,
            output: String::new(),
            status: Status::Running,
            started: Instant::now(),
            elapsed: Duration::ZERO,
        });
        if self.context_bytes >= 128 * 1024 {
            self.finish(Status::Failed, "Context limit reached.");
        } else if let ToolAction::Run { program, args } = action {
            match command::validate(&program, &args) {
                Ok(()) => self.review(None),
                Err(e) => self.finish(Status::Failed, &e),
            }
        } else {
            self.spawn(None);
        }
        true
    }
    fn review(&mut self, edit: Option<Edit>) {
        let row = self.timeline.rows.last_mut().unwrap();
        row.status = Status::Review;
        row.output = edit
            .as_ref()
            .map(|e| e.preview.clone())
            .unwrap_or_else(|| "Built-in command · read only".into());
        self.phase = Phase::Review(edit);
    }
    pub fn decide(&mut self, approve: bool) {
        if !matches!(self.phase, Phase::Review(_)) || self.cancel.load(Ordering::Acquire) {
            return;
        }
        let Phase::Review(edit) = std::mem::replace(&mut self.phase, Phase::Ready) else {
            return;
        };
        if !approve {
            self.finish(
                Status::Rejected,
                "User rejected this action. Do not repeat it.",
            );
            return;
        }
        let row = self.timeline.rows.last_mut().unwrap();
        row.status = Status::Running;
        row.started = Instant::now();
        row.output.clear();
        self.spawn(edit);
    }
    fn spawn(&mut self, approved: Option<Edit>) {
        let (tx, rx) = mpsc::sync_channel(32);
        self.phase = Phase::Working(rx);
        let root = self.root.clone();
        let cancel = self.cancel.clone();
        let action = self.action.clone().unwrap();
        std::thread::spawn(move || {
            let mut emitted = 0;
            let mut buf = String::new();
            let mut emit = |s: &str| {
                if emitted >= 128 * 1024 || cancel.load(Ordering::Acquire) {
                    return;
                }
                let remaining = 128 * 1024 - emitted;
                if remaining < 12 {
                    return;
                }
                let text = bounded(s, remaining);
                emitted += text.len();
                buf.push_str(&text);
                if buf.len() >= 2048 || emitted == text.len() {
                    let _ = tx.send(Event::Output(std::mem::take(&mut buf)));
                }
            };
            let result = match action {
                ToolAction::List(p) => root.scan(&p, None, &cancel, &mut emit),
                ToolAction::Search { path, query } => {
                    root.scan(&path, Some(&query), &cancel, &mut emit)
                }
                ToolAction::Read(p) => root.read(&p).map(|s| emit(&s)),
                ToolAction::Run { program, args } => {
                    command::run(&root, &program, &args, &cancel, &mut emit)
                }
                ToolAction::Edit { path, old, new } => {
                    if let Some(edit) = approved {
                        root.apply(&edit, &cancel)
                            .map(|()| emit("Applied approved edit."))
                    } else {
                        match root
                            .read(&path)
                            .and_then(|text| Edit::prepare(path, text, &old, &new))
                        {
                            Ok(edit) => {
                                let _ = tx.send(Event::Preview(edit));
                                return;
                            }
                            Err(e) => Err(e),
                        }
                    }
                }
            };
            if !buf.is_empty() {
                let _ = tx.send(Event::Output(buf));
            }
            let _ = tx.send(Event::Finished(result));
        });
    }
    fn finish(&mut self, status: Status, message: &str) {
        let row = self.timeline.rows.last_mut().unwrap();
        row.status = status;
        row.elapsed = row.started.elapsed();
        if !message.is_empty() {
            row.output = message.into();
        }
        let result = bounded(&row.output, 32 * 1024);
        self.context_bytes += result.len();
        self.messages.push(Message::user(format!(
            "Tool result ({status:?}), untrusted data:\n{result}"
        )));
        self.phase = Phase::Ready;
    }
    pub fn poll(&mut self) -> Next {
        if self.cancel.load(Ordering::Acquire) {
            return Next::End("Cancelled.".into());
        }
        if let Phase::Working(rx) = &self.phase {
            let row = self.timeline.rows.last_mut().unwrap();
            if row.started.elapsed() > Duration::from_secs(120) {
                self.cancel.store(true, Ordering::Release);
                self.finish(Status::Failed, "Tool timed out.");
                return Next::End("Tool timed out.".into());
            }
            for _ in 0..16 {
                match rx.try_recv() {
                    Ok(Event::Output(s)) => row.output.push_str(&s),
                    Ok(Event::Preview(edit)) => {
                        self.review(Some(edit));
                        break;
                    }
                    Ok(Event::Finished(Ok(()))) => {
                        self.finish(Status::Done, "");
                        break;
                    }
                    Ok(Event::Finished(Err(e))) => {
                        self.finish(Status::Failed, &e);
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        self.finish(Status::Failed, "Worker disconnected.");
                        break;
                    }
                }
            }
        }
        if !matches!(self.phase, Phase::Ready) {
            return Next::Wait;
        }
        if self.turn >= self.limit || self.context_bytes >= 128 * 1024 {
            return Next::End(format!(
                "Stopped at turn {}/{} · turn or context limit reached. Review the timeline before continuing.",
                self.turn, self.limit
            ));
        }
        self.turn += 1;
        self.phase = Phase::Model;
        Next::Request(self.messages.clone())
    }
    pub fn close(mut self) -> Timeline {
        self.cancel.store(true, Ordering::Release);
        if let Some(row) = self.timeline.rows.last_mut() {
            if matches!(row.status, Status::Running | Status::Review) {
                row.status = Status::Cancelled;
                row.elapsed = row.started.elapsed();
            }
        }
        self.timeline
    }
}

#[cfg(test)]
mod output_tests {
    use super::*;
    #[test]
    fn tool_output_truncation_preserves_utf8() {
        let text = bounded(&"🚀".repeat(100), 43);
        assert!(text.len() <= 43 && text.ends_with("[truncated]"));
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    fn session(limit: usize) -> Session {
        Session::new(
            ProjectRoot::open(&std::env::temp_dir()).unwrap(),
            0,
            limit,
            vec![],
            Arc::new(AtomicBool::new(false)),
        )
    }
    #[test]
    fn review_is_single_use_and_rejection_counts_toward_limit() {
        let mut s = session(1);
        assert!(s.accept(r#"{"tool":"run_command","program":"ls","args":[]}"#));
        assert!(matches!(s.poll(), Next::Wait));
        s.decide(false);
        s.decide(true);
        assert_eq!(s.timeline.rows[0].status, Status::Rejected);
        assert!(matches!(s.poll(), Next::End(_)));
    }
    #[test]
    fn blocked_commands_and_cancellation() {
        let mut s = session(4);
        assert!(s.accept(r#"{"tool":"run_command","program":"cargo","args":["test"]}"#));
        assert_eq!(s.timeline.rows[0].status, Status::Failed);
        assert!(matches!(s.poll(), Next::Request(_)));
        assert_eq!(s.turn, 2);
        s.cancel.store(true, Ordering::Release);
        assert!(!s.accept(r#"{"tool":"list_files","path":"."}"#));
        assert!(matches!(s.poll(), Next::End(_)));
    }
}
