//! Native desktop presentation for the J.A.R.V.I.S. chat service.
//!
//! The UI owns only presentation state. A worker thread owns `ChatService`, so
//! provider network calls never run on eframe's UI thread.

use std::io;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread;
use std::time::Duration;

use eframe::egui;

use crate::core::chat::{ChatError, ChatProvider, ChatService, Message};

const REPAINT_INTERVAL: Duration = Duration::from_millis(50);

/// Launch the native window with a provider-owned chat service.
pub fn run<P>(
    service: ChatService<P>,
    status_label: &str,
    status_detail: &str,
) -> io::Result<()>
where
    P: ChatProvider + Send + 'static,
{
    let (request_tx, request_rx) = mpsc::channel::<ChatRequest>();
    let (response_tx, response_rx) = mpsc::channel::<ChatResponse>();

    // The service is moved into this thread and is never accessed by the UI.
    let _worker = thread::spawn(move || {
        let mut service = service;
        while let Ok(request) = request_rx.recv() {
            let result = service.chat(&request.message);
            if response_tx
                .send(ChatResponse {
                    id: request.id,
                    result,
                })
                .is_err()
            {
                break;
            }
        }
    });

    let app = DesktopApp::new(request_tx, response_rx, status_label, status_detail);
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("J.A.R.V.I.S.")
            .with_inner_size([1100.0, 720.0])
            .with_min_inner_size([720.0, 480.0]),
        ..Default::default()
    };

    eframe::run_native(
        "J.A.R.V.I.S.",
        native_options,
        Box::new(move |cc| {
            configure_theme(&cc.egui_ctx);
            Ok(Box::new(app))
        }),
    )
    .map_err(|error| io::Error::new(io::ErrorKind::Other, error.to_string()))
}

fn configure_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.set_visuals(egui::Visuals {
        panel_fill: egui::Color32::from_rgb(9, 14, 26),
        window_fill: egui::Color32::from_rgb(17, 26, 43),
        extreme_bg_color: egui::Color32::from_rgb(11, 20, 34),
        faint_bg_color: egui::Color32::from_rgb(22, 34, 56),
        ..Default::default()
    });
}

struct ChatRequest {
    id: u64,
    message: String,
}

struct ChatResponse {
    id: u64,
    result: Result<String, ChatError>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Assistant,
    Coding,
}

struct DesktopApp {
    request_tx: Sender<ChatRequest>,
    response_rx: Receiver<ChatResponse>,
    messages: Vec<Message>,
    input: String,
    input_error: Option<String>,
    tab: Tab,
    status_label: String,
    status_detail: String,
    next_request_id: u64,
    pending: Option<u64>,
}

impl DesktopApp {
    fn new(
        request_tx: Sender<ChatRequest>,
        response_rx: Receiver<ChatResponse>,
        status_label: &str,
        status_detail: &str,
    ) -> Self {
        let status_label = if status_label.eq_ignore_ascii_case("offline") {
            "Offline echo".to_owned()
        } else {
            status_label.to_owned()
        };
        Self {
            request_tx,
            response_rx,
            messages: vec![Message {
                role: "assistant".to_owned(),
                content: "Hello! J.A.R.V.I.S. is ready.".to_owned(),
            }],
            input: String::new(),
            input_error: None,
            tab: Tab::Assistant,
            status_label,
            status_detail: status_detail.to_owned(),
            next_request_id: 1,
            pending: None,
        }
    }

    /// Apply completed worker responses without blocking the UI thread.
    fn poll_responses(&mut self) {
        loop {
            match self.response_rx.try_recv() {
                Ok(response) => {
                    // Clearing or starting a newer request invalidates old replies.
                    if self.pending != Some(response.id) {
                        continue;
                    }
                    self.pending = None;
                    let content = match response.result {
                        Ok(content) => content,
                        Err(error) => format!("Error: {error}"),
                    };
                    self.messages.push(Message {
                        role: "assistant".to_owned(),
                        content,
                    });
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    if self.pending.take().is_some() {
                        self.messages.push(Message {
                            role: "assistant".to_owned(),
                            content: "Error: chat worker stopped.".to_owned(),
                        });
                    }
                    break;
                }
            }
        }
    }

    fn send_message(&mut self) {
        if self.pending.is_some() {
            return;
        }
        let message = self.input.trim().to_owned();
        if message.is_empty() {
            self.input_error = Some("Enter a non-blank message.".to_owned());
            return;
        }

        self.input.clear();
        self.input_error = None;
        self.messages.push(Message::user(message.clone()));
        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        match self.request_tx.send(ChatRequest { id, message }) {
            Ok(()) => self.pending = Some(id),
            Err(_) => {
                self.messages.push(Message {
                    role: "assistant".to_owned(),
                    content: "Error: chat worker is unavailable.".to_owned(),
                });
            }
        }
    }

    fn clear_chat(&mut self) {
        self.messages.clear();
        self.input.clear();
        self.input_error = None;
        // The worker cannot be cancelled safely; its old reply is ignored by ID.
        self.pending = None;
    }

    fn show_header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("J.A.R.V.I.S.");
            let status_color = if self.status_label == "LM Studio" {
                egui::Color32::from_rgb(74, 222, 128)
            } else {
                egui::Color32::from_rgb(125, 211, 252)
            };
            ui.colored_label(status_color, format!("● {}", self.status_label));
        });
        ui.label(self.status_detail.clone());
        ui.separator();
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.tab, Tab::Assistant, "Assistant");
            ui.selectable_value(&mut self.tab, Tab::Coding, "Coding");
            if self.tab == Tab::Assistant {
                if ui.button("Clear").clicked() {
                    self.clear_chat();
                }
            } else {
                ui.label("Coming next");
            }
        });
        ui.separator();
    }

    fn show_assistant(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("desktop_message_history")
            .max_height(420.0)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for message in &self.messages {
                    let (role, color) = if message.role == "user" {
                        ("You", egui::Color32::from_rgb(125, 211, 252))
                    } else {
                        (
                            "J.A.R.V.I.S.",
                            egui::Color32::from_rgb(231, 237, 247),
                        )
                    };
                    ui.label(
                        egui::RichText::new(format!("{} > {}", role, message.content))
                            .color(color),
                    );
                }
                if self.pending.is_some() {
                    ui.colored_label(
                        egui::Color32::from_rgb(145, 160, 184),
                        "J.A.R.V.I.S. is thinking...",
                    );
                }
            });

        if let Some(error) = &self.input_error {
            ui.colored_label(egui::Color32::from_rgb(253, 164, 175), error.clone());
        }

        ui.horizontal(|ui| {
            let input_width = (ui.available_width() - 80.0).max(100.0);
            let input_response = ui.add_sized(
                [input_width, 32.0],
                egui::TextEdit::singleline(&mut self.input)
                    .hint_text("Type a message; Enter to send"),
            );
            if input_response.changed() {
                self.input_error = None;
            }
            let send_response = ui.add_enabled(
                self.pending.is_none(),
                egui::Button::new("Send"),
            );
            let enter_pressed = ui.input(|input| input.key_pressed(egui::Key::Enter))
                && (input_response.has_focus() || input_response.lost_focus());
            if (send_response.clicked() || enter_pressed) && self.pending.is_none() {
                self.send_message();
            }
        });
        ui.label("Enter to send. Clear removes the conversation.");
    }

    fn show_coding(&self, ui: &mut egui::Ui) {
        ui.add_space(40.0);
        ui.heading("Coding");
        ui.label("Coming next");
        ui.label("This workspace is reserved for a future coding assistant.");
    }
}

impl eframe::App for DesktopApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_responses();
        egui::CentralPanel::default().show(ui, |ui| {
            self.show_header(ui);
            match self.tab {
                Tab::Assistant => self.show_assistant(ui),
                Tab::Coding => self.show_coding(ui),
            }
        });
        if self.pending.is_some() {
            ui.ctx().request_repaint_after(REPAINT_INTERVAL);
        }
    }
}
