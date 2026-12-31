//! Native desktop presentation for the J.A.R.V.I.S. chat service.
//!
//! The UI owns only presentation state. A worker thread owns the active
//! `ChatService`, so provider network calls never run on eframe's UI thread.
//! Connection changes are swapped live inside the worker without restarting.

use std::f32::consts::{PI, TAU};
use std::io;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use eframe::egui::{
    self, pos2, Align, Align2, Color32, CornerRadius, FontId, Frame, Id, Key, Layout, Margin,
    Modifiers, Painter, Rect, RichText, Sense, Stroke, StrokeKind, Vec2,
};

use crate::core::chat::{ChatError, ChatProvider, ChatService};
use crate::providers::openai_compat::{ConnectionConfig, OpenAiCompatProvider, ProviderPreset};
use crate::ui::cli::EchoProvider;

const REPAINT_INTERVAL: Duration = Duration::from_millis(50);
const TEST_CONNECTION_TIMEOUT: Duration = Duration::from_secs(10);
const COPY_FEEDBACK_DURATION: Duration = Duration::from_millis(1800);
const CHAT_COLUMN_MAX_WIDTH: f32 = 820.0;
const SIDEBAR_WIDTH: f32 = 228.0;

const STARTER_PROMPTS: [&str; 4] = [
    "Summarize what you can help with",
    "Draft a crisp README outline",
    "Explain async vs threads in Rust",
    "Brainstorm a small weekend project",
];

// Deeper graphite-obsidian palette with restrained cyan-blue accents.
const BG_OBSIDIAN: Color32 = Color32::from_rgb(9, 11, 16);
const BG_CANVAS: Color32 = Color32::from_rgb(12, 15, 22);
const BG_SURFACE: Color32 = Color32::from_rgb(18, 23, 34);
const BG_SURFACE_ELEVATED: Color32 = Color32::from_rgb(22, 28, 41);
const BG_COMPOSER: Color32 = Color32::from_rgb(16, 21, 31);
const BG_INPUT_WELL: Color32 = Color32::from_rgb(11, 14, 21);

const BG_USER_BUBBLE: Color32 = Color32::from_rgb(17, 36, 54);
const STROKE_USER_BUBBLE: Color32 = Color32::from_rgb(33, 74, 108);
const BG_ASSISTANT_BUBBLE: Color32 = Color32::from_rgb(18, 23, 34);
const STROKE_ASSISTANT_BUBBLE: Color32 = Color32::from_rgb(33, 42, 59);
const BG_ERROR_BUBBLE: Color32 = Color32::from_rgb(41, 20, 29);
const STROKE_ERROR_BUBBLE: Color32 = Color32::from_rgb(108, 44, 62);

const BG_NAV_ACTIVE: Color32 = Color32::from_rgb(19, 28, 43);
const BG_NAV_HOVER: Color32 = Color32::from_rgb(16, 21, 31);
const STROKE_NAV_ACTIVE: Color32 = Color32::from_rgb(34, 58, 84);
const BORDER_HAIRLINE: Color32 = Color32::from_rgb(29, 36, 50);
const BORDER_STRONG: Color32 = Color32::from_rgb(43, 54, 74);

const TEXT_PRIMARY: Color32 = Color32::from_rgb(236, 241, 248);
const TEXT_SECONDARY: Color32 = Color32::from_rgb(142, 155, 178);
const TEXT_DIM: Color32 = Color32::from_rgb(93, 105, 126);

const ACCENT_CYAN: Color32 = Color32::from_rgb(56, 189, 248); // #38BDF8
const ACCENT_BLUE: Color32 = Color32::from_rgb(14, 165, 233); // #0EA5E9
const ACCENT_TEXT: Color32 = Color32::from_rgb(125, 211, 252);
const ACCENT_BG_SOFT: Color32 = Color32::from_rgb(13, 32, 48);
const ACCENT_BORDER_SOFT: Color32 = Color32::from_rgb(26, 72, 104);

const SUCCESS_DOT: Color32 = Color32::from_rgb(74, 222, 128);
const SUCCESS_BG: Color32 = Color32::from_rgb(14, 34, 26);
const SUCCESS_BORDER: Color32 = Color32::from_rgb(30, 82, 56);
const SUCCESS_TEXT: Color32 = Color32::from_rgb(187, 247, 208);
const ERROR_TEXT: Color32 = Color32::from_rgb(253, 164, 175);

/// Type-erased runner so the worker thread can swap `ChatService<P>` implementations live.
trait ChatRunner: Send {
    fn run_chat(&mut self, message: &str) -> Result<String, ChatError>;
}

impl<P: ChatProvider + Send> ChatRunner for ChatService<P> {
    fn run_chat(&mut self, message: &str) -> Result<String, ChatError> {
        self.chat(message)
    }
}

fn build_runner(config: &ConnectionConfig) -> Box<dyn ChatRunner> {
    if config.preset.is_offline() {
        Box::new(ChatService::new(EchoProvider))
    } else {
        Box::new(ChatService::new(OpenAiCompatProvider::from_config(config)))
    }
}

/// Launch the native window with a provider-owned chat service and inferred connection defaults.
pub fn run<P>(
    service: ChatService<P>,
    status_label: &str,
    status_detail: &str,
) -> io::Result<()>
where
    P: ChatProvider + Send + 'static,
{
    let initial_config = if status_label.eq_ignore_ascii_case("offline") {
        ConnectionConfig::offline()
    } else {
        ConnectionConfig::lm_studio_default()
    };
    run_with_config(service, initial_config, status_label, status_detail)
}

/// Launch the native window with explicit initial connection settings for the Connections view.
pub fn run_with_config<P>(
    service: ChatService<P>,
    initial_config: ConnectionConfig,
    status_label: &str,
    status_detail: &str,
) -> io::Result<()>
where
    P: ChatProvider + Send + 'static,
{
    let (command_tx, command_rx) = mpsc::channel::<WorkerCommand>();
    let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>();

    // The active service lives strictly inside this worker thread.
    let worker_event_tx = event_tx.clone();
    let _worker = thread::spawn(move || {
        let mut runner: Box<dyn ChatRunner> = Box::new(service);
        while let Ok(command) = command_rx.recv() {
            match command {
                WorkerCommand::Chat { id, message } => {
                    let result = runner.run_chat(&message);
                    if worker_event_tx
                        .send(WorkerEvent::ChatResult { id, result })
                        .is_err()
                    {
                        break;
                    }
                }
                WorkerCommand::SwapProvider { id, config } => {
                    runner = build_runner(&config);
                    if worker_event_tx
                        .send(WorkerEvent::ProviderSwapped { id, config })
                        .is_err()
                    {
                        break;
                    }
                }
            }
        }
    });

    let app = DesktopApp::new(
        command_tx,
        event_tx,
        event_rx,
        initial_config,
        status_label,
        status_detail,
    );
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("J.A.R.V.I.S.")
            .with_inner_size([1160.0, 760.0])
            .with_min_inner_size([780.0, 520.0]),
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
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG_CANVAS;
    visuals.window_fill = BG_SURFACE;
    visuals.extreme_bg_color = BG_INPUT_WELL;
    visuals.faint_bg_color = BG_NAV_HOVER;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.selection.bg_fill = Color32::from_rgb(20, 62, 96);
    visuals.selection.stroke = Stroke::new(1.0, ACCENT_CYAN);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_HAIRLINE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.bg_fill = BG_SURFACE_ELEVATED;
    visuals.widgets.inactive.weak_bg_fill = BG_SURFACE_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_HAIRLINE);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(8);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(27, 35, 51);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(27, 35, 51);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_BLUE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(8);
    visuals.widgets.active.bg_fill = Color32::from_rgb(30, 42, 62);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(30, 42, 62);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT_CYAN);
    visuals.widgets.active.corner_radius = CornerRadius::same(8);
    visuals.window_corner_radius = CornerRadius::same(12);
    visuals.popup_shadow = egui::epaint::Shadow {
        offset: [0, 8],
        blur: 20,
        spread: 0,
        color: Color32::from_black_alpha(120),
    };
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(12.0, 7.0);
    style.spacing.scroll.bar_width = 6.0;
    ctx.set_style_of(egui::Theme::Dark, style);
}

enum WorkerCommand {
    Chat { id: u64, message: String },
    SwapProvider { id: u64, config: ConnectionConfig },
}

enum WorkerEvent {
    ChatResult {
        id: u64,
        result: Result<String, ChatError>,
    },
    ProviderSwapped {
        id: u64,
        config: ConnectionConfig,
    },
    TestResult {
        id: u64,
        result: Result<Vec<String>, ChatError>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Assistant,
    Coding,
    Connections,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MessageRole {
    User,
    Assistant,
    Error,
}

struct DisplayMessage {
    role: MessageRole,
    content: String,
    timestamp: String,
}

enum FeedbackState {
    Success(String),
    Error(String),
}

struct DesktopApp {
    command_tx: Sender<WorkerCommand>,
    event_tx: Sender<WorkerEvent>,
    event_rx: Receiver<WorkerEvent>,
    messages: Vec<DisplayMessage>,
    input: String,
    input_error: Option<String>,
    tab: Tab,
    active_config: ConnectionConfig,
    draft_config: ConnectionConfig,
    reveal_api_key: bool,
    status_label: String,
    status_detail: String,
    next_request_id: u64,
    pending_chat: Option<u64>,
    pending_swap: Option<u64>,
    pending_test: Option<u64>,
    scroll_to_bottom: bool,
    show_jump_to_bottom: bool,
    focus_composer: bool,
    connection_feedback: Option<FeedbackState>,
    discovered_models: Vec<String>,
    copied_message: Option<(usize, Instant)>,
}

impl DesktopApp {
    fn new(
        command_tx: Sender<WorkerCommand>,
        event_tx: Sender<WorkerEvent>,
        event_rx: Receiver<WorkerEvent>,
        initial_config: ConnectionConfig,
        status_label: &str,
        status_detail: &str,
    ) -> Self {
        let resolved_label = if status_label.eq_ignore_ascii_case("offline") {
            "Offline Echo".to_owned()
        } else if !initial_config.model.trim().is_empty() {
            initial_config.display_label()
        } else if status_label.trim().is_empty() {
            initial_config.display_label()
        } else {
            status_label.to_owned()
        };
        let resolved_detail = if status_detail.trim().is_empty() {
            initial_config.status_detail()
        } else {
            status_detail.to_owned()
        };
        Self {
            command_tx,
            event_tx,
            event_rx,
            messages: vec![DisplayMessage {
                role: MessageRole::Assistant,
                content: "Hello! J.A.R.V.I.S. is ready.".to_owned(),
                timestamp: current_timestamp_utc(),
            }],
            input: String::new(),
            input_error: None,
            tab: Tab::Assistant,
            active_config: initial_config.clone(),
            draft_config: initial_config,
            reveal_api_key: false,
            status_label: resolved_label,
            status_detail: resolved_detail,
            next_request_id: 1,
            pending_chat: None,
            pending_swap: None,
            pending_test: None,
            scroll_to_bottom: true,
            show_jump_to_bottom: false,
            focus_composer: true,
            connection_feedback: None,
            discovered_models: Vec::new(),
            copied_message: None,
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        id
    }

    /// Apply completed worker and probe events without blocking the UI thread.
    fn poll_events(&mut self) {
        if let Some((_, at)) = self.copied_message {
            if at.elapsed() >= COPY_FEEDBACK_DURATION {
                self.copied_message = None;
            }
        }

        loop {
            match self.event_rx.try_recv() {
                Ok(event) => match event {
                    WorkerEvent::ChatResult { id, result } => {
                        if self.pending_chat != Some(id) {
                            continue;
                        }
                        self.pending_chat = None;
                        let message = match result {
                            Ok(content) => DisplayMessage {
                                role: MessageRole::Assistant,
                                content,
                                timestamp: current_timestamp_utc(),
                            },
                            Err(error) => DisplayMessage {
                                role: MessageRole::Error,
                                content: error.to_string(),
                                timestamp: current_timestamp_utc(),
                            },
                        };
                        self.messages.push(message);
                        self.scroll_to_bottom = true;
                    }
                    WorkerEvent::ProviderSwapped { id, config } => {
                        if self.pending_swap != Some(id) {
                            continue;
                        }
                        self.pending_swap = None;
                        self.status_label = config.display_label();
                        self.status_detail = config.status_detail();
                        self.active_config = config;
                        let summary = if self.active_config.preset.is_offline() {
                            "Switched to Offline Echo (local echo, no network required).".to_owned()
                        } else {
                            format!(
                                "Active provider updated to {} ({}).",
                                self.status_label, self.status_detail
                            )
                        };
                        self.connection_feedback = Some(FeedbackState::Success(summary));
                    }
                    WorkerEvent::TestResult { id, result } => {
                        if self.pending_test != Some(id) {
                            continue;
                        }
                        self.pending_test = None;
                        match result {
                            Ok(models) => {
                                let message = if models.is_empty() {
                                    "Connected successfully (GET /v1/models returned 0 models)."
                                        .to_owned()
                                } else {
                                    let preview: Vec<&str> =
                                        models.iter().take(5).map(String::as_str).collect();
                                    let suffix = if models.len() > 5 {
                                        format!(", +{} more", models.len() - 5)
                                    } else {
                                        String::new()
                                    };
                                    format!(
                                        "Connected — {} model(s) found: {}{}",
                                        models.len(),
                                        preview.join(", "),
                                        suffix
                                    )
                                };
                                self.discovered_models = models;
                                self.connection_feedback = Some(FeedbackState::Success(message));
                            }
                            Err(error) => {
                                self.discovered_models.clear();
                                self.connection_feedback =
                                    Some(FeedbackState::Error(error.to_string()));
                            }
                        }
                    }
                },
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    if self.pending_chat.take().is_some() {
                        self.messages.push(DisplayMessage {
                            role: MessageRole::Error,
                            content: "Chat worker stopped unexpectedly.".to_owned(),
                            timestamp: current_timestamp_utc(),
                        });
                        self.scroll_to_bottom = true;
                    }
                    if self.pending_swap.take().is_some() {
                        self.connection_feedback = Some(FeedbackState::Error(
                            "Chat worker stopped unexpectedly.".to_owned(),
                        ));
                    }
                    self.pending_test = None;
                    break;
                }
            }
        }
    }

    fn send_message(&mut self) {
        if self.pending_chat.is_some() || self.pending_swap.is_some() {
            return;
        }
        let message = self.input.trim().to_owned();
        if message.is_empty() {
            self.input_error = Some("Enter a non-blank message.".to_owned());
            return;
        }

        self.input.clear();
        self.input_error = None;
        self.submit_text(message);
    }

    fn send_starter_prompt(&mut self, prompt: &str) {
        if self.pending_chat.is_some() || self.pending_swap.is_some() {
            return;
        }
        self.input = prompt.to_owned();
        self.input_error = None;
        self.send_message();
    }

    fn submit_text(&mut self, message: String) {
        self.messages.push(DisplayMessage {
            role: MessageRole::User,
            content: message.clone(),
            timestamp: current_timestamp_utc(),
        });
        self.scroll_to_bottom = true;
        let id = self.alloc_id();
        match self.command_tx.send(WorkerCommand::Chat { id, message }) {
            Ok(()) => self.pending_chat = Some(id),
            Err(_) => {
                self.messages.push(DisplayMessage {
                    role: MessageRole::Error,
                    content: "Chat worker is unavailable.".to_owned(),
                    timestamp: current_timestamp_utc(),
                });
                self.scroll_to_bottom = true;
            }
        }
    }

    fn clear_chat(&mut self) {
        self.messages.clear();
        self.input.clear();
        self.input_error = None;
        self.copied_message = None;
        // The worker cannot be cancelled mid-request; stale replies are ignored by ID.
        self.pending_chat = None;
        self.scroll_to_bottom = true;
        self.show_jump_to_bottom = false;
        self.focus_composer = true;
    }

    fn apply_connection(&mut self) {
        if let Err(error) = self.draft_config.validate() {
            self.connection_feedback = Some(FeedbackState::Error(error.to_string()));
            return;
        }
        let config = ConnectionConfig {
            preset: self.draft_config.preset,
            base_url: self.draft_config.base_url.trim().to_owned(),
            model: self.draft_config.model.trim().to_owned(),
            api_key: self.draft_config.api_key.trim().to_owned(),
            thinking: self.draft_config.thinking,
        };
        self.draft_config = config.clone();
        // Cancel any stale pending chat response from the previous provider.
        self.pending_chat = None;
        let id = self.alloc_id();
        match self
            .command_tx
            .send(WorkerCommand::SwapProvider { id, config })
        {
            Ok(()) => {
                self.pending_swap = Some(id);
                self.connection_feedback = None;
            }
            Err(_) => {
                self.connection_feedback = Some(FeedbackState::Error(
                    "Chat worker is unavailable.".to_owned(),
                ));
            }
        }
    }

    fn test_connection(&mut self) {
        if self.pending_test.is_some() {
            return;
        }
        if self.draft_config.preset.is_offline() {
            self.discovered_models.clear();
            self.connection_feedback = Some(FeedbackState::Success(
                "Offline Echo is ready locally (no network request needed).".to_owned(),
            ));
            return;
        }
        if let Err(error) = self.draft_config.validate() {
            self.discovered_models.clear();
            self.connection_feedback = Some(FeedbackState::Error(error.to_string()));
            return;
        }

        let config = self.draft_config.clone();
        let id = self.alloc_id();
        self.pending_test = Some(id);
        self.connection_feedback = None;
        let event_tx = self.event_tx.clone();
        // Probe on a separate thread so testing stays instant even if chat is busy.
        thread::spawn(move || {
            let provider =
                OpenAiCompatProvider::from_config(&config).with_timeout(TEST_CONNECTION_TIMEOUT);
            let result = provider.list_models();
            let _ = event_tx.send(WorkerEvent::TestResult { id, result });
        });
    }

    fn select_preset(&mut self, preset: ProviderPreset) {
        if self.draft_config.preset == preset {
            return;
        }
        self.draft_config.preset = preset;
        match preset {
            ProviderPreset::LmStudio | ProviderPreset::Ollama => {
                self.draft_config.base_url = preset.default_base_url().to_owned();
            }
            ProviderPreset::Custom => {
                if self.draft_config.base_url.trim().is_empty() {
                    self.draft_config.base_url = preset.default_base_url().to_owned();
                }
            }
            ProviderPreset::OfflineEcho => {}
        }
        self.connection_feedback = None;
        self.discovered_models.clear();
    }

    fn show_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        // Brand header with custom-painted geometric arc/core emblem.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            let (emblem_rect, _) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::hover());
            paint_core_emblem(ui.painter(), emblem_rect.center(), 13.5, true);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(
                    RichText::new("J.A.R.V.I.S.")
                        .size(16.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.label(
                    RichText::new("local assistant")
                        .size(10.5)
                        .color(TEXT_DIM),
                );
            });
        });

        ui.add_space(22.0);
        ui.label(
            RichText::new("  WORKSPACES")
                .size(10.0)
                .strong()
                .color(TEXT_DIM),
        );
        ui.add_space(6.0);

        self.nav_item(ui, Tab::Assistant, "Assistant", None);
        ui.add_space(2.0);
        self.nav_item(ui, Tab::Coding, "Coding", Some("Soon"));
        ui.add_space(2.0);
        self.nav_item(ui, Tab::Connections, "Connections", None);

        // Compact bottom connection footer showing active provider and model.
        ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
            ui.add_space(4.0);
            let clicked = self.show_sidebar_connection_footer(ui);
            if clicked {
                self.tab = Tab::Connections;
            }
            ui.add_space(8.0);
            let sep_rect = ui.available_rect_before_wrap();
            let y = sep_rect.top();
            ui.painter().line_segment(
                [pos2(sep_rect.left(), y), pos2(sep_rect.right(), y)],
                Stroke::new(1.0, BORDER_HAIRLINE),
            );
            ui.add_space(1.0);
        });
    }

    fn show_sidebar_connection_footer(&self, ui: &mut egui::Ui) -> bool {
        let is_offline = self.active_config.preset.is_offline();
        let dot_color = if is_offline { ACCENT_CYAN } else { SUCCESS_DOT };
        let provider_text = if self.pending_swap.is_some() {
            "Reconnecting...".to_owned()
        } else {
            truncate_with_ellipsis(self.active_config.preset.short_label(), 22)
        };
        let model_text = if is_offline {
            "local echo · no network".to_owned()
        } else {
            let m = self.active_config.model.trim();
            if m.is_empty() {
                "server default model".to_owned()
            } else {
                truncate_with_ellipsis(m, 24)
            }
        };

        let width = ui.available_width();
        let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 48.0), Sense::click());
        let bg = if response.hovered() {
            BG_NAV_ACTIVE
        } else {
            BG_COMPOSER
        };
        let border = if response.hovered() {
            ACCENT_BORDER_SOFT
        } else {
            BORDER_HAIRLINE
        };
        ui.painter()
            .rect(rect, CornerRadius::same(10), bg, Stroke::new(1.0, border), StrokeKind::Inside);

        let dot_center = pos2(rect.left() + 14.0, rect.top() + 17.0);
        ui.painter()
            .circle_filled(dot_center, 6.0, dot_color.gamma_multiply(0.18));
        ui.painter().circle_filled(dot_center, 3.0, dot_color);

        ui.painter().text(
            pos2(rect.left() + 26.0, rect.top() + 17.0),
            Align2::LEFT_CENTER,
            provider_text,
            FontId::proportional(12.5),
            TEXT_PRIMARY,
        );
        ui.painter().text(
            pos2(rect.left() + 26.0, rect.top() + 33.0),
            Align2::LEFT_CENTER,
            model_text,
            FontId::proportional(11.0),
            TEXT_DIM,
        );

        response
            .on_hover_text("Click to configure connections")
            .clicked()
    }

    fn nav_item(&mut self, ui: &mut egui::Ui, tab: Tab, label: &str, badge: Option<&str>) {
        let active = self.tab == tab;
        let width = ui.available_width();
        let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 38.0), Sense::click());

        let (fill, stroke, text_color) = if active {
            (BG_NAV_ACTIVE, Stroke::new(1.0, STROKE_NAV_ACTIVE), TEXT_PRIMARY)
        } else if response.hovered() {
            (BG_NAV_HOVER, Stroke::new(1.0, BORDER_HAIRLINE), TEXT_PRIMARY)
        } else {
            (Color32::TRANSPARENT, Stroke::NONE, TEXT_SECONDARY)
        };

        ui.painter()
            .rect(rect, CornerRadius::same(10), fill, stroke, StrokeKind::Inside);

        if active {
            // Soft cyan glow behind the crisp left accent bar.
            let glow_rect = Rect::from_min_size(
                pos2(rect.left() + 2.0, rect.top() + 7.0),
                Vec2::new(7.0, rect.height() - 14.0),
            );
            ui.painter()
                .rect_filled(glow_rect, CornerRadius::same(4), ACCENT_CYAN.gamma_multiply(0.18));
            let bar_rect = Rect::from_min_size(
                pos2(rect.left() + 4.0, rect.top() + 9.0),
                Vec2::new(3.0, rect.height() - 18.0),
            );
            ui.painter()
                .rect_filled(bar_rect, CornerRadius::same(2), ACCENT_CYAN);
        }

        // Subtle geometric indicator icon per tab.
        let icon_center = pos2(rect.left() + 22.0, rect.center().y);
        let icon_color = if active { ACCENT_CYAN } else { TEXT_DIM };
        paint_nav_icon(ui.painter(), tab, icon_center, icon_color);

        ui.painter().text(
            pos2(rect.left() + 36.0, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(13.5),
            text_color,
        );

        if let Some(badge_text) = badge {
            let badge_rect = Rect::from_center_size(
                pos2(rect.right() - 28.0, rect.center().y),
                Vec2::new(40.0, 18.0),
            );
            ui.painter().rect(
                badge_rect,
                CornerRadius::same(6),
                BG_OBSIDIAN,
                Stroke::new(1.0, BORDER_HAIRLINE),
                StrokeKind::Inside,
            );
            ui.painter().text(
                pos2(badge_rect.center().x, badge_rect.center().y - 0.5),
                Align2::CENTER_CENTER,
                badge_text,
                FontId::proportional(10.0),
                TEXT_DIM,
            );
        }

        if response.clicked() {
            self.tab = tab;
        }
    }

    fn show_topbar(&mut self, ui: &mut egui::Ui) {
        let (title, subtitle) = match self.tab {
            Tab::Assistant => ("Assistant", self.status_detail.clone()),
            Tab::Coding => ("Coding", "Reserved for coding workflows".to_owned()),
            Tab::Connections => (
                "Connections",
                "Configure any OpenAI-compatible HTTP endpoint".to_owned(),
            ),
        };

        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(
                    RichText::new(title)
                        .size(19.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.label(RichText::new(&subtitle).size(11.5).color(TEXT_DIM));
            });

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if self.show_status_pill(ui) {
                    self.tab = Tab::Connections;
                }
                if self.tab == Tab::Assistant && !self.messages.is_empty() {
                    ui.add_space(6.0);
                    let clear_btn = egui::Button::new(
                        RichText::new("Clear").size(12.0).color(TEXT_SECONDARY),
                    )
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                    .corner_radius(CornerRadius::same(8))
                    .min_size(Vec2::new(58.0, 27.0));
                    if ui.add(clear_btn).clicked() {
                        self.clear_chat();
                    }
                }
            });
        });

        ui.add_space(12.0);
        let sep_rect = ui.available_rect_before_wrap();
        ui.painter().line_segment(
            [pos2(sep_rect.left(), sep_rect.top()), pos2(sep_rect.right(), sep_rect.top())],
            Stroke::new(1.0, BORDER_HAIRLINE),
        );
        ui.add_space(1.0);
    }

    fn show_status_pill(&self, ui: &mut egui::Ui) -> bool {
        let is_offline = self.active_config.preset.is_offline();
        let (dot_color, bg, border, fg) = if is_offline {
            (ACCENT_CYAN, ACCENT_BG_SOFT, ACCENT_BORDER_SOFT, ACCENT_TEXT)
        } else {
            (SUCCESS_DOT, SUCCESS_BG, SUCCESS_BORDER, SUCCESS_TEXT)
        };
        let text = if self.pending_swap.is_some() {
            "Reconnecting...".to_owned()
        } else {
            self.status_label.clone()
        };

        let response = Frame::new()
            .fill(bg)
            .stroke(Stroke::new(1.0, border))
            .corner_radius(CornerRadius::same(16))
            .inner_margin(Margin::symmetric(11, 5))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                    ui.painter()
                        .circle_filled(dot_rect.center(), 4.0, dot_color.gamma_multiply(0.22));
                    ui.painter()
                        .circle_filled(dot_rect.center(), 2.5, dot_color);
                    ui.label(RichText::new(text).size(11.5).color(fg));
                });
            })
            .response;

        response
            .interact(Sense::click())
            .on_hover_text("Click to manage provider connections")
            .clicked()
    }

    fn show_assistant(&mut self, ui: &mut egui::Ui) {
        let is_empty_state = !has_user_turn(&self.messages) && self.pending_chat.is_none();
        let is_busy = self.pending_chat.is_some() || self.pending_swap.is_some();
        let footer_reserve = if self.input_error.is_some() {
            126.0
        } else {
            106.0
        };
        let scroll_height = (ui.available_height() - footer_reserve).max(160.0);
        let latest_user_idx = latest_user_message_index(&self.messages);
        let latest_reply_idx = latest_assistant_or_error_index(&self.messages);

        let mut clicked_starter: Option<&'static str> = None;
        let mut copy_clicked: Option<(usize, String)> = None;
        let mut retry_prompt: Option<String> = None;
        let mut edit_prompt: Option<String> = None;

        let scroll_output = egui::ScrollArea::vertical()
            .id_salt("desktop_message_history")
            .max_height(scroll_height)
            .auto_shrink([false, false])
            .stick_to_bottom(!is_empty_state)
            .show(ui, |ui| {
                let total_width = ui.available_width();
                let column_width = total_width.min(CHAT_COLUMN_MAX_WIDTH);
                let side_pad = ((total_width - column_width) * 0.5).max(0.0);

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(side_pad);
                    ui.vertical(|ui| {
                        ui.set_width(column_width);
                        if is_empty_state {
                            let top_pad = ((scroll_height - 290.0) * 0.28).max(16.0);
                            ui.add_space(top_pad);
                            clicked_starter = self.show_empty_state(ui, column_width);
                        } else {
                            ui.add_space(18.0);
                            let max_bubble_width = (column_width * 0.78).clamp(240.0, 640.0);
                            for (index, message) in self.messages.iter().enumerate() {
                                let is_copied = self
                                    .copied_message
                                    .map(|(copied_idx, _)| copied_idx == index)
                                    .unwrap_or(false);
                                let can_edit = !is_busy && latest_user_idx == Some(index);
                                let retry_candidate = if !is_busy && latest_reply_idx == Some(index)
                                {
                                    previous_user_prompt(&self.messages, index)
                                } else {
                                    None
                                };
                                match show_message_bubble(
                                    ui,
                                    message,
                                    max_bubble_width,
                                    is_copied,
                                    can_edit,
                                    retry_candidate.is_some(),
                                ) {
                                    BubbleAction::None => {}
                                    BubbleAction::Copy => {
                                        copy_clicked = Some((index, message.content.clone()));
                                    }
                                    BubbleAction::Retry => {
                                        retry_prompt = retry_candidate;
                                    }
                                    BubbleAction::Edit => {
                                        edit_prompt = Some(message.content.clone());
                                    }
                                }
                                ui.add_space(14.0);
                            }

                            if self.pending_chat.is_some() {
                                show_thinking_bubble(ui);
                                ui.add_space(14.0);
                            }

                            let bottom_rect = ui.allocate_space(Vec2::new(0.0, 4.0)).1;
                            if self.scroll_to_bottom {
                                ui.scroll_to_rect(bottom_rect, Some(Align::BOTTOM));
                                self.scroll_to_bottom = false;
                            }
                        }
                    });
                });
            });

        let max_offset = (scroll_output.content_size.y - scroll_output.inner_rect.height()).max(0.0);
        let distance_from_bottom = (max_offset - scroll_output.state.clamped_offset().y).max(0.0);
        self.show_jump_to_bottom =
            !is_empty_state && max_offset > 12.0 && distance_from_bottom > 48.0;

        if self.show_jump_to_bottom {
            let btn_size = Vec2::new(92.0, 28.0);
            let anchor = pos2(
                scroll_output.inner_rect.center().x - btn_size.x * 0.5,
                scroll_output.inner_rect.bottom() - btn_size.y - 12.0,
            );
            egui::Area::new(Id::unique("jarvis_jump_to_bottom"))
                .order(egui::Order::Foreground)
                .fixed_pos(anchor)
                .show(ui.ctx(), |ui| {
                    let btn = egui::Button::new(
                        RichText::new("↓ Latest").size(11.5).color(ACCENT_TEXT),
                    )
                    .fill(BG_SURFACE_ELEVATED)
                    .stroke(Stroke::new(1.0, ACCENT_BORDER_SOFT))
                    .corner_radius(CornerRadius::same(14))
                    .min_size(btn_size);
                    if ui.add(btn).on_hover_text("Scroll to latest message").clicked() {
                        self.scroll_to_bottom = true;
                        self.show_jump_to_bottom = false;
                    }
                });
        }

        if let Some((idx, text)) = copy_clicked {
            ui.ctx().copy_text(text);
            self.copied_message = Some((idx, Instant::now()));
        }
        if let Some(prompt) = edit_prompt {
            self.input = prompt;
            self.input_error = None;
            self.focus_composer = true;
        }
        if let Some(prompt) = retry_prompt {
            self.input_error = None;
            self.submit_text(prompt);
        }
        if let Some(prompt) = clicked_starter {
            self.send_starter_prompt(prompt);
        }

        ui.add_space(8.0);
        self.show_composer(ui);
    }

    fn show_empty_state(&self, ui: &mut egui::Ui, column_width: f32) -> Option<&'static str> {
        let mut clicked = None;
        ui.vertical_centered(|ui| {
            let (emblem_rect, _) = ui.allocate_exact_size(Vec2::splat(64.0), Sense::hover());
            paint_core_emblem(ui.painter(), emblem_rect.center(), 27.0, true);

            ui.add_space(14.0);
            ui.label(
                RichText::new("How can I help today?")
                    .size(24.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.add_space(4.0);
            let subtitle = if self.active_config.preset.is_offline() {
                "Running in Offline Echo mode — local responses, no network needed.".to_owned()
            } else {
                format!("Connected to {}", self.status_label)
            };
            ui.label(RichText::new(subtitle).size(13.0).color(TEXT_SECONDARY));

            ui.add_space(26.0);

            let grid_width = column_width.min(600.0);
            let gap = 10.0;
            let chip_width = ((grid_width - gap) * 0.5).max(160.0);

            for pair in STARTER_PROMPTS.chunks(2) {
                ui.allocate_ui_with_layout(
                    Vec2::new(grid_width, 46.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        ui.spacing_mut().item_spacing.x = gap;
                        for prompt in pair {
                            if show_starter_chip(ui, prompt, chip_width) {
                                clicked = Some(*prompt);
                            }
                        }
                    },
                );
                ui.add_space(gap);
            }
        });
        clicked
    }

    fn show_composer(&mut self, ui: &mut egui::Ui) {
        let total_width = ui.available_width();
        let column_width = total_width.min(CHAT_COLUMN_MAX_WIDTH);
        let side_pad = ((total_width - column_width) * 0.5).max(0.0);
        let is_busy = self.pending_chat.is_some() || self.pending_swap.is_some();
        let composer_id = Id::unique("jarvis_composer_input");
        let had_focus = ui.memory(|m| m.has_focus(composer_id));

        // Intercept bare Enter before TextEdit consumes it so Shift+Enter inserts a newline.
        let mut send_from_enter = false;
        if had_focus && !is_busy {
            send_from_enter = ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter));
            // Up arrow when empty recalls the most recent user message.
            if self.input.is_empty()
                && ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::ArrowUp))
            {
                if let Some(last_idx) = latest_user_message_index(&self.messages) {
                    self.input = self.messages[last_idx].content.clone();
                    self.input_error = None;
                }
            }
        }

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(side_pad);
            ui.allocate_ui_with_layout(
                Vec2::new(column_width, ui.available_height()),
                Layout::top_down(Align::Min),
                |ui| {
                    if let Some(error) = &self.input_error {
                        ui.label(RichText::new(error).size(11.5).color(ERROR_TEXT));
                        ui.add_space(4.0);
                    }

                    let inner_width = column_width - 24.0;
                    let send_width = 88.0;
                    let text_width = (inner_width - send_width - 12.0).max(140.0);

                    let border_stroke = if had_focus {
                        Stroke::new(1.0, ACCENT_CYAN)
                    } else {
                        Stroke::new(1.0, BORDER_STRONG)
                    };

                    let frame_response = Frame::new()
                        .fill(BG_COMPOSER)
                        .stroke(border_stroke)
                        .corner_radius(CornerRadius::same(14))
                        .inner_margin(Margin::symmetric(12, 9))
                        .show(ui, |ui| {
                            let mut send_clicked = false;
                            ui.with_layout(Layout::left_to_right(Align::Max), |ui| {
                                ui.spacing_mut().item_spacing.x = 10.0;
                                let edit = egui::TextEdit::multiline(&mut self.input)
                                    .id(composer_id)
                                    .frame(Frame::NONE)
                                    .margin(Margin::symmetric(2, 7))
                                    .desired_rows(1)
                                    .desired_width(text_width)
                                    .hint_text(
                                        RichText::new("Message J.A.R.V.I.S...")
                                            .color(TEXT_DIM),
                                    );
                                let input_response = ui.add(edit);
                                if self.focus_composer {
                                    input_response.request_focus();
                                    self.focus_composer = false;
                                }
                                if input_response.changed() {
                                    self.input_error = None;
                                }

                                send_clicked = show_send_button(ui, is_busy, send_width);
                            });
                            send_clicked
                        });

                    if had_focus {
                        // Subtle outer cyan glow ring around the focused composer card.
                        let glow_rect = frame_response.response.rect.expand(2.0);
                        ui.painter().rect_stroke(
                            glow_rect,
                            CornerRadius::same(16),
                            Stroke::new(2.5, ACCENT_CYAN.gamma_multiply(0.18)),
                            StrokeKind::Outside,
                        );
                    }

                    ui.add_space(7.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Enter to send · Shift+Enter for newline")
                                .size(11.0)
                                .color(TEXT_DIM),
                        );
                        if !self.input.is_empty() {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format_char_count(&self.input))
                                        .size(11.0)
                                        .color(TEXT_DIM),
                                );
                            });
                        }
                    });

                    if (frame_response.inner || send_from_enter) && !is_busy {
                        self.send_message();
                    }
                },
            );
        });
    }

    fn show_coding(&self, ui: &mut egui::Ui) {
        ui.add_space(48.0);
        ui.vertical_centered(|ui| {
            Frame::new()
                .fill(BG_SURFACE)
                .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                .corner_radius(CornerRadius::same(16))
                .inner_margin(Margin::symmetric(44, 38))
                .show(ui, |ui| {
                    ui.set_max_width(480.0);
                    ui.vertical_centered(|ui| {
                        let (rect, _) = ui.allocate_exact_size(Vec2::splat(44.0), Sense::hover());
                        paint_core_emblem(ui.painter(), rect.center(), 18.0, false);
                        ui.add_space(12.0);
                        ui.label(
                            RichText::new("CODING WORKSPACE")
                                .size(10.5)
                                .strong()
                                .color(ACCENT_CYAN),
                        );
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new("Coming next")
                                .size(24.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(
                                "This workspace is reserved for a future coding assistant.",
                            )
                            .size(13.0)
                            .color(TEXT_SECONDARY),
                        );
                    });
                });
        });
    }

    fn show_connections(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("connections_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_space(20.0);
                let total_width = ui.available_width();
                let form_width = total_width.min(720.0);
                let side_pad = ((total_width - form_width) * 0.5).max(0.0);

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(side_pad);
                    ui.allocate_ui_with_layout(
                        Vec2::new(form_width, ui.available_height()),
                        Layout::top_down(Align::Min),
                        |ui| {
                            self.show_connections_form(ui, form_width);
                        },
                    );
                });
                ui.add_space(20.0);
            });
    }

    fn show_connections_form(&mut self, ui: &mut egui::Ui, form_width: f32) {
        // Connection configuration card.
        Frame::new()
            .fill(BG_SURFACE)
            .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::symmetric(24, 22))
            .show(ui, |ui| {
                ui.set_max_width(form_width);
                ui.label(
                    RichText::new("Provider Settings")
                        .size(15.5)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.add_space(2.0);
                ui.label(
                    RichText::new(
                        "Switch between local or OpenAI-compatible HTTP providers without restarting.",
                    )
                    .size(12.0)
                    .color(TEXT_SECONDARY),
                );
                ui.add_space(18.0);

                // Provider Preset selector.
                ui.label(RichText::new("Provider Preset").size(12.0).color(TEXT_SECONDARY));
                ui.add_space(4.0);
                let mut selected = self.draft_config.preset;
                egui::ComboBox::from_id_salt("provider_preset_combo")
                    .width((form_width - 48.0).min(360.0))
                    .selected_text(selected.label())
                    .show_ui(ui, |ui| {
                        for preset in ProviderPreset::ALL {
                            ui.selectable_value(&mut selected, preset, preset.label());
                        }
                    });
                if selected != self.draft_config.preset {
                    self.select_preset(selected);
                }

                ui.add_space(14.0);
                let is_offline = self.draft_config.preset.is_offline();
                let field_width = (form_width - 48.0).max(200.0);

                ui.add_enabled_ui(!is_offline, |ui| {
                    // Base URL.
                    ui.label(RichText::new("Base URL").size(12.0).color(TEXT_SECONDARY));
                    ui.add_space(4.0);
                    ui.add(
                        egui::TextEdit::singleline(&mut self.draft_config.base_url)
                            .desired_width(field_width)
                            .margin(Margin::symmetric(10, 8))
                            .hint_text("http://localhost:1234/v1"),
                    );
                    ui.label(
                        RichText::new(
                            "HTTP endpoints only (std client; no TLS). Supports LM Studio, Ollama, vLLM, llama.cpp.",
                        )
                        .size(11.0)
                        .color(TEXT_DIM),
                    );

                    ui.add_space(14.0);

                    // Model override.
                    ui.label(
                        RichText::new("Model (optional override)")
                            .size(12.0)
                            .color(TEXT_SECONDARY),
                    );
                    ui.add_space(4.0);
                    ui.add(
                        egui::TextEdit::singleline(&mut self.draft_config.model)
                            .desired_width(field_width)
                            .margin(Margin::symmetric(10, 8))
                            .hint_text("Leave blank to use the server's loaded/default model"),
                    );

                    ui.add_space(14.0);

                    // API Key (masked).
                    ui.label(
                        RichText::new("API Key (optional)")
                            .size(12.0)
                            .color(TEXT_SECONDARY),
                    );
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let key_width = (field_width - 68.0).max(160.0);
                        ui.add(
                            egui::TextEdit::singleline(&mut self.draft_config.api_key)
                                .password(!self.reveal_api_key)
                                .desired_width(key_width)
                                .margin(Margin::symmetric(10, 8))
                                .hint_text("Sent as Authorization: Bearer <key>"),
                        );
                        let toggle_label = if self.reveal_api_key { "Hide" } else { "Show" };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(toggle_label).size(12.0).color(TEXT_SECONDARY),
                                )
                                .fill(BG_SURFACE_ELEVATED)
                                .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                                .min_size(Vec2::new(58.0, 32.0)),
                            )
                            .clicked()
                        {
                            self.reveal_api_key = !self.reveal_api_key;
                        }
                    });

                    ui.add_space(12.0);
                    ui.checkbox(
                        &mut self.draft_config.thinking,
                        RichText::new("Enable <|think|> system marker")
                            .size(12.0)
                            .color(TEXT_SECONDARY),
                    );
                });

                if is_offline {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(
                            "Offline Echo replies locally by echoing your message with no network calls.",
                        )
                        .size(12.0)
                        .color(ACCENT_TEXT),
                    );
                }

                ui.add_space(18.0);
                ui.horizontal(|ui| {
                    let swapping = self.pending_swap.is_some();
                    let apply_label = if swapping {
                        "Applying..."
                    } else {
                        "Apply / Reconnect"
                    };
                    let apply_btn = egui::Button::new(
                        RichText::new(apply_label)
                            .size(12.5)
                            .strong()
                            .color(Color32::from_rgb(5, 16, 26)),
                    )
                    .fill(if swapping {
                        BG_SURFACE_ELEVATED
                    } else {
                        ACCENT_CYAN
                    })
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(9))
                    .min_size(Vec2::new(148.0, 34.0));
                    if ui.add_enabled(!swapping, apply_btn).clicked() {
                        self.apply_connection();
                    }

                    let testing = self.pending_test.is_some();
                    let test_btn = egui::Button::new(
                        RichText::new(if testing {
                            "Testing..."
                        } else {
                            "Test Connection"
                        })
                        .size(12.5)
                        .color(TEXT_PRIMARY),
                    )
                    .fill(BG_SURFACE_ELEVATED)
                    .stroke(Stroke::new(1.0, BORDER_STRONG))
                    .corner_radius(CornerRadius::same(9))
                    .min_size(Vec2::new(136.0, 34.0));
                    if ui.add_enabled(!testing, test_btn).clicked() {
                        self.test_connection();
                    }
                    if testing {
                        ui.add(egui::Spinner::new().size(15.0).color(ACCENT_CYAN));
                    }
                });

                if let Some(feedback) = &self.connection_feedback {
                    ui.add_space(14.0);
                    let (bg, border, fg, text) = match feedback {
                        FeedbackState::Success(msg) => {
                            (SUCCESS_BG, SUCCESS_BORDER, SUCCESS_TEXT, msg.as_str())
                        }
                        FeedbackState::Error(msg) => {
                            (BG_ERROR_BUBBLE, STROKE_ERROR_BUBBLE, ERROR_TEXT, msg.as_str())
                        }
                    };
                    Frame::new()
                        .fill(bg)
                        .stroke(Stroke::new(1.0, border))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(12, 9))
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(RichText::new(text).size(12.0).color(fg)).wrap(),
                            );
                        });
                }

                if !self.discovered_models.is_empty() {
                    ui.add_space(12.0);
                    ui.label(
                        RichText::new("Discovered models (click to fill Model override)")
                            .size(11.5)
                            .color(TEXT_DIM),
                    );
                    ui.add_space(4.0);
                    let mut chosen = None;
                    ui.horizontal_wrapped(|ui| {
                        for model_id in &self.discovered_models {
                            let is_selected = self.draft_config.model.trim() == model_id;
                            let chip = egui::Button::new(
                                RichText::new(model_id).size(11.5).color(if is_selected {
                                    Color32::from_rgb(5, 16, 26)
                                } else {
                                    ACCENT_TEXT
                                }),
                            )
                            .fill(if is_selected {
                                ACCENT_CYAN
                            } else {
                                ACCENT_BG_SOFT
                            })
                            .stroke(Stroke::new(1.0, ACCENT_BORDER_SOFT))
                            .corner_radius(CornerRadius::same(16));
                            if ui.add(chip).clicked() {
                                chosen = Some(model_id.clone());
                            }
                        }
                    });
                    if let Some(model_id) = chosen {
                        self.draft_config.model = model_id;
                    }
                }
            });

        ui.add_space(14.0);

        // Active connection summary card.
        Frame::new()
            .fill(BG_SURFACE)
            .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::symmetric(24, 16))
            .show(ui, |ui| {
                ui.set_max_width(form_width);
                ui.label(
                    RichText::new("Active Connection")
                        .size(13.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!("Provider: {}", self.active_config.preset.label()))
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                ui.label(
                    RichText::new(format!("Status: {}", self.status_detail))
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                if !self.active_config.preset.is_offline() {
                    let model_display = if self.active_config.model.trim().is_empty() {
                        "server default"
                    } else {
                        self.active_config.model.trim()
                    };
                    ui.label(
                        RichText::new(format!("Model: {model_display}"))
                            .size(12.0)
                            .color(TEXT_SECONDARY),
                    );
                }
            });
    }
}

fn has_user_turn(messages: &[DisplayMessage]) -> bool {
    messages.iter().any(|m| m.role == MessageRole::User)
}

fn show_starter_chip(ui: &mut egui::Ui, prompt: &str, width: f32) -> bool {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 46.0), Sense::click());
    let (bg, border, text_color) = if response.hovered() {
        (BG_NAV_ACTIVE, ACCENT_BORDER_SOFT, TEXT_PRIMARY)
    } else {
        (BG_SURFACE, BORDER_HAIRLINE, TEXT_SECONDARY)
    };
    ui.painter()
        .rect(rect, CornerRadius::same(11), bg, Stroke::new(1.0, border), StrokeKind::Inside);
    ui.painter().text(
        pos2(rect.left() + 14.0, rect.center().y),
        Align2::LEFT_CENTER,
        prompt,
        FontId::proportional(12.5),
        text_color,
    );
    let arrow_color = if response.hovered() {
        ACCENT_CYAN
    } else {
        TEXT_DIM
    };
    ui.painter().text(
        pos2(rect.right() - 12.0, rect.center().y),
        Align2::RIGHT_CENTER,
        "→",
        FontId::proportional(13.0),
        arrow_color,
    );
    response.clicked()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BubbleAction {
    None,
    Copy,
    Retry,
    Edit,
}

fn latest_user_message_index(messages: &[DisplayMessage]) -> Option<usize> {
    messages.iter().rposition(|m| m.role == MessageRole::User)
}

fn latest_assistant_or_error_index(messages: &[DisplayMessage]) -> Option<usize> {
    messages
        .iter()
        .rposition(|m| matches!(m.role, MessageRole::Assistant | MessageRole::Error))
}

fn previous_user_prompt(messages: &[DisplayMessage], before_index: usize) -> Option<String> {
    messages
        .get(..before_index)?
        .iter()
        .rev()
        .find(|m| m.role == MessageRole::User)
        .map(|m| m.content.clone())
}

fn format_char_count(text: &str) -> String {
    let count = text.chars().count();
    if count == 1 {
        "1 char".to_owned()
    } else {
        format!("{count} chars")
    }
}

fn show_message_bubble(
    ui: &mut egui::Ui,
    message: &DisplayMessage,
    max_width: f32,
    is_copied: bool,
    can_edit: bool,
    can_retry: bool,
) -> BubbleAction {
    let mut action = BubbleAction::None;

    match message.role {
        MessageRole::User => {
            ui.with_layout(Layout::top_down(Align::Max), |ui| {
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (avatar_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(22.0), Sense::hover());
                        paint_user_avatar(ui.painter(), avatar_rect.center());
                        ui.label(
                            RichText::new("You")
                                .size(11.5)
                                .strong()
                                .color(ACCENT_TEXT),
                        );
                        ui.label(
                            RichText::new(&message.timestamp)
                                .size(10.5)
                                .color(TEXT_DIM),
                        );
                    });
                });
                ui.add_space(4.0);
                Frame::new()
                    .fill(BG_USER_BUBBLE)
                    .stroke(Stroke::new(1.0, STROKE_USER_BUBBLE))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(Margin::symmetric(16, 12))
                    .show(ui, |ui| {
                        ui.set_max_width(max_width);
                        ui.with_layout(Layout::top_down(Align::Min), |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&message.content)
                                        .size(13.5)
                                        .line_height(Some(20.5))
                                        .color(Color32::from_rgb(241, 247, 255)),
                                )
                                .wrap()
                                .selectable(true),
                            );
                        });
                    });
                if can_edit {
                    let edit_btn = egui::Button::new(
                        RichText::new("Edit").size(10.5).color(TEXT_DIM),
                    )
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(6))
                    .min_size(Vec2::new(38.0, 20.0));
                    if ui
                        .add(edit_btn)
                        .on_hover_text("Load message into composer")
                        .clicked()
                    {
                        action = BubbleAction::Edit;
                    }
                }
            });
        }
        MessageRole::Assistant | MessageRole::Error => {
            let is_error = message.role == MessageRole::Error;
            let (label, label_color, fill, stroke, text_color) = if is_error {
                (
                    "Error",
                    ERROR_TEXT,
                    BG_ERROR_BUBBLE,
                    Stroke::new(1.0, STROKE_ERROR_BUBBLE),
                    ERROR_TEXT,
                )
            } else {
                (
                    "J.A.R.V.I.S.",
                    TEXT_PRIMARY,
                    BG_ASSISTANT_BUBBLE,
                    Stroke::new(1.0, STROKE_ASSISTANT_BUBBLE),
                    TEXT_PRIMARY,
                )
            };

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                // Left role avatar column.
                ui.allocate_ui_with_layout(
                    Vec2::new(26.0, 26.0),
                    Layout::top_down(Align::Center),
                    |ui| {
                        let (avatar_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(26.0), Sense::hover());
                        if is_error {
                            paint_error_avatar(ui.painter(), avatar_rect.center());
                        } else {
                            paint_core_emblem(ui.painter(), avatar_rect.center(), 11.5, false);
                        }
                    },
                );

                // Message column.
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 4.0;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(label).size(11.5).strong().color(label_color));
                        ui.label(
                            RichText::new(&message.timestamp)
                                .size(10.5)
                                .color(TEXT_DIM),
                        );
                    });

                    Frame::new()
                        .fill(fill)
                        .stroke(stroke)
                        .corner_radius(CornerRadius::same(14))
                        .inner_margin(Margin::symmetric(16, 12))
                        .show(ui, |ui| {
                            ui.set_max_width(max_width);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&message.content)
                                        .size(13.5)
                                        .line_height(Some(20.5))
                                        .color(text_color),
                                )
                                .wrap()
                                .selectable(true),
                            );
                        });

                    if !is_error || can_retry {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            if !is_error {
                                let copy_label = if is_copied { "Copied" } else { "Copy" };
                                let copy_color = if is_copied { ACCENT_CYAN } else { TEXT_DIM };
                                let btn = egui::Button::new(
                                    RichText::new(copy_label).size(10.5).color(copy_color),
                                )
                                .fill(Color32::TRANSPARENT)
                                .stroke(Stroke::new(
                                    1.0,
                                    if is_copied {
                                        ACCENT_BORDER_SOFT
                                    } else {
                                        Color32::TRANSPARENT
                                    },
                                ))
                                .corner_radius(CornerRadius::same(6))
                                .min_size(Vec2::new(44.0, 20.0));
                                if ui.add(btn).on_hover_text("Copy response").clicked() {
                                    action = BubbleAction::Copy;
                                }
                            }
                            if can_retry {
                                let retry_btn = egui::Button::new(
                                    RichText::new("Retry").size(10.5).color(TEXT_DIM),
                                )
                                .fill(Color32::TRANSPARENT)
                                .stroke(Stroke::NONE)
                                .corner_radius(CornerRadius::same(6))
                                .min_size(Vec2::new(42.0, 20.0));
                                if ui
                                    .add(retry_btn)
                                    .on_hover_text("Resend previous user prompt")
                                    .clicked()
                                {
                                    action = BubbleAction::Retry;
                                }
                            }
                        });
                    }
                });
            });
        }
    }

    action
}

fn show_thinking_bubble(ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        let (avatar_rect, _) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::hover());
        paint_core_emblem(ui.painter(), avatar_rect.center(), 11.5, true);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            ui.label(
                RichText::new("J.A.R.V.I.S.")
                    .size(11.5)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            Frame::new()
                .fill(BG_ASSISTANT_BUBBLE)
                .stroke(Stroke::new(1.0, STROKE_ASSISTANT_BUBBLE))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::symmetric(16, 12))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(egui::Spinner::new().size(13.0).color(ACCENT_CYAN));
                        ui.label(
                            RichText::new("Thinking...")
                                .size(13.0)
                                .italics()
                                .color(TEXT_SECONDARY),
                        );
                    });
                });
        });
    });
}

fn show_send_button(ui: &mut egui::Ui, is_busy: bool, width: f32) -> bool {
    let (fill, text_color, label) = if is_busy {
        (BG_SURFACE_ELEVATED, TEXT_DIM, "Sending...")
    } else {
        (ACCENT_BLUE, Color32::from_rgb(245, 251, 255), "Send")
    };
    let stroke = if is_busy {
        Stroke::new(1.0, BORDER_HAIRLINE)
    } else {
        Stroke::new(1.0, ACCENT_CYAN.gamma_multiply(0.5))
    };
    let button = egui::Button::new(RichText::new(label).size(12.5).strong().color(text_color))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(9))
        .min_size(Vec2::new(width, 32.0));
    ui.add_enabled(!is_busy, button).clicked()
}

/// Custom-painted restrained geometric arc/core emblem for J.A.R.V.I.S.
fn paint_core_emblem(painter: &Painter, center: egui::Pos2, radius: f32, glow: bool) {
    if glow {
        painter.circle_filled(center, radius * 1.18, ACCENT_CYAN.gamma_multiply(0.08));
        painter.circle_filled(center, radius * 0.85, ACCENT_BLUE.gamma_multiply(0.10));
    }

    // Subtle dark backing disc.
    painter.circle_filled(center, radius * 0.92, Color32::from_rgb(13, 19, 30));

    // Outer segmented arc ring (3 balanced cyan arcs).
    let outer_r = radius * 0.92;
    let outer_stroke = Stroke::new((radius * 0.11).clamp(1.2, 2.6), ACCENT_CYAN);
    let dim_stroke = Stroke::new((radius * 0.08).clamp(1.0, 1.8), ACCENT_BORDER_SOFT);
    painter.circle_stroke(center, outer_r, dim_stroke);
    for i in 0..3 {
        let start = i as f32 * (TAU / 3.0) - PI * 0.5 + 0.18;
        let end = start + (TAU / 3.0) - 0.52;
        paint_arc(painter, center, outer_r, start, end, 14, outer_stroke);
    }

    // Inner ring.
    let inner_r = radius * 0.56;
    let inner_stroke = Stroke::new(
        (radius * 0.09).clamp(1.0, 2.0),
        ACCENT_BLUE.gamma_multiply(0.85),
    );
    painter.circle_stroke(center, inner_r, inner_stroke);

    // Core dot.
    painter.circle_filled(center, (radius * 0.24).max(2.0), ACCENT_CYAN);
    painter.circle_filled(
        center,
        (radius * 0.11).max(1.0),
        Color32::from_rgb(230, 248, 255),
    );
}

fn paint_arc(
    painter: &Painter,
    center: egui::Pos2,
    radius: f32,
    start_angle: f32,
    end_angle: f32,
    segments: usize,
    stroke: Stroke,
) {
    let points: Vec<egui::Pos2> = (0..=segments)
        .map(|i| {
            let t = i as f32 / segments as f32;
            let angle = start_angle + (end_angle - start_angle) * t;
            pos2(center.x + radius * angle.cos(), center.y + radius * angle.sin())
        })
        .collect();
    painter.add(egui::Shape::line(points, stroke));
}

fn paint_user_avatar(painter: &Painter, center: egui::Pos2) {
    painter.circle_filled(center, 10.5, BG_USER_BUBBLE);
    painter.circle_stroke(center, 10.5, Stroke::new(1.0, STROKE_USER_BUBBLE));
    painter.text(
        center,
        Align2::CENTER_CENTER,
        "Y",
        FontId::proportional(10.5),
        ACCENT_TEXT,
    );
}

fn paint_error_avatar(painter: &Painter, center: egui::Pos2) {
    painter.circle_filled(center, 11.5, BG_ERROR_BUBBLE);
    painter.circle_stroke(center, 11.5, Stroke::new(1.0, STROKE_ERROR_BUBBLE));
    painter.text(
        center,
        Align2::CENTER_CENTER,
        "!",
        FontId::proportional(12.5),
        ERROR_TEXT,
    );
}

fn paint_nav_icon(painter: &Painter, tab: Tab, center: egui::Pos2, color: Color32) {
    let stroke = Stroke::new(1.3, color);
    match tab {
        Tab::Assistant => {
            let r = Rect::from_center_size(center, Vec2::new(12.0, 9.5));
            painter.rect_stroke(r, CornerRadius::same(3), stroke, StrokeKind::Inside);
            painter.circle_filled(pos2(center.x - 2.5, center.y), 1.0, color);
            painter.circle_filled(pos2(center.x + 2.5, center.y), 1.0, color);
        }
        Tab::Coding => {
            painter.line_segment(
                [pos2(center.x - 2.0, center.y - 3.5), pos2(center.x - 5.5, center.y)],
                stroke,
            );
            painter.line_segment(
                [pos2(center.x - 5.5, center.y), pos2(center.x - 2.0, center.y + 3.5)],
                stroke,
            );
            painter.line_segment(
                [pos2(center.x + 2.0, center.y - 3.5), pos2(center.x + 5.5, center.y)],
                stroke,
            );
            painter.line_segment(
                [pos2(center.x + 5.5, center.y), pos2(center.x + 2.0, center.y + 3.5)],
                stroke,
            );
        }
        Tab::Connections => {
            painter.circle_stroke(center, 5.2, stroke);
            painter.circle_filled(center, 1.8, color);
        }
    }
}

fn current_timestamp_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_timestamp_utc(secs)
}

fn format_timestamp_utc(secs_since_epoch: u64) -> String {
    let secs_in_day = secs_since_epoch % 86_400;
    let hours = secs_in_day / 3_600;
    let minutes = (secs_in_day % 3_600) / 60;
    format!("{hours:02}:{minutes:02} UTC")
}

fn truncate_with_ellipsis(input: &str, max_chars: usize) -> String {
    let count = input.chars().count();
    if count <= max_chars || max_chars <= 1 {
        input.to_owned()
    } else {
        let mut out: String = input.chars().take(max_chars - 1).collect();
        out.push('…');
        out
    }
}

impl eframe::App for DesktopApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_events();

        if self.tab == Tab::Assistant
            && ui.input_mut(|i| {
                i.consume_key(Modifiers::COMMAND, Key::L)
                    || i.consume_key(Modifiers::COMMAND, Key::N)
            })
        {
            self.clear_chat();
        }

        let sidebar_frame = Frame::new()
            .fill(BG_OBSIDIAN)
            .stroke(Stroke::NONE)
            .inner_margin(Margin::symmetric(14, 14));
        egui::Panel::left("jarvis_sidebar")
            .resizable(false)
            .exact_size(SIDEBAR_WIDTH)
            .frame(sidebar_frame)
            .show(ui, |ui| {
                // Crisp 1 px hairline separating sidebar from main canvas.
                let rect = ui.max_rect();
                ui.painter().line_segment(
                    [pos2(rect.right() + 14.0, rect.top() - 14.0), pos2(rect.right() + 14.0, rect.bottom() + 14.0)],
                    Stroke::new(1.0, BORDER_HAIRLINE),
                );
                self.show_sidebar(ui);
            });

        let central_frame = Frame::new()
            .fill(BG_CANVAS)
            .inner_margin(Margin::symmetric(24, 16));
        egui::CentralPanel::default()
            .frame(central_frame)
            .show(ui, |ui| {
                self.show_topbar(ui);
                match self.tab {
                    Tab::Assistant => self.show_assistant(ui),
                    Tab::Coding => self.show_coding(ui),
                    Tab::Connections => self.show_connections(ui),
                }
            });

        if self.pending_chat.is_some()
            || self.pending_swap.is_some()
            || self.pending_test.is_some()
            || self.copied_message.is_some()
        {
            ui.ctx().request_repaint_after(REPAINT_INTERVAL);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_formatter_uses_utc_hh_mm() {
        assert_eq!(format_timestamp_utc(0), "00:00 UTC");
        assert_eq!(format_timestamp_utc(13 * 3600 + 45 * 60 + 9), "13:45 UTC");
        assert_eq!(format_timestamp_utc(86_400 + 5 * 60), "00:05 UTC");
    }

    #[test]
    fn has_user_turn_ignores_greeting_only() {
        let greeting_only = vec![DisplayMessage {
            role: MessageRole::Assistant,
            content: "Hello!".to_owned(),
            timestamp: "00:00 UTC".to_owned(),
        }];
        assert!(!has_user_turn(&greeting_only));

        let with_user = vec![
            DisplayMessage {
                role: MessageRole::Assistant,
                content: "Hello!".to_owned(),
                timestamp: "00:00 UTC".to_owned(),
            },
            DisplayMessage {
                role: MessageRole::User,
                content: "Hi".to_owned(),
                timestamp: "00:01 UTC".to_owned(),
            },
        ];
        assert!(has_user_turn(&with_user));
    }

    #[test]
    fn truncate_with_ellipsis_handles_bounds() {
        assert_eq!(truncate_with_ellipsis("Ollama", 12), "Ollama");
        assert_eq!(truncate_with_ellipsis("very-long-model-name", 10), "very-long…");
    }

    #[test]
    fn message_helpers_find_latest_and_previous_user_prompt() {
        let messages = vec![
            DisplayMessage {
                role: MessageRole::Assistant,
                content: "Welcome".to_owned(),
                timestamp: "00:00 UTC".to_owned(),
            },
            DisplayMessage {
                role: MessageRole::User,
                content: "First question".to_owned(),
                timestamp: "00:01 UTC".to_owned(),
            },
            DisplayMessage {
                role: MessageRole::Assistant,
                content: "First answer".to_owned(),
                timestamp: "00:02 UTC".to_owned(),
            },
            DisplayMessage {
                role: MessageRole::User,
                content: "Second question".to_owned(),
                timestamp: "00:03 UTC".to_owned(),
            },
            DisplayMessage {
                role: MessageRole::Error,
                content: "Timeout".to_owned(),
                timestamp: "00:04 UTC".to_owned(),
            },
        ];

        assert_eq!(latest_user_message_index(&messages), Some(3));
        assert_eq!(latest_assistant_or_error_index(&messages), Some(4));
        assert_eq!(
            previous_user_prompt(&messages, 4).as_deref(),
            Some("Second question")
        );
        assert_eq!(previous_user_prompt(&messages, 0), None);
    }

    #[test]
    fn char_counter_formats_singular_and_plural() {
        assert_eq!(format_char_count("a"), "1 char");
        assert_eq!(format_char_count("hello"), "5 chars");
    }
}
