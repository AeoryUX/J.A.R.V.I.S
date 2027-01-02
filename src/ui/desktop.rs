//! Native desktop presentation for the J.A.R.V.I.S. chat service.
//!
//! The UI owns only presentation state. A worker thread owns the active
//! `ChatService`, so provider network calls never run on eframe's UI thread.
//! Connection changes are swapped live inside the worker without restarting.

use std::f32::consts::{PI, TAU};
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use eframe::egui::{
    self, pos2, Align, Align2, Color32, CornerRadius, FontId, Frame, Id, Key, Layout, Margin,
    Modifiers, Painter, Rect, RichText, Sense, Stroke, StrokeKind, Vec2,
};

use crate::core::chat::{ChatError, ChatProvider, ChatService, Message, StreamCompletion};
use crate::core::config;
use crate::core::memory::{
    self, DesktopHistory, NoteContext, StoredMessage, StoredMessageRole, VaultNote,
};
use crate::providers::openai_compat::{
    CompatibilityReport, CompatibilityStatus, ConnectionConfig, OpenAiCompatProvider,
    ProviderPreset, ReasoningEffort, DEFAULT_SYSTEM_PROMPT,
};
use crate::ui::cli::EchoProvider;

const REPAINT_INTERVAL: Duration = Duration::from_millis(50);
const BOOT_DURATION: Duration = Duration::from_secs(5);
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
    fn run_chat_stream(
        &mut self,
        messages: Vec<Message>,
        on_delta: &mut dyn FnMut(String),
        cancel: Arc<AtomicBool>,
    ) -> Result<StreamCompletion, ChatError>;
}

impl<P: ChatProvider + Send> ChatRunner for ChatService<P> {
    fn run_chat_stream(
        &mut self,
        messages: Vec<Message>,
        on_delta: &mut dyn FnMut(String),
        cancel: Arc<AtomicBool>,
    ) -> Result<StreamCompletion, ChatError> {
        self.chat_stream_with_messages(messages, on_delta, cancel)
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
                WorkerCommand::Chat {
                    request_id,
                    target,
                    messages,
                    cancel,
                } => {
                    if worker_event_tx
                        .send(WorkerEvent::Started { request_id, target })
                        .is_err()
                    {
                        break;
                    }
                    let started = Instant::now();
                    let mut chars = 0usize;
                    let result = {
                        let callback_event_tx = worker_event_tx.clone();
                        let callback_cancel = cancel.clone();
                        let mut callback = |text: String| {
                            chars += text.chars().count();
                            if callback_event_tx
                                .send(WorkerEvent::Delta {
                                    request_id,
                                    target,
                                    text,
                                })
                                .is_err()
                            {
                                callback_cancel.store(true, Ordering::Relaxed);
                            }
                        };
                        runner.run_chat_stream(messages, &mut callback, cancel.clone())
                    };
                    let cancelled = cancel.load(Ordering::Relaxed);
                    let event = match result {
                        Ok(completion) if completion.cancelled || cancelled => {
                            WorkerEvent::Cancelled { request_id, target }
                        }
                        Ok(_) => WorkerEvent::Finished {
                            request_id,
                            target,
                            elapsed_ms: started.elapsed().as_millis() as u64,
                            chars,
                        },
                        Err(_) if cancelled => WorkerEvent::Cancelled { request_id, target },
                        Err(error) => WorkerEvent::Error {
                            request_id,
                            target,
                            message: error.to_string(),
                        },
                    };
                    if worker_event_tx.send(event).is_err() {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RequestTarget {
    Assistant,
    Coding,
}

enum WorkerCommand {
    Chat {
        request_id: u64,
        target: RequestTarget,
        messages: Vec<Message>,
        cancel: Arc<AtomicBool>,
    },
    SwapProvider {
        id: u64,
        config: ConnectionConfig,
    },
}

enum WorkerEvent {
    Started {
        request_id: u64,
        target: RequestTarget,
    },
    Delta {
        request_id: u64,
        target: RequestTarget,
        text: String,
    },
    Finished {
        request_id: u64,
        target: RequestTarget,
        elapsed_ms: u64,
        chars: usize,
    },
    Cancelled {
        request_id: u64,
        target: RequestTarget,
    },
    Error {
        request_id: u64,
        target: RequestTarget,
        message: String,
    },
    ProviderSwapped {
        id: u64,
        config: ConnectionConfig,
    },
    TestResult {
        id: u64,
        result: Result<Vec<String>, ChatError>,
    },
    CompatibilityResult {
        id: u64,
        report: CompatibilityReport,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Assistant,
    Coding,
    Memory,
    Skills,
    Connections,
}

#[derive(Clone, Copy)]
enum SkillProbe {
    Streaming,
    Reasoning,
    Local(&'static str),
}

const BUILT_IN_SKILLS: [(&str, &str, SkillProbe); 6] = [
    (
        "Streaming Chat",
        "Live token deltas with cancellation and JSON fallback.",
        SkillProbe::Streaming,
    ),
    (
        "Thinking Toggle",
        "Quick reasoning-tag control from the Assistant header.",
        SkillProbe::Reasoning,
    ),
    (
        "Reasoning Effort",
        "Optional low/medium/high/xhigh/max request hints.",
        SkillProbe::Reasoning,
    ),
    (
        "Code Formatting",
        "Fenced code cards with language tags and copy actions.",
        SkillProbe::Local("Built-in fenced-code renderer is available."),
    ),
    (
        "Obsidian Note Context",
        "Bound vault notes as hidden system/context messages.",
        SkillProbe::Local("Local vault scanner and bounded context loader are available."),
    ),
    (
        "Coding Workspace",
        "Separate coding history, file loading, and task prompts.",
        SkillProbe::Local("Separate Coding workspace and prompt builder are available."),
    ),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum MessageRole {
    User,
    Assistant,
    Error,
}

impl MessageRole {
    fn as_stored(self) -> StoredMessageRole {
        match self {
            Self::User => StoredMessageRole::User,
            Self::Assistant => StoredMessageRole::Assistant,
            Self::Error => StoredMessageRole::Error,
        }
    }

    fn from_stored(role: StoredMessageRole) -> Self {
        match role {
            StoredMessageRole::User => Self::User,
            StoredMessageRole::Assistant => Self::Assistant,
            StoredMessageRole::Error => Self::Error,
        }
    }
}

struct DisplayMessage {
    role: MessageRole,
    content: String,
    timestamp: String,
}

fn display_from_stored(message: StoredMessage) -> (DisplayMessage, Option<String>) {
    (
        DisplayMessage {
            role: MessageRole::from_stored(message.role),
            content: message.content,
            timestamp: message.timestamp,
        },
        message.metadata,
    )
}

fn stored_from_display(message: &DisplayMessage, metadata: Option<&str>) -> StoredMessage {
    StoredMessage {
        role: message.role.as_stored(),
        content: message.content.clone(),
        timestamp: message.timestamp.clone(),
        metadata: metadata.map(str::to_owned),
    }
}

struct ActiveStream {
    request_id: u64,
    target: RequestTarget,
    cancel: Arc<AtomicBool>,
}

struct BootSplash {
    started: Instant,
    complete: bool,
}

impl BootSplash {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            // Unit tests never need to wait through the visual launch animation.
            complete: cfg!(test),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodingLanguage {
    Rust,
    Python,
    JsTs,
    HtmlCss,
    Other,
}

impl CodingLanguage {
    pub const ALL: [Self; 5] = [
        Self::Rust,
        Self::Python,
        Self::JsTs,
        Self::HtmlCss,
        Self::Other,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Rust => "Rust",
            Self::Python => "Python",
            Self::JsTs => "JS/TS",
            Self::HtmlCss => "HTML/CSS",
            Self::Other => "Other",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodingAction {
    Explain,
    FindBugs,
    Refactor,
    WriteTests,
}

impl CodingAction {
    pub fn label(self) -> &'static str {
        match self {
            Self::Explain => "Explain",
            Self::FindBugs => "Find Bugs",
            Self::Refactor => "Refactor",
            Self::WriteTests => "Write Tests",
        }
    }

    fn response_instruction(self) -> &'static str {
        match self {
            Self::Explain => "Explain the code and highlight important behavior.",
            Self::FindBugs => "Find bugs, edge cases, and security issues concisely.",
            Self::Refactor => "Refactor while preserving behavior; return code in a fenced block.",
            Self::WriteTests => "Write useful tests and return them in a fenced code block.",
        }
    }
}

struct CodingWorkspace {
    language: CodingLanguage,
    path: String,
    code: String,
    instruction: String,
    prompt: String,
    error: Option<String>,
    copied: Option<(usize, Instant)>,
}

impl Default for CodingWorkspace {
    fn default() -> Self {
        Self {
            language: CodingLanguage::Rust,
            path: String::new(),
            code: String::new(),
            instruction: String::new(),
            prompt: String::new(),
            error: None,
            copied: None,
        }
    }
}

struct MemoryWorkspace {
    vault_path: String,
    notes: Vec<VaultNote>,
    selected: Vec<PathBuf>,
    search: String,
    attach_path: String,
    context: Option<NoteContext>,
    error: Option<String>,
    status: Option<String>,
}

impl Default for MemoryWorkspace {
    fn default() -> Self {
        Self {
            vault_path: String::new(),
            notes: Vec::new(),
            selected: Vec::new(),
            search: String::new(),
            attach_path: String::new(),
            context: None,
            error: None,
            status: None,
        }
    }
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
    message_metadata: Vec<Option<String>>,
    coding_messages: Vec<DisplayMessage>,
    coding_metadata: Vec<Option<String>>,
    coding: CodingWorkspace,
    memory: MemoryWorkspace,
    boot: BootSplash,
    active_stream: Option<ActiveStream>,
    stream_text: String,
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
    pending_compatibility: Option<u64>,
    compatibility_report: Option<CompatibilityReport>,
    scroll_to_bottom: bool,
    show_jump_to_bottom: bool,
    focus_composer: bool,
    connection_feedback: Option<FeedbackState>,
    discovered_models: Vec<String>,
    copied_message: Option<(usize, Instant)>,
    copied_code: Option<(usize, Instant)>,
    history_path: Option<PathBuf>,
    max_history_messages: usize,
    max_coding_history_messages: usize,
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
        Self::new_with_history_path(
            command_tx,
            event_tx,
            event_rx,
            initial_config,
            status_label,
            status_detail,
            Some(memory::default_desktop_history_path()),
        )
    }

    fn new_with_history_path(
        command_tx: Sender<WorkerCommand>,
        event_tx: Sender<WorkerEvent>,
        event_rx: Receiver<WorkerEvent>,
        initial_config: ConnectionConfig,
        status_label: &str,
        status_detail: &str,
        history_path: Option<PathBuf>,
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
        let mut messages = vec![DisplayMessage {
            role: MessageRole::Assistant,
            content: "Hello! J.A.R.V.I.S. is ready.".to_owned(),
            timestamp: current_timestamp_utc(),
        }];
        let mut message_metadata = vec![None];
        let mut coding_messages = Vec::new();
        let mut coding_metadata = Vec::new();
        if let Some(path) = history_path.as_deref() {
            if let Some(stored) = memory::load_desktop_history(path) {
                messages.clear();
                message_metadata.clear();
                for message in stored.assistant {
                    let (display, metadata) = display_from_stored(message);
                    messages.push(display);
                    message_metadata.push(metadata);
                }
                for message in stored.coding {
                    let (display, metadata) = display_from_stored(message);
                    coding_messages.push(display);
                    coding_metadata.push(metadata);
                }
            }
        }
        Self {
            command_tx,
            event_tx,
            event_rx,
            messages,
            message_metadata,
            coding_messages,
            coding_metadata,
            coding: CodingWorkspace::default(),
            memory: MemoryWorkspace::default(),
            boot: BootSplash::new(),
            active_stream: None,
            stream_text: String::new(),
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
            pending_compatibility: None,
            compatibility_report: None,
            scroll_to_bottom: true,
            show_jump_to_bottom: false,
            focus_composer: true,
            connection_feedback: None,
            discovered_models: Vec::new(),
            copied_message: None,
            copied_code: None,
            history_path,
            max_history_messages: config::max_history_messages(),
            max_coding_history_messages: config::max_coding_history_messages(),
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        id
    }

    fn push_target_message(
        &mut self,
        target: RequestTarget,
        role: MessageRole,
        content: String,
        metadata: Option<String>,
    ) {
        let message = DisplayMessage {
            role,
            content,
            timestamp: current_timestamp_utc(),
        };
        match target {
            RequestTarget::Assistant => {
                self.messages.push(message);
                self.message_metadata.push(metadata);
            }
            RequestTarget::Coding => {
                self.coding_messages.push(message);
                self.coding_metadata.push(metadata);
            }
        }
        self.persist_history();
    }

    fn persist_history(&self) {
        let Some(path) = self.history_path.as_deref() else {
            return;
        };
        let history = DesktopHistory {
            assistant: self
                .messages
                .iter()
                .enumerate()
                .map(|(index, message)| {
                    stored_from_display(
                        message,
                        self.message_metadata
                            .get(index)
                            .and_then(|metadata| metadata.as_deref()),
                    )
                })
                .collect(),
            coding: self
                .coding_messages
                .iter()
                .enumerate()
                .map(|(index, message)| {
                    stored_from_display(
                        message,
                        self.coding_metadata
                            .get(index)
                            .and_then(|metadata| metadata.as_deref()),
                    )
                })
                .collect(),
        };
        let _ = memory::save_desktop_history(path, &history);
    }

    fn stream_matches(&self, request_id: u64, target: RequestTarget) -> bool {
        self.active_stream
            .as_ref()
            .map(|active| active.request_id == request_id && active.target == target)
            .unwrap_or(false)
    }

    fn active_target(&self) -> Option<RequestTarget> {
        self.active_stream.as_ref().map(|active| active.target)
    }

    fn finish_stream_event(&mut self, target: RequestTarget) {
        self.active_stream = None;
        if target == RequestTarget::Assistant {
            self.pending_chat = None;
        }
    }

    fn cancel_active_stream(&mut self) {
        if let Some(active) = self.active_stream.take() {
            active.cancel.store(true, Ordering::Relaxed);
            if !self.stream_text.is_empty() {
                let partial = std::mem::take(&mut self.stream_text);
                self.push_target_message(
                    active.target,
                    MessageRole::Assistant,
                    partial,
                    Some("Cancelled".to_owned()),
                );
            }
            if active.target == RequestTarget::Assistant {
                self.pending_chat = None;
            }
        } else {
            self.stream_text.clear();
        }
    }

    fn invalidate_active_stream(&mut self) {
        self.cancel_active_stream();
        self.pending_chat = None;
        self.next_request_id = self.next_request_id.wrapping_add(1);
    }

    /// Apply completed worker and probe events without blocking the UI thread.
    fn poll_events(&mut self, ctx: &egui::Context) {
        if let Some((_, at)) = self.copied_message {
            if at.elapsed() >= COPY_FEEDBACK_DURATION {
                self.copied_message = None;
            }
        }
        if let Some((_, at)) = self.copied_code {
            if at.elapsed() >= COPY_FEEDBACK_DURATION {
                self.copied_code = None;
            }
        }

        loop {
            match self.event_rx.try_recv() {
                Ok(event) => match event {
                    WorkerEvent::Started { request_id, target } => {
                        if !self.stream_matches(request_id, target) {
                            continue;
                        }
                        self.stream_text.clear();
                    }
                    WorkerEvent::Delta {
                        request_id,
                        target,
                        text,
                    } => {
                        if !self.stream_matches(request_id, target) {
                            continue;
                        }
                        self.stream_text.push_str(&text);
                        if target == RequestTarget::Assistant {
                            self.scroll_to_bottom = true;
                        }
                        ctx.request_repaint();
                    }
                    WorkerEvent::Finished {
                        request_id,
                        target,
                        elapsed_ms,
                        chars,
                    } => {
                        if !self.stream_matches(request_id, target) {
                            continue;
                        }
                        let content = std::mem::take(&mut self.stream_text);
                        let metadata = Some(format!(
                            "{:.1}s · {} chars",
                            elapsed_ms as f64 / 1000.0,
                            chars
                        ));
                        self.push_target_message(
                            target,
                            MessageRole::Assistant,
                            content,
                            metadata,
                        );
                        self.finish_stream_event(target);
                        self.scroll_to_bottom = true;
                    }
                    WorkerEvent::Cancelled { request_id, target } => {
                        if !self.stream_matches(request_id, target) {
                            continue;
                        }
                        if !self.stream_text.is_empty() {
                            let partial = std::mem::take(&mut self.stream_text);
                            self.push_target_message(
                                target,
                                MessageRole::Assistant,
                                partial,
                                Some("Cancelled".to_owned()),
                            );
                        }
                        self.finish_stream_event(target);
                    }
                    WorkerEvent::Error {
                        request_id,
                        target,
                        message,
                    } => {
                        if !self.stream_matches(request_id, target) {
                            continue;
                        }
                        if !self.stream_text.is_empty() {
                            let partial = std::mem::take(&mut self.stream_text);
                            self.push_target_message(
                                target,
                                MessageRole::Assistant,
                                partial,
                                None,
                            );
                        }
                        self.push_target_message(target, MessageRole::Error, message, None);
                        self.finish_stream_event(target);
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
                    WorkerEvent::CompatibilityResult { id, report } => {
                        if self.pending_compatibility != Some(id) {
                            continue;
                        }
                        self.pending_compatibility = None;
                        self.compatibility_report = Some(report);
                    }
                },
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    if let Some(active) = self.active_stream.take() {
                        let target = active.target;
                        self.stream_text.clear();
                        self.push_target_message(
                            target,
                            MessageRole::Error,
                            "Chat worker stopped unexpectedly.".to_owned(),
                            None,
                        );
                        if target == RequestTarget::Assistant {
                            self.pending_chat = None;
                        }
                        self.scroll_to_bottom = true;
                    } else if self.pending_chat.take().is_some() {
                        self.push_target_message(
                            RequestTarget::Assistant,
                            MessageRole::Error,
                            "Chat worker stopped unexpectedly.".to_owned(),
                            None,
                        );
                        self.scroll_to_bottom = true;
                    }
                    if self.pending_swap.take().is_some() {
                        self.connection_feedback = Some(FeedbackState::Error(
                            "Chat worker stopped unexpectedly.".to_owned(),
                        ));
                    }
                    self.pending_test = None;
                    self.pending_compatibility = None;
                    break;
                }
            }
        }
    }

    fn send_message(&mut self) {
        if self.active_stream.is_some() || self.pending_chat.is_some() || self.pending_swap.is_some() {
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
        if self.active_stream.is_some() || self.pending_chat.is_some() || self.pending_swap.is_some() {
            return;
        }
        self.input = prompt.to_owned();
        self.input_error = None;
        self.send_message();
    }

    fn submit_text(&mut self, message: String) {
        if self.active_stream.is_some()
            || self.pending_chat.is_some()
            || self.pending_swap.is_some()
        {
            return;
        }
        self.push_target_message(RequestTarget::Assistant, MessageRole::User, message, None);
        self.scroll_to_bottom = true;
        let id = self.alloc_id();
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_stream = Some(ActiveStream {
            request_id: id,
            target: RequestTarget::Assistant,
            cancel: cancel.clone(),
        });
        self.pending_chat = Some(id);
        self.stream_text.clear();
        match self.command_tx.send(WorkerCommand::Chat {
            request_id: id,
            target: RequestTarget::Assistant,
            messages: self.assistant_request_messages(),
            cancel,
        }) {
            Ok(()) => {}
            Err(_) => {
                self.active_stream = None;
                self.pending_chat = None;
                self.push_target_message(
                    RequestTarget::Assistant,
                    MessageRole::Error,
                    "Chat worker is unavailable.".to_owned(),
                    None,
                );
                self.scroll_to_bottom = true;
            }
        }
    }

    fn assistant_request_messages(&self) -> Vec<Message> {
        let mut messages = Vec::new();
        messages.push(Message::system(DEFAULT_SYSTEM_PROMPT));
        if let Some(context) = &self.memory.context {
            messages.push(Message::system(memory::format_context(context)));
        }
        // submit_text has already pushed the current user turn onto self.messages.
        messages.extend(capped_history_request_messages(
            &self.messages,
            self.max_history_messages,
        ));
        messages
    }

    fn scan_memory_vault(&mut self) {
        let path = self.memory.vault_path.trim().to_owned();
        if path.is_empty() {
            self.memory.error = Some("Enter an Obsidian vault folder path.".to_owned());
            self.memory.status = None;
            return;
        }
        match memory::scan_vault(&PathBuf::from(path)) {
            Ok(notes) => {
                let count = notes.len();
                self.memory.notes = notes;
                self.memory.selected.clear();
                self.memory.error = None;
                self.memory.status = Some(format!("Discovered {count} Markdown note(s)."));
            }
            Err(error) => {
                self.memory.error = Some(error);
                self.memory.status = None;
            }
        }
    }

    fn bind_selected_notes(&mut self) {
        self.bind_note_paths(self.memory.selected.clone());
    }

    fn attach_memory_note(&mut self) {
        let path = self.memory.attach_path.trim().to_owned();
        if path.is_empty() {
            self.memory.error = Some("Enter a specific .md file path.".to_owned());
            self.memory.status = None;
            return;
        }
        self.bind_note_paths(vec![PathBuf::from(path)]);
    }

    fn bind_note_paths(&mut self, paths: Vec<PathBuf>) {
        // A failed switch must not silently leave stale notes bound to the chat.
        self.memory.context = None;
        match memory::load_context(&paths) {
            Ok(context) => {
                let notes = context.blocks.len();
                let characters = context.total_characters();
                let bytes = context.total_bytes;
                self.memory.status = Some(format!(
                    "Bound {notes} note(s): {characters} characters, {bytes} bytes."
                ));
                self.memory.error = None;
                self.memory.context = Some(context);
            }
            Err(error) => {
                self.memory.error = Some(error);
                self.memory.status = None;
            }
        }
    }

    fn clear_bound_notes(&mut self) {
        self.memory.context = None;
        self.memory.error = None;
        self.memory.status = Some("Bound note context cleared for this chat.".to_owned());
    }

    fn load_coding_file(&mut self) {
        const MAX_CODE_FILE_BYTES: u64 = 256 * 1024;
        let path = self.coding.path.trim().to_owned();
        if path.is_empty() {
            self.coding.error = Some("Enter a file path to load.".to_owned());
            return;
        }
        let metadata = match std::fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) => {
                self.coding.error = Some(format!("Could not load '{}': {}", path, error));
                return;
            }
        };
        if metadata.len() > MAX_CODE_FILE_BYTES {
            self.coding.error = Some(format!(
                "'{}' is larger than the 256 KB limit.",
                path
            ));
            return;
        }
        match std::fs::read_to_string(&path) {
            Ok(content) if content.as_bytes().contains(&0) => {
                self.coding.error = Some(format!("'{}' appears to be binary.", path));
            }
            Ok(content) => {
                self.coding.code = content;
                self.coding.prompt.clear();
                self.coding.error = None;
            }
            Err(error) => {
                self.coding.error = Some(format!(
                    "Could not read '{}' as text (binary or invalid UTF-8): {}",
                    path, error
                ));
            }
        }
    }

    fn prepare_coding_action(&mut self, action: CodingAction) {
        self.coding.prompt = build_coding_prompt(
            self.coding.language,
            &self.coding.instruction,
            &self.coding.code,
            action,
        );
        self.coding.error = None;
    }

    fn submit_coding(&mut self) {
        if self.active_stream.is_some() || self.pending_swap.is_some() {
            return;
        }
        let prompt = if self.coding.prompt.trim().is_empty() {
            build_coding_prompt(
                self.coding.language,
                &self.coding.instruction,
                &self.coding.code,
                CodingAction::Explain,
            )
        } else {
            self.coding.prompt.clone()
        };
        self.push_target_message(RequestTarget::Coding, MessageRole::User, prompt, None);
        let id = self.alloc_id();
        let cancel = Arc::new(AtomicBool::new(false));
        self.active_stream = Some(ActiveStream {
            request_id: id,
            target: RequestTarget::Coding,
            cancel: cancel.clone(),
        });
        self.stream_text.clear();
        // submit_coding has already pushed the current prompt onto
        // coding_messages, so the replay includes this turn.
        let mut request_messages = vec![Message::system(CODING_SYSTEM_PROMPT)];
        request_messages.extend(capped_history_request_messages(
            &self.coding_messages,
            self.max_coding_history_messages,
        ));
        match self.command_tx.send(WorkerCommand::Chat {
            request_id: id,
            target: RequestTarget::Coding,
            messages: request_messages,
            cancel,
        }) {
            Ok(()) => {}
            Err(_) => {
                self.active_stream = None;
                self.push_target_message(
                    RequestTarget::Coding,
                    MessageRole::Error,
                    "Chat worker is unavailable.".to_owned(),
                    None,
                );
            }
        }
    }

    fn clear_coding(&mut self) {
        self.invalidate_active_stream();
        self.coding_messages.clear();
        self.coding_metadata.clear();
        self.coding.prompt.clear();
        self.coding.error = None;
        self.coding.copied = None;
        self.stream_text.clear();
        self.persist_history();
    }

    fn clear_chat(&mut self) {
        self.invalidate_active_stream();
        self.memory.context = None;
        self.messages.clear();
        self.message_metadata.clear();
        self.input.clear();
        self.input_error = None;
        self.copied_message = None;
        self.copied_code = None;
        self.scroll_to_bottom = true;
        self.show_jump_to_bottom = false;
        self.focus_composer = true;
        self.persist_history();
    }

    fn toggle_thinking(&mut self) {
        if self.pending_swap.is_some() {
            return;
        }
        // Start from the active connection so unsaved form edits are not
        // accidentally applied by the quick Assistant-header control.
        let mut config = self.active_config.clone();
        config.thinking = !config.thinking;
        self.draft_config = config;
        self.apply_connection();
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
            reasoning_effort: self.draft_config.reasoning_effort,
        };
        self.draft_config = config.clone();
        // Cancel stale provider traffic before queuing the replacement.
        self.invalidate_active_stream();
        self.pending_compatibility = None;
        self.compatibility_report = None;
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

    fn check_compatibility(&mut self) {
        if self.pending_compatibility.is_some() || self.pending_swap.is_some() {
            return;
        }
        let id = self.alloc_id();
        self.pending_compatibility = Some(id);
        self.compatibility_report = None;
        let config = self.active_config.clone();
        let event_tx = self.event_tx.clone();
        // Probes can perform several network requests; keep them off the UI thread.
        thread::spawn(move || {
            let report = OpenAiCompatProvider::check_compatibility(&config);
            let _ = event_tx.send(WorkerEvent::CompatibilityResult { id, report });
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

    fn show_boot_splash(&mut self, ui: &mut egui::Ui) {
        let progress = boot_progress(self.boot.started.elapsed());
        if progress >= 1.0 {
            self.boot.complete = true;
            return;
        }

        let key_skip = ui.input_mut(|input| {
            input.consume_key(Modifiers::NONE, Key::Escape)
                || input.consume_key(Modifiers::NONE, Key::Enter)
                || input.consume_key(Modifiers::NONE, Key::Space)
        });
        let pointer_skip = ui.input(|input| input.pointer.primary_clicked());
        let background = ui.max_rect();
        ui.painter().rect_filled(
            background,
            CornerRadius::same(0),
            BG_OBSIDIAN,
        );

        let mut skip_clicked = false;
        ui.vertical_centered(|ui| {
            let top_pad = (ui.available_height() - 300.0).max(24.0) * 0.35;
            ui.add_space(top_pad);
            let (emblem_rect, _) =
                ui.allocate_exact_size(Vec2::splat(100.0), Sense::hover());
            let pulse = 0.65 + 0.35 * (progress * TAU * 4.0).sin();
            paint_core_emblem_animated(
                ui.painter(),
                emblem_rect.center(),
                38.0,
                true,
                progress * TAU * 2.0,
                pulse,
            );
            ui.add_space(18.0);
            ui.label(
                RichText::new("J.A.R.V.I.S.")
                    .size(25.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.add_space(8.0);
            ui.label(
                RichText::new(boot_status(progress))
                    .size(13.0)
                    .color(TEXT_SECONDARY),
            );
            ui.add_space(20.0);
            let (bar_rect, _) =
                ui.allocate_exact_size(Vec2::new(280.0, 6.0), Sense::hover());
            ui.painter().rect_filled(
                bar_rect,
                CornerRadius::same(3),
                BG_SURFACE_ELEVATED,
            );
            if progress > 0.0 {
                let fill_width = (bar_rect.width() * progress).max(2.0).min(bar_rect.width());
                let fill = Rect::from_min_size(
                    bar_rect.min,
                    Vec2::new(fill_width, bar_rect.height()),
                );
                ui.painter().rect_filled(
                    fill,
                    CornerRadius::same(3),
                    ACCENT_CYAN,
                );
            }
            ui.add_space(18.0);
            let skip_button = egui::Button::new(
                RichText::new("Skip").size(11.5).color(TEXT_SECONDARY),
            )
            .fill(BG_SURFACE)
            .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
            .corner_radius(CornerRadius::same(8))
            .min_size(Vec2::new(64.0, 26.0));
            if ui.add(skip_button).clicked() {
                skip_clicked = true;
            }
        });

        ui.ctx().request_repaint();
        if key_skip || pointer_skip || skip_clicked {
            self.boot.complete = true;
        }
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
        self.nav_item(ui, Tab::Coding, "Coding", None);
        ui.add_space(2.0);
        self.nav_item(ui, Tab::Memory, "Memory", None);
        ui.add_space(2.0);
        self.nav_item(ui, Tab::Skills, "Skills", None);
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
            Tab::Coding => ("Coding", "Language-aware coding workspace".to_owned()),
            Tab::Memory => ("Memory", "Obsidian vault note context".to_owned()),
            Tab::Skills => ("Skills", "Model compatibility checker".to_owned()),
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
                if self.tab == Tab::Assistant {
                    ui.add_space(6.0);
                    let thinking_label = if self.active_config.thinking {
                        "Thinking: On"
                    } else {
                        "Thinking: Off"
                    };
                    let thinking_button = egui::Button::new(
                        RichText::new(thinking_label).size(11.5).color(if self.active_config.thinking {
                            ACCENT_TEXT
                        } else {
                            TEXT_SECONDARY
                        }),
                    )
                    .fill(if self.active_config.thinking {
                        ACCENT_BG_SOFT
                    } else {
                        BG_SURFACE
                    })
                    .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                    .corner_radius(CornerRadius::same(14))
                    .min_size(Vec2::new(104.0, 27.0));
                    if ui
                        .add_enabled(self.pending_swap.is_none(), thinking_button)
                        .clicked()
                    {
                        self.toggle_thinking();
                    }
                }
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
        let is_busy = self.active_stream.is_some() || self.pending_chat.is_some() || self.pending_swap.is_some();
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
        let mut copy_code_clicked: Option<(usize, String)> = None;
        let mut retry_prompt: Option<String> = None;
        let mut edit_prompt: Option<String> = None;
        let copied_code_id = self.copied_code.map(|(id, _)| id);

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
                        ui.add_space(12.0);
                        if is_empty_state {
                            let top_pad = ((scroll_height - 290.0) * 0.28).max(16.0);
                            ui.add_space(top_pad);
                            clicked_starter = self.show_empty_state(ui, column_width);
                        } else {
                            ui.add_space(18.0);
                            let max_bubble_width = (column_width * 0.72).clamp(220.0, 600.0);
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
                                match show_message_bubble_rich(
                                    ui,
                                    message,
                                    max_bubble_width,
                                    is_copied,
                                    can_edit,
                                    retry_candidate.is_some(),
                                    index + 1,
                                    copied_code_id,
                                    false,
                                ) {
                                    BubbleAction::None => {}
                                    BubbleAction::Copy => {
                                        copy_clicked = Some((index, message.content.clone()));
                                    }
                                    BubbleAction::CopyCode { scope, block, code } => {
                                        let copy_id = scope
                                            .saturating_mul(1000)
                                            .saturating_add(block);
                                        copy_code_clicked = Some((copy_id, code));
                                    }
                                    BubbleAction::Retry => {
                                        retry_prompt = retry_candidate;
                                    }
                                    BubbleAction::Edit => {
                                        edit_prompt = Some(message.content.clone());
                                    }
                                }
                                if let Some(metadata) = self
                                    .message_metadata
                                    .get(index)
                                    .and_then(|metadata| metadata.as_deref())
                                {
                                    ui.label(RichText::new(metadata).size(10.5).color(TEXT_DIM));
                                }
                                ui.add_space(14.0);
                            }

                            if self.active_target() == Some(RequestTarget::Assistant)
                                && self.stream_text.trim().is_empty()
                            {
                                show_thinking_bubble(ui);
                                ui.add_space(14.0);
                            } else if self.active_target() == Some(RequestTarget::Assistant) {
                                let streaming_message = DisplayMessage {
                                    role: MessageRole::Assistant,
                                    content: self.stream_text.clone(),
                                    timestamp: current_timestamp_utc(),
                                };
                                match show_message_bubble_rich(
                                    ui,
                                    &streaming_message,
                                    max_bubble_width,
                                    false,
                                    false,
                                    false,
                                    usize::MAX,
                                    copied_code_id,
                                    true,
                                ) {
                                    BubbleAction::None => {}
                                    BubbleAction::Copy => {
                                        copy_clicked = Some((
                                            usize::MAX,
                                            streaming_message.content.clone(),
                                        ));
                                    }
                                    BubbleAction::CopyCode { scope, block, code } => {
                                        let copy_id = scope
                                            .saturating_mul(1000)
                                            .saturating_add(block);
                                        copy_code_clicked = Some((copy_id, code));
                                    }
                                    BubbleAction::Retry | BubbleAction::Edit => {}
                                }
                                ui.add_space(14.0);
                            } else if self.pending_chat.is_some() {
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
        if let Some((id, text)) = copy_code_clicked {
            ui.ctx().copy_text(text);
            self.copied_code = Some((id, Instant::now()));
        }
        if let Some(prompt) = edit_prompt {
            self.invalidate_active_stream();
            self.input = prompt;
            self.input_error = None;
            self.focus_composer = true;
        }
        if let Some(prompt) = retry_prompt {
            self.invalidate_active_stream();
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
        let is_busy = self.active_stream.is_some() || self.pending_chat.is_some() || self.pending_swap.is_some();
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
                            let mut send_action = SendButtonAction::None;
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

                                send_action = show_send_button(ui, is_busy, send_width);
                            });
                            send_action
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

                    let send_requested = matches!(frame_response.inner, SendButtonAction::Send)
                        || send_from_enter;
                    match frame_response.inner {
                        SendButtonAction::Stop => self.cancel_active_stream(),
                        _ if send_requested && !is_busy => self.send_message(),
                        _ => {}
                    }
                },
            );
        });
    }

    fn show_coding(&mut self, ui: &mut egui::Ui) {
        let is_busy = self.active_stream.is_some() || self.pending_swap.is_some();
        let coding_active = self.active_target() == Some(RequestTarget::Coding);
        let total_width = ui.available_width();
        let column_width = total_width.min(CHAT_COLUMN_MAX_WIDTH);
        let side_pad = ((total_width - column_width) * 0.5).max(0.0);

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(side_pad);
            ui.allocate_ui_with_layout(
                Vec2::new(column_width, ui.available_height()),
                Layout::top_down(Align::Min),
                |ui| {
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new("Coding workspace")
                            .size(17.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new("Language-aware code context and streaming answers")
                            .size(11.5)
                            .color(TEXT_DIM),
                    );
                    ui.add_space(12.0);

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Language").size(11.5).color(TEXT_SECONDARY));
                        let mut selected = self.coding.language;
                        egui::ComboBox::from_id_salt("coding_language_selector")
                            .selected_text(selected.label())
                            .show_ui(ui, |ui| {
                                for language in CodingLanguage::ALL {
                                    ui.selectable_value(&mut selected, language, language.label());
                                }
                            });
                        if selected != self.coding.language {
                            self.coding.language = selected;
                            self.coding.prompt.clear();
                        }
                    });
                    ui.add_space(10.0);

                    ui.label(RichText::new("Load a local file (256 KB max)").size(11.5).color(TEXT_SECONDARY));
                    ui.add_space(4.0);
                    let mut load_clicked = false;
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.coding.path)
                                .desired_width((column_width - 100.0).max(180.0))
                                .hint_text("C:/path/to/file.rs"),
                        );
                        if ui.button("Load").clicked() {
                            load_clicked = true;
                        }
                    });
                    if load_clicked {
                        self.load_coding_file();
                    }
                    if let Some(error) = &self.coding.error {
                        ui.add_space(4.0);
                        ui.label(RichText::new(error).size(11.0).color(ERROR_TEXT));
                    }
                    ui.add_space(10.0);

                    Frame::new()
                        .fill(BG_INPUT_WELL)
                        .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.add(
                                egui::TextEdit::multiline(&mut self.coding.code)
                                    .font(FontId::monospace(12.5))
                                    .desired_rows(10)
                                    .desired_width((column_width - 48.0).max(240.0))
                                    .hint_text("Paste code or load a file above..."),
                            );
                        });
                    ui.add_space(10.0);

                    ui.label(RichText::new("Task instruction (optional)").size(11.5).color(TEXT_SECONDARY));
                    ui.add_space(4.0);
                    ui.add(
                        egui::TextEdit::multiline(&mut self.coding.instruction)
                            .desired_rows(2)
                            .desired_width((column_width - 48.0).max(240.0))
                            .hint_text("Add constraints, goals, or context..."),
                    );
                    ui.add_space(8.0);
                    let mut prepare_action = None;
                    ui.horizontal_wrapped(|ui| {
                        for action in [
                            CodingAction::Explain,
                            CodingAction::FindBugs,
                            CodingAction::Refactor,
                            CodingAction::WriteTests,
                        ] {
                            if ui.button(action.label()).clicked() {
                                prepare_action = Some(action);
                            }
                        }
                    });
                    if let Some(action) = prepare_action {
                        self.prepare_coding_action(action);
                    }
                    if !self.coding.prompt.is_empty() {
                        ui.add_space(8.0);
                        ui.label(RichText::new("Prepared prompt").size(11.0).color(TEXT_DIM));
                        ui.add(
                            egui::Label::new(
                                RichText::new(&self.coding.prompt).size(11.5).color(TEXT_SECONDARY),
                            )
                            .wrap()
                            .selectable(true),
                        );
                    }
                    ui.add_space(10.0);

                    let mut run_clicked = false;
                    let mut stop_clicked = false;
                    let mut copy_clicked = false;
                    let mut clear_clicked = false;
                    ui.horizontal(|ui| {
                        if coding_active {
                            if ui.button("Stop").clicked() {
                                stop_clicked = true;
                            }
                        } else if ui
                            .add_enabled(!is_busy, egui::Button::new("Run"))
                            .clicked()
                        {
                            run_clicked = true;
                        }
                        if ui.button("Copy").clicked() {
                            copy_clicked = true;
                        }
                        if ui.button("Clear").clicked() {
                            clear_clicked = true;
                        }
                    });

                    ui.add_space(12.0);
                    ui.separator();
                    ui.label(RichText::new("Output").size(13.0).strong().color(TEXT_PRIMARY));
                    ui.add_space(6.0);
                    let latest_user_idx = latest_user_message_index(&self.coding_messages);
                    let latest_reply_idx = latest_assistant_or_error_index(&self.coding_messages);
                    let max_bubble_width = (column_width * 0.88).clamp(240.0, 700.0);
                    let mut copy_message = None;
                    let mut copy_code_clicked = None;
                    let mut retry_prompt = None;
                    let mut edit_prompt = None;
                    let copied_code_id = self.copied_code.map(|(id, _)| id);
                    for (index, message) in self.coding_messages.iter().enumerate() {
                        let is_copied = self
                            .coding
                            .copied
                            .map(|(copied_idx, _)| copied_idx == index)
                            .unwrap_or(false);
                        let can_edit = !is_busy && latest_user_idx == Some(index);
                        let retry_candidate = if !is_busy && latest_reply_idx == Some(index) {
                            previous_user_prompt(&self.coding_messages, index)
                        } else {
                            None
                        };
                        match show_message_bubble_rich(
                            ui,
                            message,
                            max_bubble_width,
                            is_copied,
                            can_edit,
                            retry_candidate.is_some(),
                            1_000_000 + index + 1,
                            copied_code_id,
                            false,
                        ) {
                            BubbleAction::None => {}
                            BubbleAction::Copy => {
                                copy_message = Some((index, message.content.clone()));
                            }
                            BubbleAction::CopyCode { scope, block, code } => {
                                let copy_id = scope
                                    .saturating_mul(1000)
                                    .saturating_add(block);
                                copy_code_clicked = Some((copy_id, code));
                            }
                            BubbleAction::Retry => {
                                retry_prompt = retry_candidate;
                            }
                            BubbleAction::Edit => {
                                edit_prompt = Some(message.content.clone());
                            }
                        }
                        if let Some(metadata) = self
                            .coding_metadata
                            .get(index)
                            .and_then(|metadata| metadata.as_deref())
                        {
                            ui.label(RichText::new(metadata).size(10.5).color(TEXT_DIM));
                        }
                        ui.add_space(10.0);
                    }
                    if coding_active && self.stream_text.trim().is_empty() {
                        show_thinking_bubble(ui);
                    } else if coding_active {
                        let streaming_message = DisplayMessage {
                            role: MessageRole::Assistant,
                            content: self.stream_text.clone(),
                            timestamp: current_timestamp_utc(),
                        };
                        match show_message_bubble_rich(
                            ui,
                            &streaming_message,
                            max_bubble_width,
                            false,
                            false,
                            false,
                            usize::MAX - 1,
                            copied_code_id,
                            true,
                        ) {
                            BubbleAction::None => {}
                            BubbleAction::Copy => {
                                copy_message = Some((usize::MAX, streaming_message.content));
                            }
                            BubbleAction::CopyCode { scope, block, code } => {
                                let copy_id = scope
                                    .saturating_mul(1000)
                                    .saturating_add(block);
                                copy_code_clicked = Some((copy_id, code));
                            }
                            BubbleAction::Retry | BubbleAction::Edit => {}
                        }
                    } else if self.coding_messages.is_empty() {
                        ui.label(
                            RichText::new("Load or paste code, choose a task, then Run.")
                                .size(12.0)
                                .color(TEXT_DIM),
                        );
                    }

                    if let Some((index, text)) = copy_message {
                        ui.ctx().copy_text(text);
                        self.coding.copied = Some((index, Instant::now()));
                    }
                    if let Some((id, text)) = copy_code_clicked {
                        ui.ctx().copy_text(text);
                        self.copied_code = Some((id, Instant::now()));
                    }
                    if copy_clicked {
                        let text = if !self.stream_text.is_empty() {
                            self.stream_text.clone()
                        } else {
                            self.coding_messages
                                .iter()
                                .rev()
                                .find(|message| message.role == MessageRole::Assistant)
                                .map(|message| message.content.clone())
                                .unwrap_or_default()
                        };
                        ui.ctx().copy_text(text);
                        self.coding.copied = Some((usize::MAX, Instant::now()));
                    }
                    if let Some(prompt) = retry_prompt {
                        self.invalidate_active_stream();
                        self.coding.prompt = prompt;
                    }
                    if let Some(prompt) = edit_prompt {
                        self.invalidate_active_stream();
                        self.coding.instruction = prompt;
                    }
                    if stop_clicked {
                        self.cancel_active_stream();
                    }
                    if run_clicked {
                        self.submit_coding();
                    }
                    if clear_clicked {
                        self.clear_coding();
                    }
                },
            );
        });
    }

    fn show_memory(&mut self, ui: &mut egui::Ui) {
        let total_width = ui.available_width();
        let column_width = total_width.min(CHAT_COLUMN_MAX_WIDTH);
        let side_pad = ((total_width - column_width) * 0.5).max(0.0);

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(side_pad);
            ui.allocate_ui_with_layout(
                Vec2::new(column_width, ui.available_height()),
                Layout::top_down(Align::Min),
                |ui| {
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new("Memory / Obsidian Vault")
                            .size(17.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new(
                            "Bind reference notes to the current Assistant chat without showing them as bubbles.",
                        )
                        .size(11.5)
                        .color(TEXT_DIM),
                    );
                    ui.add_space(12.0);
                    ui.label(
                        RichText::new("Obsidian Vault folder path")
                            .size(11.5)
                            .color(TEXT_SECONDARY),
                    );
                    ui.add_space(4.0);
                    let mut scan_clicked = false;
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.memory.vault_path)
                                .desired_width((column_width - 120.0).max(220.0))
                                .hint_text("C:/Users/.../Documents/Obsidian/Vault"),
                        );
                        if ui.button("Scan vault").clicked() {
                            scan_clicked = true;
                        }
                    });
                    if scan_clicked {
                        self.scan_memory_vault();
                    }
                    ui.label(
                        RichText::new("Recursive .md scan · skips .obsidian/ and .trash/ · 32 KB/note, 64 KB total")
                            .size(10.5)
                            .color(TEXT_DIM),
                    );
                    if let Some(error) = &self.memory.error {
                        ui.add_space(4.0);
                        ui.label(RichText::new(error).size(11.0).color(ERROR_TEXT));
                    }
                    if let Some(status) = &self.memory.status {
                        ui.add_space(4.0);
                        ui.label(RichText::new(status).size(11.0).color(ACCENT_TEXT));
                    }

                    ui.add_space(12.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Search notes").size(11.5).color(TEXT_SECONDARY));
                        ui.add(
                            egui::TextEdit::singleline(&mut self.memory.search)
                                .desired_width(220.0)
                                .hint_text("Filter by note name or path"),
                        );
                        ui.label(
                            RichText::new(format!("{} note(s)", self.memory.notes.len()))
                                .size(11.0)
                                .color(TEXT_DIM),
                        );
                    });
                    ui.add_space(4.0);
                    let query = self.memory.search.to_lowercase();
                    let mut toggled_note = None;
                    egui::ScrollArea::vertical()
                        .id_salt("memory_note_list")
                        .max_height(220.0)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            let mut visible = 0usize;
                            for note in self.memory.notes.iter().filter(|note| {
                                query.is_empty()
                                    || note.relative_path.to_lowercase().contains(&query)
                            }) {
                                visible += 1;
                                let mut selected = self.memory.selected.contains(&note.path);
                                let label = format!(
                                    "{}  ·  {:.1} KB",
                                    note.relative_path,
                                    note.size_bytes as f64 / 1024.0
                                );
                                if ui.checkbox(&mut selected, label).changed() {
                                    toggled_note = Some(note.path.clone());
                                }
                            }
                            if visible == 0 {
                                ui.label(
                                    RichText::new("No notes found. Scan a vault or change the filter.")
                                        .size(11.5)
                                        .color(TEXT_DIM),
                                );
                            }
                        });
                    if let Some(path) = toggled_note {
                        if let Some(index) = self
                            .memory
                            .selected
                            .iter()
                            .position(|selected| selected == &path)
                        {
                            self.memory.selected.remove(index);
                        } else {
                            self.memory.selected.push(path);
                        }
                    }

                    ui.add_space(8.0);
                    let mut bind_clicked = false;
                    let mut clear_clicked = false;
                    ui.horizontal(|ui| {
                        if ui.button("Bind selected notes").clicked() {
                            bind_clicked = true;
                        }
                        if ui.button("Clear bound context").clicked() {
                            clear_clicked = true;
                        }
                    });
                    if bind_clicked {
                        self.bind_selected_notes();
                    }
                    if clear_clicked {
                        self.clear_bound_notes();
                    }

                    ui.add_space(12.0);
                    ui.label(
                        RichText::new("Or attach a specific .md file")
                            .size(11.5)
                            .color(TEXT_SECONDARY),
                    );
                    ui.add_space(4.0);
                    let mut attach_clicked = false;
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.memory.attach_path)
                                .desired_width((column_width - 90.0).max(220.0))
                                .hint_text("C:/path/to/note.md"),
                        );
                        if ui.button("Attach").clicked() {
                            attach_clicked = true;
                        }
                    });
                    if attach_clicked {
                        self.attach_memory_note();
                    }

                    if let Some(context) = &self.memory.context {
                        ui.add_space(12.0);
                        ui.separator();
                        ui.label(
                            RichText::new(format!(
                                "Bound context: {} note(s) · {} chars · {} bytes",
                                context.blocks.len(),
                                context.total_characters(),
                                context.total_bytes
                            ))
                            .size(11.5)
                            .color(ACCENT_TEXT),
                        );
                        for block in &context.blocks {
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(format!(
                                    "{} · {} chars",
                                    block.name, block.characters
                                ))
                                .size(11.0)
                                .strong()
                                .color(TEXT_SECONDARY),
                            );
                            ui.add(
                                egui::Label::new(
                                    RichText::new(block.preview(140))
                                        .size(11.0)
                                        .color(TEXT_DIM),
                                )
                                .wrap(),
                            );
                        }
                    }
                },
            );
        });
    }

    fn show_skills(&mut self, ui: &mut egui::Ui) {
        let total_width = ui.available_width();
        let column_width = total_width.min(CHAT_COLUMN_MAX_WIDTH);
        let side_pad = ((total_width - column_width) * 0.5).max(0.0);

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(side_pad);
            ui.allocate_ui_with_layout(
                Vec2::new(column_width, ui.available_height()),
                Layout::top_down(Align::Min),
                |ui| {
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new("Skills & Compatibility")
                            .size(17.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new(
                            "Built-in J.A.R.V.I.S. capabilities and lightweight active-provider probes.",
                        )
                        .size(11.5)
                        .color(TEXT_DIM),
                    );
                    ui.add_space(12.0);
                    let checking = self.pending_compatibility.is_some();
                    let provider_busy = self.pending_swap.is_some();
                    let mut check_clicked = false;
                    ui.horizontal(|ui| {
                        let button = egui::Button::new(if checking {
                            "Checking..."
                        } else {
                            "Check Compatibility"
                        });
                        if ui.add_enabled(!checking && !provider_busy, button).clicked() {
                            check_clicked = true;
                        }
                        if checking {
                            ui.add(egui::Spinner::new().size(15.0).color(ACCENT_CYAN));
                        }
                    });
                    if check_clicked {
                        self.check_compatibility();
                    }
                    ui.label(
                        RichText::new("Probes run in the background and may take a few seconds.")
                            .size(10.5)
                            .color(TEXT_DIM),
                    );
                    ui.add_space(12.0);

                    let report = self.compatibility_report.clone();
                    let (models_status, models_explanation) = report
                        .as_ref()
                        .map(|report| {
                            (
                                report.models.status,
                                report.models.explanation.clone(),
                            )
                        })
                        .unwrap_or_else(|| {
                            (
                                CompatibilityStatus::Untested,
                                "Run Check Compatibility to probe /v1/models.".to_owned(),
                            )
                        });
                    show_skill_card(
                        ui,
                        "Provider /v1/models",
                        "Active provider connectivity and model discovery.",
                        models_status,
                        &models_explanation,
                    );

                    for (name, description, probe) in BUILT_IN_SKILLS {
                        let (status, explanation) = match probe {
                            SkillProbe::Streaming => report
                                .as_ref()
                                .map(|report| {
                                    (
                                        report.streaming.status,
                                        report.streaming.explanation.clone(),
                                    )
                                })
                                .unwrap_or_else(|| {
                                    (
                                        CompatibilityStatus::Untested,
                                        "Run Check Compatibility to test streaming deltas."
                                            .to_owned(),
                                    )
                                }),
                            SkillProbe::Reasoning => report
                                .as_ref()
                                .map(|report| {
                                    (
                                        report.reasoning.status,
                                        report.reasoning.explanation.clone(),
                                    )
                                })
                                .unwrap_or_else(|| {
                                    (
                                        CompatibilityStatus::Untested,
                                        "Run Check Compatibility to test thinking and reasoning_effort."
                                            .to_owned(),
                                    )
                                }),
                            SkillProbe::Local(explanation) => {
                                (CompatibilityStatus::Supported, explanation.to_owned())
                            }
                        };
                        show_skill_card(ui, name, description, status, &explanation);
                    }
                },
            );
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

                ui.add_space(14.0);
                ui.label(
                    RichText::new("Reasoning Effort")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                ui.add_space(4.0);
                let mut effort = self.draft_config.reasoning_effort;
                egui::ComboBox::from_id_salt("reasoning_effort_selector")
                    .selected_text(effort.label())
                    .width((field_width * 0.55).max(180.0))
                    .show_ui(ui, |ui| {
                        for option in ReasoningEffort::ALL {
                            ui.selectable_value(&mut effort, option, option.label());
                        }
                    });
                if effort != self.draft_config.reasoning_effort {
                    self.draft_config.reasoning_effort = effort;
                }
                ui.add_space(6.0);
                ui.add(
                    egui::Label::new(
                        RichText::new(concat!(
                            "Thinking off strips reasoning tags and omits reasoning_effort. ",
                            "LM Studio may ignore this field; non-reasoning models may return HTTP 400."
                        ))
                        .size(11.0)
                        .color(TEXT_DIM),
                    )
                    .wrap(),
                );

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
                ui.label(
                    RichText::new(format!(
                        "Thinking: {} · Reasoning effort: {}",
                        if self.active_config.thinking { "On" } else { "Off" },
                        self.active_config.reasoning_effort.label()
                    ))
                    .size(12.0)
                    .color(TEXT_SECONDARY),
                );
            });
    }
}

fn compatibility_colors(status: CompatibilityStatus) -> (Color32, Color32, Color32) {
    match status {
        CompatibilityStatus::Supported => (SUCCESS_BG, SUCCESS_BORDER, SUCCESS_TEXT),
        CompatibilityStatus::Unsupported => (
            BG_ERROR_BUBBLE,
            STROKE_ERROR_BUBBLE,
            ERROR_TEXT,
        ),
        CompatibilityStatus::PartialIgnored => {
            (ACCENT_BG_SOFT, ACCENT_BORDER_SOFT, ACCENT_TEXT)
        }
        CompatibilityStatus::Untested => (BG_SURFACE_ELEVATED, BORDER_HAIRLINE, TEXT_DIM),
    }
}

fn show_skill_card(
    ui: &mut egui::Ui,
    name: &str,
    description: &str,
    status: CompatibilityStatus,
    explanation: &str,
) {
    Frame::new()
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(name).size(12.5).strong().color(TEXT_PRIMARY));
                let (background, border, foreground) = compatibility_colors(status);
                Frame::new()
                    .fill(background)
                    .stroke(Stroke::new(1.0, border))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(Margin::symmetric(8, 3))
                    .show(ui, |ui| {
                        ui.label(RichText::new(status.label()).size(10.5).color(foreground));
                    });
            });
            ui.add(
                egui::Label::new(RichText::new(description).size(11.0).color(TEXT_DIM)).wrap(),
            );
            ui.add(
                egui::Label::new(RichText::new(explanation).size(11.0).color(TEXT_SECONDARY))
                    .wrap(),
            );
        });
    ui.add_space(8.0);
}

fn boot_progress(elapsed: Duration) -> f32 {
    (elapsed.as_secs_f32() / BOOT_DURATION.as_secs_f32()).clamp(0.0, 1.0)
}

fn boot_status(progress: f32) -> &'static str {
    if progress < 0.34 {
        "Initializing core..."
    } else if progress < 0.72 {
        "Loading workspace..."
    } else {
        "Ready"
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContentSegment {
    Prose(String),
    Code {
        language: String,
        code: String,
        closed: bool,
    },
}

/// Split Markdown prose and fenced code without external parsing crates.
pub fn split_fenced_code_blocks(input: &str) -> Vec<ContentSegment> {
    let mut segments = Vec::new();
    let mut prose = String::new();
    let mut open_code: Option<(String, String)> = None;

    for line in input.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let fence = trimmed.strip_prefix("```");
        let closing_fence = open_code.is_some()
            && fence
                .map(|after| after.trim().is_empty())
                .unwrap_or(false);
        if closing_fence {
            let (language, code_text) = open_code.take().unwrap();
            segments.push(ContentSegment::Code {
                language,
                code: code_text,
                closed: true,
            });
        } else if let Some((_, code)) = open_code.as_mut() {
            code.push_str(line);
        } else if let Some(after) = fence {
            if !prose.is_empty() {
                segments.push(ContentSegment::Prose(std::mem::take(&mut prose)));
            }
            open_code = Some((after.trim().to_owned(), String::new()));
        } else {
            prose.push_str(line);
        }
    }

    if let Some((language, code)) = open_code {
        segments.push(ContentSegment::Code {
            language,
            code,
            closed: false,
        });
    } else if !prose.is_empty() {
        segments.push(ContentSegment::Prose(prose));
    }
    segments
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum BubbleAction {
    None,
    Copy,
    Retry,
    Edit,
    CopyCode {
        scope: usize,
        block: usize,
        code: String,
    },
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

/// Build a self-contained coding request without relying on UI state.
pub fn build_coding_prompt(
    language: CodingLanguage,
    instruction: &str,
    code: &str,
    action: CodingAction,
) -> String {
    let instruction = if instruction.trim().is_empty() {
        "No additional instruction."
    } else {
        instruction.trim()
    };
    format!(
        "Language: {}\nTask: {}\nInstruction: {}\n\nCode/context:\n{}\n\nRequested response: {}",
        language.label(),
        action.label(),
        instruction,
        code,
        action.response_instruction()
    )
}

fn show_content_segments(
    ui: &mut egui::Ui,
    content: &str,
    max_width: f32,
    copy_scope: usize,
    copied_code: Option<usize>,
    streaming: bool,
    text_color: Color32,
) -> Option<BubbleAction> {
    let mut action = None;
    let mut code_index = 0usize;
    for segment in split_fenced_code_blocks(content) {
        match segment {
            ContentSegment::Prose(text) => {
                ui.add(
                    egui::Label::new(
                        RichText::new(text)
                            .size(13.5)
                            .line_height(Some(20.5))
                            .color(text_color),
                    )
                    .wrap()
                    .selectable(true),
                );
            }
            ContentSegment::Code {
                language,
                code,
                closed,
            } => {
                let copy_id = copy_scope
                    .saturating_mul(1000)
                    .saturating_add(code_index);
                let is_copied = copied_code == Some(copy_id);
                Frame::new()
                    .fill(BG_INPUT_WELL)
                    .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.set_max_width(max_width);
                        ui.horizontal(|ui| {
                            let language_label = if language.trim().is_empty() {
                                "code"
                            } else {
                                language.as_str()
                            };
                            ui.label(
                                RichText::new(language_label)
                                    .size(10.0)
                                    .color(ACCENT_TEXT),
                            );
                            if !closed && streaming {
                                ui.label(RichText::new("streaming...").size(10.0).color(TEXT_DIM));
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let label = if is_copied { "Copied" } else { "Copy code" };
                                let button = egui::Button::new(
                                    RichText::new(label).size(10.5).color(if is_copied {
                                        ACCENT_CYAN
                                    } else {
                                        TEXT_SECONDARY
                                    }),
                                )
                                .fill(BG_SURFACE_ELEVATED)
                                .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                                .corner_radius(CornerRadius::same(6))
                                .min_size(Vec2::new(76.0, 22.0));
                                if ui.add(button).clicked() {
                                    action = Some(BubbleAction::CopyCode {
                                        scope: copy_scope,
                                        block: code_index,
                                        code: code.clone(),
                                    });
                                }
                            });
                        });
                        ui.add(
                            egui::Label::new(
                                RichText::new(code.clone())
                                    .font(FontId::monospace(12.5))
                                    .color(TEXT_PRIMARY),
                            )
                            .wrap()
                            .selectable(true),
                        );
                    });
                code_index += 1;
            }
        }
        ui.add_space(8.0);
    }
    action
}

fn show_message_bubble_rich(
    ui: &mut egui::Ui,
    message: &DisplayMessage,
    max_width: f32,
    is_copied: bool,
    can_edit: bool,
    can_retry: bool,
    copy_scope: usize,
    copied_code: Option<usize>,
    streaming: bool,
) -> BubbleAction {
    let mut action = BubbleAction::None;

    match message.role {
        MessageRole::User => {
            ui.with_layout(Layout::top_down(Align::Max), |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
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
                let text_width = ui
                    .painter()
                    .layout_no_wrap(
                        message.content.clone(),
                        FontId::proportional(13.5),
                        Color32::WHITE,
                    )
                    .size()
                    .x;
                let content_width = text_width.clamp(40.0, max_width.max(40.0));
                Frame::new()
                    .fill(BG_USER_BUBBLE)
                    .stroke(Stroke::new(1.0, STROKE_USER_BUBBLE))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(Margin::symmetric(16, 12))
                    .show(ui, |ui| {
                        ui.set_width(content_width);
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
                            if let Some(content_action) = show_content_segments(
                                ui,
                                &message.content,
                                max_width,
                                copy_scope,
                                copied_code,
                                streaming,
                                text_color,
                            ) {
                                action = content_action;
                            }
                        });

                    if !is_error || can_retry {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            if !is_error && !message.content.trim().is_empty() {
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum SendButtonAction {
    None,
    Send,
    Stop,
}

fn show_send_button(ui: &mut egui::Ui, is_busy: bool, width: f32) -> SendButtonAction {
    let (fill, text_color, label, action) = if is_busy {
        (
            BG_ERROR_BUBBLE,
            ERROR_TEXT,
            "Stop",
            SendButtonAction::Stop,
        )
    } else {
        (
            ACCENT_BLUE,
            Color32::from_rgb(245, 251, 255),
            "Send",
            SendButtonAction::Send,
        )
    };
    let stroke = if is_busy {
        Stroke::new(1.0, STROKE_ERROR_BUBBLE)
    } else {
        Stroke::new(1.0, ACCENT_CYAN.gamma_multiply(0.5))
    };
    let button = egui::Button::new(RichText::new(label).size(12.5).strong().color(text_color))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(9))
        .min_size(Vec2::new(width, 32.0));
    if ui.add(button).clicked() {
        action
    } else {
        SendButtonAction::None
    }
}

/// Custom-painted restrained geometric arc/core emblem for J.A.R.V.I.S.
fn paint_core_emblem(painter: &Painter, center: egui::Pos2, radius: f32, glow: bool) {
    paint_core_emblem_animated(painter, center, radius, glow, 0.0, 1.0);
}

fn paint_core_emblem_animated(
    painter: &Painter,
    center: egui::Pos2,
    radius: f32,
    glow: bool,
    rotation: f32,
    pulse: f32,
) {
    if glow {
        painter.circle_filled(
            center,
            radius * 1.18,
            ACCENT_CYAN.gamma_multiply(0.08 * pulse),
        );
        painter.circle_filled(
            center,
            radius * 0.85,
            ACCENT_BLUE.gamma_multiply(0.10 * pulse),
        );
    }

    // Subtle dark backing disc.
    painter.circle_filled(center, radius * 0.92, Color32::from_rgb(13, 19, 30));

    // Outer segmented arc ring (3 balanced cyan arcs).
    let outer_r = radius * 0.92;
    let outer_stroke = Stroke::new((radius * 0.11).clamp(1.2, 2.6), ACCENT_CYAN);
    let dim_stroke = Stroke::new((radius * 0.08).clamp(1.0, 1.8), ACCENT_BORDER_SOFT);
    painter.circle_stroke(center, outer_r, dim_stroke);
    for i in 0..3 {
        let start = i as f32 * (TAU / 3.0) - PI * 0.5 + 0.18 + rotation;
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
        Tab::Memory => {
            let book = Rect::from_center_size(center, Vec2::new(11.0, 13.0));
            painter.rect_stroke(book, CornerRadius::same(2), stroke, StrokeKind::Inside);
            painter.line_segment(
                [pos2(center.x, book.top() + 2.0), pos2(center.x, book.bottom() - 2.0)],
                stroke,
            );
        }
        Tab::Skills => {
            painter.circle_stroke(center, 5.5, stroke);
            painter.circle_filled(center, 1.8, color);
            painter.line_segment(
                [pos2(center.x - 7.0, center.y), pos2(center.x + 7.0, center.y)],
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

const CODING_SYSTEM_PROMPT: &str =
    "You are J.A.R.V.I.S., a concise local coding assistant.";

/// Rolling conversation window: how many past user/assistant messages are
/// replayed to the model with each request (oldest beyond this are dropped).
fn capped_history_request_messages(messages: &[DisplayMessage], limit: usize) -> Vec<Message> {
    let kept: Vec<&DisplayMessage> = messages
        .iter()
        .filter(|message| matches!(message.role, MessageRole::User | MessageRole::Assistant))
        .collect();
    kept.iter()
        .skip(kept.len().saturating_sub(limit))
        .map(|message| match message.role {
            MessageRole::User => Message::user(message.content.clone()),
            _ => Message::assistant(message.content.clone()),
        })
        .collect()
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
        self.poll_events(ui.ctx());
        if !self.boot.complete {
            self.show_boot_splash(ui);
            if !self.boot.complete {
                return;
            }
        }
        let escape_pressed = ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape));
        if escape_pressed && self.active_stream.is_some() {
            self.cancel_active_stream();
        }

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
                    Tab::Memory => self.show_memory(ui),
                    Tab::Skills => self.show_skills(ui),
                    Tab::Connections => self.show_connections(ui),
                }
            });

        if self.active_stream.is_some()
            || self.pending_chat.is_some()
            || self.pending_swap.is_some()
            || self.pending_test.is_some()
            || self.pending_compatibility.is_some()
            || self.copied_message.is_some()
        {
            ui.ctx().request_repaint_after(REPAINT_INTERVAL);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            use std::sync::atomic::AtomicU64;
            use std::time::{SystemTime, UNIX_EPOCH};
            static NEXT_ID: AtomicU64 = AtomicU64::new(0);
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "jarvis-desktop-{}-{nonce}-{id}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn test_app_with_history(path: Option<PathBuf>) -> DesktopApp {
        let (command_tx, _command_rx) = mpsc::channel();
        let (event_tx, event_rx) = mpsc::channel();
        DesktopApp::new_with_history_path(
            command_tx,
            event_tx,
            event_rx,
            ConnectionConfig::offline(),
            "offline",
            "local echo",
            path,
        )
    }

    #[test]
    fn boot_progress_and_status_cover_the_five_second_launch() {
        assert_eq!(boot_progress(Duration::ZERO), 0.0);
        assert!((boot_progress(Duration::from_millis(2500)) - 0.5).abs() < 0.001);
        assert_eq!(boot_progress(BOOT_DURATION), 1.0);
        assert_eq!(boot_progress(Duration::from_secs(9)), 1.0);
        assert_eq!(boot_status(0.0), "Initializing core...");
        assert_eq!(boot_status(0.5), "Loading workspace...");
        assert_eq!(boot_status(1.0), "Ready");
        assert!(BootSplash::new().complete);
    }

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
    fn history_replays_recent_turns_and_drops_errors() {
        let display = |role: MessageRole, content: &str| DisplayMessage {
            role,
            content: content.to_owned(),
            timestamp: "00:00 UTC".to_owned(),
        };
        let messages = vec![
            display(MessageRole::Assistant, "greeting"),
            display(MessageRole::User, "q1"),
            display(MessageRole::Assistant, "a1"),
            display(MessageRole::Error, "boom"),
        ];
        let replayed =
            capped_history_request_messages(&messages, config::DEFAULT_MAX_HISTORY_MESSAGES);
        assert_eq!(
            replayed,
            vec![
                Message::assistant("greeting"),
                Message::user("q1"),
                Message::assistant("a1"),
            ]
        );
    }

    #[test]
    fn capped_history_respects_a_custom_limit() {
        let messages: Vec<DisplayMessage> = (0..10)
            .map(|i| DisplayMessage {
                role: if i % 2 == 0 {
                    MessageRole::User
                } else {
                    MessageRole::Assistant
                },
                content: format!("c{i}"),
                timestamp: "00:00 UTC".to_owned(),
            })
            .collect();
        let replayed = capped_history_request_messages(&messages, 4);
        assert_eq!(replayed.len(), 4);
        assert_eq!(replayed.first().unwrap().role, "user");
        assert_eq!(replayed.first().unwrap().content, "c6");
        assert_eq!(replayed.last().unwrap().content, "c9");
    }

    #[test]
    fn history_keeps_only_the_most_recent_window() {
        let messages: Vec<DisplayMessage> = (0..20)
            .map(|i| DisplayMessage {
                role: MessageRole::User,
                content: format!("m{i}"),
                timestamp: "00:00 UTC".to_owned(),
            })
            .collect();
        let replayed =
            capped_history_request_messages(&messages, config::DEFAULT_MAX_HISTORY_MESSAGES);
        assert_eq!(replayed.len(), config::DEFAULT_MAX_HISTORY_MESSAGES);
        assert_eq!(replayed.last().unwrap().content, "m19");
        assert_eq!(replayed.first().unwrap().content, "m8");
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

    #[test]
    fn fenced_splitter_preserves_prose_only_input() {
        assert_eq!(
            split_fenced_code_blocks("plain prose"),
            vec![ContentSegment::Prose("plain prose".to_owned())]
        );
    }

    #[test]
    fn fenced_splitter_handles_single_and_multiple_blocks() {
        let single = split_fenced_code_blocks("Before\n```rust\nfn main() {}\n```\nAfter");
        assert_eq!(single.len(), 3);
        match &single[1] {
            ContentSegment::Code {
                language,
                code,
                closed,
            } => {
                assert_eq!(language, "rust");
                assert!(code.contains("fn main()"));
                assert!(closed);
            }
            other => panic!("expected code block, got {other:?}"),
        }

        let multiple = split_fenced_code_blocks(
            "```python\nprint(1)\n```\ntext\n```js\nlet x = 1;\n```",
        );
        let code_blocks = multiple
            .iter()
            .filter(|segment| matches!(segment, ContentSegment::Code { .. }))
            .count();
        assert_eq!(code_blocks, 2);
    }

    #[test]
    fn fenced_splitter_keeps_unclosed_streaming_block() {
        let segments = split_fenced_code_blocks("before\n```rust\nfn main() {");
        assert!(matches!(
            segments.last(),
            Some(ContentSegment::Code {
                closed: false,
                ..
            })
        ));
    }

    #[test]
    fn coding_prompt_combines_language_instruction_code_and_action() {
        let prompt = build_coding_prompt(
            CodingLanguage::Rust,
            "focus on ownership",
            "fn main() {}",
            CodingAction::FindBugs,
        );
        assert!(prompt.contains("Language: Rust"));
        assert!(prompt.contains("Task: Find Bugs"));
        assert!(prompt.contains("Instruction: focus on ownership"));
        assert!(prompt.contains("fn main() {}"));
        assert!(prompt.contains("bugs, edge cases"));
    }

    #[test]
    fn assistant_and_coding_request_targets_are_isolated() {
        let (command_tx, _command_rx) = mpsc::channel();
        let (event_tx, event_rx) = mpsc::channel();
        let mut app = DesktopApp::new_with_history_path(
            command_tx,
            event_tx,
            event_rx,
            ConnectionConfig::offline(),
            "offline",
            "local echo",
            None,
        );
        app.push_target_message(
            RequestTarget::Assistant,
            MessageRole::User,
            "assistant prompt".to_owned(),
            None,
        );
        app.push_target_message(
            RequestTarget::Coding,
            MessageRole::User,
            "coding prompt".to_owned(),
            None,
        );
        assert_eq!(app.messages.len(), 2);
        assert_eq!(app.coding_messages.len(), 1);
        assert_eq!(app.coding_messages[0].content, "coding prompt");
        assert_eq!(app.message_metadata.len(), app.messages.len());
        assert_eq!(app.coding_metadata.len(), app.coding_messages.len());

        app.active_stream = Some(ActiveStream {
            request_id: 42,
            target: RequestTarget::Coding,
            cancel: Arc::new(AtomicBool::new(false)),
        });
        assert!(app.stream_matches(42, RequestTarget::Coding));
        assert!(!app.stream_matches(42, RequestTarget::Assistant));
        assert!(!app.stream_matches(41, RequestTarget::Coding));
    }

    #[test]
    fn desktop_history_loads_saved_transcripts_on_startup() {
        let dir = TestDir::new();
        let path = dir.0.join("desktop_history.json");
        let mut app = test_app_with_history(Some(path.clone()));
        app.push_target_message(
            RequestTarget::Assistant,
            MessageRole::User,
            "assistant prompt".to_owned(),
            Some("first".to_owned()),
        );
        app.push_target_message(
            RequestTarget::Coding,
            MessageRole::Assistant,
            "coding reply".to_owned(),
            Some("second".to_owned()),
        );
        drop(app);

        let reopened = test_app_with_history(Some(path));
        assert_eq!(reopened.messages.len(), 2);
        assert_eq!(reopened.messages[1].content, "assistant prompt");
        assert_eq!(reopened.message_metadata[1].as_deref(), Some("first"));
        assert_eq!(reopened.coding_messages.len(), 1);
        assert_eq!(reopened.coding_messages[0].content, "coding reply");
        assert_eq!(reopened.coding_metadata[0].as_deref(), Some("second"));
    }

    #[test]
    fn clear_wipes_persisted_state_for_each_tab() {
        let dir = TestDir::new();
        let path = dir.0.join("desktop_history.json");
        let mut app = test_app_with_history(Some(path.clone()));
        app.push_target_message(
            RequestTarget::Assistant,
            MessageRole::User,
            "assistant prompt".to_owned(),
            None,
        );
        app.push_target_message(
            RequestTarget::Coding,
            MessageRole::User,
            "keep until coding clear".to_owned(),
            None,
        );

        app.clear_chat();
        let after_chat_clear = memory::load_desktop_history(&path).unwrap();
        assert!(after_chat_clear.assistant.is_empty());
        assert_eq!(after_chat_clear.coding.len(), 1);

        app.clear_coding();
        let after_both_clear = memory::load_desktop_history(&path).unwrap();
        assert!(after_both_clear.assistant.is_empty());
        assert!(after_both_clear.coding.is_empty());
        drop(app);

        let reopened = test_app_with_history(Some(path));
        assert!(reopened.messages.is_empty());
        assert!(reopened.coding_messages.is_empty());
    }

    #[test]
    fn missing_or_corrupt_history_uses_fresh_defaults() {
        let dir = TestDir::new();
        let path = dir.0.join("desktop_history.json");
        let missing = test_app_with_history(Some(path.clone()));
        assert_eq!(missing.messages.len(), 1);
        assert_eq!(missing.messages[0].content, "Hello! J.A.R.V.I.S. is ready.");
        assert!(missing.coding_messages.is_empty());

        std::fs::write(&path, "not json").unwrap();
        let corrupt = test_app_with_history(Some(path));
        assert_eq!(corrupt.messages.len(), 1);
        assert_eq!(corrupt.messages[0].content, "Hello! J.A.R.V.I.S. is ready.");
        assert!(corrupt.coding_messages.is_empty());
    }
}
