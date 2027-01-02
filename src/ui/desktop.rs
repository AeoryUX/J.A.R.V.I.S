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
use crate::core::agent::{self, workspace::ProjectRoot};
use crate::core::config;
use crate::core::memory::{
    self, DesktopHistory, NoteContext, StoredMessage, StoredMessageRole, VaultNote,
};
use crate::providers::openai_compat::{
    CompatibilityReport, CompatibilityStatus, ConnectionConfig, OpenAiCompatProvider,
    ProviderPreset, ReasoningEffort, DEFAULT_SYSTEM_PROMPT,
};
use crate::ui::cli::EchoProvider;

const STATUS_PULSE_INTERVAL: Duration = Duration::from_millis(90);
const BOOT_DURATION: Duration = Duration::from_millis(4200);
const BOOT_EXIT_DURATION: Duration = Duration::from_millis(360);
const RIPPLE_DURATION: Duration = Duration::from_millis(750);
const MESSAGE_ENTER_DURATION: Duration = Duration::from_millis(240);
const COMPLETION_BADGE_DURATION: Duration = Duration::from_millis(4000);
const STALL_WARN_AFTER: Duration = Duration::from_secs(10);
const TEST_CONNECTION_TIMEOUT: Duration = Duration::from_secs(10);
const COPY_FEEDBACK_DURATION: Duration = Duration::from_millis(1800);
const CHAT_COLUMN_MAX_WIDTH: f32 = 820.0;
const SETTINGS_WIDTH: f32 = 720.0;
const SIDEBAR_WIDTH: f32 = 228.0;

const SPINNER_GLYPHS: [char; 10] = ['·', '✢', '✳', '✶', '✻', '✽', '✻', '✶', '✳', '✢'];
const BOOT_PHASES: [(&str, &str); 4] = [
    ("Core", "Initializing runtime"),
    ("Memory", "Loading transcript store"),
    ("Provider", "Preparing API client"),
    ("UI", "Warming workspace"),
];

const STARTER_PROMPTS: [&str; 4] = [
    "Summarize what you can help with",
    "Draft a crisp README outline",
    "Explain async vs threads in Rust",
    "Brainstorm a small weekend project",
];

// Navy + Black palette with crisp surfaces and restrained blue accents.
const BG_OBSIDIAN: Color32 = Color32::from_rgb(7, 10, 16); // #070A10 Canvas
const BG_CANVAS: Color32 = Color32::from_rgb(7, 10, 16); // #070A10 Canvas
const BG_PANEL: Color32 = Color32::from_rgb(13, 21, 38); // #0D1526 Panel
const BG_SURFACE: Color32 = Color32::from_rgb(19, 31, 56); // #131F38 Surface
const BG_SURFACE_ELEVATED: Color32 = Color32::from_rgb(23, 37, 66);
const BG_COMPOSER: Color32 = Color32::from_rgb(13, 21, 38); // #0D1526 Panel
const BG_INPUT_WELL: Color32 = Color32::from_rgb(9, 14, 24);

const BG_USER_BUBBLE: Color32 = Color32::from_rgb(19, 37, 70);
const STROKE_USER_BUBBLE: Color32 = Color32::from_rgb(44, 83, 148);
const BG_ASSISTANT_BUBBLE: Color32 = Color32::from_rgb(13, 21, 38); // #0D1526
const STROKE_ASSISTANT_BUBBLE: Color32 = Color32::from_rgb(31, 51, 92); // #1F335C
const BG_ERROR_BUBBLE: Color32 = Color32::from_rgb(40, 18, 25);
const STROKE_ERROR_BUBBLE: Color32 = Color32::from_rgb(122, 46, 58);

const BG_NAV_ACTIVE: Color32 = Color32::from_rgb(19, 31, 56); // #131F38
const BG_NAV_HOVER: Color32 = Color32::from_rgb(15, 25, 46);
const STROKE_NAV_ACTIVE: Color32 = Color32::from_rgb(40, 70, 126);
const BORDER_HAIRLINE: Color32 = Color32::from_rgb(31, 51, 92); // #1F335C
const BORDER_STRONG: Color32 = Color32::from_rgb(43, 72, 128);

const TEXT_PRIMARY: Color32 = Color32::from_rgb(230, 238, 248); // #E6EEF8
const TEXT_SECONDARY: Color32 = Color32::from_rgb(140, 163, 199); // #8CA3C7
const TEXT_DIM: Color32 = Color32::from_rgb(96, 118, 154);

const ACCENT_CYAN: Color32 = Color32::from_rgb(124, 196, 250); // #7CC4FA Glow/Shimmer
const ACCENT_BLUE: Color32 = Color32::from_rgb(59, 130, 246); // #3B82F6 Accent
const ACCENT_TEXT: Color32 = Color32::from_rgb(124, 196, 250); // #7CC4FA
const ACCENT_BG_SOFT: Color32 = Color32::from_rgb(14, 28, 56);
const ACCENT_BORDER_SOFT: Color32 = Color32::from_rgb(39, 79, 148);

const SUCCESS_DOT: Color32 = Color32::from_rgb(52, 211, 153); // #34D399 OK
const SUCCESS_BG: Color32 = Color32::from_rgb(11, 34, 29);
const SUCCESS_BORDER: Color32 = Color32::from_rgb(26, 92, 71);
const SUCCESS_TEXT: Color32 = Color32::from_rgb(167, 243, 208);
const WARN_COLOR: Color32 = Color32::from_rgb(251, 191, 36); // #FBBF24 Warn
const ERROR_TEXT: Color32 = Color32::from_rgb(248, 113, 113); // #F87171 Err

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

fn configure_system_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();

    #[cfg(windows)]
    {
        let load_font = |path: &str| -> Option<Arc<egui::FontData>> {
            std::fs::read(path)
                .ok()
                .map(|bytes| Arc::new(egui::FontData::from_owned(bytes)))
        };

        if let Some(segoe) = load_font(r"C:\Windows\Fonts\segoeui.ttf") {
            fonts.font_data.insert("segoe_ui".to_owned(), segoe);
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "segoe_ui".to_owned());
        }

        let mono_font = load_font(r"C:\Windows\Fonts\CascadiaMono.ttf")
            .or_else(|| load_font(r"C:\Windows\Fonts\consola.ttf"));
        if let Some(mono) = mono_font {
            fonts.font_data.insert("system_mono".to_owned(), mono);
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .insert(0, "system_mono".to_owned());
        }

        let mut prose_chain = fonts
            .families
            .get(&egui::FontFamily::Proportional)
            .cloned()
            .unwrap_or_default();
        if let Some(georgia) = load_font(r"C:\Windows\Fonts\georgia.ttf") {
            fonts.font_data.insert("georgia_prose".to_owned(), georgia);
            prose_chain.insert(0, "georgia_prose".to_owned());
        }
        fonts
            .families
            .insert(egui::FontFamily::Name("prose".into()), prose_chain);
    }

    #[cfg(not(windows))]
    {
        let prose_chain = fonts
            .families
            .get(&egui::FontFamily::Proportional)
            .cloned()
            .unwrap_or_default();
        fonts
            .families
            .insert(egui::FontFamily::Name("prose".into()), prose_chain);
    }

    ctx.set_fonts(fonts);
}

fn configure_theme(ctx: &egui::Context) {
    configure_system_fonts(ctx);
    ctx.set_theme(egui::Theme::Dark);
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG_CANVAS;
    visuals.window_fill = BG_PANEL;
    visuals.extreme_bg_color = BG_INPUT_WELL;
    visuals.faint_bg_color = BG_NAV_HOVER;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.selection.bg_fill = Color32::from_rgb(24, 52, 98);
    visuals.selection.stroke = Stroke::new(1.0, ACCENT_CYAN);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_HAIRLINE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.bg_fill = BG_SURFACE;
    visuals.widgets.inactive.weak_bg_fill = BG_SURFACE;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_HAIRLINE);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(8);
    visuals.widgets.hovered.bg_fill = BG_SURFACE_ELEVATED;
    visuals.widgets.hovered.weak_bg_fill = BG_SURFACE_ELEVATED;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_BLUE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(8);
    visuals.widgets.active.bg_fill = Color32::from_rgb(28, 45, 82);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(28, 45, 82);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT_CYAN);
    visuals.widgets.active.corner_radius = CornerRadius::same(8);
    visuals.window_corner_radius = CornerRadius::same(12);
    visuals.popup_shadow = egui::epaint::Shadow {
        offset: [0, 8],
        blur: 22,
        spread: 0,
        color: Color32::from_black_alpha(150),
    };
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(14.0, 8.0);
    style.spacing.scroll.bar_width = 6.0;
    ctx.set_style_of(egui::Theme::Dark, style);
}

fn parse_reduce_motion(value: Option<&str>) -> bool {
    value
        .map(|raw| {
            matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn read_reduce_motion_env() -> bool {
    parse_reduce_motion(std::env::var("JARVIS_REDUCE_MOTION").ok().as_deref())
}

fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    a + (b - a) * t
}

fn ease_out_cubic(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    1.0 - inv * inv * inv
}

#[cfg(test)]
fn ease_in_out_cubic(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    if t < 0.5 {
        4.0 * t * t * t
    } else {
        1.0 - (-2.0 * t + 2.0).powi(3) * 0.5
    }
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let ch = |x: u8, y: u8| -> u8 { (x as f32 + (y as f32 - x as f32) * t).round() as u8 };
    Color32::from_rgba_unmultiplied(ch(a.r(), b.r()), ch(a.g(), b.g()), ch(a.b(), b.b()), ch(a.a(), b.a()))
}

fn ping_pong_glyph_index(elapsed_secs: f64, frame_duration: f64, len: usize) -> usize {
    if len == 0 || frame_duration <= 0.0 || elapsed_secs <= 0.0 {
        return 0;
    }
    let step = (elapsed_secs / frame_duration).floor() as usize;
    step % len
}

fn shimmer_intensity(char_index: usize, char_count: usize, phase: f32) -> f32 {
    if char_count == 0 {
        return 0.0;
    }
    let norm = if char_count == 1 {
        0.5
    } else {
        char_index as f32 / (char_count - 1) as f32
    };
    let wave_pos = phase.rem_euclid(1.4) - 0.2;
    let dist = (norm - wave_pos).abs();
    (1.0 - (dist / 0.24)).clamp(0.0, 1.0).powi(2)
}

fn is_stalled(elapsed_since_progress: Duration) -> bool {
    elapsed_since_progress >= STALL_WARN_AFTER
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
    ModelDetected {
        id: u64,
        models: Option<Vec<String>>,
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
        "Code Workspace",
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

struct SonarRipple {
    origin: egui::Pos2,
    spawned: Instant,
}

struct ActiveStream {
    request_id: u64,
    target: RequestTarget,
    started: Instant,
    last_progress: Instant,
    cancel: Arc<AtomicBool>,
}

struct CompletionBadge {
    target: RequestTarget,
    elapsed_ms: u64,
    finished_at: Instant,
}

struct BootSplash {
    started: Instant,
    exit_started: Option<Instant>,
    ripples: Vec<SonarRipple>,
    cursor_offset: Vec2,
    complete: bool,
}

impl BootSplash {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            exit_started: None,
            ripples: Vec::new(),
            cursor_offset: Vec2::ZERO,
            // Unit tests never need to wait through the visual launch animation.
            complete: cfg!(test),
        }
    }

    fn begin_exit(&mut self) {
        if self.exit_started.is_none() {
            self.exit_started = Some(Instant::now());
        }
    }

    fn exit_progress(&self) -> f32 {
        match self.exit_started {
            Some(at) => (at.elapsed().as_secs_f32() / BOOT_EXIT_DURATION.as_secs_f32()).clamp(0.0, 1.0),
            None => 0.0,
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

struct ProjectWorkspace {
    folder: String,
    root: Option<ProjectRoot>,
    draft: String,
    limit: usize,
    history_start: usize,
    session: Option<agent::Session>,
    timelines: Vec<agent::Timeline>,
    error: Option<String>,
    single_file: bool,
}

impl Default for ProjectWorkspace {
    fn default() -> Self {
        Self {
            folder: String::new(),
            root: None,
            draft: String::new(),
            limit: 8,
            history_start: 0,
            session: None,
            timelines: Vec::new(),
            error: None,
            single_file: false,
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
    project: ProjectWorkspace,
    memory: MemoryWorkspace,
    boot: BootSplash,
    active_stream: Option<ActiveStream>,
    completion_badge: Option<CompletionBadge>,
    message_entered_at: Vec<Instant>,
    coding_entered_at: Vec<Instant>,
    detected_model: Option<String>,
    active_probe: Option<u64>,
    models_verified: Option<bool>,
    reduce_motion: bool,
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
        let now = Instant::now();
        let settled = now
            .checked_sub(MESSAGE_ENTER_DURATION * 2)
            .unwrap_or(now);
        let message_entered_at = vec![settled; messages.len()];
        let coding_entered_at = vec![settled; coding_messages.len()];
        let mut app = Self {
            command_tx,
            event_tx,
            event_rx,
            messages,
            message_metadata,
            coding_messages,
            coding_metadata,
            coding: CodingWorkspace::default(),
            project: ProjectWorkspace::default(),
            memory: MemoryWorkspace::default(),
            boot: BootSplash::new(),
            active_stream: None,
            completion_badge: None,
            message_entered_at,
            coding_entered_at,
            detected_model: None,
            active_probe: None,
            models_verified: None,
            reduce_motion: read_reduce_motion_env(),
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
        };
        if !cfg!(test) {
            app.spawn_model_probe();
        }
        app
    }

    fn spawn_model_probe(&mut self) {
        let config = &self.active_config;
        if config.preset.is_offline()
            || !config.model.trim().is_empty()
            || config.validate().is_err()
        {
            return;
        }
        let probe_config = config.clone();
        let id = self.alloc_id();
        self.active_probe = Some(id);
        let event_tx = self.event_tx.clone();
        thread::spawn(move || {
            let provider = OpenAiCompatProvider::from_config(&probe_config)
                .with_timeout(Duration::from_secs(4));
            let models = provider.list_models().ok();
            let _ = event_tx.send(WorkerEvent::ModelDetected { id, models });
        });
    }

    // Only the latest probe of the applied endpoint can change its status.
    // An empty successful response verifies connectivity without naming a model.
    fn record_models(&mut self, id: u64, models: Option<&[String]>) {
        if self.active_probe == Some(id) {
            self.active_probe = None;
            self.models_verified = Some(models.is_some());
            self.detected_model = models.and_then(|list| list.first()).cloned();
        }
    }

    fn connection_status(&self) -> (&'static str, Color32) {
        if self.pending_swap.is_some() {
            ("Reconnecting…", WARN_COLOR)
        } else if self.active_config.preset.is_offline() {
            ("Offline echo", ACCENT_BLUE)
        } else {
            match self.models_verified {
                None => ("Not probed", WARN_COLOR),
                Some(true) => ("Connected", SUCCESS_DOT),
                Some(false) => ("Probe failed", WARN_COLOR),
            }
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
                self.message_entered_at.push(Instant::now());
            }
            RequestTarget::Coding => {
                self.coding_messages.push(message);
                self.coding_metadata.push(metadata);
                self.coding_entered_at.push(Instant::now());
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

    fn archive_agent(&mut self) {
        if let Some(session) = self.project.session.take() {
            let timeline = session.close();
            if !timeline.rows.is_empty() {
                if self.project.timelines.len() >= 12 {
                    self.project.timelines.remove(0);
                }
                self.project.timelines.push(timeline);
            }
        }
    }

    fn finish_stream_event(&mut self, target: RequestTarget) {
        if target == RequestTarget::Coding {
            self.archive_agent();
        }
        self.active_stream = None;
        if target == RequestTarget::Assistant {
            self.pending_chat = None;
        }
    }

    fn cancel_active_stream(&mut self) {
        if self.project.session.is_some() {
            self.archive_agent();
            self.stream_text.clear();
        }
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
        self.poll_agent();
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
        if let Some(badge) = &self.completion_badge {
            if badge.finished_at.elapsed() >= COMPLETION_BADGE_DURATION {
                self.completion_badge = None;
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
                        if let Some(active) = self.active_stream.as_mut() {
                            active.last_progress = Instant::now();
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
                        if let Some(session) = self.project.session.as_mut() {
                            if session.accept(&content) {
                                continue;
                            }
                        }
                        let elapsed_ms = self.project.session.as_ref()
                            .map_or(elapsed_ms, |s| s.started.elapsed().as_millis() as u64);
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
                        self.completion_badge = Some(CompletionBadge {
                            target,
                            elapsed_ms,
                            finished_at: Instant::now(),
                        });
                        self.finish_stream_event(target);
                        self.scroll_to_bottom = true;
                    }
                    WorkerEvent::Cancelled { request_id, target } => {
                        if !self.stream_matches(request_id, target) {
                            continue;
                        }
                        if self.project.session.is_some() {
                            self.stream_text.clear();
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
                        if self.project.session.is_some() {
                            self.stream_text.clear();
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
                        self.detected_model = None;
                        self.active_config = config;
                        self.active_probe = None;
                        self.models_verified = None;
                        self.spawn_model_probe();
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
                        self.record_models(id, result.as_deref().ok());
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
                    WorkerEvent::ModelDetected { id, models } => {
                        self.record_models(id, models.as_deref());
                    }
                    WorkerEvent::CompatibilityResult { id, report } => {
                        if self.pending_compatibility != Some(id) {
                            continue;
                        }
                        self.pending_compatibility = None;
                        if self.active_probe == Some(id) {
                            match report.models.status {
                                CompatibilityStatus::Supported => {
                                    self.active_probe = None;
                                    self.models_verified = Some(true);
                                }
                                CompatibilityStatus::PartialIgnored => self.record_models(id, Some(&[])),
                                CompatibilityStatus::Unsupported => self.record_models(id, None),
                                CompatibilityStatus::Untested => self.active_probe = None,
                            }
                        }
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
        let now = Instant::now();
        self.active_stream = Some(ActiveStream {
            request_id: id,
            target: RequestTarget::Assistant,
            started: now,
            last_progress: now,
            cancel: cancel.clone(),
        });
        self.completion_badge = None;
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
        if let Some(root) = &self.project.root {
            match root.read(self.coding.path.trim()) {
                Ok(text) => {
                    self.coding.code = text;
                    self.coding.prompt.clear();
                    self.coding.error = None;
                }
                Err(e) => self.coding.error = Some(e),
            }
            return;
        }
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
        let mut request_messages = vec![Message::system(CODING_SYSTEM_PROMPT)];
        request_messages.extend(capped_history_request_messages(
            &self.coding_messages,
            self.max_coding_history_messages,
        ));
        self.send_coding_turn(request_messages, Arc::new(AtomicBool::new(false)));
    }

    fn submit_project(&mut self) {
        if self.active_stream.is_some()
            || self.pending_swap.is_some()
            || self.project.draft.trim().is_empty()
        {
            return;
        }
        let Some(root) = self.project.root.clone() else {
            return;
        };
        let prompt = std::mem::take(&mut self.project.draft);
        self.push_target_message(RequestTarget::Coding, MessageRole::User, prompt, None);
        let mut messages = vec![Message::system(agent::protocol::PROMPT)];
        messages.extend(capped_history_request_messages(
            &self.coding_messages[self.project.history_start..],
            self.max_coding_history_messages,
        ));
        let cancel = Arc::new(AtomicBool::new(false));
        if !self.active_config.preset.is_offline() {
            self.project.session = Some(agent::Session::new(
                root,
                self.coding_messages.len() - 1,
                self.project.limit,
                messages.clone(),
                cancel.clone(),
            ));
        }
        self.send_coding_turn(messages, cancel);
    }

    fn poll_agent(&mut self) {
        let Some(session) = self.project.session.as_mut() else {
            return;
        };
        match session.poll() {
            agent::Next::Wait => {}
            agent::Next::Request(messages) => {
                if let Some(active) = &self.active_stream {
                    self.send_coding_turn(messages, active.cancel.clone());
                }
            }
            agent::Next::End(summary) => {
                let elapsed_ms = session.started.elapsed().as_millis() as u64;
                let target = RequestTarget::Coding;
                self.finish_stream_event(target);
                self.push_target_message(target, MessageRole::Assistant, summary, None);
                self.completion_badge = Some(CompletionBadge {
                    target,
                    elapsed_ms,
                    finished_at: Instant::now(),
                });
            }
        }
    }

    fn send_coding_turn(&mut self, request_messages: Vec<Message>, cancel: Arc<AtomicBool>) {
        let id = self.alloc_id();
        let now = Instant::now();
        self.active_stream = Some(ActiveStream {
            request_id: id,
            target: RequestTarget::Coding,
            started: now,
            last_progress: now,
            cancel: cancel.clone(),
        });
        self.completion_badge = None;
        self.stream_text.clear();
        match self.command_tx.send(WorkerCommand::Chat {
            request_id: id,
            target: RequestTarget::Coding,
            messages: request_messages,
            cancel,
        }) {
            Ok(()) => {}
            Err(_) => {
                self.finish_stream_event(RequestTarget::Coding);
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
        if self.active_target() == Some(RequestTarget::Coding) {
            self.invalidate_active_stream();
        }
        self.project.timelines.clear();
        self.project.history_start = 0;
        self.project.draft.clear();
        self.coding_messages.clear();
        self.coding_metadata.clear();
        self.coding_entered_at.clear();
        self.completion_badge = None;
        self.coding.prompt.clear();
        self.coding.error = None;
        self.coding.copied = None;
        if self.active_stream.is_none() {
            self.stream_text.clear();
        }
        self.persist_history();
    }

    fn clear_chat(&mut self) {
        if self.active_target() != Some(RequestTarget::Coding) {
            self.invalidate_active_stream();
        }
        self.memory.context = None;
        self.messages.clear();
        self.message_metadata.clear();
        self.message_entered_at.clear();
        self.completion_badge = None;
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
        if config.preset == self.active_config.preset
            && config.base_url.trim() == self.active_config.base_url.trim()
            && config.api_key.trim() == self.active_config.api_key.trim()
        {
            self.active_probe = Some(id);
        }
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
        if !self.active_config.preset.is_offline() {
            self.active_probe = Some(id);
        }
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
        let time = ui.input(|i| i.time);
        let progress = boot_progress(self.boot.started.elapsed());
        if progress >= 1.0 && self.boot.exit_started.is_none() {
            if self.reduce_motion {
                self.boot.complete = true;
                return;
            }
            self.boot.begin_exit();
        }

        let key_skip = ui.input_mut(|input| {
            input.consume_key(Modifiers::NONE, Key::Escape)
                || input.consume_key(Modifiers::NONE, Key::Enter)
                || input.consume_key(Modifiers::NONE, Key::Space)
        });
        let (pointer_clicked, pointer_pos) =
            ui.input(|input| (input.pointer.primary_clicked(), input.pointer.interact_pos()));

        if key_skip {
            if self.reduce_motion {
                self.boot.complete = true;
                return;
            }
            self.boot.begin_exit();
        }
        if pointer_clicked {
            if let Some(origin) = pointer_pos {
                self.boot.ripples.push(SonarRipple {
                    origin,
                    spawned: Instant::now(),
                });
            }
            if self.reduce_motion {
                self.boot.complete = true;
                return;
            }
            self.boot.begin_exit();
        }

        let exit_t = if self.reduce_motion {
            0.0
        } else {
            ease_out_cubic(self.boot.exit_progress())
        };
        if self.boot.exit_started.is_some() && self.boot.exit_progress() >= 1.0 {
            self.boot.complete = true;
            return;
        }
        let fade = (1.0 - exit_t).clamp(0.0, 1.0);
        let scale = lerp_f32(1.0, 0.94, exit_t);

        let background = ui.max_rect();
        let bg_alpha = (fade * 255.0).round() as u8;
        ui.painter().rect_filled(
            background,
            CornerRadius::same(0),
            Color32::from_rgba_unmultiplied(BG_CANVAS.r(), BG_CANVAS.g(), BG_CANVAS.b(), bg_alpha),
        );

        // Smooth subtle cursor pull/tilt on the rotating core rings.
        let target_offset = if self.reduce_motion {
            Vec2::ZERO
        } else if let Some(pos) = ui.input(|i| i.pointer.hover_pos()) {
            let delta = pos - background.center();
            Vec2::new(
                (delta.x / (background.width().max(1.0) * 0.5)).clamp(-1.0, 1.0) * 10.0,
                (delta.y / (background.height().max(1.0) * 0.5)).clamp(-1.0, 1.0) * 8.0,
            )
        } else {
            Vec2::ZERO
        };
        self.boot.cursor_offset = Vec2::new(
            lerp_f32(self.boot.cursor_offset.x, target_offset.x, 0.14),
            lerp_f32(self.boot.cursor_offset.y, target_offset.y, 0.14),
        );

        // Expanding sonar ripples on click.
        self.boot
            .ripples
            .retain(|ripple| ripple.spawned.elapsed() < RIPPLE_DURATION);
        if !self.reduce_motion {
            for ripple in &self.boot.ripples {
                let rt = (ripple.spawned.elapsed().as_secs_f32()
                    / RIPPLE_DURATION.as_secs_f32())
                .clamp(0.0, 1.0);
                let eased = ease_out_cubic(rt);
                let radius = 12.0 + eased * 180.0;
                let alpha = ((1.0 - eased) * 0.55 * fade).clamp(0.0, 1.0);
                ui.painter().circle_stroke(
                    ripple.origin,
                    radius,
                    Stroke::new(1.8 * (1.0 - eased * 0.5), ACCENT_CYAN.gamma_multiply(alpha)),
                );
                if rt > 0.12 {
                    ui.painter().circle_stroke(
                        ripple.origin,
                        radius * 0.62,
                        Stroke::new(1.0, ACCENT_BLUE.gamma_multiply(alpha * 0.65)),
                    );
                }
            }
        }

        let painter = ui.painter().clone();
        let center = pos2(
            background.center().x + self.boot.cursor_offset.x,
            background.center().y - 68.0 * scale + self.boot.cursor_offset.y,
        );
        let core_radius = 52.0 * scale;
        let rot = if self.reduce_motion {
            0.0
        } else {
            time as f32 * 0.9
        };
        let pulse = if self.reduce_motion {
            1.0
        } else {
            0.78 + 0.22 * (time as f32 * 3.0).sin()
        };

        // Layered rotating navy rings and radial ticks.
        paint_boot_rings(
            &painter,
            center,
            core_radius,
            self.boot.cursor_offset,
            rot,
            pulse * fade,
        );
        paint_core_emblem_animated(&painter, center, core_radius * 0.66, true, rot * 1.15, pulse * fade);

        // Title and phased typewriter boot log.
        let title_pos = pos2(background.center().x, center.y + core_radius + 44.0 * scale);
        painter.text(
            title_pos,
            Align2::CENTER_CENTER,
            "J.A.R.V.I.S.",
            FontId::proportional(24.0 * scale),
            TEXT_PRIMARY.gamma_multiply(fade),
        );

        let log_top = title_pos.y + 30.0 * scale;
        let log_left = background.center().x - 148.0;
        let phase_count = BOOT_PHASES.len();
        let phase_span = 1.0 / phase_count as f32;
        let shimmer_phase = if self.reduce_motion {
            0.5
        } else {
            (time as f32 * 1.25).rem_euclid(1.4)
        };
        for (idx, (tag, desc)) in BOOT_PHASES.iter().enumerate() {
            let phase_start = idx as f32 * phase_span;
            let phase_local = ((progress - phase_start) / phase_span).clamp(0.0, 1.0);
            if phase_local <= 0.0 && idx > 0 {
                continue;
            }
            let row_y = log_top + idx as f32 * 21.0 * scale;
            let full_line = format!("[{tag}] {desc}");
            let is_done = progress >= (idx + 1) as f32 * phase_span;
            let visible_chars = if is_done || self.reduce_motion {
                full_line.chars().count()
            } else {
                ((full_line.chars().count() as f32) * ease_out_cubic(phase_local))
                    .ceil()
                    .max(1.0) as usize
            };
            let shown: String = full_line.chars().take(visible_chars).collect();
            let line_pos = pos2(log_left, row_y);

            if is_done {
                painter.text(
                    line_pos,
                    Align2::LEFT_CENTER,
                    format!("{shown}  ✓"),
                    FontId::monospace(12.0),
                    lerp_color(TEXT_SECONDARY, SUCCESS_DOT, 0.45).gamma_multiply(fade),
                );
            } else {
                paint_shimmer_text(
                    &painter,
                    line_pos,
                    &shown,
                    FontId::monospace(12.0),
                    TEXT_SECONDARY.gamma_multiply(fade),
                    ACCENT_CYAN.gamma_multiply(fade),
                    shimmer_phase,
                    self.reduce_motion,
                );
            }
        }

        // Progress bar with moving highlight sweep.
        let bar_y = log_top + phase_count as f32 * 21.0 * scale + 18.0;
        let bar_rect = Rect::from_center_size(pos2(background.center().x, bar_y), Vec2::new(296.0 * scale, 5.0));
        painter.rect_filled(bar_rect, CornerRadius::same(3), BG_SURFACE.gamma_multiply(fade));
        if progress > 0.0 {
            let fill_w = (bar_rect.width() * progress).clamp(2.0, bar_rect.width());
            let fill = Rect::from_min_size(bar_rect.min, Vec2::new(fill_w, bar_rect.height()));
            painter.rect_filled(fill, CornerRadius::same(3), ACCENT_BLUE.gamma_multiply(fade));
            if !self.reduce_motion {
                let sweep_x = fill.left() + fill.width() * (time as f32 * 0.9).rem_euclid(1.0);
                let hl = Rect::from_center_size(
                    pos2(sweep_x, fill.center().y),
                    Vec2::new(34.0_f32.min(fill.width()), fill.height()),
                );
                painter.rect_filled(hl, CornerRadius::same(3), ACCENT_CYAN.gamma_multiply(0.75 * fade));
            }
        }

        // Subtle skip hint.
        painter.text(
            pos2(background.center().x, bar_y + 24.0),
            Align2::CENTER_CENTER,
            "Click or press Enter / Esc to enter workspace",
            FontId::proportional(11.0),
            TEXT_DIM.gamma_multiply(fade),
        );

        ui.ctx().request_repaint();
    }

    fn show_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        // Brand header with custom-painted geometric arc/core emblem.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            let (emblem_rect, _) = ui.allocate_exact_size(Vec2::splat(30.0), Sense::hover());
            paint_core_emblem(ui.painter(), emblem_rect.center(), 13.5, true);
            ui.label(
                RichText::new("J.A.R.V.I.S.")
                    .size(16.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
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
        self.nav_item(ui, Tab::Coding, "Code", None);
        ui.add_space(2.0);
        self.nav_item(ui, Tab::Memory, "Memory", None);
        ui.add_space(2.0);
        self.nav_item(ui, Tab::Skills, "Skills", None);
        ui.add_space(2.0);
        self.nav_item(ui, Tab::Connections, "Providers", None);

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
        let (status, dot_color) = self.connection_status();
        let pulse = if self.reduce_motion {
            0.55
        } else {
            let t = ui.input(|i| i.time) as f32;
            0.35 + 0.65 * (0.5 + 0.5 * (t * 2.1).sin())
        };
        let provider_text = if self.pending_swap.is_some() {
            "Reconnecting...".to_owned()
        } else {
            truncate_with_ellipsis(self.active_config.preset.short_label(), 22)
        };
        let model_label = resolve_active_model_label(
            &self.active_config,
            self.detected_model.as_deref(),
        );
        let model_text = if self.pending_swap.is_none()
            && !self.active_config.preset.is_offline()
            && self.models_verified != Some(true)
        {
            status.to_owned()
        } else {
            truncate_with_ellipsis(&model_label, 24)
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
        ui.painter().circle_filled(
            dot_center,
            4.5 + pulse * 1.4,
            dot_color.gamma_multiply(0.16 + 0.14 * pulse),
        );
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
            .on_hover_text(format!("{status} · {model_label}\nClick to configure providers"))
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
        let title = match self.tab {
            Tab::Assistant => "Assistant",
            Tab::Coding => "Code",
            Tab::Memory => "Memory",
            Tab::Skills => "Skills",
            Tab::Connections => "Providers",
        };

        ui.horizontal(|ui| {
            ui.label(
                RichText::new(title)
                    .size(19.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if self.tab == Tab::Assistant {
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
                    if !self.messages.is_empty() {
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

    fn show_assistant(&mut self, ui: &mut egui::Ui) {
        let is_empty_state = !has_user_turn(&self.messages) && self.pending_chat.is_none();
        let is_busy = self.active_stream.is_some() || self.pending_chat.is_some() || self.pending_swap.is_some();
        // Reserve the measured footer, including wrapped drafts and validation errors.
        let footer_id = ui.scope_id().with("composer_height");
        let footer_height = ui.data(|d| d.get_temp::<f32>(footer_id)).unwrap_or(84.0);
        let scroll_height = (ui.available_height() - footer_height - 16.0).max(100.0);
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
                                let enter_t = if self.reduce_motion {
                                    1.0
                                } else {
                                    self.message_entered_at
                                        .get(index)
                                        .map(|at| {
                                            ease_out_cubic(
                                                (at.elapsed().as_secs_f32()
                                                    / MESSAGE_ENTER_DURATION.as_secs_f32())
                                                .clamp(0.0, 1.0),
                                            )
                                        })
                                        .unwrap_or(1.0)
                                };
                                if enter_t < 1.0 {
                                    ui.add_space((1.0 - enter_t) * 10.0);
                                    ui.set_opacity(enter_t);
                                }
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
                                if enter_t < 1.0 {
                                    ui.set_opacity(1.0);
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
                                let (elapsed, stalled) = self
                                    .active_stream
                                    .as_ref()
                                    .map(|s| (s.started.elapsed(), is_stalled(s.last_progress.elapsed())))
                                    .unwrap_or((Duration::ZERO, false));
                                show_thinking_bubble_animated(
                                    ui,
                                    "Thinking",
                                    elapsed,
                                    stalled,
                                    self.reduce_motion,
                                );
                                ui.add_space(14.0);
                            } else if self.active_target() == Some(RequestTarget::Assistant) {
                                let (elapsed, stalled) = self
                                    .active_stream
                                    .as_ref()
                                    .map(|s| (s.started.elapsed(), is_stalled(s.last_progress.elapsed())))
                                    .unwrap_or((Duration::ZERO, false));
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
                                show_stream_status_line(
                                    ui,
                                    "Streaming",
                                    elapsed,
                                    stalled,
                                    self.reduce_motion,
                                );
                                ui.add_space(14.0);
                            } else if self.pending_chat.is_some() {
                                show_thinking_bubble_animated(
                                    ui,
                                    "Connecting",
                                    Duration::ZERO,
                                    false,
                                    self.reduce_motion,
                                );
                                ui.add_space(14.0);
                            } else if let Some(badge) = &self.completion_badge {
                                if badge.target == RequestTarget::Assistant {
                                    show_completion_badge(ui, badge.elapsed_ms, badge.finished_at);
                                    ui.add_space(10.0);
                                }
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
        let height = self.show_composer(ui);
        if (height - footer_height).abs() > 0.5 {
            ui.data_mut(|d| d.insert_temp(footer_id, height));
            ui.ctx().request_discard("composer height changed");
        }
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
            let (status, _) = self.connection_status();
            let subtitle = if self.pending_swap.is_some() {
                status.to_owned()
            } else if self.active_config.preset.is_offline() {
                "Running in Offline Echo mode — local responses, no network needed.".to_owned()
            } else {
                format!("{} · {status}", self.status_label)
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

    fn show_composer_footer(&mut self, ui: &mut egui::Ui, project: bool) {
        let model = resolve_active_model_label(&self.active_config, self.detected_model.as_deref());
        let (status, dot) = self.connection_status();
        let label = if self.pending_swap.is_some() {
            status
        } else if self.active_config.preset.is_offline() {
            "Offline Echo"
        } else if self.active_config.model.trim().is_empty() && self.detected_model.is_none() {
            "Server default"
        } else {
            &model
        };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for (key, hint) in [("Enter", "to send"), ("Shift+Enter", "for newline")] {
                Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(Margin::symmetric(5, 2))
                    .show(ui, |ui| {
                        ui.label(RichText::new(key).size(10.5).color(TEXT_SECONDARY));
                    });
                ui.label(RichText::new(hint).size(11.0).color(TEXT_DIM));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if project {
                    if ui.link("Clear").clicked() {
                        self.clear_coding();
                    }
                    ui.add_space(6.0);
                } else if !self.input.is_empty() {
                    ui.label(
                        RichText::new(format_char_count(&self.input))
                            .size(11.0)
                            .color(TEXT_DIM),
                    );
                    ui.add_space(6.0);
                }
                let tip = if project && self.active_config.preset.is_offline() {
                    "Offline Echo · project tools disabled".to_owned()
                } else {
                    format!("{model} · {status}")
                };
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(6.0), Sense::hover());
                ui.painter().circle_filled(rect.center(), 2.5, dot);
                ui.add(
                    egui::Label::new(RichText::new(label).size(11.0).color(TEXT_SECONDARY))
                        .truncate(),
                )
                .on_hover_text(tip);
            });
        });
    }

    fn show_composer(&mut self, ui: &mut egui::Ui) -> f32 {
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

                    let send_width = 88.0;
                    let border_stroke = if is_busy {
                        let pulse = if self.reduce_motion {
                            0.6
                        } else {
                            0.45 + 0.55 * (0.5 + 0.5 * (ui.input(|i| i.time) as f32 * 3.0).sin())
                        };
                        Stroke::new(1.0, lerp_color(ACCENT_BLUE, ACCENT_CYAN, pulse))
                    } else if had_focus {
                        Stroke::new(1.0, ACCENT_BLUE)
                    } else {
                        Stroke::new(1.0, BORDER_STRONG)
                    };

                    let frame_response = Frame::new()
                        .fill(BG_COMPOSER)
                        .stroke(border_stroke)
                        .corner_radius(CornerRadius::same(14))
                        .inner_margin(Margin::symmetric(14, 10))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 12.0;
                                let width = ui.available_width() - send_width - ui.spacing().item_spacing.x;
                                let input_response = ui.allocate_ui_with_layout(
                                    Vec2::new(width, 112.0),
                                    Layout::top_down(Align::Min),
                                    |ui| {
                                        egui::ScrollArea::vertical()
                                            .id_salt("composer_scroll")
                                            .min_scrolled_height(32.0)
                                            .max_height(112.0)
                                            .auto_shrink([false, true])
                                            .show(ui, |ui| {
                                                ui.add(
                                                    egui::TextEdit::multiline(&mut self.input)
                                                        .id(composer_id)
                                                        .frame(Frame::NONE)
                                                        .align(Align2::LEFT_CENTER)
                                                        .min_size(Vec2::new(0.0, 32.0))
                                                        .font(FontId::proportional(14.0))
                                                        .desired_rows(1)
                                                        .desired_width(f32::INFINITY)
                                                        .hint_text(
                                                            RichText::new("Message J.A.R.V.I.S...")
                                                                .size(14.0)
                                                                .extra_letter_spacing(0.0)
                                                                .color(TEXT_DIM),
                                                        ),
                                                )
                                            })
                                            .inner
                                    },
                                ).inner;
                                if self.focus_composer {
                                    input_response.request_focus();
                                    self.focus_composer = false;
                                }
                                if input_response.changed() {
                                    self.input_error = None;
                                }

                                show_send_button(ui, is_busy, send_width)
                            }).inner
                        });

                    self.show_composer_footer(ui, false);

                    let send_requested = matches!(frame_response.inner, SendButtonAction::Send)
                        || send_from_enter;
                    match frame_response.inner {
                        SendButtonAction::Stop => self.cancel_active_stream(),
                        _ if send_requested && !is_busy => self.send_message(),
                        _ => {}
                    }
                },
            );
        }).response.rect.height()
    }

    fn show_code_output(&mut self, ui: &mut egui::Ui, column_width: f32, project: bool) {
        let is_busy = self.active_stream.is_some() || self.pending_swap.is_some();
        let coding_active = self.active_target() == Some(RequestTarget::Coding);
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
                    let copy_id = scope.saturating_mul(1000).saturating_add(block);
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
            if project {
                for timeline in self.project.timelines.iter().filter(|t| t.anchor == index) {
                    show_timeline(ui, timeline, self.reduce_motion);
                }
                if let Some(session) = &mut self.project.session {
                    if session.timeline.anchor == index {
                        if let Some(approve) =
                            show_timeline(ui, &session.timeline, self.reduce_motion)
                        {
                            session.decide(approve);
                        }
                    }
                }
            }
            ui.add_space(12.0);
        }
        let waiting = self.project.session.as_ref().is_some_and(|s| !s.thinking());
        let structured =
            self.project.session.is_some() && self.stream_text.trim_start().starts_with(['{', '`']);
        if waiting {
            // The live tool row owns the progress display while the model is idle.
        } else if coding_active && (self.stream_text.trim().is_empty() || structured) {
            let (elapsed, stalled) = self
                .active_stream
                .as_ref()
                .map(|s| (s.started.elapsed(), is_stalled(s.last_progress.elapsed())))
                .unwrap_or((Duration::ZERO, false));
            show_thinking_bubble_animated(ui, "Thinking", elapsed, stalled, self.reduce_motion);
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
                    let copy_id = scope.saturating_mul(1000).saturating_add(block);
                    copy_code_clicked = Some((copy_id, code));
                }
                BubbleAction::Retry | BubbleAction::Edit => {}
            }
        } else if self.coding_messages.is_empty() {
            ui.label(
                RichText::new(if project {
                    "Ask about this project or describe a change. Edits and commands need your approval."
                } else {
                    "Load or paste code, choose a task, then Run."
                })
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
        if let Some(badge) = &self.completion_badge {
            if badge.target == RequestTarget::Coding {
                show_completion_badge(ui, badge.elapsed_ms, badge.finished_at);
            }
        }
        if project {
            if let Some(prompt) = retry_prompt.or(edit_prompt) {
                self.project.draft = prompt;
            }
        } else {
            if let Some(prompt) = retry_prompt {
                self.invalidate_active_stream();
                self.coding.prompt = prompt;
            }
            if let Some(prompt) = edit_prompt {
                self.invalidate_active_stream();
                self.coding.instruction = prompt;
            }
        }
    }

    fn show_project_controls(&mut self, ui: &mut egui::Ui) {
        let busy = self.active_stream.is_some() || self.pending_swap.is_some();
        ui.add_enabled_ui(!busy, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                Frame::new()
                    .fill(BG_INPUT_WELL)
                    .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                    .corner_radius(CornerRadius::same(18))
                    .inner_margin(Margin::same(3))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        ui.spacing_mut().button_padding = Vec2::new(12.0, 4.0);
                        for (snippet, label) in [(false, "Agent"), (true, "Snippet")] {
                            let selected = self.project.single_file == snippet;
                            let pill = egui::Button::new(RichText::new(label).size(12.0).color(
                                if selected {
                                    TEXT_PRIMARY
                                } else {
                                    TEXT_SECONDARY
                                },
                            ))
                            .fill(if selected {
                                BG_NAV_ACTIVE
                            } else {
                                Color32::TRANSPARENT
                            })
                            .stroke(if selected {
                                Stroke::new(1.0, ACCENT_BORDER_SOFT)
                            } else {
                                Stroke::NONE
                            })
                            .corner_radius(CornerRadius::same(14))
                            .min_size(Vec2::new(76.0, 26.0));
                            if ui.add(pill).clicked() {
                                self.project.single_file = snippet;
                            }
                        }
                    });
                if !self.project.single_file {
                    ui.label(RichText::new("Max turns").size(12.0).color(TEXT_SECONDARY));
                    ui.add(egui::DragValue::new(&mut self.project.limit).range(1..=20));
                    if let Some(s) = &self.project.session {
                        ui.label(
                            RichText::new(format!("Turn {}/{}", s.turn, s.limit))
                                .color(ACCENT_CYAN),
                        );
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Project").size(12.0).color(TEXT_SECONDARY));
                let loaded = self.project.root.is_some();
                let width = ui.available_width() - 92.0;
                ui.add_enabled(
                    !loaded,
                    egui::TextEdit::singleline(&mut self.project.folder)
                        .hint_text("Enter a local project folder")
                        .margin(Margin::symmetric(10, 7))
                        .desired_width(width),
                );
                if ui
                    .add_sized(
                        [80.0, 32.0],
                        egui::Button::new(if loaded { "Close" } else { "Open" }),
                    )
                    .clicked()
                {
                    self.project.error = None;
                    if loaded {
                        self.project = ProjectWorkspace {
                            single_file: self.project.single_file,
                            limit: self.project.limit,
                            ..Default::default()
                        };
                    } else {
                        let path = PathBuf::from(self.project.folder.trim().trim_matches('"'));
                        match ProjectRoot::open(&path) {
                            Ok(root) => {
                                self.project.folder = path.display().to_string();
                                self.project.root = Some(root);
                                self.project.single_file = false;
                                self.project.history_start = self.coding_messages.len();
                            }
                            Err(e) => self.project.error = Some(e),
                        }
                    }
                }
            });
        });
        if let Some(error) = &self.project.error {
            ui.label(RichText::new(error).color(ERROR_TEXT));
        }
    }

    fn show_project_chat(&mut self, ui: &mut egui::Ui) {
        let active = self.active_target() == Some(RequestTarget::Coding);
        let busy = self.active_stream.is_some() || self.pending_swap.is_some();
        let width = ui.available_width().min(CHAT_COLUMN_MAX_WIDTH);
        let height = (ui.available_height() - 100.0).max(80.0);
        egui::ScrollArea::vertical()
            .id_salt("agent_transcript")
            .auto_shrink([false, false])
            .max_height(height)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(((ui.available_width() - width) * 0.5).max(0.0));
                    ui.vertical(|ui| {
                        ui.set_width(width);
                        ui.spacing_mut().item_spacing.x = 8.0;
                        self.show_code_output(ui, width, true);
                    });
                });
            });
        let id = Id::unique("project_prompt");
        let enter = !busy
            && ui.memory(|m| m.has_focus(id))
            && ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter));
        ui.vertical_centered(|ui| {
            ui.set_width(width);
            let action = Frame::new()
                .fill(BG_COMPOSER)
                .stroke(Stroke::new(
                    1.0,
                    if active { ACCENT_BLUE } else { BORDER_STRONG },
                ))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let w = ui.available_width() - 88.0 - ui.spacing().item_spacing.x;
                        ui.allocate_ui_with_layout(
                            Vec2::new(w, 40.0),
                            Layout::top_down(Align::Min),
                            |ui| {
                                egui::ScrollArea::vertical()
                                    .id_salt("project_draft")
                                    .min_scrolled_height(40.0)
                                    .max_height(40.0)
                                    .show(ui, |ui| {
                                        ui.add(
                                            egui::TextEdit::multiline(&mut self.project.draft)
                                                .id(id)
                                                .frame(Frame::NONE)
                                                .font(FontId::proportional(14.0))
                                                .align(Align2::LEFT_CENTER)
                                                .desired_rows(1)
                                                .min_size(Vec2::new(0.0, 40.0))
                                                .desired_width(f32::INFINITY)
                                                .hint_text("Ask J.A.R.V.I.S. about this project…"),
                                        );
                                    });
                            },
                        );
                        ui.add_enabled_ui(!busy || active, |ui| show_send_button(ui, active, 88.0))
                            .inner
                    })
                    .inner
                })
                .inner;
            if matches!(action, SendButtonAction::Stop) {
                self.cancel_active_stream();
            } else if enter || matches!(action, SendButtonAction::Send) {
                self.submit_project();
                ui.memory_mut(|m| m.request_focus(id));
            }
            self.show_composer_footer(ui, true);
        });
    }

    fn show_coding(&mut self, ui: &mut egui::Ui) {
        centered_column(ui, CHAT_COLUMN_MAX_WIDTH, |ui| {
            ui.add_space(10.0);
            self.show_project_controls(ui);
            if self.project.single_file {
                self.show_snippet(ui);
            } else if self.project.root.is_some() {
                self.show_project_chat(ui);
            } else {
                egui::ScrollArea::vertical().id_salt("project_welcome").show(ui, |ui| {
                    ui.add_space(20.0);
                    ui.label(RichText::new("Open a project to start").size(17.0).strong().color(TEXT_PRIMARY));
                    ui.label(RichText::new("Enter a folder above to explore files and review proposed edits, or choose Snippet to work with pasted code.").size(13.0).color(TEXT_SECONDARY));
                    if !self.coding_messages.is_empty() {
                        ui.add_space(16.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Code history").strong());
                            if ui.link("Clear").clicked() { self.clear_coding(); }
                        });
                        self.show_code_output(ui, ui.available_width(), true);
                    }
                });
            }
        });
    }

    fn show_snippet(&mut self, ui: &mut egui::Ui) {
        let is_busy = self.active_stream.is_some() || self.pending_swap.is_some();
        let coding_active = self.active_target() == Some(RequestTarget::Coding);
        egui::ScrollArea::vertical()
            .id_salt("code_workspace_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let total_width = ui.available_width();
                let column_width = total_width.min(CHAT_COLUMN_MAX_WIDTH);
                let side_pad = ((total_width - column_width) * 0.5).max(0.0);

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(side_pad);
                    ui.vertical(|ui| {
                        ui.set_width(column_width);
                        ui.add_space(16.0);
                        ui.label(
                            RichText::new("Code workspace")
                                .size(17.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                        );
                        ui.add_space(2.0);
                        ui.label(
                            RichText::new("Language-aware code context and streaming answers")
                                .size(11.5)
                                .color(TEXT_DIM),
                        );
                        ui.add_space(18.0);

                        // Language selector row with explicit spacing so label never overlaps dropdown.
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 12.0;
                            ui.label(
                                RichText::new("Language")
                                    .size(12.0)
                                    .color(TEXT_SECONDARY),
                            );
                            let mut selected = self.coding.language;
                            egui::ComboBox::from_id_salt("coding_language_selector")
                                .width(140.0)
                                .selected_text(selected.label())
                                .show_ui(ui, |ui| {
                                    for language in CodingLanguage::ALL {
                                        ui.selectable_value(
                                            &mut selected,
                                            language,
                                            language.label(),
                                        );
                                    }
                                });
                            if selected != self.coding.language {
                                self.coding.language = selected;
                                self.coding.prompt.clear();
                            }
                        });
                        ui.add_space(16.0);

                        // File loader row.
                        ui.label(
                            RichText::new("Load a local file (256 KB max)")
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        let mut load_clicked = false;
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 10.0;
                            ui.add(
                                egui::TextEdit::singleline(&mut self.coding.path)
                                    .desired_width(ui.available_width() - 72.0 - ui.spacing().item_spacing.x)
                                    .margin(Margin::symmetric(10, 7))
                                    .hint_text(if self.project.root.is_some() {
                                        "Project-relative path, e.g. src/main.rs"
                                    } else { "C:/path/to/file.rs" }),
                            );
                            let load_btn = egui::Button::new(
                                RichText::new("Load").size(12.0).color(TEXT_PRIMARY),
                            )
                            .fill(BG_SURFACE)
                            .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                            .corner_radius(CornerRadius::same(8))
                            .min_size(Vec2::new(72.0, 32.0));
                            if ui.add(load_btn).clicked() {
                                load_clicked = true;
                            }
                        });
                        if load_clicked {
                            self.load_coding_file();
                        }
                        if let Some(error) = &self.coding.error {
                            ui.add_space(6.0);
                            ui.label(RichText::new(error).size(11.0).color(ERROR_TEXT));
                        }
                        ui.add_space(16.0);

                        // Code editor with a single crisp border (no double nested border).
                        ui.label(
                            RichText::new("Code")
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        Frame::new()
                            .fill(BG_INPUT_WELL)
                            .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(12, 10))
                            .show(ui, |ui| {
                                ui.set_min_width(ui.available_width());
                                ui.add(
                                    egui::TextEdit::multiline(&mut self.coding.code)
                                        .frame(Frame::NONE)
                                        .font(FontId::monospace(12.5))
                                        .desired_rows(10)
                                        .desired_width(f32::INFINITY)
                                        .hint_text("Paste code or load a file above..."),
                                );
                            });
                        ui.add_space(16.0);

                        // Task instruction input.
                        ui.label(
                            RichText::new("Task instruction (optional)")
                                .size(12.0)
                                .color(TEXT_SECONDARY),
                        );
                        ui.add(
                            egui::TextEdit::multiline(&mut self.coding.instruction)
                                .desired_rows(2)
                                .desired_width(f32::INFINITY)
                                .margin(Margin::symmetric(10, 8))
                                .hint_text("Add constraints, goals, or context..."),
                        );
                        ui.add_space(14.0);

                        // Task preset chips neatly grouped with comfortable spacing.
                        let mut prepare_action = None;
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(10.0, 8.0);
                            for action in [
                                CodingAction::Explain,
                                CodingAction::FindBugs,
                                CodingAction::Refactor,
                                CodingAction::WriteTests,
                            ] {
                                let chip = egui::Button::new(
                                    RichText::new(action.label())
                                        .size(12.0)
                                        .color(TEXT_SECONDARY),
                                )
                                .fill(BG_PANEL)
                                .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                                .corner_radius(CornerRadius::same(8))
                                .min_size(Vec2::new(92.0, 30.0));
                                if ui.add(chip).clicked() {
                                    prepare_action = Some(action);
                                }
                            }
                        });
                        if let Some(action) = prepare_action {
                            self.prepare_coding_action(action);
                        }
                        if !self.coding.prompt.is_empty() {
                            ui.add_space(12.0);
                            ui.label(RichText::new("Prepared prompt").size(11.0).color(TEXT_DIM));
                            ui.add_space(4.0);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&self.coding.prompt)
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                )
                                .wrap()
                                .selectable(true),
                            );
                        }

                        // Clear visual gap before primary action row.
                        ui.add_space(18.0);
                        let mut run_clicked = false;
                        let mut stop_clicked = false;
                        let mut copy_clicked = false;
                        let mut clear_clicked = false;
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 10.0;
                            if coding_active {
                                let stop_btn = egui::Button::new(
                                    RichText::new("Stop")
                                        .size(12.5)
                                        .strong()
                                        .color(ERROR_TEXT),
                                )
                                .fill(BG_ERROR_BUBBLE)
                                .stroke(Stroke::new(1.0, STROKE_ERROR_BUBBLE))
                                .corner_radius(CornerRadius::same(8))
                                .min_size(Vec2::new(88.0, 34.0));
                                if ui.add(stop_btn).clicked() {
                                    stop_clicked = true;
                                }
                            } else {
                                let run_btn = egui::Button::new(
                                    RichText::new("Run")
                                        .size(12.5)
                                        .strong()
                                        .color(Color32::from_rgb(245, 250, 255)),
                                )
                                .fill(ACCENT_BLUE)
                                .stroke(Stroke::new(1.0, ACCENT_CYAN.gamma_multiply(0.5)))
                                .corner_radius(CornerRadius::same(8))
                                .min_size(Vec2::new(88.0, 34.0));
                                if ui.add_enabled(!is_busy, run_btn).clicked() {
                                    run_clicked = true;
                                }
                            }
                            let copy_btn = egui::Button::new(
                                RichText::new("Copy").size(12.0).color(TEXT_SECONDARY),
                            )
                            .fill(BG_SURFACE)
                            .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                            .corner_radius(CornerRadius::same(8))
                            .min_size(Vec2::new(76.0, 34.0));
                            if ui.add(copy_btn).clicked() {
                                copy_clicked = true;
                            }
                            let clear_btn = egui::Button::new(
                                RichText::new("Clear").size(12.0).color(TEXT_SECONDARY),
                            )
                            .fill(BG_SURFACE)
                            .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
                            .corner_radius(CornerRadius::same(8))
                            .min_size(Vec2::new(76.0, 34.0));
                            if ui.add(clear_btn).clicked() {
                                clear_clicked = true;
                            }
                        });

                        ui.add_space(18.0);
                        ui.separator();
                        ui.add_space(10.0);
                        ui.label(RichText::new("Output").size(13.0).strong().color(TEXT_PRIMARY));
                        ui.add_space(8.0);
                        self.show_code_output(ui, column_width, false);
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

                        if stop_clicked {
                            self.cancel_active_stream();
                        }
                        if run_clicked {
                            self.submit_coding();
                        }
                        if clear_clicked {
                            self.clear_coding();
                        }
                        ui.add_space(24.0);
                    });
                });
            });
    }

    fn show_memory(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("memory_workspace_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| self.show_memory_form(ui));
    }

    fn show_memory_form(&mut self, ui: &mut egui::Ui) {
        ui.add_space(20.0);
        centered_column(ui, SETTINGS_WIDTH, |ui| {
            settings_card().show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                self.show_vault_controls(ui);
            });
        });
        ui.add_space(20.0);
    }

    fn show_vault_controls(&mut self, ui: &mut egui::Ui) {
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
        let used = self
            .memory
            .context
            .as_ref()
            .map_or(0, |context| context.total_bytes);
        let capacity = memory::MAX_CONTEXT_BYTES;
        let usage = if used == 0 {
            "0".to_owned()
        } else if used < 11 {
            "<0.01".to_owned()
        } else if used < 1024 {
            format!("{:.2}", used as f64 / 1024.0)
        } else {
            format!("{:.1}", used as f64 / 1024.0)
        };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            ui.label(
                RichText::new(format!("{usage} / {} KB bound", capacity / 1024))
                    .size(11.5)
                    .color(if used == 0 { TEXT_DIM } else { ACCENT_TEXT }),
            );
            let (track, _) =
                ui.allocate_exact_size(Vec2::new(ui.available_width(), 5.0), Sense::hover());
            ui.painter()
                .rect_filled(track, CornerRadius::same(3), BG_INPUT_WELL);
            if used > 0 {
                let fraction = (used as f32 / capacity as f32).min(1.0);
                let mut filled = track;
                filled.set_width((track.width() * fraction).max(2.0));
                ui.painter()
                    .rect_filled(filled, CornerRadius::same(3), ACCENT_CYAN);
            }
        });
        ui.add_space(12.0);
        ui.label(
            RichText::new("Obsidian Vault folder path")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        let mut scan_clicked = false;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            ui.add(
                egui::TextEdit::singleline(&mut self.memory.vault_path)
                    .desired_width(ui.available_width() - 98.0 - ui.spacing().item_spacing.x)
                    .margin(Margin::symmetric(10, 7))
                    .hint_text("C:/Users/.../Documents/Obsidian/Vault"),
            );
            if ui
                .add(
                    egui::Button::new(RichText::new("Scan vault").size(12.0))
                        .min_size(Vec2::new(98.0, 32.0)),
                )
                .clicked()
            {
                scan_clicked = true;
            }
        });
        if scan_clicked {
            self.scan_memory_vault();
        }
        ui.add_space(4.0);
        ui.label(
            RichText::new(
                "Recursive .md scan · skips .obsidian/ and .trash/ · 32 KB/note, 64 KB total",
            )
            .size(10.5)
            .color(TEXT_DIM),
        );
        if let Some(error) = &self.memory.error {
            ui.add_space(6.0);
            ui.label(RichText::new(error).size(11.0).color(ERROR_TEXT));
        }
        if let Some(status) = &self.memory.status {
            ui.add_space(6.0);
            ui.label(RichText::new(status).size(11.0).color(ACCENT_TEXT));
        }

        ui.add_space(16.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            ui.label(
                RichText::new("Search notes")
                    .size(12.0)
                    .color(TEXT_SECONDARY),
            );
            ui.add(
                egui::TextEdit::singleline(&mut self.memory.search)
                    .desired_width((ui.available_width() - 100.0).min(320.0))
                    .margin(Margin::symmetric(10, 6))
                    .hint_text("Filter by note name or path"),
            );
            ui.label(
                RichText::new(format!("{} note(s)", self.memory.notes.len()))
                    .size(11.5)
                    .color(TEXT_DIM),
            );
        });
        ui.add_space(8.0);
        let query = self.memory.search.to_lowercase();
        let mut toggled_note = None;
        egui::ScrollArea::vertical()
            .id_salt("memory_note_list")
            .max_height(220.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                let mut visible = 0usize;
                for note in self.memory.notes.iter().filter(|note| {
                    query.is_empty() || note.relative_path.to_lowercase().contains(&query)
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

        ui.add_space(14.0);
        let mut bind_clicked = false;
        let mut clear_clicked = false;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            if ui
                .add(
                    egui::Button::new(RichText::new("Bind selected notes").size(12.0))
                        .min_size(Vec2::new(146.0, 32.0)),
                )
                .clicked()
            {
                bind_clicked = true;
            }
            if ui
                .add(
                    egui::Button::new(RichText::new("Clear bound context").size(12.0))
                        .min_size(Vec2::new(146.0, 32.0)),
                )
                .clicked()
            {
                clear_clicked = true;
            }
        });
        if bind_clicked {
            self.bind_selected_notes();
        }
        if clear_clicked {
            self.clear_bound_notes();
        }

        ui.add_space(16.0);
        ui.label(
            RichText::new("Or attach a specific .md file")
                .size(12.0)
                .color(TEXT_SECONDARY),
        );
        let mut attach_clicked = false;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            ui.add(
                egui::TextEdit::singleline(&mut self.memory.attach_path)
                    .desired_width(ui.available_width() - 76.0 - ui.spacing().item_spacing.x)
                    .margin(Margin::symmetric(10, 7))
                    .hint_text("C:/path/to/note.md"),
            );
            if ui
                .add(
                    egui::Button::new(RichText::new("Attach").size(12.0))
                        .min_size(Vec2::new(76.0, 32.0)),
                )
                .clicked()
            {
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
                    RichText::new(format!("{} · {} chars", block.name, block.characters))
                        .size(11.0)
                        .strong()
                        .color(TEXT_SECONDARY),
                );
                ui.add(
                    egui::Label::new(RichText::new(block.preview(140)).size(11.0).color(TEXT_DIM))
                        .wrap(),
                );
            }
        }
    }

    fn show_skills(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("skills_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let total_width = ui.available_width();
                let column_width = total_width.min(CHAT_COLUMN_MAX_WIDTH);
                let side_pad = ((total_width - column_width) * 0.5).max(0.0);

                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(side_pad);
                    ui.vertical(|ui| {
                        ui.set_width(column_width);
                        ui.add_space(16.0);

                        // Section header row with right-aligned Check Compatibility button.
                        let checking = self.pending_compatibility.is_some();
                        let provider_busy = self.pending_swap.is_some();
                        let mut check_clicked = false;
                        ui.horizontal_top(|ui| {
                            let heading_width = ui.available_width() - 188.0;
                            ui.vertical(|ui| {
                                ui.set_width(heading_width);
                                ui.spacing_mut().item_spacing.y = 5.0;
                                ui.label(
                                    RichText::new("Skills & Compatibility")
                                        .size(17.0)
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                );
                                ui.label(
                                    RichText::new(
                                        "Built-in capabilities and active-provider probes. Probes run in the background.",
                                    )
                                    .size(11.5)
                                    .color(TEXT_DIM),
                                );
                            });
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let button = egui::Button::new(
                                    RichText::new(if checking {
                                        "Checking..."
                                    } else {
                                        "Check Compatibility"
                                    })
                                    .size(12.0)
                                    .strong()
                                    .color(if checking {
                                        TEXT_SECONDARY
                                    } else {
                                        Color32::from_rgb(245, 250, 255)
                                    }),
                                )
                                .fill(if checking { BG_SURFACE } else { ACCENT_BLUE })
                                .stroke(Stroke::new(
                                    1.0,
                                    if checking {
                                        BORDER_HAIRLINE
                                    } else {
                                        ACCENT_CYAN.gamma_multiply(0.5)
                                    },
                                ))
                                .corner_radius(CornerRadius::same(8))
                                .min_size(Vec2::new(146.0, 32.0));
                                if ui.add_enabled(!checking && !provider_busy, button).clicked() {
                                    check_clicked = true;
                                }
                                if checking {
                                    ui.add(egui::Spinner::new().size(14.0).color(ACCENT_CYAN));
                                }
                            });
                        });
                        if check_clicked {
                            self.check_compatibility();
                        }

                        ui.add_space(20.0);

                        let report = self.compatibility_report.clone();
                        let (models_status, models_explanation) = report
                            .as_ref()
                            .map(|report| {
                                (report.models.status, report.models.explanation.clone())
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
                            show_skill_card(
                                ui,
                                name,
                                description,
                                status,
                                &explanation,
                            );
                        }
                        ui.add_space(20.0);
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
                centered_column(ui, SETTINGS_WIDTH, |ui| self.show_connections_form(ui));
                ui.add_space(20.0);
            });
    }

    fn show_connections_form(&mut self, ui: &mut egui::Ui) {
        settings_card()
            .show(ui, |ui| {
                let field_width = ui.available_width();
                ui.set_min_width(field_width);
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
                    .width(field_width.min(360.0))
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
                        ui.spacing_mut().item_spacing.x = 12.0;
                        let key_width = ui.available_width() - 68.0 - ui.spacing().item_spacing.x;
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
                                .min_size(Vec2::new(68.0, 32.0)),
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
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;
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
                            .color(Color32::from_rgb(245, 250, 255)),
                    )
                    .fill(if swapping { BG_SURFACE_ELEVATED } else { ACCENT_BLUE })
                    .stroke(Stroke::new(1.0, ACCENT_CYAN.gamma_multiply(0.5)))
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

        // Active connection summary card (exact same width as Provider Settings card).
        Frame::new()
            .fill(BG_SURFACE)
            .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::symmetric(24, 18))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(
                    RichText::new("Active Connection")
                        .size(13.5)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.add_space(8.0);
                ui.label(
                    RichText::new(format!("Provider: {}", self.active_config.preset.label()))
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                let (live_status, color) = self.connection_status();
                ui.label(RichText::new(format!("Status: {live_status}")).size(12.0).color(color));
                if !self.active_config.preset.is_offline() {
                    let model_display = resolve_active_model_label(
                        &self.active_config,
                        self.detected_model.as_deref(),
                    );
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

fn centered_column(ui: &mut egui::Ui, max_width: f32, contents: impl FnOnce(&mut egui::Ui)) {
    let width = ui.available_width().min(max_width);
    let inset = (ui.available_width() - width) * 0.5;
    let height = ui.available_height();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.add_space(inset);
        ui.allocate_ui_with_layout(
            Vec2::new(width, height),
            Layout::top_down(Align::Min),
            |ui| {
                ui.set_width(width);
                ui.spacing_mut().item_spacing.x = 10.0;
                contents(ui);
            },
        );
    });
}

fn settings_card() -> Frame {
    Frame::new()
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::symmetric(24, 22))
}

fn show_timeline(
    ui: &mut egui::Ui,
    timeline: &agent::Timeline,
    reduce_motion: bool,
) -> Option<bool> {
    use agent::Status;
    let mut decision = None;
    for (index, row) in timeline.rows.iter().enumerate() {
        ui.push_id(("agent_tool", timeline.anchor, index), |ui| {
            let review = row.status == Status::Review;
            let running = row.status == Status::Running;
            let (state, color) = match row.status {
                Status::Running => ("Running", ACCENT_CYAN),
                Status::Review => ("Review", ACCENT_CYAN),
                Status::Done => ("Done", SUCCESS_TEXT),
                Status::Failed => ("Failed", ERROR_TEXT),
                Status::Rejected => ("Rejected", WARN_COLOR),
                Status::Cancelled => ("Stopped", TEXT_DIM),
            };
            let render = |ui: &mut egui::Ui| {
                egui::ScrollArea::vertical()
                    .max_height(198.0)
                    .min_scrolled_height(26.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        if review && row.output.starts_with("@@") {
                            ui.spacing_mut().item_spacing.y = 2.0;
                            for line in row.output.lines() {
                                let color = match line.chars().next() {
                                    Some('+') => ACCENT_CYAN,
                                    Some('-') => ERROR_TEXT,
                                    _ => TEXT_DIM,
                                };
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(line).monospace().size(12.0).color(color),
                                    )
                                    .wrap(),
                                );
                            }
                        } else {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&row.output)
                                        .monospace()
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                )
                                .wrap()
                                .selectable(true),
                            );
                        }
                    });
            };
            if review {
                Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(1.0, BORDER_STRONG))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(Margin::same(14))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(
                            RichText::new("Approval required")
                                .size(11.5)
                                .color(ACCENT_CYAN),
                        );
                        ui.add(
                            egui::Label::new(
                                RichText::new(&row.label).monospace().color(TEXT_PRIMARY),
                            )
                            .wrap(),
                        );
                        render(ui);
                        ui.horizontal(|ui| {
                            if ui.button("Reject").clicked() {
                                decision = Some(false);
                            }
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Approve").color(Color32::WHITE),
                                    )
                                    .fill(ACCENT_BLUE),
                                )
                                .clicked()
                            {
                                decision = Some(true);
                            }
                        });
                    });
            } else {
                let summary = truncate_with_ellipsis(&row.label, 52);
                let title = if running {
                    summary
                } else {
                    format!(
                        "{summary}  ·  {state}  ·  {:.1}s",
                        row.elapsed.as_secs_f32()
                    )
                };
                egui::CollapsingHeader::new(RichText::new(title).size(12.0).color(color))
                    .id_salt("details")
                    .default_open(running && row.label.starts_with("Run "))
                    .show(ui, render);
                if running {
                    show_stream_status_line(ui, state, row.started.elapsed(), false, reduce_motion);
                }
            }
        });
    }
    decision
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
    let pill_label = match status {
        CompatibilityStatus::Unsupported => "Unavailable",
        other => other.label(),
    };
    let (background, border, foreground) = compatibility_colors(status);

    Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(16, 12))
        .show(ui, |ui| {
            let inner_width = ui.available_width();
            ui.set_min_width(inner_width);
            ui.horizontal_top(|ui| {
                // Left column: title + description + probe explanation.
                let text_col_w = (inner_width - 120.0).max(140.0);
                ui.vertical(|ui| {
                    ui.set_width(text_col_w);
                    ui.spacing_mut().item_spacing.y = 5.0;
                    ui.label(RichText::new(name).size(13.0).strong().color(TEXT_PRIMARY));
                    ui.add(
                        egui::Label::new(
                            RichText::new(description).size(11.5).color(TEXT_SECONDARY),
                        )
                        .wrap(),
                    );
                    ui.add(
                        egui::Label::new(RichText::new(explanation).size(11.0).color(TEXT_DIM))
                            .wrap(),
                    );
                });

                // Right column: uniform aligned status pill.
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    Frame::new()
                        .fill(background)
                        .stroke(Stroke::new(1.0, border))
                        .corner_radius(CornerRadius::same(12))
                        .inner_margin(Margin::symmetric(10, 4))
                        .show(ui, |ui| {
                            ui.label(RichText::new(pill_label).size(10.5).strong().color(foreground));
                        });
                });
            });
        });
    ui.add_space(10.0);
}

fn resolve_active_model_label(config: &ConnectionConfig, detected_model: Option<&str>) -> String {
    if config.preset.is_offline() {
        return "local echo · no network".to_owned();
    }
    let explicit = config.model.trim();
    if !explicit.is_empty() {
        return explicit.to_owned();
    }
    if let Some(detected) = detected_model.map(str::trim).filter(|m| !m.is_empty()) {
        return detected.to_owned();
    }
    "No model reported".to_owned()
}

fn boot_progress(elapsed: Duration) -> f32 {
    (elapsed.as_secs_f32() / BOOT_DURATION.as_secs_f32()).clamp(0.0, 1.0)
}

#[cfg(test)]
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
                            .family(egui::FontFamily::Name("prose".into()))
                            .size(14.0)
                            .line_height(Some(21.5))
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

fn show_thinking_bubble_animated(
    ui: &mut egui::Ui,
    verb: &str,
    elapsed: Duration,
    stalled: bool,
    reduce_motion: bool,
) {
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
            let border = if stalled {
                Stroke::new(1.0, WARN_COLOR.gamma_multiply(0.55))
            } else {
                Stroke::new(1.0, STROKE_ASSISTANT_BUBBLE)
            };
            Frame::new()
                .fill(BG_ASSISTANT_BUBBLE)
                .stroke(border)
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::symmetric(16, 12))
                .show(ui, |ui| {
                    show_stream_status_line(ui, verb, elapsed, stalled, reduce_motion);
                });
        });
    });
}

fn show_stream_status_line(
    ui: &mut egui::Ui,
    verb: &str,
    elapsed: Duration,
    stalled: bool,
    reduce_motion: bool,
) {
    let time = ui.input(|i| i.time);
    let glyph = if reduce_motion {
        SPINNER_GLYPHS[4]
    } else {
        SPINNER_GLYPHS[ping_pong_glyph_index(time, 0.11, SPINNER_GLYPHS.len())]
    };
    let base_color = if stalled { WARN_COLOR } else { TEXT_SECONDARY };
    let shimmer_color = if stalled { WARN_COLOR } else { ACCENT_CYAN };
    let phase = if reduce_motion {
        0.5
    } else {
        (time as f32 * 0.95).rem_euclid(1.4)
    };
    let label = if stalled {
        format!("{glyph} {verb} · slow")
    } else {
        format!("{glyph} {verb}")
    };
    let timer = format!("{:.1}s", elapsed.as_secs_f32());
    let desired = Vec2::new((label.chars().count() as f32 * 8.2 + 52.0).max(120.0), 18.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    paint_shimmer_text(
        ui.painter(),
        pos2(rect.left(), rect.center().y),
        &label,
        FontId::monospace(12.5),
        base_color,
        shimmer_color,
        phase,
        reduce_motion,
    );
    ui.painter().text(
        pos2(rect.right(), rect.center().y),
        Align2::RIGHT_CENTER,
        timer,
        FontId::monospace(11.0),
        if stalled { WARN_COLOR } else { TEXT_DIM },
    );
}

fn show_completion_badge(ui: &mut egui::Ui, elapsed_ms: u64, finished_at: Instant) {
    let age = finished_at.elapsed().as_secs_f32();
    let total = COMPLETION_BADGE_DURATION.as_secs_f32();
    let fade = if age > total - 0.8 {
        ((total - age) / 0.8).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let text = format!("✻ Done in {:.1}s", elapsed_ms as f64 / 1000.0);
    ui.label(
        RichText::new(text)
            .size(11.0)
            .color(SUCCESS_DOT.gamma_multiply(fade)),
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SendButtonAction {
    None,
    Send,
    Stop,
}

fn show_send_button(ui: &mut egui::Ui, is_busy: bool, width: f32) -> SendButtonAction {
    let (base_fill, hover_fill, text_color, label, action) = if is_busy {
        (
            BG_ERROR_BUBBLE,
            Color32::from_rgb(62, 26, 36),
            ERROR_TEXT,
            "Stop",
            SendButtonAction::Stop,
        )
    } else {
        (
            ACCENT_BLUE,
            Color32::from_rgb(76, 148, 250),
            Color32::from_rgb(245, 251, 255),
            "Send",
            SendButtonAction::Send,
        )
    };
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 32.0), Sense::click());
    let hover_t = ui
        .ctx()
        .animate_bool_with_time(Id::unique("jarvis_send_hover"), response.hovered(), 0.14);
    let press_t = ui
        .ctx()
        .animate_bool_with_time(Id::unique("jarvis_send_press"), response.is_pointer_button_down_on(), 0.08);
    let fill = lerp_color(lerp_color(base_fill, hover_fill, hover_t), BG_PANEL, press_t * 0.28);
    let stroke = if is_busy {
        Stroke::new(1.0, STROKE_ERROR_BUBBLE)
    } else {
        Stroke::new(1.0, lerp_color(ACCENT_BLUE, ACCENT_CYAN, hover_t))
    };
    ui.painter()
        .rect(rect, CornerRadius::same(9), fill, stroke, StrokeKind::Inside);
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(12.5),
        text_color,
    );
    if response.clicked() {
        action
    } else {
        SendButtonAction::None
    }
}

fn paint_boot_rings(
    painter: &Painter,
    center: egui::Pos2,
    radius: f32,
    cursor_offset: Vec2,
    rotation: f32,
    alpha_scale: f32,
) {
    // Outer dashed navy ring with gentle parallax.
    let outer_center = pos2(center.x - cursor_offset.x * 0.35, center.y - cursor_offset.y * 0.35);
    let outer_r = radius * 1.45;
    painter.circle_stroke(
        outer_center,
        outer_r,
        Stroke::new(1.0, BORDER_HAIRLINE.gamma_multiply(0.85 * alpha_scale)),
    );
    let tick_count = 36usize;
    for i in 0..tick_count {
        let angle = rotation * -0.4 + (i as f32 / tick_count as f32) * TAU;
        let is_major = i % 6 == 0;
        let inner = outer_r - if is_major { 8.0 } else { 4.0 };
        let p0 = pos2(outer_center.x + inner * angle.cos(), outer_center.y + inner * angle.sin());
        let p1 = pos2(outer_center.x + outer_r * angle.cos(), outer_center.y + outer_r * angle.sin());
        let stroke = if is_major {
            Stroke::new(1.4, ACCENT_CYAN.gamma_multiply(0.55 * alpha_scale))
        } else {
            Stroke::new(1.0, BORDER_STRONG.gamma_multiply(0.5 * alpha_scale))
        };
        painter.line_segment([p0, p1], stroke);
    }

    // Mid rotating segmented arcs.
    let mid_r = radius * 1.12;
    painter.circle_stroke(
        center,
        mid_r,
        Stroke::new(1.0, ACCENT_BORDER_SOFT.gamma_multiply(0.6 * alpha_scale)),
    );
    for i in 0..4 {
        let start = rotation * 0.65 + i as f32 * (TAU * 0.25) + 0.14;
        paint_arc(
            painter,
            center,
            mid_r,
            start,
            start + TAU * 0.14,
            16,
            Stroke::new(1.8, ACCENT_BLUE.gamma_multiply(0.75 * alpha_scale)),
        );
    }
}

fn paint_shimmer_text(
    painter: &Painter,
    pos: egui::Pos2,
    text: &str,
    font: FontId,
    base_color: Color32,
    shimmer_color: Color32,
    phase: f32,
    reduce_motion: bool,
) {
    if reduce_motion {
        painter.text(pos, Align2::LEFT_CENTER, text, font, base_color);
        return;
    }
    let count = text.chars().count();
    let mut x = pos.x;
    for (idx, ch) in text.chars().enumerate() {
        let intensity = shimmer_intensity(idx, count, phase);
        let color = lerp_color(base_color, shimmer_color, intensity);
        let galley = painter.layout_no_wrap(ch.to_string(), font.clone(), color);
        let width = galley.size().x;
        let height = galley.size().y;
        painter.galley(pos2(x, pos.y - height * 0.5), galley, color);
        x += width;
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

impl Drop for DesktopApp {
    fn drop(&mut self) {
        if let Some(active) = &self.active_stream {
            active.cancel.store(true, Ordering::Release);
        }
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

        let active_anim = self.active_stream.is_some()
            || self.pending_chat.is_some()
            || self.pending_swap.is_some()
            || self.active_probe.is_some()
            || self.pending_test.is_some()
            || self.pending_compatibility.is_some()
            || self.completion_badge.is_some()
            || self.copied_message.is_some()
            || self.copied_code.is_some()
            || self.message_entered_at.iter().any(|at| at.elapsed() < MESSAGE_ENTER_DURATION)
            || self.coding_entered_at.iter().any(|at| at.elapsed() < MESSAGE_ENTER_DURATION);
        if active_anim {
            ui.ctx().request_repaint();
        } else if !self.reduce_motion {
            // Gentle low-rate repaint solely for the idle status dot breathing pulse.
            ui.ctx().request_repaint_after(STATUS_PULSE_INTERVAL);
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

    #[cfg(windows)]
    #[test]
    fn project_stream_requires_review_and_keeps_tool_data_out_of_history() {
        let dir = TestDir::new();
        let file = dir.0.join("example.rs");
        std::fs::write(&file, "old").unwrap();
        let history = dir.0.join("history.json");
        let mut app = test_app_with_history(Some(history.clone()));
        let (tx, rx) = mpsc::channel();
        app.command_tx = tx;
        app.active_config = ConnectionConfig::lm_studio_default();
        app.project.folder = dir.0.display().to_string();
        app.project.root = Some(ProjectRoot::open(&dir.0).unwrap());
        app.project.draft = "Update example".into();
        app.submit_project();
        let ctx = egui::Context::default();
        configure_theme(&ctx);
        let send = |app: &mut DesktopApp, text: &str| {
            let WorkerCommand::Chat {
                request_id, target, ..
            } = rx.try_recv().unwrap()
            else {
                panic!()
            };
            app.event_tx
                .send(WorkerEvent::Delta {
                    request_id,
                    target,
                    text: text.into(),
                })
                .unwrap();
            app.event_tx
                .send(WorkerEvent::Finished {
                    request_id,
                    target,
                    elapsed_ms: 1,
                    chars: text.len(),
                })
                .unwrap();
            app.poll_events(&ctx);
        };
        let wait_for = |app: &mut DesktopApp, status| {
            for _ in 0..500 {
                app.poll_agent();
                if app
                    .project
                    .session
                    .as_ref()
                    .unwrap()
                    .timeline
                    .rows
                    .last()
                    .unwrap()
                    .status
                    == status
                {
                    return;
                }
                thread::sleep(Duration::from_millis(2));
            }
            panic!("no tool progress");
        };
        send(
            &mut app,
            r#"{"tool":"propose_edit","path":"example.rs","old_text":"old","new_text":"new"}"#,
        );
        wait_for(&mut app, agent::Status::Review);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "old");
        assert!(rx.try_recv().is_err());
        for width in [476.0, 920.0] {
            let mut frame = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), Vec2::new(width, 400.0))),
                    ..Default::default()
                },
                |ui| {
                    app.show_coding(ui);
                    assert!(ui.min_rect().width() <= width + 1.0, "{:?}", ui.min_rect());
                    assert!(ui.min_rect().height() <= 401.0, "{:?}", ui.min_rect());
                },
            );
            frame.textures_delta.clear();
        }
        app.project.session.as_mut().unwrap().decide(true);
        wait_for(&mut app, agent::Status::Done);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "new");
        send(
            &mut app,
            r#"{"tool":"run_command","program":"wc","args":["example.rs"]}"#,
        );
        wait_for(&mut app, agent::Status::Review);
        app.project.session.as_mut().unwrap().decide(true);
        wait_for(&mut app, agent::Status::Done);
        send(&mut app, "Finished.");
        assert!(app.project.session.is_none());
        assert!(app.project.timelines[0].rows[1].output.contains("3 bytes"));
        let saved = std::fs::read_to_string(history).unwrap();
        assert!(saved.contains("Finished."));
        assert!(!saved.contains("propose_edit") && !saved.contains("3 bytes"));
        app.project.draft = "next".into();
        app.submit_project();
        send(
            &mut app,
            r#"{"tool":"run_command","program":"ls","args":[]}"#,
        );
        app.clear_coding();
        assert!(app.project.session.is_none() && app.project.timelines.is_empty());
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn active_status_requires_a_matching_models_probe() {
        let mut app = test_app_with_history(None);
        app.active_config = ConnectionConfig::lm_studio_default();
        app.active_config.model = "override".into();
        app.connection_feedback = Some(FeedbackState::Success("Settings applied".into()));
        assert_eq!(app.connection_status(), ("Not probed", WARN_COLOR));
        app.active_probe = Some(10);
        app.record_models(9, Some(&["stale".into()]));
        assert_eq!(app.connection_status().0, "Not probed");
        assert!(app.detected_model.is_none());
        app.record_models(10, Some(&[]));
        assert_eq!(app.connection_status(), ("Connected", SUCCESS_DOT));
        app.active_probe = Some(11);
        app.record_models(11, None);
        assert_eq!(app.connection_status(), ("Probe failed", WARN_COLOR));
        app.pending_test = Some(12);
        app.event_tx
            .send(WorkerEvent::TestResult {
                id: 12,
                result: Ok(vec!["draft".into()]),
            })
            .unwrap();
        app.poll_events(&egui::Context::default());
        assert_eq!(app.connection_status().0, "Probe failed");
        assert!(app.detected_model.is_none());
    }

    #[test]
    fn desktop_layout_fits_narrow_and_wide_columns() {
        let ctx = egui::Context::default();
        configure_theme(&ctx);
        let mut app = test_app_with_history(None);
        for width in [476.0, 920.0] {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    pos2(0.0, 0.0),
                    Vec2::new(width, 1400.0),
                )),
                ..Default::default()
            };
            for tab in [
                Tab::Assistant,
                Tab::Memory,
                Tab::Coding,
                Tab::Skills,
                Tab::Connections,
                Tab::Coding,
            ] {
                let mut output = ctx.run_ui(input.clone(), |ui| {
                    match tab {
                        Tab::Assistant => {
                            app.show_composer(ui);
                        }
                        Tab::Memory => app.show_memory(ui),
                        Tab::Coding => app.show_coding(ui),
                        Tab::Skills => app.show_skills(ui),
                        Tab::Connections => app.show_connections(ui),
                    }
                    assert!(ui.min_rect().width() <= width + 1.0, "{:?}", ui.min_rect());
                });
                output.textures_delta.clear();
                if tab == Tab::Assistant {
                    let center = |label: &str| {
                        output
                            .shapes
                            .iter()
                            .find_map(|shape| match &shape.shape {
                                egui::Shape::Text(t) if t.galley.text() == label => {
                                    Some(t.pos.y + t.galley.size().y * 0.5)
                                }
                                _ => None,
                            })
                            .unwrap()
                    };
                    assert!((center("Message J.A.R.V.I.S...") - center("Send")).abs() <= 1.0);
                }
                if tab == Tab::Coding {
                    app.project.single_file = !app.project.single_file;
                }
                if matches!(tab, Tab::Connections | Tab::Memory) {
                    let cards: Vec<_> = output
                        .shapes
                        .iter()
                        .filter_map(|shape| match &shape.shape {
                            egui::Shape::Rect(r)
                                if r.fill == BG_SURFACE && r.rect.height() > 100.0 =>
                            {
                                Some(r.rect.x_range())
                            }
                            _ => None,
                        })
                        .collect();
                    assert_eq!(cards.len(), if tab == Tab::Memory { 1 } else { 2 });
                    assert!((cards[0].span() - width.min(SETTINGS_WIDTH)).abs() <= 1.0);
                    assert!(cards.iter().all(|card| card == &cards[0]));
                }
            }
        }
    }

    #[test]
    fn boot_progress_and_status_cover_the_launch() {
        assert_eq!(boot_progress(Duration::ZERO), 0.0);
        assert!((boot_progress(Duration::from_millis(2100)) - 0.5).abs() < 0.001);
        assert_eq!(boot_progress(BOOT_DURATION), 1.0);
        assert_eq!(boot_progress(Duration::from_secs(9)), 1.0);
        assert_eq!(boot_status(0.0), "Initializing core...");
        assert_eq!(boot_status(0.5), "Loading workspace...");
        assert_eq!(boot_status(1.0), "Ready");
        assert!(BootSplash::new().complete);
    }

    #[test]
    fn animation_easing_and_lerp_helpers_clamp_cleanly() {
        assert_eq!(ease_out_cubic(-1.0), 0.0);
        assert_eq!(ease_out_cubic(0.0), 0.0);
        assert_eq!(ease_out_cubic(1.0), 1.0);
        assert_eq!(ease_out_cubic(2.0), 1.0);
        assert!(ease_out_cubic(0.5) > 0.5);

        assert_eq!(ease_in_out_cubic(0.0), 0.0);
        assert!((ease_in_out_cubic(0.5) - 0.5).abs() < 0.001);
        assert_eq!(ease_in_out_cubic(1.0), 1.0);

        let black = Color32::from_rgb(0, 0, 0);
        let white = Color32::from_rgb(200, 100, 50);
        assert_eq!(lerp_color(black, white, 0.0), black);
        assert_eq!(lerp_color(black, white, 1.0), white);
        assert_eq!(lerp_color(black, white, 0.5), Color32::from_rgb(100, 50, 25));
    }

    #[test]
    fn ping_pong_glyph_index_cycles_smoothly() {
        let len = SPINNER_GLYPHS.len();
        assert_eq!(ping_pong_glyph_index(0.0, 0.1, 0), 0);
        assert_eq!(ping_pong_glyph_index(-1.0, 0.1, len), 0);
        assert_eq!(ping_pong_glyph_index(0.0, 0.1, len), 0);
        assert_eq!(ping_pong_glyph_index(0.55, 0.1, len), 5);
        assert_eq!(ping_pong_glyph_index(1.05, 0.1, len), 0);
        assert_eq!(SPINNER_GLYPHS[5], '✽');
    }

    #[test]
    fn shimmer_intensity_peaks_near_wave_center() {
        let peak = shimmer_intensity(5, 10, 0.75);
        let edge = shimmer_intensity(0, 10, 0.75);
        assert!(peak > edge);
        assert!((0.0..=1.0).contains(&peak));
        assert_eq!(shimmer_intensity(0, 0, 0.5), 0.0);
    }

    #[test]
    fn reduce_motion_env_parser_accepts_truthy_values() {
        for truthy in ["1", "true", "TRUE", " yes ", "On"] {
            assert!(parse_reduce_motion(Some(truthy)), "expected true for {truthy}");
        }
        for falsy in ["", "0", "false", "no", "off"] {
            assert!(!parse_reduce_motion(Some(falsy)), "expected false for {falsy}");
        }
        assert!(!parse_reduce_motion(None));
    }

    #[test]
    fn stall_detector_triggers_at_threshold() {
        assert!(!is_stalled(STALL_WARN_AFTER - Duration::from_millis(1)));
        assert!(is_stalled(STALL_WARN_AFTER));
    }

    #[test]
    fn resolve_active_model_label_prefers_explicit_then_detected() {
        let mut cfg = ConnectionConfig::lm_studio_default();
        assert_eq!(resolve_active_model_label(&cfg, None), "No model reported");
        assert_eq!(
            resolve_active_model_label(&cfg, Some("qwen2.5-coder")),
            "qwen2.5-coder"
        );
        cfg.model = "explicit-override".to_owned();
        assert_eq!(
            resolve_active_model_label(&cfg, Some("qwen2.5-coder")),
            "explicit-override"
        );
        assert_eq!(
            resolve_active_model_label(&ConnectionConfig::offline(), Some("ignored")),
            "local echo · no network"
        );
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

        let now = Instant::now();
        app.active_stream = Some(ActiveStream {
            request_id: 42,
            target: RequestTarget::Coding,
            started: now,
            last_progress: now,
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
