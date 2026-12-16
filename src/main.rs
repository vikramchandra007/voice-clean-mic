// Release builds are a normal Windows GUI app (no console window).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, FontData, FontDefinitions, FontFamily, RichText, Stroke, Vec2};
use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};
use voice::audio::{self, AudioAppInfo, DeviceInfo, Dir};
use voice::engine::{Controls, EngineConfig, EngineHandle, Status};
use voice::settings::{self, Settings};
use voice::translator::{
    is_cohere_quality_mode, is_cohere_supported_lang, SelectionTranslationEntry, SlangNote,
    SubDirection, TranslatorHandle, TranslatorUiState, WorkerState, SOURCE_LANGUAGES,
    TARGET_LANGUAGES,
};
use windows::core::w;
use windows::Win32::Foundation::{GetLastError, ERROR_ALREADY_EXISTS, FILETIME, HWND};
use windows::Win32::System::Threading::{CreateMutexW, GetCurrentProcess, GetProcessTimes};
use windows::Win32::UI::WindowsAndMessaging::{
    FindWindowW, SetForegroundWindow, ShowWindow, SW_RESTORE, SW_SHOW,
};

const APP_TITLE: &str = "Voice";
const VB_CABLE_URL: &str = "https://vb-audio.com/Cable/";

static MAIN_HWND: AtomicIsize = AtomicIsize::new(0);

thread_local! {
    // The tray icon lives on the GUI thread (tray-icon requirement).
    static TRAY: RefCell<Option<TrayIcon>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UiTab {
    CleanMic,
    Translate,
}

/// State shared between the window and the tray menu handlers.
struct Shared {
    settings: Mutex<Settings>,
    engine: EngineHandle,
    translator: TranslatorHandle,
    /// Settings changed outside the window (tray menu) and must be saved.
    tray_changed: AtomicBool,
}

impl Shared {
    fn engine_config(s: &Settings) -> EngineConfig {
        EngineConfig {
            input: s.input_device.clone(),
            output: s.output_device.clone(),
            monitor_enabled: s.monitor_enabled,
            monitor: s.monitor_device.clone(),
            model: s.model,
        }
    }
}

// ------------------------------------------------------------------------------------------
// Multilingual system font loader. Startup loads only lightweight Segoe UI + Thai (~1.3 MB)
// so idle Clean Mic stays fast & lean; heavy CJK/Korean/Indic fonts load lazily the first
// time the user opens Live Translate or turns Live Translation ON.

fn install_multilingual_fonts(ctx: &egui::Context, include_cjk: bool) {
    let mut fonts = FontDefinitions::default();
    let mut system_fonts: Vec<(&str, &str)> = vec![
        ("win_segoe", r"C:\Windows\Fonts\segoeui.ttf"),
        ("win_thai", r"C:\Windows\Fonts\LeelawUI.ttf"),
        ("win_arial", r"C:\Windows\Fonts\arial.ttf"),
    ];
    if include_cjk {
        system_fonts.extend_from_slice(&[
            ("win_kr", r"C:\Windows\Fonts\malgun.ttf"),
            ("win_jp", r"C:\Windows\Fonts\YuGothR.ttc"),
            ("win_zh", r"C:\Windows\Fonts\msyh.ttc"),
            ("win_indic", r"C:\Windows\Fonts\Nirmala.ttc"),
        ]);
    }
    let mut loaded = Vec::new();
    for (name, path) in system_fonts {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert(name.to_string(), Arc::new(FontData::from_owned(bytes)));
            loaded.push(name.to_string());
        }
    }
    if let Some(prop) = fonts.families.get_mut(&FontFamily::Proportional) {
        for name in loaded {
            if !prop.contains(&name) {
                prop.push(name);
            }
        }
    }
    ctx.set_fonts(fonts);
}

// ------------------------------------------------------------------------------------------
// Icons, drawn in code (no image files to ship).

fn make_icon(size: u32, on: bool) -> Vec<u8> {
    let mut px = vec![0u8; (size * size * 4) as usize];
    let bg = if on { [22u8, 163, 74] } else { [110u8, 116, 125] };
    let s = size as f32;
    let len = |x: f32, y: f32| (x * x + y * y).sqrt();
    let round_box = |px: f32, py: f32, cx: f32, cy: f32, hw: f32, hh: f32, r: f32| {
        let qx = (px - cx).abs() - hw + r;
        let qy = (py - cy).abs() - hh + r;
        len(qx.max(0.0), qy.max(0.0)) + qx.max(qy).min(0.0) - r
    };
    for j in 0..size {
        for i in 0..size {
            let x = (i as f32 + 0.5) / s;
            let y = (j as f32 + 0.5) / s;
            let d_bg = len(x - 0.5, y - 0.5) - 0.48;
            let capsule = round_box(x, y, 0.5, 0.36, 0.115, 0.20, 0.115);
            let arc = {
                let d = (len(x - 0.5, y - 0.42) - 0.205).abs() - 0.035;
                if y >= 0.42 { d } else { 1.0 }
            };
            let stem = round_box(x, y, 0.5, 0.71, 0.035, 0.08, 0.0);
            let base = round_box(x, y, 0.5, 0.79, 0.15, 0.035, 0.03);
            let d_fg = capsule.min(arc).min(stem).min(base);
            let a_bg = (0.5 - d_bg * s).clamp(0.0, 1.0);
            let a_fg = (0.5 - d_fg * s).clamp(0.0, 1.0) * a_bg;
            let k = ((j * size + i) * 4) as usize;
            for c in 0..3 {
                px[k + c] = (bg[c] as f32 * (1.0 - a_fg) + 255.0 * a_fg).round() as u8;
            }
            px[k + 3] = (a_bg * 255.0).round() as u8;
        }
    }
    px
}

fn tray_icon_image(on: bool) -> Option<tray_icon::Icon> {
    tray_icon::Icon::from_rgba(make_icon(32, on), 32, 32).ok()
}

fn set_tray_state(clean_on: bool, translate_on: bool) {
    TRAY.with(|t| {
        if let Some(t) = t.borrow().as_ref() {
            let _ = t.set_icon(tray_icon_image(clean_on));
            let tip = match (clean_on, translate_on) {
                (true, true) => "Voice - Clean Mic ON · Live Translate ON",
                (true, false) => "Voice - Clean Mic ON",
                (false, true) => "Voice - Clean Mic OFF · Live Translate ON",
                (false, false) => "Voice - Clean Mic OFF",
            };
            let _ = t.set_tooltip(Some(tip));
        }
    });
}

// ------------------------------------------------------------------------------------------
// Window show/hide that also works while egui is not repainting (window hidden in the tray).

fn show_main_window(ctx: &egui::Context) {
    let h = MAIN_HWND.load(Ordering::Relaxed);
    if h != 0 {
        unsafe {
            let hwnd = HWND(h as *mut _);
            let _ = ShowWindow(hwnd, SW_SHOW);
            let _ = ShowWindow(hwnd, SW_RESTORE);
            let _ = SetForegroundWindow(hwnd);
        }
    }
    ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
    ctx.request_repaint();
}

fn quit_app(shared: &Shared) -> ! {
    {
        let mut s = shared.settings.lock().unwrap();
        s.enhance_gain_db = shared.engine.controls.enhance_gain_db.load();
        s.save();
    }
    shared.translator.shutdown(&shared.engine);
    shared.engine.shutdown();
    TRAY.with(|t| drop(t.borrow_mut().take()));
    log::info!("quit");
    log::logger().flush();
    std::process::exit(0);
}

// ------------------------------------------------------------------------------------------

struct CpuMeter {
    last: Instant,
    last_cpu: u64,
    pct: f32,
}

impl CpuMeter {
    fn process_cpu_100ns() -> u64 {
        let (mut c, mut e, mut k, mut u) = (
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
        );
        unsafe {
            let _ = GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u);
        }
        let f = |t: FILETIME| ((t.dwHighDateTime as u64) << 32) | t.dwLowDateTime as u64;
        f(k) + f(u)
    }
    fn new() -> Self {
        Self { last: Instant::now(), last_cpu: Self::process_cpu_100ns(), pct: 0.0 }
    }
    fn update(&mut self) {
        let dt = self.last.elapsed();
        if dt >= Duration::from_secs(1) {
            let cpu = Self::process_cpu_100ns();
            let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) as f64;
            self.pct = ((cpu - self.last_cpu) as f64 / (dt.as_secs_f64() * 1e7 * cores) * 100.0) as f32;
            self.last_cpu = cpu;
            self.last = Instant::now();
        }
    }
}

struct App {
    shared: Arc<Shared>,
    tab: UiTab,
    inputs: Vec<DeviceInfo>,
    outputs: Vec<DeviceInfo>,
    audio_apps: Vec<AudioAppInfo>,
    default_in: Option<DeviceInfo>,
    default_out: Option<DeviceInfo>,
    last_refresh: Instant,
    meter_in: f32,
    meter_out: f32,
    meter_translated: f32,
    meter_incoming: f32,
    autostart: bool,
    autostart_error: Option<String>,
    menu_clean: CheckMenuItem,
    menu_translate: CheckMenuItem,
    menu_monitor: CheckMenuItem,
    menu_overlay: CheckMenuItem,
    cpu: CpuMeter,
    status: Status,
    tr_state: TranslatorUiState,
    last_status: Instant,
    save_due: Option<Instant>,
    tray_state: Option<(bool, bool)>,
    cjk_fonts_loaded: bool,
    speaker_names: BTreeMap<u32, String>,
    editing_speaker: Option<u32>,
}

impl App {
    fn refresh_devices(&mut self) {
        self.inputs = audio::list_devices(Dir::Capture).unwrap_or_default();
        self.outputs = audio::list_devices(Dir::Render).unwrap_or_default();
        self.audio_apps = audio::list_audio_apps();
        self.default_in = audio::default_device(Dir::Capture).ok().flatten();
        self.default_out = audio::default_device(Dir::Render).ok().flatten();
        self.last_refresh = Instant::now();

        let mut s = self.shared.settings.lock().unwrap().clone();
        let before = s.clone();
        rematch(&mut s.input_device, &s.input_device_name, &self.inputs);
        rematch(&mut s.output_device, &s.output_device_name, &self.outputs);
        rematch(&mut s.monitor_device, &s.monitor_device_name, &self.outputs);
        rematch(
            &mut s.translation.incoming_device,
            &s.translation.incoming_device_name,
            &self.outputs,
        );
        if !s.output_initialised {
            if let Some(cable) = find_vb_cable(&self.outputs) {
                log::info!("auto-selected '{}' as the virtual microphone output", cable.name);
                s.output_device = Some(cable.id.clone());
                s.output_device_name = Some(cable.name.clone());
                s.output_initialised = true;
            }
        }
        if s != before {
            self.apply(before, s);
        }
    }

    /// Stores new settings and pushes whatever changed to the engine & translator.
    fn apply(&mut self, old: Settings, new: Settings) {
        let c = &self.shared.engine.controls;
        c.clean_enabled.store(new.clean_enabled, Ordering::Relaxed);
        c.enhance.store(new.enhance, Ordering::Relaxed);
        c.strength.store(new.strength);
        c.monitor_volume.store(new.monitor_volume / 100.0);
        if Shared::engine_config(&old) != Shared::engine_config(&new) {
            self.shared.engine.configure(Shared::engine_config(&new));
        }
        if old.monitor_device != new.monitor_device {
            self.shared.translator.set_monitor_device(new.monitor_device.clone());
        }
        if old.translation != new.translation {
            self.shared.translator.apply(&new.translation, &self.shared.engine);
        }
        let same_out_mon = is_output_same_as_monitor(&new, self.default_out.as_ref());
        self.shared.translator.set_hear_myself_flag(
            new.monitor_enabled,
            same_out_mon,
            &new.translation,
            &self.shared.engine,
        );
        if old.clean_enabled != new.clean_enabled {
            self.menu_clean.set_checked(new.clean_enabled);
        }
        if old.translation.enabled != new.translation.enabled {
            self.menu_translate.set_checked(new.translation.enabled);
        }
        if old.monitor_enabled != new.monitor_enabled {
            self.menu_monitor.set_checked(new.monitor_enabled);
        }
        if old.translation.overlay_enabled != new.translation.overlay_enabled {
            self.menu_overlay.set_checked(new.translation.overlay_enabled);
        }
        *self.shared.settings.lock().unwrap() = new;
        self.save_due = Some(Instant::now() + Duration::from_millis(600));
    }
}

fn rematch(id: &mut Option<String>, name: &Option<String>, list: &[DeviceInfo]) {
    if let (Some(cur), Some(name)) = (id.as_ref(), name.as_ref()) {
        if !list.is_empty() && !list.iter().any(|d| &d.id == cur) {
            if let Some(d) = list.iter().find(|d| &d.name == name) {
                log::info!("device '{name}' has a new id; following it");
                *id = Some(d.id.clone());
            }
        }
    }
}

fn find_vb_cable(outputs: &[DeviceInfo]) -> Option<&DeviceInfo> {
    let cables: Vec<&DeviceInfo> = outputs.iter().filter(|d| audio::is_vb_cable_render(&d.name)).collect();
    cables.iter().find(|d| !d.name.contains("16 Ch")).or(cables.first()).copied()
}

fn db(x: f32) -> f32 {
    20.0 * x.max(1e-6).log10()
}

fn level_meter(ui: &mut egui::Ui, level_db: f32, label: &str) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 10.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 3.0, ui.visuals().extreme_bg_color);
    let frac = ((level_db + 80.0) / 80.0).clamp(0.0, 1.0);
    if frac > 0.0 {
        let mut r = rect;
        r.set_width(rect.width() * frac);
        let col = if level_db > -3.0 {
            Color32::from_rgb(220, 60, 60)
        } else if level_db > -12.0 {
            Color32::from_rgb(230, 170, 40)
        } else {
            Color32::from_rgb(40, 180, 90)
        };
        p.rect_filled(r, 3.0, col);
    }
    ui.label(RichText::new(label).small().weak());
}

fn toggle(ui: &mut egui::Ui, on: &mut bool, big: bool) -> egui::Response {
    let h = if big { 28.0 } else { 20.0 };
    let (rect, mut resp) = ui.allocate_exact_size(Vec2::new(h * 1.9, h), egui::Sense::click_and_drag());
    if resp.clicked() || (resp.drag_stopped() && resp.hovered()) {
        *on = !*on;
        resp.mark_changed();
    }
    resp.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::Checkbox, true, *on, "toggle"));
    let t = ui.ctx().animate_bool_responsive(resp.id, *on);
    let off_col = ui.visuals().widgets.inactive.bg_fill;
    let on_col = Color32::from_rgb(22, 163, 74);
    let bg = egui::lerp(egui::Rgba::from(off_col)..=egui::Rgba::from(on_col), t);
    let r = rect.height() / 2.0;
    ui.painter().rect_filled(rect, r, bg);
    let cx = egui::lerp((rect.left() + r)..=(rect.right() - r), t);
    ui.painter().circle_filled(egui::pos2(cx, rect.center().y), r * 0.78, Color32::WHITE);
    resp
}

fn lang_combo(ui: &mut egui::Ui, id: &str, selected: &mut String, options: &[&str], width: f32) {
    egui::ComboBox::from_id_salt(id)
        .selected_text(selected.as_str())
        .width(width)
        .show_ui(ui, |ui| {
            for &lang in options {
                let is_sel = selected == lang;
                if ui.selectable_label(is_sel, lang).clicked() && !is_sel {
                    *selected = lang.to_string();
                }
            }
        });
}

fn device_combo(
    ui: &mut egui::Ui,
    id: &str,
    selected: &mut Option<String>,
    selected_name: &mut Option<String>,
    list: &[DeviceInfo],
    default: Option<&DeviceInfo>,
    allow_default: bool,
    allow_none: bool,
) -> bool {
    let current = match selected {
        None if allow_default => format!("Windows default ({})", default.map_or("none", |d| d.name.as_str())),
        None => "Not selected".to_string(),
        Some(sid) => match list.iter().find(|d| &d.id == sid) {
            Some(d) => d.name.clone(),
            None => format!("{} (not connected)", selected_name.as_deref().unwrap_or("Unknown device")),
        },
    };
    let mut changed = false;
    egui::ComboBox::from_id_salt(id)
        .selected_text(current)
        .width(ui.available_width())
        .show_ui(ui, |ui| {
            if allow_default {
                let txt = format!("Windows default ({})", default.map_or("none", |d| d.name.as_str()));
                if ui.selectable_label(selected.is_none(), txt).clicked() && selected.is_some() {
                    *selected = None;
                    *selected_name = None;
                    changed = true;
                }
            }
            if allow_none && ui.selectable_label(selected.is_none(), "Not selected").clicked() && selected.is_some() {
                *selected = None;
                *selected_name = None;
                changed = true;
            }
            for d in list {
                let is_sel = selected.as_deref() == Some(d.id.as_str());
                if ui.selectable_label(is_sel, &d.name).clicked() && !is_sel {
                    *selected = Some(d.id.clone());
                    *selected_name = Some(d.name.clone());
                    changed = true;
                }
            }
        });
    changed
}

fn card(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::same(10))
        .corner_radius(8.0)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        });
}

fn warn(ui: &mut egui::Ui, text: &str, color: Color32) {
    egui::Frame::new()
        .fill(color.gamma_multiply(0.18))
        .stroke(Stroke::new(1.0_f32, color))
        .corner_radius(6.0)
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(text).color(color));
        });
}

fn speaker_color(speaker_id: u32, dir: SubDirection) -> Color32 {
    if dir == SubDirection::Outgoing {
        return Color32::from_rgb(92, 230, 140);
    }
    match speaker_id {
        1 => Color32::from_rgb(86, 204, 242),  // Sky Cyan
        2 => Color32::from_rgb(242, 201, 76),  // Warm Amber
        3 => Color32::from_rgb(187, 107, 217), // Soft Violet
        4 => Color32::from_rgb(255, 118, 117), // Coral Red
        5 => Color32::from_rgb(85, 239, 196),  // Mint Teal
        6 => Color32::from_rgb(253, 121, 168), // Rose Pink
        7 => Color32::from_rgb(116, 185, 255), // Periwinkle
        _ => Color32::from_rgb(253, 203, 110), // Peach Gold
    }
}

fn display_speaker_name<'a>(
    speaker_id: u32,
    default_label: &'a str,
    custom: &'a BTreeMap<u32, String>,
) -> &'a str {
    if speaker_id > 0 {
        if let Some(n) = custom.get(&speaker_id) {
            if !n.trim().is_empty() {
                return n.as_str();
            }
        }
    }
    default_label
}

/// Google AI-Mode style inline blue highlight for incoming slang/idiom terms with hover meaning tooltip.
fn render_slang_highlighted_text(
    ui: &mut egui::Ui,
    text: &str,
    notes: &[SlangNote],
    size: f32,
    base_color: Color32,
) {
    if notes.is_empty() {
        ui.label(RichText::new(text).size(size).color(base_color));
        return;
    }
    // Build Unicode-safe lowercase string alongside exact original UTF-8 byte bounds per char,
    // so multi-byte case expansions (e.g. 'İ' -> "i\u{307}") can never mis-slice or panic.
    let mut low = String::with_capacity(text.len());
    let mut low_to_orig: Vec<(usize, usize)> = Vec::with_capacity(text.len());
    for (orig_start, ch) in text.char_indices() {
        let orig_end = orig_start + ch.len_utf8();
        for lch in ch.to_lowercase() {
            let l_len = lch.len_utf8();
            low.push(lch);
            for _ in 0..l_len {
                low_to_orig.push((orig_start, orig_end));
            }
        }
    }
    let mut matches: Vec<(usize, usize, &SlangNote)> = Vec::new();
    for note in notes {
        let needle = note.term.to_lowercase();
        if needle.is_empty() {
            continue;
        }
        if let Some(pos) = low.find(&needle) {
            let end_low = pos + needle.len();
            if pos < low_to_orig.len() && end_low > pos && end_low <= low_to_orig.len() {
                let orig_s = low_to_orig[pos].0;
                let orig_e = low_to_orig[end_low - 1].1;
                if text.is_char_boundary(orig_s)
                    && text.is_char_boundary(orig_e)
                    && orig_s < orig_e
                    && !matches.iter().any(|(s, e, _)| !(orig_e <= *s || orig_s >= *e))
                {
                    matches.push((orig_s, orig_e, note));
                }
            }
        }
    }
    if matches.is_empty() {
        ui.label(RichText::new(text).size(size).color(base_color));
        return;
    }
    matches.sort_by_key(|m| m.0);

    let ai_blue = Color32::from_rgb(138, 180, 248);
    let ai_blue_bg = Color32::from_rgb(24, 52, 92);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        let mut cur = 0usize;
        for (s, e, note) in matches {
            if s > cur {
                ui.label(RichText::new(&text[cur..s]).size(size).color(base_color));
            }
            let is_web_rag = note.source.contains("web");
            let accent = if is_web_rag {
                Color32::from_rgb(104, 214, 255)
            } else {
                ai_blue
            };
            let bg = if is_web_rag {
                Color32::from_rgb(18, 52, 78)
            } else {
                ai_blue_bg
            };
            let resp = ui.add(
                egui::Label::new(
                    RichText::new(&text[s..e])
                        .size(size)
                        .strong()
                        .underline()
                        .color(accent)
                        .background_color(bg),
                )
                .sense(egui::Sense::hover()),
            );
            resp.on_hover_ui(|ui| {
                ui.set_max_width(300.0);
                if is_web_rag {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("✦ {}", note.term)).strong().color(accent));
                        ui.label(
                            RichText::new(" ✦ Web RAG ")
                                .small()
                                .strong()
                                .color(Color32::from_rgb(10, 24, 38))
                                .background_color(accent),
                        );
                    });
                    ui.label(
                        RichText::new(format!("{} · {}", note.lang, note.source))
                            .small()
                            .color(Color32::from_rgb(165, 212, 245)),
                    );
                } else {
                    ui.label(
                        RichText::new(format!("✦ {}  ({} slang)", note.term, note.lang))
                            .strong()
                            .color(ai_blue),
                    );
                }
                ui.add_space(2.0);
                ui.label(RichText::new(&note.meaning).color(Color32::WHITE));
            });
            cur = e;
        }
        if cur < text.len() {
            ui.label(RichText::new(&text[cur..]).size(size).color(base_color));
        }
    });
}

/// Google AI-Mode compact blue meaning pills directly below incoming slang subtitles.
fn render_slang_pills(ui: &mut egui::Ui, notes: &[SlangNote], font_size: f32) {
    if notes.is_empty() {
        return;
    }
    let ai_blue = Color32::from_rgb(138, 180, 248);
    let ai_blue_bg = Color32::from_rgb(20, 42, 74);
    let ai_blue_stroke = Color32::from_rgb(76, 139, 245);
    let rag_cyan = Color32::from_rgb(104, 214, 255);
    let rag_bg = Color32::from_rgb(16, 44, 66);
    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(5.0, 3.0);
        for note in notes.iter().take(4) {
            let is_web_rag = note.source.contains("web");
            let accent = if is_web_rag { rag_cyan } else { ai_blue };
            let fill = if is_web_rag { rag_bg } else { ai_blue_bg };
            let stroke_col = if is_web_rag { rag_cyan } else { ai_blue_stroke };
            let short_m: String = if note.meaning.chars().count() > 54 {
                format!("{}…", note.meaning.chars().take(52).collect::<String>())
            } else {
                note.meaning.clone()
            };
            let pill = egui::Frame::new()
                .fill(fill)
                .stroke(Stroke::new(0.9_f32, stroke_col.linear_multiply(0.75)))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(6, 2))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        ui.label(
                            RichText::new(format!("✦ {}", note.term))
                                .size(font_size)
                                .strong()
                                .color(accent),
                        );
                        if is_web_rag {
                            ui.label(
                                RichText::new("Web RAG")
                                    .size((font_size - 1.5).max(8.5))
                                    .strong()
                                    .color(Color32::from_rgb(10, 24, 38))
                                    .background_color(rag_cyan),
                            );
                        }
                        ui.label(
                            RichText::new(short_m)
                                .size(font_size)
                                .color(Color32::from_rgb(214, 232, 255)),
                        );
                    });
                });
            pill.response.on_hover_ui(|ui| {
                ui.set_max_width(320.0);
                if is_web_rag {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("✦ {}", note.term)).strong().color(rag_cyan));
                        ui.label(
                            RichText::new(" ✦ Web RAG ")
                                .small()
                                .strong()
                                .color(Color32::from_rgb(10, 24, 38))
                                .background_color(rag_cyan),
                        );
                    });
                    ui.label(
                        RichText::new(format!("{} · {}", note.lang, note.source))
                            .small()
                            .color(Color32::from_rgb(165, 212, 245)),
                    );
                } else {
                    ui.label(
                        RichText::new(format!("✦ {}  ({} slang)", note.term, note.lang))
                            .strong()
                            .color(ai_blue),
                    );
                }
                ui.add_space(2.0);
                ui.label(RichText::new(&note.meaning).color(Color32::WHITE));
            });
        }
    });
}

/// Emerald/mint English back-translation verification line rendered directly beneath outgoing
/// translated text (0 ms added voice latency).
fn render_back_translation(
    ui: &mut egui::Ui,
    tgt_lang: &str,
    back_translation: &str,
    font_size: f32,
) {
    if back_translation.is_empty() {
        return;
    }
    let tip = format!(
        "Back-translated from {tgt_lang} to English so you can verify exact meaning"
    );
    let badge_fg = Color32::from_rgb(76, 224, 152);
    let badge_bg = Color32::from_rgb(16, 48, 36);
    let badge_stroke = Color32::from_rgb(46, 162, 110);
    let text_mint = Color32::from_rgb(130, 224, 170);

    ui.add_space(2.0);
    let resp = ui
        .horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            egui::Frame::new()
                .fill(badge_bg)
                .stroke(Stroke::new(0.8_f32, badge_stroke))
                .corner_radius(3.5)
                .inner_margin(egui::Margin::symmetric(5, 1))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("✓ EN check:")
                            .size((font_size * 0.90).max(10.0))
                            .strong()
                            .color(badge_fg),
                    );
                });
            ui.label(RichText::new(back_translation).size(font_size).color(text_mint));
        })
        .response;
    resp.on_hover_text(tip);
}

/// Compact tone pill shown on outgoing subtitles (`Neutral`, `Emphatic`, `Excited`, `Soft`,
/// `Urgent`, `Deliberate`, `Curious`) so the user sees what delivery tone Voice cloned.
fn render_prosody_pill(ui: &mut egui::Ui, prosody_tag: &str, font_size: f32) {
    if prosody_tag.is_empty() {
        return;
    }
    let (fg, bg, stroke) = match prosody_tag {
        "Emphatic" => (
            Color32::from_rgb(255, 214, 102),
            Color32::from_rgb(56, 44, 16),
            Color32::from_rgb(210, 162, 48),
        ),
        "Excited" => (
            Color32::from_rgb(255, 160, 104),
            Color32::from_rgb(60, 32, 18),
            Color32::from_rgb(225, 118, 56),
        ),
        "Soft" => (
            Color32::from_rgb(154, 206, 255),
            Color32::from_rgb(20, 38, 60),
            Color32::from_rgb(86, 152, 220),
        ),
        "Urgent" => (
            Color32::from_rgb(255, 128, 140),
            Color32::from_rgb(60, 22, 28),
            Color32::from_rgb(215, 76, 92),
        ),
        "Deliberate" => (
            Color32::from_rgb(122, 222, 210),
            Color32::from_rgb(16, 46, 44),
            Color32::from_rgb(64, 168, 156),
        ),
        "Curious" => (
            Color32::from_rgb(202, 162, 255),
            Color32::from_rgb(40, 26, 62),
            Color32::from_rgb(146, 102, 220),
        ),
        _ => (
            Color32::from_rgb(160, 178, 172),
            Color32::from_rgb(26, 32, 36),
            Color32::from_rgb(76, 92, 92),
        ),
    };
    let tip = format!(
        "Detected vocal tone: {prosody_tag} (matched in your cloned outgoing voice)"
    );
    let resp = egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(0.8_f32, stroke))
        .corner_radius(3.5)
        .inner_margin(egui::Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.label(
                RichText::new(prosody_tag)
                    .size(font_size.max(9.5))
                    .strong()
                    .color(fg),
            );
        })
        .response;
    resp.on_hover_text(tip);
}

fn truncate_snippet(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_string()
    } else {
        format!("{}…", text.chars().take(max_chars.saturating_sub(1)).collect::<String>())
    }
}

/// Sleek highlighted-text translation card rendered inside the Translation tab.
fn render_selection_card(
    ui: &mut egui::Ui,
    sel: &SelectionTranslationEntry,
    translator: &TranslatorHandle,
) {
    let accent_cyan = Color32::from_rgb(96, 215, 255);
    let card_bg = Color32::from_rgb(16, 26, 36);
    let card_stroke = Color32::from_rgb(56, 189, 248).linear_multiply(0.75);

    egui::Frame::new()
        .fill(card_bg)
        .stroke(Stroke::new(1.2_f32, card_stroke))
        .corner_radius(8.0)
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let lat = if sel.mt_ms > 0 {
                    format!(" · {} ms", sel.mt_ms)
                } else {
                    String::new()
                };
                ui.label(
                    RichText::new("✦ Highlighted Text")
                        .size(12.0)
                        .strong()
                        .color(accent_cyan),
                );
                ui.label(
                    RichText::new(format!("[{} -> {}{lat}]", sel.src_lang, sel.tgt_lang))
                        .size(11.0)
                        .color(Color32::from_rgb(168, 224, 248)),
                );
                if !sel.timestamp.is_empty() {
                    ui.label(RichText::new(&sel.timestamp).size(10.5).weak());
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("✕")
                        .on_hover_text("Dismiss highlighted translation")
                        .clicked()
                    {
                        translator.clear_selection();
                    }
                    if ui
                        .small_button("Copy")
                        .on_hover_text("Copy translated text to clipboard")
                        .clicked()
                    {
                        ui.ctx().copy_text(sel.tgt_text.clone());
                    }
                });
            });
            ui.add_space(4.0);
            ui.label(
                RichText::new(&sel.tgt_text)
                    .size(15.5)
                    .strong()
                    .color(Color32::WHITE),
            );
            render_back_translation(ui, &sel.tgt_lang, &sel.back_translation, 12.2);
            if !sel.src_text.is_empty() && sel.src_text != sel.tgt_text {
                ui.add_space(2.0);
                let orig = truncate_snippet(&sel.src_text, 240);
                render_slang_highlighted_text(
                    ui,
                    &orig,
                    &sel.slang_notes,
                    11.8,
                    Color32::from_rgb(156, 168, 184),
                );
            }
            render_slang_pills(ui, &sel.slang_notes, 11.0);
        });
}

fn is_output_same_as_monitor(s: &Settings, default_out: Option<&DeviceInfo>) -> bool {
    let def_id = default_out.map(|d| d.id.as_str());
    let eff_out = s.output_device.as_deref().or(def_id);
    let eff_mon = s.monitor_device.as_deref().or(def_id);
    eff_out.is_some() && eff_out == eff_mon
}

struct ActiveSpeakerView<'a> {
    /// Active incoming speakers sorted most-recently-active FIRST (pinned at top), capped at 4 cards.
    cards: Vec<(u32, &'a voice::translator::SubtitleEntry)>,
    /// Speaker ID who is currently or most recently speaking.
    active_sid: Option<u32>,
    /// True while `active_sid` is actively talking (streaming or updated within 4s).
    is_live_speaking: bool,
    /// Older/quiet speakers hidden from live cards (still preserved in scrollable transcript).
    quiet_count: usize,
}

fn collect_active_speakers<'a>(tr: &'a TranslatorUiState) -> ActiveSpeakerView<'a> {
    const ACTIVE_WINDOW: Duration = Duration::from_secs(45);
    const MAX_LIVE_CARDS: usize = 4;

    let mut latest_by_speaker: BTreeMap<u32, &'a voice::translator::SubtitleEntry> = BTreeMap::new();
    for entry in &tr.subtitles {
        if entry.direction == SubDirection::Incoming {
            latest_by_speaker.insert(entry.speaker_id.max(1), entry);
        }
    }
    let total = latest_by_speaker.len();
    if total == 0 {
        return ActiveSpeakerView {
            cards: Vec::new(),
            active_sid: None,
            is_live_speaking: false,
            quiet_count: 0,
        };
    }

    let mut all: Vec<(u32, &'a voice::translator::SubtitleEntry)> =
        latest_by_speaker.into_iter().collect();
    all.sort_by(|a, b| {
        b.1.updated_at
            .cmp(&a.1.updated_at)
            .then_with(|| b.1.id.cmp(&a.1.id))
    });

    let (top_sid, top_entry) = all[0];
    let is_live_speaking = !top_entry.is_final
        || top_entry.updated_at.elapsed() < Duration::from_secs(4)
        || (tr.incoming_stage != "idle" && top_entry.updated_at.elapsed() < Duration::from_secs(8));

    let cards: Vec<(u32, &'a voice::translator::SubtitleEntry)> = all
        .into_iter()
        .enumerate()
        .filter(|(idx, (_, e))| *idx == 0 || e.updated_at.elapsed() <= ACTIVE_WINDOW)
        .map(|(_, pair)| pair)
        .take(MAX_LIVE_CARDS)
        .collect();
    let quiet_count = total.saturating_sub(cards.len());

    ActiveSpeakerView {
        cards,
        active_sid: Some(top_sid),
        is_live_speaking,
        quiet_count,
    }
}

fn tint_card_bg(base: [u8; 3], accent: Color32, mix: f32, alpha: u8) -> Color32 {
    let r = (base[0] as f32 * (1.0 - mix) + accent.r() as f32 * mix).round().clamp(0.0, 255.0) as u8;
    let g = (base[1] as f32 * (1.0 - mix) + accent.g() as f32 * mix).round().clamp(0.0, 255.0) as u8;
    let b = (base[2] as f32 * (1.0 - mix) + accent.b() as f32 * mix).round().clamp(0.0, 255.0) as u8;
    Color32::from_rgba_unmultiplied(r, g, b, alpha)
}

fn render_speaking_badge(ui: &mut egui::Ui, is_live: bool, accent: Color32, font_sz: f32) {
    let (label, fg, bg, border) = if is_live {
        (
            "● SPEAKING",
            Color32::from_rgb(16, 22, 18),
            accent,
            accent,
        )
    } else {
        (
            "● LAST",
            accent,
            tint_card_bg([22, 26, 34], accent, 0.22, 240),
            accent.linear_multiply(0.75),
        )
    };
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(0.8_f32, border))
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.label(
                RichText::new(label)
                    .size(font_sz.max(9.5))
                    .strong()
                    .color(fg),
            );
        });
}

/// Renders the pop-out always-on-top floating multi-speaker English subtitle window over Discord/games.
fn render_subtitle_overlay(
    ctx: &egui::Context,
    tr: &TranslatorUiState,
    s: &mut Settings,
    speaker_names: &BTreeMap<u32, String>,
    translator: &TranslatorHandle,
) {
    if !s.translation.overlay_enabled {
        return;
    }
    let vp_id = egui::ViewportId::from_hash_of("voice_live_subtitle_overlay");
    let builder = egui::ViewportBuilder::default()
        .with_title("Voice Live Subtitles")
        .with_inner_size([720.0, 225.0])
        .with_min_inner_size([380.0, 110.0])
        .with_always_on_top()
        .with_active(false)
        .with_transparent(false);

    let font_sz = s.translation.overlay_font_size;
    let alpha = (s.translation.overlay_opacity.clamp(0.35, 0.98) * 255.0).round() as u8;
    let mut close_clicked = false;

    ctx.show_viewport_immediate(vp_id, builder, |ctx, _class| {
        if ctx.input(|i| i.viewport().close_requested()) {
            close_clicked = true;
        }
        let bg = Color32::from_rgba_unmultiplied(14, 16, 22, alpha);
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(bg).inner_margin(egui::Margin::same(10)))
            .show(ctx, |ui| {
                let active = collect_active_speakers(tr);

                ui.horizontal(|ui| {
                    let (dot_col, label) = match tr.state {
                        WorkerState::Ready => (Color32::from_rgb(40, 200, 110), "LIVE SUBTITLES"),
                        WorkerState::Loading | WorkerState::Starting => {
                            (Color32::from_rgb(235, 180, 50), "LOADING MODELS...")
                        }
                        WorkerState::Error => (Color32::from_rgb(230, 80, 80), "ERROR"),
                        WorkerState::Off => (Color32::from_rgb(130, 136, 148), "TRANSLATION OFF"),
                    };
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
                    ui.painter().circle_filled(r.center(), 4.0, dot_col);
                    ui.label(RichText::new(label).size(11.0).strong().color(dot_col));
                    if active.cards.len() >= 2 {
                        let extra = if active.quiet_count > 0 {
                            format!(" · +{} quiet", active.quiet_count)
                        } else {
                            String::new()
                        };
                        ui.label(
                            RichText::new(format!("· {} active{extra}", active.cards.len()))
                                .size(11.0)
                                .color(Color32::from_rgb(200, 208, 224)),
                        );
                    }
                    if tr.incoming_stage != "idle" {
                        ui.label(
                            RichText::new(format!("· In: {}", tr.incoming_stage))
                                .size(11.0)
                                .color(Color32::from_rgb(100, 210, 255)),
                        );
                    }
                    if tr.outgoing_stage != "idle" {
                        ui.label(
                            RichText::new(format!("· You: {}", tr.outgoing_stage))
                                .size(11.0)
                                .color(Color32::from_rgb(100, 230, 140)),
                        );
                    }
                });
                ui.add_space(5.0);

                // Pin highlighted-text translation ABOVE the ScrollArea so it never scrolls off-screen.
                let active_selection = tr
                    .selection
                    .as_ref()
                    .filter(|sel| sel.received_at.elapsed() < Duration::from_secs(15));
                if let Some(sel) = active_selection {
                    let sel_amber = Color32::from_rgb(245, 196, 81);
                    let sel_cyan = Color32::from_rgb(96, 215, 255);
                    egui::Frame::new()
                        .fill(Color32::from_rgba_unmultiplied(18, 30, 42, 240))
                        .stroke(Stroke::new(1.4_f32, sel_cyan.linear_multiply(0.85)))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "[Selected · {} -> {}]",
                                        sel.src_lang, sel.tgt_lang
                                    ))
                                    .size((font_sz * 0.68).max(11.0))
                                    .strong()
                                    .color(sel_amber),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui
                                        .small_button("✕")
                                        .on_hover_text("Dismiss highlighted translation")
                                        .clicked()
                                    {
                                        translator.clear_selection();
                                    }
                                });
                            });
                            ui.label(
                                RichText::new(&sel.tgt_text)
                                    .size(font_sz)
                                    .strong()
                                    .color(Color32::WHITE),
                            );
                            render_back_translation(
                                ui,
                                &sel.tgt_lang,
                                &sel.back_translation,
                                (font_sz * 0.74).max(11.0),
                            );
                            if !sel.src_text.is_empty() && sel.src_text != sel.tgt_text {
                                let snippet = truncate_snippet(&sel.src_text, 180);
                                render_slang_highlighted_text(
                                    ui,
                                    &snippet,
                                    &sel.slang_notes,
                                    (font_sz * 0.68).max(10.5),
                                    Color32::from_rgb(162, 174, 190),
                                );
                            }
                            render_slang_pills(
                                ui,
                                &sel.slang_notes,
                                (font_sz * 0.64).max(10.5),
                            );
                        });
                    ui.add_space(5.0);
                }

                egui::ScrollArea::vertical()
                    .stick_to_bottom(active.cards.len() < 2)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if tr.subtitles.is_empty() && active_selection.is_none() {
                            ui.label(
                                RichText::new("Waiting for speech...")
                                    .size(font_sz * 0.85)
                                    .color(Color32::from_rgb(150, 156, 168)),
                            );
                        } else if !active.cards.is_empty() {
                            // Active Speaker View: currently speaking voice pinned at TOP with bright
                            // glowing border + SPEAKING badge; quiet voices dimmed below (capped at 4)!
                            for &(sid, entry) in &active.cards {
                                let is_active = active.active_sid == Some(sid);
                                let col = speaker_color(sid, SubDirection::Incoming);
                                let name = display_speaker_name(sid, &entry.speaker_label, speaker_names);
                                let (fill, stroke, text_col) = if is_active {
                                    (
                                        tint_card_bg([22, 26, 36], col, 0.18, 245),
                                        Stroke::new(2.4_f32, col),
                                        Color32::WHITE,
                                    )
                                } else {
                                    (
                                        Color32::from_rgba_unmultiplied(18, 21, 28, 215),
                                        Stroke::new(0.8_f32, col.linear_multiply(0.32)),
                                        Color32::from_rgb(165, 173, 188),
                                    )
                                };
                                egui::Frame::new()
                                    .fill(fill)
                                    .stroke(stroke)
                                    .corner_radius(6.0)
                                    .inner_margin(egui::Margin::symmetric(8, 5))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.horizontal_wrapped(|ui| {
                                            if is_active {
                                                render_speaking_badge(
                                                    ui,
                                                    active.is_live_speaking,
                                                    col,
                                                    font_sz * 0.56,
                                                );
                                            }
                                            ui.label(
                                                RichText::new(format!("{name} [{} -> EN]", entry.src_lang))
                                                    .size(font_sz * 0.68)
                                                    .strong()
                                                    .color(if is_active { col } else { col.linear_multiply(0.65) }),
                                            );
                                            if !is_active {
                                                let secs = entry.updated_at.elapsed().as_secs();
                                                if secs >= 2 {
                                                    ui.label(
                                                        RichText::new(format!("{secs}s ago"))
                                                            .size((font_sz * 0.56).max(9.5))
                                                            .color(Color32::from_rgb(120, 128, 142)),
                                                    );
                                                }
                                            }
                                            let mut rt = RichText::new(&entry.tgt_text)
                                                .size(if is_active { font_sz } else { font_sz * 0.88 })
                                                .color(text_col);
                                            rt = if entry.is_final {
                                                if is_active { rt.strong() } else { rt }
                                            } else {
                                                rt.italics().color(Color32::from_rgb(200, 212, 228))
                                            };
                                            ui.label(rt);
                                        });
                                        if !entry.src_text.is_empty() && entry.src_text != entry.tgt_text {
                                            render_slang_highlighted_text(
                                                ui,
                                                &entry.src_text,
                                                &entry.slang_notes,
                                                font_sz * 0.68,
                                                Color32::from_rgb(155, 164, 178),
                                            );
                                        }
                                        render_slang_pills(ui, &entry.slang_notes, (font_sz * 0.64).max(10.5));
                                    });
                                ui.add_space(4.0);
                            }
                            // Also show your most recent outgoing line underneath if present
                            if let Some(out_e) = tr.subtitles.iter().rev().find(|e| e.direction == SubDirection::Outgoing) {
                                let col = speaker_color(0, SubDirection::Outgoing);
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(format!("[You -> {}]", out_e.tgt_lang))
                                            .size(font_sz * 0.68)
                                            .strong()
                                            .color(col),
                                    );
                                    render_prosody_pill(ui, &out_e.prosody_tag, (font_sz * 0.60).max(9.5));
                                    ui.label(RichText::new(&out_e.tgt_text).size(font_sz * 0.85).color(Color32::from_rgb(215, 245, 225)));
                                });
                                render_back_translation(
                                    ui,
                                    &out_e.tgt_lang,
                                    &out_e.back_translation,
                                    (font_sz * 0.72).max(11.0),
                                );
                            }
                        } else {
                            let recent: Vec<_> = tr.subtitles.iter().rev().take(4).collect();
                            for entry in recent.into_iter().rev() {
                                let badge_col = speaker_color(entry.speaker_id, entry.direction);
                                let name = display_speaker_name(entry.speaker_id, &entry.speaker_label, speaker_names);
                                let prefix = match entry.direction {
                                    SubDirection::Incoming => format!("[{name} · {} -> EN]", entry.src_lang),
                                    SubDirection::Outgoing => format!("[You -> {}]", entry.tgt_lang),
                                };
                                egui::Frame::new()
                                    .fill(Color32::from_rgba_unmultiplied(20, 24, 32, 225))
                                    .stroke(Stroke::new(0.9_f32, badge_col.linear_multiply(0.45)))
                                    .corner_radius(6.0)
                                    .inner_margin(egui::Margin::symmetric(8, 5))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        if entry.direction == SubDirection::Outgoing
                                            && !entry.src_text.is_empty()
                                            && entry.src_text != entry.tgt_text
                                        {
                                            ui.label(
                                                RichText::new(format!("You said: {}", entry.src_text))
                                                    .size((font_sz * 0.68).max(10.5))
                                                    .color(Color32::from_rgb(168, 178, 194)),
                                            );
                                        }
                                        ui.horizontal_wrapped(|ui| {
                                            ui.label(RichText::new(prefix).size(font_sz * 0.72).strong().color(badge_col));
                                            if entry.direction == SubDirection::Outgoing {
                                                render_prosody_pill(ui, &entry.prosody_tag, (font_sz * 0.60).max(9.5));
                                            }
                                            let mut rt = RichText::new(&entry.tgt_text).size(font_sz).color(Color32::WHITE);
                                            rt = if entry.is_final {
                                                rt.strong()
                                            } else {
                                                rt.italics().color(Color32::from_rgb(200, 210, 225))
                                            };
                                            ui.label(rt);
                                        });
                                        if entry.direction == SubDirection::Outgoing {
                                            render_back_translation(
                                                ui,
                                                &entry.tgt_lang,
                                                &entry.back_translation,
                                                (font_sz * 0.74).max(11.0),
                                            );
                                        } else if !entry.src_text.is_empty() && entry.src_text != entry.tgt_text {
                                            render_slang_highlighted_text(
                                                ui,
                                                &entry.src_text,
                                                entry.slang_notes.as_slice(),
                                                font_sz * 0.72,
                                                Color32::from_rgb(165, 172, 185),
                                            );
                                        }
                                        if entry.direction == SubDirection::Incoming {
                                            render_slang_pills(ui, &entry.slang_notes, (font_sz * 0.65).max(10.5));
                                        }
                                    });
                                ui.add_space(4.0);
                            }
                        }
                    });
            });
    });

    if close_clicked {
        s.translation.overlay_enabled = false;
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if ctx.input(|i| i.viewport().close_requested()) {
            let to_tray = self.shared.settings.lock().unwrap().close_to_tray;
            if to_tray && TRAY.with(|t| t.borrow().is_some()) {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
                let h = MAIN_HWND.load(Ordering::Relaxed);
                if h != 0 {
                    unsafe {
                        let _ = ShowWindow(
                            HWND(h as *mut _),
                            windows::Win32::UI::WindowsAndMessaging::SW_HIDE,
                        );
                    }
                }
            }
        }

        // Accept drag-and-drop WAV files directly onto the Voice window as voice clone reference.
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        for p in dropped {
            if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                if ext.eq_ignore_ascii_case("wav") {
                    self.shared.translator.import_voice_ref(&p);
                    self.tab = UiTab::Translate;
                    break;
                }
            }
        }

        if self.shared.tray_changed.swap(false, Ordering::Relaxed) {
            self.save_due = Some(Instant::now());
        }
        if self.last_refresh.elapsed() > Duration::from_secs(3) {
            self.refresh_devices();
        }
        if self.last_status.elapsed() > Duration::from_millis(120) {
            self.status = self.shared.engine.status();
            self.tr_state = self.shared.translator.ui_state();
            let cur_s = self.shared.settings.lock().unwrap().clone();
            let same_out_mon = is_output_same_as_monitor(&cur_s, self.default_out.as_ref());
            self.shared.translator.set_hear_myself_flag(
                cur_s.monitor_enabled,
                same_out_mon,
                &cur_s.translation,
                &self.shared.engine,
            );
            self.last_status = Instant::now();
        }
        self.cpu.update();

        // Meters: peak since last frame, smooth fall-off (24 dB/s).
        let dt = ctx.input(|i| i.stable_dt).clamp(0.0, 0.1);
        let m = &self.shared.engine.meters;
        let (pi, po, pt) = (
            db(m.input_peak.swap(0.0)),
            db(m.output_peak.swap(0.0)),
            db(m.translated_peak.swap(0.0)),
        );
        let pinc = db(self.shared.translator.incoming_peak.swap(0.0));
        self.meter_in = pi.max(self.meter_in - 24.0 * dt);
        self.meter_out = po.max(self.meter_out - 24.0 * dt);
        self.meter_translated = pt.max(self.meter_translated - 24.0 * dt);
        self.meter_incoming = pinc.max(self.meter_incoming - 24.0 * dt);

        let old = self.shared.settings.lock().unwrap().clone();
        let mut s = old.clone();
        if !self.cjk_fonts_loaded && (self.tab == UiTab::Translate || s.translation.enabled) {
            install_multilingual_fonts(ctx, true);
            self.cjk_fonts_loaded = true;
        }
        if self.tray_state != Some((s.clean_enabled, s.translation.enabled)) {
            set_tray_state(s.clean_enabled, s.translation.enabled);
            self.tray_state = Some((s.clean_enabled, s.translation.enabled));
        }

        // Render always-on-top floating subtitle overlay viewport if enabled.
        render_subtitle_overlay(
            ctx,
            &self.tr_state,
            &mut s,
            &self.speaker_names,
            &self.shared.translator,
        );

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;

            // ---- Top Header + Mode Tabs ----
            ui.horizontal(|ui| {
                ui.heading(RichText::new("Voice").strong());
                ui.add_space(10.0);
                ui.selectable_value(&mut self.tab, UiTab::CleanMic, "Clean Mic");
                let tr_tab_label = if s.translation.enabled {
                    "Live Translate *"
                } else {
                    "Live Translate"
                };
                ui.selectable_value(&mut self.tab, UiTab::Translate, tr_tab_label);

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let (txt, col) = if self.status.running {
                        ("Running", Color32::from_rgb(40, 180, 90))
                    } else if self.status.error.is_some() {
                        ("Problem", Color32::from_rgb(220, 70, 70))
                    } else {
                        ("Starting...", Color32::from_rgb(230, 170, 40))
                    };
                    ui.label(RichText::new(txt).color(col));
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                    ui.painter().circle_filled(r.center(), 5.0, col);
                });
            });
            ui.separator();

            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 6.0;
                    match self.tab {
                        UiTab::CleanMic => self.ui_clean_mic(ui, &mut s),
                        UiTab::Translate => self.ui_translate(ui, &mut s),
                    }
                });
        });

        if s != old {
            self.apply(old, s);
        }
        {
            let g = self.shared.engine.controls.enhance_gain_db.load();
            let mut st = self.shared.settings.lock().unwrap();
            if (g - st.enhance_gain_db).abs() > 1.0 {
                st.enhance_gain_db = g;
                if self.save_due.is_none() {
                    self.save_due = Some(Instant::now() + Duration::from_secs(5));
                }
            }
        }
        if self.save_due.is_some_and(|t| Instant::now() >= t) {
            self.shared.settings.lock().unwrap().save();
            self.save_due = None;
        }
        ctx.request_repaint_after(Duration::from_millis(40));
    }
}

impl App {
    fn ui_clean_mic(&mut self, ui: &mut egui::Ui, s: &mut Settings) {
        // ---- Clean Mic ----
        card(ui, |ui| {
            ui.horizontal(|ui| {
                toggle(ui, &mut s.clean_enabled, true);
                ui.add_space(6.0);
                ui.vertical(|ui| {
                    ui.label(RichText::new("Clean Mic").size(18.0).strong());
                    ui.label(
                        RichText::new(if s.clean_enabled {
                            "Background noise is being removed"
                        } else {
                            "Off - your mic is passed through unchanged"
                        })
                        .small()
                        .weak(),
                    );
                });
            });
            ui.add_space(4.0);
            ui.add_enabled_ui(s.clean_enabled, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Strength");
                    ui.spacing_mut().slider_width = (ui.available_width() - 70.0).max(80.0);
                    ui.add(
                        egui::Slider::new(&mut s.strength, 0.0..=100.0)
                            .step_by(1.0)
                            .fixed_decimals(0)
                            .suffix(" %"),
                    );
                });
                ui.label(
                    RichText::new(if s.strength >= 99.5 {
                        "Maximum noise removal (recommended)"
                    } else {
                        "Lower = keep a little room sound for a more natural feel"
                    })
                    .small()
                    .weak(),
                );
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                toggle(ui, &mut s.enhance, false);
                ui.label(RichText::new("Enhance").strong());
            });
            ui.label(
                RichText::new(if s.enhance {
                    "Clearer and steadier: gentle tone balance, softer harsh \"s\" sounds, automatic volume levelling. Still your own voice."
                } else {
                    "Off - your voice's tone and volume are left exactly as your mic captures them"
                })
                .small()
                .weak(),
            );
        });

        // ---- Devices ----
        card(ui, |ui| {
            ui.label(RichText::new("Your microphone").strong());
            device_combo(
                ui,
                "in",
                &mut s.input_device,
                &mut s.input_device_name,
                &self.inputs,
                self.default_in.as_ref(),
                true,
                false,
            );
            level_meter(ui, self.meter_in, "Raw microphone level");
            ui.add_space(4.0);
            ui.label(RichText::new("Send clean voice to").strong());
            device_combo(
                ui,
                "out",
                &mut s.output_device,
                &mut s.output_device_name,
                &self.outputs,
                None,
                false,
                true,
            );
            level_meter(ui, self.meter_out, "Clean voice level (what others hear)");

            let out_name = s
                .output_device
                .as_ref()
                .and_then(|id| self.outputs.iter().find(|d| &d.id == id))
                .map(|d| d.name.clone());
            let have_cable = find_vb_cable(&self.outputs).is_some();
            if !have_cable {
                warn(
                    ui,
                    "VB-CABLE (free virtual microphone driver) is not installed. Voice needs it so Discord and games can pick up the clean voice.",
                    Color32::from_rgb(230, 170, 40),
                );
                ui.hyperlink_to("Get VB-CABLE from vb-audio.com", VB_CABLE_URL);
            } else if s.output_device.is_none() {
                warn(
                    ui,
                    "Choose \"CABLE Input (VB-Audio Virtual Cable)\" above so other apps can use your clean voice.",
                    Color32::from_rgb(230, 170, 40),
                );
            } else if out_name.as_deref().is_some_and(audio::is_vb_cable_render) {
                ui.label(
                    RichText::new("In Discord, games and other apps choose \u{201C}CABLE Output (VB-Audio Virtual Cable)\u{201D} as your microphone, and turn their own noise suppression off.")
                        .small(),
                );
            }
            let in_name = match &s.input_device {
                Some(id) => self.inputs.iter().find(|d| &d.id == id).map(|d| d.name.clone()),
                None => self.default_in.as_ref().map(|d| d.name.clone()),
            };
            if in_name
                .as_deref()
                .is_some_and(|n| n.to_lowercase().contains("cable output"))
                && out_name.as_deref().is_some_and(audio::is_vb_cable_render)
            {
                warn(
                    ui,
                    "Your microphone is set to the virtual cable itself, which makes a feedback loop. Pick your real microphone.",
                    Color32::from_rgb(220, 70, 70),
                );
            }
        });

        // ---- Hear myself ----
        card(ui, |ui| {
            ui.horizontal(|ui| {
                toggle(ui, &mut s.monitor_enabled, false);
                ui.label(RichText::new("Hear myself").strong());
            });
            ui.add_enabled_ui(s.monitor_enabled, |ui| {
                device_combo(
                    ui,
                    "mon",
                    &mut s.monitor_device,
                    &mut s.monitor_device_name,
                    &self.outputs,
                    self.default_out.as_ref(),
                    true,
                    false,
                );
                ui.horizontal(|ui| {
                    ui.label("Volume");
                    ui.spacing_mut().slider_width = (ui.available_width() - 70.0).max(80.0);
                    ui.add(
                        egui::Slider::new(&mut s.monitor_volume, 0.0..=200.0)
                            .step_by(1.0)
                            .fixed_decimals(0)
                            .suffix(" %"),
                    );
                });
                ui.label(
                    RichText::new("You hear exactly what others hear. 100 % = true level. Use headphones.")
                        .small()
                        .weak(),
                );
            });
            let mon_id = s
                .monitor_device
                .clone()
                .or(self.default_out.as_ref().map(|d| d.id.clone()));
            if s.monitor_enabled && mon_id.is_some() && mon_id == s.output_device {
                warn(
                    ui,
                    "\"Hear myself\" is pointed at the virtual cable. Pick your headphones instead.",
                    Color32::from_rgb(230, 170, 40),
                );
            }
        });

        // ---- Latency / status ----
        card(ui, |ui| {
            ui.label(RichText::new("Processing").strong());
            ui.label(
                RichText::new("AI noise removal: DeepFilterNet3, low-latency network (runs on the CPU)")
                    .small()
                    .weak(),
            );
            let st = &self.status;
            if let Some(o) = st.output.as_ref().filter(|o| o.running) {
                ui.label(format!("Delay, mic to other apps: \u{2248} {:.0} ms", o.latency_ms));
            }
            if let Some(o) = st.monitor.as_ref().filter(|o| o.running) {
                ui.label(format!("Delay, mic to your ears: \u{2248} {:.0} ms", o.latency_ms));
            }
            ui.label(
                RichText::new(format!(
                    "CPU {:.1} % \u{00B7} AI model {:.2} ms per 10 ms of audio",
                    self.cpu.pct,
                    self.shared.engine.meters.dsp_ms_avg.load()
                ))
                .small()
                .weak(),
            );
            if let Some(e) = &st.error {
                warn(ui, &format!("Microphone: {e}"), Color32::from_rgb(220, 70, 70));
            }
            for (label, p) in [("Output", &st.output), ("Hear myself", &st.monitor)] {
                if let Some(e) = p.as_ref().and_then(|p| p.error.clone()) {
                    warn(ui, &format!("{label}: {e} (retrying)"), Color32::from_rgb(220, 70, 70));
                }
            }
        });

        // ---- App options ----
        ui.horizontal_wrapped(|ui| {
            let mut auto = self.autostart;
            if ui.checkbox(&mut auto, "Start with Windows").changed() {
                match settings::set_autostart(auto) {
                    Ok(()) => {
                        self.autostart = settings::autostart_enabled();
                        self.autostart_error = None;
                    }
                    Err(e) => self.autostart_error = Some(e.to_string()),
                }
            }
            ui.checkbox(&mut s.start_minimized, "Start hidden in tray");
            ui.checkbox(&mut s.close_to_tray, "Close button keeps running in tray");
        });
        if let Some(e) = &self.autostart_error {
            ui.label(RichText::new(e).color(Color32::from_rgb(220, 70, 70)).small());
        }
    }

    fn ui_translate(&mut self, ui: &mut egui::Ui, s: &mut Settings) {
        let tr = self.tr_state.clone();

        // ---- Master Live Translation Card ----
        card(ui, |ui| {
            ui.horizontal(|ui| {
                toggle(ui, &mut s.translation.enabled, true);
                ui.add_space(6.0);
                ui.vertical(|ui| {
                    ui.label(RichText::new("Live Voice Translation").size(17.5).strong());
                    let (col, status_txt) = match tr.state {
                        WorkerState::Off => (Color32::from_rgb(150, 156, 168), tr.detail.clone()),
                        WorkerState::Starting | WorkerState::Loading => {
                            (Color32::from_rgb(235, 180, 50), tr.detail.clone())
                        }
                        WorkerState::Ready => (Color32::from_rgb(40, 200, 110), tr.status_line()),
                        WorkerState::Error => (Color32::from_rgb(230, 80, 80), tr.detail.clone()),
                    };
                    ui.label(RichText::new(status_txt).small().color(col));
                });
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.checkbox(&mut s.translation.overlay_enabled, "Floating Always-on-Top Subtitles");
                if !tr.pqc_cipher.is_empty() {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        egui::Frame::new()
                            .fill(Color32::from_rgb(16, 46, 42))
                            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(45, 185, 155)))
                            .corner_radius(4.0)
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("PQC: X-Wing ML-KEM-1024 + ML-DSA-87")
                                        .size(10.5)
                                        .strong()
                                        .color(Color32::from_rgb(90, 235, 200)),
                                )
                                .on_hover_text(
                                    "100% Pure-Rust In-Process + Hybrid Post-Quantum Security:\n\
                                     • Zero Python / Zero IPC: All AI inference (Cohere 2.0, Qwen3-ASR, HY-MT1.5, VoxCPM2, Nemotron-3, CAM++, Silero VAD) runs directly in-process via embedded CUDA PTX\n\
                                     • Voice Biometric Vault: X25519 + NIST FIPS 203 ML-KEM-1024 (X-Wing SHA3-256) + AES-256-GCM encrypted + NIST FIPS 204 ML-DSA-87 lattice-signed + Windows DPAPI\n\
                                     • Zero Plaintext Biometrics: Voice reference audio stays strictly in RAM and encrypted vault only",
                                );
                            });
                    });
                }
            });
            ui.checkbox(
                &mut s.translation.selection_translate_enabled,
                "Translate highlighted text anywhere (mouse / Alt+T)",
            )
            .on_hover_text(
                "Highlight text in any Windows app with your mouse (drag or double-click) or press Alt+T for instant local GPU translation.",
            );
            if s.translation.selection_translate_enabled && tr.selection.is_none() {
                ui.label(
                    RichText::new(
                        "Highlight any text anywhere (or press Alt+T) for instant translation",
                    )
                    .small()
                    .color(Color32::from_rgb(125, 195, 220)),
                );
            }
        });

        // ---- Outgoing: My Voice -> Cloned Target Language -> VB-CABLE ----
        card(ui, |ui| {
            ui.horizontal(|ui| {
                toggle(ui, &mut s.translation.outgoing_enabled, false);
                ui.label(RichText::new("Outgoing: Clone My Voice -> Target Language").strong());
            });
            ui.add_enabled_ui(s.translation.outgoing_enabled, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label("I speak");
                    lang_combo(ui, "src_lang", &mut s.translation.source_lang, SOURCE_LANGUAGES, 115.0);
                    ui.label("->");
                    lang_combo(ui, "tgt_lang", &mut s.translation.target_lang, TARGET_LANGUAGES, 130.0);
                });

                ui.add_space(4.0);
                ui.checkbox(
                    &mut s.translation.voice_clone_enabled,
                    "Auto-clone my voice (zero setup — learns automatically as you speak)",
                );
                ui.checkbox(
                    &mut s.translation.emotion_transfer_enabled,
                    "Preserve vocal emphasis punctuation (! / ?)",
                )
                .on_hover_text(
                    "Optional: detects strong vocal stress or rising questions to add ! / ? in translated text while keeping 100% pure VoxCPM 2.0 voice cloning (never alters your voice timbre).",
                );

                // Automatic Voice Clone Status Strip (zero manual 8s recording needed!)
                egui::Frame::new()
                    .fill(ui.visuals().extreme_bg_color)
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        let prof = &tr.profile;
                        ui.horizontal(|ui| {
                            let col = Color32::from_rgb(70, 200, 120);
                            ui.label(RichText::new(&prof.status_msg).small().color(col));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui
                                    .small_button("Reset")
                                    .on_hover_text("Clear learned voice so it auto-clones your next sentence fresh")
                                    .clicked()
                                {
                                    self.shared.translator.reset_voice_profile();
                                }
                                if ui
                                    .add_enabled(
                                        s.translation.enabled && tr.state == WorkerState::Ready,
                                        egui::Button::new(RichText::new("Test").small()),
                                    )
                                    .on_hover_text("Hear a quick preview of your cloned voice in headphones")
                                    .clicked()
                                {
                                    self.shared.translator.trigger_test_clone(&s.translation.target_lang);
                                }
                            });
                        });
                    });

                ui.add_space(4.0);
                level_meter(ui, self.meter_translated, "Cloned translated voice -> VB-CABLE");
                ui.checkbox(
                    &mut s.translation.mute_raw_while_translating,
                    "Mute raw mic in Discord while translating (recommended)",
                );
                ui.checkbox(
                    &mut s.translation.hear_translated_out,
                    "Hear my own translated voice in headphones",
                );
                ui.checkbox(
                    &mut s.translation.back_translate_enabled,
                    "Verify outgoing voice in English (back-translation)",
                )
                .on_hover_text(
                    "Translates your outgoing target-language sentence back to English right under your subtitle so you can verify exact meaning (0 ms added voice latency).",
                );
            });
        });

        // ---- Incoming: Other Person -> English Subtitles ----
        card(ui, |ui| {
            ui.horizontal(|ui| {
                toggle(ui, &mut s.translation.incoming_enabled, false);
                ui.label(RichText::new("Incoming: Other Person -> English Subtitles").strong());
            });
            ui.add_enabled_ui(s.translation.incoming_enabled, |ui| {
                ui.add_space(4.0);
                // Mode switcher: Direct App Audio (Win11 Process Loopback · Zero Echo) vs Normal Mode (Speakers)
                let is_app_mode = s.translation.incoming_mode != "device";
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Capture mode").small());
                    if ui
                        .selectable_label(is_app_mode, "Direct App Audio (Zero Echo)")
                        .on_hover_text("Captures app audio directly from Windows 11 mixer and excludes Voice.exe — zero self-echo even with Hear myself or dubbing ON.")
                        .clicked()
                    {
                        s.translation.incoming_mode = "app".to_string();
                        self.audio_apps = audio::list_audio_apps();
                    }
                    if ui
                        .selectable_label(!is_app_mode, "Normal Mode (Speakers)")
                        .on_hover_text("Classic hardware speaker/headset loopback (captures everything sent to the selected output device).")
                        .clicked()
                    {
                        s.translation.incoming_mode = "device".to_string();
                    }
                });
                ui.add_space(2.0);
                if is_app_mode {
                    ui.label(RichText::new("Listen to app directly (excludes Voice · zero echo)").small());
                    let cur_label = match s.translation.incoming_app.as_deref() {
                        None | Some("") => "All Apps (excl. Voice · Zero Echo)".to_string(),
                        Some(exe) => {
                            if let Some(a) = self.audio_apps.iter().find(|a| a.exe.eq_ignore_ascii_case(exe)) {
                                if a.is_playing {
                                    format!("♪ {} ({})", a.display_name, a.exe)
                                } else {
                                    format!("{} ({})", a.display_name, a.exe)
                                }
                            } else {
                                format!("{exe} (waiting for app...)")
                            }
                        }
                    };
                    let mut refresh_apps = false;
                    ui.horizontal(|ui| {
                        let combo_w = (ui.available_width() - 34.0).max(160.0);
                        egui::ComboBox::from_id_salt("inc_app")
                            .width(combo_w)
                            .selected_text(cur_label)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut s.translation.incoming_app,
                                    None,
                                    "All Apps (excl. Voice · Zero Echo)",
                                );
                                if !self.audio_apps.is_empty() {
                                    ui.separator();
                                }
                                for app in &self.audio_apps {
                                    let txt = if app.is_playing {
                                        format!("♪ {} ({})", app.display_name, app.exe)
                                    } else {
                                        format!("{} ({})", app.display_name, app.exe)
                                    };
                                    let selected = s
                                        .translation
                                        .incoming_app
                                        .as_deref()
                                        .is_some_and(|e| e.eq_ignore_ascii_case(&app.exe));
                                    if ui.selectable_label(selected, txt).clicked() {
                                        s.translation.incoming_app = Some(app.exe.clone());
                                    }
                                }
                            });
                        if ui
                            .small_button("↻")
                            .on_hover_text("Refresh running apps list")
                            .clicked()
                        {
                            refresh_apps = true;
                        }
                    });
                    if refresh_apps {
                        self.audio_apps = audio::list_audio_apps();
                    }
                    ui.label(
                        RichText::new("Zero self-echo: Voice's own audio is excluded in Windows 11 before capture. Pick one app (e.g. Discord, Opera, Spotify) to ignore all other apps too.")
                            .small()
                            .color(Color32::from_rgb(130, 210, 165)),
                    );
                } else {
                    ui.label(RichText::new("Listen to audio output (Speakers / Headset)").small());
                    device_combo(
                        ui,
                        "inc_dev",
                        &mut s.translation.incoming_device,
                        &mut s.translation.incoming_device_name,
                        &self.outputs,
                        self.default_out.as_ref(),
                        true,
                        false,
                    );
                }
                level_meter(ui, self.meter_incoming, "Incoming audio level");
                ui.horizontal(|ui| {
                    ui.label("Incoming language");
                    lang_combo(ui, "inc_lang", &mut s.translation.incoming_lang, SOURCE_LANGUAGES, 130.0);
                    ui.label("-> English");
                });
                ui.horizontal(|ui| {
                    ui.checkbox(
                        &mut s.translation.multi_speaker_enabled,
                        "Distinguish multiple voices (Speaker 1, 2, 3...)",
                    );
                });
                ui.checkbox(
                    &mut s.translation.slang_lookup_enabled,
                    "Highlight & explain incoming slang in blue (live web lookup)",
                );
                ui.checkbox(
                    &mut s.translation.incoming_dub_enabled,
                    "Also speak English audio in headphones (optional)",
                );
                if let Some(err) = &tr.incoming_error {
                    warn(ui, &format!("Incoming audio: {err}"), Color32::from_rgb(220, 70, 70));
                }
                if !is_app_mode {
                    let eff_inc_id = s
                        .translation
                        .incoming_device
                        .as_deref()
                        .or_else(|| self.default_out.as_ref().map(|d| d.id.as_str()));
                    if s.translation.enabled
                        && s.translation.outgoing_enabled
                        && s.output_device.as_deref().is_some()
                        && s.output_device.as_deref() == eff_inc_id
                    {
                        warn(
                            ui,
                            "Tip: Clean Mic Output is set to your Speakers instead of VB-CABLE (CABLE Input) — your own translated voice will loop back into Incoming Subtitles! Switch to Direct App Audio (Zero Echo) or select VB-CABLE.",
                            Color32::from_rgb(230, 170, 40),
                        );
                    }
                    if s.monitor_enabled && s.translation.enabled {
                        warn(
                            ui,
                            "Tip: Turn \"Hear myself\" off in Normal Mode (or switch to Direct App Audio) so your own mic monitor doesn't get captured by speaker loopback.",
                            Color32::from_rgb(230, 170, 40),
                        );
                    }
                }
            });
        });

        // ---- Highlighted Text Translation Card (whenever user highlights text anywhere) ----
        if let Some(ref sel) = tr.selection {
            render_selection_card(ui, sel, &self.shared.translator);
        }

        // ---- Multi-Speaker Live Subtitles Panel ----
        card(ui, |ui| {
            let active = collect_active_speakers(&tr);

            ui.horizontal(|ui| {
                ui.label(RichText::new("Live Subtitles").strong());
                if !active.cards.is_empty() {
                    let badge_txt = if active.quiet_count > 0 {
                        format!("{} active · +{} quiet", active.cards.len(), active.quiet_count)
                    } else if active.cards.len() >= 2 {
                        format!("{} active", active.cards.len())
                    } else {
                        "1 voice".to_string()
                    };
                    ui.label(
                        RichText::new(badge_txt)
                            .small()
                            .strong()
                            .color(Color32::from_rgb(242, 201, 76)),
                    );
                }
                if tr.incoming_stage != "idle" {
                    ui.label(
                        RichText::new(format!("In: {}", tr.incoming_stage))
                            .small()
                            .color(Color32::from_rgb(80, 210, 255)),
                    );
                }
                if tr.outgoing_stage != "idle" {
                    ui.label(
                        RichText::new(format!("Out: {}", tr.outgoing_stage))
                            .small()
                            .color(Color32::from_rgb(90, 225, 130)),
                    );
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Clear").clicked() {
                        self.shared.translator.clear_subtitles();
                    }
                    if ui
                        .small_button("Reset Voices")
                        .on_hover_text("Reset Speaker 1/2/3 IDs when starting a new call or video")
                        .clicked()
                    {
                        self.shared.translator.reset_speakers();
                        self.speaker_names.clear();
                        self.editing_speaker = None;
                    }
                });
            });

            // Active Speaker Strip: currently speaking voice pinned at TOP with glowing accent
            // border + SPEAKING badge; quiet speakers dimmed below & expired after 45s (max 4 cards).
            if !active.cards.is_empty() {
                ui.add_space(4.0);
                for &(sid, entry) in &active.cards {
                    let is_active = active.active_sid == Some(sid);
                    let col = speaker_color(sid, SubDirection::Incoming);
                    let default_lbl = entry.speaker_label.as_str();
                    let (fill, stroke, text_col) = if is_active {
                        (
                            tint_card_bg([22, 26, 36], col, 0.17, 255),
                            Stroke::new(2.4_f32, col),
                            Color32::WHITE,
                        )
                    } else {
                        (
                            Color32::from_rgb(18, 21, 28),
                            Stroke::new(0.8_f32, col.linear_multiply(0.32)),
                            Color32::from_rgb(162, 170, 184),
                        )
                    };
                    egui::Frame::new()
                        .fill(fill)
                        .stroke(stroke)
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                if is_active {
                                    render_speaking_badge(ui, active.is_live_speaking, col, 10.0);
                                }
                                if self.editing_speaker == Some(sid) {
                                    let buf = self
                                        .speaker_names
                                        .entry(sid)
                                        .or_insert_with(|| default_lbl.to_string());
                                    let resp = ui.add(
                                        egui::TextEdit::singleline(buf)
                                            .desired_width(110.0)
                                            .hint_text(default_lbl),
                                    );
                                    if resp.lost_focus() || ui.small_button("OK").clicked() {
                                        self.editing_speaker = None;
                                    }
                                } else {
                                    let name = display_speaker_name(sid, default_lbl, &self.speaker_names);
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(name)
                                                    .size(11.5)
                                                    .strong()
                                                    .color(if is_active { col } else { col.linear_multiply(0.65) }),
                                            )
                                            .frame(false),
                                        )
                                        .on_hover_text("Click to rename this voice")
                                        .clicked()
                                    {
                                        self.editing_speaker = Some(sid);
                                    }
                                }
                                ui.label(
                                    RichText::new(format!("[{} -> EN]", entry.src_lang))
                                        .size(11.0)
                                        .color(if is_active { col.linear_multiply(0.9) } else { Color32::from_rgb(122, 130, 145) }),
                                );
                                if !is_active {
                                    let secs = entry.updated_at.elapsed().as_secs();
                                    if secs >= 2 {
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            ui.label(
                                                RichText::new(format!("{secs}s ago"))
                                                    .size(10.0)
                                                    .color(Color32::from_rgb(115, 122, 136)),
                                            );
                                        });
                                    }
                                }
                            });
                            let mut rt = RichText::new(&entry.tgt_text)
                                .size(if is_active { 15.5 } else { 13.5 })
                                .color(text_col);
                            rt = if entry.is_final {
                                if is_active { rt.strong() } else { rt }
                            } else {
                                rt.italics().color(Color32::from_rgb(195, 208, 224))
                            };
                            ui.label(rt);
                            render_slang_pills(ui, &entry.slang_notes, 11.0);
                        });
                    ui.add_space(3.0);
                }
            }

            ui.add_space(4.0);
            egui::Frame::new()
                .fill(Color32::from_rgb(17, 19, 24))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    egui::ScrollArea::vertical()
                        .id_salt("subtitles_scroll")
                        .max_height(210.0)
                        .min_scrolled_height(130.0)
                        .stick_to_bottom(true)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            if tr.subtitles.is_empty() {
                                ui.label(
                                    RichText::new(if s.translation.enabled {
                                        "Listening... Just speak into your mic (auto-clones your voice!) or play incoming multi-speaker audio to see live English subtitles here."
                                    } else {
                                        "Turn Live Voice Translation ON above and start talking — zero setup required."
                                    })
                                    .small()
                                    .weak(),
                                );
                            } else {
                                for entry in &tr.subtitles {
                                    let accent = speaker_color(entry.speaker_id, entry.direction);
                                    let name = display_speaker_name(
                                        entry.speaker_id,
                                        &entry.speaker_label,
                                        &self.speaker_names,
                                    );
                                    let header = match entry.direction {
                                        SubDirection::Incoming => {
                                            let lat = if entry.asr_ms + entry.mt_ms > 0 {
                                                format!(" · {} ms", entry.asr_ms + entry.mt_ms)
                                            } else {
                                                String::new()
                                            };
                                            format!("{}  {} [{} -> EN]{lat}", entry.timestamp, name, entry.src_lang)
                                        }
                                        SubDirection::Outgoing => {
                                            let lat = if entry.ttfa_ms > 0 {
                                                format!(" · voice {} ms", entry.ttfa_ms)
                                            } else if entry.asr_ms + entry.mt_ms > 0 {
                                                format!(" · {} ms", entry.asr_ms + entry.mt_ms)
                                            } else {
                                                String::new()
                                            };
                                            format!("{}  You [{} -> {}]{lat}", entry.timestamp, entry.src_lang, entry.tgt_lang)
                                        }
                                    };
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new(header).size(11.0).strong().color(accent));
                                        if entry.direction == SubDirection::Outgoing {
                                            render_prosody_pill(ui, &entry.prosody_tag, 10.0);
                                        }
                                        if entry.direction == SubDirection::Incoming && entry.is_final {
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                let search_id = ui.make_persistent_id(("slang_rag_searching", entry.id));
                                                let searching = ui
                                                    .ctx()
                                                    .data(|d| d.get_temp::<(Instant, usize)>(search_id))
                                                    .is_some_and(|(t, prev_n)| {
                                                        entry.slang_notes.len() == prev_n
                                                            && t.elapsed() < Duration::from_secs(4)
                                                    });
                                                if searching {
                                                    ui.ctx().request_repaint_after(Duration::from_millis(250));
                                                    ui.label(
                                                        RichText::new("✦ Searching...")
                                                            .size(10.0)
                                                            .italics()
                                                            .color(Color32::from_rgb(104, 214, 255)),
                                                    );
                                                } else if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new("?")
                                                                .size(10.5)
                                                                .strong()
                                                                .color(Color32::from_rgb(138, 180, 248)),
                                                        )
                                                        .fill(Color32::from_rgb(20, 42, 74))
                                                        .corner_radius(4.0),
                                                    )
                                                    .on_hover_text("Search the web (RAG) for unfamiliar slang in this sentence")
                                                    .clicked()
                                                {
                                                    ui.ctx().data_mut(|d| {
                                                        d.insert_temp(
                                                            search_id,
                                                            (Instant::now(), entry.slang_notes.len()),
                                                        )
                                                    });
                                                    self.shared.translator.lookup_sentence(entry.id);
                                                }
                                            });
                                        }
                                    });
                                    let main_col = if entry.is_final {
                                        Color32::WHITE
                                    } else {
                                        Color32::from_rgb(190, 200, 215)
                                    };
                                    if entry.direction == SubDirection::Incoming
                                        && entry.src_lang.eq_ignore_ascii_case("english")
                                        && !entry.slang_notes.is_empty()
                                    {
                                        render_slang_highlighted_text(
                                            ui,
                                            &entry.tgt_text,
                                            &entry.slang_notes,
                                            15.5,
                                            main_col,
                                        );
                                    } else {
                                        let mut main_rt = RichText::new(&entry.tgt_text).size(15.5).color(main_col);
                                        main_rt = if entry.is_final { main_rt.strong() } else { main_rt.italics() };
                                        ui.label(main_rt);
                                    }
                                    if entry.direction == SubDirection::Outgoing {
                                        render_back_translation(
                                            ui,
                                            &entry.tgt_lang,
                                            &entry.back_translation,
                                            12.2,
                                        );
                                    }
                                    if !entry.src_text.is_empty() && entry.src_text != entry.tgt_text {
                                        let notes = if entry.direction == SubDirection::Incoming {
                                            entry.slang_notes.as_slice()
                                        } else {
                                            &[]
                                        };
                                        render_slang_highlighted_text(
                                            ui,
                                            &entry.src_text,
                                            notes,
                                            12.0,
                                            Color32::from_rgb(155, 162, 175),
                                        );
                                    }
                                    if entry.direction == SubDirection::Incoming {
                                        render_slang_pills(ui, &entry.slang_notes, 11.2);
                                    }
                                    ui.add_space(6.0);
                                }
                            }
                        });
                });
        });

        let cohere_active = is_cohere_quality_mode(&s.translation.quality_mode);
        let cohere_lang_outside = cohere_active
            && (!is_cohere_supported_lang(&s.translation.source_lang)
                || !is_cohere_supported_lang(&s.translation.incoming_lang));
        if cohere_lang_outside {
            warn(
                ui,
                "Selected language (e.g. Filipino/Thai/Hindi) is outside Cohere Transcribe 2.0's 14 languages — switch Speech Engine to Qwen3-ASR-1.7B for full 30-language support.",
                Color32::from_rgb(230, 175, 65),
            );
            ui.add_space(4.0);
        }

        // ---- Collapsible Efficiency & Latency Tuning ----
        egui::CollapsingHeader::new("Accuracy, Latency & Overlay Settings")
            .default_open(false)
            .show(ui, |ui| {
                let quality_label = |mode: &str| match mode {
                    "cohere_nano" => "Cohere Transcribe 2.0 Nano (450M · Ultra-Fast)",
                    "accurate" => "Qwen3-ASR-1.7B (30 langs · Thai/Hindi)",
                    "balanced" => "Qwen3-ASR-0.6B (Fast · 30 langs)",
                    _ => "Cohere Transcribe 2.0 (2B · SOTA 14 langs)",
                };
                ui.horizontal(|ui| {
                    ui.label("Speech engine");
                    egui::ComboBox::from_id_salt("qual_mode")
                        .selected_text(quality_label(&s.translation.quality_mode))
                        .show_ui(ui, |ui| {
                            for mode in ["cohere_2b", "cohere_nano", "accurate", "balanced"] {
                                ui.selectable_value(
                                    &mut s.translation.quality_mode,
                                    mode.to_string(),
                                    quality_label(mode),
                                );
                            }
                        });
                });
                if cohere_active {
                    let is_verbatim = s.translation.transcript_mode == "verbatim";
                    ui.horizontal(|ui| {
                        ui.label("Transcript style");
                        if ui
                            .selectable_label(!is_verbatim, "Clean (no fillers)")
                            .on_hover_text(
                                "Cohere Transcribe 2.0 native clean mode: removes filler words (um, uh) and disfluencies for cleaner subtitles and translation.",
                            )
                            .clicked()
                        {
                            s.translation.transcript_mode = "clean".to_string();
                        }
                        if ui
                            .selectable_label(is_verbatim, "Verbatim")
                            .on_hover_text(
                                "Cohere Transcribe 2.0 native verbatim mode: keeps exact spoken words including fillers and disfluencies.",
                            )
                            .clicked()
                        {
                            s.translation.transcript_mode = "verbatim".to_string();
                        }
                    });
                }
                ui.horizontal(|ui| {
                    ui.label("Pause trigger");
                    ui.add(
                        egui::Slider::new(&mut s.translation.vad_silence_ms, 240..=900)
                            .suffix(" ms"),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("Voice clone steps");
                    ui.add(egui::Slider::new(&mut s.translation.tts_steps, 5..=10));
                });
                ui.horizontal(|ui| {
                    ui.label("Overlay font size");
                    ui.add(egui::Slider::new(&mut s.translation.overlay_font_size, 14.0..=28.0).fixed_decimals(0));
                });
                ui.horizontal(|ui| {
                    ui.label("Overlay opacity");
                    ui.add(egui::Slider::new(&mut s.translation.overlay_opacity, 0.40..=0.98).fixed_decimals(2));
                });
                ui.label(
                    RichText::new("100% local on your NVIDIA GPU: Silero VAD v5 + NVIDIA Nemotron-3 & CAM++ (8 voices) + Cohere Transcribe 2.0 / Qwen3-ASR + HY-MT1.5 + VoxCPM 2.0 (48 kHz).")
                        .small()
                        .weak(),
                );
                ui.label(
                    RichText::new("Security: 100% Pure-Rust In-Process (Zero Python/IPC) · PQC Voice Vault (X25519 + NIST FIPS 203 ML-KEM-1024 + FIPS 204 ML-DSA-87 + AES-256-GCM + DPAPI).")
                        .small()
                        .color(Color32::from_rgb(90, 205, 180)),
                );
            });
    }
}

impl Drop for App {
    fn drop(&mut self) {
        {
            let mut s = self.shared.settings.lock().unwrap();
            s.enhance_gain_db = self.shared.engine.controls.enhance_gain_db.load();
            s.save();
        }
        self.shared.translator.shutdown(&self.shared.engine);
        self.shared.engine.shutdown();
        TRAY.with(|t| drop(t.borrow_mut().take()));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let start_hidden_flag = args.iter().any(|a| a == "--tray");
    voice::logger::init(cfg!(debug_assertions));
    std::panic::set_hook(Box::new(|info| {
        log::error!("crash: {info}");
        log::logger().flush();
    }));

    // Single instance: a second launch just brings the first window to the front.
    unsafe {
        let _mutex = CreateMutexW(None, false, w!("Local\\Voice.CleanMic.SingleInstance"));
        if GetLastError() == ERROR_ALREADY_EXISTS {
            if let Ok(h) = FindWindowW(None, w!("Voice")) {
                let _ = ShowWindow(h, SW_SHOW);
                let _ = ShowWindow(h, SW_RESTORE);
                let _ = SetForegroundWindow(h);
            }
            return;
        }
        std::mem::forget(_mutex);
    }
    log::info!("Voice {} starting", env!("CARGO_PKG_VERSION"));
    // Keep normal process priority class so background AI model loading/packing threads
    // never preempt real-time WASAPI audio threads (which elevate via MMCSS "Pro Audio").

    let mut settings = Settings::load();
    let _com = audio::ComGuard::new_sta();
    if !settings.output_initialised {
        if let Some(c) = audio::list_devices(Dir::Render)
            .ok()
            .and_then(|l| find_vb_cable(&l).cloned())
        {
            log::info!("auto-selected '{}' as the virtual microphone output", c.name);
            settings.output_device = Some(c.id);
            settings.output_device_name = Some(c.name);
            settings.output_initialised = true;
            settings.save();
        }
    }

    let controls = Arc::new(Controls::new(
        settings.clean_enabled,
        settings.strength,
        settings.monitor_volume,
    ));
    controls.enhance.store(settings.enhance, Ordering::Relaxed);
    controls.enhance_gain_db.store(settings.enhance_gain_db);
    let engine = EngineHandle::start(Shared::engine_config(&settings), controls);

    let translator = TranslatorHandle::new();
    let startup_def_out = audio::default_device(Dir::Render).ok().flatten();
    translator.set_monitor_device(settings.monitor_device.clone());
    translator.set_hear_myself_flag(
        settings.monitor_enabled,
        is_output_same_as_monitor(&settings, startup_def_out.as_ref()),
        &settings.translation,
        &engine,
    );
    if settings.translation.enabled {
        translator.apply(&settings.translation, &engine);
    }

    let start_hidden = start_hidden_flag || settings.start_minimized;
    let shared = Arc::new(Shared {
        settings: Mutex::new(settings),
        engine,
        translator,
        tray_changed: AtomicBool::new(false),
    });

    let icon = egui::IconData { rgba: make_icon(64, true), width: 64, height: 64 };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(APP_TITLE)
            .with_inner_size([475.0, 780.0])
            .with_min_inner_size([400.0, 460.0])
            .with_icon(Arc::new(icon))
            .with_visible(!start_hidden),
        centered: true,
        ..Default::default()
    };

    let shared_for_app = shared.clone();
    let result = eframe::run_native(
        APP_TITLE,
        options,
        Box::new(move |cc| {
            let shared = shared_for_app;
            use raw_window_handle::{HasWindowHandle, RawWindowHandle};
            if let Ok(h) = cc.window_handle() {
                if let RawWindowHandle::Win32(w) = h.as_raw() {
                    MAIN_HWND.store(w.hwnd.get(), Ordering::Relaxed);
                }
            }
            install_multilingual_fonts(&cc.egui_ctx, false);
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            cc.egui_ctx.style_mut(|s| {
                s.spacing.button_padding = Vec2::new(8.0, 4.0);
                s.spacing.interact_size.y = 24.0;
                use egui::{FontId, TextStyle};
                s.text_styles.insert(TextStyle::Small, FontId::proportional(12.0));
                s.text_styles.insert(TextStyle::Body, FontId::proportional(14.5));
                s.text_styles.insert(TextStyle::Button, FontId::proportional(14.5));
                s.text_styles.insert(TextStyle::Heading, FontId::proportional(22.0));
            });

            let (clean_on, tr_on, mon_on, ov_on) = {
                let s = shared.settings.lock().unwrap();
                (
                    s.clean_enabled,
                    s.translation.enabled,
                    s.monitor_enabled,
                    s.translation.overlay_enabled,
                )
            };
            let menu = Menu::new();
            let open = MenuItem::with_id("open", "Open Voice", true, None);
            let menu_clean = CheckMenuItem::with_id("clean", "Clean Mic", true, clean_on, None);
            let menu_translate = CheckMenuItem::with_id("translate", "Live Translation", true, tr_on, None);
            let menu_overlay = CheckMenuItem::with_id("overlay", "Floating Subtitles", true, ov_on, None);
            let menu_monitor = CheckMenuItem::with_id("monitor", "Hear myself", true, mon_on, None);
            let quit = MenuItem::with_id("quit", "Quit Voice", true, None);
            let _ = menu.append_items(&[
                &open,
                &PredefinedMenuItem::separator(),
                &menu_clean,
                &menu_translate,
                &menu_overlay,
                &menu_monitor,
                &PredefinedMenuItem::separator(),
                &quit,
            ]);
            match TrayIconBuilder::new()
                .with_tooltip("Voice")
                .with_menu(Box::new(menu))
                .with_menu_on_left_click(false)
                .with_icon(tray_icon_image(clean_on).expect("icon"))
                .build()
            {
                Ok(t) => TRAY.with(|c| *c.borrow_mut() = Some(t)),
                Err(e) => log::error!("tray icon: {e}"),
            }

            let ctx = cc.egui_ctx.clone();
            TrayIconEvent::set_event_handler(Some(move |e: TrayIconEvent| match e {
                TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. }
                | TrayIconEvent::DoubleClick { button: MouseButton::Left, .. } => show_main_window(&ctx),
                _ => {}
            }));
            let ctx = cc.egui_ctx.clone();
            let sh = shared.clone();
            MenuEvent::set_event_handler(Some(move |e: MenuEvent| match e.id.0.as_str() {
                "open" => show_main_window(&ctx),
                "quit" => quit_app(&sh),
                "clean" | "monitor" | "translate" | "overlay" => {
                    let (cfg, tr_cfg, mon_on, same_out_mon) = {
                        let mut s = sh.settings.lock().unwrap();
                        match e.id.0.as_str() {
                            "clean" => {
                                s.clean_enabled = !s.clean_enabled;
                                sh.engine.controls.clean_enabled.store(s.clean_enabled, Ordering::Relaxed);
                            }
                            "monitor" => s.monitor_enabled = !s.monitor_enabled,
                            "translate" => s.translation.enabled = !s.translation.enabled,
                            "overlay" => s.translation.overlay_enabled = !s.translation.overlay_enabled,
                            _ => {}
                        }
                        set_tray_state(s.clean_enabled, s.translation.enabled);
                        s.save();
                        let def_out = audio::default_device(Dir::Render).ok().flatten();
                        let same = is_output_same_as_monitor(&s, def_out.as_ref());
                        (Shared::engine_config(&s), s.translation.clone(), s.monitor_enabled, same)
                    };
                    if e.id.0 == "clean" || e.id.0 == "monitor" {
                        sh.engine.configure(cfg);
                    }
                    if e.id.0 == "monitor" || e.id.0 == "translate" {
                        sh.translator.set_hear_myself_flag(mon_on, same_out_mon, &tr_cfg, &sh.engine);
                    }
                    if e.id.0 == "translate" {
                        sh.translator.apply(&tr_cfg, &sh.engine);
                    }
                    sh.tray_changed.store(true, Ordering::Relaxed);
                    ctx.request_repaint();
                }
                _ => {}
            }));

            let mut app = App {
                shared,
                tab: UiTab::CleanMic,
                inputs: vec![],
                outputs: vec![],
                audio_apps: vec![],
                default_in: None,
                default_out: None,
                last_refresh: Instant::now(),
                meter_in: -90.0,
                meter_out: -90.0,
                meter_translated: -90.0,
                meter_incoming: -90.0,
                autostart: settings::autostart_enabled(),
                autostart_error: None,
                menu_clean,
                menu_translate,
                menu_monitor,
                menu_overlay,
                cpu: CpuMeter::new(),
                status: Status::default(),
                tr_state: TranslatorUiState::default(),
                last_status: Instant::now() - Duration::from_secs(1),
                save_due: None,
                tray_state: None,
                cjk_fonts_loaded: false,
                speaker_names: BTreeMap::new(),
                editing_speaker: None,
            };
            app.refresh_devices();
            Ok(Box::new(app))
        }),
    );
    if let Err(e) = result {
        log::error!("window: {e}");
    }
    shared.settings.lock().unwrap().save();
    shared.translator.shutdown(&shared.engine);
    shared.engine.shutdown();
}
