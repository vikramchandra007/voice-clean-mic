//! 100% Pure-Rust Global Highlight-to-Translate Watcher for Windows.
//!
//! Monitors intentional mouse text selections (drag or double/triple-click) anywhere on Windows
//! via a lightweight low-level mouse hook (`WH_MOUSE_LL`) plus a conflict-free global **`Alt+T`**
//! hotkey (`RegisterHotKey` with `MOD_ALT | MOD_NOREPEAT`), and extracts highlighted text using a
//! 2-stage non-destructive pipeline:
//!
//! 1. **Stage 1 (Zero Clipboard Touch):** Windows UI Automation (`IUIAutomation` COM) queries
//!    `GetFocusedElement()` -> `UIA_TextPatternId` -> `GetSelection()` -> `GetText(2000)`.
//!    Works seamlessly in Chrome, Edge, Discord, VS Code, Notepad, Electron, and Office with zero
//!    clipboard disruption.
//! 2. **Stage 2 (Safe Universal Fallback):** For apps without UIA `TextPattern` (Firefox, Zen
//!    Browser, PDF viewers, games), checks that the clipboard does not hold images or files
//!    (`CF_HDROP` / `CF_DIB` / `CF_BITMAP` / `CF_DIBV5`), snapshots existing `CF_UNICODETEXT`,
//!    synthesizes `Ctrl+C` via `SendInput`, polls `GetClipboardSequenceNumber` up to 80 ms, reads
//!    the selected text, and immediately restores the previous clipboard text.

use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use windows::core::{Interface, BSTR, PWSTR};
use windows::Win32::Foundation::{
    CloseHandle, GlobalFree, HANDLE, HGLOBAL, LPARAM, LRESULT, POINT, RECT, WPARAM,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};
use windows::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, EnumClipboardFormats, GetClipboardData,
    GetClipboardSequenceNumber, IsClipboardFormatAvailable, OpenClipboard, SetClipboardData,
};
use windows::Win32::System::Memory::{
    GlobalAlloc, GlobalLock, GlobalSize, GlobalUnlock, GMEM_MOVEABLE,
};
use windows::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, OpenProcess, QueryFullProcessImageNameW,
    PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::UI::Accessibility::{
    CUIAutomation, IUIAutomation, IUIAutomation6, IUIAutomationElement, IUIAutomationTextPattern,
    UIA_ButtonControlTypeId, UIA_CheckBoxControlTypeId, UIA_ListItemControlTypeId,
    UIA_MenuItemControlTypeId, UIA_RadioButtonControlTypeId, UIA_ScrollBarControlTypeId,
    UIA_SliderControlTypeId, UIA_TabItemControlTypeId, UIA_TextPatternId, UIA_ThumbControlTypeId,
    UIA_TreeItemControlTypeId,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, RegisterHotKey, SendInput, UnregisterHotKey, INPUT, INPUT_0, INPUT_KEYBOARD,
    KEYBDINPUT, KEYBD_EVENT_FLAGS, KEYEVENTF_KEYUP, MOD_ALT, MOD_NOREPEAT, VIRTUAL_KEY,
    VK_CONTROL, VK_LWIN, VK_MENU, VK_RWIN, VK_SHIFT,
};
use windows::Win32::UI::Shell::{
    SHQueryUserNotificationState, QUNS_BUSY, QUNS_RUNNING_D3D_FULL_SCREEN,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, DispatchMessageW, GetAncestor, GetClassNameW, GetForegroundWindow, GetMessageW,
    GetWindowRect, GetWindowThreadProcessId, PeekMessageW, PostThreadMessageW, SetWindowsHookExW,
    TranslateMessage, UnhookWindowsHookEx, WindowFromPoint, GA_ROOT, HC_ACTION, HHOOK, MSG,
    MSLLHOOKSTRUCT, PM_NOREMOVE, WH_MOUSE_LL, WM_HOTKEY, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_QUIT,
};

const HOTKEY_ALT_T_ID: i32 = 0x564F; // 'VO'
const VK_C_CODE: u16 = 0x43;
const VK_T_CODE: u32 = 0x54;

const CF_TEXT: u32 = 1;
const CF_OEMTEXT: u32 = 7;
const CF_UNICODETEXT: u32 = 13;
const CF_LOCALE: u32 = 16;

const MIN_DRAG_PX: i32 = 10;
const MAX_DRAG_DURATION_MS: u64 = 4_000;
const MAX_MULTI_CLICK_MS: u64 = 450;
const MAX_MULTI_CLICK_PX: i32 = 6;
const MIN_NON_WS_CHARS: usize = 2;
const MAX_TRUNCATE_CHARS: usize = 600;
const MAX_HARD_CHARS: usize = 1_200;
const DEDUP_WINDOW_MS: u64 = 2_000;

// ---------------------------------------------------------------------------
// Pure-Rust Testable Gesture, Window-Move Guard, Text Filter & Deduplicator

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RectSnapshot {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionTrigger {
    Drag,
    MultiClick,
    Hotkey,
}

#[derive(Clone, Copy, Debug)]
struct DownSnapshot {
    x: i32,
    y: i32,
    time_ms: u64,
    hwnd: isize,
    rect: Option<RectSnapshot>,
}

#[derive(Clone, Copy, Debug)]
struct ClickSnapshot {
    x: i32,
    y: i32,
    time_ms: u64,
}

/// Pure-Rust mouse gesture classifier with title-bar drag / resize, modifier, and self-window guards.
#[derive(Debug, Default)]
pub struct SelectionGestureTracker {
    down: Option<DownSnapshot>,
    last_click: Option<ClickSnapshot>,
}

impl SelectionGestureTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a `WM_LBUTTONDOWN` snapshot (cursor position, timestamp ms, target window HWND & rect).
    pub fn on_lbutton_down(
        &mut self,
        x: i32,
        y: i32,
        time_ms: u64,
        hwnd: isize,
        rect: Option<RectSnapshot>,
    ) {
        self.down = Some(DownSnapshot {
            x,
            y,
            time_ms,
            hwnd,
            rect,
        });
    }

    /// Evaluate a `WM_LBUTTONUP` against the previous `WM_LBUTTONDOWN` and click history.
    ///
    /// Returns `Some(SelectionTrigger::Drag)` on intentional text-drag gestures (`>= 10 px`, `<= 4s`)
    /// or `Some(SelectionTrigger::MultiClick)` on rapid double/triple-clicks (`<= 450 ms`, `<= 6 px`),
    /// while strictly rejecting clicks inside Voice itself, held Ctrl/Alt/Win modifiers, and
    /// window moves/resizes (title bar or border drags).
    #[allow(clippy::too_many_arguments)]
    pub fn on_lbutton_up(
        &mut self,
        x: i32,
        y: i32,
        time_ms: u64,
        hwnd: isize,
        rect: Option<RectSnapshot>,
        modifiers_held: bool,
        is_own_process: bool,
    ) -> Option<SelectionTrigger> {
        let Some(down) = self.down.take() else {
            return None;
        };

        if is_own_process || modifiers_held {
            self.last_click = None;
            return None;
        }

        // Reject cross-window drags (e.g. dragging files/tabs/images across windows).
        if down.hwnd != 0 && hwnd != 0 && down.hwnd != hwnd {
            self.last_click = None;
            return None;
        }

        // Reject window title-bar moves or edge resizes: if the target window's rect changed
        // between mouse-down and mouse-up, this was a window drag rather than text selection.
        if down.hwnd != 0 && down.hwnd == hwnd {
            if let (Some(r_down), Some(r_up)) = (down.rect, rect) {
                if r_down != r_up {
                    self.last_click = None;
                    return None;
                }
            }
        }

        let dx = (x - down.x).abs();
        let dy = (y - down.y).abs();
        let dur_ms = time_ms.saturating_sub(down.time_ms);

        // Intentional drag selection
        if (dx >= MIN_DRAG_PX || dy >= MIN_DRAG_PX) && dur_ms <= MAX_DRAG_DURATION_MS {
            self.last_click = None;
            return Some(SelectionTrigger::Drag);
        }

        // Rapid double-click or triple-click selection (word / paragraph highlight)
        if dx <= MAX_MULTI_CLICK_PX && dy <= MAX_MULTI_CLICK_PX && dur_ms <= MAX_MULTI_CLICK_MS {
            let is_multi = self.last_click.is_some_and(|prev| {
                time_ms.saturating_sub(prev.time_ms) <= MAX_MULTI_CLICK_MS
                    && (x - prev.x).abs() <= MAX_MULTI_CLICK_PX
                    && (y - prev.y).abs() <= MAX_MULTI_CLICK_PX
            });
            self.last_click = Some(ClickSnapshot { x, y, time_ms });
            if is_multi {
                return Some(SelectionTrigger::MultiClick);
            }
            return None;
        }

        self.last_click = None;
        None
    }
}

/// Returns `true` if `s` looks like a pure URL, email address, or filesystem path.
pub fn is_url_or_path(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return false;
    }
    let low = trimmed.to_ascii_lowercase();
    if low.starts_with("http://")
        || low.starts_with("https://")
        || low.starts_with("ftp://")
        || low.starts_with("file://")
        || low.starts_with("mailto:")
        || low.starts_with("www.")
    {
        return !trimmed.contains(char::is_whitespace);
    }

    // Windows drive path (e.g. C:\Users\... or D:/foo/bar) or UNC path (\\server\share)
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
    {
        return true;
    }
    if trimmed.starts_with("\\\\") {
        return true;
    }

    // Single-token Unix/home path or email address
    if !trimmed.contains(char::is_whitespace) {
        if (trimmed.starts_with('/') || trimmed.starts_with("~/")) && trimmed.len() >= 3 {
            return true;
        }
        if let Some((user, domain)) = trimmed.split_once('@') {
            if !user.is_empty() && domain.contains('.') && !domain.ends_with('.') {
                return true;
            }
        }
    }

    false
}

/// Clean, validate, and cleanly boundary-truncate highlighted text.
///
/// Rejects:
/// - Empty text or fewer than 2 non-whitespace characters
/// - Selections over 1200 characters (avoids accidentally translating entire documents/logs)
/// - Pure numbers, punctuation, or symbols (requires at least 2 alphabetic characters)
/// - Pure URLs, emails, and Windows/Unix file paths
///
/// Cleanly truncates 601..=1200 char selections at a sentence or word boundary (`<= 600` chars).
pub fn clean_and_filter_text(raw: &str) -> Option<String> {
    let normalized = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return None;
    }

    let char_count = normalized.chars().count();
    let non_ws = normalized.chars().filter(|c| !c.is_whitespace()).count();
    if non_ws < MIN_NON_WS_CHARS || char_count > MAX_HARD_CHARS {
        return None;
    }

    if is_url_or_path(&normalized) {
        return None;
    }

    let alpha_count = normalized.chars().filter(|c| c.is_alphabetic()).count();
    if alpha_count < 2 {
        return None;
    }

    if char_count <= MAX_TRUNCATE_CHARS {
        return Some(normalized);
    }

    // Truncate cleanly at sentence or word boundary within <= MAX_TRUNCATE_CHARS chars
    let prefix: String = normalized.chars().take(MAX_TRUNCATE_CHARS).collect();
    let min_keep_chars = MAX_TRUNCATE_CHARS / 2;

    // 1. Prefer sentence ending punctuation in the back half of the 600-char window
    let mut best_sentence_end: Option<usize> = None;
    for (i, (byte_idx, ch)) in prefix.char_indices().enumerate() {
        if i < min_keep_chars {
            continue;
        }
        let end_byte = byte_idx + ch.len_utf8();
        if matches!(ch, '。' | '！' | '？') {
            best_sentence_end = Some(end_byte);
        } else if matches!(ch, '.' | '!' | '?') {
            let next_is_boundary = prefix[end_byte..]
                .chars()
                .next()
                .is_none_or(char::is_whitespace);
            if next_is_boundary {
                best_sentence_end = Some(end_byte);
            }
        }
    }
    if let Some(end_b) = best_sentence_end {
        let s = prefix[..end_b].trim();
        if !s.is_empty() {
            return Some(s.to_string());
        }
    }

    // 2. Otherwise fall back to the last word boundary in the back half
    if let Some(ws_idx) = prefix.rfind(char::is_whitespace) {
        if prefix[..ws_idx].chars().count() >= min_keep_chars {
            let s = prefix[..ws_idx].trim();
            if !s.is_empty() {
                return Some(s.to_string());
            }
        }
    }

    // 3. No spaces (e.g. CJK/Thai continuous text): clean char boundary at MAX_TRUNCATE_CHARS
    Some(prefix.trim().to_string())
}

/// Suppresses duplicate captures of identical text within `2.0 s` (except explicit `Alt+T` hotkey).
#[derive(Debug, Default)]
pub struct SelectionDeduplicator {
    last_text: Option<String>,
    last_ms: u64,
}

impl SelectionDeduplicator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn accept(&mut self, text: &str, now_ms: u64, trigger: SelectionTrigger) -> bool {
        if trigger != SelectionTrigger::Hotkey {
            if let Some(prev) = self.last_text.as_deref() {
                if prev == text && now_ms.saturating_sub(self.last_ms) < DEDUP_WINDOW_MS {
                    return false;
                }
            }
        }
        self.last_text = Some(text.to_string());
        self.last_ms = now_ms;
        true
    }
}

// ---------------------------------------------------------------------------
// Win32 Global Hook + Hotkey + 2-Stage Non-Destructive Selection Extractor

#[derive(Clone, Copy, Debug)]
struct CaptureRequest {
    trigger: SelectionTrigger,
}

struct HookContext {
    tracker: SelectionGestureTracker,
    tx: mpsc::Sender<CaptureRequest>,
    own_pid: u32,
}

static HOOK_CTX: Mutex<Option<HookContext>> = Mutex::new(None);

#[inline]
unsafe fn is_key_down(vk: VIRTUAL_KEY) -> bool {
    (GetAsyncKeyState(vk.0 as i32) as u16 & 0x8000) != 0
}

/// Returns `true` if the foreground executable or Win32 window class must NEVER receive a
/// synthetic Stage-2 `Ctrl+C` (terminals where Ctrl+C sends `SIGINT` and kills running commands,
/// Explorer, and creative canvas / streaming apps).
pub fn is_stage2_blocked_target(exe_name: &str, class_name: &str) -> bool {
    let exe = exe_name
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(exe_name)
        .trim()
        .to_ascii_lowercase();
    if matches!(
        exe.as_str(),
        "windowsterminal.exe"
            | "wt.exe"
            | "cmd.exe"
            | "conhost.exe"
            | "openconsole.exe"
            | "powershell.exe"
            | "pwsh.exe"
            | "mintty.exe"
            | "alacritty.exe"
            | "wezterm-gui.exe"
            | "kitty.exe"
            | "putty.exe"
            | "tabby.exe"
            | "hyper.exe"
            | "cmder.exe"
            | "conemu.exe"
            | "conemu64.exe"
            | "explorer.exe"
            | "mspaint.exe"
            | "blender.exe"
            | "photoshop.exe"
            | "figma.exe"
            | "gimp-2.10.exe"
            | "krita.exe"
            | "premiere.exe"
            | "afterfx.exe"
            | "obs64.exe"
    ) {
        return true;
    }
    let cls = class_name.trim().to_ascii_lowercase();
    matches!(
        cls.as_str(),
        "consolewindowclass"
            | "cascadia_hosting_window_class"
            | "mintty"
            | "putty"
            | "virtualconsoleclass"
    )
}

unsafe fn modifiers_currently_held() -> bool {
    is_key_down(VK_CONTROL)
        || is_key_down(VK_SHIFT)
        || is_key_down(VK_MENU)
        || is_key_down(VK_LWIN)
        || is_key_down(VK_RWIN)
}

unsafe fn foreground_allows_stage2(uia: Option<&IUIAutomation>) -> bool {
    // 1. Never synthesize Ctrl+C in fullscreen 3D games or presentation mode.
    if let Ok(state) = SHQueryUserNotificationState() {
        if state == QUNS_RUNNING_D3D_FULL_SCREEN || state == QUNS_BUSY {
            return false;
        }
    }

    // 2. Check foreground window class & process executable against terminal/canvas denylist.
    let fg = GetForegroundWindow();
    if fg.0.is_null() {
        return false;
    }
    let mut cls_buf = [0u16; 128];
    let cls_len = GetClassNameW(fg, &mut cls_buf) as usize;
    let cls_name = String::from_utf16_lossy(&cls_buf[..cls_len.min(cls_buf.len())]);

    let mut pid = 0u32;
    let _ = GetWindowThreadProcessId(fg, Some(&mut pid));
    if pid == 0 || pid == GetCurrentProcessId() {
        return false;
    }
    let mut exe_name = String::new();
    if let Ok(proc_handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
        let mut path_buf = [0u16; 512];
        let mut path_len = path_buf.len() as u32;
        if QueryFullProcessImageNameW(
            proc_handle,
            PROCESS_NAME_WIN32,
            PWSTR(path_buf.as_mut_ptr()),
            &mut path_len,
        )
        .is_ok()
        {
            exe_name =
                String::from_utf16_lossy(&path_buf[..(path_len as usize).min(path_buf.len())]);
        }
        let _ = CloseHandle(proc_handle);
    }
    if is_stage2_blocked_target(&exe_name, &cls_name) {
        return false;
    }

    // 3. Block Stage 2 on non-text UI controls (sliders, scrollbars, buttons, tabs, lists).
    if let Some(u) = uia {
        if let Ok(elem) = u.GetFocusedElement() {
            if let Ok(ctrl) = elem.CurrentControlType() {
                let blocked_ctrls = [
                    UIA_SliderControlTypeId,
                    UIA_ScrollBarControlTypeId,
                    UIA_ThumbControlTypeId,
                    UIA_ButtonControlTypeId,
                    UIA_TabItemControlTypeId,
                    UIA_ListItemControlTypeId,
                    UIA_TreeItemControlTypeId,
                    UIA_MenuItemControlTypeId,
                    UIA_CheckBoxControlTypeId,
                    UIA_RadioButtonControlTypeId,
                ];
                if blocked_ctrls.contains(&ctrl) {
                    return false;
                }
            }
        }
    }

    true
}

unsafe fn root_window_and_rect_at(pt: POINT) -> (isize, Option<RectSnapshot>, bool) {
    let raw_hwnd = WindowFromPoint(pt);
    let root = if raw_hwnd.0.is_null() {
        GetForegroundWindow()
    } else {
        let anc = GetAncestor(raw_hwnd, GA_ROOT);
        if anc.0.is_null() {
            raw_hwnd
        } else {
            anc
        }
    };
    if root.0.is_null() {
        return (0, None, false);
    }
    let mut rc = RECT::default();
    let rect = if GetWindowRect(root, &mut rc).is_ok() {
        Some(RectSnapshot {
            left: rc.left,
            top: rc.top,
            right: rc.right,
            bottom: rc.bottom,
        })
    } else {
        None
    };
    let mut pid = 0u32;
    let _ = GetWindowThreadProcessId(root, Some(&mut pid));
    let own_pid = GetCurrentProcessId();
    let mut fg_pid = 0u32;
    let fg = GetForegroundWindow();
    if !fg.0.is_null() {
        let _ = GetWindowThreadProcessId(fg, Some(&mut fg_pid));
    }
    let is_own = pid == own_pid || fg_pid == own_pid;
    (root.0 as isize, rect, is_own)
}

unsafe fn is_foreground_own_process() -> bool {
    let fg = GetForegroundWindow();
    if fg.0.is_null() {
        return false;
    }
    let mut pid = 0u32;
    let _ = GetWindowThreadProcessId(fg, Some(&mut pid));
    pid == GetCurrentProcessId()
}

/// Ultra-fast, zero-blocking `WH_MOUSE_LL` callback (< 5 microseconds; never calls COM or SendInput!).
unsafe extern "system" fn mouse_hook_proc(ncode: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if ncode == HC_ACTION as i32 {
        let msg = wparam.0 as u32;
        if msg == WM_LBUTTONDOWN || msg == WM_LBUTTONUP {
            let info = &*(lparam.0 as *const MSLLHOOKSTRUCT);
            let pt = info.pt;
            let t_ms = info.time as u64;
            let (hwnd, rect, is_own) = root_window_and_rect_at(pt);
            if let Ok(mut guard) = HOOK_CTX.try_lock() {
                if let Some(ctx) = guard.as_mut() {
                    if msg == WM_LBUTTONDOWN {
                        ctx.tracker.on_lbutton_down(pt.x, pt.y, t_ms, hwnd, rect);
                    } else {
                        let mods = modifiers_currently_held();
                        let fg_own = is_own || {
                            let fg = GetForegroundWindow();
                            let mut pid = 0u32;
                            if !fg.0.is_null() {
                                let _ = GetWindowThreadProcessId(fg, Some(&mut pid));
                            }
                            pid == ctx.own_pid
                        };
                        if let Some(trigger) = ctx
                            .tracker
                            .on_lbutton_up(pt.x, pt.y, t_ms, hwnd, rect, mods, fg_own)
                        {
                            let _ = ctx.tx.send(CaptureRequest { trigger });
                        }
                    }
                }
            }
        }
    }
    CallNextHookEx(None, ncode, wparam, lparam)
}

/// RAII MTA COM guard for the extractor worker thread (prevents STA message-pump deadlocks).
struct MtaComGuard(bool);
impl MtaComGuard {
    fn enter() -> Self {
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        Self(hr.is_ok())
    }
}
impl Drop for MtaComGuard {
    fn drop(&mut self) {
        if self.0 {
            unsafe { CoUninitialize() };
        }
    }
}

/// Stage 1 (Zero Clipboard Touch): query Windows UI Automation `TextPattern::GetSelection`.
fn try_extract_uia(uia: &IUIAutomation) -> Option<String> {
    unsafe {
        let elem = uia.GetFocusedElement().ok()?;
        if let Some(text) = read_uia_element_selection(&elem) {
            return Some(text);
        }
        // Some Chromium/Electron controls expose TextPattern on an immediate parent container.
        if let Ok(walker) = uia.ControlViewWalker() {
            let mut cur = elem;
            for _ in 0..2 {
                let Ok(parent) = walker.GetParentElement(&cur) else {
                    break;
                };
                if let Some(text) = read_uia_element_selection(&parent) {
                    return Some(text);
                }
                cur = parent;
            }
        }
        None
    }
}

unsafe fn read_uia_element_selection(elem: &IUIAutomationElement) -> Option<String> {
    let pattern: IUIAutomationTextPattern = elem.GetCurrentPatternAs(UIA_TextPatternId).ok()?;
    let ranges = pattern.GetSelection().ok()?;
    let len = ranges.Length().ok()?;
    if len <= 0 {
        return None;
    }
    let range = ranges.GetElement(0).ok()?;
    let bstr: BSTR = range.GetText(2000).ok()?;
    let s = bstr.to_string();
    if s.trim().is_empty() {
        None
    } else {
        Some(s)
    }
}

struct ClipboardGuard;
impl ClipboardGuard {
    fn open_with_retry() -> Option<Self> {
        for _ in 0..12 {
            if unsafe { OpenClipboard(None) }.is_ok() {
                return Some(Self);
            }
            thread::sleep(Duration::from_millis(10));
        }
        None
    }
}
impl Drop for ClipboardGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseClipboard();
        }
    }
}

/// Strict clipboard safety allowlist: returns `true` ONLY when the clipboard is empty or holds
/// exclusively standard plain-text formats (`CF_TEXT`, `CF_OEMTEXT`, `CF_UNICODETEXT`, `CF_LOCALE`).
///
/// Any image, file drop, rich HTML/RTF, custom app payload, or password-manager privacy marker
/// (`ExcludeClipboardContentFromMonitorProcessing` / `CanIncludeInClipboardHistory`) returns `false`
/// so Stage 2 NEVER clobbers rich data or leaks passwords into Windows `Win+V` clipboard history!
unsafe fn clipboard_is_plain_text_only_locked() -> bool {
    let mut fmt = EnumClipboardFormats(0);
    while fmt != 0 {
        if !matches!(fmt, CF_TEXT | CF_OEMTEXT | CF_UNICODETEXT | CF_LOCALE) {
            return false;
        }
        fmt = EnumClipboardFormats(fmt);
    }
    true
}

unsafe fn read_clipboard_utf16_locked() -> Option<Vec<u16>> {
    if IsClipboardFormatAvailable(CF_UNICODETEXT).is_err() {
        return None;
    }
    let handle = GetClipboardData(CF_UNICODETEXT).ok()?;
    if handle.0.is_null() {
        return None;
    }
    let hglobal = HGLOBAL(handle.0);
    let ptr = GlobalLock(hglobal) as *const u16;
    if ptr.is_null() {
        return None;
    }
    let byte_len = GlobalSize(hglobal);
    let max_u16 = byte_len / 2;
    let mut len = 0usize;
    while len < max_u16 && *ptr.add(len) != 0 {
        len += 1;
    }
    let mut wide = Vec::with_capacity(len + 1);
    wide.extend_from_slice(std::slice::from_raw_parts(ptr, len));
    wide.push(0);
    let _ = GlobalUnlock(hglobal);
    Some(wide)
}

unsafe fn write_clipboard_utf16_locked(wide_nul: &[u16]) {
    if EmptyClipboard().is_err() {
        return;
    }
    let bytes = wide_nul.len() * std::mem::size_of::<u16>();
    let Ok(hmem) = GlobalAlloc(GMEM_MOVEABLE, bytes) else {
        return;
    };
    let dst = GlobalLock(hmem) as *mut u16;
    if dst.is_null() {
        let _ = GlobalFree(Some(hmem));
        return;
    }
    ptr::copy_nonoverlapping(wide_nul.as_ptr(), dst, wide_nul.len());
    let _ = GlobalUnlock(hmem);
    if SetClipboardData(CF_UNICODETEXT, Some(HANDLE(hmem.0))).is_err() {
        let _ = GlobalFree(Some(hmem));
    }
}

fn send_ctrl_c() {
    let make_key = |vk: u16, up: bool| INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: VIRTUAL_KEY(vk),
                wScan: 0,
                dwFlags: if up {
                    KEYEVENTF_KEYUP
                } else {
                    KEYBD_EVENT_FLAGS(0)
                },
                time: 0,
                dwExtraInfo: 0,
            },
        },
    };
    let inputs = [
        make_key(VK_CONTROL.0, false),
        make_key(VK_C_CODE, false),
        make_key(VK_C_CODE, true),
        make_key(VK_CONTROL.0, true),
    ];
    unsafe {
        let _ = SendInput(&inputs, std::mem::size_of::<INPUT>() as i32);
    }
}

/// Stage 2 (Universal Non-Destructive Fallback): safely copies via `Ctrl+C` and restores
/// previous `CF_UNICODETEXT`, while NEVER firing in terminals/games/canvas apps and NEVER touching
/// non-plain-text or password-manager-marked clipboards.
fn try_extract_clipboard_fallback(
    stop: &AtomicBool,
    trigger: SelectionTrigger,
    uia: Option<&IUIAutomation>,
) -> Option<String> {
    unsafe {
        // For Alt+T hotkey, wait briefly for user to release Alt so we never synthesize Ctrl+Alt+C.
        if trigger == SelectionTrigger::Hotkey {
            for _ in 0..24 {
                if stop.load(Ordering::Acquire) {
                    return None;
                }
                if !modifiers_currently_held() {
                    break;
                }
                thread::sleep(Duration::from_millis(15));
            }
        }
        if stop.load(Ordering::Acquire)
            || modifiers_currently_held()
            || is_foreground_own_process()
            || !foreground_allows_stage2(uia)
        {
            return None;
        }

        // Strict allowlist check: abort immediately if clipboard contains ANY non-plain-text format
        // (images, files, HTML/RTF, custom app objects, or password-manager privacy markers).
        let saved_prev_text: Option<Vec<u16>> = {
            let _guard = ClipboardGuard::open_with_retry()?;
            if !clipboard_is_plain_text_only_locked() {
                return None;
            }
            read_clipboard_utf16_locked()
        };

        let seq_before = GetClipboardSequenceNumber();
        send_ctrl_c();

        // Poll up to 160 ms (16 x 10 ms) for target app to publish new clipboard content
        let mut changed = false;
        for _ in 0..16 {
            if stop.load(Ordering::Acquire) {
                break;
            }
            thread::sleep(Duration::from_millis(10));
            if GetClipboardSequenceNumber() != seq_before {
                changed = true;
                break;
            }
        }
        if !changed {
            return None;
        }

        let captured = {
            let Some(_guard) = ClipboardGuard::open_with_retry() else {
                log::warn!("selection Stage 2 could not reopen clipboard to restore prior text");
                return None;
            };
            let new_wide = read_clipboard_utf16_locked();
            // Immediately restore previous clipboard state!
            match saved_prev_text.as_deref() {
                Some(prev) => write_clipboard_utf16_locked(prev),
                None => {
                    let _ = EmptyClipboard();
                }
            }
            new_wide.map(|w| {
                let slice = w.strip_suffix(&[0]).unwrap_or(&w);
                String::from_utf16_lossy(slice)
            })
        };

        captured.filter(|s| !s.trim().is_empty())
    }
}

/// Active global Windows selection watcher (owns the mouse-hook/hotkey thread and UIA extractor thread).
///
/// Dropping or calling [`SelectionWatcher::stop`] cleanly unhooks `WH_MOUSE_LL`, unregisters `Alt+T`,
/// and joins both background threads with zero resource leaks.
pub struct SelectionWatcher {
    stop: Arc<AtomicBool>,
    hook_tid: Arc<AtomicU32>,
    hook_thread: Option<JoinHandle<()>>,
    extract_thread: Option<JoinHandle<()>>,
}

impl SelectionWatcher {
    /// Start monitoring global mouse highlights and `Alt+T` across Windows.
    /// Valid, filtered selections are delivered to `on_selected`.
    pub fn start<F>(on_selected: F) -> Self
    where
        F: Fn(String) + Send + 'static,
    {
        let stop = Arc::new(AtomicBool::new(false));
        let hook_tid = Arc::new(AtomicU32::new(0));
        let (req_tx, req_rx) = mpsc::channel::<CaptureRequest>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<u32>(1);

        // Thread 2: COM MTA + Bounded UI Automation / Safe Clipboard Extractor
        let extract_stop = Arc::clone(&stop);
        let extract_thread = thread::Builder::new()
            .name("selection-extract".into())
            .spawn(move || {
                let _com = MtaComGuard::enter();
                let uia: Option<IUIAutomation> = unsafe {
                    let inst: Option<IUIAutomation> =
                        CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok();
                    if let Some(ref u) = inst {
                        if let Ok(u6) = u.cast::<IUIAutomation6>() {
                            let _ = u6.SetConnectionTimeout(200);
                            let _ = u6.SetTransactionTimeout(500);
                        }
                    }
                    inst
                };
                let mut dedup = SelectionDeduplicator::new();
                let epoch = Instant::now();

                while !extract_stop.load(Ordering::Acquire) {
                    let Ok(mut req) = req_rx.recv() else {
                        break;
                    };
                    // Coalesce burst events (e.g. double-click -> triple-click) to the newest request.
                    while let Ok(newer) = req_rx.try_recv() {
                        req = newer;
                    }
                    if extract_stop.load(Ordering::Acquire) {
                        break;
                    }

                    // Let target app finish committing its selection before reading.
                    let settle_ms = if req.trigger == SelectionTrigger::Hotkey {
                        35
                    } else {
                        70
                    };
                    thread::sleep(Duration::from_millis(settle_ms));

                    if extract_stop.load(Ordering::Acquire) {
                        break;
                    }
                    if unsafe { is_foreground_own_process() } {
                        continue;
                    }

                    // Stage 1: Zero clipboard touch via Windows UI Automation
                    let mut raw = uia.as_ref().and_then(try_extract_uia);

                    // Stage 2: Safe non-destructive clipboard fallback
                    if raw.is_none() {
                        raw = try_extract_clipboard_fallback(
                            &extract_stop,
                            req.trigger,
                            uia.as_ref(),
                        );
                    }

                    if let Some(text) = raw.as_deref().and_then(clean_and_filter_text) {
                        let now_ms = epoch.elapsed().as_millis() as u64;
                        if dedup.accept(&text, now_ms, req.trigger) {
                            on_selected(text);
                        }
                    }
                }
            })
            .expect("spawn selection-extract thread");

        // Thread 1: Ultra-lightweight WH_MOUSE_LL + Alt+T HotKey message pump
        let hook_stop = Arc::clone(&stop);
        let hook_tid_shared = Arc::clone(&hook_tid);
        let hook_thread = thread::Builder::new()
            .name("selection-hook".into())
            .spawn(move || {
                let tid = unsafe { GetCurrentThreadId() };
                hook_tid_shared.store(tid, Ordering::Release);

                // Force Windows message queue creation BEFORE signaling ready so WM_QUIT never races.
                let mut init_msg = MSG::default();
                unsafe {
                    let _ = PeekMessageW(&mut init_msg, None, 0, 0, PM_NOREMOVE);
                }

                let own_pid = unsafe { GetCurrentProcessId() };
                {
                    let mut g = HOOK_CTX.lock().unwrap();
                    *g = Some(HookContext {
                        tracker: SelectionGestureTracker::new(),
                        tx: req_tx.clone(),
                        own_pid,
                    });
                }

                let hook: Option<HHOOK> = unsafe {
                    match SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_hook_proc), None, 0) {
                        Ok(h) => Some(h),
                        Err(e) => {
                            log::warn!("selection WH_MOUSE_LL hook unavailable: {e}");
                            None
                        }
                    }
                };
                let hotkey_ok = unsafe {
                    match RegisterHotKey(None, HOTKEY_ALT_T_ID, MOD_ALT | MOD_NOREPEAT, VK_T_CODE) {
                        Ok(()) => true,
                        Err(e) => {
                            log::warn!("selection Alt+T hotkey registration skipped: {e}");
                            false
                        }
                    }
                };

                let _ = ready_tx.send(tid);
                log::info!(
                    "Global highlight-to-translate watcher active (mouse hook: {}, Alt+T hotkey: {})",
                    hook.is_some(),
                    hotkey_ok
                );

                let mut msg = MSG::default();
                while !hook_stop.load(Ordering::Acquire) {
                    let ret = unsafe { GetMessageW(&mut msg, None, 0, 0) };
                    if ret.0 <= 0 {
                        break;
                    }
                    if msg.message == WM_HOTKEY && msg.wParam.0 as i32 == HOTKEY_ALT_T_ID {
                        if !unsafe { is_foreground_own_process() } {
                            let _ = req_tx.send(CaptureRequest {
                                trigger: SelectionTrigger::Hotkey,
                            });
                        }
                    } else {
                        unsafe {
                            let _ = TranslateMessage(&msg);
                            DispatchMessageW(&msg);
                        }
                    }
                }

                // Cleanly release Win32 resources before exiting thread (zero leaks!)
                if let Some(h) = hook {
                    unsafe {
                        let _ = UnhookWindowsHookEx(h);
                    }
                }
                if hotkey_ok {
                    unsafe {
                        let _ = UnregisterHotKey(None, HOTKEY_ALT_T_ID);
                    }
                }
                {
                    let mut g = HOOK_CTX.lock().unwrap();
                    *g = None;
                }
                drop(req_tx);
            })
            .expect("spawn selection-hook thread");

        let _ = ready_rx.recv_timeout(Duration::from_secs(2));

        Self {
            stop,
            hook_tid,
            hook_thread: Some(hook_thread),
            extract_thread: Some(extract_thread),
        }
    }

    /// Cleanly unhook mouse hook, unregister `Alt+T`, and join both threads.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let tid = self.hook_tid.load(Ordering::Acquire);
        if tid != 0 {
            unsafe {
                let _ = PostThreadMessageW(tid, WM_QUIT, WPARAM(0), LPARAM(0));
            }
        }
        if let Some(h) = self.hook_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.extract_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for SelectionWatcher {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gesture_tracker_detects_drag_and_multi_click_and_rejects_guards() {
        let mut tr = SelectionGestureTracker::new();
        let win_rect = Some(RectSnapshot {
            left: 100,
            top: 100,
            right: 900,
            bottom: 700,
        });

        // 1. Intentional horizontal drag (>= 10 px, <= 4000 ms) -> Drag
        tr.on_lbutton_down(200, 300, 1000, 42, win_rect);
        assert_eq!(
            tr.on_lbutton_up(280, 302, 1350, 42, win_rect, false, false),
            Some(SelectionTrigger::Drag)
        );

        // 2. Single click (no drag, no prior click) -> None
        tr.on_lbutton_down(400, 400, 2000, 42, win_rect);
        assert_eq!(
            tr.on_lbutton_up(402, 401, 2060, 42, win_rect, false, false),
            None
        );

        // 3. Rapid double-click (<= 450 ms, <= 6 px) -> MultiClick
        tr.on_lbutton_down(401, 400, 2220, 42, win_rect);
        assert_eq!(
            tr.on_lbutton_up(402, 401, 2280, 42, win_rect, false, false),
            Some(SelectionTrigger::MultiClick)
        );

        // 4. Rapid triple-click right after double-click -> MultiClick (selects whole paragraph!)
        tr.on_lbutton_down(401, 400, 2450, 42, win_rect);
        assert_eq!(
            tr.on_lbutton_up(402, 401, 2500, 42, win_rect, false, false),
            Some(SelectionTrigger::MultiClick)
        );

        // 5. Own Voice.exe window -> NEVER triggers!
        tr.on_lbutton_down(200, 300, 4000, 99, win_rect);
        assert_eq!(
            tr.on_lbutton_up(350, 300, 4300, 99, win_rect, false, true),
            None
        );

        // 6. Modifiers held (Ctrl / Alt / Win) -> NEVER triggers!
        tr.on_lbutton_down(200, 300, 5000, 42, win_rect);
        assert_eq!(
            tr.on_lbutton_up(350, 300, 5300, 42, win_rect, true, false),
            None
        );

        // 7. Window moved/resized between down & up (title-bar drag / border resize) -> NEVER triggers!
        let moved_rect = Some(RectSnapshot {
            left: 160,
            top: 120,
            right: 960,
            bottom: 720,
        });
        tr.on_lbutton_down(200, 110, 6000, 42, win_rect);
        assert_eq!(
            tr.on_lbutton_up(260, 130, 6300, 42, moved_rect, false, false),
            None
        );

        // 8. Very long drag (> 4000 ms) -> rejected
        tr.on_lbutton_down(200, 300, 7000, 42, win_rect);
        assert_eq!(
            tr.on_lbutton_up(320, 300, 12_500, 42, win_rect, false, false),
            None
        );

        // 9. Cross-window drag (down in hwnd 42, up in hwnd 77) -> rejected
        tr.on_lbutton_down(200, 300, 13_000, 42, win_rect);
        assert_eq!(
            tr.on_lbutton_up(320, 300, 13_250, 77, win_rect, false, false),
            None
        );
    }

    #[test]
    fn stage2_denylist_blocks_terminals_and_canvas_apps() {
        assert!(is_stage2_blocked_target(r"C:\Program Files\WindowsApps\WindowsTerminal.exe", ""));
        assert!(is_stage2_blocked_target("wt.exe", "CASCADIA_HOSTING_WINDOW_CLASS"));
        assert!(is_stage2_blocked_target("powershell.exe", "ConsoleWindowClass"));
        assert!(is_stage2_blocked_target("cmd.exe", ""));
        assert!(is_stage2_blocked_target("alacritty.exe", ""));
        assert!(is_stage2_blocked_target("explorer.exe", "CabinetWClass"));
        assert!(is_stage2_blocked_target("blender.exe", "GHOST_WindowClass"));
        assert!(is_stage2_blocked_target("unknown.exe", "ConsoleWindowClass"));

        // Normal browsers, chat apps, PDF readers, and editors remain allowed
        assert!(!is_stage2_blocked_target(r"C:\Program Files\Mozilla Firefox\firefox.exe", "MozillaWindowClass"));
        assert!(!is_stage2_blocked_target("chrome.exe", "Chrome_WidgetWin_1"));
        assert!(!is_stage2_blocked_target("Discord.exe", "Chrome_WidgetWin_1"));
        assert!(!is_stage2_blocked_target("zen.exe", "MozillaWindowClass"));
    }

    #[test]
    fn text_filter_rejects_noise_urls_paths_and_truncates_cleanly() {
        // Rejected noise
        assert_eq!(clean_and_filter_text(""), None);
        assert_eq!(clean_and_filter_text("   \t\n  "), None);
        assert_eq!(clean_and_filter_text("a"), None);
        assert_eq!(clean_and_filter_text("123456"), None);
        assert_eq!(clean_and_filter_text("... --- !!!"), None);
        assert_eq!(clean_and_filter_text("v2"), None);
        assert_eq!(clean_and_filter_text("https://github.com/rust-lang/rust"), None);
        assert_eq!(clean_and_filter_text("http://localhost:8080/test"), None);
        assert_eq!(clean_and_filter_text("www.example.com/docs"), None);
        assert_eq!(clean_and_filter_text(r"C:\Users\alice\Desktop\file.txt"), None);
        assert_eq!(clean_and_filter_text(r"\\fileserver\share\doc.pdf"), None);
        assert_eq!(clean_and_filter_text("/usr/local/bin/voice"), None);
        assert_eq!(clean_and_filter_text("alice@example.com"), None);

        // Over 1200 chars -> rejected
        let huge = "Hello world ".repeat(120); // 1440 chars
        assert_eq!(clean_and_filter_text(&huge), None);

        // Valid multilingual text preserved and whitespace normalized
        assert_eq!(
            clean_and_filter_text("  Bonjour   mon\tami!\n "),
            Some("Bonjour mon ami!".to_string())
        );
        assert_eq!(clean_and_filter_text("你好"), Some("你好".to_string()));
        assert_eq!(clean_and_filter_text("สวัสดี"), Some("สวัสดี".to_string()));

        // 601..=1200 chars -> cleanly truncated at sentence boundary <= 600 chars
        let sentence = "This is a clear test sentence for highlighting. "; // 48 chars
        let medium = sentence.repeat(16); // 768 chars
        let truncated = clean_and_filter_text(&medium).expect("768-char text must truncate cleanly");
        assert!(truncated.chars().count() <= MAX_TRUNCATE_CHARS);
        assert!(
            truncated.ends_with('.'),
            "expected sentence-boundary truncation, got: {truncated:?}"
        );
    }

    #[test]
    fn deduplicator_blocks_rapid_repeats_but_allows_expiry_and_hotkey() {
        let mut dedup = SelectionDeduplicator::new();
        assert!(dedup.accept("Bonjour mon ami", 1_000, SelectionTrigger::Drag));
        assert!(
            !dedup.accept("Bonjour mon ami", 2_500, SelectionTrigger::Drag),
            "identical drag within 2.0s must be deduplicated"
        );
        assert!(
            dedup.accept("Bonjour mon ami", 2_600, SelectionTrigger::Hotkey),
            "explicit Alt+T hotkey must bypass dedup"
        );
        assert!(
            dedup.accept("Bonjour mon ami", 4_700, SelectionTrigger::Drag),
            "identical drag after >= 2.0s must be accepted again"
        );
        assert!(
            dedup.accept("Danke schon", 4_800, SelectionTrigger::MultiClick),
            "different text must be accepted immediately"
        );
    }
}
