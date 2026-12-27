//! ITfTextInputProcessor(Ex) — main TSF entry point.
//!
//! Implements the interfaces that together give us romaji → hiragana input:
//!   * `ITfTextInputProcessor(Ex)` — activation lifecycle
//!   * `ITfKeyEventSink` — key event dispatch (see `key_event_sink.rs`)
//!   * `ITfCompositionSink` — reentrant-safe composition termination
//!     (see `composition_sink.rs`)
//!
//! Every entry point runs its body through `guarded` (`crate::guard`): a
//! panic stops there and the composition is dropped, never the host app.
//!
//! `config.toml` is read at activation and again when an input starts (or
//! the focus moves) after it changed (`maybe_reload`), so a change saved in
//! the settings GUI applies from the next input.
//!
//! Shape copied from karukan-tsf (MIT/Apache-2.0).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant, SystemTime};

use windows::core::*;
use windows::Win32::Foundation::{E_FAIL, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::UI::TextServices::*;
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::globals::{
    dll_dir, GUID_PRESERVED_KEY_OFF, GUID_PRESERVED_KEY_ON, GUID_PRESERVED_KEY_ONOFF,
    WM_APP_CANDIDATE_CLICK, WM_APP_CANDIDATE_PIN, WM_APP_CONVERT_DONE, WM_APP_FIELD, WM_APP_TOGGLE,
};
use crate::keymap::{OnOff, OnOffKeys, TranslateKeys};
use crate::tsf::mode::{self, ModeItem, ModeState};
use crate::tsf::mode_popup::ModePopup;
use crate::tsf::paste::TIMER_PASTE;
use crate::ui::gdi_window::GdiCandidateUi;
use setsuna_core::child_daemon;
use setsuna_core::config::{AppCfg, Config};
use setsuna_core::engine_bridge::{Action, EngineBridge};
use setsuna_core::engine_client::{EngineClient, Notify};
use setsuna_core::rewrite_client::{self, RewriteClient};

#[implement(
    ITfTextInputProcessorEx,
    ITfTextInputProcessor,
    ITfKeyEventSink,
    ITfCompositionSink,
    ITfDisplayAttributeProvider,
    ITfThreadMgrEventSink,
    ITfCompartmentEventSink
)]
pub struct SetsunaTextService {
    pub(crate) inner: RefCell<Inner>,
}

pub(crate) struct Inner {
    pub(crate) thread_mgr: Option<ITfThreadMgr>,
    pub(crate) client_id: u32,
    pub(crate) activate_flags: u32,
    pub(crate) keystroke_advised: bool,
    /// `ITfSource` cookie of our `ITfThreadMgrEventSink` (focus changes).
    pub(crate) thread_mgr_sink_cookie: Option<u32>,
    pub(crate) engine: EngineBridge,
    pub(crate) composition: Option<ITfComposition>,
    pub(crate) preedit_attrs: bool,
    /// IME ON = romaji→hiragana conversion active; OFF = pass-through so the
    /// user can type English (including capital letters). Toggled by the
    /// on / off keys (`[frontend] toggle_keys`: Hankaku/Zenkaku, Alt+`) or
    /// the taskbar's mode item, through the on / off compartment
    /// (`open_close`).
    pub(crate) enabled: bool,
    /// The thread's on / off compartment and our sink's cookie on it.
    pub(crate) open_close: Option<(ITfCompartment, u32)>,
    /// The thread's conversion-mode compartment (`GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION`)
    /// and our sink's cookie on it.
    pub(crate) conversion_mode: Option<(ITfCompartment, u32)>,
    /// The taskbar's mode item (あ / A) and what it shows.
    pub(crate) mode: Option<(Rc<ModeState>, ITfLangBarItemButton)>,
    /// The notice shown by the caret when the mode changes.
    pub(crate) mode_popup: Option<ModePopup>,
    /// The IME was turned off because the field that took the focus starts
    /// so (a URL, a number: `key_event_sink::Field`), and the user has not
    /// turned it on or off since: a text field turns it on again.
    pub(crate) auto_off: bool,
    /// The context (its pointer) whose field was checked last (the one with
    /// the focus), and the one the user last turned the IME on or off in:
    /// a field the user switched in keeps that state when it takes the
    /// focus again.
    pub(crate) focused: usize,
    pub(crate) switched_in: usize,
    /// The next on / off change is the IME's own (a field's start state):
    /// no notice by the caret for it.
    pub(crate) quiet_mode_change: bool,
    /// Atom registered via ITfCategoryMgr for the input (dotted-underline)
    /// display attribute. 0 until ActivateEx succeeds.
    pub(crate) atom_input: u32,
    /// Atom for the converted (solid-underline) display attribute.
    pub(crate) atom_converted: u32,
    pub(crate) atom_uncertain: u32,
    /// The last preedit string we actually wrote to the composition range.
    /// Consulted before every `UpdatePreedit` so a SetText that would be
    /// a no-op (new text == last text) can be skipped — some TSF hosts
    /// repaint the composition on every SetText even when the content is
    /// identical, which shows up as visible flicker.
    pub(crate) last_preedit: String,
    pub(crate) late: Option<(ITfContext, Vec<Action>)>,
    /// Floating candidate window. None until ActivateEx creates one.
    pub(crate) candidate_window: Option<Rc<RefCell<GdiCandidateUi>>>,
    /// Configurable symbol outputs keyed by names such as `slash` or
    /// `shift_8`.
    pub(crate) symbols: BTreeMap<String, String>,
    /// The keys that turn the IME on and off (`[frontend] toggle_keys`,
    /// `on_keys`, `off_keys`), and those preserved with TSF (unpreserved in
    /// Deactivate).
    pub(crate) on_off_keys: OnOffKeys,
    pub(crate) translate_keys: TranslateKeys,
    pub(crate) space_reconverts: bool,
    pub(crate) preserved: Vec<(GUID, TF_PRESERVEDKEY)>,
    /// Msg-only HWND the engine daemon's reader thread `PostMessage`s to
    /// when a conversion result is ready. Destroyed FIRST in Deactivate so
    /// stray async callbacks can't reach a half-torn service.
    pub(crate) notify_hwnd: HWND,
    /// What the running rewriter was started with.
    pub(crate) rewriter_started: Option<setsuna_core::config::RewriterCfg>,
    /// The config the service runs with (`[[apps]]` applied), the file it
    /// was read from and that file's modification time and size then.
    pub(crate) cfg: Config,
    pub(crate) config_path: Option<PathBuf>,
    pub(crate) config_stamp: Option<ConfigStamp>,
    pub(crate) config_seen: setsuna_core::file_tail::Later<Option<ConfigStamp>>,
    /// When the file was last looked at from the key path.
    pub(crate) config_checked: Option<Instant>,
    /// What the engine client and the candidate window were
    /// made with (`[engine]`, `[ui]` as `Debug` prints them):
    /// made again only when that changed.
    pub(crate) engine_started: Option<String>,
    pub(crate) window_made: Option<String>,
    /// No engine client: when to try starting one again.
    pub(crate) engine_retry_at: Option<Instant>,
    /// The next activation is a swap (the shim's, `SetsunaCoreSwapIn`):
    /// the state of the text service this one replaces.
    pub(crate) swap_in: Option<SwapState>,
}

/// What a text service hands the one that replaces it in a swap (the shim
/// swaps a newer DLL's in while the app runs): the mode as the user left it
/// in this thread, so that nothing the user sees changes. JSON between the
/// two, which may be of different builds: a field one does not know is
/// left out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SwapState {
    pub enabled: bool,
    pub auto_off: bool,
    pub focused: usize,
    pub switched_in: usize,
}

impl SwapState {
    pub fn to_json(&self) -> String {
        serde_json::json!({
            "enabled": self.enabled,
            "auto_off": self.auto_off,
            "focused": self.focused,
            "switched_in": self.switched_in,
        })
        .to_string()
    }

    /// The state in `json`; what it lacks, as a new text service has it.
    pub fn from_json(json: &[u8]) -> SwapState {
        let v: serde_json::Value = serde_json::from_slice(json).unwrap_or_default();
        let flag = |k: &str, d: bool| v[k].as_bool().unwrap_or(d);
        let ptr = |k: &str| v[k].as_u64().unwrap_or(0) as usize;
        SwapState {
            enabled: flag("enabled", true),
            auto_off: flag("auto_off", false),
            focused: ptr("focused"),
            switched_in: ptr("switched_in"),
        }
    }
}

/// How often the key path looks at `config.toml`'s modification time.
const CONFIG_CHECK_EVERY: Duration = Duration::from_secs(1);
/// How long to wait before starting an engine client again after one
/// could not be had (no model, no shared engine to reach).
const ENGINE_RETRY: Duration = Duration::from_secs(30);

#[allow(clippy::new_without_default)]
impl SetsunaTextService {
    pub fn new() -> Self {
        setsuna_core::diagnostics::log("SetsunaTextService::new");
        Self {
            inner: RefCell::new(Inner {
                thread_mgr: None,
                client_id: 0,
                activate_flags: 0,
                keystroke_advised: false,
                thread_mgr_sink_cookie: None,
                engine: EngineBridge::new(None),
                composition: None,
                preedit_attrs: false,
                enabled: true,
                open_close: None,
                conversion_mode: None,
                mode: None,
                mode_popup: None,
                auto_off: false,
                focused: 0,
                switched_in: 0,
                quiet_mode_change: false,
                atom_input: 0,
                atom_converted: 0,
                atom_uncertain: 0,
                last_preedit: String::new(),
                late: None,
                candidate_window: None,
                symbols: setsuna_core::config::default_symbol_map(),
                on_off_keys: OnOffKeys::default(),
                translate_keys: TranslateKeys::default(),
                space_reconverts: false,
                preserved: Vec::new(),
                notify_hwnd: HWND::default(),
                rewriter_started: None,
                cfg: Config::default(),
                config_path: None,
                config_stamp: None,
                config_seen: Default::default(),
                config_checked: None,
                engine_started: None,
                window_made: None,
                engine_retry_at: None,
                swap_in: None,
            }),
        }
    }
}

// ---- notify HWND for async convert results ----

fn create_notify_window(service_ptr: *const core::ffi::c_void) -> HWND {
    use crate::globals::DLL_INSTANCE;
    use windows::Win32::Foundation::{GetLastError, HINSTANCE};

    let hinstance = DLL_INSTANCE
        .get()
        .map(|s| HINSTANCE(s.0 .0))
        .unwrap_or_default();
    // One class for this DLL's services, registered once: a class of each
    // service's own stayed registered after it, one more in a long-running
    // app (explorer) at each service, out of the session's atoms.
    let class_name = format!("SetsunaAsyncNotify_{:x}", hinstance.0 as usize);
    let class_w: Vec<u16> = class_name
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let class_pcw = PCWSTR(class_w.as_ptr());

    unsafe {
        // registered once it took (a failure is tried again at the next
        // service's window, not taken for done)
        static REGISTERED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !REGISTERED.load(std::sync::atomic::Ordering::Acquire) {
            let wc = WNDCLASSW {
                lpfnWndProc: Some(notify_wnd_proc),
                hInstance: hinstance,
                lpszClassName: class_pcw,
                ..Default::default()
            };
            const ERROR_CLASS_ALREADY_EXISTS: u32 = 1410;
            if RegisterClassW(&wc) != 0 || GetLastError().0 == ERROR_CLASS_ALREADY_EXISTS {
                REGISTERED.store(true, std::sync::atomic::Ordering::Release);
            } else {
                setsuna_core::diagnostics::log(format!(
                    "RegisterClassW failed class={class_name} err={:?}",
                    GetLastError()
                ));
            }
        }
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            class_pcw,
            w!(""),
            WINDOW_STYLE(0),
            0,
            0,
            0,
            0,
            HWND(-3isize as *mut _), // HWND_MESSAGE
            None,
            hinstance,
            None,
        )
        .unwrap_or_default();
        if hwnd.0 as usize != 0 {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, service_ptr as isize);
            setsuna_core::diagnostics::log(format!(
                "notify_hwnd={:#x} class={class_name}",
                hwnd.0 as isize
            ));
        } else {
            setsuna_core::diagnostics::log(format!(
                "CreateWindowExW notify failed class={class_name} err={:?}",
                GetLastError()
            ));
        }
        hwnd
    }
}

unsafe extern "system" fn notify_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ours = matches!(
        msg,
        WM_APP_CONVERT_DONE
            | WM_APP_TOGGLE
            | WM_APP_CANDIDATE_CLICK
            | WM_APP_CANDIDATE_PIN
            | WM_APP_FIELD
    ) || (msg == WM_TIMER && matches!(wparam.0, TIMER_DEFERRED | TIMER_PASTE));
    if !ours {
        return DefWindowProcW(hwnd, msg, wparam, lparam);
    }
    if msg == WM_TIMER {
        let _ = KillTimer(hwnd, wparam.0);
    }
    let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const SetsunaTextService_Impl;
    if ptr.is_null() {
        return LRESULT(0);
    }
    // Safety: the service outlives its notify HWND — Drop tears the HWND
    // down (and clears USERDATA) before the service goes.
    let svc = unsafe { &*ptr };
    // A reference of the message's own: what it runs (an edit session, a
    // toggle) may call into the app, which may let the service go meanwhile.
    let _held: Option<windows::core::IUnknown> = svc.cast_interface().ok();
    svc.guarded("notify window", None, (), || match msg {
        WM_APP_CONVERT_DONE => {
            setsuna_core::diagnostics::log(format!(
                "notify_wnd_proc WM_APP_CONVERT_DONE req_id={}",
                wparam.0
            ));
            on_async_done(svc);
        }
        WM_TIMER if wparam.0 == TIMER_PASTE => crate::tsf::paste::send_waiting(),
        WM_TIMER => on_deferred_deadline(svc),
        WM_APP_TOGGLE => {
            let _ = svc.toggle_enabled(None);
        }
        WM_APP_CANDIDATE_CLICK => on_candidate_click(svc, wparam.0),
        WM_APP_CANDIDATE_PIN => on_candidate_pin(svc, wparam.0),
        WM_APP_FIELD => svc.on_field(wparam.0 & 1 != 0, wparam.0 & 2 != 0),
        _ => {}
    });
    LRESULT(0)
}

/// The timer of the bridge's idle work (`EngineBridge::deferred_for`).
const TIMER_DEFERRED: usize = 0x5E7;

/// Set the deferred preedit's timer when one waits.
pub(crate) fn arm_deferred(svc: &SetsunaTextService_Impl) {
    let (wait, hwnd) = {
        let Ok(inner) = svc.inner.try_borrow() else {
            return;
        };
        (inner.engine.deferred_for(), inner.notify_hwnd)
    };
    if let Some(wait) = wait {
        if hwnd.0 as usize != 0 {
            let ms = wait.as_millis().min(10_000) as u32 + 1;
            unsafe {
                SetTimer(hwnd, TIMER_DEFERRED, ms, None);
            }
        }
    }
}

/// The idle work's deadline (`EngineBridge::tick`).
fn on_deferred_deadline(svc: &SetsunaTextService_Impl) {
    let actions = {
        let Ok(mut inner) = svc.inner.try_borrow_mut() else {
            return;
        };
        inner.engine.tick()
    };
    if !actions.is_empty() {
        if let Some(context) = focused_context(svc) {
            if let Err(e) = crate::tsf::key_event_sink::apply_actions(svc, &context, actions) {
                setsuna_core::diagnostics::log(format!("deferred apply failed: {e:?}"));
            }
        }
    }
    arm_deferred(svc);
}

/// A candidate was clicked: pick it and commit, as its digit key would.
fn on_candidate_click(svc: &SetsunaTextService_Impl, index: usize) {
    setsuna_core::diagnostics::log(format!("candidate click index={index}"));
    let actions = {
        let Ok(mut inner) = svc.inner.try_borrow_mut() else {
            return;
        };
        let mut actions: Vec<_> = inner.engine.cancel_translate().into_iter().collect();
        let picked = inner.engine.handle_pick(index);
        if !picked.consumed && actions.is_empty() {
            return;
        }
        actions.extend(picked.actions);
        actions
    };
    if let Some(context) = focused_context(svc) {
        if let Err(e) = crate::tsf::key_event_sink::apply_actions(svc, &context, actions) {
            setsuna_core::diagnostics::log(format!("candidate click apply failed: {e:?}"));
        }
    }
}

fn on_candidate_pin(svc: &SetsunaTextService_Impl, index: usize) {
    let actions = {
        let Ok(mut inner) = svc.inner.try_borrow_mut() else {
            return;
        };
        let out = inner.engine.handle_pin_candidate(index);
        if !out.consumed {
            return;
        }
        out.actions
    };
    if let Some(context) = focused_context(svc) {
        if let Err(e) = crate::tsf::key_event_sink::apply_actions(svc, &context, actions) {
            setsuna_core::diagnostics::log(format!("candidate pin apply failed: {e:?}"));
        }
    }
}

/// The context of the document that has the focus.
pub(crate) fn focused_context(svc: &SetsunaTextService_Impl) -> Option<ITfContext> {
    let tm = svc.inner.try_borrow().ok()?.thread_mgr.clone()?;
    unsafe { tm.GetFocus().ok()?.GetTop().ok() }
}

/// Drain the latest daemon result and apply the resulting actions (preedit
/// swap and/or candidate-window refresh) through the shared `apply_actions`
/// path, which also maintains the `last_preedit` flicker-dedup state.
fn on_async_done(svc: &SetsunaTextService_Impl) {
    setsuna_core::diagnostics::log("on_async_done");
    // Pull the actions out under a short borrow, then drop it before the
    // edit session so nothing re-enters while the TSF callback runs.
    let actions = {
        let mut inner = match svc.inner.try_borrow_mut() {
            Ok(i) => i,
            Err(_) => {
                setsuna_core::diagnostics::log("on_async_done skipped: inner borrowed");
                return;
            }
        };
        inner.engine.apply_async_result()
    };
    if actions.is_empty() {
        setsuna_core::diagnostics::log("on_async_done no actions");
        // a key took the result as it came (`settle_live`): what it left for
        // later (the whole list, the underlines) still comes in time
        arm_deferred(svc);
        return;
    }
    setsuna_core::diagnostics::log(if setsuna_core::diagnostics::log_typed_text() {
        format!("on_async_done actions={actions:?}")
    } else {
        format!(
            "on_async_done actions={}",
            setsuna_core::engine_bridge::Action::shapes(&actions)
        )
    });

    let Some(context) = focused_context(svc) else {
        setsuna_core::diagnostics::log("on_async_done no focused context");
        return;
    };
    match crate::tsf::key_event_sink::apply_actions(svc, &context, actions) {
        Ok(()) => setsuna_core::diagnostics::log("on_async_done applied"),
        Err(e) => setsuna_core::diagnostics::log(format!("on_async_done apply failed: {e:?}")),
    }
    arm_deferred(svc);
}

fn resolve_display_atoms() -> (u32, u32, u32) {
    use crate::globals::{
        GUID_DISPLAY_ATTRIBUTE_CONVERTED, GUID_DISPLAY_ATTRIBUTE_INPUT,
        GUID_DISPLAY_ATTRIBUTE_UNCERTAIN,
    };
    use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_INPROC_SERVER};
    unsafe {
        let cat_mgr: Result<ITfCategoryMgr> =
            CoCreateInstance(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER);
        match cat_mgr {
            Ok(m) => {
                let input = m.RegisterGUID(&GUID_DISPLAY_ATTRIBUTE_INPUT).unwrap_or(0);
                let converted = m
                    .RegisterGUID(&GUID_DISPLAY_ATTRIBUTE_CONVERTED)
                    .unwrap_or(0);
                let uncertain = m
                    .RegisterGUID(&GUID_DISPLAY_ATTRIBUTE_UNCERTAIN)
                    .unwrap_or(0);
                (input, converted, uncertain)
            }
            Err(e) => {
                tracing::warn!("CategoryMgr unavailable, no display attributes: {}", e);
                (0, 0, 0)
            }
        }
    }
}

// ---- config.toml ----

/// Whether this process is a Store app's sandbox (an AppContainer: the
/// Start menu's search, a UWP app).
pub(crate) fn in_app_container() -> bool {
    static IN: once_cell::sync::OnceCell<bool> = once_cell::sync::OnceCell::new();
    *IN.get_or_init(|| setsuna_pipe::win::is_app_container().unwrap_or(false))
}

/// `config.toml`: `%APPDATA%\setsuna-ime\config.toml`. In an AppContainer
/// %APPDATA% may name the package's own folder; the user's file is then
/// found in the user's profile (%USERPROFILE%, which stays the user's),
/// else from where an older install put the DLL (`%LOCALAPPDATA%\setsuna-ime`,
/// beside Roaming). The installer lets AppContainers read that one file,
/// not the directory (learning, credentials).
fn config_path() -> Option<PathBuf> {
    let appdata = Config::appdata_config_path();
    if !in_app_container() {
        return appdata;
    }
    let in_profile = std::env::var_os("USERPROFILE").map(|p| {
        PathBuf::from(p)
            .join("AppData")
            .join("Roaming")
            .join("setsuna-ime")
            .join("config.toml")
    });
    let beside_dll = dll_dir().and_then(|d| {
        Some(
            d.parent()?
                .parent()?
                .join("Roaming")
                .join("setsuna-ime")
                .join("config.toml"),
        )
    });
    [appdata.clone(), in_profile, beside_dll]
        .into_iter()
        .flatten()
        .find(|p| p.is_file())
        .or(appdata)
}

/// The installer's list of the files the IME runs or loads
/// (`installed.toml` beside the IME DLL, in its directory under Program
/// Files, which only administrators can write).
fn installed_files() -> Config {
    dll_dir().map_or_else(Config::default, |d| Config::installed_in(&d))
}

/// The file's modification time and size: a save changes them.
fn file_stamp(path: Option<&Path>) -> Option<(SystemTime, u64)> {
    let meta = std::fs::metadata(path?).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

pub(crate) type ConfigStamp = (Option<(SystemTime, u64)>, Option<(SystemTime, u64)>);

fn config_stamp(path: Option<&Path>) -> Option<ConfigStamp> {
    let installed = dll_dir().map(|d| d.join(setsuna_core::config::INSTALLED_TOML));
    Some((file_stamp(path), file_stamp(installed.as_deref())))
}

/// Read `path`; a missing file is the defaults.
fn read_config(path: Option<&Path>) -> std::result::Result<Config, String> {
    match path {
        Some(p) if p.exists() => Config::load_from_path(p).map_err(|e| format!("{e:#}")),
        _ => Ok(Config::default()),
    }
}

/// This process's settings: the file's, with its `[[apps]]` entry applied.
/// In `secure` mode (`ActivateEx`'s TF_TMF_SECUREMODE: a secure desktop,
/// the sign-in screen or a UAC prompt) nothing typed is learned, kept for
/// prediction, sent to the rewriter or logged.
fn config_for_process(cfg: &Config, secure: bool) -> (Config, Option<AppCfg>) {
    let process = std::env::current_exe()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let (mut cfg, app) = cfg.for_app(&process);
    if !setsuna_core::config::process_is_elevated() {
        cfg = cfg.with_install(&installed_files());
    }
    // elevated, the files the IME runs and loads come from the installer's
    // list only: config.toml is the user's to change, from any process.
    // Nor does what is typed there go where that file says or into the
    // user's profile: no rewriter, no learning or prediction written to
    // files the user's processes can redirect, no typed text in a log
    if setsuna_core::config::process_is_elevated() {
        cfg = cfg.with_installed_files(&installed_files());
        cfg.learning.enabled = false;
        cfg.frontend.prediction = false;
        cfg.rewriter.enabled = false;
        cfg.diagnostics.log_typed_text = false;
        setsuna_core::diagnostics::log("elevated: the IME's files as installed.toml names them");
    }
    if secure {
        cfg.learning.enabled = false;
        cfg.frontend.prediction = false;
        cfg.rewriter.enabled = false;
        cfg.diagnostics.log_typed_text = false;
        setsuna_core::diagnostics::log(
            "secure mode: no learning, prediction, rewriter or typed text in the logs",
        );
    }
    setsuna_core::diagnostics::log(format!("process {process} app settings={}", app.is_some()));
    (cfg, app)
}

/// A callback posting `msg` with a request id to the notify HWND: how the
/// clients' threads wake the UI thread. HWND is !Send; the raw handle is
/// not, and a stale one just makes PostMessageW fail harmlessly (the
/// service tears the window down before dropping the clients).
fn poster(hwnd: HWND) -> Notify {
    let hwnd_raw = hwnd.0 as isize;
    Box::new(move |req_id: u64| unsafe {
        let _ = PostMessageW(
            HWND(hwnd_raw as *mut core::ffi::c_void),
            WM_APP_CONVERT_DONE,
            WPARAM(req_id as usize),
            LPARAM(0),
        );
    })
}

impl SetsunaTextService_Impl {
    /// Expose `cast` so sibling modules can reach the other interfaces
    /// implemented on this object (e.g. key_event_sink needs the
    /// `ITfCompositionSink` interface to hand to `StartComposition`).
    pub(crate) fn cast_interface<T: windows::core::Interface>(&self) -> Result<T> {
        unsafe { self.cast() }
    }

    /// Run `f`, the body of the entry point `what`: after a panic in it,
    /// drop what is composed (`recover`) and return `fallback`.
    pub(crate) fn guarded<T>(
        &self,
        what: &str,
        context: Option<&ITfContext>,
        fallback: T,
        f: impl FnOnce() -> T,
    ) -> T {
        match crate::guard::run(what, f) {
            Some(v) => v,
            None => {
                self.recover(context);
                fallback
            }
        }
    }

    /// After a panic: forget what was composed, hide the window and end the
    /// composition where it stands (its text stays in the document), so the
    /// next key starts clean. A bridge that panics again doing so is
    /// replaced, its client started again at the next input.
    pub(crate) fn recover(&self, context: Option<&ITfContext>) {
        let _ = crate::guard::run("recover", || {
            let (composition, window) = {
                let Ok(mut inner) = self.inner.try_borrow_mut() else {
                    return;
                };
                let inner = &mut *inner;
                if crate::guard::run("discard", || inner.engine.discard()).is_none() {
                    inner.engine = EngineBridge::new(None);
                    inner.engine_started = None;
                    inner.engine_retry_at = None;
                    // the next input sets the new bridge up as the config says
                    inner.config_stamp = None;
                }
                inner.last_preedit.clear();
                inner.late = None;
                (inner.composition.take(), inner.candidate_window.clone())
            };
            if let Some(cw) = window {
                if let Ok(mut cw) = cw.try_borrow_mut() {
                    cw.hide();
                }
            }
            let context = context.cloned().or_else(|| focused_context(self));
            if let (Some(composition), Some(context)) = (composition, context) {
                crate::tsf::edit_session::end_composition(self, &context, composition);
            }
        });
    }

    /// Hide the candidate window if it is up (the borrow of the service is
    /// released before the window's is taken).
    pub(crate) fn hide_window(&self) {
        let window = match self.inner.try_borrow() {
            Ok(inner) => inner.candidate_window.clone(),
            Err(_) => return,
        };
        if let Some(cw) = window {
            if let Ok(mut cw) = cw.try_borrow_mut() {
                if cw.is_visible() {
                    cw.hide();
                }
            }
        }
    }

    pub(crate) fn cancel_unfocused_translation(&self) {
        self.guarded("translation focus change", None, (), || {
            let cancelled = self
                .inner
                .try_borrow_mut()
                .is_ok_and(|mut i| i.engine.cancel_translate().is_some());
            if cancelled {
                self.hide_window();
            }
        });
    }

    /// Read `config.toml` again when it changed since it was read (and, with
    /// no engine client, start one again now and then), unless something
    /// is composed: called as an input starts (`force` false: at most once a
    /// second) and when the focus moves (`force`).
    pub(crate) fn maybe_reload(&self, force: bool) {
        let (path, stamp, retry_engine, state) = {
            let Ok(mut inner) = self.inner.try_borrow_mut() else {
                return;
            };
            if inner.engine.is_active() || inner.thread_mgr.is_none() {
                return;
            }
            let now = Instant::now();
            if !force
                && inner
                    .config_checked
                    .is_some_and(|t| now.duration_since(t) < CONFIG_CHECK_EVERY)
            {
                return;
            }
            inner.config_checked = Some(now);
            let alive = inner.engine.has_client();
            let retry_engine = !alive && inner.engine_retry_at.is_none_or(|t| now >= t);
            // the taskbar item says when the engine went (or came back)
            let state = inner
                .mode
                .as_ref()
                .map(|(s, _)| s.clone())
                .filter(|s| s.converts.get() != alive)
                .map(|s| (s, alive));
            (
                inner.config_path.clone(),
                inner.config_stamp,
                retry_engine,
                state,
            )
        };
        if let Some((state, alive)) = state {
            if !alive {
                setsuna_core::diagnostics::log(
                    "the conversion engine went: the IME types kana only",
                );
            }
            state.converts.set(alive);
            state.set(state.on.get());
        }
        let seen = {
            let path = path.clone();
            let mut inner = self.inner.borrow_mut();
            inner
                .config_seen
                .answer(move || config_stamp(path.as_deref()))
        };
        let new_stamp = seen.unwrap_or(stamp);
        let changed = new_stamp != stamp;
        if !changed && !retry_engine {
            return;
        }
        let cfg = if changed {
            match read_config(path.as_deref()) {
                Ok(file) => {
                    setsuna_core::diagnostics::log("config.toml changed: applying it");
                    let secure = self.inner.borrow().activate_flags & TF_TMF_SECUREMODE != 0;
                    Some(config_for_process(&file, secure).0)
                }
                Err(e) => {
                    // a file being written, or one with a mistake: the
                    // settings in use stay
                    setsuna_core::diagnostics::log(format!("config.toml not applied: {e}"));
                    None
                }
            }
        } else {
            None
        };
        self.inner.borrow_mut().config_stamp = new_stamp;
        let cfg = cfg.unwrap_or_else(|| self.inner.borrow().cfg.clone());
        self.apply_config(cfg);
    }

    /// Set the service up as `cfg` says: the candidate window (made again
    /// when `[ui]` changed), the engine client (started again when
    /// `[engine]` changed or there is none), the bridge's
    /// frontend settings, learning, lexicon and predictor, the rewriter,
    /// the mode notice and the on / off keys. Never while composing.
    fn apply_config(&self, cfg: Config) {
        setsuna_core::diagnostics::set_log_typed_text(cfg.diagnostics.log_typed_text);
        let notify_hwnd = self.inner.borrow().notify_hwnd;

        // The candidate window, made hidden; a click in it picks through the
        // notify HWND, on the UI thread like a key.
        let window_key = format!("{:?}", cfg.ui);
        let window = {
            let inner = self.inner.borrow();
            (inner.candidate_window.is_none() || inner.window_made.as_ref() != Some(&window_key))
                .then(|| {
                    let w = Rc::new(RefCell::new(GdiCandidateUi::new(&cfg)));
                    let hwnd_raw = notify_hwnd.0 as isize;
                    w.borrow_mut()
                        .set_on_select(Box::new(move |index: usize| unsafe {
                            let _ = PostMessageW(
                                HWND(hwnd_raw as *mut core::ffi::c_void),
                                WM_APP_CANDIDATE_CLICK,
                                WPARAM(index),
                                LPARAM(0),
                            );
                        }));
                    w.borrow_mut()
                        .set_on_pin(Box::new(move |index: usize| unsafe {
                            let _ = PostMessageW(
                                HWND(hwnd_raw as *mut core::ffi::c_void),
                                WM_APP_CANDIDATE_PIN,
                                WPARAM(index),
                                LPARAM(0),
                            );
                        }));
                    w
                })
        };

        // The engine client: started again when its settings changed or it
        // is gone (the daemon exited, or none could be had).
        let engine_key = format!("{:?}", cfg.engine);
        let needs_client = {
            let inner = self.inner.borrow();
            !inner.engine.has_client() || inner.engine_started.as_ref() != Some(&engine_key)
        };
        let client: Option<Box<dyn EngineClient>> = if needs_client {
            child_daemon::spawn_with_config(&cfg, poster(notify_hwnd))
        } else {
            None
        };
        if needs_client && client.is_none() {
            setsuna_core::diagnostics::log(
                "no conversion engine: the IME types kana only (see the lines above)",
            );
        }
        setsuna_core::diagnostics::log(format!(
            "engine_client={} reused={}",
            client.is_some() || !needs_client,
            !needs_client
        ));
        let (on_off_keys, bad_keys) = OnOffKeys::from_config(&cfg.frontend);
        if !bad_keys.is_empty() {
            setsuna_core::diagnostics::log(format!("on / off keys not understood: {bad_keys:?}"));
        }
        let (translate_keys, bad_keys) = TranslateKeys::from_config(&cfg.frontend);
        if !bad_keys.is_empty() {
            setsuna_core::diagnostics::log(format!("translate keys not understood: {bad_keys:?}"));
        }
        // What this replaces goes after the borrow: the old bridge's threads
        // are joined and the old windows destroyed, which may call back in.
        let mut gone = (None, None, None);
        {
            let mut inner = self.inner.borrow_mut();
            let inner = &mut *inner;
            if needs_client {
                inner.engine_started = client.as_ref().map(|_| engine_key);
                // a client that goes (no shared engine to reach) is
                // started again no sooner than this
                inner.engine_retry_at = Some(Instant::now() + ENGINE_RETRY);
                let mode = inner.engine.input_mode();
                gone.0 = Some(std::mem::replace(
                    &mut inner.engine,
                    EngineBridge::with_frontend(client, &cfg.frontend),
                ));
                let _ = inner.engine.set_input_mode(mode);
            } else {
                inner.engine.reset_preserving_client(&cfg.frontend);
            }
            inner
                .engine
                .set_learning(setsuna_core::learning::Learning::open(&cfg.learning));
            inner.engine.set_lexicon(&cfg.lexicon);
            // the candidates hidden with Ctrl+Delete are a file of the
            // user's profile written with what was typed: none on a secure
            // desktop, nor in an elevated app, which writes nothing there
            // (a link put in its place would take the write elsewhere)
            let keeps_history = inner.activate_flags & TF_TMF_SECUREMODE == 0
                && !setsuna_core::config::process_is_elevated();
            inner.engine.set_hidden(
                keeps_history
                    .then(setsuna_core::hidden::Hidden::open)
                    .flatten(),
            );
            inner.engine.set_pinned(
                keeps_history
                    .then(setsuna_core::pinned::Pinned::open)
                    .flatten(),
            );
            inner
                .engine
                .set_saves_settings(keeps_history && !in_app_container());
            inner.engine.use_user_dictionary_file();
            inner.engine.open_predictor(&cfg.frontend);
            // the GDI window shows 10 per page, labelled 1–9, 0
            inner
                .engine
                .set_candidate_paging(cfg.ui.candidate_window.page(), true);
            if let Some(w) = window {
                gone.1 = inner.candidate_window.replace(w);
                inner.window_made = Some(window_key);
            }
            inner.symbols = cfg.frontend.symbols.clone();
            inner.on_off_keys = on_off_keys;
            inner.translate_keys = translate_keys;
            inner.space_reconverts = cfg.frontend.space_reconverts;
            gone.2 = inner
                .mode_popup
                .replace(ModePopup::new(&cfg.ui.candidate_window));
            inner.last_preedit.clear();
        }
        drop(gone);
        // The rewriter: started when on, again when its settings changed;
        // with it, the conversion key also asks for a rewrite.
        let needs_rewriter = cfg.rewriter.enabled && {
            let inner = self.inner.borrow();
            !inner.engine.has_rewriter() || inner.rewriter_started.as_ref() != Some(&cfg.rewriter)
        };
        if needs_rewriter || !cfg.rewriter.enabled {
            let rewriter = needs_rewriter
                .then(|| rewrite_client::spawn_with_config(&cfg, poster(notify_hwnd)))
                .flatten();
            let mut inner = self.inner.borrow_mut();
            inner.rewriter_started = rewriter.as_ref().map(|_| cfg.rewriter.clone());
            inner
                .engine
                .set_rewriter(rewriter.map(|c| Box::new(c) as Box<dyn RewriteClient>));
        }
        let (rewriting, converts, state) = {
            let mut inner = self.inner.borrow_mut();
            inner.engine.set_rewrite_mode(true);
            (
                inner.engine.rewrite_mode(),
                inner.engine.has_client(),
                inner.mode.as_ref().map(|(s, _)| s.clone()),
            )
        };
        setsuna_core::diagnostics::log(format!("rewriter on={rewriting}"));
        if let Some(state) = state {
            state.rewrite.set(rewriting);
            state.converts.set(converts);
            state.set(state.on.get());
        }
        self.inner.borrow_mut().cfg = cfg;
        self.preserve_keys();
    }

    /// Preserve the on / off keys with TSF so `OnPreservedKey` fires on a
    /// single press whatever the host's own dispatch does: one GUID per
    /// role. Those preserved before and no longer configured are let go.
    fn preserve_keys(&self) {
        let (thread_mgr, tid, advised, wanted, old) = {
            let inner = self.inner.borrow();
            let wanted: Vec<(GUID, TF_PRESERVEDKEY)> = inner
                .on_off_keys
                .preservable()
                .into_iter()
                .map(|(role, vk, mods)| {
                    let guid = match role {
                        OnOff::Toggle => GUID_PRESERVED_KEY_ONOFF,
                        OnOff::On => GUID_PRESERVED_KEY_ON,
                        OnOff::Off => GUID_PRESERVED_KEY_OFF,
                    };
                    (
                        guid,
                        TF_PRESERVEDKEY {
                            uVKey: vk,
                            uModifiers: mods,
                        },
                    )
                })
                .collect();
            (
                inner.thread_mgr.clone(),
                inner.client_id,
                inner.keystroke_advised,
                wanted,
                inner.preserved.clone(),
            )
        };
        let same = |a: &(GUID, TF_PRESERVEDKEY), b: &(GUID, TF_PRESERVEDKEY)| {
            a.0 == b.0 && a.1.uVKey == b.1.uVKey && a.1.uModifiers == b.1.uModifiers
        };
        let Some(tm) = thread_mgr.filter(|_| advised) else {
            return;
        };
        if wanted.len() == old.len() && wanted.iter().zip(&old).all(|(a, b)| same(a, b)) {
            return;
        }
        let Ok(km) = tm.cast::<ITfKeystrokeMgr>() else {
            return;
        };
        unpreserve(&km, &old);
        let desc: Vec<u16> = "IME On/Off".encode_utf16().collect();
        let mut preserved = Vec::new();
        for (guid, key) in wanted {
            match unsafe { km.PreserveKey(tid, &guid, &key, &desc) } {
                Ok(()) => preserved.push((guid, key)),
                Err(e) => setsuna_core::diagnostics::log(format!(
                    "PreserveKey vk={:#x} mods={:#x} failed: {e:?}",
                    key.uVKey, key.uModifiers
                )),
            }
        }
        setsuna_core::diagnostics::log(format!("preserved {} on / off keys", preserved.len()));
        self.inner.borrow_mut().preserved = preserved;
    }

    /// Activate on `thread_mgr` (`ActivateEx`'s body).
    fn activate(&self, thread_mgr: &ITfThreadMgr, tid: u32, dwflags: u32) -> Result<()> {
        // Defensive: if this service instance is already active (TSF
        // reused it without a matching Deactivate — rare but possible in
        // quick switching scenarios), tear the previous activation down
        // first so we never double-create the worker / notify HWND.
        if self.inner.borrow().keystroke_advised {
            let _ = self.deactivate();
        }
        // this activation's only, whether it gets to the mode or not
        let swap = self.inner.borrow_mut().swap_in.take();

        // Resolve display attribute atoms once per activation.
        let (atom_input, atom_converted, atom_uncertain) = resolve_display_atoms();

        // Load TOML config so the same instance can flow to both the
        // daemon spawn (engine flags) and the UI factory (font/colors/page).
        // A file that does not parse is the defaults. As this application
        // uses it (`[[apps]]`): the DLL runs in its process.
        let path = config_path();
        let stamp = config_stamp(path.as_deref());
        let file = read_config(path.as_deref()).unwrap_or_else(|e| {
            setsuna_core::diagnostics::log(format!("config.toml not read, defaults: {e}"));
            Config::default()
        });
        let (cfg, app) = config_for_process(&file, dwflags & TF_TMF_SECUREMODE != 0);
        setsuna_core::diagnostics::log(format!(
            "config {:?} app container={} manifest={:?} model_dir={:?} engine={:?}",
            path,
            in_app_container(),
            cfg.engine.model_manifest,
            cfg.engine.model_dir,
            cfg.engine.engine_exe
        ));

        // Create the notify HWND once per COM object and keep it across
        // transient Deactivate/ActivateEx cycles so the cold-starting daemon
        // has a stable callback target.
        let notify_hwnd = {
            let existing = self.inner.borrow().notify_hwnd;
            if existing.0 as usize != 0 {
                existing
            } else {
                create_notify_window(self as *const _ as *const core::ffi::c_void)
            }
        };
        {
            let mut inner = self.inner.borrow_mut();
            inner.thread_mgr = Some(thread_mgr.clone());
            inner.client_id = tid;
            inner.activate_flags = dwflags;
            inner.atom_input = atom_input;
            inner.atom_converted = atom_converted;
            inner.atom_uncertain = atom_uncertain;
            inner.notify_hwnd = notify_hwnd;
            inner.config_path = path;
            inner.config_stamp = stamp;
            inner.config_checked = Some(Instant::now());
        }
        self.apply_config(cfg);

        unsafe {
            let key_sink: ITfKeyEventSink = self.cast_interface()?;
            let keystroke_mgr: ITfKeystrokeMgr = thread_mgr.cast()?;
            keystroke_mgr.AdviseKeyEventSink(tid, &key_sink, true)?;
            setsuna_core::diagnostics::log("AdviseKeyEventSink OK");
        }
        self.inner.borrow_mut().keystroke_advised = true;
        // the on / off keys (`[frontend] toggle_keys`, ...)
        self.preserve_keys();
        // Focus changes between documents (another field or window on this
        // thread) make the left context stale.
        let sink_cookie = unsafe {
            let sink: ITfThreadMgrEventSink = self.cast_interface()?;
            thread_mgr
                .cast::<ITfSource>()
                .and_then(|source| source.AdviseSink(&ITfThreadMgrEventSink::IID, &sink))
                .ok()
        };
        setsuna_core::diagnostics::log(format!("AdviseSink thread mgr event sink={sink_cookie:?}"));
        self.inner.borrow_mut().thread_mgr_sink_cookie = sink_cookie;

        // The mode: the thread's on / off compartment (unset: on, as
        // Microsoft asks of IMEs), the taskbar item showing it, the notice.
        // A swap keeps the thread's mode as it was: no start state applied.
        let compartment = mode::open_close(thread_mgr);
        let start = app
            .as_ref()
            .map_or(setsuna_core::config::AppStart::Keep, |a| a.start);
        let on = match (compartment.as_ref(), start) {
            _ if swap.is_some() => {
                let before = swap.map_or(true, |s| s.enabled);
                compartment
                    .as_ref()
                    .and_then(mode::read_open)
                    .unwrap_or(before)
            }
            // the application's start state, `[[apps]] start`
            (Some(c), setsuna_core::config::AppStart::On | setsuna_core::config::AppStart::Off) => {
                let on = start == setsuna_core::config::AppStart::On;
                let _ = mode::write_open(c, tid, on);
                on
            }
            (Some(c), _) => mode::read_open(c).unwrap_or_else(|| {
                let _ = mode::write_open(c, tid, true);
                true
            }),
            (None, s) => s != setsuna_core::config::AppStart::Off,
        };
        let open_close = compartment.and_then(|c| {
            let sink: ITfCompartmentEventSink = self.cast_interface().ok()?;
            let cookie = unsafe {
                c.cast::<ITfSource>()
                    .ok()?
                    .AdviseSink(&ITfCompartmentEventSink::IID, &sink)
                    .ok()?
            };
            Some((c, cookie))
        });
        let hwnd_raw = notify_hwnd.0 as isize;
        // the settings GUI runs with this process's token: not from a secure
        // desktop (the sign-in screen's is SYSTEM's) nor an elevated app
        let settings =
            dwflags & TF_TMF_SECUREMODE == 0 && !setsuna_core::config::process_is_elevated();
        let state = ModeState::new(
            on,
            settings,
            Box::new(move || unsafe {
                let _ = PostMessageW(
                    HWND(hwnd_raw as *mut core::ffi::c_void),
                    WM_APP_TOGGLE,
                    WPARAM(0),
                    LPARAM(0),
                );
            }),
        );
        {
            let inner = self.inner.borrow();
            state.rewrite.set(inner.engine.rewrite_mode());
            state.converts.set(inner.engine.has_client());
            state.input_mode.set(inner.engine.input_mode());
        }
        let conversion_mode = mode::conversion_compartment(thread_mgr).and_then(|c| {
            if let Some(m) = mode::read_conversion(&c) {
                let mut inner = self.inner.borrow_mut();
                let _ = inner.engine.set_input_mode(m);
                state.input_mode.set(m);
            } else {
                let _ =
                    mode::write_conversion(&c, tid, setsuna_core::char_forms::InputMode::Hiragana);
            }
            let sink: ITfCompartmentEventSink = self.cast_interface().ok()?;
            let cookie = unsafe {
                c.cast::<ITfSource>()
                    .ok()?
                    .AdviseSink(&ITfCompartmentEventSink::IID, &sink)
                    .ok()?
            };
            Some((c, cookie))
        });
        let item: ITfLangBarItemButton = ModeItem::new(state.clone()).into();
        let added = unsafe {
            thread_mgr
                .cast::<ITfLangBarItemMgr>()
                .and_then(|mgr| mgr.AddItem(&item))
        };
        setsuna_core::diagnostics::log(format!(
            "mode on={on} compartment={} langbar item={added:?}",
            open_close.is_some()
        ));
        {
            let mut inner = self.inner.borrow_mut();
            inner.enabled = on;
            inner.auto_off = false;
            inner.quiet_mode_change = false;
            if let Some(s) = swap {
                // the field start states as they were: a field the user
                // switched in keeps the user's choice
                inner.auto_off = s.auto_off;
                inner.focused = s.focused;
                inner.switched_in = s.switched_in;
            }
            inner.open_close = open_close;
            inner.conversion_mode = conversion_mode;
            inner.mode = added.is_ok().then_some((state, item));
        }
        // a URL or a number field focused already starts off
        if let Some(context) = focused_context(self) {
            crate::tsf::key_event_sink::check_field(self, &context);
        }

        tracing::info!("Setsuna TSF ActivateEx (tid={}, flags={:#x})", tid, dwflags);
        setsuna_core::diagnostics::log("ActivateEx OK");
        Ok(())
    }

    /// `Deactivate`'s body.
    fn deactivate(&self) -> Result<()> {
        setsuna_core::diagnostics::log("Deactivate");
        // Do not tear down the notify HWND or daemon here. TSF can
        // deactivate/reactivate a service repeatedly during focus/profile
        // churn, and the int4b16 daemon has a noticeable cold-start. Keeping
        // it alive for the COM object's lifetime lets the reader reach Ready
        // instead of losing every in-flight startup to a transient Deactivate.
        let (thread_mgr, client_id, advised, preserved, window) = {
            let mut inner = self.inner.borrow_mut();
            inner.engine.cancel_translate();
            inner.composition = None;
            inner.late = None;
            let window = inner.candidate_window.take();
            inner.window_made = None;
            let advised = inner.keystroke_advised;
            inner.keystroke_advised = false;
            let tm = inner.thread_mgr.take();
            let cid = inner.client_id;
            inner.client_id = 0;
            inner.activate_flags = 0;
            (
                tm,
                cid,
                advised,
                std::mem::take(&mut inner.preserved),
                window,
            )
        };
        // hidden and destroyed with no borrow held (a window call may call
        // back in)
        if let Some(cw) = window {
            if let Ok(mut cw) = cw.try_borrow_mut() {
                cw.hide();
            }
        }
        let sink_cookie = self.inner.borrow_mut().thread_mgr_sink_cookie.take();
        if let (Some(tm), Some(cookie)) = (&thread_mgr, sink_cookie) {
            unsafe {
                if let Ok(source) = tm.cast::<ITfSource>() {
                    let _ = source.UnadviseSink(cookie);
                }
            }
        }
        // the mode: off the taskbar, no more compartment changes
        let (mode, open_close, conversion_mode, popup) = {
            let mut inner = self.inner.borrow_mut();
            (
                inner.mode.take(),
                inner.open_close.take(),
                inner.conversion_mode.take(),
                inner.mode_popup.take(),
            )
        };
        drop(popup);
        if let (Some(tm), Some((_, item))) = (&thread_mgr, mode) {
            unsafe {
                if let Ok(mgr) = tm.cast::<ITfLangBarItemMgr>() {
                    let _ = mgr.RemoveItem(&item);
                }
            }
        }
        if let Some((compartment, cookie)) = open_close {
            unsafe {
                if let Ok(source) = compartment.cast::<ITfSource>() {
                    let _ = source.UnadviseSink(cookie);
                }
            }
        }
        if let Some((compartment, cookie)) = conversion_mode {
            unsafe {
                if let Ok(source) = compartment.cast::<ITfSource>() {
                    let _ = source.UnadviseSink(cookie);
                }
            }
        }

        if advised {
            if let Some(tm) = &thread_mgr {
                if let Ok(km) = tm.cast::<ITfKeystrokeMgr>() {
                    unpreserve(&km, &preserved);
                    unsafe {
                        let _ = km.UnadviseKeyEventSink(client_id);
                    }
                }
            }
        }
        tracing::info!("Setsuna TSF Deactivate");
        Ok(())
    }
}

/// Let the preserved keys go.
fn unpreserve(km: &ITfKeystrokeMgr, keys: &[(GUID, TF_PRESERVEDKEY)]) {
    for (guid, key) in keys {
        unsafe {
            let _ = km.UnpreserveKey(guid, key);
        }
    }
}

impl Drop for SetsunaTextService {
    fn drop(&mut self) {
        setsuna_core::diagnostics::log("SetsunaTextService::drop");
        // Defensive teardown: if the service drops without a prior
        // `Deactivate` (rare but seen during rapid IME switches when TSF
        // releases the object as part of its own unwind) we still need
        // to kill the notify HWND and worker thread, otherwise:
        //   * WndProc receives WM_APP_CONVERT_DONE on a freed service →
        //     use-after-free,
        //   * daemon I/O threads stay alive past DLL unload → access
        //     violation when the loader zero-fills our code section.
        let _ = crate::guard::run("drop", || {
            if let Ok(mut inner) = self.inner.try_borrow_mut() {
                if inner.notify_hwnd.0 as usize != 0 {
                    unsafe {
                        SetWindowLongPtrW(inner.notify_hwnd, GWLP_USERDATA, 0);
                        let _ = DestroyWindow(inner.notify_hwnd);
                    }
                    inner.notify_hwnd = HWND::default();
                }
                // Replacing the bridge drops the EngineClient → the daemon
                // child is killed and its I/O threads joined.
                inner.engine = EngineBridge::new(None);
                inner.candidate_window = None;
            }
        });
    }
}

impl ITfThreadMgrEventSink_Impl for SetsunaTextService_Impl {
    fn OnInitDocumentMgr(&self, _pdim: Option<&ITfDocumentMgr>) -> Result<()> {
        Ok(())
    }

    fn OnUninitDocumentMgr(&self, _pdim: Option<&ITfDocumentMgr>) -> Result<()> {
        Ok(())
    }

    /// Another document took the focus: its left context is not ours, no
    /// window stays up from the last one, a saved config applies, and its
    /// field may start with the IME off (a URL, a number).
    fn OnSetFocus(
        &self,
        pdimfocus: Option<&ITfDocumentMgr>,
        _pdimprevfocus: Option<&ITfDocumentMgr>,
    ) -> Result<()> {
        self.guarded("thread mgr OnSetFocus", None, Ok(()), || {
            setsuna_core::diagnostics::log("thread mgr OnSetFocus: forget context");
            if let Ok(mut inner) = self.inner.try_borrow_mut() {
                inner.engine.cancel_translate();
                inner.engine.forget_context();
            }
            self.hide_window();
            self.maybe_reload(true);
            if let Some(context) = pdimfocus.and_then(|d| unsafe { d.GetTop().ok() }) {
                crate::tsf::key_event_sink::check_field(self, &context);
            }
            Ok(())
        })
    }

    fn OnPushContext(&self, _pic: Option<&ITfContext>) -> Result<()> {
        self.cancel_unfocused_translation();
        Ok(())
    }

    fn OnPopContext(&self, _pic: Option<&ITfContext>) -> Result<()> {
        self.cancel_unfocused_translation();
        Ok(())
    }
}

#[allow(clippy::not_unsafe_ptr_arg_deref)] // OnChange takes *const GUID per the TSF interface
impl ITfCompartmentEventSink_Impl for SetsunaTextService_Impl {
    /// The on / off compartment changed (the key, the taskbar item, another
    /// program): turn the IME on or off to match.
    fn OnChange(&self, rguid: *const GUID) -> Result<()> {
        if rguid.is_null() {
            return Ok(());
        }
        let guid = unsafe { *rguid };
        if guid == GUID_COMPARTMENT_KEYBOARD_OPENCLOSE {
            return self.guarded("compartment OnChange", None, Ok(()), || {
                let compartment = self
                    .inner
                    .borrow()
                    .open_close
                    .as_ref()
                    .map(|(c, _)| c.clone());
                if let Some(on) = compartment.as_ref().and_then(mode::read_open) {
                    setsuna_core::diagnostics::log(format!("open/close compartment: {on}"));
                    self.set_mode(on, None);
                }
                Ok(())
            });
        }
        if guid == mode::COMPARTMENT_INPUTMODE_CONVERSION {
            return self.guarded("conversion compartment OnChange", None, Ok(()), || {
                let compartment = self
                    .inner
                    .borrow()
                    .conversion_mode
                    .as_ref()
                    .map(|(c, _)| c.clone());
                if let Some(conv_mode) = compartment.as_ref().and_then(mode::read_conversion) {
                    setsuna_core::diagnostics::log(format!(
                        "conversion compartment: {conv_mode:?}"
                    ));
                    self.set_conversion_mode(conv_mode, None);
                }
                Ok(())
            });
        }
        Ok(())
    }
}

impl ITfTextInputProcessor_Impl for SetsunaTextService_Impl {
    fn Activate(&self, ptim: Option<&ITfThreadMgr>, tid: u32) -> Result<()> {
        setsuna_core::diagnostics::log(format!("Activate tid={tid}"));
        self.ActivateEx(ptim, tid, 0)
    }

    fn Deactivate(&self) -> Result<()> {
        self.guarded("Deactivate", None, Ok(()), || self.deactivate())
    }
}

impl ITfTextInputProcessorEx_Impl for SetsunaTextService_Impl {
    fn ActivateEx(&self, ptim: Option<&ITfThreadMgr>, tid: u32, dwflags: u32) -> Result<()> {
        setsuna_core::diagnostics::log(format!("ActivateEx tid={tid} flags={dwflags:#x}"));
        let Some(thread_mgr) = ptim else {
            setsuna_core::diagnostics::log("ActivateEx missing thread manager");
            return Err(Error::from(windows::Win32::Foundation::E_INVALIDARG));
        };
        self.guarded("ActivateEx", None, Err(E_FAIL.into()), || {
            self.activate(thread_mgr, tid, dwflags)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::SwapState;

    #[test]
    fn a_swap_state_goes_over_as_json_and_a_missing_field_is_a_new_services() {
        let s = SwapState {
            enabled: false,
            auto_off: true,
            focused: 0x1234,
            switched_in: 0x5678,
        };
        assert_eq!(SwapState::from_json(s.to_json().as_bytes()), s);
        // an older or newer build's: what it lacks as a new text service has
        // it, what it adds left out
        let other = SwapState::from_json(br#"{"auto_off":true,"later":1}"#);
        assert_eq!(
            other,
            SwapState {
                enabled: true,
                auto_off: true,
                focused: 0,
                switched_in: 0
            }
        );
        assert_eq!(SwapState::from_json(b"not json").enabled, true);
    }
}
