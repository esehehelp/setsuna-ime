//! ITfKeyEventSink — turns Windows key events into engine actions.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use windows::core::*;
use windows::Win32::Foundation::{BOOL, E_FAIL, FALSE, LPARAM, TRUE, WPARAM};
use windows::Win32::UI::TextServices::*;
use windows::Win32::UI::WindowsAndMessaging::{GetMessageTime, PostMessageW};

use crate::keymap::{classify_vk, Mods, OnOff};
use crate::placement::Rect;
use crate::tsf::edit_control;
use crate::tsf::edit_session::ActionEditSession;
use crate::tsf::paste;
use crate::tsf::text_input_processor::{arm_deferred, SetsunaTextService_Impl};
use setsuna_core::engine_bridge::{can_be_reconverted, Action, KeyKind, LONGEST_SELECTION};

#[allow(clippy::not_unsafe_ptr_arg_deref)] // OnPreservedKey takes *const GUID per the TSF interface
impl ITfKeyEventSink_Impl for SetsunaTextService_Impl {
    fn OnSetFocus(&self, foreground: BOOL) -> Result<()> {
        setsuna_core::diagnostics::log("OnSetFocus");
        if !foreground.as_bool() {
            self.cancel_unfocused_translation();
        }
        Ok(())
    }

    fn OnTestKeyDown(
        &self,
        pic: Option<&ITfContext>,
        wparam: WPARAM,
        _lparam: LPARAM,
    ) -> Result<BOOL> {
        let vk = wparam.0 as u32;
        paste::before_key_down(vk);
        setsuna_core::diagnostics::log(format!("OnTestKeyDown vk={}", key_for_log(vk)));
        self.guarded("OnTestKeyDown", pic, Ok(FALSE), || {
            let eaten = self.test_key_down(pic, vk);
            if !eaten {
                self.note_passthrough(vk);
            }
            Ok(BOOL::from(eaten))
        })
    }

    fn OnKeyDown(&self, pic: Option<&ITfContext>, wparam: WPARAM, _lparam: LPARAM) -> Result<BOOL> {
        let vk = wparam.0 as u32;
        paste::before_key_down(vk);
        setsuna_core::diagnostics::log(format!(
            "OnKeyDown vk={} pic={} at={}",
            key_for_log(vk),
            pic.is_some(),
            unsafe { GetMessageTime() } as u32
        ));
        self.guarded("OnKeyDown", pic, Ok(FALSE), || self.key_down(pic, vk))
    }

    fn OnTestKeyUp(
        &self,
        _pic: Option<&ITfContext>,
        _wparam: WPARAM,
        _lparam: LPARAM,
    ) -> Result<BOOL> {
        Ok(FALSE)
    }

    fn OnKeyUp(&self, _pic: Option<&ITfContext>, _wparam: WPARAM, _lparam: LPARAM) -> Result<BOOL> {
        Ok(FALSE)
    }

    fn OnPreservedKey(&self, pic: Option<&ITfContext>, rguid: *const GUID) -> Result<BOOL> {
        use crate::globals::{
            GUID_PRESERVED_KEY_OFF, GUID_PRESERVED_KEY_ON, GUID_PRESERVED_KEY_ONOFF,
        };
        if rguid.is_null() {
            return Ok(FALSE);
        }
        let role = match unsafe { *rguid } {
            g if g == GUID_PRESERVED_KEY_ONOFF => OnOff::Toggle,
            g if g == GUID_PRESERVED_KEY_ON => OnOff::On,
            g if g == GUID_PRESERVED_KEY_OFF => OnOff::Off,
            _ => return Ok(FALSE),
        };
        setsuna_core::diagnostics::log(format!("OnPreservedKey {role:?}"));
        self.guarded("OnPreservedKey", pic, Ok(FALSE), || {
            self.switch_by_key(role, pic)
        })
    }
}

/// A key for the log: its code when it types no character (Enter, Space,
/// an arrow, F7, a modifier), `char` when it does (a letter, a digit, a
/// symbol, the numeric keypad's), so that what is typed, a password too,
/// stays out of the log.
fn key_for_log(vk: u32) -> String {
    let types_a_char = matches!(
        vk,
        0x30..=0x39 | 0x41..=0x5A | 0x60..=0x6F | 0xBA..=0xC0 | 0xDB..=0xDF | 0xE2
    );
    if types_a_char {
        "char".into()
    } else {
        format!("{vk:#x}")
    }
}

/// Whether a key the app receives (the IME not composing) may change the
/// text before the caret or move the caret, making the left context stale.
/// Modifiers alone, Escape, function keys and Ctrl+C leave it.
fn breaks_context(vk: u32, ctrl_or_alt: bool) -> bool {
    const MODIFIERS: &[u32] = &[
        0x10, 0x11, 0x12, 0x14, 0x5B, 0x5C, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5,
    ];
    if MODIFIERS.contains(&vk) {
        return false;
    }
    if ctrl_or_alt {
        return vk != 0x43; // Ctrl+C copies; other shortcuts may edit
    }
    // BS, Tab, Enter, Space, PgUp PgDn End Home and the arrows, Insert, Delete
    matches!(vk, 0x08 | 0x09 | 0x0D | 0x20 | 0x21..=0x28 | 0x2D | 0x2E)
}

const VK_CONVERT: u32 = 0x1C;
const VK_SPACE: u32 = 0x20;

#[derive(Debug, Clone, Copy)]
enum OnSelection {
    Reconvert,
    Translate,
}

impl SetsunaTextService_Impl {
    /// `OnKeyDown`'s body: what `vk` does, and whether the IME ate it.
    fn key_down(&self, pic: Option<&ITfContext>, vk: u32) -> Result<BOOL> {
        if let (Some(context), Some((on, text))) = (pic, self.selection_for(pic, vk)) {
            if self.convert_selection(context, on, &text)? {
                return Ok(TRUE);
            }
        }

        // the on / off keys, Ctrl / Alt combinations among them
        if let Some(role) = self.on_off_role(vk) {
            return self.switch_by_key(role, pic);
        }

        if self.translate_key(vk) {
            let outcome = self
                .inner
                .borrow_mut()
                .engine
                .handle_translate_nonblocking();
            arm_deferred(self);
            if let Some(context) = pic {
                apply_actions(self, context, outcome.actions)?;
            }
            return Ok(BOOL::from(outcome.consumed));
        }

        let form = self.ctrl_conversion(vk);
        if form.is_some() || self.ctrl_forget(vk) {
            let outcome = {
                let mut inner = self.inner.borrow_mut();
                let cleared = inner.engine.cancel_translate();
                let mut outcome = match form {
                    Some(form) => inner.engine.handle_convert_to(form),
                    None => inner.engine.handle_forget_candidate(),
                };
                outcome.actions.splice(0..0, cleared);
                outcome
            };
            if let Some(context) = pic {
                apply_actions(self, context, outcome.actions)?;
            }
            return Ok(BOOL::from(outcome.consumed));
        }

        if let Some(context) = pic.filter(|_| self.pastes_while_typing(pic, vk)) {
            return Ok(BOOL::from(self.commit_before_a_paste(context, vk)));
        }

        if pic.is_some() && !self.inner.borrow().enabled {
            self.note_typed_while_off(vk);
        }

        if ctrl_down() || alt_down() || win_down() {
            return Ok(FALSE);
        }

        if !self.inner.borrow().enabled {
            return Ok(FALSE);
        }
        // a config saved since applies from this input on
        self.maybe_reload(false);
        let symbols = self.inner.borrow().symbols.clone();

        let shift = shift_down();
        let Some(mut kind) =
            classify_vk(vk, shift, crate::keymap::layout_char(vk, shift), &symbols)
        else {
            return Ok(FALSE);
        };
        // kana input on the JIS layout: Shift+0 types no char, but is を
        if vk == 0x30 && shift && setsuna_core::romaji_table::active().is_some_and(|t| t.kana_keys)
        {
            kind = KeyKind::Char('を');
        }

        if let Some(context) = pic {
            // a field that never takes IME input (a password, a PIN)
            if self.read_app_context(context, &kind) {
                self.note_passthrough(vk);
                return Ok(FALSE);
            }
        }

        let mut mode_changed = None;
        let cleared = self.inner.borrow_mut().engine.cancel_translate();
        let mut outcome = {
            let mut inner = self.inner.borrow_mut();
            if kind.types_a_character() {
                inner.engine.key_came_at(unsafe { GetMessageTime() } as u32);
            }
            match kind {
                KeyKind::Char(c) if c.is_ascii_uppercase() => {
                    // Shift+letter: enter (or extend) the temporary
                    // alphabet mode. Uppercase-only check is safe because
                    // `classify_vk` only returns uppercase when the Shift
                    // modifier was held at the time of the keypress.
                    inner.engine.handle_shifted_alpha(c)
                }
                KeyKind::Char(c) => inner.engine.handle_char(c),
                KeyKind::Backspace => inner.engine.handle_backspace(),
                KeyKind::Enter => inner.engine.handle_enter(),
                KeyKind::Escape => inner.engine.handle_escape(),
                KeyKind::Space => inner.engine.handle_space(),
                KeyKind::Left => inner.engine.handle_move_cursor(-1),
                KeyKind::Right => inner.engine.handle_move_cursor(1),
                KeyKind::ShiftLeft => inner.engine.handle_resize(-1),
                KeyKind::ShiftRight => inner.engine.handle_resize(1),
                KeyKind::Up => inner.engine.handle_up(),
                KeyKind::Down => inner.engine.handle_down(),
                KeyKind::PageUp => inner.engine.handle_page_up(),
                KeyKind::PageDown => inner.engine.handle_page_down(),
                KeyKind::Convert => inner.engine.handle_convert(),
                KeyKind::Delete => inner.engine.handle_delete(),
                KeyKind::Home => inner.engine.handle_home_end(false),
                KeyKind::End => inner.engine.handle_home_end(true),
                KeyKind::Tab => inner.engine.handle_tab(false),
                KeyKind::ShiftTab => inner.engine.handle_tab(true),
                KeyKind::ShiftSpace => inner.engine.handle_shift_space(),
                KeyKind::ConvertTo(form) => inner.engine.handle_convert_to(form),
                KeyKind::SwitchMode(switch) => {
                    let out = inner.engine.handle_switch_mode(switch);
                    mode_changed = Some(inner.engine.input_mode());
                    out
                }
                KeyKind::Comma => inner.engine.handle_punctuation("、"),
                KeyKind::Period => inner.engine.handle_punctuation("。"),
                KeyKind::Exclaim => inner.engine.handle_punctuation("！"),
                KeyKind::Question => inner.engine.handle_punctuation("？"),
                KeyKind::Punctuation(s) => inner.engine.handle_punctuation(&s),
                KeyKind::ForgetCandidate => inner.engine.handle_forget_candidate(),
            }
        };
        if let Some(new_mode) = mode_changed {
            self.sync_conversion_compartment(new_mode);
        }

        if !outcome.consumed {
            if let (Some(context), Some(a)) = (pic, cleared) {
                apply_actions(self, context, vec![a])?;
            }
            setsuna_core::diagnostics::log("OnKeyDown not consumed");
            self.note_passthrough(vk);
            return Ok(FALSE);
        }

        if let Some(a) = cleared {
            outcome.actions.insert(0, a);
        }

        if let Some(context) = pic {
            let settled = {
                let mut inner = self.inner.borrow_mut();
                let wait = inner.engine.live_settle();
                inner.engine.settle_live(wait)
            };
            if !settled.is_empty() {
                setsuna_core::diagnostics::log("OnKeyDown: the conversion came in");
            }
            apply_actions(self, context, merge_settled(outcome.actions, settled))?;
            setsuna_core::diagnostics::log("OnKeyDown consumed with context");
            return Ok(TRUE);
        }
        setsuna_core::diagnostics::log("OnKeyDown consumed without context");
        Ok(BOOL::from(outcome.consumed))
    }

    /// Whether the IME eats `vk` (the `OnTestKeyDown` answer): what
    /// `key_down` will do with it.
    fn test_key_down(&self, pic: Option<&ITfContext>, vk: u32) -> bool {
        if self.selection_for(pic, vk).is_some() {
            return true;
        }
        if self.on_off_role(vk).is_some() || self.translate_key(vk) {
            return true;
        }
        if self.ctrl_conversion(vk).is_some() || self.ctrl_forget(vk) {
            return true;
        }
        if self.pastes_while_typing(pic, vk) {
            return true;
        }
        // Ctrl/Alt/Win never consumed — preserves Ctrl+C, Alt+Tab, Win shortcuts.
        if ctrl_down() || alt_down() || win_down() {
            return false;
        }
        if !self.inner.borrow().enabled {
            return false;
        }
        self.maybe_reload(false);
        let (starts, client_id) = {
            let inner = self.inner.borrow();
            let Some(kind) = classify_vk(
                vk,
                shift_down(),
                crate::keymap::layout_char(vk, shift_down()),
                &inner.symbols,
            ) else {
                return false;
            };
            if !inner.engine.would_consume(&kind) {
                return false;
            }
            (!inner.engine.is_active(), inner.client_id)
        };
        // a composition would start: not in a password field, as `key_down`
        // decides by the same field
        !(starts && pic.is_some_and(|c| takes_no_text(c) || field_at_caret(c, client_id).secret))
    }

    fn pastes_while_typing(&self, pic: Option<&ITfContext>, vk: u32) -> bool {
        pic.is_some()
            && pastes(vk, mods_down())
            && self
                .inner
                .try_borrow()
                .is_ok_and(|i| i.enabled && i.engine.is_active())
    }

    fn commit_before_a_paste(&self, context: &ITfContext, vk: u32) -> bool {
        let (outcome, hwnd) = {
            let Ok(mut inner) = self.inner.try_borrow_mut() else {
                return false;
            };
            let cleared = inner.engine.cancel_translate();
            let mut outcome = inner.engine.handle_enter();
            outcome.actions.splice(0..0, cleared);
            (outcome, inner.notify_hwnd)
        };
        let again = paste::Paste::of_the_focus(vk, mods_down());
        let rendered =
            apply_actions_with_status(self, context, outcome.actions).unwrap_or_else(|e| {
                setsuna_core::diagnostics::log(format!("commit before a paste failed: {e:?}"));
                false
            });
        let flags = unsafe { context.GetStatus() }.ok().map(|s| s.dwStaticFlags);
        if !paste_needs_replay(rendered, flags) {
            self.note_passthrough(vk);
            return false;
        }
        let waits = again.is_some_and(|p| p.send_later(hwnd));
        setsuna_core::diagnostics::log(format!(
            "a paste: what is typed is committed first, the key sent again: {waits}"
        ));
        waits
    }

    /// What `vk`, held with the modifiers down now, does to the mode, if it
    /// is one of the on / off keys.
    fn on_off_role(&self, vk: u32) -> Option<OnOff> {
        self.inner
            .try_borrow()
            .ok()?
            .on_off_keys
            .role(vk, mods_down())
    }

    fn translate_key(&self, vk: u32) -> bool {
        self.inner.try_borrow().ok().is_some_and(|i| {
            i.enabled && i.engine.is_active() && i.translate_keys.matches(vk, mods_down())
        })
    }

    fn selection_key(&self, vk: u32) -> Option<OnSelection> {
        let mods = mods_down();
        let inner = self.inner.try_borrow().ok()?;
        if !inner.enabled || inner.engine.is_active() {
            return None;
        }
        if inner.translate_keys.matches(vk, mods) && inner.engine.has_translator() {
            return Some(OnSelection::Translate);
        }
        let reconverts = vk == VK_CONVERT || vk == VK_SPACE && inner.space_reconverts;
        (reconverts && mods == Mods::default()).then_some(OnSelection::Reconvert)
    }

    fn selection_for(&self, pic: Option<&ITfContext>, vk: u32) -> Option<(OnSelection, String)> {
        let context = pic?;
        let on = self.selection_key(vk)?;
        if takes_no_text(context) {
            return None;
        }
        let client_id = self.inner.try_borrow().ok()?.client_id;
        let text = selected_text(context, client_id).or_else(|| {
            let window = edit_control::focused_without_a_document(context)?;
            let longest = 2 * LONGEST_SELECTION;
            edit_control::selected(window, longest)
                .or_else(|| edit_control::offered(window, longest))
        })?;
        can_be_reconverted(&text).then_some((on, text))
    }

    fn convert_selection(&self, context: &ITfContext, on: OnSelection, text: &str) -> Result<bool> {
        let client_id = self.inner.borrow().client_id;
        if self.take_app_context(context, client_id) {
            return Ok(false);
        }
        let outcome = {
            let mut inner = self.inner.borrow_mut();
            match on {
                OnSelection::Reconvert => inner.engine.reconvert(text),
                OnSelection::Translate => inner.engine.translate_selection_nonblocking(text),
            }
        };
        setsuna_core::diagnostics::log(format!(
            "selection len={} {on:?}: {}",
            text.chars().count(),
            outcome.consumed
        ));
        if outcome.consumed {
            if matches!(on, OnSelection::Translate) {
                arm_deferred(self);
            }
            apply_actions(self, context, outcome.actions)?;
        }
        Ok(outcome.consumed)
    }

    /// An on / off key was pressed: the user's choice, kept from then on
    /// in this field.
    fn switch_by_key(&self, role: OnOff, pic: Option<&ITfContext>) -> Result<BOOL> {
        let on = self.inner.borrow().enabled;
        let want = match role {
            OnOff::Toggle => !on,
            OnOff::On => true,
            OnOff::Off => false,
        };
        self.switch_to(want, pic);
        Ok(TRUE)
    }

    /// Ctrl+Delete while converting: forget or hide the candidate selected
    /// (otherwise the key is the app's).
    fn ctrl_forget(&self, vk: u32) -> bool {
        vk == 0x2E // VK_DELETE
            && ctrl_down()
            && !alt_down()
            && !win_down()
            && self.inner.borrow().engine.is_converting()
    }

    /// The F6–F10 form of Ctrl+U / I / O / P / T, while something is composed
    /// (otherwise the key is the app's shortcut).
    fn ctrl_conversion(&self, vk: u32) -> Option<setsuna_core::char_forms::Form> {
        if !ctrl_down() || alt_down() || win_down() {
            return None;
        }
        let inner = self.inner.borrow();
        if !inner.enabled || !inner.engine.is_active() {
            return None;
        }
        crate::keymap::ctrl_form(vk)
    }

    /// A key went to the app: forget the left context when it can change
    /// the text or move the caret. Called from both key paths; forgetting
    /// is idempotent.
    fn note_passthrough(&self, vk: u32) {
        if let Ok(mut inner) = self.inner.try_borrow_mut() {
            if !inner.engine.is_active() && breaks_context(vk, ctrl_down() || alt_down()) {
                inner.engine.forget_context();
            }
        }
    }

    fn note_typed_while_off(&self, vk: u32) {
        let held = ctrl_down() || alt_down() || win_down();
        let typed = match vk {
            _ if held => None,
            0x08 => Some('\u{8}'),
            _ => crate::keymap::layout_char(vk, shift_down()).filter(|c| !c.is_control()),
        };
        if typed.is_none() && !breaks_context(vk, held) {
            return;
        }
        if let Ok(mut inner) = self.inner.try_borrow_mut() {
            inner.engine.typed_while_off(typed);
        }
    }

    /// `kind` starts a composition: take the left context from the app's
    /// text before the caret (kept as it is when the app does not expose
    /// its text), and the kind of field. True when the field never takes
    /// IME input (a password): the key goes to the app.
    fn read_app_context(&self, context: &ITfContext, kind: &KeyKind) -> bool {
        let client_id = {
            let inner = self.inner.borrow();
            if inner.engine.is_active() || !inner.engine.would_consume(kind) {
                return false;
            }
            inner.client_id
        };
        if takes_no_text(context) {
            setsuna_core::diagnostics::log("the field takes no text");
            return true;
        }
        self.take_app_context(context, client_id)
    }

    fn take_app_context(&self, context: &ITfContext, client_id: u32) -> bool {
        let (mut text, field) = text_before_caret(context, client_id);
        let unread = text.as_ref().is_none_or(String::is_empty);
        if unread && !(field.secret || field.private || field.starts_off) {
            let window = edit_control::focused_without_a_document(context);
            text = window
                .and_then(|w| edit_control::text_before(w, CONTEXT_UNITS as usize))
                .or(text);
        }
        setsuna_core::diagnostics::log(match &text {
            Some(t) => format!("app context len={} field={field:?}", t.chars().count()),
            None => format!("app context unavailable field={field:?}"),
        });
        if field.secret {
            return true;
        }
        let mut inner = self.inner.borrow_mut();
        // a field that starts off (a URL, a number) the user turned on: as
        // a private one, its text neither read nor learned
        inner
            .engine
            .set_private_field(field.private || field.starts_off);
        inner.engine.set_app_context(text.as_deref());
        false
    }

    /// Turn the IME on or off, as the user asked (a key, the taskbar item).
    pub(crate) fn toggle_enabled(&self, pic: Option<&ITfContext>) -> Result<BOOL> {
        let on = self.inner.borrow().enabled;
        self.switch_to(!on, pic);
        Ok(TRUE)
    }

    /// Be `on` as the user asked: through the on / off compartment when
    /// there is one (its change comes back through `OnChange`, as one made
    /// by another program does), else directly. The field's start state
    /// no longer applies, in this field when it takes the focus again too.
    fn switch_to(&self, on: bool, pic: Option<&ITfContext>) {
        let (compartment, client_id, current) = {
            let mut inner = self.inner.borrow_mut();
            inner.auto_off = false;
            inner.quiet_mode_change = false;
            inner.switched_in = inner.focused;
            (
                inner.open_close.as_ref().map(|(c, _)| c.clone()),
                inner.client_id,
                inner.enabled,
            )
        };
        if on == current {
            return;
        }
        match compartment {
            Some(c) => {
                if crate::tsf::mode::write_open(&c, client_id, on).is_err() {
                    self.set_mode(on, pic);
                }
            }
            None => self.set_mode(on, pic),
        }
    }

    /// The input scopes of the field that took the focus were read
    /// (`check_field`): one that starts off (a URL, a number, a password)
    /// turns the IME off, quietly, unless the user switched in that field
    /// before (`chosen`); a text field after it turns it on again unless
    /// the user switched since. Nothing changes while composing.
    pub(crate) fn on_field(&self, starts_off: bool, chosen: bool) {
        let (compartment, client_id, on) = {
            let mut inner = self.inner.borrow_mut();
            if inner.engine.is_active() {
                return;
            }
            let want = if starts_off && chosen {
                return;
            } else if starts_off && inner.enabled {
                inner.auto_off = true;
                false
            } else if !starts_off && inner.auto_off {
                inner.auto_off = false;
                true
            } else {
                return;
            };
            if want == inner.enabled {
                return;
            }
            inner.quiet_mode_change = true;
            (
                inner.open_close.as_ref().map(|(c, _)| c.clone()),
                inner.client_id,
                want,
            )
        };
        setsuna_core::diagnostics::log(format!(
            "field starts the IME {}",
            if on { "on" } else { "off" }
        ));
        match compartment {
            Some(c) => {
                if crate::tsf::mode::write_open(&c, client_id, on).is_err() {
                    self.set_mode(on, None);
                }
            }
            None => self.set_mode(on, None),
        }
    }

    /// Be on or off: commit what is composed (pending romaji would vanish
    /// otherwise), forget the left context (text typed while off never
    /// reached it), show the mode on the taskbar and by the caret (not for
    /// the IME's own change at a field's start).
    pub(crate) fn set_mode(&self, on: bool, pic: Option<&ITfContext>) {
        let (actions, changed, quiet, converts, client_id, mode) = {
            let mut inner = self.inner.borrow_mut();
            let mode = inner.engine.input_mode();
            let quiet = std::mem::take(&mut inner.quiet_mode_change);
            let converts = inner.engine.has_client();
            if inner.enabled == on {
                (Vec::new(), false, quiet, converts, inner.client_id, mode)
            } else {
                let flush = inner.engine.handle_enter();
                inner.enabled = on;
                inner.engine.switched();
                (flush.actions, true, quiet, converts, inner.client_id, mode)
            }
        };
        tracing::info!("IME mode: enabled={on}");
        let context = pic
            .cloned()
            .or_else(|| crate::tsf::text_input_processor::focused_context(self));
        if let Some(context) = &context {
            if !actions.is_empty() {
                let _ = apply_actions(self, context, actions);
            }
        }
        let state = self.inner.borrow().mode.as_ref().map(|(s, _)| s.clone());
        if let Some(state) = state {
            state.converts.set(converts);
            state.set(on);
        }
        if changed && !quiet {
            let at = context
                .as_ref()
                .and_then(|c| selection_screen_rect(c, client_id));
            // shown with no borrow held (a window call may call back in),
            // then put back unless a new one took its place meanwhile
            let popup = self.inner.borrow_mut().mode_popup.take();
            if let Some(mut popup) = popup {
                popup.show(on, mode, converts, at);
                let mut inner = self.inner.borrow_mut();
                if inner.mode_popup.is_none() {
                    inner.mode_popup = Some(popup);
                }
            }
        }
    }

    /// Update the thread's `GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION`
    /// compartment and language-bar indicator when a key switches `InputMode`.
    pub(crate) fn sync_conversion_compartment(&self, mode: setsuna_core::char_forms::InputMode) {
        let (compartment, client_id, state) = {
            let inner = self.inner.borrow();
            (
                inner.conversion_mode.as_ref().map(|(c, _)| c.clone()),
                inner.client_id,
                inner.mode.as_ref().map(|(s, _)| s.clone()),
            )
        };
        if let Some(state) = state {
            state.set_input_mode(mode);
        }
        if let Some(c) = compartment {
            if crate::tsf::mode::read_conversion(&c) != Some(mode) {
                let _ = crate::tsf::mode::write_conversion(&c, client_id, mode);
            }
        }
    }

    /// Apply a conversion-mode change (from `GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION`
    /// or host API) while preserving and re-rendering any uncommitted buffer in-place.
    pub(crate) fn set_conversion_mode(
        &self,
        mode: setsuna_core::char_forms::InputMode,
        pic: Option<&ITfContext>,
    ) {
        let (actions, state) = {
            let mut inner = self.inner.borrow_mut();
            let state = inner.mode.as_ref().map(|(s, _)| s.clone());
            if inner.engine.input_mode() == mode {
                (Vec::new(), state)
            } else {
                (inner.engine.set_input_mode(mode), state)
            }
        };
        if let Some(state) = state {
            state.set_input_mode(mode);
        }
        if !actions.is_empty() {
            let context = pic
                .cloned()
                .or_else(|| crate::tsf::text_input_processor::focused_context(self));
            if let Some(context) = &context {
                let _ = apply_actions(self, context, actions);
            }
        }
    }
}

fn paste_needs_replay(rendered: bool, flags: Option<u32>) -> bool {
    !rendered || flags.is_none_or(|flags| flags & TF_SS_TRANSITORY != 0)
}

fn pastes(vk: u32, mods: Mods) -> bool {
    !mods.alt && !mods.win && (mods.ctrl && vk == 0x56 || mods.shift && !mods.ctrl && vk == 0x2D)
}

fn mods_down() -> Mods {
    Mods {
        ctrl: ctrl_down(),
        shift: shift_down(),
        alt: alt_down(),
        win: win_down(),
    }
}

fn shift_down() -> bool {
    use windows::Win32::UI::Input::KeyboardAndMouse::GetKeyState;
    unsafe { GetKeyState(0x10) < 0 }
}

fn ctrl_down() -> bool {
    use windows::Win32::UI::Input::KeyboardAndMouse::GetKeyState;
    unsafe { GetKeyState(0x11) < 0 }
}

fn alt_down() -> bool {
    use windows::Win32::UI::Input::KeyboardAndMouse::GetKeyState;
    unsafe { GetKeyState(0x12) < 0 }
}

fn win_down() -> bool {
    use windows::Win32::UI::Input::KeyboardAndMouse::GetKeyState;
    unsafe { GetKeyState(0x5B) < 0 || GetKeyState(0x5C) < 0 }
}

/// A key's actions and those of the conversion it asked for, taken in while
/// it was handled (`settle_live`): the conversion's preedit stands for the
/// key's, and the last of the conversions' for those before it (a prefix's
/// and the whole reading's both came), so the text is edited once; what the
/// key committed before it stays.
fn merge_settled(mut actions: Vec<Action>, settled: Vec<Action>) -> Vec<Action> {
    let mut settled_once: Vec<Action> = Vec::with_capacity(settled.len());
    for a in settled {
        if matches!(a, Action::UpdatePreedit { .. }) {
            settled_once.retain(|b| !matches!(b, Action::UpdatePreedit { .. }));
        }
        settled_once.push(a);
    }
    let settled = settled_once;
    if settled
        .iter()
        .any(|a| matches!(a, Action::UpdatePreedit { .. }))
    {
        let from = actions
            .iter()
            .rposition(|a| matches!(a, Action::Commit { .. } | Action::EndComposition))
            .map_or(0, |i| i + 1);
        let mut i = 0;
        actions.retain(|a| {
            let keep = i < from || !matches!(a, Action::UpdatePreedit { .. });
            i += 1;
            keep
        });
    }
    actions.extend(settled);
    actions
}

pub(crate) fn apply_actions(
    service: &SetsunaTextService_Impl,
    context: &ITfContext,
    actions: Vec<Action>,
) -> Result<()> {
    apply_actions_with_status(service, context, actions).map(|_| ())
}

fn apply_actions_with_status(
    service: &SetsunaTextService_Impl,
    context: &ITfContext,
    actions: Vec<Action>,
) -> Result<bool> {
    setsuna_core::diagnostics::log(format!("apply_actions n={}", actions.len()));
    // Split: edit-session-bound actions vs candidate-window-bound actions.
    // The edit session needs synchronous TSF access (TF_ES_SYNC); candidate
    // window operations are plain Win32 and run afterwards.
    //
    // Additionally: drop `UpdatePreedit` actions whose text matches the
    // last one we rendered. Some TSF hosts repaint the composition on
    // every SetText even when the content is identical, which is visible
    // flicker. Commit/End actions are never dropped (they change
    // composition lifetime, not just the rendered text).
    //
    // As the fcitx5 panel draws them: a conversion on screen (the candidate
    // window or an F6–F10 form) is one focused segment, set apart from
    // typing; while typing with the caret moved off the end, the caret is
    // shown where it is (and a move alone is not a no-op).
    let (converting, caret, marks) = {
        let inner = service.inner.borrow();
        (
            inner.engine.is_converting(),
            inner.engine.caret(),
            inner.engine.pinned_indices(),
        )
    };
    let preedit_key = |text: &str| preedit_key(text, caret);
    let mut edit_actions: Vec<Action> = Vec::with_capacity(actions.len());
    let mut window_actions: Vec<Action> = Vec::new();
    {
        let last = service.inner.borrow().last_preedit.clone();
        let mut running_last = last;
        for a in actions {
            let a = match a {
                Action::UpdatePreedit { text } if converting && !text.is_empty() => {
                    Action::UpdateSegments {
                        segments: vec![text],
                        focus: 0,
                    }
                }
                other => other,
            };
            match a {
                Action::ShowCandidates { .. }
                | Action::ShowSegmentCandidates { .. }
                | Action::HideCandidates
                | Action::ShowSuggestions { .. }
                | Action::Status { .. } => window_actions.push(a),
                Action::UpdatePreedit { ref text } if preedit_key(text) == running_last => {
                    // No-op — skip.
                }
                Action::UpdatePreedit { ref text } => {
                    running_last = preedit_key(text);
                    edit_actions.push(a);
                }
                Action::UpdateSegments {
                    ref segments,
                    focus,
                } => {
                    let key = segments_key(segments, focus);
                    if key != running_last {
                        running_last = key;
                        edit_actions.push(a);
                    }
                }
                Action::Commit { .. } | Action::EndComposition => {
                    running_last.clear();
                    edit_actions.push(a);
                }
                _ => edit_actions.push(a),
            }
        }
    }

    let (client_id, candidate_window) = {
        let inner = service.inner.borrow();
        (inner.client_id, inner.candidate_window.clone())
    };
    let edit_actions = after_late(service.take_late(context), edit_actions);
    let drawing = Drawing::new(service, context, edit_actions, caret)?;
    // whether the session ran: a preedit it never drew is no reason to skip
    // the same one next time
    let mut rendered = true;
    let mut refused = false;
    if !drawing.actions.is_empty() {
        let started = std::time::Instant::now();
        unsafe {
            let hr = context.RequestEditSession(
                client_id,
                &drawing.session,
                TF_ES_SYNC | TF_ES_READWRITE,
            )?;
            if hr.is_err() {
                rendered = false;
                refused = hr == TF_E_SYNCHRONOUS;
                tracing::warn!("RequestEditSession failed: {:?}", hr);
                setsuna_core::diagnostics::log(format!("RequestEditSession failed: {hr:?}"));
            } else {
                setsuna_core::diagnostics::log(format!(
                    "RequestEditSession OK: {hr:?} in {:.2} ms",
                    started.elapsed().as_secs_f64() * 1000.0
                ));
            }
        }
    }
    drawing.keep(service, rendered);
    if drawing.panicked.get() {
        // the session ended the composition; the engine drops it too
        service.recover(Some(context));
        return Err(E_FAIL.into());
    }
    let composition_cell = drawing.composition.clone();
    if refused {
        draw_late(service, context, client_id, drawing.actions);
    }

    let (active, typing) = {
        let inner = service.inner.borrow();
        (
            inner.engine.is_active(),
            inner.engine.is_active() && !inner.engine.is_converting(),
        )
    };
    let shows_or_hides = |actions: &[Action]| {
        actions.iter().any(|a| {
            matches!(
                a,
                Action::ShowCandidates { .. }
                    | Action::ShowSegmentCandidates { .. }
                    | Action::ShowSuggestions { .. }
                    | Action::HideCandidates
            )
        })
    };
    let window_up = candidate_window
        .as_ref()
        .is_some_and(|cw| cw.borrow().is_visible());
    // typing without live conversion: its conversions beside the kana, or
    // none (unless the list was opened or closed just now)
    if typing
        && !window_actions
            .iter()
            .any(|a| matches!(a, Action::ShowCandidates { .. } | Action::HideCandidates))
    {
        let (list, coming) = {
            let inner = service.inner.borrow();
            (
                inner.engine.suggestions(),
                inner.engine.suggestions_coming(),
            )
        };
        if !list.is_empty() {
            window_actions.push(Action::ShowSuggestions { list });
        } else if !coming
            && candidate_window
                .as_ref()
                .is_some_and(|cw| cw.borrow().is_suggesting())
        {
            window_actions.push(Action::HideCandidates);
        }
    } else if !active && window_up && !shows_or_hides(&window_actions) {
        // nothing composed any more (committed, cancelled): no window
        // (the suggestions, a list) stays up after it
        window_actions.push(Action::HideCandidates);
    }

    if let Some(cw) = candidate_window {
        let anchor = |at: i32| current_caret_screen_rect(context, client_id, &composition_cell, at);
        for a in window_actions {
            match a {
                Action::ShowCandidates { list, selected } => {
                    // `None` keeps the previous position: only when the
                    // caret query actually returned a rect
                    let at = anchor(0);
                    cw.borrow_mut().set_marks(&marks);
                    cw.borrow_mut().show(&list, selected, at);
                }
                Action::ShowSegmentCandidates { list, selected, at } => {
                    // under the focused segment
                    let at = anchor(at as i32);
                    cw.borrow_mut().set_marks(&marks);
                    cw.borrow_mut().show(&list, selected, at);
                }
                Action::HideCandidates => {
                    cw.borrow_mut().hide();
                }
                Action::ShowSuggestions { list } => {
                    let at = anchor(0);
                    cw.borrow_mut().show_suggestions(&list, at);
                }
                Action::Status { text } => {
                    cw.borrow_mut().set_status(&text);
                }
                _ => {}
            }
        }
    }

    Ok(rendered)
}

struct Drawing {
    actions: Vec<Action>,
    caret: Option<usize>,
    composition: Rc<RefCell<Option<ITfComposition>>>,
    preedit_attrs: Rc<Cell<bool>>,
    panicked: Rc<Cell<bool>>,
    session: ITfEditSession,
}

impl Drawing {
    fn new(
        service: &SetsunaTextService_Impl,
        context: &ITfContext,
        actions: Vec<Action>,
        caret: Option<usize>,
    ) -> Result<Self> {
        let sink: ITfCompositionSink = service.cast_interface()?;
        let inner = service.inner.borrow();
        let composition = Rc::new(RefCell::new(inner.composition.clone()));
        let preedit_attrs = Rc::new(Cell::new(inner.preedit_attrs));
        let session = ActionEditSession::new(
            context.clone(),
            actions.clone(),
            composition.clone(),
            sink,
            (inner.atom_input, inner.atom_converted, inner.atom_uncertain),
            caret,
            preedit_attrs.clone(),
        );
        Ok(Self {
            actions,
            caret,
            composition,
            preedit_attrs,
            panicked: session.panicked.clone(),
            session: session.into(),
        })
    }

    fn keep(&self, service: &SetsunaTextService_Impl, rendered: bool) {
        let mut inner = service.inner.borrow_mut();
        inner.composition = self.composition.borrow().clone();
        inner.preedit_attrs = self.preedit_attrs.get() && inner.composition.is_some();
        if !rendered {
            inner.last_preedit.clear();
            return;
        }
        for a in &self.actions {
            match a {
                Action::UpdatePreedit { text } => {
                    inner.last_preedit = preedit_key(text, self.caret)
                }
                Action::UpdateSegments { segments, focus } => {
                    inner.last_preedit = segments_key(segments, *focus)
                }
                Action::Commit { .. } | Action::EndComposition => inner.last_preedit.clear(),
                _ => {}
            }
        }
    }
}

fn after_late(late: Vec<Action>, actions: Vec<Action>) -> Vec<Action> {
    if late.is_empty() {
        return actions;
    }
    let mut all = late;
    all.extend(actions);
    let last = all.iter().rposition(|a| {
        matches!(
            a,
            Action::UpdatePreedit { .. }
                | Action::UpdateSegments { .. }
                | Action::Commit { .. }
                | Action::EndComposition
        )
    });
    let mut i = 0;
    all.retain(|a| {
        let overdrawn = last.is_some_and(|last| i < last)
            && matches!(
                a,
                Action::UpdatePreedit { .. }
                    | Action::UpdateSegments { .. }
                    | Action::MarkUncertain { .. }
            );
        i += 1;
        !overdrawn
    });
    all
}

#[implement(ITfEditSession)]
struct LateSession {
    service: *const SetsunaTextService_Impl,
    _held: IUnknown,
    context: ITfContext,
}

impl ITfEditSession_Impl for LateSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        let service = unsafe { &*self.service };
        service.guarded("late edit", Some(&self.context), Err(E_FAIL.into()), || {
            let actions = service.take_late(&self.context);
            if actions.is_empty() {
                return Ok(());
            }
            let caret = service.inner.borrow().engine.caret();
            let drawing = Drawing::new(service, &self.context, actions, caret)?;
            let done = unsafe { drawing.session.DoEditSession(ec) };
            drawing.keep(service, done.is_ok());
            setsuna_core::diagnostics::log(format!("late edit: {done:?}"));
            if drawing.panicked.get() {
                service.recover(Some(&self.context));
            }
            done
        })
    }
}

fn draw_late(
    service: &SetsunaTextService_Impl,
    context: &ITfContext,
    client_id: u32,
    actions: Vec<Action>,
) {
    let Ok(held) = service.cast_interface::<IUnknown>() else {
        return;
    };
    service.inner.borrow_mut().late = Some((context.clone(), actions));
    let session: ITfEditSession = LateSession {
        service,
        _held: held,
        context: context.clone(),
    }
    .into();
    let asked =
        unsafe { context.RequestEditSession(client_id, &session, TF_ES_ASYNC | TF_ES_READWRITE) };
    setsuna_core::diagnostics::log(format!("late edit asked for: {asked:?}"));
    if !asked.is_ok_and(|session| session.is_ok()) {
        if let Ok(mut inner) = service.inner.try_borrow_mut() {
            inner.late = None;
        }
    }
}

impl SetsunaTextService_Impl {
    fn take_late(&self, context: &ITfContext) -> Vec<Action> {
        let Ok(mut inner) = self.inner.try_borrow_mut() else {
            return Vec::new();
        };
        match inner.late.take() {
            Some((c, actions)) if c == *context => actions,
            other => {
                inner.late = other;
                Vec::new()
            }
        }
    }
}

pub(crate) fn takes_no_text(context: &ITfContext) -> bool {
    let read_only = unsafe { context.GetStatus() }
        .is_ok_and(|status| status.dwDynamicFlags & TF_SD_READONLY != 0);
    read_only
        || context
            .cast::<ITfCompartmentMgr>()
            .is_ok_and(|compartments| {
                [
                    GUID_COMPARTMENT_KEYBOARD_DISABLED,
                    GUID_COMPARTMENT_EMPTYCONTEXT,
                ]
                .iter()
                .any(|guid| {
                    unsafe { compartments.GetCompartment(guid) }
                        .is_ok_and(|c| crate::tsf::mode::read_open(&c) == Some(true))
                })
            })
}

fn preedit_key(text: &str, caret: Option<usize>) -> String {
    match caret {
        Some(c) => format!("{text}\u{1}{c}"),
        None => text.to_string(),
    }
}

/// The `last_preedit` key of a segmented preedit: its text and focus, so a
/// focus move is not skipped as a no-op.
fn segments_key(segments: &[String], focus: usize) -> String {
    format!("{}\u{0}{focus}", segments.concat())
}

/// A rect `GetTextExt` returned, unless it is empty (the app gave none).
fn screen_rect(r: windows::Win32::Foundation::RECT) -> Option<Rect> {
    (r.left != 0 || r.top != 0 || r.right != 0 || r.bottom != 0).then_some(Rect {
        left: r.left,
        top: r.top,
        right: r.right,
        bottom: r.bottom,
    })
}

/// Query the composition's on-screen rect, from UTF-16 offset `offset` of
/// the preedit on, so the candidate window can place itself by it (below
/// it, or above near the bottom of the screen). Returns `None` if any step
/// fails — the window then keeps its last position.
fn current_caret_screen_rect(
    context: &ITfContext,
    client_id: u32,
    composition: &Rc<RefCell<Option<ITfComposition>>>,
    offset: i32,
) -> Option<Rect> {
    // We need a ReadOnly edit session to call GetTextExt. Define a small
    // one-shot session that captures the result into a shared slot.
    struct ExtSession {
        composition: Rc<RefCell<Option<ITfComposition>>>,
        context: ITfContext,
        offset: i32,
        result: Rc<Cell<Option<Rect>>>,
    }
    #[implement(ITfEditSession)]
    struct Sess(ExtSession);
    impl ITfEditSession_Impl for Sess_Impl {
        fn DoEditSession(&self, ec: u32) -> Result<()> {
            crate::guard::catch("caret rect", Err(E_FAIL.into()), || unsafe {
                let comp = self.0.composition.borrow();
                let Some(composition) = comp.as_ref() else {
                    return Ok(());
                };
                let range = composition.GetRange()?;
                if self.0.offset > 0 {
                    let mut moved = 0i32;
                    range.ShiftStart(ec, self.0.offset, &mut moved, core::ptr::null())?;
                }
                let view = self.0.context.GetActiveView()?;
                let mut rect = windows::Win32::Foundation::RECT::default();
                let mut clipped = BOOL::default();
                view.GetTextExt(ec, &range, &mut rect, &mut clipped)?;
                self.0.result.set(screen_rect(rect));
                Ok(())
            })
        }
    }

    let result: Rc<Cell<Option<Rect>>> = Rc::new(Cell::new(None));
    let session = Sess(ExtSession {
        composition: composition.clone(),
        context: context.clone(),
        offset,
        result: result.clone(),
    });
    let edit_session: ITfEditSession = session.into();
    unsafe {
        let _ = context.RequestEditSession(client_id, &edit_session, TF_ES_SYNC | TF_ES_READ);
    }
    result.get()
}

/// Where the selection (the caret) is on screen, for a notice to sit by it.
fn selection_screen_rect(context: &ITfContext, client_id: u32) -> Option<Rect> {
    struct ReadSelection {
        context: ITfContext,
        result: Rc<Cell<Option<Rect>>>,
    }
    #[implement(ITfEditSession)]
    struct Sess(ReadSelection);
    impl ITfEditSession_Impl for Sess_Impl {
        fn DoEditSession(&self, ec: u32) -> Result<()> {
            crate::guard::catch("selection rect", Err(E_FAIL.into()), || unsafe {
                let Some(range) = selection(&self.0.context, ec)? else {
                    return Ok(());
                };
                let view = self.0.context.GetActiveView()?;
                let mut rect = windows::Win32::Foundation::RECT::default();
                let mut clipped = BOOL::default();
                view.GetTextExt(ec, &range, &mut rect, &mut clipped)?;
                self.0.result.set(screen_rect(rect));
                Ok(())
            })
        }
    }
    let result: Rc<Cell<Option<Rect>>> = Rc::new(Cell::new(None));
    let session: ITfEditSession = Sess(ReadSelection {
        context: context.clone(),
        result: result.clone(),
    })
    .into();
    unsafe {
        let _ = context.RequestEditSession(client_id, &session, TF_ES_SYNC | TF_ES_READ);
    }
    result.get()
}

/// The default selection's range (the caret).
unsafe fn selection(context: &ITfContext, ec: u32) -> Result<Option<ITfRange>> {
    let mut sel = [TF_SELECTION::default()];
    let mut fetched = 0u32;
    context.GetSelection(ec, TF_DEFAULT_SELECTION, &mut sel, &mut fetched)?;
    Ok(core::mem::ManuallyDrop::take(&mut sel[0].range))
}

fn selected_text(context: &ITfContext, client_id: u32) -> Option<String> {
    struct ReadSelected {
        context: ITfContext,
        result: Rc<RefCell<Option<String>>>,
    }
    #[implement(ITfEditSession)]
    struct Sess(ReadSelected);
    impl ITfEditSession_Impl for Sess_Impl {
        fn DoEditSession(&self, ec: u32) -> Result<()> {
            crate::guard::catch("selected text", Err(E_FAIL.into()), || unsafe {
                let Some(range) = selection(&self.0.context, ec)? else {
                    return Ok(());
                };
                if range.IsEmpty(ec)?.as_bool()
                    || field_of(&input_scopes(&self.0.context, ec, &range)).secret
                {
                    return Ok(());
                }
                let mut buf = [0u16; 2 * LONGEST_SELECTION + 1];
                let mut n = 0u32;
                range.GetText(ec, 0, &mut buf, &mut n)?;
                *self.0.result.borrow_mut() = buf
                    .get(..n as usize)
                    .filter(|b| b.len() < buf.len())
                    .and_then(|b| String::from_utf16(b).ok());
                Ok(())
            })
        }
    }
    let result: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    let session: ITfEditSession = Sess(ReadSelected {
        context: context.clone(),
        result: result.clone(),
    })
    .into();
    let _ = unsafe { context.RequestEditSession(client_id, &session, TF_ES_SYNC | TF_ES_READ) };
    result.take()
}

/// UTF-16 units of the app's text read before the caret: the engine bridge
/// keeps the last 80 chars of it.
const CONTEXT_UNITS: i32 = 160;

/// The input scopes of the field at `range` (`GUID_PROP_INPUTSCOPE`), as
/// Mozc reads them (`win32/tip/tip_range_util.cc`).
unsafe fn input_scopes(context: &ITfContext, ec: u32, range: &ITfRange) -> Vec<InputScope> {
    let Ok(prop) = context.GetAppProperty(&GUID_PROP_INPUTSCOPE) else {
        return Vec::new();
    };
    let Ok(value) = prop.GetValue(ec, range) else {
        return Vec::new();
    };
    let Ok(scope) = IUnknown::try_from(&value).and_then(|u| u.cast::<ITfInputScope>()) else {
        return Vec::new();
    };
    let mut ptr: *mut InputScope = core::ptr::null_mut();
    let mut count = 0u32;
    if scope.GetInputScopes(&mut ptr, &mut count).is_err() || ptr.is_null() {
        return Vec::new();
    }
    let out = core::slice::from_raw_parts(ptr, count as usize).to_vec();
    windows::Win32::System::Com::CoTaskMemFree(Some(ptr as *const core::ffi::c_void));
    out
}

/// What a field's input scopes make it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Field {
    /// Marked private: no context, no rewrite, nothing learned.
    pub private: bool,
    /// Starts with the IME off, as Mozc's `tip_input_mode_manager` does
    /// (an e-mail address, a number, a phone number, a time, half-width
    /// alphanumerics): the user may turn it on there. Not a URL's, a field
    /// like any other: a browser's address bar is one (Firefox's for an
    /// input method it does not know), where a search is typed in Japanese.
    pub starts_off: bool,
    /// A password or a PIN: the IME never composes there (it starts off
    /// too, and keys go to the app even when the user turns it on).
    pub secret: bool,
}

fn field_of(scopes: &[InputScope]) -> Field {
    let secret = scopes.iter().any(|s| {
        matches!(
            *s,
            IS_PASSWORD | IS_NUMERIC_PASSWORD | IS_NUMERIC_PIN | IS_ALPHANUMERIC_PIN
        )
    });
    let starts_off = secret
        || scopes.iter().any(|s| {
            matches!(
                *s,
                IS_EMAIL_USERNAME
                    | IS_EMAIL_SMTPEMAILADDRESS
                    | IS_NUMBER
                    | IS_DIGITS
                    | IS_TELEPHONE_FULLTELEPHONENUMBER
                    | IS_TIME_FULLTIME
                    | IS_ALPHANUMERIC_HALFWIDTH
            )
        });
    Field {
        private: secret || scopes.contains(&IS_PRIVATE),
        starts_off,
        secret,
    }
}

/// The field at the caret (`field_of` its input scopes): read in a
/// synchronous session, `Field::default()` when it cannot be.
fn field_at_caret(context: &ITfContext, client_id: u32) -> Field {
    let field = Rc::new(Cell::new(None));
    let session: ITfEditSession = ReadField {
        context: context.clone(),
        field: field.clone(),
        post_to: None,
        chosen: false,
    }
    .into();
    let _ = unsafe { context.RequestEditSession(client_id, &session, TF_ES_SYNC | TF_ES_READ) };
    field.get().unwrap_or_default()
}

/// The field that took the focus: read when the app allows (at once or a
/// little later), and posted to the service's notify window, whose
/// `on_field` turns the IME off for a field that starts so.
pub(crate) fn check_field(service: &SetsunaTextService_Impl, context: &ITfContext) {
    let (client_id, hwnd, chosen) = match service.inner.try_borrow_mut() {
        Ok(mut inner) => {
            inner.focused = context.as_raw() as usize;
            (
                inner.client_id,
                inner.notify_hwnd,
                inner.switched_in == inner.focused,
            )
        }
        Err(_) => return,
    };
    if hwnd.0 as usize == 0 {
        return;
    }
    let session: ITfEditSession = ReadField {
        context: context.clone(),
        field: Rc::new(Cell::new(None)),
        post_to: Some(hwnd.0 as isize),
        chosen,
    }
    .into();
    let _ = unsafe {
        context.RequestEditSession(client_id, &session, TF_ES_ASYNCDONTCARE | TF_ES_READ)
    };
}

/// Reads the field at the caret; posts `WM_APP_FIELD` when `post_to` is set
/// (with `chosen`: the user switched the IME in this field before).
#[implement(ITfEditSession)]
struct ReadField {
    context: ITfContext,
    field: Rc<Cell<Option<Field>>>,
    post_to: Option<isize>,
    chosen: bool,
}

impl ITfEditSession_Impl for ReadField_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        crate::guard::catch("read field", Err(E_FAIL.into()), || unsafe {
            let Some(range) = selection(&self.context, ec)? else {
                return Ok(());
            };
            let field = field_of(&input_scopes(&self.context, ec, &range));
            self.field.set(Some(field));
            if let Some(hwnd) = self.post_to {
                let _ = PostMessageW(
                    windows::Win32::Foundation::HWND(hwnd as *mut core::ffi::c_void),
                    crate::globals::WM_APP_FIELD,
                    WPARAM(usize::from(field.starts_off) | usize::from(self.chosen) << 1),
                    LPARAM(0),
                );
            }
            Ok(())
        })
    }
}

/// The app's text before the caret, at most `CONTEXT_UNITS` UTF-16 units
/// of it (`None` when the app does not let us read it, or the field is a
/// password's, private or off at the start: its text is not read at all),
/// and what the field is (`field_of`), also when its text cannot be read
/// (a password field may refuse it: it is no less a password field).
fn text_before_caret(context: &ITfContext, client_id: u32) -> (Option<String>, Field) {
    struct ReadBefore {
        context: ITfContext,
        result: Rc<RefCell<Option<String>>>,
        field: Rc<Cell<Field>>,
    }
    #[implement(ITfEditSession)]
    struct Sess(ReadBefore);
    impl ITfEditSession_Impl for Sess_Impl {
        fn DoEditSession(&self, ec: u32) -> Result<()> {
            crate::guard::catch("text before caret", Err(E_FAIL.into()), || unsafe {
                let Some(range) = selection(&self.0.context, ec)? else {
                    return Ok(());
                };
                let field = field_of(&input_scopes(&self.0.context, ec, &range));
                self.0.field.set(field);
                if field.secret || field.private || field.starts_off {
                    return Ok(());
                }
                let read = || -> Result<String> {
                    range.Collapse(ec, TF_ANCHOR_START)?;
                    let mut moved = 0i32;
                    range.ShiftStart(ec, -CONTEXT_UNITS, &mut moved, core::ptr::null())?;
                    let mut buf = [0u16; CONTEXT_UNITS as usize];
                    let mut n = 0u32;
                    range.GetText(ec, 0, &mut buf, &mut n)?;
                    let text = String::from_utf16_lossy(&buf[..(n as usize).min(buf.len())]);
                    // a surrogate pair cut at the start
                    Ok(text.trim_start_matches('\u{FFFD}').to_string())
                };
                // text the app does not give: none, the field as read
                *self.0.result.borrow_mut() = read().ok();
                Ok(())
            })
        }
    }

    let result: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    let field = Rc::new(Cell::new(Field::default()));
    let session: ITfEditSession = Sess(ReadBefore {
        context: context.clone(),
        result: result.clone(),
        field: field.clone(),
    })
    .into();
    let hr = unsafe { context.RequestEditSession(client_id, &session, TF_ES_SYNC | TF_ES_READ) };
    if hr.is_err() {
        return (None, Field::default());
    }
    (result.take(), field.get())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_settled_conversion_stands_for_the_keys_preedit() {
        let pre = |t: &str| Action::UpdatePreedit { text: t.into() };
        let commit = |t: &str| Action::Commit { text: t.into() };
        assert_eq!(
            merge_settled(vec![pre("きしゃ")], vec![pre("記者")]),
            vec![pre("記者")]
        );
        // what the key committed stays, before the new composition's
        assert_eq!(
            merge_settled(vec![commit("今日は。"), pre("あ")], vec![pre("亜")]),
            vec![commit("今日は。"), pre("亜")]
        );
        // nothing came in: the key's as they were
        assert_eq!(
            merge_settled(vec![pre("きしゃ")], vec![]),
            vec![pre("きしゃ")]
        );
        // a prefix's conversion and the whole reading's: the last one
        assert_eq!(
            merge_settled(vec![pre("きしゃの")], vec![pre("記者の"), pre("汽車の")]),
            vec![pre("汽車の")]
        );
    }

    #[test]
    fn character_keys_are_logged_without_their_code() {
        // A, Z, 0, 9, numpad 5, ";", "[", "\\" (JIS)
        for vk in [0x41, 0x5A, 0x30, 0x39, 0x65, 0xBA, 0xDB, 0xE2] {
            assert_eq!(key_for_log(vk), "char", "{vk:#x}");
        }
        // Enter, Space, Backspace, an arrow, F7, Shift, ImeOn
        for vk in [0x0D, 0x20, 0x08, 0x25, 0x76, 0x10, 0x16] {
            assert_eq!(key_for_log(vk), format!("{vk:#x}"));
        }
    }

    #[test]
    fn a_synchronous_document_commit_lets_the_original_paste_through() {
        assert!(!paste_needs_replay(true, Some(0)));
        assert!(paste_needs_replay(true, Some(TF_SS_TRANSITORY)));
        assert!(paste_needs_replay(false, Some(0)));
        assert!(paste_needs_replay(true, None));
    }

    #[test]
    fn keys_that_edit_or_move_break_the_context() {
        for vk in [0x0D, 0x09, 0x20, 0x08, 0x2E, 0x25, 0x28, 0x24, 0x23, 0x21] {
            assert!(breaks_context(vk, false), "{vk:#x}");
        }
        // Ctrl+V pastes, Ctrl+Z undoes
        assert!(breaks_context(0x56, true));
        assert!(breaks_context(0x5A, true));
    }

    #[test]
    fn modifiers_escape_function_keys_and_copy_do_not() {
        for vk in [0x10, 0x11, 0x12, 0xA0, 0x5B, 0x1B, 0x70, 0x7B] {
            assert!(!breaks_context(vk, false), "{vk:#x}");
        }
        assert!(!breaks_context(0x43, true)); // Ctrl+C
        assert!(!breaks_context(0x11, true)); // Ctrl itself
    }

    #[test]
    fn a_url_field_is_any_other_a_password_field_never_composes() {
        // a browser's address bar
        assert_eq!(field_of(&[IS_URL]), Field::default());
        let email = field_of(&[IS_EMAIL_SMTPEMAILADDRESS]);
        assert!(email.starts_off && !email.secret && !email.private);
        let password = field_of(&[IS_PASSWORD]);
        assert!(password.starts_off && password.secret && password.private);
        let pin = field_of(&[IS_DEFAULT, IS_NUMERIC_PIN]);
        assert!(pin.secret);
        let text = field_of(&[IS_DEFAULT]);
        assert_eq!(text, Field::default());
        let private = field_of(&[IS_PRIVATE]);
        assert!(private.private && !private.starts_off);
        assert_eq!(field_of(&[]), Field::default());
    }
}
