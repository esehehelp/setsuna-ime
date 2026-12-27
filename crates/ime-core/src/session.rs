//! One IME session: the `EngineBridge` plus what the frontend should show.
//!
//! The bridge answers each key with `Action`s meant to be applied in order
//! (TSF edit sessions). The fcitx5 addon and the Android keyboard instead
//! render a state: text to commit, a preedit and a candidate list. `Session`
//! folds the actions into a [`View`] the frontend reads after every call and
//! renders whole. Keys come in as X keysyms ([`crate::keysym`]).
//!
//! A frontend keeps one session for all input contexts: only the focused
//! one composes, and the composition is committed when it loses focus
//! ([`Session::flush`]), so a context never inherits another's.

use std::collections::BTreeMap;

use crate::char_forms::annotation;
pub use crate::char_forms::InputMode;
use crate::config::Config;
use crate::engine_bridge::{Action, EngineBridge, KeyKind, KeyOutcome};
use crate::engine_client::EngineClient;
use crate::learning::Learning;
use crate::rewrite_client::RewriteClient;

use crate::keysym::{self as keys, Key};

/// What the frontend shows after a call.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct View {
    /// Text to commit, in order, before the preedit is shown. Only the
    /// commits of the last call.
    pub commits: Vec<String>,
    /// The preedit cut into segments: one while typing, several in segment
    /// editing. Empty when there is no composition.
    pub preedit: Vec<String>,
    /// The segment being edited (drawn highlighted), in segment editing.
    pub focus: Option<usize>,
    /// The open candidate list, empty when it is closed.
    pub candidates: Vec<String>,
    /// A note per candidate (`[全] カタカナ`), empty for none.
    pub comments: Vec<String>,
    /// The caret as a char offset into the preedit, when typing with it
    /// moved off the end.
    pub caret: Option<usize>,
    /// The reading being converted (the panel's heading), empty while
    /// typing.
    pub reading: String,
    /// The F6–F10 form shown, as (its name, its key).
    pub form: Option<(&'static str, &'static str)>,
    /// Conversions of what is typed, for the suggestion window beside the
    /// kana preedit; empty while converting.
    pub suggestions: Vec<String>,
    pub suggestion_comments: Vec<String>,
    /// The highlighted candidate.
    pub selected: usize,
    /// A line under the open candidate list (書き直し中…, a rewrite's
    /// failure, a candidate forgotten); empty for none.
    pub status: String,
    pub marks: Vec<(usize, usize)>,
}

/// What the focused field is, from fcitx5's capability flags or Android's
/// input type (the input scopes on Windows).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Field {
    Normal,
    /// No context, no rewrite, nothing learned.
    Private,
    /// Direct input: an e-mail address, a number, a password, ...
    /// Keys go to the app.
    Direct,
}

impl View {
    /// Byte offset of the caret in the preedit: where it was moved to, else
    /// the start of the focused
    /// segment (where its candidate list belongs), else the end.
    pub fn cursor(&self) -> usize {
        if let (Some(caret), [text]) = (self.caret, self.preedit.as_slice()) {
            return text.chars().take(caret).map(char::len_utf8).sum();
        }
        let end = self.focus.unwrap_or(self.preedit.len());
        self.preedit[..end.min(self.preedit.len())]
            .iter()
            .map(String::len)
            .sum()
    }

    fn apply(&mut self, action: Action) {
        match action {
            Action::UpdatePreedit { text } => {
                self.preedit = vec![text];
                self.focus = None;
                self.marks.clear();
            }
            Action::UpdateSegments { segments, focus } => {
                self.preedit = segments;
                self.focus = Some(focus);
                self.marks.clear();
            }
            Action::Commit { text } => {
                self.commits.push(text);
                self.preedit.clear();
                self.focus = None;
                self.status.clear();
                self.marks.clear();
            }
            Action::EndComposition => {
                self.preedit.clear();
                self.focus = None;
                self.status.clear();
                self.marks.clear();
            }
            Action::MarkUncertain { text, ranges } => {
                if text == self.preedit.concat() {
                    self.marks = ranges;
                }
            }
            Action::ShowCandidates { list, selected }
            | Action::ShowSegmentCandidates { list, selected, .. } => {
                self.selected = selected.min(list.len().saturating_sub(1));
                self.comments = list
                    .iter()
                    .map(|c| annotation(c).unwrap_or_default().to_string())
                    .collect();
                self.candidates = list;
            }
            Action::HideCandidates => {
                self.candidates.clear();
                self.comments.clear();
                self.selected = 0;
                self.status.clear();
            }
            Action::Status { text } => self.status = text,
            // read from the bridge (`suggestions`)
            Action::ShowSuggestions { .. } => {}
        }
    }
}

pub struct Session {
    bridge: EngineBridge,
    symbols: BTreeMap<String, String>,
    on_off: keys::OnOffKeys,
    translate_keys: keys::TranslateKeys,
    /// Off: every key but the on / off keys goes to the app.
    enabled: bool,
    view: View,
    key_at: Option<u32>,
}

fn on_off_keys(cfg: &Config) -> keys::OnOffKeys {
    let (keys, bad) = keys::OnOffKeys::from_config(&cfg.frontend);
    if !bad.is_empty() {
        crate::diagnostics::log(format!("unknown on/off keys ignored: {bad:?}"));
    }
    keys
}

fn translate_keys(cfg: &Config) -> keys::TranslateKeys {
    let (keys, bad) = keys::TranslateKeys::from_config(&cfg.frontend);
    if !bad.is_empty() {
        crate::diagnostics::log(format!("unknown translate keys ignored: {bad:?}"));
    }
    keys
}

/// `[frontend] live_conversion`, on unless set, as on Windows: the text
/// shows the conversion while typing.
fn live_conversion(cfg: &Config) -> bool {
    cfg.frontend.live_conversion.unwrap_or(true)
}

impl Session {
    /// A session converting through `client` (`None`: raw hiragana only).
    pub fn new(cfg: &Config, client: Option<Box<dyn EngineClient>>) -> Self {
        crate::diagnostics::set_log_typed_text(cfg.diagnostics.log_typed_text);
        let mut bridge = EngineBridge::with_frontend(client, &cfg.frontend);
        bridge.set_learning(Learning::open(&cfg.learning));
        bridge.set_lexicon(&cfg.lexicon);
        bridge.set_hidden(crate::hidden::Hidden::open());
        bridge.set_pinned(crate::pinned::Pinned::open());
        bridge.set_saves_settings(true);
        bridge.use_user_dictionary_file();
        bridge.open_predictor(&cfg.frontend);
        bridge.set_candidate_paging(cfg.ui.candidate_window.page(), true);
        bridge.set_live_conversion(live_conversion(cfg));
        Self {
            bridge,
            symbols: cfg.frontend.symbols.clone(),
            on_off: on_off_keys(cfg),
            translate_keys: translate_keys(cfg),
            enabled: true,
            key_at: None,
            view: View::default(),
        }
    }

    /// Take up a (re)loaded config, dropping any composition. Called when
    /// the input method is activated, as the TSF DLL reloads on ActivateEx.
    pub fn configure(&mut self, cfg: &Config) {
        self.configure_with(cfg, None);
    }

    /// `configure`, converting through `client` from now on when given (the
    /// last one's daemon exited): a new bridge, without the rewriter of the
    /// old one, as on Windows.
    pub fn configure_with(&mut self, cfg: &Config, client: Option<Box<dyn EngineClient>>) {
        crate::diagnostics::set_log_typed_text(cfg.diagnostics.log_typed_text);
        let (learning, predictor) = self.bridge.take_history();
        match client {
            Some(client) => {
                let mode = self.bridge.input_mode();
                self.bridge = EngineBridge::with_frontend(Some(client), &cfg.frontend);
                self.bridge.set_input_mode(mode);
            }
            None => self.bridge.reset_preserving_client(&cfg.frontend),
        }
        self.bridge
            .set_learning(Learning::open_again(learning, &cfg.learning));
        self.bridge.set_lexicon(&cfg.lexicon);
        self.bridge.set_hidden(crate::hidden::Hidden::open());
        self.bridge.set_pinned(crate::pinned::Pinned::open());
        self.bridge.set_saves_settings(true);
        self.bridge.use_user_dictionary_file();
        self.bridge.set_predictor(if cfg.frontend.prediction {
            crate::predict::Predictor::open_again(predictor)
        } else {
            None
        });
        self.bridge
            .set_candidate_paging(cfg.ui.candidate_window.page(), true);
        self.bridge.set_live_conversion(live_conversion(cfg));
        self.symbols = cfg.frontend.symbols.clone();
        self.on_off = on_off_keys(cfg);
        self.translate_keys = translate_keys(cfg);
        self.view = View::default();
    }

    /// How long (ms) until a deferred preedit is shown anyway (0: none).
    pub fn deferred_ms(&self) -> u32 {
        self.bridge
            .deferred_for()
            .map_or(0, |d| d.as_millis().min(10_000) as u32 + 1)
    }

    /// The deferred preedit's deadline passed; true when the view changed.
    pub fn tick(&mut self) -> bool {
        self.view.commits.clear();
        let actions = self.bridge.tick();
        let changed = !actions.is_empty();
        self.apply(actions);
        changed
    }

    pub fn uncertainty(&mut self) -> Option<Vec<crate::engine_bridge::SegmentCheck>> {
        self.bridge.uncertainty()
    }

    /// Turn the IME on or off without committing (a new input context).
    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
    }

    pub fn input_mode(&self) -> InputMode {
        self.bridge.input_mode()
    }

    /// Switch the input mode (`Hiragana`, `Katakana`, `HalfKatakana`,
    /// `FullAlnum`, `HalfAlnum`), preserving and re-rendering any uncommitted
    /// buffer in-place.
    pub fn set_input_mode(&mut self, mode: InputMode) {
        self.view.commits.clear();
        self.enabled = true;
        let actions = self.bridge.set_input_mode(mode);
        self.apply(actions);
    }

    pub fn has_client(&self) -> bool {
        self.bridge.has_client()
    }

    pub fn has_translator(&self) -> bool {
        self.bridge.has_translator()
    }

    pub fn has_rewriter(&self) -> bool {
        self.bridge.has_rewriter()
    }

    /// Rewrite with `rewriter` (`None`: none, and rewrite mode off).
    pub fn set_rewriter(&mut self, rewriter: Option<Box<dyn RewriteClient>>) {
        self.bridge.set_rewriter(rewriter);
    }

    /// Rewrite mode, on only with a rewriter: the conversion key also asks
    /// for a rewrite, which joins the list first. The TSF DLL turns it on
    /// at every activation.
    pub fn set_rewrite_mode(&mut self, on: bool) {
        self.view.commits.clear();
        let actions = self.bridge.set_rewrite_mode(on);
        self.apply(actions);
    }

    pub fn rewrite_mode(&self) -> bool {
        self.bridge.rewrite_mode()
    }

    pub fn view(&self) -> &View {
        &self.view
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// The letters a-z that, typed next, keep what is being typed romaji (a
    /// touch keyboard gives a tap between two keys to the one of them that
    /// does); None when no letter is preferred: the IME off, converting, the
    /// caret inside the text, or an English word being typed.
    pub fn romaji_next(&self) -> Option<String> {
        if !self.enabled {
            return None;
        }
        let pending = self.bridge.romaji_context()?;
        Some(
            ('a'..='z')
                .filter(|&c| crate::composing_text::continues_romaji(pending, c))
                .collect(),
        )
    }

    pub fn is_active(&self) -> bool {
        self.bridge.is_active()
    }

    pub fn page_size(&self) -> usize {
        self.bridge.page_size()
    }

    pub fn key_came_at(&mut self, ms: u32) {
        self.key_at = Some(ms);
    }

    /// Handle a key press in a normal field whose text cannot be read;
    /// `false` leaves it to the app.
    pub fn key(&mut self, key: &Key) -> bool {
        self.key_in(key, Field::Normal, None)
    }

    /// Handle a key press typed into `field`, with `before_caret` the app's
    /// text before the caret (`None` when it does not tell). A key starting
    /// a composition takes both up, as the TSF DLL reads them then: a
    /// direct-input field gets the key, a private one no context, else the
    /// text before the caret is the left context.
    pub fn key_in(&mut self, key: &Key, field: Field, before_caret: Option<&str>) -> bool {
        self.view.commits.clear();
        // in a direct field (a password) a key that types a char is the
        // app's, an on / off key of one (`) too: the user types it there
        let types_a_char = (0x20..=0x7e).contains(&key.sym)
            && key.mods & (keys::MOD_CTRL | keys::MOD_ALT | keys::MOD_SUPER) == 0;
        if field == Field::Direct && types_a_char && !self.bridge.is_active() {
            // Space among them: the text before the caret changes
            if keys::breaks_context(key) {
                self.bridge.forget_context();
            }
            return false;
        }
        if let Some(role) = self.on_off.role(key) {
            let want = match role {
                keys::OnOff::Toggle => !self.enabled,
                keys::OnOff::On => true,
                keys::OnOff::Off => false,
            };
            if want != self.enabled {
                self.toggle();
            }
            return true;
        }
        if !self.enabled {
            return false;
        }
        if self.bridge.is_active() && self.translate_keys.matches(key) {
            return self.translate_async();
        }
        if self.bridge.is_active() && keys::pastes(key) {
            let cleared = self.bridge.cancel_translate();
            self.apply(cleared.into_iter().collect());
            let outcome = self.bridge.handle_enter();
            self.apply(outcome.actions);
            self.apply(vec![Action::HideCandidates, Action::EndComposition]);
            self.bridge.forget_context();
            return false;
        }
        let kind = keys::classify(key, &self.symbols);
        if let Some(kind) = &kind {
            if !self.bridge.is_active() && self.bridge.would_consume(kind) {
                if field == Field::Direct {
                    if keys::breaks_context(key) {
                        self.bridge.forget_context();
                    }
                    return false;
                }
                self.bridge.set_private_field(field == Field::Private);
                self.bridge.set_app_context(before_caret);
            }
        }
        if !self.bridge.is_active() {
            self.view.status.clear();
        }
        let clear_translate = self.bridge.cancel_translate();
        let outcome = match kind {
            Some(kind) => self.dispatch(kind),
            None => KeyOutcome {
                consumed: false,
                actions: Vec::new(),
            },
        };
        if !outcome.consumed {
            if let Some(a) = clear_translate {
                self.apply(vec![a]);
            }
            if !self.bridge.is_active() && keys::breaks_context(key) {
                self.bridge.forget_context();
            }
            return false;
        }
        if let Some(a) = clear_translate {
            self.apply(vec![a]);
        }
        self.apply(outcome.actions);
        // the conversion the key asked for, drawn with it when in at once
        let wait = self.bridge.live_settle();
        let settled = self.bridge.settle_live(wait);
        self.apply(settled);
        true
    }

    fn dispatch(&mut self, kind: KeyKind) -> KeyOutcome {
        let b = &mut self.bridge;
        if let Some(at) = self.key_at.take().filter(|_| kind.types_a_character()) {
            b.key_came_at(at);
        }
        match kind {
            // `classify` returns uppercase only with Shift held: the
            // temporary alphabet mode.
            KeyKind::Char(c) if c.is_ascii_uppercase() => b.handle_shifted_alpha(c),
            KeyKind::Char(c) => b.handle_char(c),
            KeyKind::Backspace => b.handle_backspace(),
            KeyKind::Enter => b.handle_enter(),
            KeyKind::Escape => b.handle_escape(),
            KeyKind::Space => b.handle_space(),
            KeyKind::Left => b.handle_move_cursor(-1),
            KeyKind::Right => b.handle_move_cursor(1),
            KeyKind::ShiftLeft => b.handle_resize(-1),
            KeyKind::ShiftRight => b.handle_resize(1),
            KeyKind::Up => b.handle_up(),
            KeyKind::Down => b.handle_down(),
            KeyKind::PageUp => b.handle_page_up(),
            KeyKind::PageDown => b.handle_page_down(),
            KeyKind::Convert => b.handle_convert(),
            KeyKind::Delete => b.handle_delete(),
            KeyKind::Home => b.handle_home_end(false),
            KeyKind::End => b.handle_home_end(true),
            KeyKind::Tab => b.handle_tab(false),
            KeyKind::ShiftTab => b.handle_tab(true),
            KeyKind::ShiftSpace => b.handle_shift_space(),
            KeyKind::ConvertTo(form) => b.handle_convert_to(form),
            KeyKind::SwitchMode(switch) => b.handle_switch_mode(switch),
            KeyKind::Comma => b.handle_punctuation("、"),
            KeyKind::Period => b.handle_punctuation("。"),
            KeyKind::Exclaim => b.handle_punctuation("！"),
            KeyKind::Question => b.handle_punctuation("？"),
            KeyKind::Punctuation(s) => b.handle_punctuation(&s),
            KeyKind::ForgetCandidate => b.handle_forget_candidate(),
        }
    }

    /// Take the engine's latest result (after its notify); `true` when the
    /// view changed.
    pub fn apply_async_result(&mut self) -> bool {
        self.view.commits.clear();
        let actions = self.bridge.apply_async_result();
        let changed = !actions.is_empty();
        self.apply(actions);
        changed
    }

    /// Translate the current composition to English, starting asynchronously
    /// when the engine client supports it (showing `英訳中…` until
    /// [`Self::apply_async_result`]) and falling back to synchronous
    /// translation otherwise.
    pub fn translate_async(&mut self) -> bool {
        self.view.commits.clear();
        let outcome = self.bridge.handle_translate_async();
        self.apply(outcome.actions);
        outcome.consumed
    }

    /// Translate the current composition to English synchronously.
    pub fn translate(&mut self) -> bool {
        self.view.commits.clear();
        let outcome = self.bridge.handle_translate();
        self.apply(outcome.actions);
        outcome.consumed
    }

    /// Pick candidate `index` of the open list (a click in the panel).
    pub fn select(&mut self, index: usize) -> bool {
        self.view.commits.clear();
        if let Some(a) = self.bridge.cancel_translate() {
            self.apply(vec![a]);
        }
        let outcome = self.bridge.handle_select(index);
        self.apply(outcome.actions);
        outcome.consumed
    }

    /// Pick candidate `index` of the open list or suggestions and accept it:
    /// commits it, or during segment editing fixes the focused segment and
    /// moves to the next (committing after the last), matching digit keys.
    pub fn pick(&mut self, index: usize) -> bool {
        self.view.commits.clear();
        if let Some(a) = self.bridge.cancel_translate() {
            self.apply(vec![a]);
        }
        let outcome = self.bridge.handle_pick(index);
        self.apply(outcome.actions);
        outcome.consumed
    }

    /// Commit what is currently shown without waiting for a pending live
    /// conversion (the input context loses focus or switches input method),
    /// then forget the left context: the next text is typed elsewhere.
    pub fn flush(&mut self) {
        self.view.commits.clear();
        let outcome = self.bridge.flush_shown();
        self.apply(outcome.actions);
        self.apply(vec![Action::HideCandidates, Action::EndComposition]);
        self.bridge.forget_context();
    }

    /// Turn the IME on or off, committing what is composed. Text typed while
    /// it was off never reached the left context, which this forgets.
    pub fn toggle(&mut self) {
        self.view.commits.clear();
        let outcome = self.bridge.handle_enter();
        self.apply(outcome.actions);
        self.apply(vec![Action::HideCandidates, Action::EndComposition]);
        self.bridge.forget_context();
        self.enabled = !self.enabled;
        crate::diagnostics::log(format!("toggle: enabled={}", self.enabled));
    }

    /// Forget the view's commits, which the frontend has written into the
    /// app (a frontend that may read the view again before the next key).
    pub fn clear_commits(&mut self) {
        self.view.commits.clear();
    }

    /// Drop the composition (the app reset the input context).
    pub fn reset(&mut self) {
        self.view.commits.clear();
        let actions = self.bridge.discard();
        self.apply(actions);
    }

    fn apply(&mut self, actions: Vec<Action>) {
        for action in actions {
            self.view.apply(action);
        }
        self.view.caret = self.bridge.caret();
        self.view.reading = self.bridge.shown_reading().unwrap_or_default();
        self.view.form = self.bridge.shown_form().map(|f| f.label());
        let mut suggestions = self.bridge.suggestions();
        if suggestions.is_empty() && self.bridge.suggestions_coming() {
            suggestions = std::mem::take(&mut self.view.suggestions);
        }
        // at most a page of the conversion, so the panel never grows past it
        self.view.suggestions = suggestions
            .iter()
            .take(self.bridge.page_size())
            .cloned()
            .collect();
        self.view.suggestion_comments = self
            .view
            .suggestions
            .iter()
            .map(|c| annotation(c).unwrap_or_default().to_string())
            .collect();
        // a whole conversion (candidate window or F6–F10 form) is drawn as
        // one focused segment, as Mozc does, so it reads apart from typing
        if self.bridge.is_converting() && self.view.focus.is_none() && self.view.preedit.len() == 1
        {
            self.view.focus = Some(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_client::EngineResult;
    use std::cell::RefCell;
    use std::rc::Rc;

    use crate::keysym::{MOD_ALT, MOD_CTRL, MOD_SHIFT};

    /// Answers every dispatch with `candidates[reading]` on the next
    /// `take_latest`.
    #[derive(Clone, Default)]
    struct Echo {
        answers: Rc<RefCell<BTreeMap<String, Vec<String>>>>,
        last: Rc<RefCell<Option<(u64, String, String)>>>,
        /// `wait_latest` sees an answer in (else it cannot wait).
        waits: Rc<std::cell::Cell<bool>>,
        translations: Rc<RefCell<BTreeMap<String, String>>>,
        pending_translation: Rc<RefCell<Option<(u64, String)>>>,
        ready_translation: Rc<RefCell<Option<(u64, Option<String>)>>>,
    }

    impl Echo {
        fn answer(&self, reading: &str, candidates: &[&str]) {
            self.answers.borrow_mut().insert(
                reading.into(),
                candidates.iter().map(|s| s.to_string()).collect(),
            );
        }
        fn context(&self) -> String {
            self.last.borrow().as_ref().map(|l| l.1.clone()).unwrap()
        }
        fn deliver_translation(&self) {
            if let Some((id, text)) = self.pending_translation.borrow_mut().take() {
                let out = self.translations.borrow().get(&text).cloned();
                *self.ready_translation.borrow_mut() = Some((id, out));
            }
        }
    }

    impl EngineClient for Echo {
        fn dispatch(&self, req_id: u64, context: &str, reading: &str) {
            *self.last.borrow_mut() = Some((req_id, context.into(), reading.into()));
        }
        fn take_latest(&self) -> Option<EngineResult> {
            let (req_id, _, reading) = self.last.borrow_mut().clone()?;
            let candidates = self.answers.borrow().get(&reading)?.clone();
            Some(EngineResult {
                req_id,
                reading,
                candidates,
                reading_pos: Vec::new(),
                ..Default::default()
            })
        }
        fn wait_latest(&self, _timeout: std::time::Duration) -> bool {
            let last = self.last.borrow();
            self.waits.get()
                && last
                    .as_ref()
                    .is_some_and(|l| self.answers.borrow().contains_key(&l.2))
        }
        fn is_ready(&self) -> bool {
            true
        }
        fn has_translator(&self) -> bool {
            !self.translations.borrow().is_empty()
        }
        fn start_translate(&self, req_id: u64, text: &str) -> bool {
            if self.translations.borrow().is_empty() {
                return false;
            }
            *self.pending_translation.borrow_mut() = Some((req_id, text.to_string()));
            true
        }
        fn take_translation(&self) -> Option<(u64, Option<String>)> {
            self.ready_translation.borrow_mut().take()
        }
    }

    fn session() -> (Session, Echo) {
        session_with(|_| {})
    }

    #[test]
    fn of_two_keys_hit_together_the_time_tells_the_extra_one() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/data/mixed");
        for model in [None, Some(dir.to_string())] {
            let (mut s, _) = session_with(|cfg| cfg.frontend.mixed_model = model);
            let mut at = 1000;
            for (c, after) in "ru0-ta-,.".chars().zip([90, 90, 90, 0, 90, 90, 90, 90, 8]) {
                at += after;
                s.key_came_at(at);
                s.key(&Key {
                    sym: c as u32,
                    code: 0,
                    mods: 0,
                });
            }
            assert_eq!(s.view().preedit.concat(), "るーたー、");
        }
    }

    #[test]
    fn a_pair_not_told_apart_ends_with_the_composition() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/data/mixed");
        let (mut s, _) = session_with(|cfg| cfg.frontend.mixed_model = Some(dir.into()));
        let mut at = 1000;
        for (c, after) in "sokokagh".chars().zip([90, 90, 90, 90, 90, 90, 90, 8]) {
            at += after;
            s.key_came_at(at);
            press(&mut s, c as u32, 0);
        }
        s.key_came_at(at + 90);
        press(&mut s, 0xff0d, 0);
        assert!(!s.is_active());
        s.key_came_at(at + 180);
        press(&mut s, 'A' as u32, keys::MOD_SHIFT);
        assert_eq!(s.view().preedit.concat(), "A");
    }

    /// Enter while the conversion of what is typed is still coming waits for
    /// it (a slow engine may take 100 ms and more), rather than commit the
    /// conversion before with the kana typed since (京 + は).
    #[test]
    fn enter_waits_for_the_conversion_of_what_is_typed() {
        let (mut s, echo) = session();
        echo.waits.set(true);
        type_str(&mut s, "kyou");
        echo.answer("きょう", &["京"]);
        assert!(s.apply_async_result());
        type_str(&mut s, "ha");
        // in when Enter comes, not taken yet
        echo.answer("きょうは", &["今日は"]);
        press(&mut s, RETURN, 0);
        assert_eq!(s.view().commits, vec!["今日は"]);
        // an engine that cannot wait: as before, what was in
        let (mut s, echo) = session();
        type_str(&mut s, "kyou");
        echo.answer("きょう", &["京"]);
        assert!(s.apply_async_result());
        type_str(&mut s, "ha");
        echo.answer("きょうは", &["今日は"]);
        press(&mut s, RETURN, 0);
        assert_eq!(s.view().commits, vec!["京は"]);
    }

    /// With the mixed input model the frontends ship, `gboard` typed key by
    /// key reads `g` and English `board`: shown and converted in the order
    /// typed (its `g` was left pending and shown after, `boardg`, and the
    /// engine asked for `board`).
    #[test]
    fn a_letter_before_an_english_word_stays_before_it() {
        let (mut s, echo) = session_with(|c| {
            c.frontend.mixed_model =
                Some(concat!(env!("CARGO_MANIFEST_DIR"), "/data/mixed").into());
        });
        type_str(&mut s, "gboard");
        assert_eq!(s.view().preedit.concat(), "gboard");
        assert_eq!(echo.last.borrow().as_ref().unwrap().2, "gboard");
    }

    fn session_with(f: impl FnOnce(&mut Config)) -> (Session, Echo) {
        let mut cfg = Config::default();
        cfg.learning.enabled = false;
        cfg.frontend.prediction = false;
        f(&mut cfg);
        let echo = Echo::default();
        (Session::new(&cfg, Some(Box::new(echo.clone()))), echo)
    }

    fn press(s: &mut Session, sym: u32, mods: u32) -> bool {
        s.key(&Key { sym, code: 0, mods })
    }

    /// In a direct field (a password) a toggle key that types a char (the
    /// bare ` where it is one) is typed there; one that types none still
    /// toggles.
    #[test]
    fn a_toggle_key_that_types_goes_to_a_direct_field() {
        let (mut s, _) = session_with(|c| {
            c.frontend.toggle_keys = vec!["`".into(), "Zenkaku".into()];
        });
        let on = s.enabled();
        let grave = Key {
            sym: 0x60,
            code: 0,
            mods: 0,
        };
        assert!(!s.key_in(&grave, Field::Direct, None));
        assert_eq!(s.enabled(), on);
        assert!(s.key_in(&grave, Field::Normal, None));
        assert_ne!(s.enabled(), on);
        let zenkaku = Key {
            sym: 0xff2a,
            code: 0,
            mods: 0,
        };
        assert!(s.key_in(&zenkaku, Field::Direct, None));
        assert_eq!(s.enabled(), on);
    }

    fn type_str(s: &mut Session, text: &str) {
        for c in text.chars() {
            let mods = if c.is_ascii_uppercase() { MOD_SHIFT } else { 0 };
            assert!(press(s, c as u32, mods), "{c}");
        }
    }

    const SPACE: u32 = 0x20;
    const RETURN: u32 = 0xff0d;
    const RIGHT: u32 = 0xff53;
    const DOWN: u32 = 0xff54;
    const LEFT: u32 = 0xff51;

    #[test]
    fn live_conversion_shows_kana_then_the_conversion() {
        let (mut s, echo) = session();
        type_str(&mut s, "kyouha");
        assert_eq!(s.view().preedit, vec!["きょうは"]);
        assert_eq!(s.view().cursor(), "きょうは".len());
        echo.answer("きょうは", &["今日は"]);
        assert!(s.apply_async_result());
        assert_eq!(s.view().preedit, vec!["今日は"]);
        assert!(s.view().suggestions.is_empty());
        assert!(s.view().commits.is_empty());
    }

    #[test]
    fn space_opens_the_list_and_enter_commits_the_pick() {
        let (mut s, echo) = session();
        type_str(&mut s, "kisha");
        echo.answer("きしゃ", &["記者", "汽車"]);
        s.apply_async_result();
        assert!(press(&mut s, SPACE, 0));
        s.apply_async_result();
        assert_eq!(s.view().candidates[..2], ["記者", "汽車"]);
        assert!(press(&mut s, DOWN, 0));
        assert_eq!(s.view().selected, 1);
        assert_eq!(s.view().preedit, vec!["汽車"]);
        assert!(press(&mut s, RETURN, 0));
        assert_eq!(s.view().commits, vec!["汽車"]);
        assert!(s.view().preedit.is_empty());
        assert!(s.view().candidates.is_empty());
        // the commit is the next conversion's left context
        type_str(&mut s, "desuyo");
        assert_eq!(echo.context(), "汽車");
        // commits are reported once
        press(&mut s, 'k' as u32, 0);
        assert!(s.view().commits.is_empty());
    }

    fn type_in(s: &mut Session, text: &str, field: Field, before: Option<&str>) -> bool {
        text.chars().all(|c| {
            let key = Key {
                sym: c as u32,
                code: 0,
                mods: 0,
            };
            s.key_in(&key, field, before)
        })
    }

    #[test]
    fn a_direct_input_field_gets_the_keys() {
        let (mut s, _) = session();
        assert!(!type_in(&mut s, "https", Field::Direct, None));
        assert!(s.view().preedit.is_empty());
        // the next field is a normal one
        assert!(type_in(&mut s, "ka", Field::Normal, None));
        assert_eq!(s.view().preedit, vec!["か"]);
    }

    #[test]
    fn the_text_before_the_caret_is_the_left_context() {
        let (mut s, echo) = session();
        type_in(&mut s, "desuyone", Field::Normal, Some("今日は良い天気"));
        assert_eq!(echo.context(), "今日は良い天気");
        // an app that does not tell keeps the context of what was committed
        assert!(press(&mut s, RETURN, 0));
        type_in(&mut s, "hontouni", Field::Normal, None);
        assert_eq!(echo.context(), "今日は良い天気ですよね");
    }

    #[test]
    fn a_private_field_has_no_context() {
        let (mut s, echo) = session();
        type_in(&mut s, "desuyone", Field::Private, Some("秘密の文"));
        assert_eq!(echo.context(), "");
    }

    #[test]
    fn on_off_keys_commit_and_switch_while_bare_backquote_stays_typable() {
        // Alt+` and not the bare ` (Windows' default)
        let (mut s, _) = session_with(|c| c.frontend.toggle_keys = vec!["Alt+`".into()]);
        type_str(&mut s, "kana");
        assert!(press(&mut s, '`' as u32, MOD_ALT));
        assert!(!s.enabled());
        assert_eq!(s.view().commits, vec!["かな"]);
        assert!(s.view().preedit.is_empty());
        // Off: bare ` and JIS Shift+@ (GRAVE + MOD_SHIFT) pass straight to the app
        assert!(!press(&mut s, 'a' as u32, 0));
        assert!(!press(&mut s, '`' as u32, 0));
        assert!(!press(&mut s, '`' as u32, MOD_SHIFT));
        assert!(!s.enabled());
        assert!(press(&mut s, '`' as u32, MOD_ALT));
        assert!(s.enabled());
        // On: bare ` types a symbol into preedit rather than toggling off
        assert!(press(&mut s, '`' as u32, 0));
        assert!(s.enabled());
        assert!(!s.view().preedit.is_empty());
        assert!(press(&mut s, RETURN, 0));
        type_str(&mut s, "a");
        assert_eq!(s.view().preedit, vec!["あ"]);

        // Custom dedicated on/off keys (Henkan / Muhenkan)
        let (mut s, _) = session_with(|c| {
            c.frontend.on_keys = vec!["Henkan".into()];
            c.frontend.off_keys = vec!["Muhenkan".into()];
        });
        type_str(&mut s, "kana");
        // Henkan while already on keeps composing
        assert!(press(&mut s, 0xff23, 0));
        assert!(s.enabled());
        assert_eq!(s.view().preedit, vec!["かな"]);
        // Muhenkan commits and turns off
        assert!(press(&mut s, 0xff22, 0));
        assert!(!s.enabled());
        assert_eq!(s.view().commits, vec!["かな"]);
        // Muhenkan again stays off
        assert!(press(&mut s, 0xff22, 0));
        assert!(!s.enabled());
        // Henkan turns back on
        assert!(press(&mut s, 0xff23, 0));
        assert!(s.enabled());
    }

    /// On Linux the bare ` is a default toggle (the key where 半角/全角 is
    /// on a US keyboard, where Alt+` is the desktop's); JIS's Shift+@ is not.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_bare_backquote_turns_the_ime_off_and_on_by_default() {
        let (mut s, _) = session();
        type_str(&mut s, "kana");
        assert!(press(&mut s, '`' as u32, 0));
        assert!(!s.enabled());
        assert_eq!(s.view().commits, vec!["かな"]);
        assert!(s.view().preedit.is_empty());
        // off: a letter and JIS's backquote go to the app, the bare ` turns it on
        assert!(!press(&mut s, 'a' as u32, 0));
        assert!(!press(&mut s, '`' as u32, MOD_SHIFT));
        assert!(!s.enabled());
        assert!(press(&mut s, '`' as u32, 0));
        assert!(s.enabled());
        // on: JIS's backquote is typed
        assert!(press(&mut s, '`' as u32, MOD_SHIFT));
        assert!(s.enabled());
        assert!(!s.view().preedit.is_empty());
    }

    #[test]
    fn a_conversion_is_highlighted_and_annotated() {
        let (mut s, echo) = session();
        type_str(&mut s, "kana");
        assert_eq!(s.view().focus, None);
        echo.answer("かな", &["仮名", "カナ"]);
        // a 2-char reading is converted on Space
        press(&mut s, SPACE, 0);
        s.apply_async_result();
        assert_eq!(s.view().focus, Some(0));
        assert_eq!(s.view().cursor(), 0);
        let i = s
            .view()
            .candidates
            .iter()
            .position(|c| c == "カナ")
            .unwrap();
        assert_eq!(s.view().comments[i], "[全] カタカナ");
        assert_eq!(s.view().comments[0], "");
        // a digit picks from the page
        assert!(press(&mut s, '1' as u32, 0));
        assert_eq!(s.view().commits, vec!["仮名"]);
    }

    #[test]
    fn f7_shows_katakana_and_home_moves_the_caret() {
        let (mut s, _) = session();
        type_str(&mut s, "kana");
        assert!(press(&mut s, 0xffc4, 0));
        assert_eq!(s.view().preedit, vec!["カナ"]);
        assert_eq!(s.view().focus, Some(0));
        assert_eq!(s.view().form, Some(("全角カタカナ", "F7")));
        assert_eq!(s.view().reading, "かな");
        press(&mut s, 0xff1b, 0); // Escape
        press(&mut s, 0xff50, 0); // Home
        press(&mut s, RIGHT, 0);
        assert_eq!(s.view().caret, Some(1));
        assert_eq!(s.view().cursor(), "か".len());
        // nothing composed: Ctrl+I is the app's
        let (mut s, _) = session();
        assert!(!press(&mut s, 'i' as u32, MOD_CTRL));
    }

    #[test]
    fn typing_keeps_the_kana_and_suggests_the_conversions() {
        let (mut s, echo) = session_with(|c| c.frontend.live_conversion = Some(false));
        type_str(&mut s, "kyouha");
        echo.answer("きょうは", &["今日は", "京は"]);
        assert!(s.apply_async_result());
        assert_eq!(s.view().preedit, vec!["きょうは"]);
        assert_eq!(s.view().suggestions[..2], ["今日は", "京は"]);
        assert!(s.view().candidates.is_empty());
        // Space: the usual window, no suggestions
        press(&mut s, SPACE, 0);
        assert_eq!(s.view().preedit, vec!["今日は"]);
        assert!(s.view().suggestions.is_empty());
        assert!(!s.view().candidates.is_empty());
    }

    fn mixed_suggestion_session() -> (Session, Echo) {
        session_with(|c| {
            c.frontend.live_conversion = Some(false);
            c.frontend.mixed_model =
                Some(concat!(env!("CARGO_MANIFEST_DIR"), "/data/mixed").into());
        })
    }

    #[test]
    fn mixed_suggestions_clear_when_the_pending_letter_changes_the_reading() {
        let (mut s, echo) = mixed_suggestion_session();
        type_str(&mut s, "genndaibunnmei");
        echo.answer("げんだいぶんめい", &["現代文明"]);
        assert!(s.apply_async_result());
        assert_eq!(s.view().suggestions[0], "現代文明");
        type_str(&mut s, "o");
        assert_eq!(s.view().suggestions[0], "現代文明");
        type_str(&mut s, "k");
        assert_eq!(s.view().preedit.concat(), "げんだいぶんめいおk");
        assert!(s.view().suggestions.is_empty());
        echo.answer("げんだいぶんめいお", &["現代文明お"]);
        assert!(s.apply_async_result());
        assert!(!s.bridge.suggestions_coming());
        assert!(s.view().suggestions.is_empty());
        assert!(s.view().suggestion_comments.is_empty());
    }

    #[test]
    fn mixed_suggestions_stay_up_across_an_ordinary_pending_consonant() {
        let (mut s, echo) = mixed_suggestion_session();
        type_str(&mut s, "kyouha");
        echo.answer("きょうは", &["今日は"]);
        assert!(s.apply_async_result());
        type_str(&mut s, "k");
        assert_eq!(s.view().preedit.concat(), "きょうはk");
        assert_eq!(s.view().suggestions[0], "今日は");
        type_str(&mut s, "a");
        assert_eq!(s.view().suggestions[0], "今日は");
        echo.answer("きょうはか", &["今日はか"]);
        assert!(s.apply_async_result());
        assert_eq!(s.view().suggestions[0], "今日はか");
    }

    #[test]
    fn suggestions_stay_up_until_the_next_conversion_is_in() {
        let (mut s, echo) = session_with(|c| c.frontend.live_conversion = Some(false));
        echo.answer("きょうは", &["今日は", "京は"]);
        type_str(&mut s, "kyouha");
        assert!(s.apply_async_result());
        for key in ["i", "i"] {
            type_str(&mut s, key);
            assert_eq!(s.view().suggestions[..2], ["今日は", "京は"], "{key}");
        }
        assert_eq!(s.view().preedit, vec!["きょうはいい"]);
        echo.answer("きょうはいい", &["今日はいい", "京はいい"]);
        assert!(s.apply_async_result());
        assert_eq!(s.view().suggestions[..2], ["今日はいい", "京はいい"]);
        type_str(&mut s, "e");
        assert!(!s.view().suggestions.is_empty());
        echo.answer("きょうはいいえ", &[]);
        assert!(s.apply_async_result());
        assert!(!s.view().suggestions.contains(&"今日はいい".to_string()));
        echo.answer("きょうはいい", &["今日はいい", "京はいい"]);
        press(&mut s, 0xff08, 0);
        assert!(s.apply_async_result());
        assert_eq!(s.view().suggestions[0], "今日はいい");
        type_str(&mut s, "ne");
        assert!(!s.view().suggestions.is_empty());
        press(&mut s, RETURN, 0);
        assert!(s.view().suggestions.is_empty());
        type_str(&mut s, "a");
        assert!(s.view().suggestions.is_empty());
    }

    #[test]
    fn a_caret_moved_by_hand_is_shown() {
        let (mut s, _) = session_with(|_| {});
        type_str(&mut s, "kana");
        press(&mut s, LEFT, 0);
        assert_eq!(s.view().cursor(), "か".len());
    }

    #[test]
    fn a_click_picks_a_candidate() {
        let (mut s, echo) = session();
        type_str(&mut s, "kisha");
        echo.answer("きしゃ", &["記者", "汽車"]);
        s.apply_async_result();
        press(&mut s, SPACE, 0);
        assert!(s.select(1));
        assert_eq!(s.view().preedit, vec!["汽車"]);
        assert_eq!(s.view().selected, 1);
    }

    #[test]
    fn segment_editing_marks_the_focused_segment() {
        let (mut s, echo) = session();
        type_str(&mut s, "kishanokisha");
        echo.answer("きしゃのきしゃ", &["記者の記者", "汽車の記者"]);
        s.apply_async_result();
        press(&mut s, SPACE, 0);
        assert!(press(&mut s, RIGHT, 0));
        let v = s.view();
        assert!(v.preedit.len() > 1, "{:?}", v.preedit);
        assert_eq!(v.focus, Some(0));
        assert_eq!(v.cursor(), 0);
        assert!(!v.candidates.is_empty());
        assert!(press(&mut s, RIGHT, 0));
        assert_eq!(s.view().focus, Some(1));
        assert_eq!(s.view().cursor(), s.view().preedit[0].len());
        assert!(press(&mut s, LEFT, 0));
        assert_eq!(s.view().focus, Some(0));
    }

    #[test]
    fn pick_advances_segment_and_commits_on_last() {
        let (mut s, echo) = session();
        type_str(&mut s, "kishanokisha");
        echo.answer("きしゃのきしゃ", &["記者の記者", "汽車の記者"]);
        s.apply_async_result();
        press(&mut s, SPACE, 0);
        // Enter segment editing on the first segment.
        assert!(press(&mut s, RIGHT, 0));
        let segs = s.view().preedit.len();
        assert!(segs > 1, "{:?}", s.view().preedit);
        assert_eq!(s.view().focus, Some(0));
        // Picking a candidate on a non-final segment fixes it and moves to the
        // next segment rather than committing the whole sentence.
        assert!(s.pick(0));
        assert!(s.view().commits.is_empty(), "{:?}", s.view().commits);
        assert_eq!(s.view().focus, Some(1));
        // Advance to the last segment and pick there: commits the sentence.
        while s.view().focus.is_some_and(|f| f + 1 < segs) {
            assert!(s.pick(0));
            assert!(s.view().commits.is_empty());
        }
        assert!(s.pick(0));
        assert!(!s.view().commits.is_empty());
        assert!(s.view().preedit.is_empty());
    }

    #[test]
    fn flush_commits_what_is_shown() {
        let (mut s, echo) = session();
        type_str(&mut s, "kyouha");
        echo.answer("きょうは", &["今日は"]);
        s.apply_async_result();
        s.flush();
        assert_eq!(s.view().commits, vec!["今日は"]);
        assert!(s.view().preedit.is_empty());
        // focus moved: the next context starts empty
        type_str(&mut s, "desuyo");
        assert_eq!(echo.context(), "");
    }

    #[test]
    fn flush_does_not_wait_for_pending_conversion() {
        let (mut s, _echo) = session();
        type_str(&mut s, "kyouha");
        let start = std::time::Instant::now();
        s.flush();
        assert!(
            start.elapsed() < std::time::Duration::from_millis(200),
            "flush blocked for {:?}",
            start.elapsed()
        );
        assert_eq!(s.view().commits, vec!["きょうは"]);
        assert!(s.view().preedit.is_empty());
    }

    #[test]
    fn reset_drops_the_composition() {
        let (mut s, _echo) = session();
        type_str(&mut s, "kisha");
        press(&mut s, SPACE, 0);
        s.reset();
        assert_eq!(s.view(), &View::default());
        assert!(!press(&mut s, RETURN, 0));
    }

    #[test]
    fn shift_letters_type_ascii_and_shortcuts_pass() {
        let (mut s, _echo) = session();
        type_str(&mut s, "Linux");
        assert_eq!(s.view().preedit, vec!["Linux"]);
        assert!(press(&mut s, RETURN, 0));
        assert_eq!(s.view().commits, vec!["Linux"]);
        assert!(!press(&mut s, 'c' as u32, MOD_CTRL));
    }

    #[test]
    fn a_paste_goes_to_the_app_after_what_is_typed() {
        const INSERT: u32 = 0xff63;
        for (sym, mods) in [
            ('v' as u32, MOD_CTRL),
            ('V' as u32, MOD_CTRL | MOD_SHIFT),
            (INSERT, MOD_SHIFT),
        ] {
            let (mut s, _echo) = session();
            type_str(&mut s, "kono");
            assert!(!press(&mut s, sym, mods));
            assert_eq!(s.view().commits.len(), 1);
            assert!(s.view().preedit.is_empty());
            type_str(&mut s, "ha");
            assert_eq!(s.view().preedit.concat(), "は");
        }
        let (mut s, _echo) = session();
        type_str(&mut s, "kono");
        assert!(!press(&mut s, 'c' as u32, MOD_CTRL));
        assert!(!s.view().preedit.is_empty());
        assert!(s.view().commits.is_empty());
    }

    #[test]
    fn keys_the_app_gets_forget_the_context() {
        let (mut s, echo) = session();
        type_str(&mut s, "a");
        press(&mut s, RETURN, 0);
        assert!(!press(&mut s, RETURN, 0)); // a newline in the app
        type_str(&mut s, "desuyo");
        assert_eq!(echo.context(), "");
    }

    #[test]
    fn a_space_typed_into_a_direct_field_forgets_the_context() {
        let (mut s, echo) = session();
        type_str(&mut s, "a");
        press(&mut s, RETURN, 0);
        // letters the app gets leave it, as in a normal field with the IME off
        assert!(!type_in(&mut s, "x", Field::Direct, None));
        type_str(&mut s, "desuyo");
        assert_eq!(echo.context(), "あ");
        press(&mut s, RETURN, 0);
        assert!(!type_in(&mut s, " ", Field::Direct, None));
        type_str(&mut s, "desuyo");
        assert_eq!(echo.context(), "");
    }

    #[test]
    fn f11_and_async_translate_update_the_view_and_typing_cancels_in_flight() {
        let (mut s, echo) = session();
        echo.translations
            .borrow_mut()
            .insert("今日は".into(), "Today".into());
        assert!(s.has_translator());
        // nothing composed: F11 is not consumed
        assert!(!press(&mut s, keys::F11, 0));

        type_str(&mut s, "kyouha");
        echo.answer("きょうは", &["今日は"]);
        assert!(s.apply_async_result());

        // F11 starts async translation and shows status
        assert!(press(&mut s, keys::F11, 0));
        assert_eq!(s.view().status, "英訳中…");
        assert_eq!(s.view().preedit, vec!["今日は"]);

        // delivery swaps preedit to English and clears status
        echo.deliver_translation();
        assert!(s.apply_async_result());
        assert_eq!(s.view().preedit, vec!["Today"]);
        assert_eq!(s.view().form, Some(("英訳", "F11")));
        assert!(s.view().status.is_empty());

        // Backspace returns to the converted Japanese preedit without deleting
        assert!(press(&mut s, 0xff08, 0));
        assert_eq!(s.view().preedit, vec!["今日は"]);
        assert!(s.view().form.is_none());

        // Typing while a translation is in flight cancels it and clears status
        assert!(s.translate_async());
        assert_eq!(s.view().status, "英訳中…");
        type_str(&mut s, "a");
        assert!(s.view().status.is_empty());
        echo.deliver_translation();
        assert!(!s.apply_async_result());
        assert_ne!(s.view().preedit, vec!["Today"]);
    }

    #[test]
    fn a_switch_committed_with_enter_leaves_its_message_in_the_view() {
        let (mut s, echo) = session();
        s.bridge.set_saves_settings(false);
        type_str(&mut s, "komando");
        echo.answer("こまんど", &["コマンド"]);
        s.apply_async_result();
        assert!(press(&mut s, SPACE, 0));
        assert!(press(&mut s, DOWN, 0));
        assert_eq!(s.view().preedit, vec!["【ライブ変換をオフ】"]);
        assert!(press(&mut s, RETURN, 0));
        assert!(s.view().commits.is_empty());
        assert!(s.view().candidates.is_empty());
        assert!(
            s.view().status.starts_with("ライブ変換をオフにしました"),
            "{:?}",
            s.view().status
        );
        type_str(&mut s, "a");
        assert!(s.view().status.is_empty());
    }

    #[test]
    fn a_new_engine_keeps_the_input_mode() {
        let (mut s, echo) = session();
        assert!(press(&mut s, 0xff26, 0));
        assert_eq!(s.input_mode(), InputMode::Katakana);
        s.configure_with(&Config::default(), Some(Box::new(echo.clone())));
        assert_eq!(s.input_mode(), InputMode::Katakana);
        type_str(&mut s, "ka");
        assert_eq!(s.view().preedit, vec!["カ"]);
    }

    #[test]
    fn a_conversion_landing_while_translating_is_translated_instead() {
        let (mut s, echo) = session();
        for (ja, en) in [("今日は", "Today"), ("京は", "The capital")] {
            echo.translations.borrow_mut().insert(ja.into(), en.into());
        }
        type_str(&mut s, "kyouha");
        assert!(press(&mut s, keys::F11, 0));
        assert_eq!(s.view().status, "英訳中…");
        echo.answer("きょうは", &["今日は"]);
        assert!(s.apply_async_result());
        assert_eq!(s.view().preedit, vec!["今日は"]);
        echo.deliver_translation();
        s.apply_async_result();
        assert_eq!(s.view().status, "英訳中…");
        echo.deliver_translation();
        assert!(s.apply_async_result());
        assert_eq!(s.view().preedit, vec!["Today"]);
        assert!(s.view().status.is_empty());
    }

    #[test]
    fn session_implicitly_commits_active_conversion_on_next_printable_key() {
        let (mut s, echo) = session();
        type_str(&mut s, "kisha");
        echo.answer("きしゃ", &["記者", "汽車"]);
        s.apply_async_result();
        assert!(press(&mut s, SPACE, 0));
        assert!(press(&mut s, DOWN, 0));
        assert_eq!(s.view().preedit, vec!["汽車"]);
        // Next letter commits "汽車" and immediately begins the new buffer with "n"
        assert!(press(&mut s, 'n' as u32, 0));
        assert_eq!(s.view().commits, vec!["汽車"]);
        assert_eq!(s.view().preedit, vec!["n"]);
        assert!(s.view().candidates.is_empty());
        assert!(press(&mut s, 'i' as u32, 0));
        assert_eq!(s.view().preedit, vec!["に"]);

        // F7 form display: digits also implicitly commit the form and start typing
        assert!(press(&mut s, 0xffc4, 0)); // F7
        assert_eq!(s.view().preedit, vec!["ニ"]);
        assert!(press(&mut s, '2' as u32, 0));
        assert_eq!(s.view().commits, vec!["ニ"]);
        assert_eq!(s.view().preedit, vec!["2"]);
    }

    #[test]
    fn session_preserves_uncommitted_buffer_across_mode_switches() {
        let (mut s, echo) = session();
        type_str(&mut s, "kishak");
        assert_eq!(s.view().preedit, vec!["きしゃk"]);

        // Mode-switch key (Katakana 0xff26) transforms buffer without committing
        assert!(press(&mut s, 0xff26, 0));
        assert_eq!(s.input_mode(), InputMode::Katakana);
        assert!(s.view().commits.is_empty());
        assert_eq!(s.view().preedit, vec!["キシャk"]);

        // Muhenkan (0xff22) cycles Katakana -> HalfKatakana -> Hiragana
        assert!(press(&mut s, 0xff22, 0));
        assert_eq!(s.input_mode(), InputMode::HalfKatakana);
        assert_eq!(s.view().preedit, vec!["ｷｼｬk"]);

        // Programmatic Session::set_input_mode to FullAlnum and HalfAlnum
        s.set_input_mode(InputMode::FullAlnum);
        assert!(s.view().commits.is_empty());
        assert_eq!(s.view().preedit, vec!["ｋｉｓｈａｋ"]);

        s.set_input_mode(InputMode::HalfAlnum);
        assert_eq!(s.view().preedit, vec!["kishak"]);

        // Back to Hiragana, complete syllable, open candidates, and switch mode while converting
        s.set_input_mode(InputMode::Hiragana);
        assert_eq!(s.view().preedit, vec!["きしゃk"]);
        type_str(&mut s, "u");
        echo.answer("きしゃく", &["貴爵", "希釈"]);
        s.apply_async_result();
        assert!(press(&mut s, SPACE, 0));
        assert!(!s.view().candidates.is_empty());

        s.set_input_mode(InputMode::Katakana);
        assert!(s.view().commits.is_empty());
        assert!(s.view().candidates.is_empty());
        assert_eq!(s.view().preedit, vec!["キシャク"]);
        assert!(press(&mut s, RETURN, 0));
        assert_eq!(s.view().commits, vec!["キシャク"]);
    }

    #[test]
    fn session_auto_ascii_handles_urls_paths_and_cli_flags_from_empty_buffer() {
        let (mut s, _) = session_with(|c| {
            c.frontend.mixed_model =
                Some(concat!(env!("CARGO_MANIFEST_DIR"), "/data/mixed").into());
        });
        for sample in [
            "https://example.com/sakura/neko",
            "./crates/ime-core/src/lib.rs",
            "--manifest-path",
        ] {
            type_str(&mut s, sample);
            assert_eq!(s.view().preedit, vec![sample], "{sample}");
            assert!(press(&mut s, RETURN, 0));
            assert_eq!(s.view().commits, vec![sample], "{sample}");
        }
    }

    #[test]
    fn session_same_mode_switch_keeps_mixed_english() {
        let (mut s, _) = session_with(|c| {
            c.frontend.mixed_model =
                Some(concat!(env!("CARGO_MANIFEST_DIR"), "/data/mixed").into());
        });
        type_str(&mut s, "Tokyoni");
        assert_eq!(s.view().preedit, vec!["Tokyoに"]);
        assert!(press(&mut s, 0xff25, 0));
        assert_eq!(s.input_mode(), InputMode::Hiragana);
        assert!(s.view().commits.is_empty());
        assert_eq!(s.view().preedit, vec!["Tokyoに"]);
    }

    #[test]
    fn session_mode_round_trips_keep_mixed_english() {
        let (mut s, _) = session_with(|c| {
            c.frontend.mixed_model =
                Some(concat!(env!("CARGO_MANIFEST_DIR"), "/data/mixed").into());
        });
        type_str(&mut s, "Tokyoni");
        assert!(press(&mut s, 0xff26, 0));
        assert_eq!(s.view().preedit, vec!["Tokyoニ"]);
        assert!(press(&mut s, 0xff25, 0));
        assert_eq!(s.view().preedit, vec!["Tokyoに"]);
        assert!(press(&mut s, 0xff30, 0));
        assert_eq!(s.view().preedit, vec!["Tokyoni"]);
        assert!(press(&mut s, 0xff30, 0));
        assert_eq!(s.view().preedit, vec!["Tokyoに"]);
        assert!(press(&mut s, RETURN, 0));
        assert_eq!(s.view().commits, vec!["Tokyoに"]);

        type_str(&mut s, "GitHubno");
        assert!(press(&mut s, 0xff26, 0));
        assert_eq!(s.view().preedit, vec!["GitHubノ"]);
        assert!(press(&mut s, 0xff22, 0));
        assert_eq!(s.view().preedit, vec!["GitHubﾉ"]);
        assert!(press(&mut s, 0xff22, 0));
        assert_eq!(s.view().preedit, vec!["GitHubの"]);

        let (mut s, _) = session_with(|c| {
            c.frontend.mixed_model =
                Some(concat!(env!("CARGO_MANIFEST_DIR"), "/data/mixed").into());
        });
        assert!(press(&mut s, 0xff26, 0));
        type_str(&mut s, "kyanpu");
        assert_eq!(s.view().preedit, vec!["キャンプ"]);
    }

    #[test]
    fn session_slash_at_start_stays_nakaguro() {
        for mixed in [false, true] {
            let (mut s, _) = session_with(|c| {
                if mixed {
                    c.frontend.mixed_model =
                        Some(concat!(env!("CARGO_MANIFEST_DIR"), "/data/mixed").into());
                }
            });
            type_str(&mut s, "/neko");
            assert_eq!(s.view().preedit, vec!["・ねこ"], "mixed={mixed}");
        }
    }
}
