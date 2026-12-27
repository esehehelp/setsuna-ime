//! Key handlers, candidate window navigation, predictions, and commit transitions.

use chrono::Local;

use crate::char_forms::{self, Form};

use super::state::{
    consumed, hide_candidates, not_consumed, translating, FormShown, Phase, TranslateJob,
};
use super::{Action, EngineBridge, KeyOutcome};

const TRANSLATING: std::time::Duration = std::time::Duration::from_secs(600);

impl EngineBridge {
    /// Ctrl+Delete on the candidate selected (Mozc's
    /// DeleteSelectedCandidate): what was learned to put it up is forgotten;
    /// when nothing was, it is hidden for this reading from now on
    /// (`hidden.jsonl`). Either way it leaves the list open. The kana of the
    /// reading and a list's last candidate stay in it (and are not hidden).
    /// On the predictions open (Tab while typing), the prediction is
    /// forgotten instead (`forget_prediction`).
    pub fn handle_forget_candidate(&mut self) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        let Some(reading) = self.shown_reading() else {
            return not_consumed();
        };
        if self.form_shown().is_some() {
            return consumed(Vec::new());
        }
        if self.comp.prediction.is_some() {
            return self.forget_prediction();
        }
        let (cand, count) = match &self.phase {
            Phase::Converting { seg: Some(s), .. } => {
                let f = &s.segs[s.focus];
                (f.cands.get(f.selected).cloned(), f.cands.len())
            }
            Phase::Converting {
                candidates,
                selected,
                ..
            } => (candidates.get(*selected).cloned(), candidates.len()),
            _ => return not_consumed(),
        };
        let Some(cand) = cand else {
            return consumed(Vec::new());
        };
        let forgot = self
            .learning
            .as_mut()
            .is_some_and(|l| l.forget(&reading, &cand).unwrap_or(false));
        if let Some(history) = self.predictor.as_ref().filter(|_| forgot) {
            if let Err(e) = history.borrow_mut().forget(&reading, &cand) {
                tracing::warn!("prediction forget failed: {e}");
            }
        }
        // a list's last candidate and the kana stay, learned or not
        let stays =
            count <= 1 || cand == reading || cand == crate::kana_candidates::to_katakana(&reading);
        let message = if forgot {
            "学習を取り消しました"
        } else if stays {
            return consumed(vec![Action::Status {
                text: "この候補は非表示にできません".to_string(),
            }]);
        } else if self.ctx.private_field {
            // a field that asks for no learning keeps no history, the
            // candidates hidden there neither
            return consumed(vec![Action::Status {
                text: "この欄では候補を非表示にできません".to_string(),
            }]);
        } else {
            match self.hidden.as_mut().map(|h| h.hide(&reading, &cand)) {
                Some(Ok(())) => "候補を非表示にしました",
                _ => return consumed(Vec::new()),
            }
        };
        let status = Action::Status {
            text: message.to_string(),
        };
        if stays {
            return consumed(vec![status]);
        }
        // out of the list open
        let mut actions = match &mut self.phase {
            Phase::Converting { seg: Some(s), .. } => {
                let f = &mut s.segs[s.focus];
                f.cands.retain(|c| c != &cand);
                f.selected = f.selected.min(f.cands.len().saturating_sub(1));
                self.segment_actions()
            }
            Phase::Converting {
                candidates,
                selected,
                ..
            } => {
                candidates.retain(|c| c != &cand);
                *selected = (*selected).min(candidates.len().saturating_sub(1));
                let (list, sel) = (candidates.clone(), *selected);
                match list.get(sel) {
                    Some(top) => vec![
                        Action::UpdatePreedit {
                            text: self.with_pending(top.clone()),
                        },
                        Action::ShowCandidates {
                            list,
                            selected: sel,
                        },
                    ],
                    // nothing left to show: back to typing
                    None => return consumed(self.close_list()),
                }
            }
            _ => Vec::new(),
        };
        actions.push(status);
        consumed(actions)
    }

    pub fn handle_pin_candidate(&mut self, index: usize) -> KeyOutcome {
        self.finish_list_now(true);
        let Some(reading) = self.list_reading_shown() else {
            return not_consumed();
        };
        let status = |text: &str| Action::Status {
            text: text.to_string(),
        };
        if self.form_shown().is_some() || self.comp.prediction.is_some() {
            return consumed(vec![status("この候補は固定できません")]);
        }
        if self.ctx.private_field {
            return consumed(vec![status("この欄では候補を固定できません")]);
        }
        let cand = match &self.phase {
            Phase::Converting { seg: Some(s), .. } => s.segs[s.focus].cands.get(index).cloned(),
            Phase::Converting { candidates, .. } => candidates.get(index).cloned(),
            _ => return not_consumed(),
        };
        let (Some(cand), Some(pinned)) = (cand, self.pinned.as_mut()) else {
            return consumed(Vec::new());
        };
        let was = pinned.first_of(&reading) == Some(cand.as_str());
        let done = if was {
            pinned.unpin(&reading, &cand)
        } else {
            pinned.pin(&reading, &cand)
        };
        if let Err(e) = done {
            tracing::warn!("pin failed: {e}");
            return consumed(Vec::new());
        }
        let mut actions = match &mut self.phase {
            Phase::Converting { seg: Some(s), .. } => {
                let f = &mut s.segs[s.focus];
                if !was {
                    f.cands.retain(|c| c != &cand);
                    f.cands.insert(0, cand.clone());
                    f.selected = 0;
                }
                self.segment_actions()
            }
            Phase::Converting {
                candidates,
                selected,
                ..
            } => {
                if !was {
                    candidates.retain(|c| c != &cand);
                    candidates.insert(0, cand.clone());
                    *selected = 0;
                }
                let (list, sel) = (candidates.clone(), *selected);
                vec![
                    Action::UpdatePreedit {
                        text: self.with_pending(list[sel].clone()),
                    },
                    Action::ShowCandidates {
                        list,
                        selected: sel,
                    },
                ]
            }
            _ => Vec::new(),
        };
        actions.push(status(if was {
            "固定を解除しました"
        } else {
            "先頭に固定しました"
        }));
        consumed(actions)
    }

    /// Ctrl+Delete on a prediction open: its commits are forgotten
    /// (`Predictor::forget`), so it is predicted no more, and it leaves the
    /// list; with none left, typing goes on. The learning and the hidden
    /// candidates stay as they are: a prediction is no conversion of what
    /// is typed.
    fn forget_prediction(&mut self) -> KeyOutcome {
        let Phase::Converting {
            candidates,
            selected,
            seg: None,
        } = &self.phase
        else {
            return consumed(Vec::new());
        };
        let Some(surface) = candidates.get(*selected).cloned() else {
            return consumed(self.close_list());
        };
        let reading = self
            .comp
            .prediction
            .iter()
            .flatten()
            .find(|p| p.surface == surface)
            .map(|p| p.reading.clone())
            .unwrap_or_default();
        let forgot = self.predictor.as_ref().is_some_and(|p| {
            p.borrow_mut()
                .forget(&reading, &surface)
                .unwrap_or_else(|e| {
                    tracing::warn!("prediction forget failed: {e}");
                    false
                })
        });
        if !forgot {
            return consumed(Vec::new());
        }
        if let Some(p) = self.comp.prediction.as_mut() {
            p.retain(|x| x.surface != surface);
        }
        let Phase::Converting {
            candidates,
            selected,
            ..
        } = &mut self.phase
        else {
            return consumed(Vec::new());
        };
        candidates.retain(|c| *c != surface);
        *selected = (*selected).min(candidates.len().saturating_sub(1));
        let (list, sel) = (candidates.clone(), *selected);
        let Some(top) = list.get(sel).cloned() else {
            return consumed(self.close_list());
        };
        consumed(vec![
            Action::UpdatePreedit { text: top },
            Action::ShowCandidates {
                list,
                selected: sel,
            },
            Action::Status {
                text: "予測候補を削除しました".to_string(),
            },
        ])
    }

    /// Close the candidate window for typing (a list emptied).
    fn close_list(&mut self) -> Vec<Action> {
        self.back_to_composing();
        vec![
            Action::HideCandidates,
            Action::UpdatePreedit {
                text: self.live_preedit(),
            },
        ]
    }

    /// Switch the persistent input mode (`Hiragana`, `Katakana`,
    /// `HalfKatakana`, `FullAlnum`, `HalfAlnum`), preserving and re-rendering
    /// any active composition buffer in-place.
    pub fn handle_switch_mode(&mut self, switch: super::ModeSwitch) -> KeyOutcome {
        let target = match switch {
            super::ModeSwitch::To(m) => m,
            super::ModeSwitch::ToggleKana => self.input_mode.toggle_kana(),
            super::ModeSwitch::CycleKana => self.input_mode.cycle_kana(),
            super::ModeSwitch::ToggleAlnum => self.input_mode.toggle_alnum(),
        };
        consumed(self.set_input_mode(target))
    }

    /// Commit the active `Phase::Converting` result (candidate selection,
    /// segment editing, or F6–F10 / F11 form) so the next printable key can
    /// immediately start a fresh composition buffer.
    fn commit_converting_for_next_input(&mut self) -> Vec<Action> {
        self.finish_list_now(true);
        let clear_status = self.cancel_translate();
        let mut actions = self.commit_converting();
        hide_candidates(&mut actions);
        if let Some(a) = clear_status {
            if !actions
                .iter()
                .any(|x| matches!(x, Action::HideCandidates | Action::Status { .. }))
            {
                actions.push(a);
            }
        }
        self.phase = Phase::Empty;
        actions
    }

    fn ascii_of_punctuation(&self, kana: &str) -> Option<char> {
        self.cfg
            .symbol_to_ascii
            .get(kana)
            .copied()
            .or_else(|| {
                self.cfg
                    .symbols
                    .get("oem102_backslash")
                    .filter(|s| s.as_str() == kana)
                    .map(|_| '\\')
            })
            .or_else(|| {
                let mut it = kana.chars();
                match (it.next(), it.next()) {
                    (Some('〜' | '～'), None) => Some('~'),
                    (Some('¥' | '￥' | '＼'), None) => Some('\\'),
                    (Some(c), None) => crate::char_forms::to_half_ascii(c),
                    _ => None,
                }
            })
    }

    /// Shift+letter: enter (or extend) ASCII composition (or temporary
    /// `Alphabet` phase when `auto_ascii` is off). Commits any pending
    /// non-ASCII composition or conversion first.
    pub fn handle_shifted_alpha(&mut self, c: char) -> KeyOutcome {
        if !c.is_ascii_alphabetic() {
            return not_consumed();
        }
        // kana input: Shift+letter is a kana key (Shift+E: ぃ)
        if crate::romaji_table::active()
            .is_some_and(|t| t.kana_keys || (t.case_sensitive() && t.uses(c)))
        {
            return self.handle_char(c);
        }
        if self.input_mode.is_alnum() {
            return self.type_char(c);
        }
        // Mixed input: the letter joins the composition, its case marking
        // it English.
        if self.composing.is_mixed() {
            return self.handle_char(c);
        }
        if self.cfg.auto_ascii {
            let mut actions = Vec::new();
            match &self.phase {
                Phase::Empty => {}
                Phase::Composing { .. } if self.composing.is_ascii_mode() => {}
                Phase::Composing { .. } => {
                    actions.extend(self.handle_enter().actions);
                }
                Phase::Converting { .. } => {
                    actions.extend(self.commit_converting_for_next_input());
                }
                Phase::Alphabet { buffer } => {
                    let mut buf = buffer.clone();
                    buf.push(c);
                    let mode = self.input_mode;
                    self.composing.set_raw_text(&buf, mode);
                    let preedit = self.live_preedit();
                    self.phase = Phase::Composing {
                        candidates: Vec::new(),
                    };
                    return consumed(vec![Action::UpdatePreedit { text: preedit }]);
                }
            }
            return self.type_char_with_prefix(c, actions);
        }
        let mut actions = match &self.phase {
            Phase::Empty => Vec::new(),
            Phase::Composing { .. } => {
                let outcome = self.handle_enter();
                outcome.actions
            }
            Phase::Converting { .. } => self.commit_converting_for_next_input(),
            Phase::Alphabet { buffer } => {
                // Already in alphabet mode — just append.
                let mut buf = buffer.clone();
                buf.push(c);
                let preedit = buf.clone();
                self.phase = Phase::Alphabet { buffer: buf };
                return KeyOutcome {
                    consumed: true,
                    actions: vec![Action::UpdatePreedit { text: preedit }],
                };
            }
        };
        let buffer = c.to_string();
        let preedit = buffer.clone();
        self.phase = Phase::Alphabet { buffer };
        actions.push(Action::UpdatePreedit { text: preedit });
        KeyOutcome {
            consumed: true,
            actions,
        }
    }

    /// Whether `c` goes to the app as part of a command's name being typed
    /// (`pass_through_commands`).
    fn passes(&mut self, c: char) -> bool {
        if !self.ctx.passing || !matches!(self.phase, Phase::Empty) {
            self.ctx.passing = false;
            return false;
        }
        self.ctx.passing = c.is_ascii_alphanumeric() || "-_:./".contains(c);
        self.ctx.passing
    }

    pub(super) fn take_char(&mut self, c: char) -> KeyOutcome {
        if self.passes(c) {
            return not_consumed();
        }
        // a key the table reads, or a kana typed by a key of its own
        let table_key =
            crate::romaji_table::active().is_some_and(|t| t.uses(c) || ('ぁ'..='ゖ').contains(&c));
        if c.is_ascii_punctuation() && c != '-' && !table_key {
            let sym = crate::config::typed_symbol(c, false, &self.cfg.symbols);
            return self.handle_punctuation(&sym);
        }
        if !c.is_ascii_alphabetic() && !c.is_ascii_digit() && c != '-' && !table_key {
            return not_consumed();
        }
        // In Alphabet phase, letters / digits / hyphen append verbatim
        // (case preserved) to the buffer.
        if let Phase::Alphabet { buffer } = &self.phase {
            let mut buf = buffer.clone();
            buf.push(c);
            let preedit = buf.clone();
            self.phase = Phase::Alphabet { buffer: buf };
            return KeyOutcome {
                consumed: true,
                actions: vec![Action::UpdatePreedit { text: preedit }],
            };
        }
        if self.cfg.digit_select && c.is_ascii_digit() && self.window_open() {
            return self.pick_by_digit(c);
        }
        let case_sensitive =
            crate::romaji_table::active().is_some_and(|t| t.case_sensitive() || t.kana_keys);
        if c.is_ascii_uppercase()
            && !self.composing.is_mixed()
            && !self.input_mode.is_alnum()
            && !case_sensitive
            && self.cfg.auto_ascii
        {
            return self.handle_shifted_alpha(c);
        }
        self.type_char(c)
    }

    /// `c` typed into the composition, committing a conversion first.
    fn type_char(&mut self, c: char) -> KeyOutcome {
        self.type_char_with_prefix(c, Vec::new())
    }

    fn type_char_with_prefix(&mut self, c: char, mut actions: Vec<Action>) -> KeyOutcome {
        if matches!(self.phase, Phase::Converting { .. }) {
            actions.extend(self.commit_converting_for_next_input());
        }
        if matches!(self.phase, Phase::Empty) {
            self.invalidate_engine_results();
            self.composing.reset();
            if let Some(learning) = self.learning.as_mut() {
                learning.load_ahead();
            }
            if let Some(history) = self.predictor.as_ref() {
                history.borrow_mut().load_ahead();
            }
        }
        self.composing.input_char(c);
        self.drop_the_extra_key();
        let candidates = self.dispatch_live();
        let preedit = self.live_preedit();
        self.phase = Phase::Composing { candidates };
        actions.push(Action::UpdatePreedit { text: preedit });
        KeyOutcome {
            consumed: true,
            actions,
        }
    }

    pub fn handle_backspace(&mut self) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        match &self.phase {
            Phase::Empty => not_consumed(),
            Phase::Alphabet { buffer } => {
                let mut buf = buffer.clone();
                buf.pop();
                if buf.is_empty() {
                    self.phase = Phase::Empty;
                    return KeyOutcome {
                        consumed: true,
                        actions: vec![Action::EndComposition],
                    };
                }
                let preedit = buf.clone();
                self.phase = Phase::Alphabet { buffer: buf };
                KeyOutcome {
                    consumed: true,
                    actions: vec![Action::UpdatePreedit { text: preedit }],
                }
            }
            Phase::Converting { .. } => {
                self.back_to_composing();
                let preedit = self.live_preedit();
                KeyOutcome {
                    consumed: true,
                    actions: vec![
                        Action::HideCandidates,
                        Action::UpdatePreedit { text: preedit },
                    ],
                }
            }
            Phase::Composing { .. } => {
                let letters = self.letters_of_the_particle_shown();
                self.take_done();
                for _ in 1..letters {
                    if self.backspace_shown().is_none() {
                        self.composing.delete_left();
                    }
                }
                if let Some(out) = self.backspace_shown() {
                    return out;
                }
                self.composing.delete_left();
                if self.composing.is_empty() {
                    self.invalidate_engine_results();
                    self.phase = Phase::Empty;
                    self.clear_composition();
                    return KeyOutcome {
                        consumed: true,
                        actions: vec![Action::EndComposition],
                    };
                }
                let candidates = self.dispatch_live();
                let preedit = self.live_preedit();
                self.phase = Phase::Composing { candidates };
                KeyOutcome {
                    consumed: true,
                    actions: vec![Action::UpdatePreedit { text: preedit }],
                }
            }
        }
    }

    pub fn handle_space(&mut self) -> KeyOutcome {
        if self.space_is_full_width() {
            return self.commit_space();
        }
        self.convert_by_key(true)
    }

    pub(super) fn space_is_full_width(&self) -> bool {
        self.cfg.full_width_space
            && matches!(self.phase, Phase::Empty)
            && self.input_mode != super::InputMode::HalfAlnum
    }

    pub fn handle_convert(&mut self) -> KeyOutcome {
        match self.phase {
            Phase::Empty => not_consumed(),
            Phase::Alphabet { .. } => consumed(Vec::new()),
            _ => self.convert_by_key(false),
        }
    }

    fn convert_by_key(&mut self, space: bool) -> KeyOutcome {
        let composing = matches!(self.phase, Phase::Composing { .. });
        let last = composing
            && self.cfg.space_last_segment
            && self.composing.live_reading() != super::commands::READING;
        let out = self.convert_typed(space, last);
        if last {
            return self.on_last_segment(out);
        }
        out
    }

    /// `out`, the whole sentence converted (`convert_typed`), as segment
    /// editing on its last segment: the segments before it stay as
    /// converted, the list is that segment's. `out` as it is when the
    /// conversion cannot be cut (no list of its reading yet).
    fn on_last_segment(&mut self, out: KeyOutcome) -> KeyOutcome {
        if !out.consumed || !matches!(self.phase, Phase::Converting { seg: None, .. }) {
            return out;
        }
        if !self.ensure_segmented() {
            // the engine's list of the reading not in yet: cut once it is
            self.comp.last_segment_due = !self.comp.covers_typed;
            return out;
        }
        // the sentence's preedit and list give way to the segments'; what
        // else the conversion did stays
        let mut actions = self.focus_last_segment();
        actions.extend(out.actions.into_iter().filter(|a| {
            !matches!(
                a,
                Action::UpdatePreedit { .. } | Action::ShowCandidates { .. }
            )
        }));
        consumed(actions)
    }

    /// Segment editing on the last segment of the conversion cut, its list
    /// asked for: the segments' preedit and list.
    pub(super) fn focus_last_segment(&mut self) -> Vec<Action> {
        if let Phase::Converting { seg: Some(s), .. } = &mut self.phase {
            s.focus = s.last_word();
        }
        self.query_focused_segment();
        self.segments_converted()
    }

    /// Live conversion shows the conversion of all that is typed (not the
    /// kana Escape brought back, nor one of a reading still being typed).
    pub(super) fn shows_whole_conversion(&self) -> bool {
        self.cfg.live_conversion
            && self.input_mode == super::InputMode::Hiragana
            && !self.composing.is_ascii_mode()
            && matches!(self.phase, Phase::Composing { .. })
            && self.composing.cursor_at_end()
            && self.composing.pending_romaji().is_empty()
            && !self.comp.kana_shown
            && !self.comp.cached_prefix_kanji.is_empty()
            && self.comp.cached_prefix_reading == self.composing.live_reading()
    }

    fn draws_a_sign(&self) -> bool {
        let after = self.ctx.context.trim_end();
        !after.ends_with(|c: char| c.is_ascii_graphic())
            && self
                .symbol_dict
                .as_ref()
                .is_some_and(|dict| dict.leads(&self.composing.full_reading()))
    }

    fn starts_an_english_i(&self) -> bool {
        self.composing.ends_in_lone_i()
            && (self.composing.live_reading().chars().count() > 1
                || self
                    .ctx
                    .context
                    .trim_end()
                    .ends_with(|c: char| c.is_ascii_alphanumeric() || ".,!?;:".contains(c)))
    }

    /// Convert the reading typed (the whole sentence's list), or the next
    /// candidate of a conversion open: by Space (`space`: after English it
    /// types a space), by ← on the conversion live conversion shows or by a
    /// suggestion clicked (no space: the English ones among the segments or
    /// the sentence). `segments`: the conversion opens on its segments
    /// (`on_last_segment`), where a rewrite of the sentence would not show:
    /// none is asked for.
    fn convert_typed(&mut self, space: bool, segments: bool) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        // a command's name ends
        self.ctx.passing = false;
        let was_form = self.form_shown().is_some();
        if was_form {
            // Space after F6–F10 converts the reading as usual.
            self.back_to_composing();
        }
        if !was_form
            && space
            && matches!(self.phase, Phase::Composing { .. })
            && self.composing.is_ascii_mode()
        {
            return self.type_char(' ');
        }
        // letters or symbols the user dictionary has as a reading (`w`)
        if let Some(out) = self.open_typed_words() {
            return out;
        }
        // Mixed input: Space after an English word, or a lone `i` (`i
        // think`), types a space (`Hello world`); Space again, or after
        // Japanese, converts.
        let sign = self.draws_a_sign();
        if space
            && !sign
            && self.input_mode == super::InputMode::Hiragana
            && self.composing.is_mixed()
            && matches!(self.phase, Phase::Composing { .. })
            && self.composing.cursor_at_end()
        {
            if self.composing.ends_with_space() {
                self.composing.trim_end_spaces();
            } else if self.composing.ends_in_english() || self.starts_an_english_i() {
                return self.type_char(' ');
            }
        }
        let mut previous_dates = Vec::new();
        if matches!(self.phase, Phase::Composing { .. }) {
            self.comp.alt = self.alt_for_space();
            if !space || sign {
                // the top with a space after the English is Space's offer
                if let Some(alt) = self.comp.alt.as_mut() {
                    alt.ends_english = false;
                }
            }
            if self.cfg.date_time_enabled {
                previous_dates = self
                    .cfg
                    .char_rules
                    .apply(self.date_time_candidates(&self.composing.full_reading()));
                // Each explicit conversion gets a fresh clock; its later
                // model and segment results reuse this exact instant.
                self.comp.date_time_now = Some(Local::now());
            }
        }
        match &self.phase {
            Phase::Empty => not_consumed(),
            Phase::Alphabet { buffer } => {
                let mut buf = buffer.clone();
                buf.push(' ');
                let preedit = buf.clone();
                self.phase = Phase::Alphabet { buffer: buf };
                KeyOutcome {
                    consumed: true,
                    actions: vec![Action::UpdatePreedit { text: preedit }],
                }
            }
            Phase::Converting { .. } => self.handle_down(),
            Phase::Composing { .. } => {
                let candidates = self.dispatch_live_forced();
                // the engine has the list of this reading already
                let reading = self.composing.hiragana().to_string();
                let ready = reading == self.comp.list_reading;
                let dynamic = self.cfg.date_time_enabled && crate::date_time::is_reading(&reading)
                    // digits or a calculation: their forms need no model,
                    // so the list opens whole before the engine answers
                    || self.cfg.numbers_enabled && crate::numbers::stands_alone(&reading)
                    || sign;
                // A prefix list is not a conversion of the frozen whole reading.
                let candidates = if ready && dynamic {
                    let fresh = self
                        .cfg
                        .char_rules
                        .apply(self.date_time_candidates(&reading));
                    let normal = candidates
                        .into_iter()
                        .filter(|c| !previous_dates.contains(c) || fresh.contains(c))
                        .collect();
                    crate::date_time::insert(&reading, normal, fresh)
                } else if ready {
                    candidates
                } else {
                    Vec::new()
                };
                if candidates.is_empty() {
                    let provisional = self.provisional_conversion();
                    if provisional.is_empty() {
                        return self.handle_enter();
                    }
                    // This also works without a model or while it loads.
                    let mut list = if dynamic {
                        self.finish_list(&reading, None, vec![reading.clone()], true)
                    } else {
                        Vec::new()
                    };
                    // (the user dictionary may suppress them all)
                    if list.is_empty() {
                        list.push(provisional);
                    }
                    self.comp.list_starts = self.list_starts_of(&reading, &[], &[], &list);
                    self.comp.list_reading = if dynamic {
                        reading.clone()
                    } else {
                        String::new()
                    };
                    let mut source = list[0].clone();
                    let list = self.shown_list(list);
                    let first = self.with_pending(list.first().cloned().unwrap_or_default());
                    self.phase = Phase::Converting {
                        candidates: list.clone(),
                        selected: 0,
                        seg: None,
                    };
                    let mut actions = vec![
                        Action::UpdatePreedit { text: first },
                        Action::ShowCandidates { list, selected: 0 },
                    ];
                    if let Some(listed) = (!dynamic).then(|| self.await_list(&reading)).flatten() {
                        actions = listed;
                        if let Phase::Converting { candidates, .. } = &self.phase {
                            source = candidates.first().cloned().unwrap_or(source);
                        }
                    }
                    if !segments {
                        actions.extend(self.start_rewrite(&reading, &source));
                    }
                    return consumed(actions);
                }
                if dynamic && self.comp.cached_prefix_reading == reading {
                    self.cache_conversion(&reading, &candidates);
                }
                // Preserve the model's alignments while adding starts for
                // fresh local candidates (which each cover the whole reading).
                for (text, starts) in self.list_starts_of(&reading, &[], &[], &candidates) {
                    self.comp.list_starts.entry(text).or_insert(starts);
                }
                let source = candidates.first().cloned().unwrap_or_default();
                if ready {
                    // the list opens with the other reading's
                    self.request_alt();
                    self.await_alt();
                }
                let candidates = self.shown_list(candidates);
                let first = self.with_pending(candidates.first().cloned().unwrap_or_default());
                self.phase = Phase::Converting {
                    candidates: candidates.clone(),
                    selected: 0,
                    seg: None,
                };
                let mut actions = vec![
                    Action::UpdatePreedit { text: first },
                    Action::ShowCandidates {
                        list: candidates,
                        selected: 0,
                    },
                ];
                if !segments {
                    actions.extend(self.start_rewrite(&reading, &source));
                }
                consumed(actions)
            }
        }
    }

    /// Space on what was typed when the user dictionary has it as a reading
    /// of letters or symbols (`w` for (笑), as MS-IME takes one): the list
    /// of its words and the input as typed, which no conversion makes (`w`
    /// is no kana; mixed input would type a space after it). `None` when
    /// the dictionary has no such reading.
    fn open_typed_words(&mut self) -> Option<KeyOutcome> {
        if !matches!(self.phase, Phase::Composing { .. }) || !self.composing.cursor_at_end() {
            return None;
        }
        let typed = self.composing.romaji();
        let key = typed.to_ascii_lowercase();
        if !crate::user_dict::is_typed_reading(&key) {
            return None;
        }
        let dict = self.user_dict()?;
        if dict.words(&key).is_empty() {
            return None;
        }
        let mut list = dict.apply(
            &key,
            vec![typed],
            self.lexicon.as_ref().and_then(|l| l.get()),
        );
        if let Some(learning) = self.learning.as_mut() {
            list = learning.rerank(&key, list);
        }
        if let Some(pinned) = self.pinned.as_mut() {
            list = pinned.apply(&key, list);
        }
        if let Some(hidden) = self.hidden.as_mut() {
            list = hidden.filter(&key, list);
        }
        let first = list.first().cloned()?;
        self.invalidate_engine_results();
        self.comp.alt = None;
        self.comp.kana_shown = false;
        self.comp.covers_typed = true;
        self.comp.list_reading = key;
        self.comp.list_starts.clear();
        self.phase = Phase::Converting {
            candidates: list.clone(),
            selected: 0,
            seg: None,
        };
        Some(consumed(vec![
            Action::UpdatePreedit { text: first },
            Action::ShowCandidates { list, selected: 0 },
        ]))
    }

    pub fn handle_enter(&mut self) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        self.commit_composition(true)
    }

    /// Commit what is currently shown without waiting for a pending live
    /// conversion (focus out, input method switch): never blocks the host's
    /// event loop, and keeps the commit aligned with what was displayed.
    pub fn flush_shown(&mut self) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        self.keep_what_is_done();
        self.commit_composition(false)
    }

    fn commit_composition(&mut self, wait: bool) -> KeyOutcome {
        self.ctx.passing = false;
        let non_hiragana =
            self.input_mode != super::InputMode::Hiragana || self.composing.is_ascii_mode();
        // mixed input reading the whole otherwise once typing is done
        // (げんだいぶんめいok: お and a pending k while typed, ok when done):
        // that reading is converted, as Space does (its kana went
        // unconverted); one with no kana is committed as it reads (`ok`: OK)
        let done_otherwise = !non_hiragana && self.composing.reads_otherwise_when_done();
        let convert_done = wait
            && done_otherwise
            && self.cfg.live_conversion
            && matches!(self.phase, Phase::Composing { .. })
            && self.composing.cursor_at_end()
            && !self.comp.kana_shown
            && self
                .composing
                .full_reading()
                .chars()
                .any(|c| matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヺ'));
        if convert_done {
            self.composing.commit_reading();
            self.dispatch_live();
        }
        let converted = self.steady_shown().is_some()
            || self
                .live_preedit()
                .chars()
                .any(super::live_cache::is_converted);
        if wait && !non_hiragana {
            self.await_live_conversion(convert_done);
        }
        let steady = self.steady_shown().filter(|_| converted);
        self.invalidate_engine_results();
        match &self.phase {
            Phase::Empty => not_consumed(),
            Phase::Alphabet { buffer } => {
                let text = buffer.clone();
                self.phase = Phase::Empty;
                if text.is_empty() {
                    return KeyOutcome {
                        consumed: true,
                        actions: vec![Action::EndComposition],
                    };
                }
                self.append_context(&text);
                KeyOutcome {
                    consumed: true,
                    actions: vec![Action::Commit { text }],
                }
            }
            Phase::Converting { .. } => {
                let mut actions = self.commit_converting();
                hide_candidates(&mut actions);
                self.phase = Phase::Empty;
                KeyOutcome {
                    consumed: true,
                    actions,
                }
            }
            Phase::Composing { candidates } => {
                if non_hiragana {
                    let reading = self.composing.full_reading();
                    let text = self.commit_typed();
                    self.phase = Phase::Empty;
                    self.clear_composition();
                    if text.is_empty() {
                        return KeyOutcome {
                            consumed: true,
                            actions: vec![Action::EndComposition],
                        };
                    }
                    if self.input_mode.is_kana() && !reading.is_empty() {
                        self.record_commit(&reading, &text);
                    }
                    self.append_context(&text);
                    return KeyOutcome {
                        consumed: true,
                        actions: vec![Action::Commit { text }],
                    };
                }
                // with the caret moved the preedit is the kana, and so is
                // the commit; so it is when mixed input reads the whole
                // otherwise than what was typed so far and has no kana to
                // convert (`ok`: OK, not お and k)
                let done_otherwise = done_otherwise
                    && !convert_done
                    && (wait || self.comp.cached_prefix_kanji.is_empty());
                // after Escape the kana shown is what goes
                let kana = std::mem::take(&mut self.comp.kana_shown);
                let reading = self.composing.full_reading();
                // a reading too short to convert while typing shows its kana
                // unless a conversion of it is shown: so it is committed (its
                // list, back from the candidate window, committed the first)
                let short = self.too_short(&self.composing.live_reading())
                    && self.comp.cached_prefix_kanji.is_empty();
                let cand_top = candidates
                    .first()
                    .filter(|_| {
                        self.cfg.live_conversion
                            && self.composing.cursor_at_end()
                            && self.comp.list_reading == self.composing.live_reading()
                            && !done_otherwise
                            && !kana
                            && !short
                    })
                    .map(|top| steady.unwrap_or_else(|| top.clone()));
                let text = match cand_top {
                    _ if done_otherwise || kana => self.commit_typed(),
                    Some(t) if !t.is_empty() => format!("{t}{}", self.composing.commit_live_tail()),
                    _ if self.cfg.live_conversion && self.composing.cursor_at_end() => {
                        let text = self.provisional_conversion();
                        format!("{text}{}", self.composing.commit_live_tail())
                    }
                    _ => self.commit_typed(),
                };
                self.phase = Phase::Empty;
                self.clear_composition();
                if text.is_empty() {
                    return KeyOutcome {
                        consumed: true,
                        actions: vec![Action::EndComposition],
                    };
                }
                self.record_commit(&reading, &text);
                self.append_context(&text);
                KeyOutcome {
                    consumed: true,
                    actions: vec![Action::Commit { text }],
                }
            }
        }
    }

    /// Escape steps back, as MS-IME's does: the
    /// candidate window, or a conversion shown live, gives way to the kana
    /// typed, and Escape on the kana clears the composition. Without it the
    /// window goes back to the live conversion, and Escape there clears.
    pub fn handle_escape(&mut self) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        self.ctx.passing = false;
        if let Some(out) = self.give_the_selection_back() {
            return out;
        }
        match &self.phase {
            Phase::Empty => not_consumed(),
            Phase::Alphabet { .. } => {
                self.phase = Phase::Empty;
                KeyOutcome {
                    consumed: true,
                    actions: vec![Action::EndComposition],
                }
            }
            Phase::Converting { .. } => {
                self.back_to_composing();
                if self.cfg.escape_to_kana {
                    self.show_kana();
                }
                let preedit = self.live_preedit();
                KeyOutcome {
                    consumed: true,
                    actions: vec![
                        Action::HideCandidates,
                        Action::UpdatePreedit { text: preedit },
                    ],
                }
            }
            Phase::Composing { .. }
                if self.cfg.escape_to_kana
                    && !self.comp.kana_shown
                    && self.live_preedit() != self.typed(self.composing.preedit()) =>
            {
                self.show_kana();
                consumed(vec![Action::UpdatePreedit {
                    text: self.live_preedit(),
                }])
            }
            Phase::Composing { .. } => consumed(self.cancel()),
        }
    }

    /// Show the kana typed in place of the conversion while typing (the
    /// first Escape): the conversion shown and a result on its
    /// way are dropped; the candidates stay for Space.
    fn show_kana(&mut self) {
        self.invalidate_engine_results();
        self.comp.clear_preview_cache();
        self.comp.kept = None;
        self.comp.kana_shown = true;
    }

    pub fn handle_move_cursor(&mut self, delta: i32) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        // ← on the conversion live conversion shows: its segments to edit,
        // the last one first, as Space on it (`on_last_segment`); the
        // conversion stays, where moving the caret into it brought the kana
        // typed back
        if delta < 0 {
            self.take_done();
        }
        if delta < 0 && self.shows_whole_conversion() {
            self.comp.end_reveal = None;
            let out = self.convert_typed(false, true);
            return self.on_last_segment(out);
        }
        match &self.phase {
            Phase::Composing { .. } => {
                self.composing.move_cursor(delta);
                let candidates = self.dispatch_live();
                let preedit = self.live_preedit();
                self.phase = Phase::Composing { candidates };
                KeyOutcome {
                    consumed: true,
                    actions: vec![Action::UpdatePreedit { text: preedit }],
                }
            }
            Phase::Converting { seg, .. } => {
                // The first ← / → switches to segment editing on the first
                // segment; later ones move the focus.
                let entering = seg.is_none();
                if !self.ensure_segmented() {
                    return consumed(Vec::new());
                }
                if !entering {
                    if let Phase::Converting { seg: Some(s), .. } = &mut self.phase {
                        s.move_focus(delta);
                    }
                }
                self.query_focused_segment();
                consumed(self.segments_converted())
            }
            _ => not_consumed(),
        }
    }

    pub fn handle_up(&mut self) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        self.move_selection(-1)
    }

    /// ↓ steps down the list; while typing it opens the conversion, as
    /// Tab does.
    pub fn handle_down(&mut self) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        if matches!(self.phase, Phase::Composing { .. }) {
            return match self.open_predictions(0) {
                Some(out) => out,
                None => self.handle_space(),
            };
        }
        self.move_selection(1)
    }

    pub fn handle_page_up(&mut self) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        self.move_page(-1)
    }

    pub fn handle_page_down(&mut self) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        self.move_page(1)
    }

    /// Shift+Space: Space while composing; with nothing composed, the space
    /// width plain Space does not type.
    pub fn handle_shift_space(&mut self) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        match self.phase {
            Phase::Empty if self.space_is_full_width() => not_consumed(),
            Phase::Empty => self.commit_space(),
            _ => self.handle_space(),
        }
    }

    fn commit_space(&mut self) -> KeyOutcome {
        let text = "\u{3000}".to_string();
        self.append_context(&text);
        consumed(vec![Action::Commit { text }])
    }

    /// Tab opens the candidates like Space, then steps down (Shift+Tab up).
    pub fn handle_tab(&mut self, back: bool) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        match self.phase {
            Phase::Empty => not_consumed(),
            Phase::Alphabet { .. } => consumed(Vec::new()),
            Phase::Converting { .. } if self.form_shown().is_none() => {
                self.move_selection(if back { -1 } else { 1 })
            }
            Phase::Composing { .. } if self.shows_whole_conversion() => {
                self.correct_uncertain(back)
            }
            _ => self.handle_space(),
        }
    }

    fn correct_uncertain(&mut self, back: bool) -> KeyOutcome {
        let rivals: Vec<(usize, usize, Option<String>)> = self
            .checked_now()
            .map(|c| {
                c.segments
                    .iter()
                    .filter(|s| s.uncertain())
                    .map(|s| (s.start, s.end, s.rival.clone()))
                    .collect()
            })
            .unwrap_or_default();
        self.comp.end_reveal = None;
        let out = self.convert_typed(false, true);
        if !out.consumed
            || !matches!(self.phase, Phase::Converting { seg: None, .. })
            || !self.ensure_segmented()
        {
            return out;
        }
        let flagged = self.uncertain_segments();
        if let Phase::Converting { seg: Some(s), .. } = &mut self.phase {
            let target = if back {
                flagged.last().copied()
            } else {
                flagged.first().copied()
            };
            s.focus = target.unwrap_or(if back { s.last_word() } else { 0 });
            if target.is_some() {
                let seg = &mut s.segs[s.focus];
                let rival = rivals
                    .iter()
                    .find(|(a, b, _)| seg.start < *b && *a < seg.end)
                    .and_then(|(_, _, r)| r.as_ref())
                    .and_then(|r| seg.cands.iter().position(|c| c == r));
                if let Some(i) = rival.or((seg.cands.len() > 1).then_some(1)) {
                    seg.selected = i;
                }
            }
        }
        self.query_focused_segment();
        let mut actions = self.segments_converted();
        actions.extend(out.actions.into_iter().filter(|a| {
            !matches!(
                a,
                Action::UpdatePreedit { .. } | Action::ShowCandidates { .. }
            )
        }));
        consumed(actions)
    }

    /// Delete: remove the kana right of the caret.
    pub fn handle_delete(&mut self) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        match self.phase {
            Phase::Empty => not_consumed(),
            Phase::Composing { .. } => {
                self.composing.delete_right();
                if self.composing.is_empty() {
                    return self.handle_escape();
                }
                let candidates = self.dispatch_live();
                self.phase = Phase::Composing { candidates };
                consumed(vec![Action::UpdatePreedit {
                    text: self.live_preedit(),
                }])
            }
            _ => consumed(Vec::new()),
        }
    }

    /// Home / End: the caret to the start / end of the composition, or the
    /// first / last candidate of the open list.
    pub fn handle_home_end(&mut self, end: bool) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        match self.phase {
            Phase::Empty => not_consumed(),
            Phase::Composing { .. } => {
                self.composing.move_cursor_to_edge(end);
                let candidates = self.dispatch_live();
                self.phase = Phase::Composing { candidates };
                consumed(vec![Action::UpdatePreedit {
                    text: self.live_preedit(),
                }])
            }
            Phase::Converting { .. } if self.window_open() => {
                let Some((selected, n)) = self.selection() else {
                    return consumed(Vec::new());
                };
                let target = if end { n - 1 } else { 0 };
                self.move_selection(target as i32 - selected as i32)
            }
            _ => consumed(Vec::new()),
        }
    }

    /// F6–F10: show the whole composition in `form`. Pressing F9 / F10
    /// again cycles the case (`tokyo` → `TOKYO` → `Tokyo`). Enter commits
    /// it, Space converts the reading as usual, Escape / Backspace go back
    /// to typing.
    pub fn handle_convert_to(&mut self, form: Form) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        let mut actions = Vec::new();
        match &self.phase {
            Phase::Empty => return not_consumed(),
            Phase::Converting { seg: Some(_), .. } => return self.convert_segment_to(form),
            Phase::Alphabet { buffer } => {
                // the typed letters become the composition
                let buffer = buffer.clone();
                self.composing.reset();
                for c in buffer.chars() {
                    self.composing.input_char(c);
                }
                self.phase = Phase::Composing {
                    candidates: Vec::new(),
                };
            }
            _ => {}
        }
        // every letter as romaji: a word taken for English converts too
        let reading = self.composing.kana_reading();
        if reading.is_empty() {
            return consumed(actions);
        }
        let (case, list) = match self.form_shown() {
            Some(f) => (
                if f.form == form && form.cycles_case() {
                    f.case + 1
                } else {
                    0
                },
                f.list.clone(),
            ),
            None => (0, self.current_list()),
        };
        // the list typing has may be of another reading (a shorter one, or
        // the longer one Backspace took from): none of this one, then, nor
        // segments cut from it (← converted that one), nor a commit
        // recorded against it
        let predicted =
            self.comp.prediction.take().is_some() | std::mem::take(&mut self.comp.covers_typed);
        let list = if !predicted && self.comp.list_reading == self.composing.live_reading() {
            list
        } else {
            self.comp.list_reading.clear();
            Vec::new()
        };
        let mut text = char_forms::convert(form, &reading, &self.composing.romaji(), case);
        if matches!(form, Form::Hiragana | Form::Katakana) {
            text = self.cfg.char_rules.with_marks(text);
        }
        self.comp.seg_requests.clear();
        self.comp.form = Some(FormShown {
            form,
            case,
            text: text.clone(),
            list,
        });
        self.phase = Phase::Converting {
            candidates: vec![text.clone()],
            selected: 0,
            seg: None,
        };
        actions.push(Action::HideCandidates);
        actions.push(Action::UpdatePreedit { text });
        consumed(actions)
    }

    pub(super) fn translate_source(&self) -> Option<String> {
        let live = self.comp.list_reading == self.composing.live_reading();
        let source = match &self.phase {
            Phase::Empty => return None,
            Phase::Alphabet { buffer } => buffer.clone(),
            Phase::Converting { seg: Some(s), .. } => s.text(),
            Phase::Converting { .. } if self.shown_form() == Some(Form::English) => return None,
            Phase::Converting {
                candidates,
                selected,
                ..
            } => candidates.get(*selected).cloned().unwrap_or_default(),
            Phase::Composing { candidates } => match (self.done_shown(), candidates.first()) {
                (Some(done), _) => done.to_string(),
                (None, Some(top)) if live => top.clone(),
                _ => self.composing.kana_reading(),
            },
        };
        (!source.trim().is_empty()).then_some(source)
    }

    pub(super) fn ahead_delay(&self) -> Option<std::time::Duration> {
        self.cfg.translate_ahead.filter(|_| {
            self.translated_at
                .is_some_and(|t| t.elapsed() < TRANSLATING)
        })
    }

    pub(super) fn translate_ahead(&mut self) {
        if self.translation_timeout_for().is_some() {
            return;
        }
        if matches!(self.phase, Phase::Converting { .. }) {
            self.translate_conversion_ahead();
            return;
        }
        let due = self
            .comp
            .translate_due
            .is_some_and(|d| std::time::Instant::now() >= d);
        if !due {
            return;
        }
        self.comp.translate_due = None;
        let live = self.comp.list_reading == self.composing.live_reading();
        if !live || !matches!(self.phase, Phase::Composing { .. }) {
            return;
        }
        if let (Some(source), Some(client)) = (self.translate_source(), &self.client) {
            client.pretranslate(&source);
        }
    }

    fn translate_conversion_ahead(&mut self) {
        self.comp.translate_due = None;
        let (Some(delay), Some(source)) = (self.ahead_delay(), self.translate_source()) else {
            return;
        };
        let now = std::time::Instant::now();
        match &mut self.comp.conversion_ahead {
            Some((asked, due)) if *asked == source => {
                if due.is_some_and(|d| now >= d) {
                    *due = None;
                    if let Some(client) = &self.client {
                        client.pretranslate(&source);
                    }
                }
            }
            slot => *slot = Some((source, Some(now + delay))),
        }
    }

    pub(super) fn translate_ahead_for(&self) -> Option<std::time::Duration> {
        let now = std::time::Instant::now();
        match &self.phase {
            Phase::Composing { .. } => self
                .comp
                .translate_due
                .map(|d| d.saturating_duration_since(now)),
            Phase::Converting { .. } if self.ahead_delay().is_some() => {
                let source = self.translate_source()?;
                match &self.comp.conversion_ahead {
                    Some((asked, due)) if *asked == source => {
                        due.map(|d| d.saturating_duration_since(now))
                    }
                    _ => Some(std::time::Duration::ZERO),
                }
            }
            _ => None,
        }
    }

    pub(super) fn apply_translation(&mut self, text: String, live: bool) -> Vec<Action> {
        if let Phase::Alphabet { buffer } = &self.phase {
            let buffer = buffer.clone();
            self.composing.reset();
            for c in buffer.chars() {
                self.composing.input_char(c);
            }
        }
        let list = if live {
            self.current_list()
        } else {
            Vec::new()
        };
        if !live {
            self.comp.list_reading.clear();
        }
        self.comp.seg_requests.clear();
        self.comp.translate = None;
        self.comp.translate_status = false;
        self.comp.form = Some(FormShown {
            form: Form::English,
            case: 0,
            text: text.clone(),
            list,
        });
        self.phase = Phase::Converting {
            candidates: vec![text.clone()],
            selected: 0,
            seg: None,
        };
        vec![Action::HideCandidates, Action::UpdatePreedit { text }]
    }

    pub fn handle_translate(&mut self) -> KeyOutcome {
        self.finish_list_now(true);
        if matches!(self.phase, Phase::Empty) {
            return not_consumed();
        }
        let live = self.comp.list_reading == self.composing.live_reading();
        let Some(source) = self.translate_source() else {
            return consumed(Vec::new());
        };
        self.translated_at = Some(std::time::Instant::now());
        let translation = self
            .client
            .as_ref()
            .and_then(|c| c.translate(&source, self.cfg.translate_wait));
        let Some(text) = translation else {
            return consumed(self.translation_failed());
        };
        consumed(self.apply_translation(text, live))
    }

    /// Start a translation without blocking the UI thread when the client
    /// supports async translation (`start_translate`), showing `英訳中…` until
    /// [`Self::apply_async_result`] takes the answer; falls back to
    /// [`Self::handle_translate`] otherwise.
    pub fn handle_translate_async(&mut self) -> KeyOutcome {
        self.start_translation(None)
    }

    pub fn handle_translate_nonblocking(&mut self) -> KeyOutcome {
        self.start_translation(Some(std::time::Instant::now()))
    }

    pub(super) fn start_translation(
        &mut self,
        nonblocking_since: Option<std::time::Instant>,
    ) -> KeyOutcome {
        self.finish_list_now(true);
        if matches!(self.phase, Phase::Empty) {
            return not_consumed();
        }
        let live = self.comp.list_reading == self.composing.live_reading();
        let Some(source) = self.translate_source() else {
            return consumed(Vec::new());
        };
        self.translated_at = Some(std::time::Instant::now());
        if self
            .comp
            .translate
            .as_ref()
            .is_some_and(|j| j.source == source)
            && !self.translation_expired()
        {
            return consumed(vec![translating()]);
        }
        let req_id = self.next_req_id();
        if self
            .client
            .as_ref()
            .is_some_and(|c| c.start_translate(req_id, &source))
        {
            self.comp.translate = Some(TranslateJob {
                req_id,
                source,
                live,
                nonblocking_since,
            });
            self.comp.translate_status = true;
            return consumed(vec![translating()]);
        }
        if nonblocking_since.is_some() {
            return consumed(self.translation_failed());
        }
        self.handle_translate()
    }

    pub(super) fn translation_timeout_for(&self) -> Option<std::time::Duration> {
        let since = self.comp.translate.as_ref()?.nonblocking_since?;
        Some(self.cfg.translate_wait.saturating_sub(since.elapsed()))
    }

    pub(super) fn translation_expired(&self) -> bool {
        self.translation_timeout_for().is_some_and(|d| d.is_zero())
    }

    pub(super) fn translation_failed(&mut self) -> Vec<Action> {
        self.comp.translate = None;
        self.comp.translate_status = true;
        vec![Action::Status {
            text: "英訳できませんでした".to_string(),
        }]
    }

    /// Drop any in-flight async translation and clear its status line when the
    /// user moves on with another key.
    pub fn cancel_translate(&mut self) -> Option<Action> {
        let had =
            self.comp.translate.take().is_some() | std::mem::take(&mut self.comp.translate_status);
        had.then(|| Action::Status {
            text: String::new(),
        })
    }

    /// The candidates of the whole reading the screen holds: the typing
    /// phase's, or the open list's when it is not provisional.
    pub(super) fn current_list(&self) -> Vec<String> {
        match &self.phase {
            Phase::Composing { candidates } => candidates.clone(),
            Phase::Converting { candidates, .. } if !self.comp.list_reading.is_empty() => {
                candidates.clone()
            }
            _ => Vec::new(),
        }
    }

    /// Leave Converting for typing, keeping the reading's candidates (Enter
    /// then commits the conversion the preedit shows).
    fn back_to_composing(&mut self) {
        // the predictions are no conversion of what is typed, nor are the
        // words of letters typed
        let predicted =
            self.comp.prediction.take().is_some() | std::mem::take(&mut self.comp.covers_typed);
        self.comp.last_segment_due = false;
        if predicted {
            self.comp.list_reading.clear();
        }
        self.comp.seg_form = None;
        let mut list = match self.form_shown() {
            _ if predicted => Vec::new(),
            Some(f) => f.list.clone(),
            None => self.current_list(),
        };
        // typing shows (and Enter commits) the engine's conversion; the
        // rewrite stays for the next conversion of the same reading
        if let Some(text) = self.rewrite_shown() {
            list.retain(|c| *c != text);
        }
        self.comp.form = None;
        // a segment's conversion on its way is none of what is typed (きしゃ
        // of 記者の記者's last segment, converted after 記者の, was taken for
        // the start of きしゃのきしゃ)
        if !self.comp.seg_requests.is_empty() {
            self.invalidate_engine_results();
        }
        self.comp.seg_requests.clear();
        self.phase = Phase::Composing {
            candidates: Vec::new(),
        };
        let dispatched = self.dispatch_live();
        self.phase = Phase::Composing {
            candidates: if list.is_empty() { dispatched } else { list },
        };
    }

    /// Whether the candidate window is open (Converting, not an F6–F10
    /// form).
    pub(super) fn window_open(&self) -> bool {
        self.is_converting() && self.form_shown().is_none()
    }

    /// (selected index, list length) of the open list: the focused
    /// segment's while editing segments.
    fn selection(&self) -> Option<(usize, usize)> {
        let (selected, n) = match &self.phase {
            Phase::Converting { seg: Some(s), .. } => {
                let f = &s.segs[s.focus];
                (f.selected, f.cands.len())
            }
            Phase::Converting {
                candidates,
                selected,
                ..
            } => (*selected, candidates.len()),
            _ => return None,
        };
        (n > 0).then_some((selected, n))
    }

    fn kept_from_the_app(&self) -> KeyOutcome {
        if self.is_active() {
            consumed(Vec::new())
        } else {
            not_consumed()
        }
    }

    /// PageUp / PageDown: the same slot on the previous / next page,
    /// wrapping around (past a segment's last page: its continuation).
    fn move_page(&mut self, dir: i32) -> KeyOutcome {
        let Some((selected, n)) = self.selection() else {
            return self.kept_from_the_app();
        };
        let ps = self.cfg.page_size;
        let pages = n.div_ceil(ps) as i32;
        let page = (selected / ps) as i32;
        if dir > 0 && page + 1 >= pages && self.continue_focused() {
            return consumed(self.segments_converted());
        }
        let target_page = (page + dir).rem_euclid(pages) as usize;
        let target = (target_page * ps + selected % ps).min(n - 1);
        self.move_selection(target as i32 - selected as i32)
    }

    /// Digit `c` with the window open: pick that candidate of the page and
    /// commit it, or, editing segments, fix the focused segment's and move
    /// to the next one (committing after the last).
    fn pick_by_digit(&mut self, c: char) -> KeyOutcome {
        let slot = match c.to_digit(10) {
            Some(0) => 10,
            Some(d) => d as usize,
            None => return not_consumed(),
        };
        let Some((selected, n)) = self.selection() else {
            return consumed(Vec::new());
        };
        let index = selected / self.cfg.page_size * self.cfg.page_size + slot - 1;
        if slot > self.cfg.page_size || index >= n {
            return consumed(Vec::new());
        }
        self.handle_pick(index)
    }

    /// Pick candidate `index` of the open list (or suggestions) and accept it:
    /// commits it, or, while editing segments, fixes the focused segment and
    /// moves to the next one (committing after the last), matching digit keys.
    pub fn handle_pick(&mut self, index: usize) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        let picked = self.handle_select(index);
        if !picked.consumed {
            return picked;
        }
        let mut actions = picked.actions;
        let last_segment = match &self.phase {
            Phase::Converting { seg: Some(s), .. } => s.focus >= s.last_word(),
            _ => true,
        };
        let next = if last_segment {
            self.handle_enter()
        } else {
            self.handle_move_cursor(1)
        };
        actions.extend(next.actions);
        consumed(actions)
    }

    /// Pick candidate `index` of the open list (a click in the candidate
    /// window): the same as moving the selection there with ↑ / ↓.
    /// While typing it picks from [`Self::suggestions`]: the conversion
    /// opens on that candidate.
    pub fn handle_select(&mut self, index: usize) -> KeyOutcome {
        // the list the preview went without, whole for this key
        self.finish_list_now(true);
        if matches!(self.phase, Phase::Composing { .. }) {
            if let Some(want) = self.suggestions().get(index).cloned() {
                // the suggestion picked, where the whole sentence's list has
                // it (mixed input's puts the other reading's in: it is not
                // the suggestions' order); a sentence, not the last segment
                // Space may open, nor a space after English. A list without
                // it opens as Space opens it: another candidate at the same
                // place is not the one clicked.
                let mut actions = self.convert_typed(false, false).actions;
                let at = match &self.phase {
                    Phase::Converting {
                        candidates,
                        seg: None,
                        ..
                    } => candidates.iter().position(|c| *c == want),
                    _ => None,
                };
                if let Some(at) = at {
                    actions.extend(self.handle_select(at).actions);
                }
                return consumed(actions);
            }
        }
        let current = match &self.phase {
            Phase::Converting { seg: Some(s), .. } => s.segs[s.focus].selected,
            Phase::Converting { selected, .. } => *selected,
            _ => return not_consumed(),
        };
        self.move_selection(index as i32 - current as i32)
    }

    fn move_selection(&mut self, delta: i32) -> KeyOutcome {
        if let Some(s) = self.segmented() {
            let focused = &s.segs[s.focus];
            // past the last candidate: more of them rather than round to the first
            if delta > 0
                && focused.selected + delta as usize >= focused.cands.len()
                && self.continue_focused()
            {
                return consumed(self.segments_converted());
            }
        }
        if let Phase::Converting { seg: Some(s), .. } = &mut self.phase {
            let focused = &mut s.segs[s.focus];
            let n = focused.cands.len().max(1) as i32;
            focused.selected = (focused.selected as i32 + delta).rem_euclid(n) as usize;
            self.query_focused_segment();
            return consumed(self.segments_converted());
        }
        let Phase::Converting {
            candidates,
            selected,
            ..
        } = &mut self.phase
        else {
            return self.kept_from_the_app();
        };
        let n = candidates.len();
        if n == 0 {
            return self.kept_from_the_app();
        }
        let cur = *selected as i32;
        let new_sel = ((cur + delta).rem_euclid(n as i32)) as usize;
        *selected = new_sel;
        let text = candidates[new_sel].clone();
        let list_snap = candidates.clone();
        let text = self.with_pending(text);
        KeyOutcome {
            consumed: true,
            actions: vec![
                Action::UpdatePreedit { text },
                Action::ShowCandidates {
                    list: list_snap,
                    selected: new_sel,
                },
            ],
        }
    }

    pub(super) fn take_punctuation(&mut self, kana: &str) -> KeyOutcome {
        // `/command`, `$skill`, `@file` at a line's start or after a space:
        // to the app as typed, its name too
        let ascii = |c: char| match c {
            '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            '・' => '/',
            c => c,
        };
        let typed: Vec<char> = kana.chars().map(ascii).collect();
        if let [c] = typed[..] {
            if self.passes(c) {
                return not_consumed();
            }
            if self.cfg.pass_commands
                && matches!(self.phase, Phase::Empty)
                && self.ctx.at_word_start == Some(true)
                && matches!(c, '/' | '$' | '@')
            {
                self.ctx.passing = true;
                return not_consumed();
            }
        }
        // a key the romaji table reads (AZIK's `;`, kana input's `,`) goes
        // into the composition
        if !self.input_mode.is_alnum() && !self.composing.is_ascii_mode() {
            if let Some(table) = crate::romaji_table::active() {
                let ascii: Vec<char> = kana
                    .chars()
                    .map(|c| match c {
                        '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
                        '、' => ',',
                        '。' => '.',
                        '・' => '/',
                        '「' => '[',
                        '」' => ']',
                        '￥' => '¥',
                        c => c,
                    })
                    .collect();
                if let [c] = ascii[..] {
                    if table.uses(c) && !matches!(self.phase, Phase::Alphabet { .. }) {
                        return self.handle_char(c);
                    }
                }
            }
        }
        let ascii_char = self.ascii_of_punctuation(kana);
        // Sentence punctuation right after English, in a sentence with no
        // Japanese (`mixed::english_after`): as typed, not 、。！. After the
        // English typed with Shift it goes on with it; after an English text
        // committed it is committed. Mixed input decides it per span.
        let sentence_punct = match typed[..] {
            ['。'] => Some('.'),
            ['、'] => Some(','),
            [c @ ('.' | ',' | '!' | '?' | ';' | ':')] => Some(c),
            _ => None,
        };
        if let Some(c) = sentence_punct {
            match &self.phase {
                _ if !self.cfg.sentence_case || self.input_mode.is_alnum() => {}
                Phase::Alphabet { buffer }
                    if crate::mixed::english_mark_after(
                        c,
                        &format!("{}{buffer}", self.ctx.context),
                    ) =>
                {
                    let buf = format!("{buffer}{c}");
                    self.phase = Phase::Alphabet {
                        buffer: buf.clone(),
                    };
                    return consumed(vec![Action::UpdatePreedit { text: buf }]);
                }
                Phase::Empty if crate::mixed::english_mark_after(c, &self.ctx.context) => {
                    let text = c.to_string();
                    self.append_context(&text);
                    return consumed(vec![Action::Commit { text }]);
                }
                _ => {}
            }
        }
        let prefix = if matches!(self.phase, Phase::Converting { .. }) {
            self.commit_converting_for_next_input()
        } else {
            Vec::new()
        };
        if self.composing.is_ascii_mode() {
            let mut actions = prefix;
            if matches!(self.phase, Phase::Empty) {
                self.invalidate_engine_results();
                self.composing.reset();
            }
            self.composing.input_punctuation(kana, ascii_char);
            let candidates = self.dispatch_live();
            let preedit = self.live_preedit();
            self.phase = Phase::Composing { candidates };
            actions.push(Action::UpdatePreedit { text: preedit });
            return consumed(actions);
        }
        // The period key right after a digit types `.` (3.5, and 3. before
        // the 5): a 。 there is next to never meant. Mixed input shows it so
        // itself (`mixed::render_parts`).
        let kana = if kana == "。"
            && !self.composing.is_mixed()
            && matches!(self.phase, Phase::Composing { .. })
            && self.composing.digit_before_cursor()
        {
            "."
        } else {
            kana
        };
        if matches!(self.phase, Phase::Empty | Phase::Alphabet { .. }) {
            self.invalidate_engine_results();
        }
        // Mixed input: the symbol goes in as typed and shows per span
        // (`example.com`, 。 after Japanese).
        if self.composing.is_mixed() && !matches!(self.phase, Phase::Alphabet { .. }) {
            // A symbol with no name in the config comes full width.
            let typed = self.cfg.mixed_symbols.get(kana).copied().or_else(|| {
                let mut chars = kana.chars();
                match (chars.next(), chars.next()) {
                    (Some(c @ '\u{FF01}'..='\u{FF5E}'), None) => {
                        char::from_u32(c as u32 - 0xFF01 + 0x21)
                    }
                    (Some('￥' | '¥'), None) => Some('\\'),
                    (Some(c), None) if c.is_ascii_punctuation() => Some(c),
                    _ => None,
                }
            });
            if let Some(c) = typed {
                return self.type_char_with_prefix(c, prefix);
            }
        }
        // In Alphabet mode punctuation commits the buffer (same as Enter)
        // and then starts a fresh punctuation composition. Matches MS-IME:
        // typing `!` while in temp-alphabet mode ends it.
        if let Phase::Alphabet { buffer } = &self.phase {
            let text = buffer.clone();
            self.phase = Phase::Empty;
            let mut actions = prefix;
            if !text.is_empty() {
                self.append_context(&text);
                actions.push(Action::Commit { text });
            }
            self.composing.reset();
            self.composing.input_punctuation(kana, ascii_char);
            let candidates = self.dispatch_live();
            let preedit = self.live_preedit();
            self.phase = Phase::Composing { candidates };
            actions.push(Action::UpdatePreedit { text: preedit });
            return KeyOutcome {
                consumed: true,
                actions,
            };
        }
        let mut actions = prefix;
        if matches!(self.phase, Phase::Empty) {
            self.composing.reset();
        }
        self.composing.input_punctuation(kana, ascii_char);
        let candidates = self.dispatch_live();
        let preedit = self.live_preedit();
        self.phase = Phase::Composing { candidates };
        actions.push(Action::UpdatePreedit { text: preedit });
        KeyOutcome {
            consumed: true,
            actions,
        }
    }

    fn commit_typed(&mut self) -> String {
        let marked = !self.composing.is_ascii_mode();
        let text = self.composing.commit();
        if marked {
            self.typed(text)
        } else {
            text
        }
    }

    /// Record a commit for prediction (and as the commit before the next).
    fn record_commit(&mut self, reading: &str, text: &str) {
        if self.ctx.private_field {
            return;
        }
        if let Some(p) = self.predictor.as_ref() {
            if let Err(e) = p.borrow_mut().record(reading, text, self.commit_before()) {
                tracing::warn!("prediction record failed: {e}");
            }
        }
        self.ctx.last_commit = text.to_string();
    }

    /// Open the predictions as the candidate list, `selected` chosen: Tab
    /// while typing.
    fn open_predictions(&mut self, selected: usize) -> Option<KeyOutcome> {
        let preds = self.predictions();
        if preds.is_empty() {
            return None;
        }
        let list: Vec<String> = preds.iter().map(|p| p.surface.clone()).collect();
        let selected = selected.min(list.len() - 1);
        if let Some(dict) = self.external_dict() {
            for p in preds.iter().filter(|p| dict.has(&p.reading, &p.surface)) {
                self.comp
                    .external_shown
                    .insert((p.reading.clone(), p.surface.clone()));
            }
        }
        self.stop_rewrite();
        self.comp.prediction = Some(preds);
        self.comp.list_reading.clear();
        self.phase = Phase::Converting {
            candidates: list.clone(),
            selected,
            seg: None,
        };
        Some(consumed(vec![
            Action::UpdatePreedit {
                text: list[selected].clone(),
            },
            Action::ShowCandidates { list, selected },
        ]))
    }

    fn commit_converting(&mut self) -> Vec<Action> {
        if let Some(actions) = self.run_command() {
            return actions;
        }
        let Phase::Converting {
            candidates,
            selected,
            seg,
        } = &self.phase
        else {
            return vec![];
        };
        // What is committed, and the choice to learn: the sentence the user
        // ended up with over the one shown first.
        let (text, learn) = match seg {
            Some(s) => {
                let text = s.text();
                let learn = (text != s.initial).then(|| (s.full_reading(), s.initial.clone()));
                (text, learn)
            }
            None => {
                let text = candidates.get(*selected).cloned().unwrap_or_default();
                // over a rewrite first, the engine's top is what was passed over
                let top = match self.rewrite_shown() {
                    Some(r) if candidates.first() == Some(&r) => 1,
                    _ => 0,
                };
                let learn = (*selected > top && !self.comp.list_reading.is_empty())
                    .then(|| (self.comp.list_reading.clone(), candidates[top].clone()));
                (text, learn)
            }
        };
        // a prediction: no choice to learn, but its use to record
        let prediction = self.comp.prediction.take().map(|p| {
            let reading = p
                .iter()
                .find(|x| x.surface == text)
                .map(|x| x.reading.clone())
                .unwrap_or_default();
            (reading, text.clone())
        });
        // nor a date or a time the reading generated, another one each day
        let external = match seg {
            Some(s) => (0..s.segs.len()).any(|k| {
                let g = &s.segs[k];
                g.cands
                    .get(g.selected)
                    .is_some_and(|c| self.is_external_word(&s.reading_of(k), c))
            }),
            None => match &prediction {
                Some((r, _)) => self.is_external_word(r, &text),
                None => self.is_external_word(&self.comp.list_reading, &text),
            },
        };
        let learn = learn.filter(|(reading, _)| {
            !self.ctx.private_field
                && prediction.is_none()
                && !external
                && !crate::date_time::writes_generated(reading, &text)
                && !crate::char_forms::has_a_width_of_its_own(reading, &text)
        });
        if let (Some((reading, rejected)), Some(learning)) = (learn, self.learning.as_mut()) {
            if let Err(e) = learning.record_with(
                &reading,
                &text,
                &rejected,
                self.lexicon.as_ref().and_then(|l| l.get()),
            ) {
                tracing::warn!("learning record failed: {e}");
            }
        }
        let reading = match &prediction {
            Some((r, _)) => r.clone(),
            None if !self.comp.list_reading.is_empty() && seg.is_none() => {
                self.comp.list_reading.clone()
            }
            None => self.composing.full_reading(),
        };
        let covers_typed = std::mem::take(&mut self.comp.covers_typed);
        let tail = if self.form_shown().is_none() && prediction.is_none() && !covers_typed {
            self.composing.commit_tail()
        } else {
            // a prediction covers what was still being typed
            self.composing.reset();
            String::new()
        };
        if external || self.shown_form() == Some(Form::English) {
            self.ctx.last_commit.clear();
        } else {
            self.record_commit(&reading, &text);
        }
        let text = format!("{text}{tail}");
        self.invalidate_engine_results();
        self.clear_composition();
        if !text.is_empty() {
            self.append_context(&text);
            vec![Action::Commit { text }]
        } else {
            vec![Action::EndComposition]
        }
    }
}
