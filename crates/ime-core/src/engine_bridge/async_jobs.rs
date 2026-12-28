//! Async result handling (engine conversion, alternate reading, LLM
//! rewrite), the idle ticks, and composition invalidation.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::engine_client::EngineResult;

use super::state::{
    rewriting, without_what_is_typed_again, Phase, RewriteJob, ALT_WAIT, ENTER_WAIT, LIST_WAIT,
};
use super::{Action, EngineBridge};

impl EngineBridge {
    /// Called on the UI thread when the engine client notifies a completed
    /// convert. We accept the result as long as its `reading`
    /// is still a **prefix** of the current hiragana — if the user kept
    /// typing while the engine was converting, the newly-typed tail will
    /// show as raw kana after the cached prefix (no whole-string
    /// flicker). If the user back-spaced past the cached prefix the
    /// result is dropped.
    pub fn apply_async_result(&mut self) -> Vec<Action> {
        let mut actions = self.apply_engine_result();
        actions.extend(self.apply_rewrite_result());
        actions.extend(self.apply_translate_result());
        actions
    }

    fn apply_translate_result(&mut self) -> Vec<Action> {
        let Some((req_id, result)) = self.client.as_ref().and_then(|c| c.take_translation()) else {
            return Vec::new();
        };
        let Some(job) = self.comp.translate.as_ref().filter(|j| j.req_id == req_id) else {
            return Vec::new();
        };
        if self.translation_expired() {
            return self.translation_failed();
        }
        let (live, since) = (job.live, job.nonblocking_since);
        match self.translate_source() {
            Some(now) if now == job.source => {}
            Some(_) => {
                self.comp.translate = None;
                return self.start_translation(since).actions;
            }
            None => return self.cancel_translate().into_iter().collect(),
        }
        match result {
            Some(text) => self.apply_translation(text, live),
            None => self.translation_failed(),
        }
    }

    /// The engine's latest result. The live conversion asked for is on its
    /// way no more once a result of it or of a later request is taken: the
    /// client keeps the latest only.
    fn take_result(&mut self) -> Option<EngineResult> {
        let result = self.client.as_ref()?.take_latest()?;
        self.unanswered = false;
        if self
            .comp
            .live_out
            .as_ref()
            .is_some_and(|(id, _, _)| result.req_id >= *id)
        {
            self.comp.live_out = None;
        }
        Some(result)
    }

    fn apply_engine_result(&mut self) -> Vec<Action> {
        let Some(mut result) = self.take_result() else {
            return Vec::new();
        };
        if result.req_id < self.result_floor {
            return Vec::new();
        }
        if result.round_trip_ms > 0.0 {
            // a slow one (the first after a while) counts as a little slow
            let ms = result.round_trip_ms.min(10.0);
            self.live_rtt_ms = if self.live_rtt_ms == 0.0 {
                ms
            } else {
                let error = (ms - self.live_rtt_ms).abs();
                self.live_rtt_deviation_ms = 0.8 * self.live_rtt_deviation_ms + 0.2 * error;
                0.8 * self.live_rtt_ms + 0.2 * ms
            };
        }
        if let Some((id, typed)) = self.comp.done_out.take() {
            if id == result.req_id {
                return self.show_done_converted(&typed, result);
            }
            self.comp.done_out = (id > result.req_id).then_some((id, typed));
        }
        // live typing: the preview shows the first candidate, which the
        // lexicon's costs never change; the whole list, which waits for them,
        // is made when it is wanted (`finish_list_now`): at the frontend's
        // next idle (`tick`), or at a key but one typed into the reading
        let alternate = self
            .comp
            .alt
            .as_ref()
            .is_some_and(|alt| alt.req_id == Some(result.req_id));
        let current_hira = self.composing.live_reading();
        if !alternate && self.segmented().is_none() {
            let usable = match self.phase {
                Phase::Composing { .. } => {
                    self.input_mode == super::InputMode::Hiragana
                        && !self.composing.is_ascii_mode()
                        && current_hira.starts_with(&result.reading)
                }
                Phase::Converting { .. } => {
                    current_hira == result.reading
                        && self.form_shown().is_none()
                        && self.comp.prediction.is_none()
                        && !self.comp.covers_typed
                }
                _ => false,
            };
            if !usable {
                return Vec::new();
            }
        }
        if let (Some(words), Some(text)) = (result.first_analysis.take(), result.candidates.first())
        {
            if result.context == self.ctx.context && !result.reading.is_empty() {
                self.remember_analysis(
                    crate::engine_client::AnalyzeRequest {
                        text: text.clone(),
                        context: result.context.clone(),
                        reading: Some(result.reading.clone()),
                    },
                    words,
                );
            }
        }
        let quick = self.cfg.live_conversion
            && matches!(self.phase, Phase::Composing { .. })
            && !alternate
            && self.lexicon_ranks();
        let unordered = quick.then(|| result.clone());
        let order = if self
            .comp
            .seg_requests
            .iter()
            .any(|&(id, _, _, _)| id == result.req_id)
        {
            super::ranking::Order::Segment
        } else if quick {
            super::ranking::Order::Quick
        } else {
            super::ranking::Order::Whole
        };
        self.order_engine_result_with(&mut result, order);
        if alternate {
            return self.apply_alt_result(result);
        }
        if let Some(actions) = self.apply_segment_result(&result) {
            return actions;
        }
        let raw = std::mem::take(&mut result.candidates);
        let list = self.finish_list(
            &result.reading,
            result.corrected_reading.as_deref(),
            raw.clone(),
            true,
        );
        let list = self.keep_converted(&result.reading, &raw, list);
        let starts = self.list_starts_of(&result.reading, &raw, &result.reading_pos, &list);
        let scores = self.list_scores_of(&result.reading, &raw, &result.scores, &list);
        result.candidates = list;

        // Live typing: accept the result while its reading is still a prefix
        // of the current reading; the freshly-typed tail then shows as raw
        // kana after the cached prefix.
        if matches!(self.phase, Phase::Composing { .. }) {
            if result.candidates.first().is_none_or(String::is_empty) {
                if self.cfg.live_conversion {
                    return Vec::new();
                }
                return vec![Action::UpdatePreedit {
                    text: self.live_preedit(),
                }];
            }
            if let Phase::Composing { candidates } = &mut self.phase {
                *candidates = result.candidates.clone();
            }
            self.comp.list_reading = result.reading.clone();
            self.comp.list_starts = starts;
            self.comp.list_scores = scores;
            self.comp.corrected_reading = result.corrected_reading.clone();
            self.comp.unfinished = unordered;
            // the conversion of all that is typed: checked once typing pauses
            let whole = result.reading == current_hira;
            self.comp.uncertain = None;
            self.comp.uncertain_due = (whole && !self.composing.n_pending())
                .then(|| Instant::now() + self.cfg.uncertain_idle);
            self.comp.translate_due = self
                .ahead_delay()
                .filter(|_| whole && !self.composing.n_pending())
                .map(|d| Instant::now() + d);
            // one that reads a pending n as ん is what Enter commits; the
            // preview keeps the conversion before it and shows the n, as
            // the next key may make it な (共犯 for きょうはn, then the whole
            // in kana while きょうはな was converted)
            let n_read = whole && self.composing.n_pending();
            if !n_read {
                self.cache_conversion(&result.reading, &result.candidates);
            } else if self.comp.done_due.is_none() && self.comp.done_shown.is_none() {
                self.comp.done_due = Some(Instant::now());
            }
            self.comp.last_applied_reading = current_hira;
            return vec![Action::UpdatePreedit {
                text: self.live_preedit(),
            }];
        }

        // Candidate window open: the reading is frozen, so accept only an
        // exact match and swap the provisional list for the real one; not
        // over a form, the predictions Tab opened or the user dictionary's
        // words of the letters typed, which no conversion stands for.
        let (selected, chosen) = match &self.phase {
            Phase::Converting {
                candidates,
                selected,
                seg: None,
            } => (
                *selected,
                (*selected > 0)
                    .then(|| candidates.get(*selected).cloned())
                    .flatten(),
            ),
            _ => return Vec::new(),
        };
        if result.candidates.is_empty() {
            return Vec::new();
        }
        // the list opens with the other reading's
        self.request_alt();
        self.await_alt();
        let candidates = self.shown_list(result.candidates.clone());
        // Locally generated candidates may move when the model arrives.
        // Keep a deliberate choice on its text rather than its old index.
        let sel = chosen
            .and_then(|c| candidates.iter().position(|t| *t == c))
            .unwrap_or(if selected < candidates.len() {
                selected
            } else {
                0
            });
        let Some(text) = candidates.get(sel).cloned() else {
            return Vec::new();
        };
        let text = self.with_pending(text);
        let list = candidates;
        self.comp.list_reading = result.reading;
        self.comp.list_starts = starts;
        self.comp.list_scores = scores;
        self.comp.corrected_reading = result.corrected_reading.clone();
        self.phase = Phase::Converting {
            candidates: list.clone(),
            selected: sel,
            seg: None,
        };
        // Space opened the sentence before its list came, where it opens the
        // last segment's: that now, unless another candidate was chosen
        if std::mem::take(&mut self.comp.last_segment_due) && sel == 0 && self.ensure_segmented() {
            return self.focus_last_segment();
        }
        vec![
            Action::UpdatePreedit { text },
            Action::ShowCandidates {
                list,
                selected: sel,
            },
        ]
    }

    /// Ask the engine for the other reading's list, once the mixed one is in.
    pub(super) fn request_alt(&mut self) {
        let Some(alt) = self.comp.alt.as_mut() else {
            return;
        };
        let Some(reading) = &alt.reading else {
            return;
        };
        if alt.req_id.is_some() {
            return;
        }
        if let Some(client) = &self.client {
            let req_id = self.req_counter.fetch_add(1, Ordering::Relaxed) + 1;
            let context = without_what_is_typed_again(&self.ctx.context, reading);
            client.dispatch(req_id, &context, reading);
            alt.req_id = Some(req_id);
        }
    }

    /// Space: wait, once, for the other reading's list just asked for
    /// (`request_alt`), at most `ALT_WAIT`, so that the list opens with it
    /// and with the user's choices over the whole (`mixed_list`) rather than
    /// changing under the user when it comes. Results of earlier requests
    /// met on the way are stale: the other reading was asked for after
    /// them.
    pub(super) fn await_alt(&mut self) {
        match self.comp.alt.as_mut() {
            Some(alt) if alt.req_id.is_some() && !alt.awaited => alt.awaited = true,
            _ => return,
        }
        let deadline = Instant::now() + ALT_WAIT;
        loop {
            let Some(client) = self.client.as_ref() else {
                return;
            };
            if !client.is_ready() || !client.is_alive() {
                return;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || !client.wait_latest(left) {
                crate::diagnostics::log("space: the other reading did not come in time");
                return;
            }
            let Some(mut result) = self.take_result() else {
                continue;
            };
            if result.req_id < self.result_floor {
                continue;
            }
            if self
                .comp
                .alt
                .as_ref()
                .is_some_and(|a| a.req_id == Some(result.req_id))
            {
                self.order_engine_result(&mut result);
                self.store_alt_result(result);
                return;
            }
        }
    }

    fn keep_converted(&self, reading: &str, raw: &[String], mut list: Vec<String>) -> Vec<String> {
        let none_left = self.composing.is_mixed()
            && raw.first().is_some_and(|c| c != reading)
            && raw
                .iter()
                .all(|c| c == reading || !crate::mixed::keeps_latin(reading, c))
            && list.first() == Some(&self.typed(reading.to_string()));
        let (read, text) = (
            &self.comp.cached_prefix_reading,
            &self.comp.cached_prefix_kanji,
        );
        if !none_left || !self.cfg.live_conversion || read.is_empty() || text == read {
            return list;
        }
        if let Some(rest) = reading.strip_prefix(read.as_str()) {
            let kept = format!("{text}{}", self.typed(rest.to_string()));
            list.retain(|c| *c != kept);
            list.insert(0, kept);
        }
        list
    }

    /// Keep the other reading's list for the list shown (`mixed_list`);
    /// `false` when `result` is not of the other reading.
    fn store_alt_result(&mut self, result: EngineResult) -> bool {
        let Some(reading) = self
            .comp
            .alt
            .as_ref()
            .and_then(|alt| alt.reading.clone())
            .filter(|r| *r == result.reading)
        else {
            return false;
        };
        let candidates = self.finish_list(
            &reading,
            result.corrected_reading.as_deref(),
            result.candidates,
            false,
        );
        let user_words = self
            .user_dict()
            .map(|d| d.words(&reading))
            .unwrap_or_default();
        if let Some(alt) = self.comp.alt.as_mut() {
            alt.candidates = candidates;
            alt.user_words = user_words;
        }
        true
    }

    /// The other reading's list arrived after the list opened (it did not
    /// come within `ALT_WAIT`): add it to the open list, the selection
    /// staying on its candidate.
    fn apply_alt_result(&mut self, result: EngineResult) -> Vec<Action> {
        let Some(main) = self.comp.alt.as_ref().map(|alt| alt.main.clone()) else {
            return Vec::new();
        };
        if !self.store_alt_result(result) {
            return Vec::new();
        }
        // an F6–F10 form shown stays: the list is there again when it is left
        if self.form_shown().is_some() || self.comp.prediction.is_some() || self.comp.covers_typed {
            return Vec::new();
        }
        let shown = match &self.phase {
            Phase::Converting {
                candidates,
                selected,
                seg: None,
            } => candidates.get(*selected).cloned(),
            _ => return Vec::new(),
        };
        let list = self.shown_list(main);
        let sel = shown
            .and_then(|t| list.iter().position(|c| *c == t))
            .unwrap_or(0);
        let Some(text) = list.get(sel).cloned() else {
            return Vec::new();
        };
        self.phase = Phase::Converting {
            candidates: list.clone(),
            selected: sel,
            seg: None,
        };
        vec![
            Action::UpdatePreedit {
                text: self.with_pending(text),
            },
            Action::ShowCandidates {
                list,
                selected: sel,
            },
        ]
    }

    /// Rewrite mode, a conversion just opened: ask for the rewrite of
    /// `reading`'s conversion `text` (once per reading) and say so.
    pub(super) fn start_rewrite(&mut self, reading: &str, text: &str) -> Option<Action> {
        // nothing sensitive leaves the machine: no rewrite of a token, a
        // URL or a password, and no context that holds one
        if !self.cfg.rewrite_mode
            || self.ctx.private_field
            || text.trim().is_empty()
            || crate::privacy::is_sensitive(reading)
            || crate::privacy::is_sensitive(text)
        {
            return None;
        }
        if let Some(job) = self.comp.rewrite.as_ref().filter(|j| j.reading == reading) {
            // asked already: in, or still on its way
            return job.text.is_none().then(rewriting);
        }
        let client = self.rewriter.as_ref()?;
        let req_id = self.next_req_id();
        let context = if crate::privacy::is_sensitive(&self.ctx.raw_context) {
            ""
        } else {
            &self.ctx.raw_context
        };
        client.dispatch(req_id, context, reading, text.trim_end());
        self.comp.rewrite = Some(RewriteJob {
            req_id,
            reading: reading.to_string(),
            text: None,
        });
        Some(rewriting())
    }

    /// The conversion is committed or dropped: no rewrite for it.
    pub(super) fn stop_rewrite(&mut self) {
        if self.comp.rewrite.take().is_some() {
            if let Some(r) = &self.rewriter {
                r.cancel();
            }
        }
    }

    /// A rewrite came back: first in the list open for its reading,
    /// selected unless the user moved off the top; or why it failed.
    fn apply_rewrite_result(&mut self) -> Vec<Action> {
        let Some(result) = self.rewriter.as_ref().and_then(|r| r.take_latest()) else {
            return Vec::new();
        };
        let Some(reading) = self
            .comp
            .rewrite
            .as_ref()
            .filter(|j| j.req_id == result.req_id)
            .map(|j| j.reading.clone())
        else {
            return Vec::new();
        };
        let open = self.composing.hiragana() == reading
            && self.form_shown().is_none()
            && matches!(self.phase, Phase::Converting { seg: None, .. });
        let Some(text) = result.text.filter(|t| !t.is_empty()) else {
            self.comp.rewrite = None;
            let code = result.code.unwrap_or_default();
            return if open {
                vec![Action::Status {
                    text: crate::rewrite_client::failure_message(&code).to_string(),
                }]
            } else {
                Vec::new()
            };
        };
        if let Some(job) = self.comp.rewrite.as_mut() {
            job.text = Some(text.clone());
        }
        crate::diagnostics::log(format!("rewrite applied ms={:.0}", result.ms));
        if !open {
            return Vec::new();
        }
        // segment editing cuts the rewrite too, as best the kana allow
        if let Some(starts) = crate::segments::char_starts(&reading, &text, None) {
            self.comp.list_starts.insert(text.clone(), starts);
        }
        let Phase::Converting {
            candidates,
            selected,
            ..
        } = &self.phase
        else {
            return Vec::new();
        };
        let shown = candidates.get(*selected).cloned();
        let at_top = *selected == 0;
        let mut list = candidates.clone();
        list.retain(|c| *c != text);
        list.insert(0, text);
        let sel = if at_top {
            0
        } else {
            shown
                .and_then(|t| list.iter().position(|c| *c == t))
                .unwrap_or(0)
        };
        self.phase = Phase::Converting {
            candidates: list.clone(),
            selected: sel,
            seg: None,
        };
        vec![
            Action::UpdatePreedit {
                text: self.with_pending(list[sel].clone()),
            },
            Action::ShowCandidates {
                list,
                selected: sel,
            },
            Action::Status {
                text: String::new(),
            },
        ]
    }

    /// Enter on a live conversion whose reading is still being converted
    /// (typed after the last result came in): wait for its conversion, at
    /// most `ENTER_WAIT`, so that Enter commits it rather than the
    /// conversion before with the kana typed since (the whole in kana when
    /// none was in). Results for a shorter reading are taken on the way.
    /// Not when Enter commits the kana anyway (the caret moved, Escape, a
    /// reading too short to convert, mixed input reading the whole
    /// otherwise, unless `done`: that reading is converted now, typing done)
    /// or the engine is not serving.
    pub(super) fn await_live_conversion(&mut self, done: bool) {
        if !self.cfg.live_conversion
            || !matches!(self.phase, Phase::Composing { .. })
            || !self.composing.cursor_at_end()
            || self.comp.kana_shown
            || !done && self.composing.reads_otherwise_when_done()
        {
            return;
        }
        let reading = self.composing.live_reading();
        if self.too_short(&reading) {
            return;
        }
        let deadline = Instant::now() + ENTER_WAIT;
        while self.comp.list_reading != reading && self.asked_for(&reading) && !self.unanswered {
            let Some(client) = self.client.as_ref() else {
                return;
            };
            if !client.is_ready() || !client.is_alive() {
                return;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || !client.wait_latest(left) {
                crate::diagnostics::log("enter: the conversion did not come in time");
                self.unanswered = true;
                return;
            }
            // what it shows is committed next: its actions go
            let _ = self.apply_engine_result();
        }
    }

    pub(super) fn await_list(&mut self, reading: &str) -> Option<Vec<Action>> {
        let deadline = Instant::now() + LIST_WAIT;
        while self.asked_for(reading) {
            let actions = self.next_result_by(deadline)?;
            if self.comp.list_reading == reading && !actions.is_empty() {
                return Some(actions);
            }
        }
        None
    }

    pub(super) fn segments_converted(&mut self) -> Vec<Action> {
        let deadline = Instant::now() + LIST_WAIT;
        while !self.comp.seg_requests.is_empty() && self.next_result_by(deadline).is_some() {}
        self.segment_actions()
    }

    fn next_result_by(&mut self, deadline: Instant) -> Option<Vec<Action>> {
        let client = self.client.as_ref()?;
        if self.unanswered || !client.is_ready() || !client.is_alive() {
            return None;
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() || !client.wait_latest(left) {
            crate::diagnostics::log("a key: its list did not come in time");
            self.unanswered = true;
            return None;
        }
        Some(self.apply_engine_result())
    }

    fn asked_for(&self, reading: &str) -> bool {
        self.comp
            .live_out
            .as_ref()
            .is_some_and(|(_, out, _)| out == reading)
    }

    pub(super) fn too_short(&self, reading: &str) -> bool {
        let counted = usize::from(crate::postprocess::is_a_short_count(reading));
        reading.chars().count() + counted < self.cfg.live_min_chars
    }

    pub fn live_settle(&self) -> Duration {
        self.cfg.live_settle
    }

    /// Typing: wait up to `budget` for the conversion of what is typed that
    /// the key asked for, and take it in (`apply_async_result`), so that the
    /// frontend draws the key once, converted, not its kana and then the
    /// conversion: two edits of the host's text, each some ms in a TSF
    /// host, where the engine answers in about one. Nothing when no such
    /// conversion is out, or it does not come in time (it lands as before).
    pub fn settle_live(&mut self, budget: Duration) -> Vec<Action> {
        if budget.is_zero()
            || !self.cfg.live_conversion
            || !matches!(self.phase, Phase::Composing { .. })
            || !self.composing.cursor_at_end()
            || self.comp.kana_shown
        {
            return Vec::new();
        }
        // an engine that takes longer than the wait: its kana, as before
        if self.live_rtt_ms + self.live_rtt_deviation_ms > budget.as_secs_f64() * 1000.0 {
            return Vec::new();
        }
        let reading = self.composing.live_reading();
        if !self.asked_for(&reading) {
            return Vec::new();
        }
        let deadline = Instant::now() + budget;
        let mut actions = Vec::new();
        // until it is in, or came and was not taken
        while self.comp.list_reading != reading && self.asked_for(&reading) {
            let Some(client) = self.client.as_ref() else {
                break;
            };
            if !client.is_ready() || !client.is_alive() {
                break;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || !client.wait_latest(left) {
                break;
            }
            actions.extend(self.apply_async_result());
        }
        actions
    }

    /// The frontend's timer (`deferred_for`): the list the preview went
    /// without (`finish_list_now`), then the underlines of the segments a
    /// pause in typing found uncertain (`uncertain_marks`).
    pub fn tick(&mut self) -> Vec<Action> {
        if self.translation_expired() {
            return self.translation_failed();
        }
        let finished = self.finish_list_now(false);
        if !finished.is_empty() {
            return finished;
        }
        self.translate_ahead();
        let revealed = self.reveal_end();
        if !revealed.is_empty() {
            return revealed;
        }
        let done = self.show_done();
        if !done.is_empty() {
            return done;
        }
        self.uncertain_marks()
    }

    /// The whole list of the result the live preview went without it for
    /// (`unfinished`): the lexicon's costs and conversions, and what
    /// `finish_list` does after them. `keep_shown`: a key came before the
    /// frontend's idle, and the conversion on screen, which it acts on,
    /// stays first; else the preview takes the list's first when that is
    /// another one (a candidate the lexicon added, learned for the reading),
    /// and these are its actions.
    pub(super) fn finish_list_now(&mut self, keep_shown: bool) -> Vec<Action> {
        let Some(mut result) = self.comp.unfinished.take() else {
            return Vec::new();
        };
        let shown = match &self.phase {
            Phase::Composing { candidates } if self.comp.list_reading == result.reading => {
                candidates.first().cloned()
            }
            _ => return Vec::new(),
        };
        self.order_engine_result(&mut result);
        let raw = std::mem::take(&mut result.candidates);
        let mut list = self.finish_list(
            &result.reading,
            result.corrected_reading.as_deref(),
            raw.clone(),
            true,
        );
        list = self.keep_converted(&result.reading, &raw, list);
        let mut starts = self.list_starts_of(&result.reading, &raw, &result.reading_pos, &list);
        self.comp.list_scores = self.list_scores_of(&result.reading, &raw, &result.scores, &list);
        self.comp.corrected_reading = result.corrected_reading.clone();
        let other = !list.is_empty() && list.first() != shown.as_ref();
        if let (true, true, Some(top)) = (other, keep_shown, &shown) {
            list.retain(|c| c != top);
            list.insert(0, top.clone());
            if let Some(s) = self.comp.list_starts.get(top) {
                starts.entry(top.clone()).or_insert_with(|| s.clone());
            }
        }
        if let Phase::Composing { candidates } = &mut self.phase {
            *candidates = list.clone();
        }
        self.comp.list_starts = starts;
        // the preview's conversion of that reading, where it shows it (not
        // one kept back for a pending n)
        if !other || keep_shown || self.comp.cached_prefix_reading != result.reading {
            return Vec::new();
        }
        self.cache_conversion(&result.reading, &list);
        vec![Action::UpdatePreedit {
            text: self.live_preedit(),
        }]
    }

    /// Forget what belonged to the composition that ended (committed,
    /// dropped, deleted to nothing): its list and the reading it is of, the
    /// conversion cached for the preview, the F6–F10 form, the other
    /// reading's list, the prediction open, and the rewrite
    /// asked for it; so that none of it is taken for the next one's (the
    /// same reading typed again and Enter at once committed the kana, not
    /// waiting for its conversion; a form kept refused Space's list).
    pub(super) fn clear_composition(&mut self) {
        self.stop_rewrite();
        if self.comp.selection.is_some() && self.composing.is_empty() {
            self.composing.set_mode(self.input_mode);
        }
        self.comp.clear();
    }

    pub(super) fn invalidate_engine_results(&mut self) {
        self.result_floor = self.req_counter.load(Ordering::Relaxed) + 1;
        // the conversion asked for will not come in
        self.comp.live_out = None;
        self.comp.date_time_now = None;
    }
}
