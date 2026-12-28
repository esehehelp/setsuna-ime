//! Live-conversion dispatch, prefix preview cache, reading-alignment starts,
//! and shown-character Backspace handling.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use super::state::{
    consumed, without_what_is_typed_again, LivePick, Phase, N_DONE_AFTER, STEADY_WITHIN,
    WORD_DONE_AFTER,
};
use super::{Action, EngineBridge, KeyOutcome};

impl EngineBridge {
    /// Fire an async convert job for the current full hiragana. Returns
    /// the candidate list currently held by the Composing phase (possibly
    /// stale — the keystroke renders at once with what it has, and the
    /// conversion's candidates land when the engine answers).
    pub(super) fn dispatch_live(&mut self) -> Vec<String> {
        self.dispatch_live_inner(false)
    }

    /// Same as `dispatch_live`, but bypasses the short-reading OOD guard.
    /// Used only for explicit conversion requests such as Space.
    pub(super) fn dispatch_live_forced(&mut self) -> Vec<String> {
        self.dispatch_live_inner(true)
    }

    fn dispatch_live_inner(&mut self, force: bool) -> Vec<String> {
        // the input changed or is converted: the kana Escape showed go
        self.comp.kana_shown = false;
        self.comp.done_shown = None;
        self.comp.done_out = None;
        self.comp.done_converted = None;
        let unsure = !self.composing.pending_romaji().is_empty()
            || self.composing.ends_in_letters_typed_as_a_word();
        self.comp.done_due = (!force && unsure).then(|| {
            Instant::now()
                + if self.composing.n_pending() {
                    N_DONE_AFTER
                } else {
                    WORD_DONE_AFTER
                }
        });
        if self.composing.is_ascii_mode()
            || (!force && self.input_mode != super::InputMode::Hiragana)
        {
            self.comp.last_applied_reading.clear();
            self.comp.clear_preview_cache();
            self.comp.kept = None;
            return Vec::new();
        }
        let hira = if force {
            self.composing.commit_reading()
        } else {
            self.composing.live_reading()
        };
        if self.comp.kept.as_ref().is_some_and(|(r, _, _)| *r != hira) {
            self.comp.kept = None;
        }
        let steadied = self.comp.live_pick.as_ref().is_some_and(|p| p.held);
        let hold = if steadied {
            self.cfg.end_hold.max(self.cfg.start_hold)
        } else {
            self.cfg.end_hold
        };
        if let Some((_, _, at)) = self.comp.end_reveal.as_mut() {
            *at = Instant::now() + hold;
        }
        if hira.is_empty() {
            self.comp.last_applied_reading.clear();
            self.comp.clear_preview_cache();
            self.comp.kept = None;
            return Vec::new();
        }
        // Skip OOD partial-input conversions during live typing.
        // Clear the cache so `live_preedit` falls through to raw hira;
        // we'll resume dispatching once the reading grows past the gate.
        if !force && self.too_short(&hira) {
            self.comp.last_applied_reading.clear();
            // a conversion of this very reading stays (what Backspace left
            // of one, 東 of 東京, again after its list)
            if self.comp.cached_prefix_reading != hira {
                self.comp.clear_preview_cache();
            }
            return Vec::new();
        }
        // Keep the cache even when the user backspaces — `live_preedit`
        // handles the shrink case by trimming the cached kanji tail,
        // which preserves visual continuity until the next async result
        // lands. We only drop the cache explicitly (in commit / escape /
        // empty-composition paths) elsewhere. Space may find the list in for
        // a reading the preview does not show (a pending n read as ん): it
        // takes that list.
        let listed = force
            && hira == self.comp.list_reading
            && matches!(&self.phase, Phase::Composing { candidates } if !candidates.is_empty());
        // Typing converts a reading the preview shows no conversion of. Space
        // converts unless the reading's list is in or on its way: the
        // preview's conversion may have none (what Backspace left of one at
        // a reading too short to convert while typing, 東 of 東京, とう, came
        // with no request, and Space opened that char alone as if it were
        // all the engine made of the reading), and a result may have come
        // and gone unused (an F6–F10 form shown).
        let cached = !force && hira == self.comp.cached_prefix_reading;
        if let Some(client) = self.client.as_ref().filter(|_| !listed && !cached) {
            let context = without_what_is_typed_again(&self.ctx.context, &hira);
            let pending = self.comp.live_out.as_ref().is_some_and(|(id, r, ctx)| {
                *id == self.req_counter.load(std::sync::atomic::Ordering::Relaxed)
                    && *r == hira
                    && *ctx == context
                    && !self.unanswered
            });
            if !pending {
                let req_id = self.next_req_id();
                if !force
                    && self.cfg.live_conversion
                    && !self.cfg.end_hold.is_zero()
                    && !self.composing.n_pending()
                    && context == self.ctx.context
                {
                    client.dispatch_preview(req_id, &context, &hira);
                } else {
                    client.dispatch(req_id, &context, &hira);
                }
                self.comp.live_out = Some((req_id, hira, context.into_owned()));
            }
        }
        if let Phase::Composing { candidates } = &self.phase {
            candidates.clone()
        } else {
            Vec::new()
        }
    }

    /// Preedit for the current composition. Three cases:
    ///
    /// * **Grow** (`hira.starts_with(cached_reading)`, user kept typing):
    ///   `cached_kanji + (hira - cached_reading) + pending`. Everything
    ///   already converted stays kanji; only the delta is raw kana.
    ///
    /// * **Shrink** (`cached_reading.starts_with(hira)`, user back-spaced):
    ///   trim trailing chars from `cached_kanji` by the delta count in
    ///   chars. This is an approximation (1 hiragana char ≠ 1 kanji char
    ///   in general), but it keeps the preedit visually continuous until
    ///   the async convert returns and fixes up the cache. Avoids the
    ///   `kanji → raw → kanji` flash that the naive "drop cache" version
    ///   caused.
    ///
    /// * **Diverge** (the end of the reading changed, mixed input reading
    ///   letters otherwise): the shrink of the cache to the reading they
    ///   share, then the rest as raw kana; raw `hira + pending` only when
    ///   they share nothing.
    ///
    /// `hira` is the kana typed, without the ん `live_reading` reads a
    /// pending n as: the n shows as typed (今日はn), and a conversion with
    /// that ん is never cached (`apply_async_result`).
    pub(super) fn live_preedit(&self) -> String {
        // editing mid-composition: the kana as typed, so the caret has
        // something to sit between
        if !self.composing.cursor_at_end()
            || !self.cfg.live_conversion
            || self.input_mode != super::InputMode::Hiragana
            || self.composing.is_ascii_mode()
        {
            return self.typed(self.composing.preedit());
        }
        if let Some(done) = self.done_shown() {
            return done.to_string();
        }
        let hira = self.composing.hiragana();
        let pending = self.composing.pending_romaji();
        if hira.is_empty() {
            return pending.to_string();
        }
        let cached_r = &self.comp.cached_prefix_reading;
        let cached_k = &self.comp.cached_prefix_kanji;
        // a shortcut word stands for its whole reading only
        if let Some(word) = self.comp.cached_shortcut.as_ref() {
            if hira == cached_r.as_str() {
                return format!("{word}{pending}");
            }
        }
        if !cached_r.is_empty() && !cached_k.is_empty() {
            let common = cached_r
                .chars()
                .zip(hira.chars())
                .take_while(|(a, b)| a == b)
                .count();
            if common == cached_r.chars().count() {
                let tail = self.typed(hira.chars().skip(common).collect());
                return format!("{cached_k}{tail}{pending}");
            }
            if common > 0 {
                if let Some((kept, read)) = self.converted_within(cached_r, cached_k, common) {
                    let tail = self.typed(hira.chars().skip(read).collect());
                    return format!("{kept}{tail}{pending}");
                }
            }
        }
        // nothing converted yet: as typed (けっこn)
        self.typed(format!("{hira}{pending}"))
    }

    pub(super) fn typed(&self, text: String) -> String {
        use super::InputMode::{Hiragana, Katakana};
        if self.composing.is_ascii_mode() || !matches!(self.input_mode, Hiragana | Katakana) {
            return text;
        }
        let digit = |c: char| crate::postprocess::to_half(c).is_ascii_digit();
        let number = text.contains(digit) && text.chars().all(|c| digit(c) || !c.is_alphanumeric());
        let text = if number {
            let (width, context) = (self.cfg.symbol_width, &self.ctx.context);
            let plain = unicode_normalization::UnicodeNormalization::nfkc(text.as_str());
            crate::postprocess::apply(&text, vec![plain.collect()], width, context, false)
                .pop()
                .unwrap_or(text)
        } else {
            text
        };
        self.cfg.char_rules.with_marks(text)
    }

    /// The chars of `text` (the conversion of `reading`) read wholly within
    /// the first `common` kana of the reading, and how many kana they read:
    /// what a shrunk or changed reading still shows of it, the kana after
    /// them shown as typed (会社 for かいしゃ, one kana deleted: 会 and し).
    /// The chars' reading starts are those Backspace kept, the list's
    /// (the engine's), else the char alignment, a kanji run split by the
    /// lexicon; `None` when they cannot be had, and the kana are shown: a
    /// char kept by counting kana hid the kana left of its reading
    /// (会 shown, かいし held: `a` gave 開始ア; HTC温度 and HTCondor gave
    /// HTondor).
    fn converted_within(
        &self,
        reading: &str,
        text: &str,
        common: usize,
    ) -> Option<(String, usize)> {
        let starts = self.aligned(reading, text)?.starts;
        let n = reading.chars().count();
        // char i reads starts[i] .. starts[i + 1] (the last, up to n); chars
        // sharing a start are one unit (今日, きょう), cut after its last
        let ends: Vec<usize> = starts.iter().skip(1).copied().chain([n]).collect();
        let mut k = 0;
        for c in 1..=ends.len() {
            if ends[c - 1] > common {
                break;
            }
            if c == ends.len() || starts[c] > starts[c - 1] {
                k = c;
            }
        }
        let read = if k == 0 { 0 } else { ends[k - 1] };
        Some((text.chars().take(k).collect(), read))
    }

    /// Cache the top of `list` as the conversion of `reading` shown while
    /// typing. A shortcut word of the user dictionary (短縮よみ: an address
    /// for じゅうしょ) is for the whole reading only: it is shown while the
    /// reading is that one, and the first other candidate stands for the
    /// reading as the start of a longer one, so the word does not stay on
    /// screen before the kana typed after it.
    pub(super) fn cache_conversion(&mut self, reading: &str, list: &[String]) {
        let dict = self.user_dict();
        let shortcut = |c: &String| dict.as_ref().is_some_and(|d| d.is_shortcut(reading, c));
        let top = list.first().cloned().unwrap_or_default();
        let shown = self.live_preedit();
        let steady = self
            .steady_pick(reading, list, &top)
            .filter(|c| !shortcut(c));
        let held = steady.is_some();
        let pick = steady.unwrap_or_else(|| top.clone());
        self.comp.cached_prefix_reading = reading.to_string();
        self.comp.end_reveal = None;
        self.comp.live_pick = (!shortcut(&top)).then(|| LivePick {
            reading: reading.to_string(),
            text: pick.clone(),
            held,
        });
        if shortcut(&top) {
            self.comp.cached_prefix_kanji = list
                .iter()
                .find(|c| !shortcut(c))
                .cloned()
                .unwrap_or_else(|| reading.to_string());
            self.comp.cached_shortcut = Some(top);
        } else if let Some((held, starts)) = (!self.cfg.end_hold.is_zero())
            .then(|| self.held_end(reading, &pick, &shown))
            .flatten()
        {
            if self.comp.list_reading == reading {
                self.comp.list_starts.insert(held.clone(), starts);
            }
            self.comp.cached_prefix_kanji = held;
            self.comp.cached_shortcut = None;
            self.comp.end_reveal =
                Some((reading.to_string(), top, Instant::now() + self.cfg.end_hold));
        } else {
            self.comp.cached_prefix_kanji = pick;
            self.comp.cached_shortcut = None;
            if held {
                self.comp.end_reveal = Some((
                    reading.to_string(),
                    top,
                    Instant::now() + self.cfg.start_hold,
                ));
            }
        }
    }

    fn steady_pick(&self, reading: &str, list: &[String], top: &str) -> Option<String> {
        let before = self.comp.live_pick.as_ref()?;
        if self.cfg.start_hold.is_zero()
            || self.comp.corrected_reading.is_some()
            || before.held
            || before.reading == reading
            || !reading.starts_with(&before.reading)
            || self.comp.list_reading != reading
        {
            return None;
        }
        let settled = before.text.chars().count().saturating_sub(1);
        let keeps = |text: &str| {
            before
                .text
                .chars()
                .zip(text.chars())
                .take(settled)
                .take_while(|(a, b)| a == b)
                .count()
                == settled
        };
        if keeps(top) {
            return None;
        }
        let kanji = |text: &str| {
            text.chars()
                .filter(|c| crate::reading_align::is_kanji(*c))
                .count()
        };
        let converted = kanji(top);
        let scores = &self.comp.list_scores;
        let best = *scores.get(top)?;
        if scores.values().any(|s| *s > best) {
            return None;
        }
        let engines = self.comp.unfinished.as_ref();
        let engines_first = engines.and_then(|r| r.candidates.first());
        if engines_first.is_some_and(|c| c != top && scores.contains_key(c)) {
            return None;
        }
        list.iter()
            .find(|c| {
                scores
                    .get(*c)
                    .is_some_and(|s| (0.0..=STEADY_WITHIN).contains(&(best - s)))
                    && keeps(c.as_str())
                    && kanji(c.as_str()) >= converted
            })
            .cloned()
    }

    fn held_end(&self, reading: &str, top: &str, shown: &str) -> Option<(String, Vec<usize>)> {
        if self
            .comp
            .kept
            .as_ref()
            .is_some_and(|(r, _, _)| r == reading)
        {
            return None;
        }
        let words = self.analysis(top, reading)?;
        let aligned = self.aligned(reading, top)?;
        if !aligned.placed {
            return None;
        }
        let last = aligned.segments.last()?;
        let tail = words.iter().position(|w| w.start >= last.text.0)?;
        let open = (tail..words.len())
            .rev()
            .find(|&i| {
                CLOSING.contains(&words[i].pos.as_str())
                    || i > tail && crate::bunsetsu::leans_on_what_is_before(&words, i)
            })
            .map_or(&words[tail..], |i| &words[i + 1..]);
        let kept = top
            .chars()
            .zip(shown.chars())
            .take_while(|(a, b)| a == b)
            .count();
        let kept = open
            .iter()
            .find(|w| w.start < kept && kept < w.end)
            .map_or(kept, |w| w.start);
        let n = reading.chars().count();
        let from = (open.first()?.start.max(kept)..top.chars().count())
            .find(|&i| aligned.unit_starts_at(i))?;
        if !top.chars().skip(from).any(is_converted) {
            return None;
        }
        let at = aligned.starts[from];
        let typed: String = reading.chars().skip(at).collect();
        let held: String = top.chars().take(from).chain(typed.chars()).collect();
        if held == top {
            return None;
        }
        let held_starts = aligned.starts[..from]
            .iter()
            .copied()
            .chain(at..n)
            .collect();
        Some((held, held_starts))
    }

    pub(super) fn reveal_end(&mut self) -> Vec<Action> {
        let due = self
            .comp
            .end_reveal
            .as_ref()
            .is_some_and(|(_, _, at)| Instant::now() >= *at);
        if !due {
            return Vec::new();
        }
        let Some((reading, top, _)) = self.comp.end_reveal.take() else {
            return Vec::new();
        };
        if !matches!(self.phase, Phase::Composing { .. })
            || self.comp.cached_prefix_reading != reading
            || self.comp.cached_shortcut.is_some()
        {
            return Vec::new();
        }
        self.comp.live_pick = Some(LivePick {
            reading,
            text: top.clone(),
            held: false,
        });
        self.comp.cached_prefix_kanji = top;
        vec![Action::UpdatePreedit {
            text: self.live_preedit(),
        }]
    }

    pub(super) fn end_reveal_for(&self) -> Option<Duration> {
        self.comp
            .end_reveal
            .as_ref()
            .map(|(_, _, at)| at.saturating_duration_since(Instant::now()))
    }

    pub(super) fn steady_shown(&self) -> Option<String> {
        self.comp
            .live_pick
            .as_ref()
            .filter(|p| {
                p.held
                    && self.comp.end_reveal.is_some()
                    && p.reading == self.composing.live_reading()
                    && p.reading == self.comp.cached_prefix_reading
                    && p.text == self.comp.cached_prefix_kanji
            })
            .map(|p| p.text.clone())
    }

    pub(super) fn done_shown(&self) -> Option<&str> {
        self.comp
            .done_shown
            .as_ref()
            .filter(|(typed, _)| !self.comp.kana_shown && typed == self.composing.raw())
            .map(|(_, text)| text.as_str())
    }

    pub(super) fn done_for(&self) -> Option<Duration> {
        self.comp
            .done_due
            .map(|at| at.saturating_duration_since(Instant::now()))
    }

    pub(super) fn show_done(&mut self) -> Vec<Action> {
        if self.comp.done_due.is_none_or(|at| Instant::now() < at) {
            return Vec::new();
        }
        self.comp.done_due = None;
        let Phase::Composing { candidates } = &self.phase else {
            return Vec::new();
        };
        if !self.shows_what_is_done() {
            return Vec::new();
        }
        let done = if self.composing.reads_otherwise_when_done() {
            let read = Some(self.composing.clone().commit())
                .filter(|t| !t.chars().any(crate::reading_align::is_kana))
                .or_else(|| self.letters_and_their_kana());
            if read.is_none() {
                self.convert_what_is_done();
            }
            read
        } else if self.composing.n_pending()
            && self.comp.list_reading == self.composing.live_reading()
        {
            candidates.first().filter(|_| self.n_ends_a_word()).cloned()
        } else if self.composing.n_pending()
            && self.comp.cached_prefix_kanji.is_empty()
            && self.too_short(&self.composing.live_reading())
        {
            Some(self.composing.clone().commit()).filter(|_| self.n_ends_a_word())
        } else {
            None
        };
        let Some(done) = done.filter(|t| !t.is_empty() && *t != self.live_preedit()) else {
            return Vec::new();
        };
        self.comp.done_shown = Some((self.composing.raw().to_string(), done.clone()));
        vec![Action::UpdatePreedit { text: done }]
    }

    fn shows_what_is_done(&self) -> bool {
        matches!(self.phase, Phase::Composing { .. })
            && self.cfg.live_conversion
            && self.input_mode == super::InputMode::Hiragana
            && !self.composing.is_ascii_mode()
            && self.composing.cursor_at_end()
            && !self.comp.kana_shown
    }

    fn convert_what_is_done(&mut self) {
        let reading = self.composing.clone().commit_reading();
        let typed_out = match self.composing.pending_romaji() {
            "" => reading.ends_with(crate::reading_align::is_kana),
            "k" => reading
                .to_ascii_lowercase()
                .strip_suffix("ok")
                .is_some_and(|before| before.ends_with(['て', 'で', 'は', 'ら', 'も'])),
            _ => false,
        };
        if !typed_out || self.too_short(&reading) {
            return;
        }
        let Some(client) = &self.client else {
            return;
        };
        let req_id = self.next_req_id();
        let context = without_what_is_typed_again(&self.ctx.context, &reading);
        client.dispatch(req_id, &context, &reading);
        self.comp.done_out = Some((req_id, self.composing.raw().to_string()));
    }

    pub(super) fn show_done_converted(
        &mut self,
        typed: &str,
        mut result: crate::engine_client::EngineResult,
    ) -> Vec<Action> {
        if typed != self.composing.raw() || !self.shows_what_is_done() {
            return Vec::new();
        }
        self.order_engine_result(&mut result);
        let raw = std::mem::take(&mut result.candidates);
        let corrected = result.corrected_reading.as_deref();
        let list = self.finish_list(&result.reading, corrected, raw, true);
        let Some(top) = list.into_iter().next() else {
            return Vec::new();
        };
        let mut done = self.composing.clone();
        done.commit_reading();
        let text = format!("{top}{}", done.commit_live_tail());
        if text == self.live_preedit() {
            return Vec::new();
        }
        self.comp.done_converted = Some((result.reading, top));
        self.comp.done_shown = Some((typed.to_string(), text.clone()));
        vec![Action::UpdatePreedit { text }]
    }

    fn kana_when_done(&self) -> Option<(String, String)> {
        let typed = self.composing.live_reading();
        let done = self.composing.clone().commit();
        let same = typed
            .chars()
            .zip(done.chars())
            .take_while(|(a, b)| a == b)
            .map(|(a, _)| a.len_utf8())
            .sum::<usize>();
        let (letters, kana) = (&typed[same..], &done[same..]);
        let spelled = typed[..same].ends_with(|c: char| c.is_ascii_alphanumeric())
            && letters.chars().all(|c| c.is_ascii_lowercase())
            && !kana.is_empty()
            && kana.chars().all(|c| matches!(c, 'ぁ'..='ん'));
        spelled.then(|| (letters.to_string(), kana.to_string()))
    }

    fn letters_and_their_kana(&self) -> Option<String> {
        let (letters, kana) = self.kana_when_done()?;
        let shown = self.live_preedit();
        let left = shown.strip_suffix(&letters)?;
        Some(format!("{left}{kana}"))
    }

    pub(super) fn letters_of_the_particle_shown(&self) -> usize {
        let kana = |t: &str| t.ends_with(|c| matches!(c, 'ぁ'..='ん'));
        let typed = self.composing.live_reading();
        if !self.done_shown().is_some_and(kana)
            || kana(&typed)
            || self.comp.done_converted.is_some()
        {
            return 0;
        }
        let Some((letters, _)) = self.kana_when_done() else {
            return 0;
        };
        let vowel = |c: &char| "aiueo".contains(*c);
        let consonants = letters.chars().rev().skip(1);
        1 + consonants.take_while(|c| !vowel(c)).count()
    }

    fn n_ends_a_word(&self) -> bool {
        let Some(lexicon) = self.lexicon.as_ref().and_then(|l| l.get()) else {
            return true;
        };
        let cost = |reading: &str| lexicon.convert(reading, 1).first().map(|(_, c)| *c);
        match (
            cost(&self.composing.live_reading()),
            cost(self.composing.hiragana()),
        ) {
            (Some(with), Some(without)) => with <= without + N_ENDS_A_WORD,
            (with, _) => with.is_some(),
        }
    }

    pub(super) fn keep_what_is_done(&mut self) {
        let Some(text) = self.done_shown().map(str::to_string) else {
            return;
        };
        if self.composing.reads_otherwise_when_done() {
            let mut done = self.composing.clone();
            let reading = done.commit_reading();
            let tail = done.commit_live_tail();
            let top = text.strip_suffix(&tail).unwrap_or(&text).to_string();
            self.comp.done_converted = Some((reading, top));
        }
        self.take_done();
    }

    pub(super) fn take_done(&mut self) {
        let any = self.done_shown().is_some();
        let shown = any && self.composing.n_pending();
        self.comp.done_shown = None;
        let converted = self.comp.done_converted.take().filter(|_| any);
        if converted.is_none() && (!shown || self.composing.reads_otherwise_when_done()) {
            return;
        }
        let Phase::Composing { candidates } = &self.phase else {
            return;
        };
        let first = || candidates.first().cloned();
        let Some(top) = converted.map(|(_, top)| top).or_else(first) else {
            return;
        };
        let reading = self.composing.commit_reading();
        self.comp.cached_prefix_reading = reading;
        self.comp.cached_prefix_kanji = top;
        self.comp.cached_shortcut = None;
        self.comp.live_pick = None;
        self.comp.end_reveal = None;
    }

    /// A provisional whole reading, never a stale candidate for a different
    /// reading: what the preview shows of it (`live_preedit`), the
    /// conversion of a prefix or the chars of a shrunk one read within what
    /// is left (会し of かいしゃ less a kana, which focus leaving committed
    /// as かいし), the kana after them as typed.
    pub(super) fn provisional_conversion(&self) -> String {
        if self.input_mode != super::InputMode::Hiragana || self.composing.is_ascii_mode() {
            return self.typed(self.composing.preedit());
        }
        let reading = self.composing.live_reading();
        if let (Some(_), Some((read, text, _))) = (&self.comp.selection, &self.comp.kept) {
            if *read == reading {
                return text.clone();
            }
        }
        let cached_r = &self.comp.cached_prefix_reading;
        let cached_k = &self.comp.cached_prefix_kanji;
        if !self.cfg.live_conversion || !self.composing.cursor_at_end() || cached_r.is_empty() {
            return self.typed(reading);
        }
        if let Some(rest) = reading.strip_prefix(cached_r.as_str()) {
            return format!("{cached_k}{}", self.typed(rest.to_string()));
        }
        let common = cached_r
            .chars()
            .zip(reading.chars())
            .take_while(|(a, b)| a == b)
            .count();
        if common > 0 && !cached_k.is_empty() {
            if let Some((kept, read)) = self.converted_within(cached_r, cached_k, common) {
                return kept + &self.typed(reading.chars().skip(read).collect());
            }
        }
        self.typed(reading)
    }

    pub(super) fn with_pending(&self, mut text: String) -> String {
        // a prediction covers what is still being typed
        if self.form_shown().is_none() && self.comp.prediction.is_none() && !self.comp.covers_typed
        {
            text.push_str(self.composing.pending_romaji());
        }
        text
    }

    /// Live conversion, Backspace on a conversion shown whole: its last char
    /// goes with the reading under it (行 of 東京に行く takes い and く's
    /// く), the rest stays as shown (`kept`) and the shorter reading is
    /// converted for the list. The chars' reading starts are the engine's,
    /// or those Backspace kept; a kanji run placed as one (no engine
    /// positions: a candidate of the lexicon) is split by the lexicon's
    /// readings of its chars (東京 as とう|きょう). `None` where Backspace
    /// deletes the last kana typed: the caret moved, romaji
    /// pending, a kana tail not converted yet, a text the reading does not
    /// align with, and a last char read only with the one before it (日 of
    /// 今日, きょう).
    pub(super) fn backspace_shown(&mut self) -> Option<KeyOutcome> {
        if !self.cfg.backspace_deletes_shown
            || !self.cfg.live_conversion
            || self.input_mode != super::InputMode::Hiragana
            || self.composing.is_ascii_mode()
            || !self.composing.cursor_at_end()
            || !self.composing.pending_romaji().is_empty()
        {
            return None;
        }
        let reading = self.composing.hiragana().to_string();
        if reading.is_empty() || self.comp.cached_prefix_reading != reading {
            return None;
        }
        let shown = self.live_preedit();
        let starts = self.aligned(&reading, &shown)?.starts;
        let n = reading.chars().count();
        let last = *starts.last()?;
        if last >= n {
            return None;
        }
        let rest: String = shown
            .chars()
            .zip(&starts)
            .take_while(|&(_, &s)| s < last)
            .map(|(c, _)| c)
            .collect();
        if rest.chars().count() + 1 < starts.len() {
            return None;
        }
        let mut rest_starts = starts[..rest.chars().count()].to_vec();
        for _ in last..n {
            self.composing.delete_left();
        }
        self.invalidate_engine_results();
        if self.composing.is_empty() {
            self.composing.reset();
            self.phase = Phase::Empty;
            self.clear_composition();
            return Some(consumed(vec![Action::EndComposition]));
        }
        let left = self.composing.hiragana().to_string();
        // A letter typed before the kana deleted went back to the romaji
        // pending (ふくめkなお less なお holds ふくめ, k pending): what is
        // kept is the chars read wholly within the kana left, then the kana
        // after them; the letter shows once, as pending (含めk, not 含めkk).
        let mut rest = rest;
        if !left.chars().eq(reading.chars().take(last)) {
            let common = left
                .chars()
                .zip(reading.chars())
                .take_while(|(a, b)| a == b)
                .count();
            let (within, read) = self
                .converted_within(&reading, &shown, common)
                .unwrap_or_default();
            rest_starts.truncate(within.chars().count());
            rest_starts.extend(read..left.chars().count());
            rest = within + &left.chars().skip(read).collect::<String>();
        }
        if rest.is_empty() {
            // a letter alone is left
            self.comp.kept = None;
            self.comp.clear_preview_cache();
            let candidates = self.dispatch_live();
            self.phase = Phase::Composing { candidates };
            return Some(consumed(vec![Action::UpdatePreedit {
                text: self.live_preedit(),
            }]));
        }
        self.comp.kept = Some((left.clone(), rest.clone(), rest_starts));
        let candidates = self.dispatch_live();
        self.comp.cached_prefix_reading = left;
        self.comp.cached_prefix_kanji = rest;
        self.comp.cached_shortcut = None;
        self.comp.live_pick = None;
        self.phase = Phase::Composing { candidates };
        Some(consumed(vec![Action::UpdatePreedit {
            text: self.live_preedit(),
        }]))
    }

    /// Reading starts of the chars of each candidate in `list`: from the
    /// engine's alignment of the raw candidate it was made from (when the
    /// post-processing kept its length), else from the kana anchors.
    fn shown_of_raw(&self, reading: &str, raw: &str) -> Option<String> {
        let processed = crate::postprocess::apply(
            reading,
            vec![raw.to_string()],
            self.cfg.symbol_width,
            &self.ctx.context,
            self.cfg.symbol_digits,
        );
        let processed = if self.cfg.drop_untyped_symbols {
            crate::postprocess::drop_untyped_symbols(reading, processed)
        } else {
            processed
        };
        processed
            .first()
            .map(|one| self.cfg.char_rules.apply_one(one))
    }

    pub(super) fn list_scores_of(
        &self,
        reading: &str,
        raw: &[String],
        scores: &[f32],
        list: &[String],
    ) -> HashMap<String, f32> {
        let mut out: HashMap<String, f32> = HashMap::new();
        for (r, &score) in raw.iter().zip(scores) {
            let Some(shown) = self.shown_of_raw(reading, r) else {
                continue;
            };
            if list.contains(&shown) {
                out.entry(shown).or_insert(score);
            }
        }
        out
    }

    pub(super) fn list_starts_of(
        &self,
        reading: &str,
        raw: &[String],
        reading_pos: &[Vec<u32>],
        list: &[String],
    ) -> HashMap<String, Vec<usize>> {
        let mut out: HashMap<String, Vec<usize>> = HashMap::new();
        for (r, pos) in raw.iter().zip(reading_pos) {
            let Some(shown) = self.shown_of_raw(reading, r) else {
                continue;
            };
            if out.contains_key(&shown)
                || !list.contains(&shown)
                || shown.chars().count() != r.chars().count()
            {
                continue;
            }
            if let Some(starts) = crate::segments::char_starts(reading, &shown, Some(pos)) {
                out.insert(shown, starts);
            }
        }
        for c in self
            .cfg
            .char_rules
            .apply(self.date_time_candidates(reading))
        {
            if list.contains(&c) {
                out.insert(c.clone(), vec![0; c.chars().count()]);
            }
        }
        // what Backspace left, at the starts it had
        if let Some((_, text, starts)) = self.comp.kept.as_ref().filter(|(r, _, _)| r == reading) {
            if list.contains(text) {
                out.insert(text.clone(), starts.clone());
            }
        }
        for c in list {
            if !out.contains_key(c) {
                if let Some(starts) = crate::segments::char_starts(reading, c, None) {
                    out.insert(c.clone(), starts);
                }
            }
        }
        out
    }
}

const N_ENDS_A_WORD: f32 = 2.5;

const CLOSING: [&str; 3] = ["助詞", "助動詞", "補助記号"];

pub(super) fn is_converted(c: char) -> bool {
    crate::reading_align::is_kanji(c) || matches!(c, 'ァ'..='ヺ')
}
