//! ITfEditSession — applies engine actions to the TSF context.
//!
//! Pattern from karukan-tsf (MIT/Apache-2.0): composition lifetime lives in a
//! shared `Rc<RefCell<Option<ITfComposition>>>` so that StartComposition /
//! EndComposition during DoEditSession propagates back to the service after
//! the synchronous call returns.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use windows::core::*;
use windows::Win32::Foundation::{E_FAIL, FALSE};
use windows::Win32::UI::TextServices::*;

use crate::tsf::text_input_processor::SetsunaTextService_Impl;
use setsuna_core::engine_bridge::Action;

#[implement(ITfEditSession)]
pub struct ActionEditSession {
    context: ITfContext,
    actions: Vec<Action>,
    composition: Rc<RefCell<Option<ITfComposition>>>,
    composition_sink: ITfCompositionSink,
    atom_input: u32,
    atom_converted: u32,
    atom_uncertain: u32,
    /// Where the caret goes in a typing preedit, as a char offset; `None`
    /// for the end.
    caret: Option<usize>,
    preedit_attrs: Rc<Cell<bool>>,
    /// Set when the session panicked (the composition is then ended where
    /// it stood): the caller drops what the engine was composing too.
    pub(crate) panicked: Rc<Cell<bool>>,
}

impl ActionEditSession {
    pub fn new(
        context: ITfContext,
        actions: Vec<Action>,
        composition: Rc<RefCell<Option<ITfComposition>>>,
        composition_sink: ITfCompositionSink,
        (atom_input, atom_converted, atom_uncertain): (u32, u32, u32),
        caret: Option<usize>,
        preedit_attrs: Rc<Cell<bool>>,
    ) -> Self {
        Self {
            context,
            actions,
            composition,
            composition_sink,
            atom_input,
            atom_converted,
            atom_uncertain,
            caret,
            preedit_attrs,
            panicked: Rc::new(Cell::new(false)),
        }
    }
}

impl ITfEditSession_Impl for ActionEditSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        crate::guard::run("DoEditSession", || self.apply(ec)).unwrap_or_else(|| {
            // end the composition as it stands, with the cookie in hand
            self.panicked.set(true);
            let _ = crate::guard::run("end composition", || self.end_composition(ec));
            Err(E_FAIL.into())
        })
    }
}

impl ActionEditSession {
    fn apply(&self, ec: u32) -> Result<()> {
        for action in &self.actions {
            match action {
                Action::UpdatePreedit { text } => {
                    self.update_preedit(ec, text)?;
                    if let Some(c) = self.caret {
                        self.place_caret(ec, text, c)?;
                    }
                }
                Action::UpdateSegments { segments, focus } => {
                    self.update_segments(ec, segments, *focus)?
                }
                Action::MarkUncertain { text, ranges } => {
                    if let Err(e) = self.mark_uncertain(ec, text, ranges) {
                        setsuna_core::diagnostics::log(format!("mark uncertain failed: {e:?}"));
                    }
                }
                Action::Commit { text } => self.commit_text(ec, text)?,
                Action::EndComposition => self.discard_composition(ec)?,
                // Candidate window show/hide happen via a separate side-channel
                // in key_event_sink after the edit session returns; no-op here.
                Action::ShowCandidates { .. }
                | Action::ShowSegmentCandidates { .. }
                | Action::HideCandidates
                | Action::ShowSuggestions { .. }
                | Action::Status { .. } => {}
            }
        }
        Ok(())
    }

    fn ensure_composition(&self, ec: u32) -> Result<()> {
        if self.composition.borrow().is_none() {
            crate::tsf::edit_control::position_mintty_preedit(&self.context);
        }
        let mut comp = self.composition.borrow_mut();
        if comp.is_some() {
            return Ok(());
        }
        unsafe {
            let insert_at_sel: ITfInsertAtSelection = self.context.cast()?;
            let range = insert_at_sel.InsertTextAtSelection(ec, TF_IAS_QUERYONLY, &[])?;
            let ctx_comp: ITfContextComposition = self.context.cast()?;
            let new_comp = ctx_comp.StartComposition(ec, &range, &self.composition_sink)?;
            *comp = Some(new_comp);
        }
        Ok(())
    }

    fn end_composition(&self, ec: u32) -> Result<()> {
        self.preedit_attrs.set(false);
        let Ok(mut comp) = self.composition.try_borrow_mut() else {
            return Ok(());
        };
        if let Some(composition) = comp.take() {
            unsafe {
                composition.EndComposition(ec)?;
            }
        }
        Ok(())
    }

    /// End the composition after clearing any leftover preedit text. Used when
    /// the composition should vanish without committing (e.g. Escape, or when
    /// Backspace reduces the preedit to empty). `EndComposition` only
    /// finalizes — it does not erase — so the SetText must happen first.
    fn discard_composition(&self, ec: u32) -> Result<()> {
        {
            let comp = self.composition.borrow();
            if let Some(ref composition) = *comp {
                unsafe {
                    if let Ok(range) = composition.GetRange() {
                        let _ = range.SetText(ec, 0, &[]);
                    }
                }
            }
        }
        self.end_composition(ec)
    }

    fn update_preedit(&self, ec: u32, text: &str) -> Result<()> {
        if text.is_empty() {
            return self.discard_composition(ec);
        }
        self.ensure_composition(ec)?;

        let comp = self.composition.borrow();
        if let Some(ref composition) = *comp {
            unsafe {
                let range = composition.GetRange()?;
                let was: Vec<char> = String::from_utf16_lossy(&range_text(ec, &range)?)
                    .chars()
                    .collect();
                let now: Vec<char> = text.chars().collect();
                let part = if self.preedit_attrs.get() {
                    changed_span(&was, &now)
                } else {
                    Some((0, was.len(), now.len()))
                };
                match part {
                    None => {}
                    Some((0, old_end, new_end)) if old_end == was.len() && new_end == now.len() => {
                        let wide: Vec<u16> = text.encode_utf16().collect();
                        range.SetText(ec, 0, &wide)?;
                        if self.atom_input != 0 {
                            let _ = self.apply_display_attribute(ec, &range, self.atom_input);
                        }
                    }
                    Some((start, old_end, new_end)) => {
                        let span = composition.GetRange()?;
                        let mut moved = 0i32;
                        span.Collapse(ec, TF_ANCHOR_START)?;
                        span.ShiftEnd(
                            ec,
                            utf16_len(&was[..old_end]),
                            &mut moved,
                            core::ptr::null(),
                        )?;
                        span.ShiftStart(
                            ec,
                            utf16_len(&was[..start]),
                            &mut moved,
                            core::ptr::null(),
                        )?;
                        let wide: Vec<u16> = now[start..new_end]
                            .iter()
                            .collect::<String>()
                            .encode_utf16()
                            .collect();
                        span.SetText(ec, 0, &wide)?;
                        if self.atom_input != 0 {
                            let _ = self.apply_display_attribute(ec, &span, self.atom_input);
                        }
                    }
                }
                self.preedit_attrs.set(true);

                // Put the caret at the end of the composition.
                let caret_range = composition.GetRange()?;
                caret_range.Collapse(ec, TF_ANCHOR_END)?;
                self.select(ec, caret_range)?;
            }
        }
        Ok(())
    }

    /// Put the selection at `caret`. TF_SELECTION holds its range in a
    /// ManuallyDrop, released here once SetSelection took its own (left
    /// there, one range stayed behind at each preedit update).
    unsafe fn select(&self, ec: u32, caret: ITfRange) -> Result<()> {
        let mut sel = [TF_SELECTION {
            range: core::mem::ManuallyDrop::new(Some(caret)),
            style: TF_SELECTIONSTYLE {
                ase: TF_AE_END,
                fInterimChar: FALSE,
            },
        }];
        let result = unsafe { self.context.SetSelection(ec, &sel) };
        unsafe { core::mem::ManuallyDrop::drop(&mut sel[0].range) };
        result
    }

    /// Put the caret `chars` chars into the preedit `text` (the user moved
    /// it off the end while typing).
    fn place_caret(&self, ec: u32, text: &str, chars: usize) -> Result<()> {
        let offset: usize = text.chars().take(chars).map(char::len_utf16).sum();
        let comp = self.composition.borrow();
        if let Some(ref composition) = *comp {
            unsafe {
                let caret = composition.GetRange()?;
                caret.Collapse(ec, TF_ANCHOR_START)?;
                let mut moved = 0i32;
                caret.ShiftEnd(ec, offset as i32, &mut moved, core::ptr::null())?;
                caret.Collapse(ec, TF_ANCHOR_END)?;
                self.select(ec, caret)?;
            }
        }
        Ok(())
    }

    /// Show segment editing: the whole preedit as input text, the focused
    /// segment as converted text.
    fn update_segments(&self, ec: u32, segments: &[String], focus: usize) -> Result<()> {
        self.preedit_attrs.set(false);
        self.update_preedit(ec, &segments.concat())?;
        self.preedit_attrs.set(false);
        if self.atom_converted == 0 {
            return Ok(());
        }
        let start: usize = segments[..focus.min(segments.len())]
            .iter()
            .map(|s| s.encode_utf16().count())
            .sum();
        let len = segments.get(focus).map_or(0, |s| s.encode_utf16().count());
        let comp = self.composition.borrow();
        if let Some(ref composition) = *comp {
            unsafe {
                let focused = composition.GetRange()?;
                let mut moved = 0i32;
                focused.ShiftStart(ec, start as i32, &mut moved, core::ptr::null())?;
                focused.Collapse(ec, TF_ANCHOR_START)?;
                focused.ShiftEnd(ec, len as i32, &mut moved, core::ptr::null())?;
                let _ = self.apply_display_attribute(ec, &focused, self.atom_converted);
            }
        }
        Ok(())
    }

    fn mark_uncertain(&self, ec: u32, text: &str, ranges: &[(usize, usize)]) -> Result<()> {
        if self.atom_uncertain == 0 {
            return Ok(());
        }
        let wide: Vec<u16> = text.encode_utf16().collect();
        let comp = self.composition.borrow();
        let Some(ref composition) = *comp else {
            return Ok(());
        };
        let utf16 = |chars: usize| -> i32 {
            text.chars().take(chars).map(char::len_utf16).sum::<usize>() as i32
        };
        unsafe {
            let whole = composition.GetRange()?;
            let mut buf = vec![0u16; wide.len() + 1];
            let mut got = 0u32;
            whole.GetText(ec, 0, &mut buf, &mut got)?;
            if buf[..got as usize] != wide[..] {
                return Ok(());
            }
            if self.preedit_attrs.get() && self.atom_input != 0 {
                let _ = self.apply_display_attribute(ec, &whole, self.atom_input);
            }
            for &(a, b) in ranges {
                let r = composition.GetRange()?;
                let mut moved = 0i32;
                r.Collapse(ec, TF_ANCHOR_START)?;
                r.ShiftEnd(ec, utf16(b), &mut moved, core::ptr::null())?;
                r.ShiftStart(ec, utf16(a), &mut moved, core::ptr::null())?;
                let _ = self.apply_display_attribute(ec, &r, self.atom_uncertain);
            }
        }
        Ok(())
    }

    unsafe fn apply_display_attribute(&self, ec: u32, range: &ITfRange, atom: u32) -> Result<()> {
        let prop: ITfProperty = unsafe { self.context.GetProperty(&GUID_PROP_ATTRIBUTE)? };
        let variant = windows_core::VARIANT::from(atom as i32);
        unsafe { prop.SetValue(ec, range, &variant)? };
        Ok(())
    }

    fn commit_text(&self, ec: u32, text: &str) -> Result<()> {
        // Unified path: make sure a composition exists (creating a zero-length
        // one at the current selection if not), replace its content with
        // `text`, move the caret to the end, then end the composition. Both
        // regular conversion commits AND Empty-phase punctuation commits go
        // through this, so the two can never diverge.
        //
        // The earlier `InsertTextAtSelection(TF_IAS_NOQUERY)` shortcut for
        // the no-composition case was crashing the host: some implementations
        // return S_OK with `ppRange = NULL`, which windows-rs wraps as an
        // ITfRange that calls Release on a null COM pointer at drop.
        self.ensure_composition(ec)?;

        // Scope the immutable borrow so `end_composition`'s `borrow_mut`
        // below doesn't panic with BorrowMutError (that propagated through
        // the FFI boundary and aborted Notepad).
        {
            let comp = self.composition.borrow();
            if let Some(ref composition) = *comp {
                unsafe {
                    let range = composition.GetRange()?;
                    let wide: Vec<u16> = text.encode_utf16().collect();
                    range.SetText(ec, 0, &wide)?;

                    let caret = range.Clone()?;
                    caret.Collapse(ec, TF_ANCHOR_END)?;
                    self.select(ec, caret)?;
                }
            }
        }
        self.end_composition(ec)
    }
}

/// End `composition` where it stands, its text left in the document (the
/// service dropped what it was composing after a panic).
pub(crate) fn end_composition(
    service: &SetsunaTextService_Impl,
    context: &ITfContext,
    composition: ITfComposition,
) {
    #[implement(ITfEditSession)]
    struct End(ITfComposition);
    impl ITfEditSession_Impl for End_Impl {
        fn DoEditSession(&self, ec: u32) -> Result<()> {
            crate::guard::catch("end composition", Err(E_FAIL.into()), || unsafe {
                self.0.EndComposition(ec)
            })
        }
    }
    let client_id = match service.inner.try_borrow() {
        Ok(inner) => inner.client_id,
        Err(_) => return,
    };
    let session: ITfEditSession = End(composition).into();
    let hr =
        unsafe { context.RequestEditSession(client_id, &session, TF_ES_SYNC | TF_ES_READWRITE) };
    setsuna_core::diagnostics::log(format!("composition ended after a panic: {hr:?}"));
}

unsafe fn range_text(ec: u32, range: &ITfRange) -> Result<Vec<u16>> {
    let rest = unsafe { range.Clone()? };
    let mut out = Vec::new();
    loop {
        let mut buf = [0u16; 256];
        let mut got = 0u32;
        unsafe { rest.GetText(ec, TF_TF_MOVESTART, &mut buf, &mut got)? };
        out.extend_from_slice(&buf[..got as usize]);
        if (got as usize) < buf.len() {
            return Ok(out);
        }
    }
}

fn utf16_len(chars: &[char]) -> i32 {
    chars.iter().map(|c| c.len_utf16()).sum::<usize>() as i32
}

fn changed_span(was: &[char], now: &[char]) -> Option<(usize, usize, usize)> {
    if was == now {
        return None;
    }
    let mut start = was.iter().zip(now).take_while(|(a, b)| a == b).count();
    let room = was.len().min(now.len()) - start;
    let mut same_end = was
        .iter()
        .rev()
        .zip(now.iter().rev())
        .take(room)
        .take_while(|(a, b)| a == b)
        .count();
    if start + same_end == was.len() {
        if start > 0 {
            start -= 1;
        } else if same_end > 0 {
            same_end -= 1;
        } else {
            return Some((0, was.len(), now.len()));
        }
    }
    Some((start, was.len() - same_end, now.len() - same_end))
}

#[cfg(test)]
mod tests {
    use super::changed_span;

    fn span(a: &str, b: &str) -> Option<(usize, usize, usize)> {
        let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
        changed_span(&a, &b)
    }

    #[test]
    fn only_what_changed_is_replaced_and_never_nothing_of_the_old() {
        assert_eq!(span("会社の", "会社の"), None);
        assert_eq!(span("会社の思慮", "会社の資料"), Some((3, 5, 5)));
        assert_eq!(span("会社のし", "会社のしr"), Some((3, 4, 5)));
        assert_eq!(span("会社のしr", "会社のし"), Some((4, 5, 4)));
        assert_eq!(span("かい", "会社"), Some((0, 2, 2)));
        assert_eq!(span("", "か"), Some((0, 0, 1)));
        assert_eq!(span("の", "会社の"), Some((0, 1, 3)));
    }
}
