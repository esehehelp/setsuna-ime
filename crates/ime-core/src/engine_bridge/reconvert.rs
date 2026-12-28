use super::state::{consumed, not_consumed, Phase};
use super::{Action, EngineBridge, InputMode, KeyOutcome};
use crate::reading_align::{is_kanji, to_hira};

pub const LONGEST_SELECTION: usize = 100;

pub fn can_be_reconverted(text: &str) -> bool {
    let japanese = |c: char| is_kanji(c) || matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | '々');
    text.chars().count() <= LONGEST_SELECTION
        && !text.chars().any(char::is_control)
        && text.chars().any(japanese)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SelectionRead {
    Analyze,
    LocalOnly,
}

impl EngineBridge {
    fn reading_of_text(&self, text: &str, mode: SelectionRead) -> Option<String> {
        let typed = self.predictor.as_ref();
        if let Some(reading) = typed.and_then(|p| p.borrow_mut().reading_of(text)) {
            return Some(reading);
        }
        let shared = self.lexicon.as_ref();
        if mode == SelectionRead::LocalOnly {
            let reading = shared
                .and_then(|l| l.get_if_ready())
                .and_then(|l| l.reading_of_text(text))
                .unwrap_or_else(|| text.chars().map(to_hira).collect());
            return Some(reading);
        }
        let lexicon = shared.and_then(|l| l.get());
        let read_alone = |piece: &str| match lexicon {
            Some(l) => l.reading_of_text(piece),
            None => (!piece.chars().any(is_kanji)).then(|| piece.chars().map(to_hira).collect()),
        };
        let words = self.analysis(text, "").unwrap_or_default();
        let chars: Vec<char> = text.chars().collect();
        let (mut out, mut at) = (String::new(), 0);
        for w in words.iter() {
            if w.start < at || w.end > chars.len() {
                return read_alone(text);
            }
            out.extend(&chars[at..w.start]);
            let has_kanji = w.surface.chars().any(is_kanji);
            match w.reading.as_ref().filter(|r| has_kanji && !r.is_empty()) {
                Some(r) => out.push_str(r),
                None => out.push_str(&read_alone(&w.surface)?),
            }
            at = w.end;
        }
        let rest: String = chars[at..].iter().collect();
        if !rest.is_empty() {
            out.push_str(&read_alone(&rest)?);
        }
        Some(out)
    }

    fn take_selection(&mut self, text: &str, mode: SelectionRead) -> bool {
        if !matches!(self.phase, Phase::Empty) || !can_be_reconverted(text) {
            return false;
        }
        let Some(reading) = self.reading_of_text(text, mode) else {
            return false;
        };
        self.invalidate_engine_results();
        self.clear_composition();
        self.composing.reset();
        self.composing.set_raw_text(&reading, InputMode::Hiragana);
        let typed = self.composing.commit_reading();
        let converted = self.before_what_is_pending(text).to_string();
        let starts = match mode {
            SelectionRead::Analyze => self.aligned(&typed, &converted),
            SelectionRead::LocalOnly => None,
        }
        .map_or_else(|| vec![0; converted.chars().count()], |a| a.starts);
        self.comp.kept = Some((typed.clone(), converted.clone(), starts));
        self.comp.cached_prefix_reading = typed;
        self.comp.cached_prefix_kanji = converted;
        self.comp.selection = Some(text.to_string());
        self.phase = Phase::Composing {
            candidates: Vec::new(),
        };
        true
    }

    fn before_what_is_pending<'a>(&self, text: &'a str) -> &'a str {
        let pending = self.composing.pending_romaji();
        text.strip_suffix(pending).unwrap_or(text)
    }

    pub fn reconvert(&mut self, text: &str) -> KeyOutcome {
        if self.input_mode != InputMode::Hiragana
            || !self.take_selection(text, SelectionRead::Analyze)
        {
            return not_consumed();
        }
        self.handle_convert()
    }

    pub fn translate_selection(&mut self, text: &str) -> KeyOutcome {
        self.translate_selection_with(text, SelectionRead::Analyze)
    }

    pub fn translate_selection_nonblocking(&mut self, text: &str) -> KeyOutcome {
        self.translate_selection_with(text, SelectionRead::LocalOnly)
    }

    fn translate_selection_with(&mut self, text: &str, mode: SelectionRead) -> KeyOutcome {
        if !self.has_translator() || !self.take_selection(text, mode) {
            return not_consumed();
        }
        let source = match mode {
            SelectionRead::Analyze => self.before_what_is_pending(text),
            SelectionRead::LocalOnly => {
                self.comp.covers_typed = true;
                text
            }
        };
        self.phase = Phase::Converting {
            candidates: vec![source.to_string()],
            selected: 0,
            seg: None,
        };
        let mut out = match mode {
            SelectionRead::Analyze => self.handle_translate(),
            SelectionRead::LocalOnly => self.handle_translate_nonblocking(),
        };
        let drawn = |a: &Action| matches!(a, Action::UpdatePreedit { .. });
        if !out.actions.iter().any(drawn) {
            let text = text.to_string();
            out.actions.insert(0, Action::UpdatePreedit { text });
        }
        out
    }

    pub(super) fn give_the_selection_back(&mut self) -> Option<KeyOutcome> {
        let text = self.comp.selection.take()?;
        self.invalidate_engine_results();
        self.phase = Phase::Empty;
        self.composing.reset();
        self.composing.set_mode(self.input_mode);
        self.clear_composition();
        self.append_context(&text);
        Some(consumed(vec![
            Action::HideCandidates,
            Action::Commit { text },
        ]))
    }
}
