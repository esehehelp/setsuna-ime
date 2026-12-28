use super::state::*;
use super::*;
use crate::engine_client::EngineResult;
use chrono::Local;
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

#[derive(Default)]
struct MockState {
    dispatched: RefCell<Vec<(u64, String, String)>>,
    /// (request id, continue_beam) of the `dispatch_more` requests.
    continued: RefCell<Vec<(u64, u32)>>,
    next: RefCell<Option<EngineResult>>,
    /// The backend has exited.
    gone: std::cell::Cell<bool>,
    /// What `analyze` answers for a text (none: no analyzer).
    analyses: RefCell<HashMap<String, Vec<crate::engine_client::Word>>>,
    asked: RefCell<Vec<crate::engine_client::AnalyzeRequest>>,
    translations: RefCell<HashMap<String, String>>,
    translation: RefCell<Option<(u64, Option<String>)>>,
    translated: RefCell<Vec<String>>,
    ahead: RefCell<Vec<String>>,
    /// Readings answered as soon as they are dispatched, within the
    /// wait of Enter (`wait_latest`).
    answers: RefCell<HashMap<String, Vec<String>>>,
    waits: std::cell::Cell<usize>,
}

/// In-memory `EngineClient` for phase-machine tests. Cloning shares the
/// same state, so a test can keep a handle, hand a clone to the bridge,
/// and still inspect dispatches / inject results.
#[derive(Clone, Default)]
struct MockClient {
    state: Rc<MockState>,
}

impl MockClient {
    fn set_result(&self, reading: &str, candidates: &[&str]) {
        *self.state.next.borrow_mut() = Some(EngineResult {
            req_id: self
                .state
                .dispatched
                .borrow()
                .iter()
                .rev()
                .find(|(_, _, r)| r == reading)
                .map_or(1, |r| r.0),
            reading: reading.to_string(),
            candidates: candidates.iter().map(|s| s.to_string()).collect(),
            reading_pos: Vec::new(),
            ..Default::default()
        });
    }
    fn set_aligned(&self, reading: &str, candidates: &[&str], pos: &[&[u32]]) {
        *self.state.next.borrow_mut() = Some(EngineResult {
            req_id: self
                .state
                .dispatched
                .borrow()
                .iter()
                .rev()
                .find(|(_, _, r)| r == reading)
                .map_or(1, |r| r.0),
            reading: reading.to_string(),
            candidates: candidates.iter().map(|s| s.to_string()).collect(),
            reading_pos: pos.iter().map(|p| p.to_vec()).collect(),
            ..Default::default()
        });
    }

    /// Answer the last dispatched request (its id and reading).
    fn answer_last(&self, candidates: &[&str]) -> (String, String) {
        let (req_id, context, reading) = self.state.dispatched.borrow().last().cloned().unwrap();
        *self.state.next.borrow_mut() = Some(EngineResult {
            req_id,
            reading: reading.clone(),
            candidates: candidates.iter().map(|s| s.to_string()).collect(),
            reading_pos: Vec::new(),
            ..Default::default()
        });
        (context, reading)
    }

    fn dispatched_readings(&self) -> Vec<String> {
        self.state
            .dispatched
            .borrow()
            .iter()
            .map(|(_, _, r)| r.clone())
            .collect()
    }
}

impl EngineClient for MockClient {
    fn dispatch(&self, req_id: u64, context: &str, reading: &str) {
        self.state
            .dispatched
            .borrow_mut()
            .push((req_id, context.to_string(), reading.to_string()));
        if let Some(candidates) = self.state.answers.borrow().get(reading) {
            *self.state.next.borrow_mut() = Some(EngineResult {
                req_id,
                reading: reading.to_string(),
                candidates: candidates.clone(),
                ..Default::default()
            });
        }
    }
    fn wait_latest(&self, _timeout: std::time::Duration) -> bool {
        self.state.waits.set(self.state.waits.get() + 1);
        !self.state.answers.borrow().is_empty() && self.state.next.borrow().is_some()
    }
    fn dispatch_more(&self, req_id: u64, context: &str, reading: &str, continue_beam: u32) {
        self.dispatch(req_id, context, reading);
        self.state
            .continued
            .borrow_mut()
            .push((req_id, continue_beam));
    }
    fn take_latest(&self) -> Option<EngineResult> {
        self.state.next.borrow_mut().take()
    }
    fn is_ready(&self) -> bool {
        true
    }
    fn is_alive(&self) -> bool {
        !self.state.gone.get()
    }
    fn analyze(
        &self,
        texts: &[crate::engine_client::AnalyzeRequest],
        _timeout: std::time::Duration,
    ) -> Option<Vec<Vec<crate::engine_client::Word>>> {
        self.state.asked.borrow_mut().extend_from_slice(texts);
        let a = self.state.analyses.borrow();
        texts.iter().map(|t| a.get(&t.text).cloned()).collect()
    }
    fn translate(&self, text: &str, _timeout: std::time::Duration) -> Option<String> {
        self.state.translated.borrow_mut().push(text.to_string());
        self.state.translations.borrow().get(text).cloned()
    }
    fn start_translate(&self, req_id: u64, text: &str) -> bool {
        let answer = self.state.translations.borrow().get(text).cloned();
        *self.state.translation.borrow_mut() = Some((req_id, answer));
        true
    }
    fn take_translation(&self) -> Option<(u64, Option<String>)> {
        self.state.translation.borrow_mut().take()
    }
    fn pretranslate(&self, text: &str) {
        self.state.ahead.borrow_mut().push(text.to_string());
    }
    fn has_translator(&self) -> bool {
        !self.state.translations.borrow().is_empty()
    }
}

#[derive(Default)]
struct RewriteState {
    /// (request id, context, reading, text)
    dispatched: RefCell<Vec<(u64, String, String, String)>>,
    next: RefCell<Option<crate::rewrite_client::RewriteResult>>,
}

#[derive(Clone, Default)]
struct MockRewriter {
    state: Rc<RewriteState>,
}

impl MockRewriter {
    /// Answer the last request with `text`, or fail it with `code`.
    fn answer(&self, text: Result<&str, &str>) {
        let req_id = self.state.dispatched.borrow().last().unwrap().0;
        *self.state.next.borrow_mut() = Some(crate::rewrite_client::RewriteResult {
            req_id,
            text: text.ok().map(str::to_string),
            code: text.err().map(str::to_string),
            ms: 1.0,
        });
    }
    fn requests(&self) -> usize {
        self.state.dispatched.borrow().len()
    }
}

impl RewriteClient for MockRewriter {
    fn dispatch(&self, req_id: u64, context: &str, reading: &str, text: &str) {
        self.state.dispatched.borrow_mut().push((
            req_id,
            context.to_string(),
            reading.to_string(),
            text.to_string(),
        ));
    }
    fn cancel(&self) {}
    fn take_latest(&self) -> Option<crate::rewrite_client::RewriteResult> {
        self.state.next.borrow_mut().take()
    }
}

/// `kasano` typed and converted by the engine, with a rewriter in
/// rewrite mode.
fn rewriting_bridge() -> (EngineBridge, MockClient, MockRewriter) {
    let (mut bridge, mock) = bridge_with_mock();
    let rewriter = MockRewriter::default();
    bridge.set_rewriter(Some(Box::new(rewriter.clone())));
    assert!(bridge.set_rewrite_mode(true).is_empty());
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    (bridge, mock, rewriter)
}

fn status(actions: &[Action]) -> Option<&str> {
    actions.iter().find_map(|a| match a {
        Action::Status { text } => Some(text.as_str()),
        _ => None,
    })
}

fn shown(actions: &[Action]) -> Option<(Vec<String>, usize)> {
    actions.iter().rev().find_map(|a| match a {
        Action::ShowCandidates { list, selected } => Some((list.clone(), *selected)),
        _ => None,
    })
}

#[test]
fn the_models_read_the_context_after_anything_sensitive() {
    let (mut bridge, _mock) = bridge_with_mock();
    bridge.set_app_context(Some("詳細はhttps://example.com/aを見て、"));
    assert_eq!(bridge.context(), "を見て、");
    bridge.set_app_context(Some("今日は晴れ。"));
    assert_eq!(bridge.context(), "今日は晴れ。");
}

#[test]
fn a_private_field_has_no_context_and_learns_nothing() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_private_field(true);
    bridge.set_app_context(Some("今日は"));
    assert_eq!(bridge.context(), "");
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    bridge.handle_space();
    bridge.handle_down();
    bridge.handle_enter();
    // the commit is no context either
    assert_eq!(bridge.context(), "");
    bridge.set_private_field(false);
    bridge.set_app_context(Some("今日は"));
    assert_eq!(bridge.context(), "今日は");
}

#[test]
fn the_rewriter_gets_no_sensitive_context_nor_text() {
    let (mut bridge, mock) = bridge_with_mock();
    let rewriter = MockRewriter::default();
    bridge.set_rewriter(Some(Box::new(rewriter.clone())));
    bridge.set_rewrite_mode(true);
    // the context holds a password word: none of it is sent, not even
    // the text after it
    bridge.set_app_context(Some("パスワードは"));
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の"]);
    bridge.apply_async_result();
    bridge.handle_space();
    assert_eq!(rewriter.state.dispatched.borrow()[0].1, "");
    bridge.handle_escape();
    bridge.handle_escape();
    bridge.set_app_context(Some("今日は"));
    type_str(&mut bridge, "kasano");
    bridge.handle_space();
    assert_eq!(
        rewriter.state.dispatched.borrow().last().unwrap().1,
        "今日は"
    );
    // a conversion that is a token itself is not sent at all
    bridge.handle_escape();
    bridge.handle_escape();
    let before = rewriter.state.dispatched.borrow().len();
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["AKIAIOSFODNN7EXAMPLE"]);
    bridge.apply_async_result();
    bridge.handle_space();
    assert_eq!(rewriter.state.dispatched.borrow().len(), before);
}

#[test]
fn rewrite_mode_needs_a_rewriter() {
    let (mut bridge, _mock) = bridge_with_mock();
    bridge.set_rewrite_mode(true);
    assert!(!bridge.rewrite_mode());
}

#[test]
fn the_conversion_key_asks_for_a_rewrite_that_comes_first() {
    let (mut bridge, _mock, rewriter) = rewriting_bridge();
    let out = bridge.handle_space();
    assert_eq!(status(&out.actions), Some("書き直し中…"));
    {
        let sent = rewriter.state.dispatched.borrow();
        assert_eq!((sent[0].2.as_str(), sent[0].3.as_str()), ("かさの", "傘の"));
    }
    rewriter.answer(Ok("傘の"));
    // the same text as the engine's top: it moves first, once
    let actions = bridge.apply_async_result();
    let (list, selected) = shown(&actions).unwrap();
    assert_eq!(
        (list[0].as_str(), list[1].as_str(), selected),
        ("傘の", "笠の", 0)
    );
    assert_eq!(status(&actions), Some(""));
}

#[test]
fn a_conversion_opened_on_its_segments_asks_for_no_rewrite() {
    // Space on the last segment
    let (mut bridge, mock, rewriter) = rewriting_bridge();
    bridge.cfg.space_last_segment = true;
    let pos: &[u32] = &[0, 2];
    mock.set_aligned("かさの", &["傘の", "笠の"], &[pos, pos]);
    bridge.apply_async_result();
    let out = bridge.handle_space();
    assert_eq!(status(&out.actions), None, "{:?}", out.actions);
    assert!(rewriter.state.dispatched.borrow().is_empty());
    // ← on the live conversion
    let (mut bridge, _mock, rewriter) = rewriting_bridge();
    let out = bridge.handle_move_cursor(-1);
    assert!(bridge.is_converting());
    assert_eq!(status(&out.actions), None, "{:?}", out.actions);
    assert!(rewriter.state.dispatched.borrow().is_empty());
}

#[test]
fn a_rewrite_keeps_a_selection_off_the_top() {
    let (mut bridge, _mock, rewriter) = rewriting_bridge();
    bridge.handle_space();
    bridge.handle_down();
    rewriter.answer(Ok("傘をさして"));
    let actions = bridge.apply_async_result();
    let (list, selected) = shown(&actions).unwrap();
    assert_eq!(list[0], "傘をさして");
    assert_eq!(list[selected], "笠の");
    assert!(actions.contains(&Action::UpdatePreedit {
        text: "笠の".into()
    }));
    // Enter commits the selection, the context grows by it
    let out = bridge.handle_enter();
    assert!(out.actions.contains(&Action::Commit {
        text: "笠の".into()
    }));
}

#[test]
fn enter_commits_the_rewrite() {
    let (mut bridge, _mock, rewriter) = rewriting_bridge();
    bridge.handle_space();
    rewriter.answer(Ok("傘をさして"));
    bridge.apply_async_result();
    let out = bridge.handle_enter();
    assert!(out.actions.contains(&Action::Commit {
        text: "傘をさして".into()
    }));
    assert_eq!(bridge.context(), "傘をさして");
}

#[test]
fn the_same_reading_is_rewritten_once() {
    let (mut bridge, _mock, rewriter) = rewriting_bridge();
    bridge.handle_space();
    rewriter.answer(Ok("傘をさして"));
    bridge.apply_async_result();
    bridge.handle_escape();
    let out = bridge.handle_space();
    assert_eq!(rewriter.requests(), 1);
    assert_eq!(status(&out.actions), None);
    assert_eq!(shown(&out.actions).unwrap().0[0], "傘をさして");
}

#[test]
fn a_failed_rewrite_says_why() {
    let (mut bridge, _mock, rewriter) = rewriting_bridge();
    bridge.handle_space();
    rewriter.answer(Err("usage_limit"));
    let actions = bridge.apply_async_result();
    assert_eq!(
        status(&actions),
        Some(crate::rewrite_client::failure_message("usage_limit"))
    );
    assert!(shown(&actions).is_none());
}

#[test]
fn rewrite_mode_turned_on_over_an_open_conversion_asks_at_once() {
    let (mut bridge, _mock, rewriter) = rewriting_bridge();
    bridge.set_rewrite_mode(false);
    bridge.handle_space();
    assert_eq!(rewriter.requests(), 0);
    let actions = bridge.set_rewrite_mode(true);
    assert_eq!(status(&actions), Some("書き直し中…"));
    assert_eq!(rewriter.requests(), 1);
}

#[test]
fn user_words_come_first_and_inside_longer_readings() {
    let (mut bridge, mock) = bridge_with_mock();
    let (entries, _) = crate::user_dict::parse("かさ\t笠\t名詞\n");
    bridge.set_user_dict(Some(crate::user_dict::UserDict::new(&entries)));
    type_str(&mut bridge, "kasa");
    mock.set_result("かさ", &["傘", "嵩"]);
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[0], "笠");
    bridge.handle_escape();
    bridge.handle_escape();
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "嵩の"]);
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[0], "笠の");
}

#[test]
fn the_command_reading_offers_switches_that_commit_nothing() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    bridge.cfg.mark_uncertain = true;
    let convert = |bridge: &mut EngineBridge| {
        type_str(bridge, "komando");
        mock.set_result("こまんど", &["コマンド", "こまんど"]);
        bridge.apply_async_result();
        bridge.handle_space()
    };
    let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
    assert_eq!(
        &list[..3],
        [
            "コマンド",
            "【ライブ変換をオフ】",
            "【紛らわしい箇所の下線をオフ】"
        ]
    );
    assert!(!list.iter().any(|c| c.contains("予測変換")));
    bridge.handle_escape();
    bridge.handle_escape();
    bridge.set_saves_settings(true);
    let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
    assert_eq!(list[3], "【予測変換をオン】");
    bridge.handle_escape();
    bridge.handle_escape();
    bridge.set_saves_settings(false);
    convert(&mut bridge);
    bridge.handle_down();
    let out = bridge.handle_enter();
    assert!(commits(&out.actions).is_empty());
    assert_eq!(
        status(&out.actions),
        Some("ライブ変換をオフにしました（設定ファイルには保存していません）")
    );
    assert!(!bridge.cfg.live_conversion && !bridge.is_active());
    let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
    assert_eq!(list[1], "【ライブ変換をオン】");
    type_str(&mut bridge, "x");
    assert!(bridge.is_active());
}

#[test]
fn a_segment_read_as_the_command_reading_offers_no_switches() {
    let (mut bridge, mock) = bridge_with_mock();
    let switches = |bridge: &EngineBridge| {
        bridge
            .segmented()
            .unwrap()
            .segs
            .iter()
            .flat_map(|s| s.cands.clone())
            .filter(|c| c.starts_with('【'))
            .collect::<Vec<_>>()
    };
    type_str(&mut bridge, "komandowo");
    mock.set_aligned("こまんどを", &["コマンドを"], &[&[0, 1, 2, 3, 4]]);
    bridge.apply_async_result();
    bridge.handle_space();
    bridge.handle_move_cursor(1);
    let out = bridge.handle_resize(-1);
    assert_eq!(segments_shown(&out.actions).0, v(&["こまんど", "を"]));
    mock.answer_last(&["コマンド", "こまんど"]);
    bridge.apply_async_result();
    assert_eq!(bridge.segmented().unwrap().segs[0].cands[0], "コマンド");
    assert!(switches(&bridge).is_empty(), "{:?}", switches(&bridge));
    bridge.handle_escape();
    bridge.handle_escape();
    type_str(&mut bridge, "komando");
    mock.set_aligned("こまんど", &["コマンド"], &[&[0, 1, 2, 3]]);
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert!(list.iter().any(|c| c.starts_with('【')), "{list:?}");
    bridge.handle_move_cursor(1);
    assert!(switches(&bridge).is_empty(), "{:?}", switches(&bridge));
}

#[test]
fn a_pinned_candidate_comes_first_until_it_is_unpinned() {
    let dir = std::env::temp_dir().join(format!("setsuna-bridge-pin-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    bridge.set_pinned(Some(crate::pinned::Pinned::at(dir.join("pinned.jsonl"))));
    let convert = |bridge: &mut EngineBridge| {
        type_str(bridge, "kami");
        mock.set_result("かみ", &["紙", "神", "髪"]);
        bridge.apply_async_result();
        bridge.handle_space()
    };
    let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
    let at = list.iter().position(|c| c == "髪").unwrap();
    let out = bridge.handle_pin_candidate(at);
    assert_eq!(status(&out.actions), Some("先頭に固定しました"));
    let (pinned, selected) = shown(&out.actions).unwrap();
    assert_eq!(
        (&pinned[..3], selected),
        (&["髪".to_string(), "紙".into(), "神".into()][..], 0)
    );
    assert_eq!(bridge.pinned_indices(), [0]);
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["髪"]);
    let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
    assert_eq!(list[0], "髪");
    let out = bridge.handle_pin_candidate(0);
    assert_eq!(status(&out.actions), Some("固定を解除しました"));
    assert!(bridge.pinned_indices().is_empty());
    bridge.handle_escape();
    bridge.handle_escape();
    let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
    assert_eq!(list[0], "紙");
    bridge.handle_escape();
    bridge.handle_escape();
    type_str(&mut bridge, "kamik");
    mock.set_result("かみ", &["紙", "神", "髪"]);
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    let at = list.iter().position(|c| c == "神").unwrap();
    bridge.handle_pin_candidate(at);
    bridge.handle_escape();
    bridge.handle_escape();
    let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
    assert_eq!(list[0], "神");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn external_words_follow_the_first_candidate_and_are_not_learned() {
    let dir = std::env::temp_dir().join(format!("setsuna-bridge-external-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (mut bridge, mock) = bridge_with_mock();
    let cfg = crate::config::LearningCfg::default();
    bridge.set_learning(Some(Learning::at(dir.join("learning.jsonl"), &cfg)));
    let exact = crate::external_dict::parse("せいひん\tABC-1234\nせいひん\tDEF-5678\n");
    let prefix = crate::external_dict::parse("せいかつひ\t月10万円\n");
    bridge.set_external_dict(Some(crate::external_dict::ExternalDicts::new([
        (exact.as_slice(), false),
        (prefix.as_slice(), true),
    ])));
    let convert = |bridge: &mut EngineBridge| {
        type_str(bridge, "seihin");
        mock.set_result("せいひん", &["製品", "精品"]);
        bridge.apply_async_result();
        bridge.handle_space()
    };
    let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
    assert_eq!(&list[..4], ["製品", "ABC-1234", "DEF-5678", "精品"]);
    bridge.handle_down();
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["ABC-1234"]);
    let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
    assert_eq!(list[0], "製品");
    bridge.handle_escape();
    bridge.handle_escape();
    let history = dir.join("prediction.jsonl");
    bridge.set_predictor(Some(crate::predict::Predictor::at(history.clone())));
    type_str(&mut bridge, "seika");
    let out = bridge.handle_down();
    assert_eq!(preedit(&out.actions).as_deref(), Some("月10万円"));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["月10万円"]);
    assert!(std::fs::read_to_string(&history)
        .unwrap_or_default()
        .is_empty());
    assert!(bridge.ctx.last_commit.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ctrl_delete_forgets_a_learned_candidate_or_hides_it() {
    let dir = std::env::temp_dir().join(format!("setsuna-bridge-forget-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (mut bridge, mock) = bridge_with_mock();
    let cfg = crate::config::LearningCfg::default();
    bridge.set_learning(Some(Learning::at(dir.join("learning.jsonl"), &cfg)));
    bridge.set_hidden(Some(crate::hidden::Hidden::at(dir.join("hidden.jsonl"))));
    let convert = |bridge: &mut EngineBridge| {
        type_str(bridge, "kasano");
        mock.set_result("かさの", &["傘の", "笠の", "嵩の"]);
        bridge.apply_async_result();
        bridge.handle_space()
    };
    // nothing learned for 笠の: hidden from now on
    convert(&mut bridge);
    bridge.handle_down();
    let out = bridge.handle_forget_candidate();
    assert_eq!(status(&out.actions), Some("候補を非表示にしました"));
    assert!(!shown(&out.actions).unwrap().0.contains(&"笠の".to_string()));
    bridge.handle_escape();
    bridge.handle_escape();
    let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
    assert!(!list.contains(&"笠の".to_string()));
    // 嵩の chosen, so learned first; Ctrl+Delete forgets that
    for _ in 0..list.iter().position(|c| c == "嵩の").unwrap() {
        bridge.handle_down();
    }
    bridge.handle_enter();
    let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
    assert_eq!(list[0], "嵩の");
    let out = bridge.handle_forget_candidate();
    assert_eq!(status(&out.actions), Some("学習を取り消しました"));
    bridge.handle_escape();
    bridge.handle_escape();
    let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
    assert_eq!(list[0], "傘の");
    // the kana stay
    let i = list.iter().position(|c| c == "かさの").unwrap();
    for _ in 0..i {
        bridge.handle_down();
    }
    let out = bridge.handle_forget_candidate();
    assert_eq!(status(&out.actions), Some("この候補は非表示にできません"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_private_field_hides_no_candidate() {
    let dir = std::env::temp_dir().join(format!(
        "setsuna-bridge-hide-private-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_hidden(Some(crate::hidden::Hidden::at(dir.join("hidden.jsonl"))));
    bridge.set_private_field(true);
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の", "嵩の"]);
    bridge.apply_async_result();
    bridge.handle_space();
    bridge.handle_down();
    let out = bridge.handle_forget_candidate();
    assert_eq!(
        status(&out.actions),
        Some("この欄では候補を非表示にできません")
    );
    assert!(!dir.join("hidden.jsonl").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn picking_the_engines_second_over_a_rewrite_learns_against_its_top() {
    let (mut bridge, _mock, rewriter) = rewriting_bridge();
    let dir = std::env::temp_dir().join(format!(
        "setsuna-bridge-rewrite-learn-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let cfg = crate::config::LearningCfg::default();
    bridge.set_learning(Some(Learning::at(dir.join("learning.jsonl"), &cfg)));
    bridge.handle_space();
    rewriter.answer(Ok("傘をさして"));
    bridge.apply_async_result();
    // the rewrite, 傘の, 笠の: pick 笠の
    bridge.handle_down();
    bridge.handle_down();
    bridge.handle_enter();
    let log = std::fs::read_to_string(dir.join("learning.jsonl")).unwrap();
    assert!(log.contains("笠の") && log.contains("傘の"), "{log}");
    assert!(!log.contains("傘をさして"), "{log}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The engine's answer to the last request, with converter scores.
fn answer_scored(mock: &MockClient, candidates: &[&str], scores: &[f32]) {
    let (req_id, _, reading) = mock.state.dispatched.borrow().last().cloned().unwrap();
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id,
        reading,
        candidates: candidates.iter().map(|s| s.to_string()).collect(),
        scores: scores.to_vec(),
        ..Default::default()
    });
}

/// A bridge on a mock engine. Emoji are off: the lists the tests
/// compare are the engine's (`emoji_join_the_list` has them on).
fn bridge_with_mock() -> (EngineBridge, MockClient) {
    let mock = MockClient::default();
    let mut bridge = EngineBridge::new(Some(Box::new(mock.clone())));
    bridge.cfg.emoji_enabled = false;
    (bridge, mock)
}

#[test]
fn commands_typed_at_a_word_start_go_to_the_app() {
    let (mut bridge, _mock) = bridge_with_mock();
    bridge.cfg.pass_commands = true;
    bridge.set_app_context(Some("hello "));
    assert!(!bridge.handle_punctuation("・").consumed);
    for c in "review-pr".chars() {
        assert!(!bridge.handle_char(c).consumed, "{c}");
    }
    assert!(!bridge.would_consume(&KeyKind::Char('x')));
    // the space ends it: romaji again
    bridge.handle_space();
    assert!(bridge.handle_char('k').consumed);
    bridge.handle_escape();
    // not at a word's start, or the text unknown: a symbol as usual
    bridge.set_app_context(Some("今日は"));
    assert!(bridge.handle_punctuation("・").consumed);
    bridge.handle_escape();
    bridge.forget_context();
    assert!(bridge.handle_punctuation("＠").consumed);
}

#[test]
fn commits_are_predicted_and_down_opens_them() {
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-predict-{}.jsonl",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    bridge.set_predictor(Some(crate::predict::Predictor::at(path.clone())));
    type_str(&mut bridge, "kasanoshita");
    mock.set_result("かさのした", &["傘の下"]);
    bridge.apply_async_result();
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["傘の下"]);
    // its start typed: predicted, but no window comes up by itself;
    type_str(&mut bridge, "kasanos");
    assert_eq!(bridge.predictions().len(), 1);
    assert!(bridge.suggestions().is_empty());
    let out = bridge.handle_down();
    assert_eq!(preedit(&out.actions).as_deref(), Some("傘の下"));
    // the s still being typed is no part of it
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["傘の下"]);
    // Escape from them goes back to typing
    type_str(&mut bridge, "kasano");
    bridge.handle_down();
    bridge.handle_escape();
    assert!(!bridge.is_converting() && bridge.is_active());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn the_commit_before_is_the_one_the_caret_is_after() {
    let dir = temp_dir("commit-before");
    let path = dir.join("prediction.jsonl");
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_predictor(Some(crate::predict::Predictor::at(path.clone())));
    let mut write = |before: Option<&str>| {
        bridge.set_app_context(before);
        type_str(&mut bridge, "kasano");
        mock.set_result("かさの", &["傘の"]);
        bridge.apply_async_result();
        bridge.handle_space();
        assert_eq!(commits(&bridge.handle_enter().actions), vec!["傘の"]);
        let text = std::fs::read_to_string(&path).unwrap();
        let last: serde_json::Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
        last["p"].as_str().unwrap_or("").to_string()
    };
    assert_eq!(write(Some("雨の日。")), "");
    assert_eq!(write(None), "傘の");
    assert_eq!(write(Some("雨の日。傘の")), "傘の");
    assert_eq!(write(Some("雨の日。\n傘の\n")), "傘の");
    assert_eq!(write(Some("雨の日。")), "");
    assert_eq!(write(Some("雨の日。傘")), "");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn emoji_join_the_list() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.emoji_enabled = true;
    type_str(&mut bridge, "nikoniko");
    mock.set_result("にこにこ", &["ニコニコ"]);
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert!(list.contains(&"😊".to_string()));
    assert!(list.last().unwrap().contains('^'));
}

#[test]
fn a_client_whose_daemon_exited_counts_as_none() {
    // the frontend starts a new daemon when `has_client` is false; a dead
    // one kept counting as a client left the IME converting nothing
    let (bridge, mock) = bridge_with_mock();
    assert!(bridge.has_client());
    mock.state.gone.set(true);
    assert!(!bridge.has_client());
    assert!(!EngineBridge::new(None).has_client());
}

fn type_str(bridge: &mut EngineBridge, s: &str) {
    for c in s.chars() {
        bridge.handle_char(c);
    }
}

/// A bridge with the small mixed-input model of the `mixed` tests.
fn mixed_bridge() -> (EngineBridge, MockClient) {
    let (mut bridge, mock) = bridge_with_mock();
    let model = std::sync::Arc::new(crate::mixed::tests::model());
    bridge.set_mixed(
        Some(model),
        &crate::config::default_symbol_map(),
        crate::mixed::Casing::default(),
    );
    (bridge, mock)
}

#[test]
fn a_sign_beside_a_digit_has_the_width_the_list_gives_it_while_typed() {
    for (typed, shown) in [
        ("+", "＋"),
        ("+3", "+3"),
        ("+30", "+30"),
        ("3+", "3+"),
        ("-3", "-3"),
        ("3%", "3％"),
        ("$3", "$3"),
        ("1:3", "1:3"),
        ("3<5", "3<5"),
        ("\\3", "¥3"),
        ("\\30", "¥30"),
        ("3>5", "3>5"),
    ] {
        let (mut bridge, _mock) = mixed_bridge();
        bridge.cfg.symbol_width = crate::config::SymbolWidth::Auto;
        type_str(&mut bridge, typed);
        assert_eq!(bridge.live_preedit(), shown, "{typed}");
        let committed = commits(&bridge.handle_enter().actions);
        assert_eq!(committed, vec![shown], "{typed}");
    }
}

#[test]
fn mixed_shift_letters_type_into_the_composition() {
    let (mut bridge, _mock) = mixed_bridge();
    for c in "GitHub".chars() {
        if c.is_ascii_uppercase() {
            bridge.handle_shifted_alpha(c);
        } else {
            bridge.handle_char(c);
        }
    }
    let out = {
        type_str(&mut bridge, "ni");
        bridge.handle_enter()
    };
    assert_eq!(commits(&out.actions), vec!["GitHubに"]);
}

#[test]
fn mixed_space_after_english_types_a_space() {
    let (mut bridge, _mock) = mixed_bridge();
    type_str(&mut bridge, "hello");
    let out = bridge.handle_space();
    assert_eq!(preedit(&out.actions).as_deref(), Some("hello "));
    assert!(!bridge.is_converting());
    type_str(&mut bridge, "google");
    // two words: an English sentence, with its capital
    assert_eq!(
        preedit(&bridge.handle_space().actions).as_deref(),
        Some("Hello google ")
    );
    assert_eq!(
        commits(&bridge.handle_enter().actions),
        vec!["Hello google "]
    );
}

#[test]
fn space_after_an_arrow_alone_lists_its_signs_and_enter_keeps_it() {
    let (mut bridge, _mock) = mixed_bridge();
    type_str(&mut bridge, "->");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["->"]);
    bridge.set_app_context(Some("です。"));
    type_str(&mut bridge, "->");
    let out = bridge.handle_space();
    assert!(bridge.is_converting());
    assert_eq!(preedit(&out.actions).as_deref(), Some("→"));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["→"]);
    bridge.set_app_context(Some("fn main() "));
    type_str(&mut bridge, "->");
    let out = bridge.handle_space();
    assert!(!bridge.is_converting());
    assert_eq!(preedit(&out.actions).as_deref(), Some("-> "));
}

#[test]
fn mixed_space_twice_after_english_offers_it_with_a_space() {
    let (mut bridge, _mock) = mixed_bridge();
    type_str(&mut bridge, "hello");
    bridge.handle_space();
    let out = bridge.handle_space();
    assert!(bridge.is_converting());
    assert_eq!(preedit(&out.actions).as_deref(), Some("hello "));
    // the next key commits it, as between English words
    assert_eq!(commits(&bridge.handle_char('w').actions), vec!["hello "]);
}

#[test]
fn live_conversion_reads_a_pending_n_as_n_kana() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "kekkon");
    // the engine converts けっこん, not けっこ, for Enter; the preview
    // shows the n as typed
    assert_eq!(mock.dispatched_readings().last().unwrap(), "けっこん");
    mock.set_result("けっこん", &["結婚"]);
    let out = bridge.apply_async_result();
    assert_eq!(preedit(&out).as_deref(), Some("けっこn"));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["結婚"]);
    // a vowel after it converts again
    type_str(&mut bridge, "kekkona");
    assert_eq!(mock.dispatched_readings().last().unwrap(), "けっこな");
    // typed to its end (nn), the conversion of けっこん is shown
    bridge.handle_escape();
    type_str(&mut bridge, "kekkonn");
    mock.set_result("けっこん", &["結婚"]);
    assert_eq!(
        preedit(&bridge.apply_async_result()).as_deref(),
        Some("結婚")
    );
}

#[test]
fn a_pending_n_shows_as_typed_after_the_conversion_before_it() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "kyouha");
    mock.set_result("きょうは", &["今日は"]);
    assert_eq!(
        preedit(&bridge.apply_async_result()).as_deref(),
        Some("今日は")
    );
    let out = bridge.handle_char('n');
    assert_eq!(preedit(&out.actions).as_deref(), Some("今日はn"));
    // the conversion of きょうはん does not take its place
    mock.set_result("きょうはん", &["共犯"]);
    assert_eq!(
        preedit(&bridge.apply_async_result()).as_deref(),
        Some("今日はn")
    );
    // nor does the whole go back to kana when the n becomes な
    let out = bridge.handle_char('a');
    assert_eq!(preedit(&out.actions).as_deref(), Some("今日はな"));
    mock.set_result("きょうはな", &["今日花"]);
    assert_eq!(
        preedit(&bridge.apply_async_result()).as_deref(),
        Some("今日花")
    );
    // Enter on a pending n commits the conversion with ん
    bridge.handle_escape();
    bridge.handle_escape();
    type_str(&mut bridge, "kyouhan");
    mock.set_result("きょうはん", &["共犯"]);
    bridge.apply_async_result();
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["共犯"]);
    // and Space shows it, not asking the engine again
    type_str(&mut bridge, "kyouhan");
    mock.set_result("きょうはん", &["共犯"]);
    bridge.apply_async_result();
    let sent = mock.dispatched_readings().len();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[0], "共犯");
    assert_eq!(mock.dispatched_readings().len(), sent);
}

fn paused_on_n(
    typed: &str,
    before: (&str, &str),
    with_n: (&str, &str),
) -> (EngineBridge, MockClient) {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, typed);
    mock.set_result(before.0, &[before.1]);
    bridge.apply_async_result();
    bridge.handle_char('n');
    mock.set_result(with_n.0, &[with_n.1]);
    bridge.apply_async_result();
    (bridge, mock)
}

fn pause(bridge: &mut EngineBridge) -> Option<String> {
    let left = bridge.deferred_for()?;
    assert!(left > Duration::from_millis(200), "{left:?}");
    assert!(bridge.tick().is_empty());
    bridge.comp.done_due = Some(Instant::now());
    let shown = preedit(&bridge.tick());
    assert!(bridge.comp.done_due.is_none());
    shown
}

#[test]
fn a_pause_on_a_final_n_shows_the_conversion_enter_commits() {
    let kaizen = || paused_on_n("kaize", ("かいぜ", "カイゼ"), ("かいぜん", "改善"));
    let (mut bridge, _) = kaizen();
    assert_eq!(bridge.live_preedit(), "カイゼn");
    assert_eq!(pause(&mut bridge).as_deref(), Some("改善"));
    assert_eq!(bridge.live_preedit(), "改善");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["改善"]);

    let (mut bridge, _) = kaizen();
    pause(&mut bridge);
    let out = bridge.handle_char('a');
    assert_eq!(preedit(&out.actions).as_deref(), Some("カイゼな"));

    let (mut bridge, _) = kaizen();
    pause(&mut bridge);
    bridge.comp.list_starts.insert("改善".into(), vec![0, 2]);
    assert_eq!(
        preedit(&bridge.handle_backspace().actions).as_deref(),
        Some("改")
    );

    let (mut bridge, _) = kaizen();
    assert_eq!(
        preedit(&bridge.handle_backspace().actions).as_deref(),
        Some("カイゼ")
    );

    let (mut bridge, _) = kaizen();
    pause(&mut bridge);
    assert_eq!(
        preedit(&bridge.handle_escape().actions).as_deref(),
        Some("かいぜn")
    );

    let (mut bridge, _) = kaizen();
    pause(&mut bridge);
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[0], "改善");
}

#[test]
fn a_pause_on_a_capital_and_a_particle_shows_the_particle() {
    let typed = || {
        let (mut bridge, mock) = bridge_with_mock();
        let model = crate::mixed::tests::model_with("animation\t300\t300\n");
        bridge.set_mixed(
            Some(std::sync::Arc::new(model)),
            &crate::config::default_symbol_map(),
            crate::mixed::Casing::default(),
        );
        bridge.cfg.live_conversion = true;
        type_str(&mut bridge, "kaigi");
        bridge.handle_shifted_alpha('A');
        type_str(&mut bridge, "ni");
        mock.set_result("かいぎAni", &["会議Ani"]);
        bridge.apply_async_result();
        (bridge, mock)
    };
    let (mut bridge, _mock) = typed();
    assert_eq!(bridge.live_preedit(), "会議Ani");
    assert_eq!(pause(&mut bridge).as_deref(), Some("会議Aに"));
    let out = bridge.handle_char('m');
    assert_eq!(preedit(&out.actions).as_deref(), Some("会議Anim"));

    let (mut bridge, _mock) = typed();
    pause(&mut bridge);
    let out = bridge.handle_backspace();
    assert_eq!(preedit(&out.actions).as_deref(), Some("会議A"));
    assert_eq!(bridge.composing.live_reading(), "かいぎA");

    let (mut bridge, _mock) = typed();
    bridge.handle_backspace();
    assert_eq!(bridge.composing.live_reading(), "かいぎAn");

    let (mut bridge, _mock) = typed();
    pause(&mut bridge);
    assert_eq!(commits(&bridge.flush_shown().actions), ["会議Aに"]);
}

#[test]
fn a_pause_after_a_model_number_or_a_value_shows_the_particle() {
    let typed = || {
        let (mut bridge, mock) = bridge_with_mock();
        let model = crate::mixed::tests::model_with("usb\t3000\t300\n");
        bridge.set_mixed(
            Some(std::sync::Arc::new(model)),
            &crate::config::default_symbol_map(),
            crate::mixed::Casing::default(),
        );
        bridge.cfg.live_conversion = true;
        bridge.handle_shifted_alpha('A');
        type_str(&mut bridge, "4ni");
        assert_eq!(bridge.live_preedit(), "A4ni");
        (bridge, mock)
    };
    let (mut bridge, _mock) = typed();
    assert_eq!(pause(&mut bridge).as_deref(), Some("A4に"));
    let out = bridge.handle_backspace();
    assert_eq!(preedit(&out.actions).as_deref(), Some("A4"));

    let (mut bridge, _mock) = typed();
    pause(&mut bridge);
    assert_eq!(commits(&bridge.handle_enter().actions), ["A4に"]);
}

#[test]
fn a_pause_shows_the_conversion_of_what_enter_reads() {
    let typed = || {
        let (mut bridge, mock) = bridge_with_mock();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        bridge.set_mixed(
            Some(std::sync::Arc::new(
                crate::mixed::MixedModel::load(&dir).unwrap(),
            )),
            &crate::config::default_symbol_map(),
            crate::mixed::Casing::default(),
        );
        bridge.cfg.live_conversion = true;
        type_str(&mut bridge, "henkousiteok");
        mock.set_result("へんこうしてお", &["変更してお"]);
        bridge.apply_async_result();
        assert_eq!(bridge.live_preedit(), "変更しておk");
        assert_eq!(pause(&mut bridge), None);
        assert_eq!(
            mock.dispatched_readings().last().map(String::as_str),
            Some("へんこうしてOK")
        );
        (bridge, mock)
    };
    let answered = || {
        let (mut bridge, mock) = typed();
        mock.set_result("へんこうしてOK", &["変更してOK"]);
        let shown = preedit(&bridge.apply_async_result());
        assert_eq!(shown.as_deref(), Some("変更してOK"));
        assert_eq!(bridge.live_preedit(), "変更してOK");
        (bridge, mock)
    };
    let (mut bridge, mock) = answered();
    mock.set_result("へんこうしてOK", &["変更してOK"]);
    assert_eq!(commits(&bridge.handle_enter().actions), ["変更してOK"]);

    let (mut bridge, _mock) = answered();
    let out = bridge.handle_char('u');
    assert_eq!(preedit(&out.actions).as_deref(), Some("変更しておく"));

    let (mut bridge, _mock) = answered();
    let out = bridge.handle_backspace();
    assert_eq!(preedit(&out.actions).as_deref(), Some("変更してお"));

    let (mut bridge, mock) = typed();
    bridge.handle_char('u');
    mock.set_result("へんこうしてOK", &["変更してOK"]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "変更しておく");

    let (mut bridge, mock) = typed();
    for _ in 0..2 {
        bridge.handle_backspace();
    }
    type_str(&mut bridge, "hokahad");
    assert!(bridge.composing.reads_otherwise_when_done());
    let sent = mock.dispatched_readings().len();
    pause(&mut bridge);
    assert_eq!(mock.dispatched_readings().len(), sent);

    let (mut bridge, _mock) = answered();
    assert_eq!(commits(&bridge.flush_shown().actions), ["変更してOK"]);
    assert!(bridge.composing.is_empty());

    let (mut bridge, _mock) = typed();
    assert_eq!(commits(&bridge.flush_shown().actions), ["変更しておk"]);

    let (mut bridge, mock) = answered();
    mock.state
        .translations
        .borrow_mut()
        .insert("変更してOK".into(), "Changed, OK".into());
    bridge.handle_translate();
    assert_eq!(mock.state.translated.borrow().as_slice(), ["変更してOK"]);
}

#[test]
fn a_pause_on_the_n_of_a_short_reading_shows_it_as_kana() {
    let (mut bridge, _mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "ken");
    assert_eq!(bridge.live_preedit(), "けn");
    assert_eq!(pause(&mut bridge).as_deref(), Some("けん"));
    let out = bridge.handle_char('a');
    assert_eq!(preedit(&out.actions).as_deref(), Some("けな"));
}

#[test]
fn a_pause_on_an_n_that_ends_no_word_leaves_it_as_typed() {
    let table = "今日\tきょう\t6.0\tnoun\nは\tは\t2.0\tpart\n共犯\tきょうはん\t14.0\tnoun\n\
                 カイゼ\tかいぜ\t18.0\tnoun\n改善\tかいぜん\t8.0\tnoun\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-pause-on-n-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let lexicon = crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    };
    let (mut bridge, _) = paused_on_n("kyouha", ("きょうは", "今日は"), ("きょうはん", "共犯"));
    bridge.set_lexicon(&lexicon);
    assert_eq!(pause(&mut bridge), None);
    assert_eq!(bridge.live_preedit(), "今日はn");
    let (mut bridge, _) = paused_on_n("kaize", ("かいぜ", "カイゼ"), ("かいぜん", "改善"));
    bridge.set_lexicon(&lexicon);
    assert_eq!(pause(&mut bridge).as_deref(), Some("改善"));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_result_after_the_pause_is_shown_at_once() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "kaizen");
    bridge.comp.done_due = Some(Instant::now());
    assert!(bridge.tick().is_empty());
    assert!(bridge.deferred_for().is_none());
    mock.set_result("かいぜん", &["改善"]);
    bridge.apply_async_result();
    assert_eq!(preedit(&bridge.tick()).as_deref(), Some("改善"));
}

#[test]
fn a_reading_whose_end_changed_keeps_the_conversion_it_shares() {
    // mixed input reading letters otherwise, a kana replaced: the shared
    // start stays converted while the new end is
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "watashiha");
    mock.set_result("わたしは", &["私は"]);
    bridge.apply_async_result();
    bridge.comp.cached_prefix_reading = "わたしわ".into();
    bridge.comp.cached_prefix_kanji = "私わ".into();
    assert_eq!(bridge.live_preedit(), "私は");
}

#[test]
fn mixed_enter_commits_what_the_whole_reads_as() {
    // the shipped model knows ok
    let (mut bridge, mock) = bridge_with_mock();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
    bridge.set_mixed(
        Some(std::sync::Arc::new(
            crate::mixed::MixedModel::load(&dir).unwrap(),
        )),
        &crate::config::default_symbol_map(),
        crate::mixed::Casing::default(),
    );
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "ok");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["OK"]);
    // with kana in it, that reading is converted, not committed as kana
    // (げんだいぶんめいok: お and a pending k while typed)
    mock.state
        .answers
        .borrow_mut()
        .insert("げんだいぶんめいOK".into(), vec!["現代文明OK".into()]);
    type_str(&mut bridge, "genndaibunnmeiok");
    assert_eq!(bridge.live_preedit(), "げんだいぶんめいおk");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["現代文明OK"]);
}

#[test]
fn a_key_can_wait_for_its_conversion_and_show_it_at_once() {
    let (mut bridge, mock) = bridge_with_mock();
    mock.state
        .answers
        .borrow_mut()
        .insert("きしゃ".into(), vec!["記者".into()]);
    let mut last = Vec::new();
    for c in "kisha".chars() {
        last = bridge.handle_char(c).actions;
    }
    // the key shows the kana; its conversion, in at once, stands for them
    assert_eq!(preedit(&last).as_deref(), Some("きしゃ"));
    let wait = std::time::Duration::from_millis(4);
    assert_eq!(preedit(&bridge.settle_live(wait)).as_deref(), Some("記者"));
    // nothing out: nothing to wait for
    assert!(bridge.settle_live(wait).is_empty());
    // an engine slower than the wait lately: no wait, its kana as before
    let (mut bridge, mock) = bridge_with_mock();
    mock.state
        .answers
        .borrow_mut()
        .insert("きしゃ".into(), vec!["記者".into()]);
    bridge.live_rtt_ms = 9.0;
    for c in "kisha".chars() {
        bridge.handle_char(c);
    }
    assert!(bridge.settle_live(wait).is_empty());
    assert_eq!(bridge.live_preedit(), "きしゃ");
}

#[test]
fn live_settle_skips_unpredictable_replies_and_recovers_when_they_stabilize() {
    let (mut bridge, mock) = bridge_with_mock();
    let budget = std::time::Duration::from_millis(4);
    let sample = |b: &mut EngineBridge, ms| {
        mock.answer_last(&["記者"]);
        mock.state.next.borrow_mut().as_mut().unwrap().round_trip_ms = ms;
        b.apply_async_result();
    };
    for c in "kisha".chars() {
        bridge.handle_char(c);
    }
    sample(&mut bridge, 2.0);
    bridge.handle_char('a');
    sample(&mut bridge, 9.0);
    assert!(bridge.live_rtt_ms < 4.0);
    bridge.handle_char('a');
    let waits = mock.state.waits.get();
    assert!(bridge.settle_live(budget).is_empty());
    assert_eq!(mock.state.waits.get(), waits);
    for _ in 0..10 {
        sample(&mut bridge, 2.0);
        bridge.handle_char('a');
    }
    let waits = mock.state.waits.get();
    bridge.settle_live(budget);
    assert_eq!(mock.state.waits.get(), waits + 1);
}

#[test]
fn mixed_enter_and_space_convert_the_reading_shown() {
    // the shipped model shows Nandinaha as Nandina + は; read again when
    // done it was Nand + いなは, and Enter committed Nand否は; Space froze
    // it as Nandinaは, which read Nand + いなは again
    let bridge = || {
        let (mut bridge, mock) = bridge_with_mock();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
        bridge.set_mixed(
            Some(std::sync::Arc::new(
                crate::mixed::MixedModel::load(&dir).unwrap(),
            )),
            &crate::config::default_symbol_map(),
            crate::mixed::Casing::default(),
        );
        bridge.cfg.live_conversion = true;
        for (reading, text) in [("Nandinaは", "Nandina葉"), ("Nandいなは", "Nand否は")] {
            mock.state
                .answers
                .borrow_mut()
                .insert(reading.into(), vec![text.into()]);
        }
        type_str(&mut bridge, "Nandinaha");
        assert_eq!(bridge.composing.preedit(), "Nandinaは");
        (bridge, mock)
    };
    let (mut b, _mock) = bridge();
    assert_eq!(commits(&b.handle_enter().actions), vec!["Nandina葉"]);
    let (mut b, mock) = bridge();
    b.handle_space();
    assert_eq!(b.composing.hiragana(), "Nandinaは");
    assert!(mock
        .dispatched_readings()
        .contains(&"Nandinaは".to_string()));
    assert_eq!(commits(&b.handle_enter().actions), vec!["Nandina葉"]);
}

#[test]
fn space_on_a_reading_too_short_to_convert_while_typing_opens_the_engines_list_at_once() {
    let lists = |actions: &[Action]| -> Vec<Vec<String>> {
        let list = |a: &Action| match a {
            Action::ShowCandidates { list, .. } => Some(list.clone()),
            _ => None,
        };
        actions.iter().filter_map(list).collect()
    };
    for answered in [true, false] {
        let (mut bridge, mock) = bridge_with_mock();
        bridge.cfg.live_min_chars = 3;
        let reading = if answered { "おき" } else { "おす" };
        mock.state
            .answers
            .borrow_mut()
            .insert(reading.into(), vec!["起き".into(), "置き".into()]);
        type_str(&mut bridge, "oki");
        assert!(mock.dispatched_readings().is_empty());
        let out = bridge.handle_space();
        let lists = lists(&out.actions);
        assert_eq!(lists.len(), 1);
        let top = if answered { "起き" } else { "おき" };
        assert_eq!(lists[0][0], top);
        assert_eq!(preedit(&out.actions).as_deref(), Some(top));
        assert_eq!(mock.dispatched_readings(), vec!["おき"]);
    }
}

#[test]
fn mixed_a_slip_shown_as_english_reads_again_when_deleted() {
    // the shipped model reads sp as an acronym; deleting the p leaves
    // the s typed, which reads as romaji again (frozen as SP, the
    // capitals kept it English)
    let (mut bridge, _mock) = bridge_with_mock();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
    bridge.set_mixed(
        Some(std::sync::Arc::new(
            crate::mixed::MixedModel::load(&dir).unwrap(),
        )),
        &crate::config::default_symbol_map(),
        crate::mixed::Casing::default(),
    );
    type_str(&mut bridge, "nanidemosp");
    assert_eq!(bridge.composing.preedit(), "なにでもSP");
    bridge.handle_backspace();
    assert_eq!(bridge.composing.preedit(), "なにでもs");
    type_str(&mut bridge, "u");
    assert_eq!(bridge.composing.preedit(), "なにでもす");
}

#[test]
fn mixed_space_after_a_lone_i_waits_for_the_next_word() {
    let (mut bridge, _mock) = mixed_bridge();
    bridge.set_app_context(Some("Hello."));
    type_str(&mut bridge, "i");
    bridge.handle_space();
    assert!(!bridge.is_converting());
    type_str(&mut bridge, "hello");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["I hello"]);
    // Space again converts い
    type_str(&mut bridge, "i");
    bridge.handle_space();
    bridge.handle_space();
    assert!(bridge.is_converting());
}

#[test]
fn space_after_i_alone_lists_the_words_of_the_kana_unless_english_goes_before() {
    for before in ["", "今日は", "終わり。"] {
        let (mut bridge, _mock) = mixed_bridge();
        bridge.set_app_context(Some(before));
        type_str(&mut bridge, "i");
        bridge.handle_space();
        assert!(bridge.is_converting(), "{before}");
    }
}

#[test]
fn period_after_a_digit_types_a_point() {
    let (mut bridge, _mock) = bridge_with_mock();
    type_str(&mut bridge, "3");
    let out = bridge.handle_punctuation("。");
    assert_eq!(preedit(&out.actions).as_deref(), Some("3."));
    type_str(&mut bridge, "desu");
    let out = bridge.handle_punctuation("。");
    assert_eq!(preedit(&out.actions).as_deref(), Some("3.です。"));

    let (mut bridge, _mock) = mixed_bridge();
    type_str(&mut bridge, "3");
    let out = bridge.handle_punctuation("。");
    assert_eq!(preedit(&out.actions).as_deref(), Some("3."));
}

#[test]
fn mixed_conversion_offers_the_reading_without_english() {
    let (mut bridge, mock) = mixed_bridge();
    type_str(&mut bridge, "hello");
    // the first Space types a space
    bridge.handle_space();
    bridge.handle_space();
    mock.answer_last(&["hello"]);
    bridge.apply_async_result();
    // with the English list in, the reading with every letter as romaji
    assert_eq!(mock.dispatched_readings().last().unwrap(), "へっぉ");
    mock.answer_last(&["減っぉ"]);
    let out = bridge.apply_async_result();
    let list = out
        .iter()
        .find_map(|a| match a {
            Action::ShowCandidates { list, .. } => Some(list.clone()),
            _ => None,
        })
        .unwrap();
    assert_eq!(list[0], "hello ");
    assert_eq!(list[1], "減っぉ");
    assert!(list.contains(&"hello".to_string()));
    // Space again goes on to it
    assert_eq!(
        preedit(&bridge.handle_space().actions).as_deref(),
        Some("減っぉ")
    );
}

#[test]
fn mixed_kana_forms_read_every_letter_as_romaji() {
    let (mut bridge, _mock) = mixed_bridge();
    type_str(&mut bridge, "hello");
    let out = bridge.handle_convert_to(Form::Hiragana);
    assert_eq!(preedit(&out.actions).as_deref(), Some("へっぉ"));
}

#[test]
fn mixed_symbols_show_per_span() {
    let (mut bridge, _mock) = mixed_bridge();
    type_str(&mut bridge, "example");
    bridge.handle_punctuation("。");
    type_str(&mut bridge, "com");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["example.com"]);
    type_str(&mut bridge, "desu");
    bridge.handle_punctuation("。");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["です。"]);
}

#[test]
fn mixed_input_types_the_symbols_in_the_width_chosen() {
    let model = std::sync::Arc::new(crate::mixed::tests::model());
    for (full, paren, question) in [(false, "(", "?"), (true, "（", "？")] {
        let symbols = crate::config::symbols_in_width(&crate::config::default_symbol_map(), full);
        let (mut bridge, _mock) = bridge_with_mock();
        bridge.set_mixed(
            Some(model.clone()),
            &symbols,
            crate::mixed::Casing::default(),
        );
        // what the frontends hand over for the keys: the table's symbol
        let typed = |c: char| crate::config::typed_symbol(c, false, &symbols);
        type_str(&mut bridge, "desu");
        bridge.handle_punctuation(&typed('('));
        type_str(&mut bridge, "ka");
        bridge.handle_punctuation(&typed('?'));
        bridge.handle_punctuation(&typed('.'));
        assert_eq!(
            commits(&bridge.handle_enter().actions),
            vec![format!("です{paren}か{question}。")]
        );
    }
}

#[test]
fn punctuation_after_an_english_sentence_is_english() {
    let (mut bridge, _mock) = bridge_with_mock();
    // typed with Shift: it goes on with the English
    bridge.handle_shifted_alpha('T');
    type_str(&mut bridge, "his");
    bridge.handle_space();
    type_str(&mut bridge, "works");
    let out = bridge.handle_punctuation("！");
    assert_eq!(preedit(&out.actions).as_deref(), Some("This works!"));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["This works!"]);
    // after English committed: committed as typed
    bridge.set_app_context(Some("This is a pen"));
    let out = bridge.handle_punctuation("。");
    assert_eq!(commits(&out.actions), vec!["."]);
    // English inside Japanese: Japanese punctuation
    bridge.set_app_context(Some("これはGoogle"));
    let out = bridge.handle_punctuation("。");
    assert_eq!(preedit(&out.actions).as_deref(), Some("。"));
}

#[test]
fn mixed_punctuation_follows_the_sentence() {
    let (mut bridge, mock) = mixed_bridge();
    type_str(&mut bridge, "hello");
    bridge.handle_punctuation("、");
    // Space after English punctuation types a space, as after a word
    let out = bridge.handle_space();
    assert_eq!(preedit(&out.actions).as_deref(), Some("hello, "));
    type_str(&mut bridge, "google");
    bridge.handle_punctuation("。");
    assert_eq!(
        commits(&bridge.handle_enter().actions),
        vec!["Hello, google."]
    );
    // a candidate that turned it into 。 is a misconversion
    type_str(&mut bridge, "korehagoogle");
    bridge.handle_punctuation("。");
    mock.set_result("これはgoogle。", &["これはgoogle。"]);
    bridge.apply_async_result();
    assert_eq!(
        commits(&bridge.handle_enter().actions),
        vec!["これはgoogle。"]
    );
    assert!(crate::mixed::keeps_latin("hello, world.", "hello, world."));
    assert!(!crate::mixed::keeps_latin(
        "hello, world.",
        "hello、world。"
    ));
}

#[test]
fn left_on_a_live_conversion_ending_in_english_types_no_space() {
    let (mut bridge, mock) = mixed_bridge();
    type_str(&mut bridge, "kyouhagoogle");
    mock.set_result("きょうはgoogle", &["今日はgoogle", "きょうはgoogle"]);
    bridge.apply_async_result();
    let out = bridge.handle_move_cursor(-1);
    assert!(out.consumed);
    // the conversion's segments to edit, no space after the English (as
    // Space there types)
    assert!(bridge.is_converting(), "{:?}", out.actions);
    assert!(
        !out.actions
            .iter()
            .any(|a| matches!(a, Action::UpdatePreedit { text } if text.ends_with(' '))),
        "{:?}",
        out.actions
    );
}

#[test]
fn mixed_candidates_keep_the_english_as_typed() {
    let (mut bridge, mock) = mixed_bridge();
    type_str(&mut bridge, "googlede");
    mock.set_result("googleで", &["Googleで", "goggleで", "googleで"]);
    bridge.apply_async_result();
    let (list, selected) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!((list[0].as_str(), selected), ("googleで", 0));
    assert!(!list.contains(&"goggleで".to_string()), "{list:?}");
    assert_eq!(list.iter().filter(|c| *c == "Googleで").count(), 1);
}

#[test]
fn char_enters_composing_with_raw_preedit() {
    let (mut bridge, _mock) = bridge_with_mock();
    let outcome = bridge.handle_char('k');
    assert!(outcome.consumed);
    assert_eq!(
        outcome.actions,
        vec![Action::UpdatePreedit { text: "k".into() }]
    );
    assert!(bridge.is_active());
}

#[test]
fn completed_kana_dispatches_convert() {
    let (mut bridge, mock) = bridge_with_mock();
    // 3+ char reading required: dispatch_live skips OOD short partials
    // (see MIN_DISPATCH_CHARS). The guard only fires when hira chars < 3,
    // so we type 3 chars to verify dispatch in the normal case.
    type_str(&mut bridge, "kasa");
    // type "ka"->"か" (1 char, no dispatch), "sa"->"かさ" (2 chars, no
    // dispatch) — actually we need 3 chars, so type one more:
    type_str(&mut bridge, "no");
    assert_eq!(
        mock.dispatched_readings().last(),
        Some(&"かさの".to_string())
    );
}

#[test]
fn a_pending_consonant_reuses_the_outstanding_conversion() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kyouhak");
    let readings = mock.dispatched_readings();
    assert_eq!(readings.iter().filter(|r| *r == "きょうは").count(), 1);
    mock.answer_last(&["今日は"]);
    bridge.apply_async_result();
    assert_eq!(bridge.comp.list_reading, "きょうは");
    type_str(&mut bridge, "a");
    assert_eq!(mock.dispatched_readings().last().unwrap(), "きょうはか");
}

#[test]
fn a_different_context_or_a_superseded_request_needs_a_new_conversion() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kyouha");
    let n = mock.dispatched_readings().len();
    bridge.set_app_context(Some("さて、"));
    bridge.dispatch_live();
    assert_eq!(mock.dispatched_readings().len(), n + 1);
    bridge.next_req_id();
    bridge.dispatch_live();
    assert_eq!(mock.dispatched_readings().len(), n + 2);
    bridge.unanswered = true;
    bridge.dispatch_live();
    assert_eq!(mock.dispatched_readings().len(), n + 3);
}

#[test]
fn short_reading_skips_dispatch() {
    // Regression test for the dispatch guard: 1- and 2-char readings
    // must NOT trigger a daemon dispatch — they are OOD on the
    // sentence-trained CTC-NAT and produce nonsense flicker. The
    // preedit still shows raw hira; conversion fires once the reading
    // grows past MIN_DISPATCH_CHARS.
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "ka");
    assert!(mock.dispatched_readings().is_empty(), "1-char skipped");
    type_str(&mut bridge, "sa");
    assert!(mock.dispatched_readings().is_empty(), "2-char skipped");
    type_str(&mut bridge, "no");
    // Now ≥3 chars → dispatch.
    assert_eq!(
        mock.dispatched_readings().last(),
        Some(&"かさの".to_string())
    );
}

#[test]
fn space_forces_dispatch_for_short_reading() {
    // Live typing still skips 1-char readings, but explicit Space must
    // ask the daemon so dictionary/model fallback can return more than
    // the provisional single candidate.
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "ka");
    assert!(mock.dispatched_readings().is_empty(), "live skip remains");

    let outcome = bridge.handle_space();
    assert!(outcome.consumed);
    assert_eq!(mock.dispatched_readings().last(), Some(&"か".to_string()));
    assert_eq!(
        outcome.actions,
        vec![
            Action::UpdatePreedit { text: "か".into() },
            Action::ShowCandidates {
                list: vec!["か".into()],
                selected: 0,
            },
        ]
    );
}

#[test]
fn space_flushes_pending_n_before_dispatch() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "shin");
    assert!(mock.dispatched_readings().is_empty());

    let outcome = bridge.handle_space();
    assert!(outcome.consumed);
    assert_eq!(mock.dispatched_readings().last(), Some(&"しん".to_string()));
    assert_eq!(
        outcome.actions,
        vec![
            Action::UpdatePreedit {
                text: "しん".into()
            },
            Action::ShowCandidates {
                list: vec!["しん".into()],
                selected: 0,
            },
        ]
    );
}

#[test]
fn async_result_swaps_preedit_to_kanji() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "ka");
    mock.set_result("か", &["可", "蚊"]);
    let actions = bridge.apply_async_result();
    assert_eq!(actions, vec![Action::UpdatePreedit { text: "可".into() }]);
}

#[test]
fn a_typed_number_stays_as_typed_when_the_model_merges_its_digits() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "19911225");
    mock.set_result("19911225", &["199125", "1991125"]);
    let actions = bridge.apply_async_result();
    assert_eq!(
        actions,
        vec![Action::UpdatePreedit {
            text: "19911225".into()
        }]
    );
    let outcome = bridge.handle_space();
    let Some(Action::ShowCandidates { list, .. }) = outcome.actions.last() else {
        panic!("no candidate window: {:?}", outcome.actions);
    };
    assert_eq!(list[0], "19911225");
    assert!(!list.iter().any(|c| c == "199125" || c == "1991125"));
}

#[test]
fn keys_that_do_nothing_while_typing_stay_out_of_the_app() {
    type Handler = fn(&mut EngineBridge) -> KeyOutcome;
    let keys: [(KeyKind, Handler); 4] = [
        (KeyKind::Up, EngineBridge::handle_up),
        (KeyKind::PageUp, EngineBridge::handle_page_up),
        (KeyKind::PageDown, EngineBridge::handle_page_down),
        (KeyKind::Convert, EngineBridge::handle_convert),
    ];
    for (kind, press) in keys {
        let (mut bridge, _mock) = bridge_with_mock();
        assert!(!bridge.would_consume(&kind));
        assert!(!press(&mut bridge).consumed);
        type_str(&mut bridge, "kasano");
        assert!(bridge.would_consume(&kind));
        assert!(press(&mut bridge).consumed);
        assert!(bridge.is_active());
    }
}

#[test]
fn the_convert_key_converts_and_types_no_space() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    let out = bridge.handle_convert();
    assert_eq!(preedit(&out.actions).as_deref(), Some("傘の"));
    assert!(bridge.is_converting());
    let out = bridge.handle_convert();
    assert_eq!(preedit(&out.actions).as_deref(), Some("笠の"));

    let (mut bridge, _mock) = mixed_bridge();
    type_str(&mut bridge, "hello");
    let out = bridge.handle_convert();
    assert!(out.consumed);
    assert!(bridge.is_converting());
    assert_eq!(
        commits(&bridge.handle_enter().actions),
        vec!["hello".to_string()]
    );
}

#[test]
fn space_opens_candidate_window_with_async_list() {
    let (mut bridge, mock) = bridge_with_mock();
    // ≥3 char reading so dispatch_live actually fires (otherwise the
    // MIN_DISPATCH_CHARS guard short-circuits and the mock daemon
    // never gets the reading).
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    let outcome = bridge.handle_space();
    assert!(outcome.consumed);
    assert_eq!(
        outcome.actions,
        vec![
            Action::UpdatePreedit {
                text: "傘の".into()
            },
            // The reading and its katakana are always offered last.
            Action::ShowCandidates {
                list: vec![
                    "傘の".into(),
                    "笠の".into(),
                    "かさの".into(),
                    "カサノ".into()
                ],
                selected: 0,
            },
        ]
    );
}

#[test]
fn space_before_result_shows_provisional_then_async_swaps() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "ka");
    // No result applied yet: Space opens a provisional 1-item window.
    let outcome = bridge.handle_space();
    assert_eq!(
        outcome.actions,
        vec![
            Action::UpdatePreedit { text: "か".into() },
            Action::ShowCandidates {
                list: vec!["か".into()],
                selected: 0,
            },
        ]
    );
    // The async result then swaps in the real candidate list.
    mock.set_result("か", &["可", "蚊"]);
    let actions = bridge.apply_async_result();
    assert_eq!(
        actions,
        vec![
            Action::UpdatePreedit { text: "可".into() },
            Action::ShowCandidates {
                list: vec!["可".into(), "蚊".into(), "か".into(), "カ".into()],
                selected: 0,
            },
        ]
    );
}

#[test]
fn wrong_hiragana_candidate_is_replaced_by_the_reading() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "moji");
    mock.set_result("もじ", &["文字", "もし"]);
    bridge.apply_async_result();
    let outcome = bridge.handle_space();
    assert_eq!(
        outcome.actions[1],
        Action::ShowCandidates {
            list: vec!["文字".into(), "もじ".into(), "モジ".into()],
            selected: 0,
        }
    );
}

fn converted_kasano() -> (EngineBridge, MockClient) {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    (bridge, mock)
}

#[test]
fn enter_keeps_the_unconverted_completed_tail() {
    let (mut bridge, _) = converted_kasano();
    type_str(&mut bridge, "ame");
    assert_eq!(
        bridge.handle_enter().actions,
        vec![Action::Commit {
            text: "傘のあめ".into()
        }]
    );
}

#[test]
fn backspace_deletes_the_last_char_shown_and_keeps_the_rest() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "toukyouniiku");
    mock.set_result("とうきょうにいく", &["東京に行く", "東京二行く"]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "東京に行く");
    assert_eq!(
        preedit(&bridge.handle_backspace().actions).unwrap(),
        "東京に行"
    );
    // the shorter reading is converted for its list
    assert_eq!(mock.dispatched_readings().last().unwrap(), "とうきょうにい");
    // its conversion does not change what is shown, and lists it first
    mock.set_result("とうきょうにい", &["東京に胃", "東京二位"]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "東京に行");
    // 行 goes with its い, に with its に
    assert_eq!(
        preedit(&bridge.handle_backspace().actions).unwrap(),
        "東京に"
    );
    assert_eq!(preedit(&bridge.handle_backspace().actions).unwrap(), "東京");
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[0], "東京");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["東京"]);
}

#[test]
fn backspace_deletes_a_kanji_with_all_its_reading() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "toukyou");
    let (req_id, _, reading) = mock.state.dispatched.borrow().last().cloned().unwrap();
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id,
        reading,
        candidates: vec!["東京".into()],
        // the engine's positions: 東 at と, 京 at き
        reading_pos: vec![vec![0, 2]],
        ..Default::default()
    });
    bridge.apply_async_result();
    // 京 takes きょう
    assert_eq!(preedit(&bridge.handle_backspace().actions).unwrap(), "東");
    assert_eq!(bridge.composing.hiragana(), "とう");
    // and the last char goes with the composition
    let out = bridge.handle_backspace();
    assert!(
        out.actions.contains(&Action::EndComposition),
        "{:?}",
        out.actions
    );
    assert!(!bridge.is_active());
    // without the engine's positions a kanji run is placed as one: the
    // lexicon's readings of its chars split it
    let table = "東\tとう\t10.0\tnoun\n京\tきょう\t10.0\tnoun\n今日\tきょう\t8.0\tnoun\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-split-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let lexicon = crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    };
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_lexicon(&lexicon);
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "toukyouno");
    mock.set_result("とうきょうの", &["東京の"]);
    bridge.apply_async_result();
    assert_eq!(preedit(&bridge.handle_backspace().actions).unwrap(), "東京");
    assert_eq!(preedit(&bridge.handle_backspace().actions).unwrap(), "東");
    // one its chars do not split (今日, read きょう whole): a kana of
    // the reading goes, not both chars
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_lexicon(&lexicon);
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "kyouha");
    mock.set_result("きょうは", &["今日は"]);
    bridge.apply_async_result();
    assert_eq!(preedit(&bridge.handle_backspace().actions).unwrap(), "今日");
    bridge.handle_backspace();
    assert_eq!(bridge.composing.hiragana(), "きょ");
    assert!(bridge.is_active());
    let _ = std::fs::remove_file(&path);
}

/// Backspace leaving a reading too short for live typing to convert (東 of
/// 東京, とう): Space converts it, and the list is the engine's with what
/// was left first, not that char alone, and its segments can be edited.
#[test]
fn space_converts_what_backspace_left_of_a_reading_too_short_to_convert_live() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "toukyou");
    let (req_id, _, reading) = mock.state.dispatched.borrow().last().cloned().unwrap();
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id,
        reading,
        candidates: vec!["東京".into()],
        reading_pos: vec![vec![0, 2]],
        ..Default::default()
    });
    bridge.apply_async_result();
    assert_eq!(preedit(&bridge.handle_backspace().actions).unwrap(), "東");
    // two kana: not converted while typing
    assert_eq!(mock.dispatched_readings().last().unwrap(), "とうきょう");
    bridge.handle_space();
    assert_eq!(mock.dispatched_readings().last().unwrap(), "とう");
    mock.set_result("とう", &["党", "東", "塔"]);
    let (list, _) = shown(&bridge.apply_async_result()).unwrap();
    assert_eq!(list[0], "東");
    assert!(list.iter().any(|c| c == "党") && list.iter().any(|c| c == "塔"));
    assert!(bridge.ensure_segmented());
}

/// 東京 typed, Backspace leaving 東 (とう): the setup of the tests below.
fn backspaced_to_tou() -> (EngineBridge, MockClient) {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "toukyou");
    let (req_id, _, reading) = mock.state.dispatched.borrow().last().cloned().unwrap();
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id,
        reading,
        candidates: vec!["東京".into()],
        reading_pos: vec![vec![0, 2]],
        ..Default::default()
    });
    bridge.apply_async_result();
    assert_eq!(preedit(&bridge.handle_backspace().actions).unwrap(), "東");
    (bridge, mock)
}

/// A conversion that came in and was dropped (an F6–F10 form was shown)
/// is no longer on its way: Space asks for it again instead of opening
/// what the preview shows alone. One still on its way is not asked for
/// twice.
#[test]
fn space_asks_again_for_a_conversion_dropped_on_its_way_only() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "toukyouni");
    mock.set_result("とうきょうに", &["東京に"]);
    bridge.apply_async_result();
    assert_eq!(preedit(&bridge.handle_backspace().actions).unwrap(), "東京");
    assert_eq!(mock.dispatched_readings().last().unwrap(), "とうきょう");
    bridge.handle_convert_to(Form::Katakana);
    mock.set_result("とうきょう", &["東京", "東教"]);
    assert!(bridge.apply_async_result().is_empty());
    let n = mock.dispatched_readings().len();
    bridge.handle_space();
    assert_eq!(mock.dispatched_readings().len(), n + 1);
    mock.set_result("とうきょう", &["東京", "東教"]);
    let (list, _) = shown(&bridge.apply_async_result()).unwrap();
    assert!(list.contains(&"東教".to_string()));
    // Space before the first conversion came: it is on its way
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kisha");
    let n = mock.dispatched_readings().len();
    bridge.handle_space();
    assert_eq!(mock.dispatched_readings().len(), n);
    mock.set_result("きしゃ", &["記者", "汽車"]);
    let (list, _) = shown(&bridge.apply_async_result()).unwrap();
    assert_eq!(list[..2], ["記者", "汽車"]);
}

/// The list typing had is of another reading (the longer one Backspace
/// took from): an F6–F10 form of what is left has no list of its reading,
/// and its segments are not cut from that one (← converted とうきょう).
#[test]
fn a_form_of_what_backspace_left_takes_no_list_of_another_reading() {
    let (mut bridge, mock) = backspaced_to_tou();
    let n = mock.dispatched_readings().len();
    let out = bridge.handle_convert_to(Form::HalfAlnum);
    assert_eq!(preedit(&out.actions).as_deref(), Some("tou"));
    bridge.handle_move_cursor(-1);
    assert_eq!(mock.dispatched_readings().len(), n);
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["tou"]);
}

/// Back from the list to typing, Enter commits what the preedit shows: a
/// reading too short to convert while typing shows its kana, unless it is
/// what Backspace left of a conversion (東), which stays shown.
#[test]
fn enter_back_from_the_list_of_a_short_reading_commits_what_is_shown() {
    let (mut bridge, mock) = backspaced_to_tou();
    bridge.handle_space();
    mock.set_result("とう", &["党", "東", "塔"]);
    bridge.apply_async_result();
    let out = bridge.handle_backspace();
    assert_eq!(preedit(&out.actions).as_deref(), Some("東"));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["東"]);
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "tou");
    bridge.handle_space();
    mock.set_result("とう", &["党", "東", "塔"]);
    bridge.apply_async_result();
    let out = bridge.handle_backspace();
    assert_eq!(preedit(&out.actions).as_deref(), Some("とう"));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["とう"]);
}

/// The predictions Tab opened stay open when the conversion of the reading
/// comes in after it.
#[test]
fn a_conversion_coming_in_late_leaves_the_predictions_open() {
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-predict-late-{}.jsonl",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    bridge.set_predictor(Some(crate::predict::Predictor::at(path.clone())));
    type_str(&mut bridge, "kasanoshita");
    mock.set_result("かさのした", &["傘の下"]);
    bridge.apply_async_result();
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["傘の下"]);
    type_str(&mut bridge, "kasano");
    let out = bridge.handle_down();
    assert_eq!(preedit(&out.actions).as_deref(), Some("傘の下"));
    mock.set_result("かさの", &["傘の"]);
    bridge.apply_async_result();
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["傘の下"]);
    let _ = std::fs::remove_file(&path);
}

/// A segment's conversion coming in after Backspace left segment editing
/// is no conversion of what is typed (きしゃ of 記者の記者's last segment,
/// converted after 記者の, read as the start of きしゃのきしゃ).
#[test]
fn a_segment_s_conversion_coming_in_after_editing_ended_is_dropped() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "kishanokisha");
    mock.set_result("きしゃのきしゃ", &["記者の記者"]);
    bridge.apply_async_result();
    // ← on the conversion shown: its last segment, asked for
    bridge.handle_move_cursor(-1);
    assert_eq!(mock.dispatched_readings().last().unwrap(), "きしゃ");
    bridge.handle_backspace();
    assert_eq!(bridge.live_preedit(), "記者の記者");
    mock.set_result("きしゃ", &["汽車"]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "記者の記者");
}

/// No suggestions while the reading typed so far is not the one converted
/// once typing is done (げんだいぶんめいおk, read げんだいぶんめいOK): one
/// clicked opened that reading's list and took its candidate at the same
/// place.
#[test]
fn no_suggestions_of_a_reading_that_reads_otherwise_when_done() {
    let (mut bridge, mock) = bridge_with_mock();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
    bridge.set_mixed(
        Some(std::sync::Arc::new(
            crate::mixed::MixedModel::load(&dir).unwrap(),
        )),
        &crate::config::default_symbol_map(),
        crate::mixed::Casing::default(),
    );
    bridge.cfg.live_conversion = false;
    type_str(&mut bridge, "genndaibunnmeiok");
    mock.set_result("げんだいぶんめいお", &["現代文明お"]);
    bridge.apply_async_result();
    assert!(bridge.suggestions().is_empty());
    bridge.handle_escape();
    bridge.handle_escape();
    type_str(&mut bridge, "genndaibunnmei");
    mock.set_result("げんだいぶんめい", &["現代文明"]);
    bridge.apply_async_result();
    assert_eq!(bridge.suggestions()[0], "現代文明");
}

/// The engine's positions inside a kanji run are where its tokens came
/// out, not where their readings start (社 of 会社 at the ゃ of かいしゃ):
/// the lexicon's readings of the chars place them, so Backspace takes
/// 社 with しゃ and what is shown is what is held (会 shown with かいし
/// held gave 開始ア for an `a` typed after, on the phone).
#[test]
fn backspace_takes_a_kanji_s_whole_reading_where_the_engine_put_it_late() {
    let table = "会\tかい\t10.0\tnoun\n社\tしゃ\t10.0\tnoun\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-late-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "kaisha");
    let (req_id, _, reading) = mock.state.dispatched.borrow().last().cloned().unwrap();
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id,
        reading,
        candidates: vec!["会社".into()],
        reading_pos: vec![vec![0, 3]],
        ..Default::default()
    });
    bridge.apply_async_result();
    assert_eq!(preedit(&bridge.handle_backspace().actions).unwrap(), "会");
    assert_eq!(bridge.composing.hiragana(), "かい");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_broken_first_candidate_gives_way_to_a_close_one_the_lexicon_knows_far_better() {
    let table = "家事\tかじ\t5.0\tnoun\n家\tか\t9.0\tnoun\n事\tじ\t9.0\tnoun\nカ\tか\t20.0\tnoun\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-broken-first-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let lex = crate::lexicon::Lexicon::open(&path).unwrap();
    let ordered = |scores: [f32; 2]| {
        let mut r = EngineResult {
            reading: "かじ".into(),
            candidates: vec!["カ事".into(), "家事".into()],
            scores: scores.to_vec(),
            ..Default::default()
        };
        super::ranking::order_candidates(Some(&lex), &mut r);
        r.candidates
    };
    assert_eq!(ordered([-1.3, -2.3])[0], "家事");
    assert_eq!(ordered([-0.1, -2.3])[0], "カ事");
    let mut r = EngineResult {
        reading: "かじ".into(),
        candidates: vec!["カ事".into(), "家事".into()],
        scores: vec![-1.3, -2.3],
        ..Default::default()
    };
    super::ranking::order_candidates_with(
        Some(&lex),
        &mut r,
        super::ranking::Order::Whole,
        super::ranking::Mend::Never,
    );
    assert_eq!(r.candidates[0], "カ事");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_number_typed_with_the_ime_off_is_read_before_what_it_counts() {
    let context = |keys: &str, app: Option<&str>| {
        let (mut bridge, _mock) = bridge_with_mock();
        for c in keys.chars() {
            bridge.typed_while_off((c != '\n').then_some(c));
        }
        bridge.switched();
        bridge.set_app_context(app);
        bridge.context().to_string()
    };
    assert_eq!(context("3", Some("")), "3");
    assert_eq!(context("3", None), "3");
    assert_eq!(context("git 12", Some("")), "12");
    assert_eq!(context("35\u{8}", Some("")), "3");
    assert_eq!(context("3", Some("基板が")), "基板が");
    for none in ["", "v3", "3 ", "3\n", "12345", "ab", "3\u{8}"] {
        assert_eq!(context(none, Some("")), "", "{none:?}");
    }

    let (mut bridge, _mock) = bridge_with_mock();
    bridge.typed_while_off(Some('3'));
    bridge.forget_context();
    bridge.set_app_context(Some(""));
    assert_eq!(bridge.context(), "");

    bridge.typed_while_off(Some('3'));
    bridge.set_private_field(true);
    bridge.set_app_context(Some(""));
    assert_eq!(bridge.context(), "");
    bridge.set_private_field(false);
    bridge.set_app_context(Some(""));
    assert_eq!(bridge.context(), "");
}

#[test]
fn a_verb_and_its_ending_go_before_a_noun_that_costs_as_much() {
    use super::ranking::{order_candidates_with, Mend, Order};
    let lex = crate::lexicon::Lexicon::from_table(
        "関わる\tかかわる\t8.0\tverb\n子\tね\t9.0\tnoun\nね\tね\t3.0\tpart\n\
         この\tこの\t3.0\tadnom\n旨\tむね\t5.0\tnoun\n好む\tこのむ\t12.0\tverb\n\
         ドル\tどる\t6.0\tnoun\n化\tか\t3.0\tsuff\n取る\tどる\t14.0\tverb\nか\tか\t3.0\tpart\n\
         引く\tひく\t7.0\tverb\n低\tひく\t14.0\tadj\n下\tか\t9.0\tnoun\n\
         伝票\tでんぴょう\t9.0\tnoun\n屋根\tやね\t8.0\tnoun\nやね\tやね\t9.2\taux\n\
         瓦屋根\tかわらやね\t9.0\tnoun\n瓦\tかわら\t9.0\tnoun\n\
         対応\tたいおう\t7.0\tnoun\n歯科\tしか\t8.0\tnoun\nしか\tしか\t7.5\tpart\n\
         小児歯科\tしょうにしか\t9.0\tnoun\n小児\tしょうに\t9.0\tnoun\n\
         研究家\tけんきゅうか\t11.0\tnoun\nな\tな\t5.0\taux\n\
         研究\tけんきゅう\t7.0\tnoun\nかな\tかな\t7.0\tpart\n\
         未得\tみとく\t16.0\tnoun\n見\tみ\t9.0\tverb\nとく\tとく\t7.0\taux\nから\tから\t4.0\tpart\n\
         消毒\tしょうどく\t9.0\tnoun\n消ん\tしょうん\t16.0\tverb\n\
         エランドク\tえらんどく\t16.0\tnoun\n選ん\tえらん\t9.0\tverb\nどく\tどく\t7.0\taux\n\
         始め\tはじめ\t9.0\tverb\n創\tはじめ\t14.0\tpropn\n店\tてん\t9.0\tnoun\n\
         の\tの\t3.0\tpart\nてん\tてん\t6.0\taux\n支店\tしてん\t8.0\tnoun\n氏\tし\t9.0\tsuff\n",
    );
    for (reading, top, other, first) in [
        ("かかわるね", "関わる子", "関わるね", "関わるね"),
        ("かかわるね。", "関わる子。", "関わるね。", "関わるね。"),
        ("このむね", "この旨", "好むね", "この旨"),
        ("どるか", "ドル化", "取るか", "ドル化"),
        ("ひくか", "低下", "引くか", "引くか"),
        ("ひくか？", "低下？", "引くか？", "引くか？"),
        ("でんぴょうやね", "伝票屋根", "伝票やね", "伝票やね"),
        ("かわらやね", "瓦屋根", "瓦やね", "瓦屋根"),
        ("たいおうしか", "対応歯科", "対応しか", "対応しか"),
        ("しょうにしか", "小児歯科", "小児しか", "小児歯科"),
        ("けんきゅうかな", "研究家な", "研究かな", "研究かな"),
        ("みとく", "未得", "見とく", "見とく"),
        ("みとくから", "未得から", "見とくから", "見とくから"),
        ("えらんどく", "エランドク", "選んどく", "選んどく"),
        ("はじめてんの？", "創店の？", "始めてんの？", "始めてんの？"),
        ("してんの", "支店の", "氏てんの", "支店の"),
    ] {
        for order in [Order::Quick, Order::Whole] {
            for (mend, first) in [(Mend::AsTyped, first), (Mend::Never, top)] {
                let mut r = EngineResult {
                    reading: reading.into(),
                    candidates: vec![top.into(), other.into()],
                    scores: vec![-0.5, -5.0],
                    ..Default::default()
                };
                order_candidates_with(Some(&lex), &mut r, order, mend);
                assert_eq!(r.candidates[0], first, "{reading} {order:?} {mend:?}");
            }
        }
    }
}

#[test]
fn a_casual_ending_goes_before_a_word_that_costs_as_much() {
    use super::ranking::{order_candidates_with, Mend, Order};
    let lex = crate::lexicon::Lexicon::from_table(
        "条件\tじょうけん\t9.0\tnoun\n出し\tだし\t11.0\tnoun\nだし\tだし\t6.0\taux\n\
         声\tこえ\t8.0\tnoun\n声出し\tこえだし\t12.0\tnoun\n\
         学ぶ\tまなぶ\t9.0\tverb\n旅\tたび\t8.0\tnoun\nたび\tたび\t8.5\tnoun\n\
         守る\tまもる\t9.0\tverb\n門\tもん\t10.0\tnoun\nもん\tもん\t9.5\tpart\n\
         語る\tかたる\t9.0\tverb\n子\tし\t9.0\tnoun\nし\tし\t4.0\tpart\n\
         検討\tけんとう\t8.0\tnoun\nさえ\tさえ\t6.0\tpart\n\
         マナー\tまなー\t9.0\tnoun\n\
         新しい\tあたらしい\t8.0\tadj\n年\tねん\t8.0\tsuff\nねん\tねん\t15.0\tpart\n\
         南大門\tなんだいもん\t12.0\tpropn\n何\tなん\t6.0\tpron\nだい\tだい\t4.0\taux\n",
    );
    for (reading, top, other, first) in [
        ("じょうけんだし", "条件出し", "条件だし", "条件だし"),
        ("こえだし", "声出し", "声だし", "声出し"),
        ("まなぶたび", "学ぶ旅", "学ぶたび", "学ぶたび"),
        ("まもるもん", "守る門", "守るもん", "守るもん"),
        ("かたるし", "語る子", "語るし", "語るし"),
        ("なんだいもん", "南大門", "何だいもん", "南大門"),
        ("まなーだし", "マナー出し", "マナーだし", "マナーだし"),
        ("あたらしいねん", "新しい年", "新しいねん", "新しいねん"),
    ] {
        for order in [Order::Quick, Order::Whole] {
            let mut r = EngineResult {
                reading: reading.into(),
                candidates: vec![top.into(), other.into()],
                scores: vec![-0.5, -4.5],
                ..Default::default()
            };
            order_candidates_with(Some(&lex), &mut r, order, Mend::AsTyped);
            assert_eq!(r.candidates[0], first, "{reading} {order:?}");
        }
    }
}

#[test]
fn a_casual_negative_goes_before_a_noun_that_costs_as_much() {
    use super::ranking::{order_candidates_with, Mend, Order};
    let lex = crate::lexicon::Lexicon::from_table(
        "渡せん\tわたせん\t17.0\tverb\n渡船\tわたせん\t18.0\tnoun\nから\tから\t4.0\tpart\n\
         に\tに\t3.0\tpart\n並ん\tならん\t10.9\tverbda\nならん\tならん\t11.0\tverb\n\
         イラン\tいらん\t11.8\tpropn\nいらん\tいらん\t14.4\tverb\nの\tの\t3.0\tpart\n\
         視点\tしてん\t9.0\tnoun\nし\tし\t4.0\tverb\nてん\tてん\t9.0\tverb\n\
         期間\tきかん\t9.0\tnoun\n聞かん\tきかん\t14.4\tverb\n\
         民\tみん\t11.0\tnoun\n見ん\tみん\t11.5\tverb\n\
         込めん\tこめん\t16.0\tverb\nコメント\tこめんと\t8.0\tnoun\n\
         塗らん\tぬらん\t17.0\tverb\nわたせん\tわたせん\t13.0\tverb\n要らん\tいらん\t16.0\tverb\n\
         研鑽\tけんさん\t14.0\tnoun\n研\tけん\t11.0\tnoun\nさん\tさん\t5.0\tverb\n",
    );
    for (reading, top, other, first) in [
        ("わたせんから", "渡船から", "渡せんから", "渡せんから"),
        ("わたせん。", "渡船。", "渡せん。", "渡せん。"),
        ("にならん", "に並ん", "にならん", "にならん"),
        ("いらん", "イラン", "いらん", "いらん"),
        ("いらんの", "イランの", "いらんの", "イランの"),
        ("してん", "視点", "してん", "視点"),
        ("きかん", "期間", "聞かん", "期間"),
        ("みん", "民", "見ん", "見ん"),
        ("けんさん", "研鑽", "研さん", "研鑽"),
        ("こめん", "コメン", "込めん", "コメン"),
        ("ぬらん", "ヌラン", "塗らん", "塗らん"),
    ] {
        for order in [Order::Quick, Order::Whole] {
            let mut r = EngineResult {
                reading: reading.into(),
                candidates: vec![top.into(), other.into()],
                scores: vec![-0.5, -5.0],
                ..Default::default()
            };
            order_candidates_with(Some(&lex), &mut r, order, Mend::AsTyped);
            assert_eq!(r.candidates[0], first, "{reading} {order:?}");
        }
    }
    for (reading, list, scores, first) in [
        (
            "わたせんから",
            ["渡船から", "わたせんから", "渡せんから"],
            [-0.2, -4.3, -4.9],
            "渡せんから",
        ),
        (
            "いらん",
            ["イラン", "いらん", "要らん"],
            [-0.2, -2.5, -4.0],
            "いらん",
        ),
    ] {
        for order in [Order::Quick, Order::Whole] {
            let mut r = EngineResult {
                reading: reading.into(),
                candidates: list.map(String::from).to_vec(),
                scores: scores.to_vec(),
                ..Default::default()
            };
            order_candidates_with(Some(&lex), &mut r, order, Mend::AsTyped);
            assert_eq!(r.candidates[0], first, "{reading} {order:?}");
        }
    }
}

#[test]
fn an_adjective_and_its_ending_go_before_a_noun_that_costs_more() {
    use super::ranking::{order_candidates_with, Mend, Order};
    let lex = crate::lexicon::Lexicon::from_table(
        "高い\tたかい\t7.0\tadj\n高石\tたかいし\t14.8\tpropn\nし\tし\t3.4\tpart\n\
         濃い\tこい\t10.5\tadj\n小石\tこいし\t13.9\tnoun\n\
         赤い\tあかい\t9.0\tadj\n子\tね\t12.0\tnoun\nね\tね\t4.0\tpart\n\
         恋\tこい\t11.0\tnoun\nと\tと\t3.0\tpart\n\
         多\tおお\t9.0\tadj\n大杉\tおおすぎ\t14.9\tpropn\nすぎ\tすぎ\t4.0\tsuff\n\
         上\tうえ\t9.0\tnoun\n上杉\tうえすぎ\t10.0\tpropn\n",
    );
    for (reading, top, other, first) in [
        ("たかいし", "高石", "高いし", "高いし"),
        ("たかいし。", "高石。", "高いし。", "高いし。"),
        ("こいし", "小石", "濃いし", "小石"),
        ("あかいね", "赤い子", "赤いね", "赤いね"),
        ("こいと", "恋と", "濃いと", "恋と"),
        ("おおすぎ", "大杉", "多すぎ", "多すぎ"),
        ("うえすぎ", "上杉", "上すぎ", "上杉"),
    ] {
        for order in [Order::Quick, Order::Whole] {
            let mut r = EngineResult {
                reading: reading.into(),
                candidates: vec![top.into(), other.into()],
                scores: vec![-0.5, -4.0],
                ..Default::default()
            };
            order_candidates_with(Some(&lex), &mut r, order, Mend::AsTyped);
            assert_eq!(r.candidates[0], first, "{reading} {order:?}");
        }
    }
}

#[test]
fn katakana_the_lexicon_finds_needless_gives_way_to_kanji() {
    use super::ranking::{order_candidates_with, Mend, Order};
    let lex = crate::lexicon::Lexicon::from_table(
        "出る\tでる\t6.0\tverb\nデル\tでる\t12.0\tnoun\nな\tな\t4.0\tpart\nナ\tな\t9.0\tnoun\n\
         まし\tまし\t6.0\tadj\nマシ\tまし\t12.0\tadj\n方\tほう\t5.0\tnoun\nが\tが\t3.0\tpart\n\
         鹿\tしか\t12.0\tnoun\nシカ\tしか\t10.0\tnoun\n",
    );
    let first = |reading: &str, list: &[(&str, f32)], order: Order, mend: Mend| {
        let mut r = EngineResult {
            reading: reading.into(),
            candidates: list.iter().map(|(c, _)| c.to_string()).collect(),
            scores: list.iter().map(|&(_, s)| s).collect(),
            ..Default::default()
        };
        order_candidates_with(Some(&lex), &mut r, order, mend);
        r.candidates.remove(0)
    };
    for order in [Order::Quick, Order::Whole] {
        let slip = |reading: &str, list: &[(&str, f32)]| first(reading, list, order, Mend::Slip);
        let deruna = [("デルナ", -1.0), ("でるな", -1.8), ("出るな", -3.4)];
        assert_eq!(slip("でるな", &deruna), "出るな", "{order:?}");
        assert_eq!(first("でるな", &deruna, order, Mend::Never), "デルナ");
        assert_eq!(
            slip("でるな", &[("デルナ", -0.1), ("出るな", -5.9)]),
            "デルナ"
        );
        assert_eq!(
            slip("ほうがまし", &[("方がマシ", -1.0), ("方がまし", -1.6)]),
            "方がマシ"
        );
        assert_eq!(slip("しか", &[("シカ", -1.0), ("鹿", -1.1)]), "シカ");
    }
}

#[test]
fn a_katakana_word_gives_way_to_a_far_commoner_kanji_word() {
    use super::ranking::{order_candidates_with, Mend, Order};
    let lex = crate::lexicon::Lexicon::from_table(
        "文句\tもんく\t11.8\tnoun\nモンク\tもんく\t15.1\tnoun\n合戦\tがっせん\t12.0\tnoun\n\
         立地\tりっち\t12.0\tnoun\nリッチ\tりっち\t13.6\tnoun\n出す\tだす\t7.0\tverb\n\
         と\tと\t3.0\tpart\nダスト\tだすと\t13.0\tnoun\nを\tを\t2.0\tpart\n",
    );
    for order in [Order::Quick, Order::Whole] {
        for (reading, list, want) in [
            ("もんく", [("モンク", -0.2), ("文句", -2.6)], "文句"),
            (
                "もんくがっせん",
                [("モンク合戦", -1.3), ("文句合戦", -2.8)],
                "文句合戦",
            ),
            (
                "もんくを",
                [("モンクを", -0.1), ("文句を", -2.9)],
                "モンクを",
            ),
            ("りっち", [("リッチ", -0.5), ("立地", -0.9)], "リッチ"),
            ("だすと", [("ダスト", -0.5), ("出すと", -2.2)], "ダスト"),
        ] {
            let mut r = EngineResult {
                reading: reading.into(),
                candidates: list.iter().map(|(c, _)| c.to_string()).collect(),
                scores: list.iter().map(|&(_, s)| s).collect(),
                ..Default::default()
            };
            order_candidates_with(Some(&lex), &mut r, order, Mend::Slip);
            assert_eq!(r.candidates[0], want, "{reading} {order:?}");
        }
    }
}

#[test]
fn a_kanji_shown_without_its_kana_ending_gets_it_back() {
    use super::ranking::{order_candidates_with, Mend, Order};
    let lex = crate::lexicon::Lexicon::from_table(
        "進む\tすすむ\t8.0\tverb\n進\tすすむ\t12.0\tpropn\n年寄り\tとしより\t11.8\tnoun\n\
         年寄\tとしより\t15.8\tnoun\n見積もり\tみつもり\t10.0\tnoun\n見積\tみつもり\t11.4\tnoun\n\
         光\tひかり\t8.0\tnoun\n光り\tひかり\t10.0\tverb\n売上\tうりあげ\t12.0\tnoun\n\
         売り上げ\tうりあげ\t8.0\tnoun\n響\tひびき\t11.0\tpropn\n響き\tひびき\t9.0\tnoun\n\
         と\tと\t3.0\tpart\nを\tを\t2.0\tpart\nさん\tさん\t3.0\tsuff\n",
    );
    for order in [Order::Quick, Order::Whole] {
        for (reading, list, want) in [
            ("すすむ", [("進", -0.7), ("進む", -1.0)], "進む"),
            ("すすむと", [("進と", -0.2), ("進むと", -2.7)], "進むと"),
            ("としより", [("年寄", -0.8), ("年寄り", -0.9)], "年寄り"),
            ("みつもり", [("見積", -0.7), ("見積もり", -1.2)], "見積"),
            ("ひかり", [("光", -0.1), ("光り", -1.0)], "光"),
            ("うりあげ", [("売上", -0.1), ("売り上げ", -1.0)], "売上"),
            (
                "ひびきさん",
                [("響さん", -0.1), ("響きさん", -3.4)],
                "響さん",
            ),
            ("ひびきを", [("響を", -0.9), ("響きを", -1.0)], "響きを"),
        ] {
            let mut r = EngineResult {
                reading: reading.into(),
                candidates: list.iter().map(|(c, _)| c.to_string()).collect(),
                scores: list.iter().map(|&(_, s)| s).collect(),
                ..Default::default()
            };
            order_candidates_with(Some(&lex), &mut r, order, Mend::Slip);
            assert_eq!(r.candidates[0], want, "{reading} {order:?}");
        }
    }
}

#[test]
fn a_reading_put_right_takes_the_first_place_only_from_a_slip_of_the_keys() {
    use super::ranking::{order_candidates_with, Mend, Order};
    let table =
        "時間\tじかん\t5.0\tnoun\nが\tが\t2.0\tparticle\n足りません\tたりません\t19.0\tverb\n\
                 ありません\tありません\t4.0\tverb\n";
    let lex = crate::lexicon::Lexicon::from_table(table);
    let first = |order: Order, mend: Mend, corrected: Option<&str>| {
        let mut r = EngineResult {
            reading: "じかんがたりません".into(),
            candidates: v(&["時間が足りません", "時間がありません"]),
            scores: vec![-0.1, -0.1],
            corrected_reading: corrected.map(str::to_string),
            ..Default::default()
        };
        order_candidates_with(Some(&lex), &mut r, order, mend);
        r.candidates[0].clone()
    };
    let fixed = Some("じかんがありません");
    for order in [Order::Quick, Order::Whole] {
        assert_eq!(
            first(order, Mend::AsTyped, fixed),
            "時間が足りません",
            "{order:?}"
        );
        assert_eq!(
            first(order, Mend::Slip, fixed),
            "時間がありません",
            "{order:?}"
        );
        assert_eq!(
            first(order, Mend::Never, fixed),
            "時間が足りません",
            "{order:?}"
        );
    }
}

#[test]
fn the_quick_order_and_the_whole_one_have_the_same_first_candidate() {
    use super::ranking::{order_candidates_with, Mend, Order};
    let table = "家事\tかじ\t5.0\tnoun\n家\tか\t9.0\tnoun\n事\tじ\t9.0\tnoun\n\
                 カ\tか\t20.0\tnoun\nじ\tじ\t0.5\tparticle\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-same-first-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let lex = crate::lexicon::Lexicon::open(&path).unwrap();
    let first = |candidates: &[&str], scores: &[f32], order: Order, mend: bool| {
        let mut r = EngineResult {
            reading: "かじ".into(),
            candidates: candidates.iter().map(|c| c.to_string()).collect(),
            scores: scores.to_vec(),
            ..Default::default()
        };
        let mend = if mend { Mend::AsTyped } else { Mend::Never };
        order_candidates_with(Some(&lex), &mut r, order, mend);
        assert_eq!(r.scores.len(), r.candidates.len());
        assert!(r.scores.iter().all(|s| *s <= r.scores[0]), "{r:?}");
        r.candidates[0].clone()
    };
    for (candidates, scores, mend, want) in [
        (&["カ事", "家事"][..], &[-1.3, -2.3][..], true, "家事"),
        (&["カ事", "家事"], &[-1.3, -2.3], false, "カ事"),
        (&["カ事", "家事"], &[-0.1, -2.3], true, "カ事"),
        (&["カ事", "カじ", "家事"], &[-1.3, -1.5, -2.3], true, "家事"),
        (&["家事", "カ事"], &[-1.3, -1.4], true, "家事"),
        (&["カ事"], &[-1.3], true, "カ事"),
        (&["カ事", "ヵ事", "家事"], &[-1.3, -1.4, -2.7], true, "家事"),
    ] {
        for order in [Order::Quick, Order::Whole] {
            assert_eq!(first(candidates, scores, order, mend), want, "{order:?}");
        }
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn the_live_conversion_starts_at_the_length_set() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_live_conversion(true);
    type_str(&mut bridge, "ka");
    assert!(mock.dispatched_readings().is_empty());
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_live_conversion(true);
    bridge.cfg.live_min_chars = 1;
    type_str(&mut bridge, "ka");
    assert_eq!(mock.dispatched_readings(), ["か"]);
}

#[test]
fn a_number_and_a_counter_of_one_kana_are_converted_live() {
    for (keys, reading, list, want) in [
        ("3ko", "3こ", ["3個", "3戸"], "3個"),
        ("3ji", "3じ", ["3次", "3時"], "3時"),
    ] {
        let (mut bridge, mock) = bridge_with_mock();
        bridge.set_live_conversion(true);
        type_str(&mut bridge, keys);
        assert_eq!(mock.dispatched_readings(), [reading]);
        mock.set_result(reading, &list);
        bridge.apply_async_result();
        assert_eq!(bridge.live_preedit(), want);
        let out = bridge.handle_enter();
        assert_eq!(out.actions, vec![Action::Commit { text: want.into() }]);
    }
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_live_conversion(true);
    type_str(&mut bridge, "3ga");
    assert!(mock.dispatched_readings().is_empty());
}

/// A letter typed before a kana stays in the reading as it is (`kna` is
/// kな) and goes back to romaji pending when the kana after it goes:
/// what Backspace keeps shown leaves it to the pending romaji (含め and
/// k showed 含めkk, and Enter committed it, on this PC: "含めk直せる",
/// "含めkk").
#[test]
fn backspace_leaves_a_letter_gone_back_to_romaji_to_it() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "fukumeknao");
    assert_eq!(bridge.composing.hiragana(), "ふくめkなお");
    let (req_id, _, reading) = mock.state.dispatched.borrow().last().cloned().unwrap();
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id,
        reading,
        candidates: vec!["含めk治".into()],
        reading_pos: vec![vec![0, 2, 3, 4]],
        ..Default::default()
    });
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "含めk治");
    assert_eq!(
        preedit(&bridge.handle_backspace().actions).unwrap(),
        "含めk"
    );
    assert_eq!(bridge.composing.hiragana(), "ふくめ");
    assert_eq!(bridge.composing.pending_romaji(), "k");
    mock.set_result("ふくめ", &["含め", "服め"]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "含めk");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["含めk"]);
}

#[test]
fn backspace_takes_the_last_word_of_a_run_its_chars_do_not_split() {
    let table = "学\tがく\t10.0\tnoun\n校\tこう\t10.0\tnoun\n明日\tあした\t8.0\tnoun\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-run-of-words-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "asitagakkou");
    let (req_id, _, reading) = mock.state.dispatched.borrow().last().cloned().unwrap();
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id,
        reading,
        candidates: vec!["明日学校".into()],
        reading_pos: vec![vec![0, 2, 3, 5]],
        ..Default::default()
    });
    bridge.apply_async_result();
    assert_eq!(
        preedit(&bridge.handle_backspace().actions).unwrap(),
        "明日学"
    );
    assert_eq!(bridge.composing.hiragana(), "あしたがっ");
    assert_eq!(preedit(&bridge.handle_backspace().actions).unwrap(), "明日");
    assert_eq!(bridge.composing.hiragana(), "あした");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn backspace_again_takes_the_reading_starts_the_engine_gave() {
    // 東京都庁 placed by the engine; what is left keeps its starts
    // though the shorter reading's list has none
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "toukyoutotyou");
    let (req_id, _, reading) = mock.state.dispatched.borrow().last().cloned().unwrap();
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id,
        reading,
        candidates: vec!["東京都庁".into()],
        reading_pos: vec![vec![0, 2, 5, 6]],
        ..Default::default()
    });
    bridge.apply_async_result();
    assert_eq!(
        preedit(&bridge.handle_backspace().actions).unwrap(),
        "東京都"
    );
    mock.set_result("とうきょうと", &["東京と"]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "東京都");
    assert_eq!(preedit(&bridge.handle_backspace().actions).unwrap(), "東京");
    assert_eq!(preedit(&bridge.handle_backspace().actions).unwrap(), "東");
    assert_eq!(bridge.composing.hiragana(), "とう");
}

#[test]
fn backspace_deletes_a_kana_not_converted_yet_or_romaji_as_typed() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の"]);
    bridge.apply_async_result();
    type_str(&mut bridge, "amek");
    assert_eq!(
        preedit(&bridge.handle_backspace().actions).unwrap(),
        "傘のあめ"
    );
    assert_eq!(
        preedit(&bridge.handle_backspace().actions).unwrap(),
        "傘のあ"
    );
}

#[test]
fn enter_does_not_commit_a_deleted_or_edited_reading() {
    // deleting the last char shown: what is left of it is
    let (mut bridge, _) = converted_kasano();
    bridge.handle_backspace();
    assert_eq!(
        bridge.handle_enter().actions,
        vec![Action::Commit { text: "傘".into() }]
    );
    let (mut bridge, _) = converted_kasano();
    bridge.handle_home_end(false);
    type_str(&mut bridge, "a");
    bridge.handle_home_end(true);
    assert_eq!(
        bridge.handle_enter().actions,
        vec![Action::Commit {
            text: "あかさの".into()
        }]
    );
}

#[test]
fn backspace_deletes_a_kana_when_it_is_set_not_to_delete_what_is_shown() {
    let shown_after = |deletes_shown: bool| {
        let frontend = crate::config::Config::load_from_str(&format!(
            "[frontend]\nbackspace_deletes_shown = {deletes_shown}"
        ))
        .unwrap()
        .frontend;
        let (mut bridge, mock) = bridge_with_mock();
        bridge.cfg.live_conversion = true;
        bridge.cfg.backspace_deletes_shown = frontend.backspace_deletes_shown;
        type_str(&mut bridge, "kaisha");
        let (req_id, _, reading) = mock.state.dispatched.borrow().last().cloned().unwrap();
        *mock.state.next.borrow_mut() = Some(EngineResult {
            req_id,
            reading,
            candidates: vec!["会社".into()],
            reading_pos: vec![vec![0, 2]],
            ..Default::default()
        });
        bridge.apply_async_result();
        bridge.handle_backspace();
        bridge.composing.hiragana().to_string()
    };
    assert_eq!(shown_after(true), "かい");
    assert_eq!(shown_after(false), "かいし");

    let (mut bridge, _) = converted_kasano();
    bridge.cfg.backspace_deletes_shown = false;
    bridge.handle_backspace();
    assert_eq!(
        bridge.handle_enter().actions,
        vec![Action::Commit {
            text: "かさ".into()
        }]
    );
}

#[test]
fn space_uses_the_whole_reading_while_its_conversion_is_pending() {
    let (mut bridge, _) = converted_kasano();
    type_str(&mut bridge, "ame");
    let out = bridge.handle_space();
    assert_eq!(
        out.actions[0],
        Action::UpdatePreedit {
            text: "傘のあめ".into()
        }
    );
    assert_eq!(
        bridge.handle_enter().actions[0],
        Action::Commit {
            text: "傘のあめ".into()
        }
    );
}

#[test]
fn conversion_keeps_pending_romaji_with_or_without_a_result() {
    for answer in [false, true] {
        let (mut bridge, mock) = converted_kasano();
        type_str(&mut bridge, "k");
        assert_eq!(
            bridge.handle_space().actions[0],
            Action::UpdatePreedit {
                text: "傘のk".into()
            }
        );
        if answer {
            mock.set_result("かさの", &["傘の", "笠の"]);
            assert_eq!(
                bridge.apply_async_result()[0],
                Action::UpdatePreedit {
                    text: "傘のk".into()
                }
            );
            assert_eq!(
                bridge.handle_down().actions[0],
                Action::UpdatePreedit {
                    text: "笠のk".into()
                }
            );
        }
        let text = if answer { "笠のk" } else { "傘のk" };
        assert_eq!(
            bridge.handle_enter().actions[0],
            Action::Commit { text: text.into() }
        );
    }
}

#[test]
fn provisional_pending_romaji_is_not_appended_twice() {
    let (mut bridge, _) = bridge_with_mock();
    type_str(&mut bridge, "nekok");
    assert_eq!(
        bridge.handle_space().actions[0],
        Action::UpdatePreedit {
            text: "ねこk".into()
        }
    );
    assert_eq!(
        bridge.handle_enter().actions[0],
        Action::Commit {
            text: "ねこk".into()
        }
    );
}

#[test]
fn late_results_do_not_cross_composition_boundaries() {
    for end in 0..5 {
        let (mut bridge, mock) = bridge_with_mock();
        type_str(&mut bridge, "kasano");
        mock.set_result("かさの", &["笠の"]);
        let old = mock.state.next.borrow_mut().take().unwrap();
        match end {
            0 => {
                bridge.discard();
            }
            1 => {
                bridge.handle_enter();
            }
            2 => {
                bridge.handle_escape();
            }
            3 => {
                bridge.reset_preserving_client(&crate::config::FrontendCfg::default());
            }
            _ => {
                for _ in 0..3 {
                    bridge.handle_backspace();
                }
                assert!(!bridge.is_active());
            }
        }
        bridge.set_app_context(Some("別の文脈"));
        type_str(&mut bridge, "kasano");
        assert!(mock.state.dispatched.borrow().last().unwrap().0 > old.req_id);
        *mock.state.next.borrow_mut() = Some(old);
        assert!(bridge.apply_async_result().is_empty());
        mock.answer_last(&["傘の"]);
        assert_eq!(
            bridge.apply_async_result(),
            vec![Action::UpdatePreedit {
                text: "傘の".into()
            }]
        );
    }
}

#[test]
fn date_time_candidates_work_without_a_model_including_short_readings() {
    for (typed, reading) in [
        ("kinou", "きのう"),
        ("kyou", "きょう"),
        ("ima", "いま"),
        ("raishuu", "らいしゅう"),
        ("suiyoubi", "すいようび"),
        ("1jikango", "1じかんご"),
        ("30punmae", "30ぷんまえ"),
        ("raishuunosuiyoubi", "らいしゅうのすいようび"),
    ] {
        let mut bridge = EngineBridge::new(None);
        type_str(&mut bridge, typed);
        let out = bridge.handle_space();
        let expected = crate::date_time::candidates(reading, &bridge.comp.date_time_now.unwrap());
        let list = match &out.actions[1] {
            Action::ShowCandidates { list, .. } => list,
            _ => panic!("no candidate list"),
        };
        assert!(list.contains(&reading.to_string()), "{typed}");
        assert!(expected.iter().all(|c| list.contains(c)), "{typed}");
        let chosen = expected[0].clone();
        bridge.handle_select(list.iter().position(|c| *c == chosen).unwrap());
        assert_eq!(
            bridge.handle_enter().actions[0],
            Action::Commit { text: chosen }
        );
    }
}

#[test]
fn a_weekday_converts_to_the_model_s_first_ahead_of_its_dates() {
    for (typed, reading, top, next) in [
        ("getuyoubi", "げつようび", "月曜日", "月曜び"),
        ("kayoubi", "かようび", "火曜日", "かよう日"),
    ] {
        let (mut bridge, mock) = bridge_with_mock();
        type_str(&mut bridge, typed);
        mock.set_result(reading, &[top, next]);
        bridge.apply_async_result();
        let out = bridge.handle_space();
        assert_eq!(preedit(&out.actions).as_deref(), Some(top), "{typed}");
        let list = match &out.actions[1] {
            Action::ShowCandidates { list, .. } => list.clone(),
            _ => panic!("no candidate list"),
        };
        assert_eq!(list.iter().filter(|c| *c == top).count(), 1, "{typed}");
        let now = bridge.comp.date_time_now.unwrap();
        assert!(crate::date_time::candidates(reading, &now)
            .iter()
            .all(|c| list.contains(c)));
        assert_eq!(
            bridge.handle_enter().actions[0],
            Action::Commit { text: top.into() }
        );
    }
}

#[test]
fn local_date_choice_survives_a_delayed_model_and_segment_result() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kyou");
    let out = bridge.handle_space();
    let now = bridge.comp.date_time_now.unwrap();
    let date = crate::date_time::candidates("きょう", &now)[0].clone();
    let list = match &out.actions[1] {
        Action::ShowCandidates { list, .. } => list,
        _ => panic!(),
    };
    bridge.handle_select(list.iter().position(|c| *c == date).unwrap());
    mock.answer_last(&["今日", "京"]);
    let actions = bridge.apply_async_result();
    assert_eq!(preedit(&actions), Some(date.clone()));
    assert_eq!(bridge.comp.date_time_now, Some(now));
    let list = match &actions[1] {
        Action::ShowCandidates { list, selected } => {
            assert_eq!(list[*selected], date);
            list
        }
        _ => panic!(),
    };
    assert!(list.contains(&"今日".to_string()));
    assert_eq!(
        bridge.comp.list_starts[&date],
        vec![0; date.chars().count()]
    );
    let actions = bridge.handle_move_cursor(1).actions;
    assert_eq!(segments_shown(&actions).0, vec![date.clone()]);
    mock.answer_last(&["今日", "京"]);
    let actions = bridge.apply_async_result();
    assert_eq!(segments_shown(&actions).0, vec![date.clone()]);
    let (list, selected, _) = segment_list(&actions);
    assert_eq!(list[selected], date);
    assert!(crate::date_time::candidates("きょう", &now)
        .iter()
        .all(|c| list.contains(c)));
    assert_eq!(
        bridge.handle_enter().actions[0],
        Action::Commit { text: date }
    );
}

#[test]
fn candidates_that_leave_reading_out_go_last() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "hakusi");
    bridge.handle_space();
    answer_scored(&mock, &["はし", "博士", "白紙"], &[-1.0, -1.2, -1.3]);
    let (list, _) = shown(&bridge.apply_async_result()).unwrap();
    assert_eq!(&list[..2], ["博士", "白紙"], "{list:?}");
}

#[test]
fn explicit_conversion_refreshes_old_dates_without_reapplying_character_rules() {
    let mock = MockClient::default();
    let frontend = crate::config::FrontendCfg {
        replacements: vec![crate::config::Replacement {
            from: "今日".into(),
            to: "今日今日".into(),
            enabled: true,
        }],
        ..Default::default()
    };
    let mut bridge = EngineBridge::with_frontend(Some(Box::new(mock.clone())), &frontend);
    type_str(&mut bridge, "kyou");
    let old = Local::now() - chrono::Duration::days(1);
    bridge.comp.date_time_now = Some(old);
    mock.answer_last(&["今日", "京"]);
    bridge.apply_async_result();
    let old_date = crate::date_time::candidates("きょう", &old)[0].clone();
    let out = bridge.handle_space();
    let now = bridge.comp.date_time_now.unwrap();
    let new_date = crate::date_time::candidates("きょう", &now)[0].clone();
    assert_ne!(old_date, new_date);
    let list = match &out.actions[1] {
        Action::ShowCandidates { list, .. } => list,
        _ => panic!(),
    };
    assert!(!list.contains(&old_date));
    assert!(list.contains(&new_date));
    assert_eq!(list[0], "今日今日");
    bridge.handle_escape();
    let out = bridge.handle_space();
    let list = match &out.actions[1] {
        Action::ShowCandidates { list, .. } => list,
        _ => panic!(),
    };
    assert!(!list.contains(&old_date));
    assert_eq!(list[0], "今日今日");
}

#[test]
fn local_date_reconversion_keeps_the_normal_kana_candidates() {
    let mut bridge = EngineBridge::new(None);
    type_str(&mut bridge, "ima");
    for _ in 0..3 {
        let out = bridge.handle_space();
        let list = match &out.actions[1] {
            Action::ShowCandidates { list, .. } => list,
            _ => panic!(),
        };
        assert_eq!(&list[..2], ["いま", "イマ"]);
        assert!(list.len() > 2);
        bridge.handle_escape();
    }
}

#[test]
fn date_time_candidates_can_be_disabled_and_do_not_match_sentence_prefixes() {
    let frontend = crate::config::FrontendCfg {
        date_time_candidates: false,
        ..Default::default()
    };
    let mut bridge = EngineBridge::with_frontend(None, &frontend);
    type_str(&mut bridge, "kyou");
    assert_eq!(
        bridge.handle_space().actions[1],
        Action::ShowCandidates {
            list: v(&["きょう"]),
            selected: 0
        }
    );
    let mut bridge = EngineBridge::new(None);
    type_str(&mut bridge, "kyouha");
    assert_eq!(
        bridge.handle_space().actions[1],
        Action::ShowCandidates {
            list: v(&["きょうは"]),
            selected: 0
        }
    );
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kyouha");
    mock.answer_last(&["今日は"]);
    bridge.apply_async_result();
    assert!(bridge.current_list().iter().all(|c| !c.contains('/')));
}

#[test]
fn enter_commits_top_candidate() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "ka");
    mock.set_result("か", &["可", "蚊"]);
    bridge.apply_async_result();
    let outcome = bridge.handle_enter();
    assert_eq!(outcome.actions, vec![Action::Commit { text: "可".into() }]);
    assert!(!bridge.is_active());
}

#[test]
fn enter_on_a_reading_typed_again_waits_for_its_conversion() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    bridge.handle_enter();
    // the same reading again, its conversion not in yet: Enter waits
    // for it rather than taking the list of the one committed for its
    mock.state
        .answers
        .borrow_mut()
        .insert("かさの".into(), vec!["嵩の".into()]);
    type_str(&mut bridge, "kasano");
    let outcome = bridge.handle_enter();
    assert_eq!(
        outcome.actions,
        vec![Action::Commit {
            text: "嵩の".into()
        }]
    );
}

#[test]
fn enter_waits_for_no_conversion_that_was_not_asked_for() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    mock.answer_last(&["傘の", "笠の"]);
    bridge.apply_async_result();
    type_str(&mut bridge, "n");
    mock.answer_last(&["傘のん"]);
    bridge.apply_async_result();
    let out = bridge.handle_backspace();
    assert_eq!(preedit(&out.actions).as_deref(), Some("傘の"));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["傘の"]);
    assert_eq!(mock.state.waits.get(), 0);
    type_str(&mut bridge, "kasano");
    bridge.handle_enter();
    assert_eq!(mock.state.waits.get(), 1);
}

#[test]
fn an_engine_that_left_one_enter_waiting_is_not_waited_for_until_it_answers() {
    let (mut bridge, mock) = bridge_with_mock();
    for _ in 0..3 {
        type_str(&mut bridge, "kasano");
        assert_eq!(commits(&bridge.handle_enter().actions), vec!["かさの"]);
    }
    assert_eq!(mock.state.waits.get(), 1);
    type_str(&mut bridge, "kasano");
    mock.answer_last(&["傘の", "笠の"]);
    bridge.apply_async_result();
    bridge.handle_enter();
    type_str(&mut bridge, "kasano");
    bridge.handle_enter();
    assert_eq!(mock.state.waits.get(), 2);
}

#[test]
fn a_form_committed_leaves_the_next_conversion_of_its_reading_alone() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    bridge.handle_convert_to(Form::Hiragana);
    bridge.handle_enter();
    type_str(&mut bridge, "kasano");
    bridge.handle_space();
    mock.answer_last(&["傘の", "笠の"]);
    let (list, _) = shown(&bridge.apply_async_result()).unwrap();
    assert_eq!(list[0], "傘の");
}

#[test]
fn escape_discards_composition() {
    let (mut bridge, _mock) = bridge_with_mock();
    type_str(&mut bridge, "ka");
    let outcome = bridge.handle_escape();
    assert_eq!(outcome.actions, vec![Action::EndComposition]);
    assert!(!bridge.is_active());
}

#[test]
fn punctuation_rules_apply_to_the_candidate_list() {
    let mock = MockClient::default();
    let frontend = crate::config::FrontendCfg {
        punctuation: crate::config::PunctuationStyle::CommaPeriod,
        ..crate::config::FrontendCfg::default()
    };
    let mut bridge = EngineBridge::with_frontend(Some(Box::new(mock.clone())), &frontend);
    type_str(&mut bridge, "hai");
    bridge.handle_punctuation("、");
    mock.set_result("はい、", &["はい、", "肺、"]);
    bridge.apply_async_result();
    let outcome = bridge.handle_space();
    assert_eq!(
        outcome.actions[1],
        Action::ShowCandidates {
            list: vec!["はい，".into(), "肺，".into(), "ハイ，".into()],
            selected: 0,
        }
    );
}

#[test]
fn punctuation_rules_apply_to_what_is_shown_and_committed_as_typed() {
    let mock = MockClient::default();
    let frontend = crate::config::FrontendCfg {
        punctuation: crate::config::PunctuationStyle::CommaPeriod,
        ..crate::config::FrontendCfg::default()
    };
    let mut bridge = EngineBridge::with_frontend(Some(Box::new(mock.clone())), &frontend);
    let shown = |out: &KeyOutcome| {
        out.actions.iter().rev().find_map(|a| match a {
            Action::UpdatePreedit { text } => Some(text.clone()),
            _ => None,
        })
    };
    type_str(&mut bridge, "ka");
    let out = bridge.handle_punctuation("。");
    assert_eq!(shown(&out).as_deref(), Some("か．"));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["か．"]);

    type_str(&mut bridge, "hai");
    bridge.handle_punctuation("、");
    mock.set_result("はい、", &["肺、"]);
    bridge.apply_async_result();
    let out = bridge.handle_escape();
    assert_eq!(shown(&out).as_deref(), Some("はい，"));
    let out = bridge.handle_convert_to(crate::char_forms::Form::Katakana);
    assert_eq!(shown(&out).as_deref(), Some("ハイ，"));
    let out = bridge.handle_convert_to(crate::char_forms::Form::HalfKatakana);
    assert_eq!(shown(&out).as_deref(), Some("ﾊｲ､"));
    bridge.handle_convert_to(crate::char_forms::Form::Hiragana);
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["はい，"]);
}

#[test]
fn a_picked_candidate_is_learned_and_ranked_first_next_time() {
    let dir = std::env::temp_dir().join(format!("setsuna-bridge-learn-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let learning = || {
        Some(Learning::at(
            dir.join("learning.jsonl"),
            &crate::config::LearningCfg::default(),
        ))
    };
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_learning(learning());
    type_str(&mut bridge, "kami");
    mock.set_result("かみ", &["神", "紙", "髪"]);
    bridge.apply_async_result();
    bridge.handle_space();
    bridge.handle_down();
    assert_eq!(
        bridge.handle_enter().actions[0],
        Action::Commit { text: "紙".into() }
    );

    // Another bridge (another application) sees the choice.
    let (mut other, mock) = bridge_with_mock();
    other.set_learning(learning());
    type_str(&mut other, "kami");
    mock.set_result("かみ", &["神", "紙", "髪"]);
    assert_eq!(
        other.apply_async_result(),
        vec![Action::UpdatePreedit { text: "紙".into() }]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn committing_the_top_candidate_learns_nothing() {
    let dir = std::env::temp_dir().join(format!("setsuna-bridge-top-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("learning.jsonl");
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_learning(Some(Learning::at(
        path.clone(),
        &crate::config::LearningCfg::default(),
    )));
    type_str(&mut bridge, "kami");
    mock.set_result("かみ", &["神", "紙"]);
    bridge.apply_async_result();
    bridge.handle_space();
    bridge.handle_enter();
    assert!(!path.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn committed_text_is_the_next_context_until_forgotten() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の"]);
    bridge.apply_async_result();
    bridge.handle_enter();
    assert_eq!(bridge.context(), "傘の");
    type_str(&mut bridge, "sitade");
    let last = mock.state.dispatched.borrow().last().cloned().unwrap();
    assert_eq!((last.1.as_str(), last.2.as_str()), ("傘の", "したで"));
    bridge.handle_escape();
    bridge.forget_context();
    type_str(&mut bridge, "sitade");
    let last = mock.state.dispatched.borrow().last().cloned().unwrap();
    assert_eq!(last.1, "");
}

#[test]
fn the_apps_text_replaces_the_kept_context() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.handle_punctuation("。");
    bridge.handle_enter();
    assert_eq!(bridge.context(), "。");
    // line breaks and embedded objects are dropped, the tail kept
    let long = format!("{}\r\n三相\u{FFFC}交流の", "あ".repeat(100));
    bridge.set_app_context(Some(&long));
    assert_eq!(bridge.context().chars().count(), CONTEXT_WINDOW);
    assert!(bridge.context().ends_with("あ三相交流の"));
    type_str(&mut bridge, "teiden");
    let last = mock.state.dispatched.borrow().last().cloned().unwrap();
    assert!(last.1.ends_with("三相交流の"));
    // the next read replaces it again
    bridge.handle_escape();
    bridge.set_app_context(Some("ビー"));
    assert_eq!(bridge.context(), "ビー");
}

#[test]
fn unreadable_app_text_keeps_the_kept_context() {
    let (mut bridge, _mock) = bridge_with_mock();
    bridge.handle_punctuation("。");
    bridge.handle_enter();
    bridge.set_app_context(None);
    assert_eq!(bridge.context(), "。");
    bridge.set_app_context(Some(""));
    assert_eq!(bridge.context(), "。");
    bridge.set_app_context(Some("\r\n"));
    assert_eq!(bridge.context(), "。");
}

/// きしゃのきしゃ converted, Space pressed: the whole-sentence list.
fn converting_kisha() -> (EngineBridge, MockClient) {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kishanokisha");
    let pos: &[u32] = &[0, 2, 3, 4, 6];
    mock.set_aligned(
        "きしゃのきしゃ",
        &["記者の記者", "汽車の記者", "記者の汽車"],
        &[pos, pos, pos],
    );
    bridge.apply_async_result();
    bridge.handle_space();
    (bridge, mock)
}

#[test]
fn a_segment_lists_the_lexicons_words_before_its_own_conversion_comes() {
    let table = "記者\tきしゃ\t9.0\tnoun\n帰社\tきしゃ\t12.0\tnoun\n喜捨\tきしゃ\t13.0\tnoun\n\
                 の\tの\t3.0\tpart\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-segment-words-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    type_str(&mut bridge, "kishanokisha");
    let pos: &[u32] = &[0, 2, 3, 4, 6];
    mock.set_aligned(
        "きしゃのきしゃ",
        &["記者の記者", "汽車の記者", "記者の汽車"],
        &[pos, pos, pos],
    );
    bridge.apply_async_result();
    bridge.handle_space();
    let out = bridge.handle_move_cursor(1);
    let (list, selected, _) = segment_list(&out.actions);
    assert_eq!(list[selected], "記者の");
    assert!(list.contains(&"帰社の".to_string()), "{list:?}");
    assert!(list.contains(&"喜捨の".to_string()), "{list:?}");
    let _ = std::fs::remove_file(&path);
}

fn segments_shown(actions: &[Action]) -> (Vec<String>, usize) {
    actions
        .iter()
        .find_map(|a| match a {
            Action::UpdateSegments { segments, focus } => Some((segments.clone(), *focus)),
            _ => None,
        })
        .expect("UpdateSegments")
}

fn segment_list(actions: &[Action]) -> (Vec<String>, usize, usize) {
    actions
        .iter()
        .find_map(|a| match a {
            Action::ShowSegmentCandidates { list, selected, at } => {
                Some((list.clone(), *selected, *at))
            }
            _ => None,
        })
        .expect("ShowSegmentCandidates")
}

fn v(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| s.to_string()).collect()
}

/// きしゃのきしゃ typed and converted live (記者の記者 shown), nothing pressed.
fn live_kisha() -> (EngineBridge, MockClient) {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kishanokisha");
    let pos: &[u32] = &[0, 2, 3, 4, 6];
    mock.set_aligned(
        "きしゃのきしゃ",
        &["記者の記者", "汽車の記者", "記者の汽車"],
        &[pos, pos, pos],
    );
    bridge.apply_async_result();
    (bridge, mock)
}

fn live_kisha_scored(scores: &[f32]) -> (EngineBridge, MockClient) {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kishanokisha");
    let (req_id, _, reading) = mock.state.dispatched.borrow().last().cloned().unwrap();
    let pos: Vec<u32> = vec![0, 2, 3, 4, 6];
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id,
        reading,
        candidates: v(&["記者の記者", "記者の汽車", "汽車の記者"]),
        reading_pos: vec![pos.clone(), pos.clone(), pos],
        scores: scores.to_vec(),
        ..Default::default()
    });
    bridge.apply_async_result();
    (bridge, mock)
}

fn marks(actions: &[Action]) -> Option<(String, Vec<(usize, usize)>)> {
    actions.iter().find_map(|a| match a {
        Action::MarkUncertain { text, ranges } => Some((text.clone(), ranges.clone())),
        _ => None,
    })
}

#[test]
fn a_pause_underlines_the_segment_a_close_rival_reads_otherwise() {
    let (mut bridge, _mock) = live_kisha_scored(&[-1.0, -1.5, -9.0]);
    assert!(bridge.deferred_for().is_some());
    assert!(marks(&bridge.tick()).is_none());
    bridge.comp.uncertain_due = Some(Instant::now());
    assert_eq!(
        marks(&bridge.tick()),
        Some(("記者の記者".to_string(), vec![(3, 5)]))
    );
    assert!(bridge.uncertain_for().is_none());
    let (mut bridge, _mock) = live_kisha_scored(&[-1.0, -9.0, -9.5]);
    bridge.comp.uncertain_due = Some(Instant::now());
    assert!(marks(&bridge.tick()).is_none());
    let (mut bridge, _mock) = live_kisha_scored(&[-1.0, -1.5, -9.0]);
    bridge.cfg.mark_uncertain = false;
    assert!(bridge.uncertain_for().is_none());
    bridge.comp.uncertain_due = Some(Instant::now());
    assert!(marks(&bridge.tick()).is_none());
}

#[test]
fn tab_goes_to_the_uncertain_segment_with_its_rival_chosen() {
    let (mut bridge, _mock) = live_kisha_scored(&[-1.0, -1.5, -9.0]);
    let out = bridge.handle_tab(false);
    assert_eq!(segments_shown(&out.actions), (v(&["記者の", "汽車"]), 1));
    let (list, selected, _) = segment_list(&out.actions);
    assert_eq!(list[selected], "汽車");
    let out = bridge.handle_tab(false);
    let (list, selected, _) = segment_list(&out.actions);
    assert_ne!(list[selected], "汽車");
    let out = bridge.handle_tab(true);
    assert_eq!(segments_shown(&out.actions), (v(&["記者の", "汽車"]), 1));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["記者の汽車"]);
}

#[test]
fn tab_marks_the_other_uncertain_segments_and_shift_tab_starts_from_the_last() {
    let (mut bridge, _mock) = live_kisha_scored(&[-1.0, -1.5, -2.0]);
    let out = bridge.handle_tab(false);
    assert_eq!(segments_shown(&out.actions), (v(&["汽車の", "記者"]), 0));
    assert_eq!(
        marks(&out.actions),
        Some(("汽車の記者".to_string(), vec![(3, 5)]))
    );
    let (mut bridge, _mock) = live_kisha_scored(&[-1.0, -1.5, -2.0]);
    let out = bridge.handle_tab(true);
    assert_eq!(segments_shown(&out.actions), (v(&["記者の", "汽車"]), 1));
    assert_eq!(
        marks(&out.actions),
        Some(("記者の汽車".to_string(), vec![(0, 3)]))
    );
}

#[test]
fn tab_with_nothing_uncertain_opens_the_first_segment_as_shown() {
    let (mut bridge, _mock) = live_kisha_scored(&[-1.0, -9.0, -9.5]);
    let out = bridge.handle_tab(false);
    assert_eq!(segments_shown(&out.actions), (v(&["記者の", "記者"]), 0));
    let (list, selected, _) = segment_list(&out.actions);
    assert_eq!(list[selected], "記者の");
    assert!(marks(&out.actions).is_none());
}

#[test]
fn space_can_open_the_last_segments_list_only() {
    let (mut bridge, _mock) = live_kisha();
    bridge.cfg.space_last_segment = true;
    let out = bridge.handle_space();
    // the sentence converted, the last segment the one being edited
    assert_eq!(segments_shown(&out.actions), (v(&["記者の", "記者"]), 1));
    let (list, selected, at) = segment_list(&out.actions);
    assert_eq!((list[..2].to_vec(), selected), (v(&["記者", "汽車"]), 0));
    assert_eq!(at, "記者の".encode_utf16().count());
    // Space again: that segment's next candidate, the one before as it was
    let out = bridge.handle_space();
    assert_eq!(segments_shown(&out.actions), (v(&["記者の", "汽車"]), 1));
    // ← to the segment before
    let out = bridge.handle_move_cursor(-1);
    assert_eq!(segments_shown(&out.actions).1, 0);
    // off (the default): the whole sentence's list
    let (mut bridge, _mock) = live_kisha();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[0], "記者の記者");
}

#[test]
fn space_before_the_list_came_opens_the_last_segment_once_it_comes() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.space_last_segment = true;
    type_str(&mut bridge, "kishanokisha");
    bridge.handle_space();
    let pos: &[u32] = &[0, 2, 3, 4, 6];
    mock.set_aligned(
        "きしゃのきしゃ",
        &["記者の記者", "汽車の記者", "記者の汽車"],
        &[pos, pos, pos],
    );
    let out = bridge.apply_async_result();
    assert_eq!(segments_shown(&out), (v(&["記者の", "記者"]), 1), "{out:?}");
}

#[test]
fn left_on_a_live_conversion_edits_its_segments_instead_of_bringing_the_kana_back() {
    let (mut bridge, _mock) = live_kisha();
    let out = bridge.handle_move_cursor(-1);
    assert!(out.consumed);
    // the conversion stays, its last segment to edit
    assert_eq!(segments_shown(&out.actions), (v(&["記者の", "記者"]), 1));
    assert!(bridge.is_converting());
    // → at the end of it: nothing to go to, the conversion as it is
    let (mut bridge, _mock) = live_kisha();
    let out = bridge.handle_move_cursor(1);
    assert!(out.consumed);
    assert!(!bridge.is_converting());
    // with the kana shown (Escape), ← moves the caret in them
    let (mut bridge, _mock) = live_kisha();
    bridge.handle_escape();
    let out = bridge.handle_move_cursor(-1);
    assert!(!bridge.is_converting());
    assert!(
        matches!(out.actions.last(), Some(Action::UpdatePreedit { text }) if text == "きしゃのきしゃ"),
        "{:?}",
        out.actions
    );
    assert_eq!(bridge.caret(), Some(6));
}

/// `ashitae` typed and its conversion in, the chars of each candidate at
/// あした and え, with these scores.
fn live_ashitae(scores: &[f32]) -> (EngineBridge, Vec<Action>) {
    live_ashitae_analyzed(scores, true, None)
}

fn live_ashitae_analyzed(
    scores: &[f32],
    analyzed: bool,
    hold_ms: Option<u64>,
) -> (EngineBridge, Vec<Action>) {
    let (mut bridge, mock) = bridge_with_mock();
    if let Some(ms) = hold_ms {
        let mut frontend = crate::config::FrontendCfg::default();
        frontend.end_hold_ms = ms;
        bridge.cfg.end_hold = BridgeConfig::from_frontend(&frontend).end_hold;
    }
    if analyzed {
        let noun =
            |surface: &str, start: usize, end: usize, reading: &str| crate::engine_client::Word {
                surface: surface.into(),
                start,
                end,
                reading: Some(reading.into()),
                pos: "名詞".into(),
                pos2: "普通名詞".into(),
                ..Default::default()
            };
        mock.state.analyses.borrow_mut().insert(
            "明日絵".into(),
            vec![noun("明日", 0, 2, "あした"), noun("絵", 2, 3, "え")],
        );
    }
    type_str(&mut bridge, "ashita");
    mock.set_result("あした", &["明日"]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "明日");
    type_str(&mut bridge, "e");
    let (req_id, _, reading) = mock.state.dispatched.borrow().last().cloned().unwrap();
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id,
        reading,
        candidates: v(&["明日絵", "明日え", "明日エ"]),
        reading_pos: vec![vec![0, 0, 3]; 3],
        scores: scores.to_vec(),
        ..Default::default()
    });
    let actions = bridge.apply_async_result();
    (bridge, actions)
}

#[test]
fn live_conversion_shows_the_open_last_segment_as_typed_until_typing_pauses() {
    let scores = [-0.1, -4.0, -5.0];
    let (mut bridge, actions) = live_ashitae(&scores);
    assert_eq!(preedit(&actions).as_deref(), Some("明日え"));
    assert!(bridge.deferred_for().is_some());
    let out = bridge.handle_enter();
    assert!(
        out.actions
            .iter()
            .any(|a| matches!(a, Action::Commit { text } if text == "明日絵")),
        "{:?}",
        out.actions
    );
    let (mut bridge, _) = live_ashitae(&scores);
    let out = bridge.handle_space();
    assert_eq!(preedit(&out.actions).as_deref(), Some("明日絵"));
    let (mut bridge, _) = live_ashitae(&scores);
    assert!(bridge.tick().is_empty());
    if let Some((_, _, at)) = bridge.comp.end_reveal.as_mut() {
        *at = Instant::now();
    }
    assert_eq!(preedit(&bridge.tick()).as_deref(), Some("明日絵"));
    assert_eq!(bridge.live_preedit(), "明日絵");
    let (_, actions) = live_ashitae_analyzed(&scores, false, None);
    assert_eq!(preedit(&actions).as_deref(), Some("明日絵"));
}

#[test]
fn an_earlier_word_changes_once_two_results_agree_or_typing_pauses() {
    let typed = |hold: Duration| {
        let (mut bridge, mock) = bridge_with_mock();
        bridge.cfg.end_hold = Duration::ZERO;
        bridge.cfg.start_hold = hold;
        type_str(&mut bridge, "tasukukannryouga");
        answer_scored(&mock, &["タスク完了が", "タスク官僚が"], &[-0.5, -0.9]);
        bridge.apply_async_result();
        assert_eq!(bridge.live_preedit(), "タスク完了が");
        type_str(&mut bridge, "so");
        (bridge, mock)
    };
    let other_way = |mock: &MockClient, scores: &[f32]| {
        answer_scored(mock, &["タスク官僚がそ", "タスク完了がそ"], scores);
    };
    let hold = Duration::from_millis(300);

    let (mut bridge, mock) = typed(hold);
    other_way(&mock, &[-0.5, -0.9]);
    let actions = bridge.apply_async_result();
    assert_eq!(preedit(&actions).as_deref(), Some("タスク完了がそ"));
    type_str(&mut bridge, "nn");
    assert!(bridge.end_reveal_for().unwrap() > Duration::from_millis(200));
    answer_scored(&mock, &["タスク完了が損", "タスク官僚が損"], &[-0.5, -0.9]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "タスク完了が損");
    assert!(bridge.end_reveal_for().is_none());

    let (mut bridge, mock) = typed(hold);
    other_way(&mock, &[-0.5, -0.9]);
    bridge.apply_async_result();
    type_str(&mut bridge, "nn");
    answer_scored(&mock, &["タスク官僚が損", "タスク完了が損"], &[-0.5, -0.9]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "タスク官僚が損");

    let (mut bridge, mock) = typed(hold);
    other_way(&mock, &[-0.5, -0.9]);
    bridge.apply_async_result();
    if let Some((_, _, at)) = bridge.comp.end_reveal.as_mut() {
        *at = Instant::now();
    }
    let shown: Vec<_> = (0..3).filter_map(|_| preedit(&bridge.tick())).collect();
    assert_eq!(shown, ["タスク官僚がそ"]);

    let (mut bridge, mock) = typed(hold);
    other_way(&mock, &[-0.5, -0.9]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "タスク完了がそ");
    let out = bridge.handle_enter();
    assert!(
        out.actions
            .iter()
            .any(|a| matches!(a, Action::Commit { text } if text == "タスク完了がそ")),
        "{:?}",
        out.actions
    );

    let (mut bridge, mock) = typed(hold);
    other_way(&mock, &[-0.5, -0.9]);
    bridge.apply_async_result();
    if let Some((_, _, at)) = bridge.comp.end_reveal.as_mut() {
        *at = Instant::now();
    }
    while !bridge.tick().is_empty() {}
    let out = bridge.handle_enter();
    assert!(
        out.actions
            .iter()
            .any(|a| matches!(a, Action::Commit { text } if text == "タスク官僚がそ")),
        "{:?}",
        out.actions
    );

    let (mut bridge, mock) = typed(hold);
    other_way(&mock, &[-0.5, -0.9]);
    mock.state
        .answers
        .borrow_mut()
        .insert("べつの".into(), vec!["別の".into()]);
    assert_eq!(bridge.live_preedit(), "タスク完了がそ");
    assert_eq!(
        commits(&bridge.handle_enter().actions),
        vec!["タスク完了がそ"]
    );

    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.end_hold = Duration::ZERO;
    bridge.cfg.start_hold = hold;
    type_str(&mut bridge, "sawarigoko");
    answer_scored(&mock, &["さわりごこ", "触りごこ"], &[-0.5, -0.9]);
    bridge.apply_async_result();
    type_str(&mut bridge, "chi");
    answer_scored(&mock, &["触り心地", "さわり心地"], &[-0.5, -3.0]);
    mock.state
        .answers
        .borrow_mut()
        .insert("べつの".into(), vec!["別の".into()]);
    assert_eq!(bridge.live_preedit(), "さわりごこち");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["触り心地"]);

    for (hold, scores) in [
        (hold, [-0.5, -5.0]),
        (hold, [-0.5, -2.5]),
        (Duration::ZERO, [-0.5, -0.9]),
    ] {
        let (mut bridge, mock) = typed(hold);
        other_way(&mock, &scores);
        let actions = bridge.apply_async_result();
        assert_eq!(preedit(&actions).as_deref(), Some("タスク官僚がそ"));
    }
}

#[test]
fn a_word_the_model_did_not_put_first_is_shown_at_once() {
    for (scores, shown) in [
        ([-5.0, -5.5, -6.0], "タスク完了がそ"),
        ([-5.0, -5.5, -0.5], "タスク官僚がそ"),
    ] {
        let (mut bridge, mock) = bridge_with_mock();
        bridge.cfg.end_hold = Duration::ZERO;
        bridge.cfg.start_hold = Duration::from_millis(300);
        type_str(&mut bridge, "tasukukannryouga");
        answer_scored(&mock, &["タスク完了が", "タスク官僚が"], &[-0.5, -0.9]);
        bridge.apply_async_result();
        type_str(&mut bridge, "so");
        let list = ["タスク官僚がそ", "タスク完了がそ", "タスク感量がそ"];
        answer_scored(&mock, &list, &scores);
        bridge.apply_async_result();
        assert_eq!(bridge.live_preedit(), shown);
        assert_eq!(commits(&bridge.handle_enter().actions), vec![shown]);
    }
}

#[test]
fn kana_do_not_stand_before_the_kanji_they_turned_into() {
    for (first, second, kana, kanji) in [
        ("yozaku", "ra", "ヨザク", ["夜桜", "ヨザクラ"]),
        ("subara", "sii", "すばら", ["素晴らしい", "すばらしい"]),
    ] {
        let (mut bridge, mock) = bridge_with_mock();
        bridge.cfg.end_hold = Duration::ZERO;
        bridge.cfg.start_hold = Duration::from_millis(300);
        type_str(&mut bridge, first);
        answer_scored(&mock, &[kana], &[-0.5]);
        bridge.apply_async_result();
        type_str(&mut bridge, second);
        answer_scored(&mock, &kanji, &[-0.5, -0.9]);
        bridge.apply_async_result();
        assert_eq!(bridge.live_preedit(), kanji[0]);
        assert_eq!(commits(&bridge.handle_enter().actions), vec![kanji[0]]);
    }
}

#[test]
fn the_end_waits_as_long_as_the_setting_says_up_to_half_a_second() {
    let scores = [-0.1, -4.0, -5.0];
    let (bridge, actions) = live_ashitae_analyzed(&scores, true, Some(0));
    assert_eq!(preedit(&actions).as_deref(), Some("明日絵"));
    assert!(bridge.comp.end_reveal.is_none());
    let (bridge, actions) = live_ashitae_analyzed(&scores, true, Some(150));
    assert_eq!(preedit(&actions).as_deref(), Some("明日え"));
    let wait = bridge.end_reveal_for().unwrap();
    assert!(wait <= std::time::Duration::from_millis(150), "{wait:?}");
    let (bridge, _) = live_ashitae_analyzed(&scores, true, Some(900));
    let wait = bridge.end_reveal_for().unwrap();
    assert!(wait > std::time::Duration::from_millis(400), "{wait:?}");
    assert!(wait <= std::time::Duration::from_millis(500), "{wait:?}");
    assert_eq!(crate::config::FrontendCfg::default().end_hold_ms, 400);
}

#[test]
fn the_held_end_starts_after_what_is_shown_converted_already() {
    let (mut bridge, mock) = bridge_with_mock();
    let noun =
        |surface: &str, start: usize, end: usize, reading: &str| crate::engine_client::Word {
            surface: surface.into(),
            start,
            end,
            reading: Some(reading.into()),
            pos: "名詞".into(),
            pos2: "普通名詞".into(),
            ..Default::default()
        };
    mock.state.analyses.borrow_mut().insert(
        "朝日絵".into(),
        vec![noun("朝日", 0, 2, "あさひ"), noun("絵", 2, 3, "え")],
    );
    type_str(&mut bridge, "asahie");
    mock.set_aligned("あさひえ", &["朝日絵"], &[&[0, 0, 3]]);
    assert_eq!(
        preedit(&bridge.apply_async_result()).as_deref(),
        Some("あさひえ")
    );
}

#[test]
fn a_word_with_what_leans_on_it_is_not_held() {
    let (mut bridge, mock) = bridge_with_mock();
    let word = |surface: &str, at: (usize, usize), reading: &str, pos: &str, pos2: &str| {
        crate::engine_client::Word {
            surface: surface.into(),
            start: at.0,
            end: at.1,
            reading: Some(reading.into()),
            pos: pos.into(),
            pos2: pos2.into(),
            ..Default::default()
        }
    };
    mock.state.analyses.borrow_mut().insert(
        "古くない".into(),
        vec![
            word("古く", (0, 2), "ふるく", "形容詞", "一般"),
            word("ない", (2, 4), "ない", "形容詞", "非自立可能"),
        ],
    );
    type_str(&mut bridge, "furukunai");
    mock.set_aligned("ふるくない", &["古くない"], &[&[0, 2, 3, 4]]);
    assert_eq!(
        preedit(&bridge.apply_async_result()).as_deref(),
        Some("古くない")
    );
}

#[test]
fn a_word_shown_converted_in_part_is_held_from_its_start() {
    let (mut bridge, mock) = bridge_with_mock();
    let word = |surface: &str, start: usize, end: usize, reading: &str, pos: &str| {
        crate::engine_client::Word {
            surface: surface.into(),
            start,
            end,
            reading: Some(reading.into()),
            pos: pos.into(),
            ..Default::default()
        }
    };
    mock.state.analyses.borrow_mut().insert(
        "資料を作せ".into(),
        vec![
            word("資料", 0, 2, "しりょう", "名詞"),
            word("を", 2, 3, "を", "助詞"),
            word("作", 3, 4, "さく", "名詞"),
            word("せ", 4, 5, "せ", "助動詞"),
        ],
    );
    mock.state.analyses.borrow_mut().insert(
        "資料を作成".into(),
        vec![
            word("資料", 0, 2, "しりょう", "名詞"),
            word("を", 2, 3, "を", "助詞"),
            word("作成", 3, 5, "さくせい", "名詞"),
        ],
    );
    type_str(&mut bridge, "shiryouwosakuse");
    mock.set_aligned("しりょうをさくせ", &["資料を作せ"], &[&[0, 2, 4, 5, 7]]);
    assert_eq!(
        preedit(&bridge.apply_async_result()).as_deref(),
        Some("資料を作せ")
    );
    type_str(&mut bridge, "i");
    mock.set_aligned("しりょうをさくせい", &["資料を作成"], &[&[0, 2, 4, 5, 7]]);
    assert_eq!(
        preedit(&bridge.apply_async_result()).as_deref(),
        Some("資料をさくせい")
    );
}

#[test]
fn backspace_on_the_held_end_takes_the_last_kana_typed() {
    let (mut bridge, _) = live_ashitae(&[-0.1, -4.0, -5.0]);
    assert_eq!(bridge.live_preedit(), "明日え");
    assert_eq!(preedit(&bridge.handle_backspace().actions).unwrap(), "明日");
    assert_eq!(bridge.composing.hiragana(), "あした");
}

#[test]
fn discard_drops_the_composition_and_a_late_result() {
    let (mut bridge, mock) = converting_kisha();
    assert_eq!(
        bridge.discard(),
        vec![Action::HideCandidates, Action::EndComposition]
    );
    assert!(!bridge.is_active());
    assert_eq!(bridge.context(), "");
    mock.set_result("きしゃのきしゃ", &["記者の記者"]);
    assert!(bridge.apply_async_result().is_empty());
    assert!(bridge.discard().is_empty());
    let out = bridge.handle_char('a');
    assert_eq!(
        out.actions,
        vec![Action::UpdatePreedit { text: "あ".into() }]
    );
}

#[test]
fn select_picks_a_candidate_of_the_open_list() {
    let (mut bridge, _mock) = converting_kisha();
    let out = bridge.handle_select(2);
    assert!(out.consumed);
    assert!(out.actions.contains(&Action::UpdatePreedit {
        text: "記者の汽車".into()
    }));
    // in segment editing it picks the focused segment's candidate (the
    // rest keep the whole candidate picked before, 記者の汽車)
    bridge.handle_move_cursor(1);
    let out = bridge.handle_select(1);
    assert_eq!(segments_shown(&out.actions), (v(&["汽車の", "汽車"]), 0));
    // nothing to pick without a list
    let (mut idle, _mock) = bridge_with_mock();
    assert!(!idle.handle_select(0).consumed);
}

#[test]
fn a_suggestion_clicked_is_the_whole_sentence_with_space_on_the_last_segment() {
    let (mut bridge, _mock) = live_kisha();
    bridge.cfg.live_conversion = false;
    bridge.cfg.space_last_segment = true;
    let at = bridge
        .suggestions()
        .iter()
        .position(|c| c == "汽車の記者")
        .unwrap();
    let out = bridge.handle_select(at);
    assert!(out.consumed);
    assert_eq!(
        commits(&bridge.handle_enter().actions),
        vec!["汽車の記者"],
        "{:?}",
        out.actions
    );
}

/// A suggestion clicked that the list the click opens lacks picks nothing
/// else in it: the list opens as Space opens it (the user dictionary's words
/// for the letters typed, not the engine's list of them).
#[test]
fn a_suggestion_clicked_that_the_conversion_lacks_picks_nothing_else() {
    let (entries, _) = crate::user_dict::parse(
        "xyzw	(xyzw)	名詞
",
    );
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_user_dict(Some(crate::user_dict::UserDict::new(&entries)));
    bridge.cfg.live_conversion = false;
    type_str(&mut bridge, "xyzw");
    // the engine's list of the letters as typed so far
    assert_eq!(mock.dispatched_readings().last().unwrap(), "xyz");
    mock.set_result("xyz", &["xyz", "ｘｙｚ", "XYZ"]);
    bridge.apply_async_result();
    let at = bridge
        .suggestions()
        .iter()
        .position(|c| c == "ｘｙｚ")
        .unwrap();
    let out = bridge.handle_select(at);
    assert!(out.consumed);
    assert_eq!(shown(&out.actions).unwrap(), (v(&["(xyzw)", "xyzw"]), 0));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["(xyzw)"]);
}

#[test]
fn arrows_edit_the_conversion_segment_by_segment() {
    let (mut bridge, mock) = converting_kisha();
    // → enters segment editing on the first segment
    let out = bridge.handle_move_cursor(1);
    assert!(out.consumed);
    assert_eq!(segments_shown(&out.actions), (v(&["記者の", "記者"]), 0));
    let (list, selected, at) = segment_list(&out.actions);
    assert_eq!(list, v(&["記者の", "汽車の", "きしゃの", "キシャノ"]));
    assert_eq!((selected, at), (0, 0));
    // the focused segment's own reading is converted
    assert_eq!(mock.dispatched_readings().last().unwrap(), "きしゃの");
    // → again focuses the second; its window sits after 記者の
    let out = bridge.handle_move_cursor(1);
    assert_eq!(segments_shown(&out.actions), (v(&["記者の", "記者"]), 1));
    let (list, _, at) = segment_list(&out.actions);
    assert_eq!(list, v(&["記者", "汽車", "きしゃ", "キシャ"]));
    assert_eq!(at, 3);
    // Segment jobs are serialized; finishing the first starts the
    // now-focused second, with the first as its left context.
    assert_eq!(mock.answer_last(&["記者の"]).1, "きしゃの");
    bridge.apply_async_result();
    let (context, reading) = mock.answer_last(&["記者", "帰社"]);
    assert_eq!((context.as_str(), reading.as_str()), ("記者の", "きしゃ"));
    let out = bridge.apply_async_result();
    let (list, _, _) = segment_list(&out);
    assert_eq!(list, v(&["記者", "汽車", "帰社", "きしゃ", "キシャ"]));
    // ↓ picks 汽車, Enter commits both segments
    bridge.handle_down();
    assert_eq!(
        bridge.handle_enter().actions[0],
        Action::Commit {
            text: "記者の汽車".into()
        }
    );
}

#[test]
fn segment_editing_cuts_by_the_engines_analysis() {
    let segments_of = |words: Option<Vec<crate::engine_client::Word>>| {
        let (mut bridge, mock) = bridge_with_mock();
        if let Some(w) = words {
            mock.state
                .analyses
                .borrow_mut()
                .insert("申し出る".into(), w);
        }
        type_str(&mut bridge, "moushideru");
        mock.set_aligned("もうしでる", &["申し出る"], &[&[0, 2, 3, 4]]);
        bridge.apply_async_result();
        bridge.handle_space();
        segments_shown(&bridge.handle_move_cursor(1).actions).0
    };
    // the char alignment cuts the compound verb
    assert_eq!(segments_of(None), v(&["申し", "出る"]));
    let word = crate::engine_client::Word {
        surface: "申し出る".into(),
        start: 0,
        end: 4,
        reading: Some("もうしでる".into()),
        pos: "動詞".into(),
        pos2: "一般".into(),
        ..Default::default()
    };
    assert_eq!(segments_of(Some(vec![word])), v(&["申し出る"]));
}

#[test]
fn a_preview_analysis_is_only_used_for_its_text_reading_and_context() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_app_context(Some("明日は"));
    type_str(&mut bridge, "hare");
    mock.set_aligned("はれ", &["晴れ"], &[&[0, 1]]);
    let word = Word {
        surface: "晴れ".into(),
        start: 0,
        end: 2,
        reading: Some("はれ".into()),
        pos: "名詞".into(),
        ..Default::default()
    };
    {
        let mut slot = mock.state.next.borrow_mut();
        let result = slot.as_mut().unwrap();
        result.context = "明日は".into();
        result.first_analysis = Some(vec![word.clone()]);
    }
    bridge.apply_async_result();
    assert_eq!(bridge.analysis("晴れ", "はれ").unwrap()[0], word);
    assert!(mock.state.asked.borrow().is_empty());
    assert!(bridge.analysis("腫れ", "はれ").is_none());
    assert!(bridge.analysis("晴れ", "ばれ").is_none());
    bridge.ctx.context.clear();
    assert!(bridge.analysis("晴れ", "はれ").is_none());
    assert_eq!(mock.state.asked.borrow().len(), 3);
}

#[test]
fn the_analysis_cache_only_evicts_the_oldest_item() {
    let (bridge, mock) = bridge_with_mock();
    for i in 0..65 {
        bridge.remember_analysis(AnalyzeRequest::of(&i.to_string()), Vec::new());
    }
    assert_eq!(bridge.analyses.borrow().len(), 64);
    assert!(bridge.analysis("1", "").is_some());
    assert!(bridge.analysis("64", "").is_some());
    assert!(bridge.analysis("0", "").is_none());
    assert_eq!(mock.state.asked.borrow().len(), 1);
}

#[test]
fn the_analysis_reads_the_conversion_after_the_context_as_typed() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_app_context(Some("仏像"));
    type_str(&mut bridge, "kandeha");
    mock.set_aligned("かんでは", &["館では"], &[&[0, 2, 3]]);
    bridge.apply_async_result();
    bridge.handle_space();
    bridge.handle_move_cursor(1);
    let asked = mock.state.asked.borrow();
    assert!(!asked.is_empty());
    assert!(asked.iter().all(|r| *r
        == crate::engine_client::AnalyzeRequest {
            text: "館では".into(),
            context: "仏像".into(),
            reading: Some("かんでは".into()),
        }));
}

#[test]
fn rapid_segment_moves_do_not_queue_overwritable_jobs() {
    let (mut bridge, mock) = converting_kisha();
    bridge.handle_move_cursor(1);
    let count = mock.state.dispatched.borrow().len();
    for _ in 0..3 {
        bridge.handle_move_cursor(1);
        bridge.handle_move_cursor(-1);
    }
    bridge.handle_move_cursor(1);
    assert_eq!(mock.state.dispatched.borrow().len(), count);
    assert_eq!(bridge.comp.seg_requests.len(), 1);
    // Finishing the first job dispatches the currently focused segment.
    assert_eq!(mock.answer_last(&["記者の"]).1, "きしゃの");
    bridge.apply_async_result();
    assert_eq!(mock.answer_last(&["記者"]).1, "きしゃ");
    bridge.apply_async_result();
    assert!(bridge.comp.seg_requests.is_empty());
}

#[test]
fn a_deferred_segment_continuation_is_dispatched_after_the_current_job() {
    let (mut bridge, mock) = converting_kisha();
    bridge.handle_move_cursor(1);
    mock.answer_last(&["記者の"]);
    bridge.apply_async_result();
    bridge.handle_move_cursor(1); // second segment's conversion is running
    bridge.handle_move_cursor(-1);
    bridge.handle_home_end(true);
    bridge.handle_down(); // defer the first segment's continuation
    assert!(mock.state.continued.borrow().is_empty());
    assert_eq!(mock.answer_last(&["記者"]).1, "きしゃ");
    bridge.apply_async_result();
    assert_eq!(mock.state.continued.borrow().last().unwrap().1, 1);
    assert_eq!(mock.answer_last(&["記者の", "貴社の"]).1, "きしゃの");
    let (list, selected, _) = segment_list(&bridge.apply_async_result());
    assert_eq!(list[selected], "貴社の");
}

#[test]
fn segment_editing_and_forms_keep_the_pending_tail_once() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kishanokishak");
    mock.set_aligned("きしゃのきしゃ", &["記者の記者"], &[&[0, 2, 3, 4, 6]]);
    bridge.apply_async_result();
    bridge.handle_space();
    assert_eq!(
        segments_shown(&bridge.handle_move_cursor(1).actions).0,
        v(&["記者の", "記者k"])
    );
    assert_eq!(
        bridge.handle_enter().actions[0],
        Action::Commit {
            text: "記者の記者k".into()
        }
    );
    let (mut bridge, _) = converted_kasano();
    type_str(&mut bridge, "k");
    bridge.handle_convert_to(Form::HalfAlnum);
    assert_eq!(
        bridge.handle_enter().actions[0],
        Action::Commit {
            text: "kasanok".into()
        }
    );
}

#[test]
fn past_a_segments_last_candidate_come_more_not_the_first() {
    let (mut bridge, mock) = converting_kisha();
    bridge.handle_move_cursor(1);
    mock.answer_last(&["記者の", "帰社の"]);
    let (list, _, _) = segment_list(&bridge.apply_async_result());
    assert_eq!(list.len(), 5);
    for _ in 0..4 {
        bridge.handle_down();
    }
    // ↓ on the last asks for more of the segment's conversion and waits there
    let out = bridge.handle_down();
    assert_eq!(segment_list(&out.actions).1, 4);
    let (req, more) = *mock.state.continued.borrow().last().unwrap();
    assert_eq!(more, 1);
    let (context, reading) = mock.answer_last(&["記者の", "帰社の", "貴社の"]);
    assert_eq!((context.as_str(), reading.as_str()), ("", "きしゃの"));
    assert_eq!(mock.state.dispatched.borrow().last().unwrap().0, req);
    // the first new candidate is selected when it arrives
    let (list, selected, _) = segment_list(&bridge.apply_async_result());
    assert_eq!((list[5].as_str(), selected), ("貴社の", 5));
    // a continuation with nothing new: round to the first, as before
    bridge.handle_down();
    assert_eq!(mock.state.continued.borrow().last().unwrap().1, 2);
    mock.answer_last(&["記者の"]);
    assert_eq!(segment_list(&bridge.apply_async_result()).1, 0);
    // and from then on without asking again
    for _ in 0..5 {
        bridge.handle_down();
    }
    assert_eq!(segment_list(&bridge.handle_down().actions).1, 0);
    assert_eq!(mock.state.continued.borrow().len(), 2);
}

#[test]
fn a_whole_sentence_list_still_goes_round() {
    let (mut bridge, mock) = converting_kisha();
    for _ in 0..5 {
        bridge.handle_down();
    }
    assert!(mock.state.continued.borrow().is_empty());
    assert!(bridge
        .handle_down()
        .actions
        .contains(&Action::UpdatePreedit {
            text: "汽車の記者".into()
        }));
}

#[test]
fn the_lexicon_scores_the_candidates_and_drops_the_near_misses() {
    let table = "続投\tぞくとう\t15.0\tnoun\n続\tぞく\t13.3\tpref\n頭\tとう\t11.0\tnoun\n\
                 続騰\tぞくとう\t17.0\tnoun\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-lexicon-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    type_str(&mut bridge, "zokutou");
    // the engine liked 続頭 and a kanji no word reads (続当) best
    answer_scored(
        &mock,
        &["続頭", "続当", "続投", "続騰"],
        &[-0.5, -5.6, -2.1, -2.5],
    );
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    // 続投 15.0 and 続騰 17.0 by words, 続頭 24.3 by a prefix and a noun:
    // the engine's top 続頭 stays first, 続投 comes next; 続当 (30 for
    // 当) is more than MARGIN above 15.0 and goes
    assert_eq!(list[0], "続頭");
    assert_eq!(list[1], "続投");
    assert!(!list.contains(&"続当".to_string()), "{list:?}");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn what_the_model_scores_near_its_first_stays_whatever_the_lexicon_costs_it() {
    let table = "百\tひゃく\t9.0\tnoun\n回\tかい\t8.0\tsuff\n百回\tひゃっかい\t10.0\tnoun\n";
    let lexicon = crate::lexicon::Lexicon::from_table(table);
    let listed = |score: f32| {
        let mut r = EngineResult {
            reading: "ひゃっかい".into(),
            candidates: v(&["百回", "100回"]),
            scores: vec![-0.1, score],
            ..EngineResult::default()
        };
        super::order_candidates(Some(&lexicon), &mut r);
        r.candidates.contains(&"100回".to_string())
    };
    // 100回 costs far over MARGIN: the lexicon reads no digits as ひゃっ
    assert!(listed(-0.1) && listed(-2.0));
    assert!(!listed(-2.2) && !listed(-6.0));
}

#[test]
fn after_a_number_a_counter_goes_before_a_noun_and_no_name_is_added() {
    let table = "匹\tひき\t12.1\tsuff\n類\tるい\t10.0\tnoun\n塁\tるい\t14.3\tsuff\n\
                 瑠衣\tるい\t17.5\tpropn\n累\tるい\t14.0\tnoun\n日\tにち\t8.0\tsuff\n\
                 日硝\tにち\t19.7\tnoun\n箱\tはこ\t13.1\tsuff\nは\tは\t5.0\tpart\n\
                 子\tこ\t8.0\tnoun\nと\tと\t5.0\tpart\n斗\tと\t9.0\tsuff\n";
    let lexicon = crate::lexicon::Lexicon::from_table(table);
    let listed = |reading: &str, candidates: &[&str]| {
        let mut r = EngineResult {
            reading: reading.into(),
            candidates: v(candidates),
            scores: (0..candidates.len())
                .map(|i| -0.1 - 0.5 * i as f32)
                .collect(),
            ..EngineResult::default()
        };
        super::order_candidates(Some(&lexicon), &mut r);
        r.candidates
    };
    let has = |list: &[String], w: &str| list.contains(&w.to_string());
    let list = listed("1るい", &["1類"]);
    assert_eq!(list[..2], ["1類", "1塁"], "{list:?}");
    assert!(has(&list, "1累") && !has(&list, "1瑠衣"), "{list:?}");
    assert!(has(&listed("るい", &["類"]), "瑠衣"));
    assert_eq!(listed("4がつ1にち", &["4月1日"]), ["4月1日"]);
    assert!(!has(&listed("1にち", &["1日"]), "1日硝"));
    assert_eq!(listed("1はこ", &["1はこ", "1は子"])[0], "1箱");
    assert_eq!(listed("1と", &["1と"])[0], "1と");
}

#[test]
fn a_word_as_usual_in_hiragana_is_listed_in_it_too() {
    let table = "猫\tねこ\t10.0\tnoun\nが\tが\t4.0\tpart\n可愛い\tかわいい\t11.3\tadj\n\
                 かわいい\tかわいい\t11.1\tadj\n寒い\tさむい\t11.1\tadj\n\
                 さむい\tさむい\t16.6\tadj\n多分\tたぶん\t11.3\tadv\n\
                 たぶん\tたぶん\t11.8\tadv\n来る\tくる\t8.0\tverb\n一\tいっ\t6.0\tnoun\n\
                 いっ\tいっ\t6.0\tnoun\nぽん\tぽん\t9.0\tsuff\n朝\tあさ\t9.0\tnoun\n\
                 四日\tよっか\t13.6\tnoun\nよっか\tよっか\t12.7\tverb\n";
    let lexicon = crate::lexicon::Lexicon::from_table(table);
    let listed = |reading: &str, top: &str| {
        let mut r = EngineResult {
            reading: reading.into(),
            candidates: v(&[top]),
            scores: vec![-0.1],
            ..EngineResult::default()
        };
        super::order_candidates(Some(&lexicon), &mut r);
        assert_eq!(r.candidates[0], top);
        r.candidates
    };
    for (reading, top, other, added) in [
        ("ねこがかわいい", "猫が可愛い", "猫がかわいい", true),
        ("たぶんくる", "多分来る", "たぶん来る", true),
        ("たぶんくる", "たぶん来る", "多分来る", true),
        ("ねこがさむい", "猫が寒い", "猫がさむい", false),
    ] {
        let list = listed(reading, top);
        let has = list.contains(&other.to_string());
        assert_eq!(has, added, "{reading} {top}: {list:?}");
    }
    for (a, b, same) in [
        ("猫が可愛い", "猫がかわいい", true),
        ("猫がかわいい", "猫が可愛い", true),
        ("猫が可愛い", "猫が可愛い", false),
        ("朝来るよっか", "朝来る四日", false),
        ("いっぽん", "一ぽん", false),
        ("", "", false),
        ("猫", "", false),
    ] {
        assert_eq!(lexicon.spells_a_word_otherwise(a, b), same, "{a} {b}");
    }
}

#[test]
fn far_fetched_conversions_of_a_phrase_are_not_listed() {
    let table = "画像\tがぞう\t9.0\tnoun\n認識\tにんしき\t9.0\tnoun\n方式\tほうしき\t9.0\tnoun\n\
                 報式\tほうしき\t20.5\tnoun\n方識\tほうしき\t17.0\tnoun\n\
                 動く\tうごく\t9.0\tverb\nように\tように\t5.0\tnoun\n様に\tように\t16.5\tnoun\n\
                 羊に\tように\t17.0\tpropn\n元\tもと\t9.0\tnoun\n種\tたね\t9.0\tnoun\n\
                 元種\tもとたね\t15.0\tnoun\n本多根\tもとたね\t27.5\tpropn\n\
                 検修院\tけんしゅういん\t24.0\tnoun\n研修\tけんしゅう\t7.0\tnoun\n\
                 員\tいん\t6.0\tsuff\n";
    let lexicon = crate::lexicon::Lexicon::from_table(table);
    for (reading, top, other, listed) in [
        (
            "がぞうにんしきほうしき",
            "画像認識方式",
            "画像認識報式",
            true,
        ),
        (
            "がぞうにんしきほうしき",
            "画像認識方式",
            "画像認識方識",
            true,
        ),
        ("うごくように", "動くように", "動く様に", true),
        ("うごくように", "動くように", "動く羊に", false),
        ("もとたね", "元種", "本多根", true),
        ("けんしゅういん", "研修員", "検修院", true),
    ] {
        let mut r = EngineResult {
            reading: reading.into(),
            candidates: v(&[top]),
            scores: vec![-0.1],
            ..EngineResult::default()
        };
        super::order_candidates(Some(&lexicon), &mut r);
        assert_eq!(r.candidates[0], top);
        let has = r.candidates.contains(&other.to_string());
        assert_eq!(has, listed, "{other}: {:?}", r.candidates);
    }
}

#[test]
fn a_live_preview_goes_without_the_lexicons_costs_until_the_idle_makes_the_list() {
    let table = "続投\tぞくとう\t15.0\tnoun\n続\tぞく\t13.3\tpref\n頭\tとう\t11.0\tnoun\n\
                 続騰\tぞくとう\t17.0\tnoun\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-live-lexicon-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_live_conversion(true);
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    type_str(&mut bridge, "zokutou");
    answer_scored(
        &mock,
        &["続頭", "続当", "続投", "続騰"],
        &[-0.5, -5.6, -2.1, -2.5],
    );
    let actions = bridge.apply_async_result();
    // the preview: the engine's first, which the lexicon's order keeps first
    assert!(
        matches!(actions.last(), Some(Action::UpdatePreedit { text }) if text == "続頭"),
        "{actions:?}"
    );
    // the list as the engine ordered it (続当, which the lexicon drops, in),
    // the frontend's timer due at once
    let Phase::Composing { candidates } = &bridge.phase else {
        panic!("not composing")
    };
    assert!(candidates.contains(&"続当".to_string()), "{candidates:?}");
    assert_eq!(bridge.deferred_for(), Some(Duration::ZERO));
    // the idle: the whole list, the preview as it was
    assert!(bridge.tick().is_empty());
    assert!(bridge.deferred_for().is_none_or(|d| d > Duration::ZERO));
    let Phase::Composing { candidates } = &bridge.phase else {
        panic!("not composing")
    };
    assert_eq!(candidates[..2], ["続頭", "続投"]);
    assert!(!candidates.contains(&"続当".to_string()), "{candidates:?}");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_broken_first_candidate_is_mended_before_the_preview_shows_it() {
    let table = "家事\tかじ\t5.0\tnoun\n家\tか\t9.0\tnoun\n事\tじ\t9.0\tnoun\nカ\tか\t20.0\tnoun\n\
                 の\tの\t3.0\tparticle\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-broken-preview-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_live_conversion(true);
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    type_str(&mut bridge, "kajino");
    answer_scored(&mock, &["カ事の", "家事の"], &[-1.3, -2.3]);
    let actions = bridge.apply_async_result();
    assert!(
        matches!(actions.last(), Some(Action::UpdatePreedit { text }) if text == "家事の"),
        "{actions:?}"
    );
    assert!(bridge.tick().is_empty());
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["家事の"]);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_lexicon_conversion_learned_first_shows_at_once() {
    // the learned sentence goes into the list itself: the preview need not
    // wait for the lexicon's conversions at the idle
    let table =
        "大島村\tおおしまむら\t10.0\tnoun\n大島\tおおしま\t8.0\tnoun\n村\tむら\t6.0\tnoun\n";
    let dir = std::env::temp_dir().join(format!(
        "setsuna-bridge-live-learned-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("x.lexicon");
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let cfg = crate::config::LearningCfg::default();
    let mut learning = Learning::at(dir.join("learning.jsonl"), &cfg);
    learning
        .record("おおしまむら", "大島村", "おおしま村")
        .unwrap();
    let convert = |learning: Learning| {
        let (mut bridge, mock) = bridge_with_mock();
        bridge.set_live_conversion(true);
        bridge.set_lexicon(&crate::config::LexiconCfg {
            file: Some(path.to_string_lossy().into_owned()),
        });
        bridge.set_learning(Some(learning));
        type_str(&mut bridge, "oosimamura");
        // the engine gave no 大島村
        answer_scored(&mock, &["おおしま村", "大しま村"], &[-0.5, -1.0]);
        let actions = bridge.apply_async_result();
        assert!(
            matches!(actions.last(), Some(Action::UpdatePreedit { text }) if text == "大島村"),
            "{actions:?}"
        );
        bridge
    };
    // the idle leaves it
    let mut bridge = convert(Learning::at(dir.join("learning.jsonl"), &cfg));
    let actions = bridge.tick();
    assert!(
        !actions
            .iter()
            .any(|a| matches!(a, Action::UpdatePreedit { text } if text != "大島村")),
        "{actions:?}"
    );
    // Space before the idle: the conversion on screen first
    let mut bridge = convert(learning);
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[0], "大島村");
    assert!(list.contains(&"おおしま村".to_string()), "{list:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_reading_of_one_word_lists_the_lexicons_words_the_model_left_out() {
    let table = "研修\tけんしゅう\t9.4\tnoun\n検収\tけんしゅう\t14.6\tnoun\n\
                 献酬\tけんしゅう\t18.2\tnoun\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-words-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    type_str(&mut bridge, "kensyuu");
    answer_scored(&mock, &["研修", "献酬"], &[-0.5, -3.0]);
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    // after the model's and the kana forms, the word it did not give;
    // 献酬 once, where the model put it
    assert_eq!(list, ["研修", "献酬", "けんしゅう", "検収", "ケンシュウ"]);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn dictionary_words_are_listed_with_the_mixed_input_model_loaded() {
    // the installer loads the mixed-input model by default: a reading
    // with no English in it still gets the lexicon's words
    let table = "研修\tけんしゅう\t9.4\tnoun\n検収\tけんしゅう\t14.6\tnoun\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-words-mixed-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let (mut bridge, mock) = mixed_bridge();
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    type_str(&mut bridge, "kensyuu");
    answer_scored(&mock, &["研修"], &[-0.5]);
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert!(list.contains(&"検収".to_string()), "{list:?}");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_kanji_the_lexicon_has_only_in_compounds_is_listed_for_its_reading() {
    let table = "層\tそう\t9.7\tnoun\n総\tそう\t10.0\tpref\n叟\tそう\t28.0\tpropn\n\
                 送金\tそうきん\t11.7\tnoun\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-readings-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    type_str(&mut bridge, "sou");
    bridge.handle_space();
    answer_scored(&mock, &["層", "総"], &[-0.5, -1.0]);
    let (list, _) = shown(&bridge.apply_async_result()).unwrap();
    let at = |k: &str| list.iter().position(|c| c == k);
    assert_eq!(&list[..2], ["層", "総"], "{list:?}");
    assert!(at("送").is_some() && at("売").is_none(), "{list:?}");
    assert!(at("送") < at("叟"), "{list:?}");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_reading_of_one_kana_lists_its_one_char_words() {
    let mut table = String::from("亜\tあ\t12.7\tnoun\n亞\tあ\t16.7\tnoun\n");
    // dearer than WORD_MARGIN above 亜, and a kanji the engine gave
    // that costs more than MARGIN above it
    for (w, cost) in [("阿", 23.0), ("吾", 23.5), ("唖", 24.0), ("我", 30.0)] {
        table.push_str(&format!("{w}\tあ\t{cost}\tnoun\n"));
    }
    table.push_str("娃\tあ\t40.0\tnoun\na\tあ\t26.0\tnoun\n");
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-chars-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(&table, None).unwrap()).unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    type_str(&mut bridge, "a");
    bridge.handle_space();
    answer_scored(&mock, &["亜", "娃"], &[-0.5, -1.0]);
    let list = bridge
        .apply_async_result()
        .iter()
        .find_map(|a| match a {
            Action::ShowCandidates { list, .. } => Some(list.clone()),
            _ => None,
        })
        .unwrap();
    // 娃 is a word of あ and stays though it costs more than MARGIN over
    // 亜; 亞 is in WORD_MARGIN (`word_candidates`), the other words come
    // after it cheapest first, a Latin letter not
    assert_eq!(
        list,
        ["亜", "娃", "あ", "亞", "阿", "吾", "ア", "唖", "我"],
        "{list:?}"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_homophone_of_a_word_in_the_engines_top_is_listed() {
    let table = "研修\tけんしゅう\t9.4\tnoun\n検収\tけんしゅう\t14.6\tnoun\n\
                 担当\tたんとう\t8.0\tnoun\n者\tしゃ\t5.0\tsuff\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-homophone-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    type_str(&mut bridge, "kensyuutantousya");
    answer_scored(&mock, &["研修担当者", "研修担当社"], &[-0.5, -3.0]);
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    // 検収担当者 costs 5.2 more than 研修担当者, within ADDED_OVER
    assert_eq!(list[0], "研修担当者");
    assert!(list.contains(&"検収担当者".to_string()), "{list:?}");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_candidate_with_numbers_in_digits_and_kanji_goes_below_one_in_digits() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "itinitijuujikan");
    bridge.handle_space();
    answer_scored(
        &mock,
        &["一日10時間", "1日10時間", "一日十時間"],
        &[-1.0, -1.5, -2.0],
    );
    let actions = bridge.apply_async_result();
    let list = match &actions[1] {
        Action::ShowCandidates { list, .. } => list.clone(),
        _ => panic!(),
    };
    assert_eq!(list[..2], ["1日10時間", "一日十時間"]);
    let pos = |c: &str| list.iter().position(|x| x == c).unwrap();
    assert!(pos("一日10時間") > pos("一日十時間"), "{list:?}");
}

#[test]
fn a_segment_shown_in_kana_takes_the_kanji_of_its_own_conversion() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "asatte");
    bridge.handle_space();
    mock.answer_last(&["あさって", "朝って"]);
    bridge.apply_async_result();
    bridge.handle_move_cursor(1);
    mock.answer_last(&["あさって", "明後日", "朝って"]);
    let out = bridge.apply_async_result();
    let (list, selected, _) = segment_list(&out);
    assert_eq!(selected, 0);
    assert_eq!(list[..3], v(&["あさって", "朝って", "明後日"]));
}

#[test]
fn a_segment_resized_shows_its_conversion_at_once() {
    let (mut bridge, mock) = converting_kisha();
    for (reading, text) in [
        ("きしゃの", "記者の"),
        ("きしゃ", "汽車"),
        ("のきしゃ", "の帰社"),
    ] {
        mock.state
            .answers
            .borrow_mut()
            .insert(reading.into(), vec![text.into()]);
    }
    bridge.handle_move_cursor(1);
    let out = bridge.handle_resize(-1);
    let (list, selected, _) = segment_list(&out.actions);
    assert_eq!(list[selected], "汽車");
    let texts = bridge.segmented().unwrap().texts();
    assert_eq!(texts, v(&["汽車", "の帰社"]));
    assert!(bridge.comp.seg_requests.is_empty());
}

#[test]
fn past_the_last_candidate_the_next_one_shows_at_once() {
    let (mut bridge, mock) = converting_kisha();
    bridge.handle_move_cursor(1);
    mock.answer_last(&["記者の"]);
    let (list, _, _) = segment_list(&bridge.apply_async_result());
    let mut more = list.clone();
    more.push("喜捨の".into());
    mock.state
        .answers
        .borrow_mut()
        .insert("きしゃの".into(), more);
    let mut out = Vec::new();
    for _ in 0..list.len() {
        out = bridge.handle_down().actions;
    }
    let (list, selected, _) = segment_list(&out);
    assert_eq!(list[selected], "喜捨の");
}

#[test]
fn a_segment_that_cannot_grow_asks_for_its_list_all_the_same() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kisha");
    mock.set_aligned("きしゃ", &["記者"], &[&[0, 1]]);
    bridge.apply_async_result();
    bridge.handle_space();
    mock.state
        .answers
        .borrow_mut()
        .insert("きしゃ".into(), vec!["記者".into(), "汽車".into()]);
    let out = bridge.handle_resize(1);
    let (list, _, _) = segment_list(&out.actions);
    assert!(list.contains(&"汽車".to_string()), "{list:?}");
}

#[test]
fn shift_arrows_resize_and_reconvert() {
    let (mut bridge, mock) = converting_kisha();
    bridge.handle_move_cursor(1);
    // Shift+← gives の to the next segment: both start over as hiragana
    let out = bridge.handle_resize(-1);
    assert_eq!(
        segments_shown(&out.actions),
        (v(&["きしゃ", "のきしゃ"]), 0)
    );
    assert_eq!(mock.dispatched_readings().last().unwrap(), "きしゃ");
    mock.answer_last(&["汽車", "記者"]);
    let out = bridge.apply_async_result();
    assert_eq!(segments_shown(&out).0, v(&["汽車", "のきしゃ"]));
    // then the next stale segment, with the new first one as context
    let (context, reading) = mock.answer_last(&["の記者"]);
    assert_eq!((context.as_str(), reading.as_str()), ("汽車", "のきしゃ"));
    let out = bridge.apply_async_result();
    assert_eq!(segments_shown(&out).0, v(&["汽車", "の記者"]));
}

#[test]
fn a_whole_sentence_result_is_ignored_while_editing_segments() {
    let (mut bridge, mock) = converting_kisha();
    bridge.handle_move_cursor(1);
    mock.set_result("きしゃのきしゃ", &["帰社の記者"]);
    assert!(bridge.apply_async_result().is_empty());
    assert_eq!(
        bridge.handle_enter().actions[0],
        Action::Commit {
            text: "記者の記者".into()
        }
    );
}

#[test]
fn a_segment_edit_is_learned_as_the_sentence_choice() {
    let dir = std::env::temp_dir().join(format!("setsuna-bridge-seg-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("learning.jsonl");
    let (mut bridge, _mock) = converting_kisha();
    bridge.set_learning(Some(Learning::at(
        path.clone(),
        &crate::config::LearningCfg::default(),
    )));
    bridge.handle_move_cursor(1);
    bridge.handle_move_cursor(1);
    bridge.handle_down();
    bridge.handle_enter();
    let log = std::fs::read_to_string(&path).unwrap();
    assert!(log.contains("\"chosen\":\"記者の汽車\""), "{log}");
    assert!(log.contains("\"rejected\":\"記者の記者\""), "{log}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_segment_in_half_width_kana_is_not_learned() {
    let dir = std::env::temp_dir().join(format!("setsuna-bridge-half-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("learning.jsonl");
    for (form, learned) in [
        (Form::HalfKatakana, false),
        (Form::FullAlnum, false),
        (Form::Katakana, true),
    ] {
        let (mut bridge, _mock) = converting_kisha();
        bridge.set_learning(Some(Learning::at(
            path.clone(),
            &crate::config::LearningCfg::default(),
        )));
        bridge.handle_move_cursor(1);
        bridge.handle_move_cursor(1);
        bridge.handle_convert_to(form);
        bridge.handle_enter();
        assert_eq!(path.exists(), learned, "{form:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_segments_list_offers_what_the_user_chose_before() {
    // a choice learned for the sentence applies in a segment's list,
    // each candidate read as the sentence it makes
    let dir =
        std::env::temp_dir().join(format!("setsuna-bridge-seg-learned-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let learned = |chosen: &str, tag: &str| {
        let mut learning = Learning::at(
            dir.join(format!("{tag}.jsonl")),
            &crate::config::LearningCfg::default(),
        );
        learning
            .record("きしゃのきしゃ", chosen, "記者の記者")
            .unwrap();
        learning
    };
    // 帰社 right after the chosen 記者, which stays chosen
    let (mut bridge, mock) = converting_kisha();
    bridge.set_learning(Some(learned("記者の帰社", "after")));
    bridge.handle_move_cursor(1);
    bridge.handle_move_cursor(1);
    mock.answer_last(&["記者の"]);
    bridge.apply_async_result();
    mock.answer_last(&["記者", "帰社"]);
    let out = bridge.apply_async_result();
    let (list, selected, _) = segment_list(&out);
    assert_eq!(list[..3], v(&["記者", "帰社", "汽車"])[..]);
    assert_eq!(selected, 0);
    assert_eq!(segments_shown(&out).0, v(&["記者の", "記者"]));
    bridge.handle_down();
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["記者の帰社"]);
    // one its own conversion lacks goes in all the same
    let (mut bridge, mock) = converting_kisha();
    bridge.set_learning(Some(learned("記者の帰社", "lacking")));
    bridge.handle_move_cursor(1);
    bridge.handle_move_cursor(1);
    mock.answer_last(&["記者の"]);
    bridge.apply_async_result();
    mock.answer_last(&["記者", "汽車"]);
    let out = bridge.apply_async_result();
    let (list, selected, _) = segment_list(&out);
    assert_eq!(list[..3], v(&["記者", "帰社", "汽車"])[..]);
    assert_eq!(selected, 0);
    // a resized segment's new list takes it first
    let (mut bridge, mock) = converting_kisha();
    bridge.set_learning(Some(learned("帰社の記者", "fresh")));
    bridge.handle_move_cursor(1);
    bridge.handle_resize(-1);
    mock.answer_last(&["汽車", "帰社", "記者"]);
    let out = bridge.apply_async_result();
    assert_eq!(segments_shown(&out).0, v(&["帰社", "のきしゃ"]));
    let _ = std::fs::remove_dir_all(&dir);
}

fn commits(actions: &[Action]) -> Vec<String> {
    actions
        .iter()
        .filter_map(|a| match a {
            Action::Commit { text } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

fn preedit(actions: &[Action]) -> Option<String> {
    actions.iter().rev().find_map(|a| match a {
        Action::UpdatePreedit { text } => Some(text.clone()),
        _ => None,
    })
}

/// `kasano` typed and converted, with `n` candidates (候補No1, …: a
/// digit by a Latin letter, which `drop_misread_digits` leaves).
fn converting_many(n: usize) -> (EngineBridge, MockClient) {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    let cands: Vec<String> = (0..n).map(|i| format!("候補No{}", i + 1)).collect();
    let refs: Vec<&str> = cands.iter().map(String::as_str).collect();
    mock.set_result("かさの", &refs);
    bridge.apply_async_result();
    bridge.handle_space();
    (bridge, mock)
}

#[test]
fn function_keys_convert_the_composition_to_a_form() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "tokyo");
    mock.set_result("ときょ", &["時許"]);
    bridge.apply_async_result();
    let out = bridge.handle_convert_to(Form::Katakana);
    assert_eq!(preedit(&out.actions).as_deref(), Some("トキョ"));
    assert!(out.actions.contains(&Action::HideCandidates));
    let out = bridge.handle_convert_to(Form::HalfKatakana);
    assert_eq!(preedit(&out.actions).as_deref(), Some("ﾄｷｮ"));
    // F10 again and again cycles the case
    let out = bridge.handle_convert_to(Form::HalfAlnum);
    assert_eq!(preedit(&out.actions).as_deref(), Some("tokyo"));
    let out = bridge.handle_convert_to(Form::HalfAlnum);
    assert_eq!(preedit(&out.actions).as_deref(), Some("TOKYO"));
    let out = bridge.handle_convert_to(Form::HalfAlnum);
    assert_eq!(preedit(&out.actions).as_deref(), Some("Tokyo"));
    let out = bridge.handle_convert_to(Form::FullAlnum);
    assert_eq!(preedit(&out.actions).as_deref(), Some("ｔｏｋｙｏ"));
    // a late result of the reading does not replace the form
    mock.set_result("ときょ", &["時許"]);
    assert!(bridge.apply_async_result().is_empty());
    // Enter commits it, unlearned
    let out = bridge.handle_enter();
    assert_eq!(commits(&out.actions), vec!["ｔｏｋｙｏ"]);
    assert!(!bridge.is_active());
    // nothing composed: left to the app
    assert!(!bridge.handle_convert_to(Form::Katakana).consumed);
}

fn read_as(mock: &MockClient, text: &str, words: &[(&str, Option<&str>)]) {
    let mut at = 0;
    let words = words
        .iter()
        .map(|&(surface, reading)| {
            let start = at;
            at += surface.chars().count();
            crate::engine_client::Word {
                surface: surface.into(),
                start,
                end: at,
                reading: reading.map(str::to_string),
                pos: "名詞".into(),
                ..Default::default()
            }
        })
        .collect();
    mock.state.analyses.borrow_mut().insert(text.into(), words);
}

#[test]
fn a_selection_is_read_back_and_lists_its_conversions_after_itself() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.space_last_segment = false;
    read_as(&mock, "個々で", &[("個々", Some("ここ")), ("で", None)]);
    let out = bridge.reconvert("個々で");
    assert!(out.consumed);
    assert_eq!(preedit(&out.actions).as_deref(), Some("個々で"));
    assert_eq!(mock.dispatched_readings(), ["ここで"]);
    mock.set_result("ここで", &["ここで", "個々で", "此処で"]);
    let actions = bridge.apply_async_result();
    let (list, selected) = shown(&actions).expect("a list");
    assert_eq!((list[0].as_str(), selected), ("個々で", 0));
    assert!(list.contains(&"此処で".to_string()));
    let at = list.iter().position(|c| c == "ここで").unwrap();
    for _ in 0..at {
        bridge.handle_down();
    }
    assert_eq!(commits(&bridge.handle_enter().actions), ["ここで"]);
    assert!(!bridge.is_active());
}

#[test]
fn escape_puts_the_selected_text_back() {
    let (mut bridge, mock) = bridge_with_mock();
    read_as(&mock, "記者が", &[("記者", Some("きしゃ")), ("が", None)]);
    for step in 0..3 {
        assert!(bridge.reconvert("記者が").consumed);
        mock.set_result("きしゃが", &["汽車が", "記者が"]);
        bridge.apply_async_result();
        if step > 0 {
            bridge.handle_down();
        }
        if step > 1 {
            bridge.handle_backspace();
        }
        assert_eq!(commits(&bridge.handle_escape().actions), ["記者が"]);
        assert!(!bridge.is_active());
    }
    type_str(&mut bridge, "a");
    assert!(commits(&bridge.handle_escape().actions).is_empty());
}

#[test]
fn a_selection_outlives_a_mode_switch_and_what_is_typed_at_its_end() {
    for mode in [InputMode::Katakana, InputMode::HalfKatakana] {
        let (mut bridge, _mock) = bridge_with_mock();
        assert!(bridge.reconvert("カナ").consumed);
        bridge.set_input_mode(mode);
        assert_eq!(commits(&bridge.handle_escape().actions), ["カナ"]);
        assert!(!bridge.is_active());
    }
    for live in [false, true] {
        let (mut bridge, _mock) = bridge_with_mock();
        bridge.cfg.live_conversion = live;
        let out = bridge.reconvert("カナ");
        assert_eq!(preedit(&out.actions).as_deref(), Some("カナ"), "{live}");
        assert_eq!(commits(&bridge.handle_enter().actions), ["カナ"]);
    }
    for steps in 0..2 {
        let (mut bridge, mock) = bridge_with_mock();
        assert!(bridge.reconvert("かなk").consumed);
        mock.set_result("かな", &["仮名", "かな"]);
        bridge.apply_async_result();
        for _ in 0..steps {
            bridge.handle_down();
        }
        let done = commits(&bridge.handle_enter().actions);
        assert_eq!(done, [["かなk", "仮名k"][steps]]);
    }
}

#[test]
fn the_input_mode_is_the_same_after_a_selection_was_translated() {
    for escape in [false, true] {
        let (mut bridge, mock) = bridge_with_mock();
        read_as(&mock, "傘の", &[("傘", Some("かさ")), ("の", None)]);
        mock.state
            .translations
            .borrow_mut()
            .insert("傘の".into(), "of the umbrella".into());
        bridge.set_input_mode(InputMode::Katakana);
        assert!(bridge.translate_selection("傘の").consumed);
        if escape {
            assert_eq!(commits(&bridge.handle_escape().actions), ["傘の"]);
        } else {
            assert_eq!(commits(&bridge.handle_enter().actions), ["of the umbrella"]);
        }
        type_str(&mut bridge, "ka");
        assert_eq!(bridge.live_preedit(), "カ", "{escape}");
    }
}

#[test]
fn history_puts_no_forgotten_candidate_first_and_none_without_strength() {
    for (strength, forget) in [(1.0, false), (1.0, true), (0.0, false)] {
        let dir = std::env::temp_dir().join(format!(
            "setsuna-bridge-history-{}-{strength}-{forget}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let (mut bridge, mock) = bridge_with_mock();
        bridge.cfg.space_last_segment = false;
        let cfg = crate::config::LearningCfg {
            strength,
            ..Default::default()
        };
        bridge.set_learning(Some(Learning::at(dir.join("learning.jsonl"), &cfg)));
        bridge.set_predictor(Some(crate::predict::Predictor::at(
            dir.join("prediction.jsonl"),
        )));
        let convert = |bridge: &mut EngineBridge| {
            type_str(bridge, "kisha");
            answer_scored(&mock, &["記者", "汽車", "貴社"], &[-0.1, -1.0, -1.5]);
            bridge.apply_async_result();
            shown(&bridge.handle_space().actions).unwrap().0
        };
        let at = convert(&mut bridge)
            .iter()
            .position(|c| c == "汽車")
            .unwrap();
        for _ in 0..at {
            bridge.handle_down();
        }
        assert_eq!(commits(&bridge.handle_enter().actions), ["汽車"]);
        let list = convert(&mut bridge);
        assert_eq!(list[0], if strength > 0.0 { "汽車" } else { "記者" });
        if forget {
            let out = bridge.handle_forget_candidate();
            assert_eq!(status(&out.actions), Some("学習を取り消しました"));
            while bridge.is_active() {
                bridge.handle_escape();
            }
            assert_eq!(convert(&mut bridge)[0], "記者");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn a_selection_not_japanese_or_not_read_goes_to_the_app() {
    let (mut bridge, _mock) = bridge_with_mock();
    let long = "あ".repeat(super::LONGEST_SELECTION + 1);
    for text in ["", " ", "hello", "あ\nい", "漢字", long.as_str()] {
        assert!(!bridge.reconvert(text).consumed, "{text}");
        assert!(!bridge.is_active(), "{text}");
    }
    type_str(&mut bridge, "a");
    assert!(!bridge.reconvert("かな").consumed);
}

#[test]
fn a_selection_is_translated_by_the_same_way_in() {
    let (mut bridge, mock) = bridge_with_mock();
    read_as(&mock, "傘の", &[("傘", Some("かさ")), ("の", None)]);
    assert!(!bridge.translate_selection("傘の").consumed);
    mock.state
        .translations
        .borrow_mut()
        .insert("傘の".into(), "of the umbrella".into());
    let out = bridge.translate_selection("傘の");
    assert!(out.consumed);
    assert_eq!(preedit(&out.actions).as_deref(), Some("of the umbrella"));
    assert_eq!(commits(&bridge.handle_escape().actions), ["傘の"]);
    mock.state.translations.borrow_mut().clear();
    mock.state
        .translations
        .borrow_mut()
        .insert("別".into(), "other".into());
    let out = bridge.translate_selection("傘の");
    assert_eq!(preedit(&out.actions).as_deref(), Some("傘の"));
    assert_eq!(status(&out.actions), Some("英訳できませんでした"));
    assert_eq!(commits(&bridge.handle_escape().actions), ["傘の"]);
    mock.state
        .translations
        .borrow_mut()
        .insert("傘の".into(), "of the umbrella".into());
    bridge.translate_selection("傘の");
    assert_eq!(commits(&bridge.handle_enter().actions), ["of the umbrella"]);
}

#[test]
fn translating_a_selection_does_not_wait_for_a_reading_or_lose_its_tail() {
    for text in ["今日は晴れです", "傘の", "かさk"] {
        let (mut bridge, mock) = bridge_with_mock();
        mock.state
            .translations
            .borrow_mut()
            .insert(text.into(), "answer".into());
        for cancel in [true, false] {
            let out = bridge.translate_selection_nonblocking(text);
            assert!(mock.state.asked.borrow().is_empty());
            assert!(out.consumed);
            assert_eq!(preedit(&out.actions).as_deref(), Some(text));
            if cancel {
                assert_eq!(commits(&bridge.handle_enter().actions), [text]);
                assert!(bridge.apply_async_result().is_empty());
            } else {
                assert_eq!(
                    preedit(&bridge.apply_async_result()).as_deref(),
                    Some("answer")
                );
                assert_eq!(commits(&bridge.handle_escape().actions), [text]);
            }
        }
    }
}

#[test]
fn a_nonblocking_translation_times_out_even_if_its_reply_beats_the_timer() {
    for timer_first in [true, false] {
        let (mut bridge, mock) = bridge_with_mock();
        bridge.cfg.translate_wait = Duration::from_millis(250);
        mock.state
            .translations
            .borrow_mut()
            .insert("かさ".into(), "umbrella".into());
        type_str(&mut bridge, "kasa");
        let out = bridge.handle_translate_nonblocking();
        assert_eq!(status(&out.actions), Some("英訳中…"));
        assert!(bridge.deferred_for().unwrap() <= bridge.cfg.translate_wait);
        bridge.comp.translate.as_mut().unwrap().nonblocking_since =
            Some(Instant::now() - Duration::from_millis(300));
        assert_eq!(bridge.deferred_for(), Some(Duration::ZERO));
        let actions = if timer_first {
            bridge.tick()
        } else {
            bridge.apply_async_result()
        };
        assert_eq!(status(&actions), Some("英訳できませんでした"));
        assert!(bridge.apply_async_result().is_empty());
        assert_eq!(bridge.live_preedit(), "かさ");
        assert!(bridge.handle_translate_nonblocking().consumed);
        assert_eq!(
            preedit(&bridge.apply_async_result()).as_deref(),
            Some("umbrella")
        );
    }
}

#[test]
fn the_translate_key_shows_the_conversion_in_english_for_enter_to_commit() {
    let (mut bridge, mock) = bridge_with_mock();
    mock.state
        .translations
        .borrow_mut()
        .insert("傘の".into(), "of the umbrella".into());
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    let out = bridge.handle_translate();
    assert!(out.consumed);
    assert_eq!(preedit(&out.actions).as_deref(), Some("of the umbrella"));
    assert_eq!(mock.state.translated.borrow().as_slice(), ["傘の"]);
    assert_eq!(bridge.shown_form(), Some(Form::English));
    assert!(bridge.handle_translate().actions.is_empty());
    assert_eq!(mock.state.translated.borrow().len(), 1);
    let out = bridge.handle_escape();
    assert_eq!(preedit(&out.actions).as_deref(), Some("かさの"));
    bridge.handle_space();
    bridge.handle_down();
    let out = bridge.handle_translate();
    assert!(out.consumed);
    assert_eq!(
        mock.state.translated.borrow().last().map(String::as_str),
        Some("笠の")
    );
    assert!(out
        .actions
        .iter()
        .any(|a| matches!(a, Action::Status { text } if text == "英訳できませんでした")));
    assert_eq!(bridge.shown_form(), None);
    let out = bridge.handle_up();
    assert!(out.consumed);
    let out = bridge.handle_translate();
    assert_eq!(preedit(&out.actions).as_deref(), Some("of the umbrella"));
    assert_eq!(
        commits(&bridge.handle_enter().actions),
        vec!["of the umbrella"]
    );
    assert!(!bridge.is_active());
    assert!(!bridge.handle_translate().consumed);
}

#[test]
fn nothing_is_translated_ahead_before_the_translate_key_is_used() {
    let (mut bridge, mock) = bridge_with_mock();
    let convert = |bridge: &mut EngineBridge| {
        type_str(bridge, "kasano");
        mock.set_result("かさの", &["傘の", "笠の"]);
        bridge.apply_async_result();
    };
    convert(&mut bridge);
    assert!(bridge.comp.translate_due.is_none());
    bridge.handle_space();
    assert_eq!(bridge.translate_ahead_for(), None);
    bridge.tick();
    assert!(bridge.comp.conversion_ahead.is_none());
    bridge.handle_translate();
    bridge.handle_enter();
    convert(&mut bridge);
    assert!(bridge.comp.translate_due.is_some());
    bridge.handle_enter();
    bridge.translated_at = Instant::now().checked_sub(Duration::from_secs(601));
    assert!(bridge.translated_at.is_some());
    convert(&mut bridge);
    assert!(bridge.comp.translate_due.is_none());
}

#[test]
fn a_pause_has_the_conversion_translated_ahead_for_the_translate_key() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.translated_at = Some(Instant::now());
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    assert!(bridge.deferred_for().is_some());
    bridge.tick();
    assert!(mock.state.ahead.borrow().is_empty());
    bridge.comp.translate_due = Some(Instant::now());
    bridge.tick();
    assert_eq!(mock.state.ahead.borrow().as_slice(), ["傘の"]);
    bridge.tick();
    assert_eq!(mock.state.ahead.borrow().len(), 1);
    bridge.handle_translate();
    assert_eq!(mock.state.translated.borrow().as_slice(), ["傘の"]);

    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    type_str(&mut bridge, "ka");
    bridge.comp.translate_due = Some(Instant::now());
    bridge.tick();
    assert!(mock.state.ahead.borrow().is_empty());

    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.translate_ahead = None;
    bridge.translated_at = Some(Instant::now());
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    assert!(bridge.comp.translate_due.is_none());
}

#[test]
fn a_pause_among_the_candidates_has_the_one_chosen_translated_ahead() {
    fn paused(bridge: &mut EngineBridge) {
        if let Some((_, Some(due))) = &mut bridge.comp.conversion_ahead {
            *due = Instant::now();
        }
        bridge.tick();
    }
    let (mut bridge, mock) = bridge_with_mock();
    bridge.translated_at = Some(Instant::now());
    mock.state
        .translations
        .borrow_mut()
        .insert("傘の".into(), "of the umbrella".into());
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    bridge.handle_space();
    assert_eq!(bridge.translate_ahead_for(), Some(Duration::ZERO));
    bridge.tick();
    assert!(mock.state.ahead.borrow().is_empty());
    assert!(bridge.translate_ahead_for().is_some_and(|d| !d.is_zero()));
    paused(&mut bridge);
    assert_eq!(mock.state.ahead.borrow().as_slice(), ["傘の"]);
    assert_eq!(bridge.translate_ahead_for(), None);
    paused(&mut bridge);
    assert_eq!(mock.state.ahead.borrow().len(), 1);

    bridge.handle_down();
    assert_eq!(bridge.translate_ahead_for(), Some(Duration::ZERO));
    bridge.tick();
    paused(&mut bridge);
    assert_eq!(mock.state.ahead.borrow().as_slice(), ["傘の", "笠の"]);

    bridge.handle_up();
    let out = bridge.handle_translate();
    assert_eq!(preedit(&out.actions).as_deref(), Some("of the umbrella"));
    assert_eq!(bridge.translate_ahead_for(), None);
    paused(&mut bridge);
    assert_eq!(mock.state.ahead.borrow().len(), 2);

    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.translate_ahead = None;
    bridge.translated_at = Some(Instant::now());
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    bridge.handle_space();
    assert_eq!(bridge.translate_ahead_for(), None);
    bridge.tick();
    assert!(bridge.comp.conversion_ahead.is_none());
    assert!(mock.state.ahead.borrow().is_empty());
}

#[test]
fn escape_and_space_leave_a_form_for_the_conversion() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    bridge.handle_convert_to(Form::Katakana);
    // Escape: back to typing, the kana typed shown
    let out = bridge.handle_escape();
    assert_eq!(preedit(&out.actions).as_deref(), Some("かさの"));
    bridge.handle_convert_to(Form::Katakana);
    // Space: the usual candidate window
    let out = bridge.handle_space();
    assert!(out.actions.iter().any(|a| matches!(
        a,
        Action::ShowCandidates { list, .. } if list[0] == "傘の"
    )));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["傘の"]);
}

#[test]
fn shift_letters_convert_with_function_keys_too() {
    let (mut bridge, _mock) = bridge_with_mock();
    bridge.handle_shifted_alpha('N');
    type_str(&mut bridge, "eko");
    let out = bridge.handle_convert_to(Form::Hiragana);
    assert_eq!(preedit(&out.actions).as_deref(), Some("ねこ"));
}

#[test]
fn digits_pick_from_the_open_page_when_enabled() {
    let (mut bridge, _mock) = converting_many(15);
    // off by default: a digit commits and starts typing
    let out = bridge.handle_char('2');
    assert_eq!(commits(&out.actions), vec!["候補No1"]);
    bridge.handle_escape();

    let (mut bridge, _mock) = converting_many(15);
    bridge.set_candidate_paging(9, true);
    // the reading and its katakana are 3rd and 4th
    let out = bridge.handle_char('5');
    assert_eq!(commits(&out.actions), vec!["候補No3"]);
    assert!(!bridge.is_active());

    // on the second page, 1 is the page's first
    let (mut bridge, _mock) = converting_many(15);
    bridge.set_candidate_paging(9, true);
    bridge.handle_page_down();
    let out = bridge.handle_char('1');
    assert_eq!(commits(&out.actions), vec!["候補No8"]);

    // past the list: nothing
    let (mut bridge, _mock) = converting_many(3);
    bridge.set_candidate_paging(9, true);
    let out = bridge.handle_char('6');
    assert!(out.consumed && out.actions.is_empty());
    // typing digits is unaffected
    let (mut bridge, _mock) = bridge_with_mock();
    bridge.set_candidate_paging(9, true);
    type_str(&mut bridge, "1");
    assert!(bridge.is_active());
}

#[test]
fn page_keys_step_by_the_window_page() {
    // 候補No1, 候補No2, かさの, カサノ, 候補No3, …, 候補No12: 14 candidates
    let (mut bridge, _mock) = converting_many(12);
    bridge.set_candidate_paging(5, false);
    bridge.handle_down();
    let out = bridge.handle_page_down();
    assert_eq!(preedit(&out.actions).as_deref(), Some("候補No5"));
    // the last page is short: its last candidate
    bridge.handle_down();
    bridge.handle_down();
    bridge.handle_down();
    let out = bridge.handle_page_down();
    assert_eq!(preedit(&out.actions).as_deref(), Some("候補No12"));
    // and it wraps
    let out = bridge.handle_page_down();
    assert_eq!(preedit(&out.actions).as_deref(), Some("カサノ"));
    let out = bridge.handle_home_end(true);
    assert_eq!(preedit(&out.actions).as_deref(), Some("候補No12"));
    let out = bridge.handle_home_end(false);
    assert_eq!(preedit(&out.actions).as_deref(), Some("候補No1"));
}

#[test]
fn tab_opens_then_steps_through_the_candidates() {
    let (mut bridge, mock) = bridge_with_mock();
    assert!(!bridge.handle_tab(false).consumed);
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    let out = bridge.handle_space();
    assert!(bridge.is_converting());
    assert_eq!(preedit(&out.actions).as_deref(), Some("傘の"));
    let out = bridge.handle_tab(false);
    assert_eq!(preedit(&out.actions).as_deref(), Some("笠の"));
    let out = bridge.handle_tab(true);
    assert_eq!(preedit(&out.actions).as_deref(), Some("傘の"));
}

#[test]
fn caret_edits_show_and_commit_the_kana() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の"]);
    bridge.apply_async_result();
    assert_eq!(bridge.caret(), None);
    let out = bridge.handle_home_end(false);
    assert_eq!(preedit(&out.actions).as_deref(), Some("かさの"));
    assert_eq!(bridge.caret(), Some(0));
    let out = bridge.handle_delete();
    assert_eq!(preedit(&out.actions).as_deref(), Some("さの"));
    bridge.handle_move_cursor(1);
    assert_eq!(bridge.caret(), Some(1));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["さの"]);
    // Delete of the last char ends the composition
    type_str(&mut bridge, "a");
    bridge.handle_move_cursor(-1);
    let out = bridge.handle_delete();
    assert_eq!(out.actions, vec![Action::EndComposition]);
    assert!(!bridge.is_active());
}

#[test]
fn space_widths() {
    let (mut bridge, _mock) = bridge_with_mock();
    assert!(!bridge.handle_space().consumed);
    assert_eq!(
        commits(&bridge.handle_shift_space().actions),
        vec!["\u{3000}"]
    );
    // composing: Shift+Space converts like Space
    type_str(&mut bridge, "ka");
    bridge.handle_shift_space();
    assert!(bridge.is_converting());
}

#[test]
fn space_types_a_full_width_space_when_it_is_set_to() {
    let (mut bridge, _mock) = bridge_with_mock();
    bridge.cfg.full_width_space = true;
    assert!(bridge.space_is_full_width());
    assert_eq!(commits(&bridge.handle_space().actions), vec!["\u{3000}"]);
    assert!(!bridge.handle_shift_space().consumed);
    bridge.input_mode = InputMode::HalfAlnum;
    assert!(!bridge.handle_space().consumed);
    bridge.input_mode = InputMode::Hiragana;
    type_str(&mut bridge, "ka");
    bridge.handle_space();
    assert!(bridge.is_converting());
}

#[test]
fn escape_goes_back_to_the_live_conversion_when_it_is_set_not_to_show_the_kana() {
    let (mut bridge, _) = converted_kasano();
    bridge.cfg.escape_to_kana = false;
    bridge.handle_space();
    let out = bridge.handle_escape();
    assert_eq!(preedit(&out.actions).as_deref(), Some("傘の"));
    let out = bridge.handle_escape();
    assert_eq!(out.actions, vec![Action::EndComposition]);
    assert!(!bridge.is_active());

    let (mut bridge, _) = converted_kasano();
    bridge.handle_space();
    let out = bridge.handle_escape();
    assert_eq!(preedit(&out.actions).as_deref(), Some("かさの"));
    assert!(bridge.is_active());
}

#[test]
fn without_live_conversion_the_kana_stays_and_conversions_are_suggested() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_live_conversion(false);
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    let actions = bridge.apply_async_result();
    assert_eq!(preedit(&actions).as_deref(), Some("かさの"));
    assert_eq!(bridge.suggestions()[..2], ["傘の", "笠の"]);
    // a stale list (for a shorter reading) is not suggested
    type_str(&mut bridge, "k");
    assert!(
        !bridge.suggestions().is_empty(),
        "pending romaji keeps them"
    );
    type_str(&mut bridge, "a");
    assert!(bridge.suggestions().is_empty());
    bridge.handle_backspace();
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    // Enter commits the kana shown
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["かさの"]);

    // a click on a suggestion opens the conversion on it
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    let out = bridge.handle_select(1);
    assert!(bridge.is_converting());
    assert_eq!(preedit(&out.actions).as_deref(), Some("笠の"));
    assert!(bridge.suggestions().is_empty());
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["笠の"]);

    // ↓ opens it too
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    bridge.handle_down();
    assert!(bridge.is_converting());
}

#[test]
fn live_conversion_suggests_nothing() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の"]);
    let actions = bridge.apply_async_result();
    assert_eq!(preedit(&actions).as_deref(), Some("傘の"));
    assert!(bridge.suggestions().is_empty());
}

/// A fresh directory under the temp dir for a test's files.
fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("setsuna-bridge-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn ctrl_delete_on_a_prediction_forgets_it_not_the_learning() {
    // the crash: 傘の下 learned over 笠の下 and predicted, Tab on かさの,
    // Ctrl+Delete; the learned word 傘 made the learning's forget succeed
    // and the one-prediction list was emptied, then indexed
    let dir = temp_dir("forget-prediction");
    let (mut bridge, mock) = bridge_with_mock();
    let cfg = crate::config::LearningCfg::default();
    bridge.set_learning(Some(Learning::at(dir.join("learning.jsonl"), &cfg)));
    bridge.set_hidden(Some(crate::hidden::Hidden::at(dir.join("hidden.jsonl"))));
    bridge.set_predictor(Some(crate::predict::Predictor::at(
        dir.join("prediction.jsonl"),
    )));
    let convert = |bridge: &mut EngineBridge| {
        type_str(bridge, "kasanoshita");
        mock.set_result("かさのした", &["笠の下", "傘の下"]);
        bridge.apply_async_result();
        bridge.handle_space()
    };
    for _ in 0..2 {
        let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
        for _ in 0..list.iter().position(|c| c == "傘の下").unwrap() {
            bridge.handle_down();
        }
        assert_eq!(commits(&bridge.handle_enter().actions), vec!["傘の下"]);
    }
    type_str(&mut bridge, "kasano");
    let out = bridge.handle_down();
    assert_eq!(shown(&out.actions).unwrap().0, v(&["傘の下"]));
    let out = bridge.handle_forget_candidate();
    assert!(out.consumed);
    assert!(out.actions.contains(&Action::HideCandidates));
    assert_eq!(preedit(&out.actions).as_deref(), Some("かさの"));
    assert!(!bridge.is_converting() && bridge.is_active());
    // predicted no more, here and in a new predictor of the file
    assert!(bridge.predictions().is_empty());
    let mut again = crate::predict::Predictor::at(dir.join("prediction.jsonl"));
    assert!(again.complete("かさの", "", 3).is_empty());
    // the learning and the hidden candidates are as they were
    assert!(!dir.join("hidden.jsonl").exists());
    bridge.handle_escape();
    let (list, _) = shown(&convert(&mut bridge).actions).unwrap();
    assert_eq!(list[0], "傘の下");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ctrl_delete_keeps_a_lists_last_candidate_learned_or_not() {
    let dir = temp_dir("forget-one");
    let (mut bridge, _mock) = bridge_with_mock();
    let cfg = crate::config::LearningCfg::default();
    let mut learning = Learning::at(dir.join("learning.jsonl"), &cfg);
    learning.record("かさの", "傘の", "笠の").unwrap();
    bridge.set_learning(Some(learning));
    bridge.set_hidden(Some(crate::hidden::Hidden::at(dir.join("hidden.jsonl"))));
    type_str(&mut bridge, "kasano");
    let one = |bridge: &mut EngineBridge, text: &str| {
        bridge.comp.list_reading = "かさの".into();
        bridge.phase = Phase::Converting {
            candidates: v(&[text]),
            selected: 0,
            seg: None,
        };
    };
    // learned: the learning goes, the candidate stays shown
    one(&mut bridge, "傘の");
    let out = bridge.handle_forget_candidate();
    assert_eq!(status(&out.actions), Some("学習を取り消しました"));
    assert!(bridge.is_converting());
    assert_eq!(bridge.current_list(), v(&["傘の"]));
    // not learned: it cannot go
    one(&mut bridge, "笠の");
    let out = bridge.handle_forget_candidate();
    assert_eq!(status(&out.actions), Some("この候補は非表示にできません"));
    assert_eq!(bridge.current_list(), v(&["笠の"]));
    assert!(!dir.join("hidden.jsonl").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn escape_shows_the_kana_then_clears() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    // the conversion shown: the kana typed
    let out = bridge.handle_escape();
    assert_eq!(
        out.actions,
        vec![Action::UpdatePreedit {
            text: "かさの".into()
        }]
    );
    assert!(bridge.is_active());
    // a late result does not bring the conversion back
    mock.set_result("かさの", &["傘の"]);
    assert!(bridge.apply_async_result().is_empty());
    // Escape again clears
    assert_eq!(bridge.handle_escape().actions, vec![Action::EndComposition]);
    assert!(!bridge.is_active());

    // Enter on the kana commits the kana
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    bridge.handle_escape();
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["かさの"]);

    // Space converts again, at once
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    bridge.handle_escape();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[0], "傘の");
    // from the candidate window: the kana, then cleared
    let out = bridge.handle_escape();
    assert!(out.actions.contains(&Action::HideCandidates));
    assert_eq!(preedit(&out.actions).as_deref(), Some("かさの"));
    assert_eq!(bridge.handle_escape().actions, vec![Action::EndComposition]);

    // typing on converts again
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の", "笠の"]);
    bridge.apply_async_result();
    bridge.handle_escape();
    type_str(&mut bridge, "de");
    mock.set_result("かさので", &["傘ので"]);
    assert_eq!(
        preedit(&bridge.apply_async_result()).as_deref(),
        Some("傘ので")
    );
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["傘ので"]);

    // the kana shown already: one Escape clears
    type_str(&mut bridge, "ka");
    assert_eq!(bridge.handle_escape().actions, vec![Action::EndComposition]);
}

#[test]
fn the_app_ending_the_composition_drops_it_whole() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の"]);
    bridge.apply_async_result();
    bridge.handle_space();
    let actions = bridge.cancel();
    assert_eq!(
        actions,
        vec![Action::HideCandidates, Action::EndComposition]
    );
    assert!(!bridge.is_active());
    assert!(bridge.cancel().is_empty());
}

#[test]
fn space_on_letters_the_user_dictionary_reads_lists_its_words() {
    let (entries, skipped) =
        crate::user_dict::parse("w\t(笑)\t名詞\nｗ\t（ｗ）\t名詞\nわ\t輪\t名詞\n");
    assert!(skipped.is_empty());
    let dict = || Some(crate::user_dict::UserDict::new(&entries));
    // romaji input: w is pending romaji, no kana
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_user_dict(dict());
    bridge.handle_char('w');
    let out = bridge.handle_space();
    assert_eq!(shown(&out.actions).unwrap().0, v(&["(笑)", "（ｗ）", "w"]));
    assert_eq!(preedit(&out.actions).as_deref(), Some("(笑)"));
    // nothing typed is left after it
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["(笑)"]);
    assert!(!bridge.is_active());
    // the input as typed is offered too
    bridge.handle_char('w');
    bridge.handle_space();
    bridge.handle_down();
    bridge.handle_down();
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["w"]);
    // a reading of one kana still converts as one
    type_str(&mut bridge, "wa");
    bridge.handle_space();
    mock.set_result("わ", &["わ", "和"]);
    let (list, _) = shown(&bridge.apply_async_result()).unwrap();
    assert_eq!(list[0], "輪");
    bridge.handle_escape();
    bridge.handle_escape();
    // letters it has no reading for: as before
    bridge.handle_char('x');
    assert_eq!(commits(&bridge.handle_space().actions), vec!["x"]);

    // mixed input: no space typed after it
    let (mut bridge, _mock) = mixed_bridge();
    bridge.set_user_dict(dict());
    bridge.handle_char('w');
    let out = bridge.handle_space();
    assert!(bridge.is_converting());
    assert_eq!(shown(&out.actions).unwrap().0[0], "(笑)");
}

#[test]
fn every_user_word_of_the_other_reading_is_offered() {
    // yoro read as English (after an English sentence): the dictionary's
    // ten words for よろ come with the reading every letter as romaji,
    // past the five candidates that reading gives otherwise
    let (mut bridge, mock) = mixed_bridge();
    let words: Vec<String> = (0..10).map(|i| format!("語{i}")).collect();
    let text: String = words.iter().map(|w| format!("よろ\t{w}\t名詞\n")).collect();
    let (entries, _) = crate::user_dict::parse(&text);
    bridge.set_user_dict(Some(crate::user_dict::UserDict::new(&entries)));
    bridge.phase = Phase::Converting {
        candidates: v(&["yoro"]),
        selected: 0,
        seg: None,
    };
    bridge.comp.alt = Some(AltList {
        reading: Some("よろ".into()),
        req_id: Some(7),
        awaited: false,
        candidates: Vec::new(),
        main: v(&["yoro"]),
        ends_english: false,
        typed: "yoro".into(),
        typed_early: false,
        user_words: Vec::new(),
    });
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id: 7,
        reading: "よろ".into(),
        candidates: v(&["余呂", "世路", "夜路", "四路", "代ろ", "与呂"]),
        ..Default::default()
    });
    let (list, _) = shown(&bridge.apply_async_result()).unwrap();
    for w in &words {
        assert!(list.contains(w), "{w} not in {list:?}");
    }
    // they come first of the other reading's, right after the main top
    assert_eq!(list[..4], v(&["yoro", "語0", "語1", "語2"])[..]);
    // and the others are cut as before
    let others = list
        .iter()
        .filter(|c| !words.contains(c) && *c != "yoro")
        .count();
    assert_eq!(others, ALT_MAX);
}

#[test]
fn the_other_readings_late_list_leaves_a_form_shown() {
    // the other reading's list came after its wait and F7 was pressed
    // first: the katakana form stays what Enter commits
    let (mut bridge, mock) = mixed_bridge();
    type_str(&mut bridge, "yoro");
    bridge.phase = Phase::Converting {
        candidates: v(&["yoro"]),
        selected: 0,
        seg: None,
    };
    bridge.comp.alt = Some(AltList {
        reading: Some("よろ".into()),
        req_id: Some(7),
        awaited: false,
        candidates: Vec::new(),
        main: v(&["yoro"]),
        ends_english: false,
        typed: "yoro".into(),
        typed_early: false,
        user_words: Vec::new(),
    });
    let out = bridge.handle_convert_to(Form::Katakana);
    let form = preedit(&out.actions).expect("a form shown");
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id: 7,
        reading: "よろ".into(),
        candidates: v(&["余呂", "世路"]),
        ..Default::default()
    });
    assert!(shown(&bridge.apply_async_result()).is_none());
    assert_eq!(commits(&bridge.handle_enter().actions), vec![form]);
}

#[test]
fn a_shortcut_word_stays_out_of_the_preedit_of_a_longer_reading() {
    let (mut bridge, mock) = bridge_with_mock();
    let (entries, _) = crate::user_dict::parse("じゅうしょ\t東京都千代田区1-1\t短縮よみ\n");
    bridge.set_user_dict(Some(crate::user_dict::UserDict::new(&entries)));
    type_str(&mut bridge, "juusho");
    mock.set_result("じゅうしょ", &["住所", "じゅうしょ"]);
    // the whole reading shows it, and Enter would commit it
    assert_eq!(
        preedit(&bridge.apply_async_result()).as_deref(),
        Some("東京都千代田区1-1")
    );
    // typed on, the conversion before the kana is the model's, not it
    // (while a letter is pending the reading is still its own)
    bridge.handle_char('w');
    assert_eq!(
        preedit(&bridge.handle_char('o').actions).as_deref(),
        Some("住所を")
    );
    // deleted back to it, it shows again
    assert_eq!(
        preedit(&bridge.handle_backspace().actions).as_deref(),
        Some("東京都千代田区1-1")
    );
    assert_eq!(
        commits(&bridge.handle_enter().actions),
        vec!["東京都千代田区1-1"]
    );
}

/// `傘をyoro` converting, `yoro` the English of mixed input, cut at
/// the を: two segments, the first focused.
fn editing_an_english_segment() -> (EngineBridge, MockClient) {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.comp.list_reading = "かさをyoro".into();
    bridge
        .comp
        .list_starts
        .insert("傘をyoro".into(), vec![0, 2, 3, 4, 5, 6]);
    bridge.phase = Phase::Converting {
        candidates: v(&["傘をyoro"]),
        selected: 0,
        seg: None,
    };
    let (texts, _) = segments_shown(&bridge.handle_move_cursor(1).actions);
    assert_eq!(texts, v(&["傘を", "yoro"]));
    (bridge, mock)
}

#[test]
fn an_english_segment_offers_its_letters_read_as_romaji() {
    let (mut bridge, mock) = editing_an_english_segment();
    let (list, _, _) = segment_list(&bridge.handle_move_cursor(1).actions);
    assert_eq!(list, v(&["yoro", "よろ", "ヨロ"]));
    // the first segment's conversion, then the English one's, then
    // that of its letters as romaji
    mock.answer_last(&["傘を", "笠を"]);
    bridge.apply_async_result();
    assert_eq!(mock.dispatched_readings().last().unwrap(), "yoro");
    mock.answer_last(&["yoro"]);
    bridge.apply_async_result();
    let (context, reading) = mock.answer_last(&["余呂", "よろ"]);
    assert_eq!((context.as_str(), reading.as_str()), ("傘を", "よろ"));
    let (list, selected, _) = segment_list(&bridge.apply_async_result());
    assert_eq!(list, v(&["yoro", "よろ", "ヨロ", "余呂"]));
    assert_eq!(selected, 0);
    bridge.handle_down();
    bridge.handle_down();
    bridge.handle_down();
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["傘を余呂"]);
}

#[test]
fn function_keys_convert_the_focused_segment_only() {
    let (mut bridge, _mock) = editing_an_english_segment();
    bridge.handle_move_cursor(1);
    let out = bridge.handle_convert_to(Form::Katakana);
    assert_eq!(segments_shown(&out.actions).0, v(&["傘を", "ヨロ"]));
    assert!(bridge.is_converting());
    // F10 again and again cycles the case
    let out = bridge.handle_convert_to(Form::HalfAlnum);
    assert_eq!(segments_shown(&out.actions).0, v(&["傘を", "yoro"]));
    let out = bridge.handle_convert_to(Form::HalfAlnum);
    assert_eq!(segments_shown(&out.actions).0, v(&["傘を", "YORO"]));
    // the other segment by its kana and romaji
    bridge.handle_move_cursor(-1);
    let out = bridge.handle_convert_to(Form::FullAlnum);
    assert_eq!(segments_shown(&out.actions).0, v(&["ｋａｓａｗｏ", "YORO"]));
    let out = bridge.handle_convert_to(Form::Hiragana);
    assert_eq!(segments_shown(&out.actions).0, v(&["かさを", "YORO"]));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["かさをYORO"]);
}

#[test]
fn no_client_degrades_to_raw_hiragana() {
    // With no backend the bridge must still accept input and render a
    // raw-kana preedit rather than panic.
    let mut bridge = EngineBridge::new(None);
    type_str(&mut bridge, "ka");
    let outcome = bridge.handle_char('n');
    assert!(outcome.consumed);
    assert_eq!(
        outcome.actions,
        vec![Action::UpdatePreedit {
            text: "かn".into()
        }]
    );
}

#[test]
fn space_on_digits_lists_their_dates_first_before_the_engine_answers() {
    let (mut bridge, _mock) = bridge_with_mock();
    type_str(&mut bridge, "1001");
    let (list, selected) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(selected, 0);
    assert_eq!(
        list[..6],
        v(&["1001", "10月1日", "10/1", "10/01", "10:01", "10時1分"])[..]
    );
    assert!(list.contains(&"千一".to_string()));
    // two digits: their forms at once, no date
    let (mut bridge, _mock) = bridge_with_mock();
    type_str(&mut bridge, "10");
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[..3], v(&["10", "１０", "十"])[..]);
}

fn voicing_bridge() -> (EngineBridge, MockClient) {
    let (mut bridge, mock) = bridge_with_mock();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
    bridge.set_mixed(
        Some(std::sync::Arc::new(
            crate::mixed::MixedModel::load(&dir).unwrap(),
        )),
        &crate::config::default_symbol_map(),
        crate::mixed::Casing::default(),
    );
    (bridge, mock)
}

#[test]
fn zu_for_du_converts_as_du_and_the_reading_typed_comes_too() {
    let (mut bridge, mock) = voicing_bridge();
    type_str(&mut bridge, "kizuitara");
    assert_eq!(mock.dispatched_readings().last().unwrap(), "きづいたら");
    mock.set_result("きづいたら", &["気づいたら", "気付いたら"]);
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[0], "気づいたら");
    // the reading as typed, its candidates after the first
    assert_eq!(mock.dispatched_readings().last().unwrap(), "きずいたら");
    mock.set_result("きずいたら", &["築いたら", "きずいたら"]);
    let (list, selected) = shown(&bridge.apply_async_result()).unwrap();
    assert_eq!((list[0].as_str(), selected), ("気づいたら", 0));
    assert!(list.contains(&"築いたら".to_string()), "{list:?}");

    // no word as typed (つずく): converted as つづく, alone
    let (mut bridge, mock) = voicing_bridge();
    type_str(&mut bridge, "tuzuku");
    assert_eq!(mock.dispatched_readings().last().unwrap(), "つづく");
    mock.set_result("つづく", &["続く", "つづく"]);
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[0], "続く");
    assert_eq!(mock.dispatched_readings().last().unwrap(), "つづく");

    // both in use (築く, 気づく): converted as typed, the other offered
    let (mut bridge, mock) = voicing_bridge();
    type_str(&mut bridge, "kizuku");
    assert_eq!(mock.dispatched_readings().last().unwrap(), "きずく");
    mock.set_result("きずく", &["築く"]);
    bridge.apply_async_result();
    bridge.handle_space();
    assert_eq!(mock.dispatched_readings().last().unwrap(), "きづく");

    // off with typo correction
    let (mut bridge, mock) = voicing_bridge();
    bridge.composing.set_voicing(false);
    type_str(&mut bridge, "tuzuku");
    assert_eq!(mock.dispatched_readings().last().unwrap(), "つずく");
}

fn type_at(bridge: &mut EngineBridge, keys: &[(&str, u32)]) {
    let mut at = u32::MAX - 500;
    for (key, after) in keys {
        for (i, c) in key.chars().enumerate() {
            at = at.wrapping_add(if i == 0 { *after } else { 90 });
            bridge.key_came_at(at);
            bridge.handle_char(c);
        }
    }
}

#[test]
fn of_two_keys_hit_together_the_extra_one_is_left_out() {
    for (keys, want) in [
        (&[("soreru", 90), ("0", 90), ("-", 0)][..], "それるー"),
        (&[("soreru", 90), ("-", 90), ("0", 15)], "それるー"),
        (
            &[("parame", 90), ("-", 156), ("0", 32), ("ta", 90)],
            "ぱらめーた",
        ),
        (&[("dakena", 90), (",", 90), (".", 16)], "だけな、"),
        (&[("dakena", 90), (".", 90), (",", 0)], "だけな。"),
        (&[("bendasi", 90), ("m", 90), (",", 15)], "べんだし、"),
        (
            &[("intanetto", 90), ("f", 90), ("g", 0), ("a", 90)],
            "いんたねっとが",
        ),
        (
            &[("intanetto", 90), ("g", 90), ("f", 0), ("a", 90)],
            "いんたねっとが",
        ),
        (
            &[("ki", 90), ("t", 90), ("r", 0), ("eiruyo", 90)],
            "きているよ",
        ),
    ] {
        let (mut bridge, _) = voicing_bridge();
        type_at(&mut bridge, keys);
        assert_eq!(bridge.composing.full_reading(), want, "{keys:?}");
    }
}

#[test]
fn keys_typed_one_after_the_other_are_all_kept() {
    for (keys, want) in [
        (
            &[("reberu", 90), ("0", 90), ("-", 60), ("5", 90)][..],
            "れべる0-5",
        ),
        (&[("era-", 90), ("0", 40), ("ken", 90)], "えらー0けん"),
        (&[("reberu", 0), ("0", 0), ("-", 0)], "れべる0-"),
        (
            &[("so", 90), ("k", 90), ("o", 0), ("madedesu", 90)],
            "そこまでです",
        ),
        (
            &[("so", 90), ("s", 90), ("a", 15), ("kudesu", 90)],
            "そさくです",
        ),
        (
            &[("intanetto", 90), ("f", 90), ("g", 32), ("a", 90)],
            "いんたねっとfが",
        ),
    ] {
        let (mut bridge, _) = voicing_bridge();
        type_at(&mut bridge, keys);
        assert_eq!(bridge.composing.full_reading(), want, "{keys:?}");
    }
    for each in [5, 15, 20, 25, 32] {
        let (mut bridge, _) = voicing_bridge();
        let mut at = 0;
        for c in "reberu0-".chars() {
            at += each;
            bridge.key_came_at(at);
            bridge.handle_char(c);
        }
        assert_eq!(bridge.composing.full_reading(), "れべる0-", "{each} ms");
    }
    let (mut bridge, _) = voicing_bridge();
    bridge.cfg.typo_correction = false;
    type_at(&mut bridge, &[("soreru", 90), ("0", 90), ("-", 0)]);
    assert_eq!(bridge.composing.full_reading(), "それる0-");
}

#[test]
fn a_mark_that_comes_as_a_mark_is_one_of_two_keys_too() {
    for (before, marks, want) in [
        ("souda", &["。", "、"][..], "そうだ。"),
        ("soudam", &["、"], "そうだ、"),
    ] {
        let (mut bridge, _) = voicing_bridge();
        type_at(&mut bridge, &[(before, 90)]);
        let mut at = (u32::MAX - 500).wrapping_add(90 * before.len() as u32);
        if marks.len() == 2 {
            at = at.wrapping_add(90);
        }
        for mark in marks {
            bridge.key_came_at(at);
            bridge.handle_punctuation(mark);
        }
        assert_eq!(bridge.composing.full_reading(), want);
    }
}

#[test]
fn a_pair_that_reads_well_either_way_is_kept() {
    let (mut bridge, _) = voicing_bridge();
    type_at(
        &mut bridge,
        &[("intanetto", 90), ("h", 90), ("g", 0), ("a", 90)],
    );
    assert_eq!(bridge.composing.full_reading(), "いんたねっとhが");
}

#[test]
fn a_key_taken_back_leaves_no_pair_behind() {
    let (mut bridge, _) = voicing_bridge();
    type_at(&mut bridge, &[("intanetto", 90), ("h", 90), ("g", 0)]);
    bridge.handle_backspace();
    bridge.handle_backspace();
    type_at(&mut bridge, &[("ga", 90)]);
    assert_eq!(bridge.composing.full_reading(), "いんたねっとが");
}

#[test]
fn a_stray_letter_does_not_turn_the_text_converted_back_to_kana() {
    let (mut bridge, mock) = voicing_bridge();
    let drawn = |actions: &[Action]| {
        actions.iter().rev().find_map(|a| match a {
            Action::UpdatePreedit { text } => Some(text.clone()),
            _ => None,
        })
    };
    type_str(&mut bridge, "souryouga");
    mock.set_result("そうりょうが", &["送料が", "総量が"]);
    bridge.apply_async_result();
    type_str(&mut bridge, "bakja");
    let reading = mock.dispatched_readings().last().unwrap().clone();
    assert_eq!(reading, "そうりょうがばkじゃ");
    mock.set_result(&reading, &["送料がばっか", "総量がバッカ"]);
    let out = bridge.apply_async_result();
    assert_eq!(drawn(&out).as_deref(), Some("送料がばkじゃ"));
    bridge.finish_list_now(false);
    assert_eq!(bridge.live_preedit(), "送料がばkじゃ");
    assert_eq!(
        commits(&bridge.handle_enter().actions),
        vec!["送料がばkじゃ"]
    );

    // the engine's own choice of kana stays
    type_str(&mut bridge, "souryouga");
    mock.set_result("そうりょうが", &["送料が"]);
    bridge.apply_async_result();
    type_str(&mut bridge, "bakja");
    mock.set_result(&reading, &["そうりょうがばkじゃ"]);
    let out = bridge.apply_async_result();
    assert_eq!(drawn(&out).as_deref(), Some("そうりょうがばkじゃ"));

    // a conversion that has the letter is shown as it is
    mock.set_result(&reading, &["総量が場kじゃ", "送料がばっか"]);
    let out = bridge.apply_async_result();
    assert_eq!(drawn(&out).as_deref(), Some("総量が場kじゃ"));
}

#[test]
fn a_shift_released_a_key_late_offers_the_reading_put_right() {
    // issue #6: IMENo stays English as typed (capitals are), and the
    // reading with the N as romaji is converted next to it
    let (mut bridge, mock) = voicing_bridge();
    type_str(&mut bridge, "IMENotsukaikata");
    assert_eq!(
        mock.dispatched_readings().last().unwrap(),
        "IMENおつかいかた"
    );
    mock.set_result(
        "IMENおつかいかた",
        &[
            "IMENお使い方",
            "IMENお使いかた",
            "IMEN御使い方",
            "IMENおつかいかた",
        ],
    );
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[0], "IMENお使い方");
    assert_eq!(
        mock.dispatched_readings().last().unwrap(),
        "IMEのつかいかた"
    );
    mock.set_result("IMEのつかいかた", &["IMEの使い方", "IMEの使いかた"]);
    // its first right after the first three as typed, which stays chosen
    let (list, selected) = shown(&bridge.apply_async_result()).unwrap();
    assert_eq!((list[0].as_str(), selected), ("IMENお使い方", 0));
    assert_eq!(list[3], "IMEの使い方", "{list:?}");

    // ending in English: Space types a space, Space again converts,
    // the reading put right before every letter as romaji (いめの)
    let (mut bridge, mock) = voicing_bridge();
    type_str(&mut bridge, "IMENo");
    bridge.handle_space();
    bridge.handle_space();
    mock.answer_last(&["IMENo", "IMENO"]);
    bridge.apply_async_result();
    assert_eq!(mock.dispatched_readings().last().unwrap(), "IMEの");
    // second, after the English with a space, which stays chosen
    mock.answer_last(&["IMEの", "IMEノ"]);
    let (list, selected) = shown(&bridge.apply_async_result()).unwrap();
    assert_eq!((list[0].as_str(), selected), ("IMENo ", 0));
    assert_eq!(list[1], "IMEの", "{list:?}");

    // off with typo correction: every letter as romaji, as before
    let (mut bridge, mock) = voicing_bridge();
    bridge.cfg.typo_correction = false;
    type_str(&mut bridge, "IMENo");
    bridge.handle_space();
    bridge.handle_space();
    mock.answer_last(&["IMENo"]);
    bridge.apply_async_result();
    assert_eq!(mock.dispatched_readings().last().unwrap(), "いめの");
}

#[test]
fn a_slip_put_right_chosen_once_comes_first_after() {
    // issue #6: Space waits for the other reading's list, so the list
    // opens with it and the user's choices apply over the whole: IMEの
    // chosen over IMENo once is first the next time
    let dir =
        std::env::temp_dir().join(format!("setsuna-bridge-slip-learn-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (mut bridge, mock) = voicing_bridge();
    let cfg = crate::config::LearningCfg::default();
    bridge.set_learning(Some(Learning::at(dir.join("learning.jsonl"), &cfg)));
    // the engine answers the reading put right as soon as it is asked
    mock.state
        .answers
        .borrow_mut()
        .insert("IMEの".into(), v(&["IMEの", "IMEノ"]));
    let convert = |bridge: &mut EngineBridge| {
        type_str(bridge, "IMENo");
        bridge.handle_space();
        bridge.handle_space();
        mock.answer_last(&["IMENo", "IMENO"]);
        shown(&bridge.apply_async_result()).unwrap()
    };
    let (list, selected) = convert(&mut bridge);
    assert_eq!(list[..3], v(&["IMENo ", "IMEの", "IMEノ"])[..]);
    assert_eq!(selected, 0);
    bridge.handle_down();
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["IMEの"]);
    let (list, selected) = convert(&mut bridge);
    assert_eq!((list[0].as_str(), selected), ("IMEの", 0));
    assert!(list.contains(&"IMENo ".to_string()), "{list:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_list_already_ordered_by_the_choices_is_not_ordered_again() {
    let dir =
        std::env::temp_dir().join(format!("setsuna-bridge-ranked-once-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cfg = crate::config::LearningCfg::default();
    let mut learning = Learning::at(dir.join("learning.jsonl"), &cfg);
    learning.record("はし", "箸", "橋").unwrap();
    let (mut bridge, _) = mixed_bridge();
    bridge.set_learning(Some(learning));
    type_str(&mut bridge, "hashi");
    bridge.comp.alt = Some(AltList {
        reading: None,
        req_id: None,
        awaited: false,
        candidates: Vec::new(),
        main: Vec::new(),
        ends_english: false,
        typed: "hashi".into(),
        typed_early: false,
        user_words: Vec::new(),
    });
    let list = bridge.shown_list(v(&["橋", "箸", "端"]));
    assert_eq!(list, v(&["橋", "箸", "端", "hashi"]));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn without_a_lexicon_the_candidates_far_below_the_top_go() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kyou");
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id: mock.state.dispatched.borrow().last().map_or(1, |d| d.0),
        reading: "きょう".into(),
        candidates: v(&["今日", "京", "日", "今陽", "況日"]),
        scores: vec![-0.1, -4.0, -9.9, -12.4, -13.0],
        ..Default::default()
    });
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[..2], v(&["今日", "京"])[..]);
    for gone in ["日", "今陽", "況日"] {
        assert!(!list.contains(&gone.to_string()), "{gone} in {list:?}");
    }
}

#[test]
fn a_list_leaves_out_what_takes_more_words_than_the_models_first() {
    let table = "月曜日\tげつようび\t12.0\tnoun\n月曜\tげつよう\t11.0\tnoun\n\
                 美\tび\t5.0\tsuff\n日\tび\t5.0\tsuff\n今日\tきょう\t8.7\tnoun\n\
                 京\tきょう\t12.7\tpropn\n今\tこん\t9.0\tnoun\n陽\tよう\t9.0\tnoun\n\
                 ダサい\tださい\t9.0\tadj\nだ\tだ\t3.0\taux\n際\tさい\t7.0\tnoun\n\
                 朝\tあさ\t8.0\tnoun\nは\tは\t3.0\tpart\n灸\tやいと\t9.0\tnoun\n\
                 早い\tはやい\t8.0\tadj\n速い\tはやい\t9.0\tadj\nと\tと\t3.0\tpart\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-pieces-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    for (typed, answer, scores, kept, gone) in [
        (
            "getuyoubi",
            &["月曜日", "月曜び", "月曜美"][..],
            &[-0.1, -9.0, -10.0][..],
            &["月曜日"][..],
            &["月曜び"][..],
        ),
        (
            "kyou",
            &["今日", "京", "今陽"][..],
            &[-0.1, -3.0, -4.0][..],
            &["今日", "京"][..],
            &["今陽"][..],
        ),
        (
            "dasai",
            &["ダサい", "だ際"][..],
            &[-0.1, -3.0][..],
            &["ダサい"][..],
            &["だ際"][..],
        ),
        (
            "asahayaito",
            &["朝早いと", "朝は灸", "朝速いと"][..],
            &[-0.1, -7.0, -6.0][..],
            &["朝早いと", "朝速いと"][..],
            &["朝は灸"][..],
        ),
    ] {
        let (mut bridge, mock) = bridge_with_mock();
        bridge.set_lexicon(&crate::config::LexiconCfg {
            file: Some(path.to_string_lossy().into_owned()),
        });
        type_str(&mut bridge, typed);
        answer_scored(&mock, answer, scores);
        bridge.apply_async_result();
        let (list, _) = shown(&bridge.handle_space().actions).unwrap();
        assert_eq!(list[..kept.len()], v(kept)[..], "{typed}");
        for g in gone {
            assert!(!list.contains(&g.to_string()), "{g} in {list:?}");
        }
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_partial_lexicon_lists_its_words_but_does_not_judge_the_engine() {
    // the commoner words only (Lexicon::build_partial): 京 listed for
    // きょう, the engine's order kept (its 今陽 unknown to the lexicon is
    // no reason to drop 今日's neighbour), what is far below the top gone
    let table = "今日\tきょう\t8.7\tnoun\n京\tきょう\t12.7\tpropn\n\
                 京都\tきょうと\t9.0\tpropn\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-partial-{}.lexicon",
        std::process::id()
    ));
    let bytes = crate::lexicon::Lexicon::build_partial(table, None, 15.0).unwrap();
    std::fs::write(&path, bytes).unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    type_str(&mut bridge, "kyou");
    answer_scored(&mock, &["今日", "今陽", "況日"], &[-0.1, -3.0, -9.0]);
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[..2], v(&["今日", "今陽"])[..]);
    assert!(list.contains(&"京".to_string()), "{list:?}");
    assert!(!list.contains(&"況日".to_string()), "{list:?}");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn the_corrected_readings_kana_candidate_stays_in_the_list_and_its_segment() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "arigato");
    // the engine's reading corrector made ありがとう of ありがと, both
    // readings' candidates merged, positions on the reading typed
    mock.set_aligned(
        "ありがと",
        &["ありがとう", "有難う", "ありがど"],
        &[&[0, 1, 2, 3, 3], &[0, 2, 3], &[0, 1, 2, 3]],
    );
    mock.state
        .next
        .borrow_mut()
        .as_mut()
        .unwrap()
        .corrected_reading = Some("ありがとう".into());
    bridge.apply_async_result();
    let out = bridge.handle_space();
    let list = out
        .actions
        .iter()
        .find_map(|a| match a {
            Action::ShowCandidates { list, .. } => Some(list.clone()),
            _ => None,
        })
        .expect("ShowCandidates");
    assert_eq!(
        list[..4],
        v(&["ありがとう", "有難う", "ありがと", "アリガト"])[..]
    );
    // segment editing keeps the text it was cut from
    let out = bridge.handle_move_cursor(1);
    assert_eq!(segments_shown(&out.actions), (v(&["ありがとう"]), 0));
    let (list, selected, _) = segment_list(&out.actions);
    assert_eq!(list[selected], "ありがとう");
}

#[test]
fn a_date_is_never_learned_nor_put_first_by_learning() {
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-date-learning-{}.jsonl",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let cfg = crate::config::LearningCfg::default();
    // chosen from the list: not learned
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_learning(Some(Learning::at(path.clone(), &cfg)));
    type_str(&mut bridge, "kyou");
    answer_scored(&mock, &["今日", "京"], &[-0.1, -2.0]);
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    let date =
        crate::date_time::candidates("きょう", &bridge.comp.date_time_now.unwrap())[0].clone();
    bridge.handle_select(list.iter().position(|c| *c == date).unwrap());
    assert_eq!(commits(&bridge.handle_enter().actions), vec![date.clone()]);
    assert_eq!(bridge.learning.as_mut().unwrap().len(), 0);
    // learned before (the phone's case): きょう still converts to 今日
    Learning::at(path.clone(), &cfg)
        .record("きょう", &date, "今日")
        .unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_learning(Some(Learning::at(path.clone(), &cfg)));
    type_str(&mut bridge, "kyou");
    answer_scored(&mock, &["今日", "京"], &[-0.1, -2.0]);
    assert_eq!(
        preedit(&bridge.apply_async_result()).as_deref(),
        Some("今日")
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_date_learned_on_another_day_is_not_put_up_either() {
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-old-date-learning-{}.jsonl",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let cfg = crate::config::LearningCfg::default();
    let then = Local::now() - chrono::Duration::days(25);
    let old: Vec<String> = crate::date_time::candidates("きょう", &then);
    let dashed = old.iter().find(|c| c.contains('-')).unwrap().clone();
    let learning = Learning::at(path.clone(), &cfg);
    let mut learning = learning;
    learning.record("きょう", &dashed, "今日").unwrap();
    learning.record("きょう", &old[0], "きょう").unwrap();
    learning
        .record("きょうは", &format!("{}は", old[0]), "今日は")
        .unwrap();
    for (typed, reading, engine) in [
        ("kyou", "きょう", &["今日", "京"][..]),
        ("kyouha", "きょうは", &["今日は", "京は"][..]),
    ] {
        let (mut bridge, mock) = bridge_with_mock();
        bridge.set_learning(Some(Learning::at(path.clone(), &cfg)));
        type_str(&mut bridge, typed);
        answer_scored(&mock, engine, &[-0.1, -2.0]);
        assert_eq!(
            preedit(&bridge.apply_async_result()).as_deref(),
            Some(engine[0]),
            "{reading}"
        );
        let (list, _) = shown(&bridge.handle_space().actions).unwrap();
        assert_eq!(list[0], engine[0], "{reading}: {list:?}");
        assert!(
            !list
                .iter()
                .any(|c| old.iter().any(|d| c.starts_with(d.as_str()))),
            "{reading}: {list:?}"
        );
    }
    let (mut bridge, _mock) = bridge_with_mock();
    bridge.set_learning(Some(Learning::at(path.clone(), &cfg)));
    type_str(&mut bridge, "kyou");
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert!(!list.iter().any(|c| old.contains(c)), "{list:?}");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn space_before_the_engine_answers_does_not_convert_to_the_date() {
    let (mut bridge, mock) = bridge_with_mock();
    type_str(&mut bridge, "kyou");
    let out = bridge.handle_space();
    let shown_first = shown(&out.actions).map(|(l, _)| l[0].clone());
    let pre = preedit(&out.actions);
    let date =
        crate::date_time::candidates("きょう", &bridge.comp.date_time_now.unwrap())[0].clone();
    assert_ne!(
        shown_first.as_deref(),
        Some(date.as_str()),
        "{:?}",
        out.actions
    );
    assert_ne!(pre.as_deref(), Some(date.as_str()), "{:?}", out.actions);
    let _ = mock;
}

#[test]
fn a_date_reading_converts_live_to_its_word_not_to_the_date() {
    for engine in [
        &["今日", "京", "教"][..],
        &["今日"][..],
        &["きょう", "今日"][..],
    ] {
        let (mut bridge, mock) = bridge_with_mock();
        type_str(&mut bridge, "kyou");
        let scores: Vec<f32> = (0..engine.len()).map(|i| -(i as f32)).collect();
        answer_scored(&mock, engine, &scores);
        let shown = preedit(&bridge.apply_async_result());
        assert_eq!(shown.as_deref(), Some(engine[0]), "{engine:?}");
    }
}

#[test]
fn the_lexicon_keeps_the_corrected_readings_candidates() {
    // what the lexicon costs by the reading typed alone, the corrected
    // reading's words cost nothing and went (ごめんなさい for
    // ごめんなさあい): they are costed by the corrected reading
    let table = "有難う\tありがとう\t9.0\tinterj\n有り難う\tありがとう\t11.0\tinterj\n\
                 有り\tあり\t8.0\tverb\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-corrected-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    type_str(&mut bridge, "arigato");
    // the typed reading's top first, the corrected reading's after it
    answer_scored(
        &mock,
        &["有りがと", "有難う", "有り難う"],
        &[-0.5, -2.1, -2.4],
    );
    mock.state
        .next
        .borrow_mut()
        .as_mut()
        .unwrap()
        .corrected_reading = Some("ありがとう".into());
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    // the kana of the reading typed after the first two, as always
    assert_eq!(list[..2], v(&["有りがと", "有難う"])[..]);
    assert!(list.contains(&"有り難う".to_string()), "{list:?}");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn composition_state_clear_resets_all_transient_fields() {
    let mut comp = CompositionState {
        last_applied_reading: "きょう".into(),
        cached_prefix_reading: "きょう".into(),
        cached_prefix_kanji: "今日".into(),
        cached_shortcut: Some("短縮".into()),
        date_time_now: Some(chrono::Local::now()),
        prediction: Some(Vec::new()),
        covers_typed: true,
        list_reading: "きょう".into(),
        list_starts: HashMap::from([("今日".into(), vec![0, 0])]),
        seg_requests: vec![(1, 0, 0, false)],
        kana_shown: true,
        kept: Some(("きょう".into(), "今日".into(), vec![0, 0])),
        form: Some(FormShown {
            form: Form::Katakana,
            case: 1,
            text: "キョウ".into(),
            list: vec!["今日".into()],
        }),
        seg_form: Some((0, Form::Katakana, 1, "キョウ".into())),
        alt: Some(AltList {
            reading: Some("きょう".into()),
            req_id: Some(1),
            awaited: true,
            candidates: vec!["今日".into()],
            main: vec!["今日".into()],
            ends_english: true,
            typed: "kyou".into(),
            typed_early: true,
            user_words: vec!["今日".into()],
        }),
        rewrite: Some(RewriteJob {
            req_id: 1,
            reading: "きょう".into(),
            text: Some("本日".into()),
        }),
        unfinished: Some(crate::engine_client::EngineResult {
            reading: "きょう".into(),
            ..Default::default()
        }),
        end_reveal: Some(("きょう".into(), "今日".into(), Instant::now())),
        live_pick: Some(super::state::LivePick {
            reading: "きょう".into(),
            text: "今日".into(),
            held: true,
        }),
        done_due: Some(Instant::now()),
        done_shown: Some(("kaizen".into(), "改善".into())),
        done_out: Some((1, "kaizen".into())),
        done_converted: Some(("かいぜん".into(), "改善".into())),
        live_out: Some((1, "きょう".into(), String::new())),
        last_segment_due: true,
        list_scores: HashMap::from([("今日".into(), -1.0)]),
        corrected_reading: Some("きょう".into()),
        uncertain_due: Some(Instant::now()),
        uncertain: Some(super::uncertain::Checked::default()),
        conversion_ahead: Some(("今日".into(), Some(Instant::now()))),
        translate_due: Some(Instant::now()),
        translate: Some(TranslateJob {
            req_id: 1,
            source: "今日".into(),
            live: true,
            nonblocking_since: Some(Instant::now()),
        }),
        translate_status: true,
        external_shown: [("a".to_string(), "b".to_string())].into_iter().collect(),
        selection: Some("傘".into()),
    };
    comp.clear();
    assert!(comp.last_applied_reading.is_empty());
    assert!(comp.cached_prefix_reading.is_empty());
    assert!(comp.cached_prefix_kanji.is_empty());
    assert!(comp.cached_shortcut.is_none());
    assert!(comp.date_time_now.is_none());
    assert!(comp.prediction.is_none());
    assert!(!comp.covers_typed);
    assert!(comp.list_reading.is_empty());
    assert!(comp.list_starts.is_empty());
    assert!(comp.seg_requests.is_empty());
    assert!(!comp.kana_shown);
    assert!(comp.selection.is_none());
    assert!(comp.kept.is_none());
    assert!(comp.form.is_none());
    assert!(comp.seg_form.is_none());
    assert!(comp.alt.is_none());
    assert!(comp.rewrite.is_none());
    assert!(comp.unfinished.is_none());
    assert!(comp.end_reveal.is_none());
    assert!(comp.live_pick.is_none());
    assert!(comp.done_due.is_none());
    assert!(comp.done_shown.is_none());
    assert!(comp.done_out.is_none());
    assert!(comp.done_converted.is_none());
    assert!(comp.live_out.is_none());
    assert!(!comp.last_segment_due);
    assert!(comp.list_scores.is_empty());
    assert!(comp.corrected_reading.is_none());
    assert!(comp.uncertain_due.is_none());
    assert!(comp.uncertain.is_none());
    assert!(comp.conversion_ahead.is_none());
    assert!(comp.translate_due.is_none());
    assert!(comp.translate.is_none());
    assert!(!comp.translate_status);
    assert!(comp.external_shown.is_empty());
}

#[test]
fn implicit_commit_on_printable_keys_across_candidate_list_segments_and_forms() {
    // 1. Candidate selection: pressing letter, shifted uppercase, hyphen, or punctuation
    // commits the currently highlighted candidate and starts a new buffer with that key.
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_candidate_paging(9, true);
    type_str(&mut bridge, "kisha");
    mock.set_result("きしゃ", &["記者", "汽車", "帰社"]);
    bridge.apply_async_result();
    bridge.handle_space();
    bridge.handle_down(); // select "汽車"
    let out = bridge.handle_char('n');
    assert_eq!(commits(&out.actions), vec!["汽車"]);
    assert!(out.actions.contains(&Action::HideCandidates));
    assert_eq!(preedit(&out.actions).as_deref(), Some("n"));
    assert!(!bridge.is_converting() && bridge.is_active());
    let out = bridge.handle_char('i');
    assert_eq!(preedit(&out.actions).as_deref(), Some("に"));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["に"]);

    // Shifted uppercase while candidate window is open commits and starts ASCII buffer
    type_str(&mut bridge, "kisha");
    mock.set_result("きしゃ", &["記者", "汽車"]);
    bridge.apply_async_result();
    bridge.handle_space();
    bridge.handle_down();
    let out = bridge.handle_shifted_alpha('T');
    assert_eq!(commits(&out.actions), vec!["汽車"]);
    assert!(out.actions.contains(&Action::HideCandidates));
    assert_eq!(preedit(&out.actions).as_deref(), Some("T"));
    type_str(&mut bridge, "okyo");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["Tokyo"]);

    // Punctuation while candidate window is open commits and starts punctuation buffer
    type_str(&mut bridge, "kisha");
    mock.set_result("きしゃ", &["記者", "汽車"]);
    bridge.apply_async_result();
    bridge.handle_space();
    let out = bridge.handle_punctuation("。");
    assert_eq!(commits(&out.actions), vec!["記者"]);
    assert!(out.actions.contains(&Action::HideCandidates));
    assert_eq!(preedit(&out.actions).as_deref(), Some("。"));
    bridge.handle_enter();

    // 2. Segment editing (including resized / edited segments): next printable key commits
    // all edited segments and starts the new composition buffer.
    let (mut bridge, _mock) = converting_kisha();
    bridge.set_candidate_paging(9, true);
    bridge.handle_move_cursor(1); // enter segment editing on segment 0 ("記者の")
    bridge.handle_move_cursor(1); // move to segment 1 ("記者")
    bridge.handle_convert_to(Form::Katakana); // segment 1 -> "キシャ"
    let out = bridge.handle_char('k');
    assert_eq!(commits(&out.actions), vec!["記者のキシャ"]);
    assert!(out.actions.contains(&Action::HideCandidates));
    assert_eq!(preedit(&out.actions).as_deref(), Some("k"));
    let out = bridge.handle_char('a');
    assert_eq!(preedit(&out.actions).as_deref(), Some("か"));
    bridge.handle_enter();

    // 3. F6–F10 & F11 form display: digits (even with digit_select = true), letters,
    // and punctuation commit the shown form and start typing the pressed key.
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_candidate_paging(9, true);
    mock.state
        .translations
        .borrow_mut()
        .insert("傘の".into(), "umbrella".into());
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の"]);
    bridge.apply_async_result();
    let out = bridge.handle_convert_to(Form::Katakana);
    assert_eq!(preedit(&out.actions).as_deref(), Some("カサノ"));
    let out = bridge.handle_char('5');
    assert_eq!(commits(&out.actions), vec!["カサノ"]);
    assert_eq!(preedit(&out.actions).as_deref(), Some("5"));
    bridge.handle_enter();

    // F11 English translation form + next printable letter
    type_str(&mut bridge, "kasano");
    mock.set_result("かさの", &["傘の"]);
    bridge.apply_async_result();
    let out = bridge.handle_translate();
    assert_eq!(preedit(&out.actions).as_deref(), Some("umbrella"));
    let out = bridge.handle_char('a');
    assert_eq!(commits(&out.actions), vec!["umbrella"]);
    assert_eq!(preedit(&out.actions).as_deref(), Some("あ"));
}

#[test]
fn mode_switching_preserves_and_transforms_uncommitted_buffer_in_composing_and_converting() {
    for with_mixed in [false, true] {
        let (mut bridge, mock) = if with_mixed {
            voicing_bridge()
        } else {
            bridge_with_mock()
        };
        // Composing with completed kana + pending romaji
        type_str(&mut bridge, "kishak");
        let actions = bridge.set_input_mode(InputMode::Katakana);
        assert!(commits(&actions).is_empty());
        assert_eq!(preedit(&actions).as_deref(), Some("キシャk"));

        let actions = bridge.set_input_mode(InputMode::HalfKatakana);
        assert!(commits(&actions).is_empty());
        assert_eq!(preedit(&actions).as_deref(), Some("ｷｼｬk"));

        let actions = bridge.set_input_mode(InputMode::FullAlnum);
        assert!(commits(&actions).is_empty());
        assert_eq!(preedit(&actions).as_deref(), Some("ｋｉｓｈａｋ"));

        let actions = bridge.set_input_mode(InputMode::HalfAlnum);
        assert!(commits(&actions).is_empty());
        assert_eq!(preedit(&actions).as_deref(), Some("kishak"));

        // Switch via ModeSwitch keys and continue typing seamlessly
        let out = bridge.handle_switch_mode(ModeSwitch::To(InputMode::Hiragana));
        assert_eq!(preedit(&out.actions).as_deref(), Some("きしゃk"));
        let out = bridge.handle_char('u');
        assert_eq!(preedit(&out.actions).as_deref(), Some("きしゃく"));

        // Enter Converting (candidate window + segment editing), then switch mode:
        // must NOT commit or discard, must hide candidates and transform buffer.
        mock.set_result("きしゃく", &["貴爵", "希釈"]);
        bridge.apply_async_result();
        bridge.handle_space();
        assert!(bridge.is_converting());
        let out = bridge.handle_switch_mode(ModeSwitch::ToggleKana);
        assert_eq!(bridge.input_mode(), InputMode::Katakana);
        assert!(commits(&out.actions).is_empty());
        assert!(out.actions.contains(&Action::HideCandidates));
        assert_eq!(preedit(&out.actions).as_deref(), Some("キシャク"));
        assert!(!bridge.is_converting() && bridge.is_active());
        assert_eq!(commits(&bridge.handle_enter().actions), vec!["キシャク"]);

        // Reset mode to Hiragana and verify uppercase case preservation across mode switches
        bridge.set_input_mode(InputMode::Hiragana);
        bridge.handle_shifted_alpha('T');
        type_str(&mut bridge, "okyo");
        let actions = bridge.set_input_mode(InputMode::Katakana);
        let katakana = if with_mixed { "Tokyo" } else { "トキョ" };
        assert_eq!(preedit(&actions).as_deref(), Some(katakana));
        let actions = bridge.set_input_mode(InputMode::FullAlnum);
        assert_eq!(preedit(&actions).as_deref(), Some("Ｔｏｋｙｏ"));
        let actions = bridge.set_input_mode(InputMode::HalfAlnum);
        assert_eq!(preedit(&actions).as_deref(), Some("Tokyo"));
        assert_eq!(commits(&bridge.handle_enter().actions), vec!["Tokyo"]);
    }
}

#[test]
fn auto_ascii_handles_initial_urls_paths_flags_and_uppercase_without_breaking_mixed_input() {
    for with_mixed in [false, true] {
        for sample in [
            "http://127.0.0.1:3000/health",
            "https://github.com/setsuna-ime/setsuna?tab=readme",
            "/usr/local/share/setsuna",
            "./crates/ime-core/src/config.rs",
            "../README.md",
            "~/notes/todo.md",
            r"C:\Dev\setsuna-ime\Cargo.toml",
            "C:/Dev/setsuna-ime/src",
            "--manifest-path",
            "--release",
            "RUST_LOG=info",
            "FOO_BAR",
        ] {
            let (mut bridge, mock) = if with_mixed {
                voicing_bridge()
            } else {
                bridge_with_mock()
            };
            for c in sample.chars() {
                if c.is_ascii_uppercase() {
                    bridge.handle_shifted_alpha(c);
                } else {
                    bridge.handle_char(c);
                }
            }
            assert_eq!(
                bridge.live_preedit(),
                sample,
                "mixed={with_mixed} sample={sample}"
            );
            assert!(
                mock.dispatched_readings().is_empty()
                    || !bridge
                        .live_preedit()
                        .chars()
                        .any(|c| ('ぁ'..='ゖ').contains(&c)),
                "mixed={with_mixed} sample={sample}"
            );
            // Space in auto-ASCII mode appends a literal space instead of opening candidates
            let spaced = bridge.handle_space();
            assert!(!bridge.is_converting());
            assert_eq!(
                preedit(&spaced.actions).as_deref(),
                Some(format!("{sample} ").as_str())
            );
            bridge.handle_backspace();
            assert_eq!(commits(&bridge.handle_enter().actions), vec![sample]);
        }
    }

    // Leading & consecutive uppercase without MixedModel stays intact ASCII
    let (mut bridge, _mock) = bridge_with_mock();
    bridge.handle_shifted_alpha('H');
    bridge.handle_shifted_alpha('T');
    bridge.handle_shifted_alpha('T');
    bridge.handle_shifted_alpha('P');
    assert_eq!(bridge.live_preedit(), "HTTP");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["HTTP"]);

    // Existing MixedModel & 6f0c016 behaviors stay completely intact
    let (mut bridge, _mock) = voicing_bridge();
    for c in "annA".chars() {
        if c.is_ascii_uppercase() {
            bridge.handle_shifted_alpha(c);
        } else {
            bridge.handle_char(c);
        }
    }
    assert_eq!(bridge.composing.preedit(), "あんA");
    bridge.handle_escape();

    for c in "iPhonewokatta".chars() {
        if c.is_ascii_uppercase() {
            bridge.handle_shifted_alpha(c);
        } else {
            bridge.handle_char(c);
        }
    }
    assert_eq!(bridge.composing.preedit(), "iPhoneをかった");
    bridge.handle_escape();

    // Disabling `[frontend] auto_ascii = false` turns off auto-ASCII detection
    let mut cfg = crate::config::FrontendCfg::default();
    cfg.auto_ascii = false;
    let mut bridge = EngineBridge::with_frontend(None, &cfg);
    type_str(&mut bridge, "--foo");
    assert_eq!(bridge.live_preedit(), "ーーふぉお");
}

#[test]
fn a_conversion_of_one_word_lists_the_lexicons_compounds_of_its_homophones() {
    let table = "研修員\tけんしゅういん\t13.4\tnoun\n研修\tけんしゅう\t8.8\tnoun\n\
                 検収\tけんしゅう\t14.0\tnoun\n院\tいん\t11.0\tsuff\n印\tいん\t12.0\tsuff\n\
                 員\tいん\t10.4\tsuff\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-compounds-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    for answer in [&["研修員"][..], &["研修員", "研修院"][..]] {
        let (mut bridge, mock) = bridge_with_mock();
        bridge.set_lexicon(&crate::config::LexiconCfg {
            file: Some(path.to_string_lossy().into_owned()),
        });
        type_str(&mut bridge, "kensyuuinn");
        let scores: Vec<f32> = (0..answer.len()).map(|i| -0.1 - 4.0 * i as f32).collect();
        answer_scored(&mock, answer, &scores);
        bridge.apply_async_result();
        let (list, _) = shown(&bridge.handle_space().actions).unwrap();
        assert_eq!(list[0], "研修員", "{list:?}");
        for w in ["研修院", "検収印"] {
            assert!(list.contains(&w.to_string()), "{w} not in {list:?}");
        }
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_reading_of_four_kana_or_less_lists_no_compound_beside_a_word() {
    let table = "在庫\tざいこ\t9.0\tnoun\n罪固\tざいこ\t14.0\tnoun\n座位\tざい\t9.0\tnoun\n\
                 粉\tこ\t9.0\tnoun\n個\tこ\t9.0\tsuff\n";
    let lexicon = crate::lexicon::Lexicon::from_table(table);
    let listed = |first: &str| {
        let mut r = EngineResult {
            reading: "ざいこ".into(),
            candidates: v(&[first]),
            scores: vec![-0.1],
            ..EngineResult::default()
        };
        super::order_candidates(Some(&lexicon), &mut r);
        r.candidates
    };
    assert_eq!(listed("在庫"), ["在庫", "罪固"]);
    assert!(listed("座位個").contains(&"座位粉".to_string()));
}

fn raw_ascii_bridge() -> EngineBridge {
    let cfg = crate::config::FrontendCfg {
        auto_ascii: false,
        ..Default::default()
    };
    EngineBridge::with_frontend(None, &cfg)
}

fn preedit_action(text: &str) -> Action {
    Action::UpdatePreedit {
        text: text.to_string(),
    }
}

fn commit(text: &str) -> Action {
    Action::Commit {
        text: text.to_string(),
    }
}

#[test]
fn with_auto_ascii_off_shift_starts_a_raw_word_that_enter_commits() {
    let mut bridge = raw_ascii_bridge();
    assert_eq!(
        bridge.handle_shifted_alpha('G').actions,
        [preedit_action("G")]
    );
    for (c, text) in [('i', "Gi"), ('t', "Git"), ('-', "Git-"), ('2', "Git-2")] {
        assert_eq!(bridge.handle_char(c).actions, [preedit_action(text)]);
    }
    assert_eq!(
        bridge.handle_shifted_alpha('H').actions,
        [preedit_action("Git-2H")]
    );
    assert_eq!(bridge.handle_backspace().actions, [preedit_action("Git-2")]);
    let tab = bridge.handle_tab(false);
    assert!(tab.consumed && tab.actions.is_empty());
    assert!(!bridge.handle_shifted_alpha('1').consumed);
    assert_eq!(bridge.handle_enter().actions, [commit("Git-2")]);
    assert!(matches!(bridge.phase, Phase::Empty));
    assert!(bridge.context().ends_with("Git-2"), "{}", bridge.context());
}

#[test]
fn with_auto_ascii_off_backspace_and_escape_end_a_raw_word() {
    let mut bridge = raw_ascii_bridge();
    bridge.handle_shifted_alpha('A');
    assert_eq!(bridge.handle_backspace().actions, [Action::EndComposition]);
    assert!(matches!(bridge.phase, Phase::Empty));
    assert!(!bridge.handle_backspace().consumed);
    bridge.handle_shifted_alpha('A');
    bridge.handle_char('b');
    assert_eq!(bridge.handle_escape().actions, [Action::EndComposition]);
    assert!(matches!(bridge.phase, Phase::Empty));
    assert!(!bridge.handle_escape().consumed);
}

#[test]
fn with_auto_ascii_off_shift_commits_the_kana_typed_first() {
    let mut bridge = raw_ascii_bridge();
    type_str(&mut bridge, "neko");
    let out = bridge.handle_shifted_alpha('C');
    assert_eq!(out.actions, [commit("ねこ"), preedit_action("C")]);
    assert_eq!(bridge.handle_enter().actions, [commit("C")]);
}

#[test]
fn f6_on_a_raw_word_reads_its_letters_as_romaji() {
    let mut bridge = raw_ascii_bridge();
    bridge.handle_shifted_alpha('N');
    type_str(&mut bridge, "eko");
    let out = bridge.handle_convert_to(Form::Hiragana);
    assert!(out.consumed);
    assert_eq!(
        out.actions.iter().rev().find_map(|a| match a {
            Action::UpdatePreedit { text } => Some(text.as_str()),
            _ => None,
        }),
        Some("ねこ"),
        "{:?}",
        out.actions
    );
    assert_eq!(
        bridge.handle_enter().actions,
        [commit("ねこ"), Action::HideCandidates]
    );
}

#[test]
fn editing_keys_with_nothing_composed_go_to_the_app() {
    let (mut bridge, _mock) = bridge_with_mock();
    assert!(!bridge.handle_delete().consumed);
    assert!(!bridge.handle_home_end(true).consumed);
    assert!(!bridge.handle_home_end(false).consumed);
    let mut raw = raw_ascii_bridge();
    raw.handle_shifted_alpha('A');
    let out = raw.handle_delete();
    assert!(out.consumed && out.actions.is_empty());
    let out = raw.handle_home_end(true);
    assert!(out.consumed && out.actions.is_empty());
    assert_eq!(raw.handle_enter().actions, [commit("A")]);
}

#[test]
fn punctuation_after_a_raw_english_word_goes_on_with_it() {
    let mut bridge = raw_ascii_bridge();
    bridge.handle_shifted_alpha('H');
    type_str(&mut bridge, "ello");
    assert_eq!(
        bridge.handle_punctuation("、").actions,
        [preedit_action("Hello,")]
    );
    assert_eq!(bridge.handle_enter().actions, [commit("Hello,")]);
}

#[test]
fn other_punctuation_commits_a_raw_word_and_starts_a_composition() {
    let mut bridge = raw_ascii_bridge();
    bridge.handle_shifted_alpha('A');
    bridge.handle_char('b');
    let out = bridge.handle_punctuation("「");
    assert_eq!(out.actions, [commit("Ab"), preedit_action("「")]);
    assert!(matches!(bridge.phase, Phase::Composing { .. }));
}

#[test]
fn a_comma_after_english_text_is_one_and_sentence_case_off_keeps_the_japanese() {
    let (mut bridge, _mock) = bridge_with_mock();
    bridge.set_app_context(Some("Hello world"));
    assert_eq!(bridge.handle_punctuation("、").actions, [commit(",")]);
    bridge.cfg.sentence_case = false;
    bridge.set_app_context(Some("Hello world"));
    assert_eq!(
        bridge.handle_punctuation("。").actions,
        [preedit_action("。")]
    );
}

#[test]
fn a_colon_after_english_words_is_the_documents() {
    let (mut bridge, _mock) = bridge_with_mock();
    for before in [
        "もう書けない。Python DSL",
        "- 検討した\n- Python DSL",
        "結果：good\nPython DSL",
    ] {
        bridge.set_app_context(Some(before));
        let out = bridge.handle_punctuation("：");
        assert_eq!(out.actions, [preedit_action("：")], "{before}");
        bridge.handle_escape();
    }
    for before in ["This is it", "note: a\nPython DSL", "結果。note: my DSL"] {
        bridge.set_app_context(Some(before));
        let out = bridge.handle_punctuation("：");
        assert_eq!(out.actions, [commit(":")], "{before}");
    }
    bridge.set_app_context(Some("もう書けない。Thank you"));
    assert_eq!(bridge.handle_punctuation("。").actions, [commit(".")]);

    bridge.set_app_context(Some("もう書けない。Claude Code"));
    assert_eq!(
        bridge.handle_punctuation("。").actions,
        [preedit_action("。")]
    );
    bridge.handle_escape();

    let (mut bridge, _mock) = mixed_bridge();
    bridge.set_app_context(Some("もう書けない。"));
    type_str(&mut bridge, "hello");
    bridge.handle_space();
    type_str(&mut bridge, "google");
    let out = bridge.handle_punctuation("：");
    assert_eq!(preedit(&out.actions).as_deref(), Some("Hello google："));
    let out = bridge.handle_space();
    assert_eq!(preedit(&out.actions).as_deref(), Some("Hello google: "));
}

#[test]
fn a_pinned_candidate_stays_over_a_learned_one_with_mixed_input() {
    let dir = temp_dir("pin-mixed");
    let (mut bridge, mock) = mixed_bridge();
    bridge.set_pinned(Some(crate::pinned::Pinned::at(dir.join("pinned.jsonl"))));
    bridge.set_learning(Some(crate::learning::Learning::at(
        dir.join("learning.jsonl"),
        &crate::config::LearningCfg::default(),
    )));
    let convert = |bridge: &mut EngineBridge| {
        type_str(bridge, "kasano");
        mock.set_result("かさの", &["傘の", "笠の", "嵩の"]);
        bridge.apply_async_result();
        shown(&bridge.handle_space().actions).unwrap().0
    };
    let list = convert(&mut bridge);
    let at = list.iter().position(|c| c == "嵩の").unwrap();
    bridge.handle_select(at);
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["嵩の"]);
    let list = convert(&mut bridge);
    assert_eq!(list[0], "嵩の");
    let at = list.iter().position(|c| c == "笠の").unwrap();
    let out = bridge.handle_pin_candidate(at);
    assert_eq!(shown(&out.actions).unwrap().0[0], "笠の");
    bridge.handle_escape();
    bridge.handle_escape();
    let list = convert(&mut bridge);
    assert_eq!(list[..2], ["笠の", "嵩の"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_form_of_a_prediction_is_recorded_under_what_was_typed() {
    let dir = temp_dir("predict-form");
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.live_conversion = true;
    bridge.set_predictor(Some(crate::predict::Predictor::at(
        dir.join("predict.jsonl"),
    )));
    type_str(&mut bridge, "kasanoshita");
    mock.set_result("かさのした", &["傘の下"]);
    bridge.apply_async_result();
    bridge.handle_enter();
    type_str(&mut bridge, "kasanoshi");
    assert_eq!(
        preedit(&bridge.handle_down().actions).as_deref(),
        Some("傘の下")
    );
    let out = bridge.handle_convert_to(Form::Katakana);
    assert_eq!(preedit(&out.actions).as_deref(), Some("カサノシ"));
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["カサノシ"]);
    type_str(&mut bridge, "kasano");
    let predictions = bridge.predictions();
    assert!(
        predictions.iter().any(|p| p.surface == "カサノシ"),
        "{predictions:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_symbol_goes_in_at_the_caret() {
    let (mut bridge, _mock) = bridge_with_mock();
    type_str(&mut bridge, "kasano");
    bridge.handle_move_cursor(-1);
    let out = bridge.handle_punctuation("、");
    assert_eq!(preedit(&out.actions).as_deref(), Some("かさ、の"));
    assert_eq!(bridge.caret(), Some(3));
    type_str(&mut bridge, "ka");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["かさ、かの"]);
}

#[test]
fn losing_the_focus_commits_the_conversion_shown() {
    let (mut bridge, mock) = bridge_with_mock();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
    bridge.set_mixed(
        Some(std::sync::Arc::new(
            crate::mixed::MixedModel::load(&dir).unwrap(),
        )),
        &crate::config::default_symbol_map(),
        crate::mixed::Casing::default(),
    );
    bridge.cfg.live_conversion = true;
    type_str(&mut bridge, "genndaibunnmeiok");
    assert_eq!(mock.answer_last(&["現代文明お"]).1, "げんだいぶんめいお");
    assert_eq!(
        preedit(&bridge.apply_async_result()).as_deref(),
        Some("現代文明おk")
    );
    assert_eq!(commits(&bridge.flush_shown().actions), vec!["現代文明おk"]);
    type_str(&mut bridge, "ok");
    assert_eq!(commits(&bridge.flush_shown().actions), vec!["OK"]);
}

#[test]
fn the_other_readings_late_list_leaves_the_predictions_open() {
    let dir = temp_dir("predict-alt");
    let (mut bridge, mock) = mixed_bridge();
    bridge.set_predictor(Some(crate::predict::Predictor::at(
        dir.join("predict.jsonl"),
    )));
    type_str(&mut bridge, "kasanoshita");
    mock.set_result("かさのした", &["傘の下"]);
    bridge.apply_async_result();
    bridge.handle_enter();
    type_str(&mut bridge, "kasano");
    let out = bridge.handle_down();
    assert_eq!(preedit(&out.actions).as_deref(), Some("傘の下"));
    bridge.comp.alt = Some(AltList {
        reading: Some("よろ".into()),
        req_id: Some(70),
        awaited: false,
        candidates: Vec::new(),
        main: v(&["yoro"]),
        ends_english: false,
        typed: "yoro".into(),
        typed_early: false,
        user_words: Vec::new(),
    });
    *mock.state.next.borrow_mut() = Some(EngineResult {
        req_id: 70,
        reading: "よろ".into(),
        candidates: v(&["余呂", "世路"]),
        ..Default::default()
    });
    assert!(bridge.apply_async_result().is_empty());
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["傘の下"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_english_words_other_cases_are_offered_learned_and_hidden() {
    let dir = std::env::temp_dir().join(format!("setsuna-bridge-cases-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (mut bridge, mock) = mixed_bridge();
    let cfg = crate::config::LearningCfg::default();
    bridge.set_learning(Some(Learning::at(dir.join("learning.jsonl"), &cfg)));
    bridge.set_hidden(Some(crate::hidden::Hidden::at(dir.join("hidden.jsonl"))));
    let twice = |bridge: &mut EngineBridge| {
        type_str(bridge, "google");
        mock.set_result("google", &["google"]);
        bridge.apply_async_result();
        bridge.handle_space();
        shown(&bridge.handle_space().actions).unwrap().0
    };
    let pick = |bridge: &mut EngineBridge, list: &[String], word: &str| {
        for _ in 0..list.iter().position(|c| c == word).unwrap() {
            bridge.handle_down();
        }
    };
    let list = twice(&mut bridge);
    assert_eq!(list, v(&["google ", "google", "GOOGLE", "Google"]));
    pick(&mut bridge, &list, "GOOGLE");
    assert_eq!(commits(&bridge.handle_enter().actions), vec!["GOOGLE"]);
    let list = twice(&mut bridge);
    assert_eq!(list[0], "GOOGLE");
    pick(&mut bridge, &list, "Google");
    let out = bridge.handle_forget_candidate();
    assert_eq!(status(&out.actions), Some("候補を非表示にしました"));
    bridge.handle_escape();
    bridge.handle_escape();
    let list = twice(&mut bridge);
    assert_eq!(list, v(&["GOOGLE", "google ", "google"]));
    bridge.handle_escape();
    bridge.handle_escape();
    type_str(&mut bridge, "googlewotukau");
    mock.set_result("googleをつかう", &["googleを使う", "googleを遣う"]);
    bridge.apply_async_result();
    let (list, _) = shown(&bridge.handle_space().actions).unwrap();
    assert_eq!(list[..2], v(&["googleを使う", "googleを遣う"])[..]);
    for word in ["GOOGLEを使う", "Googleを使う"] {
        assert!(list.contains(&word.to_string()), "{word} not in {list:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_known_words_spelling_as_typed_comes_before_kana_made_by_dropping_a_letter() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/mixed");
    let mut model = crate::mixed::MixedModel::load(&dir).unwrap();
    model.add_names("Claude\t1\n");
    let model = std::sync::Arc::new(model);
    let list = |typed: &str, word: &str, other: &[&str]| {
        let (mut bridge, mock) = bridge_with_mock();
        bridge.set_mixed(
            Some(model.clone()),
            &crate::config::default_symbol_map(),
            crate::mixed::Casing {
                names: crate::config::NameCase::Proper,
                sentences: false,
            },
        );
        type_str(&mut bridge, typed);
        mock.set_result(word, &[word]);
        bridge.apply_async_result();
        bridge.handle_space();
        bridge.handle_space();
        let alt = bridge.comp.alt.as_mut().unwrap();
        alt.candidates = v(other);
        let read = alt.reading.clone();
        (bridge.shown_list(v(&[word])), read)
    };
    let (shown, read) = list("claude", "Claude", &["ぁうで", "ァウで"]);
    assert_eq!(read.as_deref(), Some("ぁうで"));
    let want = ["Claude ", "Claude", "claude", "CLAUDE", "ぁうで", "ァウで"];
    assert_eq!(shown, v(&want));
    let (shown, read) = list("japan", "japan", &["ジャパン"]);
    assert_eq!(read.as_deref(), Some("じゃぱん"));
    assert_eq!(shown, v(&["japan ", "ジャパン", "japan", "JAPAN", "Japan"]));
}

#[test]
fn a_reading_as_natural_as_its_correction_stays_as_typed() {
    use super::ranking::{is_worth_correcting, typed_reading_first};
    let lexicon = crate::lexicon::Lexicon::from_table(
        "セマフォ\tせまふぉ\t17.3\tnoun\n狭\tせま\t12.0\tadj\nと\tと\t6.2\tpart\n\
         続け\tつづけ\t5.0\tverb\nて\tて\t1.7\tpart\n",
    );
    let result = |typed: &str, fixed: &str, list: &[(&str, f32)]| EngineResult {
        reading: typed.into(),
        corrected_reading: Some(fixed.into()),
        candidates: list.iter().map(|(c, _)| c.to_string()).collect(),
        scores: list.iter().map(|&(_, s)| s).collect(),
        ..Default::default()
    };
    let mut kept = result(
        "せまふぉ",
        "せまと",
        &[
            ("せまと", -1.7),
            ("狭と", -3.3),
            ("せまふぉ", -4.0),
            ("セマフォ", -0.5),
        ],
    );
    assert!(!is_worth_correcting(Some(&lexicon), &kept));
    typed_reading_first(&mut kept);
    assert_eq!(kept.candidates, ["セマフォ", "せまと", "狭と", "せまふぉ"]);
    assert_eq!(kept.scores, [-0.5, -1.7, -3.3, -4.0]);
    let slip = result(
        "つづえけて",
        "つづけて",
        &[("続けて", -1.0), ("つづえけて", -3.1)],
    );
    assert!(is_worth_correcting(Some(&lexicon), &slip));
    assert!(is_worth_correcting(None, &kept));

    let lexicon = crate::lexicon::Lexicon::from_table(
        "出会う\tであう\t11.3\tverb\nマスタ\tますた\t12.0\tnoun\n珍\tまれな\t18.0\tnoun\n\
         鮎\tあゆ\t12.0\tnoun\nある\tある\t4.0\tverb\n彩\tあゃ\t18.0\tpropn\n\
         です\tです\t2.0\taux\nました\tました\t2.0\taux\nが\tが\t2.0\tpart\nう\tう\t2.0\taux\n",
    );
    for (typed, fixed, slip) in [
        ("やっといて", "やっていて", false),
        ("ちがっといた。", "ちがっていた。", false),
        ("のんどきます", "のんできます", false),
        ("であう", "です", false),
        ("ますたが", "ましたが", false),
        ("ますたう", "ました", true),
        ("まれな", "です", true),
        ("あゆ", "ある", false),
        ("あゃ", "ある", true),
        ("あゆう", "ある", true),
    ] {
        let result = result(typed, fixed, &[(fixed, -0.1), (typed, -0.2)]);
        assert_eq!(
            is_worth_correcting(Some(&lexicon), &result),
            slip,
            "{typed}"
        );
    }
}

#[test]
fn a_kana_typed_three_times_is_not_shortened() {
    use super::ranking::repeats_as_typed;
    let read = |typed: &str, fixed: &str, list: &[&str]| {
        let mut result = EngineResult {
            reading: typed.into(),
            corrected_reading: Some(fixed.into()),
            candidates: list.iter().map(|c| c.to_string()).collect(),
            scores: (0..list.len()).map(|i| -(i as f32)).collect(),
            ..Default::default()
        };
        repeats_as_typed(&mut result);
        assert_eq!(result.scores.len(), result.candidates.len());
        (result.candidates, result.corrected_reading.is_some())
    };
    let list = |cands: &[&str]| cands.iter().map(|c| c.to_string()).collect::<Vec<_>>();
    assert_eq!(
        read("がががが", "がが", &["がが", "ガガガガ", "がががが"]),
        (list(&["ガガガガ", "がががが"]), false)
    );
    assert_eq!(
        read("がががが", "がが", &["がが"]),
        (list(&["がががが"]), false)
    );
    assert_eq!(
        read("やったあああ", "やったあ", &["やったあ", "やったあああ"]),
        (list(&["やったあああ"]), false)
    );
    for (typed, fixed) in [
        ("おおおきい", "おおさか"),
        ("ででも", "でも"),
        ("かんじ", "かんし"),
    ] {
        assert_eq!(
            read(typed, fixed, &[fixed, typed]),
            (list(&[fixed, typed]), true)
        );
    }
}

#[test]
fn a_long_mark_typed_once_is_no_slip() {
    use super::ranking::is_worth_correcting;
    for (typed, fixed, slip) in [
        ("まじかー", "まじかん", false),
        ("よろしくー", "よろしくわ", false),
        ("そーなんだ", "そんなんだ", false),
        ("ゆーーすけーす", "ゆーすけーす", true),
        ("さーばあ", "さーばー", true),
        ("さーばーん", "さーばー", true),
    ] {
        let result = EngineResult {
            reading: typed.into(),
            corrected_reading: Some(fixed.into()),
            ..Default::default()
        };
        assert_eq!(is_worth_correcting(None, &result), slip, "{typed}");
    }
}

#[test]
fn what_a_rule_moved_down_is_not_kept_on_screen() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.cfg.end_hold = Duration::ZERO;
    bridge.cfg.start_hold = Duration::from_millis(300);
    bridge.ctx.context = "作業の".into();
    type_str(&mut bridge, "susume");
    answer_scored(&mock, &["勧め", "進め"], &[-0.5, -0.9]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "勧め");
    type_str(&mut bridge, "te");
    answer_scored(&mock, &["勧めて", "進めて"], &[-0.5, -0.9]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "進めて");
}

#[test]
fn what_the_lexicon_gave_up_is_not_kept_on_screen() {
    let table = "家事\tかじ\t5.0\tnoun\n家\tか\t9.0\tnoun\n事\tじ\t9.0\tnoun\n仮\tか\t20.0\tnoun\n字\tじ\t9.0\tnoun\n\
                 の\tの\t3.0\tparticle\n";
    let path = std::env::temp_dir().join(format!(
        "setsuna-bridge-given-up-{}.lexicon",
        std::process::id()
    ));
    std::fs::write(&path, crate::lexicon::Lexicon::build(table, None).unwrap()).unwrap();
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_live_conversion(true);
    bridge.cfg.end_hold = Duration::ZERO;
    bridge.cfg.start_hold = Duration::from_millis(300);
    bridge.set_lexicon(&crate::config::LexiconCfg {
        file: Some(path.to_string_lossy().into_owned()),
    });
    type_str(&mut bridge, "kajino");
    answer_scored(&mock, &["仮事の"], &[-0.5]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "仮事の");
    type_str(&mut bridge, "no");
    let third = ["仮字のの", "仮事のの", "家事のの"];
    answer_scored(&mock, &third, &[-0.5, -0.7, -1.0]);
    bridge.apply_async_result();
    assert_eq!(bridge.live_preedit(), "家事のの");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn what_is_shown_is_not_kept_with_a_word_of_another_reading() {
    for (fixed, shown) in [(None, "間時間"), (Some("まじかん"), "マジかー")] {
        let (mut bridge, mock) = bridge_with_mock();
        bridge.cfg.end_hold = Duration::ZERO;
        bridge.cfg.start_hold = Duration::from_millis(300);
        type_str(&mut bridge, "majika");
        answer_scored(&mock, &["間近", "まじか"], &[-0.5, -1.8]);
        bridge.apply_async_result();
        assert_eq!(bridge.live_preedit(), "間近");
        type_str(&mut bridge, "-");
        answer_scored(&mock, &["マジかー", "間時間"], &[-0.8, -1.2]);
        mock.state
            .next
            .borrow_mut()
            .as_mut()
            .unwrap()
            .corrected_reading = fixed.map(String::from);
        bridge.apply_async_result();
        assert_eq!(bridge.live_preedit(), shown, "{fixed:?}");
    }
}

#[test]
fn a_casual_ending_typed_as_it_is_said_is_no_slip() {
    use super::ranking::casual_ends;
    for (typed, fixed, casual) in [
        ("だめっす", "だめです", true),
        ("ないっすね", "ないですね", true),
        ("おつかれっす", "おつかれす", true),
        ("ありまっす", "あります", false),
        ("そうでっす", "そうです", false),
        ("いいっすよぬ", "いいっすよね", false),
        ("じかんがたりません", "じかんがありません", false),
    ] {
        assert_eq!(casual_ends(typed) > casual_ends(fixed), casual, "{typed}");
    }
}

#[test]
fn what_is_typed_again_is_left_out_of_the_context() {
    let kept = |context: &str, reading: &str| {
        super::state::without_what_is_typed_again(context, reading).into_owned()
    };
    assert_eq!(kept("やまがた", "やまがた"), "");
    assert_eq!(kept("昨日はちゅうけい（", "ちゅうけい"), "昨日は（");
    assert_eq!(kept("ちゅうけいって何？", "ちゅうけいする"), "って何？");
    assert_eq!(kept("かいしゃくはOK", "かいしゃくはOK"), "OK");
    assert_eq!(kept("いかが", "いかが"), "");
    for (context, reading) in [
        ("いかが", "いかがわしい"),
        ("そう", "そう"),
        ("中継", "ちゅうけい"),
        ("ローマ", "roma"),
        ("", "やまがた"),
        ("今日は", ""),
    ] {
        assert_eq!(kept(context, reading), context, "{reading}");
    }
}

#[test]
fn a_word_typed_again_after_its_kana_is_converted_without_that_kana() {
    let (mut bridge, mock) = bridge_with_mock();
    bridge.set_app_context(Some("今日はやまがた"));
    type_str(&mut bridge, "yamagata");
    let asked = mock.state.dispatched.borrow().last().cloned().unwrap();
    assert_eq!((asked.1.as_str(), asked.2.as_str()), ("今日は", "やまがた"));
    assert_eq!(bridge.context(), "今日はやまがた");
}
