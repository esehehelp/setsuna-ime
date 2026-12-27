use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::{Duration, Instant};

use windows::core::*;
use windows::Win32::Foundation::{
    BOOL, E_INVALIDARG, E_NOTIMPL, FALSE, HWND, LPARAM, POINT, RECT, WPARAM,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, IDataObject, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED,
    FORMATETC,
};
use windows::Win32::UI::TextServices::*;
use windows::Win32::UI::WindowsAndMessaging::{DispatchMessageW, PeekMessageW, MSG, PM_REMOVE};

use crate::tsf::key_event_sink::{apply_actions, takes_no_text};
use crate::tsf::text_input_processor::SetsunaTextService;
use setsuna_core::engine_bridge::{Action, EngineBridge};
use setsuna_core::engine_client::{EngineClient, EngineResult};

#[derive(Default)]
struct Field {
    text: RefCell<Vec<u16>>,
    selection: Cell<(i32, i32)>,
    sink: RefCell<Option<ITextStoreACPSink>>,
    lock: Cell<u32>,
    waiting: Cell<u32>,
    in_a_key: Cell<bool>,
    read_only: Cell<bool>,
}

impl Field {
    fn grant(&self, flags: u32) -> HRESULT {
        let sink = self.sink.borrow().clone();
        let Some(sink) = sink else {
            return E_NOTIMPL;
        };
        self.lock.set(flags & TS_LF_READWRITE.0);
        let done = unsafe { sink.OnLockGranted(TEXT_STORE_LOCK_FLAGS(self.lock.get())) };
        self.lock.set(0);
        done.map_or_else(|e| e.code(), |()| HRESULT(0))
    }

    fn grant_waiting(&self) {
        let begin = Instant::now();
        while begin.elapsed() < Duration::from_millis(50) {
            let mut msg = MSG::default();
            while unsafe { PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE) }.as_bool() {
                unsafe { DispatchMessageW(&msg) };
            }
            let flags = self.waiting.replace(0);
            if flags != 0 {
                self.grant(flags).unwrap();
            }
        }
    }

    fn shown(&self) -> String {
        String::from_utf16_lossy(&self.text.borrow())
    }

    fn replace(&self, start: i32, end: i32, new: &[u16]) -> TS_TEXTCHANGE {
        self.text
            .borrow_mut()
            .splice(start as usize..end as usize, new.iter().copied());
        TS_TEXTCHANGE {
            acpStart: start,
            acpOldEnd: end,
            acpNewEnd: start + new.len() as i32,
        }
    }
}

#[implement(ITextStoreACP)]
struct Store(Rc<Field>);

impl ITextStoreACP_Impl for Store_Impl {
    fn AdviseSink(&self, _: *const GUID, punk: Option<&IUnknown>, _: u32) -> Result<()> {
        *self.0.sink.borrow_mut() = Some(punk.ok_or(E_INVALIDARG)?.cast()?);
        Ok(())
    }
    fn UnadviseSink(&self, _: Option<&IUnknown>) -> Result<()> {
        *self.0.sink.borrow_mut() = None;
        Ok(())
    }
    fn RequestLock(&self, flags: u32) -> Result<HRESULT> {
        let sync = flags & TS_LF_SYNC != 0;
        if self.0.lock.get() != 0 || !self.0.in_a_key.get() {
            if sync {
                return Ok(TS_E_SYNCHRONOUS);
            }
            self.0.waiting.set(self.0.waiting.get() | flags);
            return Ok(TS_S_ASYNC);
        }
        Ok(self.0.grant(flags))
    }
    fn GetStatus(&self) -> Result<TS_STATUS> {
        Ok(TS_STATUS {
            dwDynamicFlags: if self.0.read_only.get() {
                TS_SD_READONLY
            } else {
                0
            },
            dwStaticFlags: 0,
        })
    }
    fn QueryInsert(
        &self,
        start: i32,
        end: i32,
        _: u32,
        result_start: *mut i32,
        result_end: *mut i32,
    ) -> Result<()> {
        unsafe {
            *result_start = start;
            *result_end = end;
        }
        Ok(())
    }
    fn GetSelection(
        &self,
        _: u32,
        _: u32,
        selection: *mut TS_SELECTION_ACP,
        fetched: *mut u32,
    ) -> Result<()> {
        let (start, end) = self.0.selection.get();
        unsafe {
            *selection = TS_SELECTION_ACP {
                acpStart: start,
                acpEnd: end,
                style: TS_SELECTIONSTYLE {
                    ase: TS_AE_END,
                    fInterimChar: FALSE,
                },
            };
            *fetched = 1;
        }
        Ok(())
    }
    fn SetSelection(&self, _: u32, selection: *const TS_SELECTION_ACP) -> Result<()> {
        let s = unsafe { *selection };
        self.0.selection.set((s.acpStart, s.acpEnd));
        Ok(())
    }
    fn GetText(
        &self,
        start: i32,
        end: i32,
        plain: PWSTR,
        asked: u32,
        given: *mut u32,
        runs: *mut TS_RUNINFO,
        runs_asked: u32,
        runs_given: *mut u32,
        next: *mut i32,
    ) -> Result<()> {
        let text = self.0.text.borrow();
        let end = if end < 0 { text.len() as i32 } else { end };
        let part = &text[start as usize..end as usize];
        let n = if asked == 0 {
            part.len()
        } else {
            part.len().min(asked as usize)
        };
        unsafe {
            if asked > 0 {
                core::ptr::copy_nonoverlapping(part.as_ptr(), plain.0, n);
            }
            *given = if asked > 0 { n as u32 } else { 0 };
            *runs_given = 0;
            if runs_asked > 0 && n > 0 {
                *runs = TS_RUNINFO {
                    uCount: n as u32,
                    r#type: TS_RT_PLAIN,
                };
                *runs_given = 1;
            }
            *next = start + n as i32;
        }
        Ok(())
    }
    fn SetText(
        &self,
        _: u32,
        start: i32,
        end: i32,
        text: &PCWSTR,
        len: u32,
    ) -> Result<TS_TEXTCHANGE> {
        let new = if len == 0 {
            &[][..]
        } else {
            unsafe { core::slice::from_raw_parts(text.0, len as usize) }
        };
        Ok(self.0.replace(start, end, new))
    }
    fn GetFormattedText(&self, _: i32, _: i32) -> Result<IDataObject> {
        Err(E_NOTIMPL.into())
    }
    fn GetEmbedded(&self, _: i32, _: *const GUID, _: *const GUID) -> Result<IUnknown> {
        Err(E_NOTIMPL.into())
    }
    fn QueryInsertEmbedded(&self, _: *const GUID, _: *const FORMATETC) -> Result<BOOL> {
        Ok(FALSE)
    }
    fn InsertEmbedded(
        &self,
        _: u32,
        _: i32,
        _: i32,
        _: Option<&IDataObject>,
    ) -> Result<TS_TEXTCHANGE> {
        Err(E_NOTIMPL.into())
    }
    fn InsertTextAtSelection(
        &self,
        flags: u32,
        text: &PCWSTR,
        len: u32,
        start: *mut i32,
        end: *mut i32,
        change: *mut TS_TEXTCHANGE,
    ) -> Result<()> {
        let (from, to) = self.0.selection.get();
        let mut done = TS_TEXTCHANGE {
            acpStart: from,
            acpOldEnd: to,
            acpNewEnd: to,
        };
        if flags & TS_IAS_QUERYONLY == 0 {
            let new = unsafe { core::slice::from_raw_parts(text.0, len as usize) };
            done = self.0.replace(from, to, new);
        }
        unsafe {
            if !start.is_null() {
                *start = from;
            }
            if !end.is_null() {
                *end = done.acpNewEnd;
            }
            if !change.is_null() {
                *change = done;
            }
        }
        Ok(())
    }
    fn InsertEmbeddedAtSelection(
        &self,
        _: u32,
        _: Option<&IDataObject>,
        _: *mut i32,
        _: *mut i32,
        _: *mut TS_TEXTCHANGE,
    ) -> Result<()> {
        Err(E_NOTIMPL.into())
    }
    fn RequestSupportedAttrs(&self, _: u32, _: u32, _: *const GUID) -> Result<()> {
        Ok(())
    }
    fn RequestAttrsAtPosition(&self, _: i32, _: u32, _: *const GUID, _: u32) -> Result<()> {
        Ok(())
    }
    fn RequestAttrsTransitioningAtPosition(
        &self,
        _: i32,
        _: u32,
        _: *const GUID,
        _: u32,
    ) -> Result<()> {
        Ok(())
    }
    fn FindNextAttrTransition(
        &self,
        _: i32,
        _: i32,
        _: u32,
        _: *const GUID,
        _: u32,
        _: *mut i32,
        _: *mut BOOL,
        _: *mut i32,
    ) -> Result<()> {
        Err(E_NOTIMPL.into())
    }
    fn RetrieveRequestedAttrs(&self, _: u32, _: *mut TS_ATTRVAL, fetched: *mut u32) -> Result<()> {
        unsafe { *fetched = 0 };
        Ok(())
    }
    fn GetEndACP(&self) -> Result<i32> {
        Ok(self.0.text.borrow().len() as i32)
    }
    fn GetActiveView(&self) -> Result<u32> {
        Ok(1)
    }
    fn GetACPFromPoint(&self, _: u32, _: *const POINT, _: u32) -> Result<i32> {
        Err(E_NOTIMPL.into())
    }
    fn GetTextExt(
        &self,
        _: u32,
        _: i32,
        _: i32,
        rect: *mut RECT,
        clipped: *mut BOOL,
    ) -> Result<()> {
        unsafe {
            *rect = RECT::default();
            *clipped = FALSE;
        }
        Ok(())
    }
    fn GetScreenExt(&self, _: u32) -> Result<RECT> {
        Ok(RECT::default())
    }
    fn GetWnd(&self, _: u32) -> Result<HWND> {
        Ok(HWND::default())
    }
}

struct Typing {
    field: Rc<Field>,
    context: ITfContext,
    service: ComObject<SetsunaTextService>,
    document: ITfDocumentMgr,
    threads: ITfThreadMgr,
}

impl Typing {
    fn new() -> Self {
        let field = Rc::new(Field::default());
        let store: ITextStoreACP = Store(field.clone()).into();
        unsafe {
            CoInitializeEx(None, COINIT_APARTMENTTHREADED).unwrap();
            let threads: ITfThreadMgr =
                CoCreateInstance(&CLSID_TF_ThreadMgr, None, CLSCTX_INPROC_SERVER).unwrap();
            let mut client = 0;
            threads
                .cast::<ITfThreadMgrEx>()
                .unwrap()
                .ActivateEx(&mut client, TF_TMAE_NOACTIVATETIP)
                .unwrap();
            let document = threads.CreateDocumentMgr().unwrap();
            let mut context = None;
            let mut cookie = 0;
            document
                .CreateContext(client, 0, &store, &mut context, &mut cookie)
                .unwrap();
            let context = context.unwrap();
            document.Push(&context).unwrap();
            let service = ComObject::new(SetsunaTextService::new());
            service.inner.borrow_mut().client_id = client;
            Self {
                field,
                context,
                service,
                document,
                threads,
            }
        }
    }

    fn apply(&self, in_a_key: bool, actions: Vec<Action>) {
        self.field.in_a_key.set(in_a_key);
        apply_actions(&self.service, &self.context, actions).unwrap();
        self.field.in_a_key.set(false);
    }

    fn composing(&self) -> bool {
        self.service.inner.borrow().composition.is_some()
    }

    fn press(&self, vk: u16, held: &[usize], asks_first: bool) -> bool {
        use windows::Win32::UI::Input::KeyboardAndMouse::SetKeyboardState;
        let mut state = [0u8; 256];
        for &k in held {
            state[k] = 0x80;
        }
        unsafe { SetKeyboardState(&state) }.unwrap();
        self.field.in_a_key.set(true);
        let keys: ITfKeyEventSink = self.service.to_interface();
        let key = WPARAM(usize::from(vk));
        let eaten = unsafe {
            (!asks_first
                || keys
                    .OnTestKeyDown(&self.context, key, LPARAM(0))
                    .unwrap()
                    .as_bool())
                && keys
                    .OnKeyDown(&self.context, key, LPARAM(0))
                    .unwrap()
                    .as_bool()
        };
        self.field.in_a_key.set(false);
        unsafe { SetKeyboardState(&[0u8; 256]) }.unwrap();
        eaten
    }
}

#[test]
fn a_paste_key_goes_to_the_app_after_what_is_typed_is_committed() {
    const CTRL: usize = 0x11;
    const SHIFT: usize = 0x10;
    let t = Typing::new();
    for asks_first in [true, false] {
        for (vk, held) in [
            (0x56, &[CTRL][..]),
            (0x56, &[CTRL, SHIFT][..]),
            (0x2D, &[SHIFT][..]),
        ] {
            let before = t.field.shown();
            for key in *b"KONO" {
                assert!(t.press(u16::from(key), &[], asks_first));
            }
            assert!(t.composing());
            assert!(!t.press(0x43, &[CTRL], asks_first));
            assert!(t.composing());
            assert!(!t.press(vk, held, asks_first));
            assert!(!t.composing(), "{vk:#x} {held:?}");
            assert_eq!(t.field.shown().chars().count(), before.chars().count() + 2);
        }
    }
}

#[test]
fn the_convert_key_takes_the_selected_text_and_escape_puts_it_back() {
    const CONVERT: u16 = 0x1C;
    const SPACE: u16 = 0x20;
    let t = Typing::new();
    let text: Vec<u16> = "あのきしゃが、abc".encode_utf16().collect();
    t.field.replace(0, 0, &text);
    let select = |from: i32, to: i32| t.field.selection.set((from, to));
    for (key, by_space) in [(CONVERT, false), (SPACE, true)] {
        t.service.inner.borrow_mut().space_reconverts = by_space;
        for asks_first in [true, false] {
            for (from, to) in [(2, 2), (8, 10)] {
                select(from, to);
                assert!(!t.press(key, &[], asks_first), "{key:#x} {from}");
                assert!(!t.composing());
            }
            select(2, 6);
            assert!(t.press(key, &[], asks_first));
            assert!(t.composing());
            assert_eq!(t.field.shown(), "あのきしゃが、abc");
            assert!(t.press(0x1B, &[], asks_first));
            assert!(!t.composing());
            assert_eq!(t.field.shown(), "あのきしゃが、abc");
        }
    }
    select(2, 5);
    assert!(t.press(CONVERT, &[], true));
    assert!(t.press(0x76, &[], true));
    assert!(t.press(0x0D, &[], true));
    assert!(!t.composing());
    assert_eq!(t.field.shown(), "あのキシャが、abc");
}

#[derive(Default)]
struct Translator {
    requests: RefCell<Vec<(u64, String)>>,
    reply: Cell<Option<(u64, Option<String>)>>,
    conversion_id: Cell<u64>,
    conversion: Cell<Option<EngineResult>>,
    synchronous: Cell<bool>,
    refuse: Cell<bool>,
}

struct TranslationClient(Rc<Translator>);

impl EngineClient for TranslationClient {
    fn dispatch(&self, id: u64, _: &str, _: &str) {
        self.0.conversion_id.set(id);
    }

    fn take_latest(&self) -> Option<EngineResult> {
        self.0.conversion.take()
    }

    fn is_ready(&self) -> bool {
        true
    }

    fn has_translator(&self) -> bool {
        true
    }

    fn translate(&self, _: &str, _: Duration) -> Option<String> {
        self.0.synchronous.set(true);
        None
    }

    fn start_translate(&self, id: u64, text: &str) -> bool {
        self.0.requests.borrow_mut().push((id, text.into()));
        !self.0.refuse.get()
    }

    fn take_translation(&self) -> Option<(u64, Option<String>)> {
        self.0.reply.take()
    }
}

impl Typing {
    fn translator(&self) -> Rc<Translator> {
        let client = Rc::new(Translator::default());
        let mut inner = self.service.inner.borrow_mut();
        inner.translate_keys = crate::keymap::TranslateKeys::from_config(&inner.cfg.frontend).0;
        inner.engine = EngineBridge::new(Some(Box::new(TranslationClient(client.clone()))));
        client
    }

    fn deliver(&self, client: &Translator, request: usize, text: &str) {
        let id = client.requests.borrow()[request].0;
        client.reply.set(Some((id, Some(text.into()))));
        let actions = self.service.inner.borrow_mut().engine.apply_async_result();
        self.apply(false, actions);
        self.field.grant_waiting();
    }
}

const F11: u16 = 0x7A;

#[test]
fn f11_queues_once_and_never_waits_even_if_the_queue_refuses() {
    let t = Typing::new();
    let client = t.translator();
    assert!(!t.press(F11, &[], true));
    for key in *b"KA" {
        assert!(t.press(key.into(), &[], true));
    }
    client.refuse.set(true);
    assert!(t.press(F11, &[], true));
    assert!(!client.synchronous.get());
    assert_eq!(t.field.shown(), "か");
    client.refuse.set(false);
    assert!(t.press(F11, &[], true));
    assert!(t.press(F11, &[], false));
    assert_eq!(client.requests.borrow().len(), 2);
    assert_eq!(client.requests.borrow()[1].1, "か");
    t.deliver(&client, 1, "English");
    assert_eq!(t.field.shown(), "English");
    assert!(t.press(0x0D, &[], true));
    assert!(!t.composing());
    assert_eq!(t.field.shown(), "English");
}

#[test]
fn f11_keeps_the_selection_until_delivery_and_ignores_a_cancelled_reply() {
    let t = Typing::new();
    let client = t.translator();
    t.field
        .replace(0, 0, &"前かさ後".encode_utf16().collect::<Vec<_>>());
    t.field.selection.set((1, 3));
    assert!(t.press(F11, &[], true));
    assert!(!client.synchronous.get());
    assert!(t.composing());
    assert_eq!(t.field.shown(), "前かさ後");
    assert_eq!(client.requests.borrow()[0].1, "かさ");
    assert!(t.press(0x1B, &[], true));
    assert!(!t.composing());
    t.field.selection.set((1, 3));
    assert!(t.press(F11, &[], false));
    t.deliver(&client, 0, "stale");
    assert_eq!(t.field.shown(), "前かさ後");
    t.deliver(&client, 1, "umbrella");
    assert_eq!(t.field.shown(), "前umbrella後");
    assert!(t.press(0x1B, &[], true));
    assert_eq!(t.field.shown(), "前かさ後");
}

#[test]
fn f11_retries_a_changed_source_without_falling_back_to_sync() {
    let t = Typing::new();
    let client = t.translator();
    for key in *b"KASANO" {
        assert!(t.press(key.into(), &[], true));
    }
    assert!(t.press(F11, &[], true));
    client.conversion.set(Some(EngineResult {
        req_id: client.conversion_id.get(),
        reading: "かさの".into(),
        candidates: vec!["傘の".into()],
        ..Default::default()
    }));
    client.refuse.set(true);
    t.deliver(&client, 0, "stale");
    assert_eq!(t.field.shown(), "傘の");
    assert_eq!(client.requests.borrow()[1].1, "傘の");
    assert!(!client.synchronous.get());
}

#[test]
fn f11_replies_do_not_follow_a_ctrl_conversion_or_focus_change() {
    let t = Typing::new();
    let client = t.translator();
    assert!(t.press(b'A'.into(), &[], true));
    assert!(t.press(F11, &[], true));
    assert!(t.press(b'I'.into(), &[0x11], true));
    t.deliver(&client, 0, "stale");
    assert_eq!(t.field.shown(), "ア");
    assert_eq!(client.requests.borrow().len(), 1);
    assert!(t.press(F11, &[], true));
    let sink: ITfThreadMgrEventSink = t.service.to_interface();
    unsafe { sink.OnSetFocus(None, None) }.unwrap();
    t.deliver(&client, 1, "stale");
    assert_eq!(t.field.shown(), "ア");
}

impl Drop for Typing {
    fn drop(&mut self) {
        unsafe {
            let _ = self.document.Pop(TF_POPF_ALL);
            let _ = self.threads.Deactivate();
        }
    }
}

fn preedit(text: &str) -> Action {
    Action::UpdatePreedit { text: text.into() }
}

fn commit(text: &str) -> Action {
    Action::Commit { text: text.into() }
}

#[test]
fn a_conversion_is_drawn_late_where_an_edit_outside_a_key_is_refused() {
    let t = Typing::new();
    t.apply(true, vec![preedit("わた")]);
    assert_eq!(t.field.shown(), "わた");
    t.apply(false, vec![preedit("渡")]);
    assert_eq!(t.field.shown(), "わた");
    t.field.grant_waiting();
    assert_eq!(t.field.shown(), "渡");
    assert!(t.composing());
    t.apply(false, vec![preedit("渡名")]);
    t.apply(false, vec![preedit("渡辺")]);
    t.field.grant_waiting();
    assert_eq!(t.field.shown(), "渡辺");
    t.apply(true, vec![commit("渡辺")]);
    assert_eq!(t.field.shown(), "渡辺");
    assert!(!t.composing());
}

#[test]
fn a_key_before_the_late_edit_takes_it_along() {
    let t = Typing::new();
    t.apply(true, vec![preedit("わた")]);
    t.apply(false, vec![preedit("渡")]);
    t.apply(true, vec![commit("渡辺"), preedit("さ")]);
    assert_eq!(t.field.shown(), "渡辺さ");
    t.field.grant_waiting();
    assert_eq!(t.field.shown(), "渡辺さ");
    assert!(t.composing());
}

#[test]
fn a_commit_outside_a_key_is_not_lost() {
    let t = Typing::new();
    t.apply(true, vec![preedit("わたなべ")]);
    t.apply(false, vec![commit("渡辺")]);
    assert_eq!(t.field.shown(), "わたなべ");
    t.apply(true, vec![preedit("さ")]);
    assert_eq!(t.field.shown(), "渡辺さ");
    t.apply(false, vec![commit("差")]);
    t.field.grant_waiting();
    assert_eq!(t.field.shown(), "渡辺差");
    assert!(!t.composing());
}

#[test]
fn a_read_only_field_takes_no_text() {
    let t = Typing::new();
    assert!(!takes_no_text(&t.context));
    t.field.read_only.set(true);
    assert!(takes_no_text(&t.context));
    t.field.read_only.set(false);
    let compartments: ITfCompartmentMgr = t.context.cast().unwrap();
    let client = t.service.inner.borrow().client_id;
    for guid in [
        GUID_COMPARTMENT_KEYBOARD_DISABLED,
        GUID_COMPARTMENT_EMPTYCONTEXT,
    ] {
        let compartment = unsafe { compartments.GetCompartment(&guid) }.unwrap();
        crate::tsf::mode::write_open(&compartment, client, true).unwrap();
        assert!(takes_no_text(&t.context));
        crate::tsf::mode::write_open(&compartment, client, false).unwrap();
        assert!(!takes_no_text(&t.context));
    }
}
