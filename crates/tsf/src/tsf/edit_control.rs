use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::UI::Controls::RichEdit::{CHARRANGE, EM_GETTEXTRANGE, TEXTRANGEW};
use windows::Win32::UI::Controls::{EM_GETPASSWORDCHAR, EM_GETSEL};
use windows::Win32::UI::Input::Ime::{IMR_RECONVERTSTRING, RECONVERTSTRING};
use windows::Win32::UI::Input::KeyboardAndMouse::GetFocus;
use windows::Win32::UI::TextServices::{ITfContext, TF_SS_TRANSITORY};
use windows::Win32::UI::WindowsAndMessaging::{
    GetClassNameW, IsWindowUnicode, SendMessageW, WM_GETTEXT, WM_GETTEXTLENGTH, WM_IME_REQUEST,
};

const LONGEST_TEXT: usize = 1 << 20;
const LONGEST_ANSWER: usize = 1 << 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Edit,
    RichEdit,
}

pub(crate) fn focused_without_a_document(context: &ITfContext) -> Option<HWND> {
    let status = unsafe { context.GetStatus() }.ok()?;
    if status.dwStaticFlags & TF_SS_TRANSITORY == 0 {
        return None;
    }
    let window = unsafe { GetFocus() };
    (window.0 as usize != 0 && unsafe { IsWindowUnicode(window) }.as_bool()).then_some(window)
}

fn kind_of(window: HWND) -> Option<Kind> {
    let mut name = [0u16; 128];
    let n = unsafe { GetClassNameW(window, &mut name) };
    let name = String::from_utf16_lossy(&name[..usize::try_from(n).ok()?]).to_ascii_lowercase();
    if name.contains("richedit") {
        Some(Kind::RichEdit)
    } else {
        name.contains("edit").then_some(Kind::Edit)
    }
}

fn send(window: HWND, message: u32, w: usize, l: isize) -> isize {
    unsafe { SendMessageW(window, message, WPARAM(w), LPARAM(l)) }.0
}

fn text_of(window: HWND, kind: Kind, from: usize, to: usize) -> Option<Vec<u16>> {
    if kind == Kind::RichEdit {
        let mut text = vec![0u16; to - from + 1];
        let range = TEXTRANGEW {
            chrg: CHARRANGE {
                cpMin: i32::try_from(from).ok()?,
                cpMax: i32::try_from(to).ok()?,
            },
            lpstrText: windows::core::PWSTR(text.as_mut_ptr()),
        };
        let n = send(window, EM_GETTEXTRANGE, 0, &raw const range as isize);
        text.truncate(usize::try_from(n).ok()?);
        return Some(text);
    }
    let len = usize::try_from(send(window, WM_GETTEXTLENGTH, 0, 0)).ok()?;
    if len > LONGEST_TEXT {
        return None;
    }
    let mut text = vec![0u16; len + 1];
    let n = send(window, WM_GETTEXT, text.len(), text.as_mut_ptr() as isize);
    text.truncate(usize::try_from(n).ok()?);
    text.get(from..to).map(<[u16]>::to_vec)
}

fn selection_of(window: HWND) -> Option<(Kind, usize, usize)> {
    let kind = kind_of(window)?;
    if send(window, EM_GETPASSWORDCHAR, 0, 0) != 0 {
        return None;
    }
    let (mut from, mut to) = (0u32, 0u32);
    send(
        window,
        EM_GETSEL,
        &raw mut from as usize,
        &raw mut to as isize,
    );
    (from <= to).then_some((kind, from as usize, to as usize))
}

pub(crate) fn text_before(window: HWND, units: usize) -> Option<String> {
    let (kind, from, _) = selection_of(window)?;
    let text = text_of(window, kind, from.saturating_sub(units), from)?;
    let text = String::from_utf16_lossy(&text);
    Some(text.trim_start_matches('\u{FFFD}').to_string())
}

pub(crate) fn selected(window: HWND, units: usize) -> Option<String> {
    let text = match selection_of(window) {
        Some((_, from, to)) if from == to || to - from > units => return None,
        Some((kind, from, to)) => text_of(window, kind, from, to)?,
        None => return None,
    };
    String::from_utf16(&text).ok()
}

pub(crate) fn offered(window: HWND, units: usize) -> Option<String> {
    if kind_of(window).is_some() {
        return None;
    }
    let ask = |at: isize| {
        let size = send(window, WM_IME_REQUEST, IMR_RECONVERTSTRING as usize, at);
        usize::try_from(size).ok().filter(|&n| n > 0)
    };
    const HEAD: usize = std::mem::size_of::<RECONVERTSTRING>();
    let size = ask(0).filter(|n| (HEAD..=LONGEST_ANSWER).contains(n))?;
    let mut answer = vec![0u32; size.div_ceil(4)];
    answer[0] = size as u32;
    ask(answer.as_mut_ptr() as isize)?;
    let head = unsafe { std::ptr::read(answer.as_ptr().cast::<RECONVERTSTRING>()) };
    let from = head.dwStrOffset as usize + head.dwCompStrOffset as usize;
    let len = head.dwCompStrLen as usize;
    if len == 0 || len > units || from & 1 != 0 || from + 2 * len > size {
        return None;
    }
    let text = unsafe {
        std::slice::from_raw_parts(answer.as_ptr().cast::<u8>().add(from).cast::<u16>(), len)
    };
    String::from_utf16(text).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::core::{w, HSTRING, PCWSTR};
    use windows::Win32::System::LibraryLoader::LoadLibraryW;
    use windows::Win32::UI::Controls::EM_SETPASSWORDCHAR;
    use windows::Win32::UI::Controls::EM_SETSEL;
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DestroyWindow, ES_MULTILINE, WINDOW_EX_STYLE, WINDOW_STYLE,
    };

    fn control(class: PCWSTR, text: &str) -> HWND {
        unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                class,
                &HSTRING::from(text),
                WINDOW_STYLE(ES_MULTILINE as u32),
                0,
                0,
                200,
                100,
                None,
                None,
                None,
                None,
            )
        }
        .unwrap()
    }

    #[test]
    fn an_edit_control_tells_its_selection_and_the_text_before_it() {
        unsafe { LoadLibraryW(w!("Msftedit.dll")) }.unwrap();
        for (class, newline) in [(w!("EDIT"), 2), (w!("RICHEDIT50W"), 1)] {
            let window = control(class, "一行目\r\nあの記者が来た");
            let from = 3 + newline + 2;
            send(window, EM_SETSEL, from, from as isize + 2);
            assert_eq!(selected(window, 100).as_deref(), Some("記者"));
            assert_eq!(selected(window, 1), None);
            assert_eq!(text_before(window, 2).as_deref(), Some("あの"));
            assert!(text_before(window, 100).unwrap().starts_with("一行目"));
            assert_eq!(offered(window, 100), None);
            send(window, EM_SETSEL, 1, 1);
            assert_eq!(selected(window, 100), None);
            assert_eq!(text_before(window, 100).as_deref(), Some("一"));
            unsafe { DestroyWindow(window) }.unwrap();
        }
    }

    #[test]
    fn a_password_and_other_windows_tell_nothing() {
        let window = control(w!("EDIT"), "ひみつ");
        send(window, EM_SETPASSWORDCHAR, '*' as usize, 0);
        send(window, EM_SETSEL, 0, -1);
        assert_eq!(selected(window, 100), None);
        assert_eq!(text_before(window, 100), None);
        unsafe { DestroyWindow(window) }.unwrap();
        let window = control(w!("STATIC"), "ラベル");
        assert_eq!(selected(window, 100), None);
        assert_eq!(text_before(window, 100), None);
        assert_eq!(offered(window, 100), None);
        unsafe { DestroyWindow(window) }.unwrap();
    }
}
