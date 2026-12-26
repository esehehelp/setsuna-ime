use std::cell::Cell;

use windows::Win32::Foundation::HWND;
use windows::Win32::System::Threading::GetCurrentProcessId;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, MapVirtualKeyW, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT,
    KEYBD_EVENT_FLAGS, KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, MAPVK_VK_TO_VSC, VIRTUAL_KEY,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetGUIThreadInfo, GetWindowThreadProcessId, SetTimer, GUITHREADINFO,
};

use crate::keymap::Mods;

pub(crate) const TIMER_PASTE: usize = 0x5E8;
const AFTER_MS: u32 = 40;
const CTRL: u16 = 0x11;
const SHIFT: u16 = 0x10;
const INSERT: u16 = 0x2D;

#[derive(Clone, Copy)]
pub(crate) struct Paste {
    vk: u16,
    ctrl: bool,
    shift: bool,
    focus: HWND,
}

thread_local! {
    static WAITING: Cell<Option<Paste>> = const { Cell::new(None) };
}

fn focus_of_this_process() -> Option<HWND> {
    let mut info = GUITHREADINFO {
        cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
        ..Default::default()
    };
    let mut process = 0;
    unsafe {
        GetGUIThreadInfo(0, &mut info).ok()?;
        GetWindowThreadProcessId(info.hwndFocus, Some(&mut process));
    }
    (process != 0 && process == unsafe { GetCurrentProcessId() }).then_some(info.hwndFocus)
}

fn strokes(vk: u16, ctrl: bool, shift: bool, down: impl Fn(u16) -> bool) -> Vec<(u16, bool)> {
    let missing: Vec<u16> = [(CTRL, ctrl), (SHIFT, shift)]
        .into_iter()
        .filter(|&(m, wanted)| wanted && !down(m))
        .map(|(m, _)| m)
        .collect();
    let extra: Vec<u16> = [(CTRL, ctrl), (SHIFT, shift)]
        .into_iter()
        .filter(|&(m, wanted)| !wanted && down(m))
        .map(|(m, _)| m)
        .collect();
    let mut out: Vec<(u16, bool)> = Vec::new();
    if down(vk) {
        out.push((vk, false));
    }
    out.extend(extra.iter().map(|&m| (m, false)));
    out.extend(missing.iter().map(|&m| (m, true)));
    out.extend([(vk, true), (vk, false)]);
    out.extend(missing.iter().rev().map(|&m| (m, false)));
    out.extend(extra.iter().rev().map(|&m| (m, true)));
    out
}

impl Paste {
    pub(crate) fn of_the_focus(vk: u32, mods: Mods) -> Option<Self> {
        Some(Self {
            vk: vk as u16,
            ctrl: mods.ctrl,
            shift: mods.shift,
            focus: focus_of_this_process()?,
        })
    }

    pub(crate) fn send_later(self, timer_window: HWND) -> bool {
        if timer_window.0 as usize == 0 {
            return false;
        }
        let set = unsafe { SetTimer(timer_window, TIMER_PASTE, AFTER_MS, None) } != 0;
        if set {
            WAITING.with(|w| w.set(Some(self)));
        }
        set
    }
}

pub(crate) fn send_waiting() {
    let Some(paste) = WAITING.with(Cell::take) else {
        return;
    };
    if focus_of_this_process() != Some(paste.focus) {
        setsuna_core::diagnostics::log("a paste: the focus moved, the key is dropped");
        return;
    }
    let down = |vk: u16| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0;
    let inputs: Vec<INPUT> = strokes(paste.vk, paste.ctrl, paste.shift, down)
        .into_iter()
        .map(|(vk, press)| {
            let mut flags = KEYBD_EVENT_FLAGS(0);
            if !press {
                flags |= KEYEVENTF_KEYUP;
            }
            if vk == INSERT {
                flags |= KEYEVENTF_EXTENDEDKEY;
            }
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VIRTUAL_KEY(vk),
                        wScan: unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC) } as u16,
                        dwFlags: flags,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            }
        })
        .collect();
    let sent = unsafe { SendInput(&inputs, std::mem::size_of::<INPUT>() as i32) };
    setsuna_core::diagnostics::log(format!("a paste: sent {sent} of {} strokes", inputs.len()));
}

#[cfg(test)]
mod tests {
    use super::*;

    const V: u16 = 0x56;

    #[test]
    fn the_modifiers_let_go_meanwhile_are_pressed_again() {
        assert_eq!(
            strokes(V, true, false, |k| k == CTRL),
            [(V, true), (V, false)]
        );
        assert_eq!(
            strokes(V, true, false, |k| k == CTRL || k == V),
            [(V, false), (V, true), (V, false)]
        );
        assert_eq!(
            strokes(V, true, true, |_| false),
            [
                (CTRL, true),
                (SHIFT, true),
                (V, true),
                (V, false),
                (SHIFT, false),
                (CTRL, false)
            ]
        );
        assert_eq!(
            strokes(INSERT, false, true, |k| k == SHIFT),
            [(INSERT, true), (INSERT, false)]
        );
        assert_eq!(
            strokes(V, true, false, |k| k == CTRL || k == SHIFT),
            [(SHIFT, false), (V, true), (V, false), (SHIFT, true)]
        );
    }

    #[test]
    fn a_window_of_another_process_gets_no_key() {
        send_waiting();
        assert!(focus_of_this_process().is_none());
    }
}
