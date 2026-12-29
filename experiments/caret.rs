use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::*;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Input::Ime::*;
use windows::Win32::UI::Input::KeyboardAndMouse::{GetFocus, SetFocus};
use windows::Win32::UI::TextServices::TF_SS_TRANSITORY;
use windows::Win32::UI::WindowsAndMessaging::*;

struct ITfContext(u32);

#[allow(non_snake_case)]
struct Status {
    dwStaticFlags: u32,
}

impl ITfContext {
    #[allow(non_snake_case)]
    unsafe fn GetStatus(&self) -> Result<Status, ()> {
        Ok(Status { dwStaticFlags: self.0 })
    }
}

include!("../caret_impl.rs");

fn main() {
    let named = std::env::args().nth(1).unwrap() == "yes";
    unsafe {
        let window = CreateWindowExW(
            WS_EX_TOOLWINDOW, w!("STATIC"), PCWSTR::null(), WS_POPUP | WS_VISIBLE,
            21, 65, 640, 350, None, None, None, None,
        ).unwrap();
        let _ = SetFocus(window);
        assert_eq!(GetFocus(), window);
        CreateCaret(window, None, 1, 22).unwrap();
        SetCaretPos(240, 132).unwrap();
        let imc = ImmGetContext(window);
        assert!(!imc.is_invalid());
        let mut form = COMPOSITIONFORM {
            dwStyle: CFS_POINT,
            ptCurrentPos: POINT { x: 48, y: 23 },
            ..Default::default()
        };
        assert!(ImmSetCompositionWindow(imc, &form).as_bool());
        let read = || {
            let mut value = COMPOSITIONFORM::default();
            assert!(ImmGetCompositionWindow(imc, &mut value).as_bool());
            value
        };
        let first = read().ptCurrentPos;
        position_mintty_preedit(&ITfContext(0));
        assert_eq!(read().ptCurrentPos, first);
        for (x, y) in [(240, 132), (452, 236)] {
            SetCaretPos(x, y).unwrap();
            position_mintty_preedit(&ITfContext(TF_SS_TRANSITORY));
            let next = read();
            assert_eq!(next.dwStyle, CFS_POINT);
            assert_eq!(next.ptCurrentPos, if named { POINT { x, y } } else { first });
        }
        form.dwStyle = CFS_RECT;
        form.rcArea = RECT { left: 4, top: 4, right: 500, bottom: 300 };
        assert!(ImmSetCompositionWindow(imc, &form).as_bool());
        position_mintty_preedit(&ITfContext(TF_SS_TRANSITORY));
        assert_eq!(read().dwStyle, CFS_RECT);
        let _ = ImmReleaseContext(window, imc);
        DestroyCaret().unwrap();
        DestroyWindow(window).unwrap();
        println!("PASS named={named}");
    }
}
