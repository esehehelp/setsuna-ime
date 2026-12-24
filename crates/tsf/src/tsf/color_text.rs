use std::ffi::c_void;

use windows::core::{s, w, Interface, Result, GUID, HRESULT, PCSTR, PCWSTR};
use windows::Win32::Foundation::{COLORREF, E_FAIL, RECT};
use windows::Win32::Graphics::Direct2D::Common::*;
use windows::Win32::Graphics::Direct2D::*;
use windows::Win32::Graphics::DirectWrite::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::HDC;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
};

type CreateD2D = unsafe extern "system" fn(
    D2D1_FACTORY_TYPE,
    *const GUID,
    *const c_void,
    *mut *mut c_void,
) -> HRESULT;
type CreateDWrite =
    unsafe extern "system" fn(DWRITE_FACTORY_TYPE, *const GUID, *mut *mut c_void) -> HRESULT;

pub(super) fn has_emoji(text: &str) -> bool {
    text.chars()
        .any(|c| matches!(c, '\u{FE0F}' | '\u{1F000}'..='\u{1FAFF}'))
}

pub(super) fn emoji_width(text: &str, px: i32) -> i32 {
    let mut joined = false;
    let mut tenths = 0;
    for c in text.chars() {
        tenths += match c {
            '\u{FE0F}' | '\u{200D}' | '\u{1F3FB}'..='\u{1F3FF}' => 0,
            _ if joined => 0,
            _ if c.is_ascii() => 7,
            _ => 14,
        };
        joined = c == '\u{200D}';
    }
    tenths * px / 10
}

pub(super) struct ColorRow<'a> {
    pub text: &'a str,
    pub top: i32,
    pub color: COLORREF,
}

pub(super) struct ColorText {
    target: ID2D1DCRenderTarget,
    write: IDWriteFactory,
}

fn color(c: COLORREF) -> D2D1_COLOR_F {
    let part = |shift: u32| ((c.0 >> shift) & 0xff) as f32 / 255.0;
    D2D1_COLOR_F {
        r: part(0),
        g: part(8),
        b: part(16),
        a: 1.0,
    }
}

unsafe fn entry(dll: PCWSTR, name: PCSTR) -> Result<unsafe extern "system" fn() -> isize> {
    unsafe {
        let module = LoadLibraryExW(dll, None, LOAD_LIBRARY_SEARCH_SYSTEM32)?;
        GetProcAddress(module, name).ok_or_else(|| E_FAIL.into())
    }
}

impl ColorText {
    pub(super) fn new() -> Result<Self> {
        unsafe {
            let create: CreateD2D =
                std::mem::transmute(entry(w!("d2d1.dll"), s!("D2D1CreateFactory"))?);
            let mut factory: Option<ID2D1Factory> = None;
            create(
                D2D1_FACTORY_TYPE_SINGLE_THREADED,
                &ID2D1Factory::IID,
                std::ptr::null(),
                &mut factory as *mut _ as *mut *mut c_void,
            )
            .ok()?;
            let create: CreateDWrite =
                std::mem::transmute(entry(w!("dwrite.dll"), s!("DWriteCreateFactory"))?);
            let mut write: Option<IDWriteFactory> = None;
            create(
                DWRITE_FACTORY_TYPE_SHARED,
                &IDWriteFactory::IID,
                &mut write as *mut _ as *mut *mut c_void,
            )
            .ok()?;
            let target =
                factory
                    .ok_or(E_FAIL)?
                    .CreateDCRenderTarget(&D2D1_RENDER_TARGET_PROPERTIES {
                        r#type: D2D1_RENDER_TARGET_TYPE_SOFTWARE,
                        pixelFormat: D2D1_PIXEL_FORMAT {
                            format: DXGI_FORMAT_B8G8R8A8_UNORM,
                            alphaMode: D2D1_ALPHA_MODE_IGNORE,
                        },
                        dpiX: 96.0,
                        dpiY: 96.0,
                        usage: D2D1_RENDER_TARGET_USAGE_GDI_COMPATIBLE,
                        minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
                    })?;
            let write = write.ok_or(E_FAIL)?;
            Ok(Self { target, write })
        }
    }

    pub(super) unsafe fn draw(
        &self,
        hdc: HDC,
        area: RECT,
        row_h: i32,
        px: i32,
        rows: &[ColorRow],
    ) -> Result<()> {
        unsafe {
            let format = self.write.CreateTextFormat(
                w!("Segoe UI Emoji"),
                None,
                DWRITE_FONT_WEIGHT_NORMAL,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                px as f32,
                w!("ja-jp"),
            )?;
            format.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP)?;
            format.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER)?;
            self.target.BindDC(hdc, &area)?;
            let brush = self
                .target
                .CreateSolidColorBrush(&color(rows[0].color), None)?;
            self.target.BeginDraw();
            for row in rows {
                let wide: Vec<u16> = row.text.encode_utf16().collect();
                let top = (row.top - area.top) as f32;
                let place = D2D_RECT_F {
                    left: 0.0,
                    top,
                    right: (area.right - area.left) as f32,
                    bottom: top + row_h as f32,
                };
                brush.SetColor(&color(row.color));
                self.target.DrawText(
                    &wide,
                    &format,
                    &place,
                    &brush,
                    D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT,
                    DWRITE_MEASURING_MODE_NATURAL,
                );
            }
            self.target.EndDraw(None, None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_emoji_is_as_wide_as_it_is_drawn() {
        assert!(has_emoji("❤️") && has_emoji("😊の") && !has_emoji("☆") && !has_emoji("♥"));
        for one in ["😊", "❤️", "👨‍💻", "👩‍❤️‍💋‍👨"] {
            assert_eq!(emoji_width(one, 20), 28, "{one}");
        }
        assert_eq!(emoji_width("😊ab", 20), 56);
    }
}
