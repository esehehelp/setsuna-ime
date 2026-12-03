#[cfg(target_os = "windows")]
pub mod gdi_window;

/// What the popup is placed by: the caret's (the composition's) rect on
/// screen. The window goes below it, or above it near the bottom of the
/// screen (`crate::placement`); `None` keeps the previous position.
pub type Anchor = Option<crate::placement::Rect>;
