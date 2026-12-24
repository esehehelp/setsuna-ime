//! TSF (Text Services Framework) COM interface implementations.
//!
//! Structure mirrors karukan-tsf (MIT/Apache-2.0).

pub mod candidate_window;
pub mod class_factory;
mod color_text;
pub mod composition_sink;
pub mod display_attribute;
pub(crate) mod edit_control;
pub mod edit_session;
pub mod key_event_sink;
pub mod mode;
pub mod mode_popup;
pub(crate) mod paste;
#[cfg(test)]
mod store_tests;
pub mod text_input_processor;
