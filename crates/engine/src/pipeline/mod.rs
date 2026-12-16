//! The conversion pipeline, one module per stage:
//!
//!   proposal (encode + forward + log-softmax)
//!   -> decode (greedy / prefix beam)
//!   -> pool (detokenize, normalize, dedup, fallback)
//!
//! An AR model (`ar`, `ar_native`) takes the proposal's and the beam's place
//! with its encoder and its search. A reading corrector
//! (`correct`) may rewrite the reading before any of it.
//!
//! with symbol token turning each run of symbols into one token and back,
//! and chunk
//! wrapping that per chunk of a long reading.

pub mod ar;
pub mod ar_native;
pub mod artifact_load;
pub mod chunk;
pub mod correct;
pub mod crf;
pub mod ctc_score;
pub mod decode;
pub mod joint;
pub mod lse;
pub mod native_encoder;
pub mod pool;
pub mod proposal;
pub mod reranker;
pub mod symtoken;
