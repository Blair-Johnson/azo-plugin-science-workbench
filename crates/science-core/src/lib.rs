#![forbid(unsafe_code)]

//! Pure Rust domain models, normalization, safe `where` query expression engine,
//! linear-time span anchoring, scanner validation/formatting, and typed wire protocol
//! shared between `science_workbench_wasm` and `science-driver`.

pub mod model;
pub mod normalize;
pub mod protocol;
pub mod query_expr;
pub mod scanner;
#[cfg(feature = "spans")]
pub mod spans;
