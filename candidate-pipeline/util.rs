//! # Pipeline Utilities
//!
//! Small helper functions shared across the `candidate-pipeline` crate.

/// Shorten a fully-qualified Rust type name to just the final segment.
///
/// Strips the module path prefix by taking the last `::` delimited component.
///
/// # Examples
///
/// ```
/// use xai_candidate_pipeline::util::short_type_name;
///
/// assert_eq!(short_type_name("home_mixer::sources::thunder_source::ThunderSource"), "ThunderSource");
/// assert_eq!(short_type_name("SimpleName"), "SimpleName");
/// ```
pub fn short_type_name(full: &'static str) -> &'static str {
    full.rsplit("::").next().unwrap_or(full)
}
