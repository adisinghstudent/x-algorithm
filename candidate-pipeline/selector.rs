//! # Candidate Selector Trait
//!
//! The selector is the single component responsible for **sorting and
//! truncating** the scored candidate list.  It runs once, after all scorers
//! have completed.
//!
//! ## Default behaviour
//!
//! The default [`Selector::select`] implementation:
//! 1. Calls [`sort`] to order candidates by score descending.
//! 2. If [`size`] returns `Some(n)`, splits the list at position `n`,
//!    returning the top-`n` candidates as `selected` and the rest as
//!    `non_selected`.
//! 3. If [`size`] returns `None`, all candidates are `selected`.
//!
//! ## Implementing a custom selector
//!
//! Most pipelines only need to override `score` and `size`.  Override
//! `select` or `sort` only for non-trivial ranking logic.

use crate::candidate_pipeline::{PipelineCandidate, PipelineQuery};
use crate::util;
use std::any::type_name_of_val;
use tracing::{Span, field::Empty};

/// The output of the selector stage.
pub struct SelectResult<C> {
    /// Candidates chosen to appear in the response (top-N by score).
    pub selected: Vec<C>,
    /// Candidates not chosen (score rank > N or not selected for other reasons).
    pub non_selected: Vec<C>,
}

impl<C> SelectResult<C> {
    /// Returns the number of selected candidates.
    pub fn len(&self) -> usize {
        self.selected.len()
    }

    /// Returns `true` if both `selected` and `non_selected` are empty.
    pub fn is_empty(&self) -> bool {
        self.selected.is_empty() && self.non_selected.is_empty()
    }
}

/// Trait for the pipeline component that sorts and truncates candidates.
///
/// Each pipeline has exactly one selector.  The selector can be disabled via
/// [`enable`], in which case all candidates are treated as selected.
pub trait Selector<Q, C>: Send + Sync
where
    Q: PipelineQuery,
    C: PipelineCandidate,
{
    /// Return `false` to skip selection entirely (all candidates are selected).
    ///
    /// Default: always enabled.
    fn enable(&self, _query: &Q) -> bool {
        true
    }

    /// Instrumented wrapper around [`select`].
    ///
    /// Records `selected_count` and `non_selected_count` on the current
    /// tracing span.  Do not override this method; implement [`select`],
    /// [`score`], or [`size`] instead.
    #[xai_stats_macro::receive_stats(latency=Bucket0To50, size=Bucket0To50)]
    #[tracing::instrument(skip_all, name = "selector", fields(
        name = self.name(),
        input_count = candidates.len(),
        selected_count = Empty,
        non_selected_count = Empty,
    ))]
    fn run(&self, query: &Q, candidates: Vec<C>) -> SelectResult<C> {
        let result = self.select(query, candidates);
        let span = Span::current();
        span.record("selected_count", result.selected.len());
        span.record("non_selected_count", result.non_selected.len());
        result
    }

    /// Select (sort and optionally truncate) candidates for the response.
    ///
    /// Default implementation:
    /// 1. Calls [`sort`] to order by score descending.
    /// 2. Splits at [`size`] if set.
    ///
    /// Override when selection logic is more complex than sort + truncate.
    fn select(&self, _query: &Q, candidates: Vec<C>) -> SelectResult<C> {
        let mut sorted = self.sort(candidates);
        if let Some(limit) = self.size() {
            let non_selected = sorted.split_off(limit.min(sorted.len()));
            SelectResult {
                selected: sorted,
                non_selected,
            }
        } else {
            SelectResult {
                selected: sorted,
                non_selected: vec![],
            }
        }
    }

    /// Extract the ranking score from a candidate.
    ///
    /// Used by the default [`sort`] implementation.  Higher scores rank first.
    fn score(&self, candidate: &C) -> f64;

    /// Sort candidates by score in descending order.
    ///
    /// Default: uses [`score`] with `partial_cmp`, treating `NaN` as equal.
    /// Override to implement custom sort logic (e.g. diversity re-ranking).
    fn sort(&self, candidates: Vec<C>) -> Vec<C> {
        let mut sorted = candidates;
        sorted.sort_by(|a, b| {
            self.score(b)
                .partial_cmp(&self.score(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        sorted
    }

    /// Maximum number of candidates to select.
    ///
    /// `None` (default) means no truncation — all sorted candidates are selected.
    fn size(&self) -> Option<usize> {
        None
    }

    /// Returns the short type name of this selector (e.g. `TopKSelector`).
    fn name(&self) -> &'static str {
        util::short_type_name(type_name_of_val(self))
    }
}
