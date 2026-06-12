//! # Candidate Filter Trait
//!
//! Filters run **sequentially** in the pipeline and partition the candidate list
//! into a *kept* set (passed to the next stage) and a *removed* set (collected
//! in [`PipelineResult::filtered_candidates`] for debug / analysis).
//!
//! ## Implementing a filter
//!
//! ```rust,ignore
//! struct SpamFilter;
//!
//! impl Filter<MyQuery, MyCandidate> for SpamFilter {
//!     fn filter(&self, _query: &MyQuery, candidates: Vec<MyCandidate>) -> FilterResult<MyCandidate> {
//!         let (kept, removed): (Vec<_>, Vec<_>) = candidates
//!             .into_iter()
//!             .partition(|c| !c.is_spam);
//!         FilterResult { kept, removed }
//!     }
//! }
//! ```
//!
//! ## Invariants
//!
//! - The union of `kept` and `removed` must equal the input candidates.
//! - Do **not** create new candidates inside a filter — only partition.
//! - Use the `enable` guard to skip the filter cheaply when not needed.

use crate::candidate_pipeline::{PipelineCandidate, PipelineQuery};
use crate::util;
use std::any::{Any, type_name_of_val};
use tracing::{Span, field::Empty};
use xai_stats_receiver::global_stats_receiver;

const KEPT_SCOPE: [(&str, &str); 1] = [("requests", "kept")];
const REMOVED_SCOPE: [(&str, &str); 1] = [("requests", "removed")];

/// The result of running a single filter over the candidate list.
pub struct FilterResult<C> {
    /// Candidates that passed the filter and continue to the next stage.
    pub kept: Vec<C>,
    /// Candidates that were removed by this filter.
    pub removed: Vec<C>,
}

/// Trait for pipeline components that partition candidates into kept/removed sets.
///
/// Filters run **sequentially** so each filter only sees candidates that
/// survived all preceding filters.  Stats (kept/removed counts) are emitted
/// automatically by the default `run` implementation.
pub trait Filter<Q, C>: Any + Send + Sync
where
    Q: PipelineQuery,
    C: PipelineCandidate,
{
    /// Return `false` to skip this filter entirely for the given query.
    ///
    /// Default: always enabled.
    fn enable(&self, _query: &Q) -> bool {
        true
    }

    /// Instrumented wrapper around [`filter`].
    ///
    /// Records kept/removed counts and filter rate on the current tracing span,
    /// then emits stats via the global stats receiver.  Do not override this
    /// method; implement [`filter`] instead.
    #[xai_stats_macro::receive_stats(latency=Bucket0To50)]
    #[tracing::instrument(skip_all, name = "filter", fields(
        name = self.name(),
        input_count = candidates.len(),
        kept_count = Empty,
        removed_count = Empty,
        filter_rate = Empty,
    ))]
    fn run(&self, query: &Q, candidates: Vec<C>) -> FilterResult<C> {
        let result = self.filter(query, candidates);
        let total = result.kept.len() + result.removed.len();
        let rate = if total > 0 {
            result.removed.len() as f64 / total as f64
        } else {
            0.0
        };
        let span = Span::current();
        span.record("kept_count", result.kept.len());
        span.record("removed_count", result.removed.len());
        span.record("filter_rate", format!("{:.3}", rate).as_str());
        self.stat(&result);
        result
    }

    /// Partition candidates into kept and removed sets.
    ///
    /// # Arguments
    ///
    /// - `query`: the fully-hydrated pipeline query for this request.
    /// - `candidates`: the candidate list as it exists *after* all preceding
    ///   filters have run.
    ///
    /// # Returns
    ///
    /// A [`FilterResult`] whose `kept` + `removed` together equal `candidates`.
    fn filter(&self, query: &Q, candidates: Vec<C>) -> FilterResult<C>;

    /// Returns the short type name of this filter (e.g. `SpamFilter`).
    fn name(&self) -> &'static str {
        util::short_type_name(type_name_of_val(self))
    }

    /// Emit kept/removed counters to the global stats receiver.
    fn stat(&self, result: &FilterResult<C>) {
        if let Some(receiver) = global_stats_receiver() {
            let metric_name = format!("{}.run", self.name());
            receiver.incr(metric_name.as_str(), &KEPT_SCOPE, result.kept.len() as u64);
            receiver.incr(
                metric_name.as_str(),
                &REMOVED_SCOPE,
                result.removed.len() as u64,
            );
        }
    }
}
