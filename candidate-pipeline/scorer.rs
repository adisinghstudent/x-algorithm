//! # Candidate Scorer Trait
//!
//! Scorers run **sequentially** and update score fields on each candidate.
//! They are semantically similar to hydrators but are distinguished by purpose:
//! scorers compute numeric signals used by the selector to rank candidates,
//! while hydrators populate display or feature fields.
//!
//! ## Implementing a scorer
//!
//! ```rust,ignore
//! struct PhoenixScorer { model: Arc<PhoenixModel> }
//!
//! #[async_trait]
//! impl Scorer<MyQuery, MyCandidate> for PhoenixScorer {
//!     async fn score(&self, query: &MyQuery, candidates: &[MyCandidate])
//!         -> Vec<Result<MyCandidate, String>>
//!     {
//!         self.model.predict(query, candidates).await
//!     }
//!
//!     fn update(&self, candidate: &mut MyCandidate, scored: MyCandidate) {
//!         candidate.score = scored.score;
//!     }
//! }
//! ```
//!
//! ## Invariants
//!
//! - `score` **must** return a vector with the same length as the input.
//! - Do **not** drop or reorder candidates — only update score fields.
//! - Scorers run after all hydrators and filters, so score fields can safely
//!   read any hydrated feature values.

use crate::candidate_pipeline::{PipelineCandidate, PipelineQuery};
use crate::util;
use std::any::type_name_of_val;
use tonic::async_trait;
use tracing::warn;

/// Trait for pipeline components that asynchronously compute candidate scores.
///
/// Scorers run **sequentially** (in registration order) so later scorers can
/// build on scores set by earlier ones.  Each scorer is responsible for
/// populating its own score fields via [`update`].
#[async_trait]
pub trait Scorer<Q, C>: Send + Sync
where
    Q: PipelineQuery,
    C: PipelineCandidate,
{
    /// Return `false` to skip this scorer entirely for the given query.
    ///
    /// Default: always enabled.
    fn enable(&self, _query: &Q) -> bool {
        true
    }

    /// Instrumented wrapper around [`score`].
    ///
    /// Validates that the returned vector has the correct length.  If not,
    /// returns a vector of `Err` values of the same length as the input and
    /// logs a warning.  Do not override this method; implement [`score`] instead.
    #[xai_stats_macro::receive_stats]
    #[tracing::instrument(skip_all, name = "scorer", fields(name = self.name()))]
    async fn run(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>> {
        let scored = self.score(query, candidates).await;
        let expected_len = candidates.len();
        if scored.len() == expected_len {
            scored
        } else {
            let message = format!(
                "Scorer length_mismatch expected={} got={}",
                expected_len,
                scored.len()
            );
            warn!(
                "Skipped: length_mismatch expected={} got={}",
                expected_len,
                scored.len()
            );
            vec![Err(message); expected_len]
        }
    }

    /// Compute scores for `candidates` and return an updated candidate list.
    ///
    /// # Arguments
    ///
    /// - `query`: the fully-hydrated pipeline query.
    /// - `candidates`: a shared slice of the current candidate list (with any
    ///   scores set by preceding scorers already populated).
    ///
    /// # Returns
    ///
    /// A vector of `Result<C, String>` with exactly `candidates.len()` elements.
    /// `Ok(c)` means the candidate was scored; `Err(msg)` means scoring failed
    /// (the original candidate is kept unchanged).
    ///
    /// # Invariants
    ///
    /// The returned vector **must** have the same length as `candidates`.
    async fn score(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>>;

    /// Update a single candidate with the scored fields.
    ///
    /// Only copy the score fields this scorer is responsible for.
    fn update(&self, candidate: &mut C, scored: C);

    /// Update all successfully scored candidates in-place.
    ///
    /// Default implementation zips `candidates` with `scored` and calls
    /// `update` for each `Ok` result.  `Err` results are silently skipped.
    fn update_all(&self, candidates: &mut [C], scored: Vec<Result<C, String>>) {
        for (candidate, scored) in candidates.iter_mut().zip(scored) {
            if let Ok(scored) = scored {
                self.update(candidate, scored);
            }
        }
    }

    /// Returns the short type name of this scorer (e.g. `PhoenixScorer`).
    fn name(&self) -> &'static str {
        util::short_type_name(type_name_of_val(self))
    }
}
