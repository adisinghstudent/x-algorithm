//! # Candidate Hydrator Traits
//!
//! Hydrators run **in parallel** and update candidate fields without changing
//! the candidate list length.  Two hydrator abstractions are provided:
//!
//! - [`Hydrator`] — the base trait for async candidate enrichment.
//! - [`CachedHydrator`] — a specialisation that adds an in-process
//!   [`CacheStore`] layer; any type implementing `CachedHydrator` automatically
//!   implements `Hydrator` via a blanket impl.
//!
//! ## Implementing a hydrator
//!
//! ```rust,ignore
//! struct EngagementCountHydrator { client: Arc<EngagementClient> }
//!
//! #[async_trait]
//! impl Hydrator<MyQuery, MyCandidate> for EngagementCountHydrator {
//!     async fn hydrate(&self, _query: &MyQuery, candidates: &[MyCandidate]) -> Vec<Result<MyCandidate, String>> {
//!         self.client.fetch_counts(candidates).await
//!     }
//!
//!     fn update(&self, candidate: &mut MyCandidate, hydrated: MyCandidate) {
//!         candidate.engagement_count = hydrated.engagement_count;
//!     }
//! }
//! ```
//!
//! ## Invariants
//!
//! - `hydrate` **must** return a vector with the same length as the input.
//!   A length mismatch causes the hydrator's output to be ignored and a
//!   warning to be logged.
//! - Do **not** drop or reorder candidates inside a hydrator.  Use a filter
//!   stage to remove candidates.
//! - Only copy the fields this hydrator owns in `update`.  Overwriting
//!   unrelated fields causes subtle data-race-like bugs.

use crate::candidate_pipeline::{PipelineCandidate, PipelineQuery};
use crate::util;
use std::any::{Any, type_name_of_val};
use std::hash::Hash;
use tonic::async_trait;
use tracing::warn;
use xai_stats_receiver::global_stats_receiver;

/// Trait for pipeline components that asynchronously enrich candidate fields.
///
/// Hydrators run in parallel at two points in the pipeline: before filtering
/// (to populate fields needed by filters and scorers) and after selection
/// (to populate display-only fields on the final candidate set).
#[async_trait]
pub trait Hydrator<Q, C>: Any + Send + Sync
where
    Q: PipelineQuery,
    C: PipelineCandidate,
{
    /// Return `false` to skip this hydrator entirely for the given query.
    ///
    /// Default: always enabled.
    fn enable(&self, _query: &Q) -> bool {
        true
    }

    /// Asynchronously enrich candidates.
    ///
    /// # Arguments
    ///
    /// - `query`: the fully-hydrated pipeline query.
    /// - `candidates`: a shared slice of the current candidate list.
    ///
    /// # Returns
    ///
    /// A vector of `Result<C, String>` with exactly `candidates.len()` elements.
    /// `Ok(c)` means the candidate was hydrated; `Err(msg)` means hydration
    /// failed for that candidate (the original candidate is kept unchanged).
    ///
    /// # Invariants
    ///
    /// The returned vector **must** have the same length as `candidates`.
    /// A length mismatch causes this hydrator's output to be discarded entirely.
    async fn hydrate(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>>;

    /// Instrumented wrapper around [`hydrate`].
    ///
    /// Validates that the returned vector has the correct length.  If not,
    /// returns a vector of `Err` values of the same length as the input.
    /// Do not override this method; implement [`hydrate`] instead.
    #[xai_stats_macro::receive_stats(latency=Bucket50To500, size=Bucket500To2500)]
    #[tracing::instrument(skip_all, name = "hydrator", fields(name = self.name()))]
    async fn run(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>> {
        let hydrated = self.hydrate(query, candidates).await;
        let expected_len = candidates.len();
        if hydrated.len() == expected_len {
            hydrated
        } else {
            let message = format!(
                "Hydrator length_mismatch expected={} got={}",
                expected_len,
                hydrated.len()
            );
            warn!(
                "Skipped: length_mismatch expected={} got={}",
                expected_len,
                hydrated.len()
            );
            vec![Err(message); expected_len]
        }
    }

    /// Update a single candidate with the hydrated fields.
    ///
    /// Only copy the fields this hydrator is responsible for.  Do not
    /// overwrite fields owned by other hydrators.
    fn update(&self, candidate: &mut C, hydrated: C);

    /// Update all successfully hydrated candidates in-place.
    ///
    /// Default implementation zips `candidates` with `hydrated` and calls
    /// `update` for each `Ok` result.  `Err` results are silently skipped
    /// (the original candidate is unchanged).
    fn update_all(&self, candidates: &mut [C], hydrated: Vec<Result<C, String>>) {
        for (candidate, hydrated) in candidates.iter_mut().zip(hydrated) {
            if let Ok(hydrated) = hydrated {
                self.update(candidate, hydrated);
            }
        }
    }

    /// Returns the short type name of this hydrator (e.g. `EngagementCountHydrator`).
    fn name(&self) -> &'static str {
        util::short_type_name(type_name_of_val(self))
    }
}

const CACHE_HIT_SCOPE: [(&str, &str); 1] = [("requests", "cache_hit")];
const CACHE_MISS_SCOPE: [(&str, &str); 1] = [("requests", "cache_miss")];

/// An async key-value store used by [`CachedHydrator`].
///
/// Implementors are typically backed by an in-process TTL cache
/// (e.g. `moka`) or a remote cache (e.g. Redis).
#[async_trait]
pub trait CacheStore<K, V>: Send + Sync {
    /// Return the cached value for `key`, or `None` on a miss.
    async fn get(&self, key: &K) -> Option<V>;
    /// Insert `value` for `key`, evicting any existing entry.
    async fn insert(&self, key: K, value: V);
}

/// A [`Hydrator`] that checks an in-process cache before calling the backend.
///
/// Any type implementing `CachedHydrator` automatically gets a blanket
/// [`Hydrator`] implementation that:
///
/// 1. Splits candidates into cache-hit and cache-miss groups.
/// 2. Calls [`hydrate_from_client`] only for cache misses.
/// 3. Populates the cache with fresh results.
/// 4. Assembles the final result vector in the original candidate order.
///
/// Stats for cache hits and misses are emitted via [`stat_cache`].
#[async_trait]
pub trait CachedHydrator<Q, C>: Any + Send + Sync
where
    Q: PipelineQuery,
    C: PipelineCandidate,
{
    /// The cache key type derived from a candidate.
    type CacheKey: Eq + Hash + Send + Sync + 'static;
    /// The value type stored in the cache.
    type CacheValue: Clone + Send + Sync + 'static;

    /// Return `false` to skip this hydrator entirely for the given query.
    ///
    /// Default: always enabled.
    fn enable(&self, _query: &Q) -> bool {
        true
    }

    /// Returns a reference to the backing cache store.
    fn cache_store(&self) -> &dyn CacheStore<Self::CacheKey, Self::CacheValue>;

    /// Derive the cache key for a candidate.
    fn cache_key(&self, candidate: &C) -> Self::CacheKey;

    /// Derive the value to store in the cache from a successfully hydrated candidate.
    fn cache_value(&self, hydrated: &C) -> Self::CacheValue;

    /// Construct a candidate from a cache hit value.
    fn hydrate_from_cache(&self, value: Self::CacheValue) -> C;

    /// Fetch hydration data for cache-miss candidates from the backend.
    ///
    /// # Invariants
    ///
    /// The returned vector must have the same length as `candidates`.
    async fn hydrate_from_client(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>>;

    /// Update a single candidate with the hydrated fields (same semantics as
    /// [`Hydrator::update`]).
    fn update(&self, candidate: &mut C, hydrated: C);

    /// Returns the short type name of this hydrator.
    fn name(&self) -> &'static str {
        util::short_type_name(type_name_of_val(self))
    }

    /// Emit cache-hit and cache-miss counters to the global stats receiver.
    fn stat_cache(&self, cache_hits: usize, cache_misses: usize) {
        if let Some(receiver) = global_stats_receiver() {
            let metric_name = format!("{}.cache", self.name());
            if cache_hits > 0 {
                receiver.incr(metric_name.as_str(), &CACHE_HIT_SCOPE, cache_hits as u64);
            }
            if cache_misses > 0 {
                receiver.incr(metric_name.as_str(), &CACHE_MISS_SCOPE, cache_misses as u64);
            }
        }
    }
}

/// Blanket [`Hydrator`] implementation for any [`CachedHydrator`].
///
/// Handles the cache lookup, miss fetching, and cache population automatically.
#[async_trait]
impl<Q, C, T> Hydrator<Q, C> for T
where
    Q: PipelineQuery,
    C: PipelineCandidate,
    T: CachedHydrator<Q, C> + ?Sized,
{
    fn enable(&self, query: &Q) -> bool {
        CachedHydrator::enable(self, query)
    }

    async fn hydrate(&self, query: &Q, candidates: &[C]) -> Vec<Result<C, String>> {
        let mut results = vec![None; candidates.len()];
        let mut missing_candidates = Vec::new();
        let mut missing_keys = Vec::new();
        let mut missing_indices = Vec::new();
        let mut cache_hits = 0usize;
        let mut cache_misses = 0usize;

        for (index, candidate) in candidates.iter().enumerate() {
            let key = self.cache_key(candidate);
            match self.cache_store().get(&key).await {
                Some(value) => {
                    results[index] = Some(Ok(self.hydrate_from_cache(value)));
                    cache_hits += 1;
                }
                None => {
                    missing_candidates.push(candidate.clone());
                    missing_keys.push(key);
                    missing_indices.push(index);
                    cache_misses += 1;
                }
            }
        }

        self.stat_cache(cache_hits, cache_misses);

        if !missing_candidates.is_empty() {
            let hydrated_missing = self.hydrate_from_client(query, &missing_candidates).await;
            if hydrated_missing.len() != missing_candidates.len() {
                let message = format!(
                    "CachedHydrator length_mismatch expected={} got={}",
                    missing_candidates.len(),
                    hydrated_missing.len()
                );
                return vec![Err(message); candidates.len()];
            }

            for ((index, key), hydrated) in missing_indices
                .into_iter()
                .zip(missing_keys.into_iter())
                .zip(hydrated_missing.into_iter())
            {
                if let Ok(ref hydrated_candidate) = hydrated {
                    let value = self.cache_value(hydrated_candidate);
                    self.cache_store().insert(key, value).await;
                }
                results[index] = Some(hydrated);
            }
        }

        results
            .into_iter()
            .map(|result| {
                result.unwrap_or_else(|| Err("Missing hydration result for candidate".to_string()))
            })
            .collect()
    }

    fn update(&self, candidate: &mut C, hydrated: C) {
        CachedHydrator::update(self, candidate, hydrated);
    }
}
