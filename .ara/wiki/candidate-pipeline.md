# Component: Candidate Pipeline

The candidate pipeline is a shared Rust library providing the abstract building blocks used throughout Home Mixer: sources, hydrators, filters, scorers, selectors, and side effects.

## Source Files (`candidate-pipeline/`)

| File | Purpose |
|---|---|
| `lib.rs` | Library root and re-exports |
| `source.rs` | `CandidateSource` trait — produces raw candidates |
| `hydrator.rs` | `CandidateHydrator` trait — enriches candidates with additional data |
| `query_hydrator.rs` | `QueryHydrator` trait — enriches the query/request context |
| `filter.rs` | `CandidateFilter` trait — removes unwanted candidates |
| `scorer.rs` | `CandidateScorer` trait — assigns numeric scores to candidates |
| `selector.rs` | `CandidateSelector` trait — picks the final candidate set |
| `side_effect.rs` | `SideEffect` trait — fire-and-forget post-response actions |
| `candidate_pipeline.rs` | Pipeline orchestrator that wires stages together |
| `util.rs` | Shared utilities |

## Design

Each stage is defined as a trait. Home Mixer implements concrete types for each trait and composes them into a pipeline. This separation keeps business logic (hydrators, filters, scorers) independent of orchestration (pipeline runner).

The `candidate_pipeline.rs` orchestrator runs the stages in order:
1. Query hydration
2. Candidate sourcing (parallel across sources)
3. Candidate hydration
4. Filtering
5. Scoring
6. Selection
7. Side effects
