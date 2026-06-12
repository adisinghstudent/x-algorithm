# candidate-pipeline: Folder Guide

## Role

Project folder using Rust.

## Detected Stack

Rust

## Key Definitions

**`candidate-pipeline/candidate_pipeline.rs`**: pub enum PipelineStage {

**`candidate-pipeline/filter.rs`**: pub struct FilterResult<C> {; /// Filters run sequentially and partition candidates into kept and removed sets; /// Decide if this filter should run for the given query

**`candidate-pipeline/hydrator.rs`**: /// Decide if this hydrator should run for the given query; fn enable(&self, _query: &Q) -> bool {; /// Hydrate candidates by performing async operations.

**`candidate-pipeline/lib.rs`**: pub mod candidate_pipeline;; pub mod filter;; pub mod hydrator;

## Important Files

- `candidate-pipeline/candidate_pipeline.rs#1-180`
- `candidate-pipeline/filter.rs#1-180`
- `candidate-pipeline/hydrator.rs#1-180`
- `candidate-pipeline/lib.rs#1-180`
- `candidate-pipeline/query_hydrator.rs#1-180`
- `candidate-pipeline/scorer.rs#1-180`
- `candidate-pipeline/selector.rs#1-180`
- `candidate-pipeline/side_effect.rs#1-180`
- `candidate-pipeline/source.rs#1-180`
- `candidate-pipeline/util.rs#1-180`

## What To Read First

1. `candidate-pipeline/candidate_pipeline.rs#1-180`
2. `candidate-pipeline/filter.rs#1-180`
3. `candidate-pipeline/hydrator.rs#1-180`
4. `candidate-pipeline/lib.rs#1-180`
5. `candidate-pipeline/query_hydrator.rs#1-180`
6. `candidate-pipeline/scorer.rs#1-180`
7. `candidate-pipeline/selector.rs#1-180`
8. `candidate-pipeline/side_effect.rs#1-180`

## Sources

- `candidate-pipeline/candidate_pipeline.rs#1-180`
- `candidate-pipeline/filter.rs#1-180`
- `candidate-pipeline/hydrator.rs#1-180`
- `candidate-pipeline/lib.rs#1-180`
- `candidate-pipeline/query_hydrator.rs#1-180`
- `candidate-pipeline/scorer.rs#1-180`
- `candidate-pipeline/selector.rs#1-180`
- `candidate-pipeline/side_effect.rs#1-180`
- `candidate-pipeline/source.rs#1-180`
- `candidate-pipeline/util.rs#1-180`

Wiki regenerated from commit `2d2d87b`.
