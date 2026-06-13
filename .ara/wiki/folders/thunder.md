# thunder: Folder Guide

## Role

Project folder using Rust.

## Detected Stack

Rust

## Key Definitions

**`thunder/deserializer.rs`**: pub fn deserialize_tweet_event(payload: &[u8]) -> Result<TweetEvent> {; pub fn deserialize_event(payload: &[u8]) -> Result<Event> {; pub fn deserialize_tweet_event_v2(payload: &[u8]) -> Result<InNetworkEvent> {

**`thunder/kafka/tweet_events_listener.rs`**: fn is_eligible_video(tweet: &Tweet) -> bool {; pub fn start_partition_lag_monitor(; fn spawn_processing_threads(

**`thunder/kafka/tweet_events_listener_v2.rs`**: fn spawn_processing_threads_v2(; fn deserialize_batch(

**`thunder/kafka/utils.rs`**: pub fn deserialize_kafka_messages<T, F>(

**`thunder/posts/post_store.rs`**: pub struct TinyPost {; impl TinyPost {; pub struct PostStore {

**`thunder/thunder_service.rs`**: pub struct ThunderServiceImpl {; impl ThunderServiceImpl {; impl InNetworkPostsService for ThunderServiceImpl {

## Important Files

- `thunder/deserializer.rs#1-180`
- `thunder/kafka/mod.rs#1-180`
- `thunder/kafka/tweet_events_listener.rs#1-180`
- `thunder/kafka/tweet_events_listener_v2.rs#1-180`
- `thunder/kafka/utils.rs#1-180`
- `thunder/kafka_utils.rs#1-180`
- `thunder/lib.rs#1-180`
- `thunder/main.rs#1-180`

## What To Read First

1. `thunder/deserializer.rs#1-180`
2. `thunder/kafka/mod.rs#1-180`
3. `thunder/kafka/tweet_events_listener.rs#1-180`
4. `thunder/kafka/tweet_events_listener_v2.rs#1-180`
5. `thunder/kafka/utils.rs#1-180`
6. `thunder/kafka_utils.rs#1-180`
7. `thunder/lib.rs#1-180`
8. `thunder/main.rs#1-180`

## Sources

- `thunder/deserializer.rs#1-180`
- `thunder/kafka/mod.rs#1-180`
- `thunder/kafka/tweet_events_listener.rs#1-180`
- `thunder/kafka/tweet_events_listener_v2.rs#1-180`
- `thunder/kafka/utils.rs#1-180`
- `thunder/kafka_utils.rs#1-180`
- `thunder/lib.rs#1-180`
- `thunder/main.rs#1-180`
