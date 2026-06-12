# thunder: Folder Guide

## Role

Project folder using Rust.

## Detected Stack

Rust

## Key Definitions

**`thunder/deserializer.rs`**: /// Deserialize a Thrift binary message into TweetEvent; pub fn deserialize_tweet_event(payload: &[u8]) -> Result<TweetEvent> {; /// Deserialize a Thrift binary message into Event

**`thunder/kafka/mod.rs`**: pub mod tweet_events_listener;; pub mod tweet_events_listener_v2;; pub mod utils;

**`thunder/kafka/tweet_events_listener.rs`**: /// Counter for logging batch processing every Nth time; /// Monitor Kafka partition lag and update metrics

**`thunder/kafka/tweet_events_listener_v2.rs`**: /// Counter for logging deserialization every Nth time; /// Start the tweet event processing loop in the background with configurable nu

## Important Files

- `thunder/deserializer.rs#1-180`
- `thunder/kafka/mod.rs#1-180`
- `thunder/kafka/tweet_events_listener.rs#1-180`
- `thunder/kafka/tweet_events_listener_v2.rs#1-180`
- `thunder/kafka/utils.rs#1-180`
- `thunder/kafka_utils.rs#1-180`
- `thunder/lib.rs#1-180`
- `thunder/main.rs#1-180`
- `thunder/posts/mod.rs#1-180`
- `thunder/posts/post_store.rs#1-180`
- `thunder/thunder_service.rs#1-180`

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
- `thunder/posts/mod.rs#1-180`
- `thunder/posts/post_store.rs#1-180`
- `thunder/thunder_service.rs#1-180`

Wiki regenerated from commit `2d2d87b`.
