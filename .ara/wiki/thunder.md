# Component: Thunder

Thunder is the in-network post retrieval service. It maintains a fast in-memory store of recent posts from accounts a user follows and serves them as candidates to Home Mixer.

## Source Files (`thunder/`)

| File | Purpose |
|---|---|
| `main.rs` | Service entry point |
| `lib.rs` | Library root and public API |
| `thunder_service.rs` | gRPC service handler |
| `kafka_utils.rs` | Top-level Kafka utilities |
| `deserializer.rs` | Post event deserialization |
| `kafka/mod.rs` | Kafka consumer module root |
| `kafka/tweet_events_listener.rs` | v1 tweet event Kafka consumer |
| `kafka/tweet_events_listener_v2.rs` | v2 tweet event Kafka consumer |
| `kafka/utils.rs` | Kafka consumer helpers |
| `posts/mod.rs` | Post store module root |
| `posts/post_store.rs` | In-memory post store (recent posts by author) |

## How It Works

1. Kafka consumers (`tweet_events_listener`) listen for new post events on Kafka topics.
2. Posts are deserialized and inserted into the in-memory `post_store`, which indexes recent posts by author ID.
3. When Home Mixer requests in-network candidates for a user, Thunder looks up the followed author IDs in the store and returns their recent posts.
