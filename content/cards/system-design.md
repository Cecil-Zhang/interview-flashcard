---
domain: System Design
tags: [system-design]
---

# System Design

Anything before the first `##` heading is ignored by the app, so this space can hold notes.

## How does consistent hashing minimize key movement when nodes are added or removed? {#consistent-hashing}
<!-- tags: distributed | difficulty: medium -->

### Answer
Both keys and nodes are hashed onto the same ring (e.g. `0 … 2^32-1`). A key belongs to the
first node clockwise from its position.

- **Add a node:** only keys between the new node and its predecessor move — about `K/N` keys.
- **Remove a node:** only its keys move, to the next node clockwise.
- **Virtual nodes:** each physical node gets many ring positions to even out load and spread
  a failed node's keys over many successors.

Compare with `hash(key) % N`, where changing `N` remaps almost every key.

## Explain the CAP theorem. {#cap-theorem}
<!-- tags: distributed, google | difficulty: easy -->

### Answer
A distributed data store can guarantee at most two of three properties—Consistency, Availability, and Partition Tolerance—at the same time
During a **network partition**, a distributed system must choose between:

| Choice | Behaviour | Examples |
| --- | --- | --- |
| **CP** | Reject/stall requests to stay consistent | ZooKeeper, HBase |
| **AP** | Keep serving, possibly stale data | Cassandra, DynamoDB (default) |

Without a partition you can have both; PACELC extends this: *else* choose latency vs consistency.

## Compare cache-aside, write-through and write-back caching. {#cache-write-strategies}
<!-- tags: caching, amazon | difficulty: medium -->

When would you choose each one?

### Answer
- **Cache-aside (lazy loading):** app reads cache → on miss reads DB and fills cache; writes go
  to DB and invalidate the cache. Simple, only caches what's used; first read is slow.
- **Write-through:** writes go to cache and DB synchronously. Cache is always fresh; higher
  write latency, caches data that may never be read.
- **Write-back (write-behind):** writes go to cache, flushed to DB asynchronously. Fast
  writes; risk of data loss if the cache node dies before flushing.
