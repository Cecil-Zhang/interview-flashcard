---
domain: Algorithms
tags: [algorithms]
---

## When does the two-pointer technique apply, and what's its typical complexity? {#two-pointers}
<!-- tags: arrays | difficulty: easy -->

### Answer
Use it when the input is **sorted** (or can be) or when you scan from both ends / with a
fast-slow pair: pair sums, removing duplicates in place, partitioning, palindromes, cycle detection.

```python
def two_sum_sorted(nums, target):
    i, j = 0, len(nums) - 1
    while i < j:
        s = nums[i] + nums[j]
        if s == target:
            return i, j
        if s < target:
            i += 1
        else:
            j -= 1
    return None
```

Time `O(n)`, extra space `O(1)`.

## Why does Dijkstra's algorithm fail with negative edge weights? {#dijkstra-negative-weights}
<!-- tags: graphs, google, must-know | difficulty: medium -->

### Answer
Dijkstra finalizes a node the first time it's popped from the priority queue, assuming no
later path can be shorter. A negative edge discovered later can make a path through an
already-finalized node cheaper, so the result can be wrong.

Use **Bellman–Ford** (`O(VE)`, also detects negative cycles) or, for DAGs, a topological-order relaxation.
