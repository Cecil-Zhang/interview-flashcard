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
<!-- tags: graphs, google | difficulty: medium -->

### Answer
Dijkstra finalizes a node the first time it's popped from the priority queue, assuming no
later path can be shorter. A negative edge discovered later can make a path through an
already-finalized node cheaper, so the result can be wrong.

Use **Bellman–Ford** (`O(VE)`, also detects negative cycles) or, for DAGs, a topological-order relaxation.

## How to implement binary search and its variants? {#how-to-implement-binary-search-and-its-variants}
<!-- tags: arrays | difficulty: medium -->

### Answer
1. Set `left = 0, right = nums.length`
2. Because we set `right = nums.length`, our search range is `[left, right)`
3. Because our search range is `[left, right)`, we need to use `while(left < right)` to search leaving alone the most right element
4. The return value depends on the expression of branch `if (nums[mid] == target)`
```java
// 1. return any index of target, -1 if absent
int binary_search(int[] nums, int target) {
    int left = 0, right = nums.length; 
    while(left < right) {
        int mid = left + (right - left) / 2;
        if (nums[mid] < target) {
            left = mid + 1;
        } else if (nums[mid] > target) {
            right = mid; 
        } else if(nums[mid] == target) {
            // directly return
            return mid;
        }
    }
    // directly return
    return -1;
}

// 2. return the most left index of target
int left_bound(int[] nums, int target) {
    if (nums.length == 0) return -1;
    int left = 0;
    int right = nums.length; // Attention
    
    while (left < right) { // Attention
        int mid = left + (right - left) / 2;
        if (nums[mid] == target) {
            right = mid; // Attention
        } else if (nums[mid] < target) {
            left = mid + 1;
        } else if (nums[mid] > target) {
            right = mid; 
        }
    }
    return right;
}

// 3. return the most right index of target
int right_bound(int[] nums, int target) {
    if (nums.length == 0) return -1;
    int left = 0, right = nums.length;
    
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (nums[mid] == target) {
            left = mid + 1; // Attention
        } else if (nums[mid] < target) {
            left = mid + 1;
        } else if (nums[mid] > target) {
            right = mid;
        }
    }
    return left - 1; // Attention!!!
}
```

## What's dynampic programming's characteristic and how to use it? {#what-s-dynampic-programming-s-characteristic-and-how-to-use}
<!-- tags: dynamic-programming | difficulty: medium -->

### Answer
- DP Problem Characteristic
    1. The problem can be broken down into "**overlapping subproblems**" - smaller versions of the original problem that are **re-used multiple times**. 
    2. The problem has an "**optimal substructure**" - an optimal solution can be formed from optimal solutions to the overlapping subproblems of the original problem.
- When to use DP?
    1. If a problem is ask for **optimal** or **combination**, it is probably greedy or DP
        1. Optimal: maximum/minimum/longest/shortest of something
        2. Combination: the number of ways to do something, or if it is possible to reach a certain point
    2. In general, if the problem has constraints that cause **decisions** to **affect** **other** **decisions**, such as using one element prevents the usage of other elements, then we should consider using dynamic programming to solve the problem.
- DP solution framework
    1. A function or data structure that will compute/contain the answer to the problem for every given state. **(Define the DP state)**
    2. A recurrence relation to transition between states. **(Find the relation)**
    3. Base cases, so that our recurrence relation doesn't go on infinitely. **(Define Base Cases)**
