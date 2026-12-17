---
domain: Algorithms
tags: [fail-questions]
---

## 128. Longest Consecutive Sequence? {#128-longest-consecutive-sequence-two-pointers}
<!-- tags: arrays | difficulty: medium -->
Given an unsorted array of integers nums, return the length of the longest consecutive elements sequence.

You must write an algorithm that runs in O(n) time.

### Answer
Set + only search for longer sequence if i - 1 not found (otherwise it maybe already belongs to a longer sequence)

```java
public int longestConsecutive(int[] nums) {
        Set<Integer> seen = new HashSet<>();
        for (int i : nums) seen.add(i);

        int longest = 0;
        for (int i : seen) {
            if (!seen.contains(i - 1)) {
                int cur = i;
                int length = 1;
                while (seen.contains(cur + 1)) {
                    cur += 1;
                    length += 1;
                }
                longest = Math.max(longest, length);
            }
        }
        return longest;
    }
```

## 271. Encode and Decode Strings {#271-encode-and-decode-strings}
<!-- tags: string | difficulty: medium -->
Design an algorithm to encode a list of strings to a string. The encoded string is then sent over the network and is decoded back to the original list of strings.

### Answer
```java
public class Codec {

    // Encodes a list of strings to a single string.
    public String encode(List<String> strs) {
        StringBuilder sb = new StringBuilder();
        for (String s : strs) {
            sb.append(s.length()+ "#" + s);
        }
        return sb.toString();
    }

    // Decodes a single string to a list of strings.
    public List<String> decode(String s) {
        List<String> list = new ArrayList<>();
        while (s.length() > 0) {
            String[] parts = s.split("#", 2);
            int len = Integer.valueOf(parts[0]);
            list.add(parts[1].substring(0, len));
            s = parts[1].substring(len);
        }
        return list;
    }
}

```

## Given a K-D array and an array with the size of each dimension `dimensions`, calculate the sum of all elements with only access to `array.get(indices)`. {#given-a-k-d-array-and-an-array-with-the-size-of-each}
<!-- tags: dfs | difficulty: medium -->

### Answer
```python
def total_sum(array, dimensions):
    k = len(dimensions)
    idx = [0] * k

    def dfs(d):
        if d == k:                     # 所有维度都定好了
            return array.get(idx)      # 如果 get 会保存这个 list，要传 idx[:]
        s = 0
        for i in range(dimensions[d]):
            idx[d] = i
            s += dfs(d + 1)
        return s

    return dfs(0)
```

## 300. Longest Increasing Subsequence {#300-longest-increasing-subsequence}
<!-- tags: dynamic-programming | difficulty: medium -->
Given an integer array nums, return the length of the longest strictly increasing subsequence.

### Answer
- Solution1: dp[i] is the length of longest increase subsequence ending at index i. ($O(n^2)$
- Solution2: greedy with Binary Search (patience sort) $O(nlogn)$
```java
class Solution {
    public int lengthOfLIS(int[] nums) {
        int n = nums.length;
        List<Integer> list = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            int idx = binarySearch(list, nums[i]);
            if (idx == list.size()) list.add(nums[i]);
            else list.set(idx, nums[i]);
        }
        return list.size();
    }

    private int binarySearch(List<Integer> list, int x) {
        int l = 0, h = list.size();
        while (l < h) {
            int mi = l + (h - l) / 2;
            if (list.get(mi) < x) {
                l = mi + 1;
            } else {
                h = mi;
            }
        }
        return h;
    }
}
```

## 435. Non-overlapping Intervals {#435-non-overlapping-intervals}
<!-- tags: interval | difficulty: medium -->
Given an array of intervals intervals where intervals[i] = [starti, endi], return the minimum number of intervals you need to remove to make the rest of the intervals non-overlapping.

### Answer
Sort by end time and greedily remove one with larger end time.
```python
class Solution:
    def eraseOverlapIntervals(self, intervals: List[List[int]]) -> int:
        intervals.sort(key = lambda x: x[1])
        ans = 0
        k = -inf
        
        for x, y in intervals:
            if x >= k:
                # Case 1
                k = y
            else:
                # Case 2
                ans += 1
        
        return ans
```

## 268. Missing Number {#268-missing-number}
<!-- tags: arrays | difficulty: medium -->
Given an array nums containing n distinct numbers in the range [0, n], return the only number in the range that is missing from the array.

### Answer
- Use the original array as a hashset. nums[i] = nums[abs(i)] - n - 1 since there is 0
- Use XOR. a xor b xor a = b.
- Use Gauss' formula. n * (n + 1) / 2 - sum(nums)

## 322. Coin Change {#322-coin-change}
<!-- tags: dynamic-programming | difficulty: medium -->
You are given an integer array coins representing coins of different denominations and an integer amount representing a total amount of money.

Return the fewest number of coins that you need to make up that amount. If that amount of money cannot be made up by any combination of the coins, return -1.

You may assume that you have an infinite number of each kind of coin.

### Answer
```python
class Solution:
    def coinChange(self, coins: list[int], amount: int) -> int:
        n = amount + 1
        dp = [n for _ in range(n)]
        dp[0] = 0
        for j in range(1, n):
            for k in coins:
                if j - k >= 0:
                    dp[j] = min(dp[j - k] + 1, dp[j])
        return dp[n-1] if dp[n-1] != n else -1
```