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

## 48. Rotate Image {#48-rotate-image}
<!-- tags: arrays | difficulty: medium -->
You are given an n x n 2D matrix representing an image, rotate the image by 90 degrees (clockwise).

You have to rotate the image in-place, which means you have to modify the input 2D matrix directly. DO NOT allocate another 2D matrix and do the rotation.

### Answer
- do it in edge by edge, level by level
- transpose first, then reflect
```python
class Solution:
    def transpose(self, matrix: list[list[int]]) -> None:
        m = len(matrix)
        for i in range(0, m):
            for j in range(i+1, m):
                tmp = matrix[i][j]
                matrix[i][j] = matrix[j][i]
                matrix[j][i] = tmp
    
    def reflect(self, matrix: list[list[int]]) -> None:
        m = len(matrix)
        for i in range(0, m
        ):
            for j in range(0, m // 2):
                tmp = matrix[i][j]
                matrix[i][j] = matrix[i][m-1-j]
                matrix[i][m-1-j] = tmp

    def rotate(self, matrix: list[list[int]]) -> None:
        """
        Do not return anything, modify matrix in-place instead.
        """
        self.transpose(matrix)
        self.reflect(matrix)
```


## 54. Spiral Matrix {#54-spiral-matrix}
<!-- tags: arrays | difficulty: medium -->
Given an m x n matrix, return all elements of the matrix in spiral order.

### Answer
```python
class Solution:
    def spiralOrder(self, matrix: list[list[int]]) -> list[int]:
        m = len(matrix)
        n = len(matrix[0])
        left = 0
        right = n - 1
        up = 0
        down = m - 1
        res = []
        while len(res) < m * n:
            # go right
            for col in range(left, right + 1):
                res.append(matrix[up][col])
            # go down
            for row in range(up + 1, down + 1):
                res.append(matrix[row][right])
            # go left
            if up < down:
                for col in range(right - 1, left - 1, -1):
                    res.append(matrix[down][col])
            # go up
            if left < right:
                for row in range(down - 1, up, -1):
                    res.append(matrix[row][left])
            up += 1
            down -= 1
            left += 1
            right -= 1
        return res
```