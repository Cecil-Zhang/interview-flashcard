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

// Your Codec object will be instantiated and called as such:
// Codec codec = new Codec();
// codec.decode(codec.encode(strs));
```