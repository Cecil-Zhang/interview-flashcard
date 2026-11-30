---
domain: Large Language Model
tags: [llm]
---

# Large Language Model

Anything before the first `##` heading is ignored by the app, so this space can hold notes.

## Why don't just use one matrix to calculate attention? {#why-don-t-just-use-one-matrix-to-calculate-attention}
<!-- tags: transformer | difficulty: medium -->


### Answer
- 对称性死锁（Symmetry）：如果 $Q = K = X$，那么词 A 对词 B 的注意力得分（$x_A^T x_B$）必然严格等于词 B 对词 A 的得分（$x_B^T x_A$）。但自然语言是高度不对称的（例如“苹果”强烈关注“吃”，但“吃”不一定只关注“苹果”；形容词修饰名词，但名词不一定反向依赖形容词）。引入独立的 $W_Q$ 和 $W_K$ 打破了这种对称性。
- 自反性主导（Self-Attention Collapse）：任何非零向量与自身的点积 $x_A^T x_A = \Vert{}x_A\Vert{}^2${} 往往远大于它与其他词的点积，导致模型永远只盯着自己看，无法聚合上下文信息。
- 读写空间分离（K和V为什么要分开）：用来匹配的特征和要传递的信息不一定相同。比如代词"它"找先行词时，匹配看的是"名词、单数、有生命"等特征（K），取回的是这个词的语义内容（V）
