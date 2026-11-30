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



## What is Mixture of Experts (MoE)? {#what-is-mixture-of-experts-moe}
<!-- tags: llm | difficulty: easy -->

### Answer
MoE 是一种稀疏激活（Sparse Activation）架构：它将 Transformer 中的前馈网络（FFN）拆分为多个独立的子网络（“专家”），通过一个轻量级路由门控（Router），为每个输入的 Token 动态挑选少数几个最匹配的专家进行计算，从而实现“总参数量（知识容量）极大，但单次推理激活计算量（FLOPs）极小”的解耦。



## MoE 架构中，为什么只对 FFN 层做专家化，而很少对 Attention 层做 MoE？ {#moe-ffn-attention-moe}
<!-- tags: llm | difficulty: medium -->

### Answer
Attention 层的核心瓶颈在于 KV Cache 显存占用与访存带宽，而非参数计算量（FFN 占了 Transformer 约 $2/3$ 的参数和计算量）。如果对 Attention 做多专家路由，每个 Token 在不同层选择不同专家会导致 KV Cache 无法统一缓存或显存翻倍。