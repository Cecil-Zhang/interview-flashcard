---
domain: Large Language Model
tags: [llm]
---

# Transformers & LLMs

Shares the "Large Language Model" domain with llm.md, so both files appear together in the Domain filter.

## Explain scaled dot-product self-attention. {#scaled-dot-product-attention}
<!-- tags: transformer, must-know | difficulty: medium -->

### Answer
Each token's representation $x$ is projected into a query, key and value: $Q = XW_Q$, $K = XW_K$, $V = XW_V$. Then

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V
$$

1. $QK^\top$ scores how relevant every token is to every other token (an $n \times n$ matrix).
2. Divide by $\sqrt{d_k}$ to keep the scores in a range where softmax still has useful gradients.
3. The mask $M$ adds $-\infty$ to forbidden positions, e.g. future tokens in a decoder.
4. Softmax turns each row into weights that sum to 1.
5. Each output is a weighted average of the value vectors.

Unlike an RNN, every token attends to every other token in one step, so long-range dependencies are one hop away and the whole sequence is processed in parallel during training.

## Why is attention scaled by the square root of d_k? {#why-scale-sqrt-dk}
<!-- tags: transformer, must-know | difficulty: medium -->

### Answer
If the components of $q$ and $k$ are independent with mean 0 and variance 1, then

$$
\operatorname{Var}(q \cdot k) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = d_k
$$

so the dot products grow with dimension: with $d_k = 128$ their standard deviation is about 11. Large logits push the softmax into saturation, where one weight is nearly 1 and the rest nearly 0, so its gradients vanish and training becomes slow and unstable.

Dividing by $\sqrt{d_k}$ brings the variance back to 1, independent of the head dimension.

## Why use multi-head attention instead of a single attention head? {#multi-head-attention}
<!-- tags: transformer | difficulty: medium -->

### Answer
Multi-head attention runs $h$ attention operations in parallel, each in its own lower-dimensional subspace ($d_k = d_{\text{model}} / h$), then concatenates the results and mixes them with an output projection $W_O$:

$$
\operatorname{MultiHead}(X) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h)\, W_O
$$

Why it helps:
- **Different relationships at once:** one head can track syntax (e.g. subject–verb), another coreference, another nearby positions. A single softmax is one weighted average, so it would have to blend all of these.
- **Same cost:** splitting $d_{\text{model}}$ across heads keeps the parameters and FLOPs roughly equal to one full-width head.

Studies show many heads can be pruned after training with little loss, but multiple heads make optimization easier.

## What is the computational complexity of self-attention, and how can it be reduced? {#attention-complexity}
<!-- tags: transformer | difficulty: medium -->

### Answer
For sequence length $n$ and model width $d$:
- **Time:** $O(n^2 d)$ for the score matrix and the weighted sum.
- **Memory:** $O(n^2)$ for the attention matrix per head, if it is materialized.

The feed-forward layers cost $O(n d^2)$, so attention dominates once $n$ exceeds roughly $d$, i.e. for long contexts.

Ways to reduce the cost:
- **Exact but IO-efficient:** FlashAttention keeps the time quadratic but cuts memory to $O(n)$ and is much faster in practice.
- **Sparse or local attention:** sliding windows, plus a few global tokens (Longformer, BigBird, Mistral's sliding window).
- **Low-rank or kernel approximations:** Linformer, Performer (linear-time approximations).
- **Alternative architectures:** state-space models and linear RNNs (Mamba, RWKV) with linear-time sequence mixing, sometimes in hybrids with attention.
- **At inference:** the KV cache avoids recomputation, and multi-query or grouped-query attention shrinks it.


## Why does attention use separate $W_Q$, $W_K$ and $W_V$ instead of one matrix (or $X$ itself)? {#why-don-t-just-use-one-matrix-to-calculate-attention}
<!-- tags: transformer | difficulty: medium -->

### Answer
- **Symmetry:** if queries and keys are the same, either $Q = K = X$ or one shared projection $W$, the score matrix is symmetric:
$$
x_A^\top W W^\top x_B = x_B^\top W W^\top x_A
$$
  so token A attends to B exactly as strongly as B attends to A.
  - But language is asymmetric. An adjective depends on the noun it modifies far more than the noun depends on it. "it" needs its antecedent; the antecedent doesn't need "it".
  - Separate projections give the bilinear form $x_A^\top W_Q W_K^\top x_B$, which isn't symmetric.
- **Each token attends mostly to itself:** with $Q = K$, a token's score with itself is $\lVert x_A \rVert^2$.
  - By Cauchy–Schwarz, $x_A^\top x_B \le \lVert x_A \rVert \lVert x_B \rVert$. When norms are similar, the self-score is the largest in the row.
  - So each token mostly attends to itself, and little context gets mixed in.
  - With separate $W_Q$ and $W_K$, a token's query can point anywhere, including toward other tokens.
- **Matching vs. content (why K and V are separate):** the features used to *find* a token differ from the information worth *retrieving* from it.
  - When "it" looks for its antecedent, the keys encode matching features: noun, singular, inanimate.
  - The values carry what should be copied into "it": the antecedent's meaning.
  - One matrix would force a single representation to serve both purposes.
- **Why not one merged $d \times d$ matrix $W_{QK} = W_Q W_K^\top$?** Mathematically the scores only depend on this product. Keeping it factored has three advantages:
  - Each head's interaction has rank $d_{\text{head}}$, a cheap low-rank form, and each head gets its own subspace.
  - The parameter count is $2 d \cdot d_{\text{head}}$ per head instead of $d^2$.
  - You can cache the small per-token keys $k = W_K^\top x$ (the KV cache) instead of recomputing a $d$-dimensional product against every past token.

## What is Mixture of Experts (MoE)? {#what-is-mixture-of-experts-moe}
<!-- tags: llm | difficulty: easy -->

### Answer
MoE is a **sparsely activated** architecture. It replaces the FFN in a transformer block with $E$ independent FFNs, the "experts". A lightweight **router** then sends each token to only a few of them.

**How it works**
- The router is a linear layer followed by a softmax that scores the experts for each token.
- Each token is sent to its top-$k$ experts, usually $k = 1$ or $2$. Fine-grained MoEs such as DeepSeek-V3 use 8 of 256 small experts plus a shared expert.
- The token's output is the router-weighted sum of those experts' outputs.

**Why use it:** it decouples *total parameters* (knowledge capacity) from *active parameters* (FLOPs per token).
- Example: Mixtral 8×7B has about 47B parameters, but only about 13B are active per token. It runs at roughly the cost of a 13B dense model.

**Challenges**
- **Load balancing:**
  - The router tends to collapse onto a few experts.
  - The usual fix is an auxiliary balancing loss. DeepSeek-V3 instead adjusts per-expert biases.
  - A capacity factor limits tokens per expert, and the overflow tokens are dropped.
- **Memory:** all experts must sit in memory even though only a few run, so MoE saves compute, not memory.
- **Communication:** expert parallelism places experts on different GPUs, so every MoE layer needs two all-to-all exchanges of tokens.
- **Training instability:** router logits can blow up; a router z-loss penalizes large logits. Fine-tuning is also more fragile than for dense models.

## In an MoE model, why are only the FFN layers turned into experts, and rarely attention? {#moe-ffn-attention-moe}
<!-- tags: llm | difficulty: medium -->

### Answer
- **That's where the parameters are.**
  - The FFN holds about 2/3 of a transformer's parameters and matmul FLOPs: $8d^2$ of the roughly $12d^2$ per layer.
  - Sparsifying it gives the biggest gain in capacity per FLOP.
- **FFNs are per-token; attention mixes tokens.**
  - An FFN processes each position independently, so routing each token to a different expert is natural.
  - In attention, a token's query is compared with *every* other token's key. If each token's K and V came from a different expert, the keys would live in different spaces and their dot products wouldn't be comparable.
  - Fixing that means computing K and V with every expert for every token. That throws away the sparsity and multiplies the KV cache.
- **Attention's bottleneck isn't parameters.**
  - At long context, attention cost is dominated by the $QK^\top$ and $AV$ operations, plus reading the KV cache from memory. Both scale with sequence length, not with parameter count.
  - So sparsifying the projection weights would save little.
  - Attention is made cheaper in other ways: MQA/GQA, MLA (DeepSeek's compressed KV cache), and sliding-window or sparse attention.

Attention experts have been studied (e.g. MoA, SwitchHead), but they are rarely used in production models.

## Explain positional embedding, why do we need it and what characteristics a good embeeding should have? {#explain-positional-embedding-why-do-we-need-it-and-what-s}
<!-- tags: transformer, must-know | difficulty: medium -->

### Answer
Positional embedding is used to break the permutation invariance of self-attention, i.e. add positional information to tokens.
A good positional embeeding has the following characteristics
- Unique: Every position has unique embedding.
- Bounded: value can't grow with position, otherwise PE will dominate the word embedding.
- Length invariance: same position with the same embedding, irrelevant to sentence length.
- Easy to calculate relative distance.
- Better to propagate to unseen sentence length. 

## Why do sinusoidal PE use add instead of concat to inject positional embedding? {#why-do-sinusoidal-pe-use-add-instead-of-concat-to-inject}
<!-- tags: transformer | difficulty: medium -->

### Answer
- **Constant width:** adding keeps the residual stream at $d_{\text{model}}$.
  - Concatenating would widen every layer's input, adding parameters to every projection.
  - The alternative is to give part of the fixed width to position, which leaves fewer dimensions for meaning.
- **Little is lost:**
  - A linear layer after concatenation computes $W[\mathbf e; \mathbf p] = W_1 \mathbf e + W_2 \mathbf p$. Adding gives $W(\mathbf e + \mathbf p) = W\mathbf e + W\mathbf p$, so the only difference is that the two parts share one projection.
  - In high dimensions, the position and word embeddings occupy nearly orthogonal subspaces, so later layers can still pull them apart:
  $$
  \mathbf q = W_Q(\mathbf e + \mathbf p) = W_Q \mathbf e + W_Q \mathbf p
  $$
- **What attention sees:** with additive PE, the attention score expands into four terms:
$$
(\mathbf e_i + \mathbf p_i)^\top W_Q^\top W_K (\mathbf e_j + \mathbf p_j)
$$
  namely content–content, content–position, position–content and position–position.
  - That position–position term is what lets the model learn relative-position patterns.
  - Transformer-XL and DeBERTa later redesigned these terms explicitly.

## Compare positional encoding methods: sinusoidal, learned, ALiBi and RoPE. {#positional-encodings}
<!-- tags: transformer, must-know | difficulty: hard -->

### Answer
Attention is permutation-invariant, so position must be injected explicitly.

- **Sinusoidal (original Transformer):** fixed sine and cosine waves of different frequencies added to the token embeddings. No parameters. Relative distance tends to be broken by the projection of $W_Q, W_K$, and weak length extrapolation capability.
$$
PE_{(pos,2i)}=\sin(w_i \cdot pos),\;PE_{(pos,2i+1)}=\cos(w_i \cdot pos),\;w_i=10000^{-2i/d_{model}}
$$

- **Learned absolute:** a trainable vector per position (BERT, GPT-2). Simple, but it can't handle positions beyond those seen in training.
- **ALiBi:** no embeddings at all; adds a penalty proportional to the distance, $-\,s \cdot |m - n|$, directly to the attention scores, with a different slope $s$ per head. No parameters, and extrapolates well to longer sequences. However, it imposes a rigid assumption that attention must decay linearly with distance, which impairs the model's ability to accurately retrieve distant details (like in 'needle-in-a-haystack' tasks) over ultra-long contexts.
- **RoPE (rotary):** rotates each pair of query and key dimensions by an angle proportional to the position, $m\theta_i$. Because rotations compose, the score $q_m^\top k_n$ depends only on the **relative** offset $m - n$. Used by most modern LLMs (Llama, Qwen, Mistral), and extendable to longer contexts by rescaling the frequencies.

Trend: relative schemes (RoPE above all) won, because language depends mostly on relative distance and they extend to longer contexts more gracefully.

## Does RoPE erase semantic information? {#does-rope-erase-semantic-information}
<!-- tags: transformer | difficulty: medium -->

### Answer
RoPE rotates each query and key pair without changing its magnitude. Their content-dependent directions still affect attention scores, while $W_V$ are not rotated and carry information forward. Position modulates the query–key interaction; it does not replace token content.

## How does the model distinguish semantic similarity from relative position in RoPE? {#how-does-the-model-distinguish-semantic-similarity-from}
<!-- tags: transformer | difficulty: medium -->

### Answer
- Multiple frequency (high frequency for position, low frequency for semantic)
- The learned ability of $W_Q, W_K$
- Multi-Head attention specilization

## Describe the structure of a transformer block. Why use pre-norm? {#transformer-block}
<!-- tags: transformer | difficulty: medium -->

### Answer
A (decoder) block has two sublayers, each wrapped in a residual connection:

$$
h = x + \operatorname{Attention}(\operatorname{Norm}(x)), \qquad y = h + \operatorname{FFN}(\operatorname{Norm}(h))
$$

- **Attention** mixes information *across tokens*.
- **FFN** (feed-forward network) transforms each token *independently*: typically $d \to 4d \to d$ with a non-linearity, or a gated SwiGLU variant. It holds about two-thirds of the parameters and is thought to store much of the model's factual knowledge.
- **Residual connections** give gradients a direct path through deep stacks.

**Pre-norm vs post-norm:** the original Transformer normalized *after* adding the residual (post-norm), which needs careful learning-rate warmup and becomes unstable in deep models. Pre-norm normalizes the *input* of each sublayer, leaving the residual path as a clean identity, so very deep models train stably. Nearly all modern LLMs use pre-norm, usually with RMSNorm.

## Compare encoder-only, decoder-only and encoder–decoder transformers. {#encoder-decoder-architectures}
<!-- tags: transformer, must-know | difficulty: easy -->

### Answer
| Type | Attention | Pre-training | Examples | Good for |
| --- | --- | --- | --- | --- |
| Encoder-only | bidirectional | masked language modeling | BERT, RoBERTa | classification, embeddings, retrieval |
| Decoder-only | causal (each token sees only earlier ones) | next-token prediction | GPT, Llama, Qwen | text generation, chat |
| Encoder–decoder | bidirectional encoder; causal decoder with cross-attention to the encoder | span corruption, denoising | T5, BART, original Transformer | translation, summarization |

Decoder-only models dominate LLMs: one simple objective scales well on any text, the same model handles every task as generation, and inference with a KV cache is efficient. Causal masking means each position predicts the next token, so a single sequence yields $n$ training examples at once.

## What is the KV cache, and how much memory does it use? {#kv-cache}
<!-- tags: transformer, must-know | difficulty: medium -->

### Answer
During generation, each new token attends to all previous tokens. Their keys and values never change (thanks to causal masking), so they're stored instead of recomputed. Each step then only computes Q, K and V for the newest token, turning per-step work from $O(n^2)$ into $O(n)$.

**Memory per sequence:**

$$
2 \times n_{\text{layers}} \times n_{\text{kv heads}} \times d_{\text{head}} \times \text{seq len} \times \text{bytes per value}
$$

Example: Llama-2-7B has 32 layers, 32 heads of size 128, in FP16. That's $2 \times 32 \times 32 \times 128 \times 2$ bytes $= 512$ KB per token, or about **2 GB for a 4K-token sequence**.

The KV cache, not the weights, often limits batch size and context length at serving time. Ways to shrink it: multi-query or grouped-query attention (fewer KV heads), KV-cache quantization, PagedAttention (no fragmentation), sliding-window attention, and evicting less important tokens.


## Why KV Cache Works for Autoregressive Decoder-Only Models but Fails for Bidirectional Attention (e.g., BERT) {#why-kv-cache-works-for-autoregressive-decoder-only-models}
<!-- tags: transformer, must-know | difficulty: medium -->

### Answer
KV Cache relies on historical invariance across layers. While Layer 1's $K$ and $V$ depend solely on raw input token embeddings, from Layer 2 onward, every layer's $K$ and $V$ are projected from the contextualized hidden states output by the previous layer. In bidirectional attention, appending a new token alters the contextual representations of all preceding tokens in shallow layers, causing a cascading invalidation of all deeper $K$ and $V$ tensors.


## What are multi-query attention (MQA) and grouped-query attention (GQA)? {#mqa-gqa}
<!-- tags: transformer | difficulty: medium -->

### Answer
- **Multi-head attention (MHA):** every query head has its own key and value heads.
- **Multi-query attention (MQA):** all query heads share a **single** key/value head. The KV cache shrinks by a factor of $h$ and decoding gets much faster (it is memory-bandwidth bound), but quality can drop and training can be less stable.
- **Grouped-query attention (GQA):** a middle ground. Query heads are split into $g$ groups, each sharing one KV head. E.g. Llama-2-70B uses 64 query heads with 8 KV heads: an 8× smaller cache with quality close to MHA.

GQA is the default in most current LLMs. An existing MHA checkpoint can be converted by mean-pooling the KV heads within each group, then training briefly. DeepSeek's **multi-head latent attention (MLA)** goes further, compressing keys and values into a low-rank latent vector.

## How does FlashAttention speed up attention? {#flash-attention}
<!-- tags: transformer | difficulty: hard -->

### Answer
On GPUs, standard attention is limited by **memory bandwidth**, not arithmetic: it writes the $n \times n$ score and probability matrices to slow high-bandwidth memory (HBM) and reads them back.

FlashAttention computes **exactly the same result** without ever materializing that matrix:
- **Tiling:** load blocks of Q, K and V into fast on-chip SRAM and compute attention block by block.
- **Online softmax:** keep a running maximum and running sum per row, rescaling partial results as new blocks arrive, so softmax is computed in one pass.
- **Recomputation in the backward pass:** store only the small per-row softmax statistics and recompute the attention blocks, rather than saving the $n \times n$ matrix.

Result: memory drops from $O(n^2)$ to $O(n)$ and attention runs several times faster, which made long-context training practical. Later versions improved parallelism and GPU utilization further.

## How many parameters does a transformer have, and how much compute does training take? {#transformer-parameter-count}
<!-- tags: transformer | difficulty: hard -->

### Answer
Per layer, with model width $d$ and an FFN of width $4d$:
- **Attention:** $W_Q, W_K, W_V, W_O$, giving $4d^2$.
- **FFN:** $d \times 4d$ plus $4d \times d$, giving $8d^2$.
- **Total:** about $12 d^2$ per layer (ignoring biases and norms).

So the model has $N \approx 12 L d^2$ parameters, plus $V d$ for the token embeddings. Check with GPT-3: $L = 96$, $d = 12288$ gives $12 \times 96 \times 12288^2 \approx 174$B, close to the quoted 175B.

**Training compute:** about $C \approx 6ND$ FLOPs for $N$ parameters and $D$ tokens (2 for the forward pass, 4 for the backward pass). **Inference:** about $2N$ FLOPs per token.

**Training memory with Adam in mixed precision:** about 16 bytes per parameter (weights, gradients, FP32 master weights and two Adam moments), before activations. A 7B model therefore needs over 100 GB, which is why sharded training (ZeRO, FSDP) is needed.

## How does BPE tokenization work, and why use subword tokens? {#tokenization-bpe}
<!-- tags: must-know | difficulty: medium -->

### Answer
**Why subwords:** word-level vocabularies explode in size and can't handle unseen words; character-level sequences are very long. Subwords are a middle ground: common words stay a single token, and rare words split into pieces (e.g. "tokenization" might become "token" and "ization").

**Byte-pair encoding (BPE)** training:
1. Start with a base vocabulary of characters, or the 256 possible bytes for byte-level BPE.
2. Count all adjacent symbol pairs in the corpus and merge the most frequent pair into a new symbol.
3. Repeat until reaching the target vocabulary size (e.g. 32K–200K).

Encoding applies the learned merges in order. Byte-level BPE (GPT-2 onwards) can represent any string with no "unknown" token.

Alternatives: WordPiece (BERT) and the Unigram language model (SentencePiece).

**Consequences worth knowing:** arithmetic and spelling are hard because digits and letters are grouped unpredictably; some languages use far more tokens per word, so they cost more and fit less in the context window; a larger vocabulary means shorter sequences but a bigger embedding table.

## Compare next-token prediction and masked language modeling as pre-training objectives. {#pretraining-objectives}
<!-- difficulty: medium -->

### Answer
- **Causal language modeling (next-token prediction):** maximize $\sum_t \log P(x_t \mid x_{<t})$. Every position is a training signal, and the model is natively generative. Used by GPT-style decoder-only LLMs.
- **Masked language modeling (MLM):** mask about 15% of tokens and predict them from context on **both sides**. This gives strong bidirectional representations for understanding tasks, but only the masked tokens provide a learning signal, and the model can't generate text naturally. Used by BERT.
- **Span corruption / denoising:** mask contiguous spans and reconstruct them with a decoder (T5, BART).

Next-token prediction won for general-purpose LLMs: it scales smoothly, uses every token, and frames every task as generation. Encoder models remain popular for embeddings and classification because they're efficient.

## What do scaling laws say, and what did Chinchilla change? {#scaling-laws}
<!-- tags: must-know | difficulty: medium -->

### Answer
**Scaling laws** (Kaplan et al., 2020): test loss falls as a smooth **power law** in parameters $N$, data $D$ and compute $C$, over many orders of magnitude. This makes the performance of large runs predictable from small ones.

**Chinchilla** (Hoffmann et al., 2022): for a fixed compute budget $C \approx 6ND$, parameters and data should grow **in equal proportion**, at roughly **20 training tokens per parameter**. Earlier models such as GPT-3 (175B parameters, 300B tokens) were undertrained. Chinchilla (70B parameters, 1.4T tokens) beat much larger models using the same compute.

In practice, models are now trained far *beyond* the Chinchilla ratio (e.g. Llama 3 8B on about 15T tokens). Chinchilla minimizes *training* compute, but a smaller model trained longer is cheaper to *serve*, and inference cost dominates once a model is deployed.

## Describe the LLM training pipeline from pre-training to alignment. {#llm-training-pipeline}
<!-- tags: must-know | difficulty: medium -->

### Answer
1. **Pre-training:** next-token prediction on trillions of tokens of web text, code, books and so on. This builds knowledge and language ability, and takes almost all of the compute. Data quality (deduplication, filtering, the mix of sources) matters as much as scale.
2. **Mid-training / continued pre-training (optional):** extend the context length, add domain data (code, math), or anneal on high-quality data.
3. **Supervised fine-tuning (SFT):** train on curated (prompt, ideal response) pairs so the model follows instructions and adopts the chat format. Tens to hundreds of thousands of examples suffice; quality beats quantity.
4. **Preference alignment:** RLHF with a reward model and PPO, or a direct method such as DPO, trained on human or AI preference comparisons. It improves helpfulness and harmlessness, and makes the model refuse appropriately.
5. **Reasoning RL (newer models):** reinforcement learning with *verifiable* rewards, such as math answers and passing unit tests, which teaches long chain-of-thought reasoning (e.g. GRPO in DeepSeek-R1).

Evaluation and red-teaming run throughout, and safety tuning is woven into SFT and preference training.

## How does RLHF work? {#rlhf}
<!-- tags: must-know, reinforcement-learning | difficulty: hard -->

### Answer
1. **Collect preferences:** for a prompt, sample several responses from the SFT model; humans rank or pick the better one.
2. **Train a reward model** $r_\phi(x, y)$ that predicts preferences, typically with the Bradley–Terry loss:

$$
\mathcal{L} = -\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)
$$

where $y_w$ is the preferred and $y_l$ the rejected response.

3. **Optimize the policy with RL** (usually PPO) to maximize reward while staying close to the SFT reference model:

$$
\max_\pi\ \mathbb{E}\big[r_\phi(x, y)\big] - \beta\, D_{\text{KL}}\big(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)
$$

The **KL penalty** prevents **reward hacking**, where the policy exploits flaws in the imperfect reward model (e.g. overly long or sycophantic answers), and keeps the text fluent.

Costs: four models in memory (policy, reference, reward model, value critic), PPO is sensitive to hyperparameters, and human labels are expensive. RLAIF replaces the human labels with AI feedback.

## Compare DPO with RLHF. {#dpo-vs-rlhf}
<!-- tags: reinforcement-learning | difficulty: hard -->

### Answer
**Direct Preference Optimization (DPO)** shows that the KL-regularized RLHF objective has a closed-form optimal policy. That lets it skip the separate reward model and the RL loop, and train directly on preference pairs with a classification-style loss:

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)
$$

The policy itself acts as an implicit reward model, and $\beta$ controls how far it may move from the reference.

| | RLHF (PPO) | DPO |
| --- | --- | --- |
| Models | policy, reference, reward model, critic | policy and reference only |
| Data | samples generated during training (on-policy) | a fixed preference dataset (offline) |
| Stability | finicky to tune | simple, like supervised fine-tuning |
| Ceiling | can explore beyond the dataset | limited to the dataset's coverage |

DPO is popular for its simplicity. Online and iterative variants, which generate fresh pairs from the current model, close much of the gap. RL with verifiable rewards (e.g. GRPO) is used for reasoning, where correctness can be checked automatically.

## Compare full fine-tuning, LoRA and QLoRA. {#peft-lora-qlora}
<!-- tags: must-know | difficulty: medium -->

### Answer
- **Full fine-tuning:** update every weight. The highest ceiling, but it needs memory for gradients and optimizer states (about 16 bytes per parameter), a full model copy per task, and risks catastrophic forgetting.
- **LoRA:** freeze the base weights and learn a low-rank update for selected matrices (usually attention and FFN projections):

$$
W' = W + \frac{\alpha}{r} BA, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll d
$$

It trains well under 1% of the parameters, so optimizer memory shrinks dramatically. Adapters are a few MB each, so one base model can serve many tasks, and the update can be merged into $W$ for zero added latency. $B$ starts at zero, so training begins exactly at the base model.
- **QLoRA:** LoRA on top of a base model **quantized to 4-bit** (NF4), with double quantization and paged optimizers. It made fine-tuning 65B models possible on a single 48 GB GPU, with quality close to 16-bit LoRA.

Other parameter-efficient methods: prefix and prompt tuning, adapter layers. LoRA is the default choice.

## Explain greedy decoding, beam search, temperature, top-k and top-p sampling. {#decoding-strategies}
<!-- tags: must-know | difficulty: easy -->

### Answer
- **Greedy:** always pick the most likely next token. Deterministic, but prone to repetitive, dull text.
- **Beam search:** keep the $k$ best partial sequences. Good for tasks with a single correct output (translation), but produces bland, repetitive text in open-ended generation.
- **Temperature $T$:** sample from $\operatorname{softmax}(z / T)$. $T < 1$ sharpens the distribution (more deterministic), $T > 1$ flattens it (more random); $T \to 0$ is greedy.
- **Top-k:** sample only from the $k$ most likely tokens.
- **Top-p (nucleus):** sample from the smallest set of tokens whose probabilities add up to $p$ (e.g. 0.9). It adapts: few candidates when the model is confident, many when it is uncertain.
- Also used: **min-p** (keep tokens above a fraction of the top probability), **repetition and frequency penalties**, and **constrained decoding** (forcing valid JSON or a grammar).

Typical settings: low temperature or greedy for code, extraction and math; temperature around 0.7–1.0 with top-p 0.9–0.95 for creative writing or chat.

## What is perplexity? {#perplexity}
<!-- difficulty: easy -->

### Answer
Perplexity is the exponential of the average negative log-likelihood per token:

$$
\operatorname{PPL} = \exp\!\left(-\frac{1}{N}\sum_{t=1}^{N} \log P(x_t \mid x_{<t})\right)
$$

Intuitively, it is the effective number of equally likely choices the model is torn between at each step. A perplexity of 10 is like guessing uniformly among 10 tokens; lower is better, and 1 is perfect.

Caveats:
- It is only comparable between models with the **same tokenizer** (it depends on how text is split into tokens).
- It measures how well the model predicts the text, which correlates with downstream quality but doesn't guarantee helpfulness or factual accuracy.
- Aligned chat models often have *higher* perplexity on raw text than their base models, while being far more useful.

## Why do LLMs hallucinate, and how can it be reduced? {#hallucination}
<!-- tags: must-know | difficulty: medium -->

### Answer
**Causes:**
- The training objective rewards *plausible* continuations, not *true* ones, and the model has no built-in signal for "I don't know".
- Knowledge is stored lossily in the weights; rare facts are poorly memorized, and the training data has a cutoff date.
- Training on confident, authoritative text, plus fine-tuning and preference data that reward always giving an answer.
- Exposure bias: one early mistake, once generated, conditions everything after it.

**Mitigations:**
- **Retrieval-augmented generation (RAG):** ground answers in retrieved documents and cite the sources.
- Tool use: search, calculators, code execution, database queries.
- Training that rewards abstaining ("I'm not sure") and penalizes confident errors.
- Lower temperature for factual tasks; constrained outputs.
- Verification: self-consistency (sample several answers and check agreement), a second model or step that checks claims against the sources.
- Evaluate factual accuracy explicitly with fact-checking benchmarks and citation accuracy.

## Design a retrieval-augmented generation (RAG) system. {#rag}
<!-- tags: must-know, ml-system-design | difficulty: hard -->

### Answer
**Indexing (offline):**
1. Ingest documents and clean them (parse PDFs, HTML and tables).
2. **Chunk** them, e.g. 200–800 tokens with some overlap, respecting document structure (sections, headings).
3. Embed each chunk and store it in a vector index, alongside a keyword (BM25) index and metadata such as source, date and access permissions.

**Query time:**
1. Optionally rewrite the query (expansion, hypothetical answers, splitting multi-part questions).
2. **Hybrid retrieval:** combine dense and BM25 results, then **re-rank** the top 50–100 with a cross-encoder and keep the best 5–10.
3. Build the prompt: instructions, the retrieved chunks with their sources, and the question. Ask the model to answer only from the context and to cite sources.
4. Generate, then optionally verify that each claim is supported by the retrieved text.

**Evaluation:**
- Retrieval: recall@k and MRR against labeled relevant passages.
- Generation: faithfulness (grounded in the context), answer relevance, citation accuracy.
- End to end: human or LLM-judge ratings on a fixed test set, plus online feedback.

**Common failures:** bad chunking splits the key fact; the right document is never retrieved; contradictory or outdated sources; the model ignores context in the middle of a long prompt ("lost in the middle"); prompt injection hidden in retrieved documents; leaking documents to users without permission.

## How are LLMs extended to longer context windows? {#long-context-extension}
<!-- tags: transformer | difficulty: hard -->

### Answer
Models trained on, say, 4K tokens break on longer inputs: with RoPE, they meet rotation angles they never saw in training.

**RoPE rescaling methods** (followed by brief fine-tuning on long documents):
- **Position interpolation (PI):** scale positions down so the longer range maps into the trained range, e.g. position $m \to m / 4$ for a 4× extension. Simple, but it blurs fine-grained local positions.
- **NTK-aware scaling:** change the RoPE base frequency instead, stretching low frequencies (long-range) while keeping high frequencies (local detail) nearly intact.
- **YaRN:** interpolates differently per frequency band and adjusts the attention temperature. Strong results with little fine-tuning data.

**Other techniques:** progressive long-context training (gradually increasing the length), ring attention and sequence parallelism to fit long sequences across GPUs, FlashAttention for memory, and sliding-window or hybrid attention.

**Evaluate** beyond needle-in-a-haystack retrieval: use multi-hop and aggregation tasks (e.g. the RULER benchmark), since models often use only part of their advertised context well.

## How do you optimize LLM inference throughput and latency? {#llm-inference-optimization}
<!-- tags: must-know, ml-system-design | difficulty: hard -->

### Answer
Inference has two phases:
- **Prefill:** process the whole prompt in parallel. Compute-bound; determines time to first token.
- **Decode:** generate one token at a time. **Memory-bandwidth bound**, because every step reads all the weights and the KV cache; determines time per output token.

Techniques:
- **Continuous (in-flight) batching:** add and remove requests from the running batch at every step instead of waiting for the whole batch to finish. Large throughput gains.
- **PagedAttention (vLLM):** store the KV cache in fixed-size pages, like virtual memory. Removes fragmentation, allows more concurrent sequences, and lets requests share prompt prefixes.
- **Prefix caching:** reuse the KV cache for shared system prompts or document context.
- **Quantization:** INT8 or FP8, or 4-bit weights (AWQ, GPTQ), means less memory traffic, so decoding is faster.
- **Speculative decoding:** a small draft model proposes several tokens, and the large model verifies them all in one forward pass. Accepted tokens are guaranteed to follow the large model's exact distribution, typically giving a 2–3× speedup.
- **Smaller KV caches:** GQA or MQA, KV quantization.
- **Parallelism and hardware:** tensor parallelism to cut latency; separating prefill and decode onto different machines; fused kernels (FlashAttention, FlashDecoding).

Metrics to track: time to first token, time per output token, throughput (tokens per second per GPU), and cost per million tokens, at a target percentile latency.

## How do you evaluate an LLM? {#llm-evaluation}
<!-- tags: must-know | difficulty: medium -->

### Answer
- **Benchmarks** for capabilities: knowledge (MMLU), math (GSM8K, MATH), code (HumanEval, SWE-bench), reasoning, long context, safety. Watch for **contamination** (test data leaked into training) and saturation (top models all near the ceiling).
- **Human preference:** side-by-side comparisons and Elo-style leaderboards such as Chatbot Arena. They reflect real usefulness but are slow, expensive and favor style (length, formatting).
- **LLM-as-a-judge:** a strong model grades outputs against a rubric. Scales cheaply, but has biases: position, length, and a preference for its own outputs. Calibrate it against human labels, and randomize the order of compared answers.
- **Task-specific evaluation:** for a product, build a golden test set from real use cases, with automatic checks wherever possible (exact match, unit tests, JSON validity, faithfulness to sources) and track it over time as a regression suite.
- **Online:** A/B tests, thumbs up or down, retention, task completion.

Report the variance (sampling randomness, prompt sensitivity), not just a single number.

## Why do LLMs train in BF16 instead of FP16? {#bf16-vs-fp16}
<!-- difficulty: medium -->

### Answer
Both use 16 bits, but they allocate them differently:

| Format | Exponent bits | Mantissa bits | Range | Precision |
| --- | --- | --- | --- | --- |
| FP32 | 8 | 23 | about $10^{\pm 38}$ | high |
| FP16 | 5 | 10 | about $6 \times 10^{-8}$ to $65504$ | medium |
| BF16 | 8 | 7 | same as FP32 | low |

FP16's narrow range makes small gradients underflow to zero and large activations overflow, so it needs **loss scaling** and is fragile at LLM scale. BF16 has FP32's range, so it trains stably without loss scaling; neural networks tolerate its lower precision well.

**Mixed precision:** compute in BF16 for speed and memory savings, but keep FP32 master weights and accumulate sums in FP32. FP8 training (on Hopper-generation GPUs and newer) pushes further, with per-tensor scaling factors.

## What are in-context learning and chain-of-thought prompting? {#in-context-learning-cot}
<!-- difficulty: easy -->

### Answer
- **In-context learning (few-shot prompting):** the model performs a new task from a few input–output examples in the prompt, **without any weight update**. It emerges with scale; the examples mainly convey the task format and the label space. Results are sensitive to the choice and order of examples.
- **Chain-of-thought (CoT):** prompting the model to write intermediate reasoning steps ("let's think step by step", or worked examples) before answering. It markedly improves math and multi-step reasoning, because generating more tokens gives the model more computation per answer, and each step conditions the next.
- **Extensions:** self-consistency (sample several reasoning paths and take a majority vote), tool use mixed into the reasoning (ReAct), and **reasoning models** trained with RL to produce long internal chains of thought, which trade more inference compute for accuracy ("test-time compute scaling").

Caveat: a written chain of thought isn't guaranteed to be the model's *actual* reasoning process (faithfulness), so don't treat it as a reliable explanation.
