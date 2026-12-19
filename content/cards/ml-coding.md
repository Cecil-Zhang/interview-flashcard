---
domain: ML Coding
tags: [ml-code]
---

# ML Coding

## Implement a numerically stable softmax and log-softmax. {#pytorch-stable-softmax}
<!-- difficulty: easy -->

### Answer
$\mathrm{softmax}(x)_i = e^{x_i} / \sum_j e^{x_j}$ is unchanged by subtracting a constant, so subtract the max to avoid `exp` overflow:

```python
def softmax(x, dim=-1):
    x = x - x.max(dim=dim, keepdim=True).values
    e = x.exp()
    return e / e.sum(dim=dim, keepdim=True)

def log_softmax(x, dim=-1):
    return x - torch.logsumexp(x, dim=dim, keepdim=True)  # stable logsumexp
```

$\log\sum_j e^{x_j} = m + \log\sum_j e^{x_j - m}$ with $m = \max_j x_j$.

Prefer `log_softmax` over `softmax(...).log()`: the latter gives `-inf` when a probability underflows to 0.

## Implement cross-entropy loss from scratch, with `ignore_index` and label smoothing. {#pytorch-cross-entropy-scratch}
<!-- difficulty: medium -->

### Answer
With label smoothing $\varepsilon$, the target is $(1-\varepsilon)\,\text{one-hot} + \varepsilon / C$ uniform:

$$
\mathcal{L} = (1-\varepsilon)\,(-\log p_y) + \varepsilon \cdot \frac{1}{C}\sum_c (-\log p_c)
$$

```python
def cross_entropy(logits, target, ignore_index=-100, smoothing=0.0):
    # logits (N, C), target (N,) long
    logp = logits.log_softmax(dim=-1)
    valid = target != ignore_index
    t = target.clamp(min=0)                          # make ignored ids safe for gather
    nll = -logp.gather(-1, t.unsqueeze(-1)).squeeze(-1)
    uniform = -logp.mean(dim=-1)
    loss = (1 - smoothing) * nll + smoothing * uniform
    return loss[valid].mean()
```

Check it against `F.cross_entropy(logits, target, ignore_index=..., label_smoothing=...)`. At initialization, the loss should be about $\ln C$.

## Implement logistic regression from scratch in PyTorch, with and without `torch.optim`. {#pytorch-logistic-regression}
<!-- difficulty: easy -->

### Answer
```python
def train_logreg(X, y, lr=0.1, epochs=1000):
    # X (N, D) float, y (N,) in {0, 1}
    N, D = X.shape
    w = torch.zeros(D, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    for _ in range(epochs):
        logits = X @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, y.float())
        loss.backward()
        with torch.no_grad():                 # manual SGD step
            w -= lr * w.grad
            b -= lr * b.grad
            w.grad.zero_(); b.grad.zero_()
    return w.detach(), b.detach()
```

With an optimizer: `opt = torch.optim.SGD([w, b], lr=lr)`, then `opt.zero_grad(); loss.backward(); opt.step()`.

Follow-ups:
- **Manual gradient:** $\nabla_w = X^\top(\sigma(Xw+b) - y)/N$.
- **L2:** add `weight_decay`.
- **Multiclass:** `W` of shape `(D, C)` with `cross_entropy`.
- **Linear regression closed form:** `torch.linalg.lstsq(X, y).solution`.

## Implement dropout as an `nn.Module`. {#pytorch-dropout-impl}
<!-- difficulty: easy -->

### Answer
This is **inverted dropout**: scale at training time so inference is the identity.

```python
class Dropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        assert 0 <= p < 1
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = (torch.rand_like(x) > self.p).to(x.dtype)   # keep with prob 1 - p
        return x * keep / (1 - self.p)                     # E[output] = x
```

It depends on `self.training`, which is why `model.eval()` matters.

## Implement LayerNorm. {#pytorch-layernorm-impl}
<!-- difficulty: medium -->

### Answer
LayerNorm normalizes over the **feature** dimension(s) of each token independently, so it doesn't depend on the batch:

$$
y = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

```python
class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))

    def forward(self, x):                                   # (..., d)
        mu = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)   # biased variance
        return self.gamma * (x - mu) / torch.sqrt(var + self.eps) + self.beta
```

**RMSNorm**, used in Llama, drops the mean and $\beta$: `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma`.

## Implement BatchNorm1d, including running statistics. {#pytorch-batchnorm-impl}
<!-- difficulty: hard -->

### Answer
```python
class BatchNorm1d(nn.Module):
    def __init__(self, d, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))
        self.register_buffer("running_mean", torch.zeros(d))
        self.register_buffer("running_var", torch.ones(d))

    def forward(self, x):                                 # (N, d)
        if self.training:
            mu = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)
            with torch.no_grad():
                n = x.shape[0]
                m = self.momentum
                self.running_mean.mul_(1 - m).add_(m * mu)
                self.running_var.mul_(1 - m).add_(m * var * n / (n - 1))  # unbiased for running stats
        else:
            mu, var = self.running_mean, self.running_var
        x_hat = (x - mu) / torch.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta
```

Points to mention:
- **Statistics are per feature, across the batch.** Training uses batch statistics; eval uses running averages.
- **Running stats are buffers,** not parameters.
- **Small batches make the statistics noisy.**
- **It has a train/eval discrepancy.** That's why transformers use LayerNorm instead.
- **For images (`BatchNorm2d`),** statistics are taken over `(N, H, W)` per channel.

## Implement multi-head self-attention with an optional causal mask. {#pytorch-multi-head-attention}
<!-- tags: must-know, transformer | difficulty: medium -->

### Answer
```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, head_num, dropout_rate, qkv_bias=False):
        super().__init__()
        assert (d_out % head_num == 0), \
            "d_out must be divisible by head_num"
        self.d_out = d_out
        self.head_num = head_num
        self.head_dim = d_out // head_num
        self.W_q = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_k = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_v = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out) # Linear layer to combine head outputs
        self.dropout = nn.Dropout(p=dropout_rate)
        # causal mask: True above the diagonal = future positions to hide
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1).bool())

    def forward(self, x, attention_mask=None, rope=None, causal=True):
        """
        x:              (b, num_tokens, d_in)
        attention_mask: (b, num_tokens), 1 = real token, 0 = pad (HF convention). None = no padding.
        rope:           optional RotaryEmbedding applied to queries and keys. None = no RoPE.
        causal:         True = decoder (each token sees only itself and the past);
                        False = encoder (bidirectional, every token sees every token).
        """
        b, num_tokens, d_in = x.shape
        queries = self.W_q(x)  # (b, num_tokens, d_out)
        keys = self.W_k(x)
        values = self.W_v(x)

        # We implicitly split the matrix by adding a `head_num` dimension
        # Split last dim: (b, num_tokens, d_out) -> (b, num_tokens, head_num, head_dim)
        queries = queries.view(b, num_tokens, self.head_num, self.head_dim)
        keys = keys.view(b, num_tokens, self.head_num, self.head_dim)
        values = values.view(b, num_tokens, self.head_num, self.head_dim)

        # Move heads before tokens so each head attends independently
        queries = queries.transpose(1, 2) # (b, head_num, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        if rope is not None:
            # RoPE rotates Q and K (not V) per head, so q·k depends on relative position
            queries, keys = rope(queries), rope(keys)

        attn_scores = queries @ keys.transpose(2, 3) # (b, head_num, num_tokens, num_tokens)

        # Mask convention here: True = hide
        if causal:
            mask = self.mask[:num_tokens, :num_tokens] # (n, n), broadcasts as (1, 1, n, n)
        else:
            mask = torch.zeros(num_tokens, num_tokens, dtype=torch.bool, device=x.device) # hide nothing
        if attention_mask is not None:
            # Hide pad KEYS (columns) so no query attends to padding.
            # (b, n) -> (b, 1, 1, n): same for every head and every query row
            pad_mask = (attention_mask == 0)[:, None, None, :]
            mask = mask | pad_mask # (b, 1, n, n)

        # Finite min instead of -inf: a fully hidden row (e.g. a left-pad query under the
        # causal mask) becomes uniform instead of NaN (softmax of all -inf = 0/0).
        attn_scores = attn_scores.masked_fill(mask, torch.finfo(attn_scores.dtype).min)

        attn_weights = torch.softmax(attn_scores / self.head_dim ** 0.5, dim=-1) # scale by sqrt(head_dim)
        attn_weights = self.dropout(attn_weights)

        # (b, head_num, num_tokens, head_dim) -> (b, num_tokens, head_num, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)
        # transpose makes memory non-contiguous; view needs contiguous (or use .reshape)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out) # (b, num_tokens, d_out)
        context_vec = self.out_proj(context_vec) # (b, num_tokens, d_out)
        return context_vec
```

Talking points:
- **Splitting into heads is just a reshape.** `view` then `transpose(1, 2)` turns `(b, n, d_out)` into `(b, head_num, n, head_dim)`. Each head attends independently in its own `head_dim`-sized subspace, and the total cost is the same as single-head attention with width `d_out`.
- **Why scale by $\sqrt{\text{head\_dim}}$:** with unit-variance entries, $q \cdot k$ has variance `head_dim`. Dividing brings the logits back to variance 1, so the softmax doesn't saturate and its gradients don't vanish. The scale uses `head_dim`, not `d_out`, because each dot product is taken within one head.
- **Causal (decoder) vs bidirectional (encoder) attention.**
  - **`causal=True`** (GPT, Llama): token $i$ attends only to positions $\le i$. This is required for next-token training, because with teacher forcing the whole sequence is fed at once and the model must not see the token it predicts. It also enables the KV cache: past keys and values never change when a new token arrives.
  - **`causal=False`** (BERT, ViT, the original Transformer's encoder): every token sees full left and right context, which gives better representations for classification, retrieval embeddings, and masked-LM (MLM) pre-training. But it can't generate autoregressively, and the whole sequence must be recomputed whenever it changes.
  - **Padding is masked in both modes.** The pad mask is independent of the causal flag.
  - **Related variants:** cross-attention in encoder–decoder models (Q from the decoder, K/V from the encoder, not causal) and prefix-LM (bidirectional over the prompt, causal over the generated part).
- **Causal mask as a buffer.** `register_buffer` makes the `triu(..., diagonal=1)` mask move with `.to(device)` without being trained. Slicing `[:n, :n]` supports shorter inputs, but `context_length` caps the sequence length in causal mode. The bidirectional mask is built on the fly, so it has no such cap.
- **Mask convention: `True` = hide.** `masked_fill` writes where the mask is `True`. This is the **opposite** of the boolean `attn_mask` in `F.scaled_dot_product_attention`, where `True` means *attend*, so flip it if you switch.
- **Padding masks keys, not queries.** The pad mask is `(b, 1, 1, n)`, so it hides padding *columns* for every head and every query. Outputs at pad *query* positions are still computed but meaningless, so exclude them from the loss (`ignore_index`) or pooling.
- **`finfo.min` instead of `-inf`.** A fully hidden row would give softmax(all `-inf`) = 0/0 = NaN, for example a left-padded query under the causal mask. With the most negative finite value, that row becomes uniform instead, and the NaN can't spread through later layers.
- **Fusing the Q, K, V projections.** Replace the three `nn.Linear(d_in, d_out)` with one `nn.Linear(d_in, 3 * d_out)` and `split(d_out, dim=-1)`.
  - It is **mathematically identical**: the three weight matrices are stacked into one.
  - It is **faster**: one large GEMM instead of three small ones. That means fewer kernel launches, `x` is read from memory once, and a bigger matmul uses the GPU's tensor cores better.
  - Most production code fuses (GPT-2's `c_attn`, PyTorch's `in_proj_weight`).
  - **When fusion is limited:** in cross-attention Q comes from a different input than K and V, so only K and V can be fused. With GQA/MQA, K and V are narrower, so the fused output is `d_out + 2 * kv_dim`, not `3 * d_out`.
- **`contiguous()` before `view`.** After `transpose`, memory is no longer laid out as `(b, n, d_out)`, so `view` would fail. Use `.contiguous().view(...)` or `.reshape(...)`.
- **`out_proj` mixes the heads.** Concatenating the heads alone keeps them separate, and the final linear layer lets information combine across heads.
- **Cost:** $O(n^2 \cdot d_\text{out})$ time and $O(b \cdot \text{head\_num} \cdot n^2)$ memory for the attention matrix.
- **In production:** `F.scaled_dot_product_attention(q, k, v, attn_mask=..., is_causal=True)` dispatches to FlashAttention or memory-efficient kernels, which never materialize the $n \times n$ matrix.

## Implement sinusoidal positional encoding and RoPE. {#pytorch-positional-encodings}
<!-- tags: transformer | difficulty: hard -->

### Answer
```python
class SinusoidalPositionalEncoding(nn.Module):
    """Fixed encodings added to token embeddings (original Transformer)."""
    def __init__(self, context_length, emb_dim, base=10000.0):
        super().__init__()
        assert emb_dim % 2 == 0
        pos = torch.arange(context_length).float().unsqueeze(1)                 # (L, 1)
        inv_freq = base ** (-torch.arange(0, emb_dim, 2).float() / emb_dim)     # (emb_dim/2,)
        angles = pos * inv_freq                                                  # (L, emb_dim/2)
        pe = torch.zeros(context_length, emb_dim)
        pe[:, 0::2] = torch.sin(angles)                                          # even dims
        pe[:, 1::2] = torch.cos(angles)                                          # odd dims
        self.register_buffer("pe", pe, persistent=False)                        # not trained, not saved

    def forward(self, num_tokens):
        return self.pe[:num_tokens]                                              # (n, emb_dim), broadcasts over batch


class RotaryEmbedding(nn.Module):
    """RoPE: rotate each (i, i + head_dim/2) pair of q and k by angle pos * theta_i."""
    def __init__(self, head_dim, context_length, base=10000.0):
        super().__init__()
        assert head_dim % 2 == 0
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))   # (head_dim/2,)
        angles = torch.outer(torch.arange(context_length).float(), inv_freq)            # (L, head_dim/2)
        angles = torch.cat([angles, angles], dim=-1)                                     # (L, head_dim)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x):                                  # x (b, head_num, n, head_dim)
        n = x.shape[-2]
        cos = self.cos[:n].to(x.dtype)                     # (n, head_dim), broadcasts over b and heads
        sin = self.sin[:n].to(x.dtype)
        x1, x2 = x.chunk(2, dim=-1)                        # halves of head_dim
        rotated = torch.cat([-x2, x1], dim=-1)             # "rotate half"
        return x * cos + rotated * sin                     # [x1 cos - x2 sin, x2 cos + x1 sin]
```

Talking points:
- **Sinusoidal.** $PE_{(p,\,2i)} = \sin(p / 10000^{2i/d})$ and $PE_{(p,\,2i+1)} = \cos(p / 10000^{2i/d})$.
  - Each pair of dims is a clock at a different frequency, from fast (local order) to slow (coarse position).
  - $PE_{p+k}$ is a fixed linear function (a rotation) of $PE_p$, which makes relative offsets easy to learn.
  - It has no parameters and is **added** once to the input embeddings.
- **RoPE** is **not added** to the input. It **rotates** $q$ and $k$ inside every attention layer, after the heads are split, so it is applied per head with `head_dim`. Because rotations compose, $\langle R_m q, R_n k \rangle = \langle q, R_{n-m} k \rangle$: the score depends only on the **relative** offset $n - m$.
- **Why V isn't rotated.** Position only needs to affect *which* tokens are attended to, which is decided by q·k. V carries the content being mixed.
- **"Rotate half" vs interleaved pairs.** This layout (GPT-NeoX/Llama style in Hugging Face) pairs dim $i$ with $i + d/2$. The original paper pairs $(2i, 2i+1)$. They are equivalent up to a permutation of the weights, but checkpoints must match the convention used in training.
- **Extrapolation.** Learned embeddings can't go past `context_length` at all. Sinusoidal and RoPE are defined for any position, but quality still drops beyond the training length. RoPE is extended with position interpolation, NTK scaling or YaRN.
- **KV cache with RoPE.** Rotate each new key at its absolute position once, before caching. Cached keys never need re-rotating.

## Implement a transformer decoder block (pre- or post-norm) and a tiny GPT with learned, sinusoidal or RoPE positions. {#pytorch-transformer-block}
<!-- tags: transformer | difficulty: hard -->

### Answer
```python
class TransformerBlock(nn.Module):
    def __init__(self, emb_dim, context_length, head_num, dropout_rate,
                 qkv_bias=False, norm_first=True):
        super().__init__()
        self.norm_first = norm_first                        # True = pre-norm, False = post-norm
        self.norm1 = nn.LayerNorm(emb_dim)
        self.attn = MultiHeadAttention(
            d_in=emb_dim, d_out=emb_dim,                    # d_out == d_in so the residual add works
            context_length=context_length, head_num=head_num,
            dropout_rate=dropout_rate, qkv_bias=qkv_bias,
        )
        self.norm2 = nn.LayerNorm(emb_dim)
        self.ff = nn.Sequential(                            # position-wise feed-forward, 4x expansion
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )
        self.drop_resid = nn.Dropout(dropout_rate)

    def forward(self, x, attention_mask=None, rope=None):  # x (b, num_tokens, emb_dim)
        if self.norm_first:
            # pre-norm: x + Sublayer(LayerNorm(x))
            x = x + self.drop_resid(self.attn(self.norm1(x), attention_mask, rope))
            x = x + self.drop_resid(self.ff(self.norm2(x)))
        else:
            # post-norm (original Transformer): LayerNorm(x + Sublayer(x))
            x = self.norm1(x + self.drop_resid(self.attn(x, attention_mask, rope)))
            x = self.norm2(x + self.drop_resid(self.ff(x)))
        return x                                            # (b, num_tokens, emb_dim)


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, emb_dim=256, context_length=512, head_num=4,
                 n_layers=4, dropout_rate=0.1, norm_first=True, pos_type="learned"):
        super().__init__()
        assert pos_type in ("learned", "sinusoidal", "rope")
        self.context_length = context_length
        self.pos_type = pos_type
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)

        self.pos_emb, self.rope = None, None
        if pos_type == "learned":
            self.pos_emb = nn.Embedding(context_length, emb_dim)               # trained, added to input
        elif pos_type == "sinusoidal":
            self.pos_emb = SinusoidalPositionalEncoding(context_length, emb_dim)  # fixed, added to input
        else:
            self.rope = RotaryEmbedding(emb_dim // head_num, context_length)   # applied inside attention

        self.drop_emb = nn.Dropout(dropout_rate)
        self.blocks = nn.ModuleList(
            TransformerBlock(emb_dim, context_length, head_num, dropout_rate, norm_first=norm_first)
            for _ in range(n_layers)
        )
        # pre-norm leaves the residual stream un-normalized, so it needs a final norm;
        # post-norm blocks already end with LayerNorm
        self.final_norm = nn.LayerNorm(emb_dim) if norm_first else nn.Identity()
        self.out_head = nn.Linear(emb_dim, vocab_size, bias=False)
        self.out_head.weight = self.tok_emb.weight          # weight tying

    def forward(self, in_idx, attention_mask=None, targets=None):
        b, num_tokens = in_idx.shape
        assert num_tokens <= self.context_length, "sequence longer than the mask / position buffers"
        x = self.tok_emb(in_idx)                            # (b, n, emb_dim)
        if self.pos_type == "learned":
            x = x + self.pos_emb(torch.arange(num_tokens, device=in_idx.device))
        elif self.pos_type == "sinusoidal":
            x = x + self.pos_emb(num_tokens)
        x = self.drop_emb(x)

        for block in self.blocks:
            x = block(x, attention_mask, self.rope)         # rope is None unless pos_type == "rope"
        logits = self.out_head(self.final_norm(x))          # (b, n, vocab_size)

        loss = None
        if targets is not None:            # targets = in_idx shifted left by 1; pads set to -100
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
            )
        return logits, loss
```

Talking points:
- **Pre-norm vs post-norm.**
  - **Post-norm** (original Transformer, BERT) is `LayerNorm(x + Sublayer(x))`. Every residual path passes through a LayerNorm, so gradients to early layers are rescaled at each layer. Deep stacks need learning-rate warmup and careful init to train.
  - **Pre-norm** (GPT-2 onward, Llama) is `x + Sublayer(LayerNorm(x))`. It leaves an identity path from input to output, so it trains stably with less warmup, but it needs a `final_norm`.
  - The trade-off: post-norm can reach slightly better quality when it does train, while pre-norm's residual stream grows with depth.
- **Where position enters.**
  - **Learned** and **sinusoidal** encodings are *added* to the embeddings once at the input.
  - **RoPE** is applied to q and k in *every* layer and leaves the residual stream position-free.
  - One `RotaryEmbedding` is shared by all blocks, since its cos/sin tables are fixed buffers.
- **The original Transformer** used post-norm + sinusoidal and multiplied embeddings by $\sqrt{d}$ so they weren't swamped by the encoding. Modern LLMs use pre-norm (often RMSNorm) + RoPE.
- **Residual connections need matching widths.** `d_out` must equal `emb_dim` for `x + attn(x)` to work.
- **Two kinds of sublayer.** Attention mixes information *across tokens*. The feed-forward network works on each position independently and holds most of the parameters: $8\,d^2$ of the block's roughly $12\,d^2$.
- **Dropout in three places:** on embeddings, on attention weights (inside `MultiHeadAttention`), and on each sublayer's output before the residual add.
- **Next-token loss.** `targets` are the inputs shifted left by one. Padding is set to `-100` so `ignore_index` drops those positions, including the meaningless outputs at pad queries.
- **Weight tying.** The output head shares the token-embedding matrix. That saves `vocab_size × emb_dim` parameters and often improves perplexity.
- **Context limit.** Here the causal-mask buffer and the position tables all cap length at `context_length`. Unlike learned embeddings, sinusoidal encodings and RoPE could be computed for longer sequences.

## Implement masked mean pooling over padded token embeddings. {#pytorch-masked-mean-pooling}
<!-- difficulty: easy -->

### Answer
This is common in sentence embeddings and two-tower models.

```python
def masked_mean(emb, mask):
    # emb (B, T, D), mask (B, T) bool, True = real token
    m = mask.unsqueeze(-1).to(emb.dtype)              # (B, T, 1)
    return (emb * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)

emb = nn.Embedding(vocab, d, padding_idx=0)            # pad embedding is zero, gets no gradient
```

For masked max pooling, use `emb.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values`.

A plain `emb.mean(dim=1)` silently averages in the padding, which is wrong.

## How do you compute Conv2d output shapes? Write a small CNN classifier. {#pytorch-conv-shapes}
<!-- difficulty: medium -->

### Answer
The output size for each spatial dim is

$$
H_\text{out} = \left\lfloor \frac{H + 2P - D(K-1) - 1}{S} \right\rfloor + 1
$$

With dilation $D = 1$ this is $\lfloor (H + 2P - K)/S \rfloor + 1$. So $K=3, P=1, S=1$ keeps the size, and $S=2$ halves it.

The parameter count is $C_\text{out}(C_\text{in} K^2 + 1)$.

```python
class CNN(nn.Module):                          # input (B, 1, 28, 28)
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                   # 28 -> 14
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                   # 14 -> 7
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, n_classes)
        )

    def forward(self, x):
        return self.head(self.features(x))
```

PyTorch image layout is **NCHW**. `nn.AdaptiveAvgPool2d(1)` makes the head independent of input size.

## Implement k-means in NumPy, vectorized. {#pytorch-kmeans}
<!-- tags: must-know, ml-basics | difficulty: medium -->

### Answer
```python
import numpy as np


class KMeans:

  def __init__(
      self,
      n_clusters: int = 3,
      max_iters: int = 100,
      tol: float = 1e-4,
      random_state: int = 42,
  ):
    self.n_clusters = n_clusters
    self.max_iters = max_iters
    self.tol = tol
    self.random_state = random_state
    self.centroids = None

  def _compute_distances_sq(self, X: np.ndarray) -> np.ndarray:
    """利用 ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x @ c.T 计算平方欧氏距离

    X: (N, D), self.centroids: (K, D) -> 返回: (N, K)
    """
    X_sq = np.sum(X**2, axis=1, keepdims=True)  # (N, 1)
    C_sq = np.sum(self.centroids**2, axis=1, keepdims=True).T  # (1, K)
    dists_sq = X_sq + C_sq - 2.0 * (X @ self.centroids.T)  # (N, K)
    return np.maximum(dists_sq, 0.0)  # 防止浮点误差出现微弱负数

  def fit(self, X: np.ndarray):
    N, D = X.shape
    rng = np.random.default_rng(self.random_state)

    # 1. 随机无放回抽取 K 个样本作为初始质心
    init_indices = rng.choice(N, size=self.n_clusters, replace=False)
    self.centroids = X[init_indices].copy()  # (K, D)

    for _ in range(self.max_iters):
      # 2. E-Step: 计算距离并分配最近簇标签
      dists_sq = self._compute_distances_sq(X)  # (N, K)
      labels = np.argmin(dists_sq, axis=1)  # (N,)

      # 3. M-Step: 根据分配结果更新质心
      new_centroids = np.zeros_like(self.centroids)
      for k in range(self.n_clusters):
        cluster_points = X[labels == k]
        if len(cluster_points) > 0:
          new_centroids[k] = cluster_points.mean(axis=0)
        else:
          # 【高频边界防护】空簇处理：如果某质心没有分到任何点，随机重新采样一个样本点
          new_centroids[k] = X[rng.integers(0, N)]

      # 4. 检查收敛：计算所有质心移动的最大距离（或 Frobenius 范数）
      shift = np.linalg.norm(new_centroids - self.centroids)
      self.centroids = new_centroids
      if shift < self.tol:
        break

    return self

  def predict(self, X: np.ndarray) -> np.ndarray:
    dists_sq = self._compute_distances_sq(X)
    return np.argmin(dists_sq, axis=1)
```

Talking points:
- **Lloyd's algorithm as hard EM.**
  - **E-step:** assign each point to its nearest centroid.
  - **M-step:** move each centroid to the mean of its points. The mean is the point minimizing the sum of squared distances.
  - **Convergence:** neither step can increase inertia ($\sum_i \lVert x_i - c_{z_i} \rVert^2$), and there are finitely many assignments, so it converges, but only to a **local** optimum.
  - **Link to GMMs:** k-means is the limit of a Gaussian mixture with shared spherical variance going to 0, where the soft assignments become hard.
- **Distance trick** (`_compute_distances_sq`): $\lVert x - c \rVert^2 = \lVert x \rVert^2 + \lVert c \rVert^2 - 2\,x \cdot c$ gives the `(N, K)` matrix from one matmul. Naive broadcasting `X[:, None, :] - C[None, :, :]` would allocate `(N, K, D)`. `np.maximum(..., 0)` clips tiny negatives from floating-point cancellation, and squared distances are enough for `argmin`, so no `sqrt` is needed.
- **M-step loop over K.** Each `X[labels == k]` scans all N labels, so the step costs $O(NKD)$, the same order as the E-step. Looping in Python is fine because K is small.
  - **Fully vectorized alternative:** `sums = np.zeros((K, D)); np.add.at(sums, labels, X); counts = np.bincount(labels, minlength=K)`.
  - **Classic bug:** `sums[labels] += X`. With repeated indices, only the last write per cluster survives.
- **Initialization.** Random init uses `replace=False`, so it never picks the same sample twice, but it can still put two centroids in one true cluster.
  - **k-means++:** pick the first center at random, then sample each next one with probability $\propto D(x)^2$, the squared distance to the nearest chosen center. It's $O(\log K)$-competitive in expectation and converges faster.
  - **Restarts (`n_init`):** fit with several seeds and keep the run with the lowest inertia.
- **Empty clusters.** Re-seeding at a random sample works and keeps inertia non-increasing. A stronger choice is the point **farthest** from its centroid (`dists_sq[np.arange(N), labels].argmax()`), which splits the worst-fit region.
- **Convergence check.** `shift` is the Frobenius norm of all centroid moves, so the code doesn't quite match its comment, which mentions the maximum single-centroid move (`np.linalg.norm(diff, axis=1).max()`).
  - **`tol` is absolute, so it depends on feature scale.** scikit-learn scales it by the data's variance.
  - **Alternative stop condition:** stop when `labels` stop changing.
  - **`max_iters` caps the cost** if the loop oscillates numerically.
- **API gaps worth mentioning:**
  - `fit` doesn't store `labels_` or `inertia_`; add them by computing one final assignment after the loop.
  - `predict` before `fit` fails, because `centroids` is `None`.
  - `rng.choice` raises an error if `n_clusters > N`, so validate the input.
- **Complexity:** $O(NKD)$ time per iteration, and $O(NK)$ memory for the distance matrix. For very large N, process the data in chunks, or use **mini-batch k-means**.
- **Choosing K:** the elbow in inertia vs K, the silhouette score, or the gap statistic. Inertia always falls as K grows, so it can't be minimized directly.
- **Limitations:**
  - It assumes convex, roughly spherical, similarly sized clusters. Use GMM, DBSCAN or spectral clustering otherwise.
  - Euclidean distance makes it **scale-sensitive**, so standardize features first.
  - Means are pulled by outliers; k-medoids is more robust.

## Implement temperature, top-k and top-p (nucleus) sampling for next-token generation. {#pytorch-sampling}
<!-- tags: llm | difficulty: medium -->

### Answer
```python
def sample(logits, temperature=1.0, top_k=None, top_p=None):
    # logits (B, V) for the last position
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)              # greedy
    logits = logits / temperature
    if top_k is not None:
        kth = logits.topk(top_k, dim=-1).values[:, -1:]         # (B, 1)
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, idx = logits.sort(dim=-1, descending=True)
        probs = sorted_logits.softmax(dim=-1)
        cum = probs.cumsum(dim=-1)
        remove = cum - probs > top_p                             # keep the token that crosses p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, num_samples=1)              # (B, 1)

@torch.inference_mode()
def generate(model, ids, max_new_tokens, **kw):
    for _ in range(max_new_tokens):
        logits, _ = model(ids[:, -max_len:])                    # crop to context window
        nxt = sample(logits[:, -1, :], **kw)
        ids = torch.cat([ids, nxt], dim=1)
    return ids
```

Without a KV cache, every step recomputes the whole prefix, so generation costs $O(T^2)$ forward passes' worth of work.

## How do you initialize weights in PyTorch? {#pytorch-weight-init}
<!-- difficulty: easy -->

### Answer
**Defaults:** `nn.Linear` and `nn.Conv*` use Kaiming-uniform-style init (`a=√5`); `nn.Embedding` uses $\mathcal{N}(0,1)$.

**Custom init** with `model.apply`:

```python
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)          # tanh/sigmoid/linear
        # nn.init.kaiming_normal_(m.weight, nonlinearity="relu")  # ReLU nets
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)   # GPT-2 style

model.apply(init_weights)                           # recursively visits every submodule
```

`nn.init.*_` functions are in-place and already run under `no_grad`.

**Why init matters:** keeping the activation variance near 1 across layers avoids vanishing or exploding signals.
- **Xavier:** $\mathrm{Var}(W) = 2/(n_\text{in}+n_\text{out})$.
- **He:** $\mathrm{Var}(W) = 2/n_\text{in}$, for ReLU.

## Set up AdamW with no weight decay on biases and norms, plus a linear-warmup cosine LR schedule. {#pytorch-optimizer-scheduler}
<!-- difficulty: medium -->

### Answer
```python
decay, no_decay = [], []
for name, p in model.named_parameters():
    if not p.requires_grad:
        continue
    (decay if p.ndim >= 2 else no_decay).append(p)   # matrices decay; biases, norm weights don't

opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=3e-4, betas=(0.9, 0.95),
)

def lr_lambda(step, warmup=1000, total=100_000, min_ratio=0.1):
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
# each step: opt.step(); sched.step()
```

- **Why AdamW and not Adam with L2:** AdamW applies weight decay *decoupled* from the adaptive gradient scaling.
- **Why warmup:** it avoids large, noisy updates while Adam's second-moment estimates are still poor.
- **Other ways to vary the LR:** `param_groups` can also give different LRs to different parts, e.g. a smaller LR for a pretrained backbone.

## How do you implement gradient clipping and gradient accumulation? {#pytorch-grad-clip-accumulation}
<!-- difficulty: medium -->

### Answer
```python
accum_steps = 4                                  # effective batch = batch_size * 4
opt.zero_grad()
for step, (x, y) in enumerate(loader):
    loss = loss_fn(model(x), y) / accum_steps    # scale so the gradients average
    loss.backward()                              # gradients accumulate in .grad
    if (step + 1) % accum_steps == 0:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        opt.zero_grad()
```

- **`clip_grad_norm_`** rescales all gradients together so the global L2 norm is at most `max_norm`. It returns the pre-clip norm, which is useful to log because spikes signal instability. Call it **after `backward`, before `step`**.
- **Accumulation** simulates a larger batch when memory is limited. It doesn't reproduce BatchNorm statistics of the large batch.
- **With DDP,** wrap the non-final micro-steps in `model.no_sync()` to skip redundant all-reduces.

## Implement best-split of a simple decision tree {#implement-best-split-of-a-simple-decision-tree}
<!-- difficulty: medium -->

### Answer
```python
import numpy as np

def impurity(counts, n, criterion="gini"):
    """counts: 各类别的样本数, shape (C,);  n: 样本总数"""
    p = counts / n
    if criterion == "gini":
        return 1.0 - np.sum(p ** 2)       # Gini = 1 - Σ p_k²
    p = p[p > 0]                          # 避免 log(0)
    return -np.sum(p * np.log2(p))        # Entropy = -Σ p_k log p_k


def best_split(X, y, n_classes, criterion="gini", min_samples_leaf=1):
    """
    X: (n, d) 连续特征;  y: (n,) 取值 0..C-1 的整数标签
    返回 (特征下标, 阈值, gain)；没有有效切分时返回 (None, None, 0.0)
    """
    n, d = X.shape
    total = np.bincount(y, minlength=n_classes)   # 父节点的类别计数
    parent = impurity(total, n, criterion)        # 只需算一次

    best_gain, best_feat, best_thr = 0.0, None, None

    for j in range(d):
        # 1) 按特征 j 排序，标签跟着一起重排：O(n log n)
        order = np.argsort(X[:, j])
        xs, ys = X[order, j], y[order]

        # 2) 初始状态：左边为空，所有样本都在右边
        left = np.zeros(n_classes, dtype=int)
        right = total.copy()              # 必须 copy，否则会改坏 total

        # 3) 扫描切分点。i = 左边的样本数，左 = [0, i)，右 = [i, n)
        #    i 从 1 到 n-1，保证两边都非空
        for i in range(1, n):
            c = ys[i - 1]                 # 刚从右边移到左边的样本
            left[c] += 1                  # 计数更新只要 O(1)
            right[c] -= 1

            # 相同的特征值无法被阈值分开，跳过
            # 注意：必须先更新计数再 continue，否则计数会漏
            if xs[i] == xs[i - 1]:
                continue

            # 叶子样本数太少，跳过
            if i < min_samples_leaf or n - i < min_samples_leaf:
                continue

            # 4) 子节点不纯度要按样本数加权
            child = (i / n) * impurity(left, i, criterion) \
                  + ((n - i) / n) * impurity(right, n - i, criterion)
            gain = parent - child         # 用 entropy 时就是信息增益

            if gain > best_gain + 1e-12:  # 容差用来防浮点误差
                best_gain = gain
                best_feat = j
                best_thr = (xs[i - 1] + xs[i]) / 2   # 取相邻两值的中点

    return best_feat, best_thr, best_gain
```
