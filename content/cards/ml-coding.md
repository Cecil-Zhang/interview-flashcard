---
domain: ML Coding
tags: [ml-code]
---

# ML Coding

## Implement a numerically stable softmax and log-softmax. {#pytorch-stable-softmax}
<!-- tags: must-know | difficulty: easy -->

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
<!-- tags: must-know | difficulty: medium -->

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
<!-- tags: must-know | difficulty: easy -->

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
<!-- tags: must-know | difficulty: medium -->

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
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.d_k = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, causal=False, pad_mask=None):
        # x (B, T, D); pad_mask (B, T) bool, True = real token
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.h, self.d_k).transpose(1, 2) for t in (q, k, v))  # (B, h, T, d_k)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)                        # (B, h, T, T)
        if causal:
            keep = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
            scores = scores.masked_fill(~keep, float("-inf"))
        if pad_mask is not None:
            scores = scores.masked_fill(~pad_mask[:, None, None, :], float("-inf"))   # mask keys

        attn = self.drop(scores.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)                   # merge heads
        return self.proj(out)
```

Talking points:
- **Why $\sqrt{d_k}$:** it keeps the logit variance near 1, so the softmax doesn't saturate.
- **Cost:** $O(T^2 d)$ time and $O(T^2)$ memory for the scores.
- **Fully masked rows give NaN.** A row whose positions are all masked has softmax(all `-inf`) = NaN.
- **In production:** `F.scaled_dot_product_attention(q, k, v, attn_mask=..., is_causal=True)` uses FlashAttention kernels.

## Implement a pre-norm transformer decoder block and a tiny GPT. {#pytorch-transformer-block}
<!-- tags: transformer | difficulty: hard -->

### Answer
```python
class Block(nn.Module):
    def __init__(self, d, h, dropout=0.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MultiHeadAttention(d, h, dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x), causal=True)   # pre-norm residual
        x = x + self.mlp(self.ln2(x))
        return x

class TinyGPT(nn.Module):
    def __init__(self, vocab, d=256, h=4, n_layers=4, max_len=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)                # learned absolute positions
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight                 # weight tying

    def forward(self, ids, targets=None):                  # ids (B, T)
        T = ids.shape[1]
        x = self.tok(ids) + self.pos(torch.arange(T, device=ids.device))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))                   # (B, T, V)
        loss = None
        if targets is not None:                            # targets = ids shifted left by 1
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
```

**Pre-norm** (normalizing before each sublayer) gives a clean residual path and trains more stably than the original post-norm.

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

## Implement k-means in PyTorch, vectorized. {#pytorch-kmeans}
<!-- tags: must-know, ml-basics | difficulty: medium -->

### Answer
```python
def kmeans(x, k, iters=100, tol=1e-6):
    # x (N, D) float
    N = x.shape[0]
    c = x[torch.randperm(N)[:k]].clone()                 # init: random points (k-means++ is better)
    for _ in range(iters):
        assign = torch.cdist(x, c).argmin(dim=1)         # (N,) nearest centroid
        counts = torch.bincount(assign, minlength=k)     # (k,)
        sums = torch.zeros_like(c).index_add_(0, assign, x)
        new_c = sums / counts.clamp(min=1).unsqueeze(1)
        new_c[counts == 0] = c[counts == 0]              # keep empty clusters where they were
        if (new_c - c).norm() < tol:
            c = new_c
            break
        c = new_c
    return c, assign
```

Without `cdist`, the squared distance is $\|x\|^2 - 2x c^\top + \|c\|^2$:

`(x**2).sum(1, keepdim=True) - 2 * x @ c.T + (c**2).sum(1)`

Complexity is $O(N k D)$ per iteration. The objective (inertia) never increases, but k-means only converges to a local optimum, so run several restarts.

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
<!-- tags: must-know | difficulty: medium -->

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
