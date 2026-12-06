---
domain: ML Coding
tags: [pytorch]
---

# PyTorch for ML Coding Interviews

## What is the difference between `view`, `reshape`, `transpose`/`permute` and `contiguous`? {#pytorch-view-vs-reshape}
<!-- difficulty: easy -->

### Answer
A tensor is a storage buffer plus **shape** and **strides**.

- **`view(*shape)`**: returns a view that shares memory, with no copy. It requires strides compatible with the new shape and raises an error on many non-contiguous tensors.
- **`reshape(*shape)`**: like `view` when possible; otherwise it **copies**. It is safe but sometimes silently allocates.
- **`transpose(a, b)` / `permute(...)`**: only swap strides, still no copy, but the result is usually **non-contiguous**.
- **`contiguous()`**: copies into row-major layout if needed.

```python
x = torch.randn(2, 3, 4)
y = x.transpose(1, 2)        # (2, 4, 3), non-contiguous view
y.view(2, 12)                # RuntimeError
y.contiguous().view(2, 12)   # OK (copy)
y.reshape(2, 12)             # OK (copies internally)
```

Related:
- `unsqueeze`/`squeeze` add or remove size-1 dims.
- `expand` broadcasts without copying memory; `repeat` copies.
- `flatten(start_dim=1)` is common before a linear layer.

## Explain PyTorch broadcasting rules and a classic bug they cause. {#pytorch-broadcasting}
<!-- difficulty: easy -->

### Answer
Shapes are compared from the **trailing** dimension backward. Two dims are compatible if they are equal, one of them is 1, or one is missing. The size-1 or missing dims are virtually expanded.

```python
(B, T, D) + (D,)       -> (B, T, D)   # add a bias
(B, 1, T) * (B, T, 1)  -> (B, T, T)
(N, 1) - (1, M)        -> (N, M)      # pairwise differences
```

**Classic bug:** a prediction of shape `(N, 1)` with a target of shape `(N,)`.

```python
pred = model(x)                    # (N, 1)
loss = ((pred - y) ** 2).mean()    # (N,1) - (N,) -> (N, N)!
```

The loss is computed over all $N^2$ pairs. Training "runs" but learns garbage. Fix it with `pred.squeeze(-1)` or `y.unsqueeze(-1)`, and **assert shapes** in interviews.

## How does autograd work? Why do we call `zero_grad()`? {#pytorch-autograd-basics}
<!-- difficulty: easy -->

### Answer
- **Dynamic graph.** Operations on tensors with `requires_grad=True` record a graph as the code runs.
- **`loss.backward()`** traverses the graph in reverse (reverse-mode autodiff) and **accumulates** gradients into `.grad` of **leaf** tensors (parameters).
- **Graph freed.** The graph is freed after `backward()` unless `retain_graph=True`.
- **Accumulation.** Gradients **add up** across `backward()` calls. Hence `optimizer.zero_grad()` each step (default `set_to_none=True`). This accumulation is also what makes gradient accumulation possible.
- **Non-scalar outputs.** `backward()` on a non-scalar needs a `gradient=` argument (a vector–Jacobian product).

```python
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2 + 2 * x
y.backward()
x.grad            # tensor(8.) = 2x + 2

# functional form, no .grad side effects
g, = torch.autograd.grad(y_new, x, create_graph=True)  # create_graph for higher-order grads
```

**In-place ops** (`x += 1`, `relu_`) on tensors needed for backward raise "modified by an inplace operation" errors.

## Write a standard PyTorch training and evaluation loop. {#pytorch-training-loop}
<!-- difficulty: easy -->

### Answer
```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Model().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(num_epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # optional
        opt.step()
        # scheduler.step()  # if per-step schedule

    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=-1)
            correct += (pred == y).sum().item()
            total += y.numel()
    print(f"epoch {epoch}: val acc {correct / total:.3f}")
```

Order to remember: **forward → loss → zero_grad → backward → (clip) → step**.

## What do `model.train()` / `model.eval()` do, and how do they differ from `torch.no_grad()` / `torch.inference_mode()`? {#pytorch-train-eval-no-grad}
<!-- difficulty: easy -->

### Answer
They control **different things**:

- **`model.train()` / `model.eval()`** set the `training` flag on every submodule. Only layers that behave differently use it:
  - **Dropout:** active vs identity.
  - **BatchNorm:** batch statistics and updating running stats vs using running stats.

  The flag does **not** turn off gradient tracking.
- **`torch.no_grad()`** turns off graph recording, which saves memory and compute. Use it for evaluation and for manual parameter updates.
- **`torch.inference_mode()`** is a stricter, faster `no_grad`. Tensors created inside can never be used in autograd later.

For evaluation you need **both**: `model.eval()` plus `no_grad`/`inference_mode`. Remember to switch back to `model.train()`.

## What's the difference between `.detach()`, `.item()`, and `torch.no_grad()`? What's the memory-leak bug with logging the loss? {#pytorch-detach-item}
<!-- difficulty: easy -->

### Answer
- **`t.detach()`:** a new tensor sharing the same storage, cut from the graph (`requires_grad=False`). Use it for targets computed from the model, stop-gradient, or before `.numpy()`.
- **`t.item()`:** a Python number from a one-element tensor. It forces a GPU→CPU sync.
- **`torch.no_grad()`:** a context in which no graph is recorded at all.

**Bug:**

```python
total_loss += loss          # keeps every iteration's graph alive -> memory grows
total_loss += loss.item()   # correct
```

Converting to NumPy: `t.detach().cpu().numpy()`.

## How do parameters get registered in an `nn.Module`? When do you need `nn.ModuleList` and `register_buffer`? {#pytorch-module-registration}
<!-- difficulty: easy -->

### Answer
Assigning an `nn.Parameter` or an `nn.Module` as an attribute in `__init__` registers it. It then appears in `parameters()` and `state_dict()`, and moves with `.to(device)`.

```python
class Net(nn.Module):
    def __init__(self, dims):
        super().__init__()                         # required first
        self.layers = nn.ModuleList(               # a plain list would NOT register
            nn.Linear(a, b) for a, b in zip(dims, dims[1:])
        )
        self.scale = nn.Parameter(torch.ones(1))   # trainable
        self.register_buffer("mask", torch.tril(torch.ones(8, 8)))  # not trainable, but saved and moved

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x) * self.scale
```

Pitfalls:
- **Plain Python containers are invisible.** Layers kept in a `list`/`dict` aren't trained or moved to the GPU. Use `nn.ModuleList`/`nn.ModuleDict`/`nn.Sequential`.
- **Plain tensor attributes don't move.** A constant tensor stored as an attribute won't follow `.to(device)`. Use `register_buffer`, or `persistent=False` to keep it out of the `state_dict`.
- **Call `model(x)`, not `model.forward(x)`.** `model(x)` runs hooks.

## Write a custom `Dataset` and a `DataLoader` that pads variable-length sequences. {#pytorch-dataset-dataloader}
<!-- difficulty: easy -->

### Answer
```python
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

class TextDataset(Dataset):
    def __init__(self, token_lists, labels):
        self.x, self.y = token_lists, labels
    def __len__(self):
        return len(self.x)
    def __getitem__(self, i):
        return torch.tensor(self.x[i], dtype=torch.long), self.y[i]

def collate(batch, pad_id=0):
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    padded = pad_sequence(seqs, batch_first=True, padding_value=pad_id)  # (B, T_max)
    mask = padded != pad_id                                               # (B, T_max)
    return padded, mask, lengths, torch.tensor(labels)

loader = DataLoader(ds, batch_size=32, shuffle=True, collate_fn=collate,
                    num_workers=4, pin_memory=True, drop_last=True)
```

Key `DataLoader` arguments:
- **`shuffle=True`** for training only.
- **`num_workers`** for parallel loading.
- **`pin_memory=True`** speeds host→GPU copies; pair it with `.to(device, non_blocking=True)`.
- **`drop_last=True`** avoids a tiny last batch, which matters for BatchNorm.

## What input shapes and dtypes do `CrossEntropyLoss`, `NLLLoss`, `BCEWithLogitsLoss` and `MSELoss` expect? {#pytorch-loss-functions}
<!-- difficulty: easy -->

### Answer
| Loss | Input | Target |
|---|---|---|
| `CrossEntropyLoss` | **raw logits** `(N, C)` or `(N, C, d1, …)` | class ids `(N)` / `(N, d1, …)` **long**, or class probabilities `(N, C)` float |
| `NLLLoss` | **log-probabilities** (`log_softmax` output) | class ids, long |
| `BCEWithLogitsLoss` | raw logits, any shape | **float** 0/1 (or soft labels), same shape |
| `MSELoss` | any shape | float, **same shape** |

Notes:
- **`CrossEntropyLoss` = `log_softmax` + `NLLLoss`.** Don't apply softmax first: it's double softmax, and training goes badly with no error.
- **Use the `WithLogits` variant.** `BCEWithLogitsLoss` uses the log-sum-exp trick and is more stable than `sigmoid` + `BCELoss`.
- **Sequences:** for logits `(B, T, V)`, either `loss_fn(logits.view(-1, V), y.view(-1))` or `loss_fn(logits.transpose(1, 2), y)`.
- **Useful arguments:** `ignore_index=-100` (padding), `label_smoothing=0.1`, `weight=` (class weights), `pos_weight=` (BCE imbalance), `reduction="none"` for per-example losses.

## How do you select elements by index: `gather`, advanced indexing, `masked_fill`, `scatter`, `topk`? {#pytorch-indexing-gather}
<!-- difficulty: medium -->

### Answer
```python
logp = logits.log_softmax(-1)                   # (N, C)

# log-prob of the target class for each row
picked = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)   # (N,)
picked = logp[torch.arange(len(y)), y]                  # same, via advanced indexing

# per-token log-probs for LM: logp (B, T, V), ids (B, T)
tok_logp = logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)  # (B, T)

scores = scores.masked_fill(~mask, float("-inf"))   # mask out positions
x = torch.where(cond, a, b)                          # elementwise select

one_hot = torch.zeros(N, C).scatter_(1, y.unsqueeze(1), 1.0)  # or F.one_hot(y, C)
vals, idx = scores.topk(k, dim=-1)
sums = torch.zeros(K, D).index_add_(0, cluster_ids, x)       # segment sum
counts = torch.bincount(cluster_ids, minlength=K)
```

Rule for `gather`: `index` has the same number of dims as the input, and `out[i][j] = input[i][index[i][j]]` along `dim`.

## Use `torch.einsum` for common tensor operations. {#pytorch-einsum}
<!-- difficulty: medium -->

### Answer
Indices that appear in the inputs but not in the output are **summed**.

```python
torch.einsum("ij,jk->ik", A, B)               # matmul
torch.einsum("bij,bjk->bik", A, B)            # batched matmul (== A @ B)
torch.einsum("bhqd,bhkd->bhqk", q, k)         # attention scores
torch.einsum("bhqk,bhkd->bhqd", attn, v)      # weighted sum of values
torch.einsum("i,j->ij", u, v)                 # outer product
torch.einsum("ij,ij->i", a, b)                # row-wise dot product
torch.einsum("ii->", A)                       # trace
torch.einsum("ij->ji", A)                     # transpose
```

It makes intent explicit. In an interview, `@` with `transpose(-2, -1)` is equally fine.


## How do you use mixed precision (AMP) in PyTorch? When do you need a `GradScaler`? {#pytorch-amp}
<!-- difficulty: medium -->

### Answer
```python
scaler = torch.amp.GradScaler("cuda")           # only needed for float16

for x, y in loader:
    opt.zero_grad()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        loss = loss_fn(model(x), y)             # matmuls in fp16; softmax and reductions in fp32
    scaler.scale(loss).backward()               # scale up to avoid fp16 gradient underflow
    scaler.unscale_(opt)                        # unscale before clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)                            # skips the step if grads contain inf/NaN
    scaler.update()
```

- **bfloat16** has the same exponent range as fp32, so **no scaler** is needed. Just use `torch.autocast("cuda", dtype=torch.bfloat16)` and a normal `backward`/`step`. It's the default choice on A100/H100.
- **Weights stay in fp32** (master weights). Only the operations inside autocast run in low precision.
- **Benefits:** about 2× less activation memory and Tensor Core speed.

## How do you save and load checkpoints correctly? {#pytorch-checkpointing}
<!-- difficulty: easy -->

### Answer
Save **`state_dict`s**, not pickled whole models:

```python
torch.save({
    "model": model.state_dict(),
    "optimizer": opt.state_dict(),          # Adam moments: needed to resume properly
    "scheduler": sched.state_dict(),
    "scaler": scaler.state_dict(),
    "epoch": epoch,
    "step": step,
}, "ckpt.pt")

ckpt = torch.load("ckpt.pt", map_location="cpu")   # weights_only=True is the default in recent PyTorch
model.load_state_dict(ckpt["model"])
opt.load_state_dict(ckpt["optimizer"])
```

Gotchas:
- **Wrapper prefixes in keys.** DDP adds `module.` and `torch.compile` adds `_orig_mod.`. Save `model.module.state_dict()`, or strip the prefix.
- **Loading onto another device.** Use `map_location` to load GPU checkpoints on CPU.
- **`load_state_dict(strict=False)`** reports missing and unexpected keys, which is useful for partial loading or fine-tuning heads.
- **Distributed training:** save only on rank 0.

## How do you handle devices correctly, and what are common device bugs? {#pytorch-devices}
<!-- difficulty: easy -->

### Answer
```python
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
model.to(device)                       # Modules: in place
x = x.to(device, non_blocking=True)    # Tensors: returns a NEW tensor, so you must reassign
mask = torch.ones(T, T, device=x.device)   # create new tensors on the input's device
```

Common bugs:
- **Not reassigning.** `x.to(device)` without `x =` leaves `x` where it was.
- **Mixed devices.** Tensors created inside `forward` without `device=` end up on the CPU and raise "expected all tensors on the same device". Use buffers or `device=x.device`.
- **Hidden syncs.** `.item()`, `.cpu()` or `print(tensor)` in the hot loop force a GPU sync and slow training.
- **Optimizer order.** Build the optimizer after `model.to(device)`. This is the convention, and it's required for some wrappers such as FSDP.

## How does DistributedDataParallel (DDP) work, and how do you set it up? {#pytorch-ddp}
<!-- tags: distributed | difficulty: hard -->

### Answer
**How it works:**
- **One process per GPU,** each with a full model replica and a different data shard.
- **Gradients are synchronized during backward.** They're bucketed and all-reduced, overlapping with computation, so all replicas take identical optimizer steps.

```python
# launch: torchrun --nproc_per_node=8 train.py
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

dist.init_process_group("nccl")
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)

model = DDP(Model().cuda(rank), device_ids=[rank])
sampler = DistributedSampler(dataset, shuffle=True)
loader = DataLoader(dataset, batch_size=per_gpu_bs, sampler=sampler)   # no shuffle= with a sampler

for epoch in range(E):
    sampler.set_epoch(epoch)          # otherwise every epoch has the same shuffle
    for x, y in loader:
        ...                           # normal training step
if dist.get_rank() == 0:
    torch.save(model.module.state_dict(), "ckpt.pt")
dist.destroy_process_group()
```

- **Effective batch** = per-GPU batch × world size, so scale the LR accordingly.
- **Prefer DDP over `DataParallel`.** DDP avoids the GIL and the GPU-0 bottleneck.
- **FSDP/ZeRO** also shard parameters, gradients and optimizer state for models too big for one GPU.

## Your model's loss isn't decreasing. How do you debug a PyTorch training loop? {#pytorch-debug-training}
<!-- difficulty: easy -->

### Answer
**Sanity checks:**
1. **Loss at init.** It should be about $\ln C$ for $C$-class cross-entropy. If it's far off, suspect the init, the labels or the loss.
2. **Overfit one small batch.** Loss should go to about 0. If it can't, the bug is in the model, loss or optimizer wiring, not the data size.
3. **Shapes.** Assert them everywhere: broadcasting bugs (`(N,1)` vs `(N,)`), wrong `view` after `transpose`, wrong axis for softmax or loss.
4. **Gradients.** Check each parameter's `p.grad` for `None` (not connected or not registered) or all zeros (dead ReLU, a stray `detach()`, `no_grad`). Log the gradient norm.
5. **Data.** Visualize a batch and check that labels align with inputs and the normalization is right. Check for shuffling bugs and leakage.

**Common culprits:**
- Forgot `zero_grad()`.
- Softmax before `CrossEntropyLoss`.
- Forgot `model.train()` after evaluation.
- Learning rate too high or too low (sweep it).
- Layers in a plain Python list, so they aren't trained.
- Wrong label dtype or range.
- Missing target shift for language models.

**NaNs:**
- Lower the LR.
- Add gradient clipping.
- Look for `log(0)` or division by zero; use `log_softmax` and `eps`.
- In fp16, use a `GradScaler` or switch to bf16.
- Use `torch.autograd.set_detect_anomaly(True)` to locate the NaN-producing op.

## What's the difference between nn.Paramter and nn.Linear {#what-s-the-difference-between-nn-paramter-and-nn-linear}
<!-- difficulty: easy -->

### Answer
| **对比维度** | **nn.Parameter** | **nn.Linear** |
| --- | --- | --- |
| 本质身份 | torch.Tensor 的子类（底层数据容器） | nn.Module 的子类（高层网络算子模块） |
| 包含内容 | 仅包含一个权重张量本身（如形状为 (d_in, d_out)） | 内部包含 self.weight（本身就是一个 nn.Parameter）和可选的 self.bias（也是 nn.Parameter） |
| 前向计算逻辑 | 无计算逻辑，必须手动写 x @ W 或 torch.matmul(x, W) | 自带前向传播（forward），直接调用 linear(x) 即可执行 xW^T + b |
| 参数初始化 | 不会自动初始化，必须手动包裹随机张量（如 nn.Parameter(torch.randn(...))），容易因方差不当导致梯度爆炸/消失 | 自带科学初始化（默认使用 Kaiming Uniform 初始化），保证前向/反向传播方差稳定 |
| 适用场景 | 标量缩放因子、可学习位置编码（Learned PE）、偏置项、自定义非标准矩阵运算 | 标准的线性投影、全连接层、Transformer 中的 Q, K, V, O 投影及 FFN 层 |