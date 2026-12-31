---
domain: ML System Design
tags: [ml-system-design]
---

# ML System Design

## What framework should you follow in an ML system design interview? {#ml-system-design-framework}
<!-- tags: must-know | difficulty: medium -->

### Answer
1. **Clarify requirements:** the business goal, users, scale (QPS, items, users), latency budget, and constraints such as privacy or fairness.
2. **Frame it as an ML problem:** the prediction target, the type of task (classification, ranking, regression), and the input and output. State the offline metrics (AUC, NDCG, recall@k) and online metrics (CTR, watch time, revenue, retention).
3. **Data:** sources, how labels are obtained (explicit, implicit, human), sampling, class imbalance, and how to avoid leakage.
4. **Features:** user, item, context and cross features; embeddings; and the feature store, both offline and online.
5. **Model:** start with a simple baseline, then iterate. For large corpora use a multi-stage architecture (retrieval, then ranking, then re-ranking). Choose the loss function.
6. **Training:** the train/validation/test splits (time-based), how often to retrain, and distributed training if needed.
7. **Serving:** batch or online inference, the latency breakdown, caching, approximate nearest neighbor (ANN) indexes, and model compression.
8. **Evaluation and iteration:** A/B testing, monitoring (drift, data quality), feedback loops, and failure modes.

Spend most of the time on the parts that are specific to the problem, and state the tradeoffs explicitly.

## Design a recommendation system, for example a video feed. {#design-recommendation-system}
<!-- tags: recommendation-systems | difficulty: hard -->

### Answer
**Goal:** maximize long-term engagement (e.g. watch time or retention), not just clicks, which reward clickbait.

**Multi-stage funnel** (millions of items, roughly 100 ms latency budget):
1. **Candidate generation (retrieval):** reduce millions of items to about 1,000. Combine several sources: a two-tower embedding model with ANN search, collaborative filtering, trending and fresh items, and subscriptions. Each source is cheap and favors recall.
2. **Ranking:** reduce about 1,000 to 100 with a heavy model, such as gradient-boosted trees or a deep network like DCN or DLRM, using rich user, item, context and cross features. It typically predicts several objectives (click, watch time, like, skip) with multi-task learning and combines them into one score.
3. **Re-ranking and business logic:** diversity, freshness, removing items already seen, policy filters, and limits per creator.

**Data and labels:** impressions joined with engagement logs. Use implicit feedback with care: watch time is weighted, and so are negatives such as skips.

**Metrics:** offline, recall@k for retrieval and AUC or NDCG for ranking; online, A/B tests on watch time, retention and diversity.

**Key issues:** cold start for new users and items, position bias, feedback loops that create filter bubbles, and freshness (near-real-time features and frequent retraining).

## How does a two-tower model work for candidate retrieval? {#two-tower-retrieval}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
Two separate networks map a **query (user and context)** and an **item** into the same embedding space. The score is their dot product or cosine similarity:

$$
s(u, i) = f_\theta(u)^\top g_\phi(i)
$$

**Training:** on positive pairs (clicks, watches), usually with **in-batch negatives** and a sampled softmax or contrastive loss. Correct for popularity, because popular items appear as negatives more often (logQ correction).

**Serving:** item embeddings are precomputed offline and indexed in an ANN structure (FAISS, ScaNN, HNSW). At request time, compute only the user embedding and run a top-k search: sub-linear in the catalog size.

**Tradeoff:** the towers can't interact until the final dot product, so cross features between user and item are impossible. That is exactly why retrieval is followed by a heavier ranking model.

## What are user–item cross features in a recommender? Why can't a two-tower model use them, and where do they go instead? {#user-item-cross-features}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**Cross features** depend on a specific *(user, item)* pair, not on either side alone. They are often the strongest signals in ranking:
- **Affinity counts:** the user's CTR or watch time on this item's category, creator or brand over the last 7/30 days.
- **Direct history:** has the user already seen, clicked or bought this item? How long since they last interacted with this creator?
- **Context match:** user–item geographic distance; item price vs the user's usual price range; item language vs the user's language.
- **Similarity:** cosine similarity between the item and the user's recent items, or text match between query and item.

**Why a two-tower model can't use them.** The score must factorize:

$$
s(u, i) = f_\theta(u)^\top g_\phi(i)
$$

- **Item embeddings are computed offline** with no knowledge of the user, then indexed for ANN. A feature like "user's CTR on this creator" is unknown to the item tower, which has no user, and to the user tower, which has no item.
- **Putting it in would break retrieval.** It would make the score a general function $h(u, i)$, which means running the model on every item in the catalog per request. That's $O(N)$ full forward passes instead of a sub-linear ANN lookup.
- **All user–item interaction is squeezed into one dot product at the end** ("late interaction"). This makes two-tower models good at recall but weaker at fine-grained precision.

**Where they go: the ranking stage.** It scores only hundreds to thousands of candidates, so a full $h(u, i, \text{context})$ is affordable.
- **Explicit crosses:** hand-built features, or hashed ID crosses (`user_country × item_category`), fed to logistic regression, GBDTs, or the *wide* part of Wide&Deep.
- **Learned crosses:**
  - **FM:** $\sum_{j<k} \langle v_j, v_k \rangle x_j x_k$, i.e. pairwise interactions through embeddings, which generalize to pairs never seen together.
  - **DeepFM.**
  - **DCN-v2:** $x_{l+1} = x_0 \odot (W x_l + b) + x_l$, which gives explicit higher-order crosses.
  - **Interaction layers** such as DLRM's or AutoInt's.
- **Target attention (DIN, DIEN):** the candidate item attends over the user's behavior sequence, $\text{interest} = \sum_j a(e_j, e_{\text{item}})\, e_j$, so the user representation depends on the item. This is a learned cross and impossible in two towers.

**Bringing some cross signal into retrieval anyway:**
- **Enrich each tower** with features that need only its own side: user history aggregates (top categories, recent item IDs) in the user tower; item popularity and CTR in the item tower.
- **Multiple user vectors** (MIND, multi-interest) or multi-vector late interaction (ColBERT-style MaxSim). Several dot products instead of one, and still ANN-friendly.
- **Distillation:** train the two-tower model to mimic the ranker's scores, so it absorbs some cross knowledge.
- **A pre-ranking stage** (a lightweight cross model, e.g. COLD) between retrieval and ranking, so tens of thousands of candidates get some interaction signal cheaply.

**Engineering concerns:**
- **Serving cost:** cross features are looked up at request time per candidate, keyed by (user, creator), (user, category) and so on. Cost scales with the number of candidates, so cache and batch lookups.
- **Cardinality:** use hashing and frequency thresholds.
- **Training–serving consistency:** compute counts **point-in-time** in training. Otherwise the feature leaks the label, e.g. "user clicked this item" counted after the impression.
- **Cold start:** new pairs have no history, so back off to coarser crosses (user × category instead of user × item) or to the item's prior.

## How do you handle high-cardinality categorical features such as user IDs, item IDs, zip codes or URLs? {#high-cardinality-categorical}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**Why it's hard**
- **Size:** one-hot vectors have millions to billions of dimensions. Even a dense embedding table is huge: 1B IDs × 64 dims × 4 bytes = 256 GB.
- **Long tail:** most values are rare, so their parameters barely train and overfit.
- **Open vocabulary:** new values keep appearing at serving time, such as new items, new users or new URLs.

**Techniques**
- **Frequency threshold + OOV bucket:**
  - Keep values seen at least $k$ times (or the top-$K$), and map the rest to a shared "other/unknown" value.
  - Simple, but every tail value gets the same representation.
- **Hashing trick:** map each value to `hash(value) mod B`, with a fixed number of buckets $B$.
  - No vocabulary to maintain, fixed memory, and unseen values are handled automatically.
  - The cost is collisions. With $n$ values, a given value shares a bucket with some other value with probability $\approx 1 - e^{-n/B}$, about 63% when $B = n$.
  - Collisions mostly hurt rare values, because frequent values dominate their bucket's gradient.
  - To reduce them, combine 2–3 hash functions per value (*hash embeddings*), or give frequent values their own rows and hash only the tail.
- **Learned embeddings** (deep models): a dense $d \ll V$ vector per value.
  - Rules of thumb for size: $d \approx V^{1/4}$, or fast.ai's $\min(600,\ 1.6\,V^{0.56})$.
  - *Mixed-dimension* embeddings give frequent values more dimensions than rare ones.
- **Compressing the table:**
  - **QR trick:** split index $i$ into its quotient and remainder by $m$, $q = \lfloor i/m \rfloor$ and $r = i \bmod m$. Combine rows from two small tables: $e_i = E_Q[q] \odot E_R[r]$. Every ID gets a unique combination, with no collisions, using about $V/m + m$ rows instead of $V$.
  - Also: tensor-train decomposition (TT-Rec), fp16/int8 quantization, and pruning rows that are never used.
- **Encodings for tree and linear models:**
  - **Target encoding:** a smoothed mean of the label per value. Compute it out-of-fold, or with CatBoost's ordered statistics, to avoid leaking the label.
  - **Count / frequency encoding:** how often the value appears.
  - **Hashed one-hot plus crosses:** for linear models.
- **Use the hierarchy:** zip → city → state, URL → domain, item → category/brand. Feed in the coarse levels too, so rare values back off to well-trained parents.
- **Replace IDs with content:** represent items by text, image or attribute features. These generalize to new and rare items (see `#embedding-cold-start`).

**At industrial scale** (TorchRec, Monolith)
- Shard embedding tables across GPUs or parameter servers.
- Use sparse optimizers, which update only the rows touched in a batch.
- Admit a new ID only after it has been seen $k$ times, and evict IDs that haven't been seen for a while.

**How to choose:**
- **Tree models:** target or count encoding.
- **Linear models:** hashing plus feature crosses.
- **Deep models:** embeddings, with thresholds or hashing to bound memory, plus hierarchy and content features for the tail.

## What categories of features do you use in an ML system design, for example a recommender, ads or search system? {#mlsd-feature-categories}
<!-- tags: recommendation-systems, must-know | difficulty: easy -->

### Answer
| Category | Examples | Used in |
|---|---|---|
| **User profile** | user ID, age bucket, gender, country, language, device, account age, membership | user tower, ranker |
| **User behavior (sequence)** | last $N$ clicked/watched/bought items, search queries, with timestamps and actions | user tower, ranker (attention) |
| **Item / content** | item ID, category, brand, creator, price, duration, text and image embeddings, upload age | item tower, ranker; key for cold start |
| **Statistics (counters)** | item CTR, views, like rate over 1h/1d/7d; user's activity level and average CTR | both sides, ranker |
| **User–item cross** | user's CTR on this category/creator, has seen this item, distance, price vs usual price | **ranker only** (see `#user-item-cross-features`) |
| **Context** | time of day, day of week, device, network, location, page/surface, query | ranker; user tower |
| **Bias / position** | display position, surface, UI layout | training only; set to a default at serving |
| **Search / query** (search) | query text embedding, query–item text match (BM25), query category | ranker |

**Also classify by freshness**, because it decides the pipeline:
- **Static or batch** (daily): profile, item attributes, long-window counters.
- **Near-real-time** (minutes, streaming): short-window counters, trending.
- **Real-time** (request time): context, the current session's actions.

In an interview, name a few strong examples per category and say which stage uses them, rather than listing everything.

## Give a cheat sheet of feature processing by feature type. {#feature-processing-cheat-sheet}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
| Feature type | Processing |
|---|---|
| **Numeric, roughly normal** | standardize $x' = (x - \mu)/\sigma$ (deep and linear models); nothing for trees |
| **Numeric, heavy-tailed** (counts, price, watch time) | $\log(1 + x)$, clip at percentiles, or quantile bucketing → embedding (see `#numerical-feature-processing`) |
| **Ratios / rates** (CTR) | smoothing with a prior, time windows, decay (see `#counter-feature-smoothing`) |
| **Categorical, low cardinality** (device, country) | one-hot, or a small embedding |
| **Categorical, high cardinality** (IDs, URLs) | embeddings with frequency thresholds or hashing; target/count encoding for trees (see `#high-cardinality-categorical`) |
| **Multi-valued** (tags, interest list) | multi-hot, or embed each value and **pool** (mean, sum, attention) into a fixed size |
| **Sequences** (behavior history) | truncate to the last $N$, embed, then pool / attention / Transformer (see `#user-behavior-sequence-features`) |
| **Text, images** | pretrained encoders → dense embeddings, precomputed offline (see `#content-embedding-features`) |
| **Time** | cyclical sin/cos encoding, recency $\Delta t$ bucketed (see `#context-time-geo-features`) |
| **Location** | geohash or grid cells as categoricals, distance as numeric |
| **Crosses** | hashed explicit crosses for linear models; learned crosses (FM, DCN) for deep models |
| **Missing values** | impute (median, default) **plus a missing indicator**; trees can route missing values natively |

**Always:** fit any statistics (mean, quantiles, vocabularies) on **training data only**, compute features **point-in-time**, and use the **same code** for training and serving to avoid skew.

## How do you process numerical features for different model types? {#numerical-feature-processing}
<!-- tags: must-know | difficulty: medium -->

### Answer
**Trees (GBDT):** split only on the order of values, so no scaling or log is needed; they handle missing values natively.

**Linear and neural models:** scale matters for gradients and regularization.
- **Standardization:** $x' = \dfrac{x - \mu}{\sigma}$
- **Min–max:** $x' = \dfrac{x - x_{\min}}{x_{\max} - x_{\min}}$, sensitive to outliers.
- **Heavy tails** (counts, prices, durations), the common case in recommendation:

$$
x' = \log(1 + x)
$$

- **Clipping / winsorizing:** cap at, say, the 1st and 99th percentiles, $x' = \min(\max(x, p_{1}), p_{99})$, so outliers don't dominate.
- **Quantile bucketing:** map $x$ to the index of its quantile bucket $b \in \{1, \dots, B\}$ and learn an **embedding** per bucket. Robust to outliers and scale, lets the model learn non-linear effects, and is very common in industrial deep CTR models. Bucket boundaries must be fixed from training data and reused at serving.
- **Missing values:** impute (median or 0) **and** add a binary indicator $\mathbb{1}[x \text{ missing}]$, because missingness itself is often informative.

**Pitfalls:** computing $\mu$, $\sigma$ or quantiles on the full dataset (leakage); different preprocessing in training and serving (skew); distribution drift that makes old bucket boundaries stale, so monitor and refresh them.

## How do you build statistical (counter) features such as item CTR, and how do you handle sparse counts? {#counter-feature-smoothing}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**What:** counts and rates aggregated by a key: item CTR, creator like rate, user's click rate on a category, query–item CTR. Often among the strongest ranking features.

**Multiple time windows:** 1 hour, 1 day, 7 days, 30 days. Short windows capture trends; long windows are stable.

**Smoothing for sparse counts:** an item with 1 click in 2 impressions shouldn't get CTR = 0.5. Use a Beta prior (Bayesian average):

$$
\widehat{\text{CTR}} = \frac{\text{clicks} + \alpha}{\text{impressions} + \alpha + \beta}
$$

where $\alpha / (\alpha + \beta)$ is the global (or category) mean CTR and $\alpha + \beta$ sets how many impressions the prior is worth. Equivalently, shrink toward a prior $\bar y$ with strength $m$:

$$
\hat y_c = \frac{n_c\,\bar y_c + m\,\bar y}{n_c + m}
$$

Also feed the **raw count** (log-transformed) so the model knows how reliable the rate is.

**Time decay** instead of hard windows:

$$
c(t) = \sum_i e^{-\lambda (t - t_i)}
$$

where $t_i$ are event times and $\lambda$ sets the half-life ($\ln 2 / \lambda$). This can be updated incrementally in a stream.

**Correctness:**
- **Point-in-time:** in training, use only events **before** the impression; otherwise the feature leaks the label.
- **Position bias:** raw CTR rewards items shown at top positions; consider position-debiased CTR (clicks over expected clicks given position).
- **Pipeline:** long windows in batch jobs, short windows in streaming (Flink/Kafka), served from a feature store.

## How do you represent a user's behavior sequence as features? {#user-behavior-sequence-features}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**Input:** the user's last $N$ actions, each with item ID, action type (click, like, buy), timestamp, and optionally dwell time and context.

**Processing:**
- **Truncate** to the last $N$ (e.g. 50–1,000), optionally separate sequences per action type (clicks, purchases, searches).
- **Embed** each item, sharing the item embedding table with the item side, and add action-type and **time-gap** embeddings ($\Delta t$ since the action, bucketized).
- **Aggregate** into a fixed-size vector:
  - **Pooling** (mean or sum, optionally weighted by recency): cheap; fits the user tower in retrieval.
  - **Target attention (DIN):** weight each history item by its relevance to the candidate, $\sum_j a(e_j, e_{\text{cand}})\, e_j$. Ranking only, because it needs the candidate.
  - **Sequence models:** GRU, or a Transformer (SASRec, BST) to capture order and evolving interests.
- **Very long histories** (thousands of items): first retrieve the history items relevant to the candidate (e.g. same category, or by embedding similarity, as in SIM), then attend over those.

**Engineering:** sequences must be point-in-time (no future actions); serving needs a low-latency store of recent actions, updated in real time so the current session counts; cost grows with $N$ × candidates for target attention.

## How does DIN (Deep Interest Network) model user interests, and what are its limits? {#din-target-attention}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**Problem with mean pooling** ($v_U = \frac{1}{N}\sum_j e_j$): all behaviors count equally, so a user with 10 game views and 1 food view looks like a game user even when scoring a food item.

**Target attention:** the user representation depends on the candidate $a$:

$$
v_U(a) = \sum_{j=1}^{N} w_j\, e_j, \qquad w_j = \mathrm{MLP}\big([\,e_j,\ e_a,\ e_j - e_a,\ e_j \odot e_a\,]\big)
$$

$v_U(a)$ is concatenated with other features and fed to the ranking DNN.

**No softmax:** the weights aren't normalized to sum to 1, to keep **interest intensity** (50 relevant behaviors should give a larger signal than 1).

**Other tricks from the paper:** mini-batch aware regularization (L2 only on IDs in the batch), the Dice activation, and **GAUC** (AUC per user, weighted) as a metric.

**Limits:**
- **Ranking only:** the user vector depends on the candidate, so it can't be precomputed for two-tower retrieval.
- **Cost** ∝ candidates × sequence length, so only the last tens to hundreds of behaviors are used.
- Ignores order (→ DIEN, BST).

## How do you model very long (lifelong) user behavior sequences? Explain SIM and the improvements after it. {#sim-long-sequence}
<!-- tags: recommendation-systems, must-know | difficulty: hard -->

### Answer
**Problem:** lifelong histories have $10^4$–$10^6$ behaviors with valuable long-term interests, but target attention over all of them per candidate is too slow.

**MIMN** (2019): compress the sequence into a memory updated incrementally in a separate service; loses information and is candidate-independent.

**SIM** (Alibaba, CIKM 2020): **search, then attend**.
1. **GSU (General Search Unit):** retrieve the top-$K$ (e.g. 100) behaviors relevant to the candidate.
   - **Hard search:** same **category** as the candidate; behaviors pre-indexed offline as user → category → behaviors, looked up online. Simple; used in production.
   - **Soft search:** nearest behaviors by embedding inner product (ANN-like); needs separately trained embeddings.
2. **ESU (Exact Search Unit):** multi-head target attention over the $K$ behaviors, with time-gap information. Cheap because $K$ is small.

GSU is like retrieval and ESU like ranking, over the user's own history. Almost all later methods keep this two-stage design.

**Problem with SIM: GSU and ESU disagree** about relevance (category or separate embeddings vs attention scores).
- **ETA** (Alibaba, 2021): SimHash (LSH) codes from the main model's embeddings; Hamming-distance retrieval, trainable end to end.
- **SDIM** (Meituan, 2022): aggregate behaviors whose hash codes match the candidate's; no explicit top-$K$.
- **TWIN** (Kuaishou, KDD 2023): GSU uses **the same attention** as ESU. To make it affordable, item-only features' projections are precomputed and cached, and user–item cross features are reduced to a bias term.
- **TWIN-V2** (Kuaishou, CIKM 2024): hierarchical clustering compresses million-scale histories; attend over clusters.

**Engineering:** a low-latency, real-time behavior store; point-in-time sequences in training; cache user-side computation.

## Summarize the evolution of user behavior sequence modeling, and which methods fit retrieval versus ranking. {#behavior-sequence-evolution}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
Three challenges drive it: **diverse** interests, **evolving** interests, and **very long** sequences.

| Stage | Method | Key idea |
|---|---|---|
| Baseline | mean pooling (YouTube DNN, 2016) | cheap, candidate-independent; treats all behaviors equally |
| Diversity | **DIN** (2018) | target attention: weights depend on the candidate |
| Evolution | **DIEN** (2019) | GRU with an auxiliary next-behavior loss; AUGRU gates updates by relevance to the candidate; sequential, so slow |
| | DSIN (2019) | split into sessions; attention within, evolution across |
| | **BST** (2019) | Transformer over the sequence with time/position; parallel |
| Long sequences | MIMN (2019) → **SIM** (2020) → ETA, SDIM → **TWIN** (2023), TWIN-V2 (2024) | memory → search-then-attend → consistent GSU/ESU, clustering |
| Generative | HSTU (2024) | sequence model end to end, unifying retrieval and ranking |

**Retrieval vs ranking:**
- **Retrieval** (no candidate available): mean or recency-weighted pooling in the user tower; sequential next-item models (SASRec, BERT4Rec); **multi-interest** user vectors (MIND, ComiRec), each searched with ANN.
- **Ranking:** target attention (DIN); SIM/TWIN for lifelong sequences.

**What goes in a sequence:** item ID, category, creator, action type, timestamp or time gap, dwell time; often separate sequences per action type (clicks, purchases, searches).

## How do you use text and image content as features? {#content-embedding-features}
<!-- tags: recommendation-systems | difficulty: easy -->

### Answer
- **Encoders:** text with a pretrained language model (BERT-style sentence embeddings), images with a vision model (CLIP, ViT), video with frame embeddings plus audio and title; multimodal models give aligned embeddings.
- **Precompute offline:** run the encoder once per item at upload time and store the embedding. Too expensive to run per request.
- **Frozen or fine-tuned:** start with frozen embeddings (optionally reduced by PCA or a small projection layer); fine-tune or train domain-specific encoders (e.g. contrastively on co-engagement) when you have enough data.
- **Simpler signals too:** category and tags from classifiers, keywords, OCR text, quality scores, language.
- **Why they matter:** they exist from the moment an item is created, so they solve **item cold start** and help rare items; they also power content-based retrieval and similarity.
- **Watch out for:** embedding version changes (re-embed the whole catalog and retrain models that consume them); storage for large catalogs (reduce dimensions, quantize).

## How do you encode time, context and location features? {#context-time-geo-features}
<!-- tags: recommendation-systems | difficulty: easy -->

### Answer
**Cyclical time:** hour of day and day of week wrap around (23:00 is close to 00:00). Encode with sine and cosine:

$$
x_{\sin} = \sin\!\left(\frac{2\pi h}{24}\right), \qquad x_{\cos} = \cos\!\left(\frac{2\pi h}{24}\right)
$$

(use 7 for day of week). Alternatively treat hour as a categorical and embed it.

**Recency:** time since an event, e.g. item age $\Delta t = t_{\text{now}} - t_{\text{upload}}$, or time since the user's last visit. Usually heavy-tailed: $\log(1 + \Delta t)$ or bucketize.

**Location:** geohash or grid cells (at several precisions) as categoricals; distance between user and item as a numeric feature; country, city, timezone.

**Device and surface:** device type, OS, app version, network type, page or surface (home feed vs search). Interact strongly with layout and position.

**Position (bias feature):** include the displayed position during training so the model can explain away position bias; at serving, set it to a **fixed default** (e.g. position 1) so items are ranked by relevance alone.

## How do you handle the cold-start problem? {#cold-start}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**New users:**
- Popular, trending or regional defaults; onboarding questions about interests.
- Context features: device, location, time of day, referral source.
- Explore quickly: bandit algorithms (ε-greedy, Thompson sampling) to learn preferences in a few interactions.

**New items:**
- Content-based features: text, image and audio embeddings, category, creator. 
  - The item tower can embed new items from these features without any interaction history.
  - Use these features to find similar items and average their embeddings
  - Use these features to estimate the embedding for item tower
  - Use these features to do k-means retrieval
- Retrieval by category/keyword/author/look-alike
- Designated retrieval pool
- Boost exploration: give a small, controlled share of impressions to fresh items, then decide based on early engagement.

The general principle: rely on **content and context** features until enough **collaborative** signal exists.

## What are the goals and metrics of item cold start on a UGC platform? {#item-cold-start-goals-metrics}
<!-- tags: recommendation-systems, must-know | difficulty: easy -->

### Answer
**Why new items need special treatment:** no interactions (no collaborative signal, untrained ID embedding), so recommendations are hard; and supporting new, low-exposure items motivates creators to keep posting.

**Three goals:**
1. **Accurate delivery:** show new items to the right users without hurting their experience.
2. **Encourage posting:** tilt traffic toward low-exposure new items.
3. **Discover high-potential items:** small initial traffic to test, then more traffic for winners.

**Metrics on three sides:**
- **Creator side:** posting penetration = daily posters / DAU; posts per DAU. Earlier first impressions and interactions raise creators' willingness to post.
- **User side:** CTR and engagement on new items, reported separately for high- and low-exposure items (exposure is very unequal: a high Gini coefficient); overall time spent, DAU, MAU.
- **Content side:** share of items that become hits (e.g. 1,000+ clicks in the first 30 days), which measures how well cold start finds good content.

**The core tension:** heavily boosting low-exposure items improves creator metrics but hurts overall consumption metrics. Creator-side gains (a bigger content pool) take a long time to show up in user metrics.

Outside UGC (new products, new ads, new listings), the focus shifts to estimating quality quickly and keeping new suppliers from starving.

## Which retrieval channels work for new items, and how do you adapt a two-tower model for them? {#item-cold-start-retrieval}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
New items have content (text, images, location) and tags, but **no interactions and no trained ID embedding**.

| Channel | Works? | Why |
|---|---|---|
| Item-based CF | no | needs users who interacted with the item |
| Two-tower | after changes | ID embedding not trained |
| Category / keyword | yes | uses content attributes only |
| Clustering (content embeddings) | yes | uses content only |
| Look-alike | yes | starts from a few early interactions |

**Adapting the two-tower model:**
- **Default embedding:** all new items share one ID embedding until the next training run.
- **Average of similar items:** initialize with the mean ID embedding of the top-$k$ most content-similar **high-exposure** items.
- **Meta-Embedding** (2019): a learned version of the above. A generator network maps content features to an initial ID embedding, trained to match mature items' learned embeddings.
- **DropoutNet** (2017): randomly drop the ID embedding during training, so the item tower learns to produce good vectors from content alone; new items then rely on content at serving time.
- **Content features in the item tower**, so the item vector is meaningful even with a poor ID embedding. Details of these embedding techniques: `#embedding-cold-start`.
- **Separate retrieval pools by age** (1 h, 6 h, 24 h, 30 days), each with its own ANN index, so new items aren't crowded out. They share one model, so training cost doesn't grow.

**Category / keyword retrieval:** index category (or keyword) → items **sorted by publish time**; at serving time, the user's interest categories → the newest $k$ items. Downsides: only works for the first few hours after posting, and personalization is weak.

**Also:** follow-based retrieval (followers see new posts first), and the creator's history as a prior. Freshness is critical, so embeddings, index writes and near-line features must update within minutes.

## How do cluster-based retrieval and look-alike retrieval recommend new items? {#cluster-and-lookalike-retrieval}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**Cluster retrieval** ("users like items similar to what they liked"):
- **Offline:** a multimodal content model (CNN for images + BERT for text + fully connected layers) maps items to vectors; k-means with cosine similarity gives about 1,000 clusters.
- **On publish:** embed the new item and add it to its nearest cluster's index: cluster → items sorted by time.
- **Online:** the user's last $n$ interacted items are seeds → nearest cluster for each → newest $m$ items per cluster (at most $mn$).
- **Training the content model** with triplets (anchor $a$, positive $b^+$, negative $b^-$):

$$
L = \max\big(0,\ \cos(a, b^-) + m - \cos(a, b^+)\big)
\quad\text{or}\quad
L = \log\big(1 + e^{\cos(a, b^-) - \cos(a, b^+)}\big)
$$

  - Positives: instead of costly human labels, pick pairs of **high-exposure** items in the same subcategory with high **item-CF similarity**. Old items' collaborative signal teaches the content model what "similar" means.
  - Negatives: random items with enough text and good quality (to avoid image–text mismatch).

**Look-alike retrieval** (from ads: expand from seed users to similar users):
- Users who clicked, liked or saved a new item are its **seed users**.
- The item's vector = the **average of its seed users' vectors**, updated **near-line** with every new interaction, and stored in a vector database.
- Online: ANN search with the user's vector finds "new items liked by people similar to you".
- It turns a handful of early interactions into a collaborative signal quickly.

## Why are ranking models biased against new items, and how do you correct it? {#new-item-ranking-bias}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**Sources of bias:**
- Missing or noisy inputs: default/random ID embeddings and empty count features (CTR, like rate). In training data, rows with empty counts often perform poorly, so the model tends to **underestimate** new items.
- **Selection bias in early feedback:** the first impressions come from particular channels and users (e.g. broad-interest users via category retrieval), so early CTR isn't representative.
- **Stale models:** daily training can't keep up with an item whose data changes by the minute.

**Fixes:**
- Content, creator-history and category-prior features to replace missing ID and count signals.
- **Bayesian smoothing** of counts with a category or creator prior: $\widehat{\text{CTR}} = \frac{\text{clicks} + \alpha}{\text{impressions} + \alpha + \beta}$ (see `#counter-feature-smoothing`).
- Item age and exposure level as features, so the model learns how much to trust the other signals.
- Separate calibration for new items.
- Streaming/online training and near-line counters.

Embedding-specific techniques (meta-embedding, DropoutNet, maturity gating) are in `#embedding-cold-start`.

## How do you control traffic to new items: boosting, guaranteed exposure, and differentiated guarantees? {#new-item-traffic-control}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**Why:** encourage posting and discover good items. Intuition: if only items under 30 days old are served and distribution is natural, items under 24 hours get only about 1/30 of impressions; support should push that well above 1/30.

**Four levers, increasingly precise:**
1. **Insertion:** force new items into the results.
2. **Boost:** multiply new items' scores in pre-ranking or re-ranking. Cheap and effective, but exposure is **very sensitive** to the coefficient; hard to control, easy to over- or under-expose.
3. **Guaranteed exposure:** every new item gets, say, 100 impressions in 24 hours, with a boost that depends on progress:

$$
\text{boost} = f\!\left(\frac{\text{time since publish}}{\text{target time}},\ \frac{\text{impressions so far}}{\text{target impressions}}\right)
$$

   Behind schedule → larger boost. The success rate is well below 100% (retrieval and ranking gaps, poorly tuned coefficients), and coefficients must be retuned whenever the system changes (new channels, new models, new re-ranking rules). Better: a **feedback controller** (e.g. PID), as in ad budget pacing.
4. **Differentiated guarantees:** a base of 100 impressions plus up to +200 for content quality (model-scored) and up to +200 for creator quality (history), giving 100–500 (illustrative numbers).

**Why not a huge boost (e.g. 4×) until 100 impressions?** The item reaches the **wrong audience**, its CTR and like rate look bad, the ranking model learns that, and the item is **suppressed long-term**. More boost isn't better.

**Traffic control vs ranking:** it is executed by changing ranking scores (position decides exposure), but it answers a different question. Ranking predicts whether *this* user likes *this* item; traffic control allocates exposure across items under **global, stateful constraints** (impressions so far, time left) and business goals (creator incentives, exploration) that aren't in the labels. Keeping them separate keeps the model calibrated and lets the policy change without retraining. It also acts outside ranking: separate retrieval pools, and new/old queues with fixed shares in re-ranking.

## How do bandit algorithms help with item cold start? Compare ε-greedy, UCB, Thompson sampling and contextual bandits. {#cold-start-bandits}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
Cold start is an **explore–exploit** problem: each new item is an arm, an impression is a pull, a click is the reward. Unlike guaranteed exposure (a fixed budget regardless of quality), bandits allocate **adaptively**: more traffic to winners, less to clear losers, more chances to uncertain items.

- **ε-greedy:** exploit the model's top item with probability $1-\varepsilon$; show a random new item with probability $\varepsilon$. Simple and easy to budget, but exploration is blind (doesn't distinguish well-tested from untested items). Common as a few exploration slots in re-ranking.
- **UCB:** optimism under uncertainty,

$$
\text{score}_i = \hat p_i + c\sqrt{\frac{\ln N}{n_i}}
$$

  where $n_i$ is the item's impressions and $N$ the total. Deterministic, so all concurrent requests pick the same item.
- **Thompson sampling:** keep a posterior per item and rank by a sample,

$$
\theta_i \sim \mathrm{Beta}\big(\alpha_0 + \text{clicks}_i,\ \beta_0 + \text{impressions}_i - \text{clicks}_i\big)
$$

  Wide posteriors (few impressions) explore naturally; the randomness suits high concurrency; usually best in practice. **Use the model's prediction as the prior:** $\alpha_0 = m\,\hat p_{\text{model}}$, $\beta_0 = m(1 - \hat p_{\text{model}})$, where $m$ is the prior's weight in impressions.
- **Contextual bandits:** personalize exploration, e.g. LinUCB,

$$
\text{score}_i = x^\top \hat\theta_i + \alpha\sqrt{x^\top A_i^{-1} x}
$$

  or a deep ranking model plus an uncertainty estimate (ensembles, dropout).

**In practice:**
- Apply in re-ranking or a new-item exploration pool.
- Guaranteed exposure as the **floor** for creators, bandits for traffic above it.
- Near-line posterior updates (delayed feedback); time decay for non-stationarity; bandits can only choose among retrieved candidates.

## How do you handle cold start for ID embeddings, when a new item or user has no trained embedding? {#embedding-cold-start}
<!-- tags: recommendation-systems | difficulty: hard -->

### Answer
**The problem**
- A new ID's embedding is random, zero or a shared OOV vector, so its scores are meaningless.
- A badly scored item gets few impressions, so it collects little data and its embedding never trains. The rich get richer.
- The system-level fixes (popular defaults, exploration) are in `#cold-start`. This card is about the embedding itself.

**1. Start from a good initial vector, not a random one**
- **Learned "new item" embedding:** use a default vector trained on recent or rare items, instead of random noise. A zero or mean initialization at least gives neutral scores.
- **Borrow from neighbors:** start from the average embedding of items in the same category, or by the same creator or brand.
- **Predict it from content (meta-embedding):**
  - Train a small network $g$ that maps content features (text, image, category, price) to the *trained* ID embeddings of established items: minimize $\lVert g(\text{content}_i) - e_i \rVert^2$.
  - For a new item, initialize $e_{\text{new}} = g(\text{content}_{\text{new}})$.

**2. Make the model not depend on the ID alone**
- **Combine ID and content:** $e = e_{\text{id}} + f(\text{content})$, or concatenate them. The content part works from the first impression.
- **Gate by maturity:** $e = \alpha\, e_{\text{id}} + (1-\alpha)\, f(\text{content})$, with $\alpha = \frac{n}{n + k}$ for an item with $n$ interactions. Alternatively, feed "impression count" or "item age" as a feature, and the model learns how much to trust the ID.
- **DropoutNet-style training:** randomly drop the ID embedding during training, so the model learns to score well from content alone.

**3. Avoid user ID embeddings entirely**
- Represent a user by their **interaction history**: pool or attend over the embeddings of items they've engaged with (as in YouTube's DNN recommender, or sequence models such as SASRec).
- A new user is then served well after just a few clicks, and the same model handles new and existing users.
- Context features (device, location, referral source) cover the very first request.

**4. Help new IDs learn fast**
- **Streaming / online training:** update embeddings within minutes, so a new item's vector trains during its first hours (e.g. ByteDance's Monolith).
- **Per-row adaptive learning rates:** Adagrad/Adam take larger steps on rarely updated rows.
- **Exploration traffic:** guaranteed impressions or bandits for new items, which supply the gradient updates in the first place.

**5. Evaluate it separately**
- Report metrics on a *new-item / new-user* slice. The overall metrics are dominated by warm IDs and hide cold-start regressions.
- Split offline data by time, so the test set contains IDs that never appeared in training.

## Compare collaborative filtering and content-based filtering. {#collaborative-vs-content-based}
<!-- tags: recommendation-systems | difficulty: easy -->

### Answer
- **Collaborative filtering:** "users who liked X also liked Y". It learns from the interaction matrix alone, e.g. matrix factorization $R \approx U V^\top$ with user and item embeddings.
  - Pros: no item metadata needed; finds non-obvious, serendipitous connections.
  - Cons: cold start; popularity bias; sparse data.
- **Content-based filtering:** recommends items similar to what the user liked, using item features (text, tags, embeddings).
  - Pros: handles new items; easy to explain.
  - Cons: over-specialization (a filter bubble); needs good features; can't learn tastes that features don't capture.

**Hybrid** systems combine both. Modern deep recommenders feed IDs (the collaborative signal) and content features into the same model.

## Compare neighborhood methods and latent factor methods in collaborative filtering. Why is item-based CF more common than user-based CF? {#cf-neighborhood-vs-latent-factor}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**Neighborhood (memory-based) methods** compute similarities directly from the interaction matrix; no parameters are learned.
- **User-based CF:** find the K users most similar to the target user and recommend what they liked.
- **Item-based CF** (Amazon, 2003): items are similar if many of the same users liked both; recommend items similar to the user's history:

$$\hat r_{ui} = \frac{\sum_{j \in N(i) \cap I_u} \mathrm{sim}(i,j)\, r_{uj}}{\sum_j |\mathrm{sim}(i,j)|}$$

- Similarity: cosine, Pearson or Jaccard, with a penalty for popular items (otherwise everything looks similar to them).

**Why item-based wins in practice:** there are usually far more users than items, and item–item relationships are more stable than user tastes, so the similarity table can be **precomputed offline** and looked up at serving time. It is still a common retrieval source (item-to-item); Alibaba's Swing is a variant.

**Latent factor (model-based) methods** learn a k-dimensional vector for every user and item (matrix factorization), so that the dot product predicts preference.

| | Neighborhood | Latent factor |
|---|---|---|
| Model | No parameters; similarity lookup | Learned user and item vectors |
| Captures | Local, direct co-occurrence | Global, latent patterns |
| Sparse data | Weak (few co-raters) | Better |
| Explainability | Strong ("bought A, also bought B") | Weak |
| Typical use | Item-to-item retrieval | Embedding retrieval with ANN |

Both suffer from cold start because they use only interaction data.

## Explain matrix factorization for recommendation, including how to train it and how to handle implicit feedback. {#matrix-factorization}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
Factor the sparse user–item matrix as $R \approx PQ^\top$. Prediction with biases:

$$\hat r_{ui} = \mu + b_u + b_i + p_u^\top q_i$$

$\mu$ is the global mean, $b_u$ and $b_i$ capture users who rate high and items that are popular, and $p_u, q_i$ are the latent vectors.

**Loss**, over **observed entries only** (the missing entries are unknown, not zero), with L2 regularization against overfitting the sparse data:

$$\min \sum_{(u,i)\,\in\,\text{observed}} (r_{ui} - \hat r_{ui})^2 + \lambda\left(\|p_u\|^2 + \|q_i\|^2 + b_u^2 + b_i^2\right)$$

**Optimization:**
- **SGD:** update per example; simple and flexible.
- **ALS:** fix $Q$ and solve for $P$ in closed form, then swap. Easy to parallelize (Spark MLlib).

**Implicit feedback** (clicks, views; no ratings, no explicit negatives):
- **Weighted MF** (Hu, Koren and Volinsky, 2008): treat every entry as a sample, preference 1 if there was an interaction and 0 otherwise, weighted by a **confidence** that grows with interaction strength. ALS makes the full matrix tractable.
- **BPR:** optimize **ranking** instead of scores: an interacted item should score higher than a sampled non-interacted one. This pairwise loss with negative sampling is the template for many later retrieval models.

**Limits:** IDs only, so new users and items have no vectors (cold start), and no side features or context. Adding features leads to factorization machines and two-tower models.

## How did recommendation models evolve from matrix factorization to deep learning, and where does each algorithm sit in the funnel? {#recsys-algorithm-evolution}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**The evolution:**
1. **Matrix factorization:** user and item vectors learned from IDs only; the score is a dot product.
2. **Factorization machines** (Rendle, 2010): every feature gets a latent vector and pairwise interactions are dot products. With only user and item IDs it reduces to MF; adding content and context features unifies collaborative and content-based signals.
3. **Two-tower model = MF with features:** the user tower takes the ID, history, demographics and context; the item tower takes the ID and content features. It keeps the collaborative signal, eases cold start through content features, and still scores with a dot product, so ANN retrieval works.
4. **Deep ranking models:** the towers interact only at the final dot product, so fine-grained feature crosses are impossible. Ranking scores far fewer candidates, so it can afford heavier models: LR → GBDT+LR → Wide & Deep → DeepFM → DCN-v2 / DLRM, often multi-task (MMoE).
5. **Sequence and generative models:** model the ordered history (SASRec, DIN's attention over history, TIGER, HSTU).

**Where each sits:**

| Stage | Typical algorithms |
|---|---|
| Retrieval (several sources in parallel) | Item-based CF, two-tower + ANN, content similarity, graph-based, trending and fresh items, follows |
| Pre-ranking | Lightweight two-tower or a distilled small model |
| Ranking | GBDT or deep CTR models, multi-task |
| Re-ranking | Diversity (MMR, DPP), business rules, bandit exploration |

Classic methods aren't obsolete: item-based CF and content retrieval are still common retrieval sources.

## What problem do factorization machines (FM) solve, and how do they work? {#factorization-machines}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**Motivation:** CTR data is very sparse one-hot features. Logistic regression can't learn feature crosses without manual engineering; learning an independent weight per pair (Poly2) needs $O(n^2)$ parameters and can't learn pairs that never co-occur in training.

**Idea:** give every feature a latent vector $v_i \in \mathbb{R}^k$ and model each pairwise interaction as an inner product, i.e. a low-rank factorization of the pairwise weight matrix $W \approx VV^\top$:

$$
\hat y(x) = w_0 + \sum_{i=1}^{n} w_i x_i + \sum_{i=1}^{n}\sum_{j=i+1}^{n} \langle v_i, v_j \rangle\, x_i x_j
$$

- **Generalizes to unseen pairs:** $v_i$ is learned from *every* pair involving feature $i$, so $\langle v_A, v_X \rangle$ is meaningful even if user $A$ never saw ad $X$.
- **Linear cost:** $1 + n + nk$ parameters; the interaction term is computed in $O(kn)$, really $O(km)$ for $m$ non-zero features (see `#fm-linear-time-trick`).
- **Unifies LR and MF:** with only a one-hot user ID and item ID, FM becomes biased matrix factorization $w_0 + w_u + w_i + \langle v_u, v_i \rangle$; adding context and content features gives a general model.
- **Usable for retrieval:** split the features into user and item fields; the user–item part is $\langle \sum_{u} v_u x_u,\ \sum_{i} v_i x_i \rangle$, a dot product, so ANN works.

**Limits and successors:** only second-order; one vector per feature for all fields (→ **FFM**, field-aware vectors); linear interactions (→ **DeepFM**, NFM); all pairs weighted equally (→ **AFM**). Today FM-style dot-product interactions live on inside deep models (DeepFM, DLRM).

## Compare Poly2 and FM. What does "memorization vs generalization" mean here? {#poly2-vs-fm}
<!-- tags: recommendation-systems | difficulty: easy -->

### Answer
**Poly2** = logistic regression plus an independent weight for every feature pair:

$$
\hat y = w_0 + \sum_i w_i x_i + \sum_{i<j} w_{ij}\, x_i x_j
$$

Equivalent to adding every cross ("male_game", "female_beauty") as a new one-hot feature. In practice pairs are hashed into $B$ buckets: $w_{ij} \to w_{h(i,j) \bmod B}$.

| | Poly2 | FM |
|---|---|---|
| Pair weight | independent $w_{ij}$ | $\langle v_i, v_j \rangle$ |
| Parameters | $O(n^2)$ | $O(nk)$ |
| Pair never seen together | no gradient, weight stays 0 | generalizes from other pairs |
| Dense data | more expressive (no low-rank constraint) | limited by rank $k$ |
| Strength | **memorization** | **generalization** |

$w_{ij}$ only gets a gradient when $x_i$ and $x_j$ are both non-zero, and most ID pairs never co-occur. This is the same tradeoff as Wide & Deep: the wide part (Poly2-like crosses) memorizes, the deep part (embeddings) generalizes.

## Derive FM's linear-time form of the pairwise term and the gradient with respect to $v_{i,f}$. {#fm-linear-time-trick}
<!-- tags: recommendation-systems | difficulty: hard -->

### Answer
**Identity.** Expand the inner product and fix a dimension $f$, with $a_i = v_{i,f}\, x_i$:

$$
\sum_{i<j} \langle v_i, v_j \rangle x_i x_j = \sum_{f=1}^{k} \sum_{i<j} a_i a_j
$$

The square of a sum contains every pair twice plus the squares:

$$
\Big(\sum_i a_i\Big)^2 = \sum_i \sum_j a_i a_j = \sum_i a_i^2 + 2\sum_{i<j} a_i a_j
$$

So

$$
\sum_{i<j} \langle v_i, v_j \rangle x_i x_j = \frac{1}{2}\sum_{f=1}^{k}\left[\Big(\sum_{i} v_{i,f}\, x_i\Big)^2 - \sum_{i} v_{i,f}^2\, x_i^2\right]
$$

The second index $j$ is hidden inside the square. Cost: $O(kn)$ instead of $O(kn^2)$, and only non-zero $x_i$ contribute.

**Gradient.** Let $S_f = \sum_j v_{j,f}\, x_j$. Only the $f$-th term depends on $v_{i,f}$; $\partial S_f / \partial v_{i,f} = x_i$:

$$
\frac{\partial \hat y}{\partial v_{i,f}} = \frac{1}{2}\left(2 x_i S_f - 2 v_{i,f}\, x_i^2\right) = x_i \sum_j v_{j,f}\, x_j - v_{i,f}\, x_i^2 = \sum_{j \neq i} v_{j,f}\, x_i x_j
$$

- $S_f$ is reused from the forward pass, so each gradient is $O(1)$.
- If $x_i = 0$ the gradient is 0: only active features' vectors are updated.
- $v_i$ is pulled toward the vectors of the features it co-occurs with, the parameter sharing behind FM's generalization.
- Full gradient: $\frac{\partial L}{\partial v_{i,f}} = \frac{\partial L}{\partial \hat y}\cdot\frac{\partial \hat y}{\partial v_{i,f}}$, with $\frac{\partial L}{\partial \hat y} = \sigma(\hat y) - y$ for logloss.

## How does Wide & Deep relate to DCN, and when would you use each? {#wide-and-deep-vs-dcn}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**Wide & Deep** (Google Play, 2016), trained jointly:
- **Wide:** a linear model on raw sparse features plus **hand-designed crosses** (e.g. installed app × impressed app). **Memorizes** specific seen combinations.
- **Deep:** embeddings + MLP. **Generalizes** to unseen combinations.

**DCN** keeps the deep part and replaces the manual wide part with a **cross network** that learns explicit crosses automatically, with degree growing with depth (DeepFM instead replaces it with FM).

| | Wide & Deep | DCN-v2 |
|---|---|---|
| Explicit crosses | hand-designed | learned |
| Order | what you design (usually 2) | up to $l+1$ |
| Input to explicit part | sparse one-hot | dense embeddings |
| Unseen combinations | not in the wide part | generalizes |
| Exact memorization of rare pairs | strong | weaker |
| Feature engineering | high, needs upkeep | low |
| Interpretability / control | high | moderate |

**When:**
- **DCN-v2 (default):** many features, unknown interactions, new deep ranking system.
- **Wide & Deep:** strong known crosses that must be memorized exactly (query × item ID); migrating from an LR system with tuned crosses; need for interpretability or manual control.
- **Combine:** DCN-v2 + DNN as the backbone plus a small wide part for a few known crosses is common in production.

If the current system is LR: move to Wide & Deep first (existing crosses go into the wide part), then add or replace with DCN-v2.

## Explain DCN-v1 and DCN-v2. Why does v2 replace v1? {#dcn-cross-network}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**Motivation:** crosses carry much of the CTR signal; manual crosses don't scale, FM is only second-order, and MLPs learn multiplicative interactions inefficiently (Latent Cross, 2018).

**Input:** concatenated field embeddings and normalized dense features, $x_0 \in \mathbb{R}^d$.

**DCN-v1 (2017):**

$$
x_{l+1} = x_0\, x_l^\top w_l + b_l + x_l, \qquad w_l \in \mathbb{R}^d
$$

$O(d)$ parameters per layer, but $x_l^\top w_l$ is a **scalar**, so each layer adds a scalar multiple of $x_0$ (rank-1): limited expressiveness (pointed out by xDeepFM).

**DCN-v2 (2020):**

$$
x_{l+1} = x_0 \odot \left(W_l\, x_l + b_l\right) + x_l, \qquad W_l \in \mathbb{R}^{d \times d}
$$

- Every element pair $x_{0,i}\, x_{0,j}$ gets its own weight $W_{ij}$; each layer raises the degree by one, and the residual keeps lower orders (see `#dcn-residual-polynomial`). $l$ layers give crosses up to degree $l+1$.
- **Cost control:** low rank $W_l \approx U_l V_l^\top$ with $r \ll d$, giving $O(dr)$; optionally a gated mixture of low-rank experts (DCN-Mix).
- **Combined with a DNN** either **stacked** (cross → DNN) or **parallel** (concatenate outputs).
- The learned $W$ shows which feature pairs interact (some interpretability).

**Tradeoffs:** bit-wise (element-level) rather than field-level crosses; gains flatten beyond 2–4 layers; cross features need the full user–item input, so it's a **ranking** model, not usable in two-tower retrieval.

## Why does a DCN cross network with residual connections represent all interaction orders from 1 to $l+1$? {#dcn-residual-polynomial}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
Each layer has two paths:

$$
x_{l+1} = \underbrace{x_0 \odot (W_l x_l + b_l)}_{\text{multiply by } x_0:\ \text{degree} + 1} + \underbrace{x_l}_{\text{residual: pass through}}
$$

**1-D example** ($x_0 = x$):

$$
x_1 = x(w_0 x + b_0) + x = w_0 x^2 + (b_0 + 1)x
$$

$$
x_2 = x(w_1 x_1 + b_1) + x_1 = w_1 w_0\, x^3 + \big(w_1(b_0 + 1) + w_0\big)x^2 + (b_1 + b_0 + 1)x
$$

Two layers give degrees 1, 2 and 3. Without the residual (and bias), $x_1 = w_0 x^2$ and $x_2 = w_1 w_0 x^3$: only the highest order survives.

**Intuition:** each layer roughly multiplies by $(1 + x_0)$; repeated, like expanding $(1+x)^l$, every power appears. In $d$ dimensions, degree-$k$ terms are products of $k$ features ($x_i x_j x_k$).

**Why it matters:** low-order terms often carry most of the signal; adding a layer only adds a higher-order option without destroying what was learned; residuals also make training stable, as in ResNet.

## How have feature-interaction (cross) models evolved after DCN-v2, and what is the current industry direction? {#feature-interaction-evolution}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**Timeline:** LR + manual crosses → FM (2010) → Wide & Deep (2016) → DeepFM, DCN (2017) → xDeepFM (CIN, vector-wise crosses, 2018), AutoInt (self-attention over fields, 2019) → **DCN-v2 (2020, industry standard)**.

**Academic refinements (deeper crosses degrade, so most models use 2–3 layers):**
- **GDCN** (CIKM 2023): an information gate per order filters noisy crosses, $c_{l+1} = c_0 \odot (W^{c} c_l + b) \odot \sigma(W^{g} c_l) + c_l$; deeper layers without degradation, per-instance interpretability.
- **DCNv3** (2024, academic, *not* Google's): an exponential cross network crosses the representation with itself, so the order **doubles** per layer; Self-Mask filters noise and halves parameters.

**Industry shift: scaling the ranking model (2024 onward):**
- **Wukong** (Meta, ICML 2024): stacked FMs with a scaling law holding over two orders of magnitude of compute; growing only embedding tables doesn't add interaction capacity, and DCN-v2/AutoInt hit diminishing returns.
- **RankMixer** (ByteDance, 2025): CPU-era cross modules have low GPU utilization. Transformer-like token mixing plus per-token FFNs (and sparse MoE) raised MFU from 4.5% to 45% and scaled parameters 70× at the same serving cost; TokenMixer-Large (2026) follows.
- **Generative recommenders** (e.g. HSTU) model behavior sequences end to end.

**Trends:** manual → automatic; low → high → exponential order; uniform → gated/filtered; bespoke cross modules → scalable, hardware-efficient backbones. In an interview: DCN-v2 as the baseline, scalable architectures when scale and compute justify them.

## What are LHUC (PPNet), SENet and FiBiNET in ranking models, and do you need them in an ML system design interview? {#lhuc-senet-fibinet}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
All three use a small network to produce weights that **rescale** part of the model.

**LHUC / PPNet** (from speech adaptation; Kuaishou's PPNet): personalization features gate the DNN's hidden units:

$$
g = 2\,\sigma\!\big(W_2\,\mathrm{ReLU}(W_1 [e_{\text{user}}; e_{\text{item}}])\big), \qquad h' = h \odot g
$$

Scales lie in $(0, 2)$, starting near 1; stop-gradient on the embeddings fed to the gate. Cheap and strongly personalizing; weak for new users (gate ≈ average). PEPNet (KDD 2023) extends it to multi-scenario, multi-task.

**SENet** (from vision): treat each field embedding as a "channel". Squeeze $z_i = \frac{1}{k}\sum_t e_i^{(t)}$; excite $a = \sigma_2(W_2\,\sigma_1(W_1 z))$; reweight $v_i = a_i e_i$. Dynamic, per-sample field importance.

**FiBiNET** (Weibo, RecSys 2019): SENet + **bilinear interaction**

$$
p_{ij} = (v_i W) \odot v_j
$$

more expressive than the inner product ($\langle v_i, v_j\rangle$, a scalar) or the Hadamard product ($v_i \odot v_j$, same-dimension only). $W$ shared by all pairs, per field, or per pair. Applied to both raw and SENet-weighted embeddings, then a DNN. Cost grows with $m(m-1)/2$ field pairs.

**In an interview:** not core. Lead with the funnel, two-tower retrieval, DCN-v2, multi-task (MMoE) and DIN. Mention these only when relevant: LHUC for "how to strengthen personalization", PEPNet for multi-scenario models, SENet for many noisy fields, bilinear interaction when asked about alternatives to DCN. Frame them as **incremental improvements to validate with A/B tests**.

## What does the re-ranking stage do in search, ads and recommendation? Is it only about diversity? {#rerank-stage-purposes}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
No. Ranking scores items **independently (pointwise)**, but users see a **list**; the best item-by-item order isn't the best list. Re-ranking works at the list level on the top tens to hundreds of items:
1. **Diversity:** similar items get similar scores and cluster. Rule-based scattering (e.g. at most 2 of a category in any 5 consecutive items), MMR, DPP.
2. **Business rules and constraints:** remove seen, blocked or duplicate items; safety and policy filters; per-creator exposure caps; support for new creators; promoted content.
3. **Freshness and exploration:** reserved slots or boosts for new items; bandits (ε-greedy, UCB, Thompson sampling).
4. **Mixed ranking:** organic items with ads, or videos with live streams; convert scores to a common value scale and decide ad slots.
5. **List-wise context:** an item's value depends on its neighbors (substitutes, complements). PRM (a Transformer over the list), Seq2Slate, generator–evaluator frameworks.

Typical order: filter/dedup → list-wise model or diversity algorithm → business rules and insertion.

**Evaluate** with intra-list diversity, coverage, and long-term metrics (time spent, retention); short-term clicks may drop slightly, so run A/B tests long enough.

## Explain MMR (Maximal Marginal Relevance) for diversified re-ranking. {#mmr-diversity}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
Greedy: repeatedly pick the item that scores high **and** isn't similar to what's already selected:

$$
i^* = \arg\max_{i \in R \setminus S} \Big[\lambda \cdot \text{score}(i) - (1-\lambda)\max_{j \in S}\text{sim}(i, j)\Big]
$$

- $R$: candidates; $S$: selected so far (the first pick is the top score).
- $\lambda = 1$ reproduces the ranking order; $\lambda = 0$ is pure diversity.
- Similarity: cosine of item embeddings, or category/tag/creator overlap.
- Cost $O(nk)$: keep each candidate's max similarity to $S$ and update it after each pick.

**Sliding-window MMR** (common in industry): compare only with the last $w$ selected items. Users see a few items at a time, so only nearby repetition matters; also cheaper for long feeds.

**Limits:** the penalty only uses the single most similar selected item, not set-level redundancy; score and similarity need comparable scales (normalize scores to $[0, 1]$); greedy, not globally optimal.

## How does a determinantal point process (DPP) diversify a recommendation list? {#dpp-diversity}
<!-- tags: recommendation-systems, must-know | difficulty: hard -->

### Answer
Score a **whole subset** by a determinant: $P(S) \propto \det(L_S)$, and pick the size-$k$ subset maximizing it. Used by YouTube (CIKM 2018) and Hulu (NeurIPS 2018).

**Kernel = quality × similarity:**

$$
L = \mathrm{diag}(q)\, K\, \mathrm{diag}(q), \qquad L_{ij} = q_i\, q_j\, K_{ij}
$$

$q_i > 0$ is the item's quality (from the ranking score); $K_{ij} = \langle v_i, v_j\rangle$ with unit-norm embeddings, so $K_{ii} = 1$. The determinant factorizes:

$$
\det(L_S) = \Big(\prod_{i \in S} q_i^2\Big)\cdot \det(K_S)
$$

a quality term times a diversity term.

**Two items** with similarity $s$:

$$
\det\begin{pmatrix} q_1^2 & q_1 q_2 s \\ q_1 q_2 s & q_2^2 \end{pmatrix} = q_1^2 q_2^2 (1 - s^2)
$$

Duplicates ($s = 1$) are never selected together.

**Geometry:** $L$ is the Gram matrix of $b_i = q_i v_i$, so $\det(L_S)$ is the squared volume they span: long vectors (high quality) that are nearly orthogonal (dissimilar) maximize it.

**Tradeoff knob** (Hulu): $q_i = \exp(\alpha \cdot \text{score}_i)$ gives

$$
\log\det(L_S) = 2\alpha\sum_{i \in S}\text{score}_i + \log\det(K_S)
$$

Larger $\alpha$ favors quality.

**Inference:** exact MAP is NP-hard, so select greedily. Each step adds the item whose $q_i v_i$ is farthest from the span of the selected vectors (largest gain in volume), which combines quality and novelty. With incremental Cholesky (Hulu) this costs about $O(nk^2)$, fine online; a sliding-window version keeps only the last $w$ items diverse.

## Why is the DPP kernel built as $L = \mathrm{diag}(q)\,K\,\mathrm{diag}(q)$, and why is it a valid kernel? {#dpp-kernel-construction}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**Why build it this way:** it decouples the two signals we already have, ranking scores (quality) and embeddings (similarity).
- Diagonal $L_{ii} = q_i^2$: an item's value alone. Off-diagonal $L_{ij} = q_i q_j K_{ij}$: redundancy between two items.
- Since $L_S = \mathrm{diag}(q_S)\,K_S\,\mathrm{diag}(q_S)$ and $\det(AB) = \det A \det B$: $\det(L_S) = (\prod_{i\in S} q_i)^2 \det(K_S)$.
- Quality and diversity can be updated and tuned separately.

**Why it's valid:** $P(S) \propto \det(L_S)$ needs every principal minor $\geq 0$, i.e. $L$ **positive semi-definite**.
- $K = V^\top V$ is a Gram matrix: $x^\top K x = \|Vx\|^2 \geq 0$.
- With $D = \mathrm{diag}(q)$ and $y = Dx$: $x^\top L x = y^\top K y \geq 0$. The congruence $DKD$ preserves PSD.
- Equivalently $L_{ij} = \langle q_i v_i,\, q_j v_j \rangle$: a Gram matrix itself.
- **No loss of generality:** any PSD $L = B^\top B$ can be written this way with $q_i = \|b_i\|$, $v_i = b_i/\|b_i\|$ (the quality–diversity decomposition).

**Watch out for:**
- Custom similarity matrices (weighted rules, mixed signals) may not be PSD: negative determinants, negative residuals in Cholesky. Prefer embedding inner products, or clip negative eigenvalues / add $\epsilon I$.
- **Normalize** embeddings so $K_{ii} = 1$; otherwise embedding norms (often larger for popular items) leak into "quality".
- Keep $q_i > 0$, e.g. $q_i = \exp(\alpha\cdot\text{score}_i)$.

## Why does $\det(K_S)$ measure the diversity of a set of items? {#dpp-determinant-diversity}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
With unit vectors $v_i$ and $K_S = V_S^\top V_S$:

1. **Volume:** $\det(K_S) = \mathrm{vol}^2(v_1, \dots, v_k)$. For $k = 2$: $1 - s^2 = \sin^2\theta$, the squared parallelogram area. Spread-out directions span more space; similar items flatten it toward 0; orthogonal vectors give the maximum, 1.
2. **Sequential novelty:** adding items one by one, $\det(K_S) = \prod_t d_t^2$, where $d_t$ is the distance from $v_t$ to the span of the previous vectors (its new component). A **product**: one fully redundant item zeroes the whole set.
3. **Eigenvalues:** $\det(K_S) = \prod_i \lambda_i$ with $\sum_i \lambda_i = \mathrm{tr}(K_S) = k$ fixed, so it is largest when the eigenvalues are equal: information spread evenly over $k$ directions, not concentrated in a few themes.

**Set-level vs pairwise:** $v_1 = (1,0,0)$, $v_2 = (0,1,0)$, $v_3 = \frac{1}{\sqrt 2}(1,1,0)$ ("cat", "funny", "funny cat"). Pairwise similarities are 0, 0.71, 0.71, which look moderately diverse, but $v_3$ lies in the span of $v_1, v_2$:

$$
\det\begin{pmatrix} 1 & 0 & a \\ 0 & 1 & a \\ a & a & 1 \end{pmatrix} = 1 - 2a^2 = 0, \qquad a = \tfrac{1}{\sqrt 2}
$$

Pairwise metrics and MMR miss this; the determinant catches it.

**Limits:** diversity is only as meaningful as the embedding space; if $k > d$ the determinant is always 0 (use $d \gg k$ or a sliding window); compute $\log\det$ for numerical stability.

## Compare MMR and DPP, and how would you apply diversity re-ranking in practice? {#mmr-vs-dpp-in-practice}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
| | MMR | DPP |
|---|---|---|
| Diversity measure | max similarity to one selected item | volume spanned by the whole set |
| Basis | heuristic | probabilistic model with geometric meaning |
| Catches "combination" redundancy | no | yes |
| Cost | $O(nk)$ | $O(nk^2)$ |
| Similarity requirement | anything | PSD kernel (normalized embedding inner products) |
| Knob | $\lambda$ | $\alpha$ (or kernel parameters) |

**Choose:** MMR (sliding window) for simplicity, control and explainability; DPP for set-level diversity when good item embeddings exist.

**In practice:**
1. **Hard rules first** (per-creator and per-category caps in a window), then MMR or DPP as soft optimization within them.
2. **Similarity source:** item-tower or content embeddings (cosine), or category/tag/creator overlap. Embedding quality decides the result.
3. **Normalize** ranking scores before combining with similarity.
4. **Personalize** the strength ($\lambda$ or $\alpha$): some users have narrow interests, others like to explore.
5. **Evaluate:** intra-list diversity (average pairwise dissimilarity, number of categories), catalog and creator coverage, and long-term time spent and retention; short-term CTR may dip.

## How would you systematically improve a recommender system's core metrics? {#improve-recsys-metrics-roadmap}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**Know which metrics matter:**
- **Most important:** DAU and retention, usually **LT7 / LT30** (a user active today who opens the app on 4 of the next 7 days has LT7 = 4).
- **Core:** time spent, total clicks, total impressions. Time spent usually moves with LT; clicks and impressions may fall when time rises (longer content).
- **Not core:** CTR, interaction rates.
- **UGC platforms:** posting volume and posting penetration too.
- Caveat: LT up with DAU down isn't a win (banning low-activity users raises LT).

**Five levers, by stage:**
1. **Retrieval:** better two-tower and item-to-item models, new channels, quota tuning (see `#retrieval-channels-and-quotas`).
2. **Pre-ranking and ranking:** wider/deeper shared bottom, feature crosses, new prediction targets added to the fusion formula; pre-ranking distilled from ranking; longer behavior sequences with SIM-style filtering; online learning.
3. **Diversity at every stage** (see `#diversity-across-funnel`).
4. **Special user groups:** new and low-activity users (see `#special-user-groups`).
5. **Interaction behaviors:** follows, shares, comments beyond prediction targets (see `#interaction-behaviors-for-growth`).

**Practitioner's caveat:** methods that work in papers often don't in production. In this course's experience MMoE/PLE "may help but often don't", and position-bias correction may or may not help. Validate everything with A/B tests, with a primary metric and guardrails decided up front.

## Why is the total retrieval quota kept fixed, and how do you improve the retrieval layer? {#retrieval-channels-and-quotas}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**Fixed total:** dozens of channels share a fixed total number of candidates.
- **Why:** every candidate is scored by pre-ranking, so the total is set by pre-ranking **compute and latency**. And to evaluate a new channel fairly: if the total grows too, a gain may come from more candidates, not a better channel. Holding it fixed means the new channel **replaces** other channels' quota.
- **How it's set:** increase it until the marginal metric gain no longer justifies the pre-ranking cost or latency. Channels overlap, so the deduplicated count is smaller than the sum of quotas.
- **When to change it:** pre-ranking gets cheaper (faster model, GPUs); load changes (degrade at peak); per user group (e.g. more from curated pools for new users).

**Improving channels:**
- **Two-tower:** see `#two-tower-improvements`.
- **Item-to-item (U2I2I: user → liked item → similar item):** run **ItemCF, Online ItemCF, Swing and Online Swing** together, each with a quota. Offline versions use long windows (stable, slow to update); **online** versions update co-occurrence incrementally from a stream over the last few hours (captures new items and trends). Also similarity from item embeddings (two-tower, GNN).
- **Niche channels:** U2U2I (similar users' items), U2A2I (items by authors the user likes), U2A2A2I (similar authors), PDN, Deep Retrieval, SINE, M2GRL.
- **Content pools:** one model over several pools (30 days, 1 day, 6 hours, curated new-user pool, per-group pools) gives several channels.
- **Quotas** can differ by user group.

Judge a new channel by its **unique contribution** (candidates no other channel retrieves that end up shown), not just its own metrics.

## Explain the logQ correction for in-batch negatives in two-tower training. {#logq-correction}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**Problem:** with in-batch negatives, an item appears as a negative in proportion to its popularity, so popular items are **over-penalized**.

**Fix:** during training, subtract the log of each item's sampling probability $q_i$ from its logit:

$$
s'(u, i) = \frac{\langle a_u, b_i \rangle}{\tau} - \log q_i,
\qquad
L = -\log\frac{\exp\big(s'(u, i^+)\big)}{\sum_{j \in \text{batch}} \exp\big(s'(u, j)\big)}
$$

- Applied to all in-batch items (positive included), as in standard sampled-softmax correction.
- **Training only:** serve with the raw $\langle a_u, b_i \rangle$.
- **Estimating $q_i$:** item frequency in training data; or streaming (YouTube, 2019): track the average number of steps $\delta_i$ between an item's occurrences, $q_i \approx 1/\delta_i$, which follows changes in popularity.

**Intuition:** sampled softmax is a biased estimate of the full softmax; subtracting $\log q_i$ is an importance correction, so frequently sampled items count less each time they appear as negatives.

Often combined with uniformly sampled negatives (**mixed negative sampling**): in-batch negatives skew popular, random ones skew to the long tail.

## How can a two-tower retrieval model be improved? Explain multi-vector two-tower models. {#two-tower-improvements}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**Samples:** easy positives (clicked pairs), easy negatives (random pairs), **hard negatives** (items ranked low by the ranker); see `#negative-sampling`.

**Architecture:**
- **DCN instead of MLPs in each tower.** It crosses features **within one side** (item category × author; user age × region). User × item crosses still can't enter a two-tower model; they belong in pre-ranking or ranking. **Not slower online:** item vectors are computed offline and indexed, the user tower runs once per request, and the vector size and ANN cost don't change.
- **Behavior sequence (last-n)** in the user tower.
- **Multi-vector model:** the item tower outputs one vector; the user tower outputs **one vector per target** (click, like, save, completion…), each dotted with the same item vector:

$$
\hat p_k = \sigma\big(\langle a_u^{(k)}, b_i\rangle\big)
$$

  Single-vector models train on one target (usually clicks), while ranking sorts by a multi-target fusion; multi-vector retrieval aligns with ranking. Item vectors and the ANN index don't grow. If fusion is a weighted sum of dot products, it collapses to **one query**:

$$
\sum_k w_k \langle a_u^{(k)}, b_i\rangle = \Big\langle \sum_k w_k\, a_u^{(k)},\ b_i\Big\rangle
$$

  Don't confuse it with **multi-interest** models (MIND, ComiRec), where each user vector is an interest, not a target.

**Training:** binary classification plus in-batch negatives with logQ correction (see `#logq-correction`); self-supervised learning so long-tail item embeddings train better.

## How do you improve the pre-ranking stage, and how do you distill the ranker into it? {#pre-ranking-distillation}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
Pre-ranking scores roughly **10× more items** than ranking (e.g. 5,000 → 500), so it must be fast.
- **Simple model:** multi-vector two-tower predicting several targets (see `#two-tower-improvements`).
- **Complex model:** a **three-tower** model (COLD-style) with some user–item interaction; better, but harder to engineer.

**Consistency with ranking: distill the ranker.**
- **Pointwise:** fit the average of the label and the ranker's prediction:

$$
\text{target} = \frac{y + p}{2}
$$

  e.g. clicked ($y = 1$) with ranker $p = 0.6$ gives a target of 0.8.
- **Pairwise / listwise:** fit the ranker's **order**, not its values. If the ranker has $p_i > p_j$, a pairwise logistic loss pushes the pre-ranker toward $q_i > q_j$.
- **Pro:** pre-ranking/ranking consistency raises core metrics.
- **Con:** if the ranker has a bug or bias, it **contaminates** pre-ranking training data.

## What are online learning and the "old soup" model problem in ranking, and how do you handle them? {#online-learning-old-soup}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**Online learning:** a full update each night on the previous day's data, plus continuous **incremental updates** during the day (streaming).
- Big metric gains, but expensive: each model served online needs its own online-learning cluster. With $m$ models (1 holdout, 1 production, $m-2$ experiments), the cost limits $m$, so **fewer experiments run in parallel** and iteration slows.

**"Old soup" model:** the production model has been trained 1 epoch per day on new data for a long time and is very well trained; a new architecture trained from scratch can't catch up, even if it's better.
1. **Is the new architecture better?** Randomly initialize the dense layers of *both* old and new architectures (embeddings random or reused from the old model), train both on the same $n$ days. If the new one is clearly better, its structure probably is. This compares structures, not the production model.
2. **Catching up faster:**
   - **Reuse the old model's embedding tables** wherever possible: embeddings are the "memory" of users and items and train much more slowly than dense layers.
   - **Distill from the old model** as teacher, with target $\frac{y + p}{2}$.

## How do you add diversity at each stage of the funnel (retrieval, pre-ranking, ranking)? {#diversity-across-funnel}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**Ranking:** score $s_i + d_i$ (interest + diversity from MMR/DPP, see `#mmr-vs-dpp-in-practice`) with a **sliding window**, since adjacent items on screen should differ. Plus **rule-based scattering**, e.g. no item with the same subcategory within the next 5 positions, or the same multimodal cluster (1,000 content clusters) within 10.

**Pre-ranking** (e.g. 5,000 → 500): the top 200 by interest $s_i$ go through; the remaining 4,800 are ranked by $s_i + d_i$ and the top 300 added. No sliding window here: what matters is the diversity of the whole set.

**Retrieval:**
- **Noise on the user vector** before ANN search; **more noise for users with narrow interests** (recent items cover few categories).
- **Sample the behavior sequence** for the user tower: keep the $r$ most recent items and sample $t$ from the remaining $n - r$ (non-uniformly to balance categories). Adds randomness, and $n$ can be huge, reaching old interests.
- **Category-balanced sampling of U2I2I seed items**, since a user's history is skewed (e.g. 40% football, 20% TV dramas).

**Exploration:** about 2% of impressions are non-personalized items sampled from a **curated high-engagement pool** (can be per user group), inserted directly into the final list. Short-term negative, long-term positive.

## How do you serve new and low-activity users better? {#special-user-groups}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**Why special treatment:** few interactions (inaccurate personalization), high churn risk, and behavior unlike mainstream users, so models trained on everyone are biased for them.

**1. Special content pools (retrieval):** "if personalization is weak, make sure quality is high."
- Pick items by **this group's** interaction count and rate (e.g. men 18–25 in large cities), refreshed regularly; or by **causal impact on the group's retention**.
- For normal users, **reuse the existing two-tower model** and build a separate ANN index over the pool (item vectors already exist). Pools are 10–100× smaller, so the extra cost is small. For **new users**, train a separate two-tower model on features they actually have (demographics, device, region, onboarding interests).

**2. Special ranking strategies:**
- The business cares only about **retention** for these users: few or no ads.
- **No new-item exploration on them**; boost new items only for active users.
- **Higher weight on predicted CTR** in the fusion formula (no click, no further interaction); reserve a few slots (e.g. 3 of 50) for the highest-CTR items, possibly first.

**3. Special ranking models:**
- **Large model + residual small model:** the small model, trained on the group, fits $y - p$; serve $p + q$ (add in logit space). It adds signal the large model **missed**.
- **Experts gated by user features** (new vs old, activity level), MMoE-style, in one model.
- **Calibration small model:** takes the large model's $p$ plus user features and fits $y$ directly (e.g. GBDT). It fixes the **scale and systematic bias**, but being mostly monotonic it can't fix wrong ordering. Rule of thumb: ordering right but values off → calibration; group-specific patterns missed → residual.

**Anti-pattern:** a separate large model per group (main model + 1 extra epoch on the group's data). Short-term gains, long-term harm: in the course's example a low-activity-male model started +0.2% AUC, the main model improved +0.5% over several versions, the group model went unmaintained, and replacing it with the main model *raised* AUC on that group by 0.3%.

## Beyond prediction targets, how can follows, shares and comments be used to grow core metrics? {#interaction-behaviors-for-growth}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**Follows:**
- **User retention:** retention rises with the number of followed authors $f$. Add $w(f)\cdot p_{\text{follow}}$ to the fusion formula with $w$ decreasing in $f$, and a **follow-promoting pool** for users with small $f$ (quota negatively related to $f$).
- **Creator motivation:** each new follower matters more to authors with few followers. Add $w(f_a)\cdot p_{\text{follow}}$, decreasing in the author's follower count $f_a$.
- **U2A2I retrieval:** explicit follows (high CTR) and, much more numerous, **implicit follows** (users who often watch an author without following).

**Shares (off-site traffic):** simply raising the share weight hurts clicks and other interactions. What matters is whether the user is a **KOL on other platforms** (not on ours), identified by how much off-site traffic their past shares brought. Add $k_u \cdot p_{\text{share}}$ with large $k_u$ for off-site KOLs, plus a **share-promoting pool** for them.

**Comments:**
- **Creator motivation:** boost predicted comment rate for new items with few comments: $w_i \cdot p_{\text{comment}}$, $w_i$ decreasing in the item's comment count.
- **Retention:** a comment-promoting pool for users who like to discuss; encourage users whose comments get many likes, since good comments help authors and other users stay.

**Common pattern:** add "state-dependent weight × predicted probability" to the fusion formula, putting limited nudging power where its marginal value is highest, the same idea as cold-start traffic control.

## Design a click-through rate (CTR) prediction model for ads. {#ctr-prediction-calibration}
<!-- tags: recommendation-systems | difficulty: hard -->

### Answer
**Task:** predict $P(\text{click} \mid \text{user}, \text{ad}, \text{context})$. The ad auction ranks by $\text{bid} \times \text{pCTR}$, so the probability must be **calibrated**, not just ranked correctly.

**Features:** user (demographics, history embeddings), ad (advertiser, creative, category), context (placement, time, device), and **cross features**. The data is very high-cardinality and sparse, so it relies on embeddings and hashing.

**Models:** logistic regression with feature crosses (a strong, fast baseline); factorization machines; deep models such as Wide&Deep, DeepFM, DCN-v2 and DLRM that learn the feature interactions.

**Training details:**
- Billions of examples and a very low positive rate, so negatives are usually downsampled, then predictions are **re-calibrated**:

$$
p = \frac{p'}{p' + (1 - p')/w}
$$

where $w$ is the negative sampling rate.
- Clicks can arrive late (delayed feedback); the data shifts quickly, so train continuously or online.

**Metrics:** log loss and normalized cross-entropy (NE) for calibration, AUC for ranking, calibration plots; online, revenue, CTR and advertiser ROI.

## Why don't offline metrics always match online results, and what are common A/B testing pitfalls? {#offline-vs-online-metrics}
<!-- tags: must-know | difficulty: medium -->

### Answer
**Why offline and online disagree:**
- Offline data was logged under the *old* model's exposure policy (selection bias), so you can't evaluate items the old model never showed.
- The proxy metric (AUC) isn't the business metric (retention, revenue).
- Training–serving skew, and distribution shift since the data was collected.
- Effects on the whole ecosystem: user behavior adapts to the new model, and supply changes (e.g. creators).

**A/B testing pitfalls:**
- **Peeking:** stopping as soon as the result is significant inflates false positives. Fix the sample size and duration in advance, or use sequential testing.
- **Too short:** novelty and primacy effects; also day-of-week cycles.
- **Multiple comparisons** across many metrics or segments.
- **Interference** between groups (marketplaces, social networks); randomize by cluster or region instead.
- **Sample ratio mismatch:** check that the treatment and control sizes match the intended split.
- **Wrong randomization unit:** randomize by user, not by request, for user-level metrics.

Use offline evaluation to filter candidates and online A/B tests to decide; counterfactual evaluation (inverse propensity scoring) can bridge the gap.

## Walk through how you would design an A/B test for a new ranking model. {#ab-test-design}
<!-- tags: must-know | difficulty: medium -->

### Answer
1. **Hypothesis and launch criteria, written before the test:** e.g. "watch time per user +1%, with no regression in latency or crashes."
2. **Randomization unit:** usually the **user**, so the experience is consistent and long-term metrics (retention) can be measured. Session or request level gives more samples but mixes experiences. Use clusters or regions when there is interference (social networks, shared ad budgets, marketplaces).
3. **Metrics:**
   - **Primary (OEC):** the one metric that decides the launch, e.g. watch time per user.
   - **Secondary:** explain the result (CTR, likes, diversity).
   - **Guardrails:** must not get worse (p99 latency, crash rate, unsubscribes, revenue).
   - **Counter-metrics:** catch gaming, e.g. CTR up but quick bounces up too.
4. **Sample size** from the baseline variance and the minimum detectable effect (MDE), at α = 0.05 and power 0.8.
5. **Duration:** at least one or two **full weeks** to cover weekly cycles; watch the daily effect for novelty and primacy effects. Don't stop early just because it's significant.
6. **Ramp-up:** 1% → 5% → 20% → 50%. Small steps catch bugs and guardrail regressions; 50/50 maximizes power.
7. **Before analyzing:** check for sample ratio mismatch (SRM). Then analyze with confidence intervals; use the delta method for ratio metrics and CUPED to reduce variance.

Before the A/B test, run the model in **shadow mode** to check latency and the prediction distribution. Keep a long-term **holdout** to measure cumulative effects.

## How do you estimate the sample size for an A/B test? Where does n ≈ 16σ²/δ² come from? {#ab-test-sample-size}
<!-- tags: probability | difficulty: medium -->

### Answer
Compare means with $D = \bar X_T - \bar X_C$. With $n$ per group, $\mathrm{Var}(D) = 2\sigma^2/n$, so $SE = \sqrt{2\sigma^2/n}$.

- **α = 0.05 (two-sided):** reject when $D > 1.96\,SE$.
- **Power 0.8:** if the true effect is $\delta$, $D$ must exceed that threshold 80% of the time, so the threshold sits $0.84\,SE$ below $\delta$.

$$\delta = (1.96 + 0.84)\,SE \;\Rightarrow\; n = \frac{2(2.8)^2\sigma^2}{\delta^2} \approx \frac{16\,\sigma^2}{\delta^2}$$

The effect must be about **2.8× the noise**. Other settings change the constant: power 0.9 gives about 21.

**Example:** CTR 5%, detect a 2% relative lift (δ = 0.001). For independent Bernoulli samples $\sigma^2 = p(1-p) = 0.0475$, so n ≈ 760,000 **independent samples** per group.

**Key intuitions:**
- Halving the MDE needs **4×** the samples.
- With user-level randomization and an impression-level CTR, impressions from the same user are correlated, so $p(1-p)$ underestimates the variance. Estimate σ² from historical data with the **delta method** (or from an A/A test).
- Reduce the needed sample with variance reduction (CUPED) or more sensitive methods (interleaving for rankers).

## How do you interpret A/B test results and make a launch decision? {#ab-test-decision}
<!-- difficulty: medium -->

### Answer
- **Report the confidence interval**, not just the p-value: it shows both the size of the effect and its uncertainty.
- **The p-value** is the probability of a difference at least this large *if the true effect were zero*, not the probability that the change does nothing.
- **Significant but tiny:** ask whether it matters in practice and whether it is worth the cost of serving and maintaining a more complex model.
- **Not significant ≠ no effect:** the test may be underpowered. Look at what effect sizes the interval rules out.
- **Primary up, guardrail down** (e.g. latency): decide with the tradeoff agreed **before** the test.
- **Different results by segment:** a targeted launch is possible, but beware of false positives from many comparisons; confirm with a follow-up test.
- **Too good to be true** (Twyman's law): check for bugs, logging problems and SRM first.
- **Short-term vs long-term:** a lift in clicks can hurt retention later. Use a long-term holdout to measure cumulative impact.

## What is training–serving skew, and how does a feature store help? {#training-serving-skew}
<!-- difficulty: medium -->

### Answer
**Training–serving skew** is any difference between the data or features the model saw in training and what it sees in production, causing silent accuracy loss. Causes:
- Feature logic implemented twice (e.g. a Spark batch job for training and a Java service for serving) that drifts apart.
- Different data freshness or sources online versus offline.
- **Point-in-time** errors: training features computed with data from after the label time (leakage).
- Preprocessing mismatches (tokenizer version, normalization statistics).

**Feature store:** one definition per feature, materialized to an **offline store** (historical values for training) and an **online store** (low-latency key–value lookup for serving). It provides point-in-time-correct joins for building training sets and makes features reusable across teams.

Other safeguards: log the features actually used at serving time and train on those logs; compare training and serving feature distributions in monitoring.

## How do you detect and handle data drift and concept drift? {#data-concept-drift}
<!-- tags: must-know | difficulty: medium -->

### Answer
- **Data (covariate) drift:** the input distribution $P(x)$ changes, e.g. a new user demographic or a new device.
- **Label shift:** $P(y)$ changes, e.g. fraud becomes more common.
- **Concept drift:** the relationship $P(y \mid x)$ changes, e.g. user tastes or adversarial fraud patterns.

**Detection:**
- Monitor feature distributions against a training baseline: population stability index (PSI), KL divergence or the KS test; null rates and value ranges.
- Monitor prediction distributions and calibration.
- Monitor the model's metrics once labels arrive (they're often delayed), plus proxy business metrics.
- Use data-quality checks to catch upstream pipeline bugs, which are often the real cause.

**Handling:** retrain on a schedule or when drift is detected; give more weight to recent data or use sliding windows; train online for fast-changing domains; keep a fallback model and the ability to roll back.

## When would you use batch inference versus online inference? {#batch-vs-online-inference}
<!-- difficulty: easy -->

### Answer
- **Batch (offline) inference:** precompute predictions for all users or items on a schedule and store them for lookup.
  - Pros: cheap; heavy models are fine; serving is trivial.
  - Cons: predictions are stale; wasted compute for inactive users; can't use real-time context.
  - Examples: daily email recommendations, risk scores, candidate lists.
- **Online (real-time) inference:** compute when the request arrives.
  - Pros: uses fresh context (the current session, query, location).
  - Cons: strict latency budget, so you need efficient models, caching and autoscaling.
  - Examples: search ranking, fraud checks at payment time, feed ranking.

**Hybrid** is most common: precompute embeddings and candidates in batch, then run a fast online model over them with real-time features. **Streaming** feature pipelines (Kafka, Flink) narrow the freshness gap.

## Design a search ranking system. Explain pointwise, pairwise and listwise learning to rank. {#learning-to-rank}
<!-- tags: recommendation-systems | difficulty: hard -->

### Answer
**Pipeline:** query understanding (spell correction, intent, query expansion), then retrieval (inverted index with BM25, plus embedding-based semantic retrieval), then **learning-to-rank** over the top few hundred to thousand results, then business rules.

**Learning to rank:**
- **Pointwise:** predict a relevance score or click probability per document independently, using regression or classification. Simple, but it ignores the relative order.
- **Pairwise:** learn which of two documents is more relevant (RankNet; LambdaMART in gradient-boosted trees). It optimizes the order directly and is the most common in practice.
- **Listwise:** optimize a whole-list metric such as NDCG (ListNet, LambdaRank-style weighting). Closest to what you care about, but more complex.

**Labels:** human relevance ratings (expensive, high quality) and click logs (cheap, but biased by position, so debias them).

**Metrics:** NDCG@k, MRR and recall@k offline; click-through rate, successful sessions and query reformulation rate online.

## What is position bias, and how do feedback loops affect ranking systems? {#position-bias-feedback-loops}
<!-- tags: recommendation-systems | difficulty: hard -->

### Answer
**Position bias:** users click top-ranked items more *because they are on top*, not only because they are better. Training naively on clicks teaches the model to copy the old ranking.

Mitigations:
- Add the **position as a feature** during training, and set it to a fixed value (e.g. 1) at inference.
- **Inverse propensity weighting:** weight each click by $1 / P(\text{examined} \mid \text{position})$. Estimate the propensities with small randomization experiments or click models.
- A separate shallow "bias tower" whose output is dropped at serving time.

**Feedback loops:** the model only collects labels on items it chose to show, so its beliefs reinforce themselves. Popular items get more popular, new items never get a chance, and recommendations narrow into filter bubbles.

Mitigations: **exploration** (an ε-greedy share of traffic, bandits), boosting fresh items, diversity constraints in re-ranking, logging propensities for counterfactual evaluation, and keeping a randomly served holdout as unbiased evaluation data.

## How do you make a model cheaper and faster to serve? {#model-compression}
<!-- tags: llm | difficulty: medium -->

### Answer
- **Quantization:** store weights (and activations) in lower precision: FP16 or BF16, INT8, or 4-bit for LLMs. It cuts memory 2–8× and speeds up inference on supported hardware. Done after training (calibrated on sample data) or with quantization-aware training for less accuracy loss.
- **Knowledge distillation:** train a small "student" model to match a large "teacher's" soft outputs (logits at a temperature). It often keeps most of the accuracy at a fraction of the size.
- **Pruning:** remove unimportant weights. Unstructured sparsity needs special kernels to speed anything up; structured pruning (whole heads, channels or layers) gives real speedups.
- **Architecture choices:** smaller models, efficient attention, mixture of experts (MoE).
- **Systems techniques:** batching (dynamic or continuous batching for LLMs), KV-cache reuse, compiled and fused kernels (TensorRT, ONNX Runtime), caching frequent results, and speculative decoding for LLMs.

Always measure the latency, throughput and cost gains against the accuracy loss on the metrics that matter.

## Design a harmful content (or fraud) detection system. {#design-content-moderation}
<!-- difficulty: hard -->

### Answer
**Requirements:** very high volume, a very low positive rate, adversarial users who adapt, asymmetric costs (missed harm versus wrongly removing legitimate content), and latency needs that range from pre-publish blocking to after-the-fact review.

**Architecture:**
1. **Cheap filters first:** hash matching against known bad content, rules, blocklists and rate limits.
2. **ML classifiers:** multimodal models for text, image and video content; behavioral and graph features for accounts (age, posting velocity, network connections). Output a score per policy category.
3. **Decision layer:** thresholds per category and region. High confidence: automatic action. Uncertain: queue for **human review**. Low: allow.
4. **Human review** provides labels, so prioritize the queue by severity and model uncertainty (active learning).

**Data and labels:** severe imbalance, so use sampling and class weights; labeler disagreement needs clear guidelines and consensus; new attack types call for fast retraining.

**Metrics:** precision and recall per category at the operating threshold; prevalence (the share of views that are harmful); appeal reversal rate; time to action.

**Adversarial robustness:** monitor for drift and new patterns; use ensembles and frequent retraining; account-level signals are harder to evade than content alone.

## How does approximate nearest neighbor (ANN) search work? {#ann-search}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
Exact k-NN over $N$ vectors costs $O(Nd)$ per query, which is too slow for millions to billions of embeddings. ANN trades a little recall for large speedups:

- **IVF (inverted file):** cluster the vectors with k-means and search only the few nearest clusters (`nprobe` controls the speed–recall tradeoff).
- **Product quantization (PQ):** split each vector into sub-vectors and quantize each to a small codebook. It compresses memory 10–100× and computes distances via lookup tables. Often combined as IVF-PQ.
- **HNSW (graph-based):** a hierarchical small-world graph navigated greedily from coarse to fine layers. Excellent recall and latency, but memory-hungry and slower to build.
- **LSH:** random hashing so similar vectors collide. Simple, but usually beaten by the methods above.

Libraries: FAISS, ScaNN, Annoy, and vector databases. Evaluate **recall@k against exact search** together with latency and memory, and re-rank the ANN candidates with exact scores if needed.

## Why do retrieval systems use approximate nearest neighbor (ANN) search instead of exact k-NN, and where does it sit in the system? {#ann-why-and-where}
<!-- tags: recommendation-systems, must-know | difficulty: easy -->

### Answer
**Why:** exact k-NN compares the query with every vector, O(N·d). With 100M items × 128 dims that is ~10¹⁰ multiply-adds per request, far too slow for a few-millisecond budget. ANN gives up a little recall for **orders-of-magnitude** lower latency.

**Where it sits:**
- **Candidate retrieval** in recommendation, search and ads: item embeddings (from a two-tower model) are computed **offline** and indexed; at request time only the user/query embedding is computed **online**, and ANN returns the top few hundred to few thousand candidates for ranking.
- **Similarity search:** similar items or listings, visual search, near-duplicate detection.
- **RAG:** retrieving document chunks by embedding.

**When not to bother:** for tens or hundreds of thousands of vectors, exact (brute-force, GPU-batched) search is often fast enough. Don't over-engineer.

## What are the tradeoffs in an ANN index, and how do you measure its quality? {#ann-tradeoffs}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
Four quantities trade off against each other: **recall**, **query latency (and QPS)**, **memory**, and **build/update time**.

**Quality metric:** **recall@k against exact search**, the overlap between ANN's top-k and brute-force top-k, measured on a sample of queries. Production systems typically target roughly 90–99%, chosen together with a latency (p99) and memory budget.

**Knobs:**
- **IVF:** `nprobe` (clusters searched). Higher means more recall, more latency.
- **HNSW:** `efSearch` (search beam width) trades recall for latency; `M` (links per node) and `efConstruction` trade memory and build time for graph quality.
- **PQ:** bytes per vector. Fewer bytes means less memory but less accurate distances; re-ranking the candidates with exact scores recovers much of the loss.

Also note that ANN recall is only part of retrieval quality: a perfect index over poor embeddings still retrieves poor candidates. Track end-to-end recall of relevant items too.

## When would you choose HNSW, IVF-PQ or brute-force search? Give a rough memory estimate. {#ann-index-choice}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**One-line principles:**
- **HNSW:** a multi-layer proximity graph; search starts at a sparse top layer and walks greedily toward the query, refining in denser layers.
- **IVF-PQ:** k-means partitions the space so only the nearest `nprobe` clusters are searched (IVF), and each vector is compressed into a few bytes of codebook indices (PQ) with distances computed from lookup tables.

**Choosing:**
- **Brute force:** small corpus (up to ~10⁵–10⁶ on GPU) or when exact results are needed.
- **HNSW:** memory is available and you want the best recall/latency tradeoff; supports incremental inserts. Downsides: large memory (raw vectors + graph), deletions are awkward.
- **IVF-PQ:** very large corpora (hundreds of millions to billions) or tight memory; lower recall, so often add an exact re-rank of the candidates.
- Too big for RAM: disk-based indexes (e.g. DiskANN), or shard across machines.

**Back-of-envelope (100M items, 128-dim float32):**
- Raw vectors: 100M × 512 B ≈ **51 GB**.
- HNSW with M = 32: the base layer adds ~2M × 4 B = 256 B of links per vector, so ≈ **75–80 GB** in total; shard it or use large-memory machines.
- PQ at 32 B per vector: ≈ **3.2 GB** (plus IDs); fits on one machine.

## How do you choose negative examples when training a retrieval model? {#negative-sampling}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
Implicit-feedback data has positives (clicks, purchases) but no explicit negatives, and the softmax over millions of items is too expensive. So negatives are sampled:

- **Random negatives:** easy and unbiased over the catalog, but mostly too easy to teach much.
- **In-batch negatives:** other examples' positives in the same batch. Free to compute, but popular items are oversampled, so apply a **logQ correction** (subtract the log sampling probability from the logit).
- **Hard negatives:** items the current model scores highly that the user didn't engage with, or items retrieved but not clicked. They sharpen the decision boundary, but too many cause false negatives (items the user would have liked) and unstable training. Mix them with random negatives.
- **Impressed but not clicked:** realistic negatives from logs, but biased by the previous model's choices.

Using the same mix of negatives in training as the candidates the model will face at serving time matters a lot for retrieval quality.

## Compare data, model, pipeline and tensor parallelism for distributed training. {#distributed-training-parallelism}
<!-- tags: distributed, llm | difficulty: medium -->

### Answer
- **Data parallelism:** every GPU holds a full model copy and processes a different mini-batch; gradients are averaged with all-reduce. The simplest option, but the model must fit on one GPU. **FSDP / ZeRO** removes that limit by sharding parameters, gradients and optimizer states across GPUs and gathering them as needed.
- **Tensor (intra-layer) parallelism:** split individual weight matrices across GPUs (e.g. attention heads, column and row splits of the feed-forward layers). It needs very fast interconnect (NVLink), so it's used within a node.
- **Pipeline (inter-layer) parallelism:** put different layers on different GPUs and stream micro-batches through them to reduce idle "bubbles". Communication is light, so it works across nodes.
- **Expert parallelism:** for mixture-of-experts models, place different experts on different GPUs and route tokens to them (all-to-all communication).

Large LLM training combines these as **3D parallelism** (data × tensor × pipeline), plus mixed precision (BF16), activation checkpointing and gradient accumulation.

## How do you build training labels from implicit feedback, and how do you handle delayed labels? {#implicit-feedback-labels}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**Implicit signals** (clicks, dwell time, watch percentage, purchases, skips) are abundant but noisy:
- A click isn't satisfaction; use stronger signals such as dwell time over a threshold, completion or a purchase, or weight the labels.
- No click isn't dislike: the user may not have seen the item. Use only impressions actually viewed (e.g. by scroll depth) as negatives.
- Combine several objectives with multi-task learning, and weight them by business value.

**Delayed labels** (conversions arriving days later):
- Wait a fixed attribution window before finalizing labels: correct, but adds staleness.
- Train immediately and correct later: treat the example as negative now, and add a positive when the conversion arrives, with importance weighting or a model of the delay (delayed-feedback models).
- Monitor label completeness so recent data isn't mistaken for a drop in performance.

Also join labels to the features **as they were at impression time** (point-in-time), never to current features.

## Why do ranking systems in search, ads and recommendation use multi-task learning? {#mtl-why}
<!-- tags: recommendation-systems, must-know | difficulty: easy -->

### Answer
One model predicts several objectives at once (e.g. P(click), expected watch time, P(like), P(skip)) with a shared bottom and one tower per task.
1. **A single objective gets gamed:** optimizing clicks rewards clickbait; optimizing watch time favors long videos. The real goal (satisfaction, retention) is a mix of signals.
2. **Sparse tasks borrow strength:** likes, shares and purchases are rare; sharing representations with dense tasks such as clicks helps them learn.
3. **Cheaper to serve and maintain:** one forward pass and one feature pipeline instead of N separate models.

## Compare shared-bottom multi-task models with MMoE. What problem does MMoE solve? {#mtl-shared-bottom-vs-mmoe}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
- **Shared-bottom:** all tasks share the lower layers, each with its own tower on top. Simple and efficient, the baseline. But when tasks are weakly related or conflict, they hurt each other: **negative transfer**, or the "seesaw" effect where one task improves and another degrades.
- **MMoE (Multi-gate Mixture-of-Experts, Google, KDD 2018):** the shared bottom is replaced by several parallel **experts**, and **each task has its own softmax gate** that weights the experts. Related tasks can share experts and conflicting tasks can rely on different ones; the model learns the split. Used in YouTube's "Recommending What Video to Watch Next" (2019).
- **PLE (Tencent, RecSys 2020):** extends MMoE with explicit shared and task-specific experts stacked in layers, further reducing the seesaw effect.

Check for negative transfer by comparing each head with a single-task model.

## A multi-task ranker outputs several predictions. How do you turn them into one ranking score? {#mtl-score-fusion}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
- **Weighted sum:** $score = w_1·P(click) + w_2·P(like) + w_3·E[watch time] − w_4·P(skip)$.
- **Weighted product:** $score = \prod p_i^{w_i}$, more robust to differences in scale between heads.
- **Expected value:** in ads, $score = pCTR × pCVR × bid$, the expected revenue.

**Setting the weights:** they encode business tradeoffs, so there is no offline optimum. Tune them with online A/B tests; large systems search them automatically (e.g. Bayesian optimization).

**Key points:**
- This separates **prediction** (the model predicts each probability accurately) from **decision** (the fusion weights express business preferences). When priorities change, retune the weights **without retraining**.
- Each head must be **calibrated**; otherwise the weights don't mean what you think.

## In multi-task learning, how do you handle tasks that are only defined on part of the data, and how do you combine their losses? {#mtl-task-sample-spaces}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**Different sample spaces:** P(like) only makes sense for items that were watched, and conversion only after a click.
- **Mask the loss:** compute each task's loss only on examples where its label is defined.
- **Model the funnel (ESMM, Alibaba 2018):** for impression → click → conversion, training CVR only on clicked examples causes **sample selection bias**, because serving predicts on all impressions. ESMM trains on all impressions with pCTCVR = pCTR × pCVR, learning pCVR indirectly.

**Combining losses:** total loss = Σ wᵢ·Lᵢ.
- Normalize for scale first (BCE and MSE can differ by orders of magnitude); heavy-tailed targets such as watch time are often log-transformed.
- Hand-tuned weights are common; automatic options include uncertainty weighting (Kendall et al., 2018), GradNorm (balances gradient magnitudes) and PCGrad (removes conflicting gradient components).

## Why does watch time in video recommendation need special modeling? {#video-watch-time-challenges}
<!-- tags: recommendation-systems, must-know | difficulty: easy -->

### Answer
1. **Hard label distribution:** **zero-inflated** (many impressions are skipped or never played, $t = 0$) and **heavy-tailed**, so MSE is dominated by outliers. It is roughly bounded by the video length, but loops and replays can exceed it.
2. **Duration bias (the core issue):** absolute watch time favors **long** videos; completion rate favors **short** ones. Optimizing either one pushes the feed to an extreme, and the model learns "duration" instead of user interest.
3. **Different feedback form:** in full-screen, autoplay feeds there is no click; watch behavior (watch time, completion, fast skips, replays) *is* the main feedback, so positives and negatives must be designed from it.
4. **It is the business metric:** total time spent and retention are the platform's north-star metrics, so it can't be reduced to a simple binary label.
5. **Scale mismatch in fusion:** a continuous duration and a probability such as CTR live on different scales, so the term must be calibrated or normalized before it enters the ranking score.

## How does YouTube's weighted logistic regression predict watch time? What are its assumptions and pitfalls? {#watch-time-weighted-lr}
<!-- tags: recommendation-systems | difficulty: hard -->

### Answer
Turn regression into classification. Let $z$ be the logit and $p = \sigma(z)$. **Clicked** impressions are positives weighted by watch time $T_i$; **unclicked** impressions are negatives with weight 1:

$$
\mathcal{L} = -\sum_{i \in \text{clicked}} T_i \log p_i \;-\; \sum_{i \in \text{unclicked}} \log(1 - p_i)
$$

The learned odds are

$$
\frac{p}{1-p} = e^{z} = \frac{\sum_i T_i}{N - k} = \frac{\mathbb{E}[T]}{1 - P} \approx \mathbb{E}[T]\,(1 + P),
$$

where $k$ of $N$ impressions were clicked and $P = k/N$. When CTR $P$ is small, $e^{z} \approx \mathbb{E}[T]$, so at serving time use $\hat t = e^{z}$.

**An exactly unbiased variant:** give *every* impression a negative weight of 1 and a positive weight of $t$ (0 if unclicked):

$$
\mathcal{L} = -\sum_i \big[t_i \log p_i + \log(1 - p_i)\big]
\quad\Rightarrow\quad
\frac{p}{1-p} = \mathbb{E}[t]
$$

(For a constant $p$, setting the derivative to zero gives $\mathbb{E}[t]/p = 1/(1-p)$.)

**Pitfall, the soft-label version** $y = \frac{t}{1+t}$ with plain cross-entropy: $e^{z} = t$ holds per sample, but the model learns $\mathbb{E}[y]$, and because $\frac{t}{1+t}$ is concave,

$$
\frac{\mathbb{E}[y]}{1 - \mathbb{E}[y]} \neq \mathbb{E}[t].
$$

On zero-inflated, heavy-tailed data the gap can be huge (e.g. $\mathbb{E}[t] \approx 9.9$ but $e^{z} \approx 0.4$): still rank-correlated, but not calibrated, which hurts score fusion.

**Limit:** it needs "impressed but not clicked" negatives. Full-screen autoplay feeds have no click, so use other labels there (fast skips, effective views, duration-normalized quantiles).

## What is duration bias in watch-time prediction, and how do you correct it? {#duration-bias-debiasing}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**Duration bias:** video length affects both the label and exposure. Long videos get more absolute watch time and short videos a higher completion rate, regardless of how much the user likes them. Training on logs from a watch-time-optimized system **amplifies** it (a feedback loop).

**Fix 1: normalize completion by duration.** Fit the baseline completion rate as a function of duration, $f(d)$, and use the relative value in fusion:

$$
\tilde p_{\text{complete}} = \frac{\hat p_{\text{complete}}}{f(d)}
$$

**Fix 2: duration-grouped quantiles (D2Q, Kuaishou, KDD 2022).** Split videos into $G$ duration groups. Within group $g$, replace watch time by its quantile, $q = F_g(t)$, where $F_g$ is that group's empirical CDF. Train the model to predict $\hat q$, then map back if a duration is needed:

$$
\hat t = F_g^{-1}(\hat q)
$$

"Watched more than 80% of users who watched similar-length videos" is comparable across short and long videos.

**Also:** bucket watch time and use (ordinal) classification instead of regression (e.g. TPM, CREAD); keep duration as an input feature; evaluate per duration bucket; monitor the duration distribution of what gets shown.

## How do you model the completion rate of a video, and why can't the raw prediction go straight into the ranking score? {#completion-rate-modeling}
<!-- tags: recommendation-systems | difficulty: easy -->

### Answer
- **Regression on the play ratio:** label $y = t / d$ (watched 4 of 10 minutes gives $y = 0.4$), trained with cross-entropy on the soft label:

$$
\mathcal{L} = -\big[y \log p + (1-y)\log(1-p)\big]
$$

  Output $p = 0.73$ means "expected to watch 73%".
- **Binary classification:** define completion with a threshold, e.g. positive if $t/d > 0.8$. Output $p = 0.73$ means $\mathbb{P}(t/d > 0.8) = 0.73$.

**Why not use it directly:** short videos are completed far more often, so raw completion systematically favors short videos and penalizes long ones. Divide by the duration baseline first: $\tilde p = \hat p / f(d)$ (see duration bias).

## In a video recommendation system design, how do you design the labels, model heads, score fusion and evaluation around watch time? {#video-recsys-watch-time-design}
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
**Clarify first:** full-screen autoplay (no click) or click-to-play? Short or long videos? The answer decides the labels.

**Labels:** watch time; **effective view** (more than $N$ seconds or $x\%$); completion; **fast skip** (e.g. under 3 s, a negative); likes, shares, follows; click only in click-to-play products. Clean noise from background play, loops and autoplay.

**Features:** video **duration** (key feature and the source of bias), the user's historical watch ratio, and preferences by duration bucket.

**Model:** a multi-task ranker (e.g. MMoE) with heads for click, watch time, completion, fast skip and engagement. Watch-time head: a baseline of regression on $\log(1+t)$ or weighted logistic regression; better, duration-grouped quantiles or bucketed classification. In click-to-play products, mask the watch-time loss to played impressions (or use weighted LR).

**Fusion:** debias before combining, then tune the weights with A/B tests:

$$
\text{score} = w_1\,\hat q_{\text{watch}} + w_2\,\frac{\hat p_{\text{complete}}}{f(d)} + w_3\,\hat p_{\text{engage}} - w_4\,\hat p_{\text{skip}}
$$

**Evaluation:**
- Offline, use **XAUC**, the fraction of pairs whose predicted watch-time order matches the true order:

$$
\text{XAUC} = \frac{1}{|\mathcal{P}|}\sum_{(i,j) \in \mathcal{P}:\, t_i > t_j} \mathbb{1}\big[\hat t_i > \hat t_j\big]
$$

  Report it **per duration bucket** too, so the model can't win just by learning "long videos get long watch times".
- Online: time spent per user and retention as primary metrics; engagement and negative-feedback rates as guardrails.
- Monitor the duration distribution of impressions and the traffic share of short-video creators.
