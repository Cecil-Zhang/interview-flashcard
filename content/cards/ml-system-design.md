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
<!-- tags: recommendation-systems, must-know | difficulty: hard -->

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
<!-- tags: recommendation-systems, must-know | difficulty: medium -->

### Answer
Two separate networks map a **query (user and context)** and an **item** into the same embedding space. The score is their dot product or cosine similarity:

$$
s(u, i) = f_\theta(u)^\top g_\phi(i)
$$

**Training:** on positive pairs (clicks, watches), usually with **in-batch negatives** and a sampled softmax or contrastive loss. Correct for popularity, because popular items appear as negatives more often (logQ correction).

**Serving:** item embeddings are precomputed offline and indexed in an ANN structure (FAISS, ScaNN, HNSW). At request time, compute only the user embedding and run a top-k search: sub-linear in the catalog size.

**Tradeoff:** the towers can't interact until the final dot product, so cross features between user and item are impossible. That is exactly why retrieval is followed by a heavier ranking model.

## How do you handle the cold-start problem? {#cold-start}
<!-- tags: recommendation-systems | difficulty: medium -->

### Answer
**New users:**
- Popular, trending or regional defaults; onboarding questions about interests.
- Context features: device, location, time of day, referral source.
- Explore quickly: bandit algorithms (ε-greedy, Thompson sampling) to learn preferences in a few interactions.

**New items:**
- Content-based features: text, image and audio embeddings, category, creator. The item tower can embed new items from these features without any interaction history.
- Boost exploration: give a small, controlled share of impressions to fresh items, then decide based on early engagement.
- Borrow from similar items or the creator's historical performance.

The general principle: rely on **content and context** features until enough **collaborative** signal exists.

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

## What is training–serving skew, and how does a feature store help? {#training-serving-skew}
<!-- tags: must-know | difficulty: medium -->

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
