---
domain: ML Basics
tags: [ml-basics]
---

# ML Basics

## Explain the bias–variance tradeoff. {#bias-variance-tradeoff}
<!-- tags: must-know | difficulty: easy -->

### Answer
For squared error, expected test error decomposes as

$$
\mathbb{E}\big[(y - \hat f(x))^2\big] = \text{Bias}^2 + \text{Variance} + \text{irreducible noise}
$$

- **Bias:** error from wrong assumptions; the model is too simple and **underfits** (high train and test error).
- **Variance:** sensitivity to the particular training set; the model is too flexible and **overfits** (low train error, high test error).

Increasing model complexity lowers bias and raises variance. Remedies:
- High bias: bigger model, more features, less regularization, train longer.
- High variance: more data, regularization, dropout, early stopping, ensembling (bagging), simpler model.

Modern over-parameterized deep nets can show "double descent", where test error falls again past the interpolation point, but the diagnosis above still guides practice.

## How do you detect and prevent overfitting? {#overfitting-remedies}
<!-- tags: must-know | difficulty: easy -->

### Answer
**Detect:** training loss keeps falling while validation loss plateaus or rises; a large train–validation gap on the metric you care about.

**Prevent:**
- More (or augmented) training data.
- Regularization: L1/L2 weight penalties, dropout, weight decay.
- Early stopping on validation loss.
- Simpler model or fewer features; pruning for trees.
- Ensembling, e.g. bagging and random forests.
- Proper validation: cross-validation, and no leakage between train and validation.

## Compare L1 and L2 regularization. Why does L1 produce sparse weights? {#l1-vs-l2-regularization}
<!-- tags: must-know | difficulty: medium -->

### Answer
| | L1 (lasso) | L2 (ridge) |
| --- | --- | --- |
| Penalty | $\lambda \sum_i \lvert w_i \rvert$ | $\lambda \sum_i w_i^2$ |
| Effect | many weights become exactly 0 | all weights shrink smoothly |
| Use | feature selection, sparse models | correlated features, stability |
| Bayesian view | Laplace prior | Gaussian prior |

**Why L1 is sparse:**
- *Geometric:* the L1 constraint region is a diamond whose corners lie on the axes, so the loss contours usually touch it at a corner where some weights are 0. The L2 ball is round, with no corners.
- *Gradient:* L1's gradient is a constant $\lambda\,\text{sign}(w)$ even near zero, pushing small weights all the way to 0; L2's gradient $2\lambda w$ vanishes as $w \to 0$.

**Elastic net** combines both. In deep learning, L2 is usually applied as *weight decay* (decoupled from the adaptive update in AdamW).

## Define precision, recall and F1. When would you prioritize each? {#precision-recall-f1}
<!-- tags: must-know | difficulty: easy -->

### Answer
$$
\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2PR}{P + R}
$$

- **Precision:** of the items flagged positive, how many really are. Prioritize when false positives are costly, e.g. spam filtering (don't hide real email) or content takedowns.
- **Recall:** of the real positives, how many were caught. Prioritize when misses are costly, e.g. cancer screening or fraud detection.
- **F1:** harmonic mean, which punishes imbalance between the two; use $F_\beta$ to weight recall $\beta$ times as much.

The tradeoff is controlled by the decision threshold. Accuracy is misleading on imbalanced data: predicting "not fraud" for everything can be 99.9% accurate with zero recall.

## When would you use ROC-AUC versus PR-AUC? {#roc-auc-vs-pr-auc}
<!-- tags: must-know | difficulty: medium -->

### Answer
- **ROC curve:** true positive rate versus false positive rate across thresholds. **ROC-AUC** is the probability that a random positive is ranked above a random negative; 0.5 is random.
- **PR curve:** precision versus recall. The random baseline equals the positive rate.

With **heavy class imbalance**, prefer **PR-AUC**. ROC's false positive rate divides by the huge number of negatives, so many false positives barely move it and ROC-AUC looks deceptively high. PR-AUC exposes those false positives through precision.

Both are threshold-free *ranking* metrics. Neither says whether predicted probabilities are calibrated; check log loss or a calibration curve for that.

## How do you handle class imbalance? {#class-imbalance}
<!-- tags: must-know | difficulty: medium -->

### Answer
1. **Pick the right metric:** PR-AUC, recall at a fixed precision, or F1, not accuracy.
2. **Resample the data:** undersample the majority, oversample the minority, or synthesize examples (SMOTE). Do it only on the training split.
3. **Reweight the loss:** class weights inversely proportional to frequency, or **focal loss**, which down-weights easy examples.
4. **Move the threshold:** tune the decision threshold on validation data for the business tradeoff, instead of using 0.5.
5. **Change the model setup:** anomaly-detection framing, or ensembles of balanced subsets.

If you downsample negatives for training, **recalibrate** the predicted probabilities afterwards. This matters for CTR models whose outputs feed bidding or ranking.

## What is cross-validation, and how do you do it for time series? {#cross-validation}
<!-- difficulty: easy -->

### Answer
**k-fold CV:** split the data into $k$ folds; train on $k-1$ and validate on the remaining one, rotating through all $k$; average the scores. It gives a lower-variance estimate than a single split and uses all data for both training and evaluation. Use **stratified** folds for classification to keep class ratios.

Typical uses: hyperparameter tuning and model selection; then retrain on all data and report on an untouched **test set**.

**Time series:** never shuffle, or the model trains on the future. Use forward-chaining (expanding or rolling window): train on data up to time $t$, validate on $(t, t + h]$. Similarly, group data by user or session when samples within a group are correlated (**group k-fold**).

## What is data leakage? Give examples. {#data-leakage}
<!-- tags: must-know | difficulty: medium -->

### Answer
Leakage is when information that won't be available at prediction time sneaks into training, producing great offline metrics that collapse in production.

Examples:
- **Target leakage:** a feature computed from the label or after the outcome, e.g. "account closed date" when predicting churn.
- **Train–test contamination:** fitting the scaler, imputer or target encoder on all data before splitting.
- **Temporal leakage:** random splits on time-ordered data, or features aggregated over windows that extend past the prediction time.
- **Duplicate leakage:** the same user, image or near-duplicate sample in both train and test.

Prevention: split first, then fit all preprocessing inside the training fold (pipelines); use point-in-time-correct feature joins; split by time or entity; treat suspiciously high validation scores as a bug until proven otherwise.

## Compare batch gradient descent, SGD, mini-batch, momentum and Adam. {#gradient-descent-optimizers}
<!-- tags: must-know | difficulty: medium -->

### Answer
- **Batch GD:** gradient over the whole dataset per step. Exact but slow and memory-heavy.
- **SGD:** one example per step. Cheap and noisy; the noise can help escape sharp minima.
- **Mini-batch:** the standard, e.g. 32–4096 examples per step. It balances noise with GPU efficiency.
- **Momentum:** accumulates a velocity $v \leftarrow \beta v + g$, $w \leftarrow w - \eta v$. This smooths zig-zagging in ravines and speeds progress along consistent directions.
- **RMSProp:** divides by a running RMS of gradients, giving per-parameter learning rates.
- **Adam:** momentum (first moment) plus RMSProp (second moment), with bias correction:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \qquad w \leftarrow w - \eta \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

Adam converges fast with little tuning, and **AdamW** (decoupled weight decay) is the default for transformers. Well-tuned SGD with momentum sometimes generalizes better for vision CNNs.

## Why does AdamW should come with learning rate warm-up? {#why-does-adamw-should-come-with-learning-rate-warm-up}
<!-- difficulty: medium -->

### Answer
During the initial steps of training, AdamW's second-moment estimate ($v_t$) has high variance due to limited gradient samples, causing erratic adaptive step sizes. Linear learning rate warm-up prevents early weight divergence while $v_t$ stabilizes.


## What happens if the learning rate is too high or too low, and how do you schedule it? {#learning-rate}
<!-- difficulty: easy -->

### Answer
- **Too high:** the loss oscillates or diverges (NaNs), overshooting minima.
- **Too low:** very slow progress; training may stall on plateaus or settle in poor minima.

Common practice:
- Find a good range with an **LR range test** (increase the LR exponentially and watch where the loss falls fastest).
- **Warmup:** start small and ramp up over the first steps. Essential for transformers and large batches, because Adam's statistics are unreliable early on.
- **Decay:** step, cosine or linear decay to fine-tune into a minimum.
- When scaling the batch size by $k$, scale the LR by about $k$ (linear scaling rule) together with warmup.

## Why does logistic regression use log loss instead of mean squared error? {#logistic-regression-loss}
<!-- tags: must-know | difficulty: medium -->

### Answer
Logistic regression models $P(y = 1 \mid x) = \sigma(w^\top x)$ with $\sigma(z) = 1 / (1 + e^{-z})$. Its loss is the negative log-likelihood of a Bernoulli:

$$
L = -\big[y \log p + (1 - y)\log(1 - p)\big]
$$

Why not MSE:
1. **Convexity:** log loss is convex in $w$; MSE composed with a sigmoid is not, so it has bad local regions.
2. **Gradients:** the log-loss gradient is simply $(p - y)\,x$. With MSE the gradient carries an extra $\sigma'(z)$ factor that vanishes when the model is confidently wrong, so learning stalls exactly when it should be fastest.
3. **Probabilistic meaning:** it is the maximum-likelihood estimate, so outputs are calibrated probabilities.


## During model calibration, why should we do it on validation set instead of training set? {#during-model-calibration-why-should-we-do-it-on-validation}
<!-- difficulty: easy -->

### Answer
Because the model already overfitted on the training set. If we fit Temperature Scaling or Isotonic Regression on training set, the calibrator will find the model not overconfidence due to small loss.

## What are the assumptions of linear regression? {#linear-regression-assumptions}
<!-- difficulty: easy -->

### Answer
1. **Linearity:** the expected target is linear in the features (after any transforms).
2. **Independent errors:** no autocorrelation, which time series often violate.
3. **Homoscedasticity:** constant error variance across predictions.
4. **Normally distributed errors:** needed for exact confidence intervals and p-values, not for the fit itself.
5. **No perfect multicollinearity:** otherwise $X^\top X$ is singular and coefficients are unstable.

Check with residual plots (patterns mean non-linearity; a funnel shape means heteroscedasticity), Q–Q plots, and variance inflation factors (VIF) for collinearity. Fixes include feature transforms (log), robust standard errors, and ridge regression for collinearity.

## How does a decision tree choose its splits? {#decision-tree-splits}
<!-- difficulty: medium -->

### Answer
At each node, the tree greedily picks the feature and threshold that most reduce impurity, weighted by child size.

- **Gini impurity:** $G = 1 - \sum_k p_k^2$, the chance of mislabeling a random sample.
- **Entropy / information gain:** $H = -\sum_k p_k \log p_k$; choose the split with the largest drop in $H$.
- **Regression trees:** minimize the variance (MSE) within the children.

Gini and entropy usually produce similar trees; Gini is slightly cheaper to compute.

Trees overfit easily, so control them with max depth, minimum samples per leaf, minimum impurity decrease, or pruning. Pros: interpretable, no feature scaling needed, handle non-linearity and mixed feature types. Cons: high variance and axis-aligned boundaries, which is why ensembles are preferred.

## Compare random forests and gradient boosting. {#random-forest-vs-gbdt}
<!-- tags: must-know | difficulty: medium -->

### Answer
| | Random forest | Gradient boosting (XGBoost, LightGBM) |
| --- | --- | --- |
| Ensemble type | **bagging**: independent deep trees | **boosting**: sequential shallow trees |
| Each tree learns | from a bootstrap sample with random feature subsets | the residual errors (negative gradients) of the ensemble so far |
| Mainly reduces | variance | bias |
| Overfitting risk | low; more trees don't hurt | higher; needs learning rate, depth limits, early stopping |
| Training | parallel | sequential (each tree parallelized internally) |
| Tuning | few hyperparameters | many, but usually higher accuracy |

Rule of thumb: random forest is a robust baseline; tuned gradient boosting typically wins on tabular data.

## What is an SVM, and what is the kernel trick? {#svm-kernel-trick}
<!-- difficulty: medium -->

### Answer
A **support vector machine** finds the hyperplane that maximizes the **margin** between classes. Only the points on or inside the margin (the **support vectors**) determine it. A soft margin trades off margin width against violations via the hinge loss:

$$
\min_{w, b}\ \frac{1}{2}\|w\|^2 + C\sum_i \max\big(0,\ 1 - y_i(w^\top x_i + b)\big)
$$

A larger $C$ penalizes violations more, giving a narrower margin and lower bias.

The **kernel trick:** the dual problem only uses inner products $x_i^\top x_j$. Replacing them with a kernel $K(x_i, x_j) = \phi(x_i)^\top \phi(x_j)$ (polynomial, RBF) fits a linear separator in a high- or even infinite-dimensional feature space without ever computing $\phi$.

SVMs work well on small and medium, high-dimensional data, but kernel SVMs scale poorly (between $O(n^2)$ and $O(n^3)$) and don't output probabilities natively.

## How does k-means work, and what are its limitations? {#k-means}
<!-- difficulty: easy -->

### Answer
1. Initialize $k$ centroids (use **k-means++**: spread-out random picks).
2. Assign each point to its nearest centroid.
3. Move each centroid to the mean of its points.
4. Repeat until assignments stop changing.

It minimizes within-cluster squared distance and converges, but only to a local optimum, so run several initializations.

**Choosing k:** elbow method on inertia, silhouette score, or domain needs.

**Limitations:** assumes roughly spherical, similar-size clusters; sensitive to feature scaling and outliers; $k$ must be chosen in advance. Alternatives: Gaussian mixture models (soft assignments, elliptical clusters) and DBSCAN (arbitrary shapes, finds noise, no $k$ needed).

## What causes vanishing and exploding gradients, and how do you fix them? {#vanishing-exploding-gradients}
<!-- tags: must-know | difficulty: medium -->

### Answer
Backpropagation multiplies one Jacobian per layer. Across many layers (or time steps in an RNN), the product shrinks exponentially if the factors are mostly below 1 (**vanishing**), so early layers stop learning, or grows if they are above 1 (**exploding**), so loss becomes NaN.

Causes: saturating activations (sigmoid's derivative is at most 0.25), poor weight initialization, and long recurrent chains.

Fixes:
- ReLU-family activations, which don't saturate for positive inputs.
- Proper initialization (Xavier/Glorot, He).
- **Residual connections**, giving gradients an identity path.
- Normalization layers (batch norm, layer norm).
- **Gradient clipping**, for exploding gradients.
- Gated architectures (LSTM, GRU), and attention instead of recurrence.

## Compare batch normalization and layer normalization. {#batchnorm-vs-layernorm}
<!-- tags: transformer | difficulty: medium -->

### Answer
Both normalize activations to zero mean and unit variance, then apply a learned scale $\gamma$ and shift $\beta$. They differ in *which axis* the statistics are computed over:

- **Batch norm:** per feature, across the batch. It needs reasonably large batches, behaves differently at train time (batch statistics) and inference (running averages), and is awkward for variable-length sequences. It is standard in CNNs.
- **Layer norm:** per example, across its features. It is independent of batch size, identical at train and inference, and works per token, which makes it standard in transformers and RNNs.

**RMSNorm**, used in many LLMs, drops the mean-centering and only rescales by the root mean square, which is cheaper. Pre-norm placement (normalizing before each sublayer) makes deep transformers train more stably than post-norm.

## How does dropout work, and why does it behave differently at inference? {#dropout}
<!-- difficulty: easy -->

### Answer
During training, each activation is zeroed with probability $p$, so the network can't rely on any single unit (it prevents co-adaptation). It acts like training an ensemble of thinned subnetworks.

At inference no units are dropped, so the expected activation must match training. **Inverted dropout**, the standard implementation, scales the surviving activations by $\frac{1}{1-p}$ *during training*, so inference needs no change.

Typical rates are 0.1–0.5. Dropout is less common with batch norm in CNNs, and large LLM pre-training often uses little or none. Monte Carlo dropout (keeping dropout on at inference and averaging several passes) gives a cheap uncertainty estimate.

## Compare sigmoid, tanh, ReLU and GELU activations. {#activation-functions}
<!-- difficulty: easy -->

### Answer
| Activation | Range | Notes |
| --- | --- | --- |
| Sigmoid | $(0, 1)$ | saturates, so gradients vanish; not zero-centered. Use for binary outputs and gates |
| Tanh | $(-1, 1)$ | zero-centered, still saturates. Used in RNN/LSTM cells |
| ReLU $\max(0, x)$ | $[0, \infty)$ | cheap, no saturation for $x > 0$; "dying ReLU" when units get stuck at 0 |
| Leaky ReLU | unbounded | small negative slope fixes dying units |
| GELU / SiLU (Swish) | unbounded | smooth ReLU variants; default in transformers |

Non-linearity is essential: without it, any stack of linear layers collapses into a single linear map. Modern LLM feed-forward blocks often use gated variants such as **SwiGLU**.

## Explain backpropagation. {#backpropagation}
<!-- tags: must-know | difficulty: medium -->

### Answer
Backpropagation computes the gradient of the loss with respect to every parameter efficiently, using the **chain rule** on the computation graph:

1. **Forward pass:** compute and cache each layer's activations.
2. **Backward pass:** starting from $\partial L / \partial L = 1$, go through the graph in reverse. Each node multiplies the incoming gradient by its local derivative and passes it on:

$$
\frac{\partial L}{\partial W^{(l)}} = \frac{\partial L}{\partial h^{(l)}}\,\frac{\partial h^{(l)}}{\partial W^{(l)}}, \qquad \frac{\partial L}{\partial h^{(l-1)}} = \frac{\partial L}{\partial h^{(l)}}\,\frac{\partial h^{(l)}}{\partial h^{(l-1)}}
$$

3. The optimizer updates the parameters with these gradients.

It is reverse-mode automatic differentiation: one backward pass costs about as much as a forward pass, regardless of the number of parameters. The cost is memory for cached activations, which **gradient checkpointing** trades for recomputation.

## Why does weight initialization matter? Explain Xavier and He initialization. {#weight-initialization}
<!-- difficulty: hard -->

### Answer
If weights are too large or too small, activations and gradients explode or vanish layer by layer. All-zero (or identical) weights are worse: every unit in a layer computes the same thing forever (**symmetry problem**).

The goal is to keep the activation variance roughly constant across layers:
- **Xavier / Glorot:** $\operatorname{Var}(W) = \dfrac{2}{n_{\text{in}} + n_{\text{out}}}$. Derived for tanh or linear activations.
- **He / Kaiming:** $\operatorname{Var}(W) = \dfrac{2}{n_{\text{in}}}$. Accounts for ReLU zeroing out half the inputs.

Biases are usually initialized to 0. Transformers often add tricks such as scaling residual-branch outputs by $1/\sqrt{N}$ for $N$ layers so deep stacks start near the identity.

## What's the difference between generative and discriminative models? {#generative-vs-discriminative}
<!-- difficulty: medium -->

### Answer
- **Discriminative** models learn $P(y \mid x)$ or a decision boundary directly. Examples: logistic regression, SVMs, most neural classifiers. They usually achieve better accuracy when labeled data is plentiful.
- **Generative** models learn the joint $P(x, y) = P(x \mid y)\,P(y)$, or just $P(x)$, and classify via Bayes' rule. Examples: Naive Bayes, Gaussian mixture models, HMMs; VAEs, GANs, diffusion models and LLMs for generation.

Generative models can create samples, handle missing features and use unlabeled data, and Naive Bayes in particular does well with very little data. However, they must model the full input distribution, which is harder.

**Naive Bayes** assumes features are conditionally independent given the class: $P(x \mid y) = \prod_j P(x_j \mid y)$. The assumption is usually false, yet it works well for text classification.

## What is the curse of dimensionality? {#curse-of-dimensionality}
<!-- difficulty: medium -->

### Answer
As the number of dimensions grows:
- **Data becomes sparse:** the volume grows exponentially, so covering the space needs exponentially more samples.
- **Distances concentrate:** the nearest and farthest neighbors become almost equally far, which undermines k-NN, k-means and other distance-based methods.
- **Overfitting risk rises:** with more features than samples, it's easy to fit noise.

Mitigations: feature selection, dimensionality reduction (PCA, autoencoders), learned embeddings, regularization, and models that exploit structure (CNNs for images, which share weights across locations). Real data often lies on a low-dimensional manifold, which is why deep learning still works in practice.

## What is the gradient of softmax combined with cross-entropy? {#softmax-cross-entropy-gradient}
<!-- tags: ml-code | difficulty: hard -->

### Answer
With logits $z$, $p_i = \dfrac{e^{z_i}}{\sum_j e^{z_j}}$, a one-hot label $y$ and $L = -\sum_i y_i \log p_i$:

$$
\frac{\partial L}{\partial z_i} = p_i - y_i
$$

This simple gradient (prediction minus target) is why softmax and cross-entropy are fused into one operation in frameworks.

For numerical stability, compute log-softmax as $z_i - \operatorname{logsumexp}(z)$, subtracting $\max_j z_j$ before exponentiating so $e^{z}$ can't overflow:

```python
import numpy as np

def cross_entropy(logits, label):
    z = logits - logits.max()               # stability
    log_probs = z - np.log(np.exp(z).sum())
    return -log_probs[label]
```

## When does feature scaling matter? {#feature-scaling}
<!-- difficulty: easy -->

### Answer
Scaling matters for models that use **distances or gradients**:
- k-NN, k-means, SVMs (with RBF kernels) and PCA: unscaled features with large ranges dominate the distances and variance.
- Gradient descent, for linear models and neural nets: different scales create elongated loss surfaces (ill-conditioning), forcing small learning rates and slowing convergence.
- Regularized models: the penalty treats all weights equally, which is only fair if the features are on comparable scales.

**Tree-based models don't need scaling**: their splits depend only on the order of values.

Common methods: standardization (z-score), min–max scaling, robust scaling (median and IQR, for outliers), log transforms for skewed data. Fit the scaler on training data only.

## How do you handle missing values? {#missing-values}
<!-- difficulty: easy -->

### Answer
First ask *why* values are missing: completely at random, at random given other features, or not at random. Missingness itself is often predictive (e.g. "income not provided").

Options:
- **Drop** rows or columns, if the data is missing rarely or the column is mostly empty.
- **Simple imputation:** mean or median for numeric features, mode or a separate "missing" category for categorical ones.
- **Add a missing-indicator feature** alongside the imputed value, so the model can learn from the missingness.
- **Model-based imputation:** k-NN, iterative (MICE), or a model predicting the feature.
- **Use models that handle missing values natively:** XGBoost and LightGBM learn the best direction for missing values at each split.

As with scaling, fit imputers on training data only to avoid leakage.
