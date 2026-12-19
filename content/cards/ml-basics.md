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
**Why:** early in training, AdamW's second-moment estimate ($v_t$) has high variance because it has seen only a few gradient samples, so its adaptive step sizes are erratic. Linear learning-rate warm-up keeps the weights from diverging early while $v_t$ stabilizes.
- At step 1, bias correction gives $\hat v_1 = g_1^2$, so the update is $\eta \cdot g_1 / |g_1| = \eta \cdot \text{sign}(g_1)$. **Every** parameter moves by the full $\eta$, however small or noisy its gradient was.
- Gradients at initialization are also unusually large and unrepresentative, especially in Post-LN transformers. Large steps from them can push activations into bad regions (attention softmax saturating, loss spikes, NaNs) that the model never recovers from.

**How to do warm-up:**
1. **Ramp linearly** from about 0 to the peak LR over $T_w$ steps, then hand off to the main decay schedule (cosine or linear):

$$
\eta_t = \begin{cases} \eta_{\max} \cdot \dfrac{t}{T_w} & t \le T_w \\[6pt] \eta_{\min} + \tfrac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\pi \dfrac{t - T_w}{T - T_w}\right)\right) & t > T_w \end{cases}
$$

2. **Choose $T_w$:**
   - The usual range is **1–10% of total steps**, or a fixed 1k–10k steps. The original Transformer used 4,000 steps; BERT used 10k of 1M.
   - Rule of thumb for Adam: $T_w \approx \dfrac{2}{1 - \beta_2}$, i.e. about 2,000 steps for $\beta_2 = 0.999$. That is roughly how long $v_t$'s moving average needs to fill up.
   - Use more warm-up for larger batches, higher peak LRs, deeper models, and Post-LN.
3. **Step the scheduler every optimizer step**, not every epoch. Warm-up is measured in updates.

```python
from torch.optim.lr_scheduler import LambdaLR
import math

def lr_lambda(step):  # multiplier on the peak LR
    if step < warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
sched = LambdaLR(opt, lr_lambda)
# in the loop: loss.backward(); opt.step(); sched.step(); opt.zero_grad()
```

Hugging Face provides the same thing as `get_cosine_schedule_with_warmup(opt, warmup_steps, total_steps)`.

**Variants and alternatives:**
- **Inverse square root** (original Transformer): $\eta_t = d_{\text{model}}^{-0.5} \cdot \min(t^{-0.5},\ t \cdot T_w^{-1.5})$. It rises linearly, then decays as $1/\sqrt{t}$.
- **RAdam** rectifies the variance of the adaptive term analytically, which removes most of the need for warm-up.
- **Pre-LN transformers** are far less sensitive to warm-up than Post-LN, though it's still standard to use one.
- **Batch-size warm-up** ramps the batch size instead of the LR, with a similar effect.

**Signs you need more warm-up:** loss spikes or NaNs in the first few hundred steps, or the run diverging at a peak LR that works with a longer ramp.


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
<!-- tags: trees | difficulty: medium -->

### Answer
At each node, the tree greedily picks the feature and threshold that most reduce impurity, weighted by child size.

- **Gini impurity:** $G = 1 - \sum_k p_k^2$, the chance of mislabeling a random sample.
- **Entropy / information gain:** $H = -\sum_k p_k \log p_k$; choose the split with the largest drop in $H$.
- **Regression trees:** minimize the variance (MSE) within the children.

Gini and entropy usually produce similar trees; Gini is slightly cheaper to compute.

Trees overfit easily, so control them with max depth, minimum samples per leaf, minimum impurity decrease, or pruning. Pros: interpretable, no feature scaling needed, handle non-linearity and mixed feature types. Cons: high variance and axis-aligned boundaries, which is why ensembles are preferred.

## How does a decision tree handle continuous, categorical and missing features? {#tree-feature-types}
<!-- tags: trees | difficulty: medium -->

### Answer
**Continuous features**
- Sort the node's samples by the feature and try thresholds between consecutive distinct values. One sorted scan with running sums scores every threshold, so the cost per feature is $O(n \log n)$ (or $O(n)$ with pre-sorting).
- Large-scale GBDTs bucket values into about 255 bins first and only try bin edges (see `#histogram-split-finding`).

**Categorical features**
- **One-hot encoding:** each split is "category = c vs. the rest". That gives very unbalanced splits, so it takes many levels to group categories, and each indicator gets little data when cardinality is high.
- **Label (ordinal) encoding:** cheap, but it imposes an arbitrary order. The tree must cut the integer range to isolate a group.
- **Native partitioning:** with $k$ categories there are $2^{k-1}-1$ possible binary partitions. For regression or binary classification, sorting categories by mean target (or by $G/H$ in GBDT) and scanning that order finds the optimal partition in $O(k \log k)$ (Fisher, 1958). LightGBM does this.
- **Target encoding:** replace each category with a smoothed mean of the target. Compute it out-of-fold, or with CatBoost's ordered statistics, otherwise it leaks the label.

**Missing values**
- **CART surrogate splits:** at prediction time, use another feature whose split best mimics the primary one.
- **C4.5:** send the sample down both branches with fractional weights.
- **XGBoost / LightGBM:** learn a default direction for missing values at each split (see `#xgboost-missing-values`). scikit-learn ≥ 1.3 trees do the same.
- **Sentinel value** (e.g. −999): a tree can isolate it with one split, which keeps "missingness" as a signal. Mean imputation throws that signal away.

## What's the difference between pre-pruning and post-pruning a decision tree? {#tree-pruning}
<!-- tags: trees | difficulty: medium -->

### Answer
**Pre-pruning (early stopping)** stops growth while the tree is being built: `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_leaf_nodes`, `min_impurity_decrease`.
- It's cheap.
- But it is short-sighted (the *horizon effect*): a split with little gain can enable very good splits below it. XOR is the classic case: neither feature alone reduces impurity, yet two splits separate the data perfectly.

**Post-pruning** grows a full tree, then removes subtrees that don't pay for themselves.

**Cost-complexity (weakest-link) pruning** is used by CART and by scikit-learn's `ccp_alpha`:

$$
R_\alpha(T) = R(T) + \alpha\,|T|
$$

where $R(T)$ is the training error (or total impurity) and $|T|$ is the number of leaves.
- For each internal node $t$, with subtree $T_t$, compute the error increase per removed leaf:
$$
g(t) = \frac{R(t) - R(T_t)}{|T_t| - 1}
$$
- Repeatedly collapse the node with the smallest $g(t)$. This produces a nested sequence of subtrees, one for each range of $\alpha$.
- Pick $\alpha$ by cross-validation. scikit-learn's `cost_complexity_pruning_path` returns the candidates.

**Reduced-error pruning** is a simpler alternative: replace a subtree with a leaf whenever that doesn't hurt accuracy on a held-out validation set.

**In ensembles**
- **Random forests** use unpruned, deep trees: averaging removes their variance.
- **GBDT** uses shallow trees (limited depth). XGBoost grows to `max_depth`, then prunes back splits whose gain is below `gamma`. That is a form of post-pruning, so a split with negative gain can survive if a split below it has a large gain.

## How is feature importance computed for tree models, and when is it misleading? {#tree-feature-importance}
<!-- tags: trees, must-know | difficulty: medium -->

### Answer
**Methods**

| Method | How | Notes |
| --- | --- | --- |
| Impurity / gain (MDI) | Sum of impurity decrease (loss reduction) from every split on the feature, weighted by node size | Default in scikit-learn (`feature_importances_`) and XGBoost (`gain`); free, but computed on training data |
| Split count (`weight`) | How many times the feature is used to split | Crude; favors features with many thresholds |
| Cover | Number of samples (or hessian sum) affected by the feature's splits | XGBoost option |
| Permutation | Drop in validation score after shuffling one column | Model-agnostic, measures held-out impact; costs one prediction pass per feature |
| SHAP | Shapley-value contribution of each feature to each prediction; TreeSHAP computes it exactly in polynomial time | Consistent; gives local explanations plus global importance as $\text{mean}\lvert\phi\rvert$ |
| Drop-column | Retrain without the feature | Most faithful, most expensive |

**When it misleads**
- **High-cardinality bias:** MDI favors continuous and high-cardinality features. They offer many candidate thresholds, so they find spurious gains more easily; a random ID column can rank high.
- **Computed on training data:** MDI rewards features the model used to overfit. Permutation importance on a validation set doesn't.
- **Correlated features:** importance gets split between them, or arbitrarily given to one, so each looks less important than the group. Permutation importance has its own problem here: shuffling one of two correlated features creates unrealistic rows.
- **Inconsistency:** XGBoost's `weight`, `gain` and `cover` can rank features differently.
- **Not causal:** importance says what the model relies on, not what drives the outcome.

**In practice:** use permutation importance on held-out data, or SHAP. Group correlated features and permute them together. A sanity check is to add a random-noise feature and see where it ranks.

## Why don't trees need feature scaling, and why can't they extrapolate? {#tree-scaling-extrapolation}
<!-- tags: trees | difficulty: easy -->

### Answer
**No scaling needed**
- A split is a threshold comparison $x_j \le t$. It depends only on the *order* of a feature's values.
- Any monotonic transform (standardizing, min-max scaling, log) keeps the order, so it gives the same partitions and the same tree; only the threshold values change.
- So outliers in the *features* barely matter. Outliers in the *target* still do under MSE.
- Compare: k-NN, SVM, linear models with regularization and neural nets are all sensitive to scale (see `#feature-scaling`).

**No extrapolation**
- A tree is a piecewise-constant function: each leaf predicts an average of training targets (or a fitted value from them).
- Outside the training range of $x$, the input falls into an edge leaf and the prediction stays flat. For a random forest it can never leave $[\min y, \max y]$ of the training data. A GBDT is a sum of such step functions, so it is flat too.
- Example: a tree trained on sales from a growing period predicts sales stuck at the last seen level.

**Fixes**
- Model a stationary target: differences, growth rates or ratios instead of levels.
- Detrend with a linear model, then fit the tree to the residuals.
- Use trees with linear models in the leaves (LightGBM's `linear_tree`).

**A related weakness:** smooth or diagonal relationships (e.g. $y = x_1 + x_2$) need many axis-aligned splits, which approximate them as a staircase.

## Compare random forests and gradient boosting. {#random-forest-vs-gbdt}
<!-- tags: trees, must-know | difficulty: medium -->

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

## Why does bagging reduce variance, and why do random forests subsample features? {#bagging-variance-reduction}
<!-- tags: trees | difficulty: medium -->

### Answer
- **Bagging** (bootstrap aggregating) means training each decision tree on a random subset of the examples in the training set. In other words, each decision tree in the random forest is trained on a different subset of examples.
  - Why? Force every tree to be different.

- Take $B$ identically distributed trees, each with variance $\sigma^2$ and pairwise correlation $\rho$. The variance of their average is:

$$
\operatorname{Var}\Big(\frac{1}{B}\sum_{b=1}^{B} T_b\Big) = \frac{1}{B^2}\big(B\sigma^2 + B(B-1)\rho\sigma^2\big) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2
$$

- **More trees** shrink only the second term. The variance then levels off at $\rho\sigma^2$, which is why adding trees never makes a random forest overfit; it just stops helping.
- **Lower correlation** is the only way to cut the first term. Bootstrap samples alone leave trees highly correlated, because they all split on the same strong features first.
- **Feature subsampling:** at each split, consider only $m$ random features, typically $m=\sqrt{p}$ for classification and $p/3$ for regression (`max_features`).
  - A smaller $m$ gives lower $\rho$, but each tree is weaker (higher $\sigma^2$ and bias).
  - Tune $m$ with OOB or cross-validation.
  - Why? Assume there is one discrimitive feature (e.g. "isVIP"), without feature subsampling, then every tree will start splitting on this feature making them look similar, weaken the effect of lowering variance.
- **Bias:** averaging doesn't change bias, which stays about that of one tree. So bagging uses deep, low-bias, high-variance trees.

Bagging helps *unstable* learners, where small data changes move the model a lot: trees, neural nets. It does little for stable ones such as k-NN or linear regression.

## What is out-of-bag (OOB) error? {#out-of-bag-error}
<!-- tags: trees | difficulty: easy -->

### Answer
- A bootstrap sample draws $n$ points with replacement. The chance a given point is never drawn is
$$
\Big(1-\frac{1}{n}\Big)^n \to e^{-1} \approx 0.368
$$
  So each tree sees about 63.2% of the unique samples, and about 36.8% are *out of bag* for it.
- **OOB prediction** for sample $i$: aggregate only the trees that did not train on $i$, about $B/3$ of them.
- **OOB error:** the error of these predictions over all samples. It is a nearly free validation estimate, close to cross-validation, with no held-out set needed. Use `oob_score=True` in scikit-learn.
- **OOB permutation importance** was Breiman's original random forest importance: shuffle a feature in each tree's OOB samples and measure the error increase.

**Caveats**
- It is slightly pessimistic, since each OOB prediction uses only about a third of the trees.
- It is invalid when rows aren't independent (time series, several rows per user), because the bootstrap leaks across related rows. Use a grouped or time-based split instead.
- It gets optimistically biased if you tune many hyperparameters against it.
- GBDT has no direct equivalent. scikit-learn's `GradientBoosting*` with `subsample < 1` gives only `oob_improvement_`.

## Walk through the gradient boosting (GBDT) algorithm. {#gbdt-algorithm}
<!-- tags: trees, must-know | difficulty: medium -->

### Answer
GBDT builds an additive model of $M$ trees, $F_M(x) = F_0(x) + \nu \sum_{m=1}^{M} h_m(x)$, one tree at a time. Each new tree corrects the current ensemble.

1. **Initialize** with the best constant:
$$
F_0 = \arg\min_c \sum_i L(y_i, c)
$$
   This is the mean for MSE, the median for absolute error, and the log-odds $\log\frac{\bar p}{1-\bar p}$ for log loss.
2. **For $m = 1, \dots, M$:**
   - **Pseudo-residuals:** the negative gradient of the loss at the current prediction,
   $$
   r_{im} = -\left.\frac{\partial L(y_i, F)}{\partial F}\right|_{F = F_{m-1}(x_i)}
   $$
   - **Fit a regression tree** $h_m$ to the pairs $(x_i, r_{im})$ with MSE splits. This gives leaf regions $R_{jm}$.
   - **Set leaf values** with a line search per leaf:
   $$
   \gamma_{jm} = \arg\min_\gamma \sum_{x_i \in R_{jm}} L\big(y_i, F_{m-1}(x_i) + \gamma\big)
   $$
   XGBoost and LightGBM use one Newton step instead: $-G/(H+\lambda)$ (see `#xgboost-objective`).
   - **Update with shrinkage:**
   $$
   F_m(x) = F_{m-1}(x) + \nu \sum_j \gamma_{jm}\,\mathbb{1}[x \in R_{jm}]
   $$

**Key points**
- The trees are always *regression* trees, even for classification. They predict a raw score (a logit), and a sigmoid or softmax turns it into a probability.
- **Multiclass** with $K$ classes fits $K$ trees per round, one per class logit.
- **Learning rate** $\nu$ (0.01–0.3): smaller values need more trees but generalize better. Choose the number of trees with early stopping on a validation set.
- **Stochastic gradient boosting** (Friedman) fits each tree on a random row subsample. This adds regularization and speed.
- **Inference** sums one leaf value from each tree: $O(M \cdot \text{depth})$.

## Why is it called *gradient* boosting? {#why-gradient-boosting}
<!-- tags: trees, must-know | difficulty: medium -->

### Answer
It is **gradient descent in function space**.

Treat the predictions on the training set, $\mathbf F = (F(x_1), \dots, F(x_n))$, as the parameters, and minimize $\mathcal L(\mathbf F) = \sum_i L(y_i, F_i)$. One step of gradient descent would be:

$$
\mathbf F \leftarrow \mathbf F - \eta\, \nabla_{\mathbf F}\mathcal L
$$

But that gradient is only defined on the training points. So GBDT **fits a tree to the negative gradient**. The tree is the closest function in its class to the steepest-descent direction, and it also works on new $x$. The learning rate is the step size, and the per-leaf line search chooses how far to step.

**Negative gradients for common losses:**

| Loss | $L(y, F)$ | Pseudo-residual $-\partial L/\partial F$ |
| --- | --- | --- |
| Squared error | $\tfrac12 (y - F)^2$ | $y - F$: the ordinary residual |
| Log loss ($p = \sigma(F)$) | $-[y\log p + (1-y)\log(1-p)]$ | $y - p$ |
| Absolute error | $\lvert y - F \rvert$ | $\operatorname{sign}(y - F)$: robust to outliers; leaf value = median residual |
| Huber | quadratic near 0, linear beyond $\delta$ | residual clipped to $[-\delta, \delta]$ |

- "Fitting the residuals" is just the squared-error special case. The gradient view extends boosting to *any* differentiable loss: ranking, quantile, Poisson, custom.
- Compare with neural nets: gradient descent there updates *parameters*; boosting adds a new *function* at each step.
- AdaBoost turns out to be gradient boosting with the exponential loss $e^{-yF}$.

## Explain XGBoost's objective: the second-order approximation, the leaf weights and the split gain. {#xgboost-objective}
<!-- tags: trees, must-know | difficulty: hard -->

### Answer
**Regularized objective** at round $t$, with $T$ leaves and leaf weights $w_j$:

$$
\text{Obj}^{(t)} = \sum_i L\big(y_i, \hat y_i^{(t-1)} + f_t(x_i)\big) + \Omega(f_t), \qquad \Omega(f) = \gamma T + \tfrac12 \lambda \sum_{j=1}^{T} w_j^2
$$

**Second-order Taylor expansion** around the current prediction, with $g_i = \partial L/\partial \hat y$ and $h_i = \partial^2 L/\partial \hat y^2$:

$$
\text{Obj}^{(t)} \approx \sum_i \Big[g_i f_t(x_i) + \tfrac12 h_i f_t(x_i)^2\Big] + \Omega(f_t) + \text{const}
$$

**Group the samples by leaf.** For leaf $j$, with sample set $I_j$, write $G_j = \sum_{i \in I_j} g_i$ and $H_j = \sum_{i \in I_j} h_i$:

$$
\text{Obj} \approx \sum_{j=1}^{T}\Big[G_j w_j + \tfrac12 (H_j + \lambda) w_j^2\Big] + \gamma T
$$

Each leaf is an independent quadratic in $w_j$, so:

$$
w_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \text{Obj}^* = -\frac12 \sum_{j} \frac{G_j^2}{H_j + \lambda} + \gamma T
$$

**Split gain:** the score of the two children minus the score of the parent:

$$
\text{Gain} = \frac12\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma
$$

**Takeaways**
- **Newton step:** the second-order term gives curvature-aware leaf values and faster convergence than plain gradient boosting.
- **Custom losses:** any twice-differentiable loss plugs in by supplying $(g_i, h_i)$.
- **$\lambda$** shrinks leaf weights toward 0, which matters most in leaves with few samples or small $H$.
- **$\gamma$** is the minimum gain needed to keep a split, so it prunes the tree.
- **`min_child_weight`** is the minimum $H_j$ in a leaf. For log loss, $h = p(1-p)$, so confident leaves have a tiny hessian and would otherwise get huge, unstable weights.
- **Examples:**
  - MSE: $g = \hat y - y$ and $h = 1$, so $w^* = \frac{\sum (y_i - \hat y_i)}{n_j + \lambda}$, a shrunk mean residual.
  - Log loss: $g = p - y$ and $h = p(1-p)$.
- **XGBoost's other contributions:**
  - shrinkage and column subsampling;
  - a weighted quantile sketch (weighted by hessian) for proposing split candidates;
  - sparsity-aware split finding;
  - cache-aware column blocks.

## Compare XGBoost, LightGBM and CatBoost. {#xgboost-lightgbm-catboost}
<!-- tags: trees, must-know | difficulty: medium -->

### Answer
| | XGBoost | LightGBM | CatBoost |
| --- | --- | --- | --- |
| Tree growth | Level-wise (depth-wise) by default; `lossguide` optional | **Leaf-wise** (best-first): split the leaf with the largest gain; capped by `num_leaves` | **Oblivious (symmetric) trees**: the same split for every node at a level |
| Split finding | Exact or histogram (`hist` is the default since 2.0) | Histogram + **GOSS** + **EFB** | Histogram over quantized borders |
| Categorical features | One-hot, or native with `enable_categorical` | Native: categories sorted by gradient statistics | **Ordered target statistics** + automatic feature combinations |
| Distinctive idea | Regularized second-order objective, sparsity-aware splits | Speed on large data | **Ordered boosting** against prediction shift; strong defaults |
| Watch out for | Slower than LightGBM on large data | Leaf-wise trees overfit small data: limit `max_depth`, `min_data_in_leaf` | Slower training; fast inference |

**The ideas behind the names**
- **Leaf-wise growth:** for the same number of leaves it reaches lower loss than level-wise growth, but it builds deep, unbalanced trees.
- **GOSS (Gradient-based One-Side Sampling):**
  - keep the top $a\%$ of samples by $|g|$ (the ones still badly fit);
  - randomly sample $b\%$ of the rest, and up-weight those by $\frac{1-a}{b}$ so the gradient sums stay unbiased.
- **EFB (Exclusive Feature Bundling):** sparse features that are rarely non-zero together (e.g. one-hot columns) get merged into one feature with offset bins. This cuts the number of features.
- **Oblivious trees:**
  - A depth-$d$ tree is a lookup table indexed by $d$ binary tests, which makes inference very fast.
  - The symmetric structure also acts as a regularizer.
- **Ordered boosting / target statistics:**
  - Encoding a category with its mean target, or computing a sample's residual with a model that trained on that same sample, leaks its label.
  - CatBoost uses a random permutation of the data and computes both from *earlier* samples only.

**When to pick which**
- **LightGBM:** large datasets where training speed matters.
- **CatBoost:** many high-cardinality categorical features, or little time to tune.
- **XGBoost:** a mature ecosystem and wide deployment support.

With tuning, accuracy is usually close across all three.

## How does histogram-based split finding work, and why is it faster? {#histogram-split-finding}
<!-- tags: trees | difficulty: medium -->

### Answer
**Exact greedy split finding**
- For each feature, sort the node's values, then scan all $n-1$ thresholds while accumulating $G_L$ and $H_L$.
- Cost: $O(n \cdot d)$ per level, plus the sort (or memory for pre-sorted indices).
- Memory access is random, which is cache-unfriendly.

**Histogram method** (LightGBM, XGBoost `hist`)
1. **Once, before training:** bucket each feature into at most `max_bin` bins (default about 255) at quantile boundaries. Store each value as a small integer (uint8), which uses 4–8× less memory than floats.
2. **At each node, build a histogram:** for every sample, add its $g_i$ and $h_i$ to its bin. This is one sequential $O(n \cdot d)$ pass with a small constant.
3. **Scan the bins:** evaluate only the $B$ bin edges, which costs $O(B \cdot d)$ with $B \ll n$.

**Histogram subtraction:** parent histogram − small child's histogram = large child's histogram. So only the smaller child needs a full build, which roughly halves the work.

**Why it wins**
- Far fewer candidate thresholds.
- Compact, cache-friendly data.
- Easy to parallelize: threads or GPUs build histograms in parallel, and distributed workers exchange small histograms instead of raw data.
- Accuracy loss is minimal. The coarse thresholds even act as mild regularization.

**XGBoost's `approx` method** proposes candidate splits with a *weighted quantile sketch*, using the hessian $h_i$ as each sample's weight. The candidates come either once per tree (global) or at every split (local).

## How does XGBoost handle missing values? {#xgboost-missing-values}
<!-- tags: trees | difficulty: medium -->

### Answer
It uses **sparsity-aware split finding**, which learns a *default direction* for each split.

1. For a candidate split on feature $j$, scan only the samples where $x_j$ is present. Missing samples' totals come for free: node total minus present.
2. Compute the gain twice:
   - all missing samples go left: add $(G_{\text{miss}}, H_{\text{miss}})$ to the left child;
   - all missing samples go right: add them to the right child.
3. Keep the better direction and store it in the node. At prediction time, a missing value follows that default branch.

**Why this is good**
- **Missingness as signal:** if "no income reported" goes with high risk, the learned direction captures that. Mean imputation would blur it.
- **Speed:** cost is proportional to the number of *non-missing* entries, so it is very fast on sparse data (one-hot columns, bag-of-words).

**Pitfalls**
- **Sparse inputs:** in a sparse matrix (CSR), XGBoost treats absent entries, i.e. zeros, as *missing*. Dense input treats 0 as a value. The same data can therefore train different models depending on its format. Be consistent, or set `missing=` explicitly.
- **Missing at serving but not in training:** if a feature was never missing in training, the default direction was never learned and is arbitrary. This is a training–serving skew risk.
- **Missingness drift:** if the cause of missing values changes in production (e.g. a logging bug), the learned direction becomes wrong. Monitor the missing rate per feature.

**Other libraries**
- LightGBM does the same (`use_missing`, `zero_as_missing`).
- CatBoost treats missing values as min or max by default.
- scikit-learn's `HistGradientBoosting*` also learns the direction.

## What are the key GBDT hyperparameters, and how do you tune them? {#gbdt-hyperparameters}
<!-- tags: trees, must-know | difficulty: medium -->

### Answer
**The groups (XGBoost name / LightGBM name)**

| Group | Parameters | Effect |
| --- | --- | --- |
| Boosting | `learning_rate` ($\eta$), `n_estimators` | Trade off against each other: a lower $\eta$ with more trees usually generalizes better but trains slower. Set the tree count with **early stopping** |
| Tree complexity | `max_depth` (3–8) / `num_leaves` (keep it below $2^{d}$ for depth $d$); `min_child_weight` / `min_data_in_leaf`; `gamma` / `min_split_gain` | The main bias–variance knobs. For LightGBM, `num_leaves` matters most |
| Randomness | `subsample` / `bagging_fraction` (0.5–1); `colsample_bytree` / `feature_fraction` (0.5–1) | Lower the correlation between trees and speed up training |
| Regularization | `reg_lambda` (L2 on leaf weights), `reg_alpha` (L1) | Shrink leaf values; help with noisy data and small leaves |
| Imbalance | `scale_pos_weight` ≈ #neg/#pos | Boosts recall, but distorts probabilities; recalibrate, or tune the threshold instead |

**A practical tuning order**
1. Set a fairly high learning rate (0.1) and use early stopping (e.g. 50 rounds) on a validation set.
2. Tune tree complexity: `max_depth` / `num_leaves` and `min_child_weight`.
3. Tune sampling: `subsample` and `colsample_bytree`.
4. Tune regularization: `lambda`, `alpha`, `gamma`.
5. Lower the learning rate (0.01–0.05) and let early stopping raise the tree count, for the final model.

Search these with random search or Bayesian optimization (Optuna) rather than a grid.

**Diagnosing**
- A large train–validation gap means overfitting: lower depth or leaves, raise `min_child_weight`, add subsampling or regularization.
- Both errors high means underfitting: allow deeper trees, more rounds, or a higher learning rate.

**Gotchas**
- Use a time-based or grouped validation split when the data needs one.
- Early stopping on the test set leaks it. Use a separate validation set.
- Match `eval_metric` to the business metric (AUC, log loss, NDCG).

## Boosting is sequential. How do GBDT libraries parallelize training? {#gbdt-parallelization}
<!-- tags: trees | difficulty: medium -->

### Answer
The rounds really are sequential: tree $m$ needs the gradients from trees $1..m-1$. The parallelism is **inside** each tree, mostly in finding splits.

**On one machine (multithreading, GPU)**
- **Feature-parallel:** threads evaluate different features' best splits at the same time, then take the best overall.
- **Parallel histogram building:** split the rows across threads. Each thread builds partial histograms, which are then summed. GPUs build them with atomic adds over millions of rows.
- **XGBoost's column blocks:** data is stored once, sorted by column, in compressed blocks that every tree reuses. This enables parallel per-feature scans and *out-of-core* training.
- Gradient and hessian computation, and prediction updates, are trivially parallel across rows.

**Distributed** (XGBoost on Spark or Dask, LightGBM)
- **Data-parallel:**
  - Each worker holds a shard of the rows and builds local histograms.
  - An **all-reduce** sums the histograms; LightGBM uses reduce-scatter so each worker handles some features.
  - Every worker then finds the same best split.
  - Communication is $O(\text{bins} \times \text{features})$, independent of $n$.
- **Feature-parallel:** each worker holds all rows but only some features. It finds its best local split and broadcasts it. This is good for wide but short data.
- **Voting-parallel** (LightGBM):
  - Each worker votes for its locally best top-$k$ features.
  - Histograms are aggregated only for the winning features.
  - This cuts communication when there are many features.

**Inference** parallelizes across both rows and trees, since a prediction is just a sum.

Random forests, by contrast, are embarrassingly parallel across trees.

## When do GBDTs beat neural networks on tabular data, and when do neural nets win? {#gbdt-vs-neural-nets-tabular}
<!-- tags: trees | difficulty: medium -->

### Answer
**GBDT usually wins on typical tabular data** (up to millions of rows, heterogeneous columns). Benchmarks such as Grinsztajn et al., 2022, "Why do tree-based models still outperform deep learning on tabular data?", give these reasons:
- **Irregular targets:** tabular targets are often non-smooth functions of the features, with thresholds and interactions. Trees model them directly; neural nets are biased toward smooth functions.
- **Robust to uninformative features:** splits simply ignore them, while an MLP's performance degrades.
- **Each column means something:** trees aren't rotation-invariant, which suits columns that each mean something. MLPs mix all features together from the first layer.
- **Little preprocessing:** no scaling; missing values and mixed types are handled natively.
- **Cheap:** fast to train and tune on CPUs, strong defaults, and interpretable (SHAP).

**Neural nets win when**
- **The data is huge** and keeps arriving. Neural nets keep improving with scale and support online or incremental updates.
- **Inputs are unstructured or mixed:** text, images, sequences or graphs alongside tabular features, learned end to end.
- **There are high-cardinality IDs:** users, items, ads. Learned embeddings capture similarity, which is why large-scale recommender and CTR systems moved from GBDT to deep models.
- **You need multi-task learning, transfer or pre-training,** or embeddings to reuse downstream, e.g. two-tower retrieval.
- **The model must be differentiable** inside a larger system.

**Recent developments**
- Tabular deep models (FT-Transformer, TabM) are competitive with tuning.
- Tabular foundation models such as **TabPFN** do very well on *small* datasets (up to about 10k rows) without training.
- GBDT is still the default strong baseline.

**In practice**
- Start with GBDT.
- Ensembles of GBDT and a neural net often beat either one alone.
- In ranking systems, GBDT outputs or leaf indices are sometimes fed into a neural net or a linear model as features.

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
- **Sigmoid**, range $(0, 1)$
  - $\sigma(x) = \dfrac{1}{1+e^{-x}}$
  - $\sigma'(x) = \sigma(x)\big(1-\sigma(x)\big) \le 0.25$
- **Tanh**, range $(-1, 1)$
  - $\tanh x = \dfrac{e^x - e^{-x}}{e^x + e^{-x}} = 2\sigma(2x) - 1$
  - $\tanh' x = 1 - \tanh^2 x \le 1$
- **ReLU**, range $[0, \infty)$
  - $f(x) = \max(0, x)$
  - $f'(x) = \mathbb 1[x > 0]$ (by convention $0$ at $x = 0$, where it isn't differentiable)
- **Leaky ReLU**, range $(-\infty, \infty)$, with $\alpha \approx 0.01$
  - $f(x) = \max(\alpha x, x)$
  - $f'(x) = 1$ if $x > 0$, else $\alpha$
- **GELU**, range $\approx [-0.17, \infty)$
  - $f(x) = x\,\Phi(x)$, often computed as $\tfrac12 x\big(1 + \tanh[\sqrt{2/\pi}\,(x + 0.044715x^3)]\big)$
  - $f'(x) = \Phi(x) + x\,\varphi(x)$
  - $\Phi$ and $\varphi$ are the standard normal CDF and PDF.
- **SiLU / Swish**, range $\approx [-0.28, \infty)$
  - $f(x) = x\,\sigma(x)$
  - $f'(x) = \sigma(x)\big(1 + x(1-\sigma(x))\big)$

<img src="img/activations.svg" alt="Plots of sigmoid, tanh, ReLU, Leaky ReLU, GELU and SiLU on x from −4 to 4">

<img src="img/activation-derivatives.svg" alt="Plots of the derivatives of the same activation functions">

**Why each one**
- **Sigmoid**
  - It saturates: $\sigma'$ is at most $0.25$ and goes to 0 for large $|x|$.
  - So each layer shrinks the backpropagated gradient by at least 4×, and deep sigmoid networks suffer vanishing gradients.
  - Its outputs are all positive (not zero-centered), so a neuron's weight gradients share the same sign, which makes updates zigzag.
  - Use it for binary outputs and for gates (LSTM, GLU).
- **Tanh**
  - Zero-centered, with a gradient of $1$ at the origin.
  - It still saturates at both ends.
  - Used in RNN and LSTM cells.
- **ReLU**
  - Cheap to compute.
  - Its gradient is exactly $1$ for $x > 0$, so there's no saturation on that side, and it gives sparse activations.
  - The downside is **dying ReLU**: a unit whose input stays negative gets zero gradient and never recovers. A large learning rate or a bad bias update can cause this.
  - Use He initialization.
- **Leaky ReLU / PReLU:** a small negative slope ($\alpha$ fixed, or learned in PReLU) keeps some gradient flowing, which fixes dying units.
- **GELU and SiLU**
  - Smooth versions of ReLU: the input is weighted by how likely it is to be positive ($\Phi(x)$ or $\sigma(x)$) instead of gated hard.
  - They are **non-monotonic**: there's a small dip below 0 for negative $x$, at about $x = -0.75$ for GELU and $x = -1.28$ for SiLU.
  - Their derivative is non-zero for negative inputs and slightly overshoots 1 (about 1.13 for GELU and 1.10 for SiLU).
  - GELU is used in BERT and GPT-2/3. SiLU is used in Llama-style models through **SwiGLU**: $\text{FFN}(x) = \big(\text{SiLU}(xW_1) \odot xW_3\big)W_2$.

**Why non-linearity at all:** without it, any stack of linear layers collapses into a single linear map, $W_2(W_1 x) = (W_2W_1)x$.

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
