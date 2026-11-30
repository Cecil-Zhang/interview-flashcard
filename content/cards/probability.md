---
domain: Probability
tags: [probability]
---

# Probability & Statistics

## State Bayes' theorem and apply it to a medical test. {#bayes-theorem-medical-test}
<!-- tags: must-know | difficulty: easy -->

A disease affects 1% of people. A test detects it 99% of the time and gives a false positive 5% of the time. You test positive. What's the probability you have the disease?

### Answer
$$
P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}
$$

Let $D$ = has the disease, $+$ = positive test:

$$
P(D \mid +) = \frac{0.99 \times 0.01}{0.99 \times 0.01 + 0.05 \times 0.99} = \frac{0.0099}{0.0594} \approx 16.7\%
$$

Most positives are false positives because the disease is rare: the **base rate** dominates. The same reasoning explains why precision collapses for rare classes even with a good classifier.

## What's the difference between independent and uncorrelated? {#independence-vs-uncorrelated}
<!-- tags: must-know | difficulty: medium -->

### Answer
- **Independent:** $P(X, Y) = P(X)\,P(Y)$; knowing one tells you nothing about the other.
- **Uncorrelated:** $\operatorname{Cov}(X, Y) = 0$; no *linear* relationship.

Independent implies uncorrelated, but not the other way around.

Counterexample: $X \sim \text{Uniform}(-1, 1)$ and $Y = X^2$. Then $\operatorname{Cov}(X, Y) = \mathbb{E}[X^3] - \mathbb{E}[X]\,\mathbb{E}[X^2] = 0$, yet $Y$ is completely determined by $X$.

Exception: for jointly Gaussian variables, uncorrelated does imply independent.

## What are the key properties of expectation and variance? {#expectation-variance-properties}
<!-- difficulty: easy -->

### Answer
- $\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$, always, even if dependent.
- $\operatorname{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$.
- $\operatorname{Var}(aX + b) = a^2 \operatorname{Var}(X)$.
- $\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y)$, which reduces to the sum when $X, Y$ are uncorrelated.
- $\mathbb{E}[XY] = \mathbb{E}[X]\,\mathbb{E}[Y]$ if $X, Y$ are independent.
- Law of total expectation: $\mathbb{E}[X] = \mathbb{E}\big[\mathbb{E}[X \mid Y]\big]$.

So the average of $n$ i.i.d. variables has variance $\sigma^2 / n$: averaging reduces noise, which is the idea behind ensembling and mini-batch gradient estimates.

## Describe the common probability distributions and when each is used. {#common-distributions}
<!-- tags: must-know | difficulty: medium -->

### Answer
| Distribution | Models | Mean | Variance |
| --- | --- | --- | --- |
| Bernoulli($p$) | one yes/no trial (a click) | $p$ | $p(1-p)$ |
| Binomial($n, p$) | number of successes in $n$ trials | $np$ | $np(1-p)$ |
| Geometric($p$) | trials until the first success | $1/p$ | $(1-p)/p^2$ |
| Poisson($\lambda$) | count of events in a fixed interval | $\lambda$ | $\lambda$ |
| Exponential($\lambda$) | waiting time between Poisson events | $1/\lambda$ | $1/\lambda^2$ |
| Uniform($a, b$) | equally likely values | $(a+b)/2$ | $(b-a)^2/12$ |
| Normal($\mu, \sigma^2$) | sums of many small effects | $\mu$ | $\sigma^2$ |

Links: Poisson approximates Binomial when $n$ is large and $p$ small (with $\lambda = np$); the exponential is **memoryless**, as is the geometric. In ML, cross-entropy loss is the negative log-likelihood of a Bernoulli (binary) or categorical (multi-class) model, and MSE is the negative log-likelihood of a Gaussian.

## What is the Central Limit Theorem? {#central-limit-theorem}
<!-- tags: must-know | difficulty: easy -->

### Answer
For i.i.d. variables with mean $\mu$ and finite variance $\sigma^2$, the sample mean is approximately normal for large $n$, *whatever the original distribution*:

$$
\bar X_n \approx \mathcal{N}\!\left(\mu, \frac{\sigma^2}{n}\right), \qquad \frac{\bar X_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1)
$$

Why it matters:
- It justifies confidence intervals and z-tests on means, e.g. the conversion rate in an A/B test.
- The standard error shrinks like $1/\sqrt{n}$, so halving the error needs 4× the data.
- It fails for heavy-tailed distributions with infinite variance (e.g. Cauchy).

## What's the difference between the Law of Large Numbers and the CLT? {#lln-vs-clt}
<!-- difficulty: medium -->

### Answer
- **Law of Large Numbers:** the sample mean *converges* to the true mean, $\bar X_n \to \mu$ as $n \to \infty$. It tells you *where* the mean goes.
- **Central Limit Theorem:** describes the *shape and spread* of the fluctuations around $\mu$: approximately normal with standard deviation $\sigma / \sqrt{n}$.

LLN says Monte Carlo estimates and empirical risk converge; CLT says how fast and lets you put error bars on them.

## Compare maximum likelihood (MLE) and maximum a posteriori (MAP) estimation. {#mle-vs-map}
<!-- tags: must-know | difficulty: medium -->

### Answer
$$
\hat\theta_{\text{MLE}} = \arg\max_\theta\ \log P(D \mid \theta)
$$

$$
\hat\theta_{\text{MAP}} = \arg\max_\theta\ \log P(D \mid \theta) + \log P(\theta)
$$

MAP adds a **prior** over the parameters. This is exactly regularization:
- Gaussian prior $\theta \sim \mathcal{N}(0, \tau^2)$ adds $-\frac{1}{2\tau^2}\|\theta\|_2^2$, which is **L2 / ridge**.
- Laplace prior adds $-\frac{1}{b}\|\theta\|_1$, which is **L1 / lasso**.

With lots of data the likelihood dominates and MAP approaches MLE. With little data the prior prevents overfitting (e.g. MLE of a coin that landed heads 3/3 times says $p = 1$; a Beta prior pulls it back).

Both are point estimates; full Bayesian inference keeps the whole posterior distribution.

## Derive the MLE for the mean and variance of a Gaussian. {#mle-gaussian-derivation}
<!-- difficulty: medium -->

### Answer
Log-likelihood for i.i.d. samples $x_1, \dots, x_n$:

$$
\ell(\mu, \sigma^2) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^n (x_i - \mu)^2
$$

Setting the derivatives to zero:

$$
\hat\mu = \frac{1}{n}\sum_i x_i, \qquad \hat\sigma^2 = \frac{1}{n}\sum_i (x_i - \hat\mu)^2
$$

Note that $\hat\sigma^2$ divides by $n$, so it is **biased** (it underestimates the variance); the unbiased estimator divides by $n - 1$.

Takeaway: maximizing a Gaussian likelihood in $\mu$ is the same as minimizing squared error, which is why MSE regression assumes Gaussian noise.

## A family has two children and at least one is a boy. What's the probability both are boys? {#two-child-problem}
<!-- difficulty: easy -->

### Answer
Equally likely families: BB, BG, GB, GG. Conditioning on "at least one boy" removes GG, leaving BB, BG, GB.

$$
P(\text{BB} \mid \text{at least one boy}) = \frac{1}{3}
$$

If instead you're told "the **older** child is a boy", only BB and BG remain, so the answer is $\frac{1}{2}$. The exact conditioning information matters.

## What is the expected number of fair coin flips to get two heads in a row? {#expected-flips-hh}
<!-- difficulty: medium -->

### Answer
Use states. Let $E_0$ be the expected flips from scratch and $E_1$ after one head:

$$
E_0 = 1 + \tfrac{1}{2}E_1 + \tfrac{1}{2}E_0, \qquad E_1 = 1 + \tfrac{1}{2}\cdot 0 + \tfrac{1}{2}E_0
$$

Solving gives $E_1 = 4$ and $E_0 = \mathbf{6}$.

For comparison, HT takes only 4 flips on average: after an H you're never "set back". In general, $n$ heads in a row takes $2^{n+1} - 2$ flips. This first-step state technique solves most "expected time until" questions.

## How many draws do you need on average to collect all n coupons? {#coupon-collector}
<!-- difficulty: medium -->

### Answer
After collecting $k$ distinct coupons, each draw is new with probability $\frac{n-k}{n}$, so waiting for the next new one is geometric with mean $\frac{n}{n-k}$. Summing:

$$
\mathbb{E}[T] = \sum_{k=0}^{n-1} \frac{n}{n-k} = n \sum_{i=1}^{n} \frac{1}{i} = n H_n \approx n \ln n
$$

E.g. a 6-sided die needs about $6 \times 2.45 = 14.7$ rolls to see every face. This shows up when estimating how many samples you need to see every class or every item at least once.

## How do you sample k items uniformly from a stream of unknown length? {#reservoir-sampling}
<!-- tags: ml-code | difficulty: medium -->

### Answer
**Reservoir sampling:** keep the first $k$ items; for the $i$-th item ($i > k$), replace a uniformly random slot with probability $k/i$.

```python
import random

def reservoir_sample(stream, k):
    reservoir = []
    for i, item in enumerate(stream, start=1):
        if i <= k:
            reservoir.append(item)
        else:
            j = random.randint(1, i)    # uniform in [1, i]
            if j <= k:
                reservoir[j - 1] = item
    return reservoir
```

Why it's uniform: item $i$ enters with probability $k/i$ and survives each later step $j$ with probability $1 - \frac{1}{j}$; the product telescopes to $k/n$. It uses $O(k)$ memory in one pass, which suits log sampling and data pipelines.

## What's the difference between covariance and correlation? {#covariance-correlation}
<!-- difficulty: easy -->

### Answer
$$
\operatorname{Cov}(X, Y) = \mathbb{E}\big[(X - \mu_X)(Y - \mu_Y)\big], \qquad \rho = \frac{\operatorname{Cov}(X, Y)}{\sigma_X \sigma_Y}
$$

- Covariance depends on units and scale; correlation is unitless and lies in $[-1, 1]$.
- $\rho = \pm 1$ means a perfect linear relationship; $\rho = 0$ means no *linear* relationship (there may still be a non-linear one).
- Pearson correlation is sensitive to outliers; Spearman (rank) correlation captures monotonic relationships and is more robust.

In ML, highly correlated features cause multicollinearity in linear models (unstable coefficients) and redundancy that PCA can remove.

## Explain entropy, cross-entropy and KL divergence. {#entropy-cross-entropy-kl}
<!-- tags: must-know, ml-basics | difficulty: medium -->

### Answer
$$
H(p) = -\sum_x p(x)\log p(x)
$$

**Entropy** is the average uncertainty (bits needed to encode samples from $p$). It is maximized by the uniform distribution.

$$
H(p, q) = -\sum_x p(x)\log q(x), \qquad D_{\text{KL}}(p \,\|\, q) = \sum_x p(x)\log\frac{p(x)}{q(x)} = H(p, q) - H(p)
$$

- **Cross-entropy** is the cost of encoding $p$ using a code built for $q$.
- **KL divergence** is the extra cost. It is $\ge 0$, zero only when $p = q$, and **not symmetric**.

Why ML uses it: with labels $p$ fixed, minimizing cross-entropy equals minimizing KL to the true distribution, which equals maximizing likelihood. Asymmetry matters in practice: forward KL $D(p\|q)$ is mean-seeking (covers all modes), reverse KL $D(q\|p)$ is mode-seeking, as in variational inference. KL also appears as the VAE regularizer and the RLHF penalty keeping a policy close to the reference model.

## Explain p-values, Type I and Type II errors, and statistical power. {#p-value-type-errors}
<!-- tags: must-know, ml-system-design | difficulty: medium -->

### Answer
- **p-value:** the probability, *assuming the null hypothesis is true*, of seeing a result at least as extreme as observed. It is **not** the probability that the null is true.
- **Type I error (false positive):** rejecting a true null. Its rate is the significance level $\alpha$, often 0.05.
- **Type II error (false negative):** failing to reject a false null, with rate $\beta$.
- **Power** $= 1 - \beta$: the chance of detecting a real effect; commonly targeted at 0.8.

Power rises with sample size, effect size and $\alpha$. In A/B testing, decide the sample size *before* the test from the minimum detectable effect, don't stop early when it looks significant ("peeking" inflates false positives), and correct for multiple comparisons when testing many metrics.

## How do you sample from an arbitrary distribution using only a uniform random generator? {#inverse-transform-sampling}
<!-- difficulty: hard -->

### Answer
**Inverse transform sampling:** if $U \sim \text{Uniform}(0, 1)$ and $F$ is the target CDF, then $X = F^{-1}(U)$ has distribution $F$.

Example, exponential: $F(x) = 1 - e^{-\lambda x}$, so $X = -\frac{1}{\lambda}\ln(1 - U)$.

Example, discrete: build the cumulative probabilities, draw $U$, and binary-search the first bucket whose cumulative probability exceeds $U$ ($O(\log n)$; the alias method gets $O(1)$).

When $F^{-1}$ has no closed form:
- **Rejection sampling:** sample from an easy proposal and accept with probability proportional to the density ratio.
- **Box–Muller** for normals.
- **MCMC** for high-dimensional or unnormalized densities.

## Why does the sample variance divide by n − 1? {#bessel-correction}
<!-- difficulty: medium -->

### Answer
Deviations are measured from the *sample* mean $\bar x$, which is fitted to the same data, so they're systematically smaller than deviations from the true mean. One can show

$$
\mathbb{E}\Big[\sum_i (x_i - \bar x)^2\Big] = (n - 1)\sigma^2
$$

so dividing by $n - 1$ makes the estimator **unbiased** (Bessel's correction). Intuitively, estimating $\bar x$ uses up one **degree of freedom**.

The MLE divides by $n$: it's biased but has lower variance. The difference vanishes for large $n$.

## Explain the Monty Hall problem. {#monty-hall}
<!-- difficulty: easy -->

### Answer
There are three doors, one with a car. You pick one; the host, who knows where the car is, opens a different door with a goat and offers a switch.

**Always switch: it wins with probability 2/3.**

Your first pick is right with probability $1/3$, and the host's reveal doesn't change that. The remaining $2/3$ probability moves entirely to the other unopened door, because the host is *forced* to avoid the car.

If the host opened a door at random and happened to show a goat, switching would only be 1/2. The host's knowledge is what makes the reveal informative.
