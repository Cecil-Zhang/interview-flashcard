---
domain: Linear Algebra
tags: [linear-algebra]
---

# Linear Algebra

Anything before the first `##` heading is ignored by the app, so this space can hold notes.

## What is the norm of a vector {#what-is-the-norm-of-a-vector}
<!-- tags: must-know | difficulty: easy -->

### Answer
$\|\vec{a}\|_2=\sqrt{a_1^2+\cdots+a_n^2}=\sqrt{\vec{a}\cdot\vec{a}}$ is called the length of a vector.

## What does the dot product measure, and how does it relate to cosine similarity? {#dot-product-cosine-similarity}
<!-- tags: vector, must-know | difficulty: easy -->

### Answer
$$
a \cdot b = \sum_i a_i b_i = \|a\|\,\|b\|\cos\theta
$$

- It measures how much two vectors point in the same direction, scaled by their lengths.
- $a \cdot b = 0$ means the vectors are **orthogonal**.
- **Cosine similarity** removes the length: $\cos\theta = \dfrac{a \cdot b}{\|a\|\,\|b\|} \in [-1, 1]$.

In ML, cosine similarity compares embeddings when only direction (meaning) matters, not magnitude (e.g. document length). If embeddings are L2-normalized, dot product and cosine similarity are identical, which is why retrieval systems often normalize and then use fast inner-product search.

## Compare the L1, L2 and L∞ norms. {#vector-norms-l1-l2}
<!-- tags: vector | difficulty: medium -->

### Answer
| Norm | Formula | Unit ball (2-D) |
| --- | --- | --- |
| L1 | sum of absolute values | diamond |
| L2 | square root of sum of squares | circle |
| L∞ | largest absolute value | square |

$$
\|x\|_1 = \sum_i |x_i|, \qquad \|x\|_2 = \sqrt{\textstyle\sum_i x_i^2}, \qquad \|x\|_\infty = \max_i |x_i|
$$

In general $\|x\|_p = \left(\sum_i |x_i|^p\right)^{1/p}$, and $\|x\|_\infty \le \|x\|_2 \le \|x\|_1$.

**ML relevance:** L1 penalties produce sparse weights (the diamond's corners lie on the axes), L2 penalties shrink all weights smoothly. L1 distance is also more robust to outliers than squared L2.

## What is the rank of a matrix? {#matrix-rank}
<!-- tags: must-know | difficulty: easy -->

### Answer
The **rank** is the number of linearly independent columns, which always equals the number of linearly independent rows. Equivalently, it is the dimension of the column space, or the number of non-zero singular values.

- An $m \times n$ matrix has $\operatorname{rank} \le \min(m, n)$; **full rank** means equality.
- A square matrix is invertible if and only if it is full rank.
- An outer product $u v^\top$ has rank 1, and $\operatorname{rank}(AB) \le \min(\operatorname{rank} A, \operatorname{rank} B)$.

**ML relevance:** low rank means the data or weights have redundancy. LoRA, matrix factorization for recommendations and PCA all exploit low-rank structure.

## What are linear independence, span and a basis? {#linear-independence-basis}
<!-- difficulty: easy -->

### Answer
- **Linearly independent:** no vector in the set can be written as a combination of the others; $\sum_i c_i v_i = 0$ only when every $c_i = 0$.
- **Span:** the set of all linear combinations of the vectors.
- **Basis:** a linearly independent set that spans the space. Every basis of a space has the same size, called the **dimension**.

Example: $(1,0)$ and $(0,1)$ form a basis of $\mathbb{R}^2$; adding $(1,1)$ keeps the span but breaks independence.

## What are eigenvalues and eigenvectors, and how do you find them? {#eigenvalues-eigenvectors}
<!-- tags: must-know | difficulty: medium -->

### Answer
For a square matrix $A$, a non-zero vector $v$ is an **eigenvector** with **eigenvalue** $\lambda$ if

$$
A v = \lambda v
$$

so $A$ only stretches $v$ (by $\lambda$) without changing its direction.

To find them, solve the characteristic equation $\det(A - \lambda I) = 0$ for $\lambda$, then solve $(A - \lambda I)v = 0$ for each $v$. In practice numerical libraries use iterative methods (QR algorithm, power iteration).

Useful facts:
- $\sum_i \lambda_i = \operatorname{tr}(A)$ and $\prod_i \lambda_i = \det(A)$.
- Symmetric matrices have real eigenvalues and orthogonal eigenvectors.

**ML relevance:** PCA directions, PageRank, spectral clustering, and analyzing the Hessian (curvature) of a loss.

## What is eigendecomposition, and when does it exist? {#eigendecomposition-spectral-theorem}
<!-- difficulty: medium -->

### Answer
If $A \in \mathbb{R}^{n \times n}$ has $n$ linearly independent eigenvectors, it can be **diagonalized**:

$$
A = Q \Lambda Q^{-1}
$$

where the columns of $Q$ are eigenvectors and $\Lambda$ is diagonal with the eigenvalues.

**Spectral theorem:** if $A$ is real and symmetric, the eigenvectors can be chosen orthonormal, so

$$
A = Q \Lambda Q^\top, \qquad Q^\top Q = I
$$

Not every matrix is diagonalizable, e.g. $\begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}$ has only one independent eigenvector. SVD, by contrast, exists for every matrix.

A handy consequence: $A^k = Q \Lambda^k Q^{-1}$, so powers of $A$ are cheap once it is decomposed.

## What is the singular value decomposition (SVD)? {#svd}
<!-- tags: must-know | difficulty: medium -->

### Answer
Every real $m \times n$ matrix factors as

$$
A = U \Sigma V^\top
$$

- $U$ ($m \times m$) and $V$ ($n \times n$) are orthogonal: their columns are the left and right singular vectors.
- $\Sigma$ is diagonal with **singular values** $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$.

Relation to eigendecomposition: $A^\top A = V \Sigma^2 V^\top$ and $A A^\top = U \Sigma^2 U^\top$, so singular values are square roots of the eigenvalues of $A^\top A$.

Uses: PCA, low-rank approximation and compression, the pseudo-inverse, latent semantic analysis, recommendation matrix factorization, and measuring conditioning ($\sigma_{\max} / \sigma_{\min}$).

## How does PCA work, in linear-algebra terms? {#pca-linear-algebra}
<!-- tags: must-know, ml-basics | difficulty: medium -->

### Answer
PCA finds orthogonal directions of maximum variance.

1. Center the data: subtract the mean of each feature (and usually standardize).
2. Compute the covariance matrix $C = \frac{1}{n-1} X^\top X$.
3. Eigendecompose $C = Q \Lambda Q^\top$. The eigenvectors are the **principal components**, the eigenvalues are the variance along each.
4. Project onto the top $k$ components: $Z = X Q_k$.

Equivalently, take the SVD of the centered data $X = U \Sigma V^\top$: the principal components are the columns of $V$, and the variances are $\sigma_i^2 / (n-1)$. SVD is preferred numerically because it never forms $X^\top X$.

Choose $k$ by explained variance, e.g. keep enough components for 95%: $\sum_{i \le k} \lambda_i \big/ \sum_i \lambda_i$.

Limitations: only linear structure, sensitive to feature scale and outliers, and components can be hard to interpret.

## What is a positive (semi-)definite matrix, and where does it appear in ML? {#positive-definite}
<!-- difficulty: medium -->

### Answer
A symmetric matrix $A$ is
- **positive definite (PD)** if $x^\top A x > 0$ for all $x \ne 0$, equivalently all eigenvalues are $> 0$;
- **positive semi-definite (PSD)** if $x^\top A x \ge 0$, equivalently all eigenvalues are $\ge 0$.

Where it shows up:
- **Covariance matrices are PSD**, since $x^\top \Sigma x = \operatorname{Var}(x^\top X) \ge 0$.
- **Kernel (Gram) matrices** must be PSD for a valid kernel.
- **Convexity:** a twice-differentiable function is convex if and only if its Hessian is PSD everywhere; a PD Hessian at a critical point means a strict local minimum.
- **Cholesky decomposition** $A = L L^\top$ exists for PD matrices, used to sample from multivariate Gaussians.

## What does the determinant tell you? {#determinant-meaning}
<!-- difficulty: easy -->

### Answer
Geometrically, $|\det A|$ is the factor by which $A$ scales volume; the sign says whether orientation is flipped.

- $\det A = 0$ means $A$ squashes space into a lower dimension: it is singular, not invertible, and has linearly dependent columns.
- $\det(AB) = \det A \det B$, $\det(A^\top) = \det A$, and $\det(A^{-1}) = 1/\det A$.
- $\det A$ equals the product of the eigenvalues.

**ML relevance:** the multivariate Gaussian density contains $\det \Sigma$, and normalizing flows use the log-determinant of the Jacobian for the change of variables.

## How do you solve least squares, and what is the normal equation? {#least-squares-normal-equation}
<!-- tags: must-know | difficulty: medium -->

### Answer
Least squares minimizes $\|Xw - y\|_2^2$. Setting the gradient $2X^\top(Xw - y)$ to zero gives the **normal equation**

$$
X^\top X\, w = X^\top y \quad\Longrightarrow\quad w = (X^\top X)^{-1} X^\top y
$$

when $X^\top X$ is invertible (columns of $X$ linearly independent).

In practice:
- Don't invert explicitly. Use a QR decomposition or SVD, which are more numerically stable; forming $X^\top X$ squares the condition number.
- If $X^\top X$ is singular or ill-conditioned, use the **pseudo-inverse** $w = X^{+} y$ or ridge regression, $w = (X^\top X + \lambda I)^{-1} X^\top y$.
- For very large data, use gradient descent instead: the closed form costs $O(nd^2 + d^3)$.

## What is the condition number of a matrix, and why does it matter? {#condition-number}
<!-- difficulty: hard -->

### Answer
$$
\kappa(A) = \|A\|\,\|A^{-1}\| = \frac{\sigma_{\max}}{\sigma_{\min}}
$$

It measures how much relative errors in the input can be amplified in the solution of $Ax = b$. Roughly, you lose $\log_{10} \kappa$ digits of precision. A singular matrix has $\kappa = \infty$.

**ML relevance:**
- Highly correlated features make $X^\top X$ ill-conditioned, so linear-regression coefficients become unstable. Ridge regularization fixes this by adding $\lambda$ to every eigenvalue.
- For optimization, an ill-conditioned Hessian makes gradient descent zig-zag along narrow valleys. Feature scaling, normalization layers, momentum and adaptive optimizers (Adam) all help.

## What are the properties of an orthogonal matrix? {#orthogonal-matrix}
<!-- difficulty: easy -->

### Answer
A square matrix $Q$ is orthogonal if $Q^\top Q = Q Q^\top = I$, so $Q^{-1} = Q^\top$.

- Its columns (and rows) form an orthonormal basis.
- It preserves lengths and angles: $\|Qx\| = \|x\|$, so it represents a rotation or reflection.
- $\det Q = \pm 1$, and all eigenvalues have absolute value 1.
- Its condition number is 1, which makes it numerically ideal.

**ML relevance:** the $U$ and $V$ factors of SVD, PCA bases, orthogonal weight initialization for RNNs, and rotary position embeddings (RoPE), which apply rotations to queries and keys.

## What are the key properties of the trace? {#trace-properties}
<!-- difficulty: medium -->

### Answer
$\operatorname{tr}(A) = \sum_i A_{ii}$, for square $A$.

- **Linear:** $\operatorname{tr}(A + B) = \operatorname{tr}A + \operatorname{tr}B$ and $\operatorname{tr}(cA) = c \operatorname{tr}A$.
- **Cyclic:** $\operatorname{tr}(ABC) = \operatorname{tr}(BCA) = \operatorname{tr}(CAB)$, but not arbitrary reordering.
- **Sum of eigenvalues:** $\operatorname{tr}(A) = \sum_i \lambda_i$.
- **Frobenius norm:** $\|A\|_F^2 = \operatorname{tr}(A^\top A) = \sum_{ij} A_{ij}^2 = \sum_i \sigma_i^2$.
- A scalar equals its own trace, which is a common trick: $x^\top A x = \operatorname{tr}(A x x^\top)$. This is how the expected value of a quadratic form is derived: $\mathbb{E}[x^\top A x] = \operatorname{tr}(A \Sigma) + \mu^\top A \mu$.

## What is the best low-rank approximation of a matrix, and how does it relate to LoRA? {#low-rank-approximation}
<!-- tags: must-know | difficulty: hard -->

### Answer
**Eckart–Young theorem:** keeping only the top $k$ singular values of the SVD gives the best rank-$k$ approximation in both Frobenius and spectral norm:

$$
A_k = \sum_{i=1}^{k} \sigma_i u_i v_i^\top, \qquad \|A - A_k\|_F = \sqrt{\textstyle\sum_{i>k} \sigma_i^2}
$$

Storage drops from $mn$ to $k(m + n + 1)$.

**LoRA** applies the same idea to fine-tuning: the weight update is assumed to be low rank, so instead of learning a full $\Delta W \in \mathbb{R}^{d \times d}$ it learns

$$
\Delta W = B A, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times d},\ r \ll d
$$

That trains $2dr$ parameters instead of $d^2$. $B$ is initialized to zero so training starts from the pretrained model, and $BA$ can be merged into $W$ after training, adding no inference latency.

## What are the gradients of common matrix expressions? {#matrix-calculus-gradients}
<!-- tags: ml-basics | difficulty: medium -->

### Answer
With $x$ a vector and $A$ a matrix (denominator layout):

| Expression | Gradient with respect to $x$ |
| --- | --- |
| $a^\top x$ | $a$ |
| $x^\top x$ | $2x$ |
| $x^\top A x$ | $(A + A^\top)x$, which is $2Ax$ if $A$ is symmetric |
| $Ax$ | Jacobian is $A$ |

For least squares, $\nabla_w \|Xw - y\|^2 = 2X^\top(Xw - y)$.

- The **Jacobian** of $f: \mathbb{R}^n \to \mathbb{R}^m$ is the $m \times n$ matrix of first derivatives; backpropagation multiplies vector–Jacobian products along the chain rule.
- The **Hessian** of a scalar function is the $n \times n$ matrix of second derivatives; it describes curvature and is symmetric when the second derivatives are continuous.

Always sanity-check gradient shapes: the gradient of a scalar has the same shape as the variable.
