# When Does PCA Preserve Predictive Information?

**Rishbha Singh**  
**Andrew ID:** rishbhas  
**Course:** 21-671 Computational Linear Algebra  
**Status:** Working Draft — Experiments E01 and E02

## Abstract

Principal Component Analysis (PCA) is widely used for dimensionality reduction by retaining directions that explain the greatest variance in a dataset. However, PCA is an unsupervised method and does not consider the response variable when selecting these directions. Consequently, preserving a large proportion of variance does not necessarily preserve information relevant to prediction.

This project investigates the relationship between variance preservation, reconstruction error, and classification performance. Controlled synthetic experiments are used to examine how the location of predictive information affects the performance of PCA-based classification. Preliminary results show that retaining 99.94% of variance can still result in near-chance classification accuracy when the predictive signal lies in a low-variance direction. The study will be extended through repeated experiments and an application to high-dimensional cancer gene-expression data.

## A. Question

### 1. Introduction and Motivation

Principal Component Analysis (PCA) is a commonly used dimensionality-reduction technique for high-dimensional datasets. By identifying orthogonal directions that explain the greatest variation in the data, PCA provides a lower-dimensional representation while minimizing reconstruction error.

For a centered data matrix \(X \in \mathbb{R}^{n \times p}\), PCA can be computed using Singular Value Decomposition (SVD):

\[
X = U\Sigma V^T.
\]

Retaining the first \(k\) singular components produces the rank-\(k\) approximation

\[
X_k = U_k\Sigma_kV_k^T,
\]

which minimizes the Frobenius-norm reconstruction error among rank-\(k\) approximations.

However, PCA identifies directions based only on the feature matrix \(X\), without considering the response variable \(y\). A direction with relatively low variance may still contain information that is important for predicting class labels. Therefore, retaining most of the variance does not guarantee that the resulting representation will preserve predictive performance.

### 2. Research Question

**When does retaining variance through PCA also preserve predictive performance, and how does this relationship change when predictive information lies in high-variance versus low-variance directions?**

This is primarily an explanatory research question. The objective is not simply to determine whether PCA improves classification accuracy, but to understand the conditions under which explained variance is a useful indicator of preserved predictive information.

The investigation focuses on three quantities:

1. **Explained variance:** The proportion of total variance retained by the first \(k\) principal components.
2. **Reconstruction error:** The difference between the original centered data and its rank-\(k\) approximation.
3. **Classification performance:** The predictive accuracy achieved using the retained components.

The central hypothesis is that PCA will preserve classification performance more effectively when predictive information is concentrated in high-variance directions. When the signal lies in lower-variance directions, PCA may preserve most of the variance while discarding information important for classification.

## B. Methodology / Model

### 1. Experimental Framework

The project uses controlled synthetic datasets to investigate the relationship between variance preservation and predictive performance. Synthetic data allows the variance structure and label-generating mechanism to be specified explicitly, making it possible to isolate the effect of predictive signal location.

Two preliminary experiments have been conducted:

- **E01:** A two-dimensional synthetic baseline demonstrating the effect of discarding a low-variance predictive direction.
- **E02:** A 50-dimensional experiment comparing classification when predictive information lies in the highest-variance versus lowest-variance population principal direction.

Logistic regression is used as the primary classifier to reduce additional model complexity. Classification performance is evaluated on held-out test data.

### 2. Experiment E01 — Two-Dimensional Synthetic Baseline

The initial experiment used \(n=1000\) observations and two independent Gaussian features:

\[
x_1 \sim \mathcal{N}(0,64),
\qquad
x_2 \sim \mathcal{N}(0,1).
\]

The first feature had substantially greater variance, while the class label depended on the second feature:

\[
y_i=\mathbf{1}[x_{i2}+\epsilon_i>0],
\]

where

\[
\epsilon_i\sim\mathcal{N}(0,0.25^2).
\]

PCA was applied with \(k=1\) and \(k=2\) components. Logistic regression was trained using the reduced representations and compared against a classifier trained on both original features.

A stratified 70/30 train/test split was used, with random seed 42. PCA was fitted only on the training data to avoid test-set leakage. Features were not standardized before PCA, preserving the intended difference in variance.

### 3. Experiment E02 — High-Dimensional Synthetic Data

The second experiment extended the analysis to \(n=1000\) observations and \(p=50\) features.

A decreasing population variance spectrum was defined as

\[
\lambda_j=100(0.9)^{j-1},
\qquad j=1,\ldots,50.
\]

Independent Gaussian latent variables were generated with covariance

\[
\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_{50}).
\]

An orthogonal matrix \(Q\) was then used to rotate the data:

\[
X=ZQ^T.
\]

This produced a population covariance matrix

\[
\operatorname{Cov}(X)=Q\Lambda Q^T,
\]

preserving the specified eigenvalues while ensuring that the principal directions were not simply the original coordinate axes.

Two classification scenarios were constructed using the same feature matrix.

**High-variance predictive signal:**

\[
y_i^{(H)}
=
\mathbf{1}
\left[
\frac{x_i^Tv_1}{\sqrt{\lambda_1}}
+\epsilon_i>0
\right].
\]

**Low-variance predictive signal:**

\[
y_i^{(L)}
=
\mathbf{1}
\left[
\frac{x_i^Tv_{50}}{\sqrt{\lambda_{50}}}
+\epsilon_i>0
\right].
\]

Here, \(v_1\) and \(v_{50}\) are the first and last population principal directions, and \(\epsilon_i\sim\mathcal{N}(0,0.25^2)\).

Normalizing the predictive scores by their population standard deviations made the underlying classification difficulty comparable between the two scenarios.

The number of retained principal components was varied over

\[
k\in\{1,2,5,10,20,30,40,49,50\}.
\]

A 70/30 train/test split was used, with identical row indices for both classification scenarios. PCA was fitted only on training data, and the resulting principal-component scores were standardized before logistic regression. The full-feature baseline was standardized separately.

### 4. SVD Reconstruction Verification

To verify the PCA implementation, the centered training matrix was decomposed using SVD:

\[
X_c=U\Sigma V^T.
\]

For each tested value of \(k\), the rank-\(k\) reconstruction was calculated as

\[
X_{c,k}=U_k\Sigma_kV_k^T.
\]

The direct squared reconstruction error was compared with the sum of squared discarded singular values:

\[
\|X_c-X_{c,k}\|_F^2
=
\sum_{j=k+1}^{p}\sigma_j^2.
\]

Cumulative explained variance was calculated as

\[
EV(k)=
\frac{\sum_{j=1}^{k}\sigma_j^2}
{\sum_{j=1}^{p}\sigma_j^2},
\]

and relative squared reconstruction error as

\[
RSE(k)=
\frac{\sum_{j=k+1}^{p}\sigma_j^2}
{\sum_{j=1}^{p}\sigma_j^2}.
\]

Therefore,

\[
EV(k)+RSE(k)=1.
\]

These identities were checked numerically for the tested values of \(k\).

## C. Results

### 1. E01 — Two-Dimensional Baseline

The first experiment demonstrated a mismatch between explained variance and classification performance.

| Metric | k = 1 | k = 2 |
|---|---:|---:|
| Explained variance | 0.984 | 1.000 |
| Relative squared reconstruction error | 0.016 | 0.000 |
| Test classification accuracy | 0.540 | 0.920 |

The full-feature classifier achieved 92.0% accuracy.

With one principal component, PCA retained 98.4% of the total variance but achieved only 54.0% classification accuracy. Retaining both components increased accuracy to 92.0%, matching the full-feature baseline.

**Figure 1:** Predictive performance after PCA in the two-dimensional synthetic experiment.

*Insert `results/first_run.png`.*

### 2. E02 — SVD Verification

The SVD of the centered training matrix produced 50 singular values. The direct reconstruction errors matched the sums of squared discarded singular values across all tested values of \(k\).

| k | Direct squared error | Discarded singular-value error |
|---|---:|---:|
| 1 | 614515.581434 | 614515.581434 |
| 5 | 397905.637643 | 397905.637643 |
| 10 | 239280.841017 | 239280.841017 |
| 20 | 80107.755495 | 80107.755495 |
| 30 | 25164.698946 | 25164.698946 |
| 40 | 6364.838648 | 6364.838648 |
| 50 | 0.000000 | 0.000000 |

The explained-variance and relative-error calculations also satisfied \(EV(k)+RSE(k)=1\) within numerical precision.

These checks support the correctness of the SVD-based reconstruction calculations.

### 3. E02 — Classification Performance

The full-feature baseline accuracies were 88.3% for the high-variance signal and 88.7% for the low-variance signal.

| k | Explained variance | High-signal accuracy | Low-signal accuracy |
|---|---:|---:|---:|
| 1 | 0.1012 | 0.677 | 0.500 |
| 2 | 0.1973 | 0.847 | 0.467 |
| 5 | 0.4180 | 0.887 | 0.507 |
| 10 | 0.6500 | 0.880 | 0.490 |
| 20 | 0.8828 | 0.887 | 0.520 |
| 30 | 0.9632 | 0.893 | 0.503 |
| 40 | 0.9907 | 0.887 | 0.490 |
| 49 | 0.9994 | 0.873 | 0.510 |
| 50 | 1.0000 | 0.880 | 0.900 |

**Figure 2:** Classification accuracy versus the number of retained principal components for high-variance and low-variance predictive signals.

*Insert `results/e02_signal_comparison.png`.*

**Figure 3:** Classification accuracy versus cumulative explained variance for the two predictive-signal scenarios.

*Insert `results/e02_variance_vs_accuracy.png`.*

#### High-Variance Predictive Signal

Classification performance improved rapidly as the first few principal components were retained. With \(k=5\), PCA preserved 41.8% of the total variance while achieving 88.7% accuracy, comparable to the full-feature baseline of 88.3%.

Increasing the number of components beyond this point produced relatively little improvement.

#### Low-Variance Predictive Signal

Classification accuracy remained close to 50% for most values of \(k\), despite substantial increases in explained variance.

At \(k=49\), PCA retained 99.94% of the variance but achieved only 51.0% accuracy. Retaining the final component increased accuracy to 90.0%.

This result illustrates that a direction contributing very little to total variance can still contain information essential for classification.

#### Comparison Between Scenarios

Both scenarios used the same feature matrix and therefore had identical explained-variance values. However, their predictive performance differed substantially.

For example, at \(k=20\), PCA retained 88.28% of the variance. High-signal classification accuracy was 88.7%, compared with 52.0% for the low-signal scenario.

Thus, the same level of variance preservation produced substantially different predictive outcomes depending on the location of the class-relevant information.

## D. Interpretation

### 1. Preliminary Findings

The synthetic experiments provide initial evidence that PCA's variance-preservation objective does not necessarily align with the preservation of predictive information.

When the class label depended on a high-variance direction, a relatively small number of principal components preserved classification performance. In contrast, when the label depended on a low-variance direction, retaining nearly all the variance was insufficient to maintain predictive accuracy.

The results are consistent with PCA's mathematical objective: PCA minimizes reconstruction error without considering the response variable. Consequently, directions that contribute little to reconstruction quality may still be important for a supervised task.

The E02 experiment also shows that explained variance alone cannot determine whether a reduced representation is suitable for classification. Its usefulness depends on how the predictive signal is distributed across principal directions.

### 2. Limitations

The current findings are based on controlled Gaussian synthetic datasets, fixed variance structures, and single-seed experiments. The results demonstrate that variance preservation and predictive performance can diverge, but they do not establish how frequently or consistently this occurs across different data-generating conditions.

Additionally, the experiments have so far considered only extreme predictive-signal locations. Classification performance may behave differently when the signal is distributed across several principal directions.

The influence of sample size, noise, variance decay, and classifier regularization also requires further investigation.

### 3. Planned Extensions

The next experiment will vary predictive signal alignment continuously between high-variance and low-variance directions and repeat the evaluation across multiple random seeds. This will help determine how the relationship between explained variance and predictive performance changes as the signal location varies.

The analysis will then be extended to the UCI Gene Expression Cancer RNA-Seq dataset, containing 801 observations and more than 20,000 gene-expression features across five cancer types. Classification using the original features will be compared with classification after PCA at different retained dimensions.

The real-data experiment will examine whether explained variance is a useful guide to preserving predictive performance in a high-dimensional scientific application.

### 4. Current Conclusion

The completed synthetic experiments demonstrate that PCA can preserve a large proportion of variance while discarding information essential for prediction. The location of predictive information relative to the principal directions is therefore an important factor in determining whether dimensionality reduction preserves classification performance.

Further experiments will establish the stability of these findings and investigate their relevance to real high-dimensional data.

---

## References

*To be developed. Planned sources include foundational PCA and SVD theory, the Eckart–Young theorem, research on dimensionality reduction and predictive information, and documentation for the gene-expression dataset.*