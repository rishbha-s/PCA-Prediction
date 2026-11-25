# Research Log — PCA Predictive Information

---

# Experiment E01 — Two-Dimensional Synthetic PCA Baseline

**Date:** October 18, 2026  
**Status:** Completed

### Objective
Investigate whether PCA can retain most of the variance in a dataset while discarding information important for classification.

### Experimental Setup
- Dataset: Synthetic Gaussian data
- Number of samples: 1,000
- Number of features: 2
- High-variance feature: \(x_1 \sim N(0, 64)\)
- Low-variance feature: \(x_2 \sim N(0, 1)\)
- Label generation: \(y = 1[x_2 + \epsilon > 0]\), where \(\epsilon \sim N(0, 0.0625)\)
- Train/test split: 70% / 30%, stratified
- Random seed: 42
- Classifier: Logistic regression
- PCA dimensions tested: k = 1, 2
- Feature standardization: Not applied to preserve the intended variance difference

### Results

| Metric | k = 1 | k = 2 |
|---|---:|---:|
| Explained variance | 0.984 | 1.000 |
| Relative squared reconstruction error | 0.016 | 0.000 |
| Test classification accuracy | 0.540 | 0.920 |

**Full-feature baseline accuracy:** 0.920

**Figure:** `results/first_run.png`

### Observations and Interpretation
PCA retained 98.4% of the variance using one component, but classification accuracy was only 54%. Retaining both components increased accuracy to 92%, matching the full-feature baseline.

This demonstrates that retaining most of the variance does not necessarily preserve predictive information when the class label depends on a low-variance direction.

### Verification
The experiment confirmed that retaining both components produced zero reconstruction error, as expected when no dimensions are discarded.

A formal verification using singular values was planned for E02.

### Limitations
The experiment used a two-dimensional synthetic dataset, one random seed, and one train/test split. The result demonstrates the proposed mechanism but does not establish whether the behavior generalizes to higher dimensions or different data distributions.

### Next Steps
1. Extend the experiment to 50 dimensions.
2. Compare high-variance and low-variance predictive signals.
3. Verify the SVD reconstruction-error identity.
4. Repeat experiments across multiple random seeds.

---

# Experiment E02 — High-Dimensional PCA and Predictive Signal Location

**Date:** November 12, 2026  
**Status:** Completed — Initial single-seed experiment

### Objective
Investigate how the number of retained principal components affects classification performance when predictive information lies in high-variance versus low-variance directions of a 50-dimensional dataset.

### Experimental Setup
- Dataset: Synthetic Gaussian data with an orthogonal rotation
- Number of samples: 1,000
- Number of features: 50
- Population variance structure: \(\lambda_j = 100(0.9)^{j-1}\)
- First population variance: 100
- Last population variance: approximately 0.573
- Data generation: Gaussian latent variables transformed using a random orthogonal matrix
- Predictive signals: First and last population principal directions
- Label generation: Binary classification based on normalized predictive scores with Gaussian noise
- Label noise standard deviation: 0.25
- Train/test split: 70% / 30%, using identical row indices for both classification scenarios
- Random seed: 42
- Classifier: Logistic regression with feature scaling
- PCA dimensions tested: k = 1, 2, 5, 10, 20, 30, 40, 49, 50
- PCA preprocessing: Training-data centering without feature standardization
- Classifier preprocessing: Standardization applied after PCA

### Initial Data Checks
- Data matrix shape: (1000, 50)
- Orthogonality check: Passed
- High-variance signal class counts: [520, 480]
- Low-variance signal class counts: [506, 494]
- SVD matrix dimensions: U = (700, 50), singular values = (50,), Vᵀ = (50, 50)

### SVD Verification

The centered training matrix was decomposed using SVD. For each tested value of k, the squared Frobenius reconstruction error was compared with the sum of squared discarded singular values.

| k | Direct reconstruction error | Theoretical error | Match |
|---|---:|---:|---|
| 1 | 614515.581434 | 614515.581434 | True |
| 5 | 397905.637643 | 397905.637643 | True |
| 10 | 239280.841017 | 239280.841017 | True |
| 20 | 80107.755495 | 80107.755495 | True |
| 30 | 25164.698946 | 25164.698946 | True |
| 40 | 6364.838648 | 6364.838648 | True |
| 50 | 0.000000 | 0.000000 | True |

All reconstruction checks passed within numerical precision.

The sum of cumulative explained variance and relative squared reconstruction error was also verified to equal 1 for each tested value of k.

### Classification Results

**High-variance signal full-feature baseline accuracy:** 0.883

**Low-variance signal full-feature baseline accuracy:** 0.887

| k | Explained variance | Relative squared error | High-signal accuracy | Low-signal accuracy |
|


# Experiment E03 — Predictive Signal Alignment and Repeated-Seed Validation

**Date:** November 12, 2026  
**Status:** Initial experiment completed; classifier-preprocessing validation pending

### Objective

Examine how PCA classification performance changes as predictive information moves gradually from the highest-variance to the lowest-variance population principal direction, and assess whether the observed trends are consistent across random seeds.

### Experimental Setup

- Dataset: Synthetic Gaussian data with 1,000 observations and 50 features
- Population variances: λⱼ = 100(0.9)^(j−1)
- Signal angles: 0°, 15°, 30°, 45°, 60°, 75°, 90°
- PCA dimensions: 1, 2, 5, 10, 20, 30, 40, 49, 50
- Random seeds: 0–9
- Label noise standard deviation: 0.25
- Classifier: Logistic regression
- Evaluation: 70/30 train/test split
- Total evaluations: 630 PCA/classifier combinations

### Results

At k=5, PCA retained an average of 42.03% of variance. Classification accuracy decreased from 90.63% at 0° signal alignment to 49.30% at 90°.

At k=49, PCA retained an average of 99.95% of variance. Classification accuracy ranged from 89.87% at 0° to 61.13% at 90°.

For the 90° scenario, the full-feature baseline achieved 88.20% accuracy, compared with 61.13% at k=49 and 90.47% at k=50.

### Observations

Classification performance decreased progressively as predictive information shifted toward the lowest-variance direction.

For signals concentrated in high-variance directions, relatively few principal components were sufficient to preserve classification performance.

For signals concentrated in low-variance directions, retaining almost all the variance was insufficient to preserve comparable classification accuracy.

The main trend appeared consistently across ten random seeds, although variability was larger for the low-variance signal near k=49.

### Limitations and Verification

The experiment used a fixed Gaussian variance structure and only mixed the first and last population principal directions.

The full-feature and PCA classifiers used different feature-scaling transformations. This produced accuracy differences at k=50 despite no information being discarded.

A follow-up validation will use equivalent classifier preprocessing to isolate information loss from differences in scaling and regularization.

### Next Steps

1. Validate E03 using equivalent preprocessing for full-feature and PCA classifiers.
2. Compare results against the initial E03 experiment.
3. Finalize E03 figures and aggregate statistics.
4. Incorporate the validated results into the paper.
5. Proceed to the real gene-expression dataset experiment.




## E03 — Validation of Classifier Preprocessing

**Date:** November 12, 2026  
**Status:** Completed

### Objective

Verify that the relationship between PCA dimensionality reduction and classification accuracy is not caused by inconsistent feature scaling between the full-feature and PCA classifiers.

### Methodology

The original E03 experiment was repeated using the same 50-dimensional synthetic data, seven signal angles, nine retained dimensions, and ten random seeds.

The classifier preprocessing was modified to use centered features without separate feature standardization. Both full-feature and PCA classifiers used logistic regression with the same regularization settings.

### Verification

At k=50, PCA retains all dimensions. The maximum difference in test accuracy between the full-feature and PCA classifiers was 0 across all 70 seed–angle combinations.

This confirms that the full-dimensional classifiers produced equivalent accuracy under the revised preprocessing protocol.

### Results

At k=20, PCA retained an average of 88.66% of the variance. Classification accuracy was 91.07% for the 0° signal and 50.50% for the 90° signal.

At k=49, PCA retained approximately 99.95% of variance. For the 90° signal, mean classification accuracy was 61.13%, compared with a full-feature baseline of 90.33%.

The resulting accuracy loss was 29.20 percentage points.

### Interpretation

The validated experiment supports the hypothesis that PCA preserves predictive performance more effectively when predictive information lies in high-variance directions.

As the signal shifted toward the lowest-variance direction, classification accuracy decreased even when the retained components explained nearly all the variance.

The agreement between the full-feature and k=50 classifiers strengthens the conclusion that the performance differences at smaller k are associated with discarded principal directions rather than inconsistent feature scaling.

### Limitations

The experiment remains restricted to synthetic Gaussian data with a fixed variance spectrum. The signal is constructed from the first and last population principal directions.

Although the results are averaged over ten seeds, further work is needed to examine how these findings transfer to real datasets.

### Next Step

Apply PCA and classification to a high-dimensional gene-expression dataset and investigate whether explained variance is associated with predictive performance in a real scientific setting.



# Experiment E04 — PCA on Cancer Gene-Expression Data

**Status:** Initial run completed; repeated-seed validation pending

### Objective

Investigate whether PCA explained variance is associated with classification performance on a real high-dimensional scientific dataset.

### Experimental Setup

- Dataset: UCI Gene Expression Cancer RNA-Seq
- Samples: 801
- Gene-expression features: 20,531
- Classification task: Five cancer types
- Preprocessing: Gene-wise standardization fitted on training data
- Train/test split: 70/30, stratified
- Random seed: 42
- PCA method: Randomized SVD
- Components tested: 2, 5, 10, 20, 50, 100, 200
- Classifier: Logistic regression
- Metrics: Explained variance, test accuracy, macro-F1

### Results

The full-feature baseline achieved 97.93% classification accuracy.

At k=5, PCA retained 37.22% of variance and achieved 97.10% accuracy.

At k=10, PCA retained 47.47% of variance and achieved 99.59% accuracy.

At k=200, PCA retained 84.68% of variance and achieved 100% accuracy.

### Observations

Classification performance increased rapidly with the first few principal components. Ten components were sufficient to achieve near-perfect classification despite retaining less than half of the total standardized feature variance.

The results suggest that the leading principal components contain substantial class-discriminative information in this dataset.

### Interpretation

Unlike the low-variance synthetic scenarios, the real gene-expression experiment demonstrated that high classification performance could be achieved with relatively low explained variance.

Together, these findings support the broader hypothesis that explained variance alone does not determine predictive performance.

### Limitations

The experiment used one stratified train/test split. The observed differences between PCA and the full-feature classifier have not yet been validated across repeated splits.

The analysis also depends on the chosen feature standardization, classifier, and regularization settings.

### Next Steps

Repeat the evaluation across multiple stratified train/test splits and report mean accuracy, standard deviation, and macro-F1. Investigate the stability of the relationship between explained variance and classification performance.


## E04 — Repeated-Seed Validation

**Date:** November 12, 2026  
**Status:** Completed

### Objective

Evaluate whether the relationship between explained variance and classification performance observed in the initial E04 experiment remains consistent across different train/test splits.

### Experimental Setup

- Dataset: UCI Gene Expression Cancer RNA-Seq
- Samples: 801
- Features: 20,531
- Classes: 5 cancer types
- Evaluation: Five stratified 70/30 train/test splits
- Random seeds: 0–4
- PCA dimensions: 2, 5, 10, 20, 50, 100, 200
- Preprocessing: Gene-wise standardization fitted on training data only
- PCA: Randomized SVD fitted separately for each training split
- Classifier: Logistic regression
- Metrics: Explained variance, test accuracy, macro-F1, and accuracy difference relative to the full-feature baseline

### Results

The full-feature classifier achieved a mean accuracy of 99.42% across five splits.

With five principal components, PCA retained 36.83% of the variance and achieved 98.42% mean accuracy.

With ten components, PCA retained 47.10% of the variance and achieved 99.42% mean accuracy, matching the full-feature baseline on average.

With twenty components, PCA retained 54.54% of the variance and achieved 99.92% mean accuracy. Performance remained at this level for 50, 100, and 200 components.

### Observations

Classification accuracy increased rapidly with the first few principal components and plateaued despite continued increases in explained variance.

The results were consistent across the five evaluated train/test splits. At ten components, the standard deviation of accuracy was approximately 0.23 percentage points.

### Interpretation

The results indicate that a relatively low-dimensional PCA representation is sufficient for highly accurate classification in this dataset under the evaluated preprocessing and classifier settings.

This complements the synthetic experiments, where PCA could retain nearly all the variance while discarding important predictive information.

Together, the findings suggest that the usefulness of PCA for classification depends on the relationship between principal directions and class-discriminative information rather than explained variance alone.

### Limitations

The experiment used five random splits from the same dataset. These splits are not independent external validation cohorts.

The results may depend on feature standardization, logistic regression regularization, and the particular cancer types represented.

The small performance improvement over the full-feature baseline should not be interpreted as evidence that PCA generally improves classification.

### Conclusion

The repeated-seed experiment supports the finding that high classification accuracy can be achieved without retaining most of the variance.

In combination with E01–E03, this provides evidence that variance preservation and predictive performance are distinct objectives.

### Next Steps

Consolidate the experimental results into the paper, select the strongest figures, and discuss limitations and implications for dimensionality reduction in scientific classification.

