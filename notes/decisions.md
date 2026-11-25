# Research Decisions

## Experiment E01 — Two-Dimensional Synthetic Baseline

### D01 — Synthetic Data Before Real Data
**Decision:** Begin with a two-dimensional synthetic dataset.

**Reason:** The variance structure and label-generating mechanism are known, making it possible to isolate the effect of PCA on predictive information.

### D02 — Unequal Feature Variances
**Decision:** Use feature standard deviations of 8 and 1.

**Reason:** This creates a clear distinction between high-variance and low-variance directions. These values are illustrative and will be varied in later experiments.

### D03 — Logistic Regression
**Decision:** Use logistic regression as the initial classifier.

**Reason:** A simple linear classifier is sufficient for the synthetic label-generating mechanism and reduces additional model complexity.

### D04 — No Feature Standardization
**Decision:** Do not standardize features before PCA in the first experiment.

**Reason:** Standardizing the two features to equal variance would remove the intended variance contrast.

### D05 — Train/Test Evaluation
**Decision:** Use a stratified 70/30 split and fit PCA on training data only.

**Reason:** This provides a held-out performance estimate while avoiding PCA-related data leakage.

---

## Experiment E02 — High-Dimensional Synthetic Data

### D06 — Extending to 50 Dimensions
**Decision:** Extend the synthetic dataset to 1,000 observations and 50 features.

**Reason:** The two-dimensional experiment demonstrated the basic idea, but a higher-dimensional dataset allows the relationship between retained components and predictive performance to be examined more systematically.

### D07 — Decreasing Variance Structure
**Decision:** Generate data using a geometric variance spectrum, with variances defined as λⱼ = 100(0.9)^(j−1).

**Reason:** This creates a gradual decrease in variance across the 50 directions, allowing PCA to retain different proportions of the total variance as the number of components increases.

### D08 — Orthogonal Rotation
**Decision:** Apply a random orthogonal transformation to the generated data.

**Reason:** This prevents the principal directions from simply matching the original feature axes while preserving the population covariance eigenvalues.

### D09 — High- and Low-Variance Predictive Signals
**Decision:** Generate two classification scenarios using the first and last population principal directions.

**Reason:** This allows the effect of predictive signal location to be compared while keeping the underlying feature matrix and variance structure the same.

### D10 — Comparable Label Noise
**Decision:** Normalize the predictive scores by their population standard deviations and add Gaussian noise with standard deviation 0.25.

**Reason:** Without normalization, the low-variance signal would have a smaller magnitude and could produce a more difficult classification problem. Normalization makes the two scenarios more comparable before PCA.

### D11 — SVD Reconstruction Verification
**Decision:** Compute the SVD of the centered training matrix and compare direct rank-k reconstruction errors with the sum of squared discarded singular values.

**Reason:** This verifies the PCA implementation against the Eckart–Young reconstruction identity. All tested values of k produced matching errors within numerical precision.

### D12 — Varying the Number of Principal Components
**Decision:** Evaluate PCA using k = 1, 2, 5, 10, 20, 30, 40, 49, and 50 components.

**Reason:** These values cover different levels of dimensionality reduction. Including k = 49 and k = 50 is particularly useful for examining the effect of retaining the final low-variance direction.

### D13 — Feature Scaling for Classification
**Decision:** Preserve the original variance structure when fitting PCA, but standardize the resulting principal-component scores before logistic regression. Standardize the original features separately for the full-feature baseline.

**Reason:** This allows PCA to select directions based on their original variance while reducing the effect of feature scale on the regularized classifier.

### D14 — Consistent Train/Test Split
**Decision:** Use the same 70/30 train/test row split for both predictive-signal scenarios, with PCA fitted only on training data.

**Reason:** Using identical observations makes the scenarios easier to compare and prevents test-set information from influencing PCA. Unlike E01, the E02 split was not stratified separately for each label scenario.

### D15 — Multiple Evaluation Metrics
**Decision:** Compare cumulative explained variance, relative squared reconstruction error, and held-out classification accuracy.

**Reason:** These metrics measure different aspects of dimensionality reduction. Together, they help determine whether preserving variance and minimizing reconstruction error also preserve predictive performance.

### D16 — Reproducibility and Further Validation
**Decision:** Use random seed 42 for the initial E02 experiment and plan to repeat the experiment across multiple seeds.

**Reason:** A fixed seed makes the initial results reproducible, while repeated experiments will help determine whether the observed differences are consistent rather than specific to one generated dataset.



## Experiment E03 — Signal Alignment and Repeated-Seed Validation

### D17 — Continuous Predictive Signal Alignment
**Decision:** Vary the predictive signal between the first and last population principal directions using angles from 0° to 90° in increments of 15°.

**Reason:** This extends E02 beyond the two extreme cases and allows the effect of gradually changing signal location to be examined.

### D18 — Constant Signal Strength
**Decision:** Normalize the two latent predictive scores by their population standard deviations before combining them.

**Reason:** This maintains unit population variance of the label-generating signal across angles, helping isolate signal location rather than changes in classification difficulty.

### D19 — Repeated Random Seeds
**Decision:** Repeat the experiment using ten random seeds (0–9).

**Reason:** Repeated runs provide an initial measure of variability and help determine whether the observed trends are consistent across generated datasets.

### D20 — Paired Experimental Comparisons
**Decision:** Use the same generated feature matrix, train/test indices, and label-noise realization across angles within each seed.

**Reason:** This reduces unnecessary differences between experimental conditions and makes comparisons more controlled.

### D21 — Accuracy Loss Relative to Baseline
**Decision:** Evaluate both absolute test accuracy and accuracy loss relative to the corresponding full-feature classifier.

**Reason:** Baseline classification accuracy may vary across signal alignments. Comparing each PCA result with its own baseline provides a more meaningful measure of predictive performance loss.

### D22 — Aggregate Results and Variability
**Decision:** Report mean classification accuracy and standard deviation across seeds.

**Reason:** This provides more reliable evidence than a single run and allows the stability of the observed patterns to be assessed.



