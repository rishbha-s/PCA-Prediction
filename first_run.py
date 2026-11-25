
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Generate synthetic data
rng = np.random.default_rng(42)
n = 1000

x1 = rng.normal(0, 8, n)  # High variance
x2 = rng.normal(0, 1, n)  # Low variance

X = np.column_stack([x1, x2])
noise = rng.normal(0, 0.25, n)
y = (x2 + noise > 0).astype(int)

# 2. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 3. Baseline: use both original features
baseline = LogisticRegression(max_iter=1000)
baseline.fit(X_train, y_train)
baseline_acc = accuracy_score(
    y_test, baseline.predict(X_test)
)

# 4. PCA experiment
results = []

for k in [1, 2]:
    pca = PCA(n_components=k)
    Z_train = pca.fit_transform(X_train)
    Z_test = pca.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(Z_train, y_train)

    accuracy = accuracy_score(y_test, clf.predict(Z_test))
    variance = pca.explained_variance_ratio_.sum()

    X_reconstructed = pca.inverse_transform(Z_test)
    relative_error = (
        np.linalg.norm(X_test - X_reconstructed, "fro") ** 2
        / np.linalg.norm(X_test - pca.mean_, "fro") ** 2
    )

    results.append((k, variance, relative_error, accuracy))

    print(
        f"k={k} | variance={variance:.3f} | "
        f"relative squared error={relative_error:.3f} | "
        f"accuracy={accuracy:.3f}"
    )

print(f"Full-feature baseline accuracy: {baseline_acc:.3f}")

# 5. Save first figure
ks = [r[0] for r in results]
accuracies = [r[3] for r in results]

plt.figure(figsize=(6, 4))
plt.plot(ks, accuracies, "o-", label="PCA + classifier")
plt.axhline(
    baseline_acc, linestyle="--", color="gray",
    label="Full-feature baseline"
)
plt.xticks([1, 2])
plt.ylim(0, 1)
plt.xlabel("Number of retained principal components (k)")
plt.ylabel("Test classification accuracy")
plt.title("Predictive performance after PCA")
plt.legend()
plt.tight_layout()
plt.savefig("results/first_run.png", dpi=200)
plt.show()
