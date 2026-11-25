
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Reproducibility
rng = np.random.default_rng(42)

# Dataset dimensions
n = 1000
p = 50

# Step 1: Define decreasing variances
variances = 100 * (0.9 ** np.arange(p))

# Step 2: Generate Gaussian latent data
G = rng.standard_normal((n, p))
Z = G * np.sqrt(variances)

# Step 3: Generate an orthogonal rotation
A = rng.standard_normal((p, p))
Q, R = np.linalg.qr(A)

# Make the QR sign convention deterministic
signs = np.where(np.diag(R) >= 0, 1, -1)
Q = Q * signs

# Step 4: Rotate the data
X = Z @ Q.T

print("X shape:", X.shape)
print("Q orthogonality check:",
      np.allclose(Q.T @ Q, np.eye(p)))

print("First population variance:", variances[0])
print("Last population variance:", variances[-1])



# High- and low-variance population directions
v_high = Q[:, 0]
v_low = Q[:, -1]

# Project observations onto those directions
score_high = X @ v_high
score_low = X @ v_low

# Normalize by population standard deviations
score_high = score_high / np.sqrt(variances[0])
score_low = score_low / np.sqrt(variances[-1])

# Use the same noise realization for a paired comparison
noise = rng.normal(0, 0.25, n)

y_high = (score_high + noise > 0).astype(int)
y_low = (score_low + noise > 0).astype(int)

print("High-signal class counts:", np.bincount(y_high))
print("Low-signal class counts:", np.bincount(y_low))



# Use the same row indices for both label scenarios
indices = np.arange(n)

train_idx, test_idx = train_test_split(
    indices, test_size=0.3, random_state=42
)

X_train = X[train_idx]
X_test = X[test_idx]

# Center using the training mean
mean_train = X_train.mean(axis=0)
Xc = X_train - mean_train

# Full reduced SVD
U, singular_values, Vt = np.linalg.svd(
    Xc, full_matrices=False
)

print("U shape:", U.shape)
print("Singular values shape:", singular_values.shape)
print("Vt shape:", Vt.shape)

# Verify the SVD reconstructs the centered matrix
Xc_rebuilt = (U * singular_values) @ Vt

print(
    "SVD reconstruction correct:",
    np.allclose(Xc, Xc_rebuilt)
)

# Verify the Eckart-Young residual identity
for k in [1, 5, 10, 20, 30, 40, 50]:
    Xc_k = (U[:, :k] * singular_values[:k]) @ Vt[:k, :]

    direct_error = np.linalg.norm(
        Xc - Xc_k, "fro"
    ) ** 2

    theoretical_error = np.sum(
        singular_values[k:] ** 2
    )

    print(
        f"k={k:2d} | "
        f"direct={direct_error:.6f} | "
        f"theory={theoretical_error:.6f} | "
        f"match={np.isclose(direct_error, theoretical_error)}"
    )

    assert np.isclose(direct_error, theoretical_error)



total_energy = np.sum(singular_values ** 2)

for k in [1, 5, 10, 20, 30, 40, 50]:
    explained = (
        np.sum(singular_values[:k] ** 2)
        / total_energy
    )

    relative_error = (
        np.sum(singular_values[k:] ** 2)
        / total_energy
    )

    print(
        f"k={k:2d} | "
        f"explained={explained:.4f} | "
        f"relative_error={relative_error:.4f} | "
        f"sum={explained + relative_error:.4f}"
    )

    assert np.isclose(explained + relative_error, 1)




from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

k_values = [1, 2, 5, 10, 20, 30, 40, 49, 50]

def make_classifier():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000)
    )

def evaluate_scenario(y, name):
    y_train = y[train_idx]
    y_test = y[test_idx]

    # Full-feature baseline
    baseline = make_classifier()
    baseline.fit(X_train, y_train)

    baseline_accuracy = accuracy_score(
        y_test, baseline.predict(X_test)
    )

    print(f"\n{name}")
    print(f"Full-feature baseline: {baseline_accuracy:.3f}")

    accuracies = []

    for k in k_values:
        # PCA is fitted only on training data
        pca = PCA(n_components=k, svd_solver="full")

        Z_train = pca.fit_transform(X_train)
        Z_test = pca.transform(X_test)

        classifier = make_classifier()
        classifier.fit(Z_train, y_train)

        accuracy = accuracy_score(
            y_test, classifier.predict(Z_test)
        )

        accuracies.append(accuracy)

        print(
            f"k={k:2d} | "
            f"variance={pca.explained_variance_ratio_.sum():.4f} | "
            f"accuracy={accuracy:.3f}"
        )

    return baseline_accuracy, accuracies

high_baseline, high_acc = evaluate_scenario(
    y_high, "High-variance predictive signal"
)

low_baseline, low_acc = evaluate_scenario(
    y_low, "Low-variance predictive signal"
)



from pathlib import Path

Path("results").mkdir(exist_ok=True)

plt.figure(figsize=(8, 5))

plt.plot(
    k_values, high_acc, "o-",
    label="High-variance signal"
)

plt.plot(
    k_values, low_acc, "s-",
    label="Low-variance signal"
)

plt.axhline(
    high_baseline, linestyle="--",
    color="gray", alpha=0.8,
    label="High-signal full-feature baseline"
)

plt.axhline(
    low_baseline, linestyle=":",
    color="black", alpha=0.8,
    label="Low-signal full-feature baseline"
)

plt.xlabel("Number of retained principal components (k)")
plt.ylabel("Test classification accuracy")
plt.title("PCA performance by predictive signal location")
plt.xticks(k_values)
plt.ylim(0, 1)
plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/e02_signal_comparison.png",
    dpi=200
)

plt.show()



# Explained variance from the SVD of training data
explained_variance = [
    np.sum(singular_values[:k] ** 2)
    / np.sum(singular_values ** 2)
    for k in k_values
]

plt.figure(figsize=(8, 5))

plt.plot(
    explained_variance, high_acc, "o-",
    label="High-variance signal"
)

plt.plot(
    explained_variance, low_acc, "s-",
    label="Low-variance signal"
)

plt.xlabel("Cumulative explained variance ratio")
plt.ylabel("Test classification accuracy")
plt.title("Does explained variance predict accuracy?")
plt.ylim(0, 1)
plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/e02_variance_vs_accuracy.png",
    dpi=200
)

plt.show()


