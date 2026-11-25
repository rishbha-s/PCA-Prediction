
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1. Settings
# -----------------------------

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42
K_VALUES = [2, 5, 10, 20, 50, 100, 200]

# -----------------------------
# 2. Load dataset
# -----------------------------

data = pd.read_csv(DATA_DIR / "data.csv", index_col=0)
labels = pd.read_csv(DATA_DIR / "labels.csv", index_col=0)

# Match samples by their identifiers
labels = labels.loc[data.index]

X = data.to_numpy(dtype=np.float64)
y = labels["Class"].to_numpy()

print("Dataset shape:", X.shape)
print("Class counts:")
print(pd.Series(y).value_counts())

assert X.shape[0] == len(y)
assert np.isfinite(X).all(), "Missing or infinite values detected."

# -----------------------------
# 3. Train/test split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    stratify=y,
    random_state=SEED
)

# Gene-wise scaling fitted on training data only.
# Unlike synthetic E03, real genes may have very
# different measurement scales.
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# 4. Full-feature baseline
# -----------------------------

def classifier():
    return LogisticRegression(
        C=1.0,
        max_iter=3000,
        solver="lbfgs"
    )

start = time.perf_counter()

baseline = classifier()
baseline.fit(X_train_scaled, y_train)

baseline_pred = baseline.predict(X_test_scaled)

baseline_acc = accuracy_score(y_test, baseline_pred)
baseline_f1 = f1_score(
    y_test, baseline_pred, average="macro"
)

print("\nFull-feature baseline:")
print("Accuracy:", round(baseline_acc, 4))
print("Macro-F1:", round(baseline_f1, 4))
print("Runtime:", round(time.perf_counter()-start, 2), "s")

# -----------------------------
# 5. Fit PCA on training data
# -----------------------------

max_k = max(K_VALUES)

start = time.perf_counter()

pca = PCA(
    n_components=max_k,
    svd_solver="randomized",
    random_state=SEED,
    n_oversamples=20,
    iterated_power=5
)

Z_train = pca.fit_transform(X_train_scaled)
Z_test = pca.transform(X_test_scaled)

print("\nPCA runtime:",
      round(time.perf_counter()-start, 2), "s")

# Use the total training variance as denominator
total_variance = np.var(
    X_train_scaled, axis=0, ddof=1
).sum()

# -----------------------------
# 6. Evaluate retained dimensions
# -----------------------------

records = []

for k in K_VALUES:
    model = classifier()

    model.fit(Z_train[:, :k], y_train)

    predictions = model.predict(Z_test[:, :k])

    acc = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro"
    )

    # Randomized PCA provides approximate PCs.
    # Compute variance retained from training scores.
    retained_variance = np.var(
        Z_train[:, :k], axis=0, ddof=1
    ).sum() / total_variance

    records.append({
        "k": k,
        "explained_variance": retained_variance,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "baseline_accuracy": baseline_acc,
        "accuracy_loss": baseline_acc - acc
    })

results = pd.DataFrame(records)

print("\nE04 Results:")
print(results.round(4).to_string(index=False))

results.to_csv(
    RESULTS_DIR / "e04_initial_results.csv",
    index=False
)

# -----------------------------
# 7. Plot results
# -----------------------------

fig, ax1 = plt.subplots(figsize=(9, 5))

line1 = ax1.plot(
    results["k"],
    results["accuracy"],
    marker="o",
    label="PCA accuracy"
)

ax1.axhline(
    baseline_acc,
    linestyle="--",
    color="gray",
    label="Full-feature baseline"
)

ax1.set_xlabel("Retained principal components (k)")
ax1.set_ylabel("Test classification accuracy")
ax1.set_ylim(0, 1)
ax1.grid(alpha=0.2)

ax2 = ax1.twinx()

line2 = ax2.plot(
    results["k"],
    results["explained_variance"],
    marker="s",
    color="tab:orange",
    label="Explained variance"
)

ax2.set_ylabel("Cumulative explained variance")
ax2.set_ylim(0, 1)

lines = line1 + line2
labels_legend = [line.get_label() for line in lines]

ax1.legend(
    lines + [ax1.lines[1]],
    labels_legend + ["Full-feature baseline"],
    loc="lower right"
)

plt.title("E04: PCA variance preservation and cancer classification")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "e04_initial_plot.png",
    dpi=200
)

plt.show()

print("\nE04 initial run completed.")
