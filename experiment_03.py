
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

Path("results").mkdir(exist_ok=True)

N = 1000
P = 50

VARIANCES = 100 * (0.9 ** np.arange(P))
ANGLES = [0, 15, 30, 45, 60, 75, 90]
K_VALUES = [1, 2, 5, 10, 20, 30, 40, 49, 50]
SEEDS = range(10)

NOISE_SD = 0.25

def make_classifier():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000)
    )



def generate_data(seed):
    rng = np.random.default_rng(seed)

    # Generate independent latent variables
    G = rng.standard_normal((N, P))
    Z = G * np.sqrt(VARIANCES)

    # Random orthogonal rotation
    A = rng.standard_normal((P, P))
    Q, R = np.linalg.qr(A)
    signs = np.where(np.diag(R) >= 0, 1, -1)
    Q = Q * signs

    X = Z @ Q.T

    # Normalize the two relevant latent scores
    high_score = Z[:, 0] / np.sqrt(VARIANCES[0])
    low_score = Z[:, -1] / np.sqrt(VARIANCES[-1])

    # Shared label noise across angles within a seed
    noise = rng.normal(0, NOISE_SD, N)

    assert X.shape == (N, P)
    assert np.allclose(Q.T @ Q, np.eye(P))

    return X, high_score, low_score, noise



def generate_labels(high_score, low_score, noise, angle):
    theta = np.deg2rad(angle)

    signal = (
        np.cos(theta) * high_score
        + np.sin(theta) * low_score
    )

    y = (signal + noise > 0).astype(int)

    return y



records = []

for seed in SEEDS:
    X, high_score, low_score, noise = generate_data(seed)

    train_idx, test_idx = train_test_split(
        np.arange(N),
        test_size=0.3,
        random_state=seed
    )

    X_train = X[train_idx]
    X_test = X[test_idx]

    # Fit PCA once per seed, on training data only
    pca = PCA(n_components=P, svd_solver="full")
    Z_train_all = pca.fit_transform(X_train)
    Z_test_all = pca.transform(X_test)

    cumulative_variance = np.cumsum(
        pca.explained_variance_ratio_
    )

    for angle in ANGLES:
        y = generate_labels(
            high_score, low_score, noise, angle
        )

        y_train = y[train_idx]
        y_test = y[test_idx]

        # Full-feature baseline
        baseline = make_classifier()
        baseline.fit(X_train, y_train)

        baseline_acc = accuracy_score(
            y_test, baseline.predict(X_test)
        )

        for k in K_VALUES:
            Z_train = Z_train_all[:, :k]
            Z_test = Z_test_all[:, :k]

            classifier = make_classifier()
            classifier.fit(Z_train, y_train)

            accuracy = accuracy_score(
                y_test, classifier.predict(Z_test)
            )

            records.append({
                "seed": seed,
                "angle": angle,
                "k": k,
                "explained_variance": cumulative_variance[k - 1],
                "relative_squared_error": 1 - cumulative_variance[k - 1],
                "accuracy": accuracy,
                "baseline_accuracy": baseline_acc,
                "accuracy_loss": baseline_acc - accuracy
            })

    print(f"Completed seed {seed}")

results = pd.DataFrame(records)

results.to_csv(
    "results/e03_all_runs.csv",
    index=False
)

print("\nTotal rows:", len(results))
print(results.head())



summary = (
    results.groupby(["angle", "k"])
    .agg(
        mean_accuracy=("accuracy", "mean"),
        sd_accuracy=("accuracy", "std"),
        mean_baseline=("baseline_accuracy", "mean"),
        mean_accuracy_loss=("accuracy_loss", "mean"),
        sd_accuracy_loss=("accuracy_loss", "std"),
        mean_variance=("explained_variance", "mean"),
        mean_reconstruction_error=("relative_squared_error", "mean")
    )
    .reset_index()
)

summary.to_csv(
    "results/e03_summary.csv",
    index=False
)

print(
    summary[summary["k"].isin([5, 20, 49, 50])]
    .round(4)
    .to_string(index=False)
)



plt.figure(figsize=(9, 5.5))

for angle in ANGLES:
    subset = summary[summary["angle"] == angle]

    plt.plot(
        subset["k"],
        subset["mean_accuracy"],
        marker="o",
        label=f"{angle}°"
    )

plt.xlabel("Number of retained principal components (k)")
plt.ylabel("Mean test accuracy")
plt.title("Predictive performance across signal alignments")
plt.ylim(0, 1)
plt.xticks(K_VALUES)
plt.grid(alpha=0.2)
plt.legend(title="Signal angle", ncol=2)
plt.tight_layout()

plt.savefig("results/e03_accuracy_curves.png", dpi=200)
plt.show()



heatmap = summary.pivot(
    index="angle",
    columns="k",
    values="mean_accuracy_loss"
)

fig, ax = plt.subplots(figsize=(9, 5))

im = ax.imshow(
    heatmap.values,
    aspect="auto",
    origin="lower",
    cmap="coolwarm"
)

ax.set_xticks(range(len(K_VALUES)))
ax.set_xticklabels(K_VALUES)

ax.set_yticks(range(len(ANGLES)))
ax.set_yticklabels(ANGLES)

ax.set_xlabel("Number of retained PCs (k)")
ax.set_ylabel("Signal angle (degrees)")
ax.set_title("Mean accuracy loss relative to full-feature baseline")

fig.colorbar(im, ax=ax, label="Accuracy loss")

plt.tight_layout()
plt.savefig("results/e03_accuracy_loss_heatmap.png", dpi=200)
plt.show()



plt.figure(figsize=(8, 5))

for angle in [0, 45, 90]:
    subset = summary[summary["angle"] == angle]

    x = subset["k"].to_numpy()
    mean = subset["mean_accuracy"].to_numpy()
    sd = subset["sd_accuracy"].to_numpy()

    line, = plt.plot(
        x, mean, marker="o",
        label=f"{angle}°"
    )

    plt.fill_between(
        x, mean - sd, mean + sd,
        color=line.get_color(),
        alpha=0.15
    )

plt.xlabel("Number of retained PCs (k)")
plt.ylabel("Mean test accuracy ± 1 SD")
plt.title("Variability across 10 random seeds")
plt.xticks(K_VALUES)
plt.ylim(0, 1)
plt.grid(alpha=0.2)
plt.legend(title="Signal angle")
plt.tight_layout()

plt.savefig("results/e03_seed_variability.png", dpi=200)
plt.show()




# Check that all combinations were evaluated
expected_rows = len(SEEDS) * len(ANGLES) * len(K_VALUES)
assert len(results) == expected_rows

# Check that accuracy and explained variance are valid
assert results["accuracy"].between(0, 1).all()
assert results["explained_variance"].between(0, 1.000001).all()

# At k=50, all variance should be retained
full_pca = results[results["k"] == 50]

assert np.allclose(
    full_pca["explained_variance"],
    1.0
)

# Explained variance must be identical across angles
# for a fixed seed and k, because PCA uses the same X.
variance_counts = results.groupby(
    ["seed", "k"]
)["explained_variance"].nunique()

assert (variance_counts == 1).all()

print("All E03 structural checks passed.")
