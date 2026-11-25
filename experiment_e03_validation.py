from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

N, P = 1000, 50
VARIANCES = 100 * (0.9 ** np.arange(P))
ANGLES = [0, 15, 30, 45, 60, 75, 90]
K_VALUES = [1, 2, 5, 10, 20, 30, 40, 49, 50]
SEEDS = range(10)
NOISE_SD = 0.25
C = 1.0
RESULTS_DIR = Path('results')
RESULTS_DIR.mkdir(exist_ok=True)


def generate_data(seed):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((N, P))
    Z = G * np.sqrt(VARIANCES)
    A = rng.standard_normal((P, P))
    Q, R = np.linalg.qr(A)
    Q = Q * np.where(np.diag(R) >= 0, 1, -1)
    X = Z @ Q.T
    high_score = Z[:, 0] / np.sqrt(VARIANCES[0])
    low_score = Z[:, -1] / np.sqrt(VARIANCES[-1])
    noise = rng.normal(0, NOISE_SD, N)
    assert np.allclose(Q.T @ Q, np.eye(P), atol=1e-10)
    return X, high_score, low_score, noise


def labels_for_angle(high_score, low_score, noise, angle):
    theta = np.deg2rad(angle)
    score = np.cos(theta) * high_score + np.sin(theta) * low_score
    return (score + noise > 0).astype(int)


def classifier():
    # Same L2 penalty in original and PCA coordinates; no feature scaling.
    return LogisticRegression(C=C, penalty='l2', solver='lbfgs',
                              max_iter=5000, tol=1e-10)


def run_experiment():
    rows = []
    max_reconstruction_gap = 0.0
    max_full_probability_gap = 0.0
    max_full_accuracy_gap = 0.0
    max_full_prediction_disagreements = 0

    for seed in SEEDS:
        X, high, low, noise = generate_data(seed)
        train_idx, test_idx = train_test_split(
            np.arange(N), test_size=0.3, random_state=seed
        )
        X_train, X_test = X[train_idx], X[test_idx]
        mean_train = X_train.mean(axis=0)
        X_train_c = X_train - mean_train
        X_test_c = X_test - mean_train

        pca = PCA(n_components=P, svd_solver='full')
        Z_train = pca.fit_transform(X_train)
        Z_test = pca.transform(X_test)
        ev = np.cumsum(pca.explained_variance_ratio_)

        assert np.allclose(pca.mean_, mean_train)
        assert np.allclose(Z_train @ pca.components_, X_train_c, atol=1e-8)
        assert np.allclose(Z_test @ pca.components_, X_test_c, atol=1e-8)
        assert np.isclose(ev[-1], 1.0, atol=1e-10)

        # Numerical check of the Eckart-Young SVD residual identity.
        total_ss = np.sum(X_train_c ** 2)
        for k in K_VALUES:
            reconstruction = Z_train[:, :k] @ pca.components_[:k]
            relative_error = np.sum((X_train_c - reconstruction) ** 2) / total_ss
            identity_error = abs(relative_error - (1.0 - ev[k - 1]))
            max_reconstruction_gap = max(max_reconstruction_gap, identity_error)
            assert identity_error < 1e-9

        for angle in ANGLES:
            y = labels_for_angle(high, low, noise, angle)
            y_train, y_test = y[train_idx], y[test_idx]
            assert len(np.unique(y_train)) == 2

            baseline = classifier()
            baseline.fit(X_train_c, y_train)
            baseline_pred = baseline.predict(X_test_c)
            baseline_prob = baseline.predict_proba(X_test_c)[:, 1]
            baseline_acc = accuracy_score(y_test, baseline_pred)

            for k in K_VALUES:
                model = classifier()
                model.fit(Z_train[:, :k], y_train)
                pred = model.predict(Z_test[:, :k])
                accuracy = accuracy_score(y_test, pred)
                rows.append({
                    'seed': seed, 'angle': angle, 'k': k,
                    'explained_variance': ev[k - 1],
                    'relative_squared_error': 1.0 - ev[k - 1],
                    'accuracy': accuracy,
                    'baseline_accuracy': baseline_acc,
                    'accuracy_loss': baseline_acc - accuracy
                })
                if k == P:
                    prob = model.predict_proba(Z_test)[:, 1]
                    max_full_probability_gap = max(
                        max_full_probability_gap,
                        float(np.max(np.abs(prob - baseline_prob)))
                    )
                    max_full_accuracy_gap = max(
                        max_full_accuracy_gap, abs(accuracy - baseline_acc)
                    )
                    max_full_prediction_disagreements = max(
                        max_full_prediction_disagreements,
                        int(np.sum(pred != baseline_pred))
                    )
        print(f'Completed seed {seed}')

    results = pd.DataFrame(rows)
    assert len(results) == len(SEEDS) * len(ANGLES) * len(K_VALUES)
    assert results['accuracy'].between(0, 1).all()
    assert results['explained_variance'].between(0, 1.00000001).all()
    assert (results.groupby(['seed', 'k'])['explained_variance'].nunique() == 1).all()

    summary = results.groupby(['angle', 'k'], as_index=False).agg(
        mean_accuracy=('accuracy', 'mean'),
        sd_accuracy=('accuracy', 'std'),
        mean_baseline=('baseline_accuracy', 'mean'),
        mean_accuracy_loss=('accuracy_loss', 'mean'),
        sd_accuracy_loss=('accuracy_loss', 'std'),
        mean_variance=('explained_variance', 'mean'),
        mean_reconstruction_error=('relative_squared_error', 'mean')
    )
    results.to_csv(RESULTS_DIR / 'e03_validation_all_runs.csv', index=False)
    summary.to_csv(RESULTS_DIR / 'e03_validation_summary.csv', index=False)

    print('\nVALIDATION CHECKS')
    print('Evaluations:', len(results))
    print('Maximum reconstruction identity error:', f'{max_reconstruction_gap:.3e}')
    print('Maximum k=50 probability difference:', f'{max_full_probability_gap:.3e}')
    print('Maximum k=50 accuracy difference:', f'{max_full_accuracy_gap:.6f}')
    print('Maximum k=50 prediction disagreements:', max_full_prediction_disagreements)
    if max_full_prediction_disagreements == 0:
        print('PASS: k=50 predictions agree with full-feature baseline.')
    else:
        print('CHECK: k=50 prediction differences remain; inspect numerical convergence.')
    print('\nKEY RESULTS (k = 5, 20, 49, 50)')
    print(summary[summary.k.isin([5, 20, 49, 50])].round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for angle in ANGLES:
        sub = summary[summary.angle == angle]
        ax.plot(sub.k, sub.mean_accuracy, marker='o', label=f'{angle}°')
    ax.set(xlabel='Retained principal components (k)', ylabel='Mean test accuracy',
           title='E03 validation: predictive performance across signal alignments', ylim=(0, 1))
    ax.set_xticks(K_VALUES)
    ax.grid(alpha=0.2)
    ax.legend(title='Signal angle', ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'e03_validation_accuracy_curves.png', dpi=200)
    plt.close(fig)

    heat = summary.pivot(index='angle', columns='k', values='mean_accuracy_loss')
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(heat.values, aspect='auto', origin='lower', cmap='coolwarm')
    ax.set_xticks(range(len(K_VALUES)), labels=K_VALUES)
    ax.set_yticks(range(len(ANGLES)), labels=ANGLES)
    ax.set(xlabel='Retained principal components (k)', ylabel='Signal angle (degrees)',
           title='E03 validation: mean accuracy loss vs full-feature baseline')
    fig.colorbar(im, ax=ax, label='Accuracy loss')
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'e03_validation_accuracy_loss_heatmap.png', dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for angle in [0, 45, 90]:
        sub = summary[summary.angle == angle]
        x, mu, sd = sub.k.to_numpy(), sub.mean_accuracy.to_numpy(), sub.sd_accuracy.to_numpy()
        line, = ax.plot(x, mu, marker='o', label=f'{angle}°')
        ax.fill_between(x, mu - sd, mu + sd, color=line.get_color(), alpha=0.15)
    ax.set(xlabel='Retained principal components (k)', ylabel='Mean accuracy ± 1 SD',
           title='E03 validation: variability across 10 seeds', ylim=(0, 1))
    ax.set_xticks(K_VALUES)
    ax.grid(alpha=0.2)
    ax.legend(title='Signal angle')
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'e03_validation_seed_variability.png', dpi=200)
    plt.close(fig)
    print('\nSaved CSV files and three figures to:', RESULTS_DIR.resolve())


if __name__ == '__main__':
    run_experiment()
