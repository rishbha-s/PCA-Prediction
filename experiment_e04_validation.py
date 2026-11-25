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

DATA_DIR = Path('data')
OUT = Path('results')
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = range(5)
K_VALUES = [2, 5, 10, 20, 50, 100, 200]
MAX_K = max(K_VALUES)


def classifier():
    return LogisticRegression(C=1.0, max_iter=3000, solver='lbfgs')


def load_data():
    xdf = pd.read_csv(DATA_DIR / 'data.csv', index_col=0)
    ydf = pd.read_csv(DATA_DIR / 'labels.csv', index_col=0)
    if not xdf.index.is_unique or not ydf.index.is_unique:
        raise ValueError('Sample identifiers must be unique.')
    if set(xdf.index) != set(ydf.index):
        raise ValueError('Sample identifiers differ between data.csv and labels.csv.')
    ydf = ydf.loc[xdf.index]
    if 'Class' not in ydf.columns:
        raise ValueError('labels.csv must contain a Class column.')
    X = xdf.to_numpy(dtype=np.float64)
    y = ydf['Class'].to_numpy()
    if not np.isfinite(X).all():
        raise ValueError('Feature matrix contains missing or non-finite values.')
    if len(np.unique(y)) < 2:
        raise ValueError('At least two classes are required.')
    return X, y


def run():
    X, y = load_data()
    print('Data shape:', X.shape)
    print('Class counts:\n', pd.Series(y).value_counts().to_string())
    print('Seeds:', list(SEEDS), '| k values:', K_VALUES, flush=True)
    rows = []
    start_all = time.perf_counter()

    for seed in SEEDS:
        t0 = time.perf_counter()
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=seed
        )
        if MAX_K > min(Xtr.shape[0] - 1, Xtr.shape[1]):
            raise ValueError('MAX_K exceeds available centered training rank.')

        scaler = StandardScaler()
        Xtr = scaler.fit_transform(Xtr)
        Xte = scaler.transform(Xte)
        # Both models see the same training-standardized feature matrix.
        baseline = classifier()
        baseline.fit(Xtr, ytr)
        pred_full = baseline.predict(Xte)
        full_acc = accuracy_score(yte, pred_full)
        full_f1 = f1_score(yte, pred_full, average='macro', zero_division=0)

        # Fit PCA only on the training set; reuse this fit for every k.
        # Randomized SVD is approximate, matching the exploratory E04 design.
        pca = PCA(n_components=MAX_K, svd_solver='randomized',
                  random_state=seed, n_oversamples=20, iterated_power=5)
        Ztr = pca.fit_transform(Xtr)
        Zte = pca.transform(Xte)
        total_variance = np.var(Xtr, axis=0, ddof=1).sum()
        cumulative_variance = np.cumsum(pca.explained_variance_) / total_variance

        for k in K_VALUES:
            model = classifier()
            model.fit(Ztr[:, :k], ytr)
            pred = model.predict(Zte[:, :k])
            acc = accuracy_score(yte, pred)
            f1 = f1_score(yte, pred, average='macro', zero_division=0)
            rows.append({
                'seed': seed, 'k': k,
                'explained_variance': float(cumulative_variance[k - 1]),
                'accuracy': float(acc), 'macro_f1': float(f1),
                'baseline_accuracy': float(full_acc),
                'baseline_macro_f1': float(full_f1),
                'accuracy_loss': float(full_acc - acc),
            })
        print(f'Seed {seed} completed in {time.perf_counter()-t0:.1f}s '
              f'| baseline accuracy={full_acc:.4f} | '
              f'PCA k=10 accuracy={rows[-5]["accuracy"]:.4f}', flush=True)

    results = pd.DataFrame(rows)
    assert len(results) == len(SEEDS) * len(K_VALUES)
    assert results[['accuracy', 'macro_f1', 'explained_variance']].notna().all().all()
    assert results['explained_variance'].between(0, 1.000001).all()
    assert results['accuracy'].between(0, 1).all()
    for _, sub in results.groupby('seed'):
        assert np.all(np.diff(sub.sort_values('k')['explained_variance']) >= -1e-10)
        assert sub['baseline_accuracy'].nunique() == 1

    summary = results.groupby('k', as_index=False).agg(
        mean_explained_variance=('explained_variance', 'mean'),
        sd_explained_variance=('explained_variance', 'std'),
        mean_accuracy=('accuracy', 'mean'),
        sd_accuracy=('accuracy', 'std'),
        mean_macro_f1=('macro_f1', 'mean'),
        sd_macro_f1=('macro_f1', 'std'),
        mean_baseline_accuracy=('baseline_accuracy', 'mean'),
        sd_baseline_accuracy=('baseline_accuracy', 'std'),
        mean_baseline_macro_f1=('baseline_macro_f1', 'mean'),
        mean_accuracy_loss=('accuracy_loss', 'mean'),
        sd_accuracy_loss=('accuracy_loss', 'std'),
    )
    results.to_csv(OUT / 'e04_validation_all_runs.csv', index=False)
    summary.to_csv(OUT / 'e04_validation_summary.csv', index=False)

    print('\nValidation summary (mean and SD across five splits):')
    print(summary.round(4).to_string(index=False))
    print('\nStructural checks passed.')

    # Figure 1: accuracy and explained variance in separate panels.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].errorbar(summary['k'], summary['mean_accuracy'],
                     yerr=summary['sd_accuracy'], marker='o', capsize=3,
                     label='PCA (mean ± 1 SD)')
    axes[0].axhline(summary['mean_baseline_accuracy'].iloc[0],
                    linestyle='--', color='gray', label='Mean full-feature baseline')
    axes[0].set(xlabel='Retained PCs (k)', ylabel='Test accuracy',
                title='Classification accuracy', ylim=(0, 1.05))
    axes[0].legend(fontsize=8)
    axes[1].errorbar(summary['k'], summary['mean_explained_variance'],
                     yerr=summary['sd_explained_variance'], marker='s', capsize=3)
    axes[1].set(xlabel='Retained PCs (k)', ylabel='Explained variance',
                title='Cumulative explained variance', ylim=(0, 1.05))
    for ax in axes:
        ax.set_xticks(K_VALUES)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / 'e04_validation_two_panel.png', dpi=200)
    plt.close(fig)

    # Figure 2: each seed's accuracy trajectory.
    fig, ax = plt.subplots(figsize=(8, 5))
    for seed, sub in results.groupby('seed'):
        ax.plot(sub['k'], sub['accuracy'], marker='o', alpha=0.7,
                label=f'Seed {seed}')
    ax.axhline(summary['mean_baseline_accuracy'].iloc[0],
               linestyle='--', color='gray', label='Mean full-feature baseline')
    ax.set(xlabel='Retained PCs (k)', ylabel='Test accuracy',
           title='E04 validation: accuracy across five splits', ylim=(0, 1.05))
    ax.set_xticks(K_VALUES)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'e04_validation_seed_curves.png', dpi=200)
    plt.close(fig)

    # Figure 3: paired accuracy difference, full features minus PCA.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(summary['k'], summary['mean_accuracy_loss'],
                yerr=summary['sd_accuracy_loss'], marker='o', capsize=4)
    ax.axhline(0, linestyle='--', color='gray')
    ax.set(xlabel='Retained PCs (k)',
           ylabel='Baseline accuracy − PCA accuracy',
           title='E04 validation: paired accuracy loss (mean ± 1 SD)')
    ax.set_xticks(K_VALUES)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / 'e04_validation_accuracy_loss.png', dpi=200)
    plt.close(fig)

    print('\nSaved:')
    for name in ['e04_validation_all_runs.csv', 'e04_validation_summary.csv',
                 'e04_validation_two_panel.png', 'e04_validation_seed_curves.png',
                 'e04_validation_accuracy_loss.png']:
        print('  results/' + name)
    print(f'Total runtime: {time.perf_counter()-start_all:.1f}s')


if __name__ == '__main__':
    run()
