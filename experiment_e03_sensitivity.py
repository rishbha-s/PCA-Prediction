from experiment_e03_validation import (
    N, P, VARIANCES, SEEDS, NOISE_SD, RESULTS_DIR, classifier,
    labels_for_angle, np, pd, plt, PCA, train_test_split, accuracy_score
)


def run_sensitivity():
    rows = []
    for name, ratio in [('Original', 0.9), ('Wider gap', 0.1)]:
        variances = VARIANCES.copy()
        variances[-1] = ratio * variances[-2]
        for seed in SEEDS:
            # Same random draws and labels as the original E03 experiment.
            rng = np.random.default_rng(seed)
            G = rng.standard_normal((N, P))
            Z = G * np.sqrt(variances)
            Q, R = np.linalg.qr(rng.standard_normal((P, P)))
            Q = Q * np.where(np.diag(R) >= 0, 1, -1)
            X = Z @ Q.T
            noise = rng.normal(0, NOISE_SD, N)
            y = labels_for_angle(Z[:, 0] / np.sqrt(variances[0]),
                                 Z[:, -1] / np.sqrt(variances[-1]), noise, 90)
            train, test = train_test_split(np.arange(N), test_size=0.3,
                                           random_state=seed)
            pca = PCA(n_components=P, svd_solver='full')
            scores_train = pca.fit_transform(X[train])
            scores_test = pca.transform(X[test])
            alignment = np.clip(abs(Q[:, -1] @ pca.components_[-1]), 0, 1)
            angle = np.degrees(np.arccos(alignment))
            baseline = classifier().fit(X[train] - pca.mean_, y[train])
            model = classifier().fit(scores_train[:, :49], y[train])
            acc = accuracy_score(y[test], model.predict(scores_test[:, :49]))
            full = accuracy_score(y[test], baseline.predict(X[test] - pca.mean_))
            rows.append(dict(spectrum=name, seed=seed, gap=variances[-2]-variances[-1],
                             angle=angle, accuracy=acc, baseline=full,
                             loss=full-acc, variance=pca.explained_variance_ratio_[:49].sum()))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / 'e03_sensitivity.csv', index=False)
    print(df.groupby('spectrum')[['gap','angle','accuracy','baseline','loss','variance']].agg(['mean','std']).round(4).to_string())
    print('Original-spectrum angle/accuracy correlation:', df[df.spectrum=='Original'][['angle','accuracy']].corr().iloc[0,1])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, group in df.groupby('spectrum', sort=False):
        ax.scatter(group.angle, 100*group.accuracy, label=name, alpha=0.8)
    ax.set(xlabel='Last eigenvector misalignment (degrees)', ylabel='Test accuracy (%)',
           title='E03: Eigenvector misalignment and prediction (k=49)')
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'e03_sensitivity.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    run_sensitivity()
