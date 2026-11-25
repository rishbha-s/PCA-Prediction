
# When Does PCA Preserve Predictive Information?

A computational investigation of the relationship between variance preservation and predictive performance in Principal Component Analysis (PCA).

**Author:** Rishbha Singh  
**University:** Carnegie Mellon University  
**Course:** 21-671 Computational Linear Algebra  
**Semester:** Fall 2026

## Overview

Principal Component Analysis (PCA) reduces dimensionality by retaining directions of maximum variance. However, directions that explain the most variance do not necessarily contain the information most useful for prediction.

This project investigates when PCA preserves predictive information and when it discards important predictive directions, even when nearly all of the original variance is retained.

The study combines controlled synthetic experiments with a real high-dimensional cancer gene-expression dataset.

## Research Question

Under what conditions does retaining the principal components with the highest explained variance preserve classification performance?

The project examines how predictive signal alignment, dimensionality reduction, and the underlying variance structure affect classification accuracy.

## Methodology

The experiments use:

- Principal Component Analysis (PCA)
- Singular Value Decomposition (SVD)
- Low-rank matrix approximation
- Logistic regression
- Controlled synthetic data generation
- Parameter sweeps and repeated random seeds
- Numerical verification of reconstruction identities

Classification accuracy is evaluated alongside cumulative explained variance and relative squared reconstruction error.

## Experiments

| Experiment | Description |
|---|---|
| E01 | Two-dimensional synthetic experiment with predictive information in a low-variance direction |
| E02 | Fifty-dimensional synthetic experiment comparing high- and low-variance predictive directions |
| E03 | Continuous predictive signal alignment across seven angles, nine component counts, and ten random seeds |
| E04 | Real-world validation using high-dimensional cancer gene-expression data across five stratified splits |

## Key Results

| Experiment | Variance Retained | Test Accuracy |
|---|---:|---:|
| E01: 1 principal component | 98.40% | 54.00% |
| E01: 2 principal components | 100.00% | 92.00% |
| E03: 49 PCs, low-variance signal | 99.95% | 61.13% |
| E03: Full-dimensional baseline | 100.00% | 90.33% |
| E04: 5 principal components | 36.83% | 98.42% |
| E04: 10 principal components | 47.10% | 99.42% |
| E04: Full-feature baseline | 100.00% | 99.42% |

E03 and E04 results are averaged across their respective repeated experimental runs.

### Main Findings

- High explained variance does not guarantee high classification accuracy.
- Low-variance principal directions can contain important predictive information.
- Predictive performance depends on the alignment between the retained principal subspace and the underlying predictive signal.
- Substantial dimensionality reduction can preserve classification performance when predictive information is concentrated in leading principal components.
- Explained variance alone is insufficient for selecting the number of principal components in supervised learning applications.

## Dataset

The real-data experiment (E04) uses the Gene Expression Cancer RNA-Seq dataset from the UCI Machine Learning Repository.

- 801 samples
- 20,531 gene-expression features
- Five cancer classes: BRCA, KIRC, COAD, LUAD, and PRAD

Dataset source:

https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq

The dataset is not included in this repository due to GitHub's file size limit.

Download and extract the dataset into the project directory using the following structure:

    data/
        data.csv
        labels.csv

The synthetic datasets used in E01, E02, and E03 are generated programmatically and do not require external downloads.

## Installation

Clone the repository:

    git clone https://github.com/rishbha-s/PCA-Prediction.git
    cd PCA-Prediction

Create a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install the required dependencies:

    python -m pip install -r requirements.txt

## Reproducing the Experiments

1. Install the required dependencies.
2. Download and place the cancer gene-expression dataset in the `data/` directory.
3. Run the experiment scripts or notebooks in order from E01 through E04.
4. Review the generated numerical results and figures.

Random seeds are specified in the experimental code to support reproducibility.

Preprocessing and PCA transformations are fitted using training data to avoid test-data leakage.

## Numerical Verification

The implementation includes verification checks for:

- Orthogonality of the synthetic generating basis.
- SVD-based matrix reconstruction.
- Agreement between theoretical and computed reconstruction errors.
- Equality of full-feature and full-component test accuracy in E03 under consistent preprocessing and regularization.

## Limitations

- Synthetic experiments assume Gaussian feature distributions and controlled predictive directions.
- Estimated principal components may differ from population principal directions in finite samples.
- Logistic regression limits the investigation to a linear classification setting.
- Real-data results are based on repeated splits of a single dataset rather than independent external validation.
- The findings should not be interpreted as evidence of clinical generalizability.

## Technologies

- Python
- NumPy
- SciPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- LaTeX

## Conclusion

PCA preserves predictive information when the retained principal subspace captures directions relevant to the prediction task. Reconstruction optimality, however, does not imply predictive optimality.

The experimental findings demonstrate why dimensionality reduction for supervised learning should be evaluated using predictive performance in addition to explained variance.

## References

- Eckart, C., and Young, G. (1936). The Approximation of One Matrix by Another of Lower Rank.
- Jolliffe, I. T. (2002). Principal Component Analysis. Springer.
- UCI Machine Learning Repository. Gene Expression Cancer RNA-Seq Dataset.

## AI Assistance

ChatGPT was used to assist with experimental planning, mathematical explanations, code development and debugging, visualization, interpretation, manuscript drafting, and documentation.

## Author

Rishbha Singh  
M.S. in Data Analytics for Science  
Carnegie Mellon University
