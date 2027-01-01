<div align="center">

# Machine Learning

**Data Preparation · Dimensionality Reduction · Probabilistic Clustering · Semi-Supervised Learning**

A hands-on collection of core machine learning concepts, Python implementations and visual experiments.

[Explore the notebooks](#notebooks) · [Getting started](#getting-started)

<p>
  <img src="https://img.shields.io/badge/Python-000000?style=for-the-badge&logo=python&logoColor=00FFFF" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-000000?style=for-the-badge&logo=scikit-learn&logoColor=00FFFF" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/NumPy-000000?style=for-the-badge&logo=numpy&logoColor=00FFFF" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Pandas-000000?style=for-the-badge&logo=pandas&logoColor=00FFFF" alt="Pandas"/>
</p>

</div>

## Overview

This repository is a practical guide to understanding the foundations of machine learning through experimentation. I explore how data preparation, feature transformations, and learning algorithms affect the way models represent data and make predictions.

The notebooks combine explanations, code, and visualizations that can be explored independently. The focus is understanding the techniques and their limitations rather than reporting production-scale benchmarks.

## Notebooks

| Notebook | Learning area | Demonstration |
| --- | --- | --- |
| [Data Cleaning](#data-cleaning) | Preprocessing | Missing values, outlier inspection, scaling |
| [Principal Component Analysis](#principal-component-analysis) | Unsupervised dimensionality reduction | Feature projection and logistic regression |
| [Linear Discriminant Analysis](#linear-discriminant-analysis) | Supervised dimensionality reduction | Random forest decision boundaries on Iris |
| [Gaussian Mixture Models](#gaussian-mixture-models) | Probabilistic clustering | Three-component mixture on 500 generated points |
| [Label Propagation](#label-propagation--semi-supervised-learning) | Semi-supervised learning | 18 labeled and 132 unlabeled Iris samples |

---

### Data Cleaning

Real-world data is often incomplete, inconsistent or noisy. This notebook demonstrates how to inspect and prepare a Titanic passenger dataset before fitting a model.

**Workflow**

- Inspect data types, duplicates, missing values and categorical cardinality.
- Remove selected columns and impute missing age values.
- Visualize the age distribution and examine outliers using mean and standard deviation.
- Scale numerical features to the 0–1 range with MinMaxScaler.

| Initial missing values | Proportion |
| --- | ---: |
| Cabin | 78.23% |
| Age | 20.57% |
| Fare | 0.24% |

<div align="center">
  <a href="assets/notebook-outputs/data-cleaning-age-boxplot.png">
    <img src="assets/notebook-outputs/data-cleaning-age-boxplot.png" width="65%" alt="Box plot of passenger ages showing distribution and possible outliers"/>
  </a>
  <p><em>Age distribution and potential outliers after the initial cleaning steps.</em></p>
</div>

The saved notebook reports no missing values in the resulting demonstration dataframe. This is an illustrative cleaning workflow: imputation should be appropriate to each feature, and preprocessing should be fitted on training data only when evaluating a predictive model. Outlier removal should also be justified by the task.

[View notebook](Data%20Cleaning.ipynb) · [Open in Kaggle](https://www.kaggle.com/code/mugishapacifique/data-cleaning-in-ml?scriptVersionId=390188464)

---

### Principal Component Analysis

PCA reduces feature dimensionality by finding orthogonal directions of maximum variance. It is useful for visualization, compression and reducing redundancy between correlated input features.

This notebook standardizes three numerical features from a ten-row toy dataset and projects them onto two principal components. It then demonstrates logistic regression and a confusion matrix.

<div align="center">
  <a href="assets/notebook-outputs/pca-feature-projection.png">
    <img src="assets/notebook-outputs/pca-feature-projection.png" width="100%" alt="Side-by-side scatter plots of two original standardized features and two principal components"/>
  </a>
  <p><em>Original feature space (left) and two-component PCA projection (right).</em></p>
</div>

**Learning outcome:** understand what changes when features are projected onto a smaller set of components. The example has only three test samples and fits preprocessing before splitting the data, so its classifier output is illustrative rather than evidence of generalization.

[View notebook](PCA%20demonstration.ipynb) · [Open in Kaggle](https://www.kaggle.com/code/mugishapacifique/principal-component-analysis-pca?scriptVersionId=390188030)

---

### Linear Discriminant Analysis

LDA uses class labels to find directions that separate classes while reducing dimensionality. In contrast to PCA, which focuses on overall variance, LDA seeks class discrimination.

**Experiment:** compare two shallow random forest classifiers on the Iris dataset: one uses the first two standardized features and the other uses two LDA components obtained from the four input features.

<table>
<tr>
<td width="50%">
<a href="assets/notebook-outputs/lda-before.png"><img src="assets/notebook-outputs/lda-before.png" width="100%" alt="Random forest decision boundaries using two original Iris features"/></a>
</td>
<td width="50%">
<a href="assets/notebook-outputs/lda-after.png"><img src="assets/notebook-outputs/lda-after.png" width="100%" alt="Random forest decision boundaries using two LDA components"/></a>
</td>
</tr>
<tr>
<td align="center"><em>Without LDA: first two features</em></td>
<td align="center"><em>With LDA: supervised projection</em></td>
</tr>
</table>

The plots demonstrate how feature representation affects classifier decision boundaries. They do not establish a numerical accuracy improvement; the notebook does not report a test metric.

[View notebook](Linear%20discriminant%20analysis.ipynb) · [Open in Kaggle](https://www.kaggle.com/code/mugishapacifique/linear-discriminant-analysis-lda?scriptVersionId=390186921)

---

### Gaussian Mixture Models

A Gaussian mixture model represents a distribution as a weighted combination of Gaussian components. Unlike hard clustering, it can estimate the probability that a sample belongs to each component.

The notebook generates 500 two-dimensional points with three cluster centers and different spreads, then fits a three-component Gaussian mixture with full covariance matrices.

<div align="center">
  <a href="assets/notebook-outputs/gmm-clusters.png">
    <img src="assets/notebook-outputs/gmm-clusters.png" width="75%" alt="Generated data colored by Gaussian mixture component assignment, with red markers for estimated means"/>
  </a>
  <p><em>Predicted component assignments and estimated Gaussian means.</em></p>
</div>

The figure displays the most likely component for each point. This is a synthetic demonstration of clustering, not an evaluation on real-world data.

[View notebook](Gaussian%20mixture%20model%20GMM.ipynb) · [Open in Kaggle](https://www.kaggle.com/code/mugishapacifique/gaussian-mixture-model-gmm?scriptVersionId=390191364)

---

### Label Propagation — Semi-Supervised Learning

Machine learning often has access to more unlabeled examples than labeled ones. This notebook, titled Pseudo labeling, demonstrates scikit-learn's graph-based LabelPropagation algorithm on the Iris dataset using two input features.

| Experiment detail | Saved result |
| --- | ---: |
| Total samples | 150 |
| Originally labeled | 18 (12%) |
| Initially unlabeled | 132 (88%) |
| Overall accuracy after propagation | **70.7%** |

<div align="center">
  <a href="assets/notebook-outputs/label-propagation.png">
    <img src="assets/notebook-outputs/label-propagation.png" width="100%" alt="Before and after label propagation: few labeled Iris examples and predicted labels across all samples"/>
  </a>
  <p><em>Before propagation (left): gray points are unlabeled. After propagation (right): inferred labels across all samples.</em></p>
</div>

This result is transductive accuracy on the same 150 samples used for propagation, including the initially labeled points. It is not held-out test accuracy. The method is label propagation rather than an iterative self-training pseudo-labeling classifier.

[View notebook](Pseudo%20labeling.ipynb) · [Open in Kaggle](https://www.kaggle.com/code/mugishapacifique/pseudo-labeling-ssl?scriptVersionId=390187578)

---

## Getting Started

Each notebook is standalone. View it on GitHub or use the linked Kaggle environment. For local experimentation, install the main dependencies:

```bash
python -m pip install numpy pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook
```

The data cleaning notebook requires a CSV from its original Kaggle dataset; adjust the dataset path as needed. The other demos use small manually defined, generated, or built-in datasets.

## Next Steps

- Use leakage-safe preprocessing pipelines and compare methods on held-out data.
- Expand the experiments with larger datasets and quantitative evaluation.
- Compare semi-supervised methods under different proportions of labeled data.
- Explore more applications of foundational machine learning techniques.

## Results and Attribution

Figures and numerical results are taken from saved notebook outputs and were not newly reproduced. The [figure sources](assets/notebook-outputs/README.md) identify the original notebooks. Datasets and any reference material belong to their respective creators.

---

<div align="center">
  <a href="https://github.com/popodrago">Mugisha Pacifique</a> · <a href="https://www.kaggle.com/mugishapacifique">Kaggle</a>
</div>
