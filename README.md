# Machine Learning Fundamentals

A collection of Jupyter notebooks exploring the foundations of supervised machine learning in Python, developed during my AI Developer training at Simplon and through complementary self-study.

As a software developer with five years of professional experience, my goal is to understand the algorithms behind machine learning models, not just how to use existing libraries. This repository brings together mathematical intuition, Python implementation, experiments with scikit-learn and model evaluation.

## Notebooks

| Notebook                                                                                      | Topics                                                                                                                                           |
| --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| [Introduction to regression](01-introduction-to-regression)                                   | Regression problems, linear relationships, model coefficients, mean squared error (MSE) and coefficient of determination (R²).                   |
| [Simple linear regression](02-simple-linear-regression)                                       | Predicting California housing values using a single explanatory variable; fitting a model and visualising predictions.                           |
| [Multiple linear regression](03-multiple-linear-regression)                                   | Predicting California housing values using multiple features; model evaluation and comparison with simple regression.                            |
| [Binary classification and logistic regression](04-binary-classification-logistic-regression) | Binary classification using the Breast Cancer Wisconsin dataset; confusion matrix, accuracy, precision, recall and other classification metrics. |
| [Decision trees (CART)](05-decision-trees-cart)                                               | Decision tree classification, Gini impurity, split selection, recursive tree construction, stopping criteria and hyperparameters.                |

## Technical stack

- **Python** and **Jupyter Notebook** — algorithm exploration and experiments
- **NumPy** and **pandas** — numerical computations and data manipulation
- **Matplotlib** — data and model visualisation
- **scikit-learn** — standard models, datasets and evaluation tools

## Approach

- Understand the mathematical and computational principles behind each model.
- Explore the data and examine the relationship between features and target variables.
- Study how models learn from data and how their predictions can be evaluated.
- Investigate the effect of model assumptions and hyperparameters.
- Complement library-based experiments with Python implementations where helpful, particularly for decision trees.

## Datasets

The exercises use educational datasets, including California Housing for regression and Breast Cancer Wisconsin for binary classification, available through scikit-learn. The latter is used strictly as a machine learning exercise, not as a clinical diagnostic tool.

## Getting started

Clone the repository and create an isolated Python environment:

```bash
git clone https://github.com/mihaidld/machine-learning-fundamentals.git
cd machine-learning-fundamentals
python -m venv .venv
source .venv/bin/activate
pip install notebook numpy pandas matplotlib seaborn scikit-learn
jupyter notebook
```

Open the notebooks in the order listed above. Some datasets may require an internet connection to download on the first run.

## Scope

This repository is a learning portfolio rather than a production machine learning system. It contains coursework and complementary practice and will evolve as I progress in applied AI.
