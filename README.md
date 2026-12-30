# Fairness-Aware Income Prediction

A PyTorch machine-learning project exploring fairness in income prediction using the UCI Adult Income dataset.

## Project Overview

This project investigates whether a binary income classifier performs equally well across male and female groups, and whether common bias mitigation methods reduce measured disparities.

## Model and Methods

- Multilayer perceptron (MLP) built in PyTorch
- 14 input features, two hidden layers of 64 neurons, ReLU activations and a sigmoid output
- Baseline training with binary cross-entropy and SGD
- Fairness evaluation using true-positive rates and the equal opportunity gap
- Bias mitigation experiments using oversampling and sample reweighting

## Results

| Model | Test Accuracy | Equal Opportunity Gap |
|---|---:|---:|
| Baseline MLP | 84.61% | 12.51 pp |
| Oversampling | 83.19% | 20.69 pp |
| Reweighting | 83.90% | 16.25 pp |

Neither intervention reduced the final equal opportunity gap in these experiments. The results highlight why fairness interventions need to be evaluated rather than assumed effective.

## Dataset

[UCI Adult Income Dataset](https://archive.ics.uci.edu/dataset/2/adult)

The dataset is not included in this repository.

## Project Files

- `notebooks/Adult_Income_Fairness_Audit.ipynb` — model development, training and evaluation
- `figures/` — results visualizations

## Tools

Python, PyTorch, Pandas, NumPy, Scikit-learn and Matplotlib.

## Limitations

The experiments use the dataset's binary sex labels and one reported evaluation run per method. Equal opportunity gaps are calculated from group true-positive rates.

The notebook is an educational research experiment, not a production decision-making system.
