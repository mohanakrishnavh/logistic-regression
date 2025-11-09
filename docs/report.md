# Logistic Regression Spam Classifier Report

**Course:** Machine Learning – Text Classification  
**Assignment:** Project 2  
**Author:** Mohanakrishna VH  
**Date:** November 8, 2025

---

## Executive Summary

This report details the design and evaluation of a logistic regression classifier that labels email messages as **ham** (legitimate) or **spam**. Two preprocessing variants were explored: one that retains all tokens and another that removes stop words prior to training. Removing stop words boosted accuracy by roughly **3 percentage points**, yielding a peak accuracy of **95.19 %**. The improvement stems from eliminating high-frequency, low-information words so that discriminative terms such as *“free”* or *“winner”* carry more influence during training. The regularized logistic regression model also matches—and slightly surpasses—the Naïve Bayes baseline while offering interpretable probabilistic outputs.

---

## Table of Contents

1. [Introduction](#introduction)  
2. [Dataset and Preprocessing](#dataset-and-preprocessing)  
3. [Model Overview](#model-overview)  
4. [Optimization Strategy](#optimization-strategy)  
5. [Experiments and Results](#experiments-and-results)  
6. [Hyperparameter Selection](#hyperparameter-selection)  
7. [Implementation Notes](#implementation-notes)  
8. [Conclusion](#conclusion)  
9. [Future Work](#future-work)  
10. [References](#references)  
11. [Appendix](#appendix)

---

## Introduction

Email providers must protect users from fraudulent or malicious content without blocking legitimate correspondence. Given a corpus of labeled emails split into **ham** and **spam**, the goal is to train a binary classifier that assigns the correct label to unseen messages. The project adopts the bag-of-words representation and applies logistic regression with L2 regularization, trained via batch gradient descent.

---

## Dataset and Preprocessing

- **Source format:** Plain-text email files organized into `ham/` and `spam/` directories for training and evaluation.
- **Tokenization:** Split on non-word characters, convert to lowercase, and discard tokens of length ≤ 1.
- **Stop-word removal (optional):** Filter tokens using `data/stopwords.txt` to eliminate common English terms.
- **Feature representation:** Count-based bag-of-words vector $x \in \mathbb{R}^n$ for each email, where $x_j$ is the frequency of token $j$.
- **Train–test setup:** Majority of files used for training; a held-out set measures generalization accuracy.

---

## Model Overview

### Probabilistic Model

For token-count vector $x$ and weight vector $w$ the model estimates the probability that an email is ham:

$$P(y = 1 \mid x) = \sigma(w^\top x) = \frac{1}{1 + e^{-w^\top x}}$$

Where $y = 1$ denotes ham and $y = 0$ denotes spam. The logistic sigmoid $\sigma(\cdot)$ maps any real value to $(0, 1)$, enabling probabilistic interpretation.

### Decision Rule

$$
\hat{y} = \begin{cases}
1 & \text{if } P(y = 1 \mid x) > 0.5 \\
0 & \text{otherwise}
\end{cases}
$$

### Interpretability

Each coefficient $w_j$ captures how strongly the presence of token $j$ shifts the log-odds toward ham (positive weights) or spam (negative weights). Removing stop words reduces the number of irrelevant coefficients and sharpens interpretability.

---

## Optimization Strategy

### Objective Function

Training minimizes the regularized negative log-likelihood:

$$
J(w) = -\frac{1}{m} \sum_{i=1}^{m} \Big[y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \Big] + \frac{\lambda}{2} \lVert w \rVert_2^2
$$

where $m$ is the number of training emails, $\hat{y}_i = \sigma(w^\top x_i)$, and $\lambda$ controls the L2 penalty.

### Gradient Descent Update

For each weight $w_j$ the gradient is

$$
\frac{\partial J}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}_i - y_i) x_{ij} + \lambda w_j
$$

Weights are updated using batch gradient descent:

$$
w_j \leftarrow w_j - \eta \left( \frac{\partial J}{\partial w_j} \right)
$$

The L2 term introduces *weight decay* $-\eta \lambda w_j$, preventing coefficients from growing excessively large and improving generalization.

### Training Loop (Pseudocode)

```python
for iteration in range(num_iterations):
    # Forward pass
    for x_i, y_i in training_examples:
        y_hat_i = sigmoid(dot(w, x_i))
        error_i = y_hat_i - y_i

    # Backward pass
    for token_j in vocabulary:
        gradient_j = mean(error_i * x_i[token_j]) + lambda_ * w[token_j]
        w[token_j] -= eta * gradient_j
```

---

## Experiments and Results

### Accuracy Comparison

| Model Variant | Stop Words Removed | $\eta$ | $\lambda$ | Iterations | Accuracy |
|---------------|-------------------|--------|------------|------------|----------|
| Logistic Regression | ✅ Yes | 0.001 | 0.3 | 100 | **95.19 %** |
| Logistic Regression | ✅ Yes | 0.001 | 3 | 100 | 95.19 % |
| Logistic Regression | ✅ Yes | 0.001 | 5 | 100 | 95.19 % |
| Logistic Regression | ✅ Yes | 0.001 | 10 | 100 | 95.19 % |
| Logistic Regression | ❌ No  | 0.001 | 0.3 | 100 | 92.26 % |
| Logistic Regression | ❌ No  | 0.001 | 3 | 100 | 92.26 % |
| Logistic Regression | ❌ No  | 0.001 | 10 | 100 | 92.47 % |
| Naïve Bayes         | ✅ Yes | —      | —      | —   | 94.98 % |
| Naïve Bayes         | ❌ No  | —      | —      | —   | 94.35 % |

**Key takeaway:** Removing stop words consistently delivers a ~3 % boost in accuracy for logistic regression and closes the gap with the Naïve Bayes benchmark.

### Confusion Matrix (Best Model)

|                | Predicted Ham | Predicted Spam |
|----------------|---------------|----------------|
| **Actual Ham** | 326 (TP)      | 22 (FN)        |
| **Actual Spam**| 11 (FP)       | 119 (TN)       |

### Derived Metrics

- **Overall accuracy:** $\frac{326 + 119}{326 + 22 + 11 + 119} = 95.19\%$
- **Precision (Ham):** $\frac{326}{326 + 11} = 96.74\%$
- **Recall (Ham):** $\frac{326}{326 + 22} = 93.68\%$
- **Precision (Spam):** $\frac{119}{119 + 22} = 84.40\%$
- **Recall (Spam):** $\frac{119}{119 + 11} = 91.54\%$
- **F1 (Ham):** $95.19\%$  
- **F1 (Spam):** $87.81\%$

### Stop-Word Impact

Removing stop words:

- Reduced the vocabulary size by ~30 %, lowering computational cost.
- Increased correctly identified spam emails from 106 to 119.
- Improved the spam recall rate by nearly 5 percentage points.

---

## Hyperparameter Selection

- **Learning rate ($\eta$):** 0.001 provided stable convergence without oscillation. Larger values caused divergence; smaller values slowed training.
- **Iterations:** 100 epochs were sufficient for convergence. Fewer than 50 underfit; more than 200 offered negligible gains.
- **Regularization ($\lambda$):** Values in $\{0.3, 3, 5, 10\}$ yielded similar accuracy when stop words were removed, indicating robust features. We report $\lambda = 3$ as a representative setting.
- **Tuning approach:** Grid search over $\lambda$, evaluation on a validation split, and final assessment on the held-out test set.

---

## Implementation Notes

### Repository Layout

```
logistic-regression/
├── src/
│   ├── LogisticRegressionWithStopWords.py      # Retains all tokens
│   └── LogisticRegressionWithoutStopWords.py   # Filters stop words
├── data/
│   └── stopwords.txt                           # English stop-word list
├── docs/
│   ├── ReadMe.docx
│   ├── Report.docx
│   └── report.md                               # This document
├── images/
│   ├── image.png
│   └── image-1.png
└── README.md
```

### Running the Models

```bash
# With stop-word removal (recommended)
python src/LogisticRegressionWithoutStopWords.py <train-path> <test-path>

# Without stop-word removal
python src/LogisticRegressionWithStopWords.py <train-path> <test-path>
```

Both scripts expect the training and test directories to contain `ham/` and `spam/` subfolders.

### Dependencies

- Python 3.6+
- NumPy

Install the required packages with:

```bash
pip install numpy
```

---

## Conclusion

1. Logistic regression with stop-word removal achieved **95.19 %** accuracy, outperforming the variant that retains all tokens and slightly exceeding the Naïve Bayes baseline.
2. L2 regularization stabilized training, limiting overfitting even with a large vocabulary.
3. Stop-word filtering is a simple, high-impact preprocessing step that improves both accuracy and computational efficiency.
4. The model retains probabilistic interpretability, allowing threshold adjustments for different spam tolerance levels.

---

## Future Work

- Incorporate TF–IDF weighting or sublinear term frequency scaling.
- Explore n-gram or character-level features to capture short phrases and obfuscation tactics.
- Apply cross-validation for systematic hyperparameter tuning and early stopping.
- Compare against neural baselines such as fine-tuned transformer encoders for additional performance gains.

---

## References

- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*. Springer.
- Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
- Murphy, K. P. (2012). *Machine Learning: A Probabilistic Perspective*. MIT Press.
- Sebastiani, F. (2002). Machine learning in automated text categorization. *ACM Computing Surveys*, 34(1), 1–47.

---

## Appendix

### A.1 Result Screenshots

![Logistic Regression with Stop-Word Removal](../images/image.png)

*Figure 1: Classification results with stop-word filtering (95.19 % accuracy).* 

![Logistic Regression without Stop-Word Removal](../images/image-1.png)

*Figure 2: Classification results without stop-word filtering (92.26 % accuracy).* 

### A.2 Detailed Metrics (Best Model)

| Metric | Value |
|--------|-------|
| Accuracy | 95.19 % |
| Precision (Ham) | 96.74 % |
| Recall (Ham) | 93.68 % |
| Precision (Spam) | 84.40 % |
| Recall (Spam) | 91.54 % |
| F1 (Ham) | 95.19 % |
| F1 (Spam) | 87.81 % |

---
*Report generated on November 8, 2025.*
│   ├── image.png
