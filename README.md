# Email Spam Classification using Logistic Regression

A machine learning project implementing logistic regression with L2 regularization for binary email classification (spam vs. ham). This project demonstrates the effect of stop words filtering on classification accuracy.

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Algorithm Details](#algorithm-details)

## 🎯 Overview

This project implements a **Logistic Regression classifier** for spam email detection using:
- **Gradient Descent** optimization with 100 iterations
- **L2 Regularization** (Ridge) to prevent overfitting
- **Stop words filtering** to compare performance impact
- **Sigmoid activation function** for binary classification

The classifier processes email text files, extracts token frequencies, and learns weights to distinguish between spam and legitimate (ham) emails.

## 📁 Project Structure

```
logistic-regression/
├── src/
│   ├── LogisticRegressionWithoutStopWords.py    # Classifier with stop words filtering
│   └── LogisticRegressionWithStopWords.py       # Classifier without stop words filtering
├── data/
│   └── stopwords.txt                             # Common English stop words
├── docs/
│   └── report.md                                 # Detailed analysis and results
├── images/
│   ├── image.png                                 # Results visualization
│   └── image-1.png                               # Results visualization
└── README.md                                      # This file
```

## 🔧 Requirements

- Python 3.6 or higher
- NumPy

## 📦 Installation

1. Clone this repository:
```bash
git clone https://github.com/mohanakrishnavh/logistic-regression.git
cd logistic-regression
```

2. Install required dependencies:
```bash
pip install numpy
```

## 🚀 Usage

### Running Logistic Regression WITH Stop Words Filtering

This version filters out common English stop words before training:

```bash
python src/LogisticRegressionWithoutStopWords.py <train-data-path> <test-data-path>
```

**Example:**
```bash
python src/LogisticRegressionWithoutStopWords.py hw2_train/train hw2_test/test
```

**Expected Output:**
```
Logistic Regression with stop words:
Number of ham files classified successfully: 326
Ham files not classified successfully: 22
Number of spam files classified successfully: 119
Spam files not classified successfully: 11
Accuracy: 95.18828451882845
```

### Running Logistic Regression WITHOUT Stop Words Filtering

This version uses all words including common stop words:

```bash
python src/LogisticRegressionWithStopWords.py <train-data-path> <test-data-path>
```

**Example:**
```bash
python src/LogisticRegressionWithStopWords.py hw2_train/train hw2_test/test
```

**Expected Output:**
```
Logistic Regression without stop words:
Number of ham files classified successfully: 325
Number of ham files not classified successfully: 23
Number of spam files classified successfully: 106
Number of spam files not classified successfully: 24
Accuracy: 92.25941422594143
```

## 📊 Results

| Method | Stop Words Removed | Accuracy |
|--------|-------------------|----------|
| Logistic Regression | ✅ Yes | **95.19%** |
| Logistic Regression | ❌ No | 92.26% |

### Key Findings:

1. **Stop Words Impact**: Removing stop words improved accuracy by **~3%** (from 92.26% to 95.19%)
2. **Reason**: Stop words appear equally in both spam and ham emails, adding noise without discriminative value
3. **Dimensionality**: Filtering stop words reduces the feature space, leading to better generalization

## 🧮 Algorithm Details

### Hyperparameters

- **Learning Rate (η)**: 0.001
- **Regularization Parameter (λ)**: 3
- **Iterations**: 100

### Key Components

1. **Sigmoid Function**: Maps weighted sum to probability (0-1 range)
   ```
   σ(x) = 1 / (1 + e^(-x))
   ```

2. **Gradient Descent**: Iteratively updates weights to minimize classification error

3. **L2 Regularization**: Prevents overfitting by penalizing large weights
   ```
   w_new = w_old + η * (gradient - λ * w_old)
   ```

4. **Classification Threshold**: 
   - Probability > 0.5 → Ham (legitimate email)
   - Probability ≤ 0.5 → Spam

For detailed mathematical formulations and algorithm analysis, see [docs/report.md](docs/report.md).

## 📝 Notes

- The `stopwords.txt` file contains common English words (e.g., "the", "is", "at") that are filtered out
- Training data should be organized with `/ham` and `/spam` subdirectories
- Email files are read with ISO-8859-1 encoding to handle special characters
- The classifier uses token frequency as features (bag-of-words model)

## 👤 Author

**Mohanakrishna Vanamala Hariprasad**

## 📄 License

This project is part of a machine learning assignment for educational purposes.

