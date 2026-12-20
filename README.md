# Breast Cancer Classification Using a Neural Network (From Scratch in NumPy)

A binary classification project that implements a two-layer feedforward neural network **entirely from scratch using NumPy** to classify tumors as **Malignant** or **Benign** on the Scikit-learn Breast Cancer Wisconsin (Diagnostic) dataset.

> **Disclaimer:** This project is strictly for educational and portfolio demonstration purposes. It is **not** a clinical diagnostic system and must not be used for medical advice or patient diagnosis.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset Description](#dataset-description)
- [Neural Network Architecture](#neural-network-architecture)
- [Key Improvements Over the Baseline Script](#key-improvements-over-the-baseline-script)
- [Evaluation & Visualizations](#evaluation--visualizations)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Reproducibility Notes](#reproducibility-notes)
- [License](#license)

---

## Project Overview

This repository demonstrates core deep learning fundamentals without relying on high-level frameworks like PyTorch or TensorFlow:

- Data loading, inspection, and missing-value verification
- Stratified train/test splitting to preserve class balance
- Feature standardization (`StandardScaler` fitted **only** on training data to avoid leakage)
- Numerically stable sigmoid activation and binary cross-entropy loss
- Forward propagation, backpropagation, and batch gradient descent implemented manually in NumPy
- Full evaluation suite computed from scratch: confusion matrix, accuracy, precision, recall, F1-score, and specificity
- Automated visual reports saved to `images/`

---

## Dataset Description

The project uses the **Breast Cancer Wisconsin (Diagnostic)** dataset bundled with `scikit-learn` (`sklearn.datasets.load_breast_cancer`):

- **Samples:** 569 tumor biopsies
- **Features:** 30 numeric measurements computed from digitized images of fine needle aspirate (FNA) of breast masses (mean, standard error, and "worst"/largest values for 10 cell-nucleus properties such as radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension)
- **Missing values:** 0
- **Target encoding:**
  - `0` = **Malignant** (212 samples)
  - `1` = **Benign** (357 samples)

---

## Neural Network Architecture

```text
Input Layer (30 features)
        │
        ▼
Hidden Layer (16 neurons, Sigmoid activation, Xavier initialization)
        │
        ▼
Output Layer (1 neuron, Sigmoid activation -> probability of Benign)
```

### Training Equations

1. **Forward Propagation**
   - $Z_1 = XW_1 + b_1,\quad A_1 = \sigma(Z_1)$
   - $Z_2 = A_1W_2 + b_2,\quad A_2 = \sigma(Z_2)$

2. **Binary Cross-Entropy Loss**
   - $\mathcal{L} = -\frac{1}{m}\sum_{i=1}^{m}\left[y_i\log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)\right]$

3. **Backpropagation**
   - $dZ_2 = A_2 - Y$
   - $dW_2 = \frac{1}{m}A_1^T dZ_2,\quad db_2 = \frac{1}{m}\sum dZ_2$
   - $dZ_1 = (dZ_2 W_2^T) \odot A_1(1 - A_1)$
   - $dW_1 = \frac{1}{m}X^T dZ_1,\quad db_1 = \frac{1}{m}\sum dZ_1$

4. **Batch Gradient Descent**
   - $W \leftarrow W - \alpha\, dW,\quad b \leftarrow b - \alpha\, db$

**Default Hyperparameters:** `hidden_size=16`, `learning_rate=0.1`, `epochs=1000`, `test_size=0.2` (stratified), `random_state=2`, `seed=3`.

---

## Key Improvements Over the Baseline Script

| Area | Baseline Script | Improved Implementation |
| --- | --- | --- |
| **Numerical Stability** | Raw `np.exp(-x)` in `sigmoid` | Clipped input (`[-500, 500]`) to prevent overflow warnings |
| **Initialization** | Fixed `randn * 0.1` scaling | Xavier/Glorot normal initialization (`sqrt(1 / fan_in)`) |
| **Hidden Layer** | 2 neurons (very low capacity) | Configurable layer (default 16 neurons) |
| **Data Splitting** | Random 80/20 split | Stratified 80/20 split (`stratify=Y`) |
| **Training Monitoring** | Printed epoch number only | Tracks Binary Cross-Entropy loss and accuracy on train & test sets |
| **Evaluation** | Accuracy only | Confusion matrix, accuracy, precision, recall, F1-score, specificity, and malignant-class metrics |
| **Code Structure** | Single flat script | Modular `BreastCancerNeuralNetwork` class + reusable helper functions |
| **Visualizations** | Unused `matplotlib` import | Generates 4 publication-quality PNG plots automatically |

---

## Evaluation & Visualizations

Running `breast_cancer_nn.py` or executing all cells in `breast_cancer_classification.ipynb` computes real test-set metrics and saves the following charts into `images/`:

1. `images/class_distribution.png` — Class balance of Malignant vs. Benign samples
2. `images/training_curves.png` — Binary cross-entropy loss and accuracy curves across 1,000 epochs
3. `images/confusion_matrix.png` — Annotated confusion matrix (`TN`, `FP`, `FN`, `TP`)
4. `images/prediction_probabilities.png` — Predicted probability distribution by true class with the `0.50` threshold

### Verified Results

The script was executed on the Scikit-learn Breast Cancer Wisconsin (Diagnostic) dataset using the repository's default settings:

- Train/test split: 80/20, stratified, `random_state=2`
- Training samples: 455
- Test samples: 114
- Hidden neurons: 16
- Learning rate: 0.1
- Epochs: 1,000
- Weight initialization seed: 3
- Decision threshold: 0.50

| Test-set metric | Result |
| --- | ---: |
| Accuracy | **98.25%** |
| Precision (Benign = 1) | 0.9730 |
| Recall (Benign = 1) | 1.0000 |
| F1-score (Benign = 1) | 0.9863 |
| Specificity (Malignant = 0) | 0.9524 |
| Precision (Malignant = 0) | 1.0000 |
| Recall (Malignant = 0) | 0.9524 |

**Confusion matrix** (rows = actual class; columns = predicted class):

|  | Predicted Malignant (0) | Predicted Benign (1) |
| --- | ---: | ---: |
| Actual Malignant (0) | 40 | 2 |
| Actual Benign (1) | 0 | 72 |

The model correctly classified 112 of 114 test samples in this run. These results come from one fixed train/test split and are not a guarantee of performance on other data.

**Evaluation note:** The current training script reports test-set loss and accuracy at intervals so the curves can be visualized. Do not use these test-set observations to tune hyperparameters; doing so would make the test set part of the model-development process. For a more rigorous experiment, create a separate validation split and reserve the test set for one final evaluation.

### Generated Visualizations

The following four PNG files were generated successfully by running `python breast_cancer_nn.py`:

| File | Description |
| --- | --- |
| `images/class_distribution.png` | Dataset class counts |
| `images/training_curves.png` | Training and test loss/accuracy across epochs |
| `images/confusion_matrix.png` | Test-set confusion matrix |
| `images/prediction_probabilities.png` | Predicted benign probabilities grouped by true class |


---

## Repository Structure

```text
breast-cancer-classification-neural-network/
├── breast_cancer_classification.ipynb   # Step-by-step documented Jupyter Notebook
├── breast_cancer_nn.py                  # Modular NumPy implementation & plotting script
├── images/                              # Generated automatically when the code is run
├── requirements.txt                     # Python package dependencies
├── .gitignore                           # Excludes checkpoints, venvs, temp files, secrets
└── README.md                            # Project documentation
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/breast-cancer-classification-neural-network.git
cd breast-cancer-classification-neural-network
```

### 2. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the Python script

```bash
python breast_cancer_nn.py
```

This prints dataset details, training progress, test-set evaluation metrics, and a single-sample prediction, and saves all plots to `images/`.

### 4. Or explore the Jupyter Notebook

```bash
jupyter notebook breast_cancer_classification.ipynb
```

---

## Reproducibility Notes

- Random seeds are fixed (`random_state=2` for train/test splitting and `seed=3` for weight initialization via `np.random.default_rng`).
- Minor floating-point variations may occur across different NumPy/BLAS versions or hardware platforms.

---

## License

This project is intended for educational and portfolio use. Feel free to adapt it with attribution.
