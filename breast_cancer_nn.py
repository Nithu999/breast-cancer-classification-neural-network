"""
Breast Cancer Classification Using a Neural Network from Scratch (NumPy).

This module builds, trains, evaluates, and visualizes a two-layer feedforward
neural network implemented entirely from scratch using NumPy on the
Scikit-learn Breast Cancer Wisconsin (Diagnostic) dataset.

Note:
    This project is strictly for educational and portfolio purposes.
    It is NOT a clinical diagnostic tool and must not be used for medical decisions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn.datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Activation & Loss Functions
# ---------------------------------------------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute the numerically stable sigmoid activation function."""
    x_clipped = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-15) -> float:
    """Compute binary cross-entropy loss with clipping for numerical stability."""
    y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)
    loss = -np.mean(
        y_true * np.log(y_pred_clipped) + (1.0 - y_true) * np.log(1.0 - y_pred_clipped)
    )
    return float(loss)


# ---------------------------------------------------------------------------
# Neural Network Class (From Scratch with NumPy)
# ---------------------------------------------------------------------------

class BreastCancerNeuralNetwork:
    """
    Two-layer fully connected neural network trained with batch gradient descent.

    Architecture:
        Input Layer  -> (n_features,)
        Hidden Layer -> (hidden_size,) with Sigmoid activation
        Output Layer -> (1,)           with Sigmoid activation
    """

    def __init__(
        self,
        input_size: int = 30,
        hidden_size: int = 16,
        learning_rate: float = 0.1,
        seed: int = 3,
    ) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.seed = seed

        rng = np.random.default_rng(seed)

        # Xavier/Glorot normal initialization helps stabilize sigmoid gradients
        w1_std = np.sqrt(1.0 / input_size)
        w2_std = np.sqrt(1.0 / hidden_size)

        self.W1: np.ndarray = rng.normal(0.0, w1_std, size=(input_size, hidden_size))
        self.b1: np.ndarray = np.zeros((1, hidden_size))

        self.W2: np.ndarray = rng.normal(0.0, w2_std, size=(hidden_size, 1))
        self.b2: np.ndarray = np.zeros((1, 1))

        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_accuracy": [],
            "val_accuracy": [],
        }

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Perform forward propagation through hidden and output layers."""
        Z1 = np.dot(X, self.W1) + self.b1
        A1 = sigmoid(Z1)

        Z2 = np.dot(A1, self.W2) + self.b2
        A2 = sigmoid(Z2)

        return Z1, A1, Z2, A2

    def backward(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        A1: np.ndarray,
        A2: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute gradients via backpropagation for binary cross-entropy + sigmoid."""
        m = X.shape[0]

        # Output layer gradient (simplifies to A2 - Y for BCE loss with sigmoid output)
        dZ2 = A2 - Y
        dW2 = np.dot(A1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m

        # Hidden layer gradient
        dZ1 = np.dot(dZ2, self.W2.T) * A1 * (1.0 - A1)
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        return dW1, db1, dW2, db2

    def update_parameters(
        self,
        dW1: np.ndarray,
        db1: np.ndarray,
        dW2: np.ndarray,
        db2: np.ndarray,
    ) -> None:
        """Update network weights and biases using batch gradient descent."""
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2

    def fit(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        epochs: int = 1000,
        X_val: np.ndarray | None = None,
        Y_val: np.ndarray | None = None,
        log_every: int = 100,
    ) -> Dict[str, List[float]]:
        """Train the neural network and record loss/accuracy history."""
        for epoch in range(epochs):
            # Forward pass
            _, A1, _, A2 = self.forward(X_train)

            # Backward pass
            dW1, db1, dW2, db2 = self.backward(X_train, Y_train, A1, A2)

            # Parameter update
            self.update_parameters(dW1, db1, dW2, db2)

            # Metrics tracking
            train_loss = binary_cross_entropy(Y_train, A2)
            train_preds = (A2 >= 0.5).astype(int)
            train_acc = float(np.mean(train_preds == Y_train))

            self.history["train_loss"].append(train_loss)
            self.history["train_accuracy"].append(train_acc)

            if X_val is not None and Y_val is not None:
                _, _, _, A2_val = self.forward(X_val)
                val_loss = binary_cross_entropy(Y_val, A2_val)
                val_preds = (A2_val >= 0.5).astype(int)
                val_acc = float(np.mean(val_preds == Y_val))
                self.history["val_loss"].append(val_loss)
                self.history["val_accuracy"].append(val_acc)

            if log_every > 0 and (epoch % log_every == 0 or epoch == epochs - 1):
                msg = (
                    f"Epoch {epoch:4d}/{epochs} | "
                    f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}"
                )
                if X_val is not None and Y_val is not None:
                    msg += f" | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
                print(msg)

        return self.history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return predicted probabilities for class 1 (Benign)."""
        _, _, _, A2 = self.forward(X)
        return A2

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Convert predicted probabilities into binary class labels."""
        return (self.predict_proba(X) >= threshold).astype(int)


# ---------------------------------------------------------------------------
# Data Loading & Preprocessing
# ---------------------------------------------------------------------------

def load_and_preprocess_data(
    test_size: float = 0.2,
    random_state: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, StandardScaler, np.ndarray]:
    """
    Load the Scikit-learn breast cancer dataset, inspect nulls, split stratified,
    and standardize features.

    Target encoding in Scikit-learn:
        0 = Malignant
        1 = Benign
    """
    dataset = sklearn.datasets.load_breast_cancer()
    data_frame = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    data_frame["label"] = dataset.target

    X = data_frame.drop(columns="label")
    Y = data_frame["label"]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=test_size,
        random_state=random_state,
        stratify=Y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    Y_train_arr = np.asarray(Y_train, dtype=np.float64).reshape(-1, 1)
    Y_test_arr = np.asarray(Y_test, dtype=np.float64).reshape(-1, 1)

    return (
        X_train_scaled,
        X_test_scaled,
        Y_train_arr,
        Y_test_arr,
        data_frame,
        scaler,
        dataset.target_names,
    )


# ---------------------------------------------------------------------------
# Evaluation Metrics (From Scratch with NumPy)
# ---------------------------------------------------------------------------

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float | np.ndarray]:
    """
    Compute confusion matrix and binary classification metrics using NumPy.

    Positive class = 1 (Benign), Negative class = 0 (Malignant).
    """
    y_t = y_true.astype(int).ravel()
    y_p = y_pred.astype(int).ravel()

    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    tn = int(np.sum((y_t == 0) & (y_p == 0)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    # Also report malignant (class 0) precision and recall for completeness
    malignant_precision = tn / (tn + fn) if (tn + fn) else 0.0
    malignant_recall = tn / (tn + fp) if (tn + fp) else 0.0

    confusion_matrix = np.array([[tn, fp], [fn, tp]], dtype=int)

    return {
        "confusion_matrix": confusion_matrix,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "specificity": float(specificity),
        "malignant_precision": float(malignant_precision),
        "malignant_recall": float(malignant_recall),
    }


def print_evaluation_report(metrics: Dict[str, float | np.ndarray]) -> None:
    """Print a clean formatted summary of model evaluation metrics."""
    cm = metrics["confusion_matrix"]
    print("\n=== Test Set Evaluation ===")
    print(f"Accuracy             : {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
    print(f"Precision (Benign=1) : {metrics['precision']:.4f}")
    print(f"Recall (Benign=1)    : {metrics['recall']:.4f}")
    print(f"F1-Score (Benign=1)  : {metrics['f1_score']:.4f}")
    print(f"Specificity (Mal.=0) : {metrics['specificity']:.4f}")
    print(f"Precision (Mal.=0)   : {metrics['malignant_precision']:.4f}")
    print(f"Recall (Mal.=0)      : {metrics['malignant_recall']:.4f}")
    print("\nConfusion Matrix (rows = Actual, cols = Predicted):")
    print("                 Pred: Malignant (0)   Pred: Benign (1)")
    print(f"Actual: Mal. (0)      {cm[0, 0]:>8d}            {cm[0, 1]:>8d}")
    print(f"Actual: Ben. (1)      {cm[1, 0]:>8d}            {cm[1, 1]:>8d}")


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------

def plot_class_distribution(data_frame: pd.DataFrame, save_path: Path) -> None:
    """Plot and save the dataset class distribution bar chart."""
    counts = data_frame["label"].value_counts().sort_index()
    labels = ["Malignant (0)", "Benign (1)"]
    colors = ["#c0392b", "#2980b9"]

    fig, ax = plt.subplots(figsize=(6, 4.2))
    bars = ax.bar(labels, counts.values, color=colors, width=0.55, edgecolor="white")
    for bar, count in zip(bars, counts.values):
        pct = 100.0 * count / len(data_frame)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 6,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Breast Cancer Dataset Class Distribution", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Samples", fontsize=10)
    ax.set_ylim(0, max(counts.values) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: Dict[str, List[float]], save_path: Path) -> None:
    """Plot and save training/validation loss and accuracy curves."""
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Loss subplot
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#2980b9", linewidth=2)
    if history["val_loss"]:
        axes[0].plot(epochs, history["val_loss"], label="Test/Val Loss", color="#e67e22", linewidth=2, linestyle="--")
    axes[0].set_title("Binary Cross-Entropy Loss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=10)
    axes[0].set_ylabel("Loss", fontsize=10)
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Accuracy subplot
    axes[1].plot(epochs, history["train_accuracy"], label="Train Accuracy", color="#27ae60", linewidth=2)
    if history["val_accuracy"]:
        axes[1].plot(epochs, history["val_accuracy"], label="Test/Val Accuracy", color="#8e44ad", linewidth=2, linestyle="--")
    axes[1].set_title("Classification Accuracy", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=10)
    axes[1].set_ylabel("Accuracy", fontsize=10)
    axes[1].set_ylim(0.0, 1.03)
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, save_path: Path) -> None:
    """Plot and save an annotated confusion matrix heatmap using Matplotlib."""
    class_names = ["Malignant (0)", "Benign (1)"]
    cell_labels = [["TN", "FP"], ["FN", "TP"]]

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_names, fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=8)
    ax.set_ylabel("Actual Label", fontsize=11, labelpad=8)
    ax.set_title("Confusion Matrix (Test Set)", fontsize=12, fontweight="bold", pad=12)

    threshold = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > threshold else "#1a1a1a"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cell_labels[i][j]})",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_prediction_probabilities(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    save_path: Path,
) -> None:
    """Plot predicted probability histogram grouped by true tumor class."""
    y_t = y_true.ravel()
    probs = y_proba.ravel()

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bins = np.linspace(0.0, 1.0, 21)

    ax.hist(
        probs[y_t == 0],
        bins=bins,
        alpha=0.65,
        color="#c0392b",
        label="True Malignant (0)",
        edgecolor="white",
    )
    ax.hist(
        probs[y_t == 1],
        bins=bins,
        alpha=0.65,
        color="#2980b9",
        label="True Benign (1)",
        edgecolor="white",
    )
    ax.axvline(0.5, color="#2c3e50", linestyle="--", linewidth=1.8, label="Decision Threshold (0.50)")

    ax.set_title("Predicted Probability Distribution on Test Set", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Probability of Benign (Class 1)", fontsize=10)
    ax.set_ylabel("Number of Samples", fontsize=10)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    output_dir = Path("images")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & preprocess data
    (
        X_train,
        X_test,
        Y_train,
        Y_test,
        data_frame,
        _scaler,
        target_names,
    ) = load_and_preprocess_data(test_size=0.2, random_state=2)

    print("Dataset shape:", data_frame.shape)
    print("Missing values:", int(data_frame.isnull().sum().sum()))
    print(f"Class mapping: 0 = {target_names[0].capitalize()}, 1 = {target_names[1].capitalize()}")
    print("Class counts:\n", data_frame["label"].value_counts().sort_index().to_string())
    print(f"Training samples: {X_train.shape[0]} | Testing samples: {X_test.shape[0]}\n")

    # 2. Build & train neural network from scratch
    model = BreastCancerNeuralNetwork(
        input_size=X_train.shape[1],
        hidden_size=16,
        learning_rate=0.1,
        seed=3,
    )
    history = model.fit(
        X_train,
        Y_train,
        epochs=1000,
        X_val=X_test,
        Y_val=Y_test,
        log_every=100,
    )

    # 3. Evaluate on test set
    y_test_proba = model.predict_proba(X_test)
    y_test_pred = (y_test_proba >= 0.5).astype(int)
    metrics = compute_classification_metrics(Y_test, y_test_pred)
    print_evaluation_report(metrics)

    # 4. Predict a single sample
    sample_index = 0
    sample_features = X_test[sample_index].reshape(1, -1)
    sample_prob = float(model.predict_proba(sample_features)[0, 0])
    sample_pred = int(sample_prob >= 0.5)
    sample_actual = int(Y_test[sample_index, 0])

    label_map = {0: "Malignant", 1: "Benign"}
    print("\n=== Single Sample Prediction ===")
    print(f"Sample index (X_test[{sample_index}])")
    print(f"Predicted probability (Benign): {sample_prob:.4f}")
    print(f"Predicted class               : {label_map[sample_pred]} ({sample_pred})")
    print(f"Actual class                  : {label_map[sample_actual]} ({sample_actual})")

    # 5. Save visualizations
    plot_class_distribution(data_frame, output_dir / "class_distribution.png")
    plot_training_curves(history, output_dir / "training_curves.png")
    plot_confusion_matrix(metrics["confusion_matrix"], output_dir / "confusion_matrix.png")
    plot_prediction_probabilities(Y_test, y_test_proba, output_dir / "prediction_probabilities.png")
    print(f"\nSaved visualizations to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
