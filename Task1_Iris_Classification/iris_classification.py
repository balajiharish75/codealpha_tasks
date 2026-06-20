"""
Task 1: Iris Flower Classification
CodeAlpha Data Science Internship

Classifies Iris flower species (setosa, versicolor, virginica)
based on sepal and petal measurements using machine learning.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    """Load the Iris dataset."""
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    df["target"] = iris.target
    return df, iris.target_names


def explore_data(df):
    """Perform exploratory data analysis."""
    print("=" * 60)
    print("IRIS FLOWER CLASSIFICATION - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    print(f"\nDataset Shape: {df.shape}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nStatistical Summary:\n{df.describe()}")
    print(f"\nSpecies Distribution:\n{df['species'].value_counts()}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Feature Distributions by Species", fontsize=16)

    features = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
    for idx, feature in enumerate(features):
        ax = axes[idx // 2][idx % 2]
        for species in df["species"].unique():
            subset = df[df["species"] == species]
            ax.hist(subset[feature], alpha=0.6, label=species, bins=15)
        ax.set_title(feature.title())
        ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_distributions.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df.drop("species", axis=1).corr(), annot=True, cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for idx, feature in enumerate(features):
        sns.boxplot(x="species", y=feature, data=df, ax=axes[idx])
        axes[idx].set_title(feature.title())
    plt.suptitle("Feature Boxplots by Species", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "boxplots.png"), dpi=150)
    plt.close()

    print("\nPlots saved to outputs/ directory.")


def prepare_data(df):
    """Prepare features and target for model training."""
    X = df.drop(["species", "target"], axis=1)
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_models(X_train, y_train):
    """Train multiple classifiers and compare performance."""
    models = {
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Support Vector Machine": SVC(kernel="rbf", random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    results = {}
    print("\n" + "=" * 60)
    print("MODEL TRAINING & CROSS-VALIDATION")
    print("=" * 60)

    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        model.fit(X_train, y_train)
        results[name] = {
            "model": model,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
        }
        print(f"\n{name}:")
        print(f"  CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    return results


def evaluate_models(results, X_test, y_test, target_names):
    """Evaluate models on test set and generate reports."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION ON TEST SET")
    print("=" * 60)

    best_model_name = None
    best_accuracy = 0

    for name, result in results.items():
        model = result["model"]
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"\n--- {name} ---")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=target_names)}")

        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix - {name}")
        plt.tight_layout()
        safe_name = name.replace(" ", "_").lower()
        plt.savefig(os.path.join(OUTPUT_DIR, f"confusion_matrix_{safe_name}.png"), dpi=150)
        plt.close()

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model_name = name

    return best_model_name, best_accuracy


def save_model(results, best_model_name, scaler, target_names):
    """Save the best model and scaler."""
    model = results[best_model_name]["model"]
    joblib.dump(model, os.path.join(OUTPUT_DIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.pkl"))
    joblib.dump(list(target_names), os.path.join(OUTPUT_DIR, "target_names.pkl"))
    print(f"\nBest model ({best_model_name}) saved to outputs/best_model.pkl")


def plot_model_comparison(results):
    """Plot comparison of all models."""
    names = list(results.keys())
    scores = [results[n]["cv_mean"] for n in names]
    stds = [results[n]["cv_std"] for n in names]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names, scores, xerr=stds, capsize=5, color=["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"])
    ax.set_xlabel("Cross-Validation Accuracy")
    ax.set_title("Model Comparison - Iris Classification")
    ax.set_xlim(0.8, 1.0)
    for bar, score in zip(bars, scores):
        ax.text(score + 0.002, bar.get_y() + bar.get_height() / 2, f"{score:.4f}", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150)
    plt.close()


def main():
    df, target_names = load_data()
    explore_data(df)
    X_train, X_test, y_train, y_test, scaler = prepare_data(df)
    results = train_models(X_train, y_train)
    best_model_name, best_accuracy = evaluate_models(results, X_test, y_test, target_names)
    plot_model_comparison(results)
    save_model(results, best_model_name, scaler, target_names)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Best Model: {best_model_name}")
    print(f"Test Accuracy: {best_accuracy:.4f}")
    print(f"All outputs saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
