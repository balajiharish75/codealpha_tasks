"""
Task 4: Sales Prediction using Python
CodeAlpha Data Science Internship

Predicts future sales based on advertising spend,
target segment, and platform using regression models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os
import warnings

warnings.filterwarnings("ignore")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_sample_data():
    """Generate realistic sales data for demonstration."""
    np.random.seed(42)
    n = 500
    platforms = ["TV", "Radio", "Newspaper", "Digital", "Social Media"]
    segments = ["Youth", "Adults", "Seniors"]
    regions = ["Urban", "Suburban", "Rural"]

    tv_spend = np.round(np.random.uniform(10, 300, n), 2)
    radio_spend = np.round(np.random.uniform(5, 50, n), 2)
    newspaper_spend = np.round(np.random.uniform(5, 80, n), 2)
    digital_spend = np.round(np.random.uniform(10, 200, n), 2)
    social_spend = np.round(np.random.uniform(5, 150, n), 2)

    sales = (
        50
        + 0.05 * tv_spend
        + 0.1 * radio_spend
        + 0.02 * newspaper_spend
        + 0.08 * digital_spend
        + 0.12 * social_spend
        + np.random.normal(0, 3, n)
    )
    sales = np.round(np.clip(sales, 20, 50), 2)

    data = {
        "TV_Ad_Spend": tv_spend,
        "Radio_Ad_Spend": radio_spend,
        "Newspaper_Ad_Spend": newspaper_spend,
        "Digital_Ad_Spend": digital_spend,
        "Social_Media_Ad_Spend": social_spend,
        "Target_Segment": np.random.choice(segments, n, p=[0.35, 0.45, 0.2]),
        "Platform": np.random.choice(platforms, n),
        "Region": np.random.choice(regions, n, p=[0.5, 0.3, 0.2]),
        "Month": np.random.choice(range(1, 13), n),
        "Sales": sales,
    }

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(os.path.dirname(__file__), "sales_data.csv"), index=False)
    return df


def load_data():
    """Load or generate sales dataset."""
    csv_path = os.path.join(os.path.dirname(__file__), "sales_data.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        print("Dataset not found. Generating sample data...")
        df = generate_sample_data()
    return df


def explore_data(df):
    """Perform exploratory data analysis."""
    print("=" * 60)
    print("SALES PREDICTION - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    print(f"\nDataset Shape: {df.shape}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nStatistical Summary:\n{df.describe()}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Feature Distributions", fontsize=16)

    numeric_cols = ["TV_Ad_Spend", "Radio_Ad_Spend", "Newspaper_Ad_Spend",
                    "Digital_Ad_Spend", "Social_Media_Ad_Spend", "Sales"]
    for idx, col in enumerate(numeric_cols):
        ax = axes[idx // 3][idx % 3]
        ax.hist(df[col], bins=30, color="#2196F3", alpha=0.7, edgecolor="white")
        ax.set_title(col.replace("_", " "))
        ax.set_ylabel("Count")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_distributions.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    spend_cols = ["TV_Ad_Spend", "Radio_Ad_Spend", "Digital_Ad_Spend"]
    for idx, col in enumerate(spend_cols):
        axes[idx].scatter(df[col], df["Sales"], alpha=0.5, color="#4CAF50")
        axes[idx].set_xlabel(col.replace("_", " "))
        axes[idx].set_ylabel("Sales")
        axes[idx].set_title(f"Sales vs {col.replace('_', ' ')}")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "scatter_plots.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for idx, col in enumerate(["Target_Segment", "Platform"]):
        avg_sales = df.groupby(col)["Sales"].mean().sort_values(ascending=False)
        avg_sales.plot(kind="bar", ax=axes[idx], color="#FF9800", alpha=0.7)
        axes[idx].set_title(f"Average Sales by {col.replace('_', ' ')}")
        axes[idx].set_ylabel("Sales")
        axes[idx].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "categorical_analysis.png"), dpi=150)
    plt.close()

    print("\nPlots saved to outputs/ directory.")


def preprocess_data(df):
    """Preprocess and encode features."""
    df_processed = df.copy()

    label_encoders = {}
    categorical_cols = df_processed.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col])
        label_encoders[col] = le

    X = df_processed.drop("Sales", axis=1)
    y = df_processed["Sales"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, label_encoders, X.columns


def train_models(X_train, y_train):
    """Train multiple regression models."""
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    }

    results = {}
    print("\n" + "=" * 60)
    print("MODEL TRAINING & CROSS-VALIDATION")
    print("=" * 60)

    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
        model.fit(X_train, y_train)
        results[name] = {
            "model": model,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
        }
        print(f"\n{name}:")
        print(f"  CV R² Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    return results


def evaluate_models(results, X_test, y_test):
    """Evaluate models on test set."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION ON TEST SET")
    print("=" * 60)

    best_model_name = None
    best_r2 = -float("inf")

    for name, result in results.items():
        model = result["model"]
        y_pred = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print(f"\n--- {name} ---")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE:  {mae:.4f}")
        print(f"R² Score: {r2:.4f}")

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(y_test, y_pred, alpha=0.5, color="#2196F3", edgecolors="white", linewidth=0.5)
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Prediction")
        ax.set_xlabel("Actual Sales")
        ax.set_ylabel("Predicted Sales")
        ax.set_title(f"Actual vs Predicted - {name}\nR² = {r2:.4f}")
        ax.legend()
        plt.tight_layout()
        safe_name = name.replace(" ", "_").lower()
        plt.savefig(os.path.join(OUTPUT_DIR, f"scatter_{safe_name}.png"), dpi=150)
        plt.close()

        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name

    return best_model_name, best_r2


def analyze_advertising_impact(results, best_model_name, feature_names):
    """Analyze how advertising impacts sales."""
    print("\n" + "=" * 60)
    print("ADVERTISING IMPACT ANALYSIS")
    print("=" * 60)

    model = results[best_model_name]["model"]
    if hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    elif hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        print("Model doesn't support coefficient analysis.")
        return

    impact_df = pd.DataFrame({
        "Feature": feature_names,
        "Impact": importances
    }).sort_values("Impact", ascending=False)

    print("\nFeature Impact on Sales:")
    print(impact_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#F44336" if "Ad" in f else "#2196F3" for f in impact_df["Feature"]]
    ax.barh(impact_df["Feature"], impact_df["Impact"], color=colors, alpha=0.7)
    ax.set_xlabel("Impact (Coefficient Magnitude)")
    ax.set_title(f"Advertising Impact on Sales - {best_model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "advertising_impact.png"), dpi=150)
    plt.close()
    print("\nAdvertising impact plot saved.")

    ad_features = [f for f in impact_df["Feature"] if "Ad" in f or "Spend" in f]
    if ad_features:
        print(f"\nKey Advertising Insights:")
        for feat in ad_features:
            row = impact_df[impact_df["Feature"] == feat].iloc[0]
            print(f"  - {feat}: Impact score = {row['Impact']:.4f}")


def plot_model_comparison(results):
    """Plot comparison of all models."""
    names = list(results.keys())
    scores = [results[n]["cv_mean"] for n in names]
    stds = [results[n]["cv_std"] for n in names]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names, scores, xerr=stds, capsize=5,
                   color=["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"])
    ax.set_xlabel("Cross-Validation R² Score")
    ax.set_title("Model Comparison - Sales Prediction")
    for bar, score in zip(bars, scores):
        ax.text(score + 0.002, bar.get_y() + bar.get_height() / 2, f"{score:.4f}", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150)
    plt.close()


def save_model(results, best_model_name, scaler, label_encoders):
    """Save the best model and preprocessing objects."""
    model = results[best_model_name]["model"]
    joblib.dump(model, os.path.join(OUTPUT_DIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.pkl"))
    joblib.dump(label_encoders, os.path.join(OUTPUT_DIR, "label_encoders.pkl"))
    print(f"\nBest model ({best_model_name}) saved to outputs/")


def main():
    df = load_data()
    explore_data(df)
    X_train, X_test, y_train, y_test, scaler, label_encoders, feature_names = preprocess_data(df)
    results = train_models(X_train, y_train)
    best_model_name, best_r2 = evaluate_models(results, X_test, y_test)
    plot_model_comparison(results)
    analyze_advertising_impact(results, best_model_name, feature_names)
    save_model(results, best_model_name, scaler, label_encoders)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Best Model: {best_model_name}")
    print(f"Test R² Score: {best_r2:.4f}")
    print(f"All outputs saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
