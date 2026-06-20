"""
Task 3: Car Price Prediction with Machine Learning
CodeAlpha Data Science Internship

Predicts car prices based on features like brand, horsepower,
mileage, engine size, etc. using regression models.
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
    """Generate realistic car data for demonstration."""
    np.random.seed(42)
    n = 500
    brands = ["Toyota", "Honda", "Ford", "BMW", "Mercedes", "Audi", "Hyundai", "Kia", "Chevrolet", "Nissan"]
    fuel_types = ["Petrol", "Diesel", "Electric", "Hybrid"]
    transmissions = ["Manual", "Automatic"]
    owner_types = ["First", "Second", "Third"]

    data = {
        "Brand": np.random.choice(brands, n),
        "Year": np.random.choice(range(2015, 2024), n),
        "KM_Driven": np.random.randint(5000, 200000, n),
        "Fuel_Type": np.random.choice(fuel_types, n, p=[0.4, 0.35, 0.15, 0.1]),
        "Transmission": np.random.choice(transmissions, n, p=[0.45, 0.55]),
        "Owner_Type": np.random.choice(owner_types, n, p=[0.6, 0.3, 0.1]),
        "Mileage_kmpl": np.round(np.random.uniform(8, 35, n), 1),
        "Engine_cc": np.random.choice([800, 1000, 1200, 1500, 1800, 2000, 2500, 3000], n),
        "Power_bhp": np.round(np.random.uniform(50, 400, n), 1),
        "Seats": np.random.choice([4, 5, 6, 7, 8], n, p=[0.05, 0.6, 0.1, 0.2, 0.05]),
    }
    df = pd.DataFrame(data)

    brand_multiplier = {
        "Toyota": 1.0, "Honda": 0.95, "Ford": 0.85, "BMW": 1.8, "Mercedes": 1.9,
        "Audi": 1.7, "Hyundai": 0.9, "Kia": 0.85, "Chevrolet": 0.8, "Nissan": 0.9
    }

    base_price = 500000
    price = []
    for _, row in df.iterrows():
        p = base_price
        p *= brand_multiplier[row["Brand"]]
        p *= (1 + (row["Year"] - 2015) * 0.08)
        p *= (1 - row["KM_Driven"] / 500000)
        p *= (1 + row["Power_bhp"] / 500)
        p *= (1 + row["Engine_cc"] / 5000)
        if row["Fuel_Type"] == "Electric":
            p *= 1.3
        elif row["Fuel_Type"] == "Hybrid":
            p *= 1.15
        if row["Transmission"] == "Automatic":
            p *= 1.1
        p *= (1 - (0.1 if row["Owner_Type"] == "Second" else 0.15 if row["Owner_Type"] == "Third" else 0))
        p *= np.random.uniform(0.85, 1.15)
        price.append(round(p, 0))

    df["Price"] = price
    df.to_csv(os.path.join(os.path.dirname(__file__), "car_data.csv"), index=False)
    return df


def load_data():
    """Load or generate car dataset."""
    csv_path = os.path.join(os.path.dirname(__file__), "car_data.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        print("Dataset not found. Generating sample data...")
        df = generate_sample_data()
    return df


def explore_data(df):
    """Perform exploratory data analysis."""
    print("=" * 60)
    print("CAR PRICE PREDICTION - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    print(f"\nDataset Shape: {df.shape}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nStatistical Summary:\n{df.describe()}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Car Data Distributions", fontsize=16)

    numeric_cols = ["Year", "KM_Driven", "Mileage_kmpl", "Engine_cc", "Power_bhp", "Price"]
    for idx, col in enumerate(numeric_cols):
        ax = axes[idx // 3][idx % 3]
        ax.hist(df[col], bins=30, color="#2196F3", alpha=0.7, edgecolor="white")
        ax.set_title(col)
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
    categorical_cols = ["Brand", "Fuel_Type", "Transmission"]
    for idx, col in enumerate(categorical_cols):
        avg_price = df.groupby(col)["Price"].mean().sort_values(ascending=False)
        avg_price.plot(kind="bar", ax=axes[idx], color="#4CAF50", alpha=0.7)
        axes[idx].set_title(f"Average Price by {col}")
        axes[idx].set_ylabel("Price (INR)")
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

    X = df_processed.drop("Price", axis=1)
    y = df_processed["Price"]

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
        "Lasso Regression": Lasso(alpha=1.0),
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
        print(f"RMSE:  ₹{rmse:,.2f}")
        print(f"MAE:   ₹{mae:,.2f}")
        print(f"R² Score: {r2:.4f}")

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(y_test, y_pred, alpha=0.5, color="#2196F3", edgecolors="white", linewidth=0.5)
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Prediction")
        ax.set_xlabel("Actual Price (INR)")
        ax.set_ylabel("Predicted Price (INR)")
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


def plot_feature_importance(results, best_model_name, feature_names):
    """Plot feature importance for the best model."""
    model = results[best_model_name]["model"]

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    else:
        print("Model doesn't support feature importance.")
        return

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(importance_df["Feature"], importance_df["Importance"], color="#4CAF50", alpha=0.7)
    ax.set_xlabel("Importance")
    ax.set_title(f"Feature Importance - {best_model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
    plt.close()
    print("\nFeature importance plot saved.")


def save_model(results, best_model_name, scaler, label_encoders):
    """Save the best model and preprocessing objects."""
    model = results[best_model_name]["model"]
    joblib.dump(model, os.path.join(OUTPUT_DIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.pkl"))
    joblib.dump(label_encoders, os.path.join(OUTPUT_DIR, "label_encoders.pkl"))
    print(f"\nBest model ({best_model_name}) saved to outputs/")


def plot_model_comparison(results):
    """Plot comparison of all models."""
    names = list(results.keys())
    scores = [results[n]["cv_mean"] for n in names]
    stds = [results[n]["cv_std"] for n in names]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names, scores, xerr=stds, capsize=5, color=["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"])
    ax.set_xlabel("Cross-Validation R² Score")
    ax.set_title("Model Comparison - Car Price Prediction")
    for bar, score in zip(bars, scores):
        ax.text(score + 0.002, bar.get_y() + bar.get_height() / 2, f"{score:.4f}", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150)
    plt.close()


def main():
    df = load_data()
    explore_data(df)
    X_train, X_test, y_train, y_test, scaler, label_encoders, feature_names = preprocess_data(df)
    results = train_models(X_train, y_train)
    best_model_name, best_r2 = evaluate_models(results, X_test, y_test)
    plot_model_comparison(results)
    plot_feature_importance(results, best_model_name, feature_names)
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
