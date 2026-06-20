"""
Task 2: Unemployment Analysis with Python
CodeAlpha Data Science Internship

Analyzes unemployment rate data to understand trends,
Covid-19 impact, and seasonal patterns.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

warnings.filterwarnings("ignore")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_sample_data():
    """Generate realistic unemployment data for demonstration."""
    dates = pd.date_range(start="2018-01-01", end="2023-12-01", freq="MS")
    np.random.seed(42)

    base_rate = 6.5
    seasonal = np.sin(np.arange(len(dates)) * 2 * np.pi / 12) * 0.8
    trend = np.linspace(0, -0.5, len(dates))
    covid_shock = np.zeros(len(dates))
    covid_start = np.where(dates >= "2020-03-01")[0][0]
    covid_peak = np.where(dates >= "2020-05-01")[0][0]
    covid_end = np.where(dates >= "2021-06-01")[0][0]
    covid_shock[covid_start:covid_peak] = np.linspace(0, 9, covid_peak - covid_start)
    covid_shock[covid_peak:covid_end] = np.linspace(9, 1, covid_end - covid_peak)
    noise = np.random.normal(0, 0.3, len(dates))
    unemployment_rate = base_rate + seasonal + trend + covid_shock + noise
    unemployment_rate = np.clip(unemployment_rate, 2, 15)

    regions = ["North", "South", "East", "West"]
    data = []
    for region in regions:
        region_multiplier = np.random.uniform(0.8, 1.2)
        for i, date in enumerate(dates):
            data.append({
                "Date": date,
                "Region": region,
                "Estimated Unemployment Rate (%)": round(unemployment_rate[i] * region_multiplier, 2),
                "Estimated Employed (lakhs)": round(np.random.uniform(200, 400) * (1 - unemployment_rate[i] / 100), 2),
                "Estimated Labour Participation Rate (%)": round(np.random.uniform(35, 55), 2),
            })

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(os.path.dirname(__file__), "Unemployment_Rate_upto.csv"), index=False)
    return df


def load_data():
    """Load or generate unemployment dataset."""
    csv_path = os.path.join(os.path.dirname(__file__), "Unemployment_Rate_upto.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        print("Dataset not found. Generating sample data...")
        df = generate_sample_data()
    return df


def explore_data(df):
    """Perform exploratory data analysis."""
    print("=" * 60)
    print("UNEMPLOYMENT ANALYSIS - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    print(f"\nDataset Shape: {df.shape}")
    print(f"\nColumn Names: {list(df.columns)}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nStatistical Summary:\n{df.describe()}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
    if "Month" not in df.columns and "Date" in df.columns:
        df["Month"] = df["Date"].dt.month
        df["Year"] = df["Date"].dt.year
        df["Month_Name"] = df["Date"].dt.strftime("%b")

    return df


def analyze_overall_trends(df):
    """Analyze overall unemployment trends."""
    print("\n" + "=" * 60)
    print("OVERALL UNEMPLOYMENT TRENDS")
    print("=" * 60)

    rate_col = [c for c in df.columns if "unemployment" in c.lower()][0]

    fig, ax = plt.subplots(figsize=(14, 6))
    if "Region" in df.columns:
        for region in df["Region"].unique():
            region_data = df[df["Region"] == region]
            ax.plot(region_data["Date"], region_data[rate_col], marker="o", markersize=3, label=region)
        ax.legend()
    else:
        ax.plot(df["Date"], df[rate_col], marker="o", markersize=3)

    ax.set_xlabel("Date")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.set_title("Unemployment Rate Over Time")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "unemployment_trend.png"), dpi=150)
    plt.close()
    print("Trend plot saved.")


def analyze_covid_impact(df):
    """Analyze the impact of Covid-19 on unemployment."""
    print("\n" + "=" * 60)
    print("COVID-19 IMPACT ANALYSIS")
    print("=" * 60)

    rate_col = [c for c in df.columns if "unemployment" in c.lower()][0]

    pre_covid = df[(df["Date"] >= "2019-01-01") & (df["Date"] < "2020-03-01")]
    during_covid = df[(df["Date"] >= "2020-03-01") & (df["Date"] < "2021-06-01")]
    post_covid = df[df["Date"] >= "2021-06-01"]

    print(f"\nPre-Covid Average (Jan 2019 - Feb 2020): {pre_covid[rate_col].mean():.2f}%")
    print(f"During Covid Average (Mar 2020 - May 2021): {during_covid[rate_col].mean():.2f}%")
    print(f"Post-Covid Average (Jun 2021 onwards): {post_covid[rate_col].mean():.2f}%")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    periods = [("Pre-Covid", pre_covid), ("During Covid", during_covid), ("Post-Covid", post_covid)]
    colors = ["#4CAF50", "#F44336", "#2196F3"]

    for ax, (period_name, period_data), color in zip(axes, periods, colors):
        if "Region" in period_data.columns:
            period_data.groupby("Date")[rate_col].mean().plot(kind="bar", ax=ax, color=color, alpha=0.7)
        else:
            ax.bar(period_data["Date"].dt.strftime("%Y-%m"), period_data[rate_col], color=color, alpha=0.7)
        ax.set_title(f"{period_name} Average: {period_data[rate_col].mean():.2f}%")
        ax.set_ylabel("Unemployment Rate (%)")
        ax.tick_params(axis="x", rotation=45)

    plt.suptitle("Covid-19 Impact on Unemployment", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "covid_impact.png"), dpi=150)
    plt.close()
    print("Covid impact plot saved.")


def analyze_seasonal_patterns(df):
    """Identify seasonal patterns in unemployment."""
    print("\n" + "=" * 60)
    print("SEASONAL PATTERN ANALYSIS")
    print("=" * 60)

    rate_col = [c for c in df.columns if "unemployment" in c.lower()][0]

    if "Month" not in df.columns:
        return

    monthly_avg = df.groupby("Month")[rate_col].mean()
    print(f"\nMonthly Average Unemployment Rate:\n{monthly_avg.round(2)}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(monthly_avg.index, monthly_avg.values, color="#FF9800", alpha=0.7)
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Average Unemployment Rate (%)")
    axes[0].set_title("Average Unemployment by Month")
    axes[0].set_xticks(range(1, 13))
    axes[0].set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])

    if "Region" in df.columns:
        pivot = df.pivot_table(values=rate_col, index="Month", columns="Region", aggfunc="mean")
        pivot.plot(kind="line", marker="o", ax=axes[1])
        axes[1].set_title("Unemployment by Month & Region")
        axes[1].set_xlabel("Month")
        axes[1].set_ylabel("Unemployment Rate (%)")
        axes[1].legend(title="Region")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "seasonal_patterns.png"), dpi=150)
    plt.close()
    print("Seasonal pattern plot saved.")


def analyze_regional_comparison(df):
    """Compare unemployment across regions."""
    if "Region" not in df.columns:
        return

    rate_col = [c for c in df.columns if "unemployment" in c.lower()][0]

    print("\n" + "=" * 60)
    print("REGIONAL COMPARISON")
    print("=" * 60)

    regional_stats = df.groupby("Region")[rate_col].agg(["mean", "std", "min", "max"])
    print(f"\nRegional Statistics:\n{regional_stats.round(2)}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    df.boxplot(column=rate_col, by="Region", ax=axes[0])
    axes[0].set_title("Unemployment Rate Distribution by Region")
    axes[0].set_ylabel("Unemployment Rate (%)")

    regional_avg = df.groupby("Region")[rate_col].mean().sort_values(ascending=True)
    regional_avg.plot(kind="barh", ax=axes[1], color=["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"])
    axes[1].set_title("Average Unemployment Rate by Region")
    axes[1].set_xlabel("Unemployment Rate (%)")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "regional_comparison.png"), dpi=150)
    plt.close()
    print("Regional comparison plot saved.")


def generate_insights(df):
    """Generate key insights from the analysis."""
    rate_col = [c for c in df.columns if "unemployment" in c.lower()][0]

    print("\n" + "=" * 60)
    print("KEY INSIGHTS & RECOMMENDATIONS")
    print("=" * 60)

    print(f"\n1. Overall Average Unemployment Rate: {df[rate_col].mean():.2f}%")
    print(f"2. Peak Unemployment: {df[rate_col].max():.2f}% on {df.loc[df[rate_col].idxmax(), 'Date'].strftime('%Y-%m-%d')}")

    if "Region" in df.columns:
        worst_region = df.groupby("Region")[rate_col].mean().idxmax()
        best_region = df.groupby("Region")[rate_col].mean().idxmin()
        print(f"3. Highest Average Unemployment: {worst_region}")
        print(f"4. Lowest Average Unemployment: {best_region}")

    print("\nRecommendations:")
    print("- Implement targeted job creation programs in high-unemployment regions")
    print("- Focus on seasonal employment support during peak unemployment months")
    print("- Invest in reskilling programs post-Covid recovery")
    print("- Monitor labor participation rates for early warning signs")


def main():
    df = load_data()
    df = explore_data(df)
    analyze_overall_trends(df)
    analyze_covid_impact(df)
    analyze_seasonal_patterns(df)
    analyze_regional_comparison(df)
    generate_insights(df)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
