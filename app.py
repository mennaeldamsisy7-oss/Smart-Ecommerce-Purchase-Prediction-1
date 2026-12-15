from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from data_utils import load_cleaned_dataset


def main():
    print("\nSMART E-COMMERCE PURCHASE PREDICTION - RESULTS DASHBOARD")
    print("=" * 58)
    df = load_cleaned_dataset()
    total = len(df)
    purchases = int(df["Revenue"].astype(bool).sum())
    no_purchases = total - purchases
    rate = (purchases / total * 100) if total else 0

    print(f"Total sessions : {total:,}")
    print(f"Purchases      : {purchases:,}")
    print(f"No purchases   : {no_purchases:,}")
    print(f"Purchase rate  : {rate:.2f}%")
    print("\nDATA PREVIEW")
    print(df.head(10).to_string(index=False))

    results_file = ROOT / "results" / "model_comparison.csv"
    if results_file.exists():
        results = pd.read_csv(results_file)
        print("\nMODEL COMPARISON")
        cols = [c for c in ["Model", "Best CV F1", "Test Accuracy", "Precision", "Recall", "F1-Score"] if c in results.columns]
        print(results[cols].to_string(index=False))
    else:
        print("\nModel results not found yet. Run: python run_project.py")
        results = None

    figures = ROOT / "results" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    sns.countplot(data=df, x="Revenue", ax=axes[0, 0])
    axes[0, 0].set_title("Sessions by Purchase Outcome")
    axes[0, 0].set_xlabel("Revenue (False = No, True = Yes)")

    visitor_rate = df.groupby("VisitorType", observed=False)["Revenue"].mean().mul(100).sort_values(ascending=False)
    visitor_rate.plot(kind="bar", ax=axes[0, 1])
    axes[0, 1].set_title("Purchase Rate by Visitor Type")
    axes[0, 1].set_ylabel("Purchase rate (%)")
    axes[0, 1].tick_params(axis="x", rotation=20)

    month_counts = df.groupby("Month", observed=False).size().sort_values(ascending=False)
    month_counts.plot(kind="bar", ax=axes[1, 0])
    axes[1, 0].set_title("Sessions by Month")
    axes[1, 0].set_ylabel("Number of sessions")
    axes[1, 0].tick_params(axis="x", rotation=30)

    if results is not None and "F1-Score" in results.columns:
        plot_data = results.sort_values("F1-Score", ascending=False)
        sns.barplot(data=plot_data, x="Model", y="F1-Score", ax=axes[1, 1])
        axes[1, 1].set_title("Model Test F1-Score Comparison")
        axes[1, 1].tick_params(axis="x", rotation=25)
    else:
        axes[1, 1].axis("off")
        axes[1, 1].text(0.5, 0.5, "Run model training to see comparison", ha="center", va="center")

    fig.suptitle("Smart E-Commerce Purchase Prediction", fontsize=16)
    fig.tight_layout()
    dashboard_path = figures / "python_dashboard.png"
    fig.savefig(dashboard_path, dpi=160, bbox_inches="tight")
    print(f"\nDashboard chart saved to: {dashboard_path}")
    print("Opening chart window. Close it to finish.")
    plt.show()


if __name__ == "__main__":
    main()
