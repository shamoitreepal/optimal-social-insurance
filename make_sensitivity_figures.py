
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
FIGURES_DIR = Path("results/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Experiment datasets
experiments = {
    "wealth_sensitivity": {
        "file": "results/sensitivity/wealth_sensitivity.csv",
        "x": "a_B",
        "xlabel": "Type B Liquid Wealth"
    },
    "credit_sensitivity": {
        "file": "results/sensitivity/credit_sensitivity.csv",
        "x": "b_C",
        "xlabel": "Type C Borrowing Capacity"
    },
    "shock_probability": {
        "file": "results/robustness/shock_probability_robustness.csv",
        "x": "Shock probability",
        "xlabel": "Probability of Adverse Shock"
    },
    "shock_severity": {
        "file": "results/robustness/shock_severity_robustness.csv",
        "x": "Income loss",
        "xlabel": "Adverse Shock Severity (Income Loss)"
    }
}

welfare_columns = [
    "Neither",
    "Wealth only",
    "Credit only",
    "Both"
]

gain_columns = [
    "Wealth gain",
    "Credit gain",
    "Combined gain"
]

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9
})


for name, settings in experiments.items():

    df = pd.read_csv(settings["file"])
    x = settings["x"]

    # Sort by parameter value
    df = df.sort_values(x)

    fig, axes = plt.subplots(
        2, 1,
        figsize=(9, 8),
        sharex=True
    )

    # ---------------------------------------
    # TOP: SOCIAL WELFARE
    # ---------------------------------------

    ax = axes[0]

    for column in welfare_columns:
        ax.plot(
            df[x],
            df[column],
            marker="o",
            linewidth=2,
            label=column
        )

    ax.set_title("Social Welfare Across Information Environments")
    ax.set_ylabel("Social Welfare")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # ---------------------------------------
    # BOTTOM: INFORMATION GAINS
    # ---------------------------------------

    ax = axes[1]

    for column in gain_columns:
        ax.plot(
            df[x],
            df[column],
            marker="o",
            linewidth=2,
            label=column.replace(" gain", "")
        )

    ax.set_title("Welfare Gains from Government Information")
    ax.set_xlabel(settings["xlabel"])
    ax.set_ylabel("Welfare Gain")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.suptitle(
        name.replace("_", " ").title(),
        fontsize=15,
        y=0.99
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    output_file = FIGURES_DIR / f"{name}_analysis.png"

    fig.savefig(
        output_file,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Generated: {output_file}")

print("\nAll four sensitivity and robustness figures generated.")
