
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from src import config
from src.government import solve_government

# Paths
FIGURES_DIR = Path("results/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Figure settings
plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10
})

# Load tax-financing results
df = pd.read_csv("results/tax_financing_results.csv")
df["tax_percent"] = df["tax_rate"] * 100


# --------------------------------------------------
# FIGURE 1: SOCIAL WELFARE ACROSS TAX RATES
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5.5))

for environment in df["information"].unique():
    subset = df[df["information"] == environment]

    ax.plot(
        subset["tax_percent"],
        subset["welfare"],
        marker="o",
        linewidth=2,
        label=environment.replace("_", " ").title()
    )

ax.set_title("Social Welfare Across Tax Rates")
ax.set_xlabel("Proportional Income Tax Rate (%)")
ax.set_ylabel("Social Welfare")
ax.set_xticks([2, 5, 10])
ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig(FIGURES_DIR / "tax_financing_welfare.png")
plt.close(fig)


# --------------------------------------------------
# FIGURE 2: WELFARE GAINS FROM INFORMATION
# --------------------------------------------------

baseline = (
    df[df["information"] == "neither"]
    [["tax_rate", "welfare"]]
    .rename(columns={"welfare": "baseline_welfare"})
)

gains = df.merge(baseline, on="tax_rate")
gains["information_gain"] = (
    gains["welfare"] - gains["baseline_welfare"]
)

gains = gains[gains["information"] != "neither"]

fig, ax = plt.subplots(figsize=(9, 5.5))

for environment in gains["information"].unique():
    subset = gains[gains["information"] == environment]

    ax.plot(
        subset["tax_percent"],
        subset["information_gain"],
        marker="o",
        linewidth=2,
        label=environment.replace("_", " ").title()
    )

ax.set_title("Welfare Gains from Better Government Information")
ax.set_xlabel("Proportional Income Tax Rate (%)")
ax.set_ylabel("Welfare Gain Relative to Neither")
ax.set_xticks([2, 5, 10])
ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig(FIGURES_DIR / "tax_financing_information_gains.png")
plt.close(fig)


# --------------------------------------------------
# FIGURE 3: OPTIMAL TRANSFER ALLOCATION
# --------------------------------------------------

tax_rate = 0.02

environments = config.INFORMATION_ENVIRONMENTS

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
axes = axes.flatten()

signal_labels = ["LL", "LH", "HL", "HH"]
group_labels = ["Group 1", "Group 2"]

for ax, (name, parameters) in zip(axes, environments.items()):

    result = solve_government(
        alpha_a=parameters["alpha_a"],
        alpha_b=parameters["alpha_b"],
        tax_rate=tax_rate
    )

    transfers = result["transfers"]

    image = ax.imshow(
        transfers,
        aspect="auto"
    )

    ax.set_title(name.replace("_", " ").title())
    ax.set_xticks([0, 1])
    ax.set_xticklabels(group_labels)
    ax.set_yticks(range(4))
    ax.set_yticklabels(signal_labels)
    ax.set_xlabel("Income Group")
    ax.set_ylabel("Signal Profile")

    for i in range(4):
        for j in range(2):
            ax.text(
                j, i,
                f"{transfers[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=10
            )

fig.suptitle(
    "Optimal Transfer Allocation Across Information Environments (2% Tax)",
    fontsize=14
)

fig.subplots_adjust(
    top=0.88,
    bottom=0.08,
    hspace=0.4,
    wspace=0.3
)

colorbar = fig.colorbar(
    image,
    ax=axes.tolist(),
    shrink=0.8
)
colorbar.set_label("Optimal Transfer")

fig.savefig(
    FIGURES_DIR / "optimal_transfer_allocation.png",
    bbox_inches="tight"
)
plt.close(fig)


print("Figures generated successfully:")
print("- tax_financing_welfare.png")
print("- tax_financing_information_gains.png")
print("- optimal_transfer_allocation.png")
