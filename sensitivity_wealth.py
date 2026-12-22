
import pandas as pd

from src import config
from src.government import solve_government


# Wealth values to investigate
wealth_values = [3.0, 5.0, 8.0, 10.0]

# Store original calibration
original_wealth = config.LIQUID_WEALTH.copy()

results = []

try:
    for wealth_b in wealth_values:

        # Change only Type B's liquid wealth
        config.LIQUID_WEALTH = [1.0, wealth_b, 1.0]

        welfare = {}

        for environment, parameters in (
            config.INFORMATION_ENVIRONMENTS.items()
        ):

            solution = solve_government(
                parameters["alpha_a"],
                parameters["alpha_b"]
            )

            if not solution["success"]:
                raise RuntimeError(
                    f"Optimisation failed: {environment}, "
                    f"a_B={wealth_b}"
                )

            welfare[environment] = solution["welfare"]

        # Calculate information gains
        baseline = welfare["neither"]

        results.append({
            "a_B": wealth_b,
            "Neither": baseline,
            "Wealth only": welfare["wealth_only"],
            "Credit only": welfare["credit_only"],
            "Both": welfare["both"],
            "Wealth gain": (
                welfare["wealth_only"] - baseline
            ),
            "Credit gain": (
                welfare["credit_only"] - baseline
            ),
            "Combined gain": (
                welfare["both"] - baseline
            )
        })

finally:
    # Restore original calibration
    config.LIQUID_WEALTH = original_wealth


# Display results
df = pd.DataFrame(results)

print("\nSENSITIVITY ANALYSIS: TYPE B LIQUID WEALTH")
print("=" * 90)

print(df.to_string(
    index=False,
    float_format=lambda x: f"{x:.9f}"
))

# Save results
df.to_csv(
    "results/sensitivity/wealth_sensitivity.csv",
    index=False
)

print("\nResults saved to results/sensitivity/wealth_sensitivity.csv")
