
import pandas as pd

from src import config
from src.government import solve_government


# Tighter borrowing capacity values for Type C
borrowing_values = [0.1, 0.25, 0.5, 0.75]

# Store original calibration
original_capacity = config.BORROWING_CAPACITY.copy()

results = []

try:
    for borrowing_c in borrowing_values:

        # Change only Type C's borrowing capacity
        config.BORROWING_CAPACITY = [0.5, 0.5, borrowing_c]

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
                    f"b_C={borrowing_c}"
                )

            welfare[environment] = solution["welfare"]

        baseline = welfare["neither"]

        results.append({
            "b_C": borrowing_c,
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
    config.BORROWING_CAPACITY = original_capacity


# Display results
df = pd.DataFrame(results)

print("\nSENSITIVITY ANALYSIS: TYPE C BORROWING CAPACITY")
print("=" * 90)

print(df.to_string(
    index=False,
    float_format=lambda x: f"{x:.9f}"
))

# Save results
df.to_csv(
    "results/sensitivity/credit_sensitivity.csv",
    index=False
)

print("\nResults saved to results/sensitivity/credit_sensitivity.csv")
