
import pandas as pd

from src import config
from src.government import solve_government


# Shock probabilities to investigate
shock_probabilities = [0.10, 0.20, 0.30, 0.40]

# Store original parameter
original_q = config.Q

results = []

try:
    for q in shock_probabilities:

        # Change only the shock probability
        config.Q = q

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
                    f"Optimisation failed: {environment}, q={q}"
                )

            welfare[environment] = solution["welfare"]

        baseline = welfare["neither"]

        results.append({
            "Shock probability": q,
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
    config.Q = original_q


# Display results
df = pd.DataFrame(results)

print("\nROBUSTNESS ANALYSIS: SHOCK PROBABILITY")
print("=" * 100)

print(df.to_string(
    index=False,
    float_format=lambda x: f"{x:.9f}"
))

# Save results
df.to_csv(
    "results/robustness/shock_probability_robustness.csv",
    index=False
)

print(
    "\nResults saved to "
    "results/robustness/shock_probability_robustness.csv"
)
