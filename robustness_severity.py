
import pandas as pd

from src import config
from src.government import solve_government


# Income-loss values to investigate
loss_values = [1.5, 2.0, 3.0, 4.5]

# Store original parameter
original_loss = config.L

results = []

try:
    for loss in loss_values:

        # Change only the severity of the adverse shock
        config.L = loss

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
                    f"Optimisation failed: {environment}, L={loss}"
                )

            welfare[environment] = solution["welfare"]

        baseline = welfare["neither"]

        results.append({
            "Income loss": loss,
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
    config.L = original_loss


# Display results
df = pd.DataFrame(results)

print("\nROBUSTNESS ANALYSIS: SHOCK SEVERITY")
print("=" * 100)

print(df.to_string(
    index=False,
    float_format=lambda x: f"{x:.9f}"
))

# Save results
df.to_csv(
    "results/robustness/shock_severity_robustness.csv",
    index=False
)

print(
    "\nResults saved to "
    "results/robustness/shock_severity_robustness.csv"
)
