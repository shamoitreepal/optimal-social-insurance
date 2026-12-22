
import pandas as pd

from src import config
from src.government import solve_government

results = []

for tax_rate in [0.02, 0.05, 0.10]:

    print("\n" + "=" * 60)
    print(f"TAX RATE: {tax_rate:.0%}")
    print("=" * 60)

    for name, parameters in config.INFORMATION_ENVIRONMENTS.items():

        result = solve_government(
            alpha_a=parameters["alpha_a"],
            alpha_b=parameters["alpha_b"],
            tax_rate=tax_rate
        )

        print(f"\n{name.upper()}")
        print(f"Welfare: {result['welfare']:.9f}")
        print(f"Tax revenue: {result['tax_revenue']:.9f}")
        print(f"Transfer expenditure: {result['budget_used']:.9f}")
        print(f"Optimisation successful: {result['success']}")
        print("Optimal transfers:")
        print(result["transfers"])

        results.append({
            "tax_rate": tax_rate,
            "information": name,
            "welfare": result["welfare"],
            "tax_revenue": result["tax_revenue"],
            "transfer_expenditure": result["budget_used"],
            "optimisation_success": result["success"]
        })

df = pd.DataFrame(results)

df.to_csv(
    "results/tax_financing_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("TAX-FINANCING RESULTS")
print("=" * 60)
print(df.to_string(index=False))
print("\nSaved: results/tax_financing_results.csv")
