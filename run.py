
import numpy as np

from src import config
from src.government import solve_government


def main():
    print("=" * 65)
    print("OPTIMAL SOCIAL INSURANCE: BASELINE RESULTS")
    print("=" * 65)

    for name, parameters in config.INFORMATION_ENVIRONMENTS.items():

        result = solve_government(
            alpha_a=parameters["alpha_a"],
            alpha_b=parameters["alpha_b"],
        )

        print(f"\n{name.upper()}")
        print("-" * 40)
        print(f"Welfare:    {result['welfare']:.9f}")
        print(f"Budget used: {result['budget_used']:.9f}")
        print(f"Optimisation successful: {result['success']}")
        print(f"Iterations: {result['iterations']}")

        print("\nOptimal transfers:")
        print(
            np.round(result["transfers"], 8)
        )

        if not result["success"]:
            print("Warning:", result["message"])


if __name__ == "__main__":
    main()
