
import numpy as np

from src.information import construct_bayesian_posteriors
from src.government import (
    calculate_social_welfare,
    calculate_expected_budget_cost,
)

information = construct_bayesian_posteriors(0.5, 0.5)

proposal = np.tile(
    np.array([2.57962629, 0.42037371]),
    (4, 1)
)

our_solution = np.tile(
    np.array([3.0, 0.0]),
    (4, 1)
)

for name, transfers in [
    ("Proposal allocation", proposal),
    ("Our allocation", our_solution),
]:
    print(f"\n{name}")
    print("Welfare:", calculate_social_welfare(
        transfers, information
    ))
    print("Budget:", calculate_expected_budget_cost(
        transfers, information
    ))

    print("Gradient:")
    from src.government import calculate_welfare_gradient
    print(calculate_welfare_gradient(transfers, information))

# Small budget-preserving reallocation
print("\nWELFARE UNDER ALTERNATIVE ALLOCATIONS")

for t1 in [2.0, 2.5, 2.57962629, 2.8, 3.0]:
    t2 = 3.0 - t1

    transfers = np.tile(
        np.array([t1, t2]),
        (4, 1)
    )

    welfare = calculate_social_welfare(
        transfers, information
    )

    print(
        f"Group 1 = {t1:.6f}, "
        f"Group 2 = {t2:.6f}, "
        f"Welfare = {welfare:.9f}"
    )
