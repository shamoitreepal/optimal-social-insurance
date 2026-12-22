
import numpy as np

from src import config
from src.government import (
    solve_government,
    calculate_welfare_gradient
)
from src.information import construct_bayesian_posteriors
from src.model import create_income_groups

groups = create_income_groups()

for name, params in config.INFORMATION_ENVIRONMENTS.items():

    information = construct_bayesian_posteriors(
        params["alpha_a"],
        params["alpha_b"]
    )

    result = solve_government(
        params["alpha_a"],
        params["alpha_b"]
    )

    T = result["transfers"]
    gradient = calculate_welfare_gradient(T, information)

    print(f"\n{name.upper()}")
    print("-" * 55)

    for s in range(len(information["P_signal"])):
        if information["P_signal"][s] == 0:
            continue

        for m, group in enumerate(groups):
            budget_derivative = (
                config.Q
                * group.share
                * information["P_signal"][s]
            )

            marginal_value = gradient[s, m] / budget_derivative

            print(
                f"Signal {s}, {group.name}: "
                f"T={T[s,m]:.8f}, "
                f"KKT ratio={marginal_value:.10f}"
            )
