
import numpy as np

from src.information import construct_bayesian_posteriors
from src.government import (
    calculate_social_welfare,
    calculate_welfare_gradient,
)

information = construct_bayesian_posteriors(0.5, 0.5)

# Proposal's reported transfer allocation
transfers = np.tile(
    np.array([2.57962629, 0.42037371]),
    (4, 1)
)

analytic_gradient = calculate_welfare_gradient(
    transfers, information
)

numerical_gradient = np.zeros_like(transfers)

h = 1e-5

for s in range(4):
    for m in range(2):
        transfers_plus = transfers.copy()
        transfers_minus = transfers.copy()

        transfers_plus[s, m] += h
        transfers_minus[s, m] -= h

        welfare_plus = calculate_social_welfare(
            transfers_plus, information
        )

        welfare_minus = calculate_social_welfare(
            transfers_minus, information
        )

        numerical_gradient[s, m] = (
            welfare_plus - welfare_minus
        ) / (2 * h)

print("\nANALYTICAL GRADIENT")
print(analytic_gradient)

print("\nNUMERICAL GRADIENT")
print(numerical_gradient)

print("\nMAXIMUM ABSOLUTE DIFFERENCE")
print(np.max(np.abs(
    analytic_gradient - numerical_gradient
)))
