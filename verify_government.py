
import numpy as np
from scipy.optimize import minimize_scalar

from src.information import construct_bayesian_posteriors
from src.government import calculate_social_welfare

information = construct_bayesian_posteriors(0.5, 0.5)

def objective(t1):
    t2 = 3.0 - t1

    transfers = np.tile(
        np.array([t1, t2]),
        (4, 1)
    )

    return -calculate_social_welfare(
        transfers, information
    )

result = minimize_scalar(
    objective,
    bounds=(0.0, 3.0),
    method="bounded",
    options={"xatol": 1e-12}
)

print("Independent optimisation")
print("------------------------")
print("Group 1 transfer:", result.x)
print("Group 2 transfer:", 3.0 - result.x)
print("Maximum welfare:", -result.fun)

print("\nProposal allocation welfare:")
print(-objective(2.57962629))

print("\nOur allocation welfare:")
print(-objective(3.0))
