
"""Household optimisation with optional proportional income taxation."""

import numpy as np
from scipy.optimize import brentq

from src import config


def household_utility(
    x, y1, y2, wealth, borrowing_capacity, transfer, tax_rate=0.0
):
    net_y1 = (1 - tax_rate) * y1
    net_y2 = (1 - tax_rate) * y2
    net_shock_income = (1 - tax_rate) * (y2 - config.L)

    c1 = net_y1 + wealth - x
    c2_normal = net_y2 + config.R_F * x
    c2_shock = net_shock_income + config.R_F * x + transfer

    if min(c1, c2_normal, c2_shock) <= 0:
        return -np.inf

    return (
        np.log(c1)
        + config.BETA * (
            (1 - config.Q) * np.log(c2_normal)
            + config.Q * np.log(c2_shock)
        )
    )


def euler_equation(x, y1, y2, wealth, transfer, tax_rate=0.0):
    net_y1 = (1 - tax_rate) * y1
    net_y2 = (1 - tax_rate) * y2
    net_shock_income = (1 - tax_rate) * (y2 - config.L)

    c1 = net_y1 + wealth - x
    c2_normal = net_y2 + config.R_F * x
    c2_shock = net_shock_income + config.R_F * x + transfer

    return (
        -1 / c1
        + config.BETA * config.R_F * (
            (1 - config.Q) / c2_normal
            + config.Q / c2_shock
        )
    )


def solve_household(
    y1, y2, wealth, borrowing_capacity, transfer, tax_rate=0.0
):
    net_y1 = (1 - tax_rate) * y1
    net_y2 = (1 - tax_rate) * y2
    net_shock_income = (1 - tax_rate) * (y2 - config.L)

    lower_bound = max(
        -borrowing_capacity,
        -net_y2 / config.R_F,
        -(net_shock_income + transfer) / config.R_F
    ) + 1e-10

    upper_bound = net_y1 + wealth - 1e-10

    if lower_bound >= upper_bound:
        raise ValueError("No feasible saving/borrowing interval.")

    phi_lower = euler_equation(
        lower_bound, y1, y2, wealth, transfer, tax_rate
    )

    if phi_lower <= 0:
        optimal_x = lower_bound
        constraint_binds = np.isclose(
            optimal_x, -borrowing_capacity, atol=1e-7
        )
    else:
        optimal_x = brentq(
            euler_equation,
            lower_bound,
            upper_bound,
            args=(y1, y2, wealth, transfer, tax_rate),
            xtol=1e-12
        )
        constraint_binds = False

    c1 = net_y1 + wealth - optimal_x
    c2_normal = net_y2 + config.R_F * optimal_x
    c2_shock = net_shock_income + config.R_F * optimal_x + transfer

    return {
        "optimal_x": optimal_x,
        "utility": household_utility(
            x=optimal_x,
            y1=y1,
            y2=y2,
            wealth=wealth,
            borrowing_capacity=borrowing_capacity,
            transfer=transfer,
            tax_rate=tax_rate
        ),
        "c1": c1,
        "c2_normal": c2_normal,
        "c2_shock": c2_shock,
        "borrowing_constraint_binds": constraint_binds
    }
