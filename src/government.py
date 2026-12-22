
"""Government optimisation with optional tax financing."""

import numpy as np
from scipy.optimize import minimize

from src import config
from src.information import construct_bayesian_posteriors
from src.model import create_household_types, create_income_groups
from src.household import solve_household


def calculate_tax_revenue(tax_rate):
    """Calculate tax revenue in second-period resource units."""

    groups = create_income_groups()
    revenue = 0.0

    for group in groups:
        expected_income = (
            config.R_F * group.period1_income
            + (1 - config.Q) * group.period2_income
            + config.Q * (group.period2_income - config.L)
        )

        revenue += group.share * tax_rate * expected_income

    return revenue


def calculate_social_welfare(transfers, information, tax_rate=0.0):
    households = create_household_types()
    groups = create_income_groups()

    signal_probabilities = information["P_signal"]
    posteriors = information["P_type_given_signal"]

    welfare = 0.0

    for s_idx, p_signal in enumerate(signal_probabilities):
        if p_signal <= 0:
            continue

        for m_idx, group in enumerate(groups):
            for k_idx, household in enumerate(households):

                result = solve_household(
                    group.period1_income,
                    group.period2_income,
                    household.liquid_wealth,
                    household.borrowing_capacity,
                    transfers[s_idx, m_idx],
                    tax_rate=tax_rate
                )

                welfare += (
                    group.share
                    * group.welfare_weight
                    * p_signal
                    * posteriors[s_idx, k_idx]
                    * result["utility"]
                )

    return welfare


def calculate_welfare_gradient(transfers, information, tax_rate=0.0):
    households = create_household_types()
    groups = create_income_groups()

    signal_probabilities = information["P_signal"]
    posteriors = information["P_type_given_signal"]

    gradient = np.zeros_like(transfers, dtype=float)

    for s_idx, p_signal in enumerate(signal_probabilities):
        if p_signal <= 0:
            continue

        for m_idx, group in enumerate(groups):
            expected_marginal_utility = 0.0

            for k_idx, household in enumerate(households):

                result = solve_household(
                    group.period1_income,
                    group.period2_income,
                    household.liquid_wealth,
                    household.borrowing_capacity,
                    transfers[s_idx, m_idx],
                    tax_rate=tax_rate
                )

                expected_marginal_utility += (
                    posteriors[s_idx, k_idx]
                    * config.BETA
                    * config.Q
                    / result["c2_shock"]
                )

            gradient[s_idx, m_idx] = (
                group.share
                * group.welfare_weight
                * p_signal
                * expected_marginal_utility
            )

    return gradient


def calculate_expected_budget_cost(transfers, information):
    groups = create_income_groups()
    signal_probabilities = information["P_signal"]

    cost = 0.0

    for s_idx, p_signal in enumerate(signal_probabilities):
        for m_idx, group in enumerate(groups):
            cost += (
                config.Q
                * group.share
                * p_signal
                * transfers[s_idx, m_idx]
            )

    return cost


def solve_government(alpha_a, alpha_b, tax_rate=None):
    """
    Solve the government's transfer allocation problem.

    tax_rate=None:
        Use the original exogenous government budget R_G.

    tax_rate between 0 and 1:
        Use proportional income-tax revenue to finance transfers.
    """

    if tax_rate is not None and not 0 <= tax_rate < 1:
        raise ValueError("Tax rate must be between 0 and 1.")

    household_tax_rate = 0.0 if tax_rate is None else tax_rate

    if tax_rate is None:
        available_budget = config.R_G
    else:
        available_budget = calculate_tax_revenue(tax_rate)

    information = construct_bayesian_posteriors(alpha_a, alpha_b)

    signal_probabilities = information["P_signal"]
    active_signals = np.where(signal_probabilities > 0)[0]

    n_active = len(active_signals)
    n_groups = len(create_income_groups())

    def expand_transfers(x):
        full = np.zeros((len(signal_probabilities), n_groups))
        full[active_signals, :] = x.reshape(n_active, n_groups)
        return full

    def objective(x):
        return -calculate_social_welfare(
            expand_transfers(x),
            information,
            household_tax_rate
        )

    def objective_gradient(x):
        gradient = calculate_welfare_gradient(
            expand_transfers(x),
            information,
            household_tax_rate
        )

        return -gradient[active_signals, :].ravel()

    def budget_constraint(x):
        return (
            available_budget
            - calculate_expected_budget_cost(
                expand_transfers(x),
                information
            )
        )

    def budget_gradient(x):
        gradient = np.zeros(
            (len(signal_probabilities), n_groups)
        )

        groups = create_income_groups()

        for s_idx in active_signals:
            for m_idx, group in enumerate(groups):
                gradient[s_idx, m_idx] = (
                    -config.Q
                    * group.share
                    * signal_probabilities[s_idx]
                )

        return gradient[active_signals, :].ravel()

    initial_transfer = (
        available_budget / config.Q
        if available_budget > 0
        else 0.0
    )

    initial_guess = np.full(
        (n_active, n_groups),
        initial_transfer
    ).ravel()

    result = minimize(
        objective,
        initial_guess,
        method="SLSQP",
        jac=objective_gradient,
        bounds=[(0.0, None)] * len(initial_guess),
        constraints=[{
            "type": "ineq",
            "fun": budget_constraint,
            "jac": budget_gradient,
        }],
        options={
            "maxiter": 2000,
            "ftol": 1e-12,
            "disp": False
        },
    )

    optimal_transfers = expand_transfers(result.x)

    return {
        "transfers": optimal_transfers,
        "welfare": -result.fun,
        "budget_used": calculate_expected_budget_cost(
            optimal_transfers, information
        ),
        "available_budget": available_budget,
        "tax_revenue": (
            0.0 if tax_rate is None
            else calculate_tax_revenue(tax_rate)
        ),
        "tax_rate": household_tax_rate,
        "success": result.success,
        "message": result.message,
        "iterations": result.nit,
    }
