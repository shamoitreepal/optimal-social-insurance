
"""
Core economic model definitions.

Defines the household types, income groups,
and baseline model parameters.
"""

from dataclasses import dataclass

from src import config


@dataclass(frozen=True)
class HouseholdType:
    name: str
    liquid_wealth: float
    borrowing_capacity: float
    share: float


@dataclass(frozen=True)
class IncomeGroup:
    name: str
    period1_income: float
    period2_income: float
    share: float
    welfare_weight: float


@dataclass(frozen=True)
class ModelParameters:
    beta: float
    risk_free_return: float
    shock_probability: float
    income_loss: float
    government_budget: float


def create_household_types():
    """Construct the three hidden financial types."""

    return [
        HouseholdType(
            name=config.TYPE_NAMES[i],
            liquid_wealth=config.LIQUID_WEALTH[i],
            borrowing_capacity=config.BORROWING_CAPACITY[i],
            share=config.TYPE_SHARES[i],
        )
        for i in range(3)
    ]


def create_income_groups():
    """Construct the two observable income groups."""

    return [
        IncomeGroup(
            name=f"Group {i + 1}",
            period1_income=config.Y1[i],
            period2_income=config.Y2[i],
            share=config.INCOME_SHARES[i],
            welfare_weight=config.WELFARE_WEIGHTS[i],
        )
        for i in range(2)
    ]


def create_model_parameters():
    """Load the baseline model parameters."""

    return ModelParameters(
        beta=config.BETA,
        risk_free_return=config.R_F,
        shock_probability=config.Q,
        income_loss=config.L,
        government_budget=config.R_G,
    )
