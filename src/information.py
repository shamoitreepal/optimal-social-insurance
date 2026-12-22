
"""
Bayesian information structures.

Constructs signal probabilities and posterior
beliefs about hidden household financial types.
"""

import itertools
import numpy as np

from src import config


SIGNALS = list(itertools.product([0, 1], repeat=2))


def signal_accuracy_probability(signal, indicator, accuracy):
    """
    Probability of observing a signal given the
    corresponding true type indicator.
    """

    if signal == indicator:
        return accuracy

    return 1.0 - accuracy


def construct_signal_probabilities(alpha_a, alpha_b):
    """
    Calculate P(s | k) for every signal and type.

    Rows: signals (LL, LH, HL, HH)
    Columns: types (A, B, C)
    """

    wealth_indicators = [0, 1, 0]
    credit_indicators = [0, 0, 1]

    probabilities = np.zeros((len(SIGNALS), 3))

    for s_idx, (s_a, s_b) in enumerate(SIGNALS):

        for k in range(3):

            p_a = signal_accuracy_probability(
                s_a,
                wealth_indicators[k],
                alpha_a
            )

            p_b = signal_accuracy_probability(
                s_b,
                credit_indicators[k],
                alpha_b
            )

            probabilities[s_idx, k] = p_a * p_b

    return probabilities


def construct_bayesian_posteriors(alpha_a, alpha_b):
    """
    Calculate signal probabilities P(s) and
    posterior probabilities P(k | s).
    """

    type_shares = np.array(config.TYPE_SHARES)

    conditional_probabilities = construct_signal_probabilities(
        alpha_a,
        alpha_b
    )

    signal_probabilities = (
        conditional_probabilities @ type_shares
    )

    posterior_probabilities = np.zeros_like(
        conditional_probabilities
    )

    for s_idx, p_signal in enumerate(signal_probabilities):

        if p_signal > 0:

            posterior_probabilities[s_idx, :] = (
                type_shares
                * conditional_probabilities[s_idx, :]
                / p_signal
            )

    return {
        "signals": SIGNALS,
        "P_signal_given_type": conditional_probabilities,
        "P_signal": signal_probabilities,
        "P_type_given_signal": posterior_probabilities,
    }


def construct_all_information_environments():
    """Construct all four information environments."""

    results = {}

    for name, parameters in config.INFORMATION_ENVIRONMENTS.items():

        results[name] = construct_bayesian_posteriors(
            alpha_a=parameters["alpha_a"],
            alpha_b=parameters["alpha_b"],
        )

    return results
