# Optimal Social Insurance under Hidden Financial Heterogeneity

### A Computational Economics and Python Optimisation Project

A computational framework for studying how hidden household financial characteristics and imperfect government information affect optimal social insurance allocation.

The project models heterogeneous households, constructs Bayesian information structures, solves household saving and borrowing decisions, and optimises government transfers under alternative information and financing arrangements.

---

## Project Overview

Governments often have incomplete information about households' financial circumstances. Two households with similar observable incomes may differ substantially in liquid wealth and access to credit.

These hidden differences affect their ability to smooth consumption during adverse economic shocks.

This project investigates how government information about household financial characteristics can improve the allocation of social insurance transfers.

The computational model focuses on three financial household types, two observable income groups, and four alternative government information environments.

## Key Objectives

- Model heterogeneous households with different liquid wealth and borrowing constraints.
- Construct Bayesian information structures for imperfect government signals.
- Solve household consumption-saving decisions using numerical optimisation.
- Derive and implement optimal government transfer allocations.
- Compare social welfare across alternative information environments.
- Conduct sensitivity analysis and robustness experiments.
- Extend the model to incorporate proportional income taxation and tax-financed transfers.

## Economic Framework

### 1. Household heterogeneity

Households differ in two hidden financial characteristics:

- Liquid wealth.
- Borrowing capacity.

The model considers three household types:

| Type | Liquid wealth | Borrowing capacity |
|---|---:|---:|
| A | 1 | 0.5 |
| B | 5 | 0.5 |
| C | 1 | 3 |

Households also belong to one of two observable income groups.

### 2. Household optimisation

The model considers a two-period consumption-saving problem.

Households choose first-period saving or borrowing to maximise expected utility:

\[
\max_x \quad
\log(c_1)+\beta\left[
(1-q)\log(c_2^N)+q\log(c_2^S)
\right]
\]

Subject to the borrowing constraint:

\[
x\geq -b_k
\]

Consumption depends on household income, liquid wealth, saving, the adverse shock and government transfers.

The household problem is solved numerically using the Euler equation and a root-finding algorithm.

### 3. Bayesian government information

The government may receive imperfect signals about household wealth and borrowing capacity.

Four information environments are considered:

| Environment | Wealth signal | Credit signal |
|---|---|---|
| Neither | Uninformative | Uninformative |
| Wealth only | Perfect | Uninformative |
| Credit only | Uninformative | Perfect |
| Both | Perfect | Perfect |

Bayesian posterior probabilities are constructed to determine the government's beliefs about hidden household types.

### 4. Government optimisation

The government chooses transfers to maximise social welfare subject to a government budget constraint and non-negative transfer restrictions.

The optimisation problem is solved using Sequential Least Squares Programming (SLSQP).

The welfare gradient is calculated using the envelope condition.

### 5. Tax-financing extension

The project extends the baseline model by introducing proportional income taxation.

Tax revenue finances government transfers, while households make consumption-saving decisions using after-tax income.

The following tax-rate scenarios are examined:

\[
\tau\in\{0.02,0.05,0.10\}
\]

This extension examines the interaction between taxation, social insurance and the value of government information.

---

## Computational Methodology

| Component | Implementation |
|---|---|
| Model specification | Python |
| Numerical computation | NumPy |
| Household optimisation | Euler equation and Brent root-finding |
| Government optimisation | SciPy SLSQP |
| Bayesian inference | Conditional probabilities and Bayes' rule |
| Data processing | Pandas |
| Visualisation | Matplotlib |
| Numerical validation | Analytical and finite-difference gradients; KKT conditions |

## Experiments

The project includes the following numerical experiments:

**Information experiments**
- No government information.
- Wealth information only.
- Credit information only.
- Combined wealth and credit information.

**Sensitivity analysis**
- Changes in Type B liquid wealth.
- Changes in Type C borrowing capacity.

**Robustness analysis**
- Changes in adverse shock probability.
- Changes in adverse shock severity.

**Tax-financing analysis**
- Comparison of three proportional income-tax rates.
- Welfare comparisons across all four information environments.
- Optimal transfer allocation under tax financing.

---

## Selected Computational Results

### Baseline welfare

| Information environment | Social welfare |
|---|---:|
| Neither | 4.817189 |
| Wealth only | 4.817594 |
| Credit only | 4.817303 |
| Both | 4.817597 |

### Tax-financing experiment

| Tax rate | Neither | Wealth only | Credit only | Both |
|---|---:|---:|---:|---:|
| 2% | 4.794141 | 4.794546 | 4.794294 | 4.794551 |
| 5% | 4.790857 | 4.791237 | 4.791000 | 4.791249 |
| 10% | 4.764567 | 4.764742 | 4.764661 | 4.764756 |

All reported tax-financing optimisation runs converged successfully.

The numerical experiments indicate that:

- Government information improves welfare in the tested calibration.
- Wealth information produces larger welfare gains than credit information in the tested scenarios.
- The combined information environment produces the highest welfare.
- Higher shock probability and severity increase the value of information.
- Higher tax rates reduce welfare in the tested tax-financing scenarios.

These findings are conditional on the model specification and calibration.

---

## Visualisations

The project generates figures covering:

- Social welfare across tax rates.
- Welfare gains from government information.
- Optimal transfer allocation across information environments.
- Household wealth sensitivity.
- Borrowing-capacity sensitivity.
- Shock probability robustness.
- Shock severity robustness.
- Government revenue and transfer expenditure.

All figures are saved in `results/figures/`.

---

## Numerical Validation

The implementation includes several validation exercises:

- Comparison of the household Euler-equation solution with an independent bounded numerical optimiser.
- Analytical welfare-gradient verification against finite-difference gradients.
- Government budget-constraint verification.
- Karush–Kuhn–Tucker (KKT) condition checks for optimal transfer allocations.

These checks help establish the numerical consistency of the implemented optimisation procedures.

---

## Project Structure

```text
optimal-social-insurance/
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── model.py
│   ├── information.py
│   ├── household.py
│   ├── government.py
│   ├── experiments.py
│   └── utils.py
│
├── results/
│   ├── baseline/
│   ├── sensitivity/
│   ├── robustness/
│   └── figures/
│
├── run.py
├── tax_financing.py
├── make_figures.py
├── make_sensitivity_figures.py
├── check_household_baseline.py
├── check_gradient.py
├── check_kkt.py
├── check_allocation.py
├── verify_government.py
│
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd optimal-social-insurance
```

Create and activate a virtual environment:

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

### Baseline model

```bash
python run.py
```

### Tax-financing experiments

```bash
python tax_financing.py
```

### Generate tax-financing figures

```bash
python make_figures.py
```

### Generate sensitivity and robustness figures

```bash
python make_sensitivity_figures.py
```

---

## Limitations

- The results are generated from a calibrated theoretical model, not household-level empirical data.
- The model uses a two-period framework and a simplified household type structure.
- The tax-financing extension assumes fixed proportional tax rates and does not model behavioural labour-supply responses.
- Government financing is evaluated using expected resource revenue rather than a state-by-state balanced budget.
- Numerical findings are specific to the chosen calibration and parameter ranges.

## Project Focus

This project demonstrates the application of economic theory, Bayesian inference, numerical optimisation and computational methods to a social insurance allocation problem.

**Core skills:** Computational Economics · Python · Bayesian Inference · Numerical Optimisation · SciPy · Sensitivity Analysis · Robustness Analysis · Economic Modelling
