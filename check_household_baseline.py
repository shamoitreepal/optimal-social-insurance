
from src.household import solve_household
from src.model import create_household_types, create_income_groups

groups = create_income_groups()
households = create_household_types()

transfers = [3.0, 0.0]

print("HOUSEHOLD BASELINE DIAGNOSTIC")
print("=" * 65)

for m, group in enumerate(groups):
    print(f"\n{group.name}")

    for household in households:
        result = solve_household(
            group.period1_income,
            group.period2_income,
            household.liquid_wealth,
            household.borrowing_capacity,
            transfers[m]
        )

        print(
            f"Type {household.name}: "
            f"x*={result['optimal_x']:.8f}, "
            f"c1={result['c1']:.8f}, "
            f"c2N={result['c2_normal']:.8f}, "
            f"c2S={result['c2_shock']:.8f}, "
            f"U={result['utility']:.8f}, "
            f"Binding={result['borrowing_constraint_binds']}"
        )
