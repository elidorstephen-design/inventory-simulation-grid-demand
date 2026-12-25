"""
Inventory policy simulation (Monte Carlo)
------------------------------------------
Question: for one product, what reorder point (and therefore safety stock)
balances holding cost against stockout cost?

Policy: continuous review (s, Q).
  - Every day, if (inventory on hand + on order) <= s, place an order of Q units.
  - Orders arrive after a random lead time.
  - Demand each day is random. Unmet demand is lost (lost sales).

Two service measures are reported:
  - fill rate: % of demand units that were filled from stock
  - cycle service level: % of order cycles with NO stockout
    (this is the measure the classic safety stock formula predicts)

Run:  python3 inventory_sim.py
"""
import math
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")  # lets the script save plots without a screen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- 1. ASSUMPTIONS (change these and re-run) ----------------
DEMAND_MEAN = 50        # average units sold per day
DEMAND_STD = 15         # day-to-day variation in demand
LEAD_MEAN = 7           # average supplier lead time (days)
LEAD_STD = 2            # variation in lead time (days)  <- try a "less reliable" supplier
ORDER_QTY = 500         # Q: units per order
HOLD_COST = 0.50        # $ per unit per day held in inventory
STOCKOUT_COST = 20.00   # $ lost per unit of unmet demand (lost margin + goodwill)
ORDER_COST = 100.00     # $ fixed cost each time an order is placed
DAYS = 365              # length of one simulated year
RUNS = 300              # Monte Carlo runs per policy (more = smoother results)
SEED = 42


# ---------------- 2. ONE SIMULATED YEAR ----------------
def simulate_one_year(reorder_point, rng):
    """Simulate DAYS days under a reorder point.
    Returns (total_cost, fill_rate, cycles, stockout_cycles)."""
    on_hand = reorder_point + ORDER_QTY   # start with a reasonable stock level
    pipeline = []                         # each order: [arrival_day, qty, had_stockout]
    holding = stockout = ordering = 0.0
    demand_total = filled_total = 0.0
    cycles = stockout_cycles = 0

    for day in range(DAYS):
        # a) receive any orders arriving today
        for arrival, qty, had_stockout in pipeline:
            if arrival <= day:
                on_hand += qty
                cycles += 1
                stockout_cycles += had_stockout
        pipeline = [o for o in pipeline if o[0] > day]

        # b) today's random demand
        demand = max(0, round(rng.normal(DEMAND_MEAN, DEMAND_STD)))
        sold = min(on_hand, demand)
        on_hand -= sold
        demand_total += demand
        filled_total += sold
        if demand > sold:
            stockout += (demand - sold) * STOCKOUT_COST
            for order in pipeline:        # these open orders' cycles had a stockout
                order[2] = True

        # c) holding cost on what is left at end of day
        holding += on_hand * HOLD_COST

        # d) reorder decision uses inventory position (on hand + on order)
        position = on_hand + sum(o[1] for o in pipeline)
        if position <= reorder_point:
            lead = max(1, round(rng.normal(LEAD_MEAN, LEAD_STD)))
            pipeline.append([day + lead, ORDER_QTY, False])
            ordering += ORDER_COST

    total_cost = holding + stockout + ordering
    return total_cost, filled_total / demand_total, cycles, stockout_cycles


# ---------------- 3. THEORY (classic safety stock formula) ----------------
SIGMA_LT = math.sqrt(LEAD_MEAN * DEMAND_STD**2 + (DEMAND_MEAN**2) * LEAD_STD**2)


def theory_cycle_service_level(reorder_point):
    """P(demand during lead time <= reorder point), assuming it is ~Normal."""
    return NormalDist(DEMAND_MEAN * LEAD_MEAN, SIGMA_LT).cdf(reorder_point)


def theory_reorder_point(target_service):
    z = NormalDist().inv_cdf(target_service)
    return DEMAND_MEAN * LEAD_MEAN + z * SIGMA_LT, z * SIGMA_LT


# ---------------- 4. MONTE CARLO OVER MANY POLICIES ----------------
def evaluate_policies(reorder_points):
    rng = np.random.default_rng(SEED)
    rows = []
    for s in reorder_points:
        res = [simulate_one_year(s, rng) for _ in range(RUNS)]
        cycles = sum(r[2] for r in res)
        bad = sum(r[3] for r in res)
        rows.append({
            "reorder_point": s,
            "avg_total_cost": np.mean([r[0] for r in res]),
            "fill_rate": np.mean([r[1] for r in res]),
            "cycle_service_sim": 1 - bad / cycles,
            "cycle_service_theory": theory_cycle_service_level(s),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    points = list(range(200, 801, 50))
    df = evaluate_policies(points)
    print(df.round(3).to_string(index=False))

    best = df.loc[df["avg_total_cost"].idxmin()]
    print(f"\nLowest simulated cost: reorder point = {int(best['reorder_point'])} "
          f"(avg annual cost ${best['avg_total_cost']:,.0f}, "
          f"fill rate {best['fill_rate']:.1%}, "
          f"cycle service level {best['cycle_service_sim']:.1%})")

    rop, ss = theory_reorder_point(0.95)
    print(f"Formula for a 95% cycle service level: reorder point ~ {rop:.0f} "
          f"(safety stock ~ {ss:.0f} units)")

    # Plots
    fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(df["reorder_point"], df["avg_total_cost"], marker="o", color="tab:blue")
    ax1.set_xlabel("Reorder point (units)")
    ax1.set_ylabel("Average annual total cost ($)")
    ax1.set_title("Cost vs. reorder point")
    ax3.plot(df["reorder_point"], df["cycle_service_sim"] * 100, marker="o", label="Simulation")
    ax3.plot(df["reorder_point"], df["cycle_service_theory"] * 100, linestyle="--", label="Formula")
    ax3.plot(df["reorder_point"], df["fill_rate"] * 100, marker="s", label="Fill rate")
    ax3.set_xlabel("Reorder point (units)")
    ax3.set_ylabel("Service level (%)")
    ax3.set_title("Simulation vs. formula")
    ax3.legend()
    fig.tight_layout()
    fig.savefig("inventory_results.png", dpi=150)
    df.to_csv("inventory_results.csv", index=False)
    print("Saved inventory_results.png and inventory_results.csv")
