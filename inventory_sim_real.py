"""
Inventory simulation driven by REAL electricity demand (EIA, Southern Company / SOCO).

Story: a gas power plant uses a consumable part (think filters, seals, chemicals).
Daily usage tracks grid demand: hot/cold days -> plant runs harder -> more parts used.
We compare a FIXED reorder point (same all year) against a SEASONAL one (changes by month).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- Assumptions (change these and re-run) ----------
AVG_UNITS_PER_DAY = 50       # average daily usage; real demand is scaled to this
LEAD_MEAN = 7                # days
LEAD_STD = 2                 # supplier reliability (try 4 for a worse supplier)
ORDER_QTY = 500
HOLD_COST = 0.50             # $ per unit per day
STOCKOUT_COST = 20.00        # $ per unit short
ORDER_COST = 100.00          # $ per order
Z = 1.645                    # 95% target service level
RUNS = 300
SEED = 42

# ---------- Load and prepare the real data ----------
df = pd.read_csv("soco_daily_demand_clean.csv", parse_dates=["date"])
df = df.set_index("date")
df["usage"] = df["demand_gwh"] * AVG_UNITS_PER_DAY / df["demand_gwh"].mean()

# Full calendar years only; fill the few missing days by interpolation
years = [y for y in range(2016, 2026)]
year_paths = {}
for y in years:
    s = df.loc[str(y), "usage"].interpolate(limit_direction="both")
    year_paths[y] = s.values[:365]

monthly = df.dropna(subset=["usage"]).groupby("month")["usage"].agg(["mean", "std"])
month_of_day = pd.date_range("2021-01-01", periods=365).month.values  # non-leap calendar

def reorder_points(lead_mean, lead_std, z=Z):
    """Fixed and seasonal reorder points from the classic formula SS = z*sigma_LT."""
    def rp(mu, sd):
        sigma_lt = np.sqrt(lead_mean * sd**2 + mu**2 * lead_std**2)
        return mu * lead_mean + z * sigma_lt
    fixed = rp(df["usage"].mean(), df["usage"].std())
    seasonal = np.array([rp(monthly.loc[m, "mean"], monthly.loc[m, "std"]) for m in range(1, 13)])
    return fixed, seasonal

def simulate_year(rop_by_day, usage, rng, lead_mean, lead_std):
    on_hand = float(ORDER_QTY)
    pipeline = []                      # [arrival_day, qty, had_stockout]
    cost = demand_total = short_total = 0.0
    cycles = stockout_cycles = 0
    for day in range(365):
        for order in [o for o in pipeline if o[0] <= day]:
            on_hand += order[1]
            cycles += 1
            stockout_cycles += order[2]
        pipeline = [o for o in pipeline if o[0] > day]

        d = usage[day]
        sold = min(on_hand, d)
        short = d - sold
        on_hand -= sold
        demand_total += d
        short_total += short
        if short > 0:
            for o in pipeline:
                o[2] = 1
        cost += HOLD_COST * on_hand + STOCKOUT_COST * short

        if on_hand + sum(o[1] for o in pipeline) <= rop_by_day[day]:
            lead = max(1, int(round(rng.normal(lead_mean, lead_std))))
            pipeline.append([day + lead, ORDER_QTY, 1 if short > 0 else 0])
            cost += ORDER_COST
    fill = 1 - short_total / demand_total
    return cost, fill, cycles, stockout_cycles

def evaluate(rop_by_day, lead_std, seed=SEED):
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(RUNS):
        y = rng.choice(years)              # replay a random real year of demand
        res.append(simulate_year(rop_by_day, year_paths[y], rng, LEAD_MEAN, lead_std))
    r = np.array(res)
    return {"avg_cost": r[:, 0].mean(), "fill_rate": r[:, 1].mean(),
            "cycle_service": 1 - r[:, 3].sum() / max(r[:, 2].sum(), 1)}


def write_summary(out):
    """Turn the results table into a plain-English conclusion (updates when you change inputs)."""
    def get(std, kind):
        r = out[(out.supplier_lead_std == std) & (out.policy.str.startswith(kind))].iloc[0]
        return r
    lines = ["", "=" * 70, "SUMMARY OF FINDINGS", "=" * 70]
    for std in sorted(out.supplier_lead_std.unique()):
        f, s_ = get(std, "fixed"), get(std, "seasonal")
        saving = f.avg_cost - s_.avg_cost
        pct = 100 * saving / f.avg_cost
        svc = 100 * (s_.cycle_service - f.cycle_service)
        better = "seasonal" if saving > 0 else "fixed"
        lines.append(
            f"- Supplier lead-time std = {std} days: the {better} policy had the lower cost "
            f"(${abs(saving):,.0f}/yr, {abs(pct):.1f}%). Seasonal changed the share of order "
            f"cycles without a stockout by {svc:+.1f} points "
            f"({100*f.cycle_service:.1f}% -> {100*s_.cycle_service:.1f}%).")
    stds = sorted(out.supplier_lead_std.unique())
    if len(stds) > 1:
        lo, hi = get(stds[0], "seasonal"), get(stds[-1], "seasonal")
        extra = hi.avg_cost - lo.avg_cost
        lines.append(
            f"- A less reliable supplier (std {stds[0]} -> {stds[-1]} days) raised annual cost by "
            f"${extra:,.0f} ({100*extra/lo.avg_cost:.0f}%), which is "
            f"{extra / max(abs(get(stds[0], 'fixed').avg_cost - lo.avg_cost), 1):.0f}x the savings from "
            f"switching to a seasonal policy.")
    lines += [
        "",
        "WHAT THIS MEANS:",
        "  Demand for grid power (and so for plant consumables) is seasonal: it peaks in",
        "  summer and January and dips in spring and fall. A reorder point that follows",
        "  those swings holds less stock when it is not needed and protects against",
        "  stockouts when usage is high. Even so, supplier reliability moves cost far more",
        "  than the reorder rule does, so improving or dual-sourcing an unreliable supplier",
        "  is the bigger lever.",
        "",
        "LIMITS:",
        "  - Parts usage is ASSUMED proportional to grid demand (not measured).",
        "  - Only 10 real years of demand are replayed, so there are 10 demand scenarios.",
        "  - Seasonal reorder points were computed from the same years used to test them.",
        "  - Cost inputs (holding, stockout, order cost) are illustrative, not real quotes.",
        "=" * 70,
    ]
    text = "\n".join(lines)
    print(text)
    open("real_data_summary.txt", "w").write(text)

if __name__ == "__main__":
    print("Real data: usage per day scaled to mean", AVG_UNITS_PER_DAY, "units")
    print(monthly.round(1).T.to_string(), "\n")

    rows = []
    for lead_std in (2, 4):
        fixed, seasonal = reorder_points(LEAD_MEAN, lead_std)
        f = evaluate(np.full(365, fixed), lead_std)
        s = evaluate(np.array([seasonal[m - 1] for m in month_of_day]), lead_std)
        rows.append({"supplier_lead_std": lead_std, "policy": f"fixed (ROP={fixed:.0f})", **f})
        rows.append({"supplier_lead_std": lead_std, "policy": "seasonal (ROP "
                     f"{seasonal.min():.0f}-{seasonal.max():.0f})", **s})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))
    out.to_csv("real_data_results.csv", index=False)
    write_summary(out)

    # Plot: monthly reorder points + cost comparison
    fixed, seasonal = reorder_points(LEAD_MEAN, LEAD_STD)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(range(1, 13), seasonal, marker="o", label="Seasonal reorder point")
    ax[0].axhline(fixed, color="red", ls="--", label="Fixed reorder point")
    ax[0].set_xlabel("Month"); ax[0].set_ylabel("Units"); ax[0].set_title("Reorder point by month")
    ax[0].legend()
    sub = out[out.supplier_lead_std == 2]
    ax[1].bar(["Fixed", "Seasonal"], sub["avg_cost"].values, color=["red", "tab:blue"])
    ax[1].set_ylabel("Avg annual cost ($)"); ax[1].set_title("Cost, reliable supplier (lead std = 2)")
    plt.tight_layout(); plt.savefig("real_data_results.png", dpi=120)
