# Inventory Simulation Using Real Grid Demand Data

A Python Monte Carlo simulation that tests how a gas power plant should set its reorder point for a consumable part (filters, seals, chemicals), using 11 years of real electricity demand data.

## The question

Should a plant use one fixed reorder point all year, or one that changes with the season? And how much does supplier reliability matter compared with the reorder rule?

## Data

- **Source:** U.S. Energy Information Administration (EIA) Hourly Electric Grid Monitor, Southern Company balancing authority (SOCO)
- **Range:** July 2015 to December 2026, daily demand
- **Cleaning:** removed one clearly erroneous day (Dec 5, 2017: reported demand was about half the forecast), left 52 days with no reported data blank, and dropped the incomplete final day. Real cold-snap and heat-wave spikes were kept because they match the forecast and are the days that cause stockouts.

## Method

- Inventory policy: continuous review (s, Q) with lost sales, order quantity 500
- Daily usage is assumed proportional to grid demand, scaled to an average of 50 units/day
- Each simulated year replays a randomly chosen real year (2016-2025) of demand; supplier lead time is random (mean 7 days)
- Reorder points come from the classic safety stock formula, SS = z x sigma_LT, with z = 1.645 (95% target)
  - **Fixed:** one reorder point from annual average demand
  - **Seasonal:** a separate reorder point for each month from that month's average and variability
- 300 simulated years per scenario; cost = holding + stockout + ordering

## Results

| Supplier lead-time std | Policy | Avg annual cost | Fill rate | Cycle service level |
|---|---|---|---|---|
| 2 days | Fixed | $83,183 | 99.4% | 89.4% |
| 2 days | Seasonal | $81,237 | 99.7% | 94.3% |
| 4 days | Fixed | $111,591 | 99.2% | 91.3% |
| 4 days | Seasonal | $110,416 | 99.5% | 92.8% |

- The seasonal policy beat the fixed one on both cost (about 1-2%) and service (stockout-free order cycles up 5 points with the reliable supplier).
- A less reliable supplier raised annual cost by about $29,000 (36%), roughly 15 times the savings from the seasonal policy. Supplier reliability mattered far more than the reorder rule.

![Results](real_data_results.png)

## Limitations

- Parts usage is assumed proportional to grid demand; it was not measured.
- Only 10 real years of demand are replayed, so there are 10 demand scenarios.
- Seasonal reorder points were computed from the same years used to test them (in-sample).
- Holding, stockout, and ordering costs are illustrative, not real quotes.

## Run it

```
pip install numpy pandas matplotlib
python inventory_sim_real.py
```

Keep `soco_daily_demand_clean.csv` in the same folder. The script prints the results and a plain-English summary, and saves `real_data_results.csv`, `real_data_results.png`, and `real_data_summary.txt`.

`inventory_sim.py` is the simpler first version using made-up normal demand.

## Files

| File | What it is |
|---|---|
| `inventory_sim_real.py` | Main simulation using real EIA demand |
| `inventory_sim.py` | Generic version with synthetic demand |
| `soco_daily_demand_clean.csv` | Cleaned daily demand data |
| `real_data_results.png` | Reorder points by month and cost comparison |
