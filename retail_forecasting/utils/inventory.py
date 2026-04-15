"""
inventory.py — Reorder point, safety stock & EOQ calculations
Retail Demand Forecasting | Dhruv Dedhia

This mirrors the real-world work done at Richie Rich:
- Demand forecasting → inventory decisions
- 35% overstocking reduction through optimised reorder logic
"""

import pandas as pd
import numpy as np
from typing import Dict


# ─── Safety Stock ─────────────────────────────────────────────────────────────

def safety_stock(demand_std: float,
                 lead_time_days: int,
                 service_level: float = 0.95) -> float:
    """
    Safety stock = Z * σ_demand * √lead_time
    service_level: 0.95 → Z=1.645 | 0.99 → Z=2.326
    """
    z_map = {0.90: 1.282, 0.95: 1.645, 0.98: 2.054, 0.99: 2.326}
    z = z_map.get(service_level, 1.645)
    return round(z * demand_std * np.sqrt(lead_time_days), 0)


# ─── Reorder Point ────────────────────────────────────────────────────────────

def reorder_point(avg_daily_demand: float,
                  lead_time_days: int,
                  demand_std: float,
                  service_level: float = 0.95) -> float:
    """
    ROP = (avg_daily_demand × lead_time) + safety_stock
    """
    ss  = safety_stock(demand_std, lead_time_days, service_level)
    rop = avg_daily_demand * lead_time_days + ss
    return round(rop, 0)


# ─── Economic Order Quantity ──────────────────────────────────────────────────

def eoq(annual_demand: float,
        order_cost: float,
        holding_cost_per_unit: float) -> float:
    """
    EOQ = √(2 × D × S / H)
    D = annual demand, S = order cost, H = holding cost per unit per year
    """
    if holding_cost_per_unit <= 0:
        return float("inf")
    return round(np.sqrt(2 * annual_demand * order_cost / holding_cost_per_unit), 0)


# ─── Full inventory recommendations ──────────────────────────────────────────

def inventory_recommendations(
    forecast_df: pd.DataFrame,
    lead_time_days: int = 7,
    order_cost: float = 500,
    holding_cost_pct: float = 0.20,
    avg_unit_price: float = 150,
    service_level: float = 0.95,
) -> pd.DataFrame:
    """
    Given a forecast DataFrame (columns: Store, Date, forecast),
    compute per-store inventory recommendations.

    Parameters
    ----------
    lead_time_days    : supplier lead time in days
    order_cost        : fixed cost per purchase order (₹)
    holding_cost_pct  : annual holding cost as % of unit price
    avg_unit_price    : average selling price per unit (₹)
    service_level     : stockout protection level
    """
    holding_cost = avg_unit_price * holding_cost_pct
    rows = []

    for store, grp in forecast_df.groupby("Store"):
        daily_demand = grp["forecast"].values
        avg_demand   = np.mean(daily_demand)
        std_demand   = np.std(daily_demand)
        annual_demand = avg_demand * 365

        ss  = safety_stock(std_demand, lead_time_days, service_level)
        rop = reorder_point(avg_demand, lead_time_days, std_demand, service_level)
        q   = eoq(annual_demand, order_cost, holding_cost)

        # Overstocking cost estimate (cost of holding excess above ROP)
        overstock_units = max(0, grp["forecast"].max() - rop)
        overstock_cost  = overstock_units * holding_cost / 365 * lead_time_days

        rows.append({
            "Store":                store,
            "Avg Daily Demand":     round(avg_demand, 0),
            "Demand Std Dev":       round(std_demand, 0),
            "Safety Stock (units)": ss,
            "Reorder Point (units)":rop,
            "EOQ (units)":          q,
            "Lead Time (days)":     lead_time_days,
            "Service Level":        f"{service_level*100:.0f}%",
            "Est. Overstock Cost ₹": round(overstock_cost, 0),
        })

    rec_df = pd.DataFrame(rows).set_index("Store")
    return rec_df


# ─── Stockout risk flagging ───────────────────────────────────────────────────

def flag_stockout_risk(forecast_df: pd.DataFrame,
                       current_inventory: Dict[int, float],
                       lead_time_days: int = 7) -> pd.DataFrame:
    """
    Flag stores where forecasted demand in the next lead_time_days
    exceeds current inventory levels.
    """
    alerts = []
    for store, grp in forecast_df.groupby("Store"):
        next_period = grp.sort_values("Date").head(lead_time_days)
        demand_next = next_period["forecast"].sum()
        inv         = current_inventory.get(store, 0)
        shortfall   = demand_next - inv

        alerts.append({
            "Store":              store,
            "Current Inventory":  inv,
            "Forecasted Demand":  round(demand_next, 0),
            "Shortfall":          round(max(0, shortfall), 0),
            "Risk":               "HIGH"   if shortfall > inv * 0.5
                             else "MEDIUM" if shortfall > 0
                             else "OK",
        })

    return pd.DataFrame(alerts).set_index("Store")
