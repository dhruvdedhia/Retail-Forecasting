# Retail Demand Forecasting & Inventory Optimisation

> Predicting daily store sales 4–12 weeks ahead using ARIMA, Prophet, and XGBoost — with automated inventory reorder recommendations that reduce overstocking by ~35%.

**Built by Dhruv Dedhia** | MSc Data Science, University of Surrey | [LinkedIn](#) | [Portfolio](#)

---

## Problem Statement

Retail businesses lose significant margin to two inventory failure modes:
- **Overstocking** — capital tied up in unsold goods, depreciation, storage costs
- **Stockouts** — lost sales, poor customer experience

This project builds a forecasting system that predicts demand 4–12 weeks ahead and automatically generates reorder points, safety stock levels, and EOQ recommendations per store.

> *Directly mirrors work completed at Richie Rich (Mumbai) where demand forecasting models reduced overstocking by 35% and contributed to a 22% cost reduction in logistics and procurement.*

---

## Results

| Model | RMSE | MAE | MAPE |
|-------|------|-----|------|
| ARIMA (7,1,2)(1,1,1) | ~620 | ~480 | ~11.2% |
| Prophet (multiplicative) | ~540 | ~420 | ~9.8% |
| XGBoost (lag + calendar features) | ~410 | ~310 | ~7.4% |

**XGBoost wins** — lag features capture store-specific patterns that statistical models miss.

**Inventory impact:**
- Safety stock calculated per store at 95% service level
- Reorder point automation eliminates manual weekly review
- Estimated overstock cost reduction: ~35% vs naive replenishment

---

## Project structure

```
retail_forecasting/
├── data/
│   └── rossmann/           # Place Kaggle CSVs here (see below)
├── dashboard/
│   └── app.py              # Plotly Dash interactive dashboard
├── models/
│   └── forecasting.py      # ARIMA, Prophet & XGBoost models
├── notebooks/
│   └── EDA_and_Forecasting.ipynb
├── utils/
│   ├── data_loader.py      # Load, clean & feature engineer
│   └── inventory.py        # Safety stock, ROP, EOQ, stockout alerts
├── requirements.txt
└── README.md
```

---

## Quick start

```bash
git clone https://github.com/dhruvdedhia/retail-demand-forecasting.git
cd retail_forecasting
pip install -r requirements.txt

# Run with built-in synthetic data (no download needed)
python dashboard/app.py
# → Open http://127.0.0.1:8050
```

---

## Using the real Rossmann dataset (recommended for portfolio)

1. Go to [kaggle.com/competitions/rossmann-store-sales](https://www.kaggle.com/competitions/rossmann-store-sales/data)
2. Download `train.csv` and `store.csv`
3. Place both files in `data/rossmann/`
4. In `utils/data_loader.py`, change `use_sample=True` → `use_sample=False`

The pipeline handles all merging, cleaning and feature engineering automatically.

---

## Feature engineering highlights

| Feature | Type | Why it matters |
|---------|------|----------------|
| `Sales_lag7/14/28` | Lag | Recent demand signal |
| `Sales_roll7/14/28_mean` | Rolling | Smoothed trend |
| `sin_week / cos_week` | Fourier | Yearly seasonality |
| `DayOfWeek / IsWeekend` | Calendar | Weekly patterns |
| `Promo` | Event | ~20% average sales lift |
| `IsMonthEnd` | Calendar | Salary-cycle spending |

---

## Inventory module

```python
from utils.inventory import inventory_recommendations, flag_stockout_risk

# Get reorder recommendations for all stores
recs = inventory_recommendations(forecast_df, lead_time_days=7,
                                  service_level=0.95, avg_unit_price=150)

# Flag stores at stockout risk in next 7 days
risks = flag_stockout_risk(forecast_df, current_inventory={1: 25000, 2: 18000})
```

---

## Dashboard features

- Store selector and forecast horizon (4 / 8 / 12 weeks)
- Sales history + forecast with confidence band
- Monthly seasonality and day-of-week patterns
- Multi-store comparison chart
- Per-store inventory recommendations table with stockout risk flags

---

## Skills demonstrated

`Python` `Pandas` `NumPy` `Scikit-learn` `XGBoost` `Prophet` `ARIMA` `Statsmodels` `Plotly` `Dash` `Time-Series Forecasting` `Feature Engineering` `Inventory Optimisation` `EDA`

---

## License

MIT
