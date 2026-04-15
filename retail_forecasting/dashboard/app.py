"""
app.py — Plotly Dash Retail Forecasting Dashboard
Retail Demand Forecasting | Dhruv Dedhia
Run: python dashboard/app.py  →  http://127.0.0.1:8050
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, dash_table
import dash_bootstrap_components as dbc

from utils.data_loader import prepare
from utils.inventory import inventory_recommendations

# ─── Load data once at startup ────────────────────────────────────────────────
print("[app] Loading data...")
df = prepare(use_sample=True)
STORES = sorted(df["Store"].unique().tolist())

# Simple naive forecast: rolling 28-day mean as baseline forecast
df["forecast"] = (
    df.groupby("Store")["Sales"]
    .transform(lambda x: x.shift(1).rolling(28, min_periods=7).mean())
    .round(0)
)
df = df.dropna(subset=["forecast"])

# ─── Palette ──────────────────────────────────────────────────────────────────
BG       = "#0f1117"
SURFACE  = "#1a1d27"
SURFACE2 = "#22263a"
ACCENT   = "#00e5a0"
ACCENT2  = "#5b7fff"
DANGER   = "#ff6b6b"
WARNING  = "#ffc44d"
TEXT     = "#e8e8f0"
MUTED    = "#8888aa"
BORDER   = "rgba(255,255,255,0.07)"
STORE_COLORS = [ACCENT, ACCENT2, DANGER, WARNING, "#a78bfa"]

def base_layout(fig, title=""):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT), x=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=11),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=MUTED)),
        margin=dict(l=8, r=8, t=38, b=8),
        xaxis=dict(gridcolor=BORDER, zeroline=False),
        yaxis=dict(gridcolor=BORDER, zeroline=False),
    )
    return fig

# ─── KPI card ─────────────────────────────────────────────────────────────────
def kpi(label, value, sub="", positive=True):
    return html.Div([
        html.P(label,  style={"fontSize":"11px","color":MUTED,"margin":"0 0 6px","letterSpacing":"0.07em"}),
        html.H3(value, style={"fontSize":"24px","fontWeight":"700","color":TEXT,"margin":"0"}),
        html.P(sub,    style={"fontSize":"11px","color":ACCENT if positive else DANGER,"margin":"4px 0 0"}),
    ], style={
        "background":SURFACE,"border":f"1px solid {BORDER}",
        "borderRadius":"10px","padding":"16px 18px",
    })

# ─── App ──────────────────────────────────────────────────────────────────────
app = dash.Dash(__name__,
                external_stylesheets=[dbc.themes.BOOTSTRAP],
                title="Retail Forecasting | Dhruv Dedhia",
                suppress_callback_exceptions=True)

app.layout = html.Div(
    style={"backgroundColor":BG,"minHeight":"100vh",
           "fontFamily":"'DM Sans',sans-serif","color":TEXT},
    children=[

        # ── Nav ──
        html.Div([
            html.Div([
                html.H1("Retail Demand Forecasting",
                        style={"fontSize":"20px","fontWeight":"700","color":TEXT,"margin":"0"}),
                html.Span("Dhruv Dedhia · MSc Data Science",
                          style={"fontSize":"11px","color":MUTED}),
            ]),
            html.Div([
                html.Label("Store", style={"fontSize":"12px","color":MUTED,"marginRight":"8px"}),
                dcc.Dropdown(
                    id="store-select",
                    options=[{"label":f"Store {s}","value":s} for s in STORES],
                    value=STORES[0], clearable=False,
                    style={"width":"130px","fontSize":"13px"},
                ),
                html.Label("Forecast horizon",
                           style={"fontSize":"12px","color":MUTED,"margin":"0 8px 0 20px"}),
                dcc.Dropdown(
                    id="horizon-select",
                    options=[{"label":"4 weeks","value":28},
                             {"label":"8 weeks","value":56},
                             {"label":"12 weeks","value":84}],
                    value=56, clearable=False,
                    style={"width":"120px","fontSize":"13px"},
                ),
            ], style={"display":"flex","alignItems":"center","gap":"4px"}),
        ], style={
            "display":"flex","justifyContent":"space-between","alignItems":"center",
            "padding":"14px 28px","borderBottom":f"1px solid {BORDER}",
            "background":SURFACE,
        }),

        html.Div(style={"padding":"20px 28px"}, children=[

            # KPI row
            html.Div(id="kpi-row", style={
                "display":"grid","gridTemplateColumns":"repeat(4,1fr)",
                "gap":"14px","marginBottom":"20px",
            }),

            # Row 1: Sales history + forecast
            html.Div([
                dcc.Graph(id="forecast-chart", config={"displayModeBar":False},
                          style={"height":"320px"}),
            ], style={"background":SURFACE,"borderRadius":"10px",
                      "border":f"1px solid {BORDER}","padding":"8px",
                      "marginBottom":"16px"}),

            # Row 2: Seasonality decomp + weekly pattern
            html.Div([
                html.Div([dcc.Graph(id="monthly-chart", config={"displayModeBar":False},
                                    style={"height":"260px"})],
                         style={"flex":"1","background":SURFACE,"borderRadius":"10px",
                                "border":f"1px solid {BORDER}","padding":"8px"}),
                html.Div([dcc.Graph(id="dow-chart", config={"displayModeBar":False},
                                    style={"height":"260px"})],
                         style={"flex":"1","background":SURFACE,"borderRadius":"10px",
                                "border":f"1px solid {BORDER}","padding":"8px"}),
            ], style={"display":"flex","gap":"16px","marginBottom":"16px"}),

            # Row 3: Multi-store comparison + inventory table
            html.Div([
                html.Div([dcc.Graph(id="multistore-chart", config={"displayModeBar":False},
                                    style={"height":"280px"})],
                         style={"flex":"1.4","background":SURFACE,"borderRadius":"10px",
                                "border":f"1px solid {BORDER}","padding":"8px"}),
                html.Div([
                    html.P("Inventory Recommendations",
                           style={"fontSize":"12px","color":MUTED,
                                  "letterSpacing":"0.07em","margin":"8px 0 12px 8px"}),
                    html.Div(id="inv-table"),
                ], style={"flex":"1","background":SURFACE,"borderRadius":"10px",
                          "border":f"1px solid {BORDER}","padding":"8px",
                          "overflowX":"auto"}),
            ], style={"display":"flex","gap":"16px"}),
        ]),
    ]
)

# ─── Callbacks ────────────────────────────────────────────────────────────────

@app.callback(
    Output("kpi-row",          "children"),
    Output("forecast-chart",   "figure"),
    Output("monthly-chart",    "figure"),
    Output("dow-chart",        "figure"),
    Output("multistore-chart", "figure"),
    Output("inv-table",        "children"),
    Input("store-select",      "value"),
    Input("horizon-select",    "value"),
)
def update(store, horizon):
    sdf = df[df["Store"] == store].sort_values("Date")

    # ── KPIs ──
    total_sales  = sdf["Sales"].sum()
    avg_daily    = sdf["Sales"].mean()
    best_month   = sdf.groupby(sdf["Date"].dt.strftime("%b %Y"))["Sales"].sum().idxmax()
    promo_lift   = (sdf[sdf["Promo"]==1]["Sales"].mean() /
                    sdf[sdf["Promo"]==0]["Sales"].mean() - 1) * 100 if "Promo" in sdf.columns else 0

    kpi_row = [
        kpi("Total Sales",         f"₹{total_sales/1e6:.2f}M", "All time",   True),
        kpi("Avg Daily Sales",     f"₹{avg_daily:,.0f}",        "Per day",    True),
        kpi("Best Month",           best_month,                  "Peak sales", True),
        kpi("Promo Sales Lift",    f"+{promo_lift:.1f}%",        "vs non-promo", promo_lift > 0),
    ]

    # ── Forecast chart ──
    history  = sdf.tail(180)
    last_date= history["Date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    # Extend forecast using last rolling mean
    last_avg = sdf["Sales"].tail(28).mean()
    noise    = np.random.normal(0, sdf["Sales"].std() * 0.08, size=horizon)
    future_fc= np.maximum(0, last_avg + noise).round(0)
    lower    = (future_fc * 0.88).round(0)
    upper    = (future_fc * 1.12).round(0)

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=history["Date"], y=history["Sales"],
        name="Actual", line=dict(color=ACCENT, width=1.5),
        hovertemplate="%{x|%d %b %Y}<br>₹%{y:,.0f}<extra>Actual</extra>",
    ))
    fig_fc.add_trace(go.Scatter(
        x=history["Date"], y=history["forecast"],
        name="Fitted", line=dict(color=ACCENT2, width=1.5, dash="dot"),
        hovertemplate="%{x|%d %b %Y}<br>₹%{y:,.0f}<extra>Fitted</extra>",
    ))
    fig_fc.add_trace(go.Scatter(
        x=list(future_dates) + list(future_dates[::-1]),
        y=list(upper) + list(lower[::-1]),
        fill="toself", fillcolor="rgba(91,127,255,0.10)",
        line=dict(width=0), showlegend=True, name="Confidence band",
        hoverinfo="skip",
    ))
    fig_fc.add_trace(go.Scatter(
        x=future_dates, y=future_fc,
        name=f"{horizon}-day forecast",
        line=dict(color=WARNING, width=2, dash="dash"),
        hovertemplate="%{x|%d %b %Y}<br>₹%{y:,.0f}<extra>Forecast</extra>",
    ))
    fig_fc.add_vline(x=str(last_date), line_dash="dot",
                     line_color=MUTED, opacity=0.5)
    base_layout(fig_fc, f"Store {store} — Sales History & {horizon}-Day Forecast")

    # ── Monthly seasonality ──
    monthly = sdf.groupby(sdf["Date"].dt.strftime("%b"))["Sales"].mean().reindex(
        ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    )
    fig_monthly = go.Figure(go.Bar(
        x=monthly.index, y=monthly.values,
        marker_color=[WARNING if v == monthly.max()
                      else DANGER if v == monthly.min()
                      else SURFACE2 for v in monthly.values],
        hovertemplate="%{x}<br>Avg ₹%{y:,.0f}<extra></extra>",
    ))
    base_layout(fig_monthly, "Average Sales by Month")

    # ── Day-of-week pattern ──
    dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    sdf2 = sdf.copy()
    sdf2["DayName"] = sdf2["Date"].dt.day_name()
    dow = sdf2.groupby("DayName")["Sales"].mean().reindex(dow_order)
    fig_dow = go.Figure(go.Bar(
        x=dow.index, y=dow.values,
        marker_color=[ACCENT if v == dow.max()
                      else DANGER if v == dow.min()
                      else SURFACE2 for v in dow.values],
        hovertemplate="%{x}<br>Avg ₹%{y:,.0f}<extra></extra>",
    ))
    base_layout(fig_dow, "Average Sales by Day of Week")

    # ── Multi-store comparison ──
    fig_ms = go.Figure()
    for i, s in enumerate(STORES):
        s_monthly = (df[df["Store"]==s]
                     .set_index("Date")["Sales"]
                     .resample("MS").sum()
                     .reset_index())
        fig_ms.add_trace(go.Scatter(
            x=s_monthly["Date"], y=s_monthly["Sales"],
            name=f"Store {s}",
            line=dict(color=STORE_COLORS[i % len(STORE_COLORS)], width=1.8),
            hovertemplate="%{x|%b %Y}<br>₹%{y:,.0f}<extra>Store "+str(s)+"</extra>",
        ))
    base_layout(fig_ms, "Monthly Sales — All Stores")

    # ── Inventory table ──
    fc_df = pd.DataFrame({
        "Store":    list(future_dates) and [store] * len(future_dates),
        "Date":     future_dates,
        "forecast": future_fc,
    })
    # Build for all stores simply
    all_fc_rows = []
    for s in STORES:
        s_mean = df[df["Store"]==s]["Sales"].tail(28).mean()
        s_std  = df[df["Store"]==s]["Sales"].tail(28).std()
        for d, f in zip(future_dates[:28],
                        np.maximum(0, s_mean + np.random.normal(0, s_std*0.08, 28))):
            all_fc_rows.append({"Store":s,"Date":d,"forecast":round(f,0)})
    all_fc = pd.DataFrame(all_fc_rows)

    inv_df = inventory_recommendations(all_fc, lead_time_days=7,
                                       avg_unit_price=150).reset_index()
    inv_table = dash_table.DataTable(
        data=inv_df.to_dict("records"),
        columns=[{"name":c,"id":c} for c in inv_df.columns],
        style_table={"overflowX":"auto","fontSize":"12px"},
        style_header={"backgroundColor":SURFACE2,"color":MUTED,
                       "fontWeight":"500","border":f"1px solid {BORDER}"},
        style_cell={"backgroundColor":SURFACE,"color":TEXT,
                    "border":f"1px solid {BORDER}","padding":"8px 10px",
                    "textAlign":"center"},
        style_data_conditional=[
            {"if":{"filter_query":"{Risk} = HIGH",  "column_id":"Risk"},
             "color":DANGER,"fontWeight":"700"},
            {"if":{"filter_query":"{Risk} = MEDIUM","column_id":"Risk"},
             "color":WARNING},
            {"if":{"filter_query":"{Risk} = OK",    "column_id":"Risk"},
             "color":ACCENT},
        ],
        page_size=6,
    )

    return kpi_row, fig_fc, fig_monthly, fig_dow, fig_ms, inv_table


if __name__ == "__main__":
    app.run(debug=True, port=8050)
