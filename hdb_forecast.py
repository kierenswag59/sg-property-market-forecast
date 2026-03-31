"""
HDB Resale Price Forecasting Tool
Forecasts Singapore HDB resale prices by town and flat type using Facebook Prophet.
Covers historical data from 1990 to 2026 and forecasts 50 years ahead to 2076.
"""

import os
import sys
import warnings
import glob
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

# Ordered list of flat types — order controls legend and table row order
TARGET_FLAT_TYPES = ["2 ROOM", "3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE"]

# Per-flat-type colors chosen for legibility on dark background
FLAT_TYPE_COLORS = {
    "2 ROOM":    "#00BFFF",   # deep sky blue
    "3 ROOM":    "#32CD32",   # lime green
    "4 ROOM":    "#FFD700",   # gold
    "5 ROOM":    "#FF6347",   # tomato red
    "EXECUTIVE": "#DA70D6",   # orchid purple
}

# Milestone years shown in the forecast table
FORECAST_YEARS = [2026, 2027, 2028, 2030, 2035, 2040, 2050, 2060, 2076]

# Minimum historical data points required to attempt a forecast
MIN_DATA_POINTS = 6


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING & COMBINING
# ─────────────────────────────────────────────────────────────────────────────

def load_and_combine_csvs(folder="."):
    """
    Discover all CSV files in the script's directory, load each into a
    DataFrame and concatenate into one unified DataFrame.
    Column names are lowercased and whitespace-stripped on load so that
    minor naming differences between files are normalised before concat.
    """
    csv_files = glob.glob(os.path.join(folder, "*.csv"))
    if not csv_files:
        sys.exit("No CSV files found in the script directory. Exiting.")

    print(f"\nFound {len(csv_files)} CSV file(s):")
    frames = []
    for f in sorted(csv_files):
        print(f"  Loading: {os.path.basename(f)}")
        df = pd.read_csv(f, dtype=str)          # read everything as str first
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    print(f"\nTotal rows before cleaning: {len(combined):,}")
    return combined


def clean_data(df):
    """
    Normalise the combined DataFrame:
      - Parse 'month' (YYYY-MM) → datetime
      - Cast resale_price and floor_area_sqm to float
      - Normalise flat_type labels  ("4-ROOM" → "4 ROOM")
      - Normalise town names to uppercase
      - Drop rows with nulls in critical columns or zero/negative prices
      - Remove exact duplicate rows
    """
    # ── Parse month column ────────────────────────────────────────────────────
    df["month"] = pd.to_datetime(df["month"], format="%Y-%m", errors="coerce")
    df = df.dropna(subset=["month"])

    # ── Numeric coercions ─────────────────────────────────────────────────────
    df["resale_price"]   = pd.to_numeric(df["resale_price"],   errors="coerce")
    df["floor_area_sqm"] = pd.to_numeric(df["floor_area_sqm"], errors="coerce")

    # ── Normalise flat_type: strip, upper, collapse dashes and extra spaces ───
    df["flat_type"] = (
        df["flat_type"]
        .str.strip()
        .str.upper()
        .str.replace("-", " ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
    )

    # ── Normalise town names ──────────────────────────────────────────────────
    df["town"] = df["town"].str.strip().str.upper()

    # ── Drop rows missing critical values or with invalid prices ─────────────
    before = len(df)
    df = df.dropna(subset=["month", "town", "flat_type", "resale_price"])
    df = df[df["resale_price"] > 0]
    df = df.drop_duplicates()
    print(f"Rows after cleaning: {len(df):,}  (dropped {before - len(df):,})")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 2. USER INPUT — TOWN & FLAT TYPE SELECTION
# ─────────────────────────────────────────────────────────────────────────────

def select_town(df):
    """
    Print a numbered list of all unique towns and prompt the user to select one.
    Loops until a valid integer is entered.
    """
    towns = sorted(df["town"].unique())
    print("\n" + "═" * 55)
    print("  Available Towns")
    print("═" * 55)
    for i, t in enumerate(towns, 1):
        print(f"  {i:>3}. {t}")
    print("═" * 55)

    while True:
        try:
            idx = int(input("\nEnter town number: ").strip()) - 1
            if 0 <= idx < len(towns):
                print(f"\n  ✓  Town selected: {towns[idx]}\n")
                return towns[idx]
            print(f"  Please enter a number between 1 and {len(towns)}.")
        except ValueError:
            print("  Invalid input — please enter a number.")


def select_flat_type(df, town):
    """
    After a town is chosen, print the flat types available in that town
    (with transaction counts) and prompt the user to pick one.
    Only types in TARGET_FLAT_TYPES that have data in this town are shown.
    """
    town_df = df[df["town"] == town]
    available = [
        (ft, len(town_df[town_df["flat_type"] == ft]))
        for ft in TARGET_FLAT_TYPES
        if ft in town_df["flat_type"].values
    ]

    if not available:
        sys.exit(f"No recognised flat types found for {town}.")

    print("═" * 50)
    print(f"  Flat Types  —  {town}")
    print("═" * 50)
    for i, (ft, count) in enumerate(available, 1):
        print(f"  {i:>3}. {ft:<12}  {count:>8,} transactions")
    print("═" * 50)

    while True:
        try:
            idx = int(input("\nEnter flat type number: ").strip()) - 1
            if 0 <= idx < len(available):
                selected = available[idx][0]
                print(f"\n  ✓  Flat type selected: {selected}\n")
                return selected
            print(f"  Please enter a number between 1 and {len(available)}.")
        except ValueError:
            print("  Invalid input — please enter a number.")


# ─────────────────────────────────────────────────────────────────────────────
# 3. AGGREGATION — MONTHLY MEDIAN PRICE FOR SELECTED TOWN + FLAT TYPE
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_series(df, town, flat_type):
    """
    Filter to the selected town and flat type, then compute monthly median
    resale price.  Returns a DataFrame with columns (ds, y) ready for Prophet.
    """
    subset = df[(df["town"] == town) & (df["flat_type"] == flat_type)].copy()
    if subset.empty:
        return None

    monthly = (
        subset.groupby("month")["resale_price"]
        .median()
        .reset_index()
        .rename(columns={"month": "ds", "resale_price": "y"})
        .sort_values("ds")
        .reset_index(drop=True)
    )
    return monthly


# ─────────────────────────────────────────────────────────────────────────────
# 4. REGRESSION — OLS TREND LINE WITH PREDICTION INTERVAL AND R²
# ─────────────────────────────────────────────────────────────────────────────

def fit_ols_regression(ts_df):
    """
    Fit a linear OLS regression of price ~ time on historical data.
    Returns a dict containing:
      model   — fitted LinearRegression
      r2      — coefficient of determination on training data
      t0      — date origin used for the time feature (ts_df start)
      s       — residual standard deviation
      x_mean  — mean of training time values
      Sxx     — sum of squared deviations of training time values
      n       — number of training points
    These are all needed to compute proper prediction intervals later.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    ts = ts_df.copy()
    t0 = ts["ds"].min()
    ts["t"] = (ts["ds"] - t0).dt.days / 365.25   # years since first observation

    X = ts["t"].values.reshape(-1, 1)
    y = ts["y"].values
    n = len(y)

    lr = LinearRegression()
    lr.fit(X, y)

    y_pred = lr.predict(X).ravel()
    r2 = r2_score(y, y_pred)

    residuals = y - y_pred
    s = np.sqrt(np.sum(residuals ** 2) / max(n - 2, 1))   # unbiased std
    x_mean = ts["t"].mean()
    Sxx = np.sum((ts["t"].values - x_mean) ** 2)

    return {"model": lr, "r2": r2, "t0": t0,
            "s": s, "x_mean": x_mean, "Sxx": Sxx, "n": n}


def regression_for_dates(reg, dates):
    """
    Given the regression dict from fit_ols_regression and a Series/Index of
    Timestamps, return (yhat, upper_95, lower_95) using the proper OLS
    prediction interval formula:
        PI = yhat ± 1.96 · s · sqrt(1 + 1/n + (t − t̄)² / Sxx)
    The prediction interval naturally widens for extrapolated future dates.
    """
    t_vals = (pd.Series(dates) - reg["t0"]).dt.days / 365.25
    yhat   = reg["model"].predict(t_vals.values.reshape(-1, 1)).ravel()

    scale  = np.sqrt(1 + 1 / reg["n"] + (t_vals.values - reg["x_mean"]) ** 2 / reg["Sxx"])
    margin = 1.96 * reg["s"] * scale

    return yhat, yhat + margin, yhat - margin


# ─────────────────────────────────────────────────────────────────────────────
# 5. FORECASTING — PROPHET WITH RECENCY WEIGHTING & LOGISTIC GROWTH CAP
# ─────────────────────────────────────────────────────────────────────────────

def build_recency_weights(dates, cutoff_year=2015, high_weight=3.0):
    """
    Observations from cutoff_year onwards receive high_weight; earlier
    observations receive weight 1.0.  Passed to Prophet as sample_weight
    so that the recent price regime dominates the fit.
    """
    return np.where(dates.dt.year >= cutoff_year, high_weight, 1.0)


def forecast_with_prophet(ts_df, forecast_years=50):
    """
    Train Facebook Prophet on monthly median price data and forecast forward.
    Uses logistic growth with a 4× price cap (prevents unbounded growth) and
    a 0.3× floor (prevents collapse).  Recency weighting emphasises 2015+.
    Returns (forecast_df, model) or None if data is insufficient.
    """
    from prophet import Prophet

    if len(ts_df) < MIN_DATA_POINTS:
        return None

    latest_price = ts_df["y"].iloc[-1]

    ts_prophet = ts_df.copy()
    ts_prophet["sample_weight"] = build_recency_weights(ts_df["ds"])

    # Linear growth — no cap or floor needed, no sigmoid flattening
    model = Prophet(
        growth="linear",
        changepoint_prior_scale=0.15,     # moderate trend flexibility
        seasonality_mode="multiplicative",
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        interval_width=0.95,              # 95% confidence interval
        mcmc_samples=0,                   # MAP estimation for speed
    )
    model.add_seasonality(name="annual_sg", period=365.25, fourier_order=5)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(ts_prophet, sample_weight=ts_prophet["sample_weight"])

    future   = model.make_future_dataframe(periods=forecast_years * 12, freq="MS")
    forecast = model.predict(future)

    # Only clip at zero — prices cannot go negative
    forecast["yhat"]       = forecast["yhat"].clip(lower=0)
    forecast["yhat_lower"] = forecast["yhat_lower"].clip(lower=0)

    return forecast, model


def forecast_with_fallback(ts_df, forecast_years=50):
    """
    Fallback: log-linear regression with widening 95% prediction interval.
    Used when Prophet is unavailable or raises an exception.
    Returns (forecast_df, model) or None if data is insufficient.
    """
    from sklearn.linear_model import LinearRegression

    if len(ts_df) < MIN_DATA_POINTS:
        return None

    ts = ts_df.copy()
    ts["t"]     = (ts["ds"] - ts["ds"].min()).dt.days / 365.25
    ts["log_y"] = np.log(ts["y"])

    weights = build_recency_weights(ts["ds"])
    lr = LinearRegression()
    lr.fit(ts[["t"]], ts["log_y"], sample_weight=weights)

    last_date    = ts["ds"].max()
    future_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1),
        periods=forecast_years * 12,
        freq="MS",
    )
    all_dates = pd.concat([ts["ds"], pd.Series(future_dates)], ignore_index=True)
    t_all     = (all_dates - ts["ds"].min()).dt.days / 365.25

    log_pred     = lr.predict(t_all.values.reshape(-1, 1))
    residual_std = np.std(ts["log_y"] - lr.predict(ts[["t"]]))
    time_scale   = np.linspace(1, 3, len(all_dates))    # CI widens over time

    forecast = pd.DataFrame({
        "ds":         all_dates,
        "yhat":       np.exp(log_pred).clip(min=0),
        "yhat_upper": np.exp(log_pred + 1.96 * residual_std * time_scale).clip(min=0),
        "yhat_lower": np.exp(log_pred - 1.96 * residual_std * time_scale).clip(min=0),
    })
    return forecast, lr


def run_forecast(ts_df, flat_type, forecast_years=50):
    """
    Try Prophet; if it fails or isn't installed, try the log-linear fallback.
    Returns a result dict or None if both methods fail / data is insufficient.
    """
    if len(ts_df) < MIN_DATA_POINTS:
        print(f"  [SKIP] {flat_type}: only {len(ts_df)} data points (need ≥{MIN_DATA_POINTS})")
        return None

    print(f"  Forecasting {flat_type} ...", end=" ", flush=True)

    # ── Try Prophet ───────────────────────────────────────────────────────────
    try:
        out = forecast_with_prophet(ts_df, forecast_years)
        if out:
            forecast, _ = out
            print("✓ Prophet")
            return {"ts": ts_df, "forecast": forecast, "method": "Prophet"}
    except Exception as e:
        print(f"\n    Prophet failed ({e}), trying fallback ...", end=" ")

    # ── Try log-linear fallback ───────────────────────────────────────────────
    try:
        out = forecast_with_fallback(ts_df, forecast_years)
        if out:
            forecast, _ = out
            print("✓ LinearReg (fallback)")
            return {"ts": ts_df, "forecast": forecast, "method": "LinearReg"}
    except Exception as e2:
        print(f"\n    Fallback also failed: {e2}")

    return None


# ─────────────────────────────────────────────────────────────────────────────
# 6. OUTPUT — CHART
# ─────────────────────────────────────────────────────────────────────────────

def plot_forecast(result, town, flat_type, reg, save_path):
    """
    Produce a single professional dark-theme chart for one town + flat type:
      • Historical data — solid colored line with circle markers
      • Prophet forecast — dashed colored line
      • Prophet 95% CI — light shaded band
      • OLS regression trend — thin orange dashed line spanning full x-axis
      • OLS 95% prediction interval — very subtle orange band
      • R² annotation box — top-left corner (matching the reference style)
      • Vertical dotted line at 2026 marking forecast start
    """
    # ── Dark theme palette ────────────────────────────────────────────────────
    BG_DARK  = "#0D1117"
    PANEL_BG = "#161B22"
    GRID_COL = "#21262D"
    TEXT_COL = "#E6EDF3"
    ACCENT   = "#58A6FF"
    REG_COL  = "#FF8C00"    # orange for regression line

    color  = FLAT_TYPE_COLORS.get(flat_type, "#00BFFF")
    ts     = result["ts"]
    fc     = result["forecast"]
    method = result["method"]

    fig, ax = plt.subplots(figsize=(18, 9))
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(PANEL_BG)

    # ── OLS regression line & PI band — drawn first so it sits underneath ─────
    all_dates                      = pd.date_range("1990-01-01", "2076-12-31", freq="MS")
    reg_yhat, reg_upper, reg_lower = regression_for_dates(reg, all_dates)

    ax.fill_between(all_dates, reg_lower, reg_upper,
                    color=REG_COL, alpha=0.07, zorder=1)
    ax.plot(all_dates, reg_yhat,
            color=REG_COL, linewidth=1.1, linestyle="--", alpha=0.75, zorder=2)

    # ── Historical data — solid line with markers ─────────────────────────────
    ax.plot(ts["ds"], ts["y"],
            color=color, linewidth=2.0, marker="o", markersize=2.5,
            alpha=0.95, zorder=4)

    # ── Prophet forecast — dashed line from last historical point onward ──────
    fc_future = fc[fc["ds"] > ts["ds"].max()]
    ax.plot(fc_future["ds"], fc_future["yhat"],
            color=color, linewidth=2.0, linestyle="--", alpha=0.95, zorder=4)

    # ── Prophet 95% CI band ───────────────────────────────────────────────────
    ax.fill_between(fc_future["ds"],
                    fc_future["yhat_lower"], fc_future["yhat_upper"],
                    color=color, alpha=0.10, zorder=3)

    # ── Vertical line at forecast start ──────────────────────────────────────
    forecast_start = pd.Timestamp("2026-01-01")
    ax.axvline(forecast_start, color=ACCENT, linewidth=1.2,
               linestyle=":", alpha=0.9, zorder=5)

    # ── Axes limits & formatting ──────────────────────────────────────────────
    ax.set_xlim(pd.Timestamp("1990-01-01"), pd.Timestamp("2076-12-31"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"S${x:,.0f}"))
    ax.tick_params(axis="both", colors=TEXT_COL, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COL)

    # ── Grid ──────────────────────────────────────────────────────────────────
    ax.grid(which="major", color=GRID_COL, linewidth=0.6, alpha=0.7)
    ax.grid(which="minor", color=GRID_COL, linewidth=0.3, alpha=0.4)
    ax.minorticks_on()

    # ── Title & axis labels ───────────────────────────────────────────────────
    ax.set_title(f"{town}  —  {flat_type}  ·  HDB Resale Price Forecast",
                 color=TEXT_COL, fontsize=15, fontweight="bold", pad=14)
    ax.set_xlabel("Year", color=TEXT_COL, fontsize=10, labelpad=8)
    ax.set_ylabel("Median Resale Price (SGD)", color=TEXT_COL,
                  fontsize=10, labelpad=10)

    # ── R² box — top-left inside axes (matches reference image style) ─────────
    ax.text(0.012, 0.97,
            f"R² = {reg['r2']:.3f}",
            transform=ax.transAxes,
            color=TEXT_COL, fontsize=10, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.45", facecolor=PANEL_BG,
                      edgecolor=GRID_COL, alpha=0.90))

    # ── "Forecast →" label beside the vertical line ───────────────────────────
    ylim = ax.get_ylim()
    ax.text(forecast_start + pd.DateOffset(months=4),
            ylim[1] - (ylim[1] - ylim[0]) * 0.03,
            "Forecast →",
            color=ACCENT, fontsize=9, va="top", alpha=0.85)

    # ── Legend ────────────────────────────────────────────────────────────────
    suffix = f" ({method})" if method != "Prophet" else ""
    legend_items = [
        Line2D([0], [0], color=color,   lw=2.0, linestyle="-",  marker="o",
               markersize=4, label="Historical (monthly median)"),
        Line2D([0], [0], color=color,   lw=2.0, linestyle="--",
               label=f"Forecast{suffix}"),
        matplotlib.patches.Patch(facecolor=color, alpha=0.30,
                                 label="95% confidence band"),
        Line2D([0], [0], color=REG_COL, lw=1.1, linestyle="--", alpha=0.85,
               label=f"OLS trend  (R²={reg['r2']:.3f})"),
        matplotlib.patches.Patch(facecolor=REG_COL, alpha=0.20,
                                 label="OLS 95% prediction interval"),
        Line2D([0], [0], color=ACCENT,  lw=1.2, linestyle=":",
               label="Forecast start (2026)"),
    ]
    ax.legend(handles=legend_items,
              loc="upper left", bbox_to_anchor=(0.0, 0.88),
              frameon=True, framealpha=0.25, facecolor=PANEL_BG,
              edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=9)

    # ── Caption ───────────────────────────────────────────────────────────────
    fig.text(0.12, 0.01,
             "Source: HDB Resale Data 1990–2026  |  Forecast: Facebook Prophet  |  "
             "OLS trend + 95% PI shown  |  Recency-weighted (2015+)",
             color="#8B949E", fontsize=7.5, ha="left")

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    print(f"\n  Chart saved → {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 7. OUTPUT — FORECAST TABLE
# ─────────────────────────────────────────────────────────────────────────────

def extract_yearly_forecast(forecast_df, years):
    """
    Extract the January predicted price for each milestone year from the
    Prophet (or fallback) forecast DataFrame.
    """
    fc = forecast_df.copy()
    fc = fc[fc["ds"].dt.month == 1]
    fc["year"] = fc["ds"].dt.year
    fc = fc[fc["year"].isin(years)]
    return fc.set_index("year")["yhat"].to_dict()


def compute_cagr(start_price, end_price, years):
    """Compound Annual Growth Rate (%) between two price points."""
    if start_price <= 0 or years <= 0:
        return float("nan")
    return ((end_price / start_price) ** (1 / years) - 1) * 100


def print_forecast_table(result, town, flat_type):
    """
    Print a clean table of forecasted median prices at milestone years plus
    the CAGR from 2026 to each future year.
    """
    col_w    = 14
    W        = 16 + col_w * len(FORECAST_YEARS)
    prices   = extract_yearly_forecast(result["forecast"], FORECAST_YEARS)

    print("\n" + "═" * W)
    print(f"  FORECAST TABLE — {town}  ·  {flat_type}")
    print("═" * W)
    print(f"  {'Year':<14}" + "".join(f"{y:>{col_w}}" for y in FORECAST_YEARS))
    print("  " + "─" * (14 + col_w * len(FORECAST_YEARS)))

    # ── Price row ─────────────────────────────────────────────────────────────
    row = f"  {'Med. Price':<14}"
    for y in FORECAST_YEARS:
        val = prices.get(y, float("nan"))
        row += f"  S${val:>8,.0f}"
    print(row)

    # ── CAGR row ──────────────────────────────────────────────────────────────
    print("  " + "─" * (14 + col_w * len(FORECAST_YEARS)))
    base = prices.get(2026)
    row  = f"  {'CAGR (2026→)':<14}"
    for y in FORECAST_YEARS:
        end_p = prices.get(y)
        if base and end_p and y > 2026:
            row += f"  {compute_cagr(base, end_p, y - 2026):>+9.2f}%"
        else:
            row += f"  {'—':>10}"
    print(row)

    print("═" * W)
    print("  Note: Prices are median forecasts. CI bands visible in chart.\n")


# ─────────────────────────────────────────────────────────────────────────────
# 8. UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def write_requirements(script_dir):
    """Write requirements.txt next to the script and print it to stdout."""
    reqs = [
        "pandas>=2.0",
        "numpy>=1.24",
        "prophet>=1.1",
        "matplotlib>=3.7",
        "scikit-learn>=1.3",
        "holidays>=0.37",
    ]
    req_path = os.path.join(script_dir, "requirements.txt")
    with open(req_path, "w") as f:
        f.write("\n".join(reqs) + "\n")

    print("\n" + "─" * 40)
    print("requirements.txt")
    print("─" * 40)
    for r in reqs:
        print(r)
    print("─" * 40)
    print(f"  Written → {req_path}\n")


# ─────────────────────────────────────────────────────────────────────────────
# 9.  ENTRY POINT — PROPERTY TYPE SELECTION
# ─────────────────────────────────────────────────────────────────────────────

def select_property_type():
    """
    Ask the user what kind of property they want to forecast.
    Returns 1 (HDB), 2 (Private), or 3 (Landed).
    """
    print("\n" + "═" * 55)
    print("  SINGAPORE PROPERTY PRICE FORECASTING TOOL")
    print("═" * 55)
    print("  What type of property are you forecasting?")
    print("  1. HDB")
    print("  2. Private Property  (condo / apartment)")
    print("  3. Landed Property")
    print("═" * 55)
    while True:
        try:
            choice = int(input("\nEnter selection (1–3): ").strip())
            if choice in (1, 2, 3):
                labels = {1: "HDB", 2: "Private Property", 3: "Landed Property"}
                print(f"\n  ✓  Selected: {labels[choice]}\n")
                return choice
            print("  Please enter 1, 2, or 3.")
        except ValueError:
            print("  Invalid input — please enter a number.")


# ─────────────────────────────────────────────────────────────────────────────
# 10. HDB LEASE DECAY  — extensions on top of the existing HDB flow
# ─────────────────────────────────────────────────────────────────────────────

def ask_lease_remaining():
    """
    Ask the user how many years of lease remain on their HDB flat.
    Warns immediately if the flat is in the HIGH DEPRECIATION RISK zone.
    Returns an integer 1–99.
    """
    print("─" * 50)
    while True:
        try:
            yrs = int(input("  How many years of lease are remaining? (1–99): ").strip())
            if 1 <= yrs <= 99:
                if yrs < 30:
                    print(f"\n  ⚠  WARNING: {yrs} years remaining — HIGH DEPRECIATION RISK")
                    print("     CPF and bank financing restrictions apply below 30 years.")
                return yrs
            print("  Please enter a value between 1 and 99.")
        except ValueError:
            print("  Invalid input — please enter a number.")


def lease_decay_factor(years_remaining, original_term=99):
    """
    Singapore Bala-style lease decay fraction.
    Returns a multiplier in [0.0, 1.0] that reaches EXACTLY 0 at lease expiry.
    The curve is concave — gentle early, accelerating steeply at the end:

      >= 60% of original term  → gentle: 1.0 at full term → 0.88 at 60%
      30%–60% of original term → moderate: 0.88 at 60% → 0.35 at 30%
      < 30% of original term   → steep power curve: 0.35 at 30% → 0.0 at 0 yr

    The combination of market growth (CAGR) applied on top of this factor
    produces an inverted-U shape — price rises while growth dominates, then
    turns and falls toward 0 as decay accelerates.
    """
    if years_remaining <= 0:
        return 0.0
    if years_remaining >= original_term:
        return 1.0

    frac = years_remaining / original_term   # fraction of lease remaining

    if frac >= 0.60:
        # Gentle decline: 1.0 at full term → 0.88 at 60% remaining
        return 0.88 + 0.12 * (frac - 0.60) / 0.40
    elif frac >= 0.30:
        # Moderate decline: 0.88 at 60% → 0.35 at 30%
        return 0.35 + 0.53 * (frac - 0.30) / 0.30
    else:
        # Steep power-curve decline to exactly 0 at expiry
        return 0.35 * (frac / 0.30) ** 1.5


def apply_lease_decay_to_table(prices_dict, lease_remaining, base_year=2026, original_term=99):
    """
    Return a dict of lease-adjusted prices for each year in prices_dict.
    The remaining lease shrinks by 1 year per forecast year.

    Normalises by the decay factor at base_year so the adjusted price starts
    at the same level as the base price — showing only the ADDITIONAL decay
    vs today, not the discount already baked into the current market price.

    This normalisation creates the inverted-U shape: market growth pushes
    price up first, then accelerating lease decay pulls it down toward 0.
    """
    # Factor at the reference year — used to normalise so we start at current price
    norm = lease_decay_factor(lease_remaining, original_term)
    if norm <= 0:
        norm = 1.0   # guard against divide-by-zero on already-expired lease

    adjusted = {}
    for yr, price in prices_dict.items():
        remaining = lease_remaining - max(0, yr - base_year)
        adjusted[yr] = price * (lease_decay_factor(remaining, original_term) / norm)
    return adjusted


def print_hdb_forecast_table_with_lease(result, town, flat_type, lease_remaining):
    """
    Extended HDB forecast table (30-year cap) with:
      • Base Price row  — Prophet forecast with no additional decay
      • Lease-Adj. row  — price adjusted for accelerating lease decay,
                          normalised so 2026 = base (inverted-U visible)
      • Lease Left row  — remaining years at each milestone, with ⚠ below 30
      • CAGR row        — based on lease-adjusted price
      • HIGH DEPRECIATION RISK flag where relevant
    """
    col_w  = 14
    W      = 16 + col_w * len(LEASE_FORECAST_YEARS)
    prices = extract_yearly_forecast(result["forecast"], LEASE_FORECAST_YEARS)
    adj    = apply_lease_decay_to_table(
        prices, lease_remaining, base_year=2026, original_term=99
    )

    print("\n" + "═" * W)
    print(f"  FORECAST TABLE — {town}  ·  {flat_type}")
    print(f"  Lease remaining at 2026: {lease_remaining} years  "
          f"(expires ~{2026 + lease_remaining})")
    if lease_remaining < 30:
        print("  ⚠  HIGH DEPRECIATION RISK — lease already below 30 years")
    print("═" * W)

    # Year header
    print(f"  {'Year':<14}" + "".join(f"{y:>{col_w}}" for y in LEASE_FORECAST_YEARS))
    print("  " + "─" * (14 + col_w * len(LEASE_FORECAST_YEARS)))

    # Base forecast price row
    row = f"  {'Base Price':<14}"
    for y in LEASE_FORECAST_YEARS:
        val = prices.get(y, float("nan"))
        row += f"  S${val:>8,.0f}"
    print(row)

    # Lease-adjusted price row
    row = f"  {'Lease-Adj.':<14}"
    for y in LEASE_FORECAST_YEARS:
        val = adj.get(y, float("nan"))
        row += f"  S${val:>8,.0f}"
    print(row)

    # Lease years remaining row
    row = f"  {'Lease Left':<14}"
    for y in LEASE_FORECAST_YEARS:
        remaining = max(0, lease_remaining - max(0, y - 2026))
        flag = "⚠" if remaining < 30 else " "
        row += f"  {remaining:>8}yr {flag}"
    print(row)

    print("  " + "─" * (14 + col_w * len(LEASE_FORECAST_YEARS)))

    # CAGR based on lease-adjusted prices
    base_adj = adj.get(2026)
    row      = f"  {'CAGR (2026→)':<14}"
    for y in LEASE_FORECAST_YEARS:
        end_p = adj.get(y)
        if base_adj and end_p and y > 2026:
            row += f"  {compute_cagr(base_adj, end_p, y - 2026):>+9.2f}%"
        else:
            row += f"  {'—':>10}"
    print(row)

    print("═" * W)
    print("  Lease-Adj. normalised from current price — shows up-then-down curve.")
    print("  Value reaches S$0 when lease expires.")
    print("  ⚠ = lease < 30 years — CPF & bank financing restrictions apply.\n")


def plot_hdb_with_lease(result, town, flat_type, reg, lease_remaining, save_path):
    """
    Extended Bloomberg chart for HDB including lease decay.
    Adds on top of all existing chart elements:
      • Dash-dot red line  — lease-adjusted forecast price
      • Dotted orange/red vertical markers when lease crosses 40yr and 30yr
    """
    BG_DARK   = "#0D1117"
    PANEL_BG  = "#161B22"
    GRID_COL  = "#21262D"
    TEXT_COL  = "#E6EDF3"
    ACCENT    = "#58A6FF"
    REG_COL   = "#FF8C00"
    LEASE_COL = "#FF4444"   # red for lease-adjusted line

    color  = FLAT_TYPE_COLORS.get(flat_type, "#00BFFF")
    ts     = result["ts"]
    fc     = result["forecast"]
    method = result["method"]

    fig, ax = plt.subplots(figsize=(18, 9))
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(PANEL_BG)

    # OLS regression line & PI band — capped at 2056 (30-year horizon)
    all_dates                      = pd.date_range("1990-01-01", "2056-12-31", freq="MS")
    reg_yhat, reg_upper, reg_lower = regression_for_dates(reg, all_dates)
    ax.fill_between(all_dates, reg_lower, reg_upper,
                    color=REG_COL, alpha=0.07, zorder=1)
    ax.plot(all_dates, reg_yhat,
            color=REG_COL, linewidth=1.1, linestyle="--", alpha=0.75, zorder=2)

    # Historical data
    ax.plot(ts["ds"], ts["y"],
            color=color, linewidth=2.0, marker="o", markersize=2.5,
            alpha=0.95, zorder=4)

    # Base Prophet forecast + CI — clip to 30-year window (2056)
    cutoff   = pd.Timestamp("2056-12-31")
    fc_future = fc[(fc["ds"] > ts["ds"].max()) & (fc["ds"] <= cutoff)]
    ax.plot(fc_future["ds"], fc_future["yhat"],
            color=color, linewidth=2.0, linestyle="--", alpha=0.95, zorder=4)
    ax.fill_between(fc_future["ds"],
                    fc_future["yhat_lower"], fc_future["yhat_upper"],
                    color=color, alpha=0.10, zorder=3)

    # Lease-adjusted forecast line — normalised so 2026 = base price,
    # producing an inverted-U: rises with market then falls toward 0 at expiry.
    norm = lease_decay_factor(lease_remaining, 99)
    if norm <= 0:
        norm = 1.0
    fc_lease = fc_future.copy()
    fc_lease["lease_adj"] = fc_lease.apply(
        lambda row: row["yhat"] * (
            lease_decay_factor(
                max(0, lease_remaining - max(0, row["ds"].year - 2026)), 99
            ) / norm
        ), axis=1
    )
    ax.plot(fc_lease["ds"], fc_lease["lease_adj"],
            color=LEASE_COL, linewidth=1.8, linestyle="-.", alpha=0.90, zorder=5)

    # Vertical markers at 40yr and 30yr crossing (only if within 30yr window)
    for threshold, cross_col, label_text in [
        (40, "#FF8C00", "Lease 40yr"),
        (30, "#FF2222", "Lease 30yr ⚠"),
    ]:
        yrs_until = lease_remaining - threshold
        if 0 < yrs_until <= 30:
            cross_date = pd.Timestamp(f"{2026 + yrs_until}-01-01")
            ax.axvline(cross_date, color=cross_col, linewidth=0.9,
                       linestyle=":", alpha=0.70, zorder=6)
            ylim = ax.get_ylim()
            ax.text(cross_date + pd.DateOffset(months=2),
                    ylim[0] + (ylim[1] - ylim[0]) * 0.04,
                    label_text, color=cross_col, fontsize=7.5,
                    va="bottom", alpha=0.85)

    # Forecast start line
    forecast_start = pd.Timestamp("2026-01-01")
    ax.axvline(forecast_start, color=ACCENT, linewidth=1.2,
               linestyle=":", alpha=0.9, zorder=5)

    # Axes — hard cap at 2056 (30 years from 2026)
    ax.set_xlim(pd.Timestamp("1990-01-01"), pd.Timestamp("2056-12-31"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"S${x:,.0f}"))
    ax.tick_params(axis="both", colors=TEXT_COL, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COL)
    ax.grid(which="major", color=GRID_COL, linewidth=0.6, alpha=0.7)
    ax.grid(which="minor", color=GRID_COL, linewidth=0.3, alpha=0.4)
    ax.minorticks_on()

    warning = "  ⚠ HIGH DEPRECIATION RISK" if lease_remaining < 30 else ""
    ax.set_title(
        f"{town}  —  {flat_type}  ·  HDB Resale Forecast  "
        f"(Lease: {lease_remaining}yr remaining){warning}",
        color=TEXT_COL, fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Year", color=TEXT_COL, fontsize=10, labelpad=8)
    ax.set_ylabel("Median Resale Price (SGD)", color=TEXT_COL, fontsize=10, labelpad=10)

    ax.text(0.012, 0.97, f"R² = {reg['r2']:.3f}",
            transform=ax.transAxes, color=TEXT_COL, fontsize=10,
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.45", facecolor=PANEL_BG,
                      edgecolor=GRID_COL, alpha=0.90))

    ylim = ax.get_ylim()
    ax.text(forecast_start + pd.DateOffset(months=4),
            ylim[1] - (ylim[1] - ylim[0]) * 0.03,
            "Forecast →", color=ACCENT, fontsize=9, va="top", alpha=0.85)

    suffix = f" ({method})" if method != "Prophet" else ""
    legend_items = [
        Line2D([0],[0], color=color,     lw=2.0, ls="-",  marker="o",
               ms=4, label="Historical (monthly median)"),
        Line2D([0],[0], color=color,     lw=2.0, ls="--",
               label=f"Base forecast{suffix}"),
        matplotlib.patches.Patch(facecolor=color, alpha=0.30,
                                 label="95% confidence band"),
        Line2D([0],[0], color=LEASE_COL, lw=1.8, ls="-.",
               label=f"Lease-adjusted ({lease_remaining}yr remaining)"),
        Line2D([0],[0], color=REG_COL,   lw=1.1, ls="--", alpha=0.85,
               label=f"OLS trend  (R²={reg['r2']:.3f})"),
        matplotlib.patches.Patch(facecolor=REG_COL, alpha=0.20,
                                 label="OLS 95% prediction interval"),
        Line2D([0],[0], color=ACCENT,    lw=1.2, ls=":",
               label="Forecast start (2026)"),
    ]
    ax.legend(handles=legend_items, loc="upper left", bbox_to_anchor=(0.0, 0.88),
              frameon=True, framealpha=0.25, facecolor=PANEL_BG,
              edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=9)

    fig.text(0.12, 0.01,
             "Source: HDB Resale Data 1990–2026  |  Forecast: Facebook Prophet  |  "
             "Lease decay applied  |  OLS trend + 95% PI shown  |  Recency-weighted (2015+)",
             color="#8B949E", fontsize=7.5, ha="left")

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    print(f"\n  Chart saved → {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 11. PRIVATE & LANDED PROPERTY FLOWS
# ─────────────────────────────────────────────────────────────────────────────

# Milestone years for all lease-aware flows — capped at 30 years (2056)
PRIVATE_FORECAST_YEARS = [2026, 2031, 2036, 2041, 2046, 2051, 2056]
LEASE_FORECAST_YEARS   = [2026, 2027, 2028, 2030, 2035, 2040, 2050, 2056]


def build_national_trend(df):
    """
    Aggregate all HDB transactions across every town into an annual median
    price series.  This acts as the market growth baseline for private and
    landed forecasts — no external data required.
    Returns a DataFrame with columns: year (int), median_price (float).
    """
    annual = (
        df.groupby(df["month"].dt.year)["resale_price"]
        .median()
        .reset_index()
        .rename(columns={"month": "year", "resale_price": "median_price"})
        .sort_values("year")
        .reset_index(drop=True)
    )
    return annual


def fit_national_cagr(national_df):
    """
    Fit a log-linear OLS to the national annual median price series to derive
    a compound annual growth rate.  The slope in log-price space equals ln(1+g).
    Returns (annual_cagr_pct, r2, resid_std_log, lr_model).
      annual_cagr_pct  — % CAGR implied by the OLS slope
      r2               — R² of the fit
      resid_std_log    — residual std in log-price space (used for CI band)
      lr_model         — fitted LinearRegression object
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    X = national_df["year"].values.reshape(-1, 1).astype(float)
    y = np.log(national_df["median_price"].values)

    lr      = LinearRegression()
    lr.fit(X, y)
    y_pred  = lr.predict(X)
    r2      = r2_score(y, y_pred)
    resid   = y - y_pred

    annual_cagr_pct = (np.exp(lr.coef_[0]) - 1) * 100
    resid_std_log   = float(np.std(resid))

    return annual_cagr_pct, r2, resid_std_log, lr


def ask_private_inputs():
    """
    Collect the three inputs needed for a private property forecast:
      1. Tenure  (Freehold / 99-year leasehold / 999-year leasehold)
      2. Current price in SGD
      3. Property age in years (used to compute remaining lease)
    Returns (tenure_str, current_price, property_age, remaining_lease_or_None).
    """
    print("\n" + "═" * 55)
    print("  Private Property  —  Forecast Inputs")
    print("═" * 55)

    # Tenure
    print("\n  Tenure:")
    print("  1. Freehold")
    print("  2. 99-year leasehold")
    print("  3. 999-year leasehold")
    while True:
        try:
            t = int(input("\n  Enter tenure (1–3): ").strip())
            if t in (1, 2, 3):
                tenure_map = {1: "Freehold", 2: "99-year leasehold", 3: "999-year leasehold"}
                tenure = tenure_map[t]
                print(f"  ✓  Tenure: {tenure}")
                break
            print("  Enter 1, 2, or 3.")
        except ValueError:
            print("  Invalid input.")

    # Current price
    while True:
        try:
            raw = input("\n  Current property price (SGD, e.g. 1500000): ").strip()
            current_price = float(raw.replace(",", "").replace("$", ""))
            if current_price > 0:
                print(f"  ✓  Price: S${current_price:,.0f}")
                break
            print("  Price must be positive.")
        except ValueError:
            print("  Invalid input — enter a number.")

    # Property age
    while True:
        try:
            age = int(input("\n  Property age in years (0 = brand new): ").strip())
            if 0 <= age <= 98:
                print(f"  ✓  Age: {age} years")
                break
            print("  Enter a value between 0 and 98.")
        except ValueError:
            print("  Invalid input.")

    # Derive remaining lease
    if tenure == "99-year leasehold":
        remaining_lease = 99 - age
        if remaining_lease < 30:
            print(f"\n  ⚠  WARNING: {remaining_lease} years remaining — HIGH DEPRECIATION RISK")
        else:
            print(f"  Remaining lease: {remaining_lease} years")
    elif tenure == "999-year leasehold":
        remaining_lease = 999 - age
        print(f"  Remaining lease: {remaining_lease} years")
    else:
        remaining_lease = None   # freehold — no decay applied

    return tenure, current_price, age, remaining_lease


def ask_landed_inputs():
    """
    Collect inputs for a landed property forecast:
      1. Current price in SGD
      2. Tenure (Freehold / Leasehold)
      3. If leasehold — years of lease remaining
    Returns (current_price, tenure_str, remaining_lease_or_None).
    """
    print("\n" + "═" * 55)
    print("  Landed Property  —  Forecast Inputs")
    print("═" * 55)

    # Current price
    while True:
        try:
            raw = input("\n  Current property price (SGD, e.g. 3500000): ").strip()
            current_price = float(raw.replace(",", "").replace("$", ""))
            if current_price > 0:
                print(f"  ✓  Price: S${current_price:,.0f}")
                break
            print("  Price must be positive.")
        except ValueError:
            print("  Invalid input — enter a number.")

    # Tenure
    print("\n  Tenure:")
    print("  1. Freehold")
    print("  2. Leasehold")
    while True:
        try:
            t = int(input("\n  Enter tenure (1–2): ").strip())
            if t in (1, 2):
                tenure = "Freehold" if t == 1 else "Leasehold"
                print(f"  ✓  Tenure: {tenure}")
                break
            print("  Enter 1 or 2.")
        except ValueError:
            print("  Invalid input.")

    # Remaining lease (leasehold only)
    remaining_lease = None
    if tenure == "Leasehold":
        while True:
            try:
                remaining_lease = int(input("\n  Years of lease remaining (1–999): ").strip())
                if 1 <= remaining_lease <= 999:
                    if remaining_lease < 30:
                        print(f"\n  ⚠  WARNING: {remaining_lease} years — HIGH DEPRECIATION RISK")
                    else:
                        print(f"  ✓  Remaining lease: {remaining_lease} years")
                    break
                print("  Enter a value between 1 and 999.")
            except ValueError:
                print("  Invalid input.")

    return current_price, tenure, remaining_lease


def project_price_series(current_price, cagr_pct, remaining_lease,
                          start_year=2026, years=30, original_term=99):
    """
    Project a price series forward for 'years' years using a fixed CAGR.
    Applies lease decay on top for leasehold properties.

    Freehold / 999-year leasehold (remaining_lease=None or >= 999): no decay.

    For 99-year (or other finite) leasehold:
      - Normalises the decay by the factor at start_year so the adjusted price
        starts at current_price — the current market price already bakes in
        the existing lease discount.
      - This produces an inverted-U: market growth lifts the price first,
        then accelerating decay pulls it back toward S$0 at lease expiry.
      - Value is exactly S$0 when the lease expires.

    Returns dict: year -> (base_price, lease_adjusted_price)
    """
    growth = 1 + cagr_pct / 100

    # Normalisation factor — so adjusted price starts at current_price
    if remaining_lease is not None and remaining_lease < 999:
        norm = lease_decay_factor(remaining_lease, original_term)
        if norm <= 0:
            norm = 1.0
    else:
        norm = 1.0

    results = {}
    for i in range(years + 1):
        yr   = start_year + i
        base = current_price * (growth ** i)
        if remaining_lease is not None and remaining_lease < 999:
            rem = max(0, remaining_lease - i)
            adj = base * (lease_decay_factor(rem, original_term) / norm)
        else:
            adj = base   # freehold or 999-year — no decay
        results[yr] = (base, adj)
    return results


def plot_private_forecast(price_series, national_df, prop_type, tenure,
                           current_price, remaining_lease, cagr_pct, r2,
                           resid_std_log, save_path):
    """
    Bloomberg dark chart for private or landed property (30-year horizon).
      • Dotted grey line  — historical national HDB median (context only)
      • Solid blue line   — base price projection (no decay)
      • Dash-dot red line — lease-adjusted projection (leasehold only)
      • CI band           — widens with forecast horizon using OLS residuals
      • Lease threshold markers at 40yr and 30yr crossing points
    """
    BG_DARK   = "#0D1117"
    PANEL_BG  = "#161B22"
    GRID_COL  = "#21262D"
    TEXT_COL  = "#E6EDF3"
    ACCENT    = "#58A6FF"
    BASE_COL  = "#00BFFF"    # sky blue
    LEASE_COL = "#FF4444"    # red

    years_all = sorted(price_series.keys())
    dates     = [pd.Timestamp(f"{y}-06-01") for y in years_all]
    base_px   = [price_series[y][0] for y in years_all]
    adj_px    = [price_series[y][1] for y in years_all]

    # CI band — widens linearly from 1× to 3× residual_std over the horizon
    n        = len(years_all)
    scale_v  = np.linspace(1.0, 3.0, n)
    ci_upper = [p * np.exp( 1.96 * resid_std_log * scale_v[i]) for i, p in enumerate(base_px)]
    ci_lower = [p * np.exp(-1.96 * resid_std_log * scale_v[i]) for i, p in enumerate(base_px)]

    fig, ax = plt.subplots(figsize=(18, 9))
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(PANEL_BG)

    # National HDB median trend — thin grey dotted line for context
    nat_dates  = [pd.Timestamp(f"{int(r['year'])}-06-01") for _, r in national_df.iterrows()]
    nat_prices = national_df["median_price"].tolist()
    ax.plot(nat_dates, nat_prices, color="#555E6B", linewidth=1.2, linestyle=":",
            alpha=0.65, zorder=2, label="National HDB median (historical)")

    # CI band
    ax.fill_between(dates, ci_lower, ci_upper,
                    color=BASE_COL, alpha=0.10, zorder=3, label="95% confidence band")

    # Base price projection (solid line)
    ax.plot(dates, base_px, color=BASE_COL, linewidth=2.2, linestyle="--",
            alpha=0.95, zorder=4, label="Base price projection")

    # Lease-adjusted line (only when leasehold and not 999-year)
    if remaining_lease is not None and remaining_lease < 999:
        ax.plot(dates, adj_px, color=LEASE_COL, linewidth=1.8, linestyle="-.",
                alpha=0.90, zorder=5,
                label=f"Lease-adjusted ({remaining_lease}yr remaining)")

        # Vertical markers at 40yr and 30yr crossing
        for threshold, cross_col, label_text in [
            (40, "#FF8C00", "Lease 40yr"),
            (30, "#FF2222", "Lease 30yr ⚠"),
        ]:
            yrs_until = remaining_lease - threshold
            if 0 < yrs_until <= 30:
                cross_date = pd.Timestamp(f"{2026 + yrs_until}-01-01")
                ax.axvline(cross_date, color=cross_col, linewidth=0.9,
                           linestyle=":", alpha=0.70, zorder=6)
                ylim = ax.get_ylim()
                ax.text(cross_date + pd.DateOffset(months=2),
                        ylim[0] + (ylim[1] - ylim[0]) * 0.04,
                        label_text, color=cross_col, fontsize=7.5,
                        va="bottom", alpha=0.85)

    # Forecast start marker
    ax.axvline(pd.Timestamp("2026-01-01"), color=ACCENT,
               linewidth=1.2, linestyle=":", alpha=0.9, zorder=5)

    # Axes — x-axis covers historical HDB data + 30-year forecast (hard cap 2056)
    ax.set_xlim(pd.Timestamp("1990-01-01"), pd.Timestamp("2056-12-31"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"S${x:,.0f}"))
    ax.tick_params(axis="both", colors=TEXT_COL, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COL)
    ax.grid(which="major", color=GRID_COL, linewidth=0.6, alpha=0.7)
    ax.grid(which="minor", color=GRID_COL, linewidth=0.3, alpha=0.4)
    ax.minorticks_on()

    warning = ""
    if remaining_lease is not None and remaining_lease < 30:
        warning = "  ⚠ HIGH DEPRECIATION RISK"
    ax.set_title(
        f"{prop_type}  ·  {tenure}  ·  Price Forecast  "
        f"(Base: S${current_price:,.0f}){warning}",
        color=TEXT_COL, fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Year", color=TEXT_COL, fontsize=10, labelpad=8)
    ax.set_ylabel("Property Price (SGD)", color=TEXT_COL, fontsize=10, labelpad=10)

    ax.text(0.012, 0.97,
            f"National HDB CAGR baseline: {cagr_pct:+.2f}%/yr  |  R²={r2:.3f}",
            transform=ax.transAxes, color=TEXT_COL, fontsize=9,
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=PANEL_BG,
                      edgecolor=GRID_COL, alpha=0.90))

    ylim = ax.get_ylim()
    ax.text(pd.Timestamp("2026-04-01"),
            ylim[1] - (ylim[1] - ylim[0]) * 0.03,
            "Forecast →", color=ACCENT, fontsize=9, va="top", alpha=0.85)

    # Build legend from plotted artists
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0],[0], color=ACCENT, lw=1.2, ls=":",
                           label="Forecast start (2026)"))
    labels.append("Forecast start (2026)")
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 0.88),
              frameon=True, framealpha=0.25, facecolor=PANEL_BG,
              edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=9)

    fig.text(0.12, 0.01,
             "Source: HDB National Median Trend 1990–2026  |  "
             "Growth rate applied to entered price  |  Lease decay applied where applicable",
             color="#8B949E", fontsize=7.5, ha="left")

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    print(f"\n  Chart saved → {save_path}")
    plt.show()


def print_private_forecast_table(price_series, prop_type, tenure,
                                  current_price, remaining_lease, cagr_pct, r2):
    """
    Forecast table for private / landed property at 5-year intervals.
    Shows base price, lease-adjusted price (leasehold only),
    lease years remaining, and CAGR.
    """
    col_w = 14
    W     = 16 + col_w * len(PRIVATE_FORECAST_YEARS)

    print("\n" + "═" * W)
    print(f"  FORECAST TABLE — {prop_type}  ·  {tenure}")
    print(f"  Base price 2026: S${current_price:,.0f}  |  "
          f"National HDB CAGR: {cagr_pct:+.2f}%/yr  |  R²={r2:.3f}")
    if remaining_lease is not None and remaining_lease < 30:
        print("  ⚠  HIGH DEPRECIATION RISK — lease below 30 years")
    print("═" * W)

    # Year header
    print(f"  {'Year':<14}" + "".join(f"{y:>{col_w}}" for y in PRIVATE_FORECAST_YEARS))
    print("  " + "─" * (14 + col_w * len(PRIVATE_FORECAST_YEARS)))

    # Base price row
    row = f"  {'Base Price':<14}"
    for y in PRIVATE_FORECAST_YEARS:
        p = price_series.get(y, (float("nan"), float("nan")))[0]
        row += f"  S${p:>9,.0f}"
    print(row)

    # Lease-adjusted row and remaining-lease row (leasehold only, skip 999yr)
    if remaining_lease is not None and remaining_lease < 999:
        row = f"  {'Lease-Adj.':<14}"
        for y in PRIVATE_FORECAST_YEARS:
            p = price_series.get(y, (float("nan"), float("nan")))[1]
            row += f"  S${p:>9,.0f}"
        print(row)

        row = f"  {'Lease Left':<14}"
        for y in PRIVATE_FORECAST_YEARS:
            rem  = max(0, remaining_lease - (y - 2026))
            flag = " ⚠" if rem < 30 else "  "
            row += f"  {rem:>10}yr{flag}"
        print(row)

    print("  " + "─" * (14 + col_w * len(PRIVATE_FORECAST_YEARS)))

    # CAGR based on lease-adjusted price (or base if freehold / 999yr)
    base_p = price_series.get(2026, (current_price, current_price))[1]
    row    = f"  {'CAGR (2026→)':<14}"
    for y in PRIVATE_FORECAST_YEARS:
        end_p = price_series.get(y, (float("nan"), float("nan")))[1]
        if base_p and end_p and y > 2026:
            row += f"  {compute_cagr(base_p, end_p, y - 2026):>+11.2f}%"
        else:
            row += f"  {'—':>13}"
    print(row)

    print("═" * W)
    print("  Growth rate derived from national HDB median price trend (1990–2026).")
    if remaining_lease is not None and remaining_lease < 999:
        print("  Lease-Adj. = base projection × lease decay factor.")
        print("  ⚠ = lease < 30 years — CPF & financing restrictions apply.")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN  — routes to correct flow based on property type selection
# ─────────────────────────────────────────────────────────────────────────────

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # ── Entry point: ask which property type ──────────────────────────────────
    prop_type_choice = select_property_type()

    # ── Load and clean HDB data (used by all three flows) ─────────────────────
    raw_df = load_and_combine_csvs(folder=script_dir)
    df     = clean_data(raw_df)

    # ══════════════════════════════════════════════════════════════════════════
    # FLOW 1 — HDB
    # ══════════════════════════════════════════════════════════════════════════
    if prop_type_choice == 1:

        # 1. User selects town and flat type (existing functions, unchanged)
        town      = select_town(df)
        flat_type = select_flat_type(df, town)

        # 2. Ask for lease years remaining (new)
        print("\n" + "═" * 50)
        print("  Lease Information")
        print("═" * 50)
        lease_remaining = ask_lease_remaining()

        # 3. Aggregate monthly medians
        print("\n  Aggregating data ...")
        ts_df = aggregate_series(df, town, flat_type)
        if ts_df is None or len(ts_df) < MIN_DATA_POINTS:
            sys.exit(f"Insufficient data for {flat_type} in {town}.")
        print(f"  {len(ts_df)} monthly observations found.")

        # 4. OLS regression (for chart trend line and R²)
        reg = fit_ols_regression(ts_df)
        print(f"  OLS regression fit  →  R² = {reg['r2']:.4f}")

        # 5. Prophet forecast (50 years, existing logic)
        print("\n  Running forecast (this may take a minute) ...")
        result = run_forecast(ts_df, flat_type, forecast_years=50)
        if result is None:
            sys.exit("Forecast could not be produced. Check the data.")

        # 6. Chart — lease-aware version (new) replaces plain plot_forecast
        safe_town  = town.replace(" ", "_").replace("/", "-")
        safe_ft    = flat_type.replace(" ", "_")
        chart_path = os.path.join(
            script_dir,
            f"{safe_town}_{safe_ft}_lease{lease_remaining}_forecast.png",
        )
        print("\n  Rendering chart ...")
        plot_hdb_with_lease(result, town, flat_type, reg, lease_remaining, chart_path)

        # 7. Table — lease-aware version (new)
        print_hdb_forecast_table_with_lease(result, town, flat_type, lease_remaining)

    # ══════════════════════════════════════════════════════════════════════════
    # FLOW 2 — PRIVATE PROPERTY
    # ══════════════════════════════════════════════════════════════════════════
    elif prop_type_choice == 2:

        # 1. Collect user inputs
        tenure, current_price, age, remaining_lease = ask_private_inputs()

        # 2. Derive national growth rate from HDB data
        print("\n  Computing national HDB price trend ...")
        national_df = build_national_trend(df)
        cagr_pct, r2, resid_std_log, _ = fit_national_cagr(national_df)
        print(f"  National CAGR: {cagr_pct:+.2f}%/yr  (R²={r2:.3f})")

        # 3. Project prices 30 years ahead
        print("  Projecting prices 30 years ahead ...")
        price_series = project_price_series(
            current_price, cagr_pct, remaining_lease,
            start_year=2026, years=30,
        )

        # 4. Chart
        safe_tenure = tenure.replace(" ", "_").replace("-", "_")
        chart_path  = os.path.join(script_dir, f"private_{safe_tenure}_forecast.png")
        print("\n  Rendering chart ...")
        plot_private_forecast(
            price_series, national_df, "Private Property", tenure,
            current_price, remaining_lease, cagr_pct, r2, resid_std_log, chart_path,
        )

        # 5. Table
        print_private_forecast_table(
            price_series, "Private Property", tenure,
            current_price, remaining_lease, cagr_pct, r2,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # FLOW 3 — LANDED PROPERTY
    # ══════════════════════════════════════════════════════════════════════════
    elif prop_type_choice == 3:

        # 1. Collect user inputs
        current_price, tenure, remaining_lease = ask_landed_inputs()

        # 2. Derive national growth rate from HDB data
        print("\n  Computing national HDB price trend ...")
        national_df = build_national_trend(df)
        cagr_pct, r2, resid_std_log, _ = fit_national_cagr(national_df)
        print(f"  National CAGR: {cagr_pct:+.2f}%/yr  (R²={r2:.3f})")

        # 3. Project prices 30 years ahead
        print("  Projecting prices 30 years ahead ...")
        price_series = project_price_series(
            current_price, cagr_pct, remaining_lease,
            start_year=2026, years=30,
        )

        # 4. Chart
        safe_tenure = tenure.replace(" ", "_")
        chart_path  = os.path.join(script_dir, f"landed_{safe_tenure}_forecast.png")
        print("\n  Rendering chart ...")
        plot_private_forecast(
            price_series, national_df, "Landed Property", tenure,
            current_price, remaining_lease, cagr_pct, r2, resid_std_log, chart_path,
        )

        # 5. Table
        print_private_forecast_table(
            price_series, "Landed Property", tenure,
            current_price, remaining_lease, cagr_pct, r2,
        )

    # ── Requirements (all flows) ───────────────────────────────────────────────
    write_requirements(script_dir)


if __name__ == "__main__":
    main()
