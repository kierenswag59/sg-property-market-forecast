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
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    print("\n" + "═" * 55)
    print("  HDB RESALE PRICE FORECASTING TOOL")
    print("═" * 55)

    # ── 1. Load & clean ───────────────────────────────────────────────────────
    raw_df = load_and_combine_csvs(folder=script_dir)
    df     = clean_data(raw_df)

    # ── 2. User selects town, then flat type ──────────────────────────────────
    town      = select_town(df)
    flat_type = select_flat_type(df, town)

    # ── 3. Aggregate monthly medians for the chosen town + flat type ──────────
    print("  Aggregating data ...")
    ts_df = aggregate_series(df, town, flat_type)
    if ts_df is None or len(ts_df) < MIN_DATA_POINTS:
        sys.exit(f"Insufficient data for {flat_type} in {town}.")
    print(f"  {len(ts_df)} monthly observations found.")

    # ── 4. Fit OLS regression (for trend line + R²) ───────────────────────────
    reg = fit_ols_regression(ts_df)
    print(f"  OLS regression fit  →  R² = {reg['r2']:.4f}")

    # ── 5. Run Prophet (or fallback) forecast ─────────────────────────────────
    print("\n  Running forecast (this may take a minute) ...")
    result = run_forecast(ts_df, flat_type, forecast_years=50)
    if result is None:
        sys.exit("Forecast could not be produced. Check the data.")

    # ── 6. Chart ──────────────────────────────────────────────────────────────
    safe_town = town.replace(" ", "_").replace("/", "-")
    safe_ft   = flat_type.replace(" ", "_")
    chart_path = os.path.join(script_dir, f"{safe_town}_{safe_ft}_forecast.png")
    print("\n  Rendering chart ...")
    plot_forecast(result, town, flat_type, reg, save_path=chart_path)

    # ── 7. Table ──────────────────────────────────────────────────────────────
    print_forecast_table(result, town, flat_type)

    # ── 8. Requirements ───────────────────────────────────────────────────────
    write_requirements(script_dir)


if __name__ == "__main__":
    main()
