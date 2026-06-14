
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.interpolate import CubicSpline
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


# ── 1. LOAD & PARSE DATA ──────────────────────────────────────────────────────

df = pd.read_csv('Nat_Gas.csv')
df['Dates'] = pd.to_datetime(df['Dates'], format='%m/%d/%y')
df = df.sort_values('Dates').reset_index(drop=True)

dates      = df['Dates'].values
prices     = df['Prices'].values
date_nums  = np.array([pd.Timestamp(d).toordinal() for d in dates])


# ── 2. FIT CUBIC SPLINE (interpolation across historical data) ────────────────

spline = CubicSpline(date_nums, prices)


# ── 3. EXTRAPOLATION MODEL (linear trend + seasonal component) ────────────────

# 3a. Linear trend
coeffs   = np.polyfit(date_nums, prices, 1)
trend_fn = np.poly1d(coeffs)

# 3b. Monthly seasonal pattern from residuals
df['trend']     = trend_fn(date_nums)
df['residual']  = prices - df['trend']
df['month']     = df['Dates'].dt.month
monthly_season  = df.groupby('month')['residual'].mean()


# ── 4. PRICE ESTIMATOR FUNCTION ───────────────────────────────────────────────

last_date     = pd.Timestamp(dates[-1])
first_date    = pd.Timestamp(dates[0])
extrap_end    = last_date + pd.DateOffset(years=1)


def estimate_price(input_date: str) -> float:
    try:
        date = pd.Timestamp(input_date)
    except Exception:
        raise ValueError(f"Could not parse date: '{input_date}'. "
                         f"Please use a format like 'YYYY-MM-DD' or 'MM/DD/YYYY'.")

    ordinal = date.toordinal()

    # Within historical range → cubic spline interpolation
    if first_date <= date <= last_date:
        price = float(spline(ordinal))
        method = "cubic spline interpolation"

    # Beyond last data point → trend + seasonal extrapolation
    elif date > last_date:
        if date > extrap_end:
            print(f"  ⚠  Warning: {date.date()} is more than 1 year beyond the data. "
                  f"Extrapolation may be less reliable.")
        trend_price    = trend_fn(ordinal)
        seasonal_adj   = monthly_season.get(date.month, 0)
        price          = float(trend_price + seasonal_adj)
        method         = "linear trend + seasonal extrapolation"

    # Before first data point → cubic spline back-extrapolation
    else:
        price  = float(spline(ordinal))
        method = "cubic spline back-extrapolation"

    return round(price, 4), method


# ── 5. VISUALISATION ──────────────────────────────────────────────────────────

def plot_model():
    fig, axes = plt.subplots(2, 1, figsize=(13, 10))
    fig.suptitle('Natural Gas Price Model\nJPMorgan Chase – Quantitative Research',
                 fontsize=14, fontweight='bold', y=0.98)

    # ── Top plot: full price curve with extrapolation ──
    ax1 = axes[0]

    # Historical interpolation range (daily)
    hist_range   = pd.date_range(first_date, last_date, freq='D')
    hist_ordinal = np.array([d.toordinal() for d in hist_range])
    hist_prices  = spline(hist_ordinal)

    # Extrapolation range (daily)
    extrap_range   = pd.date_range(last_date, extrap_end, freq='D')
    extrap_ordinal = np.array([d.toordinal() for d in extrap_range])
    extrap_trend   = trend_fn(extrap_ordinal)
    extrap_season  = np.array([monthly_season.get(d.month, 0) for d in extrap_range])
    extrap_prices  = extrap_trend + extrap_season

    ax1.fill_between(hist_range,   hist_prices,   alpha=0.12, color='steelblue')
    ax1.fill_between(extrap_range, extrap_prices, alpha=0.12, color='darkorange')
    ax1.plot(hist_range,   hist_prices,   color='steelblue',   lw=2,   label='Cubic Spline (historical)')
    ax1.plot(extrap_range, extrap_prices, color='darkorange',  lw=2,   ls='--', label='Extrapolation (trend + seasonal)')
    ax1.scatter(df['Dates'], prices, color='navy', zorder=5, s=40, label='Monthly data points')
    ax1.axvline(last_date, color='grey', lw=1, ls=':', alpha=0.8)
    ax1.text(last_date, ax1.get_ylim()[0] if ax1.get_ylim()[0] > 0 else 9,
             '  Last observation\n  Sep 2024', fontsize=8, color='grey')

    ax1.set_ylabel('Price (USD)', fontsize=11)
    ax1.set_title('Price Interpolation & 1-Year Extrapolation', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax1.grid(True, alpha=0.3)

    # ── Bottom plot: seasonal pattern ──
    ax2 = axes[1]
    months      = list(range(1, 13))
    month_names = ['Jan','Feb','Mar','Apr','May','Jun',
                   'Jul','Aug','Sep','Oct','Nov','Dec']
    season_vals = [monthly_season.get(m, 0) for m in months]
    colors      = ['#d62728' if v > 0 else '#1f77b4' for v in season_vals]

    bars = ax2.bar(month_names, season_vals, color=colors, edgecolor='white', width=0.6)
    for bar, val in zip(bars, season_vals):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 val + (0.02 if val >= 0 else -0.06),
                 f'{val:+.2f}', ha='center', va='bottom', fontsize=9)

    ax2.axhline(0, color='black', lw=0.8)
    ax2.set_ylabel('Seasonal Price Adjustment (USD)', fontsize=11)
    ax2.set_title('Monthly Seasonal Pattern (average residual from trend)',
                  fontsize=12)
    ax2.grid(True, alpha=0.3, axis='y')

    note = ('Red = above trend (winter premium)   |   '
            'Blue = below trend (summer discount)')
    ax2.text(0.5, -0.18, note, transform=ax2.transAxes,
             ha='center', fontsize=9, color='grey')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('nat_gas_price_model.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Chart saved → nat_gas_price_model.png")


# ── 6. MAIN ───────────────────────────────────────────────────────────────────

if __name__ == '__main__':

    print("=" * 60)
    print("  Natural Gas Price Estimator")
    print(f"  Data range : {first_date.date()} → {last_date.date()}")
    print(f"  Extrap end : {extrap_end.date()}")
    print("=" * 60)

    # Generate and save plot
    print("\n  Generating price model chart...")
    plot_model()

    # Quick validation — spot-check known data points
    print("\n  Validation (known data points):")
    for _, row in df.iloc[::10].iterrows():
        p, m = estimate_price(str(row['Dates'].date()))
        print(f"    {row['Dates'].date()} | Actual: {row['Prices']:.2f} | "
              f"Estimated: {p:.4f} | Method: {m}")

    # Interactive date lookup
    print("\n" + "=" * 60)
    print("  Enter a date to get a price estimate.")
    print("  Format: YYYY-MM-DD  (e.g. 2023-06-15 or 2025-03-10)")
    print("  Type 'quit' to exit.")
    print("=" * 60)

    while True:
        user_input = input("\n  Enter date: ").strip()
        if user_input.lower() in ('quit', 'exit', 'q'):
            print("  Exiting. Goodbye!")
            break
        if not user_input:
            continue
        try:
            price, method = estimate_price(user_input)
            date_parsed   = pd.Timestamp(user_input)
            print(f"\n  Date     : {date_parsed.strftime('%d %B %Y')}")
            print(f"  Price    : ${price:.4f}")
            print(f"  Method   : {method}")
        except ValueError as e:
            print(f"  Error: {e}")
