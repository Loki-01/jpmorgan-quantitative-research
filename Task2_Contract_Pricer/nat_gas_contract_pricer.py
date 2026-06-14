"""
Natural Gas Storage Contract Pricer
=====================================
JPMorgan Chase - Quantitative Research Virtual Experience
Task 2: Price a natural gas storage contract given injection/withdrawal schedules.

Formula:
    Contract Value = Revenue from sales
                   - Cost of purchases
                   - Storage costs (monthly fee × months stored)
                   - Injection costs  (rate per MMBtu injected)
                   - Withdrawal costs (rate per MMBtu withdrawn)

Usage:
    python nat_gas_contract_pricer.py
"""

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


# ══════════════════════════════════════════════════════════════════════════════
# 1.  RE-BUILD THE PRICE MODEL FROM TASK 1
# ══════════════════════════════════════════════════════════════════════════════

def _build_price_model(csv_path: str = 'Nat_Gas.csv'):
    """Load data and return a callable price estimator."""
    df = pd.read_csv(csv_path)
    df['Dates'] = pd.to_datetime(df['Dates'], format='%m/%d/%y')
    df = df.sort_values('Dates').reset_index(drop=True)

    dates     = df['Dates'].values
    prices    = df['Prices'].values
    date_nums = np.array([pd.Timestamp(d).toordinal() for d in dates])

    spline   = CubicSpline(date_nums, prices)
    coeffs   = np.polyfit(date_nums, prices, 1)
    trend_fn = np.poly1d(coeffs)

    df['trend']    = trend_fn(date_nums)
    df['residual'] = prices - df['trend']
    df['month']    = df['Dates'].dt.month
    monthly_season = df.groupby('month')['residual'].mean()

    first_date = pd.Timestamp(dates[0])
    last_date  = pd.Timestamp(dates[-1])

    def estimate_price(date_str: str) -> float:
        date    = pd.Timestamp(date_str)
        ordinal = date.toordinal()
        if first_date <= date <= last_date:
            return float(spline(ordinal))
        else:
            return float(trend_fn(ordinal) + monthly_season.get(date.month, 0))

    return estimate_price


# ══════════════════════════════════════════════════════════════════════════════
# 2.  CONTRACT PRICER
# ══════════════════════════════════════════════════════════════════════════════

def price_storage_contract(
    injection_dates:    list,
    withdrawal_dates:   list,
    injection_volumes:  list,
    withdrawal_volumes: list,
    max_storage:        float,
    monthly_storage_cost: float,
    injection_cost_per_mmbtu:   float = 0.0,
    withdrawal_cost_per_mmbtu:  float = 0.0,
    price_estimator = None,
    csv_path: str = 'Nat_Gas.csv',
    verbose: bool = True
) -> dict:
    """
    Price a natural gas storage contract.

    Parameters
    ----------
    injection_dates         : list of str  — dates gas is purchased & injected
    withdrawal_dates        : list of str  — dates gas is sold & withdrawn
    injection_volumes       : list of float — MMBtu injected on each injection date
    withdrawal_volumes      : list of float — MMBtu withdrawn on each withdrawal date
    max_storage             : float — maximum volume the facility can hold (MMBtu)
    monthly_storage_cost    : float — fixed fee per month gas is held in storage ($)
    injection_cost_per_mmbtu: float — cost per MMBtu to inject into storage ($)
    withdrawal_cost_per_mmbtu: float — cost per MMBtu to withdraw from storage ($)
    price_estimator         : callable — optional pre-built price function from Task 1
    csv_path                : str — path to Nat_Gas.csv (used if no estimator provided)
    verbose                 : bool — print detailed cash flow breakdown

    Returns
    -------
    dict with keys:
        'contract_value'    : net value of the contract ($)
        'purchase_cost'     : total cost of buying gas ($)
        'sales_revenue'     : total revenue from selling gas ($)
        'storage_cost'      : total storage fees paid ($)
        'injection_cost'    : total injection fees paid ($)
        'withdrawal_cost'   : total withdrawal fees paid ($)
        'cashflows'         : DataFrame with every cash flow line item
    """

    # ── Build price model if not provided ──
    if price_estimator is None:
        price_estimator = _build_price_model(csv_path)

    # ── Parse & validate dates ──
    inj_dates  = [pd.Timestamp(d) for d in injection_dates]
    with_dates = [pd.Timestamp(d) for d in withdrawal_dates]

    if len(inj_dates) != len(injection_volumes):
        raise ValueError("injection_dates and injection_volumes must be the same length.")
    if len(with_dates) != len(withdrawal_volumes):
        raise ValueError("withdrawal_dates and withdrawal_volumes must be the same length.")

    total_injected  = sum(injection_volumes)
    total_withdrawn = sum(withdrawal_volumes)

    if total_injected > max_storage:
        raise ValueError(
            f"Total injection volume ({total_injected:,.0f} MMBtu) exceeds "
            f"max storage capacity ({max_storage:,.0f} MMBtu)."
        )
    if total_withdrawn > total_injected:
        raise ValueError(
            f"Cannot withdraw ({total_withdrawn:,.0f} MMBtu) more than "
            f"was injected ({total_injected:,.0f} MMBtu)."
        )

    # ── Cash flow calculations ──
    cashflows = []

    # Purchase costs (injections)
    purchase_cost = 0.0
    for date, vol in zip(inj_dates, injection_volumes):
        price = price_estimator(str(date.date()))
        cost  = price * vol
        purchase_cost += cost
        cashflows.append({
            'Date': date,
            'Type': 'Purchase (Injection)',
            'Volume (MMBtu)': vol,
            'Price ($/MMBtu)': round(price, 4),
            'Cash Flow ($)': round(-cost, 2),   # negative = cash out
        })

    # Sales revenue (withdrawals)
    sales_revenue = 0.0
    for date, vol in zip(with_dates, withdrawal_volumes):
        price   = price_estimator(str(date.date()))
        revenue = price * vol
        sales_revenue += revenue
        cashflows.append({
            'Date': date,
            'Type': 'Sale (Withdrawal)',
            'Volume (MMBtu)': vol,
            'Price ($/MMBtu)': round(price, 4),
            'Cash Flow ($)': round(revenue, 2),  # positive = cash in
        })

    # Storage cost — charged for every calendar month between
    # the first injection and the last withdrawal
    first_inj  = min(inj_dates)
    last_with  = max(with_dates)
    months_stored = (
        (last_with.year  - first_inj.year) * 12 +
        (last_with.month - first_inj.month)
    )
    # Always charge at least 1 month if there is any gap
    months_stored = max(months_stored, 1) if total_injected > 0 else 0
    storage_cost  = months_stored * monthly_storage_cost

    if storage_cost > 0:
        cashflows.append({
            'Date': last_with,
            'Type': f'Storage Fee ({months_stored} month(s) × ${monthly_storage_cost:,.0f}/mo)',
            'Volume (MMBtu)': '-',
            'Price ($/MMBtu)': '-',
            'Cash Flow ($)': round(-storage_cost, 2),
        })

    # Injection fee
    total_inj_cost = injection_cost_per_mmbtu * total_injected
    if total_inj_cost > 0:
        cashflows.append({
            'Date': min(inj_dates),
            'Type': f'Injection Fee (${injection_cost_per_mmbtu}/MMBtu)',
            'Volume (MMBtu)': total_injected,
            'Price ($/MMBtu)': injection_cost_per_mmbtu,
            'Cash Flow ($)': round(-total_inj_cost, 2),
        })

    # Withdrawal fee
    total_with_cost = withdrawal_cost_per_mmbtu * total_withdrawn
    if total_with_cost > 0:
        cashflows.append({
            'Date': max(with_dates),
            'Type': f'Withdrawal Fee (${withdrawal_cost_per_mmbtu}/MMBtu)',
            'Volume (MMBtu)': total_withdrawn,
            'Price ($/MMBtu)': withdrawal_cost_per_mmbtu,
            'Cash Flow ($)': round(-total_with_cost, 2),
        })

    # ── Net contract value ──
    contract_value = sales_revenue - purchase_cost - storage_cost - total_inj_cost - total_with_cost

    cf_df = pd.DataFrame(cashflows).sort_values('Date').reset_index(drop=True)
    cf_df['Cumulative ($)'] = cf_df['Cash Flow ($)'].apply(
        lambda x: x if isinstance(x, float) else 0
    ).cumsum().round(2)

    result = {
        'contract_value':   round(contract_value,  2),
        'sales_revenue':    round(sales_revenue,   2),
        'purchase_cost':    round(purchase_cost,   2),
        'storage_cost':     round(storage_cost,    2),
        'injection_cost':   round(total_inj_cost,  2),
        'withdrawal_cost':  round(total_with_cost, 2),
        'months_stored':    months_stored,
        'cashflows':        cf_df,
    }

    # ── Verbose output ──
    if verbose:
        print("\n" + "═" * 58)
        print("  NATURAL GAS STORAGE CONTRACT — VALUATION SUMMARY")
        print("═" * 58)
        print(f"  Storage period    : {first_inj.date()} → {last_with.date()}")
        print(f"  Months in storage : {months_stored}")
        print(f"  Total injected    : {total_injected:>12,.0f} MMBtu")
        print(f"  Total withdrawn   : {total_withdrawn:>12,.0f} MMBtu")
        print("─" * 58)
        print(f"  Sales revenue     : ${sales_revenue:>14,.2f}")
        print(f"  Purchase cost     : ${purchase_cost:>14,.2f}")
        print(f"  Storage fees      : ${storage_cost:>14,.2f}")
        print(f"  Injection fees    : ${total_inj_cost:>14,.2f}")
        print(f"  Withdrawal fees   : ${total_with_cost:>14,.2f}")
        print("─" * 58)
        sign = "+" if contract_value >= 0 else ""
        print(f"  CONTRACT VALUE    : {sign}${contract_value:>13,.2f}")
        verdict = "✅ PROFITABLE" if contract_value > 0 else "❌ LOSS-MAKING"
        print(f"  Verdict           : {verdict}")
        print("═" * 58)
        print("\n  Cash Flow Breakdown:")
        print(cf_df.to_string(index=False))

    return result


# ══════════════════════════════════════════════════════════════════════════════
# 3.  TEST CASES
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    price_fn = _build_price_model('Nat_Gas.csv')

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 1: Classic summer-buy / winter-sell strategy
    # Buy 1M MMBtu in June 2024 (summer low), sell in December 2024 (winter peak)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "▓" * 58)
    print("  TEST 1: Classic Summer Buy / Winter Sell")
    print("▓" * 58)

    r1 = price_storage_contract(
        injection_dates        = ['2024-06-01'],
        withdrawal_dates       = ['2024-12-01'],
        injection_volumes      = [1_000_000],
        withdrawal_volumes     = [1_000_000],
        max_storage            = 1_000_000,
        monthly_storage_cost   = 100_000,     # $100K/month
        injection_cost_per_mmbtu   = 0.01,    # $0.01/MMBtu
        withdrawal_cost_per_mmbtu  = 0.01,
        price_estimator        = price_fn,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 2: Multiple injection dates, multiple withdrawal dates
    # Inject over two summer months, sell in two winter months
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "▓" * 58)
    print("  TEST 2: Multiple Injections & Withdrawals")
    print("▓" * 58)

    r2 = price_storage_contract(
        injection_dates        = ['2024-05-01', '2024-06-01'],
        withdrawal_dates       = ['2024-11-01', '2025-01-01'],
        injection_volumes      = [500_000, 500_000],
        withdrawal_volumes     = [500_000, 500_000],
        max_storage            = 1_000_000,
        monthly_storage_cost   = 100_000,
        injection_cost_per_mmbtu   = 0.01,
        withdrawal_cost_per_mmbtu  = 0.01,
        price_estimator        = price_fn,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 3: High cost scenario — does the strategy still make money
    # with expensive storage and injection/withdrawal fees?
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "▓" * 58)
    print("  TEST 3: High Cost Scenario")
    print("▓" * 58)

    r3 = price_storage_contract(
        injection_dates        = ['2024-06-01'],
        withdrawal_dates       = ['2024-12-01'],
        injection_volumes      = [1_000_000],
        withdrawal_volumes     = [1_000_000],
        max_storage            = 1_000_000,
        monthly_storage_cost   = 300_000,     # $300K/month — expensive
        injection_cost_per_mmbtu   = 0.05,
        withdrawal_cost_per_mmbtu  = 0.05,
        price_estimator        = price_fn,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 4: Forward contract — using extrapolated prices (2025)
    # Buy in summer 2025, sell in winter 2025
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "▓" * 58)
    print("  TEST 4: Forward Contract Using Extrapolated Prices (2025)")
    print("▓" * 58)

    r4 = price_storage_contract(
        injection_dates        = ['2025-06-01'],
        withdrawal_dates       = ['2025-12-01'],
        injection_volumes      = [1_000_000],
        withdrawal_volumes     = [1_000_000],
        max_storage            = 1_000_000,
        monthly_storage_cost   = 100_000,
        injection_cost_per_mmbtu   = 0.01,
        withdrawal_cost_per_mmbtu  = 0.01,
        price_estimator        = price_fn,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # SUMMARY TABLE
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "═" * 58)
    print("  ALL TESTS — SUMMARY")
    print("═" * 58)
    tests = [
        ("Test 1: Classic Summer/Winter",    r1),
        ("Test 2: Multiple Inj/With",        r2),
        ("Test 3: High Cost Scenario",       r3),
        ("Test 4: Forward 2025",             r4),
    ]
    for name, r in tests:
        sign = "✅" if r['contract_value'] >= 0 else "❌"
        print(f"  {sign}  {name:<30}  ${r['contract_value']:>12,.2f}")
    print("═" * 58)
