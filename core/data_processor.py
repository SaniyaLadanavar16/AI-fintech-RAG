"""
Financial data processor: ingests raw CSV transactions, validates structure,
and computes all key metrics required for the report.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class FinancialMetrics:
    # Period
    period_label: str          # "January 2024 – December 2024"
    start_date: str
    end_date: str
    period_months: int

    # Headline P&L
    total_revenue: float
    total_expenses: float
    net_profit: float
    profit_margin: float        # %

    # Liquidity
    monthly_burn_rate: float    # avg monthly net outflow (positive = burning)
    is_profitable: bool

    # Monthly series  (key = "YYYY-MM")
    monthly_revenue: Dict[str, float]
    monthly_expenses: Dict[str, float]
    monthly_profit: Dict[str, float]
    monthly_profit_margin: Dict[str, float]

    # Growth
    revenue_growth_mom: Dict[str, float]   # month -> % vs prior month
    expense_growth_mom: Dict[str, float]
    avg_revenue_growth: float
    revenue_cagr: float                    # annualised growth rate

    # Category breakdown
    expense_categories: Dict[str, float]   # category -> total
    revenue_categories: Dict[str, float]

    # Highlights
    best_revenue_month: Tuple[str, float]
    worst_revenue_month: Tuple[str, float]
    avg_monthly_revenue: float
    avg_monthly_expenses: float

    # Anomalies detected
    anomalies: List[str] = field(default_factory=list)

    # Raw data (not serialised to PDF/LLM — used for charts)
    raw_df: pd.DataFrame = field(default_factory=pd.DataFrame)


# ---------------------------------------------------------------------------
# Column name aliases (flexible ingestion)
# ---------------------------------------------------------------------------

_DATE_ALIASES = ["date", "transaction_date", "txn_date", "period", "month"]
_AMOUNT_ALIASES = ["amount", "value", "total", "sum", "net", "price"]
_TYPE_ALIASES = ["type", "transaction_type", "txn_type", "kind", "flow"]
_CATEGORY_ALIASES = ["category", "cat", "segment", "department", "account"]
_DESC_ALIASES = ["description", "desc", "note", "memo", "name", "details"]


def _resolve_column(df: pd.DataFrame, aliases: List[str]) -> Optional[str]:
    for alias in aliases:
        for col in df.columns:
            if col.strip().lower() == alias:
                return col
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def load_and_process(csv_path_or_buffer) -> FinancialMetrics:
    """Load a CSV file or buffer and return computed FinancialMetrics."""

    df = pd.read_csv(csv_path_or_buffer)
    df.columns = [c.strip() for c in df.columns]

    # --- Resolve columns ---------------------------------------------------
    date_col = _resolve_column(df, _DATE_ALIASES)
    amount_col = _resolve_column(df, _AMOUNT_ALIASES)
    type_col = _resolve_column(df, _TYPE_ALIASES)
    category_col = _resolve_column(df, _CATEGORY_ALIASES)

    if not date_col:
        raise ValueError("Could not find a date column. Expected: date, transaction_date, period, month.")
    if not amount_col:
        raise ValueError("Could not find an amount column. Expected: amount, value, total.")

    # --- Parse & clean -----------------------------------------------------
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df[amount_col] = (
        df[amount_col]
        .astype(str)
        .str.replace(r"[$,€£\s]", "", regex=True)
        .astype(float)
        .abs()
    )
    df["_month"] = df[date_col].dt.to_period("M")

    # --- Classify revenue vs expense ---------------------------------------
    if type_col:
        rev_mask = df[type_col].str.lower().str.strip().isin(
            ["revenue", "income", "sales", "inflow", "credit", "in"]
        )
        exp_mask = ~rev_mask
    else:
        # No type column: positive = revenue, negative = expense (already abs'd above)
        # Fall back: assume all positive rows are revenue — caller must supply type col
        raise ValueError(
            "Could not find a transaction type column. "
            "Expected a column named 'type' with values like 'revenue' / 'expense'."
        )

    df["_is_revenue"] = rev_mask

    # --- Category ----------------------------------------------------------
    if category_col:
        df["_category"] = df[category_col].str.strip()
    else:
        df["_category"] = "Uncategorised"

    # --- Monthly aggregates ------------------------------------------------
    rev_df = df[df["_is_revenue"]].groupby("_month")[amount_col].sum()
    exp_df = df[~df["_is_revenue"]].groupby("_month")[amount_col].sum()

    all_months = sorted(set(rev_df.index) | set(exp_df.index))
    if not all_months:
        raise ValueError("No valid financial data found after parsing.")

    monthly_revenue: Dict[str, float] = {}
    monthly_expenses: Dict[str, float] = {}
    monthly_profit: Dict[str, float] = {}
    monthly_profit_margin: Dict[str, float] = {}

    for m in all_months:
        key = str(m)
        r = float(rev_df.get(m, 0.0))
        e = float(exp_df.get(m, 0.0))
        p = r - e
        monthly_revenue[key] = r
        monthly_expenses[key] = e
        monthly_profit[key] = p
        monthly_profit_margin[key] = (p / r * 100) if r > 0 else 0.0

    # --- Headline totals ---------------------------------------------------
    total_revenue = sum(monthly_revenue.values())
    total_expenses = sum(monthly_expenses.values())
    net_profit = total_revenue - total_expenses
    profit_margin = (net_profit / total_revenue * 100) if total_revenue > 0 else 0.0

    # --- Burn rate ---------------------------------------------------------
    net_flows = [monthly_profit[k] for k in sorted(monthly_profit)]
    avg_net = np.mean(net_flows)
    monthly_burn_rate = max(0.0, -float(avg_net))
    is_profitable = net_profit >= 0

    # --- Growth rates ------------------------------------------------------
    months_sorted = sorted(monthly_revenue.keys())
    revenue_growth_mom: Dict[str, float] = {}
    expense_growth_mom: Dict[str, float] = {}
    for i in range(1, len(months_sorted)):
        cur, prev = months_sorted[i], months_sorted[i - 1]
        prev_r = monthly_revenue.get(prev, 0)
        prev_e = monthly_expenses.get(prev, 0)
        revenue_growth_mom[cur] = (
            ((monthly_revenue[cur] - prev_r) / prev_r * 100) if prev_r else 0.0
        )
        expense_growth_mom[cur] = (
            ((monthly_expenses[cur] - prev_e) / prev_e * 100) if prev_e else 0.0
        )

    avg_revenue_growth = float(np.mean(list(revenue_growth_mom.values()))) if revenue_growth_mom else 0.0

    # Annualised CAGR
    n = len(months_sorted)
    if n > 1:
        first_r = monthly_revenue[months_sorted[0]]
        last_r = monthly_revenue[months_sorted[-1]]
        revenue_cagr = (
            ((last_r / first_r) ** (12 / (n - 1)) - 1) * 100
            if first_r > 0 else 0.0
        )
    else:
        revenue_cagr = 0.0

    # --- Category breakdown -----------------------------------------------
    expense_cats = (
        df[~df["_is_revenue"]]
        .groupby("_category")[amount_col]
        .sum()
        .sort_values(ascending=False)
    )
    revenue_cats = (
        df[df["_is_revenue"]]
        .groupby("_category")[amount_col]
        .sum()
        .sort_values(ascending=False)
    )
    expense_categories = {k: float(v) for k, v in expense_cats.items()}
    revenue_categories = {k: float(v) for k, v in revenue_cats.items()}

    # --- Best / worst months ----------------------------------------------
    best_month = max(monthly_revenue, key=monthly_revenue.get)
    worst_month = min(monthly_revenue, key=monthly_revenue.get)
    best_revenue_month = (best_month, monthly_revenue[best_month])
    worst_revenue_month = (worst_month, monthly_revenue[worst_month])

    avg_monthly_revenue = float(np.mean(list(monthly_revenue.values())))
    avg_monthly_expenses = float(np.mean(list(monthly_expenses.values())))

    # --- Period label ------------------------------------------------------
    start_dt = df[date_col].min()
    end_dt = df[date_col].max()
    start_date = start_dt.strftime("%B %Y")
    end_date = end_dt.strftime("%B %Y")
    period_label = f"{start_date} – {end_date}"
    period_months = n

    # --- Anomaly detection ------------------------------------------------
    anomalies: List[str] = []

    # Revenue drops > 10% MoM
    for month, growth in revenue_growth_mom.items():
        if growth < -10:
            anomalies.append(
                f"Revenue fell {abs(growth):.1f}% in {month} vs prior month."
            )

    # Expense spikes > 30% MoM
    for month, growth in expense_growth_mom.items():
        if growth > 30:
            anomalies.append(
                f"Expenses surged {growth:.1f}% in {month} vs prior month."
            )

    # Months where expenses exceed revenue by more than 30%
    for month in months_sorted:
        r = monthly_revenue.get(month, 0)
        e = monthly_expenses.get(month, 0)
        if r > 0 and e > r * 1.30:
            anomalies.append(
                f"Expense-to-revenue ratio exceeded 130% in {month} "
                f"(expenses: ${e:,.0f}, revenue: ${r:,.0f})."
            )

    # Single category dominating expenses (> 60%)
    if expense_categories:
        top_cat, top_val = next(iter(expense_categories.items()))
        if top_val / total_expenses > 0.60:
            anomalies.append(
                f"'{top_cat}' represents {top_val / total_expenses * 100:.1f}% of total expenses — "
                "high concentration risk."
            )

    # --- Return -----------------------------------------------------------
    return FinancialMetrics(
        period_label=period_label,
        start_date=start_date,
        end_date=end_date,
        period_months=period_months,
        total_revenue=total_revenue,
        total_expenses=total_expenses,
        net_profit=net_profit,
        profit_margin=profit_margin,
        monthly_burn_rate=monthly_burn_rate,
        is_profitable=is_profitable,
        monthly_revenue=monthly_revenue,
        monthly_expenses=monthly_expenses,
        monthly_profit=monthly_profit,
        monthly_profit_margin=monthly_profit_margin,
        revenue_growth_mom=revenue_growth_mom,
        expense_growth_mom=expense_growth_mom,
        avg_revenue_growth=avg_revenue_growth,
        revenue_cagr=revenue_cagr,
        expense_categories=expense_categories,
        revenue_categories=revenue_categories,
        best_revenue_month=best_revenue_month,
        worst_revenue_month=worst_revenue_month,
        avg_monthly_revenue=avg_monthly_revenue,
        avg_monthly_expenses=avg_monthly_expenses,
        anomalies=anomalies,
        raw_df=df,
    )
