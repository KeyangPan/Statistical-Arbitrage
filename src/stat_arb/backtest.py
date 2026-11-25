"""Run the whole study and write the tables and charts in results/.

Usage:
    uv run python -m stat_arb.data        # once: build the price tables in cache/
    uv run python -m stat_arb.backtest    # about one minute
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

from stat_arb.data import RESULTS_DIR, load_french_factors, load_price_table
from stat_arb.performance import (
    EXECUTIONS,
    TRADING_DAYS_PER_YEAR,
    dollars_traded,
    net_returns,
    portfolio_returns,
    regress,
    summarize,
)
from stat_arb.sscore import WINDOW, estimate_s_scores
from stat_arb.strategy import (
    MAX_HALF_LIFE_TO_OPEN,
    OPEN_SHORT,
    build_hedged_holdings,
    build_positions,
    build_reversal_holdings,
)
from stat_arb.universe import build_daily_membership, build_monthly_universe

SAMPLE_START = "2006-01-01"
SAMPLE_END = "2026-10-31"          # the last complete month in the data
SUB_PERIODS = {"2006-2015": ("2006-01-01", "2015-12-31"), "2016-2026": ("2016-01-01", SAMPLE_END)}

UNIVERSE_SIZES = {"top 500": 500, "top 1000": 1000}

# The execution used wherever only one is shown: decide at the close, trade at the next open.
MAIN_EXECUTION = "next open"

# Trading cost per dollar traded, in basis points (1 bp = 0.01%). Several levels are shown,
# because the answer depends on who trades: about 1-2 bp is the half spread of a liquid
# large cap, 5 bp is the paper's assumption, 10 bp is what a very large manager pays
# including price impact (Frazzini, Israel and Moskowitz 2018).
COST_LEVELS_BPS = [0, 1, 2, 5, 10]
# Fee for borrowing the shorted stocks, % per year (D'Avolio 2002: most large stocks under 1%).
BORROW_FEE_PCT = {"top 500": 0.25, "top 1000": 0.5}

# Other choices of the two main parameters, to see how much the result depends on them.
SENSITIVITY_WINDOWS = [40, 60, 90]
SENSITIVITY_THRESHOLDS = [1.0, 1.25, 1.5, 2.0]


def in_sample(table):
    """Keep the rows of the backtest period."""
    return table.loc[SAMPLE_START:SAMPLE_END]


def prepare_universe(n_stocks: int, close_to_close: pd.DataFrame, open_to_open: pd.DataFrame) -> dict:
    """Collect what every step needs for one universe size, with the same tickers as columns."""
    monthly_universe = build_monthly_universe(n_stocks)
    tickers = sorted(monthly_universe["ticker"].unique())
    membership = build_daily_membership(monthly_universe, close_to_close.index)
    return {
        "close_to_close": close_to_close[tickers],
        "open_to_open": open_to_open[tickers],
        "membership": membership.reindex(columns=tickers, fill_value=False),
        "sector_of": monthly_universe.drop_duplicates("ticker").set_index("ticker")["sector"],
    }


def run_s_score_strategy(inputs: dict, window: int = WINDOW, open_threshold: float = OPEN_SHORT) -> dict:
    """Estimate s-scores, apply the trading rules, and build the hedged holdings."""
    estimates = estimate_s_scores(inputs["close_to_close"], inputs["membership"], inputs["sector_of"], window)
    positions = build_positions(estimates["s_score"], estimates["half_life"], open_threshold)
    holdings = build_hedged_holdings(positions, estimates["beta"], inputs["membership"], inputs["sector_of"])
    return {**estimates, "positions": positions, "holdings": holdings}


def gross_returns_by_execution(holdings: pd.DataFrame, inputs: dict) -> pd.DataFrame:
    """Daily gross return of one holdings table under each execution (columns)."""
    returns = {
        execution: portfolio_returns(holdings, inputs["close_to_close"], inputs["open_to_open"], execution)
        for execution in EXECUTIONS
    }
    return in_sample(pd.DataFrame(returns))


def describe_positions(strategy: dict) -> dict[str, float]:
    """How many positions are open, how long they last, how fast the residuals revert."""
    positions = in_sample(strategy["positions"])
    half_life = in_sample(strategy["half_life"])
    has_score = in_sample(strategy["s_score"]).notna()

    opened = (positions != 0) & (positions.shift(1).fillna(0) != positions)
    return {
        "stocks with an s-score per day": has_score.sum(axis=1).mean(),
        "long positions per day": (positions == 1).sum(axis=1).mean(),
        "short positions per day": (positions == -1).sum(axis=1).mean(),
        "days a position stays open": (positions != 0).sum().sum() / opened.sum().sum(),
        "median half-life, days": half_life.stack().median(),
        "% of stocks with a fast half-life": (half_life < MAX_HALF_LIFE_TO_OPEN).sum().sum() / has_score.sum().sum() * 100,
    }


def cost_table(gross: pd.Series, holdings: pd.DataFrame, inputs: dict, borrow_fee_pct: float) -> tuple[pd.DataFrame, dict]:
    """Net performance of the main execution at each cost level, and the daily net returns."""
    traded = dollars_traded(holdings, inputs["close_to_close"])
    shorted = holdings.clip(upper=0).abs().sum(axis=1)

    rows, daily = [], {}
    for cost_bps in COST_LEVELS_BPS:
        fee = 0.0 if cost_bps == 0 else borrow_fee_pct      # the 0 bp row is the gross return
        net = in_sample(net_returns(gross, traded, shorted, MAIN_EXECUTION, cost_bps, fee).reindex(gross.index))
        stats = summarize(net)
        rows.append({
            "cost bp per $ traded": cost_bps,
            "borrow fee % per year": fee,
            "net mean % per year": stats["mean % per year"],
            "net Sharpe": stats["Sharpe"],
            "net NW t-stat": stats["NW t-stat"],
            "net max drawdown %": stats["max drawdown %"],
        })
        daily[f"{cost_bps} bp"] = net

    traded_per_day = in_sample(traded).mean()
    borrow_per_day = in_sample(shorted).mean() * borrow_fee_pct / 100 / TRADING_DAYS_PER_YEAR
    extras = {
        # share of each $1 side replaced per day; buys and sells on both sides, so divide by 4
        "turnover % per day": traded_per_day / 4 * 100,
        "dollars traded per year per $1 a side": traded_per_day * TRADING_DAYS_PER_YEAR,
        "break-even cost bp": (gross.mean() - borrow_per_day) / traded_per_day * 1e4,
    }
    return pd.DataFrame(rows), {"daily": pd.DataFrame(daily), **extras}


def yearly_table(returns: pd.Series) -> pd.DataFrame:
    """Return and Sharpe ratio of each calendar year."""
    by_year = returns.groupby(returns.index.year)
    return pd.DataFrame({
        "return %": by_year.apply(lambda r: ((1 + r).prod() - 1) * 100),
        "Sharpe": by_year.apply(lambda r: r.mean() / r.std() * np.sqrt(TRADING_DAYS_PER_YEAR)),
    })


# ------------------------------------------------------------------ charts

def style_growth_axis(axis, title: str) -> None:
    axis.set_title(title)
    axis.set_yscale("log")
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axis.yaxis.set_minor_formatter(FormatStrFormatter("%.1f"))
    axis.set_ylabel("value of $1 (log scale)")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)


def plot_growth(panels: dict[str, pd.DataFrame], title: str, path) -> None:
    """One panel per key; each column of the table is one line: the compounded value of $1."""
    figure, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.2), squeeze=False)
    for axis, (name, returns) in zip(axes[0], panels.items()):
        (1 + returns).cumprod().plot(ax=axis, linewidth=1.2)
        style_growth_axis(axis, name)
    figure.suptitle(title + "   (Data from Sharadar.com)", fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_yearly(yearly: dict[str, pd.DataFrame], path) -> None:
    figure, axis = plt.subplots(figsize=(10, 4))
    pd.DataFrame({name: table["return %"] for name, table in yearly.items()}).plot.bar(ax=axis, width=0.8)
    axis.set_title(f"s-score strategy, return by year, before costs, trade at the {MAIN_EXECUTION}"
                   "   (Data from Sharadar.com)", fontsize=10)
    axis.set_ylabel("% per year")
    axis.grid(alpha=0.3, axis="y")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_example(strategy: dict, ticker: str, start: str, end: str, path) -> None:
    """One stock over one year: its s-score, the thresholds, and when the strategy held it."""
    s_score = strategy["s_score"].loc[start:end, ticker]
    position = strategy["positions"].loc[start:end, ticker]

    figure, axis = plt.subplots(figsize=(10, 4))
    s_score.plot(ax=axis, color="black", linewidth=1, label="s-score")
    for level, style in ((1.25, "--"), (-1.25, "--"), (0.75, ":"), (-0.5, ":")):
        axis.axhline(level, color="grey", linestyle=style, linewidth=0.8)
    axis.fill_between(s_score.index, -4, 4, where=(position == 1).to_numpy(), color="green", alpha=0.15, label="long")
    axis.fill_between(s_score.index, -4, 4, where=(position == -1).to_numpy(), color="red", alpha=0.15, label="short")
    axis.set_ylim(-4, 4)
    axis.set_title(f"{ticker}: s-score against its sector, and the positions taken"
                   "   (Data from Sharadar.com)", fontsize=10)
    axis.legend(fontsize=8, loc="upper right")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


# ------------------------------------------------------------------ main

def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    close_to_close = load_price_table("close_to_close")
    open_to_open = load_price_table("open_to_open")
    french = load_french_factors()
    market_excess = french["Mkt-RF"]

    summary_rows, cost_rows, position_rows, regression_rows, period_rows = [], [], [], [], []
    growth_panels, net_panels, yearly, daily_returns = {}, {}, {}, {}

    for universe_name, n_stocks in UNIVERSE_SIZES.items():
        print(f"{universe_name} ...")
        inputs = prepare_universe(n_stocks, close_to_close, open_to_open)
        strategy = run_s_score_strategy(inputs)
        reversal_holdings = build_reversal_holdings(
            inputs["close_to_close"], inputs["membership"], inputs["sector_of"]
        )

        gross = {
            "s-score": gross_returns_by_execution(strategy["holdings"], inputs),
            "5-day reversal": gross_returns_by_execution(reversal_holdings, inputs),
        }
        holdings = {"s-score": strategy["holdings"], "5-day reversal": reversal_holdings}

        # Table 1: gross performance under each execution.
        for strategy_name, table in gross.items():
            for execution in EXECUTIONS:
                summary_rows.append({
                    "universe": universe_name, "strategy": strategy_name, "execution": execution,
                    **summarize(table[execution], market_excess),
                })
                daily_returns[(universe_name, strategy_name, execution)] = table[execution]

        # Table 2: after costs, main execution.
        for strategy_name in gross:
            table, extras = cost_table(
                gross[strategy_name][MAIN_EXECUTION], holdings[strategy_name], inputs, BORROW_FEE_PCT[universe_name]
            )
            for row in table.to_dict("records"):
                cost_rows.append({
                    "universe": universe_name, "strategy": strategy_name, **row,
                    "turnover % per day": extras["turnover % per day"],
                    "break-even cost bp": extras["break-even cost bp"],
                })
            if strategy_name == "s-score":
                net_panels[universe_name] = extras["daily"]

        # Table 3: positions.
        position_rows.append({"universe": universe_name, **describe_positions(strategy)})

        # Table 4: is it more than the market and plain reversal?
        main_returns = gross["s-score"][MAIN_EXECUTION]
        factor_sets = {
            "market + Ken French short-term reversal": french[["Mkt-RF", "ST_Rev"]],
            "market + our 5-day reversal": pd.concat(
                [market_excess, gross["5-day reversal"][MAIN_EXECUTION].rename("5-day reversal")], axis=1
            ),
        }
        for factors_name, factors in factor_sets.items():
            regression_rows.append({
                "universe": universe_name, "factors": factors_name, **regress(main_returns, factors),
            })

        # Table 5: sub-periods and years.
        for period_name, (start, end) in SUB_PERIODS.items():
            for strategy_name in gross:
                period_rows.append({
                    "universe": universe_name, "strategy": strategy_name, "period": period_name,
                    **summarize(gross[strategy_name][MAIN_EXECUTION].loc[start:end], market_excess),
                })
        yearly[universe_name] = yearly_table(main_returns)
        growth_panels[universe_name] = gross["s-score"]

        if universe_name == "top 500":
            plot_example(strategy, "KO", "2018-01-01", "2018-12-31", RESULTS_DIR / "example_s_score.png")

    # Table 6: other windows and thresholds (top 1000, main execution, before costs).
    print("sensitivity ...")
    sensitivity_rows = []
    inputs = prepare_universe(UNIVERSE_SIZES["top 1000"], close_to_close, open_to_open)
    for window in SENSITIVITY_WINDOWS:
        estimates = estimate_s_scores(inputs["close_to_close"], inputs["membership"], inputs["sector_of"], window)
        for threshold in SENSITIVITY_THRESHOLDS:
            positions = build_positions(estimates["s_score"], estimates["half_life"], threshold)
            holdings_table = build_hedged_holdings(positions, estimates["beta"], inputs["membership"], inputs["sector_of"])
            returns = in_sample(portfolio_returns(
                holdings_table, inputs["close_to_close"], inputs["open_to_open"], MAIN_EXECUTION
            ))
            traded_per_day = in_sample(dollars_traded(holdings_table, inputs["close_to_close"])).mean()
            stats = summarize(returns)
            sensitivity_rows.append({
                "window days": window, "open threshold": threshold,
                "mean % per year": stats["mean % per year"], "Sharpe": stats["Sharpe"],
                "turnover % per day": traded_per_day / 4 * 100,
                "break-even cost bp (no borrow fee)": returns.mean() / traded_per_day * 1e4,
            })

    # ---- write everything
    tables = {
        "summary": pd.DataFrame(summary_rows),
        "costs": pd.DataFrame(cost_rows),
        "positions": pd.DataFrame(position_rows),
        "regressions": pd.DataFrame(regression_rows),
        "sub_periods": pd.DataFrame(period_rows),
        "sensitivity": pd.DataFrame(sensitivity_rows),
        "yearly": pd.concat(yearly, axis=1),
    }
    for name, table in tables.items():
        table.to_csv(RESULTS_DIR / f"{name}.csv", index=(name == "yearly"), float_format="%.4f")
    pd.DataFrame(daily_returns).to_csv(RESULTS_DIR / "daily_returns.csv", float_format="%.6f")

    plot_growth(growth_panels, "s-score strategy before costs, by execution", RESULTS_DIR / "growth_by_execution.png")
    plot_growth(net_panels, f"s-score strategy after costs (per $ traded), trade at the {MAIN_EXECUTION}",
                RESULTS_DIR / "growth_after_costs.png")
    plot_yearly(yearly, RESULTS_DIR / "yearly_returns.png")

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.2f}".format)
    for name in ("summary", "costs", "positions", "regressions", "sub_periods", "sensitivity", "yearly"):
        print(f"\n== {name} ==\n{tables[name].to_string()}")


if __name__ == "__main__":
    main()
