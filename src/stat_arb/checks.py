"""Two checks that the backtest does not use information from the future.

Usage:
    uv run python -m stat_arb.checks
"""

import pandas as pd

from stat_arb.backtest import in_sample, prepare_universe, run_s_score_strategy
from stat_arb.data import load_price_table
from stat_arb.performance import summarize

CUT_DATE = pd.Timestamp("2015-06-30")


def main() -> None:
    inputs = prepare_universe(500, load_price_table("close_to_close"), load_price_table("open_to_open"))
    strategy = run_s_score_strategy(inputs)
    holdings, returns = strategy["holdings"], inputs["close_to_close"]

    # Check 1: cut the data at CUT_DATE and run again. The holdings decided on CUT_DATE must be
    # exactly the same: nothing after that day may have been used.
    cut_inputs = {
        name: (table.loc[:CUT_DATE] if isinstance(table, pd.DataFrame) else table) for name, table in inputs.items()
    }
    cut_strategy = run_s_score_strategy(cut_inputs)
    print(f"Check 1: largest difference on {CUT_DATE.date()} between the full run and a run that stops there")
    for name in ("s_score", "beta", "half_life", "holdings"):
        difference = (strategy[name].loc[CUT_DATE] - cut_strategy[name].loc[CUT_DATE]).abs().max()
        print(f"  {name:10s} {difference:.2e}")

    # Check 2: Sharpe ratio of the holdings decided on day t against the return of day t + lag.
    # Lag 0 and -1 are returns the signal has already seen: strongly negative, because the
    # strategy buys what just fell. Lag 1 onwards is the future: positive and fading.
    print("\nCheck 2: Sharpe ratio of holdings(t) x close-to-close return(t + lag), top 500")
    for lag in (-1, 0, 1, 2, 3, 5, 10, 20):
        shifted = in_sample((holdings.shift(lag) * returns).sum(axis=1))
        print(f"  lag {lag:>3}: {summarize(shifted)['Sharpe']:7.2f}")


if __name__ == "__main__":
    main()
