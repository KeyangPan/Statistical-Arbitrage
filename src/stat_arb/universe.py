"""The stock universe: the largest US common stocks, chosen again at every month-end.

A stock that is in the universe at the end of month m can be traded on every day of month m+1.

Usage:
    uv run python -m stat_arb.universe    # print a summary
"""

import pandas as pd

from stat_arb.data import FIRST_PRICE_DATE, load_common_stocks, load_price_table, load_table

MIN_PRICE = 5.0  # dollars; cheap stocks have wide bid-ask spreads, which look like mean reversion


def build_monthly_universe(n_stocks: int) -> pd.DataFrame:
    """Return one row per (month-end date, ticker): the `n_stocks` largest stocks at that month-end.

    At each month-end, using only that day's data:
      1. keep US common stocks with a sector (one share class per company),
      2. keep stocks with a market cap and a close of at least MIN_PRICE dollars,
      3. rank by market cap and keep the largest `n_stocks`.

    Columns: date, ticker, sector, marketcap (USD millions), rank (1 = largest).
    """
    common_stocks = load_common_stocks()
    price = load_price_table("price")
    trading_dates = price.index.to_series()
    month_ends = trading_dates.groupby(trading_dates.dt.to_period("M")).max()

    marketcaps = load_table(
        "sharadar/daily",
        ["ticker", "date", "marketcap"],
        filters=[("date", ">=", pd.Timestamp(FIRST_PRICE_DATE).date())],
    )
    marketcaps = marketcaps[marketcaps["date"].isin(month_ends) & (marketcaps["marketcap"] > 0)]
    candidates = marketcaps.merge(common_stocks, on="ticker", how="inner")

    month_end_prices = price.loc[month_ends].stack().rename("price").reset_index()
    candidates = candidates.merge(month_end_prices, on=["date", "ticker"], how="inner")
    candidates = candidates[candidates["price"] >= MIN_PRICE]

    candidates["rank"] = candidates.groupby("date")["marketcap"].rank(ascending=False, method="first").astype(int)
    universe = candidates[candidates["rank"] <= n_stocks]
    return universe.sort_values(["date", "rank"]).reset_index(drop=True)[
        ["date", "ticker", "sector", "marketcap", "rank"]
    ]


def build_daily_membership(monthly_universe: pd.DataFrame, trading_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Return a True/False table (rows: trading date, columns: ticker): may the stock be traded that day?

    Day d uses the universe of the latest month-end strictly before d's month,
    so the list is always known before the day starts.
    """
    in_universe = monthly_universe.assign(member=True).pivot(index="date", columns="ticker", values="member")
    in_universe = in_universe.notna()

    # Month-end of month m -> label it with month m+1, the month in which it is used.
    in_universe.index = in_universe.index.to_period("M") + 1
    month_of_day = trading_dates.to_period("M")
    membership = in_universe.reindex(month_of_day, fill_value=False)
    membership.index = trading_dates
    membership.index.name = "date"
    return membership


if __name__ == "__main__":
    for size in (500, 1000):
        universe = build_monthly_universe(size)
        per_month = universe.groupby("date")
        print(f"\ntop {size}: {per_month.ngroups} month-ends, "
              f"{universe['date'].min().date()} to {universe['date'].max().date()}, "
              f"{universe['ticker'].nunique():,} distinct tickers")
        print("smallest market cap (USD millions), every 5th December:")
        smallest = per_month["marketcap"].min()
        print(smallest[smallest.index.month == 12].iloc[::5].round(0).to_string())
        print("stocks per sector at the latest month-end:")
        latest = universe[universe["date"] == universe["date"].max()]
        print(latest["sector"].value_counts().to_string())
