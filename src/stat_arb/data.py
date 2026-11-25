"""Read the shared data archive (~/Quant/data) and build the daily price tables.

All price tables are "wide": one row per trading date, one column per ticker.

Usage:
    uv run python -m stat_arb.data      # build the tables once and save them in cache/
"""

import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet

PROJECT_DIR = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_DIR / "cache"
RESULTS_DIR = PROJECT_DIR / "results"

# The shared archive is described in its own README. Set QUANT_DATA_DIR to use another copy.
DATA_DIR = Path(os.environ.get("QUANT_DATA_DIR", Path.home() / "Quant/data"))

# Prices are loaded from here on. The backtest starts in 2006; the earlier months fill the
# first 60-day estimation window.
FIRST_PRICE_DATE = "2005-01-01"

# Sharadar categories we keep. ADRs, Canadian stocks, preferred stock and funds are excluded.
# "Secondary Class" (GOOG next to GOOGL) is excluded so each company is counted once.
COMMON_STOCK_CATEGORIES = [
    "Domestic Common Stock",
    "Domestic Common Stock Primary Class",
]


def load_table(name: str, columns: list[str] | None = None, filters=None) -> pd.DataFrame:
    """Read one parquet file of the archive, for example load_table("sharadar/stocks", [...])."""
    arrow_table = pyarrow.parquet.read_table(DATA_DIR / f"{name}.parquet", columns=columns, filters=filters)
    # date_as_object=False gives pandas datetime columns instead of slow Python date objects.
    return arrow_table.to_pandas(date_as_object=False)


def load_common_stocks() -> pd.DataFrame:
    """Return one row per US common stock: ticker, sector.

    The sector is Sharadar's value on the download date, not a historical one.
    """
    tickers = load_table("sharadar/tickers", ["table", "ticker", "category", "sector"])
    is_stock = tickers["table"] == "SEP"
    is_common = tickers["category"].isin(COMMON_STOCK_CATEGORIES)
    has_sector = tickers["sector"].notna() & (tickers["sector"] != "")
    return tickers.loc[is_stock & is_common & has_sector, ["ticker", "sector"]].reset_index(drop=True)


def build_price_tables() -> dict[str, pd.DataFrame]:
    """Build the wide daily tables from Sharadar's `stocks` table and save them in cache/.

    close_to_close : total return from the previous close to today's close.
    open_to_open   : total return from today's open to the next trading day's open.
    price          : the unadjusted close (the price that actually traded), for price filters.
    dollar_volume  : close * volume, the dollars traded that day.

    Sharadar has no dividend-adjusted open, so we build one:
        adjusted open = open * (closeadj / close)     (the day's own adjustment factor)
    """
    common_tickers = load_common_stocks()["ticker"]
    prices = load_table(
        "sharadar/stocks",
        ["ticker", "date", "open", "close", "closeadj", "closeunadj", "volume"],
        filters=[("date", ">=", pd.Timestamp(FIRST_PRICE_DATE).date())],
    )
    prices = prices[prices["ticker"].isin(common_tickers)]

    # A zero or missing open or close is a data error; such a day gets no return.
    bad = (prices["open"] <= 0) | (prices["close"] <= 0) | (prices["closeadj"] <= 0)
    prices = prices[~bad.fillna(True)]

    prices["openadj"] = prices["open"] * prices["closeadj"] / prices["close"]
    prices["dollar_volume"] = prices["close"] * prices["volume"]

    def wide(column: str) -> pd.DataFrame:
        return prices.pivot(index="date", columns="ticker", values=column).sort_index()

    closeadj = wide("closeadj")
    openadj = wide("openadj")
    tables = {
        "close_to_close": closeadj / closeadj.shift(1) - 1,
        "open_to_open": openadj.shift(-1) / openadj - 1,
        "price": wide("closeunadj"),
        "dollar_volume": wide("dollar_volume"),
    }

    CACHE_DIR.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(CACHE_DIR / f"{name}.parquet")
        print(f"{name}: {table.shape[0]:,} days x {table.shape[1]:,} tickers")
    return tables


def load_price_table(name: str) -> pd.DataFrame:
    """Read one wide table from cache/ (build_price_tables() must have run once)."""
    path = CACHE_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `uv run python -m stat_arb.data` first")
    return pd.read_parquet(path)


def load_french_factors() -> pd.DataFrame:
    """Daily Fama-French factors (decimals). Index: date. Ends one to two months before the prices."""
    return load_table("french/factors_daily")


if __name__ == "__main__":
    build_price_tables()
