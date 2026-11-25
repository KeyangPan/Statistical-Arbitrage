"""Turn s-scores into daily portfolio holdings.

Two portfolios are built with the same conventions, so they can be compared:
  - the s-score strategy (Avellaneda and Lee 2010),
  - a plain short-term reversal portfolio, as a benchmark.

Holdings tables are wide (rows: date, columns: ticker), in dollars, decided at the close of the
row's date. Each day they add up to $1 long and $1 short in total (gross exposure $2).
"""

import numpy as np
import pandas as pd

# Trading rules of the paper, in units of s-score.
OPEN_LONG = -1.25     # open a long position when s < -1.25 (cheap against its sector)
OPEN_SHORT = 1.25     # open a short position when s > +1.25 (rich)
CLOSE_LONG = -0.50    # close a long position when s > -0.50
CLOSE_SHORT = 0.75    # close a short position when s < +0.75

# Open a position only if the residual reverts fast enough: the paper asks for a mean-reversion
# time 1/kappa under 30 days (half the window), which is a half-life under 30 * ln(2) = 20.8 days.
MAX_HALF_LIFE_TO_OPEN = 30 * np.log(2)

GROSS_EXPOSURE = 2.0  # $1 long + $1 short


def build_positions(
    s_score: pd.DataFrame,
    half_life: pd.DataFrame,
    open_threshold: float = OPEN_SHORT,
) -> pd.DataFrame:
    """Return the position in each stock after the close of each day: +1 long, -1 short, 0 none.

    Each stock is followed through time:
      no position, s < -open_threshold and a fast half-life  ->  go long
      no position, s > +open_threshold and a fast half-life  ->  go short
      long  and s > CLOSE_LONG                               ->  close
      short and s < CLOSE_SHORT                              ->  close
      no s-score today (left the universe, missing price)    ->  close
    """
    s = s_score.to_numpy()
    fast = (half_life < MAX_HALF_LIFE_TO_OPEN).to_numpy()
    has_score = ~np.isnan(s)

    positions = np.zeros(s.shape)
    current = np.zeros(s.shape[1])
    for t in range(s.shape[0]):
        s_t = s[t]
        with np.errstate(invalid="ignore"):
            close_long = (current == 1) & (s_t > CLOSE_LONG)
            close_short = (current == -1) & (s_t < CLOSE_SHORT)
            open_long = (current == 0) & fast[t] & (s_t < -open_threshold)
            open_short = (current == 0) & fast[t] & (s_t > open_threshold)
        current[close_long | close_short | ~has_score[t]] = 0
        current[open_long] = 1
        current[open_short] = -1
        positions[t] = current
    return pd.DataFrame(positions, index=s_score.index, columns=s_score.columns)


def scale_to_gross(holdings: pd.DataFrame, gross: float = GROSS_EXPOSURE) -> pd.DataFrame:
    """Scale every day's holdings so that the absolute dollars add up to `gross`."""
    total = holdings.abs().sum(axis=1)
    return holdings.div(total.where(total > 0), axis=0).fillna(0.0) * gross


def build_hedged_holdings(
    positions: pd.DataFrame,
    beta: pd.DataFrame,
    membership: pd.DataFrame,
    sector_of: pd.Series,
) -> pd.DataFrame:
    """Return dollar holdings: every open position, hedged with its sector portfolio.

    A long position is +$1 of the stock and -$beta of its sector portfolio (a short position the
    opposite). The sector portfolio is equal dollars in every universe member of the sector, so
    the hedge is spread over real stocks. Adding everything up stock by stock:

        holding_j = position_j - (sum over open positions i in j's sector of position_i * beta_i) / n_sector

    Then the whole portfolio is scaled to $2 of gross exposure.
    """
    sectors = sector_of.reindex(positions.columns)
    hedge_dollars = (positions * beta).fillna(0.0).T.groupby(sectors).sum().T   # date x sector
    members_per_sector = membership.T.groupby(sectors).sum().T                  # date x sector

    hedge_per_member = (hedge_dollars / members_per_sector.where(members_per_sector > 0)).fillna(0.0)
    hedge = hedge_per_member[sectors].set_axis(positions.columns, axis=1).where(membership, 0.0)
    return scale_to_gross(positions - hedge)


def build_reversal_holdings(
    returns: pd.DataFrame,
    membership: pd.DataFrame,
    sector_of: pd.Series,
    lookback_days: int = 5,
    fraction: float = 0.1,
) -> pd.DataFrame:
    """Benchmark: buy the stocks that fell most against their sector, short those that rose most.

    Score on day t = -(sum of the last `lookback_days` daily returns in excess of the sector return).
    Long the top `fraction` of the universe by score, short the bottom `fraction`, equal dollars,
    $1 per side. No regression, no thresholds.
    """
    sectors = sector_of.reindex(returns.columns)
    member_returns = returns.where(membership)
    sector_returns = member_returns.T.groupby(sectors).mean().T
    excess = member_returns - sector_returns[sectors].set_axis(returns.columns, axis=1)

    score = -excess.rolling(lookback_days, min_periods=lookback_days).sum().where(membership)
    rank = score.rank(axis=1, pct=True)
    long_side = (rank > 1 - fraction).astype(float)
    short_side = (rank <= fraction).astype(float)
    long_dollars = long_side.div(long_side.sum(axis=1).where(lambda n: n > 0), axis=0).fillna(0.0)
    short_dollars = short_side.div(short_side.sum(axis=1).where(lambda n: n > 0), axis=0).fillna(0.0)
    return long_dollars - short_dollars
