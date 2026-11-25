"""Estimate, for every stock and every day, how far its residual is from equilibrium (the "s-score").

Method of Avellaneda and Lee (2010), "Statistical Arbitrage in the U.S. Equities Market",
with a sector portfolio built from the universe in place of a sector ETF.

For stock i on day t, using the last WINDOW trading days (all known at the close of day t):

  1. Regress the stock's daily return on its sector's daily return:
         r_i = alpha + beta * r_sector + epsilon
  2. Add up the residuals:  X_k = epsilon_1 + ... + epsilon_k.   X is the "residual price":
     what the stock did beyond its sector. With an intercept, X_WINDOW = 0.
  3. Model X as mean-reverting (an Ornstein-Uhlenbeck process). In discrete time that is an AR(1):
         X_{k+1} = a + b * X_k + zeta
     b close to 0: X snaps back fast.  b close to 1: X wanders like a random walk.
         kappa     = -ln(b) * 252          speed of mean reversion, per year
         half-life = ln(2) / -ln(b)        days to close half of a gap
         m         = a / (1 - b)           equilibrium level of X
         sigma_eq  = sqrt(Var(zeta) / (1 - b^2))    typical distance of X from m
  4. s-score = (X_WINDOW - m) / sigma_eq = -m / sigma_eq.
     s = +2: the stock is 2 standard deviations rich against its sector; s = -2: cheap.
     Following the paper, m is first centred on the average m of the day's stocks.
"""

import numpy as np
import pandas as pd

WINDOW = 60  # trading days in the estimation window
TRADING_DAYS_PER_YEAR = 252


def build_sector_returns(returns: pd.DataFrame, membership: pd.DataFrame, sector_of: pd.Series) -> pd.DataFrame:
    """Return each sector's daily return (rows: date, columns: sector).

    The sector return of day t is the equal-weighted average return of the universe members
    of that sector on day t. A stock is part of its own sector's average (1 of 20 to 180 names).
    """
    member_returns = returns.where(membership)
    return member_returns.T.groupby(sector_of).mean().T


def estimate_s_scores(
    returns: pd.DataFrame,
    membership: pd.DataFrame,
    sector_of: pd.Series,
    window: int = WINDOW,
) -> dict[str, pd.DataFrame]:
    """Return wide tables (rows: date, columns: ticker) of s_score, beta, half_life.

    A stock gets values on day t only if it is in the universe on day t and has a return
    on every day of the window. half_life is missing when the AR(1) slope b is not in (0, 1).
    """
    sector_returns = build_sector_returns(returns, membership, sector_of)
    # factor[t, i] = the return of stock i's sector on day t
    factor = sector_returns[sector_of.reindex(returns.columns)].to_numpy()
    stock = returns.to_numpy()
    is_member = membership.to_numpy()

    n_days, n_stocks = stock.shape
    s_score = np.full((n_days, n_stocks), np.nan)
    beta = np.full((n_days, n_stocks), np.nan)
    half_life = np.full((n_days, n_stocks), np.nan)

    for t in range(window - 1, n_days):
        rows = slice(t - window + 1, t + 1)
        columns = np.flatnonzero(is_member[t])
        y = stock[rows][:, columns]
        x = factor[rows][:, columns]
        complete = ~np.isnan(y).any(axis=0) & ~np.isnan(x).any(axis=0)
        columns, y, x = columns[complete], y[:, complete], x[:, complete]

        # Step 1: one regression per column, r_i = alpha + beta * r_sector + epsilon.
        x_dev = x - x.mean(axis=0)
        y_dev = y - y.mean(axis=0)
        beta_t = (x_dev * y_dev).sum(axis=0) / (x_dev**2).sum(axis=0)
        epsilon = y_dev - beta_t * x_dev

        # Step 2: residual price X.
        residual_price = epsilon.cumsum(axis=0)

        # Step 3: AR(1), X_{k+1} = a + b * X_k + zeta.
        x_lag, x_next = residual_price[:-1], residual_price[1:]
        lag_dev = x_lag - x_lag.mean(axis=0)
        next_dev = x_next - x_next.mean(axis=0)
        b = (lag_dev * next_dev).sum(axis=0) / (lag_dev**2).sum(axis=0)
        a = x_next.mean(axis=0) - b * x_lag.mean(axis=0)
        zeta = next_dev - b * lag_dev
        variance_zeta = (zeta**2).sum(axis=0) / (window - 3)  # window-1 points, 2 parameters

        mean_reverting = (b > 0) & (b < 1)
        b = np.where(mean_reverting, b, np.nan)
        equilibrium = a / (1 - b)
        sigma_eq = np.sqrt(variance_zeta / (1 - b**2))

        # Step 4: s-score, with the equilibrium centred on the day's average.
        centred = equilibrium - np.nanmean(equilibrium)
        s_score[t, columns] = -centred / sigma_eq
        beta[t, columns] = beta_t
        half_life[t, columns] = np.log(2) / -np.log(b)

    def as_table(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=returns.index, columns=returns.columns)

    return {"s_score": as_table(s_score), "beta": as_table(beta), "half_life": as_table(half_life)}
