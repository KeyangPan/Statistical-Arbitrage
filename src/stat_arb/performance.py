"""Profit and loss of a holdings table, trading costs, and summary statistics."""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252

# When are the holdings decided at the close of day t actually traded?
#   same close : at the close of day t itself. Optimistic: the signal uses that same close.
#   next open  : at the open of day t+1.
#   next close : at the close of day t+1, a full day later.
EXECUTIONS = ["same close", "next open", "next close"]


def portfolio_returns(
    holdings: pd.DataFrame,
    close_to_close: pd.DataFrame,
    open_to_open: pd.DataFrame,
    execution: str,
) -> pd.Series:
    """Return the daily gross return per $1 of capital on each side.

    holdings.loc[t] is decided at the close of day t. A missing stock return counts as zero
    (the stock stopped trading; there are no delisting returns in the data).

      same close: holdings of t earn the close-to-close return of day t+1.
      next open : holdings of t earn the return from the open of t+1 to the open of t+2.
                  It is booked on day t+1.
      next close: holdings of t earn the close-to-close return of day t+2.
    """
    if execution == "same close":
        held, stock_returns = holdings.shift(1), close_to_close
    elif execution == "next open":
        held, stock_returns = holdings.shift(1), open_to_open   # open_to_open[d] = open d -> open d+1
    elif execution == "next close":
        held, stock_returns = holdings.shift(2), close_to_close
    else:
        raise ValueError(f"unknown execution: {execution}")
    return (held * stock_returns.reindex_like(held)).sum(axis=1)


def dollars_traded(holdings: pd.DataFrame, close_to_close: pd.DataFrame) -> pd.Series:
    """Return the dollars bought plus sold to reach each day's holdings.

    Yesterday's holding of w dollars has become w * (1 + r) by today's close; we trade from
    there to today's target.
    """
    drifted = holdings.shift(1) * (1 + close_to_close.reindex_like(holdings).fillna(0.0))
    return (holdings - drifted.fillna(0.0)).abs().sum(axis=1)


def net_returns(
    gross: pd.Series,
    traded: pd.Series,
    shorted: pd.Series,
    execution: str,
    cost_bps: float,
    borrow_fee_pct: float,
) -> pd.Series:
    """Subtract trading costs and the fee for borrowing the shorted stocks.

    net = gross - dollars traded * cost_bps / 10,000 - dollars short * borrow_fee_pct / 100 / 252

    `traded` and `shorted` are indexed by the day the holdings were decided; they are moved to the
    day on which the return of those holdings is booked.
    """
    lag = 2 if execution == "next close" else 1
    trading_cost = traded.shift(lag).fillna(0.0) * cost_bps / 1e4
    borrow_cost = shorted.shift(lag).fillna(0.0) * borrow_fee_pct / 100 / TRADING_DAYS_PER_YEAR
    return gross - trading_cost - borrow_cost


def newey_west_lags(n_observations: int) -> int:
    """The usual rule for the number of lags: floor(4 * (T / 100)^(2/9))."""
    return int(np.floor(4 * (n_observations / 100) ** (2 / 9)))


def newey_west_t_stat(returns: pd.Series) -> float:
    """t-statistic of the mean that allows for correlation between nearby days (Newey and West 1987)."""
    values = returns.to_numpy()
    n = len(values)
    deviations = values - values.mean()
    lags = newey_west_lags(n)
    long_run_variance = (deviations**2).sum() / n
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        long_run_variance += 2 * weight * (deviations[lag:] * deviations[:-lag]).sum() / n
    return values.mean() / np.sqrt(long_run_variance / n)


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough loss of the compounded value of $1."""
    value = (1 + returns).cumprod()
    return (value / value.cummax() - 1).min()


def summarize(returns: pd.Series, market_excess: pd.Series | None = None) -> dict[str, float]:
    """Annual mean, volatility, Sharpe ratio, t-statistics, drawdown and (optionally) market beta."""
    mean, std, n = returns.mean(), returns.std(), len(returns)
    summary = {
        "mean % per year": mean * TRADING_DAYS_PER_YEAR * 100,
        "volatility % per year": std * np.sqrt(TRADING_DAYS_PER_YEAR) * 100,
        "Sharpe": mean / std * np.sqrt(TRADING_DAYS_PER_YEAR),
        "t-stat": mean / (std / np.sqrt(n)),
        "NW t-stat": newey_west_t_stat(returns),
        "max drawdown %": max_drawdown(returns) * 100,
    }
    if market_excess is not None:
        both = pd.concat([returns, market_excess], axis=1, join="inner").dropna()
        summary["market beta"] = both.iloc[:, 0].cov(both.iloc[:, 1]) / both.iloc[:, 1].var()
    return summary


def regress(returns: pd.Series, factors: pd.DataFrame) -> dict[str, float]:
    """OLS of daily returns on daily factor returns, with Newey-West standard errors.

    Returns the alpha (% per year) with its t-stat, each slope with its t-stat, and R^2.
    """
    data = pd.concat([returns.rename("y"), factors], axis=1, join="inner").dropna()
    y = data["y"].to_numpy()
    x = np.column_stack([np.ones(len(data)), data[factors.columns].to_numpy()])
    n = len(y)

    xtx_inverse = np.linalg.inv(x.T @ x)
    coefficients = xtx_inverse @ x.T @ y
    residuals = y - x @ coefficients

    # Newey-West covariance of the coefficients.
    moments = x * residuals[:, None]
    lags = newey_west_lags(n)
    middle = moments.T @ moments
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        cross = moments[lag:].T @ moments[:-lag]
        middle += weight * (cross + cross.T)
    covariance = xtx_inverse @ middle @ xtx_inverse
    t_stats = coefficients / np.sqrt(np.diag(covariance))

    result = {
        "alpha % per year": coefficients[0] * TRADING_DAYS_PER_YEAR * 100,
        "alpha NW t-stat": t_stats[0],
    }
    for name, slope, t_stat in zip(factors.columns, coefficients[1:], t_stats[1:]):
        result[f"slope on {name}"] = slope
        result[f"t-stat of {name}"] = t_stat
    result["R^2"] = 1 - residuals.var() / y.var()
    return result
