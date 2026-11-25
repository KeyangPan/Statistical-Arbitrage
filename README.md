# Statistical-Arbitrage

A daily statistical arbitrage strategy in US equities, 2006 to 2026: buy stocks that have fallen
too far against their sector, short stocks that have risen too far, and wait for the gap to close.
The method is Avellaneda and Lee (2010), "Statistical Arbitrage in the U.S. Equities Market".

First version. The question it answers: how much is left of this strategy after 2006, after
realistic execution, and after trading costs.

**Short answer.** Before costs the strategy earns 4% to 6% per year with a Sharpe ratio of 0.5 to
0.7 and almost no market exposure. It replaces 13% of the portfolio every day, so it breaks even at
a trading cost of only 3 to 4 basis points per dollar traded. Most of its return is the plain
short-term reversal effect: after controlling for a simple 5-day reversal portfolio, the remaining
alpha is not significant.

## Method

**Universe.** At each month-end, US common stocks (one share class per company) with a close of at
least $5, ranked by market cap. Two versions: the largest 500 and the largest 1000. The list is
used for every trading day of the following month. Delisted stocks are included.

**Residual.** For stock i on day t, using the last 60 trading days:

1. Regress the stock's daily return on its sector's daily return: `r_i = alpha + beta * r_sector + epsilon`.
   The sector return is the equal-weighted return of the universe members of the same sector
   (11 sectors). The paper uses sector ETFs; some of them did not exist in 2006.
2. Add up the residuals: `X_k = epsilon_1 + ... + epsilon_k`. X is the "residual price": what the
   stock did beyond its sector.
3. Fit a mean-reverting model to X (an Ornstein-Uhlenbeck process; in discrete time an AR(1)):
   `X_{k+1} = a + b * X_k + zeta`. From it:
   - half-life = `ln(2) / -ln(b)`: the days it takes to close half of a gap,
   - equilibrium level `m = a / (1 - b)`,
   - typical distance from equilibrium `sigma_eq = sqrt(Var(zeta) / (1 - b^2))`.
4. **s-score** = `(X_today - m) / sigma_eq`. s = +2 means the stock is 2 standard deviations rich
   against its sector; s = -2 means cheap. As in the paper, m is first centred on the day's average.

**Trading rules** (the paper's thresholds, not tuned here):

| | Condition |
|---|---|
| Open a long position | s < -1.25 |
| Open a short position | s > +1.25 |
| Close a long position | s > -0.50 |
| Close a short position | s < +0.75 |
| Open only if | half-life under 20.8 days (mean-reversion time under 30 days) |
| Close also if | the stock leaves the universe or has a missing price |

**Portfolio.** Every open position is $1 of the stock, hedged with `beta` dollars of its sector
portfolio in the other direction. The sector portfolio is equal dollars in every universe member of
the sector, so the hedge is held in real stocks. All positions and hedges are added up stock by
stock and scaled to $1 long and $1 short in total. The portfolio is neutral to each sector's return
by construction; it is not exactly dollar-neutral.

**Execution.** The holdings are decided with the close of day t. Three assumptions on when they trade:

| Execution | Trade at | Comment |
|---|---|---|
| same close | the close of day t | optimistic: the signal uses that same close |
| **next open** | the open of day t+1 | **the main case below** |
| next close | the close of day t+1 | a full day late |

**Benchmark.** A plain reversal portfolio with the same universe and conventions: each day, long
the 10% of stocks with the lowest 5-day return in excess of their sector, short the 10% with the
highest, equal dollars. No regression and no thresholds.

**Costs.** Net return = gross return - dollars traded x cost - dollars short x borrowing fee.
Dollars traded are measured from yesterday's holdings after the day's price moves to today's target.
The cost per dollar traded is shown at 1, 2, 5 and 10 bp (1 bp = 0.01%): 1 to 2 bp is about the
half spread of a liquid large cap, 5 bp is the paper's assumption, 10 bp is what a very large
manager pays including price impact (Frazzini, Israel and Moskowitz 2018). Borrowing fee: 0.25% per
year in the top 500, 0.5% in the top 1000.

**t-stats.** "NW t-stat" is the Newey-West (1987) t-statistic, which allows for correlation between
nearby days (9 lags).

**Data.** Prices, market caps and sectors from Sharadar; daily factors from the Ken French data library.

**Backtest period: 2006-01-03 to 2026-10-30** (5,240 trading days).

## Results

### Before costs

| Universe | Strategy | Execution | Mean per year | Volatility | Sharpe | NW t-stat | Max drawdown | Market beta |
|---|---|---|---|---|---|---|---|---|
| top 500 | s-score | same close | 5.3% | 8.3% | 0.64 | 2.88 | -26% | 0.11 |
| | | **next open** | 4.2% | 8.0% | 0.53 | 2.32 | -25% | 0.09 |
| | | next close | 5.2% | 7.9% | 0.65 | 2.93 | -21% | 0.10 |
| top 500 | 5-day reversal | same close | 17.0% | 18.5% | 0.92 | 4.41 | -42% | 0.23 |
| | | **next open** | 15.7% | 18.6% | 0.84 | 3.93 | -40% | 0.16 |
| | | next close | 15.7% | 18.0% | 0.88 | 3.77 | -38% | 0.20 |
| top 1000 | s-score | same close | 7.2% | 8.4% | 0.85 | 3.81 | -24% | 0.12 |
| | | **next open** | 6.0% | 8.1% | 0.74 | 3.24 | -24% | 0.10 |
| | | next close | 6.6% | 8.0% | 0.83 | 3.66 | -20% | 0.10 |
| top 1000 | 5-day reversal | same close | 16.9% | 18.9% | 0.89 | 4.24 | -47% | 0.26 |
| | | **next open** | 16.0% | 19.0% | 0.84 | 3.83 | -46% | 0.18 |
| | | next close | 16.7% | 18.4% | 0.91 | 3.82 | -42% | 0.23 |

![Growth of $1 before costs, by execution](results/growth_by_execution.png)

- **The signal is real and it is slow.** Waiting a full day costs almost nothing (0.64 to 0.65 in
  the top 500). A gap takes about 5 days to half-close, so one day of delay matters little. In these
  large stocks the result is not made by the bid-ask bounce of the closing price.
- **The next open is the worst of the three.** Part of the reversal happens overnight, between the
  close and the next open, and a trade at the open misses it.
- **The plain reversal portfolio has the same Sharpe ratio or a higher one**, with twice the
  volatility (it holds only the 20% most extreme stocks and has no beta hedge).

### Positions

| | top 500 | top 1000 |
|---|---|---|
| Stocks with an s-score per day | 498 | 994 |
| Long positions per day | 94 | 186 |
| Short positions per day | 82 | 164 |
| Days a position stays open | 10.1 | 10.0 |
| Median half-life of the residual | 5.3 days | 5.4 days |
| Stocks with a half-life under 20.8 days | 99% | 99% |
| Portfolio replaced per day | 13.1% | 12.6% |

About a third of the universe is held at any time. The half-life filter of the paper removes
almost nothing: with a 60-day window nearly every residual looks mean-reverting.

![One stock, one year: s-score and positions](results/example_s_score.png)

### After costs (trade at the next open)

| Universe | Strategy | Cost per $ traded | Net mean per year | Net Sharpe | Net NW t-stat | Break-even cost |
|---|---|---|---|---|---|---|
| top 500 | s-score | 0 (gross) | 4.2% | 0.53 | 2.32 | 3.0 bp |
| | | 1 bp | 2.7% | 0.33 | 1.47 | |
| | | 2 bp | 1.4% | 0.17 | 0.74 | |
| | | 5 bp | -2.6% | -0.32 | -1.43 | |
| | | 10 bp | -9.2% | -1.14 | -5.09 | |
| top 1000 | s-score | 0 (gross) | 6.0% | 0.74 | 3.24 | 4.4 bp |
| | | 1 bp | 4.2% | 0.52 | 2.29 | |
| | | 2 bp | 3.0% | 0.37 | 1.61 | |
| | | 5 bp | -0.8% | -0.10 | -0.45 | |
| | | 10 bp | -7.2% | -0.88 | -3.90 | |
| top 500 | 5-day reversal | 0 (gross) | 15.7% | 0.84 | 3.93 | 3.8 bp |
| top 1000 | 5-day reversal | 0 (gross) | 16.0% | 0.84 | 3.83 | 3.9 bp |

Rows with a cost also pay the borrowing fee. "Break-even cost" is the cost per dollar traded at
which the net return is zero, after the borrowing fee. `results/costs.csv` has every row.

![Growth of $1 after costs](results/growth_after_costs.png)

- **The strategy trades about $130 a year for every $1 on each side**, so each basis point of cost
  takes about 1.3% per year.
- **It breaks even at 3 to 4 bp.** That is above the half spread of a liquid large cap and below
  the paper's 5 bp. At the 10 bp a very large manager pays it loses 7% to 9% per year. It can only
  work for a trader with very low costs and small size.
- The s-score rules trade a third as much as the plain reversal portfolio (13% against 40% per
  day), but they also earn a third as much: the break-even cost is about the same.

### Is it more than short-term reversal?

Regression of the strategy's daily return (next open, before costs) on daily factor returns:

| Universe | Factors | Alpha per year | Alpha NW t-stat | Slope on reversal factor | its t-stat | R² |
|---|---|---|---|---|---|---|
| top 500 | market + Ken French short-term reversal | 2.1% | 1.54 | 0.28 | 8.4 | 0.31 |
| top 500 | market + our 5-day reversal | -0.1% | -0.10 | 0.24 | 8.2 | 0.33 |
| top 1000 | market + Ken French short-term reversal | 3.6% | 2.68 | 0.31 | 7.5 | 0.36 |
| top 1000 | market + our 5-day reversal | 1.1% | 0.82 | 0.25 | 7.6 | 0.38 |

**Mostly not.** Against our own 5-day reversal portfolio the alpha is zero in the top 500 and 1.1%
per year (t = 0.8) in the top 1000. The s-score is a more careful way to measure "fell too far
against the sector", with lower volatility and turnover, but it does not find a different effect.

### Sub-periods and years (next open, before costs)

| Universe | Strategy | 2006-2015 Sharpe | 2016-2026 Sharpe |
|---|---|---|---|
| top 500 | s-score | 0.65 | 0.47 |
| top 500 | 5-day reversal | 1.03 | 0.75 |
| top 1000 | s-score | 0.83 | 0.71 |
| top 1000 | 5-day reversal | 1.06 | 0.74 |

![Return by year](results/yearly_returns.png)

- Both halves are positive; the second is weaker and more volatile.
- **The best years are the crises**: 2008 (+15% and +17%) and 2020 (+27% and +37%). The strategy
  provides liquidity, and liquidity is paid best when it is scarce. March 2020 also holds the
  largest daily loss.
- **The worst year is 2022** (-11% and -8%).

### Other windows and thresholds (top 1000, next open, before costs)

| Window | Open threshold | Mean per year | Sharpe | Replaced per day | Break-even cost |
|---|---|---|---|---|---|
| 40 days | 1.00 | 5.4% | 0.68 | 17.7% | 3.0 bp |
| | 1.25 | 5.3% | 0.64 | 16.9% | 3.1 bp |
| | 1.50 | 5.7% | 0.65 | 16.9% | 3.3 bp |
| | 2.00 | 6.5% | 0.67 | 17.8% | 3.6 bp |
| **60 days** | 1.00 | 5.3% | 0.68 | 13.4% | 3.9 bp |
| | **1.25** | 6.0% | 0.74 | 12.6% | 4.7 bp |
| | 1.50 | 6.4% | 0.74 | 12.4% | 5.1 bp |
| | 2.00 | 6.3% | 0.69 | 13.1% | 4.8 bp |
| 90 days | 1.00 | 4.9% | 0.62 | 10.5% | 4.6 bp |
| | 1.25 | 5.3% | 0.64 | 9.6% | 5.5 bp |
| | 1.50 | 5.4% | 0.63 | 9.3% | 5.8 bp |
| | 2.00 | 4.9% | 0.51 | 9.6% | 5.1 bp |

The break-even cost here ignores the borrowing fee. The Sharpe ratio is 0.5 to 0.75 for every
choice: the result does not hang on the paper's parameters, and no choice changes the conclusion.

## Checks against look-ahead

`uv run python -m stat_arb.checks`:

1. Cutting the data on 2015-06-30 and running again gives exactly the same s-scores, betas and
   holdings for that day as the full run.
2. Sharpe ratio of the holdings decided on day t against the close-to-close return of day t + lag:
   -18 and -15 for the two days the signal has already seen (the strategy buys what just fell),
   then 0.64, 0.65, 0.54, 0.38 and 0.12 for 1, 2, 3, 5 and 10 days ahead.

## Limits

- **Sectors are today's sectors**, not the sector each stock had at the time (Sharadar keeps only
  the latest value).
- **No delisting returns.** A stock that stops trading counts as a zero return from its last price.
- **The cost is the same for every stock and every year.** A real cost depends on the order's size
  against the stock's volume, and was higher in 2008 than today. There is no capacity estimate yet.
- **The hedge is traded in every stock of the sector.** In practice a sector ETF or a futures
  contract would be cheaper.
- **The open is one print.** Trading real size at the opening auction moves the price.
- The trading thresholds are the paper's. The table above shows other choices but nothing was
  optimised on this sample.

## Not done yet

- Trade less: wider bands, no trade on small changes of the target, a slower hedge.
- Factors from principal components instead of sectors (the paper's second version).
- Costs by order size and a capacity estimate.
- Pairs of single stocks inside one industry.

## Run it

```
uv sync
uv run python -m stat_arb.data        # once: build the daily price tables in cache/ (25 seconds)
uv run python -m stat_arb.backtest    # all tables and charts in results/ (25 seconds)
uv run python -m stat_arb.checks      # the two look-ahead checks
```

The data is read from `~/Quant/data` (set `QUANT_DATA_DIR` to use another copy). It is not part of
this repository.

| File | What it does |
|---|---|
| `data.py` | reads the archive; builds close-to-close and open-to-open returns |
| `universe.py` | the largest 500 or 1000 stocks at each month-end; who may be traded each day |
| `sscore.py` | sector returns, the 60-day regression, the AR(1) fit, the s-score |
| `strategy.py` | trading rules, hedged holdings, the reversal benchmark |
| `performance.py` | returns under each execution, costs, Sharpe, Newey-West, regressions |
| `backtest.py` | runs everything and writes `results/` |
| `checks.py` | look-ahead checks |

## References

- Avellaneda, M. and Lee, J.-H. (2010). Statistical arbitrage in the U.S. equities market. *Quantitative Finance* 10(7).
- Gatev, E., Goetzmann, W. and Rouwenhorst, K. G. (2006). Pairs trading: performance of a relative-value arbitrage rule. *Review of Financial Studies* 19(3).
- Frazzini, A., Israel, R. and Moskowitz, T. (2018). Trading costs. Working paper.
- D'Avolio, G. (2002). The market for borrowing stock. *Journal of Financial Economics* 66.
- Newey, W. and West, K. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3).

Data from Sharadar.com.
