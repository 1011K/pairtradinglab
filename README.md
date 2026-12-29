# Pairs Trading Lab

The aim is to understand the program, not publish a sophisticated black box. This is a learning exercise separate from the original Streamlit research lab. It includes an explicitly hypothetical research backtest, not a claim of executable Indian-market performance.

## Run locally (Python 3.11 or 3.12 recommended)

Open the folder in VS Code. In an activated Python virtual environment:

```bash
python -m pip install "yfinance>=0.2.50" pandas numpy matplotlib statsmodels
python app.py
```

At the prompts, enter two Yahoo Finance tickers and dates, or press Enter for the examples. For Indian NSE stocks use the .NS suffix; for BSE use .BO. Try HDFCBANK.NS / ICICIBANK.NS, then TCS.NS / INFY.NS with the same dates. The end date is exclusive (2026-01-01 includes dates through 2025-12-31). The program runs all analyses in one window. Enter accepts the illustrative capital (100,000 units), per-leg turnover cost (0.10%) and annual borrowing cost (3%); these are configurable assumptions, not verified broker charges. Choose two securities in the same currency and with common market sessions. The terminal prints the actual results; close the window and run again to study another pair. No simulated prices or data files are bundled. Invalid prices and duplicate dates are rejected; unavailable dates are not filled. This project was developed with AI assistance. Use Yahoo data for authorized personal research; do not redistribute prices, figures or screenshots without appropriate rights.

## What the single figure shows

1. Rebased prices: context, not evidence of a tradable relationship.
2. Formation return correlation: strength of daily co-movement.
3. Spread Z-score: grey formation data and blue holdout data use the same frozen parameters. Orange markers are extreme episodes (absolute Z at least 2), green markers are subsequent touches or crossings of zero. One episode at a time; an episode still open at the end is unresolved.
4. Statistical assessment: formation cointegration p-value, correlations, beta, latest Z, holdout mean shift, and number of completed/unresolved episodes. Median time is measured in common observations and calculated only for completed episodes, so it is subject to censoring bias.

Panels 1–4 are retrospective descriptive observations, not entries/exits, win rates or investment returns. Panels 5–6 contain the separate rolling simulation and rolling p-values. A low formation p-value does not guarantee future convergence; a high p-value weakens the statistical case even if individual episodes cross zero. The 252 formation observations and minimum 20 holdout observations are learning defaults, not evidence of adequate statistical power. Holdout correlation uses returns entirely within the holdout, excluding the boundary return.

## Video guide, in original words

Source: [NEDL — Algorithmic trading in Python: Cointegration and pair trading](https://www.youtube.com/watch?v=jvZ0vuC9oJk), 13 March 2021. Open the description and choose Show transcript for the full original captions. The following is a topic guide, not a verbatim transcript or a reproduction of the presenter's code.

| Time | Subject |
|---|---|
| 1:08 | Installation |
| 2:00 | Library imports |
| 3:11 | Pair and input parameters |
| 6:00 | Price and return data |
| 10:05 | Cointegration model |
| 17:53 | Numerical optimisation |
| 22:12 | Model-based trading and fees |
| 29:45 | Evaluation charts |

The instructor uses US banks JPMorgan and Citigroup. Our exercise uses Indian banks as an example, with no claim that the pair is suitable for trading. The video uses rolling numerical optimisation of a price-level regression and a residual unit-root statistic. To make this exercise understandable and avoid claiming that an optimised test threshold is statistically calibrated, we instead fit one log-price OLS model on a historical formation sample, then evaluate a later sample. The separate rolling simulator below adapts the video’s trading idea, but uses ordinary log-price OLS and the standard Engle–Granger test instead of optimizing the unit-root statistic. Optimizing the statistic and applying its ordinary critical value would not preserve its usual significance interpretation.

## Section 1 — data and comparison

- `import yfinance as yf` accesses the price download library.
- `import pandas as pd` provides spreadsheet-like tables.
- `import numpy as np` provides numerical operations.
- `import matplotlib.pyplot as plt` plots charts.
- `a` and `b` store the two tickers entered in the terminal.
- `for stock in stocks:` repeats the download for each ticker.
- `yf.download(...)` retrieves prices. The adjusted closing price reflects provider corporate-action adjustments. It is not an order-execution price.
- `pd.concat(..., axis=1)` joins columns by date; `dropna()` removes dates without both closing prices, rather than inventing values.
- `pct_change()` computes the change from the previous common observation as a decimal. Missing trading dates can therefore produce a multi-day return.
- `corr()` produces the Pearson return correlation. The formation and later holdout correlations are reported separately.
- Rebase both prices to 100: divide each price by its first observed close, then multiply by 100. This shows comparable percentage performance, not rupee prices.

## Section 2 — CFA regression and Z-score

A regression is an equation linking variables. Here log(A) is the dependent variable and log(B) is the independent variable. The intercept is the constant and beta is the slope: the estimated elasticity of A's price with respect to B's price. It is not automatically a number of shares to short.

- `np.log(prices)` converts price levels to natural logarithms.
- `logs.iloc[:252]` selects the first 252 aligned observations for model estimation.
- `beta = x.cov(y) / x.var()` is the CFA ordinary least squares slope; `intercept = y.mean() - beta * x.mean()` is the intercept.
- Fitted value = intercept + beta * log(B).
- Spread = actual log(A) minus fitted log(A).
- The mean and sample standard deviation of the spread come only from the formation period.
- Z-score = (spread − historical mean) / historical standard deviation.
- `z.iloc[252:]` selects later observations that did not enter parameter estimation.
- +2 and −2 are visual reference levels, not automatic orders or probabilities of convergence.

If a spread is 0.08, its historical mean 0.02, and standard deviation 0.03, the illustrative z-score is 2. These are arithmetic example values, not market observations.

## Section 3 — cointegration

High return correlation alone does not establish a stable long-run relationship between stock price levels. Cointegration tests whether an estimated linear combination of individually nonstationary series is stationary. The Engle–Granger test used here assumes the inputs are I(1); a rigorous study would check integration orders and other diagnostics first.

- `coint(y, x)` reports a test statistic, p-value and critical values on the formation data.
- The null hypothesis is no cointegration. A p-value below 0.05 is evidence against that null under the model assumptions, not proof of profit.
- A larger p-value means the test failed to reject the null; it does not prove no relationship exists.
- If the test reports a non-finite statistic or p-value, no conclusion is drawn. Read the p-value printed by your own run. Provider revisions can change the results; this repository does not guarantee any particular output.

## Rolling strategy and hypothetical P&L (video chapters 6–9)

- Each close: use the last 252 common closes (including that close) for a fresh OLS regression and Engle–Granger test. The estimated log-price relationship is converted to an implied price, not an estimate of intrinsic value. Neither the signal nor model fit uses later observations.
- If the estimated slope is positive and the test gives a finite p-value below 5%, assign a direction from the sign of the residual. A positive residual means hypothetical short A / long B; a negative residual means the reverse; otherwise use cash. This is a deliberately simple research rule, not a recommendation. Repeated rolling p-values are exploratory, not a multiple-testing-adjusted discovery procedure; integration orders are not checked.
- The direction is executed at the **next common close**, then earns the subsequent close-to-close return. The first trade cannot earn the return that occurred before execution. Final close liquidates positions and charges costs. No missing future return is filled with zero.
- Allocate half of pre-transaction-cost equity to each signed leg (100% total gross notional; zero net notional at rebalancing before costs). This is an equal-notional rule, not beta-weighted or necessarily market-neutral. Position values drift with prices and are rebalanced at each close; adjusted prices proxy total-return exposures, not execution prices or share quantities.
- Daily mark-to-market P&L = previous signed position values × corresponding adjusted close returns. Transaction cost = rate × sum of absolute changes from marked position values to new target notionals, including entry, rebalancing, reversal and liquidation. Borrow cost = prior short notional × annual rate × calendar days / 365 (illustrative accrual).
- Gross and net paths use the same signal but independently compound their own equity. The terminal lists daily position after execution, signal-date actual and implied A prices, rolling beta, t-statistic, p-value, gross and net returns, costs, ending equity and cumulative net return. The chart compares the two equity curves and shows the evolving p-value, drawdown and research diagnostics. The comparison is not a guarantee of profit.
- A day with an unchanged signal can still incur rebalancing fees; unlike the video we charge turnover of both legs explicitly. No separate optimizer or copied video code is used.

## Important limitations

No real brokerage or short borrow agreement is assumed. Indian cash-market overnight shorting cannot be treated as available just because historical prices exist; this simulation does not establish an eligible instrument, margin, borrow, liquidity or executable fill. No real orders, intraday executions, exact statutory fee schedule, corporate-action reconciliation, financing of cash collateral, market impact, or survivorship controls. Percentage transaction costs approximate combined fees and slippage only; validate any prospective costs independently. A more rigorous test would require pre-specified pair selection, stationarity checks, walk-forward robustness, realistic funding/short mechanics and independent out-of-sample validation. The supplied video is a learning reference, not evidence of replicable returns. No market data or screenshots are bundled; obtain rights before distributing derived market-data visuals.
