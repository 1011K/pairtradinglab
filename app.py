# Pairs Trading Lab — educational statistical analysis and hypothetical backtest.
# Install: python -m pip install "yfinance>=0.2.50" pandas numpy matplotlib statsmodels
# Run: python app.py

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.stattools import coint

# 1. Choose two stocks and a date range. Enter accepts the example.
a = input("Stock A [HDFCBANK.NS]: ").strip().upper() or "HDFCBANK.NS"
b = input("Stock B [ICICIBANK.NS]: ").strip().upper() or "ICICIBANK.NS"
start = input("Start date [2023-01-01]: ").strip() or "2023-01-01"
end = input("End date, exclusive [2026-01-01]: ").strip() or "2026-01-01"
formation_days = 252
initial_capital = float(input("Initial capital units [100000]: ").strip() or "100000")
fee_rate = float(input("Cost per leg turnover (%) [0.10]: ").strip() or "0.10") / 100
borrow_rate = float(input("Annual short borrowing cost (%) [3]: ").strip() or "3") / 100
if not all(np.isfinite(v) for v in [initial_capital, fee_rate, borrow_rate]) or initial_capital <= 0 or not 0 <= fee_rate < 1 or not 0 <= borrow_rate < 1:
    raise ValueError("Capital must be positive; costs must be between 0 and 100 percent.")

if a == b:
    raise ValueError("Choose two different tickers.")
if pd.Timestamp(start) >= pd.Timestamp(end):
    raise ValueError("Start date must be before the end date.")

# 2. Download real daily adjusted closing prices, then align common dates.
prices = pd.DataFrame()
for stock in [a, b]:
    data = yf.download(stock, start=start, end=end, auto_adjust=True,
                       multi_level_index=False, progress=False)
    if data is None or data.empty:
        raise ValueError("No market data for " + stock)
    if isinstance(data.columns, pd.MultiIndex) or "Close" not in data.columns:
        raise ValueError("Unexpected price columns for " + stock)
    close = pd.to_numeric(data["Close"], errors="coerce")
    close.index = pd.to_datetime(close.index, errors="coerce")
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    close.index = close.index.normalize()
    if close.index.hasnans or close.index.has_duplicates:
        raise ValueError("Invalid or duplicated trading dates for " + stock)
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Invalid adjusted close for " + stock)
    prices = pd.concat([prices, close.rename(stock)], axis=1)

prices = prices.dropna().sort_index()
if len(prices) < formation_days + 20:
    raise ValueError("Need at least 272 common observations: 252 for formation, 20 for evaluation.")

# 3. Correlation: do daily returns move together?
returns = prices.pct_change(fill_method=None).dropna()
train_returns = returns.iloc[:formation_days - 1]
test_returns = returns.iloc[formation_days:]
if (train_returns.std() < 1e-10).any():
    raise ValueError("Formation returns need variation for both stocks.")
corr = train_returns[a].corr(train_returns[b])
test_corr = test_returns[a].corr(test_returns[b])

# 4. CFA regression: log(A) = intercept + beta * log(B).
logs = np.log(prices)
formation = logs.iloc[:formation_days]
x = formation[b]
y = formation[a]
if (formation.std() < 1e-10).any():
    raise ValueError("Both formation price series need variation.")
beta = x.cov(y) / x.var()
intercept = y.mean() - beta * x.mean()

# The spread measures how far A is from the fitted log-price relationship.
# All parameters are estimated on the formation period only.
spread = logs[a] - (intercept + beta * logs[b])
mean = spread.iloc[:formation_days].mean()
deviation = spread.iloc[:formation_days].std()
if not np.isfinite(deviation) or deviation < 1e-10:
    raise ValueError("Spread has insufficient variation.")
z = (spread - mean) / deviation
evaluation = z.iloc[formation_days:]
cutoff = formation.index[-1]

# 5. Engle-Granger: evidence for a long-run relationship in formation only.
# This exploratory test assumes both log-price series are I(1).
statistic, p_value, _ = coint(y, x, trend="c", autolag="aic")
if not np.isfinite(statistic) or not np.isfinite(p_value):
    result = "Test inconclusive"
elif p_value < 0.05:
    result = "Evidence of cointegration"
else:
    result = "Insufficient evidence of cointegration"

# 6. Holdout observations: does an extreme spread revisit its historical mean?
# An episode starts at |Z| >= 2 and ends at the first crossing/touch of zero.
# Only one episode can be open. These are observations, not orders or P&L.
starts = []
ends = []
durations = []
direction = 0
for i, value in enumerate(evaluation):
    if direction == 0:
        if abs(value) >= 2:
            starts.append(i)
            direction = 1 if value > 0 else -1
    elif direction * value <= 0:
        ends.append(i)
        durations.append(i - starts[-1])
        direction = 0

unresolved = len(starts) - len(ends)
median_days = str(round(float(np.median(durations)), 1)) if durations else "N/A"

# 7. Print a useful result, not just two graphs.
print("\nPAIR:", a, "vs", b)
print("Formation:", formation.index[0].date(), "to", cutoff.date())
print("Evaluation:", evaluation.index[0].date(), "to", evaluation.index[-1].date())
print("Observations:", len(prices), "| formation:", len(formation), "| holdout:", len(evaluation))
print("Formation return correlation:", round(corr, 3))
print("Holdout return correlation:", round(test_corr, 3))
print("Log-price regression beta:", round(beta, 4))
print("Intercept:", round(intercept, 4))
print("Formation cointegration p-value:", round(p_value, 4), "|", result)
print("Latest holdout Z-score:", round(evaluation.iloc[-1], 2))
print("Holdout spread mean shift (formation SD units):", round(evaluation.mean(), 2))
print("Holdout extreme episodes:", len(starts), "| mean crossings:", len(ends), "| unresolved:", unresolved)
print("Median observations to mean crossing (completed episodes only):", median_days)
print("Exploratory formation and holdout diagnostics; the separate rolling simulation follows.")

# 8. Rolling model: every signal uses only prices known at that close.
# The p-value comes from ordinary Engle-Granger, not a minimized t-statistic.
# Same log-price model as above; the implied price is not intrinsic value.
signals = pd.DataFrame(index=prices.index)
signals["Signal"] = 0
signals["Rolling p-value"] = np.nan
signals["Rolling t-stat"] = np.nan
signals["Implied A"] = np.nan
signals["Rolling beta"] = np.nan
print("\nEstimating rolling models. This can take a minute...")
for i in range(formation_days - 1, len(prices) - 1):
    window = logs.iloc[i - formation_days + 1:i + 1]
    x = window[b]
    y = window[a]
    if (window.std() < 1e-10).any():
        continue
    slope = x.cov(y) / x.var()
    constant = y.mean() - slope * x.mean()
    equilibrium = constant + slope * x.iloc[-1]
    residual = y.iloc[-1] - equilibrium
    # Nearly perfect fits make the residual test unreliable.
    residuals = y - (constant + slope * x)
    if residuals.std() < 1e-10:
        continue
    t_stat, p, _ = coint(y, x, trend="c", autolag="aic")
    date = window.index[-1]
    signals.loc[date, ["Rolling p-value", "Rolling t-stat", "Implied A", "Rolling beta"]] = [
        p, t_stat, np.exp(equilibrium), slope]
    if np.isfinite(t_stat) and np.isfinite(p) and p < .05 and slope > 0:
        # Positive beta filter: only model same-direction long-run relationships.
        # A above fitted price -> short A / long B; below -> reverse.
        signals.loc[date, "Signal"] = -int(np.sign(residual))

# 9. Simulate two hypothetical equal-notional legs. The signal at close t
# is executed at the NEXT available common close, not retroactively at t.
# Prices are adjusted historical proxies, not actual fills.
# Mark existing positions to market, pay borrowing, then rebalance.
def simulate(cost_rate, borrow_rate):
    equity = initial_capital
    holdings = np.zeros(2)  # signed position values, not shares
    rows = []
    for i in range(formation_days, len(prices)):
        date = prices.index[i]
        old_holdings = holdings.copy()
        day_returns = prices.iloc[i].to_numpy() / prices.iloc[i-1].to_numpy() - 1
        previous_equity = equity
        pnl = float(np.dot(old_holdings, day_returns))
        calendar_days = (date - prices.index[i-1]).days
        borrow = float(np.maximum(-old_holdings, 0).sum()) * borrow_rate * calendar_days / 365
        equity += pnl - borrow
        if equity <= 0:
            raise ValueError("Hypothetical equity depleted; cannot continue simulation.")
        # Existing positions drift in value before the next rebalance.
        marked = old_holdings * (1 + day_returns)
        direction = int(signals["Signal"].iloc[i-1])
        if i == len(prices) - 1:
            direction = 0  # liquidate at final close; no new positions
        holdings = equity * .5 * np.array([direction, -direction])
        turnover = float(np.abs(holdings - marked).sum())
        fee = turnover * cost_rate
        equity -= fee
        if equity <= 0:
            raise ValueError("Hypothetical equity depleted after costs.")
        rows.append({"Date": date, "Signal date": prices.index[i-1],
                     "Position": direction, "Equity": equity,
                     "Return": equity / previous_equity - 1,
                     "Market P&L": pnl, "Turnover": turnover,
                     "Trading cost": fee, "Borrow cost": borrow})
    return pd.DataFrame(rows).set_index("Date")

# Gross and net use the same signals, with separate capital paths.
gross = simulate(0.0, 0.0)
net = simulate(fee_rate, borrow_rate)
trade_log = net.copy()
# These values refer to the signal date, not the later execution date.
model_dates = trade_log["Signal date"]
trade_log["Actual A"] = prices[a].reindex(model_dates).to_numpy()
for column in ["Implied A", "Rolling beta", "Rolling t-stat", "Rolling p-value"]:
    trade_log[column] = signals[column].reindex(model_dates).to_numpy()
trade_log["Gross return %"] = gross["Return"] * 100
trade_log["Net return %"] = net["Return"] * 100
trade_log["Cumulative net %"] = (net["Equity"] / initial_capital - 1) * 100
trade_log["Position"] = net["Position"].map({
    1: "Long A / Short B", -1: "Short A / Long B", 0: "Cash"})
gross_return = 100 * (gross["Equity"].iloc[-1] / initial_capital - 1)
net_return = 100 * (net["Equity"].iloc[-1] / initial_capital - 1)
net_curve = pd.concat([pd.Series([initial_capital], index=[cutoff]), net["Equity"]])
drawdown = net_curve / net_curve.cummax() - 1
print("\nHYPOTHETICAL DAILY SIMULATION | A =", a, "| B =", b)
print("Position is the holding after the execution close; the day's return is from the preceding holding.")
print(trade_log[["Signal date", "Position", "Actual A", "Implied A", "Rolling beta",
                 "Rolling t-stat", "Rolling p-value", "Gross return %", "Net return %",
                 "Trading cost", "Borrow cost", "Equity", "Cumulative net %"]].round(3).to_string())
print("\nGross return:", round(gross_return, 2), "%")
print("Net return:", round(net_return, 2), "%")
print("Maximum net drawdown:", round(100 * drawdown.min(), 2), "%")
print("Net ending equity:", round(net["Equity"].iloc[-1], 2))
print("Total transaction / borrow costs:", round(net["Trading cost"].sum(), 2),
      "/", round(net["Borrow cost"].sum(), 2))
print("Rebalance days:", int((net["Turnover"] > 1e-8).sum()))
print("Hypothetical exposures only. Actual short access, margin and fills not verified.")

# 10. One window: diagnostics and simulated results.
blue, orange, green = "#2563eb", "#d97706", "#16803c"
fig = plt.figure(figsize=(15, 10), layout="constrained")
grid = fig.add_gridspec(3, 2, width_ratios=[1.65, 1], height_ratios=[1, 1.15, 1])
ax_price = fig.add_subplot(grid[0, 0])
ax_returns = fig.add_subplot(grid[0, 1])
ax_z = fig.add_subplot(grid[1, 0])
ax_summary = fig.add_subplot(grid[1, 1])
ax_equity = fig.add_subplot(grid[2, 0])
ax_roll = fig.add_subplot(grid[2, 1])
fig.suptitle(f"Pairs Trading Lab  |  {a} vs {b}", fontsize=17, weight="bold")

rebased = prices.div(prices.iloc[0]) * 100
ax_price.plot(rebased.index, rebased[a], color=blue, label=a)
ax_price.plot(rebased.index, rebased[b], color=orange, label=b)
ax_price.axvline(cutoff, color="gray", linestyle="--", linewidth=1)
ax_price.set(title="1. Relative performance (both start at 100)", ylabel="Rebased adjusted price")
ax_price.legend(loc="best", fontsize=8)
ax_price.grid(alpha=.2)

ax_returns.scatter(train_returns[b] * 100, train_returns[a] * 100,
                   s=12, alpha=.45, color=blue, edgecolors="none")
ax_returns.axhline(0, color="gray", linewidth=.6)
ax_returns.axvline(0, color="gray", linewidth=.6)
ax_returns.set(title=f"2. Formation return correlation: {corr:.2f}",
               xlabel=f"{b} return (%)", ylabel=f"{a} return (%)")
ax_returns.grid(alpha=.2)

# Grey is formation; blue is later data. Parameters never change after cutoff.
ax_z.plot(z.iloc[:formation_days], color="#94a3b8", label="Formation")
ax_z.plot(evaluation, color=blue, label="Holdout")
ax_z.axvline(cutoff, color="gray", linestyle="--", linewidth=1)
ax_z.axhline(0, color="#334155", linewidth=1)
for threshold in [-2, 2]:
    ax_z.axhline(threshold, color=orange, linestyle="--", linewidth=1)
if starts:
    ax_z.scatter(evaluation.index[starts], evaluation.iloc[starts],
                 color=orange, marker="o", s=34, zorder=3, label="Extreme episode")
if ends:
    ax_z.scatter(evaluation.index[ends], evaluation.iloc[ends],
                 color=green, marker="x", s=40, zorder=3, label="Mean crossing")
ax_z.set(title="3. Spread Z-score — did the relationship revert later?",
         ylabel="Formation standard deviations")
ax_z.legend(loc="best", fontsize=8)
ax_z.grid(alpha=.2)

ax_summary.axis("off")
ax_summary.set_title("4. Statistical assessment", loc="left", weight="bold")
summary = (
    f"{result}\nFormation p-value: {p_value:.4f} (5% threshold)\n\n"
    f"Formation / holdout returns correlation: {corr:.2f} / {test_corr:.2f}\n"
    f"Log-price beta: {beta:.3f}   |   Latest Z: {evaluation.iloc[-1]:.2f}\n"
    f"Holdout mean Z: {evaluation.mean():.2f}\n\n"
    f"Extreme episodes: {len(starts)}   |   Mean crossings: {len(ends)}\n"
    f"Unresolved at end: {unresolved}\n"
    f"Median time to crossing: {median_days} observations\n\n"
    f"Formation ends {cutoff.date()} | Holdout n = {len(evaluation)}\n"
    "These spread diagnostics are not executed trades."
)
ax_summary.text(0, .97, summary, va="top", fontsize=10, linespacing=1.38,
                transform=ax_summary.transAxes)
gross_curve = pd.concat([pd.Series([initial_capital], index=[cutoff]), gross["Equity"]])
ax_equity.plot(gross_curve.index, gross_curve, color=blue, label=f"Gross: {gross_return:.2f}%")
ax_equity.plot(net_curve.index, net_curve, color=orange, label=f"Net: {net_return:.2f}%")
ax_equity.axhline(initial_capital, color="gray", linewidth=.8, linestyle="--")
ax_equity.set(title="5. Hypothetical equity — before and after costs", ylabel="Capital units")
ax_equity.legend(loc="best", fontsize=8)
ax_equity.grid(alpha=.2)

ax_roll.plot(signals.index, signals["Rolling p-value"], color=blue, linewidth=1)
ax_roll.axhline(.05, color=orange, linestyle="--", linewidth=1, label="5% gate")
ax_roll.set(xlim=(cutoff, prices.index[-1]), ylim=(0, 1),
            title=f"6. Rolling cointegration | net drawdown {100*drawdown.min():.1f}%",
            ylabel="Exploratory p-value")
# Compact dates avoid overlapping labels on the narrow subplot.
date_ticks = mdates.AutoDateLocator(minticks=3, maxticks=7)
ax_roll.xaxis.set_major_locator(date_ticks)
ax_roll.xaxis.set_major_formatter(mdates.ConciseDateFormatter(date_ticks))
ax_roll.legend(loc="best", fontsize=8)
ax_roll.grid(alpha=.2)

fig.supxlabel("Adjusted closes via yfinance | Hypothetical, unverified short access | Same currency required",
              fontsize=9, color="#64748b")
plt.show()
