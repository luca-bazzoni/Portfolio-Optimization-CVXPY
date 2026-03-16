# Portfolio Optimization with CVXPY and VIX Regime Switching

This project implements a portfolio optimization framework in Python using **CVXPY**, combining classical **mean-variance optimization** with a **VIX-based regime detection model**.

## Objective

The goal is to compare different portfolio construction approaches and assess whether adapting the optimization parameters to market volatility regimes can improve out-of-sample performance.

## Universe

The portfolio is built on a diversified ETF universe including:

- DBC
- GLD
- IEF
- TLT
- SPY
- VEA
- IEMG

An equally weighted portfolio is used as a benchmark.

## Methodology

The project is structured in the following steps:

1. Download ETF price data using Yahoo Finance
2. Compute daily returns and benchmark equal-weighted portfolio returns
3. Download and smooth the **VIX index**
4. Classify market conditions into **low**, **medium**, and **high volatility regimes**
5. Implement portfolio optimization using **mean-variance optimization (MVO)** with CVXPY
6. Compare two portfolio strategies:
   - **Low Risk MVO (fixed parameters)**
   - **VIX-aware MVO**, where optimization parameters change depending on the current volatility regime
7. Run both **in-sample** and **out-of-sample** backtests with periodic rebalancing
8. Evaluate performance and risk metrics

## Risk and Performance Metrics

The project computes:

- Annualized return
- Annualized volatility
- Sharpe ratio
- Maximum drawdown
- Empirical CVaR (Expected Shortfall)

## Regime Switching Logic

The VIX is used as a market state indicator.

After smoothing with a 20-day moving average, volatility regimes are defined using quantiles:

- **Low volatility regime**
- **Medium volatility regime**
- **High volatility regime**

Each regime is associated with different portfolio optimization settings, such as:

- lookback window
- risk aversion parameter
- weight constraints
- leverage constraints
- concentration constraints

This allows the portfolio construction process to adapt dynamically to changing market conditions.

## Portfolio Strategies Compared

### 1. Equal Weight Benchmark
A simple equally weighted portfolio across all ETFs.

### 2. MVO Low Risk (Fixed)
A standard constrained mean-variance optimized portfolio using fixed parameters.

### 3. MVO VIX-aware
A dynamic mean-variance strategy where portfolio optimization parameters depend on the current VIX regime.

## Output

The script produces:

- cumulative performance charts
- drawdown analysis
- out-of-sample performance statistics
- portfolio weights over time
- comparison between portfolio weights and normalized VIX

## Main Insight

The project shows how volatility-sensitive portfolio construction can be implemented in practice. By adapting portfolio optimization settings to changes in the VIX regime, the model provides a simple framework to study how risk-aware allocation may respond differently across market environments.

## Tools Used

- Python
- NumPy
- Pandas
- CVXPY
- yfinance
- matplotlib
