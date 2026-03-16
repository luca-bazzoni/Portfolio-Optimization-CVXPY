import yfinance as yf
from typing import Tuple
import numpy as np
import pandas as pd
import cvxpy
import datetime
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8")

# ----------------------------------------------------------
# 1. Download dati ETF e portafoglio equally weighted
# ----------------------------------------------------------

tickers = ['DBC', 'GLD', 'IEF', 'TLT', 'SPY', 'VEA', 'IEMG']

data = yf.download(tickers, period="15y")
data = data['Close'].dropna()

# rendimenti giornalieri
ret = data.pct_change().dropna()

# portafoglio equally weighted (benchmark)
n = len(tickers)
w_eq = np.ones(n) / n
port_ret_eq = ret @ w_eq

# grafico cumulative value dei singoli ETF
ax = (data.pct_change().fillna(0) + 1).cumprod().plot(figsize=(9, 4))
for line in ax.get_lines():
    if line.get_label() == "VEA":
        line.set_color("saddlebrown")
ax.legend()
plt.title("Cumulative price - ETFs")
plt.show()

# cumulative value del portafoglio equally weighted
((1 + port_ret_eq).cumprod()).plot(figsize=(9, 4))
plt.title("Equal-weight portfolio")
plt.show()

# ----------------------------------------------------------
# 2. VIX come indicatore di regime
# ----------------------------------------------------------

vix = yf.download("^VIX", start=data.index[0], end=data.index[-1])['Close']
vix = vix.reindex(data.index).ffill()

# media mobile 20 giorni per ridurre il rumore
vix_smoothed = vix.rolling(20).mean()

# calcolo i quantili separatamente (ignora NaN)
low_th  = vix_smoothed.quantile(0.2)
high_th = vix_smoothed.quantile(0.8)

def vix_regime(date) -> str:
    """
    Restituisce il regime del VIX (low/medium/high) alla data richiesta.
    Se la data non è un giorno di mercato, usa l'ultimo valore disponibile prima.
    """
    ts = pd.Timestamp(date)

    # prendo tutta la serie fino a quella data
    serie_fino_a_ts = vix_smoothed.loc[:ts]

    # se non c'è nessun valore disponibile → regime neutro
    if serie_fino_a_ts.empty:
        return "medium"

    # prendo SOLO l'ultimo valore valido (non-NaN) e lo trasformo in scalare float
    serie_fino_a_ts = serie_fino_a_ts.dropna()
    if serie_fino_a_ts.empty:
        return "medium"

    lvl = float(serie_fino_a_ts.iloc[-1])

    # ora lvl è uno scalare, quindi i confronti sotto sono ben definiti
    if lvl < float(low_th):
        return "low"
    elif lvl > float(high_th):
        return "high"
    else:
        return "medium"





# ----------------------------------------------------------
# 3. Funzioni di risk/return: Sharpe, volatilità, drawdown, CVaR
# ----------------------------------------------------------

def getMaxDrawDown(value_ts: pd.Series) -> pd.Series:
    """
    Calcola serie storica di drawdown a partire da una curva di valore cumulato.
    """
    peak = value_ts.cummax()
    dd = (value_ts - peak) / peak
    return dd


def empirical_cvar(port_ret: pd.Series, alpha: float = 0.95) -> float:
    """
    CVaR empirico (Expected Shortfall): media delle peggiori perdite.
    Restituisce un numero negativo (rischio di coda).
    """
    sorted_ret = np.sort(port_ret.values)
    index = int((1 - alpha) * len(sorted_ret))
    tail_losses = sorted_ret[:index]
    return tail_losses.mean()


def getRetStats(ret_ts: pd.Series,
                scale: int = 252,
                risk_free: float = 0.0,
                cvar_level: float = 0.95) -> dict:
    """
    Calcola principali misure di performance:
    rendimento annuo, volatilità annua, Sharpe, max drawdown, CVaR.
    """
    value = (1 + ret_ts.fillna(0)).cumprod()
    value = value / value.iloc[0]

    total_ret = value.iloc[-1] ** (scale / len(value)) - 1 - risk_free
    vol_std = ret_ts.std() * np.sqrt(scale)
    max_dd = getMaxDrawDown(value).min()
    cvar = empirical_cvar(ret_ts, alpha=cvar_level)

    stats = {
        "ann_return": total_ret,
        "ann_vol": vol_std,
        "sharpe": total_ret / (vol_std + 1e-8),
        "max_drawdown": max_dd,
        "cvar": cvar
    }
    return stats


def plotPerformance(ret_ts: pd.Series, title_prefix: str = ""):
    """
    Grafico del valore cumulato + drawdown, con statistiche nel titolo.
    """
    stats = getRetStats(ret_ts)
    value = (1 + ret_ts).cumprod()
    dd = getMaxDrawDown(value)

    ax = value.plot(figsize=(9, 4),
                    title=(f"{title_prefix}\n"
                           f"Sharpe={stats['sharpe']:.2f} | "
                           f"Ann.ret={stats['ann_return']:.2%} | "
                           f"Vol={stats['ann_vol']:.2%} | "
                           f"MaxDD={stats['max_drawdown']:.2%} | "
                           f"CVaR={stats['cvar']:.2%}"))
    dd.plot(ax=ax, secondary_y=True, alpha=0.4)
    ax.set_ylabel("Cumulative value")
    ax.right_ax.set_ylabel("Drawdown")
    plt.show()


# ----------------------------------------------------------
# 4. Mean-Variance Optimization (MVO) – base per strategia low risk
# ----------------------------------------------------------

def MVO(data: pd.DataFrame,
        mean_variance_lookback: int = 700,
        risk_lambda: float = 20.0,
        w_constraint: Tuple[float, float] = (0.0, 0.4),
        leverage_constraint: float = 1.0,
        w_norm2_constraint: float = 0.7):
    """
    MVO standard:
      max  w'µ  - risk_lambda * w'Σw
    soggetto a:
      somma(w)=1, limiti sui pesi, leverage L1 e norma L2.
    """

    sample_return = data[-mean_variance_lookback:].pct_change().dropna()
    mean_returns = sample_return.mean().values.reshape(-1, 1)
    cov_matrix = sample_return.cov().values
    num_sec = len(mean_returns)

    w = cvxpy.Variable((num_sec, 1))

    cov_param = cvxpy.Parameter(shape=cov_matrix.shape,
                                value=cov_matrix,
                                PSD=True)
    risk = cvxpy.quad_form(w, cov_param)

    exp_return = w.T @ mean_returns

    constraints = [cvxpy.sum(w) == 1]

    constraints += [w >= w_constraint[0], w <= w_constraint[1]]

    if leverage_constraint is not None:
        constraints += [cvxpy.norm(w, 1) <= leverage_constraint]

    if w_norm2_constraint is not None:
        constraints += [cvxpy.norm(w, 2) <= w_norm2_constraint]

    objective = cvxpy.Maximize(exp_return - risk_lambda * risk)

    problem = cvxpy.Problem(objective, constraints)
    problem.solve()

    if problem.status != cvxpy.OPTIMAL:
        raise RuntimeError(f"Optimization not successful: {problem.status}")

    return w.value.flatten()



config_by_regime = {
    "low": dict(
        mean_variance_lookback=200,
        risk_lambda=5,
        w_constraint=(0.0, 0.8),
        leverage_constraint=1.5,
        w_norm2_constraint=1.2
    ),
    "medium": dict(
        mean_variance_lookback=700,
        risk_lambda=20,
        w_constraint=(0.0, 0.4),
        leverage_constraint=1.0,
        w_norm2_constraint=0.7
    ),
    "high": dict(
        mean_variance_lookback=800,
        risk_lambda=60,
        w_constraint=(0.0, 0.15),
        leverage_constraint=1.0,
        w_norm2_constraint=0.5
    )
}

# per la strategia "low risk fissa" useremo i parametri del regime "medium"
config_lowrisk_fixed = config_by_regime["medium"]

# ----------------------------------------------------------
# 5. Test IN-SAMPLE della strategia LOW RISK fissa
# ----------------------------------------------------------

insample_end = datetime.date(2020, 1, 1)
insample_data = data[:insample_end]
insample_ret = insample_data.pct_change().dropna()

port_ret_eq_ins = port_ret_eq.loc[insample_ret.index]

w_lowrisk_ins = MVO(insample_data, **config_lowrisk_fixed)
w_lowrisk_series = pd.Series(w_lowrisk_ins, index=tickers)

print("=== Pesi strategia LOW RISK (in-sample, fixed params) ===")
print(w_lowrisk_series)
print("Somma pesi:", w_lowrisk_series.sum())

port_ret_lowrisk_ins = insample_ret @ w_lowrisk_ins

cum_eq_ins = (1 + port_ret_eq_ins).cumprod()
cum_low_ins = (1 + port_ret_lowrisk_ins).cumprod()

plt.figure(figsize=(9, 4))
plt.plot(cum_eq_ins, label="Equal Weight")
plt.plot(cum_low_ins, label="MVO Low Risk (fixed)")
plt.title("In-sample performance: EW vs MVO Low Risk (fixed)")
plt.legend()
plt.show()

print("\nIn-sample stats – Equal Weight:")
print(getRetStats(port_ret_eq_ins))
print("\nIn-sample stats – MVO Low Risk (fixed):")
print(getRetStats(port_ret_lowrisk_ins))


# ----------------------------------------------------------
# 6. Backtesting con/without VIX regimes
# ----------------------------------------------------------

def Backtesting(data: pd.DataFrame,
                optimizer_func,
                default_optimizer_kwargs: dict,
                rebalancing_dates,
                use_vix_regimes: bool = False,
                config_by_regime: dict | None = None):
    """
    Backtest generico:
    - ad ogni data di rebalance si usa la storia fino a quella data per
      ricalibrare il portafoglio (in-sample);
    - si applicano i pesi al periodo successivo (out-of-sample).
    Se use_vix_regimes=True, i parametri dipendono dal regime di VIX.
    """

    in_sample_result = []
    out_sample_result = []
    rebal_weights = []

    for i, reb_date in enumerate(rebalancing_dates):
        in_sample_data = data[:reb_date]

        if i + 1 < len(rebalancing_dates):
            next_date = rebalancing_dates[i + 1]
            out_sample_data = data[reb_date:next_date]
        else:
            out_sample_data = data[reb_date:]

        if use_vix_regimes and config_by_regime is not None:
            regime = vix_regime(reb_date)
            kwargs = config_by_regime[regime]
        else:
            kwargs = default_optimizer_kwargs

        w = optimizer_func(in_sample_data, **kwargs)
        rebal_weights.append(w)

        in_ret = in_sample_data.pct_change().ffill().dropna() @ w
        out_ret = out_sample_data.pct_change().ffill().dropna() @ w

        in_ret.name = "in_sample_pnl"
        out_ret.name = "out_sample_pnl"

        in_sample_result.append(in_ret)
        out_sample_result.append(out_ret)

    rebal_weights_df = pd.DataFrame(rebal_weights,
                                    index=rebalancing_dates,
                                    columns=data.columns)

    return pd.concat(in_sample_result), pd.concat(out_sample_result), rebal_weights_df


years = sorted(list(set(data.index.year)))
start_year = years[2]
end_year = years[-1]

rebal_dates = []
for y in range(start_year, end_year + 1):
    rebal_dates.append(datetime.date(y, 1, 1))
    rebal_dates.append(datetime.date(y, 7, 1))
# mantieni solo quelli dentro l'intervallo dei dati
rebal_dates = [d for d in rebal_dates if d >= data.index[0].date() and d <= data.index[-1].date()]
rebal_dates = sorted(list(set(rebal_dates)))


print("\nRebalancing dates:", rebal_dates)

# 6.1 Strategia MVO Low Risk con parametri fissi
in_low_fixed, out_low_fixed, w_low_fixed_df = Backtesting(
    data,
    optimizer_func=MVO,
    default_optimizer_kwargs=config_lowrisk_fixed,
    rebalancing_dates=rebal_dates,
    use_vix_regimes=False
)

print("\nMVO Low Risk (fixed params) – OUT-OF-SAMPLE stats:")
print(getRetStats(out_low_fixed))
plotPerformance(out_low_fixed, "MVO Low Risk (fixed) – Out-of-sample")

# --------- Grafico dei pesi nel tempo: MVO Low Risk (fixed) ---------
# taglio eventuali pesi negativi numerici a 0
w_low_fixed_df_pos = w_low_fixed_df.clip(lower=0)

plt.figure(figsize=(10, 5))
w_low_fixed_df_pos.plot(marker="o", linewidth=1.5)
plt.title("MVO Low Risk (fixed) – Evolution of portfolio weights")
plt.xlabel("Date")
plt.ylabel("Portfolio weight")
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.legend(loc="upper right", ncol=2)  # legenda su 2 colonne per leggibilità
plt.tight_layout()
plt.show()


# 6.2 Strategia MVO VIX-aware (parametri dipendono dal regime)
in_vix, out_vix, w_vix_df = Backtesting(
    data,
    optimizer_func=MVO,
    default_optimizer_kwargs=config_lowrisk_fixed,  # fallback
    rebalancing_dates=rebal_dates,
    use_vix_regimes=True,
    config_by_regime=config_by_regime
)

print("\nMVO VIX-aware – OUT-OF-SAMPLE stats:")
print(getRetStats(out_vix))
plotPerformance(out_vix, "MVO VIX-aware – Out-of-sample")

# --------- Grafico dei pesi nel tempo: MVO VIX-aware (line plot) ---------
# taglio eventuali pesi negativi numerici a 0
w_vix_df_pos = w_vix_df.clip(lower=0)

plt.figure(figsize=(10, 5))
w_vix_df_pos.plot(figsize=(10, 5), marker="o", linewidth=1.5)
plt.title("MVO VIX-aware – Evolution of portfolio weights")
plt.xlabel("Date")
plt.ylabel("Portfolio weight")
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.legend(loc="upper right", ncol=2)  # legenda su 2 colonne per leggere meglio
plt.tight_layout()
plt.show()




# 6.3 Benchmark Equal Weight sullo stesso periodo OOS
ew_ret_oos = port_ret_eq.loc[out_vix.index]

print("\nEqual Weight – OUT-OF-SAMPLE stats:")
print(getRetStats(ew_ret_oos))
plotPerformance(ew_ret_oos, "Equal Weight – Out-of-sample")

# ===============================================================
#  GRAFICO COMBINATO — VIX + Pesos del portafoglio
# ===============================================================

# 1) Allineo il VIX ai rebalancing dates
vix_aligned = vix.reindex(w_vix_df.index, method='ffill')

# 2) Normalizzo il VIX per poterlo plottare insieme ai pesi (0-1)
vix_norm = (vix_aligned - vix_aligned.min()) / (vix_aligned.max() - vix_aligned.min())

plt.figure(figsize=(14, 8))

# --- Plot pesi (line plot pulito) ---
for col in w_vix_df.columns:
    plt.plot(w_vix_df.index, w_vix_df[col], marker='o', linewidth=2, label=col)

# --- Plot VIX normalizzato (curva nera spessa) ---
plt.plot(w_vix_df.index, vix_norm, color="black", linewidth=3, linestyle='--', label="VIX (normalized)")

plt.title("Portfolio Weights vs VIX (normalized)", fontsize=18)
plt.xlabel("Date", fontsize=14)
plt.ylabel("Portfolio weights", fontsize=14)
plt.grid(alpha=0.25)
plt.legend(ncol=4, fontsize=10, loc="upper left")

plt.tight_layout()
plt.show()


# ----------------------------------------------------------
# Fine script: hai
# - benchmark EW
# - strategia MVO Low Risk (fissa)
# - strategia MVO VIX-aware (innovativa)
# con in-sample e out-of-sample + misure di rischio.
# ----------------------------------------------------------
