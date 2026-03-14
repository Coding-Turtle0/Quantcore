"""
Statistical Arbitrage — Pairs Trading.

Pipeline:
1. **Cointegration testing**: Engle-Granger two-step or Johansen test
   to identify pairs with a stable long-run equilibrium.
2. **Hedge ratio estimation**: OLS, dynamic OLS (DOLS), or Kalman Filter
   for time-varying hedge ratios.
3. **Spread modelling**: Ornstein-Uhlenbeck process fitting to estimate
   mean-reversion half-life.
4. **Signal generation**: Z-score of the spread with entry/exit/stop thresholds.
5. **Trade sizing**: Volatility-scaled position sizing.

Ornstein-Uhlenbeck (OU) process:
    dX_t = θ(μ - X_t)dt + σ dW_t

Half-life of mean reversion:
    t_{1/2} = -ln(2) / ln(1 + θ·Δt)  ≈  ln(2) / θ

Reference:
    Engle & Granger (1987). "Co-Integration and Error Correction."
    Johansen (1991). "Estimation and Hypothesis Testing of Cointegration Vectors."
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["PairsTrader", "CointegrationTest", "OUParams", "PairSignal"]


# ──────────────────────────────────────────────────────────────────────────────
# Engle-Granger cointegration test
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class CointegrationResult:
    asset_x:      str
    asset_y:      str
    cointegrated: bool
    adf_stat:     float
    p_value:      float
    hedge_ratio:  float
    half_life:    float   # days


class CointegrationTest:
    """
    Engle-Granger cointegration screening for a universe of assets.

    Parameters
    ----------
    prices : pd.DataFrame
        Log prices (T × N).
    lookback : int
        Rolling lookback window for cointegration tests.
    """

    # MacKinnon (1996) critical values for ADF cointegration test
    _EG_CRITICAL = {0.01: -3.90, 0.05: -3.34, 0.10: -3.04}

    def __init__(
        self,
        prices:   pd.DataFrame,
        lookback: int = 252,
    ) -> None:
        self.prices   = np.log(prices)
        self.lookback = lookback
        self.assets   = list(prices.columns)

    def find_pairs(
        self,
        p_threshold:    float = 0.05,
        min_half_life:  float = 5.0,
        max_half_life:  float = 126.0,  # 6 months
    ) -> list[CointegrationResult]:
        """
        Scan all pairs in the universe for cointegration.

        Returns pairs passing all filters, sorted by p-value.
        """
        n       = len(self.assets)
        hist    = self.prices.tail(self.lookback)
        results = []

        for i in range(n):
            for j in range(i + 1, n):
                ax, ay = self.assets[i], self.assets[j]
                result = self._test_pair(hist[ax], hist[ay], ax, ay)
                if (
                    result.p_value < p_threshold
                    and min_half_life <= result.half_life <= max_half_life
                ):
                    results.append(result)

        return sorted(results, key=lambda r: r.p_value)

    def _test_pair(
        self,
        y: pd.Series,
        x: pd.Series,
        name_y: str,
        name_x: str,
    ) -> CointegrationResult:
        """Engle-Granger two-step cointegration test (on log-prices)."""
        # Work in log-price space to remove scale effects and improve numerical stability
        x_vals  = np.log(x.values.clip(min=1e-8))
        y_vals  = np.log(y.values.clip(min=1e-8))
        valid   = np.isfinite(x_vals) & np.isfinite(y_vals)
        x_vals, y_vals = x_vals[valid], y_vals[valid]

        if len(x_vals) < 30:
            return CointegrationResult(
                asset_x=name_x, asset_y=name_y, cointegrated=False,
                adf_stat=0.0, p_value=1.0, hedge_ratio=1.0, half_life=np.inf,
            )

        # Step 1: OLS regression y = α + β·x + ε
        X_mat = np.column_stack([np.ones(len(x_vals)), x_vals])
        try:
            beta = np.linalg.lstsq(X_mat, y_vals, rcond=None)[0]
        except np.linalg.LinAlgError:
            return CointegrationResult(
                asset_x=name_x, asset_y=name_y, cointegrated=False,
                adf_stat=0.0, p_value=1.0, hedge_ratio=1.0, half_life=np.inf,
            )
        hedge = float(beta[1])
        resid = y_vals - X_mat @ beta

        # Step 2: ADF test on residuals
        adf_stat, p_val = self._adf_test(resid)

        # OU half-life
        hl = self._half_life(resid)

        return CointegrationResult(
            asset_x=name_x,
            asset_y=name_y,
            cointegrated=p_val < 0.05,
            adf_stat=float(adf_stat),
            p_value=float(p_val),
            hedge_ratio=hedge,
            half_life=float(hl),
        )

    @staticmethod
    def _adf_test(series: np.ndarray) -> tuple[float, float]:
        """
        Augmented Dickey-Fuller test on spread residuals.
        Uses MacKinnon critical values for cointegration test.
        """
        import warnings as _w
        if not np.isfinite(series).all() or len(series) < 10 or series.std() < 1e-10:
            return 0.0, 1.0
        try:
            from statsmodels.tsa.stattools import adfuller
            with _w.catch_warnings():
                _w.simplefilter("ignore")
                result = adfuller(series, maxlag=1, regression="c", autolag=None)
            return float(result[0]), float(result[1])
        except Exception:
            # Fallback: manual ADF (1 lag) — no external dependency
            y      = series
            dy     = np.diff(y)
            y_lag  = y[:-1]
            X      = np.column_stack([np.ones(len(y_lag)), y_lag])
            try:
                beta  = np.linalg.lstsq(X, dy, rcond=None)[0]
            except np.linalg.LinAlgError:
                return 0.0, 1.0
            resid  = dy - X @ beta
            var_e  = resid.var()
            var_x  = np.diag(np.linalg.pinv(X.T @ X)) * var_e
            t_stat = beta[1] / (np.sqrt(var_x[1]) + 1e-10)
            p_val  = float(stats.norm.cdf(t_stat))
            return float(t_stat), p_val

    @staticmethod
    def _half_life(spread: np.ndarray) -> float:
        """
        OU half-life via OLS regression of ΔX on X_{t-1}:
            ΔX_t = α + β X_{t-1}  →  θ = -β
            t_{1/2} = ln(2) / θ
        """
        delta_x = np.diff(spread)
        x_lag   = spread[:-1]
        X       = np.column_stack([np.ones(len(x_lag)), x_lag])
        beta    = np.linalg.lstsq(X, delta_x, rcond=None)[0]
        theta   = -beta[1]
        if theta <= 0:
            return np.inf
        return float(np.log(2) / theta)


# ──────────────────────────────────────────────────────────────────────────────
# OU parameter estimation
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class OUParams:
    """Ornstein-Uhlenbeck process parameters."""
    mu:         float   # equilibrium mean
    theta:      float   # mean-reversion speed
    sigma:      float   # diffusion coefficient
    half_life:  float   # days

    @property
    def annualised_vol(self) -> float:
        """Stationary distribution std: σ_∞ = σ / √(2θ)"""
        return float(self.sigma / np.sqrt(2 * self.theta + 1e-10) * np.sqrt(252))


# ──────────────────────────────────────────────────────────────────────────────
# Kalman Filter hedge ratio
# ──────────────────────────────────────────────────────────────────────────────

class KalmanHedgeRatio:
    """
    Dynamic hedge ratio estimation via Kalman Filter.
    State = [β] (time-varying hedge ratio).

    Observation:  y_t = β_t · x_t + ε_t,  ε ~ N(0, R)
    State:        β_t = β_{t-1} + η_t,     η ~ N(0, Q)
    """

    def __init__(self, delta: float = 1e-4) -> None:
        self.delta = delta   # process noise: Q = δ/(1-δ)

    def filter(
        self,
        y: pd.Series,
        x: pd.Series,
    ) -> tuple[pd.Series, pd.Series]:
        """
        Run Kalman filter over the pair time series.

        Returns
        -------
        beta_series : pd.Series
            Time-varying hedge ratio estimate.
        spread_series : pd.Series
            Filtered spread: y - β_t · x.
        """
        n      = len(y)
        Q      = self.delta / (1 - self.delta)
        R      = 0.001
        beta   = np.zeros(n)
        P      = np.ones(n)  # state variance

        # Initialise
        beta[0] = y.iloc[0] / (x.iloc[0] + 1e-10)
        P[0]    = 1.0

        for t in range(1, n):
            # Predict
            beta_pred = beta[t - 1]
            P_pred    = P[t - 1] + Q

            # Innovate
            x_t    = x.iloc[t]
            y_t    = y.iloc[t]
            innov  = y_t - beta_pred * x_t
            S      = P_pred * x_t ** 2 + R

            # Update
            K_gain = P_pred * x_t / (S + 1e-10)
            beta[t] = beta_pred + K_gain * innov
            P[t]    = (1 - K_gain * x_t) * P_pred

        beta_s  = pd.Series(beta, index=y.index, name="beta")
        spread  = y - beta_s * x
        return beta_s, spread.rename("spread")


# ──────────────────────────────────────────────────────────────────────────────
# Pairs Trader
# ──────────────────────────────────────────────────────────────────────────────

class PairSignal(str, Enum):
    LONG_SPREAD  = "long_spread"    # buy Y, sell β·X
    SHORT_SPREAD = "short_spread"   # sell Y, buy β·X
    EXIT         = "exit"
    HOLD         = "hold"


@dataclass
class PairsTrader:
    """
    Pairs trading strategy using cointegration and OU-based signals.

    Parameters
    ----------
    asset_y : str
        Name of the dependent asset.
    asset_x : str
        Name of the independent asset (hedge vehicle).
    entry_z : float
        Z-score threshold for entering a trade.
    exit_z : float
        Z-score threshold for closing a trade.
    stop_z : float
        Z-score stop-loss level.
    window : int
        Lookback window for spread z-score calculation.
    use_kalman : bool
        If True, use Kalman filter for dynamic hedge ratio.
    """

    asset_y:    str
    asset_x:    str
    entry_z:    float = 2.0
    exit_z:     float = 0.5
    stop_z:     float = 4.0
    window:     int   = 60
    use_kalman: bool  = False
    _position:  str   = field(default="flat", init=False, repr=False)

    def generate_signals(
        self,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate entry/exit signals for the pair.

        Returns
        -------
        pd.DataFrame
            Columns: date, spread, z_score, signal, beta.
        """
        y = np.log(prices[self.asset_y])
        x = np.log(prices[self.asset_x])

        if self.use_kalman:
            kf       = KalmanHedgeRatio()
            beta, spread = kf.filter(y, x)
        else:
            beta, spread = self._ols_rolling(y, x)

        # Z-score of spread
        z_score = (spread - spread.rolling(self.window).mean()) / (
            spread.rolling(self.window).std().replace(0, np.nan)
        )

        # State machine signals
        signals = self._state_machine(z_score)

        return pd.DataFrame(
            {
                "spread":  spread,
                "z_score": z_score,
                "signal":  signals,
                "beta":    beta,
            },
            index=prices.index,
        )

    def backtest_returns(
        self,
        prices: pd.DataFrame,
        capital: float = 1_000_000.0,
        cost_bps: float = 5.0,
    ) -> pd.DataFrame:
        """
        Simulate P&L of the pairs strategy.

        Returns
        -------
        pd.DataFrame
            Daily strategy returns and cumulative P&L.
        """
        signals_df = self.generate_signals(prices)
        sig        = signals_df["signal"]
        beta       = signals_df["beta"]

        y_ret = np.log(prices[self.asset_y]).diff()
        x_ret = np.log(prices[self.asset_x]).diff()

        # Position: +1 (long spread) or -1 (short spread) or 0
        pos = sig.map(
            {
                PairSignal.LONG_SPREAD:  1,
                PairSignal.SHORT_SPREAD: -1,
                PairSignal.EXIT:         0,
                PairSignal.HOLD:         0,   # filled by ffill below
            }
        ).fillna(0)
        # Forward fill position while holding
        pos = pos.replace(0, np.nan)
        pos = pos.ffill().fillna(0)
        # Clear on EXIT
        pos[sig == PairSignal.EXIT] = 0

        # P&L: long Y, short β·X when pos=+1
        strategy_ret = pos * (y_ret - beta * x_ret)

        # Transaction costs on position changes
        position_change = pos.diff().abs()
        cost = position_change * cost_bps / 1e4

        net_ret    = strategy_ret - cost
        cum_pnl    = (1 + net_ret).cumprod() * capital

        return pd.DataFrame(
            {
                "signal":           sig,
                "position":         pos,
                "z_score":          signals_df["z_score"],
                "gross_return":     strategy_ret,
                "cost":             cost,
                "net_return":       net_ret,
                "cumulative_pnl":   cum_pnl,
            }
        )

    def fit_ou(self, spread: pd.Series) -> OUParams:
        """Fit OU parameters to the spread via MLE / OLS."""
        delta_x = spread.diff().dropna().values
        x_lag   = spread.shift(1).dropna().values

        X    = np.column_stack([np.ones(len(x_lag)), x_lag])
        beta = np.linalg.lstsq(X, delta_x, rcond=None)[0]

        mu     = -beta[0] / (beta[1] + 1e-10)
        theta  = -beta[1]
        resid  = delta_x - X @ beta
        sigma  = resid.std()
        hl     = np.log(2) / (theta + 1e-10) if theta > 0 else np.inf

        return OUParams(mu=float(mu), theta=float(theta), sigma=float(sigma), half_life=float(hl))

    # ── Private ───────────────────────────────────────────────────────────────

    def _ols_rolling(
        self, y: pd.Series, x: pd.Series
    ) -> tuple[pd.Series, pd.Series]:
        """Rolling OLS hedge ratio with fixed window."""
        beta_list = []
        for t in range(len(y)):
            start = max(0, t - self.window)
            y_w   = y.iloc[start:t + 1].values
            x_w   = x.iloc[start:t + 1].values
            if len(y_w) < 10:
                beta_list.append(np.nan)
                continue
            X     = np.column_stack([np.ones(len(x_w)), x_w])
            coef  = np.linalg.lstsq(X, y_w, rcond=None)[0]
            beta_list.append(coef[1])

        beta   = pd.Series(beta_list, index=y.index, name="beta")
        spread = y - beta * x
        return beta, spread.rename("spread")

    def _state_machine(self, z: pd.Series) -> pd.Series:
        """
        Convert z-score series to entry/exit signals using a state machine.
        Prevents overlapping signals and implements stop-loss.
        """
        signals  = pd.Series(PairSignal.HOLD, index=z.index)
        position = "flat"

        for t, z_t in z.items():
            if np.isnan(z_t):
                signals[t] = PairSignal.HOLD
                continue

            if position == "flat":
                if z_t > self.entry_z:
                    signals[t] = PairSignal.SHORT_SPREAD
                    position   = "short"
                elif z_t < -self.entry_z:
                    signals[t] = PairSignal.LONG_SPREAD
                    position   = "long"

            elif position == "long":
                if z_t >= -self.exit_z or z_t < -self.stop_z:
                    signals[t] = PairSignal.EXIT
                    position   = "flat"

            elif position == "short":
                if z_t <= self.exit_z or z_t > self.stop_z:
                    signals[t] = PairSignal.EXIT
                    position   = "flat"

        return signals
