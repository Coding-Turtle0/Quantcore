"""
Risk Engine — VaR, CVaR, and portfolio risk analytics.

Implements four VaR methodologies used across risk departments:

1. Historical Simulation
   Uses the empirical distribution of P&L — fully non-parametric.

2. Parametric (Variance-Covariance)
   Assumes normally distributed returns: VaR = μ - z_α · σ
   Optionally uses Student-t to capture fat tails.

3. Monte Carlo Simulation
   Draws from calibrated multivariate-normal (or t-dist) distribution.
   Supports Cholesky decomposition for correlated draws.

4. Cornish-Fisher (Modified VaR)
   Adjusts the normal quantile using portfolio skewness and excess kurtosis:
   z_CF = z + (z²-1)·S/6 + (z³-3z)·K/24 - (2z³-5z)·S²/36

All VaR figures are daily, single-position (not aggregated).

Reference: Basel III FRTB (SA-CVaR), Rockafellar & Uryasev (2002)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["RiskEngine", "VaRResult"]


@dataclass
class VaRResult:
    confidence:   float
    horizon_days: int
    var:          float   # Value-at-Risk (positive = loss)
    cvar:         float   # Conditional VaR (Expected Shortfall)
    method:       str

    def __str__(self) -> str:
        return (
            f"[{self.method}] {self.horizon_days}d {self.confidence:.0%} "
            f"VaR={self.var:.4%}  CVaR={self.cvar:.4%}"
        )


class RiskEngine:
    """
    Portfolio risk measurement engine.

    Parameters
    ----------
    returns : pd.DataFrame
        Asset-level daily log returns (T × N).
    weights : pd.Series | np.ndarray
        Current portfolio weights (N,).
    lookback : int
        Historical simulation window (trading days).  Default 504 (2 yr).
    """

    def __init__(
        self,
        returns:  pd.DataFrame,
        weights:  pd.Series | np.ndarray,
        lookback: int = 504,
    ) -> None:
        if isinstance(weights, pd.Series):
            self._assets  = list(weights.index)
            self._w       = weights.reindex(returns.columns).fillna(0).values
        else:
            self._assets  = list(returns.columns)
            self._w       = np.asarray(weights, dtype=float)

        self.returns  = returns
        self.lookback = lookback

        # Portfolio daily P&L series
        self.pnl = (returns @ self._w).rename("portfolio_pnl")

    # ── Historical Simulation ─────────────────────────────────────────────────

    def historical_var(
        self,
        confidence:   float = 0.99,
        horizon_days: int   = 1,
    ) -> float:
        """Historical simulation VaR."""
        hist = self._hist_pnl(horizon_days)
        return float(-np.percentile(hist, (1 - confidence) * 100))

    def historical_cvar(
        self,
        confidence:   float = 0.975,
        horizon_days: int   = 1,
    ) -> float:
        """Historical simulation CVaR (Expected Shortfall)."""
        hist      = self._hist_pnl(horizon_days)
        threshold = np.percentile(hist, (1 - confidence) * 100)
        tail      = hist[hist <= threshold]
        return float(-tail.mean()) if len(tail) > 0 else 0.0

    def historical_all(
        self,
        confidence:   float = 0.99,
        horizon_days: int   = 1,
    ) -> VaRResult:
        """Compute historical VaR and CVaR together."""
        return VaRResult(
            confidence=confidence,
            horizon_days=horizon_days,
            var=self.historical_var(confidence, horizon_days),
            cvar=self.historical_cvar(confidence, horizon_days),
            method="Historical",
        )

    # ── Parametric VaR ────────────────────────────────────────────────────────

    def parametric_var(
        self,
        confidence:   float  = 0.99,
        horizon_days: int    = 1,
        distribution: Literal["normal", "t"] = "normal",
        dof:          float  = 4.0,
    ) -> float:
        """
        Parametric (variance-covariance) VaR.

        Parameters
        ----------
        distribution : 'normal' | 't'
            'normal' — Gaussian approximation.
            't'      — Student-t with `dof` degrees of freedom (fat tails).
        """
        pnl  = self._hist_pnl(1)
        mu   = pnl.mean()
        sig  = pnl.std()

        if distribution == "t":
            z = stats.t.ppf(1 - confidence, df=dof)
        else:
            z = stats.norm.ppf(1 - confidence)

        daily_var = -(mu + z * sig)
        return float(daily_var * np.sqrt(horizon_days))

    # ── Cornish-Fisher (Modified VaR) ─────────────────────────────────────────

    def cornish_fisher_var(
        self,
        confidence:   float = 0.99,
        horizon_days: int   = 1,
    ) -> float:
        """
        Cornish-Fisher adjusted VaR accounting for skewness and excess kurtosis.
        More accurate for non-normal return distributions.
        """
        pnl  = self._hist_pnl(1)
        mu   = pnl.mean()
        sig  = pnl.std()
        skew = float(stats.skew(pnl))
        kurt = float(stats.kurtosis(pnl))  # excess kurtosis

        z = stats.norm.ppf(confidence)
        # Cornish-Fisher expansion
        z_cf = (z
                + (z ** 2 - 1) * skew / 6
                + (z ** 3 - 3 * z) * kurt / 24
                - (2 * z ** 3 - 5 * z) * skew ** 2 / 36)

        daily_var = -(mu - z_cf * sig)
        return float(daily_var * np.sqrt(horizon_days))

    # ── Monte Carlo VaR ───────────────────────────────────────────────────────

    def monte_carlo_var(
        self,
        confidence:   float = 0.99,
        horizon_days: int   = 1,
        n_paths:      int   = 50_000,
        seed:         int   = 42,
    ) -> VaRResult:
        """
        Monte Carlo VaR using calibrated multivariate-normal distribution.
        """
        rng   = np.random.default_rng(seed)
        hist  = self.returns.dropna().tail(self.lookback)
        mu_v  = hist.mean().reindex(self._assets).fillna(0).values
        cov_m = hist.cov().reindex(self._assets, axis=0).reindex(self._assets, axis=1).fillna(0).values

        # Cholesky decomposition for correlated draws
        try:
            L = np.linalg.cholesky(cov_m + 1e-8 * np.eye(len(self._assets)))
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(
                np.diag(np.diag(cov_m)) + 1e-8 * np.eye(len(self._assets))
            )

        # Simulate portfolio P&L over horizon_days
        sim_pnl = np.zeros(n_paths)
        for _ in range(horizon_days):
            z    = rng.standard_normal((n_paths, len(self._assets)))
            r    = mu_v + (L @ z.T).T
            sim_pnl += r @ self._w

        threshold = np.percentile(sim_pnl, (1 - confidence) * 100)
        cvar      = -sim_pnl[sim_pnl <= threshold].mean()

        return VaRResult(
            confidence=confidence,
            horizon_days=horizon_days,
            var=float(-threshold),
            cvar=float(cvar),
            method="Monte Carlo",
        )

    # ── Decomposition ─────────────────────────────────────────────────────────

    def marginal_var(self, confidence: float = 0.99) -> pd.Series:
        """
        Marginal VaR per asset: ∂VaR/∂w_i (percentage of portfolio VaR).

        Uses the linear approximation:
            MVaR_i = β_i · VaR_portfolio
        where β_i = Cov(R_i, R_p) / Var(R_p)
        """
        hist     = self.returns.reindex(columns=self._assets).dropna().tail(self.lookback)
        pnl_hist = hist @ self._w
        cov_with = hist.apply(lambda col: col.cov(pnl_hist))
        var_port = pnl_hist.var()
        beta_i   = cov_with / (var_port + 1e-10)

        port_var = self.historical_var(confidence)
        mvar     = beta_i * port_var
        return mvar.rename("marginal_var")

    def component_var(self, confidence: float = 0.99) -> pd.Series:
        """
        Component VaR: contribution of each position to portfolio VaR.
        CVar_i = w_i · MVaR_i  (sum = portfolio VaR)
        """
        mvar  = self.marginal_var(confidence)
        cvar  = pd.Series(self._w, index=self._assets) * mvar
        return cvar.rename("component_var")

    def full_report(self, confidence: float = 0.99) -> dict:
        """Compute and return a full risk report."""
        hist_res = self.historical_all(confidence)
        mc_res   = self.monte_carlo_var(confidence)
        cf_var   = self.cornish_fisher_var(confidence)
        para_var = self.parametric_var(confidence, distribution="t")

        pnl = self._hist_pnl(1)
        return {
            "historical_var":    hist_res.var,
            "historical_cvar":   hist_res.cvar,
            "mc_var":            mc_res.var,
            "mc_cvar":           mc_res.cvar,
            "cornish_fisher_var": cf_var,
            "parametric_t_var":  para_var,
            "annualised_vol":    float(pnl.std() * np.sqrt(252)),
            "skewness":          float(stats.skew(pnl)),
            "excess_kurtosis":   float(stats.kurtosis(pnl)),
            "max_daily_loss":    float(pnl.min()),
        }

    # ── Private ───────────────────────────────────────────────────────────────

    def _hist_pnl(self, horizon: int) -> np.ndarray:
        """Rolling horizon-day P&L from historical window."""
        hist = self.pnl.dropna().tail(self.lookback)
        if horizon == 1:
            return hist.values
        # horizon-day returns via overlapping windows (Basel standard)
        rolled = hist.rolling(horizon).sum().dropna()
        return rolled.values
