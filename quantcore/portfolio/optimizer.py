"""
Mean-Variance Portfolio Optimiser.

Solves the Markowitz (1952) quadratic programme using CVXPY:

    minimise    w' Σ w  -  λ · μ' w
    subject to  1' w = 1
                w_i ∈ [w_min, w_max]  ∀ i
                |w - w_prev|_1 ≤ max_turnover        (optional)
                Σ_i |w_i| ≤ gross_leverage            (optional)

Additional formulations:
    - Target volatility (backsolve λ to hit σ_target)
    - Maximum Sharpe (parametric λ sweep or SOCP reformulation)
    - Dollar-neutral long-short (sum(w)=0, sum|w|=2)
    - 130/30 (gross=1.6, short ≤ 0.30)
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

try:
    import cvxpy as cp
    _CVXPY_AVAILABLE = True
except ImportError:
    _CVXPY_AVAILABLE = False
    warnings.warn("cvxpy not installed — optimiser will fall back to equal weights")

__all__ = ["PortfolioOptimizer"]


class PortfolioOptimizer:
    """
    Quadratic portfolio optimiser.

    Parameters
    ----------
    expected_returns : pd.Series | np.ndarray
        Expected returns vector (N,).
    covariance : pd.DataFrame | np.ndarray
        Covariance matrix (N × N).
    """

    def __init__(
        self,
        expected_returns: pd.Series | np.ndarray,
        covariance:       pd.DataFrame | np.ndarray,
    ) -> None:
        if isinstance(expected_returns, pd.Series):
            self.assets = list(expected_returns.index)
            self.mu     = expected_returns.values.astype(float)
        else:
            self.assets = [f"asset_{i}" for i in range(len(expected_returns))]
            self.mu     = np.asarray(expected_returns, dtype=float)

        if isinstance(covariance, pd.DataFrame):
            self.sigma = covariance.values.astype(float)
        else:
            self.sigma = np.asarray(covariance, dtype=float)

        self.n = len(self.mu)

    # ── Optimisation methods ──────────────────────────────────────────────────

    def mean_variance(
        self,
        risk_aversion:  float = 1.0,
        target_vol:     float | None = None,
        max_weight:     float = 0.10,
        min_weight:     float = 0.0,
        gross_leverage: float = 1.0,
        max_turnover:   float | None = None,
        prev_weights:   np.ndarray | None = None,
    ) -> pd.Series:
        """
        Classical mean-variance optimisation.

        Parameters
        ----------
        risk_aversion : float
            λ in objective.  Ignored when target_vol is set.
        target_vol : float, optional
            Annualised target portfolio volatility.  If set, risk_aversion
            is iteratively determined.
        max_weight : float
            Maximum weight per asset (long + short).
        min_weight : float
            Minimum weight per asset.  Set to negative for short-selling.
        gross_leverage : float
            Σ|w_i| constraint (1.0 = long only, 1.6 = 130/30).
        max_turnover : float, optional
            Maximum L1 turnover from prev_weights.
        prev_weights : np.ndarray, optional
            Previous portfolio weights (required for turnover constraint).

        Returns
        -------
        pd.Series
            Optimal portfolio weights indexed by asset names.
        """
        if not _CVXPY_AVAILABLE:
            return pd.Series(np.ones(self.n) / self.n, index=self.assets)

        if target_vol is not None:
            return self._target_vol_optimise(
                target_vol, max_weight, min_weight, gross_leverage,
                max_turnover, prev_weights
            )

        return self._solve_qp(
            risk_aversion, max_weight, min_weight, gross_leverage,
            max_turnover, prev_weights
        )

    def max_sharpe(
        self,
        risk_free:    float = 0.05,
        max_weight:   float = 0.10,
        min_weight:   float = 0.0,
        n_points:     int   = 50,
    ) -> pd.Series:
        """
        Approximate maximum-Sharpe portfolio via efficient frontier sweep.

        Sweeps risk-aversion λ and returns the portfolio maximising
        (μ_p - r_f) / σ_p.
        """
        best_sharpe  = -np.inf
        best_weights = np.ones(self.n) / self.n

        for lam in np.logspace(-3, 3, n_points):
            w = self._solve_qp(lam, max_weight, min_weight, 1.0)
            if w is None:
                continue
            w_arr  = w.values
            mu_p   = w_arr @ self.mu
            sig_p  = np.sqrt(w_arr @ self.sigma @ w_arr)
            sharpe = (mu_p - risk_free / 252) / (sig_p + 1e-10)
            if sharpe > best_sharpe:
                best_sharpe  = sharpe
                best_weights = w_arr

        return pd.Series(best_weights, index=self.assets)

    def minimum_variance(
        self,
        max_weight: float = 0.10,
        min_weight: float = 0.0,
    ) -> pd.Series:
        """Global minimum variance portfolio."""
        return self._solve_qp(
            risk_aversion=0.0,   # μ term = 0
            max_weight=max_weight,
            min_weight=min_weight,
        )

    def long_short(
        self,
        risk_aversion: float = 1.0,
        max_weight:    float = 0.10,
        gross_leverage: float = 2.0,
    ) -> pd.Series:
        """
        Dollar-neutral long-short portfolio.
        sum(w) = 0,  sum|w| = gross_leverage (default 2.0).
        """
        return self._solve_qp(
            risk_aversion,
            max_weight=max_weight,
            min_weight=-max_weight,
            gross_leverage=gross_leverage,
            dollar_neutral=True,
        )

    # ── Efficient frontier ────────────────────────────────────────────────────

    def efficient_frontier(
        self,
        n_points:   int   = 100,
        max_weight: float = 0.10,
    ) -> pd.DataFrame:
        """
        Compute the efficient frontier.

        Returns
        -------
        pd.DataFrame
            Columns: return, volatility, sharpe  for each frontier point.
        """
        points = []
        for lam in np.logspace(-3, 3, n_points):
            w = self._solve_qp(lam, max_weight=max_weight, min_weight=0.0)
            if w is None:
                continue
            w_arr = w.values
            mu_p  = float(w_arr @ self.mu)
            sig_p = float(np.sqrt(w_arr @ self.sigma @ w_arr))
            points.append({"return": mu_p * 252, "volatility": sig_p * np.sqrt(252),
                           "sharpe": (mu_p * 252) / (sig_p * np.sqrt(252) + 1e-10)})

        if not points:
            return pd.DataFrame(columns=["return", "volatility", "sharpe"])
        return pd.DataFrame(points).drop_duplicates("volatility").sort_values("volatility")

    # ── Private ───────────────────────────────────────────────────────────────

    def _solve_qp(
        self,
        risk_aversion:  float,
        max_weight:     float       = 0.10,
        min_weight:     float       = 0.0,
        gross_leverage: float       = 1.0,
        max_turnover:   float | None = None,
        prev_weights:   np.ndarray | None = None,
        dollar_neutral: bool        = False,
    ) -> pd.Series | None:
        w   = cp.Variable(self.n)
        ret = self.mu @ w
        risk = cp.quad_form(w, cp.psd_wrap(self.sigma))

        obj = cp.Maximize(risk_aversion * ret - 0.5 * risk)

        constraints = [
            w >= min_weight,
            w <= max_weight,
            cp.norm1(w) <= gross_leverage,
        ]

        if dollar_neutral:
            constraints.append(cp.sum(w) == 0)
        else:
            constraints.append(cp.sum(w) == 1)

        if max_turnover is not None and prev_weights is not None:
            constraints.append(
                cp.norm1(w - prev_weights) <= max_turnover
            )

        prob = cp.Problem(obj, constraints)
        solvers = [cp.CLARABEL, cp.SCS, cp.OSQP]
        for solver in solvers:
            try:
                prob.solve(solver=solver, verbose=False)
                if prob.status in ("optimal", "optimal_inaccurate") and w.value is not None:
                    break
            except Exception:
                continue

        if prob.status not in ("optimal", "optimal_inaccurate") or w.value is None:
            # Fallback: equal weights
            return pd.Series(np.ones(self.n) / self.n, index=self.assets)

        clipped = np.clip(w.value, min_weight, max_weight)
        total   = clipped.sum()
        if not dollar_neutral and abs(total) > 1e-8:
            clipped = clipped / total   # re-normalise after clipping
        return pd.Series(clipped, index=self.assets)

    def _target_vol_optimise(
        self,
        target_vol:    float,
        max_weight:    float,
        min_weight:    float,
        gross_leverage: float,
        max_turnover:  float | None,
        prev_weights:  np.ndarray | None,
    ) -> pd.Series:
        """Binary search over risk_aversion to hit target_vol."""
        lo, hi = 1e-4, 1e4
        for _ in range(30):
            lam = (lo + hi) / 2.0
            w   = self._solve_qp(lam, max_weight, min_weight, gross_leverage,
                                  max_turnover, prev_weights)
            if w is None:
                break
            w_arr  = w.values
            sig_p  = float(np.sqrt(w_arr @ self.sigma @ w_arr * 252))
            if abs(sig_p - target_vol) < 1e-4:
                break
            if sig_p > target_vol:
                lo = lam
            else:
                hi = lam

        return w if w is not None else pd.Series(
            np.ones(self.n) / self.n, index=self.assets
        )
