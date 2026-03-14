"""
Risk Parity (Equal Risk Contribution) Portfolio.

Finds weights w such that:

    RC_i = w_i · (∂σ/∂w_i) = σ / N   ∀ i

where RC_i is the marginal risk contribution of asset i.

Solver: SQP / Newton's method on the ERC objective:

    f(w) = Σ_i Σ_j (RC_i - RC_j)²

with analytical gradient, or the equivalent log-barrier formulation
(Roncalli 2013).

Reference:
    Maillard, Roncalli & Teïletche (2010) — "The Properties of Equally
    Weighted Risk Contribution Portfolios"
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

__all__ = ["RiskParity"]


class RiskParity:
    """
    Equal Risk Contribution portfolio construction.

    Parameters
    ----------
    covariance : pd.DataFrame | np.ndarray
        Covariance matrix (N × N).
    budgets : np.ndarray | None
        Target risk budgets (N,).  If None, equal budgets (1/N each).
    """

    def __init__(
        self,
        covariance: pd.DataFrame | np.ndarray,
        budgets:    np.ndarray | None = None,
    ) -> None:
        if isinstance(covariance, pd.DataFrame):
            self.assets = list(covariance.columns)
            self.sigma  = covariance.values.astype(float)
        else:
            self.sigma  = np.asarray(covariance, dtype=float)
            self.assets = [f"asset_{i}" for i in range(len(self.sigma))]

        self.n       = len(self.sigma)
        self.budgets = budgets if budgets is not None else np.ones(self.n) / self.n
        self.budgets = self.budgets / self.budgets.sum()   # normalise

    # ── Public API ────────────────────────────────────────────────────────────

    def solve(
        self,
        method:    str   = "cyclical",
        tol:       float = 1e-12,
        max_iter:  int   = 10_000,
    ) -> pd.Series:
        """
        Compute ERC weights.

        Parameters
        ----------
        method : str
            'cyclical'  — Cyclical coordinate descent (Roncalli 2013)
            'newton'    — SQP via scipy.optimize.minimize

        Returns
        -------
        pd.Series
            Portfolio weights indexed by asset names.
        """
        if method == "cyclical":
            w = self._cyclical_ccd(tol=tol, max_iter=max_iter)
        else:
            w = self._scipy_solver(tol=tol, max_iter=max_iter)

        return pd.Series(w, index=self.assets)

    def risk_contributions(self, weights: np.ndarray) -> pd.Series:
        """
        Compute marginal and total risk contributions.

        Returns
        -------
        pd.Series
            Risk contribution per asset (as fraction of total portfolio vol).
        """
        sigma_w  = self.sigma @ weights
        port_var = weights @ sigma_w
        rc       = weights * sigma_w / (np.sqrt(port_var) + 1e-10)
        rc_pct   = rc / rc.sum()
        return pd.Series(rc_pct, index=self.assets)

    def portfolio_vol(self, weights: np.ndarray) -> float:
        """Annualised portfolio volatility."""
        return float(np.sqrt(weights @ self.sigma @ weights * 252))

    # ── Solvers ───────────────────────────────────────────────────────────────

    def _cyclical_ccd(self, tol: float, max_iter: int) -> np.ndarray:
        """
        Cyclical Coordinate Descent for ERC (Roncalli 2013, Algorithm 1).

        At each step, update w_i analytically:
            a_i x² + b_i x + c_i = 0
        where x = w_i, keeping other weights fixed.
        """
        # Initialise with inverse-vol weights
        vol  = np.sqrt(np.diag(self.sigma))
        w    = 1.0 / (vol + 1e-10)
        w    = w / w.sum()

        for iteration in range(max_iter):
            w_old = w.copy()
            for i in range(self.n):
                # Partial derivative of portfolio variance wrt w_i
                sigma_i = self.sigma[i]      # row i of Σ
                a_i     = self.sigma[i, i]
                b_i     = sigma_i @ w - a_i * w[i]  # Σ_{j≠i} σ_{ij} w_j
                c_i     = -self.budgets[i] * (w @ self.sigma @ w)

                # Quadratic formula: a x² + b x + c = 0
                discriminant = b_i ** 2 - 4 * a_i * c_i
                if discriminant < 0:
                    continue
                x_new = (-b_i + np.sqrt(discriminant)) / (2 * a_i)
                w[i]  = max(x_new, 1e-10)

            # Normalise
            w = w / w.sum()

            if np.max(np.abs(w - w_old)) < tol:
                break

        return w

    def _scipy_solver(self, tol: float, max_iter: int) -> np.ndarray:
        """SQP solver via scipy.optimize.minimize."""
        def objective(w: np.ndarray) -> float:
            sigma_w  = self.sigma @ w
            port_var = w @ sigma_w
            rc       = w * sigma_w / (np.sqrt(port_var) + 1e-10)
            target   = self.budgets * rc.sum()
            return float(np.sum((rc - target) ** 2))

        def grad(w: np.ndarray) -> np.ndarray:
            sigma_w  = self.sigma @ w
            port_var = w @ sigma_w
            port_std = np.sqrt(port_var) + 1e-10
            rc       = w * sigma_w / port_std
            target   = self.budgets * rc.sum()
            diff     = rc - target
            # ∂RC_i/∂w_j  (approximate diagonal)
            drc = (sigma_w + self.sigma.T @ w) / port_std \
                  - w * sigma_w * (sigma_w @ w) / (port_std ** 3)
            return 2 * diff * drc

        vol     = np.sqrt(np.diag(self.sigma))
        w0      = 1.0 / (vol + 1e-10)
        w0      = w0 / w0.sum()

        result = minimize(
            objective,
            w0,
            jac=grad,
            method="SLSQP",
            bounds=[(1e-6, 1.0)] * self.n,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
            tol=tol,
            options={"maxiter": max_iter, "ftol": tol},
        )
        return result.x / result.x.sum()
