"""
Black-Litterman Model (1992).

The BL model combines equilibrium (CAPM-implied) returns with investor
views using Bayesian updating:

    Posterior mean:
        μ_BL = [(τΣ)⁻¹ + P'Ω⁻¹P]⁻¹ [(τΣ)⁻¹ Π + P'Ω⁻¹q]

    Posterior covariance:
        Σ_BL = Σ + [(τΣ)⁻¹ + P'Ω⁻¹P]⁻¹

where:
    Π   — implied equilibrium excess returns (reverse-optimised from MCW)
    τ   — scalar (uncertainty of prior, typically 0.025–0.05)
    P   — view pick matrix (K × N)
    q   — view expected return vector (K,)
    Ω   — view uncertainty diagonal matrix (K × K)

Reference: Black & Litterman (1992), He & Litterman (1999)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["BlackLitterman"]


class BlackLitterman:
    """
    Black-Litterman posterior return estimator.

    Parameters
    ----------
    returns : pd.DataFrame
        Historical log-returns (T × N).
    market_caps : pd.Series | pd.DataFrame
        Market capitalisation weights.  If DataFrame (T × N), the last
        row is used.
    risk_aversion : float
        Market risk aversion coefficient (δ).  Typically 2.5–3.5.
    tau : float
        Uncertainty of equilibrium prior.  Typically 1/T or 0.025.
    """

    def __init__(
        self,
        returns:       pd.DataFrame,
        market_caps:   pd.Series | pd.DataFrame,
        risk_aversion: float = 2.5,
        tau:           float = 0.025,
    ) -> None:
        self.returns       = returns
        self.risk_aversion = risk_aversion
        self.tau           = tau
        self.assets        = list(returns.columns)
        self.n             = len(self.assets)

        # Shrinkage covariance (Ledoit-Wolf)
        self.sigma = self._ledoit_wolf_cov(returns)

        # Market cap weights (MCW)
        if isinstance(market_caps, pd.DataFrame):
            mc = market_caps.iloc[-1]
        else:
            mc = market_caps
        mc = mc.reindex(self.assets).fillna(0)
        self.w_mkt = (mc / mc.sum()).values

        # Implied equilibrium returns: Π = δ · Σ · w_mkt
        self.pi = risk_aversion * self.sigma @ self.w_mkt

    # ── Public API ────────────────────────────────────────────────────────────

    def posterior(
        self,
        views: dict[str, tuple[float, float]] | None = None,
        P:     np.ndarray | None = None,
        q:     np.ndarray | None = None,
        omega: np.ndarray | None = None,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """
        Compute BL posterior mean and covariance.

        Parameters
        ----------
        views : dict[str, (return, uncertainty)]
            Absolute views per asset.  Key = asset name,
            value = (expected_return, std_uncertainty).
            e.g. {"ASSET_001": (0.15, 0.02)}
        P : np.ndarray, optional
            Full view pick matrix (K × N).  Provide this for relative views.
        q : np.ndarray, optional
            View return vector (K,).
        omega : np.ndarray, optional
            View uncertainty matrix (K × K).  If None, proportional to τΣ.

        Returns
        -------
        mu_bl : pd.Series
            Posterior expected return annualised (N,).
        sigma_bl : pd.DataFrame
            Posterior covariance (N × N).
        """
        if views is not None:
            P, q, omega = self._views_to_matrices(views)

        if P is None:
            # No views — return equilibrium
            mu_bl    = pd.Series(self.pi * 252, index=self.assets)
            sigma_bl = pd.DataFrame(self.sigma * 252, index=self.assets, columns=self.assets)
            return mu_bl, sigma_bl

        K = P.shape[0]
        if omega is None:
            # Idzorek / proportional uncertainty: Ω = τ · P Σ P'
            omega = self.tau * P @ self.sigma @ P.T

        tau_sigma     = self.tau * self.sigma
        tau_sigma_inv = np.linalg.solve(tau_sigma, np.eye(self.n))  # (τΣ)⁻¹
        omega_inv     = np.linalg.solve(omega, np.eye(K))            # Ω⁻¹

        # Posterior precision
        precision = tau_sigma_inv + P.T @ omega_inv @ P
        posterior_cov = np.linalg.solve(precision, np.eye(self.n))  # [(τΣ)⁻¹ + P'Ω⁻¹P]⁻¹

        # Posterior mean
        rhs       = tau_sigma_inv @ self.pi + P.T @ omega_inv @ q
        mu_post   = posterior_cov @ rhs

        # Full posterior covariance (Σ + posterior_cov)
        sigma_post = self.sigma + posterior_cov

        # Annualise
        mu_bl    = pd.Series(mu_post * 252, index=self.assets)
        sigma_bl = pd.DataFrame(sigma_post * 252, index=self.assets, columns=self.assets)
        return mu_bl, sigma_bl

    def implied_returns(self) -> pd.Series:
        """Return equilibrium (CAPM-implied) excess returns, annualised."""
        return pd.Series(self.pi * 252, index=self.assets)

    def relative_view(
        self,
        long_assets:  list[str],
        short_assets: list[str],
        view_return:  float,
        confidence:   float = 0.5,
    ) -> tuple[np.ndarray, float, float]:
        """
        Construct a single relative view row.

        Parameters
        ----------
        long_assets : list[str]
            Assets expected to outperform (equal-weighted).
        short_assets : list[str]
            Assets expected to underperform (equal-weighted).
        view_return : float
            Expected excess return of long over short (annualised).
        confidence : float
            View confidence ∈ (0, 1].  1 = fully confident.

        Returns
        -------
        (p_row, q_val, omega_diag)  — ready to stack into P, q, Ω.
        """
        p_row = np.zeros(self.n)
        asset_idx = {a: i for i, a in enumerate(self.assets)}

        for a in long_assets:
            p_row[asset_idx[a]] = 1.0 / len(long_assets)
        for a in short_assets:
            p_row[asset_idx[a]] = -1.0 / len(short_assets)

        # Omega diagonal: proportional to view variance / confidence
        view_var   = self.tau * (p_row @ self.sigma @ p_row)
        omega_diag = view_var / confidence

        return p_row, view_return / 252, omega_diag  # de-annualise return

    # ── Private helpers ───────────────────────────────────────────────────────

    def _views_to_matrices(
        self,
        views: dict[str, tuple[float, float]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert absolute view dict to P, q, Ω matrices."""
        asset_idx = {a: i for i, a in enumerate(self.assets)}
        K = len(views)
        P = np.zeros((K, self.n))
        q = np.zeros(K)
        omega = np.zeros((K, K))

        for row, (asset, (ret, std)) in enumerate(views.items()):
            if asset not in asset_idx:
                continue
            P[row, asset_idx[asset]] = 1.0
            q[row]          = ret / 252       # de-annualise
            omega[row, row] = std ** 2 / 252  # daily variance

        return P, q, omega

    @staticmethod
    def _ledoit_wolf_cov(returns: pd.DataFrame) -> np.ndarray:
        """
        Ledoit-Wolf (2004) analytical shrinkage estimator.
        Shrinks sample covariance toward scaled identity matrix.
        """
        try:
            from sklearn.covariance import LedoitWolf
            lw = LedoitWolf().fit(returns.dropna().values)
            return lw.covariance_
        except Exception:
            return returns.cov().values
