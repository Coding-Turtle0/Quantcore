"""
Barra-style factor risk decomposition.

Decomposes total portfolio variance into:
    σ²_p = w' B F B' w  +  w' Δ w
               ↑                ↑
         systematic risk   idiosyncratic risk

where:
    B — factor loading matrix (N × K)
    F — factor covariance matrix (K × K)
    Δ — diagonal idiosyncratic variance matrix (N × N)

Also provides:
    - Marginal Factor Contribution to Risk (MFCR)
    - Factor Exposure Report
    - Active risk (tracking error) decomposition
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["FactorRiskModel", "RiskDecomposition"]


@dataclass
class RiskDecomposition:
    total_var:        float
    systematic_var:   float
    idiosyncratic_var: float
    factor_contributions: pd.Series   # factor → variance contribution
    systematic_pct:   float
    idiosyncratic_pct: float

    @property
    def total_vol(self) -> float:
        return float(np.sqrt(self.total_var))

    @property
    def systematic_vol(self) -> float:
        return float(np.sqrt(self.systematic_var))

    def __str__(self) -> str:
        lines = [
            f"Portfolio Volatility (ann.): {self.total_vol:.2%}",
            f"  Systematic:              {self.systematic_vol:.2%}  ({self.systematic_pct:.1%})",
            f"  Idiosyncratic:           {np.sqrt(self.idiosyncratic_var):.2%}  ({self.idiosyncratic_pct:.1%})",
            "\nFactor Risk Contributions:",
        ]
        for factor, contrib in self.factor_contributions.items():
            pct = contrib / self.total_var if self.total_var > 0 else 0
            lines.append(f"  {factor:<22} {np.sqrt(contrib):.2%}  ({pct:.1%})")
        return "\n".join(lines)


class FactorRiskModel:
    """
    Multi-factor risk decomposition model.

    Parameters
    ----------
    betas : pd.DataFrame
        Factor loadings matrix (N × K), assets × factors.
    factor_returns : pd.DataFrame
        Time-series of factor returns (T × K).
    asset_returns : pd.DataFrame
        Time-series of asset returns (T × N), used to estimate idio risk.
    """

    def __init__(
        self,
        betas:          pd.DataFrame,
        factor_returns: pd.DataFrame,
        asset_returns:  pd.DataFrame,
    ) -> None:
        self.betas          = betas
        self.factor_returns = factor_returns
        self.asset_returns  = asset_returns
        self.assets         = list(betas.index)
        self.factors        = list(betas.columns)
        self.n              = len(self.assets)
        self.k              = len(self.factors)

        # Factor covariance (annualised)
        self.F  = factor_returns.cov().values * 252

        # Idiosyncratic variances (annualised)
        self._delta = self._estimate_idio_variances()

    # ── Public API ────────────────────────────────────────────────────────────

    def decompose(self, weights: pd.Series) -> RiskDecomposition:
        """
        Decompose portfolio risk into systematic and idiosyncratic components.

        Parameters
        ----------
        weights : pd.Series
            Portfolio weights indexed by asset names.

        Returns
        -------
        RiskDecomposition
        """
        w = weights.reindex(self.assets).fillna(0).values
        B = self.betas.values  # N × K

        # Systematic risk
        Bw            = B.T @ w          # K-vector
        sys_var       = float(Bw @ self.F @ Bw)

        # Idiosyncratic risk
        idio_var      = float(w @ np.diag(self._delta) @ w)

        total_var     = sys_var + idio_var

        # Factor contributions: f_k → w' B_k F_k B_k' w
        factor_contrib = {}
        for k_idx, factor in enumerate(self.factors):
            # Marginal contribution of factor k
            b_k      = B[:, k_idx]
            f_k      = self.F[k_idx, k_idx]
            contrib  = float((w @ b_k) ** 2 * f_k)
            factor_contrib[factor] = contrib

        return RiskDecomposition(
            total_var=total_var,
            systematic_var=sys_var,
            idiosyncratic_var=idio_var,
            factor_contributions=pd.Series(factor_contrib),
            systematic_pct=sys_var / (total_var + 1e-10),
            idiosyncratic_pct=idio_var / (total_var + 1e-10),
        )

    def tracking_error(
        self,
        active_weights: pd.Series,
    ) -> float:
        """
        Annualised tracking error (active risk) of active_weights vs benchmark.

        active_weights = portfolio_weights - benchmark_weights
        """
        decomp = self.decompose(active_weights)
        return decomp.total_vol

    def factor_exposures(self, weights: pd.Series) -> pd.Series:
        """
        Portfolio-level factor exposures: e_k = Σ_i w_i · β_ik
        """
        w  = weights.reindex(self.assets).fillna(0).values
        ex = self.betas.T @ w
        return pd.Series(ex.values, index=self.factors, name="factor_exposure")

    def marginal_contribution(self, weights: pd.Series) -> pd.DataFrame:
        """
        Marginal Contribution to Risk (MCTR) per asset.

        MCTR_i = ∂σ_p / ∂w_i = (Σ w)_i / σ_p

        Returns % contribution and absolute vol contribution.
        """
        w     = weights.reindex(self.assets).fillna(0).values
        B     = self.betas.values
        # Full covariance = B F B' + Δ
        cov   = B @ self.F @ B.T + np.diag(self._delta)

        sigma_w  = cov @ w
        port_std = float(np.sqrt(w @ sigma_w))
        mctr     = sigma_w / (port_std + 1e-10)
        ctr      = w * mctr

        return pd.DataFrame(
            {"mctr": mctr, "component_risk": ctr, "pct_risk": ctr / (port_std + 1e-10)},
            index=self.assets,
        )

    # ── Private ───────────────────────────────────────────────────────────────

    def _estimate_idio_variances(self) -> np.ndarray:
        """
        Estimate idiosyncratic variance per asset:
            σ²_ε_i = σ²_i_total - Σ_k β²_ik · σ²_fk  (diagonal approx)
        """
        B      = self.betas.values          # N × K
        f_var  = np.diag(self.F)            # K

        sys_var   = (B ** 2) @ f_var        # N  (systematic component)
        total_var = self.asset_returns.var().reindex(self.assets).fillna(0).values * 252
        idio_var  = np.maximum(total_var - sys_var, 1e-8)
        return idio_var
