"""
Almgren-Chriss Optimal Liquidation / Acquisition Model (2001).

Given an initial position X₀ to liquidate over N periods, finds the
trajectory {x₁, ..., x_N} that minimises:

    E[cost] + λ · Var[cost]

where:
    E[cost] ≈ (1/2) η Σᵢ xᵢ² / τ   (temporary market impact)
              + γ X₀²               (permanent impact)

    Var[cost] = σ² Σᵢ τ xᵢ²

The closed-form solution gives an exponential decay trajectory:

    x_j = X₀ · sinh(κ(N-j)τ) / sinh(κNτ)

where κ = sqrt(λσ²/η) and η is the temporary impact coefficient.

Reference:
    Almgren, R. & Chriss, N. (2001). "Optimal Execution of Portfolio
    Transactions." Journal of Risk, 3(2), 5-39.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["AlmgrenChriss", "ExecutionTrajectory"]


@dataclass
class ExecutionTrajectory:
    """Results of the Almgren-Chriss optimal execution model."""
    total_shares:        int
    n_periods:           int
    period_length:       float   # fraction of day (e.g. 0.5 = half-day)
    inventory:           np.ndarray  # remaining shares per period
    trades:              np.ndarray  # shares traded per period
    expected_cost_bps:   float   # expected execution shortfall in bps
    cost_variance:       float   # variance of cost ($ squared)
    efficient_frontier:  pd.DataFrame  # E[cost] vs std[cost] frontier

    def to_dataframe(self) -> pd.DataFrame:
        """Return trajectory as a tidy DataFrame."""
        return pd.DataFrame(
            {
                "period":             np.arange(self.n_periods + 1),
                "inventory":          self.inventory,
                "trade_shares":       np.append(self.trades, 0),
                "pct_remaining":      self.inventory / self.total_shares,
            }
        )

    def __str__(self) -> str:
        df = self.to_dataframe()
        lines = [
            f"\nAlmgren-Chriss Optimal Execution",
            f"  Total shares     : {self.total_shares:,}",
            f"  Periods          : {self.n_periods}",
            f"  E[shortfall]     : {self.expected_cost_bps:.2f} bps",
            f"  Std[cost]        : {np.sqrt(self.cost_variance):.2f} $",
            "",
            df.to_string(index=False),
        ]
        return "\n".join(lines)


class AlmgrenChriss:
    """
    Almgren-Chriss optimal trade execution model.

    Parameters
    ----------
    total_shares : int
        Total number of shares to liquidate (positive) or acquire (negative).
    adv : float
        Average Daily Volume in shares.
    volatility : float
        Daily price volatility (σ).
    risk_aversion : float
        Risk-aversion parameter λ.  Controls E-V trade-off.
        λ → 0: TWAP (ignores risk)
        λ → ∞: fast execution (ignores cost)
    eta : float | None
        Temporary market impact coefficient.  If None, estimated from ADV:
        η ≈ 0.1 · σ / ADV^{0.5}  (Kissell & Glantz approximation)
    gamma : float | None
        Permanent impact coefficient.  If None, γ = η / 2.
    n_periods : int
        Number of execution periods (slices).
    period_length : float
        Duration of each period as fraction of trading day.
    """

    def __init__(
        self,
        total_shares:  int,
        adv:           float,
        volatility:    float,
        risk_aversion: float  = 1e-6,
        eta:           float | None = None,
        gamma:         float | None = None,
        n_periods:     int    = 10,
        period_length: float  = 0.1,   # 10% of day each period
    ) -> None:
        self.X     = total_shares
        self.adv   = adv
        self.sigma = volatility
        self.lam   = risk_aversion
        self.n     = n_periods
        self.tau   = period_length

        # Impact coefficients
        if eta is None:
            # Almgren (2003) universal impact: η ≈ 0.1 · σ · ADV^{-0.5}
            self.eta = 0.1 * volatility / np.sqrt(adv)
        else:
            self.eta = eta

        if gamma is None:
            # Permanent impact half of temporary (Almgren default)
            self.gamma = self.eta / 2.0
        else:
            self.gamma = gamma

    # ── Public API ────────────────────────────────────────────────────────────

    def optimal_trajectory(self) -> ExecutionTrajectory:
        """
        Compute the risk-adjusted optimal execution trajectory.

        Returns
        -------
        ExecutionTrajectory
            Inventory schedule, trade sizes, and cost statistics.
        """
        kappa = self._kappa()
        T     = self.n * self.tau

        # Almgren-Chriss closed form: x_j = X₀ · sinh(κ(T - j·τ)) / sinh(κT)
        j_arr     = np.arange(self.n + 1)
        inventory = self.X * np.sinh(kappa * (T - j_arr * self.tau)) / (
            np.sinh(kappa * T) + 1e-10
        )
        inventory = np.clip(inventory, 0, self.X)
        inventory[-1] = 0.0  # ensure full liquidation

        trades = np.diff(-inventory, prepend=-self.X)
        trades = trades[1:]  # periods 1..N

        e_cost  = self._expected_cost(inventory, trades)
        v_cost  = self._cost_variance(trades)
        e_cost_bps = e_cost / (self.X * self.sigma * np.sqrt(self.tau)) * 1e4

        frontier = self._efficient_frontier()

        return ExecutionTrajectory(
            total_shares=self.X,
            n_periods=self.n,
            period_length=self.tau,
            inventory=inventory,
            trades=trades,
            expected_cost_bps=float(e_cost_bps),
            cost_variance=float(v_cost),
            efficient_frontier=frontier,
        )

    def twap_trajectory(self) -> np.ndarray:
        """TWAP reference: equal-share trades across all periods."""
        trades_per = self.X / self.n
        return np.full(self.n, trades_per)

    def is_trajectory(self) -> pd.DataFrame:
        """
        Implementation Shortfall attribution:
        Realised cost = delay cost + market impact + timing risk.
        """
        traj = self.optimal_trajectory()
        df   = traj.to_dataframe()
        df["delay_cost_bps"]      = df["trade_shares"] * self.gamma * 1e4
        df["temp_impact_bps"]     = (df["trade_shares"] ** 2) * self.eta / self.tau * 1e4
        df["total_cost_bps"]      = df["delay_cost_bps"] + df["temp_impact_bps"]
        return df

    # ── Private ───────────────────────────────────────────────────────────────

    def _kappa(self) -> float:
        """
        Solve for κ from the transcendental equation.
        κ² = λσ² / η    (linearised approximation)
        """
        kappa2 = self.lam * (self.sigma ** 2) / (self.eta + 1e-10)
        return float(np.sqrt(max(kappa2, 0)))

    def _expected_cost(
        self, inventory: np.ndarray, trades: np.ndarray
    ) -> float:
        """
        Expected cost of liquidation:
            E[cost] = γ/2 · X² + η Σ xᵢ² / τ
        """
        permanent_cost = 0.5 * self.gamma * self.X ** 2
        temp_cost      = self.eta / self.tau * np.sum(trades ** 2)
        return float(permanent_cost + temp_cost)

    def _cost_variance(self, trades: np.ndarray) -> float:
        """
        Variance of total execution cost:
            Var[cost] = σ² τ Σᵢ x̃ᵢ²
        where x̃ᵢ = X - Σⱼ≤ᵢ xⱼ (remaining inventory before period i).
        """
        inventory_before = self.X - np.cumsum(np.append(0, trades[:-1]))
        return float(self.sigma ** 2 * self.tau * np.sum(inventory_before ** 2))

    def _efficient_frontier(self, n_points: int = 50) -> pd.DataFrame:
        """
        Almgren-Chriss efficient frontier: E[cost] vs Std[cost]
        across a range of risk aversion values.
        """
        rows = []
        for lam in np.logspace(-8, -2, n_points):
            orig_lam = self.lam
            self.lam = lam
            kappa    = self._kappa()
            T        = self.n * self.tau
            j_arr    = np.arange(self.n + 1)
            inv      = self.X * np.sinh(kappa * (T - j_arr * self.tau)) / (
                np.sinh(kappa * T) + 1e-10
            )
            inv = np.clip(inv, 0, self.X)
            inv[-1] = 0
            tr = -np.diff(inv)
            e_cost = self._expected_cost(inv, tr)
            v_cost = self._cost_variance(tr)
            rows.append({
                "risk_aversion": lam,
                "expected_cost": e_cost,
                "cost_std":      np.sqrt(v_cost),
            })
            self.lam = orig_lam

        return pd.DataFrame(rows)
