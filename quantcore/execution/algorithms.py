"""
Standard execution algorithms: TWAP, VWAP, Implementation Shortfall (IS).

All algorithms operate on a "schedule" abstraction — they return a
pd.DataFrame with period-level trade instructions.

Volume profiles are modelled as intraday U-shaped curves (empirically
observed: higher volume at open/close, lower at midday).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["ExecutionAlgorithm", "TWAPAlgo", "VWAPAlgo", "ISAlgo"]


# ──────────────────────────────────────────────────────────────────────────────
# Volume profile model
# ──────────────────────────────────────────────────────────────────────────────

def intraday_volume_profile(n_periods: int, shape: str = "u_shaped") -> np.ndarray:
    """
    Generate a normalised intraday volume profile.

    Parameters
    ----------
    n_periods : int
        Number of intraday execution windows.
    shape : str
        'u_shaped' — high at open/close (empirical equities)
        'flat'     — uniform throughout day
        'front'    — front-loaded (institutional order flow)
    """
    t = np.linspace(0, 1, n_periods)
    if shape == "u_shaped":
        profile = 1.0 + np.cos(2 * np.pi * t)  # U-shape: high at open(t=0) and close(t=1)
    elif shape == "front":
        profile = np.exp(-3 * t) + 0.2
    else:
        profile = np.ones(n_periods)

    return profile / profile.sum()


# ──────────────────────────────────────────────────────────────────────────────
# Base class
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ExecutionSchedule:
    algo:        str
    symbol:      str
    total_shares: int
    schedule:    pd.DataFrame   # period, shares_to_trade, pct_of_total

    def summary(self) -> str:
        completed = self.schedule["shares_to_trade"].sum()
        return (
            f"[{self.algo}] {self.symbol}  "
            f"Total: {self.total_shares:,}  Scheduled: {completed:,.0f}"
        )


class ExecutionAlgorithm(ABC):
    """Abstract base for execution algorithms."""

    def __init__(
        self,
        symbol:        str,
        total_shares:  int,
        n_periods:     int,
        max_pct_adv:   float = 0.10,
        adv:           float = 1_000_000,
    ) -> None:
        self.symbol       = symbol
        self.total_shares = total_shares
        self.n_periods    = n_periods
        self.max_pct_adv  = max_pct_adv
        self.adv          = adv

    @abstractmethod
    def schedule(self) -> ExecutionSchedule:
        """Return the execution schedule."""

    def _apply_adv_constraint(self, shares: np.ndarray) -> np.ndarray:
        """Cap each period's trade at max_pct_adv of ADV (per period)."""
        max_per_period = self.adv * self.max_pct_adv / self.n_periods
        return np.minimum(shares, max_per_period)


# ──────────────────────────────────────────────────────────────────────────────
# TWAP — Time-Weighted Average Price
# ──────────────────────────────────────────────────────────────────────────────

class TWAPAlgo(ExecutionAlgorithm):
    """
    Time-Weighted Average Price (TWAP).

    Executes equal share quantities in each time slice, regardless of volume.
    Simple but ignores intraday liquidity patterns.
    """

    def schedule(self) -> ExecutionSchedule:
        equal_share = self.total_shares / self.n_periods
        trades      = np.full(self.n_periods, equal_share)
        trades      = self._apply_adv_constraint(trades)

        df = pd.DataFrame(
            {
                "period":          np.arange(1, self.n_periods + 1),
                "shares_to_trade": trades,
                "pct_of_total":    trades / (self.total_shares + 1e-10),
                "cumulative_pct":  np.cumsum(trades) / (self.total_shares + 1e-10),
            }
        )
        return ExecutionSchedule(
            algo="TWAP",
            symbol=self.symbol,
            total_shares=self.total_shares,
            schedule=df,
        )


# ──────────────────────────────────────────────────────────────────────────────
# VWAP — Volume-Weighted Average Price
# ──────────────────────────────────────────────────────────────────────────────

class VWAPAlgo(ExecutionAlgorithm):
    """
    Volume-Weighted Average Price (VWAP).

    Participates proportionally to the expected intraday volume curve,
    targeting a given participation rate.
    """

    def __init__(
        self,
        symbol:           str,
        total_shares:     int,
        n_periods:        int,
        participation:    float = 0.10,    # target % of volume per slice
        volume_profile:   str   = "u_shaped",
        adv:              float = 1_000_000,
    ) -> None:
        super().__init__(symbol, total_shares, n_periods, adv=adv)
        self.participation  = participation
        self.vol_profile    = intraday_volume_profile(n_periods, volume_profile)

    def schedule(self) -> ExecutionSchedule:
        # Volume expected per slice
        period_vol  = self.adv * self.vol_profile
        # Target trades proportional to volume
        target      = period_vol * self.participation
        # Scale to exactly match total_shares
        scale       = self.total_shares / (target.sum() + 1e-10)
        trades      = target * scale
        trades      = self._apply_adv_constraint(trades)

        df = pd.DataFrame(
            {
                "period":          np.arange(1, self.n_periods + 1),
                "shares_to_trade": trades,
                "pct_of_total":    trades / (self.total_shares + 1e-10),
                "cumulative_pct":  np.cumsum(trades) / (self.total_shares + 1e-10),
                "period_volume":   period_vol,
                "participation":   trades / (period_vol + 1e-10),
            }
        )
        return ExecutionSchedule(
            algo="VWAP",
            symbol=self.symbol,
            total_shares=self.total_shares,
            schedule=df,
        )


# ──────────────────────────────────────────────────────────────────────────────
# IS — Implementation Shortfall (Perold 1988)
# ──────────────────────────────────────────────────────────────────────────────

class ISAlgo(ExecutionAlgorithm):
    """
    Implementation Shortfall minimising algorithm.

    Front-loads trades to reduce opportunity cost (delta-adjusted for urgency),
    trading off market impact vs timing risk using:

        w_t ∝ exp(-α · t / T)

    where α controls urgency (0 = TWAP, ∞ = immediate execution).
    """

    def __init__(
        self,
        symbol:        str,
        total_shares:  int,
        n_periods:     int,
        urgency:       float = 2.0,   # alpha in decay formula
        adv:           float = 1_000_000,
    ) -> None:
        super().__init__(symbol, total_shares, n_periods, adv=adv)
        self.urgency = urgency

    def schedule(self) -> ExecutionSchedule:
        t      = np.arange(self.n_periods)
        T      = self.n_periods
        weights = np.exp(-self.urgency * t / T)
        weights = weights / weights.sum()
        trades  = weights * self.total_shares
        trades  = self._apply_adv_constraint(trades)

        df = pd.DataFrame(
            {
                "period":          np.arange(1, self.n_periods + 1),
                "shares_to_trade": trades,
                "pct_of_total":    trades / (self.total_shares + 1e-10),
                "cumulative_pct":  np.cumsum(trades) / (self.total_shares + 1e-10),
            }
        )
        return ExecutionSchedule(
            algo="IS",
            symbol=self.symbol,
            total_shares=self.total_shares,
            schedule=df,
        )
