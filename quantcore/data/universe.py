"""
Asset universe management.

Handles constituents, market-cap weighting, sector assignments,
and point-in-time filtering (avoids look-ahead bias).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["AssetUniverse"]


class AssetUniverse:
    """
    Manage a liquid equity universe with sector/cap bucketing.

    Parameters
    ----------
    prices : pd.DataFrame
        Close prices (T × N).
    market_caps : pd.DataFrame
        Market capitalisation in $ (T × N).
    sectors : dict[str, list[str]], optional
        Mapping sector_name → list of asset names.  If None, assets are
        randomly assigned to 11 GICS sectors.
    """

    GICS_SECTORS = [
        "Energy", "Materials", "Industrials", "Consumer Discretionary",
        "Consumer Staples", "Health Care", "Financials", "IT",
        "Communication Services", "Utilities", "Real Estate",
    ]

    def __init__(
        self,
        prices:      pd.DataFrame,
        market_caps: pd.DataFrame,
        sectors:     dict[str, list[str]] | None = None,
        seed:        int = 42,
    ) -> None:
        self.prices      = prices
        self.market_caps = market_caps
        self.assets      = list(prices.columns)
        self.dates       = prices.index

        rng = np.random.default_rng(seed)
        if sectors is None:
            assignments = rng.choice(self.GICS_SECTORS, size=len(self.assets))
            self._sector_map: dict[str, str] = dict(zip(self.assets, assignments))
        else:
            self._sector_map = {
                asset: sector
                for sector, asset_list in sectors.items()
                for asset in asset_list
            }

    # ── Properties ─────────────────────────────────────────────────────────

    @property
    def sector_series(self) -> pd.Series:
        return pd.Series(self._sector_map, name="sector")

    @property
    def n_assets(self) -> int:
        return len(self.assets)

    # ── Filters ─────────────────────────────────────────────────────────────

    def liquid_filter(
        self,
        date:       pd.Timestamp,
        min_mcap:   float = 1e9,
        min_price:  float = 5.0,
    ) -> list[str]:
        """
        Return assets passing minimum market-cap and price screens
        on the given date (point-in-time safe).
        """
        idx  = self.dates.searchsorted(date)
        idx  = min(idx, len(self.dates) - 1)
        mc   = self.market_caps.iloc[idx]
        px   = self.prices.iloc[idx]
        mask = (mc >= min_mcap) & (px >= min_price)
        return list(mask[mask].index)

    def sector_weights(self, date: pd.Timestamp) -> pd.Series:
        """Market-cap sector weights on a given date."""
        idx  = self.dates.searchsorted(date)
        idx  = min(idx, len(self.dates) - 1)
        mc   = self.market_caps.iloc[idx]
        sec  = mc.groupby(self._sector_map).sum()
        return sec / sec.sum()

    def cap_buckets(
        self, date: pd.Timestamp, n_buckets: int = 3
    ) -> pd.Series:
        """
        Bucket assets into Large / Mid / Small cap (or n_buckets buckets)
        using market-cap percentiles on the given date.
        """
        idx    = self.dates.searchsorted(date)
        idx    = min(idx, len(self.dates) - 1)
        mc     = self.market_caps.iloc[idx]
        labels = ["Small", "Mid", "Large"][:n_buckets]
        buckets = pd.qcut(mc, q=n_buckets, labels=labels)
        return buckets.rename("cap_bucket")

    def market_cap_weights(self, date: pd.Timestamp) -> pd.Series:
        """Float-adjusted market-cap weights (benchmark weights)."""
        idx = self.dates.searchsorted(date)
        idx = min(idx, len(self.dates) - 1)
        mc  = self.market_caps.iloc[idx]
        return (mc / mc.sum()).rename("mcw")

    def rebalance_dates(self, freq: str = "M") -> pd.DatetimeIndex:
        """Return business day rebalance dates at the given frequency."""
        return pd.bdate_range(
            start=self.dates[0], end=self.dates[-1], freq=freq
        )
