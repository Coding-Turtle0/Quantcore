"""
Synthetic market data generator.

Produces realistic correlated equity return series with embedded factor structure,
fundamental data, and intraday volume profiles — suitable for research backtests.

The return process follows a Barra-style factor model:

    r_it = Σ_k β_ik * f_kt + ε_it

where:
    β_ik  — asset i loading on factor k
    f_kt  — factor k return on day t  (AR(1) with mean-reversion)
    ε_it  — idiosyncratic return (heteroskedastic, GJR-GARCH-like)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pandas as pd

__all__ = ["MarketDataGenerator", "MarketData"]

# ──────────────────────────────────────────────────────────────────────────────
# Data container
# ──────────────────────────────────────────────────────────────────────────────

class MarketData(NamedTuple):
    prices:       pd.DataFrame   # Close prices        (T × N)
    returns:      pd.DataFrame   # Daily log-returns   (T × N)
    volumes:      pd.DataFrame   # Daily volumes ($)   (T × N)
    fundamentals: pd.DataFrame   # Annual fundms       (T × N, multi-col)
    factor_returns: pd.DataFrame # True factor returns (T × K)
    betas:        pd.DataFrame   # Factor loadings     (N × K)


# ──────────────────────────────────────────────────────────────────────────────
# Generator
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class MarketDataGenerator:
    """
    Generate correlated synthetic equity data with factor structure.

    Parameters
    ----------
    n_assets : int
        Number of assets in the universe.
    n_factors : int
        Number of systematic risk factors.
    seed : int
        Random seed for reproducibility.
    """

    n_assets:   int = 100
    n_factors:  int = 5
    seed:       int = 42

    # Factor names correspond to classic equity risk factors
    _factor_names: list[str] = field(
        default_factory=lambda: [
            "market", "momentum", "value", "quality", "low_vol"
        ],
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        if self.n_factors != len(self._factor_names):
            self._factor_names = [f"factor_{i}" for i in range(self.n_factors)]

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(
        self,
        start: str = "2018-01-01",
        end:   str = "2024-12-31",
    ) -> MarketData:
        """
        Generate a full synthetic dataset over the specified date range.

        Returns
        -------
        MarketData
            Named tuple containing prices, returns, volumes, fundamentals,
            factor returns, and factor loadings (betas).
        """
        dates = pd.bdate_range(start=start, end=end)
        T = len(dates)

        betas         = self._generate_betas()
        factor_rets   = self._generate_factor_returns(T)
        idio_rets     = self._generate_idiosyncratic_returns(T)

        # r_it = β_i · F_t + ε_it
        log_returns_arr = factor_rets.values @ betas.values.T + idio_rets

        # Clip extreme returns (> ±10%) to simulate circuit-breaker / data errors
        log_returns_arr = np.clip(log_returns_arr, -0.10, 0.10)

        asset_names = [f"ASSET_{i:03d}" for i in range(self.n_assets)]

        returns_df = pd.DataFrame(log_returns_arr, index=dates, columns=asset_names)

        # Reconstruct prices from log-returns (starting near $100 ± 20%)
        s0 = self._rng.uniform(80, 120, size=self.n_assets)
        prices_df = self._returns_to_prices(returns_df, s0)

        volumes_df    = self._generate_volumes(prices_df)
        fundamentals_df = self._generate_fundamentals(prices_df, dates)

        betas_df = pd.DataFrame(
            betas.values, index=asset_names, columns=self._factor_names
        )
        factor_rets_df = pd.DataFrame(
            factor_rets.values, index=dates, columns=self._factor_names
        )

        return MarketData(
            prices=prices_df,
            returns=returns_df,
            volumes=volumes_df,
            fundamentals=fundamentals_df,
            factor_returns=factor_rets_df,
            betas=betas_df,
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _generate_betas(self) -> pd.DataFrame:
        """
        Asset factor loadings.

        Market beta ~ N(1.0, 0.3²), clipped [0.3, 2.0].
        Style betas ~ N(0, 0.5²) standardised to unit cross-sectional variance.
        """
        betas = np.zeros((self.n_assets, self.n_factors))

        # Market factor
        betas[:, 0] = np.clip(
            self._rng.normal(1.0, 0.3, self.n_assets), 0.3, 2.0
        )
        # Style factors — cross-sectionally standardised, clipped to ±1.5
        for k in range(1, self.n_factors):
            raw = self._rng.normal(0.0, 0.5, self.n_assets)
            std = (raw - raw.mean()) / (raw.std() + 1e-8)
            betas[:, k] = np.clip(std, -1.5, 1.5)

        return pd.DataFrame(betas)

    def _generate_factor_returns(self, T: int) -> pd.DataFrame:
        """
        Factor returns as AR(1) processes.

        Market factor: μ=5%/yr, σ=15%/yr (daily scaled)
        Style factors: μ=3%/yr, σ=8%/yr with mean-reversion θ=0.05
        """
        ann = 252
        factor_rets = np.zeros((T, self.n_factors))

        # Market factor (random walk with drift)
        mu_mkt  = 0.05 / ann
        sig_mkt = 0.15 / np.sqrt(ann)
        factor_rets[:, 0] = (
            mu_mkt + sig_mkt * self._rng.standard_normal(T)
        )

        # Style factors — mean-reverting AR(1)
        mu_style  = 0.03 / ann
        sig_style = 0.08 / np.sqrt(ann)
        theta     = 0.05   # mean-reversion speed (daily)

        for k in range(1, self.n_factors):
            f = np.zeros(T)
            eps = self._rng.standard_normal(T)
            for t in range(1, T):
                f[t] = f[t - 1] + theta * (mu_style - f[t - 1]) + sig_style * eps[t]
            factor_rets[:, k] = f

        return pd.DataFrame(factor_rets)

    def _generate_idiosyncratic_returns(self, T: int) -> np.ndarray:
        """
        Heteroskedastic idiosyncratic returns with GARCH(1,1)-like vol clustering.

        σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}
        """
        omega = 1e-6
        alpha = 0.08
        beta  = 0.88
        sig_long_run = np.sqrt(omega / (1 - alpha - beta))

        idio = np.zeros((T, self.n_assets))
        sig2 = np.full(self.n_assets, sig_long_run ** 2)

        raw_eps = self._rng.standard_normal((T, self.n_assets))

        for t in range(T):
            eps_t    = raw_eps[t] * np.sqrt(sig2)
            idio[t]  = eps_t
            sig2     = omega + alpha * eps_t ** 2 + beta * sig2
            sig2     = np.clip(sig2, 1e-10, 0.25 ** 2)

        return idio

    @staticmethod
    def _returns_to_prices(returns: pd.DataFrame, s0: np.ndarray) -> pd.DataFrame:
        """Convert log-return series to price series."""
        log_prices = returns.cumsum()
        prices = pd.DataFrame(
            s0[np.newaxis, :] * np.exp(log_prices.values),
            index=returns.index,
            columns=returns.columns,
        )
        return prices.round(2)

    def _generate_volumes(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Daily dollar volume ~ $1M–$500M ADV with day-of-week seasonality
        and occasional volume spikes (earnings / macro events).
        """
        T, N = prices.shape
        rng  = self._rng

        # Base ADV (in shares, scaled so dollar vol ≈ $1M–500M)
        base_adv = rng.lognormal(mean=12.0, sigma=1.5, size=N)  # shares

        # Day-of-week multiplier (higher volume Mon/Fri)
        dow = prices.index.dayofweek.values  # 0=Mon, 4=Fri
        dow_mult = np.where(dow == 0, 1.10, np.where(dow == 4, 1.08, 1.0))

        # Random multiplier with log-normal noise
        noise = rng.lognormal(mean=0.0, sigma=0.30, size=(T, N))

        # Occasional spikes (earnings season ~4×/yr)
        spike_mask = rng.random((T, N)) < (4 / 252)
        spike_mult = np.where(spike_mask, rng.uniform(2, 8, (T, N)), 1.0)

        raw_vol = (
            base_adv[np.newaxis, :]
            * dow_mult[:, np.newaxis]
            * noise
            * spike_mult
        )

        # Convert shares → dollars
        dollar_vol = raw_vol * prices.values
        return pd.DataFrame(
            dollar_vol.round(0),
            index=prices.index,
            columns=prices.columns,
        )

    def _generate_fundamentals(
        self,
        prices: pd.DataFrame,
        dates:  pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """
        Annual fundamental data: book value, earnings, market cap.
        Resampled to daily (forward-filled, simulating quarterly filings).
        """
        rng = self._rng
        N   = self.n_assets

        # Annual dates (fiscal year end, Dec 31)
        annual_dates = pd.date_range(
            start=dates[0], end=dates[-1], freq="YE"
        )

        records = []
        for d in annual_dates:
            idx  = prices.index.searchsorted(d)
            idx  = min(idx, len(prices) - 1)
            px   = prices.iloc[idx].values

            shares       = rng.lognormal(mean=19.5, sigma=1.0, size=N)   # ~300M shares
            market_cap   = px * shares
            book_per_shr = rng.lognormal(mean=3.5, sigma=0.8, size=N)     # ~$30 book value
            book_value   = book_per_shr * shares
            roe          = rng.normal(0.13, 0.07, size=N)                  # ROE 13% avg
            earnings     = book_value * roe
            gross_profit = earnings * rng.uniform(1.5, 3.0, size=N)       # gross > net

            df = pd.DataFrame(
                {
                    "date":        d,
                    "asset":       prices.columns,
                    "market_cap":  market_cap,
                    "book_value":  book_value,
                    "earnings":    earnings,
                    "gross_profit": gross_profit,
                    "shares":      shares,
                    "roe":         roe,
                }
            )
            records.append(df)

        fund_long = pd.concat(records, ignore_index=True)

        # Pivot to wide and forward-fill to daily
        fund_wide = {}
        for col in ["market_cap", "book_value", "earnings", "gross_profit", "roe"]:
            piv = fund_long.pivot(index="date", columns="asset", values=col)
            piv = piv.reindex(dates).ffill().bfill()
            fund_wide[col] = piv

        # Build MultiIndex DataFrame
        combined = pd.concat(fund_wide, axis=1)
        return combined
