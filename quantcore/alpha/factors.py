"""
Cross-sectional equity factor library.

Implements the canonical Fama-French / Barra-style risk factors used across
the industry.  Each factor is computed as a raw signal, then cross-sectionally
z-score standardised (optionally with sector neutralisation).

Factors
-------
momentum_12_1   12-month return skipping last month (Jegadeesh & Titman 1993)
short_reversal  1-month return (DeBondt & Thaler reversal)
value           Book-to-Price ratio (Fama & French 1992)
quality         Gross Profitability (Novy-Marx 2013)
low_volatility  Negative realised volatility (Ang et al. 2006)
earnings_yield  Earnings-to-Price ratio
size            Negative log market cap (Banz 1981)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["FactorLibrary", "FactorStats"]


# ──────────────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────────────

def _cs_zscore(df: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """Cross-sectional z-score with outlier winsorisation."""
    mu  = df.mean(axis=1)
    sig = df.std(axis=1).replace(0, np.nan)
    z   = df.sub(mu, axis=0).div(sig, axis=0)
    return z.clip(-clip, clip)


def _cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank (0–1 normalised)."""
    return df.rank(axis=1, pct=True)


# ──────────────────────────────────────────────────────────────────────────────
# Factor statistics container
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class FactorStats:
    name:          str
    ic_mean:       float
    ic_std:        float
    icir:          float
    t_stat:        float
    p_value:       float
    hit_rate:      float    # % months IC > 0
    auto_corr:     float    # factor autocorrelation (turnover proxy)
    spread_ret:    float    # Q5-Q1 annualised return

    def __str__(self) -> str:
        return (
            f"{self.name:<22} IC={self.ic_mean:+.4f}  ICIR={self.icir:+.3f}  "
            f"t={self.t_stat:+.2f}  hit={self.hit_rate:.1%}  "
            f"spread={self.spread_ret:+.2%}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Factor Library
# ──────────────────────────────────────────────────────────────────────────────

class FactorLibrary:
    """
    Compute and store cross-sectional equity factors.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily close prices (T × N).
    returns : pd.DataFrame
        Daily log returns (T × N).
    fundamentals : pd.DataFrame
        Multi-column DataFrame with columns (metric, asset).
        Expected top-level keys: book_value, earnings, gross_profit, market_cap.
    """

    def __init__(
        self,
        prices:       pd.DataFrame,
        returns:      pd.DataFrame,
        fundamentals: pd.DataFrame,
    ) -> None:
        self.prices       = prices
        self.returns      = returns
        self.fundamentals = fundamentals
        self._factors:    dict[str, pd.DataFrame] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def compute_all(self, standardise: bool = True) -> dict[str, pd.DataFrame]:
        """
        Compute all factor signals.

        Returns
        -------
        dict[str, pd.DataFrame]
            Factor name → (T × N) DataFrame of z-scores.
        """
        self._factors = {}
        self._factors["momentum_12_1"]    = self.momentum_12_1()
        self._factors["short_reversal"]   = self.short_reversal()
        self._factors["value"]            = self.value()
        self._factors["quality"]          = self.quality()
        self._factors["low_volatility"]   = self.low_volatility()
        self._factors["earnings_yield"]   = self.earnings_yield()
        self._factors["size"]             = self.size()

        if standardise:
            self._factors = {
                k: _cs_zscore(v) for k, v in self._factors.items()
            }
        return self._factors

    def momentum_12_1(self, skip_month: int = 21, lookback: int = 252) -> pd.DataFrame:
        """
        12-1 momentum: cumulative return from t-252 to t-21.
        Skipping the last month avoids short-term reversal contamination.
        """
        # log return from -lookback to -skip_month
        px_start = self.prices.shift(lookback)
        px_end   = self.prices.shift(skip_month)
        return np.log(px_end / px_start)

    def short_reversal(self, lookback: int = 21) -> pd.DataFrame:
        """1-month reversal (negative 1-month return)."""
        return -np.log(self.prices / self.prices.shift(lookback))

    def value(self) -> pd.DataFrame:
        """
        Book-to-Price ratio.
        High B/P → value stock (positive signal).
        """
        try:
            book  = self.fundamentals["book_value"]
            mcap  = self.fundamentals["market_cap"]
            return (book / mcap).replace([np.inf, -np.inf], np.nan)
        except KeyError:
            return pd.DataFrame(
                np.nan, index=self.prices.index, columns=self.prices.columns
            )

    def quality(self) -> pd.DataFrame:
        """
        Gross Profitability / Total Assets proxy.
        Uses gross_profit / book_value as a return-on-assets proxy.
        """
        try:
            gp   = self.fundamentals["gross_profit"]
            book = self.fundamentals["book_value"]
            return (gp / book.replace(0, np.nan)).replace(
                [np.inf, -np.inf], np.nan
            )
        except KeyError:
            return pd.DataFrame(
                np.nan, index=self.prices.index, columns=self.prices.columns
            )

    def low_volatility(self, window: int = 63) -> pd.DataFrame:
        """
        Negative 63-day realised volatility (annualised).
        Low-vol anomaly: lower vol stocks tend to outperform (Ang et al.).
        """
        ann_vol = self.returns.rolling(window).std() * np.sqrt(252)
        return -ann_vol   # negative → low vol gets positive score

    def earnings_yield(self) -> pd.DataFrame:
        """Earnings / Price (inverse P/E)."""
        try:
            eps  = self.fundamentals["earnings"] / self.fundamentals.get(
                "shares", self.fundamentals["market_cap"] / self.prices
            )
            return (eps / self.prices).replace([np.inf, -np.inf], np.nan)
        except KeyError:
            return pd.DataFrame(
                np.nan, index=self.prices.index, columns=self.prices.columns
            )

    def size(self) -> pd.DataFrame:
        """
        Small-cap factor: negative log market cap.
        Positive score → smaller cap (size premium).
        """
        try:
            mcap = self.fundamentals["market_cap"]
            return -np.log(mcap.replace(0, np.nan))
        except KeyError:
            return -np.log(self.prices)

    # ── Factor Statistics ─────────────────────────────────────────────────────

    def factor_stats(
        self,
        forward_returns: pd.DataFrame,
        factor_name: str | None = None,
    ) -> list[FactorStats]:
        """
        Compute IC-based factor statistics against forward returns.

        Parameters
        ----------
        forward_returns : pd.DataFrame
            Forward N-day returns (T × N).  Typically ``returns.shift(-21)``
            for 1-month-ahead.
        factor_name : str, optional
            Compute stats only for this factor.  If None, all stored factors.

        Returns
        -------
        list[FactorStats]
        """
        if not self._factors:
            self.compute_all()

        factors_to_eval = (
            {factor_name: self._factors[factor_name]}
            if factor_name
            else self._factors
        )

        results = []
        for name, factor_df in factors_to_eval.items():
            ic_series = self._rolling_ic(factor_df, forward_returns)
            ic_series = ic_series.dropna()

            if len(ic_series) == 0:
                continue

            ic_mean   = float(ic_series.mean())
            ic_std    = float(ic_series.std())
            icir      = ic_mean / (ic_std + 1e-8)
            t_stat, p = stats.ttest_1samp(ic_series, 0)
            hit_rate  = float((ic_series > 0).mean())
            auto_corr = float(ic_series.autocorr(lag=1)) if len(ic_series) > 1 else 0.0

            spread = self._quintile_spread(factor_df, forward_returns)

            results.append(
                FactorStats(
                    name=name,
                    ic_mean=ic_mean,
                    ic_std=ic_std,
                    icir=icir,
                    t_stat=float(t_stat),
                    p_value=float(p),
                    hit_rate=hit_rate,
                    auto_corr=auto_corr,
                    spread_ret=spread,
                )
            )
        return results

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _rolling_ic(
        factor: pd.DataFrame,
        fwd_ret: pd.DataFrame,
        method: str = "spearman",
    ) -> pd.Series:
        """
        Monthly cross-sectional Information Coefficient (Spearman rank correlation).
        """
        common_idx = factor.index.intersection(fwd_ret.index)
        f  = factor.loc[common_idx].resample("ME").last()
        fr = fwd_ret.loc[common_idx].resample("ME").last()

        ic_vals = []
        for dt in f.index:
            if dt not in fr.index:
                ic_vals.append(np.nan)
                continue
            fi  = f.loc[dt].dropna()
            fri = fr.loc[dt].reindex(fi.index).dropna()
            fi  = fi.reindex(fri.index)
            if len(fi) < 10:
                ic_vals.append(np.nan)
                continue
            rho, _ = stats.spearmanr(fi.values, fri.values)
            ic_vals.append(rho)

        return pd.Series(ic_vals, index=f.index, name="IC")

    @staticmethod
    def _quintile_spread(
        factor: pd.DataFrame,
        fwd_ret: pd.DataFrame,
    ) -> float:
        """
        Annualised Q5 (top) minus Q1 (bottom) quintile spread return.
        """
        common_idx = factor.index.intersection(fwd_ret.index)
        f   = factor.loc[common_idx].resample("ME").last()
        fr  = fwd_ret.loc[common_idx].resample("ME").last()

        q5_rets, q1_rets = [], []
        for dt in f.index:
            if dt not in fr.index:
                continue
            fi  = f.loc[dt].dropna()
            fri = fr.loc[dt].reindex(fi.index).dropna()
            fi  = fi.reindex(fri.index)
            if len(fi) < 5:
                continue
            q = pd.qcut(fi, 5, labels=False, duplicates="drop")
            q5_rets.append(fri[q == 4].mean())
            q1_rets.append(fri[q == 0].mean())

        if not q5_rets:
            return np.nan
        spread_monthly = np.nanmean(q5_rets) - np.nanmean(q1_rets)
        return float(spread_monthly * 12)  # annualise
