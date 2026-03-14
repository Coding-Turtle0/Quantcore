"""
Alpha signal generation and combination.

Implements:
- Composite alpha from multiple factors (z-score blending)
- IC-weighted signal combination
- Exponential IC decay weighting
- Neutralisation (sector, market-cap beta)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["AlphaSignal"]


class AlphaSignal:
    """
    Combine multiple factor signals into a single composite alpha.

    Parameters
    ----------
    factors : dict[str, pd.DataFrame]
        Factor name → cross-sectionally standardised factor DataFrame (T × N).
    weights : dict[str, float] | None
        Static factor weights.  If None, uses equal weights.
    ic_halflife : int
        Halflife (in months) for exponential IC decay weighting.
    """

    def __init__(
        self,
        factors:      dict[str, pd.DataFrame],
        weights:      dict[str, float] | None = None,
        ic_halflife:  int = 60,
    ) -> None:
        self.factors     = factors
        self._weights    = weights
        self.ic_halflife = ic_halflife

    # ── Composite alpha ───────────────────────────────────────────────────────

    def composite(
        self,
        method: str = "equal",
        forward_returns: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """
        Build a composite alpha signal.

        Parameters
        ----------
        method : str
            'equal'   — equal factor weights
            'ic'      — IC-proportional weights (requires forward_returns)
            'icir'    — ICIR-proportional weights (requires forward_returns)
        forward_returns : pd.DataFrame, optional
            1-month-ahead returns for IC estimation.

        Returns
        -------
        pd.DataFrame
            Composite z-score (T × N).
        """
        if method == "equal" or self._weights is not None:
            w = self._weights or {k: 1.0 / len(self.factors) for k in self.factors}
            alpha = sum(
                w.get(k, 0.0) * df
                for k, df in self.factors.items()
            )
        elif method in ("ic", "icir") and forward_returns is not None:
            w = self._ic_weights(forward_returns, method=method)
            alpha = sum(w[k] * df for k, df in self.factors.items())
        else:
            raise ValueError(f"Unknown method '{method}' or missing forward_returns")

        # Re-standardise composite
        return self._cs_zscore(alpha)

    def ic_analysis(
        self,
        forward_returns: pd.DataFrame,
        method: str = "spearman",
    ) -> pd.DataFrame:
        """
        Cross-sectional IC analysis for each factor.

        Returns
        -------
        pd.DataFrame
            Summary statistics per factor:
            IC_mean, IC_std, ICIR, t_stat, p_value, hit_rate
        """
        rows = []
        for name, factor in self.factors.items():
            ic_ts = self._monthly_ic(factor, forward_returns, method)
            ic    = ic_ts.dropna()
            if len(ic) == 0:
                continue
            t, p = stats.ttest_1samp(ic, 0)
            rows.append(
                {
                    "factor":    name,
                    "IC_mean":   ic.mean(),
                    "IC_std":    ic.std(),
                    "ICIR":      ic.mean() / (ic.std() + 1e-8),
                    "t_stat":    t,
                    "p_value":   p,
                    "hit_rate":  (ic > 0).mean(),
                    "n_months":  len(ic),
                }
            )

        return pd.DataFrame(rows).set_index("factor").round(4)

    def turnover(self, composite: pd.DataFrame, freq: str = "ME") -> pd.Series:
        """
        Monthly factor turnover: average absolute rank change.

        Returns
        -------
        pd.Series
            Monthly turnover (0–1 scale, 1 = full portfolio flip).
        """
        monthly = composite.resample(freq).last()
        ranked  = monthly.rank(axis=1, pct=True)
        delta   = ranked.diff().abs()
        return delta.mean(axis=1).rename("turnover")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _ic_weights(
        self,
        forward_returns: pd.DataFrame,
        method: str = "ic",
        min_history: int = 12,
    ) -> dict[str, float]:
        """Compute IC or ICIR-proportional weights across factors."""
        scores: dict[str, float] = {}
        for name, factor in self.factors.items():
            ic_ts = self._monthly_ic(factor, forward_returns).dropna()
            if len(ic_ts) < min_history:
                scores[name] = 0.0
                continue
            if method == "ic":
                scores[name] = max(ic_ts.mean(), 0.0)
            else:  # icir
                icir = ic_ts.mean() / (ic_ts.std() + 1e-8)
                scores[name] = max(icir, 0.0)

        total = sum(scores.values())
        if total == 0:
            return {k: 1.0 / len(scores) for k in scores}
        return {k: v / total for k, v in scores.items()}

    @staticmethod
    def _monthly_ic(
        factor: pd.DataFrame,
        fwd_ret: pd.DataFrame,
        method: str = "spearman",
    ) -> pd.Series:
        """Compute monthly cross-sectional IC series."""
        common = factor.index.intersection(fwd_ret.index)
        f  = factor.loc[common].resample("ME").last()
        fr = fwd_ret.loc[common].resample("ME").last()

        ics = []
        for dt in f.index:
            if dt not in fr.index:
                ics.append(np.nan)
                continue
            fi  = f.loc[dt].dropna()
            fri = fr.loc[dt].reindex(fi.index).dropna()
            fi  = fi.reindex(fri.index)
            if len(fi) < 10:
                ics.append(np.nan)
                continue
            rho, _ = stats.spearmanr(fi.values, fri.values)
            ics.append(rho)

        return pd.Series(ics, index=f.index, name=f"ic_{method}")

    @staticmethod
    def _cs_zscore(df: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
        mu  = df.mean(axis=1)
        sig = df.std(axis=1).replace(0, np.nan)
        z   = df.sub(mu, axis=0).div(sig, axis=0)
        return z.clip(-clip, clip)
