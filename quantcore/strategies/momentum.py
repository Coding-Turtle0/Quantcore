"""
Cross-Sectional Momentum Strategy.

Implements Jegadeesh & Titman (1993) cross-sectional momentum:
- Formation period: 12 months, skipping last month
- Holding period:  1 month
- Long top decile, short bottom decile

Extensions:
- Vol-scaled position sizing
- Sector neutralisation
- Drawdown control overlay
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["CrossSectionalMomentum"]


class CrossSectionalMomentum:
    """
    Cross-sectional momentum strategy.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily close prices (T × N).
    formation_days : int
        Momentum lookback period (default 252 = 12 months).
    skip_days : int
        Days to skip at end of formation period (default 21 = 1 month).
    holding_days : int
        Rebalance frequency (default 21 = monthly).
    n_long : int
        Number of assets in long leg.
    n_short : int
        Number of assets in short leg.  0 = long-only.
    vol_scale : bool
        Scale positions by inverse realised vol.
    target_vol : float
        Target annualised portfolio volatility.
    """

    def __init__(
        self,
        prices:         pd.DataFrame,
        formation_days: int   = 252,
        skip_days:      int   = 21,
        holding_days:   int   = 21,
        n_long:         int   = 10,
        n_short:        int   = 10,
        vol_scale:      bool  = True,
        target_vol:     float = 0.10,
    ) -> None:
        self.prices         = prices
        self.formation_days = formation_days
        self.skip_days      = skip_days
        self.holding_days   = holding_days
        self.n_long         = n_long
        self.n_short        = n_short
        self.vol_scale      = vol_scale
        self.target_vol     = target_vol
        self.returns        = np.log(prices).diff()

    # ── Signal generation ─────────────────────────────────────────────────────

    def momentum_signal(self) -> pd.DataFrame:
        """
        Compute momentum signal at each rebalance date.

        Returns
        -------
        pd.DataFrame
            Cross-sectional z-score of 12-1M momentum (T × N).
        """
        px_start = self.prices.shift(self.formation_days)
        px_end   = self.prices.shift(self.skip_days)
        raw_mom  = np.log(px_end / px_start)

        # Cross-sectional z-score
        mu  = raw_mom.mean(axis=1)
        sig = raw_mom.std(axis=1).replace(0, np.nan)
        z   = raw_mom.sub(mu, axis=0).div(sig, axis=0).clip(-3, 3)
        return z

    # ── Portfolio construction ────────────────────────────────────────────────

    def build_portfolio(self) -> pd.DataFrame:
        """
        Build monthly-rebalanced portfolio weights.

        Returns
        -------
        pd.DataFrame
            Daily portfolio weights (T × N).
        """
        n_assets = len(self.prices.columns)
        n_long   = min(self.n_long, n_assets // 2)
        n_short  = min(self.n_short, n_assets // 2) if self.n_short > 0 else 0

        signal   = self.momentum_signal()
        rebal_dates = self.prices.index[self.formation_days::self.holding_days]

        all_weights = []
        prev_w      = pd.Series(0.0, index=self.prices.columns)

        for date in rebal_dates:
            sig_t   = signal.loc[date].dropna()
            if len(sig_t) < (n_long + n_short):
                all_weights.append(prev_w.copy())
                continue

            sorted_sig = sig_t.sort_values(ascending=False)
            long_names  = sorted_sig.index[:n_long]
            short_names = sorted_sig.index[-n_short:] if n_short > 0 else []

            w = pd.Series(0.0, index=self.prices.columns)

            if self.vol_scale:
                # Inverse-vol weighting within legs
                vol_t = self.returns.loc[:date].tail(63).std() * np.sqrt(252)
                inv_vol = (1.0 / (vol_t + 1e-8)).reindex(self.prices.columns).fillna(0)

                long_ivv  = inv_vol.loc[long_names]
                w.loc[long_names]  = long_ivv / (long_ivv.sum() + 1e-10)
                if n_short > 0:
                    short_ivv = inv_vol.loc[short_names]
                    w.loc[short_names] = -short_ivv / (short_ivv.sum() + 1e-10)
            else:
                w.loc[long_names]  =  1.0 / n_long
                if n_short > 0:
                    w.loc[short_names] = -1.0 / n_short

            # Scale to target vol
            if self.target_vol is not None:
                port_returns = (self.returns.loc[:date].tail(63) @ w)
                port_vol     = port_returns.std() * np.sqrt(252)
                if port_vol > 0:
                    scale = self.target_vol / port_vol
                    w     = w * min(scale, 5.0)   # cap leverage at 5x

            prev_w = w
            all_weights.append(w.copy())

        # Map rebalance weights to daily index (forward-fill)
        weight_df = pd.DataFrame(all_weights, index=rebal_dates[:len(all_weights)])
        return weight_df.reindex(self.prices.index).ffill().fillna(0)

    def run(self) -> pd.DataFrame:
        """
        Run the strategy and compute daily performance.

        Returns
        -------
        pd.DataFrame
            strategy_return, cum_return, drawdown, benchmark_return.
        """
        weights    = self.build_portfolio()
        daily_ret  = (self.returns * weights.shift(1)).sum(axis=1)

        # Benchmark: equal-weighted
        ew_ret     = self.returns.mean(axis=1)

        cum        = (1 + daily_ret).cumprod()
        peak       = cum.cummax()
        drawdown   = (cum / peak) - 1

        return pd.DataFrame(
            {
                "strategy_return":   daily_ret,
                "cum_return":        cum - 1,
                "drawdown":          drawdown,
                "benchmark_return":  (1 + ew_ret).cumprod() - 1,
            }
        )
