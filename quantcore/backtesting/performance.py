"""
Performance analytics suite.

Computes industry-standard metrics used by hedge funds and asset managers:
- Risk-adjusted returns: Sharpe, Sortino, Calmar, Information Ratio
- Drawdown analysis: max drawdown, drawdown duration, underwater curve
- Factor attribution: alpha, beta, R²
- Trade statistics: hit rate, profit factor, avg win/loss

All return metrics are annualised assuming 252 trading days/year.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["PerformanceAnalytics", "PerformanceReport"]


@dataclass
class PerformanceReport:
    """Complete performance report for a strategy."""
    # Return metrics
    total_return:       float
    annualised_return:  float
    annualised_vol:     float
    sharpe_ratio:       float
    sortino_ratio:      float
    calmar_ratio:       float
    # Risk metrics
    max_drawdown:       float
    max_drawdown_days:  int
    var_95:             float
    cvar_95:            float
    skewness:           float
    excess_kurtosis:    float
    # vs Benchmark
    alpha:              float
    beta:               float
    r_squared:          float
    information_ratio:  float
    tracking_error:     float
    # Trade statistics
    win_rate:           float
    profit_factor:      float
    avg_monthly_turnover: float
    n_trades:           int

    def print(self) -> None:
        """Pretty-print the performance report."""
        sep = "═" * 58
        print(f"\n{sep}")
        print(f"{'QuantCore Backtest Performance Report':^58}")
        print(sep)
        print(f"  {'Total Return':<30} {self.total_return:>+10.2%}")
        print(f"  {'Ann. Return':<30} {self.annualised_return:>+10.2%}")
        print(f"  {'Ann. Volatility':<30} {self.annualised_vol:>10.2%}")
        print(f"  {'Sharpe Ratio':<30} {self.sharpe_ratio:>10.3f}")
        print(f"  {'Sortino Ratio':<30} {self.sortino_ratio:>10.3f}")
        print(f"  {'Calmar Ratio':<30} {self.calmar_ratio:>10.3f}")
        print(f"  {'─'*56}")
        print(f"  {'Max Drawdown':<30} {self.max_drawdown:>10.2%}")
        print(f"  {'Max Drawdown Duration':<30} {self.max_drawdown_days:>10} days")
        print(f"  {'95% VaR (1-day)':<30} {self.var_95:>10.2%}")
        print(f"  {'95% CVaR (1-day)':<30} {self.cvar_95:>10.2%}")
        print(f"  {'Skewness':<30} {self.skewness:>10.3f}")
        print(f"  {'Excess Kurtosis':<30} {self.excess_kurtosis:>10.3f}")
        print(f"  {'─'*56}")
        print(f"  {'Alpha (ann.)':<30} {self.alpha:>+10.2%}")
        print(f"  {'Beta':<30} {self.beta:>10.3f}")
        print(f"  {'R-squared':<30} {self.r_squared:>10.3f}")
        print(f"  {'Information Ratio':<30} {self.information_ratio:>10.3f}")
        print(f"  {'Tracking Error (ann.)':<30} {self.tracking_error:>10.2%}")
        print(f"  {'─'*56}")
        print(f"  {'Win Rate (monthly)':<30} {self.win_rate:>10.2%}")
        print(f"  {'Profit Factor':<30} {self.profit_factor:>10.3f}")
        print(f"  {'Avg Monthly Turnover':<30} {self.avg_monthly_turnover:>10.2%}")
        print(f"  {'Number of Trades':<30} {self.n_trades:>10,}")
        print(f"{sep}\n")

    def to_series(self) -> pd.Series:
        from dataclasses import asdict
        return pd.Series(asdict(self))


class PerformanceAnalytics:
    """
    Compute comprehensive performance metrics.

    Parameters
    ----------
    returns : pd.Series
        Daily strategy log-returns.
    benchmark : pd.Series, optional
        Daily benchmark log-returns (e.g., equal-weighted index).
    risk_free_rate : float
        Annualised risk-free rate (default 5.25%).
    weights_history : pd.DataFrame, optional
        Portfolio weights over time (T × N) for turnover calculation.
    n_trades : int
        Total number of trades executed.
    """

    ANN = 252

    def __init__(
        self,
        returns:          pd.Series,
        benchmark:        pd.Series | None = None,
        risk_free_rate:   float             = 0.0525,
        weights_history:  pd.DataFrame | None = None,
        n_trades:         int               = 0,
    ) -> None:
        self.returns         = returns.dropna()
        self.benchmark       = benchmark.dropna() if benchmark is not None else None
        self.rf              = risk_free_rate / self.ANN
        self.weights_history = weights_history
        self.n_trades        = n_trades

    # ── Return metrics ────────────────────────────────────────────────────────

    def total_return(self) -> float:
        return float((1 + self.returns).prod() - 1)

    def annualised_return(self) -> float:
        n   = len(self.returns)
        tot = (1 + self.returns).prod()
        return float(tot ** (self.ANN / n) - 1) if n > 0 else 0.0

    def annualised_vol(self) -> float:
        return float(self.returns.std() * np.sqrt(self.ANN))

    def sharpe_ratio(self) -> float:
        excess = self.returns - self.rf
        return float(excess.mean() / (excess.std() + 1e-10) * np.sqrt(self.ANN))

    def sortino_ratio(self) -> float:
        excess   = self.returns - self.rf
        neg_rets = excess[excess < 0]
        downside_std = float(neg_rets.std() * np.sqrt(self.ANN))
        ann_excess   = float(excess.mean() * self.ANN)
        return ann_excess / (downside_std + 1e-10)

    def calmar_ratio(self) -> float:
        mdd = self.max_drawdown()
        return float(self.annualised_return() / (-mdd + 1e-10))

    # ── Drawdown analysis ─────────────────────────────────────────────────────

    def max_drawdown(self) -> float:
        cum  = (1 + self.returns).cumprod()
        peak = cum.cummax()
        dd   = (cum / peak) - 1
        return float(dd.min())

    def max_drawdown_duration(self) -> int:
        """Longest consecutive days below previous peak."""
        cum  = (1 + self.returns).cumprod()
        peak = cum.cummax()
        dd   = (cum / peak) - 1 < 0
        # Count consecutive True streaks
        max_dur = 0
        cur_dur = 0
        for val in dd:
            if val:
                cur_dur += 1
                max_dur  = max(max_dur, cur_dur)
            else:
                cur_dur  = 0
        return max_dur

    def drawdown_series(self) -> pd.Series:
        cum  = (1 + self.returns).cumprod()
        peak = cum.cummax()
        return (cum / peak) - 1

    # ── Risk metrics ──────────────────────────────────────────────────────────

    def var(self, confidence: float = 0.95) -> float:
        return float(-np.percentile(self.returns, (1 - confidence) * 100))

    def cvar(self, confidence: float = 0.95) -> float:
        threshold = np.percentile(self.returns, (1 - confidence) * 100)
        tail      = self.returns[self.returns <= threshold]
        return float(-tail.mean()) if len(tail) > 0 else 0.0

    def skewness(self) -> float:
        return float(stats.skew(self.returns))

    def excess_kurtosis(self) -> float:
        return float(stats.kurtosis(self.returns))

    # ── Benchmark relative ────────────────────────────────────────────────────

    def alpha_beta(self) -> tuple[float, float, float]:
        """Compute CAPM alpha, beta, R² vs benchmark. Returns (α_ann, β, R²)."""
        if self.benchmark is None:
            return 0.0, 1.0, 0.0

        common = self.returns.index.intersection(self.benchmark.index)
        r  = self.returns.loc[common].values
        rb = self.benchmark.loc[common].values

        slope, intercept, r_val, _, _ = stats.linregress(rb, r)
        alpha_ann = float(intercept * self.ANN)
        beta      = float(slope)
        r_sq      = float(r_val ** 2)
        return alpha_ann, beta, r_sq

    def information_ratio(self) -> float:
        """IR = (R_p - R_b) / TE(annualised)."""
        if self.benchmark is None:
            return 0.0
        common  = self.returns.index.intersection(self.benchmark.index)
        active  = self.returns.loc[common] - self.benchmark.loc[common]
        ir      = active.mean() / (active.std() + 1e-10) * np.sqrt(self.ANN)
        return float(ir)

    def tracking_error(self) -> float:
        """Annualised tracking error vs benchmark."""
        if self.benchmark is None:
            return 0.0
        common = self.returns.index.intersection(self.benchmark.index)
        active = self.returns.loc[common] - self.benchmark.loc[common]
        return float(active.std() * np.sqrt(self.ANN))

    # ── Trade stats ───────────────────────────────────────────────────────────

    def win_rate(self) -> float:
        """Fraction of months with positive returns."""
        monthly = (1 + self.returns).resample("ME").prod() - 1
        return float((monthly > 0).mean())

    def profit_factor(self) -> float:
        """Sum of wins / sum of abs(losses)."""
        monthly = (1 + self.returns).resample("ME").prod() - 1
        wins    = monthly[monthly > 0].sum()
        losses  = monthly[monthly < 0].abs().sum()
        return float(wins / (losses + 1e-10))

    def avg_monthly_turnover(self) -> float:
        """Average monthly two-way turnover from weight changes."""
        if self.weights_history is None:
            return float("nan")
        monthly_w = self.weights_history.resample("ME").last()
        turnover  = monthly_w.diff().abs().sum(axis=1) / 2
        return float(turnover.mean())

    # ── Full report ───────────────────────────────────────────────────────────

    def full_report(self) -> PerformanceReport:
        """Compute and return the complete performance report."""
        alpha, beta, r2 = self.alpha_beta()
        return PerformanceReport(
            total_return=self.total_return(),
            annualised_return=self.annualised_return(),
            annualised_vol=self.annualised_vol(),
            sharpe_ratio=self.sharpe_ratio(),
            sortino_ratio=self.sortino_ratio(),
            calmar_ratio=self.calmar_ratio(),
            max_drawdown=self.max_drawdown(),
            max_drawdown_days=self.max_drawdown_duration(),
            var_95=self.var(0.95),
            cvar_95=self.cvar(0.95),
            skewness=self.skewness(),
            excess_kurtosis=self.excess_kurtosis(),
            alpha=alpha,
            beta=beta,
            r_squared=r2,
            information_ratio=self.information_ratio(),
            tracking_error=self.tracking_error(),
            win_rate=self.win_rate(),
            profit_factor=self.profit_factor(),
            avg_monthly_turnover=self.avg_monthly_turnover(),
            n_trades=self.n_trades,
        )
