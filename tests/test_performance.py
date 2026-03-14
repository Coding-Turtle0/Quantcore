"""Tests for performance analytics."""

import numpy as np
import pandas as pd
import pytest

from quantcore.backtesting.performance import PerformanceAnalytics


@pytest.fixture
def trending_returns():
    """Steadily positive returns."""
    rng = np.random.default_rng(42)
    r   = pd.Series(rng.normal(0.001, 0.01, 504))  # 2 years
    r.index = pd.bdate_range("2022-01-01", periods=504)
    return r


@pytest.fixture
def flat_benchmark():
    rng = np.random.default_rng(0)
    r   = pd.Series(rng.normal(0.0, 0.01, 504))
    r.index = pd.bdate_range("2022-01-01", periods=504)
    return r


class TestPerformanceAnalytics:
    def test_sharpe_positive_for_trending(self, trending_returns):
        pa = PerformanceAnalytics(trending_returns)
        assert pa.sharpe_ratio() > 0

    def test_total_return_consistent(self, trending_returns):
        pa    = PerformanceAnalytics(trending_returns)
        total = pa.total_return()
        manual = float((1 + trending_returns).prod() - 1)
        assert abs(total - manual) < 1e-6

    def test_max_drawdown_non_positive(self, trending_returns):
        pa  = PerformanceAnalytics(trending_returns)
        mdd = pa.max_drawdown()
        assert mdd <= 0

    def test_max_drawdown_duration_non_negative(self, trending_returns):
        pa = PerformanceAnalytics(trending_returns)
        assert pa.max_drawdown_duration() >= 0

    def test_var_95_positive(self, trending_returns):
        pa  = PerformanceAnalytics(trending_returns)
        var = pa.var(0.95)
        assert var > 0

    def test_cvar_geq_var(self, trending_returns):
        pa   = PerformanceAnalytics(trending_returns)
        var  = pa.var(0.95)
        cvar = pa.cvar(0.95)
        assert cvar >= var

    def test_win_rate_between_0_1(self, trending_returns):
        pa = PerformanceAnalytics(trending_returns)
        wr = pa.win_rate()
        assert 0 <= wr <= 1

    def test_information_ratio_vs_benchmark(self, trending_returns, flat_benchmark):
        pa = PerformanceAnalytics(trending_returns, benchmark=flat_benchmark)
        ir = pa.information_ratio()
        assert isinstance(ir, float)

    def test_alpha_beta_returns_tuple(self, trending_returns, flat_benchmark):
        pa             = PerformanceAnalytics(trending_returns, flat_benchmark)
        alpha, beta, r2 = pa.alpha_beta()
        assert isinstance(alpha, float)
        assert r2 >= 0 and r2 <= 1

    def test_full_report_complete(self, trending_returns, flat_benchmark):
        pa     = PerformanceAnalytics(trending_returns, flat_benchmark)
        report = pa.full_report()
        assert report.sharpe_ratio is not None
        assert report.max_drawdown <= 0
        assert report.annualised_vol > 0
