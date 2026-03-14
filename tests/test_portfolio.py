"""Tests for portfolio construction module."""

import numpy as np
import pandas as pd
import pytest

from quantcore.portfolio.optimizer import PortfolioOptimizer
from quantcore.portfolio.risk_parity import RiskParity


@pytest.fixture
def small_universe():
    """5-asset universe with known covariance structure."""
    n   = 5
    rng = np.random.default_rng(0)
    cov = rng.random((n, n))
    cov = cov @ cov.T + np.eye(n) * 0.01   # PSD
    mu  = rng.uniform(0.05, 0.20, n) / 252  # daily returns
    assets = [f"A{i}" for i in range(n)]
    return (
        pd.Series(mu, index=assets),
        pd.DataFrame(cov, index=assets, columns=assets),
    )


class TestPortfolioOptimizer:
    def test_weights_sum_to_one(self, small_universe):
        mu, sigma = small_universe
        opt = PortfolioOptimizer(mu, sigma)
        w   = opt.minimum_variance(max_weight=1.0)
        assert abs(w.sum() - 1.0) < 1e-4

    def test_no_short_selling(self, small_universe):
        mu, sigma = small_universe
        opt = PortfolioOptimizer(mu, sigma)
        w   = opt.mean_variance(risk_aversion=1.0, min_weight=0.0)
        assert (w.values >= -1e-6).all()

    def test_max_weight_respected(self, small_universe):
        mu, sigma = small_universe
        opt = PortfolioOptimizer(mu, sigma)
        w   = opt.mean_variance(max_weight=0.30, min_weight=0.0)
        assert (w.values <= 0.30 + 1e-4).all()

    def test_efficient_frontier_shape(self, small_universe):
        mu, sigma = small_universe
        opt = PortfolioOptimizer(mu, sigma)
        ef  = opt.efficient_frontier(n_points=20)
        # DataFrame must have the right columns regardless of whether points were found
        assert "return" in ef.columns
        assert "volatility" in ef.columns
        assert "sharpe" in ef.columns

    def test_long_short_dollar_neutral(self, small_universe):
        mu, sigma = small_universe
        opt = PortfolioOptimizer(mu, sigma)
        w   = opt.long_short(max_weight=1.0, gross_leverage=2.0)
        # Dollar neutral: |sum(w)| ≈ 0
        assert abs(w.sum()) < 1e-3


class TestRiskParity:
    def test_equal_risk_contributions(self, small_universe):
        """ERC weights should give equal risk contributions."""
        _, sigma = small_universe
        rp   = RiskParity(sigma)
        w    = rp.solve(method="cyclical")
        rc   = rp.risk_contributions(w.values)
        # All risk contributions should be ≈ 1/N
        n    = len(w)
        assert np.std(rc.values) < 0.05   # within 5% of each other

    def test_weights_sum_to_one(self, small_universe):
        _, sigma = small_universe
        rp = RiskParity(sigma)
        w  = rp.solve()
        assert abs(w.sum() - 1.0) < 1e-4

    def test_weights_positive(self, small_universe):
        _, sigma = small_universe
        rp = RiskParity(sigma)
        w  = rp.solve()
        assert (w.values >= 0).all()

    def test_portfolio_vol_positive(self, small_universe):
        _, sigma = small_universe
        rp  = RiskParity(sigma)
        w   = rp.solve()
        vol = rp.portfolio_vol(w.values)
        assert vol > 0

    def test_scipy_solver_matches_cyclical(self, small_universe):
        """Both solvers should produce similar results."""
        _, sigma = small_universe
        rp    = RiskParity(sigma)
        w_ccd = rp.solve(method="cyclical")
        w_sqp = rp.solve(method="newton")
        assert np.allclose(w_ccd.values, w_sqp.values, atol=1e-3)
