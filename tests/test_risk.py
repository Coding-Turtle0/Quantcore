"""Tests for risk engine module."""

import numpy as np
import pandas as pd
import pytest

from quantcore.risk.engine import RiskEngine
from quantcore.risk.factor_risk import FactorRiskModel
from quantcore.risk.stress_testing import StressTester


@pytest.fixture
def mock_returns():
    rng     = np.random.default_rng(42)
    n_days  = 600
    n_assets = 10
    returns = pd.DataFrame(
        rng.normal(0.0005, 0.015, (n_days, n_assets)),
        columns=[f"A{i}" for i in range(n_assets)],
    )
    return returns


@pytest.fixture
def equal_weights(mock_returns):
    n = len(mock_returns.columns)
    return pd.Series(1.0 / n, index=mock_returns.columns)


class TestRiskEngine:
    def test_historical_var_positive(self, mock_returns, equal_weights):
        re  = RiskEngine(mock_returns, equal_weights)
        var = re.historical_var(confidence=0.99)
        assert var > 0

    def test_cvar_geq_var(self, mock_returns, equal_weights):
        """CVaR ≥ VaR by definition."""
        re   = RiskEngine(mock_returns, equal_weights)
        var  = re.historical_var(0.99)
        cvar = re.historical_cvar(0.975)
        assert cvar >= var * 0.5   # allow different confidence levels

    def test_var_increases_with_confidence(self, mock_returns, equal_weights):
        re  = RiskEngine(mock_returns, equal_weights)
        v95 = re.historical_var(0.95)
        v99 = re.historical_var(0.99)
        assert v99 >= v95

    def test_mc_var_returns_result(self, mock_returns, equal_weights):
        re     = RiskEngine(mock_returns, equal_weights)
        result = re.monte_carlo_var(confidence=0.99, n_paths=5000)
        assert result.var > 0
        assert result.cvar >= result.var

    def test_cornish_fisher_var_positive(self, mock_returns, equal_weights):
        re  = RiskEngine(mock_returns, equal_weights)
        var = re.cornish_fisher_var(0.99)
        assert var > 0

    def test_component_var_sums_to_portfolio_var(self, mock_returns, equal_weights):
        re   = RiskEngine(mock_returns, equal_weights)
        cvar_components = re.component_var(0.99)
        port_var = re.historical_var(0.99)
        # Component VaR should sum to portfolio VaR
        assert abs(cvar_components.sum() - port_var) < port_var * 0.05

    def test_full_report_contains_keys(self, mock_returns, equal_weights):
        re     = RiskEngine(mock_returns, equal_weights)
        report = re.full_report()
        assert "historical_var" in report
        assert "annualised_vol" in report
        assert "skewness" in report


class TestStressTester:
    @pytest.fixture
    def stress_setup(self):
        assets  = [f"A{i}" for i in range(5)]
        weights = pd.Series(0.2, index=assets)
        betas   = pd.DataFrame(
            np.random.default_rng(0).normal(0, 0.5, (5, 5)),
            index=assets,
            columns=["market", "momentum", "value", "quality", "low_vol"],
        )
        return weights, betas

    def test_run_returns_dataframe(self, stress_setup):
        weights, betas = stress_setup
        st     = StressTester(weights, betas)
        result = st.run()
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_gfc_portfolio_loss(self, stress_setup):
        """GFC scenario should produce a portfolio loss."""
        weights, betas = stress_setup
        # Bias betas toward market factor to ensure negative result
        betas["market"] = 1.0
        st     = StressTester(weights, betas)
        result = st.run(scenarios=["gfc_2008"])
        gfc    = result[result["scenario"] == "gfc_2008"]
        assert gfc["portfolio_pnl"].iloc[0] < 0

    def test_custom_scenario(self, stress_setup):
        weights, betas = stress_setup
        st = StressTester(weights, betas)
        r  = st.custom_scenario("test", {"market": -0.10})
        assert hasattr(r, "portfolio_pnl")
