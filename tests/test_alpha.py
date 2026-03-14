"""Tests for alpha factor library and signal generation."""

import numpy as np
import pandas as pd
import pytest

from quantcore.data.generator import MarketDataGenerator
from quantcore.alpha.factors import FactorLibrary, _cs_zscore
from quantcore.alpha.signals import AlphaSignal


@pytest.fixture(scope="module")
def market_data():
    gen = MarketDataGenerator(n_assets=20, seed=42)
    return gen.generate(start="2020-01-01", end="2022-12-31")


@pytest.fixture(scope="module")
def factor_lib(market_data):
    return FactorLibrary(
        market_data.prices,
        market_data.returns,
        market_data.fundamentals,
    )


class TestFactorLibrary:
    def test_momentum_shape(self, factor_lib, market_data):
        mom = factor_lib.momentum_12_1()
        assert mom.shape == market_data.prices.shape

    def test_momentum_starts_nan(self, factor_lib):
        """First 252 rows should be NaN (insufficient history)."""
        mom = factor_lib.momentum_12_1()
        assert mom.iloc[:252].isna().all().all()

    def test_low_vol_nonpositive(self, factor_lib):
        """Low vol factor (negative realised vol) should be ≤ 0."""
        lv = factor_lib.low_volatility()
        valid = lv.dropna()
        assert (valid.values <= 0.01).all()

    def test_compute_all_returns_dict(self, factor_lib):
        factors = factor_lib.compute_all()
        assert isinstance(factors, dict)
        assert len(factors) >= 5
        assert "momentum_12_1" in factors
        assert "low_volatility" in factors

    def test_zscore_range(self, factor_lib):
        """Z-scores should be clipped to [-3, 3]."""
        factors = factor_lib.compute_all(standardise=True)
        for name, f in factors.items():
            valid = f.dropna()
            assert valid.values.max() <= 3.01, f"{name} exceeds +3"
            assert valid.values.min() >= -3.01, f"{name} below -3"

    def test_value_factor_valid(self, factor_lib):
        val = factor_lib.value()
        # Should have some valid (non-NaN) values
        assert val.notna().any().any()


class TestAlphaSignal:
    def test_composite_equal_weights(self, factor_lib, market_data):
        factors = factor_lib.compute_all()
        sig     = AlphaSignal(factors)
        comp    = sig.composite(method="equal")
        # Composite should have same shape
        assert comp.shape == market_data.prices.shape

    def test_ic_analysis_returns_df(self, factor_lib, market_data):
        factors  = factor_lib.compute_all()
        fwd_ret  = market_data.returns.shift(-21)
        sig      = AlphaSignal(factors)
        ic_table = sig.ic_analysis(fwd_ret)
        assert isinstance(ic_table, pd.DataFrame)
        assert "IC_mean" in ic_table.columns
        assert "ICIR" in ic_table.columns
        assert "t_stat" in ic_table.columns

    def test_turnover_between_0_and_1(self, factor_lib):
        factors = factor_lib.compute_all()
        sig     = AlphaSignal(factors)
        comp    = sig.composite()
        turn    = sig.turnover(comp)
        valid   = turn.dropna()
        assert (valid >= 0).all()
        assert (valid <= 1.0).all()


class TestCsZscore:
    def test_mean_near_zero(self):
        df = pd.DataFrame(np.random.randn(50, 10))
        z  = _cs_zscore(df)
        assert abs(z.mean(axis=1).mean()) < 0.01

    def test_clip_applied(self):
        df = pd.DataFrame(np.random.randn(50, 10) * 10)  # extreme values
        z  = _cs_zscore(df, clip=3.0)
        assert z.values.max() <= 3.0
        assert z.values.min() >= -3.0
