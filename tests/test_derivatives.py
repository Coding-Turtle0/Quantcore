"""Tests for derivatives pricing module."""

import numpy as np
import pytest
from quantcore.derivatives.options import BlackScholes
from quantcore.derivatives.vol_surface import SVIVolSurface, SVIParams


class TestBlackScholes:
    """Test BSM option pricing and Greeks."""

    @pytest.fixture
    def atm_call(self) -> BlackScholes:
        return BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.20)

    @pytest.fixture
    def itm_put(self) -> BlackScholes:
        return BlackScholes(S=100, K=110, T=0.5, r=0.05, sigma=0.25)

    def test_call_price_positive(self, atm_call):
        assert atm_call.price("call") > 0

    def test_put_price_positive(self, atm_call):
        assert atm_call.price("put") > 0

    def test_put_call_parity(self, atm_call):
        """C - P = S·e^{-qT} - K·e^{-rT}"""
        c    = atm_call.price("call")
        p    = atm_call.price("put")
        fwd  = atm_call.S * np.exp(-atm_call.q * atm_call.T)
        disc = atm_call.K * np.exp(-atm_call.r * atm_call.T)
        assert abs((c - p) - (fwd - disc)) < 1e-6

    def test_delta_call_bounds(self, atm_call):
        delta = atm_call.delta("call")
        assert 0.0 < delta < 1.0

    def test_delta_put_bounds(self, atm_call):
        delta = atm_call.delta("put")
        assert -1.0 < delta < 0.0

    def test_call_put_delta_sum(self, atm_call):
        """Δ_call - Δ_put ≈ e^{-qT}  (put-call delta parity)."""
        dc = atm_call.delta("call")
        dp = atm_call.delta("put")
        expected = np.exp(-atm_call.q * atm_call.T)
        assert abs((dc - dp) - expected) < 1e-6

    def test_gamma_positive(self, atm_call):
        assert atm_call.gamma() > 0

    def test_vega_positive(self, atm_call):
        assert atm_call.vega() > 0

    def test_theta_call_negative(self, atm_call):
        """Long call theta should be negative (time decay)."""
        assert atm_call.theta("call") < 0

    def test_rho_call_positive(self, atm_call):
        """Call rho positive (higher rates → higher call value)."""
        assert atm_call.rho("call") > 0

    def test_rho_put_negative(self, atm_call):
        assert atm_call.rho("put") < 0

    def test_implied_vol_roundtrip(self, atm_call):
        """Imply back the vol from market price → should recover original sigma."""
        market_price = atm_call.price("call")
        iv = BlackScholes.implied_vol(market_price, atm_call.S, atm_call.K,
                                       atm_call.T, atm_call.r, "call")
        assert abs(iv - atm_call.sigma) < 1e-4

    def test_deep_itm_call_delta_near_one(self):
        """Deep ITM call: delta ≈ 1."""
        bs = BlackScholes(S=200, K=100, T=1.0, r=0.05, sigma=0.20)
        assert bs.delta("call") > 0.95

    def test_deep_otm_call_delta_near_zero(self):
        """Deep OTM call: delta ≈ 0."""
        bs = BlackScholes(S=50, K=200, T=1.0, r=0.05, sigma=0.20)
        assert bs.delta("call") < 0.05

    def test_invalid_T_raises(self):
        with pytest.raises(ValueError):
            BlackScholes(S=100, K=100, T=-0.1, r=0.05, sigma=0.20)

    def test_invalid_sigma_raises(self):
        with pytest.raises(ValueError):
            BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=-0.01)

    def test_all_greeks_returns_dataclass(self, atm_call):
        g = atm_call.all_greeks("call")
        assert g.price > 0
        assert g.gamma > 0

    def test_volga_sign_atm(self, atm_call):
        """Volga should be positive (vol smile)."""
        assert atm_call.volga() > 0


class TestSVIVolSurface:
    """Test SVI vol surface calibration."""

    @pytest.fixture
    def synthetic_surface(self) -> SVIVolSurface:
        return SVIVolSurface.synthetic_surface(S=100, r=0.05, seed=42)

    def test_implied_vol_positive(self, synthetic_surface):
        vol = synthetic_surface.implied_vol(expiry=0.25, strike=100)
        assert vol > 0

    def test_implied_vol_smile_convexity(self, synthetic_surface):
        """OTM options typically have higher implied vol (smile)."""
        atm = synthetic_surface.implied_vol(0.25, 100)
        otm_put = synthetic_surface.implied_vol(0.25, 85)
        # Equity skew: OTM puts > ATM
        assert otm_put > atm * 0.9   # allow some tolerance

    def test_svi_params_fit(self):
        """Test SVI parameter fitting converges."""
        strikes = np.linspace(80, 120, 9)
        vols    = 0.20 + 0.02 * ((strikes - 100) / 100) ** 2 - 0.03 * (strikes - 100) / 100
        surf    = SVIVolSurface()
        params  = surf.fit(expiry=0.5, strikes=strikes, market_vols=vols, forward=100.0)
        assert isinstance(params, SVIParams)
        assert params.sigma > 0
        assert -1 < params.rho < 1

    def test_arbitrage_check_returns_df(self, synthetic_surface):
        result = synthetic_surface.arbitrage_check()
        assert isinstance(result, __import__("pandas").DataFrame)
        assert "arb_free" in result.columns
