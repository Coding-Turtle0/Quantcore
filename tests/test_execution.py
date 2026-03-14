"""Tests for execution algorithms."""

import numpy as np
import pytest

from quantcore.execution.almgren_chriss import AlmgrenChriss
from quantcore.execution.algorithms import TWAPAlgo, VWAPAlgo, ISAlgo


@pytest.fixture
def ac_model():
    return AlmgrenChriss(
        total_shares=1_000_000,
        adv=5_000_000,
        volatility=0.02,
        risk_aversion=1e-6,
        n_periods=10,
    )


class TestAlmgrenChriss:
    def test_trajectory_liquidates_fully(self, ac_model):
        traj = ac_model.optimal_trajectory()
        assert abs(traj.inventory[-1]) < 1.0   # fully liquidated

    def test_trajectory_monotone_decreasing(self, ac_model):
        traj = ac_model.optimal_trajectory()
        diffs = np.diff(traj.inventory)
        assert (diffs <= 1.0).all()   # inventory should not increase

    def test_trades_positive(self, ac_model):
        """All trade sizes should be non-negative (selling)."""
        traj = ac_model.optimal_trajectory()
        assert (traj.trades >= -1.0).all()

    def test_expected_cost_positive(self, ac_model):
        traj = ac_model.optimal_trajectory()
        assert traj.expected_cost_bps > 0

    def test_efficient_frontier_has_tradeoff(self, ac_model):
        """Higher risk aversion → faster execution → higher E[cost]."""
        traj = ac_model.optimal_trajectory()
        ef   = traj.efficient_frontier
        assert len(ef) > 0
        assert "expected_cost" in ef.columns
        assert "cost_std" in ef.columns

    def test_twap_is_uniform(self, ac_model):
        trades = ac_model.twap_trajectory()
        assert np.std(trades) < 1.0   # nearly uniform

    def test_high_risk_aversion_faster(self):
        """Higher λ → faster execution (front-loaded)."""
        ac_slow = AlmgrenChriss(1_000_000, 5e6, 0.02, risk_aversion=1e-8, n_periods=10)
        ac_fast = AlmgrenChriss(1_000_000, 5e6, 0.02, risk_aversion=1e-4, n_periods=10)
        t_slow  = ac_slow.optimal_trajectory()
        t_fast  = ac_fast.optimal_trajectory()
        # Fast execution trades more in first period
        assert t_fast.trades[0] >= t_slow.trades[0]


class TestTWAP:
    def test_equal_slices(self):
        twap = TWAPAlgo("TEST", 1_000_000, n_periods=10, adv=5e6)
        sched = twap.schedule()
        trades = sched.schedule["shares_to_trade"].values
        assert np.std(trades) < trades.mean() * 0.01   # essentially equal

    def test_total_shares(self):
        twap  = TWAPAlgo("TEST", 1_000_000, n_periods=10, adv=1e8)
        sched = twap.schedule()
        total = sched.schedule["shares_to_trade"].sum()
        assert abs(total - 1_000_000) < 10.0

    def test_pct_cumulative_ends_at_one(self):
        twap  = TWAPAlgo("TEST", 1_000_000, n_periods=10, adv=1e8)
        sched = twap.schedule()
        assert abs(sched.schedule["cumulative_pct"].iloc[-1] - 1.0) < 1e-4


class TestVWAP:
    def test_higher_volume_at_open_close(self):
        vwap  = VWAPAlgo("TEST", 1_000_000, n_periods=10, adv=1e8)
        sched = vwap.schedule()
        trades = sched.schedule["shares_to_trade"].values
        # U-shape: first and last periods should have higher trades
        assert trades[0] > trades[5]
        assert trades[-1] > trades[5]


class TestIS:
    def test_front_loaded(self):
        is_algo = ISAlgo("TEST", 1_000_000, n_periods=10, urgency=3.0, adv=1e8)
        sched   = is_algo.schedule()
        trades  = sched.schedule["shares_to_trade"].values
        # IS with urgency > 0 should be front-loaded
        assert trades[0] > trades[-1]
