#!/usr/bin/env python3
"""
QuantCore Full Platform Demo
════════════════════════════
Demonstrates all major subsystems end-to-end.
"""

import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────

def separator(title: str) -> None:
    w = 64
    print(f"\n{'═'*w}")
    print(f"  {title}")
    print(f"{'═'*w}")


def main() -> None:
    separator("1. Synthetic Market Data Generation")
    from quantcore.data.generator import MarketDataGenerator
    gen  = MarketDataGenerator(n_assets=50, seed=42)
    data = gen.generate(start="2020-01-01", end="2024-12-31")
    print(f"  Assets    : {data.prices.shape[1]}")
    print(f"  Trading days : {len(data.prices)}")
    print(f"  Date range: {data.prices.index[0].date()} → {data.prices.index[-1].date()}")
    print(f"  Sample prices (first 3 assets):")
    print(data.prices.iloc[-1, :3].to_string())

    # ─────────────────────────────────────────────────────────────────────────
    separator("2. Alpha Factor Research")
    from quantcore.alpha.factors import FactorLibrary
    from quantcore.alpha.signals import AlphaSignal

    lib     = FactorLibrary(data.prices, data.returns, data.fundamentals)
    factors = lib.compute_all()
    print(f"  Computed {len(factors)} factors: {', '.join(factors.keys())}")

    fwd_ret = data.returns.shift(-21)
    sig     = AlphaSignal(factors)
    ic_tbl  = sig.ic_analysis(fwd_ret)
    print("\n  Information Coefficient Summary:")
    print(ic_tbl[["IC_mean", "ICIR", "t_stat", "hit_rate"]].round(3).to_string())

    composite = sig.composite(method="equal")
    print(f"\n  Composite alpha Z-score (latest date): mean={composite.iloc[-1].mean():.3f}")

    # ─────────────────────────────────────────────────────────────────────────
    separator("3. Portfolio Optimisation")
    from quantcore.portfolio.optimizer import PortfolioOptimizer
    from quantcore.portfolio.black_litterman import BlackLitterman
    from quantcore.portfolio.risk_parity import RiskParity

    recent_ret = data.returns.tail(252)
    mu         = recent_ret.mean() * 252
    sigma      = recent_ret.cov() * 252

    # MVO
    opt  = PortfolioOptimizer(mu, sigma)
    w_mv = opt.mean_variance(target_vol=0.10, max_weight=0.05)
    w_min = opt.minimum_variance(max_weight=0.10)
    print(f"  Mean-variance (10% vol target):")
    print(f"    Expected return : {(w_mv @ mu):.2%}")
    print(f"    Expected vol    : {np.sqrt(w_mv @ sigma @ w_mv):.2%}")
    print(f"    Non-zero weights: {(w_mv > 0.001).sum()}")

    # Black-Litterman
    mc = data.fundamentals["market_cap"].iloc[-1]
    bl = BlackLitterman(data.returns, mc)
    pi = bl.implied_returns()
    print(f"\n  Black-Litterman equilibrium returns (first 5 assets):")
    print(pi.head(5).round(4).to_string())

    # Risk Parity
    rp   = RiskParity(sigma.values, )
    w_rp = rp.solve()
    rc   = rp.risk_contributions(w_rp.values)
    print(f"\n  Risk Parity:")
    print(f"    Ann. vol      : {rp.portfolio_vol(w_rp.values):.2%}")
    print(f"    Risk contrib std: {rc.std():.4f}  (lower = more equal)")

    # ─────────────────────────────────────────────────────────────────────────
    separator("4. Risk Management")
    from quantcore.risk.engine import RiskEngine
    from quantcore.risk.stress_testing import StressTester

    w_series = pd.Series(w_mv.values[:len(data.returns.columns)],
                          index=data.returns.columns[:len(w_mv)])
    risk_eng = RiskEngine(data.returns, w_mv)
    report   = risk_eng.full_report()

    print(f"  VaR / CVaR (99% confidence, 1-day):")
    print(f"    Historical VaR   : {report['historical_var']:.2%}")
    print(f"    Historical CVaR  : {report['historical_cvar']:.2%}")
    print(f"    Monte Carlo VaR  : {report['mc_var']:.2%}")
    print(f"    Cornish-Fisher VaR: {report['cornish_fisher_var']:.2%}")
    print(f"    Ann. Volatility  : {report['annualised_vol']:.2%}")
    print(f"    Skewness         : {report['skewness']:.3f}")
    print(f"    Excess Kurtosis  : {report['excess_kurtosis']:.3f}")

    # Stress test
    st = StressTester(w_mv, data.betas)
    stress_results = st.run()
    print(f"\n  Stress Test Results:")
    for _, row in stress_results.iterrows():
        print(f"    {row['label'][:45]:<45} P&L: {row['portfolio_pnl_pct']}")

    # ─────────────────────────────────────────────────────────────────────────
    separator("5. Optimal Execution (Almgren-Chriss)")
    from quantcore.execution.almgren_chriss import AlmgrenChriss
    from quantcore.execution.algorithms import TWAPAlgo, VWAPAlgo

    ac   = AlmgrenChriss(
        total_shares=500_000,
        adv=3_000_000,
        volatility=0.02,
        risk_aversion=1e-6,
        n_periods=8,
    )
    traj = ac.optimal_trajectory()
    print(f"  Optimal execution trajectory:")
    df   = traj.to_dataframe()
    print(df.to_string(index=False))
    print(f"\n  Expected shortfall: {traj.expected_cost_bps:.2f} bps")

    # ─────────────────────────────────────────────────────────────────────────
    separator("6. Derivatives Pricing")
    from quantcore.derivatives.options import BlackScholes
    from quantcore.derivatives.vol_surface import SVIVolSurface

    bs = BlackScholes(S=100, K=105, T=0.25, r=0.05, sigma=0.22)
    g  = bs.all_greeks("call")
    print(g)

    # SVI Vol Surface
    surf = SVIVolSurface.synthetic_surface(S=100, r=0.05, seed=42)
    print("  SVI Vol Surface (ATM vols per expiry):")
    for T_exp in [0.08, 0.25, 0.50, 1.0, 2.0]:
        iv = surf.implied_vol(T_exp, 100)
        print(f"    T={T_exp:.2f}yr  ATM vol = {iv:.2%}")

    arb_check = surf.arbitrage_check()
    n_violations = (~arb_check["arb_free"]).sum()
    print(f"\n  Calendar arbitrage violations: {n_violations} / {len(arb_check)}")

    # ─────────────────────────────────────────────────────────────────────────
    separator("7. Statistical Arbitrage (Pairs Trading)")
    from quantcore.strategies.stat_arb import PairsTrader, CointegrationTest

    coint = CointegrationTest(data.prices.iloc[:, :10], lookback=252)
    pairs = coint.find_pairs(p_threshold=0.10, min_half_life=5, max_half_life=126)
    print(f"  Cointegrated pairs found: {len(pairs)}")
    for p in pairs[:3]:
        print(f"    {p.asset_y} ~ {p.asset_x}  "
              f"p={p.p_value:.3f}  hl={p.half_life:.1f}d  β={p.hedge_ratio:.2f}")

    if pairs:
        best  = pairs[0]
        trader = PairsTrader(best.asset_y, best.asset_x, entry_z=2.0)
        signals = trader.generate_signals(data.prices)
        print(f"\n  Pair signal stats ({best.asset_y} / {best.asset_x}):")
        counts = signals["signal"].value_counts()
        print(counts.to_string())

    # ─────────────────────────────────────────────────────────────────────────
    separator("8. Full Backtest")
    from quantcore.strategies.momentum import CrossSectionalMomentum
    from quantcore.backtesting.engine import BacktestEngine, BacktestConfig

    momentum_strat = CrossSectionalMomentum(
        prices=data.prices,
        n_long=5,
        n_short=5,
        vol_scale=True,
        target_vol=0.10,
    )
    weights_schedule = momentum_strat.build_portfolio()
    weights_schedule = weights_schedule.loc[weights_schedule.index.isin(data.prices.index)]

    cfg = BacktestConfig(
        initial_capital=100_000_000,
        commission_bps=2.0,
        slippage_bps=3.0,
        market_impact=True,
    )
    engine = BacktestEngine(
        prices=data.prices,
        weights_schedule=weights_schedule,
        volumes=data.volumes,
        config=cfg,
    )

    print("  Running event-driven backtest... ", end="", flush=True)
    result = engine.run()
    print("done")

    report = result.performance()
    report.print()

    separator("Demo Complete")
    print("  All QuantCore subsystems executed successfully.\n")


if __name__ == "__main__":
    main()
