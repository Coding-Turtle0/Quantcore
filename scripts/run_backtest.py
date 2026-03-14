#!/usr/bin/env python3
"""
QuantCore CLI Backtest Runner
─────────────────────────────
Usage:
    python scripts/run_backtest.py
    python scripts/run_backtest.py --config configs/default.yaml
    python scripts/run_backtest.py --strategy momentum --capital 50000000
"""

import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yaml


def parse_args():
    p = argparse.ArgumentParser(description="QuantCore Backtest Runner")
    p.add_argument("--config",   default="configs/default.yaml")
    p.add_argument("--strategy", default="momentum",
                   choices=["momentum", "long_short", "risk_parity"])
    p.add_argument("--capital",  type=float, default=None)
    p.add_argument("--start",    default=None)
    p.add_argument("--end",      default=None)
    p.add_argument("--output",   default=None,
                   help="CSV path to save equity curve")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Load config ──────────────────────────────────────────────────────────
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    start   = args.start   or cfg["data"]["start_date"]
    end     = args.end     or cfg["data"]["end_date"]
    capital = args.capital or cfg["backtest"]["initial_capital"]

    print(f"\n{'═'*60}")
    print(f"  QuantCore Backtest Runner")
    print(f"{'═'*60}")
    print(f"  Strategy  : {args.strategy}")
    print(f"  Period    : {start} → {end}")
    print(f"  Capital   : ${capital:,.0f}")
    print(f"{'─'*60}")

    # ── Generate data ────────────────────────────────────────────────────────
    from quantcore.data.generator import MarketDataGenerator

    n_assets = cfg["universe"]["n_assets"]
    seed     = cfg["universe"]["seed"]

    print(f"  Generating {n_assets}-asset synthetic universe... ", end="", flush=True)
    gen  = MarketDataGenerator(n_assets=n_assets, seed=seed)
    data = gen.generate(start=start, end=end)
    print(f"done  ({len(data.prices)} days)")

    # ── Build alpha signal ────────────────────────────────────────────────────
    from quantcore.alpha.factors import FactorLibrary
    from quantcore.alpha.signals import AlphaSignal

    print(f"  Computing alpha factors... ", end="", flush=True)
    lib     = FactorLibrary(data.prices, data.returns, data.fundamentals)
    factors = lib.compute_all()
    signal  = AlphaSignal(factors)
    composite = signal.composite(method="equal")
    print("done")

    # ── Portfolio construction ────────────────────────────────────────────────
    from quantcore.portfolio.optimizer import PortfolioOptimizer
    from quantcore.portfolio.risk_parity import RiskParity
    from quantcore.strategies.momentum import CrossSectionalMomentum

    print(f"  Building portfolio schedule ({args.strategy})... ", end="", flush=True)

    if args.strategy == "momentum":
        strat  = CrossSectionalMomentum(
            prices=data.prices,
            n_long=cfg["universe"]["n_assets"] // 10,
            n_short=cfg["universe"]["n_assets"] // 10,
            vol_scale=True,
            target_vol=cfg["portfolio"]["target_vol"],
        )
        weights_schedule = strat.build_portfolio()

    elif args.strategy == "long_short":
        # Alpha-driven long-short with monthly rebalance
        rebal_dates = data.prices.resample("ME").last().index
        rows = []
        for date in rebal_dates:
            if date not in composite.index:
                continue
            z   = composite.loc[date].dropna()
            n   = max(len(z) // 10, 1)
            w   = pd.Series(0.0, index=data.prices.columns)
            top = z.nlargest(n).index
            bot = z.nsmallest(n).index
            w[top] =  1.0 / n
            w[bot] = -1.0 / n
            rows.append(w)
        weights_schedule = pd.DataFrame(rows, index=rebal_dates[:len(rows)])

    else:  # risk_parity
        rebal_dates = data.prices.resample("ME").last().index
        rows = []
        for date in rebal_dates:
            idx  = data.returns.index.searchsorted(date)
            hist = data.returns.iloc[max(0, idx - 252):idx]
            if len(hist) < 63:
                continue
            cov  = hist.cov().values * 252
            rp   = RiskParity(cov)
            w    = rp.solve()
            w.index = data.prices.columns
            rows.append(w)
        weights_schedule = pd.DataFrame(rows, index=rebal_dates[:len(rows)])

    weights_schedule = weights_schedule.reindex(
        columns=data.prices.columns, fill_value=0.0
    )
    print("done")

    # ── Run backtest ──────────────────────────────────────────────────────────
    from quantcore.backtesting.engine import BacktestEngine, BacktestConfig

    bcfg = BacktestConfig(
        initial_capital=capital,
        commission_bps=cfg["backtest"]["commission_bps"],
        slippage_bps=cfg["backtest"]["slippage_bps"],
        market_impact=True,
        financing_rate=cfg["backtest"]["financing_rate"],
    )

    engine = BacktestEngine(
        prices=data.prices,
        weights_schedule=weights_schedule,
        volumes=data.volumes,
        config=bcfg,
    )

    print(f"  Running backtest... ", end="", flush=True)
    result = engine.run()
    print("done")

    # ── Risk report ───────────────────────────────────────────────────────────
    from quantcore.risk.engine import RiskEngine
    from quantcore.risk.stress_testing import StressTester

    # Use final weights for risk analytics
    last_w = weights_schedule.iloc[-1]
    risk_e = RiskEngine(data.returns, last_w, lookback=504)

    # ── Performance report ────────────────────────────────────────────────────
    perf = result.performance()
    perf.print()

    # VaR summary
    risk_report = risk_e.full_report()
    print(f"{'─'*60}")
    print(f"  Risk Metrics (final portfolio):")
    print(f"    99% 1-day VaR (Historical) : {risk_report['historical_var']:.2%}")
    print(f"    97.5% CVaR                 : {risk_report['historical_cvar']:.2%}")
    print(f"    Ann. Volatility            : {risk_report['annualised_vol']:.2%}")

    # Stress test
    st     = StressTester(last_w, data.betas)
    stress = st.run()
    print(f"\n  Stress Test P&L:")
    for _, row in stress.iterrows():
        print(f"    {row['label'][:44]:<44} {row['portfolio_pnl_pct']}")

    # ── Optional CSV output ────────────────────────────────────────────────────
    if args.output:
        result.equity_curve.to_csv(args.output)
        print(f"\n  Equity curve saved to: {args.output}")

    print(f"\n{'═'*60}\n")


if __name__ == "__main__":
    main()
