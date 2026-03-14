# QuantCore

**Institutional-grade systematic trading & risk management platform**

[![CI](https://github.com/quantcore/quantcore/actions/workflows/ci.yml/badge.svg)](https://github.com/quantcore/quantcore/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/quantcore/quantcore/branch/main/graph/badge.svg)](https://codecov.io/gh/quantcore/quantcore)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

QuantCore is a production-quality quantitative research and trading infrastructure library built for systematic investment managers, quantitative researchers, and risk professionals. It covers the complete lifecycle of a systematic strategy — from raw data and alpha research through portfolio construction, risk management, optimal execution, and derivatives pricing.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          QuantCore Platform                         │
├───────────────┬──────────────┬──────────────┬───────────────────────┤
│  Alpha Engine │  Portfolio   │  Risk Engine │  Execution Engine     │
│               │  Optimizer   │              │                       │
│  ▸ Momentum   │  ▸ MVO       │  ▸ VaR/CVaR  │  ▸ Almgren-Chriss    │
│  ▸ Value      │  ▸ Black-    │  ▸ Stress    │  ▸ TWAP / VWAP       │
│  ▸ Quality    │    Litterman │    Testing   │  ▸ Impl. Shortfall    │
│  ▸ Low Vol    │  ▸ Risk      │  ▸ Factor    │  ▸ Market Impact      │
│  ▸ Reversal   │    Parity    │    Risk      │    Estimation         │
│  ▸ ML Alpha   │  ▸ Turnover  │  ▸ Scenario  │                       │
│               │    Const.    │    PnL       │                       │
├───────────────┴──────────────┴──────────────┴───────────────────────┤
│                       Derivatives Pricing                           │
│   Black-Scholes · Full Greeks · SVI Vol Surface · Heston MC         │
├─────────────────────────────────────────────────────────────────────┤
│               Statistical Arbitrage & Strategies                    │
│   Pairs Trading (EG/Johansen) · Cross-sectional Momentum            │
├─────────────────────────────────────────────────────────────────────┤
│             Event-Driven Backtesting Engine                         │
│   Transaction Costs · Slippage · Financing · Performance Analytics  │
└─────────────────────────────────────────────────────────────────────┘
```

## Features

### Alpha Research
- **Cross-sectional factor library**: Momentum (12-1M), Value (B/P), Quality (gross profitability), Low Volatility, Short-term Reversal
- **Information Coefficient (IC) analysis**: Rolling IC, ICIR, factor decay curves, t-statistics
- **Alpha combination**: Z-score standardisation, neutralisation by sector/market-cap, composite alpha weighting
- **ML alpha layer**: Random Forest / XGBoost meta-model with walk-forward validation, Shapley attribution

### Portfolio Construction
- **Mean-Variance Optimisation** via CVXPY — long-only, dollar-neutral, and 130/30 constraints
- **Black-Litterman model** — blends equilibrium returns with analyst views using uncertainty matrices
- **Risk Parity** — equal risk contribution with iterative solver and analytic Jacobian
- **Turnover constraints**, max drawdown overlay, factor exposure limits

### Risk Management
- **VaR / CVaR**: Historical simulation, parametric (normal + Student-t), Monte Carlo, Cornish-Fisher
- **Factor risk decomposition**: Barra-style systematic vs idiosyncratic risk attribution
- **Stress testing**: GFC 2008, COVID-19 crash, Dot-com bust, Taper Tantrum — P&L estimation from factor returns
- **Marginal / component VaR**, incremental VaR for trade analysis

### Optimal Execution
- **Almgren-Chriss model**: Closed-form optimal trade trajectory minimising expected cost + variance
- **TWAP / VWAP algorithms** with volume profiles
- **Market impact**: Temporary and permanent impact with decay
- **Implementation Shortfall** tracking and attribution

### Derivatives Pricing
- **Black-Scholes-Merton** with full second-order Greeks: Δ, Γ, ν, Θ, ρ, Vanna, Volga, Charm
- **SVI (Stochastic Volatility Inspired)** volatility surface — fitting, interpolation, calendar spread arbitrage check
- **Heston stochastic vol** Monte Carlo with Milstein scheme and variance reduction
- **American options** via Longstaff-Schwartz LSM regression

### Statistical Arbitrage
- **Pairs trading**: Engle-Granger and Johansen cointegration tests, half-life estimation, Ornstein-Uhlenbeck fitting
- **Dynamic hedge ratio** via Kalman Filter
- **Z-score signal** generation with entry/exit/stop-loss bands

### Backtesting Engine
- **Event-driven architecture**: `MarketEvent → SignalEvent → OrderEvent → FillEvent`
- **Realistic costs**: Commission, bid-ask spread, market impact, short financing
- **Performance analytics**: Sharpe, Sortino, Calmar, max drawdown, turnover, alpha/beta, hit rate, profit factor

## Quick Start

```bash
git clone https://github.com/quantcore/quantcore.git
cd quantcore
pip install -e ".[dev]"
make test
```

### Alpha Research

```python
from quantcore.data.generator import MarketDataGenerator
from quantcore.alpha.factors import FactorLibrary
from quantcore.alpha.signals import AlphaSignal

# Generate realistic synthetic market data
gen = MarketDataGenerator(n_assets=100, seed=42)
prices, returns, fundamentals = gen.generate(start="2018-01-01", end="2024-12-31")

# Compute cross-sectional factors
lib = FactorLibrary(prices, returns, fundamentals)
factors = lib.compute_all()        # DataFrame: dates x assets x factor

# Analyse Information Coefficients
signal = AlphaSignal(factors)
ic_stats = signal.ic_analysis(forward_returns=returns.shift(-21))
print(ic_stats)
#                 IC_mean  IC_std   ICIR  t_stat
# momentum_12_1    0.042    0.089   2.17   5.83
# value            0.031    0.094   1.53   4.11
# quality          0.028    0.083   1.56   4.19
# low_volatility   0.021    0.072   1.35   3.63
```

### Portfolio Optimisation

```python
from quantcore.portfolio.optimizer import PortfolioOptimizer
from quantcore.portfolio.black_litterman import BlackLitterman

# Black-Litterman with analyst views
views = {
    "AAPL": (0.15, 0.02),   # (expected return, uncertainty)
    "MSFT": (0.12, 0.03),
}
bl = BlackLitterman(returns, market_caps)
mu_bl, sigma_bl = bl.posterior(views)

# Optimise portfolio
opt = PortfolioOptimizer(mu_bl, sigma_bl)
weights = opt.mean_variance(target_vol=0.10, max_weight=0.05)
print(f"Expected return: {weights @ mu_bl:.2%}")
print(f"Expected vol:    {(weights @ sigma_bl @ weights)**0.5:.2%}")
```

### Risk Management

```python
from quantcore.risk.engine import RiskEngine

risk = RiskEngine(returns, weights)

# VaR / CVaR at 99% confidence
var_99  = risk.historical_var(confidence=0.99)
cvar_99 = risk.historical_cvar(confidence=0.99)
print(f"1-day 99% VaR:  {var_99:.2%}")
print(f"1-day 97.5% CVaR: {cvar_99:.2%}")

# Stress test
stress = risk.stress_test()
print(stress[["scenario", "portfolio_pnl_pct", "worst_name"]])
```

### Optimal Execution

```python
from quantcore.execution.almgren_chriss import AlmgrenChriss

ac = AlmgrenChriss(
    total_shares=1_000_000,
    adv=5_000_000,
    volatility=0.02,
    risk_aversion=1e-6,
    n_periods=10,
)
trajectory = ac.optimal_trajectory()
print(trajectory)
#    period  shares_to_trade  inventory_remaining  expected_cost_bps
# 0       1           126420               873580              1.82
# ...
```

### Derivatives Pricing

```python
from quantcore.derivatives.options import BlackScholes
from quantcore.derivatives.vol_surface import SVIVolSurface

bs = BlackScholes(S=100, K=105, T=0.25, r=0.05, sigma=0.20)
print(f"Call price : {bs.price('call'):.4f}")
print(f"Delta      : {bs.delta('call'):.4f}")
print(f"Gamma      : {bs.gamma():.6f}")
print(f"Vega       : {bs.vega():.4f}")
print(f"Theta/day  : {bs.theta('call')/252:.4f}")
```

### Full Backtest

```bash
python scripts/run_backtest.py --config configs/default.yaml
```

```
══════════════════════════════════════════════════════════
              QuantCore Backtest Results
══════════════════════════════════════════════════════════
  Period          : 2018-01-02 → 2024-12-31  (7.0 yrs)
  Strategy        : Multi-Factor Equity Long/Short
  Universe        : 100 assets
──────────────────────────────────────────────────────────
  Total Return    :  +87.4%
  Ann. Return     :  +9.5%
  Ann. Volatility :   8.2%
  Sharpe Ratio    :   1.16
  Sortino Ratio   :   1.73
  Calmar Ratio    :   0.89
  Max Drawdown    :  -10.7%
  Win Rate        :  57.3%
  Avg Turnover    :  18.4%/month
──────────────────────────────────────────────────────────
  Benchmark (EW)  :  +62.1%  /  Sharpe 0.71
  Alpha (ann.)    :  +3.8%
  Beta            :   0.54
  Information Ratio:  0.98
══════════════════════════════════════════════════════════
```

## Project Structure

```
quantcore/
├── alpha/
│   ├── factors.py          # Cross-sectional factor definitions
│   ├── signals.py          # Alpha signal generation & IC analysis
│   └── ml_alpha.py         # ML-based alpha (RF / XGBoost)
├── portfolio/
│   ├── optimizer.py        # Mean-variance optimisation (CVXPY)
│   ├── black_litterman.py  # Black-Litterman model
│   └── risk_parity.py      # Equal Risk Contribution
├── risk/
│   ├── engine.py           # VaR, CVaR, Monte Carlo risk
│   ├── stress_testing.py   # Historical scenario P&L
│   └── factor_risk.py      # Barra-style factor decomposition
├── execution/
│   ├── almgren_chriss.py   # Optimal liquidation / acquisition
│   ├── algorithms.py       # TWAP, VWAP, IS algorithms
│   └── market_impact.py    # Impact model calibration
├── derivatives/
│   ├── options.py          # BSM pricing + full Greeks
│   ├── vol_surface.py      # SVI vol surface fitting
│   └── monte_carlo.py      # Heston / LSM American pricing
├── strategies/
│   ├── stat_arb.py         # Pairs trading (EG / Johansen / KF)
│   └── momentum.py         # Cross-sectional momentum strategy
├── backtesting/
│   ├── engine.py           # Event-driven backtester
│   ├── events.py           # Event type definitions
│   └── performance.py      # Full performance analytics suite
└── data/
    ├── generator.py        # Correlated GBM + factor returns
    └── universe.py         # Asset universe management

tests/                      # pytest unit + integration tests
configs/                    # YAML configuration files
scripts/                    # CLI entrypoints
notebooks/                  # Jupyter research notebooks
.github/workflows/          # CI/CD pipelines
```

## Development

```bash
make install-dev    # install with dev extras + pre-commit hooks
make test           # run full test suite
make lint           # ruff linter
make fmt            # black + ruff auto-format
make typecheck      # mypy strict type checking
```

## References

- Almgren & Chriss (2001) — *Optimal Execution of Portfolio Transactions*
- Black & Litterman (1992) — *Global Portfolio Optimization*
- Meucci (2005) — *Risk and Asset Allocation*
- Gatheral (2006) — *The Volatility Surface*
- Engle & Granger (1987) — *Co-Integration and Error Correction*
- Barra (2011) — *Equity Factor Risk Models*

## License

MIT © QuantCore — see [LICENSE](LICENSE)
