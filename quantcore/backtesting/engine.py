"""
Event-driven backtesting engine.

Architecture:
─────────────────────────────────────────────────────────────────────────
  DataHandler → MarketEvent → Strategy → SignalEvent
                                              ↓
                                        Portfolio → OrderEvent
                                                         ↓
                                                   Execution → FillEvent
                                                                   ↓
                                                           Portfolio updates
─────────────────────────────────────────────────────────────────────────

The engine steps through each trading day, generating events in order.
This prevents any lookahead bias: the strategy only sees data available
as of the current market open.

Transaction cost model:
    Total cost = commission_bps + bid_ask_bps + market_impact_bps
    Market impact ≈ 0.1 · σ · √(Q/ADV)   (square-root model)
"""

from __future__ import annotations

import queue
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quantcore.backtesting.events import (
    EventType, MarketEvent, SignalEvent, OrderEvent, FillEvent,
    OrderType, Direction,
)
from quantcore.backtesting.performance import PerformanceAnalytics

__all__ = ["BacktestEngine", "BacktestResult"]


@dataclass
class BacktestConfig:
    initial_capital:  float = 100_000_000.0   # $100M
    commission_bps:   float = 2.0
    slippage_bps:     float = 3.0
    market_impact:    bool  = True
    financing_rate:   float = 0.0525           # short financing rate
    rebalance_freq:   str   = "ME"             # monthly
    max_leverage:     float = 1.0              # long-only default


@dataclass
class Position:
    symbol:   str
    shares:   float = 0.0
    cost_basis: float = 0.0   # value-weighted avg cost

    @property
    def market_value(self) -> float:
        return self.shares * self.cost_basis   # updated externally

    def update(self, shares_delta: float, fill_price: float) -> None:
        if abs(self.shares + shares_delta) < 1e-6:
            self.shares     = 0.0
            self.cost_basis = 0.0
        else:
            total_cost  = self.shares * self.cost_basis + shares_delta * fill_price
            self.shares = self.shares + shares_delta
            self.cost_basis = total_cost / (self.shares + 1e-10)


@dataclass
class BacktestResult:
    equity_curve:    pd.Series
    returns:         pd.Series
    weights_history: pd.DataFrame
    trade_log:       pd.DataFrame
    benchmark_returns: pd.Series
    config:          BacktestConfig

    def performance(self) -> Any:
        from quantcore.backtesting.performance import PerformanceAnalytics
        pa = PerformanceAnalytics(
            returns=self.returns,
            benchmark=self.benchmark_returns,
            risk_free_rate=self.config.financing_rate,
            weights_history=self.weights_history,
            n_trades=len(self.trade_log),
        )
        return pa.full_report()


class BacktestEngine:
    """
    Event-driven portfolio backtesting engine.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily close prices (T × N).
    weights_schedule : pd.DataFrame
        Target portfolio weights at each rebalance date (T_rebal × N).
        The engine will trade to these weights on each rebalance date.
    volumes : pd.DataFrame, optional
        Daily dollar volumes for market impact estimation.
    config : BacktestConfig
        Transaction cost and portfolio configuration.
    """

    def __init__(
        self,
        prices:           pd.DataFrame,
        weights_schedule: pd.DataFrame,
        volumes:          pd.DataFrame | None = None,
        config:           BacktestConfig | None = None,
    ) -> None:
        self.prices           = prices
        self.weights_schedule = weights_schedule
        self.volumes          = volumes
        self.cfg              = config or BacktestConfig()
        self.assets           = list(prices.columns)
        self._event_queue:    queue.Queue = queue.Queue()
        self._reset()

    def run(self) -> BacktestResult:
        """
        Execute the full backtest.

        Returns
        -------
        BacktestResult
            Complete results including equity curve, returns, and trade log.
        """
        self._reset()
        dates        = self.prices.index
        rebal_set    = set(self.weights_schedule.index)

        for date in dates:
            prices_today = self.prices.loc[date]
            volumes_today = (
                self.volumes.loc[date] if self.volumes is not None
                else pd.Series(1e8, index=self.assets)
            )

            # 1. Market Event
            mkt = MarketEvent(
                timestamp=date.to_pydatetime(),
                prices={k: float(v) for k, v in prices_today.items() if not np.isnan(v)},
                volumes={k: float(v) for k, v in volumes_today.items() if not np.isnan(v)},
                date=str(date.date()),
            )
            self._event_queue.put(mkt)

            # Process all events
            while not self._event_queue.empty():
                event = self._event_queue.get()

                if event.event_type == EventType.MARKET:
                    self._on_market(event, date, rebal_set)

                elif event.event_type == EventType.SIGNAL:
                    self._on_signal(event, date)

                elif event.event_type == EventType.ORDER:
                    self._on_order(event, date, prices_today)

                elif event.event_type == EventType.FILL:
                    self._on_fill(event)

            # Record end-of-day portfolio value
            port_value = self._portfolio_value(prices_today)
            self._equity_curve.append(port_value)
            self._dates.append(date)
            self._record_weights(prices_today)

        return self._build_result()

    # ── Event handlers ─────────────────────────────────────────────────────────

    def _on_market(
        self,
        event: MarketEvent,
        date: pd.Timestamp,
        rebal_set: set,
    ) -> None:
        """Generate signal events on rebalance dates."""
        if date in rebal_set:
            target = self.weights_schedule.loc[date]
            sig = SignalEvent(
                timestamp=event.timestamp,
                strategy_id="multi_factor",
                target_weights={k: float(v) for k, v in target.items()},
            )
            self._event_queue.put(sig)

    def _on_signal(
        self,
        event: SignalEvent,
        date:  pd.Timestamp,
    ) -> None:
        """
        Translate target weights into orders.
        Computes required trade for each asset to reach target weight.
        """
        prices_now = self.prices.loc[date]
        port_value = self._portfolio_value(prices_now)

        for symbol, target_w in event.target_weights.items():
            if symbol not in self.assets:
                continue
            price = float(prices_now.get(symbol, np.nan))
            if np.isnan(price) or price <= 0:
                continue

            target_value = target_w * port_value
            current_value = self._positions.get(symbol, Position(symbol)).shares * price
            delta_value   = target_value - current_value
            delta_shares  = delta_value / price

            if abs(delta_shares) < 1.0:
                continue

            order = OrderEvent(
                timestamp=event.timestamp,
                symbol=symbol,
                order_type=OrderType.MARKET,
                quantity=abs(delta_shares),
                direction=Direction.BUY if delta_shares > 0 else Direction.SELL,
            )
            self._event_queue.put(order)

    def _on_order(
        self,
        event: OrderEvent,
        date:  pd.Timestamp,
        prices: pd.Series,
    ) -> None:
        """Simulate order fill with realistic transaction costs."""
        price = float(prices.get(event.symbol, np.nan))
        if np.isnan(price):
            return

        qty = event.quantity
        if event.direction == Direction.SELL:
            qty = -qty

        # Slippage: adverse price movement on fill
        slippage  = price * self.cfg.slippage_bps / 1e4
        fill_price = price + np.sign(qty) * slippage

        # Commission
        commission = abs(qty) * fill_price * self.cfg.commission_bps / 1e4

        # Market impact (square-root model)
        mi_cost = 0.0
        if self.cfg.market_impact and self.volumes is not None:
            adv  = float(self.volumes.loc[date, event.symbol]) if event.symbol in self.volumes.columns else 1e8
            vol  = self.prices[event.symbol].pct_change().std() * np.sqrt(252) if event.symbol in self.prices.columns else 0.20
            mi_bps = 10 * vol * np.sqrt(abs(qty) * fill_price / (adv + 1e-10)) * 1e4
            mi_cost = abs(qty) * fill_price * min(mi_bps, 50) / 1e4  # cap at 50bps

        fill = FillEvent(
            timestamp=event.timestamp,
            symbol=event.symbol,
            quantity=qty,
            fill_price=fill_price,
            commission=commission,
            bid_ask_cost=abs(qty) * price * self.cfg.slippage_bps / 1e4,
            market_impact=mi_cost,
        )
        self._event_queue.put(fill)

    def _on_fill(self, event: FillEvent) -> None:
        """Update positions and cash on fill."""
        if event.symbol not in self._positions:
            self._positions[event.symbol] = Position(event.symbol)

        pos = self._positions[event.symbol]
        pos.update(event.quantity, event.fill_price)

        # Update cash (negative for buys, positive for sells)
        self._cash += event.net_amount

        # Log trade
        self._trades.append(
            {
                "date":           str(event.timestamp.date()) if hasattr(event.timestamp, 'date') else event.timestamp,
                "symbol":         event.symbol,
                "quantity":       event.quantity,
                "fill_price":     event.fill_price,
                "commission":     event.commission,
                "market_impact":  event.market_impact,
                "total_cost":     event.total_cost,
                "net_amount":     event.net_amount,
            }
        )

    # ── Portfolio utilities ────────────────────────────────────────────────────

    def _portfolio_value(self, prices: pd.Series) -> float:
        """Compute current portfolio mark-to-market value."""
        mkt_value = sum(
            pos.shares * float(prices.get(sym, pos.cost_basis))
            for sym, pos in self._positions.items()
            if abs(pos.shares) > 0
        )
        return float(self._cash + mkt_value)

    def _record_weights(self, prices: pd.Series) -> None:
        """Record current portfolio weights."""
        port_value = self._portfolio_value(prices)
        weights = {
            sym: pos.shares * float(prices.get(sym, 0)) / (port_value + 1e-10)
            for sym, pos in self._positions.items()
        }
        self._weight_history.append(weights)

    # ── Result builder ─────────────────────────────────────────────────────────

    def _build_result(self) -> BacktestResult:
        equity = pd.Series(self._equity_curve, index=self._dates, name="equity")
        returns = equity.pct_change().dropna()

        # Benchmark: equal-weighted buy-and-hold
        bm_returns = self.prices.pct_change().mean(axis=1)

        weights_df = pd.DataFrame(
            self._weight_history, index=self._dates
        ).reindex(columns=self.assets, fill_value=0)

        trade_log = pd.DataFrame(self._trades)

        return BacktestResult(
            equity_curve=equity,
            returns=returns,
            weights_history=weights_df,
            trade_log=trade_log,
            benchmark_returns=bm_returns,
            config=self.cfg,
        )

    def _reset(self) -> None:
        self._cash:           float         = self.cfg.initial_capital
        self._positions:      dict[str, Position] = {}
        self._equity_curve:   list[float]   = [self.cfg.initial_capital]
        self._dates:          list          = [self.prices.index[0]]
        self._trades:         list[dict]    = []
        self._weight_history: list[dict]    = [{}]
