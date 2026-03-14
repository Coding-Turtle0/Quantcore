"""
Historical stress testing.

Measures portfolio P&L under re-experienced historical crises by applying
the factor return shocks from each scenario to the current portfolio.

Scenarios:
    gfc_2008          Global Financial Crisis (Sep–Nov 2008)
    dotcom_2001       Dot-com bust (Mar–Sep 2001)
    covid_2020        COVID-19 crash (Feb 19 – Mar 23, 2020)
    taper_tantrum_2013 Fed taper announcement shock (May–Jun 2013)
    russia_1998       Russian default + LTCM (Aug–Sep 1998)
    custom            User-supplied shock vectors

All shocks are applied as instantaneous, single-period return vectors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["StressTester", "StressResult"]


# ──────────────────────────────────────────────────────────────────────────────
# Built-in historical factor shocks
# ──────────────────────────────────────────────────────────────────────────────

# Factor shocks: [market, momentum, value, quality, low_vol]
# Expressed as cumulative factor returns over the stress period.
_BUILTIN_SCENARIOS: dict[str, dict] = {
    "gfc_2008": {
        "label": "Global Financial Crisis (Sep–Nov 2008)",
        "factor_shocks": {          # market, mom,   val,   qual,  low_vol
            "market":   -0.40,
            "momentum": -0.20,
            "value":    -0.35,
            "quality":  -0.10,
            "low_vol":  -0.15,
        },
        "duration_days": 60,
        "peak_drawdown": -0.57,
    },
    "dotcom_2001": {
        "label": "Dot-Com Bust (Mar–Sep 2001)",
        "factor_shocks": {
            "market":   -0.30,
            "momentum": -0.25,
            "value":     0.05,
            "quality":   0.03,
            "low_vol":   0.08,
        },
        "duration_days": 130,
        "peak_drawdown": -0.49,
    },
    "covid_2020": {
        "label": "COVID-19 Crash (Feb 19 – Mar 23, 2020)",
        "factor_shocks": {
            "market":   -0.34,
            "momentum": -0.10,
            "value":    -0.38,
            "quality":  -0.05,
            "low_vol":  -0.08,
        },
        "duration_days": 23,
        "peak_drawdown": -0.34,
    },
    "taper_tantrum_2013": {
        "label": "Fed Taper Tantrum (May–Jun 2013)",
        "factor_shocks": {
            "market":   -0.06,
            "momentum": -0.04,
            "value":    -0.03,
            "quality":   0.01,
            "low_vol":  -0.08,
        },
        "duration_days": 40,
        "peak_drawdown": -0.08,
    },
    "russia_1998": {
        "label": "Russian Default / LTCM (Aug–Sep 1998)",
        "factor_shocks": {
            "market":   -0.20,
            "momentum": -0.08,
            "value":    -0.12,
            "quality":   0.02,
            "low_vol":   0.05,
        },
        "duration_days": 45,
        "peak_drawdown": -0.22,
    },
}


@dataclass
class StressResult:
    scenario_id:     str
    scenario_label:  str
    portfolio_pnl:   float   # fractional P&L
    worst_asset:     str
    worst_asset_pnl: float
    best_asset:      str
    best_asset_pnl:  float
    duration_days:   int

    def __str__(self) -> str:
        direction = "+" if self.portfolio_pnl >= 0 else ""
        return (
            f"{self.scenario_label:<50} "
            f"Port P&L: {direction}{self.portfolio_pnl:.2%}  "
            f"Worst: {self.worst_asset} ({self.worst_asset_pnl:.2%})"
        )


class StressTester:
    """
    Run historical stress tests on a portfolio.

    Parameters
    ----------
    weights : pd.Series
        Current portfolio weights indexed by asset names.
    betas : pd.DataFrame
        Factor loadings (N × K) — maps factor shocks to asset returns.
    asset_vols : pd.Series, optional
        Asset-level annualised volatilities for idiosyncratic shock scaling.
    """

    def __init__(
        self,
        weights:    pd.Series,
        betas:      pd.DataFrame,
        asset_vols: pd.Series | None = None,
    ) -> None:
        self.weights    = weights
        self.betas      = betas.reindex(weights.index).fillna(0)
        self.asset_vols = asset_vols
        self.assets     = list(weights.index)
        self.factors    = list(betas.columns)

    # ── Public API ────────────────────────────────────────────────────────────

    def run(
        self,
        scenarios: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Run all (or selected) stress scenarios.

        Parameters
        ----------
        scenarios : list[str], optional
            Subset of scenario IDs.  If None, runs all built-in scenarios.

        Returns
        -------
        pd.DataFrame
            One row per scenario with P&L and risk metrics.
        """
        if scenarios is None:
            scenarios = list(_BUILTIN_SCENARIOS.keys())

        results = []
        for sid in scenarios:
            if sid not in _BUILTIN_SCENARIOS:
                continue
            result = self._run_scenario(sid, _BUILTIN_SCENARIOS[sid])
            results.append(result)

        return pd.DataFrame(
            [
                {
                    "scenario":         r.scenario_id,
                    "label":            r.scenario_label,
                    "portfolio_pnl":    r.portfolio_pnl,
                    "portfolio_pnl_pct": f"{r.portfolio_pnl:+.2%}",
                    "worst_asset":      r.worst_asset,
                    "worst_asset_pnl":  r.worst_asset_pnl,
                    "best_asset":       r.best_asset,
                    "best_asset_pnl":   r.best_asset_pnl,
                    "duration_days":    r.duration_days,
                }
                for r in results
            ]
        )

    def custom_scenario(
        self,
        name:          str,
        factor_shocks: dict[str, float],
    ) -> StressResult:
        """
        Apply custom factor shocks to the portfolio.

        Parameters
        ----------
        name : str
            Scenario label.
        factor_shocks : dict[str, float]
            Factor name → shock magnitude (fractional return).
        """
        scenario = {
            "label":         name,
            "factor_shocks": factor_shocks,
            "duration_days": 1,
            "peak_drawdown": 0,
        }
        return self._run_scenario("custom", scenario)

    def shock_sensitivity(self) -> pd.DataFrame:
        """
        Unit factor shock sensitivity table.
        Returns the portfolio P&L for a 1-sigma shock to each factor.
        """
        rows = []
        for factor in self.factors:
            shock = {f: (1.0 if f == factor else 0.0) for f in self.factors}
            asset_rets = self._factor_shocks_to_asset_rets(shock)
            port_pnl   = float(self.weights @ asset_rets)
            rows.append({"factor": factor, "pnl_per_unit_shock": port_pnl})

        return pd.DataFrame(rows).set_index("factor")

    # ── Private ───────────────────────────────────────────────────────────────

    def _run_scenario(
        self, sid: str, cfg: dict
    ) -> StressResult:
        asset_rets = self._factor_shocks_to_asset_rets(cfg["factor_shocks"])
        port_pnl   = float(self.weights @ asset_rets)

        worst_idx = int(np.argmin(asset_rets))
        best_idx  = int(np.argmax(asset_rets))

        return StressResult(
            scenario_id=sid,
            scenario_label=cfg["label"],
            portfolio_pnl=port_pnl,
            worst_asset=self.assets[worst_idx],
            worst_asset_pnl=float(asset_rets.iloc[worst_idx]),
            best_asset=self.assets[best_idx],
            best_asset_pnl=float(asset_rets.iloc[best_idx]),
            duration_days=cfg["duration_days"],
        )

    def _factor_shocks_to_asset_rets(
        self, factor_shocks: dict[str, float]
    ) -> pd.Series:
        """
        r_i = Σ_k β_ik · f_k

        Missing factors default to 0 shock.
        """
        shock_vec = np.array(
            [factor_shocks.get(f, 0.0) for f in self.factors]
        )
        asset_rets = self.betas.values @ shock_vec
        return pd.Series(asset_rets, index=self.assets)
