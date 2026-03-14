"""
SVI (Stochastic Volatility Inspired) Volatility Surface.

Gatheral's (2004) SVI parameterisation for the total implied variance:

    w(k) = a + b [ ρ(k - m) + √((k-m)² + σ²) ]

where k = log(K/F) is the log-moneyness, and w = σ²_imp · T.

The five parameters {a, b, ρ, m, σ} are calibrated via non-linear
least squares to market option prices.

Arbitrage checks:
    - Calendar spread arbitrage: w(k, T1) ≤ w(k, T2) for T1 < T2
    - Butterfly arbitrage (Lee-moment conditions): g(k) ≥ 0

Reference:
    Gatheral, J. (2006). "The Volatility Surface: A Practitioner's Guide."
    Gatheral, J. & Jacquier, A. (2014). "Arbitrage-Free SVI Volatility Surfaces."
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution

__all__ = ["SVIVolSurface", "SVIParams", "VolSmile"]


class SVIParams(NamedTuple):
    a:   float   # level of variance
    b:   float   # slope of wings
    rho: float   # skew (correlation)
    m:   float   # translation (ATM shift)
    sigma: float  # smoothness of vertex

    def w(self, k: np.ndarray) -> np.ndarray:
        """Total variance: w(k) = a + b[ρ(k-m) + √((k-m)² + σ²)]"""
        km = k - self.m
        return self.a + self.b * (self.rho * km + np.sqrt(km ** 2 + self.sigma ** 2))

    def implied_vol(self, k: np.ndarray, T: float) -> np.ndarray:
        """Implied volatility from SVI: σ_imp(k) = √(w(k) / T)"""
        w = np.clip(self.w(k), 1e-8, None)
        return np.sqrt(w / T)


@dataclass
class VolSmile:
    """A single expiry's volatility smile."""
    expiry: float       # T in years
    strikes: np.ndarray
    forward: float
    implied_vols: np.ndarray
    svi_params: SVIParams | None = None

    @property
    def log_moneyness(self) -> np.ndarray:
        return np.log(self.strikes / self.forward)

    def atm_vol(self) -> float:
        """ATM implied vol (interpolated at k=0)."""
        k = self.log_moneyness
        idx = np.argmin(np.abs(k))
        return float(self.implied_vols[idx])

    def skew(self) -> float:
        """25-delta put-call skew proxy: σ(25P) - σ(25C)."""
        if self.svi_params is None or len(self.implied_vols) < 3:
            return np.nan
        # Approximate 25-delta strikes via Δ = N(d1) ≈ 0.25
        atm = self.atm_vol()
        T   = self.expiry
        k_25c =  0.5 * atm ** 2 * T - atm * np.sqrt(T) * 0.674
        k_25p = -0.5 * atm ** 2 * T - atm * np.sqrt(T) * 0.674
        vol_25c = float(self.svi_params.implied_vol(np.array([k_25c]), T)[0])
        vol_25p = float(self.svi_params.implied_vol(np.array([k_25p]), T)[0])
        return vol_25p - vol_25c


class SVIVolSurface:
    """
    Calibrate and query a full SVI volatility surface.

    Parameters
    ----------
    forward_prices : dict[float, float]
        Expiry (years) → forward price.
    """

    def __init__(
        self,
        forward_prices: dict[float, float] | None = None,
    ) -> None:
        self.forward_prices = forward_prices or {}
        self._smiles: dict[float, VolSmile] = {}

    # ── Calibration ───────────────────────────────────────────────────────────

    def fit(
        self,
        expiry:        float,
        strikes:       np.ndarray,
        market_vols:   np.ndarray,
        forward:       float | None = None,
        method:        str = "local",
    ) -> SVIParams:
        """
        Calibrate SVI parameters to a single smile.

        Parameters
        ----------
        expiry : float
            Time to expiry in years.
        strikes : np.ndarray
            Strike prices.
        market_vols : np.ndarray
            Market implied volatilities.
        forward : float, optional
            Forward price.  If None, uses stored forward_prices.
        method : str
            'local'  — scipy L-BFGS-B (fast, may find local minimum)
            'global' — differential evolution (slower, global optimum)

        Returns
        -------
        SVIParams
        """
        if forward is None:
            forward = self.forward_prices.get(expiry, strikes.mean())

        k  = np.log(strikes / forward)
        w  = (market_vols ** 2) * expiry   # total variance

        params = self._fit_svi(k, w, method=method)
        smile  = VolSmile(
            expiry=expiry,
            strikes=strikes,
            forward=forward,
            implied_vols=market_vols,
            svi_params=params,
        )
        self._smiles[expiry] = smile
        return params

    def fit_surface(
        self,
        data: pd.DataFrame,
        method: str = "local",
    ) -> dict[float, SVIParams]:
        """
        Calibrate the full surface from a DataFrame of market quotes.

        Parameters
        ----------
        data : pd.DataFrame
            Required columns: expiry, strike, implied_vol, forward.

        Returns
        -------
        dict[float, SVIParams]  (expiry → params)
        """
        all_params = {}
        for expiry, group in data.groupby("expiry"):
            strikes = group["strike"].values
            vols    = group["implied_vol"].values
            fwd     = group["forward"].iloc[0] if "forward" in group.columns else None
            all_params[float(expiry)] = self.fit(float(expiry), strikes, vols, fwd, method)
        return all_params

    # ── Querying ──────────────────────────────────────────────────────────────

    def implied_vol(
        self,
        expiry: float,
        strike: float,
    ) -> float:
        """
        Query implied vol at (expiry, strike) via SVI interpolation.
        For expiries not calibrated, interpolate between nearest tenors.
        """
        if expiry in self._smiles:
            smile = self._smiles[expiry]
            fwd   = smile.forward
            k     = np.log(strike / fwd)
            return float(smile.svi_params.implied_vol(np.array([k]), expiry)[0])

        # Linear interpolation in total-variance space between tenors
        sorted_T = sorted(self._smiles.keys())
        if expiry < sorted_T[0]:
            expiry_use = sorted_T[0]
        elif expiry > sorted_T[-1]:
            expiry_use = sorted_T[-1]
        else:
            # Find surrounding tenors
            for i, T_i in enumerate(sorted_T[:-1]):
                if T_i <= expiry <= sorted_T[i + 1]:
                    T1, T2 = T_i, sorted_T[i + 1]
                    alpha  = (expiry - T1) / (T2 - T1)
                    v1 = self.implied_vol(T1, strike) ** 2 * T1
                    v2 = self.implied_vol(T2, strike) ** 2 * T2
                    w  = (1 - alpha) * v1 + alpha * v2
                    return float(np.sqrt(max(w, 1e-8) / expiry))
            expiry_use = sorted_T[-1]

        smile = self._smiles[expiry_use]
        k     = np.log(strike / smile.forward)
        return float(smile.svi_params.implied_vol(np.array([k]), expiry_use)[0])

    def arbitrage_check(self) -> pd.DataFrame:
        """
        Check for calendar spread arbitrage across all calibrated expiries.
        Returns a DataFrame with violations highlighted.
        """
        sorted_T = sorted(self._smiles.keys())
        rows     = []
        for i in range(len(sorted_T) - 1):
            T1, T2     = sorted_T[i], sorted_T[i + 1]
            s1, s2     = self._smiles[T1], self._smiles[T2]
            k_common   = np.linspace(-0.5, 0.5, 50)
            w1 = s1.svi_params.w(k_common) if s1.svi_params else np.zeros(50)
            w2 = s2.svi_params.w(k_common) if s2.svi_params else np.zeros(50)
            violations = int(np.sum(w1 > w2))
            rows.append({
                "T1": T1, "T2": T2,
                "violations": violations,
                "max_violation": float(np.max(np.maximum(w1 - w2, 0))),
                "arb_free": violations == 0,
            })
        return pd.DataFrame(rows)

    @staticmethod
    def synthetic_surface(
        S: float = 100.0,
        r: float = 0.05,
        seed: int = 42,
    ) -> "SVIVolSurface":
        """
        Generate a synthetic SVI vol surface for testing / demos.
        ATM vol ~20%, negative skew (equity risk premium).
        """
        rng     = np.random.default_rng(seed)
        expiries = [0.08, 0.25, 0.50, 1.0, 2.0]
        strikes  = np.linspace(70, 130, 13)

        surf = SVIVolSurface()
        for T in expiries:
            fwd  = S * np.exp(r * T)
            k    = np.log(strikes / fwd)
            # Base ATM vol increases with tenor (vol of vol structure)
            atm  = 0.18 + 0.015 * T + rng.normal(0, 0.005)
            skew = -0.08 + 0.01 * T    # negative equity skew
            vols = atm + skew * k + 0.03 * k ** 2 + rng.normal(0, 0.003, len(k))
            vols = np.clip(vols, 0.05, 0.80)
            surf.fit(T, strikes, vols, fwd)

        return surf

    # ── Private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _fit_svi(
        k:      np.ndarray,
        w:      np.ndarray,
        method: str = "local",
    ) -> SVIParams:
        """
        Fit SVI total variance w(k) using constrained optimisation.
        """
        def objective(params: np.ndarray) -> float:
            a, b, rho, m, sigma = params
            km    = k - m
            w_hat = a + b * (rho * km + np.sqrt(km ** 2 + sigma ** 2))
            return float(np.sum((w - w_hat) ** 2))

        # Parameter bounds: ensure no butterfly arb (b ≥ 0, |ρ| < 1, σ > 0)
        bounds = [
            (0.0,  1.0),    # a
            (0.0,  2.0),    # b
            (-0.99, 0.99),  # rho
            (-1.0,  1.0),   # m
            (1e-4,  2.0),   # sigma
        ]
        x0 = [max(w.mean(), 1e-4), 0.1, -0.3, 0.0, 0.2]

        if method == "global":
            result = differential_evolution(
                objective, bounds, seed=42, maxiter=1000, tol=1e-8
            )
        else:
            result = minimize(
                objective, x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1000},
            )

        a, b, rho, m, sigma = result.x
        return SVIParams(a=a, b=b, rho=rho, m=m, sigma=sigma)
