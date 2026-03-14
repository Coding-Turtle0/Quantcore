"""
Black-Scholes-Merton option pricing with complete Greeks.

Implements the closed-form BSM formulae for European options and
computes all first and second-order sensitivities:

    First-order (Delta family):
        Delta (Δ)  — dV/dS
        Vega  (ν)  — dV/dσ
        Theta (Θ)  — dV/dt
        Rho   (ρ)  — dV/dr

    Second-order:
        Gamma (Γ)  — d²V/dS²
        Vanna        — d²V/dSdσ   (delta sensitivity to vol)
        Volga / Vomma — d²V/dσ²  (vega sensitivity to vol)
        Charm        — d²V/dSdt  (delta decay per day)
        Veta         — d²V/dσdt  (vega decay per day)
        Speed        — d³V/dS³   (gamma sensitivity to spot)
        Color / DgammaDtime — dΓ/dt

Reference: Hull, J.C. — Options, Futures, and Other Derivatives (10th ed.)
"""

from __future__ import annotations

from enum import Enum
from dataclasses import dataclass, field
from typing import overload

import numpy as np
from scipy.stats import norm

__all__ = ["BlackScholes", "OptionType", "Greeks"]


class OptionType(str, Enum):
    CALL = "call"
    PUT  = "put"


@dataclass
class Greeks:
    """Container for all option Greeks."""
    option_type: str
    price:  float
    delta:  float
    gamma:  float
    vega:   float
    theta:  float    # per calendar day
    rho:    float
    vanna:  float
    volga:  float    # vomma
    charm:  float    # delta bleed per day
    speed:  float    # dΓ/dS
    color:  float    # dΓ/dt per day

    def __str__(self) -> str:
        return (
            f"\nBlack-Scholes Greeks ({self.option_type.upper()})\n"
            f"{'─'*40}\n"
            f"  Price  : {self.price:>10.4f}\n"
            f"  Delta  : {self.delta:>10.4f}\n"
            f"  Gamma  : {self.gamma:>10.6f}\n"
            f"  Vega   : {self.vega:>10.4f}  (per 1% vol)\n"
            f"  Theta  : {self.theta:>10.4f}  (per day)\n"
            f"  Rho    : {self.rho:>10.4f}  (per 1% rate)\n"
            f"  Vanna  : {self.vanna:>10.6f}\n"
            f"  Volga  : {self.volga:>10.6f}\n"
            f"  Charm  : {self.charm:>10.6f}  (per day)\n"
            f"  Speed  : {self.speed:>10.8f}\n"
            f"  Color  : {self.color:>10.6f}  (per day)\n"
        )


class BlackScholes:
    """
    Black-Scholes-Merton option pricer with full Greeks.

    Parameters
    ----------
    S : float
        Current spot price.
    K : float
        Strike price.
    T : float
        Time to expiry in years.
    r : float
        Continuously compounded risk-free rate.
    sigma : float
        Implied / historical volatility (annualised).
    q : float
        Continuous dividend yield.  Default 0.
    """

    def __init__(
        self,
        S:     float,
        K:     float,
        T:     float,
        r:     float,
        sigma: float,
        q:     float = 0.0,
    ) -> None:
        if T <= 0:
            raise ValueError(f"T must be positive, got {T}")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")

        self.S     = float(S)
        self.K     = float(K)
        self.T     = float(T)
        self.r     = float(r)
        self.sigma = float(sigma)
        self.q     = float(q)

        # Pre-compute d1, d2
        sqT       = np.sqrt(T)
        self._d1  = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqT)
        self._d2  = self._d1 - sigma * sqT
        self._sqT = sqT

        # Standard normal CDF / PDF values
        self._N_d1  = norm.cdf(self._d1)
        self._N_d2  = norm.cdf(self._d2)
        self._N_md1 = norm.cdf(-self._d1)
        self._N_md2 = norm.cdf(-self._d2)
        self._n_d1  = norm.pdf(self._d1)   # φ(d1)

    # ── Pricing ───────────────────────────────────────────────────────────────

    def price(self, option_type: str | OptionType = "call") -> float:
        """Black-Scholes European option price."""
        S, K, T, r, q = self.S, self.K, self.T, self.r, self.q
        disc  = np.exp(-r * T)
        disc_q = np.exp(-q * T)

        if str(option_type).lower() in ("call", OptionType.CALL):
            return float(
                S * disc_q * self._N_d1 - K * disc * self._N_d2
            )
        else:  # put
            return float(
                K * disc * self._N_md2 - S * disc_q * self._N_md1
            )

    def put_call_parity(self, option_type: str = "call") -> float:
        """
        Cross-check via put-call parity:
        C - P = S·e^{-qT} - K·e^{-rT}
        """
        c = self.price("call")
        p = self.price("put")
        parity = c - p - self.S * np.exp(-self.q * self.T) + self.K * np.exp(-self.r * self.T)
        assert abs(parity) < 1e-8, f"Put-call parity violated: {parity}"
        return self.price(option_type)

    # ── First-order Greeks ────────────────────────────────────────────────────

    def delta(self, option_type: str = "call") -> float:
        """Δ = ∂V/∂S"""
        e_q = np.exp(-self.q * self.T)
        if str(option_type).lower() == "call":
            return float(e_q * self._N_d1)
        else:
            return float(e_q * (self._N_d1 - 1))

    def vega(self) -> float:
        """ν = ∂V/∂σ  (per unit vol, i.e. 1.0 = 100% vol change)."""
        return float(
            self.S * np.exp(-self.q * self.T) * self._n_d1 * self._sqT
        )

    def theta(self, option_type: str = "call") -> float:
        """
        Θ = ∂V/∂t  (annualised; divide by 252 for daily theta).
        Sign convention: negative for long options.
        """
        S, K, T, r, q, sigma = self.S, self.K, self.T, self.r, self.q, self.sigma
        e_q   = np.exp(-q * T)
        e_r   = np.exp(-r * T)

        common = -(S * e_q * self._n_d1 * sigma) / (2 * self._sqT)

        if str(option_type).lower() == "call":
            return float(common - r * K * e_r * self._N_d2 + q * S * e_q * self._N_d1)
        else:
            return float(common + r * K * e_r * self._N_md2 - q * S * e_q * self._N_md1)

    def rho(self, option_type: str = "call") -> float:
        """ρ = ∂V/∂r  (per unit rate, i.e. 1.0 = 100% rate change)."""
        K, T, r = self.K, self.T, self.r
        if str(option_type).lower() == "call":
            return float(K * T * np.exp(-r * T) * self._N_d2)
        else:
            return float(-K * T * np.exp(-r * T) * self._N_md2)

    # ── Second-order Greeks ───────────────────────────────────────────────────

    def gamma(self) -> float:
        """Γ = ∂²V/∂S²  (same for calls and puts)."""
        return float(
            np.exp(-self.q * self.T) * self._n_d1
            / (self.S * self.sigma * self._sqT)
        )

    def vanna(self) -> float:
        """Vanna = ∂²V/∂S∂σ = -φ(d1) · d2/σ"""
        return float(
            -np.exp(-self.q * self.T) * self._n_d1 * self._d2 / self.sigma
        )

    def volga(self) -> float:
        """Volga / Vomma = ∂²V/∂σ²  (vega sensitivity to vol)."""
        return float(
            self.vega() * self._d1 * self._d2 / self.sigma
        )

    def charm(self, option_type: str = "call") -> float:
        """
        Charm / Delta bleed = ∂²V/∂S∂t  (delta decay per day).
        Divide by 252 to get per-calendar-day charm.
        """
        e_q  = np.exp(-self.q * self.T)
        d1, d2, sqT = self._d1, self._d2, self._sqT

        inner = (
            self.r - self.q - self.q * d1 / (self.sigma * sqT)
            + (2 * (self.r - self.q) * self.T - d2 * sqT)
            / (2 * self.T * self.sigma * sqT)
        )
        charm_ann = -e_q * self._n_d1 * inner
        if str(option_type).lower() == "put":
            charm_ann = charm_ann + self.q * e_q * (1 - self._N_d1)

        return float(charm_ann)

    def speed(self) -> float:
        """Speed = ∂³V/∂S³ = -(Γ/S)(d1/(σ√T) + 1)"""
        return float(
            -self.gamma() / self.S * (self._d1 / (self.sigma * self._sqT) + 1)
        )

    def color(self) -> float:
        """Color / DgammaDtime = ∂Γ/∂t (annualised)."""
        e_q    = np.exp(-self.q * self.T)
        d1, d2 = self._d1, self._d2
        sqT    = self._sqT

        return float(
            -e_q * self._n_d1
            / (2 * self.S * self.T * self.sigma * sqT)
            * (
                2 * self.q * self.T
                + 1
                + d1 * (2 * (self.r - self.q) * self.T - d2 * sqT)
                / (self.sigma * sqT)
            )
        )

    # ── Full Greeks ───────────────────────────────────────────────────────────

    def all_greeks(self, option_type: str = "call") -> Greeks:
        """Compute and return all Greeks in one call."""
        return Greeks(
            option_type=option_type,
            price=self.price(option_type),
            delta=self.delta(option_type),
            gamma=self.gamma(),
            vega=self.vega() / 100,      # per 1% vol move
            theta=self.theta(option_type) / 252,  # per calendar day
            rho=self.rho(option_type) / 100,      # per 1% rate move
            vanna=self.vanna(),
            volga=self.volga(),
            charm=self.charm(option_type) / 252,
            speed=self.speed(),
            color=self.color() / 252,
        )

    # ── Implied vol ───────────────────────────────────────────────────────────

    @classmethod
    def implied_vol(
        cls,
        market_price: float,
        S: float,
        K: float,
        T: float,
        r: float,
        option_type: str = "call",
        tol:  float = 1e-6,
        max_iter: int = 200,
    ) -> float:
        """
        Newton-Raphson implied volatility solver.

        Uses Vega as the analytic derivative for fast convergence.
        """
        sigma = 0.30   # initial guess
        for _ in range(max_iter):
            bs    = cls(S, K, T, r, sigma)
            price = bs.price(option_type)
            vega  = bs.vega()
            diff  = price - market_price
            if abs(diff) < tol:
                break
            if abs(vega) < 1e-10:
                break
            sigma = sigma - diff / vega
            sigma = max(1e-6, min(sigma, 10.0))   # bounds

        return float(sigma)
