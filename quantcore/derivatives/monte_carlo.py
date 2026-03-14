"""
Monte Carlo option pricing.

Implements:
1. Heston (1993) stochastic volatility model — Milstein discretisation
   with variance reduction (antithetic variates + control variate).

2. Longstaff-Schwartz (2001) American option pricing via
   Least-Squares Monte Carlo (LSM).

Heston SDE:
    dS/S = (r - q) dt + √v dW₁
    dv   = κ(θ - v) dt + ξ√v dW₂
    E[dW₁ dW₂] = ρ dt

LSM: At each time step, regress continuation value on basis functions
(1, S, S², log(S)) of in-the-money paths, then compare vs intrinsic value.

Reference:
    Heston, S. (1993). "A Closed-Form Solution for Options with Stochastic
    Volatility with Applications to Bond and Currency Options."
    Longstaff, F. & Schwartz, E. (2001). "Valuing American Options by
    Simulation: A Simple Least-Squares Approach."
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["HestonMC", "LSMAmericanOption", "HestonParams"]


@dataclass
class HestonParams:
    """Heston model parameters."""
    kappa:  float = 2.0    # mean-reversion speed
    theta:  float = 0.04   # long-run variance (≈ 20% vol)
    xi:     float = 0.40   # vol-of-vol
    rho:    float = -0.70  # spot-vol correlation
    v0:     float = 0.04   # initial variance

    def feller_condition(self) -> bool:
        """Feller condition: 2κθ > ξ²  ensures v > 0."""
        return 2 * self.kappa * self.theta > self.xi ** 2


class HestonMC:
    """
    Heston (1993) stochastic volatility Monte Carlo pricer.

    Uses Milstein discretisation for the variance process (reduces bias)
    and antithetic variates for variance reduction.

    Parameters
    ----------
    S0 : float
        Initial spot price.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    params : HestonParams
        Heston model parameters.
    """

    def __init__(
        self,
        S0:     float,
        r:      float,
        q:      float         = 0.0,
        params: HestonParams  = None,
    ) -> None:
        self.S0     = S0
        self.r      = r
        self.q      = q
        self.params = params or HestonParams()

    def price(
        self,
        K:         float,
        T:         float,
        option_type: str  = "call",
        n_paths:   int    = 100_000,
        n_steps:   int    = 252,
        seed:      int    = 42,
        antithetic: bool  = True,
        control_variate: bool = True,
    ) -> dict[str, float]:
        """
        Price a European option under Heston dynamics.

        Parameters
        ----------
        K : float
            Strike price.
        T : float
            Time to expiry (years).
        option_type : str
            'call' or 'put'.
        n_paths : int
            Number of Monte Carlo paths (before antithetic doubling).
        n_steps : int
            Time steps per path.
        antithetic : bool
            Use antithetic variates for variance reduction.
        control_variate : bool
            Use geometric Brownian motion price as control variate.

        Returns
        -------
        dict with 'price', 'std_error', 'confidence_interval_95'
        """
        rng = np.random.default_rng(seed)
        dt  = T / n_steps
        n   = n_paths // 2 if antithetic else n_paths

        # Simulate paths
        S_T, S_T_anti = self._simulate_heston(n, n_steps, T, rng, antithetic)

        # Payoffs
        if option_type.lower() == "call":
            payoffs      = np.maximum(S_T - K, 0)
            payoffs_anti = np.maximum(S_T_anti - K, 0) if antithetic else payoffs
        else:
            payoffs      = np.maximum(K - S_T, 0)
            payoffs_anti = np.maximum(K - S_T_anti, 0) if antithetic else payoffs

        disc = np.exp(-self.r * T)

        if antithetic:
            all_payoffs = np.concatenate([payoffs, payoffs_anti])
        else:
            all_payoffs = payoffs

        if control_variate:
            # Control variate: BS price under Heston mean-vol
            from quantcore.derivatives.options import BlackScholes
            avg_vol  = np.sqrt(self.params.theta)
            bs       = BlackScholes(self.S0, K, T, self.r, avg_vol, self.q)
            bs_price = bs.price(option_type)

            # GBM terminal prices for CV
            W    = rng.standard_normal(len(all_payoffs))
            S_cv = self.S0 * np.exp(
                (self.r - self.q - 0.5 * avg_vol ** 2) * T + avg_vol * np.sqrt(T) * W
            )
            if option_type.lower() == "call":
                cv_payoffs = np.maximum(S_cv - K, 0)
            else:
                cv_payoffs = np.maximum(K - S_cv, 0)

            cv_mean = cv_payoffs.mean()
            c_coeff = np.cov(all_payoffs, cv_payoffs)[0, 1] / (cv_payoffs.var() + 1e-10)
            adj_payoffs = all_payoffs - c_coeff * (cv_payoffs - cv_mean)
        else:
            adj_payoffs = all_payoffs

        price  = disc * adj_payoffs.mean()
        stderr = disc * adj_payoffs.std() / np.sqrt(len(adj_payoffs))

        return {
            "price":                float(price),
            "std_error":            float(stderr),
            "confidence_lower_95":  float(price - 1.96 * stderr),
            "confidence_upper_95":  float(price + 1.96 * stderr),
            "n_paths_effective":    len(adj_payoffs),
        }

    def _simulate_heston(
        self,
        n_paths: int,
        n_steps: int,
        T: float,
        rng: np.random.Generator,
        antithetic: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Milstein discretisation of Heston SDE."""
        p = self.params
        dt  = T / n_steps
        sqdt = np.sqrt(dt)

        S = np.full(n_paths, self.S0)
        v = np.full(n_paths, p.v0)
        S_a = S.copy() if antithetic else S
        v_a = v.copy() if antithetic else v

        chol = np.array([
            [1.0,   0.0],
            [p.rho, np.sqrt(1 - p.rho ** 2)],
        ])

        for _ in range(n_steps):
            z = rng.standard_normal((n_paths, 2)) @ chol.T
            z1, z2 = z[:, 0], z[:, 1]

            sqrt_v = np.sqrt(np.maximum(v, 0))
            # Milstein for variance
            v_new = (
                v
                + p.kappa * (p.theta - v) * dt
                + p.xi * sqrt_v * sqdt * z2
                + 0.25 * p.xi ** 2 * dt * (z2 ** 2 - 1)
            )
            v = np.maximum(v_new, 0)

            # Log-Euler for spot
            S = S * np.exp(
                (self.r - self.q - 0.5 * np.maximum(v, 0)) * dt
                + sqrt_v * sqdt * z1
            )

            if antithetic:
                sqrt_v_a = np.sqrt(np.maximum(v_a, 0))
                v_a_new  = (
                    v_a
                    + p.kappa * (p.theta - v_a) * dt
                    + p.xi * sqrt_v_a * sqdt * (-z2)
                    + 0.25 * p.xi ** 2 * dt * (z2 ** 2 - 1)
                )
                v_a = np.maximum(v_a_new, 0)
                S_a = S_a * np.exp(
                    (self.r - self.q - 0.5 * np.maximum(v_a, 0)) * dt
                    + sqrt_v_a * sqdt * (-z1)
                )

        return S, (S_a if antithetic else S)


class LSMAmericanOption:
    """
    Longstaff-Schwartz (2001) American option pricer.

    Uses polynomial regression on in-the-money paths to estimate the
    continuation value at each exercise date.

    Parameters
    ----------
    S0 : float
        Initial spot price.
    r : float
        Risk-free rate.
    sigma : float
        Constant volatility (Black-Scholes dynamics for LSM).
    """

    def __init__(self, S0: float, r: float, sigma: float, q: float = 0.0) -> None:
        self.S0    = S0
        self.r     = r
        self.sigma = sigma
        self.q     = q

    def price(
        self,
        K:           float,
        T:           float,
        option_type: str = "put",
        n_paths:     int = 50_000,
        n_steps:     int = 252,
        degree:      int = 3,
        seed:        int = 42,
    ) -> dict[str, float]:
        """
        Price an American option via LSM regression.

        Parameters
        ----------
        degree : int
            Polynomial degree for continuation value regression (2–4).
        """
        rng  = np.random.default_rng(seed)
        dt   = T / n_steps
        disc = np.exp(-self.r * dt)

        # Simulate GBM paths
        S = self._simulate_gbm(n_paths, n_steps, T, rng)

        # Intrinsic value at each step
        if option_type.lower() == "put":
            intrinsic = np.maximum(K - S, 0)
        else:
            intrinsic = np.maximum(S - K, 0)

        # LSM backward induction
        cashflow = intrinsic[:, -1].copy()  # payoff at maturity

        for t in range(n_steps - 2, 0, -1):
            # Discount cashflows one period
            cashflow *= disc

            itm = intrinsic[:, t] > 0
            if itm.sum() < 10:
                continue

            X = S[itm, t]
            Y = cashflow[itm]

            # Laguerre basis functions (Longstaff-Schwartz 2001)
            basis = self._basis(X, degree)
            coef  = np.linalg.lstsq(basis, Y, rcond=None)[0]
            cont  = basis @ coef

            exercise_now = intrinsic[itm, t] > cont
            idx = np.where(itm)[0]
            cashflow[idx[exercise_now]] = intrinsic[idx[exercise_now], t]

        price  = disc * cashflow.mean()
        stderr = disc * cashflow.std() / np.sqrt(n_paths)

        return {
            "price":               float(price),
            "std_error":           float(stderr),
            "confidence_lower_95": float(price - 1.96 * stderr),
            "confidence_upper_95": float(price + 1.96 * stderr),
        }

    def _simulate_gbm(
        self,
        n_paths: int,
        n_steps: int,
        T: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Simulate GBM paths (antithetic for variance reduction)."""
        dt   = T / n_steps
        n    = n_paths // 2
        Z    = rng.standard_normal((n, n_steps))
        Z    = np.vstack([Z, -Z])   # antithetic
        logS = (
            np.log(self.S0)
            + np.cumsum(
                (self.r - self.q - 0.5 * self.sigma ** 2) * dt
                + self.sigma * np.sqrt(dt) * Z,
                axis=1,
            )
        )
        S = np.exp(logS)
        return np.hstack([np.full((n_paths, 1), self.S0), S])

    @staticmethod
    def _basis(X: np.ndarray, degree: int) -> np.ndarray:
        """Laguerre basis: [1, L_1(X/K), L_2(X/K), ...] where L are Laguerre polys."""
        cols = [np.ones(len(X))]
        for d in range(1, degree + 1):
            cols.append(np.exp(-X / 2) * np.polyval(
                np.polynomial.laguerre.lag2poly([0] * d + [1]), X
            ))
        return np.column_stack(cols)
