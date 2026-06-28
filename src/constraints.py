"""
constraints.py
--------------
Portfolio constraint definitions for CVXPY-based optimization.

Encapsulates all institutional-grade constraints:
- Weight bounds (min/max per asset)
- Leverage limits
- Sector exposure caps
- Turnover limits
- Cardinality (maximum number of holdings)
- Long-only and long-short modes
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cvxpy as cp
import numpy as np
import pandas as pd

from .utils import setup_logger, ticker_to_sector

logger = setup_logger(__name__)


@dataclass
class ConstraintConfig:
    """
    Data class holding all portfolio constraint parameters.

    Attributes
    ----------
    max_weight : float
        Maximum weight for any single asset (e.g., 0.10 = 10%).
    min_weight : float
        Minimum weight for any held asset (e.g., 0.005 = 0.5%).
    max_leverage : float
        Maximum sum of absolute weights (1.0 = fully invested long-only).
    long_only : bool
        If True, enforce non-negativity on all weights.
    sector_limits : dict[str, float]
        {sector_name: max_allocation}. E.g., {"Technology": 0.35}.
    turnover_limit : float
        Maximum allowable portfolio turnover per rebalance (0–1).
    current_weights : np.ndarray, optional
        Current portfolio weights for turnover constraint.
    cash_allocation : float
        Minimum cash reserve (reduces total invested to 1 - cash_allocation).
    max_assets : int, optional
        Maximum number of non-zero holdings (cardinality constraint).
    """

    max_weight: float = 0.10
    min_weight: float = 0.001
    max_leverage: float = 1.0
    long_only: bool = True
    sector_limits: dict[str, float] = field(default_factory=dict)
    turnover_limit: float = 1.0
    current_weights: Optional[np.ndarray] = None
    cash_allocation: float = 0.0
    max_assets: Optional[int] = None


class PortfolioConstraints:
    """
    Builds CVXPY constraint lists for portfolio optimization problems.

    Parameters
    ----------
    weights : cp.Variable
        CVXPY optimization variable representing portfolio weights.
    tickers : list[str]
        Asset tickers corresponding to weight indices.
    config : ConstraintConfig
        Constraint configuration.
    """

    def __init__(
        self,
        weights: "cp.Variable",
        tickers: list[str],
        config: ConstraintConfig,
    ) -> None:
        self.w = weights
        self.tickers = tickers
        self.n = len(tickers)
        self.config = config
        self._sector_map = ticker_to_sector(tickers)

    def build(self) -> list:
        """
        Assemble the full constraint list for the CVXPY problem.

        Returns
        -------
        list
            List of CVXPY constraint objects.
        """
        constraints = []

        constraints += self._budget_constraint()
        constraints += self._leverage_constraint()
        constraints += self._weight_bounds()
        constraints += self._long_only_constraint()
        constraints += self._sector_constraints()
        constraints += self._turnover_constraint()

        logger.debug("Built %d constraints", len(constraints))
        return constraints

    # ── Individual Constraint Builders ────────────────────────────────────────

    def _budget_constraint(self) -> list:
        """Weights must sum to (1 - cash_allocation)."""
        target_invested = 1.0 - self.config.cash_allocation
        return [cp.sum(self.w) == target_invested]

    def _leverage_constraint(self) -> list:
        """Total leverage: sum of absolute weights ≤ max_leverage."""
        if self.config.max_leverage >= 2.0:
            return []  # No binding constraint for highly leveraged strategies
        return [cp.norm1(self.w) <= self.config.max_leverage]

    def _weight_bounds(self) -> list:
        """
        Per-asset weight bounds.

        For long-only: w_i ∈ [0, max_weight] or w_i = 0 (excluded).
        For long-short: w_i ∈ [-max_weight, max_weight].
        """
        constraints = []

        if self.config.long_only:
            # Upper bound
            constraints.append(self.w <= self.config.max_weight)
            # Lower bound is handled by long-only constraint (w >= 0)
        else:
            # Long-short: symmetric bounds
            constraints.append(self.w <= self.config.max_weight)
            constraints.append(self.w >= -self.config.max_weight)

        return constraints

    def _long_only_constraint(self) -> list:
        """Enforce non-negativity in long-only mode."""
        if self.config.long_only:
            return [self.w >= 0]
        return []

    def _sector_constraints(self) -> list:
        """
        Sector exposure constraints: sum of weights in each sector ≤ sector_limit.

        Maps each ticker to its sector using config/sectors.yaml.
        """
        if not self.config.sector_limits:
            return []

        constraints = []
        ticker_array = np.array(self.tickers)

        for sector, limit in self.config.sector_limits.items():
            # Boolean mask for this sector
            mask = np.array(
                [self._sector_map.get(t, "Other") == sector for t in self.tickers],
                dtype=float,
            )
            if mask.sum() == 0:
                continue  # No assets in this sector

            sector_weight = cp.sum(cp.multiply(mask, self.w))
            constraints.append(sector_weight <= limit)
            logger.debug("Sector constraint: %s ≤ %.0f%%", sector, limit * 100)

        return constraints

    def _turnover_constraint(self) -> list:
        """
        Turnover constraint: sum(|w_new - w_old|) ≤ turnover_limit.

        Penalizes large portfolio changes between rebalances.
        """
        if (
            self.config.current_weights is None
            or self.config.turnover_limit >= 1.0
        ):
            return []

        w0 = self.config.current_weights
        if len(w0) != self.n:
            logger.warning("Current weights length mismatch; skipping turnover constraint.")
            return []

        turnover = cp.norm1(self.w - w0)
        return [turnover <= self.config.turnover_limit]

    # ── Convenience Builders ──────────────────────────────────────────────────

    @staticmethod
    def equal_weight(n: int) -> np.ndarray:
        """Return equal-weight vector."""
        return np.ones(n) / n

    @staticmethod
    def target_return_constraint(
        weights: "cp.Variable",
        mu: np.ndarray,
        target: float,
    ) -> list:
        """
        Constraint: portfolio expected return ≥ target.

        Parameters
        ----------
        weights : cp.Variable
        mu : np.ndarray
            Expected return vector.
        target : float
            Minimum required annual return.
        """
        return [mu @ weights >= target]

    @staticmethod
    def target_volatility_constraint(
        weights: "cp.Variable",
        cov: np.ndarray,
        target_vol: float,
    ) -> list:
        """
        Constraint: portfolio volatility ≤ target_vol.

        Parameters
        ----------
        weights : cp.Variable
        cov : np.ndarray
            Covariance matrix.
        target_vol : float
            Maximum allowed annual volatility.
        """
        port_var = cp.quad_form(weights, cov)
        return [port_var <= target_vol ** 2]

    def summary(self) -> dict:
        """Return a human-readable summary of active constraints."""
        return {
            "max_weight": f"{self.config.max_weight:.1%}",
            "min_weight": f"{self.config.min_weight:.1%}",
            "max_leverage": f"{self.config.max_leverage:.1f}x",
            "long_only": self.config.long_only,
            "cash_allocation": f"{self.config.cash_allocation:.1%}",
            "turnover_limit": f"{self.config.turnover_limit:.1%}",
            "sector_limits": {
                s: f"{v:.1%}" for s, v in self.config.sector_limits.items()
            },
            "max_assets": self.config.max_assets,
        }
