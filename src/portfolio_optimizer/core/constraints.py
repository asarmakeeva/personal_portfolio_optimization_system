"""
Constraint definitions for portfolio optimization.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional
import numpy as np


class Constraint(ABC):
    """Base class for portfolio constraints."""

    @abstractmethod
    def apply(self, weights: np.ndarray, **kwargs) -> bool:
        """
        Check if weights satisfy the constraint.

        Args:
            weights: Portfolio weights
            **kwargs: Additional parameters

        Returns:
            True if constraint is satisfied
        """
        pass

    @abstractmethod
    def to_cvxpy_constraint(self, weights_var, **kwargs):
        """
        Convert to CVXPY constraint format.

        Args:
            weights_var: CVXPY variable for weights
            **kwargs: Additional parameters

        Returns:
            CVXPY constraint or list of constraints
        """
        pass


class PositionConstraint(Constraint):
    """
    Position size constraints (min/max weight for individual assets).
    """

    def __init__(
        self,
        min_weight: Optional[float] = None,
        max_weight: Optional[float] = None,
        asset_specific: Optional[Dict[int, tuple]] = None,
    ):
        """
        Initialize position constraints.

        Args:
            min_weight: Minimum weight for all assets
            max_weight: Maximum weight for all assets
            asset_specific: Dict mapping asset index to (min, max) tuple
        """
        self.min_weight = min_weight if min_weight is not None else 0.0
        self.max_weight = max_weight if max_weight is not None else 1.0
        self.asset_specific = asset_specific or {}

        if self.min_weight < 0 or self.max_weight > 1:
            raise ValueError("Weights must be between 0 and 1")

        if self.min_weight > self.max_weight:
            raise ValueError("Min weight cannot exceed max weight")

    def apply(self, weights: np.ndarray, **kwargs) -> bool:
        """Check if weights satisfy position constraints."""
        # Check general constraints
        if not np.all(weights >= self.min_weight):
            return False

        if not np.all(weights <= self.max_weight):
            return False

        # Check asset-specific constraints
        for idx, (min_w, max_w) in self.asset_specific.items():
            if weights[idx] < min_w or weights[idx] > max_w:
                return False

        return True

    def to_cvxpy_constraint(self, weights_var, **kwargs):
        """Convert to CVXPY constraints."""
        import cvxpy as cp

        constraints = []

        # General constraints
        constraints.append(weights_var >= self.min_weight)
        constraints.append(weights_var <= self.max_weight)

        # Asset-specific constraints
        for idx, (min_w, max_w) in self.asset_specific.items():
            constraints.append(weights_var[idx] >= min_w)
            constraints.append(weights_var[idx] <= max_w)

        return constraints


class SectorConstraint(Constraint):
    """
    Sector allocation constraints.
    """

    def __init__(
        self,
        sector_map: Dict[int, str],
        sector_limits: Dict[str, tuple],
    ):
        """
        Initialize sector constraints.

        Args:
            sector_map: Map from asset index to sector name
            sector_limits: Dict mapping sector name to (min, max) weight tuple
        """
        self.sector_map = sector_map
        self.sector_limits = sector_limits

    def apply(self, weights: np.ndarray, **kwargs) -> bool:
        """Check if weights satisfy sector constraints."""
        # Calculate sector weights
        sector_weights = self._calculate_sector_weights(weights)

        # Check constraints
        for sector, (min_w, max_w) in self.sector_limits.items():
            sector_weight = sector_weights.get(sector, 0.0)

            if sector_weight < min_w or sector_weight > max_w:
                return False

        return True

    def to_cvxpy_constraint(self, weights_var, **kwargs):
        """Convert to CVXPY constraints."""
        import cvxpy as cp

        constraints = []

        # Group assets by sector
        sectors = {}
        for idx, sector in self.sector_map.items():
            if sector not in sectors:
                sectors[sector] = []
            sectors[sector].append(idx)

        # Add sector constraints
        for sector, (min_w, max_w) in self.sector_limits.items():
            if sector in sectors:
                sector_indices = sectors[sector]
                sector_weight = cp.sum(weights_var[sector_indices])

                constraints.append(sector_weight >= min_w)
                constraints.append(sector_weight <= max_w)

        return constraints

    def _calculate_sector_weights(self, weights: np.ndarray) -> Dict[str, float]:
        """Calculate total weight for each sector."""
        sector_weights = {}

        for idx, sector in self.sector_map.items():
            if sector not in sector_weights:
                sector_weights[sector] = 0.0
            sector_weights[sector] += weights[idx]

        return sector_weights


class TurnoverConstraint(Constraint):
    """
    Turnover constraint (limit changes from current portfolio).
    """

    def __init__(self, current_weights: np.ndarray, max_turnover: float):
        """
        Initialize turnover constraint.

        Args:
            current_weights: Current portfolio weights
            max_turnover: Maximum allowed turnover (0 to 2)
        """
        self.current_weights = current_weights
        self.max_turnover = max_turnover

        if max_turnover < 0 or max_turnover > 2:
            raise ValueError("Max turnover must be between 0 and 2")

    def apply(self, weights: np.ndarray, **kwargs) -> bool:
        """Check if weights satisfy turnover constraint."""
        turnover = np.sum(np.abs(weights - self.current_weights))
        return turnover <= self.max_turnover

    def to_cvxpy_constraint(self, weights_var, **kwargs):
        """Convert to CVXPY constraint."""
        import cvxpy as cp

        turnover = cp.sum(cp.abs(weights_var - self.current_weights))
        return [turnover <= self.max_turnover]


class LongOnlyConstraint(Constraint):
    """
    Long-only constraint (no short positions).
    """

    def apply(self, weights: np.ndarray, **kwargs) -> bool:
        """Check if all weights are non-negative."""
        return np.all(weights >= 0)

    def to_cvxpy_constraint(self, weights_var, **kwargs):
        """Convert to CVXPY constraint."""
        return [weights_var >= 0]


class FullInvestmentConstraint(Constraint):
    """
    Full investment constraint (weights sum to 1).
    """

    def apply(self, weights: np.ndarray, **kwargs) -> bool:
        """Check if weights sum to 1."""
        return np.isclose(np.sum(weights), 1.0, atol=1e-6)

    def to_cvxpy_constraint(self, weights_var, **kwargs):
        """Convert to CVXPY constraint."""
        import cvxpy as cp

        return [cp.sum(weights_var) == 1]


class AssetCountConstraint(Constraint):
    """
    Constraint on number of non-zero positions.
    """

    def __init__(self, min_assets: int = 1, max_assets: Optional[int] = None):
        """
        Initialize asset count constraint.

        Args:
            min_assets: Minimum number of assets to hold
            max_assets: Maximum number of assets to hold
        """
        self.min_assets = min_assets
        self.max_assets = max_assets

    def apply(self, weights: np.ndarray, **kwargs) -> bool:
        """Check if number of non-zero positions is within limits."""
        n_positions = np.sum(weights > 1e-6)

        if n_positions < self.min_assets:
            return False

        if self.max_assets is not None and n_positions > self.max_assets:
            return False

        return True

    def to_cvxpy_constraint(self, weights_var, **kwargs):
        """
        Convert to CVXPY constraint.

        Note: This requires mixed-integer programming which is more complex.
        This is a simplified approximation.
        """
        # This constraint is difficult to express in convex form
        # Usually handled post-optimization or with cardinality constraints
        return []


class RiskBudgetConstraint(Constraint):
    """
    Risk budget constraint (limit contribution to total risk).
    """

    def __init__(
        self,
        risk_budgets: np.ndarray,
        tolerance: float = 0.05,
    ):
        """
        Initialize risk budget constraint.

        Args:
            risk_budgets: Target risk contribution for each asset (must sum to 1)
            tolerance: Tolerance for deviation from target
        """
        if not np.isclose(np.sum(risk_budgets), 1.0, atol=1e-6):
            raise ValueError("Risk budgets must sum to 1")

        self.risk_budgets = risk_budgets
        self.tolerance = tolerance

    def apply(self, weights: np.ndarray, cov_matrix: np.ndarray, **kwargs) -> bool:
        """Check if risk contributions match budgets."""
        # Calculate risk contributions
        portfolio_vol = np.sqrt(np.dot(weights, np.dot(cov_matrix, weights)))

        if portfolio_vol < 1e-10:
            return False

        marginal_contrib = np.dot(cov_matrix, weights) / portfolio_vol
        risk_contrib = weights * marginal_contrib
        risk_contrib = risk_contrib / risk_contrib.sum()

        # Check if within tolerance
        return np.allclose(risk_contrib, self.risk_budgets, atol=self.tolerance)

    def to_cvxpy_constraint(self, weights_var, cov_matrix=None, **kwargs):
        """
        Convert to CVXPY constraint.

        Note: Risk parity constraints are non-convex and require special handling.
        """
        # Risk parity optimization typically requires specialized algorithms
        # This is a placeholder
        return []
