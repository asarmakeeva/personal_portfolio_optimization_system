"""
Rebalancing strategies for portfolio management.
"""

import numpy as np
from typing import Optional
from portfolio_optimizer.core.portfolio import Portfolio
from portfolio_optimizer.optimization.optimizer import Optimizer


class PeriodicRebalance:
    """
    Periodic rebalancing to target weights.
    """

    def __init__(
        self,
        target_weights: Optional[np.ndarray] = None,
        optimizer: Optional[Optimizer] = None,
    ):
        """
        Initialize periodic rebalancing strategy.

        Args:
            target_weights: Fixed target weights (if None, use optimizer)
            optimizer: Optimizer to compute weights dynamically
        """
        self.target_weights = target_weights
        self.optimizer = optimizer

    def __call__(self, portfolio: Portfolio) -> np.ndarray:
        """
        Get rebalancing weights.

        Args:
            portfolio: Current portfolio

        Returns:
            New target weights
        """
        if self.target_weights is not None:
            return self.target_weights

        if self.optimizer is not None:
            result = self.optimizer.optimize(portfolio)
            return result['weights']

        # Default: equal weights
        n_assets = len(portfolio.assets)
        return np.ones(n_assets) / n_assets


class ThresholdRebalance:
    """
    Rebalance when weights drift beyond threshold.
    """

    def __init__(
        self,
        target_weights: np.ndarray,
        threshold: float = 0.05,
    ):
        """
        Initialize threshold rebalancing.

        Args:
            target_weights: Target weights
            threshold: Maximum allowed drift from target
        """
        self.target_weights = target_weights
        self.threshold = threshold

    def __call__(self, portfolio: Portfolio) -> np.ndarray:
        """
        Rebalance if drift exceeds threshold.

        Args:
            portfolio: Current portfolio

        Returns:
            New weights (target weights if rebalancing, current otherwise)
        """
        current_weights = portfolio.get_weights()

        # Calculate maximum drift
        max_drift = np.max(np.abs(current_weights - self.target_weights))

        if max_drift > self.threshold:
            # Rebalance to target
            return self.target_weights
        else:
            # Keep current weights
            return current_weights


class VolatilityTargetRebalance:
    """
    Rebalance to maintain target volatility.
    """

    def __init__(
        self,
        target_volatility: float = 0.10,
        lookback_window: int = 60,
    ):
        """
        Initialize volatility targeting.

        Args:
            target_volatility: Target annualized volatility
            lookback_window: Window for volatility estimation (days)
        """
        self.target_volatility = target_volatility
        self.lookback_window = lookback_window

    def __call__(self, portfolio: Portfolio) -> np.ndarray:
        """
        Scale weights to achieve target volatility.

        Args:
            portfolio: Current portfolio

        Returns:
            Scaled weights
        """
        current_weights = portfolio.get_weights()

        # Estimate current volatility
        returns = portfolio.portfolio_returns()

        if len(returns) < self.lookback_window:
            # Not enough history, return current weights
            return current_weights

        recent_returns = returns.tail(self.lookback_window)
        current_vol = float(recent_returns.std() * np.sqrt(252))

        # Calculate scaling factor
        scale = self.target_volatility / current_vol

        # Clip scale to reasonable range
        scale = np.clip(scale, 0.5, 2.0)

        # Scale weights (need to adjust for leverage/cash)
        # For long-only, we just return original weights or cash
        if scale < 1.0:
            # Reduce exposure by adding cash
            scaled_weights = current_weights * scale
        else:
            # Can't leverage in long-only, so return current weights
            scaled_weights = current_weights

        # Normalize to ensure they sum to 1
        scaled_weights = scaled_weights / scaled_weights.sum()

        return scaled_weights


class MomentumRebalance:
    """
    Momentum-based rebalancing strategy.
    """

    def __init__(
        self,
        lookback_period: int = 126,  # 6 months
        n_top_assets: Optional[int] = None,
    ):
        """
        Initialize momentum strategy.

        Args:
            lookback_period: Lookback period for momentum calculation
            n_top_assets: Number of top assets to hold (None = all)
        """
        self.lookback_period = lookback_period
        self.n_top_assets = n_top_assets

    def __call__(self, portfolio: Portfolio) -> np.ndarray:
        """
        Allocate based on momentum.

        Args:
            portfolio: Current portfolio

        Returns:
            New weights based on momentum
        """
        n_assets = len(portfolio.assets)

        # Calculate momentum for each asset
        momentums = []

        for asset in portfolio.assets.values():
            if asset.returns is None or len(asset.returns) < self.lookback_period:
                momentums.append(0.0)
            else:
                recent_returns = asset.returns.tail(self.lookback_period)
                momentum = (1 + recent_returns).prod() - 1
                momentums.append(momentum)

        momentums = np.array(momentums)

        # Select top assets
        if self.n_top_assets is not None:
            top_indices = np.argsort(momentums)[-self.n_top_assets:]
            weights = np.zeros(n_assets)
            weights[top_indices] = 1.0 / self.n_top_assets
        else:
            # Weight proportional to momentum (only positive)
            momentums = np.maximum(momentums, 0)

            if momentums.sum() > 0:
                weights = momentums / momentums.sum()
            else:
                weights = np.ones(n_assets) / n_assets

        return weights


class MinimumVarianceRebalance:
    """
    Rebalance to minimum variance portfolio.
    """

    def __init__(self, lookback_period: int = 252):
        """
        Initialize minimum variance rebalancing.

        Args:
            lookback_period: Lookback period for covariance estimation
        """
        self.lookback_period = lookback_period

    def __call__(self, portfolio: Portfolio) -> np.ndarray:
        """
        Compute minimum variance weights.

        Args:
            portfolio: Current portfolio

        Returns:
            Minimum variance weights
        """
        from portfolio_optimizer.optimization.mean_variance import MeanVarianceOptimizer

        optimizer = MeanVarianceOptimizer()

        # Get recent covariance matrix
        returns_matrix = portfolio.get_returns_matrix()

        if len(returns_matrix) >= self.lookback_period:
            recent_returns = returns_matrix.tail(self.lookback_period)
            cov_matrix = recent_returns.cov().values * 252
        else:
            cov_matrix = portfolio.get_covariance_matrix()

        weights = optimizer.minimum_variance_portfolio(cov_matrix)

        return weights
