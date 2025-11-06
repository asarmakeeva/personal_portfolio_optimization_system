"""
Black-Litterman Model for Portfolio Optimization

Combines market equilibrium with investor views to generate expected returns.
"""

import numpy as np
from typing import Optional, Dict, List, Tuple
from scipy.linalg import inv


class BlackLittermanOptimizer:
    """
    Implements the Black-Litterman model for asset allocation.

    The model combines:
    1. Market equilibrium (implied returns from market cap weights)
    2. Investor views (subjective expectations about returns)

    To produce a posterior distribution of expected returns.
    """

    def __init__(
        self,
        risk_free_rate: float = 0.02,
        risk_aversion: float = 2.5,
        tau: float = 0.025,
    ):
        """
        Initialize Black-Litterman optimizer.

        Args:
            risk_free_rate: Annual risk-free rate
            risk_aversion: Market risk aversion parameter (typically 2-4)
            tau: Uncertainty in prior (typically 0.01-0.05)
        """
        self.risk_free_rate = risk_free_rate
        self.risk_aversion = risk_aversion
        self.tau = tau

    def implied_returns(
        self,
        market_weights: np.ndarray,
        cov_matrix: np.ndarray,
    ) -> np.ndarray:
        """
        Calculate implied equilibrium returns (reverse optimization).

        Uses the formula: Π = λ * Σ * w_mkt

        Args:
            market_weights: Market capitalization weights
            cov_matrix: Covariance matrix

        Returns:
            Implied equilibrium returns
        """
        return self.risk_aversion * np.dot(cov_matrix, market_weights)

    def optimize(
        self,
        market_weights: np.ndarray,
        cov_matrix: np.ndarray,
        views_matrix: Optional[np.ndarray] = None,
        views_returns: Optional[np.ndarray] = None,
        views_uncertainty: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Optimize portfolio using Black-Litterman model.

        Args:
            market_weights: Market cap weights (prior)
            cov_matrix: Covariance matrix
            views_matrix: P matrix (k x n) - picks out view portfolios
            views_returns: Q vector (k x 1) - expected returns for views
            views_uncertainty: Ω matrix (k x k) - uncertainty in views

        Returns:
            Dictionary with posterior returns and optimal weights
        """
        n_assets = len(market_weights)

        # Calculate prior (implied equilibrium returns)
        prior_returns = self.implied_returns(market_weights, cov_matrix)

        # If no views provided, return market weights
        if views_matrix is None or views_returns is None:
            posterior_returns = prior_returns
            posterior_cov = cov_matrix

        else:
            # Validate dimensions
            k_views = len(views_returns)

            if views_matrix.shape != (k_views, n_assets):
                raise ValueError(f"P matrix must be {k_views} x {n_assets}")

            # Default uncertainty: proportional to view variance
            if views_uncertainty is None:
                views_uncertainty = np.diag(
                    np.diag(views_matrix @ (self.tau * cov_matrix) @ views_matrix.T)
                )

            # Black-Litterman formula
            # Posterior expected returns:
            # E[R] = [(τΣ)^-1 + P^T Ω^-1 P]^-1 [(τΣ)^-1 Π + P^T Ω^-1 Q]

            tau_sigma_inv = inv(self.tau * cov_matrix)
            omega_inv = inv(views_uncertainty)

            # Posterior covariance
            posterior_cov_inv = tau_sigma_inv + views_matrix.T @ omega_inv @ views_matrix
            posterior_cov = inv(posterior_cov_inv)

            # Posterior expected returns
            posterior_returns = posterior_cov @ (
                tau_sigma_inv @ prior_returns + views_matrix.T @ omega_inv @ views_returns
            )

        # Calculate optimal weights using mean-variance optimization
        # w = (λΣ)^-1 * E[R]
        optimal_weights = inv(self.risk_aversion * cov_matrix) @ posterior_returns

        # Normalize to sum to 1
        optimal_weights = optimal_weights / optimal_weights.sum()

        # Calculate portfolio statistics
        portfolio_return = float(np.dot(optimal_weights, posterior_returns))
        portfolio_variance = float(np.dot(optimal_weights, np.dot(cov_matrix, optimal_weights)))
        portfolio_volatility = float(np.sqrt(portfolio_variance))
        sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_volatility

        return {
            'weights': optimal_weights,
            'posterior_returns': posterior_returns,
            'posterior_cov': posterior_cov,
            'prior_returns': prior_returns,
            'expected_return': portfolio_return,
            'volatility': portfolio_volatility,
            'sharpe_ratio': sharpe_ratio,
        }

    def create_view(
        self,
        view_type: str,
        asset_indices: List[int],
        expected_return: float,
        n_assets: int,
    ) -> Tuple[np.ndarray, float]:
        """
        Create a view for the Black-Litterman model.

        Args:
            view_type: Type of view ('absolute', 'relative')
            asset_indices: Indices of assets in the view
            expected_return: Expected return for the view
            n_assets: Total number of assets

        Returns:
            Tuple of (view_vector, expected_return)
        """
        view_vector = np.zeros(n_assets)

        if view_type == "absolute":
            # Single asset absolute view
            # E.g., "Asset i will return 10%"
            if len(asset_indices) != 1:
                raise ValueError("Absolute view requires exactly one asset")

            view_vector[asset_indices[0]] = 1.0

        elif view_type == "relative":
            # Relative view between two assets
            # E.g., "Asset i will outperform asset j by 5%"
            if len(asset_indices) != 2:
                raise ValueError("Relative view requires exactly two assets")

            view_vector[asset_indices[0]] = 1.0
            view_vector[asset_indices[1]] = -1.0

        else:
            raise ValueError(f"Unknown view type: {view_type}")

        return view_vector, expected_return

    def add_views(
        self,
        views: List[Dict],
        n_assets: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create P and Q matrices from a list of views.

        Args:
            views: List of view dictionaries with keys:
                - 'type': 'absolute' or 'relative'
                - 'assets': List of asset indices
                - 'return': Expected return
            n_assets: Total number of assets

        Returns:
            Tuple of (P_matrix, Q_vector)
        """
        k_views = len(views)

        P_matrix = np.zeros((k_views, n_assets))
        Q_vector = np.zeros(k_views)

        for i, view in enumerate(views):
            view_vector, expected_return = self.create_view(
                view_type=view['type'],
                asset_indices=view['assets'],
                expected_return=view['return'],
                n_assets=n_assets,
            )

            P_matrix[i] = view_vector
            Q_vector[i] = expected_return

        return P_matrix, Q_vector

    def optimize_with_views(
        self,
        market_weights: np.ndarray,
        cov_matrix: np.ndarray,
        views: List[Dict],
        view_confidence: float = 1.0,
    ) -> Dict:
        """
        Convenience method to optimize with views specified as dictionaries.

        Args:
            market_weights: Market cap weights
            cov_matrix: Covariance matrix
            views: List of view dictionaries
            view_confidence: Confidence in views (0-1, higher = more confident)

        Returns:
            Optimization results
        """
        n_assets = len(market_weights)

        # Create P and Q matrices
        P_matrix, Q_vector = self.add_views(views, n_assets)

        # Create uncertainty matrix (lower values = higher confidence)
        # Ω = (1/confidence) * diag(P * τΣ * P^T)
        base_uncertainty = np.diag(
            np.diag(P_matrix @ (self.tau * cov_matrix) @ P_matrix.T)
        )

        views_uncertainty = base_uncertainty / view_confidence

        # Optimize
        return self.optimize(
            market_weights=market_weights,
            cov_matrix=cov_matrix,
            views_matrix=P_matrix,
            views_returns=Q_vector,
            views_uncertainty=views_uncertainty,
        )
