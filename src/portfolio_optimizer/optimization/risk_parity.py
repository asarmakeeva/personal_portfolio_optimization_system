"""
Risk Parity Portfolio Optimization

Allocates capital such that each asset contributes equally to total portfolio risk.
"""

import numpy as np
from scipy.optimize import minimize
from typing import Optional, Dict


class RiskParityOptimizer:
    """
    Implements Risk Parity (Equal Risk Contribution) optimization.

    Risk Parity portfolios allocate weights such that each asset contributes
    equally to the total portfolio risk.

    Risk Contribution: RC_i = w_i * (Σw)_i / sqrt(w^T Σ w)

    The optimization finds weights where all RC_i are equal.
    """

    def __init__(self, risk_budgets: Optional[np.ndarray] = None):
        """
        Initialize Risk Parity optimizer.

        Args:
            risk_budgets: Target risk contribution for each asset (must sum to 1)
                         If None, uses equal risk contribution.
        """
        self.risk_budgets = risk_budgets

    def risk_contribution(
        self,
        weights: np.ndarray,
        cov_matrix: np.ndarray,
    ) -> np.ndarray:
        """
        Calculate risk contribution of each asset.

        RC_i = w_i * (Σw)_i / sqrt(w^T Σ w)

        Args:
            weights: Portfolio weights
            cov_matrix: Covariance matrix

        Returns:
            Risk contribution for each asset
        """
        portfolio_variance = np.dot(weights, np.dot(cov_matrix, weights))
        portfolio_vol = np.sqrt(portfolio_variance)

        if portfolio_vol < 1e-10:
            return np.zeros_like(weights)

        # Marginal contribution to risk
        marginal_contrib = np.dot(cov_matrix, weights) / portfolio_vol

        # Total contribution to risk
        risk_contrib = weights * marginal_contrib

        return risk_contrib

    def risk_contribution_pct(
        self,
        weights: np.ndarray,
        cov_matrix: np.ndarray,
    ) -> np.ndarray:
        """
        Calculate risk contribution as percentage of total risk.

        Args:
            weights: Portfolio weights
            cov_matrix: Covariance matrix

        Returns:
            Risk contribution percentages (sum to 1)
        """
        risk_contrib = self.risk_contribution(weights, cov_matrix)
        total_risk = risk_contrib.sum()

        if total_risk < 1e-10:
            return np.ones_like(weights) / len(weights)

        return risk_contrib / total_risk

    def _objective_function(
        self,
        weights: np.ndarray,
        cov_matrix: np.ndarray,
        risk_budgets: np.ndarray,
    ) -> float:
        """
        Objective function for risk parity optimization.

        Minimizes the sum of squared differences between actual and target
        risk contributions.

        Args:
            weights: Portfolio weights
            cov_matrix: Covariance matrix
            risk_budgets: Target risk contributions

        Returns:
            Objective value
        """
        # Get actual risk contributions (as percentages)
        risk_contrib = self.risk_contribution_pct(weights, cov_matrix)

        # Calculate squared difference from target
        diff = risk_contrib - risk_budgets

        return np.sum(diff ** 2)

    def optimize(
        self,
        cov_matrix: np.ndarray,
        risk_budgets: Optional[np.ndarray] = None,
        initial_weights: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Optimize portfolio for risk parity.

        Args:
            cov_matrix: Covariance matrix
            risk_budgets: Target risk contributions (must sum to 1)
            initial_weights: Initial guess for weights

        Returns:
            Dictionary with optimal weights and statistics
        """
        n_assets = cov_matrix.shape[0]

        # Use equal risk budgets if not provided
        if risk_budgets is None:
            if self.risk_budgets is None:
                risk_budgets = np.ones(n_assets) / n_assets
            else:
                risk_budgets = self.risk_budgets

        # Validate risk budgets
        if len(risk_budgets) != n_assets:
            raise ValueError("Risk budgets length must match number of assets")

        if not np.isclose(risk_budgets.sum(), 1.0):
            raise ValueError("Risk budgets must sum to 1")

        # Initial guess (equal weights if not provided)
        if initial_weights is None:
            initial_weights = np.ones(n_assets) / n_assets

        # Constraints
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},  # Weights sum to 1
        ]

        # Bounds (long-only)
        bounds = tuple((0, 1) for _ in range(n_assets))

        # Optimize
        result = minimize(
            fun=self._objective_function,
            x0=initial_weights,
            args=(cov_matrix, risk_budgets),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-9},
        )

        if not result.success:
            print(f"Warning: Optimization did not converge: {result.message}")

        optimal_weights = result.x

        # Ensure weights are non-negative and sum to 1
        optimal_weights = np.maximum(optimal_weights, 0)
        optimal_weights = optimal_weights / optimal_weights.sum()

        # Calculate portfolio statistics
        portfolio_variance = float(np.dot(optimal_weights, np.dot(cov_matrix, optimal_weights)))
        portfolio_volatility = float(np.sqrt(portfolio_variance))

        # Get actual risk contributions
        risk_contrib = self.risk_contribution_pct(optimal_weights, cov_matrix)

        return {
            'weights': optimal_weights,
            'volatility': portfolio_volatility,
            'risk_contributions': risk_contrib,
            'target_risk_budgets': risk_budgets,
            'objective_value': result.fun,
            'success': result.success,
        }

    def naive_risk_parity(
        self,
        cov_matrix: np.ndarray,
    ) -> np.ndarray:
        """
        Calculate naive risk parity weights (inverse volatility weighting).

        This is a simple approximation that allocates inversely proportional
        to asset volatility.

        Args:
            cov_matrix: Covariance matrix

        Returns:
            Naive risk parity weights
        """
        # Extract volatilities (square root of diagonal)
        volatilities = np.sqrt(np.diag(cov_matrix))

        # Inverse volatility weights
        inv_vol = 1.0 / volatilities

        # Normalize
        weights = inv_vol / inv_vol.sum()

        return weights

    def equal_risk_contribution(
        self,
        cov_matrix: np.ndarray,
    ) -> Dict:
        """
        Calculate equal risk contribution portfolio.

        Convenience method for the most common risk parity case.

        Args:
            cov_matrix: Covariance matrix

        Returns:
            Optimization results
        """
        n_assets = cov_matrix.shape[0]
        equal_budgets = np.ones(n_assets) / n_assets

        return self.optimize(cov_matrix, risk_budgets=equal_budgets)

    def maximum_diversification(
        self,
        cov_matrix: np.ndarray,
    ) -> Dict:
        """
        Calculate maximum diversification portfolio.

        Maximizes the diversification ratio:
        DR = (sum of weighted volatilities) / (portfolio volatility)

        Args:
            cov_matrix: Covariance matrix

        Returns:
            Optimization results with diversification metrics
        """
        n_assets = cov_matrix.shape[0]
        volatilities = np.sqrt(np.diag(cov_matrix))

        def neg_diversification_ratio(weights):
            """Negative diversification ratio (for minimization)."""
            weighted_vol_sum = np.dot(weights, volatilities)
            portfolio_vol = np.sqrt(np.dot(weights, np.dot(cov_matrix, weights)))

            if portfolio_vol < 1e-10:
                return 1e10

            return -weighted_vol_sum / portfolio_vol

        # Initial guess
        initial_weights = np.ones(n_assets) / n_assets

        # Constraints
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
        ]

        # Bounds
        bounds = tuple((0, 1) for _ in range(n_assets))

        # Optimize
        result = minimize(
            fun=neg_diversification_ratio,
            x0=initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000},
        )

        optimal_weights = result.x
        optimal_weights = np.maximum(optimal_weights, 0)
        optimal_weights = optimal_weights / optimal_weights.sum()

        # Calculate statistics
        weighted_vol_sum = np.dot(optimal_weights, volatilities)
        portfolio_vol = np.sqrt(np.dot(optimal_weights, np.dot(cov_matrix, optimal_weights)))
        diversification_ratio = weighted_vol_sum / portfolio_vol

        return {
            'weights': optimal_weights,
            'volatility': float(portfolio_vol),
            'diversification_ratio': float(diversification_ratio),
            'success': result.success,
        }
