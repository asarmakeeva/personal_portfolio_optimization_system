"""
Mean-Variance Optimization (Markowitz Portfolio Theory)
"""

import numpy as np
import cvxpy as cp
from typing import Optional, List, Dict
from portfolio_optimizer.core.portfolio import Portfolio
from portfolio_optimizer.core.constraints import Constraint


class MeanVarianceOptimizer:
    """
    Implements Markowitz Mean-Variance Optimization.

    Minimizes portfolio variance for a given target return, or maximizes
    Sharpe ratio, or minimizes variance without return constraint.
    """

    def __init__(self, risk_free_rate: float = 0.02):
        """
        Initialize optimizer.

        Args:
            risk_free_rate: Annual risk-free rate for Sharpe ratio calculations
        """
        self.risk_free_rate = risk_free_rate

    def optimize(
        self,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        target_return: Optional[float] = None,
        constraints: Optional[List[Constraint]] = None,
        objective: str = "min_volatility",
    ) -> Dict:
        """
        Optimize portfolio weights.

        Args:
            expected_returns: Expected returns for each asset
            cov_matrix: Covariance matrix
            target_return: Target portfolio return (for min_volatility)
            constraints: List of constraints
            objective: Optimization objective:
                - 'min_volatility': Minimize volatility (optionally with target return)
                - 'max_sharpe': Maximize Sharpe ratio
                - 'max_return': Maximize return for given risk

        Returns:
            Dictionary with optimal weights and portfolio statistics
        """
        n_assets = len(expected_returns)

        # Create optimization variable
        w = cp.Variable(n_assets)

        # Build constraints list
        cvxpy_constraints = []

        # Weights must sum to 1
        cvxpy_constraints.append(cp.sum(w) == 1)

        # Long-only constraint (no short selling)
        cvxpy_constraints.append(w >= 0)

        # Add custom constraints
        if constraints:
            for constraint in constraints:
                custom_constraints = constraint.to_cvxpy_constraint(w, cov_matrix=cov_matrix)
                if custom_constraints:
                    cvxpy_constraints.extend(custom_constraints)

        # Define objective based on type
        if objective == "min_volatility":
            # Minimize portfolio variance
            portfolio_variance = cp.quad_form(w, cov_matrix)
            objective_func = cp.Minimize(portfolio_variance)

            # Add target return constraint if specified
            if target_return is not None:
                cvxpy_constraints.append(w @ expected_returns >= target_return)

        elif objective == "max_sharpe":
            # Maximize Sharpe ratio
            # This is a bit tricky - we use a reformulation
            # Maximize (w^T μ - rf) / sqrt(w^T Σ w)
            #
            # We reformulate as:
            # Minimize sqrt(w^T Σ w) subject to w^T μ - rf = 1
            # Then scale the result

            # For numerical stability, we use the reciprocal formulation
            portfolio_return = w @ expected_returns
            portfolio_variance = cp.quad_form(w, cov_matrix)

            # We maximize (return - rf) / volatility
            # Equivalent to minimizing volatility / (return - rf)
            # With constraint that (return - rf) = kappa (some constant)

            kappa = cp.Variable()
            cvxpy_constraints.append(w @ expected_returns - self.risk_free_rate == kappa)
            cvxpy_constraints.append(kappa >= 0.001)  # Ensure positive excess return

            objective_func = cp.Minimize(portfolio_variance / kappa)

        elif objective == "max_return":
            # Maximize return for given risk
            portfolio_return = w @ expected_returns
            objective_func = cp.Maximize(portfolio_return)

            # Add risk constraint if specified
            if target_return is not None:  # Reusing target_return as target_risk
                portfolio_variance = cp.quad_form(w, cov_matrix)
                cvxpy_constraints.append(portfolio_variance <= target_return ** 2)

        else:
            raise ValueError(f"Unknown objective: {objective}")

        # Solve the problem
        problem = cp.Problem(objective_func, cvxpy_constraints)

        try:
            problem.solve(solver=cp.OSQP, verbose=False)

            if problem.status not in ["optimal", "optimal_inaccurate"]:
                raise RuntimeError(f"Optimization failed with status: {problem.status}")

        except Exception as e:
            # Try alternative solver
            try:
                problem.solve(solver=cp.SCS, verbose=False)

                if problem.status not in ["optimal", "optimal_inaccurate"]:
                    raise RuntimeError(f"Optimization failed: {str(e)}")

            except Exception as e2:
                raise RuntimeError(f"All solvers failed: {str(e)}, {str(e2)}")

        # Extract optimal weights
        optimal_weights = w.value

        # Handle numerical issues
        optimal_weights = np.maximum(optimal_weights, 0)  # Ensure non-negative
        optimal_weights = optimal_weights / optimal_weights.sum()  # Normalize

        # Calculate portfolio statistics
        portfolio_return = float(np.dot(optimal_weights, expected_returns))
        portfolio_variance = float(np.dot(optimal_weights, np.dot(cov_matrix, optimal_weights)))
        portfolio_volatility = float(np.sqrt(portfolio_variance))
        sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_volatility

        return {
            'weights': optimal_weights,
            'expected_return': portfolio_return,
            'volatility': portfolio_volatility,
            'sharpe_ratio': sharpe_ratio,
            'objective_value': problem.value,
        }

    def optimize_portfolio(
        self,
        portfolio: Portfolio,
        target_return: Optional[float] = None,
        constraints: Optional[List[Constraint]] = None,
        objective: str = "max_sharpe",
    ) -> Dict:
        """
        Optimize weights for a Portfolio object.

        Args:
            portfolio: Portfolio object with historical data
            target_return: Target return (if applicable)
            constraints: List of constraints
            objective: Optimization objective

        Returns:
            Dictionary with optimal weights and statistics
        """
        # Get expected returns and covariance matrix
        expected_returns = np.array([
            asset.expected_return() for asset in portfolio.assets.values()
        ])

        cov_matrix = portfolio.get_covariance_matrix()

        # Optimize
        result = self.optimize(
            expected_returns=expected_returns,
            cov_matrix=cov_matrix,
            target_return=target_return,
            constraints=constraints,
            objective=objective,
        )

        # Update portfolio weights
        portfolio.update_weights(result['weights'])

        return result

    def minimum_variance_portfolio(
        self,
        cov_matrix: np.ndarray,
        constraints: Optional[List[Constraint]] = None,
    ) -> np.ndarray:
        """
        Calculate global minimum variance portfolio.

        Args:
            cov_matrix: Covariance matrix
            constraints: Optional constraints

        Returns:
            Optimal weights
        """
        n_assets = cov_matrix.shape[0]

        # Use dummy returns (all zeros) since we only care about variance
        dummy_returns = np.zeros(n_assets)

        result = self.optimize(
            expected_returns=dummy_returns,
            cov_matrix=cov_matrix,
            constraints=constraints,
            objective="min_volatility",
        )

        return result['weights']

    def tangency_portfolio(
        self,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        constraints: Optional[List[Constraint]] = None,
    ) -> np.ndarray:
        """
        Calculate tangency portfolio (maximum Sharpe ratio).

        Args:
            expected_returns: Expected returns
            cov_matrix: Covariance matrix
            constraints: Optional constraints

        Returns:
            Optimal weights
        """
        result = self.optimize(
            expected_returns=expected_returns,
            cov_matrix=cov_matrix,
            constraints=constraints,
            objective="max_sharpe",
        )

        return result['weights']
