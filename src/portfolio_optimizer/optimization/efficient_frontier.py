"""
Efficient Frontier calculation and visualization.
"""

import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Tuple
from portfolio_optimizer.optimization.mean_variance import MeanVarianceOptimizer
from portfolio_optimizer.core.constraints import Constraint


class EfficientFrontier:
    """
    Calculates and visualizes the efficient frontier.

    The efficient frontier represents the set of optimal portfolios that offer
    the highest expected return for a defined level of risk.
    """

    def __init__(
        self,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        risk_free_rate: float = 0.02,
    ):
        """
        Initialize efficient frontier calculator.

        Args:
            expected_returns: Expected returns for each asset
            cov_matrix: Covariance matrix
            risk_free_rate: Risk-free rate for Sharpe ratio calculations
        """
        self.expected_returns = expected_returns
        self.cov_matrix = cov_matrix
        self.risk_free_rate = risk_free_rate
        self.n_assets = len(expected_returns)

        self.optimizer = MeanVarianceOptimizer(risk_free_rate=risk_free_rate)

    def calculate_frontier(
        self,
        n_points: int = 100,
        constraints: Optional[List[Constraint]] = None,
    ) -> pd.DataFrame:
        """
        Calculate efficient frontier points.

        Args:
            n_points: Number of points to calculate
            constraints: Optional constraints

        Returns:
            DataFrame with returns, volatilities, Sharpe ratios, and weights
        """
        # Find the range of returns to explore
        min_return = self.expected_returns.min()
        max_return = self.expected_returns.max()

        # Calculate minimum variance portfolio
        min_var_result = self.optimizer.optimize(
            expected_returns=self.expected_returns,
            cov_matrix=self.cov_matrix,
            constraints=constraints,
            objective="min_volatility",
        )

        min_var_return = min_var_result['expected_return']

        # Adjust range if min variance return is higher than min asset return
        if min_var_return > min_return:
            min_return = min_var_return

        # Generate target returns
        target_returns = np.linspace(min_return, max_return, n_points)

        # Calculate optimal portfolio for each target return
        frontier_points = []

        for target_return in target_returns:
            try:
                result = self.optimizer.optimize(
                    expected_returns=self.expected_returns,
                    cov_matrix=self.cov_matrix,
                    target_return=target_return,
                    constraints=constraints,
                    objective="min_volatility",
                )

                frontier_points.append({
                    'return': result['expected_return'],
                    'volatility': result['volatility'],
                    'sharpe_ratio': result['sharpe_ratio'],
                    'weights': result['weights'],
                })

            except Exception as e:
                # Skip points that fail to optimize
                continue

        if not frontier_points:
            raise RuntimeError("Failed to calculate any frontier points")

        return pd.DataFrame(frontier_points)

    def get_key_portfolios(
        self,
        constraints: Optional[List[Constraint]] = None,
    ) -> Dict[str, Dict]:
        """
        Calculate key portfolios on the efficient frontier.

        Returns:
            Dictionary with min variance, max Sharpe, and max return portfolios
        """
        key_portfolios = {}

        # 1. Minimum Variance Portfolio
        min_var_result = self.optimizer.optimize(
            expected_returns=self.expected_returns,
            cov_matrix=self.cov_matrix,
            constraints=constraints,
            objective="min_volatility",
        )

        key_portfolios['min_variance'] = min_var_result

        # 2. Maximum Sharpe Ratio Portfolio (Tangency Portfolio)
        max_sharpe_result = self.optimizer.optimize(
            expected_returns=self.expected_returns,
            cov_matrix=self.cov_matrix,
            constraints=constraints,
            objective="max_sharpe",
        )

        key_portfolios['max_sharpe'] = max_sharpe_result

        # 3. Maximum Return Portfolio
        # This is typically the single asset with highest return (with constraints)
        try:
            max_return_result = self.optimizer.optimize(
                expected_returns=self.expected_returns,
                cov_matrix=self.cov_matrix,
                constraints=constraints,
                objective="max_return",
            )

            key_portfolios['max_return'] = max_return_result

        except:
            # If max return optimization fails, use the asset with max return
            max_idx = np.argmax(self.expected_returns)
            weights = np.zeros(self.n_assets)
            weights[max_idx] = 1.0

            key_portfolios['max_return'] = {
                'weights': weights,
                'expected_return': float(self.expected_returns[max_idx]),
                'volatility': float(np.sqrt(self.cov_matrix[max_idx, max_idx])),
                'sharpe_ratio': (self.expected_returns[max_idx] - self.risk_free_rate) /
                               np.sqrt(self.cov_matrix[max_idx, max_idx]),
            }

        return key_portfolios

    def calculate_capital_market_line(
        self,
        n_points: int = 100,
    ) -> pd.DataFrame:
        """
        Calculate the Capital Market Line (CML).

        CML represents portfolios that combine the risk-free asset with
        the tangency portfolio.

        Args:
            n_points: Number of points to calculate

        Returns:
            DataFrame with CML points
        """
        # Get tangency portfolio (max Sharpe)
        tangency = self.optimizer.optimize(
            expected_returns=self.expected_returns,
            cov_matrix=self.cov_matrix,
            objective="max_sharpe",
        )

        tangency_return = tangency['expected_return']
        tangency_vol = tangency['volatility']

        # Generate volatility range from 0 to 2x tangency volatility
        volatilities = np.linspace(0, tangency_vol * 2, n_points)

        # Calculate returns on CML
        # CML: E[R] = Rf + (E[Rm] - Rf) / σm * σp
        sharpe_ratio = (tangency_return - self.risk_free_rate) / tangency_vol
        returns = self.risk_free_rate + sharpe_ratio * volatilities

        return pd.DataFrame({
            'volatility': volatilities,
            'return': returns,
            'sharpe_ratio': sharpe_ratio,
        })

    def portfolio_performance(
        self,
        weights: np.ndarray,
    ) -> Dict[str, float]:
        """
        Calculate performance metrics for a given portfolio.

        Args:
            weights: Portfolio weights

        Returns:
            Dictionary with performance metrics
        """
        portfolio_return = float(np.dot(weights, self.expected_returns))
        portfolio_variance = float(np.dot(weights, np.dot(self.cov_matrix, weights)))
        portfolio_vol = float(np.sqrt(portfolio_variance))
        sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_vol

        return {
            'expected_return': portfolio_return,
            'volatility': portfolio_vol,
            'sharpe_ratio': sharpe_ratio,
        }

    def random_portfolios(
        self,
        n_portfolios: int = 10000,
    ) -> pd.DataFrame:
        """
        Generate random portfolios for comparison with efficient frontier.

        Args:
            n_portfolios: Number of random portfolios to generate

        Returns:
            DataFrame with random portfolio statistics
        """
        results = []

        for _ in range(n_portfolios):
            # Generate random weights
            weights = np.random.random(self.n_assets)
            weights = weights / weights.sum()

            # Calculate performance
            perf = self.portfolio_performance(weights)
            perf['weights'] = weights

            results.append(perf)

        return pd.DataFrame(results)

    def find_portfolio_for_risk(
        self,
        target_volatility: float,
        constraints: Optional[List[Constraint]] = None,
    ) -> Dict:
        """
        Find optimal portfolio for a target level of risk.

        Args:
            target_volatility: Target portfolio volatility
            constraints: Optional constraints

        Returns:
            Optimal portfolio for the risk level
        """
        # We maximize return subject to volatility constraint
        result = self.optimizer.optimize(
            expected_returns=self.expected_returns,
            cov_matrix=self.cov_matrix,
            target_return=target_volatility,  # Reusing as volatility target
            constraints=constraints,
            objective="max_return",
        )

        return result

    def calculate_asset_contributions(
        self,
        weights: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Calculate each asset's contribution to portfolio return and risk.

        Args:
            weights: Portfolio weights

        Returns:
            Dictionary with return and risk contributions
        """
        # Return contribution
        return_contrib = weights * self.expected_returns

        # Risk contribution
        portfolio_variance = np.dot(weights, np.dot(self.cov_matrix, weights))
        portfolio_vol = np.sqrt(portfolio_variance)

        if portfolio_vol > 1e-10:
            marginal_contrib = np.dot(self.cov_matrix, weights) / portfolio_vol
            risk_contrib = weights * marginal_contrib
        else:
            risk_contrib = np.zeros_like(weights)

        return {
            'return_contribution': return_contrib,
            'risk_contribution': risk_contrib,
            'return_contribution_pct': return_contrib / return_contrib.sum(),
            'risk_contribution_pct': risk_contrib / risk_contrib.sum() if risk_contrib.sum() > 0 else risk_contrib,
        }
