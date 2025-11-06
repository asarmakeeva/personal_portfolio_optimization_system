"""
Main Optimizer class that provides a unified interface to all optimization methods.
"""

from typing import Optional, List, Dict, Union
import numpy as np

from portfolio_optimizer.core.portfolio import Portfolio
from portfolio_optimizer.core.constraints import Constraint
from portfolio_optimizer.optimization.mean_variance import MeanVarianceOptimizer
from portfolio_optimizer.optimization.black_litterman import BlackLittermanOptimizer
from portfolio_optimizer.optimization.risk_parity import RiskParityOptimizer
from portfolio_optimizer.optimization.efficient_frontier import EfficientFrontier


class Optimizer:
    """
    Unified interface for portfolio optimization.

    Provides access to multiple optimization methods:
    - Mean-Variance (Markowitz)
    - Black-Litterman
    - Risk Parity
    - Maximum Diversification
    """

    SUPPORTED_METHODS = [
        'mean-variance',
        'black-litterman',
        'risk-parity',
        'max-sharpe',
        'min-volatility',
        'max-diversification',
    ]

    def __init__(
        self,
        method: str = 'mean-variance',
        risk_free_rate: float = 0.02,
        **kwargs
    ):
        """
        Initialize optimizer.

        Args:
            method: Optimization method
            risk_free_rate: Annual risk-free rate
            **kwargs: Additional parameters for specific optimizers
        """
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(f"Unsupported method: {method}. Choose from {self.SUPPORTED_METHODS}")

        self.method = method
        self.risk_free_rate = risk_free_rate
        self.kwargs = kwargs

        # Initialize optimizers
        self.mv_optimizer = MeanVarianceOptimizer(risk_free_rate=risk_free_rate)
        self.bl_optimizer = BlackLittermanOptimizer(
            risk_free_rate=risk_free_rate,
            **{k: v for k, v in kwargs.items() if k in ['risk_aversion', 'tau']}
        )
        self.rp_optimizer = RiskParityOptimizer(
            risk_budgets=kwargs.get('risk_budgets')
        )

    def optimize(
        self,
        portfolio: Portfolio,
        target_return: Optional[float] = None,
        constraints: Optional[List[Constraint]] = None,
        **method_kwargs
    ) -> Dict:
        """
        Optimize portfolio using the specified method.

        Args:
            portfolio: Portfolio object with historical data
            target_return: Target return (if applicable)
            constraints: List of constraints
            **method_kwargs: Method-specific keyword arguments

        Returns:
            Dictionary with optimal weights and statistics
        """
        # Get expected returns and covariance matrix
        expected_returns = np.array([
            asset.expected_return() for asset in portfolio.assets.values()
        ])

        cov_matrix = portfolio.get_covariance_matrix()

        # Route to appropriate optimizer
        if self.method == 'mean-variance':
            result = self.mv_optimizer.optimize(
                expected_returns=expected_returns,
                cov_matrix=cov_matrix,
                target_return=target_return,
                constraints=constraints,
                objective=method_kwargs.get('objective', 'max_sharpe'),
            )

        elif self.method == 'max-sharpe':
            result = self.mv_optimizer.optimize(
                expected_returns=expected_returns,
                cov_matrix=cov_matrix,
                constraints=constraints,
                objective='max_sharpe',
            )

        elif self.method == 'min-volatility':
            result = self.mv_optimizer.optimize(
                expected_returns=expected_returns,
                cov_matrix=cov_matrix,
                target_return=target_return,
                constraints=constraints,
                objective='min_volatility',
            )

        elif self.method == 'black-litterman':
            market_weights = method_kwargs.get('market_weights', portfolio.get_weights())
            views = method_kwargs.get('views')

            if views is not None:
                result = self.bl_optimizer.optimize_with_views(
                    market_weights=market_weights,
                    cov_matrix=cov_matrix,
                    views=views,
                    view_confidence=method_kwargs.get('view_confidence', 1.0),
                )
            else:
                result = self.bl_optimizer.optimize(
                    market_weights=market_weights,
                    cov_matrix=cov_matrix,
                )

        elif self.method == 'risk-parity':
            risk_budgets = method_kwargs.get('risk_budgets')
            result = self.rp_optimizer.optimize(
                cov_matrix=cov_matrix,
                risk_budgets=risk_budgets,
            )

        elif self.method == 'max-diversification':
            result = self.rp_optimizer.maximum_diversification(
                cov_matrix=cov_matrix,
            )

        else:
            raise ValueError(f"Unsupported method: {self.method}")

        # Update portfolio weights
        portfolio.update_weights(result['weights'])

        # Add method information to result
        result['method'] = self.method
        result['tickers'] = portfolio.get_tickers()

        return result

    def efficient_frontier(
        self,
        portfolio: Portfolio,
        n_points: int = 100,
        constraints: Optional[List[Constraint]] = None,
    ):
        """
        Calculate efficient frontier for the portfolio.

        Args:
            portfolio: Portfolio object
            n_points: Number of frontier points
            constraints: Optional constraints

        Returns:
            EfficientFrontier object
        """
        expected_returns = np.array([
            asset.expected_return() for asset in portfolio.assets.values()
        ])

        cov_matrix = portfolio.get_covariance_matrix()

        ef = EfficientFrontier(
            expected_returns=expected_returns,
            cov_matrix=cov_matrix,
            risk_free_rate=self.risk_free_rate,
        )

        return ef

    @staticmethod
    def compare_methods(
        portfolio: Portfolio,
        methods: Optional[List[str]] = None,
        constraints: Optional[List[Constraint]] = None,
    ) -> Dict[str, Dict]:
        """
        Compare multiple optimization methods side-by-side.

        Args:
            portfolio: Portfolio object
            methods: List of methods to compare (None = all methods)
            constraints: Optional constraints

        Returns:
            Dictionary mapping method names to results
        """
        if methods is None:
            methods = ['mean-variance', 'risk-parity', 'max-sharpe', 'min-volatility']

        results = {}

        for method in methods:
            try:
                # Create a copy of portfolio to avoid modifying original
                from copy import deepcopy
                port_copy = deepcopy(portfolio)

                optimizer = Optimizer(method=method)
                result = optimizer.optimize(port_copy, constraints=constraints)

                results[method] = result

            except Exception as e:
                print(f"Warning: {method} optimization failed: {str(e)}")
                results[method] = {'error': str(e)}

        return results

    def get_optimal_portfolio(
        self,
        tickers: List[str],
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        constraints: Optional[List[Constraint]] = None,
    ) -> Dict:
        """
        Optimize portfolio from expected returns and covariance directly.

        Args:
            tickers: List of ticker symbols
            expected_returns: Expected returns array
            cov_matrix: Covariance matrix
            constraints: Optional constraints

        Returns:
            Optimization results
        """
        if self.method in ['mean-variance', 'max-sharpe', 'min-volatility']:
            objective = 'max_sharpe' if self.method == 'max-sharpe' else 'min_volatility'

            result = self.mv_optimizer.optimize(
                expected_returns=expected_returns,
                cov_matrix=cov_matrix,
                constraints=constraints,
                objective=objective,
            )

        elif self.method == 'risk-parity':
            result = self.rp_optimizer.optimize(cov_matrix=cov_matrix)

        elif self.method == 'max-diversification':
            result = self.rp_optimizer.maximum_diversification(cov_matrix=cov_matrix)

        else:
            raise ValueError(f"Method {self.method} requires a Portfolio object")

        result['tickers'] = tickers
        result['method'] = self.method

        return result
