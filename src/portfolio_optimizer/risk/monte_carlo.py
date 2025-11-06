"""
Monte Carlo simulation for portfolio projections and risk analysis.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Tuple
from scipy import stats


class MonteCarloSimulator:
    """
    Monte Carlo simulation engine for portfolio analysis.
    """

    def __init__(
        self,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        weights: np.ndarray,
        initial_value: float = 100000.0,
    ):
        """
        Initialize Monte Carlo simulator.

        Args:
            expected_returns: Expected returns for each asset (annualized)
            cov_matrix: Covariance matrix (annualized)
            weights: Portfolio weights
            initial_value: Initial portfolio value
        """
        self.expected_returns = expected_returns
        self.cov_matrix = cov_matrix
        self.weights = weights
        self.initial_value = initial_value
        self.n_assets = len(weights)

    def simulate_paths(
        self,
        n_simulations: int = 10000,
        n_days: int = 252,
        method: str = "geometric",
    ) -> np.ndarray:
        """
        Simulate portfolio value paths.

        Args:
            n_simulations: Number of simulation paths
            n_days: Number of days to simulate
            method: Simulation method ('geometric', 'arithmetic')

        Returns:
            Array of shape (n_simulations, n_days+1) with portfolio values
        """
        # Convert annual parameters to daily
        daily_returns = self.expected_returns / 252
        daily_cov = self.cov_matrix / 252

        # Generate random returns for each asset
        # Shape: (n_simulations, n_days, n_assets)
        asset_returns = np.random.multivariate_normal(
            mean=daily_returns,
            cov=daily_cov,
            size=(n_simulations, n_days)
        )

        # Calculate portfolio returns
        # Shape: (n_simulations, n_days)
        portfolio_returns = np.dot(asset_returns, self.weights)

        if method == "geometric":
            # Geometric returns (compound)
            portfolio_values = np.zeros((n_simulations, n_days + 1))
            portfolio_values[:, 0] = self.initial_value

            for day in range(n_days):
                portfolio_values[:, day + 1] = portfolio_values[:, day] * (1 + portfolio_returns[:, day])

        elif method == "arithmetic":
            # Arithmetic returns (simple)
            cumulative_returns = np.cumsum(portfolio_returns, axis=1)
            portfolio_values = self.initial_value * (1 + cumulative_returns)

            # Add initial value column
            portfolio_values = np.column_stack([
                np.full(n_simulations, self.initial_value),
                portfolio_values
            ])

        else:
            raise ValueError(f"Unknown method: {method}")

        return portfolio_values

    def analyze_simulations(
        self,
        paths: np.ndarray,
        confidence_levels: Optional[list] = None,
    ) -> Dict:
        """
        Analyze simulation results.

        Args:
            paths: Simulation paths from simulate_paths()
            confidence_levels: Confidence levels for percentiles

        Returns:
            Dictionary with statistics
        """
        if confidence_levels is None:
            confidence_levels = [0.05, 0.25, 0.50, 0.75, 0.95]

        final_values = paths[:, -1]

        # Calculate percentiles
        percentiles = {
            f'percentile_{int(conf*100)}': np.percentile(final_values, conf * 100)
            for conf in confidence_levels
        }

        # Calculate returns
        returns = (final_values - self.initial_value) / self.initial_value

        return {
            'mean_final_value': float(final_values.mean()),
            'median_final_value': float(np.median(final_values)),
            'std_final_value': float(final_values.std()),
            'min_final_value': float(final_values.min()),
            'max_final_value': float(final_values.max()),
            'mean_return': float(returns.mean()),
            'median_return': float(np.median(returns)),
            'std_return': float(returns.std()),
            'probability_of_loss': float(np.mean(final_values < self.initial_value)),
            **percentiles,
        }

    def value_at_risk_simulation(
        self,
        n_simulations: int = 10000,
        time_horizon: int = 252,
        confidence: float = 0.95,
    ) -> float:
        """
        Calculate VaR using Monte Carlo simulation.

        Args:
            n_simulations: Number of simulations
            time_horizon: Time horizon in days
            confidence: Confidence level

        Returns:
            VaR as positive percentage
        """
        paths = self.simulate_paths(n_simulations, time_horizon)
        final_values = paths[:, -1]

        returns = (final_values - self.initial_value) / self.initial_value

        var = -np.percentile(returns, (1 - confidence) * 100)

        return float(var)

    def conditional_var_simulation(
        self,
        n_simulations: int = 10000,
        time_horizon: int = 252,
        confidence: float = 0.95,
    ) -> float:
        """
        Calculate CVaR using Monte Carlo simulation.

        Args:
            n_simulations: Number of simulations
            time_horizon: Time horizon in days
            confidence: Confidence level

        Returns:
            CVaR as positive percentage
        """
        paths = self.simulate_paths(n_simulations, time_horizon)
        final_values = paths[:, -1]

        returns = (final_values - self.initial_value) / self.initial_value

        var_threshold = -self.value_at_risk_simulation(n_simulations, time_horizon, confidence)

        cvar = -returns[returns <= var_threshold].mean()

        return float(cvar)

    def probability_of_target(
        self,
        target_value: float,
        n_simulations: int = 10000,
        n_days: int = 252,
    ) -> float:
        """
        Calculate probability of reaching a target value.

        Args:
            target_value: Target portfolio value
            n_simulations: Number of simulations
            n_days: Time horizon in days

        Returns:
            Probability (0 to 1)
        """
        paths = self.simulate_paths(n_simulations, n_days)
        final_values = paths[:, -1]

        probability = np.mean(final_values >= target_value)

        return float(probability)

    def expected_shortfall_distribution(
        self,
        n_simulations: int = 10000,
        n_days: int = 252,
        n_bins: int = 50,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate distribution of portfolio shortfalls.

        Args:
            n_simulations: Number of simulations
            n_days: Time horizon in days
            n_bins: Number of histogram bins

        Returns:
            Tuple of (bin_edges, frequencies)
        """
        paths = self.simulate_paths(n_simulations, n_days)
        final_values = paths[:, -1]

        # Calculate shortfalls (losses)
        shortfalls = self.initial_value - final_values
        shortfalls = shortfalls[shortfalls > 0]  # Only losses

        if len(shortfalls) == 0:
            return np.array([0, 0]), np.array([1])

        hist, bin_edges = np.histogram(shortfalls, bins=n_bins)

        return bin_edges, hist

    def simulate_with_contributions(
        self,
        n_simulations: int = 10000,
        n_days: int = 252,
        monthly_contribution: float = 0.0,
    ) -> np.ndarray:
        """
        Simulate portfolio with periodic contributions.

        Args:
            n_simulations: Number of simulations
            n_days: Time horizon in days
            monthly_contribution: Monthly contribution amount

        Returns:
            Simulation paths with contributions
        """
        # Convert to daily
        daily_returns = self.expected_returns / 252
        daily_cov = self.cov_matrix / 252

        # Determine contribution schedule (monthly = every 21 trading days)
        contribution_days = list(range(0, n_days, 21))

        # Generate random returns
        asset_returns = np.random.multivariate_normal(
            mean=daily_returns,
            cov=daily_cov,
            size=(n_simulations, n_days)
        )

        portfolio_returns = np.dot(asset_returns, self.weights)

        # Simulate with contributions
        portfolio_values = np.zeros((n_simulations, n_days + 1))
        portfolio_values[:, 0] = self.initial_value

        for day in range(n_days):
            # Apply returns
            portfolio_values[:, day + 1] = portfolio_values[:, day] * (1 + portfolio_returns[:, day])

            # Add contribution if scheduled
            if day in contribution_days:
                portfolio_values[:, day + 1] += monthly_contribution

        return portfolio_values

    def efficient_frontier_simulation(
        self,
        n_portfolios: int = 5000,
    ) -> pd.DataFrame:
        """
        Generate random portfolios for efficient frontier visualization.

        Args:
            n_portfolios: Number of random portfolios

        Returns:
            DataFrame with portfolio statistics
        """
        results = []

        for _ in range(n_portfolios):
            # Generate random weights
            weights = np.random.random(self.n_assets)
            weights = weights / weights.sum()

            # Calculate portfolio metrics
            portfolio_return = np.dot(weights, self.expected_returns)
            portfolio_vol = np.sqrt(np.dot(weights, np.dot(self.cov_matrix, weights)))
            sharpe_ratio = portfolio_return / portfolio_vol if portfolio_vol > 0 else 0

            results.append({
                'expected_return': portfolio_return,
                'volatility': portfolio_vol,
                'sharpe_ratio': sharpe_ratio,
                'weights': weights,
            })

        return pd.DataFrame(results)

    def simulate_drawdowns(
        self,
        n_simulations: int = 10000,
        n_days: int = 252,
    ) -> Dict:
        """
        Simulate and analyze drawdown distributions.

        Args:
            n_simulations: Number of simulations
            n_days: Time horizon in days

        Returns:
            Dictionary with drawdown statistics
        """
        paths = self.simulate_paths(n_simulations, n_days)

        max_drawdowns = []

        for path in paths:
            # Calculate drawdown for this path
            cumulative = path
            running_max = np.maximum.accumulate(cumulative)
            drawdown = (cumulative - running_max) / running_max

            max_drawdowns.append(abs(drawdown.min()))

        max_drawdowns = np.array(max_drawdowns)

        return {
            'mean_max_drawdown': float(max_drawdowns.mean()),
            'median_max_drawdown': float(np.median(max_drawdowns)),
            'worst_drawdown': float(max_drawdowns.max()),
            '95th_percentile_drawdown': float(np.percentile(max_drawdowns, 95)),
        }
