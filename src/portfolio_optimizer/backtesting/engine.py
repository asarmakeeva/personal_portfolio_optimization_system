"""
Backtesting engine for portfolio strategies.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Callable
from datetime import datetime

from portfolio_optimizer.core.portfolio import Portfolio
from portfolio_optimizer.risk.metrics import RiskMetrics


class BacktestEngine:
    """
    Backtesting engine for portfolio optimization strategies.
    """

    def __init__(
        self,
        initial_value: float = 100000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
    ):
        """
        Initialize backtest engine.

        Args:
            initial_value: Initial portfolio value
            transaction_cost: Transaction cost as fraction (0.001 = 0.1%)
            slippage: Slippage as fraction
        """
        self.initial_value = initial_value
        self.transaction_cost = transaction_cost
        self.slippage = slippage

    def run(
        self,
        portfolio: Portfolio,
        rebalance_strategy: Callable,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        rebalance_frequency: str = "M",  # D, W, M, Q, Y
    ) -> Dict:
        """
        Run backtest with a rebalancing strategy.

        Args:
            portfolio: Portfolio object with historical data
            rebalance_strategy: Function that returns new weights given portfolio
            start_date: Backtest start date
            end_date: Backtest end date
            rebalance_frequency: Rebalancing frequency

        Returns:
            Dictionary with backtest results
        """
        # Get returns matrix
        returns_matrix = portfolio.get_returns_matrix()

        # Filter date range
        if start_date:
            returns_matrix = returns_matrix[returns_matrix.index >= start_date]
        if end_date:
            returns_matrix = returns_matrix[returns_matrix.index <= end_date]

        if len(returns_matrix) == 0:
            raise ValueError("No data in specified date range")

        # Initialize tracking variables
        portfolio_value = self.initial_value
        current_weights = portfolio.get_weights()

        # Results tracking
        dates = []
        values = []
        weights_history = []
        turnover_history = []
        cost_history = []

        # Determine rebalance dates
        rebalance_dates = self._get_rebalance_dates(
            returns_matrix.index,
            frequency=rebalance_frequency
        )

        # Run backtest
        for date in returns_matrix.index:
            dates.append(date)

            # Check if rebalancing day
            if date in rebalance_dates:
                # Get new weights from strategy
                new_weights = rebalance_strategy(portfolio)

                # Calculate turnover
                turnover = np.sum(np.abs(new_weights - current_weights))

                # Calculate costs
                costs = turnover * (self.transaction_cost + self.slippage) * portfolio_value

                # Apply costs
                portfolio_value -= costs

                # Update weights
                current_weights = new_weights

                # Track
                turnover_history.append(turnover)
                cost_history.append(costs)

            else:
                turnover_history.append(0.0)
                cost_history.append(0.0)

            # Calculate daily returns
            daily_returns = returns_matrix.loc[date].values
            portfolio_return = np.dot(current_weights, daily_returns)

            # Update portfolio value
            portfolio_value *= (1 + portfolio_return)

            # Track
            values.append(portfolio_value)
            weights_history.append(current_weights.copy())

        # Create results DataFrame
        results_df = pd.DataFrame({
            'date': dates,
            'portfolio_value': values,
            'turnover': turnover_history,
            'costs': cost_history,
        })

        results_df.set_index('date', inplace=True)

        # Calculate returns
        results_df['returns'] = results_df['portfolio_value'].pct_change()

        # Calculate performance metrics
        total_return = (values[-1] - self.initial_value) / self.initial_value
        n_years = len(returns_matrix) / 252

        metrics = self._calculate_performance_metrics(
            results_df['returns'].dropna(),
            n_years=n_years,
        )

        metrics['total_return'] = total_return
        metrics['final_value'] = values[-1]
        metrics['total_costs'] = sum(cost_history)
        metrics['average_turnover'] = np.mean([t for t in turnover_history if t > 0])

        return {
            'results': results_df,
            'metrics': metrics,
            'weights_history': weights_history,
            'dates': dates,
        }

    def compare_strategies(
        self,
        portfolio: Portfolio,
        strategies: Dict[str, Callable],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        rebalance_frequency: str = "M",
    ) -> Dict:
        """
        Compare multiple strategies.

        Args:
            portfolio: Portfolio object
            strategies: Dictionary mapping strategy names to functions
            start_date: Backtest start date
            end_date: Backtest end date
            rebalance_frequency: Rebalancing frequency

        Returns:
            Dictionary with comparison results
        """
        results = {}

        for strategy_name, strategy_func in strategies.items():
            print(f"Running backtest for {strategy_name}...")

            try:
                result = self.run(
                    portfolio=portfolio,
                    rebalance_strategy=strategy_func,
                    start_date=start_date,
                    end_date=end_date,
                    rebalance_frequency=rebalance_frequency,
                )

                results[strategy_name] = result

            except Exception as e:
                print(f"Error running {strategy_name}: {str(e)}")
                results[strategy_name] = {'error': str(e)}

        # Create comparison DataFrame
        comparison_df = pd.DataFrame({
            name: result['metrics']
            for name, result in results.items()
            if 'metrics' in result
        }).T

        return {
            'individual_results': results,
            'comparison': comparison_df,
        }

    def _get_rebalance_dates(
        self,
        date_index: pd.DatetimeIndex,
        frequency: str,
    ) -> set:
        """Get set of rebalance dates based on frequency."""
        if frequency == "D":
            # Daily rebalancing
            return set(date_index)

        # Resample to get period ends
        resampled = pd.Series(1, index=date_index).resample(frequency).last()

        return set(resampled.index)

    def _calculate_performance_metrics(
        self,
        returns: pd.Series,
        n_years: float,
    ) -> Dict[str, float]:
        """Calculate comprehensive performance metrics."""
        if len(returns) == 0:
            return {}

        # Annualized return
        total_return = (1 + returns).prod() - 1
        annualized_return = (1 + total_return) ** (1 / n_years) - 1

        metrics = {
            'annualized_return': float(annualized_return),
            'annualized_volatility': float(returns.std() * np.sqrt(252)),
            'sharpe_ratio': RiskMetrics.sharpe_ratio(returns),
            'sortino_ratio': RiskMetrics.sortino_ratio(returns),
            'calmar_ratio': RiskMetrics.calmar_ratio(returns),
            'max_drawdown': RiskMetrics.maximum_drawdown(returns),
            'var_95': RiskMetrics.value_at_risk(returns, 0.95),
            'cvar_95': RiskMetrics.conditional_var(returns, 0.95),
            'skewness': float(returns.skew()),
            'kurtosis': float(returns.kurtosis()),
            'best_day': float(returns.max()),
            'worst_day': float(returns.min()),
            'positive_days': float((returns > 0).sum() / len(returns)),
        }

        return metrics

    def calculate_attribution(
        self,
        portfolio: Portfolio,
        weights_history: list,
        dates: list,
    ) -> pd.DataFrame:
        """
        Calculate performance attribution by asset.

        Args:
            portfolio: Portfolio object
            weights_history: List of weight arrays over time
            dates: List of dates

        Returns:
            DataFrame with attribution results
        """
        returns_matrix = portfolio.get_returns_matrix()
        tickers = portfolio.get_tickers()

        attribution_data = []

        for i, date in enumerate(dates):
            if date not in returns_matrix.index:
                continue

            weights = weights_history[i]
            returns = returns_matrix.loc[date].values

            # Calculate contribution of each asset
            contributions = weights * returns

            attribution_data.append({
                'date': date,
                **{ticker: contrib for ticker, contrib in zip(tickers, contributions)}
            })

        attribution_df = pd.DataFrame(attribution_data)
        attribution_df.set_index('date', inplace=True)

        return attribution_df
