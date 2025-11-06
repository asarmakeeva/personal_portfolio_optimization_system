"""
Backtesting example.

Demonstrates how to backtest different portfolio strategies.
"""

from portfolio_optimizer import Portfolio, Optimizer, DataFetcher
from portfolio_optimizer.backtesting import BacktestEngine
from portfolio_optimizer.rebalancing import PeriodicRebalance, MomentumRebalance
from portfolio_optimizer.visualization.plots import PortfolioVisualizer

def main():
    # Define portfolio
    tickers = ['SPY', 'QQQ', 'IWM', 'EFA', 'AGG', 'GLD']

    print("=" * 60)
    print("BACKTESTING STRATEGIES")
    print("=" * 60)
    print(f"\nAssets: {', '.join(tickers)}\n")

    # Create portfolio
    portfolio = Portfolio(name="Multi-Asset Portfolio")
    portfolio.add_assets(tickers, equal_weight=True)

    # Fetch data
    print("Fetching historical data (10 years)...")
    fetcher = DataFetcher()
    fetcher.fetch_for_portfolio(portfolio, period='10y')
    print("Data fetched!\n")

    # Initialize backtest engine
    engine = BacktestEngine(
        initial_value=100000,
        transaction_cost=0.001,  # 0.1%
        slippage=0.0005  # 0.05%
    )

    # Define strategies
    print("=" * 60)
    print("STRATEGY 1: Buy and Hold (Equal Weight)")
    print("=" * 60)

    def buy_and_hold(portfolio):
        """Equal weight, never rebalance"""
        n = len(portfolio.assets)
        return np.ones(n) / n

    result_bh = engine.run(
        portfolio=portfolio,
        rebalance_strategy=buy_and_hold,
        start_date='2014-01-01',
        end_date='2023-12-31',
        rebalance_frequency='Y'  # Yearly (but will always return same weights)
    )

    print("\nResults:")
    print(f"Total Return: {result_bh['metrics']['total_return']:.2%}")
    print(f"Annualized Return: {result_bh['metrics']['annualized_return']:.2%}")
    print(f"Sharpe Ratio: {result_bh['metrics']['sharpe_ratio']:.3f}")
    print(f"Max Drawdown: {result_bh['metrics']['max_drawdown']:.2%}")

    # Strategy 2: Monthly rebalancing to equal weight
    print("\n" + "=" * 60)
    print("STRATEGY 2: Monthly Rebalancing (Equal Weight)")
    print("=" * 60)

    import numpy as np

    strategy_equal = PeriodicRebalance(
        target_weights=np.ones(len(tickers)) / len(tickers)
    )

    result_equal = engine.run(
        portfolio=portfolio,
        rebalance_strategy=strategy_equal,
        start_date='2014-01-01',
        end_date='2023-12-31',
        rebalance_frequency='M'
    )

    print("\nResults:")
    print(f"Total Return: {result_equal['metrics']['total_return']:.2%}")
    print(f"Annualized Return: {result_equal['metrics']['annualized_return']:.2%}")
    print(f"Sharpe Ratio: {result_equal['metrics']['sharpe_ratio']:.3f}")
    print(f"Max Drawdown: {result_equal['metrics']['max_drawdown']:.2%}")
    print(f"Average Turnover: {result_equal['metrics']['average_turnover']:.2%}")
    print(f"Total Costs: ${result_equal['metrics']['total_costs']:,.2f}")

    # Strategy 3: Maximum Sharpe optimization
    print("\n" + "=" * 60)
    print("STRATEGY 3: Monthly Optimization (Max Sharpe)")
    print("=" * 60)

    optimizer = Optimizer(method='max-sharpe')
    strategy_sharpe = PeriodicRebalance(optimizer=optimizer)

    result_sharpe = engine.run(
        portfolio=portfolio,
        rebalance_strategy=strategy_sharpe,
        start_date='2014-01-01',
        end_date='2023-12-31',
        rebalance_frequency='M'
    )

    print("\nResults:")
    print(f"Total Return: {result_sharpe['metrics']['total_return']:.2%}")
    print(f"Annualized Return: {result_sharpe['metrics']['annualized_return']:.2%}")
    print(f"Sharpe Ratio: {result_sharpe['metrics']['sharpe_ratio']:.3f}")
    print(f"Max Drawdown: {result_sharpe['metrics']['max_drawdown']:.2%}")
    print(f"Average Turnover: {result_sharpe['metrics']['average_turnover']:.2%}")
    print(f"Total Costs: ${result_sharpe['metrics']['total_costs']:,.2f}")

    # Strategy 4: Momentum
    print("\n" + "=" * 60)
    print("STRATEGY 4: Momentum (Top 4 Assets)")
    print("=" * 60)

    strategy_momentum = MomentumRebalance(
        lookback_period=126,  # 6 months
        n_top_assets=4
    )

    result_momentum = engine.run(
        portfolio=portfolio,
        rebalance_strategy=strategy_momentum,
        start_date='2014-01-01',
        end_date='2023-12-31',
        rebalance_frequency='M'
    )

    print("\nResults:")
    print(f"Total Return: {result_momentum['metrics']['total_return']:.2%}")
    print(f"Annualized Return: {result_momentum['metrics']['annualized_return']:.2%}")
    print(f"Sharpe Ratio: {result_momentum['metrics']['sharpe_ratio']:.3f}")
    print(f"Max Drawdown: {result_momentum['metrics']['max_drawdown']:.2%}")
    print(f"Average Turnover: {result_momentum['metrics']['average_turnover']:.2%}")
    print(f"Total Costs: ${result_momentum['metrics']['total_costs']:,.2f}")

    # Comparison
    print("\n" + "=" * 60)
    print("STRATEGY COMPARISON")
    print("=" * 60)

    import pandas as pd

    comparison = pd.DataFrame({
        'Buy & Hold': result_bh['metrics'],
        'Equal Weight': result_equal['metrics'],
        'Max Sharpe': result_sharpe['metrics'],
        'Momentum': result_momentum['metrics'],
    }).T

    print("\n", comparison[['total_return', 'annualized_return', 'sharpe_ratio', 'max_drawdown']])

    # Plot cumulative returns
    print("\nGenerating cumulative returns plot...")

    visualizer = PortfolioVisualizer()

    returns_dict = {
        'Buy & Hold': result_bh['results']['returns'],
        'Equal Weight': result_equal['results']['returns'],
        'Max Sharpe': result_sharpe['results']['returns'],
        'Momentum': result_momentum['results']['returns'],
    }

    visualizer.plot_cumulative_returns(
        returns_dict=returns_dict,
        title="Strategy Comparison - Cumulative Returns",
        save_path="backtest_comparison.png"
    )

    print("Plot saved as 'backtest_comparison.png'\n")

    print("=" * 60)
    print("BACKTEST COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
