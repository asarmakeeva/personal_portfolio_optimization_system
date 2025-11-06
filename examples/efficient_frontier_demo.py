"""
Efficient Frontier demonstration.

This example shows how to:
1. Calculate the efficient frontier
2. Find key portfolios (min variance, max Sharpe, etc.)
3. Visualize the results
"""

from portfolio_optimizer import Portfolio, Optimizer, DataFetcher
from portfolio_optimizer.visualization.plots import PortfolioVisualizer
import numpy as np

def main():
    # Define diversified portfolio
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'JNJ', 'JPM', 'XOM', 'GLD', 'TLT']

    print("=" * 60)
    print("EFFICIENT FRONTIER DEMO")
    print("=" * 60)
    print(f"\nAssets: {', '.join(tickers)}\n")

    # Create portfolio
    portfolio = Portfolio(name="Diversified Portfolio")
    portfolio.add_assets(tickers, equal_weight=True)

    # Fetch data
    print("Fetching historical data...")
    fetcher = DataFetcher()
    fetcher.fetch_for_portfolio(portfolio, period='5y')
    print("Data fetched!\n")

    # Calculate efficient frontier
    print("Calculating efficient frontier (100 points)...")
    optimizer = Optimizer(method='mean-variance')
    ef = optimizer.efficient_frontier(portfolio, n_points=100)

    frontier_df = ef.calculate_frontier(n_points=100)
    print(f"Calculated {len(frontier_df)} frontier points\n")

    # Get key portfolios
    print("Finding key portfolios...\n")
    key_portfolios = ef.get_key_portfolios()

    # Display key portfolios
    print("=" * 60)
    print("KEY PORTFOLIOS")
    print("=" * 60)

    for name, portfolio_data in key_portfolios.items():
        print(f"\n{name.replace('_', ' ').title()}:")
        print(f"  Expected Return: {portfolio_data['expected_return']:.2%}")
        print(f"  Volatility: {portfolio_data['volatility']:.2%}")
        print(f"  Sharpe Ratio: {portfolio_data['sharpe_ratio']:.3f}")

        print(f"  Weights:")
        for ticker, weight in zip(tickers, portfolio_data['weights']):
            if weight > 0.01:  # Only show significant weights
                print(f"    {ticker}: {weight:.2%}")

    # Generate random portfolios for comparison
    print("\n" + "=" * 60)
    print("Generating 5000 random portfolios for comparison...")
    random_portfolios = ef.random_portfolios(n_portfolios=5000)
    print("Done!\n")

    # Visualize
    print("Creating efficient frontier plot...")
    visualizer = PortfolioVisualizer()

    visualizer.plot_efficient_frontier(
        frontier_df=frontier_df,
        highlight_portfolios=key_portfolios,
        random_portfolios=random_portfolios,
        title="Efficient Frontier - Diversified Portfolio",
        save_path="efficient_frontier.png"
    )

    print("Plot saved as 'efficient_frontier.png'\n")

    # Calculate Capital Market Line
    print("Calculating Capital Market Line...")
    cml = ef.calculate_capital_market_line(n_points=100)

    print(f"CML Slope (Sharpe Ratio): {cml['sharpe_ratio'].iloc[0]:.3f}")
    print(f"Tangency Portfolio Return: {key_portfolios['max_sharpe']['expected_return']:.2%}")
    print(f"Tangency Portfolio Volatility: {key_portfolios['max_sharpe']['volatility']:.2%}")

    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
