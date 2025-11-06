"""
Basic portfolio optimization example.

This example demonstrates:
1. Creating a portfolio
2. Fetching historical data
3. Optimizing portfolio weights
4. Analyzing results
"""

from portfolio_optimizer import Portfolio, Optimizer, RiskAnalyzer, DataFetcher

def main():
    # Define assets
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'JPM']

    print("=" * 60)
    print("BASIC PORTFOLIO OPTIMIZATION EXAMPLE")
    print("=" * 60)
    print(f"\nAssets: {', '.join(tickers)}\n")

    # Create portfolio with equal weights
    portfolio = Portfolio(name="Tech & Finance Portfolio", initial_value=100000)
    portfolio.add_assets(tickers, equal_weight=True)

    print(f"Initial allocation (equal weight):")
    for ticker, asset in portfolio.assets.items():
        print(f"  {ticker}: {asset.weight:.2%}")

    # Fetch historical data
    print("\nFetching 5 years of historical data...")
    fetcher = DataFetcher()
    fetcher.fetch_for_portfolio(portfolio, period='5y')
    print("Data fetched successfully!")

    # Display initial portfolio statistics
    print("\n" + "-" * 60)
    print("INITIAL PORTFOLIO (Equal Weight)")
    print("-" * 60)

    initial_stats = portfolio.summary_stats()
    print(f"Expected Return: {initial_stats['expected_return']:.2%}")
    print(f"Volatility: {initial_stats['volatility']:.2%}")
    print(f"Sharpe Ratio: {initial_stats['sharpe_ratio']:.3f}")
    print(f"Max Drawdown: {initial_stats['max_drawdown']:.2%}")

    # Optimize for maximum Sharpe ratio
    print("\n" + "=" * 60)
    print("OPTIMIZATION: Maximum Sharpe Ratio")
    print("=" * 60)

    optimizer = Optimizer(method='max-sharpe')
    result = optimizer.optimize(portfolio)

    print("\nOptimal allocation:")
    for ticker, weight in zip(tickers, result['weights']):
        print(f"  {ticker}: {weight:.2%}")

    print("\nOptimized Portfolio Metrics:")
    print(f"Expected Return: {result['expected_return']:.2%}")
    print(f"Volatility: {result['volatility']:.2%}")
    print(f"Sharpe Ratio: {result['sharpe_ratio']:.3f}")

    # Risk analysis
    print("\n" + "=" * 60)
    print("RISK ANALYSIS")
    print("=" * 60)

    analyzer = RiskAnalyzer(portfolio)
    risk_metrics = analyzer.comprehensive_analysis()

    print("\nRisk Metrics:")
    print(f"VaR (95%): {risk_metrics['var_historical']:.2%}")
    print(f"CVaR (95%): {risk_metrics['cvar_historical']:.2%}")
    print(f"Sortino Ratio: {risk_metrics['sortino_ratio']:.3f}")
    print(f"Calmar Ratio: {risk_metrics['calmar_ratio']:.3f}")

    # Risk contributions
    print("\nRisk Contributions by Asset:")
    risk_contrib = analyzer.asset_risk_contributions()
    for _, row in risk_contrib.iterrows():
        print(f"  {row['ticker']}: {row['risk_contrib_pct']:.2%}")

    print("\n" + "=" * 60)
    print("COMPARISON: Equal Weight vs Optimized")
    print("=" * 60)

    improvement = {
        'return': result['expected_return'] - initial_stats['expected_return'],
        'sharpe': result['sharpe_ratio'] - initial_stats['sharpe_ratio'],
    }

    print(f"Return Improvement: {improvement['return']:.2%}")
    print(f"Sharpe Improvement: {improvement['sharpe']:.3f}")
    print(f"Volatility Change: {result['volatility'] - initial_stats['volatility']:.2%}")

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
