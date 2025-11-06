"""
Monte Carlo simulation example.

Demonstrates portfolio projections and risk analysis using Monte Carlo methods.
"""

import numpy as np
from portfolio_optimizer import Portfolio, DataFetcher
from portfolio_optimizer.risk.monte_carlo import MonteCarloSimulator
from portfolio_optimizer.visualization.plots import PortfolioVisualizer

def main():
    # Define portfolio
    tickers = ['SPY', 'AGG', 'GLD']  # Stocks, Bonds, Gold
    weights = [0.60, 0.30, 0.10]

    print("=" * 60)
    print("MONTE CARLO SIMULATION")
    print("=" * 60)
    print(f"\nAssets: {', '.join(tickers)}")
    print(f"Weights: {weights}\n")

    # Create portfolio
    portfolio = Portfolio(name="60/30/10 Portfolio", initial_value=100000)
    portfolio.add_assets(tickers, weights=weights)

    # Fetch data
    print("Fetching historical data...")
    fetcher = DataFetcher()
    fetcher.fetch_for_portfolio(portfolio, period='10y')
    print("Data fetched!\n")

    # Get parameters for simulation
    expected_returns = np.array([
        asset.expected_return() for asset in portfolio.assets.values()
    ])
    cov_matrix = portfolio.get_covariance_matrix()

    print("Portfolio Parameters:")
    print(f"Expected Return: {portfolio.expected_return():.2%}")
    print(f"Volatility: {portfolio.volatility():.2%}")
    print(f"Sharpe Ratio: {portfolio.sharpe_ratio():.3f}\n")

    # Initialize simulator
    simulator = MonteCarloSimulator(
        expected_returns=expected_returns,
        cov_matrix=cov_matrix,
        weights=np.array(weights),
        initial_value=100000
    )

    # Run simulations
    print("=" * 60)
    print("RUNNING SIMULATIONS")
    print("=" * 60)
    print("Simulating 10,000 paths over 5 years...\n")

    paths = simulator.simulate_paths(
        n_simulations=10000,
        n_days=252 * 5,  # 5 years
        method='geometric'
    )

    # Analyze results
    analysis = simulator.analyze_simulations(paths)

    print("5-Year Projection Results:")
    print(f"Mean Final Value: ${analysis['mean_final_value']:,.2f}")
    print(f"Median Final Value: ${analysis['median_final_value']:,.2f}")
    print(f"Min Final Value: ${analysis['min_final_value']:,.2f}")
    print(f"Max Final Value: ${analysis['max_final_value']:,.2f}\n")

    print(f"Mean Return: {analysis['mean_return']:.2%}")
    print(f"Median Return: {analysis['median_return']:.2%}")
    print(f"Probability of Loss: {analysis['probability_of_loss']:.2%}\n")

    print("Percentiles:")
    print(f"  5th Percentile: ${analysis['percentile_5']:,.2f}")
    print(f"  25th Percentile: ${analysis['percentile_25']:,.2f}")
    print(f"  50th Percentile: ${analysis['percentile_50']:,.2f}")
    print(f"  75th Percentile: ${analysis['percentile_75']:,.2f}")
    print(f"  95th Percentile: ${analysis['percentile_95']:,.2f}\n")

    # Calculate VaR and CVaR
    print("=" * 60)
    print("RISK METRICS (1-YEAR HORIZON)")
    print("=" * 60)

    var_95 = simulator.value_at_risk_simulation(
        n_simulations=10000,
        time_horizon=252,
        confidence=0.95
    )

    cvar_95 = simulator.conditional_var_simulation(
        n_simulations=10000,
        time_horizon=252,
        confidence=0.95
    )

    print(f"VaR (95%, 1-year): {var_95:.2%}")
    print(f"CVaR (95%, 1-year): {cvar_95:.2%}\n")

    # Probability of reaching targets
    print("=" * 60)
    print("TARGET PROBABILITIES")
    print("=" * 60)

    targets = [120000, 150000, 200000]

    for target in targets:
        prob = simulator.probability_of_target(
            target_value=target,
            n_simulations=10000,
            n_days=252 * 5
        )
        print(f"Probability of reaching ${target:,} in 5 years: {prob:.1%}")

    print()

    # Simulate with contributions
    print("=" * 60)
    print("SIMULATION WITH MONTHLY CONTRIBUTIONS")
    print("=" * 60)

    monthly_contribution = 1000
    print(f"Monthly contribution: ${monthly_contribution:,}\n")

    paths_with_contrib = simulator.simulate_with_contributions(
        n_simulations=10000,
        n_days=252 * 5,
        monthly_contribution=monthly_contribution
    )

    analysis_contrib = simulator.analyze_simulations(paths_with_contrib)

    print("5-Year Projection (with contributions):")
    print(f"Mean Final Value: ${analysis_contrib['mean_final_value']:,.2f}")
    print(f"Median Final Value: ${analysis_contrib['median_final_value']:,.2f}")

    total_contributions = monthly_contribution * 12 * 5
    print(f"\nTotal Contributions: ${total_contributions:,}")
    print(f"Investment Gain: ${analysis_contrib['mean_final_value'] - 100000 - total_contributions:,.2f}\n")

    # Visualize
    print("Creating Monte Carlo visualization...")
    visualizer = PortfolioVisualizer()

    visualizer.plot_monte_carlo(
        simulation_paths=paths[:, ::50],  # Downsample for plotting
        title="Monte Carlo Simulation - 5 Year Projection",
        save_path="monte_carlo_sim.png"
    )

    print("Plot saved as 'monte_carlo_sim.png'\n")

    # Drawdown analysis
    print("=" * 60)
    print("DRAWDOWN ANALYSIS")
    print("=" * 60)

    dd_stats = simulator.simulate_drawdowns(n_simulations=10000, n_days=252 * 5)

    print(f"Mean Max Drawdown: {dd_stats['mean_max_drawdown']:.2%}")
    print(f"Median Max Drawdown: {dd_stats['median_max_drawdown']:.2%}")
    print(f"Worst Drawdown: {dd_stats['worst_drawdown']:.2%}")
    print(f"95th Percentile Drawdown: {dd_stats['95th_percentile_drawdown']:.2%}")

    print("\n" + "=" * 60)
    print("SIMULATION COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
