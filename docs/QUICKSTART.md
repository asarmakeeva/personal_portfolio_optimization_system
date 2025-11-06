# Quick Start Guide

Get started with Portfolio Optimizer in 5 minutes!

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Basic Usage

### 1. Simple Portfolio Optimization

```python
from portfolio_optimizer import Portfolio, Optimizer, DataFetcher

# Create portfolio
portfolio = Portfolio()
portfolio.add_assets(['AAPL', 'MSFT', 'GOOGL', 'AMZN'], equal_weight=True)

# Fetch historical data
fetcher = DataFetcher()
fetcher.fetch_for_portfolio(portfolio, period='5y')

# Optimize for maximum Sharpe ratio
optimizer = Optimizer(method='max-sharpe')
result = optimizer.optimize(portfolio)

print(f"Optimal Weights: {result['weights']}")
print(f"Expected Return: {result['expected_return']:.2%}")
print(f"Sharpe Ratio: {result['sharpe_ratio']:.3f}")
```

### 2. Risk Analysis

```python
from portfolio_optimizer import RiskAnalyzer

# Create analyzer
analyzer = RiskAnalyzer(portfolio)

# Calculate comprehensive metrics
metrics = analyzer.comprehensive_analysis()

print(f"VaR (95%): {metrics['var_historical']:.2%}")
print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
print(f"Sortino Ratio: {metrics['sortino_ratio']:.3f}")
```

### 3. Efficient Frontier

```python
# Calculate efficient frontier
ef = optimizer.efficient_frontier(portfolio, n_points=100)
frontier_df = ef.calculate_frontier()

# Get key portfolios
key_portfolios = ef.get_key_portfolios()

print("Min Variance Portfolio:", key_portfolios['min_variance'])
print("Max Sharpe Portfolio:", key_portfolios['max_sharpe'])
```

### 4. Monte Carlo Simulation

```python
from portfolio_optimizer.risk.monte_carlo import MonteCarloSimulator
import numpy as np

# Setup simulator
simulator = MonteCarloSimulator(
    expected_returns=np.array([0.10, 0.12, 0.08]),
    cov_matrix=portfolio.get_covariance_matrix(),
    weights=np.array([0.4, 0.4, 0.2]),
    initial_value=100000
)

# Run simulation
paths = simulator.simulate_paths(n_simulations=10000, n_days=252)
analysis = simulator.analyze_simulations(paths)

print(f"Mean Final Value: ${analysis['mean_final_value']:,.2f}")
print(f"Probability of Loss: {analysis['probability_of_loss']:.2%}")
```

### 5. Backtesting

```python
from portfolio_optimizer.backtesting import BacktestEngine
from portfolio_optimizer.rebalancing import PeriodicRebalance

# Setup backtest
engine = BacktestEngine()
strategy = PeriodicRebalance(optimizer=optimizer)

# Run backtest
result = engine.run(
    portfolio=portfolio,
    rebalance_strategy=strategy,
    rebalance_frequency='M'
)

print(f"Total Return: {result['metrics']['total_return']:.2%}")
print(f"Sharpe Ratio: {result['metrics']['sharpe_ratio']:.3f}")
```

## CLI Usage

### Optimize Portfolio
```bash
portfolio-optimizer optimize --tickers AAPL,MSFT,GOOGL --method max-sharpe
```

### Analyze Risk
```bash
portfolio-optimizer risk --tickers AAPL,MSFT,GOOGL --weights 0.4,0.3,0.3
```

### Generate Efficient Frontier
```bash
portfolio-optimizer frontier --tickers AAPL,MSFT,GOOGL,AMZN --output frontier.png
```

### Run Backtest
```bash
portfolio-optimizer backtest --tickers AAPL,MSFT,GOOGL --method max-sharpe --rebalance-freq M
```

## Examples

Check the `examples/` directory for complete working examples:

- `basic_optimization.py` - Simple optimization example
- `efficient_frontier_demo.py` - Efficient frontier visualization
- `monte_carlo_simulation.py` - Monte Carlo projections
- `backtesting_example.py` - Strategy backtesting

Run an example:
```bash
python examples/basic_optimization.py
```

## Next Steps

- Read the full [README](../README.md) for detailed documentation
- Explore the [examples](../examples/) directory
- Check the [API reference](../docs/) for advanced usage
- Review the [configuration options](../config.example.yaml)

## Getting Help

- Open an issue on GitHub
- Check existing issues and discussions
- Read the documentation

Happy optimizing! 🚀
