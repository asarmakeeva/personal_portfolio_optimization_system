# Personal Portfolio Optimization & Risk Management System

A comprehensive, production-grade portfolio optimization and risk management system implementing modern financial engineering techniques.

## Features

### Portfolio Optimization
- **Mean-Variance Optimization** (Markowitz): Maximize return for given risk or minimize risk for given return
- **Black-Litterman Model**: Incorporate market views into optimization
- **Risk Parity**: Equal risk contribution from all assets
- **Efficient Frontier**: Compute and visualize the efficient frontier
- **Custom Constraints**: Support for position limits, sector constraints, turnover limits

### Risk Management
- **Value at Risk (VaR)**: Historical, Parametric, and Monte Carlo VaR
- **Conditional Value at Risk (CVaR)**: Expected shortfall analysis
- **Risk Metrics**: Sharpe ratio, Sortino ratio, Maximum drawdown, Beta, Alpha
- **Correlation Analysis**: Asset correlation matrices and hierarchical clustering
- **Monte Carlo Simulation**: Path simulation for portfolio projections

### Backtesting
- **Historical Backtesting**: Test strategies on historical data
- **Performance Attribution**: Understand sources of returns
- **Transaction Costs**: Model realistic trading costs
- **Rebalancing Strategies**: Periodic, threshold-based, and dynamic rebalancing

### Data Management
- **Multiple Data Sources**: Yahoo Finance, Alpha Vantage, custom CSV
- **Data Caching**: Efficient local caching of historical data
- **Data Quality**: Validation and cleaning of market data

### Visualization & Reporting
- **Interactive Charts**: Efficient frontier, correlation matrices, return distributions
- **Performance Reports**: Comprehensive HTML and PDF reports
- **Risk Dashboards**: Real-time risk monitoring

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd personal_portfolio_optimization_system

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

## Quick Start

### Command Line Interface

```bash
# Optimize a portfolio
python -m portfolio_optimizer.cli optimize --tickers AAPL MSFT GOOGL AMZN --method mean-variance

# Calculate risk metrics
python -m portfolio_optimizer.cli risk --portfolio my_portfolio.json

# Run backtest
python -m portfolio_optimizer.cli backtest --strategy risk_parity --start 2020-01-01 --end 2023-12-31

# Generate efficient frontier
python -m portfolio_optimizer.cli frontier --tickers AAPL MSFT GOOGL AMZN TSLA
```

### Python API

```python
from portfolio_optimizer import Portfolio, Optimizer, RiskAnalyzer

# Create portfolio
portfolio = Portfolio()
portfolio.add_assets(['AAPL', 'MSFT', 'GOOGL', 'AMZN'],
                     weights=[0.25, 0.25, 0.25, 0.25])

# Optimize
optimizer = Optimizer(method='mean-variance')
optimal_weights = optimizer.optimize(portfolio, target_return=0.12)

# Analyze risk
risk_analyzer = RiskAnalyzer(portfolio)
var_95 = risk_analyzer.value_at_risk(confidence=0.95)
sharpe = risk_analyzer.sharpe_ratio()

print(f"Optimal Weights: {optimal_weights}")
print(f"95% VaR: {var_95:.2%}")
print(f"Sharpe Ratio: {sharpe:.2f}")
```

## Architecture

```
portfolio_optimizer/
├── core/           # Core domain models (Portfolio, Asset)
├── optimization/   # Optimization algorithms
├── risk/           # Risk metrics and analysis
├── data/           # Data fetching and management
├── backtesting/    # Backtesting engine
├── rebalancing/    # Rebalancing strategies
├── visualization/  # Charts and reports
└── cli/            # Command-line interface
```

## Mathematical Foundation

### Mean-Variance Optimization
Minimizes portfolio variance subject to constraints:
```
minimize: w^T Σ w
subject to: w^T μ ≥ μ_target
            w^T 1 = 1
            w ≥ 0
```

### Black-Litterman Model
Combines market equilibrium with investor views:
```
E[R] = [(τΣ)^-1 + P^T Ω^-1 P]^-1 [(τΣ)^-1 Π + P^T Ω^-1 Q]
```

### Risk Parity
Equal risk contribution from all assets:
```
RC_i = w_i * (Σw)_i = C  for all i
```

## Configuration

Create a `config.yaml` file:

```yaml
data:
  source: yahoo
  cache_dir: ./data/cache
  default_period: 5y

optimization:
  default_method: mean-variance
  risk_free_rate: 0.02
  max_iterations: 1000

risk:
  var_confidence: 0.95
  cvar_confidence: 0.95
  monte_carlo_simulations: 10000

backtesting:
  transaction_cost: 0.001
  slippage: 0.0005
```

## Examples

See the `examples/` directory for comprehensive examples:
- `basic_optimization.py`: Simple portfolio optimization
- `efficient_frontier.py`: Generate efficient frontier
- `risk_analysis.py`: Comprehensive risk analysis
- `backtesting.py`: Strategy backtesting
- `black_litterman.py`: Black-Litterman with views

## Testing

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=portfolio_optimizer tests/

# Run specific test module
pytest tests/test_optimization.py
```

## Documentation

Full documentation available at `docs/` including:
- Mathematical foundations
- API reference
- User guide
- Algorithm explanations

## License

MIT License

## Contributing

Contributions welcome! Please read CONTRIBUTING.md for guidelines.

## Citation

If you use this system in your research, please cite:

```bibtex
@software{portfolio_optimizer,
  title = {Personal Portfolio Optimization \& Risk Management System},
  year = {2024},
  author = {Your Name},
  url = {https://github.com/yourusername/portfolio-optimizer}
}
```

## Disclaimer

This software is for educational and research purposes only. It is not financial advice.
Always consult with a qualified financial advisor before making investment decisions.
