"""
Command-line interface for portfolio optimization.
"""

import click
import sys
from rich.console import Console
from rich.table import Table
from rich import print as rprint
import numpy as np

from portfolio_optimizer import Portfolio, Optimizer, RiskAnalyzer, DataFetcher
from portfolio_optimizer.visualization.plots import PortfolioVisualizer

console = Console()


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """Personal Portfolio Optimization & Risk Management System"""
    pass


@cli.command()
@click.option('--tickers', '-t', required=True, help='Comma-separated list of tickers')
@click.option('--weights', '-w', help='Comma-separated weights (default: equal weight)')
@click.option('--method', '-m', default='max-sharpe',
              type=click.Choice(['mean-variance', 'max-sharpe', 'min-volatility', 'risk-parity', 'black-litterman']),
              help='Optimization method')
@click.option('--period', '-p', default='5y', help='Historical data period')
@click.option('--output', '-o', help='Output file for results')
def optimize(tickers, weights, method, period, output):
    """Optimize portfolio allocation"""
    console.print(f"\n[bold blue]Portfolio Optimization[/bold blue]", style="bold")
    console.print(f"Method: {method}\n")

    # Parse tickers
    ticker_list = [t.strip() for t in tickers.split(',')]

    # Parse weights
    if weights:
        weight_list = [float(w.strip()) for w in weights.split(',')]

        if len(weight_list) != len(ticker_list):
            console.print("[red]Error: Number of weights must match number of tickers[/red]")
            sys.exit(1)
    else:
        weight_list = [1.0 / len(ticker_list)] * len(ticker_list)

    # Create portfolio
    portfolio = Portfolio("Optimization Portfolio")
    portfolio.add_assets(ticker_list, weight_list)

    # Fetch data
    console.print(f"[yellow]Fetching historical data for {len(ticker_list)} assets...[/yellow]")

    fetcher = DataFetcher()

    try:
        fetcher.fetch_for_portfolio(portfolio, period=period)
    except Exception as e:
        console.print(f"[red]Error fetching data: {str(e)}[/red]")
        sys.exit(1)

    # Optimize
    console.print(f"[yellow]Optimizing portfolio using {method}...[/yellow]\n")

    optimizer = Optimizer(method=method)

    try:
        result = optimizer.optimize(portfolio)
    except Exception as e:
        console.print(f"[red]Optimization failed: {str(e)}[/red]")
        sys.exit(1)

    # Display results
    _display_optimization_results(result, ticker_list)

    # Save if requested
    if output:
        import json
        with open(output, 'w') as f:
            json.dump({
                'tickers': ticker_list,
                'weights': result['weights'].tolist(),
                'metrics': {k: float(v) for k, v in result.items() if isinstance(v, (int, float))}
            }, f, indent=2)

        console.print(f"\n[green]Results saved to {output}[/green]")


@cli.command()
@click.option('--tickers', '-t', required=True, help='Comma-separated list of tickers')
@click.option('--weights', '-w', help='Comma-separated weights (default: equal weight)')
@click.option('--period', '-p', default='5y', help='Historical data period')
@click.option('--var-confidence', default=0.95, help='VaR confidence level')
def risk(tickers, weights, period, var_confidence):
    """Analyze portfolio risk metrics"""
    console.print(f"\n[bold blue]Risk Analysis[/bold blue]\n", style="bold")

    # Parse inputs
    ticker_list = [t.strip() for t in tickers.split(',')]

    if weights:
        weight_list = [float(w.strip()) for w in weights.split(',')]
    else:
        weight_list = [1.0 / len(ticker_list)] * len(ticker_list)

    # Create portfolio
    portfolio = Portfolio("Risk Analysis Portfolio")
    portfolio.add_assets(ticker_list, weight_list)

    # Fetch data
    console.print(f"[yellow]Fetching data...[/yellow]")

    fetcher = DataFetcher()

    try:
        fetcher.fetch_for_portfolio(portfolio, period=period)
    except Exception as e:
        console.print(f"[red]Error: {str(e)}[/red]")
        sys.exit(1)

    # Analyze risk
    console.print(f"[yellow]Calculating risk metrics...[/yellow]\n")

    analyzer = RiskAnalyzer(portfolio)

    try:
        metrics = analyzer.comprehensive_analysis(confidence=var_confidence)
    except Exception as e:
        console.print(f"[red]Analysis failed: {str(e)}[/red]")
        sys.exit(1)

    # Display results
    _display_risk_metrics(metrics)


@cli.command()
@click.option('--tickers', '-t', required=True, help='Comma-separated list of tickers')
@click.option('--period', '-p', default='5y', help='Historical data period')
@click.option('--n-points', default=50, help='Number of frontier points')
@click.option('--output', '-o', help='Output image file')
def frontier(tickers, period, n_points, output):
    """Generate efficient frontier"""
    console.print(f"\n[bold blue]Efficient Frontier[/bold blue]\n", style="bold")

    # Parse tickers
    ticker_list = [t.strip() for t in tickers.split(',')]

    # Create portfolio
    portfolio = Portfolio()
    portfolio.add_assets(ticker_list, equal_weight=True)

    # Fetch data
    console.print(f"[yellow]Fetching data...[/yellow]")

    fetcher = DataFetcher()

    try:
        fetcher.fetch_for_portfolio(portfolio, period=period)
    except Exception as e:
        console.print(f"[red]Error: {str(e)}[/red]")
        sys.exit(1)

    # Calculate frontier
    console.print(f"[yellow]Calculating efficient frontier with {n_points} points...[/yellow]\n")

    optimizer = Optimizer()

    try:
        ef = optimizer.efficient_frontier(portfolio, n_points=n_points)
        frontier_df = ef.calculate_frontier(n_points=n_points)
        key_portfolios = ef.get_key_portfolios()

    except Exception as e:
        console.print(f"[red]Calculation failed: {str(e)}[/red]")
        sys.exit(1)

    # Display key portfolios
    console.print("[green]Key Portfolios:[/green]\n")

    for name, port in key_portfolios.items():
        console.print(f"[bold]{name.replace('_', ' ').title()}:[/bold]")
        console.print(f"  Expected Return: {port['expected_return']:.2%}")
        console.print(f"  Volatility: {port['volatility']:.2%}")
        console.print(f"  Sharpe Ratio: {port['sharpe_ratio']:.3f}\n")

    # Plot
    console.print("[yellow]Generating plot...[/yellow]")

    visualizer = PortfolioVisualizer()
    visualizer.plot_efficient_frontier(
        frontier_df,
        highlight_portfolios=key_portfolios,
        save_path=output
    )

    if output:
        console.print(f"[green]Plot saved to {output}[/green]")
    else:
        console.print("[green]Plot displayed[/green]")


@cli.command()
@click.option('--tickers', '-t', required=True, help='Comma-separated list of tickers')
@click.option('--method', '-m', default='max-sharpe', help='Optimization method')
@click.option('--start-date', help='Backtest start date (YYYY-MM-DD)')
@click.option('--end-date', help='Backtest end date (YYYY-MM-DD)')
@click.option('--rebalance-freq', default='M', type=click.Choice(['D', 'W', 'M', 'Q', 'Y']),
              help='Rebalancing frequency')
def backtest(tickers, method, start_date, end_date, rebalance_freq):
    """Backtest portfolio strategy"""
    console.print(f"\n[bold blue]Backtesting Strategy[/bold blue]\n", style="bold")

    # Parse tickers
    ticker_list = [t.strip() for t in tickers.split(',')]

    # Create portfolio
    portfolio = Portfolio("Backtest Portfolio")
    portfolio.add_assets(ticker_list, equal_weight=True)

    # Fetch data
    console.print(f"[yellow]Fetching data...[/yellow]")

    fetcher = DataFetcher()

    try:
        fetcher.fetch_for_portfolio(portfolio, period='max')
    except Exception as e:
        console.print(f"[red]Error: {str(e)}[/red]")
        sys.exit(1)

    # Run backtest
    console.print(f"[yellow]Running backtest ({rebalance_freq} rebalancing)...[/yellow]\n")

    from portfolio_optimizer.backtesting import BacktestEngine
    from portfolio_optimizer.rebalancing import PeriodicRebalance

    engine = BacktestEngine()
    optimizer = Optimizer(method=method)
    strategy = PeriodicRebalance(optimizer=optimizer)

    try:
        result = engine.run(
            portfolio=portfolio,
            rebalance_strategy=strategy,
            start_date=start_date,
            end_date=end_date,
            rebalance_frequency=rebalance_freq,
        )
    except Exception as e:
        console.print(f"[red]Backtest failed: {str(e)}[/red]")
        sys.exit(1)

    # Display results
    _display_backtest_results(result['metrics'])


def _display_optimization_results(result, tickers):
    """Display optimization results in a nice table"""
    # Metrics table
    metrics_table = Table(title="Portfolio Metrics", show_header=True)
    metrics_table.add_column("Metric", style="cyan")
    metrics_table.add_column("Value", style="green")

    metrics_table.add_row("Expected Return", f"{result.get('expected_return', 0):.2%}")
    metrics_table.add_row("Volatility", f"{result.get('volatility', 0):.2%}")
    metrics_table.add_row("Sharpe Ratio", f"{result.get('sharpe_ratio', 0):.3f}")

    console.print(metrics_table)
    console.print()

    # Weights table
    weights_table = Table(title="Optimal Weights", show_header=True)
    weights_table.add_column("Asset", style="cyan")
    weights_table.add_column("Weight", style="green")

    for ticker, weight in zip(tickers, result['weights']):
        weights_table.add_row(ticker, f"{weight:.2%}")

    console.print(weights_table)


def _display_risk_metrics(metrics):
    """Display risk metrics in a nice table"""
    table = Table(title="Risk Metrics", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    # Group metrics
    return_metrics = [
        ('Annualized Return', 'annualized_return'),
        ('Annualized Volatility', 'annualized_volatility'),
    ]

    ratio_metrics = [
        ('Sharpe Ratio', 'sharpe_ratio'),
        ('Sortino Ratio', 'sortino_ratio'),
        ('Calmar Ratio', 'calmar_ratio'),
    ]

    risk_metrics = [
        ('Max Drawdown', 'max_drawdown'),
        ('VaR (95%)', 'var_historical'),
        ('CVaR (95%)', 'cvar_historical'),
        ('Downside Deviation', 'downside_deviation'),
    ]

    # Add return metrics
    for name, key in return_metrics:
        if key in metrics:
            table.add_row(name, f"{metrics[key]:.2%}")

    table.add_section()

    # Add ratio metrics
    for name, key in ratio_metrics:
        if key in metrics:
            table.add_row(name, f"{metrics[key]:.3f}")

    table.add_section()

    # Add risk metrics
    for name, key in risk_metrics:
        if key in metrics:
            table.add_row(name, f"{metrics[key]:.2%}")

    console.print(table)


def _display_backtest_results(metrics):
    """Display backtest results"""
    table = Table(title="Backtest Results", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total Return", f"{metrics.get('total_return', 0):.2%}")
    table.add_row("Annualized Return", f"{metrics.get('annualized_return', 0):.2%}")
    table.add_row("Annualized Volatility", f"{metrics.get('annualized_volatility', 0):.2%}")
    table.add_row("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.3f}")
    table.add_row("Max Drawdown", f"{metrics.get('max_drawdown', 0):.2%}")
    table.add_row("Average Turnover", f"{metrics.get('average_turnover', 0):.2%}")
    table.add_row("Total Costs", f"${metrics.get('total_costs', 0):,.2f}")

    console.print(table)


if __name__ == '__main__':
    cli()
