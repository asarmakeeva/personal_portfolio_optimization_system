"""
Visualization tools for portfolio analysis.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Optional, List
import warnings

warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


class PortfolioVisualizer:
    """
    Visualization tools for portfolio analysis and optimization.
    """

    @staticmethod
    def plot_efficient_frontier(
        frontier_df: pd.DataFrame,
        highlight_portfolios: Optional[dict] = None,
        random_portfolios: Optional[pd.DataFrame] = None,
        title: str = "Efficient Frontier",
        save_path: Optional[str] = None,
    ):
        """
        Plot efficient frontier.

        Args:
            frontier_df: DataFrame with 'return', 'volatility', 'sharpe_ratio'
            highlight_portfolios: Dict of portfolios to highlight
            random_portfolios: Random portfolios for comparison
            title: Plot title
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(12, 8))

        # Plot random portfolios if provided
        if random_portfolios is not None:
            ax.scatter(
                random_portfolios['volatility'],
                random_portfolios['expected_return'],
                c=random_portfolios['sharpe_ratio'],
                cmap='viridis',
                alpha=0.3,
                s=10,
                label='Random Portfolios'
            )
            plt.colorbar(ax.collections[0], label='Sharpe Ratio', ax=ax)

        # Plot efficient frontier
        ax.plot(
            frontier_df['volatility'],
            frontier_df['return'],
            'r-',
            linewidth=3,
            label='Efficient Frontier'
        )

        # Highlight special portfolios
        if highlight_portfolios:
            for name, portfolio in highlight_portfolios.items():
                ax.scatter(
                    portfolio['volatility'],
                    portfolio['expected_return'],
                    marker='*',
                    s=500,
                    label=name,
                    zorder=5
                )

        ax.set_xlabel('Volatility (Annual)', fontsize=12)
        ax.set_ylabel('Expected Return (Annual)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    @staticmethod
    def plot_correlation_matrix(
        corr_matrix: pd.DataFrame,
        title: str = "Asset Correlation Matrix",
        save_path: Optional[str] = None,
    ):
        """
        Plot correlation matrix heatmap.

        Args:
            corr_matrix: Correlation matrix DataFrame
            title: Plot title
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt='.2f',
            cmap='coolwarm',
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
            cbar_kws={'label': 'Correlation'},
            ax=ax
        )

        ax.set_title(title, fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    @staticmethod
    def plot_weights(
        weights: np.ndarray,
        labels: List[str],
        title: str = "Portfolio Allocation",
        save_path: Optional[str] = None,
    ):
        """
        Plot portfolio weights.

        Args:
            weights: Portfolio weights
            labels: Asset labels
            title: Plot title
            save_path: Path to save figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Pie chart
        colors = plt.cm.Set3(np.linspace(0, 1, len(weights)))
        ax1.pie(
            weights,
            labels=labels,
            autopct='%1.1f%%',
            colors=colors,
            startangle=90
        )
        ax1.set_title('Allocation Distribution')

        # Bar chart
        ax2.bar(labels, weights, color=colors)
        ax2.set_ylabel('Weight')
        ax2.set_title('Allocation Weights')
        ax2.set_ylim([0, max(weights) * 1.1])
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

        fig.suptitle(title, fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    @staticmethod
    def plot_cumulative_returns(
        returns_dict: dict,
        title: str = "Cumulative Returns",
        save_path: Optional[str] = None,
    ):
        """
        Plot cumulative returns comparison.

        Args:
            returns_dict: Dictionary mapping names to return series
            title: Plot title
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        for name, returns in returns_dict.items():
            cumulative = (1 + returns).cumprod() - 1
            ax.plot(cumulative.index, cumulative.values, label=name, linewidth=2)

        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Cumulative Return', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Format y-axis as percentage
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    @staticmethod
    def plot_drawdown(
        returns: pd.Series,
        title: str = "Drawdown",
        save_path: Optional[str] = None,
    ):
        """
        Plot drawdown over time.

        Args:
            returns: Return series
            title: Plot title
            save_path: Path to save figure
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # Cumulative returns
        cumulative = (1 + returns).cumprod()
        ax1.plot(cumulative.index, cumulative.values, linewidth=2)
        ax1.set_ylabel('Portfolio Value', fontsize=12)
        ax1.set_title('Portfolio Value Over Time', fontsize=12)
        ax1.grid(True, alpha=0.3)

        # Drawdown
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max

        ax2.fill_between(drawdown.index, drawdown.values, 0, alpha=0.3, color='red')
        ax2.plot(drawdown.index, drawdown.values, color='red', linewidth=2)
        ax2.set_xlabel('Date', fontsize=12)
        ax2.set_ylabel('Drawdown', fontsize=12)
        ax2.set_title('Drawdown Over Time', fontsize=12)
        ax2.grid(True, alpha=0.3)

        # Format y-axis as percentage
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    @staticmethod
    def plot_risk_return_scatter(
        returns: np.ndarray,
        volatilities: np.ndarray,
        labels: List[str],
        title: str = "Risk-Return Profile",
        save_path: Optional[str] = None,
    ):
        """
        Plot risk-return scatter for assets.

        Args:
            returns: Expected returns
            volatilities: Volatilities
            labels: Asset labels
            title: Plot title
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.scatter(volatilities, returns, s=200, alpha=0.6)

        for i, label in enumerate(labels):
            ax.annotate(
                label,
                (volatilities[i], returns[i]),
                xytext=(5, 5),
                textcoords='offset points',
                fontsize=10
            )

        ax.set_xlabel('Volatility (Annual)', fontsize=12)
        ax.set_ylabel('Expected Return (Annual)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Format axes as percentage
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    @staticmethod
    def plot_monte_carlo(
        simulation_paths: np.ndarray,
        percentiles: Optional[list] = None,
        title: str = "Monte Carlo Simulation",
        save_path: Optional[str] = None,
    ):
        """
        Plot Monte Carlo simulation results.

        Args:
            simulation_paths: Array of simulation paths
            percentiles: Percentiles to highlight
            title: Plot title
            save_path: Path to save figure
        """
        if percentiles is None:
            percentiles = [5, 25, 50, 75, 95]

        fig, ax = plt.subplots(figsize=(12, 6))

        n_simulations = simulation_paths.shape[0]
        n_days = simulation_paths.shape[1]

        # Plot sample paths
        sample_indices = np.random.choice(n_simulations, size=min(100, n_simulations), replace=False)

        for idx in sample_indices:
            ax.plot(simulation_paths[idx], alpha=0.1, color='gray', linewidth=0.5)

        # Plot percentiles
        colors = ['red', 'orange', 'green', 'orange', 'red']

        for i, pct in enumerate(percentiles):
            percentile_path = np.percentile(simulation_paths, pct, axis=0)
            ax.plot(
                percentile_path,
                linewidth=2,
                label=f'{pct}th Percentile',
                color=colors[i] if i < len(colors) else None
            )

        ax.set_xlabel('Days', fontsize=12)
        ax.set_ylabel('Portfolio Value', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    @staticmethod
    def plot_returns_distribution(
        returns: pd.Series,
        title: str = "Returns Distribution",
        save_path: Optional[str] = None,
    ):
        """
        Plot returns distribution histogram.

        Args:
            returns: Return series
            title: Plot title
            save_path: Path to save figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Histogram
        ax1.hist(returns, bins=50, alpha=0.7, edgecolor='black')
        ax1.axvline(returns.mean(), color='red', linestyle='--', linewidth=2, label='Mean')
        ax1.axvline(returns.median(), color='green', linestyle='--', linewidth=2, label='Median')
        ax1.set_xlabel('Return', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Return Distribution', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Q-Q plot
        from scipy import stats
        stats.probplot(returns, dist="norm", plot=ax2)
        ax2.set_title('Q-Q Plot (Normal Distribution)', fontsize=12)
        ax2.grid(True, alpha=0.3)

        fig.suptitle(title, fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()
