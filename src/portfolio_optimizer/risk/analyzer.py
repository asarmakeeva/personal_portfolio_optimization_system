"""
Risk analyzer for portfolios.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict
from portfolio_optimizer.core.portfolio import Portfolio
from portfolio_optimizer.risk.metrics import RiskMetrics


class RiskAnalyzer:
    """
    Comprehensive risk analysis for portfolios.
    """

    def __init__(
        self,
        portfolio: Portfolio,
        risk_free_rate: float = 0.02,
        benchmark_returns: Optional[pd.Series] = None,
    ):
        """
        Initialize risk analyzer.

        Args:
            portfolio: Portfolio object with historical data
            risk_free_rate: Annual risk-free rate
            benchmark_returns: Optional benchmark returns for relative metrics
        """
        self.portfolio = portfolio
        self.risk_free_rate = risk_free_rate
        self.benchmark_returns = benchmark_returns

    def value_at_risk(
        self,
        confidence: float = 0.95,
        method: str = "historical",
        time_horizon: int = 1,
    ) -> float:
        """
        Calculate portfolio Value at Risk.

        Args:
            confidence: Confidence level
            method: Calculation method
            time_horizon: Time horizon in days

        Returns:
            VaR as positive percentage
        """
        returns = self.portfolio.portfolio_returns()

        var = RiskMetrics.value_at_risk(returns, confidence, method)

        # Scale to time horizon if needed
        if time_horizon > 1:
            var = var * np.sqrt(time_horizon)

        return var

    def conditional_var(
        self,
        confidence: float = 0.95,
        method: str = "historical",
        time_horizon: int = 1,
    ) -> float:
        """
        Calculate portfolio Conditional Value at Risk (CVaR/ES).

        Args:
            confidence: Confidence level
            method: Calculation method
            time_horizon: Time horizon in days

        Returns:
            CVaR as positive percentage
        """
        returns = self.portfolio.portfolio_returns()

        cvar = RiskMetrics.conditional_var(returns, confidence, method)

        # Scale to time horizon
        if time_horizon > 1:
            cvar = cvar * np.sqrt(time_horizon)

        return cvar

    def sharpe_ratio(self) -> float:
        """Calculate portfolio Sharpe ratio."""
        returns = self.portfolio.portfolio_returns()
        return RiskMetrics.sharpe_ratio(returns, self.risk_free_rate)

    def sortino_ratio(self) -> float:
        """Calculate portfolio Sortino ratio."""
        returns = self.portfolio.portfolio_returns()
        return RiskMetrics.sortino_ratio(returns, self.risk_free_rate)

    def calmar_ratio(self) -> float:
        """Calculate portfolio Calmar ratio."""
        returns = self.portfolio.portfolio_returns()
        return RiskMetrics.calmar_ratio(returns)

    def maximum_drawdown(self) -> float:
        """Calculate portfolio maximum drawdown."""
        return self.portfolio.max_drawdown()

    def comprehensive_analysis(
        self,
        confidence: float = 0.95,
    ) -> Dict[str, float]:
        """
        Perform comprehensive risk analysis.

        Args:
            confidence: Confidence level for VaR/CVaR

        Returns:
            Dictionary with all risk metrics
        """
        returns = self.portfolio.portfolio_returns()

        metrics = RiskMetrics.comprehensive_metrics(
            returns=returns,
            risk_free_rate=self.risk_free_rate,
            confidence=confidence,
            benchmark_returns=self.benchmark_returns,
        )

        # Add portfolio-specific metrics
        metrics['diversification_ratio'] = self.portfolio.diversification_ratio()
        metrics['concentration_hhi'] = self.portfolio.concentration_metrics()['hhi']
        metrics['effective_n_assets'] = self.portfolio.concentration_metrics()['effective_n_assets']

        return metrics

    def asset_risk_contributions(self) -> pd.DataFrame:
        """
        Calculate each asset's contribution to portfolio risk.

        Returns:
            DataFrame with risk contributions for each asset
        """
        weights = self.portfolio.get_weights()
        cov_matrix = self.portfolio.get_covariance_matrix()
        tickers = self.portfolio.get_tickers()

        # Portfolio volatility
        portfolio_vol = self.portfolio.volatility()

        if portfolio_vol < 1e-10:
            return pd.DataFrame({
                'ticker': tickers,
                'weight': weights,
                'marginal_contrib': 0.0,
                'risk_contrib': 0.0,
                'risk_contrib_pct': 0.0,
            })

        # Marginal contribution to risk
        marginal_contrib = np.dot(cov_matrix, weights) / portfolio_vol

        # Total contribution to risk
        risk_contrib = weights * marginal_contrib

        # As percentage
        risk_contrib_pct = risk_contrib / risk_contrib.sum()

        return pd.DataFrame({
            'ticker': tickers,
            'weight': weights,
            'marginal_contrib': marginal_contrib,
            'risk_contrib': risk_contrib,
            'risk_contrib_pct': risk_contrib_pct,
        })

    def asset_return_contributions(self) -> pd.DataFrame:
        """
        Calculate each asset's contribution to portfolio return.

        Returns:
            DataFrame with return contributions
        """
        weights = self.portfolio.get_weights()
        tickers = self.portfolio.get_tickers()

        asset_returns = np.array([
            asset.expected_return() for asset in self.portfolio.assets.values()
        ])

        return_contrib = weights * asset_returns
        return_contrib_pct = return_contrib / return_contrib.sum()

        return pd.DataFrame({
            'ticker': tickers,
            'weight': weights,
            'expected_return': asset_returns,
            'return_contrib': return_contrib,
            'return_contrib_pct': return_contrib_pct,
        })

    def correlation_analysis(self) -> Dict:
        """
        Analyze asset correlations.

        Returns:
            Dictionary with correlation matrix and statistics
        """
        corr_matrix = self.portfolio.get_correlation_matrix()
        tickers = self.portfolio.get_tickers()

        # Create DataFrame
        corr_df = pd.DataFrame(corr_matrix, index=tickers, columns=tickers)

        # Calculate average correlations
        # Extract upper triangle (excluding diagonal)
        upper_triangle = np.triu(corr_matrix, k=1)
        correlations = upper_triangle[upper_triangle != 0]

        return {
            'correlation_matrix': corr_df,
            'mean_correlation': float(correlations.mean()),
            'median_correlation': float(np.median(correlations)),
            'min_correlation': float(correlations.min()),
            'max_correlation': float(correlations.max()),
        }

    def stress_test(
        self,
        scenarios: Dict[str, Dict[str, float]],
    ) -> pd.DataFrame:
        """
        Perform stress testing with custom scenarios.

        Args:
            scenarios: Dictionary of scenarios, each mapping ticker to return

        Returns:
            DataFrame with stress test results
        """
        results = []

        for scenario_name, ticker_returns in scenarios.items():
            # Calculate portfolio return for this scenario
            portfolio_return = 0.0

            for ticker, asset in self.portfolio.assets.items():
                if ticker in ticker_returns:
                    portfolio_return += asset.weight * ticker_returns[ticker]

            results.append({
                'scenario': scenario_name,
                'portfolio_return': portfolio_return,
            })

        return pd.DataFrame(results)

    def factor_exposure(
        self,
        factor_returns: pd.DataFrame,
    ) -> Dict[str, float]:
        """
        Calculate portfolio exposure to risk factors.

        Args:
            factor_returns: DataFrame with factor returns (columns = factors)

        Returns:
            Dictionary mapping factor names to exposures (betas)
        """
        portfolio_returns = self.portfolio.portfolio_returns()

        exposures = {}

        for factor in factor_returns.columns:
            # Align returns
            aligned = portfolio_returns.align(factor_returns[factor], join='inner')
            port_ret = aligned[0]
            factor_ret = aligned[1]

            # Calculate beta
            if len(port_ret) > 0 and factor_ret.std() > 0:
                exposures[factor] = float(RiskMetrics.beta(port_ret, factor_ret))
            else:
                exposures[factor] = 0.0

        return exposures

    def rolling_metrics(
        self,
        window: int = 252,
    ) -> pd.DataFrame:
        """
        Calculate rolling risk metrics.

        Args:
            window: Rolling window size in days

        Returns:
            DataFrame with rolling metrics
        """
        returns = self.portfolio.portfolio_returns()

        rolling_return = returns.rolling(window=window).mean() * 252
        rolling_vol = returns.rolling(window=window).std() * np.sqrt(252)
        rolling_sharpe = (rolling_return - self.risk_free_rate) / rolling_vol

        return pd.DataFrame({
            'annualized_return': rolling_return,
            'annualized_volatility': rolling_vol,
            'sharpe_ratio': rolling_sharpe,
        })

    def downside_risk(self, target: float = 0.0) -> Dict[str, float]:
        """
        Calculate downside risk metrics.

        Args:
            target: Target return threshold

        Returns:
            Dictionary with downside metrics
        """
        returns = self.portfolio.portfolio_returns()

        downside_returns = returns[returns < target]

        return {
            'downside_deviation': RiskMetrics.downside_deviation(returns, target),
            'downside_frequency': float(len(downside_returns) / len(returns)),
            'average_downside_return': float(downside_returns.mean() * 252) if len(downside_returns) > 0 else 0.0,
            'worst_return': float(returns.min()),
            'worst_month': float(returns.resample('M').sum().min()) if len(returns) > 30 else float(returns.min()),
        }
