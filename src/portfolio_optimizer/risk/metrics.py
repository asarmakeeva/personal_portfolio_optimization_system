"""
Risk metrics calculations for portfolio analysis.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Optional, Dict


class RiskMetrics:
    """
    Comprehensive risk metrics for portfolios and assets.
    """

    @staticmethod
    def value_at_risk(
        returns: pd.Series,
        confidence: float = 0.95,
        method: str = "historical",
    ) -> float:
        """
        Calculate Value at Risk (VaR).

        VaR is the maximum loss not exceeded with a given confidence level.

        Args:
            returns: Return series
            confidence: Confidence level (0.90, 0.95, 0.99)
            method: Calculation method ('historical', 'parametric', 'cornish-fisher')

        Returns:
            VaR as a positive percentage
        """
        if method == "historical":
            # Historical VaR: empirical quantile
            var = -np.percentile(returns, (1 - confidence) * 100)

        elif method == "parametric":
            # Parametric VaR: assumes normal distribution
            mean = returns.mean()
            std = returns.std()
            var = -(mean + std * stats.norm.ppf(1 - confidence))

        elif method == "cornish-fisher":
            # Cornish-Fisher VaR: accounts for skewness and kurtosis
            mean = returns.mean()
            std = returns.std()
            skew = returns.skew()
            kurt = returns.kurtosis()

            z = stats.norm.ppf(1 - confidence)

            # Cornish-Fisher expansion
            cf_z = (z +
                    (z**2 - 1) * skew / 6 +
                    (z**3 - 3*z) * kurt / 24 -
                    (2*z**3 - 5*z) * skew**2 / 36)

            var = -(mean + std * cf_z)

        else:
            raise ValueError(f"Unknown VaR method: {method}")

        return float(var)

    @staticmethod
    def conditional_var(
        returns: pd.Series,
        confidence: float = 0.95,
        method: str = "historical",
    ) -> float:
        """
        Calculate Conditional Value at Risk (CVaR / Expected Shortfall).

        CVaR is the expected loss given that the loss exceeds VaR.

        Args:
            returns: Return series
            confidence: Confidence level
            method: Calculation method ('historical', 'parametric')

        Returns:
            CVaR as a positive percentage
        """
        if method == "historical":
            # Historical CVaR: mean of returns below VaR
            var_threshold = -RiskMetrics.value_at_risk(returns, confidence, "historical")
            cvar = -returns[returns <= var_threshold].mean()

        elif method == "parametric":
            # Parametric CVaR: analytical formula for normal distribution
            mean = returns.mean()
            std = returns.std()
            z = stats.norm.ppf(1 - confidence)

            cvar = -(mean - std * stats.norm.pdf(z) / (1 - confidence))

        else:
            raise ValueError(f"Unknown CVaR method: {method}")

        return float(cvar)

    @staticmethod
    def sharpe_ratio(
        returns: pd.Series,
        risk_free_rate: float = 0.02,
        periods_per_year: int = 252,
    ) -> float:
        """
        Calculate Sharpe ratio.

        Args:
            returns: Return series
            risk_free_rate: Annual risk-free rate
            periods_per_year: Number of periods per year (252 for daily)

        Returns:
            Sharpe ratio
        """
        excess_returns = returns - risk_free_rate / periods_per_year
        return float(np.sqrt(periods_per_year) * excess_returns.mean() / excess_returns.std())

    @staticmethod
    def sortino_ratio(
        returns: pd.Series,
        risk_free_rate: float = 0.02,
        periods_per_year: int = 252,
    ) -> float:
        """
        Calculate Sortino ratio (focuses on downside deviation).

        Args:
            returns: Return series
            risk_free_rate: Annual risk-free rate
            periods_per_year: Number of periods per year

        Returns:
            Sortino ratio
        """
        excess_returns = returns - risk_free_rate / periods_per_year

        # Downside deviation (only negative returns)
        downside_returns = excess_returns[excess_returns < 0]

        if len(downside_returns) == 0:
            return float('inf')

        downside_std = np.sqrt(np.mean(downside_returns ** 2))

        return float(np.sqrt(periods_per_year) * excess_returns.mean() / downside_std)

    @staticmethod
    def calmar_ratio(
        returns: pd.Series,
        periods_per_year: int = 252,
    ) -> float:
        """
        Calculate Calmar ratio (return / max drawdown).

        Args:
            returns: Return series
            periods_per_year: Number of periods per year

        Returns:
            Calmar ratio
        """
        annual_return = returns.mean() * periods_per_year
        max_dd = RiskMetrics.maximum_drawdown(returns)

        if max_dd == 0:
            return float('inf')

        return float(annual_return / max_dd)

    @staticmethod
    def maximum_drawdown(returns: pd.Series) -> float:
        """
        Calculate maximum drawdown.

        Args:
            returns: Return series

        Returns:
            Maximum drawdown as a positive percentage
        """
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max

        return abs(float(drawdown.min()))

    @staticmethod
    def drawdown_duration(returns: pd.Series) -> int:
        """
        Calculate maximum drawdown duration in periods.

        Args:
            returns: Return series

        Returns:
            Maximum drawdown duration
        """
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max

        # Find drawdown periods
        is_drawdown = drawdown < 0
        drawdown_periods = []
        current_duration = 0

        for in_dd in is_drawdown:
            if in_dd:
                current_duration += 1
            else:
                if current_duration > 0:
                    drawdown_periods.append(current_duration)
                    current_duration = 0

        if current_duration > 0:
            drawdown_periods.append(current_duration)

        return max(drawdown_periods) if drawdown_periods else 0

    @staticmethod
    def omega_ratio(
        returns: pd.Series,
        threshold: float = 0.0,
    ) -> float:
        """
        Calculate Omega ratio.

        Omega = probability-weighted gains / probability-weighted losses

        Args:
            returns: Return series
            threshold: Return threshold (default 0)

        Returns:
            Omega ratio
        """
        excess = returns - threshold

        gains = excess[excess > 0].sum()
        losses = -excess[excess < 0].sum()

        if losses == 0:
            return float('inf')

        return float(gains / losses)

    @staticmethod
    def tail_ratio(returns: pd.Series) -> float:
        """
        Calculate tail ratio (95th percentile / 5th percentile).

        Args:
            returns: Return series

        Returns:
            Tail ratio
        """
        right_tail = np.percentile(returns, 95)
        left_tail = np.percentile(returns, 5)

        return float(abs(right_tail / left_tail)) if left_tail != 0 else float('inf')

    @staticmethod
    def information_ratio(
        returns: pd.Series,
        benchmark_returns: pd.Series,
    ) -> float:
        """
        Calculate Information ratio (active return / tracking error).

        Args:
            returns: Portfolio return series
            benchmark_returns: Benchmark return series

        Returns:
            Information ratio
        """
        active_returns = returns - benchmark_returns
        tracking_error = active_returns.std()

        if tracking_error == 0:
            return float('inf') if active_returns.mean() > 0 else float('-inf')

        return float(active_returns.mean() / tracking_error)

    @staticmethod
    def beta(
        returns: pd.Series,
        market_returns: pd.Series,
    ) -> float:
        """
        Calculate beta (systematic risk).

        Args:
            returns: Asset/portfolio return series
            market_returns: Market return series

        Returns:
            Beta coefficient
        """
        # Align series
        aligned_returns = returns.align(market_returns, join='inner')
        returns_aligned = aligned_returns[0]
        market_aligned = aligned_returns[1]

        covariance = np.cov(returns_aligned, market_aligned)[0, 1]
        market_variance = np.var(market_aligned)

        return float(covariance / market_variance) if market_variance > 0 else 0.0

    @staticmethod
    def alpha(
        returns: pd.Series,
        market_returns: pd.Series,
        risk_free_rate: float = 0.02,
        periods_per_year: int = 252,
    ) -> float:
        """
        Calculate Jensen's alpha.

        Args:
            returns: Portfolio return series
            market_returns: Market return series
            risk_free_rate: Annual risk-free rate
            periods_per_year: Number of periods per year

        Returns:
            Alpha (annualized)
        """
        beta_coef = RiskMetrics.beta(returns, market_returns)

        rf_per_period = risk_free_rate / periods_per_year

        # Calculate expected return using CAPM
        expected_return = rf_per_period + beta_coef * (market_returns.mean() - rf_per_period)

        # Alpha is the excess return above CAPM prediction
        alpha_val = returns.mean() - expected_return

        # Annualize
        return float(alpha_val * periods_per_year)

    @staticmethod
    def downside_deviation(
        returns: pd.Series,
        target: float = 0.0,
    ) -> float:
        """
        Calculate downside deviation.

        Args:
            returns: Return series
            target: Target return threshold

        Returns:
            Annualized downside deviation
        """
        downside_returns = returns[returns < target]

        if len(downside_returns) == 0:
            return 0.0

        downside_var = np.mean((downside_returns - target) ** 2)

        return float(np.sqrt(downside_var * 252))

    @staticmethod
    def skewness(returns: pd.Series) -> float:
        """Calculate returns skewness."""
        return float(returns.skew())

    @staticmethod
    def kurtosis(returns: pd.Series) -> float:
        """Calculate returns kurtosis (excess kurtosis)."""
        return float(returns.kurtosis())

    @staticmethod
    def comprehensive_metrics(
        returns: pd.Series,
        risk_free_rate: float = 0.02,
        confidence: float = 0.95,
        benchmark_returns: Optional[pd.Series] = None,
    ) -> Dict[str, float]:
        """
        Calculate comprehensive set of risk metrics.

        Args:
            returns: Return series
            risk_free_rate: Annual risk-free rate
            confidence: Confidence level for VaR/CVaR
            benchmark_returns: Optional benchmark for relative metrics

        Returns:
            Dictionary of all risk metrics
        """
        metrics = {
            'annualized_return': float(returns.mean() * 252),
            'annualized_volatility': float(returns.std() * np.sqrt(252)),
            'sharpe_ratio': RiskMetrics.sharpe_ratio(returns, risk_free_rate),
            'sortino_ratio': RiskMetrics.sortino_ratio(returns, risk_free_rate),
            'calmar_ratio': RiskMetrics.calmar_ratio(returns),
            'max_drawdown': RiskMetrics.maximum_drawdown(returns),
            'var_historical': RiskMetrics.value_at_risk(returns, confidence, 'historical'),
            'var_parametric': RiskMetrics.value_at_risk(returns, confidence, 'parametric'),
            'cvar_historical': RiskMetrics.conditional_var(returns, confidence, 'historical'),
            'cvar_parametric': RiskMetrics.conditional_var(returns, confidence, 'parametric'),
            'omega_ratio': RiskMetrics.omega_ratio(returns),
            'tail_ratio': RiskMetrics.tail_ratio(returns),
            'skewness': RiskMetrics.skewness(returns),
            'kurtosis': RiskMetrics.kurtosis(returns),
            'downside_deviation': RiskMetrics.downside_deviation(returns),
        }

        # Add benchmark-relative metrics if provided
        if benchmark_returns is not None:
            metrics['beta'] = RiskMetrics.beta(returns, benchmark_returns)
            metrics['alpha'] = RiskMetrics.alpha(returns, benchmark_returns, risk_free_rate)
            metrics['information_ratio'] = RiskMetrics.information_ratio(returns, benchmark_returns)

        return metrics
