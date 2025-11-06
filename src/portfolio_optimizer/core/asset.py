"""
Asset class representing a financial instrument in the portfolio.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any
import numpy as np
import pandas as pd


@dataclass
class Asset:
    """
    Represents a financial asset with its properties and historical data.

    Attributes:
        ticker: Asset ticker symbol (e.g., 'AAPL', 'MSFT')
        name: Full name of the asset
        asset_class: Asset class (equity, bond, commodity, etc.)
        sector: Sector classification
        weight: Current weight in portfolio (0 to 1)
        historical_prices: Historical price data
        returns: Historical returns
        metadata: Additional metadata
    """

    ticker: str
    name: Optional[str] = None
    asset_class: str = "equity"
    sector: Optional[str] = None
    weight: float = 0.0
    historical_prices: Optional[pd.Series] = None
    returns: Optional[pd.Series] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate asset data."""
        if not self.ticker:
            raise ValueError("Asset ticker cannot be empty")

        if not 0 <= self.weight <= 1:
            raise ValueError(f"Asset weight must be between 0 and 1, got {self.weight}")

        if self.name is None:
            self.name = self.ticker

    def set_historical_data(self, prices: pd.Series) -> None:
        """
        Set historical price data and compute returns.

        Args:
            prices: Historical price series with datetime index
        """
        if not isinstance(prices, pd.Series):
            raise TypeError("Prices must be a pandas Series")

        if not isinstance(prices.index, pd.DatetimeIndex):
            raise TypeError("Price series must have DatetimeIndex")

        self.historical_prices = prices.sort_index()
        self.returns = self.historical_prices.pct_change().dropna()

    def get_returns(self, period: Optional[str] = None) -> pd.Series:
        """
        Get historical returns for the asset.

        Args:
            period: Time period ('1M', '3M', '1Y', etc.)

        Returns:
            Historical returns series
        """
        if self.returns is None:
            raise ValueError(f"No historical data available for {self.ticker}")

        if period is None:
            return self.returns

        # Filter by period
        end_date = self.returns.index[-1]
        period_days = self._parse_period(period)
        start_date = end_date - pd.Timedelta(days=period_days)

        return self.returns[self.returns.index >= start_date]

    def expected_return(self, method: str = "historical") -> float:
        """
        Calculate expected return.

        Args:
            method: Calculation method ('historical', 'capm')

        Returns:
            Annualized expected return
        """
        if self.returns is None or len(self.returns) == 0:
            raise ValueError(f"No return data available for {self.ticker}")

        if method == "historical":
            # Annualized mean return
            return float(self.returns.mean() * 252)
        else:
            raise ValueError(f"Unknown method: {method}")

    def volatility(self) -> float:
        """
        Calculate annualized volatility (standard deviation of returns).

        Returns:
            Annualized volatility
        """
        if self.returns is None or len(self.returns) == 0:
            raise ValueError(f"No return data available for {self.ticker}")

        return float(self.returns.std() * np.sqrt(252))

    def sharpe_ratio(self, risk_free_rate: float = 0.02) -> float:
        """
        Calculate Sharpe ratio.

        Args:
            risk_free_rate: Annual risk-free rate

        Returns:
            Sharpe ratio
        """
        excess_return = self.expected_return() - risk_free_rate
        return excess_return / self.volatility()

    def max_drawdown(self) -> float:
        """
        Calculate maximum drawdown.

        Returns:
            Maximum drawdown as a positive percentage
        """
        if self.historical_prices is None or len(self.historical_prices) == 0:
            raise ValueError(f"No price data available for {self.ticker}")

        cumulative = (1 + self.returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max

        return abs(float(drawdown.min()))

    def summary_stats(self, risk_free_rate: float = 0.02) -> Dict[str, float]:
        """
        Get comprehensive summary statistics.

        Args:
            risk_free_rate: Annual risk-free rate

        Returns:
            Dictionary of statistics
        """
        return {
            "ticker": self.ticker,
            "expected_return": self.expected_return(),
            "volatility": self.volatility(),
            "sharpe_ratio": self.sharpe_ratio(risk_free_rate),
            "max_drawdown": self.max_drawdown(),
            "skewness": float(self.returns.skew()),
            "kurtosis": float(self.returns.kurtosis()),
            "weight": self.weight,
        }

    @staticmethod
    def _parse_period(period: str) -> int:
        """Parse period string to days."""
        period = period.upper()

        if period.endswith('D'):
            return int(period[:-1])
        elif period.endswith('W'):
            return int(period[:-1]) * 7
        elif period.endswith('M'):
            return int(period[:-1]) * 30
        elif period.endswith('Y'):
            return int(period[:-1]) * 365
        else:
            raise ValueError(f"Invalid period format: {period}")

    def __repr__(self) -> str:
        return f"Asset(ticker='{self.ticker}', weight={self.weight:.2%}, class='{self.asset_class}')"

    def __str__(self) -> str:
        return f"{self.ticker} ({self.name}): {self.weight:.2%}"
