"""
Portfolio class for managing a collection of assets.
"""

from typing import List, Dict, Optional, Union
import numpy as np
import pandas as pd
from datetime import datetime

from portfolio_optimizer.core.asset import Asset


class Portfolio:
    """
    Represents a portfolio of financial assets.

    Manages a collection of assets, their weights, and provides portfolio-level analytics.
    """

    def __init__(self, name: str = "Portfolio", initial_value: float = 100000.0):
        """
        Initialize portfolio.

        Args:
            name: Portfolio name
            initial_value: Initial portfolio value in currency
        """
        self.name = name
        self.initial_value = initial_value
        self.assets: Dict[str, Asset] = {}
        self._returns_cache: Optional[pd.DataFrame] = None
        self._covariance_cache: Optional[np.ndarray] = None

    def add_asset(
        self,
        ticker: str,
        weight: float = 0.0,
        name: Optional[str] = None,
        asset_class: str = "equity",
        sector: Optional[str] = None,
    ) -> Asset:
        """
        Add an asset to the portfolio.

        Args:
            ticker: Asset ticker symbol
            weight: Portfolio weight (0 to 1)
            name: Asset name
            asset_class: Asset class
            sector: Sector classification

        Returns:
            Created Asset object
        """
        if ticker in self.assets:
            raise ValueError(f"Asset {ticker} already exists in portfolio")

        asset = Asset(
            ticker=ticker,
            name=name,
            weight=weight,
            asset_class=asset_class,
            sector=sector,
        )

        self.assets[ticker] = asset
        self._invalidate_cache()

        return asset

    def add_assets(
        self,
        tickers: List[str],
        weights: Optional[List[float]] = None,
        equal_weight: bool = True,
    ) -> List[Asset]:
        """
        Add multiple assets to portfolio.

        Args:
            tickers: List of ticker symbols
            weights: List of weights (must sum to 1)
            equal_weight: If True and weights not provided, use equal weighting

        Returns:
            List of created Asset objects
        """
        if weights is None:
            if equal_weight:
                weights = [1.0 / len(tickers)] * len(tickers)
            else:
                weights = [0.0] * len(tickers)

        if len(tickers) != len(weights):
            raise ValueError("Number of tickers must match number of weights")

        if not np.isclose(sum(weights), 1.0, atol=1e-6):
            raise ValueError(f"Weights must sum to 1.0, got {sum(weights):.6f}")

        assets = []
        for ticker, weight in zip(tickers, weights):
            asset = self.add_asset(ticker, weight)
            assets.append(asset)

        return assets

    def remove_asset(self, ticker: str) -> None:
        """Remove an asset from the portfolio."""
        if ticker not in self.assets:
            raise ValueError(f"Asset {ticker} not found in portfolio")

        del self.assets[ticker]
        self._invalidate_cache()

    def update_weights(self, weights: Union[Dict[str, float], np.ndarray, List[float]]) -> None:
        """
        Update portfolio weights.

        Args:
            weights: Dictionary mapping tickers to weights, or array of weights
        """
        if isinstance(weights, dict):
            for ticker, weight in weights.items():
                if ticker not in self.assets:
                    raise ValueError(f"Asset {ticker} not found in portfolio")
                self.assets[ticker].weight = weight
        else:
            if len(weights) != len(self.assets):
                raise ValueError("Number of weights must match number of assets")

            for asset, weight in zip(self.assets.values(), weights):
                asset.weight = weight

        # Validate weights sum to 1
        total_weight = sum(asset.weight for asset in self.assets.values())
        if not np.isclose(total_weight, 1.0, atol=1e-6):
            raise ValueError(f"Weights must sum to 1.0, got {total_weight:.6f}")

        self._invalidate_cache()

    def get_weights(self) -> np.ndarray:
        """Get portfolio weights as numpy array."""
        return np.array([asset.weight for asset in self.assets.values()])

    def get_tickers(self) -> List[str]:
        """Get list of tickers in portfolio."""
        return list(self.assets.keys())

    def get_returns_matrix(self) -> pd.DataFrame:
        """
        Get returns matrix for all assets.

        Returns:
            DataFrame with returns for each asset (columns = tickers)
        """
        if self._returns_cache is not None:
            return self._returns_cache

        if not self.assets:
            raise ValueError("Portfolio has no assets")

        # Check if all assets have returns data
        for ticker, asset in self.assets.items():
            if asset.returns is None:
                raise ValueError(f"Asset {ticker} has no returns data")

        # Combine returns into a DataFrame
        returns_dict = {ticker: asset.returns for ticker, asset in self.assets.items()}
        returns_df = pd.DataFrame(returns_dict)

        # Drop rows with any NaN values
        returns_df = returns_df.dropna()

        self._returns_cache = returns_df
        return returns_df

    def get_covariance_matrix(self) -> np.ndarray:
        """
        Calculate covariance matrix of asset returns.

        Returns:
            Annualized covariance matrix
        """
        if self._covariance_cache is not None:
            return self._covariance_cache

        returns = self.get_returns_matrix()
        # Annualize covariance matrix
        cov_matrix = returns.cov().values * 252

        self._covariance_cache = cov_matrix
        return cov_matrix

    def get_correlation_matrix(self) -> np.ndarray:
        """
        Calculate correlation matrix of asset returns.

        Returns:
            Correlation matrix
        """
        returns = self.get_returns_matrix()
        return returns.corr().values

    def expected_return(self) -> float:
        """
        Calculate portfolio expected return.

        Returns:
            Annualized expected return
        """
        weights = self.get_weights()
        asset_returns = np.array([asset.expected_return() for asset in self.assets.values()])

        return float(np.dot(weights, asset_returns))

    def volatility(self) -> float:
        """
        Calculate portfolio volatility.

        Returns:
            Annualized portfolio volatility
        """
        weights = self.get_weights()
        cov_matrix = self.get_covariance_matrix()

        portfolio_variance = np.dot(weights, np.dot(cov_matrix, weights))
        return float(np.sqrt(portfolio_variance))

    def sharpe_ratio(self, risk_free_rate: float = 0.02) -> float:
        """
        Calculate portfolio Sharpe ratio.

        Args:
            risk_free_rate: Annual risk-free rate

        Returns:
            Sharpe ratio
        """
        excess_return = self.expected_return() - risk_free_rate
        return excess_return / self.volatility()

    def portfolio_returns(self) -> pd.Series:
        """
        Calculate portfolio returns over time.

        Returns:
            Time series of portfolio returns
        """
        returns_matrix = self.get_returns_matrix()
        weights = self.get_weights()

        return (returns_matrix * weights).sum(axis=1)

    def cumulative_returns(self) -> pd.Series:
        """
        Calculate cumulative portfolio returns.

        Returns:
            Time series of cumulative returns
        """
        portfolio_rets = self.portfolio_returns()
        return (1 + portfolio_rets).cumprod() - 1

    def max_drawdown(self) -> float:
        """
        Calculate maximum drawdown.

        Returns:
            Maximum drawdown as positive percentage
        """
        cumulative = 1 + self.cumulative_returns()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max

        return abs(float(drawdown.min()))

    def diversification_ratio(self) -> float:
        """
        Calculate diversification ratio.

        DR = (sum of weighted volatilities) / (portfolio volatility)

        Returns:
            Diversification ratio (> 1 indicates diversification benefit)
        """
        weights = self.get_weights()
        individual_vols = np.array([asset.volatility() for asset in self.assets.values()])

        weighted_vol_sum = np.dot(weights, individual_vols)
        portfolio_vol = self.volatility()

        return weighted_vol_sum / portfolio_vol

    def concentration_metrics(self) -> Dict[str, float]:
        """
        Calculate portfolio concentration metrics.

        Returns:
            Dictionary with concentration metrics
        """
        weights = self.get_weights()

        # Herfindahl-Hirschman Index
        hhi = np.sum(weights ** 2)

        # Effective number of assets
        n_effective = 1 / hhi if hhi > 0 else 0

        # Gini coefficient
        n = len(weights)
        sorted_weights = np.sort(weights)
        index = np.arange(1, n + 1)
        gini = (2 * np.sum(index * sorted_weights)) / (n * np.sum(sorted_weights)) - (n + 1) / n

        return {
            "hhi": float(hhi),
            "effective_n_assets": float(n_effective),
            "gini_coefficient": float(gini),
        }

    def summary_stats(self, risk_free_rate: float = 0.02) -> Dict[str, float]:
        """
        Get comprehensive portfolio statistics.

        Args:
            risk_free_rate: Annual risk-free rate

        Returns:
            Dictionary of portfolio metrics
        """
        concentration = self.concentration_metrics()

        return {
            "n_assets": len(self.assets),
            "expected_return": self.expected_return(),
            "volatility": self.volatility(),
            "sharpe_ratio": self.sharpe_ratio(risk_free_rate),
            "max_drawdown": self.max_drawdown(),
            "diversification_ratio": self.diversification_ratio(),
            **concentration,
        }

    def _invalidate_cache(self) -> None:
        """Invalidate cached calculations."""
        self._returns_cache = None
        self._covariance_cache = None

    def __len__(self) -> int:
        return len(self.assets)

    def __contains__(self, ticker: str) -> bool:
        return ticker in self.assets

    def __getitem__(self, ticker: str) -> Asset:
        return self.assets[ticker]

    def __repr__(self) -> str:
        return f"Portfolio(name='{self.name}', n_assets={len(self.assets)})"

    def __str__(self) -> str:
        lines = [f"Portfolio: {self.name}"]
        lines.append(f"Assets: {len(self.assets)}")

        if self.assets:
            lines.append("\nAllocations:")
            for ticker, asset in self.assets.items():
                lines.append(f"  {ticker}: {asset.weight:.2%}")

        return "\n".join(lines)
