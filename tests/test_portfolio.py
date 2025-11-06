"""
Unit tests for portfolio module.
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from portfolio_optimizer.core.portfolio import Portfolio
from portfolio_optimizer.core.asset import Asset


class TestAsset:
    """Test Asset class"""

    def test_asset_creation(self):
        """Test basic asset creation"""
        asset = Asset(ticker="AAPL", name="Apple Inc.", weight=0.25)

        assert asset.ticker == "AAPL"
        assert asset.name == "Apple Inc."
        assert asset.weight == 0.25
        assert asset.asset_class == "equity"

    def test_asset_validation(self):
        """Test asset validation"""
        with pytest.raises(ValueError):
            Asset(ticker="", weight=0.5)

        with pytest.raises(ValueError):
            Asset(ticker="AAPL", weight=1.5)

    def test_historical_data(self):
        """Test setting historical data"""
        asset = Asset(ticker="AAPL")

        # Create dummy price data
        dates = pd.date_range(start='2020-01-01', end='2020-12-31', freq='D')
        prices = pd.Series(np.random.randn(len(dates)).cumsum() + 100, index=dates)

        asset.set_historical_data(prices)

        assert asset.historical_prices is not None
        assert asset.returns is not None
        assert len(asset.returns) == len(prices) - 1

    def test_expected_return(self):
        """Test expected return calculation"""
        asset = Asset(ticker="AAPL")

        dates = pd.date_range(start='2020-01-01', end='2020-12-31', freq='D')
        # Create upward trending prices
        prices = pd.Series(np.linspace(100, 110, len(dates)), index=dates)

        asset.set_historical_data(prices)

        expected_return = asset.expected_return()

        assert isinstance(expected_return, float)
        assert expected_return > 0  # Should be positive for upward trend


class TestPortfolio:
    """Test Portfolio class"""

    def test_portfolio_creation(self):
        """Test portfolio creation"""
        portfolio = Portfolio(name="Test Portfolio")

        assert portfolio.name == "Test Portfolio"
        assert len(portfolio.assets) == 0

    def test_add_asset(self):
        """Test adding assets to portfolio"""
        portfolio = Portfolio()

        asset = portfolio.add_asset("AAPL", weight=0.5)

        assert "AAPL" in portfolio
        assert asset.ticker == "AAPL"
        assert asset.weight == 0.5

    def test_add_multiple_assets(self):
        """Test adding multiple assets"""
        portfolio = Portfolio()

        tickers = ['AAPL', 'MSFT', 'GOOGL']
        weights = [0.4, 0.3, 0.3]

        assets = portfolio.add_assets(tickers, weights=weights)

        assert len(portfolio) == 3
        assert len(assets) == 3

        # Check weights sum to 1
        total_weight = sum(asset.weight for asset in portfolio.assets.values())
        assert np.isclose(total_weight, 1.0)

    def test_equal_weight(self):
        """Test equal weighting"""
        portfolio = Portfolio()

        tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
        portfolio.add_assets(tickers, equal_weight=True)

        # All weights should be 0.25
        for asset in portfolio.assets.values():
            assert np.isclose(asset.weight, 0.25)

    def test_update_weights(self):
        """Test updating weights"""
        portfolio = Portfolio()
        portfolio.add_assets(['AAPL', 'MSFT', 'GOOGL'], equal_weight=True)

        new_weights = np.array([0.5, 0.3, 0.2])
        portfolio.update_weights(new_weights)

        weights = portfolio.get_weights()
        assert np.allclose(weights, new_weights)

    def test_weights_sum_validation(self):
        """Test that weights must sum to 1"""
        portfolio = Portfolio()

        with pytest.raises(ValueError):
            portfolio.add_assets(['AAPL', 'MSFT'], weights=[0.5, 0.4])

    def test_get_returns_matrix(self):
        """Test returns matrix generation"""
        portfolio = Portfolio()
        portfolio.add_assets(['AAPL', 'MSFT'], equal_weight=True)

        # Add dummy data
        dates = pd.date_range(start='2020-01-01', end='2020-12-31', freq='D')

        for ticker in ['AAPL', 'MSFT']:
            prices = pd.Series(np.random.randn(len(dates)).cumsum() + 100, index=dates)
            portfolio[ticker].set_historical_data(prices)

        returns_matrix = portfolio.get_returns_matrix()

        assert isinstance(returns_matrix, pd.DataFrame)
        assert returns_matrix.shape[1] == 2  # Two assets
        assert 'AAPL' in returns_matrix.columns
        assert 'MSFT' in returns_matrix.columns

    def test_portfolio_metrics(self):
        """Test portfolio-level metrics"""
        portfolio = Portfolio()
        portfolio.add_assets(['AAPL', 'MSFT'], weights=[0.6, 0.4])

        # Add dummy data
        dates = pd.date_range(start='2020-01-01', end='2020-12-31', freq='D')

        for ticker in ['AAPL', 'MSFT']:
            prices = pd.Series(np.linspace(100, 110, len(dates)), index=dates)
            portfolio[ticker].set_historical_data(prices)

        # Test metrics
        expected_return = portfolio.expected_return()
        volatility = portfolio.volatility()
        sharpe = portfolio.sharpe_ratio()

        assert isinstance(expected_return, float)
        assert isinstance(volatility, float)
        assert isinstance(sharpe, float)

        assert volatility > 0
        assert expected_return > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
