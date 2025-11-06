"""
Data fetcher for retrieving market data from various sources.
"""

import os
import pickle
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional, Union
import pandas as pd
import numpy as np
import yfinance as yf
from portfolio_optimizer.core.portfolio import Portfolio


class DataFetcher:
    """
    Fetches market data from multiple sources with caching support.
    """

    def __init__(
        self,
        source: str = "yahoo",
        cache_dir: Optional[str] = None,
        use_cache: bool = True,
    ):
        """
        Initialize data fetcher.

        Args:
            source: Data source ('yahoo', 'csv', 'alpha_vantage')
            cache_dir: Directory for caching data
            use_cache: Whether to use cached data
        """
        self.source = source
        self.use_cache = use_cache

        if cache_dir is None:
            cache_dir = os.path.join(os.getcwd(), "data", "cache")

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch_prices(
        self,
        tickers: Union[str, List[str]],
        start_date: Optional[Union[str, datetime]] = None,
        end_date: Optional[Union[str, datetime]] = None,
        period: str = "5y",
    ) -> pd.DataFrame:
        """
        Fetch historical price data for tickers.

        Args:
            tickers: Ticker symbol(s)
            start_date: Start date
            end_date: End date
            period: Period if dates not specified ('1mo', '3mo', '1y', '5y', 'max')

        Returns:
            DataFrame with adjusted close prices (columns = tickers)
        """
        if isinstance(tickers, str):
            tickers = [tickers]

        # Check cache first
        cache_key = self._get_cache_key(tickers, start_date, end_date, period)

        if self.use_cache:
            cached_data = self._load_from_cache(cache_key)
            if cached_data is not None:
                return cached_data

        # Fetch data based on source
        if self.source == "yahoo":
            data = self._fetch_from_yahoo(tickers, start_date, end_date, period)
        elif self.source == "csv":
            data = self._fetch_from_csv(tickers)
        else:
            raise ValueError(f"Unsupported data source: {self.source}")

        # Validate and clean data
        data = self._clean_data(data)

        # Cache the data
        if self.use_cache:
            self._save_to_cache(cache_key, data)

        return data

    def fetch_for_portfolio(
        self,
        portfolio: Portfolio,
        start_date: Optional[Union[str, datetime]] = None,
        end_date: Optional[Union[str, datetime]] = None,
        period: str = "5y",
    ) -> None:
        """
        Fetch and set historical data for all assets in portfolio.

        Args:
            portfolio: Portfolio object
            start_date: Start date
            end_date: End date
            period: Period if dates not specified
        """
        tickers = portfolio.get_tickers()

        if not tickers:
            raise ValueError("Portfolio has no assets")

        # Fetch price data
        prices = self.fetch_prices(tickers, start_date, end_date, period)

        # Set historical data for each asset
        for ticker in tickers:
            if ticker in prices.columns:
                portfolio[ticker].set_historical_data(prices[ticker])
            else:
                print(f"Warning: No data available for {ticker}")

    def _fetch_from_yahoo(
        self,
        tickers: List[str],
        start_date: Optional[Union[str, datetime]],
        end_date: Optional[Union[str, datetime]],
        period: str,
    ) -> pd.DataFrame:
        """Fetch data from Yahoo Finance."""
        try:
            if start_date is not None and end_date is not None:
                data = yf.download(
                    tickers,
                    start=start_date,
                    end=end_date,
                    progress=False,
                    group_by='ticker',
                )
            else:
                data = yf.download(
                    tickers,
                    period=period,
                    progress=False,
                    group_by='ticker',
                )

            # Extract adjusted close prices
            if len(tickers) == 1:
                # Single ticker
                if isinstance(data, pd.DataFrame) and 'Adj Close' in data.columns:
                    prices = data['Adj Close'].to_frame(name=tickers[0])
                else:
                    prices = data.to_frame(name=tickers[0])
            else:
                # Multiple tickers
                prices = pd.DataFrame()

                for ticker in tickers:
                    if ticker in data.columns.get_level_values(0):
                        ticker_data = data[ticker]
                        if 'Adj Close' in ticker_data.columns:
                            prices[ticker] = ticker_data['Adj Close']
                        elif 'Close' in ticker_data.columns:
                            prices[ticker] = ticker_data['Close']
                    else:
                        # Try single-level columns (fallback)
                        if 'Adj Close' in data.columns:
                            prices = data[['Adj Close']].copy()
                            prices.columns = tickers

            return prices

        except Exception as e:
            raise RuntimeError(f"Failed to fetch data from Yahoo Finance: {str(e)}")

    def _fetch_from_csv(self, tickers: List[str]) -> pd.DataFrame:
        """Fetch data from CSV files."""
        prices = pd.DataFrame()

        for ticker in tickers:
            csv_path = self.cache_dir / f"{ticker}.csv"

            if not csv_path.exists():
                raise FileNotFoundError(f"CSV file not found for {ticker}: {csv_path}")

            ticker_data = pd.read_csv(csv_path, index_col=0, parse_dates=True)

            # Assume the CSV has a 'Close' or 'Adj Close' column
            if 'Adj Close' in ticker_data.columns:
                prices[ticker] = ticker_data['Adj Close']
            elif 'Close' in ticker_data.columns:
                prices[ticker] = ticker_data['Close']
            else:
                raise ValueError(f"CSV for {ticker} must have 'Close' or 'Adj Close' column")

        return prices

    def _clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate price data."""
        # Remove any duplicate index values
        data = data[~data.index.duplicated(keep='first')]

        # Sort by date
        data = data.sort_index()

        # Forward fill missing values (up to 5 days)
        data = data.fillna(method='ffill', limit=5)

        # Drop any remaining NaN values
        data = data.dropna()

        # Ensure positive prices
        if (data <= 0).any().any():
            print("Warning: Found non-positive prices, removing affected rows")
            data = data[(data > 0).all(axis=1)]

        return data

    def _get_cache_key(
        self,
        tickers: List[str],
        start_date: Optional[Union[str, datetime]],
        end_date: Optional[Union[str, datetime]],
        period: str,
    ) -> str:
        """Generate cache key for the data request."""
        tickers_str = "_".join(sorted(tickers))
        start_str = str(start_date) if start_date else "None"
        end_str = str(end_date) if end_date else "None"

        return f"{tickers_str}_{start_str}_{end_str}_{period}.pkl"

    def _load_from_cache(self, cache_key: str) -> Optional[pd.DataFrame]:
        """Load data from cache if available and recent."""
        cache_path = self.cache_dir / cache_key

        if not cache_path.exists():
            return None

        # Check if cache is older than 1 day
        cache_age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)

        if cache_age > timedelta(days=1):
            return None

        try:
            with open(cache_path, 'rb') as f:
                data = pickle.load(f)
            return data
        except Exception as e:
            print(f"Warning: Failed to load cache: {str(e)}")
            return None

    def _save_to_cache(self, cache_key: str, data: pd.DataFrame) -> None:
        """Save data to cache."""
        cache_path = self.cache_dir / cache_key

        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
        except Exception as e:
            print(f"Warning: Failed to save cache: {str(e)}")

    def get_latest_price(self, ticker: str) -> float:
        """
        Get latest price for a ticker.

        Args:
            ticker: Ticker symbol

        Returns:
            Latest price
        """
        try:
            ticker_obj = yf.Ticker(ticker)
            data = ticker_obj.history(period="1d")

            if data.empty:
                raise ValueError(f"No data available for {ticker}")

            return float(data['Close'].iloc[-1])

        except Exception as e:
            raise RuntimeError(f"Failed to get latest price for {ticker}: {str(e)}")

    def get_asset_info(self, ticker: str) -> Dict:
        """
        Get detailed information about an asset.

        Args:
            ticker: Ticker symbol

        Returns:
            Dictionary with asset information
        """
        try:
            ticker_obj = yf.Ticker(ticker)
            info = ticker_obj.info

            return {
                'name': info.get('longName', ticker),
                'sector': info.get('sector', 'Unknown'),
                'industry': info.get('industry', 'Unknown'),
                'market_cap': info.get('marketCap', 0),
                'currency': info.get('currency', 'USD'),
            }

        except Exception as e:
            print(f"Warning: Failed to get info for {ticker}: {str(e)}")
            return {
                'name': ticker,
                'sector': 'Unknown',
                'industry': 'Unknown',
                'market_cap': 0,
                'currency': 'USD',
            }
