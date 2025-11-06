"""
Data processing utilities for cleaning and transforming market data.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple
from scipy import stats


class DataProcessor:
    """
    Processes and transforms market data for analysis.
    """

    @staticmethod
    def calculate_returns(
        prices: pd.DataFrame,
        method: str = "simple",
    ) -> pd.DataFrame:
        """
        Calculate returns from prices.

        Args:
            prices: Price data
            method: 'simple' or 'log'

        Returns:
            Returns DataFrame
        """
        if method == "simple":
            returns = prices.pct_change()
        elif method == "log":
            returns = np.log(prices / prices.shift(1))
        else:
            raise ValueError(f"Unknown method: {method}")

        return returns.dropna()

    @staticmethod
    def resample_data(
        data: pd.DataFrame,
        frequency: str = "M",
    ) -> pd.DataFrame:
        """
        Resample data to different frequency.

        Args:
            data: Input data
            frequency: Target frequency ('D', 'W', 'M', 'Q', 'Y')

        Returns:
            Resampled data
        """
        return data.resample(frequency).last()

    @staticmethod
    def handle_missing_data(
        data: pd.DataFrame,
        method: str = "ffill",
        limit: Optional[int] = 5,
    ) -> pd.DataFrame:
        """
        Handle missing data.

        Args:
            data: Input data
            method: 'ffill' (forward fill), 'bfill' (backward fill), 'interpolate', 'drop'
            limit: Maximum number of consecutive NaNs to fill

        Returns:
            Cleaned data
        """
        if method == "ffill":
            return data.fillna(method='ffill', limit=limit)
        elif method == "bfill":
            return data.fillna(method='bfill', limit=limit)
        elif method == "interpolate":
            return data.interpolate(method='linear', limit=limit)
        elif method == "drop":
            return data.dropna()
        else:
            raise ValueError(f"Unknown method: {method}")

    @staticmethod
    def detect_outliers(
        returns: pd.DataFrame,
        method: str = "zscore",
        threshold: float = 3.0,
    ) -> pd.DataFrame:
        """
        Detect outliers in returns.

        Args:
            returns: Returns data
            method: Detection method ('zscore', 'iqr', 'mad')
            threshold: Threshold for outlier detection

        Returns:
            Boolean DataFrame indicating outliers
        """
        if method == "zscore":
            z_scores = np.abs(stats.zscore(returns, nan_policy='omit'))
            return pd.DataFrame(
                z_scores > threshold,
                index=returns.index,
                columns=returns.columns,
            )

        elif method == "iqr":
            Q1 = returns.quantile(0.25)
            Q3 = returns.quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR

            return (returns < lower_bound) | (returns > upper_bound)

        elif method == "mad":
            # Median Absolute Deviation
            median = returns.median()
            mad = np.abs(returns - median).median()

            modified_z_scores = 0.6745 * (returns - median) / mad

            return np.abs(modified_z_scores) > threshold

        else:
            raise ValueError(f"Unknown method: {method}")

    @staticmethod
    def winsorize_returns(
        returns: pd.DataFrame,
        limits: Tuple[float, float] = (0.01, 0.01),
    ) -> pd.DataFrame:
        """
        Winsorize returns to handle extreme values.

        Args:
            returns: Returns data
            limits: Lower and upper percentile limits

        Returns:
            Winsorized returns
        """
        winsorized = returns.copy()

        for col in returns.columns:
            col_data = returns[col].dropna()

            if len(col_data) > 0:
                winsorized[col] = pd.Series(
                    stats.mstats.winsorize(col_data, limits=limits),
                    index=col_data.index,
                )

        return winsorized

    @staticmethod
    def align_data(
        *dataframes: pd.DataFrame,
        how: str = "inner",
    ) -> Tuple[pd.DataFrame, ...]:
        """
        Align multiple DataFrames by index.

        Args:
            dataframes: DataFrames to align
            how: Join method ('inner', 'outer', 'left', 'right')

        Returns:
            Tuple of aligned DataFrames
        """
        if len(dataframes) == 0:
            return ()

        if len(dataframes) == 1:
            return dataframes

        # Find common index
        indices = [df.index for df in dataframes]

        if how == "inner":
            common_index = indices[0]
            for idx in indices[1:]:
                common_index = common_index.intersection(idx)
        elif how == "outer":
            common_index = indices[0]
            for idx in indices[1:]:
                common_index = common_index.union(idx)
        else:
            raise ValueError(f"Unsupported join method: {how}")

        # Reindex all DataFrames
        aligned = tuple(df.reindex(common_index) for df in dataframes)

        return aligned

    @staticmethod
    def calculate_rolling_stats(
        data: pd.DataFrame,
        window: int = 252,
    ) -> pd.DataFrame:
        """
        Calculate rolling statistics.

        Args:
            data: Input data
            window: Rolling window size

        Returns:
            DataFrame with rolling statistics
        """
        stats_df = pd.DataFrame(index=data.index)

        stats_df['mean'] = data.rolling(window=window).mean()
        stats_df['std'] = data.rolling(window=window).std()
        stats_df['min'] = data.rolling(window=window).min()
        stats_df['max'] = data.rolling(window=window).max()
        stats_df['skew'] = data.rolling(window=window).skew()
        stats_df['kurt'] = data.rolling(window=window).kurt()

        return stats_df

    @staticmethod
    def normalize_weights(weights: np.ndarray) -> np.ndarray:
        """
        Normalize weights to sum to 1.

        Args:
            weights: Input weights

        Returns:
            Normalized weights
        """
        total = np.sum(weights)

        if total <= 0:
            raise ValueError("Weights must sum to a positive number")

        return weights / total

    @staticmethod
    def calculate_exponential_weights(
        n: int,
        halflife: Optional[int] = None,
        alpha: Optional[float] = None,
    ) -> np.ndarray:
        """
        Calculate exponential weights for EWMA.

        Args:
            n: Number of observations
            halflife: Half-life parameter
            alpha: Smoothing parameter (alternative to halflife)

        Returns:
            Exponential weights (most recent observation has highest weight)
        """
        if halflife is not None:
            alpha = 1 - np.exp(-np.log(2) / halflife)
        elif alpha is None:
            raise ValueError("Must specify either halflife or alpha")

        weights = np.array([(1 - alpha) ** i for i in range(n)])
        weights = weights[::-1]  # Reverse so recent has higher weight

        # Normalize
        weights = weights / weights.sum()

        return weights
