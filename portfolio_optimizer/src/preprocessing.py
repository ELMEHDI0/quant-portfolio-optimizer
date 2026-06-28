"""
preprocessing.py
----------------
Data cleaning, outlier detection, and feature engineering for
raw price DataFrames.

Handles missing values, forward fills, outlier flagging, and
prepares data for return and covariance estimation.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .utils import setup_logger

logger = setup_logger(__name__)


class DataPreprocessor:
    """
    Cleans and prepares raw price data for portfolio optimization.

    Parameters
    ----------
    prices : pd.DataFrame
        Raw adjusted close prices (index=Date, columns=tickers).
    max_missing_pct : float
        Maximum fraction of missing values before a ticker is dropped.
    outlier_std : float
        Z-score threshold for return outlier winsorization.
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        max_missing_pct: float = 0.05,
        outlier_std: float = 5.0,
    ) -> None:
        self.raw_prices = prices.copy()
        self.max_missing_pct = max_missing_pct
        self.outlier_std = outlier_std

    def run(self) -> pd.DataFrame:
        """
        Execute the full preprocessing pipeline.

        Steps:
            1. Drop tickers with excessive missing data.
            2. Forward fill remaining NaNs (max 5 days).
            3. Drop rows where all values are NaN.
            4. Align to common date range.
            5. Sort chronologically.

        Returns
        -------
        pd.DataFrame
            Cleaned price DataFrame.
        """
        prices = self.raw_prices.copy()

        # Step 1: Drop high-NaN columns
        prices = self._drop_sparse_columns(prices)

        # Step 2: Forward fill (limit=5 to avoid stale prices)
        prices = prices.ffill(limit=5)

        # Step 3: Backward fill for leading NaNs (IPOs mid-period)
        prices = prices.bfill(limit=5)

        # Step 4: Drop rows with all NaN
        prices = prices.dropna(how="all")

        # Step 5: Drop remaining NaN columns after fill
        prices = prices.dropna(axis=1, how="any")

        # Step 6: Sort index
        prices = prices.sort_index()

        logger.info(
            "Preprocessing complete: %d assets, %d dates",
            prices.shape[1],
            prices.shape[0],
        )
        return prices

    def _drop_sparse_columns(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Drop columns with too many missing values."""
        missing_pct = prices.isna().mean()
        to_drop = missing_pct[missing_pct > self.max_missing_pct].index.tolist()
        if to_drop:
            logger.warning(
                "Dropping %d assets with >%.0f%% missing: %s",
                len(to_drop),
                self.max_missing_pct * 100,
                to_drop[:10],  # log first 10 only
            )
        return prices.drop(columns=to_drop)

    def compute_returns(
        self,
        prices: pd.DataFrame,
        method: str = "log",
    ) -> pd.DataFrame:
        """
        Compute returns from prices.

        Parameters
        ----------
        prices : pd.DataFrame
            Clean price DataFrame.
        method : str
            'log' for log returns, 'simple' for simple (percentage) returns.

        Returns
        -------
        pd.DataFrame
            Returns DataFrame (same shape minus first row).
        """
        if method == "log":
            returns = np.log(prices / prices.shift(1)).dropna()
        elif method == "simple":
            returns = prices.pct_change().dropna()
        else:
            raise ValueError(f"Unknown return method: {method}. Use 'log' or 'simple'.")

        # Winsorize extreme outliers (replace with boundary value)
        returns = self._winsorize_returns(returns)
        return returns

    def _winsorize_returns(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Cap extreme return observations at ±N standard deviations.

        This reduces the influence of data errors and genuine fat-tail
        events on covariance estimation.
        """
        clipped = returns.copy()
        for col in clipped.columns:
            mu = clipped[col].mean()
            sigma = clipped[col].std()
            lower = mu - self.outlier_std * sigma
            upper = mu + self.outlier_std * sigma
            n_outliers = ((clipped[col] < lower) | (clipped[col] > upper)).sum()
            if n_outliers > 0:
                logger.debug(
                    "Winsorizing %d observations in %s",
                    n_outliers,
                    col,
                )
            clipped[col] = clipped[col].clip(lower, upper)
        return clipped

    @staticmethod
    def align_to_common_dates(
        prices: pd.DataFrame,
        benchmark: Optional[pd.Series] = None,
    ) -> tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        Align portfolio prices and benchmark to the same date range.

        Parameters
        ----------
        prices : pd.DataFrame
            Clean price DataFrame.
        benchmark : pd.Series, optional
            Benchmark price series.

        Returns
        -------
        tuple[pd.DataFrame, Optional[pd.Series]]
            Aligned prices and benchmark.
        """
        if benchmark is None:
            return prices, None

        common_index = prices.index.intersection(benchmark.index)
        prices_aligned = prices.loc[common_index]
        benchmark_aligned = benchmark.loc[common_index]
        return prices_aligned, benchmark_aligned

    @staticmethod
    def resample_prices(
        prices: pd.DataFrame,
        target_freq: str = "M",
    ) -> pd.DataFrame:
        """
        Resample daily prices to a lower frequency.

        Parameters
        ----------
        prices : pd.DataFrame
            Daily price DataFrame.
        target_freq : str
            Pandas offset alias: 'W' (weekly), 'M' (monthly), 'Q' (quarterly).

        Returns
        -------
        pd.DataFrame
            End-of-period prices at the specified frequency.
        """
        return prices.resample(target_freq).last().dropna(how="all")

    def rolling_stats(
        self,
        returns: pd.DataFrame,
        window: int = 63,
    ) -> dict[str, pd.DataFrame]:
        """
        Compute rolling statistical summaries.

        Parameters
        ----------
        returns : pd.DataFrame
            Return DataFrame.
        window : int
            Rolling window in trading days.

        Returns
        -------
        dict
            'mean': rolling mean, 'vol': rolling std,
            'skew': rolling skewness, 'kurt': rolling kurtosis.
        """
        return {
            "mean": returns.rolling(window).mean(),
            "vol": returns.rolling(window).std(),
            "skew": returns.rolling(window).skew(),
            "kurt": returns.rolling(window).kurt(),
        }

    def detect_outliers(
        self,
        returns: pd.DataFrame,
        threshold: float = 0.15,
    ) -> pd.DataFrame:
        """
        Flag single-day return moves exceeding a threshold.

        Parameters
        ----------
        returns : pd.DataFrame
            Return DataFrame.
        threshold : float
            Absolute daily return threshold for flagging.

        Returns
        -------
        pd.DataFrame
            Boolean mask of flagged observations.
        """
        return returns.abs() > threshold
