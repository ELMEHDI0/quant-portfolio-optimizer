"""
data_loader.py
--------------
Handles market data acquisition from Yahoo Finance (yfinance) with
local caching to avoid redundant API calls.

Supports multiple timeframes, adjusted prices, and benchmark data.
"""

from __future__ import annotations

import hashlib
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

from .utils import DATA_DIR, setup_logger

warnings.filterwarnings("ignore", category=FutureWarning)

logger = setup_logger(__name__)

# Cache directory for raw price data
CACHE_DIR = DATA_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


class DataLoader:
    """
    Downloads and caches historical OHLCV data from Yahoo Finance.

    Attributes
    ----------
    tickers : list[str]
        List of asset tickers to download.
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str
        End date in 'YYYY-MM-DD' format.
    frequency : str
        Data frequency: '1d', '1wk', '1mo'.
    cache : bool
        Whether to use local file caching.
    """

    def __init__(
        self,
        tickers: list[str],
        start: str = "2018-01-01",
        end: Optional[str] = None,
        frequency: str = "1d",
        cache: bool = True,
    ) -> None:
        self.tickers = [t.upper().strip() for t in tickers]
        self.start = start
        self.end = end or datetime.today().strftime("%Y-%m-%d")
        self.frequency = frequency
        self.cache = cache

        self._prices: Optional[pd.DataFrame] = None
        self._volume: Optional[pd.DataFrame] = None

    # ── Cache key ─────────────────────────────────────────────────────────────

    def _cache_key(self) -> str:
        """Generate a deterministic cache key from download parameters."""
        tickers_str = "-".join(sorted(self.tickers))
        key = f"{tickers_str}_{self.start}_{self.end}_{self.frequency}"
        return hashlib.md5(key.encode()).hexdigest()[:12]

    def _cache_path(self) -> Path:
        return CACHE_DIR / f"prices_{self._cache_key()}.parquet"

    # ── Download ──────────────────────────────────────────────────────────────

    def download(self, force_refresh: bool = False) -> pd.DataFrame:
        """
        Download (or load from cache) adjusted close prices.

        Parameters
        ----------
        force_refresh : bool
            If True, bypass cache and re-download from Yahoo Finance.

        Returns
        -------
        pd.DataFrame
            Adjusted close prices indexed by date, columns = tickers.
        """
        cache_path = self._cache_path()

        if self.cache and cache_path.exists() and not force_refresh:
            logger.info("Loading prices from cache: %s", cache_path.name)
            prices = pd.read_parquet(cache_path)
            self._prices = prices
            return prices

        logger.info(
            "Downloading %d assets from %s to %s (freq=%s)",
            len(self.tickers),
            self.start,
            self.end,
            self.frequency,
        )

        raw = yf.download(
            tickers=self.tickers,
            start=self.start,
            end=self.end,
            interval=self.frequency,
            auto_adjust=True,
            progress=False,
            threads=True,
        )

        if raw.empty:
            raise ValueError("yfinance returned empty data. Check tickers and dates.")

        # Extract adjusted close; handle both single and multi-ticker formats
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"].copy()
        else:
            prices = raw[["Close"]].copy()
            prices.columns = self.tickers[:1]

        prices.index = pd.to_datetime(prices.index)
        prices.index.name = "Date"

        if self.cache:
            prices.to_parquet(cache_path)
            logger.info("Prices cached to %s", cache_path.name)

        self._prices = prices
        return prices

    def download_with_volume(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Download adjusted close prices and trading volumes.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            (prices, volume) DataFrames.
        """
        logger.info("Downloading OHLCV data for %d tickers", len(self.tickers))

        raw = yf.download(
            tickers=self.tickers,
            start=self.start,
            end=self.end,
            interval=self.frequency,
            auto_adjust=True,
            progress=False,
            threads=True,
        )

        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"].copy()
            volume = raw["Volume"].copy()
        else:
            prices = raw[["Close"]].rename(columns={"Close": self.tickers[0]})
            volume = raw[["Volume"]].rename(columns={"Volume": self.tickers[0]})

        prices.index = pd.to_datetime(prices.index)
        volume.index = pd.to_datetime(volume.index)

        self._prices = prices
        self._volume = volume
        return prices, volume

    def download_benchmark(self, ticker: str = "SPY") -> pd.Series:
        """
        Download a benchmark price series.

        Parameters
        ----------
        ticker : str
            Benchmark ticker (default: 'SPY').

        Returns
        -------
        pd.Series
            Adjusted close prices.
        """
        logger.info("Downloading benchmark: %s", ticker)
        raw = yf.download(
            tickers=ticker,
            start=self.start,
            end=self.end,
            interval=self.frequency,
            auto_adjust=True,
            progress=False,
        )
        if isinstance(raw.columns, pd.MultiIndex):
            return raw["Close"][ticker].rename(ticker)
        return raw["Close"].rename(ticker)

    # ── Metadata ──────────────────────────────────────────────────────────────

    def get_ticker_info(self, ticker: str) -> dict:
        """
        Fetch basic metadata for a single ticker.

        Parameters
        ----------
        ticker : str
            Ticker symbol.

        Returns
        -------
        dict
            Info dictionary from yfinance (name, sector, market cap, etc.).
        """
        try:
            t = yf.Ticker(ticker)
            info = t.info
            return {
                "ticker": ticker,
                "name": info.get("longName", "N/A"),
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "market_cap": info.get("marketCap", None),
                "currency": info.get("currency", "USD"),
            }
        except Exception as e:
            logger.warning("Could not fetch info for %s: %s", ticker, e)
            return {"ticker": ticker, "name": "N/A", "sector": "Unknown"}

    @property
    def prices(self) -> Optional[pd.DataFrame]:
        """Cached price DataFrame (None until download() is called)."""
        return self._prices

    # ── Validation ────────────────────────────────────────────────────────────

    def validate(self, prices: pd.DataFrame, min_history_days: int = 252) -> list[str]:
        """
        Return list of tickers with sufficient history.

        Parameters
        ----------
        prices : pd.DataFrame
            Price DataFrame.
        min_history_days : int
            Minimum required trading days.

        Returns
        -------
        list[str]
            Valid tickers with enough history.
        """
        valid = []
        for col in prices.columns:
            non_null = prices[col].dropna()
            if len(non_null) >= min_history_days:
                valid.append(col)
            else:
                logger.warning(
                    "Dropping %s: only %d days of history (min=%d)",
                    col,
                    len(non_null),
                    min_history_days,
                )
        return valid
