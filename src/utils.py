"""
utils.py
--------
Shared utility functions and helpers used across the portfolio optimizer.

Includes configuration loading, logging setup, date handling,
and common mathematical helpers.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

# ─── Paths ───────────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).parent.parent
CONFIG_DIR = ROOT_DIR / "config"
DATA_DIR = ROOT_DIR / "data"
LOG_DIR = ROOT_DIR / "logs"

LOG_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)


# ─── Logging ─────────────────────────────────────────────────────────────────

def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Configure and return a named logger with console and file handlers.

    Parameters
    ----------
    name : str
        Logger name (typically __name__ of the calling module).
    level : int
        Logging level (default: INFO).

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # Avoid duplicate handlers on reload

    logger.setLevel(level)

    fmt = logging.Formatter(
        "%(asctime)s | %(name)-28s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    log_file = LOG_DIR / "portfolio_optimizer.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ─── Configuration ───────────────────────────────────────────────────────────

def load_config(config_name: str = "default") -> dict[str, Any]:
    """
    Load a YAML configuration file from the config directory.

    Parameters
    ----------
    config_name : str
        Name of the config file (without .yaml extension).

    Returns
    -------
    dict[str, Any]
        Parsed configuration dictionary.
    """
    config_path = CONFIG_DIR / f"{config_name}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_sector_map() -> dict[str, list[str]]:
    """
    Load the sector-ticker mapping from config/sectors.yaml.

    Returns
    -------
    dict[str, list[str]]
        Mapping of {sector_name: [ticker, ...]}
    """
    sectors_path = CONFIG_DIR / "sectors.yaml"
    if not sectors_path.exists():
        return {}
    with open(sectors_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("sectors", {})


def ticker_to_sector(tickers: list[str]) -> dict[str, str]:
    """
    Invert the sector map to produce a {ticker: sector} dictionary.

    Parameters
    ----------
    tickers : list[str]
        List of ticker symbols to map.

    Returns
    -------
    dict[str, str]
        {ticker: sector_name} mapping. Tickers not found → "Other".
    """
    sector_map = load_sector_map()
    inverted: dict[str, str] = {}
    for sector, ticker_list in sector_map.items():
        for t in ticker_list:
            inverted[t] = sector
    return {t: inverted.get(t, "Other") for t in tickers}


# ─── Date Utilities ───────────────────────────────────────────────────────────

def parse_date(date: str | datetime | None) -> datetime | None:
    """Parse a date string or return None for 'today'."""
    if date is None:
        return None
    if isinstance(date, datetime):
        return date
    return datetime.strptime(str(date), "%Y-%m-%d")


def business_days_between(start: str, end: str) -> int:
    """Return the number of business days between two date strings."""
    return len(pd.bdate_range(start, end))


def rebalance_dates(
    start: str,
    end: str,
    frequency: str = "monthly",
) -> pd.DatetimeIndex:
    """
    Generate rebalance dates between start and end.

    Parameters
    ----------
    start : str
        Start date (YYYY-MM-DD).
    end : str
        End date (YYYY-MM-DD).
    frequency : str
        One of: 'weekly', 'monthly', 'quarterly', 'annual'.

    Returns
    -------
    pd.DatetimeIndex
    """
    freq_map = {
        "weekly": "W-FRI",
        "monthly": "BMS",      # Business Month Start
        "quarterly": "QS",
        "annual": "AS",
    }
    pandas_freq = freq_map.get(frequency.lower(), "BMS")
    return pd.date_range(start=start, end=end, freq=pandas_freq)


# ─── Mathematical Helpers ─────────────────────────────────────────────────────

def annualize_returns(returns: pd.Series, periods_per_year: int = 252) -> float:
    """
    Compute the annualized compound return from a periodic return series.

    Parameters
    ----------
    returns : pd.Series
        Periodic (e.g., daily) simple returns.
    periods_per_year : int
        Number of periods per year.

    Returns
    -------
    float
        Annualized return.
    """
    n = len(returns)
    if n == 0:
        return np.nan
    cumulative = (1 + returns).prod()
    return float(cumulative ** (periods_per_year / n) - 1)


def annualize_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """
    Compute annualized volatility from a periodic return series.

    Parameters
    ----------
    returns : pd.Series
        Periodic simple returns.
    periods_per_year : int
        Number of periods per year.

    Returns
    -------
    float
        Annualized standard deviation.
    """
    return float(returns.std() * np.sqrt(periods_per_year))


def portfolio_return(weights: np.ndarray, mu: np.ndarray) -> float:
    """Expected portfolio return: w^T μ."""
    return float(weights @ mu)


def portfolio_variance(weights: np.ndarray, cov: np.ndarray) -> float:
    """Portfolio variance: w^T Σ w."""
    return float(weights @ cov @ weights)


def portfolio_volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    """Portfolio volatility: sqrt(w^T Σ w)."""
    return float(np.sqrt(portfolio_variance(weights, cov)))


def sharpe_ratio(
    portfolio_return: float,
    portfolio_vol: float,
    risk_free_rate: float = 0.0,
) -> float:
    """Sharpe ratio: (R_p - R_f) / σ_p."""
    if portfolio_vol == 0:
        return np.nan
    return (portfolio_return - risk_free_rate) / portfolio_vol


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    """Normalize weights so they sum to 1."""
    total = weights.sum()
    if total == 0:
        return weights
    return weights / total


def clip_weights(
    weights: np.ndarray,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    max_iter: int = 50,
) -> np.ndarray:
    """
    Clip and renormalize weights to [min_weight, max_weight].

    Uses an iterative approach: after normalization, some weights may again
    exceed the bounds; iterate until convergence.
    """
    w = weights.copy().astype(float)
    for _ in range(max_iter):
        w = np.clip(w, min_weight, max_weight)
        total = w.sum()
        if total == 0:
            return w
        w = w / total
        if w.max() <= max_weight + 1e-10 and w.min() >= min_weight - 1e-10:
            break
    return w


def is_positive_definite(matrix: np.ndarray) -> bool:
    """Check if a matrix is positive definite via Cholesky decomposition."""
    try:
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        return False


def nearest_positive_definite(matrix: np.ndarray) -> np.ndarray:
    """
    Find the nearest positive-definite matrix to a symmetric matrix.
    Uses the Higham (1988) method via eigenvalue clipping.

    Parameters
    ----------
    matrix : np.ndarray
        A symmetric square matrix (possibly not PD).

    Returns
    -------
    np.ndarray
        Nearest positive-definite matrix.
    """
    B = (matrix + matrix.T) / 2
    eigvals, eigvecs = np.linalg.eigh(B)
    eigvals = np.maximum(eigvals, 1e-8)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def compute_drawdown_series(equity_curve: pd.Series) -> pd.Series:
    """
    Compute the drawdown series from an equity curve.

    Parameters
    ----------
    equity_curve : pd.Series
        Portfolio value over time.

    Returns
    -------
    pd.Series
        Drawdown values (negative numbers).
    """
    rolling_max = equity_curve.cummax()
    return (equity_curve - rolling_max) / rolling_max


def format_pct(value: float, decimals: int = 2) -> str:
    """Format a float as a percentage string."""
    if np.isnan(value):
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


def format_currency(value: float) -> str:
    """Format a float as a USD string."""
    return f"${value:,.2f}"
