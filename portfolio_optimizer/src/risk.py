"""
risk.py
-------
Comprehensive portfolio risk analytics.

Computes all standard institutional risk metrics:
  - Volatility, Sharpe, Sortino, Calmar, Treynor
  - Maximum Drawdown, Drawdown duration
  - Value at Risk (Historical and Parametric)
  - Expected Shortfall (CVaR)
  - Beta, Alpha, Tracking Error, Information Ratio
  - Factor exposure decomposition
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from .utils import (
    setup_logger,
    annualize_returns,
    annualize_volatility,
    compute_drawdown_series,
)

logger = setup_logger(__name__)

TRADING_DAYS = 252


@dataclass
class RiskReport:
    """Container for all risk metrics."""

    # Return metrics
    total_return: float
    annualized_return: float
    annualized_volatility: float

    # Risk-adjusted performance
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    treynor_ratio: float
    information_ratio: float

    # Drawdown
    max_drawdown: float
    avg_drawdown: float
    max_drawdown_duration: int  # days

    # Tail risk
    var_95: float  # Historical VaR at 95%
    var_99: float  # Historical VaR at 99%
    cvar_95: float  # Expected Shortfall at 95%
    cvar_99: float  # Expected Shortfall at 99%
    parametric_var_95: float  # Parametric (Gaussian) VaR

    # Benchmark-relative
    beta: float
    alpha: float
    tracking_error: float
    r_squared: float

    # Distribution
    skewness: float
    kurtosis: float

    def to_dict(self) -> dict:
        return {
            "Total Return": f"{self.total_return:.2%}",
            "Annual Return": f"{self.annualized_return:.2%}",
            "Annual Volatility": f"{self.annualized_volatility:.2%}",
            "Sharpe Ratio": f"{self.sharpe_ratio:.3f}",
            "Sortino Ratio": f"{self.sortino_ratio:.3f}",
            "Calmar Ratio": f"{self.calmar_ratio:.3f}",
            "Treynor Ratio": f"{self.treynor_ratio:.3f}",
            "Information Ratio": f"{self.information_ratio:.3f}",
            "Max Drawdown": f"{self.max_drawdown:.2%}",
            "Avg Drawdown": f"{self.avg_drawdown:.2%}",
            "Max DD Duration": f"{self.max_drawdown_duration} days",
            "VaR 95%": f"{self.var_95:.2%}",
            "VaR 99%": f"{self.var_99:.2%}",
            "CVaR 95%": f"{self.cvar_95:.2%}",
            "CVaR 99%": f"{self.cvar_99:.2%}",
            "Parametric VaR 95%": f"{self.parametric_var_95:.2%}",
            "Beta": f"{self.beta:.3f}",
            "Alpha": f"{self.alpha:.2%}",
            "Tracking Error": f"{self.tracking_error:.2%}",
            "R-Squared": f"{self.r_squared:.3f}",
            "Skewness": f"{self.skewness:.3f}",
            "Excess Kurtosis": f"{self.kurtosis:.3f}",
        }

    def to_dataframe(self) -> pd.DataFrame:
        d = self.to_dict()
        return pd.DataFrame.from_dict(d, orient="index", columns=["Value"])


class RiskAnalyzer:
    """
    Computes portfolio risk metrics from return time series.

    Parameters
    ----------
    portfolio_returns : pd.Series
        Daily portfolio returns.
    benchmark_returns : pd.Series, optional
        Daily benchmark returns (e.g., SPY).
    risk_free_rate : float
        Annual risk-free rate.
    periods_per_year : int
        Number of return periods per year (252 for daily).
    """

    def __init__(
        self,
        portfolio_returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        risk_free_rate: float = 0.05,
        periods_per_year: int = TRADING_DAYS,
    ) -> None:
        self.returns = portfolio_returns.dropna()
        self.benchmark = benchmark_returns.dropna() if benchmark_returns is not None else None
        self.rf = risk_free_rate
        self.freq = periods_per_year

        # Align benchmark
        if self.benchmark is not None:
            common = self.returns.index.intersection(self.benchmark.index)
            self.returns = self.returns.loc[common]
            self.benchmark = self.benchmark.loc[common]

        self.rf_daily = self.rf / self.freq

    # ── Core Metrics ──────────────────────────────────────────────────────────

    def total_return(self) -> float:
        """Cumulative total return over the full period."""
        return float((1 + self.returns).prod() - 1)

    def annualized_return(self) -> float:
        """Compound Annual Growth Rate (CAGR)."""
        return annualize_returns(self.returns, self.freq)

    def annualized_volatility(self) -> float:
        """Annualized standard deviation of returns."""
        return annualize_volatility(self.returns, self.freq)

    def sharpe_ratio(self) -> float:
        """Annualized Sharpe ratio: (R_p - R_f) / σ_p."""
        excess = self.annualized_return() - self.rf
        vol = self.annualized_volatility()
        return excess / vol if vol > 0 else np.nan

    def sortino_ratio(self) -> float:
        """
        Sortino ratio: (R_p - R_f) / σ_downside.

        Uses only negative excess returns for downside deviation.
        """
        excess_returns = self.returns - self.rf_daily
        downside = excess_returns[excess_returns < 0]
        if len(downside) == 0:
            return np.nan
        downside_vol = np.sqrt(np.mean(downside**2)) * np.sqrt(self.freq)
        return (self.annualized_return() - self.rf) / downside_vol

    def calmar_ratio(self) -> float:
        """
        Calmar ratio: Annual Return / |Max Drawdown|.

        Measures return per unit of worst historical drawdown.
        """
        mdd = abs(self.max_drawdown())
        if mdd == 0:
            return np.nan
        return self.annualized_return() / mdd

    def treynor_ratio(self) -> float:
        """
        Treynor ratio: (R_p - R_f) / β.

        Requires benchmark data. Returns NaN if no benchmark.
        """
        beta = self.beta()
        if beta == 0 or np.isnan(beta):
            return np.nan
        return (self.annualized_return() - self.rf) / beta

    def information_ratio(self) -> float:
        """
        Information Ratio: (R_p - R_b) / Tracking Error.

        Measures active return per unit of active risk.
        """
        if self.benchmark is None:
            return np.nan
        active_returns = self.returns - self.benchmark
        active_mean = active_returns.mean() * self.freq
        te = active_returns.std() * np.sqrt(self.freq)
        return active_mean / te if te > 0 else np.nan

    # ── Drawdown ──────────────────────────────────────────────────────────────

    def equity_curve(self, initial_value: float = 1.0) -> pd.Series:
        """Cumulative equity curve from a starting value."""
        return initial_value * (1 + self.returns).cumprod()

    def drawdown_series(self) -> pd.Series:
        """Rolling drawdown series (always ≤ 0)."""
        return compute_drawdown_series(self.equity_curve())

    def max_drawdown(self) -> float:
        """Maximum drawdown: worst peak-to-trough decline."""
        return float(self.drawdown_series().min())

    def avg_drawdown(self) -> float:
        """Average drawdown over the full period."""
        dd = self.drawdown_series()
        return float(dd[dd < 0].mean()) if len(dd[dd < 0]) > 0 else 0.0

    def max_drawdown_duration(self) -> int:
        """
        Maximum drawdown duration in trading days.

        Measures the longest continuous period below a prior peak.
        """
        dd = self.drawdown_series()
        in_drawdown = (dd < 0).astype(int)
        duration = 0
        max_dur = 0
        for v in in_drawdown:
            duration = duration + 1 if v else 0
            max_dur = max(max_dur, duration)
        return max_dur

    # ── Value at Risk ─────────────────────────────────────────────────────────

    def historical_var(self, confidence: float = 0.95) -> float:
        """
        Historical (non-parametric) Value at Risk.

        The (1-confidence) percentile of the return distribution,
        representing the worst expected daily loss at the given confidence level.

        Parameters
        ----------
        confidence : float
            Confidence level (e.g., 0.95 for 95% VaR).

        Returns
        -------
        float
            VaR as a positive number representing the loss magnitude.
        """
        return float(-np.percentile(self.returns, (1 - confidence) * 100))

    def parametric_var(self, confidence: float = 0.95) -> float:
        """
        Parametric (Gaussian) Value at Risk.

        Assumes normally distributed returns. Daily VaR.

        Parameters
        ----------
        confidence : float
            Confidence level.

        Returns
        -------
        float
            Parametric VaR (positive = loss).
        """
        mu = self.returns.mean()
        sigma = self.returns.std()
        z = stats.norm.ppf(1 - confidence)
        return float(-(mu + z * sigma))

    def expected_shortfall(self, confidence: float = 0.95) -> float:
        """
        Expected Shortfall (CVaR / Conditional VaR).

        The expected loss given that the loss exceeds VaR.
        A coherent risk measure (unlike VaR).

        Parameters
        ----------
        confidence : float
            Confidence level.

        Returns
        -------
        float
            CVaR as a positive number.
        """
        var = self.historical_var(confidence)
        tail_returns = self.returns[self.returns <= -var]
        if len(tail_returns) == 0:
            return var
        return float(-tail_returns.mean())

    # ── Benchmark-Relative ────────────────────────────────────────────────────

    def beta(self) -> float:
        """
        Portfolio beta relative to benchmark.

        β = Cov(R_p, R_b) / Var(R_b)
        """
        if self.benchmark is None:
            return np.nan
        cov = np.cov(self.returns.values, self.benchmark.values)
        var_b = cov[1, 1]
        return float(cov[0, 1] / var_b) if var_b > 0 else np.nan

    def alpha(self) -> float:
        """
        Jensen's alpha: annualized excess return vs CAPM expectation.

        α = R_p - [R_f + β(R_b - R_f)]
        """
        beta = self.beta()
        if np.isnan(beta) or self.benchmark is None:
            return np.nan
        benchmark_ann = annualize_returns(self.benchmark, self.freq)
        return self.annualized_return() - (self.rf + beta * (benchmark_ann - self.rf))

    def tracking_error(self) -> float:
        """
        Annualized tracking error: std(R_p - R_b).
        """
        if self.benchmark is None:
            return np.nan
        active = self.returns - self.benchmark
        return float(active.std() * np.sqrt(self.freq))

    def r_squared(self) -> float:
        """Coefficient of determination vs benchmark."""
        if self.benchmark is None:
            return np.nan
        corr = np.corrcoef(self.returns.values, self.benchmark.values)[0, 1]
        return float(corr ** 2)

    # ── Distribution ──────────────────────────────────────────────────────────

    def skewness(self) -> float:
        """Return distribution skewness (negative = left-tailed)."""
        return float(stats.skew(self.returns.values))

    def excess_kurtosis(self) -> float:
        """Excess kurtosis (0 = Gaussian; positive = fat tails)."""
        return float(stats.kurtosis(self.returns.values))

    def jarque_bera_test(self) -> tuple[float, float]:
        """
        Jarque-Bera normality test.

        Returns
        -------
        tuple[float, float]
            (test statistic, p-value). p < 0.05 → reject normality.
        """
        jb_stat, p_value = stats.jarque_bera(self.returns.values)
        return float(jb_stat), float(p_value)

    # ── Rolling Metrics ───────────────────────────────────────────────────────

    def rolling_sharpe(self, window: int = 63) -> pd.Series:
        """Rolling Sharpe ratio over a sliding window."""
        rolling_ret = self.returns.rolling(window).mean() * self.freq
        rolling_vol = self.returns.rolling(window).std() * np.sqrt(self.freq)
        return (rolling_ret - self.rf) / rolling_vol

    def rolling_volatility(self, window: int = 63) -> pd.Series:
        """Rolling annualized volatility."""
        return self.returns.rolling(window).std() * np.sqrt(self.freq)

    def rolling_beta(self, window: int = 63) -> pd.Series:
        """Rolling beta relative to benchmark."""
        if self.benchmark is None:
            return pd.Series(dtype=float)
        return (
            self.returns.rolling(window)
            .cov(self.benchmark)
            / self.benchmark.rolling(window).var()
        )

    # ── Full Report ───────────────────────────────────────────────────────────

    def compute_all(self) -> RiskReport:
        """
        Compute the complete risk report.

        Returns
        -------
        RiskReport
            Dataclass containing all risk metrics.
        """
        return RiskReport(
            total_return=self.total_return(),
            annualized_return=self.annualized_return(),
            annualized_volatility=self.annualized_volatility(),
            sharpe_ratio=self.sharpe_ratio(),
            sortino_ratio=self.sortino_ratio(),
            calmar_ratio=self.calmar_ratio(),
            treynor_ratio=self.treynor_ratio(),
            information_ratio=self.information_ratio(),
            max_drawdown=self.max_drawdown(),
            avg_drawdown=self.avg_drawdown(),
            max_drawdown_duration=self.max_drawdown_duration(),
            var_95=self.historical_var(0.95),
            var_99=self.historical_var(0.99),
            cvar_95=self.expected_shortfall(0.95),
            cvar_99=self.expected_shortfall(0.99),
            parametric_var_95=self.parametric_var(0.95),
            beta=self.beta() if self.benchmark is not None else np.nan,
            alpha=self.alpha() if self.benchmark is not None else np.nan,
            tracking_error=self.tracking_error() if self.benchmark is not None else np.nan,
            r_squared=self.r_squared() if self.benchmark is not None else np.nan,
            skewness=self.skewness(),
            kurtosis=self.excess_kurtosis(),
        )
