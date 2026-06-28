"""
returns.py
----------
Expected return estimation methods for portfolio optimization.

Supports historical mean, exponentially weighted mean, CAPM-based
returns, and the Black-Litterman model with investor views.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from .utils import setup_logger, annualize_returns

logger = setup_logger(__name__)

TRADING_DAYS = 252


class ReturnsEstimator:
    """
    Estimates expected returns from historical price data.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices (index=Date, columns=tickers).
    frequency : int
        Number of periods per year (252 for daily, 52 for weekly, 12 for monthly).
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        frequency: int = TRADING_DAYS,
    ) -> None:
        self.prices = prices
        self.frequency = frequency
        self.tickers = list(prices.columns)
        self._returns: Optional[pd.DataFrame] = None

    # ── Raw Returns ───────────────────────────────────────────────────────────

    def log_returns(self) -> pd.DataFrame:
        """Compute log returns: ln(P_t / P_{t-1})."""
        returns = np.log(self.prices / self.prices.shift(1)).dropna()
        self._returns = returns
        return returns

    def simple_returns(self) -> pd.DataFrame:
        """Compute simple (arithmetic) percentage returns."""
        returns = self.prices.pct_change().dropna()
        self._returns = returns
        return returns

    # ── Expected Return Estimators ────────────────────────────────────────────

    def mean_historical_return(
        self,
        returns: Optional[pd.DataFrame] = None,
        compounding: bool = True,
    ) -> pd.Series:
        """
        Annualized mean historical return.

        Parameters
        ----------
        returns : pd.DataFrame, optional
            Precomputed returns. Defaults to simple returns.
        compounding : bool
            If True, use compound (geometric) mean; else arithmetic mean.

        Returns
        -------
        pd.Series
            Annualized expected returns per ticker.
        """
        if returns is None:
            returns = self.simple_returns()

        if compounding:
            mu = (1 + returns).prod() ** (self.frequency / len(returns)) - 1
        else:
            mu = returns.mean() * self.frequency

        logger.info(
            "Mean historical returns: min=%.2f%%, max=%.2f%%, mean=%.2f%%",
            mu.min() * 100,
            mu.max() * 100,
            mu.mean() * 100,
        )
        return mu.rename("expected_return")

    def ema_historical_return(
        self,
        returns: Optional[pd.DataFrame] = None,
        span: int = 252,
    ) -> pd.Series:
        """
        Exponentially Weighted Moving Average (EMA) expected returns.

        Gives more weight to recent observations, reducing stale-data bias.

        Parameters
        ----------
        returns : pd.DataFrame, optional
            Precomputed returns.
        span : int
            EMA span in periods.

        Returns
        -------
        pd.Series
            Annualized EMA expected returns.
        """
        if returns is None:
            returns = self.simple_returns()

        ema_returns = returns.ewm(span=span).mean().iloc[-1]
        mu = ema_returns * self.frequency

        logger.info("EMA returns (span=%d): mean=%.2f%%", span, mu.mean() * 100)
        return mu.rename("expected_return")

    def capm_return(
        self,
        returns: Optional[pd.DataFrame] = None,
        benchmark_returns: Optional[pd.Series] = None,
        risk_free_rate: float = 0.05,
    ) -> pd.Series:
        """
        CAPM-based expected returns: E[R_i] = R_f + β_i (E[R_m] - R_f).

        Parameters
        ----------
        returns : pd.DataFrame, optional
            Asset returns.
        benchmark_returns : pd.Series, optional
            Market benchmark returns.
        risk_free_rate : float
            Annual risk-free rate.

        Returns
        -------
        pd.Series
            CAPM expected returns (annualized).
        """
        if returns is None:
            returns = self.simple_returns()

        if benchmark_returns is None:
            logger.warning("No benchmark provided for CAPM; using cross-sectional mean.")
            benchmark_returns = returns.mean(axis=1)

        # Align
        common_idx = returns.index.intersection(benchmark_returns.index)
        r = returns.loc[common_idx]
        m = benchmark_returns.loc[common_idx]

        rf_daily = risk_free_rate / self.frequency
        market_premium = m.mean() * self.frequency - risk_free_rate

        betas = {}
        for col in r.columns:
            cov = np.cov(r[col].values, m.values)
            beta = cov[0, 1] / cov[1, 1] if cov[1, 1] != 0 else 1.0
            betas[col] = beta

        mu = {
            ticker: risk_free_rate + b * market_premium
            for ticker, b in betas.items()
        }
        return pd.Series(mu, name="expected_return")

    # ── Black-Litterman ───────────────────────────────────────────────────────

    def black_litterman(
        self,
        cov_matrix: pd.DataFrame,
        market_caps: Optional[pd.Series] = None,
        views: Optional[dict] = None,
        risk_aversion: float = 2.5,
        tau: float = 0.05,
        risk_free_rate: float = 0.05,
    ) -> pd.Series:
        """
        Black-Litterman expected returns incorporating investor views.

        The BL model combines equilibrium market returns (implied by market
        caps) with subjective investor views using Bayesian updating.

        Parameters
        ----------
        cov_matrix : pd.DataFrame
            Covariance matrix of asset returns.
        market_caps : pd.Series, optional
            Market capitalizations. If None, uses equal weights.
        views : dict, optional
            Dictionary of {asset: absolute_view_return}.
            e.g., {"AAPL": 0.12, "MSFT": 0.08}
        risk_aversion : float
            Risk aversion coefficient λ (market implied).
        tau : float
            Scalar uncertainty in the prior (typically 0.01–0.05).
        risk_free_rate : float
            Annual risk-free rate.

        Returns
        -------
        pd.Series
            BL posterior expected returns.
        """
        n = len(self.tickers)
        Sigma = cov_matrix.values

        # Market equilibrium weights (equal-weight if no market caps)
        if market_caps is not None:
            mc_aligned = market_caps.reindex(self.tickers).fillna(
                market_caps.mean()
            )
            w_eq = (mc_aligned / mc_aligned.sum()).values
        else:
            w_eq = np.ones(n) / n

        # Implied equilibrium returns: π = λ Σ w
        pi = risk_aversion * Sigma @ w_eq

        if not views:
            logger.info("No BL views provided; returning market equilibrium returns.")
            return pd.Series(pi, index=self.tickers, name="expected_return")

        # Build P (pick matrix) and Q (view vector)
        view_tickers = [t for t in views.keys() if t in self.tickers]
        k = len(view_tickers)

        P = np.zeros((k, n))
        Q = np.zeros(k)
        ticker_idx = {t: i for i, t in enumerate(self.tickers)}

        for i, ticker in enumerate(view_tickers):
            P[i, ticker_idx[ticker]] = 1.0
            Q[i] = views[ticker]

        # Uncertainty in views: Omega = τ * P Σ P^T (proportional)
        Omega = tau * P @ Sigma @ P.T

        # BL posterior mean
        tau_Sigma = tau * Sigma
        A = np.linalg.inv(
            np.linalg.inv(tau_Sigma) + P.T @ np.linalg.inv(Omega) @ P
        )
        mu_bl = A @ (
            np.linalg.inv(tau_Sigma) @ pi + P.T @ np.linalg.inv(Omega) @ Q
        )

        logger.info(
            "Black-Litterman: %d views incorporated, mean return=%.2f%%",
            k,
            mu_bl.mean() * 100,
        )
        return pd.Series(mu_bl, index=self.tickers, name="expected_return")

    # ── Factor Model ──────────────────────────────────────────────────────────

    def factor_model_return(
        self,
        returns: Optional[pd.DataFrame] = None,
        factors: Optional[pd.DataFrame] = None,
    ) -> pd.Series:
        """
        OLS factor model: R_i = α_i + Σ β_{ij} F_j + ε_i.

        Projects each asset onto common factors and uses predicted
        return from factor loadings.

        Parameters
        ----------
        returns : pd.DataFrame, optional
            Asset returns.
        factors : pd.DataFrame, optional
            Factor returns (e.g., Fama-French). If None, uses PCA factors.

        Returns
        -------
        pd.Series
            Factor-model expected returns.
        """
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LinearRegression

        if returns is None:
            returns = self.simple_returns()

        if factors is None:
            # Use first 5 PCA components as statistical factors
            pca = PCA(n_components=min(5, len(returns.columns) - 1))
            factor_scores = pca.fit_transform(returns.values)
            factors = pd.DataFrame(
                factor_scores,
                index=returns.index,
                columns=[f"PC{i+1}" for i in range(factor_scores.shape[1])],
            )
            factor_future_returns = factors.mean() * self.frequency
        else:
            common_idx = returns.index.intersection(factors.index)
            returns = returns.loc[common_idx]
            factors = factors.loc[common_idx]
            factor_future_returns = factors.mean() * self.frequency

        mu = {}
        reg = LinearRegression()
        for col in returns.columns:
            reg.fit(factors.values, returns[col].values)
            mu[col] = reg.intercept_ * self.frequency + reg.coef_ @ factor_future_returns.values

        return pd.Series(mu, name="expected_return")

    # ── Summary ───────────────────────────────────────────────────────────────

    def summary(self, mu: pd.Series) -> pd.DataFrame:
        """
        Return a formatted summary DataFrame of expected returns.

        Parameters
        ----------
        mu : pd.Series
            Annualized expected returns.

        Returns
        -------
        pd.DataFrame
            Table with return, rank, and percentile.
        """
        df = mu.to_frame("Expected Return (Annual)")
        df["Rank"] = df["Expected Return (Annual)"].rank(ascending=False).astype(int)
        df["Percentile"] = df["Expected Return (Annual)"].rank(pct=True)
        df = df.sort_values("Rank")
        return df
