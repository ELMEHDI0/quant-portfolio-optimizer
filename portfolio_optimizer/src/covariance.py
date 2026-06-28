"""
covariance.py
-------------
Covariance matrix estimation for portfolio optimization.

Implements sample covariance and shrinkage estimators (Ledoit-Wolf,
Oracle Approximating Shrinkage, Constant Correlation) plus
a correlation decomposition helper.

Proper covariance estimation is critical for portfolio optimization:
the sample covariance matrix is notoriously noisy for large universes
(p >> n regime) and requires regularization.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf, OAS

from .utils import setup_logger, is_positive_definite, nearest_positive_definite

logger = setup_logger(__name__)

TRADING_DAYS = 252


class CovarianceEstimator:
    """
    Estimates and regularizes the asset covariance matrix.

    Parameters
    ----------
    returns : pd.DataFrame
        Asset return DataFrame (rows=dates, cols=tickers).
    frequency : int
        Annualization factor (252 for daily returns).
    """

    def __init__(
        self,
        returns: pd.DataFrame,
        frequency: int = TRADING_DAYS,
    ) -> None:
        self.returns = returns
        self.frequency = frequency
        self.tickers = list(returns.columns)
        self.n_assets = len(self.tickers)
        self.n_obs = len(returns)

    # ── Estimators ────────────────────────────────────────────────────────────

    def sample_covariance(self) -> pd.DataFrame:
        """
        Sample covariance matrix (maximum likelihood estimator).

        Unbiased but noisy in large dimensions. Works well when T >> N.

        Returns
        -------
        pd.DataFrame
            Annualized covariance matrix.
        """
        cov = self.returns.cov() * self.frequency
        logger.info(
            "Sample covariance: shape=%s, condition number=%.1e",
            cov.shape,
            np.linalg.cond(cov.values),
        )
        return cov

    def ledoit_wolf(self) -> pd.DataFrame:
        """
        Ledoit-Wolf shrinkage covariance matrix.

        Shrinks toward a scaled identity matrix with an analytically
        optimal shrinkage coefficient. Reduces estimation error when N/T is large.

        Returns
        -------
        pd.DataFrame
            Annualized Ledoit-Wolf covariance matrix.
        """
        lw = LedoitWolf()
        lw.fit(self.returns.values)
        cov = lw.covariance_ * self.frequency
        logger.info(
            "Ledoit-Wolf shrinkage: α=%.4f, condition number=%.1e",
            lw.shrinkage_,
            np.linalg.cond(cov),
        )
        return pd.DataFrame(cov, index=self.tickers, columns=self.tickers)

    def oracle_approximating_shrinkage(self) -> pd.DataFrame:
        """
        Oracle Approximating Shrinkage (OAS) estimator.

        A refinement of Ledoit-Wolf that can outperform it when the
        Gaussian assumption holds approximately.

        Returns
        -------
        pd.DataFrame
            Annualized OAS covariance matrix.
        """
        oas = OAS()
        oas.fit(self.returns.values)
        cov = oas.covariance_ * self.frequency
        logger.info(
            "OAS shrinkage: α=%.4f, condition number=%.1e",
            oas.shrinkage_,
            np.linalg.cond(cov),
        )
        return pd.DataFrame(cov, index=self.tickers, columns=self.tickers)

    def constant_correlation(self) -> pd.DataFrame:
        """
        Ledoit-Wolf shrinkage toward a Constant Correlation matrix.

        The target is a matrix where all pairwise correlations are set
        equal to the cross-sectional average correlation. Often more
        appropriate for equity universes.

        Returns
        -------
        pd.DataFrame
            Annualized constant-correlation shrinkage matrix.
        """
        S = self.returns.cov().values  # Sample cov (daily)
        n = S.shape[0]
        T = self.n_obs

        # Compute sample correlations
        std = np.sqrt(np.diag(S))
        corr = S / np.outer(std, std)
        np.fill_diagonal(corr, 0)

        # Average correlation (off-diagonal)
        rho_bar = corr.sum() / (n * (n - 1))
        logger.info("Constant correlation: ρ_bar=%.4f", rho_bar)

        # Target: F = ρ_bar * outer(std, std); diagonal = S_ii
        F = rho_bar * np.outer(std, std)
        np.fill_diagonal(F, np.diag(S))

        # Analytical shrinkage intensity (Ledoit & Wolf 2004)
        # Simplified formula
        alpha = self._cc_shrinkage_intensity(S, F, T)
        cov_cc = (1 - alpha) * S + alpha * F
        cov_cc = cov_cc * self.frequency

        return pd.DataFrame(cov_cc, index=self.tickers, columns=self.tickers)

    @staticmethod
    def _cc_shrinkage_intensity(S: np.ndarray, F: np.ndarray, T: int) -> float:
        """Compute shrinkage intensity for constant correlation target."""
        n = S.shape[0]
        mu = (np.trace(S @ S) + np.trace(S) ** 2) / ((T + 1 - 2) * n)
        delta = np.linalg.norm(F - S, "fro") ** 2 / n
        alpha = min(mu / delta, 1.0) if delta > 0 else 0.0
        return float(alpha)

    def exponential_weighted(self, halflife: int = 63) -> pd.DataFrame:
        """
        Exponentially weighted covariance matrix.

        Recent observations receive exponentially higher weight,
        making the estimate more responsive to recent volatility regimes.

        Parameters
        ----------
        halflife : int
            Half-life of the exponential decay in trading days.

        Returns
        -------
        pd.DataFrame
            Annualized EW covariance matrix.
        """
        ew_cov = self.returns.ewm(halflife=halflife).cov().iloc[
            -self.n_assets :
        ]
        ew_cov.index = ew_cov.index.droplevel(0)
        cov = ew_cov.values * self.frequency
        logger.info("Exponential weighted cov: halflife=%d days", halflife)
        return pd.DataFrame(cov, index=self.tickers, columns=self.tickers)

    def estimate(self, method: str = "ledoit_wolf") -> pd.DataFrame:
        """
        Dispatch covariance estimation to the requested method.

        Parameters
        ----------
        method : str
            One of: 'sample', 'ledoit_wolf', 'oas', 'constant_correlation',
            'exponential_weighted'.

        Returns
        -------
        pd.DataFrame
            Annualized covariance matrix.
        """
        dispatch = {
            "sample": self.sample_covariance,
            "ledoit_wolf": self.ledoit_wolf,
            "oas": self.oracle_approximating_shrinkage,
            "constant_correlation": self.constant_correlation,
            "exponential_weighted": self.exponential_weighted,
        }
        if method not in dispatch:
            raise ValueError(
                f"Unknown covariance method '{method}'. "
                f"Choose from: {list(dispatch)}"
            )
        cov = dispatch[method]()
        cov = self._ensure_positive_definite(cov)
        return cov

    # ── Correlation ───────────────────────────────────────────────────────────

    def correlation_matrix(
        self, cov: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Compute correlation matrix from covariance.

        Parameters
        ----------
        cov : pd.DataFrame, optional
            Covariance matrix. Defaults to sample covariance.

        Returns
        -------
        pd.DataFrame
            Correlation matrix in [-1, 1].
        """
        if cov is None:
            cov = self.sample_covariance()
        std = np.sqrt(np.diag(cov.values))
        corr = cov.values / np.outer(std, std)
        np.fill_diagonal(corr, 1.0)
        return pd.DataFrame(corr, index=cov.index, columns=cov.columns)

    # ── Rolling ───────────────────────────────────────────────────────────────

    def rolling_volatility(self, window: int = 63) -> pd.DataFrame:
        """
        Compute rolling annualized volatility per asset.

        Parameters
        ----------
        window : int
            Rolling window in trading days.

        Returns
        -------
        pd.DataFrame
            Rolling volatility DataFrame.
        """
        return self.returns.rolling(window).std() * np.sqrt(self.frequency)

    def rolling_correlation(
        self, asset_a: str, asset_b: str, window: int = 63
    ) -> pd.Series:
        """
        Compute rolling correlation between two assets.

        Parameters
        ----------
        asset_a : str
            First ticker.
        asset_b : str
            Second ticker.
        window : int
            Rolling window in trading days.

        Returns
        -------
        pd.Series
            Rolling correlation series.
        """
        if asset_a not in self.tickers or asset_b not in self.tickers:
            raise ValueError(f"Assets {asset_a} or {asset_b} not in universe.")
        return (
            self.returns[asset_a]
            .rolling(window)
            .corr(self.returns[asset_b])
            .rename(f"Corr({asset_a},{asset_b})")
        )

    # ── Validation ────────────────────────────────────────────────────────────

    def _ensure_positive_definite(self, cov: pd.DataFrame) -> pd.DataFrame:
        """
        Ensure the covariance matrix is positive definite.

        If not, apply the nearest positive-definite correction (Higham 1988).
        """
        mat = cov.values
        if not is_positive_definite(mat):
            logger.warning(
                "Covariance matrix is not positive definite. "
                "Applying nearest-PD correction."
            )
            mat = nearest_positive_definite(mat)
        return pd.DataFrame(mat, index=cov.index, columns=cov.columns)

    def condition_number(self, cov: pd.DataFrame) -> float:
        """Return the condition number of the covariance matrix."""
        return float(np.linalg.cond(cov.values))

    def effective_rank(self, cov: pd.DataFrame) -> float:
        """
        Compute effective rank: exp(H) where H = spectral entropy.

        A low effective rank indicates high collinearity and concentrated
        risk in a few eigenvectors.
        """
        eigvals = np.linalg.eigvalsh(cov.values)
        eigvals = eigvals[eigvals > 0]
        p = eigvals / eigvals.sum()
        entropy = -np.sum(p * np.log(p + 1e-15))
        return float(np.exp(entropy))
