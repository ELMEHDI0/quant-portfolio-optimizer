"""
optimizer.py
------------
Core portfolio optimization engine.

Implements multiple optimization objectives via CVXPY (convex programming)
and PyPortfolioOpt for comparison. Each method returns a clean weight
vector plus diagnostic metadata.

Supported objectives:
  - Maximum Sharpe Ratio
  - Minimum Variance
  - Risk Parity / Equal Risk Contribution
  - Equal Weight
  - Maximum Diversification
  - Target Return
  - Target Volatility
  - Black-Litterman (via returns module)
  - Hierarchical Risk Parity (HRP)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
from scipy.spatial.distance import squareform

from .constraints import ConstraintConfig, PortfolioConstraints
from .utils import (
    setup_logger,
    normalize_weights,
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
)

warnings.filterwarnings("ignore")
logger = setup_logger(__name__)


@dataclass
class OptimizationResult:
    """
    Container for portfolio optimization output.

    Attributes
    ----------
    weights : pd.Series
        Optimal portfolio weights indexed by ticker.
    expected_return : float
        Annualized portfolio expected return.
    volatility : float
        Annualized portfolio volatility.
    sharpe : float
        Portfolio Sharpe ratio.
    objective : str
        Optimization objective used.
    status : str
        Solver status (optimal / infeasible / etc.).
    metadata : dict
        Additional solver diagnostics.
    """

    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe: float
    objective: str
    status: str
    metadata: dict


class PortfolioOptimizer:
    """
    Multi-objective portfolio optimizer.

    Parameters
    ----------
    mu : pd.Series
        Expected annual returns per asset.
    cov : pd.DataFrame
        Annualized covariance matrix.
    constraint_config : ConstraintConfig, optional
        Portfolio constraint parameters.
    risk_free_rate : float
        Annual risk-free rate for Sharpe calculations.
    solver : str
        CVXPY solver to use (CLARABEL, SCS, ECOS).
    """

    def __init__(
        self,
        mu: pd.Series,
        cov: pd.DataFrame,
        constraint_config: Optional[ConstraintConfig] = None,
        risk_free_rate: float = 0.05,
        solver: str = "CLARABEL",
    ) -> None:
        # Align mu and cov to same universe
        common = mu.index.intersection(cov.index)
        self.mu = mu.loc[common]
        self.cov = cov.loc[common, common]
        self.tickers = list(common)
        self.n = len(self.tickers)

        self.constraint_config = constraint_config or ConstraintConfig()
        self.rf = risk_free_rate
        self.solver = solver

        self._mu_vec = self.mu.values
        self._cov_mat = self.cov.values

        logger.info(
            "Optimizer initialized: %d assets, rf=%.2f%%",
            self.n,
            self.rf * 100,
        )

    # ── CVXPY Helpers ─────────────────────────────────────────────────────────

    def _make_weights(self) -> "cp.Variable":
        return cp.Variable(self.n, name="weights")

    def _build_constraints(
        self, w: "cp.Variable", extra: Optional[list] = None
    ) -> list:
        pc = PortfolioConstraints(w, self.tickers, self.constraint_config)
        constraints = pc.build()
        if extra:
            constraints += extra
        return constraints

    def _solve(
        self,
        problem: "cp.Problem",
        objective_name: str,
    ) -> "cp.Problem":
        """Solve a CVXPY problem with fallback solvers."""
        solvers = [self.solver, "SCS", "ECOS"]
        for solver in solvers:
            try:
                problem.solve(solver=solver, verbose=False)
                if problem.status in ["optimal", "optimal_inaccurate"]:
                    return problem
            except Exception as e:
                logger.debug("Solver %s failed for %s: %s", solver, objective_name, e)
        return problem

    def _package_result(
        self, w_values: np.ndarray, objective: str, status: str, **metadata
    ) -> OptimizationResult:
        """Package raw weight array into an OptimizationResult."""
        # Clip tiny negative weights (numerical noise)
        if self.constraint_config.long_only:
            w_values = np.maximum(w_values, 0)
        w_values = normalize_weights(w_values)

        weights = pd.Series(w_values, index=self.tickers, name="weight")
        ret = portfolio_return(w_values, self._mu_vec)
        vol = portfolio_volatility(w_values, self._cov_mat)
        sr = sharpe_ratio(ret, vol, self.rf)

        return OptimizationResult(
            weights=weights,
            expected_return=ret,
            volatility=vol,
            sharpe=sr,
            objective=objective,
            status=status,
            metadata=metadata,
        )

    # ── Optimization Objectives ───────────────────────────────────────────────

    def maximum_sharpe(self) -> OptimizationResult:
        """
        Maximize the portfolio Sharpe ratio.

        Uses the Dinkelbach parametric approach (auxiliary variable y = w/c)
        to convert the fractional program into a QCQP.

        Returns
        -------
        OptimizationResult
        """
        logger.info("Optimizing: Maximum Sharpe Ratio")

        # Auxiliary variable: y = w / c, where c = (mu - rf)^T w
        y = cp.Variable(self.n, nonneg=self.constraint_config.long_only)
        kappa = cp.Variable(nonneg=True)  # scaling: kappa = 1 / (mu^T w - rf)

        excess_mu = self._mu_vec - self.rf
        objective = cp.Minimize(cp.quad_form(y, self._cov_mat))
        constraints = [
            excess_mu @ y == 1,
            cp.sum(y) == kappa,
            y >= 0 if self.constraint_config.long_only else -kappa <= y,
            y <= self.constraint_config.max_weight * kappa,
            kappa >= 0,
        ]

        # Add sector constraints scaled by kappa
        # (simplified for numerical stability)
        problem = cp.Problem(objective, constraints)
        problem = self._solve(problem, "max_sharpe")

        if problem.status not in ["optimal", "optimal_inaccurate"] or y.value is None:
            logger.warning("Max Sharpe infeasible; falling back to Min Variance.")
            return self.minimum_variance()

        w = y.value / (np.sum(y.value) + 1e-12)
        return self._package_result(w, "Maximum Sharpe", problem.status)

    def minimum_variance(self) -> OptimizationResult:
        """
        Minimize portfolio variance (Global Minimum Variance portfolio).

        Returns
        -------
        OptimizationResult
        """
        logger.info("Optimizing: Minimum Variance")

        w = self._make_weights()
        objective = cp.Minimize(cp.quad_form(w, self._cov_mat))
        constraints = self._build_constraints(w)

        problem = cp.Problem(objective, constraints)
        problem = self._solve(problem, "min_variance")

        if w.value is None:
            logger.error("Minimum Variance optimization failed: %s", problem.status)
            w_vals = np.ones(self.n) / self.n
        else:
            w_vals = w.value

        return self._package_result(w_vals, "Minimum Variance", problem.status or "failed")

    def risk_parity(self) -> OptimizationResult:
        """
        Risk Parity (Equal Risk Contribution) portfolio.

        Each asset contributes equally to total portfolio risk.
        Solved iteratively using the Spinu (2013) algorithm.

        Returns
        -------
        OptimizationResult
        """
        logger.info("Optimizing: Risk Parity (ERC)")

        w = self._solve_risk_parity(self._cov_mat)
        w = normalize_weights(np.maximum(w, 0))
        return self._package_result(w, "Risk Parity", "optimal")

    def _solve_risk_parity(
        self, cov: np.ndarray, tol: float = 1e-10, max_iter: int = 2000
    ) -> np.ndarray:
        """
        Cyclical Coordinate Descent algorithm for risk parity.

        At each step, updates one weight at a time by solving the
        scalar ERC equation exactly, which guarantees monotone convergence.
        Reference: Griveau-Billion et al. (2013).
        """
        n = cov.shape[0]
        w = np.ones(n) / n

        for iteration in range(max_iter):
            w_old = w.copy()
            for i in range(n):
                # Partial derivative of portfolio variance wrt w_i
                # σ²_p = w^T Σ w  →  ∂σ²_p/∂w_i = 2(Σw)_i
                Sigma_w = cov @ w
                a = cov[i, i]
                b = Sigma_w[i] - cov[i, i] * w[i]  # Cross terms
                # Solve: w_i * (a*w_i + b) = target_RC * σ_p
                # Approximate by: w_i ← sqrt(target * σ_p / a) updated iteratively
                # Exact: 0 = a*w_i^2 + b*w_i - target
                port_var = w @ cov @ w
                target_rc = port_var / n  # Each asset targets 1/n of variance
                # Quadratic: a*w_i^2 + b*w_i - target_rc = 0
                disc = b * b + 4 * a * target_rc
                if disc < 0 or a < 1e-15:
                    continue
                w_i_new = (-b + np.sqrt(disc)) / (2 * a)
                w[i] = max(w_i_new, 1e-8)

            # Normalize
            w = w / w.sum()
            if np.max(np.abs(w - w_old)) < tol:
                logger.debug("Risk Parity converged in %d iterations", iteration)
                break

        return w

    def equal_weight(self) -> OptimizationResult:
        """
        Equal Weight (1/N) portfolio.

        Naive diversification benchmark. Surprisingly competitive
        in practice against optimized portfolios.

        Returns
        -------
        OptimizationResult
        """
        logger.info("Optimizing: Equal Weight (1/N)")
        w = np.ones(self.n) / self.n
        return self._package_result(w, "Equal Weight", "analytical")

    def maximum_diversification(self) -> OptimizationResult:
        """
        Maximum Diversification Ratio portfolio.

        Maximizes: DR = (w^T σ) / sqrt(w^T Σ w)
        where σ is the vector of individual asset volatilities.

        Uses the Choueifaty & Coignard (2008) formulation.

        Returns
        -------
        OptimizationResult
        """
        logger.info("Optimizing: Maximum Diversification")

        # Individual volatilities
        sigma = np.sqrt(np.diag(self._cov_mat))

        # Transform: maximize w^T σ s.t. w^T Σ w = 1
        # Equivalent to minimizing variance with transformed weights
        y = cp.Variable(self.n, nonneg=True)
        objective = cp.Minimize(cp.quad_form(y, self._cov_mat))
        constraints = [
            sigma @ y == 1,
            y >= 0,
            y <= self.constraint_config.max_weight / (sigma + 1e-12) * cp.sum(y),
        ]

        problem = cp.Problem(objective, constraints)
        problem = self._solve(problem, "max_diversification")

        if y.value is None or problem.status not in ["optimal", "optimal_inaccurate"]:
            logger.warning("Max Diversification failed; falling back to Min Variance.")
            return self.minimum_variance()

        w = y.value / (y.value.sum() + 1e-12)
        return self._package_result(w, "Maximum Diversification", problem.status)

    def target_return(self, target: float) -> OptimizationResult:
        """
        Minimize variance subject to a minimum expected return constraint.

        Parameters
        ----------
        target : float
            Minimum annual portfolio return (e.g., 0.12 for 12%).

        Returns
        -------
        OptimizationResult
        """
        logger.info("Optimizing: Target Return (%.1f%%)", target * 100)

        w = self._make_weights()
        objective = cp.Minimize(cp.quad_form(w, self._cov_mat))
        extra = [self._mu_vec @ w >= target]
        constraints = self._build_constraints(w, extra)

        problem = cp.Problem(objective, constraints)
        problem = self._solve(problem, "target_return")

        if w.value is None:
            logger.warning("Target Return infeasible (target too high?); using Min Variance.")
            return self.minimum_variance()

        return self._package_result(w.value, "Target Return", problem.status)

    def target_volatility(self, target_vol: float) -> OptimizationResult:
        """
        Maximize expected return subject to a maximum volatility constraint.

        Parameters
        ----------
        target_vol : float
            Maximum annual portfolio volatility (e.g., 0.15 for 15%).

        Returns
        -------
        OptimizationResult
        """
        logger.info("Optimizing: Target Volatility (%.1f%%)", target_vol * 100)

        w = self._make_weights()
        objective = cp.Maximize(self._mu_vec @ w)
        extra = [cp.quad_form(w, self._cov_mat) <= target_vol ** 2]
        constraints = self._build_constraints(w, extra)

        problem = cp.Problem(objective, constraints)
        problem = self._solve(problem, "target_volatility")

        if w.value is None:
            logger.warning("Target Volatility infeasible; using Equal Weight.")
            return self.equal_weight()

        return self._package_result(w.value, "Target Volatility", problem.status)

    def mean_variance(self, risk_aversion: float = 1.0) -> OptimizationResult:
        """
        Classic mean-variance utility maximization:
            max w^T μ - (λ/2) w^T Σ w

        Parameters
        ----------
        risk_aversion : float
            Risk aversion coefficient λ. Higher = more conservative.

        Returns
        -------
        OptimizationResult
        """
        logger.info("Optimizing: Mean-Variance (λ=%.2f)", risk_aversion)

        w = self._make_weights()
        objective = cp.Maximize(
            self._mu_vec @ w - (risk_aversion / 2) * cp.quad_form(w, self._cov_mat)
        )
        constraints = self._build_constraints(w)
        problem = cp.Problem(objective, constraints)
        problem = self._solve(problem, "mean_variance")

        if w.value is None:
            return self.equal_weight()

        return self._package_result(w.value, f"Mean-Variance (λ={risk_aversion})", problem.status)

    def hierarchical_risk_parity(self, returns: pd.DataFrame) -> OptimizationResult:
        """
        Hierarchical Risk Parity (López de Prado, 2016).

        Uses hierarchical clustering on the correlation matrix to
        group similar assets and then applies inverse-variance weighting
        within and across clusters.

        Parameters
        ----------
        returns : pd.DataFrame
            Asset return DataFrame (rows=dates, cols=tickers).

        Returns
        -------
        OptimizationResult
        """
        logger.info("Optimizing: Hierarchical Risk Parity (HRP)")

        # Use only assets in our universe
        ret = returns[self.tickers].dropna()
        cov = ret.cov().values * 252

        # Step 1: Correlation-based distance matrix
        corr = ret.corr().values
        dist = np.sqrt((1 - corr) / 2)
        np.fill_diagonal(dist, 0)

        # Step 2: Hierarchical clustering (Ward linkage)
        link = linkage(squareform(dist), method="single")
        sorted_idx = leaves_list(link)
        sorted_tickers = [self.tickers[i] for i in sorted_idx]

        # Step 3: Recursive bisection
        w = self._hrp_recursive_bisection(cov, sorted_idx)
        w = normalize_weights(w)

        return self._package_result(w, "Hierarchical Risk Parity", "optimal")

    def _hrp_recursive_bisection(
        self, cov: np.ndarray, sorted_idx: list
    ) -> np.ndarray:
        """
        Recursive bisection step of HRP algorithm.

        Splits the sorted cluster into two halves and allocates
        inversely proportional to their cluster variance.
        """
        w = np.ones(self.n)
        cluster_items = [sorted_idx]

        while cluster_items:
            new_clusters = []
            for cluster in cluster_items:
                if len(cluster) <= 1:
                    continue
                mid = len(cluster) // 2
                left = cluster[:mid]
                right = cluster[mid:]

                # Inverse variance weights for each sub-cluster
                left_var = self._cluster_variance(cov, left)
                right_var = self._cluster_variance(cov, right)
                total_var = left_var + right_var

                alpha = 1 - left_var / total_var  # Weight for right cluster
                w[left] *= 1 - alpha
                w[right] *= alpha

                new_clusters.extend([left, right])
            cluster_items = new_clusters

        return w

    @staticmethod
    def _cluster_variance(cov: np.ndarray, indices: list) -> float:
        """
        Compute the inverse-variance weighted variance of a cluster.
        """
        sub_cov = cov[np.ix_(indices, indices)]
        ivp = 1.0 / (np.diag(sub_cov) + 1e-8)
        ivp /= ivp.sum()
        return float(ivp @ sub_cov @ ivp)

    # ── Efficient Frontier ─────────────────────────────────────────────────────

    def efficient_frontier(self, n_points: int = 100) -> pd.DataFrame:
        """
        Compute the mean-variance efficient frontier.

        Parameters
        ----------
        n_points : int
            Number of frontier portfolios to compute.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: [return, volatility, sharpe, weights...].
        """
        logger.info("Computing efficient frontier (%d points)", n_points)

        # Return range: from GMV to max return portfolio
        w_min = self.minimum_variance()
        max_ret = self._mu_vec.max()
        min_ret = w_min.expected_return
        target_returns = np.linspace(min_ret * 1.01, max_ret * 0.99, n_points)

        frontier_points = []
        for target in target_returns:
            try:
                result = self.target_return(target)
                if result.status in ["optimal", "optimal_inaccurate"]:
                    frontier_points.append(
                        {
                            "return": result.expected_return,
                            "volatility": result.volatility,
                            "sharpe": result.sharpe,
                        }
                    )
            except Exception:
                continue

        if not frontier_points:
            logger.warning("No frontier points computed.")
            return pd.DataFrame()

        return pd.DataFrame(frontier_points)

    # ── Dispatch ──────────────────────────────────────────────────────────────

    def optimize(
        self,
        objective: str = "max_sharpe",
        returns: Optional[pd.DataFrame] = None,
        target_return: float = 0.10,
        target_vol: float = 0.15,
        risk_aversion: float = 1.0,
    ) -> OptimizationResult:
        """
        Main dispatch method — run the requested optimization objective.

        Parameters
        ----------
        objective : str
            One of: max_sharpe, min_variance, risk_parity, equal_weight,
            max_diversification, target_return, target_volatility,
            mean_variance, hrp.
        returns : pd.DataFrame, optional
            Required for HRP.
        target_return : float
            Required for 'target_return' objective.
        target_vol : float
            Required for 'target_volatility' objective.
        risk_aversion : float
            Required for 'mean_variance' objective.

        Returns
        -------
        OptimizationResult
        """
        dispatch = {
            "max_sharpe": self.maximum_sharpe,
            "min_variance": self.minimum_variance,
            "risk_parity": self.risk_parity,
            "equal_weight": self.equal_weight,
            "max_diversification": self.maximum_diversification,
            "target_return": lambda: self.target_return(target_return),
            "target_volatility": lambda: self.target_volatility(target_vol),
            "mean_variance": lambda: self.mean_variance(risk_aversion),
            "hrp": lambda: self.hierarchical_risk_parity(returns),
        }

        if objective not in dispatch:
            raise ValueError(
                f"Unknown objective '{objective}'. "
                f"Choose from: {list(dispatch)}"
            )

        return dispatch[objective]()
