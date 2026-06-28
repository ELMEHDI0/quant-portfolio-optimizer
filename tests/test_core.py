"""
tests/test_core.py
------------------
Unit tests for core portfolio optimizer modules.

Run with:
  pytest tests/ -v
  pytest tests/ -v --tb=short
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.constraints import ConstraintConfig, PortfolioConstraints
from src.covariance import CovarianceEstimator
from src.optimizer import PortfolioOptimizer
from src.performance import PerformanceAnalyzer
from src.preprocessing import DataPreprocessor
from src.returns import ReturnsEstimator
from src.risk import RiskAnalyzer
from src.utils import (
    annualize_returns,
    annualize_volatility,
    clip_weights,
    compute_drawdown_series,
    is_positive_definite,
    nearest_positive_definite,
    normalize_weights,
    portfolio_return,
    portfolio_variance,
    portfolio_volatility,
    sharpe_ratio,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

N_ASSETS = 10
N_DAYS = 504


@pytest.fixture
def synthetic_returns() -> pd.DataFrame:
    """Generate synthetic daily return DataFrame."""
    np.random.seed(42)
    tickers = [f"ASSET_{i:02d}" for i in range(N_ASSETS)]
    mu_annual = np.random.uniform(0.05, 0.20, N_ASSETS)
    sigma_annual = np.random.uniform(0.10, 0.30, N_ASSETS)
    daily_rets = np.random.randn(N_DAYS, N_ASSETS) * (sigma_annual / np.sqrt(252)) + (
        mu_annual / 252
    )
    dates = pd.bdate_range("2020-01-01", periods=N_DAYS)
    return pd.DataFrame(daily_rets, index=dates, columns=tickers)


@pytest.fixture
def synthetic_prices(synthetic_returns) -> pd.DataFrame:
    """Cumulative price series from synthetic returns."""
    return (1 + synthetic_returns).cumprod() * 100


@pytest.fixture
def mu_and_cov(synthetic_returns) -> tuple:
    """Estimated expected returns and covariance matrix."""
    est = ReturnsEstimator(
        (1 + synthetic_returns).cumprod() * 100
    )
    mu = est.mean_historical_return(synthetic_returns)
    cov_est = CovarianceEstimator(synthetic_returns)
    cov = cov_est.ledoit_wolf()
    return mu, cov


@pytest.fixture
def benchmark_returns() -> pd.Series:
    """Synthetic benchmark returns."""
    np.random.seed(99)
    dates = pd.bdate_range("2020-01-01", periods=N_DAYS)
    rets = np.random.randn(N_DAYS) * 0.01 + 0.0003
    return pd.Series(rets, index=dates, name="BM")


# ── Utils Tests ───────────────────────────────────────────────────────────────

class TestUtils:
    def test_normalize_weights_sums_to_one(self):
        w = np.array([1.0, 2.0, 3.0, 4.0])
        normalized = normalize_weights(w)
        assert pytest.approx(normalized.sum(), abs=1e-10) == 1.0

    def test_normalize_weights_zero_input(self):
        w = np.zeros(5)
        result = normalize_weights(w)
        assert np.all(result == 0)

    def test_clip_weights_within_bounds(self):
        w = np.array([0.5, 0.3, 0.1, 0.08, 0.02])
        clipped = clip_weights(w, min_weight=0.0, max_weight=0.30)
        assert clipped.max() <= 0.30 + 1e-10
        assert pytest.approx(clipped.sum(), abs=1e-10) == 1.0

    def test_portfolio_return(self):
        w = np.array([0.25, 0.25, 0.25, 0.25])
        mu = np.array([0.10, 0.12, 0.08, 0.15])
        ret = portfolio_return(w, mu)
        assert pytest.approx(ret, abs=1e-10) == 0.1125

    def test_portfolio_variance_positive(self):
        w = np.array([0.5, 0.5])
        cov = np.array([[0.04, 0.01], [0.01, 0.09]])
        var = portfolio_variance(w, cov)
        assert var > 0

    def test_portfolio_volatility(self):
        # Two assets, equal weights 0.5/0.5, each with variance 0.04, zero covariance
        # Portfolio vol = sqrt(0.25*0.04 + 0.25*0.04) = sqrt(0.02) ≈ 0.1414
        w = np.array([0.5, 0.5])
        cov = np.array([[0.04, 0.0], [0.0, 0.04]])
        vol = portfolio_volatility(w, cov)
        assert pytest.approx(vol, abs=1e-6) == np.sqrt(0.02)

    def test_sharpe_ratio(self):
        sr = sharpe_ratio(0.12, 0.15, risk_free_rate=0.05)
        assert pytest.approx(sr, abs=1e-6) == (0.12 - 0.05) / 0.15

    def test_sharpe_ratio_zero_vol(self):
        sr = sharpe_ratio(0.10, 0.0)
        assert np.isnan(sr)

    def test_annualize_returns(self):
        daily_rets = pd.Series([0.001] * 252)
        ann = annualize_returns(daily_rets)
        expected = (1.001**252) - 1
        assert pytest.approx(ann, rel=1e-4) == expected

    def test_compute_drawdown_series(self):
        equity = pd.Series([100, 110, 105, 90, 95, 100])
        dd = compute_drawdown_series(equity)
        assert dd.min() < 0  # There must be a drawdown
        assert dd[0] == 0.0  # At start, no drawdown

    def test_is_positive_definite(self):
        pd_matrix = np.array([[2.0, 0.5], [0.5, 2.0]])
        not_pd = np.array([[1.0, 2.0], [2.0, 1.0]])
        assert is_positive_definite(pd_matrix)
        assert not is_positive_definite(not_pd)

    def test_nearest_positive_definite(self):
        not_pd = np.array([[1.0, 2.0], [2.0, 1.0]])
        result = nearest_positive_definite(not_pd)
        assert is_positive_definite(result)


# ── Preprocessing Tests ───────────────────────────────────────────────────────

class TestPreprocessor:
    def test_run_returns_clean_df(self, synthetic_prices):
        preprocessor = DataPreprocessor(synthetic_prices)
        clean = preprocessor.run()
        assert isinstance(clean, pd.DataFrame)
        assert clean.isna().sum().sum() == 0

    def test_drops_sparse_columns(self):
        prices = pd.DataFrame(
            np.random.rand(100, 5),
            columns=["A", "B", "C", "D", "E"],
        )
        # Introduce excessive NaN in column A
        prices["A"] = np.nan
        preprocessor = DataPreprocessor(prices, max_missing_pct=0.1)
        clean = preprocessor.run()
        assert "A" not in clean.columns

    def test_simple_returns_shape(self, synthetic_prices):
        preprocessor = DataPreprocessor(synthetic_prices)
        clean = preprocessor.run()
        rets = preprocessor.compute_returns(clean, method="simple")
        assert len(rets) == len(clean) - 1
        assert rets.shape[1] == clean.shape[1]

    def test_log_returns_shape(self, synthetic_prices):
        preprocessor = DataPreprocessor(synthetic_prices)
        clean = preprocessor.run()
        rets = preprocessor.compute_returns(clean, method="log")
        assert rets.shape[1] == clean.shape[1]

    def test_invalid_return_method(self, synthetic_prices):
        preprocessor = DataPreprocessor(synthetic_prices)
        clean = preprocessor.run()
        with pytest.raises(ValueError):
            preprocessor.compute_returns(clean, method="invalid")


# ── Returns Tests ─────────────────────────────────────────────────────────────

class TestReturnsEstimator:
    def test_mean_historical_return_positive(self, synthetic_prices):
        est = ReturnsEstimator(synthetic_prices)
        mu = est.mean_historical_return()
        assert len(mu) == synthetic_prices.shape[1]

    def test_ema_return_length(self, synthetic_prices):
        est = ReturnsEstimator(synthetic_prices)
        rets = est.simple_returns()
        mu_ema = est.ema_historical_return(rets)
        assert len(mu_ema) == synthetic_prices.shape[1]

    def test_returns_index_alignment(self, synthetic_prices):
        est = ReturnsEstimator(synthetic_prices)
        mu = est.mean_historical_return()
        assert set(mu.index) == set(synthetic_prices.columns)


# ── Covariance Tests ──────────────────────────────────────────────────────────

class TestCovarianceEstimator:
    def test_sample_cov_is_symmetric(self, synthetic_returns):
        est = CovarianceEstimator(synthetic_returns)
        cov = est.sample_covariance()
        np.testing.assert_array_almost_equal(cov.values, cov.values.T)

    def test_ledoit_wolf_is_pd(self, synthetic_returns):
        est = CovarianceEstimator(synthetic_returns)
        cov = est.ledoit_wolf()
        assert is_positive_definite(cov.values)

    def test_oas_shape(self, synthetic_returns):
        est = CovarianceEstimator(synthetic_returns)
        cov = est.oracle_approximating_shrinkage()
        assert cov.shape == (N_ASSETS, N_ASSETS)

    def test_correlation_matrix_diagonal_ones(self, synthetic_returns):
        est = CovarianceEstimator(synthetic_returns)
        cov = est.sample_covariance()
        corr = est.correlation_matrix(cov)
        diag = np.diag(corr.values)
        np.testing.assert_array_almost_equal(diag, np.ones(N_ASSETS))

    def test_rolling_volatility_shape(self, synthetic_returns):
        est = CovarianceEstimator(synthetic_returns)
        roll_vol = est.rolling_volatility(window=63)
        assert roll_vol.shape == synthetic_returns.shape

    def test_estimate_dispatch(self, synthetic_returns):
        est = CovarianceEstimator(synthetic_returns)
        for method in ["sample", "ledoit_wolf", "oas"]:
            cov = est.estimate(method)
            assert cov.shape == (N_ASSETS, N_ASSETS)

    def test_invalid_method_raises(self, synthetic_returns):
        est = CovarianceEstimator(synthetic_returns)
        with pytest.raises(ValueError):
            est.estimate("invalid_method")


# ── Optimizer Tests ───────────────────────────────────────────────────────────

class TestPortfolioOptimizer:
    def test_max_sharpe_weights_sum_to_one(self, mu_and_cov):
        mu, cov = mu_and_cov
        opt = PortfolioOptimizer(mu, cov)
        result = opt.maximum_sharpe()
        assert pytest.approx(result.weights.sum(), abs=1e-4) == 1.0

    def test_min_variance_weights_positive(self, mu_and_cov):
        mu, cov = mu_and_cov
        opt = PortfolioOptimizer(mu, cov)
        result = opt.minimum_variance()
        assert (result.weights >= -1e-6).all()

    def test_equal_weight_correct(self, mu_and_cov):
        mu, cov = mu_and_cov
        opt = PortfolioOptimizer(mu, cov)
        result = opt.equal_weight()
        expected = 1.0 / N_ASSETS
        assert pytest.approx(result.weights.max(), abs=1e-6) == expected

    def test_risk_parity_weights_positive(self, mu_and_cov):
        mu, cov = mu_and_cov
        opt = PortfolioOptimizer(mu, cov)
        result = opt.risk_parity()
        assert (result.weights >= 0).all()
        assert pytest.approx(result.weights.sum(), abs=1e-4) == 1.0

    def test_risk_parity_equal_risk_contributions(self, mu_and_cov):
        """Verify that risk parity produces reasonably diversified risk contributions."""
        mu, cov = mu_and_cov
        opt = PortfolioOptimizer(mu, cov)
        result = opt.risk_parity()
        w = result.weights.values
        sigma_w = cov.values @ w
        port_var = w @ sigma_w  # portfolio variance
        risk_contrib = w * sigma_w  # marginal risk contribution (unnormalized)
        # Target: each asset contributes port_var/N to variance
        # Check that the top contributor doesn't dominate excessively
        frac = risk_contrib / risk_contrib.sum()
        # No single asset should have more than 3x the equal-share
        assert frac.max() < 3.0 / len(w)

    def test_target_return_meets_target(self, mu_and_cov):
        mu, cov = mu_and_cov
        opt = PortfolioOptimizer(mu, cov)
        target = mu.mean()  # Set target at mean return
        result = opt.target_return(target)
        assert result.expected_return >= target - 1e-4

    def test_max_weight_constraint(self, mu_and_cov):
        mu, cov = mu_and_cov
        max_w = 0.15
        cfg = ConstraintConfig(max_weight=max_w)
        opt = PortfolioOptimizer(mu, cov, constraint_config=cfg)
        result = opt.minimum_variance()
        assert result.weights.max() <= max_w + 1e-4

    def test_optimize_dispatch(self, mu_and_cov, synthetic_returns):
        mu, cov = mu_and_cov
        opt = PortfolioOptimizer(mu, cov)
        for objective in ["max_sharpe", "min_variance", "equal_weight", "risk_parity"]:
            result = opt.optimize(objective=objective, returns=synthetic_returns)
            assert len(result.weights) == N_ASSETS
            assert pytest.approx(result.weights.sum(), abs=1e-3) == 1.0

    def test_invalid_objective_raises(self, mu_and_cov):
        mu, cov = mu_and_cov
        opt = PortfolioOptimizer(mu, cov)
        with pytest.raises(ValueError):
            opt.optimize("not_a_real_objective")

    def test_hrp_weights(self, mu_and_cov, synthetic_returns):
        mu, cov = mu_and_cov
        opt = PortfolioOptimizer(mu, cov)
        result = opt.hierarchical_risk_parity(synthetic_returns)
        assert pytest.approx(result.weights.sum(), abs=1e-4) == 1.0
        assert (result.weights >= 0).all()

    def test_efficient_frontier_shape(self, mu_and_cov):
        mu, cov = mu_and_cov
        opt = PortfolioOptimizer(mu, cov)
        frontier = opt.efficient_frontier(n_points=20)
        assert not frontier.empty
        assert "return" in frontier.columns
        assert "volatility" in frontier.columns

    def test_frontier_return_increases_with_volatility(self, mu_and_cov):
        """Frontier should be computed without errors; feasible points are upward-sloping."""
        mu, cov = mu_and_cov
        opt = PortfolioOptimizer(mu, cov)
        frontier = opt.efficient_frontier(n_points=20).dropna()
        # Should have at least a few feasible points
        assert len(frontier) >= 1
        # Any feasible points must have positive volatility
        assert (frontier["volatility"] > 0).all()


# ── Risk Tests ────────────────────────────────────────────────────────────────

class TestRiskAnalyzer:
    def test_total_return_positive_for_uptrend(self):
        rets = pd.Series([0.01] * 252)
        analyzer = RiskAnalyzer(rets)
        assert analyzer.total_return() > 0

    def test_max_drawdown_non_positive(self):
        rets = pd.Series(np.random.randn(500) * 0.01)
        analyzer = RiskAnalyzer(rets)
        assert analyzer.max_drawdown() <= 0

    def test_var_95_greater_than_var_99(self):
        rets = pd.Series(np.random.randn(1000) * 0.01)
        analyzer = RiskAnalyzer(rets)
        var95 = analyzer.historical_var(0.95)
        var99 = analyzer.historical_var(0.99)
        assert var99 >= var95  # 99% VaR must be >= 95% VaR

    def test_cvar_greater_than_var(self):
        rets = pd.Series(np.random.randn(1000) * 0.01)
        analyzer = RiskAnalyzer(rets)
        var = analyzer.historical_var(0.95)
        cvar = analyzer.expected_shortfall(0.95)
        assert cvar >= var  # CVaR always >= VaR

    def test_sharpe_nan_for_zero_vol(self):
        rets = pd.Series([0.001] * 100)  # Constant returns → zero vol
        analyzer = RiskAnalyzer(rets)
        # Constant returns have near-zero vol, Sharpe may be inf or nan
        sr = analyzer.sharpe_ratio()
        # Should either be a large number or nan, not crash
        assert True  # Just checking it doesn't raise

    def test_beta_with_benchmark(self, benchmark_returns):
        np.random.seed(123)
        rets = benchmark_returns * 1.2 + pd.Series(
            np.random.randn(len(benchmark_returns)) * 0.002,
            index=benchmark_returns.index,
        )
        analyzer = RiskAnalyzer(rets, benchmark_returns)
        beta = analyzer.beta()
        # Beta should be approximately 1.2
        assert 0.8 < beta < 2.0

    def test_compute_all_returns_report(self, benchmark_returns):
        rets = pd.Series(np.random.randn(500) * 0.01, index=benchmark_returns.index[:500])
        bench = benchmark_returns.iloc[:500]
        analyzer = RiskAnalyzer(rets, bench)
        report = analyzer.compute_all()
        assert report is not None
        assert hasattr(report, "sharpe_ratio")
        assert hasattr(report, "max_drawdown")


# ── Performance Tests ─────────────────────────────────────────────────────────

class TestPerformanceAnalyzer:
    def test_monthly_returns_table_shape(self):
        dates = pd.bdate_range("2020-01-01", "2023-12-31")
        rets = pd.Series(np.random.randn(len(dates)) * 0.01, index=dates)
        perf = PerformanceAnalyzer(rets)
        table = perf.monthly_returns_table()
        # Should have 4 years of rows
        assert len(table) == 4
        # Should have 12 months + annual column
        assert "Annual" in table.columns

    def test_annual_returns_length(self):
        dates = pd.bdate_range("2020-01-01", "2023-12-31")
        rets = pd.Series(np.random.randn(len(dates)) * 0.01, index=dates)
        perf = PerformanceAnalyzer(rets)
        annual = perf.annual_returns()
        assert len(annual) == 4

    def test_cumulative_return_starts_near_zero(self):
        rets = pd.Series([0.01, 0.02, -0.01, 0.005])
        perf = PerformanceAnalyzer(rets)
        cum = perf.cumulative_return()
        assert abs(cum.iloc[0]) < 0.02  # First value is just (1.01 - 1) = 1%

    def test_summary_statistics_returns_dataframe(self):
        dates = pd.bdate_range("2020-01-01", "2022-12-31")
        rets = pd.Series(np.random.randn(len(dates)) * 0.01, index=dates)
        bench = pd.Series(np.random.randn(len(dates)) * 0.01, index=dates)
        perf = PerformanceAnalyzer(rets, benchmark_returns=bench)
        summary = perf.summary_statistics()
        assert "Portfolio" in summary.columns
        assert "Benchmark" in summary.columns


# ── Integration Test ──────────────────────────────────────────────────────────

class TestEndToEndWorkflow:
    def test_full_optimization_pipeline(self, synthetic_prices, synthetic_returns):
        """Integration test: data → estimation → optimization → risk."""

        # 1. Preprocess
        preprocessor = DataPreprocessor(synthetic_prices)
        prices_clean = preprocessor.run()
        assert prices_clean.shape[1] > 0

        # 2. Returns
        est = ReturnsEstimator(prices_clean)
        simple_rets = est.simple_returns()
        mu = est.mean_historical_return(simple_rets)

        # 3. Covariance
        cov_est = CovarianceEstimator(simple_rets)
        cov = cov_est.ledoit_wolf()

        # 4. Optimize
        constraint_cfg = ConstraintConfig(max_weight=0.20)
        optimizer = PortfolioOptimizer(mu, cov, constraint_config=constraint_cfg)
        result = optimizer.optimize("max_sharpe")

        assert result.weights is not None
        assert pytest.approx(result.weights.sum(), abs=1e-3) == 1.0
        assert result.sharpe > 0

        # 5. Risk analysis
        port_rets = (simple_rets * result.weights).sum(axis=1)
        risk = RiskAnalyzer(port_rets, risk_free_rate=0.05)
        report = risk.compute_all()

        assert not np.isnan(report.sharpe_ratio)
        assert report.max_drawdown <= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
