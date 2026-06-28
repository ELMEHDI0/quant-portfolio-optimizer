"""
backtester.py
-------------
Realistic portfolio backtesting engine.

Simulates portfolio rebalancing over historical data with:
  - Configurable rebalance schedules (monthly, quarterly, etc.)
  - Transaction costs and slippage
  - Portfolio drift between rebalances
  - Benchmark comparison
  - Full performance attribution

The engine is look-ahead free: optimization is always performed
on data available before the rebalance date.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .constraints import ConstraintConfig
from .covariance import CovarianceEstimator
from .optimizer import OptimizationResult, PortfolioOptimizer
from .returns import ReturnsEstimator
from .risk import RiskAnalyzer, RiskReport
from .utils import setup_logger, rebalance_dates

logger = setup_logger(__name__)


@dataclass
class BacktestConfig:
    """
    Configuration for the backtesting engine.

    Attributes
    ----------
    initial_capital : float
        Starting portfolio value in dollars.
    rebalance_frequency : str
        'monthly', 'quarterly', 'annual', 'weekly'.
    transaction_cost_bps : float
        One-way transaction cost in basis points.
    slippage_bps : float
        One-way slippage in basis points.
    lookback_days : int
        Training window for optimization in trading days.
    objective : str
        Optimization objective for each rebalance.
    benchmark_ticker : str
        Benchmark ticker for performance comparison.
    """

    initial_capital: float = 1_000_000.0
    rebalance_frequency: str = "monthly"
    transaction_cost_bps: float = 10.0
    slippage_bps: float = 5.0
    lookback_days: int = 504      # 2 years of training data
    objective: str = "max_sharpe"
    benchmark_ticker: str = "SPY"


@dataclass
class BacktestResult:
    """Container for backtest output."""

    portfolio_returns: pd.Series
    benchmark_returns: pd.Series
    equity_curve: pd.Series
    benchmark_equity: pd.Series
    weights_history: pd.DataFrame
    turnover_history: pd.Series
    rebalance_dates: list[pd.Timestamp]
    transaction_costs: pd.Series
    risk_report: Optional[RiskReport]
    optimization_results: list[OptimizationResult] = field(default_factory=list)


class Backtester:
    """
    Walk-forward portfolio backtesting engine.

    Parameters
    ----------
    prices : pd.DataFrame
        Full price history (index=Date, cols=tickers).
    benchmark_prices : pd.Series, optional
        Benchmark price series.
    backtest_config : BacktestConfig
        Backtesting parameters.
    constraint_config : ConstraintConfig
        Portfolio constraint parameters.
    risk_free_rate : float
        Annual risk-free rate.
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        benchmark_prices: Optional[pd.Series] = None,
        backtest_config: Optional[BacktestConfig] = None,
        constraint_config: Optional[ConstraintConfig] = None,
        risk_free_rate: float = 0.05,
    ) -> None:
        self.prices = prices.sort_index()
        self.benchmark = benchmark_prices
        self.bt_config = backtest_config or BacktestConfig()
        self.constraint_config = constraint_config or ConstraintConfig()
        self.rf = risk_free_rate

        self._cost_rate = (
            self.bt_config.transaction_cost_bps + self.bt_config.slippage_bps
        ) / 10_000

    def run(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> BacktestResult:
        """
        Execute the walk-forward backtest.

        Parameters
        ----------
        start_date : str, optional
            Backtest start date (YYYY-MM-DD). Defaults to start of price data + lookback.
        end_date : str, optional
            Backtest end date. Defaults to end of price data.

        Returns
        -------
        BacktestResult
        """
        # Determine backtest window
        all_dates = self.prices.index
        lookback = self.bt_config.lookback_days

        if start_date is None:
            start_idx = lookback
            start_date = all_dates[start_idx].strftime("%Y-%m-%d")
        if end_date is None:
            end_date = all_dates[-1].strftime("%Y-%m-%d")

        logger.info(
            "Backtesting from %s to %s | Objective: %s | Freq: %s",
            start_date,
            end_date,
            self.bt_config.objective,
            self.bt_config.rebalance_frequency,
        )

        # Generate rebalance schedule
        rb_dates = rebalance_dates(
            start_date, end_date, self.bt_config.rebalance_frequency
        )
        rb_dates = rb_dates.intersection(all_dates)

        # Initialize tracking variables
        portfolio_value = self.bt_config.initial_capital
        current_weights = np.ones(self.prices.shape[1]) / self.prices.shape[1]  # EW start

        returns_list: list[float] = []
        dates_list: list[pd.Timestamp] = []
        weights_rows: list[dict] = []
        turnover_list: list[float] = []
        cost_list: list[float] = []
        opt_results: list[OptimizationResult] = []

        # Walk forward day by day
        backtest_prices = self.prices.loc[start_date:end_date]
        simple_returns = backtest_prices.pct_change().dropna()

        for i, date in enumerate(simple_returns.index):
            # Daily portfolio return (weighted sum)
            daily_ret = float(simple_returns.iloc[i] @ current_weights)
            portfolio_value *= 1 + daily_ret
            returns_list.append(daily_ret)
            dates_list.append(date)

            # Check if this is a rebalance date
            if date in rb_dates:
                # Get training window (strictly before rebalance date)
                train_end_idx = self.prices.index.get_loc(date)
                train_start_idx = max(0, train_end_idx - lookback)
                train_prices = self.prices.iloc[train_start_idx:train_end_idx]

                new_weights, opt_result = self._optimize_on_date(
                    train_prices=train_prices,
                    prev_weights=current_weights,
                )

                if opt_result is not None:
                    opt_results.append(opt_result)

                # Compute turnover
                weight_series = pd.Series(
                    current_weights, index=self.prices.columns
                )
                new_weight_series = pd.Series(
                    new_weights, index=self.prices.columns
                )
                turnover = float((new_weight_series - weight_series).abs().sum() / 2)

                # Transaction costs
                cost = turnover * self._cost_rate
                portfolio_value *= 1 - cost

                current_weights = new_weights
                turnover_list.append(turnover)
                cost_list.append(cost * portfolio_value)
                weights_rows.append(
                    {"date": date, **dict(zip(self.prices.columns, new_weights))}
                )
            else:
                # Drift weights with market moves
                if i > 0:
                    price_relatives = (
                        1 + simple_returns.iloc[i][list(self.prices.columns)]
                    ).values
                    drifted = current_weights * price_relatives
                    total = drifted.sum()
                    current_weights = drifted / total if total > 0 else current_weights

        # Assemble results
        portfolio_returns = pd.Series(returns_list, index=dates_list, name="Portfolio")
        equity_curve = (1 + portfolio_returns).cumprod() * self.bt_config.initial_capital

        # Benchmark
        bench_rets, bench_equity = self._compute_benchmark(dates_list)

        # Turnover & costs
        turnover_series = pd.Series(
            turnover_list,
            index=[d for d in rb_dates if d in simple_returns.index],
            name="Turnover",
        ).reindex(dates_list, fill_value=0)

        cost_series = pd.Series(
            cost_list,
            index=[d for d in rb_dates if d in simple_returns.index],
            name="Transaction Cost",
        ).reindex(dates_list, fill_value=0)

        # Weights history
        weights_df = pd.DataFrame(weights_rows).set_index("date") if weights_rows else pd.DataFrame()

        # Risk report
        analyzer = RiskAnalyzer(
            portfolio_returns, bench_rets, risk_free_rate=self.rf
        )
        risk_report = analyzer.compute_all()

        logger.info(
            "Backtest complete | Return: %.2f%% | Sharpe: %.2f | Max DD: %.2f%%",
            risk_report.annualized_return * 100,
            risk_report.sharpe_ratio,
            risk_report.max_drawdown * 100,
        )

        return BacktestResult(
            portfolio_returns=portfolio_returns,
            benchmark_returns=bench_rets,
            equity_curve=equity_curve,
            benchmark_equity=bench_equity,
            weights_history=weights_df,
            turnover_history=turnover_series,
            rebalance_dates=list(rb_dates),
            transaction_costs=cost_series,
            risk_report=risk_report,
            optimization_results=opt_results,
        )

    def _optimize_on_date(
        self,
        train_prices: pd.DataFrame,
        prev_weights: np.ndarray,
    ) -> tuple[np.ndarray, Optional[OptimizationResult]]:
        """
        Run optimization using only pre-date training data.

        Parameters
        ----------
        train_prices : pd.DataFrame
            Historical prices up to (not including) the rebalance date.
        prev_weights : np.ndarray
            Current portfolio weights before rebalancing.

        Returns
        -------
        tuple[np.ndarray, OptimizationResult]
            New weight vector and optimization result.
        """
        try:
            # Estimate returns and covariance
            estimator = ReturnsEstimator(train_prices)
            simple_ret = estimator.simple_returns()

            if len(simple_ret) < 63:  # Minimum data requirement
                logger.warning("Insufficient data for optimization; holding current weights.")
                return prev_weights, None

            mu = estimator.mean_historical_return(simple_ret)
            cov_est = CovarianceEstimator(simple_ret)
            cov = cov_est.ledoit_wolf()

            # Update turnover constraint with current weights
            constraint_cfg = ConstraintConfig(
                max_weight=self.constraint_config.max_weight,
                min_weight=self.constraint_config.min_weight,
                max_leverage=self.constraint_config.max_leverage,
                long_only=self.constraint_config.long_only,
                sector_limits=self.constraint_config.sector_limits,
                turnover_limit=self.constraint_config.turnover_limit,
                current_weights=prev_weights,
                cash_allocation=self.constraint_config.cash_allocation,
            )

            optimizer = PortfolioOptimizer(
                mu=mu,
                cov=cov,
                constraint_config=constraint_cfg,
                risk_free_rate=self.rf,
            )

            result = optimizer.optimize(objective=self.bt_config.objective)

            # Align weights to full asset universe
            full_weights = np.zeros(len(self.prices.columns))
            opt_weight_series = result.weights.reindex(self.prices.columns).fillna(0)
            full_weights = opt_weight_series.values

            return full_weights, result

        except Exception as e:
            logger.warning("Optimization failed on rebalance date: %s", e)
            return prev_weights, None

    def _compute_benchmark(
        self, dates: list[pd.Timestamp]
    ) -> tuple[pd.Series, pd.Series]:
        """Compute benchmark returns aligned to backtest dates."""
        if self.benchmark is None:
            bench_rets = pd.Series(
                np.zeros(len(dates)), index=dates, name="Benchmark"
            )
        else:
            bench_daily = self.benchmark.pct_change().dropna()
            bench_rets = bench_daily.reindex(dates).fillna(0).rename("Benchmark")

        bench_equity = (
            (1 + bench_rets).cumprod() * self.bt_config.initial_capital
        ).rename("Benchmark")
        return bench_rets, bench_equity

    def monte_carlo_simulation(
        self,
        n_simulations: int = 1000,
        horizon_days: int = 252,
        weights: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """
        Monte Carlo simulation of portfolio paths.

        Bootstraps from historical daily return distribution to project
        portfolio value over a given horizon.

        Parameters
        ----------
        n_simulations : int
            Number of simulation paths.
        horizon_days : int
            Simulation horizon in trading days.
        weights : np.ndarray, optional
            Portfolio weights. Defaults to equal weight.

        Returns
        -------
        pd.DataFrame
            Simulated portfolio values (rows=days, cols=simulations).
        """
        logger.info(
            "Running Monte Carlo: %d simulations over %d days",
            n_simulations,
            horizon_days,
        )

        if weights is None:
            weights = np.ones(self.prices.shape[1]) / self.prices.shape[1]

        all_returns = self.prices.pct_change().dropna()
        portfolio_daily_rets = (all_returns * weights).sum(axis=1).values

        # Bootstrap resample
        simulated = np.zeros((horizon_days, n_simulations))
        for sim in range(n_simulations):
            sampled = np.random.choice(portfolio_daily_rets, size=horizon_days, replace=True)
            simulated[:, sim] = (1 + sampled).cumprod()

        paths = pd.DataFrame(
            simulated * self.bt_config.initial_capital,
            columns=[f"Sim_{i}" for i in range(n_simulations)],
        )
        return paths
