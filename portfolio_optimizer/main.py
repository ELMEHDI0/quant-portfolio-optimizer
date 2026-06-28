"""
main.py
-------
Command-line entry point for the Portfolio Optimizer.

Run a full optimization workflow from the terminal:
  python main.py --objective max_sharpe --tickers AAPL MSFT GOOGL ...
  python main.py --backtest --start 2020-01-01
  python main.py --frontier --save-plots
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure src is on the import path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from src.backtester import Backtester, BacktestConfig
from src.constraints import ConstraintConfig
from src.covariance import CovarianceEstimator
from src.data_loader import DataLoader
from src.optimizer import PortfolioOptimizer
from src.performance import PerformanceAnalyzer
from src.preprocessing import DataPreprocessor
from src.returns import ReturnsEstimator
from src.risk import RiskAnalyzer
from src.utils import load_config, setup_logger, ticker_to_sector
from src import visualization as viz

logger = setup_logger("main")


# ── Argument Parsing ──────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantitative Portfolio Optimization System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single optimization
  python main.py --objective max_sharpe

  # Optimization with custom tickers
  python main.py --objective min_variance --tickers AAPL MSFT GOOGL NVDA META

  # Walk-forward backtest
  python main.py --backtest --start 2020-01-01 --objective max_sharpe

  # Efficient frontier
  python main.py --frontier

  # Monte Carlo simulation
  python main.py --monte-carlo --simulations 2000
        """,
    )

    parser.add_argument(
        "--objective",
        type=str,
        default="max_sharpe",
        choices=[
            "max_sharpe", "min_variance", "risk_parity", "equal_weight",
            "max_diversification", "target_return", "target_volatility",
            "mean_variance", "hrp",
        ],
        help="Portfolio optimization objective (default: max_sharpe)",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="List of tickers. If omitted, uses config/default.yaml universe.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2019-01-01",
        help="Start date for data download (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="End date for data download (YYYY-MM-DD, default: today)",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="SPY",
        help="Benchmark ticker (default: SPY)",
    )
    parser.add_argument(
        "--max-weight",
        type=float,
        default=0.10,
        help="Maximum single-asset weight (default: 0.10)",
    )
    parser.add_argument(
        "--leverage",
        type=float,
        default=1.0,
        help="Maximum leverage (default: 1.0 = long-only)",
    )
    parser.add_argument(
        "--risk-free",
        type=float,
        default=0.05,
        help="Annual risk-free rate (default: 0.05)",
    )
    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Run walk-forward backtest",
    )
    parser.add_argument(
        "--rebalance",
        type=str,
        default="monthly",
        choices=["weekly", "monthly", "quarterly", "annual"],
        help="Rebalance frequency for backtest (default: monthly)",
    )
    parser.add_argument(
        "--frontier",
        action="store_true",
        help="Compute and display the efficient frontier",
    )
    parser.add_argument(
        "--monte-carlo",
        action="store_true",
        help="Run Monte Carlo simulation",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=1000,
        help="Number of Monte Carlo paths (default: 1000)",
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Save all plots as HTML files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory for saving plots and results (default: outputs/)",
    )
    parser.add_argument(
        "--covariance",
        type=str,
        default="ledoit_wolf",
        choices=["sample", "ledoit_wolf", "oas", "constant_correlation"],
        help="Covariance estimation method (default: ledoit_wolf)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass data cache and re-download from Yahoo Finance",
    )

    return parser.parse_args()


# ── Pipeline Functions ────────────────────────────────────────────────────────

def load_data(args: argparse.Namespace, cfg: dict) -> tuple:
    """Download and preprocess price data."""
    tickers = args.tickers or cfg["universe"]["default_tickers"]

    logger.info("=" * 60)
    logger.info("STEP 1: Data Acquisition")
    logger.info("=" * 60)
    logger.info("Universe: %d tickers", len(tickers))

    loader = DataLoader(
        tickers=tickers,
        start=args.start,
        end=args.end,
        cache=not args.no_cache,
    )

    prices = loader.download()
    valid_tickers = loader.validate(prices, min_history_days=cfg["data"]["min_history_days"])
    prices = prices[valid_tickers]

    # Benchmark
    benchmark_prices = loader.download_benchmark(args.benchmark)

    logger.info("✓ Downloaded %d assets | %d trading days", prices.shape[1], prices.shape[0])

    # Preprocess
    preprocessor = DataPreprocessor(prices)
    prices_clean = preprocessor.run()

    # Align benchmark
    prices_clean, benchmark_prices = DataPreprocessor.align_to_common_dates(
        prices_clean, benchmark_prices
    )

    return prices_clean, benchmark_prices


def estimate_parameters(
    prices: pd.DataFrame,
    args: argparse.Namespace,
    cfg: dict,
) -> tuple:
    """Estimate expected returns and covariance matrix."""
    logger.info("=" * 60)
    logger.info("STEP 2: Parameter Estimation")
    logger.info("=" * 60)

    estimator = ReturnsEstimator(prices)
    simple_returns = estimator.simple_returns()

    mu = estimator.mean_historical_return(simple_returns)

    cov_estimator = CovarianceEstimator(simple_returns)
    cov = cov_estimator.estimate(method=args.covariance)

    logger.info("✓ Expected returns: mean=%.2f%%, max=%.2f%%",
                mu.mean() * 100, mu.max() * 100)
    logger.info("✓ Covariance condition number: %.2e",
                cov_estimator.condition_number(cov))

    return mu, cov, simple_returns


def run_optimization(
    mu: pd.Series,
    cov: pd.DataFrame,
    args: argparse.Namespace,
    simple_returns: pd.DataFrame,
    cfg: dict,
) -> None:
    """Run the requested optimization objective and print results."""
    logger.info("=" * 60)
    logger.info("STEP 3: Portfolio Optimization (%s)", args.objective.upper())
    logger.info("=" * 60)

    constraint_cfg = ConstraintConfig(
        max_weight=args.max_weight,
        min_weight=cfg["constraints"]["min_weight"],
        max_leverage=args.leverage,
        long_only=args.leverage <= 1.0,
        sector_limits=cfg["constraints"]["sector_limits"],
    )

    optimizer = PortfolioOptimizer(
        mu=mu,
        cov=cov,
        constraint_config=constraint_cfg,
        risk_free_rate=args.risk_free,
    )

    result = optimizer.optimize(
        objective=args.objective,
        returns=simple_returns,
    )

    # Print results
    print("\n" + "=" * 60)
    print(f"  OPTIMIZATION RESULT — {result.objective.upper()}")
    print("=" * 60)
    print(f"  Status          : {result.status}")
    print(f"  Expected Return : {result.expected_return:.2%}")
    print(f"  Volatility      : {result.volatility:.2%}")
    print(f"  Sharpe Ratio    : {result.sharpe:.4f}")
    print(f"  Leverage        : {result.weights.abs().sum():.2f}x")
    print(f"  Holdings        : {(result.weights > 0.001).sum()}")
    print()

    top_n = result.weights.sort_values(ascending=False).head(15)
    print("  Top 15 Holdings:")
    print("  " + "-" * 35)
    for ticker, w in top_n.items():
        bar = "█" * int(w * 200)
        print(f"  {ticker:<8} {w:>7.2%}  {bar}")
    print()

    # Sector breakdown
    sector_map = ticker_to_sector(list(result.weights.index))
    sector_weights = {}
    for ticker, w in result.weights.items():
        if w > 0:
            s = sector_map.get(ticker, "Other")
            sector_weights[s] = sector_weights.get(s, 0) + w
    print("  Sector Allocation:")
    print("  " + "-" * 35)
    for sector, w in sorted(sector_weights.items(), key=lambda x: -x[1]):
        print(f"  {sector:<28} {w:.2%}")

    return result, optimizer, constraint_cfg


def run_backtest(
    prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    args: argparse.Namespace,
    constraint_cfg: ConstraintConfig,
    cfg: dict,
) -> None:
    """Execute walk-forward backtest and print performance report."""
    logger.info("=" * 60)
    logger.info("STEP 4: Walk-Forward Backtest")
    logger.info("=" * 60)

    bt_config = BacktestConfig(
        initial_capital=cfg["backtesting"]["initial_capital"],
        rebalance_frequency=args.rebalance,
        transaction_cost_bps=cfg["backtesting"]["transaction_cost_bps"],
        slippage_bps=cfg["backtesting"]["slippage_bps"],
        objective=args.objective,
        benchmark_ticker=args.benchmark,
    )

    backtester = Backtester(
        prices=prices,
        benchmark_prices=benchmark_prices,
        backtest_config=bt_config,
        constraint_config=constraint_cfg,
        risk_free_rate=args.risk_free,
    )

    bt_result = backtester.run()

    # Print performance summary
    perf = PerformanceAnalyzer(
        portfolio_returns=bt_result.portfolio_returns,
        benchmark_returns=bt_result.benchmark_returns,
    )

    print("\n" + "=" * 60)
    print("  BACKTEST PERFORMANCE SUMMARY")
    print("=" * 60)
    summary_df = perf.summary_statistics(rf=args.risk_free)
    print(summary_df.to_string())
    print()

    if bt_result.risk_report:
        print("  FULL RISK REPORT")
        print("  " + "-" * 40)
        for metric, value in bt_result.risk_report.to_dict().items():
            print(f"  {metric:<30} {value}")

    return bt_result, backtester


def save_plots(
    result,
    optimizer,
    cov,
    bt_result,
    backtester,
    args,
    output_dir: Path,
) -> None:
    """Generate and save all visualization charts."""
    from src.utils import ticker_to_sector

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Saving plots to %s/", output_dir)

    sector_map = ticker_to_sector(list(result.weights.index))

    # 1. Portfolio weights
    fig = viz.plot_portfolio_weights(result.weights)
    fig.write_html(str(output_dir / "portfolio_weights.html"))

    # 2. Sector allocation
    fig = viz.plot_sector_allocation(result.weights, sector_map)
    fig.write_html(str(output_dir / "sector_allocation.html"))

    # 3. Correlation heatmap
    simple_rets = cov  # reuse existing
    fig = viz.plot_correlation_heatmap(
        pd.DataFrame(
            np.corrcoef(cov.values),
            index=cov.index,
            columns=cov.columns,
        )
    )
    fig.write_html(str(output_dir / "correlation_heatmap.html"))

    # 4. Risk contribution
    fig = viz.plot_risk_contribution(result.weights, cov)
    fig.write_html(str(output_dir / "risk_contribution.html"))

    # Backtest charts (if backtest was run)
    if bt_result is not None:
        fig = viz.plot_equity_curves(
            bt_result.equity_curve, bt_result.benchmark_equity
        )
        fig.write_html(str(output_dir / "equity_curve.html"))

        fig = viz.plot_drawdown(
            bt_result.portfolio_returns, bt_result.benchmark_returns
        )
        fig.write_html(str(output_dir / "drawdown.html"))

        fig = viz.plot_rolling_sharpe(
            bt_result.portfolio_returns, bt_result.benchmark_returns
        )
        fig.write_html(str(output_dir / "rolling_sharpe.html"))

        fig = viz.plot_rolling_volatility(
            bt_result.portfolio_returns, bt_result.benchmark_returns
        )
        fig.write_html(str(output_dir / "rolling_volatility.html"))

        fig = viz.plot_turnover(bt_result.turnover_history)
        fig.write_html(str(output_dir / "turnover.html"))

        fig = viz.plot_return_distribution(
            bt_result.portfolio_returns, bt_result.benchmark_returns
        )
        fig.write_html(str(output_dir / "return_distribution.html"))

        if backtester is not None:
            mc_paths = backtester.monte_carlo_simulation(
                n_simulations=500, horizon_days=252
            )
            fig = viz.plot_monte_carlo(mc_paths)
            fig.write_html(str(output_dir / "monte_carlo.html"))

    logger.info("✓ Saved %d charts to %s/", 10, output_dir)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    cfg = load_config("default")

    output_dir = Path(args.output_dir)

    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  QUANTITATIVE PORTFOLIO OPTIMIZATION SYSTEM              ║")
    print("║  Professional Research Platform v1.0.0                  ║")
    print("╚" + "═" * 58 + "╝\n")

    # Step 1: Data
    prices, benchmark_prices = load_data(args, cfg)

    # Step 2: Parameter estimation
    mu, cov, simple_returns = estimate_parameters(prices, args, cfg)

    # Step 3: Optimization
    result, optimizer, constraint_cfg = run_optimization(
        mu, cov, args, simple_returns, cfg
    )

    # Step 4: Efficient frontier (optional)
    if args.frontier:
        logger.info("Computing efficient frontier...")
        frontier_df = optimizer.efficient_frontier(n_points=100)

        named_portfolios = {
            "Max Sharpe": {
                "return": result.expected_return,
                "volatility": result.volatility,
            }
        }

        # Add GMV
        gmv = optimizer.minimum_variance()
        named_portfolios["Min Variance"] = {
            "return": gmv.expected_return,
            "volatility": gmv.volatility,
        }

        # Equal weight
        ew = optimizer.equal_weight()
        named_portfolios["Equal Weight"] = {
            "return": ew.expected_return,
            "volatility": ew.volatility,
        }

        fig = viz.plot_efficient_frontier(frontier_df, named_portfolios)
        if args.save_plots:
            output_dir.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(output_dir / "efficient_frontier.html"))
            logger.info("✓ Efficient frontier saved.")
        else:
            fig.show()

    # Step 5: Backtest (optional)
    bt_result, backtester_obj = None, None
    if args.backtest:
        bt_result, backtester_obj = run_backtest(
            prices, benchmark_prices, args, constraint_cfg, cfg
        )

    # Step 6: Save all plots
    if args.save_plots:
        save_plots(result, optimizer, cov, bt_result, backtester_obj, args, output_dir)
        print(f"\n✓ All outputs saved to: {output_dir}/")

    # Save weights CSV
    output_dir.mkdir(parents=True, exist_ok=True)
    result.weights[result.weights > 0.001].sort_values(ascending=False).to_csv(
        output_dir / "optimal_weights.csv", header=True
    )
    logger.info("✓ Weights saved to %s/optimal_weights.csv", output_dir)

    print("\n" + "=" * 60)
    print("  Optimization complete. Launch the dashboard with:")
    print("  streamlit run app.py")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
