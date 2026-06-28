"""
app.py
------
Streamlit dashboard for the Quantitative Portfolio Optimization System.

Professional dark-themed UI with:
  - Asset universe selector
  - Optimization objective picker
  - Constraint configuration
  - Interactive frontier & allocation charts
  - Walk-forward backtest runner
  - Downloadable results
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import streamlit as st

from src.backtester import Backtester, BacktestConfig
from src.constraints import ConstraintConfig
from src.covariance import CovarianceEstimator
from src.data_loader import DataLoader
from src.optimizer import PortfolioOptimizer
from src.performance import PerformanceAnalyzer
from src.preprocessing import DataPreprocessor
from src.returns import ReturnsEstimator
from src.risk import RiskAnalyzer
from src.utils import load_config, ticker_to_sector
from src import visualization as viz


# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="QuantPort — Portfolio Optimizer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main background */
    .stApp {
        background-color: #0E1117;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111827 0%, #0D1117 100%);
        border-right: 1px solid #1f2937;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #161b22;
        border: 1px solid #21262d;
        border-radius: 10px;
        padding: 14px 18px;
    }
    [data-testid="stMetric"] label {
        color: #8b949e !important;
        font-size: 0.78rem !important;
        font-weight: 500;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    [data-testid="stMetricValue"] {
        color: #e6edf3 !important;
        font-size: 1.5rem !important;
        font-weight: 600;
    }
    [data-testid="stMetricDelta"] {
        font-size: 0.85rem !important;
    }

    /* Header */
    .quant-header {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        border: 1px solid #1e3a4a;
        border-radius: 12px;
        padding: 24px 32px;
        margin-bottom: 24px;
    }
    .quant-header h1 {
        color: #00D4FF;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .quant-header p {
        color: #8b949e;
        font-size: 0.9rem;
        margin: 4px 0 0 0;
    }

    /* Section headers */
    .section-title {
        color: #00D4FF;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin: 0 0 12px 0;
        padding: 8px 0;
        border-bottom: 1px solid #21262d;
    }

    /* Info boxes */
    .info-card {
        background: #161b22;
        border: 1px solid #21262d;
        border-left: 3px solid #00D4FF;
        border-radius: 6px;
        padding: 12px 16px;
        margin: 8px 0;
        font-size: 0.85rem;
        color: #c9d1d9;
    }

    /* Status badge */
    .badge-optimal {
        display: inline-block;
        background: rgba(78,205,196,0.15);
        border: 1px solid #4ECDC4;
        color: #4ECDC4;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-warning {
        display: inline-block;
        background: rgba(255,230,109,0.15);
        border: 1px solid #FFE66D;
        color: #FFE66D;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* Divider */
    hr {
        border: none;
        border-top: 1px solid #21262d;
        margin: 16px 0;
    }

    /* Streamlit element overrides */
    .stSelectbox > label, .stSlider > label, .stNumberInput > label,
    .stMultiSelect > label, .stRadio > label {
        color: #8b949e !important;
        font-size: 0.80rem !important;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #00D4FF, #0080AA);
        color: #0E1117;
        font-weight: 700;
        font-size: 0.9rem;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        width: 100%;
        letter-spacing: 0.03em;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #33DDFF, #00A0CC);
        box-shadow: 0 0 20px rgba(0,212,255,0.3);
        transform: translateY(-1px);
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        background: #161b22;
        border-radius: 8px;
        padding: 4px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px;
        color: #8b949e;
        font-weight: 500;
        font-size: 0.85rem;
    }
    .stTabs [aria-selected="true"] {
        background: #21262d;
        color: #00D4FF !important;
    }

    /* DataFrame styling */
    [data-testid="stDataFrame"] {
        border: 1px solid #21262d;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── State Helpers ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def cached_download(tickers: tuple, start: str, end: str | None, benchmark: str):
    """Cache price downloads to avoid repeated API calls."""
    loader = DataLoader(list(tickers), start=start, end=end, cache=True)
    prices = loader.download()
    valid = loader.validate(prices, min_history_days=252)
    prices = prices[valid]
    bench = loader.download_benchmark(benchmark)

    preprocessor = DataPreprocessor(prices)
    prices_clean = preprocessor.run()
    prices_clean, bench = DataPreprocessor.align_to_common_dates(prices_clean, bench)

    return prices_clean, bench


@st.cache_data(ttl=3600, show_spinner=False)
def cached_parameters(prices_hash: str, prices: pd.DataFrame, cov_method: str):
    """Cache expensive parameter estimation."""
    est = ReturnsEstimator(prices)
    ret = est.simple_returns()
    mu = est.mean_historical_return(ret)
    cov_est = CovarianceEstimator(ret)
    cov = cov_est.estimate(method=cov_method)
    corr = cov_est.correlation_matrix(cov)
    return mu, cov, ret, corr


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar(cfg: dict) -> dict:
    """Build sidebar controls and return user parameters."""
    with st.sidebar:
        st.markdown(
            "<p style='color:#00D4FF;font-weight:700;font-size:1.1rem;'>⚙ Configuration</p>",
            unsafe_allow_html=True,
        )

        # ── Universe
        st.markdown("<p class='section-title'>Asset Universe</p>", unsafe_allow_html=True)
        default_tickers = cfg["universe"]["default_tickers"]

        ticker_preset = st.selectbox(
            "Preset Universe",
            ["Full (80 assets)", "Large-Cap 30", "Custom"],
            index=0,
        )
        if ticker_preset == "Full (80 assets)":
            selected_tickers = default_tickers
        elif ticker_preset == "Large-Cap 30":
            selected_tickers = default_tickers[:30]
        else:
            ticker_input = st.text_area(
                "Enter tickers (comma-separated)",
                value="AAPL,MSFT,GOOGL,AMZN,NVDA,META,TSLA,JPM,V,MA",
                height=80,
            )
            selected_tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]

        benchmark = st.text_input("Benchmark", value="SPY")

        # ── Date Range
        st.markdown("<p class='section-title'>Date Range</p>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.text_input("Start", value="2019-01-01")
        with col2:
            end_date = st.text_input("End", value="", placeholder="Today")
        end_date = end_date.strip() or None

        # ── Objective
        st.markdown("<p class='section-title'>Optimization</p>", unsafe_allow_html=True)
        objective = st.selectbox(
            "Objective Function",
            options=[
                "max_sharpe",
                "min_variance",
                "risk_parity",
                "equal_weight",
                "max_diversification",
                "target_return",
                "target_volatility",
                "mean_variance",
                "hrp",
            ],
            format_func=lambda x: {
                "max_sharpe": "🎯 Maximum Sharpe Ratio",
                "min_variance": "🛡 Minimum Variance",
                "risk_parity": "⚖ Risk Parity (ERC)",
                "equal_weight": "🔢 Equal Weight (1/N)",
                "max_diversification": "🌐 Maximum Diversification",
                "target_return": "📈 Target Return",
                "target_volatility": "📉 Target Volatility",
                "mean_variance": "📊 Mean-Variance Utility",
                "hrp": "🌲 Hierarchical Risk Parity",
            }[x],
        )

        target_return_val = 0.12
        target_vol_val = 0.15
        risk_aversion_val = 1.0

        if objective == "target_return":
            target_return_val = st.slider("Target Annual Return", 0.05, 0.30, 0.12, 0.01,
                                          format="%.0f%%")
        elif objective == "target_volatility":
            target_vol_val = st.slider("Max Annual Volatility", 0.05, 0.40, 0.15, 0.01,
                                       format="%.0f%%")
        elif objective == "mean_variance":
            risk_aversion_val = st.slider("Risk Aversion (λ)", 0.1, 5.0, 1.0, 0.1)

        cov_method = st.selectbox(
            "Covariance Estimator",
            ["ledoit_wolf", "sample", "oas", "constant_correlation"],
            format_func=lambda x: {
                "ledoit_wolf": "Ledoit-Wolf (recommended)",
                "sample": "Sample Covariance",
                "oas": "Oracle Approximating Shrinkage",
                "constant_correlation": "Constant Correlation",
            }[x],
        )

        # ── Constraints
        st.markdown("<p class='section-title'>Constraints</p>", unsafe_allow_html=True)
        max_weight = st.slider("Max Position Size", 0.02, 0.30, 0.10, 0.01, format="%.0f%%")
        max_leverage = st.slider("Max Leverage", 1.0, 2.0, 1.0, 0.05, format="%.2fx")
        turnover_limit = st.slider("Turnover Limit", 0.10, 1.0, 0.30, 0.05, format="%.0f%%")
        cash_alloc = st.slider("Cash Buffer", 0.0, 0.10, 0.02, 0.01, format="%.0f%%")

        long_only = max_leverage <= 1.05
        st.caption(f"Mode: {'Long-Only' if long_only else 'Long-Short'}")

        # ── Sector Limits
        with st.expander("Sector Exposure Limits"):
            sector_limits = {}
            sectors_cfg = cfg["constraints"]["sector_limits"]
            for sector, default_limit in sectors_cfg.items():
                val = st.slider(
                    sector,
                    0.0, 0.60,
                    float(default_limit),
                    0.05,
                    format="%.0f%%",
                    key=f"sector_{sector}",
                )
                sector_limits[sector] = val

        # ── Risk
        st.markdown("<p class='section-title'>Risk Parameters</p>", unsafe_allow_html=True)
        risk_free = st.slider("Risk-Free Rate", 0.0, 0.08, 0.05, 0.005, format="%.2f%%")

        # ── Backtest
        st.markdown("<p class='section-title'>Backtest Settings</p>", unsafe_allow_html=True)
        rebalance_freq = st.selectbox(
            "Rebalance Frequency",
            ["monthly", "quarterly", "weekly", "annual"],
            format_func=lambda x: x.capitalize(),
        )
        tx_cost = st.slider("Transaction Cost (bps)", 0, 50, 10, 1)
        slippage = st.slider("Slippage (bps)", 0, 30, 5, 1)
        initial_capital = st.number_input(
            "Initial Capital ($)", min_value=10_000, max_value=100_000_000,
            value=1_000_000, step=100_000, format="%d"
        )

        # ── Run Button
        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("🚀  RUN OPTIMIZATION", type="primary")

    return {
        "tickers": selected_tickers,
        "benchmark": benchmark,
        "start_date": start_date,
        "end_date": end_date,
        "objective": objective,
        "cov_method": cov_method,
        "max_weight": max_weight,
        "max_leverage": max_leverage,
        "long_only": long_only,
        "turnover_limit": turnover_limit,
        "cash_alloc": cash_alloc,
        "sector_limits": sector_limits,
        "risk_free": risk_free,
        "rebalance_freq": rebalance_freq,
        "tx_cost": tx_cost,
        "slippage": slippage,
        "initial_capital": initial_capital,
        "target_return": target_return_val,
        "target_vol": target_vol_val,
        "risk_aversion": risk_aversion_val,
        "run": run_btn,
    }


# ── Metric Cards ──────────────────────────────────────────────────────────────

def render_kpi_cards(result, report=None) -> None:
    """Render top-level KPI metric cards."""
    cols = st.columns(6)

    metrics = [
        ("Expected Return", f"{result.expected_return:.2%}", None),
        ("Volatility", f"{result.volatility:.2%}", None),
        ("Sharpe Ratio", f"{result.sharpe:.3f}", None),
        ("Holdings", f"{(result.weights > 0.001).sum()}", None),
        ("Max Weight", f"{result.weights.max():.2%}", None),
        ("Leverage", f"{result.weights.abs().sum():.2f}x", None),
    ]

    if report:
        metrics = [
            ("CAGR", f"{report.annualized_return:.2%}", None),
            ("Volatility", f"{report.annualized_volatility:.2%}", None),
            ("Sharpe", f"{report.sharpe_ratio:.3f}", None),
            ("Max Drawdown", f"{report.max_drawdown:.2%}", None),
            ("Sortino", f"{report.sortino_ratio:.3f}", None),
            ("Calmar", f"{report.calmar_ratio:.3f}", None),
        ]

    for col, (label, value, delta) in zip(cols, metrics):
        with col:
            st.metric(label, value, delta)


# ── Tab Renderers ─────────────────────────────────────────────────────────────

def tab_overview(result, cov, params) -> None:
    """Overview: weights, sectors, risk contribution."""
    c1, c2 = st.columns([1.2, 1])

    with c1:
        st.plotly_chart(
            viz.plot_portfolio_weights(result.weights, title="Portfolio Allocation"),
            use_container_width=True,
        )

    with c2:
        sector_map = ticker_to_sector(list(result.weights.index))
        st.plotly_chart(
            viz.plot_sector_allocation(result.weights, sector_map),
            use_container_width=True,
        )

    st.plotly_chart(
        viz.plot_risk_contribution(result.weights, cov),
        use_container_width=True,
    )


def tab_frontier(optimizer, result) -> None:
    """Efficient Frontier with multiple portfolios overlaid."""
    with st.spinner("Computing efficient frontier..."):
        frontier_df = optimizer.efficient_frontier(n_points=80)

    if frontier_df.empty:
        st.warning("Could not compute efficient frontier with current constraints.")
        return

    # Named portfolio benchmarks
    gmv = optimizer.minimum_variance()
    ew = optimizer.equal_weight()
    rp = optimizer.risk_parity()
    md = optimizer.maximum_diversification()

    named = {
        "Max Sharpe": {"return": result.expected_return, "volatility": result.volatility},
        "Min Variance": {"return": gmv.expected_return, "volatility": gmv.volatility},
        "Equal Weight": {"return": ew.expected_return, "volatility": ew.volatility},
        "Risk Parity": {"return": rp.expected_return, "volatility": rp.volatility},
        "Max Diversification": {"return": md.expected_return, "volatility": md.volatility},
    }

    st.plotly_chart(
        viz.plot_efficient_frontier(frontier_df, named),
        use_container_width=True,
    )

    # Comparison table
    st.markdown("#### Strategy Comparison")
    rows = []
    for name, stats in named.items():
        sr = (stats["return"] - params["risk_free"]) / stats["volatility"] if stats["volatility"] else 0
        rows.append({
            "Strategy": name,
            "Return": f"{stats['return']:.2%}",
            "Volatility": f"{stats['volatility']:.2%}",
            "Sharpe": f"{sr:.3f}",
        })
    st.dataframe(pd.DataFrame(rows).set_index("Strategy"), use_container_width=True)


def tab_risk(result, simple_returns, benchmark_prices, params) -> None:
    """Risk analytics and correlation heatmap."""
    # Synthetic portfolio returns (using last rebalance weights)
    w = result.weights.reindex(simple_returns.columns).fillna(0)
    port_rets = (simple_returns * w).sum(axis=1)

    analyzer = RiskAnalyzer(
        port_rets,
        benchmark_returns=benchmark_prices.pct_change().dropna() if benchmark_prices is not None else None,
        risk_free_rate=params["risk_free"],
    )
    report = analyzer.compute_all()

    # Display metrics
    c1, c2 = st.columns(2)
    report_dict = report.to_dict()
    half = len(report_dict) // 2
    items = list(report_dict.items())

    with c1:
        df1 = pd.DataFrame(items[:half], columns=["Metric", "Value"]).set_index("Metric")
        st.dataframe(df1, use_container_width=True, height=500)

    with c2:
        df2 = pd.DataFrame(items[half:], columns=["Metric", "Value"]).set_index("Metric")
        st.dataframe(df2, use_container_width=True, height=500)

    # Correlation heatmap (top 20 by weight)
    top_tickers = list(result.weights.sort_values(ascending=False).head(20).index)
    top_tickers = [t for t in top_tickers if t in simple_returns.columns]

    if top_tickers:
        corr = simple_returns[top_tickers].corr()
        st.plotly_chart(
            viz.plot_correlation_heatmap(corr, title="Correlation Matrix (Top 20 Holdings)"),
            use_container_width=True,
        )

    # Return distribution
    st.plotly_chart(
        viz.plot_return_distribution(
            port_rets,
            benchmark_prices.pct_change().dropna() if benchmark_prices is not None else None,
        ),
        use_container_width=True,
    )


def tab_backtest(prices, benchmark_prices, params) -> None:
    """Walk-forward backtest results."""
    st.info(
        "⏳ Running walk-forward backtest — this may take 30–120 seconds "
        "depending on universe size and rebalance frequency.",
        icon="ℹ️",
    )

    bt_config = BacktestConfig(
        initial_capital=params["initial_capital"],
        rebalance_frequency=params["rebalance_freq"],
        transaction_cost_bps=params["tx_cost"],
        slippage_bps=params["slippage"],
        objective=params["objective"],
    )

    constraint_cfg = ConstraintConfig(
        max_weight=params["max_weight"],
        max_leverage=params["max_leverage"],
        long_only=params["long_only"],
        sector_limits=params["sector_limits"],
        turnover_limit=params["turnover_limit"],
        cash_allocation=params["cash_alloc"],
    )

    backtester = Backtester(
        prices=prices,
        benchmark_prices=benchmark_prices,
        backtest_config=bt_config,
        constraint_config=constraint_cfg,
        risk_free_rate=params["risk_free"],
    )

    with st.spinner("Running backtest..."):
        bt_result = backtester.run()

    # KPI cards
    render_kpi_cards(None, bt_result.risk_report)

    # Charts
    c1, c2 = st.columns(2)

    with c1:
        st.plotly_chart(
            viz.plot_equity_curves(bt_result.equity_curve, bt_result.benchmark_equity),
            use_container_width=True,
        )
        st.plotly_chart(
            viz.plot_rolling_sharpe(
                bt_result.portfolio_returns,
                bt_result.benchmark_returns,
                rf=params["risk_free"],
            ),
            use_container_width=True,
        )

    with c2:
        st.plotly_chart(
            viz.plot_drawdown(bt_result.portfolio_returns, bt_result.benchmark_returns),
            use_container_width=True,
        )
        st.plotly_chart(
            viz.plot_rolling_volatility(bt_result.portfolio_returns, bt_result.benchmark_returns),
            use_container_width=True,
        )

    # Turnover chart
    st.plotly_chart(
        viz.plot_turnover(bt_result.turnover_history),
        use_container_width=True,
    )

    # Monthly returns table
    if len(bt_result.portfolio_returns) > 20:
        perf = PerformanceAnalyzer(
            bt_result.portfolio_returns,
            benchmark_returns=bt_result.benchmark_returns,
        )
        st.markdown("#### Monthly Returns")
        try:
            monthly_table = perf.monthly_returns_table()
            st.dataframe(
                monthly_table.style.background_gradient(
                    cmap="RdYlGn", axis=None, vmin=-0.15, vmax=0.15
                ).format("{:.2%}"),
                use_container_width=True,
            )
        except Exception:
            pass

    # Download backtest returns
    csv = bt_result.portfolio_returns.to_frame("return").to_csv()
    st.download_button(
        label="⬇ Download Return Series (CSV)",
        data=csv,
        file_name="backtest_returns.csv",
        mime="text/csv",
    )

    st.session_state["bt_result"] = bt_result
    st.session_state["backtester"] = backtester


def tab_monte_carlo(prices, params) -> None:
    """Monte Carlo simulation fan chart."""
    n_sims = st.slider("Number of Simulations", 100, 5000, 1000, 100)
    horizon = st.slider("Horizon (trading days)", 63, 756, 252, 21)

    if st.button("▶  Run Simulation"):
        constraint_cfg = ConstraintConfig(
            max_weight=params["max_weight"],
            long_only=params["long_only"],
        )
        backtester = Backtester(
            prices=prices,
            backtest_config=BacktestConfig(initial_capital=params["initial_capital"]),
            constraint_config=constraint_cfg,
        )

        with st.spinner(f"Simulating {n_sims} paths over {horizon} trading days..."):
            mc = backtester.monte_carlo_simulation(
                n_simulations=n_sims,
                horizon_days=horizon,
            )

        st.plotly_chart(
            viz.plot_monte_carlo(mc),
            use_container_width=True,
        )

        # Summary stats
        final = mc.iloc[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Median Final Value", f"${final.median():,.0f}")
        c2.metric("5th Percentile", f"${final.quantile(0.05):,.0f}")
        c3.metric("95th Percentile", f"${final.quantile(0.95):,.0f}")
        c4.metric("P(Profit)", f"{(final > params['initial_capital']).mean():.1%}")


def tab_holdings(result, params) -> None:
    """Detailed holdings table with download."""
    sector_map = ticker_to_sector(list(result.weights.index))

    df = pd.DataFrame({
        "Ticker": result.weights.index,
        "Weight": result.weights.values,
        "Sector": [sector_map.get(t, "Other") for t in result.weights.index],
    })
    df = df[df["Weight"] > 0.001].sort_values("Weight", ascending=False).reset_index(drop=True)
    df["Weight"] = df["Weight"].map("{:.2%}".format)
    df.index = df.index + 1  # 1-indexed

    st.dataframe(df, use_container_width=True, height=600)

    # Download
    csv_data = (
        result.weights[result.weights > 0.001]
        .sort_values(ascending=False)
        .to_frame("weight")
        .to_csv()
    )
    st.download_button(
        label="⬇ Download Weights (CSV)",
        data=csv_data,
        file_name="optimal_portfolio.csv",
        mime="text/csv",
    )


# ── Main App ──────────────────────────────────────────────────────────────────

def main():
    cfg = load_config("default")

    # Header
    st.markdown(
        """
        <div class="quant-header">
            <h1>📊 QuantPort — Portfolio Optimizer</h1>
            <p>Institutional-grade multi-objective portfolio construction and risk analytics</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    params = render_sidebar(cfg)

    if not params["run"] and "opt_result" not in st.session_state:
        # Landing state
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                """
                <div class="info-card">
                <b style="color:#00D4FF">📐 8 Optimization Objectives</b><br>
                Max Sharpe, Min Variance, Risk Parity, Equal Weight,
                Max Diversification, Target Return/Vol, HRP, Mean-Variance
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                """
                <div class="info-card">
                <b style="color:#4ECDC4">🛡 Institutional Constraints</b><br>
                Position limits, leverage, sector caps, turnover limits,
                cash buffers — all configurable in the sidebar
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                """
                <div class="info-card">
                <b style="color:#FFE66D">📈 Walk-Forward Backtesting</b><br>
                Realistic simulation with transaction costs, slippage,
                portfolio drift, and full performance attribution
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            "<br><p style='color:#8b949e;text-align:center;font-size:0.9rem;'>"
            "Configure your parameters in the sidebar and click <b>RUN OPTIMIZATION</b></p>",
            unsafe_allow_html=True,
        )
        return

    # ── Data Loading ──────────────────────────────────────────────────────────
    if params["run"] or "prices" not in st.session_state:
        with st.spinner("⏳ Downloading price data..."):
            try:
                prices, benchmark_prices = cached_download(
                    tuple(sorted(params["tickers"])),
                    params["start_date"],
                    params["end_date"],
                    params["benchmark"],
                )
                st.session_state["prices"] = prices
                st.session_state["benchmark"] = benchmark_prices
            except Exception as e:
                st.error(f"Data download failed: {e}")
                return
    else:
        prices = st.session_state["prices"]
        benchmark_prices = st.session_state["benchmark"]

    # ── Parameter Estimation ──────────────────────────────────────────────────
    if params["run"] or "mu" not in st.session_state:
        with st.spinner("📐 Estimating expected returns & covariance..."):
            prices_hash = str(prices.shape) + str(params["cov_method"])
            mu, cov, simple_returns, corr = cached_parameters(
                prices_hash, prices, params["cov_method"]
            )
            st.session_state["mu"] = mu
            st.session_state["cov"] = cov
            st.session_state["simple_returns"] = simple_returns
    else:
        mu = st.session_state["mu"]
        cov = st.session_state["cov"]
        simple_returns = st.session_state["simple_returns"]

    # ── Optimization ──────────────────────────────────────────────────────────
    if params["run"] or "opt_result" not in st.session_state:
        constraint_cfg = ConstraintConfig(
            max_weight=params["max_weight"],
            min_weight=cfg["constraints"]["min_weight"],
            max_leverage=params["max_leverage"],
            long_only=params["long_only"],
            sector_limits=params["sector_limits"],
            turnover_limit=params["turnover_limit"],
            cash_allocation=params["cash_alloc"],
        )

        optimizer = PortfolioOptimizer(
            mu=mu,
            cov=cov,
            constraint_config=constraint_cfg,
            risk_free_rate=params["risk_free"],
        )

        with st.spinner(f"🚀 Optimizing ({params['objective']})..."):
            result = optimizer.optimize(
                objective=params["objective"],
                returns=simple_returns,
                target_return=params["target_return"],
                target_vol=params["target_vol"],
                risk_aversion=params["risk_aversion"],
            )

        st.session_state["opt_result"] = result
        st.session_state["optimizer"] = optimizer
        st.session_state["constraint_cfg"] = constraint_cfg
    else:
        result = st.session_state["opt_result"]
        optimizer = st.session_state["optimizer"]

    # ── Status Badge ──────────────────────────────────────────────────────────
    status_class = "badge-optimal" if result.status == "optimal" else "badge-warning"
    st.markdown(
        f"<span class='{status_class}'>{result.objective}</span> &nbsp;"
        f"<span style='color:#8b949e;font-size:0.8rem;'>Solver: {result.status}</span>",
        unsafe_allow_html=True,
    )

    # ── KPI Row ───────────────────────────────────────────────────────────────
    render_kpi_cards(result)
    st.markdown("---")

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "📊 Overview",
        "📈 Efficient Frontier",
        "🛡 Risk Analytics",
        "⏪ Backtest",
        "🎲 Monte Carlo",
        "📋 Holdings",
    ])

    with tabs[0]:
        tab_overview(result, cov, params)

    with tabs[1]:
        tab_frontier(optimizer, result)

    with tabs[2]:
        tab_risk(result, simple_returns, benchmark_prices, params)

    with tabs[3]:
        if st.button("▶  Launch Backtest"):
            tab_backtest(prices, benchmark_prices, params)
        elif "bt_result" in st.session_state:
            st.success("Backtest results loaded from session state. Re-run to refresh.")

    with tabs[4]:
        tab_monte_carlo(prices, params)

    with tabs[5]:
        tab_holdings(result, params)


if __name__ == "__main__":
    main()
