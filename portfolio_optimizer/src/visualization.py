"""
visualization.py
----------------
Professional interactive charts for portfolio analytics.

All charts use Plotly for interactivity and are styled with a consistent
dark quantitative theme. Charts are suitable for both Streamlit dashboards
and standalone HTML exports.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .utils import setup_logger, compute_drawdown_series

logger = setup_logger(__name__)

# ── Theme ─────────────────────────────────────────────────────────────────────

THEME = "plotly_dark"
COLOR_PORTFOLIO = "#00D4FF"   # Cyan
COLOR_BENCHMARK = "#FF6B6B"   # Coral red
COLOR_POSITIVE = "#4ECDC4"    # Teal
COLOR_NEGATIVE = "#FF6B6B"    # Red
COLOR_NEUTRAL = "#FFE66D"     # Yellow

PALETTE = [
    "#00D4FF", "#FF6B6B", "#4ECDC4", "#FFE66D",
    "#A8E6CF", "#FF8B94", "#B4A7D6", "#F9C74F",
    "#90E0EF", "#F4A261", "#E9C46A", "#2A9D8F",
]

PLOT_LAYOUT = dict(
    template=THEME,
    paper_bgcolor="rgba(14,17,23,0.95)",
    plot_bgcolor="rgba(14,17,23,0.95)",
    font=dict(family="Inter, Arial, sans-serif", color="#E0E0E0", size=13),
    legend=dict(
        bgcolor="rgba(30,30,40,0.8)",
        bordercolor="#444",
        borderwidth=1,
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
    ),
    margin=dict(l=60, r=40, t=80, b=60),
    xaxis=dict(
        gridcolor="rgba(80,80,80,0.3)",
        showgrid=True,
        zeroline=False,
    ),
    yaxis=dict(
        gridcolor="rgba(80,80,80,0.3)",
        showgrid=True,
        zeroline=False,
    ),
)


def _apply_theme(fig: go.Figure, title: str = "", height: int = 500) -> go.Figure:
    """Apply consistent dark theme to any Plotly figure."""
    layout = {**PLOT_LAYOUT, "title": dict(text=title, font=dict(size=18, color="#FFFFFF")), "height": height}
    fig.update_layout(**layout)
    return fig


# ── Chart Library ─────────────────────────────────────────────────────────────

def plot_efficient_frontier(
    frontier_df: pd.DataFrame,
    portfolios: Optional[dict[str, dict]] = None,
    show_sharpe_line: bool = True,
) -> go.Figure:
    """
    Plot the mean-variance efficient frontier.

    Parameters
    ----------
    frontier_df : pd.DataFrame
        Frontier data with columns: ['return', 'volatility', 'sharpe'].
    portfolios : dict, optional
        Named portfolios to overlay: {'Max Sharpe': {'return': 0.12, 'volatility': 0.15}}.
    show_sharpe_line : bool
        Whether to color the frontier by Sharpe ratio.

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    # Frontier line, colored by Sharpe
    fig.add_trace(
        go.Scatter(
            x=frontier_df["volatility"] * 100,
            y=frontier_df["return"] * 100,
            mode="lines+markers",
            marker=dict(
                size=5,
                color=frontier_df["sharpe"],
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Sharpe", x=1.05),
            ),
            line=dict(color=COLOR_PORTFOLIO, width=2),
            name="Efficient Frontier",
            hovertemplate="Vol: %{x:.2f}%<br>Return: %{y:.2f}%<br>Sharpe: %{marker.color:.3f}<extra></extra>",
        )
    )

    # Overlay named portfolios
    if portfolios:
        for name, stats in portfolios.items():
            color_map = {
                "Max Sharpe": COLOR_NEUTRAL,
                "Min Variance": COLOR_POSITIVE,
                "Equal Weight": COLOR_BENCHMARK,
                "Risk Parity": "#B4A7D6",
            }
            color = color_map.get(name, "#FFFFFF")
            fig.add_trace(
                go.Scatter(
                    x=[stats.get("volatility", 0) * 100],
                    y=[stats.get("return", 0) * 100],
                    mode="markers+text",
                    marker=dict(size=14, color=color, symbol="star", line=dict(width=2, color="white")),
                    text=[name],
                    textposition="top center",
                    textfont=dict(size=11, color=color),
                    name=name,
                    hovertemplate=f"<b>{name}</b><br>Vol: %{{x:.2f}}%<br>Return: %{{y:.2f}}%<extra></extra>",
                )
            )

    fig.update_xaxes(title_text="Annual Volatility (%)")
    fig.update_yaxes(title_text="Annual Return (%)")
    return _apply_theme(fig, "Efficient Frontier", height=550)


def plot_portfolio_weights(
    weights: pd.Series,
    title: str = "Portfolio Allocation",
    top_n: int = 20,
) -> go.Figure:
    """
    Horizontal bar chart of portfolio weights.

    Parameters
    ----------
    weights : pd.Series
        Portfolio weights indexed by ticker.
    title : str
        Chart title.
    top_n : int
        Show only the top N holdings by weight.
    """
    w = weights[weights > 0].sort_values(ascending=True).tail(top_n)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=w.values * 100,
            y=w.index.tolist(),
            orientation="h",
            marker=dict(
                color=w.values,
                colorscale="Blues",
                showscale=False,
                line=dict(width=0),
            ),
            text=[f"{v:.2f}%" for v in w.values * 100],
            textposition="outside",
            textfont=dict(size=11),
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )

    fig.update_xaxes(title_text="Weight (%)")
    fig.update_yaxes(tickfont=dict(size=11))
    height = max(400, len(w) * 25 + 100)
    return _apply_theme(fig, title, height=height)


def plot_sector_allocation(
    weights: pd.Series,
    sector_map: dict[str, str],
) -> go.Figure:
    """
    Donut chart showing sector allocation.

    Parameters
    ----------
    weights : pd.Series
        Portfolio weights indexed by ticker.
    sector_map : dict[str, str]
        {ticker: sector_name} mapping.
    """
    sector_weights = {}
    for ticker, w in weights.items():
        if w > 0:
            sector = sector_map.get(ticker, "Other")
            sector_weights[sector] = sector_weights.get(sector, 0) + w

    sectors = list(sector_weights.keys())
    values = [sector_weights[s] for s in sectors]

    fig = go.Figure(
        go.Pie(
            labels=sectors,
            values=values,
            hole=0.45,
            marker=dict(colors=PALETTE[: len(sectors)], line=dict(color="#0E1117", width=2)),
            texttemplate="%{label}<br>%{percent:.1%}",
            textfont=dict(size=11),
            hovertemplate="<b>%{label}</b><br>%{percent:.1%} (%{value:.3f})<extra></extra>",
        )
    )

    fig.add_annotation(
        text=f"{len(sectors)}<br>Sectors",
        x=0.5, y=0.5,
        font=dict(size=16, color="white"),
        showarrow=False,
    )
    return _apply_theme(fig, "Sector Allocation", height=480)


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = "Correlation Matrix",
) -> go.Figure:
    """
    Interactive correlation heatmap with diverging color scale.

    Parameters
    ----------
    corr_matrix : pd.DataFrame
        Correlation matrix (tickers × tickers).
    """
    tickers = list(corr_matrix.columns)

    fig = go.Figure(
        go.Heatmap(
            z=corr_matrix.values,
            x=tickers,
            y=tickers,
            colorscale=[
                [0.0, "#FF6B6B"],
                [0.5, "#1A1A2E"],
                [1.0, "#00D4FF"],
            ],
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=max(6, 10 - len(tickers) // 10)),
            hovertemplate="%{x} / %{y}<br>Corr: %{z:.3f}<extra></extra>",
            colorbar=dict(title="ρ"),
        )
    )

    fig.update_xaxes(tickangle=-45, tickfont=dict(size=max(6, 11 - len(tickers) // 10)))
    fig.update_yaxes(tickfont=dict(size=max(6, 11 - len(tickers) // 10)))
    size = max(500, len(tickers) * 22)
    return _apply_theme(fig, title, height=min(size, 900))


def plot_risk_contribution(
    weights: pd.Series,
    cov: pd.DataFrame,
    title: str = "Risk Contribution per Asset",
    top_n: int = 20,
) -> go.Figure:
    """
    Bar chart of marginal risk contribution per asset.

    Risk Contribution_i = w_i * (Σw)_i / sqrt(w^T Σ w)

    Parameters
    ----------
    weights : pd.Series
        Portfolio weights.
    cov : pd.DataFrame
        Annualized covariance matrix.
    """
    w = weights.reindex(cov.index).fillna(0).values
    cov_mat = cov.values
    port_vol = np.sqrt(w @ cov_mat @ w)

    marginal_contrib = cov_mat @ w
    risk_contrib = w * marginal_contrib / (port_vol + 1e-12)
    risk_pct = risk_contrib / risk_contrib.sum()

    rc_series = pd.Series(risk_pct, index=cov.index)
    rc_series = rc_series[rc_series > 0].sort_values(ascending=True).tail(top_n)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=rc_series.values * 100,
            y=rc_series.index.tolist(),
            orientation="h",
            marker=dict(
                color=rc_series.values,
                colorscale="RdYlGn_r",
                showscale=False,
            ),
            text=[f"{v:.1f}%" for v in rc_series.values * 100],
            textposition="outside",
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
            name="Risk Contribution",
        )
    )

    # Equal risk line
    eq_rc = 100 / len(weights[weights > 0])
    fig.add_vline(
        x=eq_rc,
        line_dash="dash",
        line_color=COLOR_NEUTRAL,
        annotation_text=f"Equal: {eq_rc:.1f}%",
        annotation_position="top right",
    )

    fig.update_xaxes(title_text="Risk Contribution (%)")
    height = max(400, len(rc_series) * 25 + 100)
    return _apply_theme(fig, title, height=height)


def plot_equity_curves(
    portfolio_equity: pd.Series,
    benchmark_equity: Optional[pd.Series] = None,
    title: str = "Portfolio Growth",
) -> go.Figure:
    """
    Cumulative equity curve with optional benchmark overlay.

    Parameters
    ----------
    portfolio_equity : pd.Series
        Portfolio value over time.
    benchmark_equity : pd.Series, optional
        Benchmark value over time (same starting value).
    """
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=portfolio_equity.index,
            y=portfolio_equity.values,
            mode="lines",
            name="Portfolio",
            line=dict(color=COLOR_PORTFOLIO, width=2.5),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Value: $%{y:,.0f}<extra></extra>",
            fill="tozeroy",
            fillcolor="rgba(0,212,255,0.06)",
        )
    )

    if benchmark_equity is not None:
        fig.add_trace(
            go.Scatter(
                x=benchmark_equity.index,
                y=benchmark_equity.values,
                mode="lines",
                name="Benchmark",
                line=dict(color=COLOR_BENCHMARK, width=1.8, dash="dash"),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Benchmark: $%{y:,.0f}<extra></extra>",
            )
        )

    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Portfolio Value ($)", tickformat="$,.0f")
    return _apply_theme(fig, title, height=450)


def plot_drawdown(
    portfolio_returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
) -> go.Figure:
    """
    Underwater drawdown chart.

    Parameters
    ----------
    portfolio_returns : pd.Series
        Daily portfolio returns.
    benchmark_returns : pd.Series, optional
        Daily benchmark returns.
    """
    equity = (1 + portfolio_returns).cumprod()
    dd = compute_drawdown_series(equity)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dd.index,
            y=dd.values * 100,
            mode="lines",
            name="Portfolio Drawdown",
            line=dict(color=COLOR_NEGATIVE, width=1.5),
            fill="tozeroy",
            fillcolor="rgba(255,107,107,0.25)",
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Drawdown: %{y:.2f}%<extra></extra>",
        )
    )

    if benchmark_returns is not None:
        bench_eq = (1 + benchmark_returns).cumprod()
        bench_dd = compute_drawdown_series(bench_eq)
        fig.add_trace(
            go.Scatter(
                x=bench_dd.index,
                y=bench_dd.values * 100,
                mode="lines",
                name="Benchmark Drawdown",
                line=dict(color=COLOR_NEUTRAL, width=1.2, dash="dot"),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Bench DD: %{y:.2f}%<extra></extra>",
            )
        )

    # Max drawdown annotation
    max_dd_idx = dd.idxmin()
    fig.add_annotation(
        x=max_dd_idx,
        y=float(dd.min() * 100),
        text=f"Max DD: {dd.min()*100:.1f}%",
        showarrow=True,
        arrowhead=2,
        arrowcolor=COLOR_NEGATIVE,
        font=dict(color=COLOR_NEGATIVE, size=12),
        bgcolor="rgba(0,0,0,0.6)",
    )

    fig.update_yaxes(title_text="Drawdown (%)")
    fig.update_xaxes(title_text="Date")
    return _apply_theme(fig, "Drawdown Analysis", height=380)


def plot_rolling_sharpe(
    portfolio_returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    window: int = 63,
    rf: float = 0.05,
) -> go.Figure:
    """
    Rolling Sharpe ratio with benchmark comparison.
    """
    rf_daily = rf / 252
    excess = portfolio_returns - rf_daily
    roll_sharpe = (excess.rolling(window).mean() / excess.rolling(window).std()) * np.sqrt(252)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=roll_sharpe.index,
            y=roll_sharpe.values,
            mode="lines",
            name=f"Portfolio ({window}d Rolling Sharpe)",
            line=dict(color=COLOR_PORTFOLIO, width=2),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Sharpe: %{y:.3f}<extra></extra>",
        )
    )

    if benchmark_returns is not None:
        bench_excess = benchmark_returns - rf_daily
        bench_sharpe = (
            bench_excess.rolling(window).mean() / bench_excess.rolling(window).std()
        ) * np.sqrt(252)
        fig.add_trace(
            go.Scatter(
                x=bench_sharpe.index,
                y=bench_sharpe.values,
                mode="lines",
                name=f"Benchmark ({window}d Rolling Sharpe)",
                line=dict(color=COLOR_BENCHMARK, width=1.5, dash="dash"),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Bench Sharpe: %{y:.3f}<extra></extra>",
            )
        )

    # Zero and 1.0 reference lines
    fig.add_hline(y=0, line_dash="solid", line_color="rgba(255,255,255,0.3)", line_width=1)
    fig.add_hline(y=1.0, line_dash="dash", line_color=COLOR_POSITIVE, line_width=1,
                  annotation_text="Sharpe = 1.0", annotation_position="right")

    fig.update_yaxes(title_text="Rolling Sharpe Ratio")
    fig.update_xaxes(title_text="Date")
    return _apply_theme(fig, f"Rolling Sharpe Ratio ({window}-Day Window)", height=400)


def plot_rolling_volatility(
    portfolio_returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    window: int = 63,
) -> go.Figure:
    """Rolling annualized volatility chart."""
    roll_vol = portfolio_returns.rolling(window).std() * np.sqrt(252) * 100

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=roll_vol.index,
            y=roll_vol.values,
            mode="lines",
            name="Portfolio Volatility",
            line=dict(color=COLOR_PORTFOLIO, width=2),
            fill="tozeroy",
            fillcolor="rgba(0,212,255,0.07)",
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Vol: %{y:.2f}%<extra></extra>",
        )
    )

    if benchmark_returns is not None:
        bench_vol = benchmark_returns.rolling(window).std() * np.sqrt(252) * 100
        fig.add_trace(
            go.Scatter(
                x=bench_vol.index,
                y=bench_vol.values,
                mode="lines",
                name="Benchmark Volatility",
                line=dict(color=COLOR_BENCHMARK, width=1.5, dash="dash"),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Bench Vol: %{y:.2f}%<extra></extra>",
            )
        )

    fig.update_yaxes(title_text="Annualized Volatility (%)")
    fig.update_xaxes(title_text="Date")
    return _apply_theme(fig, f"Rolling Volatility ({window}-Day Window)", height=400)


def plot_return_distribution(
    portfolio_returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
) -> go.Figure:
    """
    Daily return distribution histogram with normal overlay.
    """
    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=portfolio_returns.values * 100,
            name="Portfolio",
            opacity=0.75,
            marker_color=COLOR_PORTFOLIO,
            nbinsx=60,
            histnorm="probability density",
            hovertemplate="Return: %{x:.2f}%<br>Density: %{y:.4f}<extra></extra>",
        )
    )

    if benchmark_returns is not None:
        fig.add_trace(
            go.Histogram(
                x=benchmark_returns.values * 100,
                name="Benchmark",
                opacity=0.55,
                marker_color=COLOR_BENCHMARK,
                nbinsx=60,
                histnorm="probability density",
                hovertemplate="Return: %{x:.2f}%<br>Density: %{y:.4f}<extra></extra>",
            )
        )

    # Normal distribution overlay
    from scipy import stats as sp_stats
    x_range = np.linspace(
        portfolio_returns.min() * 100 * 1.2,
        portfolio_returns.max() * 100 * 1.2,
        300,
    )
    mu = portfolio_returns.mean() * 100
    sigma = portfolio_returns.std() * 100
    normal_y = sp_stats.norm.pdf(x_range, mu, sigma)
    fig.add_trace(
        go.Scatter(
            x=x_range,
            y=normal_y,
            mode="lines",
            name="Normal Fit",
            line=dict(color=COLOR_NEUTRAL, dash="dash", width=2),
        )
    )

    fig.update_xaxes(title_text="Daily Return (%)")
    fig.update_yaxes(title_text="Probability Density")
    fig.update_layout(barmode="overlay")
    return _apply_theme(fig, "Return Distribution", height=420)


def plot_turnover(turnover_series: pd.Series) -> go.Figure:
    """Bar chart of portfolio turnover at each rebalance."""
    fig = go.Figure()

    rb = turnover_series[turnover_series > 0]
    fig.add_trace(
        go.Bar(
            x=rb.index,
            y=rb.values * 100,
            name="Turnover",
            marker_color=COLOR_NEUTRAL,
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Turnover: %{y:.1f}%<extra></extra>",
        )
    )

    avg = rb.mean() * 100
    fig.add_hline(
        y=avg,
        line_dash="dash",
        line_color=COLOR_BENCHMARK,
        annotation_text=f"Avg: {avg:.1f}%",
    )

    fig.update_yaxes(title_text="Portfolio Turnover (%)")
    fig.update_xaxes(title_text="Rebalance Date")
    return _apply_theme(fig, "Portfolio Turnover History", height=360)


def plot_monte_carlo(
    simulations: pd.DataFrame,
    actual_equity: Optional[pd.Series] = None,
    percentiles: tuple[float, float] = (5, 95),
) -> go.Figure:
    """
    Monte Carlo fan chart with percentile bands.

    Parameters
    ----------
    simulations : pd.DataFrame
        Simulated portfolio paths (rows=time, cols=simulations).
    actual_equity : pd.Series, optional
        Actual historical equity curve for reference.
    percentiles : tuple
        Confidence interval percentiles to shade.
    """
    p_low, p_high = percentiles
    lower = simulations.quantile(p_low / 100, axis=1)
    upper = simulations.quantile(p_high / 100, axis=1)
    median = simulations.median(axis=1)

    fig = go.Figure()

    # Confidence band
    fig.add_trace(
        go.Scatter(
            x=list(range(len(upper))) + list(range(len(lower)))[::-1],
            y=list(upper.values) + list(lower.values)[::-1],
            fill="toself",
            fillcolor="rgba(0,212,255,0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            name=f"{p_low}–{p_high}% Confidence",
            hoverinfo="skip",
        )
    )

    # Median path
    fig.add_trace(
        go.Scatter(
            x=list(range(len(median))),
            y=median.values,
            mode="lines",
            name="Median Path",
            line=dict(color=COLOR_PORTFOLIO, width=2.5),
            hovertemplate="Day: %{x}<br>Median: $%{y:,.0f}<extra></extra>",
        )
    )

    # Sample paths
    sample_cols = simulations.columns[:50]  # Show max 50 paths
    for col in sample_cols:
        fig.add_trace(
            go.Scatter(
                x=list(range(len(simulations))),
                y=simulations[col].values,
                mode="lines",
                line=dict(color="rgba(0,212,255,0.08)", width=0.5),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.update_xaxes(title_text="Trading Days")
    fig.update_yaxes(title_text="Portfolio Value ($)", tickformat="$,.0f")
    return _apply_theme(fig, "Monte Carlo Simulation", height=480)
