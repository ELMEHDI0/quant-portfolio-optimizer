"""
performance.py
--------------
Portfolio performance analytics and attribution.

Provides:
  - Periodic (monthly, annual) return tables
  - Rolling performance metrics
  - Performance attribution (Brinson-Hood-Beebower style)
  - Factor performance contribution
  - Return decomposition
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .utils import setup_logger, annualize_returns, annualize_volatility

logger = setup_logger(__name__)


class PerformanceAnalyzer:
    """
    Computes performance attribution and periodic return tables.

    Parameters
    ----------
    portfolio_returns : pd.Series
        Daily portfolio returns.
    weights_history : pd.DataFrame, optional
        Portfolio weights at each rebalance date.
    benchmark_returns : pd.Series, optional
        Daily benchmark returns.
    asset_returns : pd.DataFrame, optional
        Individual asset daily returns.
    """

    def __init__(
        self,
        portfolio_returns: pd.Series,
        weights_history: Optional[pd.DataFrame] = None,
        benchmark_returns: Optional[pd.Series] = None,
        asset_returns: Optional[pd.DataFrame] = None,
    ) -> None:
        self.returns = portfolio_returns.dropna()
        self.weights_history = weights_history
        self.benchmark = benchmark_returns
        self.asset_returns = asset_returns

    # ── Periodic Returns ──────────────────────────────────────────────────────

    def monthly_returns_table(self) -> pd.DataFrame:
        """
        Pivot table of monthly returns by year × month.

        Returns
        -------
        pd.DataFrame
            Rows = years, Columns = Jan..Dec + Annual.
        """
        monthly = (1 + self.returns).resample("ME").prod() - 1
        monthly.index = pd.to_datetime(monthly.index)

        table = monthly.groupby([monthly.index.year, monthly.index.month]).first()
        table.index = pd.MultiIndex.from_tuples(table.index)
        pivot = table.unstack(level=1)
        pivot.columns = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ][:pivot.shape[1]]

        # Annual return
        annual = (1 + self.returns).resample("YE").prod() - 1
        pivot["Annual"] = annual.values[: len(pivot)]
        return pivot

    def annual_returns(self) -> pd.Series:
        """Calendar year returns."""
        return (1 + self.returns).resample("YE").prod() - 1

    def quarterly_returns(self) -> pd.Series:
        """Calendar quarter returns."""
        return (1 + self.returns).resample("QE").prod() - 1

    # ── Cumulative ────────────────────────────────────────────────────────────

    def cumulative_return(self) -> pd.Series:
        """Running cumulative return from start."""
        return (1 + self.returns).cumprod() - 1

    def relative_return(self) -> Optional[pd.Series]:
        """Cumulative active return vs benchmark."""
        if self.benchmark is None:
            return None
        common = self.returns.index.intersection(self.benchmark.index)
        port = (1 + self.returns.loc[common]).cumprod()
        bench = (1 + self.benchmark.loc[common]).cumprod()
        return (port - bench).rename("Active Return")

    # ── Rolling ───────────────────────────────────────────────────────────────

    def rolling_returns(self, window: int = 252) -> pd.Series:
        """Rolling annualized return."""
        rolling_cumret = (1 + self.returns).rolling(window).apply(np.prod, raw=True)
        return rolling_cumret ** (252 / window) - 1

    def rolling_sharpe(self, window: int = 63, rf_annual: float = 0.05) -> pd.Series:
        """Rolling Sharpe ratio."""
        rf_daily = rf_annual / 252
        excess = self.returns - rf_daily
        return (excess.rolling(window).mean() / excess.rolling(window).std()) * np.sqrt(252)

    def rolling_active_return(self, window: int = 63) -> Optional[pd.Series]:
        """Rolling annualized active return vs benchmark."""
        if self.benchmark is None:
            return None
        common = self.returns.index.intersection(self.benchmark.index)
        active = self.returns.loc[common] - self.benchmark.loc[common]
        return active.rolling(window).mean() * 252

    # ── Performance Attribution ───────────────────────────────────────────────

    def sector_attribution(
        self,
        sector_map: dict[str, str],
        benchmark_weights: Optional[dict[str, float]] = None,
    ) -> pd.DataFrame:
        """
        Brinson-Hood-Beebower (BHB) attribution by sector.

        Decompose active return into:
          - Allocation effect: (w_p - w_b) * (R_b_sector - R_b)
          - Selection effect: w_b * (R_p_sector - R_b_sector)
          - Interaction effect: (w_p - w_b) * (R_p_sector - R_b_sector)

        Parameters
        ----------
        sector_map : dict[str, str]
            {ticker: sector_name}
        benchmark_weights : dict[str, float], optional
            Benchmark weights per asset. Defaults to equal weight.

        Returns
        -------
        pd.DataFrame
            Attribution table with sector-level decomposition.
        """
        if self.weights_history is None or self.asset_returns is None:
            logger.warning("Weights history or asset returns not provided.")
            return pd.DataFrame()

        tickers = [t for t in self.weights_history.columns if t in self.asset_returns.columns]
        if not tickers:
            return pd.DataFrame()

        # Use last rebalance weights
        port_w = self.weights_history.iloc[-1][tickers]
        if benchmark_weights:
            bench_w = pd.Series(benchmark_weights).reindex(tickers).fillna(0)
            bench_w = bench_w / bench_w.sum()
        else:
            bench_w = pd.Series(np.ones(len(tickers)) / len(tickers), index=tickers)

        # Total returns over backtest
        asset_rets = (1 + self.asset_returns[tickers]).prod() - 1

        # Group by sector
        sectors = pd.Series(sector_map).reindex(tickers).fillna("Other")
        unique_sectors = sectors.unique()

        rows = []
        bench_total = float((asset_rets * bench_w).sum())

        for sector in unique_sectors:
            mask = sectors == sector
            if mask.sum() == 0:
                continue

            wp = float(port_w[mask].sum())
            wb = float(bench_w[mask].sum())

            # Sector returns (value-weighted)
            rp = float(
                (asset_rets[mask] * port_w[mask]).sum() / (wp + 1e-12)
            )
            rb = float(
                (asset_rets[mask] * bench_w[mask]).sum() / (wb + 1e-12)
            )

            allocation = (wp - wb) * (rb - bench_total)
            selection = wb * (rp - rb)
            interaction = (wp - wb) * (rp - rb)

            rows.append(
                {
                    "Sector": sector,
                    "Port Weight": wp,
                    "Bench Weight": wb,
                    "Port Return": rp,
                    "Bench Return": rb,
                    "Allocation Effect": allocation,
                    "Selection Effect": selection,
                    "Interaction Effect": interaction,
                    "Total Effect": allocation + selection + interaction,
                }
            )

        if not rows:
            return pd.DataFrame()

        return pd.DataFrame(rows).set_index("Sector").sort_values(
            "Total Effect", ascending=False
        )

    def weight_attribution(self) -> Optional[pd.DataFrame]:
        """
        Per-asset contribution to portfolio return.

        Return contribution = weight × asset return.

        Returns
        -------
        pd.DataFrame
            Sorted contribution table.
        """
        if self.weights_history is None or self.asset_returns is None:
            return None

        tickers = [
            t for t in self.weights_history.columns
            if t in self.asset_returns.columns
        ]
        if not tickers:
            return None

        avg_weights = self.weights_history[tickers].mean()
        total_asset_rets = (1 + self.asset_returns[tickers]).prod() - 1
        contribution = avg_weights * total_asset_rets

        return pd.DataFrame(
            {
                "Avg Weight": avg_weights,
                "Asset Return": total_asset_rets,
                "Contribution": contribution,
            }
        ).sort_values("Contribution", ascending=False)

    # ── Summary Table ─────────────────────────────────────────────────────────

    def summary_statistics(self, rf: float = 0.05) -> pd.DataFrame:
        """
        Key performance statistics in a clean comparison table.

        Parameters
        ----------
        rf : float
            Annual risk-free rate.

        Returns
        -------
        pd.DataFrame
        """
        freq = 252
        returns_dict = {"Portfolio": self.returns}
        if self.benchmark is not None:
            common = self.returns.index.intersection(self.benchmark.index)
            returns_dict["Benchmark"] = self.benchmark.loc[common]

        rows = {}
        for name, rets in returns_dict.items():
            ann_ret = annualize_returns(rets, freq)
            ann_vol = annualize_volatility(rets, freq)
            cum = float((1 + rets).prod() - 1)
            sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else np.nan

            # Drawdown
            eq = (1 + rets).cumprod()
            mdd = float((eq / eq.cummax() - 1).min())

            rows[name] = {
                "Total Return": f"{cum:.2%}",
                "Ann. Return": f"{ann_ret:.2%}",
                "Ann. Volatility": f"{ann_vol:.2%}",
                "Sharpe Ratio": f"{sharpe:.3f}",
                "Max Drawdown": f"{mdd:.2%}",
                "Calmar Ratio": f"{ann_ret / abs(mdd):.3f}" if mdd != 0 else "N/A",
            }

        return pd.DataFrame(rows)
