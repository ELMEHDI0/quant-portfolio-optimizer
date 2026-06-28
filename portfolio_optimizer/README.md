# QuantPort — Quantitative Portfolio Optimization System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/CVXPY-1.4-green?style=flat-square" />
  <img src="https://img.shields.io/badge/Streamlit-1.28-red?style=flat-square" />
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square" />
  <img src="https://img.shields.io/badge/Status-Production--Ready-brightgreen?style=flat-square" />
</p>

> A professional, production-grade quantitative portfolio construction and risk analytics platform built for financial engineers, quantitative researchers, and institutional portfolio managers.

---

## Table of Contents

1. [Overview](#overview)
2. [Portfolio Optimization Theory](#portfolio-optimization-theory)
3. [Optimization Methods](#optimization-methods)
4. [Risk Metrics](#risk-metrics)
5. [Architecture](#architecture)
6. [Installation](#installation)
7. [Quick Start](#quick-start)
8. [Usage — CLI](#usage--cli)
9. [Usage — Dashboard](#usage--dashboard)
10. [Configuration](#configuration)
11. [Examples](#examples)
12. [Testing](#testing)
13. [Future Improvements](#future-improvements)

---

## Overview

QuantPort is a modular, extensible portfolio optimization system designed to replicate the quantitative workflow used at hedge funds and asset management firms. It covers the full research pipeline:

```
Market Data → Preprocessing → Return Estimation → Covariance Estimation
           → Portfolio Optimization → Risk Analytics → Backtesting → Visualization
```

### Key Capabilities

| Feature | Details |
|---|---|
| **Asset Universe** | 10–500+ assets from Yahoo Finance |
| **Optimization Objectives** | 9 objectives (Max Sharpe, Min Variance, Risk Parity, HRP, and more) |
| **Covariance Estimators** | Sample, Ledoit-Wolf, OAS, Constant Correlation, Exponential Weighted |
| **Expected Return Models** | Historical mean, EMA, CAPM, Black-Litterman, Factor Model |
| **Constraints** | Position limits, leverage, sector caps, turnover, cardinality |
| **Backtesting** | Walk-forward with transaction costs, slippage, and benchmark comparison |
| **Risk Metrics** | 20+ metrics including VaR, CVaR, Sortino, Calmar, Alpha, Beta |
| **Visualization** | 12 interactive Plotly charts |
| **Dashboard** | Full Streamlit web application |

---

## Portfolio Optimization Theory

### Mean-Variance Framework (Markowitz, 1952)

The foundational framework for modern portfolio theory. Given N assets with:
- **μ** = vector of expected returns (N×1)
- **Σ** = covariance matrix (N×N)
- **w** = portfolio weight vector (N×1)

The portfolio has:
- **Expected Return**: E[R_p] = **w**ᵀ**μ**
- **Variance**: σ²_p = **w**ᵀ**Σ**w

The **Efficient Frontier** is the set of portfolios that maximize return for any given level of risk (or equivalently, minimize risk for any given return).

### The Optimization Problem

**Maximum Sharpe Ratio** (Dinkelbach parametric transform):
```
max  (wᵀμ - Rf) / sqrt(wᵀΣw)
s.t. Σwᵢ = 1, wᵢ ≥ 0
```

**Minimum Variance** (Global Minimum Variance Portfolio):
```
min  wᵀΣw
s.t. Σwᵢ = 1, wᵢ ≥ 0
```

**Mean-Variance Utility**:
```
max  wᵀμ - (λ/2) wᵀΣw
s.t. constraints
```

Where λ is the risk aversion coefficient.

### Covariance Estimation

The sample covariance matrix is unreliable when N/T is large (many assets, limited history). We implement **Ledoit-Wolf shrinkage** (2004):

```
Σ_shrunk = (1-α) · S + α · F
```

Where S is the sample covariance, F is a structured target (scaled identity or constant-correlation matrix), and α is an analytically optimal shrinkage coefficient.

### Black-Litterman Model

Combines **market equilibrium returns** (implied by market capitalizations) with **investor views** via Bayesian updating:

- **Equilibrium returns**: π = λΣw_market
- **Posterior**: μ_BL = [(τΣ)⁻¹ + Pᵀ Ω⁻¹ P]⁻¹ [(τΣ)⁻¹π + Pᵀ Ω⁻¹ Q]

Where P is the pick matrix encoding views, Q is the view return vector, and Ω is the view uncertainty matrix.

### Risk Parity (Equal Risk Contribution)

Each asset contributes equally to total portfolio risk:

```
RC_i = w_i · (∂σ_p / ∂w_i) = w_i · (Σw)_i / σ_p = σ_p / N  ∀i
```

Solved iteratively via the Spinu (2013) algorithm: a constrained optimization of a modified log-barrier objective.

### Hierarchical Risk Parity (López de Prado, 2016)

Uses **hierarchical clustering** on the correlation matrix to group similar assets, then applies **inverse-variance weighting** recursively within and between clusters. Unlike classical MVO, HRP requires no matrix inversion and is more stable out-of-sample.

---

## Optimization Methods

| Method | Objective | Notes |
|---|---|---|
| `max_sharpe` | Maximize Sharpe Ratio | Dinkelbach parametric transform |
| `min_variance` | Minimize Portfolio Variance | Global Minimum Variance Portfolio |
| `risk_parity` | Equal Risk Contribution | Spinu iterative algorithm |
| `equal_weight` | 1/N allocation | Naive diversification benchmark |
| `max_diversification` | Maximize Diversification Ratio | Choueifaty & Coignard (2008) |
| `target_return` | Min Variance s.t. Return ≥ Target | Frontier point |
| `target_volatility` | Max Return s.t. Vol ≤ Target | Frontier point |
| `mean_variance` | Max Mean-Variance Utility | Parameterized by λ |
| `hrp` | Hierarchical Risk Parity | Clustering-based; no matrix inversion |

---

## Risk Metrics

### Return Metrics
| Metric | Description |
|---|---|
| Total Return | Cumulative compounded return |
| CAGR | Compound Annual Growth Rate |
| Annual Volatility | Annualized standard deviation |

### Risk-Adjusted Performance
| Metric | Formula |
|---|---|
| Sharpe Ratio | (R_p - R_f) / σ_p |
| Sortino Ratio | (R_p - R_f) / σ_downside |
| Calmar Ratio | CAGR / \|Max Drawdown\| |
| Treynor Ratio | (R_p - R_f) / β |
| Information Ratio | Active Return / Tracking Error |

### Tail Risk
| Metric | Description |
|---|---|
| Historical VaR 95%/99% | Non-parametric loss at confidence level |
| Parametric VaR | Gaussian approximation |
| CVaR / Expected Shortfall | Mean loss beyond VaR threshold |

### Drawdown
| Metric | Description |
|---|---|
| Max Drawdown | Worst peak-to-trough decline |
| Average Drawdown | Mean drawdown over period |
| Max DD Duration | Longest time below prior peak (days) |

### Factor Metrics
| Metric | Formula |
|---|---|
| Beta | Cov(R_p, R_b) / Var(R_b) |
| Alpha (Jensen's) | R_p - [R_f + β(R_b - R_f)] |
| Tracking Error | std(R_p - R_b) × √252 |
| R-Squared | Corr(R_p, R_b)² |

---

## Architecture

```
portfolio_optimizer/
│
├── config/
│   ├── default.yaml          ← All tunable parameters
│   └── sectors.yaml          ← GICS sector classification
│
├── data/
│   └── cache/                ← Cached price parquet files
│
├── src/
│   ├── __init__.py           ← Public API exports
│   ├── data_loader.py        ← Yahoo Finance downloader + cache
│   ├── preprocessing.py      ← Data cleaning + outlier handling
│   ├── returns.py            ← Expected return estimators
│   ├── covariance.py         ← Covariance shrinkage estimators
│   ├── constraints.py        ← CVXPY constraint builders
│   ├── optimizer.py          ← All optimization objectives
│   ├── backtester.py         ← Walk-forward backtest engine
│   ├── risk.py               ← Full risk metric suite
│   ├── performance.py        ← Attribution & periodic tables
│   ├── visualization.py      ← Plotly chart library
│   └── utils.py              ← Shared helpers + logging
│
├── tests/
│   └── test_core.py          ← Pytest test suite (60+ tests)
│
├── app.py                    ← Streamlit dashboard
├── main.py                   ← CLI entry point
├── requirements.txt
└── README.md
```

### Design Principles

- **Separation of concerns**: Each module has a single responsibility
- **No hard-coding**: All parameters live in `config/default.yaml`
- **Look-ahead free**: Backtest uses only data available before each rebalance
- **Numerically stable**: Ledoit-Wolf shrinkage, PD matrix correction, solver fallbacks
- **Type-annotated**: Full type hints for IDE support and documentation
- **Fully logged**: Structured logs to console and `logs/portfolio_optimizer.log`

---

## Installation

### Prerequisites

- Python 3.10 or higher
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/your-username/portfolio-optimizer.git
cd portfolio-optimizer

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Dependencies

```
numpy, pandas, scipy           ← Numerical computing
cvxpy                          ← Convex optimization solver
PyPortfolioOpt                 ← Portfolio optimization utilities
plotly, matplotlib, seaborn    ← Visualization
streamlit                      ← Web dashboard
yfinance                       ← Market data
statsmodels, scikit-learn      ← Statistics and ML
PyYAML                         ← Configuration files
```

---

## Quick Start

```python
from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.returns import ReturnsEstimator
from src.covariance import CovarianceEstimator
from src.constraints import ConstraintConfig
from src.optimizer import PortfolioOptimizer

# 1. Download data
loader = DataLoader(["AAPL", "MSFT", "GOOGL", "NVDA", "META"], start="2020-01-01")
prices = loader.download()

# 2. Preprocess
prices_clean = DataPreprocessor(prices).run()

# 3. Estimate parameters
estimator = ReturnsEstimator(prices_clean)
simple_rets = estimator.simple_returns()
mu = estimator.mean_historical_return(simple_rets)
cov = CovarianceEstimator(simple_rets).ledoit_wolf()

# 4. Optimize
constraints = ConstraintConfig(max_weight=0.30)
optimizer = PortfolioOptimizer(mu, cov, constraint_config=constraints)
result = optimizer.optimize("max_sharpe")

print(result.weights.to_string())
print(f"Sharpe: {result.sharpe:.3f}")
print(f"Return: {result.expected_return:.2%}")
print(f"Volatility: {result.volatility:.2%}")
```

---

## Usage — CLI

```bash
# Basic optimization with default universe (80 assets)
python main.py --objective max_sharpe

# Custom tickers
python main.py --objective min_variance --tickers AAPL MSFT GOOGL AMZN NVDA

# Walk-forward backtest with monthly rebalancing
python main.py --objective max_sharpe --backtest --rebalance monthly

# Compute efficient frontier + save all plots
python main.py --frontier --save-plots --output-dir results/

# Monte Carlo simulation
python main.py --monte-carlo --simulations 5000

# Long-short portfolio (1.5x leverage)
python main.py --objective max_sharpe --leverage 1.5 --max-weight 0.15

# Full configuration
python main.py \
  --objective hrp \
  --tickers AAPL MSFT GOOGL NVDA META AMZN JPM BAC V MA \
  --start 2019-01-01 \
  --benchmark QQQ \
  --max-weight 0.20 \
  --leverage 1.0 \
  --covariance ledoit_wolf \
  --backtest \
  --rebalance quarterly \
  --save-plots \
  --output-dir results/hrp_run/
```

### CLI Arguments Reference

| Argument | Default | Description |
|---|---|---|
| `--objective` | `max_sharpe` | Optimization objective |
| `--tickers` | Config universe | Space-separated ticker list |
| `--start` | `2019-01-01` | Data start date |
| `--end` | Today | Data end date |
| `--benchmark` | `SPY` | Benchmark ticker |
| `--max-weight` | `0.10` | Max single-asset weight |
| `--leverage` | `1.0` | Max leverage (>1 = long-short) |
| `--risk-free` | `0.05` | Annual risk-free rate |
| `--covariance` | `ledoit_wolf` | Covariance method |
| `--backtest` | False | Run walk-forward backtest |
| `--rebalance` | `monthly` | Backtest rebalance frequency |
| `--frontier` | False | Compute efficient frontier |
| `--monte-carlo` | False | Run Monte Carlo simulation |
| `--simulations` | `1000` | Number of MC paths |
| `--save-plots` | False | Export charts as HTML |
| `--no-cache` | False | Bypass data cache |

---

## Usage — Dashboard

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501` to access the interactive dashboard.

### Dashboard Features

**Sidebar Controls:**
- Asset universe selector (preset or custom ticker input)
- Date range picker
- 9 optimization objective choices
- Covariance estimator selector
- Position size limits
- Leverage slider
- Per-sector exposure limits
- Backtest configuration (frequency, transaction costs, slippage)

**Tabs:**

| Tab | Content |
|---|---|
| 📊 Overview | Portfolio weights, sector donut, risk contribution |
| 📈 Efficient Frontier | Interactive frontier with 5 named portfolios |
| 🛡 Risk Analytics | Full risk report table + correlation heatmap |
| ⏪ Backtest | Equity curve, drawdown, rolling Sharpe, turnover, monthly returns |
| 🎲 Monte Carlo | Fan chart with configurable paths and horizon |
| 📋 Holdings | Full holdings table with CSV download |

---

## Configuration

Edit `config/default.yaml` to change system-wide defaults:

```yaml
# Risk-free rate
universe:
  risk_free_rate: 0.0525

# Position limits
constraints:
  max_weight: 0.10       # 10% max single-asset weight
  min_weight: 0.001      # 0.1% minimum
  max_leverage: 1.0      # Long-only
  turnover_limit: 0.30   # 30% max turnover per rebalance
  cash_allocation: 0.02  # 2% cash buffer

  sector_limits:
    Technology: 0.35
    Healthcare: 0.20
    Financials: 0.20

# Covariance
covariance:
  method: "ledoit_wolf"

# Backtesting
backtesting:
  rebalance_frequency: "monthly"
  transaction_cost_bps: 10
  slippage_bps: 5
  initial_capital: 1_000_000
```

---

## Examples

### Example 1: Risk Parity Portfolio

```python
from src.optimizer import PortfolioOptimizer
from src.constraints import ConstraintConfig

# Equal risk contribution across all assets
cfg = ConstraintConfig(max_weight=0.15)
opt = PortfolioOptimizer(mu, cov, constraint_config=cfg)
rp = opt.risk_parity()
print(f"Risk Parity Sharpe: {rp.sharpe:.3f}")
```

### Example 2: Black-Litterman with Views

```python
from src.returns import ReturnsEstimator

est = ReturnsEstimator(prices)
views = {
    "NVDA": 0.25,   # Bullish on NVDA: expect 25% annual return
    "META": 0.18,   # Moderately bullish on META
    "XOM": 0.05,    # Neutral on energy
}

mu_bl = est.black_litterman(
    cov_matrix=cov,
    views=views,
    risk_aversion=2.5,
    tau=0.05,
)

opt = PortfolioOptimizer(mu_bl, cov)
result = opt.optimize("max_sharpe")
```

### Example 3: Walk-Forward Backtest

```python
from src.backtester import Backtester, BacktestConfig

bt = Backtester(
    prices=prices,
    benchmark_prices=spy_prices,
    backtest_config=BacktestConfig(
        rebalance_frequency="quarterly",
        transaction_cost_bps=10,
        slippage_bps=5,
        objective="min_variance",
    ),
)
result = bt.run(start_date="2020-01-01")
print(f"CAGR: {result.risk_report.annualized_return:.2%}")
print(f"Max Drawdown: {result.risk_report.max_drawdown:.2%}")
```

### Example 4: Sector-Constrained Optimization

```python
from src.constraints import ConstraintConfig

cfg = ConstraintConfig(
    max_weight=0.08,
    sector_limits={
        "Technology": 0.30,    # Tech ≤ 30%
        "Financials": 0.20,    # Financials ≤ 20%
        "Healthcare": 0.20,    # Healthcare ≤ 20%
        "Energy": 0.10,        # Energy ≤ 10%
    },
)

opt = PortfolioOptimizer(mu, cov, constraint_config=cfg)
result = opt.optimize("max_sharpe")
```

### Example 5: Monte Carlo Simulation

```python
from src.backtester import Backtester

bt = Backtester(prices=prices)
mc = bt.monte_carlo_simulation(n_simulations=5000, horizon_days=504)

# 5th and 95th percentiles
final = mc.iloc[-1]
print(f"Median outcome: ${final.median():,.0f}")
print(f"5th percentile: ${final.quantile(0.05):,.0f}")
print(f"95th percentile: ${final.quantile(0.95):,.0f}")
print(f"P(profit): {(final > 1_000_000).mean():.1%}")
```

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=src --cov-report=term-missing

# Run specific test class
pytest tests/test_core.py::TestPortfolioOptimizer -v

# Run fast tests only (skip slow integrations)
pytest tests/ -v -k "not Backtest"
```

The test suite covers:
- **Utils**: mathematical helpers, weight normalization, drawdown calculations
- **Preprocessing**: data cleaning, return computation, outlier handling
- **Returns**: all estimators (historical, EMA, CAPM)
- **Covariance**: all estimators, positive definiteness, shrinkage
- **Optimizer**: all 9 objectives, constraint enforcement, frontier computation
- **Risk**: VaR, CVaR, beta, alpha, drawdown, Sharpe/Sortino/Calmar
- **Performance**: monthly tables, attribution, summary statistics
- **Integration**: end-to-end pipeline test

---

## Future Improvements

### Near-Term
- [ ] **Factor Model Integration**: Barra-style factor covariance (PCA + fundamental factors)
- [ ] **GARCH Volatility Forecasting**: Dynamic covariance using GARCH(1,1) or DCC-GARCH
- [ ] **Robust Optimization**: Min-max formulation for parameter uncertainty
- [ ] **Transaction Cost Model**: Market impact (square-root model) beyond linear costs
- [ ] **Portfolio Replication**: ETF or index replication via tracking error minimization

### Advanced
- [ ] **Reinforcement Learning**: Deep RL portfolio agent (PPO/SAC)
- [ ] **Regime-Aware Optimization**: Markov regime switching for covariance estimation
- [ ] **Alternative Data**: Integration with sentiment, ESG, and macro factor APIs
- [ ] **Live Trading**: IBKR API integration for paper/live order execution
- [ ] **Multi-Period Optimization**: Dynamic programming for long-horizon portfolios

### Infrastructure
- [ ] **PostgreSQL Backend**: Replace parquet cache with a proper time-series database
- [ ] **Docker Containerization**: Full Docker + docker-compose setup
- [ ] **FastAPI REST API**: Programmatic access to all optimizer endpoints
- [ ] **CI/CD Pipeline**: GitHub Actions with automated test and lint checks

---

## License

MIT License — free for personal and commercial use.

---

## Author

Built as a production-quality quantitative research platform.  
For questions or contributions, open an issue or pull request.
