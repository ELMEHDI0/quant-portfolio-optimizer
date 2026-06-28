"""
Portfolio Optimizer — Quantitative Research Platform
=====================================================
A production-grade portfolio optimization system built for
quantitative researchers and financial engineers.
"""

from .data_loader import DataLoader
from .preprocessing import DataPreprocessor
from .returns import ReturnsEstimator
from .covariance import CovarianceEstimator
from .constraints import ConstraintConfig, PortfolioConstraints
from .optimizer import PortfolioOptimizer, OptimizationResult
from .backtester import Backtester, BacktestConfig, BacktestResult
from .risk import RiskAnalyzer, RiskReport
from .performance import PerformanceAnalyzer
from .utils import load_config, setup_logger

__version__ = "1.0.0"
__author__ = "Quantitative Research Platform"

__all__ = [
    "DataLoader",
    "DataPreprocessor",
    "ReturnsEstimator",
    "CovarianceEstimator",
    "ConstraintConfig",
    "PortfolioConstraints",
    "PortfolioOptimizer",
    "OptimizationResult",
    "Backtester",
    "BacktestConfig",
    "BacktestResult",
    "RiskAnalyzer",
    "RiskReport",
    "PerformanceAnalyzer",
    "load_config",
    "setup_logger",
]
