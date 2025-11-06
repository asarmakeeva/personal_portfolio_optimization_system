"""
Personal Portfolio Optimization & Risk Management System

A comprehensive portfolio optimization system implementing modern financial engineering techniques.
"""

__version__ = "1.0.0"
__author__ = "Portfolio Optimizer Team"

from portfolio_optimizer.core.portfolio import Portfolio
from portfolio_optimizer.core.asset import Asset
from portfolio_optimizer.optimization.optimizer import Optimizer
from portfolio_optimizer.risk.analyzer import RiskAnalyzer
from portfolio_optimizer.data.fetcher import DataFetcher

__all__ = [
    "Portfolio",
    "Asset",
    "Optimizer",
    "RiskAnalyzer",
    "DataFetcher",
]
