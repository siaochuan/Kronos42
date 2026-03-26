#!/usr/bin/env python3
"""Shared backtesting utilities for Kronos42."""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Cost presets (one-way, in basis points)
# ---------------------------------------------------------------------------
COST_PRESETS = {
    'futures_if': 0.23,   # IF futures: ~0.23bp open + 0.23bp close
    'etf':        5.0,    # ETF: ~5bp one-way
    'stock_a':   15.0,    # A-share: commission 3bp + stamp tax 5bp + slippage 7bp
}


def resolve_cost_bps(cost_bps: float | None, cost_preset: str | None) -> float:
    if cost_bps is not None:
        return cost_bps
    if cost_preset and cost_preset in COST_PRESETS:
        return COST_PRESETS[cost_preset]
    return 5.0


def compute_net_return(
    gross_ret: float,
    position: float,
    prev_position: float,
    cost_bps: float = 5.0,
) -> float:
    """Deduct transaction cost from gross return based on position change."""
    turnover = abs(position - prev_position)
    cost = turnover * cost_bps / 10000.0
    return gross_ret - cost


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------
def sharpe_ratio(returns: pd.Series, annual_factor: int = 252) -> float:
    if returns.empty or returns.std(ddof=0) == 0:
        return float('nan')
    return float(np.sqrt(annual_factor) * returns.mean() / returns.std(ddof=0))


def annualized_return(returns: pd.Series, annual_factor: int = 252) -> float:
    if returns.empty:
        return float('nan')
    curve = (1.0 + returns).prod()
    years = max(len(returns) / annual_factor, 1e-9)
    return float(curve ** (1.0 / years) - 1.0)


def max_drawdown(returns: pd.Series) -> float:
    if returns.empty:
        return float('nan')
    curve = (1.0 + returns).cumprod()
    dd = curve / curve.cummax() - 1.0
    return float(dd.min())


def calmar_ratio(returns: pd.Series, annual_factor: int = 252) -> float:
    ann = annualized_return(returns, annual_factor)
    mdd = max_drawdown(returns)
    if mdd == 0 or np.isnan(mdd):
        return float('nan')
    return float(ann / abs(mdd))


def trade_level_metrics(returns: pd.Series) -> dict:
    """Compute win rate, avg win/loss, profit factor, etc."""
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    n = len(returns)
    if n == 0:
        return {
            'win_rate': float('nan'),
            'avg_win': float('nan'),
            'avg_loss': float('nan'),
            'avg_abs_return': float('nan'),
            'profit_factor': float('nan'),
        }
    return {
        'win_rate': float(len(wins) / n),
        'avg_win': float(wins.mean()) if len(wins) > 0 else 0.0,
        'avg_loss': float(losses.mean()) if len(losses) > 0 else 0.0,
        'avg_abs_return': float(returns.abs().mean()),
        'profit_factor': float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and losses.sum() != 0 else float('inf'),
    }


def position_metrics(positions: np.ndarray) -> dict:
    """Compute position-level statistics."""
    positions = np.asarray(positions, dtype=float)
    if len(positions) == 0:
        return {}
    turnover = np.abs(np.diff(positions))
    return {
        'avg_abs_position': float(np.abs(positions).mean()),
        'avg_position': float(positions.mean()),
        'daily_turnover': float(turnover.mean()) if len(turnover) > 0 else 0.0,
        'flat_ratio': float((np.abs(positions) < 0.05).mean()),
    }


def auto_position_scale(signals: list[float], target_avg_position: float = 0.5) -> float:
    """Auto-compute scale so that average absolute position ≈ target."""
    arr = np.abs(np.array(signals))
    if arr.mean() < 1e-8:
        return 1.0
    return target_avg_position / arr.mean()


def full_summary(
    result_df: pd.DataFrame,
    positions: np.ndarray,
    cost_bps: float,
    position_scale: float,
    train_ratio: float = 0.5,
    annual_factor: int = 252,
) -> dict:
    """Generate comprehensive summary with train/test split."""
    n = len(result_df)
    split_idx = int(n * train_ratio)

    def _segment_summary(df_seg, pos_seg, prefix: str) -> dict:
        gross_ret = df_seg['gross_return']
        net_ret = df_seg['net_return']
        bench_ret = df_seg['benchmark_return']
        tl = trade_level_metrics(net_ret)
        pm = position_metrics(pos_seg)
        baseline_daily = tl['avg_abs_return'] * 0.6
        actual_daily = float(net_ret.mean())
        return {
            f'{prefix}signal_days': len(df_seg),
            f'{prefix}win_rate': tl['win_rate'],
            f'{prefix}avg_win': tl['avg_win'],
            f'{prefix}avg_loss': tl['avg_loss'],
            f'{prefix}avg_abs_return': tl['avg_abs_return'],
            f'{prefix}profit_factor': tl['profit_factor'],
            f'{prefix}baseline_daily_return': baseline_daily,
            f'{prefix}actual_daily_return': actual_daily,
            f'{prefix}actual_vs_baseline_ratio': actual_daily / baseline_daily if baseline_daily > 1e-10 else float('nan'),
            f'{prefix}gross_sharpe': sharpe_ratio(gross_ret, annual_factor),
            f'{prefix}net_sharpe': sharpe_ratio(net_ret, annual_factor),
            f'{prefix}benchmark_sharpe': sharpe_ratio(bench_ret, annual_factor),
            f'{prefix}net_total_return': float((1 + net_ret).prod() - 1),
            f'{prefix}gross_total_return': float((1 + gross_ret).prod() - 1),
            f'{prefix}benchmark_total_return': float((1 + bench_ret).prod() - 1),
            f'{prefix}net_annualized_return': annualized_return(net_ret, annual_factor),
            f'{prefix}net_max_drawdown': max_drawdown(net_ret),
            f'{prefix}calmar_ratio': calmar_ratio(net_ret, annual_factor),
            **{f'{prefix}{k}': v for k, v in pm.items()},
        }

    summary = {
        'strategy': 'hs300_directional_continuous',
        'cost_bps': cost_bps,
        'position_scale_used': position_scale,
        'train_ratio': train_ratio,
    }
    summary.update(_segment_summary(result_df, positions, ''))
    if split_idx > 0 and split_idx < n:
        summary.update(_segment_summary(result_df.iloc[:split_idx], positions[:split_idx], 'train_'))
        summary.update(_segment_summary(result_df.iloc[split_idx:], positions[split_idx:], 'test_'))
    return summary
