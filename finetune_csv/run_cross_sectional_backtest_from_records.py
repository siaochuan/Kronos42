import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

BARS_PER_DAY = {
    '1d': 1,
    '15m': 16,
    '1m': 240,
}


def parse_args():
    p = argparse.ArgumentParser(description='Run cross-sectional backtest from precomputed records CSV.')
    p.add_argument('--records-csv', required=True)
    p.add_argument('--dataset-root', required=True)
    p.add_argument('--freq', required=True, choices=['1d', '15m', '1m'])
    p.add_argument('--eval-start', required=True)
    p.add_argument('--eval-end', required=True)
    p.add_argument('--lookback', type=int, required=True)
    p.add_argument('--pred-len', type=int, required=True)
    p.add_argument('--topk', type=int, default=50)
    p.add_argument('--score-col', default='raw_score')
    p.add_argument('--residualize', action='store_true')
    p.add_argument('--residual-windows', default='5,10,20')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--tag', default='from_records')
    return p.parse_args()


def parse_residual_windows(arg: str) -> list[int]:
    return [int(x.strip()) for x in arg.split(',') if x.strip()]


def residualize_scores(day_df: pd.DataFrame, score_col: str, feature_cols: list[str]) -> pd.Series:
    valid = day_df[[score_col] + feature_cols].dropna()
    result = pd.Series(np.nan, index=day_df.index, dtype=np.float64)
    if len(valid) < max(5, len(feature_cols) + 2):
        result.loc[valid.index] = valid[score_col].values
        return result
    x = valid[feature_cols].to_numpy(dtype=np.float64)
    x = np.column_stack([np.ones(len(valid), dtype=np.float64), x])
    y = valid[score_col].to_numpy(dtype=np.float64)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    result.loc[valid.index] = resid
    return result


def load_eval_df(dataset_root: Path, freq: str, eval_start: pd.Timestamp, eval_end: pd.Timestamp, lookback: int) -> pd.DataFrame:
    bars_per_day = BARS_PER_DAY[freq]
    buffer_days = max(10, int(math.ceil(lookback / bars_per_day)) + 5)
    history_start = (eval_start - pd.Timedelta(days=buffer_days)).date().isoformat()
    end_date = eval_end.date().isoformat()
    frames = []
    for split in ['train', 'test']:
        split_dir = dataset_root / freq / split
        if not split_dir.exists():
            continue
        files = [p for p in sorted(split_dir.glob('*.parquet')) if history_start <= p.stem <= end_date]
        if not files:
            continue
        lazy = pl.scan_parquet([str(p) for p in files])
        schema_names = lazy.collect_schema().names()
        if 'datetime' in schema_names:
            lazy = lazy.rename({'datetime': 'timestamps'})
        elif 'date' in schema_names:
            lazy = lazy.rename({'date': 'timestamps'})
        needed = ['order_book_id', 'timestamps', 'open']
        lazy = lazy.select([c for c in needed if c in lazy.collect_schema().names()])
        frames.append(lazy)
    if not frames:
        raise FileNotFoundError(f'no parquet files found for {freq}')
    df = pl.concat(frames).collect().to_pandas()
    df['timestamps'] = pd.to_datetime(df['timestamps'])
    return df.sort_values(['timestamps', 'order_book_id']).reset_index(drop=True)


def summarize_performance(returns: pd.Series) -> tuple[float, float, float]:
    returns = returns.fillna(0.0)
    equity = (1.0 + returns).cumprod()
    total_return = float(equity.iloc[-1] - 1.0)
    sharpe = 0.0
    if returns.std(ddof=0) > 0:
        sharpe = float((returns.mean() / returns.std(ddof=0)) * np.sqrt(len(returns)))
    drawdown = equity / equity.cummax() - 1.0
    return total_return, sharpe, float(drawdown.min())


def main():
    args = parse_args()
    residual_windows = parse_residual_windows(args.residual_windows)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = pd.read_csv(args.records_csv)
    records['signal_date'] = pd.to_datetime(records['signal_date'])
    eval_start = pd.Timestamp(args.eval_start)
    eval_end = pd.Timestamp(args.eval_end)
    records = records[(records['signal_date'] >= eval_start) & (records['signal_date'] <= eval_end)].copy()
    if args.score_col not in records.columns:
        raise KeyError(f'missing score column: {args.score_col}')

    if args.residualize:
        feature_cols = [f'past_ret_{lag}' for lag in residual_windows]
        records['score'] = (
            records.groupby('signal_date', group_keys=False)
            .apply(lambda g: residualize_scores(g, args.score_col, feature_cols), include_groups=False)
            .reset_index(level=0, drop=True)
        )
    else:
        records['score'] = records[args.score_col]

    raw_df = load_eval_df(Path(args.dataset_root), args.freq, eval_start, eval_end, args.lookback)
    calendar = pd.Index(sorted(raw_df['timestamps'].unique()))
    open_pivot = raw_df.pivot(index='timestamps', columns='order_book_id', values='open').reindex(index=calendar)

    realized_rows = []
    for signal_ts, day_df in records.groupby('signal_date'):
        if signal_ts not in calendar:
            continue
        idx = calendar.get_loc(signal_ts)
        if idx + 2 >= len(calendar):
            continue
        trade_ts = pd.Timestamp(calendar[idx + 1])
        exit_ts = pd.Timestamp(calendar[idx + 2])
        next_open = open_pivot.loc[trade_ts, day_df['symbol']].to_numpy(dtype=np.float64)
        exit_open = open_pivot.loc[exit_ts, day_df['symbol']].to_numpy(dtype=np.float64)
        realized = exit_open / np.maximum(next_open, 1e-6) - 1.0
        day_out = day_df.copy()
        day_out['trade_ts'] = trade_ts
        day_out['exit_ts'] = exit_ts
        day_out['realized_return'] = realized
        realized_rows.append(day_out)

    if not realized_rows:
        raise RuntimeError('No valid realized rows generated from records.')

    eval_df = pd.concat(realized_rows, ignore_index=True)
    eval_df = eval_df[np.isfinite(eval_df['realized_return'])].copy()
    if eval_df.empty:
        raise RuntimeError('No finite realized returns available.')

    bt_records = []
    for signal_ts, day_df in eval_df.groupby('signal_date'):
        ranked = day_df.sort_values('score', ascending=False)
        selected = ranked.head(args.topk)
        portfolio_ret = float(selected['realized_return'].mean())
        benchmark_ret = float(day_df['realized_return'].mean())
        bt_records.append({
            'signal_ts': signal_ts,
            'trade_ts': selected['trade_ts'].iloc[0],
            'exit_ts': selected['exit_ts'].iloc[0],
            'candidate_count': int(len(day_df)),
            'selected_count': int(len(selected)),
            'portfolio_return': portfolio_ret,
            'benchmark_return': benchmark_ret,
            'excess_return': float(portfolio_ret - benchmark_ret),
        })

    bt_df = pd.DataFrame(bt_records).sort_values('signal_ts').reset_index(drop=True)
    portfolio_total, portfolio_sharpe, portfolio_mdd = summarize_performance(bt_df['portfolio_return'])
    benchmark_total, benchmark_sharpe, benchmark_mdd = summarize_performance(bt_df['benchmark_return'])
    excess_total, excess_sharpe, excess_mdd = summarize_performance(bt_df['excess_return'])

    summary = {
        'strategy': 'cross_sectional_topk_from_records',
        'records_csv': args.records_csv,
        'freq': args.freq,
        'lookback': args.lookback,
        'pred_len': args.pred_len,
        'topk': args.topk,
        'score_col': args.score_col,
        'residualize': bool(args.residualize),
        'residual_windows': residual_windows,
        'signal_days': int(len(bt_df)),
        'portfolio_total_return': portfolio_total,
        'benchmark_total_return': benchmark_total,
        'excess_total_return': excess_total,
        'portfolio_sharpe': portfolio_sharpe,
        'benchmark_sharpe': benchmark_sharpe,
        'excess_sharpe': excess_sharpe,
        'portfolio_max_drawdown': portfolio_mdd,
        'benchmark_max_drawdown': benchmark_mdd,
        'excess_max_drawdown': excess_mdd,
    }

    csv_path = output_dir / f'{args.tag}_daily_backtest.csv'
    json_path = output_dir / f'{args.tag}_summary.json'
    bt_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
