import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import sys

sys.path.append('../')
from model import Kronos, KronosPredictor, KronosTokenizer
from normalization_utils import DEFAULT_NORMALIZATION_MODE, load_normalization_mode

FEATURES = ['open', 'high', 'low', 'close', 'volume', 'amount']
PAST_WINDOWS = [5, 10, 20]
BARS_PER_DAY = {
    '1d': 1,
    '15m': 16,
    '1m': 240,
}


def parse_args():
    parser = argparse.ArgumentParser(description='Run cross-sectional holdout backtest using Kronos42 signals.')
    parser.add_argument('--dataset-root', required=True, help='Root of multifreq dataset pack.')
    parser.add_argument('--freq', required=True, choices=['1d', '15m', '1m'], help='Frequency to evaluate.')
    parser.add_argument('--tokenizer-path', required=True, help='Tokenizer checkpoint path.')
    parser.add_argument('--model-path', required=True, help='Predictor checkpoint path.')
    parser.add_argument('--output-dir', required=True, help='Directory for backtest outputs.')
    parser.add_argument('--eval-start', required=True, help='Inclusive signal start date.')
    parser.add_argument('--eval-end', required=True, help='Inclusive signal end date.')
    parser.add_argument('--lookback', type=int, required=True, help='Historical window length.')
    parser.add_argument('--pred-len', type=int, required=True, help='Forecast horizon length.')
    parser.add_argument('--topk', type=int, default=50, help='Number of names to hold each step.')
    parser.add_argument('--score-mode', choices=['mean', 'last', 'slope'], default='mean', help='Score aggregation over predicted close path.')
    parser.add_argument('--residualize', action='store_true', help='Residualize score on past returns before ranking.')
    parser.add_argument('--residual-windows', default='5,10,20', help='Comma-separated past-return windows for residualization.')
    parser.add_argument('--device', default='cuda:0', help='Model device.')
    parser.add_argument('--batch-series', type=int, default=128, help='Number of symbols per predict_batch call.')
    parser.add_argument('--temperature', type=float, default=0.6, help='Sampling temperature.')
    parser.add_argument('--top-p', type=float, default=0.9, help='Top-p sampling threshold.')
    parser.add_argument('--top-k-sampling', type=int, default=0, help='Top-k sampling threshold. 0 disables.')
    parser.add_argument('--sample-count', type=int, default=1, help='Number of samples per forecast.')
    parser.add_argument('--max-context', type=int, default=2048, help='Predictor max context length.')
    parser.add_argument('--normalization-mode', default=None, help='Override normalization mode. Defaults to model metadata or history_zscore.')
    parser.add_argument('--deterministic', action='store_true', help='Use argmax decoding instead of sampling.')
    parser.add_argument('--progress-every', type=int, default=10, help='Print progress every N signal timestamps.')
    return parser.parse_args()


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


def compute_raw_score(pred_df: pd.DataFrame, last_close: float, score_mode: str) -> float:
    scale = max(last_close, 1e-6)
    if score_mode == 'mean':
        return float(pred_df['close'].mean() / scale - 1.0)
    if score_mode == 'last':
        return float(pred_df['close'].iloc[-1] / scale - 1.0)
    return float((pred_df['close'].iloc[-1] - pred_df['close'].iloc[0]) / scale)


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
        if 'total_turnover' in schema_names and 'amount' not in schema_names:
            lazy = lazy.rename({'total_turnover': 'amount'})
        needed = ['order_book_id', 'timestamps'] + FEATURES
        lazy = lazy.select([c for c in needed if c in lazy.collect_schema().names()])
        frames.append(lazy)
    if not frames:
        raise FileNotFoundError(f'no parquet files found for {freq} around {history_start}..{end_date}')

    df = pl.concat(frames).collect().to_pandas()
    df['timestamps'] = pd.to_datetime(df['timestamps'])
    df = df.sort_values(['timestamps', 'order_book_id']).reset_index(drop=True)
    return df


def summarize_performance(returns: pd.Series) -> tuple[float, float, float]:
    returns = returns.fillna(0.0)
    equity = (1.0 + returns).cumprod()
    total_return = float(equity.iloc[-1] - 1.0)
    sharpe = 0.0
    if returns.std(ddof=0) > 0:
        sharpe = float((returns.mean() / returns.std(ddof=0)) * np.sqrt(len(returns)))
    drawdown = equity / equity.cummax() - 1.0
    max_drawdown = float(drawdown.min())
    return total_return, sharpe, max_drawdown


def main():
    args = parse_args()
    residual_windows = parse_residual_windows(args.residual_windows)
    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_start = pd.Timestamp(args.eval_start)
    eval_end = pd.Timestamp(args.eval_end)
    raw_df = load_eval_df(dataset_root, args.freq, eval_start, eval_end, args.lookback)

    calendar = pd.Index(sorted(raw_df['timestamps'].unique()))
    all_symbols = sorted(raw_df['order_book_id'].astype(str).unique())
    symbol_to_idx = {symbol: idx for idx, symbol in enumerate(all_symbols)}

    panels = {}
    for feature in FEATURES:
        pivot = raw_df.pivot(index='timestamps', columns='order_book_id', values=feature)
        pivot = pivot.reindex(index=calendar, columns=all_symbols)
        panels[feature] = pivot.to_numpy(dtype=np.float32)

    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer_path)
    model = Kronos.from_pretrained(args.model_path)
    normalization_mode = args.normalization_mode or load_normalization_mode(args.model_path, DEFAULT_NORMALIZATION_MODE)
    predictor = KronosPredictor(
        model,
        tokenizer,
        device=args.device,
        max_context=args.max_context,
        normalization_mode=normalization_mode,
    )

    records = []
    max_required_lag = max(PAST_WINDOWS + residual_windows)
    processed_steps = 0
    for idx in range(max(args.lookback - 1, max_required_lag), len(calendar) - args.pred_len - 1):
        signal_ts = pd.Timestamp(calendar[idx])
        if signal_ts < eval_start or signal_ts > eval_end:
            continue
        future_ts = calendar[idx + 1: idx + 1 + args.pred_len]
        if len(future_ts) != args.pred_len:
            continue

        trade_ts = pd.Timestamp(calendar[idx + 1])
        exit_ts = pd.Timestamp(calendar[idx + 2])
        window_start = idx - args.lookback + 1
        window_end = idx + args.pred_len + 1

        valid = np.ones(len(all_symbols), dtype=bool)
        for feature in FEATURES:
            feature_slice = panels[feature][window_start:window_end, :]
            valid &= np.isfinite(feature_slice).all(axis=0)
        for lag in residual_windows:
            valid &= np.isfinite(panels['close'][idx - lag, :])
            valid &= np.isfinite(panels['close'][idx, :])
        valid_indices = np.flatnonzero(valid)
        if valid_indices.size == 0:
            continue

        x_timestamps = pd.Series(calendar[window_start: idx + 1])
        y_timestamps = pd.Series(future_ts)
        score_rows = []
        for start in range(0, len(valid_indices), args.batch_series):
            chunk = valid_indices[start:start + args.batch_series]
            df_list = []
            xts_list = []
            yts_list = []
            symbols_chunk = []
            for sym_idx in chunk:
                hist_df = pd.DataFrame(
                    {feature: panels[feature][window_start: idx + 1, sym_idx] for feature in FEATURES},
                    index=x_timestamps,
                )
                df_list.append(hist_df)
                xts_list.append(x_timestamps)
                yts_list.append(y_timestamps)
                symbols_chunk.append(all_symbols[sym_idx])

            pred_dfs = predictor.predict_batch(
                df_list=df_list,
                x_timestamp_list=xts_list,
                y_timestamp_list=yts_list,
                pred_len=args.pred_len,
                T=args.temperature,
                top_k=args.top_k_sampling,
                top_p=args.top_p,
                sample_count=args.sample_count,
                verbose=False,
                sample_logits=not args.deterministic,
            )
            for sym_idx, symbol, pred_df in zip(chunk, symbols_chunk, pred_dfs):
                last_close = float(panels['close'][idx, sym_idx])
                raw_score = compute_raw_score(pred_df, last_close, args.score_mode)
                row = {'symbol': symbol, 'raw_score': raw_score}
                for lag in residual_windows:
                    past_close = float(panels['close'][idx - lag, sym_idx])
                    row[f'past_ret_{lag}'] = float(last_close / max(past_close, 1e-6) - 1.0)
                score_rows.append(row)

        if not score_rows:
            continue

        score_df = pd.DataFrame(score_rows)
        score_col = 'raw_score'
        if args.residualize:
            feature_cols = [f'past_ret_{lag}' for lag in residual_windows]
            score_df['score'] = residualize_scores(score_df, 'raw_score', feature_cols)
            score_col = 'score'
        else:
            score_df['score'] = score_df['raw_score']

        score_df = score_df.sort_values('score', ascending=False).reset_index(drop=True)
        selected = score_df.head(args.topk)['symbol'].tolist()
        selected_indices = [symbol_to_idx[s] for s in selected]
        benchmark_indices = np.asarray(valid_indices, dtype=np.int64)

        next_open_sel = panels['open'][idx + 1, selected_indices]
        exit_open_sel = panels['open'][idx + 2, selected_indices]
        realized_sel = exit_open_sel / np.maximum(next_open_sel, 1e-6) - 1.0
        realized_sel = realized_sel[np.isfinite(realized_sel)]
        if realized_sel.size == 0:
            continue

        next_open_bench = panels['open'][idx + 1, benchmark_indices]
        exit_open_bench = panels['open'][idx + 2, benchmark_indices]
        realized_bench = exit_open_bench / np.maximum(next_open_bench, 1e-6) - 1.0
        realized_bench = realized_bench[np.isfinite(realized_bench)]
        if realized_bench.size == 0:
            continue

        portfolio_ret = float(np.mean(realized_sel))
        benchmark_ret = float(np.mean(realized_bench))
        excess_ret = float(portfolio_ret - benchmark_ret)

        records.append(
            {
                'signal_ts': signal_ts,
                'trade_ts': trade_ts,
                'exit_ts': exit_ts,
                'candidate_count': int(len(valid_indices)),
                'selected_count': int(len(realized_sel)),
                'portfolio_return': portfolio_ret,
                'benchmark_return': benchmark_ret,
                'excess_return': excess_ret,
                'score_mode': args.score_mode,
                'residualize': bool(args.residualize),
                'residual_windows': ','.join(str(x) for x in residual_windows),
            }
        )
        processed_steps += 1
        if args.progress_every > 0 and processed_steps % args.progress_every == 0:
            print(
                f'[backtest] freq={args.freq} score_mode={args.score_mode} residualize={bool(args.residualize)} '
                f'processed_steps={processed_steps} last_signal_ts={signal_ts}',
                flush=True,
            )

    if not records:
        raise RuntimeError('No valid backtest records were generated. Check date range and input data coverage.')

    result_df = pd.DataFrame(records).sort_values('signal_ts').reset_index(drop=True)
    result_df['cum_portfolio'] = (1.0 + result_df['portfolio_return']).cumprod() - 1.0
    result_df['cum_benchmark'] = (1.0 + result_df['benchmark_return']).cumprod() - 1.0
    result_df['cum_excess'] = (1.0 + result_df['excess_return']).cumprod() - 1.0

    portfolio_total, portfolio_sharpe, portfolio_mdd = summarize_performance(result_df['portfolio_return'])
    benchmark_total, benchmark_sharpe, benchmark_mdd = summarize_performance(result_df['benchmark_return'])
    excess_total, excess_sharpe, excess_mdd = summarize_performance(result_df['excess_return'])

    summary = {
        'strategy': 'cross_sectional_topk',
        'freq': args.freq,
        'lookback': args.lookback,
        'pred_len': args.pred_len,
        'topk': args.topk,
        'score_mode': args.score_mode,
        'residualize': bool(args.residualize),
        'residual_windows': residual_windows,
        'temperature': args.temperature,
        'top_p': args.top_p,
        'sample_count': args.sample_count,
        'deterministic': bool(args.deterministic),
        'eval_start': str(eval_start),
        'eval_end': str(eval_end),
        'signal_steps': int(len(result_df)),
        'portfolio_total_return': portfolio_total,
        'benchmark_total_return': benchmark_total,
        'excess_total_return': excess_total,
        'portfolio_sharpe': portfolio_sharpe,
        'benchmark_sharpe': benchmark_sharpe,
        'excess_sharpe': excess_sharpe,
        'portfolio_max_drawdown': portfolio_mdd,
        'benchmark_max_drawdown': benchmark_mdd,
        'excess_max_drawdown': excess_mdd,
        'mean_excess_return': float(result_df['excess_return'].mean()),
    }

    suffix = f"cross_sectional_{args.freq}_lb{args.lookback}_pd{args.pred_len}_{args.score_mode}"
    if args.residualize:
        suffix += '_resid'
    csv_path = output_dir / f'{suffix}.csv'
    json_path = output_dir / f'{suffix}_summary.json'
    result_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'Saved detailed records to {csv_path}')
    print(f'Saved summary to {json_path}')


if __name__ == '__main__':
    main()
