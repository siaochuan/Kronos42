import argparse
import json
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


def parse_args():
    parser = argparse.ArgumentParser(description='Diagnose whether Kronos scores are negatively biased against recent winners.')
    parser.add_argument('--dataset-root', required=True, help='Root of multifreq dataset pack.')
    parser.add_argument('--tokenizer-path', required=True, help='Tokenizer checkpoint path.')
    parser.add_argument('--model-path', required=True, help='Predictor checkpoint path.')
    parser.add_argument('--output-dir', required=True, help='Directory for diagnostic outputs.')
    parser.add_argument('--eval-start', required=True, help='Inclusive signal start date.')
    parser.add_argument('--eval-end', required=True, help='Inclusive signal end date.')
    parser.add_argument('--lookback', type=int, required=True, help='Historical window length.')
    parser.add_argument('--pred-len', type=int, required=True, help='Forecast horizon length.')
    parser.add_argument('--score-mode', choices=['mean', 'last', 'slope'], default='mean', help='Score aggregation over predicted close path.')
    parser.add_argument('--residualize', action='store_true', help='Residualize score on past returns before diagnostics.')
    parser.add_argument('--residual-windows', default='5,10,20', help='Comma-separated past-return windows for residualization.')
    parser.add_argument('--device', default='cuda:0', help='Model device.')
    parser.add_argument('--batch-series', type=int, default=128, help='Number of symbols per predict_batch call.')
    parser.add_argument('--quantiles', type=int, default=5, help='Number of cross-sectional buckets per day.')
    parser.add_argument('--max-context', type=int, default=512, help='Predictor max context length.')
    parser.add_argument('--normalization-mode', default=None, help='Override normalization mode. Defaults to model metadata or history_zscore.')
    parser.add_argument('--progress-every', type=int, default=10, help='Print progress every N signal dates.')
    return parser.parse_args()


def parse_residual_windows(arg: str) -> list[int]:
    return [int(x.strip()) for x in arg.split(',') if x.strip()]


def load_daily_panels(dataset_root: Path) -> tuple[pd.Index, list[str], dict[str, np.ndarray]]:
    parquet_globs = [
        str(dataset_root / '1d' / 'train' / '*.parquet'),
        str(dataset_root / '1d' / 'test' / '*.parquet'),
    ]
    lazy = pl.scan_parquet(parquet_globs)
    schema_names = lazy.collect_schema().names()
    time_col = 'datetime' if 'datetime' in schema_names else 'date'
    lazy = (
        lazy
        .select(['order_book_id', time_col, 'open', 'high', 'low', 'close', 'volume', 'total_turnover'])
        .rename({time_col: 'timestamps', 'total_turnover': 'amount'})
        .sort(['timestamps', 'order_book_id'])
    )
    df = lazy.collect().to_pandas()
    df['timestamps'] = pd.to_datetime(df['timestamps'])
    calendar = pd.Index(sorted(df['timestamps'].unique()))
    all_symbols = sorted(df['order_book_id'].astype(str).unique())
    panels = {}
    for feature in FEATURES:
        pivot = df.pivot(index='timestamps', columns='order_book_id', values=feature)
        pivot = pivot.reindex(index=calendar, columns=all_symbols)
        panels[feature] = pivot.to_numpy(dtype=np.float32)
    return calendar, all_symbols, panels


def assign_bucket(series: pd.Series, quantiles: int) -> pd.Series:
    ranks = series.rank(method='first', pct=True)
    buckets = np.ceil(ranks * quantiles).clip(1, quantiles).astype(int)
    return buckets.astype(int)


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


def main():
    args = parse_args()
    residual_windows = parse_residual_windows(args.residual_windows)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_start = pd.Timestamp(args.eval_start)
    eval_end = pd.Timestamp(args.eval_end)

    calendar, all_symbols, panels = load_daily_panels(Path(args.dataset_root))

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
    processed_days = 0
    for idx in range(max(args.lookback - 1, max_required_lag), len(calendar) - args.pred_len):
        signal_date = pd.Timestamp(calendar[idx])
        if signal_date < eval_start or signal_date > eval_end:
            continue

        future_dates = calendar[idx + 1: idx + 1 + args.pred_len]
        if len(future_dates) != args.pred_len:
            continue
        window_start = idx - args.lookback + 1
        window_end = idx + args.pred_len + 1

        valid = np.ones(len(all_symbols), dtype=bool)
        for feature in FEATURES:
            feature_slice = panels[feature][window_start:window_end, :]
            valid &= np.isfinite(feature_slice).all(axis=0)
        for lag in set(PAST_WINDOWS + residual_windows):
            valid &= np.isfinite(panels['close'][idx - lag, :])
            valid &= np.isfinite(panels['close'][idx, :])
        valid_indices = np.flatnonzero(valid)
        if valid_indices.size == 0:
            continue

        x_timestamps = pd.Series(calendar[window_start: idx + 1])
        y_timestamps = pd.Series(future_dates)
        scores = []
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
                T=1.0,
                top_k=0,
                top_p=1.0,
                sample_count=1,
                verbose=False,
                sample_logits=False,
            )
            for sym_idx, symbol, pred_df in zip(chunk, symbols_chunk, pred_dfs):
                last_close = float(panels['close'][idx, sym_idx])
                raw_score = compute_raw_score(pred_df, last_close, args.score_mode)
                row = {
                    'signal_date': signal_date,
                    'symbol': symbol,
                    'raw_score': raw_score,
                }
                for lag in sorted(set(PAST_WINDOWS + residual_windows)):
                    past_close = float(panels['close'][idx - lag, sym_idx])
                    row[f'past_ret_{lag}'] = float(last_close / max(past_close, 1e-6) - 1.0)
                scores.append(row)

        if scores:
            records.extend(scores)
            processed_days += 1
            if args.progress_every > 0 and processed_days % args.progress_every == 0:
                print(
                    f'[diagnostic] score_mode={args.score_mode} residualize={bool(args.residualize)} '
                    f'processed_days={processed_days} records={len(records)} last_signal_date={signal_date.date()}',
                    flush=True,
                )

    if not records:
        raise RuntimeError('No diagnostic records generated. Check evaluation window or coverage.')

    diag_df = pd.DataFrame(records).sort_values(['signal_date', 'symbol']).reset_index(drop=True)
    score_col = 'raw_score'
    if args.residualize:
        feature_cols = [f'past_ret_{lag}' for lag in residual_windows]
        diag_df['score'] = (
            diag_df.groupby('signal_date', group_keys=False)
            .apply(lambda g: residualize_scores(g, 'raw_score', feature_cols), include_groups=False)
            .reset_index(level=0, drop=True)
        )
        score_col = 'score'
    else:
        diag_df['score'] = diag_df['raw_score']

    agg_rows = []
    summary = {
        'strategy': 'score_bias_diagnostic',
        'eval_start': str(eval_start),
        'eval_end': str(eval_end),
        'lookback': args.lookback,
        'pred_len': args.pred_len,
        'score_mode': args.score_mode,
        'residualize': bool(args.residualize),
        'residual_windows': residual_windows,
        'quantiles': args.quantiles,
        'signal_days': int(diag_df['signal_date'].nunique()),
        'sample_count': int(len(diag_df)),
        'horizons': {},
    }

    for lag in PAST_WINDOWS:
        ret_col = f'past_ret_{lag}'
        bucket_col = f'bucket_{lag}'
        diag_df[bucket_col] = (
            diag_df.groupby('signal_date', group_keys=False)[ret_col]
            .apply(lambda s: assign_bucket(s, args.quantiles))
        )

        grouped = (
            diag_df.groupby(bucket_col)
            .agg(
                samples=(score_col, 'size'),
                positive_score_rate=(score_col, lambda s: float((s > 0).mean())),
                negative_score_rate=(score_col, lambda s: float((s < 0).mean())),
                mean_score=(score_col, 'mean'),
                median_score=(score_col, 'median'),
                mean_past_return=(ret_col, 'mean'),
            )
            .reset_index()
            .rename(columns={bucket_col: 'bucket'})
        )
        agg_rows.extend([
            {
                'horizon': lag,
                'bucket': int(row['bucket']),
                'samples': int(row['samples']),
                'positive_score_rate': float(row['positive_score_rate']),
                'negative_score_rate': float(row['negative_score_rate']),
                'mean_score': float(row['mean_score']),
                'median_score': float(row['median_score']),
                'mean_past_return': float(row['mean_past_return']),
            }
            for _, row in grouped.iterrows()
        ])

        corr_rows = []
        for _, day_df in diag_df.groupby('signal_date'):
            if len(day_df) < 5:
                continue
            pearson = day_df[ret_col].corr(day_df[score_col], method='pearson')
            spearman = day_df[ret_col].corr(day_df[score_col], method='spearman')
            if pd.notna(pearson) and pd.notna(spearman):
                corr_rows.append((float(pearson), float(spearman)))
        top_bucket = grouped[grouped['bucket'] == args.quantiles].iloc[0]
        bottom_bucket = grouped[grouped['bucket'] == 1].iloc[0]
        summary['horizons'][str(lag)] = {
            'avg_daily_pearson': float(np.mean([x[0] for x in corr_rows])) if corr_rows else 0.0,
            'avg_daily_spearman': float(np.mean([x[1] for x in corr_rows])) if corr_rows else 0.0,
            'top_bucket_positive_score_rate': float(top_bucket['positive_score_rate']),
            'top_bucket_negative_score_rate': float(top_bucket['negative_score_rate']),
            'top_bucket_mean_score': float(top_bucket['mean_score']),
            'bottom_bucket_positive_score_rate': float(bottom_bucket['positive_score_rate']),
            'bottom_bucket_negative_score_rate': float(bottom_bucket['negative_score_rate']),
            'bottom_bucket_mean_score': float(bottom_bucket['mean_score']),
            'top_minus_bottom_mean_score': float(top_bucket['mean_score'] - bottom_bucket['mean_score']),
        }

    detail_csv = output_dir / 'score_bias_records.csv'
    bucket_csv = output_dir / 'score_bias_bucket_summary.csv'
    summary_json = output_dir / 'score_bias_summary.json'
    diag_df.to_csv(detail_csv, index=False)
    pd.DataFrame(agg_rows).to_csv(bucket_csv, index=False)
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'Saved detailed records to {detail_csv}')
    print(f'Saved bucket summary to {bucket_csv}')
    print(f'Saved summary to {summary_json}')


if __name__ == '__main__':
    main()
