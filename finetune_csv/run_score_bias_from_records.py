import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAST_WINDOWS = [5, 10, 20]


def parse_args():
    p = argparse.ArgumentParser(description='Postprocess score bias diagnostics from precomputed records CSV.')
    p.add_argument('--records-csv', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--score-col', default='raw_score')
    p.add_argument('--residualize', action='store_true')
    p.add_argument('--residual-windows', default='5,10,20')
    p.add_argument('--quantiles', type=int, default=5)
    return p.parse_args()


def parse_residual_windows(arg: str) -> list[int]:
    return [int(x.strip()) for x in arg.split(',') if x.strip()]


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


def main():
    args = parse_args()
    residual_windows = parse_residual_windows(args.residual_windows)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    diag_df = pd.read_csv(args.records_csv)
    diag_df['signal_date'] = pd.to_datetime(diag_df['signal_date'])

    if args.score_col not in diag_df.columns:
        raise KeyError(f'missing score column: {args.score_col}')

    score_col = args.score_col
    if args.residualize:
        feature_cols = [f'past_ret_{lag}' for lag in residual_windows]
        diag_df['score'] = (
            diag_df.groupby('signal_date', group_keys=False)
            .apply(lambda g: residualize_scores(g, args.score_col, feature_cols), include_groups=False)
            .reset_index(level=0, drop=True)
        )
        score_col = 'score'
    else:
        diag_df['score'] = diag_df[args.score_col]
        score_col = 'score'

    agg_rows = []
    summary = {
        'strategy': 'score_bias_from_records',
        'records_csv': args.records_csv,
        'score_col': args.score_col,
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
        }

    detail_csv = output_dir / 'score_bias_records.csv'
    bucket_csv = output_dir / 'score_bias_bucket_summary.csv'
    summary_json = output_dir / 'score_bias_summary.json'
    diag_df.to_csv(detail_csv, index=False)
    pd.DataFrame(agg_rows).to_csv(bucket_csv, index=False)
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
