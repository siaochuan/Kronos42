import argparse
import json
import subprocess
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description='Run ordered no-retrain score-bias experiment suite.')
    p.add_argument('--dataset-root', required=True)
    p.add_argument('--tokenizer-path', required=True)
    p.add_argument('--model-path', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--eval-start', required=True)
    p.add_argument('--eval-end', required=True)
    p.add_argument('--lookback', type=int, required=True)
    p.add_argument('--pred-len', type=int, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-series', type=int, default=128)
    p.add_argument('--topk', type=int, default=50)
    p.add_argument('--max-context', type=int, default=512)
    return p.parse_args()


def run_cmd(cmd, cwd: Path):
    print('RUN', ' '.join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def load_json(path: Path):
    return json.loads(path.read_text())


def pearson_abs_sum(summary: dict) -> float:
    horizons = summary['horizons']
    return sum(abs(float(horizons[str(k)]['avg_daily_pearson'])) for k in [5, 10, 20])


def main():
    args = parse_args()
    cwd = Path(__file__).resolve().parent
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    raw_variants = []
    for score_mode in ['mean', 'last', 'slope']:
        tag = f'raw_{score_mode}'
        diag_dir = out_root / tag / 'diagnostic'
        bt_dir = out_root / tag / 'backtest'
        run_cmd([
            'python3', 'run_score_bias_diagnostic.py',
            '--dataset-root', args.dataset_root,
            '--tokenizer-path', args.tokenizer_path,
            '--model-path', args.model_path,
            '--output-dir', str(diag_dir),
            '--eval-start', args.eval_start,
            '--eval-end', args.eval_end,
            '--lookback', str(args.lookback),
            '--pred-len', str(args.pred_len),
            '--score-mode', score_mode,
            '--device', args.device,
            '--batch-series', str(args.batch_series),
            '--max-context', str(args.max_context),
        ], cwd)
        run_cmd([
            'python3', 'run_cross_sectional_holdout_backtest.py',
            '--dataset-root', args.dataset_root,
            '--freq', '1d',
            '--tokenizer-path', args.tokenizer_path,
            '--model-path', args.model_path,
            '--output-dir', str(bt_dir),
            '--eval-start', args.eval_start,
            '--eval-end', args.eval_end,
            '--lookback', str(args.lookback),
            '--pred-len', str(args.pred_len),
            '--topk', str(args.topk),
            '--score-mode', score_mode,
            '--device', args.device,
            '--batch-series', str(args.batch_series),
            '--max-context', str(args.max_context),
            '--deterministic',
            '--temperature', '1.0',
            '--top-p', '1.0',
            '--sample-count', '1',
        ], cwd)
        diag_summary = load_json(diag_dir / 'score_bias_summary.json')
        bt_summary = load_json(bt_dir / f'cross_sectional_1d_lb{args.lookback}_pd{args.pred_len}_{score_mode}_summary.json')
        raw_variants.append({
            'name': tag,
            'score_mode': score_mode,
            'diagnostic': diag_summary,
            'backtest': bt_summary,
            'pearson_abs_sum': pearson_abs_sum(diag_summary),
            'excess_sharpe': float(bt_summary['excess_sharpe']),
        })

    raw_variants.sort(key=lambda x: (x['pearson_abs_sum'], -x['excess_sharpe']))
    best_raw = raw_variants[0]

    resid_tag = f"resid_{best_raw['score_mode']}"
    diag_dir = out_root / resid_tag / 'diagnostic'
    bt_dir = out_root / resid_tag / 'backtest'
    run_cmd([
        'python3', 'run_score_bias_diagnostic.py',
        '--dataset-root', args.dataset_root,
        '--tokenizer-path', args.tokenizer_path,
        '--model-path', args.model_path,
        '--output-dir', str(diag_dir),
        '--eval-start', args.eval_start,
        '--eval-end', args.eval_end,
        '--lookback', str(args.lookback),
        '--pred-len', str(args.pred_len),
        '--score-mode', best_raw['score_mode'],
        '--residualize',
        '--residual-windows', '5,10,20',
        '--device', args.device,
        '--batch-series', str(args.batch_series),
        '--max-context', str(args.max_context),
    ], cwd)
    run_cmd([
        'python3', 'run_cross_sectional_holdout_backtest.py',
        '--dataset-root', args.dataset_root,
        '--freq', '1d',
        '--tokenizer-path', args.tokenizer_path,
        '--model-path', args.model_path,
        '--output-dir', str(bt_dir),
        '--eval-start', args.eval_start,
        '--eval-end', args.eval_end,
        '--lookback', str(args.lookback),
        '--pred-len', str(args.pred_len),
        '--topk', str(args.topk),
        '--score-mode', best_raw['score_mode'],
        '--residualize',
        '--residual-windows', '5,10,20',
        '--device', args.device,
        '--batch-series', str(args.batch_series),
        '--max-context', str(args.max_context),
        '--deterministic',
        '--temperature', '1.0',
        '--top-p', '1.0',
        '--sample-count', '1',
    ], cwd)
    resid_diag = load_json(diag_dir / 'score_bias_summary.json')
    resid_bt = load_json(bt_dir / f'cross_sectional_1d_lb{args.lookback}_pd{args.pred_len}_{best_raw["score_mode"]}_resid_summary.json')

    suite_summary = {
        'eval_start': args.eval_start,
        'eval_end': args.eval_end,
        'lookback': args.lookback,
        'pred_len': args.pred_len,
        'raw_variants': raw_variants,
        'best_raw_for_residualization': best_raw['score_mode'],
        'residualized': {
            'score_mode': best_raw['score_mode'],
            'diagnostic': resid_diag,
            'backtest': resid_bt,
            'pearson_abs_sum': pearson_abs_sum(resid_diag),
            'excess_sharpe': float(resid_bt['excess_sharpe']),
        },
    }
    (out_root / 'suite_summary.json').write_text(json.dumps(suite_summary, ensure_ascii=False, indent=2))
    print(json.dumps(suite_summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
