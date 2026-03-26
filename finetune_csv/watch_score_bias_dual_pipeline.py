import argparse
import json
import subprocess
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description='Watch raw score-bias jobs and postprocess from records.')
    p.add_argument('--out-root', required=True)
    p.add_argument('--dataset-root', required=True)
    p.add_argument('--freq', default='1d')
    p.add_argument('--eval-start', required=True)
    p.add_argument('--eval-end', required=True)
    p.add_argument('--lookback', type=int, required=True)
    p.add_argument('--pred-len', type=int, required=True)
    p.add_argument('--topk', type=int, default=50)
    p.add_argument('--poll-seconds', type=int, default=60)
    return p.parse_args()


def run_cmd(cmd, cwd: Path):
    print('RUN', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def load_json(path: Path):
    return json.loads(path.read_text())


def pearson_abs_sum(summary: dict) -> float:
    horizons = summary['horizons']
    return sum(abs(float(horizons[str(k)]['avg_daily_pearson'])) for k in [5, 10, 20])


def maybe_kill_backtest(raw_dir: Path):
    pattern = str(raw_dir / 'backtest')
    subprocess.run(['pkill', '-f', pattern], check=False)


def main():
    args = parse_args()
    cwd = Path(__file__).resolve().parent
    out_root = Path(args.out_root)
    raw_modes = ['mean', 'last']
    raw_done = set()
    resid_done = False

    while True:
        for mode in raw_modes:
            raw_dir = out_root / f'raw_{mode}'
            diag_summary_path = raw_dir / 'diagnostic' / 'score_bias_summary.json'
            records_csv = raw_dir / 'diagnostic' / 'score_bias_records.csv'
            bt_dir = raw_dir / 'backtest_from_records'
            bt_summary_path = bt_dir / f'raw_{mode}_summary.json'
            if diag_summary_path.exists() and records_csv.exists() and mode not in raw_done:
                maybe_kill_backtest(raw_dir)
                bt_dir.mkdir(parents=True, exist_ok=True)
                run_cmd([
                    'python3', 'run_cross_sectional_backtest_from_records.py',
                    '--records-csv', str(records_csv),
                    '--dataset-root', args.dataset_root,
                    '--freq', args.freq,
                    '--eval-start', args.eval_start,
                    '--eval-end', args.eval_end,
                    '--lookback', str(args.lookback),
                    '--pred-len', str(args.pred_len),
                    '--topk', str(args.topk),
                    '--score-col', 'raw_score',
                    '--output-dir', str(bt_dir),
                    '--tag', f'raw_{mode}',
                ], cwd)
                raw_done.add(mode)

        if len(raw_done) == len(raw_modes) and not resid_done:
            raw_variants = []
            for mode in raw_modes:
                raw_dir = out_root / f'raw_{mode}'
                diag_summary = load_json(raw_dir / 'diagnostic' / 'score_bias_summary.json')
                bt_summary = load_json(raw_dir / 'backtest_from_records' / f'raw_{mode}_summary.json')
                raw_variants.append({
                    'score_mode': mode,
                    'diagnostic': diag_summary,
                    'backtest': bt_summary,
                    'pearson_abs_sum': pearson_abs_sum(diag_summary),
                    'excess_sharpe': float(bt_summary['excess_sharpe']),
                })
            raw_variants.sort(key=lambda x: (x['pearson_abs_sum'], -x['excess_sharpe']))
            best_raw = raw_variants[0]
            resid_tag = f"resid_{best_raw['score_mode']}"
            raw_dir = out_root / f"raw_{best_raw['score_mode']}"
            records_csv = raw_dir / 'diagnostic' / 'score_bias_records.csv'
            resid_diag_dir = out_root / resid_tag / 'diagnostic'
            resid_bt_dir = out_root / resid_tag / 'backtest_from_records'
            run_cmd([
                'python3', 'run_score_bias_from_records.py',
                '--records-csv', str(records_csv),
                '--output-dir', str(resid_diag_dir),
                '--score-col', 'raw_score',
                '--residualize',
                '--residual-windows', '5,10,20',
            ], cwd)
            run_cmd([
                'python3', 'run_cross_sectional_backtest_from_records.py',
                '--records-csv', str(records_csv),
                '--dataset-root', args.dataset_root,
                '--freq', args.freq,
                '--eval-start', args.eval_start,
                '--eval-end', args.eval_end,
                '--lookback', str(args.lookback),
                '--pred-len', str(args.pred_len),
                '--topk', str(args.topk),
                '--score-col', 'raw_score',
                '--residualize',
                '--residual-windows', '5,10,20',
                '--output-dir', str(resid_bt_dir),
                '--tag', resid_tag,
            ], cwd)
            resid_diag = load_json(resid_diag_dir / 'score_bias_summary.json')
            resid_bt = load_json(resid_bt_dir / f'{resid_tag}_summary.json')
            suite_summary = {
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
            print(json.dumps(suite_summary, ensure_ascii=False, indent=2), flush=True)
            resid_done = True
            break

        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
