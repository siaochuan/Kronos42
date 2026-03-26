import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import yaml


def parse_args():
    parser = argparse.ArgumentParser(description='Run staged Kronos finetune with per-epoch validation and backtest checks.')
    parser.add_argument('--config', required=True, help='Template config path.')
    parser.add_argument('--initial-max-epochs', type=int, default=5, help='Initial staged epoch budget.')
    parser.add_argument('--extended-max-epochs', type=int, default=10, help='Extended epoch budget if late-stage improvements persist.')
    parser.add_argument('--patience', type=int, default=3, help='Stop if neither validation nor backtest improves for this many epochs.')
    parser.add_argument('--metric-mode', choices=['dual', 'sharpe_only'], default='dual', help='Stopping metric: dual=val+backtest, sharpe_only=backtest excess sharpe only.')
    parser.add_argument('--nproc-per-node', type=int, default=2, help='GPU count for torchrun.')
    return parser.parse_args()


def run_and_log(cmd, cwd: Path, log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w', encoding='utf-8') as log_f:
        process = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in process.stdout:
            sys.stdout.write(line)
            log_f.write(line)
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f'command failed with exit code {return_code}: {cmd}')


def load_last_jsonl(path: Path) -> dict:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f'no metrics found in {path}')
    return json.loads(lines[-1])


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    finetune_dir = Path(__file__).resolve().parent
    template = yaml.safe_load(config_path.read_text())

    staged_cfg = template.get('staged', {})
    prepare_cfg = staged_cfg.get('prepare_csv', {})
    backtest_cfg = staged_cfg.get('backtest', {})
    if not prepare_cfg or not backtest_cfg:
        raise ValueError('template config must include staged.prepare_csv and staged.backtest sections')

    csv_path = Path(prepare_cfg['output_csv'])
    controller_root = Path(template['model_paths']['base_path']) / f"{template['model_paths']['exp_name']}_controller"
    controller_root.mkdir(parents=True, exist_ok=True)
    (controller_root / 'configs').mkdir(exist_ok=True)
    (controller_root / 'logs').mkdir(exist_ok=True)
    (controller_root / 'backtests').mkdir(exist_ok=True)

    if not csv_path.exists():
        prep_cmd = [
            'python3', 'prepare_cs_sp_multifreq_csv.py',
            '--dataset-root', prepare_cfg['dataset_root'],
            '--freq', prepare_cfg['freq'],
            '--split', prepare_cfg.get('split', 'train'),
            '--start-date', prepare_cfg['start_date'],
            '--end-date', prepare_cfg['end_date'],
            '--output-csv', prepare_cfg['output_csv'],
            '--output-manifest', prepare_cfg['output_manifest'],
        ]
        if prepare_cfg.get('symbol_list'):
            prep_cmd.extend(['--symbol-list', prepare_cfg['symbol_list']])
        run_and_log(prep_cmd, finetune_dir, controller_root / 'logs' / 'prepare_csv.log')

    current_predictor_path = template['model_paths']['pretrained_predictor']
    tokenizer_path = template['model_paths'].get('finetuned_tokenizer') or template['model_paths']['pretrained_tokenizer']
    rounds_base_path = str(Path(template['model_paths']['base_path']) / 'rounds')

    best_val_close_mae = float('inf')
    best_backtest_excess_sharpe = float('-inf')
    stale_epochs = 0
    target_epochs = args.initial_max_epochs
    epoch_records = []

    for epoch in range(1, target_epochs + 1):
        round_cfg = copy.deepcopy(template)
        round_exp = f"{template['model_paths']['exp_name']}_ep{epoch:02d}"
        round_cfg['training']['tokenizer_epochs'] = 0
        round_cfg['training']['basemodel_epochs'] = 1
        round_cfg['experiment']['train_tokenizer'] = False
        round_cfg['experiment']['train_basemodel'] = True
        round_cfg['model_paths']['exp_name'] = round_exp
        round_cfg['model_paths']['base_path'] = rounds_base_path
        round_cfg['model_paths']['base_save_path'] = ''
        round_cfg['model_paths']['pretrained_predictor'] = current_predictor_path
        round_cfg['model_paths']['finetuned_tokenizer'] = tokenizer_path
        round_cfg_path = controller_root / 'configs' / f'{round_exp}.yaml'
        round_cfg_path.write_text(yaml.safe_dump(round_cfg, sort_keys=False, allow_unicode=True))

        train_log = controller_root / 'logs' / f'{round_exp}_train.log'
        if args.nproc_per_node <= 1:
            train_cmd = [
                'python3',
                'train_sequential.py',
                '--config',
                str(round_cfg_path),
                '--skip-tokenizer',
            ]
        else:
            train_cmd = [
                'torchrun', '--standalone', f'--nproc_per_node={args.nproc_per_node}',
                'train_sequential.py', '--config', str(round_cfg_path), '--skip-tokenizer'
            ]
        run_and_log(train_cmd, finetune_dir, train_log)

        round_root = Path(rounds_base_path) / round_exp
        epoch_metrics_path = round_root / 'basemodel' / 'epoch_metrics.jsonl'
        best_model_path = round_root / 'basemodel' / 'best_model'
        train_metrics = load_last_jsonl(epoch_metrics_path)

        bt_output_dir = controller_root / 'backtests' / f'epoch_{epoch:02d}'
        bt_log = controller_root / 'logs' / f'{round_exp}_backtest.log'
        bt_cmd = [
            'python3', 'run_cross_sectional_holdout_backtest.py',
            '--dataset-root', backtest_cfg['dataset_root'],
            '--freq', backtest_cfg['freq'],
            '--tokenizer-path', tokenizer_path,
            '--model-path', str(best_model_path),
            '--output-dir', str(bt_output_dir),
            '--eval-start', backtest_cfg['eval_start'],
            '--eval-end', backtest_cfg['eval_end'],
            '--lookback', str(round_cfg['data']['lookback_window']),
            '--pred-len', str(round_cfg['data']['predict_window']),
            '--topk', str(backtest_cfg.get('topk', 50)),
            '--score-mode', backtest_cfg.get('score_mode', 'mean'),
            '--device', f"cuda:{round_cfg['device'].get('device_id', 0)}",
            '--batch-series', str(backtest_cfg.get('batch_series', 128)),
            '--temperature', str(backtest_cfg.get('temperature', 1.0)),
            '--top-p', str(backtest_cfg.get('top_p', 1.0)),
            '--top-k-sampling', str(backtest_cfg.get('top_k_sampling', 0)),
            '--sample-count', str(backtest_cfg.get('sample_count', 1)),
            '--max-context', str(round_cfg['data'].get('max_context', 512)),
        ]
        if backtest_cfg.get('residualize', False):
            bt_cmd.append('--residualize')
            bt_cmd.extend(['--residual-windows', str(backtest_cfg.get('residual_windows', '5,10,20'))])
        if backtest_cfg.get('deterministic', False):
            bt_cmd.append('--deterministic')
        run_and_log(bt_cmd, finetune_dir, bt_log)

        bt_summary_path = bt_output_dir / f"cross_sectional_{backtest_cfg['freq']}_lb{round_cfg['data']['lookback_window']}_pd{round_cfg['data']['predict_window']}_summary.json"
        backtest_summary = json.loads(bt_summary_path.read_text())

        val_close_mae = float(train_metrics['val_rollout_close_mae'])
        backtest_excess_sharpe = float(backtest_summary['excess_sharpe'])
        val_improved = val_close_mae < best_val_close_mae
        backtest_improved = backtest_excess_sharpe > best_backtest_excess_sharpe
        if val_improved:
            best_val_close_mae = val_close_mae
        if backtest_improved:
            best_backtest_excess_sharpe = backtest_excess_sharpe

        if args.metric_mode == 'sharpe_only':
            improved_any = backtest_improved
        else:
            improved_any = val_improved or backtest_improved
        stale_epochs = 0 if improved_any else (stale_epochs + 1)
        epoch_record = {
            'epoch': epoch,
            'round_exp': round_exp,
            'init_model_path': current_predictor_path,
            'best_model_path': str(best_model_path),
            'val_loss': float(train_metrics['val_loss']),
            'val_rollout_close_mae': val_close_mae,
            'backtest_excess_sharpe': backtest_excess_sharpe,
            'backtest_excess_return': float(backtest_summary['excess_total_return']),
            'backtest_portfolio_sharpe': float(backtest_summary['portfolio_sharpe']),
            'val_improved': bool(val_improved),
            'backtest_improved': bool(backtest_improved),
            'improved_any': bool(improved_any),
            'stale_epochs': stale_epochs,
        }
        epoch_records.append(epoch_record)
        (controller_root / 'epoch_records.json').write_text(json.dumps(epoch_records, ensure_ascii=False, indent=2))
        print(json.dumps(epoch_record, ensure_ascii=False, indent=2))

        current_predictor_path = str(best_model_path)

        if epoch == args.initial_max_epochs and args.extended_max_epochs > args.initial_max_epochs and len(epoch_records) >= 2:
            if epoch_records[-1]['improved_any'] and epoch_records[-2]['improved_any']:
                target_epochs = args.extended_max_epochs
                print(f'Extending staged training to {target_epochs} epochs because epochs {epoch-1}-{epoch} still improved.')

        if stale_epochs >= args.patience:
            print(f'Stopping early at epoch {epoch}: no validation/backtest improvement for {stale_epochs} consecutive epochs.')
            break

    summary = {
        'template_config': str(config_path),
        'controller_root': str(controller_root),
        'epochs_completed': len(epoch_records),
        'best_val_close_mae': best_val_close_mae,
        'best_backtest_excess_sharpe': best_backtest_excess_sharpe,
        'stopped_early': stale_epochs >= args.patience,
        'extended_to': target_epochs,
        'last_model_path': current_predictor_path,
    }
    (controller_root / 'controller_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
