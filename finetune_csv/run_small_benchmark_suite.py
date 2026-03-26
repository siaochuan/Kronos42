import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from typing import Dict, List

import yaml


DEFAULT_CONFIGS = [
    "/home/solon/codex_prj/ALPHA/Kronos42/config/kronos_tick0116_1m_flowthrough_small.yaml",
    "/home/solon/codex_prj/ALPHA/Kronos42/config/benchmarks/kronos_tick0116_1m_small_evd_default.yaml",
    "/home/solon/codex_prj/ALPHA/Kronos42/config/benchmarks/kronos_tick0116_1m_small_evd_nowarm.yaml",
    "/home/solon/codex_prj/ALPHA/Kronos42/config/benchmarks/kronos_tick0116_1m_small_evd_lowpenalty.yaml",
    "/home/solon/codex_prj/ALPHA/Kronos42/config/benchmarks/kronos_tick0116_1m_small_evd_highpenalty.yaml",
]


def load_yaml(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_eval_output_path(base_path: str, exp_name: str) -> str:
    return os.path.join(base_path, exp_name, "evaluation_summary.json")


def run_command(cmd: List[str], cwd: str, log_path: str) -> int:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, text=True)
    return proc.returncode


def read_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_markdown(rows: List[Dict]) -> str:
    header = [
        "# Tick0116 Kronos-small Benchmark Suite",
        "",
        "| experiment | use_evidential | warmup_ratio | lambda_reg | lambda_cov | val_loss | val_token | test_loss | test_token | test_picp | status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    lines = []
    for row in rows:
        metrics = row.get("metrics", {})
        val = metrics.get("val", {})
        test = metrics.get("test", {})
        lines.append(
            "| {exp} | {use_evd} | {warmup:.2f} | {lambda_reg:.3f} | {lambda_cov:.3f} | {val_loss} | {val_token} | {test_loss} | {test_token} | {test_picp} | {status} |".format(
                exp=row["exp_name"],
                use_evd=row["use_evidential"],
                warmup=row["warmup_ratio"],
                lambda_reg=row["lambda_reg"],
                lambda_cov=row["lambda_cov"],
                val_loss=f"{val.get('loss', float('nan')):.4f}" if val else "n/a",
                val_token=f"{val.get('token_loss', float('nan')):.4f}" if val else "n/a",
                test_loss=f"{test.get('loss', float('nan')):.4f}" if test else "n/a",
                test_token=f"{test.get('token_loss', float('nan')):.4f}" if test else "n/a",
                test_picp=f"{test.get('picp', float('nan')):.4f}" if test else "n/a",
                status=row["status"],
            )
        )
    return "\n".join(header + lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small Kronos benchmark suite with evaluation.")
    parser.add_argument("--configs", nargs="*", default=DEFAULT_CONFIGS, help="Config paths to run.")
    parser.add_argument(
        "--suite-name",
        default=f"tick0116_small_suite_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        help="Output suite folder name.",
    )
    parser.add_argument(
        "--kronos-root",
        default="/home/solon/codex_prj/ALPHA/Kronos42",
        help="Kronos42 repository root.",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Pass --skip-existing to training.")
    args = parser.parse_args()

    kronos_root = os.path.abspath(args.kronos_root)
    suite_dir = os.path.join(kronos_root, "outputs", "benchmark_suites", args.suite_name)
    logs_dir = os.path.join(suite_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    rows = []
    python_exe = sys.executable

    for config_path in args.configs:
        config = load_yaml(config_path)
        exp_name = config["model_paths"]["exp_name"]
        base_path = config["model_paths"]["base_path"]
        eval_output = make_eval_output_path(base_path, exp_name)

        train_cmd = [python_exe, "train_sequential.py", "--config", config_path]
        if args.skip_existing:
            train_cmd.append("--skip-existing")
        train_log = os.path.join(logs_dir, f"{exp_name}_train.log")
        train_rc = run_command(train_cmd, cwd=os.path.join(kronos_root, "finetune_csv"), log_path=train_log)

        eval_log = os.path.join(logs_dir, f"{exp_name}_eval.log")
        metrics = {}
        status = "train_failed"
        if train_rc == 0:
            eval_cmd = [
                python_exe,
                "evaluate_basemodel.py",
                "--config",
                config_path,
                "--splits",
                "val",
                "test",
                "--output",
                eval_output,
            ]
            eval_rc = run_command(eval_cmd, cwd=os.path.join(kronos_root, "finetune_csv"), log_path=eval_log)
            if eval_rc == 0 and os.path.exists(eval_output):
                status = "ok"
                metrics = read_json(eval_output).get("splits", {})
            else:
                status = "eval_failed"

        rows.append(
            {
                "config_path": os.path.abspath(config_path),
                "exp_name": exp_name,
                "use_evidential": bool(config["training"].get("use_evidential", False)),
                "warmup_ratio": float(config["training"].get("warmup_ratio", 0.0)),
                "lambda_reg": float(config["training"].get("lambda_reg", 0.0)),
                "lambda_cov": float(config["training"].get("lambda_cov", 0.0)),
                "train_log": os.path.abspath(train_log),
                "eval_log": os.path.abspath(eval_log),
                "evaluation_summary": os.path.abspath(eval_output),
                "status": status,
                "metrics": metrics,
            }
        )

    summary_json = os.path.join(suite_dir, "summary.json")
    summary_md = os.path.join(suite_dir, "summary.md")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump({"suite_name": args.suite_name, "rows": rows}, f, indent=2, ensure_ascii=False)
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write(render_markdown(rows))

    print(json.dumps({"suite_dir": suite_dir, "summary_json": summary_json, "summary_md": summary_md}, ensure_ascii=False))


if __name__ == "__main__":
    main()
