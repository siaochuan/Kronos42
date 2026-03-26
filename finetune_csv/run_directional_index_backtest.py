#!/usr/bin/env python3
"""
HS300 Directional Index Backtest (Continuous Position)
=====================================================
Predicts individual stock returns → weighted by HS300 index weights →
expected index return → continuous position sizing → portfolio P&L.

Compared to run_daily_weighted_direction_backtest.py:
  - Continuous position: position = clip(signal * scale, -1, 1)
  - Transaction cost model
  - Train/test split for parameter fitting
  - Enhanced metrics (win rate, profit factor, baseline comparison)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.append("../")
from model import Kronos, KronosPredictor, KronosTokenizer
from normalization_utils import DEFAULT_NORMALIZATION_MODE, load_normalization_mode

# Import shared utilities — handles both direct run and module import
try:
    from backtest_utils import (
        COST_PRESETS, resolve_cost_bps, compute_net_return,
        auto_position_scale, full_summary,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from backtest_utils import (
        COST_PRESETS, resolve_cost_bps, compute_net_return,
        auto_position_scale, full_summary,
    )

# Re-use data loading from existing backtest
from run_daily_weighted_direction_backtest import (
    load_components, load_market_panels, load_benchmark, prepare_weights,
)

FEATURES = ["open", "high", "low", "close", "volume", "amount"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HS300 directional index backtest with continuous position sizing.")
    # Data
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--benchmark-path", required=True)
    parser.add_argument("--components-path", required=True)
    parser.add_argument("--weights-cache-path", required=True)
    parser.add_argument("--weight-source", choices=["rqdatac", "cache"], default="rqdatac")
    parser.add_argument("--force-refresh-weights", action="store_true")
    parser.add_argument("--rq-index-code", default="000300.XSHG")
    # Model
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--normalization-mode", default=None)
    parser.add_argument("--device", default="cuda:0")
    # Prediction
    parser.add_argument("--lookback", type=int, required=True)
    parser.add_argument("--pred-len", type=int, required=True)
    parser.add_argument("--max-context", type=int, default=512)
    parser.add_argument("--score-mode", choices=["mean", "last"], default="last")
    parser.add_argument("--batch-series", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k-sampling", type=int, default=0)
    parser.add_argument("--sample-count", type=int, default=1)
    # Strategy
    parser.add_argument("--position-scale", type=float, default=0.0, help="Signal-to-position scale. 0=auto.")
    parser.add_argument("--cost-bps", type=float, default=None, help="Transaction cost in bps per unit turnover.")
    parser.add_argument("--cost-preset", choices=list(COST_PRESETS.keys()), default=None)
    parser.add_argument("--train-ratio", type=float, default=0.5, help="Fraction of eval period for parameter fitting.")
    # Output
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--eval-start", required=True)
    parser.add_argument("--eval-end", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cost_bps = resolve_cost_bps(args.cost_bps, args.cost_preset)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_start = pd.Timestamp(args.eval_start).normalize()
    eval_end = pd.Timestamp(args.eval_end).normalize()

    # --- Load data (reuse existing functions) ---
    comp_by_date, union_symbols = load_components(Path(args.components_path), eval_start, eval_end)
    calendar, all_symbols, panels = load_market_panels(Path(args.dataset_root), union_symbols, eval_end)
    benchmark = load_benchmark(Path(args.benchmark_path))
    symbol_to_idx = {s: i for i, s in enumerate(all_symbols)}
    bench_open = benchmark.set_index("date")["open"]

    needed_dates = []
    for idx in range(args.lookback - 1, len(calendar) - args.pred_len - 1):
        sd = calendar[idx].normalize()
        if eval_start <= sd <= eval_end and sd in comp_by_date:
            needed_dates.append(sd)
    needed_dates = sorted(set(needed_dates))

    weights_by_date = prepare_weights(
        Path(args.weights_cache_path), needed_dates, args.rq_index_code,
        args.weight_source, args.force_refresh_weights,
    )

    # --- Load model ---
    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer_path)
    model = Kronos.from_pretrained(args.model_path)
    norm_mode = args.normalization_mode or load_normalization_mode(args.model_path, DEFAULT_NORMALIZATION_MODE)
    predictor = KronosPredictor(model, tokenizer, device=args.device, max_context=args.max_context, normalization_mode=norm_mode)

    # --- Phase 1: Generate signals ---
    raw_signals: list[dict] = []
    for idx in range(args.lookback - 1, len(calendar) - args.pred_len - 1):
        signal_date = calendar[idx].normalize()
        if signal_date < eval_start or signal_date > eval_end or signal_date not in comp_by_date:
            continue

        trade_open_date = calendar[idx + 1].normalize()
        exit_open_date = calendar[idx + 2].normalize()
        if trade_open_date not in bench_open.index or exit_open_date not in bench_open.index:
            continue

        member_indices = [symbol_to_idx[s] for s in comp_by_date[signal_date] if s in symbol_to_idx]
        if not member_indices:
            continue

        valid = np.ones(len(member_indices), dtype=bool)
        ws = idx - args.lookback + 1
        we = idx + args.pred_len + 1
        for feat in FEATURES:
            valid &= np.isfinite(panels[feat][ws:we, :][:, member_indices]).all(axis=0)
        valid_indices = np.asarray(member_indices, dtype=np.int64)[valid]
        if valid_indices.size == 0:
            continue

        x_ts = pd.Series(calendar[ws:idx + 1])
        y_ts = pd.Series(calendar[idx + 1:idx + 1 + args.pred_len])

        scores = []
        for start in range(0, len(valid_indices), args.batch_series):
            chunk = valid_indices[start:start + args.batch_series]
            df_list, xts_list, yts_list, syms = [], [], [], []
            for si in chunk:
                df_list.append(pd.DataFrame({f: panels[f][ws:idx + 1, si] for f in FEATURES}, index=x_ts))
                xts_list.append(x_ts)
                yts_list.append(y_ts)
                syms.append(all_symbols[si])
            preds = predictor.predict_batch(df_list, xts_list, yts_list, args.pred_len,
                                            T=args.temperature, top_k=args.top_k_sampling,
                                            top_p=args.top_p, sample_count=args.sample_count, verbose=False)
            for si, sym, pdf in zip(chunk, syms, preds):
                lc = float(panels["close"][idx, si])
                sc = float(pdf["close"].iloc[-1] / max(lc, 1e-6) - 1.0) if args.score_mode == "last" else float(pdf["close"].mean() / max(lc, 1e-6) - 1.0)
                scores.append((sym, sc))

        if not scores:
            continue

        sdf = pd.DataFrame(scores, columns=["symbol", "score"])
        wd = weights_by_date.get(signal_date, {})
        sdf["weight_raw"] = sdf["symbol"].map(wd).fillna(0.0).astype(float)
        tw = sdf["weight_raw"].sum()
        sdf["weight"] = sdf["weight_raw"] / tw if tw > 0 else 1.0 / len(sdf)

        weighted_signal = float((sdf["score"] * sdf["weight"]).sum())
        benchmark_ret = float(bench_open.loc[exit_open_date] / bench_open.loc[trade_open_date] - 1.0)

        raw_signals.append({
            "signal_date": signal_date,
            "trade_open_date": trade_open_date,
            "exit_open_date": exit_open_date,
            "weighted_signal": weighted_signal,
            "benchmark_return": benchmark_ret,
            "candidate_count": len(sdf),
            "weight_coverage": float((sdf["weight_raw"] > 0).mean()) if tw > 0 else 0.0,
        })

    if not raw_signals:
        raise RuntimeError("No valid signals generated.")

    # --- Phase 2: Position sizing with train/test split ---
    signals_arr = [r["weighted_signal"] for r in raw_signals]
    n_total = len(raw_signals)
    n_train = int(n_total * args.train_ratio)

    if args.position_scale > 0:
        pos_scale = args.position_scale
    else:
        train_signals = signals_arr[:n_train] if n_train > 0 else signals_arr
        pos_scale = auto_position_scale(train_signals, target_avg_position=0.5)

    # --- Phase 3: Compute returns ---
    positions = []
    records = []
    prev_pos = 0.0
    for i, r in enumerate(raw_signals):
        pos = float(np.clip(r["weighted_signal"] * pos_scale, -1.0, 1.0))
        gross_ret = pos * r["benchmark_return"]
        net_ret = compute_net_return(gross_ret, pos, prev_pos, cost_bps)
        positions.append(pos)
        records.append({
            **r,
            "position": pos,
            "gross_return": gross_ret,
            "net_return": net_ret,
        })
        prev_pos = pos

    result_df = pd.DataFrame(records)
    result_df["cum_net"] = (1 + result_df["net_return"]).cumprod() - 1
    result_df["cum_gross"] = (1 + result_df["gross_return"]).cumprod() - 1
    result_df["cum_benchmark"] = (1 + result_df["benchmark_return"]).cumprod() - 1
    positions_arr = np.array(positions)

    # --- Phase 4: Summary ---
    summary = full_summary(result_df, positions_arr, cost_bps, pos_scale, args.train_ratio)
    summary.update({
        "lookback": args.lookback,
        "pred_len": args.pred_len,
        "score_mode": args.score_mode,
        "eval_start": args.eval_start,
        "eval_end": args.eval_end,
    })

    csv_path = output_dir / f"directional_lb{args.lookback}_pd{args.pred_len}.csv"
    json_path = output_dir / f"directional_lb{args.lookback}_pd{args.pred_len}_summary.json"
    result_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"Saved to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
