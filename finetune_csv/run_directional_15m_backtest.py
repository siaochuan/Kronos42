#!/usr/bin/env python3
"""
HS300 Directional 15m Backtest (Three Fixed Timepoints)
=======================================================
Uses three fixed intraday trading windows:
  - 09:31 (morning open) — signal from previous close
  - 13:01 (afternoon open) — signal from morning close
  - 14:45 (last 15m bar) — signal from afternoon, hold overnight

Entry/exit at the corresponding bar's open/close prices.
T+1 restriction is ignored for now (future: pair trades to bypass).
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

FEATURES = ["open", "high", "low", "close", "volume", "amount"]

# Fixed intraday trade times (HH:MM of the bar start)
# 09:30 = first bar open → signal from overnight
# 13:00 = afternoon first bar → signal from morning close (11:30)
# 14:45 = last bar → hold overnight to next 09:30
TRADE_BAR_HOURS = [
    (9, 30),    # morning open
    (13, 0),    # afternoon open
    (14, 45),   # last bar of day
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HS300 directional 15m backtest with three fixed timepoints.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--benchmark-path", required=True, help="Parquet with HS300 daily open/close or 15m bars.")
    parser.add_argument("--components-path", required=True)
    parser.add_argument("--weights-cache-path", required=True)
    parser.add_argument("--weight-source", choices=["rqdatac", "cache"], default="rqdatac")
    parser.add_argument("--force-refresh-weights", action="store_true")
    parser.add_argument("--rq-index-code", default="000300.XSHG")
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--normalization-mode", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lookback", type=int, required=True)
    parser.add_argument("--pred-len", type=int, required=True)
    parser.add_argument("--max-context", type=int, default=512)
    parser.add_argument("--score-mode", choices=["mean", "last"], default="last")
    parser.add_argument("--batch-series", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k-sampling", type=int, default=0)
    parser.add_argument("--sample-count", type=int, default=1)
    parser.add_argument("--position-scale", type=float, default=0.0)
    parser.add_argument("--cost-bps", type=float, default=None)
    parser.add_argument("--cost-preset", choices=list(COST_PRESETS.keys()), default=None)
    parser.add_argument("--train-ratio", type=float, default=0.5)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--eval-start", required=True)
    parser.add_argument("--eval-end", required=True)
    return parser.parse_args()


BARS_PER_DAY_15M = 16


def load_15m_panels(dataset_root: Path, symbols: list[str], data_end: pd.Timestamp):
    """Load 15m bar data for given symbols."""
    globs = [
        str(dataset_root / "15m" / "train" / "*.parquet"),
        str(dataset_root / "15m" / "test" / "*.parquet"),
    ]
    lf = (
        pl.scan_parquet(globs)
        .rename({"datetime": "timestamps", "total_turnover": "amount"})
        .select(["order_book_id", "timestamps"] + FEATURES)
        .filter(
            pl.col("order_book_id").is_in(symbols)
            & (pl.col("timestamps") <= data_end.to_pydatetime())
        )
    )
    df = lf.collect(streaming=True).to_pandas()
    if df.empty:
        raise ValueError("No 15m data loaded.")
    df["timestamps"] = pd.to_datetime(df["timestamps"])
    df = df.sort_values(["timestamps", "order_book_id"]).reset_index(drop=True)
    calendar = pd.DatetimeIndex(sorted(df["timestamps"].unique()))
    all_syms = sorted(df["order_book_id"].astype(str).unique())
    panels = {}
    for feat in FEATURES:
        pivot = df.pivot(index="timestamps", columns="order_book_id", values=feat)
        pivot = pivot.reindex(index=calendar, columns=all_syms)
        panels[feat] = pivot.to_numpy(dtype=np.float32, copy=False)
    return calendar, all_syms, panels


def find_trade_bar_indices(calendar: pd.DatetimeIndex) -> list[tuple[int, int]]:
    """
    Find (signal_bar_idx, exit_bar_idx) pairs for the three fixed timepoints.
    Signal is generated at signal_bar, entry at signal_bar+1 open, exit at exit_bar open.
    """
    trade_indices = []
    for i, ts in enumerate(calendar):
        for hh, mm in TRADE_BAR_HOURS:
            if ts.hour == hh and ts.minute == mm:
                # Entry: next bar open; Exit: the bar after that open
                if i + 2 < len(calendar):
                    trade_indices.append((i, i + 1, i + 2))
    return trade_indices


def main() -> None:
    args = parse_args()
    cost_bps = resolve_cost_bps(args.cost_bps, args.cost_preset)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_start = pd.Timestamp(args.eval_start).normalize()
    eval_end = pd.Timestamp(args.eval_end).normalize()

    from run_daily_weighted_direction_backtest import load_components, load_benchmark, prepare_weights

    comp_by_date, union_symbols = load_components(Path(args.components_path), eval_start, eval_end)
    calendar_15m, all_symbols, panels = load_15m_panels(Path(args.dataset_root), union_symbols, eval_end + pd.Timedelta(days=1))

    symbol_to_idx = {s: i for i, s in enumerate(all_symbols)}

    # Find trade bars
    trade_bars = find_trade_bar_indices(calendar_15m)
    print(f"Found {len(trade_bars)} potential trade bars in 15m calendar.")

    # Load model
    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer_path)
    model = Kronos.from_pretrained(args.model_path)
    norm_mode = args.normalization_mode or load_normalization_mode(args.model_path, DEFAULT_NORMALIZATION_MODE)
    predictor = KronosPredictor(model, tokenizer, device=args.device, max_context=args.max_context, normalization_mode=norm_mode)

    # Load weights
    needed_dates = sorted(set(calendar_15m[sig_idx].normalize()
                              for sig_idx, _, _ in trade_bars
                              if eval_start <= calendar_15m[sig_idx].normalize() <= eval_end
                              and calendar_15m[sig_idx].normalize() in comp_by_date))
    weights_by_date = prepare_weights(Path(args.weights_cache_path), needed_dates, args.rq_index_code,
                                      args.weight_source, args.force_refresh_weights)

    # Generate signals at each trade bar
    raw_signals = []
    for sig_idx, entry_idx, exit_idx in trade_bars:
        signal_ts = calendar_15m[sig_idx]
        signal_date = signal_ts.normalize()
        if signal_date < eval_start or signal_date > eval_end:
            continue
        if signal_date not in comp_by_date:
            continue
        if sig_idx < args.lookback - 1:
            continue
        if sig_idx + args.pred_len >= len(calendar_15m):
            continue

        members = [symbol_to_idx[s] for s in comp_by_date[signal_date] if s in symbol_to_idx]
        if not members:
            continue

        ws = sig_idx - args.lookback + 1
        valid = np.ones(len(members), dtype=bool)
        for feat in FEATURES:
            valid &= np.isfinite(panels[feat][ws:sig_idx + args.pred_len + 1, :][:, members]).all(axis=0)
        valid_indices = np.asarray(members, dtype=np.int64)[valid]
        if valid_indices.size == 0:
            continue

        x_ts = pd.Series(calendar_15m[ws:sig_idx + 1])
        y_ts = pd.Series(calendar_15m[sig_idx + 1:sig_idx + 1 + args.pred_len])

        scores = []
        for start in range(0, len(valid_indices), args.batch_series):
            chunk = valid_indices[start:start + args.batch_series]
            df_list, xts_list, yts_list, syms = [], [], [], []
            for si in chunk:
                df_list.append(pd.DataFrame({f: panels[f][ws:sig_idx + 1, si] for f in FEATURES}, index=x_ts))
                xts_list.append(x_ts)
                yts_list.append(y_ts)
                syms.append(all_symbols[si])
            preds = predictor.predict_batch(df_list, xts_list, yts_list, args.pred_len,
                                            T=args.temperature, top_k=args.top_k_sampling,
                                            top_p=args.top_p, sample_count=args.sample_count, verbose=False)
            for si, sym, pdf in zip(chunk, syms, preds):
                lc = float(panels["close"][sig_idx, si])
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

        # 15m return: entry at open[entry_idx], exit at open[exit_idx]
        # Use HS300 index if available, otherwise use weighted individual returns
        # For simplicity, approximate with weighted close returns
        entry_prices = np.array([panels["open"][entry_idx, symbol_to_idx[s]] for s, _ in scores if s in symbol_to_idx])
        exit_prices = np.array([panels["open"][exit_idx, symbol_to_idx[s]] for s, _ in scores if s in symbol_to_idx])
        weights_arr = np.array([sdf.loc[sdf["symbol"] == s, "weight"].values[0] for s, _ in scores if s in symbol_to_idx])

        valid_mask = (entry_prices > 0) & np.isfinite(entry_prices) & np.isfinite(exit_prices)
        if valid_mask.sum() == 0:
            continue
        individual_rets = (exit_prices[valid_mask] / entry_prices[valid_mask]) - 1.0
        w = weights_arr[valid_mask]
        w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
        benchmark_ret = float((individual_rets * w).sum())

        raw_signals.append({
            "signal_ts": signal_ts,
            "signal_date": signal_date,
            "entry_ts": calendar_15m[entry_idx],
            "exit_ts": calendar_15m[exit_idx],
            "trade_time": f"{signal_ts.hour:02d}:{signal_ts.minute:02d}",
            "weighted_signal": weighted_signal,
            "benchmark_return": benchmark_ret,
            "candidate_count": int(valid_mask.sum()),
        })

    if not raw_signals:
        raise RuntimeError("No valid 15m signals generated.")

    # Position sizing
    n_total = len(raw_signals)
    n_train = int(n_total * args.train_ratio)
    if args.position_scale > 0:
        pos_scale = args.position_scale
    else:
        train_sigs = [r["weighted_signal"] for r in raw_signals[:max(n_train, 1)]]
        pos_scale = auto_position_scale(train_sigs, target_avg_position=0.5)

    positions = []
    records = []
    prev_pos = 0.0
    for r in raw_signals:
        pos = float(np.clip(r["weighted_signal"] * pos_scale, -1.0, 1.0))
        gross_ret = pos * r["benchmark_return"]
        net_ret = compute_net_return(gross_ret, pos, prev_pos, cost_bps)
        positions.append(pos)
        records.append({**r, "position": pos, "gross_return": gross_ret, "net_return": net_ret})
        prev_pos = pos

    result_df = pd.DataFrame(records)
    result_df["cum_net"] = (1 + result_df["net_return"]).cumprod() - 1
    positions_arr = np.array(positions)

    summary = full_summary(result_df, positions_arr, cost_bps, pos_scale, args.train_ratio)
    summary.update({
        "strategy": "hs300_directional_15m_3timepoint",
        "lookback": args.lookback,
        "pred_len": args.pred_len,
        "score_mode": args.score_mode,
        "eval_start": args.eval_start,
        "eval_end": args.eval_end,
        "trade_times": [f"{h:02d}:{m:02d}" for h, m in TRADE_BAR_HOURS],
    })

    csv_path = output_dir / f"directional_15m_lb{args.lookback}_pd{args.pred_len}.csv"
    json_path = output_dir / f"directional_15m_lb{args.lookback}_pd{args.pred_len}_summary.json"
    result_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"Saved to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
