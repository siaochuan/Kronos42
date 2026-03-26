#!/usr/bin/env python3
"""
HS300 Long-Short Directional Backtest
======================================
Individual stock predictions → HS300 index weight aggregation →
expected index return → long/short decision → IF futures P&L.

Key features:
  - Binary position: +1 (long) or -1 (short), no flat
  - IF futures cost model (0.23bp per side)
  - Train/test split at configurable date (default: 2024-07-30)
  - Baseline comparison: E[|r|] * 60% win rate
  - Per-segment metrics: Sharpe, win rate, profit factor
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

FEATURES = ["open", "high", "low", "close", "volume", "amount"]

# IF futures cost: ~0.23bp per side, round-trip = 0.46bp
COST_BPS_PER_SIDE = 0.23


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HS300 long-short directional backtest.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--benchmark-path", required=True)
    parser.add_argument("--components-path", required=True)
    parser.add_argument("--weights-cache-path", required=True)
    parser.add_argument("--weight-source", choices=["rqdatac", "cache"], default="cache")
    parser.add_argument("--rq-index-code", default="000300.XSHG")
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--normalization-mode", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lookback", type=int, required=True)
    parser.add_argument("--pred-len", type=int, required=True)
    parser.add_argument("--max-context", type=int, default=512)
    parser.add_argument("--score-mode", choices=["mean", "last"], default="mean")
    parser.add_argument("--batch-series", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k-sampling", type=int, default=0)
    parser.add_argument("--sample-count", type=int, default=1)
    parser.add_argument("--split-date", default="2024-07-30", help="Train/test split date.")
    parser.add_argument("--eval-start", required=True)
    parser.add_argument("--eval-end", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-tag", default="", help="Tag appended to output filenames.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data loading (reused from existing scripts)
# ---------------------------------------------------------------------------

def load_components(path: Path, eval_start: pd.Timestamp, eval_end: pd.Timestamp):
    raw = np.load(path, allow_pickle=True).item()
    comp_by_date = {}
    union_symbols = set()
    for key, values in raw.items():
        ts = pd.Timestamp(key).normalize()
        if eval_start <= ts <= eval_end:
            members = set(str(v) for v in values)
            comp_by_date[ts] = members
            union_symbols.update(members)
    if not comp_by_date:
        raise ValueError(f"No HS300 component dates between {eval_start} and {eval_end}")
    return comp_by_date, sorted(union_symbols)


def load_market_panels(dataset_root: Path, symbols: list[str], data_end: pd.Timestamp):
    globs = [
        str(dataset_root / "1d" / "train" / "*.parquet"),
        str(dataset_root / "1d" / "test" / "*.parquet"),
    ]
    lf = (
        pl.scan_parquet(globs)
        .rename({"date": "timestamps", "total_turnover": "amount"})
        .select(["order_book_id", "timestamps"] + FEATURES)
        .filter(
            pl.col("order_book_id").is_in(symbols)
            & (pl.col("timestamps") <= data_end.to_pydatetime())
        )
    )
    df = lf.collect(streaming=True).to_pandas()
    if df.empty:
        raise ValueError("No panel data loaded.")
    df["timestamps"] = pd.to_datetime(df["timestamps"])
    df = df.sort_values(["timestamps", "order_book_id"]).reset_index(drop=True)
    calendar = pd.DatetimeIndex(sorted(df["timestamps"].unique()))
    all_symbols = sorted(df["order_book_id"].astype(str).unique())
    panels = {}
    for feat in FEATURES:
        pivot = df.pivot(index="timestamps", columns="order_book_id", values=feat)
        pivot = pivot.reindex(index=calendar, columns=all_symbols)
        panels[feat] = pivot.to_numpy(dtype=np.float32, copy=False)
    return calendar, all_symbols, panels


def load_benchmark(path: Path) -> pd.DataFrame:
    bench = pd.read_parquet(path)
    if isinstance(bench.index, pd.MultiIndex):
        bench = bench.reset_index()
    bench["date"] = pd.to_datetime(bench["date"]).dt.normalize()
    bench = bench.sort_values("date").drop_duplicates("date")
    bench = bench[["date", "open", "close"]].reset_index(drop=True)
    return bench


def load_weight_cache(cache_path: Path) -> dict[pd.Timestamp, dict[str, float]]:
    if not cache_path.exists():
        return {}
    df = pd.read_parquet(cache_path)
    if df.empty:
        return {}
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["order_book_id"] = df["order_book_id"].astype(str)
    df["weight"] = df["weight"].astype(float)
    weight_map = {}
    for d, g in df.groupby("date"):
        weight_map[pd.Timestamp(d).normalize()] = dict(
            zip(g["order_book_id"], g["weight"])
        )
    return weight_map


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def sharpe_ratio(returns: pd.Series, annual_factor: int = 252) -> float:
    if returns.empty or returns.std(ddof=0) == 0:
        return float("nan")
    return float(np.sqrt(annual_factor) * returns.mean() / returns.std(ddof=0))


def annualized_return(returns: pd.Series, annual_factor: int = 252) -> float:
    if returns.empty:
        return float("nan")
    curve = (1.0 + returns).prod()
    years = max(len(returns) / annual_factor, 1e-9)
    return float(curve ** (1.0 / years) - 1.0)


def max_drawdown(returns: pd.Series) -> float:
    if returns.empty:
        return float("nan")
    curve = (1.0 + returns).cumprod()
    return float((curve / curve.cummax() - 1.0).min())


def calmar_ratio(returns: pd.Series) -> float:
    ann = annualized_return(returns)
    mdd = max_drawdown(returns)
    if mdd == 0 or np.isnan(mdd):
        return float("nan")
    return float(ann / abs(mdd))


def segment_metrics(rets: pd.Series, bench_rets: pd.Series, prefix: str = "") -> dict:
    """Compute metrics for a segment of returns."""
    if rets.empty:
        return {}
    wins = rets[rets > 0]
    losses = rets[rets < 0]
    n = len(rets)
    win_rate = len(wins) / n if n > 0 else float("nan")
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
    avg_abs_ret = float(rets.abs().mean())
    profit_factor = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and losses.sum() != 0 else float("inf")

    # Baseline: E[|r|] * 60% win rate
    baseline_daily = avg_abs_ret * 0.6
    actual_daily = float(rets.mean())
    baseline_ratio = actual_daily / baseline_daily if baseline_daily > 1e-10 else float("nan")

    # Long/short split
    long_mask = rets.index.map(lambda i: True)  # will be set by caller

    return {
        f"{prefix}days": n,
        f"{prefix}net_sharpe": sharpe_ratio(rets),
        f"{prefix}bench_sharpe": sharpe_ratio(bench_rets),
        f"{prefix}total_return": float((1 + rets).prod() - 1),
        f"{prefix}bench_total_return": float((1 + bench_rets).prod() - 1),
        f"{prefix}annualized_return": annualized_return(rets),
        f"{prefix}max_drawdown": max_drawdown(rets),
        f"{prefix}calmar": calmar_ratio(rets),
        f"{prefix}win_rate": win_rate,
        f"{prefix}avg_win": avg_win,
        f"{prefix}avg_loss": avg_loss,
        f"{prefix}avg_abs_return": avg_abs_ret,
        f"{prefix}profit_factor": profit_factor,
        f"{prefix}baseline_daily": baseline_daily,
        f"{prefix}actual_daily": actual_daily,
        f"{prefix}actual_vs_baseline": baseline_ratio,
    }


def direction_split_metrics(df: pd.DataFrame, prefix: str = "") -> dict:
    """Win rate split by long/short direction."""
    long_df = df[df["direction"] == 1]
    short_df = df[df["direction"] == -1]
    out = {}
    if len(long_df) > 0:
        out[f"{prefix}long_days"] = len(long_df)
        out[f"{prefix}long_win_rate"] = float((long_df["net_return"] > 0).mean())
        out[f"{prefix}long_avg_return"] = float(long_df["net_return"].mean())
    if len(short_df) > 0:
        out[f"{prefix}short_days"] = len(short_df)
        out[f"{prefix}short_win_rate"] = float((short_df["net_return"] > 0).mean())
        out[f"{prefix}short_avg_return"] = float(short_df["net_return"].mean())
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_start = pd.Timestamp(args.eval_start).normalize()
    eval_end = pd.Timestamp(args.eval_end).normalize()
    split_date = pd.Timestamp(args.split_date).normalize()

    # Load data
    print("Loading components...")
    comp_by_date, union_symbols = load_components(Path(args.components_path), eval_start, eval_end)
    print(f"  {len(union_symbols)} unique symbols, {len(comp_by_date)} dates")

    print("Loading market panels...")
    calendar, all_symbols, panels = load_market_panels(Path(args.dataset_root), union_symbols, eval_end)
    print(f"  Calendar: {calendar[0]} to {calendar[-1]}, {len(calendar)} bars, {len(all_symbols)} symbols")

    print("Loading benchmark...")
    benchmark = load_benchmark(Path(args.benchmark_path))
    symbol_to_idx = {s: i for i, s in enumerate(all_symbols)}
    bench_open = benchmark.set_index("date")["open"]

    print("Loading weights...")
    weights_by_date = load_weight_cache(Path(args.weights_cache_path))
    print(f"  {len(weights_by_date)} dates in weight cache")

    # Load model
    print("Loading model...")
    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer_path)
    model = Kronos.from_pretrained(args.model_path)
    norm_mode = args.normalization_mode or load_normalization_mode(args.model_path, DEFAULT_NORMALIZATION_MODE)
    predictor = KronosPredictor(model, tokenizer, device=args.device, max_context=args.max_context, normalization_mode=norm_mode)
    print(f"  Normalization: {norm_mode}")

    # Generate signals
    print("Generating signals...")
    records = []
    for idx in range(args.lookback - 1, len(calendar) - args.pred_len - 1):
        signal_date = calendar[idx].normalize()
        if signal_date < eval_start or signal_date > eval_end:
            continue
        if signal_date not in comp_by_date:
            continue

        trade_open_date = calendar[idx + 1].normalize()
        exit_open_date = calendar[idx + 2].normalize()
        if trade_open_date not in bench_open.index or exit_open_date not in bench_open.index:
            continue

        member_indices = [symbol_to_idx[s] for s in comp_by_date[signal_date] if s in symbol_to_idx]
        if not member_indices:
            continue

        # Validate data completeness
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

        # Batch predict
        scores = []
        for start in range(0, len(valid_indices), args.batch_series):
            chunk = valid_indices[start:start + args.batch_series]
            df_list, xts_list, yts_list, syms = [], [], [], []
            for si in chunk:
                df_list.append(pd.DataFrame({f: panels[f][ws:idx + 1, si] for f in FEATURES}, index=x_ts))
                xts_list.append(x_ts)
                yts_list.append(y_ts)
                syms.append(all_symbols[si])
            preds = predictor.predict_batch(
                df_list, xts_list, yts_list, args.pred_len,
                T=args.temperature, top_k=args.top_k_sampling,
                top_p=args.top_p, sample_count=args.sample_count, verbose=False,
            )
            for si, sym, pdf in zip(chunk, syms, preds):
                lc = float(panels["close"][idx, si])
                if args.score_mode == "mean":
                    sc = float(pdf["close"].mean() / max(lc, 1e-6) - 1.0)
                else:
                    sc = float(pdf["close"].iloc[-1] / max(lc, 1e-6) - 1.0)
                scores.append((sym, sc))

        if not scores:
            continue

        # Weight aggregation
        sdf = pd.DataFrame(scores, columns=["symbol", "score"])
        wd = weights_by_date.get(signal_date, {})
        sdf["weight_raw"] = sdf["symbol"].map(wd).fillna(0.0).astype(float)
        tw = sdf["weight_raw"].sum()
        if tw > 0:
            sdf["weight"] = sdf["weight_raw"] / tw
            coverage = float((sdf["weight_raw"] > 0).mean())
        else:
            sdf["weight"] = 1.0 / len(sdf)
            coverage = 0.0

        weighted_signal = float((sdf["score"] * sdf["weight"]).sum())

        # Binary direction: long if positive, short if negative
        direction = 1 if weighted_signal > 0 else -1

        # Benchmark return (HS300 index open-to-open)
        benchmark_ret = float(bench_open.loc[exit_open_date] / bench_open.loc[trade_open_date] - 1.0)

        # Portfolio return = direction * benchmark_ret
        gross_ret = direction * benchmark_ret

        # Transaction cost: if direction changed, pay round-trip cost
        prev_direction = records[-1]["direction"] if records else 0
        turnover = abs(direction - prev_direction)  # 0 or 2
        cost = turnover * COST_BPS_PER_SIDE / 10000.0
        net_ret = gross_ret - cost

        records.append({
            "signal_date": signal_date,
            "trade_open_date": trade_open_date,
            "exit_open_date": exit_open_date,
            "direction": direction,
            "weighted_signal": weighted_signal,
            "benchmark_return": benchmark_ret,
            "gross_return": gross_ret,
            "cost": cost,
            "net_return": net_ret,
            "candidate_count": len(sdf),
            "weight_coverage": coverage,
        })

        if len(records) % 20 == 0:
            print(f"  {signal_date.strftime('%Y-%m-%d')} | dir={direction:+d} | signal={weighted_signal:+.6f} | bench={benchmark_ret:+.4f} | net={net_ret:+.4f}")

    if not records:
        raise RuntimeError("No valid signals generated.")

    # Build result DataFrame
    result_df = pd.DataFrame(records)
    result_df["cum_net"] = (1 + result_df["net_return"]).cumprod() - 1
    result_df["cum_gross"] = (1 + result_df["gross_return"]).cumprod() - 1
    result_df["cum_benchmark"] = (1 + result_df["benchmark_return"]).cumprod() - 1

    # Split into train / test
    train_df = result_df[result_df["signal_date"] < split_date]
    test_df = result_df[result_df["signal_date"] >= split_date]

    # Compute summary
    summary = {
        "strategy": "hs300_longshort_binary",
        "cost_model": "futures_if",
        "cost_bps_per_side": COST_BPS_PER_SIDE,
        "normalization_mode": norm_mode,
        "lookback": args.lookback,
        "pred_len": args.pred_len,
        "score_mode": args.score_mode,
        "eval_start": args.eval_start,
        "eval_end": args.eval_end,
        "split_date": args.split_date,
        "model_path": args.model_path,
    }

    # Overall metrics
    summary.update(segment_metrics(result_df["net_return"], result_df["benchmark_return"], "all_"))
    summary.update(direction_split_metrics(result_df, "all_"))

    # Train metrics
    if not train_df.empty:
        summary.update(segment_metrics(train_df["net_return"], train_df["benchmark_return"], "train_"))
        summary.update(direction_split_metrics(train_df, "train_"))

    # Test metrics
    if not test_df.empty:
        summary.update(segment_metrics(test_df["net_return"], test_df["benchmark_return"], "test_"))
        summary.update(direction_split_metrics(test_df, "test_"))

    # Save
    tag = f"_{args.run_tag}" if args.run_tag else ""
    csv_path = output_dir / f"hs300_longshort_lb{args.lookback}_pd{args.pred_len}{tag}.csv"
    json_path = output_dir / f"hs300_longshort_lb{args.lookback}_pd{args.pred_len}{tag}_summary.json"
    result_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # Print summary
    print("\n" + "=" * 70)
    print("HS300 LONG-SHORT BACKTEST SUMMARY")
    print("=" * 70)
    for period, prefix in [("ALL", "all_"), ("TRAIN", "train_"), ("TEST", "test_")]:
        key = f"{prefix}days"
        if key not in summary:
            continue
        print(f"\n--- {period} ({summary[key]} days) ---")
        print(f"  Net Sharpe:      {summary.get(f'{prefix}net_sharpe', 'N/A'):.4f}")
        print(f"  Bench Sharpe:    {summary.get(f'{prefix}bench_sharpe', 'N/A'):.4f}")
        print(f"  Total Return:    {summary.get(f'{prefix}total_return', 0):.4%}")
        print(f"  Annualized:      {summary.get(f'{prefix}annualized_return', 0):.4%}")
        print(f"  Max Drawdown:    {summary.get(f'{prefix}max_drawdown', 0):.4%}")
        print(f"  Win Rate:        {summary.get(f'{prefix}win_rate', 0):.4%}")
        print(f"  Avg |Return|:    {summary.get(f'{prefix}avg_abs_return', 0):.6f}")
        print(f"  Baseline Daily:  {summary.get(f'{prefix}baseline_daily', 0):.6f} (E[|r|]*60%)")
        print(f"  Actual Daily:    {summary.get(f'{prefix}actual_daily', 0):.6f}")
        print(f"  Actual/Baseline: {summary.get(f'{prefix}actual_vs_baseline', 0):.4f}")
        print(f"  Profit Factor:   {summary.get(f'{prefix}profit_factor', 0):.4f}")
        if f"{prefix}long_days" in summary:
            print(f"  Long:  {summary[f'{prefix}long_days']} days, WR={summary[f'{prefix}long_win_rate']:.4%}, avg={summary[f'{prefix}long_avg_return']:.6f}")
        if f"{prefix}short_days" in summary:
            print(f"  Short: {summary[f'{prefix}short_days']} days, WR={summary[f'{prefix}short_win_rate']:.4%}, avg={summary[f'{prefix}short_avg_return']:.6f}")

    print(f"\nSaved to {csv_path}")
    print(f"Summary: {json_path}")


if __name__ == "__main__":
    main()
