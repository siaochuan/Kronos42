import argparse
import json
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.append("../")
from model import Kronos, KronosTokenizer

from config_loader import CustomFinetuneConfig
from finetune_base_model import (
    CustomKlineDataset,
    EVIDENTIAL_TARGET_DIM,
    EvidentialHead,
    compute_evidential_objective,
    compute_future_token_loss,
    compute_rollout_metrics,
    split_forecast_tokens,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_loader(config: CustomFinetuneConfig, split: str) -> Tuple[DataLoader, CustomKlineDataset]:
    dataset = CustomKlineDataset(
        data_path=config.data_path,
        data_type=split,
        lookback_window=config.lookback_window,
        predict_window=config.predict_window,
        clip=config.clip,
        seed=config.seed + {"train": 0, "val": 1, "test": 2}[split],
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
    )
    dataset.set_epoch_seed(0)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return loader, dataset


def load_evidential_head(model_dir: str, model_dim: int, device: torch.device) -> Optional[EvidentialHead]:
    head_path = os.path.join(model_dir, "evidential_head.pt")
    if not os.path.exists(head_path):
        return None

    head_cfg_path = os.path.join(model_dir, "evidential_head_config.json")
    output_dim = EVIDENTIAL_TARGET_DIM
    if os.path.exists(head_cfg_path):
        with open(head_cfg_path, "r", encoding="utf-8") as f:
            head_cfg = json.load(f)
        output_dim = int(head_cfg.get("output_dim", output_dim))

    head = EvidentialHead(model_dim, output_dim).to(device)
    state_dict = torch.load(head_path, map_location=device)
    head.load_state_dict(state_dict)
    head.eval()
    return head


def evaluate_split(
    model: Kronos,
    tokenizer: KronosTokenizer,
    evidential_head: Optional[EvidentialHead],
    loader: DataLoader,
    config: CustomFinetuneConfig,
    device: torch.device,
    lambda_reg: float,
    lambda_cov: float,
) -> Dict[str, float]:
    metrics = {
        "total_loss_sum": 0.0,
        "token_loss_sum": 0.0,
        "s1_loss_sum": 0.0,
        "s2_loss_sum": 0.0,
        "evidential_loss_sum": 0.0,
        "coverage_loss_sum": 0.0,
        "picp_sum": 0.0,
        "evidential_mse_sum": 0.0,
        "batches": 0,
        "samples": 0,
    }

    model.eval()
    if evidential_head is not None:
        evidential_head.eval()

    with torch.no_grad():
        rollout_overall_mae_sum = 0.0
        rollout_overall_mse_sum = 0.0
        rollout_close_mae_sum = 0.0
        rollout_close_mse_sum = 0.0
        rollout_point_count = 0
        rollout_close_point_count = 0

        for batch in loader:
            batch_x = batch["full_seq"].to(device, non_blocking=True)
            batch_x_stamp = batch["full_stamp"].to(device, non_blocking=True)

            token_in, token_out, stamp_in = split_forecast_tokens(batch_x, batch_x_stamp, tokenizer)

            if evidential_head is not None:
                s1_logits, s2_logits, hidden_states = model(
                    token_in[0],
                    token_in[1],
                    stamp_in,
                    use_teacher_forcing=True,
                    s1_targets=token_out[0],
                    return_context=True,
                )
            else:
                s1_logits, s2_logits = model(
                    token_in[0],
                    token_in[1],
                    stamp_in,
                    use_teacher_forcing=True,
                    s1_targets=token_out[0],
                )
                hidden_states = None

            token_loss, s1_loss, s2_loss = compute_future_token_loss(
                model, s1_logits, s2_logits, token_out, config.lookback_window
            )
            total_loss = token_loss
            evidential_loss_value = torch.zeros((), device=device)
            coverage_loss_value = torch.zeros((), device=device)
            picp_value = torch.zeros((), device=device)
            evidential_mse = torch.zeros((), device=device)

            if evidential_head is not None:
                forecast_start = config.lookback_window - 1
                evidential_target = batch["future_raw"].to(device, non_blocking=True)[:, :, :EVIDENTIAL_TARGET_DIM]
                evidential_loss_value, evidential_metrics = compute_evidential_objective(
                    evidential_head,
                    hidden_states[:, forecast_start:, :],
                    evidential_target,
                    lambda_reg,
                    lambda_cov,
                )
                mu, _, _, _ = evidential_head(hidden_states[:, forecast_start:, :])
                coverage_loss_value = evidential_metrics["coverage"]
                picp_value = evidential_metrics["picp"]
                evidential_mse = F.mse_loss(mu, evidential_target)
                total_loss = total_loss + evidential_loss_value

            batch_size = batch_x.size(0)
            metrics["total_loss_sum"] += total_loss.item() * batch_size
            metrics["token_loss_sum"] += token_loss.item() * batch_size
            metrics["s1_loss_sum"] += s1_loss.item() * batch_size
            metrics["s2_loss_sum"] += s2_loss.item() * batch_size
            metrics["evidential_loss_sum"] += evidential_loss_value.item() * batch_size
            metrics["coverage_loss_sum"] += coverage_loss_value.item() * batch_size
            metrics["picp_sum"] += picp_value.item() * batch_size
            metrics["evidential_mse_sum"] += evidential_mse.item() * batch_size
            metrics["batches"] += 1
            metrics["samples"] += batch_size

            rollout_metrics = compute_rollout_metrics(model, tokenizer, batch, config, device)
            rollout_overall_mae_sum += rollout_metrics["overall_mae_sum"]
            rollout_overall_mse_sum += rollout_metrics["overall_mse_sum"]
            rollout_close_mae_sum += rollout_metrics["close_mae_sum"]
            rollout_close_mse_sum += rollout_metrics["close_mse_sum"]
            rollout_point_count += rollout_metrics["point_count"]
            rollout_close_point_count += rollout_metrics["close_point_count"]

    denom = max(1, metrics["samples"])
    return {
        "loss": metrics["total_loss_sum"] / denom,
        "token_loss": metrics["token_loss_sum"] / denom,
        "s1_loss": metrics["s1_loss_sum"] / denom,
        "s2_loss": metrics["s2_loss_sum"] / denom,
        "evidential_loss": metrics["evidential_loss_sum"] / denom,
        "coverage_loss": metrics["coverage_loss_sum"] / denom,
        "picp": metrics["picp_sum"] / denom,
        "evidential_mse": metrics["evidential_mse_sum"] / denom,
        "rollout_overall_mae": rollout_overall_mae_sum / max(1, rollout_point_count),
        "rollout_overall_mse": rollout_overall_mse_sum / max(1, rollout_point_count),
        "rollout_close_mae": rollout_close_mae_sum / max(1, rollout_close_point_count),
        "rollout_close_mse": rollout_close_mse_sum / max(1, rollout_close_point_count),
        "batches": metrics["batches"],
        "samples": metrics["samples"],
    }


def resolve_output_path(config: CustomFinetuneConfig, explicit_output: Optional[str]) -> str:
    if explicit_output:
        return explicit_output
    return os.path.join(config.base_save_path, "evaluation_summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Kronos basemodel on val/test splits.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--model-dir", default=None, help="Override best_model directory.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test"],
        choices=["train", "val", "test"],
        help="Dataset splits to evaluate.",
    )
    parser.add_argument("--device", default=None, help="Explicit device, e.g. cuda:0 or cpu.")
    parser.add_argument("--output", default=None, help="Optional explicit output json path.")
    args = parser.parse_args()

    config = CustomFinetuneConfig(args.config)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(config.seed)

    model_dir = args.model_dir or config.basemodel_best_model_path
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Best model directory not found: {model_dir}")

    tokenizer = KronosTokenizer.from_pretrained(config.finetuned_tokenizer_path).to(device)
    tokenizer.eval()
    model = Kronos.from_pretrained(model_dir).to(device)
    model.eval()
    evidential_head = load_evidential_head(model_dir, model.d_model, device)

    results = {
        "experiment": {
            "exp_name": config.exp_name,
            "config_path": os.path.abspath(args.config),
            "model_dir": os.path.abspath(model_dir),
            "device": str(device),
            "use_evidential_config": bool(config.use_evidential),
            "evidential_head_present": evidential_head is not None,
            "warmup_ratio": float(config.warmup_ratio),
            "lambda_reg": float(config.lambda_reg),
            "lambda_cov": float(config.lambda_cov),
            "batch_size": int(config.batch_size),
            "lookback_window": int(config.lookback_window),
            "predict_window": int(config.predict_window),
            "teacher_forcing_token_loss": True,
            "autoregressive_rollout_eval": True,
            "selection_metric": "rollout_close_mae",
        },
        "splits": {},
    }

    for split in args.splits:
        loader, _ = build_loader(config, split)
        results["splits"][split] = evaluate_split(
            model=model,
            tokenizer=tokenizer,
            evidential_head=evidential_head,
            loader=loader,
            config=config,
            device=device,
            lambda_reg=config.lambda_reg,
            lambda_cov=config.lambda_cov,
        )

    output_path = resolve_output_path(config, args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
