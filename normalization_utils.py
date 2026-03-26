from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

DEFAULT_NORMALIZATION_MODE = 'history_zscore'
SUPPORTED_NORMALIZATION_MODES = (
    'history_zscore',
    'ema_std',
    'last_close_ratio',
    'history_robust',
    'log_return',
)
ROBUST_SCALE = 1.4826
DEFAULT_EPS = 1e-5
DEFAULT_CLOSE_IDX = 3
DEFAULT_GEO_IDX = (4, 5)


def ensure_supported_normalization_mode(mode: str | None) -> str:
    resolved = mode or DEFAULT_NORMALIZATION_MODE
    if resolved not in SUPPORTED_NORMALIZATION_MODES:
        raise ValueError(
            f'Unsupported normalization_mode={resolved}. Supported: {SUPPORTED_NORMALIZATION_MODES}'
        )
    return resolved


def _resolve_indices(
    feat_dim: int,
    arithmetic_feature_idx=None,
    geometric_feature_idx=None,
):
    if geometric_feature_idx is None:
        geometric_feature_idx = [idx for idx in DEFAULT_GEO_IDX if idx < feat_dim]
    geo_idx = np.asarray(list(geometric_feature_idx), dtype=np.int64)
    if arithmetic_feature_idx is None:
        arithmetic_feature_idx = [idx for idx in range(feat_dim) if idx not in set(geo_idx.tolist())]
    arith_idx = np.asarray(list(arithmetic_feature_idx), dtype=np.int64)
    return arith_idx, geo_idx


def _np_safe_scale(scale: np.ndarray, eps: float) -> np.ndarray:
    scale = np.asarray(scale, dtype=np.float32)
    safe = np.where(np.abs(scale) < eps, 1.0, scale)
    return safe.astype(np.float32)


def _torch_safe_scale(scale: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.where(scale.abs() < eps, torch.ones_like(scale), scale)


def _ema_last_np(values: np.ndarray) -> np.ndarray:
    if values.shape[0] == 0:
        return np.zeros(values.shape[1], dtype=np.float32)
    alpha = 2.0 / (values.shape[0] + 1.0)
    ema = values[0].astype(np.float32, copy=True)
    for row in values[1:]:
        ema = alpha * row + (1.0 - alpha) * ema
    return ema.astype(np.float32)


def _ema_last_torch(values: torch.Tensor) -> torch.Tensor:
    if values.size(0) == 0:
        return torch.zeros(values.size(1), dtype=values.dtype, device=values.device)
    alpha = 2.0 / (values.size(0) + 1.0)
    ema = values[0]
    for row_idx in range(1, values.size(0)):
        ema = alpha * values[row_idx] + (1.0 - alpha) * ema
    return ema


def _mad_np(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    scale = np.median(np.abs(values - center), axis=0) * ROBUST_SCALE
    return center.astype(np.float32), scale.astype(np.float32)


def _mad_torch(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    center = values.median(dim=0).values
    scale = (values - center).abs().median(dim=0).values * ROBUST_SCALE
    return center, scale


def build_normalization_params_numpy(
    full_raw: np.ndarray,
    history_len: int,
    mode: str = DEFAULT_NORMALIZATION_MODE,
    arithmetic_feature_idx=None,
    geometric_feature_idx=None,
    close_idx: int = DEFAULT_CLOSE_IDX,
    eps: float = DEFAULT_EPS,
) -> dict[str, np.ndarray]:
    mode = ensure_supported_normalization_mode(mode)
    feat_dim = full_raw.shape[1]
    arith_idx, geo_idx = _resolve_indices(feat_dim, arithmetic_feature_idx, geometric_feature_idx)
    history_raw = full_raw[:history_len]

    arith_center = np.zeros(feat_dim, dtype=np.float32)
    arith_scale = np.ones(feat_dim, dtype=np.float32)
    geo_center = np.zeros(feat_dim, dtype=np.float32)
    geo_scale = np.ones(feat_dim, dtype=np.float32)
    geo_mask = np.zeros(feat_dim, dtype=np.bool_)

    if arith_idx.size > 0:
        arith_hist = history_raw[:, arith_idx]
        if mode == 'history_zscore':
            center = np.mean(arith_hist, axis=0)
            scale = np.std(arith_hist, axis=0)
        elif mode == 'ema_std':
            center = _ema_last_np(arith_hist)
            scale = np.std(arith_hist, axis=0)
        elif mode == 'last_close_ratio':
            anchor = max(float(history_raw[-1, close_idx]), eps)
            center = np.full(arith_idx.shape[0], anchor, dtype=np.float32)
            scale = np.full(arith_idx.shape[0], anchor, dtype=np.float32)
        elif mode == 'log_return':
            anchor = max(float(history_raw[-1, close_idx]), eps)
            center = np.full(arith_idx.shape[0], np.log(anchor), dtype=np.float32)
            scale = np.ones(arith_idx.shape[0], dtype=np.float32)
        else:
            center, scale = _mad_np(arith_hist)
        arith_center[arith_idx] = np.asarray(center, dtype=np.float32)
        arith_scale[arith_idx] = _np_safe_scale(scale, eps)

    if geo_idx.size > 0:
        geo_hist = np.clip(history_raw[:, geo_idx], a_min=0.0, a_max=None)
        geo_hist_log = np.log1p(geo_hist)
        if mode == 'history_robust':
            center, scale = _mad_np(geo_hist_log)
        elif mode == 'ema_std':
            center = _ema_last_np(geo_hist_log)
            scale = np.std(geo_hist_log, axis=0)
        elif mode == 'last_close_ratio':
            center = geo_hist_log[-1]
            scale = np.std(geo_hist_log, axis=0)
        elif mode == 'log_return':
            center = geo_hist_log[-1]
            scale = np.ones(len(geo_idx), dtype=np.float32)
        else:
            center = np.mean(geo_hist_log, axis=0)
            scale = np.std(geo_hist_log, axis=0)
        geo_center[geo_idx] = np.asarray(center, dtype=np.float32)
        geo_scale[geo_idx] = _np_safe_scale(scale, eps)
        geo_mask[geo_idx] = True

    return {
        'arith_center': arith_center,
        'arith_scale': arith_scale,
        'geo_center': geo_center,
        'geo_scale': geo_scale,
        'geo_feature_mask': geo_mask,
    }


def build_normalization_params_torch(
    full_raw: torch.Tensor,
    history_len: int,
    mode: str = DEFAULT_NORMALIZATION_MODE,
    arithmetic_feature_idx=None,
    geometric_feature_idx=None,
    close_idx: int = DEFAULT_CLOSE_IDX,
    eps: float = DEFAULT_EPS,
) -> dict[str, torch.Tensor]:
    mode = ensure_supported_normalization_mode(mode)
    feat_dim = full_raw.size(-1)
    arith_idx_np, geo_idx_np = _resolve_indices(feat_dim, arithmetic_feature_idx, geometric_feature_idx)
    history_raw = full_raw[:history_len]

    arith_center = torch.zeros(feat_dim, dtype=full_raw.dtype, device=full_raw.device)
    arith_scale = torch.ones(feat_dim, dtype=full_raw.dtype, device=full_raw.device)
    geo_center = torch.zeros(feat_dim, dtype=full_raw.dtype, device=full_raw.device)
    geo_scale = torch.ones(feat_dim, dtype=full_raw.dtype, device=full_raw.device)
    geo_mask = torch.zeros(feat_dim, dtype=torch.bool, device=full_raw.device)

    if arith_idx_np.size > 0:
        arith_idx = torch.as_tensor(arith_idx_np, dtype=torch.long, device=full_raw.device)
        arith_hist = history_raw.index_select(dim=1, index=arith_idx)
        if mode == 'history_zscore':
            center = arith_hist.mean(dim=0)
            scale = arith_hist.std(dim=0, unbiased=False)
        elif mode == 'ema_std':
            center = _ema_last_torch(arith_hist)
            scale = arith_hist.std(dim=0, unbiased=False)
        elif mode == 'last_close_ratio':
            anchor = history_raw[-1, close_idx].clamp_min(eps)
            center = torch.full((arith_idx.numel(),), anchor.item(), dtype=full_raw.dtype, device=full_raw.device)
            scale = torch.full((arith_idx.numel(),), anchor.item(), dtype=full_raw.dtype, device=full_raw.device)
        elif mode == 'log_return':
            anchor = history_raw[-1, close_idx].clamp_min(eps)
            center = torch.full((arith_idx.numel(),), anchor.log().item(), dtype=full_raw.dtype, device=full_raw.device)
            scale = torch.ones(arith_idx.numel(), dtype=full_raw.dtype, device=full_raw.device)
        else:
            center, scale = _mad_torch(arith_hist)
        arith_center.index_copy_(0, arith_idx, center)
        arith_scale.index_copy_(0, arith_idx, _torch_safe_scale(scale, eps))

    if geo_idx_np.size > 0:
        geo_idx = torch.as_tensor(geo_idx_np, dtype=torch.long, device=full_raw.device)
        geo_hist = history_raw.index_select(dim=1, index=geo_idx).clamp_min(0.0)
        geo_hist_log = torch.log1p(geo_hist)
        if mode == 'history_robust':
            center, scale = _mad_torch(geo_hist_log)
        elif mode == 'ema_std':
            center = _ema_last_torch(geo_hist_log)
            scale = geo_hist_log.std(dim=0, unbiased=False)
        elif mode == 'last_close_ratio':
            center = geo_hist_log[-1]
            scale = geo_hist_log.std(dim=0, unbiased=False)
        elif mode == 'log_return':
            center = geo_hist_log[-1]
            scale = torch.ones(geo_idx.numel(), dtype=full_raw.dtype, device=full_raw.device)
        else:
            center = geo_hist_log.mean(dim=0)
            scale = geo_hist_log.std(dim=0, unbiased=False)
        geo_center.index_copy_(0, geo_idx, center)
        geo_scale.index_copy_(0, geo_idx, _torch_safe_scale(scale, eps))
        geo_mask.index_fill_(0, geo_idx, True)

    return {
        'arith_center': arith_center,
        'arith_scale': arith_scale,
        'geo_center': geo_center,
        'geo_scale': geo_scale,
        'geo_feature_mask': geo_mask,
    }


def apply_normalization_numpy(
    full_raw: np.ndarray,
    params: dict[str, np.ndarray],
    clip: float,
    mode: str | None = None,
) -> np.ndarray:
    feat_dim = full_raw.shape[1]
    all_idx = np.arange(feat_dim, dtype=np.int64)
    geo_mask = params['geo_feature_mask'].astype(bool)
    geo_idx = all_idx[geo_mask]
    arith_idx = all_idx[~geo_mask]
    full_norm = np.zeros_like(full_raw, dtype=np.float32)

    if arith_idx.size > 0:
        if mode == 'log_return':
            log_x = np.log(np.clip(full_raw[:, arith_idx], a_min=DEFAULT_EPS, a_max=None))
            full_norm[:, arith_idx] = (
                log_x - params['arith_center'][arith_idx]
            ) / (params['arith_scale'][arith_idx] + DEFAULT_EPS)
        else:
            full_norm[:, arith_idx] = (
                full_raw[:, arith_idx] - params['arith_center'][arith_idx]
            ) / (params['arith_scale'][arith_idx] + DEFAULT_EPS)
    if geo_idx.size > 0:
        geo_full = np.clip(full_raw[:, geo_idx], a_min=0.0, a_max=None)
        geo_full_log = np.log1p(geo_full)
        full_norm[:, geo_idx] = (
            geo_full_log - params['geo_center'][geo_idx]
        ) / (params['geo_scale'][geo_idx] + DEFAULT_EPS)
    return np.clip(full_norm, -clip, clip)


def apply_normalization_torch(
    full_raw: torch.Tensor,
    params: dict[str, torch.Tensor],
    clip: float,
    mode: str | None = None,
) -> torch.Tensor:
    feat_dim = full_raw.size(-1)
    all_idx = torch.arange(feat_dim, device=full_raw.device)
    geo_mask = params['geo_feature_mask'].bool()
    geo_idx = all_idx[geo_mask]
    arith_idx = all_idx[~geo_mask]
    full_norm = torch.zeros_like(full_raw)

    if arith_idx.numel() > 0:
        if mode == 'log_return':
            log_x = torch.log(full_raw[:, arith_idx].clamp_min(DEFAULT_EPS))
            full_norm[:, arith_idx] = (
                log_x - params['arith_center'][arith_idx]
            ) / (params['arith_scale'][arith_idx] + DEFAULT_EPS)
        else:
            full_norm[:, arith_idx] = (
                full_raw[:, arith_idx] - params['arith_center'][arith_idx]
            ) / (params['arith_scale'][arith_idx] + DEFAULT_EPS)
    if geo_idx.numel() > 0:
        geo_full = full_raw[:, geo_idx].clamp_min(0.0)
        geo_full_log = torch.log1p(geo_full)
        full_norm[:, geo_idx] = (
            geo_full_log - params['geo_center'][geo_idx]
        ) / (params['geo_scale'][geo_idx] + DEFAULT_EPS)
    return torch.clamp(full_norm, -clip, clip)


def normalize_with_history_numpy(
    full_raw: np.ndarray,
    history_len: int,
    clip: float,
    mode: str = DEFAULT_NORMALIZATION_MODE,
    arithmetic_feature_idx=None,
    geometric_feature_idx=None,
    close_idx: int = DEFAULT_CLOSE_IDX,
    eps: float = DEFAULT_EPS,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    params = build_normalization_params_numpy(
        full_raw=full_raw,
        history_len=history_len,
        mode=mode,
        arithmetic_feature_idx=arithmetic_feature_idx,
        geometric_feature_idx=geometric_feature_idx,
        close_idx=close_idx,
        eps=eps,
    )
    return apply_normalization_numpy(full_raw, params, clip, mode=mode), params


def normalize_with_history_torch(
    full_raw: torch.Tensor,
    history_len: int,
    clip: float,
    mode: str = DEFAULT_NORMALIZATION_MODE,
    arithmetic_feature_idx=None,
    geometric_feature_idx=None,
    close_idx: int = DEFAULT_CLOSE_IDX,
    eps: float = DEFAULT_EPS,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    params = build_normalization_params_torch(
        full_raw=full_raw,
        history_len=history_len,
        mode=mode,
        arithmetic_feature_idx=arithmetic_feature_idx,
        geometric_feature_idx=geometric_feature_idx,
        close_idx=close_idx,
        eps=eps,
    )
    return apply_normalization_torch(full_raw, params, clip, mode=mode), params


def denormalize_predictions_numpy(preds_norm: np.ndarray, params: dict[str, np.ndarray], mode: str | None = None) -> np.ndarray:
    feat_dim = preds_norm.shape[-1]
    all_idx = np.arange(feat_dim, dtype=np.int64)
    geo_mask = params['geo_feature_mask'].astype(bool)
    geo_idx = all_idx[geo_mask]
    arith_idx = all_idx[~geo_mask]
    preds_raw = np.empty_like(preds_norm, dtype=np.float32)

    if arith_idx.size > 0:
        raw_arith = (
            preds_norm[:, arith_idx] * (params['arith_scale'][arith_idx] + DEFAULT_EPS)
            + params['arith_center'][arith_idx]
        )
        if mode == 'log_return':
            preds_raw[:, arith_idx] = np.exp(raw_arith)
        else:
            preds_raw[:, arith_idx] = raw_arith
    if geo_idx.size > 0:
        pred_log = (
            preds_norm[:, geo_idx] * (params['geo_scale'][geo_idx] + DEFAULT_EPS)
            + params['geo_center'][geo_idx]
        )
        preds_raw[:, geo_idx] = np.expm1(pred_log).clip(min=0.0)
    return preds_raw


def denormalize_predictions_torch(
    preds_norm: torch.Tensor,
    arith_center: torch.Tensor,
    arith_scale: torch.Tensor,
    geo_center: torch.Tensor,
    geo_scale: torch.Tensor,
    geo_feature_mask: torch.Tensor,
    eps: float = DEFAULT_EPS,
    mode: str | None = None,
) -> torch.Tensor:
    feat_dim = preds_norm.size(-1)
    all_idx = torch.arange(feat_dim, device=preds_norm.device)
    geo_mask = geo_feature_mask.bool()
    geo_idx = all_idx[geo_mask]
    arith_idx = all_idx[~geo_mask]
    preds_raw = torch.empty_like(preds_norm)

    if arith_idx.numel() > 0:
        raw_arith = (
            preds_norm[:, :, arith_idx] * (arith_scale[:, None, arith_idx] + eps)
            + arith_center[:, None, arith_idx]
        )
        if mode == 'log_return':
            preds_raw[:, :, arith_idx] = torch.exp(raw_arith)
        else:
            preds_raw[:, :, arith_idx] = raw_arith
    if geo_idx.numel() > 0:
        pred_log = (
            preds_norm[:, :, geo_idx] * (geo_scale[:, None, geo_idx] + eps)
            + geo_center[:, None, geo_idx]
        )
        preds_raw[:, :, geo_idx] = torch.expm1(pred_log).clamp_min(0.0)
    return preds_raw


def save_normalization_metadata(output_dir: str | Path, mode: str) -> None:
    mode = ensure_supported_normalization_mode(mode)
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / 'normalization_config.json').write_text(
        json.dumps({'normalization_mode': mode}, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )


def load_normalization_mode(model_path: str | Path, fallback: str = DEFAULT_NORMALIZATION_MODE) -> str:
    path = Path(model_path)
    meta = path / 'normalization_config.json'
    if not meta.exists():
        return ensure_supported_normalization_mode(fallback)
    payload = json.loads(meta.read_text(encoding='utf-8'))
    return ensure_supported_normalization_mode(payload.get('normalization_mode', fallback))
