import os
import sys
import json
import time
import pickle
import random
import hashlib
import bisect
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from time import gmtime, strftime
import logging
from logging.handlers import RotatingFileHandler
import datetime
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.append('../')
from model import Kronos, KronosTokenizer, KronosPredictor
from model.kronos import auto_regressive_inference
from config_loader import CustomFinetuneConfig
from normalization_utils import normalize_with_history_numpy, normalize_with_history_torch, save_normalization_metadata

EVIDENTIAL_EPS = 1e-6
EVIDENTIAL_TARGET_DIM = 4
EVIDENTIAL_TARGET_PICP = 0.95
EVIDENTIAL_INTERVAL_Z = 1.96
EVIDENTIAL_SHARPNESS = 50.0


class CustomKlineDataset(Dataset):
    
    def __init__(self, data_path, data_type='train', lookback_window=90, predict_window=10, 
                 clip=5.0, seed=100, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
                 symbol_col='order_book_id', max_samples=None, normalization_mode='history_zscore',
                 normalization_epsilon=1e-5, cache_device=None):
        self.data_path = data_path
        self.data_type = data_type
        self.lookback_window = lookback_window
        self.predict_window = predict_window
        self.window = lookback_window + predict_window
        self.clip = clip
        self.seed = seed
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.symbol_col = symbol_col
        self.max_samples = max_samples
        self.normalization_mode = normalization_mode
        self.normalization_epsilon = normalization_epsilon
        self.cache_device = self._resolve_cache_device(cache_device)
        
        self.feature_list = ['open', 'high', 'low', 'close', 'volume', 'amount']
        self.time_feature_list = ['minute', 'hour', 'weekday', 'day', 'month']
        self.geometric_feature_names = ['volume', 'amount']
        self.geometric_feature_idx = np.array(
            [self.feature_list.index(col) for col in self.geometric_feature_names if col in self.feature_list],
            dtype=np.int64,
        )
        self.arithmetic_feature_idx = np.array(
            [i for i in range(len(self.feature_list)) if i not in self.geometric_feature_idx],
            dtype=np.int64,
        )
        self.close_feature_idx = self.feature_list.index('close')
        self.feature_tensor = None
        self.time_tensor = None
        
        self.py_rng = random.Random(seed)
        self.configured_data_path = Path(self.data_path).expanduser()
        self.effective_data_path = self._resolve_effective_data_path()
        
        self._load_and_preprocess_data()
        self._materialize_device_cache()
        self._build_sample_indices()
        self.n_samples = len(self.sample_start_indices)

        print(f"[{data_type.upper()}] Available samples: {self.n_samples}")

    def _resolve_effective_data_path(self):
        configured = self.configured_data_path
        if configured.suffix.lower() == '.csv':
            parquet_candidate = configured.with_suffix('.parquet')
            if parquet_candidate.exists():
                print(f"Found parquet sidecar for {configured.name}, using {parquet_candidate.name} instead of CSV")
                return parquet_candidate
        return configured

    def _sample_index_cache_path(self):
        data_path = self.effective_data_path
        cache_dir = data_path.parent / '.kronos_index_cache'
        cache_dir.mkdir(parents=True, exist_ok=True)
        stat = data_path.stat()
        signature = {
            'data_path': str(data_path.resolve()),
            'file_size': stat.st_size,
            'file_mtime_ns': stat.st_mtime_ns,
            'data_type': self.data_type,
            'lookback_window': self.lookback_window,
            'predict_window': self.predict_window,
            'train_ratio': self.train_ratio,
            'val_ratio': self.val_ratio,
            'test_ratio': self.test_ratio,
            'seed': self.seed,
            'symbol_col': self.symbol_col,
            'max_samples': self.max_samples,
        }
        digest = hashlib.sha1(json.dumps(signature, sort_keys=True).encode('utf-8')).hexdigest()[:16]
        return cache_dir / f"{data_path.stem}.{self.data_type}.lb{self.lookback_window}.pd{self.predict_window}.{digest}.pkl"

    def _report_sample_index_range(self):
        if not self.sample_start_indices:
            print(f"[{self.data_type.upper()}] No valid samples.")
            return
        first_start = self.sample_start_indices[0]
        last_start = self.sample_start_indices[-1]
        first_target_start = first_start + self.lookback_window
        last_target_end = last_start + self.window - 1
        print(
            f"[{self.data_type.upper()}] Forecast target time range: "
            f"{self.timestamps.iloc[first_target_start]} to {self.timestamps.iloc[last_target_end]}"
        )

    def _load_cached_sample_indices(self):
        cache_path = self._sample_index_cache_path()
        if not cache_path.exists():
            return False
        try:
            payload = pickle.loads(cache_path.read_bytes())
        except Exception as exc:
            print(f"[{self.data_type.upper()}] Failed to load cache {cache_path}: {exc}")
            return False
        self.sample_start_indices = payload.get('sample_start_indices', [])
        print(f"[{self.data_type.upper()}] Loaded sample index cache: {cache_path}")
        self._report_sample_index_range()
        return True

    def _save_cached_sample_indices(self):
        cache_path = self._sample_index_cache_path()
        payload = {
            'sample_start_indices': self.sample_start_indices,
            'created_at': time.time(),
            'data_path': str(self.effective_data_path),
        }
        cache_path.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        print(f"[{self.data_type.upper()}] Saved sample index cache: {cache_path}")

    def _load_and_preprocess_data(self):
        source_path = self.effective_data_path
        suffix = source_path.suffix.lower()
        if suffix == '.parquet':
            df = pd.read_parquet(source_path)
        elif suffix == '.csv':
            df = pd.read_csv(source_path)
        else:
            raise ValueError(f"Unsupported data file format: {source_path}")
        
        print(f"Loading training data from: {source_path}")
        df['timestamps'] = pd.to_datetime(df['timestamps'])
        self.has_symbol = self.symbol_col in df.columns
        if self.has_symbol:
            df = df.sort_values([self.symbol_col, 'timestamps']).reset_index(drop=True)
            self.symbol_series = df[self.symbol_col].astype(str).reset_index(drop=True)
        else:
            df = df.sort_values('timestamps').reset_index(drop=True)
            self.symbol_series = None
        
        self.timestamps = df['timestamps'].copy()
        
        df['minute'] = df['timestamps'].dt.minute
        df['hour'] = df['timestamps'].dt.hour
        df['weekday'] = df['timestamps'].dt.weekday
        df['day'] = df['timestamps'].dt.day
        df['month'] = df['timestamps'].dt.month
        
        self.data = df[self.feature_list + self.time_feature_list].copy()

        if self.data.isnull().any().any():
            print("Warning: Missing values found in data, performing forward fill")
            self.data = self.data.ffill()

        self.feature_data = self.data[self.feature_list].reset_index(drop=True)
        self.time_data = self.data[self.time_feature_list].reset_index(drop=True)
        self.total_length = len(self.data)

        print(f"Original data time range: {self.timestamps.min()} to {self.timestamps.max()}")
        print(f"Original data total length: {len(df)} records")
        if self.has_symbol:
            n_symbols = int(self.symbol_series.nunique())
            print(f"Detected symbols: {n_symbols} ({self.symbol_col})")

    def _resolve_cache_device(self, cache_device):
        if cache_device in (None, '', False):
            return None
        resolved = str(cache_device)
        if resolved.startswith('cuda') and not torch.cuda.is_available():
            print(f"[{self.data_type.upper()}] cache_device={resolved} requested but CUDA is unavailable; falling back to host memory")
            return None
        if resolved == 'mps' and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
            print(f"[{self.data_type.upper()}] cache_device={resolved} requested but MPS is unavailable; falling back to host memory")
            return None
        return resolved

    def _materialize_device_cache(self):
        if self.cache_device is None:
            return
        self.feature_tensor = torch.as_tensor(
            self.feature_data.to_numpy(dtype=np.float32, copy=True),
            dtype=torch.float32,
            device=self.cache_device,
        )
        self.time_tensor = torch.as_tensor(
            self.time_data.to_numpy(dtype=np.float32, copy=True),
            dtype=torch.float32,
            device=self.cache_device,
        )
        print(
            f"[{self.data_type.upper()}] Cached raw tensors on {self.cache_device}: "
            f"feature_shape={tuple(self.feature_tensor.shape)}, time_shape={tuple(self.time_tensor.shape)}"
        )

    def _split_boundaries(self):
        train_end = int(self.total_length * self.train_ratio)
        val_end = int(self.total_length * (self.train_ratio + self.val_ratio))
        return train_end, val_end

    def _split_start_range(self, seg_len):
        train_end = int(seg_len * self.train_ratio)
        val_end = int(seg_len * (self.train_ratio + self.val_ratio))
        max_start_local = seg_len - self.window

        if self.data_type == 'train':
            start_min_local = 0
            start_max_local = train_end - self.window
        elif self.data_type == 'val':
            start_min_local = train_end - self.lookback_window
            start_max_local = val_end - self.window
        elif self.data_type == 'test':
            start_min_local = val_end - self.lookback_window
            start_max_local = seg_len - self.window
        else:
            raise ValueError(f"Unsupported data_type: {self.data_type}")

        start_min_local = max(0, start_min_local)
        start_max_local = min(max_start_local, start_max_local)
        return start_min_local, start_max_local

    def _sample_multi_symbol_ranges(self, ranges, total_count):
        sample_count = min(int(self.max_samples), total_count)
        if sample_count <= 0:
            return []
        rng = random.Random(self.seed + {"train": 0, "val": 1, "test": 2}.get(self.data_type, 0))
        sampled_ordinals = sorted(rng.sample(range(total_count), sample_count))
        cumulative = []
        running = 0
        for abs_start, abs_end in ranges:
            running += (abs_end - abs_start + 1)
            cumulative.append(running)

        sampled_indices = []
        for ordinal in sampled_ordinals:
            range_idx = bisect.bisect_right(cumulative, ordinal)
            prev_total = cumulative[range_idx - 1] if range_idx > 0 else 0
            abs_start, _ = ranges[range_idx]
            sampled_indices.append(abs_start + (ordinal - prev_total))
        return sampled_indices

    def _build_sample_indices_multi_symbol(self):
        symbols = self.symbol_series.values
        segment_starts = [0]
        for i in range(1, len(symbols)):
            if symbols[i] != symbols[i - 1]:
                segment_starts.append(i)
        segment_starts.append(len(symbols))

        valid_ranges = []
        total_count = 0
        for seg_i in range(len(segment_starts) - 1):
            seg_start = segment_starts[seg_i]
            seg_end = segment_starts[seg_i + 1]
            seg_len = seg_end - seg_start
            if seg_len < self.window:
                continue

            start_min_local, start_max_local = self._split_start_range(seg_len)
            if start_max_local < start_min_local:
                continue

            abs_start = seg_start + start_min_local
            abs_end = seg_start + start_max_local
            valid_ranges.append((abs_start, abs_end))
            total_count += (abs_end - abs_start + 1)

        if total_count == 0:
            self.sample_start_indices = []
            print(f"[{self.data_type.upper()}] No valid samples across symbols.")
            return

        if self.max_samples is not None and self.max_samples > 0 and total_count > self.max_samples:
            self.sample_start_indices = self._sample_multi_symbol_ranges(valid_ranges, total_count)
            print(f"[{self.data_type.upper()}] Sampled {len(self.sample_start_indices)} windows from {total_count} possible windows across symbols.")
        else:
            indices = []
            for abs_start, abs_end in valid_ranges:
                indices.extend(range(abs_start, abs_end + 1))
            self.sample_start_indices = indices

        self._report_sample_index_range()

    def _build_sample_indices(self):
        if self._load_cached_sample_indices():
            return

        if self.has_symbol:
            self._build_sample_indices_multi_symbol()
        else:
            train_end, val_end = self._split_boundaries()
            max_start = self.total_length - self.window
            if max_start < 0:
                self.sample_start_indices = []
                return

            if self.data_type == 'train':
                start_min = 0
                start_max = train_end - self.window
                split_label = f"Training targets end at index {train_end}"
            elif self.data_type == 'val':
                start_min = train_end - self.lookback_window
                start_max = val_end - self.window
                split_label = f"Validation targets: [{train_end + 1}, {val_end}]"
            elif self.data_type == 'test':
                start_min = val_end - self.lookback_window
                start_max = self.total_length - self.window
                split_label = f"Test targets start at index {val_end + 1}"
            else:
                raise ValueError(f"Unsupported data_type: {self.data_type}")

            start_min = max(0, start_min)
            start_max = min(max_start, start_max)

            if start_max < start_min:
                self.sample_start_indices = []
                print(f"[{self.data_type.upper()}] No valid samples. {split_label}")
                return

            full_range = range(start_min, start_max + 1)
            total_count = len(full_range)
            if self.max_samples is not None and self.max_samples > 0 and total_count > self.max_samples:
                rng = random.Random(self.seed + {"train": 0, "val": 1, "test": 2}.get(self.data_type, 0))
                self.sample_start_indices = sorted(rng.sample(full_range, self.max_samples))
                print(f"[{self.data_type.upper()}] Sampled {len(self.sample_start_indices)} windows from {total_count} possible windows on full timeline.")
            else:
                self.sample_start_indices = list(full_range)
            print(f"[{self.data_type.upper()}] {split_label}")
            self._report_sample_index_range()

        if self.sample_start_indices:
            self._save_cached_sample_indices()
    
    def set_epoch_seed(self, epoch):
        epoch_seed = self.seed + epoch
        self.py_rng.seed(epoch_seed)
        self.current_epoch = epoch
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        if self.n_samples <= 0:
            raise ValueError("Data length insufficient to create samples")

        if self.data_type == 'train':
            epoch = getattr(self, 'current_epoch', 0)
            mapped_idx = (idx * 9973 + (epoch + 1) * 104729) % self.n_samples
        else:
            mapped_idx = idx % self.n_samples

        start_idx = self.sample_start_indices[mapped_idx]
        end_idx = start_idx + self.window

        if self.feature_tensor is not None and self.time_tensor is not None:
            full_raw = self.feature_tensor[start_idx:end_idx]
            full_stamp = self.time_tensor[start_idx:end_idx]
            full_norm, norm_params = normalize_with_history_torch(
                full_raw=full_raw,
                history_len=self.lookback_window,
                clip=self.clip,
                mode=self.normalization_mode,
                arithmetic_feature_idx=self.arithmetic_feature_idx,
                geometric_feature_idx=self.geometric_feature_idx,
                close_idx=self.close_feature_idx,
                eps=self.normalization_epsilon,
            )
            return {
                "full_seq": full_norm,
                "full_stamp": full_stamp,
                "history_seq": full_norm[:self.lookback_window],
                "history_stamp": full_stamp[:self.lookback_window],
                "future_seq": full_norm[self.lookback_window:],
                "future_stamp": full_stamp[self.lookback_window:],
                "future_raw": full_raw[self.lookback_window:],
                "history_mean": norm_params['arith_center'],
                "history_std": norm_params['arith_scale'],
                "history_log_mean": norm_params['geo_center'],
                "history_log_std": norm_params['geo_scale'],
                "geo_feature_mask": norm_params['geo_feature_mask'],
            }

        full_raw = self.feature_data.iloc[start_idx:end_idx].values.astype(np.float32)
        full_stamp = self.time_data.iloc[start_idx:end_idx].values.astype(np.float32)
        full_norm, norm_params = normalize_with_history_numpy(
            full_raw=full_raw,
            history_len=self.lookback_window,
            clip=self.clip,
            mode=self.normalization_mode,
            arithmetic_feature_idx=self.arithmetic_feature_idx,
            geometric_feature_idx=self.geometric_feature_idx,
            close_idx=self.close_feature_idx,
            eps=self.normalization_epsilon,
        )

        return {
            "full_seq": torch.from_numpy(full_norm),
            "full_stamp": torch.from_numpy(full_stamp),
            "history_seq": torch.from_numpy(full_norm[:self.lookback_window]),
            "history_stamp": torch.from_numpy(full_stamp[:self.lookback_window]),
            "future_seq": torch.from_numpy(full_norm[self.lookback_window:]),
            "future_stamp": torch.from_numpy(full_stamp[self.lookback_window:]),
            "future_raw": torch.from_numpy(full_raw[self.lookback_window:]),
            "history_mean": torch.from_numpy(norm_params['arith_center']),
            "history_std": torch.from_numpy(norm_params['arith_scale']),
            "history_log_mean": torch.from_numpy(norm_params['geo_center']),
            "history_log_std": torch.from_numpy(norm_params['geo_scale']),
            "geo_feature_mask": torch.from_numpy(norm_params['geo_feature_mask']),
        }


class EvidentialHead(nn.Module):
    
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.output_dim = output_dim
        self.proj = nn.Linear(input_dim, output_dim * 4)

    def forward(self, hidden_states):
        raw_mu, raw_lambda, raw_alpha, raw_beta = torch.chunk(self.proj(hidden_states), 4, dim=-1)
        mu = raw_mu
        lambd = F.softplus(raw_lambda) + EVIDENTIAL_EPS
        alpha = F.softplus(raw_alpha) + 1.0 + EVIDENTIAL_EPS
        beta = F.softplus(raw_beta) + EVIDENTIAL_EPS
        return mu, lambd, alpha, beta


def _evidence_scale(global_step, anneal_steps):
    return min(1.0, global_step / anneal_steps)


def evidential_loss(mu, lambd, alpha, beta, y_true, lambda_reg):
    pi = torch.tensor(np.pi, device=mu.device, dtype=mu.dtype)
    omega = 2.0 * beta * (1.0 + lambd)
    sqerr = (y_true - mu).pow(2)

    nll = (
        0.5 * torch.log(pi / lambd)
        - alpha * torch.log(omega)
        + (alpha + 0.5) * torch.log(lambd * sqerr + omega)
        + torch.lgamma(alpha)
        - torch.lgamma(alpha + 0.5)
    )
    reg = torch.abs(y_true - mu) * (2.0 * lambd + alpha)
    return (nll + lambda_reg * reg).mean()


def coverage_loss(mu, lambd, alpha, beta, y_true, target_picp=EVIDENTIAL_TARGET_PICP, sharpness=EVIDENTIAL_SHARPNESS):
    var = beta * (1.0 + lambd) / (lambd * (alpha - 1.0))
    std = torch.sqrt(var.clamp_min(EVIDENTIAL_EPS))
    ci_lower = mu - EVIDENTIAL_INTERVAL_Z * std
    ci_upper = mu + EVIDENTIAL_INTERVAL_Z * std

    soft_cover = torch.sigmoid(sharpness * (y_true - ci_lower)) * torch.sigmoid(sharpness * (ci_upper - y_true))
    picp = soft_cover.mean()
    return torch.abs(picp - target_picp), picp


def compute_evidential_objective(evidential_head, hidden_states, y_true, lambda_reg, lambda_cov):
    mu, lambd, alpha, beta = evidential_head(hidden_states)
    evidence_term = evidential_loss(mu, lambd, alpha, beta, y_true, lambda_reg)
    coverage_term, picp = coverage_loss(mu, lambd, alpha, beta, y_true)
    total = evidence_term + lambda_cov * coverage_term
    return total, {
        'evidence': evidence_term.detach(),
        'coverage': coverage_term.detach(),
        'picp': picp.detach(),
    }


def split_forecast_tokens(full_seq, full_stamp, tokenizer):
    token_seq_0, token_seq_1 = tokenizer.encode(full_seq, half=True)
    token_in = [token_seq_0[:, :-1], token_seq_1[:, :-1]]
    token_out = [token_seq_0[:, 1:], token_seq_1[:, 1:]]
    stamp_in = full_stamp[:, :-1, :]
    return token_in, token_out, stamp_in


def compute_future_token_loss(model_ref, s1_logits, s2_logits, token_out, lookback_window):
    forecast_start = lookback_window - 1
    return model_ref.head.compute_loss(
        s1_logits[:, forecast_start:, :],
        s2_logits[:, forecast_start:, :],
        token_out[0][:, forecast_start:],
        token_out[1][:, forecast_start:],
    )


def compute_rollout_metrics(model, tokenizer, batch, config, device):
    history_seq = batch["history_seq"].to(device, non_blocking=True)
    history_stamp = batch["history_stamp"].to(device, non_blocking=True)
    future_stamp = batch["future_stamp"].to(device, non_blocking=True)

    preds_norm = auto_regressive_inference(
        tokenizer,
        model,
        history_seq,
        history_stamp,
        future_stamp,
        max_context=config.max_context,
        pred_len=config.predict_window,
        clip=config.clip,
        T=1.0,
        top_k=0,
        top_p=1.0,
        sample_count=1,
        verbose=False,
        sample_logits=False,
    )
    preds_norm = (
        torch.from_numpy(preds_norm[:, -config.predict_window:, :])
        .float()
        .to(device, non_blocking=True)
    )

    history_mean = batch["history_mean"].to(device, non_blocking=True).float()
    history_std = batch["history_std"].to(device, non_blocking=True).float()
    history_log_mean = batch["history_log_mean"].to(device, non_blocking=True).float()
    history_log_std = batch["history_log_std"].to(device, non_blocking=True).float()
    geo_feature_mask = batch["geo_feature_mask"][0].to(device, non_blocking=True).bool()
    future_raw = batch["future_raw"].to(device, non_blocking=True).float()

    preds_raw = torch.empty_like(preds_norm)
    all_idx = torch.arange(preds_norm.size(-1), device=device)
    geo_idx = all_idx[geo_feature_mask]
    arith_idx = all_idx[~geo_feature_mask]

    if arith_idx.numel() > 0:
        preds_raw[:, :, arith_idx] = (
            preds_norm[:, :, arith_idx] * (history_std[:, None, arith_idx] + 1e-5)
            + history_mean[:, None, arith_idx]
        )
    if geo_idx.numel() > 0:
        pred_log = (
            preds_norm[:, :, geo_idx] * (history_log_std[:, None, geo_idx] + 1e-5)
            + history_log_mean[:, None, geo_idx]
        )
        preds_raw[:, :, geo_idx] = torch.expm1(pred_log).clamp_min(0.0)

    abs_err = torch.abs(preds_raw - future_raw)
    sq_err = (preds_raw - future_raw).pow(2)

    close_abs_err = abs_err[:, :, 3]
    close_sq_err = sq_err[:, :, 3]

    sample_count = future_raw.size(0)
    point_count = future_raw.numel()
    close_point_count = close_abs_err.numel()

    return {
        "overall_mae_sum": abs_err.sum().item(),
        "overall_mse_sum": sq_err.sum().item(),
        "close_mae_sum": close_abs_err.sum().item(),
        "close_mse_sum": close_sq_err.sum().item(),
        "sample_count": sample_count,
        "point_count": point_count,
        "close_point_count": close_point_count,
    }




def setup_logging(exp_name: str, log_dir: str, rank: int = 0) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(f"basemodel_training_rank_{rank}")
    logger.setLevel(logging.INFO)
    
    if logger.handlers:
        return logger
    
    log_file = os.path.join(log_dir, f"basemodel_training_rank_{rank}.log")
    file_handler = RotatingFileHandler(
        log_file, 
        maxBytes=10*1024*1024,
        backupCount=5,
        encoding='utf-8'
    )
    file_handler.setLevel(logging.INFO)
    
    console_handler = None
    if rank == 0:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    if console_handler is not None:
        console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    if console_handler is not None:
        logger.addHandler(console_handler)
    
    logger.info(f"=== Basemodel Training Started ===")
    logger.info(f"Experiment Name: {exp_name}")
    logger.info(f"Log Directory: {log_dir}")
    logger.info(f"Rank: {rank}")
    logger.info(f"Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return logger


def create_dataloaders(config):
    if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
        print("Creating data loaders...")
    
    cache_device = getattr(config, 'cache_device', None)
    train_dataset = CustomKlineDataset(
        data_path=config.data_path,
        data_type='train',
        lookback_window=config.lookback_window,
        predict_window=config.predict_window,
        clip=config.clip,
        seed=config.seed,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        symbol_col=getattr(config, 'symbol_col', 'order_book_id'),
        max_samples=getattr(config, 'max_train_samples', None),
        normalization_mode=getattr(config, 'normalization_mode', 'history_zscore'),
        normalization_epsilon=getattr(config, 'normalization_epsilon', 1e-5),
        cache_device=cache_device,
    )
    
    val_dataset = CustomKlineDataset(
        data_path=config.data_path,
        data_type='val',
        lookback_window=config.lookback_window,
        predict_window=config.predict_window,
        clip=config.clip,
        seed=config.seed + 1,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        symbol_col=getattr(config, 'symbol_col', 'order_book_id'),
        max_samples=getattr(config, 'max_val_samples', None),
        normalization_mode=getattr(config, 'normalization_mode', 'history_zscore'),
        normalization_epsilon=getattr(config, 'normalization_epsilon', 1e-5),
        cache_device=cache_device,
    )
    
    use_ddp = dist.is_available() and dist.is_initialized()
    train_sampler = DistributedSampler(train_dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True) if use_ddp else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=False, drop_last=False) if use_ddp else None
    using_device_cache = cache_device not in (None, '', False)
    num_workers = 0 if using_device_cache else config.num_workers
    pin_memory = not using_device_cache

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=(train_sampler is None),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        sampler=train_sampler
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        sampler=val_sampler
    )
    
    if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
        print(f"Training set size: {len(train_dataset)}, Validation set size: {len(val_dataset)}")
    
    return train_loader, val_loader, train_dataset, val_dataset, train_sampler, val_sampler


def train_model(model, tokenizer, device, config, save_dir, logger):
    logger.info("Starting training...")
    use_ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if use_ddp else 0
    world_size = dist.get_world_size() if use_ddp else 1
    
    train_loader, val_loader, train_dataset, val_dataset, train_sampler, val_sampler = create_dataloaders(config)
    evidential_head = None
    if config.use_evidential:
        target_dim = min(EVIDENTIAL_TARGET_DIM, len(train_dataset.feature_list))
        evidential_head = EvidentialHead(model.d_model, target_dim).to(device)
        logger.info(
            "Evidential head enabled: target_dim=%s, warmup_ratio=%.3f, lambda_reg=%.4f, lambda_cov=%.4f",
            target_dim,
            config.warmup_ratio,
            config.lambda_reg,
            config.lambda_cov,
        )

    trainable_params = list(model.parameters())
    if evidential_head is not None:
        trainable_params.extend(evidential_head.parameters())

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.predictor_learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
        weight_decay=config.adam_weight_decay
    )
    
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.predictor_learning_rate,
        steps_per_epoch=len(train_loader),
        epochs=config.basemodel_epochs,
        pct_start=0.03,
        div_factor=10
    )
    
    if use_ddp:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        if evidential_head is not None:
            evidential_head = DDP(evidential_head, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    best_val_loss = float('inf')
    best_val_close_mae = float('inf')
    batch_idx_global = 0
    total_steps = config.basemodel_epochs * len(train_loader)
    anneal_steps = max(1, int(total_steps * config.warmup_ratio))
    # Loss plateau detection: track avg loss per checkpoint interval
    _plateau_loss_history = []  # list of (step, avg_loss)
    _plateau_running_loss = 0.0
    _plateau_running_count = 0
    _plateau_patience = 3  # stop if no improvement for this many consecutive checkpoints
    _plateau_min_delta = 0.005  # minimum loss decrease to count as improvement
    _plateau_stale = 0
    _early_stop_epoch = False
    
    for epoch in range(config.basemodel_epochs):
        epoch_start_time = time.time()
        model.train()
        if evidential_head is not None:
            evidential_head.train()
        
        train_dataset.set_epoch_seed(epoch * 10000)
        val_dataset.set_epoch_seed(0)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        epoch_train_loss = 0.0
        epoch_train_token_loss = 0.0
        epoch_train_evidential_loss = 0.0
        epoch_train_picp = 0.0
        train_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            batch_x = batch["full_seq"].to(device, non_blocking=True)
            batch_x_stamp = batch["full_stamp"].to(device, non_blocking=True)
            
            with torch.no_grad():
                token_in, token_out, stamp_in = split_forecast_tokens(batch_x, batch_x_stamp, tokenizer)
            
            model_ref = model.module if use_ddp else model
            if evidential_head is not None:
                s1_logits, s2_logits, hidden_states = model_ref(
                    token_in[0],
                    token_in[1],
                    stamp_in,
                    use_teacher_forcing=True,
                    s1_targets=token_out[0],
                    return_context=True,
                )
            else:
                s1_logits, s2_logits = model_ref(
                    token_in[0],
                    token_in[1],
                    stamp_in,
                    use_teacher_forcing=True,
                    s1_targets=token_out[0],
                )
                hidden_states = None

            token_loss, s1_loss, s2_loss = compute_future_token_loss(
                model_ref, s1_logits, s2_logits, token_out, config.lookback_window
            )
            loss = token_loss
            evidential_loss_value = torch.zeros((), device=device)
            picp_value = torch.zeros((), device=device)
            evidence_scale = _evidence_scale(batch_idx_global, anneal_steps)

            if evidential_head is not None:
                forecast_start = config.lookback_window - 1
                evidential_target = batch["future_raw"].to(device, non_blocking=True)[:, :, :EVIDENTIAL_TARGET_DIM]
                evidential_loss_value, evidential_metrics = compute_evidential_objective(
                    evidential_head.module if use_ddp else evidential_head,
                    hidden_states[:, forecast_start:, :],
                    evidential_target,
                    config.lambda_reg * evidence_scale,
                    config.lambda_cov * evidence_scale,
                )
                picp_value = evidential_metrics['picp']
                loss = loss + evidential_loss_value
            
            optimizer.zero_grad()
            loss.backward()
            clip_params = list((model.module if use_ddp else model).parameters())
            if evidential_head is not None:
                clip_params.extend((evidential_head.module if use_ddp else evidential_head).parameters())
            torch.nn.utils.clip_grad_norm_(clip_params, max_norm=3.0)
            optimizer.step()
            scheduler.step()
            
            epoch_train_loss += loss.item()
            epoch_train_token_loss += token_loss.item()
            epoch_train_evidential_loss += evidential_loss_value.item()
            epoch_train_picp += picp_value.item()
            train_batches += 1
            
            if (batch_idx_global + 1) % config.log_interval == 0:
                lr = optimizer.param_groups[0]['lr']
                log_msg = (f"[Epoch {epoch+1}/{config.basemodel_epochs}, Step {batch_idx+1}/{len(train_loader)}] "
                          f"LR: {lr:.6f}, Loss: {loss.item():.4f}")
                if evidential_head is not None:
                    log_msg += (
                        f", Token: {token_loss.item():.4f}"
                        f", Evidential: {evidential_loss_value.item():.4f}"
                        f", PICP: {picp_value.item():.4f}"
                        f", Scale: {evidence_scale:.3f}"
                    )
                logger.info(log_msg)
                if rank == 0:
                    print(log_msg)
            
            # --- Loss plateau tracking ---
            _plateau_running_loss += loss.item()
            _plateau_running_count += 1

            # --- Mid-epoch checkpoint saving ---
            ckpt_interval = getattr(config, 'checkpoint_interval', 0)
            if ckpt_interval > 0 and (batch_idx_global + 1) % ckpt_interval == 0 and rank == 0:
                ckpt_dir = os.path.join(save_dir, f"checkpoint_step_{batch_idx_global + 1}")
                os.makedirs(ckpt_dir, exist_ok=True)
                (model.module if use_ddp else model).save_pretrained(ckpt_dir)
                save_normalization_metadata(ckpt_dir, getattr(config, 'normalization_mode', 'history_zscore'))
                if evidential_head is not None:
                    head_to_save = evidential_head.module if use_ddp else evidential_head
                    torch.save(head_to_save.state_dict(), os.path.join(ckpt_dir, "evidential_head.pt"))
                ckpt_msg = f"Checkpoint saved to: {ckpt_dir} (step {batch_idx_global + 1})"
                logger.info(ckpt_msg)
                print(ckpt_msg)
                # Remove old checkpoints beyond max_checkpoints
                max_ckpts = getattr(config, 'max_checkpoints', 3)
                import glob as _glob
                existing_ckpts = sorted(_glob.glob(os.path.join(save_dir, "checkpoint_step_*")),
                                        key=lambda p: int(p.rsplit("_", 1)[-1]))
                while len(existing_ckpts) > max_ckpts:
                    old_ckpt = existing_ckpts.pop(0)
                    import shutil
                    shutil.rmtree(old_ckpt, ignore_errors=True)
                    logger.info(f"Removed old checkpoint: {old_ckpt}")
                # --- Loss plateau detection ---
                if _plateau_running_count > 0:
                    avg_loss = _plateau_running_loss / _plateau_running_count
                    _plateau_loss_history.append((batch_idx_global + 1, avg_loss))
                    _plateau_running_loss = 0.0
                    _plateau_running_count = 0
                    if len(_plateau_loss_history) >= 2:
                        prev_loss = _plateau_loss_history[-2][1]
                        if prev_loss - avg_loss < _plateau_min_delta:
                            _plateau_stale += 1
                        else:
                            _plateau_stale = 0
                    plateau_msg = (f"[Plateau] step={batch_idx_global + 1}, "
                                   f"avg_loss={avg_loss:.4f}, stale={_plateau_stale}/{_plateau_patience}")
                    logger.info(plateau_msg)
                    print(plateau_msg)
                    if _plateau_stale >= _plateau_patience:
                        stop_msg = (f"[Plateau] Early stopping epoch at step {batch_idx_global + 1}: "
                                    f"no loss improvement for {_plateau_stale} consecutive checkpoints")
                        logger.info(stop_msg)
                        print(stop_msg)
                        _early_stop_epoch = True
            if use_ddp and ckpt_interval > 0 and (batch_idx_global + 1) % ckpt_interval == 0:
                # Broadcast early stop decision from rank 0 to all ranks
                if _early_stop_epoch:
                    stop_tensor = torch.ones(1, device=device)
                else:
                    stop_tensor = torch.zeros(1, device=device)
                dist.broadcast(stop_tensor, src=0)
                if stop_tensor.item() > 0:
                    _early_stop_epoch = True
                dist.barrier()
            elif not use_ddp and _early_stop_epoch:
                pass  # will break below

            batch_idx_global += 1
            if _early_stop_epoch:
                break

        model.eval()
        if evidential_head is not None:
            evidential_head.eval()
        val_loss = 0.0
        val_token_loss = 0.0
        val_evidential_loss = 0.0
        val_picp = 0.0
        val_batches = 0
        val_scale = _evidence_scale(batch_idx_global, anneal_steps)
        
        with torch.no_grad():
            for batch in val_loader:
                batch_x = batch["full_seq"].to(device, non_blocking=True)
                batch_x_stamp = batch["full_stamp"].to(device, non_blocking=True)
                
                token_in, token_out, stamp_in = split_forecast_tokens(batch_x, batch_x_stamp, tokenizer)
                
                model_ref = model.module if use_ddp else model
                if evidential_head is not None:
                    s1_logits, s2_logits, hidden_states = model_ref(
                        token_in[0],
                        token_in[1],
                        stamp_in,
                        use_teacher_forcing=True,
                        s1_targets=token_out[0],
                        return_context=True,
                    )
                else:
                    s1_logits, s2_logits = model_ref(
                        token_in[0],
                        token_in[1],
                        stamp_in,
                        use_teacher_forcing=True,
                        s1_targets=token_out[0],
                    )
                    hidden_states = None

                token_loss, _, _ = compute_future_token_loss(
                    model_ref, s1_logits, s2_logits, token_out, config.lookback_window
                )
                loss = token_loss
                evidential_loss_value = torch.zeros((), device=device)
                picp_value = torch.zeros((), device=device)

                if evidential_head is not None:
                    forecast_start = config.lookback_window - 1
                    evidential_target = batch["future_raw"].to(device, non_blocking=True)[:, :, :EVIDENTIAL_TARGET_DIM]
                    evidential_loss_value, evidential_metrics = compute_evidential_objective(
                        evidential_head.module if use_ddp else evidential_head,
                        hidden_states[:, forecast_start:, :],
                        evidential_target,
                        config.lambda_reg * val_scale,
                        config.lambda_cov * val_scale,
                    )
                    picp_value = evidential_metrics['picp']
                    loss = loss + evidential_loss_value
                
                val_loss += loss.item()
                val_token_loss += token_loss.item()
                val_evidential_loss += evidential_loss_value.item()
                val_picp += picp_value.item()
                val_batches += 1
        
        rollout_overall_mae_sum = 0.0
        rollout_overall_mse_sum = 0.0
        rollout_close_mae_sum = 0.0
        rollout_close_mse_sum = 0.0
        rollout_sample_count = 0
        rollout_point_count = 0
        rollout_close_point_count = 0

        model_for_rollout = model.module if use_ddp else model
        for rollout_batch_idx, batch in enumerate(val_loader):
            if rollout_batch_idx >= config.rollout_eval_batches:
                break
            rollout_metrics = compute_rollout_metrics(model_for_rollout, tokenizer, batch, config, device)
            rollout_overall_mae_sum += rollout_metrics["overall_mae_sum"]
            rollout_overall_mse_sum += rollout_metrics["overall_mse_sum"]
            rollout_close_mae_sum += rollout_metrics["close_mae_sum"]
            rollout_close_mse_sum += rollout_metrics["close_mse_sum"]
            rollout_sample_count += rollout_metrics["sample_count"]
            rollout_point_count += rollout_metrics["point_count"]
            rollout_close_point_count += rollout_metrics["close_point_count"]

        if use_ddp:
            tensor_sum = torch.tensor(
                [
                    epoch_train_loss,
                    epoch_train_token_loss,
                    epoch_train_evidential_loss,
                    epoch_train_picp,
                    train_batches,
                    val_loss,
                    val_token_loss,
                    val_evidential_loss,
                    val_picp,
                    val_batches,
                    rollout_overall_mae_sum,
                    rollout_overall_mse_sum,
                    rollout_close_mae_sum,
                    rollout_close_mse_sum,
                    rollout_sample_count,
                    rollout_point_count,
                    rollout_close_point_count,
                ],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(tensor_sum, op=dist.ReduceOp.SUM)
            epoch_train_loss_all = tensor_sum[0].item()
            epoch_train_token_loss_all = tensor_sum[1].item()
            epoch_train_evidential_loss_all = tensor_sum[2].item()
            epoch_train_picp_all = tensor_sum[3].item()
            train_batches_all = int(tensor_sum[4].item())
            val_loss_all = tensor_sum[5].item()
            val_token_loss_all = tensor_sum[6].item()
            val_evidential_loss_all = tensor_sum[7].item()
            val_picp_all = tensor_sum[8].item()
            val_batches_all = int(tensor_sum[9].item())
            rollout_overall_mae_all = tensor_sum[10].item()
            rollout_overall_mse_all = tensor_sum[11].item()
            rollout_close_mae_all = tensor_sum[12].item()
            rollout_close_mse_all = tensor_sum[13].item()
            rollout_sample_count_all = int(tensor_sum[14].item())
            rollout_point_count_all = int(tensor_sum[15].item())
            rollout_close_point_count_all = int(tensor_sum[16].item())
            avg_train_loss = (epoch_train_loss_all / train_batches_all) if train_batches_all > 0 else 0.0
            avg_train_token_loss = (epoch_train_token_loss_all / train_batches_all) if train_batches_all > 0 else 0.0
            avg_train_evidential_loss = (epoch_train_evidential_loss_all / train_batches_all) if train_batches_all > 0 else 0.0
            avg_train_picp = (epoch_train_picp_all / train_batches_all) if train_batches_all > 0 else 0.0
            avg_val_loss = (val_loss_all / val_batches_all) if val_batches_all > 0 else 0.0
            avg_val_token_loss = (val_token_loss_all / val_batches_all) if val_batches_all > 0 else 0.0
            avg_val_evidential_loss = (val_evidential_loss_all / val_batches_all) if val_batches_all > 0 else 0.0
            avg_val_picp = (val_picp_all / val_batches_all) if val_batches_all > 0 else 0.0
            avg_rollout_overall_mae = (rollout_overall_mae_all / rollout_point_count_all) if rollout_point_count_all > 0 else 0.0
            avg_rollout_overall_mse = (rollout_overall_mse_all / rollout_point_count_all) if rollout_point_count_all > 0 else 0.0
            avg_rollout_close_mae = (rollout_close_mae_all / rollout_close_point_count_all) if rollout_close_point_count_all > 0 else 0.0
            avg_rollout_close_mse = (rollout_close_mse_all / rollout_close_point_count_all) if rollout_close_point_count_all > 0 else 0.0
        else:
            avg_train_loss = epoch_train_loss / train_batches if train_batches > 0 else 0
            avg_train_token_loss = epoch_train_token_loss / train_batches if train_batches > 0 else 0
            avg_train_evidential_loss = epoch_train_evidential_loss / train_batches if train_batches > 0 else 0
            avg_train_picp = epoch_train_picp / train_batches if train_batches > 0 else 0
            avg_val_loss = val_loss / val_batches if val_batches > 0 else 0
            avg_val_token_loss = val_token_loss / val_batches if val_batches > 0 else 0
            avg_val_evidential_loss = val_evidential_loss / val_batches if val_batches > 0 else 0
            avg_val_picp = val_picp / val_batches if val_batches > 0 else 0
            avg_rollout_overall_mae = rollout_overall_mae_sum / rollout_point_count if rollout_point_count > 0 else 0
            avg_rollout_overall_mse = rollout_overall_mse_sum / rollout_point_count if rollout_point_count > 0 else 0
            avg_rollout_close_mae = rollout_close_mae_sum / rollout_close_point_count if rollout_close_point_count > 0 else 0
            avg_rollout_close_mse = rollout_close_mse_sum / rollout_close_point_count if rollout_close_point_count > 0 else 0
        
        epoch_time = time.time() - epoch_start_time
        epoch_summary = (f"\n--- Epoch {epoch+1}/{config.basemodel_epochs} Summary ---\n"
                       f"Training Loss: {avg_train_loss:.4f}\n"
                       f"Validation Loss: {avg_val_loss:.4f}\n")
        if evidential_head is not None:
            epoch_summary += (
                f"Training Token Loss: {avg_train_token_loss:.4f}\n"
                f"Training Evidential Loss: {avg_train_evidential_loss:.4f}\n"
                f"Training PICP: {avg_train_picp:.4f}\n"
                f"Validation Token Loss: {avg_val_token_loss:.4f}\n"
                f"Validation Evidential Loss: {avg_val_evidential_loss:.4f}\n"
                f"Validation PICP: {avg_val_picp:.4f}\n"
                f"Warmup Scale: {val_scale:.3f}\n"
            )
        epoch_summary += (
            f"Validation Rollout Overall MAE: {avg_rollout_overall_mae:.6f}\n"
            f"Validation Rollout Overall MSE: {avg_rollout_overall_mse:.6f}\n"
            f"Validation Rollout Close MAE: {avg_rollout_close_mae:.6f}\n"
            f"Validation Rollout Close MSE: {avg_rollout_close_mse:.6f}\n"
        )
        epoch_summary += f"Epoch Time: {epoch_time:.2f} seconds\n"
        logger.info(epoch_summary)
        if rank == 0:
            print(epoch_summary)
            epoch_metrics = {
                "epoch": int(epoch + 1),
                "train_loss": float(avg_train_loss),
                "val_loss": float(avg_val_loss),
                "val_rollout_overall_mae": float(avg_rollout_overall_mae),
                "val_rollout_overall_mse": float(avg_rollout_overall_mse),
                "val_rollout_close_mae": float(avg_rollout_close_mae),
                "val_rollout_close_mse": float(avg_rollout_close_mse),
                "epoch_time_seconds": float(epoch_time),
            }
            if evidential_head is not None:
                epoch_metrics.update(
                    {
                        "train_token_loss": float(avg_train_token_loss),
                        "train_evidential_loss": float(avg_train_evidential_loss),
                        "train_picp": float(avg_train_picp),
                        "val_token_loss": float(avg_val_token_loss),
                        "val_evidential_loss": float(avg_val_evidential_loss),
                        "val_picp": float(avg_val_picp),
                        "warmup_scale": float(val_scale),
                    }
                )
            metrics_path = os.path.join(save_dir, "epoch_metrics.jsonl")
            with open(metrics_path, "a", encoding="utf-8") as metrics_f:
                metrics_f.write(json.dumps(epoch_metrics, ensure_ascii=True) + "\n")
        
        if avg_rollout_close_mae < best_val_close_mae:
            best_val_loss = avg_val_loss
            best_val_close_mae = avg_rollout_close_mae
            if rank == 0:
                model_save_path = os.path.join(save_dir, "best_model")
                os.makedirs(model_save_path, exist_ok=True)
                (model.module if use_ddp else model).save_pretrained(model_save_path)
                save_normalization_metadata(model_save_path, getattr(config, 'normalization_mode', 'history_zscore'))
                if evidential_head is not None:
                    head_to_save = evidential_head.module if use_ddp else evidential_head
                    torch.save(head_to_save.state_dict(), os.path.join(model_save_path, "evidential_head.pt"))
                    with open(os.path.join(model_save_path, "evidential_head_config.json"), 'w', encoding='utf-8') as f:
                        json.dump(
                            {
                                'input_dim': (model.module if use_ddp else model).d_model,
                                'output_dim': EVIDENTIAL_TARGET_DIM,
                                'target_picp': EVIDENTIAL_TARGET_PICP,
                            },
                            f,
                            indent=2,
                        )
                save_msg = (
                    f"Best model saved to: {model_save_path} "
                    f"(val_close_mae: {best_val_close_mae:.6f}, validation loss: {best_val_loss:.4f})"
                )
                logger.info(save_msg)
                print(save_msg)
    
    return {
        "val_loss": best_val_loss,
        "val_close_mae": best_val_close_mae,
    }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Kronos Basemodel Fine-tuning Training')
    parser.add_argument('--config', type=str, default='config.yaml', 
                       help='Configuration file path (default: config.yaml)')
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    config = CustomFinetuneConfig(args.config)
    
    os.makedirs(config.basemodel_save_path, exist_ok=True)
    
    log_dir = os.path.join(config.base_save_path, "logs")
    logger = setup_logging(config.exp_name, log_dir, 0)
    
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    
    logger.info("Loading pretrained model or random initialization...")
    print("Loading pretrained model or random initialization...")
    if getattr(config, 'pre_trained_tokenizer', True):
        tokenizer = KronosTokenizer.from_pretrained(config.finetuned_tokenizer_path)
    else:
        import json, os
        print("pre_trained_tokenizer=False, randomly initializing Tokenizer architecture for training")
        cfg_path_tok = os.path.join(config.pretrained_tokenizer_path if hasattr(config, 'pretrained_tokenizer_path') else config.finetuned_tokenizer_path, 'config.json')
        with open(cfg_path_tok, 'r') as f:
            arch_t = json.load(f)
        tokenizer = KronosTokenizer(
            d_in=arch_t.get('d_in', 6),
            d_model=arch_t.get('d_model', 256),
            n_heads=arch_t.get('n_heads', 4),
            ff_dim=arch_t.get('ff_dim', 512),
            n_enc_layers=arch_t.get('n_enc_layers', 4),
            n_dec_layers=arch_t.get('n_dec_layers', 4),
            ffn_dropout_p=arch_t.get('ffn_dropout_p', 0.0),
            attn_dropout_p=arch_t.get('attn_dropout_p', 0.0),
            resid_dropout_p=arch_t.get('resid_dropout_p', 0.0),
            s1_bits=arch_t.get('s1_bits', 10),
            s2_bits=arch_t.get('s2_bits', 10),
            beta=arch_t.get('beta', 0.05),
            gamma0=arch_t.get('gamma0', 1.0),
            gamma=arch_t.get('gamma', 1.1),
            zeta=arch_t.get('zeta', 0.05),
            group_size=arch_t.get('group_size', 4)
        )

    if getattr(config, 'pre_trained_predictor', True):
        model = Kronos.from_pretrained(config.pretrained_predictor_path)
    else:
        import json, os
        print("pre_trained_predictor=False, randomly initializing Predictor architecture for training")
        cfg_path = os.path.join(config.pretrained_predictor_path, 'config.json')
        with open(cfg_path, 'r') as f:
            arch = json.load(f)
        model = Kronos(
            s1_bits=arch.get('s1_bits', 10),
            s2_bits=arch.get('s2_bits', 10),
            n_layers=arch.get('n_layers', 12),
            d_model=arch.get('d_model', 832),
            n_heads=arch.get('n_heads', 16),
            ff_dim=arch.get('ff_dim', 2048),
            ffn_dropout_p=arch.get('ffn_dropout_p', 0.2),
            attn_dropout_p=arch.get('attn_dropout_p', 0.0),
            resid_dropout_p=arch.get('resid_dropout_p', 0.2),
            token_dropout_p=arch.get('token_dropout_p', 0.0),
            learn_te=arch.get('learn_te', True)
        )
    
    tokenizer = tokenizer.to(device)
    model = model.to(device)
    
    model_size = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {model_size:,}")
    print(f"Model parameters: {model_size:,}")
    
    logger.info("=== Training Configuration ===")
    logger.info(f"Data path: {config.data_path}")
    logger.info(f"Lookback window: {config.lookback_window}")
    logger.info(f"Predict window: {config.predict_window}")
    logger.info(f"Batch size: {config.batch_size}")
    logger.info(f"Learning rate: {config.predictor_learning_rate}")
    logger.info(f"Training epochs: {config.basemodel_epochs}")
    logger.info(f"Device: {device}")
    logger.info(f"Tokenizer path: {config.finetuned_tokenizer_path}")
    logger.info(f"Pretrained model path: {config.pretrained_predictor_path}")
    
    logger.info("Starting fine-tuning training...")
    print("Starting fine-tuning training...")
    best_metrics = train_model(model, tokenizer, device, config, config.basemodel_save_path, logger)
    
    final_msg = (
        f"Training completed! Best val_close_mae: {best_metrics['val_close_mae']:.6f}\n"
        f"Best validation loss: {best_metrics['val_loss']:.4f}\n"
        f"Model saved to: {config.basemodel_save_path}"
    )
    logger.info(final_msg)
    print(final_msg)


if __name__ == "__main__":
    main()
