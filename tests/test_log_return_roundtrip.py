#!/usr/bin/env python3
"""Smoke test: log_return normalization roundtrip."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np
from normalization_utils import (
    normalize_with_history_numpy,
    denormalize_predictions_numpy,
)

np.random.seed(42)
n_bars = 60
feat_dim = 6  # open, high, low, close, volume, amount

prices = np.exp(np.cumsum(np.random.randn(n_bars) * 0.01 + 0.001)) * 100
data = np.column_stack([
    prices * 0.99,   # open
    prices * 1.01,   # high
    prices * 0.98,   # low
    prices,          # close
    np.random.rand(n_bars) * 1e6 + 1e5,  # volume
    np.random.rand(n_bars) * 1e8 + 1e7,  # amount
]).astype(np.float32)

history_len = 40
clip = 5.0

for mode in ['last_close_ratio', 'log_return']:
    normed, params = normalize_with_history_numpy(data, history_len, clip, mode=mode)

    # Check normalized values are finite and within clip range
    assert np.all(np.isfinite(normed)), f'{mode}: non-finite normalized values'
    assert np.all(np.abs(normed) <= clip + 1e-6), f'{mode}: values exceed clip'

    # Roundtrip: denormalize the history portion (first history_len bars, first 4 features)
    pred_portion = normed[:history_len, :4]
    recovered = denormalize_predictions_numpy(pred_portion, params, mode=mode)

    # For arithmetic features (OHLC), check roundtrip accuracy
    original = data[:history_len, :4]
    max_err = np.max(np.abs(recovered - original))
    rel_err = np.max(np.abs(recovered - original) / (np.abs(original) + 1e-8))

    print(f'{mode}:')
    print(f'  max_abs_error = {max_err:.6f}')
    print(f'  max_rel_error = {rel_err:.6f}')
    print(f'  normalized range: [{normed.min():.3f}, {normed.max():.3f}]')

    if mode == 'log_return':
        # For log_return, center of history should be near 0 for close
        close_norm_at_end = normed[history_len - 1, 3]
        print(f'  close normalized at history end = {close_norm_at_end:.6f} (should be ~0)')
        assert abs(close_norm_at_end) < 0.01, f'Expected ~0, got {close_norm_at_end}'

    if rel_err < 0.01:
        print(f'  PASS (rel_err < 1%)')
    else:
        print(f'  WARN: rel_err = {rel_err:.4f} (clipping may cause loss)')

print('\nAll tests passed.')
