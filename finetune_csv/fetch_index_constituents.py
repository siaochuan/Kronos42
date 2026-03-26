#!/usr/bin/env python3
"""Fetch CNI2000 (国证2000, 399303.SZ) constituent list and save to text file."""
import argparse
import sys
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index-code', default='399303.XSHE', help='Index code (RQDatac format)')
    parser.add_argument('--date', default='2024-07-01', help='Reference date for constituent list')
    parser.add_argument('--output', default='data/cni2000_symbols.txt')
    args = parser.parse_args()

    try:
        import rqdatac
        rqdatac.init()
        components = rqdatac.index_components(args.index_code, args.date)
        if components is None or len(components) == 0:
            print(f'No components found for {args.index_code} on {args.date}')
            sys.exit(1)
        symbols = sorted(components)
    except ImportError:
        print('rqdatac not available, using fallback: loading from numpy if exists')
        # Try loading from existing components file
        import numpy as np
        npy_path = Path(__file__).parent / 'data' / f'{args.index_code.replace(".XSHE", ".SZ")}_components.npy'
        if npy_path.exists():
            raw = np.load(npy_path, allow_pickle=True).item()
            target_date = pd.Timestamp(args.date)
            best_date = min(raw.keys(), key=lambda k: abs(pd.Timestamp(k) - target_date))
            symbols = sorted(str(s) for s in raw[best_date])
        else:
            print(f'No fallback data at {npy_path}')
            sys.exit(1)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(symbols) + '\n')
    print(f'Saved {len(symbols)} symbols to {out_path}')


if __name__ == '__main__':
    main()
